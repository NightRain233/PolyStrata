"""serve/test_engine_quit_spill.py: item 179.  A graceful QUIT spills the parked conversations from host RAM to the
conversation disk tier before the engine exits.  close() must outwait a spill that runs past ENGINE_QUIT_WAIT_S
while it is draining, give up when it stalls or its budget is used up, and a killed engine's *.tmp spill files
must be cleared before the next engine starts (but never a live engine's).

The wait state machine is driven by a simulated clock and a scripted spill directory (no sleeps, no threads); the
file helpers run on a real temporary directory.  CPU only, no engine."""
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as S  # noqa: E402


ID = "0123456789abcdef"
KEY = "fedcba9876543210"


def tmpname(pid=77, seq=1, base=f"{ID}-{KEY}"):
    """An engine spill temp name: make_temp_path() = <hex16(identity)>-<key>.bcs.<pid>.<seq>.tmp"""
    return f"{base}.bcs.{pid}.{seq}.tmp"


class SimClock:
    """Stands in for the time module inside serve.server: monotonic() only advances when someone waits."""
    def __init__(self, t=10000.0):
        self.t = t

    def monotonic(self):
        return self.t

    def time(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class ClockPipe:
    def __init__(self):
        self.data = []
        self.closed = False

    def write(self, data):
        self.data.append(data)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class ClockProc:
    """A process whose wait(timeout) advances the simulated clock instead of sleeping."""
    def __init__(self, clock, exit_at=None):
        self.clock, self.exit_at = clock, exit_at
        self.args = ["strata-poly"]
        self.pid = 77
        self.returncode = None
        self.terminated = self.killed = False
        self.wait_calls = []
        self.stdin, self.stdout = ClockPipe(), ClockPipe()

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 1

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        if self.returncode is not None:
            return self.returncode
        if timeout is not None:
            hit = self.exit_at is not None and self.exit_at <= self.clock.t + timeout
            self.clock.advance(max(0.0, (self.exit_at - self.clock.t) if hit else timeout))
            if hit:
                self.returncode = 0
                return 0
            raise subprocess.TimeoutExpired(self.args, timeout)
        self.clock.advance(1e9)
        raise subprocess.TimeoutExpired(self.args, 1e9)


class SpillScript:
    """spill_files() stand-in: the directory content is a step function of the simulated clock.
    events = [(abs_t, state)]; state is a tuple of (name, size) as spill_files returns."""
    def __init__(self, clock, events):
        self.clock, self.events = clock, sorted(events, key=lambda e: e[0])
        self.calls = 0

    def __call__(self, disk_dir, pid=None, errors=None):
        self.calls += 1
        state = ()
        for t, s in self.events:
            if self.clock.t >= t:
                state = s
        return state


def growing(t_from, t_to, every=0.5, name="conv.bcs.77.1.tmp", size0=1024, step=4096):
    """A spill file that grows every `every` seconds from t_from to t_to: [(t, ((name, size),)), ...]."""
    ev = []
    t, size = t_from, size0
    while t <= t_to + 1e-9:
        ev.append((t, ((name, size),)))
        t += every
        size += step
    return ev


class EngineSpillBudget(unittest.TestCase):
    def test_reads_parked_plus_queue_bound_and_disk_dir_from_args(self):
        args = ["--model", "m", "--conversation-cache-mib", "12288", "--conversation-cache-disk-dir", r"E:\x\conv-disk-v2"]
        self.assertEqual(S.engine_spill_budget(args, {}), (12288 + 4096, r"E:\x\conv-disk-v2"))   # engine default queue 4096
        args += ["--conversation-cache-disk-queue-mib", "2048"]
        self.assertEqual(S.engine_spill_budget(args, {}), (12288 + 2048, r"E:\x\conv-disk-v2"))
        args[-1] = "0"
        self.assertEqual(S.engine_spill_budget(args, {}), (12288, r"E:\x\conv-disk-v2"))

    def test_auto_uses_available_host_ram(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(S, "_host_avail_mib", lambda: 16384):
            args = ["--conversation-cache-mib", "auto", "--conversation-cache-disk-dir", r"E:\x\d"]
            self.assertEqual(S.engine_spill_budget(args, {}), (16384 + 4096, r"E:\x\d"))

    @unittest.skipUnless(os.name == "nt" or sys.platform.startswith("linux"), "no OS memory fallback on this platform")
    def test_host_avail_mib_falls_back_to_the_os_without_psutil(self):
        import builtins
        real_import = builtins.__import__

        def no_psutil(name, *a, **kw):
            if name == "psutil":
                raise ImportError("no psutil")
            return real_import(name, *a, **kw)

        with mock.patch.object(builtins, "__import__", no_psutil):
            self.assertGreater(S._host_avail_mib(), 0)

    def test_relative_disk_dir_resolves_against_the_engine_cwd(self):
        cwd = os.path.join("base", "eng")
        args = ["--conversation-cache-mib", "1", "--conversation-cache-disk-queue-mib", "0", "--conversation-cache-disk-dir", "conv-disk"]
        self.assertEqual(S.engine_spill_budget(args, {}, cwd=cwd), (1, os.path.normpath(os.path.join(cwd, "conv-disk"))))

    def test_env_is_used_only_when_no_explicit_env_is_given(self):
        with mock.patch.dict(os.environ, {"STRATA_POLY_CONV_DISK_DIR": "/parent"}, clear=True):
            self.assertEqual(S.engine_spill_budget([], {}), (0, None))            # explicit env replaces the parent's
            self.assertEqual(S.engine_spill_budget([], None), (4096, "/parent"))  # queue default only, no RAM parked layer
            self.assertEqual(S.engine_spill_budget([], {"STRATA_POLY_CONV_DISK_DIR": "/d"}), (4096, "/d"))
            self.assertEqual(S.engine_spill_budget(["--conversation-cache-disk-queue-mib", "1024"], None), (1024, "/parent"))

    def test_off_without_a_disk_dir_and_queue_only_without_a_ram_cache(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            args = ["--conversation-cache-mib", "lots", "--conversation-cache-disk-dir", "/d"]
            self.assertEqual(S.engine_spill_budget(args, {}), (4096, "/d"))
            self.assertEqual(S.engine_spill_budget(args + ["--conversation-cache-disk-queue-mib", "0"], {}), (0, "/d"))
            self.assertEqual(S.engine_spill_budget(["--conversation-cache-mib", "12288"], {}), (0, None))

    def test_repeated_flag_uses_last_occurrence(self):
        args = ["--conversation-cache-mib", "4096", "--conversation-cache-mib", "1024",
                "--conversation-cache-disk-queue-mib", "2048", "--conversation-cache-disk-queue-mib", "512",
                "--conversation-cache-disk-dir", "/first", "--conversation-cache-disk-dir", "/second"]
        self.assertEqual(S.engine_spill_budget(args, {}), (1024 + 512, "/second"))


class SpillFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self._real_maybe_remote = S._dir_maybe_remote
        p = mock.patch.object(S, "_dir_maybe_remote", lambda d: False)     # a local directory unless a test says otherwise
        p.start()
        self.addCleanup(p.stop)

    def touch(self, name, data=b"x"):
        p = Path(self.dir) / name
        p.write_bytes(data)
        return p

    def claim(self, pid, host=None):
        p = Path(self.dir) / S._ENGINE_CLAIM_NAME
        p.write_text(json.dumps({"host": host or socket.gethostname(), "pid": pid, "at": 0}), encoding="utf-8")
        return p

    def visible(self):
        return sorted(p.name for p in Path(self.dir).iterdir() if p.name not in (S._ENGINE_CLAIM_NAME, S._ENGINE_LOCK_NAME))

    def test_write_pid_comes_from_the_engine_temp_name(self):
        self.assertEqual(S.spill_write_pid(tmpname(4321, 7)), 4321)
        self.assertEqual(S.spill_write_pid(tmpname(4321, 7, base=f"{ID}-b{KEY}")), 4321)     # block part
        self.assertEqual(S.spill_write_pid(tmpname(4321, 7, base=f"{ID}-s{KEY}")), 4321)     # state part
        self.assertEqual(S.spill_write_pid(tmpname(1, 1)), 1)
        for name in ("ab12-cdef.bcs.4321.7.tmp",                 # too-short identity
                     f"{ID}-{KEY}.bcs",                           # final, not temp
                     "x.tmp", ".tmp", "a.bcs.4321.tmp", "a.bcs.x.7.tmp",
                     "report.0.1.tmp", "report.999999.1.tmp",    # someone else's numbered temp
                     tmpname(0, 1), tmpname(77, 0),               # pid 0 / seq 0 never come from the engine
                     f"{ID}-{KEY}.bcs.\u00b2.1.tmp",             # unicode digit: ASCII grammar only
                     f"{ID}-{KEY}.bcs.77.1.tmp.bak"):
            self.assertIsNone(S.spill_write_pid(name), name)

    def test_lists_only_engine_spill_temps_with_sizes(self):
        a = tmpname(1, 2, base=f"{ID}-{KEY}")
        b = tmpname(1, 1, base=f"{ID}-b{KEY}")
        self.touch(a, b"abcd")
        self.touch(b, b"xy")
        self.touch("conv.bcs", b"final")
        self.touch("report.999999.1.tmp", b"other app temp")
        self.assertEqual(S.spill_files(self.dir), ((b, 2), (a, 4)))

    def test_pid_filter_keeps_only_that_writers_temps(self):
        self.touch(tmpname(77, 1), b"ours!")
        self.touch(tmpname(99, 1), b"other")
        self.assertEqual(S.spill_files(self.dir, 77), ((tmpname(77, 1), 5),))
        self.assertEqual(S.spill_files(self.dir, 5), ())

    def test_missing_directory_is_empty(self):
        self.assertEqual(S.spill_files(str(Path(self.dir) / "nope")), ())
        self.assertEqual(S.spill_files(None), ())

    def test_maybe_remote_resolves_links_and_treats_unc_as_remote(self):
        real = self._real_maybe_remote
        if os.name == "nt":
            with mock.patch.object(S.os.path, "realpath", lambda p: r"\\server\share\conv"):
                self.assertTrue(real(os.path.join(self.dir, "link")))
            self.assertFalse(real(self.dir))                         # a real local directory
        else:
            fake = "10 1 0:5 / /mnt/nfs rw - nfs4 srv:/x rw\n20 1 0:6 / / rw - ext4 /dev/sda1 rw\n"
            with mock.patch.object(S.os.path, "realpath", lambda p: "/mnt/nfs/conv"):
                with mock.patch("builtins.open", mock.mock_open(read_data=fake)):
                    self.assertTrue(real(os.path.join(self.dir, "link")))

    def test_clear_removes_dead_writers_tmp_and_leaves_everything_else(self):
        dead, live = tmpname(999999, 1), tmpname(os.getpid(), 1)
        self.claim(999999)                                   # the engine that owned the dir is gone (same host)
        self.touch(dead, b"12345")                           # the dead claim owner's partial spill temp
        self.touch(live, b"live")                            # another writer's temp (not the claim owner): left alone
        self.touch("report.999999.1.tmp", b"??")             # not an engine spill temp name
        self.touch(tmpname(0, 1), b"zero")                   # engine never writes pid 0
        self.touch("conv.bcs", b"final")
        with mock.patch.object(S, "_pid_alive", lambda pid: pid == os.getpid()):
            self.assertEqual(S.clear_stale_spill_files(self.dir), (1, 5))
        self.assertEqual(self.visible(), sorted([live, "report.999999.1.tmp", "conv.bcs", tmpname(0, 1)]))
        self.assertEqual(S.clear_stale_spill_files(str(Path(self.dir) / "nope")), (0, 0))

    def test_clear_leaves_a_dead_writers_tmp_when_it_is_not_the_claim_owner(self):
        self.claim(999999)
        self.touch(tmpname(888888, 1), b"older writer")
        with mock.patch.object(S, "_pid_alive", lambda pid: False):
            self.assertEqual(S.clear_stale_spill_files(self.dir), (0, 0))
        self.assertEqual(len(S.spill_files(self.dir)), 1)

    def test_clear_needs_an_ownership_claim_from_this_host(self):
        self.touch(tmpname(999999, 1), b"12345")
        out = io.StringIO()
        with mock.patch.object(S, "_pid_alive", lambda pid: False):
            with contextlib.redirect_stdout(out):
                self.assertEqual(S.clear_stale_spill_files(self.dir), (0, 0))      # no claim at all: unknown writer
        self.assertEqual(len(S.spill_files(self.dir)), 1)
        self.assertIn("no engine ownership claim", out.getvalue())
        self.claim(999999, host="another-host")
        out = io.StringIO()
        with mock.patch.object(S, "_pid_alive", lambda pid: False):
            with contextlib.redirect_stdout(out):
                self.assertEqual(S.clear_stale_spill_files(self.dir), (0, 0))      # another host / pid namespace
        self.assertEqual(len(S.spill_files(self.dir)), 1)
        self.assertIn("ran on host 'another-host'", out.getvalue())
        self.claim(999999)
        out = io.StringIO()
        with mock.patch.object(S, "_pid_alive", lambda pid: True):
            with contextlib.redirect_stdout(out):
                self.assertEqual(S.clear_stale_spill_files(self.dir), (0, 0))      # owning engine still running
        self.assertEqual(len(S.spill_files(self.dir)), 1)
        self.assertIn("is still running", out.getvalue())

    def test_clear_leaves_a_directory_held_by_another_live_server_or_engine(self):
        self.claim(999999)
        self.touch(tmpname(999999, 1), b"12345")
        with mock.patch.object(S, "_acquire_dir_lock", lambda d, create=False: None), \
                mock.patch.object(S, "_pid_alive", lambda pid: False), \
                mock.patch.object(S, "spill_files", side_effect=AssertionError("must not scan a locked directory")):
            self.assertEqual(S.clear_stale_spill_files(self.dir), (0, 0))
        self.assertEqual(len(S.spill_files(self.dir)), 1)

    def test_clear_never_touches_a_network_or_shared_directory(self):
        self.claim(999999)
        self.touch(tmpname(999999, 1), b"12345")
        with mock.patch.object(S, "_dir_maybe_remote", lambda d: True), \
                mock.patch.object(S.os.path, "isdir", side_effect=AssertionError("must not probe a remote directory")), \
                mock.patch.object(S, "spill_files", side_effect=AssertionError("must not list a remote directory")):
            self.assertEqual(S.clear_stale_spill_files(self.dir), (0, 0))
        with mock.patch.object(S.os.path, "isdir", side_effect=AssertionError("must not probe a remote directory")), \
                mock.patch.object(S, "spill_files", side_effect=AssertionError("must not list a remote directory")):
            self.assertEqual(S.clear_stale_spill_files(self.dir, remote=True), (0, 0))
            self.assertEqual(S.clear_stale_spill_files(self.dir, remote=True, lock_held=True), (0, 0))

    def test_dir_lock_is_exclusive_and_creates_the_directory_on_request(self):
        new_dir = str(Path(self.dir) / "created" / "conv")
        self.assertIsNone(S._acquire_dir_lock(new_dir))                       # no create: a missing dir has no lock
        self.assertFalse(Path(new_dir).exists())
        fd = S._acquire_dir_lock(new_dir, create=True)
        self.assertIsNotNone(fd)
        self.assertTrue((Path(new_dir) / S._ENGINE_LOCK_NAME).is_file())
        S._release_dir_lock(fd)
        fd2 = S._acquire_dir_lock(new_dir)
        self.assertIsNotNone(fd2)
        S._release_dir_lock(fd2)

    def test_write_claim_creates_a_directory_the_engine_has_not_made_yet(self):
        new_dir = str(Path(self.dir) / "late" / "conv")
        with mock.patch.object(S, "_pid_start_time", lambda pid: None):
            self.assertTrue(S._write_engine_claim(new_dir, 4321))
        self.assertEqual(S._read_engine_claim(new_dir),
                         {"host": socket.gethostname(), "engines": [{"pid": 4321, "server": os.getpid()}]})
        self.assertTrue(S._claim_is_mine(new_dir, 4321))
        self.assertFalse(S._claim_is_mine(new_dir, 4322))

    def test_claim_tracks_several_engines_of_one_server(self):
        self.assertTrue(S._write_engine_claim(self.dir, 4321))
        self.assertTrue(S._write_engine_claim(self.dir, 4322))
        self.assertEqual([e["pid"] for e in S._read_engine_claim(self.dir)["engines"]], [4321, 4322])
        S._remove_engine_claim(self.dir, 4321)
        self.assertEqual([e["pid"] for e in S._read_engine_claim(self.dir)["engines"]], [4322])
        S._remove_engine_claim(self.dir, 4322)
        self.assertIsNone(S._read_engine_claim(self.dir))
        self.assertFalse((Path(self.dir) / S._ENGINE_CLAIM_NAME).exists())

    def test_parallel_claims_never_lose_an_engine(self):
        import threading
        errors = []

        def add(p):
            try:
                for _ in range(20):
                    if not S._write_engine_claim(self.dir, p):
                        errors.append(p)
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=add, args=(5000 + i,)) for i in range(8)]   # replicas start in parallel
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(sorted(e["pid"] for e in S._read_engine_claim(self.dir)["engines"]), [5000 + i for i in range(8)])

    def test_engines_of_one_server_share_the_directory_lock(self):
        fd1 = S._acquire_shared_dir_lock(self.dir)
        self.assertIsNotNone(fd1)
        fd2 = S._acquire_shared_dir_lock(self.dir)
        self.assertEqual(fd2, fd1)                        # same fd, one exclusive lock held for the process
        S._release_shared_dir_lock(self.dir, fd2)
        self.assertIn(S._conv_dir_key(self.dir), S._CONV_DIR_LOCKS)   # one engine still holds it
        S._release_shared_dir_lock(self.dir, fd1)
        self.assertNotIn(S._conv_dir_key(self.dir), S._CONV_DIR_LOCKS)
        fd3 = S._acquire_dir_lock(self.dir)               # fully released: a fresh exclusive lock can be taken
        self.assertIsNotNone(fd3)
        S._release_dir_lock(fd3)

    def test_claim_records_the_engine_start_time_and_notices_a_recycled_pid(self):
        try:
            import psutil  # noqa: F401
        except ImportError:
            self.skipTest("psutil not installed")
        S._write_engine_claim(self.dir, os.getpid())
        claim = S._read_engine_claim(self.dir)
        ent = claim["engines"][0]
        self.assertEqual((ent["pid"], ent["server"]), (os.getpid(), os.getpid()))
        self.assertIn("started", ent)
        self.assertTrue(S._claim_owner_alive(claim))
        self.assertIsNone(S._live_claim_pid(self.dir))    # our own engine (replica / split sibling) is not an orphan
        stale = {"host": claim["host"], "engines": [{"pid": os.getpid(), "server": None, "started": 1.0}]}
        self.assertFalse(S._claim_owner_alive(stale))
        Path(S._claim_path(self.dir)).write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "started": 1.0}),
                                                 encoding="utf-8")
        self.assertIsNone(S._live_claim_pid(self.dir))
        self.touch(tmpname(os.getpid(), 1), b"12345")
        with mock.patch.object(S, "_pid_alive", lambda pid: True):
            self.assertEqual(S.clear_stale_spill_files(self.dir), (1, 5))
        Path(S._claim_path(self.dir)).write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid()}), encoding="utf-8")
        with mock.patch.object(S, "_pid_alive", lambda pid: True):
            self.assertTrue(S._claim_owner_alive(S._read_engine_claim(self.dir)))   # no create time: conservative
            self.assertEqual(S._live_claim_pid(self.dir), os.getpid())              # server-less legacy claim = foreign orphan

    def test_clear_warns_when_a_leftover_cannot_be_removed(self):
        self.claim(999999)
        self.touch(tmpname(999999, 1), b"12345")
        out = io.StringIO()
        with mock.patch.object(S, "_pid_alive", lambda pid: False), mock.patch.object(S.os, "unlink", side_effect=PermissionError("busy")):
            with contextlib.redirect_stdout(out):
                self.assertEqual(S.clear_stale_spill_files(self.dir), (0, 0))
        self.assertIn("could not remove 1 leftover conversation-cache spill file", out.getvalue())
        self.assertEqual(len(S.spill_files(self.dir)), 1)

    def test_remove_own_spill_files_deletes_only_that_pids_temps(self):
        self.touch(tmpname(77, 1), b"12345")
        self.touch(tmpname(88, 1), b"other")
        self.touch("conv.bcs", b"final")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(S.remove_own_spill_files(self.dir, 77), (1, 5, 0))
        self.assertEqual(self.visible(), sorted([tmpname(88, 1), "conv.bcs"]))
        self.assertIn("removed 1 partial conversation-cache spill file(s) (0.0 MiB)", out.getvalue())

    def test_remove_own_spill_files_reports_a_failure(self):
        self.touch(tmpname(77, 1), b"12345")
        out = io.StringIO()
        with mock.patch.object(S.os, "unlink", side_effect=PermissionError("busy")):
            with contextlib.redirect_stdout(out):
                self.assertEqual(S.remove_own_spill_files(self.dir, 77), (0, 0, 1))
        self.assertIn("could not remove 1 partial conversation-cache spill file(s)", out.getvalue())
        self.assertEqual(len(S.spill_files(self.dir)), 1)

    def test_remove_own_spill_files_counts_a_failed_scan_as_a_failure(self):
        self.touch(tmpname(77, 1), b"12345")
        out = io.StringIO()
        with mock.patch.object(S.os, "scandir", side_effect=PermissionError("scan")):
            with contextlib.redirect_stdout(out):
                self.assertEqual(S.remove_own_spill_files(self.dir, 77), (0, 0, 1))
        self.assertIn("could not remove 1 partial conversation-cache spill file(s)", out.getvalue())
        self.assertEqual(len(S.spill_files(self.dir)), 1)

    def test_clear_does_not_treat_a_failed_scan_for_no_leftovers(self):
        self.claim(999999)
        self.touch(tmpname(999999, 1), b"12345")
        out = io.StringIO()
        def failing_scandir(d):
            raise PermissionError("scan")
        with mock.patch.object(S, "_pid_alive", lambda pid: False), mock.patch.object(S.os, "scandir", failing_scandir):
            with contextlib.redirect_stdout(out):
                self.assertEqual(S.clear_stale_spill_files(self.dir), (0, 0))
        self.assertIn("could not scan", out.getvalue())
        self.assertEqual(len(S.spill_files(self.dir)), 1)

    def test_dir_maybe_remote_mount_fallback_without_proc_mountinfo(self):
        local = "/System/Volumes/Data/conv"
        smb = "/Volumes/share/conv"
        odd = "/mnt/rclone/conv"
        mount_out = ("/dev/disk3s1 on / (apfs, local, journaled)\n"
                     "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled)\n"
                     "//u@host/share on /Volumes/share (smbfs, nodev, nosuid)\n"
                     "rclone: on /mnt/rclone (fuse.rclone, nodev, nosuid)\n")
        real_open = open

        def no_mountinfo(path, *a, **kw):
            if str(path) == "/proc/self/mountinfo":
                raise FileNotFoundError(path)
            return real_open(path, *a, **kw)

        fake_run = mock.Mock(return_value=mock.Mock(stdout=mount_out))
        with mock.patch.object(S.os, "name", "posix"), mock.patch.object(S.os.path, "realpath", lambda d: d), \
                mock.patch("builtins.open", no_mountinfo), mock.patch.object(S.subprocess, "run", fake_run):
            self.assertFalse(self._real_maybe_remote(local))
            self.assertTrue(self._real_maybe_remote(smb))
            self.assertTrue(self._real_maybe_remote(odd))
        empty_run = mock.Mock(return_value=mock.Mock(stdout=""))
        with mock.patch.object(S.os, "name", "posix"), mock.patch.object(S.os.path, "realpath", lambda d: d), \
                mock.patch("builtins.open", no_mountinfo), mock.patch.object(S.subprocess, "run", empty_run):
            self.assertTrue(self._real_maybe_remote(local))       # nothing recognized: shared

    def test_fstype_maybe_remote_only_trusts_known_local_types(self):
        for fstype in ("ext4", "xfs", "btrfs", "zfs", "f2fs", "ntfs3", "fuseblk", "overlay", "tmpfs", "apfs", "hfs"):
            self.assertFalse(S._fstype_maybe_remote(fstype), fstype)
        for fstype in ("nfs4", "cifs", "smb3", "fuse.sshfs", "sshfs", "ceph", "fuse.rclone", "fuse.unknown",
                       "unknownfs", ""):
            self.assertTrue(S._fstype_maybe_remote(fstype), fstype)


class WaitQuitSim(unittest.TestCase):
    """_wait_quit() branches on a simulated clock.  Production constants: window 20 s, stall 45 s, 16 MiB/s."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = SimClock()
        p = mock.patch.object(S, "time", self.clock)
        p.start()
        self.addCleanup(p.stop)

    def engine(self, proc, mib=12288):
        eng = object.__new__(S.StrataEngine)
        eng.proc, eng.conv_cache_mib, eng.conv_disk_dir = proc, mib, self.tmp.name
        return eng

    def script(self, events):
        sc = SpillScript(self.clock, events)
        p = mock.patch.object(S, "spill_files", sc)
        p.start()
        self.addCleanup(p.stop)
        return sc

    def test_remote_directory_is_never_probed_and_keeps_the_plain_window(self):
        proc = ClockProc(self.clock)
        eng = self.engine(proc)
        eng.conv_disk_remote = True
        sc = self.script([(self.clock.t, (("x", 1),))])
        with self.assertRaises(subprocess.TimeoutExpired):
            S.StrataEngine._wait_quit(eng)
        self.assertEqual(proc.wait_calls, [S.ENGINE_QUIT_WAIT_S])
        self.assertEqual(sc.calls, 0)

    def test_without_a_ram_cache_the_window_is_the_plain_engine_quit_wait(self):
        proc = ClockProc(self.clock)
        with self.assertRaises(subprocess.TimeoutExpired):
            S.StrataEngine._wait_quit(self.engine(proc, mib=0))
        self.assertEqual(proc.wait_calls, [S.ENGINE_QUIT_WAIT_S])

    def test_no_disk_dir_keeps_the_plain_window(self):
        proc = ClockProc(self.clock)
        eng = self.engine(proc)
        eng.conv_disk_dir = None
        with self.assertRaises(subprocess.TimeoutExpired):
            S.StrataEngine._wait_quit(eng)
        self.assertEqual(proc.wait_calls, [S.ENGINE_QUIT_WAIT_S])

    def test_engine_exiting_inside_the_window_returns_at_once(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock, exit_at=t0 + 5.0)
        self.script([(t0, ())])
        S.StrataEngine._wait_quit(self.engine(proc))
        self.assertEqual(self.clock.t, t0 + 5.0)
        self.assertEqual(proc.returncode, 0)

    def test_no_spill_file_keeps_the_plain_window_and_says_so(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)
        self.script([(t0, ())])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(subprocess.TimeoutExpired):
                S.StrataEngine._wait_quit(self.engine(proc))
        self.assertEqual(self.clock.t, t0 + 20)
        self.assertIn("no conversation-cache spill file was seen", out.getvalue())
        self.assertNotIn("did not finish", out.getvalue())

    def test_tmp_already_on_disk_and_static_gives_up_after_the_stall_window(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)
        self.script([(t0, (("conv.bcs.77.1.tmp", 50 << 20),))])      # 50 MiB partial, never changes
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(subprocess.TimeoutExpired):
                S.StrataEngine._wait_quit(self.engine(proc))
        self.assertEqual(self.clock.t, t0 + 20 + 45)
        msg = out.getvalue()
        self.assertIn("no *.tmp spill file", msg)
        self.assertIn("45 s", msg)
        self.assertIn("1 (50.0 MiB)", msg)

    def test_spill_starting_after_quit_drains_past_the_window_and_the_engine_exits(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock, exit_at=t0 + 41.0)
        self.script([(t0, ())] + growing(t0 + 1, t0 + 40.5))         # spill running 1..40 s, engine exits at 41 s
        S.StrataEngine._wait_quit(self.engine(proc))
        self.assertEqual(self.clock.t, t0 + 41.0)
        self.assertEqual(proc.returncode, 0)
        self.assertLessEqual(max(proc.wait_calls), S.ENGINE_QUIT_POLL_S)

    def test_growth_then_stall_gives_up_a_stall_window_after_the_last_change(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)
        self.script([(t0, ())] + growing(t0 + 1, t0 + 30))           # last change at 30 s, then static
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(subprocess.TimeoutExpired):
                S.StrataEngine._wait_quit(self.engine(proc))
        self.assertEqual(self.clock.t, t0 + 30 + 45)
        self.assertIn("no *.tmp spill file", out.getvalue())

    def test_production_budget_is_hard_capped_at_cache_mib_over_16_mib_s(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)                                 # never exits
        self.script([(t0, ())] + growing(t0 + 1, t0 + 2000))         # keeps growing every 0.5 s
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(subprocess.TimeoutExpired):
                S.StrataEngine._wait_quit(self.engine(proc))         # 12288 MiB / 16 MiB/s = 768 s
        self.assertEqual(self.clock.t, t0 + 768)
        self.assertIn("spill budget 768 s for the 12288 MiB parked + in-flight disk-cache bound is used up", out.getvalue())

    def test_small_budget_uses_the_same_formula(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)
        self.script([(t0, ())] + growing(t0 + 0.1, t0 + 100, every=0.1))
        with mock.patch.object(S, "ENGINE_SPILL_MIN_MIB_S", 0.05):   # 1 MiB / 0.05 = 20 s budget
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(subprocess.TimeoutExpired):
                    S.StrataEngine._wait_quit(self.engine(proc, mib=1))
        self.assertEqual(self.clock.t, t0 + 20)


class ClosePathSim(unittest.TestCase):
    """close() keeps its contract on the simulated clock: stalled spill -> terminate; drained -> clean return."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = SimClock()
        p = mock.patch.object(S, "time", self.clock)
        p.start()
        self.addCleanup(p.stop)

    def engine(self, proc):
        eng = object.__new__(S.StrataEngine)
        for k, v in dict(proc=proc, ended=False, closing=False, unloaded=False, pump=None, log=None,
                         _last_exit_code=None, progress=None, last={}, progress_ms=0, reused=0,
                         conv_cache_mib=12288, conv_disk_dir=self.tmp.name).items():
            setattr(eng, k, v)
        return eng

    def test_close_terminates_after_a_stalled_spill(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)
        sc = SpillScript(self.clock, [(t0, (("conv.bcs.77.1.tmp", 4096),))])
        with mock.patch.object(S, "spill_files", sc), contextlib.redirect_stdout(io.StringIO()):
            S.StrataEngine.close(self.engine(proc))
        self.assertTrue(proc.terminated)
        self.assertFalse(proc.killed)
        self.assertEqual(self.clock.t, t0 + 20 + 45)

    def test_close_waits_for_a_draining_spill_then_returns_when_the_engine_exits(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock, exit_at=t0 + 33.0)
        sc = SpillScript(self.clock, [(t0, ())] + growing(t0 + 1, t0 + 32.5))
        eng = self.engine(proc)
        with mock.patch.object(S, "spill_files", sc):
            S.StrataEngine.close(eng)
        self.assertEqual(self.clock.t, t0 + 33.0)
        self.assertFalse(proc.terminated)
        self.assertEqual(eng._last_exit_code, 0)

    def test_close_removes_the_stopped_engines_partial_spill_and_claim(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)                      # pid 77; never writes more -> stalls, gets terminated
        spill = Path(self.tmp.name) / tmpname(77, 1)
        spill.write_bytes(b"partial")
        claim = Path(self.tmp.name) / S._ENGINE_CLAIM_NAME
        claim.write_text(json.dumps({"host": socket.gethostname(), "pid": 77, "at": 0}), encoding="utf-8")
        sc = SpillScript(self.clock, [(t0, ((spill.name, 7),))])
        eng = self.engine(proc)
        eng._conv_disk_lock_fd = S._acquire_dir_lock(self.tmp.name)
        self.assertIsNotNone(eng._conv_disk_lock_fd)
        out = io.StringIO()
        with mock.patch.object(S, "spill_files", sc), contextlib.redirect_stdout(out):
            S.StrataEngine.close(eng)
        self.assertTrue(proc.terminated)
        self.assertFalse(spill.exists())                   # close() knows this pid just exited: safe to remove
        self.assertFalse(claim.exists())
        self.assertIsNone(eng._conv_disk_lock_fd)          # the directory lock is released with the engine gone
        self.assertIn("removed 1 partial conversation-cache spill file(s)", out.getvalue())

    def test_close_does_not_remove_spill_or_claim_without_the_directory_lock(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)
        spill = Path(self.tmp.name) / tmpname(77, 1)
        spill.write_bytes(b"partial")
        claim = Path(self.tmp.name) / S._ENGINE_CLAIM_NAME
        claim.write_text(json.dumps({"host": socket.gethostname(), "pid": 77, "at": 0}), encoding="utf-8")
        sc = SpillScript(self.clock, [(t0, ((spill.name, 7),))])
        out = io.StringIO()
        with mock.patch.object(S, "spill_files", sc), contextlib.redirect_stdout(out):
            S.StrataEngine.close(self.engine(proc))        # this server never owned the directory lock
        self.assertTrue(proc.terminated)
        self.assertTrue(spill.exists())
        self.assertTrue(claim.exists())
        self.assertNotIn("removed 1 partial", out.getvalue())

    def test_close_keeps_the_claim_when_a_spill_temp_cannot_be_removed(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock)
        spill = Path(self.tmp.name) / tmpname(77, 1)
        spill.write_bytes(b"partial")
        claim = Path(self.tmp.name) / S._ENGINE_CLAIM_NAME
        claim.write_text(json.dumps({"host": socket.gethostname(), "pid": 77, "at": 0}), encoding="utf-8")
        sc = SpillScript(self.clock, [(t0, ((spill.name, 7),))])
        eng = self.engine(proc)
        eng._conv_disk_lock_fd = S._acquire_dir_lock(self.tmp.name)
        real_unlink = os.unlink

        def unlink(path, *a, **kw):
            if str(path).endswith(spill.name):
                raise PermissionError("busy")
            return real_unlink(path, *a, **kw)

        out = io.StringIO()
        with mock.patch.object(S, "spill_files", sc), mock.patch.object(S.os, "unlink", unlink), \
                contextlib.redirect_stdout(out):
            S.StrataEngine.close(eng)
        self.assertTrue(spill.exists())
        self.assertTrue(claim.exists())                    # next start can retry under the lock
        self.assertIsNone(eng._conv_disk_lock_fd)
        self.assertIn("could not remove 1 partial conversation-cache spill file(s)", out.getvalue())

    def test_wait_quit_writes_the_claim_it_could_not_write_at_spawn(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock, exit_at=t0 + 2.0)
        sc = SpillScript(self.clock, [(t0, ())])
        eng = self.engine(proc)
        eng._conv_disk_lock_fd = S._acquire_dir_lock(self.tmp.name)
        try:
            with mock.patch.object(S, "spill_files", sc), mock.patch.object(S, "_pid_start_time", lambda pid: None):
                S.StrataEngine._wait_quit(eng)
            self.assertEqual(S._read_engine_claim(self.tmp.name),
                             {"host": socket.gethostname(), "engines": [{"pid": 77, "server": os.getpid()}]})
        finally:
            S._release_dir_lock(eng._conv_disk_lock_fd)

    def test_wait_quit_claim_records_start_time_when_known(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock, exit_at=t0 + 2.0)
        sc = SpillScript(self.clock, [(t0, ())])
        eng = self.engine(proc)
        eng._conv_disk_lock_fd = S._acquire_dir_lock(self.tmp.name)
        try:
            with mock.patch.object(S, "spill_files", sc), \
                    mock.patch.object(S, "_pid_start_time", lambda pid: 1700000000.25 if pid == 77 else None):
                S.StrataEngine._wait_quit(eng)
            self.assertEqual(S._read_engine_claim(self.tmp.name),
                             {"host": socket.gethostname(),
                              "engines": [{"pid": 77, "server": os.getpid(), "started": 1700000000.25}]})
        finally:
            S._release_dir_lock(eng._conv_disk_lock_fd)

    def test_close_cleans_the_pinned_directory_not_a_retargeted_path(self):
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        name = tmpname(77, 1)
        (Path(self.tmp.name) / name).write_bytes(b"12345")
        (Path(other.name) / name).write_bytes(b"other")
        claim = Path(self.tmp.name) / S._ENGINE_CLAIM_NAME
        claim.write_text(json.dumps({"host": socket.gethostname(), "pid": 77, "at": 0}), encoding="utf-8")
        other_claim = Path(other.name) / S._ENGINE_CLAIM_NAME
        other_claim.write_text(json.dumps({"host": socket.gethostname(), "pid": 77, "at": 0}), encoding="utf-8")
        t0 = self.clock.t
        proc = ClockProc(self.clock, exit_at=t0 + 1.0)
        eng = self.engine(proc)
        eng.conv_disk_dir = other.name                    # the configured path now resolves elsewhere (symlink retargeted)
        eng.conv_disk_dir_real = self.tmp.name            # the directory pinned (and locked) at start
        eng._conv_disk_lock_fd = S._acquire_dir_lock(self.tmp.name)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            S.StrataEngine.close(eng)
        self.assertFalse((Path(self.tmp.name) / name).exists())
        self.assertFalse(claim.exists())
        self.assertTrue((Path(other.name) / name).exists())   # another directory's live spill is never touched
        self.assertTrue(other_claim.exists())
        self.assertIsNone(eng._conv_disk_lock_fd)

    def test_close_returns_without_terminating_when_the_engine_exits_inside_the_window(self):
        t0 = self.clock.t
        proc = ClockProc(self.clock, exit_at=t0 + 3.0)
        sc = SpillScript(self.clock, [(t0, ())])
        eng = self.engine(proc)
        with mock.patch.object(S, "spill_files", sc):
            S.StrataEngine.close(eng)
        self.assertFalse(proc.terminated)
        self.assertEqual(self.clock.t, t0 + 3.0)


class StartupWiring(unittest.TestCase):
    def test_lazy_engine_records_the_spill_budget_from_its_args(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(S, "_dir_maybe_remote", lambda d: False):
            eng = S.StrataEngine("missing-executable", ["--conversation-cache-mib", "12288",
                                                        "--conversation-cache-disk-dir", tmp.name], lazy=True, env={})
        self.assertEqual((eng.conv_cache_mib, eng.conv_disk_dir), (12288 + 4096, tmp.name))
        self.assertFalse(eng.conv_disk_remote)

    def test_pin_conv_disk_paths_replaces_flag_and_env(self):
        args = ["--model", "m", "--conversation-cache-disk-dir", "L\\conv", "--max-context", "10"]
        new_args, new_env = S._pin_conv_disk_paths(args, {"STRATA_POLY_CONV_DISK_DIR": "L\\conv", "X": "1"}, "/real/conv")
        self.assertEqual(new_args, ["--model", "m", "--conversation-cache-disk-dir", "/real/conv", "--max-context", "10"])
        self.assertIsNot(new_args, args)
        self.assertEqual(new_env, {"STRATA_POLY_CONV_DISK_DIR": "/real/conv", "X": "1"})
        eq_args, _ = S._pin_conv_disk_paths(["--conversation-cache-disk-dir=L\\c"], None, "/r")
        self.assertEqual(eq_args, ["--conversation-cache-disk-dir=/r"])
        plain_env = {"A": "b"}
        same_args, same_env = S._pin_conv_disk_paths(args, plain_env, "/r")
        self.assertEqual(same_args[same_args.index("--conversation-cache-disk-dir") + 1], "/r")
        self.assertIs(same_env, plain_env)               # no disk-dir env var: env untouched
        a2, e2 = S._pin_conv_disk_paths(args, plain_env, None)
        self.assertIs(a2, args)
        self.assertIs(e2, plain_env)

    def test_start_refuses_when_a_live_engine_owns_the_conversation_disk_directory(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = S.os.path.realpath(tmp.name)
        S._write_engine_claim(path, os.getpid(), server=os.getpid() + 100000)   # a claim from another server process
        with mock.patch.object(S, "_dir_maybe_remote", lambda d: False), \
                mock.patch.object(S, "end_leftover_engines", lambda exe: None), \
                mock.patch.object(S, "popen", side_effect=AssertionError("must not spawn beside a live engine")):
            with self.assertRaises(S.EngineDied) as cm:
                S.StrataEngine("missing-executable", ["--conversation-cache-mib", "1024",
                                                      "--conversation-cache-disk-dir", path], env={})
        self.assertIn("is still running", str(cm.exception))
        fd = S._acquire_dir_lock(path)                   # the failed start released the directory lock
        self.assertIsNotNone(fd)
        S._release_dir_lock(fd)

    def test_start_refuses_when_the_conversation_disk_directory_is_locked(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(S, "_dir_maybe_remote", lambda d: False), \
                mock.patch.object(S, "end_leftover_engines", lambda exe: None), \
                mock.patch.object(S, "_acquire_dir_lock", lambda d, create=False: None), \
                mock.patch.object(S, "popen", side_effect=AssertionError("must not spawn an engine without the lock")):
            with self.assertRaises(S.EngineDied) as cm:
                S.StrataEngine("missing-executable", ["--conversation-cache-mib", "1024",
                                                      "--conversation-cache-disk-dir", tmp.name], env={})
        self.assertIn("refusing to start", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
