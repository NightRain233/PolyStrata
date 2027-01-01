"""Unit tests for `OmniSidecarClient` cold-start `READY` timeout vs steady-state RPC timeout."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.server_parts.duplex_bridges import (  # noqa: E402
    DuplexProtocolError,
    DuplexTimeoutError,
    OmniSidecarClient,
)


def _write_fake_omni_exe(folder: Path, py_body: str, name: str) -> Path:
    if os.name == "nt":
        py = folder / f"{name}_impl.py"
        py.write_text(py_body, encoding="utf-8")
        cmd = folder / f"{name}.cmd"
        cmd.write_text(f'@"{sys.executable}" -u "{py}" %*\r\n', encoding="utf-8")
        return cmd
    exe = folder / name
    exe.write_text(f"#!{sys.executable}\n{py_body}", encoding="utf-8")
    os.chmod(exe, 0o755)
    return exe


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.CloseHandle.restype = wintypes.BOOL

        handle = k32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = wintypes.DWORD(0)
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_is_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_is_alive(pid)


def _wait_pid_file(pid_file: Path, timeout_s: float = 3.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pid_file.is_file():
            raw = pid_file.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                return int(raw)
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for pid file {pid_file}")


def _wait_file(path: Path, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for marker file {path}")


class TestOmniStartupTimeout(unittest.TestCase):
    def test_omni_startup_timeout_defaults(self) -> None:
        # Default startup timeout floors at 60s when startup_timeout_s is omitted.
        self.assertEqual(OmniSidecarClient(timeout_s=15.0)._startup_timeout_s, 60.0)
        self.assertEqual(OmniSidecarClient(timeout_s=90.0)._startup_timeout_s, 90.0)
        self.assertEqual(OmniSidecarClient(timeout_s=10.0, startup_timeout_s=0.25)._startup_timeout_s, 0.25)

    def test_omni_startup_timeout_separation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_audio = td_path / "audio.gguf"
            fake_audio.write_bytes(b"\x00" * 16)

            # Case 1: slow READY (0.5s) succeeds under default 60s startup window even when timeout_s=0.25,
            # while subsequent slow AUDIO_ENCODE still raises DuplexTimeoutError under timeout_s=0.25.
            saw_encode = td_path / "saw_encode"
            slow_pid_file = td_path / "slow_ready.pid"
            slow_ready_exe = _write_fake_omni_exe(
                td_path,
                "import os, sys, time\n"
                f"with open({str(slow_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(os.getpid()))\n"
                "time.sleep(0.5)\n"
                "print('READY audio=1 tts=0 t2w=0 backend=cpu', flush=True)\n"
                "for raw in sys.stdin:\n"
                "    if raw.strip().startswith('AUDIO_ENCODE'):\n"
                f"        with open({str(saw_encode)!r}, 'w', encoding='utf-8') as f:\n"
                "            f.write('1')\n"
                "        time.sleep(30)\n",
                "strata-omni-slow-ready",
            )

            omni_slow = OmniSidecarClient(slow_ready_exe, fake_audio, None, timeout_s=0.25)
            try:
                t0 = time.monotonic()
                with self.assertRaises(DuplexTimeoutError):
                    omni_slow.audio_encode(b"\x00" * 6400, reset=True)
                elapsed = time.monotonic() - t0
                self.assertTrue(saw_encode.is_file())
                self.assertGreaterEqual(elapsed, 0.5)
                self.assertLess(elapsed, 5.0)
                self.assertIsNone(omni_slow._proc)
                slow_pid = _wait_pid_file(slow_pid_file, timeout_s=1.0)
                self.assertTrue(_wait_pid_dead(slow_pid, timeout_s=1.0), f"child {slow_pid} still alive")
            finally:
                omni_slow.close()

            # Case 2: hanging READY raises DuplexTimeoutError promptly under explicit startup_timeout_s=0.8
            # and terminates the child cleanly.
            pid_file = td_path / "hang_ready.pid"
            hang_ready_exe = _write_fake_omni_exe(
                td_path,
                "import os, sys, time\n"
                "if '--warmup' in sys.argv:\n"
                "    raise SystemExit(0)\n"
                f"with open({str(pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(os.getpid()))\n"
                "time.sleep(30)\n",
                "strata-omni-hang-ready",
            )
            # Warm first-exec OS scan (Gatekeeper/Defender) so startup_timeout_s=0.8 kills a hung READY, not spawn lag.
            subprocess.run([str(hang_ready_exe), "--warmup"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5.0, check=True)

            omni_hang = OmniSidecarClient(
                hang_ready_exe,
                fake_audio,
                None,
                timeout_s=10.0,
                startup_timeout_s=0.8,
            )
            try:
                t0 = time.monotonic()
                with self.assertRaises(DuplexTimeoutError):
                    omni_hang.audio_encode(b"\x00" * 6400, reset=True)
                self.assertLess(time.monotonic() - t0, 5.0)
                self.assertIsNone(omni_hang._proc)
                child_pid = _wait_pid_file(pid_file, timeout_s=1.0)
                self.assertTrue(_wait_pid_dead(child_pid, timeout_s=1.0), f"child {child_pid} still alive")
            finally:
                omni_hang.close()

    def test_omni_close_interrupts_hung_ready_and_encode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_audio = td_path / "audio.gguf"
            fake_audio.write_bytes(b"\x00" * 16)

            # Case 3a: close() from another thread promptly interrupts a hung READY.
            ready_pid_file = td_path / "close_ready.pid"
            hang_ready_exe = _write_fake_omni_exe(
                td_path,
                "import os, time\n"
                f"with open({str(ready_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(os.getpid()))\n"
                "time.sleep(30)\n",
                "strata-omni-close-ready",
            )
            omni_ready = OmniSidecarClient(
                hang_ready_exe,
                fake_audio,
                None,
                timeout_s=30.0,
                startup_timeout_s=30.0,
            )
            errs_ready: list[BaseException] = []

            def _run_ready() -> None:
                try:
                    omni_ready.audio_encode(b"\x00" * 6400, reset=True)
                except BaseException as exc:  # noqa: BLE001
                    errs_ready.append(exc)

            t_ready = threading.Thread(target=_run_ready, daemon=True)
            t_ready.start()
            try:
                ready_pid = _wait_pid_file(ready_pid_file, timeout_s=3.0)
                t0 = time.monotonic()
                omni_ready.close()
                t_ready.join(timeout=2.0)
                elapsed = time.monotonic() - t0
                self.assertFalse(t_ready.is_alive())
                self.assertLess(elapsed, 2.0)
                self.assertEqual(len(errs_ready), 1)
                self.assertIsInstance(errs_ready[0], DuplexProtocolError)
                self.assertNotIsInstance(errs_ready[0], DuplexTimeoutError)
                self.assertIsNone(omni_ready._proc)
                self.assertTrue(_wait_pid_dead(ready_pid, timeout_s=1.0), f"child {ready_pid} still alive")
                omni_ready.close()
            finally:
                omni_ready.close()
                t_ready.join(timeout=2.0)

            # Case 3b: close() from another thread promptly interrupts a hung AUDIO_ENCODE.
            enc_pid_file = td_path / "close_enc.pid"
            saw_enc = td_path / "close_saw_enc"
            hang_enc_exe = _write_fake_omni_exe(
                td_path,
                "import os, sys, time\n"
                f"with open({str(enc_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(os.getpid()))\n"
                "print('READY audio=1 tts=0 t2w=0 backend=cpu', flush=True)\n"
                "for raw in sys.stdin:\n"
                "    if raw.strip().startswith('AUDIO_ENCODE'):\n"
                f"        with open({str(saw_enc)!r}, 'w', encoding='utf-8') as f:\n"
                "            f.write('1')\n"
                "        time.sleep(30)\n",
                "strata-omni-close-enc",
            )
            omni_enc = OmniSidecarClient(
                hang_enc_exe,
                fake_audio,
                None,
                timeout_s=30.0,
                startup_timeout_s=10.0,
            )
            errs_enc: list[BaseException] = []

            def _run_enc() -> None:
                try:
                    omni_enc.audio_encode(b"\x00" * 6400, reset=True)
                except BaseException as exc:  # noqa: BLE001
                    errs_enc.append(exc)

            t_enc = threading.Thread(target=_run_enc, daemon=True)
            t_enc.start()
            try:
                enc_pid = _wait_pid_file(enc_pid_file, timeout_s=3.0)
                _wait_file(saw_enc, timeout_s=3.0)
                t0 = time.monotonic()
                omni_enc.close()
                t_enc.join(timeout=2.0)
                elapsed = time.monotonic() - t0
                self.assertFalse(t_enc.is_alive())
                self.assertLess(elapsed, 2.0)
                self.assertEqual(len(errs_enc), 1)
                self.assertIsInstance(errs_enc[0], DuplexProtocolError)
                self.assertNotIsInstance(errs_enc[0], DuplexTimeoutError)
                self.assertIsNone(omni_enc._proc)
                self.assertTrue(_wait_pid_dead(enc_pid, timeout_s=1.0), f"child {enc_pid} still alive")
                omni_enc.close()
            finally:
                omni_enc.close()
                t_enc.join(timeout=2.0)

    def test_omni_prewarm_idempotent_warm_rpc_error_swallow_and_close_hung_ready(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_audio = td_path / "audio.gguf"
            fake_audio.write_bytes(b"\x00" * 16)

            # Case 1: prewarm() is idempotent, spawns once in background, warms process before first RPC.
            spawn_log = td_path / "spawns.txt"
            warm_exe = _write_fake_omni_exe(
                td_path,
                "import struct, sys, time, urllib.parse\n"
                f"with open({str(spawn_log)!r}, 'a', encoding='utf-8') as f:\n"
                "    f.write('1\\n')\n"
                "time.sleep(0.25)\n"
                "print('READY audio=1 tts=0 t2w=0 backend=cpu pcm16=1', flush=True)\n"
                "for raw in sys.stdin:\n"
                "    toks = raw.strip().split()\n"
                "    if not toks:\n"
                "        continue\n"
                "    if toks[0] == 'AUDIO_ENCODE':\n"
                "        with open(urllib.parse.unquote(toks[3]), 'wb') as f:\n"
                "            f.write(struct.pack('<5i', 0x31455653, 10, 10, 1, 8))\n"
                "            f.write(b'\\x00' * (10 * 8 * 4))\n"
                "        print('AUDIO_OK tokens=10 kv_len=50 ms=1.00', flush=True)\n"
                "    elif toks[0] == 'QUIT':\n"
                "        print('BYE', flush=True)\n"
                "        break\n",
                "strata-omni-prewarm-ok",
            )
            omni_ok = OmniSidecarClient(warm_exe, fake_audio, None, timeout_s=5.0, startup_timeout_s=5.0)
            try:
                omni_ok.prewarm()
                first_thread = omni_ok._prewarm_thread
                self.assertIsNotNone(first_thread)
                omni_ok.prewarm()
                omni_ok.prewarm()
                self.assertIs(omni_ok._prewarm_thread, first_thread)
                assert first_thread is not None
                first_thread.join(timeout=3.0)
                self.assertFalse(first_thread.is_alive())
                self.assertIsNotNone(omni_ok._proc)
                self.assertTrue(omni_ok._supports_pcm16)

                t0 = time.monotonic()
                out_path = omni_ok.audio_encode_pcm16(b"\x00" * 3200, reset=True)
                rpc_elapsed = time.monotonic() - t0
                self.assertIsNotNone(out_path)
                self.assertLess(rpc_elapsed, 0.2)
                self.assertEqual(len(spawn_log.read_text(encoding="utf-8").splitlines()), 1)
            finally:
                omni_ok.close()

            # Case 2: prewarm() swallows startup errors quietly; subsequent real RPC retries and surfaces error.
            fail_exe = _write_fake_omni_exe(
                td_path,
                "print('ERR startup failed intentionally', flush=True)\n"
                "raise SystemExit(1)\n",
                "strata-omni-prewarm-fail",
            )
            omni_fail = OmniSidecarClient(fail_exe, fake_audio, None, timeout_s=5.0, startup_timeout_s=5.0)
            try:
                omni_fail.prewarm()
                assert omni_fail._prewarm_thread is not None
                omni_fail._prewarm_thread.join(timeout=3.0)
                self.assertFalse(omni_fail._prewarm_thread.is_alive())
                self.assertIsNone(omni_fail._proc)
                with self.assertRaises(DuplexProtocolError):
                    omni_fail.audio_encode(b"\x00" * 6400, reset=True)
            finally:
                omni_fail.close()

            # Case 3: close() interrupts a hung prewarm() READY cleanly with zero leaked child PID.
            hang_pid_file = td_path / "prewarm_hang.pid"
            hang_exe = _write_fake_omni_exe(
                td_path,
                "import os, time\n"
                f"with open({str(hang_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(os.getpid()))\n"
                "time.sleep(30)\n",
                "strata-omni-prewarm-hang",
            )
            omni_hang = OmniSidecarClient(hang_exe, fake_audio, None, timeout_s=30.0, startup_timeout_s=30.0)
            try:
                omni_hang.prewarm()
                prewarm_th = omni_hang._prewarm_thread
                self.assertIsNotNone(prewarm_th)
                child_pid = _wait_pid_file(hang_pid_file, timeout_s=3.0)
                t0 = time.monotonic()
                omni_hang.close()
                elapsed = time.monotonic() - t0
                assert prewarm_th is not None
                self.assertIsNone(omni_hang._prewarm_thread)
                self.assertFalse(prewarm_th.is_alive())
                self.assertLess(elapsed, 2.0)
                self.assertIsNone(omni_hang._proc)
                self.assertTrue(_wait_pid_dead(child_pid, timeout_s=1.0), f"child {child_pid} still alive")
            finally:
                omni_hang.close()

            # Calling prewarm() on a closed or unconfigured client is a safe no-op.
            omni_closed = OmniSidecarClient(warm_exe, fake_audio, None)
            omni_closed.close()
            omni_closed.prewarm()
            self.assertIsNone(omni_closed._prewarm_thread)

    def test_omni_prewarm_silent_crash_reaps_child_and_next_rpc_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_audio = td_path / "audio.gguf"
            fake_audio.write_bytes(b"\x00" * 16)
            crash_pid_file = td_path / "silent_crash.pid"
            crash_exe = _write_fake_omni_exe(
                td_path,
                "import os, sys\n"
                f"with open({str(crash_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(os.getpid()))\n"
                "sys.exit(1)\n",
                "strata-omni-silent-crash",
            )
            omni = OmniSidecarClient(crash_exe, fake_audio, None, timeout_s=5.0, startup_timeout_s=5.0)
            try:
                omni.prewarm()
                th = omni._prewarm_thread
                self.assertIsNotNone(th)
                assert th is not None
                th.join(timeout=3.0)
                self.assertFalse(th.is_alive())
                self.assertIsNone(omni._proc)
                crashed_pid = _wait_pid_file(crash_pid_file, timeout_s=1.0)
                self.assertTrue(_wait_pid_dead(crashed_pid, timeout_s=1.0), f"child {crashed_pid} still alive")
                if os.name != "nt":
                    # Confirm child was already reaped (no zombie left in process table).
                    with self.assertRaises(ChildProcessError):
                        os.waitpid(crashed_pid, os.WNOHANG)

                # Subsequent real RPC retries cleanly and surfaces DuplexProtocolError while leaving _proc cleared.
                with self.assertRaises(DuplexProtocolError):
                    omni.audio_encode(b"\x00" * 6400, reset=True)
                self.assertIsNone(omni._proc)
            finally:
                omni.close()

    def test_omni_prewarm_close_during_slow_startup_cleans_thread_child_and_workdir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_audio = td_path / "audio.gguf"
            fake_audio.write_bytes(b"\x00" * 16)
            slow_pid_file = td_path / "slow_prewarm.pid"
            slow_exe = _write_fake_omni_exe(
                td_path,
                "import os, time\n"
                f"with open({str(slow_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(os.getpid()))\n"
                "time.sleep(30)\n",
                "strata-omni-prewarm-slow",
            )
            omni = OmniSidecarClient(slow_exe, fake_audio, None, timeout_s=30.0, startup_timeout_s=30.0)
            try:
                omni.prewarm()
                th = omni._prewarm_thread
                self.assertIsNotNone(th)
                child_pid = _wait_pid_file(slow_pid_file, timeout_s=3.0)
                wd = omni._work_dir
                self.assertIsNotNone(wd)
                assert wd is not None
                self.assertTrue(wd.is_dir())

                t0 = time.monotonic()
                omni.close()
                elapsed = time.monotonic() - t0
                assert th is not None
                self.assertLess(elapsed, 2.0)
                self.assertIsNone(omni._prewarm_thread)
                self.assertFalse(th.is_alive())
                self.assertIsNone(omni._proc)
                self.assertIsNone(omni._work_dir)
                self.assertFalse(wd.exists(), f"leaked work_dir {wd}")
                self.assertTrue(_wait_pid_dead(child_pid, timeout_s=1.0), f"child {child_pid} still alive")
            finally:
                omni.close()


if __name__ == "__main__":
    unittest.main()
