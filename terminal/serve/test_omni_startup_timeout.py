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


if __name__ == "__main__":
    unittest.main()
