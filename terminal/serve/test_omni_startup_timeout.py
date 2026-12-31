"""Unit tests for `OmniSidecarClient` cold-start `READY` timeout vs steady-state RPC timeout."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.server_parts.duplex_bridges import DuplexTimeoutError, OmniSidecarClient  # noqa: E402
from serve.test_duplex_ws import _python_sidecar  # noqa: E402


class TestOmniStartupTimeout(unittest.TestCase):
    def test_partial_ready_timeout_does_not_poison_restart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            audio = Path(td) / "audio.gguf"
            audio.write_bytes(b"\x00" * 16)
            exe = Path(td) / "partial-ready"
            exe.write_text(
                "import pathlib, sys, time\n"
                "flag = pathlib.Path(__file__).with_suffix('.seen')\n"
                "if not flag.exists():\n"
                "    flag.touch()\n"
                "    sys.stdout.write('REA')\n"
                "    sys.stdout.flush()\n"
                "    time.sleep(30)\n"
                "print('READY audio=1 tts=0 t2w=0 backend=cpu', flush=True)\n"
                "sys.stdin.readline()\n",
                encoding="utf-8",
            )
            children = _python_sidecar(self, exe)
            client = OmniSidecarClient(exe, audio, None, startup_timeout_s=0.8)
            try:
                with client._lock:
                    with self.assertRaises(DuplexTimeoutError):
                        client._ensure_started_locked()
                    self.assertIsNone(client._proc)
                    self.assertIsNotNone(children[0].poll())
                    self.assertTrue(client._ensure_started_locked())
                    self.assertEqual(len(children), 2)
            finally:
                client.close()

    def test_omni_startup_timeout_defaults_and_separation(self) -> None:
        # Default startup timeout floors at 60s when startup_timeout_s is omitted.
        self.assertEqual(OmniSidecarClient(timeout_s=15.0)._startup_timeout_s, 60.0)
        self.assertEqual(OmniSidecarClient(timeout_s=90.0)._startup_timeout_s, 90.0)
        self.assertEqual(OmniSidecarClient(timeout_s=10.0, startup_timeout_s=0.25)._startup_timeout_s, 0.25)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_audio = td_path / "audio.gguf"
            fake_audio.write_bytes(b"\x00" * 16)

            # Case 1: slow READY (0.5s) succeeds under default 60s startup window even when timeout_s=0.25,
            # while subsequent slow AUDIO_ENCODE still raises DuplexTimeoutError under timeout_s=0.25.
            saw_encode = td_path / "saw_encode"
            slow_ready_exe = td_path / "strata-omni-slow-ready"
            slow_ready_exe.write_text(
                "import pathlib, sys, time\n"
                "time.sleep(0.5)\n"
                "print('READY audio=1 tts=0 t2w=0 backend=cpu', flush=True)\n"
                "for raw in sys.stdin:\n"
                "    if raw.strip().startswith('AUDIO_ENCODE'):\n"
                f"        pathlib.Path({str(saw_encode)!r}).write_text('1', encoding='utf-8')\n"
                "        time.sleep(30)\n",
                encoding="utf-8",
            )
            _python_sidecar(self, slow_ready_exe)

            omni_slow = OmniSidecarClient(slow_ready_exe, fake_audio, None, timeout_s=0.25)
            try:
                t0 = time.monotonic()
                with self.assertRaises(DuplexTimeoutError):
                    omni_slow.audio_encode(b"\x00" * 6400, reset=True)
                elapsed = time.monotonic() - t0
                self.assertTrue(saw_encode.is_file())
                self.assertGreaterEqual(elapsed, 0.5)
                self.assertLess(elapsed, 2.5)
                self.assertIsNone(omni_slow._proc)
            finally:
                omni_slow.close()

            # Case 2: hanging READY raises DuplexTimeoutError promptly under explicit startup_timeout_s=0.25
            # and terminates the child cleanly.
            pid_file = td_path / "hang_ready.pid"
            hang_ready_exe = td_path / "strata-omni-hang-ready"
            hang_ready_exe.write_text(
                "import os, pathlib, time\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            children = _python_sidecar(self, hang_ready_exe)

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
                self.assertLess(time.monotonic() - t0, 2.5)
                self.assertIsNone(omni_hang._proc)
                self.assertTrue(pid_file.is_file())
                child_pid = int(pid_file.read_text(encoding="utf-8").strip())
                self.assertEqual(children[-1].pid, child_pid)
                self.assertIsNotNone(children[-1].poll())
            finally:
                omni_hang.close()


if __name__ == "__main__":
    unittest.main()
