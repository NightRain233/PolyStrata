"""Focused tests for tools/iq_fixture.py skip exit code and deterministic output."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

IQ_FIXTURE = Path(__file__).with_name("iq_fixture.py")
EXPECTED_FORMATS = (
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_S",
    "IQ1_M",
    "IQ1_S",
    "IQ4_NL",
    "IQ4_XS",
    "Q2_0",
    "Q3_K",
)


class IqFixtureTests(unittest.TestCase):
    def test_missing_numpy_exits_3_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "numpy.py").write_text(
                "raise ModuleNotFoundError(\"No module named 'numpy'\")\n",
                encoding="utf-8",
            )
            out_dir = tmp_path / "out"
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, [str(tmp_path), env.get("PYTHONPATH")])
            )
            proc = subprocess.run(
                [sys.executable, str(IQ_FIXTURE), "--out", str(out_dir)],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
            self.assertIn("iq_fixture: missing dependency:", proc.stderr)
            self.assertIn("numpy is required.", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertFalse(out_dir.exists())

    def test_generates_deterministic_fixtures_when_numpy_present(self):
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy not installed")
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "run1"
            out2 = Path(tmp) / "run2"
            for out_dir in (out1, out2):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(IQ_FIXTURE),
                        "--out",
                        str(out_dir),
                        "--rows",
                        "8",
                        "--cols",
                        "256",
                        "--seed",
                        "7",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            for name in EXPECTED_FORMATS:
                for ext in (".bin", ".f32"):
                    f1 = out1 / f"{name}{ext}"
                    f2 = out2 / f"{name}{ext}"
                    self.assertTrue(f1.is_file(), f"missing {f1}")
                    self.assertTrue(f2.is_file(), f"missing {f2}")
                    self.assertEqual(f1.read_bytes(), f2.read_bytes(), f"{name}{ext} differed")


if __name__ == "__main__":
    unittest.main()
