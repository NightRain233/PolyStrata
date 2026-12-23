"""#899: Windows 11 + Visual Studio 18 (2026) missing Windows SDK (rc.exe / mt.exe) detection and fallback tests."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup  # noqa: E402


class WindowsSdkDetection(unittest.TestCase):
    def setUp(self):
        setup._VCVARS_SDK_CACHE.clear()

    def tearDown(self):
        setup._VCVARS_SDK_CACHE.clear()

    def _make_vs(self, root: Path, name: str, own: str, v143: str | None = None) -> Path:
        build = root / name / "VC" / "Auxiliary" / "Build"
        build.mkdir(parents=True, exist_ok=True)
        bat = build / "vcvars64.bat"
        bat.write_text("@echo off\r\n", encoding="utf-8")
        (build / "Microsoft.VCToolsVersion.default.txt").write_text(own + "\n", encoding="utf-8")
        if v143:
            (build / "Microsoft.VCToolsVersion.v143.default.txt").write_text(v143 + "\n", encoding="utf-8")
        return bat

    def _make_vswhere(self, root: Path) -> Path:
        vswhere = root / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        vswhere.parent.mkdir(parents=True, exist_ok=True)
        vswhere.write_text("", encoding="utf-8")
        return vswhere

    def test_vs18_missing_windows_sdk_fails_with_clear_hint(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self._make_vswhere(root)
            vs18 = self._make_vs(root, "VS2026", "14.51.36231", "14.44.35207")
            sdk_map = {vs18: False}

            def fake_out(cmd, **_):
                return "" if "-version" in cmd else str(root / "VS2026") + "\n"

            with mock.patch.object(setup, "WIN", True), \
                    mock.patch.object(setup, "ROOT", root), \
                    mock.patch.dict(os.environ, {"ProgramFiles(x86)": str(root)}, clear=False), \
                    mock.patch.object(setup, "out", fake_out), \
                    mock.patch.object(setup, "vcvars_has_windows_sdk", lambda v, **_: sdk_map.get(Path(v), False)), \
                    mock.patch.object(setup, "find_tool", lambda name: name), \
                    mock.patch.object(setup, "fail", side_effect=RuntimeError) as m_fail:
                os.environ.pop("STRATA_VCVARS", None)
                found = setup.find_vcvars((13, 0))
                self.assertEqual(found, vs18)
                with self.assertRaises(RuntimeError):
                    setup.cmake_build(root, root / "b", "strata-poly", [], found, "build.bat")
                msg = " ".join(str(a) for a in m_fail.call_args[0])
                self.assertIn("Windows 10/11 SDK", msg)
                self.assertIn("rc.exe", msg)
                self.assertIn("Visual Studio Installer", msg)

    def test_vs18_missing_sdk_falls_back_to_vs2022_with_sdk(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self._make_vswhere(root)
            vs18 = self._make_vs(root, "VS2026", "14.51.36231", "14.44.35207")
            vs22 = self._make_vs(root, "VS2022", "14.44.35207", "14.44.35207")
            sdk_map = {vs18: False, vs22: True}

            def fake_out(cmd, **_):
                self.assertIn("-all", cmd)
                self.assertIn("-sort", cmd)
                return f"{root / 'VS2026'}\n{root / 'VS2022'}\n"

            with mock.patch.object(setup, "WIN", True), \
                    mock.patch.dict(os.environ, {"ProgramFiles(x86)": str(root)}, clear=False), \
                    mock.patch.object(setup, "out", fake_out), \
                    mock.patch.object(setup, "vcvars_has_windows_sdk", lambda v, **_: sdk_map.get(Path(v), False)):
                os.environ.pop("STRATA_VCVARS", None)
                self.assertEqual(setup.find_vcvars(None), vs22)
                self.assertEqual(setup.find_vcvars((13, 3)), vs22)

    def test_vs18_with_windows11_sdk_succeeds(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self._make_vswhere(root)
            vs18 = self._make_vs(root, "VS2026", "14.51.36231", "14.44.35207")
            sdk_map = {vs18: True}
            ran = []

            def fake_out(cmd, **_):
                return f"{root / 'VS2026'}\n"

            with mock.patch.object(setup, "WIN", True), \
                    mock.patch.object(setup, "ROOT", root), \
                    mock.patch.dict(os.environ, {"ProgramFiles(x86)": str(root)}, clear=False), \
                    mock.patch.object(setup, "out", fake_out), \
                    mock.patch.object(setup, "vcvars_has_windows_sdk", lambda v, **_: sdk_map.get(Path(v), False)), \
                    mock.patch.object(setup, "find_tool", lambda name: name), \
                    mock.patch.object(setup, "run", lambda cmd, **_: ran.append(cmd)):
                os.environ.pop("STRATA_VCVARS", None)
                found = setup.find_vcvars((13, 3))
                self.assertEqual(found, vs18)
                setup.cmake_build(root, root / "b", "strata-poly", [], found, "build.bat")
                bat_text = (root / "build.bat").read_text(encoding="utf-8")
                self.assertIn(f'call "{vs18}" -vcvars_ver=14.44.35207 >nul || exit /b 1', bat_text)
                self.assertTrue(ran)

    def test_stratas_vcvars_override_checked_for_sdk(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            custom = self._make_vs(root, "CustomVS", "14.51.36231")

            with mock.patch.object(setup, "WIN", True), \
                    mock.patch.object(setup, "ROOT", root), \
                    mock.patch.dict(os.environ, {"STRATA_VCVARS": str(custom)}, clear=False), \
                    mock.patch.object(setup, "vcvars_has_windows_sdk", lambda v, **_: False), \
                    mock.patch.object(setup, "find_nvcc", lambda **_: (Path("nvcc.exe"), (13, 0))), \
                    mock.patch.object(setup, "fail", side_effect=RuntimeError) as m_fail:
                self.assertEqual(setup.find_vcvars((13, 0)), custom)
                with self.assertRaises(RuntimeError):
                    setup.install_build_tools({"arch": 120, "archs": [120]}, yes=True)
                msg = " ".join(str(a) for a in m_fail.call_args[0])
                self.assertIn("Windows 10/11 SDK", msg)
                self.assertIn("mt.exe", msg)

    @unittest.skipUnless(os.name == "nt", "Windows cmd.exe real-execution test")
    def test_vcvars_has_windows_sdk_real_cmd_spaces_and_parens(self):
        """Real non-mock cmd.exe probe with spaces & parentheses in Program Files (x86) path."""
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "Program Files (x86)" / "VS 18 (2026)" / "VC" / "Auxiliary" / "Build"
            root.mkdir(parents=True)
            sdk_bin = root / "sdk bin (x64)"
            sdk_bin.mkdir()
            (sdk_bin / "rc.exe").write_bytes(b"")
            (sdk_bin / "mt.exe").write_bytes(b"")

            # Positive: vcvars64.bat puts sdk_bin + System32 on PATH -> must return True
            bat_ok = root / "vcvars64.bat"
            bat_ok.write_text(
                f'@echo off\r\nset "PATH={sdk_bin};%SystemRoot%\\System32"\r\n',
                encoding="utf-8",
            )
            self.assertTrue(setup.vcvars_has_windows_sdk(bat_ok, toolset=""))
            # Second call hits in-process cache without spawning cmd.exe again.
            with mock.patch.object(setup.subprocess, "run", side_effect=AssertionError("expected cache hit")):
                self.assertTrue(setup.vcvars_has_windows_sdk(bat_ok, toolset=""))

            # Negative: vcvars64.bat strips PATH to System32 only (no rc.exe / mt.exe) -> must return False
            bat_missing = root / "vcvars64_nosdk.bat"
            bat_missing.write_text(
                '@echo off\r\nset "PATH=%SystemRoot%\\System32"\r\n',
                encoding="utf-8",
            )
            self.assertFalse(setup.vcvars_has_windows_sdk(bat_missing, toolset=""))


if __name__ == "__main__":
    unittest.main()
