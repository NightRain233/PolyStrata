"""An unpacked engine package keeps its ROCm DLLs in rocm/bin (BUILD.json lib_dirs). A run config that names the
engine's exe directly, without lib_dirs, must still start with those folders on PATH/LD_LIBRARY_PATH (#972).

    python -m pytest serve/test_engine_lib_dirs_env.py
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server


class EnginePackageLibDirsEnv(unittest.TestCase):
    def test_package_lib_dirs_are_added_from_the_exe_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rocm_bin = root / "rocm" / "bin"
            rocm_bin.mkdir(parents=True)
            exe = root / "strata-poly.exe"
            exe.write_bytes(b"")
            (root / "BUILD.json").write_text(json.dumps({"lib_dirs": ["rocm/bin"]}), encoding="utf-8")
            env = server.child_env({"exe": str(exe), "backend": "hip", "args": []})
            var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
            parts = env.get(var, "").split(os.pathsep)
            self.assertEqual(parts[:2], [str(root), str(rocm_bin)])

    def test_explicit_lib_dirs_stay_after_the_package_and_are_not_duplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp)
            root = raw_root.resolve()
            rocm_bin = raw_root / "rocm" / "bin"
            rocm_bin.mkdir(parents=True)
            other = raw_root / "extra"
            other.mkdir()
            exe = raw_root / "strata-poly.exe"
            exe.write_bytes(b"")
            (raw_root / "BUILD.json").write_text(json.dumps({"lib_dirs": ["rocm/bin"]}), encoding="utf-8")
            # Pass the resolved path alongside the raw (potentially Windows 8.3 short) exe folder to verify dedup.
            env = server.child_env({"exe": str(exe), "backend": "hip", "lib_dirs": [str(root / "rocm" / "bin"), str(other)]})
            var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
            parts = env.get(var, "").split(os.pathsep)
            self.assertEqual(parts[:3], [str(raw_root), str(rocm_bin), str(other)])
            self.assertEqual(sum(1 for p in parts if p and os.path.normcase(str(Path(p).resolve())) == os.path.normcase(str(rocm_bin.resolve()))), 1)

    def test_missing_exe_folder_is_left_unchanged(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            env = server.child_env({"exe": "/x/engine-poly/strata-poly", "backend": "cuda", "args": []})
            self.assertNotIn("/x/engine-poly", env.get("PATH" if os.name == "nt" else "LD_LIBRARY_PATH", ""))

    def test_bare_exe_folder_prepends_exe_parent_to_lib_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "strata"
            exe.write_bytes(b"")
            var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
            env = server.child_env({"exe": str(exe), "backend": "cuda", "args": []})
            parts = env.get(var, "").split(os.pathsep)
            self.assertEqual(parts[0], str(root))


if __name__ == "__main__":
    unittest.main()
