"""Cross-OS normalization of child_env()'s bundled library-path prepend (#972) in config snapshots.

  python -m pytest tests/snapshot/test_lib_path_normalization.py -q
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.snapshot.driver import _normalize_lib_path_env, drive  # noqa: E402
from tests.snapshot.normalize import normalize  # noqa: E402

DIRTY_LD = "/opt/hostedtoolcache/Python/3.12.16/x64/lib"


class LibPathNormalization(unittest.TestCase):
    def test_cross_os_hosts_produce_byte_identical_normalized_env(self):
        posix_world = SimpleNamespace(root=PurePosixPath("/tmp/snap"))
        win_world = SimpleNamespace(root=PureWindowsPath(r"C:\snap"))
        common = {"GGML_NO_BACKTRACE": "1", "STRATA_ROUTE_TAIL_SKIP": "0"}

        for machine_os, expected_var in (("linux", "LD_LIBRARY_PATH"), ("macos", "LD_LIBRARY_PATH"), ("windows", "PATH")):
            with self.subTest(machine_os=machine_os):
                clean_posix = normalize(
                    _normalize_lib_path_env(
                        {**common, "LD_LIBRARY_PATH": "/tmp/snap/engine"},
                        {"PATH": "/tmp/snap/engine"},
                        host_is_windows=False,
                        pathsep=":",
                        machine_os=machine_os,
                    ),
                    posix_world,
                )
                dirty_posix = normalize(
                    _normalize_lib_path_env(
                        {**common, "LD_LIBRARY_PATH": f"/tmp/snap/engine:{DIRTY_LD}"},
                        {"PATH": "/tmp/snap/engine", "LD_LIBRARY_PATH": DIRTY_LD},
                        host_is_windows=False,
                        pathsep=":",
                        machine_os=machine_os,
                    ),
                    posix_world,
                )
                win_host = normalize(
                    _normalize_lib_path_env(
                        {**common, "PATH": r"C:\snap\engine;C:\snap\engine"},
                        {"PATH": r"C:\snap\engine"},
                        host_is_windows=True,
                        pathsep=";",
                        machine_os=machine_os,
                    ),
                    win_world,
                )

                expected = dict(sorted({**common, expected_var: "<ROOT>/engine"}.items()))
                want_json = json.dumps(expected, indent=1, sort_keys=False)
                self.assertEqual(json.dumps(clean_posix, indent=1, sort_keys=False), want_json)
                self.assertEqual(json.dumps(dirty_posix, indent=1, sort_keys=False), want_json)
                self.assertEqual(json.dumps(win_host, indent=1, sort_keys=False), want_json)

    def test_multi_dir_prepend_normalizes_identically_on_windows_and_posix(self):
        posix_world = SimpleNamespace(root=PurePosixPath("/tmp/snap"))
        win_world = SimpleNamespace(root=PureWindowsPath(r"C:\snap"))

        for machine_os, expected_var in (("linux", "LD_LIBRARY_PATH"), ("windows", "PATH")):
            with self.subTest(machine_os=machine_os):
                from_posix = normalize(
                    _normalize_lib_path_env(
                        {"LD_LIBRARY_PATH": f"/tmp/snap/engine:/tmp/snap/engine/rocm/bin:{DIRTY_LD}"},
                        {"LD_LIBRARY_PATH": DIRTY_LD},
                        host_is_windows=False,
                        pathsep=":",
                        machine_os=machine_os,
                    ),
                    posix_world,
                )
                from_win = normalize(
                    _normalize_lib_path_env(
                        {"PATH": r"C:\snap\engine;C:\snap\engine\rocm\bin;C:\snap\engine"},
                        {"PATH": r"C:\snap\engine"},
                        host_is_windows=True,
                        pathsep=";",
                        machine_os=machine_os,
                    ),
                    win_world,
                )

                self.assertEqual(from_posix, {expected_var: "<ROOT>/engine:<ROOT>/engine/rocm/bin"})
                self.assertEqual(from_win, from_posix)

    def test_non_suffix_replacement_preserves_value(self):
        posix_world = SimpleNamespace(root=PurePosixPath("/tmp/snap"))
        win_world = SimpleNamespace(root=PureWindowsPath(r"C:\snap"))

        from_posix = normalize(
            _normalize_lib_path_env(
                {"LD_LIBRARY_PATH": "/tmp/snap/engine:/custom/lib"},
                {"LD_LIBRARY_PATH": "/usr/lib"},
                host_is_windows=False,
                pathsep=":",
                machine_os="linux",
            ),
            posix_world,
        )
        self.assertEqual(from_posix, {"LD_LIBRARY_PATH": "<ROOT>/engine:/custom/lib"})

        from_win = normalize(
            _normalize_lib_path_env(
                {"PATH": r"C:\snap\engine;C:\snap\engine\rocm\bin"},
                {"PATH": r"C:\Windows\System32"},
                host_is_windows=True,
                pathsep=";",
                machine_os="windows",
            ),
            win_world,
        )
        self.assertEqual(from_win, {"PATH": "<ROOT>/engine:<ROOT>/engine/rocm/bin"})

    def test_noop_when_host_var_absent(self):
        base_env_set = {"GGML_NO_BACKTRACE": "1", "STRATA_ROUTE_TAIL_SKIP": "0"}
        self.assertEqual(
            _normalize_lib_path_env(base_env_set, {"LD_LIBRARY_PATH": DIRTY_LD}, host_is_windows=False, pathsep=":", machine_os="linux"),
            base_env_set,
        )
        self.assertEqual(
            _normalize_lib_path_env(base_env_set, {"PATH": r"C:\snap\engine"}, host_is_windows=True, pathsep=";", machine_os="windows"),
            base_env_set,
        )

    def test_end_to_end_drive_ignores_dirty_host_library_path(self):
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": DIRTY_LD, "DYLD_LIBRARY_PATH": "/opt/hostedtoolcache/dyld"}):
            mac = drive("mac_small", "iq3_s", "launch")
            win = drive("strix_halo_win", "iq3_s", "launch")

        self.assertEqual(mac["engine"]["env_set"].get("LD_LIBRARY_PATH"), "<ROOT>/engine")
        self.assertNotIn("PATH", mac["engine"]["env_set"])
        self.assertNotIn("DYLD_LIBRARY_PATH", mac["engine"]["env_set"])
        self.assertNotIn("/opt/hostedtoolcache", json.dumps(mac))

        self.assertEqual(win["engine"]["env_set"].get("PATH"), "<ROOT>/engine")
        self.assertNotIn("LD_LIBRARY_PATH", win["engine"]["env_set"])
        self.assertNotIn("DYLD_LIBRARY_PATH", win["engine"]["env_set"])
        self.assertNotIn("/opt/hostedtoolcache", json.dumps(win))

    def test_macos_host_does_not_leak_darwin_into_non_mac_cells(self):
        import setup  # noqa: F401  keep module-level import on the real host platform before mocking sys.platform

        with mock.patch.object(sys, "platform", "darwin"):
            arc = drive("arc_a750", "iq3_s", "launch")
            dgx = drive("dgx_spark", "ud_iq4_xs_v31", "setup")

        self.assertIn("--experimental-speed-projection", arc["setup_args"])
        idx = arc["setup_args"].index("--experimental-speed-projection")
        self.assertEqual(arc["setup_args"][idx + 1], "off")
        self.assertEqual(arc["engine"]["env_set"].get("LD_LIBRARY_PATH"), "<ROOT>/engine")

        self.assertFalse(dgx["inputs"]["in_budget"])
        self.assertIsNone(dgx["inputs"]["ram_budget_gib"])
        self.assertEqual(dgx["engine"]["env_set"].get("LD_LIBRARY_PATH"), "<ROOT>/engine")


if __name__ == "__main__":
    unittest.main()
