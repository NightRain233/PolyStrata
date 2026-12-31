"""Young on-disk hardware probe cache for cold GPU launches (Strata #12714).

    python -m pytest terminal/tests/terminal/test_smi_disk_cache.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import engine_component as ec  # noqa: E402


class SmiDiskCacheTest(unittest.TestCase):
    def setUp(self):
        ec._SMI_CACHE.clear()
        self.addCleanup(ec._SMI_CACHE.clear)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        self.fake_smi = self.tmp_dir / "nvidia-smi"
        self.fake_smi.write_text("#!/bin/sh\necho 8.9\n", encoding="utf-8")
        self.comp_dir = self.tmp_dir / "components"

    def _env(self, extra: dict[str, str] | None = None):
        env = {**os.environ, ec.ENV_DIR: str(self.comp_dir)}
        env.pop(ec.ENV_NO_HW_CACHE, None)
        if extra:
            env.update(extra)
        return env

    def test_cold_process_reuses_young_disk_answer_without_spawning_smi(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "8.9\n", "")

        with mock.patch.dict(os.environ, self._env(), clear=True), \
                mock.patch.object(ec, "nvidia_smi_path", return_value=str(self.fake_smi)), \
                mock.patch.object(ec.subprocess, "run", side_effect=run):
            self.assertEqual(ec.cuda_archs_present(), ["sm_89"])
            self.assertEqual(len(calls), 1)
            # Simulate a fresh cold process launch (empty in-process cache)
            ec._SMI_CACHE.clear()
            self.assertEqual(ec.cuda_archs_present(), ["sm_89"])
            self.assertEqual(len(calls), 1, "cold start should reuse young on-disk probe without calling nvidia-smi")

    def test_tool_binary_change_invalidates_disk_cache(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "8.9\n" if len(calls) == 1 else "12.0\n", "")

        with mock.patch.dict(os.environ, self._env(), clear=True), \
                mock.patch.object(ec, "nvidia_smi_path", return_value=str(self.fake_smi)), \
                mock.patch.object(ec.subprocess, "run", side_effect=run):
            self.assertEqual(ec.cuda_archs_present(), ["sm_89"])
            ec._SMI_CACHE.clear()
            # Mutate binary size -> stat fingerprint must miss
            self.fake_smi.write_text("#!/bin/sh\necho 12.0 # upgraded driver\n", encoding="utf-8")
            self.assertEqual(ec.cuda_archs_present(), ["sm_120"])
            self.assertEqual(len(calls), 2)

    def test_stale_disk_entry_or_env_disable_forces_reprobe(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "8.9\n", "")

        with mock.patch.dict(os.environ, self._env(), clear=True), \
                mock.patch.object(ec, "nvidia_smi_path", return_value=str(self.fake_smi)), \
                mock.patch.object(ec.subprocess, "run", side_effect=run):
            self.assertEqual(ec.cuda_archs_present(), ["sm_89"])
            cache_file = self.comp_dir / ec.SMI_DISK_CACHE_FILE
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            payload["fields"]["compute_cap"]["ts"] = time.time() - ec.SMI_DISK_CACHE_SECONDS - 10.0
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
            ec._SMI_CACHE.clear()
            self.assertEqual(ec.cuda_archs_present(), ["sm_89"])
            self.assertEqual(len(calls), 2)

        # STRATA_NO_HW_CACHE=1 bypasses fresh disk cache
        ec._SMI_CACHE.clear()
        with mock.patch.dict(os.environ, self._env({ec.ENV_NO_HW_CACHE: "1"}), clear=True), \
                mock.patch.object(ec, "nvidia_smi_path", return_value=str(self.fake_smi)), \
                mock.patch.object(ec.subprocess, "run", side_effect=run):
            self.assertEqual(ec.cuda_archs_present(), ["sm_89"])
            self.assertEqual(len(calls), 3)

    def test_empty_probe_never_persisted_to_disk(self):
        with mock.patch.dict(os.environ, self._env(), clear=True), \
                mock.patch.object(ec, "nvidia_smi_path", return_value=str(self.fake_smi)), \
                mock.patch.object(ec.subprocess, "run", return_value=subprocess.CompletedProcess([], 9, "", "err")):
            self.assertEqual(ec.cuda_archs_present(), [])
            self.assertFalse((self.comp_dir / ec.SMI_DISK_CACHE_FILE).exists())

    def test_corrupt_json_nan_and_bool_ts_rejected(self):
        self.comp_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.comp_dir / ec.SMI_DISK_CACHE_FILE
        fp = ec._smi_tool_fingerprint(str(self.fake_smi))
        env = self._env()

        # Corrupt JSON
        cache_file.write_text("{not-json", encoding="utf-8")
        self.assertIsNone(ec._smi_disk_read("compute_cap", str(self.fake_smi), environ=env))

        # NaN timestamp must never bypass TTL
        cache_file.write_text(
            json.dumps({"version": 1, "tool": fp, "fields": {"compute_cap": {"ts": float("nan"), "values": ["8.9"]}}}),
            encoding="utf-8",
        )
        self.assertIsNone(ec._smi_disk_read("compute_cap", str(self.fake_smi), environ=env))

        # Boolean timestamp must be rejected
        cache_file.write_text(
            json.dumps({"version": 1, "tool": fp, "fields": {"compute_cap": {"ts": True, "values": ["8.9"]}}}),
            encoding="utf-8",
        )
        self.assertIsNone(ec._smi_disk_read("compute_cap", str(self.fake_smi), environ=env))

        # +/-inf and huge int (>float max -> OverflowError) must be rejected cleanly
        for bad_ts in (float("inf"), float("-inf"), 10**400):
            cache_file.write_text(
                json.dumps({"version": 1, "tool": fp, "fields": {"compute_cap": {"ts": bad_ts, "values": ["8.9"]}}}),
                encoding="utf-8",
            )
            self.assertIsNone(ec._smi_disk_read("compute_cap", str(self.fake_smi), environ=env))

    def test_symlink_cache_file_rejected(self):
        self.comp_dir.mkdir(parents=True, exist_ok=True)
        target = self.tmp_dir / "target.json"
        fp = ec._smi_tool_fingerprint(str(self.fake_smi))
        target.write_text(
            json.dumps({"version": 1, "tool": fp, "fields": {"compute_cap": {"ts": time.time(), "values": ["8.9"]}}}),
            encoding="utf-8",
        )
        cache_file = self.comp_dir / ec.SMI_DISK_CACHE_FILE
        try:
            os.symlink(target, cache_file)
        except OSError:
            self.skipTest("symlink creation requires elevated privilege on this platform")
        env = self._env()
        self.assertIsNone(ec._smi_disk_read("compute_cap", str(self.fake_smi), environ=env))
        ec._smi_disk_write("compute_cap", ["12.0"], str(self.fake_smi), environ=env)
        self.assertIn('"8.9"', target.read_text(encoding="utf-8"))

    def test_replace_failure_leaves_no_orphan_tmp_files(self):
        env = self._env()
        with mock.patch.object(ec.os, "replace", side_effect=PermissionError("locked")), \
                mock.patch.object(ec.time, "sleep", return_value=None):
            ec._smi_disk_write("compute_cap", ["8.9"], str(self.fake_smi), environ=env)
        leftovers = list(self.comp_dir.glob("*.tmp")) if self.comp_dir.exists() else []
        self.assertEqual(leftovers, [], f"orphaned temp files left behind: {leftovers}")

    def test_concurrent_same_process_writes_succeed_cleanly(self):
        import threading
        env = self._env()
        errors: list[Exception] = []

        def worker(i: int):
            try:
                ec._smi_disk_write(f"f{i % 2}", ["8.9"], str(self.fake_smi), environ=env)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        leftovers = list(self.comp_dir.glob("*.tmp"))
        self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
