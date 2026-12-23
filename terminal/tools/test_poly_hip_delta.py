"""Windows HIP release packaging, package selection, and rollback."""
from __future__ import annotations

import io
import json
import random
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_poly_hip_release as packager
import setup
from strata_control import poly_hip_delta
from strata_control.transfer import sha256_file

OLD, NEW = "a" * 16, "b" * 16
ASSET = "strata-poly-windows-x64-hip-rdna4-{}.zip"
RUNTIME = random.Random(42).randbytes(8192)


class HipDelta(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.repo = root / "repo"
        self.repo.mkdir()
        self.engine = self.repo / setup.ENGINE_POLY_DIR
        self.release = root / "release"
        self.release.mkdir()
        self.previous = root / "previous"
        self.previous.mkdir()
        self.old = self.previous / ASSET.format(OLD)
        self.new = self.release / ASSET.format(NEW)
        self.delta = self.release / poly_hip_delta.asset_name(self.new.name, OLD)
        self.index = self.release / poly_hip_delta.RELEASE_INDEX
        self.gpu = {"arch": "gfx1200"}
        self.write_full(self.old, OLD)
        self.write_full(self.new, NEW)
        for name, value in {"ROOT": self.repo, "WIN": True, "POLY_EXE": "strata-poly.exe",
                            "POLY_PREBUILT_URL": str(self.release), "source_hash": lambda _: NEW,
                            "POLY_HIP_ASSET": "strata-poly-windows-x64-hip-{family}-{src}.zip",
                            "cpu_info": lambda: ("test CPU", True, False), "hip_runtime_beside_exe": lambda _: None}.items():
            patch = mock.patch.object(setup, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        environment = mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "1", "STRATA_SKIP_SHA256": "0"})
        environment.start()
        self.addCleanup(environment.stop)

    def write_full(self, dest, src, runtime=RUNTIME):
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("BUILD.json", json.dumps({"source": "release-hip", "backend": "hip", "platform": "windows-x64",
                                                       "family": "rdna4", "archs": ["gfx1200"], "src": src}))
            archive.writestr("strata-poly.exe", src.encode())
            archive.writestr("amdhip64_7.dll", runtime)
            archive.writestr("rocm/bin/amdhip64_7.dll", runtime)
            archive.writestr("rocm/.kpack/test.kpack", b"same library data")

    def install_old(self):
        with zipfile.ZipFile(self.old) as archive:
            archive.extractall(self.engine)

    def package(self):
        self.assertEqual(packager.main([str(self.release), "--delta-only", "--delta-from", str(self.previous), "--families", "rdna4"]), 0)

    def active(self):
        return (self.engine / "strata-poly.exe").read_text()

    def test_upgrade_keeps_runtime_and_rolls_back_the_replaced_files(self):
        self.install_old()
        self.package()
        runtime = self.engine / "rocm/bin/amdhip64_7.dll"
        before_mtime = runtime.stat().st_mtime_ns
        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)
        self.assertEqual(runtime.stat().st_mtime_ns, before_mtime)
        self.assertEqual(setup.rollback_engine(), 0)
        self.assertEqual(self.active(), OLD)
        self.assertEqual(runtime.read_bytes(), RUNTIME)
        self.assertEqual(setup.rollback_engine(), 0)
        self.assertEqual(self.active(), NEW)

    def test_both_corrupt_leaves_the_install_intact_and_can_be_retried(self):
        self.install_old()
        self.package()
        intact = self.delta.read_bytes()
        self.delta.write_bytes(intact[:-1] + bytes([intact[-1] ^ 1]))
        self.new.write_bytes(b"bad")
        self.assertFalse(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), OLD)
        self.assertFalse((self.engine / ".previous").exists())
        self.delta.write_bytes(intact)
        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)

    def test_changed_runtime_uses_the_full_archive(self):
        self.install_old()
        self.package()
        runtime = self.engine / "rocm/bin/amdhip64_7.dll"
        runtime.write_bytes(b"changed runtime")
        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)
        self.assertEqual(runtime.read_bytes(), RUNTIME)
        self.assertEqual((self.engine / ".previous/rocm/bin/amdhip64_7.dll").read_bytes(), b"changed runtime")

    def test_fresh_install_uses_full_archive_even_with_deltas(self):
        self.package()
        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)
        self.assertFalse((self.engine / ".previous").exists())

    def test_missing_delta_uses_full_archive(self):
        self.install_old()
        self.package()
        self.delta.unlink()
        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)
        self.assertTrue((self.engine / ".previous/rocm").is_dir())

    def test_without_full_digest_neither_archive_is_installed(self):
        self.install_old()
        self.package()
        poly_hip_delta.write_release_index(self.release, [self.delta])
        self.assertFalse(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), OLD)

    def test_malformed_inventory_uses_full_archive_even_with_a_matching_checksum(self):
        self.install_old()
        with zipfile.ZipFile(self.delta, "w") as archive:
            archive.writestr("DELTA.json", json.dumps({"version": 1, "unchanged": ["rocm/bin/amdhip64_7.dll"]}))
            for name in poly_hip_delta.PAYLOAD:
                archive.writestr(name, "")
        poly_hip_delta.write_release_index(self.release, [self.new, self.delta])
        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)
        self.assertTrue((self.engine / ".previous/rocm").is_dir())

    def test_release_packager_indexes_eligible_bases_and_omits_changed_runtime(self):
        eligible = "c" * 16
        self.write_full(self.old, OLD, runtime=b"new runtime")
        self.write_full(self.previous / ASSET.format(eligible), eligible)
        self.package()
        metadata = {a["name"]: a for a in json.loads(self.index.read_text())["assets"]}
        other = self.release / poly_hip_delta.asset_name(self.new.name, eligible)
        self.assertEqual(set(metadata), {self.new.name, other.name})
        self.assertEqual(metadata[other.name]["digest"], f"sha256:{sha256_file(other)}")
        self.assertEqual(metadata[other.name]["size"], other.stat().st_size)
        self.assertFalse(self.delta.exists())

    def test_github_release_indexes_both_archives_with_one_exact_tag_request(self):
        self.package()
        base = "https://github.com/example/poly/releases/download/v1.2.3/"
        rows = json.loads(self.index.read_text())["assets"]
        rows += [{"name": "bad.zip", "size": -1, "digest": "sha256:" + "f" * 64}]
        with mock.patch.object(setup, "_urlopen", return_value=io.BytesIO(json.dumps({"assets": rows}).encode())) as get:
            assets = setup._poly_hip_release_assets(base)
        self.assertEqual(get.call_count, 1)
        self.assertEqual(get.call_args.args[0].full_url, "https://api.github.com/repos/example/poly/releases/tags/v1.2.3")
        self.assertEqual(set(assets), {self.new.name, self.delta.name})

    def test_failed_swap_keeps_the_active_and_previous_engine(self):
        self.install_old()
        self.package()
        prior = self.engine / ".previous"
        prior.mkdir()
        (prior / "strata-poly.exe").write_bytes(b"earlier backup")
        real_replace = type(self.engine).replace

        def cannot_replace(path, target):
            if path.parent.name == "staged" and path.name == "strata-poly.exe":
                raise PermissionError("engine file is busy")
            return real_replace(path, target)

        with mock.patch.object(type(self.engine), "replace", cannot_replace):
            self.assertFalse(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), OLD)
        self.assertEqual((prior / "strata-poly.exe").read_bytes(), b"earlier backup")
        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)

    def _win_denied(self) -> PermissionError:
        exc = PermissionError(13, "Access is denied")
        exc.winerror = 5
        return exc

    def test_default_full_path_retries_transient_winerror5_on_rocm_replace(self):
        real_replace = type(self.engine).replace
        attempts = 0
        sleeps = []

        def flaky_rocm(path, target):
            nonlocal attempts
            if path.parent.name == "_unpack" and path.name == "rocm":
                attempts += 1
                if attempts <= 2:
                    raise self._win_denied()
            return real_replace(path, target)

        with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}), \
                mock.patch.object(setup.time, "sleep", sleeps.append), \
                mock.patch.object(type(self.engine), "replace", flaky_rocm):
            self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))

        self.assertEqual(attempts, 3)
        self.assertEqual(len(sleeps), 2)
        self.assertEqual(self.active(), NEW)
        self.assertEqual((self.engine / "rocm/bin/amdhip64_7.dll").read_bytes(), RUNTIME)
        self.assertFalse((self.engine / "_unpack").exists())

    def test_default_full_path_persistent_winerror5_cleans_unpack_and_recovers(self):
        # Fresh install (S4b): persistent WinError 5 removes _unpack and partial files, then retry succeeds
        real_replace = type(self.engine).replace
        sleeps = []

        def deny_rocm(path, target):
            if path.parent.name == "_unpack" and path.name == "rocm":
                raise self._win_denied()
            return real_replace(path, target)

        with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}), \
                mock.patch.object(setup.time, "sleep", sleeps.append), \
                mock.patch.object(type(self.engine), "replace", deny_rocm), \
                self.assertRaises(PermissionError) as ctx:
            setup.get_poly_prebuilt_hip(self.gpu)

        self.assertEqual(getattr(ctx.exception, "winerror", None), 5)
        self.assertFalse((self.engine / "_unpack").exists())
        self.assertEqual(list(self.engine.iterdir()), [])

        with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}):
            self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)
        self.assertFalse((self.engine / "_unpack").exists())

    def test_default_full_path_persistent_winerror5_preserves_existing_install_and_previous(self):
        self.install_old()
        prior = self.engine / ".previous"
        prior.mkdir()
        (prior / "strata-poly.exe").write_bytes(b"earlier backup")
        real_replace = type(self.engine).replace
        sleeps = []

        def deny_rocm(path, target):
            if path.parent.name == "_unpack" and path.name == "rocm":
                raise self._win_denied()
            return real_replace(path, target)

        with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}), \
                mock.patch.object(setup.time, "sleep", sleeps.append), \
                mock.patch.object(type(self.engine), "replace", deny_rocm), \
                self.assertRaises(PermissionError) as ctx:
            setup.get_poly_prebuilt_hip(self.gpu)

        self.assertEqual(getattr(ctx.exception, "winerror", None), 5)
        self.assertEqual(self.active(), OLD)
        self.assertEqual((self.engine / "rocm/bin/amdhip64_7.dll").read_bytes(), RUNTIME)
        self.assertEqual((prior / "strata-poly.exe").read_bytes(), b"earlier backup")
        self.assertFalse((self.engine / "_unpack").exists())

        with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}):
            self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(self.active(), NEW)
        self.assertEqual(setup.rollback_engine(), 0)
        self.assertEqual(self.active(), OLD)

    def test_opt_in_path_retries_transient_winerror5_and_cleans_staging_on_persistent_denial(self):
        self.package()
        real_replace = type(self.engine).replace
        attempts = 0
        sleeps = []

        def flaky_rocm(path, target):
            nonlocal attempts
            if path.parent.name == "staged" and path.name == "rocm":
                attempts += 1
                if attempts <= 2:
                    raise self._win_denied()
            return real_replace(path, target)

        with mock.patch.object(setup.time, "sleep", sleeps.append), \
                mock.patch.object(type(self.engine), "replace", flaky_rocm):
            self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertEqual(attempts, 3)
        self.assertEqual(self.active(), NEW)
        self.assertEqual(list(self.engine.glob(".hip-release-*")), [])

        # Persistent denial on existing install preserves active engine and .previous, leaving no .hip-release-* dirs
        for p in list(self.engine.iterdir()):
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        self.install_old()
        prior = self.engine / ".previous"
        prior.mkdir()
        (prior / "strata-poly.exe").write_bytes(b"earlier backup")
        sleeps2 = []

        def deny_exe(path, target):
            if path.parent.name == "staged" and path.name == "strata-poly.exe":
                raise self._win_denied()
            return real_replace(path, target)

        with mock.patch.object(setup.time, "sleep", sleeps2.append), \
                mock.patch.object(type(self.engine), "replace", deny_exe):
            self.assertFalse(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertGreaterEqual(len(sleeps2), 1)
        self.assertLessEqual(sum(sleeps2), 3.0)
        self.assertEqual(self.active(), OLD)
        self.assertEqual((prior / "strata-poly.exe").read_bytes(), b"earlier backup")
        self.assertEqual(list(self.engine.glob(".hip-release-*")), [])

    def test_ce1_incomplete_rollback_warns_accurately_without_false_kept_message(self):
        self.install_old()
        # Force full-archive fallback (modified runtime) so staged/ contains rocm/
        (self.engine / "rocm/bin/amdhip64_7.dll").write_bytes(b"modified")
        self.package()
        real_replace = type(self.engine).replace
        real_rmtree = shutil.rmtree
        real_iterdir = type(self.engine).iterdir
        warnings = []

        def ordered_iterdir(self_):
            items = list(real_iterdir(self_))
            if self_.name == "staged":
                items.sort(key=lambda p: (0 if p.name == "rocm" else 1, p.name))
            return iter(items)

        def fail_exe(path, target):
            if path.parent.name == "staged" and path.name == "strata-poly.exe":
                raise self._win_denied()
            return real_replace(path, target)

        def fail_rocm_rm(path, *args, **kwargs):
            if Path(path) == self.engine / "rocm":
                raise self._win_denied()
            return real_rmtree(path, *args, **kwargs)

        with mock.patch.object(setup.time, "sleep", lambda _: None), \
                mock.patch.object(setup, "warn", warnings.append), \
                mock.patch.object(type(self.engine), "iterdir", ordered_iterdir), \
                mock.patch.object(type(self.engine), "replace", fail_exe), \
                mock.patch.object(shutil, "rmtree", fail_rocm_rm):
            self.assertFalse(setup.get_poly_prebuilt_hip(self.gpu))

        self.assertFalse((self.engine / "rocm" / "rocm").exists())
        self.assertEqual((self.engine / ".previous/rocm/bin/amdhip64_7.dll").read_bytes(), b"modified")
        self.assertTrue(any("incomplete" in w.lower() for w in warnings), warnings)
        self.assertFalse(any("keeping the installed engine" in w.lower() for w in warnings), warnings)

    def _snapshot(self, folder: Path) -> dict[str, bytes]:
        return {
            p.relative_to(folder).as_posix(): p.read_bytes()
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }

    def test_pending_swap_blocks_full_and_delta_updates_before_download_then_recovers(self):
        V3 = "c" * 16
        v3_release = self.release.parent / "release_v3"
        v3_release.mkdir()
        v3_zip = v3_release / ASSET.format(V3)
        self.write_full(v3_zip, V3)
        self.assertEqual(
            packager.main([str(v3_release), "--delta-only", "--delta-from", str(self.previous), "--families", "rdna4"]),
            0,
        )
        for mode in ("phase1_e2", "phase2_d"):
            for delta_flag in ("0", "1"):
                with self.subTest(mode=mode, delta_flag=delta_flag):
                    # Reset engine-poly to clean v1 -> v2 upgrade state, then interrupt rollback into v2 -> v1
                    if self.engine.exists():
                        shutil.rmtree(self.engine)
                    self.install_old()
                    with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}):
                        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
                    self.assertEqual(self.active(), NEW)

                    prev = self.engine / ".previous"
                    swap = self.engine / ".swap"
                    real_replace = type(self.engine).replace
                    real_iterdir = type(self.engine).iterdir

                    def ordered_iterdir(self_):
                        items = list(real_iterdir(self_))
                        if self_ in (prev, swap):
                            items.sort(key=lambda p: (0 if p.name == "rocm" else (1 if p.name == "strata-poly.exe" else 2), p.name))
                        return iter(items)

                    def interrupt(self_, target):
                        dst = Path(target)
                        if mode == "phase1_e2" and (
                            (self_ == prev / "strata-poly.exe" and dst == self.engine / "strata-poly.exe")
                            or (self_ == self.engine / "rocm" and dst == prev / "rocm")
                        ):
                            raise self._win_denied()
                        if mode == "phase2_d" and self_ == swap / "strata-poly.exe" and dst == prev / "strata-poly.exe":
                            raise self._win_denied()
                        return real_replace(self_, target)

                    with mock.patch.object(setup.time, "sleep", lambda _: None), \
                            mock.patch.object(type(self.engine), "iterdir", ordered_iterdir), \
                            mock.patch.object(type(self.engine), "replace", interrupt):
                        self.assertEqual(setup.rollback_engine(), 1)

                    before_snap = self._snapshot(self.engine)
                    with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": delta_flag}), \
                            mock.patch.object(setup, "POLY_PREBUILT_URL", str(v3_release)), \
                            mock.patch.object(setup, "source_hash", lambda _: V3), \
                            mock.patch.object(setup, "download", side_effect=AssertionError("should not download")), \
                            mock.patch.object(setup, "_poly_hip_release_assets", side_effect=AssertionError("should not fetch assets")), \
                            self.assertRaises(setup.PendingRollbackError) as ctx:
                        setup.get_poly_prebuilt_hip(self.gpu)

                    self.assertEqual(self._snapshot(self.engine), before_snap)
                    self.assertFalse((self.engine / "_unpack").exists())
                    self.assertEqual(list(self.engine.glob(".hip-release-*")), [])
                    self.assertIn("--rollback-engine", str(ctx.exception))

                    # Direct _install_poly_hip_release also raises PendingRollbackError before download
                    assets = {v3_zip.name: (v3_zip.stat().st_size, sha256_file(v3_zip))}
                    with self.assertRaises(setup.PendingRollbackError) as direct_ctx:
                        setup._install_poly_hip_release(
                            self.engine, str(v3_release), v3_zip.name, V3, "rdna4", {"gfx1200"}, OLD, assets
                        )
                    self.assertEqual(self._snapshot(self.engine), before_snap)
                    self.assertEqual(list(self.engine.glob(".hip-release-*")), [])
                    self.assertIn("--rollback-engine", str(direct_ctx.exception))

                    # Recover interrupted rollback -> exact v1 in eng/, v2 in .previous/ -> update to v3 -> rollback v3 <-> v1
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertFalse(swap.exists())
                    self.assertEqual(self.active(), OLD)
                    self.assertEqual((prev / "strata-poly.exe").read_text(), NEW)

                    with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": delta_flag}), \
                            mock.patch.object(setup, "POLY_PREBUILT_URL", str(v3_release)), \
                            mock.patch.object(setup, "source_hash", lambda _: V3):
                        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
                    self.assertEqual(self.active(), V3)
                    self.assertEqual((prev / "strata-poly.exe").read_text(), OLD)
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertEqual(self.active(), OLD)
                    self.assertEqual((prev / "strata-poly.exe").read_text(), V3)

    def test_empty_stale_swap_is_auto_cleaned_before_hip_update(self):
        self.install_old()
        self.package()
        (self.engine / ".swap").mkdir()
        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
        self.assertFalse((self.engine / ".swap").exists())
        self.assertEqual(self.active(), NEW)

    def _write_poly_config(self, backend: str = "hip") -> Path:
        cfg_path = self.repo / "strata-glm.json"
        cfg = {
            "family": "glm",
            "model_name": "GLM-Test",
            "backend": backend,
            "exe": str(self.engine / "strata-poly.exe"),
            "args": ["--model", "test.gguf"],
            "gpu": 0,
            "lib_dirs": [],
        }
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        return cfg_path

    def _run_main_update(self, data_dir: Path, *, env_extra: dict[str, str], target_src: str,
                         prebuilt_url: str | None = None, allow_network: bool = False) -> tuple[int, str]:
        out_lines: list[str] = []

        def capture(msg="", *args, **kwargs):
            out_lines.append(str(msg))

        def no_net(*args, **kwargs):
            raise AssertionError(f"unexpected network call: {args} {kwargs}")

        patches = [
            mock.patch.object(sys, "argv", ["setup.py", "--update", "--yes", "--data-dir", str(data_dir)]),
            mock.patch.dict("os.environ", {"STRATA_UPDATE_PULLED": "1", **env_extra}),
            mock.patch.object(setup, "source_hash", lambda _: target_src),
            mock.patch.object(setup, "say", capture),
            mock.patch.object(setup, "ok", capture),
            mock.patch.object(setup, "warn", capture),
            mock.patch.object(setup, "pip_install", no_net if not allow_network else (lambda *a, **k: None)),
            mock.patch.object(setup, "amd_gpus", lambda: []),
            mock.patch.object(setup, "gpus", lambda: []),
            mock.patch.object(setup, "gpu_info", lambda idx=0: {"index": 0, "arch": 120, "name": "RTX Test", "vram_gb": 16.0}),
            mock.patch.object(setup, "driver_major", lambda gpu: 580),
            mock.patch.object(setup, "refresh_shared_draft_vocab", lambda *a, **k: None),
        ]
        if prebuilt_url is not None:
            patches.append(mock.patch.object(setup, "POLY_PREBUILT_URL", prebuilt_url))
        if not allow_network:
            patches.extend([
                mock.patch.object(setup.urllib.request, "urlopen", no_net),
                mock.patch.object(setup, "_urlopen", no_net),
                mock.patch.object(setup, "download", no_net),
                mock.patch.object(setup, "_poly_hip_release_assets", no_net),
            ])
        for p in patches:
            p.start()
        try:
            rc = setup.main()
        finally:
            for p in reversed(patches):
                p.stop()
        return rc, "\n".join(out_lines)

    def test_main_update_p1g_p1b_p1f_p1acd_fail_closed_with_nonzero_rc_and_zero_network(self):
        data_dir = self.release.parent / "data"
        data_dir.mkdir()
        V3 = "c" * 16
        v3_release = self.release.parent / "release_v3_main"
        v3_release.mkdir()
        v3_zip = v3_release / ASSET.format(V3)
        self.write_full(v3_zip, V3)
        self.assertEqual(
            packager.main([str(v3_release), "--delta-only", "--delta-from", str(self.previous), "--families", "rdna4"]),
            0,
        )

        # 1. P1g (same-source src == need, phase1 moved rocm/ into .swap) for DELTA=0 and DELTA=1
        for delta_flag in ("0", "1"):
            with self.subTest(case="P1g", delta=delta_flag):
                if self.engine.exists():
                    shutil.rmtree(self.engine)
                self.install_old()
                with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}):
                    self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
                swap = self.engine / ".swap"
                swap.mkdir()
                (self.engine / "rocm").replace(swap / "rocm")
                (swap / setup._ROLLBACK_STATE).write_text(
                    json.dumps({"phase": "phase1", "cur": ["BUILD.json", "rocm", "strata-poly.exe"],
                                "prev": ["BUILD.json", "rocm", "strata-poly.exe"]}),
                    encoding="utf-8",
                )
                cfg_path = self._write_poly_config("hip")
                before = self._snapshot(self.engine)
                with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": delta_flag}), \
                        mock.patch.object(setup, "source_hash", lambda _: NEW), \
                        mock.patch.object(setup, "amd_gpus", lambda: []), \
                        self.assertRaises(setup.PendingRollbackError):
                    setup.update_poly_engine(json.loads(cfg_path.read_text(encoding="utf-8")), cfg_path=cfg_path)
                rc, text = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": delta_flag}, target_src=NEW)
                self.assertEqual(rc, 1, text)
                self.assertIn("--rollback-engine engine-poly", text)
                for bad in ("up to date", "PolyStrata is updated", "Start the model", "no ready-made"):
                    self.assertNotIn(bad.lower(), text.lower(), text)
                self.assertEqual(self._snapshot(self.engine), before)
                self.assertFalse((self.engine / "_unpack").exists())
                self.assertEqual(list(self.engine.glob(".hip-release-*")), [])
                # Even without STRATA_UPDATE_PULLED=1, main --update refuses BEFORE update_pull
                if delta_flag == "0":
                    with mock.patch.object(setup, "update_pull", side_effect=AssertionError("update_pull forbidden")), \
                            mock.patch.object(sys, "argv", ["setup.py", "--update", "--yes", "--data-dir", str(data_dir)]), \
                            mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}, clear=False):
                        setup.os.environ.pop("STRATA_UPDATE_PULLED", None)
                        self.assertEqual(setup.main(), 1)

        # 2. P1b (phase1a moved BUILD.json + rocm/ into .swap; missing BUILD.json in eng/) for DELTA=0 and DELTA=1
        for delta_flag in ("0", "1"):
            with self.subTest(case="P1b", delta=delta_flag):
                if self.engine.exists():
                    shutil.rmtree(self.engine)
                self.install_old()
                with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}):
                    self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
                swap = self.engine / ".swap"
                swap.mkdir()
                (self.engine / "BUILD.json").replace(swap / "BUILD.json")
                (self.engine / "rocm").replace(swap / "rocm")
                (swap / setup._ROLLBACK_STATE).write_text(
                    json.dumps({"phase": "phase1", "cur": ["BUILD.json", "rocm", "strata-poly.exe"],
                                "prev": ["BUILD.json", "rocm", "strata-poly.exe"]}),
                    encoding="utf-8",
                )
                cfg_path = self._write_poly_config("hip")
                before = self._snapshot(self.engine)
                with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": delta_flag}), \
                        mock.patch.object(setup, "source_hash", lambda _: V3), \
                        mock.patch.object(setup, "amd_gpus", lambda: []), \
                        self.assertRaises(setup.PendingRollbackError):
                    setup.update_poly_engine(json.loads(cfg_path.read_text(encoding="utf-8")), cfg_path=cfg_path)
                rc, text = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": delta_flag}, target_src=V3,
                                                 prebuilt_url=str(v3_release))
                self.assertEqual(rc, 1, text)
                self.assertIn("--rollback-engine engine-poly", text)
                for bad in ("0.1.12", "internet connection", "up to date", "PolyStrata is updated"):
                    self.assertNotIn(bad.lower(), text.lower(), text)
                self.assertEqual(self._snapshot(self.engine), before)

        # 3. P1f (CUDA phase2 non-empty .swap: direct get_poly_prebuilt AND main --update)
        with self.subTest(case="P1f_cuda"):
            if self.engine.exists():
                shutil.rmtree(self.engine)
            self.engine.mkdir()
            (self.engine / "BUILD.json").write_text(json.dumps({
                "source": "release", "version": "0.1.40", "archs": [120], "src": OLD, "vision_src": OLD, "toolkit": 13,
            }), encoding="utf-8")
            (self.engine / "strata-poly.exe").write_bytes(b"cuda-v1")
            prev = self.engine / ".previous"
            prev.mkdir()
            swap = self.engine / ".swap"
            swap.mkdir()
            (swap / "strata-poly.exe").write_bytes(b"cuda-v2")
            (swap / setup._ROLLBACK_STATE).write_text(
                json.dumps({"phase": "phase2", "cur": ["BUILD.json", "strata-poly.exe"],
                            "prev": ["BUILD.json", "strata-poly.exe"]}),
                encoding="utf-8",
            )
            self._write_poly_config("cuda")
            before = self._snapshot(self.engine)
            with mock.patch.object(setup, "POLY_PREBUILT_URL", "https://example.invalid/releases/"), \
                    mock.patch.object(setup, "source_hash", lambda _: V3), \
                    mock.patch.object(setup, "driver_major", lambda gpu: 580), \
                    mock.patch.object(setup.urllib.request, "urlopen", side_effect=AssertionError("HEAD/GET forbidden")), \
                    mock.patch.object(setup, "download", side_effect=AssertionError("download forbidden")), \
                    self.assertRaises(setup.PendingRollbackError):
                setup.get_poly_prebuilt({"arch": 120, "archs": [120]})
            self.assertEqual(self._snapshot(self.engine), before)
            self.assertFalse((self.engine / "_unpack").exists())

            rc, text = self._run_main_update(data_dir, env_extra={}, target_src=V3,
                                             prebuilt_url="https://example.invalid/releases/")
            self.assertEqual(rc, 1, text)
            self.assertIn("--rollback-engine engine-poly", text)
            for bad in ("PolyStrata is updated", "up to date", "starting the installed one", "no ready-made"):
                self.assertNotIn(bad.lower(), text.lower(), text)
            self.assertEqual(self._snapshot(self.engine), before)
            self.assertFalse((self.engine / "_unpack").exists())

        # 4. P1a/c/d (HIP phase1 E2 + phase2 D through main --update) + full recovery chain
        for mode in ("phase1_e2", "phase2_d"):
            for delta_flag in ("0", "1"):
                with self.subTest(case=f"P1acd_{mode}", delta=delta_flag):
                    if self.engine.exists():
                        shutil.rmtree(self.engine)
                    self.install_old()
                    with mock.patch.dict("os.environ", {"STRATA_POLY_HIP_DELTA": "0"}):
                        self.assertTrue(setup.get_poly_prebuilt_hip(self.gpu))
                    prev = self.engine / ".previous"
                    swap = self.engine / ".swap"
                    real_replace = type(self.engine).replace
                    real_iterdir = type(self.engine).iterdir

                    def ordered_iterdir(self_):
                        items = list(real_iterdir(self_))
                        if self_ in (prev, swap):
                            items.sort(key=lambda p: (0 if p.name == "rocm" else (1 if p.name == "strata-poly.exe" else 2), p.name))
                        return iter(items)

                    def interrupt(self_, target):
                        dst = Path(target)
                        if mode == "phase1_e2" and (
                            (self_ == prev / "strata-poly.exe" and dst == self.engine / "strata-poly.exe")
                            or (self_ == self.engine / "rocm" and dst == prev / "rocm")
                        ):
                            raise self._win_denied()
                        if mode == "phase2_d" and self_ == swap / "strata-poly.exe" and dst == prev / "strata-poly.exe":
                            raise self._win_denied()
                        return real_replace(self_, target)

                    with mock.patch.object(setup.time, "sleep", lambda _: None), \
                            mock.patch.object(type(self.engine), "iterdir", ordered_iterdir), \
                            mock.patch.object(type(self.engine), "replace", interrupt):
                        self.assertEqual(setup.rollback_engine(), 1)

                    self._write_poly_config("hip")
                    before = self._snapshot(self.engine)
                    rc, text = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": delta_flag},
                                                     target_src=V3, prebuilt_url=str(v3_release))
                    self.assertEqual(rc, 1, text)
                    self.assertIn("--rollback-engine engine-poly", text)
                    for bad in ("no ready-made", "previously installed", "up to date", "PolyStrata is updated"):
                        self.assertNotIn(bad.lower(), text.lower(), text)
                    self.assertEqual(self._snapshot(self.engine), before)
                    self.assertFalse((self.engine / "_unpack").exists())
                    self.assertEqual(list(self.engine.glob(".hip-release-*")), [])

                    # Recovery chain: --rollback-engine -> --update -> bidirectional --rollback-engine
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertFalse(swap.exists())
                    self.assertEqual(self.active(), OLD)
                    self.assertEqual((prev / "strata-poly.exe").read_text(), NEW)

                    rc2, text2 = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": delta_flag},
                                                       target_src=V3, prebuilt_url=str(v3_release), allow_network=True)
                    self.assertEqual(rc2, 0, text2)
                    self.assertEqual(self.active(), V3)
                    self.assertEqual((prev / "strata-poly.exe").read_text(), OLD)
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertEqual(self.active(), OLD)
                    self.assertEqual((prev / "strata-poly.exe").read_text(), V3)
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertEqual(self.active(), V3)
                    self.assertEqual((prev / "strata-poly.exe").read_text(), OLD)

        # 5. Empty stale .swap auto-cleans and main --update succeeds
        with self.subTest(case="empty_stale_swap"):
            if self.engine.exists():
                shutil.rmtree(self.engine)
            self.install_old()
            (self.engine / ".swap").mkdir()
            self._write_poly_config("hip")
            rc, text = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": "1"},
                                             target_src=V3, prebuilt_url=str(v3_release), allow_network=True)
            self.assertEqual(rc, 0, text)
            self.assertFalse((self.engine / ".swap").exists())
            self.assertEqual(self.active(), V3)

        # 6. Corrupt/missing journal in non-empty .swap fails closed through main --update and preserves .swap
        with self.subTest(case="corrupt_journal_main_update"):
            if self.engine.exists():
                shutil.rmtree(self.engine)
            self.install_old()
            swap = self.engine / ".swap"
            swap.mkdir()
            (swap / "strata-poly.exe").write_bytes(b"stranded")
            (swap / setup._ROLLBACK_STATE).write_text("{corrupt", encoding="utf-8")
            self._write_poly_config("hip")
            before = self._snapshot(self.engine)
            rc, text = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": "1"},
                                             target_src=V3, prebuilt_url=str(v3_release))
            self.assertEqual(rc, 1, text)
            self.assertIn("--rollback-engine engine-poly", text)
            for bad in ("up to date", "PolyStrata is updated", "no ready-made", "previously installed"):
                self.assertNotIn(bad.lower(), text.lower(), text)
            self.assertEqual(self._snapshot(self.engine), before)

        # 7. Standard engine/ pending .swap fails closed through main --update before any network call
        with self.subTest(case="standard_engine_pending_swap"):
            if self.engine.exists():
                shutil.rmtree(self.engine)
            self.install_old()
            std_eng = self.engine.parent / "engine"
            std_eng.mkdir(exist_ok=True)
            (std_eng / ".swap").mkdir()
            (std_eng / ".swap" / "strata.exe").write_bytes(b"std-v2")
            self._write_poly_config("hip")
            before = self._snapshot(std_eng)
            try:
                rc, text = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": "0"},
                                                 target_src=V3, prebuilt_url=str(v3_release))
                self.assertEqual(rc, 1, text)
                self.assertIn("--rollback-engine engine", text)
                for bad in ("up to date", "PolyStrata is updated", "no ready-made"):
                    self.assertNotIn(bad.lower(), text.lower(), text)
                self.assertEqual(self._snapshot(std_eng), before)
            finally:
                shutil.rmtree(std_eng, ignore_errors=True)

        # 8. Non-regression without .swap: genuine self-built engine (no BUILD.json) and normal no-prebuilt
        with self.subTest(case="non_regression_self_built_no_swap"):
            if self.engine.exists():
                shutil.rmtree(self.engine)
            self.engine.mkdir()
            (self.engine / "strata-poly.exe").write_bytes(b"custom-user-build")
            self._write_poly_config("hip")
            rc, text = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": "0"},
                                             target_src=V3, prebuilt_url=str(v3_release), allow_network=True)
            self.assertEqual(rc, 0, text)
            self.assertEqual((self.engine / "strata-poly.exe").read_bytes(), b"custom-user-build")

        with self.subTest(case="non_regression_normal_no_prebuilt_no_swap"):
            if self.engine.exists():
                shutil.rmtree(self.engine)
            self.install_old()
            empty_release = self.release.parent / "empty_release"
            empty_release.mkdir(exist_ok=True)
            self._write_poly_config("hip")
            rc, text = self._run_main_update(data_dir, env_extra={"STRATA_POLY_HIP_DELTA": "0"},
                                             target_src=V3, prebuilt_url=str(empty_release), allow_network=True)
            self.assertEqual(rc, 0, text)
            self.assertIn("no ready-made", text.lower())
            self.assertEqual(self.active(), OLD)


if __name__ == "__main__":
    unittest.main()
