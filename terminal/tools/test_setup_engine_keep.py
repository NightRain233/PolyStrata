"""#670: an engine update keeps the engine it replaces in engine/.previous (one generation), the swap is all or
nothing, and `setup.py --rollback-engine` puts the kept one back.

    python -m unittest tools.test_setup_engine_keep
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402


def engine(folder: Path, version: str, exe: bytes) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "BUILD.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    (folder / "strata.exe").write_bytes(exe)
    (folder / "lib").mkdir(exist_ok=True)
    (folder / "lib" / "x.dll").write_bytes(exe)


def win_access_denied(message: str = "Access is denied") -> PermissionError:
    exc = PermissionError(13, message)
    exc.winerror = 5
    return exc


class KeepPrevious(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.eng = self.root / "engine"
        self.new = self.eng / "_unpack"

    def test_the_replaced_engine_is_kept_and_rolled_back(self):
        engine(self.eng, "0.1.39", b"old")
        engine(self.new, "0.1.40", b"new")
        setup.install_unpacked(self.new, self.eng)
        self.assertEqual((self.eng / "strata.exe").read_bytes(), b"new")
        self.assertEqual(setup.engine_version_of(self.eng), "0.1.40")
        prev = self.eng / ".previous"
        self.assertEqual((prev / "strata.exe").read_bytes(), b"old")
        self.assertEqual((prev / "lib" / "x.dll").read_bytes(), b"old")
        self.assertEqual(setup.engine_version_of(prev), "0.1.39")
        with mock.patch.object(setup, "ROOT", self.root):
            self.assertEqual(setup.rollback_engine(), 0)
            self.assertEqual((self.eng / "strata.exe").read_bytes(), b"old")
            self.assertEqual(setup.engine_version_of(self.eng), "0.1.39")
            self.assertEqual(setup.engine_version_of(prev), "0.1.40")     # forward again
            self.assertEqual(setup.rollback_engine(), 0)
            self.assertEqual((self.eng / "strata.exe").read_bytes(), b"new")

    def test_previous_keeps_its_build_json_after_get_prebuilt_moved_it_aside(self):
        """get_prebuilt takes the old BUILD.json out of the way (BUILD.json.prev) before the unpack, so the
        engine kept in .previous still says its version instead of '?'."""
        engine(self.eng, "0.1.39", b"old")
        (self.eng / "BUILD.json").replace(self.eng / "BUILD.json.prev")
        engine(self.new, "0.1.40", b"new")
        setup.install_unpacked(self.new, self.eng)
        self.assertEqual(setup.engine_version_of(self.eng / ".previous"), "0.1.39")
        self.assertFalse((self.eng / "BUILD.json.prev").exists())
        self.assertEqual(setup.engine_version_of(self.eng), "0.1.40")

    def test_poly_only_install_rolls_back_in_its_own_directory(self):
        for name in (setup.ENGINE_POLY_DIR, setup.OLD_ENGINE_POLY_DIR):
            with self.subTest(layout=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                eng = root / name
                new = eng / "_unpack"
                exe = setup.POLY_EXE if name == setup.ENGINE_POLY_DIR else setup.OLD_POLY_EXE
                for folder, version, contents in ((eng, "0.1.39", b"old"), (new, "0.1.40", b"new")):
                    engine(folder, version, contents)
                    (folder / "strata.exe").rename(folder / exe)
                setup.install_unpacked(new, eng)
                with mock.patch.object(setup, "ROOT", root):
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertEqual((eng / exe).read_bytes(), b"old")
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertEqual((eng / exe).read_bytes(), b"new")

    def test_mixed_install_requires_a_target_and_only_swaps_that_target(self):
        poly = self.root / setup.ENGINE_POLY_DIR
        for folder in (self.eng, poly):
            engine(folder, "0.1.39", b"old")
            engine(folder / "_unpack", "0.1.40", b"new")
            setup.install_unpacked(folder / "_unpack", folder)
        with mock.patch.object(setup, "ROOT", self.root):
            self.assertEqual(setup.rollback_engine(), 1)
            self.assertEqual(setup.engine_version_of(self.eng), "0.1.40")
            self.assertEqual(setup.engine_version_of(poly), "0.1.40")
            self.assertEqual(setup.rollback_engine(target=setup.ENGINE_POLY_DIR), 0)
            self.assertEqual(setup.engine_version_of(self.eng), "0.1.40")
            self.assertEqual(setup.engine_version_of(poly), "0.1.39")

    def test_explicit_cuda12_preserves_its_engine_choice(self):
        cuda12 = self.root / setup.ENGINE12_DIR
        poly = self.root / setup.ENGINE_POLY_DIR
        for folder in (cuda12, poly):
            engine(folder, "0.1.39", b"old")
            engine(folder / "_unpack", "0.1.40", b"new")
            setup.install_unpacked(folder / "_unpack", folder)
        with mock.patch.object(setup, "ROOT", self.root):
            self.assertEqual(setup.rollback_engine(12), 0)
            self.assertEqual(setup.engine_version_of(cuda12), "0.1.39")
            self.assertEqual(setup.engine_version_of(poly), "0.1.40")

    def test_one_generation_only(self):
        engine(self.eng, "0.1.38", b"a")
        for version, exe in (("0.1.39", b"b"), ("0.1.40", b"c")):
            engine(self.new, version, exe)
            setup.install_unpacked(self.new, self.eng)
            for p in self.new.iterdir():          # (get_prebuilt removes what is left of the unpack)
                p.unlink() if p.is_file() else None
        self.assertEqual(setup.engine_version_of(self.eng / ".previous"), "0.1.39")

    def test_a_first_install_keeps_nothing(self):
        self.eng.mkdir()
        engine(self.new, "0.1.40", b"new")
        setup.install_unpacked(self.new, self.eng)
        self.assertEqual((self.eng / "strata.exe").read_bytes(), b"new")
        self.assertFalse((self.eng / ".previous").exists())
        with mock.patch.object(setup, "ROOT", self.root):
            self.assertEqual(setup.rollback_engine(), 1)

    def test_a_failure_part_way_leaves_the_old_engine_whole(self):
        engine(self.eng, "0.1.39", b"old")
        engine(self.new, "0.1.40", b"new")
        real = Path.replace
        calls = []

        def flaky(self_, target):
            calls.append(self_.name)
            if len(calls) == 2:
                raise PermissionError("held open")
            return real(self_, target)

        with mock.patch.object(Path, "replace", flaky), self.assertRaises(OSError):
            setup.install_unpacked(self.new, self.eng)
        self.assertEqual((self.eng / "strata.exe").read_bytes(), b"old")
        self.assertEqual((self.eng / "lib" / "x.dll").read_bytes(), b"old")
        self.assertEqual(setup.engine_version_of(self.eng), "0.1.39")
        self.assertFalse((self.eng / ".previous").exists())

    def test_win_access_denied_transient_retry_recovers_and_skips_retry_off_windows(self):
        self.eng.mkdir()
        engine(self.new, "0.1.40", b"new")
        (self.new / "rocm" / "bin").mkdir(parents=True)
        (self.new / "rocm" / "bin" / "amdhip64_7.dll").write_bytes(b"hip-runtime")
        real = Path.replace
        attempts = 0
        sleeps = []

        def flaky_rocm(self_, target):
            nonlocal attempts
            if self_.parent == self.new and self_.name == "rocm":
                attempts += 1
                if attempts <= 2:
                    raise win_access_denied()
            return real(self_, target)

        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.time, "sleep", sleeps.append), \
                mock.patch.object(Path, "replace", flaky_rocm):
            setup.install_unpacked(self.new, self.eng)

        self.assertEqual(attempts, 3)
        self.assertEqual(len(sleeps), 2)
        self.assertEqual((self.eng / "rocm" / "bin" / "amdhip64_7.dll").read_bytes(), b"hip-runtime")
        self.assertEqual(setup.engine_version_of(self.eng), "0.1.40")
        self.assertFalse((self.eng / ".previous").exists())

        # Non-Windows must not retry or sleep even if an exception carries winerror=5
        eng2 = self.root / "engine-posix"
        eng2.mkdir()
        unpack2 = eng2 / "_unpack"
        engine(unpack2, "0.1.40", b"new")
        posix_sleeps = []
        posix_attempts = 0

        def always_denied(self_, target):
            nonlocal posix_attempts
            if self_.parent == unpack2 and self_.name == "strata.exe":
                posix_attempts += 1
                raise win_access_denied()
            return real(self_, target)

        with mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup.time, "sleep", posix_sleeps.append), \
                mock.patch.object(Path, "replace", always_denied), \
                self.assertRaises(PermissionError) as ctx:
            setup.install_unpacked(unpack2, eng2)

        self.assertEqual(getattr(ctx.exception, "winerror", None), 5)
        self.assertEqual(posix_attempts, 1)
        self.assertEqual(posix_sleeps, [])

    def test_win_access_denied_persistent_fails_bounded_and_cleans_fresh_install(self):
        self.eng.mkdir()
        engine(self.new, "0.1.40", b"new")
        (self.new / "rocm").mkdir()
        (self.new / "rocm" / "rt.dll").write_bytes(b"rt")
        real = Path.replace
        rocm_attempts = 0
        sleeps = []

        def deny_rocm(self_, target):
            nonlocal rocm_attempts
            if self_.parent == self.new and self_.name == "rocm":
                rocm_attempts += 1
                raise win_access_denied()
            return real(self_, target)

        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.time, "sleep", sleeps.append), \
                mock.patch.object(Path, "replace", deny_rocm), \
                self.assertRaises(PermissionError) as ctx:
            setup.install_unpacked(self.new, self.eng)

        self.assertEqual(getattr(ctx.exception, "winerror", None), 5)
        self.assertGreaterEqual(rocm_attempts, 2)
        self.assertLessEqual(rocm_attempts, 8)
        self.assertLessEqual(sum(sleeps), 3.0)
        self.assertEqual([p.name for p in self.eng.iterdir() if p != self.new], [])
        self.assertFalse((self.eng / ".previous").exists())

        # Fresh retry after failure succeeds cleanly
        engine(self.new, "0.1.40", b"new")
        (self.new / "rocm").mkdir(exist_ok=True)
        (self.new / "rocm" / "rt.dll").write_bytes(b"rt")
        setup.install_unpacked(self.new, self.eng)
        self.assertEqual(setup.engine_version_of(self.eng), "0.1.40")
        self.assertEqual((self.eng / "rocm" / "rt.dll").read_bytes(), b"rt")

    def test_failed_update_preserves_existing_previous_backup_and_recovers_on_retry(self):
        engine(self.eng, "0.1.38", b"oldest")
        engine(self.new, "0.1.39", b"old")
        setup.install_unpacked(self.new, self.eng)
        self.assertEqual(setup.engine_version_of(self.eng / ".previous"), "0.1.38")

        engine(self.new, "0.1.40", b"new")
        real = Path.replace
        sleeps = []

        def deny_lib(self_, target):
            if self_.parent == self.new and self_.name == "lib":
                raise win_access_denied()
            return real(self_, target)

        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.time, "sleep", sleeps.append), \
                mock.patch.object(Path, "replace", deny_lib), \
                self.assertRaises(PermissionError) as ctx:
            setup.install_unpacked(self.new, self.eng)

        self.assertEqual(getattr(ctx.exception, "winerror", None), 5)
        self.assertEqual(setup.engine_version_of(self.eng), "0.1.39")
        self.assertEqual((self.eng / "strata.exe").read_bytes(), b"old")
        self.assertEqual((self.eng / "lib" / "x.dll").read_bytes(), b"old")
        self.assertEqual(setup.engine_version_of(self.eng / ".previous"), "0.1.38")
        self.assertEqual((self.eng / ".previous" / "strata.exe").read_bytes(), b"oldest")
        self.assertEqual([p.name for p in self.eng.glob(".previous-bak-*")], [])

        # Retry update and rollback both work cleanly after the failed attempt
        engine(self.new, "0.1.40", b"new")
        setup.install_unpacked(self.new, self.eng)
        self.assertEqual(setup.engine_version_of(self.eng), "0.1.40")
        self.assertEqual(setup.engine_version_of(self.eng / ".previous"), "0.1.39")
        with mock.patch.object(setup, "ROOT", self.root):
            self.assertEqual(setup.rollback_engine(), 0)
            self.assertEqual(setup.engine_version_of(self.eng), "0.1.39")
            self.assertEqual((self.eng / "strata.exe").read_bytes(), b"old")

    def _make_hip_tree(self, folder: Path, version: str, exe_bytes: bytes, dll_name: str, dll_bytes: bytes) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "BUILD.json").write_text(json.dumps({"version": version}), encoding="utf-8")
        (folder / "strata-poly.exe").write_bytes(exe_bytes)
        (folder / "rocm").mkdir(exist_ok=True)
        (folder / "rocm" / dll_name).write_bytes(dll_bytes)

    def test_ce1_blocked_rollback_never_nests_rocm_and_preserves_previous(self):
        for has_prior in (False, True):
            with self.subTest(has_prior=has_prior), tempfile.TemporaryDirectory() as tmp:
                eng = Path(tmp) / "engine-poly"
                unpack = eng / "_unpack"
                if has_prior:
                    self._make_hip_tree(eng / ".previous", "v0", b"v0-exe", "v0.dll", b"v0-rocm")
                self._make_hip_tree(eng, "v1", b"v1-exe", "old.dll", b"v1-rocm")
                self._make_hip_tree(unpack, "v2", b"v2-exe", "new.dll", b"v2-rocm")

                real_replace = Path.replace
                real_rmtree = shutil.rmtree
                real_iterdir = Path.iterdir

                def ordered_iterdir(self_):
                    items = list(real_iterdir(self_))
                    if self_ == unpack:
                        items.sort(key=lambda p: (0 if p.name == "rocm" else 1, p.name))
                    return iter(items)

                def fail_exe_replace(self_, target):
                    if self_.parent == unpack and self_.name == "strata-poly.exe":
                        raise win_access_denied("Access is denied on strata-poly.exe")
                    return real_replace(self_, target)

                def fail_rocm_rmtree(path, *args, **kwargs):
                    if Path(path) == eng / "rocm":
                        raise win_access_denied("Access is denied removing eng/rocm")
                    return real_rmtree(path, *args, **kwargs)

                with mock.patch.object(setup, "WIN", True), \
                        mock.patch.object(setup.time, "sleep", lambda _: None), \
                        mock.patch.object(Path, "iterdir", ordered_iterdir), \
                        mock.patch.object(Path, "replace", fail_exe_replace), \
                        mock.patch.object(shutil, "rmtree", fail_rocm_rmtree), \
                        self.assertRaises(setup.IncompleteRollbackError):
                    setup.install_unpacked(unpack, eng)

                # Never nest eng/rocm/rocm; un-restored v1 rocm stays preserved in eng/.previous/rocm
                self.assertFalse((eng / "rocm" / "rocm").exists())
                self.assertEqual((eng / "rocm" / "new.dll").read_bytes(), b"v2-rocm")
                self.assertEqual((eng / ".previous" / "rocm" / "old.dll").read_bytes(), b"v1-rocm")
                self.assertEqual((eng / "strata-poly.exe").read_bytes(), b"v1-exe")
                self.assertEqual(setup.engine_version_of(eng), "v1")
                if has_prior:
                    stashes = list(eng.glob(".previous-bak-*"))
                    self.assertEqual(len(stashes), 1)
                    self.assertEqual((stashes[0] / ".previous" / "rocm" / "v0.dll").read_bytes(), b"v0-rocm")

    def test_ce1_blocked_file_unlink_still_restores_other_entries(self):
        self._make_hip_tree(self.eng, "v1", b"v1-exe", "old.dll", b"v1-rocm")
        self._make_hip_tree(self.new, "v2", b"v2-exe", "new.dll", b"v2-rocm")
        real_replace = Path.replace
        real_unlink = Path.unlink
        real_iterdir = Path.iterdir

        def ordered_iterdir(self_):
            items = list(real_iterdir(self_))
            if self_ == self.new:
                items.sort(key=lambda p: (0 if p.name == "BUILD.json" else (1 if p.name == "strata-poly.exe" else 2), p.name))
            return iter(items)

        def fail_rocm_replace(self_, target):
            if self_.parent == self.new and self_.name == "rocm":
                raise win_access_denied("Access is denied on rocm")
            return real_replace(self_, target)

        def fail_build_unlink(self_, *args, **kwargs):
            if self_ == self.eng / "BUILD.json":
                raise win_access_denied("Access is denied unlinking BUILD.json")
            return real_unlink(self_, *args, **kwargs)

        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.time, "sleep", lambda _: None), \
                mock.patch.object(Path, "iterdir", ordered_iterdir), \
                mock.patch.object(Path, "replace", fail_rocm_replace), \
                mock.patch.object(Path, "unlink", fail_build_unlink), \
                self.assertRaises(setup.IncompleteRollbackError):
            setup.install_unpacked(self.new, self.eng)

        # Unblocked entries (rocm and strata-poly.exe) were still restored; blocked BUILD.json kept in .previous
        self.assertEqual((self.eng / "rocm" / "old.dll").read_bytes(), b"v1-rocm")
        self.assertEqual((self.eng / "strata-poly.exe").read_bytes(), b"v1-exe")
        self.assertEqual((self.eng / ".previous" / "BUILD.json").read_text(encoding="utf-8"), json.dumps({"version": "v1"}))

    def test_ce2_rollback_engine_modes_a_b_c_d_and_blocked_undo_never_lose_swap(self):
        modes = ("mode_a", "mode_b", "mode_b_blocked_undo", "mode_c", "mode_d")
        for mode in modes:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                eng = root / setup.ENGINE_POLY_DIR
                self._make_hip_tree(eng / ".previous", "v1", b"v1-exe", "v1.dll", b"v1-rocm")
                self._make_hip_tree(eng, "v2", b"v2-exe", "v2.dll", b"v2-rocm")

                real_replace = Path.replace
                real_move = shutil.move
                real_iterdir = Path.iterdir
                swap = eng / ".swap"
                prev = eng / ".previous"
                injected = False

                def ordered_iterdir(self_):
                    items = list(real_iterdir(self_))
                    if self_ in (prev, swap):
                        items.sort(key=lambda p: (0 if p.name == "rocm" else (1 if p.name == "strata-poly.exe" else 2), p.name))
                    return iter(items)

                def should_fail(src: Path, dst: Path) -> bool:
                    nonlocal injected
                    if mode == "mode_a" and src == eng / "strata-poly.exe" and dst == swap / "strata-poly.exe":
                        return True
                    if mode == "mode_b" and src == prev / "rocm" and dst == eng / "rocm":
                        return True
                    if mode == "mode_b_blocked_undo":
                        if (src == prev / "rocm" and dst == eng / "rocm") or (src == swap / "rocm" and dst == eng / "rocm"):
                            return True
                    if mode == "mode_c" and src == swap / "rocm" and dst == prev / "rocm":
                        return True
                    if mode == "mode_d" and src == swap / "strata-poly.exe" and dst == prev / "strata-poly.exe":
                        return True
                    return False

                def flaky_replace(self_, target):
                    nonlocal injected
                    if should_fail(self_, Path(target)):
                        injected = True
                        raise win_access_denied(f"denied {self_} -> {target}")
                    return real_replace(self_, target)

                def flaky_move(src, dst, *args, **kwargs):
                    nonlocal injected
                    if should_fail(Path(src), Path(dst)):
                        injected = True
                        raise win_access_denied(f"denied {src} -> {dst}")
                    return real_move(src, dst, *args, **kwargs)

                with mock.patch.object(setup, "ROOT", root), \
                        mock.patch.object(setup, "WIN", True), \
                        mock.patch.object(setup.time, "sleep", lambda _: None), \
                        mock.patch.object(Path, "iterdir", ordered_iterdir), \
                        mock.patch.object(Path, "replace", flaky_replace), \
                        mock.patch.object(shutil, "move", flaky_move):
                    try:
                        rc1 = setup.rollback_engine()
                    except PermissionError:
                        rc1 = 1

                self.assertTrue(injected, f"fault did not trigger for {mode}")
                self.assertEqual(rc1, 1)

                # Run 2 with fault cleared: must complete rollback with ZERO lost files and ZERO hybrid eng/
                with mock.patch.object(setup, "ROOT", root), \
                        mock.patch.object(setup, "WIN", True), \
                        mock.patch.object(setup.time, "sleep", lambda _: None):
                    rc2 = setup.rollback_engine()

                self.assertEqual(rc2, 0)
                self.assertFalse(swap.exists())
                self.assertEqual(setup.engine_version_of(eng), "v1")
                self.assertEqual((eng / "strata-poly.exe").read_bytes(), b"v1-exe")
                self.assertEqual((eng / "rocm" / "v1.dll").read_bytes(), b"v1-rocm")
                self.assertFalse((eng / "rocm" / "v2.dll").exists())
                self.assertEqual(setup.engine_version_of(prev), "v2")
                self.assertEqual((prev / "strata-poly.exe").read_bytes(), b"v2-exe")
                self.assertEqual((prev / "rocm" / "v2.dll").read_bytes(), b"v2-rocm")
                self.assertFalse((prev / "rocm" / "v1.dll").exists())

    def test_ce2_ambiguous_swap_is_never_deleted(self):
        eng = self.root / setup.ENGINE_POLY_DIR
        self._make_hip_tree(eng, "v2", b"v2-exe", "v2.dll", b"v2-rocm")
        self._make_hip_tree(eng / ".previous", "v1", b"v1-exe", "v1.dll", b"v1-rocm")
        self._make_hip_tree(eng / ".swap", "v3", b"v3-exe", "v3.dll", b"v3-rocm")
        with mock.patch.object(setup, "ROOT", self.root):
            self.assertEqual(setup.rollback_engine(), 1)
        self.assertEqual((eng / ".swap" / "rocm" / "v3.dll").read_bytes(), b"v3-rocm")

    def test_ce2_mode_e2_partial_undo_rocm_lock_recovers_without_hybrid_corruption(self):
        eng = self.root / setup.ENGINE_POLY_DIR
        prev = eng / ".previous"
        swap = eng / ".swap"
        self._make_hip_tree(prev, "v1", b"v1-exe", "v1.dll", b"v1-rocm")
        self._make_hip_tree(eng, "v2", b"v2-exe", "v2.dll", b"v2-rocm")

        real_replace = Path.replace
        real_iterdir = Path.iterdir

        def ordered_iterdir(self_):
            items = list(real_iterdir(self_))
            if self_ in (prev, swap):
                items.sort(key=lambda p: (0 if p.name == "rocm" else (1 if p.name == "strata-poly.exe" else 2), p.name))
            return iter(items)

        def fail_e2(self_, target):
            dst = Path(target)
            # Phase 1b fails on strata-poly.exe after rocm moved to eng; undo fails ONLY on eng/rocm -> prev/rocm
            if (self_ == prev / "strata-poly.exe" and dst == eng / "strata-poly.exe") or (
                self_ == eng / "rocm" and dst == prev / "rocm"
            ):
                raise win_access_denied(f"denied {self_} -> {dst}")
            return real_replace(self_, target)

        with mock.patch.object(setup, "ROOT", self.root), \
                mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.time, "sleep", lambda _: None), \
                mock.patch.object(Path, "iterdir", ordered_iterdir), \
                mock.patch.object(Path, "replace", fail_e2):
            rc1 = setup.rollback_engine()

        self.assertEqual(rc1, 1)
        self.assertTrue((swap / "rocm" / "v2.dll").exists())

        # Run 2 with fault cleared must undo partial Phase 1 cleanly and complete rollback to pure v1 / pure v2
        with mock.patch.object(setup, "ROOT", self.root), \
                mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.time, "sleep", lambda _: None):
            rc2 = setup.rollback_engine()

        self.assertEqual(rc2, 0)
        self.assertFalse(swap.exists())
        self.assertEqual(setup.engine_version_of(eng), "v1")
        self.assertEqual((eng / "strata-poly.exe").read_bytes(), b"v1-exe")
        self.assertEqual((eng / "rocm" / "v1.dll").read_bytes(), b"v1-rocm")
        self.assertFalse((eng / "rocm" / "v2.dll").exists())
        self.assertEqual(setup.engine_version_of(prev), "v2")
        self.assertEqual((prev / "strata-poly.exe").read_bytes(), b"v2-exe")
        self.assertEqual((prev / "rocm" / "v2.dll").read_bytes(), b"v2-rocm")
        self.assertFalse((prev / "rocm" / "v1.dll").exists())

    def test_ce2_mode_e3_asymmetric_prev_only_strata_kq_recovers_cleanly(self):
        eng = self.root / setup.ENGINE_POLY_DIR
        prev = eng / ".previous"
        swap = eng / ".swap"
        self._make_hip_tree(prev, "v1", b"v1-exe", "v1.dll", b"v1-rocm")
        (prev / "strata_kq.dll").write_bytes(b"v1-kq")
        self._make_hip_tree(eng, "v2", b"v2-exe", "v2.dll", b"v2-rocm")

        real_replace = Path.replace
        real_iterdir = Path.iterdir

        def ordered_iterdir(self_):
            items = list(real_iterdir(self_))
            if self_ in (prev, swap):
                order = {"rocm": 0, "strata-poly.exe": 1, "BUILD.json": 2, "strata_kq.dll": 3}
                items.sort(key=lambda p: (order.get(p.name, 9), p.name))
            return iter(items)

        def fail_e3(self_, target):
            dst = Path(target)
            # Phase 1b fails last on asymmetric prev-only strata_kq.dll, and undo is blocked
            if self_ == prev / "strata_kq.dll" and dst == eng / "strata_kq.dll":
                raise win_access_denied("denied prev->eng strata_kq.dll")
            if self_.parent == eng and dst.parent == prev:
                raise win_access_denied(f"denied undo {self_} -> {dst}")
            return real_replace(self_, target)

        with mock.patch.object(setup, "ROOT", self.root), \
                mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.time, "sleep", lambda _: None), \
                mock.patch.object(Path, "iterdir", ordered_iterdir), \
                mock.patch.object(Path, "replace", fail_e3):
            rc1 = setup.rollback_engine()

        self.assertEqual(rc1, 1)

        with mock.patch.object(setup, "ROOT", self.root), \
                mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.time, "sleep", lambda _: None):
            rc2 = setup.rollback_engine()

        self.assertEqual(rc2, 0)
        self.assertFalse(swap.exists())
        self.assertEqual(setup.engine_version_of(eng), "v1")
        self.assertEqual((eng / "strata_kq.dll").read_bytes(), b"v1-kq")
        self.assertEqual((eng / "rocm" / "v1.dll").read_bytes(), b"v1-rocm")
        self.assertEqual(setup.engine_version_of(prev), "v2")
        self.assertFalse((prev / "strata_kq.dll").exists())
        self.assertEqual((prev / "rocm" / "v2.dll").read_bytes(), b"v2-rocm")

    def test_ce2_asymmetric_cur_only_entry_preserved_in_phase1_undo_and_phase2(self):
        # Phase 1 journal with cur-only entry in .swap restores it to eng and preserves it on subsequent rollback
        for phase in ("phase1", "phase2"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                eng = root / setup.ENGINE_POLY_DIR
                prev = eng / ".previous"
                swap = eng / ".swap"
                if phase == "phase1":
                    self._make_hip_tree(prev, "v1", b"v1-exe", "v1.dll", b"v1-rocm")
                    self._make_hip_tree(swap, "v2", b"v2-exe", "v2.dll", b"v2-rocm")
                    (swap / "v2_only.dll").write_bytes(b"v2-extra")
                    eng.mkdir(parents=True, exist_ok=True)
                else:
                    self._make_hip_tree(eng, "v1", b"v1-exe", "v1.dll", b"v1-rocm")
                    prev.mkdir(parents=True, exist_ok=True)
                    self._make_hip_tree(swap, "v2", b"v2-exe", "v2.dll", b"v2-rocm")
                    (swap / "v2_only.dll").write_bytes(b"v2-extra")
                (swap / setup._ROLLBACK_STATE).write_text(
                    json.dumps({
                        "phase": phase,
                        "cur": ["BUILD.json", "rocm", "strata-poly.exe", "v2_only.dll"],
                        "prev": ["BUILD.json", "rocm", "strata-poly.exe"],
                    }),
                    encoding="utf-8",
                )
                with mock.patch.object(setup, "ROOT", root):
                    self.assertEqual(setup.rollback_engine(), 0)
                self.assertFalse(swap.exists())
                self.assertEqual(setup.engine_version_of(eng), "v1")
                self.assertEqual(setup.engine_version_of(prev), "v2")
                if phase == "phase1":
                    # Undone to eng (v2 + v2_only.dll), then fresh rollback leaves v2_only.dll untouched in eng
                    self.assertEqual((eng / "v2_only.dll").read_bytes(), b"v2-extra")
                else:
                    # Phase 2 completion moves all displaced v2 payload (including v2_only.dll) into .previous
                    self.assertEqual((prev / "v2_only.dll").read_bytes(), b"v2-extra")

    def test_ce2_missing_or_corrupt_rollback_state_refuses_and_preserves_swap(self):
        for kind in ("missing", "corrupt", "bad_phase", "unsafe_name"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                eng = root / setup.ENGINE_POLY_DIR
                prev = eng / ".previous"
                swap = eng / ".swap"
                self._make_hip_tree(eng, "v1", b"v1-exe", "v1.dll", b"v1-rocm")
                prev.mkdir(parents=True, exist_ok=True)
                self._make_hip_tree(swap, "v2", b"v2-exe", "v2.dll", b"v2-rocm")
                if kind == "corrupt":
                    (swap / setup._ROLLBACK_STATE).write_text("{not json", encoding="utf-8")
                elif kind == "bad_phase":
                    (swap / setup._ROLLBACK_STATE).write_text(
                        json.dumps({"phase": "unknown", "cur": ["rocm"], "prev": ["rocm"]}), encoding="utf-8"
                    )
                elif kind == "unsafe_name":
                    (swap / setup._ROLLBACK_STATE).write_text(
                        json.dumps({"phase": "phase2", "cur": ["../escape"], "prev": ["rocm"]}), encoding="utf-8"
                    )
                with mock.patch.object(setup, "ROOT", root):
                    self.assertEqual(setup.rollback_engine(), 1)
                self.assertEqual((swap / "rocm" / "v2.dll").read_bytes(), b"v2-rocm")

    def _snapshot(self, folder: Path) -> dict[str, bytes]:
        return {
            p.relative_to(folder).as_posix(): p.read_bytes()
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }

    def test_pending_swap_blocks_install_unpacked_and_recovers_to_clean_v3_and_rollback(self):
        scenarios = ("mode_b_blocked_undo", "mode_e2", "mode_c", "mode_d")
        for scenario in scenarios:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                eng = root / setup.ENGINE_POLY_DIR
                prev = eng / ".previous"
                swap = eng / ".swap"
                self._make_hip_tree(prev, "v1", b"v1-exe", "v1.dll", b"v1-rocm")
                self._make_hip_tree(eng, "v2", b"v2-exe", "v2.dll", b"v2-rocm")

                real_replace = Path.replace
                real_iterdir = Path.iterdir

                def ordered_iterdir(self_):
                    items = list(real_iterdir(self_))
                    if self_ in (prev, swap):
                        items.sort(key=lambda p: (0 if p.name == "rocm" else (1 if p.name == "strata-poly.exe" else 2), p.name))
                    return iter(items)

                def inject_fault(self_, target):
                    dst = Path(target)
                    if scenario == "mode_b_blocked_undo" and (
                        (self_ == prev / "rocm" and dst == eng / "rocm")
                        or (self_ == swap / "rocm" and dst == eng / "rocm")
                    ):
                        raise win_access_denied("mode_b_blocked_undo")
                    if scenario == "mode_e2" and (
                        (self_ == prev / "strata-poly.exe" and dst == eng / "strata-poly.exe")
                        or (self_ == eng / "rocm" and dst == prev / "rocm")
                    ):
                        raise win_access_denied("mode_e2")
                    if scenario == "mode_c" and self_ == swap / "rocm" and dst == prev / "rocm":
                        raise win_access_denied("mode_c")
                    if scenario == "mode_d" and self_ == swap / "strata-poly.exe" and dst == prev / "strata-poly.exe":
                        raise win_access_denied("mode_d")
                    return real_replace(self_, target)

                with mock.patch.object(setup, "ROOT", root), \
                        mock.patch.object(setup, "WIN", True), \
                        mock.patch.object(setup.time, "sleep", lambda _: None), \
                        mock.patch.object(Path, "iterdir", ordered_iterdir), \
                        mock.patch.object(Path, "replace", inject_fault):
                    self.assertEqual(setup.rollback_engine(), 1)

                before_snap = self._snapshot(eng)
                v3_unpack = root / "v3_unpack"
                self._make_hip_tree(v3_unpack, "v3", b"v3-exe", "v3.dll", b"v3-rocm")

                # Direct install_unpacked must fail closed and leave eng/, .previous/, .swap/ byte-for-byte intact
                with self.assertRaises(setup.PendingRollbackError):
                    setup.install_unpacked(v3_unpack, eng)
                self.assertEqual(self._snapshot(eng), before_snap)

                # Recovering via rollback_engine restores clean v1 in eng/ and v2 in .previous/
                with mock.patch.object(setup, "ROOT", root):
                    self.assertEqual(setup.rollback_engine(), 0)
                self.assertFalse(swap.exists())
                self.assertEqual(setup.engine_version_of(eng), "v1")
                self.assertEqual((eng / "rocm" / "v1.dll").read_bytes(), b"v1-rocm")
                self.assertEqual(setup.engine_version_of(prev), "v2")
                self.assertEqual((prev / "rocm" / "v2.dll").read_bytes(), b"v2-rocm")

                # Normal v3 update now succeeds and subsequent rollback swaps v3 <-> v1 cleanly
                setup.install_unpacked(v3_unpack, eng)
                self.assertEqual(setup.engine_version_of(eng), "v3")
                self.assertEqual((eng / "rocm" / "v3.dll").read_bytes(), b"v3-rocm")
                self.assertEqual(setup.engine_version_of(prev), "v1")
                self.assertEqual((prev / "rocm" / "v1.dll").read_bytes(), b"v1-rocm")
                with mock.patch.object(setup, "ROOT", root):
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertEqual(setup.engine_version_of(eng), "v1")
                    self.assertEqual((eng / "rocm" / "v1.dll").read_bytes(), b"v1-rocm")
                    self.assertEqual(setup.engine_version_of(prev), "v3")
                    self.assertEqual((prev / "rocm" / "v3.dll").read_bytes(), b"v3-rocm")
                    self.assertEqual(setup.rollback_engine(), 0)
                    self.assertEqual(setup.engine_version_of(eng), "v3")
                    self.assertEqual((eng / "rocm" / "v3.dll").read_bytes(), b"v3-rocm")

    def test_empty_stale_swap_is_auto_cleaned_before_install_unpacked(self):
        self._make_hip_tree(self.eng, "v1", b"v1-exe", "v1.dll", b"v1-rocm")
        (self.eng / ".swap").mkdir()
        self._make_hip_tree(self.new, "v2", b"v2-exe", "v2.dll", b"v2-rocm")
        setup.install_unpacked(self.new, self.eng)
        self.assertFalse((self.eng / ".swap").exists())
        self.assertEqual(setup.engine_version_of(self.eng), "v2")
        self.assertEqual(setup.engine_version_of(self.eng / ".previous"), "v1")


if __name__ == "__main__":
    unittest.main()
