"""Unit tests for terminal/tools/make_poly_release.py and Linux CUDA 13.0 wheel constraints.

Runs offline without a GPU, C++ compiler, or network:
    python -m unittest tools.test_make_poly_release -v
    python -m pytest terminal/tools/test_make_poly_release.py -v
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
TOOLS_DIR = ROOT / "tools"
for p in (str(ROOT), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import make_poly_release as mpr  # noqa: E402
import setup  # noqa: E402

COMMIT_40 = "a" * 40
SRC_ENGINE = "0123456789abcdef"
SRC_VISION = "fedcba9876543210"
SRC_METAL = "1122334455667788"


def _write_win_candidate(folder: Path, meta: dict, *, poly_bytes: bytes = b"MZ\x90\x00poly",
                         vision_bytes: bytes = b"MZ\x90\x00vis") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "strata-poly.exe").write_bytes(poly_bytes)
    (folder / "strata-vision.exe").write_bytes(vision_bytes)
    (folder / "BUILD.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return folder


def _write_linux_tarball(archive: Path, meta: dict, *, poly_bytes: bytes = b"\x7fELFpoly",
                         vision_bytes: bytes = b"\x7fELFvis", extra: dict[str, bytes] | None = None) -> Path:
    with tarfile.open(archive, "w:gz") as tf:
        items = {
            "strata-poly": (poly_bytes, 0o755),
            "strata-vision": (vision_bytes, 0o755),
            "BUILD.json": (json.dumps(meta).encode("utf-8"), 0o644),
        }
        for k, v in (extra or {}).items():
            items[k] = (v, 0o644)
        for name, (data, mode) in items.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            tf.addfile(info, io.BytesIO(data))
    return archive


class Cuda13WheelPinningTests(unittest.TestCase):
    def test_constraints_file_pins_cuda_13_0_upper_bounds(self):
        self.assertTrue(mpr.CUDA13_0_CONSTRAINTS.is_file())
        bounds = mpr.parse_cuda_wheel_constraints(mpr.CUDA13_0_CONSTRAINTS)
        for pkg in ("nvidia-nvvm", "nvidia-cuda-nvcc", "nvidia-cuda-crt", "nvidia-cuda-runtime", "nvidia-cublas"):
            self.assertIn(pkg, bounds)
            self.assertEqual(bounds[pkg], ((13, 0), (13, 1)))

    def test_setup_cuda_wheels_satisfy_constraints(self):
        installed = {}
        for spec in setup.CUDA_WHEELS:
            name, ver = spec.split("==", 1)
            installed[name] = ver
        self.assertEqual(mpr.check_cuda13_toolchain_wheels(installed_versions=installed), [])

    def test_rejects_nvidia_nvvm_13_5_drift(self):
        errs = mpr.check_cuda13_toolchain_wheels(
            installed_versions={
                "nvidia-cuda-nvcc": "13.0.88",
                "nvidia-nvvm": "13.5.79",
                "nvidia-cuda-runtime": "13.0.96",
                "nvidia-cublas": "13.0.2.14",
            }
        )
        self.assertEqual(len(errs), 1)
        self.assertIn("nvidia-nvvm==13.5.79", errs[0])
        self.assertIn("Unsupported .version 9.5", errs[0])
        self.assertIn("constraints-cuda13.0.txt", errs[0])

    def test_scans_venv_site_packages_containing_nvcc(self):
        with tempfile.TemporaryDirectory() as d:
            sp = Path(d) / ".venv" / "lib" / "python3.12" / "site-packages"
            nvcc = sp / "nvidia" / "cuda_nvcc" / "bin" / "nvcc"
            nvcc.parent.mkdir(parents=True)
            nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
            dist = sp / "nvidia_nvvm-13.5.79.dist-info"
            dist.mkdir(parents=True)
            (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: nvidia-nvvm\nVersion: 13.5.79\n", encoding="utf-8")
            with mock.patch("importlib.metadata.distributions", return_value=[]):
                errs = mpr.check_cuda13_toolchain_wheels(nvcc)
            self.assertEqual(len(errs), 1)
            self.assertIn("nvidia-nvvm==13.5.79", errs[0])


class WindowsCublasDiscoveryTests(unittest.TestCase):
    def test_discovers_cublas_from_cuda_path_and_venv_and_prepends_path(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cuda13 = root / "cuda13" / "bin" / "x64"
            cuda13.mkdir(parents=True)
            (cuda13 / "cublas64_13.dll").write_bytes(b"dll")

            sp = root / "venv" / "Lib" / "site-packages"
            venv_cublas = sp / "nvidia" / "cublas" / "bin"
            venv_rt = sp / "nvidia" / "cuda_runtime" / "bin"
            venv_cublas.mkdir(parents=True)
            venv_rt.mkdir(parents=True)
            (venv_cublas / "cublas64_13.dll").write_bytes(b"dll")
            (venv_rt / "cudart64_13.dll").write_bytes(b"dll")

            env_in = {"CUDA_PATH_V13_0": str(root / "cuda13"), "Path": str(root / "existing")}
            env_out, dirs, has_cublas = mpr.build_windows_smoke_env(
                env=env_in, site_packages=[sp], extra_roots=[]
            )
            self.assertTrue(has_cublas)
            self.assertEqual(dirs[0], cuda13)
            self.assertIn(venv_cublas, dirs)
            self.assertIn(venv_rt, dirs)
            self.assertNotIn("Path", env_out)
            path_parts = env_out["PATH"].split(os.pathsep)
            self.assertEqual(path_parts[0], str(cuda13))
            self.assertIn(str(root / "existing"), path_parts)

    def test_smoke_test_fails_fast_when_cublas64_13_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            poly = root / "strata-poly.exe"
            poly.write_bytes(b"MZ")
            with self.assertRaises(SystemExit) as cm:
                mpr.run_smoke_tests(
                    poly, None, platform_key="win32-x64", env={"PATH": str(root)}, site_packages=[], extra_roots=[]
                )
            self.assertIn("cublas64_13.dll", str(cm.exception))
            self.assertIn("0xC0000135", str(cm.exception))

    def test_smoke_test_passes_with_discovered_cublas_and_reports_0xc0000135(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dll_dir = root / "cuda" / "bin" / "x64"
            dll_dir.mkdir(parents=True)
            (dll_dir / "cublas64_13.dll").write_bytes(b"dll")
            poly = root / "strata-poly.exe"
            vis = root / "strata-vision.exe"
            poly.write_bytes(b"MZ")
            vis.write_bytes(b"MZ")

            seen_envs = []

            def fake_ok(cmd, **kw):
                seen_envs.append(kw["env"]["PATH"])
                return subprocess.CompletedProcess(cmd, 2 if "--help" in cmd else 0, "", "")

            with mock.patch("subprocess.run", side_effect=fake_ok):
                ok = mpr.run_smoke_tests(
                    poly, vis, platform_key="win32-x64",
                    env={"CUDA_PATH": str(root / "cuda"), "PATH": ""},
                    site_packages=[], extra_roots=[],
                )
            self.assertTrue(ok)
            self.assertTrue(seen_envs[0].startswith(str(dll_dir)))

            def fake_missing_dll(cmd, **kw):
                return subprocess.CompletedProcess(cmd, 0xC0000135, "", "")

            with mock.patch("subprocess.run", side_effect=fake_missing_dll):
                with self.assertRaises(SystemExit) as cm:
                    mpr.run_smoke_tests(
                        poly, vis, platform_key="win32-x64",
                        env={"CUDA_PATH": str(root / "cuda"), "PATH": ""},
                        site_packages=[], extra_roots=[],
                    )
            self.assertIn("0xC0000135", str(cm.exception))


class CompilerLauncherAndMsvcZ7Tests(unittest.TestCase):
    def test_auto_prefers_ccache_then_sccache_then_none(self):
        self.assertEqual(
            mpr.resolve_compiler_launcher("auto", which=lambda n: f"/usr/bin/{n}"),
            ("/usr/bin/ccache", "ccache"),
        )
        self.assertEqual(
            mpr.resolve_compiler_launcher("auto", which=lambda n: "/usr/bin/sccache" if n == "sccache" else None),
            ("/usr/bin/sccache", "sccache"),
        )
        self.assertEqual(mpr.resolve_compiler_launcher("auto", which=lambda n: None), (None, "none"))
        self.assertEqual(mpr.resolve_compiler_launcher("none", which=lambda n: f"/usr/bin/{n}"), (None, "none"))

    def test_cmake_defs_ccache_vs_sccache_and_msvc_z7(self):
        ccache_win = mpr.compiler_launcher_cmake_defs(
            r"C:\tools\ccache.exe", "ccache", enable_cuda=True, is_windows=True, msvc_z7=None, is_engine=True
        )
        self.assertIn("-DCMAKE_C_COMPILER_LAUNCHER=C:/tools/ccache.exe", ccache_win)
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=C:/tools/ccache.exe", ccache_win)
        self.assertIn("-DCMAKE_CUDA_COMPILER_LAUNCHER=C:/tools/ccache.exe", ccache_win)
        self.assertIn("-DSTRATA_POLY_MSVC_Z7=ON", ccache_win)

        # sccache must NOT attach CMAKE_CUDA_COMPILER_LAUNCHER (#6172), while still enabling /Z7 for C++ on Windows
        sccache_win = mpr.compiler_launcher_cmake_defs(
            r"C:\tools\sccache.exe", "sccache", enable_cuda=True, is_windows=True, msvc_z7=None, is_engine=True
        )
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=C:/tools/sccache.exe", sccache_win)
        self.assertFalse(any("CMAKE_CUDA_COMPILER_LAUNCHER" in d for d in sccache_win))
        self.assertIn("-DSTRATA_POLY_MSVC_Z7=ON", sccache_win)

        # Explicit opt-out disables STRATA_POLY_MSVC_Z7; vision target never gets it; Linux never gets it
        no_z7 = mpr.compiler_launcher_cmake_defs(
            r"C:\tools\ccache.exe", "ccache", enable_cuda=True, is_windows=True, msvc_z7=False, is_engine=True
        )
        self.assertNotIn("-DSTRATA_POLY_MSVC_Z7=ON", no_z7)
        vis_win = mpr.compiler_launcher_cmake_defs(
            r"C:\tools\ccache.exe", "ccache", enable_cuda=True, is_windows=True, msvc_z7=None, is_engine=False
        )
        self.assertNotIn("-DSTRATA_POLY_MSVC_Z7=ON", vis_win)
        ccache_lin = mpr.compiler_launcher_cmake_defs(
            "/usr/bin/ccache", "ccache", enable_cuda=True, is_windows=False, msvc_z7=None, is_engine=True
        )
        self.assertNotIn("-DSTRATA_POLY_MSVC_Z7=ON", ccache_lin)

    def test_strata_poly_cmake_defines_opt_in_z7_without_touching_upstream_default(self):
        poly_cmake = (REPO_ROOT / "engine" / "cmake" / "strata_poly.cmake").read_text(encoding="utf-8")
        self.assertIn("option(STRATA_POLY_MSVC_Z7", poly_cmake)
        self.assertIn("OFF)", poly_cmake)
        root_cmake = (REPO_ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)", root_cmake)


class FingerprintIncrementalBuildTests(unittest.TestCase):
    def _fp(self, *, nvcc="13.0.88", archs=(75, 80, 86, 89, 120), launcher="ccache"):
        return mpr.compute_build_fingerprint(
            target="strata-poly",
            platform_key="linux-x64",
            backend="cuda",
            compiler_versions={"nvcc": nvcc, "cxx": "g++-12"},
            cuda_archs=archs,
            cmake_defs=["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_PORTABLE=ON"],
            launcher=f"/usr/bin/{launcher}" if launcher else None,
            launcher_kind=launcher or "none",
        )

    def test_fingerprint_hit_reuses_and_drift_or_corrupt_or_clean_wipes(self):
        with tempfile.TemporaryDirectory() as d:
            bdir = Path(d) / "build-poly"
            fp1 = self._fp()

            # Initial build: no fingerprint yet -> clean create without writing fingerprint
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp1))
            self.assertIsNone(mpr.read_build_fingerprint(bdir))
            obj = bdir / "engine.cpp.o"
            obj.write_bytes(b"partial")

            # Interrupted clean build (no fingerprint committed yet) -> fail-closed wipe
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp1))
            self.assertFalse(obj.exists())
            self.assertIsNone(mpr.read_build_fingerprint(bdir))

            # Commit fingerprint only after cmake_build succeeds
            obj.write_bytes(b"compiled")
            mpr.write_build_fingerprint(bdir, fp1)

            # Matching fingerprint -> safe incremental reuse preserves object file
            self.assertTrue(mpr.prepare_poly_build_dir(bdir, fingerprint=fp1))
            self.assertTrue(obj.is_file())

            # Compiler drift -> fail-safe wipe and clear stale fingerprint
            fp2 = self._fp(nvcc="13.0.99")
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp2))
            self.assertFalse(obj.exists())
            self.assertIsNone(mpr.read_build_fingerprint(bdir))

            # Corrupt fingerprint file -> fail-safe wipe
            obj.write_bytes(b"compiled")
            (bdir / mpr.BUILD_FINGERPRINT_FILE).write_text("{corrupt", encoding="utf-8")
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp2))
            self.assertFalse(obj.exists())
            self.assertIsNone(mpr.read_build_fingerprint(bdir))

            # --clean forces wipe even on matching fingerprint and clears stale fingerprint
            obj.write_bytes(b"compiled")
            mpr.write_build_fingerprint(bdir, fp2)
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp2, clean=True))
            self.assertFalse(obj.exists())
            self.assertIsNone(mpr.read_build_fingerprint(bdir))


class ZeroDiffBinaryReuseTests(unittest.TestCase):
    def test_reuses_from_matching_directory_zip_and_tarball(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            win_meta = mpr.build_release_metadata(
                platform_key="win32-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
                cuda_mm="13.0", toolkit=13, msvc_toolset="14.44", cuda_version="13.0.88",
            )
            cand_dir = _write_win_candidate(root / "win-dir", win_meta)
            hit = mpr.resolve_reuse_candidate(
                cand_dir, root / "work1", component="engine", expected_hash=SRC_ENGINE,
                platform_key="win32-x64", backend="cuda",
            )
            self.assertEqual(hit["binary"].name, "strata-poly.exe")

            # Zip reuse
            win_zip = root / "prev-win.zip"
            with zipfile.ZipFile(win_zip, "w") as zf:
                for name in ("strata-poly.exe", "strata-vision.exe", "BUILD.json"):
                    zf.write(cand_dir / name, name)
            vhit = mpr.resolve_reuse_candidate(
                win_zip, root / "work2", component="vision", expected_hash=SRC_VISION,
                platform_key="win32-x64", backend="cuda",
            )
            self.assertEqual(vhit["binary"].name, "strata-vision.exe")

            # Linux tarball reuse
            lin_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
            )
            lin_tar = _write_linux_tarball(root / "prev-linux.tar.gz", lin_meta)
            lhit = mpr.resolve_reuse_candidate(
                lin_tar, root / "work3", component="engine", expected_hash=SRC_ENGINE,
                platform_key="linux-x64", backend="cuda",
            )
            self.assertEqual(lhit["binary"].name, "strata-poly")

    def test_fail_closed_on_mismatches_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
            )
            cases = [
                ("engine hash mismatch", {**base_meta, "src": "0000000000000000", "engine_source_hash": "0000000000000000"}),
                ("src vs engine_source_hash disagreement", {**base_meta, "engine_source_hash": "0000000000000000"}),
                ("platform mismatch", {**base_meta, "platform": "windows-x64"}),
                ("backend mismatch", {**base_meta, "backend": "hip"}),
                ("toolkit mismatch", {**base_meta, "toolkit": 12}),
                ("cuda mismatch", {**base_meta, "cuda": "12.9"}),
                ("missing sm_120 arch", {**base_meta, "archs": [75, 80, 86, 89]}),
            ]
            for label, bad_meta in cases:
                with self.subTest(label):
                    arc = _write_linux_tarball(root / f"{label.replace(' ', '_')}.tar.gz", bad_meta)
                    with self.assertRaises(mpr.ReuseMismatchError):
                        mpr.resolve_reuse_candidate(
                            arc, root / f"w-{label.replace(' ', '_')}", component="engine",
                            expected_hash=SRC_ENGINE, platform_key="linux-x64", backend="cuda",
                        )

            # Wrong binary magic (Windows MZ inside Linux tarball)
            bad_magic = _write_linux_tarball(root / "bad_magic.tar.gz", base_meta, poly_bytes=b"MZnotelf")
            with self.assertRaises(mpr.ReuseMismatchError):
                mpr.resolve_reuse_candidate(
                    bad_magic, root / "w-magic", component="engine",
                    expected_hash=SRC_ENGINE, platform_key="linux-x64", backend="cuda",
                )

            # Zip path traversal rejected
            evil_zip = root / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../escape.txt", "bad")
            with self.assertRaises(mpr.ReuseMismatchError):
                mpr.resolve_reuse_candidate(
                    evil_zip, root / "w-evil", component="engine",
                    expected_hash=SRC_ENGINE, platform_key="win32-x64", backend="cuda",
                )

            # macOS missing or mismatched metal_src rejected
            mac_dir = root / "mac-cand"
            mac_dir.mkdir()
            (mac_dir / "strata-poly").write_bytes(b"\xcf\xfa\xed\xfemacho")
            mac_meta = mpr.build_release_metadata(
                platform_key="darwin-arm64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
                metal_shaders=["a.metal"], metal_src="deadbeefdeadbeef",
            )
            (mac_dir / "BUILD.json").write_text(json.dumps(mac_meta), encoding="utf-8")
            with self.assertRaises(mpr.ReuseMismatchError):
                mpr.resolve_reuse_candidate(
                    mac_dir, root / "w-mac", component="engine",
                    expected_hash=SRC_ENGINE, platform_key="darwin-arm64", backend="metal",
                    required_archs=(), expected_toolkit=None, expected_cuda_mm=None,
                    expected_metal_hash=SRC_METAL,
                )

    def test_main_reuses_verified_binaries_and_skips_cmake_build(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "out"
            prev_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.16",
            )
            prev_tar = _write_linux_tarball(root / "prev.tar.gz", prev_meta)
            src_tar = root / "source.tar.gz"
            src_tar.write_bytes(b"fake source archive payload")
            sums_path = out / "SHA256SUMS.txt"

            def fake_hash(parts):
                if tuple(parts) == setup.ENGINE_SOURCES:
                    return SRC_ENGINE
                if tuple(parts) == setup.VISION_SOURCES:
                    return SRC_VISION
                return "aabbccddeeff0011"

            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(mpr, "omni_source_available", return_value=False), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "find_nvcc", return_value=(None, None)), \
                    mock.patch.object(setup, "cmake_build", side_effect=AssertionError("must not compile")), \
                    mock.patch.object(mpr, "run_smoke_tests", return_value=True), \
                    mock.patch.object(mpr, "inspect_linux_elf", return_value={
                        "max_glibc": "2.34",
                        "max_glibcxx": "3.4.30",
                        "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                        "cuobjdump_ptx_arches": [],
                        "needed_libs": ["libc.so.6", "libcublas.so.13"],
                        "bundled_libs": [],
                        "binaries": ["strata-poly", "strata-vision"],
                    }):
                rc = mpr.main([
                    str(out),
                    "--skip-clean-check",
                    "--tag", "v0.2.20-poly.17",
                    "--commit", COMMIT_40,
                    "--reuse-engine-from", str(prev_tar),
                    "--reuse-strict",
                    "--source-archive", str(src_tar),
                    "--emit-sha256sums", str(sums_path),
                ])
            self.assertEqual(rc, 0)
            arc = out / "strata-poly-linux-x64-cuda13-aabbccddeeff0011.tar.gz"
            att = out / (arc.name + ".g0-attestation.json")
            self.assertTrue(arc.is_file())
            self.assertTrue(att.is_file())
            self.assertTrue((out / "source-archive.sha256.json").is_file())
            self.assertTrue(sums_path.is_file())
            att_doc = json.loads(att.read_text(encoding="utf-8"))
            self.assertEqual(mpr.validate_g0_attestation(att_doc), [])
            self.assertIn("linux_elf", att_doc)
            self.assertNotIn("windows_pe", att_doc)
            self.assertNotIn("macos_metal", att_doc)

    def test_main_strict_reuse_fails_closed_and_partial_reuse_rebuilds_only_changed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out_strict = root / "out-strict"
            prev_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src="1111111111111111",
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.16",
            )
            prev_tar = _write_linux_tarball(root / "prev-changed-engine.tar.gz", prev_meta)

            def fake_hash(parts):
                if tuple(parts) == setup.ENGINE_SOURCES:
                    return SRC_ENGINE
                if tuple(parts) == setup.VISION_SOURCES:
                    return SRC_VISION
                return "aabbccddeeff0011"

            # Strict reuse aborts before compiling when engine hash changed
            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(mpr, "omni_source_available", return_value=False), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "cmake_build", side_effect=AssertionError("must not compile")):
                with self.assertRaises(SystemExit) as cm:
                    mpr.main([
                        str(out_strict),
                        "--skip-clean-check",
                        "--tag", "v0.2.20-poly.17",
                        "--commit", COMMIT_40,
                        "--reuse-engine-from", str(prev_tar),
                        "--reuse-strict",
                    ])
            self.assertIn("strict reuse failed", str(cm.exception))

            # Non-strict reuse rebuilds ONLY strata-poly while reusing unchanged strata-vision
            out_partial = root / "out-partial"
            built_targets: list[str] = []

            def fake_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                built_targets.append(target)
                Path(bdir).mkdir(parents=True, exist_ok=True)
                (Path(bdir) / "strata-poly").write_bytes(b"\x7fELFnewpoly")

            orig_which = shutil.which
            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(mpr, "omni_source_available", return_value=False), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "find_nvcc", return_value=("/usr/local/cuda-13.0/bin/nvcc", (13, 0))), \
                    mock.patch.object(mpr, "check_cuda13_toolchain_wheels", return_value=[]), \
                    mock.patch.object(mpr, "_probe_nvcc_version", return_value="13.0.88"), \
                    mock.patch.object(mpr, "_probe_cmd_first_line", return_value="g++-12"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(shutil, "which", side_effect=lambda name: None if name == "strip" else orig_which(name)), \
                    mock.patch.object(mpr, "run_smoke_tests", return_value=True), \
                    mock.patch.object(mpr, "inspect_linux_elf", return_value={
                        "max_glibc": "2.34",
                        "max_glibcxx": "3.4.30",
                        "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                        "cuobjdump_ptx_arches": [],
                        "needed_libs": ["libc.so.6"],
                        "bundled_libs": [],
                        "binaries": ["strata-poly", "strata-vision"],
                    }):
                rc = mpr.main([
                    str(out_partial),
                    "--skip-clean-check",
                    "--compiler-launcher", "none",
                    "--tag", "v0.2.20-poly.17",
                    "--commit", COMMIT_40,
                    "--reuse-engine-from", str(prev_tar),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(built_targets, ["strata-poly"])


class WindowsMetadataAndMacShadersTests(unittest.TestCase):
    def test_windows_build_json_populates_toolkit_consistent_with_setup(self):
        meta = mpr.build_release_metadata(
            platform_key="win32-x64",
            version="0.1.66",
            engine_src=SRC_ENGINE,
            vision_src=SRC_VISION,
            commit=COMMIT_40,
            tag="v0.2.20-poly.17",
            cuda_mm="13.0",
            toolkit=13,
            msvc_toolset="14.44",
            cuda_version="13.0.88",
        )
        self.assertEqual(meta["toolkit"], 13)
        self.assertIs(type(meta["toolkit"]), int)
        self.assertEqual(meta["cuda"], "13.0")
        self.assertEqual(meta["platform"], "windows-x64")
        self.assertEqual(meta["src"], SRC_ENGINE)
        self.assertEqual(meta["engine_source_hash"], SRC_ENGINE)
        self.assertEqual(meta["vision_src"], SRC_VISION)
        self.assertEqual(meta["vision_source_hash"], SRC_VISION)
        self.assertEqual(meta["archs"], mpr.ARCHS)

    def test_dynamic_metal_shader_discovery_matches_source_tree(self):
        real_dir = REPO_ROOT / "engine" / "metal" / "src" / "poly"
        expected = sorted(p.name for p in real_dir.glob("*.metal"))
        discovered = [p.name for p in mpr.discover_metal_poly_shaders(REPO_ROOT / "engine")]
        self.assertEqual(discovered, expected)
        self.assertGreater(len(discovered), 12)

        with tempfile.TemporaryDirectory() as d:
            fake_eng = Path(d) / "engine"
            poly_dir = fake_eng / "metal" / "src" / "poly"
            hdr_dir = fake_eng / "include" / "strata" / "quant"
            poly_dir.mkdir(parents=True)
            hdr_dir.mkdir(parents=True)
            for name in ("alpha.metal", "beta.metal", "gamma.metal"):
                (poly_dir / name).write_text("// shader\n", encoding="utf-8")
            (hdr_dir / "strata-quant-common.h").write_text("#ifndef GGML_COMMON_DECL\n#endif\n", encoding="utf-8")

            stage = Path(d) / "stage"
            staged = mpr.stage_metal_poly_runtime_files(stage, fake_eng)
            self.assertEqual(staged, ["alpha.metal", "beta.metal", "gamma.metal"])
            self.assertTrue((stage / "metal" / "strata-quant-common.h").is_file())

            # Adding another .metal shader is picked up automatically with no hardcoded count
            (poly_dir / "delta.metal").write_text("// shader\n", encoding="utf-8")
            staged2 = mpr.stage_metal_poly_runtime_files(stage, fake_eng)
            self.assertEqual(staged2, ["alpha.metal", "beta.metal", "delta.metal", "gamma.metal"])

            # Unexpanded quant header is rejected
            (hdr_dir / "strata-quant-common.h").write_text('#include "forwarder.h"\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                mpr.stage_metal_poly_runtime_files(stage, fake_eng)


class G0AttestationAndSourceArchiveTests(unittest.TestCase):
    def test_attestation_schema_for_all_three_platforms_and_rejects_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for plat, backend, block_name, pinfo in (
                ("linux-x64", "cuda", "linux_elf", {
                    "max_glibc": "2.34",
                    "max_glibcxx": "3.4.30",
                    "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                    "cuobjdump_ptx_arches": [],
                    "needed_libs": ["libc.so.6", "libcublas.so.13"],
                    "bundled_libs": [],
                    "binaries": ["strata-poly", "strata-vision"],
                }),
                ("win32-x64", "cuda", "windows_pe", {
                    "toolkit": "cuda-13.0",
                    "msvc_version": "14.44",
                    "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                    "cuobjdump_ptx_arches": [],
                    "dependents": ["KERNEL32.dll", "cublas64_13.dll"],
                    "smoke_ok": True,
                }),
                ("darwin-arm64", "metal", "macos_metal", {
                    "min_os": "15.0",
                    "metal_shaders": ["a.metal", "b.metal"],
                    "shader_count": 2,
                    "non_apple_dylibs": [],
                }),
            ):
                arc = root / mpr.poly_release_asset_name(plat, SRC_ENGINE)
                arc.write_bytes(b"archive-bytes-" + plat.encode())
                meta = mpr.build_release_metadata(
                    platform_key=plat, version="0.1.66", engine_src=SRC_ENGINE,
                    vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
                    metal_shaders=["a.metal", "b.metal"] if plat == "darwin-arm64" else None,
                )
                att = mpr.build_g0_attestation(
                    tag="v0.2.20-poly.17", commit=COMMIT_40, archive_path=arc,
                    platform_key=plat, backend=backend, build_json=meta, platform_info=pinfo,
                )
                self.assertEqual(mpr.validate_g0_attestation(att), [], plat)
                self.assertEqual(att["schema"], "polystrata.g0-attestation/v1")
                self.assertEqual(att["asset"]["sha256"], hashlib.sha256(arc.read_bytes()).hexdigest())
                self.assertIn(block_name, att)
                for other in {"linux_elf", "windows_pe", "macos_metal"} - {block_name}:
                    self.assertNotIn(other, att)

                # Adding a foreign block fails validation
                bad = dict(att, **{"windows_pe" if block_name != "windows_pe" else "linux_elf": {}})
                self.assertTrue(mpr.validate_g0_attestation(bad))

            # Mismatched shader_count fails validation
            bad_mac = mpr.build_g0_attestation(
                tag="v0.2.20-poly.17", commit=COMMIT_40,
                archive_path=root / mpr.poly_release_asset_name("darwin-arm64", SRC_ENGINE),
                platform_key="darwin-arm64", backend="metal", build_json={},
                platform_info={"min_os": "15.0", "metal_shaders": ["a.metal"], "shader_count": 12, "non_apple_dylibs": []},
            )
            self.assertTrue(any("shader_count" in e for e in mpr.validate_g0_attestation(bad_mac)))

    def test_source_archive_only_cli_emits_json_and_sha256sums(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tarball = root / "v0.2.20-poly.17.tar.gz"
            tarball.write_bytes(b"deterministic source tarball")
            out_json = root / "source-archive.sha256.json"
            sums = root / "SHA256SUMS.txt"
            rc = mpr.main([
                "--source-archive-only",
                "--tag", "v0.2.20-poly.17",
                "--commit", COMMIT_40,
                "--source-archive", str(tarball),
                "--emit-source-archive-sha256", str(out_json),
                "--emit-sha256sums", str(sums),
            ])
            self.assertEqual(rc, 0)
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "polystrata.source-archive-sha256/v1")
            self.assertEqual(doc["tag"], "v0.2.20-poly.17")
            self.assertEqual(doc["commit"], COMMIT_40)
            self.assertEqual(doc["archive"]["name"], tarball.name)
            self.assertEqual(doc["archive"]["sha256"], hashlib.sha256(tarball.read_bytes()).hexdigest())
            self.assertEqual(doc["archive"]["size_bytes"], tarball.stat().st_size)
            sums_text = sums.read_text(encoding="utf-8")
            self.assertIn(f"{doc['archive']['sha256']}  {tarball.name}", sums_text)
            self.assertIn("source-archive.sha256.json", sums_text)


class ParallelGzipAndHardenedReuseTests(unittest.TestCase):
    @staticmethod
    def _tree_sha256(root: Path) -> dict[str, str]:
        out: dict[str, str] = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        return out

    def test_gzip_flag_validation_and_backend_resolution(self):
        self.assertEqual(mpr.validate_gzip_level(1), 1)
        self.assertEqual(mpr.validate_gzip_level(9), 9)
        for bad in (0, 10, -1, True):
            with self.assertRaises(SystemExit, msg=repr(bad)):
                mpr.validate_gzip_level(bad)

        self.assertEqual(mpr.validate_gzip_threads(1), 1)
        self.assertEqual(mpr.validate_gzip_threads(8), 8)
        with mock.patch("os.cpu_count", return_value=32):
            self.assertEqual(mpr.validate_gzip_threads(None), 16)
        with mock.patch("os.cpu_count", return_value=4):
            self.assertEqual(mpr.validate_gzip_threads(None), 4)
        for bad in (0, -1, True):
            with self.assertRaises(SystemExit, msg=repr(bad)):
                mpr.validate_gzip_threads(bad)

        self.assertEqual(
            mpr.resolve_gzip_backend("auto", 4, which=lambda n: "/usr/bin/pigz" if n == "pigz" else None),
            ("pigz", "/usr/bin/pigz"),
        )
        self.assertEqual(
            mpr.resolve_gzip_backend("auto", 4, which=lambda _: None),
            ("zlib", None),
        )
        self.assertEqual(
            mpr.resolve_gzip_backend("auto", 1, which=lambda n: "/usr/bin/pigz"),
            ("tarfile", None),
        )
        self.assertEqual(
            mpr.resolve_gzip_backend("zlib", 4, which=lambda n: "/usr/bin/pigz"),
            ("zlib", None),
        )
        self.assertEqual(
            mpr.resolve_gzip_backend("zlib", 1, which=lambda n: "/usr/bin/pigz"),
            ("tarfile", None),
        )
        with self.assertRaises(SystemExit):
            mpr.resolve_gzip_backend("pigz", 4, which=lambda _: None)

    def test_pack_archive_parallel_gzip_byte_identical_across_extractors_and_atomic_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            stage = root / "stage"
            (stage / "profiles").mkdir(parents=True)
            # > 4 MiB payload guarantees multiple RFC 1952 gzip members in _ParallelGzipWriter
            (stage / "strata-poly").write_bytes(b"\x7fELF" + (b"PolyStrata-bin-block-" * 250_000))
            (stage / "strata-vision").write_bytes(b"\x7fELF" + bytes(range(256)) * 512)
            (stage / "BUILD.json").write_text('{"source":"release"}\n', encoding="utf-8")
            (stage / "profiles" / "sample.prof").write_text("k=v\n", encoding="utf-8")

            # Legacy single-threaded baseline archive
            legacy_arc = root / "legacy.tar.gz"
            with tarfile.open(legacy_arc, "w:gz") as tf:
                for p in sorted(stage.rglob("*")):
                    if p.is_file():
                        tf.add(p, arcname=p.relative_to(stage).as_posix())
            legacy_dir = root / "extract-legacy"
            with tarfile.open(legacy_arc, "r:gz") as tf:
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(legacy_dir, filter="data")
                else:
                    tf.extractall(legacy_dir)
            expected_hashes = self._tree_sha256(legacy_dir)
            self.assertEqual(len(expected_hashes), 4)

            variants: list[tuple[str, dict]] = [
                ("zlib_t4_l1", {"gzip_backend": "zlib", "gzip_threads": 4, "gzip_level": 1}),
                ("zlib_t4_l3", {"gzip_backend": "zlib", "gzip_threads": 4, "gzip_level": 3}),
                ("zlib_t1_l1", {"gzip_backend": "zlib", "gzip_threads": 1, "gzip_level": 1}),
            ]
            if shutil.which("pigz"):
                variants.append(("pigz_t4_l1", {"gzip_backend": "pigz", "gzip_threads": 4, "gzip_level": 1}))

            tar_bin = shutil.which("tar")
            bsdtar_bin = shutil.which("bsdtar")

            for label, kw in variants:
                with self.subTest(label):
                    arc = root / f"{label}.tar.gz"
                    info = mpr._pack_archive(stage, arc, "linux-x64", **kw)
                    self.assertTrue(arc.is_file())
                    self.assertFalse(arc.with_name(arc.name + ".tmp").exists())
                    self.assertEqual(info["level"], kw["gzip_level"])

                    py_out = root / f"ext-py-{label}"
                    with tarfile.open(arc, "r:gz") as tf:
                        if hasattr(tarfile, "data_filter"):
                            tf.extractall(py_out, filter="data")
                        else:
                            tf.extractall(py_out)
                    self.assertEqual(self._tree_sha256(py_out), expected_hashes)

                    if tar_bin:
                        tar_out = root / f"ext-tar-{label}"
                        tar_out.mkdir()
                        cp = subprocess.run([tar_bin, "-xzf", str(arc), "-C", str(tar_out)],
                                            capture_output=True, text=True, check=False)
                        self.assertEqual(cp.returncode, 0, cp.stderr)
                        self.assertEqual(self._tree_sha256(tar_out), expected_hashes)

                    if bsdtar_bin:
                        bsd_out = root / f"ext-bsdtar-{label}"
                        bsd_out.mkdir()
                        cp = subprocess.run([bsdtar_bin, "-xzf", str(arc), "-C", str(bsd_out)],
                                            capture_output=True, text=True, check=False)
                        self.assertEqual(cp.returncode, 0, cp.stderr)
                        self.assertEqual(self._tree_sha256(bsd_out), expected_hashes)

            # Mocked pigz failure: fails closed and cleans up .tmp without creating corrupt archive
            fail_arc = root / "fail-pigz.tar.gz"
            if os.name == "nt":
                fake_pigz = root / "fake-pigz.cmd"
                fake_pigz.write_text(
                    "@echo off\r\n>&2 echo simulated pigz crash\r\nexit /b 2\r\n",
                    encoding="utf-8",
                    newline="",
                )
            else:
                fake_pigz = root / "fake-pigz.py"
                fake_pigz.write_text(
                    f"#!{sys.executable}\nimport sys\nsys.stderr.write('simulated pigz crash\\n')\nsys.exit(2)\n",
                    encoding="utf-8",
                )
                fake_pigz.chmod(0o755)
            with mock.patch.object(mpr.shutil, "which", side_effect=lambda n: str(fake_pigz) if n == "pigz" else None):
                with self.assertRaises(RuntimeError) as cm:
                    mpr._pack_archive(stage, fail_arc, "linux-x64", gzip_backend="pigz", gzip_threads=2, gzip_level=1)
            self.assertIn("pigz failed", str(cm.exception))
            self.assertFalse(fail_arc.exists())
            self.assertFalse(fail_arc.with_name(fail_arc.name + ".tmp").exists())

            # Atomic failure cleanup on zlib writer error leaves neither .tmp nor corrupt archive
            fail_zlib = root / "fail-zlib.tar.gz"
            with mock.patch.object(mpr._ParallelGzipWriter, "write", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    mpr._pack_archive(stage, fail_zlib, "linux-x64", gzip_backend="zlib", gzip_threads=2, gzip_level=1)
            self.assertFalse(fail_zlib.exists())
            self.assertFalse(fail_zlib.with_name(fail_zlib.name + ".tmp").exists())

            # 0-byte _ParallelGzipWriter still emits a valid empty RFC 1952 gzip stream
            empty_buf = io.BytesIO()
            with mpr._ParallelGzipWriter(empty_buf, level=1, threads=2):
                pass
            self.assertGreater(len(empty_buf.getvalue()), 0)
            self.assertEqual(gzip.decompress(empty_buf.getvalue()), b"")

    def test_hardened_reuse_vision_from_checks_vision_archs_portability_and_standalone(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
            )

            # Accepts matching vision_archs (list and semicolon string) even if archs differs
            for label, va in (("list", [75, 80, 86, 89, 120]), ("str", "75;80;86;89;120")):
                meta = {**base_meta, "archs": [75], "vision_archs": va, "portable": True}
                tar = _write_linux_tarball(root / f"ok_va_{label}.tar.gz", meta)
                hit = mpr.resolve_reuse_candidate(
                    tar, root / f"w_ok_{label}", component="vision", expected_hash=SRC_VISION,
                    platform_key="linux-x64", backend="cuda",
                )
                self.assertEqual(hit["binary"].name, "strata-vision")

            # Rejects vision_archs missing 120, non-ASCII digits, portable=false, and non-release sources
            no_source_meta = {k: v for k, v in base_meta.items() if k != "source"}
            bad_cases = [
                ("missing_120_list", {**base_meta, "vision_archs": [75, 80, 86, 89]}, "vision_archs"),
                ("missing_120_str", {**base_meta, "vision_archs": "75;80;86;89"}, "vision_archs"),
                ("non_ascii_digit", {**base_meta, "vision_archs": "75;\u00b2"}, "vision_archs"),
                ("portable_false", {**base_meta, "portable": False}, "portable"),
                ("source_local", {**base_meta, "source": "local"}, "portable release required"),
                ("source_dev", {**base_meta, "source": "dev"}, "portable release required"),
                ("source_local_hip", {**base_meta, "source": "local-hip"}, "portable release required"),
                ("source_omitted", no_source_meta, "portable release required"),
            ]
            for label, bad_meta, needle in bad_cases:
                with self.subTest(label):
                    tar = _write_linux_tarball(root / f"bad_{label}.tar.gz", bad_meta)
                    with self.assertRaises(mpr.ReuseMismatchError) as cm:
                        mpr.resolve_reuse_candidate(
                            tar, root / f"w_bad_{label}", component="vision", expected_hash=SRC_VISION,
                            platform_key="linux-x64", backend="cuda",
                        )
                    self.assertIn(needle, str(cm.exception))

            # Standalone --reuse-vision-from <tar> --reuse-strict while engine compiles
            out = root / "out-standalone-vision-reuse"
            prev_vis_meta = {**base_meta, "src": "9999999999999999", "engine_source_hash": "9999999999999999",
                             "vision_archs": [75, 80, 86, 89, 120], "portable": True}
            prev_vis_tar = _write_linux_tarball(root / "prev-vis.tar.gz", prev_vis_meta)
            built_targets: list[str] = []

            def fake_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                built_targets.append(target)
                Path(bdir).mkdir(parents=True, exist_ok=True)
                (Path(bdir) / "strata-poly").write_bytes(b"\x7fELFcompiledpoly")

            def fake_hash(parts):
                if tuple(parts) == setup.ENGINE_SOURCES:
                    return SRC_ENGINE
                if tuple(parts) == setup.VISION_SOURCES:
                    return SRC_VISION
                return "aabbccddeeff0011"

            orig_which = shutil.which
            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(mpr, "omni_source_available", return_value=False), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "find_nvcc", return_value=("/usr/local/cuda-13.0/bin/nvcc", (13, 0))), \
                    mock.patch.object(mpr, "check_cuda13_toolchain_wheels", return_value=[]), \
                    mock.patch.object(mpr, "_probe_nvcc_version", return_value="13.0.88"), \
                    mock.patch.object(mpr, "_probe_cmd_first_line", return_value="g++-12"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(shutil, "which", side_effect=lambda n: None if n in ("strip", "pigz") else orig_which(n)), \
                    mock.patch.object(mpr, "run_smoke_tests", return_value=True), \
                    mock.patch.object(mpr, "inspect_linux_elf", return_value={
                        "max_glibc": "2.34",
                        "max_glibcxx": "3.4.30",
                        "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                        "cuobjdump_ptx_arches": [],
                        "needed_libs": ["libc.so.6"],
                        "bundled_libs": [],
                        "binaries": ["strata-poly", "strata-vision"],
                    }):
                rc = mpr.main([
                    str(out),
                    "--skip-clean-check",
                    "--compiler-launcher", "none",
                    "--tag", "v0.2.20-poly.17",
                    "--commit", COMMIT_40,
                    "--reuse-vision-from", str(prev_vis_tar),
                    "--reuse-strict",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(built_targets, ["strata-poly"])

    def test_ccache_dir_sets_and_restores_env_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "out"
            ccache_dir = root / "my-ccache"
            seen_ccache_dirs: list[str | None] = []
            seen_ccache_defaults: list[dict[str, str | None]] = []

            def fake_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                seen_ccache_dirs.append(os.environ.get("CCACHE_DIR"))
                seen_ccache_defaults.append({
                    k: os.environ.get(k)
                    for k in ("CCACHE_BASEDIR", "CCACHE_NOHASHDIR", "CCACHE_COMPRESS", "CCACHE_COMPRESSLEVEL", "CCACHE_SLOPPINESS")
                })
                Path(bdir).mkdir(parents=True, exist_ok=True)
                if target == "strata-poly":
                    (Path(bdir) / "strata-poly").write_bytes(b"\x7fELFpoly")
                else:
                    (Path(bdir) / "bin").mkdir(parents=True, exist_ok=True)
                    (Path(bdir) / "bin" / "strata-vision").write_bytes(b"\x7fELFvis")

            stats_seq = iter([
                {"direct_cache_hit": 0, "preprocessed_cache_hit": 0, "cache_miss": 0},
                {"direct_cache_hit": 18, "preprocessed_cache_hit": 2, "cache_miss": 1},
            ])
            saved_keys = (
                "CCACHE_DIR", "CCACHE_BASEDIR", "CCACHE_NOHASHDIR",
                "CCACHE_COMPRESS", "CCACHE_COMPRESSLEVEL", "CCACHE_NOCOMPRESS", "CCACHE_SLOPPINESS",
            )
            orig_envs = {k: os.environ.get(k) for k in saved_keys}
            try:
                for k in saved_keys:
                    os.environ.pop(k, None)
                os.environ["CCACHE_DIR"] = "/original/ccache"
                with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                        mock.patch.object(mpr, "omni_source_available", return_value=False), \
                        mock.patch.object(mpr, "detect_host_ram_gib", return_value=32.0), \
                        mock.patch.object(mpr, "resolve_compiler_launcher", return_value=("/usr/bin/ccache", "ccache")), \
                        mock.patch.object(mpr.pbc, "query_ccache_stats", side_effect=lambda *a, **kw: next(stats_seq)), \
                        mock.patch.object(setup, "source_hash", return_value=SRC_ENGINE), \
                        mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                        mock.patch.object(setup, "find_nvcc", return_value=("/usr/local/cuda-13.0/bin/nvcc", (13, 0))), \
                        mock.patch.object(mpr, "check_cuda13_toolchain_wheels", return_value=[]), \
                        mock.patch.object(mpr, "_probe_nvcc_version", return_value="13.0.88"), \
                        mock.patch.object(mpr, "_probe_cmd_first_line", return_value="g++-12"), \
                        mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                        mock.patch.object(mpr.shutil, "which", return_value=None), \
                        mock.patch.object(mpr, "run_smoke_tests", return_value=True):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        rc = mpr.main([
                            str(out),
                            "--skip-clean-check",
                            "--no-parallel-targets",
                            "--no-emit-attestation",
                            "--ccache-dir", str(ccache_dir),
                            "--tag", "v0.2.20-poly.17",
                            "--commit", COMMIT_40,
                        ])
                self.assertEqual(rc, 0)
                self.assertTrue(ccache_dir.is_dir())
                self.assertEqual(seen_ccache_dirs, [str(ccache_dir.resolve()), str(ccache_dir.resolve())])
                self.assertEqual(seen_ccache_defaults[0], {
                    "CCACHE_BASEDIR": str(mpr.REPO_ROOT.resolve()),
                    "CCACHE_NOHASHDIR": "1",
                    "CCACHE_COMPRESS": "1",
                    "CCACHE_COMPRESSLEVEL": "1",
                    "CCACHE_SLOPPINESS": "pch_defines,time_macros,locale",
                })
                self.assertEqual(os.environ.get("CCACHE_DIR"), "/original/ccache")
                for k in ("CCACHE_BASEDIR", "CCACHE_NOHASHDIR", "CCACHE_COMPRESS", "CCACHE_COMPRESSLEVEL", "CCACHE_SLOPPINESS"):
                    self.assertNotIn(k, os.environ)
                self.assertIn("Parallelism: jobs=", buf.getvalue())
                self.assertIn("ccache stats: hits=20", buf.getvalue())
                self.assertIn("Timings: build_poly=", buf.getvalue())

                # Also verify clean unset restoration when CCACHE_DIR was absent beforehand
                os.environ.pop("CCACHE_DIR", None)
                stats_seq2 = iter([None, None])
                with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                        mock.patch.object(mpr, "omni_source_available", return_value=False), \
                        mock.patch.object(mpr, "detect_host_ram_gib", return_value=32.0), \
                        mock.patch.object(mpr, "resolve_compiler_launcher", return_value=("/usr/bin/ccache", "ccache")), \
                        mock.patch.object(mpr.pbc, "query_ccache_stats", side_effect=lambda *a, **kw: next(stats_seq2)), \
                        mock.patch.object(setup, "source_hash", return_value=SRC_ENGINE), \
                        mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                        mock.patch.object(setup, "find_nvcc", return_value=("/usr/local/cuda-13.0/bin/nvcc", (13, 0))), \
                        mock.patch.object(mpr, "check_cuda13_toolchain_wheels", return_value=[]), \
                        mock.patch.object(mpr, "_probe_nvcc_version", return_value="13.0.88"), \
                        mock.patch.object(mpr, "_probe_cmd_first_line", return_value="g++-12"), \
                        mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                        mock.patch.object(mpr.shutil, "which", return_value=None), \
                        mock.patch.object(mpr, "run_smoke_tests", return_value=True), \
                        mock.patch("sys.stdout", io.StringIO()):
                    rc2 = mpr.main([
                        str(out),
                        "--skip-clean-check",
                        "--no-parallel-targets",
                        "--no-emit-attestation",
                        "--ccache-dir", str(ccache_dir),
                        "--tag", "v0.2.20-poly.17",
                        "--commit", COMMIT_40,
                    ])
                self.assertEqual(rc2, 0)
                for k in saved_keys:
                    self.assertNotIn(k, os.environ)
            finally:
                for k, old in orig_envs.items():
                    if old is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = old


class OmniCompanionReleaseTests(unittest.TestCase):
    def test_omni_exe_name_and_source_detection(self):
        self.assertEqual(mpr.omni_exe_name("win32-x64"), "strata-omni.exe")
        self.assertEqual(mpr.omni_exe_name("windows-x64"), "strata-omni.exe")
        self.assertEqual(mpr.omni_exe_name("linux-x64"), "strata-omni")
        self.assertEqual(mpr.omni_exe_name("darwin-arm64"), "strata-omni")

        with tempfile.TemporaryDirectory() as d:
            fake_root = Path(d)
            self.assertFalse(mpr.omni_source_available(fake_root))
            self.assertFalse(mpr.omni_supports_cuda(fake_root))

            omni_dir = fake_root / "tools" / "omni"
            omni_dir.mkdir(parents=True)
            cmake_file = omni_dir / "CMakeLists.txt"
            cmake_file.write_text("cmake_minimum_required(VERSION 3.21)\nproject(strata_omni CXX)\n", encoding="utf-8")
            self.assertTrue(mpr.omni_source_available(fake_root))
            self.assertFalse(mpr.omni_supports_cuda(fake_root))

            cmake_file.write_text(
                "cmake_minimum_required(VERSION 3.21)\noption(STRATA_OMNI_CUDA \"CUDA backend\" OFF)\n",
                encoding="utf-8",
            )
            self.assertTrue(mpr.omni_supports_cuda(fake_root))

    def test_omni_cmake_defs_by_platform(self):
        mac_defs = mpr.omni_cmake_defs(
            platform_key="darwin-arm64",
            backend="metal",
            use_cuda=False,
            nvcc=None,
            launcher_path="/opt/homebrew/bin/ccache",
            launcher_kind="ccache",
        )
        self.assertIn("-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0", mac_defs)
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=/opt/homebrew/bin/ccache", mac_defs)
        self.assertFalse(any("CUDA" in d for d in mac_defs))

        lin_cuda_defs = mpr.omni_cmake_defs(
            platform_key="linux-x64",
            backend="cuda",
            use_cuda=True,
            nvcc="/usr/local/cuda-13.0/bin/nvcc",
            launcher_path="/usr/bin/ccache",
            launcher_kind="ccache",
        )
        self.assertIn("-DSTRATA_OMNI_CUDA=ON", lin_cuda_defs)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;120-real", lin_cuda_defs)
        self.assertIn("-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc", lin_cuda_defs)
        self.assertIn("-DCMAKE_CUDA_COMPILER_LAUNCHER=/usr/bin/ccache", lin_cuda_defs)
        self.assertIn("-DSTRATA_PORTABLE=ON", lin_cuda_defs)

        win_cpu_defs = mpr.omni_cmake_defs(
            platform_key="win32-x64",
            backend="cuda",
            use_cuda=False,
            nvcc=None,
            launcher_path=r"C:\tools\ccache.exe",
            launcher_kind="ccache",
        )
        self.assertIn("-DSTRATA_PORTABLE=ON", win_cpu_defs)
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=C:/tools/ccache.exe", win_cpu_defs)
        self.assertFalse(any("STRATA_OMNI_CUDA" in d for d in win_cpu_defs))
        self.assertFalse(any("CMAKE_CUDA_COMPILER_LAUNCHER" in d for d in win_cpu_defs))
        self.assertNotIn("-DSTRATA_POLY_MSVC_Z7=ON", win_cpu_defs)

    def test_build_release_metadata_omni_src_present_and_omitted(self):
        src_omni = "abcdef0123456789"
        for plat in ("linux-x64", "win32-x64", "darwin-arm64"):
            with self.subTest(plat=plat):
                base = mpr.build_release_metadata(
                    platform_key=plat,
                    version="0.1.66",
                    engine_src=SRC_ENGINE,
                    vision_src=SRC_VISION,
                    commit=COMMIT_40,
                    tag="v0.2.20-poly.17",
                    metal_shaders=["a.metal"] if plat == "darwin-arm64" else None,
                )
                self.assertNotIn("omni_src", base)
                self.assertNotIn("omni_source_hash", base)

                with_omni = mpr.build_release_metadata(
                    platform_key=plat,
                    version="0.1.66",
                    engine_src=SRC_ENGINE,
                    vision_src=SRC_VISION,
                    commit=COMMIT_40,
                    tag="v0.2.20-poly.17",
                    metal_shaders=["a.metal"] if plat == "darwin-arm64" else None,
                    omni_src=src_omni,
                )
                self.assertEqual(with_omni["omni_src"], src_omni)
                self.assertEqual(with_omni["omni_source_hash"], src_omni)
                without_omni_keys = {k: v for k, v in with_omni.items() if k not in ("omni_src", "omni_source_hash")}
                self.assertEqual(without_omni_keys, base)

    def test_run_smoke_tests_with_omni_exe(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dll_dir = root / "cuda" / "bin" / "x64"
            dll_dir.mkdir(parents=True)
            (dll_dir / "cublas64_13.dll").write_bytes(b"dll")
            poly = root / "strata-poly.exe"
            vis = root / "strata-vision.exe"
            omni = root / "strata-omni.exe"
            for p in (poly, vis, omni):
                p.write_bytes(b"MZ")

            calls: list[list[str]] = []

            def fake_ok(cmd, **kw):
                calls.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 2 if "--help" in cmd else 0, "", "")

            with mock.patch("subprocess.run", side_effect=fake_ok):
                ok = mpr.run_smoke_tests(
                    poly,
                    vis,
                    platform_key="win32-x64",
                    omni_exe=omni,
                    env={"CUDA_PATH": str(root / "cuda"), "PATH": ""},
                    site_packages=[],
                    extra_roots=[],
                )
            self.assertTrue(ok)
            self.assertEqual(calls, [[str(poly), "--help"], [str(vis), "--version"], [str(omni), "--version"]])

            def fake_omni_dll_missing(cmd, **kw):
                if cmd[0] == str(omni):
                    return subprocess.CompletedProcess(cmd, 0xC0000135, "", "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch("subprocess.run", side_effect=fake_omni_dll_missing):
                with self.assertRaises(SystemExit) as cm:
                    mpr.run_smoke_tests(
                        poly,
                        vis,
                        platform_key="win32-x64",
                        omni_exe=omni,
                        env={"CUDA_PATH": str(root / "cuda"), "PATH": ""},
                        site_packages=[],
                        extra_roots=[],
                    )
            self.assertIn("strata-omni.exe --version failed", str(cm.exception))
            self.assertIn("0xC0000135", str(cm.exception))

    def test_main_builds_stages_and_attests_omni_when_available(self):
        src_omni = "1234567890abcdef"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "out"
            built_targets: list[tuple[str, str]] = []
            smoke_omni_seen: list[Path | None] = []
            elf_bins_seen: list[list[str]] = []

            def fake_hash(parts):
                t = tuple(parts)
                if t == setup.ENGINE_SOURCES:
                    return SRC_ENGINE
                if t == setup.VISION_SOURCES:
                    return SRC_VISION
                if t == tuple(mpr.OMNI_SOURCES):
                    return src_omni
                return "aabbccddeeff0011"

            def fake_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                bdir_p = Path(bdir)
                bdir_p.mkdir(parents=True, exist_ok=True)
                built_targets.append((target, bdir_p.name))
                if target == "strata-poly":
                    (bdir_p / "strata-poly").write_bytes(b"\x7fELFpoly")
                elif target == "strata-vision":
                    (bdir_p / "bin").mkdir(parents=True, exist_ok=True)
                    (bdir_p / "bin" / "strata-vision").write_bytes(b"\x7fELFvis")
                elif target == "strata-omni":
                    # Exercise multi-config Release/ fallback lookup too
                    (bdir_p / "Release").mkdir(parents=True, exist_ok=True)
                    (bdir_p / "Release" / "strata-omni").write_bytes(b"\x7fELFomni")

            def fake_smoke(poly_exe, vis_exe, *, platform_key, omni_exe=None, **kw):
                smoke_omni_seen.append(omni_exe)
                return True

            def fake_inspect_elf(stage_dir, binaries, **kw):
                names = sorted(Path(b).name for b in binaries)
                elf_bins_seen.append(names)
                return {
                    "max_glibc": "2.34",
                    "max_glibcxx": "3.4.30",
                    "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                    "cuobjdump_ptx_arches": [],
                    "needed_libs": ["libc.so.6"],
                    "bundled_libs": [],
                    "binaries": names,
                }

            orig_which = shutil.which
            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(mpr, "omni_source_available", return_value=True), \
                    mock.patch.object(mpr, "omni_supports_cuda", return_value=False), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "find_nvcc", return_value=("/usr/local/cuda-13.0/bin/nvcc", (13, 0))), \
                    mock.patch.object(mpr, "check_cuda13_toolchain_wheels", return_value=[]), \
                    mock.patch.object(mpr, "_probe_nvcc_version", return_value="13.0.88"), \
                    mock.patch.object(mpr, "_probe_cmd_first_line", return_value="g++-12"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(shutil, "which", side_effect=lambda n: None if n in ("strip", "pigz") else orig_which(n)), \
                    mock.patch.object(mpr, "run_smoke_tests", side_effect=fake_smoke), \
                    mock.patch.object(mpr, "inspect_linux_elf", side_effect=fake_inspect_elf):
                rc = mpr.main([
                    str(out),
                    "--skip-clean-check",
                    "--no-parallel-targets",
                    "--compiler-launcher", "none",
                    "--tag", "v0.2.20-poly.17",
                    "--commit", COMMIT_40,
                ])
            self.assertEqual(rc, 0)
            self.assertIn(("strata-omni", "build-omni-linux-x64"), built_targets)
            self.assertEqual(len(smoke_omni_seen), 1)
            self.assertIsNotNone(smoke_omni_seen[0])
            self.assertEqual(smoke_omni_seen[0].name, "strata-omni")
            self.assertEqual(elf_bins_seen, [["strata-omni", "strata-poly", "strata-vision"]])

            arc = out / "strata-poly-linux-x64-cuda13-aabbccddeeff0011.tar.gz"
            with tarfile.open(arc, "r:gz") as tf:
                members = {m.name: m for m in tf.getmembers()}
                self.assertIn("strata-omni", members)
                if os.name != "nt":
                    self.assertTrue(members["strata-omni"].mode & 0o111)
                bj = json.loads(tf.extractfile(members["BUILD.json"]).read().decode("utf-8"))
                self.assertEqual(bj["omni_src"], src_omni)
                self.assertEqual(bj["omni_source_hash"], src_omni)

            att = json.loads((out / (arc.name + ".g0-attestation.json")).read_text(encoding="utf-8"))
            self.assertEqual(mpr.validate_g0_attestation(att), [])
            self.assertEqual(att["linux_elf"]["binaries"], ["strata-omni", "strata-poly", "strata-vision"])

    def test_check_clean_sources_includes_omni_only_when_available(self):
        seen_cmds: list[list[str]] = []

        def fake_git(cmd, **kw):
            seen_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(mpr, "omni_source_available", return_value=False), \
                mock.patch("subprocess.run", side_effect=fake_git):
            mpr._check_clean_sources("linux-x64")
        self.assertFalse(any(str(arg).endswith("tools/omni") or str(arg).endswith(r"tools\omni") for arg in seen_cmds[-1]))

        with mock.patch.object(mpr, "omni_source_available", return_value=True), \
                mock.patch("subprocess.run", side_effect=fake_git):
            mpr._check_clean_sources("linux-x64")
        self.assertTrue(any(str(arg).endswith("tools/omni") or str(arg).endswith(r"tools\omni") for arg in seen_cmds[-1]))


class LinuxAarch64ReleaseTests(unittest.TestCase):
    def test_platform_detection_normalization_archs_and_asset_name(self):
        with mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "is_arm64", return_value=True), \
                mock.patch.object(sys, "platform", "linux"):
            self.assertEqual(mpr.detect_target_platform(), ("linux-aarch64", "cuda"))
        with mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "is_arm64", return_value=False), \
                mock.patch.object(sys, "platform", "linux"):
            self.assertEqual(mpr.detect_target_platform(), ("linux-x64", "cuda"))

        self.assertEqual(mpr.normalize_platform("linux-aarch64"), "linux-aarch64")
        self.assertEqual(mpr.normalize_platform("linux-arm64"), "linux-aarch64")
        self.assertEqual(mpr.build_json_platform("linux-aarch64"), "linux-aarch64")
        self.assertEqual(mpr.build_json_platform("linux-arm64"), "linux-aarch64")
        self.assertEqual(
            mpr.poly_release_asset_name("linux-aarch64", SRC_ENGINE),
            f"strata-poly-linux-aarch64-cuda13-{SRC_ENGINE}.tar.gz",
        )
        self.assertEqual(mpr.executable_names("linux-aarch64"), ("strata-poly", "strata-vision"))
        self.assertEqual(mpr.omni_exe_name("linux-aarch64"), "strata-omni")

        self.assertEqual(mpr.ARCHS, [75, 80, 86, 89, 120])
        self.assertEqual(mpr.ARCHS_AARCH64, [121])
        self.assertEqual(mpr.target_cuda_archs("linux-aarch64"), [121])
        self.assertEqual(mpr.target_cuda_archs("linux-x64"), [75, 80, 86, 89, 120])
        self.assertEqual(mpr.target_cuda_archs("win32-x64"), [75, 80, 86, 89, 120])
        self.assertEqual(mpr.target_cuda_archs("darwin-arm64"), [])

        self.assertEqual(mpr.cuda_cmake_architectures("linux-aarch64"), "121-real;121-virtual")
        self.assertEqual(mpr.cuda_cmake_architectures("linux-x64"), "75-real;80-real;86-real;89-real;120-real")
        self.assertEqual(mpr.cuda_cmake_architectures("win32-x64"), "75-real;80-real;86-real;89-real;120-real")
        self.assertEqual(mpr.cuda_cmake_architectures("darwin-arm64"), "")

    def test_omni_cmake_defs_and_release_metadata_for_linux_aarch64(self):
        omni_defs = mpr.omni_cmake_defs(
            platform_key="linux-aarch64",
            backend="cuda",
            use_cuda=True,
            nvcc="/usr/local/cuda-13.0/bin/nvcc",
            launcher_path="/usr/bin/ccache",
            launcher_kind="ccache",
        )
        self.assertIn("-DSTRATA_OMNI_CUDA=ON", omni_defs)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=121-real;121-virtual", omni_defs)
        self.assertIn("-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc", omni_defs)
        self.assertIn("-DSTRATA_PORTABLE=ON", omni_defs)

        explicit_defs = mpr.omni_cmake_defs(
            platform_key="linux-aarch64",
            backend="cuda",
            use_cuda=True,
            nvcc="/usr/local/cuda-13.0/bin/nvcc",
            launcher_path=None,
            launcher_kind="none",
            cuda_cmake_archs="121-real",
        )
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=121-real", explicit_defs)

        meta = mpr.build_release_metadata(
            platform_key="linux-aarch64",
            version="0.1.66",
            engine_src=SRC_ENGINE,
            vision_src=SRC_VISION,
            commit=COMMIT_40,
            tag="v0.2.20-poly.20",
            cuda_mm="13.0",
            toolkit=13,
        )
        self.assertEqual(meta["platform"], "linux-aarch64")
        self.assertEqual(meta["archs"], [121])
        self.assertEqual(meta["cuda"], "13.0")
        self.assertEqual(meta["toolkit"], 13)
        self.assertIs(meta["ptx"], True)
        self.assertEqual(meta["src"], SRC_ENGINE)
        self.assertEqual(meta["vision_src"], SRC_VISION)
        self.assertNotIn("metal_shaders", meta)

        # Ensure x86_64 metadata stays unchanged (no ptx key added)
        x64_meta = mpr.build_release_metadata(
            platform_key="linux-x64",
            version="0.1.66",
            engine_src=SRC_ENGINE,
            vision_src=SRC_VISION,
            commit=COMMIT_40,
            tag="v0.2.20-poly.20",
        )
        self.assertEqual(x64_meta["archs"], [75, 80, 86, 89, 120])
        self.assertNotIn("ptx", x64_meta)

    def test_g0_attestation_and_smoke_env_for_linux_aarch64(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            arc = root / mpr.poly_release_asset_name("linux-aarch64", SRC_ENGINE)
            arc.write_bytes(b"aarch64-release-archive")
            meta = mpr.build_release_metadata(
                platform_key="linux-aarch64",
                version="0.1.66",
                engine_src=SRC_ENGINE,
                vision_src=SRC_VISION,
                commit=COMMIT_40,
                tag="v0.2.20-poly.20",
            )
            pinfo = {
                "max_glibc": "2.39",
                "max_glibcxx": "3.4.32",
                "cuobjdump_sm_arches": ["sm_121"],
                "cuobjdump_ptx_arches": ["compute_121"],
                "needed_libs": ["ld-linux-aarch64.so.1", "libc.so.6", "libcublas.so.13"],
                "bundled_libs": [],
                "binaries": ["strata-poly", "strata-vision"],
            }
            att = mpr.build_g0_attestation(
                tag="v0.2.20-poly.20",
                commit=COMMIT_40,
                archive_path=arc,
                platform_key="linux-aarch64",
                backend="cuda",
                build_json=meta,
                platform_info=pinfo,
            )
            self.assertEqual(mpr.validate_g0_attestation(att), [])
            self.assertEqual(att["asset"]["platform"], "linux-aarch64")
            self.assertEqual(att["asset"]["backend"], "cuda")
            self.assertIn("linux_elf", att)
            self.assertNotIn("windows_pe", att)
            self.assertNotIn("macos_metal", att)

            # Reject foreign platform block and missing linux_elf (without duplicate error lines)
            bad_foreign = dict(att, windows_pe={})
            self.assertTrue(mpr.validate_g0_attestation(bad_foreign))
            bad_missing = {k: v for k, v in att.items() if k != "linux_elf"}
            missing_errs = mpr.validate_g0_attestation(bad_missing)
            self.assertEqual(missing_errs.count("missing required platform block 'linux_elf'"), 1)

            # Smoke test prepends nvcc/../lib64 and targets/sbsa-linux/lib to LD_LIBRARY_PATH on linux-aarch64
            cuda_root = root / "cuda-13.0"
            (cuda_root / "bin").mkdir(parents=True)
            (cuda_root / "lib64").mkdir(parents=True)
            (cuda_root / "targets" / "sbsa-linux" / "lib").mkdir(parents=True)
            nvcc_path = cuda_root / "bin" / "nvcc"
            nvcc_path.write_text("#!/bin/sh\n", encoding="utf-8")
            poly = root / "strata-poly"
            vis = root / "strata-vision"
            poly.write_bytes(b"\x7fELF")
            vis.write_bytes(b"\x7fELF")
            seen_ld: list[str] = []

            def fake_run(cmd, **kw):
                seen_ld.append(kw["env"].get("LD_LIBRARY_PATH", ""))
                return subprocess.CompletedProcess(cmd, 2 if "--help" in cmd else 0, "", "")

            with mock.patch("subprocess.run", side_effect=fake_run), \
                    mock.patch.object(setup, "cuda_lib_dirs", return_value=[]):
                self.assertTrue(
                    mpr.run_smoke_tests(
                        poly, vis, platform_key="linux-aarch64",
                        env={"LD_LIBRARY_PATH": "/existing/lib"},
                        nvcc=nvcc_path,
                    )
                )
            ld_parts = seen_ld[0].split(os.pathsep)
            self.assertEqual(ld_parts[0], str((cuda_root / "lib64").resolve()))
            self.assertIn(str((cuda_root / "targets" / "sbsa-linux" / "lib").resolve()), ld_parts)
            self.assertIn("/existing/lib", ld_parts)

    def test_main_builds_packages_and_attests_linux_aarch64(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "out"
            cmake_calls: list[tuple[str, list[str]]] = []

            def fake_hash(parts):
                t = tuple(parts)
                if t == setup.ENGINE_SOURCES:
                    return SRC_ENGINE
                if t == setup.VISION_SOURCES:
                    return SRC_VISION
                return "aabbccddeeff0011"

            def fake_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                cmake_calls.append((target, list(defs)))
                bdir_p = Path(bdir)
                bdir_p.mkdir(parents=True, exist_ok=True)
                if target == "strata-poly":
                    (bdir_p / "strata-poly").write_bytes(b"\x7fELFpoly")
                elif target == "strata-vision":
                    (bdir_p / "bin").mkdir(parents=True, exist_ok=True)
                    (bdir_p / "bin" / "strata-vision").write_bytes(b"\x7fELFvis")

            orig_which = shutil.which
            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-aarch64", "cuda")), \
                    mock.patch.object(mpr, "omni_source_available", return_value=False), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "find_nvcc", return_value=("/usr/local/cuda-13.0/bin/nvcc", (13, 0))), \
                    mock.patch.object(mpr, "check_cuda13_toolchain_wheels", return_value=[]), \
                    mock.patch.object(mpr, "_probe_nvcc_version", return_value="13.0.88"), \
                    mock.patch.object(mpr, "_probe_cmd_first_line", return_value="g++-13"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(shutil, "which", side_effect=lambda n: None if n in ("strip", "pigz") else orig_which(n)), \
                    mock.patch.object(mpr, "run_smoke_tests", return_value=True), \
                    mock.patch.object(mpr, "inspect_linux_elf", return_value={
                        "max_glibc": "2.39",
                        "max_glibcxx": "3.4.32",
                        "cuobjdump_sm_arches": ["sm_121"],
                        "cuobjdump_ptx_arches": ["compute_121"],
                        "needed_libs": ["ld-linux-aarch64.so.1", "libc.so.6", "libcublas.so.13"],
                        "bundled_libs": [],
                        "binaries": ["strata-poly", "strata-vision"],
                    }):
                rc = mpr.main([
                    str(out),
                    "--skip-clean-check",
                    "--no-parallel-targets",
                    "--compiler-launcher", "none",
                    "--tag", "v0.2.20-poly.20",
                    "--commit", COMMIT_40,
                ])
            self.assertEqual(rc, 0)
            self.assertEqual([t for t, _ in cmake_calls], ["strata-poly", "strata-vision"])
            for target, defs in cmake_calls:
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=121-real;121-virtual", defs, target)

            arc = out / "strata-poly-linux-aarch64-cuda13-aabbccddeeff0011.tar.gz"
            att = out / (arc.name + ".g0-attestation.json")
            self.assertTrue(arc.is_file())
            self.assertTrue(att.is_file())

            bj = json.loads((out / "stage-linux-aarch64" / "BUILD.json").read_text(encoding="utf-8"))
            self.assertEqual(bj["platform"], "linux-aarch64")
            self.assertEqual(bj["archs"], [121])
            self.assertIs(bj["ptx"], True)
            self.assertEqual(bj["toolkit"], 13)

            att_doc = json.loads(att.read_text(encoding="utf-8"))
            self.assertEqual(mpr.validate_g0_attestation(att_doc), [])
            self.assertEqual(att_doc["asset"]["platform"], "linux-aarch64")
            self.assertEqual(att_doc["linux_elf"]["cuobjdump_sm_arches"], ["sm_121"])

            # Verify reuse candidate accepts matching linux-aarch64 tarball and rejects missing 121
            hit = mpr.resolve_reuse_candidate(
                arc, root / "reuse-ok", component="engine", expected_hash=SRC_ENGINE,
                platform_key="linux-aarch64", backend="cuda",
            )
            self.assertEqual(hit["binary"].name, "strata-poly")
            bad_tar = _write_linux_tarball(root / "bad-a64.tar.gz", {**bj, "archs": [120]})
            with self.assertRaises(mpr.ReuseMismatchError):
                mpr.resolve_reuse_candidate(
                    bad_tar, root / "reuse-bad", component="engine", expected_hash=SRC_ENGINE,
                    platform_key="linux-aarch64", backend="cuda",
                )

    def test_inspect_cuobjdump_arches_normalizes_sm_and_compute_ptx_entries(self):
        with tempfile.TemporaryDirectory() as d:
            poly = Path(d) / "strata-poly"
            poly.write_bytes(b"\x7fELF")

            def fake_run(cmd, **kw):
                if "--list-elf" in cmd:
                    out = (
                        "ELF file    1: strata-poly.1.sm_121.cubin\n"
                        "ELF file    2: strata-poly.2.sm_121a.cubin\n"
                    )
                    return subprocess.CompletedProcess(cmd, 0, out, "")
                if "--list-ptx" in cmd:
                    out = (
                        "PTX file    1: strata-poly.1.sm_121.ptx\n"
                        "PTX file    2: strata-poly.2.sm_121a.ptx\n"
                        "PTX file    3: x.compute_89.ptx\n"
                        "PTX file    4: strata-poly.4.compute_121.ptx\n"
                    )
                    return subprocess.CompletedProcess(cmd, 0, out, "")
                return subprocess.CompletedProcess(cmd, 1, "", "")

            with mock.patch("subprocess.run", side_effect=fake_run):
                sm_arches, ptx_arches = mpr.inspect_cuobjdump_arches([poly], cuobjdump="/fake/cuobjdump")

            self.assertEqual(sm_arches, ["sm_121", "sm_121a"])
            self.assertEqual(ptx_arches, ["compute_89", "compute_121", "compute_121a"])


if __name__ == "__main__":
    unittest.main()
