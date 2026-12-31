"""Unit tests for tools/packaging/make_poly_hip_linux_release.py."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGING_DIR = REPO_ROOT / "tools" / "packaging"
TERMINAL_DIR = REPO_ROOT / "terminal"

for _p in (str(PACKAGING_DIR), str(TERMINAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_poly_hip_linux_release as hip_rel  # noqa: E402
import setup  # noqa: E402


def _make_elf64_x86_64_stub() -> bytes:
    """Return a minimal 64-byte ELF64 little-endian x86_64 header stub."""
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + (b"\x00" * 8)
    header = struct.pack(
        "<HHIQQQIHHHHHH",
        2,      # e_type = ET_EXEC
        62,     # e_machine = EM_X86_64
        1,      # e_version = EV_CURRENT
        0,      # e_entry
        0,      # e_phoff
        0,      # e_shoff
        0,      # e_flags
        64,     # e_ehsize
        0,      # e_phentsize
        0,      # e_phnum
        0,      # e_shentsize
        0,      # e_shnum
        0,      # e_shstrndx
    )
    return ident + header


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MakePolyHipLinuxReleaseTests(unittest.TestCase):
    def test_families_match_setup_and_unknown_rejected(self) -> None:
        self.assertEqual(hip_rel.POLY_HIP_FAMILIES, setup.POLY_HIP_FAMILIES)
        self.assertEqual(
            list(hip_rel.POLY_HIP_FAMILIES),
            ["rdna4", "rdna3", "igpu", "rdna2", "rdna1"],
        )
        self.assertEqual(
            hip_rel.parse_families(None),
            ["rdna4", "rdna3", "igpu", "rdna2", "rdna1"],
        )
        self.assertEqual(hip_rel.parse_families("rdna4, rdna2;rdna4"), ["rdna4", "rdna2"])
        for bad in ("rdna5", "gfx1201", "cuda"):
            with self.assertRaises(ValueError):
                hip_rel.parse_families(bad)
            with self.assertRaises(ValueError):
                hip_rel.asset_name(bad)

    def test_asset_naming_matches_setup_contract(self) -> None:
        src = setup.source_hash(setup.ENGINE_SOURCES)
        for fam in setup.POLY_HIP_FAMILIES:
            name = hip_rel.asset_name(fam)
            self.assertEqual(name, f"strata-poly-linux-x64-hip-{fam}-{src}.tar.gz")
            if not setup.WIN:
                self.assertEqual(name, setup.POLY_HIP_ASSET.format(family=fam, src=src))

    def test_build_cmake_defs_and_launcher_handling(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-hip-cmake-") as td:
            rocm = Path(td) / "rocm"
            sysdeps = rocm / "lib" / "rocm_sysdeps"
            bitcode = rocm / "lib" / "llvm" / "amdgcn" / "bitcode"
            sysdeps.mkdir(parents=True)
            bitcode.mkdir(parents=True)

            with mock.patch.object(
                hip_rel.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/ccache" if name == "ccache" else None,
            ):
                defs = hip_rel.build_cmake_defs(
                    ["gfx1100", "gfx1101", "gfx1102", "gfx1151"],
                    rocm,
                    compiler_launcher="auto",
                )
            for expected in (
                "-DCMAKE_BUILD_TYPE=Release",
                "-DSTRATA_ENABLE_HIP=ON",
                "-DSTRATA_ENABLE_CUDA=OFF",
                "-DSTRATA_BUILD_TESTS=OFF",
                "-DSTRATA_PORTABLE=ON",
                "-DSTRATA_POLY_MINIMAL_UPSTREAM=ON",
                "-DSTRATA_POLY_HIP_OFFLOAD_COMPRESS=ON",
                "-DGGML_CCACHE=OFF",
                "-DCMAKE_HIP_ARCHITECTURES=gfx1100;gfx1101;gfx1102;gfx1151",
                f"-DCMAKE_C_COMPILER={rocm.as_posix()}/llvm/bin/clang",
                f"-DCMAKE_CXX_COMPILER={rocm.as_posix()}/llvm/bin/clang++",
                f"-DCMAKE_HIP_COMPILER={rocm.as_posix()}/llvm/bin/clang++",
                f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm.as_posix()}",
                f"-DCMAKE_PREFIX_PATH={rocm.as_posix()};{sysdeps.as_posix()}",
                f"-DCMAKE_HIP_FLAGS=--rocm-path={rocm.as_posix()} --rocm-device-lib-path={bitcode.as_posix()}",
                "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,'$ORIGIN:$ORIGIN/rocm/lib' -Wl,--enable-new-dtags",
                "-DCMAKE_C_COMPILER_LAUNCHER=/usr/bin/ccache",
                "-DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/ccache",
                "-DCMAKE_HIP_COMPILER_LAUNCHER=/usr/bin/ccache",
            ):
                self.assertIn(expected, defs)

            defs_none = hip_rel.build_cmake_defs(
                ["gfx1200", "gfx1201"],
                rocm,
                minimal_upstream=False,
                hip_offload_compress=False,
                compiler_launcher="none",
            )
            self.assertIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=OFF", defs_none)
            self.assertIn("-DSTRATA_POLY_HIP_OFFLOAD_COMPRESS=OFF", defs_none)
            self.assertFalse(any("COMPILER_LAUNCHER" in d for d in defs_none))

            with self.assertRaises(SystemExit):
                hip_rel.resolve_hip_launcher("sccache", which=lambda name: f"/usr/bin/{name}")

            # auto mode ignores sccache even when ccache is absent
            launcher, ldefs = hip_rel.resolve_hip_launcher(
                "auto",
                which=lambda name: "/usr/bin/sccache" if name == "sccache" else None,
            )
            self.assertIsNone(launcher)
            self.assertEqual(ldefs, [])

    def test_package_family_end_to_end_and_fail_closed_gates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-hip-pkg-") as td:
            root = Path(td)
            rocm = root / "rocm"
            (rocm / ".info").mkdir(parents=True)
            (rocm / ".info" / "version").write_text("7.2.4\n", encoding="utf-8")
            (rocm / ".kpack").mkdir(parents=True)
            (rocm / ".kpack" / "blas_lib_gfx1200.kpack").write_bytes(b"kpack-1200")
            (rocm / ".kpack" / "blas_lib_gfx1201.kpack").write_bytes(b"kpack-1201")
            bdir = root / "build-rdna4"
            bdir.mkdir()
            stub_elf = _make_elf64_x86_64_stub()
            (bdir / "strata-poly").write_bytes(stub_elf)
            out_dir = root / "out"

            def fake_collect(staged_bin: Path, rocm_root: Path, stage_dir: Path, archs) -> None:
                lib_dir = stage_dir / "rocm" / "lib"
                lib_dir.mkdir(parents=True, exist_ok=True)
                (lib_dir / "librocblas.so.5").write_bytes(stub_elf)
                (lib_dir / "SYSTEM-LIBS.txt").write_text("libc.so.6\n", encoding="utf-8")

            def fake_tune(rocm_root: Path, stage_dir: Path, archs, *, require_tuning: bool) -> None:
                info = stage_dir / "BUILD.json"
                meta = json.loads(info.read_text(encoding="utf-8"))
                meta["hipblaslt_version"] = 100500
                info.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

            with mock.patch.object(hip_rel.binary_deps, "archive_uncovered", return_value=[]):
                res = hip_rel.package_family(
                    "rdna4",
                    rocm_root=rocm,
                    out_dir=out_dir,
                    build_dir=bdir,
                    tag="v0.2.20-poly.20",
                    commit="a" * 40,
                    jobs=1,
                    stage_only=True,
                    collect_libs_fn=fake_collect,
                    stage_tuning_fn=fake_tune,
                    patch_rpaths_fn=lambda stage, bin_path: None,
                )

            archive = Path(res["archive"])
            sha_file = Path(res["sha256_file"])
            self.assertTrue(archive.is_file())
            self.assertTrue(sha_file.is_file())
            digest = _sha256_file(archive)
            self.assertEqual(res["sha256"], digest)
            self.assertEqual(sha_file.read_text(encoding="utf-8"), f"{digest}  {archive.name}\n")

            unpack = root / "unpack"
            unpack.mkdir()
            with tarfile.open(archive, "r:gz") as tf:
                members = tf.getmembers()
                names = [m.name for m in members]
                self.assertIn("strata-poly", names)
                self.assertIn("BUILD.json", names)
                self.assertIn("rocm/lib/librocblas.so.5", names)
                self.assertIn("kpack/blas_lib_gfx1200.kpack", names)
                self.assertIn("kpack/blas_lib_gfx1201.kpack", names)
                for m in members:
                    self.assertFalse(m.name.startswith("/"))
                    self.assertNotIn("..", m.name.split("/"))
                    self.assertFalse(m.issym())
                    self.assertFalse(m.islnk())
                    self.assertTrue(m.isfile())
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(unpack, filter="data")
                else:
                    tf.extractall(unpack)

            meta, archs, matches = setup._poly_hip_matches(
                unpack,
                setup.source_hash(setup.ENGINE_SOURCES),
                {"gfx1200", "gfx1201"},
            )
            self.assertTrue(matches, f"BUILD.json did not match setup._poly_hip_matches: {meta}")
            self.assertEqual(archs, {"gfx1200", "gfx1201"})
            self.assertEqual(meta["source"], "release-hip")
            self.assertEqual(meta["platform"], "linux-x64")
            self.assertEqual(meta["family"], "rdna4")
            self.assertEqual(meta["rocm"], "7.2.4")
            self.assertEqual(meta["hipblaslt_version"], 100500)
            self.assertEqual(meta["vision"], "none")
            self.assertEqual(meta["lib_dirs"], ["rocm/lib"])
            self.assertEqual(meta["commit"], "a" * 40)
            self.assertEqual(meta["polystrata"], "v0.2.20-poly.20")
            self.assertTrue(meta["portable"])

            # Fail closed on uncovered ELF dependencies
            with mock.patch.object(
                hip_rel.binary_deps,
                "archive_uncovered",
                return_value=[("strata-poly", "libmissing.so.1")],
            ):
                with self.assertRaisesRegex(RuntimeError, "uncovered ELF dependencies"):
                    hip_rel.package_family(
                        "rdna4",
                        rocm_root=rocm,
                        out_dir=root / "out-uncov",
                        build_dir=bdir,
                        stage_only=True,
                        jobs=1,
                        collect_libs_fn=fake_collect,
                        stage_tuning_fn=fake_tune,
                        patch_rpaths_fn=lambda stage, bin_path: None,
                    )
            self.assertEqual(list((root / "out-uncov").glob("*.tar.gz")), [])

            # Fail closed on archive exceeding size limit
            with mock.patch.object(hip_rel, "TWO_GIB", 1), \
                 mock.patch.object(hip_rel.binary_deps, "archive_uncovered", return_value=[]):
                with self.assertRaisesRegex(RuntimeError, "2 GiB"):
                    hip_rel.package_family(
                        "rdna4",
                        rocm_root=rocm,
                        out_dir=root / "out-big",
                        build_dir=bdir,
                        stage_only=True,
                        jobs=1,
                        collect_libs_fn=fake_collect,
                        stage_tuning_fn=fake_tune,
                        patch_rpaths_fn=lambda stage, bin_path: None,
                    )
            self.assertEqual(list((root / "out-big").glob("*.tar.gz")), [])

            # Fail closed on missing or non-ELF strata-poly
            bad_bdir = root / "build-bad"
            bad_bdir.mkdir()
            with self.assertRaises(FileNotFoundError):
                hip_rel.package_family(
                    "rdna4", rocm_root=rocm, out_dir=root / "out-miss", build_dir=bad_bdir, stage_only=True,
                )
            (bad_bdir / "strata-poly").write_bytes(b"not-an-elf-binary")
            with self.assertRaisesRegex(ValueError, "not an ELF"):
                hip_rel.package_family(
                    "rdna4", rocm_root=rocm, out_dir=root / "out-nonelf", build_dir=bad_bdir, stage_only=True,
                )

    def test_patch_rpaths_fails_closed_when_patchelf_missing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-hip-rpath-") as td:
            stage = Path(td) / "stage"
            (stage / "rocm" / "lib").mkdir(parents=True)
            staged_bin = stage / "strata-poly"
            staged_bin.write_bytes(_make_elf64_x86_64_stub())
            with mock.patch.object(hip_rel.shutil, "which", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "patchelf is required"):
                    hip_rel._patch_rpaths(stage, staged_bin)

    def test_dry_run_cli_without_rocm(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-hip-dry-") as td:
            out_dir = Path(td) / "out"
            res = subprocess.run(
                [
                    sys.executable,
                    str(PACKAGING_DIR / "make_poly_hip_linux_release.py"),
                    "--family", "rdna4",
                    "--rocm-root", str(Path(td) / "no-such-rocm"),
                    "--out", str(out_dir),
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            payload = json.loads(res.stdout)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["src"], setup.source_hash(setup.ENGINE_SOURCES))
            self.assertEqual(len(payload["families"]), 1)
            item = payload["families"][0]
            self.assertEqual(item["family"], "rdna4")
            self.assertEqual(item["archs"], ["gfx1200", "gfx1201"])
            self.assertEqual(item["asset"], hip_rel.asset_name("rdna4", payload["src"]))
            self.assertIn("-DGGML_CCACHE=OFF", item["cmake_defs"])
            self.assertFalse(out_dir.exists())

    def test_bundle_mode_dry_run_and_stage_only_rdna3_strix_halo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-hip-bundle-") as td:
            root = Path(td)
            out_dry = root / "out-dry"
            res_dry = subprocess.run(
                [
                    sys.executable,
                    str(PACKAGING_DIR / "make_poly_hip_linux_release.py"),
                    "--family", "rdna3",
                    "--rocm-root", str(root / "no-rocm"),
                    "--out", str(out_dry),
                    "--bundle",
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res_dry.returncode, 0, res_dry.stderr)
            dry_payload = json.loads(res_dry.stdout)
            item = dry_payload["families"][0]
            self.assertEqual(item["family"], "rdna3")
            self.assertIn("gfx1151", item["archs"])
            self.assertEqual(item["bundle_platform"], "linux-x86_64-hip-rdna3")
            self.assertEqual(item["bundle_asset"], "polystrata-linux-x86_64-hip-rdna3.tar.gz")

            rocm = root / "rocm"
            (rocm / ".info").mkdir(parents=True)
            (rocm / ".info" / "version").write_text("7.14.1\n", encoding="utf-8")
            bdir = root / "build-rdna3"
            bdir.mkdir()
            stub_elf = _make_elf64_x86_64_stub()
            (bdir / "strata-poly").write_bytes(stub_elf)

            def fake_collect(staged_bin: Path, rocm_root: Path, stage_dir: Path, archs) -> None:
                lib_dir = stage_dir / "rocm" / "lib"
                lib_dir.mkdir(parents=True, exist_ok=True)
                (lib_dir / "libamdhip64.so.7").write_bytes(stub_elf)

            out_dir = root / "out"
            with mock.patch.object(hip_rel.binary_deps, "archive_uncovered", return_value=[]):
                res = hip_rel.package_family(
                    "rdna3",
                    rocm_root=rocm,
                    out_dir=out_dir,
                    build_dir=bdir,
                    tag="v0.2.20-poly.20",
                    commit="b" * 40,
                    jobs=1,
                    stage_only=True,
                    build_bundle=True,
                    bundle_version="0.2.20-poly.20",
                    bundle_skip_python=True,
                    collect_libs_fn=fake_collect,
                    stage_tuning_fn=lambda *a, **kw: None,
                    patch_rpaths_fn=lambda *a, **kw: None,
                )
            self.assertIn("bundle", res)
            bundle = res["bundle"]
            self.assertEqual(Path(bundle["archive"]).name, "polystrata-linux-x86_64-hip-rdna3.tar.gz")
            self.assertTrue(Path(bundle["archive"]).is_file())
            self.assertTrue(Path(bundle["sha256_file"]).is_file())
            self.assertEqual(bundle["platform"], "linux-x86_64-hip-rdna3")

if __name__ == "__main__":
    unittest.main()
