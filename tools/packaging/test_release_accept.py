"""Unit tests for tools/packaging/release_accept.py."""
from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PACKAGING_DIR = Path(__file__).resolve().parent
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import release_accept as ra  # noqa: E402

SAMPLE_COMMIT_40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_posix_stub(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nset -eu\n" + body, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_posix_mock_install(
    root: Path,
    *,
    use_current_layout: bool = False,
    version: str = "0.2.20",
    doctor_rc: int = 0,
    doctor_stdout: str = "Summary: 7 ok, 0 warn, 0 fail, 1 info",
    update_rc: int = 0,
    update_stdout: str = "PolyStrata 0.2.20 is already up to date.",
    poly_rc: int = 2,
    include_vision: bool = True,
    include_omni: bool = True,
) -> Path:
    bundle = (root / "current") if use_current_layout else root
    _write_posix_stub(
        bundle / "bin" / "polystrata",
        f"""
case "${{1:-}}" in
  --version)
    printf 'PolyStrata {version}\\n'
    exit 0
    ;;
  doctor)
    printf '%s\\n' '{doctor_stdout}'
    exit {doctor_rc}
    ;;
  update)
    printf '%s\\n' '{update_stdout}'
    exit {update_rc}
    ;;
  *)
    printf 'unexpected arg: %s\\n' "${{1:-}}" >&2
    exit 64
    ;;
esac
""",
    )
    _write_posix_stub(
        bundle / "engine" / "strata-poly",
        f"""
if [ "${{1:-}}" = "--help" ]; then
  printf 'usage: strata-poly [options]\\n'
  exit {poly_rc}
fi
exit 1
""",
    )
    if include_vision:
        _write_posix_stub(
            bundle / "engine" / "strata-vision",
            """
if [ "${1:-}" = "--version" ]; then
  printf 'strata-vision 0.2.20\\n'
  exit 0
fi
exit 1
""",
        )
    if include_omni:
        _write_posix_stub(
            bundle / "engine" / "strata-omni",
            """
if [ "${1:-}" = "--version" ]; then
  printf 'strata-omni 0.2.20\\n'
  exit 0
fi
exit 1
""",
        )
    return root


class CleanEnvTests(unittest.TestCase):
    def test_build_clean_env_posix_strips_dirty_vars_and_sets_stock_path(self) -> None:
        dirty = {
            "PATH": "/opt/cuda/bin:/opt/conda/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": "/tmp/clean-home",
            "USER": "tester",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TMPDIR": "/tmp/custom-tmp",
            "STRATA_MODEL": "/tmp/m",
            "POLYSTRATA_ENGINE_DIR": "/opt/dev/engine",
            "CUDA_VISIBLE_DEVICES": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "ROCM_PATH": "/opt/rocm",
            "HIP_VISIBLE_DEVICES": "0",
            "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
            "SYCL_DEVICE_FILTER": "level_zero:gpu",
            "ONEAPI_ROOT": "/opt/intel/oneapi",
            "DYLD_LIBRARY_PATH": "/opt/dev/lib",
            "DYLD_INSERT_LIBRARIES": "/tmp/hook.dylib",
            "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
            "LD_PRELOAD": "/tmp/hook.so",
            "PYTHONPATH": "/opt/dev/py",
            "PYTHONHOME": "/opt/conda",
            "UNRELATED_DEV_VAR": "leak",
        }
        env = ra.build_clean_env("linux", dirty)
        self.assertEqual(env["PATH"], "/usr/bin:/bin")
        self.assertEqual(env["HOME"], "/tmp/clean-home")
        self.assertEqual(env["USER"], "tester")
        self.assertEqual(env["LANG"], "C.UTF-8")
        self.assertEqual(env["LC_ALL"], "C.UTF-8")
        self.assertEqual(env["TMPDIR"], "/tmp/custom-tmp")
        for forbidden in (
            "STRATA_MODEL",
            "POLYSTRATA_ENGINE_DIR",
            "CUDA_VISIBLE_DEVICES",
            "CUBLAS_WORKSPACE_CONFIG",
            "ROCM_PATH",
            "HIP_VISIBLE_DEVICES",
            "HSA_OVERRIDE_GFX_VERSION",
            "SYCL_DEVICE_FILTER",
            "ONEAPI_ROOT",
            "DYLD_LIBRARY_PATH",
            "DYLD_INSERT_LIBRARIES",
            "LD_LIBRARY_PATH",
            "LD_PRELOAD",
            "PYTHONPATH",
            "PYTHONHOME",
            "UNRELATED_DEV_VAR",
        ):
            self.assertNotIn(forbidden, env)

        env_mac = ra.build_clean_env("darwin", {"HOME": "/tmp/h", "DYLD_FALLBACK_LIBRARY_PATH": "/opt/lib"})
        self.assertEqual(env_mac, {"HOME": "/tmp/h", "PATH": "/usr/bin:/bin"})

    def test_build_clean_env_windows_strips_dirty_vars_and_preserves_os_vars(self) -> None:
        dirty = {
            "Path": r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;C:\Python312",
            "SystemRoot": r"C:\Windows",
            "COMSPEC": r"C:\Windows\system32\cmd.exe",
            "TEMP": r"C:\Temp",
            "TMP": r"C:\Temp",
            "USERPROFILE": r"C:\Users\tester",
            "APPDATA": r"C:\Users\tester\AppData\Roaming",
            "LOCALAPPDATA": r"C:\Users\tester\AppData\Local",
            "STRATA_HOME": r"C:\dev",
            "POLYSTRATA_INSTALL_DIR": r"C:\dev\ps",
            "Cuda_Path": r"C:\CUDA",
            "CUBLASLT_LOG_LEVEL": "5",
            "PYTHONPATH": r"C:\dev\py",
            "LD_LIBRARY_PATH": "/x",
        }
        for pname in ("nt", "windows"):
            env = ra.build_clean_env(pname, dirty)
            self.assertEqual(
                env["PATH"],
                r"C:\Windows\system32;C:\Windows;C:\Windows\System32\Wbem;C:\Windows\System32\WindowsPowerShell\v1.0",
            )
            self.assertEqual(env["SYSTEMROOT"], r"C:\Windows")
            self.assertEqual(env["COMSPEC"], r"C:\Windows\system32\cmd.exe")
            self.assertEqual(env["TEMP"], r"C:\Temp")
            self.assertEqual(env["TMP"], r"C:\Temp")
            self.assertEqual(env["USERPROFILE"], r"C:\Users\tester")
            self.assertEqual(env["APPDATA"], r"C:\Users\tester\AppData\Roaming")
            self.assertEqual(env["LOCALAPPDATA"], r"C:\Users\tester\AppData\Local")
            for k in env:
                self.assertFalse(k.upper().startswith(("STRATA_", "POLYSTRATA_", "CUDA_", "CUBLAS")))
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotIn("LD_LIBRARY_PATH", env)


class IntegrityParsingTests(unittest.TestCase):
    def test_parse_manifest_crlf_comments_and_errors(self) -> None:
        h1 = "A" * 64
        h2 = "0" * 64
        text = (
            "# platform version filename sha256 bytes\r\n"
            "\r\n"
            f"macos-arm64 0.2.20 polystrata-macos-arm64.tar.gz {h1} 123456\r\n"
            f"linux-x86_64 0.2.20 polystrata-linux-x86_64.tar.gz {h2} 987654\r\n"
        )
        parsed = ra.parse_manifest(text)
        self.assertEqual(set(parsed.keys()), {"macos-arm64", "linux-x86_64"})
        self.assertEqual(parsed["macos-arm64"]["sha256"], "a" * 64)
        self.assertEqual(parsed["macos-arm64"]["bytes"], 123456)
        self.assertEqual(parsed["linux-x86_64"]["filename"], "polystrata-linux-x86_64.tar.gz")

        with self.assertRaises(ValueError):
            ra.parse_manifest("linux-x86_64 0.2.20 only-four-fields " + h1)
        with self.assertRaises(ValueError):
            ra.parse_manifest("linux-x86_64 0.2.20 f.tar.gz not-a-sha 100")
        with self.assertRaises(ValueError):
            ra.parse_manifest(f"linux-x86_64 0.2.20 f.tar.gz {h1} -1")

    def test_parse_sha256sums_crlf_and_binary_marker(self) -> None:
        h1 = "F" * 64
        h2 = "1" * 64
        text = (
            "# checksums\r\n"
            f"{h1}  polystrata-macos-arm64.tar.gz\r\n"
            f"{h2} *polystrata-windows-x86_64.zip\r\n"
        )
        sums = ra.parse_sha256sums(text)
        self.assertEqual(sums["polystrata-macos-arm64.tar.gz"], "f" * 64)
        self.assertEqual(sums["polystrata-windows-x86_64.zip"], "1" * 64)

        with self.assertRaises(ValueError):
            ra.parse_sha256sums("deadbeef  polystrata-linux-x86_64.tar.gz\n")

    def test_verify_archive_integrity_pass_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = b"polystrata-archive-bytes-1234567890"
            arc = root / "polystrata-linux-x86_64.tar.gz"
            arc.write_bytes(payload)
            digest = _sha256_bytes(payload)
            size = len(payload)

            manifest = root / "polystrata-manifest.txt"
            manifest.write_text(
                f"linux-x86_64 0.2.20 {arc.name} {digest.upper()} {size}\r\n",
                encoding="utf-8",
            )
            sums = root / "SHA256SUMS.txt"
            sums.write_text(f"{digest}  {arc.name}\r\n", encoding="utf-8")

            ok_res = ra.verify_archive_integrity(
                arc,
                expected_sha256=digest.upper(),
                manifest_path=manifest,
                sha256sums_path=sums,
            )
            self.assertTrue(ok_res["ok"], ok_res)
            self.assertEqual(ok_res["sha256"], digest)
            self.assertEqual(ok_res["bytes"], size)
            self.assertEqual(ok_res["errors"], [])

            # SHA mismatch
            bad_sha = ra.verify_archive_integrity(arc, expected_sha256="0" * 64)
            self.assertFalse(bad_sha["ok"])
            self.assertTrue(any("SHA-256 mismatch" in e for e in bad_sha["errors"]))

            # Byte-size mismatch in manifest (same sha, wrong size)
            bad_size_manifest = root / "bad-size-manifest.txt"
            bad_size_manifest.write_text(
                f"linux-x86_64 0.2.20 {arc.name} {digest} {size + 1}\n",
                encoding="utf-8",
            )
            bad_size = ra.verify_archive_integrity(arc, manifest_path=bad_size_manifest)
            self.assertFalse(bad_size["ok"])
            self.assertTrue(any("byte-size mismatch" in e for e in bad_size["errors"]))

            # Missing platform row
            missing_plat = ra.verify_archive_integrity(
                arc, manifest_path=manifest, platform_key="macos-arm64"
            )
            self.assertFalse(missing_plat["ok"])
            self.assertTrue(any("macos-arm64" in e for e in missing_plat["errors"]))


class LinuxElfHelpersTests(unittest.TestCase):
    def test_parse_ldd_output_cuda13_vs_driver(self) -> None:
        sample = """\
\tlinux-vdso.so.1 (0x00007ffc)
\tlibcublas.so.13 => /opt/engine/libcublas.so.13 (0x00007f01)
\tlibcublasLt.so.13 => not found
\tlibcudart.so.13 => not found
\tlibcuda.so.1 => not found
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f02)
"""
        strict_missing = ra.parse_ldd_output(sample, allow_no_gpu_driver=False)
        self.assertEqual(strict_missing, ["libcublasLt.so.13", "libcudart.so.13", "libcuda.so.1"])

        # Bundled CUDA 13 runtime libs MUST still fail even with allow_no_gpu_driver=True
        no_drv_missing = ra.parse_ldd_output(sample, allow_no_gpu_driver=True)
        self.assertEqual(no_drv_missing, ["libcublasLt.so.13", "libcudart.so.13"])

        driver_only = "\tlibcuda.so.1 => not found\n\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x1)\n"
        self.assertEqual(ra.parse_ldd_output(driver_only, allow_no_gpu_driver=False), ["libcuda.so.1"])
        self.assertEqual(ra.parse_ldd_output(driver_only, allow_no_gpu_driver=True), [])

    def test_parse_readelf_runpath(self) -> None:
        out = """\
 0x0000000000000001 (NEEDED)             Shared library: [libcublas.so.13]
 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN:$ORIGIN/../lib]
 0x000000000000000f (RPATH)              Library rpath: [/custom/path]
"""
        self.assertEqual(ra.parse_readelf_runpath(out), ["$ORIGIN", "$ORIGIN/../lib", "/custom/path"])
        self.assertEqual(ra.parse_readelf_runpath("0x01 (NEEDED) Shared library: [libc.so.6]\n"), [])


class JargonNormalizationTests(unittest.TestCase):
    def test_normalize_jargon_and_idempotency(self) -> None:
        raw = "0-env S75 slot_med=24.1 slot_sum=96.4 itl95=31ms ov=False vs ov=True"
        expected = (
            "default settings 75% shared prefix per-user med=24.1 "
            "total concurrent=96.4 p95 latency=31ms serialized vs overlapped"
        )
        out = ra.normalize_jargon(raw)
        self.assertEqual(out, expected)
        self.assertEqual(ra.normalize_jargon(out), expected)


class PreflightTests(unittest.TestCase):
    def test_parsers(self) -> None:
        meminfo = (
            "MemTotal:       33554432 kB\n"
            "MemFree:         2097152 kB\n"
            "MemAvailable:   16777216 kB\n"
            "SwapTotal:       4194304 kB\n"
            "SwapFree:        3145728 kB\n"
        )
        parsed = ra.parse_meminfo(meminfo)
        self.assertEqual(parsed["total_ram_gib"], 32.0)
        self.assertEqual(parsed["free_ram_gib"], 16.0)
        self.assertEqual(parsed["swap_total_mib"], 4096.0)
        self.assertEqual(parsed["swap_used_mib"], 1024.0)

        vm_stat = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 65536.\n"
            "Pages inactive: 262144.\n"
            "Pages speculative: 0.\n"
            "Pages purgeable: 0.\n"
        )
        self.assertEqual(ra.parse_macos_vm_stat(vm_stat), 5.0)
        self.assertEqual(
            ra.parse_macos_swapusage("vm.swapusage: total = 4.00G  used = 512.50M  free = 3.50G"),
            {"swap_total_mib": 4096.0, "swap_used_mib": 512.5},
        )

        smi = "0, NVIDIA GeForce RTX 4090, 512, 23500, 3, 42\n1, NVIDIA L40, 100, 45000, [N/A], 39\n"
        gpus = ra.parse_nvidia_smi_csv(smi)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["memory_free_mib"], 23500.0)
        self.assertEqual(gpus[0]["utilization_gpu_pct"], 3.0)
        self.assertIsNone(gpus[1]["utilization_gpu_pct"])

    def test_classify_preflight_idle_vs_constrained(self) -> None:
        idle_snap = {
            "os": "linux",
            "arch": "x86_64",
            "total_ram_gib": 32.0,
            "free_ram_gib": 18.0,
            "swap_total_mib": 0.0,
            "swap_used_mib": 0.0,
            "gpus": [
                {
                    "index": 0,
                    "name": "RTX 4090",
                    "memory_used_mib": 400.0,
                    "memory_free_mib": 23600.0,
                    "utilization_gpu_pct": 2.0,
                    "temperature_gpu_c": 40.0,
                }
            ],
        }
        res_idle = ra.classify_preflight(idle_snap, min_free_ram_gib=12.0, min_free_vram_mib=20000.0, max_gpu_util=10.0)
        self.assertTrue(res_idle["ok"])
        self.assertEqual(res_idle["desktop_state"], "idle")
        self.assertEqual(res_idle["warnings"], [])

        # 16 GiB Mac with 7.0 GiB free (43.75% >= 40%) -> idle
        mac_ok = ra.classify_preflight({"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 7.0, "gpus": None})
        self.assertEqual(mac_ok["desktop_state"], "idle")

        # 16 GiB Mac with 5.0 GiB free (31.25% < 40% and < 12 GiB) -> constrained (ok=True when no explicit gate)
        mac_busy = ra.classify_preflight({"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 5.0, "gpus": None})
        self.assertTrue(mac_busy["ok"])
        self.assertEqual(mac_busy["desktop_state"], "constrained")
        self.assertTrue(mac_busy["warnings"])

        # Explicit VRAM gate violation -> fail-closed
        vram_fail = ra.classify_preflight(idle_snap, min_free_vram_mib=24000.0)
        self.assertFalse(vram_fail["ok"])
        self.assertEqual(vram_fail["desktop_state"], "constrained")
        self.assertTrue(any("--min-free-vram-mib" in f for f in vram_fail["gate_failures"]))

    def test_preflight_cli_exit_codes(self) -> None:
        fake_snap = {
            "os": "linux",
            "arch": "x86_64",
            "total_ram_gib": 32.0,
            "free_ram_gib": 14.0,
            "swap_total_mib": 1024.0,
            "swap_used_mib": 0.0,
            "gpus": [
                {
                    "index": 0,
                    "name": "RTX 4090",
                    "memory_used_mib": 500.0,
                    "memory_free_mib": 20000.0,
                    "utilization_gpu_pct": 5.0,
                    "temperature_gpu_c": 41.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "preflight.json"
            with mock.patch.object(ra, "collect_preflight", return_value=fake_snap):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc_ok = ra.main([
                        "preflight",
                        "--min-free-ram-gib", "12",
                        "--min-free-vram-mib", "16000",
                        "--max-gpu-util", "10",
                        "--out-json", str(out_json),
                    ])
                self.assertEqual(rc_ok, 0)
                loaded = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(loaded["desktop_state"], "idle")

                err_buf = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err_buf):
                    rc_ram_fail = ra.main(["preflight", "--min-free-ram-gib", "20"])
                self.assertEqual(rc_ram_fail, 2)
                self.assertIn("--min-free-ram-gib", err_buf.getvalue())

                err_buf2 = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err_buf2):
                    rc_vram_fail = ra.main(["preflight", "--min-free-vram-mib", "22000"])
                self.assertEqual(rc_vram_fail, 2)
                self.assertIn("--min-free-vram-mib", err_buf2.getvalue())


class VerifyTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX shell stub execution test")
    def test_verify_posix_end_to_end_pass_and_tampered_archive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            install = _create_posix_mock_install(root / "install", use_current_layout=True, version="0.2.20")
            arc_bytes = b"mock-bundle-tar-gz"
            arc = root / "polystrata-macos-arm64.tar.gz"
            arc.write_bytes(arc_bytes)
            digest = _sha256_bytes(arc_bytes)
            manifest = root / "polystrata-manifest.txt"
            manifest.write_text(f"macos-arm64 0.2.20 {arc.name} {digest} {len(arc_bytes)}\n", encoding="utf-8")
            sums = root / "SHA256SUMS.txt"
            sums.write_text(f"{digest}  {arc.name}\n", encoding="utf-8")
            out_json = root / "verify.json"

            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                result = ra.run_verify(
                    install_dir=install,
                    expected_version="0.2.20",
                    archive=arc,
                    manifest=manifest,
                    sha256sums=sums,
                    skip_codesign=True,
                    platform_name="darwin",
                    preflight_snapshot={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None},
                )
            self.assertEqual(result["verdict"], "PASS", result)
            self.assertEqual(result["errors"], [])
            self.assertTrue(result["checks"]["archive_integrity"]["ok"])
            self.assertTrue(result["checks"]["cli_version"]["ok"])
            self.assertTrue(result["checks"]["cli_doctor"]["ok"])
            self.assertTrue(result["checks"]["cli_update_check"]["ok"])
            self.assertTrue(result["checks"]["engine_strata_poly"]["ok"])
            self.assertTrue(result["checks"]["engine_strata_vision"]["ok"])
            self.assertTrue(result["checks"]["engine_strata_omni"]["ok"])

            # Tamper archive -> FAIL
            arc.write_bytes(arc_bytes + b"X")
            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                tampered = ra.run_verify(
                    install_dir=install,
                    expected_version="0.2.20",
                    archive=arc,
                    manifest=manifest,
                    sha256sums=sums,
                    skip_codesign=True,
                    platform_name="darwin",
                    preflight_snapshot={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None},
                )
            self.assertEqual(tampered["verdict"], "FAIL")
            self.assertFalse(tampered["checks"]["archive_integrity"]["ok"])
            self.assertTrue(any("mismatch" in e for e in tampered["errors"]))

            # CLI exit code check with --out-json on tampered archive
            with (
                mock.patch.object(ra.binary_deps, "uncovered", return_value=[]),
                mock.patch.object(ra, "_normalize_platform", return_value="darwin"),
                mock.patch.object(ra, "collect_preflight", return_value={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None}),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = ra.main([
                    "verify",
                    "--install-dir", str(install),
                    "--archive", str(arc),
                    "--manifest", str(manifest),
                    "--skip-codesign",
                    "--out-json", str(out_json),
                ])
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["verdict"], "FAIL")

    @unittest.skipIf(os.name == "nt", "POSIX shell stub execution test")
    def test_verify_failing_doctor_and_update_available_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Doctor returns rc=0 but reports "1 fail" in summary -> must FAIL
            install_bad_doc = _create_posix_mock_install(
                root / "bad_doc",
                doctor_rc=0,
                doctor_stdout="Summary: 6 ok, 0 warn, 1 fail, 0 info",
            )
            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res = ra.run_verify(
                    install_dir=install_bad_doc,
                    skip_codesign=True,
                    platform_name="darwin",
                    preflight_snapshot={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None},
                )
            self.assertEqual(res["verdict"], "FAIL")
            self.assertFalse(res["checks"]["cli_doctor"]["ok"])
            self.assertEqual(res["checks"]["cli_doctor"]["fail_count"], 1)

            # Update available fails unless --allow-update-available is passed
            install_upd = _create_posix_mock_install(
                root / "upd_avail",
                update_stdout="PolyStrata 0.2.21 is available (installed: 0.2.20).",
            )
            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_block = ra.run_verify(
                    install_dir=install_upd,
                    skip_codesign=True,
                    allow_update_available=False,
                    platform_name="darwin",
                    preflight_snapshot={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None},
                )
                res_allow = ra.run_verify(
                    install_dir=install_upd,
                    skip_codesign=True,
                    allow_update_available=True,
                    platform_name="darwin",
                    preflight_snapshot={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None},
                )
            self.assertEqual(res_block["verdict"], "FAIL")
            self.assertFalse(res_block["checks"]["cli_update_check"]["ok"])
            self.assertEqual(res_allow["verdict"], "PASS", res_allow)
            self.assertTrue(res_allow["checks"]["cli_update_check"]["ok"])

    def test_verify_windows_missing_dll_0xc0000135_and_cuda_dlls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bin").mkdir()
            (root / "engine").mkdir()
            (root / "bin" / "polystrata.cmd").write_text("@echo off\r\n", encoding="utf-8")
            (root / "engine" / "strata-poly.exe").write_bytes(b"stub")
            (root / "engine" / "BUILD.json").write_text(json.dumps({"cuda": "13.0"}), encoding="utf-8")

            for bad_rc in (0xC0000135, -1073741515):
                def fake_runner(cmd, *, env=None, cwd=None, timeout=30.0):
                    s = cmd if isinstance(cmd, str) else " ".join(cmd)
                    if "--version" in s:
                        return 0, "PolyStrata 0.2.20\n", ""
                    if "doctor" in s:
                        return 0, "Summary: 6 ok, 0 warn, 0 fail, 0 info\n", ""
                    if "update" in s:
                        return 0, "PolyStrata 0.2.20 is already up to date.\n", ""
                    if "strata-poly.exe" in s:
                        return bad_rc, "", ""
                    return 0, "", ""

                with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                    res = ra.run_verify(
                        install_dir=root,
                        expected_version="0.2.20",
                        platform_name="windows",
                        runner=fake_runner,
                        preflight_snapshot={"os": "windows", "arch": "amd64", "total_ram_gib": 32.0, "free_ram_gib": 20.0, "gpus": None},
                    )
                self.assertEqual(res["verdict"], "FAIL")
                poly_chk = res["checks"]["engine_strata_poly"]
                self.assertFalse(poly_chk["ok"])
                self.assertTrue(poly_chk["missing_dll"])
                self.assertIn("0xC0000135", poly_chk["error"])
                self.assertIn("STATUS_DLL_NOT_FOUND", poly_chk["error"])
                # Also flags missing cublas64_13.dll and cublasLt64_13.dll
                dll_chk = res["checks"]["windows_runtime_dlls"]
                self.assertFalse(dll_chk["ok"])
                self.assertEqual(dll_chk["missing_required_dlls"], ["cublas64_13.dll", "cublasLt64_13.dll"])

            # Now place both DLLs and return rc=0 -> PASS
            (root / "engine" / "cublas64_13.dll").write_bytes(b"dll")
            (root / "engine" / "cublasLt64_13.dll").write_bytes(b"dll")

            def ok_runner(cmd, *, env=None, cwd=None, timeout=30.0):
                s = cmd if isinstance(cmd, str) else " ".join(cmd)
                if "--version" in s:
                    return 0, "PolyStrata 0.2.20\n", ""
                if "doctor" in s:
                    return 0, "Summary: 6 ok, 0 warn, 0 fail, 0 info\n", ""
                if "update" in s:
                    return 0, "PolyStrata 0.2.20 is already up to date.\n", ""
                return 0, "usage: strata-poly\n", ""

            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_ok = ra.run_verify(
                    install_dir=root,
                    expected_version="0.2.20",
                    platform_name="windows",
                    runner=ok_runner,
                    preflight_snapshot={"os": "windows", "arch": "amd64", "total_ram_gib": 32.0, "free_ram_gib": 20.0, "gpus": None},
                )
            self.assertEqual(res_ok["verdict"], "PASS", res_ok)
            self.assertTrue(res_ok["checks"]["windows_runtime_dlls"]["ok"])

    def test_verify_linux_readelf_and_ldd_and_macos_metal4_weak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bin").mkdir()
            (root / "engine").mkdir()
            (root / "bin" / "polystrata").write_text("#!/bin/sh\n", encoding="utf-8")
            (root / "engine" / "strata-poly").write_bytes(b"stub")
            (root / "engine" / "strata-vision").write_bytes(b"stub")

            # Linux check: allow_no_gpu_driver=False fails on libcuda.so.1; True passes
            def linux_runner(cmd, *, env=None, cwd=None, timeout=30.0):
                assert env is not None and env.get("PATH") == "/usr/bin:/bin"
                c0 = cmd[0]
                if c0 == "readelf":
                    return 0, " 0x1d (RUNPATH) Library runpath: [$ORIGIN]\n", ""
                if c0 == "ldd":
                    return 0, "\tlibcuda.so.1 => not found\n\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x1)\n", ""
                if "--version" in cmd:
                    return 0, "PolyStrata 0.2.20\n", ""
                if "doctor" in cmd:
                    return 0, "Summary: 5 ok, 0 warn, 0 fail, 0 info\n", ""
                if "update" in cmd:
                    return 0, "PolyStrata 0.2.20 is already up to date.\n", ""
                return 0, "usage\n", ""

            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_fail = ra.run_verify(
                    install_dir=root,
                    platform_name="linux",
                    allow_no_gpu_driver=False,
                    runner=linux_runner,
                    preflight_snapshot={"os": "linux", "arch": "x86_64", "total_ram_gib": 32.0, "free_ram_gib": 20.0, "gpus": None},
                )
                res_pass = ra.run_verify(
                    install_dir=root,
                    platform_name="linux",
                    allow_no_gpu_driver=True,
                    runner=linux_runner,
                    preflight_snapshot={"os": "linux", "arch": "x86_64", "total_ram_gib": 32.0, "free_ram_gib": 20.0, "gpus": None},
                )
            self.assertEqual(res_fail["verdict"], "FAIL")
            self.assertFalse(res_fail["checks"]["linux_ldd"]["ok"])
            self.assertEqual(res_pass["verdict"], "PASS", res_pass)
            self.assertTrue(res_pass["checks"]["linux_runpath"]["ok"])
            self.assertTrue(res_pass["checks"]["linux_ldd"]["ok"])

            # macOS codesign + Metal 4 weak external check
            weak_nm_poly = "\n".join([
                "                 (undefined) weak external _OBJC_CLASS_$_MTL4CommandQueueDescriptor (from Metal)",
                "                 (undefined) weak external _OBJC_CLASS_$_MTL4ArgumentTableDescriptor (from Metal)",
                "                 (undefined) weak external _OBJC_CLASS_$_MTL4CommitOptions (from Metal)",
            ])
            strong_nm_vision = "                 (undefined) external _OBJC_CLASS_$_MTL4CommandQueueDescriptor (from Metal)\n"

            def mac_runner_ok(cmd, *, env=None, cwd=None, timeout=30.0):
                if cmd[0] == "codesign":
                    return 0, "", ""
                if cmd[0] == "nm":
                    return 0, (weak_nm_poly if cmd[-1].endswith("strata-poly") else ""), ""
                if "--version" in cmd:
                    return 0, "PolyStrata 0.2.20\n", ""
                if "doctor" in cmd:
                    return 0, "Summary: 5 ok, 0 warn, 0 fail, 0 info\n", ""
                if "update" in cmd:
                    return 0, "PolyStrata 0.2.20 is already up to date.\n", ""
                return 0, "usage\n", ""

            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_mac_ok = ra.run_verify(
                    install_dir=root,
                    platform_name="darwin",
                    check_metal4_weak=True,
                    runner=mac_runner_ok,
                    preflight_snapshot={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None},
                )
            self.assertEqual(res_mac_ok["verdict"], "PASS", res_mac_ok)
            self.assertTrue(res_mac_ok["checks"]["macos_codesign"]["ok"])
            self.assertTrue(res_mac_ok["checks"]["macos_metal4_weak"]["ok"])

            def mac_runner_strong(cmd, *, env=None, cwd=None, timeout=30.0):
                if cmd[0] == "nm" and cmd[-1].endswith("strata-vision"):
                    return 0, strong_nm_vision, ""
                return mac_runner_ok(cmd, env=env, cwd=cwd, timeout=timeout)

            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_mac_bad = ra.run_verify(
                    install_dir=root,
                    platform_name="darwin",
                    check_metal4_weak=True,
                    runner=mac_runner_strong,
                    preflight_snapshot={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None},
                )
            self.assertEqual(res_mac_bad["verdict"], "FAIL")
            self.assertFalse(res_mac_bad["checks"]["macos_metal4_weak"]["ok"])
            self.assertTrue(any("strong Metal 4" in e for e in res_mac_bad["errors"]))

    def test_verify_binary_deps_uncovered_and_macos_min_os_floor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bin").mkdir()
            (root / "engine").mkdir()
            (root / "bin" / "polystrata").write_text("#!/bin/sh\n", encoding="utf-8")
            # Write a Mach-O magic header so macho_min_os check inspects it
            (root / "engine" / "strata-poly").write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 32)

            def ok_runner(cmd, *, env=None, cwd=None, timeout=30.0):
                if "--version" in cmd:
                    return 0, "PolyStrata 0.2.20\n", ""
                if "doctor" in cmd:
                    return 0, "Summary: 5 ok, 0 warn, 0 fail, 0 info\n", ""
                if "update" in cmd:
                    return 0, "PolyStrata 0.2.20 is already up to date.\n", ""
                return 0, "usage\n", ""

            with (
                mock.patch.object(ra.binary_deps, "uncovered", return_value=[("strata-poly", "libcublas.so.13")]),
                mock.patch.object(ra.binary_deps, "macho_min_os", return_value=(16, 0)),
            ):
                res = ra.run_verify(
                    install_dir=root,
                    platform_name="darwin",
                    skip_codesign=True,
                    runner=ok_runner,
                    preflight_snapshot={"os": "darwin", "arch": "arm64", "total_ram_gib": 16.0, "free_ram_gib": 10.0, "gpus": None},
                )
            self.assertEqual(res["verdict"], "FAIL")
            dep_chk = res["checks"]["binary_deps"]
            self.assertFalse(dep_chk["ok"])
            self.assertEqual(dep_chk["uncovered"], [{"file": "strata-poly", "library": "libcublas.so.13"}])
            self.assertEqual(dep_chk["too_new_for_mac"][0]["min_os"], "16.0")
            self.assertTrue(any("libcublas.so.13" in e for e in res["errors"]))
            self.assertTrue(any("requires macOS 16.0 > 15.0" in e for e in res["errors"]))

    def test_verify_linux_allow_no_gpu_driver_loader_smoke_rc127(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bin").mkdir()
            (root / "engine").mkdir()
            (root / "bin" / "polystrata").write_text("#!/bin/sh\n", encoding="utf-8")
            (root / "engine" / "strata-poly").write_bytes(b"stub")
            (root / "engine" / "strata-vision").write_bytes(b"stub")

            snap = {"os": "linux", "arch": "x86_64", "total_ram_gib": 32.0, "free_ram_gib": 20.0, "gpus": None}
            ldd_only_libcuda = (
                "\tlibcublas.so.13 => /opt/engine/libcublas.so.13 (0x1)\n"
                "\tlibcuda.so.1 => not found\n"
                "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x2)\n"
            )
            ldd_missing_cublas = (
                "\tlibcublas.so.13 => not found\n"
                "\tlibcuda.so.1 => not found\n"
                "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x2)\n"
            )

            def make_runner(ldd_out: str, poly_err: str):
                def _runner(cmd, *, env=None, cwd=None, timeout=30.0):
                    c0 = cmd[0]
                    if c0 == "readelf":
                        return 0, " 0x1d (RUNPATH) Library runpath: [$ORIGIN]\n", ""
                    if c0 == "ldd":
                        return 0, ldd_out, ""
                    if "--version" in cmd and c0.endswith("polystrata"):
                        return 0, "PolyStrata 0.2.20\n", ""
                    if "doctor" in cmd:
                        return 0, "Summary: 5 ok, 0 warn, 0 fail, 0 info\n", ""
                    if "update" in cmd:
                        return 0, "PolyStrata 0.2.20 is already up to date.\n", ""
                    if c0.endswith("strata-poly"):
                        return 127, "", poly_err
                    if c0.endswith("strata-vision"):
                        return 127, "", (
                            "strata-vision: error while loading shared libraries: "
                            "libcuda.so.1: cannot open shared object file: No such file or directory\n"
                        )
                    return 0, "", ""
                return _runner

            libcuda_err = (
                "strata-poly: error while loading shared libraries: "
                "libcuda.so.1: cannot open shared object file: No such file or directory\n"
            )
            libcublas_err = (
                "strata-poly: error while loading shared libraries: "
                "libcublas.so.13: cannot open shared object file: No such file or directory\n"
            )

            # Case 1: allow_no_gpu_driver=True + rc=127 missing libcuda.so.1 + clean ldd -> PASS
            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_pass = ra.run_verify(
                    install_dir=root,
                    platform_name="linux",
                    allow_no_gpu_driver=True,
                    runner=make_runner(ldd_only_libcuda, libcuda_err),
                    preflight_snapshot=snap,
                )
            self.assertEqual(res_pass["verdict"], "PASS", res_pass)
            self.assertTrue(res_pass["checks"]["engine_strata_poly"]["ok"])
            self.assertTrue(res_pass["checks"]["engine_strata_poly"]["skipped_no_gpu_driver"])
            self.assertIn("libcuda.so.1", res_pass["checks"]["engine_strata_poly"]["note"])
            self.assertTrue(res_pass["checks"]["engine_strata_vision"]["skipped_no_gpu_driver"])

            # Case 2: allow_no_gpu_driver=True + rc=127 missing libcublas.so.13 -> FAIL (strictly fail-closed)
            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_cublas_fail = ra.run_verify(
                    install_dir=root,
                    platform_name="linux",
                    allow_no_gpu_driver=True,
                    runner=make_runner(ldd_only_libcuda, libcublas_err),
                    preflight_snapshot=snap,
                )
            self.assertEqual(res_cublas_fail["verdict"], "FAIL")
            self.assertFalse(res_cublas_fail["checks"]["engine_strata_poly"]["ok"])
            self.assertFalse(res_cublas_fail["checks"]["engine_strata_poly"].get("skipped_no_gpu_driver", False))

            # Case 3: allow_no_gpu_driver=True + rc=127 missing libcuda.so.1 BUT ldd failed -> FAIL
            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_ldd_fail = ra.run_verify(
                    install_dir=root,
                    platform_name="linux",
                    allow_no_gpu_driver=True,
                    runner=make_runner(ldd_missing_cublas, libcuda_err),
                    preflight_snapshot=snap,
                )
            self.assertEqual(res_ldd_fail["verdict"], "FAIL")
            self.assertFalse(res_ldd_fail["checks"]["linux_ldd"]["ok"])
            self.assertFalse(res_ldd_fail["checks"]["engine_strata_poly"]["ok"])
            self.assertFalse(res_ldd_fail["checks"]["engine_strata_poly"].get("skipped_no_gpu_driver", False))

            # Case 4: allow_no_gpu_driver=False + rc=127 missing libcuda.so.1 -> FAIL
            with mock.patch.object(ra.binary_deps, "uncovered", return_value=[]):
                res_no_flag = ra.run_verify(
                    install_dir=root,
                    platform_name="linux",
                    allow_no_gpu_driver=False,
                    runner=make_runner(ldd_only_libcuda, libcuda_err),
                    preflight_snapshot=snap,
                )
            self.assertEqual(res_no_flag["verdict"], "FAIL")
            self.assertFalse(res_no_flag["checks"]["engine_strata_poly"]["ok"])
            self.assertFalse(res_no_flag["checks"]["engine_strata_poly"].get("skipped_no_gpu_driver", False))

    def test_safe_run_uses_utf8_replace_and_decodes_timeout_bytes(self) -> None:
        fake_proc = subprocess.CompletedProcess(["echo"], 0, stdout="PolyStrata — ok\n", stderr="")
        with mock.patch.object(ra.subprocess, "run", return_value=fake_proc) as mock_run:
            rc, out, err = ra._safe_run(["echo"])
        self.assertEqual((rc, out, err), (0, "PolyStrata — ok\n", ""))
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["encoding"], "utf-8")
        self.assertEqual(kwargs["errors"], "replace")
        self.assertTrue(kwargs["text"])

        timeout_exc = subprocess.TimeoutExpired(
            cmd=["slow"],
            timeout=5.0,
            output=b"partial \xe2\x80\x94 \xff bytes",
        )
        with mock.patch.object(ra.subprocess, "run", side_effect=timeout_exc):
            rc_t, out_t, err_t = ra._safe_run(["slow"], timeout=5.0)
        self.assertEqual(rc_t, 124)
        self.assertIn("partial — \ufffd bytes", out_t)
        self.assertIn("timed out", err_t)


class RenderNotesTests(unittest.TestCase):
    def test_example_schema_cli(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = ra.main(["render-notes", "--example-schema"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertIn("highlights", parsed)
        self.assertIn("longitudinal", parsed)
        self.assertIn("competitors", parsed)

    def test_render_notes_full_layout_jargon_busy_desktop_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp1 = root / "mac.json"
            inp2 = root / "cuda.json"
            schema = ra.example_notes_schema()
            schema["competitors"].append({
                "scenario": "Multi-slot code review",
                "hardware": "RTX 4090 (24 GiB)",
                "model": "Qwen3.5-35B-A3B (Q4_K_M)",
                "workload": "S75 4-slot ov=False",
                "polystrata": "104.2 tok/s slot_sum, 32 ms itl95",
                "baselines": {"vLLM": "96.0 tok/s"},
                "wins": "Lower p95 latency under 0-env",
                "tradeoffs": "Slightly lower peak batch throughput at 16 slots",
                "spec_mode": "MTP-1 enabled",
                "desktop_state": "constrained",
                "free_ram_gib": 6.4,
            })
            inp1.write_text(json.dumps({
                "highlights": schema["highlights"],
                "longitudinal": {"apple_silicon": schema["longitudinal"]["apple_silicon"]},
                "competitors": [schema["competitors"][0]],
                "methodology_notes": schema["methodology_notes"],
            }), encoding="utf-8")
            inp2.write_text(json.dumps({
                "longitudinal": {
                    "nvidia_cuda": schema["longitudinal"]["nvidia_cuda"],
                    "multimodal": schema["longitudinal"]["multimodal"],
                },
                "competitors": [schema["competitors"][1]],
                "whats_new": schema["whats_new"],
                "verification_hosts": schema["verification_hosts"],
                "untested_limits": schema["untested_limits"],
                "credits": schema["credits"],
            }), encoding="utf-8")

            manifest = root / "polystrata-manifest.txt"
            manifest.write_text(
                f"macos-arm64 0.2.20 polystrata-macos-arm64.tar.gz {'a' * 64} 52428800\n"
                f"linux-x86_64 0.2.20 polystrata-linux-x86_64.tar.gz {'b' * 64} 104857600\n",
                encoding="utf-8",
            )
            out_md = root / "RELEASE_NOTES.md"
            rc = ra.main([
                "render-notes",
                "--tag", "v0.2.20-poly.20",
                "--commit", SAMPLE_COMMIT_40,
                "--prev-tag", "v0.2.20-poly.19",
                "--input", str(inp1),
                "--input", str(inp2),
                "--manifest", str(manifest),
                "--out", str(out_md),
                "--strict",
            ])
            self.assertEqual(rc, 0)
            md = out_md.read_text(encoding="utf-8")

            # Section order check (Two-Tier Pyramid + collapsible <details>)
            ordered_markers = [
                "## Highlights",
                "## Performance Summary",
                "### Apple Silicon (Metal)",
                "### NVIDIA CUDA",
                "### Multimodal (Vision & Omni)",
                "## Same-Machine Comparison",
                "<details>",
                "<summary>Methodology</summary>",
                "## What's New",
                "## Install & Upgrade",
                "## Verification Scope",
                "## Included Assets",
                "Manual download tip:",
                "## Credits",
            ]
            pos = -1
            for marker in ordered_markers:
                idx = md.find(marker)
                self.assertNotEqual(idx, -1, f"missing marker: {marker}")
                self.assertGreater(idx, pos, f"marker out of order: {marker}")
                pos = idx

            # Jargon translated cleanly
            for raw_jargon in ("0-env", "S75", "slot_med", "slot_sum", "itl95", "ov=False", "ov=True"):
                self.assertNotIn(raw_jargon, md)
            self.assertIn("default settings", md)
            self.assertIn("75% shared prefix", md)
            self.assertIn("per-user med", md)
            self.assertIn("total concurrent", md)
            self.assertIn("p95 latency", md)
            self.assertIn("serialized", md)
            self.assertIn("overlapped", md)

            # Busy-desktop auto-annotation
            self.assertIn("*(busy desktop, 6.4 GiB free RAM)*", md)

            # Manifest exact byte sizes populated & manual download tip clarifies standalone vs engine-only
            self.assertIn("52,428,800 B", md)
            self.assertIn("104,857,600 B", md)
            tip_idx = md.index("Manual download tip:")
            tip_block = md[tip_idx:md.index("## Credits")]
            self.assertIn("polystrata-*", tip_block)
            self.assertIn("strata-poly-*", tip_block)

    def test_render_notes_strict_rejects_tbd_bad_commit_vague_highlight_and_missing_fields(self) -> None:
        base = ra.example_notes_schema()

        # 1. Bad commit (not 40-hex)
        _, errs = ra.render_release_notes([base], tag="v0.2.20", commit="abc1234", strict=True)
        self.assertTrue(any("40-character hex" in e for e in errs), errs)

        # 2. Remaining TBD placeholder
        with_tbd = json.loads(json.dumps(base))
        with_tbd["whats_new"].append("TBD: finish changelog")
        _, errs_tbd = ra.render_release_notes([with_tbd], tag="v0.2.20", commit=SAMPLE_COMMIT_40, strict=True)
        self.assertTrue(any("TBD" in e for e in errs_tbd), errs_tbd)

        # 3. Performance highlight missing concrete hardware/model
        vague_hl = json.loads(json.dumps(base))
        vague_hl["highlights"].append("Decode is now 25% faster across workloads.")
        _, errs_hl = ra.render_release_notes([vague_hl], tag="v0.2.20", commit=SAMPLE_COMMIT_40, strict=True)
        self.assertTrue(any("hardware/model" in e for e in errs_hl), errs_hl)

        # 4. Competitor row missing tradeoffs and spec_mode
        bad_comp = json.loads(json.dumps(base))
        bad_comp["competitors"][0]["tradeoffs"] = ""
        bad_comp["competitors"][0].pop("spec_mode", None)
        _, errs_comp = ra.render_release_notes([bad_comp], tag="v0.2.20", commit=SAMPLE_COMMIT_40, strict=True)
        self.assertTrue(any("tradeoffs" in e for e in errs_comp), errs_comp)
        self.assertTrue(any("spec_mode" in e for e in errs_comp), errs_comp)

        # CLI returns non-zero on --strict violation
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "bad.json"
            inp.write_text(json.dumps(bad_comp), encoding="utf-8")
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = ra.main([
                    "render-notes",
                    "--tag", "v0.2.20",
                    "--commit", SAMPLE_COMMIT_40,
                    "--input", str(inp),
                    "--strict",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("tradeoffs", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
