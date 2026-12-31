"""Unit and end-to-end tests for Linux/Windows PolyStrata bundles and unified manifest generation."""
from __future__ import annotations

import functools
import gzip
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import socketserver
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import unittest
from unittest import mock
import warnings
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGING_DIR = REPO_ROOT / "tools" / "packaging"
MAC_DIR = PACKAGING_DIR / "mac"
INSTALL_SH = PACKAGING_DIR / "polystrata-install.sh"
INSTALL_PS1 = PACKAGING_DIR / "polystrata-install.ps1"
SIGN_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "sign-macos-polystrata.yml"

for _p in (str(PACKAGING_DIR), str(MAC_DIR), str(REPO_ROOT / "terminal")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import generate_polystrata_manifest as gen_manifest  # noqa: E402
import package_polystrata_bundle as pb  # noqa: E402
from polystrata_cli import updater as cli_updater  # noqa: E402


def _make_elf64(e_machine: int) -> bytes:
    """Build a minimal 64-bit little-endian ELF header for unit tests."""
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8
    header_rest = struct.pack("<HHIQQQIHHHHHH", 2, e_machine, 1, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0)
    return e_ident + header_rest


def _make_pe64(machine: int = 0x8664) -> bytes:
    """Build a minimal Windows PE header with DOS stub (`MZ`) and `PE\\0\\0` + Machine."""
    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    pe = b"PE\x00\x00" + struct.pack("<H", machine) + b"\x00" * 18
    return bytes(dos) + pe


def _make_elf64_with_needed(e_machine: int, needed: list[str]) -> bytes:
    """Build a valid minimal 64-bit little-endian ELF with `.dynstr` and `.dynamic` DT_NEEDED entries."""
    dynstr = bytearray(b"\x00")
    offsets: list[int] = []
    for name in needed:
        offsets.append(len(dynstr))
        dynstr.extend(name.encode("ascii") + b"\x00")
    dynstr_off = 64
    dyn_off = (dynstr_off + len(dynstr) + 7) & ~7
    dyn = bytearray()
    for off in offsets:
        dyn.extend(struct.pack("<qQ", 1, off))  # DT_NEEDED
    dyn.extend(struct.pack("<qQ", 0, 0))  # DT_NULL
    shoff = (dyn_off + len(dyn) + 7) & ~7

    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        2,          # ET_EXEC
        e_machine,  # EM_X86_64 / EM_AARCH64
        1,          # EV_CURRENT
        0, 0,       # e_entry, e_phoff
        shoff,      # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        0, 0,       # e_phentsize, e_phnum
        64,         # e_shentsize
        3,          # e_shnum (NULL, .dynstr, .dynamic)
        0,          # e_shstrndx
    )
    sh_null = b"\x00" * 64
    sh_dynstr = struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, dynstr_off, len(dynstr), 0, 0, 1, 0)
    sh_dynamic = struct.pack("<IIQQQQIIQQ", 0, 6, 0, 0, dyn_off, len(dyn), 1, 0, 8, 16)

    buf = bytearray(ehdr)
    buf.extend(dynstr)
    buf.extend(b"\x00" * (dyn_off - len(buf)))
    buf.extend(dyn)
    buf.extend(b"\x00" * (shoff - len(buf)))
    buf.extend(sh_null)
    buf.extend(sh_dynstr)
    buf.extend(sh_dynamic)
    return bytes(buf)


def _make_pe64_with_imports(imports: list[str], machine: int = 0x8664) -> bytes:
    """Build a valid minimal Windows PE64 binary with an Import Directory Table listing `imports`."""
    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)

    opt_size = 0xF0  # standard PE32+ optional header with 16 data directories
    coff = b"PE\x00\x00" + struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, opt_size, 0x0022)

    va = 0x1000
    raw_off = 0x200
    desc_bytes = (len(imports) + 1) * 20
    str_blob = bytearray()
    name_rvas: list[int] = []
    for dll in imports:
        name_rvas.append(va + desc_bytes + len(str_blob))
        str_blob.extend(dll.encode("ascii") + b"\x00")
    section_data = bytearray()
    for rva in name_rvas:
        section_data.extend(struct.pack("<IIIII", 0, 0, 0, rva, 0))
    section_data.extend(b"\x00" * 20)
    section_data.extend(str_blob)
    raw_size = ((len(section_data) + 0x1FF) // 0x200) * 0x200 or 0x200
    section_padded = bytes(section_data) + b"\x00" * (raw_size - len(section_data))

    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x20B)  # PE32+
    struct.pack_into("<I", opt, 108, 16)   # NumberOfRvaAndSizes
    struct.pack_into("<II", opt, 112 + 8, va, desc_bytes)  # Import Table RVA & size

    sec_hdr = bytearray(40)
    sec_hdr[0:6] = b".idata"
    struct.pack_into("<IIII", sec_hdr, 8, len(section_data), va, raw_size, raw_off)

    header = bytes(dos) + coff + bytes(opt) + bytes(sec_hdr)
    return header + b"\x00" * (raw_off - len(header)) + section_padded


def _make_thin_macho() -> bytes:
    return b"\xcf\xfa\xed\xfe" + struct.pack("<IIIIIII", 0x0100000C, 0, 2, 0, 0, 0, 0)


def _rewrite_tar_gz(src: Path, dst: Path, mutate) -> None:
    with tarfile.open(src, "r:gz") as tf_in, \
            dst.open("wb") as raw_out, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out, \
            tarfile.open(fileobj=gz_out, mode="w", format=tarfile.PAX_FORMAT) as tf_out:
        mutate(tf_in, tf_out)


def _rewrite_zip(src: Path, dst: Path, mutate) -> None:
    with zipfile.ZipFile(src, "r") as zf_in, zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf_out:
        mutate(zf_in, zf_out)


def _make_fake_repo_with_dev_artifacts(base: Path) -> Path:
    fake_repo = base / "repo"
    fake_repo.mkdir()
    for rel in ("engine", "tools", "LICENSE", "AGENTS.md"):
        os.symlink(REPO_ROOT / rel, fake_repo / rel)
    fake_term = fake_repo / "terminal"
    fake_term.mkdir()
    for name in ("polystrata.py", "setup.py", "ref", "requirements.txt", "tools", "data", "strata_cli"):
        src = REPO_ROOT / "terminal" / name
        if src.exists():
            os.symlink(src, fake_term / name)
    for name in ("serve", "polystrata_cli", "strata_control"):
        shutil.copytree(REPO_ROOT / "terminal" / name, fake_term / name)

    # Plant dev leftovers under terminal/ that MUST be stripped.
    (fake_term / "serve" / "_fast_stream.cpython-311-darwin.so").write_bytes(_make_elf64(62))
    (fake_term / "serve" / "foo.pyd").write_bytes(_make_pe64())
    (fake_term / "serve" / "bar.dylib").write_bytes(_make_thin_macho())
    (fake_term / "serve" / "baz.dll").write_bytes(_make_pe64())
    (fake_term / "serve" / "libstale.so.1.2").write_bytes(_make_elf64(62))
    (fake_term / "serve" / "tmp.o").write_bytes(b"obj")
    (fake_term / "serve" / "libtmp.a").write_bytes(b"!<arch>\n")
    (fake_term / "serve" / ".pytest_cache").mkdir()
    (fake_term / "serve" / ".pytest_cache" / "CACHEDIR.TAG").write_text("tag\n", encoding="utf-8")
    (fake_term / "polystrata_cli" / "demo.egg-info").mkdir()
    (fake_term / "polystrata_cli" / "demo.egg-info" / "PKG-INFO").write_text("Name: demo\n", encoding="utf-8")
    (fake_term / "strata_control" / "__pycache__").mkdir(exist_ok=True)
    (fake_term / "strata_control" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"pyc")
    return fake_repo


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class LinuxAndWindowsBundleTests(unittest.TestCase):
    def _mock_linux_inputs(self, base: Path, *, machine: int = 62, tag: str = "x86_64") -> tuple[Path, Path]:
        eng = base / f"linux-engine-{tag}"
        eng.mkdir()
        (eng / "strata-poly").write_bytes(_make_elf64(machine))
        (eng / "strata-poly").chmod(0o755)
        (eng / "strata-vision").write_bytes(_make_elf64(machine))
        (eng / "strata-vision").chmod(0o755)
        (eng / "libcudart.so.13").write_bytes(_make_elf64(machine))
        (eng / "libcudart.so.13").chmod(0o755)
        os.symlink("libcudart.so.13", eng / "libcudart.so")
        (eng / "tuning").mkdir()
        (eng / "tuning" / "gfx1201.txt").write_text("tuning-data\n", encoding="utf-8")
        (eng / "BUILD.json").write_text('{"backend": "cuda"}\n', encoding="utf-8")

        py_dir = base / f"linux-python-{tag}"
        (py_dir / "bin").mkdir(parents=True)
        (py_dir / "bin" / "python3.12").write_bytes(_make_elf64(machine))
        (py_dir / "bin" / "python3.12").chmod(0o755)
        os.symlink("python3.12", py_dir / "bin" / "python3")
        (py_dir / "lib" / "python3.12" / "lib-dynload").mkdir(parents=True)
        (py_dir / "lib" / "libpython3.12.so.1.0").write_bytes(_make_elf64(machine))
        (py_dir / "lib" / "python3.12" / "lib-dynload" / "_ssl.cpython-312-x86_64-linux-gnu.so").write_bytes(
            _make_elf64(machine)
        )
        return eng, py_dir

    def _mock_windows_inputs(self, base: Path) -> tuple[Path, Path]:
        eng = base / "win-engine"
        eng.mkdir()
        (eng / "strata-poly.exe").write_bytes(_make_pe64())
        (eng / "strata-vision.exe").write_bytes(_make_pe64())
        (eng / "cudart64_13.dll").write_bytes(_make_pe64())
        (eng / "BUILD.json").write_text('{"backend": "cuda"}\n', encoding="utf-8")

        py_dir = base / "win-python"
        (py_dir / "DLLs").mkdir(parents=True)
        (py_dir / "python.exe").write_bytes(_make_pe64())
        (py_dir / "python312.dll").write_bytes(_make_pe64())
        (py_dir / "DLLs" / "_ssl.pyd").write_bytes(_make_pe64())
        return eng, py_dir

    def test_linux_x86_64_and_aarch64_bundles_determinism_dev_filter_and_spaced_execution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-linux-bundles-") as td:
            base = Path(td)
            fake_repo = _make_fake_repo_with_dev_artifacts(base)

            for plat, machine in (("linux-x86_64", 62), ("linux-aarch64", 183)):
                eng, py_dir = self._mock_linux_inputs(base, machine=machine, tag=plat)
                out1 = base / f"out1-{plat}"
                out2 = base / f"out2-{plat}"

                r1 = pb.build_polystrata_bundle(
                    plat, eng, out1, fake_repo, version="0.2.20", python_dir=py_dir, skip_deps=True, commit="abc1234",
                )
                r2 = pb.build_polystrata_bundle(
                    plat, eng, out2, fake_repo, version="0.2.20", python_dir=py_dir, skip_deps=True, commit="abc1234",
                )
                arc1, arc2 = Path(r1["archive"]), Path(r2["archive"])
                self.assertEqual(arc1.name, f"polystrata-{plat}.tar.gz")
                self.assertEqual(arc1.read_bytes(), arc2.read_bytes(), f"{plat} tarball is not deterministic")
                self.assertEqual(r1["sha256"], r2["sha256"])

                sha_text = Path(r1["sha256_file"]).read_text(encoding="utf-8").strip()
                self.assertEqual(sha_text, f"{r1['sha256']}  {arc1.name}")
                manifest_text = Path(r1["manifest_file"]).read_text(encoding="utf-8").strip()
                self.assertEqual(manifest_text, f"{plat} 0.2.20 {arc1.name} {r1['sha256']} {r1['bytes']}")

                ok, errs, info = pb.verify_polystrata_bundle(arc1, REPO_ROOT, require_python=True)
                self.assertTrue(ok, errs)
                self.assertEqual(info["platform"], plat)
                self.assertIn("engine/strata-poly", info["build_json"]["engine_files"])
                self.assertIn("engine/libcudart.so.13", info["build_json"]["engine_files"])
                self.assertIn("engine/libcudart.so", info["build_json"]["engine_files"])
                self.assertIn("engine/tuning/gfx1201.txt", info["build_json"]["engine_files"])

                with tarfile.open(arc1, "r:gz") as tf:
                    names = [m.name for m in tf.getmembers()]
                self.assertTrue(any(n.endswith("/terminal/setup.py") for n in names))
                # Runtime .so libs in python/ and engine/ MUST remain intact.
                self.assertTrue(any(n.endswith("/python/lib/libpython3.12.so.1.0") for n in names))
                self.assertTrue(any(n.endswith("/python/lib/python3.12/lib-dynload/_ssl.cpython-312-x86_64-linux-gnu.so") for n in names))
                self.assertTrue(any(n.endswith("/engine/libcudart.so.13") for n in names))
                # Repo dev artifacts under terminal/ MUST be stripped.
                for bad in ("_fast_stream.cpython-311-darwin.so", "foo.pyd", "bar.dylib", "baz.dll", "libstale.so.1.2", ".pytest_cache", "demo.egg-info"):
                    self.assertFalse(any(bad in n for n in names), f"{plat}: leaked {bad}")

                # Unpack into a directory with SPACES and execute the POSIX launcher directly.
                spaced_root = base / f"my spaced dir {plat}"
                spaced_root.mkdir()
                with tarfile.open(arc1, "r:gz") as tf:
                    tf.extractall(spaced_root, **({"filter": "data"} if pb._TAR_HAS_FILTER else {}))
                bundle_dir = spaced_root / f"polystrata-0.2.20-{plat}"
                launcher = bundle_dir / "bin" / "polystrata"

                for shell_name in ("sh", "dash", "bash"):
                    shell_bin = shutil.which(shell_name)
                    if shell_bin is None:
                        continue
                    syn = subprocess.run([shell_bin, "-n", str(launcher)], capture_output=True, text=True)
                    self.assertEqual(syn.returncode, 0, f"{shell_name} -n failed: {syn.stderr}")

                ver_res = subprocess.run([str(launcher), "--version"], capture_output=True, text=True, check=True)
                self.assertEqual(ver_res.stdout.strip(), "PolyStrata 0.2.20")

                env = {**os.environ, "POLYSTRATA_PYTHON": sys.executable}
                env.pop("PYTHONPATH", None)
                help_res = subprocess.run([str(launcher), "--help"], cwd=str(spaced_root), capture_output=True, text=True, env=env)
                self.assertEqual(help_res.returncode, 0, help_res.stdout + help_res.stderr)
                self.assertNotIn("ModuleNotFoundError", help_res.stderr)
                self.assertIn("--list-models", help_res.stdout)

    def test_linux_skip_python_and_python_runtime_tar_archive(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-linux-pyarc-") as td:
            base = Path(td)
            eng, py_dir = self._mock_linux_inputs(base, machine=62, tag="pyarc")

            # 1. --skip-python falls back to system Python 3.10+ on PATH when executed.
            out_skip = base / "out-skip"
            res_skip = pb.build_polystrata_bundle(
                "linux-x86_64", eng, out_skip, REPO_ROOT, version="0.2.20", skip_python=True, flat=True,
            )
            arc_skip = Path(res_skip["archive"])
            ok_no_py, errs_no_py, _ = pb.verify_polystrata_bundle(arc_skip, REPO_ROOT, require_python=False)
            self.assertTrue(ok_no_py, errs_no_py)
            ok_req_py, errs_req_py, _ = pb.verify_polystrata_bundle(arc_skip, REPO_ROOT, require_python=True)
            self.assertFalse(ok_req_py)
            self.assertTrue(any("python/bin/python3" in e for e in errs_req_py), errs_req_py)

            unpack_skip = base / "dir with spaces fallback"
            unpack_skip.mkdir()
            with tarfile.open(arc_skip, "r:gz") as tf:
                tf.extractall(unpack_skip, **({"filter": "data"} if pb._TAR_HAS_FILTER else {}))
            env_fallback = {"PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin")}
            help_fallback = subprocess.run(
                [str(unpack_skip / "bin" / "polystrata"), "--help"],
                capture_output=True, text=True, env=env_fallback,
            )
            self.assertEqual(help_fallback.returncode, 0, help_fallback.stdout + help_fallback.stderr)
            self.assertIn("--list-models", help_fallback.stdout)

            # 2. --python-runtime passed as a .tar.gz archive works cleanly.
            py_tar = base / "python-runtime.tar.gz"
            pb.write_deterministic_tar_gz(py_dir, py_tar, "python")
            out_arc = base / "out-arc"
            res_arc = pb.build_polystrata_bundle(
                "linux-x86_64", eng, out_arc, REPO_ROOT, version="0.2.20", python_dir=py_tar, skip_deps=True,
            )
            ok_arc, errs_arc, _ = pb.verify_polystrata_bundle(Path(res_arc["archive"]), REPO_ROOT, require_python=True)
            self.assertTrue(ok_arc, errs_arc)

    def test_windows_x86_64_bundle_determinism_cmd_contracts_dev_filter_and_zip_python(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-win-bundle-") as td:
            base = Path(td)
            fake_repo = _make_fake_repo_with_dev_artifacts(base)
            eng, py_dir = self._mock_windows_inputs(base)

            # Also pack py_dir into a flat embeddable-style .zip to test --python-runtime <zip>.
            py_zip = base / "python-3.12-embed-amd64.zip"
            pb.write_deterministic_zip(py_dir, py_zip, "")

            out1 = base / "out1"
            out2 = base / "out2"
            r1 = pb.build_polystrata_bundle(
                "windows-x86_64", eng, out1, fake_repo, version="0.2.20", python_dir=py_dir, skip_deps=True, commit="feedface",
            )
            r2 = pb.build_polystrata_bundle(
                "windows-x86_64", eng, out2, fake_repo, version="0.2.20", python_dir=py_zip, skip_deps=True, commit="feedface",
            )
            arc1, arc2 = Path(r1["archive"]), Path(r2["archive"])
            self.assertEqual(arc1.name, "polystrata-windows-x86_64.zip")
            self.assertEqual(arc1.read_bytes(), arc2.read_bytes(), "Windows zip is not deterministic across dir vs zip python")

            ok, errs, info = pb.verify_polystrata_bundle(arc1, REPO_ROOT, require_python=True)
            self.assertTrue(ok, errs)
            self.assertEqual(info["platform"], "windows-x86_64")

            with zipfile.ZipFile(arc1, "r") as zf:
                names = zf.namelist()
                self.assertTrue(all("\\" not in n for n in names), "zip must use POSIX / separators only")
                self.assertFalse(any(n.endswith("/bin/polystrata.ps1") or n == "bin/polystrata.ps1" for n in names))
                self.assertTrue(any(n.endswith("/bin/polystrata.cmd") for n in names))
                self.assertTrue(any(n.endswith("/bin/polystrata-direct.ps1") for n in names))
                self.assertTrue(any(n.endswith("/engine/strata-poly.exe") for n in names))
                self.assertTrue(any(n.endswith("/engine/cudart64_13.dll") for n in names))
                self.assertTrue(any(n.endswith("/python/python.exe") for n in names))
                self.assertTrue(any(n.endswith("/python/python312.dll") for n in names))
                self.assertTrue(any(n.endswith("/python/DLLs/_ssl.pyd") for n in names))
                self.assertTrue(any(n.endswith("/share/completions/polystrata.ps1") for n in names))
                self.assertTrue(any(n.endswith("/terminal/setup.py") for n in names))

                for bad in ("_fast_stream.cpython-311-darwin.so", "foo.pyd", "bar.dylib", "baz.dll", ".pytest_cache", "demo.egg-info"):
                    self.assertFalse(any(bad in n for n in names), f"windows zip leaked repo dev artifact {bad}")

                cmd_bytes = zf.read("polystrata-0.2.20-windows-x86_64/bin/polystrata.cmd")
                self.assertFalse(cmd_bytes.startswith(b"\xef\xbb\xbf"), "polystrata.cmd must not have UTF-8 BOM")
                self.assertIn(b"\r\n", cmd_bytes, "polystrata.cmd must use CRLF line endings")
                cmd_text = cmd_bytes.decode("utf-8")
                self.assertIn("chcp 65001 >nul 2>nul", cmd_text)
                self.assertIn('set "HERE=%~dp0"', cmd_text)
                self.assertIn('"%ROOT%\\python\\python.exe" "%ROOT%\\terminal\\polystrata.py" %*', cmd_text)
                self.assertIn('py -3 "%ROOT%\\terminal\\polystrata.py" %*', cmd_text)
                self.assertIn('python "%ROOT%\\terminal\\polystrata.py" %*', cmd_text)
                self.assertIn("exit /b %ERRORLEVEL%", cmd_text)
                self.assertIsNone(re.search(r"if\s+[^\n]*\([^)]*%(?:ERRORLEVEL|PS_VER)%", cmd_text, re.IGNORECASE))

                ps_comp = zf.read("polystrata-0.2.20-windows-x86_64/share/completions/polystrata.ps1").decode("utf-8")
                self.assertIn("Register-ArgumentCompleter", ps_comp)
                for cmd in ("chat", "benchmark", "claude", "codex", "opencode", "doctor", "update"):
                    self.assertIn(cmd, ps_comp)

    def test_binary_magic_validation_and_skip_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-magic-") as td:
            base = Path(td)

            # 1. Missing required engine binary fails fast.
            empty_eng = base / "empty-eng"
            empty_eng.mkdir()
            with self.assertRaises(FileNotFoundError):
                pb.build_polystrata_bundle("linux-x86_64", empty_eng, base / "o1", REPO_ROOT, skip_python=True)
            with self.assertRaises(FileNotFoundError):
                pb.build_polystrata_bundle("windows-x86_64", empty_eng, base / "o2", REPO_ROOT, skip_python=True)

            # 2. Wrong binary formats fail fast.
            pe_in_linux = base / "pe-in-linux"
            pe_in_linux.mkdir()
            (pe_in_linux / "strata-poly").write_bytes(_make_pe64())
            with self.assertRaises(ValueError) as ctx:
                pb.build_polystrata_bundle("linux-x86_64", pe_in_linux, base / "o3", REPO_ROOT, skip_python=True)
            self.assertIn("PE/MZ", str(ctx.exception))

            x86_in_arm = base / "x86-in-arm"
            x86_in_arm.mkdir()
            (x86_in_arm / "strata-poly").write_bytes(_make_elf64(62))
            with self.assertRaises(ValueError) as ctx2:
                pb.build_polystrata_bundle("linux-aarch64", x86_in_arm, base / "o4", REPO_ROOT, skip_python=True)
            self.assertIn("aarch64", str(ctx2.exception))

            elf_in_win = base / "elf-in-win"
            elf_in_win.mkdir()
            (elf_in_win / "strata-poly.exe").write_bytes(_make_elf64(62))
            with self.assertRaises(ValueError) as ctx3:
                pb.build_polystrata_bundle("windows-x86_64", elf_in_win, base / "o5", REPO_ROOT, skip_python=True)
            self.assertIn("Linux ELF", str(ctx3.exception))

            x86_32_pe = base / "x86-32-pe"
            x86_32_pe.mkdir()
            (x86_32_pe / "strata-poly.exe").write_bytes(_make_pe64(machine=0x014C))
            with self.assertRaises(ValueError) as ctx4:
                pb.build_polystrata_bundle("windows-x86_64", x86_32_pe, base / "o6", REPO_ROOT, skip_python=True)
            self.assertIn("AMD64", str(ctx4.exception))

            # 3. Synthetic stub allowed when check_binary_format=False (--skip-binary-check).
            stub_eng = base / "stub-eng"
            stub_eng.mkdir()
            (stub_eng / "strata-poly").write_bytes(b"#!/bin/sh\necho stub\n")
            (stub_eng / "strata-poly").chmod(0o755)
            res = pb.build_polystrata_bundle(
                "linux-x86_64", stub_eng, base / "o7", REPO_ROOT, skip_python=True, check_binary_format=False,
            )
            self.assertTrue(Path(res["archive"]).is_file())

    def test_verifiers_catch_tampered_linux_and_windows_archives(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-tamper-") as td:
            base = Path(td)
            eng_l, py_l = self._mock_linux_inputs(base, machine=62, tag="tamp")
            lin = pb.build_polystrata_bundle(
                "linux-x86_64", eng_l, base / "out-l", REPO_ROOT, version="0.2.20", python_dir=py_l, skip_deps=True,
            )
            lin_arc = Path(lin["archive"])

            # Linux tampering: escaping symlink + leaked terminal/*.so
            bad_lin = base / "bad-linux.tar.gz"
            def _mut_lin(tf_in, tf_out):
                for m in tf_in.getmembers():
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
                sl = tarfile.TarInfo(name="polystrata-0.2.20-linux-x86_64/bin/badlink")
                sl.type = tarfile.SYMTYPE
                sl.linkname = "../engine/strata-poly"
                tf_out.addfile(sl)
                leak = tarfile.TarInfo(name="polystrata-0.2.20-linux-x86_64/terminal/serve/_fast_stream.cpython-312-x86_64-linux-gnu.so")
                payload = _make_elf64(62)
                leak.size = len(payload)
                tf_out.addfile(leak, io.BytesIO(payload))
            _rewrite_tar_gz(lin_arc, bad_lin, _mut_lin)
            ok_l, errs_l, _ = pb.verify_polystrata_bundle(bad_lin, REPO_ROOT, platform="linux-x86_64", require_python=True)
            self.assertFalse(ok_l)
            self.assertTrue(any("symlink" in e for e in errs_l), errs_l)
            self.assertTrue(any("compiled/dev artifacts under terminal/" in e for e in errs_l), errs_l)

            # Windows tampering: forbidden bin/polystrata.ps1 + leaked terminal/serve/foo.pyd + traversal + backslash
            eng_w, py_w = self._mock_windows_inputs(base)
            win = pb.build_polystrata_bundle(
                "windows-x86_64", eng_w, base / "out-w", REPO_ROOT, version="0.2.20", python_dir=py_w, skip_deps=True,
            )
            win_arc = Path(win["archive"])
            bad_win = base / "bad-win.zip"
            def _mut_win(zf_in, zf_out):
                for zi in zf_in.infolist():
                    zf_out.writestr(zi, zf_in.read(zi))
                zf_out.writestr("polystrata-0.2.20-windows-x86_64/bin/polystrata.ps1", "Write-Host bad\n")
                zf_out.writestr("polystrata-0.2.20-windows-x86_64/terminal/serve/foo.pyd", _make_pe64())
                zf_out.writestr("polystrata-0.2.20-windows-x86_64/engine\\bad.dll", _make_pe64())
                zf_out.writestr("../escape.txt", "evil")
            _rewrite_zip(win_arc, bad_win, _mut_win)
            ok_w, errs_w, _ = pb.verify_polystrata_bundle(bad_win, REPO_ROOT, platform="windows-x86_64", require_python=True)
            self.assertFalse(ok_w)
            self.assertTrue(any("bin/polystrata.ps1" in e for e in errs_w), errs_w)
            self.assertTrue(any("compiled/dev artifacts under terminal/" in e for e in errs_w), errs_w)
            self.assertTrue(any("non-POSIX backslash" in e for e in errs_w), errs_w)
            self.assertTrue(any("path traversal" in e for e in errs_w), errs_w)

    def test_bundle_and_manifest_cli_json_entrypoints(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-cli-json-") as td:
            base = Path(td)
            eng_l, _ = self._mock_linux_inputs(base, machine=62, tag="cli")
            dist = base / "dist"

            cp_build = subprocess.run(
                [
                    sys.executable, str(PACKAGING_DIR / "package_polystrata_bundle.py"),
                    "--platform", "linux-x86_64",
                    "--engine-dir", str(eng_l),
                    "--out", str(dist),
                    "--version", "0.2.20",
                    "--skip-python",
                    "--no-manifest",
                    "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            build_json = json.loads(cp_build.stdout)
            self.assertEqual(build_json["platform"], "linux-x86_64")
            self.assertIsNone(build_json["manifest_file"])
            self.assertFalse((dist / "polystrata-manifest.txt").exists())

            cp_verify = subprocess.run(
                [
                    sys.executable, str(PACKAGING_DIR / "package_polystrata_bundle.py"),
                    "--verify", build_json["archive"],
                    "--no-require-python",
                    "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            verify_json = json.loads(cp_verify.stdout)
            self.assertTrue(verify_json["ok"], verify_json["errors"])

            cp_man = subprocess.run(
                [
                    sys.executable, str(PACKAGING_DIR / "generate_polystrata_manifest.py"),
                    "--dir", str(dist),
                    "--base-url", "https://example.com/releases/v0.2.20/",
                    "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            man_json = json.loads(cp_man.stdout)
            self.assertEqual(man_json["version"], "0.2.20")
            self.assertEqual(man_json["platforms"], ["linux-x86_64"])
            self.assertEqual(man_json["assets"][0]["url"], "https://example.com/releases/v0.2.20/polystrata-linux-x86_64.tar.gz")
            # polystrata-manifest.txt column 3 MUST still be bare filename (never full URL).
            m_line = (dist / "polystrata-manifest.txt").read_text(encoding="utf-8").strip()
            self.assertEqual(m_line.split()[2], "polystrata-linux-x86_64.tar.gz")


class UnifiedManifestAndInstallerRoundTripTests(unittest.TestCase):
    def _build_all_four_bundles(self, base: Path, dist_dir: Path, version: str = "0.2.20") -> dict[str, dict]:
        results: dict[str, dict] = {}
        # macOS arm64 via package_polystrata_bundle delegation
        mac_eng = base / "mac-eng"
        mac_eng.mkdir()
        for name in ("strata-poly", "strata-vision"):
            (mac_eng / name).write_bytes(_make_thin_macho())
            (mac_eng / name).chmod(0o755)
        results["macos-arm64"] = pb.build_polystrata_bundle(
            "macos-arm64", mac_eng, dist_dir, REPO_ROOT, version=version, skip_python=True, write_manifest=False,
        )

        # Linux x86_64 & aarch64
        for plat, machine in (("linux-x86_64", 62), ("linux-aarch64", 183)):
            eng = base / f"eng-{plat}"
            eng.mkdir()
            (eng / "strata-poly").write_bytes(_make_elf64(machine))
            (eng / "strata-poly").chmod(0o755)
            results[plat] = pb.build_polystrata_bundle(
                plat, eng, dist_dir, REPO_ROOT, version=version, skip_python=True, write_manifest=False,
            )

        # Windows x86_64
        win_eng = base / "win-eng"
        win_eng.mkdir()
        (win_eng / "strata-poly.exe").write_bytes(_make_pe64())
        results["windows-x86_64"] = pb.build_polystrata_bundle(
            "windows-x86_64", win_eng, dist_dir, REPO_ROOT, version=version, skip_python=True, write_manifest=False,
        )
        return results

    def test_manifest_generation_idempotency_partial_and_error_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-manifest-") as td:
            base = Path(td)
            dist = base / "dist"
            built = self._build_all_four_bundles(base, dist, version="0.2.20")

            # Copy installer scripts into dist to verify they are cleanly ignored.
            shutil.copy2(INSTALL_SH, dist / "polystrata-install.sh")
            shutil.copy2(PACKAGING_DIR / "polystrata-install.ps1", dist / "polystrata-install.ps1")

            # Run 1 (auto-detects version 0.2.20 from archive VERSION files!)
            res1 = gen_manifest.generate_manifests(
                dist,
                base_url="https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20",
                require_all=True,
            )
            self.assertEqual(res1["version"], "0.2.20")
            self.assertEqual(res1["platforms"], list(gen_manifest.PLATFORM_ORDER))

            manifest_path = dist / "polystrata-manifest.txt"
            sums_path = dist / "SHA256SUMS.txt"
            m1 = manifest_path.read_bytes()
            s1 = sums_path.read_bytes()

            # Run 2 over the SAME dir (now containing polystrata-manifest.txt, SHA256SUMS.txt, *.sha256):
            # MUST be 100% byte-identical and never include checksum/manifest files in SHA256SUMS.txt!
            res2 = gen_manifest.generate_manifests(dist, require_all=True)
            self.assertEqual(manifest_path.read_bytes(), m1)
            self.assertEqual(sums_path.read_bytes(), s1)
            self.assertEqual(res2["platforms"], list(gen_manifest.PLATFORM_ORDER))

            sums_lines = s1.decode("utf-8").splitlines()
            self.assertEqual(len(sums_lines), 4)
            for ln in sums_lines:
                self.assertNotIn(".sha256", ln)
                self.assertNotIn("polystrata-manifest.txt", ln)
                self.assertNotIn("SHA256SUMS.txt", ln)
                self.assertNotIn("polystrata-install.", ln)

            # Verify exact 5-column manifest lines and 2-column SHA256SUMS lines.
            m_lines = m1.decode("utf-8").splitlines()
            self.assertEqual(len(m_lines), 4)
            for idx, plat in enumerate(gen_manifest.PLATFORM_ORDER):
                parts = m_lines[idx].split()
                self.assertEqual(len(parts), 5)
                self.assertEqual(parts[0], plat)
                self.assertEqual(parts[1], "0.2.20")
                self.assertEqual(parts[2], gen_manifest.CANONICAL_ARCHIVE_NAME[plat])
                self.assertEqual(parts[3], built[plat]["sha256"])
                self.assertEqual(int(parts[4]), built[plat]["bytes"])

            # Verify partial platform set works by default, fails with --require-all.
            partial = base / "partial"
            partial.mkdir()
            shutil.copy2(dist / "polystrata-linux-x86_64.tar.gz", partial / "polystrata-linux-x86_64.tar.gz")
            shutil.copy2(dist / "polystrata-windows-x86_64.zip", partial / "polystrata-windows-x86_64.zip")
            res_p = gen_manifest.generate_manifests(partial)
            self.assertEqual(res_p["platforms"], ["linux-x86_64", "windows-x86_64"])
            with self.assertRaises(ValueError) as ctx_req:
                gen_manifest.generate_manifests(partial, require_all=True)
            self.assertIn("missing required platform", str(ctx_req.exception))

            # Version mismatch rejected cleanly.
            with self.assertRaises(ValueError) as ctx_ver:
                gen_manifest.generate_manifests(partial, version="0.2.99")
            self.assertIn("version mismatch", str(ctx_ver.exception))

            # Unknown platform archive rejected via CLI with non-zero exit.
            unknown_dir = base / "unknown"
            unknown_dir.mkdir()
            shutil.copy2(dist / "polystrata-linux-x86_64.tar.gz", unknown_dir / "polystrata-linux-x86_64.tar.gz")
            (unknown_dir / "polystrata-freebsd-x86_64.tar.gz").write_bytes(b"fake")
            cp_unk = subprocess.run(
                [sys.executable, str(PACKAGING_DIR / "generate_polystrata_manifest.py"), "--dir", str(unknown_dir)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(cp_unk.returncode, 0)
            self.assertIn("unknown or unsupported platform archive", cp_unk.stderr)

            # Duplicate platform archive rejected via CLI with non-zero exit.
            dup_dir = base / "dup"
            dup_dir.mkdir()
            shutil.copy2(dist / "polystrata-linux-x86_64.tar.gz", dup_dir / "polystrata-linux-x86_64.tar.gz")
            shutil.copy2(dist / "polystrata-linux-x86_64.tar.gz", dup_dir / "polystrata-0.2.20-linux-x86_64.tar.gz")
            cp_dup = subprocess.run(
                [sys.executable, str(PACKAGING_DIR / "generate_polystrata_manifest.py"), "--dir", str(dup_dir)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(cp_dup.returncode, 0)
            self.assertIn("duplicate archive for platform linux-x86_64", cp_dup.stderr)

            # Empty directory rejected.
            empty_dir = base / "empty"
            empty_dir.mkdir()
            with self.assertRaises(ValueError):
                gen_manifest.generate_manifests(empty_dir)

    def test_exact_roundtrip_with_install_sh_ps1_sign_workflow_homebrew_and_updater(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-roundtrip-") as td:
            base = Path(td)
            dist = base / "dist"
            built = self._build_all_four_bundles(base, dist, version="0.2.20")
            gen_manifest.generate_manifests(dist, require_all=True)

            manifest_path = dist / "polystrata-manifest.txt"
            sums_path = dist / "SHA256SUMS.txt"
            manifest_text = manifest_path.read_text(encoding="utf-8")
            sums_text = sums_path.read_text(encoding="utf-8")

            # 1. Round-trip with terminal/polystrata_cli/updater.py parsers.
            rows = cli_updater._parse_manifest_rows(manifest_text)
            self.assertEqual(len(rows), 4)
            by_plat = {plat: (ver, fname, digest) for plat, ver, fname, digest in rows}
            for plat in gen_manifest.PLATFORM_ORDER:
                self.assertEqual(by_plat[plat], ("0.2.20", gen_manifest.CANONICAL_ARCHIVE_NAME[plat], built[plat]["sha256"]))
            checksum_map = cli_updater._parse_checksums(sums_text)
            for plat in gen_manifest.PLATFORM_ORDER:
                self.assertEqual(checksum_map[gen_manifest.CANONICAL_ARCHIVE_NAME[plat]], built[plat]["sha256"])

            # 2. Round-trip with EXACT polystrata-install.ps1 manifest & SHA256SUMS.txt matching logic.
            ps_manifest_lines = [
                ln.strip() for ln in manifest_text.splitlines()
                if ln.strip() and not ln.strip().startswith("#") and re.match(r"^windows-x86_64\s+", ln.strip())
            ]
            self.assertEqual(len(ps_manifest_lines), 1)
            ps_parts = ps_manifest_lines[0].split()
            self.assertEqual(ps_parts[0], "windows-x86_64")
            self.assertEqual(ps_parts[1], "0.2.20")
            self.assertEqual(ps_parts[2], "polystrata-windows-x86_64.zip")
            self.assertEqual(ps_parts[3], built["windows-x86_64"]["sha256"])
            self.assertEqual(int(ps_parts[4]), built["windows-x86_64"]["bytes"])

            ps_sum_hit = None
            for raw in sums_text.splitlines():
                t = raw.strip()
                if not t or t.startswith("#"):
                    continue
                sp = t.split()
                f = sp[1].lstrip("*")
                if f.startswith("./"):
                    f = f[2:]
                if f == "polystrata-windows-x86_64.zip":
                    ps_sum_hit = (sp[0].lower(), f)
                    break
            self.assertEqual(ps_sum_hit, (built["windows-x86_64"]["sha256"], "polystrata-windows-x86_64.zip"))

            # 3. Round-trip with EXACT embedded Python updater scripts from .github/workflows/sign-macos-polystrata.yml!
            wf_text = SIGN_WORKFLOW.read_text(encoding="utf-8")
            py_snippets = re.findall(r"python3 - .*?<<'PY'\n(.*?)\n[ \t]*PY", wf_text, re.DOTALL)
            manifest_snippet = next(textwrap.dedent(s) for s in py_snippets if "macos-arm64" in s and "new_bytes" in s)
            sums_snippet = next(textwrap.dedent(s) for s in py_snippets if "removeprefix" in s)

            m_copy = base / "sign-manifest.txt"
            s_copy = base / "sign-SHA256SUMS.txt"
            m_copy.write_text(manifest_text, encoding="utf-8")
            s_copy.write_text(sums_text, encoding="utf-8")

            new_mac_sha = "f" * 64
            new_mac_bytes = "12345678"
            subprocess.run(
                [sys.executable, "-c", manifest_snippet, str(m_copy), "polystrata-macos-arm64.tar.gz", new_mac_sha, new_mac_bytes],
                check=True,
            )
            subprocess.run(
                [sys.executable, "-c", sums_snippet, str(s_copy), "polystrata-macos-arm64.tar.gz", new_mac_sha],
                check=True,
            )

            updated_m = m_copy.read_text(encoding="utf-8").splitlines()
            self.assertEqual(updated_m[0], f"macos-arm64 0.2.20 polystrata-macos-arm64.tar.gz {new_mac_sha} {new_mac_bytes}")
            self.assertEqual(updated_m[1:], manifest_text.splitlines()[1:], "non-macOS manifest rows must remain untouched")

            updated_s = s_copy.read_text(encoding="utf-8").splitlines()
            self.assertIn(f"{new_mac_sha}  polystrata-macos-arm64.tar.gz", updated_s)
            for plat in ("linux-x86_64", "linux-aarch64", "windows-x86_64"):
                self.assertIn(f"{built[plat]['sha256']}  {gen_manifest.CANONICAL_ARCHIVE_NAME[plat]}", updated_s)

            # 4. Round-trip with EXACT awk pipelines from .github/workflows/homebrew-tap.yml.
            awk_bin = shutil.which("awk")
            if awk_bin:
                hb_sums = subprocess.run(
                    [awk_bin, '{ sub(/\\r$/, ""); f=$2; sub(/^\\*/, "", f); sub(/^\\.\\//, "", f); if (f == "polystrata-macos-arm64.tar.gz") { print tolower($1); exit } }', str(sums_path)],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
                self.assertEqual(hb_sums, built["macos-arm64"]["sha256"])

                hb_manifest = subprocess.run(
                    [awk_bin, '{ sub(/\\r$/, ""); if ($0 ~ /^[[:space:]]*#/ || $0 ~ /^[[:space:]]*$/) next; if ($1 == "macos-arm64") { print tolower($4); exit } }', str(manifest_path)],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
                self.assertEqual(hb_manifest, built["macos-arm64"]["sha256"])

            # 5. Live E2E execution of tools/packaging/polystrata-install.sh over loopback HTTP
            #    (both primary polystrata-manifest.txt AND SHA256SUMS.txt fallback, installing into paths with spaces!).
            handler = functools.partial(_QuietHandler, directory=str(dist))
            server = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{port}"
                home_dir = base / "home with spaces"
                install_dir = home_dir / "install root"
                bin_dir = home_dir / "bin dir"
                home_dir.mkdir(parents=True)

                env = {
                    "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": str(home_dir),
                    "SHELL": "/bin/bash",
                    "POLYSTRATA_RELEASE_URL": base_url,
                    "POLYSTRATA_INSTALL_DIR": str(install_dir),
                    "POLYSTRATA_BIN_DIR": str(bin_dir),
                    "POLYSTRATA_PLATFORM": "linux-x86_64",
                }
                r_manifest = subprocess.run(["sh", str(INSTALL_SH)], capture_output=True, text=True, env=env, timeout=60)
                self.assertEqual(r_manifest.returncode, 0, r_manifest.stdout + r_manifest.stderr)
                self.assertEqual(os.readlink(install_dir / "current"), "versions/0.2.20")
                installed_bin = bin_dir / "polystrata"
                v_out = subprocess.run([str(installed_bin), "--version"], capture_output=True, text=True, check=True)
                self.assertEqual(v_out.stdout.strip(), "PolyStrata 0.2.20")
                h_out = subprocess.run(
                    [str(installed_bin), "--help"],
                    capture_output=True, text=True,
                    env={**env, "POLYSTRATA_PYTHON": sys.executable},
                )
                self.assertEqual(h_out.returncode, 0, h_out.stdout + h_out.stderr)
                self.assertIn("--list-models", h_out.stdout)

                # Now delete polystrata-manifest.txt to verify SHA256SUMS.txt fallback end-to-end!
                manifest_path.unlink()
                install_dir2 = home_dir / "install fallback"
                bin_dir2 = home_dir / "bin fallback"
                env2 = {
                    **env,
                    "POLYSTRATA_INSTALL_DIR": str(install_dir2),
                    "POLYSTRATA_BIN_DIR": str(bin_dir2),
                    "POLYSTRATA_PLATFORM": "linux-aarch64",
                }
                r_fallback = subprocess.run(["sh", str(INSTALL_SH)], capture_output=True, text=True, env=env2, timeout=60)
                self.assertEqual(r_fallback.returncode, 0, r_fallback.stdout + r_fallback.stderr)
                self.assertEqual(os.readlink(install_dir2 / "current"), "versions/0.2.20")
                v_out2 = subprocess.run([str(bin_dir2 / "polystrata"), "--version"], capture_output=True, text=True, check=True)
                self.assertEqual(v_out2.stdout.strip(), "PolyStrata 0.2.20")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


class ReviewRegressionTests(unittest.TestCase):
    """Targeted regression coverage for P0 notary-log JSON bug and R1 review P1/P2 findings."""

    def test_p0_sign_macos_workflow_notary_log_stderr_separation_and_json_fallback(self) -> None:
        wf_text = SIGN_WORKFLOW.read_text(encoding="utf-8")
        # P0: notary-log must NOT redirect stderr (2>&1) into log_json; must isolate stderr into $log_err and clean it in trap.
        self.assertNotRegex(wf_text, r'log_json=\$\([^)\n]*notary-log[^)\n]*2>&1')
        self.assertIn('log_err="$RUNNER_TEMP/notary-log.stderr"', wf_text)
        self.assertIn('trap \'rm -rf "$notary_stage" "$notary_zip" "$log_err"\' EXIT', wf_text)
        self.assertIn('2>"$log_err")', wf_text)
        self.assertIn('cat "$log_err" >&2', wf_text)

        # Extract the exact embedded notary-log Python verdict parser from sign-macos-polystrata.yml and test it live.
        py_snippets = re.findall(r"python3 - .*?<<'PY'\n(.*?)\n[ \t]*PY", wf_text, re.DOTALL)
        notary_snippet = next(textwrap.dedent(s) for s in py_snippets if "Apple notarization verdict" in s)

        # 1. Pure Accepted JSON + submit_rc=0 -> pass
        ok_pure = subprocess.run(
            [sys.executable, "-c", notary_snippet, '{"logFormatVersion": 1, "status": "Accepted"}', "0"],
            capture_output=True, text=True,
        )
        self.assertEqual(ok_pure.returncode, 0, ok_pure.stderr)
        self.assertIn("Apple notarization verdict: Accepted", ok_pure.stdout)

        # 2. Prefixed stderr/stdout diagnostic noise before JSON + submit_rc=0 -> fallback raw_decode succeeds
        noisy = (
            "fetching notarization log for 12345678-1234-1234-1234-123456789abc\n"
            '{"logFormatVersion": 1, "status": "Accepted", "issues": null}\n'
        )
        ok_noisy = subprocess.run(
            [sys.executable, "-c", notary_snippet, noisy, "0"],
            capture_output=True, text=True,
        )
        self.assertEqual(ok_noisy.returncode, 0, ok_noisy.stderr)
        self.assertIn("Apple notarization verdict: Accepted", ok_noisy.stdout)

        # 3. Non-Accepted statuses, non-zero submit_rc, or unparseable garbage MUST fail!
        for bad_raw, bad_rc in (
            ('{"status": "Invalid"}', "0"),
            ('{"status": "Rejected"}', "0"),
            ('{"status": "Accepted"}', "1"),
            ("fetching notarization log for uuid\nno json here", "0"),
            ("", "0"),
        ):
            res = subprocess.run(
                [sys.executable, "-c", notary_snippet, bad_raw, bad_rc],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0, f"expected failure for raw={bad_raw!r}, rc={bad_rc}")

    def test_p1_linux_non_numeric_so_libs_and_dangling_engine_symlink_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-so-links-") as td:
            base = Path(td)
            eng = base / "eng"
            eng.mkdir()
            (eng / "strata-poly").write_bytes(_make_elf64(62))
            (eng / "strata-poly").chmod(0o755)
            # Real-world non-numeric .so.* suffixes (SYCL / LLVM / ROCm) + multi-hop symlinks.
            (eng / "libsycl.so.8.0.0-0").write_bytes(_make_elf64(62))
            os.symlink("libsycl.so.8.0.0-0", eng / "libsycl.so.8")
            os.symlink("libsycl.so.8", eng / "libsycl.so")
            (eng / "libLLVM.so.19.0git").write_bytes(_make_elf64(62))
            os.symlink("libLLVM.so.19.0git", eng / "libLLVM.so")

            out_dir = base / "out"
            res = pb.build_polystrata_bundle(
                "linux-x86_64", eng, out_dir, REPO_ROOT, version="0.2.20", skip_python=True,
            )
            arc = Path(res["archive"])
            ok, errs, info = pb.verify_polystrata_bundle(arc, REPO_ROOT, require_python=False)
            self.assertTrue(ok, errs)
            for want in ("engine/libsycl.so.8.0.0-0", "engine/libsycl.so.8", "engine/libsycl.so", "engine/libLLVM.so.19.0git", "engine/libLLVM.so"):
                self.assertIn(want, info["build_json"]["engine_files"])

            # Dangling symlink pointing to an unstaged subdir file in default engine_tree=False MUST fail in stage_engine_dir!
            eng_bad = base / "eng-dangling"
            eng_bad.mkdir()
            (eng_bad / "strata-poly").write_bytes(_make_elf64(62))
            (eng_bad / "strata-poly").chmod(0o755)
            (eng_bad / "sub").mkdir()
            (eng_bad / "sub" / "libhidden.so.1").write_bytes(_make_elf64(62))
            os.symlink("sub/libhidden.so.1", eng_bad / "libhidden.so")
            with self.assertRaises(ValueError) as ctx_dang:
                pb.build_polystrata_bundle(
                    "linux-x86_64", eng_bad, base / "out-bad", REPO_ROOT, version="0.2.20", skip_python=True,
                )
            self.assertIn("dangling engine symlink", str(ctx_dang.exception))
            self.assertFalse((base / "out-bad").exists())

            # Manually injected dangling & cyclic engine symlinks in a tar.gz MUST be rejected by --verify!
            tampered = base / "dangling-in-tar.tar.gz"

            def _inject_dangling(tf_in, tf_out):
                for m in tf_in.getmembers():
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
                d1 = tarfile.TarInfo(name="polystrata-0.2.20-linux-x86_64/engine/libbroken.so")
                d1.type = tarfile.SYMTYPE
                d1.linkname = "libmissing.so.9"
                tf_out.addfile(d1)
                c1 = tarfile.TarInfo(name="polystrata-0.2.20-linux-x86_64/engine/libcyc1.so")
                c1.type = tarfile.SYMTYPE
                c1.linkname = "libcyc2.so"
                tf_out.addfile(c1)
                c2 = tarfile.TarInfo(name="polystrata-0.2.20-linux-x86_64/engine/libcyc2.so")
                c2.type = tarfile.SYMTYPE
                c2.linkname = "libcyc1.so"
                tf_out.addfile(c2)

            _rewrite_tar_gz(arc, tampered, _inject_dangling)
            ok_bad, errs_bad, _ = pb.verify_polystrata_bundle(tampered, REPO_ROOT, platform="linux-x86_64", require_python=False)
            self.assertFalse(ok_bad)
            self.assertTrue(any("dangling or cyclic engine symlink" in e for e in errs_bad), errs_bad)

    def test_p1_dotfiles_not_mangled_by_lstrip_in_zip_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-dotfile-") as td:
            base = Path(td)
            eng = base / "win-eng"
            eng.mkdir()
            (eng / "strata-poly.exe").write_bytes(_make_pe64())

            # Build a macOS-created Windows python runtime zip containing .DS_Store and ._python.exe dotfiles.
            py_zip = base / "macos-created-win-python.zip"
            with zipfile.ZipFile(py_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("./.DS_Store", b"finder-junk")
                zf.writestr(".DS_Store", b"finder-junk2")
                zf.writestr("./._python.exe", b"appledouble-junk")
                zf.writestr("._python.exe", b"appledouble-junk2")
                zf.writestr("./python.exe", _make_pe64())
                zf.writestr("./python312.dll", _make_pe64())

            out_dir = base / "out"
            res = pb.build_polystrata_bundle(
                "windows-x86_64", eng, out_dir, REPO_ROOT, version="0.2.20", python_dir=py_zip, skip_deps=True,
            )
            arc = Path(res["archive"])
            ok, errs, _ = pb.verify_polystrata_bundle(arc, REPO_ROOT, require_python=True)
            self.assertTrue(ok, errs)

            with zipfile.ZipFile(arc, "r") as zf:
                names = zf.namelist()
            # Must NEVER leak mangled DS_Store or _python.exe (from broken str.lstrip('./'))!
            for forbidden in ("DS_Store", "_python.exe"):
                self.assertFalse(any(forbidden in n for n in names), f"leaked {forbidden!r} into zip: {names}")
            self.assertTrue(any(n.endswith("/python/python.exe") for n in names))

            # Manifest version detector must NEVER mistake `.VERSION` for `VERSION` in tar.gz or zip!
            dot_tar = base / "polystrata-linux-x86_64.tar.gz"
            with tarfile.open(dot_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(name="./.VERSION")
                data = b"9.9.9\n"
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            self.assertIsNone(gen_manifest._read_embedded_version(dot_tar, "linux-x86_64"))

            dot_zip = base / "polystrata-windows-x86_64.zip"
            with zipfile.ZipFile(dot_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(".VERSION", "9.9.9\n")
                zf.writestr("polystrata-0.2.20-windows-x86_64/.VERSION", "8.8.8\n")
            self.assertIsNone(gen_manifest._read_embedded_version(dot_zip, "windows-x86_64"))

    def test_p1_streaming_windows_zip_determinism_with_multimegabyte_binary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-stream-zip-") as td:
            base = Path(td)
            eng = base / "win-eng"
            eng.mkdir()
            # 2.5 MiB valid PE64 binary (> 1 MiB streaming buffer chunk) to exercise multi-chunk copyfileobj.
            big_pe = _make_pe64_with_imports(["KERNEL32.dll"]) + (b"POLYPAYLOAD12345" * (160 * 1024))
            (eng / "strata-poly.exe").write_bytes(big_pe)

            r1 = pb.build_polystrata_bundle(
                "windows-x86_64", eng, base / "o1", REPO_ROOT, version="0.2.20", skip_python=True, commit="112233",
            )
            r2 = pb.build_polystrata_bundle(
                "windows-x86_64", eng, base / "o2", REPO_ROOT, version="0.2.20", skip_python=True, commit="112233",
            )
            self.assertEqual(r1["sha256"], r2["sha256"])
            self.assertEqual(Path(r1["archive"]).read_bytes(), Path(r2["archive"]).read_bytes())

    def test_p2_backslash_rejected_in_extractors_and_no_tar_deprecation_warning(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-bslash-") as td:
            base = Path(td)

            # 1. Tar with raw backslash member MUST be rejected before normalization.
            bs_tar = base / "backslash.tar.gz"
            with tarfile.open(bs_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(name=r"python\bin\python3")
                ti.size = 3
                tf.addfile(ti, io.BytesIO(b"bin"))
            with self.assertRaises(ValueError) as ctx_t:
                pb._extract_tar_safely(bs_tar, base / "out-t")
            self.assertIn("unsafe member path", str(ctx_t.exception))

            # 2. Zip with raw backslash member MUST be rejected before normalization.
            bs_zip = base / "backslash.zip"
            with zipfile.ZipFile(bs_zip, "w") as zf:
                zf.writestr(r"python\python.exe", b"exe")
            with self.assertRaises(ValueError) as ctx_z:
                pb._extract_zip_safely(bs_zip, base / "out-z")
            self.assertIn("unsafe member path", str(ctx_z.exception))

            # 3. Clean tar extraction must emit zero DeprecationWarning on Python 3.12+.
            ok_tar = base / "clean.tar.gz"
            with tarfile.open(ok_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(name="python/bin/python3")
                ti.mode = 0o755
                ti.size = 4
                tf.addfile(ti, io.BytesIO(b"data"))
            out_ok = base / "out-ok"
            out_ok.mkdir()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pb._extract_tar_safely(ok_tar, out_ok)
            dep_warns = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            self.assertEqual(dep_warns, [], f"unexpected DeprecationWarning: {dep_warns}")

    def test_p2_macos_delegation_accepts_python_runtime_archive(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-mac-pyarc-") as td:
            base = Path(td)
            mac_eng = base / "mac-eng"
            mac_eng.mkdir()
            for name in ("strata-poly", "strata-vision"):
                (mac_eng / name).write_bytes(_make_thin_macho())
                (mac_eng / name).chmod(0o755)

            py_src = base / "mac-py"
            (py_src / "bin").mkdir(parents=True)
            (py_src / "bin" / "python3.12").write_bytes(_make_thin_macho())
            (py_src / "bin" / "python3.12").chmod(0o755)
            os.symlink("python3.12", py_src / "bin" / "python3")

            py_tar = base / "cpython-macos.tar.gz"
            pb.write_deterministic_tar_gz(py_src, py_tar, "python")

            out_dir = base / "out"
            res = pb.build_polystrata_bundle(
                "macos-arm64", mac_eng, out_dir, REPO_ROOT, version="0.2.20", python_dir=py_tar, skip_deps=True,
            )
            self.assertTrue(res["python_bundled"])
            ok, errs, _ = pb.verify_polystrata_bundle(Path(res["archive"]), REPO_ROOT, platform="macos-arm64", require_python=True)
            self.assertTrue(ok, errs)

    def test_p2_manifest_and_bundle_outputs_have_0644_permissions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-perms-") as td:
            base = Path(td)
            eng = base / "eng"
            eng.mkdir()
            (eng / "strata-poly").write_bytes(_make_elf64(62))
            (eng / "strata-poly").chmod(0o755)

            dist = base / "dist"
            res = pb.build_polystrata_bundle(
                "linux-x86_64", eng, dist, REPO_ROOT, version="0.2.20", skip_python=True, write_manifest=False,
            )
            gen_manifest.generate_manifests(dist)
            for p in (
                Path(res["archive"]),
                Path(res["sha256_file"]),
                dist / "polystrata-manifest.txt",
                dist / "SHA256SUMS.txt",
            ):
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644, f"{p.name} mode was {oct(p.stat().st_mode)}")

    def test_p2_arrow_link_to_paths_rejected_and_verify_failure_leaves_zero_dirty_outputs(self) -> None:
        self.assertTrue(pb._has_traversal("pkg/a -> b"))
        self.assertTrue(pb._has_traversal("pkg/a link to b"))

        with tempfile.TemporaryDirectory(prefix="ps-dirty-") as td:
            base = Path(td)
            eng = base / "eng"
            eng.mkdir()
            (eng / "strata-poly").write_bytes(_make_elf64(62))
            (eng / "strata-poly").chmod(0o755)

            # 1. Verify failure during build_polystrata_bundle leaves ZERO dirty artifacts in out_dir.
            out_fail = base / "out-fail"
            with mock.patch.object(pb, "verify_polystrata_bundle", return_value=(False, ["forced failure"], {})):
                with self.assertRaises(RuntimeError):
                    pb.build_polystrata_bundle(
                        "linux-x86_64", eng, out_fail, REPO_ROOT, version="0.2.20", skip_python=True,
                    )
            self.assertFalse((out_fail / "polystrata-linux-x86_64.tar.gz").exists())
            self.assertFalse((out_fail / "polystrata-linux-x86_64.tar.gz.sha256").exists())
            self.assertFalse((out_fail / "polystrata-manifest.txt").exists())

            # 2. Tampered tar with " -> " / " link to " in regular member name MUST fail verifier.
            out_good = base / "out-good"
            res = pb.build_polystrata_bundle(
                "linux-x86_64", eng, out_good, REPO_ROOT, version="0.2.20", skip_python=True,
            )
            bad_arrow = base / "bad-arrow.tar.gz"

            def _inject_arrow(tf_in, tf_out):
                for m in tf_in.getmembers():
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
                ti = tarfile.TarInfo(name="polystrata-0.2.20-linux-x86_64/bin/spoof -> target")
                ti.size = 1
                tf_out.addfile(ti, io.BytesIO(b"x"))

            _rewrite_tar_gz(Path(res["archive"]), bad_arrow, _inject_arrow)
            ok_a, errs_a, _ = pb.verify_polystrata_bundle(bad_arrow, REPO_ROOT, platform="linux-x86_64", require_python=False)
            self.assertFalse(ok_a)
            self.assertTrue(any("path traversal" in e for e in errs_a), errs_a)

    def test_linux_python_runtime_terminfo_parent_symlinks_materialized(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX symlink materialization test")
        with tempfile.TemporaryDirectory(prefix="ps-terminfo-") as td:
            base = Path(td)
            eng = base / "eng"
            eng.mkdir()
            (eng / "strata-poly").write_bytes(_make_elf64(62))
            (eng / "strata-poly").chmod(0o755)

            py_tar = base / "cpython-linux.tar.gz"
            with tarfile.open(py_tar, "w:gz") as tf:
                def _add_file(name: str, data: bytes, mode: int = 0o644) -> None:
                    ti = tarfile.TarInfo(name=name)
                    ti.size = len(data)
                    ti.mode = mode
                    tf.addfile(ti, io.BytesIO(data))

                _add_file("python/bin/python3.12", _make_elf64(62), 0o755)
                ti_py = tarfile.TarInfo(name="python/bin/python3")
                ti_py.type = tarfile.SYMTYPE
                ti_py.linkname = "python3.12"
                tf.addfile(ti_py)
                _add_file("python/share/terminfo/a/adm1178", b"terminfo-payload")
                ti_term = tarfile.TarInfo(name="python/share/terminfo/1/1178")
                ti_term.type = tarfile.SYMTYPE
                ti_term.linkname = "../a/adm1178"
                tf.addfile(ti_term)

            out_dir = base / "out"
            res = pb.build_polystrata_bundle(
                "linux-x86_64", eng, out_dir, REPO_ROOT, version="0.2.20",
                python_dir=py_tar, skip_deps=True,
            )
            arc = Path(res["archive"])
            ok, errs, _ = pb.verify_polystrata_bundle(arc, REPO_ROOT, platform="linux-x86_64", require_python=True)
            self.assertTrue(ok, errs)
            with tarfile.open(arc, "r:gz") as tf:
                m = tf.getmember("polystrata-0.2.20-linux-x86_64/python/share/terminfo/1/1178")
                self.assertTrue(m.isfile(), "terminfo .. symlink must be materialized as regular file")
                self.assertEqual(tf.extractfile(m).read(), b"terminfo-payload")
                for mem in tf.getmembers():
                    if mem.issym():
                        self.assertNotIn("..", mem.linkname.split("/"))

            # Escaping .. symlink MUST still be rejected!
            bad_tar = base / "cpython-escape.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tf:
                ti_esc = tarfile.TarInfo(name="python/share/escape")
                ti_esc.type = tarfile.SYMTYPE
                ti_esc.linkname = "../../../../etc/passwd"
                tf.addfile(ti_esc)
            with self.assertRaises(ValueError):
                pb._extract_tar_safely(bad_tar, base / "esc-out", allow_symlinks=True, allow_parent_symlinks=True)

            # PoC1: Chained symlink escape MUST be rejected without touching out-of-root victim!
            victim = base / "victim.txt"
            victim.write_text("do-not-touch", encoding="utf-8")
            chain_tar = base / "chained-escape.tar.gz"
            with tarfile.open(chain_tar, "w:gz") as tf:
                for nm, lnk in (("x/a/b/c", "../.."), ("x/a/b/c/d", "../.."), ("x/d/victim.txt", "pwned")):
                    ti = tarfile.TarInfo(name=nm)
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = lnk
                    tf.addfile(ti)
            chain_dest = base / "chain-dest"
            chain_dest.mkdir()
            with self.assertRaises(ValueError):
                pb._extract_tar_safely(chain_tar, chain_dest, allow_symlinks=True, allow_parent_symlinks=True)
            self.assertFalse(victim.is_symlink())
            self.assertEqual(victim.read_text(encoding="utf-8"), "do-not-touch")

            # PoC2: Directory symlink with '..' MUST be rejected by _materialize_parent_symlinks!
            dirsym_root = base / "dirsym-root"
            (dirsym_root / "a").mkdir(parents=True)
            (dirsym_root / "b").mkdir(parents=True)
            os.symlink("../a", dirsym_root / "b" / "link_to_a")
            with self.assertRaises(ValueError):
                pb._materialize_parent_symlinks(dirsym_root)

            # PoC3: Cyclic symlink MUST raise ValueError (not uncaught RuntimeError)!
            cyc_tar = base / "cyclic.tar.gz"
            with tarfile.open(cyc_tar, "w:gz") as tf:
                for nm, lnk in (("a/x", "../b/y"), ("b/y", "../a/x")):
                    ti = tarfile.TarInfo(name=nm)
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = lnk
                    tf.addfile(ti)
            cyc_dest = base / "cyc-dest"
            cyc_dest.mkdir()
            with self.assertRaises(ValueError):
                pb._extract_tar_safely(cyc_tar, cyc_dest, allow_symlinks=True, allow_parent_symlinks=True)

            # PoC5: Directory replaced by symlink MUST raise ValueError (not IsADirectoryError)!
            dirrep_tar = base / "dirrep.tar.gz"
            with tarfile.open(dirrep_tar, "w:gz") as tf:
                td_info = tarfile.TarInfo(name="python/sub")
                td_info.type = tarfile.DIRTYPE
                tf.addfile(td_info)
                ts_info = tarfile.TarInfo(name="python/sub")
                ts_info.type = tarfile.SYMTYPE
                ts_info.linkname = "other"
                tf.addfile(ts_info)
            dirrep_dest = base / "dirrep-dest"
            dirrep_dest.mkdir()
            with self.assertRaises(ValueError):
                pb._extract_tar_safely(dirrep_tar, dirrep_dest, allow_symlinks=True, allow_parent_symlinks=True)


class Cuda13RuntimeBundlingAndVerifyGateTests(unittest.TestCase):
    """P0 regression tests for CUDA 13 runtime library bundling and binary_deps verify gate."""

    def _run_install_sh_check_tar_links(self, tar_path: Path) -> None:
        awk_bin = shutil.which("awk")
        tar_bin = shutil.which("tar")
        sh_bin = shutil.which("sh")
        if not (awk_bin and tar_bin and sh_bin):
            self.skipTest("tar/awk/sh required for check_tar_links validation")
        script_text = INSTALL_SH.read_text(encoding="utf-8")
        m_paths = re.search(r"(check_tar_paths\(\)\s*\{.*?\n\})", script_text, re.DOTALL)
        m_links = re.search(r"(check_tar_links\(\)\s*\{.*?\n\})", script_text, re.DOTALL)
        self.assertIsNotNone(m_paths)
        self.assertIsNotNone(m_links)
        assert m_paths is not None and m_links is not None
        with tempfile.TemporaryDirectory(prefix="ps-chklinks-") as td:
            lst = Path(td) / "tar.list"
            verb = Path(td) / "tar.verbose"
            lst.write_text(
                subprocess.run([tar_bin, "-tzf", str(tar_path)], capture_output=True, text=True, check=True).stdout,
                encoding="utf-8",
            )
            verb.write_text(
                subprocess.run([tar_bin, "-tvzf", str(tar_path)], capture_output=True, text=True, check=True).stdout,
                encoding="utf-8",
            )
            probe = f"{m_paths.group(1)}\n{m_links.group(1)}\ncheck_tar_paths \"$1\"\ncheck_tar_links \"$2\"\n"
            res = subprocess.run([sh_bin, "-eu", "-c", probe, "chk", str(lst), str(verb)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"polystrata-install.sh tar link check failed: {res.stdout}\n{res.stderr}")

    def test_verify_gate_fails_on_missing_cuda13_libs_linux_and_windows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-cuda13-neg-") as td:
            base = Path(td)

            # 1. Linux ELF64 needing libcublas.so.13 & libcudart.so.13 (plus OS libc.so.6 & driver libcuda.so.1)
            lin_bin = _make_elf64_with_needed(
                62, ["libc.so.6", "libcuda.so.1", "libcublas.so.13", "libcudart.so.13"]
            )
            lin_eng = base / "lin-eng"
            lin_eng.mkdir()
            (lin_eng / "strata-poly").write_bytes(lin_bin)
            (lin_eng / "strata-poly").chmod(0o755)

            out_lin_fail = base / "out-lin-fail"
            with self.assertRaises(ValueError) as ctx_lin:
                pb.build_polystrata_bundle(
                    "linux-x86_64", lin_eng, out_lin_fail, REPO_ROOT, version="0.2.20", skip_python=True,
                )
            self.assertIn("libcublas.so.13", str(ctx_lin.exception))
            self.assertIn("libcudart.so.13", str(ctx_lin.exception))
            self.assertFalse(out_lin_fail.exists())

            # Build a baseline stub tar, then swap engine/strata-poly to the real ELF missing CUDA 13 libs
            stub_lin = base / "stub-lin"
            stub_lin.mkdir()
            (stub_lin / "strata-poly").write_bytes(_make_elf64(62))
            (stub_lin / "strata-poly").chmod(0o755)
            base_lin = pb.build_polystrata_bundle(
                "linux-x86_64", stub_lin, base / "base-lin", REPO_ROOT, version="0.2.20", skip_python=True,
            )
            broken_lin = base / "broken-linux.tar.gz"

            def _swap_lin(tf_in, tf_out):
                for m in tf_in.getmembers():
                    if m.name.endswith("/engine/strata-poly"):
                        ti = tarfile.TarInfo(name=m.name)
                        ti.mode = 0o755
                        ti.size = len(lin_bin)
                        tf_out.addfile(ti, io.BytesIO(lin_bin))
                    else:
                        tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)

            _rewrite_tar_gz(Path(base_lin["archive"]), broken_lin, _swap_lin)
            ok_l, errs_l, info_l = pb.verify_polystrata_bundle(
                broken_lin, REPO_ROOT, platform="linux-x86_64", require_python=False,
            )
            self.assertFalse(ok_l)
            self.assertTrue(any("libcublas.so.13" in e and "libcudart.so.13" in e for e in errs_l), errs_l)
            self.assertIn("engine/strata-poly -> libcublas.so.13", info_l["uncovered_engine_deps"])
            self.assertIn("engine/strata-poly -> libcudart.so.13", info_l["uncovered_engine_deps"])

            # 2. Windows PE64 importing cublas64_13.dll & cudart64_13.dll (plus OS KERNEL32.dll & driver nvcuda.dll)
            win_bin = _make_pe64_with_imports(["KERNEL32.dll", "nvcuda.dll", "cublas64_13.dll", "cudart64_13.dll"])
            win_eng = base / "win-eng"
            win_eng.mkdir()
            (win_eng / "strata-poly.exe").write_bytes(win_bin)

            out_win_fail = base / "out-win-fail"
            with self.assertRaises(ValueError) as ctx_win:
                pb.build_polystrata_bundle(
                    "windows-x86_64", win_eng, out_win_fail, REPO_ROOT, version="0.2.20", skip_python=True,
                )
            self.assertIn("cublas64_13.dll", str(ctx_win.exception))
            self.assertIn("cudart64_13.dll", str(ctx_win.exception))
            self.assertFalse(out_win_fail.exists())

            stub_win = base / "stub-win"
            stub_win.mkdir()
            (stub_win / "strata-poly.exe").write_bytes(_make_pe64())
            base_win = pb.build_polystrata_bundle(
                "windows-x86_64", stub_win, base / "base-win", REPO_ROOT, version="0.2.20", skip_python=True,
            )
            broken_win = base / "broken-win.zip"

            def _swap_win(zf_in, zf_out):
                for zi in zf_in.infolist():
                    if zi.filename.endswith("/engine/strata-poly.exe"):
                        zf_out.writestr(zi, win_bin)
                    else:
                        zf_out.writestr(zi, zf_in.read(zi))

            _rewrite_zip(Path(base_win["archive"]), broken_win, _swap_win)
            ok_w, errs_w, info_w = pb.verify_polystrata_bundle(
                broken_win, REPO_ROOT, platform="windows-x86_64", require_python=False,
            )
            self.assertFalse(ok_w)
            self.assertTrue(any("cublas64_13.dll" in e and "cudart64_13.dll" in e for e in errs_w), errs_w)
            self.assertIn("engine/strata-poly.exe -> cublas64_13.dll", info_w["uncovered_engine_deps"])
            self.assertIn("engine/strata-poly.exe -> cudart64_13.dll", info_w["uncovered_engine_deps"])

    def test_cuda_lib_dir_bundles_transitive_libs_deterministically_and_passes_tar_link_checks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-cuda13-libdir-") as td:
            base = Path(td)

            # Linux: strata-poly -> libcublas.so.13, libcudart.so.13; libcublas.so.13 -> libcublasLt.so.13
            lin_eng = base / "lin-eng"
            lin_eng.mkdir()
            (lin_eng / "strata-poly").write_bytes(
                _make_elf64_with_needed(62, ["libc.so.6", "libcuda.so.1", "libcublas.so.13", "libcudart.so.13"])
            )
            (lin_eng / "strata-poly").chmod(0o755)

            cuda_lin = base / "cuda-13.0"
            lib64 = cuda_lin / "lib64"
            lib64.mkdir(parents=True)
            (lib64 / "libcublas.so.13.0.2.14").write_bytes(
                _make_elf64_with_needed(62, ["libc.so.6", "libcublasLt.so.13"])
            )
            os.symlink("libcublas.so.13.0.2.14", lib64 / "libcublas.so.13")
            (lib64 / "libcublasLt.so.13.0.2.14").write_bytes(_make_elf64_with_needed(62, ["libc.so.6"]))
            os.symlink("libcublasLt.so.13.0.2.14", lib64 / "libcublasLt.so.13")
            (lib64 / "libcudart.so.13.0.96").write_bytes(_make_elf64_with_needed(62, ["libc.so.6"]))
            os.symlink("libcudart.so.13.0.96", lib64 / "libcudart.so.13")
            # Stub dir must never be used
            (lib64 / "stubs").mkdir()
            (lib64 / "stubs" / "libcublas.so.13").write_bytes(b"NOT-AN-ELF-STUB")

            r1 = pb.build_polystrata_bundle(
                "linux-x86_64", lin_eng, base / "lin-o1", REPO_ROOT,
                version="0.2.20", skip_python=True, cuda_lib_dirs=[cuda_lin], commit="deadbeef",
            )
            r2 = pb.build_polystrata_bundle(
                "linux-x86_64", lin_eng, base / "lin-o2", REPO_ROOT,
                version="0.2.20", skip_python=True, cuda_lib_dirs=[cuda_lin], commit="deadbeef",
            )
            arc1, arc2 = Path(r1["archive"]), Path(r2["archive"])
            self.assertEqual(arc1.read_bytes(), arc2.read_bytes(), "Linux bundle with CUDA libs must be deterministic")

            ok_l, errs_l, info_l = pb.verify_polystrata_bundle(arc1, REPO_ROOT, require_python=False)
            self.assertTrue(ok_l, errs_l)
            self.assertEqual(info_l["uncovered_engine_deps"], [])
            for expected in ("engine/libcublas.so.13", "engine/libcublasLt.so.13", "engine/libcudart.so.13"):
                self.assertIn(expected, info_l["build_json"]["engine_files"])
            with tarfile.open(arc1, "r:gz") as tf:
                for so_name in ("libcublas.so.13", "libcublasLt.so.13", "libcudart.so.13"):
                    mem = tf.getmember(f"polystrata-0.2.20-linux-x86_64/engine/{so_name}")
                    self.assertTrue(mem.isfile(), f"{so_name} must be materialized as a regular file")
                    self.assertEqual(mem.mode, 0o755)
                    self.assertEqual(mem.mtime, 0)
            self._run_install_sh_check_tar_links(arc1)

            # Windows: strata-poly.exe -> cublas64_13.dll, cudart64_13.dll; cublas64_13.dll -> cublasLt64_13.dll
            win_eng = base / "win-eng"
            win_eng.mkdir()
            (win_eng / "strata-poly.exe").write_bytes(
                _make_pe64_with_imports(["KERNEL32.dll", "nvcuda.dll", "cublas64_13.dll", "cudart64_13.dll"])
            )
            cuda_win = base / "cuda-win-13.0"
            win_x64 = cuda_win / "bin" / "x64"
            win_x64.mkdir(parents=True)
            (win_x64 / "cublas64_13.dll").write_bytes(_make_pe64_with_imports(["KERNEL32.dll", "cublasLt64_13.dll"]))
            (win_x64 / "cublasLt64_13.dll").write_bytes(_make_pe64_with_imports(["KERNEL32.dll"]))
            (win_x64 / "cudart64_13.dll").write_bytes(_make_pe64_with_imports(["KERNEL32.dll"]))

            rw = pb.build_polystrata_bundle(
                "windows-x86_64", win_eng, base / "win-o1", REPO_ROOT,
                version="0.2.20", skip_python=True, cuda_lib_dirs=[cuda_win], commit="deadbeef",
            )
            ok_w, errs_w, info_w = pb.verify_polystrata_bundle(Path(rw["archive"]), REPO_ROOT, require_python=False)
            self.assertTrue(ok_w, errs_w)
            self.assertEqual(info_w["uncovered_engine_deps"], [])
            for expected in ("engine/cublas64_13.dll", "engine/cublasLt64_13.dll", "engine/cudart64_13.dll"):
                self.assertIn(expected, info_w["build_json"]["engine_files"])

    def test_offline_cuda_wheel_dir_and_fetch_cuda_wheels_linux_and_windows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-cuda13-wheels-") as td:
            base = Path(td)
            wheel_dir = base / "cuda-wheels"
            wheel_dir.mkdir()

            # Shared wheelhouse containing BOTH Linux and Windows CUDA 13.0 wheels to verify strict platform filtering
            lin_cublas_whl = wheel_dir / "nvidia_cublas-13.0.2.14-py3-none-manylinux_2_27_x86_64.whl"
            with zipfile.ZipFile(lin_cublas_whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "nvidia/cu13/lib/libcublas.so.13",
                    _make_elf64_with_needed(62, ["libc.so.6", "libcublasLt.so.13"]),
                )
                zf.writestr(
                    "nvidia/cu13/lib/libcublasLt.so.13",
                    _make_elf64_with_needed(62, ["libc.so.6"]),
                )
            lin_cudart_whl = wheel_dir / "nvidia_cuda_runtime-13.0.96-py3-none-manylinux_2_27_x86_64.whl"
            with zipfile.ZipFile(lin_cudart_whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "nvidia/cu13/lib/libcudart.so.13",
                    _make_elf64_with_needed(62, ["libc.so.6"]),
                )

            win_cublas_whl = wheel_dir / "nvidia_cublas-13.0.2.14-py3-none-win_amd64.whl"
            with zipfile.ZipFile(win_cublas_whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "nvidia/cu13/bin/x86_64/cublas64_13.dll",
                    _make_pe64_with_imports(["KERNEL32.dll", "cublasLt64_13.dll"]),
                )
                zf.writestr(
                    "nvidia/cu13/bin/x86_64/cublasLt64_13.dll",
                    _make_pe64_with_imports(["KERNEL32.dll"]),
                )
            win_cudart_whl = wheel_dir / "nvidia_cuda_runtime-13.0.96-py3-none-win_amd64.whl"
            with zipfile.ZipFile(win_cudart_whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "nvidia/cu13/bin/x86_64/cudart64_13.dll",
                    _make_pe64_with_imports(["KERNEL32.dll"]),
                )

            # 1. Linux offline --cuda-wheel-dir via CLI
            lin_eng = base / "lin-eng"
            lin_eng.mkdir()
            (lin_eng / "strata-poly").write_bytes(
                _make_elf64_with_needed(62, ["libc.so.6", "libcublas.so.13", "libcudart.so.13"])
            )
            (lin_eng / "strata-poly").chmod(0o755)
            lin_out = base / "lin-out"
            cp_lin = subprocess.run(
                [
                    sys.executable, str(PACKAGING_DIR / "package_polystrata_bundle.py"),
                    "--platform", "linux-x86_64",
                    "--engine-dir", str(lin_eng),
                    "--out", str(lin_out),
                    "--version", "0.2.20",
                    "--skip-python",
                    "--cuda-wheel-dir", str(wheel_dir),
                    "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            lin_res = json.loads(cp_lin.stdout)
            ok_l, errs_l, info_l = pb.verify_polystrata_bundle(Path(lin_res["archive"]), REPO_ROOT, require_python=False)
            self.assertTrue(ok_l, errs_l)
            self.assertIn("engine/libcublas.so.13", info_l["build_json"]["engine_files"])
            self.assertIn("engine/libcublasLt.so.13", info_l["build_json"]["engine_files"])
            self.assertIn("engine/libcudart.so.13", info_l["build_json"]["engine_files"])
            self._run_install_sh_check_tar_links(Path(lin_res["archive"]))

            # 2. Windows offline --cuda-wheel-dir
            win_eng = base / "win-eng"
            win_eng.mkdir()
            (win_eng / "strata-poly.exe").write_bytes(
                _make_pe64_with_imports(["KERNEL32.dll", "cublas64_13.dll", "cudart64_13.dll"])
            )
            win_res = pb.build_polystrata_bundle(
                "windows-x86_64", win_eng, base / "win-out", REPO_ROOT,
                version="0.2.20", skip_python=True, cuda_wheel_dir=wheel_dir,
            )
            ok_w, errs_w, info_w = pb.verify_polystrata_bundle(Path(win_res["archive"]), REPO_ROOT, require_python=False)
            self.assertTrue(ok_w, errs_w)
            self.assertIn("engine/cublas64_13.dll", info_w["build_json"]["engine_files"])
            self.assertIn("engine/cublasLt64_13.dll", info_w["build_json"]["engine_files"])
            self.assertIn("engine/cudart64_13.dll", info_w["build_json"]["engine_files"])

            # 3. Partial --cuda-lib-dir (only libcudart.so.13) falls back to --cuda-wheel-dir for cublas/cublasLt
            partial_cuda = base / "partial-cuda"
            partial_cuda.mkdir()
            (partial_cuda / "libcudart.so.13").write_bytes(_make_elf64_with_needed(62, ["libc.so.6"]))
            partial_res = pb.build_polystrata_bundle(
                "linux-x86_64", lin_eng, base / "lin-partial-out", REPO_ROOT,
                version="0.2.20", skip_python=True,
                cuda_lib_dirs=[partial_cuda], cuda_wheel_dir=wheel_dir, commit="deadbeef",
            )
            ok_p, errs_p, info_p = pb.verify_polystrata_bundle(Path(partial_res["archive"]), REPO_ROOT, require_python=False)
            self.assertTrue(ok_p, errs_p)
            for expected in ("engine/libcublas.so.13", "engine/libcublasLt.so.13", "engine/libcudart.so.13"):
                self.assertIn(expected, info_p["build_json"]["engine_files"])

            # 4. Linux aarch64 selects aarch64 wheels and ignores x86_64 / win_amd64 wheels in the same wheelhouse
            arm_cublas_whl = wheel_dir / "nvidia_cublas-13.0.2.14-py3-none-manylinux_2_27_aarch64.whl"
            with zipfile.ZipFile(arm_cublas_whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("nvidia/cu13/lib/libcublas.so.13", _make_elf64_with_needed(183, ["libc.so.6"]))
            arm_eng = base / "arm-eng"
            arm_eng.mkdir()
            (arm_eng / "strata-poly").write_bytes(_make_elf64_with_needed(183, ["libc.so.6", "libcublas.so.13"]))
            (arm_eng / "strata-poly").chmod(0o755)
            arm_res = pb.build_polystrata_bundle(
                "linux-aarch64", arm_eng, base / "arm-out", REPO_ROOT,
                version="0.2.20", skip_python=True, cuda_wheel_dir=wheel_dir, commit="deadbeef",
            )
            ok_a, errs_a, info_a = pb.verify_polystrata_bundle(Path(arm_res["archive"]), REPO_ROOT, require_python=False)
            self.assertTrue(ok_a, errs_a)
            self.assertIn("engine/libcublas.so.13", info_a["build_json"]["engine_files"])

            # 5. Pre-existing safe same-directory Linux symlink in --engine-dir satisfies verify gate cleanly
            sym_eng = base / "sym-eng"
            sym_eng.mkdir()
            (sym_eng / "strata-poly").write_bytes(_make_elf64_with_needed(62, ["libc.so.6", "libcublas.so.13"]))
            (sym_eng / "strata-poly").chmod(0o755)
            (sym_eng / "libcublas.so.13.0.2.14").write_bytes(_make_elf64_with_needed(62, ["libc.so.6"]))
            os.symlink("libcublas.so.13.0.2.14", sym_eng / "libcublas.so.13")
            sym_res = pb.build_polystrata_bundle(
                "linux-x86_64", sym_eng, base / "sym-out", REPO_ROOT,
                version="0.2.20", skip_python=True, commit="deadbeef",
            )
            ok_s, errs_s, info_s = pb.verify_polystrata_bundle(Path(sym_res["archive"]), REPO_ROOT, require_python=False)
            self.assertTrue(ok_s, errs_s)
            self.assertEqual(info_s["uncovered_engine_deps"], [])
            self._run_install_sh_check_tar_links(Path(sym_res["archive"]))

            # 6. --fetch-cuda-wheels invokes pip download with pinned CUDA 13.0 wheels & constraints-cuda13.0.txt
            seen_cmds: list[list[str]] = []
            orig_run = pb.subprocess.run

            def _fake_run(cmd, *args, **kwargs):
                seen_cmds.append(list(cmd))
                if "pip" in cmd and "download" in cmd:
                    d_idx = cmd.index("-d") + 1
                    dest = Path(cmd[d_idx])
                    dest.mkdir(parents=True, exist_ok=True)
                    for whl in (win_cublas_whl, win_cudart_whl):
                        shutil.copy2(whl, dest / whl.name)
                    return subprocess.CompletedProcess(cmd, 0, stdout="downloaded\n", stderr="")
                return orig_run(cmd, *args, **kwargs)

            with mock.patch.object(pb.subprocess, "run", side_effect=_fake_run):
                fetch_res = pb.build_polystrata_bundle(
                    "windows-x86_64", win_eng, base / "win-fetch-out", REPO_ROOT,
                    version="0.2.20", skip_python=True, fetch_cuda_wheels=True, commit="deadbeef",
                )
            ok_f, errs_f, _ = pb.verify_polystrata_bundle(Path(fetch_res["archive"]), REPO_ROOT, require_python=False)
            self.assertTrue(ok_f, errs_f)
            pip_cmds = [c for c in seen_cmds if "pip" in c and "download" in c]
            self.assertEqual(len(pip_cmds), 1)
            self.assertIn("nvidia-cublas==13.0.2.14", pip_cmds[0])
            self.assertIn("nvidia-cuda-runtime==13.0.96", pip_cmds[0])
            self.assertTrue(any("constraints-cuda13.0.txt" in arg for arg in pip_cmds[0]), pip_cmds[0])

    def test_high3_high4_medium5_medium6_security_and_robustness(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-cuda13-sec-") as td:
            base = Path(td)

            # 1. [HIGH #4] Path traversal / separators in DT_NEEDED or PE imports MUST be rejected without writing outside engine/
            evil_lib_dir = base / "evil-libs"
            evil_lib_dir.mkdir()
            (evil_lib_dir / "escape.so").write_bytes(_make_elf64_with_needed(62, ["libc.so.6"]))
            (evil_lib_dir / "escape.dll").write_bytes(_make_pe64_with_imports(["KERNEL32.dll"]))

            evil_lin_eng = base / "evil-lin-eng"
            evil_lin_eng.mkdir()
            (evil_lin_eng / "strata-poly").write_bytes(_make_elf64_with_needed(62, ["libc.so.6", "../../escape.so"]))
            (evil_lin_eng / "strata-poly").chmod(0o755)
            with self.assertRaises(ValueError) as ctx_evil_l:
                pb.build_polystrata_bundle(
                    "linux-x86_64", evil_lin_eng, base / "out-evil-l", REPO_ROOT,
                    version="0.2.20", skip_python=True, cuda_lib_dirs=[evil_lib_dir],
                )
            self.assertIn("../../escape.so", str(ctx_evil_l.exception))
            self.assertFalse((base / "escape.so").exists())

            evil_win_eng = base / "evil-win-eng"
            evil_win_eng.mkdir()
            (evil_win_eng / "strata-poly.exe").write_bytes(_make_pe64_with_imports(["KERNEL32.dll", "..\\escape.dll"]))
            with self.assertRaises(ValueError) as ctx_evil_w:
                pb.build_polystrata_bundle(
                    "windows-x86_64", evil_win_eng, base / "out-evil-w", REPO_ROOT,
                    version="0.2.20", skip_python=True, cuda_lib_dirs=[evil_lib_dir],
                )
            self.assertIn("..\\escape.dll", str(ctx_evil_w.exception))
            self.assertFalse((base / "escape.dll").exists())

            # 2. [HIGH #3] Corrupt real-size (>=4096 B) ELF & PE binaries MUST fail verification (no silent false negative)
            stub_lin = base / "stub-lin"
            stub_lin.mkdir()
            (stub_lin / "strata-poly").write_bytes(_make_elf64(62))
            (stub_lin / "strata-poly").chmod(0o755)
            base_lin = pb.build_polystrata_bundle(
                "linux-x86_64", stub_lin, base / "base-lin", REPO_ROOT, version="0.2.20", skip_python=True,
            )
            corrupt_elf = _make_elf64(62) + (b"\x00" * 8192)  # >= 4096B with e_shnum == 0 -> corrupt real-size ELF
            corrupt_tar = base / "corrupt-elf.tar.gz"

            def _put_corrupt_elf(tf_in, tf_out):
                for m in tf_in.getmembers():
                    if m.name.endswith("/engine/strata-poly"):
                        ti = tarfile.TarInfo(name=m.name)
                        ti.mode = 0o755
                        ti.size = len(corrupt_elf)
                        tf_out.addfile(ti, io.BytesIO(corrupt_elf))
                    else:
                        tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)

            _rewrite_tar_gz(Path(base_lin["archive"]), corrupt_tar, _put_corrupt_elf)
            ok_ce, errs_ce, _ = pb.verify_polystrata_bundle(
                corrupt_tar, REPO_ROOT, platform="linux-x86_64", require_python=False,
            )
            self.assertFalse(ok_ce)
            self.assertTrue(any("failed to parse binary imports" in e for e in errs_ce), errs_ce)

            stub_win = base / "stub-win"
            stub_win.mkdir()
            (stub_win / "strata-poly.exe").write_bytes(_make_pe64())
            base_win = pb.build_polystrata_bundle(
                "windows-x86_64", stub_win, base / "base-win", REPO_ROOT, version="0.2.20", skip_python=True,
            )
            corrupt_pe = bytearray(_make_pe64_with_imports(["KERNEL32.dll"]) + (b"\x00" * 8192))
            # Corrupt Import Table RVA (opt + 112 + 8 = 0x58 + 120 = 0xD0) to point outside all sections
            struct.pack_into("<II", corrupt_pe, 0x58 + 112 + 8, 0x77770000, 40)
            corrupt_zip = base / "corrupt-pe.zip"

            def _put_corrupt_pe(zf_in, zf_out):
                for zi in zf_in.infolist():
                    if zi.filename.endswith("/engine/strata-poly.exe"):
                        zf_out.writestr(zi, bytes(corrupt_pe))
                    else:
                        zf_out.writestr(zi, zf_in.read(zi))

            _rewrite_zip(Path(base_win["archive"]), corrupt_zip, _put_corrupt_pe)
            ok_cp, errs_cp, _ = pb.verify_polystrata_bundle(
                corrupt_zip, REPO_ROOT, platform="windows-x86_64", require_python=False,
            )
            self.assertFalse(ok_cp)
            self.assertTrue(any("failed to parse binary imports" in e for e in errs_cp), errs_cp)

            # 3. [HIGH #3] PE with malformed delay-load RVA MUST still preserve main Import Table (cublas64_13.dll)
            pe_bad_delay = bytearray(_make_pe64_with_imports(["KERNEL32.dll", "cublas64_13.dll"]))
            struct.pack_into("<II", pe_bad_delay, 0x58 + 112 + 13 * 8, 0x88880000, 32)
            delay_pe_path = base / "bad-delay.exe"
            delay_pe_path.write_bytes(bytes(pe_bad_delay))
            kind, imps = pb._read_binary_imports_seek(delay_pe_path)
            self.assertEqual(kind, "pe")
            self.assertIn("cublas64_13.dll", imps)

            # 4. [MEDIUM #5] Version-keyed wheel cache ignores stale/corrupt wheels and atomically publishes via temp sibling
            py_cache = base / "py-cache"
            cache_dir = py_cache / "cuda13-wheels" / pb._cuda13_wheel_cache_tag() / "windows-x86_64"
            cache_dir.mkdir(parents=True)
            # Stale wrong-version wheel + truncated corrupt wheel in cache MUST be ignored
            (cache_dir / "nvidia_cublas-12.9.1.4-py3-none-win_amd64.whl").write_bytes(b"not-a-valid-13-wheel")
            (cache_dir / "nvidia_cublas-13.0.2.14-py3-none-win_amd64.whl").write_bytes(b"corrupt-truncated-zip")

            good_win_whl = base / "nvidia_cublas-13.0.2.14-py3-none-win_amd64.whl"
            with zipfile.ZipFile(good_win_whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("nvidia/cu13/bin/x86_64/cublas64_13.dll", _make_pe64_with_imports(["KERNEL32.dll"]))
                zf.writestr("nvidia/cu13/bin/x86_64/cublasLt64_13.dll", _make_pe64_with_imports(["KERNEL32.dll"]))

            win_eng_c = base / "win-eng-cache"
            win_eng_c.mkdir()
            (win_eng_c / "strata-poly.exe").write_bytes(_make_pe64_with_imports(["KERNEL32.dll", "cublas64_13.dll"]))

            dl_targets: list[Path] = []
            orig_run = pb.subprocess.run

            def _fake_atomic_dl(cmd, *args, **kwargs):
                if "pip" in cmd and "download" in cmd:
                    dest = Path(cmd[cmd.index("-d") + 1])
                    dl_targets.append(dest)
                    shutil.copy2(good_win_whl, dest / good_win_whl.name)
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
                return orig_run(cmd, *args, **kwargs)

            with mock.patch.object(pb.subprocess, "run", side_effect=_fake_atomic_dl):
                res_c = pb.build_polystrata_bundle(
                    "windows-x86_64", win_eng_c, base / "out-cache", REPO_ROOT,
                    version="0.2.20", skip_python=True, python_cache=py_cache,
                    fetch_cuda_wheels=True, commit="deadbeef",
                )
            ok_c, errs_c, _ = pb.verify_polystrata_bundle(Path(res_c["archive"]), REPO_ROOT, require_python=False)
            self.assertTrue(ok_c, errs_c)
            self.assertEqual(len(dl_targets), 1)
            self.assertTrue(dl_targets[0].name.startswith(".dl-cuda13-"))
            self.assertFalse(dl_targets[0].exists(), "temp download sibling dir must be cleaned up")
            self.assertTrue(zipfile.is_zipfile(cache_dir / good_win_whl.name))

            # 5. [MEDIUM #6] _bundle_missing_engine_libs caches parsed imports by (rel, size, mtime_ns)
            lin_cache_eng = base / "lin-cache-eng"
            lin_cache_eng.mkdir()
            (lin_cache_eng / "strata-poly").write_bytes(_make_elf64_with_needed(62, ["libc.so.6", "libcublas.so.13"]))
            (lin_cache_eng / "strata-poly").chmod(0o755)
            lin_lib_dir = base / "lin-libs-once"
            lin_lib_dir.mkdir()
            (lin_lib_dir / "libcublas.so.13").write_bytes(_make_elf64_with_needed(62, ["libc.so.6"]))

            scan_calls: list[str] = []
            orig_seek = pb._read_binary_imports_seek

            def _counting_seek(path: Path, label: str | None = None):
                if label and label.startswith("engine/strata-poly"):
                    scan_calls.append(label)
                return orig_seek(path, label)

            with mock.patch.object(pb, "_read_binary_imports_seek", side_effect=_counting_seek):
                stage_tmp = base / "stage-count"
                stage_tmp.mkdir()
                pb.stage_engine_dir(
                    lin_cache_eng, stage_tmp, "linux-x86_64", cuda_lib_dirs=[lin_lib_dir],
                )
            self.assertEqual(len(scan_calls), 1, f"engine/strata-poly should be parsed once across passes, got {scan_calls}")

    def test_amd_hip_strix_halo_bundles_manifest_and_fail_closed_rocm_deps(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-hip-bundles-") as td:
            base = Path(td)

            # 1. Linux Strix Halo (rdna3: gfx1100/1101/1102/1151) self-contained HIP bundle
            lin_eng = base / "lin-hip-rdna3"
            (lin_eng / "rocm" / "lib").mkdir(parents=True)
            (lin_eng / "tuning").mkdir(parents=True)
            (lin_eng / "kpack").mkdir(parents=True)
            (lin_eng / "strata-poly").write_bytes(
                _make_elf64_with_needed(62, ["libc.so.6", "libamdhip64.so.7"])
            )
            (lin_eng / "strata-poly").chmod(0o755)
            (lin_eng / "rocm" / "lib" / "libamdhip64.so.7").write_bytes(
                _make_elf64_with_needed(62, ["libc.so.6"])
            )
            (lin_eng / "tuning" / "gfx1151-hipblaslt-100401.txt").write_text("STRATA_HIPBLASLT_TUNING_V1\n", encoding="utf-8")
            (lin_eng / "kpack" / "blas_lib_gfx1151.kpack").write_bytes(b"kpack-1151")
            (lin_eng / "BUILD.json").write_text(
                json.dumps({"backend": "hip", "family": "rdna3", "archs": ["gfx1100", "gfx1151"], "lib_dirs": ["rocm/lib"]}),
                encoding="utf-8",
            )

            lin_out = base / "dist"
            r_lin = pb.build_polystrata_bundle(
                "linux-x86_64-hip-rdna3", lin_eng, lin_out, REPO_ROOT,
                version="0.2.20", skip_python=True, write_manifest=False, commit="deadbeef",
            )
            lin_arc = Path(r_lin["archive"])
            self.assertEqual(lin_arc.name, "polystrata-linux-x86_64-hip-rdna3.tar.gz")
            ok_l, errs_l, info_l = pb.verify_polystrata_bundle(lin_arc, REPO_ROOT, require_python=False)
            self.assertTrue(ok_l, errs_l)
            self.assertEqual(info_l["platform"], "linux-x86_64-hip-rdna3")
            self.assertEqual(info_l["build_json"]["backend"], "hip")
            self.assertEqual(info_l["build_json"]["hip_family"], "rdna3")
            self.assertIn("engine/rocm/lib/libamdhip64.so.7", info_l["build_json"]["engine_files"])
            self.assertIn("engine/kpack/blas_lib_gfx1151.kpack", info_l["build_json"]["engine_files"])

            # 2. Windows Strix Halo (rdna3) self-contained HIP bundle
            win_eng = base / "win-hip-rdna3"
            (win_eng / "rocm" / "bin").mkdir(parents=True)
            (win_eng / "strata-poly.exe").write_bytes(
                _make_pe64_with_imports(["KERNEL32.dll", "amdhip64_7.dll"])
            )
            (win_eng / "rocm" / "bin" / "amdhip64_7.dll").write_bytes(_make_pe64_with_imports(["KERNEL32.dll"]))
            (win_eng / "BUILD.json").write_text(
                json.dumps({"backend": "hip", "family": "rdna3", "archs": ["gfx1100", "gfx1151"], "lib_dirs": ["rocm/bin"]}),
                encoding="utf-8",
            )

            r_win = pb.build_polystrata_bundle(
                "windows-x86_64-hip-rdna3", win_eng, lin_out, REPO_ROOT,
                version="0.2.20", skip_python=True, write_manifest=False, commit="deadbeef",
            )
            win_arc = Path(r_win["archive"])
            self.assertEqual(win_arc.name, "polystrata-windows-x86_64-hip-rdna3.zip")
            ok_w, errs_w, info_w = pb.verify_polystrata_bundle(win_arc, REPO_ROOT, require_python=False)
            self.assertTrue(ok_w, errs_w)
            self.assertEqual(info_w["platform"], "windows-x86_64-hip-rdna3")
            self.assertEqual(info_w["build_json"]["backend"], "hip")
            self.assertEqual(info_w["build_json"]["hip_family"], "rdna3")
            self.assertIn("engine/rocm/bin/amdhip64_7.dll", info_w["build_json"]["engine_files"])

            # 3. Missing ROCm runtime library in HIP bundle fails closed with ROCm hint (never tries CUDA wheels)
            bad_hip_eng = base / "bad-hip"
            bad_hip_eng.mkdir()
            (bad_hip_eng / "strata-poly").write_bytes(
                _make_elf64_with_needed(62, ["libc.so.6", "libamdhip64.so.7"])
            )
            (bad_hip_eng / "strata-poly").chmod(0o755)
            with self.assertRaises(ValueError) as ctx_bad:
                pb.build_polystrata_bundle(
                    "linux-x86_64-hip-rdna3", bad_hip_eng, base / "bad-out", REPO_ROOT,
                    version="0.2.20", skip_python=True,
                )
            self.assertIn("libamdhip64.so.7", str(ctx_bad.exception))
            self.assertIn("ROCm", str(ctx_bad.exception))

            # 4. Unified manifest accepts optional HIP bundles alongside core platforms deterministically
            manifest_res = gen_manifest.generate_manifests(lin_out, version="0.2.20", repo_root=REPO_ROOT)
            self.assertEqual(
                manifest_res["platforms"],
                ["linux-x86_64-hip-rdna3", "windows-x86_64-hip-rdna3"],
            )
            m_lines = Path(manifest_res["manifest_file"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(m_lines), 2)
            self.assertTrue(m_lines[0].startswith("linux-x86_64-hip-rdna3 0.2.20 polystrata-linux-x86_64-hip-rdna3.tar.gz "))
            self.assertTrue(m_lines[1].startswith("windows-x86_64-hip-rdna3 0.2.20 polystrata-windows-x86_64-hip-rdna3.zip "))

    def test_amd_hip_installer_hybrid_igpu_dgpu_priority(self) -> None:
        # Verify both polystrata-install.sh and polystrata-install.ps1 prioritize discrete Radeon
        # over integrated GPU (rdna4 > rdna3 [incl. Strix Halo] > rdna2 > rdna1 > igpu) and skip
        # HIP auto-selection whenever an NVIDIA GPU is present.
        sh_text = INSTALL_SH.read_text(encoding="utf-8")
        ps1_text = INSTALL_PS1.read_text(encoding="utf-8")
        self.assertIn("hip_family_rank()", sh_text)
        self.assertIn("$rankMap = @{ 'rdna4' = 5; 'rdna3' = 4; 'rdna2' = 3; 'rdna1' = 2; 'igpu' = 1 }", ps1_text)

        if os.name == "nt":
            pwsh = shutil.which("powershell") or shutil.which("pwsh")
            if pwsh:
                # Extract Detect-WindowsHipFamily directly from polystrata-install.ps1 and exercise hybrid combos.
                m = re.search(r"(function Detect-WindowsHipFamily\(\[object\[\]\]\$videoCards\)\s*\{.*?\n\})", ps1_text, re.DOTALL)
                self.assertIsNotNone(m, "Detect-WindowsHipFamily function not found in polystrata-install.ps1")
                fn_src = m.group(1)
                ps_probe = (
                    fn_src + "\n"
                    "$cases = @(\n"
                    "  @(@([pscustomobject]@{Name='AMD Radeon 780M Graphics';PNPDeviceID='PCI\\VEN_1002&DEV_15BF'}, [pscustomobject]@{Name='AMD Radeon RX 9070 XT';PNPDeviceID='PCI\\VEN_1002&DEV_7550'}), 'rdna4'),\n"
                    "  @(@([pscustomobject]@{Name='AMD Radeon 890M Graphics';PNPDeviceID='PCI\\VEN_1002&DEV_150E'}, [pscustomobject]@{Name='AMD Radeon RX 6800';PNPDeviceID='PCI\\VEN_1002&DEV_73BF'}), 'rdna2'),\n"
                    "  @(@([pscustomobject]@{Name='AMD Radeon(TM) 8060S Graphics';PNPDeviceID='PCI\\VEN_1002&DEV_1586'}), 'rdna3'),\n"
                    "  @(@([pscustomobject]@{Name='AMD Radeon 890M Graphics';PNPDeviceID='PCI\\VEN_1002&DEV_150E'}), 'igpu'),\n"
                    "  @(@([pscustomobject]@{Name='AMD Radeon 780M Graphics';PNPDeviceID='PCI\\VEN_1002&DEV_15BF'}, [pscustomobject]@{Name='NVIDIA GeForce RTX 4090';PNPDeviceID='PCI\\VEN_10DE&DEV_2684'}), '')\n"
                    ")\n"
                    "foreach ($tc in $cases) {\n"
                    "  $got = Detect-WindowsHipFamily $tc[0]\n"
                    "  if ($got -ne $tc[1]) { Write-Error \"Expected '$($tc[1])' got '$got'\"; exit 1 }\n"
                    "}\n"
                    "Write-Output 'PS1_HYBRID_OK'\n"
                )
                r = subprocess.run([pwsh, "-NoProfile", "-Command", ps_probe], capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("PS1_HYBRID_OK", r.stdout)
        else:
            # On POSIX, exercise detect_linux_hip_family() with mocked KFD sysfs nodes and rocminfo/lspci binaries.
            m = re.search(r"(hip_family_rank\(\)\s*\{.*?\n\}\n\ndetect_linux_hip_family\(\)\s*\{.*?\n\})", sh_text, re.DOTALL)
            self.assertIsNotNone(m, "detect_linux_hip_family function not found in polystrata-install.sh")
            raw_fn_src = m.group(1)
            with tempfile.TemporaryDirectory(prefix="ps-hip-sh-") as td:
                fake_bin = Path(td) / "bin"
                fake_bin.mkdir()
                def _run_sh(rocminfo_out: str = "", lspci_out: str = "", nvidia_out: str = "",
                            kfd_vers: tuple[int, ...] = ()) -> str:
                    kfd_root = Path(td) / "kfd"
                    if kfd_root.exists():
                        shutil.rmtree(kfd_root)
                    kfd_glob = "/nonexistent/kfd/*"
                    if kfd_vers:
                        for idx, ver in enumerate(kfd_vers):
                            nd = kfd_root / f"node{idx}"
                            nd.mkdir(parents=True)
                            (nd / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {ver}\n", encoding="utf-8")
                        kfd_glob = f"{kfd_root}/*/properties"
                    fn_src = raw_fn_src.replace("/sys/class/kfd/kfd/topology/nodes/*/properties", kfd_glob)
                    def _write_stub(name: str, out_text: str) -> None:
                        p = fake_bin / name
                        if out_text:
                            p.write_text(f"#!/bin/sh\ncat <<'EOF'\n{out_text}\nEOF\n", encoding="utf-8")
                        else:
                            p.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                        p.chmod(0o755)
                    _write_stub("rocminfo", rocminfo_out)
                    _write_stub("lspci", lspci_out)
                    _write_stub("nvidia-smi", nvidia_out)
                    script = f"set -eu\n{fn_src}\ndetect_linux_hip_family\n"
                    r = subprocess.run(
                        ["sh", "-c", script],
                        capture_output=True, text=True,
                        env={"PATH": f"{fake_bin}:/usr/bin:/bin"},
                        timeout=15,
                    )
                    self.assertEqual(r.returncode, 0, r.stderr)
                    return r.stdout.strip()

                # Hybrid KFD sysfs nodes: iGPU (110003) + discrete RDNA4 (120001) -> rdna4; Strix Halo (110501) -> rdna3
                self.assertEqual(_run_sh(kfd_vers=(110003, 120001)), "rdna4")
                self.assertEqual(_run_sh(kfd_vers=(110500, 100301)), "rdna2")
                self.assertEqual(_run_sh(kfd_vers=(110501,)), "rdna3")
                self.assertEqual(_run_sh(kfd_vers=(110003, 120001), nvidia_out="NVIDIA GeForce RTX 4090"), "")
                # Hybrid iGPU first + dGPU second in rocminfo -> must pick rdna4 / rdna2, never igpu
                self.assertEqual(_run_sh(rocminfo_out="  Name: gfx1103\n  Name: gfx1201"), "rdna4")
                self.assertEqual(_run_sh(rocminfo_out="  Name: gfx1150\n  Name: gfx1031"), "rdna2")
                self.assertEqual(_run_sh(rocminfo_out="  Name: gfx1151"), "rdna3")
                self.assertEqual(_run_sh(rocminfo_out="  Name: gfx1150"), "igpu")
                # Hybrid lspci fallback: 780M + RX 6800 -> rdna2; Strix Halo -> rdna3; NVIDIA present -> empty
                self.assertEqual(
                    _run_sh(lspci_out="00:02.0 VGA compatible controller: AMD Radeon 780M [1002:15bf]\n03:00.0 VGA compatible controller: AMD Radeon RX 6800 [1002:73bf]"),
                    "rdna2",
                )
                self.assertEqual(
                    _run_sh(lspci_out="c1:00.0 Display controller: AMD Strix Halo [1002:1586]"),
                    "rdna3",
                )
                self.assertEqual(_run_sh(rocminfo_out="  Name: gfx1151", nvidia_out="NVIDIA GeForce RTX 4090"), "")


class OptionalStrataOmniBundleTests(unittest.TestCase):
    """Verify optional strata-omni[.exe] bundling, strict verification, and Linux artifact verifier."""

    def test_linux_and_windows_bundles_stage_and_verify_optional_omni(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-omni-bundles-") as td:
            base = Path(td)

            # 1. Linux x86_64 and aarch64 with valid strata-omni ELF
            for plat, machine in (("linux-x86_64", 62), ("linux-aarch64", 183)):
                with self.subTest(plat=plat):
                    eng = base / f"eng-{plat}"
                    eng.mkdir()
                    (eng / "strata-poly").write_bytes(_make_elf64(machine))
                    (eng / "strata-poly").chmod(0o755)
                    (eng / "strata-vision").write_bytes(_make_elf64(machine))
                    (eng / "strata-vision").chmod(0o755)
                    (eng / "strata-omni").write_bytes(_make_elf64(machine))
                    (eng / "strata-omni").chmod(0o755)

                    res = pb.build_polystrata_bundle(
                        plat, eng, base / f"out-{plat}", REPO_ROOT, version="0.2.20", skip_python=True,
                    )
                    arc = Path(res["archive"])
                    ok, errs, info = pb.verify_polystrata_bundle(arc, REPO_ROOT, platform=plat, require_python=False)
                    self.assertTrue(ok, errs)
                    self.assertIn("engine/strata-omni", info["build_json"]["engine_files"])
                    with tarfile.open(arc, "r:gz") as tf:
                        mem = tf.getmember(f"polystrata-0.2.20-{plat}/engine/strata-omni")
                        self.assertTrue(mem.isfile())
                        self.assertEqual(mem.mode, 0o755)

            # 2. Tampering: Linux strata-omni missing +x or wrong binary magic fails verification
            lin_arc = base / "out-linux-x86_64" / "polystrata-linux-x86_64.tar.gz"
            no_exec_tar = base / "omni-no-exec.tar.gz"

            def _strip_omni_exec(tf_in, tf_out):
                for m in tf_in.getmembers():
                    if m.name.endswith("/engine/strata-omni"):
                        m.mode = 0o644
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)

            _rewrite_tar_gz(lin_arc, no_exec_tar, _strip_omni_exec)
            ok_nx, errs_nx, _ = pb.verify_polystrata_bundle(
                no_exec_tar, REPO_ROOT, platform="linux-x86_64", require_python=False,
            )
            self.assertFalse(ok_nx)
            self.assertTrue(any("engine/strata-omni" in e and "+x" in e for e in errs_nx), errs_nx)

            bad_fmt_tar = base / "omni-bad-fmt.tar.gz"

            def _swap_omni_pe(tf_in, tf_out):
                for m in tf_in.getmembers():
                    if m.name.endswith("/engine/strata-omni"):
                        pe = _make_pe64()
                        ti = tarfile.TarInfo(name=m.name)
                        ti.mode = 0o755
                        ti.size = len(pe)
                        tf_out.addfile(ti, io.BytesIO(pe))
                    else:
                        tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)

            _rewrite_tar_gz(lin_arc, bad_fmt_tar, _swap_omni_pe)
            ok_bf, errs_bf, _ = pb.verify_polystrata_bundle(
                bad_fmt_tar, REPO_ROOT, platform="linux-x86_64", require_python=False,
            )
            self.assertFalse(ok_bf)
            self.assertTrue(any("engine/strata-omni" in e and "PE/MZ" in e for e in errs_bf), errs_bf)

            # 3. Windows x86_64 with valid strata-omni.exe PE64
            win_eng = base / "eng-win"
            win_eng.mkdir()
            (win_eng / "strata-poly.exe").write_bytes(_make_pe64())
            (win_eng / "strata-vision.exe").write_bytes(_make_pe64())
            (win_eng / "strata-omni.exe").write_bytes(_make_pe64())

            win_res = pb.build_polystrata_bundle(
                "windows-x86_64", win_eng, base / "out-win", REPO_ROOT, version="0.2.20", skip_python=True,
            )
            win_arc = Path(win_res["archive"])
            ok_w, errs_w, info_w = pb.verify_polystrata_bundle(
                win_arc, REPO_ROOT, platform="windows-x86_64", require_python=False,
            )
            self.assertTrue(ok_w, errs_w)
            self.assertIn("engine/strata-omni.exe", info_w["build_json"]["engine_files"])
            with zipfile.ZipFile(win_arc, "r") as zf:
                self.assertIn("polystrata-0.2.20-windows-x86_64/engine/strata-omni.exe", zf.namelist())

            # 4. Tampering: Windows strata-omni.exe with ELF magic rejected by verifier
            bad_win_zip = base / "win-omni-elf.zip"

            def _swap_win_omni_elf(zf_in, zf_out):
                for zi in zf_in.infolist():
                    if zi.filename.endswith("/engine/strata-omni.exe"):
                        zf_out.writestr(zi, _make_elf64(62))
                    else:
                        zf_out.writestr(zi, zf_in.read(zi))

            _rewrite_zip(win_arc, bad_win_zip, _swap_win_omni_elf)
            ok_bw, errs_bw, _ = pb.verify_polystrata_bundle(
                bad_win_zip, REPO_ROOT, platform="windows-x86_64", require_python=False,
            )
            self.assertFalse(ok_bw)
            self.assertTrue(any("engine/strata-omni.exe" in e and "Linux ELF" in e for e in errs_bw), errs_bw)

            # 5. package_engine.wanted accepts strata-omni and strata-omni.exe
            import package_engine as pe  # noqa: PLC0415

            self.assertTrue(pe.wanted(Path("strata-omni")))
            self.assertTrue(pe.wanted(Path("strata-omni.exe")))

    def test_verify_poly_linux_artifact_sh_with_and_without_omni(self) -> None:
        bash = shutil.which("bash")
        if bash is None or os.name == "nt":
            self.skipTest("bash required to test verify_poly_linux_artifact.sh")
        verify_sh = PACKAGING_DIR / "verify_poly_linux_artifact.sh"

        with tempfile.TemporaryDirectory(prefix="ps-vlin-omni-") as td:
            base = Path(td)
            tools = base / "fake-tools"
            tools.mkdir()

            cuobjdump_log = base / "cuobjdump.log"
            fake_cuobj = tools / "cuobjdump"
            fake_cuobj.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "%s %s\\n" "$1" "$(basename "$2")" >> "{cuobjdump_log}"\n'
                'if [ "$1" = "--list-elf" ]; then\n'
                '  printf "ELF file 1: sm_75\\nELF file 2: sm_80\\nELF file 3: sm_86\\nELF file 4: sm_89\\nELF file 5: sm_120\\n"\n'
                'fi\n',
                encoding="utf-8",
            )
            fake_cuobj.chmod(0o755)

            fake_readelf = tools / "readelf"
            fake_readelf.write_text(
                "#!/usr/bin/env bash\n"
                'mode="$1"; bin="$(basename "$2")"\n'
                'if [ "$mode" = "-h" ]; then echo "ELF Header"; exit 0; fi\n'
                'if [ "$mode" = "-V" ]; then echo "GLIBC_2.34 GLIBCXX_3.4.30"; exit 0; fi\n'
                'if [ "$mode" = "-d" ]; then\n'
                '  echo " 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]"\n'
                '  if [ "$bin" != "strata-omni" ] || [ "${FAKE_OMNI_CUDA:-0}" = "1" ]; then\n'
                '    echo " 0x0000000000000001 (NEEDED) Shared library: [libcublas.so.13]"\n'
                "    echo ' 0x000000000000001d (RUNPATH) Library runpath: [$ORIGIN]'\n"
                '  fi\n'
                '  exit 0\n'
                'fi\n',
                encoding="utf-8",
            )
            fake_readelf.chmod(0o755)

            fake_ldd = tools / "ldd"
            fake_ldd.write_text("#!/usr/bin/env bash\necho '\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6'\n", encoding="utf-8")
            fake_ldd.chmod(0o755)

            for case_name, with_omni, omni_cuda in (
                ("without_omni", False, False),
                ("with_cpu_omni", True, False),
                ("with_cuda_omni", True, True),
            ):
                with self.subTest(case=case_name):
                    cuobjdump_log.write_text("", encoding="utf-8")
                    stage = base / f"stage-{case_name}"
                    stage.mkdir()
                    for bname in ("strata-poly", "strata-vision", *(["strata-omni"] if with_omni else [])):
                        bp = stage / bname
                        bp.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                        bp.chmod(0o755)

                    meta = {
                        "source": "release",
                        "version": "0.1.66",
                        "archs": [75, 80, 86, 89, 120],
                        "cuda": "13.0",
                        "toolkit": 13,
                        "src": "0123456789abcdef",
                        "engine_source_hash": "0123456789abcdef",
                        "vision": "gpu",
                        "vision_src": "fedcba9876543210",
                        "vision_source_hash": "fedcba9876543210",
                        "platform": "linux-x64",
                        "commit": "a" * 40,
                        "polystrata": "v0.2.20-poly.17",
                    }
                    if with_omni:
                        meta["omni_src"] = "abcdef0123456789"
                        meta["omni_source_hash"] = "abcdef0123456789"
                    (stage / "BUILD.json").write_text(json.dumps(meta), encoding="utf-8")

                    arc = base / f"strata-poly-linux-x64-cuda13-{case_name}.tar.gz"
                    with tarfile.open(arc, "w:gz") as tf:
                        for p in sorted(stage.iterdir()):
                            tf.add(p, arcname=p.name)

                    att = base / f"att-{case_name}.json"
                    env = {
                        **os.environ,
                        "CUOBJDUMP": str(fake_cuobj),
                        "READELF": str(fake_readelf),
                        "LDD": str(fake_ldd),
                        "PYTHON3": sys.executable,
                        "RUN_SMOKE": "1",
                        "CUDA_STUB_LIB": "",
                        "FAKE_OMNI_CUDA": "1" if omni_cuda else "0",
                    }
                    cp = subprocess.run(
                        [bash, str(verify_sh), str(stage), str(arc), "--emit-attestation", str(att)],
                        capture_output=True, text=True, env=env,
                    )
                    self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
                    cp_ver = subprocess.run(
                        [bash, str(verify_sh), str(stage), str(arc), "--verify-attestation", str(att)],
                        capture_output=True, text=True, env=env,
                    )
                    self.assertEqual(cp_ver.returncode, 0, cp_ver.stdout + cp_ver.stderr)

                    att_doc = json.loads(att.read_text(encoding="utf-8"))
                    cuobj_seen = cuobjdump_log.read_text(encoding="utf-8")
                    if with_omni:
                        self.assertEqual(att_doc["linux_elf"]["binaries"], ["strata-omni", "strata-poly", "strata-vision"])
                        self.assertIn("strata-omni --version rc=0", cp.stdout)
                        if omni_cuda:
                            self.assertIn("strata-omni", cuobj_seen)
                        else:
                            # CPU-only strata-omni must NOT invoke cuobjdump
                            self.assertNotIn("strata-omni", cuobj_seen)
                    else:
                        self.assertEqual(att_doc["linux_elf"]["binaries"], ["strata-poly", "strata-vision"])

            # Negative cases: dangling strata-omni symlink + BUILD.json omni_src <-> binary mismatch
            base_meta = {
                "source": "release",
                "version": "0.1.66",
                "archs": [75, 80, 86, 89, 120],
                "cuda": "13.0",
                "toolkit": 13,
                "src": "0123456789abcdef",
                "engine_source_hash": "0123456789abcdef",
                "vision": "gpu",
                "vision_src": "fedcba9876543210",
                "vision_source_hash": "fedcba9876543210",
                "platform": "linux-x64",
                "commit": "a" * 40,
                "polystrata": "v0.2.20-poly.17",
            }
            neg_env = {
                **os.environ,
                "CUOBJDUMP": str(fake_cuobj),
                "READELF": str(fake_readelf),
                "LDD": str(fake_ldd),
                "PYTHON3": sys.executable,
                "RUN_SMOKE": "0",
                "CUDA_STUB_LIB": "",
            }

            with self.subTest(case="dangling_omni_symlink"):
                stage_dang = base / "stage-dangling-omni"
                stage_dang.mkdir()
                for bname in ("strata-poly", "strata-vision"):
                    bp = stage_dang / bname
                    bp.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                    bp.chmod(0o755)
                os.symlink("/nonexistent/strata-omni-target", stage_dang / "strata-omni")
                (stage_dang / "BUILD.json").write_text(json.dumps(base_meta), encoding="utf-8")
                cp_d = subprocess.run([bash, str(verify_sh), str(stage_dang)], capture_output=True, text=True, env=neg_env)
                self.assertNotEqual(cp_d.returncode, 0)
                self.assertIn("missing or non-executable binary", cp_d.stderr)
                self.assertIn("strata-omni", cp_d.stderr)

            with self.subTest(case="omni_present_without_omni_src"):
                stage_no_meta = base / "stage-omni-no-meta"
                stage_no_meta.mkdir()
                for bname in ("strata-poly", "strata-vision", "strata-omni"):
                    bp = stage_no_meta / bname
                    bp.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                    bp.chmod(0o755)
                (stage_no_meta / "BUILD.json").write_text(json.dumps(base_meta), encoding="utf-8")
                cp_nm = subprocess.run([bash, str(verify_sh), str(stage_no_meta)], capture_output=True, text=True, env=neg_env)
                self.assertNotEqual(cp_nm.returncode, 0)
                self.assertIn("BUILD.json is missing omni_src", cp_nm.stderr)

            with self.subTest(case="omni_src_present_without_binary"):
                stage_no_bin = base / "stage-omni-no-bin"
                stage_no_bin.mkdir()
                for bname in ("strata-poly", "strata-vision"):
                    bp = stage_no_bin / bname
                    bp.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                    bp.chmod(0o755)
                meta_extra = {**base_meta, "omni_src": "abcdef0123456789", "omni_source_hash": "abcdef0123456789"}
                (stage_no_bin / "BUILD.json").write_text(json.dumps(meta_extra), encoding="utf-8")
                cp_nb = subprocess.run([bash, str(verify_sh), str(stage_no_bin)], capture_output=True, text=True, env=neg_env)
                self.assertNotEqual(cp_nb.returncode, 0)
                self.assertIn("strata-omni is missing from stage dir", cp_nb.stderr)


if __name__ == "__main__":
    unittest.main()
