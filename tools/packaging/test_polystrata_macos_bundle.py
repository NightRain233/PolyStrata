"""Unit tests for tools/packaging/mac/package_polystrata_macos.py and sign_polystrata_macos.py."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAC_DIR = REPO_ROOT / "tools" / "packaging" / "mac"
sys.path.insert(0, str(MAC_DIR))

import package_polystrata_macos as pkg  # noqa: E402
import sign_polystrata_macos as signer  # noqa: E402


def _make_thin_macho(
    *,
    signed: bool = False,
    adhoc: bool = False,
    hardened_runtime: bool = True,
    cms_payload: bytes = b"FAKE-CMS-CERTIFICATE-SIGNATURE",
    filetype: int = 2,
) -> bytes:
    """Build a minimal 64-bit little-endian Mach-O binary, optionally with LC_CODE_SIGNATURE."""
    if not signed:
        # 32-byte mach_header_64 with ncmds=0
        return signer.THIN_64_MAGIC + struct.pack("<IIIIIII", 0x0100000C, 0, filetype, 0, 0, 0, 0)

    flags = 0
    if adhoc:
        flags |= signer.CS_ADHOC
    if hardened_runtime:
        flags |= signer.CS_RUNTIME

    # CodeDirectory blob: magic (4) + length (4) + version (4) + flags (4)
    cd_blob = struct.pack(">IIII", 0xFADE0C02, 16, 0x20400, flags)
    # CMS signature blob: magic (4) + length (4) + payload
    cms_blob = struct.pack(">II", 0xFADE0B01, 8 + len(cms_payload)) + cms_payload

    # Embedded signature SuperBlob: header (12) + 2 index entries (16) = 28 bytes
    cd_off = 28
    cms_off = cd_off + len(cd_blob)
    total_len = cms_off + len(cms_blob)
    superblob = (
        struct.pack(">III", signer.CSMAGIC_EMBEDDED_SIGNATURE, total_len, 2)
        + struct.pack(">II", signer.CSSLOT_CODEDIRECTORY, cd_off)
        + struct.pack(">II", signer.CSSLOT_SIGNATURESLOT, cms_off)
        + cd_blob
        + cms_blob
    )

    # 32-byte mach_header_64 + 16-byte LC_CODE_SIGNATURE (linkedit_data_command) = 48 bytes
    sig_offset = 48
    header = signer.THIN_64_MAGIC + struct.pack("<IIIIIII", 0x0100000C, 0, filetype, 1, 16, 0, 0)
    lc = struct.pack("<IIII", signer.LC_CODE_SIGNATURE, 16, sig_offset, len(superblob))
    return header + lc + superblob


def _make_fat_macho(slices: list[bytes]) -> bytes:
    header = signer.FAT_MAGIC + struct.pack(">I", len(slices))
    offset = 8 + 20 * len(slices)
    table = bytearray()
    body = bytearray()
    for idx, sl in enumerate(slices):
        table += struct.pack(">IIIII", 0x0100000C + idx, 0, offset, len(sl), 0)
        body += sl
        offset += len(sl)
    return header + bytes(table) + bytes(body)


def _rewrite_tar_gz(src: Path, dst: Path, mutate) -> None:
    """Copy a tar.gz to dst while letting mutate(members_list, tf_in, tf_out) alter entries."""
    with tarfile.open(src, "r:gz") as tf_in, \
            dst.open("wb") as raw_out, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out, \
            tarfile.open(fileobj=gz_out, mode="w", format=tarfile.PAX_FORMAT) as tf_out:
        mutate(tf_in, tf_out)


class MachOSignatureParserTests(unittest.TestCase):
    def test_developer_id_signed_variants(self) -> None:
        self.assertFalse(signer.developer_id_signed(_make_thin_macho(signed=False)))
        self.assertFalse(signer.developer_id_signed(_make_thin_macho(signed=True, adhoc=True)))
        self.assertFalse(signer.developer_id_signed(_make_thin_macho(signed=True, hardened_runtime=False)))
        self.assertFalse(signer.developer_id_signed(_make_thin_macho(signed=True, cms_payload=b"")))
        self.assertTrue(signer.developer_id_signed(_make_thin_macho(signed=True)))

        valid_slice = _make_thin_macho(signed=True)
        unsigned_slice = _make_thin_macho(signed=False)
        self.assertTrue(signer.developer_id_signed(_make_fat_macho([valid_slice, valid_slice])))
        self.assertFalse(signer.developer_id_signed(_make_fat_macho([valid_slice, unsigned_slice])))

        # Java class file magic (0xCAFEBABE + major version 52) must not be treated as Mach-O
        self.assertFalse(signer.is_macho(b"\xca\xfe\xba\xbe\x00\x00\x00\x34" + b"\x00" * 32))
        self.assertFalse(signer.is_macho(b"#!/bin/sh\necho hi\n"))
        # MH_OBJECT (1) and MH_CORE (4) must be excluded from signable Mach-O binaries
        self.assertFalse(signer.is_macho(_make_thin_macho(signed=False, filetype=signer.MH_OBJECT)))
        self.assertFalse(signer.is_macho(_make_thin_macho(signed=False, filetype=signer.MH_CORE)))
        self.assertTrue(signer.is_macho(_make_thin_macho(signed=False, filetype=6)))  # MH_DYLIB


class MacosBundleAndSigningTests(unittest.TestCase):
    def _create_mock_inputs(self, base: Path) -> tuple[Path, Path]:
        eng_dir = base / "engine-bins"
        eng_dir.mkdir()
        for name in ("strata-poly", "strata-vision"):
            p = eng_dir / name
            p.write_bytes(_make_thin_macho(signed=False))
            p.chmod(0o755)

        py_dir = base / "mock-python"
        py_bin = py_dir / "bin"
        py_bin.mkdir(parents=True)
        py312 = py_bin / "python3.12"
        py312.write_bytes(_make_thin_macho(signed=False))
        py312.chmod(0o755)
        os.symlink("python3.12", py_bin / "python3")
        return eng_dir, py_dir

    def test_build_verify_and_real_cli_help_execution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-mac-pkg-") as td:
            base = Path(td)
            eng_dir, py_dir = self._create_mock_inputs(base)
            out_dir = base / "out"

            result = pkg.build_polystrata_macos_archive(
                eng_dir,
                out_dir,
                REPO_ROOT,
                version="0.2.20",
                python_dir=py_dir,
                skip_deps=True,
                commit="deadbeef",
            )
            archive = Path(result["archive"])
            self.assertTrue(archive.is_file())
            self.assertFalse(result["deps_installed"])
            sha_file = Path(result["sha256_file"])
            self.assertEqual(
                sha_file.read_text(encoding="utf-8").strip(),
                f"{result['sha256']}  {archive.name}",
            )
            manifest = Path(result["manifest_file"]).read_text(encoding="utf-8").strip()
            self.assertEqual(
                manifest,
                f"macos-arm64 0.2.20 {archive.name} {result['sha256']} {result['bytes']}",
            )

            ok, errs, info = pkg.verify_polystrata_macos_archive(archive, REPO_ROOT, require_python=True)
            self.assertTrue(ok, errs)
            self.assertEqual(errs, [])
            self.assertTrue(info["strata_quant_common_h_bundled"])
            self.assertGreater(info["metal_files_bundled"], 0)
            self.assertIn("highlight", info["build_json"]["terminal_tools"])

            # Extract archive and confirm BOTH shell --version AND real Python execution of `bin/polystrata --help`
            # (imports terminal/polystrata.py -> chat -> highlight -> serve.models -> strata_control.childenv)
            unpack = base / "unpacked"
            unpack.mkdir()
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall(unpack)
            bundle_root = unpack / "polystrata-0.2.20-macos-arm64"
            launcher = bundle_root / "bin" / "polystrata"
            ver = subprocess.run([str(launcher), "--version"], capture_output=True, text=True, check=True)
            self.assertEqual(ver.stdout.strip(), "PolyStrata 0.2.20")

            help_env = {**os.environ, "POLYSTRATA_PYTHON": sys.executable}
            help_env.pop("PYTHONPATH", None)
            help_res = subprocess.run(
                [str(launcher), "--help"],
                cwd=str(unpack),
                capture_output=True,
                text=True,
                env=help_env,
            )
            self.assertEqual(help_res.returncode, 0, help_res.stdout + help_res.stderr)
            self.assertNotIn("ModuleNotFoundError", help_res.stderr)
            self.assertIn("--list-models", help_res.stdout)

    def test_cross_platform_build_without_skip_deps_fails_clearly(self) -> None:
        if sys.platform == "darwin":
            self.skipTest("only tests cross-platform non-darwin guard")
        with tempfile.TemporaryDirectory(prefix="ps-mac-xplat-") as td:
            base = Path(td)
            eng_dir, py_dir = self._create_mock_inputs(base)
            with self.assertRaises(RuntimeError) as ctx:
                pkg.build_polystrata_macos_archive(
                    eng_dir, base / "out", REPO_ROOT, version="0.2.20", python_dir=py_dir, skip_deps=False,
                )
            self.assertIn("--skip-deps", str(ctx.exception))

    def test_skip_python_and_flat_modes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-mac-skip-") as td:
            base = Path(td)
            eng_dir, _ = self._create_mock_inputs(base)
            out_dir = base / "out"

            result = pkg.build_polystrata_macos_archive(
                eng_dir,
                out_dir,
                REPO_ROOT,
                version="0.2.20",
                skip_python=True,
                flat=True,
            )
            archive = Path(result["archive"])
            self.assertFalse(result["python_bundled"])

            ok_no_py, errs_no_py, _ = pkg.verify_polystrata_macos_archive(archive, REPO_ROOT, require_python=False)
            self.assertTrue(ok_no_py, errs_no_py)

            ok_req_py, errs_req_py, _ = pkg.verify_polystrata_macos_archive(archive, REPO_ROOT, require_python=True)
            self.assertFalse(ok_req_py)
            self.assertTrue(any("python/bin/python3" in e for e in errs_req_py), errs_req_py)

    def test_verifier_catches_all_tampering_cases(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-mac-neg-") as td:
            base = Path(td)
            eng_dir, py_dir = self._create_mock_inputs(base)
            out_dir = base / "out"
            result = pkg.build_polystrata_macos_archive(
                eng_dir, out_dir, REPO_ROOT, version="0.2.20", python_dir=py_dir, skip_deps=True,
            )
            good_arc = Path(result["archive"])

            # 1. Missing Metal shader
            missing_shader = base / "missing-shader.tar.gz"
            def _drop_metal(tf_in, tf_out):
                dropped = False
                for m in tf_in.getmembers():
                    if not dropped and m.name.endswith(".metal"):
                        dropped = True
                        continue
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
            _rewrite_tar_gz(good_arc, missing_shader, _drop_metal)
            ok, errs, _ = pkg.verify_polystrata_macos_archive(missing_shader, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("missing Metal shader" in e for e in errs), errs)

            # 2. Wrong strata-quant-common.h (forwarder)
            bad_qh = base / "bad-qh.tar.gz"
            def _replace_qh(tf_in, tf_out):
                for m in tf_in.getmembers():
                    if m.name.endswith("engine/metal/strata-quant-common.h"):
                        fwd = b'#include "../../include/strata/quant/strata-quant-common.h"\n'
                        m.size = len(fwd)
                        tf_out.addfile(m, io.BytesIO(fwd))
                    else:
                        tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
            _rewrite_tar_gz(good_arc, bad_qh, _replace_qh)
            ok, errs, _ = pkg.verify_polystrata_macos_archive(bad_qh, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("strata-quant-common.h" in e for e in errs), errs)

            # 3. AppleDouble entry
            bad_ad = base / "appledouble.tar.gz"
            def _add_ad(tf_in, tf_out):
                for m in tf_in.getmembers():
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
                ti = tarfile.TarInfo(name="polystrata-0.2.20-macos-arm64/engine/metal/._qwen4.metal")
                ti.size = 4
                tf_out.addfile(ti, io.BytesIO(b"junk"))
            _rewrite_tar_gz(good_arc, bad_ad, _add_ad)
            ok, errs, _ = pkg.verify_polystrata_macos_archive(bad_ad, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("AppleDouble" in e for e in errs), errs)

            # 4. Path traversal entry
            bad_trav = base / "traversal.tar.gz"
            def _add_trav(tf_in, tf_out):
                for m in tf_in.getmembers():
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
                ti = tarfile.TarInfo(name="../escape.txt")
                ti.size = 4
                tf_out.addfile(ti, io.BytesIO(b"evil"))
            _rewrite_tar_gz(good_arc, bad_trav, _add_trav)
            ok, errs, _ = pkg.verify_polystrata_macos_archive(bad_trav, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("path traversal" in e for e in errs), errs)

            # 5. Hardlink & escaping symlink
            bad_links = base / "bad-links.tar.gz"
            def _add_links(tf_in, tf_out):
                for m in tf_in.getmembers():
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
                hl = tarfile.TarInfo(name="polystrata-0.2.20-macos-arm64/bin/hardlink")
                hl.type = tarfile.LNKTYPE
                hl.linkname = "polystrata-0.2.20-macos-arm64/bin/polystrata"
                tf_out.addfile(hl)
                sl = tarfile.TarInfo(name="polystrata-0.2.20-macos-arm64/bin/escape")
                sl.type = tarfile.SYMTYPE
                sl.linkname = "../../../etc/passwd"
                tf_out.addfile(sl)
            _rewrite_tar_gz(good_arc, bad_links, _add_links)
            ok, errs, _ = pkg.verify_polystrata_macos_archive(bad_links, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("hardlink" in e for e in errs), errs)
            self.assertTrue(any("escaping symlink" in e for e in errs), errs)

    def test_sign_dry_run_callback_and_mock_rcodesign_cli(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-mac-sign-") as td:
            base = Path(td)
            eng_dir, py_dir = self._create_mock_inputs(base)
            out_dir = base / "out"
            result = pkg.build_polystrata_macos_archive(
                eng_dir, out_dir, REPO_ROOT, version="0.2.20", python_dir=py_dir, skip_deps=True,
            )
            archive = Path(result["archive"])
            orig_sha = result["sha256"]

            # 1. --dry-run CLI identifies all 3 unsigned Mach-O binaries without modifying archive
            dry = subprocess.run(
                [sys.executable, str(MAC_DIR / "sign_polystrata_macos.py"), str(archive), "--dry-run"],
                capture_output=True, text=True, check=True,
            )
            dry_json = json.loads(dry.stdout)
            self.assertTrue(dry_json["dry_run"])
            self.assertTrue(dry_json["force_resign"])
            self.assertEqual(dry_json["total_macho"], 3)
            self.assertEqual(dry_json["signed_count"], 0)
            self.assertEqual(dry_json["unsigned_count"], 3)
            self.assertEqual(signer.sha256_file(archive), orig_sha)

            # 2. sign_archive with mock callback rejects invalid signature output
            with self.assertRaises(RuntimeError):
                signer.sign_archive(archive, base / "bad-signed.tar.gz", lambda _n, d: d)
            self.assertFalse((base / "bad-signed.tar.gz").exists())

            # 3. CLI with mock rcodesign executable preserves basename & passes --binary-identifier
            mock_rcodesign = base / "mock-rcodesign"
            log_file = base / "rcodesign.log"
            valid_signed_hex = _make_thin_macho(signed=True).hex()
            mock_rcodesign.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "from pathlib import Path\n"
                f"with open({str(log_file)!r}, 'a', encoding='utf-8') as f:\n"
                "    f.write(' '.join(sys.argv[1:]) + '\\n')\n"
                "assert '--for-notarization' in sys.argv\n"
                "assert '--code-signature-flags' in sys.argv and 'runtime' in sys.argv\n"
                "assert '--binary-identifier' in sys.argv\n"
                "ident = sys.argv[sys.argv.index('--binary-identifier') + 1]\n"
                "assert ident.startswith('com.simplexai.polystrata.')\n"
                "target = Path(sys.argv[-1])\n"
                "assert target.name != 'macho-to-sign', f'lost basename: {target.name}'\n"
                f"target.write_bytes(bytes.fromhex({valid_signed_hex!r}))\n",
                encoding="utf-8",
            )
            mock_rcodesign.chmod(0o755)
            p12 = base / "dev.p12"
            pwd = base / "dev.password"
            p12.write_bytes(b"fake-p12")
            pwd.write_text("secret", encoding="utf-8")

            signed_out = base / "signed" / "polystrata-macos-arm64.tar.gz"
            run_sign = subprocess.run(
                [
                    sys.executable, str(MAC_DIR / "sign_polystrata_macos.py"),
                    str(archive),
                    "--output", str(signed_out),
                    "--developer-id", str(p12),
                    "--password-file", str(pwd),
                    "--rcodesign", str(mock_rcodesign),
                    "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            sign_json = json.loads(run_sign.stdout)
            self.assertEqual(sign_json["signed_now_count"], 3)
            self.assertEqual(sign_json["already_signed_count"], 0)
            self.assertNotEqual(sign_json["sha256"], orig_sha)
            sha_text = Path(f"{signed_out}.sha256").read_text(encoding="utf-8").strip()
            self.assertEqual(sha_text, f"{sign_json['sha256']}  {signed_out.name}")
            log_lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(log_lines), 3)
            self.assertTrue(any("com.simplexai.polystrata.strata-poly" in ln for ln in log_lines))
            self.assertTrue(any("com.simplexai.polystrata.python3.12" in ln for ln in log_lines))

            # Signed archive still passes full tar-level bundle verifier and scans as 100% signed
            ok, errs, _ = pkg.verify_polystrata_macos_archive(signed_out, REPO_ROOT, require_python=True)
            self.assertTrue(ok, errs)
            post_scan = signer.scan_archive(signed_out)
            self.assertEqual(post_scan["unsigned_count"], 0)
            self.assertEqual(post_scan["signed_count"], 3)

            # 4. Default force_resign=True uniformly re-signs all 3 binaries (same Team ID),
            # while force_resign=False (--skip-already-signed) skips already signed binaries.
            called_force = []
            resign_force = signer.sign_archive(
                signed_out, base / "resigned-force.tar.gz", lambda n, d: called_force.append(n) or d, force_resign=True,
            )
            self.assertEqual(len(called_force), 3)
            self.assertEqual(resign_force["signed_now_count"], 3)

            called_skip = []
            resign_skip = signer.sign_archive(
                signed_out, base / "resigned-skip.tar.gz", lambda n, d: called_skip.append(n) or d, force_resign=False,
            )
            self.assertEqual(called_skip, [])
            self.assertEqual(resign_skip["signed_now_count"], 0)
            self.assertEqual(resign_skip["already_signed_count"], 3)

    def test_staging_strips_repo_dev_binary_artifacts_but_keeps_bundled_runtime_libs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-mac-devfilter-") as td:
            base = Path(td)
            eng_dir, py_dir = self._create_mock_inputs(base)

            # Add legitimate native runtime libraries inside the bundled Python runtime: MUST be preserved.
            py_lib = py_dir / "lib"
            py_dyn = py_lib / "python3.12" / "lib-dynload"
            py_dyn.mkdir(parents=True)
            (py_lib / "libpython3.12.dylib").write_bytes(_make_thin_macho(signed=False, filetype=6))
            (py_dyn / "_ssl.cpython-312-darwin.so").write_bytes(_make_thin_macho(signed=False, filetype=8))

            # Build an isolated temporary repo checkout with compiled/cache dev leftovers under terminal/.
            fake_repo = base / "repo"
            fake_repo.mkdir()
            for rel in ("engine", "tools", "LICENSE", "AGENTS.md"):
                os.symlink(REPO_ROOT / rel, fake_repo / rel)
            fake_term = fake_repo / "terminal"
            fake_term.mkdir()
            for name in ("polystrata.py", "requirements.txt", "tools", "data", "strata_cli"):
                src = REPO_ROOT / "terminal" / name
                if src.exists():
                    os.symlink(src, fake_term / name)
            for name in ("serve", "polystrata_cli", "strata_control"):
                shutil.copytree(REPO_ROOT / "terminal" / name, fake_term / name)

            # Plant developer-checkout artifacts that must NEVER ship inside terminal/.
            (fake_term / "serve" / "_fast_stream.cpython-311-darwin.so").write_bytes(_make_thin_macho(signed=False, filetype=8))
            (fake_term / "serve" / "foo.pyd").write_bytes(b"MZ-fake-pyd")
            (fake_term / "serve" / "bar.dylib").write_bytes(_make_thin_macho(signed=False, filetype=6))
            (fake_term / "serve" / "baz.dll").write_bytes(b"MZ-fake-dll")
            (fake_term / "serve" / "libstale.so.1").write_bytes(b"\x7fELF-stale")
            (fake_term / "serve" / "temp.o").write_bytes(b"obj")
            (fake_term / "serve" / "libtemp.a").write_bytes(b"!<arch>\n")
            (fake_term / "serve" / ".pytest_cache").mkdir()
            (fake_term / "serve" / ".pytest_cache" / "README.md").write_text("cache\n", encoding="utf-8")
            (fake_term / "polystrata_cli" / "dev.egg-info").mkdir()
            (fake_term / "polystrata_cli" / "dev.egg-info" / "PKG-INFO").write_text("Name: dev\n", encoding="utf-8")
            (fake_term / "strata_control" / "__pycache__").mkdir(exist_ok=True)
            (fake_term / "strata_control" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"pyc")

            out_dir = base / "out"
            result = pkg.build_polystrata_macos_archive(
                eng_dir, out_dir, fake_repo, version="0.2.20", python_dir=py_dir, skip_deps=True,
            )
            archive = Path(result["archive"])
            ok, errs, _ = pkg.verify_polystrata_macos_archive(archive, REPO_ROOT, require_python=True)
            self.assertTrue(ok, errs)

            with tarfile.open(archive, "r:gz") as tf:
                names = [m.name for m in tf.getmembers()]

            # Bundled Python runtime native libs MUST survive intact.
            self.assertTrue(any(n.endswith("/python/lib/libpython3.12.dylib") for n in names), names)
            self.assertTrue(any(n.endswith("/python/lib/python3.12/lib-dynload/_ssl.cpython-312-darwin.so") for n in names), names)

            # Repo dev leftovers under terminal/ MUST be stripped completely.
            for leaked in (
                "_fast_stream.cpython-311-darwin.so",
                "foo.pyd",
                "bar.dylib",
                "baz.dll",
                "libstale.so.1",
                "temp.o",
                "libtemp.a",
                ".pytest_cache",
                "dev.egg-info",
                "__pycache__",
            ):
                self.assertFalse(any(leaked in n for n in names), f"leaked dev artifact {leaked!r} found in archive")

            # Verifier must also catch manually injected compiled dev artifacts under terminal/.
            tampered = base / "leaked-terminal-so.tar.gz"

            def _inject_dev_so(tf_in, tf_out):
                for m in tf_in.getmembers():
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)
                ti = tarfile.TarInfo(name="polystrata-0.2.20-macos-arm64/terminal/serve/_fast_stream.cpython-311-darwin.so")
                payload = _make_thin_macho(signed=False, filetype=8)
                ti.size = len(payload)
                tf_out.addfile(ti, io.BytesIO(payload))

            _rewrite_tar_gz(archive, tampered, _inject_dev_so)
            ok_bad, errs_bad, _ = pkg.verify_polystrata_macos_archive(tampered, REPO_ROOT, require_python=True)
            self.assertFalse(ok_bad)
            self.assertTrue(any("compiled/dev artifacts under terminal/" in e for e in errs_bad), errs_bad)

    def test_optional_strata_omni_staged_verified_signed_and_validated(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-mac-omni-") as td:
            base = Path(td)
            eng_dir, py_dir = self._create_mock_inputs(base)

            # 1. Without strata-omni: existing bundle still passes with omni_bundled=False
            out_without = base / "out-without"
            res_without = pkg.build_polystrata_macos_archive(
                eng_dir, out_without, REPO_ROOT, version="0.2.20", python_dir=py_dir, skip_deps=True,
            )
            ok0, errs0, info0 = pkg.verify_polystrata_macos_archive(Path(res_without["archive"]), REPO_ROOT)
            self.assertTrue(ok0, errs0)
            self.assertFalse(info0["omni_bundled"])

            # 2. With valid arm64 Mach-O strata-omni: staged with +x, verified, and discoverable for signing
            omni = eng_dir / "strata-omni"
            omni.write_bytes(_make_thin_macho(signed=False))
            omni.chmod(0o755)

            out_with = base / "out-with"
            res_with = pkg.build_polystrata_macos_archive(
                eng_dir, out_with, REPO_ROOT, version="0.2.20", python_dir=py_dir, skip_deps=True,
            )
            arc_with = Path(res_with["archive"])
            ok1, errs1, info1 = pkg.verify_polystrata_macos_archive(arc_with, REPO_ROOT)
            self.assertTrue(ok1, errs1)
            self.assertTrue(info1["omni_bundled"])
            with tarfile.open(arc_with, "r:gz") as tf:
                mem = tf.getmember("polystrata-0.2.20-macos-arm64/engine/strata-omni")
                self.assertTrue(mem.isfile())
                self.assertEqual(mem.mode, 0o755)

            scan = signer.scan_archive(arc_with)
            self.assertEqual(scan["total_macho"], 4)
            self.assertTrue(any(n.endswith("/engine/strata-omni") for n in scan["unsigned"]))

            # 3. Tampered strata-omni missing +x permission bit fails verification
            no_exec = base / "omni-no-exec.tar.gz"

            def _drop_omni_exec(tf_in, tf_out):
                for m in tf_in.getmembers():
                    if m.name.endswith("/engine/strata-omni"):
                        m.mode = 0o644
                    tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)

            _rewrite_tar_gz(arc_with, no_exec, _drop_omni_exec)
            ok_nx, errs_nx, _ = pkg.verify_polystrata_macos_archive(no_exec, REPO_ROOT)
            self.assertFalse(ok_nx)
            self.assertTrue(any("engine/strata-omni" in e and "+x" in e for e in errs_nx), errs_nx)

            # 4. Tampered strata-omni with x86_64 Mach-O or Linux ELF fails arm64 Mach-O check
            x86_macho = signer.THIN_64_MAGIC + struct.pack("<IIIIIII", 0x01000007, 0, 2, 0, 0, 0, 0)
            bad_arch = base / "omni-x86.tar.gz"

            def _swap_omni_x86(tf_in, tf_out):
                for m in tf_in.getmembers():
                    if m.name.endswith("/engine/strata-omni"):
                        ti = tarfile.TarInfo(name=m.name)
                        ti.mode = 0o755
                        ti.size = len(x86_macho)
                        tf_out.addfile(ti, io.BytesIO(x86_macho))
                    else:
                        tf_out.addfile(m, tf_in.extractfile(m) if m.isfile() else None)

            _rewrite_tar_gz(arc_with, bad_arch, _swap_omni_x86)
            ok_ba, errs_ba, _ = pkg.verify_polystrata_macos_archive(bad_arch, REPO_ROOT)
            self.assertFalse(ok_ba)
            self.assertTrue(any("engine/strata-omni" in e and "arm64 Mach-O" in e for e in errs_ba), errs_ba)


if __name__ == "__main__":
    unittest.main()
