"""Tests for PolyStrata cross-platform installers, shell completions, Homebrew tap, and CI workflows."""
from __future__ import annotations

import functools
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
import threading
import unittest
import zipfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGING = REPO_ROOT / "tools" / "packaging"
COMPLETIONS = PACKAGING / "completions"
HOMEBREW = PACKAGING / "homebrew"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

INSTALL_SH = PACKAGING / "polystrata-install.sh"
INSTALL_PS1 = PACKAGING / "polystrata-install.ps1"
FORMULA_RB = HOMEBREW / "Formula" / "polystrata.rb"
UPDATE_FORMULA = HOMEBREW / "update_formula.py"

sys.path.insert(0, str(REPO_ROOT / "terminal" / "tools"))
import polystrata_names  # noqa: E402


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_macho64_with_min_os(minos: tuple[int, int] | None) -> bytes:
    """Build a minimal 64-bit little-endian Mach-O binary, optionally with LC_BUILD_VERSION."""
    if minos is None:
        return b"\xcf\xfa\xed\xfe" + struct.pack("<IIIIIII", 0x0100000C, 0, 2, 0, 0, 0, 0)
    major, minor = minos
    ver_word = ((major & 0xFFFF) << 16) | ((minor & 0xFF) << 8)
    sdk_word = 26 << 16
    # LC_BUILD_VERSION (0x32): cmd, cmdsize=24, platform=1 (MACOS), minos, sdk, ntools=0
    lc = struct.pack("<IIIIII", 0x32, 24, 1, ver_word, sdk_word, 0)
    header = b"\xcf\xfa\xed\xfe" + struct.pack("<IIIIIII", 0x0100000C, 0, 2, 1, len(lc), 0, 0)
    return header + lc


def _make_tar_gz(entries: list[tuple[str, bytes, int]], *, extra_members: list[tarfile.TarInfo] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, content, mode in entries:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(content)
            ti.mode = mode
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(content))
        for ti in (extra_members or []):
            ti.mtime = 0
            tf.addfile(ti)
    return buf.getvalue()


def _release_archive_bytes(version: str, *, use_py_fallback: bool = False) -> bytes:
    top = f"polystrata-{version}-linux-x86_64"
    if use_py_fallback:
        entries = [
            (f"{top}/VERSION", f"{version}\n".encode("utf-8"), 0o644),
            (
                f"{top}/polystrata.py",
                b"#!/usr/bin/env python3\nimport sys\nprint('py-entry ' + ' '.join(sys.argv[1:]))\n",
                0o755,
            ),
        ]
    else:
        launcher = (
            "#!/bin/sh\n"
            "set -eu\n"
            'self=$0\n'
            'while [ -L "$self" ]; do dir=$(CDPATH= cd -- "$(dirname -- "$self")" && pwd -P); '
            't=$(readlink "$self"); case "$t" in /*) self=$t;; *) self=$dir/$t;; esac; done\n'
            'root=$(CDPATH= cd -- "$(dirname -- "$self")/.." && pwd -P)\n'
            'if [ "${1:-}" = "--version" ]; then printf "PolyStrata %s\\n" "$(cat "$root/VERSION")"; exit 0; fi\n'
            'printf "ok %s\\n" "$*"\n'
        ).encode("utf-8")
        entries = [
            (f"{top}/bin/polystrata", launcher, 0o755),
            (f"{top}/VERSION", f"{version}\n".encode("utf-8"), 0o644),
        ]
    return _make_tar_gz(entries)


class PosixInstallerE2ETests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="ps-inst-test-")
        self.root = Path(self._tmp.name)
        self.serve_dir = self.root / "release"
        self.serve_dir.mkdir()
        handler = functools.partial(_QuietHandler, directory=str(self.serve_dir))
        self.server = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def _run_installer(
        self,
        home: Path,
        install_dir: Path,
        bin_dir: Path,
        *,
        extra_env: dict[str, str] | None = None,
        shell_bin: str = "sh",
    ) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "SHELL": "/bin/zsh",
            "POLYSTRATA_RELEASE_URL": self.base_url,
            "POLYSTRATA_INSTALL_DIR": str(install_dir),
            "POLYSTRATA_BIN_DIR": str(bin_dir),
            "POLYSTRATA_PLATFORM": "linux-x86_64",
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [shell_bin, str(INSTALL_SH)],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )

    def _publish_manifest(self, version: str, filename: str, data: bytes, *, sha_override: str | None = None, crlf: bool = False) -> str:
        (self.serve_dir / filename).write_bytes(data)
        digest = sha_override or _sha256_bytes(data)
        sep = "\r\n" if crlf else "\n"
        manifest = f"# PolyStrata release manifest{sep}linux-x86_64 {version} {filename} {digest} {len(data)}{sep}"
        (self.serve_dir / "polystrata-manifest.txt").write_bytes(manifest.encode("utf-8"))
        return digest

    def test_shell_syntax_posix_dash_bash(self) -> None:
        for shell_name in ("sh", "dash", "bash"):
            shell_path = shutil.which(shell_name)
            if shell_path is None:
                if shell_name == "sh":
                    self.fail("sh not found")
                continue
            res = subprocess.run([shell_path, "-n", str(INSTALL_SH)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"{shell_name} -n failed: {res.stderr}")

    def test_fresh_install_idempotent_reinstall_and_upgrade(self) -> None:
        home = self.root / "home"
        install_dir = home / ".local" / "share" / "polystrata"
        bin_dir = home / ".local" / "bin"
        models_dir = install_dir / "models"
        cfg_dir = home / ".config" / "polystrata"
        models_dir.mkdir(parents=True)
        cfg_dir.mkdir(parents=True)
        fake_model = models_dir / "fake.gguf"
        fake_cfg = cfg_dir / "config.json"
        fake_model.write_bytes(b"GGUF-USER-WEIGHTS")
        fake_cfg.write_text('{"keep": true}\n', encoding="utf-8")

        # 1. Fresh install v1.0.0 (CRLF manifest to verify CRLF handling)
        v1_bytes = _release_archive_bytes("1.0.0")
        self._publish_manifest("1.0.0", "polystrata-1.0.0-linux-x86_64.tar.gz", v1_bytes, crlf=True)
        r1 = self._run_installer(home, install_dir, bin_dir)
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        self.assertTrue((install_dir / "versions" / "1.0.0").is_dir())
        self.assertTrue((install_dir / "current").is_symlink())
        self.assertEqual(os.readlink(install_dir / "current"), "versions/1.0.0")
        self.assertTrue((bin_dir / "polystrata").is_symlink())
        ver1 = subprocess.run([str(bin_dir / "polystrata"), "--version"], capture_output=True, text=True, check=True)
        self.assertIn("1.0.0", ver1.stdout)
        # User weights and config untouched; PATH hint printed without creating ~/.zshrc
        self.assertEqual(fake_model.read_bytes(), b"GGUF-USER-WEIGHTS")
        self.assertEqual(fake_cfg.read_text(encoding="utf-8"), '{"keep": true}\n')
        self.assertIn("~/.zshrc", r1.stdout)
        self.assertFalse((home / ".zshrc").exists())
        self.assertIn(f"Run now: {bin_dir}/polystrata --version", r1.stdout)
        self.assertIn("Next steps:", r1.stdout)
        self.assertIn(f"{bin_dir}/polystrata setup --yes -d", r1.stdout)
        self.assertIn(f"{bin_dir}/polystrata serve /path/to/model.gguf -d", r1.stdout)
        self.assertIn(f"{bin_dir}/polystrata claude", r1.stdout)

        # 2. Idempotent reinstall of v1.0.0 (with bin_dir already on PATH)
        r2 = self._run_installer(
            home,
            install_dir,
            bin_dir,
            extra_env={"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"},
        )
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertIn("Run: polystrata --version", r2.stdout)
        self.assertIn("Next steps:", r2.stdout)
        self.assertIn("polystrata setup --yes -d", r2.stdout)
        self.assertIn("polystrata serve /path/to/model.gguf -d", r2.stdout)
        self.assertIn("polystrata claude", r2.stdout)
        self.assertEqual(os.readlink(install_dir / "current"), "versions/1.0.0")
        leftovers = [p.name for p in (install_dir / "versions").iterdir() if p.name.startswith(".")]
        self.assertEqual(leftovers, [])
        self.assertEqual(fake_model.read_bytes(), b"GGUF-USER-WEIGHTS")

        # 3. Upgrade to v1.1.0
        v2_bytes = _release_archive_bytes("1.1.0")
        self._publish_manifest("1.1.0", "polystrata-1.1.0-linux-x86_64.tar.gz", v2_bytes)
        r3 = self._run_installer(home, install_dir, bin_dir)
        self.assertEqual(r3.returncode, 0, r3.stdout + r3.stderr)
        self.assertEqual(os.readlink(install_dir / "current"), "versions/1.1.0")
        self.assertTrue((install_dir / "versions" / "1.0.0").is_dir())
        ver2 = subprocess.run([str(bin_dir / "polystrata"), "--version"], capture_output=True, text=True, check=True)
        self.assertIn("1.1.0", ver2.stdout)
        self.assertEqual(fake_model.read_bytes(), b"GGUF-USER-WEIGHTS")
        self.assertEqual(fake_cfg.read_text(encoding="utf-8"), '{"keep": true}\n')

        # 4. SHA-256 mismatch fails and preserves current -> versions/1.1.0
        bad_bytes = _release_archive_bytes("1.2.0")
        self._publish_manifest(
            "1.2.0",
            "polystrata-1.2.0-linux-x86_64.tar.gz",
            bad_bytes,
            sha_override="0" * 64,
        )
        r4 = self._run_installer(home, install_dir, bin_dir)
        self.assertNotEqual(r4.returncode, 0)
        self.assertIn("SHA-256 mismatch", r4.stderr)
        self.assertEqual(os.readlink(install_dir / "current"), "versions/1.1.0")
        self.assertFalse((install_dir / "versions" / "1.2.0").exists())

    def test_tar_slip_rejected_before_extraction(self) -> None:
        home = self.root / "home-slip"
        install_dir = home / "polystrata"
        bin_dir = home / "bin"
        home.mkdir()

        evil_tar = _make_tar_gz([
            ("../escape.txt", b"owned\n", 0o644),
            ("bin/polystrata", b"#!/bin/sh\necho evil\n", 0o755),
        ])
        self._publish_manifest("1.9.9", "polystrata-evil-linux-x86_64.tar.gz", evil_tar)
        res = self._run_installer(home, install_dir, bin_dir)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("unsafe archive path", res.stderr)
        self.assertFalse((install_dir / "versions" / "escape.txt").exists())
        self.assertFalse((install_dir / "escape.txt").exists())
        self.assertFalse((home / "escape.txt").exists())

    def test_tar_escaping_symlinks_and_hardlinks_rejected_while_safe_symlink_allowed(self) -> None:
        base_entries = [
            ("polystrata-1.5.0-linux-x86_64/bin/polystrata", b"#!/bin/sh\necho PolyStrata 1.5.0\n", 0o755),
            ("polystrata-1.5.0-linux-x86_64/VERSION", b"1.5.0\n", 0o644),
            ("polystrata-1.5.0-linux-x86_64/python/bin/python3.12", b"#!/bin/sh\necho py\n", 0o755),
        ]

        # 1. Escaping relative symlink (..) rejected
        rel_escape = tarfile.TarInfo(name="polystrata-1.5.0-linux-x86_64/bin/escape")
        rel_escape.type = tarfile.SYMTYPE
        rel_escape.linkname = "../../../etc/passwd"
        # 2. Absolute symlink rejected
        abs_link = tarfile.TarInfo(name="polystrata-1.5.0-linux-x86_64/bin/abs")
        abs_link.type = tarfile.SYMTYPE
        abs_link.linkname = "/etc/passwd"
        # 3. Hardlink rejected
        hard_link = tarfile.TarInfo(name="polystrata-1.5.0-linux-x86_64/bin/hard")
        hard_link.type = tarfile.LNKTYPE
        hard_link.linkname = "polystrata-1.5.0-linux-x86_64/bin/polystrata"

        for label, bad_member in (("rel-escape", rel_escape), ("abs-link", abs_link), ("hardlink", hard_link)):
            home = self.root / f"home-{label}"
            install_dir = home / "polystrata"
            bin_dir = home / "bin"
            home.mkdir()
            arc = _make_tar_gz(base_entries, extra_members=[bad_member])
            self._publish_manifest("1.5.0", f"polystrata-{label}-linux-x86_64.tar.gz", arc)
            res = self._run_installer(home, install_dir, bin_dir)
            self.assertNotEqual(res.returncode, 0, f"{label} should have been rejected")
            self.assertIn("unsafe archive link", res.stderr, f"{label}: {res.stderr}")
            self.assertFalse((install_dir / "versions" / "1.5.0").exists())

        # 4. Safe same-directory relative symlink (python3 -> python3.12) is allowed
        safe_link = tarfile.TarInfo(name="polystrata-1.5.0-linux-x86_64/python/bin/python3")
        safe_link.type = tarfile.SYMTYPE
        safe_link.linkname = "python3.12"
        home_ok = self.root / "home-safe-link"
        install_ok = home_ok / "polystrata"
        bin_ok = home_ok / "bin"
        home_ok.mkdir()
        good_arc = _make_tar_gz(base_entries, extra_members=[safe_link])
        self._publish_manifest("1.5.0", "polystrata-safe-linux-x86_64.tar.gz", good_arc)
        res_ok = self._run_installer(home_ok, install_ok, bin_ok)
        self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
        py_link = install_ok / "versions" / "1.5.0" / "python" / "bin" / "python3"
        self.assertTrue(py_link.is_symlink())
        self.assertEqual(os.readlink(py_link), "python3.12")

    def test_tar_arrow_in_symlink_name_fifo_and_control_chars_rejected(self) -> None:
        base_entries = [
            ("pkg/bin/polystrata", b"#!/bin/sh\necho PolyStrata 1.6.0\n", 0o755),
            ("pkg/VERSION", b"1.6.0\n", 0o644),
        ]

        # P0-1 regression: symlink whose own name embeds " -> " to spoof tar -tvzf parser
        spoof_sym = tarfile.TarInfo(name="pkg/a -> safe")
        spoof_sym.type = tarfile.SYMTYPE
        spoof_sym.linkname = "/tmp/pwn-dir"

        # Special node (FIFO) must be rejected by strict type whitelist (-, d, l only)
        fifo_node = tarfile.TarInfo(name="pkg/evil-fifo")
        fifo_node.type = tarfile.FIFOTYPE

        # Control character in entry name must be rejected
        ctrl_entry = ("pkg/bad\x07name.txt", b"x", 0o644)

        cases = [
            ("spoof-arrow", _make_tar_gz(base_entries, extra_members=[spoof_sym])),
            ("fifo-node", _make_tar_gz(base_entries, extra_members=[fifo_node])),
            ("ctrl-char", _make_tar_gz(base_entries + [ctrl_entry])),
        ]
        for label, arc in cases:
            home = self.root / f"home-{label}"
            install_dir = home / "polystrata"
            bin_dir = home / "bin"
            home.mkdir()
            self._publish_manifest("1.6.0", f"polystrata-{label}-linux-x86_64.tar.gz", arc)
            res = self._run_installer(home, install_dir, bin_dir)
            self.assertNotEqual(res.returncode, 0, f"{label} should have been rejected")
            self.assertFalse((install_dir / "versions" / "1.6.0").exists(), f"{label} must never unpack")

    def test_relative_paths_with_trailing_slash_normalized(self) -> None:
        home = self.root / "home-rel"
        home.mkdir()
        data = _release_archive_bytes("1.7.0")
        self._publish_manifest("1.7.0", "polystrata-1.7.0-linux-x86_64.tar.gz", data)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "SHELL": "/bin/bash",
            "POLYSTRATA_RELEASE_URL": self.base_url,
            "POLYSTRATA_INSTALL_DIR": "rel-install/",
            "POLYSTRATA_BIN_DIR": "rel-bin/",
            "POLYSTRATA_PLATFORM": "linux-x86_64",
        }
        res = subprocess.run(
            ["sh", str(INSTALL_SH)],
            cwd=str(home),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        bin_link = home / "rel-bin" / "polystrata"
        self.assertTrue(bin_link.is_symlink())
        self.assertTrue(os.readlink(bin_link).startswith("/"), "bin symlink must be absolute")
        ver = subprocess.run([str(bin_link), "--version"], capture_output=True, text=True, check=True)
        self.assertIn("1.7.0", ver.stdout)

    def test_sha256sums_fallback_and_py_wrapper_fallback(self) -> None:
        home = self.root / "home-fallback"
        install_dir = home / "polystrata"
        bin_dir = home / "bin"
        home.mkdir()

        # No polystrata-manifest.txt -> triggers 404 fallback to SHA256SUMS.txt
        manifest_file = self.serve_dir / "polystrata-manifest.txt"
        if manifest_file.exists():
            manifest_file.unlink()
        arc_bytes = _release_archive_bytes("2.0.0", use_py_fallback=True)
        arc_name = "polystrata-linux-x86_64.tar.gz"
        (self.serve_dir / arc_name).write_bytes(arc_bytes)
        digest = _sha256_bytes(arc_bytes)
        (self.serve_dir / "SHA256SUMS.txt").write_text(f"{digest}  {arc_name}\n", encoding="utf-8")

        res = self._run_installer(home, install_dir, bin_dir, extra_env={"SHELL": "/usr/bin/fish"})
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertEqual(os.readlink(install_dir / "current"), "versions/2.0.0")
        self.assertIn("fish_add_path", res.stdout)
        ver = subprocess.run([str(bin_dir / "polystrata"), "--version"], capture_output=True, text=True, check=True)
        self.assertIn("2.0.0", ver.stdout)

    def test_refuses_non_symlink_current_directory(self) -> None:
        home = self.root / "home-cur"
        install_dir = home / "polystrata"
        bin_dir = home / "bin"
        cur_dir = install_dir / "current"
        cur_dir.mkdir(parents=True)
        sentinel = cur_dir / "user-data.txt"
        sentinel.write_text("do not delete\n", encoding="utf-8")

        data = _release_archive_bytes("1.0.0")
        self._publish_manifest("1.0.0", "polystrata-1.0.0-linux-x86_64.tar.gz", data)
        res = self._run_installer(home, install_dir, bin_dir)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("not a symlink", res.stderr)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "do not delete\n")

    def test_persistent_config_and_models_survive_upgrade(self) -> None:
        home = self.root / "home-persist"
        install_dir = home / ".local" / "share" / "polystrata"
        bin_dir = home / ".local" / "bin"
        cfg_dir = home / ".config" / "polystrata"
        models_dir = install_dir / "models"
        cfg_dir.mkdir(parents=True)
        models_dir.mkdir(parents=True)
        model_cfg = cfg_dir / "strata-qwen4.json"
        model_gguf = models_dir / "fake.gguf"
        cfg_payload = '{"model_name": "qwen4-test", "port": 8080}\n'
        model_bytes = b"GGUF-PERSIST-TEST"
        model_cfg.write_text(cfg_payload, encoding="utf-8")
        model_gguf.write_bytes(model_bytes)

        v1 = _release_archive_bytes("1.0.0")
        self._publish_manifest("1.0.0", "polystrata-1.0.0-linux-x86_64.tar.gz", v1)
        r1 = self._run_installer(home, install_dir, bin_dir)
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        self.assertEqual(os.readlink(install_dir / "current"), "versions/1.0.0")

        v2 = _release_archive_bytes("1.1.0")
        self._publish_manifest("1.1.0", "polystrata-1.1.0-linux-x86_64.tar.gz", v2)
        r2 = self._run_installer(home, install_dir, bin_dir)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertEqual(os.readlink(install_dir / "current"), "versions/1.1.0")
        self.assertEqual(model_cfg.read_text(encoding="utf-8"), cfg_payload)
        self.assertEqual(model_gguf.read_bytes(), model_bytes)


    def test_rejects_unsafe_manifest_tokens(self) -> None:
        home = self.root / "home-unsafe"
        install_dir = home / "polystrata"
        bin_dir = home / "bin"
        home.mkdir()

        data = _release_archive_bytes("1.0.0")
        digest = _sha256_bytes(data)
        for bad_line in (
            f"linux-x86_64 ../evil polystrata.tar.gz {digest} {len(data)}\n",
            f"linux-x86_64 1.0.0 ../evil.tar.gz {digest} {len(data)}\n",
            f"linux-x86_64 1.0;id polystrata.tar.gz {digest} {len(data)}\n",
        ):
            (self.serve_dir / "polystrata-manifest.txt").write_text(bad_line, encoding="utf-8")
            res = self._run_installer(home, install_dir, bin_dir)
            self.assertNotEqual(res.returncode, 0, f"expected rejection for {bad_line!r}")
            self.assertIn("unsafe", res.stderr)

    def test_dash_runtime_execution(self) -> None:
        dash = shutil.which("dash")
        if dash is None:
            self.skipTest("dash not installed")
        home = self.root / "home-dash"
        install_dir = home / "polystrata"
        bin_dir = home / "bin"
        home.mkdir()
        data = _release_archive_bytes("1.0.0")
        self._publish_manifest("1.0.0", "polystrata-1.0.0-linux-x86_64.tar.gz", data)
        res = self._run_installer(home, install_dir, bin_dir, shell_bin=dash)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertEqual(os.readlink(install_dir / "current"), "versions/1.0.0")


class WindowsInstallerContractTests(unittest.TestCase):
    def test_ps1_security_and_registry_contracts(self) -> None:
        text = INSTALL_PS1.read_text(encoding="utf-8")
        non_comment = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        self.assertTrue(non_comment[0].strip().startswith("& {"), "ps1 must run inside & { ... } child scope")
        self.assertEqual(non_comment[-1].strip(), "}", "ps1 child scope must close cleanly")

        self.assertIn("[Net.SecurityProtocolType]::Tls12", text)
        self.assertIn("DefaultNetworkCredentials", text)
        self.assertIn("Get-FileHash -Algorithm SHA256", text)
        self.assertIn("[IO.Compression.ZipFile]::OpenRead", text)
        self.assertIn("[IO.Path]::GetFullPath", text)
        self.assertIn("[Microsoft.Win32.RegistryValueKind]::ExpandString", text)
        self.assertIn("[Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames", text)
        self.assertIn("New-Item -ItemType Junction", text)
        self.assertIn("[IO.Directory]::Delete($current, $false)", text)
        self.assertIn("System.Text.UTF8Encoding $false", text)
        self.assertIn("chcp 65001 >nul", text)
        self.assertIn('call "', text)
        self.assertIn("ConvertTo-LongPath", text)
        self.assertIn("goto :show_ver", text)
        self.assertEqual(text.count("'exit /b %ERRORLEVEL%'"), 4, "all 3 wrapper branches + fallback must propagate %ERRORLEVEL%")
        self.assertNotIn("'exit /b'", text, "bare exit /b swallows Python exit codes in cmd.exe")
        # Ensure %ERRORLEVEL% and %PS_VER% are never inside parenthesized cmd.exe if (...) blocks.
        self.assertIsNone(re.search(r"if\s+[^'\n]*\([^)]*%(?:ERRORLEVEL|PS_VER)%", text, re.IGNORECASE))
        self.assertNotIn("-Encoding Ascii", text)
        self.assertNotIn("mklink /J", text)
        self.assertIsNone(re.search(r"\bsetx\b", text, re.IGNORECASE), "setx must never be used in polystrata-install.ps1")

    def test_ps1_arrays_have_no_unparenthesized_plus_concatenation(self) -> None:
        """Regression for PowerShell 5.1 precedence bug: comma (,) binds tighter than (+), so
        unparenthesized `'a' + $x + 'b',` inside `@(...)` splits into broken array elements."""
        text = INSTALL_PS1.read_text(encoding="utf-8")
        # Extract every @(...) block by balancing parentheses (ignoring strings/comments on the line).
        idx = 0
        blocks: list[str] = []
        while True:
            pos = text.find("@(", idx)
            if pos == -1:
                break
            depth = 0
            in_sq = False
            in_dq = False
            end = pos + 1
            for i in range(pos + 1, len(text)):
                ch = text[i]
                if ch == "'" and not in_dq:
                    in_sq = not in_sq
                elif ch == '"' and not in_sq and (i == 0 or text[i - 1] != "`"):
                    in_dq = not in_dq
                elif not in_sq and not in_dq:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            end = i
                            break
            blocks.append(text[pos + 2:end])
            idx = end + 1

        self.assertGreaterEqual(len(blocks), 2, "expected @(...) array literals in polystrata-install.ps1")
        for block in blocks:
            # Strip quoted literals before checking for bare `+` inside comma-separated @(...) blocks.
            if "," not in block:
                continue
            unquoted = re.sub(r"'[^']*'|\"(?:`\"|[^\"])*\"", "STR", block)
            self.assertNotRegex(
                unquoted,
                r"STR\s*\+|\+\s*STR",
                f"unsafe string concatenation inside @(...) array literal (PowerShell `,` binds tighter than `+`): {block!r}",
            )

        # Verify all three Python invocation lines are constructed outside @(...) as complete single lines.
        self.assertIn("$runSystem = 'python \"' + $entryPath + '\" %*'", text)
        self.assertIn("$runEnv = '\"%POLYSTRATA_PYTHON%\" \"' + $entryPath + '\" %*'", text)
        self.assertIn("$runBundled = '\"%ROOT%\\python\\python.exe\" \"' + $entryPath + '\" %*'", text)

    def test_ps1_download_progress_no_path_hint_and_syntax_checks(self) -> None:
        raw = INSTALL_PS1.read_bytes()
        # Preserve Windows CRLF line endings.
        self.assertEqual(raw.count(b"\n") - raw.count(b"\r\n"), 0, "polystrata-install.ps1 must use CRLF endings")
        text = raw.decode("utf-8")

        # 1. Retain $ProgressPreference = 'SilentlyContinue' and avoid Invoke-WebRequest / Write-Progress.
        self.assertIn("$ProgressPreference = 'SilentlyContinue'", text)
        self.assertNotIn("Write-Progress", text)
        self.assertNotIn("Invoke-WebRequest", text)

        # 2. Fetch-File reports throttled download progress (time >= 2000ms or pct >= 10%) for both known & unknown ContentLength.
        self.assertIn("[Diagnostics.Stopwatch]::StartNew()", text)
        self.assertIn("$resp.ContentLength", text)
        self.assertIn("($elapsedMs - $lastReportMs) -ge 2000 -or ($pct - $lastPct) -ge 10", text)
        self.assertIn("[polystrata] Downloading $displayLabel ... $dlMb MB / $totMb MB ($($pct)%)", text)
        self.assertIn("[polystrata] Downloading $displayLabel ... $dlMb MB / $totMb MB ($($finalPct)%)", text)
        self.assertNotIn("(100%)", text, "final progress line must compute actual percentage, not hardcode (100%)")
        self.assertIn("if ($showProgress -and $readBytes -gt $lastReportedBytes)", text)
        self.assertIn("[polystrata] Downloading $displayLabel ... $dlMb MB", text)
        self.assertIn('Fetch-File "$releaseUrl/$filename" $zip $true $filename', text)
        # Tiny metadata fetches remain quiet (do not pass $true).
        self.assertIn('Fetch-File "$releaseUrl/polystrata-manifest.txt" $manifestPath', text)
        self.assertIn('Fetch-File "$releaseUrl/SHA256SUMS.txt" $sumsPath', text)

        # 3. POLYSTRATA_NO_PATH=1 completion message must not mislead users to run bare `polystrata --version`.
        m_done = re.search(
            r'Write-Host "Installed PolyStrata \$version -> \$dest"(.*?)\r?\n\}\r?\nfinally',
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m_done, "missing final installation completion block")
        assert m_done is not None
        done_block = m_done.group(1)
        m_branch = re.search(
            r"if \(\$env:POLYSTRATA_NO_PATH -eq '1'\)\s*\{(.*?)\}\s*else\s*\{(.*?)\}",
            done_block,
            re.DOTALL,
        )
        self.assertIsNotNone(m_branch, f"expected explicit if/else for POLYSTRATA_NO_PATH=1 in: {done_block!r}")
        assert m_branch is not None
        before_if = done_block[:m_branch.start()]
        no_path_branch, default_branch = m_branch.group(1), m_branch.group(2)
        self.assertNotIn("Run: polystrata --version", before_if)
        self.assertNotIn("Run: polystrata --version", no_path_branch)
        self.assertIn("PATH was not modified", no_path_branch)
        self.assertIn("polystrata.cmd", no_path_branch)
        self.assertIn('Run: & `"$cmdFull`" --version', no_path_branch)
        self.assertIn("Next steps:", no_path_branch)
        self.assertIn('& `"$cmdFull`" setup --yes -d', no_path_branch)
        self.assertIn(r'& `"$cmdFull`" serve C:\path\to\model.gguf -d', no_path_branch)
        self.assertIn('& `"$cmdFull`" claude', no_path_branch)
        self.assertNotIn("polystrata setup", no_path_branch)
        self.assertIn("Run: polystrata --version", default_branch)
        self.assertIn("Next steps:", default_branch)
        self.assertIn("polystrata setup --yes -d", default_branch)
        self.assertIn(r"polystrata serve C:\path\to\model.gguf -d", default_branch)
        self.assertIn("polystrata claude", default_branch)

        # 4. Structural delimiter balance check (handling PowerShell $(...) subexpressions) + optional real PowerShell parse.
        stack: list[str] = []
        pairs = {"}": "{", ")": "(", "]": "["}
        for lineno, line in enumerate(text.splitlines(), 1):
            modes: list[str] = ["code"]
            i = 0
            while i < len(line):
                mode = modes[-1]
                ch = line[i]
                if mode == "sq":
                    if ch == "'":
                        if i + 1 < len(line) and line[i + 1] == "'":
                            i += 2
                            continue
                        modes.pop()
                    i += 1
                    continue
                if mode == "dq":
                    if ch == "`":
                        i += 2
                        continue
                    if ch == "$" and i + 1 < len(line) and line[i + 1] == "(":
                        modes.append("subexpr")
                        stack.append("$(")
                        i += 2
                        continue
                    if ch == '"':
                        modes.pop()
                    i += 1
                    continue
                # code or subexpr mode
                if ch == "#":
                    break
                if ch == "'":
                    modes.append("sq")
                elif ch == '"':
                    modes.append("dq")
                elif ch in "{([":
                    stack.append(ch)
                elif ch in "})]":
                    if ch == ")" and mode == "subexpr" and stack and stack[-1] == "$(":
                        stack.pop()
                        modes.pop()
                    else:
                        self.assertTrue(stack and stack[-1] == pairs[ch], f"unmatched {ch!r} on line {lineno}")
                        stack.pop()
                i += 1
            self.assertEqual(modes, ["code"], f"unclosed string/subexpr on line {lineno}: {line}")
        self.assertEqual(stack, [], f"unclosed PowerShell delimiters: {stack}")

        ps_bin = shutil.which("pwsh") or shutil.which("powershell")
        if ps_bin:
            parse_cmd = (
                "$errs = $null; "
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{str(INSTALL_PS1)}', [ref]$null, [ref]$errs); "
                "if ($errs.Count -gt 0) { $errs | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
            )
            res = subprocess.run([ps_bin, "-NoProfile", "-Command", parse_cmd], capture_output=True, text=True, timeout=60)
            self.assertEqual(res.returncode, 0, f"PowerShell syntax parse failed: {res.stderr}")

    def test_upstream_installers_untouched(self) -> None:
        for rel in ("tools/packaging/install.sh", "tools/packaging/install.ps1", "START-HERE.bat"):
            self.assertTrue((REPO_ROOT / rel).is_file(), f"missing upstream file: {rel}")
        if (REPO_ROOT / ".git").exists():
            res = subprocess.run(
                [
                    "git", "-C", str(REPO_ROOT), "diff", "--name-only", "origin/main", "--",
                    "tools/packaging/install.sh", "tools/packaging/install.ps1", "START-HERE.bat",
                ],
                capture_output=True, text=True,
            )
            if res.returncode == 0:
                self.assertEqual(res.stdout.strip(), "", f"upstream installer modified: {res.stdout}")


class CompletionsTests(unittest.TestCase):
    REQUIRED_CMDS = ("setup", "serve", "stop", "status", "chat", "benchmark", "tune", "claude", "codex", "opencode", "doctor", "update")
    REQUIRED_FLAGS = (
        "--list-models", "--model", "--port", "--url", "--api-key", "--version", "--json", "--dry-run", "--check", "--help",
        "--family", "--gguf-dir", "--models-dir", "--data-dir", "--context", "--vision", "--no-start", "--host",
        "--gpu", "--gpus", "--kv", "--mmproj", "--draft", "--no-draft",
        "--daemon", "--timeout", "--all", "--no-auto-start", "--markdown",
        "--fast", "--preset",
    )

    def test_all_four_completions_present_and_cover_cli(self) -> None:
        for fname in ("polystrata.bash", "_polystrata", "polystrata.fish", "polystrata.ps1"):
            path = COMPLETIONS / fname
            self.assertTrue(path.is_file(), f"missing completion: {path}")
            text = path.read_text(encoding="utf-8")
            for cmd in self.REQUIRED_CMDS:
                self.assertIn(cmd, text, f"{fname} missing command {cmd}")
            for flag in self.REQUIRED_FLAGS:
                expected = f"-l {flag.lstrip('-')}" if fname.endswith(".fish") else flag
                self.assertIn(expected, text, f"{fname} missing flag {flag}")
            self.assertIn("minicpmo", text, f"{fname} missing minicpmo family completion")
        self.assertTrue((COMPLETIONS / "_polystrata").read_text(encoding="utf-8").startswith("#compdef polystrata"))
        bash_text = (COMPLETIONS / "polystrata.bash").read_text(encoding="utf-8")
        # --json is boolean for doctor/update/connect/serve and only takes a file arg after benchmark
        self.assertNotIn("--prompt-tokens|--json)", bash_text)
        self.assertIn('if [ "$subcmd" = "benchmark" ]', bash_text)
        bash = shutil.which("bash")
        if bash:
            res = subprocess.run([bash, "-n", str(COMPLETIONS / "polystrata.bash")], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)


class HomebrewFormulaTests(unittest.TestCase):
    VALID_SHA = "a" * 64

    def test_update_formula_render_write_and_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_rb = Path(td) / "polystrata.rb"
            # Dry-run prints rendered formula without modifying template
            dry = subprocess.run(
                [
                    sys.executable, str(UPDATE_FORMULA),
                    "--version", "0.2.25",
                    "--sha256", self.VALID_SHA,
                    "--dry-run",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertIn('version "0.2.25"', dry.stdout)
            self.assertIn('url "https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.25/polystrata-macos-arm64.tar.gz"', dry.stdout)
            self.assertIn(f'sha256 "{self.VALID_SHA}"', dry.stdout)
            for snippet in (
                "polystrata setup --family qwen4 --yes -d",
                "polystrata serve /path/to/model.gguf -d",
                "polystrata claude",
                "polystrata status",
                "polystrata stop",
            ):
                self.assertIn(snippet, dry.stdout, f"rendered formula missing caveats snippet: {snippet}")

            # Write to temp path, then --check passes for 0.2.25 and fails for 0.2.26
            upd = subprocess.run(
                [
                    sys.executable, str(UPDATE_FORMULA),
                    "--version", "v0.2.25",
                    "--sha256", self.VALID_SHA.upper(),
                    "--out", str(out_rb),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(upd.returncode, 0, upd.stderr)
            chk_ok = subprocess.run(
                [
                    sys.executable, str(UPDATE_FORMULA),
                    "--formula", str(out_rb),
                    "--version", "0.2.25",
                    "--sha256", self.VALID_SHA,
                    "--check",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(chk_ok.returncode, 0, chk_ok.stderr)
            chk_stale = subprocess.run(
                [
                    sys.executable, str(UPDATE_FORMULA),
                    "--formula", str(out_rb),
                    "--version", "0.2.26",
                    "--sha256", self.VALID_SHA,
                    "--check",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(chk_stale.returncode, 1)

            ruby = shutil.which("ruby")
            if ruby:
                for target in (FORMULA_RB, out_rb):
                    r = subprocess.run([ruby, "-c", str(target)], capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, f"ruby -c {target}: {r.stderr}")

    def test_update_formula_rejects_bad_inputs(self) -> None:
        bad_cases = [
            ["--version", "0.2.25", "--sha256", "not-a-sha", "--dry-run"],
            ["--version", "0.2.25", "--sha256", "a" * 63, "--dry-run"],
            ["--version", "0.2.25", "--sha256", self.VALID_SHA, "--url", "http://example.com/a.tar.gz", "--dry-run"],
            ["--version", "0.2.25", "--sha256", self.VALID_SHA, "--url", 'https://example.com/"bad.tar.gz', "--dry-run"],
            ["--version", "0.2.25", "--sha256", self.VALID_SHA, "--url", "https://example.com/#{system('id')}/a.tar.gz", "--dry-run"],
            ["--version", "0.2.25", "--sha256", self.VALID_SHA, "--url", r"https://example.com/a\b.tar.gz", "--dry-run"],
            ["--version", "../bad", "--sha256", self.VALID_SHA, "--dry-run"],
        ]
        for args in bad_cases:
            res = subprocess.run([sys.executable, str(UPDATE_FORMULA), *args], capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, f"expected rejection for args={args}")


class WorkflowSecurityContractTests(unittest.TestCase):
    def _load(self, name: str) -> tuple[dict, str]:
        path = WORKFLOWS / name
        self.assertTrue(path.is_file(), f"missing workflow: {path}")
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        self.assertIsInstance(data, dict)
        # Ensure polystrata_names.py would not rewrite this workflow file.
        self.assertEqual(polystrata_names.rename(text), text, f"{name} fails polystrata_names check")
        return data, text

    def test_sign_macos_workflow_contracts(self) -> None:
        data, text = self._load("sign-macos-polystrata.yml")
        self.assertEqual(data["env"]["APPLE_CODESIGN_VERSION"], "0.29.0")
        self.assertEqual(
            data["env"]["APPLE_CODESIGN_SHA256"],
            "dbe85cedd8ee4217b64e9a0e4c2aef92ab8bcaaa41f20bde99781ff02e600002",
        )
        self.assertIn("sha256sum -c", text)
        self.assertIn("MACOS_DEVELOPER_ID_P12_BASE64", text)
        self.assertIn("MACOS_DEVELOPER_ID_PASSWORD", text)
        self.assertIn("MACOS_NOTARY_KEY_JSON", text)
        self.assertIn("tr -d '[:space:]'", text)
        self.assertIn("notary-submit", text)
        self.assertIn("zip -yqr", text)
        self.assertIn("Failed to parse Apple notarization submission ID", text)
        self.assertIn("polystrata-manifest.txt", text)
        self.assertIn("SHA256SUMS.txt", text)
        self.assertIn("umask 077", text)
        self.assertIn("::notice::", text)
        self.assertEqual(data["jobs"]["validate"]["runs-on"], "ubuntu-24.04")
        self.assertEqual(data["jobs"]["sign"]["runs-on"], "ubuntu-24.04")
        cleanup_steps = [
            s for s in data["jobs"]["sign"]["steps"]
            if s.get("if") == "always()" and "rm -rf" in str(s.get("run", "")) and "signing" in str(s.get("run", ""))
        ]
        self.assertTrue(cleanup_steps, "must always remove temporary signing keys")

    def test_homebrew_tap_workflow_contracts(self) -> None:
        data, text = self._load("homebrew-tap.yml")
        triggers = data.get("on", data.get(True))
        self.assertEqual(set(triggers), {"release", "workflow_dispatch", "pull_request"})
        self.assertEqual(triggers["release"]["types"], ["published", "released"])
        self.assertTrue(triggers["workflow_dispatch"]["inputs"]["dry_run"]["default"])
        self.assertEqual(data["permissions"], {"contents": "read"})
        self.assertEqual(triggers["workflow_dispatch"]["inputs"]["tap_repo"]["default"], "simplexai-labs/homebrew-tap")
        self.assertEqual(triggers["workflow_dispatch"]["inputs"]["tap_branch"]["default"], "main")
        self.assertIsNone(
            re.search(r"inputs\.[A-Za-z0-9_]+\s*[!=]=\s*(?:true|false)\b", text),
            "homebrew-tap.yml must not compare inputs.* against raw boolean literals",
        )
        self.assertIn("persist-credentials: false", text)
        self.assertIn("HOMEBREW_TAP_TOKEN", text)
        self.assertNotIn("x-access-token:${HOMEBREW_TAP_TOKEN}@", text, "token must never be embedded in git remote URL")
        self.assertNotIn('-c "http.https://github.com/.extraheader=', text, "token must not be passed in git argv")
        self.assertIn("GIT_CONFIG_COUNT=2", text)
        self.assertIn('GIT_CONFIG_VALUE_0=""', text)
        self.assertIn("ls-remote --heads --exit-code", text)
        self.assertIn("github.event.release.prerelease", text)
        self.assertIn('if [ -z "$sha" ] && gh release download', text)
        self.assertIn("polystrata-manifest.txt", text)
        self.assertIn('push origin "HEAD:$TAP_BRANCH"', text)
        self.assertIn("::notice::", text)
        self.assertIn("update_formula.py", text)

        gate_step = next(s for s in data["jobs"]["publish"]["steps"] if s.get("id") == "gate")
        self.assertEqual(gate_step.get("shell"), "bash")
        gate_env = gate_step.get("env") or {}
        self.assertEqual(gate_env.get("GH_TOKEN"), "${{ github.token }}")
        gate_run = str(gate_step.get("run", ""))
        self.assertIn("simplexai-labs/PolyStrata", gate_run)
        self.assertIn("releases/latest", gate_run)
        self.assertIn("$'\\n'", gate_run)
        self.assertIn("$'\\r'", gate_run)
        self.assertIn("Invalid dry_run value", gate_run)
        self.assertIn("[[", gate_run)
        self.assertIn("=~", gate_run)
        self.assertNotIn("grep -Eq", gate_run)

        bash = shutil.which("bash")
        self.assertIsNotNone(bash, "bash is required to validate homebrew-tap.yml snippets")
        assert bash is not None
        base_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}

        m_dry = re.search(
            r'if \[ "\$EVENT_NAME" = "workflow_dispatch" \]; then\n.*?^\s*fi$',
            gate_run,
            re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(m_dry, "missing fail-closed workflow_dispatch INPUT_DRY_RUN block in gate step")
        assert m_dry is not None
        dry_snippet = "set -euo pipefail\n" + m_dry.group(0) + "\n"

        with tempfile.TemporaryDirectory(prefix="ps-hb-gate-") as td:
            td_path = Path(td)
            gh_out = td_path / "github_output"

            # 1. dry_run=true skips cleanly with ready=false and rc 0
            gh_out.write_text("", encoding="utf-8")
            r_true = subprocess.run(
                [bash, "-c", dry_snippet],
                env={**base_env, "EVENT_NAME": "workflow_dispatch", "INPUT_DRY_RUN": "true", "GITHUB_OUTPUT": str(gh_out)},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_true.returncode, 0, r_true.stdout + r_true.stderr)
            self.assertIn("::notice::", r_true.stdout)
            self.assertEqual(gh_out.read_text(encoding="utf-8"), "ready=false\n")

            # 2. dry_run=false passes through with rc 0 and does not write ready=false
            gh_out.write_text("", encoding="utf-8")
            r_false = subprocess.run(
                [bash, "-c", dry_snippet],
                env={**base_env, "EVENT_NAME": "workflow_dispatch", "INPUT_DRY_RUN": "false", "GITHUB_OUTPUT": str(gh_out)},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_false.returncode, 0, r_false.stdout + r_false.stderr)
            self.assertEqual(gh_out.read_text(encoding="utf-8"), "")

            # 3. Malformed dry_run values fail closed with non-zero rc and ::error::
            for bad_dry in ("", "0", "yes", "FALSE", "false\nfoo=bar"):
                gh_out.write_text("", encoding="utf-8")
                r_bad = subprocess.run(
                    [bash, "-c", dry_snippet],
                    env={**base_env, "EVENT_NAME": "workflow_dispatch", "INPUT_DRY_RUN": bad_dry, "GITHUB_OUTPUT": str(gh_out)},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r_bad.returncode, 0, f"dry_run guard accepted malformed value {bad_dry!r}")
                combined = r_bad.stdout + r_bad.stderr
                self.assertIn("::error::", combined)
                self.assertNotIn("foo=bar", combined)
                self.assertEqual(gh_out.read_text(encoding="utf-8"), "")

            # 4. Full gate execution with fake gh CLI: newline rejection, fork guard, non-downgrade latest guard
            if os.name != "nt":
                fake_bin = td_path / "fake-bin"
                fake_bin.mkdir()
                fake_gh = fake_bin / "gh"
                fake_gh.write_text(
                    "#!/bin/sh\n"
                    'if [ "$#" -ne 4 ] || [ "$1" != "api" ] || [ "$2" != "repos/simplexai-labs/PolyStrata/releases/latest" ] || [ "$3" != "--jq" ] || [ "$4" != ".tag_name" ]; then\n'
                    '  echo "unexpected gh args: $*" >&2\n'
                    "  exit 99\n"
                    "fi\n"
                    'if [ "${FAKE_GH_RC:-0}" != "0" ]; then\n'
                    '  echo "HTTP 500" >&2\n'
                    '  exit "${FAKE_GH_RC}"\n'
                    "fi\n"
                    'printf "%s\\n" "${FAKE_GH_LATEST:-}"\n',
                    encoding="utf-8",
                )
                fake_gh.chmod(0o755)
                gate_path = f"{fake_bin}{os.pathsep}{base_env['PATH']}"

                def _run_gate(**overrides: str) -> tuple[subprocess.CompletedProcess[str], str]:
                    gh_out.write_text("", encoding="utf-8")
                    env = {
                        **base_env,
                        "PATH": gate_path,
                        "GITHUB_OUTPUT": str(gh_out),
                        "GITHUB_REPOSITORY": "simplexai-labs/PolyStrata",
                        "EVENT_NAME": "release",
                        "INPUT_TAG": "",
                        "RELEASE_TAG_EVENT": "v0.2.20-poly.20",
                        "IS_PRERELEASE": "false",
                        "INPUT_TAP": "simplexai-labs/homebrew-tap",
                        "INPUT_TAP_BRANCH": "main",
                        "INPUT_DRY_RUN": "",
                        "HAS_TAP_TOKEN": "true",
                        "FAKE_GH_RC": "0",
                        "FAKE_GH_LATEST": "v0.2.20-poly.20",
                    }
                    env.update(overrides)
                    res = subprocess.run([bash, "-c", gate_run], env=env, capture_output=True, text=True)
                    return res, gh_out.read_text(encoding="utf-8")

                # Newline/CR injection in INPUT_TAG, INPUT_TAP, INPUT_TAP_BRANCH rejected
                for k, bad_v in (
                    ("INPUT_TAG", "v0.2.20-poly.20\nready=true"),
                    ("INPUT_TAG", "v0.2.20-poly.20\r"),
                    ("INPUT_TAP", "simplexai-labs/homebrew-tap\nfoo=bar"),
                    ("INPUT_TAP_BRANCH", "main\nfoo=bar"),
                ):
                    r_inj, out_inj = _run_gate(EVENT_NAME="workflow_dispatch", INPUT_DRY_RUN="false", **{k: bad_v})
                    self.assertNotEqual(r_inj.returncode, 0, f"gate accepted {k}={bad_v!r}")
                    self.assertIn("::error::", r_inj.stdout + r_inj.stderr)
                    self.assertEqual(out_inj, "")

                # Newline/CR injection in RELEASE_TAG_EVENT rejected
                r_ev_inj, out_ev_inj = _run_gate(RELEASE_TAG_EVENT="v0.2.20-poly.20\nready=true")
                self.assertNotEqual(r_ev_inj.returncode, 0, "gate accepted newline in RELEASE_TAG_EVENT")
                self.assertIn("::error::", r_ev_inj.stdout + r_ev_inj.stderr)
                self.assertEqual(out_ev_inj, "")

                # Fork / non-canonical repo skips cleanly on both release and workflow_dispatch
                r_fork, out_fork = _run_gate(GITHUB_REPOSITORY="someone/PolyStrata")
                self.assertEqual(r_fork.returncode, 0, r_fork.stdout + r_fork.stderr)
                self.assertIn("::notice::", r_fork.stdout)
                self.assertEqual(out_fork, "ready=false\n")

                r_fork_disp, out_fork_disp = _run_gate(
                    GITHUB_REPOSITORY="other-org/PolyStrata",
                    EVENT_NAME="workflow_dispatch",
                    INPUT_DRY_RUN="false",
                    INPUT_TAG="v0.2.20-poly.20",
                )
                self.assertEqual(r_fork_disp.returncode, 0, r_fork_disp.stdout + r_fork_disp.stderr)
                self.assertIn("::notice::", r_fork_disp.stdout)
                self.assertEqual(out_fork_disp, "ready=false\n")

                # Prerelease flag and prerelease-named tag both skip cleanly
                r_pre, out_pre = _run_gate(IS_PRERELEASE="true")
                self.assertEqual(r_pre.returncode, 0, r_pre.stdout + r_pre.stderr)
                self.assertEqual(out_pre, "ready=false\n")

                r_pre_tag, out_pre_tag = _run_gate(RELEASE_TAG_EVENT="v0.2.20-rc.1", IS_PRERELEASE="false")
                self.assertEqual(r_pre_tag.returncode, 0, r_pre_tag.stdout + r_pre_tag.stderr)
                self.assertEqual(out_pre_tag, "ready=false\n")

                # Older release (not current latest) skips cleanly to prevent downgrade
                r_old, out_old = _run_gate(RELEASE_TAG_EVENT="v0.2.20-poly.19", FAKE_GH_LATEST="v0.2.20-poly.20")
                self.assertEqual(r_old.returncode, 0, r_old.stdout + r_old.stderr)
                self.assertIn("prevent downgrade", r_old.stdout)
                self.assertEqual(out_old, "ready=false\n")

                # Transient gh api error (preserving stderr) or empty/null response fails closed
                for label, extra in (
                    ("api-error", {"FAKE_GH_RC": "1"}),
                    ("empty", {"FAKE_GH_LATEST": ""}),
                    ("null", {"FAKE_GH_LATEST": "null"}),
                ):
                    r_err, out_err = _run_gate(**extra)
                    self.assertNotEqual(r_err.returncode, 0, f"expected fail-closed for {label}")
                    self.assertIn("::error::", r_err.stdout + r_err.stderr)
                    if label == "api-error":
                        self.assertIn("HTTP 500", r_err.stderr)
                    self.assertEqual(out_err, "")

                # Matching current latest stable release passes with ready=true and defaults empty INPUT_TAP/INPUT_TAP_BRANCH
                r_ok, out_ok = _run_gate(INPUT_TAP="", INPUT_TAP_BRANCH="")
                self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
                self.assertIn("tag=v0.2.20-poly.20\n", out_ok)
                self.assertIn("tap_repo=simplexai-labs/homebrew-tap\n", out_ok)
                self.assertIn("tap_branch=main\n", out_ok)
                self.assertIn("ready=true\n", out_ok)

                # Manual workflow_dispatch allows targeting an older tag (for rollback)
                r_disp, out_disp = _run_gate(
                    EVENT_NAME="workflow_dispatch",
                    INPUT_DRY_RUN="false",
                    INPUT_TAG="v0.2.20-poly.19",
                    FAKE_GH_LATEST="v0.2.20-poly.20",
                )
                self.assertEqual(r_disp.returncode, 0, r_disp.stdout + r_disp.stderr)
                self.assertIn("tag=v0.2.20-poly.19\n", out_disp)
                self.assertIn("ready=true\n", out_disp)

    def test_docker_images_workflow_contracts(self) -> None:
        data, text = self._load("docker-images.yml")
        triggers = data.get("on", data.get(True))
        self.assertEqual(set(triggers), {"push", "workflow_dispatch", "pull_request"})
        self.assertEqual(data["env"]["IMAGE"], "ghcr.io/simplexai-labs/polystrata")
        self.assertEqual(data["permissions"], {"contents": "read"})
        self.assertEqual(data["jobs"]["validate"]["permissions"], {"contents": "read"})
        self.assertEqual(data["jobs"]["image"]["permissions"], {"contents": "read", "packages": "write"})
        self.assertIn("pull_request", data["jobs"]["plan"]["if"])
        self.assertIn("simplexai-labs/PolyStrata", data["jobs"]["plan"]["if"])
        self.assertIn("pull_request", data["jobs"]["image"]["if"])
        self.assertIn("has_flavors", data["jobs"]["image"]["if"])
        # Validate job must never docker login or push
        validate_text = "\n".join(str(s.get("run", "")) for s in data["jobs"]["validate"]["steps"])
        self.assertNotIn("docker login", validate_text)
        self.assertNotIn("docker push", validate_text)
        # Push guard, safe quoted fetch-engines args, and top-level version/latest tags present
        self.assertIn("simplexai-labs/PolyStrata", text)
        self.assertIn('python3 tools/docker/fetch-engines.py "$@"', text)
        self.assertNotIn("fetch-engines.py $args", text)
        self.assertIn("has_flavors=false", text)
        self.assertIn('docker tag "$src_img" "$TARGET_IMAGE:$VERSION_TAG"', text)
        self.assertIn('docker tag "$src_img" "$TARGET_IMAGE:latest"', text)
        self.assertFalse(triggers["workflow_dispatch"]["inputs"]["push"]["default"])

    def test_release_polystrata_workflow_contracts(self) -> None:
        data, text = self._load("release-polystrata.yml")
        triggers = data.get("on", data.get(True))
        self.assertEqual(set(triggers), {"workflow_dispatch"})
        inputs = triggers["workflow_dispatch"]["inputs"]
        self.assertEqual(
            set(inputs),
            {"release_tag", "ref", "include_linux_aarch64", "include_linux_hip", "run_macos_sign", "dry_run"},
        )
        self.assertTrue(inputs["release_tag"]["required"])
        self.assertEqual(inputs["ref"]["default"], "main")
        self.assertIs(inputs["include_linux_aarch64"]["default"], True)
        self.assertIs(inputs["include_linux_hip"]["default"], False)
        self.assertIs(inputs["run_macos_sign"]["default"], True)
        self.assertIs(inputs["dry_run"]["default"], True)

        self.assertEqual(data["permissions"], {"contents": "read"})
        jobs = data["jobs"]
        self.assertEqual(
            set(jobs),
            {
                "plan",
                "build-linux-cuda13",
                "build-linux-aarch64-cuda13",
                "build-macos-metal",
                "build-windows-cuda13",
                "build-linux-hip",
                "assemble",
                "publish",
            },
        )
        for job_name, job in jobs.items():
            expected_perms = {"contents": "write"} if job_name == "publish" else {"contents": "read"}
            self.assertEqual(job.get("permissions"), expected_perms, f"{job_name} permissions mismatch")
            for step in job.get("steps", []):
                uses = str(step.get("uses", ""))
                if uses.startswith("actions/checkout"):
                    with_cfg = step.get("with") or {}
                    self.assertIs(
                        with_cfg.get("persist-credentials"),
                        False,
                        f"{job_name} checkout must set persist-credentials: false",
                    )
                    self.assertNotIn(
                        "inputs.",
                        str(with_cfg.get("ref", "")),
                        f"{job_name} checkout ref must not reference inputs.* directly",
                    )
                run_script = str(step.get("run", ""))
                self.assertNotIn(
                    "${{ inputs.",
                    run_script,
                    f"{job_name} step {step.get('name')!r} must pass inputs via env:, not inside run:",
                )

        # Repository guards on publish and live signing, plus normalized boolean contracts
        self.assertIn("github.repository == 'simplexai-labs/PolyStrata'", str(jobs["publish"]["if"]))
        self.assertIn("needs.plan.outputs.dry_run == 'false'", str(jobs["publish"]["if"]))
        self.assertIsNone(
            re.search(r"inputs\.[A-Za-z0-9_]+\s*[!=]=\s*(?:true|false)\b", text),
            "release-polystrata.yml must not compare inputs.* against raw boolean literals (workflow_dispatch CLI supplies strings)",
        )
        plan_outputs = jobs["plan"]["outputs"]
        self.assertEqual(plan_outputs.get("dry_run"), "${{ steps.resolve.outputs.dry_run }}")
        self.assertEqual(plan_outputs.get("run_macos_sign"), "${{ steps.resolve.outputs.run_macos_sign }}")
        assemble_steps = {str(s.get("name", "")): s for s in jobs["assemble"]["steps"]}
        assemble_text = "\n".join(str(s.get("run", "")) for s in jobs["assemble"]["steps"])
        self.assertIn('[ "$GITHUB_REPOSITORY" = "simplexai-labs/PolyStrata" ]', assemble_text)
        self.assertEqual(
            (assemble_steps["Summary"].get("env") or {}).get("DRY_RUN"),
            "${{ needs.plan.outputs.dry_run }}",
        )

        # Explicit shell: bash, no grep -Eq, and real newline-injection rejection checks in plan & publish
        plan_step = next(s for s in jobs["plan"]["steps"] if "Validate tag, ref" in str(s.get("name", "")))
        publish_step = next(s for s in jobs["publish"]["steps"] if "Create or update Pre-release" in str(s.get("name", "")))
        plan_run = str(plan_step.get("run", ""))
        publish_run = str(publish_step.get("run", ""))
        self.assertEqual(plan_step.get("shell"), "bash")
        self.assertEqual(publish_step.get("shell"), "bash")
        self.assertNotIn("grep -Eq", plan_run)
        self.assertNotIn("grep -Eq", publish_run)
        for label, script in (("plan", plan_run), ("publish", publish_run)):
            self.assertIn("[[", script, f"{label} must use bash [[ ... =~ ... ]]")
            self.assertIn("=~", script, f"{label} must use bash =~ regex matching")
            self.assertIn("$'\\n'", script, f"{label} must reject embedded newlines")
            self.assertIn("$'\\r'", script, f"{label} must reject carriage returns")

        bash = shutil.which("bash")
        self.assertIsNotNone(bash, "bash is required to validate workflow snippets")
        assert bash is not None
        base_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        valid_sha = "a" * 40

        plan_prefix = plan_run.split('version="${INPUT_TAG#v}"', 1)[0]
        for good_tag in ("v0.2.20-poly.1", "v0.2.20-poly.20-rc.1", "v0.2.20-poly.20-dryrun"):
            self.assertEqual(
                subprocess.run([bash, "-c", plan_prefix], env={**base_env, "INPUT_TAG": good_tag, "INPUT_REF": "main"}, capture_output=True, text=True).returncode,
                0,
                f"plan validation rejected valid tag {good_tag!r}",
            )
        for bad_tag, bad_ref in (
            ("v0.2.20-poly.1\nresolved_sha=deadbeef", "main"),
            ("v0.2.20-poly.1\r", "main"),
            ("v0.2.20-poly.20-", "main"),
            ("v0.2.20-poly.20.", "main"),
            ("v0.2.20..poly.20", "main"),
            ("v0.2.20-poly.1", "main\nfoo=bar"),
            ("v0.2.20-poly.1", "main\r"),
        ):
            r = subprocess.run([bash, "-c", plan_prefix], env={**base_env, "INPUT_TAG": bad_tag, "INPUT_REF": bad_ref}, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, f"plan validation accepted ({bad_tag!r}, {bad_ref!r})")

        plan_after_rev_parse = plan_run.split("resolved_sha=$(git rev-parse FETCH_HEAD)\n", 1)[1]
        plan_sha_part, plan_after_sha = plan_after_rev_parse.split('case "${INPUT_DRY_RUN:-}"', 1)
        plan_sha_block = "set -euo pipefail\n" + plan_sha_part
        self.assertEqual(
            subprocess.run([bash, "-c", plan_sha_block], env={**base_env, "resolved_sha": valid_sha}, capture_output=True, text=True).returncode,
            0,
        )
        for bad_sha in (f"{valid_sha}\nfoo=bar", f"{valid_sha}\r", "deadbeef"):
            r = subprocess.run([bash, "-c", plan_sha_block], env={**base_env, "resolved_sha": bad_sha}, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, f"plan resolved_sha accepted {bad_sha!r}")

        plan_step_env = plan_step.get("env") or {}
        self.assertEqual(plan_step_env.get("INPUT_DRY_RUN"), "${{ inputs.dry_run }}")
        self.assertEqual(plan_step_env.get("INPUT_RUN_MACOS_SIGN"), "${{ inputs.run_macos_sign }}")
        self.assertEqual(plan_step_env.get("INPUT_INCLUDE_AARCH64"), "${{ inputs.include_linux_aarch64 }}")
        self.assertEqual(plan_step_env.get("INPUT_INCLUDE_HIP"), "${{ inputs.include_linux_hip }}")
        self.assertIn('if [ "$dry_run" = "false" ]', plan_run)
        self.assertNotIn('[ "$INPUT_DRY_RUN" != "true" ]', plan_run)
        self.assertIn('echo "dry_run=$dry_run"', plan_run)
        self.assertIn('echo "run_macos_sign=$run_macos_sign"', plan_run)

        plan_bool_part, _ = plan_after_sha.split('if [ "$dry_run" = "false" ]', 1)
        plan_bool_block = (
            'set -euo pipefail\n'
            'case "${INPUT_DRY_RUN:-}"'
            + plan_bool_part
            + '\nprintf "dry_run=%s\\nrun_macos_sign=%s\\ninclude_linux_aarch64=%s\\ninclude_linux_hip=%s\\nhip_families=%s\\n" '
              '"$dry_run" "$run_macos_sign" "$include_linux_aarch64" "$include_linux_hip" "$hip_families"\n'
        )
        expected_hip_all = '["rdna4","rdna3","igpu","rdna2","rdna1"]'
        for dry_val in ("true", "false"):
            for sign_val in ("true", "false"):
                for aarch64_val in ("true", "false"):
                    for hip_val in ("true", "false"):
                        r = subprocess.run(
                            [bash, "-c", plan_bool_block],
                            env={
                                **base_env,
                                "INPUT_DRY_RUN": dry_val,
                                "INPUT_RUN_MACOS_SIGN": sign_val,
                                "INPUT_INCLUDE_AARCH64": aarch64_val,
                                "INPUT_INCLUDE_HIP": hip_val,
                            },
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(
                            r.returncode,
                            0,
                            f"plan bool normalization rejected ({dry_val!r}, {sign_val!r}, {aarch64_val!r}, {hip_val!r}): {r.stdout + r.stderr}",
                        )
                        expected_hip = expected_hip_all if hip_val == "true" else "[]"
                        self.assertEqual(
                            r.stdout,
                            (
                                f"dry_run={dry_val}\n"
                                f"run_macos_sign={sign_val}\n"
                                f"include_linux_aarch64={aarch64_val}\n"
                                f"include_linux_hip={hip_val}\n"
                                f"hip_families={expected_hip}\n"
                            ),
                            f"unexpected normalized outputs for ({dry_val!r}, {sign_val!r}, {aarch64_val!r}, {hip_val!r})",
                        )
        valid_bool_env = {
            **base_env,
            "INPUT_DRY_RUN": "true",
            "INPUT_RUN_MACOS_SIGN": "true",
            "INPUT_INCLUDE_AARCH64": "true",
            "INPUT_INCLUDE_HIP": "false",
        }
        for env_key in ("INPUT_DRY_RUN", "INPUT_RUN_MACOS_SIGN", "INPUT_INCLUDE_AARCH64", "INPUT_INCLUDE_HIP"):
            for bad_val in ("", "0", "1", "yes", "True", "ture", "FALSE", "false\nfoo=bar", "true\r"):
                r_bad = subprocess.run(
                    [bash, "-c", plan_bool_block],
                    env={**valid_bool_env, env_key: bad_val},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(
                    r_bad.returncode,
                    0,
                    f"plan bool normalization accepted invalid {env_key}={bad_val!r}",
                )
                combined = r_bad.stdout + r_bad.stderr
                self.assertIn("::error::", combined)
                self.assertNotIn("foo=bar", combined)

        publish_prefix = publish_run.split('err_file="$RUNNER_TEMP/gh-release-view.err"', 1)[0]
        for good_tag in ("v0.2.20-poly.1", "v0.2.20-poly.20-rc.1", "v0.2.20-poly.20-dryrun"):
            self.assertEqual(
                subprocess.run([bash, "-c", publish_prefix], env={**base_env, "RELEASE_TAG": good_tag, "RESOLVED_SHA": valid_sha}, capture_output=True, text=True).returncode,
                0,
                f"publish validation rejected valid tag {good_tag!r}",
            )
        for bad_tag, bad_sha in (
            ("v0.2.20-poly.1\nresolved_sha=deadbeef", valid_sha),
            ("v0.2.20-poly.1\r", valid_sha),
            ("v0.2.20-poly.20-", valid_sha),
            ("v0.2.20-poly.20.", valid_sha),
            ("v0.2.20..poly.20", valid_sha),
            ("v0.2.20-poly.1", f"{valid_sha}\nfoo=bar"),
            ("v0.2.20-poly.1", f"{valid_sha}\r"),
        ):
            r = subprocess.run([bash, "-c", publish_prefix], env={**base_env, "RELEASE_TAG": bad_tag, "RESOLVED_SHA": bad_sha}, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, f"publish validation accepted ({bad_tag!r}, {bad_sha!r})")

        # Tag-commit mismatch guard in plan
        self.assertIn("git ls-remote --tags origin", plan_run)
        self.assertIn("existing_tag_sha", plan_run)
        self.assertIn("Refusing to mismatch tag and artifacts", plan_run)

        # Signing gate fails closed when secrets missing on live run; unused notary_configured removed
        self.assertNotIn("notary_configured", text)
        sign_gate_step = assemble_steps["Check macOS signing gate"]
        sign_gate_env = sign_gate_step.get("env") or {}
        self.assertEqual(sign_gate_env.get("DRY_RUN"), "${{ needs.plan.outputs.dry_run }}")
        self.assertEqual(sign_gate_env.get("RUN_MACOS_SIGN"), "${{ needs.plan.outputs.run_macos_sign }}")
        sign_gate_run = str(sign_gate_step.get("run", ""))
        self.assertIn('[ "$DRY_RUN" = "false" ]', sign_gate_run)
        self.assertNotIn('[ "$DRY_RUN" != "true" ]', sign_gate_run)
        self.assertIn("exit 1", sign_gate_run)
        for gated_name in (
            "Install pinned rcodesign",
            "Sign macOS archive with Developer ID",
            "Notarize signed macOS binaries (optional)",
        ):
            self.assertIn(
                "steps.sign_gate.outputs.ready == 'true'",
                str(assemble_steps[gated_name].get("if", "")),
                f"{gated_name} must guard on sign_gate.outputs.ready",
            )
        with tempfile.TemporaryDirectory(prefix="ps-sign-gate-") as td:
            gh_out = Path(td) / "github_output"
            for has_p12, has_pwd in (("false", "true"), ("true", "false"), ("false", "false")):
                r = subprocess.run(
                    [bash, "-c", sign_gate_run],
                    env={
                        **base_env,
                        "DRY_RUN": "false",
                        "RUN_MACOS_SIGN": "true",
                        "GITHUB_REPOSITORY": "simplexai-labs/PolyStrata",
                        "HAS_P12": has_p12,
                        "HAS_PWD": has_pwd,
                        "GITHUB_OUTPUT": str(gh_out),
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r.returncode, 0, f"sign_gate must fail closed for p12={has_p12}, pwd={has_pwd}")
                self.assertIn("MACOS_DEVELOPER_ID_P12_BASE64", r.stdout + r.stderr)
            r_ok = subprocess.run(
                [bash, "-c", sign_gate_run],
                env={
                    **base_env,
                    "DRY_RUN": "false",
                    "RUN_MACOS_SIGN": "true",
                    "GITHUB_REPOSITORY": "simplexai-labs/PolyStrata",
                    "HAS_P12": "true",
                    "HAS_PWD": "true",
                    "GITHUB_OUTPUT": str(gh_out),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            self.assertEqual(gh_out.read_text(encoding="utf-8"), "ready=true\n")

        # Non-prerelease overwrite guard, stale asset pruning, fresh notes, and no bare --latest on any gh call
        self.assertIn("isPrerelease", text)
        self.assertIn("--prerelease", text)
        self.assertIn("--latest=false", text)
        self.assertIn("strata-poly-windows-x64-hip-*", publish_run)
        self.assertIn("polystrata-linux-aarch64.tar.gz", publish_run)
        self.assertIn("polystrata-linux-aarch64.tar.gz.sha256", publish_run)
        self.assertIn("gh release delete-asset", publish_run)
        notes_pos = publish_run.find('cat > "$RUNNER_TEMP/prerelease-notes.md"')
        branch_pos = publish_run.find('if [ "$release_exists" = "true" ]; then')
        self.assertGreater(notes_pos, -1, "publish must generate prerelease-notes.md")
        self.assertLess(notes_pos, branch_pos, "prerelease-notes.md must be generated before create/update branch")
        publish_branch = publish_run[branch_pos:]
        self.assertIn('--notes-file "$RUNNER_TEMP/prerelease-notes.md"', publish_branch)
        self.assertLess(
            publish_branch.index("gh release upload"),
            publish_branch.index("gh release delete-asset"),
            "publish must upload replacement assets before pruning stale strata-poly-* assets",
        )
        exec_gh_lines = []
        logical_lines: list[str] = []
        buf = ""
        heredoc_end: str | None = None
        for raw_ln in publish_run.splitlines():
            stripped = raw_ln.strip()
            if heredoc_end is not None:
                if stripped == heredoc_end:
                    heredoc_end = None
                continue
            m_hd = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?", raw_ln)
            if m_hd:
                heredoc_end = m_hd.group(1)
                continue
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.endswith("\\"):
                buf += stripped[:-1] + " "
                continue
            logical_lines.append((buf + stripped).strip())
            buf = ""
        if buf:
            logical_lines.append(buf.strip())
        for logical in logical_lines:
            for seg in re.split(r"&&|\|\||;", logical):
                cmd = seg.strip()
                if re.match(r"^(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+)*gh\s+release\b", cmd):
                    exec_gh_lines.append(cmd)
        self.assertTrue(exec_gh_lines, "expected gh release commands in publish job")
        for ln in exec_gh_lines:
            self.assertNotRegex(ln, r"--latest(?!\s*=)", f"bare --latest found in publish command: {ln}")
        self.assertIn("--prerelease --latest=false", publish_run)

        # Pinned rcodesign, CMake, and Windows CUDA installer SHA-256 verification + always() cleanup
        self.assertEqual(data["env"]["APPLE_CODESIGN_VERSION"], "0.29.0")
        self.assertEqual(
            data["env"]["APPLE_CODESIGN_SHA256"],
            "dbe85cedd8ee4217b64e9a0e4c2aef92ab8bcaaa41f20bde99781ff02e600002",
        )
        self.assertEqual(data["env"]["CMAKE_VERSION"], "3.31.6")
        self.assertEqual(
            data["env"]["CMAKE_LINUX_X64_SHA256"],
            "5a1133ff103c71eb5120e2cc3de922733e7d8a26a98ae716397e8676adb367bf",
        )
        self.assertEqual(
            data["env"]["CUDA_WIN_INSTALLER_SHA256"],
            "00c03dcc82007bc1c323c50d64bc2c25bdcffb1846a187889a3b86f6a3050841",
        )
        self.assertIn("sha256sum -c", assemble_text)
        cleanup_steps = [
            s for s in jobs["assemble"]["steps"]
            if s.get("if") == "always()" and "rm -rf" in str(s.get("run", "")) and "signing" in str(s.get("run", ""))
        ]
        self.assertTrue(cleanup_steps, "assemble must always remove temporary signing keys")

        # Runner, container pins, and explicit bash shell default for container jobs
        self.assertEqual(jobs["build-linux-cuda13"]["container"], "nvidia/cuda:13.0.2-devel-ubuntu22.04")
        self.assertEqual(jobs["build-linux-cuda13"]["defaults"]["run"]["shell"], "bash")
        self.assertEqual(jobs["build-linux-aarch64-cuda13"]["runs-on"], "ubuntu-24.04-arm")
        self.assertEqual(jobs["build-linux-aarch64-cuda13"]["container"], "nvidia/cuda:13.0.2-devel-ubuntu24.04")
        self.assertEqual(jobs["build-linux-aarch64-cuda13"]["defaults"]["run"]["shell"], "bash")
        self.assertIn(
            "needs.plan.outputs.include_linux_aarch64 == 'true'",
            str(jobs["build-linux-aarch64-cuda13"].get("if", "")),
        )
        self.assertEqual(jobs["build-macos-metal"]["runs-on"], "macos-26")
        mac_ccache_step = next(s for s in jobs["build-macos-metal"]["steps"] if s.get("id") == "ccache")
        self.assertTrue(
            str(mac_ccache_step["with"]["key"]).startswith("rel-ccache-macos26-metal-"),
            f"build-macos-metal ccache key must use rel-ccache-macos26-metal-: {mac_ccache_step['with']['key']!r}",
        )
        self.assertEqual(mac_ccache_step["with"]["restore-keys"], "rel-ccache-macos26-metal-")
        self.assertEqual(jobs["build-windows-cuda13"]["runs-on"], "windows-2022")
        self.assertEqual(jobs["build-linux-hip"]["container"], "rocm/dev-ubuntu-24.04:7.2.4-complete")
        self.assertEqual(jobs["build-linux-hip"]["defaults"]["run"]["shell"], "bash")
        self.assertEqual(jobs["build-linux-hip"]["strategy"]["max-parallel"], 3)

        # Cache statistics steps guard on ccache availability before calling ccache -s,
        # and all 5 build jobs split ccache restore/save so completed compiles persist even if packaging checks fail.
        for jname in (
            "build-linux-cuda13",
            "build-linux-aarch64-cuda13",
            "build-macos-metal",
            "build-windows-cuda13",
            "build-linux-hip",
        ):
            steps_by_id = {str(s.get("id", "")): s for s in jobs[jname]["steps"] if s.get("id")}
            restore_step = steps_by_id.get("ccache")
            self.assertIsNotNone(restore_step, f"{jname} must define id: ccache restore step")
            assert restore_step is not None
            self.assertEqual(restore_step.get("uses"), "actions/cache/restore@v4")
            build_step = steps_by_id.get("build")
            self.assertIsNotNone(build_step, f"{jname} must define id: build step")
            assert build_step is not None
            self.assertIn("compiled=true", str(build_step.get("run", "")))
            save_step = next((s for s in jobs[jname]["steps"] if s.get("name") == "Save ccache"), None)
            self.assertIsNotNone(save_step, f"{jname} must define Save ccache step")
            assert save_step is not None
            self.assertEqual(save_step.get("uses"), "actions/cache/save@v4")
            self.assertIs(save_step.get("continue-on-error"), True)
            save_if = str(save_step.get("if", ""))
            self.assertIn("always()", save_if)
            self.assertIn("steps.build.outputs.compiled == 'true'", save_if)
            self.assertIn("steps.ccache.outputs.cache-hit != 'true'", save_if)
            self.assertEqual(save_step["with"]["path"], ".ccache")
            self.assertEqual(save_step["with"]["key"], "${{ steps.ccache.outputs.cache-primary-key }}")
        for jname in ("build-linux-cuda13", "build-linux-aarch64-cuda13", "build-macos-metal", "build-linux-hip"):
            cache_step = next(s for s in jobs[jname]["steps"] if s.get("name") == "Cache statistics")
            cache_run = str(cache_step.get("run", ""))
            self.assertIn("command -v ccache", cache_run, f"{jname} Cache statistics must guard on ccache")
            self.assertLess(cache_run.index("command -v ccache"), cache_run.index("ccache -s"))
        win_cache_step = next(s for s in jobs["build-windows-cuda13"]["steps"] if s.get("name") == "Cache statistics")
        win_cache_run = str(win_cache_step.get("run", ""))
        self.assertIn("Get-Command ccache", win_cache_run, "build-windows-cuda13 Cache statistics must guard on ccache")
        self.assertLess(win_cache_run.index("Get-Command ccache"), win_cache_run.index("ccache -s"))

        # ccache + Windows --msvc-z7; never sccache
        self.assertIn("--compiler-launcher ccache", text)
        self.assertIn("--msvc-z7", text)
        self.assertNotIn("--compiler-launcher sccache", text)

        # plan hip_families JSON matches exact setup.POLY_HIP_FAMILIES list
        sys.path.insert(0, str(REPO_ROOT / "terminal"))
        import setup as poly_setup  # noqa: E402
        m_hip = re.search(r"hip_families='(\[[^\]]+\])'", plan_run)
        self.assertIsNotNone(m_hip, "plan must define non-empty hip_families JSON array")
        assert m_hip is not None
        self.assertEqual(json.loads(m_hip.group(1)), list(poly_setup.POLY_HIP_FAMILIES))

        # Per-platform verification gates
        win_install = str(next(s for s in jobs["build-windows-cuda13"]["steps"] if s.get("name") == "Install CUDA 13.0.2 Toolkit").get("run", ""))
        for subpkg in ("thrust_13.0", "nvvm_13.0", "nvptxcompiler_13.0"):
            self.assertIn(subpkg, win_install, f"Windows CUDA installer must include {subpkg}")
        self.assertNotIn("'cccl_13.0'", win_install)
        self.assertNotIn("'-n'", win_install)
        self.assertIn("0x{0:X8}", win_install)
        win_text = "\n".join(str(s.get("run", "")) for s in jobs["build-windows-cuda13"]["steps"])
        self.assertIn("Get-FileHash -Algorithm SHA256", win_text)
        self.assertIn("CUDA_WIN_INSTALLER_SHA256", win_text)
        self.assertLess(
            win_text.index("Get-FileHash -Algorithm SHA256"),
            win_text.index("Start-Process -FilePath $installer"),
        )
        for dll in ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"):
            self.assertIn(dll, win_text, f"Windows job must verify {dll}")
        win_build = str(next(s for s in jobs["build-windows-cuda13"]["steps"] if s.get("name") == "Build, verify, and package Windows CUDA 13").get("run", ""))
        self.assertIn("binary_deps.pe_imports", win_build)
        self.assertIn('required = {"cublas64_13.dll", "cublaslt64_13.dll"}', win_build)
        self.assertIn('for exe_name in ("strata-poly.exe", "strata-vision.exe"):', win_build)
        self.assertIn('for opt_name in ("strata-omni.exe",):', win_build)
        self.assertIn("if opt_path.is_file():", win_build)
        self.assertIn("binary_deps.pe_imports(opt_path)", win_build)
        self.assertIn('if "cudart64_13.dll" in imports:', win_build)
        self.assertIn('required.add("cudart64_13.dll")', win_build)

        # Execute the inline Windows CUDA 13 DLL verification snippet against synthetic PE64 binaries
        # to prove optional strata-omni.exe cudart64_13.dll detection works end-to-end.
        m_win_py = re.search(r"@'\r?\n(.*?)\r?\n'@\s*\|\s*python\s+-", win_build, re.DOTALL)
        self.assertIsNotNone(m_win_py, "missing inline Python CUDA 13 DLL verifier in build-windows-cuda13")
        assert m_win_py is not None
        win_py_script = m_win_py.group(1)
        if str(PACKAGING) not in sys.path:
            sys.path.insert(0, str(PACKAGING))
        from test_polystrata_bundles import _make_pe64_with_imports  # noqa: E402

        with tempfile.TemporaryDirectory(prefix="ps-win-cuda-dll-") as td:
            td_path = Path(td)
            stage_dir = td_path / "stage-win32-x64"
            stage_dir.mkdir()
            (stage_dir / "strata-poly.exe").write_bytes(_make_pe64_with_imports(["KERNEL32.dll", "cublas64_13.dll", "cublasLt64_13.dll"]))
            (stage_dir / "strata-vision.exe").write_bytes(_make_pe64_with_imports(["KERNEL32.dll", "cublas64_13.dll"]))

            zip_no_cudart = td_path / "no-cudart.zip"
            with zipfile.ZipFile(zip_no_cudart, "w") as zf:
                zf.writestr("polystrata-0.2.20-windows-x86_64/engine/cublas64_13.dll", b"dll")
                zf.writestr("polystrata-0.2.20-windows-x86_64/engine/cublasLt64_13.dll", b"dll")

            zip_with_cudart = td_path / "with-cudart.zip"
            with zipfile.ZipFile(zip_with_cudart, "w") as zf:
                zf.writestr("polystrata-0.2.20-windows-x86_64/engine/cublas64_13.dll", b"dll")
                zf.writestr("polystrata-0.2.20-windows-x86_64/engine/cublasLt64_13.dll", b"dll")
                zf.writestr("polystrata-0.2.20-windows-x86_64/engine/cudart64_13.dll", b"dll")

            # 1. Without optional strata-omni.exe: passes when cublas/cublasLt are present.
            r_no_omni = subprocess.run(
                [sys.executable, "-", str(zip_no_cudart), str(stage_dir)],
                input=win_py_script,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_no_omni.returncode, 0, r_no_omni.stdout + r_no_omni.stderr)
            self.assertIn("statically linked (not imported)", r_no_omni.stdout)
            self.assertIn("strata-poly.exe, strata-vision.exe", r_no_omni.stdout)

            # 2. With optional strata-omni.exe importing cudart64_13.dll: fails if cudart64_13.dll is missing from bundle.
            (stage_dir / "strata-omni.exe").write_bytes(_make_pe64_with_imports(["KERNEL32.dll", "cublas64_13.dll", "cudart64_13.dll"]))
            r_omni_miss = subprocess.run(
                [sys.executable, "-", str(zip_no_cudart), str(stage_dir)],
                input=win_py_script,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(r_omni_miss.returncode, 0, "expected failure when strata-omni.exe imports unbundled cudart64_13.dll")
            self.assertIn("cudart64_13.dll", r_omni_miss.stderr)

            # 3. With optional strata-omni.exe importing cudart64_13.dll and cudart64_13.dll bundled: passes.
            r_omni_ok = subprocess.run(
                [sys.executable, "-", str(zip_with_cudart), str(stage_dir)],
                input=win_py_script,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_omni_ok.returncode, 0, r_omni_ok.stdout + r_omni_ok.stderr)
            self.assertIn("dynamic (bundled)", r_omni_ok.stdout)
            self.assertIn("strata-omni.exe", r_omni_ok.stdout)

            # 4. Missing required executable (strata-vision.exe) still fails hard.
            (stage_dir / "strata-vision.exe").unlink()
            r_req_miss = subprocess.run(
                [sys.executable, "-", str(zip_with_cudart), str(stage_dir)],
                input=win_py_script,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(r_req_miss.returncode, 0, "expected failure when required strata-vision.exe is missing")
            self.assertIn("Missing staged Windows executable", r_req_miss.stderr)

        linux_install = str(next(s for s in jobs["build-linux-cuda13"]["steps"] if s.get("name") == "Install build tools").get("run", ""))
        apt_part = linux_install.split("apt-get clean", 1)[0]
        self.assertNotRegex(apt_part, r"\bcmake\b", "build-linux-cuda13 must not install distro cmake via apt")
        self.assertIn("CMAKE_LINUX_X64_SHA256", linux_install)
        self.assertIn("sha256sum -c", linux_install)
        self.assertIn("(3, 24)", linux_install)

        linux_text = "\n".join(str(s.get("run", "")) for s in jobs["build-linux-cuda13"]["steps"])
        self.assertIn("verify_poly_linux_artifact.sh", linux_text)
        self.assertIn("${poly_archive}.sha256", linux_text)
        self.assertIn("package_polystrata_bundle.py", linux_text)
        self.assertIn("--verify", linux_text)

        aarch64_text = "\n".join(str(s.get("run", "")) for s in jobs["build-linux-aarch64-cuda13"]["steps"])
        self.assertIn("uname -m", aarch64_text)
        self.assertIn("aarch64", aarch64_text)
        self.assertIn("(3, 24)", aarch64_text)
        self.assertIn("release 13.0", aarch64_text)
        self.assertIn("TARGET_PLATFORM=linux-aarch64", aarch64_text)
        self.assertIn("verify_poly_linux_artifact.sh", aarch64_text)
        self.assertIn("/usr/local/cuda/targets/sbsa-linux/lib", aarch64_text)
        self.assertIn('--cuda-lib-dir "$cuda_lib_dir"', aarch64_text)
        self.assertIn("--platform linux-aarch64", aarch64_text)
        self.assertIn("polystrata-linux-aarch64.tar.gz", aarch64_text)
        self.assertIn("--verify", aarch64_text)
        self.assertIn("${poly_archive}.sha256", aarch64_text)

        hip_text = "\n".join(str(s.get("run", "")) for s in jobs["build-linux-hip"]["steps"])
        self.assertIn("binary_deps.py", hip_text)
        self.assertIn("readelf -d", hip_text)
        self.assertIn("$ORIGIN/rocm/lib", hip_text)
        self.assertIn("env -u LD_LIBRARY_PATH ldd", hip_text)
        self.assertIn('env -u LD_LIBRARY_PATH "$smoke_dir/strata-poly" --help', hip_text)

        mac_text = "\n".join(str(s.get("run", "")) for s in jobs["build-macos-metal"]["steps"])
        self.assertIn("package_polystrata_macos.py", mac_text)
        self.assertIn("--verify", mac_text)
        mac_build = str(
            next(
                s for s in jobs["build-macos-metal"]["steps"]
                if s.get("name") == "Build, verify, and package macOS Metal"
            ).get("run", "")
        )
        for token in (
            "nm",
            "-mu",
            "_OBJC_CLASS_$_MTL4CommandQueueDescriptor",
            "_OBJC_CLASS_$_MTL4ArgumentTableDescriptor",
            "_OBJC_CLASS_$_MTL4CommitOptions",
            "strata-poly",
            "strata-vision",
            "strata-omni",
            "weak external",
            "binary_deps.macho_min_os",
        ):
            self.assertIn(token, mac_build, f"build-macos-metal build step missing {token!r}")
        self.assertLess(mac_build.index("binary_deps.macho_min_os"), mac_build.index("compiled=true"))
        self.assertLess(mac_build.index("compiled=true"), mac_build.index("package_polystrata_macos.py"))

        # Execute the inline macOS Metal 4 verifier snippet end-to-end against synthetic Mach-O stage
        # directories and a temporary fake `nm` tool on PATH.
        m_mac_py = re.search(
            r'python3\s+-\s+"[^"]*stage-darwin-arm64"\s+<<\'PY\'\r?\n(.*?)\r?\nPY(?:\r?\n|$)',
            mac_build,
            re.DOTALL,
        )
        self.assertIsNotNone(m_mac_py, "missing inline Python Metal 4 verifier in build-macos-metal")
        assert m_mac_py is not None
        mac_py_script = m_mac_py.group(1)
        compile(mac_py_script, "<mac-mtl4-gate>", "exec")

        if os.name != "nt":
            with tempfile.TemporaryDirectory(prefix="ps-mac-mtl4-gate-") as td:
                td_path = Path(td)
                fake_bin = td_path / "fake-bin"
                fake_bin.mkdir()
                fake_nm = fake_bin / "nm"
                fake_nm.write_text(
                    "#!/bin/sh\n"
                    'if [ "${LC_ALL:-}" != "C" ]; then\n'
                    '  echo "expected LC_ALL=C, got ${LC_ALL:-<unset>}" >&2\n'
                    "  exit 91\n"
                    "fi\n"
                    'if [ "${1:-}" != "-mu" ] || [ -z "${2:-}" ]; then\n'
                    '  echo "expected -mu <path>, got $*" >&2\n'
                    "  exit 92\n"
                    "fi\n"
                    'base=$(basename "$2")\n'
                    'if [ "${FAKE_NM_FAIL_BIN:-}" = "$base" ] || [ "${FAKE_NM_FAIL_BIN:-}" = "*" ]; then\n'
                    '  printf "%s\\n" "${FAKE_NM_ERR:-nm failed}" >&2\n'
                    '  exit "${FAKE_NM_RC:-1}"\n'
                    "fi\n"
                    'case "$base" in\n'
                    '  strata-poly)   printf "%s\\n" "${FAKE_NM_POLY:-}" ;;\n'
                    '  strata-vision) printf "%s\\n" "${FAKE_NM_VISION:-}" ;;\n'
                    '  strata-omni)   printf "%s\\n" "${FAKE_NM_OMNI:-}" ;;\n'
                    '  *)             echo "unexpected binary: $base" >&2; exit 93 ;;\n'
                    "esac\n",
                    encoding="utf-8",
                )
                fake_nm.chmod(0o755)

                macho_15 = _make_macho64_with_min_os((15, 0))
                macho_26 = _make_macho64_with_min_os((26, 0))
                macho_none = _make_macho64_with_min_os(None)

                good_poly_nm = (
                    "                 (undefined) external _MTLCreateSystemDefaultDevice (from Metal)\n"
                    "                 (undefined) weak external _OBJC_CLASS_$_MTL4CommandQueueDescriptor (from Metal)\n"
                    "                 (undefined) weak external _OBJC_CLASS_$_MTL4ArgumentTableDescriptor (from Metal)\n"
                    "                 (undefined) weak external _OBJC_CLASS_$_MTL4CommitOptions (from Metal)\n"
                )
                good_vision_nm = "                 (undefined) external _MTLCreateSystemDefaultDevice (from Metal)\n"
                good_omni_nm = "                 (undefined) external _printf (from libSystem)\n"

                stage_dir = td_path / "stage-darwin-arm64"

                def _write_stage(
                    *,
                    poly_bytes: bytes | None = macho_15,
                    vision_bytes: bytes | None = macho_15,
                    omni_bytes: bytes | None = macho_15,
                ) -> None:
                    if stage_dir.exists():
                        shutil.rmtree(stage_dir)
                    stage_dir.mkdir()
                    for name, data_bytes in (
                        ("strata-poly", poly_bytes),
                        ("strata-vision", vision_bytes),
                        ("strata-omni", omni_bytes),
                    ):
                        if data_bytes is not None:
                            (stage_dir / name).write_bytes(data_bytes)

                def _run_mac_gate(
                    *,
                    nm_poly: str = good_poly_nm,
                    nm_vision: str = good_vision_nm,
                    nm_omni: str = good_omni_nm,
                    fail_bin: str = "",
                    nm_rc: int = 1,
                    nm_err: str = "nm: malformed Mach-O",
                ) -> subprocess.CompletedProcess[str]:
                    env = {
                        **os.environ,
                        "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
                        "FAKE_NM_POLY": nm_poly,
                        "FAKE_NM_VISION": nm_vision,
                        "FAKE_NM_OMNI": nm_omni,
                        "FAKE_NM_FAIL_BIN": fail_bin,
                        "FAKE_NM_RC": str(nm_rc),
                        "FAKE_NM_ERR": nm_err,
                    }
                    return subprocess.run(
                        [sys.executable, "-", str(stage_dir)],
                        input=mac_py_script,
                        cwd=str(REPO_ROOT),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )

                # 1. Pass cases: full stage (with strata-omni) and without optional strata-omni.
                _write_stage(poly_bytes=macho_15, vision_bytes=macho_15, omni_bytes=macho_15)
                r_ok = _run_mac_gate()
                self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
                for expected in (
                    "strata-poly (min_macos=15.0)",
                    "strata-vision (min_macos=15.0)",
                    "strata-omni (min_macos=15.0)",
                    "_OBJC_CLASS_$_MTL4CommandQueueDescriptor",
                    "_OBJC_CLASS_$_MTL4ArgumentTableDescriptor",
                    "_OBJC_CLASS_$_MTL4CommitOptions",
                ):
                    self.assertIn(expected, r_ok.stdout)

                _write_stage(poly_bytes=macho_15, vision_bytes=macho_15, omni_bytes=None)
                r_ok_no_omni = _run_mac_gate()
                self.assertEqual(r_ok_no_omni.returncode, 0, r_ok_no_omni.stdout + r_ok_no_omni.stderr)
                self.assertIn("strata-poly (min_macos=15.0)", r_ok_no_omni.stdout)
                self.assertIn("strata-vision (min_macos=15.0)", r_ok_no_omni.stdout)
                self.assertNotIn("strata-omni", r_ok_no_omni.stdout)

                # 2. Fail cases: missing MTL4CommitOptions, missing all Metal 4 symbols, and substring-only match.
                _write_stage(poly_bytes=macho_15, vision_bytes=macho_15, omni_bytes=macho_15)
                r_miss_commit = _run_mac_gate(
                    nm_poly=(
                        "                 (undefined) weak external _OBJC_CLASS_$_MTL4CommandQueueDescriptor (from Metal)\n"
                        "                 (undefined) weak external _OBJC_CLASS_$_MTL4ArgumentTableDescriptor (from Metal)\n"
                    ),
                )
                self.assertNotEqual(r_miss_commit.returncode, 0, "expected failure when MTL4CommitOptions is missing")
                self.assertIn("STRATA_POLY_HAVE_MTL4_SDK=1", r_miss_commit.stderr)
                self.assertIn("_OBJC_CLASS_$_MTL4CommitOptions", r_miss_commit.stderr)

                r_miss_all = _run_mac_gate(
                    nm_poly="                 (undefined) external _printf (from libSystem)\n",
                )
                self.assertNotEqual(r_miss_all.returncode, 0, "expected failure when all Metal 4 symbols are missing")
                self.assertIn("STRATA_POLY_HAVE_MTL4_SDK=1", r_miss_all.stderr)

                r_substr = _run_mac_gate(
                    nm_poly=(
                        "                 (undefined) weak external _OBJC_CLASS_$_MTL4CommandQueueDescriptorExtra (from Metal)\n"
                        "                 (undefined) weak external _OBJC_CLASS_$_MTL4ArgumentTableDescriptor (from Metal)\n"
                        "                 (undefined) weak external _OBJC_CLASS_$_MTL4CommitOptions (from Metal)\n"
                    ),
                )
                self.assertNotEqual(r_substr.returncode, 0, "substring match must not satisfy exact symbol check")
                self.assertIn("_OBJC_CLASS_$_MTL4CommandQueueDescriptor", r_substr.stderr)

                # 3. Fail cases: unexpected extra strong MTL4* symbol even when all 3 required symbols are weak external.
                for extra_sym in ("_OBJC_CLASS_$_MTL4CompilerDescriptor", "_MTL4CommandQueueErrorDomain"):
                    r_extra_strong = _run_mac_gate(
                        nm_poly=good_poly_nm + f"                 (undefined) external {extra_sym} (from Metal)\n",
                    )
                    self.assertNotEqual(r_extra_strong.returncode, 0, f"expected failure for strong {extra_sym}")
                    self.assertIn(extra_sym, r_extra_strong.stderr)
                    self.assertIn("weak external", r_extra_strong.stderr)

                # 4. Fail case: duplicate weak + strong lines for the same required symbol on strata-poly.
                r_dup_strong = _run_mac_gate(
                    nm_poly=good_poly_nm + "                 (undefined) external _OBJC_CLASS_$_MTL4CommitOptions (from Metal)\n",
                )
                self.assertNotEqual(r_dup_strong.returncode, 0, "expected failure for duplicate weak+strong symbol")
                self.assertIn("_OBJC_CLASS_$_MTL4CommitOptions", r_dup_strong.stderr)
                self.assertIn("weak external", r_dup_strong.stderr)

                # 5. Fail cases: deployment target too new / missing LC_BUILD_VERSION on strata-poly, strata-vision, strata-omni,
                #    missing required strata-vision, and strong MTL4* import on companion binaries.
                for label, kwargs, expected_err in (
                    ("poly-minos26", {"poly_bytes": macho_26}, "26.0"),
                    ("poly-minos-none", {"poly_bytes": macho_none}, "strata-poly"),
                    ("vision-minos26", {"vision_bytes": macho_26}, "strata-vision"),
                    ("vision-minos-none", {"vision_bytes": macho_none}, "strata-vision"),
                    ("omni-minos26", {"omni_bytes": macho_26}, "strata-omni"),
                    ("omni-minos-none", {"omni_bytes": macho_none}, "strata-omni"),
                    ("vision-missing", {"vision_bytes": None}, "Missing staged macOS binary"),
                ):
                    _write_stage(**kwargs)
                    r_bad = _run_mac_gate()
                    self.assertNotEqual(r_bad.returncode, 0, f"{label} should have failed")
                    self.assertIn(expected_err, r_bad.stderr, f"{label}: {r_bad.stderr}")

                _write_stage(poly_bytes=macho_15, vision_bytes=macho_15, omni_bytes=macho_15)
                r_vision_mtl4 = _run_mac_gate(
                    nm_vision="                 (undefined) external _OBJC_CLASS_$_MTL4CommitOptions (from Metal)\n",
                )
                self.assertNotEqual(r_vision_mtl4.returncode, 0, "expected failure when strata-vision has strong MTL4 symbol")
                self.assertIn("strata-vision", r_vision_mtl4.stderr)
                self.assertIn("weak external", r_vision_mtl4.stderr)

                r_omni_mtl4 = _run_mac_gate(
                    nm_omni="                 (undefined) external _MTL4CommandQueueErrorDomain (from Metal)\n",
                )
                self.assertNotEqual(r_omni_mtl4.returncode, 0, "expected failure when strata-omni has strong MTL4 symbol")
                self.assertIn("strata-omni", r_omni_mtl4.stderr)
                self.assertIn("weak external", r_omni_mtl4.stderr)

                # 6. Fail case: nm -mu exits non-zero.
                for failing_bin in ("strata-poly", "strata-vision"):
                    r_nm_fail = _run_mac_gate(fail_bin=failing_bin, nm_rc=1, nm_err="nm: malformed Mach-O")
                    self.assertNotEqual(r_nm_fail.returncode, 0, f"expected failure when nm fails on {failing_bin}")
                    self.assertIn("nm -mu failed", r_nm_fail.stderr)

        self.assertIn("build-linux-aarch64-cuda13", jobs["assemble"]["needs"])
        self.assertIn("needs.plan.outputs.include_linux_aarch64", str(jobs["assemble"]["if"]))
        self.assertIn("generate_polystrata_manifest.py", assemble_text)
        self.assertIn("polystrata-linux-aarch64.tar.gz", assemble_text)
        self.assertIn("--require-platform linux-aarch64", assemble_text)
        self.assertIn("strata-poly-linux-aarch64-cuda13-*.tar.gz", assemble_text)
        self.assertIn("expected_rows=4", assemble_text)
        self.assertIn("sign_polystrata_macos.py", assemble_text)
        self.assertIn("strata-poly-*.tar.gz strata-poly-*.zip", assemble_text)
        self.assertIn("LC_ALL=C sort -k2 > SHA256SUMS.txt", assemble_text)

    def test_verify_poly_linux_artifact_sh_syntax_and_aarch64_contracts(self) -> None:
        verify_sh = PACKAGING / "verify_poly_linux_artifact.sh"
        self.assertTrue(verify_sh.is_file(), f"missing {verify_sh}")
        bash = shutil.which("bash")
        if bash is None or os.name == "nt":
            self.skipTest("bash required to test verify_poly_linux_artifact.sh")

        # 1. Valid bash syntax
        syn = subprocess.run([bash, "-n", str(verify_sh)], capture_output=True, text=True)
        self.assertEqual(syn.returncode, 0, f"bash -n failed: {syn.stderr}")

        # 2. Rejects unsupported TARGET_PLATFORM with exit code 2
        with tempfile.TemporaryDirectory(prefix="ps-vlin-a64-") as td:
            root = Path(td)
            stage = root / "stage-linux-aarch64"
            stage.mkdir()

            bad_plat = subprocess.run(
                [bash, str(verify_sh), str(stage)],
                env={**os.environ, "TARGET_PLATFORM": "bogus"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_plat.returncode, 2, bad_plat.stdout + bad_plat.stderr)
            self.assertIn("unsupported TARGET_PLATFORM: bogus", bad_plat.stderr)

            # 3. Supports linux-aarch64 defaults (GLIBC 2.39, GLIBCXX 3.4.32, sm_121, AArch64, ld-linux-aarch64.so.1)
            tools = root / "fake-tools"
            tools.mkdir()
            for bname, exit_code in (("strata-poly", 2), ("strata-vision", 0)):
                bp = stage / bname
                bp.write_text(f"#!/usr/bin/env bash\nexit {exit_code}\n", encoding="utf-8")
                bp.chmod(0o755)

            meta = {
                "source": "release",
                "version": "0.1.66",
                "archs": [121],
                "ptx": True,
                "cuda": "13.0",
                "toolkit": 13,
                "src": "0123456789abcdef",
                "engine_source_hash": "0123456789abcdef",
                "vision": "gpu",
                "vision_src": "fedcba9876543210",
                "vision_source_hash": "fedcba9876543210",
                "platform": "linux-aarch64",
                "commit": "c" * 40,
                "polystrata": "v0.2.20-poly.20",
            }
            (stage / "BUILD.json").write_text(json.dumps(meta), encoding="utf-8")

            fake_cuobj = tools / "cuobjdump"
            fake_cuobj.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "$1" = "--list-elf" ]; then\n'
                '  printf "%b\\n" "${FAKE_ELFS:-ELF file    1: strata-poly.1.sm_121.cubin}"\n'
                '  exit 0\n'
                'fi\n'
                'if [ "$1" = "--list-ptx" ]; then\n'
                '  if [ "${FAKE_PTX+x}" = "x" ]; then\n'
                '    if [ -n "${FAKE_PTX}" ]; then\n'
                '      printf "%b\\n" "${FAKE_PTX}"\n'
                '    fi\n'
                '  else\n'
                '    printf "%b\\n" "PTX file    1: strata-poly.1.sm_121.ptx"\n'
                '  fi\n'
                '  exit 0\n'
                'fi\n'
                'exit 1\n',
                encoding="utf-8",
            )
            fake_cuobj.chmod(0o755)

            fake_readelf = tools / "readelf"
            fake_readelf.write_text(
                "#!/usr/bin/env bash\n"
                'case "$1" in\n'
                '  -h)\n'
                '    printf "ELF Header:\\n  Machine:                           %s\\n" "${FAKE_MACHINE:-AArch64}"\n'
                '    exit 0\n'
                '    ;;\n'
                '  -V)\n'
                '    printf "%b\\n" "${FAKE_VERS:-Name: GLIBC_2.39\\nName: GLIBCXX_3.4.32}"\n'
                '    exit 0\n'
                '    ;;\n'
                '  -d)\n'
                '    printf "%b\\n" "${FAKE_NEEDED:- 0x1 (NEEDED) Shared library: [libcublas.so.13]\\n 0x1 (NEEDED) Shared library: [libc.so.6]\\n 0x1 (NEEDED) Shared library: [ld-linux-aarch64.so.1]}"\n'
                "    printf '%s\\n' ' 0x1d (RUNPATH) Library runpath: [$ORIGIN]'\n"
                '    exit 0\n'
                '    ;;\n'
                'esac\n'
                'exit 1\n',
                encoding="utf-8",
            )
            fake_readelf.chmod(0o755)

            fake_ldd = tools / "ldd"
            fake_ldd.write_text(
                "#!/usr/bin/env bash\n"
                "echo '\tlibc.so.6 => /lib/aarch64-linux-gnu/libc.so.6 (0x0)'\n",
                encoding="utf-8",
            )
            fake_ldd.chmod(0o755)

            arc = root / "strata-poly-linux-aarch64-cuda13-0123456789abcdef.tar.gz"
            with tarfile.open(arc, "w:gz") as tf:
                for p in sorted(stage.iterdir()):
                    tf.add(p, arcname=p.name)
            att = root / (arc.name + ".g0-attestation.json")

            base_env = {
                **os.environ,
                "TARGET_PLATFORM": "linux-aarch64",
                "CUOBJDUMP": str(fake_cuobj),
                "READELF": str(fake_readelf),
                "LDD": str(fake_ldd),
                "PYTHON3": sys.executable,
                "RUN_SMOKE": "1",
                "CUDA_STUB_LIB": "",
                "EXPECTED_TAG": "v0.2.20-poly.20",
                "REQUIRE_TOOLKIT": "1",
            }
            ok = subprocess.run(
                [bash, str(verify_sh), str(stage), str(arc), "--emit-attestation", str(att)],
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            att_doc = json.loads(att.read_text(encoding="utf-8"))
            self.assertEqual(att_doc["asset"]["platform"], "linux-aarch64")
            self.assertEqual(att_doc["linux_elf"]["max_glibc"], "2.39")
            self.assertEqual(att_doc["linux_elf"]["max_glibcxx"], "3.4.32")
            self.assertEqual(att_doc["linux_elf"]["cuobjdump_sm_arches"], ["sm_121"])
            self.assertEqual(att_doc["linux_elf"]["cuobjdump_ptx_arches"], ["compute_121"])

            ver = subprocess.run(
                [bash, str(verify_sh), str(stage), str(arc), "--verify-attestation", str(att)],
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ver.returncode, 0, ver.stdout + ver.stderr)

            # Reject cross-arch ELF Machine (X86-64 on linux-aarch64)
            bad_mach = subprocess.run(
                [bash, str(verify_sh), str(stage)],
                env={**base_env, "FAKE_MACHINE": "Advanced Micro Devices X86-64"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_mach.returncode, 0)
            self.assertIn("ELF machine", bad_mach.stderr)

            # Reject cross-arch dynamic loader (ld-linux-x86-64.so.2 on linux-aarch64)
            bad_loader = subprocess.run(
                [bash, str(verify_sh), str(stage)],
                env={**base_env, "FAKE_NEEDED": " 0x1 (NEEDED) Shared library: [ld-linux-x86-64.so.2]"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_loader.returncode, 0)
            self.assertIn("ld-linux-x86-64.so.2", bad_loader.stderr)

            # Reject GLIBC > 2.39 and GLIBCXX > 3.4.32
            bad_glibc = subprocess.run(
                [bash, str(verify_sh), str(stage)],
                env={**base_env, "FAKE_VERS": "Name: GLIBC_2.40\\nName: GLIBCXX_3.4.32"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_glibc.returncode, 0)
            self.assertIn("GLIBC_2.40 > 2.39", bad_glibc.stderr)

            bad_glibcxx = subprocess.run(
                [bash, str(verify_sh), str(stage)],
                env={**base_env, "FAKE_VERS": "Name: GLIBC_2.39\\nName: GLIBCXX_3.4.33"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_glibcxx.returncode, 0)
            self.assertIn("GLIBCXX_3.4.33 > 3.4.32", bad_glibcxx.stderr)

            # Reject missing sm_121
            bad_sm = subprocess.run(
                [bash, str(verify_sh), str(stage)],
                env={**base_env, "FAKE_ELFS": "ELF file 1: x.sm_120.cubin"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_sm.returncode, 0)
            self.assertIn("missing CUDA architecture sm_121", bad_sm.stderr)

            # Accept synthetic compute_121 and sm_121a PTX entries and emit normalized compute_* arches
            for ptx_label, fake_ptx, expected_ptx in (
                ("compute_121", "PTX file 1: x.compute_121.ptx", ["compute_121"]),
                ("sm_121a", "PTX file    1: strata-poly.1.sm_121a.ptx", ["compute_121a"]),
            ):
                with self.subTest(ptx_ok=ptx_label):
                    alt_att = root / f"{ptx_label}.g0-attestation.json"
                    ok_ptx = subprocess.run(
                        [bash, str(verify_sh), str(stage), str(arc), "--emit-attestation", str(alt_att)],
                        env={**base_env, "FAKE_PTX": fake_ptx},
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(ok_ptx.returncode, 0, ok_ptx.stdout + ok_ptx.stderr)
                    alt_doc = json.loads(alt_att.read_text(encoding="utf-8"))
                    self.assertEqual(alt_doc["linux_elf"]["cuobjdump_ptx_arches"], expected_ptx)

            # Reject missing compute_121 PTX (empty, wrong arch, or prefix-only sm_1210)
            for bad_ptx_label, bad_ptx_val in (
                ("empty", ""),
                ("compute_120", "PTX file 1: x.compute_120.ptx"),
                ("sm_120", "PTX file    1: strata-poly.1.sm_120.ptx"),
                ("sm_1210", "PTX file    1: strata-poly.1.sm_1210.ptx"),
            ):
                with self.subTest(ptx_bad=bad_ptx_label):
                    bad_ptx = subprocess.run(
                        [bash, str(verify_sh), str(stage)],
                        env={**base_env, "FAKE_PTX": bad_ptx_val},
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(bad_ptx.returncode, 0)
                    self.assertIn("missing CUDA PTX architecture compute_121", bad_ptx.stderr)

            # Reject BUILD.json missing or non-True ptx on linux-aarch64
            for bad_meta_label, bad_meta in (
                ("ptx_missing", {k: v for k, v in meta.items() if k != "ptx"}),
                ("ptx_false", {**meta, "ptx": False}),
            ):
                with self.subTest(bad_meta_label):
                    (stage / "BUILD.json").write_text(json.dumps(bad_meta), encoding="utf-8")
                    bad_bj = subprocess.run(
                        [bash, str(verify_sh), str(stage)],
                        env=base_env,
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(bad_bj.returncode, 0)
                    self.assertIn("ptx must be True for linux-aarch64", bad_bj.stderr)
            (stage / "BUILD.json").write_text(json.dumps(meta), encoding="utf-8")

            # Verify LC_ALL=C is enforced for all readelf invocations
            script_text = verify_sh.read_text(encoding="utf-8")
            self.assertIn('LC_ALL=C "${READELF}" -h', script_text)
            self.assertIn('LC_ALL=C "${READELF}" -d', script_text)
            self.assertIn('LC_ALL=C "${READELF}" -V', script_text)

    def test_ci_ccache_restore_only_on_pr(self) -> None:
        backends_data, _ = self._load("backends.yml")
        check_data, _ = self._load("check.yml")

        expected_jobs = {
            "backends.yml": (backends_data, {"cuda", "hip", "sycl", "metal", "metal-poly-macos15"}),
            "check.yml": (check_data, {"main-smoke", "linux", "windows"}),
        }
        static_cache_hits: set[str] = set()

        for wf_name, (wf_data, ccache_jobs) in expected_jobs.items():
            seen_restore_jobs: set[str] = set()
            seen_save_jobs: set[str] = set()

            for job_name, job in wf_data["jobs"].items():
                steps = job.get("steps", [])
                restore_step = None
                save_step = None
                restore_idx = -1
                save_idx = -1

                for idx, step in enumerate(steps):
                    uses = str(step.get("uses", ""))
                    with_cfg = step.get("with") or {}
                    key = str(with_cfg.get("key", ""))

                    if uses == "actions/cache@v4":
                        self.assertFalse(
                            key.startswith("ccache-"),
                            f"{wf_name} job {job_name} must split ccache step out of actions/cache@v4 (key={key!r})",
                        )
                        static_cache_hits.add(f"{wf_name}:{job_name}:{key.split('-')[0]}")
                    elif uses == "actions/cache/restore@v4" and key.startswith("ccache-"):
                        self.assertIsNone(restore_step, f"{wf_name} job {job_name} has duplicate ccache restore step")
                        restore_step = step
                        restore_idx = idx
                        seen_restore_jobs.add(job_name)
                    elif uses == "actions/cache/save@v4" and key.startswith("ccache-"):
                        self.assertIsNone(save_step, f"{wf_name} job {job_name} has duplicate ccache save step")
                        save_step = step
                        save_idx = idx
                        seen_save_jobs.add(job_name)

                if job_name in ccache_jobs:
                    self.assertIsNotNone(restore_step, f"{wf_name} job {job_name} missing ccache restore step")
                    self.assertIsNotNone(save_step, f"{wf_name} job {job_name} missing ccache save step")
                    assert restore_step is not None and save_step is not None
                    self.assertEqual(restore_step.get("id"), "ccache_restore")
                    self.assertLess(restore_idx, save_idx, f"{wf_name} job {job_name} must save ccache after restore/build")
                    self.assertEqual(save_step["with"]["path"], restore_step["with"]["path"])
                    self.assertEqual(save_step["with"]["key"], restore_step["with"]["key"])
                    self.assertIs(
                        save_step.get("continue-on-error"),
                        True,
                        f"{wf_name} job {job_name} Save ccache must set continue-on-error: true",
                    )

                    save_if = str(save_step.get("if", ""))
                    self.assertIn("github.event_name != 'pull_request'", save_if)
                    self.assertIn("github.repository == 'simplexai-labs/PolyStrata'", save_if)
                    self.assertIn("steps.ccache_restore.outputs.cache-hit != 'true'", save_if)
                    if wf_name == "check.yml":
                        self.assertIn("steps.gate.outputs.run != 'false'", save_if)
                        self.assertIn("matrix.only == 'cmake-cpu'", save_if)

            self.assertEqual(seen_restore_jobs, ccache_jobs, f"{wf_name} ccache restore jobs mismatch")
            self.assertEqual(seen_save_jobs, ccache_jobs, f"{wf_name} ccache save jobs mismatch")

        # Static/unmanaged caches remain on actions/cache@v4 untouched.
        self.assertIn("backends.yml:sycl:oneapi", static_cache_hits)
        self.assertIn("backends.yml:metal:metal", static_cache_hits)
        self.assertIn("backends.yml:metal-poly-macos15:metal", static_cache_hits)
        self.assertIn("check.yml:windows:win", static_cache_hits)
        self.assertIn("check.yml:linux:py", static_cache_hits)

    def test_cache_gc_workflow_contracts(self) -> None:
        data, text = self._load("cache-gc.yml")
        backends_data, _ = self._load("backends.yml")
        release_data, _ = self._load("release-polystrata.yml")

        self.assertEqual(data.get("name"), "Prune superseded Actions caches")
        self.assertEqual(data.get("permissions"), {})
        self.assertEqual(
            data.get("concurrency"),
            {"group": "cache-gc", "cancel-in-progress": False},
        )

        triggers = data.get("on", data.get(True))
        self.assertEqual(set(triggers), {"workflow_run", "schedule", "workflow_dispatch"})
        wf_run = triggers["workflow_run"]
        self.assertEqual(
            wf_run["workflows"],
            [backends_data["name"], release_data["name"]],
        )
        self.assertEqual(wf_run["types"], ["completed"])
        self.assertEqual(wf_run["branches"], ["main"])
        self.assertEqual(triggers["schedule"], [{"cron": "0 */6 * * *"}])

        dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
        self.assertEqual(set(dispatch_inputs), {"dry_run", "keep_per_prefix"})
        self.assertIs(dispatch_inputs["dry_run"]["default"], True)
        self.assertEqual(dispatch_inputs["dry_run"]["type"], "boolean")
        self.assertEqual(dispatch_inputs["keep_per_prefix"]["type"], "choice")
        self.assertEqual(dispatch_inputs["keep_per_prefix"]["default"], "1")
        self.assertEqual(dispatch_inputs["keep_per_prefix"]["options"], ["1", "2", "3"])

        self.assertIsNone(
            re.search(r"inputs\.[A-Za-z0-9_]+\s*[!=]=\s*(?:true|false)\b", text),
            "cache-gc.yml must not compare inputs.* against raw boolean literals",
        )

        jobs = data["jobs"]
        self.assertEqual(set(jobs), {"prune"})
        prune_job = jobs["prune"]
        self.assertEqual(prune_job.get("runs-on"), "ubuntu-24.04")
        self.assertEqual(prune_job.get("timeout-minutes"), 10)
        self.assertEqual(prune_job.get("permissions"), {"contents": "read", "actions": "write"})
        prune_if = " ".join(str(prune_job.get("if", "")).split())
        self.assertEqual(
            prune_if,
            (
                "github.repository == 'simplexai-labs/PolyStrata' && "
                "(github.event_name != 'workflow_run' || "
                "(github.event.workflow_run.event != 'pull_request' && "
                "github.event.workflow_run.head_repository.full_name == 'simplexai-labs/PolyStrata'))"
            ),
        )

        checkout_steps = [
            s for s in prune_job["steps"] if str(s.get("uses", "")).startswith("actions/checkout")
        ]
        self.assertEqual(len(checkout_steps), 1)
        checkout_with = checkout_steps[0].get("with") or {}
        self.assertIs(checkout_with.get("persist-credentials"), False)
        self.assertNotIn("ref", checkout_with, "workflow_run checkout must default to main without untrusted ref")

        for step in prune_job["steps"]:
            self.assertNotIn(
                "${{ inputs.",
                str(step.get("run", "")),
                f"prune step {step.get('name')!r} must pass inputs via env:, not inside run:",
            )

        prune_step = next(s for s in prune_job["steps"] if s.get("name") == "Prune superseded caches")
        self.assertEqual(prune_step.get("shell"), "bash")
        prune_env = prune_step.get("env") or {}
        self.assertEqual(prune_env.get("GH_TOKEN"), "${{ github.token }}")
        self.assertEqual(prune_env.get("EVENT_NAME"), "${{ github.event_name }}")
        self.assertEqual(prune_env.get("INPUT_DRY_RUN"), "${{ inputs.dry_run }}")
        self.assertEqual(prune_env.get("INPUT_KEEP"), "${{ inputs.keep_per_prefix }}")
        prune_run = str(prune_step.get("run", ""))
        self.assertIn("$'\\n'", prune_run)
        self.assertIn("$'\\r'", prune_run)

        bash = shutil.which("bash")
        if bash is None or os.name == "nt":
            self.skipTest("bash required to execute cache-gc.yml live input validation tests")

        with tempfile.TemporaryDirectory(prefix="ps-cache-gc-wf-") as td:
            td_path = Path(td)
            fake_bin = td_path / "fake-bin"
            fake_bin.mkdir()
            args_log = td_path / "python3-args.txt"
            fake_py = fake_bin / "python3"
            fake_py.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'printf "%s\\n" "$@" > "$FAKE_PY_ARGS_LOG"\n'
                'prev=""\n'
                'for arg in "$@"; do\n'
                '  if [ "$prev" = "--summary-markdown" ]; then\n'
                '    printf "### Fake Summary\\n" > "$arg"\n'
                "  fi\n"
                '  prev="$arg"\n'
                "done\n",
                encoding="utf-8",
            )
            fake_py.chmod(0o755)
            runner_temp = td_path / "runner-temp"
            runner_temp.mkdir()
            step_summary = td_path / "step-summary.md"

            def _run_step(**overrides: str) -> tuple[subprocess.CompletedProcess[str], list[str], str]:
                if args_log.exists():
                    args_log.unlink()
                step_summary.write_text("", encoding="utf-8")
                env = {
                    "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
                    "GITHUB_REPOSITORY": "simplexai-labs/PolyStrata",
                    "GITHUB_STEP_SUMMARY": str(step_summary),
                    "RUNNER_TEMP": str(runner_temp),
                    "FAKE_PY_ARGS_LOG": str(args_log),
                    "EVENT_NAME": "workflow_dispatch",
                    "INPUT_DRY_RUN": "true",
                    "INPUT_KEEP": "1",
                }
                env.update(overrides)
                res = subprocess.run([bash, "-c", prune_run], env=env, capture_output=True, text=True)
                invoked = args_log.read_text(encoding="utf-8").splitlines() if args_log.exists() else []
                return res, invoked, step_summary.read_text(encoding="utf-8")

            # Bad INPUT_DRY_RUN values on workflow_dispatch must fail closed before invoking python3.
            for bad_dry in ("", "0", "yes", "FALSE", "false\nfoo=bar", "true\r"):
                r_bad, invoked, _ = _run_step(INPUT_DRY_RUN=bad_dry)
                self.assertNotEqual(r_bad.returncode, 0, f"accepted bad INPUT_DRY_RUN={bad_dry!r}")
                self.assertIn("::error::", r_bad.stdout + r_bad.stderr)
                self.assertEqual(invoked, [])

            # Bad INPUT_KEEP values (including newline/CR injection) must fail closed before invoking python3.
            for bad_keep in ("1\n2", "1\r", "0", "-1", "abc", ""):
                r_bad, invoked, _ = _run_step(INPUT_KEEP=bad_keep)
                self.assertNotEqual(r_bad.returncode, 0, f"accepted bad INPUT_KEEP={bad_keep!r}")
                self.assertIn("::error::", r_bad.stdout + r_bad.stderr)
                self.assertEqual(invoked, [])

            # workflow_dispatch dry_run=true passes --dry-run and appends step summary.
            r_dry, invoked_dry, sum_dry = _run_step(INPUT_DRY_RUN="true", INPUT_KEEP="2")
            self.assertEqual(r_dry.returncode, 0, r_dry.stdout + r_dry.stderr)
            self.assertEqual(
                invoked_dry[:6],
                [
                    "tools/packaging/prune_gh_caches.py",
                    "--repo",
                    "simplexai-labs/PolyStrata",
                    "--keep-per-prefix",
                    "2",
                    "--dry-run",
                ],
            )
            self.assertIn("### Fake Summary", sum_dry)

            # workflow_dispatch dry_run=false passes --apply.
            r_apply, invoked_apply, sum_apply = _run_step(INPUT_DRY_RUN="false", INPUT_KEEP="1")
            self.assertEqual(r_apply.returncode, 0, r_apply.stdout + r_apply.stderr)
            self.assertIn("--apply", invoked_apply)
            self.assertNotIn("--dry-run", invoked_apply)
            self.assertIn("### Fake Summary", sum_apply)

            # Non-dispatch events (schedule / workflow_run) default to --apply and keep=1 when inputs empty.
            for ev in ("schedule", "workflow_run"):
                r_ev, invoked_ev, _ = _run_step(EVENT_NAME=ev, INPUT_DRY_RUN="", INPUT_KEEP="")
                self.assertEqual(r_ev.returncode, 0, r_ev.stdout + r_ev.stderr)
                self.assertEqual(
                    invoked_ev[:6],
                    [
                        "tools/packaging/prune_gh_caches.py",
                        "--repo",
                        "simplexai-labs/PolyStrata",
                        "--keep-per-prefix",
                        "1",
                        "--apply",
                    ],
                )


class OmniReleasePackagingContractTests(unittest.TestCase):
    def test_omni_cmake_release_packaging_contracts(self) -> None:
        omni_cmake = REPO_ROOT / "terminal" / "tools" / "omni" / "CMakeLists.txt"
        self.assertTrue(omni_cmake.is_file(), f"missing {omni_cmake}")
        text = omni_cmake.read_text(encoding="utf-8")

        # 1. Portable static MSVC runtime (/MT) defined after project() and before CUDA/targets.
        m_proj = re.search(r"project\s*\(\s*strata_omni\b", text)
        m_opt = re.search(r'option\s*\(\s*STRATA_PORTABLE\s+"[^"]+"\s+ON\s*\)', text)
        m_mt = re.search(
            r'if\s*\(\s*STRATA_PORTABLE\s+AND\s+MSVC\s*\)\s*'
            r'set\s*\(\s*CMAKE_MSVC_RUNTIME_LIBRARY\s+"MultiThreaded"\s*\)\s*'
            r'endif\s*\(\s*\)',
            text,
            re.DOTALL,
        )
        m_cuda_opt = re.search(r"option\s*\(\s*STRATA_OMNI_CUDA\b", text)
        m_core_lib = re.search(r"add_library\s*\(\s*strata_omni_core\b", text)
        self.assertIsNotNone(m_proj, "missing project(strata_omni ...)")
        self.assertIsNotNone(m_opt, "missing option(STRATA_PORTABLE ... ON)")
        self.assertIsNotNone(m_mt, "missing STRATA_PORTABLE AND MSVC MultiThreaded runtime setting")
        self.assertIsNotNone(m_cuda_opt, "missing option(STRATA_OMNI_CUDA ...)")
        self.assertIsNotNone(m_core_lib, "missing add_library(strata_omni_core ...)")
        assert m_proj and m_opt and m_mt and m_cuda_opt and m_core_lib
        self.assertLess(m_proj.end(), m_opt.start())
        self.assertLess(m_opt.end(), m_mt.start())
        self.assertLess(m_mt.end(), m_cuda_opt.start())
        self.assertLess(m_mt.end(), m_core_lib.start())

        # 2. Linux relocatable $ORIGIN DT_RUNPATH with new dtags on strata-omni only (not test_omni).
        m_unix = re.search(
            r"if\s*\(\s*UNIX\s+AND\s+NOT\s+APPLE\s*\)(.*?)endif\s*\(\s*\)",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m_unix, "missing UNIX AND NOT APPLE block for strata-omni RUNPATH")
        assert m_unix is not None
        unix_block = m_unix.group(1)
        self.assertIn("set_target_properties(strata-omni PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH \"$ORIGIN\")", unix_block)
        self.assertIn("target_link_options(strata-omni PRIVATE -Wl,--enable-new-dtags)", unix_block)
        self.assertNotIn("test_omni", unix_block)

        # 3. Windows UTF-8 manifest attached to strata-omni under MSVC and present on disk.
        manifest_path = REPO_ROOT / "terminal" / "tools" / "vision" / "strata-utf8.manifest"
        self.assertTrue(manifest_path.is_file(), f"missing UTF-8 manifest: {manifest_path}")
        m_manifest_var = re.search(
            r'set\s*\(\s*_strata_utf8_manifest\s+"\$\{CMAKE_CURRENT_SOURCE_DIR\}/\.\./vision/strata-utf8\.manifest"\s*\)',
            text,
        )
        m_manifest_if = re.search(
            r'if\s*\(\s*MSVC\s+AND\s+EXISTS\s+"\$\{_strata_utf8_manifest\}"\s*\)\s*'
            r'target_sources\s*\(\s*strata-omni\s+PRIVATE\s+"\$\{_strata_utf8_manifest\}"\s*\)\s*'
            r'endif\s*\(\s*\)',
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m_manifest_var, "missing _strata_utf8_manifest path definition")
        self.assertIsNotNone(m_manifest_if, "missing MSVC target_sources(strata-omni PRIVATE strata-utf8.manifest)")


if __name__ == "__main__":
    unittest.main()
