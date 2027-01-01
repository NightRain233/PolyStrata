"""Security, rollback, and E2E tests for `polystrata update` and startup update checks."""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import stat
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.request
import zipfile
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

import polystrata_cli  # noqa: E402
from polystrata_cli import product_version  # noqa: E402
from polystrata_cli.updater import (  # noqa: E402
    ReleaseAsset,
    UpdateError,
    _atomic_symlink_replace,
    _download_and_verify,
    _installed_version,
    _is_local_release_source,
    _parse_checksums,
    _remove_reparse_pointer,
    _SafeRedirectHandler,
    _select_release_asset,
    _switch_windows_current,
    default_install_dir,
    detect_install_origin,
    fetch_release_asset,
    is_newer_version,
    maybe_notify_update,
    parse_version,
    perform_update,
    replace_locked_executable,
    run_update_cli,
    safe_extract_archive,
    validate_download_url,
)


def _build_tar_gz(dest: Path, version: str, *, extra_members=None) -> tuple[Path, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        top = f"polystrata-{version}"
        for rel, content, mode in (
            (f"{top}/bin/polystrata", f"#!/bin/sh\necho {version}\n".encode("utf-8"), 0o755),
            (f"{top}/polystrata.py", f"# version {version}\n".encode("utf-8"), 0o644),
            (f"{top}/VERSION", f"{version}\n".encode("utf-8"), 0o644),
        ):
            info = tarfile.TarInfo(rel)
            info.size = len(content)
            info.mode = mode
            tf.addfile(info, io.BytesIO(content))
        if extra_members:
            extra_members(tf)
    raw = buf.getvalue()
    dest.write_bytes(raw)
    return dest, hashlib.sha256(raw).hexdigest()


class _ReleaseServer:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.hits: list[str] = []
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parent.hits.append(self.path)
                data = parent.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _ReleaseServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


class TestOriginGuards(unittest.TestCase):
    def test_homebrew_paths_and_symlink_refused(self) -> None:
        for p in (
            Path("/opt/homebrew/bin/polystrata"),
            Path("/usr/local/Cellar/polystrata/0.2.20/bin/polystrata"),
            Path("/usr/local/opt/polystrata/bin/polystrata"),
            Path("/home/linuxbrew/.linuxbrew/bin/polystrata"),
        ):
            origin = detect_install_origin(p)
            self.assertEqual(origin.kind, "homebrew", str(p))
            self.assertEqual(origin.hint, "brew upgrade polystrata")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cellar_bin = root / "Cellar" / "polystrata" / "0.2.20" / "bin" / "polystrata"
            cellar_bin.parent.mkdir(parents=True)
            cellar_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            link = root / "bin" / "polystrata"
            link.parent.mkdir(parents=True)
            os.symlink(cellar_bin, link)

            err = io.StringIO()
            rc = run_update_cli([], entry_path=link, stderr=err)
            self.assertEqual(rc, 5)
            self.assertIn("brew upgrade polystrata", err.getvalue())

    def test_git_directory_and_worktree_file_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Regular .git directory
            repo = root / "repo"
            (repo / ".git").mkdir(parents=True)
            script = repo / "terminal" / "polystrata.py"
            script.parent.mkdir(parents=True)
            script.write_text("# repo\n", encoding="utf-8")
            origin = detect_install_origin(script)
            self.assertEqual(origin.kind, "git")
            self.assertEqual(origin.hint, "git pull")

            err = io.StringIO()
            rc = run_update_cli([], entry_path=script, stderr=err)
            self.assertEqual(rc, 5)
            self.assertIn("git pull", err.getvalue())

            # Git worktree .git file
            wt = root / "worktree"
            wt.mkdir()
            (wt / ".git").write_text("gitdir: /some/repo/.git/worktrees/wt\n", encoding="utf-8")
            wt_script = wt / "terminal" / "polystrata.py"
            wt_script.parent.mkdir(parents=True)
            wt_script.write_text("# wt\n", encoding="utf-8")
            self.assertEqual(detect_install_origin(wt_script).kind, "git")

            # Passing --install-dir inside a git checkout is also refused
            err2 = io.StringIO()
            rc2 = run_update_cli(["--install-dir", str(wt / "nested")], entry_path=root / "other.py", stderr=err2)
            self.assertEqual(rc2, 5)
            self.assertIn("git pull", err2.getvalue())

            # A dotfiles `.git` in $HOME must not falsely block a script install under ~/.local/share/polystrata
            fake_home = root / "dotfiles-home"
            (fake_home / ".git").mkdir(parents=True)
            xdg_install = fake_home / ".local" / "share" / "polystrata" / "current" / "polystrata.py"
            xdg_install.parent.mkdir(parents=True)
            xdg_install.write_text("# installed\n", encoding="utf-8")
            with mock.patch.object(Path, "home", return_value=fake_home):
                self.assertEqual(detect_install_origin(xdg_install).kind, "script")

    def test_non_https_download_url_rejected_by_default(self) -> None:
        with self.assertRaises(UpdateError) as ctx:
            validate_download_url("http://example.com/polystrata.tar.gz", allow_local_http=False)
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertEqual(ctx.exception.kind, "insecure_url")

        with self.assertRaises(UpdateError):
            validate_download_url("http://example.com/polystrata.tar.gz", allow_local_http=True)

        self.assertEqual(
            validate_download_url("http://127.0.0.1:8080/a.tar.gz", allow_local_http=True),
            "http://127.0.0.1:8080/a.tar.gz",
        )

    def test_redirect_downgrade_remote_https_local_source_and_dir_escape_rejected(self) -> None:
        # 1. HTTPS -> HTTP downgrade redirect and HTTP -> file:// redirect blocked by _SafeRedirectHandler
        handler = _SafeRedirectHandler(allow_local_http=True)
        https_req = urllib.request.Request("https://releases.example.com/polystrata.tar.gz")
        with self.assertRaises(UpdateError) as c1:
            handler.redirect_request(https_req, None, 302, "Found", {}, "http://127.0.0.1:8080/evil.tar.gz")
        self.assertEqual(c1.exception.kind, "insecure_url")

        http_req = urllib.request.Request("http://127.0.0.1:8080/dl")
        with self.assertRaises(UpdateError) as c2:
            handler.redirect_request(http_req, None, 302, "Found", {}, "file:///etc/passwd")
        self.assertEqual(c2.exception.kind, "insecure_url")

        # 2. Remote https:// custom release URL must NEVER enable allow_local_http
        self.assertFalse(_is_local_release_source("https://mirror.example.com/release.json"))
        self.assertTrue(_is_local_release_source("http://127.0.0.1:8080/release.json"))
        self.assertTrue(_is_local_release_source("file:///tmp/release.json"))

        remote_payload = json.dumps(
            {
                "tag_name": "v1.2.0",
                "assets": [
                    {
                        "name": "polystrata-1.2.0-linux-x86_64.tar.gz",
                        "browser_download_url": "file:///etc/passwd",
                        "sha256": "a" * 64,
                    }
                ],
            }
        )
        with mock.patch("polystrata_cli.updater._fetch_text", return_value=remote_payload):
            with self.assertRaises(UpdateError) as c3:
                fetch_release_asset(
                    release_url="https://mirror.example.com/release.json",
                    os_name="Linux",
                    arch="x86_64",
                )
        self.assertEqual(c3.exception.kind, "insecure_url")

        remote_loopback = json.dumps(
            {
                "tag_name": "v1.2.0",
                "assets": [
                    {
                        "name": "polystrata-1.2.0-linux-x86_64.tar.gz",
                        "browser_download_url": "http://127.0.0.1:9999/a.tar.gz",
                        "sha256": "a" * 64,
                    }
                ],
            }
        )
        with mock.patch("polystrata_cli.updater._fetch_text", return_value=remote_loopback):
            with self.assertRaises(UpdateError) as c4:
                fetch_release_asset(
                    release_url="https://mirror.example.com/release.json",
                    os_name="Linux",
                    arch="x86_64",
                )
        self.assertEqual(c4.exception.kind, "insecure_url")

        # 3. Local directory manifest referencing ../../ outside release dir rejected
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel_dir = root / "release-dir"
            rel_dir.mkdir()
            (root / "secret.tar.gz").write_bytes(b"secret")
            (rel_dir / "release.json").write_text(
                json.dumps(
                    {
                        "tag_name": "v1.2.0",
                        "assets": [
                            {
                                "name": "polystrata-1.2.0-linux-x86_64.tar.gz",
                                "url": "../secret.tar.gz",
                                "sha256": "a" * 64,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(UpdateError) as c5:
                fetch_release_asset(release_url=str(rel_dir), os_name="Linux", arch="x86_64")
            self.assertEqual(c5.exception.kind, "insecure_url")


class TestArchiveSecurity(unittest.TestCase):
    def test_tar_slip_symlinks_hardlinks_setuid_and_bomb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. ../ traversal
            t1 = root / "slip.tar.gz"
            with tarfile.open(t1, "w:gz") as tf:
                ti = tarfile.TarInfo("../evil.txt")
                ti.size = 4
                tf.addfile(ti, io.BytesIO(b"evil"))
            with self.assertRaises(UpdateError) as c1:
                safe_extract_archive(t1, root / "out1")
            self.assertEqual(c1.exception.kind, "unsafe_archive")
            self.assertFalse((root / "evil.txt").exists())

            # 2. Absolute path
            t2 = root / "abs.tar.gz"
            with tarfile.open(t2, "w:gz") as tf:
                ti = tarfile.TarInfo("/etc/evil.txt")
                ti.size = 4
                tf.addfile(ti, io.BytesIO(b"evil"))
            with self.assertRaises(UpdateError):
                safe_extract_archive(t2, root / "out2")

            # 3. Escaping symlink
            t3 = root / "sym.tar.gz"
            with tarfile.open(t3, "w:gz") as tf:
                ti = tarfile.TarInfo("pkg/escape")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "../../outside"
                tf.addfile(ti)
            with self.assertRaises(UpdateError):
                safe_extract_archive(t3, root / "out3")

            # 4. Hardlink rejected
            t4 = root / "hard.tar.gz"
            with tarfile.open(t4, "w:gz") as tf:
                ti = tarfile.TarInfo("pkg/polystrata.py")
                ti.size = 3
                tf.addfile(ti, io.BytesIO(b"#ok"))
                hl = tarfile.TarInfo("pkg/hl")
                hl.type = tarfile.LNKTYPE
                hl.linkname = "pkg/polystrata.py"
                tf.addfile(hl)
            with self.assertRaises(UpdateError):
                safe_extract_archive(t4, root / "out4")

            # 5. Symlink-directory write traversal rejected
            t5 = root / "symdir.tar.gz"
            with tarfile.open(t5, "w:gz") as tf:
                s = tarfile.TarInfo("pkg/sub")
                s.type = tarfile.SYMTYPE
                s.linkname = "."
                tf.addfile(s)
                f = tarfile.TarInfo("pkg/sub/polystrata.py")
                f.size = 3
                tf.addfile(f, io.BytesIO(b"#ok"))
            with self.assertRaises(UpdateError):
                safe_extract_archive(t5, root / "out5")

            # 6. Setuid bit stripped on valid tar
            t6 = root / "suid.tar.gz"
            with tarfile.open(t6, "w:gz") as tf:
                ti = tarfile.TarInfo("pkg/bin/polystrata")
                ti.size = 5
                ti.mode = 0o4755
                tf.addfile(ti, io.BytesIO(b"#!/sh"))
            extracted = safe_extract_archive(t6, root / "out6")
            mode = (extracted / "bin" / "polystrata").stat().st_mode
            self.assertEqual(mode & 0o6000, 0, "setuid/setgid bits must be stripped")

            # 7. Size bomb rejected
            with self.assertRaises(UpdateError) as c7:
                safe_extract_archive(t6, root / "out7", max_bytes=2)
            self.assertEqual(c7.exception.kind, "archive_too_large")

            # 8. Single top-level dir post-strip symlink escape (`pkg/escape -> ../outside`) rejected
            t8 = root / "strip-escape.tar.gz"
            with tarfile.open(t8, "w:gz") as tf:
                f_ok = tarfile.TarInfo("pkg/polystrata.py")
                f_ok.size = 3
                tf.addfile(f_ok, io.BytesIO(b"#ok"))
                sym = tarfile.TarInfo("pkg/escape")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "../outside"
                tf.addfile(sym)
            with self.assertRaises(UpdateError) as c8:
                safe_extract_archive(t8, root / "out8")
            self.assertEqual(c8.exception.kind, "unsafe_archive")

            # 9. Same-path & case-insensitive symlink + regular file collision rejected
            t9 = root / "ci-collision.tar.gz"
            with tarfile.open(t9, "w:gz") as tf:
                s = tarfile.TarInfo("pkg/Foo")
                s.type = tarfile.SYMTYPE
                s.linkname = "polystrata.py"
                tf.addfile(s)
                f = tarfile.TarInfo("pkg/foo")
                f.size = 4
                tf.addfile(f, io.BytesIO(b"boom"))
            with self.assertRaises(UpdateError) as c9:
                safe_extract_archive(t9, root / "out9")
            self.assertEqual(c9.exception.kind, "unsafe_archive")

    def test_zip_slip_drive_and_unc_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, bad_name in enumerate(
                ("../../evil.txt", "pkg\\..\\..\\evil.txt", "C:\\evil.txt", "\\\\server\\share\\evil.txt")
            ):
                zp = root / f"bad{idx}.zip"
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr(bad_name, "boom")
                with self.assertRaises(UpdateError) as ctx:
                    safe_extract_archive(zp, root / f"zout{idx}")
                self.assertEqual(ctx.exception.kind, "unsafe_archive", bad_name)
                self.assertFalse((root / "evil.txt").exists())

            # Zip escaping symlink rejected
            zp_sym = root / "sym.zip"
            with zipfile.ZipFile(zp_sym, "w") as zf:
                zi = zipfile.ZipInfo("pkg/link")
                zi.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(zi, "../../outside")
            with self.assertRaises(UpdateError):
                safe_extract_archive(zp_sym, root / "zsym")

            # Zip oversized symlink bomb (>4096 bytes) rejected
            zp_bigsym = root / "bigsym.zip"
            with zipfile.ZipFile(zp_bigsym, "w") as zf:
                zi = zipfile.ZipInfo("pkg/biglink")
                zi.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(zi, "a" * 5000)
            with self.assertRaises(UpdateError) as c_big:
                safe_extract_archive(zp_bigsym, root / "zbigsym")
            self.assertEqual(c_big.exception.kind, "archive_too_large")

            # Zip non-UTF-8 symlink rejected as unsafe_archive (not raw UnicodeDecodeError)
            zp_badutf = root / "badutf.zip"
            with zipfile.ZipFile(zp_badutf, "w") as zf:
                zi = zipfile.ZipInfo("pkg/badlink")
                zi.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(zi, b"\xff\xfe\x80")
            with self.assertRaises(UpdateError) as c_utf:
                safe_extract_archive(zp_badutf, root / "zbadutf")
            self.assertEqual(c_utf.exception.kind, "unsafe_archive")


class TestUpdateE2EAndRollback(unittest.TestCase):
    def test_e2e_install_upgrade_idempotent_and_user_data_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _ReleaseServer() as srv:
            root = Path(tmp)
            install_dir = root / "install" / "polystrata"
            bin_dir = root / "user-bin"
            # Place user model/config files in adjacent & sibling locations
            user_cfg_dir = root / "xdg-config" / "polystrata"
            user_cfg_dir.mkdir(parents=True)
            sentinel_files = {
                root / "models" / "qwen.gguf": b"GGUF-SENTINEL-WEIGHTS-001",
                root / "packs" / "pack.bin": b"PACK-SENTINEL-002",
                install_dir / "strata-qwen.json": b'{"model":"qwen","port":8080}\n',
                install_dir / "models.json": b'{"models":["qwen"]}\n',
                user_cfg_dir / "settings.json": b'{"theme":"dark"}\n',
            }
            for p, content in sentinel_files.items():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(content)

            # Serve v1.0.0
            a1_name = "polystrata-1.0.0-linux-x86_64.tar.gz"
            a1_path, a1_sha = _build_tar_gz(root / a1_name, "1.0.0")
            srv.files[f"/dl/{a1_name}"] = a1_path.read_bytes()
            srv.files["/dl/SHA256SUMS.txt"] = f"{a1_sha}  {a1_name}\n".encode("utf-8")
            srv.files["/release"] = json.dumps(
                {
                    "tag_name": "v1.0.0",
                    "assets": [
                        {"name": a1_name, "browser_download_url": f"{srv.base}/dl/{a1_name}"},
                        {"name": "SHA256SUMS.txt", "browser_download_url": f"{srv.base}/dl/SHA256SUMS.txt"},
                    ],
                }
            ).encode("utf-8")

            r1 = perform_update(
                install_dir=install_dir,
                bin_dir=bin_dir,
                release_url=f"{srv.base}/release",
                os_name="Linux",
                arch="x86_64",
                windows=False,
            )
            self.assertEqual(r1.status, "updated")
            self.assertEqual(r1.target_version, "1.0.0")
            self.assertEqual(os.readlink(install_dir / "current"), os.path.join("versions", "1.0.0"))
            self.assertEqual((bin_dir / "polystrata").resolve(), (install_dir / "versions" / "1.0.0" / "bin" / "polystrata").resolve())

            # Upgrade to v1.1.0
            a2_name = "polystrata-1.1.0-linux-x86_64.tar.gz"
            a2_path, a2_sha = _build_tar_gz(root / a2_name, "1.1.0")
            srv.files[f"/dl/{a2_name}"] = a2_path.read_bytes()
            srv.files["/dl/SHA256SUMS.txt"] = f"{a2_sha}  {a2_name}\n".encode("utf-8")
            srv.files["/release"] = json.dumps(
                {
                    "tag_name": "v1.1.0",
                    "assets": [
                        {"name": a2_name, "browser_download_url": f"{srv.base}/dl/{a2_name}"},
                        {"name": "SHA256SUMS.txt", "browser_download_url": f"{srv.base}/dl/SHA256SUMS.txt"},
                    ],
                }
            ).encode("utf-8")

            r2 = perform_update(
                install_dir=install_dir,
                bin_dir=bin_dir,
                release_url=f"{srv.base}/release",
                os_name="Linux",
                arch="x86_64",
                windows=False,
            )
            self.assertEqual(r2.status, "updated")
            self.assertEqual(r2.current_version, "1.0.0")
            self.assertEqual(r2.target_version, "1.1.0")
            self.assertEqual(os.readlink(install_dir / "current"), os.path.join("versions", "1.1.0"))
            self.assertEqual((bin_dir / "polystrata").resolve(), (install_dir / "versions" / "1.1.0" / "bin" / "polystrata").resolve())

            # Idempotent re-run: zero archive download
            dl_hits_before = srv.hits.count(f"/dl/{a2_name}")
            r3 = perform_update(
                install_dir=install_dir,
                bin_dir=bin_dir,
                release_url=f"{srv.base}/release",
                os_name="Linux",
                arch="x86_64",
                windows=False,
            )
            self.assertEqual(r3.status, "up_to_date")
            self.assertEqual(srv.hits.count(f"/dl/{a2_name}"), dl_hits_before)

            # Assert EVERY user data file is byte-identical and untouched
            for p, content in sentinel_files.items():
                self.assertTrue(p.is_file(), f"user file missing: {p}")
                self.assertEqual(p.read_bytes(), content, f"user file modified: {p}")

    def test_missing_or_mismatched_sha256_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _ReleaseServer() as srv:
            root = Path(tmp)
            install_dir = root / "install"
            bin_dir = root / "bin"

            # First install v1.0.0 cleanly
            a1_name = "polystrata-1.0.0-linux-x86_64.tar.gz"
            a1_path, a1_sha = _build_tar_gz(root / a1_name, "1.0.0")
            srv.files[f"/dl/{a1_name}"] = a1_path.read_bytes()
            srv.files["/release"] = json.dumps(
                {"version": "1.0.0", "assets": [{"name": a1_name, "url": f"{srv.base}/dl/{a1_name}", "sha256": a1_sha}]}
            ).encode("utf-8")
            perform_update(
                install_dir=install_dir,
                bin_dir=bin_dir,
                release_url=f"{srv.base}/release",
                os_name="Linux",
                arch="x86_64",
                windows=False,
            )

            # 1. Missing SHA-256 rejected
            a2_name = "polystrata-1.1.0-linux-x86_64.tar.gz"
            a2_path, a2_sha = _build_tar_gz(root / a2_name, "1.1.0")
            srv.files[f"/dl/{a2_name}"] = a2_path.read_bytes()
            srv.files["/release-nochecksum"] = json.dumps(
                {"version": "1.1.0", "assets": [{"name": a2_name, "url": f"{srv.base}/dl/{a2_name}"}]}
            ).encode("utf-8")
            with self.assertRaises(UpdateError) as c_no:
                perform_update(
                    install_dir=install_dir,
                    bin_dir=bin_dir,
                    release_url=f"{srv.base}/release-nochecksum",
                    os_name="Linux",
                    arch="x86_64",
                    windows=False,
                )
            self.assertEqual(c_no.exception.kind, "missing_checksum")
            self.assertEqual(c_no.exception.exit_code, 5)

            # 2. Mismatched SHA-256 rejected, staging cleaned, current still 1.0.0
            srv.files["/release-badsha"] = json.dumps(
                {
                    "version": "1.1.0",
                    "assets": [{"name": a2_name, "url": f"{srv.base}/dl/{a2_name}", "sha256": "0" * 64}],
                }
            ).encode("utf-8")
            with self.assertRaises(UpdateError) as c_bad:
                perform_update(
                    install_dir=install_dir,
                    bin_dir=bin_dir,
                    release_url=f"{srv.base}/release-badsha",
                    os_name="Linux",
                    arch="x86_64",
                    windows=False,
                )
            self.assertEqual(c_bad.exception.kind, "checksum_mismatch")
            self.assertEqual(os.readlink(install_dir / "current"), os.path.join("versions", "1.0.0"))
            self.assertEqual(list((install_dir / "versions").glob(".staging-*")), [])

            # 3. Post-switch verification failure triggers automatic rollback to 1.0.0
            srv.files["/release-good"] = json.dumps(
                {
                    "version": "1.1.0",
                    "assets": [{"name": a2_name, "url": f"{srv.base}/dl/{a2_name}", "sha256": a2_sha}],
                }
            ).encode("utf-8")

            def _fail_verify(_active: Path) -> None:
                raise RuntimeError("simulated post-switch check failure")

            with self.assertRaises(RuntimeError):
                perform_update(
                    install_dir=install_dir,
                    bin_dir=bin_dir,
                    release_url=f"{srv.base}/release-good",
                    os_name="Linux",
                    arch="x86_64",
                    windows=False,
                    post_switch_check=_fail_verify,
                )
            self.assertEqual(os.readlink(install_dir / "current"), os.path.join("versions", "1.0.0"))
            self.assertFalse((install_dir / "versions" / "1.1.0").exists())
            self.assertEqual(list((install_dir / "versions").glob(".staging-*")), [])

    def test_windows_locked_executable_rename_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp)
            exe = bin_dir / "polystrata.exe"
            exe.write_bytes(b"OLD-EXE-V1")
            calls = {"n": 0}

            def _flaky_replace(src: Path, dst: Path) -> None:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise PermissionError("file in use by running process")
                os.replace(src, dst)

            backup = replace_locked_executable(exe, b"NEW-EXE-V2", pid=4321, replace_fn=_flaky_replace)
            self.assertIsNotNone(backup)
            assert backup is not None
            self.assertEqual(backup.name, "polystrata.exe.old.4321")
            self.assertEqual(backup.read_bytes(), b"OLD-EXE-V1")
            self.assertEqual(exe.read_bytes(), b"NEW-EXE-V2")

            # Subsequent update cleans stale .old.* file
            backup2 = replace_locked_executable(exe, b"NEW-EXE-V3", pid=4322)
            self.assertIsNone(backup2)
            self.assertFalse(backup.exists())
            self.assertEqual(exe.read_bytes(), b"NEW-EXE-V3")

            # Second-step failure in replace_locked_executable restores backup back to target
            fail_calls = {"n": 0}

            def _double_fail(src: Path, dst: Path) -> None:
                fail_calls["n"] += 1
                if fail_calls["n"] == 1:
                    raise PermissionError("locked")
                raise OSError("disk full on second replace")

            with self.assertRaises(OSError):
                replace_locked_executable(exe, b"BROKEN-V4", pid=9999, replace_fn=_double_fail)
            self.assertEqual(exe.read_bytes(), b"NEW-EXE-V3")
            self.assertFalse((bin_dir / "polystrata.exe.old.9999").exists())

    def test_malicious_tag_version_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _ReleaseServer() as srv:
            root = Path(tmp)
            a_name = "polystrata-1.0.0-linux-x86_64.tar.gz"
            a_path, a_sha = _build_tar_gz(root / a_name, "1.0.0")
            srv.files[f"/dl/{a_name}"] = a_path.read_bytes()
            for bad_tag in ("../../evil", "v1.0/../../evil", "1.0..2", "v1.0\\evil", ".hidden"):
                with self.subTest(bad_tag=bad_tag):
                    srv.files["/release-evil"] = json.dumps(
                        {
                            "tag_name": bad_tag,
                            "assets": [{"name": a_name, "url": f"{srv.base}/dl/{a_name}", "sha256": a_sha}],
                        }
                    ).encode("utf-8")
                    with self.assertRaises(UpdateError) as ctx:
                        perform_update(
                            install_dir=root / "inst",
                            bin_dir=root / "bin",
                            release_url=f"{srv.base}/release-evil",
                            os_name="Linux",
                            arch="x86_64",
                            windows=False,
                        )
                    self.assertEqual(ctx.exception.kind, "invalid_release")
                    self.assertEqual(ctx.exception.exit_code, 5)

    def test_multicolumn_polystrata_manifest_checksums(self) -> None:
        digest_a = "a" * 64
        digest_b = "b" * 64
        manifest = (
            "# PolyStrata release manifest\n"
            f"linux-x86_64 1.2.0 polystrata-1.2.0-linux-x86_64.tar.gz {digest_a} 1048576\n"
            f"darwin-arm64 1.2.0 dist/polystrata-1.2.0-darwin-arm64.tar.gz {digest_b}\n"
        )
        parsed = _parse_checksums(manifest)
        self.assertEqual(parsed["polystrata-1.2.0-linux-x86_64.tar.gz"], digest_a)
        self.assertEqual(parsed["polystrata-1.2.0-darwin-arm64.tar.gz"], digest_b)

        with tempfile.TemporaryDirectory() as tmp, _ReleaseServer() as srv:
            root = Path(tmp)
            a_name = "polystrata-1.2.0-linux-x86_64.tar.gz"
            a_path, a_sha = _build_tar_gz(root / a_name, "1.2.0")
            srv.files[f"/dl/{a_name}"] = a_path.read_bytes()
            srv.files["/dl/polystrata-manifest.txt"] = (
                f"linux-x86_64 1.2.0 {a_name} {a_sha} {a_path.stat().st_size}\n"
            ).encode("utf-8")
            srv.files["/release"] = json.dumps(
                {
                    "tag_name": "v1.2.0",
                    "assets": [
                        {"name": a_name, "browser_download_url": f"{srv.base}/dl/{a_name}"},
                        {"name": "polystrata-manifest.txt", "browser_download_url": f"{srv.base}/dl/polystrata-manifest.txt"},
                    ],
                }
            ).encode("utf-8")
            res = perform_update(
                install_dir=root / "inst",
                bin_dir=root / "bin",
                release_url=f"{srv.base}/release",
                os_name="Linux",
                arch="x86_64",
                windows=False,
            )
            self.assertEqual(res.status, "updated")
            self.assertEqual(res.target_version, "1.2.0")

    def test_posix_non_symlink_current_rejected_and_windows_shims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _ReleaseServer() as srv:
            root = Path(tmp)
            install_dir = root / "inst"
            (install_dir / "current").mkdir(parents=True)  # regular dir, not a symlink
            a_name = "polystrata-1.0.0-linux-x86_64.tar.gz"
            a_path, a_sha = _build_tar_gz(root / a_name, "1.0.0")
            srv.files[f"/dl/{a_name}"] = a_path.read_bytes()
            srv.files["/release"] = json.dumps(
                {"version": "1.0.0", "assets": [{"name": a_name, "url": f"{srv.base}/dl/{a_name}", "sha256": a_sha}]}
            ).encode("utf-8")
            with self.assertRaises(UpdateError) as ctx:
                perform_update(
                    install_dir=install_dir,
                    bin_dir=root / "bin",
                    release_url=f"{srv.base}/release",
                    os_name="Linux",
                    arch="x86_64",
                    windows=False,
                )
            self.assertEqual(ctx.exception.kind, "invalid_install_layout")
            self.assertEqual(ctx.exception.exit_code, 5)

            # Windows shim generation for .py, .cmd, and .exe entrypoints (goto labels, no `if (` %ERRORLEVEL%)
            win_inst = root / "win-inst"
            custom_win_bin = root / "win-custom-bin"
            v_py = win_inst / "versions" / "1.0.0"
            v_py.mkdir(parents=True)
            (v_py / "polystrata.py").write_text("print('hi')\n", encoding="utf-8")
            _switch_windows_current(win_inst, "1.0.0", bin_dir=custom_win_bin)
            py_cmd = (win_inst / "current" / "bin" / "polystrata.cmd").read_text(encoding="utf-8")
            self.assertIn("goto :bundled", py_cmd)
            self.assertIn("goto :pylauncher", py_cmd)
            self.assertIn("python\\python.exe", py_cmd)
            self.assertNotIn("if exist", py_cmd.split("goto :bundled")[1])
            self.assertNotIn("(\r\n", py_cmd)
            fwd_cmd = (custom_win_bin / "polystrata.cmd").read_text(encoding="utf-8")
            self.assertIn("call ", fwd_cmd)

            v_cmd = win_inst / "versions" / "1.1.0"
            (v_cmd / "bin").mkdir(parents=True)
            (v_cmd / "bin" / "polystrata.cmd").write_text("@echo hi\r\n", encoding="utf-8")
            _switch_windows_current(win_inst, "1.1.0")
            cmd_shim = (win_inst / "current" / "bin" / "polystrata.cmd").read_text(encoding="utf-8")
            self.assertIn('call "%~dp0..\\..\\versions\\1.1.0\\bin\\polystrata.cmd" %*', cmd_shim)

            v_exe = win_inst / "versions" / "1.2.0"
            (v_exe / "bin").mkdir(parents=True)
            (v_exe / "bin" / "polystrata.exe").write_bytes(b"MZ")
            _switch_windows_current(win_inst, "1.2.0")
            exe_shim = (win_inst / "current" / "bin" / "polystrata.cmd").read_text(encoding="utf-8")
            self.assertIn('"%~dp0..\\..\\versions\\1.2.0\\bin\\polystrata.exe" %*', exe_shim)

    def test_multi_asset_release_excludes_engine_packs_and_prefers_manifest(self) -> None:
        cli_sha = "c" * 64
        eng_sha = "e" * 64
        assets = [
            {
                "name": "polystrata-engine-0.2.21-linux-x86_64-cuda13.tar.gz",
                "browser_download_url": "https://example.com/polystrata-engine-0.2.21-linux-x86_64-cuda13.tar.gz",
                "sha256": eng_sha,
            },
            {
                "name": "polystrata-0.2.21-linux-x86_64.tar.gz",
                "browser_download_url": "https://example.com/polystrata-0.2.21-linux-x86_64.tar.gz",
                "sha256": cli_sha,
            },
        ]
        # Case A: without manifest -> engine pack excluded, CLI pack selected
        picked_no_manifest = _select_release_asset(
            {"tag_name": "v0.2.21", "assets": assets},
            tags=("linux-x86_64", "linux-x64"),
            ext=".tar.gz",
            allow_local_http=False,
        )
        self.assertEqual(picked_no_manifest.asset_name, "polystrata-0.2.21-linux-x86_64.tar.gz")
        self.assertEqual(picked_no_manifest.sha256, cli_sha)

        # Case B: with polystrata-manifest.txt -> exact manifest match wins
        manifest_text = (
            f"linux-x86_64 0.2.21 polystrata-0.2.21-linux-x86_64.tar.gz {cli_sha} 12345\n"
        )
        assets_with_manifest = [
            *assets,
            {
                "name": "polystrata-manifest.txt",
                "browser_download_url": "https://example.com/polystrata-manifest.txt",
            },
        ]
        with mock.patch("polystrata_cli.updater._fetch_text", return_value=manifest_text):
            picked_manifest = _select_release_asset(
                {"tag_name": "v0.2.21", "assets": assets_with_manifest},
                tags=("linux-x86_64", "linux-x64"),
                ext=".tar.gz",
                allow_local_http=False,
            )
        self.assertEqual(picked_manifest.asset_name, "polystrata-0.2.21-linux-x86_64.tar.gz")
        self.assertEqual(picked_manifest.sha256, cli_sha)

    def test_relative_paths_bin_file_backup_rollback_windows_first_install_and_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _ReleaseServer() as srv:
            root = Path(tmp)
            a_name = "polystrata-1.0.0-linux-x86_64.tar.gz"
            a_path, a_sha = _build_tar_gz(root / a_name, "1.0.0")
            srv.files[f"/dl/{a_name}"] = a_path.read_bytes()
            srv.files["/release"] = json.dumps(
                {"version": "1.0.0", "assets": [{"name": a_name, "url": f"{srv.base}/dl/{a_name}", "sha256": a_sha}]}
            ).encode("utf-8")

            # 1. Relative --install-dir and --bin-dir resolve to absolute working symlinks
            old_cwd = os.getcwd()
            os.chdir(root)
            try:
                res = perform_update(
                    install_dir=Path("./rel-ps"),
                    bin_dir=Path("./rel-bin"),
                    release_url=f"{srv.base}/release",
                    os_name="Linux",
                    arch="x86_64",
                    windows=False,
                )
            finally:
                os.chdir(old_cwd)
            self.assertEqual(res.status, "updated")
            rel_link = root / "rel-bin" / "polystrata"
            self.assertTrue(rel_link.is_symlink())
            self.assertTrue(Path(os.readlink(rel_link)).is_absolute())
            self.assertTrue(rel_link.exists())

            # 2. Existing regular file at bin/polystrata is restored intact on rollback
            inst2 = root / "inst2"
            bin2 = root / "bin2"
            bin2.mkdir()
            user_script = bin2 / "polystrata"
            user_script.write_bytes(b"#!/bin/sh\necho user-custom-script\n")
            with self.assertRaises(RuntimeError):
                perform_update(
                    install_dir=inst2,
                    bin_dir=bin2,
                    release_url=f"{srv.base}/release",
                    os_name="Linux",
                    arch="x86_64",
                    windows=False,
                    post_switch_check=lambda _: (_ for _ in ()).throw(RuntimeError("boom")),
                )
            self.assertTrue(user_script.is_file() and not user_script.is_symlink())
            self.assertEqual(user_script.read_bytes(), b"#!/bin/sh\necho user-custom-script\n")

            # 3. Windows first-install rollback removes current.txt & shim so retry succeeds
            z_name = "polystrata-1.0.0-windows-x86_64.zip"
            z_path = root / z_name
            with zipfile.ZipFile(z_path, "w") as zf:
                zf.writestr("polystrata-1.0.0/polystrata.py", "print('v1')\n")
            z_sha = hashlib.sha256(z_path.read_bytes()).hexdigest()
            srv.files[f"/dl/{z_name}"] = z_path.read_bytes()
            srv.files["/release-win"] = json.dumps(
                {"version": "1.0.0", "assets": [{"name": z_name, "url": f"{srv.base}/dl/{z_name}", "sha256": z_sha}]}
            ).encode("utf-8")
            win_inst = root / "win-first"
            win_bin = root / "win-first-bin"
            with self.assertRaises(RuntimeError):
                perform_update(
                    install_dir=win_inst,
                    bin_dir=win_bin,
                    release_url=f"{srv.base}/release-win",
                    os_name="Windows",
                    arch="AMD64",
                    windows=True,
                    post_switch_check=lambda _: (_ for _ in ()).throw(RuntimeError("fail first")),
                )
            self.assertFalse((win_inst / "current" / "current.txt").exists())
            self.assertFalse((win_bin / "polystrata.cmd").exists())
            # Retry succeeds (was not locked out as "already installed")
            r_retry = perform_update(
                install_dir=win_inst,
                bin_dir=win_bin,
                release_url=f"{srv.base}/release-win",
                os_name="Windows",
                arch="AMD64",
                windows=True,
            )
            self.assertEqual(r_retry.status, "updated")
            self.assertTrue((win_bin / "polystrata.cmd").is_file())

            # 3b. --force same-version rollback on Windows restores version_dir BEFORE re-creating shim
            (win_inst / "versions" / "1.0.0" / "bin").mkdir(parents=True, exist_ok=True)
            (win_inst / "versions" / "1.0.0" / "bin" / "polystrata.exe").write_bytes(b"OLD-EXE")
            with self.assertRaises(RuntimeError):
                perform_update(
                    install_dir=win_inst,
                    bin_dir=win_bin,
                    release_url=f"{srv.base}/release-win",
                    force=True,
                    os_name="Windows",
                    arch="AMD64",
                    windows=True,
                    post_switch_check=lambda _: (_ for _ in ()).throw(RuntimeError("fail force")),
                )
            self.assertTrue((win_inst / "versions" / "1.0.0" / "bin" / "polystrata.exe").is_file())
            restored_cmd = (win_inst / "current" / "bin" / "polystrata.cmd").read_text(encoding="utf-8")
            self.assertIn("bin\\polystrata.exe", restored_cmd)

            # 4. Download size cap enforced
            asset = ReleaseAsset(
                version="1.0.0",
                tag="v1.0.0",
                asset_name=a_name,
                download_url=f"{srv.base}/dl/{a_name}",
                sha256=a_sha,
            )
            with self.assertRaises(UpdateError) as c_dl:
                _download_and_verify(asset, root / "tiny.bin", allow_local_http=True, max_bytes=16)
            self.assertEqual(c_dl.exception.kind, "download_too_large")

            # 5. run_update_cli catches OSError and outputs structured JSON with exit 5
            out_json = io.StringIO()
            with mock.patch("polystrata_cli.updater.perform_update", side_effect=PermissionError("access denied")):
                rc = run_update_cli(["--json"], stdout=out_json)
            self.assertEqual(rc, 5)
            err_obj = json.loads(out_json.getvalue())
            self.assertFalse(err_obj["ok"])
            self.assertEqual(err_obj["error"], "io_error")

    def test_atomic_symlink_replace_windows_permission_error_fallback_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v1 = root / "versions" / "1.0.0"
            v2 = root / "versions" / "1.1.0"
            v1.mkdir(parents=True)
            v2.mkdir(parents=True)
            cur = root / "current"
            os.symlink(os.path.join("versions", "1.0.0"), cur)

            real_replace = os.replace
            blocked = {"once": True}

            def _win_dir_symlink_replace(src, dst):
                if blocked["once"] and Path(dst) == cur and cur.is_symlink():
                    blocked["once"] = False
                    raise PermissionError("WinError 5 simulated for existing directory symlink")
                return real_replace(src, dst)

            with mock.patch("polystrata_cli.updater.os.replace", side_effect=_win_dir_symlink_replace):
                _atomic_symlink_replace(cur, Path("versions") / "1.1.0", _is_windows=True)
            self.assertEqual(os.readlink(cur), os.path.join("versions", "1.1.0"))
            self.assertEqual(list(root.glob(".current.*")), [])

            # On POSIX (_is_windows=False), PermissionError is never silently masked
            with mock.patch("polystrata_cli.updater.os.replace", side_effect=PermissionError("EACCES")):
                with self.assertRaises(PermissionError):
                    _atomic_symlink_replace(cur, Path("versions") / "1.0.0", _is_windows=False)
            self.assertEqual(os.readlink(cur), os.path.join("versions", "1.1.0"))
            self.assertEqual(list(root.glob(".current.*")), [])

            # If the second replace fails on Windows, the previous symlink is restored intact
            calls = {"n": 0}

            def _win_swap_fail(src, dst):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise PermissionError("WinError 5 simulated")
                if calls["n"] == 3:
                    raise OSError("simulated swap failure")
                return real_replace(src, dst)

            with mock.patch("polystrata_cli.updater.os.replace", side_effect=_win_swap_fail):
                with self.assertRaises(OSError):
                    _atomic_symlink_replace(cur, Path("versions") / "1.0.0", _is_windows=True)
            self.assertEqual(os.readlink(cur), os.path.join("versions", "1.1.0"))
            self.assertEqual(list(root.glob(".current.*")), [])

            # When link_path is a regular directory (not a symlink) and _is_windows=True,
            # PermissionError is re-raised without touching the existing directory.
            reg_dir = root / "real-dir"
            reg_dir.mkdir()
            sentinel = reg_dir / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with mock.patch("polystrata_cli.updater.os.replace", side_effect=PermissionError("WinError 5")):
                with self.assertRaises(PermissionError):
                    _atomic_symlink_replace(reg_dir, Path("versions") / "1.1.0", _is_windows=True)
            self.assertTrue(reg_dir.is_dir() and not reg_dir.is_symlink())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(list(root.glob(".real-dir.*")), [])

            # _remove_reparse_pointer refuses non-reparse empty directories, never turns a regular
            # file's PermissionError into NotADirectoryError, and falls back to os.rmdir for a
            # symlink on Windows when unlink() raises PermissionError.
            empty_dir = root / "empty-real-dir"
            empty_dir.mkdir()
            with self.assertRaises(OSError):
                _remove_reparse_pointer(empty_dir, _is_windows=True)
            self.assertTrue(empty_dir.is_dir())

            reg_file = root / "readonly.txt"
            reg_file.write_text("data", encoding="utf-8")
            with mock.patch.object(Path, "unlink", side_effect=PermissionError("read-only")), \
                    mock.patch("polystrata_cli.updater.os.rmdir") as m_rmdir:
                with self.assertRaises(PermissionError):
                    _remove_reparse_pointer(reg_file, _is_windows=True)
                m_rmdir.assert_not_called()
            self.assertTrue(reg_file.is_file())

            with mock.patch.object(Path, "unlink", side_effect=PermissionError("dir symlink")), \
                    mock.patch("polystrata_cli.updater.os.rmdir") as m_rmdir:
                _remove_reparse_pointer(cur, _is_windows=True)
                m_rmdir.assert_called_once_with(cur)


class TestStartupUpdateNotification(unittest.TestCase):
    def test_disabled_flags_do_zero_io(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "update-check.json"
            called = {"n": 0}

            def _fetcher(url: str, timeout: float):
                called["n"] += 1
                return {"tag_name": "v9.9.9"}

            for kwargs in (
                {"env": {"POLYSTRATA_NO_UPDATE_CHECK": "1"}, "is_tty": True},
                {"env": {"CI": "true"}, "is_tty": True},
                {"env": {}, "is_tty": False},
                {"env": {}, "is_tty": True, "as_json": True},
                {"env": {}, "is_tty": True, "command": "update"},
            ):
                out = io.StringIO()
                res = maybe_notify_update(
                    "0.2.20", cache_path=cache, stream=out, fetcher=_fetcher, **kwargs
                )
                self.assertIsNone(res)
                self.assertEqual(out.getvalue(), "")
            self.assertEqual(called["n"], 0)
            self.assertFalse(cache.exists())

    def test_fresh_cache_prints_notice_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "update-check.json"
            now = 1_700_000_000.0
            cache.write_text(
                json.dumps({"checked_at": now - 60, "latest_version": "0.3.0", "current_version": "0.2.20"}),
                encoding="utf-8",
            )
            called = {"n": 0}
            out = io.StringIO()
            msg = maybe_notify_update(
                "0.2.20",
                env={},
                cache_path=cache,
                is_tty=True,
                now=now,
                stream=out,
                fetcher=lambda u, t: (called.__setitem__("n", called["n"] + 1), None)[1],
            )
            self.assertIsNotNone(msg)
            self.assertIn("0.3.0", out.getvalue())
            self.assertIn("polystrata update", out.getvalue())
            self.assertEqual(called["n"], 0)

    def test_expired_cache_offline_does_not_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "update-check.json"
            ev = threading.Event()

            def _slow_offline(url: str, timeout: float):
                ev.wait(1.0)
                raise OSError("network unreachable")

            out = io.StringIO()
            t0 = time.monotonic()
            res = maybe_notify_update(
                "0.2.20",
                env={},
                cache_path=cache,
                is_tty=True,
                stream=out,
                fetcher=_slow_offline,
            )
            elapsed = time.monotonic() - t0
            ev.set()
            self.assertIsNone(res)
            self.assertEqual(out.getvalue(), "")
            self.assertLess(elapsed, 0.2, f"startup update check blocked for {elapsed:.3f}s")


class TestBundleRootInstallDirInference(unittest.TestCase):
    def test_bundle_root_versions_infers_install_dir_and_install_dir_env_wins(self) -> None:
        fake_home = Path("/home/tester")

        # 1. POSIX POLYSTRATA_BUNDLE_ROOT=<custom>/versions/<ver> infers <custom>
        self.assertEqual(
            default_install_dir(
                {"POLYSTRATA_BUNDLE_ROOT": "/custom/polystrata/versions/0.2.20-poly.19"},
                windows=False,
                home=fake_home,
            ),
            Path("/custom/polystrata"),
        )
        # Trailing slash and redundant /./ normalized cleanly
        self.assertEqual(
            default_install_dir(
                {"POLYSTRATA_BUNDLE_ROOT": "/custom/polystrata/./versions/0.2.20-poly.19/"},
                windows=False,
                home=fake_home,
            ),
            Path("/custom/polystrata"),
        )
        # Windows POLYSTRATA_BUNDLE_ROOT=<custom>\versions\<ver> infers <custom>
        self.assertEqual(
            default_install_dir(
                {"POLYSTRATA_BUNDLE_ROOT": r"C:\Custom\PolyStrata\versions\0.2.20-poly.19"},
                windows=True,
                home=fake_home,
            ),
            Path(r"C:\Custom\PolyStrata"),
        )

        # 2. Explicit POLYSTRATA_INSTALL_DIR always overrides POLYSTRATA_BUNDLE_ROOT
        self.assertEqual(
            default_install_dir(
                {
                    "POLYSTRATA_INSTALL_DIR": "/explicit/install",
                    "POLYSTRATA_BUNDLE_ROOT": "/custom/polystrata/versions/0.2.20-poly.19",
                },
                windows=False,
                home=fake_home,
            ),
            Path("/explicit/install"),
        )

        # 3. Malformed, root-parent, relative, or non-versions/ paths fall back safely to defaults
        default_posix = fake_home / ".local" / "share" / "polystrata"
        for bad_posix in (
            "",
            "   ",
            "/versions/0.2.20-poly.19",
            "/custom/polystrata/current",
            "/custom/polystrata/versions",
            "/custom/polystrata/versions/..",
            "/custom/polystrata/versions/.",
            "/custom/polystrata/versions/0.2.20-poly.19/extra",
            "versions/0.2.20-poly.19",
            "custom/versions/0.2.20-poly.19",
            "/custom/polystrata/versions/.hidden",
            "/custom/polystrata/versions/bad\x00ver",
        ):
            with self.subTest(bad_posix=bad_posix):
                self.assertEqual(
                    default_install_dir({"POLYSTRATA_BUNDLE_ROOT": bad_posix}, windows=False, home=fake_home),
                    default_posix,
                )

        default_win = Path(r"C:\Users\tester\AppData\Local") / "PolyStrata"
        for bad_win in (
            r"C:\versions\0.2.20-poly.19",
            r"C:\Custom\PolyStrata\current",
            r"C:\Custom\PolyStrata\versions",
            r"C:\Custom\PolyStrata\versions\..",
            r"versions\0.2.20-poly.19",
            r"C:versions\0.2.20-poly.19",
        ):
            with self.subTest(bad_win=bad_win):
                self.assertEqual(
                    default_install_dir(
                        {
                            "LOCALAPPDATA": r"C:\Users\tester\AppData\Local",
                            "POLYSTRATA_BUNDLE_ROOT": bad_win,
                        },
                        windows=True,
                        home=fake_home,
                    ),
                    default_win,
                )

    def test_perform_update_check_uses_inferred_install_dir_from_bundle_root(self) -> None:
        is_win_host = os.name == "nt"
        with tempfile.TemporaryDirectory() as tmp, _ReleaseServer() as srv:
            root = Path(tmp)
            custom_inst = root / "custom-install"
            ver_dir = custom_inst / "versions" / "1.0.0"
            (ver_dir / "terminal").mkdir(parents=True)
            entry_py = ver_dir / "terminal" / "polystrata.py"
            entry_py.write_text("# v1.0.0\n", encoding="utf-8")
            (ver_dir / "VERSION").write_text("1.0.0\n", encoding="utf-8")
            os.symlink(os.path.join("versions", "1.0.0"), custom_inst / "current", target_is_directory=True)

            a_name = "polystrata-1.1.0-linux-x86_64.tar.gz"
            a_path, a_sha = _build_tar_gz(root / a_name, "1.1.0")
            srv.files[f"/dl/{a_name}"] = a_path.read_bytes()
            srv.files["/release"] = json.dumps(
                {"tag_name": "v1.1.0", "assets": [{"name": a_name, "url": f"{srv.base}/dl/{a_name}", "sha256": a_sha}]}
            ).encode("utf-8")

            res = perform_update(
                check_only=True,
                release_url=f"{srv.base}/release",
                entry_path=entry_py,
                env={"POLYSTRATA_BUNDLE_ROOT": str(ver_dir)},
                os_name="Linux",
                arch="x86_64",
                windows=is_win_host,
            )
            self.assertEqual(res.status, "available")
            self.assertEqual(res.current_version, "1.0.0")
            self.assertEqual(res.target_version, "1.1.0")
            self.assertEqual(res.install_dir, custom_inst.resolve())

    def test_bundle_root_dereferences_real_current_symlink_and_rejects_non_symlink_current(self) -> None:
        is_win_host = os.name == "nt"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            custom_inst = root / "custom-install"
            ver_dir = custom_inst / "versions" / "0.2.20-poly.19"
            ver_dir.mkdir(parents=True)
            cur_link = custom_inst / "current"
            os.symlink(os.path.join("versions", "0.2.20-poly.19"), cur_link, target_is_directory=True)

            fake_home = root / "home"
            expected_default = (
                fake_home / "AppData" / "Local" / "PolyStrata"
                if is_win_host
                else fake_home / ".local" / "share" / "polystrata"
            )
            # Real symlink `<install_dir>/current -> versions/<ver>` dereferences to `<install_dir>`
            self.assertEqual(
                default_install_dir(
                    {"POLYSTRATA_BUNDLE_ROOT": str(cur_link)},
                    windows=is_win_host,
                    home=fake_home,
                ),
                custom_inst,
            )

            # Plain regular directory `<other>/current` (not pointing to versions/<ver>) falls back to default
            plain_cur = root / "plain-install" / "current"
            plain_cur.mkdir(parents=True)
            self.assertEqual(
                default_install_dir(
                    {"POLYSTRATA_BUNDLE_ROOT": str(plain_cur)},
                    windows=is_win_host,
                    home=fake_home,
                ),
                expected_default,
            )

            # Non-existent `<missing>/current` safely falls back to default
            self.assertEqual(
                default_install_dir(
                    {"POLYSTRATA_BUNDLE_ROOT": str(root / "nonexistent" / "current")},
                    windows=is_win_host,
                    home=fake_home,
                ),
                expected_default,
            )

            # Windows `\\?\` extended path returned by realpath() on a junction strips `\\?\` cleanly
            with mock.patch("polystrata_cli.updater.os.path.exists", return_value=True), \
                    mock.patch(
                        "polystrata_cli.updater.os.path.realpath",
                        return_value=r"\\?\D:\Custom\PolyStrata\versions\0.2.20-poly.19",
                    ):
                self.assertEqual(
                    default_install_dir(
                        {"POLYSTRATA_BUNDLE_ROOT": r"D:\Custom\PolyStrata\current"},
                        windows=True,
                        home=fake_home,
                    ),
                    Path(r"D:\Custom\PolyStrata"),
                )


class TestPolyVersionAndPackagedProductVersion(unittest.TestCase):
    def test_parse_version_and_is_newer_total_order_equivalences_and_hostile_inputs(self) -> None:
        ordered = [
            "0.2.20-alpha.1",
            "0.2.20-rc.2",
            "0.2.20-rc.10",
            "0.2.20",
            "0.2.20-poly.1",
            "0.2.20-poly.9",
            "0.2.20-poly.10",
            "0.2.20-poly.19",
            "0.2.20-poly.20-rc.1",
            "0.2.20-poly.20-rc.2",
            "0.2.20-poly.20-rc.10",
            "0.2.20-poly.20",
            "0.2.20-poly.20.1",
            "0.2.20-poly.99",
            "0.2.20-poly.100",
            "0.2.21-rc.1",
            "0.2.21",
        ]
        parsed = [parse_version(v) for v in ordered]
        for i in range(len(ordered)):
            self.assertGreaterEqual(parsed[i][1], 0, f"expected valid parse for {ordered[i]}")
            for j in range(len(ordered)):
                self.assertEqual(
                    is_newer_version(ordered[i], ordered[j]),
                    i > j,
                    f"is_newer_version({ordered[i]!r}, {ordered[j]!r})",
                )
                self.assertEqual(
                    parsed[i] > parsed[j],
                    i > j,
                    f"parse_version({ordered[i]!r}) > parse_version({ordered[j]!r})",
                )

        # Equivalences: neither direction is strictly newer.
        for a, b in (
            ("v0.2.20-poly.20", "0.2.20-poly.20"),
            ("V0.2.20-poly.20", "0.2.20-poly.20"),
            ("0.2.20-poly.20+build.1", "0.2.20-poly.20"),
            ("0.2.20.0", "0.2.20"),
            ("0.2.20-poly.20.0", "0.2.20-poly.20"),
        ):
            with self.subTest(a=a, b=b):
                self.assertEqual(parse_version(a), parse_version(b))
                self.assertFalse(is_newer_version(a, b))
                self.assertFalse(is_newer_version(b, a))

        # Non-poly lookalikes fall into tier 0 (< base 0.2.20).
        for lookalike in (
            "0.2.20-polymer.1",
            "0.2.20-poly",
            "0.2.20-poly.",
            "0.2.20-poly.abc",
            "0.2.20poly.20",
        ):
            with self.subTest(lookalike=lookalike):
                key = parse_version(lookalike)
                self.assertEqual(key[1], 0, f"{lookalike} should be prerelease tier 0, got {key}")
                self.assertTrue(is_newer_version("0.2.20", lookalike))
                self.assertFalse(is_newer_version(lookalike, "0.2.20"))

        # Malformed / hostile inputs: tier -1, never raise TypeError, invalid candidate always False.
        hostile = (
            "",
            "   ",
            "unknown",
            "vv0.2.20",
            "0.2.20-",
            "0.2.20.",
            "+build",
            "0.2.20+",
            "0.2.20 +build",
            "0.2.20+bad space",
            "0.2.20-poly.21+\x1b[31mFAKE",
        )
        for bad in hostile:
            with self.subTest(bad=bad):
                key = parse_version(bad)
                self.assertEqual(key[1], -1, f"expected invalid tier -1 for {bad!r}, got {key}")
                self.assertFalse(is_newer_version(bad, "0.2.20"))
                self.assertFalse(is_newer_version(bad, "0.2.20-poly.20"))
                self.assertFalse(is_newer_version(bad, ""))
                self.assertTrue(is_newer_version("0.2.20", bad))
                self.assertTrue(is_newer_version("0.2.20-poly.1", bad))
                # Total order across valid and invalid tuples must never raise TypeError.
                _ = sorted([key, *parsed])

    def test_product_version_packaged_bundle_and_maybe_notify_update(self) -> None:
        from strata_cli import PRODUCT_VERSION

        # Source checkout fallback (no POLYSTRATA_BUNDLE_ROOT, repo has .git) -> strata_cli.PRODUCT_VERSION.
        self.assertEqual(product_version(env={}), PRODUCT_VERSION)

        with tempfile.TemporaryDirectory(prefix="ps-ver-") as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            bundle.mkdir()
            (bundle / "VERSION").write_text("0.2.20-poly.20\n", encoding="utf-8")
            env_pkg = {"POLYSTRATA_BUNDLE_ROOT": str(bundle)}
            self.assertEqual(product_version(env=env_pkg), "0.2.20-poly.20")

            # POLYSTRATA_BUNDLE_ROOT with leading `~` expands cleanly via Path.expanduser().
            tilde_home = root / "tilde-home"
            tilde_bundle = tilde_home / "ps-bundle"
            tilde_bundle.mkdir(parents=True)
            (tilde_bundle / "VERSION").write_text("0.2.20-poly.22\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"HOME": str(tilde_home), "USERPROFILE": str(tilde_home)}, clear=False):
                self.assertEqual(
                    product_version(env={"POLYSTRATA_BUNDLE_ROOT": "~/ps-bundle"}),
                    "0.2.20-poly.22",
                )

            # Hostile / oversized / control-char VERSION files are rejected safely.
            for bad_name, raw in (
                ("empty", b"   \n\t\n"),
                ("nul", b"0.2.20\x00evil\n"),
                ("ctrl", b"0.2.20\x1b[31m\n"),
                ("del", b"0.2.20\x7f\n"),
                ("non_utf8", b"\xff\xfe0.2.20\n"),
                ("oversized", b"0.2.20" + (b"x" * 5000)),
            ):
                bad_dir = root / f"bad-{bad_name}"
                bad_dir.mkdir()
                (bad_dir / "VERSION").write_bytes(raw)
                with self.subTest(bad_name=bad_name):
                    self.assertEqual(
                        product_version(env={"POLYSTRATA_BUNDLE_ROOT": str(bad_dir)}),
                        PRODUCT_VERSION,
                    )

            # Unpacked bundle without POLYSTRATA_BUNDLE_ROOT (no .git in parent_root) reads parent_root/VERSION.
            unpacked = root / "unpacked"
            fake_init = unpacked / "terminal" / "polystrata_cli" / "__init__.py"
            fake_init.parent.mkdir(parents=True)
            fake_init.write_text("# stub\n", encoding="utf-8")
            (unpacked / "VERSION").write_text("0.2.20-poly.20\n", encoding="utf-8")
            with mock.patch.object(polystrata_cli, "__file__", str(fake_init)):
                self.assertEqual(product_version(env={}), "0.2.20-poly.20")
                # Adding .git marks a source checkout so parent_root/VERSION is ignored.
                (unpacked / ".git").mkdir()
                self.assertEqual(product_version(env={}), PRODUCT_VERSION)

            # maybe_notify_update respects POLYSTRATA_BUNDLE_ROOT via product_version(env=env_map).
            cache = root / "update-check.json"
            now = time.time()
            cache.write_text(
                json.dumps({"checked_at": now - 60, "latest_version": "0.2.20-poly.20"}),
                encoding="utf-8",
            )
            out_same = io.StringIO()
            msg_same = maybe_notify_update(
                env=env_pkg,
                cache_path=cache,
                is_tty=True,
                now=now,
                stream=out_same,
                fetcher=lambda *a: self.fail("should use fresh cache"),
            )
            self.assertIsNone(msg_same)
            self.assertEqual(out_same.getvalue(), "")

            cache.write_text(
                json.dumps({"checked_at": now - 60, "latest_version": "0.2.20-poly.21"}),
                encoding="utf-8",
            )
            out_newer = io.StringIO()
            msg_newer = maybe_notify_update(
                env=env_pkg,
                cache_path=cache,
                is_tty=True,
                now=now,
                stream=out_newer,
                fetcher=lambda *a: self.fail("should use fresh cache"),
            )
            self.assertIsNotNone(msg_newer)
            self.assertIn("0.2.20-poly.21", out_newer.getvalue())
            self.assertIn("0.2.20-poly.20", out_newer.getvalue())

    def test_perform_update_poly_channel_transitions_and_v_prefix_normalization(self) -> None:
        is_win_host = os.name == "nt"
        cases = (
            ("0.2.20", "0.2.20-poly.20", "v0.2.20-poly.20", "available"),
            ("0.2.20-poly.9", "0.2.20-poly.10", "v0.2.20-poly.10", "available"),
            ("0.2.20-poly.20", "0.2.20", "v0.2.20", "up_to_date"),
            ("v0.2.20-poly.20", "0.2.20-poly.20", "v0.2.20-poly.20", "up_to_date"),
        )
        for installed_dir_name, target_ver, target_tag, expected_status in cases:
            with self.subTest(installed=installed_dir_name, target=target_ver):
                with tempfile.TemporaryDirectory(prefix="ps-upd-poly-") as tmp, _ReleaseServer() as srv:
                    root = Path(tmp)
                    inst = root / "install"
                    ver_dir = inst / "versions" / installed_dir_name
                    (ver_dir / "terminal").mkdir(parents=True)
                    entry_py = ver_dir / "terminal" / "polystrata.py"
                    entry_py.write_text("# stub\n", encoding="utf-8")
                    (ver_dir / "VERSION").write_text(f"{installed_dir_name}\n", encoding="utf-8")
                    if is_win_host:
                        (inst / "current").mkdir(parents=True)
                        (inst / "current" / "current.txt").write_text(
                            f"versions/{installed_dir_name}\n",
                            encoding="utf-8",
                        )
                    else:
                        os.symlink(
                            os.path.join("versions", installed_dir_name),
                            inst / "current",
                            target_is_directory=True,
                        )
                    self.assertEqual(_installed_version(inst), installed_dir_name.lstrip("vV"))

                    a_name = f"polystrata-{target_ver}-linux-x86_64.tar.gz"
                    a_path, a_sha = _build_tar_gz(root / a_name, target_ver)
                    srv.files[f"/dl/{a_name}"] = a_path.read_bytes()
                    srv.files["/release"] = json.dumps(
                        {
                            "tag_name": target_tag,
                            "assets": [{"name": a_name, "url": f"{srv.base}/dl/{a_name}", "sha256": a_sha}],
                        }
                    ).encode("utf-8")

                    res = perform_update(
                        check_only=True,
                        install_dir=inst,
                        release_url=f"{srv.base}/release",
                        entry_path=entry_py,
                        env={},
                        os_name="Linux",
                        arch="x86_64",
                        windows=is_win_host,
                    )
                    self.assertEqual(res.status, expected_status, res.message)
                    self.assertEqual(res.current_version, installed_dir_name.lstrip("vV"))
                    self.assertEqual(res.target_version, target_ver)

    def test_installed_version_handles_utf8_bom_and_corrupt_version_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-ver-bom-") as tmp, _ReleaseServer() as srv:
            root = Path(tmp)

            # 1. UTF-8 BOM in current/VERSION -> cleanly parsed as 0.2.20-poly.20 (up_to_date, no loop).
            inst_bom = root / "inst-bom"
            (inst_bom / "current").mkdir(parents=True)
            (inst_bom / "current" / "VERSION").write_bytes(b"\xef\xbb\xbf0.2.20-poly.20\r\n")
            self.assertEqual(_installed_version(inst_bom), "0.2.20-poly.20")

            a_name = "polystrata-0.2.20-poly.20-linux-x86_64.tar.gz"
            a_path, a_sha = _build_tar_gz(root / a_name, "0.2.20-poly.20")
            srv.files[f"/dl/{a_name}"] = a_path.read_bytes()
            srv.files["/release"] = json.dumps(
                {
                    "tag_name": "v0.2.20-poly.20",
                    "assets": [{"name": a_name, "url": f"{srv.base}/dl/{a_name}", "sha256": a_sha}],
                }
            ).encode("utf-8")

            res_bom = perform_update(
                check_only=True,
                install_dir=inst_bom,
                release_url=f"{srv.base}/release",
                entry_path=inst_bom / "current" / "polystrata.py",
                env={},
                os_name="Linux",
                arch="x86_64",
                windows=True,
            )
            self.assertEqual(res_bom.status, "up_to_date")
            self.assertEqual(res_bom.current_version, "0.2.20-poly.20")

            # 2. UTF-8 BOM + Windows backslash in current/current.txt -> parsed cleanly on any OS.
            inst_ptr = root / "inst-ptr"
            (inst_ptr / "current").mkdir(parents=True)
            (inst_ptr / "current" / "current.txt").write_bytes(b"\xef\xbb\xbfversions\\v0.2.20-poly.20\r\n")
            self.assertEqual(_installed_version(inst_ptr), "0.2.20-poly.20")

            # 3. Corrupt non-UTF-8 current/VERSION -> returns None without raising UnicodeDecodeError.
            inst_corrupt = root / "inst-corrupt"
            (inst_corrupt / "current").mkdir(parents=True)
            (inst_corrupt / "current" / "VERSION").write_bytes(b"\xff\xfe\x00bad")
            self.assertIsNone(_installed_version(inst_corrupt))


if __name__ == "__main__":
    unittest.main()
