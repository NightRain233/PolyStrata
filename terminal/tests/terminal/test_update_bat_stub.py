"""P5 (0.2.16): an old clone's UPDATE.bat ends cleanly after the pull that removed it.

A clone of 0.2.15 or earlier runs its own UPDATE.bat. The whole file is one ( ... ) block, so cmd has it in memory, but cmd opens a running
.bat file again after each program it calls. The pull inside it brought the 0.2.16 layout, which had no UPDATE.bat, so after
`call START-HERE.bat --update` cmd printed "The batch file cannot be found." twice and the exit code was 1, though the update had finished
(USERTEST-WIN K6). The 0.2.16 layout keeps a short UPDATE.bat, so the file is there again; its saved read position lies past the end of
the short stub and cmd just ends.
"""
import json
import locale
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STUB = REPO / "UPDATE.bat"
START_HERE = REPO / "START-HERE.bat"
OLD_UPDATE_BAT_BYTES = 4000          # v0.2.15's UPDATE.bat with CRLF line ends: the read position cmd keeps is near its end


def _decode_cmd_output(raw: bytes | None) -> str:
    """Decode cmd.exe stdout/stderr bytes across UTF-8 and Windows code pages (e.g. CP936/GBK) without raising."""
    if not raw:
        return ""
    candidates: list[str] = ["utf-8"]
    preferred = locale.getpreferredencoding(False)
    for enc in (preferred, "cp936", "gbk"):
        if enc and enc.lower() not in {c.lower() for c in candidates}:
            candidates.append(enc)
    for enc in candidates:
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_bat_section(text: str, label: str) -> str:
    """Return the text of a `:label` section up to the next top-level `:label` or EOF."""
    lines = text.replace("\r\n", "\n").splitlines()
    start = None
    for idx, line in enumerate(lines):
        if line.strip().lower() == f":{label.lower()}":
            start = idx + 1
            break
    if start is None:
        raise AssertionError(f"missing :{label} section in START-HERE.bat")
    out = []
    for line in lines[start:]:
        stripped = line.strip()
        if stripped.startswith(":") and not stripped.startswith("::"):
            break
        out.append(line)
    return "\n".join(out)


def _extract_outer_paren_block(section: str) -> str:
    """Return the body inside the section's single top-level `(...)` pre-read block."""
    lines = section.splitlines()
    open_idx = None
    for idx, line in enumerate(lines):
        if line.strip() == "(":
            open_idx = idx
            break
    if open_idx is None:
        raise AssertionError(f"missing parenthesized block in section:\n{section}")
    depth = 0
    body = []
    for line in lines[open_idx:]:
        stripped = line.strip()
        if stripped.startswith("rem ") or stripped.lower() == "rem":
            body.append(line)
            continue
        depth += stripped.count("(") - stripped.count(")")
        body.append(line)
        if depth == 0:
            break
    if depth != 0:
        raise AssertionError(f"unbalanced parentheses in section:\n{section}")
    return "\n".join(body)


def old_shaped_update_bat() -> bytes:
    """The shape of v0.2.15's file: the whole body in one block, ending with the call of START-HERE.bat --update and an exit."""
    pad = "".join(f"  rem padding line {i:03d} so that this file is as long as the real one was\r\n" for i in range(38))
    text = ("@echo off\r\nsetlocal\r\ncd /d \"%~dp0\"\r\n(\r\n" + pad +
            "  call \"%~dp0START-HERE.bat\" --update %*\r\n  if not errorlevel 1 echo done-in-memory\r\n  exit /b\r\n)\r\n")
    return text.encode("ascii")


class Text(unittest.TestCase):
    def test_the_stub_is_there_short_and_calls_the_update(self):
        data = STUB.read_bytes()
        text = data.decode("ascii")
        self.assertLess(len(data), OLD_UPDATE_BAT_BYTES - 1000)           # shorter than the read position of the file it replaces
        self.assertIn('call "%~dp0START-HERE.bat" --update %*', text)
        self.assertIn("exit /b %errorlevel%", text)
        self.assertTrue(text.startswith("@echo off"))
        self.assertNotIn("\n\n", text.replace("\r\n", "\n"))

    def test_it_is_a_batch_file_with_cr_lf_line_ends(self):
        self.assertIn(b"\r\n", STUB.read_bytes())
        self.assertIn("*.bat text eol=crlf", (REPO / ".gitattributes").read_text(encoding="utf-8"))


@unittest.skipUnless(sys.platform == "win32" and shutil.which("cmd"), "needs Windows cmd")
class Run(unittest.TestCase):
    def run_update(self, replace_with):
        """Run an old-shaped UPDATE.bat whose START-HERE.bat (fake) does what the pull did: remove it, or put `replace_with` in its place."""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "UPDATE.bat").write_bytes(old_shaped_update_bat())
            if replace_with is None:
                swap = 'del "%~dp0UPDATE.bat"\r\n'
            else:
                (folder / "UPDATE.new").write_bytes(replace_with)
                swap = 'del "%~dp0UPDATE.bat"\r\ncopy /y "%~dp0UPDATE.new" "%~dp0UPDATE.bat" >nul\r\n'
            (folder / "START-HERE.bat").write_bytes(("@echo off\r\necho fake-start-here %*\r\n" + swap + "exit /b 0\r\n").encode("ascii"))
            env = {k: v for k, v in os.environ.items() if k != "NoDefaultCurrentDirectoryInExePath"}
            raw = subprocess.run(["cmd", "/d", "/c", str(folder / "UPDATE.bat")], stdin=subprocess.DEVNULL,
                                 capture_output=True, cwd=d, env=env, timeout=60)
        return raw.returncode, _decode_cmd_output(raw.stdout), _decode_cmd_output(raw.stderr)

    def test_without_the_stub_the_old_file_ends_with_the_error_and_exit_1(self):
        rc, _, stderr = self.run_update(None)                           # the reproduction of K6
        self.assertEqual(rc, 1)
        # cmd prints "The batch file cannot be found." in the console's language, so the test checks its shape:
        # the same line twice
        lines = [line for line in stderr.splitlines() if line.strip()]
        self.assertEqual(len(lines), 2, stderr)
        self.assertEqual(lines[0], lines[1])

    def test_with_the_stub_it_ends_cleanly(self):
        rc, stdout, stderr = self.run_update(STUB.read_bytes())
        self.assertEqual(rc, 0, stdout + stderr)
        self.assertEqual(stderr.strip(), "")        # cmd's "cannot be found", in any language, is not there
        self.assertIn("fake-start-here --update", stdout)

    def test_the_stub_run_by_hand_passes_its_arguments_and_the_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shutil.copy(STUB, folder / "UPDATE.bat")
            (folder / "START-HERE.bat").write_bytes(b"@echo off\r\necho args=%*\r\nexit /b 3\r\n")
            env = {k: v for k, v in os.environ.items() if k != "NoDefaultCurrentDirectoryInExePath"}
            raw = subprocess.run(["cmd", "/d", "/c", str(folder / "UPDATE.bat"), "--yes"], stdin=subprocess.DEVNULL,
                                 capture_output=True, cwd=d, env=env, timeout=60)
        stdout = _decode_cmd_output(raw.stdout)
        self.assertEqual(raw.returncode, 3)
        self.assertIn("args=--update --yes", stdout)


class StartHereBatText(unittest.TestCase):
    """Structural and decoding checks for START-HERE.bat (run on all platforms)."""

    def test_crlf_setlocal_and_no_top_level_delayed_expansion(self):
        raw = START_HERE.read_bytes()
        self.assertIn(b"\r\n", raw)
        self.assertEqual(raw.replace(b"\r\n", b"").find(b"\n"), -1, "START-HERE.bat must use pure CRLF")
        text = raw.decode("utf-8")
        lines = [line.strip() for line in text.replace("\r\n", "\n").splitlines()]
        self.assertEqual(lines[0].lower(), "@echo off")
        self.assertIn("setlocal", [line.lower() for line in lines])
        # Delayed expansion must never be enabled before :bundled (so paths/args with ! stay intact)
        bundled_idx = text.lower().index(":bundled")
        self.assertNotIn("enabledelayedexpansion", text[:bundled_idx].lower())

    def test_bundled_and_run_preserve_exit_code_after_pause_inside_preread_block(self):
        text = START_HERE.read_bytes().decode("utf-8")
        expected = {
            "bundled": '"python\\python.exe" setup.py %*',
            "run": '".venv\\Scripts\\python.exe" setup.py %*',
        }
        for label, invoke in expected.items():
            with self.subTest(label=label):
                section = _extract_bat_section(text, label)
                block = _extract_outer_paren_block(section)
                lower = block.lower()
                self.assertIn(invoke, block)
                self.assertIn("if errorlevel 1 (", lower)
                # No label seeks inside the pre-read block (--update may overwrite START-HERE.bat on disk)
                self.assertIsNone(re.search(r"(?im)^\s*(?:goto|call)\s+:", block), block)
                # Never use parse-time %errorlevel% directly in exit /b inside a parenthesized block
                self.assertIsNone(re.search(r"(?i)exit\s+/b\s+%errorlevel%", block), block)
                # Must capture runtime ERRORLEVEL before pause, then enable delayed expansion ONLY after pause
                invoke_pos = block.index(invoke)
                save_match = re.search(r'(?i)call\s+set\s+"([A-Za-z0-9_]+)=%%errorlevel%%"', block)
                self.assertIsNotNone(save_match, f":{label} must save %%ERRORLEVEL%% before pause:\n{block}")
                rc_var = save_match.group(1)
                pause_match = re.search(r"(?im)^\s*pause\s*$", block)
                self.assertIsNotNone(pause_match, f":{label} missing pause:\n{block}")
                delayed_match = re.search(r"(?im)^\s*setlocal\s+EnableDelayedExpansion\s*$", block)
                self.assertIsNotNone(delayed_match, f":{label} must enable delayed expansion after pause:\n{block}")
                exit_rc_match = re.search(rf"(?im)^\s*exit\s+/b\s+!{re.escape(rc_var)}!\s*$", block)
                self.assertIsNotNone(exit_rc_match, f":{label} must exit with !{rc_var}!:\n{block}")
                else_match = re.search(r"(?im)^\s*\)\s*else\s*\(\s*$", block)
                self.assertIsNotNone(else_match, f":{label} must use mutually exclusive if/else:\n{block}")
                exit_zero_match = re.search(r"(?im)^\s*exit\s+/b\s+0\s*$", block[else_match.end():])
                self.assertIsNotNone(exit_zero_match, f":{label} else branch must exit /b 0:\n{block}")
                self.assertLess(invoke_pos, save_match.start())
                self.assertLess(save_match.start(), pause_match.start())
                self.assertLess(pause_match.start(), delayed_match.start())
                self.assertLess(delayed_match.start(), exit_rc_match.start())
                self.assertLess(exit_rc_match.start(), else_match.start())
                # EnableDelayedExpansion must not appear anywhere before pause inside the section
                self.assertNotIn("enabledelayedexpansion", block[:pause_match.end()].lower())
                # No trailing sibling bare `exit /b` after the else block
                after_else_exit = block[else_match.end() + exit_zero_match.end():]
                self.assertIsNone(re.search(r"(?im)^\s*exit\s+/b\b", after_else_exit), block)

    def test_decode_cmd_output_handles_utf8_cp936_and_invalid_bytes(self):
        self.assertEqual(_decode_cmd_output(None), "")
        self.assertEqual(_decode_cmd_output(b""), "")
        self.assertEqual(_decode_cmd_output("ok: ready\r\n".encode("utf-8")), "ok: ready\r\n")
        cp936_bytes = b"error: pending rollback\r\n" + "请按任意键继续. . .\r\n".encode("gbk")
        decoded_cp936 = _decode_cmd_output(cp936_bytes)
        self.assertIn("error: pending rollback", decoded_cp936)
        self.assertIn("请按任意键继续", decoded_cp936)
        invalid_bytes = b"ascii-line\r\n\xff\xfe\x80\r\n"
        decoded_invalid = _decode_cmd_output(invalid_bytes)
        self.assertIn("ascii-line", decoded_invalid)


@unittest.skipUnless(sys.platform == "win32" and shutil.which("cmd"), "requires real Windows cmd.exe")
class StartHereBatRun(unittest.TestCase):
    """Real Windows cmd.exe execution tests for START-HERE.bat (:bundled and :run) and UPDATE.bat."""

    _seed_tmp = None
    _seed_venv: Path | None = None

    @classmethod
    def setUpClass(cls):
        cls._seed_tmp = tempfile.TemporaryDirectory(prefix="start-here-seed-")
        cls._seed_venv = Path(cls._seed_tmp.name) / "venv"
        venv.create(cls._seed_venv, with_pip=False)

    @classmethod
    def tearDownClass(cls):
        if cls._seed_tmp is not None:
            cls._seed_tmp.cleanup()
            cls._seed_tmp = None
            cls._seed_venv = None

    def _prepare_fixture(self, root: Path, mode: str) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(START_HERE, root / "START-HERE.bat")
        shutil.copyfile(STUB, root / "UPDATE.bat")
        term = root / "terminal"
        term.mkdir(parents=True, exist_ok=True)
        if mode == "bundled":
            py_dir = term / "python"
            py_dir.mkdir(parents=True, exist_ok=True)
            for item in (self._seed_venv / "Scripts").iterdir():
                if item.is_file() and item.suffix.lower() in (".exe", ".dll"):
                    shutil.copyfile(item, py_dir / item.name)
            cfg = self._seed_venv / "pyvenv.cfg"
            if cfg.is_file():
                shutil.copyfile(cfg, term / "pyvenv.cfg")
                shutil.copyfile(cfg, py_dir / "pyvenv.cfg")
        elif mode == "run":
            shutil.copytree(self._seed_venv, term / ".venv")
        else:
            raise ValueError(mode)
        (term / "setup.py").write_text(
            "import json, os, pathlib, sys\n"
            "out = pathlib.Path(os.environ['TEST_RESULT_JSON'])\n"
            "out.write_text(json.dumps({\n"
            "    'argv': sys.argv[1:],\n"
            "    'cwd': os.getcwd(),\n"
            "    'nousersite': os.environ.get('PYTHONNOUSERSITE', ''),\n"
            "}), encoding='utf-8')\n"
            "overwrite = os.environ.get('TEST_OVERWRITE_BAT')\n"
            "if overwrite is not None:\n"
            "    bat = pathlib.Path(__file__).resolve().parents[1] / 'START-HERE.bat'\n"
            "    bat.write_bytes(overwrite.encode('ascii'))\n"
            "sys.exit(int(os.environ['TEST_EXIT_CODE']))\n",
            encoding="utf-8",
        )
        return term

    def _run_bat(self, work: Path, bat_name: str, args: list[str], *, exit_code: int,
                 overwrite_bat: str | None = None) -> tuple[int, str, str, dict]:
        result_json = work / "result.json"
        if result_json.exists():
            result_json.unlink()
        env = {k: v for k, v in os.environ.items() if k not in ("NoDefaultCurrentDirectoryInExePath", "PYTHONNOUSERSITE")}
        env["_STRATA_RC"] = "99"                                       # must not leak into exit code when child returns 0 or non-zero
        env["TEST_EXIT_CODE"] = str(exit_code)
        env["TEST_RESULT_JSON"] = str(result_json)
        if overwrite_bat is not None:
            env["TEST_OVERWRITE_BAT"] = overwrite_bat
        else:
            env.pop("TEST_OVERWRITE_BAT", None)
        raw = subprocess.run(
            ["cmd.exe", "/d", "/c", bat_name, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            cwd=str(work),
            env=env,
            timeout=60,
        )
        stdout = _decode_cmd_output(raw.stdout)
        stderr = _decode_cmd_output(raw.stderr)
        self.assertTrue(
            result_json.is_file(),
            f"setup.py stub did not run (rc={raw.returncode}): stdout={stdout!r} stderr={stderr!r}",
        )
        data = json.loads(result_json.read_text(encoding="utf-8"))
        return raw.returncode, stdout, stderr, data

    def test_direct_and_update_bat_preserve_exact_exit_codes_with_devnull_stdin(self):
        for mode in ("bundled", "run"):
            with tempfile.TemporaryDirectory(prefix=f"start-here-{mode}-") as d:
                work = Path(d)
                self._prepare_fixture(work, mode)
                for code in (0, 1, 2, 7):
                    with self.subTest(entry="START-HERE.bat", mode=mode, exit_code=code):
                        rc, stdout, stderr, data = self._run_bat(work, "START-HERE.bat", ["--update", "--yes"], exit_code=code)
                        self.assertEqual(rc, code, stdout + stderr)
                        self.assertEqual(data["argv"], ["--update", "--yes"])
                        self.assertEqual(data["nousersite"], "1" if mode == "bundled" else "")
                    with self.subTest(entry="UPDATE.bat", mode=mode, exit_code=code):
                        rc, stdout, stderr, data = self._run_bat(work, "UPDATE.bat", ["--yes"], exit_code=code)
                        self.assertEqual(rc, code, stdout + stderr)
                        self.assertEqual(data["argv"], ["--update", "--yes"])
                        self.assertEqual(data["nousersite"], "1" if mode == "bundled" else "")

    def test_spaces_exclamation_and_literal_bang_path_stay_intact(self):
        for mode in ("bundled", "run"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(prefix="start-here-bang-") as d:
                work = Path(d) / "dir! with spaces"
                term = self._prepare_fixture(work, mode)
                data_arg = str(work / "data! folder")
                rc, stdout, stderr, data = self._run_bat(
                    work, "START-HERE.bat", ["--update", "--data-dir", data_arg, "--literal", "!PATH!", "--tag!"], exit_code=1
                )
                self.assertEqual(rc, 1, stdout + stderr)
                self.assertEqual(data["argv"], ["--update", "--data-dir", data_arg, "--literal", "!PATH!", "--tag!"])
                self.assertEqual(Path(data["cwd"]).resolve(), term.resolve())

    def test_update_self_overwrite_completes_from_preread_block_with_exact_exit_code(self):
        replacement = "@echo off\r\nrem completely different shorter content\r\nexit /b 99\r\n"
        for mode in ("bundled", "run"):
            for code in (0, 1, 7):
                with self.subTest(mode=mode, exit_code=code), tempfile.TemporaryDirectory(prefix="start-here-ow-") as d:
                    work = Path(d)
                    self._prepare_fixture(work, mode)
                    rc, stdout, stderr, _ = self._run_bat(
                        work, "START-HERE.bat", ["--update", "--yes"], exit_code=code, overwrite_bat=replacement
                    )
                    self.assertEqual(rc, code, stdout + stderr)
                    self.assertEqual(stderr.strip(), "", stderr)


if __name__ == "__main__":
    unittest.main()
