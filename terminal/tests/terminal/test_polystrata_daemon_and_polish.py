"""Unit tests for PolyStrata daemon mode, stop/status, Coding Agent auto-start, doctor agents, and onboarding polish."""
from __future__ import annotations

import http.server
import io
import json
import os
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = TERMINAL_DIR.parent
for _p in (str(TERMINAL_DIR), str(TERMINAL_DIR / "tools"), str(REPO_ROOT / "engine" / "metal")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import polystrata  # noqa: E402
import setup as setup_mod  # noqa: E402
from polystrata_cli import agents as agents_mod  # noqa: E402
from polystrata_cli import daemon as daemon_mod  # noqa: E402
from polystrata_cli import doctor as doctor_mod  # noqa: E402
from polystrata_cli import probe as probe_mod  # noqa: E402
from polystrata_cli import serve_cmd, setup_cmd  # noqa: E402


def _isolated_env(base: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(base / "home"),
        "XDG_CONFIG_HOME": str(base / "xdg-cfg"),
        "XDG_DATA_HOME": str(base / "xdg-data"),
        "XDG_STATE_HOME": str(base / "xdg-state"),
        "LOCALAPPDATA": str(base / "local-appdata"),
        "APPDATA": str(base / "roaming-appdata"),
    }
    if extra:
        env.update(extra)
    return env


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_kv(key: str, type_id: int, payload: bytes) -> bytes:
    return _gguf_str(key) + struct.pack("<I", type_id) + payload


def _gguf_str_array(items: list[str]) -> bytes:
    return struct.pack("<IQ", 8, len(items)) + b"".join(_gguf_str(x) for x in items)


def _write_synthetic_gguf(path: Path, *, arch: str = "qwen4exp", name: str = "Test Qwen4") -> Path:
    kvs = [
        _gguf_kv("general.architecture", 8, _gguf_str(arch)),
        _gguf_kv("general.name", 8, _gguf_str(name)),
        _gguf_kv(f"{arch}.context_length", 4, struct.pack("<I", 32768)),
        _gguf_kv("tokenizer.ggml.model", 8, _gguf_str("gpt2")),
        _gguf_kv("tokenizer.ggml.pre", 8, _gguf_str("qwen35")),
        _gguf_kv("tokenizer.ggml.tokens", 9, _gguf_str_array(["!", "a", "b", "ab"])),
        _gguf_kv("tokenizer.ggml.merges", 9, _gguf_str_array(["a b"])),
    ]
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs)) + b"".join(kvs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header)
    return path


def _make_fake_engine_dir(base: Path) -> Path:
    eng = base / "engine"
    eng.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    poly = eng / f"strata-poly{ext}"
    poly.write_bytes(b"fake-poly")
    poly.chmod(0o755)
    return eng


def _make_fake_tokenizer(tok_dir: Path) -> Path:
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "vocab.json").write_text('{"a": 0}', encoding="utf-8")
    return tok_dir


def _write_model_config(
    cfg_dir: Path,
    filename: str,
    *,
    model_id: str,
    exe: Path,
    tok_dir: Path,
    port: int = 8080,
    host: str | None = None,
    api_key: str | None = None,
) -> Path:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, object] = {
        "exe": str(exe),
        "args": ["--max-context", "8192"],
        "tokenizer": str(tok_dir),
        "model_name": model_id,
        "port": port,
    }
    if host is not None:
        cfg["host"] = host
    if api_key is not None:
        cfg["api_key"] = api_key
    p = cfg_dir / filename
    p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return p


class _FakeProc:
    def __init__(self, pid: int = 42424, *, exit_after: int | None = None, returncode: int = 1) -> None:
        self.pid = pid
        self._exit_after = exit_after
        self._polls = 0
        self.returncode: int | None = None
        self._rc = returncode
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        self._polls += 1
        if self._exit_after is not None and self._polls >= self._exit_after:
            self.returncode = self._rc
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        return int(self.returncode or 0)


class _HealthHttpServer:
    def __init__(self, payload: dict[str, object], *, required_bearer: str | None = None) -> None:
        self.payload = payload
        self.required_bearer = required_bearer
        self.seen_auth: list[str] = []
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parent.seen_auth.append(self.headers.get("Authorization", ""))
                if parent.required_bearer and self.headers.get("Authorization", "") != f"Bearer {parent.required_bearer}":
                    body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps(parent.payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _HealthHttpServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestDaemonLifecycle(unittest.TestCase):
    def test_start_daemon_happy_path_permissions_progress_and_no_secret_on_disk(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-d-ok-") as td:
            base = Path(td)
            env = _isolated_env(base)
            eph_cfg = {"exe": "/bin/poly", "args": [], "api_key": "must-strip-secret"}
            eph = daemon_mod.ephemeral_config_path(8090, env=env)

            spawn_seen: dict[str, object] = {}
            fake_proc = _FakeProc(pid=51515)

            def fake_popen(cmd, **kw):
                spawn_seen["cmd"] = list(cmd)
                spawn_seen["kw"] = dict(kw)
                kw["stdout"].write(b"server boot line\n")
                kw["stdout"].flush()
                return fake_proc

            clock = {"t": 100.0}
            polls = {"n": 0}
            cmd_calls = {"n": 0}
            tok_calls = {"n": 0}

            def fake_cmdline(pid: int) -> list[str]:
                cmd_calls["n"] += 1
                if cmd_calls["n"] == 1:
                    return ["/usr/bin/python3", "server.py", "--port", "8090"]
                return ["/Library/Python/bin/python3", "server.py", "--port", "8090"]

            def fake_token(pid: int) -> str:
                tok_calls["n"] += 1
                return f"tok:{pid}:v{tok_calls['n']}"

            def fake_health(host, port, *, timeout=2.0):
                polls["n"] += 1
                if polls["n"] == 1:
                    return 0, {}  # pre-flight check: port free
                if polls["n"] == 2:
                    # Non-PolyStrata service MUST NOT be accepted as ready even if loaded=True.
                    return 200, {"service": "other-app", "loaded": True}
                if polls["n"] < 5:
                    return 200, {"service": "strata", "loaded": False}
                return 200, {"service": "strata", "loaded": True, "model": "qwen4-ready"}

            def fake_sleep(dt: float) -> None:
                clock["t"] += 3.0

            err = io.StringIO()
            rec = daemon_mod.start_daemon(
                ["python3", "server.py", "--port", "8090"],
                {"STRATA_API_KEY": "top-secret-xyz"},
                base,
                host="0.0.0.0",
                port=8090,
                model="qwen4",
                mode="direct-gguf",
                config_path=eph,
                ephemeral_config_path=eph,
                api_key="top-secret-xyz",
                timeout=30.0,
                env=env,
                stderr=err,
                ephemeral_config=eph_cfg,
                popen_fn=fake_popen,
                health_fn=fake_health,
                start_token_fn=fake_token,
                command_line_fn=fake_cmdline,
                is_same_fn=lambda pid, tok, cmd: False,
                sleep_fn=fake_sleep,
                monotonic_fn=lambda: clock["t"],
            )

            self.assertEqual(rec["pid"], 51515)
            # OS-observed cmd & token refreshed after readiness (handles macOS python wrapper execve).
            self.assertEqual(rec["cmd"], ["/Library/Python/bin/python3", "server.py", "--port", "8090"])
            self.assertEqual(rec["token"], "tok:51515:v2")
            self.assertEqual(rec["model"], "qwen4-ready")
            self.assertTrue(rec["api_key_configured"])
            self.assertFalse(rec["lazy_load"])
            self.assertNotIn("must-strip-secret", eph.read_text(encoding="utf-8"))
            # Progress line emitted after >=5s elapsed.
            self.assertIn("Waiting for qwen4 on http://127.0.0.1:8090", err.getvalue())
            # Detached flags & log file handle closed right after Popen returned.
            self.assertTrue(spawn_seen["kw"]["stdout"].closed)
            self.assertEqual(spawn_seen["kw"]["stdin"], subprocess.DEVNULL)
            self.assertEqual(spawn_seen["kw"]["stderr"], subprocess.STDOUT)
            self.assertTrue(spawn_seen["kw"]["close_fds"])
            if os.name != "nt":
                self.assertTrue(spawn_seen["kw"]["start_new_session"])

            rec_path = daemon_mod.daemon_record_path(8090, env=env)
            log_path = daemon_mod.daemon_log_path(8090, env=env)
            raw_rec = rec_path.read_text(encoding="utf-8")
            self.assertNotIn("top-secret-xyz", raw_rec)
            self.assertIn("server boot line", log_path.read_text(encoding="utf-8"))
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(daemon_mod.daemon_dir(env).stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(rec_path.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(eph.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(log_path.stat().st_mode), 0o600)

    def test_windows_detached_spawn_flags_and_breakaway_fallback(self) -> None:
        from strata_control.childenv import (
            CREATE_BREAKAWAY_FROM_JOB,
            CREATE_NEW_PROCESS_GROUP,
            CREATE_NO_WINDOW,
        )

        seen_flags: list[int] = []

        def fake_popen(cmd, **kw):
            cf = kw.get("creationflags", 0)
            seen_flags.append(cf)
            if len(seen_flags) == 1:
                raise OSError("access denied for breakaway")
            return _FakeProc(pid=1234)

        with tempfile.TemporaryDirectory(prefix="ps-win-spawn-") as td:
            log_p = Path(td) / "out.log"
            with open(log_p, "wb") as fh, mock.patch.object(sys, "platform", "win32"):
                proc = daemon_mod._spawn_detached(
                    ["python.exe", "server.py"],
                    child_env={},
                    cwd=Path(td),
                    log_fh=fh,
                    popen_fn=fake_popen,
                )
        self.assertEqual(proc.pid, 1234)
        self.assertEqual(
            seen_flags,
            [
                CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB | CREATE_NO_WINDOW,
                CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
            ],
        )
        # Never set DETACHED_PROCESS (0x08) alongside CREATE_NO_WINDOW.
        for cf in seen_flags:
            self.assertEqual(cf & 0x00000008, 0)

    def test_port_lock_ephemeral_written_inside_lock_and_owner_guarded_remove(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-d-lock-") as td:
            base = Path(td)
            env = _isolated_env(base)
            eph = daemon_mod.ephemeral_config_path(8097, env=env)

            # 1. Holding _port_start_lock blocks a concurrent start_daemon with exit 2 and writes nothing.
            with daemon_mod._port_start_lock(8097, env):
                with self.assertRaises(daemon_mod.DaemonError) as ctx_lock:
                    daemon_mod.start_daemon(
                        ["python3", "server.py"],
                        {},
                        base,
                        host="127.0.0.1",
                        port=8097,
                        model="m",
                        mode="direct-gguf",
                        config_path=eph,
                        ephemeral_config_path=eph,
                        ephemeral_config={"exe": "x"},
                        env=env,
                        health_fn=lambda *a, **kw: (0, {}),
                    )
            self.assertEqual(ctx_lock.exception.exit_code, 2)
            self.assertIn("already in progress", ctx_lock.exception.message)
            self.assertFalse(eph.exists())

            # 2. Failed port check does NOT write ephemeral_config_path.
            with self.assertRaises(daemon_mod.DaemonError) as ctx_occ:
                daemon_mod.start_daemon(
                    ["python3", "server.py"],
                    {},
                    base,
                    host="127.0.0.1",
                    port=8097,
                    model="m",
                    mode="direct-gguf",
                    config_path=eph,
                    ephemeral_config_path=eph,
                    ephemeral_config={"exe": "x"},
                    env=env,
                    health_fn=lambda *a, **kw: (200, {"service": "other"}),
                )
            self.assertEqual(ctx_occ.exception.exit_code, 2)
            self.assertFalse(eph.exists())

            # 3. Owner-guarded _remove_record_files never deletes another PID's record.
            rec_path = daemon_mod.daemon_record_path(8097, env=env)
            other_rec = {
                "schema": 1,
                "pid": 22222,
                "token": "tok:22222",
                "cmd": ["python3", "server.py"],
                "host": "127.0.0.1",
                "port": 8097,
                "model": "other",
                "mode": "installed",
                "config_path": str(base / "cfg.json"),
                "ephemeral_config_path": None,
                "log_path": str(daemon_mod.daemon_log_path(8097, env=env)),
                "api_key_configured": False,
                "started_at": time.time(),
            }
            rec_path.write_text(json.dumps(other_rec), encoding="utf-8")
            daemon_mod._remove_record_files(8097, other_rec, env, expected_pid=11111, expected_token="tok:11111")
            self.assertTrue(rec_path.is_file())
            daemon_mod._remove_record_files(8097, other_rec, env, expected_pid=22222, expected_token="tok:22222")
            self.assertFalse(rec_path.exists())

    def test_lazy_load_daemon_readiness_and_status_display(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-d-lazy-") as td:
            base = Path(td)
            env = _isolated_env(base)
            polls = {"n": 0}

            def lazy_health(host, port, *, timeout=2.0):
                polls["n"] += 1
                if polls["n"] == 1:
                    return 0, {}
                return 200, {"service": "strata", "status": "ok", "loaded": False, "model": "lazy-qwen4"}

            rec = daemon_mod.start_daemon(
                ["python3", "server.py"],
                {},
                base,
                host="127.0.0.1",
                port=8096,
                model="lazy-qwen4",
                mode="installed",
                config_path=base / "strata-lazy.json",
                env=env,
                accept_lazy=True,
                popen_fn=lambda cmd, **kw: _FakeProc(pid=61616),
                health_fn=lazy_health,
                start_token_fn=lambda pid: f"tok:{pid}",
                command_line_fn=lambda pid: ["python3", "server.py"],
            )
            self.assertTrue(rec["lazy_load"])

            out_json = io.StringIO()
            rc_j = daemon_mod.run_status_cli(
                ["--port", "8096", "--json"],
                env=env,
                stdout=out_json,
                is_same_fn=lambda pid, tok, cmd: pid == 61616,
                health_fn=lambda host, port, **kw: (200, {"service": "strata", "status": "ok", "loaded": False, "model": "lazy-qwen4"}),
            )
            self.assertEqual(rc_j, 0)
            srv = json.loads(out_json.getvalue())["servers"][0]
            self.assertTrue(srv["lazy_load"])
            self.assertFalse(srv["loaded"])
            self.assertTrue(srv["ready"])

            out_txt = io.StringIO()
            rc_t = daemon_mod.run_status_cli(
                ["--port", "8096"],
                env=env,
                stdout=out_txt,
                is_same_fn=lambda pid, tok, cmd: pid == 61616,
                health_fn=lambda host, port, **kw: (200, {"service": "strata", "status": "ok", "loaded": False, "model": "lazy-qwen4"}),
            )
            self.assertEqual(rc_t, 0)
            self.assertIn("ready (lazy)", out_txt.getvalue())

    def test_stuck_timeout_preserves_record_tail_bounded_and_oserror_wrapped(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-d-nb-") as td:
            base = Path(td)
            env = _isolated_env(base)
            # 1. Timeout where stop_daemon_record returns "stuck" keeps port-N.json for retry.
            clock = {"t": 0.0}
            with self.assertRaises(daemon_mod.DaemonError) as ctx:
                daemon_mod.start_daemon(
                    ["python3", "server.py"],
                    {},
                    base,
                    host="127.0.0.1",
                    port=8094,
                    model="stuck-m",
                    mode="installed",
                    config_path=base / "cfg.json",
                    timeout=3.0,
                    env=env,
                    stderr=io.StringIO(),
                    popen_fn=lambda cmd, **kw: _FakeProc(pid=71717),
                    health_fn=lambda *a, **kw: (0, {}),
                    start_token_fn=lambda pid: f"tok:{pid}",
                    command_line_fn=lambda pid: ["python3", "server.py"],
                    is_same_fn=lambda pid, tok, cmd: pid == 71717,
                    end_one_fn=lambda r, **kw: "stuck",
                    sleep_fn=lambda dt: clock.__setitem__("t", clock["t"] + 4.0),
                    monotonic_fn=lambda: clock["t"],
                )
            self.assertEqual(ctx.exception.exit_code, 5)
            self.assertTrue(daemon_mod.daemon_record_path(8094, env=env).is_file())

            # 2. _tail_log uses bounded seek on >600 KiB logs and returns last lines cleanly.
            big_log = base / "big.log"
            big_log.write_bytes(b"HEAD-MARKER\n" + (b"x" * (600 * 1024)) + b"\nTAIL-LINE-1\nTAIL-LINE-2\n")
            tail = daemon_mod._tail_log(big_log, lines=2)
            self.assertEqual(tail, "TAIL-LINE-1\nTAIL-LINE-2")
            self.assertNotIn("HEAD-MARKER", tail)

            # 3. OSError during daemon_dir creation or atomic write wraps cleanly into DaemonError(exit_code=5).
            with mock.patch.object(daemon_mod.private_files, "private_mkdir", side_effect=PermissionError("ro fs")):
                with self.assertRaises(daemon_mod.DaemonError) as ctx_oe:
                    daemon_mod.daemon_dir(env, create=True)
            self.assertEqual(ctx_oe.exception.exit_code, 5)

    def test_start_daemon_conflict_stale_prune_and_occupied_port(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-d-conf-") as td:
            base = Path(td)
            env = _isolated_env(base)
            d_dir = daemon_mod.daemon_dir(env, create=True)
            stale_eph = daemon_mod.ephemeral_config_path(8088, env=env)
            stale_eph.write_text('{"exe": "x"}', encoding="utf-8")
            outside_file = base / "keep-outside.json"
            outside_file.write_text('{"keep": true}', encoding="utf-8")

            rec_path = daemon_mod.daemon_record_path(8088, env=env)
            rec_data = {
                "schema": 1,
                "pid": 11111,
                "token": "tok:11111",
                "cmd": ["python3", "server.py"],
                "host": "127.0.0.1",
                "port": 8088,
                "model": "old-model",
                "mode": "direct-gguf",
                "config_path": str(stale_eph),
                "ephemeral_config_path": str(stale_eph),
                "log_path": str(d_dir / "port-8088.log"),
                "api_key_configured": False,
                "started_at": time.time(),
            }
            rec_path.write_text(json.dumps(rec_data), encoding="utf-8")

            # Live record blocks start with exit 2.
            with self.assertRaises(daemon_mod.DaemonError) as ctx_live:
                daemon_mod.start_daemon(
                    ["python3", "server.py"],
                    {},
                    base,
                    host="127.0.0.1",
                    port=8088,
                    model="new-model",
                    mode="installed",
                    config_path=base / "cfg.json",
                    env=env,
                    is_same_fn=lambda pid, tok, cmd: pid == 11111 and tok == "tok:11111",
                    health_fn=lambda *a, **kw: (0, {}),
                )
            self.assertEqual(ctx_live.exception.exit_code, 2)
            self.assertIn("polystrata stop --port 8088", ctx_live.exception.message)
            self.assertTrue(stale_eph.is_file())

            # Stale record is pruned (including its internal ephemeral config), then occupied port fails with exit 2.
            with self.assertRaises(daemon_mod.DaemonError) as ctx_occ:
                daemon_mod.start_daemon(
                    ["python3", "server.py"],
                    {},
                    base,
                    host="127.0.0.1",
                    port=8088,
                    model="new-model",
                    mode="installed",
                    config_path=base / "cfg.json",
                    env=env,
                    is_same_fn=lambda *a: False,
                    health_fn=lambda *a, **kw: (200, {"service": "other"}),
                )
            self.assertEqual(ctx_occ.exception.exit_code, 2)
            self.assertIn("already in use", ctx_occ.exception.message)
            self.assertFalse(rec_path.exists())
            self.assertFalse(stale_eph.exists())

            # Stale record pointing outside daemon_dir MUST NOT delete outside file.
            rec_data["ephemeral_config_path"] = str(outside_file)
            rec_path.write_text(json.dumps(rec_data), encoding="utf-8")
            with self.assertRaises(daemon_mod.DaemonError):
                daemon_mod.check_port_available(
                    8088,
                    "127.0.0.1",
                    env=env,
                    is_same_fn=lambda *a: False,
                    health_fn=lambda *a, **kw: (200, {}),
                )
            self.assertTrue(outside_file.is_file())

    def test_start_daemon_early_exit_timeout_and_keyboard_interrupt(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-d-err-") as td:
            base = Path(td)
            env = _isolated_env(base)

            # 1. Early exit prunes record + ephemeral config and includes log tail.
            eph1 = daemon_mod.write_ephemeral_config(8091, {"exe": "x"}, env=env)

            def popen_crash(cmd, **kw):
                kw["stdout"].write(b"line1\nfatal: cuda missing\n")
                kw["stdout"].flush()
                return _FakeProc(pid=20001, exit_after=1, returncode=7)

            with self.assertRaises(daemon_mod.DaemonError) as ctx_crash:
                daemon_mod.start_daemon(
                    ["python3", "server.py"],
                    {},
                    base,
                    host="127.0.0.1",
                    port=8091,
                    model="m1",
                    mode="direct-gguf",
                    config_path=eph1,
                    ephemeral_config_path=eph1,
                    timeout=10.0,
                    env=env,
                    stderr=io.StringIO(),
                    popen_fn=popen_crash,
                    health_fn=lambda *a, **kw: (0, {}),
                    start_token_fn=lambda pid: f"tok:{pid}",
                )
            self.assertEqual(ctx_crash.exception.exit_code, 5)
            self.assertIn("exit code 7", ctx_crash.exception.message)
            self.assertIn("fatal: cuda missing", ctx_crash.exception.message)
            self.assertFalse(daemon_mod.daemon_record_path(8091, env=env).exists())
            self.assertFalse(eph1.exists())

            # 2. Timeout terminates child, prunes record + ephemeral config, includes log tail.
            eph2 = daemon_mod.write_ephemeral_config(8092, {"exe": "x"}, env=env)
            stuck_proc = _FakeProc(pid=20002)
            clock = {"t": 0.0}

            def popen_hang(cmd, **kw):
                kw["stdout"].write(b"loading tensor shards...\n")
                kw["stdout"].flush()
                return stuck_proc

            with self.assertRaises(daemon_mod.DaemonError) as ctx_to:
                daemon_mod.start_daemon(
                    ["python3", "server.py"],
                    {},
                    base,
                    host="127.0.0.1",
                    port=8092,
                    model="m2",
                    mode="direct-gguf",
                    config_path=eph2,
                    ephemeral_config_path=eph2,
                    timeout=5.0,
                    env=env,
                    stderr=io.StringIO(),
                    popen_fn=popen_hang,
                    health_fn=lambda *a, **kw: (0, {}),
                    start_token_fn=lambda pid: f"tok:{pid}",
                    sleep_fn=lambda dt: clock.__setitem__("t", clock["t"] + 3.0),
                    monotonic_fn=lambda: clock["t"],
                )
            self.assertEqual(ctx_to.exception.exit_code, 5)
            self.assertIn("timed out", ctx_to.exception.message)
            self.assertIn("loading tensor shards", ctx_to.exception.message)
            self.assertTrue(stuck_proc.terminated)
            self.assertFalse(daemon_mod.daemon_record_path(8092, env=env).exists())
            self.assertFalse(eph2.exists())

            # 3. KeyboardInterrupt stops half-started child, prunes files, and re-raises.
            eph3 = daemon_mod.write_ephemeral_config(8093, {"exe": "x"}, env=env)
            kb_proc = _FakeProc(pid=20003)
            with self.assertRaises(KeyboardInterrupt):
                daemon_mod.start_daemon(
                    ["python3", "server.py"],
                    {},
                    base,
                    host="127.0.0.1",
                    port=8093,
                    model="m3",
                    mode="direct-gguf",
                    config_path=eph3,
                    ephemeral_config_path=eph3,
                    timeout=30.0,
                    env=env,
                    stderr=io.StringIO(),
                    popen_fn=lambda cmd, **kw: kb_proc,
                    health_fn=lambda *a, **kw: (0, {}),
                    start_token_fn=lambda pid: f"tok:{pid}",
                    sleep_fn=lambda dt: (_ for _ in ()).throw(KeyboardInterrupt()),
                )
            self.assertTrue(kb_proc.terminated)
            self.assertFalse(daemon_mod.daemon_record_path(8093, env=env).exists())
            self.assertFalse(eph3.exists())

    def test_probe_health_never_sends_auth_ipv6_mapping_non_http_and_proxy_bypass(self) -> None:
        # 1. IPv4 vs IPv6 wildcard mapping.
        self.assertEqual(daemon_mod._probe_host_for(""), "127.0.0.1")
        self.assertEqual(daemon_mod._probe_host_for("0.0.0.0"), "127.0.0.1")
        self.assertEqual(daemon_mod._probe_host_for("::"), "::1")
        self.assertEqual(daemon_mod._probe_host_for("[::]"), "::1")
        self.assertEqual(daemon_mod._format_url_host(daemon_mod._probe_host_for("::")), "[::1]")

        # 2. Never sends Authorization header and bypasses HTTP_PROXY/HTTPS_PROXY.
        with _HealthHttpServer({"service": "strata", "loaded": True, "model": "qwen4"}) as srv:
            with mock.patch.dict(
                os.environ,
                {"HTTP_PROXY": "http://127.0.0.1:1", "HTTPS_PROXY": "http://127.0.0.1:1"},
            ):
                for bind_host in ("0.0.0.0", "", "127.0.0.1"):
                    code, body = daemon_mod.probe_health(bind_host, srv.port, timeout=2.0)
                    self.assertEqual(code, 200, bind_host)
                    self.assertTrue(body.get("loaded"))
                self.assertTrue(all(auth == "" for auth in srv.seen_auth), srv.seen_auth)

        # 3. Connection refused -> (0, {}).
        dead = _unused_port()
        self.assertEqual(daemon_mod.probe_health("127.0.0.1", dead, timeout=1.0), (0, {}))

        # 4. Non-HTTP TCP listener -> (-1, {}) and check_port_available raises DaemonError(exit_code=2).
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(1)
        non_http_port = srv_sock.getsockname()[1]

        def _serve_garbage() -> None:
            try:
                conn, _ = srv_sock.accept()
                with conn:
                    conn.recv(1024)
                    conn.sendall(b"NOT-HTTP-BANNER-GARBAGE\r\n")
            except OSError:
                pass
            finally:
                srv_sock.close()

        t = threading.Thread(target=_serve_garbage, daemon=True)
        t.start()
        try:
            self.assertEqual(daemon_mod.probe_health("127.0.0.1", non_http_port, timeout=2.0), (-1, {}))
        finally:
            t.join(timeout=2)

        with tempfile.TemporaryDirectory(prefix="ps-nonhttp-") as td:
            env = _isolated_env(Path(td))
            with self.assertRaises(daemon_mod.DaemonError) as ctx_nh:
                daemon_mod.check_port_available(
                    non_http_port,
                    "127.0.0.1",
                    env=env,
                    health_fn=lambda *a, **kw: (-1, {}),
                )
            self.assertEqual(ctx_nh.exception.exit_code, 2)
            self.assertIn("non-HTTP listener", ctx_nh.exception.message)

    def test_stop_daemon_record_pid_reuse_posix_and_windows_tree_kill(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-d-stop-") as td:
            base = Path(td)
            env = _isolated_env(base)
            eph = daemon_mod.write_ephemeral_config(8095, {"exe": "x"}, env=env)
            rec_path = daemon_mod.daemon_record_path(8095, env=env)
            rec = {
                "schema": 1,
                "pid": 33333,
                "token": "tok:33333",
                "cmd": ["python3", "server.py"],
                "host": "127.0.0.1",
                "port": 8095,
                "model": "qwen4",
                "mode": "direct-gguf",
                "config_path": str(eph),
                "ephemeral_config_path": str(eph),
                "log_path": str(daemon_mod.daemon_log_path(8095, env=env)),
                "api_key_configured": False,
                "started_at": time.time(),
            }
            rec_path.write_text(json.dumps(rec), encoding="utf-8")

            # 1. PID reused (is_same False) -> NEVER signals, cleans stale files, returns "gone".
            end_calls: list[dict] = []
            outcome_gone = daemon_mod.stop_daemon_record(
                rec,
                env=env,
                is_same_fn=lambda *a: False,
                end_one_fn=lambda r, **kw: (end_calls.append(r), "ended")[1],
            )
            self.assertEqual(outcome_gone, "gone")
            self.assertEqual(end_calls, [])
            self.assertFalse(rec_path.exists())
            self.assertFalse(eph.exists())

            # 2. POSIX verified stop calls end_one_fn with grace=15.0, settle=10.0 and removes files.
            eph = daemon_mod.write_ephemeral_config(8095, {"exe": "x"}, env=env)
            rec_path.write_text(json.dumps(rec), encoding="utf-8")
            seen_kw: dict[str, object] = {}

            def fake_end(r, **kw):
                seen_kw.update(kw)
                return "ended"

            outcome_posix = daemon_mod.stop_daemon_record(
                rec,
                env=env,
                is_same_fn=lambda pid, tok, cmd: pid == 33333 and tok == "tok:33333",
                end_one_fn=fake_end,
                windows=False,
            )
            self.assertEqual(outcome_posix, "ended")
            self.assertEqual(seen_kw, {"grace": 15.0, "settle": 10.0})
            self.assertFalse(rec_path.exists())
            self.assertFalse(eph.exists())

            # 3. Windows tree kill invokes taskkill /F /T /PID and polls start_token_fn.
            eph = daemon_mod.write_ephemeral_config(8095, {"exe": "x"}, env=env)
            rec_path.write_text(json.dumps(rec), encoding="utf-8")
            win_cmds: list[list[str]] = []
            token_checks = {"n": 0}

            def fake_tok(pid: int) -> str | None:
                token_checks["n"] += 1
                return "tok:33333" if token_checks["n"] == 1 else None

            outcome_win = daemon_mod.stop_daemon_record(
                rec,
                env=env,
                is_same_fn=lambda pid, tok, cmd: pid == 33333 and tok == "tok:33333",
                start_token_fn=fake_tok,
                run_cmd_fn=lambda cmd, **kw: win_cmds.append(list(cmd)),
                sleep_fn=lambda dt: None,
                windows=True,
            )
            self.assertEqual(outcome_win, "ended")
            self.assertEqual(win_cmds, [["taskkill", "/F", "/T", "/PID", "33333"]])
            self.assertFalse(rec_path.exists())
            self.assertFalse(eph.exists())


class TestStopAndStatusCli(unittest.TestCase):
    def _write_rec(self, env: dict[str, str], port: int, pid: int, model: str) -> Path:
        daemon_mod.daemon_dir(env, create=True)
        p = daemon_mod.daemon_record_path(port, env=env)
        rec = {
            "schema": 1,
            "pid": pid,
            "token": f"tok:{pid}",
            "cmd": ["python3", "server.py", "--port", str(port)],
            "host": "127.0.0.1",
            "port": port,
            "model": model,
            "mode": "installed",
            "config_path": f"/tmp/strata-{model}.json",
            "ephemeral_config_path": None,
            "log_path": str(daemon_mod.daemon_log_path(port, env=env)),
            "api_key_configured": False,
            "started_at": time.time(),
        }
        p.write_text(json.dumps(rec), encoding="utf-8")
        return p

    def test_stop_cli_validation_idempotency_multi_and_stuck(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-stop-cli-") as td:
            env = _isolated_env(Path(td))

            # Help + flag conflicts + invalid port.
            out_h = io.StringIO()
            self.assertEqual(daemon_mod.run_stop_cli(["--help"], env=env, stdout=out_h), 0)
            self.assertIn("polystrata stop", out_h.getvalue())

            self.assertEqual(daemon_mod.run_stop_cli(["--port", "8080", "--all"], env=env, stderr=io.StringIO()), 2)
            self.assertEqual(daemon_mod.run_stop_cli(["--port", "0"], env=env, stderr=io.StringIO()), 2)
            self.assertEqual(daemon_mod.run_stop_cli(["--port", "70000"], env=env, stderr=io.StringIO()), 2)

            # 0 live (1 stale gets pruned quietly) -> idempotent exit 0.
            stale = self._write_rec(env, 8080, 1001, "stale-m")
            out0 = io.StringIO()
            self.assertEqual(daemon_mod.run_stop_cli([], env=env, stdout=out0, is_same_fn=lambda *a: False), 0)
            self.assertIn("No running PolyStrata background server found", out0.getvalue())
            self.assertFalse(stale.exists())

            # 2 live daemons: no flags -> exit 2 asking for --port or --all.
            self._write_rec(env, 8081, 2001, "m1")
            self._write_rec(env, 8082, 2002, "m2")
            err_multi = io.StringIO()
            rc_multi = daemon_mod.run_stop_cli(
                [],
                env=env,
                stdout=io.StringIO(),
                stderr=err_multi,
                is_same_fn=lambda pid, tok, cmd: pid in (2001, 2002),
            )
            self.assertEqual(rc_multi, 2)
            self.assertIn("8081", err_multi.getvalue())
            self.assertIn("8082", err_multi.getvalue())
            self.assertIn("--all", err_multi.getvalue())

            # --port 8081 stops only 8081; --port 9999 is idempotent 0.
            stopped_pids: list[int] = []
            out_p1 = io.StringIO()
            rc_p1 = daemon_mod.run_stop_cli(
                ["--port", "8081"],
                env=env,
                stdout=out_p1,
                is_same_fn=lambda pid, tok, cmd: pid in (2001, 2002),
                end_one_fn=lambda r, **kw: (stopped_pids.append(r["pid"]), "ended")[1],
            )
            self.assertEqual(rc_p1, 0)
            self.assertEqual(stopped_pids, [2001])
            self.assertFalse(daemon_mod.daemon_record_path(8081, env=env).exists())
            self.assertTrue(daemon_mod.daemon_record_path(8082, env=env).exists())
            self.assertEqual(
                daemon_mod.run_stop_cli(
                    ["--port", "9999"],
                    env=env,
                    stdout=io.StringIO(),
                    is_same_fn=lambda pid, tok, cmd: pid == 2002,
                ),
                0,
            )

            # Now 1 live daemon (8082) -> bare `stop` stops it.
            out_single = io.StringIO()
            rc_single = daemon_mod.run_stop_cli(
                [],
                env=env,
                stdout=out_single,
                is_same_fn=lambda pid, tok, cmd: pid == 2002,
                end_one_fn=lambda r, **kw: (stopped_pids.append(r["pid"]), "ended")[1],
            )
            self.assertEqual(rc_single, 0)
            self.assertEqual(stopped_pids, [2001, 2002])

            # --all stops all live daemons; stuck daemon returns exit 1.
            self._write_rec(env, 8083, 3001, "m3")
            self._write_rec(env, 8084, 3002, "m4")
            out_all = io.StringIO()
            rc_all = daemon_mod.run_stop_cli(
                ["--all", "--json"],
                env=env,
                stdout=out_all,
                is_same_fn=lambda pid, tok, cmd: pid in (3001, 3002),
                end_one_fn=lambda r, **kw: "stuck" if r["pid"] == 3002 else "ended",
            )
            self.assertEqual(rc_all, 1)
            payload = json.loads(out_all.getvalue())
            self.assertEqual([x["pid"] for x in payload["stopped"]], [3001])
            self.assertEqual([x["pid"] for x in payload["stuck"]], [3002])
            self.assertFalse(daemon_mod.daemon_record_path(8083, env=env).exists())
            self.assertTrue(daemon_mod.daemon_record_path(8084, env=env).exists())

    def test_status_cli_readonly_foreground_and_no_secret_leak(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-status-cli-") as td:
            env = _isolated_env(Path(td), {"POLYSTRATA_API_KEY": "secret-status-key"})
            stale = self._write_rec(env, 8085, 4001, "dead-m")

            # Stale record + nothing running -> exit 1 AND stale record MUST remain untouched (read-only).
            out_none = io.StringIO()
            rc_none = daemon_mod.run_status_cli(
                ["--json"],
                env=env,
                stdout=out_none,
                is_same_fn=lambda *a: False,
                health_fn=lambda *a, **kw: (0, {}),
            )
            self.assertEqual(rc_none, 1)
            self.assertTrue(stale.is_file(), "status must be strictly read-only and never delete stale records")
            self.assertNotIn("secret-status-key", out_none.getvalue())

            # Foreground server on 8080 when no daemon record exists for 8080 -> mode="foreground", exit 0, api_key_configured reflected.
            out_fg = io.StringIO()
            rc_fg = daemon_mod.run_status_cli(
                ["--json"],
                env=env,
                stdout=out_fg,
                is_same_fn=lambda *a: False,
                health_fn=lambda host, port, **kw: (
                    (200, {"service": "strata", "loaded": True, "model": "fg-qwen4", "api_key": True})
                    if port == 8080
                    else (0, {})
                ),
            )
            self.assertEqual(rc_fg, 0)
            fg_data = json.loads(out_fg.getvalue())
            self.assertTrue(fg_data["running"])
            self.assertEqual(fg_data["servers"][0]["mode"], "foreground")
            self.assertEqual(fg_data["servers"][0]["model"], "fg-qwen4")
            self.assertTrue(fg_data["servers"][0]["api_key_configured"])
            self.assertNotIn("secret-status-key", out_fg.getvalue())

            # Mismatched port record (`port-8086.json` containing `"port": 8085`) is ignored by list_records
            # and pruned safely by run_stop_cli without deleting `port-8085.json`.
            bad_rec_path = daemon_mod.daemon_record_path(8086, env=env)
            bad_rec = json.loads(stale.read_text(encoding="utf-8"))
            bad_rec["port"] = 8085
            bad_rec_path.write_text(json.dumps(bad_rec), encoding="utf-8")
            self.assertEqual([r["port"] for _, r in daemon_mod.list_records(env=env)], [8085])
            daemon_mod.run_stop_cli(
                ["--port", "9999"],
                env=env,
                stdout=io.StringIO(),
                is_same_fn=lambda pid, tok, cmd: pid == 4001,
            )
            self.assertFalse(bad_rec_path.exists())
            self.assertTrue(stale.is_file())

            # Live daemon record on 8085 -> reported with loaded=True, exit 0.
            out_live = io.StringIO()
            rc_live = daemon_mod.run_status_cli(
                ["--port", "8085", "--api-key", "cli-secret-777", "--json"],
                env=env,
                stdout=out_live,
                is_same_fn=lambda pid, tok, cmd: pid == 4001,
                health_fn=lambda host, port, **kw: (200, {"service": "strata", "loaded": True, "model": "live-m"}),
            )
            self.assertEqual(rc_live, 0)
            self.assertNotIn("cli-secret-777", out_live.getvalue())
            self.assertNotIn("secret-status-key", out_live.getvalue())
            live_data = json.loads(out_live.getvalue())
            self.assertEqual(live_data["servers"][0]["pid"], 4001)
            self.assertTrue(live_data["servers"][0]["loaded"])


class TestServeAndSetupDaemon(unittest.TestCase):
    def test_serve_daemon_dry_run_direct_gguf_and_installed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-d-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base / "bundle")
            cfg_dir = base / "cfg"
            tok = _make_fake_tokenizer(base / "tok")
            exe = eng / ("strata-poly.exe" if os.name == "nt" else "strata-poly")
            gguf = _write_synthetic_gguf(base / "models" / "demo.gguf")
            _write_model_config(cfg_dir, "strata-demo.json", model_id="demo-inst", exe=exe, tok_dir=tok, port=8088)
            env = _isolated_env(
                base,
                {"POLYSTRATA_ENGINE_DIR": str(eng), "POLYSTRATA_CONFIG_DIR": str(cfg_dir)},
            )
            hw = {"backend": "metal", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 32.0}

            # 1. Direct GGUF --daemon --dry-run --json creates NO files and includes daemon fields.
            out_dry = io.StringIO()
            rc_dry = serve_cmd.run_serve_cli(
                [str(gguf), "-d", "--port", "8090", "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_dry,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_dry, 0)
            plan = json.loads(out_dry.getvalue())
            self.assertTrue(plan["daemon"])
            self.assertEqual(plan["log_path"], str(daemon_mod.daemon_log_path(8090, env=env)))
            self.assertEqual(plan["ephemeral_config_path"], str(daemon_mod.ephemeral_config_path(8090, env=env)))
            self.assertFalse(daemon_mod.daemon_dir(env, create=False).exists())

            # 2. Direct GGUF live -d persists ephemeral config without api_key and prints ready summary.
            captured: dict[str, object] = {}

            def fake_starter(cmd, child_env, cwd, **kw):
                captured["cmd"] = list(cmd)
                captured["env"] = dict(child_env)
                captured["kw"] = dict(kw)
                if kw.get("ephemeral_config") is not None:
                    daemon_mod.write_ephemeral_config(kw["port"], kw["ephemeral_config"], env=env)
                return {
                    "schema": 1,
                    "pid": 60001,
                    "token": "tok:60001",
                    "cmd": list(cmd),
                    "host": kw["host"],
                    "port": kw["port"],
                    "model": kw["model"],
                    "mode": kw["mode"],
                    "config_path": str(kw["config_path"]),
                    "ephemeral_config_path": str(kw["ephemeral_config_path"]) if kw.get("ephemeral_config_path") else None,
                    "log_path": str(daemon_mod.daemon_log_path(kw["port"], env=env)),
                    "api_key_configured": bool(kw.get("api_key")),
                    "started_at": time.time(),
                }

            out_live = io.StringIO()
            rc_live = serve_cmd.run_serve_cli(
                [str(gguf), "-d", "--host", "0.0.0.0", "--port", "8091", "--api-key", "serve-secret", "--timeout", "45"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_live,
                stderr=io.StringIO(),
                daemon_starter=fake_starter,
            )
            self.assertEqual(rc_live, 0)
            eph_path = daemon_mod.ephemeral_config_path(8091, env=env)
            self.assertTrue(eph_path.is_file())
            self.assertIsNotNone(captured["kw"].get("ephemeral_config"))
            self.assertNotIn("serve-secret", eph_path.read_text(encoding="utf-8"))
            self.assertEqual(captured["env"]["STRATA_API_KEY"], "serve-secret")
            self.assertEqual(captured["kw"]["timeout"], 45.0)
            banner = out_live.getvalue()
            self.assertIn("http://127.0.0.1:8091/v1", banner)
            self.assertIn("60001", banner)
            self.assertIn("polystrata claude | polystrata codex | polystrata opencode | polystrata stop", banner)

            # 3. Installed model -d uses start_installed_daemon and forwards --api-key none when requested on loopback.
            _write_model_config(
                cfg_dir, "strata-keyed.json", model_id="keyed-inst", exe=exe, tok_dir=tok, port=8089, api_key="cfg-key"
            )
            out_inst = io.StringIO()
            rc_inst = serve_cmd.run_serve_cli(
                ["demo-inst", "--daemon"],
                env=env,
                terminal_root=base / "empty-term",
                stdout=out_inst,
                stderr=io.StringIO(),
                daemon_starter=fake_starter,
            )
            self.assertEqual(rc_inst, 0)
            self.assertEqual(captured["kw"]["mode"], "installed")
            self.assertEqual(captured["kw"]["port"], 8088)
            self.assertIn("demo-inst", out_inst.getvalue())

            # --api-key none overrides config api_key by appending ["--api-key", "none"] in both daemon and foreground!
            rc_nk_d = serve_cmd.run_serve_cli(
                ["keyed-inst", "--daemon", "--api-key", "none"],
                env=env,
                terminal_root=base / "empty-term",
                stdout=io.StringIO(),
                stderr=io.StringIO(),
                daemon_starter=fake_starter,
            )
            self.assertEqual(rc_nk_d, 0)
            self.assertEqual(captured["cmd"][-2:], ["--api-key", "none"])
            self.assertEqual(captured["kw"]["api_key"], "")

            fg_cmd: list[str] = []
            rc_nk_fg = serve_cmd.run_serve_cli(
                ["keyed-inst", "--api-key", "none"],
                env=env,
                terminal_root=base / "empty-term",
                runner=lambda cmd, **kw: (fg_cmd.extend(cmd), 0)[1],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_nk_fg, 0)
            self.assertEqual(fg_cmd[-2:], ["--api-key", "none"])

            # Non-loopback with --api-key none is still blocked with exit 2.
            self.assertEqual(
                serve_cmd.run_serve_cli(
                    ["keyed-inst", "--host", "0.0.0.0", "--api-key", "none"],
                    env=env,
                    terminal_root=base / "empty-term",
                    stderr=io.StringIO(),
                ),
                2,
            )

            # Invalid --timeout -> exit 2.
            self.assertEqual(
                serve_cmd.run_serve_cli(
                    ["demo-inst", "--daemon", "--timeout", "0"],
                    env=env,
                    terminal_root=base / "empty-term",
                    stderr=io.StringIO(),
                ),
                2,
            )

    def test_cuda_cublas_preflight_warning(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-cublas-warn-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base / "bundle")
            poly = eng / ("strata-poly.exe" if os.name == "nt" else "strata-poly")
            gguf = _write_synthetic_gguf(base / "m.gguf")
            env = _isolated_env(base, {"POLYSTRATA_ENGINE_DIR": str(eng)})
            hw_cuda = {"backend": "cuda", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 24.0, "gpu_count": 1}

            # Missing cuBLAS -> warns on live launch, silent on --dry-run.
            with mock.patch.object(
                doctor_mod,
                "_probe_cublas_runtime",
                return_value={"cublas_found": False, "cublas_required": None},
            ):
                err_dry = io.StringIO()
                rc_dry = serve_cmd.run_serve_cli(
                    [str(gguf), "--dry-run"],
                    env=env,
                    probe_hw=lambda: hw_cuda,
                    stdout=io.StringIO(),
                    stderr=err_dry,
                )
                self.assertEqual(rc_dry, 0)
                self.assertNotIn("cuBLAS", err_dry.getvalue())

                err_live = io.StringIO()
                rc_live = serve_cmd.run_serve_cli(
                    [str(gguf)],
                    env=env,
                    runner=lambda cmd, **kw: 0,
                    probe_hw=lambda: hw_cuda,
                    stdout=io.StringIO(),
                    stderr=err_live,
                )
                self.assertEqual(rc_live, 0)
                self.assertIn("cuBLAS", err_live.getvalue())
                self.assertIn("polystrata setup", err_live.getvalue())
                self.assertIn("CUDA 13", err_live.getvalue())

            # CUDA 13 required in BUILD.json while lib_dirs only has CUDA 12 -> MUST still warn!
            (eng / "BUILD.json").write_text(json.dumps({"backend": "cuda", "cuda": "13.0"}), encoding="utf-8")
            cublas12 = "cublas64_12.dll" if os.name == "nt" else "libcublas.so.12"
            cublas13 = "cublas64_13.dll" if os.name == "nt" else "libcublas.so.13"
            (eng / cublas12).write_bytes(b"fake-cublas12")
            err_mismatch = io.StringIO()
            with mock.patch.object(doctor_mod, "_default_run_cmd", return_value=(1, "", "")):
                warned_mismatch = serve_cmd._warn_if_missing_cuda_cublas(poly, [str(eng)], "cuda", env, err_mismatch)
            self.assertTrue(warned_mismatch)
            self.assertIn(cublas13, err_mismatch.getvalue())

            # Matching CUDA 13 library present in lib_dirs -> no warning.
            (eng / cublas13).write_bytes(b"fake-cublas13")
            err_ok = io.StringIO()
            with mock.patch.object(doctor_mod, "_default_run_cmd", return_value=(1, "", "")):
                warned = serve_cmd._warn_if_missing_cuda_cublas(poly, [str(eng)], "cuda", env, err_ok)
            self.assertFalse(warned)
            self.assertEqual(err_ok.getvalue(), "")

    def test_setup_daemon_validation_forwarding_and_picks_new_config(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-setup-d-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base / "bundle")
            exe = eng / ("strata-poly.exe" if os.name == "nt" else "strata-poly")
            tok = _make_fake_tokenizer(base / "tok")
            cfg_dir = base / "cfg"
            env = _isolated_env(
                base,
                {
                    "POLYSTRATA_BUNDLE_ROOT": str(base / "bundle"),
                    "POLYSTRATA_CONFIG_DIR": str(cfg_dir),
                    "POLYSTRATA_DATA_DIR": str(base / "data"),
                },
            )

            # Help mentions -d, --daemon.
            out_h = io.StringIO()
            self.assertEqual(setup_cmd.run_setup_cli(["--help"], env=env, stdout=out_h), 0)
            self.assertIn("-d, --daemon", out_h.getvalue())

            # Conflicts rejected with exit 2.
            for bad in (["-d", "--no-start"], ["--daemon", "--check"]):
                err = io.StringIO()
                self.assertEqual(setup_cmd.run_setup_cli(bad, env=env, stderr=err), 2)

            # Pre-existing model config before setup runs.
            old_cfg = _write_model_config(cfg_dir, "strata-old.json", model_id="old-model", exe=exe, tok_dir=tok, port=8080)
            os.utime(old_cfg, (time.time() - 120, time.time() - 120))

            setup_seen: dict[str, object] = {}
            daemon_seen: dict[str, object] = {}

            def fake_setup_runner(cmd, **kw):
                setup_seen["cmd"] = list(cmd)
                # Simulate setup.py creating a new model config.
                _write_model_config(cfg_dir, "strata-new.json", model_id="new-model", exe=exe, tok_dir=tok, port=8080)
                return mock.Mock(returncode=0)

            def fake_daemon_starter(cmd, child_env, cwd, **kw):
                daemon_seen["cmd"] = list(cmd)
                daemon_seen["env"] = dict(child_env)
                daemon_seen["kw"] = dict(kw)
                return {
                    "schema": 1,
                    "pid": 70001,
                    "token": "tok:70001",
                    "cmd": list(cmd),
                    "host": kw["host"],
                    "port": kw["port"],
                    "model": kw["model"],
                    "mode": kw["mode"],
                    "config_path": str(kw["config_path"]),
                    "ephemeral_config_path": None,
                    "log_path": str(daemon_mod.daemon_log_path(kw["port"], env=env)),
                    "api_key_configured": bool(kw.get("api_key")),
                    "started_at": time.time(),
                }

            out = io.StringIO()
            rc = setup_cmd.run_setup_cli(
                ["--family", "qwen4", "--yes", "-d", "--host", "0.0.0.0", "--port", "8099", "--api-key", "setup-secret"],
                env=env,
                runner=fake_setup_runner,
                daemon_starter=fake_daemon_starter,
                stdout=out,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc, 0)
            self.assertNotIn("-d", setup_seen["cmd"])
            self.assertNotIn("--daemon", setup_seen["cmd"])
            self.assertIn("--no-start", setup_seen["cmd"])
            self.assertEqual(daemon_seen["kw"]["model"], "new-model")
            self.assertEqual(daemon_seen["kw"]["port"], 8099)
            self.assertEqual(daemon_seen["kw"]["host"], "0.0.0.0")
            self.assertEqual(daemon_seen["env"]["STRATA_API_KEY"], "setup-secret")
            self.assertIn("new-model", out.getvalue())

            # Non-zero setup.py exit does NOT start daemon.
            daemon_called = {"n": 0}
            rc_fail = setup_cmd.run_setup_cli(
                ["--yes", "--daemon"],
                env=env,
                runner=lambda cmd, **kw: mock.Mock(returncode=3),
                daemon_starter=lambda *a, **kw: daemon_called.__setitem__("n", daemon_called["n"] + 1),
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_fail, 3)
            self.assertEqual(daemon_called["n"], 0)

    def test_serve_extra_engine_args_passthrough_and_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-extra-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base / "bundle")
            exe = eng / ("strata-poly.exe" if os.name == "nt" else "strata-poly")
            tok = _make_fake_tokenizer(base / "tok")
            cfg_dir = base / "cfg"
            gguf = _write_synthetic_gguf(base / "models" / "qwen4.gguf", arch="qwen4exp")
            _write_model_config(cfg_dir, "strata-demo.json", model_id="demo-inst", exe=exe, tok_dir=tok, port=8080)
            env = _isolated_env(
                base,
                {"POLYSTRATA_ENGINE_DIR": str(eng), "POLYSTRATA_CONFIG_DIR": str(cfg_dir)},
            )
            hw = {"backend": "metal", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 32.0}

            # 1. Direct-GGUF passthrough appends flags verbatim, omits auto --kv q8_0 when --kv is in extra args,
            #    and reports extra_engine_args in both JSON and text dry-run output.
            out_json = io.StringIO()
            rc_ok = serve_cmd.run_serve_cli(
                [
                    str(gguf),
                    "--dry-run",
                    "--json",
                    "--",
                    "--batch",
                    "4",
                    "--ram-experts-mib",
                    "8192",
                    "--kv",
                    "nvfp4",
                ],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_json,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_ok, 0)
            plan = json.loads(out_json.getvalue())
            args = plan["config"]["args"]
            self.assertEqual(
                plan["extra_engine_args"],
                ["--batch", "4", "--ram-experts-mib", "8192", "--kv", "nvfp4"],
            )
            self.assertEqual(args.count("--kv"), 1)
            self.assertNotIn("q8_0", args)
            # Default --conversation-cache-mib auto is included when not overridden via extra_engine_args.
            self.assertIn("--conversation-cache-mib", args)
            self.assertEqual(args[args.index("--conversation-cache-mib") + 1], "auto")
            self.assertEqual(args[-6:], ["--batch", "4", "--ram-experts-mib", "8192", "--kv", "nvfp4"])

            # Explicit --conversation-cache-mib in extra_engine_args omits auto default.
            for override in (["--conversation-cache-mib", "0"], ["--conversation-cache-mib=4096"]):
                out_cc = io.StringIO()
                self.assertEqual(
                    serve_cmd.run_serve_cli(
                        [str(gguf), "--dry-run", "--json", "--", *override],
                        env=env,
                        probe_hw=lambda: hw,
                        stdout=out_cc,
                        stderr=io.StringIO(),
                    ),
                    0,
                )
                cc_args = json.loads(out_cc.getvalue())["config"]["args"]
                self.assertNotIn("auto", cc_args)
                self.assertTrue(any(tok.startswith("--conversation-cache-mib") for tok in cc_args))

            out_txt = io.StringIO()
            rc_txt = serve_cmd.run_serve_cli(
                [str(gguf), "--dry-run", "--", "--max-context", "16384", "--batch", "2"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_txt,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_txt, 0)
            self.assertIn("extra:   --max-context 16384 --batch 2", out_txt.getvalue())
            self.assertEqual(out_txt.getvalue().count("--max-context"), 2)  # once in args:, once in extra:

            # 2. --model / --model=... / --serve after `--` rejected with exit 2.
            for bad_extra in (
                ["--model", "other.gguf"],
                ["--model=other.gguf"],
                ["--serve"],
            ):
                err = io.StringIO()
                rc_bad = serve_cmd.run_serve_cli(
                    [str(gguf), "--dry-run", "--", *bad_extra],
                    env=env,
                    probe_hw=lambda: hw,
                    stdout=io.StringIO(),
                    stderr=err,
                )
                self.assertEqual(rc_bad, 2, f"{bad_extra}: {err.getvalue()}")
                self.assertIn("--model", err.getvalue())

            # 3. Installed-model mode with extra engine flags fails fast with exit 2.
            err_inst = io.StringIO()
            rc_inst = serve_cmd.run_serve_cli(
                ["demo-inst", "--", "--batch", "2"],
                env=env,
                terminal_root=base / "empty-term",
                stdout=io.StringIO(),
                stderr=err_inst,
            )
            self.assertEqual(rc_inst, 2)
            self.assertIn("user_args", err_inst.getvalue())

    def test_unsupported_gguf_arch_lists_supported_families_and_docs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-arch-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base / "bundle")
            llama_gguf = _write_synthetic_gguf(base / "llama3.gguf", arch="llama", name="Llama 3")
            env = _isolated_env(base, {"POLYSTRATA_ENGINE_DIR": str(eng)})
            err = io.StringIO()
            rc = serve_cmd.run_serve_cli(
                [str(llama_gguf), "--dry-run"],
                env=env,
                stdout=io.StringIO(),
                stderr=err,
            )
            self.assertEqual(rc, 2)
            msg = err.getvalue()
            self.assertIn("unsupported", msg.lower())
            self.assertIn("llama", msg)
            self.assertIn("Qwen4", msg)
            self.assertIn("docs/BACKENDS.md", msg)
            self.assertIn("docs/MODELS.md", msg)

    def test_amd_hip_hardware_cuda_binary_mismatch_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-hip-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base / "bundle")
            poly = eng / ("strata-poly.exe" if os.name == "nt" else "strata-poly")
            gguf = _write_synthetic_gguf(base / "qwen4.gguf", arch="qwen4exp")
            env = _isolated_env(base, {"POLYSTRATA_ENGINE_DIR": str(eng)})
            hw_hip = {"backend": "hip", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 16.0, "gpu_count": 1}

            # 1. Missing BUILD.json -> unknown backend (None) -> proceeds normally without false positive.
            self.assertIsNone(serve_cmd._detect_engine_binary_backend(poly))
            out_unk = io.StringIO()
            rc_unk = serve_cmd.run_serve_cli(
                [str(gguf), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw_hip,
                stdout=out_unk,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_unk, 0)
            self.assertEqual(json.loads(out_unk.getvalue())["warnings"], [])
            rc_unk_live = serve_cmd.run_serve_cli(
                [str(gguf)],
                env=env,
                runner=lambda cmd, **kw: 0,
                probe_hw=lambda: hw_hip,
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_unk_live, 0)

            # 2. CUDA BUILD.json on HIP hardware -> dry-run warning (exit 0) and live launch exit 5 + docs/AMD_HIP.md.
            (eng / "BUILD.json").write_text(json.dumps({"backend": "cuda", "cuda_major": 13}), encoding="utf-8")
            self.assertEqual(serve_cmd._detect_engine_binary_backend(poly), "cuda")

            out_warn = io.StringIO()
            rc_warn = serve_cmd.run_serve_cli(
                [str(gguf), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw_hip,
                stdout=out_warn,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_warn, 0)
            warns = json.loads(out_warn.getvalue())["warnings"]
            self.assertTrue(any("docs/AMD_HIP.md" in w and "CUDA" in w for w in warns), warns)

            err_live = io.StringIO()
            rc_fail = serve_cmd.run_serve_cli(
                [str(gguf)],
                env=env,
                runner=lambda cmd, **kw: (_ for _ in ()).throw(AssertionError("must not launch mismatched binary")),
                probe_hw=lambda: hw_hip,
                stdout=io.StringIO(),
                stderr=err_live,
            )
            self.assertEqual(rc_fail, 5)
            self.assertIn("docs/AMD_HIP.md", err_live.getvalue())
            self.assertIn("polystrata setup", err_live.getvalue())

            # 3. HIP BUILD.json on HIP hardware -> proceeds normally without warning or error.
            (eng / "BUILD.json").write_text(json.dumps({"backend": "hip", "rocm": "7.2"}), encoding="utf-8")
            self.assertEqual(serve_cmd._detect_engine_binary_backend(poly), "hip")
            out_hip = io.StringIO()
            rc_hip = serve_cmd.run_serve_cli(
                [str(gguf), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw_hip,
                stdout=out_hip,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_hip, 0)
            self.assertEqual(json.loads(out_hip.getvalue())["warnings"], [])
            rc_hip_live = serve_cmd.run_serve_cli(
                [str(gguf)],
                env=env,
                runner=lambda cmd, **kw: 0,
                probe_hw=lambda: hw_hip,
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_hip_live, 0)

            # 4. Sibling directory fallbacks when BUILD.json is absent.
            (eng / "BUILD.json").unlink()
            (eng / "rocm").mkdir()
            self.assertEqual(serve_cmd._detect_engine_binary_backend(poly), "hip")
            (eng / "rocm").rmdir()
            (eng / "metal").mkdir()
            self.assertEqual(serve_cmd._detect_engine_binary_backend(poly), "metal")


class TestAgentAutoStartDoctorAndPolish(unittest.TestCase):
    def _caps(self, port: int = 8080, model: str = "qwen4-local") -> probe_mod.ServerCapabilities:
        return probe_mod.ServerCapabilities(
            root_url=f"http://127.0.0.1:{port}",
            v1_url=f"http://127.0.0.1:{port}/v1",
            api_key="",
            model_id=model,
            max_context=32768,
            context_reported=True,
            vision=False,
            reasoning=True,
            reasoning_efforts=["low", "medium", "high"],
        )

    def test_agent_auto_start_happy_path_custom_port_and_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-agent-as-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base / "bundle")
            exe = eng / ("strata-poly.exe" if os.name == "nt" else "strata-poly")
            tok = _make_fake_tokenizer(base / "tok")
            cfg_dir = base / "cfg"
            _write_model_config(cfg_dir, "strata-qwen4.json", model_id="qwen4-local", exe=exe, tok_dir=tok, port=8080)
            env = _isolated_env(base, {"POLYSTRATA_CONFIG_DIR": str(cfg_dir)})

            # 1. Missing CLI returns 127 BEFORE probing or auto-starting.
            auto_calls: list[dict] = []
            rc_127 = agents_mod.run_agent_cli(
                "claude",
                [],
                env=env,
                which=lambda _: None,
                probe_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not probe when CLI missing")),
                auto_start_fn=lambda *a, **kw: auto_calls.append(kw),
                terminal_root=base / "empty-term",
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_127, 127)
            self.assertEqual(auto_calls, [])

            # 2. Unreachable -> auto-starts installed model, writes banner ONLY to stderr, re-probes with model_override=None when caller omitted --model, runs agent.
            probe_calls: list[tuple[str, str | None]] = []
            started = {"flag": False}

            def fake_probe(root_url, *, api_key="", model_override=None, timeout=5.0):
                probe_calls.append((root_url, model_override))
                if not started["flag"]:
                    raise probe_mod.ProbeError("unreachable", "cannot connect", exit_code=3)
                return self._caps(8080, "qwen4-local")

            def fake_auto_start(entry, *, port, api_key, env, stdout, stderr):
                started["flag"] = True
                stdout.write("PolyStrata background server ready\n")
                auto_calls.append({"id": entry["id"], "port": port, "api_key": api_key})

            agent_ran: list[list[str]] = []
            out_agent = io.StringIO()
            err_agent = io.StringIO()
            rc_ok = agents_mod.run_agent_cli(
                "claude",
                ["-p", "hello"],
                env=env,
                which=lambda name: f"/fake/bin/{name}",
                probe_fn=fake_probe,
                auto_start_fn=fake_auto_start,
                runner=lambda argv, **kw: (agent_ran.append(list(argv)), mock.Mock(returncode=0))[1],
                terminal_root=base / "empty-term",
                stdout=out_agent,
                stderr=err_agent,
            )
            self.assertEqual(rc_ok, 0)
            self.assertEqual(len(auto_calls), 1)
            self.assertEqual(auto_calls[0]["id"], "qwen4-local")
            self.assertEqual(
                probe_calls,
                [("http://127.0.0.1:8080", None), ("http://127.0.0.1:8080", None)],
            )
            self.assertEqual(agent_ran, [["/fake/bin/claude", "-p", "hello"]])
            self.assertEqual(out_agent.getvalue(), "", "daemon banner must go to stderr, keeping stdout clean")
            self.assertIn("starting 'qwen4-local' in background", err_agent.getvalue())
            self.assertIn("PolyStrata background server ready", err_agent.getvalue())

            # 3. --no-auto-start prevents auto-start and is stripped before child; after `--` it passes verbatim.
            auto_calls.clear()
            rc_noas = agents_mod.run_agent_cli(
                "claude",
                ["--no-auto-start"],
                env=env,
                which=lambda name: f"/fake/bin/{name}",
                probe_fn=lambda *a, **kw: (_ for _ in ()).throw(probe_mod.ProbeError("unreachable", "offline", exit_code=3)),
                auto_start_fn=lambda *a, **kw: auto_calls.append(kw),
                terminal_root=base / "empty-term",
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_noas, 3)
            self.assertEqual(auto_calls, [])

            parsed_strip = agents_mod._parse_agent_args(["--no-auto-start", "-p", "hi", "--", "--no-auto-start"])
            self.assertTrue(parsed_strip.no_auto_start)
            self.assertEqual(parsed_strip.extra_args, ["-p", "hi", "--no-auto-start"])

            # 4. Never auto-start on --dry-run, explicit --url, auth_failed (401), server_error (500), or not_polystrata.
            for label, argv_case, err_exc in (
                ("dry-run", ["--dry-run"], probe_mod.ProbeError("unreachable", "offline", exit_code=3)),
                ("explicit-url", ["--url", "http://127.0.0.1:8080"], probe_mod.ProbeError("unreachable", "offline", exit_code=3)),
                ("auth-401", [], probe_mod.ProbeError("auth_failed", "401", exit_code=4)),
                ("server-500", [], probe_mod.ProbeError("server_error", "500", exit_code=3)),
                ("not-polystrata", [], probe_mod.ProbeError("not_polystrata", "other", exit_code=3)),
            ):
                with self.subTest(label=label):
                    auto_calls.clear()
                    rc_case = agents_mod.run_agent_cli(
                        "claude",
                        argv_case,
                        env=env,
                        which=lambda name: f"/fake/bin/{name}",
                        probe_fn=lambda *a, **kw: (_ for _ in ()).throw(err_exc),
                        auto_start_fn=lambda *a, **kw: auto_calls.append(kw),
                        terminal_root=base / "empty-term",
                        stdout=io.StringIO(),
                        stderr=io.StringIO(),
                    )
                    self.assertEqual(rc_case, err_exc.exit_code)
                    self.assertEqual(auto_calls, [])

            # 5. Installed model configured on custom port 8091 already running -> connects without spawning daemon.
            cfg_dir2 = base / "cfg2"
            _write_model_config(cfg_dir2, "strata-custom.json", model_id="custom-m", exe=exe, tok_dir=tok, port=8091)
            env2 = _isolated_env(base, {"POLYSTRATA_CONFIG_DIR": str(cfg_dir2)})
            auto_calls.clear()
            probed_urls: list[str] = []

            def probe_custom(root_url, *, api_key="", model_override=None, timeout=5.0):
                probed_urls.append(root_url)
                if root_url.endswith(":8091"):
                    return self._caps(8091, "custom-m")
                raise probe_mod.ProbeError("unreachable", "8080 offline", exit_code=3)

            rc_custom = agents_mod.run_agent_cli(
                "codex",
                [],
                env=env2,
                which=lambda name: f"/fake/bin/{name}",
                probe_fn=probe_custom,
                auto_start_fn=lambda *a, **kw: auto_calls.append(kw),
                runner=lambda argv, **kw: mock.Mock(returncode=0),
                terminal_root=base / "empty-term",
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_custom, 0)
            self.assertEqual(probed_urls, ["http://127.0.0.1:8080", "http://127.0.0.1:8091"])
            self.assertEqual(auto_calls, [])

            # Help documents --no-auto-start.
            out_help = io.StringIO()
            self.assertEqual(agents_mod.run_agent_cli("claude", ["--help"], stdout=out_help), 0)
            self.assertIn("--no-auto-start", out_help.getvalue())

            # 6. Blocking #8a: POLYSTRATA_URL / STRATA_URL env var suppresses auto-start.
            for env_var in ("POLYSTRATA_URL", "STRATA_URL"):
                auto_calls.clear()
                rc_env_url = agents_mod.run_agent_cli(
                    "claude",
                    [],
                    env={**env, env_var: "http://127.0.0.1:8080"},
                    which=lambda name: f"/fake/bin/{name}",
                    probe_fn=lambda *a, **kw: (_ for _ in ()).throw(probe_mod.ProbeError("unreachable", "offline", exit_code=3)),
                    auto_start_fn=lambda *a, **kw: auto_calls.append(kw),
                    terminal_root=base / "empty-term",
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )
                self.assertEqual(rc_env_url, 3, env_var)
                self.assertEqual(auto_calls, [], env_var)

            # 7. Blocking #8b & #8c: IPv6 host + config api_key + substring --model canonical ID on re-probe.
            cfg_dir3 = base / "cfg3"
            _write_model_config(
                cfg_dir3,
                "strata-qwen4-35b-q4.json",
                model_id="qwen4-35b-q4",
                exe=exe,
                tok_dir=tok,
                port=8092,
                host="::",
                api_key="cfg-secret-ipv6",
            )
            env3 = _isolated_env(base, {"POLYSTRATA_CONFIG_DIR": str(cfg_dir3)})
            reprobe_seen: list[tuple[str, str, str | None]] = []
            started3 = {"flag": False}

            def probe_v6(root_url, *, api_key="", model_override=None, timeout=5.0):
                reprobe_seen.append((root_url, api_key, model_override))
                if not started3["flag"]:
                    raise probe_mod.ProbeError("unreachable", "offline", exit_code=3)
                return probe_mod.ServerCapabilities(
                    root_url=root_url,
                    v1_url=f"{root_url}/v1",
                    api_key=api_key,
                    model_id=model_override or "qwen4-35b-q4",
                    max_context=32768,
                    context_reported=True,
                    vision=False,
                    reasoning=True,
                )

            def start_v6(entry, *, port, api_key, env, stdout, stderr):
                started3["flag"] = True
                return ({"host": "::", "port": port, "pid": 9001}, 0)

            agent_env_seen: dict[str, str] = {}
            rc_v6 = agents_mod.run_agent_cli(
                "claude",
                ["--model", "qwen4"],
                env=env3,
                which=lambda name: f"/fake/bin/{name}",
                probe_fn=probe_v6,
                auto_start_fn=start_v6,
                runner=lambda argv, **kw: (agent_env_seen.update(kw["env"]), mock.Mock(returncode=0))[1],
                terminal_root=base / "empty-term",
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_v6, 0)
            self.assertEqual(reprobe_seen[-1], ("http://[::1]:8092", "cfg-secret-ipv6", "qwen4-35b-q4"))
            self.assertEqual(agent_env_seen["ANTHROPIC_BASE_URL"], "http://[::1]:8092")
            self.assertEqual(agent_env_seen["ANTHROPIC_AUTH_TOKEN"], "cfg-secret-ipv6")

    def test_doctor_coding_agents_check_always_info(self) -> None:
        base_kwargs = dict(
            os_name=lambda: "Linux",
            os_release=lambda: "6.8.0",
            os_version=lambda: "#1",
            machine=lambda: "x86_64",
            processor=lambda: "x86_64",
            python_version=lambda: "3.12.2",
            cpu_count=lambda: 8,
            environ={},
            run_cmd=lambda cmd, timeout=5.0: (
                (0, "libatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", "") if cmd[0] == "ldconfig" else (1, "", "")
            ),
            read_text=lambda p: None,
            read_bytes=lambda p: None,
            path_exists=lambda p: False,
            is_file=lambda p: p.as_posix() == "/opt/ps/strata-poly",
            is_dir=lambda p: False,
            access=lambda p, m: False,
            glob_paths=lambda b, p: [],
            find_spec=lambda mod: object(),
            psutil_vmem=lambda: (32 * 1024**3, 24 * 1024**3),
            windows_memory=lambda: None,
            probe_fn=lambda *a, **kw: (_ for _ in ()).throw(probe_mod.ProbeError("unreachable", "offline", exit_code=3)),
            search_roots=[Path("/opt/ps")],
        )

        # Partial install: claude present, codex & opencode missing.
        env_part = doctor_mod.DoctorEnv(
            **base_kwargs,
            which=lambda name: "/usr/local/bin/claude" if name == "claude" else None,
        )
        rep_part = doctor_mod.run_doctor(env=env_part)
        self.assertTrue(rep_part.ok)
        ca = {c.name: c for c in rep_part.checks}["coding_agents"]
        self.assertEqual(ca.status, "info")
        self.assertEqual(ca.remediations, [])
        self.assertEqual(ca.details["installed"], ["claude"])
        self.assertEqual(ca.details["missing"], ["codex", "opencode"])
        self.assertTrue(ca.details["agents"]["claude"]["installed"])
        self.assertFalse(ca.details["agents"]["codex"]["installed"])
        self.assertIn("[INFO] coding_agents", doctor_mod.format_doctor_text(rep_part))

        # Zero agents installed: still info, report.ok remains True, zero remediations added.
        env_none = doctor_mod.DoctorEnv(**base_kwargs, which=lambda name: None)
        rep_none = doctor_mod.run_doctor(env=env_none)
        self.assertTrue(rep_none.ok)
        ca_none = {c.name: c for c in rep_none.checks}["coding_agents"]
        self.assertEqual(ca_none.status, "info")
        self.assertEqual(ca_none.details["installed"], [])
        self.assertEqual(ca_none.details["missing"], ["claude", "codex", "opencode"])
        self.assertEqual(ca_none.remediations, [])

    def test_polystrata_dispatch_stop_and_status(self) -> None:
        with mock.patch("polystrata_cli.run_stop_cli", return_value=0) as m_stop, mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify:
            self.assertEqual(polystrata.main(["stop", "--all", "--json"]), 0)
            m_stop.assert_called_once_with(["--all", "--json"])
            m_notify.assert_called_once_with("stop", as_json=True)

        with mock.patch("polystrata_cli.run_stop_cli", return_value=0) as m_stop_h, mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify_h:
            self.assertEqual(polystrata.main(["stop", "--help"]), 0)
            m_stop_h.assert_called_once_with(["--help"])
            m_notify_h.assert_not_called()

        with mock.patch("polystrata_cli.run_status_cli", return_value=0) as m_stat, mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify_s:
            self.assertEqual(polystrata.main(["status", "--json"]), 0)
            m_stat.assert_called_once_with(["--json"])
            m_notify_s.assert_called_once_with("status", as_json=True)

        with mock.patch("polystrata_cli.run_status_cli", return_value=0) as m_stat_h, mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify_sh:
            self.assertEqual(polystrata.main(["status", "-h"]), 0)
            m_stat_h.assert_called_once_with(["-h"])
            m_notify_sh.assert_not_called()

    def test_onboarding_hints_probe_setup_and_source_hint(self) -> None:
        # probe.py unreachable hint includes -d commands while preserving existing substrings.
        with mock.patch.object(probe_mod, "_http_get_json", side_effect=ConnectionError("refused")):
            with self.assertRaises(probe_mod.ProbeError) as ctx:
                probe_mod.probe_server("http://127.0.0.1:18089")
        self.assertIn("polystrata setup --yes -d", ctx.exception.message)
        self.assertIn("polystrata serve /path/to/model.gguf -d", ctx.exception.message)

        # setup.py _next_time_hint switches between packaged CLI and source checkout.
        with mock.patch.dict(os.environ, {"POLYSTRATA_BUNDLE_ROOT": "/opt/polystrata"}, clear=False):
            self.assertEqual(
                setup_mod._next_time_hint("run-qwen4.sh"),
                "polystrata serve -d  (then run: polystrata claude | codex | opencode)",
            )
        clean = {
            k: v
            for k, v in os.environ.items()
            if k not in ("POLYSTRATA_BUNDLE_ROOT", "POLYSTRATA_ENGINE_DIR", "POLYSTRATA_CONFIG_DIR", "POLYSTRATA_MODELS_DIR")
        }
        with mock.patch.dict(os.environ, clean, clear=True):
            expected_cmd = "START-HERE.bat" if setup_mod.WIN else "./setup.sh"
            self.assertEqual(
                setup_mod._next_time_hint("run-qwen4.sh"),
                f"just run {expected_cmd} (or run-qwen4.sh) - it starts right away",
            )

        # setup.py source_hint keeps --source modelscope and adds HF_ENDPOINT + resume.
        hint = setup_mod.source_hint("https://huggingface.co/unsloth/foo/resolve/main/a.gguf")
        self.assertIn("--source modelscope", hint)
        self.assertIn("HF_ENDPOINT", hint)
        self.assertIn("resume", hint)
        self.assertEqual(setup_mod.source_hint("https://github.com/example/repo/archive/main.zip"), "")

    def test_bare_cli_help_zero_arg_chat_and_benchmark_polish(self) -> None:
        from contextlib import redirect_stdout

        # 1. Bare `polystrata` (0 args) prints clean subcommand help and exits 0 without update notice.
        buf_help = io.StringIO()
        with mock.patch.object(polystrata, "_notify_update_safe") as m_notify, redirect_stdout(buf_help):
            rc_help = polystrata.main([])
        self.assertEqual(rc_help, 0)
        m_notify.assert_not_called()
        help_text = buf_help.getvalue()
        for tok in ("setup", "serve", "stop", "status", "claude", "codex", "opencode", "benchmark", "tune", "chat", "doctor", "update", "--list-models", "--version"):
            self.assertIn(tok, help_text)

        # 2. Packaged-mode long_prompt() falls back to built-in corpus when docs/GLM.md & README.md are absent.
        with tempfile.TemporaryDirectory(prefix="ps-pkg-bench-") as td:
            fake_term = Path(td) / "terminal"
            fake_term.mkdir()
            with mock.patch.object(polystrata, "ROOT", fake_term):
                prompt = polystrata.long_prompt(500)
            self.assertGreater(len(prompt), 1800)
            self.assertIn("mixture-of-experts", prompt)

        # 3. Zero-arg `polystrata chat` attaches to a running direct-GGUF server without spawning/closing Server.
        live_srv = polystrata._LiveServer("http://127.0.0.1:8080", "")
        with mock.patch.object(
            polystrata,
            "_attach_running_server",
            return_value=({"id": "direct-qwen4", "backend": "direct", "quantization": "gguf", "context": 32768}, live_srv),
        ), mock.patch.object(polystrata, "Server", side_effect=AssertionError("must not spawn Server")), mock.patch.object(
            polystrata.terminal, "chat", return_value=0
        ) as m_chat, mock.patch.object(polystrata, "_notify_update_safe"):
            self.assertEqual(polystrata.main(["chat"]), 0)
        m_chat.assert_called_once_with("http://127.0.0.1:8080", "medium", 4096, "")

        # 4. Zero-arg `polystrata benchmark --markdown --json <file>` attaches to a running direct-GGUF server.
        with tempfile.TemporaryDirectory(prefix="ps-bench-md-") as td:
            json_out = Path(td) / "bench.json"

            def fake_api(base, path, body, key, timeout=5):
                if path == "/health":
                    return 200, {"service": "strata", "loaded": True, "model": "qwen4-direct", "max_context": 32768}
                if path == "/api/models/current":
                    return 200, {"loaded": True, "model": None, "name": "qwen4-direct"}
                if path == "/v1/models":
                    return 200, {"data": [{"id": "qwen4-direct", "context_length": 32768}]}
                return 404, {}

            fake_run = {
                "prompt": "short",
                "prompt_tokens": 18,
                "output_tokens": 64,
                "ttft_s": 0.12,
                "prefill_tok_s": 420.0,
                "decode_tok_s": 55.4,
                "cache_hit_rate": 0.0,
                "mtp_offered": 40,
                "mtp_accepted": 30,
                "mtp_acceptance": 0.75,
                "vram_peak_gib": 10.2,
                "ram_peak_gib": 14.5,
                "gpu_util_mean": 82.0,
                "cpu_util_mean": 15.0,
            }
            seen_models: list[str] = []

            def fake_run_once(srv, name, prompt, max_tokens, model="strata"):
                seen_models.append(model)
                return {**fake_run, "prompt": name}

            buf_md = io.StringIO()
            with mock.patch.object(
                daemon_mod,
                "probe_health",
                return_value=(200, {"service": "strata", "loaded": True, "model": "qwen4-direct", "max_context": 32768}),
            ), mock.patch.object(polystrata.terminal, "api", side_effect=fake_api), mock.patch.object(
                polystrata, "_installed_models", return_value=[]
            ), mock.patch.object(polystrata, "Server", side_effect=AssertionError("must not spawn Server")), mock.patch.object(
                polystrata, "run_once", side_effect=fake_run_once
            ), mock.patch.object(
                polystrata, "_benchmark_hardware_summary", return_value="macOS arm64 | Apple M4 (16.0 GiB unified)"
            ), mock.patch.object(polystrata, "_notify_update_safe"), redirect_stdout(buf_md):
                rc_b = polystrata.main(["benchmark", "--markdown", "--prompt-tokens", "2000", "--json", str(json_out)])
            self.assertEqual(rc_b, 0)
            self.assertEqual(seen_models, ["qwen4-direct", "qwen4-direct"])
            md = buf_md.getvalue()
            self.assertTrue(md.isascii(), f"markdown output must be pure ASCII: {md!r}")
            self.assertIn("### PolyStrata Benchmark - `qwen4-direct` (context `32768`)", md)
            self.assertIn("Hardware: macOS arm64 | Apple M4 (16.0 GiB unified)", md)
            self.assertIn("| Prompt | Tokens in | Out | TTFT (s) |", md)
            self.assertIn("| short | 18 | 64 | 0.12 | 420.0 | 55.4 | 75.0% | 10.2 | 14.5 |", md)
            rep = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(rep["hardware"], "macOS arm64 | Apple M4 (16.0 GiB unified)")
            self.assertEqual(rep["model"], "qwen4-direct")

        # 5. Zero-arg `polystrata benchmark` with no running server and no installed model fails clearly.
        with mock.patch.object(polystrata, "_attach_running_server", return_value=None), mock.patch.object(
            polystrata, "_installed_models", return_value=[]
        ), mock.patch.object(polystrata, "_notify_update_safe"):
            with self.assertRaises(SystemExit) as ctx_nb:
                polystrata.main(["benchmark"])
        self.assertIn("polystrata setup --yes -d", str(ctx_nb.exception))
        self.assertIn("polystrata serve /path/to/model.gguf -d", str(ctx_nb.exception))

        # 6. Bare help output is pure ASCII.
        self.assertTrue(help_text.isascii(), f"help text must be pure ASCII: {help_text!r}")

    def test_rocm_hardware_summary_ascii_attach_errors_and_state_dir_override(self) -> None:
        # 1. AMD ROCm hardware summary deduplicates leading "AMD " and stays pure ASCII.
        with mock.patch.object(doctor_mod, "DoctorEnv") as m_env, mock.patch.object(
            doctor_mod, "_probe_memory", return_value=(128 * 1024**3, 96 * 1024**3)
        ), mock.patch.object(doctor_mod, "_probe_nvidia", return_value=None), mock.patch.object(
            doctor_mod,
            "_probe_rocm",
            return_value={"names": ["AMD RYZEN AI MAX+ 395 w/ Radeon 8060S"], "gfx_archs": ["gfx1151"]},
        ):
            m_env.return_value.os_name.return_value = "Linux"
            m_env.return_value.machine.return_value = "x86_64"
            summary_amd = polystrata._benchmark_hardware_summary()
        self.assertTrue(summary_amd.isascii(), summary_amd)
        self.assertIn("AMD RYZEN AI MAX+ 395", summary_amd)
        self.assertNotIn("AMD AMD", summary_amd)
        self.assertIn(" | ", summary_amd)

        # When ROCm only has gfx arch (not starting with "AMD"), prefix "AMD ".
        with mock.patch.object(doctor_mod, "DoctorEnv") as m_env2, mock.patch.object(
            doctor_mod, "_probe_memory", return_value=(64 * 1024**3, 48 * 1024**3)
        ), mock.patch.object(doctor_mod, "_probe_nvidia", return_value=None), mock.patch.object(
            doctor_mod, "_probe_rocm", return_value={"names": [], "gfx_archs": ["gfx1151"]}
        ):
            m_env2.return_value.os_name.return_value = "Linux"
            m_env2.return_value.machine.return_value = "x86_64"
            summary_gfx = polystrata._benchmark_hardware_summary()
        self.assertTrue(summary_gfx.isascii(), summary_gfx)
        self.assertIn("AMD gfx1151", summary_gfx)

        # 2. _attach_running_server returns None cleanly on a non-HTTP TCP socket (no BadStatusLine).
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(1)
        non_http_port = srv_sock.getsockname()[1]

        def _serve_raw() -> None:
            try:
                conn, _ = srv_sock.accept()
                with conn:
                    conn.recv(1024)
                    conn.sendall(b"SSH-2.0-FakeBanner\r\n")
            except OSError:
                pass
            finally:
                srv_sock.close()

        t = threading.Thread(target=_serve_raw, daemon=True)
        t.start()
        try:
            self.assertIsNone(polystrata._attach_running_server(non_http_port, "", None))
        finally:
            t.join(timeout=2)

        # 3. _attach_running_server raises clear SystemExit on HTTP 401/403 instead of falling back to "strata".
        for status_code in (401, 403):
            with self.subTest(status_code=status_code):
                with mock.patch.object(
                    daemon_mod,
                    "probe_health",
                    return_value=(200, {"service": "strata", "loaded": True, "model": "qwen4"}),
                ), mock.patch.object(
                    polystrata.terminal,
                    "api",
                    side_effect=[(status_code, {"error": "unauthorized"}), (status_code, {"error": "unauthorized"})],
                ):
                    with self.assertRaises(SystemExit) as ctx_auth:
                        polystrata._attach_running_server(8080, "", None)
                self.assertIn("--api-key", str(ctx_auth.exception))
                self.assertIn(f"HTTP {status_code}", str(ctx_auth.exception))

        # 4. daemon_dir honors POLYSTRATA_STATE_DIR over XDG_STATE_HOME / LOCALAPPDATA.
        with tempfile.TemporaryDirectory(prefix="ps-state-dir-") as td:
            custom_state = Path(td) / "custom-state"
            env_state = _isolated_env(Path(td), {"POLYSTRATA_STATE_DIR": str(custom_state)})
            self.assertEqual(daemon_mod.daemon_dir(env=env_state, create=False), custom_state / "daemons")

    def test_claude_settings_conflict_override_and_secret_safety(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-claude-cfg-") as td:
            base = Path(td)
            proj_dir = base / "project"
            proj_dir.mkdir()
            home_dir = base / "home"
            home_dir.mkdir()
            env = _isolated_env(base, {"HOME": str(home_dir), "USERPROFILE": str(home_dir)})
            caps_no_key = self._caps(8080, "qwen4-local")
            caps_secret = probe_mod.ServerCapabilities(
                root_url="http://127.0.0.1:8080",
                v1_url="http://127.0.0.1:8080/v1",
                api_key="sk-secret-local-999",
                model_id="qwen4-local",
                max_context=32768,
                context_reported=True,
                vision=False,
                reasoning=True,
            )

            with mock.patch.object(Path, "cwd", return_value=proj_dir):
                # 1. No conflicting .claude/settings.json -> argv unchanged, claude_settings_override is None.
                plan_clean = agents_mod.prepare_launch(
                    "claude",
                    caps_no_key,
                    base_env=env,
                    extra_args=["-p", "hi"],
                    executable="/fake/bin/claude",
                )
                self.assertEqual(plan_clean.argv, ["/fake/bin/claude", "-p", "hi"])
                self.assertIsNone(plan_clean.claude_settings_override)

                # Create conflicting ~/.claude/settings.json (simulating cloud relay / proxy settings).
                user_claude = home_dir / ".claude"
                user_claude.mkdir()
                user_settings = user_claude / "settings.json"
                orig_text = json.dumps(
                    {
                        "env": {
                            "ANTHROPIC_BASE_URL": "https://relay.example.invalid",
                            "ANTHROPIC_API_KEY": "sk-cloud-relay",
                        }
                    },
                    indent=2,
                )
                user_settings.write_text(orig_text, encoding="utf-8")

                # 2. Conflict + NO server API key -> ALSO uses ephemeral temp settings.json (never inline
                #    JSON in argv, preventing Windows `claude.cmd` BatBadBut / quote-inversion), includes
                #    NO_PROXY/no_proxy, and cleans up after launch without touching user's settings.json.
                plan_unauth = agents_mod.prepare_launch(
                    "claude",
                    caps_no_key,
                    base_env=env,
                    extra_args=["-p", "hi"],
                    executable="/fake/bin/claude",
                )
                self.assertEqual(plan_unauth.argv, ["/fake/bin/claude", "-p", "hi"])
                self.assertIsNotNone(plan_unauth.claude_settings_override)
                assert plan_unauth.claude_settings_override is not None
                unauth_env_obj = plan_unauth.claude_settings_override["env"]
                self.assertEqual(unauth_env_obj["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080")
                self.assertEqual(unauth_env_obj["ANTHROPIC_AUTH_TOKEN"], "polystrata-local")
                self.assertEqual(unauth_env_obj["ANTHROPIC_MODEL"], "qwen4-local")
                self.assertEqual(unauth_env_obj["ANTHROPIC_DEFAULT_SONNET_MODEL"], "qwen4-local")
                self.assertEqual(unauth_env_obj["ANTHROPIC_API_KEY"], "")
                self.assertIn("127.0.0.1", unauth_env_obj["NO_PROXY"])
                self.assertIn("127.0.0.1", unauth_env_obj["no_proxy"])
                redacted_unauth = agents_mod.plan_to_redacted_dict(plan_unauth)
                self.assertEqual(
                    redacted_unauth["argv"],
                    ["/fake/bin/claude", "--settings", "<ephemeral-settings.json>", "-p", "hi"],
                )

                seen_unauth: dict[str, object] = {}

                def fake_runner_unauth(argv, *, env, **kw):
                    seen_unauth["argv"] = list(argv)
                    cfg_p = Path(argv[2])
                    seen_unauth["path"] = cfg_p
                    seen_unauth["exists_during"] = cfg_p.is_file()
                    seen_unauth["content"] = json.loads(cfg_p.read_text(encoding="utf-8"))
                    if os.name != "nt":
                        seen_unauth["mode"] = stat.S_IMODE(cfg_p.stat().st_mode)
                        seen_unauth["dir_mode"] = stat.S_IMODE(cfg_p.parent.stat().st_mode)
                    return mock.Mock(returncode=0)

                rc_unauth = agents_mod.launch_agent(
                    "claude",
                    url="http://127.0.0.1:8080",
                    extra_args=["-p", "hi"],
                    env=env,
                    which=lambda _: "/fake/bin/claude",
                    probe_fn=lambda *a, **kw: caps_no_key,
                    runner=fake_runner_unauth,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )
                self.assertEqual(rc_unauth, 0)
                self.assertEqual(seen_unauth["argv"][0], "/fake/bin/claude")
                self.assertEqual(seen_unauth["argv"][1], "--settings")
                self.assertEqual(seen_unauth["argv"][3:], ["-p", "hi"])
                self.assertTrue(seen_unauth["exists_during"])
                self.assertEqual(seen_unauth["content"]["env"]["ANTHROPIC_AUTH_TOKEN"], "polystrata-local")
                self.assertIn("127.0.0.1", seen_unauth["content"]["env"]["NO_PROXY"])
                if os.name != "nt":
                    self.assertEqual(seen_unauth["mode"], 0o600)
                    self.assertEqual(seen_unauth["dir_mode"], 0o700)
                self.assertFalse(seen_unauth["path"].exists())
                self.assertFalse(seen_unauth["path"].parent.exists())
                self.assertEqual(user_settings.read_text(encoding="utf-8"), orig_text)

                # 2b. Model ID with spaces & Windows metacharacters -> never passes JSON in argv,
                #     only `--settings <temp_path>`.
                caps_meta = self._caps(8080, "Gemma 4 (26B) & calc")
                plan_meta = agents_mod.prepare_launch(
                    "claude",
                    caps_meta,
                    base_env=env,
                    extra_args=["-p", "hi"],
                    executable="/fake/bin/claude",
                )
                self.assertEqual(plan_meta.argv, ["/fake/bin/claude", "-p", "hi"])
                self.assertIsNotNone(plan_meta.claude_settings_override)
                seen_meta: dict[str, object] = {}

                def fake_runner_meta(argv, *, env, **kw):
                    seen_meta["argv"] = list(argv)
                    cfg_p = Path(argv[2])
                    seen_meta["content"] = json.loads(cfg_p.read_text(encoding="utf-8"))
                    return mock.Mock(returncode=0)

                rc_meta = agents_mod.launch_agent(
                    "claude",
                    url="http://127.0.0.1:8080",
                    extra_args=["-p", "hi"],
                    env=env,
                    which=lambda _: "/fake/bin/claude",
                    probe_fn=lambda *a, **kw: caps_meta,
                    runner=fake_runner_meta,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )
                self.assertEqual(rc_meta, 0)
                self.assertEqual(seen_meta["argv"][1], "--settings")
                self.assertFalse(seen_meta["argv"][2].startswith("{"))
                self.assertNotIn("&", seen_meta["argv"][2])
                self.assertEqual(seen_meta["content"]["env"]["ANTHROPIC_MODEL"], "Gemma 4 (26B) & calc")

                # 3. Conflict + real server API key -> secret NEVER in argv or redacted dict;
                #    launch_agent() writes 0o600 temp settings.json, passes --settings <path>, and cleans up.
                plan_sec = agents_mod.prepare_launch(
                    "claude",
                    caps_secret,
                    base_env=env,
                    extra_args=["-p", "hi"],
                    executable="/fake/bin/claude",
                )
                self.assertEqual(plan_sec.argv, ["/fake/bin/claude", "-p", "hi"])
                self.assertIsNotNone(plan_sec.claude_settings_override)
                self.assertNotIn("sk-secret-local-999", " ".join(plan_sec.argv))
                redacted = agents_mod.plan_to_redacted_dict(plan_sec)
                self.assertNotIn("sk-secret-local-999", json.dumps(redacted))
                self.assertEqual(
                    redacted["argv"],
                    ["/fake/bin/claude", "--settings", "<ephemeral-settings.json>", "-p", "hi"],
                )

                seen_launch: dict[str, object] = {}

                def fake_runner(argv, *, env, **kw):
                    seen_launch["argv"] = list(argv)
                    cfg_p = Path(argv[2])
                    seen_launch["path"] = cfg_p
                    seen_launch["exists_during"] = cfg_p.is_file()
                    seen_launch["content"] = json.loads(cfg_p.read_text(encoding="utf-8"))
                    if os.name != "nt":
                        seen_launch["mode"] = stat.S_IMODE(cfg_p.stat().st_mode)
                        seen_launch["dir_mode"] = stat.S_IMODE(cfg_p.parent.stat().st_mode)
                    return mock.Mock(returncode=0)

                rc_sec = agents_mod.launch_agent(
                    "claude",
                    url="http://127.0.0.1:8080",
                    api_key="sk-secret-local-999",
                    extra_args=["-p", "hi"],
                    env=env,
                    which=lambda _: "/fake/bin/claude",
                    probe_fn=lambda *a, **kw: caps_secret,
                    runner=fake_runner,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )
                self.assertEqual(rc_sec, 0)
                self.assertEqual(seen_launch["argv"][0], "/fake/bin/claude")
                self.assertEqual(seen_launch["argv"][1], "--settings")
                self.assertEqual(seen_launch["argv"][3:], ["-p", "hi"])
                self.assertTrue(seen_launch["exists_during"])
                self.assertEqual(seen_launch["content"]["env"]["ANTHROPIC_AUTH_TOKEN"], "sk-secret-local-999")
                self.assertEqual(seen_launch["content"]["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080")
                self.assertEqual(seen_launch["content"]["env"]["ANTHROPIC_API_KEY"], "")
                if os.name != "nt":
                    self.assertEqual(seen_launch["mode"], 0o600)
                    self.assertEqual(seen_launch["dir_mode"], 0o700)
                # Ephemeral temp file & dir removed immediately after runner exits.
                self.assertFalse(seen_launch["path"].exists())
                self.assertFalse(seen_launch["path"].parent.exists())
                self.assertEqual(user_settings.read_text(encoding="utf-8"), orig_text)

                # 4. User already passed --settings -> no duplicate --settings injected.
                for user_flag in (["--settings", "/custom.json", "-p", "hi"], ["--settings=/custom.json"]):
                    plan_user = agents_mod.prepare_launch(
                        "claude",
                        caps_no_key,
                        base_env=env,
                        extra_args=user_flag,
                        executable="/fake/bin/claude",
                    )
                    self.assertEqual(plan_user.argv, ["/fake/bin/claude", *user_flag])
                    self.assertIsNone(plan_user.claude_settings_override)

                # 5. Dual HOME + USERPROFILE scan (Windows Git Bash / MSYS2 parity):
                #    detects conflict in USERPROFILE/.claude/settings.json even when HOME is clean.
                clean_home = base / "gitbash-home"
                clean_home.mkdir()
                env_dual = _isolated_env(base, {"HOME": str(clean_home), "USERPROFILE": str(home_dir)})
                plan_dual = agents_mod.prepare_launch(
                    "claude",
                    caps_no_key,
                    base_env=env_dual,
                    extra_args=["-p", "hi"],
                    executable="/fake/bin/claude",
                )
                self.assertIsNotNone(plan_dual.claude_settings_override)
                assert plan_dual.claude_settings_override is not None
                self.assertEqual(plan_dual.claude_settings_override["env"]["ANTHROPIC_API_KEY"], "")

                # 6. Proxy conflict (HTTP_PROXY / NO_PROXY in settings.json): overrides NO_PROXY/no_proxy
                #    with 127.0.0.1 without clearing HTTP_PROXY.
                proxy_home = base / "proxy-home"
                (proxy_home / ".claude").mkdir(parents=True)
                (proxy_home / ".claude" / "settings.json").write_text(
                    json.dumps({"env": {"HTTP_PROXY": "http://127.0.0.1:7890", "NO_PROXY": "corp.internal"}}),
                    encoding="utf-8",
                )
                env_proxy = _isolated_env(base, {"HOME": str(proxy_home), "USERPROFILE": str(proxy_home)})
                plan_proxy = agents_mod.prepare_launch(
                    "claude",
                    caps_no_key,
                    base_env=env_proxy,
                    extra_args=["-p", "hi"],
                    executable="/fake/bin/claude",
                )
                self.assertIsNotNone(plan_proxy.claude_settings_override)
                assert plan_proxy.claude_settings_override is not None
                proxy_env_obj = plan_proxy.claude_settings_override["env"]
                self.assertIn("127.0.0.1", proxy_env_obj["NO_PROXY"])
                self.assertIn("127.0.0.1", proxy_env_obj["no_proxy"])
                self.assertNotIn("HTTP_PROXY", proxy_env_obj)

                # 7. Simulated Windows file lock during cleanup: wipes secret to "{}" and does not raise.
                locked_path: list[Path] = []
                with (
                    mock.patch.object(Path, "unlink", side_effect=PermissionError("WinError 32")),
                    mock.patch.object(agents_mod.shutil, "rmtree", return_value=None),
                ):
                    with agents_mod._ephemeral_claude_settings_file(
                        {"env": {"ANTHROPIC_AUTH_TOKEN": "sk-secret-must-be-wiped"}}
                    ) as sp:
                        locked_path.append(sp)
                        self.assertIn("sk-secret-must-be-wiped", sp.read_text(encoding="utf-8"))
                self.assertEqual(len(locked_path), 1)
                sp_after = locked_path[0]
                try:
                    self.assertTrue(sp_after.is_file())
                    self.assertEqual(sp_after.read_bytes(), b"{}")
                    self.assertNotIn("sk-secret-must-be-wiped", sp_after.read_text(encoding="utf-8"))
                finally:
                    shutil.rmtree(sp_after.parent, ignore_errors=True)


def _write_clip_projector_gguf(path: Path, *, projector_type: str = "minicpmo5") -> Path:
    kvs = [
        _gguf_kv("general.architecture", 8, _gguf_str("clip")),
        _gguf_kv("clip.projector_type", 8, _gguf_str(projector_type)),
    ]
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs)) + b"".join(kvs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header)
    return path


class TestMiniCpmoRealtimeAdaptation(unittest.TestCase):
    def _populate_omni_assets(self, model_dir: Path, eng_dir: Path, *, skip: set[str] | None = None) -> None:
        skip_set = skip or set()
        ext = ".exe" if os.name == "nt" else ""
        if "omni_exe" not in skip_set:
            omni = eng_dir / f"strata-omni{ext}"
            omni.write_bytes(b"fake-omni")
            omni.chmod(0o755)
        if "audio" not in skip_set:
            (model_dir / "audio").mkdir(parents=True, exist_ok=True)
            (model_dir / "audio" / "audio-encoder-f16.gguf").write_bytes(b"audio")
        if "tts" not in skip_set:
            (model_dir / "tts").mkdir(parents=True, exist_ok=True)
            (model_dir / "tts" / "tts-lm-q8_0.gguf").write_bytes(b"tts")
        if "tts_projector_only" in skip_set:
            (model_dir / "tts").mkdir(parents=True, exist_ok=True)
            (model_dir / "tts" / "tts-projector-f16.gguf").write_bytes(b"proj")
        if "t2w" not in skip_set:
            t2w_dir = model_dir / "token2wav-gguf"
            t2w_dir.mkdir(parents=True, exist_ok=True)
            for fn in (
                "encoder.gguf",
                "flow_matching.gguf",
                "flow_extra.gguf",
                "causal_hift.gguf",
                "prompt_cache.gguf",
            ):
                if fn not in skip_set:
                    (t2w_dir / fn).write_bytes(b"t2w")

    def test_minicpmo_vision_projector_detection_dir_mode_and_no_false_positives(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-minicpmo-vis-") as td:
            base = Path(td)

            # 1. Sibling MiniCPM-o-5_5-vision-F16.gguf (real clip GGUF) next to MiniCPM-o-5_5-Q4_K_M.gguf.
            d1 = base / "minicpmo-flat"
            main1 = _write_synthetic_gguf(d1 / "MiniCPM-o-5_5-Q4_K_M.gguf", arch="qwen35moe", name="MiniCPM-o-5_5")
            proj1 = _write_clip_projector_gguf(d1 / "MiniCPM-o-5_5-vision-F16.gguf")
            first1, shards1 = serve_cmd.normalize_shard_path(d1)
            self.assertEqual(first1, main1)
            self.assertEqual(shards1, [main1])
            comp1 = serve_cmd.detect_companions(first1, shards1, has_embedded_mtp=False)
            self.assertEqual(comp1["mmproj"], proj1)
            self.assertEqual(comp1["warnings"], [])

            # 2. Projector placed inside vision/ subdirectory.
            d2 = base / "minicpmo-subdir"
            main2 = _write_synthetic_gguf(d2 / "MiniCPM-o-5_5-Q4_K_M.gguf", arch="qwen35moe", name="MiniCPM-o-5_5")
            proj2 = _write_clip_projector_gguf(d2 / "vision" / "MiniCPM-o-5_5-vision-F16.gguf")
            first2, shards2 = serve_cmd.normalize_shard_path(d2)
            self.assertEqual(first2, main2)
            comp2 = serve_cmd.detect_companions(first2, shards2, has_embedded_mtp=False)
            self.assertEqual(comp2["mmproj"], proj2)

            # 3. Arbitrarily named clip GGUF (`encoder_proj.gguf`) is excluded as main and detected as projector.
            d3 = base / "clip-custom-name"
            main3 = _write_synthetic_gguf(d3 / "MiniCPM-o-5_5-Q4_K_M.gguf", arch="qwen35moe", name="MiniCPM-o-5_5")
            proj3 = _write_clip_projector_gguf(d3 / "encoder_proj.gguf")
            first3, shards3 = serve_cmd.normalize_shard_path(d3)
            self.assertEqual(first3, main3)
            comp3 = serve_cmd.detect_companions(first3, shards3, has_embedded_mtp=False)
            self.assertEqual(comp3["mmproj"], proj3)

            # 4. Zero false positives on real LLM GGUFs (even if named *-vision-F16.gguf!).
            d4 = base / "false-positives"
            minicpmv = _write_synthetic_gguf(d4 / "MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf", arch="qwen35moe", name="MiniCPM-V")
            qwen_vis = _write_synthetic_gguf(d4 / "Qwen4-Vision-Instruct-Q4_K_M.gguf", arch="qwen4exp", name="Qwen4-Vision")
            tricky_llm = _write_synthetic_gguf(d4 / "Custom-vision-F16.gguf", arch="qwen35moe", name="Custom Vision LLM")
            for llm_file in (minicpmv, qwen_vis, tricky_llm):
                self.assertFalse(serve_cmd._is_non_main_gguf(llm_file.name, llm_file), str(llm_file))
                self.assertFalse(serve_cmd._is_vision_projector_gguf(llm_file), str(llm_file))
            # Name-only heuristic still excludes stub vision projector files while keeping vision LLMs.
            stub_proj = d4 / "MiniCPM-o-5_5-vision-F16.gguf"
            stub_proj.write_bytes(b"not-a-full-gguf")
            self.assertTrue(serve_cmd._is_non_main_gguf(stub_proj.name, stub_proj))
            self.assertFalse(serve_cmd._is_non_main_gguf("MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf"))
            self.assertFalse(serve_cmd._is_non_main_gguf("Qwen4-Vision-Instruct-Q4_K_M.gguf"))

    def test_minicpmo_realtime_banner_and_missing_omni_warnings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-minicpmo-rt-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base)
            ext = ".exe" if os.name == "nt" else ""
            vis = eng / f"strata-vision{ext}"
            vis.write_bytes(b"fake-vision")
            vis.chmod(0o755)
            model_dir = base / "minicpmo55"
            gguf = _write_synthetic_gguf(model_dir / "MiniCPM-o-5_5-Q4_K_M.gguf", arch="qwen35moe", name="MiniCPM-o-5_5")
            _write_clip_projector_gguf(model_dir / "MiniCPM-o-5_5-vision-F16.gguf")
            self._populate_omni_assets(model_dir, eng)
            cfg_dir = base / "cfg"
            env = _isolated_env(
                base,
                {
                    "POLYSTRATA_ENGINE_DIR": str(eng),
                    "POLYSTRATA_CONFIG_DIR": str(cfg_dir),
                    "PATH": "",
                },
            )
            hw = {"backend": "metal", "ram_gib": 32.0, "vram_gib": 32.0, "gpu_count": 1}

            # 1. Direct-GGUF dry-run JSON & text report realtime_url with zero omni warnings.
            out_json = io.StringIO()
            rc_j = serve_cmd.run_serve_cli(
                [str(model_dir), "--port", "8080", "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_json,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_j, 0)
            plan = json.loads(out_json.getvalue())
            self.assertEqual(plan["realtime_url"], "ws://127.0.0.1:8080/v1/realtime")
            self.assertEqual(plan["warnings"], [])
            self.assertIn("vision", plan["config"])

            out_txt = io.StringIO()
            rc_t = serve_cmd.run_serve_cli(
                [str(gguf), "--port", "8080", "--dry-run"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_txt,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_t, 0)
            self.assertIn("realtime: ws://127.0.0.1:8080/v1/realtime", out_txt.getvalue())

            # 2. Direct-GGUF daemon banner prints Realtime right under API.
            def fake_starter(cmd, child_env, cwd, **kw):
                return {
                    "schema": 1,
                    "pid": 7777,
                    "token": "tok",
                    "cmd": list(cmd),
                    "host": kw["host"],
                    "port": kw["port"],
                    "model": kw["model"],
                    "mode": kw["mode"],
                    "config_path": str(kw["config_path"]),
                    "ephemeral_config_path": str(kw["ephemeral_config_path"]) if kw.get("ephemeral_config_path") else None,
                    "log_path": str(base / "daemon.log"),
                    "api_key_configured": False,
                    "started_at": 1.0,
                }

            out_d = io.StringIO()
            err_d = io.StringIO()
            rc_d = serve_cmd.run_serve_cli(
                [str(gguf), "--port", "8089", "-d"],
                env=env,
                probe_hw=lambda: hw,
                extract_tok=lambda src, dst: _make_fake_tokenizer(Path(dst) / "tokenizer"),
                stdout=out_d,
                stderr=err_d,
                daemon_starter=fake_starter,
            )
            self.assertEqual(rc_d, 0, err_d.getvalue())
            banner = out_d.getvalue()
            self.assertIn("  API:     http://127.0.0.1:8089/v1\n  Realtime: ws://127.0.0.1:8089/v1/realtime\n  Monitor:", banner)
            self.assertEqual(err_d.getvalue(), "")

            # 3. Installed-model mode also shows Realtime when ready and warns cleanly when assets are missing.
            tok_dir = _make_fake_tokenizer(base / "tok")
            cfg_path = cfg_dir / "strata-minicpmo.json"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(
                json.dumps(
                    {
                        "exe": str(eng / f"strata-poly{ext}"),
                        "args": ["--model", str(gguf), "--max-context", "16384"],
                        "tokenizer": str(tok_dir),
                        "model_name": "MiniCPM-o-5_5",
                        "port": 8080,
                    }
                ),
                encoding="utf-8",
            )
            out_inst = io.StringIO()
            rc_inst = serve_cmd.run_serve_cli(
                ["MiniCPM-o-5_5", "-d"],
                env=env,
                stdout=out_inst,
                stderr=io.StringIO(),
                terminal_root=base,
                daemon_starter=fake_starter,
            )
            self.assertEqual(rc_inst, 0)
            self.assertIn("Realtime: ws://127.0.0.1:8080/v1/realtime", out_inst.getvalue())

            # 4. Missing pieces emit non-blocking warnings naming missing components and omit Realtime.
            (model_dir / "token2wav-gguf" / "prompt_cache.gguf").unlink()
            (eng / f"strata-omni{ext}").unlink()
            (model_dir / "tts" / "tts-lm-q8_0.gguf").unlink()
            (model_dir / "tts" / "tts-projector-f16.gguf").write_bytes(b"proj-only")
            out_miss = io.StringIO()
            rc_miss = serve_cmd.run_serve_cli(
                [str(gguf), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_miss,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_miss, 0)
            plan_miss = json.loads(out_miss.getvalue())
            self.assertNotIn("realtime_url", plan_miss)
            joined_warns = " ".join(plan_miss["warnings"])
            self.assertIn("/v1/realtime", joined_warns)
            self.assertIn(f"strata-omni{ext}", joined_warns)
            self.assertIn("tts/*.gguf", joined_warns)
            self.assertIn("token2wav-gguf/", joined_warns)

            # 5. Non-MiniCPM-o models never get realtime_url or omni warnings.
            qwen_gguf = _write_synthetic_gguf(base / "qwen4" / "Qwen4-Q4_K_M.gguf", arch="qwen4exp", name="Qwen4")
            out_q = io.StringIO()
            rc_q = serve_cmd.run_serve_cli(
                [str(qwen_gguf), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_q,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_q, 0)
            plan_q = json.loads(out_q.getvalue())
            self.assertNotIn("realtime_url", plan_q)
            self.assertEqual(plan_q["warnings"], [])

    def test_bundled_strata_omni_reuse_mac_and_poly_setup(self) -> None:
        import setup_mac

        with tempfile.TemporaryDirectory(prefix="ps-bundled-omni-") as td:
            bundle_eng = Path(td) / "bundle-engine"
            bundle_eng.mkdir()
            omni = bundle_eng / "strata-omni"
            omni.write_bytes(b"bundled-omni")
            omni.chmod(0o755)

            # 1. setup_mac.build_omni() returns bundled strata-omni without invoking cmake/ninja.
            ok_msgs: list[str] = []
            warn_msgs: list[str] = []
            with (
                mock.patch.object(setup_mac, "bundled_engine_dir", return_value=bundle_eng),
                mock.patch.object(setup_mac.S, "ok", side_effect=ok_msgs.append),
                mock.patch.object(setup_mac.S, "warn", side_effect=warn_msgs.append),
                mock.patch.object(setup_mac.S, "ensure_build_tools", side_effect=AssertionError("must not build")),
                mock.patch.object(setup_mac.subprocess, "call", side_effect=AssertionError("must not compile")),
            ):
                res = setup_mac.build_omni()
            self.assertEqual(res, omni)
            self.assertTrue(any("(bundled)" in m for m in ok_msgs), ok_msgs)
            self.assertEqual(warn_msgs, [])

            # 2. setup_mac.build_omni() warns and returns None when bundled dir lacks strata-omni.
            omni.unlink()
            ok_msgs.clear()
            warn_msgs.clear()
            with (
                mock.patch.object(setup_mac, "bundled_engine_dir", return_value=bundle_eng),
                mock.patch.object(setup_mac.S, "ok", side_effect=ok_msgs.append),
                mock.patch.object(setup_mac.S, "warn", side_effect=warn_msgs.append),
                mock.patch.object(setup_mac.S, "ensure_build_tools", side_effect=AssertionError("must not build")),
            ):
                res_missing = setup_mac.build_omni()
            self.assertIsNone(res_missing)
            self.assertTrue(any("/v1/realtime" in m and "strata-omni" in m for m in warn_msgs), warn_msgs)

            # 3. setup_mac.setup_poly() with bundled engine + a.build=True never copies into the bundle
            #    or removes build-omni/BUILD.json.
            import argparse

            fake_root = Path(td) / "repo" / "engine"
            (fake_root / "build-omni").mkdir(parents=True)
            omni_stamp = fake_root / "build-omni" / "BUILD.json"
            omni_stamp.write_text('{"source": "keep"}', encoding="utf-8")
            (bundle_eng / "strata-poly").write_bytes(b"poly")
            omni.write_bytes(b"bundled-omni")
            a = argparse.Namespace(
                family="minicpmo",
                model="Q4_K_M",
                yes=True,
                context=8192,
                vision="no",
                models_dir=str(Path(td) / "models"),
                gguf_dir=None,
                update=True,
                build=True,
                no_download_models=True,
                no_start=True,
                port=0,
                parallel=1,
            )
            ok_msgs.clear()
            warn_msgs.clear()
            with (
                mock.patch.object(setup_mac, "ROOT", fake_root),
                mock.patch.object(setup_mac, "bundled_engine_dir", return_value=bundle_eng),
                mock.patch.object(setup_mac, "build_engine", return_value=bundle_eng / "strata-poly"),
                mock.patch.object(setup_mac.shutil, "copy2", side_effect=AssertionError("must not write into bundle")),
                mock.patch.object(setup_mac.S, "ok", side_effect=ok_msgs.append),
                mock.patch.object(setup_mac.S, "warn", side_effect=warn_msgs.append),
                mock.patch.object(setup_mac.S, "step"),
                mock.patch.object(setup_mac.S, "say"),
            ):
                rc_poly = setup_mac.setup_poly(a, {"ram_gb": 32.0}, Path(td) / "data", [])
            self.assertEqual(rc_poly, 0)
            self.assertTrue(omni_stamp.is_file(), "bundled mode must not unlink build-omni/BUILD.json")
            self.assertTrue(any("(bundled)" in m and "omni engine:" in m for m in ok_msgs), ok_msgs)

            # 4. Verify setup.py poly_setup bundled branch checks OMNI_EXE for omni_files families.
            setup_src = (REPO_ROOT / "terminal" / "setup.py").read_text(encoding="utf-8")
            self.assertIn('if fam.get("omni_files"):\n            if (eng / OMNI_EXE).is_file():', setup_src)
            self.assertIn("omni engine: {eng / OMNI_EXE} (bundled)", setup_src)

    def test_doctor_binaries_reports_optional_omni_binary(self) -> None:
        base_env = doctor_mod.DoctorEnv(
            os_name=lambda: "Linux",
            os_release=lambda: "6.8.0",
            os_version=lambda: "#1 SMP",
            machine=lambda: "x86_64",
            processor=lambda: "x86_64",
            python_version=lambda: "3.12.0",
            cpu_count=lambda: 8,
            environ={},
            run_cmd=lambda cmd, timeout=5.0: (
                (0, "libatomic.so.1 => /lib/libatomic.so.1\nlibgomp.so.1 => /lib/libgomp.so.1\nlibstdc++.so.6 => /lib/libstdc++.so.6\n", "")
                if cmd == ["ldconfig", "-p"]
                else (1, "", "")
            ),
            which=lambda _: None,
            read_text=lambda _: None,
            read_bytes=lambda _: None,
            path_exists=lambda _: False,
            is_file=lambda p: p.as_posix() in (
                "/opt/ps/strata-poly",
                "/opt/ps/strata-omni",
            ),
            is_dir=lambda _: False,
            access=lambda _, __: False,
            glob_paths=lambda _, __: [],
            find_spec=lambda _: object(),
            psutil_vmem=lambda: (32 * 1024**3, 24 * 1024**3),
            windows_memory=lambda: None,
            search_roots=[Path("/opt/ps")],
        )
        res_present = doctor_mod._check_binaries("linux", base_env, [Path("/opt/ps")])
        self.assertEqual(res_present.status, "ok")
        self.assertEqual(Path(res_present.details["omni_binary"]).as_posix(), "/opt/ps/strata-omni")
        self.assertIn("omni=strata-omni", res_present.summary)

        env_absent = doctor_mod.DoctorEnv(**{
            **base_env.__dict__,
            "is_file": lambda p: p.as_posix() == "/opt/ps/strata-poly",
        })
        res_absent = doctor_mod._check_binaries("linux", env_absent, [Path("/opt/ps")])
        self.assertEqual(res_absent.status, "ok")
        self.assertIsNone(res_absent.details["omni_binary"])
        self.assertIn("omni=absent (optional)", res_absent.summary)

    def test_realtime_demo_defaults_and_docs_alignment(self) -> None:
        demo_dir = REPO_ROOT / "examples" / "realtime-demo"
        index_html = (demo_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="wsUrl" type="text" value="ws://127.0.0.1:8080/v1/realtime"', index_html)
        self.assertNotIn("127.0.0.1:8000", index_html)

        demo_js = (demo_dir / "demo.js").read_text(encoding="utf-8")
        self.assertIn(': "http://127.0.0.1:8088";', demo_js)

        bridge_src = (demo_dir / "openai_agent_bridge.py").read_text(encoding="utf-8")
        self.assertIn("ws://127.0.0.1:8080/v1/realtime?model=MiniCPM-o-5_5", bridge_src)
        self.assertIn('os.environ.get("POLYSTRATA_API_KEY") or os.environ.get("STRATA_API_KEY", "")', bridge_src)
        self.assertNotIn("127.0.0.1:8000", bridge_src)

        native_src = (demo_dir / "native_client.py").read_text(encoding="utf-8")
        self.assertIn('default="ws://127.0.0.1:8080/v1/realtime"', native_src)
        self.assertIn('os.environ.get("POLYSTRATA_API_KEY") or os.environ.get("STRATA_API_KEY", "")', native_src)
        self.assertNotIn("127.0.0.1:8000", native_src)

        for doc_path in (demo_dir / "README.md", REPO_ROOT / "docs" / "REALTIME.md"):
            doc_txt = doc_path.read_text(encoding="utf-8")
            self.assertNotIn("127.0.0.1:8000", doc_txt, str(doc_path))
            self.assertIn("polystrata setup --family minicpmo --yes", doc_txt, str(doc_path))
            self.assertIn("polystrata serve /path/to/MiniCPM-o-5_5-Q4_K_M.gguf", doc_txt, str(doc_path))
            self.assertIn("8088", doc_txt, str(doc_path))
            self.assertIn("8787", doc_txt, str(doc_path))
            self.assertIn("POLYSTRATA_API_KEY", doc_txt, str(doc_path))

        realtime_doc = (REPO_ROOT / "docs" / "REALTIME.md").read_text(encoding="utf-8")
        self.assertIn(
            "`POLYSTRATA_API_KEY` with `polystrata`, `STRATA_API_KEY` with `server.py`",
            realtime_doc,
        )

    def test_minicpmo_relative_paths_exec_bit_and_realtime_client_pacing(self) -> None:
        import argparse
        import asyncio
        import importlib.util
        import types
        import wave

        with tempfile.TemporaryDirectory(prefix="ps-minicpmo-rel-") as td:
            base = Path(td)
            workdir = base / "workspace"
            eng = workdir / "bin"
            eng.mkdir(parents=True)
            ext = ".exe" if os.name == "nt" else ""
            poly = eng / f"strata-poly{ext}"
            poly.write_bytes(b"poly")
            poly.chmod(0o755)

            model_root = workdir / "models" / "minicpmo55"
            llm_dir = model_root / "llm"
            gguf = _write_synthetic_gguf(llm_dir / "MiniCPM-o-5_5-Q4_K_M.gguf", arch="qwen35moe", name="MiniCPM-o-5_5")
            self._populate_omni_assets(model_root, eng)

            # 1. Relative cwd + relative exe & --model in installed config resolves omni assets cleanly.
            cfg_path = base / "strata-minicpmo.json"
            cfg_data = {
                "cwd": "workspace",
                "exe": f"bin/strata-poly{ext}",
                "args": ["--model", "models/minicpmo55/llm/MiniCPM-o-5_5-Q4_K_M.gguf"],
                "model_name": "MiniCPM-o-5_5",
            }
            exe_p, model_p = serve_cmd._config_exe_and_model_paths(cfg_data, cfg_path)
            self.assertEqual(exe_p, poly)
            self.assertEqual(model_p, gguf)
            ready_rel, warns_rel = serve_cmd._inspect_minicpmo_realtime(
                "MiniCPM-o-5_5",
                model_p,
                exe_p,
                env={"PATH": ""},
            )
            self.assertTrue(ready_rel, warns_rel)
            self.assertEqual(warns_rel, [])

            # 2. Bare relative model_file resolves .parent.parent cleanly when invoked from subfolder.
            orig_cwd = os.getcwd()
            try:
                os.chdir(llm_dir)
                ready_bare, warns_bare = serve_cmd._inspect_minicpmo_realtime(
                    "MiniCPM-o-5_5",
                    Path("MiniCPM-o-5_5-Q4_K_M.gguf"),
                    poly,
                    env={"PATH": ""},
                )
            finally:
                os.chdir(orig_cwd)
            self.assertTrue(ready_bare, warns_bare)
            self.assertEqual(warns_bare, [])

            # 3. Non-executable (0o644) sibling strata-omni on POSIX is treated as missing.
            if os.name != "nt":
                omni = eng / "strata-omni"
                omni.chmod(0o644)
                ready_noexec, warns_noexec = serve_cmd._inspect_minicpmo_realtime(
                    "MiniCPM-o-5_5",
                    gguf,
                    poly,
                    env={"PATH": ""},
                )
                self.assertFalse(ready_noexec)
                self.assertTrue(any("strata-omni" in w for w in warns_noexec), warns_noexec)

            # 4. openai_agent_bridge.py includes instructions in session.update.
            bridge_src = (REPO_ROOT / "examples" / "realtime-demo" / "openai_agent_bridge.py").read_text(encoding="utf-8")
            self.assertIn('"instructions":', bridge_src)
            self.assertIn("run_agent_task", bridge_src)

            # 5. native_client.py pads partial WAV tail, appends 1 s trailing silence, paces 1 chunk
            #    per unit.state, defers --prompt until after all audio chunks, and bounds retries.
            wav_path = base / "sample.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wf.writeframes(b"\x01\x02" * 16500)  # 33,000 bytes -> 2 audio chunks (2nd padded) + 1 silence = 3 chunks

            def _run_native_script(incoming: list[str], *, prompt: str | None = None) -> list[object]:
                sent: list[object] = []

                class _FakeWS:
                    def __init__(self) -> None:
                        self._incoming = list(incoming)

                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, *exc):
                        return False

                    async def send(self, frame):
                        sent.append(frame)

                    def __aiter__(self):
                        return self

                    async def __anext__(self):
                        if not self._incoming:
                            raise StopAsyncIteration
                        return self._incoming.pop(0)

                fake_ws_mod = types.ModuleType("websockets")
                fake_ws_mod.connect = lambda *a, **kw: _FakeWS()  # type: ignore[attr-defined]
                spec = importlib.util.spec_from_file_location(
                    "ps_test_native_client",
                    str(REPO_ROOT / "examples" / "realtime-demo" / "native_client.py"),
                )
                assert spec is not None and spec.loader is not None
                with mock.patch.dict(sys.modules, {"websockets": fake_ws_mod}):
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    chunks_built = mod._build_audio_chunks(b"\x01\x02" * 16500)
                    self.assertEqual(len(chunks_built), 3)
                    self.assertTrue(all(len(c) == 32000 for c in chunks_built))
                    self.assertEqual(chunks_built[2], b"\x00" * 32000)

                    ns = argparse.Namespace(
                        url="ws://127.0.0.1:8080/v1/realtime",
                        api_key="",
                        system="sys",
                        image=None,
                        audio=str(wav_path),
                        prompt=prompt,
                        barge_in_chunks=0,
                        out=str(base / "out.wav"),
                    )
                    asyncio.run(mod.run(ns))
                return sent

            # 5a. Audio-only: 3 paced chunks -> unit.commit(force_unit, force_speak) -> reply -> session.close.
            sent_audio_only = _run_native_script([
                json.dumps({"type": "session.ready", "has_t2w": False}),
                json.dumps({"type": "unit.state", "unit_index": 0}),
                json.dumps({"type": "unit.state", "unit_index": 1}),
                json.dumps({"type": "unit.state", "unit_index": 2}),
                json.dumps({"type": "text.delta", "channel": "speak", "text": "ok"}),
                json.dumps({"type": "turn.eos", "unit_index": 3}),
                json.dumps({"type": "unit.state", "unit_index": 3, "acoustic_queued": False}),
            ])
            audio_frames = [f for f in sent_audio_only if isinstance(f, bytes) and f[:1] == b"\x01"]
            json_msgs = [json.loads(f) for f in sent_audio_only if isinstance(f, str)]
            self.assertEqual(len(audio_frames), 3)
            self.assertTrue(all(len(f) == 32001 for f in audio_frames))
            self.assertEqual(audio_frames[-1][1:], b"\x00" * 32000)
            commits = [m for m in json_msgs if m.get("type") == "unit.commit"]
            self.assertEqual(commits, [{"type": "unit.commit", "force_unit": True, "force_speak": True}])
            last_audio_pos = max(i for i, f in enumerate(sent_audio_only) if isinstance(f, bytes) and f[:1] == b"\x01")
            commit_pos = next(i for i, f in enumerate(sent_audio_only) if isinstance(f, str) and '"unit.commit"' in f)
            self.assertGreater(commit_pos, last_audio_pos)
            self.assertEqual(json_msgs[-1], {"type": "session.close"})

            # 5b. Audio + --prompt: defers prompt until after all audio chunks via unit.commit(text=...).
            sent_audio_prompt = _run_native_script(
                [
                    json.dumps({"type": "session.ready", "has_t2w": False}),
                    json.dumps({"type": "unit.state", "unit_index": 0}),
                    json.dumps({"type": "unit.state", "unit_index": 1}),
                    json.dumps({"type": "unit.state", "unit_index": 2}),
                    json.dumps({"type": "text.delta", "channel": "speak", "text": "ok"}),
                    json.dumps({"type": "turn.eos", "unit_index": 3}),
                    json.dumps({"type": "unit.state", "unit_index": 3, "acoustic_queued": False}),
                ],
                prompt="Summarize this audio.",
            )
            json_prompt = [json.loads(f) for f in sent_audio_prompt if isinstance(f, str)]
            self.assertEqual([m for m in json_prompt if m.get("type") == "input.text"], [])
            prompt_commits = [m for m in json_prompt if m.get("type") == "unit.commit"]
            self.assertEqual(
                prompt_commits,
                [{"type": "unit.commit", "text": "Summarize this audio.", "force_unit": True, "force_speak": True}],
            )
            last_au_p = max(i for i, f in enumerate(sent_audio_prompt) if isinstance(f, bytes) and f[:1] == b"\x01")
            commit_pos_p = next(i for i, f in enumerate(sent_audio_prompt) if isinstance(f, str) and '"unit.commit"' in f)
            self.assertGreater(commit_pos_p, last_au_p)

            # 5c. Silent model after audio chunks: stops after 3 extra_commits and sends session.close cleanly.
            sent_bounded = _run_native_script([
                json.dumps({"type": "session.ready", "has_t2w": False}),
                *[json.dumps({"type": "unit.state", "unit_index": i}) for i in range(10)],
            ])
            json_bounded = [json.loads(f) for f in sent_bounded if isinstance(f, str)]
            self.assertEqual(len([m for m in json_bounded if m.get("type") == "unit.commit"]), 3)
            self.assertEqual(json_bounded[-1], {"type": "session.close"})


if __name__ == "__main__":
    unittest.main()
