#!/usr/bin/env python3
"""Optional standalone loopback-only Local Agent Bridge for PolyStrata Realtime Demo.

Exposes a tiny HTTP/JSON bridge (default: http://127.0.0.1:8787) using only the
Python 3.10+ standard library. It is not started by PolyStrata automatically and
does not modify the PolyStrata server or demo frontend.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import datetime
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse
import uuid

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
VALID_BACKENDS = ("echo", "codex", "claude")
VALID_SANDBOX_MODES = ("read-only", "workspace-write", "danger-full-access")
ALLOWED_ORIGIN_SCHEMES = frozenset({"http", "https"})

MAX_BODY_BYTES = 1024 * 1024  # 1 MiB
MAX_TASK_CHARS = 16384
MAX_LIST_LIMIT = 50
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_BACKEND = "echo"
DEFAULT_SANDBOX = "workspace-write"
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_OUTPUT_BYTES = 65536
DEFAULT_MAX_JOBS = 100


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def is_loopback_host(host: str) -> bool:
    """Return True only for exact loopback host literals."""
    return isinstance(host, str) and host.strip().lower() in LOOPBACK_HOSTS


def is_allowed_origin(origin: str) -> bool:
    """Allow only http(s) origins pointing to loopback hosts (never '*' or null)."""
    if not origin or origin != origin.strip() or origin.lower() == "null":
        return False
    parsed = urlparse(origin)
    if parsed.scheme not in ALLOWED_ORIGIN_SCHEMES:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path or parsed.params or parsed.query or parsed.fragment:
        return False
    hostname = parsed.hostname
    if not hostname or hostname.lower() not in LOOPBACK_HOSTS:
        return False
    try:
        _ = parsed.port
    except ValueError:
        return False
    return True


def truncate_output(raw: bytes | None, max_bytes: int) -> tuple[str, bool]:
    """Decode bytes as UTF-8 (lossy) and truncate strictly to max_bytes."""
    if not raw:
        return "", False
    if len(raw) > max_bytes:
        return raw[:max_bytes].decode("utf-8", errors="replace"), True
    return raw.decode("utf-8", errors="replace"), False


@dataclass(frozen=True)
class BridgeConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    backend: str = DEFAULT_BACKEND
    cwd: Path = Path(".")
    sandbox: str = DEFAULT_SANDBOX
    timeout: float = DEFAULT_TIMEOUT_S
    token: str = ""
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    max_jobs: int = DEFAULT_MAX_JOBS
    async_default: bool = True
    skip_git_repo_check: bool = False
    codex_bin: str = "codex"
    claude_bin: str = "claude"
    quiet: bool = False

    def __post_init__(self) -> None:
        host = self.host.strip()
        if not is_loopback_host(host):
            raise ValueError(
                f"Refusing to bind non-loopback host {self.host!r}; "
                "allowed hosts are 127.0.0.1, localhost, ::1."
            )
        object.__setattr__(self, "host", host)

        if not (0 <= int(self.port) <= 65535):
            raise ValueError(f"Invalid port {self.port!r}; expected 0..65535.")
        object.__setattr__(self, "port", int(self.port))

        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid backend {self.backend!r}; expected one of {', '.join(VALID_BACKENDS)}."
            )

        resolved_cwd = Path(self.cwd).expanduser().resolve()
        if not resolved_cwd.is_dir():
            raise ValueError(f"Working directory does not exist or is not a directory: {resolved_cwd}")
        object.__setattr__(self, "cwd", resolved_cwd)

        if self.sandbox not in VALID_SANDBOX_MODES:
            raise ValueError(
                f"Invalid sandbox mode {self.sandbox!r}; "
                f"expected one of {', '.join(VALID_SANDBOX_MODES)}."
            )

        timeout_val = float(self.timeout)
        if not math.isfinite(timeout_val):
            raise ValueError(f"Invalid timeout {self.timeout!r}; expected a finite number.")
        object.__setattr__(self, "timeout", max(1.0, timeout_val))

        object.__setattr__(self, "max_output_bytes", max(1, int(self.max_output_bytes)))
        object.__setattr__(self, "max_jobs", max(1, int(self.max_jobs)))


def build_command(config: BridgeConfig, task: str) -> list[str]:
    """Build a shell-free argv list for the configured subprocess backend."""
    if config.backend == "codex":
        cmd = [
            config.codex_bin,
            "exec",
            "--sandbox",
            config.sandbox,
        ]
        if config.skip_git_repo_check:
            cmd.append("--skip-git-repo-check")
        cmd.extend(["-C", str(config.cwd), task])
        return cmd
    if config.backend == "claude":
        return [config.claude_bin, "-p", task]
    raise ValueError(f"Backend {config.backend!r} does not use a subprocess command.")


class JobManager:
    """Thread-safe bounded job tracker and subprocess runner."""

    def __init__(self, config: BridgeConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._active_procs: dict[str, subprocess.Popen[bytes]] = {}
        self._closing = False

    def _evict_if_needed_locked(self) -> None:
        while len(self._jobs) >= self._config.max_jobs:
            evict_id: str | None = None
            for jid, rec in self._jobs.items():
                if rec["status"] != "running":
                    evict_id = jid
                    break
            if evict_id is None:
                evict_id = next(iter(self._jobs))
            self._jobs.pop(evict_id, None)

    def _create_job(self, task: str, call_id: str | None) -> dict[str, Any]:
        now = _utc_now_iso()
        job_id = uuid.uuid4().hex[:12]
        record: dict[str, Any] = {
            "job_id": job_id,
            "call_id": call_id,
            "backend": self._config.backend,
            "task": task,
            "status": "running",
            "created_at": now,
            "started_at": now,
            "finished_at": None,
            "duration_ms": None,
            "exit_code": None,
            "stdout": "",
            "stderr": "",
            "stdout_truncated": False,
            "stderr_truncated": False,
            "timed_out": False,
            "error": None,
        }
        with self._lock:
            self._evict_if_needed_locked()
            self._jobs[job_id] = record
            return dict(record)

    def _finish_job(
        self,
        job_id: str,
        *,
        status: str,
        duration_ms: float,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        stdout_truncated: bool = False,
        stderr_truncated: bool = False,
        timed_out: bool = False,
        error: str | None = None,
    ) -> dict[str, Any]:
        finished_at = _utc_now_iso()
        updates: dict[str, Any] = {
            "status": status,
            "finished_at": finished_at,
            "duration_ms": round(duration_ms, 2),
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "timed_out": timed_out,
            "error": error,
        }
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is not None:
                rec.update(updates)
                return dict(rec)
        return {"job_id": job_id, "backend": self._config.backend, **updates}

    def _execute(self, job_id: str, task: str) -> dict[str, Any]:
        start = time.monotonic()
        if self._config.backend == "echo":
            stdout, trunc = truncate_output(f"[echo] {task}".encode("utf-8"), self._config.max_output_bytes)
            return self._finish_job(
                job_id,
                status="completed",
                duration_ms=(time.monotonic() - start) * 1000.0,
                exit_code=0,
                stdout=stdout,
                stderr="",
                stdout_truncated=trunc,
            )

        argv = build_command(self._config, task)
        with self._lock:
            if self._closing:
                return self._finish_job(
                    job_id,
                    status="failed",
                    duration_ms=(time.monotonic() - start) * 1000.0,
                    error="Bridge server is shutting down.",
                )

        proc: subprocess.Popen[bytes] | None = None
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(self._config.cwd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
            )
        except OSError as exc:
            return self._finish_job(
                job_id,
                status="failed",
                duration_ms=(time.monotonic() - start) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )

        with self._lock:
            if self._closing:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                return self._finish_job(
                    job_id,
                    status="failed",
                    duration_ms=(time.monotonic() - start) * 1000.0,
                    error="Bridge server is shutting down.",
                )
            self._active_procs[job_id] = proc

        timed_out = False
        raw_out = b""
        raw_err = b""
        try:
            try:
                raw_out, raw_err = proc.communicate(timeout=self._config.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    proc.kill()
                except OSError:
                    pass
                raw_out, raw_err = proc.communicate()
        finally:
            with self._lock:
                self._active_procs.pop(job_id, None)

        stdout, out_trunc = truncate_output(raw_out, self._config.max_output_bytes)
        stderr, err_trunc = truncate_output(raw_err, self._config.max_output_bytes)
        duration_ms = (time.monotonic() - start) * 1000.0
        if timed_out:
            return self._finish_job(
                job_id,
                status="timed_out",
                duration_ms=duration_ms,
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=out_trunc,
                stderr_truncated=err_trunc,
                timed_out=True,
                error=f"Task timed out after {self._config.timeout:g}s.",
            )
        status = "completed" if proc.returncode == 0 else "failed"
        error = None if proc.returncode == 0 else f"Process exited with code {proc.returncode}."
        return self._finish_job(
            job_id,
            status=status,
            duration_ms=duration_ms,
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
            error=error,
        )

    def start_async(self, task: str, call_id: str | None = None) -> dict[str, Any]:
        record = self._create_job(task, call_id)
        job_id = record["job_id"]
        thread = threading.Thread(
            target=self._execute,
            args=(job_id, task),
            name=f"agent-bridge-job-{job_id}",
            daemon=True,
        )
        thread.start()
        resp: dict[str, Any] = {
            "status": "started",
            "job_id": job_id,
            "backend": self._config.backend,
            "task": task,
        }
        if call_id is not None:
            resp["call_id"] = call_id
        return resp

    def run_sync(self, task: str, call_id: str | None = None) -> dict[str, Any]:
        record = self._create_job(task, call_id)
        return self._execute(record["job_id"], task)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return dict(rec) if rec is not None else None

    def list(self, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = [dict(rec) for rec in reversed(self._jobs.values())]
        if limit is not None:
            return items[:limit]
        return items

    def shutdown(self) -> None:
        """Terminate any active child processes cleanly."""
        with self._lock:
            self._closing = True
            procs = list(self._active_procs.values())
            self._active_procs.clear()
        for proc in procs:
            if proc.poll() is not None:
                continue
            try:
                proc.terminate()
            except OSError:
                continue
        deadline = time.monotonic() + 1.0
        for proc in procs:
            if proc.poll() is not None:
                continue
            remaining = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            except OSError:
                pass


class BridgeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self.jobs = JobManager(config)
        self.address_family = socket.AF_INET6 if ":" in config.host else socket.AF_INET
        super().__init__((config.host, config.port), BridgeRequestHandler)

    def server_close(self) -> None:
        self.jobs.shutdown()
        super().server_close()


class BridgeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def bridge_server(self) -> BridgeHTTPServer:
        return self.server  # type: ignore[return-value]

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.bridge_server.config.quiet:
            return
        sys.stderr.write(f"[agent-bridge] {self.address_string()} - {fmt % args}\n")

    def _check_origin(self) -> tuple[bool, str | None]:
        origins = self.headers.get_all("Origin")
        if not origins:
            return True, None
        if len(origins) != 1:
            return False, None
        origin = origins[0]
        if is_allowed_origin(origin):
            return True, origin
        return False, None

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self, origin: str | None) -> bool:
        expected = self.bridge_server.config.token
        if not expected:
            return True
        provided: str | None = None
        x_token = self.headers.get("X-Bridge-Token")
        if x_token is not None:
            provided = x_token
        else:
            auth = self.headers.get("Authorization")
            if auth is not None:
                scheme, sep, value = auth.partition(" ")
                if sep and scheme.lower() == "bearer":
                    provided = value.strip()
        if provided is not None and hmac.compare_digest(
            provided.encode("utf-8"), expected.encode("utf-8")
        ):
            return True
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {"error": "unauthorized", "message": "Valid bridge token required."},
            origin=origin,
            extra_headers={"WWW-Authenticate": "Bearer"},
        )
        return False

    def _read_json_body(self, origin: str | None) -> dict[str, Any] | None:
        transfer_encoding = self.headers.get("Transfer-Encoding")
        if transfer_encoding:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "unsupported_transfer_encoding", "message": "Content-Length is required."},
                origin=origin,
            )
            return None
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "missing_content_length", "message": "Content-Length header is required."},
                origin=origin,
            )
            return None
        try:
            length = int(raw_len.strip())
        except ValueError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_content_length", "message": "Content-Length must be a non-negative integer."},
                origin=origin,
            )
            return None
        if length < 0:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_content_length", "message": "Content-Length must be a non-negative integer."},
                origin=origin,
            )
            return None
        if length > MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "body_too_large", "message": f"Request body exceeds {MAX_BODY_BYTES} bytes."},
                origin=origin,
            )
            return None
        raw_body = self.rfile.read(length) if length > 0 else b""
        if len(raw_body) != length:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "incomplete_body", "message": "Request body was truncated."},
                origin=origin,
            )
            return None
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_json", "message": "Request body must be valid UTF-8 JSON."},
                origin=origin,
            )
            return None
        if not isinstance(parsed, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_payload", "message": "JSON body must be an object."},
                origin=origin,
            )
            return None
        return parsed

    def do_OPTIONS(self) -> None:
        allowed, origin = self._check_origin()
        if not allowed:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_origin", "message": "Origin is not allowed."},
            )
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Bridge-Token, Authorization")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        allowed, origin = self._check_origin()
        if not allowed:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_origin", "message": "Origin is not allowed."},
            )
            return
        path = urlparse(self.path).path
        cfg = self.bridge_server.config
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "backend": cfg.backend,
                    "async_default": cfg.async_default,
                    "auth_required": bool(cfg.token),
                },
                origin=origin,
            )
            return

        if not self._check_auth(origin):
            return

        if path == "/jobs":
            self._send_json(
                HTTPStatus.OK,
                {"jobs": self.bridge_server.jobs.list()},
                origin=origin,
            )
            return

        if path.startswith("/jobs/"):
            job_id = path[len("/jobs/"):]
            if not job_id or "/" in job_id:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "job_id": job_id},
                    origin=origin,
                )
                return
            job = self.bridge_server.jobs.get(job_id)
            if job is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "job_id": job_id},
                    origin=origin,
                )
                return
            self._send_json(HTTPStatus.OK, job, origin=origin)
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "not_found", "path": path},
            origin=origin,
        )

    def do_POST(self) -> None:
        allowed, origin = self._check_origin()
        if not allowed:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_origin", "message": "Origin is not allowed."},
            )
            return
        path = urlparse(self.path).path
        if not self._check_auth(origin):
            return
        if path != "/tool":
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found", "path": path},
                origin=origin,
            )
            return

        payload = self._read_json_body(origin)
        if payload is None:
            return

        name = payload.get("name")
        arguments = payload.get("arguments")
        call_id = payload.get("call_id")
        top_sync = payload.get("sync")

        if not isinstance(name, str) or not name.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_name", "message": "'name' must be a non-empty string."},
                origin=origin,
            )
            return
        if not isinstance(arguments, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_arguments", "message": "'arguments' must be a JSON object."},
                origin=origin,
            )
            return
        if call_id is not None and not isinstance(call_id, str):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_call_id", "message": "'call_id' must be a string."},
                origin=origin,
            )
            return
        if top_sync is not None and not isinstance(top_sync, bool):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_sync", "message": "'sync' must be a boolean."},
                origin=origin,
            )
            return

        cfg = self.bridge_server.config
        jobs = self.bridge_server.jobs

        if name == "run_local_agent_task":
            task = arguments.get("task")
            if not isinstance(task, str) or not task.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "invalid_task", "message": "'arguments.task' must be a non-empty string."},
                    origin=origin,
                )
                return
            if len(task) > MAX_TASK_CHARS:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": "task_too_long",
                        "message": f"'arguments.task' exceeds {MAX_TASK_CHARS} characters.",
                    },
                    origin=origin,
                )
                return
            arg_sync = arguments.get("sync")
            if arg_sync is not None and not isinstance(arg_sync, bool):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "invalid_sync", "message": "'arguments.sync' must be a boolean."},
                    origin=origin,
                )
                return
            if arg_sync is not None:
                run_sync = arg_sync
            elif top_sync is not None:
                run_sync = top_sync
            else:
                run_sync = not cfg.async_default

            if run_sync:
                result = jobs.run_sync(task, call_id=call_id)
            else:
                result = jobs.start_async(task, call_id=call_id)
            self._send_json(HTTPStatus.OK, result, origin=origin)
            return

        if name == "get_agent_task_status":
            raw_id = arguments.get("job_id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                raw_id = arguments.get("task_id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": "invalid_job_id",
                        "message": "'arguments.job_id' (or 'task_id') must be a non-empty string.",
                    },
                    origin=origin,
                )
                return
            job_id = raw_id.strip()
            job = jobs.get(job_id)
            if job is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"status": "not_found", "job_id": job_id},
                    origin=origin,
                )
                return
            self._send_json(HTTPStatus.OK, job, origin=origin)
            return

        if name == "list_agent_tasks":
            raw_limit = arguments.get("limit")
            if raw_limit is None:
                limit = MAX_LIST_LIMIT
            elif isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "invalid_limit", "message": "'arguments.limit' must be an integer."},
                    origin=origin,
                )
                return
            else:
                limit = max(1, min(MAX_LIST_LIMIT, raw_limit))
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "jobs": jobs.list(limit=limit)},
                origin=origin,
            )
            return

        self._send_json(
            HTTPStatus.BAD_REQUEST,
            {"error": "unknown_tool", "name": name},
            origin=origin,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optional standalone loopback-only Local Agent Bridge for PolyStrata Realtime Demo."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Loopback bind host (127.0.0.1, localhost, ::1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port to listen on (0 for ephemeral).")
    parser.add_argument("--backend", choices=VALID_BACKENDS, default=DEFAULT_BACKEND, help="Execution backend.")
    parser.add_argument("--cwd", default=".", help="Working directory for agent tasks.")
    parser.add_argument(
        "--sandbox",
        default=DEFAULT_SANDBOX,
        help=f"Codex sandbox mode ({', '.join(VALID_SANDBOX_MODES)}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="Per-task timeout in seconds (clamped >= 1.0).",
    )
    parser.add_argument(
        "--token",
        default="",
        help="Optional shared secret required via X-Bridge-Token or Authorization: Bearer.",
    )
    parser.add_argument(
        "--max-output-bytes",
        type=int,
        default=DEFAULT_MAX_OUTPUT_BYTES,
        help="Maximum stdout/stderr bytes retained per job.",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=DEFAULT_MAX_JOBS,
        help="Maximum number of retained jobs (evicts oldest completed first).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--async-default",
        dest="async_default",
        action="store_true",
        default=True,
        help="Start run_local_agent_task in the background and return immediately (default).",
    )
    mode_group.add_argument(
        "--sync-default",
        dest="async_default",
        action="store_false",
        help="Run run_local_agent_task synchronously by default.",
    )
    parser.add_argument(
        "--skip-git-repo-check",
        action="store_true",
        default=False,
        help="Pass --skip-git-repo-check to 'codex exec' (allows non-Git working directories).",
    )
    parser.add_argument("--codex-bin", default="codex", help="Path or command name for codex CLI.")
    parser.add_argument("--claude-bin", default="claude", help="Path or command name for claude CLI.")
    return parser


def create_server(config: BridgeConfig) -> BridgeHTTPServer:
    return BridgeHTTPServer(config)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = BridgeConfig(
            host=args.host,
            port=args.port,
            backend=args.backend,
            cwd=Path(args.cwd),
            sandbox=args.sandbox,
            timeout=args.timeout,
            token=args.token,
            max_output_bytes=args.max_output_bytes,
            max_jobs=args.max_jobs,
            async_default=args.async_default,
            skip_git_repo_check=args.skip_git_repo_check,
            codex_bin=args.codex_bin,
            claude_bin=args.claude_bin,
        )
        server = create_server(config)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    def _handle_signal(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except ValueError:
            pass

    host, port = server.server_address[:2]
    url_host = f"[{host}]" if ":" in host else host
    print(
        f"PolyStrata Local Agent Bridge listening on http://{url_host}:{port} "
        f"(backend={config.backend}, async_default={config.async_default}, "
        f"auth_required={bool(config.token)}, cwd={config.cwd})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
