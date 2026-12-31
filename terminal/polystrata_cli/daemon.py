"""Cross-platform background server (`-d` / `--daemon`) lifecycle manager for PolyStrata."""
from __future__ import annotations

import argparse
import contextlib
import errno
import http.client
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from strata_control import atomic, paths, private_files, procs
from strata_control.childenv import (
    CREATE_BREAKAWAY_FROM_JOB,
    CREATE_NEW_PROCESS_GROUP,
    windows_no_window_kwargs,
)

from . import user_dirs
from .probe import _NoCrossHostRedirectHandler, has_effective_api_key

SCHEMA = 1
_PORT_RECORD_RE = re.compile(r"^port-(\d+)\.json$")
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoCrossHostRedirectHandler())
_VALID_SERVICES = frozenset({"strata", "polystrata"})
_MAX_HEALTH_BYTES = 65536
_MAX_TAIL_BYTES = 512 * 1024


class DaemonError(Exception):
    """Structured error raised during background daemon lifecycle management."""

    def __init__(self, message: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code


def _is_windows() -> bool:
    return os.name == "nt" or sys.platform == "win32"


def _validate_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise DaemonError(f"--port must be between 1 and 65535 (got {port})", exit_code=2)
    return port


def _probe_host_for(host: str) -> str:
    cleaned = (host or "").strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if cleaned in ("", "0.0.0.0"):
        return "127.0.0.1"
    if cleaned == "::":
        return "::1"
    return cleaned


def _format_url_host(host: str) -> str:
    cleaned = (host or "").strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return cleaned
    if ":" in cleaned:
        return f"[{cleaned}]"
    return cleaned or "127.0.0.1"


def daemon_dir(env: Mapping[str, str] | None = None, *, create: bool = False) -> Path:
    """Return the owner-private directory storing background server records and logs."""
    env_map = os.environ if env is None else env
    override = (env_map.get("POLYSTRATA_STATE_DIR") or "").strip()
    base = Path(override).expanduser() if override else paths.state_base(environ=env)
    d = base / "daemons"
    if create:
        try:
            private_files.private_mkdir(d, parents=True, exist_ok=True)
        except OSError as exc:
            raise DaemonError(f"cannot create daemon state directory {d}: {exc}", exit_code=5) from exc
        if os.name == "nt":
            try:
                private_files.restrict_to_current_user(d, directory=True)
            except OSError:
                pass
    return d


def daemon_record_path(port: int, env: Mapping[str, str] | None = None) -> Path:
    """Return the JSON metadata record path for a background server on *port*."""
    return daemon_dir(env, create=False) / f"port-{int(port)}.json"


def ephemeral_config_path(port: int, env: Mapping[str, str] | None = None) -> Path:
    """Return the persistent ephemeral config path for a direct-GGUF daemon on *port*."""
    return daemon_dir(env, create=False) / f"port-{int(port)}.config.json"


def daemon_log_path(port: int, env: Mapping[str, str] | None = None) -> Path:
    """Return the log file path for a background server on *port*."""
    return daemon_dir(env, create=False) / f"port-{int(port)}.log"


def _write_private_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = text.encode("utf-8")
    try:
        try:
            if os.name != "nt":
                fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    try:
                        os.fchmod(fd, 0o600)
                    except OSError:
                        pass
                    fh = os.fdopen(fd, "wb")
                except BaseException:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    raise
                with fh:
                    fh.write(data)
            else:
                tmp.write_bytes(data)
                try:
                    private_files.restrict_to_current_user(tmp, directory=False)
                except OSError:
                    pass
            atomic.replace(tmp, path)
        except OSError as exc:
            raise DaemonError(f"cannot write daemon file {path}: {exc}", exit_code=5) from exc
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


@contextlib.contextmanager
def _port_start_lock(port: int, env: Mapping[str, str] | None = None) -> Iterator[None]:
    """Acquire a non-blocking exclusive per-port lock across concurrent CLI starts."""
    d_dir = daemon_dir(env, create=True)
    lock_path = d_dir / f"port-{int(port)}.lock"
    try:
        if os.name != "nt":
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
        else:
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT)
            try:
                private_files.restrict_to_current_user(lock_path, directory=False)
            except OSError:
                pass
    except OSError as exc:
        raise DaemonError(f"cannot open daemon lock file {lock_path}: {exc}", exit_code=5) from exc

    locked = False
    try:
        if os.name != "nt":
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN)):
                    raise DaemonError(
                        f"another PolyStrata start is already in progress on port {port}",
                        exit_code=2,
                    ) from exc
                raise DaemonError(f"failed to lock daemon file {lock_path}: {exc}", exit_code=5) from exc
        else:
            import msvcrt

            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\x00")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError as exc:
                raise DaemonError(
                    f"another PolyStrata start is already in progress on port {port}",
                    exit_code=2,
                ) from exc
        yield
    finally:
        if locked:
            try:
                if os.name != "nt":
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
                else:
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def write_ephemeral_config(
    port: int,
    config: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Atomically persist a direct-GGUF daemon config with mode 0600 and never an API key."""
    _validate_port(port)
    daemon_dir(env, create=True)
    clean = {k: v for k, v in config.items() if k != "api_key"}
    target = ephemeral_config_path(port, env=env)
    _write_private_text_atomic(target, json.dumps(clean, indent=1))
    return target


def _is_inside_dir(path: Path, directory: Path) -> bool:
    try:
        if os.path.islink(path):
            return False
        resolved_dir = directory.resolve()
        resolved_path = path.resolve()
        return resolved_dir in resolved_path.parents
    except OSError:
        return False


def _remove_record_files(
    port: int,
    record: Mapping[str, Any] | None,
    env: Mapping[str, str] | None,
    *,
    skip_ephemeral_path: Path | None = None,
    expected_pid: int | None = None,
    expected_token: str | None = None,
) -> None:
    d_dir = daemon_dir(env, create=False)
    rec_path = daemon_record_path(port, env=env)
    if expected_pid is not None or expected_token is not None:
        current = load_record(rec_path)
        if current is not None:
            if expected_pid is not None and current.get("pid") != expected_pid:
                return
            if expected_token is not None and current.get("token") != expected_token:
                return
    try:
        rec_path.unlink(missing_ok=True)
    except OSError:
        pass
    raw_eph = record.get("ephemeral_config_path") if isinstance(record, Mapping) else None
    if isinstance(raw_eph, str) and raw_eph.strip():
        eph = Path(raw_eph)
        if skip_ephemeral_path is not None and user_dirs.path_dedup_key(eph) == user_dirs.path_dedup_key(
            skip_ephemeral_path
        ):
            return
        if _is_inside_dir(eph, d_dir):
            try:
                eph.unlink(missing_ok=True)
            except OSError:
                pass


def load_record(path: Path) -> dict[str, Any] | None:
    """Load and validate a daemon record JSON file; return None if missing or malformed."""
    try:
        if path.stat().st_size > 64 * 1024:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    pid = data.get("pid")
    port = data.get("port")
    cmd = data.get("cmd")
    ok = (
        data.get("schema") == SCHEMA
        and type(pid) is int
        and pid > 0
        and isinstance(data.get("token"), str)
        and isinstance(cmd, list)
        and all(isinstance(part, str) for part in cmd)
        and type(port) is int
        and 1 <= port <= 65535
        and isinstance(data.get("host"), str)
        and isinstance(data.get("model"), str)
    )
    return data if ok else None


def list_records(env: Mapping[str, str] | None = None) -> list[tuple[Path, dict[str, Any]]]:
    """Read-only scan of all valid `port-*.json` daemon records sorted by port."""
    d_dir = daemon_dir(env, create=False)
    if not d_dir.is_dir():
        return []
    items: list[tuple[int, Path, dict[str, Any]]] = []
    try:
        entries = list(d_dir.iterdir())
    except OSError:
        return []
    for p in entries:
        m = _PORT_RECORD_RE.match(p.name)
        if not m:
            continue
        file_port = int(m.group(1))
        rec = load_record(p)
        if rec is None or rec["port"] != file_port:
            continue
        items.append((file_port, p, rec))
    items.sort(key=lambda item: item[0])
    return [(p, rec) for _, p, rec in items]


def is_record_alive(
    record: Mapping[str, Any] | None,
    *,
    is_same_fn: Callable[[int, str, Any], bool] = procs.is_same,
) -> bool:
    """Return True only when the recorded `(pid, token, cmd)` still identifies the same live process."""
    if not isinstance(record, Mapping):
        return False
    pid = record.get("pid")
    token = record.get("token")
    cmd = record.get("cmd")
    if type(pid) is not int or pid <= 0:
        return False
    if not isinstance(token, str) or not token:
        return False
    if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
        return False
    return bool(is_same_fn(pid, token, cmd))


def probe_health(
    host: str,
    port: int,
    *,
    timeout: float = 2.0,
) -> tuple[int, dict[str, Any]]:
    """Probe `GET http://{probe_host}:{port}/health` without sending credentials, bypassing proxies.

    Returns ``(status_code, json_dict)``, ``(0, {})`` when unreachable, or ``(-1, {})`` when a
    TCP listener responded with invalid/non-HTTP bytes.
    """
    probe_host = _probe_host_for(host)
    url = f"http://{_format_url_host(probe_host)}:{int(port)}/health"
    headers = {"Accept": "application/json", "User-Agent": "PolyStrata-CLI"}
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with _DIRECT_OPENER.open(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            body = resp.read(_MAX_HEALTH_BYTES)
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        try:
            body = exc.read(_MAX_HEALTH_BYTES)
        except OSError:
            body = b""
    except (http.client.HTTPException, UnicodeError):
        return -1, {}
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (http.client.HTTPException, UnicodeError)):
            return -1, {}
        return 0, {}
    except (TimeoutError, socket.timeout, ConnectionError, OSError):
        return 0, {}

    if not body:
        return status, {}
    try:
        parsed = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return status, {}
    return status, parsed if isinstance(parsed, dict) else {}


def _tail_log(log_path: Path, *, lines: int = 20, max_bytes: int = _MAX_TAIL_BYTES) -> str:
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    tail = raw.splitlines()[-lines:]
    return "\n".join(tail)


def check_port_available(
    port: int,
    host: str,
    *,
    env: Mapping[str, str] | None = None,
    is_same_fn: Callable[[int, str, Any], bool] = procs.is_same,
    health_fn: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    skip_ephemeral_path: Path | None = None,
) -> None:
    """Verify no live daemon or other server occupies *port*; prune stale daemon records."""
    _validate_port(port)
    rec_path = daemon_record_path(port, env=env)
    if rec_path.exists():
        existing = load_record(rec_path)
        if existing is not None and existing["port"] == port and is_record_alive(existing, is_same_fn=is_same_fn):
            raise DaemonError(
                f"PolyStrata daemon already running on port {port} "
                f"(pid {existing['pid']}, model {existing['model']}); "
                f"stop it first with `polystrata stop --port {port}`",
                exit_code=2,
            )
        safe_rec = existing if (existing is not None and existing["port"] == port) else None
        _remove_record_files(port, safe_rec, env, skip_ephemeral_path=skip_ephemeral_path)

    probe_host = _probe_host_for(host)
    health = probe_health if health_fn is None else health_fn
    code, _body = health(probe_host, port, timeout=1.0)
    if code == -1:
        raise DaemonError(
            f"port {port} is already in use by a non-HTTP listener; pass --port N",
            exit_code=2,
        )
    if code != 0:
        raise DaemonError(
            f"port {port} is already in use; pass --port N or stop the existing server",
            exit_code=2,
        )


def _spawn_detached(
    cmd_list: list[str],
    *,
    child_env: Mapping[str, str],
    cwd: Path,
    log_fh: Any,
    popen_fn: Callable[..., Any] | None = None,
) -> Any:
    """Spawn a detached child that outlives the CLI without flashing a Windows console window."""
    base_kw: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_fh,
        "stderr": subprocess.STDOUT,
        "close_fds": True,
        "env": dict(child_env),
        "cwd": str(cwd),
    }
    if popen_fn is not None:
        if _is_windows():
            try:
                return popen_fn(
                    cmd_list,
                    **base_kw,
                    **windows_no_window_kwargs(CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB),
                )
            except OSError:
                return popen_fn(
                    cmd_list,
                    **base_kw,
                    **windows_no_window_kwargs(CREATE_NEW_PROCESS_GROUP),
                )
        return popen_fn(cmd_list, start_new_session=True, **base_kw)

    if _is_windows():
        try:
            return subprocess.Popen(
                cmd_list,
                **base_kw,
                **windows_no_window_kwargs(CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB),
            )
        except OSError:
            return subprocess.Popen(
                cmd_list,
                **base_kw,
                **windows_no_window_kwargs(CREATE_NEW_PROCESS_GROUP),
            )
    return subprocess.Popen(cmd_list, start_new_session=True, **base_kw, **windows_no_window_kwargs())


def _stop_half_started(
    proc: Any,
    record: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None,
    custom_popen: bool,
    is_same_fn: Callable[[int, str, Any], bool],
    start_token_fn: Callable[[int], str | None],
    end_one_fn: Callable[..., str] | None,
) -> None:
    port = int(record["port"])
    pid = int(record["pid"])
    token = str(record.get("token") or "")
    outcome = "ended"
    poll_fn = getattr(proc, "poll", None)
    still_running = (not callable(poll_fn)) or (poll_fn() is None)
    if still_running:
        if end_one_fn is not None:
            outcome = stop_daemon_record(
                record,
                env=env,
                is_same_fn=is_same_fn,
                start_token_fn=start_token_fn,
                end_one_fn=end_one_fn,
            )
        elif custom_popen:
            term_fn = getattr(proc, "terminate", None)
            if callable(term_fn):
                try:
                    term_fn()
                except OSError:
                    pass
        else:
            if is_record_alive(record, is_same_fn=is_same_fn):
                outcome = stop_daemon_record(
                    record,
                    env=env,
                    is_same_fn=is_same_fn,
                    start_token_fn=start_token_fn,
                )
            if outcome != "stuck" and callable(poll_fn) and poll_fn() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
    if outcome != "stuck":
        _remove_record_files(port, record, env, expected_pid=pid, expected_token=token)


def start_daemon(
    cmd: Sequence[str],
    child_env: Mapping[str, str],
    cwd: Path,
    host: str,
    port: int,
    model: str,
    mode: str,
    config_path: Path,
    ephemeral_config_path: Path | None = None,
    api_key: str = "",
    timeout: float = 300.0,
    env: Mapping[str, str] | None = None,
    stderr: Any = None,
    *,
    ephemeral_config: Mapping[str, Any] | None = None,
    accept_lazy: bool = False,
    popen_fn: Callable[..., Any] | None = None,
    health_fn: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    start_token_fn: Callable[[int], str | None] = procs.start_token,
    command_line_fn: Callable[[int], list[str] | None] = procs.command_line,
    is_same_fn: Callable[[int, str, Any], bool] = procs.is_same,
    end_one_fn: Callable[..., str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Launch a detached PolyStrata server, record its OS-observed identity, and wait until ready."""
    _validate_port(port)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise DaemonError(f"--timeout must be a positive number (got {timeout})", exit_code=2)

    err_stream = sys.stderr if stderr is None else stderr
    probe_host = _probe_host_for(host)
    health = probe_health if health_fn is None else health_fn

    with _port_start_lock(port, env):
        # 1 & 2. Check existing record and live port listener inside exclusive lock.
        check_port_available(
            port,
            host,
            env=env,
            is_same_fn=is_same_fn,
            health_fn=health,
            skip_ephemeral_path=ephemeral_config_path if ephemeral_config is None else None,
        )

        # Persist direct-GGUF ephemeral config inside the lock only after port availability passes.
        if ephemeral_config is not None:
            written_eph = write_ephemeral_config(port, ephemeral_config, env=env)
            ephemeral_config_path = written_eph
            config_path = written_eph

        # 3. Open private log file (mode 0600 on POSIX).
        daemon_dir(env, create=True)
        log_path = daemon_log_path(port, env=env)
        try:
            if os.name != "nt":
                fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    try:
                        os.fchmod(fd, 0o600)
                    except OSError:
                        pass
                    log_fh = os.fdopen(fd, "wb")
                except BaseException:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    raise
            else:
                log_fh = open(log_path, "wb")
                try:
                    private_files.restrict_to_current_user(log_path, directory=False)
                except OSError:
                    pass
        except OSError as exc:
            _remove_record_files(
                port,
                {"ephemeral_config_path": str(ephemeral_config_path) if ephemeral_config_path is not None else None},
                env,
            )
            raise DaemonError(f"cannot open daemon log file {log_path}: {exc}", exit_code=5) from exc

        # 4. Spawn detached child (never winjob.start_contained so the daemon outlives the CLI).
        cmd_list = [str(x) for x in cmd]
        try:
            try:
                proc = _spawn_detached(
                    cmd_list,
                    child_env=child_env,
                    cwd=cwd,
                    log_fh=log_fh,
                    popen_fn=popen_fn,
                )
            except OSError as exc:
                _remove_record_files(
                    port,
                    {"ephemeral_config_path": str(ephemeral_config_path) if ephemeral_config_path is not None else None},
                    env,
                )
                raise DaemonError(f"failed to start PolyStrata server: {exc}", exit_code=5) from exc
        finally:
            try:
                log_fh.close()
            except OSError:
                pass

        # 5. Capture PID, start token, and OS-observed cmd; atomically persist record (never any API key!).
        pid = int(proc.pid)
        token = start_token_fn(pid) or ""
        observed_cmd_raw = command_line_fn(pid)
        observed_cmd = list(observed_cmd_raw) if observed_cmd_raw else cmd_list
        record: dict[str, Any] = {
            "schema": SCHEMA,
            "pid": pid,
            "token": token,
            "cmd": observed_cmd,
            "host": host,
            "port": int(port),
            "model": model,
            "mode": mode,
            "config_path": str(config_path),
            "ephemeral_config_path": str(ephemeral_config_path) if ephemeral_config_path is not None else None,
            "log_path": str(log_path),
            "api_key_configured": has_effective_api_key(api_key),
            "lazy_load": bool(accept_lazy),
            "started_at": time.time(),
        }
        rec_path = daemon_record_path(port, env=env)
        _write_private_text_atomic(rec_path, json.dumps(record, indent=1))

        # 6. Poll until /health verifies PolyStrata service and reports ready, process exits, or timeout expires.
        start_mono = monotonic_fn()
        next_progress = start_mono + 5.0
        url_host = _format_url_host(probe_host)

        try:
            while True:
                if proc.poll() is not None:
                    _remove_record_files(port, record, env, expected_pid=pid, expected_token=token)
                    tail = _tail_log(log_path, lines=20)
                    suffix = f"\n{tail}" if tail else ""
                    raise DaemonError(
                        f"PolyStrata server exited before ready (exit code {proc.returncode}). Log: {log_path}{suffix}",
                        exit_code=5,
                    )

                code, body = health(probe_host, port, timeout=2.0)
                service_ok = (
                    code == 200
                    and isinstance(body, dict)
                    and str(body.get("service") or "").strip().lower() in _VALID_SERVICES
                )
                ready = service_ok and (
                    bool(body.get("loaded"))
                    or (accept_lazy and str(body.get("status") or "").strip().lower() == "ok")
                )
                if ready:
                    # Refresh OS-observed cmd & token after any wrapper execve() completes.
                    live_cmd = command_line_fn(pid)
                    if live_cmd:
                        record["cmd"] = list(live_cmd)
                    live_token = start_token_fn(pid)
                    if live_token:
                        record["token"] = live_token
                    body_model = body.get("model")
                    if isinstance(body_model, str) and body_model.strip():
                        record["model"] = body_model.strip()
                    _write_private_text_atomic(rec_path, json.dumps(record, indent=1))
                    return record

                now = monotonic_fn()
                elapsed = now - start_mono
                if elapsed >= timeout:
                    _stop_half_started(
                        proc,
                        record,
                        env=env,
                        custom_popen=(popen_fn is not None),
                        is_same_fn=is_same_fn,
                        start_token_fn=start_token_fn,
                        end_one_fn=end_one_fn,
                    )
                    tail = _tail_log(log_path, lines=20)
                    suffix = f"\n{tail}" if tail else ""
                    raise DaemonError(
                        f"timed out after {int(timeout)}s waiting for {model} on port {port}. Log: {log_path}{suffix}",
                        exit_code=5,
                    )

                if now >= next_progress:
                    err_stream.write(
                        f"Waiting for {model} on http://{url_host}:{port} ({int(elapsed)}s)... (log: {log_path})\n"
                    )
                    flush_fn = getattr(err_stream, "flush", None)
                    if callable(flush_fn):
                        flush_fn()
                    while next_progress <= now:
                        next_progress += 5.0

                sleep_fn(0.5)
        except KeyboardInterrupt:
            _stop_half_started(
                proc,
                record,
                env=env,
                custom_popen=(popen_fn is not None),
                is_same_fn=is_same_fn,
                start_token_fn=start_token_fn,
                end_one_fn=end_one_fn,
            )
            raise


def stop_daemon_record(
    record: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
    is_same_fn: Callable[[int, str, Any], bool] = procs.is_same,
    start_token_fn: Callable[[int], str | None] = procs.start_token,
    end_one_fn: Callable[..., str] | None = None,
    run_cmd_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    windows: bool | None = None,
) -> str:
    """Safely terminate a verified daemon record and clean up its private files."""
    port = int(record["port"])
    pid = int(record["pid"])
    token = str(record.get("token") or "")
    if not is_record_alive(record, is_same_fn=is_same_fn):
        _remove_record_files(port, record, env, expected_pid=pid, expected_token=token)
        return "gone"

    cmd = list(record["cmd"])
    is_win = _is_windows() if windows is None else bool(windows)

    if end_one_fn is not None:
        outcome = str(end_one_fn(dict(record), grace=15.0, settle=10.0))
    elif not is_win:
        outcome = procs.end_one(dict(record), grace=15.0, settle=10.0)
    else:
        if not is_same_fn(pid, token, cmd):
            _remove_record_files(port, record, env, expected_pid=pid, expected_token=token)
            return "gone"
        try:
            if run_cmd_fn is not None:
                run_cmd_fn(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, **windows_no_window_kwargs())
            else:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    **windows_no_window_kwargs(),
                )
        except OSError:
            pass
        deadline = monotonic_fn() + 10.0
        while monotonic_fn() < deadline and start_token_fn(pid) == token:
            sleep_fn(0.1)
        outcome = "stuck" if start_token_fn(pid) == token else "ended"

    if outcome != "stuck":
        _remove_record_files(port, record, env, expected_pid=pid, expected_token=token)
    return outcome


def _build_stop_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="polystrata stop",
        description="Stop one or all background PolyStrata servers started with -d / --daemon.",
    )
    ap.add_argument("--port", type=int, default=None, help="Stop only the background server on PORT (1-65535)")
    ap.add_argument("--all", dest="stop_all", action="store_true", help="Stop all running background servers")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    return ap


def run_stop_cli(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    stdout: Any = None,
    stderr: Any = None,
    is_same_fn: Callable[[int, str, Any], bool] = procs.is_same,
    start_token_fn: Callable[[int], str | None] = procs.start_token,
    end_one_fn: Callable[..., str] | None = None,
    run_cmd_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    windows: bool | None = None,
) -> int:
    """CLI entrypoint for `polystrata stop`."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    env_map = dict(os.environ if env is None else env)

    ap = _build_stop_parser()
    if any(tok in ("-h", "--help") for tok in argv):
        out_stream.write(ap.format_help())
        return 0

    try:
        args = ap.parse_args(list(argv))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.port is not None and args.stop_all:
        err_stream.write("polystrata stop: pass either --port N or --all, not both\n")
        return 2
    if args.port is not None:
        try:
            _validate_port(args.port)
        except DaemonError as exc:
            err_stream.write(f"polystrata stop: {exc.message}\n")
            return exc.exit_code

    # Prune stale/mismatched records quietly and gather live verified daemons.
    d_dir = daemon_dir(env_map, create=False)
    live: list[dict[str, Any]] = []
    if d_dir.is_dir():
        try:
            entries = sorted(d_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []
        parsed_entries: list[tuple[int, Path, dict[str, Any] | None]] = []
        for p in entries:
            m = _PORT_RECORD_RE.match(p.name)
            if not m:
                continue
            parsed_entries.append((int(m.group(1)), p, load_record(p)))
        parsed_entries.sort(key=lambda item: item[0])
        for rec_port, _path, rec in parsed_entries:
            if rec is None or rec["port"] != rec_port:
                _remove_record_files(rec_port, None, env_map)
                continue
            if not is_record_alive(rec, is_same_fn=is_same_fn):
                _remove_record_files(rec_port, rec, env_map, expected_pid=rec["pid"], expected_token=rec["token"])
                continue
            live.append(rec)

    if args.port is not None:
        targets = [r for r in live if r["port"] == args.port]
        if not targets:
            msg = f"No running PolyStrata background server found on port {args.port}."
            if args.json:
                out_stream.write(json.dumps({"stopped": [], "stuck": [], "message": msg}, indent=2) + "\n")
            else:
                out_stream.write(msg + "\n")
            return 0
    elif args.stop_all:
        targets = list(live)
        if not targets:
            msg = "No running PolyStrata background server found."
            if args.json:
                out_stream.write(json.dumps({"stopped": [], "stuck": [], "message": msg}, indent=2) + "\n")
            else:
                out_stream.write(msg + "\n")
            return 0
    else:
        if not live:
            msg = "No running PolyStrata background server found."
            if args.json:
                out_stream.write(json.dumps({"stopped": [], "stuck": [], "message": msg}, indent=2) + "\n")
            else:
                out_stream.write(msg + "\n")
            return 0
        if len(live) > 1:
            if args.json:
                payload = {
                    "error": "multiple background servers running; pass --port N or --all",
                    "running": [
                        {"port": r["port"], "pid": r["pid"], "model": r["model"], "host": r["host"]}
                        for r in live
                    ],
                }
                out_stream.write(json.dumps(payload, indent=2) + "\n")
            else:
                err_stream.write("polystrata stop: multiple background servers are running:\n")
                for r in live:
                    err_stream.write(f"  port {r['port']}  pid {r['pid']}  model {r['model']}\n")
                err_stream.write("Specify `--port N` or `--all`.\n")
            return 2
        targets = [live[0]]

    stopped: list[dict[str, Any]] = []
    stuck: list[dict[str, Any]] = []
    for rec in targets:
        outcome = stop_daemon_record(
            rec,
            env=env_map,
            is_same_fn=is_same_fn,
            start_token_fn=start_token_fn,
            end_one_fn=end_one_fn,
            run_cmd_fn=run_cmd_fn,
            sleep_fn=sleep_fn,
            monotonic_fn=monotonic_fn,
            windows=windows,
        )
        summary = {"port": rec["port"], "pid": rec["pid"], "model": rec["model"], "outcome": outcome}
        if outcome == "stuck":
            stuck.append(summary)
        else:
            stopped.append(summary)

    if args.json:
        out_stream.write(json.dumps({"stopped": stopped, "stuck": stuck}, indent=2) + "\n")
    else:
        for item in stopped:
            out_stream.write(
                f"Stopped PolyStrata daemon on port {item['port']} (pid {item['pid']}, model {item['model']}).\n"
            )
        for item in stuck:
            err_stream.write(
                f"polystrata stop: daemon on port {item['port']} (pid {item['pid']}) did not exit cleanly (stuck)\n"
            )
    return 1 if stuck else 0


def _build_status_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="polystrata status",
        description="Show running PolyStrata background and local foreground servers (read-only).",
    )
    ap.add_argument("--port", type=int, default=None, help="Check only PORT (1-65535)")
    ap.add_argument("--api-key", default=None, help="Unused for /health probe; accepted for CLI compatibility")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    return ap


def run_status_cli(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    stdout: Any = None,
    stderr: Any = None,
    is_same_fn: Callable[[int, str, Any], bool] = procs.is_same,
    health_fn: Callable[..., tuple[int, dict[str, Any]]] | None = None,
) -> int:
    """Read-only CLI entrypoint for `polystrata status` (never deletes or mutates files)."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    env_map = dict(os.environ if env is None else env)

    ap = _build_status_parser()
    if any(tok in ("-h", "--help") for tok in argv):
        out_stream.write(ap.format_help())
        return 0

    try:
        args = ap.parse_args(list(argv))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.port is not None:
        try:
            _validate_port(args.port)
        except DaemonError as exc:
            err_stream.write(f"polystrata status: {exc.message}\n")
            return exc.exit_code

    health = probe_health if health_fn is None else health_fn

    servers: list[dict[str, Any]] = []
    matched_ports: set[int] = set()
    for _path, rec in list_records(env=env_map):
        if args.port is not None and rec["port"] != args.port:
            continue
        if not is_record_alive(rec, is_same_fn=is_same_fn):
            continue
        probe_host = _probe_host_for(rec["host"])
        code, body = health(probe_host, rec["port"], timeout=2.0)
        body_model = body.get("model") if isinstance(body, dict) else None
        model_name = body_model.strip() if isinstance(body_model, str) and body_model.strip() else rec["model"]
        is_lazy = bool(rec.get("lazy_load"))
        loaded = bool(code == 200 and isinstance(body, dict) and body.get("loaded"))
        lazy_ready = bool(
            is_lazy
            and code == 200
            and isinstance(body, dict)
            and str(body.get("status") or "").strip().lower() == "ok"
            and not loaded
        )
        ready = loaded or lazy_ready
        servers.append(
            {
                "mode": str(rec.get("mode") or "installed"),
                "managed": True,
                "pid": rec["pid"],
                "host": rec["host"],
                "port": rec["port"],
                "url": f"http://{_format_url_host(probe_host)}:{rec['port']}",
                "model": model_name,
                "loaded": loaded,
                "lazy_load": is_lazy,
                "ready": ready,
                "health_status": code,
                "log_path": rec.get("log_path"),
                "api_key_configured": bool(rec.get("api_key_configured")),
                "started_at": rec.get("started_at"),
            }
        )
        matched_ports.add(rec["port"])

    target_port = args.port if args.port is not None else 8080
    if target_port not in matched_ports:
        code, body = health("127.0.0.1", target_port, timeout=2.0)
        if (
            code == 200
            and isinstance(body, dict)
            and str(body.get("service") or "").strip().lower() in _VALID_SERVICES
        ):
            fg_loaded = bool(body.get("loaded"))
            fg_ready = fg_loaded or str(body.get("status") or "").strip().lower() == "ok"
            servers.append(
                {
                    "mode": "foreground",
                    "managed": False,
                    "pid": None,
                    "host": "127.0.0.1",
                    "port": target_port,
                    "url": f"http://127.0.0.1:{target_port}",
                    "model": str(body.get("model") or ""),
                    "loaded": fg_loaded,
                    "lazy_load": False,
                    "ready": fg_ready,
                    "health_status": code,
                    "log_path": None,
                    "api_key_configured": bool(body.get("api_key")),
                    "started_at": None,
                }
            )

    if args.json:
        out_stream.write(json.dumps({"running": bool(servers), "servers": servers}, indent=2) + "\n")
    elif not servers:
        out_stream.write("No running PolyStrata server found.\n")
    else:
        for srv in servers:
            if srv["loaded"]:
                state = "ready"
            elif srv.get("lazy_load") and srv.get("ready"):
                state = "ready (lazy)"
            else:
                state = "starting"
            pid_txt = f"  pid={srv['pid']}" if srv["pid"] is not None else ""
            out_stream.write(
                f"PolyStrata ({srv['mode']}, {state}): {srv['url']}  model={srv['model'] or '(none)'}{pid_txt}\n"
            )
            if srv.get("log_path"):
                out_stream.write(f"  log: {srv['log_path']}\n")
    return 0 if servers else 1
