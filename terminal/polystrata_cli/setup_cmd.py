"""`polystrata setup` subcommand wrapper around `terminal/setup.py`."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from serve import models as registry
from serve.server_parts.http_api import explicit_no_key
from strata_control.childenv import windows_passthrough_kwargs

from . import daemon, serve_cmd, user_dirs
from .probe import has_effective_api_key, is_loopback_host

ROOT = Path(__file__).resolve().parents[1]

_HELP_TEXT = """\
usage: polystrata setup [options]

Download a model, prepare its configuration, and optionally start the server.
All additional options are forwarded to terminal/setup.py.

Common options:
  --family NAME         Model family (for example: qwen4, qwen4-gsq, qwen36, gemma4, minicpmo, muse)
  --model NAME          Model quantization/size from the chosen family
  --yes                 Accept recommended defaults without prompting
  --gguf-dir DIR        Use existing local GGUF files in DIR
  --models-dir DIR      Directory where downloaded GGUF files are stored
  --data-dir DIR        Base data directory for models, packs, and drafts
  --context N           Context window length in tokens
  --vision MODE         Image support: yes, no, gpu, or cpu
  -d, --daemon          Configure the model and start the server in the background
  --no-start            Install and configure without starting the server
  --check               Check hardware/environment compatibility only
  --host HOST           Listen address (default: 127.0.0.1; non-loopback requires an API key)
  --port PORT           Server port (1-65535)
  --api-key KEY         API key (or set POLYSTRATA_API_KEY / STRATA_API_KEY)
  -h, --help            Show this help message and exit
"""


def _extract_flag_values(args: Sequence[str], flag: str) -> tuple[bool, list[str], str | None]:
    """Return (present, values, error) for a value-taking flag before `--`."""
    present = False
    values: list[str] = []
    prefix = flag + "="
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok == flag:
            present = True
            if i + 1 >= len(args):
                return True, values, f"{flag} requires a value"
            values.append(args[i + 1])
            i += 2
            continue
        if tok.startswith(prefix):
            present = True
            values.append(tok[len(prefix):])
        i += 1
    return present, values, None


def _has_flag(args: Sequence[str], flags: tuple[str, ...]) -> bool:
    for tok in args:
        if tok == "--":
            return False
        if tok in flags:
            return True
    return False


def _has_effective_api_key(value: Any) -> bool:
    return has_effective_api_key(value)


def _strip_daemon_flags(args: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen_sep = False
    for tok in args:
        if not seen_sep and tok == "--":
            seen_sep = True
            out.append(tok)
            continue
        if not seen_sep and tok in ("-d", "--daemon"):
            continue
        out.append(tok)
    return out


def _append_no_start(args: Sequence[str]) -> list[str]:
    out = list(args)
    try:
        sep_idx = out.index("--")
    except ValueError:
        out.append("--no-start")
        return out
    out.insert(sep_idx, "--no-start")
    return out


def _snapshot_configs(search_dirs: Sequence[Path]) -> dict[str, int]:
    snap: dict[str, int] = {}
    for d in search_dirs:
        if not d.is_dir():
            continue
        try:
            for p in d.glob("strata-*.json"):
                if p.name.endswith(".shared-settings.json"):
                    continue
                try:
                    snap[user_dirs.path_dedup_key(p)] = p.stat().st_mtime_ns
                except OSError:
                    continue
        except OSError:
            continue
    return snap


def _pick_configured_model(
    models: Sequence[dict[str, Any]],
    before_snap: Mapping[str, int],
) -> dict[str, Any] | None:
    avail = [m for m in models if m.get("status") != "unavailable"]
    if not avail:
        return None
    changed: list[tuple[int, dict[str, Any]]] = []
    for entry in avail:
        cfg_raw = entry.get("config")
        if not cfg_raw:
            continue
        cfg_path = Path(cfg_raw)
        key = user_dirs.path_dedup_key(cfg_path)
        try:
            mtime_ns = cfg_path.stat().st_mtime_ns
        except OSError:
            continue
        prev = before_snap.get(key)
        if prev is None or mtime_ns != prev:
            changed.append((mtime_ns, entry))
    if changed:
        changed.sort(key=lambda item: item[0], reverse=True)
        return changed[0][1]
    return avail[0]


def run_setup_cli(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    runner: Callable[..., Any] | None = None,
    stdout: Any = None,
    stderr: Any = None,
    terminal_root: Path | None = None,
    daemon_starter: Callable[..., dict[str, Any]] | None = None,
) -> int:
    """CLI entrypoint for `polystrata setup`."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    env_map = dict(os.environ if env is None else env)
    root = ROOT if terminal_root is None else Path(terminal_root)
    args = list(argv)

    if _has_flag(args, ("-h", "--help")):
        out_stream.write(_HELP_TEXT)
        return 0

    daemon_mode = _has_flag(args, ("-d", "--daemon"))
    is_no_start = _has_flag(args, ("--no-start",))
    is_check = _has_flag(args, ("--check",))
    if daemon_mode and is_no_start:
        err_stream.write("polystrata setup: -d/--daemon cannot be combined with --no-start\n")
        return 2
    if daemon_mode and is_check:
        err_stream.write("polystrata setup: -d/--daemon cannot be combined with --check\n")
        return 2

    gguf_present, gguf_vals, err = _extract_flag_values(args, "--gguf-dir")
    if err:
        err_stream.write(f"polystrata setup: {err}\n")
        return 2
    if gguf_present:
        gguf_dir = Path(gguf_vals[-1]).expanduser()
        if not gguf_dir.exists() or not gguf_dir.is_dir():
            err_stream.write(
                f"polystrata setup: --gguf-dir does not exist or is not a directory: {gguf_vals[-1]}\n"
            )
            return 2

    port_num: int | None = None
    port_present, port_vals, err = _extract_flag_values(args, "--port")
    if err:
        err_stream.write(f"polystrata setup: {err}\n")
        return 2
    if port_present:
        raw_port = port_vals[-1].strip()
        try:
            port_num = int(raw_port)
        except ValueError:
            err_stream.write(f"polystrata setup: invalid --port value: {port_vals[-1]!r}\n")
            return 2
        if not 1 <= port_num <= 65535:
            err_stream.write(f"polystrata setup: --port must be between 1 and 65535 (got {port_num})\n")
            return 2

    key_present, key_vals, err = _extract_flag_values(args, "--api-key")
    if err:
        err_stream.write(f"polystrata setup: {err}\n")
        return 2
    if key_present and not key_vals[-1].strip():
        err_stream.write("polystrata setup: --api-key cannot be empty\n")
        return 2

    env_key = (env_map.get("POLYSTRATA_API_KEY") or env_map.get("STRATA_API_KEY") or "").strip()
    effective_key = key_vals[-1].strip() if key_present else env_key
    has_effective_key = _has_effective_api_key(effective_key)

    host_val: str | None = None
    host_present, host_vals, err = _extract_flag_values(args, "--host")
    if err:
        err_stream.write(f"polystrata setup: {err}\n")
        return 2
    if host_present:
        host_val = host_vals[-1].strip()
        if not is_loopback_host(host_val) and not has_effective_key:
            err_stream.write(
                f"polystrata setup: refusing to bind non-loopback host {host_val!r} without an API key; "
                "pass --api-key KEY or set POLYSTRATA_API_KEY / STRATA_API_KEY\n"
            )
            return 2

    setup_script = root / "setup.py"
    if not setup_script.is_file():
        err_stream.write(
            f"polystrata setup: cannot find {setup_script}; this installation appears incomplete\n"
        )
        return 5

    child_env = dict(env_map)
    if not key_present:
        if _has_effective_api_key(env_key):
            # Pass env-supplied API key through STRATA_API_KEY instead of exposing it on argv.
            child_env["STRATA_API_KEY"] = env_key
        elif "STRATA_API_KEY" in child_env and not _has_effective_api_key(child_env["STRATA_API_KEY"]):
            child_env.pop("STRATA_API_KEY", None)

    if user_dirs.is_packaged_mode(env_map):
        cfg_dir = user_dirs.persistent_config_dir(env=env_map)
        data_dir = user_dirs.persistent_data_dir(env=env_map)
        child_env["POLYSTRATA_CONFIG_DIR"] = str(cfg_dir)
        child_env["POLYSTRATA_DATA_DIR"] = str(data_dir)
        eng_dir = user_dirs.bundled_engine_dir(env=env_map)
        if eng_dir is not None:
            child_env["POLYSTRATA_ENGINE_DIR"] = str(eng_dir)
        if not is_check:
            cfg_dir.mkdir(parents=True, exist_ok=True)
        cwd = str(cfg_dir if cfg_dir.is_dir() else root)
    else:
        cwd = str(root)

    search_dirs = user_dirs.config_search_dirs(root, env=env_map) if daemon_mode else []
    before_snap = _snapshot_configs(search_dirs) if daemon_mode else {}

    forward_args = _append_no_start(_strip_daemon_flags(args)) if daemon_mode else args
    cmd = [sys.executable, str(setup_script), *forward_args]
    run_fn = subprocess.run if runner is None else runner
    try:
        res = run_fn(cmd, env=child_env, cwd=cwd, **windows_passthrough_kwargs())
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        err_stream.write(f"polystrata setup: failed to start setup ({exc})\n")
        return 5

    rc_val = res if isinstance(res, int) else getattr(res, "returncode", 0)
    rc_int = int(rc_val) if rc_val is not None else 0
    if rc_int != 0 or not daemon_mode:
        return rc_int

    models = registry.discover_dirs(search_dirs)
    chosen = _pick_configured_model(models, before_snap)
    if chosen is None:
        err_stream.write(
            "polystrata setup: setup completed, but no runnable model configuration was found to start in background\n"
        )
        return 5

    key_for_daemon = effective_key if has_effective_key else ("none" if (key_present and explicit_no_key(effective_key)) else "")
    try:
        _rec, daemon_rc = serve_cmd.start_installed_daemon(
            chosen,
            port=port_num,
            host=host_val,
            api_key=key_for_daemon,
            env=env_map,
            stdout=out_stream,
            stderr=err_stream,
            terminal_root=root,
            daemon_starter=daemon_starter,
        )
        return daemon_rc
    except (serve_cmd.ServeError, daemon.DaemonError) as exc:
        err_stream.write(f"polystrata setup: {exc.message}\n")
        return exc.exit_code
    except KeyboardInterrupt:
        return 130
