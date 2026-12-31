"""`polystrata setup` subcommand wrapper around `terminal/setup.py`."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from serve.server_parts.http_api import explicit_no_key, key_list
from strata_control.childenv import windows_passthrough_kwargs

from . import user_dirs
from .probe import is_loopback_host

ROOT = Path(__file__).resolve().parents[1]

_HELP_TEXT = """\
usage: polystrata setup [options]

Download a model, prepare its configuration, and optionally start the server.
All additional options are forwarded to terminal/setup.py.

Common options:
  --family NAME         Model family (for example: qwen4, qwen4-gsq, qwen36, gemma4)
  --model NAME          Model quantization/size from the chosen family
  --yes                 Accept recommended defaults without prompting
  --gguf-dir DIR        Use existing local GGUF files in DIR
  --models-dir DIR      Directory where downloaded GGUF files are stored
  --data-dir DIR        Base data directory for models, packs, and drafts
  --context N           Context window length in tokens
  --vision MODE         Image support: yes, no, gpu, or cpu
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
    if value is None or explicit_no_key(value):
        return False
    if isinstance(value, str):
        return any(k and not explicit_no_key(k) for k in key_list(value))
    return False


def run_setup_cli(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    runner: Callable[..., Any] | None = None,
    stdout: Any = None,
    stderr: Any = None,
    terminal_root: Path | None = None,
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

    host_present, host_vals, err = _extract_flag_values(args, "--host")
    if err:
        err_stream.write(f"polystrata setup: {err}\n")
        return 2
    if host_present:
        host = host_vals[-1].strip()
        if not is_loopback_host(host) and not has_effective_key:
            err_stream.write(
                f"polystrata setup: refusing to bind non-loopback host {host!r} without an API key; "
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

    is_check = _has_flag(args, ("--check",))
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

    cmd = [sys.executable, str(setup_script), *args]
    run_fn = subprocess.run if runner is None else runner
    try:
        res = run_fn(cmd, env=child_env, cwd=cwd, **windows_passthrough_kwargs())
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        err_stream.write(f"polystrata setup: failed to start setup ({exc})\n")
        return 5

    if isinstance(res, int):
        return res
    rc = getattr(res, "returncode", 0)
    return int(rc) if rc is not None else 0
