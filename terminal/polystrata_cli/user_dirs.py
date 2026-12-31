"""Shared persistent user directories for packaged and source-checkout PolyStrata runs.

This module is pure and read-only: querying any path never creates, moves, or modifies files.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping

from strata_cli import APP_NAME, XDG_NAME
from strata_control import paths as _control_paths

PACKAGED_ENV_VARS: tuple[str, ...] = (
    "POLYSTRATA_BUNDLE_ROOT",
    "POLYSTRATA_ENGINE_DIR",
    "POLYSTRATA_CONFIG_DIR",
    "POLYSTRATA_MODELS_DIR",
)

_WIN_DRIVE_OR_UNC_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")


def _env_value(env: Mapping[str, str], name: str) -> str:
    return (env.get(name) or "").strip()


def _resolve_env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _is_windows(windows: bool | None) -> bool:
    return os.name == "nt" if windows is None else bool(windows)


def _resolve_home(home: Path | None) -> Path:
    return Path.home() if home is None else home


def is_packaged_mode(env: Mapping[str, str] | None = None) -> bool:
    """Return True when any PolyStrata packaged-mode environment variable is non-empty."""
    env_map = _resolve_env(env)
    return any(bool(_env_value(env_map, name)) for name in PACKAGED_ENV_VARS)


def persistent_config_dir(
    env: Mapping[str, str] | None = None,
    *,
    windows: bool | None = None,
    home: Path | None = None,
) -> Path:
    """Return the persistent per-user config directory (read-only; never creates it).

    Precedence:
    1. ``POLYSTRATA_CONFIG_DIR`` (when non-empty)
    2. ``STRATA_INSTALL_DIR`` (when ``STRATA_CONTROL_INSTALL == "1"`` and non-empty)
    3. Windows: ``%LOCALAPPDATA%\\PolyStrata\\config`` (sibling to ``versions\\`` and ``current``)
    4. POSIX: ``$XDG_CONFIG_HOME/polystrata`` (default ``~/.config/polystrata``)
    """
    env_map = _resolve_env(env)
    explicit = _env_value(env_map, "POLYSTRATA_CONFIG_DIR")
    if explicit:
        return Path(explicit).expanduser()
    if _env_value(env_map, "STRATA_CONTROL_INSTALL") == "1":
        ctrl_dir = _env_value(env_map, "STRATA_INSTALL_DIR")
        if ctrl_dir:
            return Path(ctrl_dir).expanduser()
    home_dir = _resolve_home(home)
    if _is_windows(windows):
        local = _env_value(env_map, "LOCALAPPDATA") or str(home_dir / "AppData" / "Local")
        return Path(local) / APP_NAME / "config"
    xdg_cfg = _env_value(env_map, "XDG_CONFIG_HOME") or str(home_dir / ".config")
    return Path(xdg_cfg) / XDG_NAME


def persistent_data_dir(
    env: Mapping[str, str] | None = None,
    *,
    windows: bool | None = None,
    home: Path | None = None,
) -> Path:
    """Return the persistent per-user data directory (read-only; never creates it)."""
    env_map = _resolve_env(env)
    explicit = _env_value(env_map, "POLYSTRATA_DATA_DIR")
    if explicit:
        return Path(explicit).expanduser()
    home_dir = _resolve_home(home)
    if _is_windows(windows):
        local = _env_value(env_map, "LOCALAPPDATA") or str(home_dir / "AppData" / "Local")
        return Path(local) / APP_NAME
    xdg_data = _env_value(env_map, "XDG_DATA_HOME") or str(home_dir / ".local" / "share")
    return Path(xdg_data) / XDG_NAME


def persistent_models_dir(
    env: Mapping[str, str] | None = None,
    *,
    windows: bool | None = None,
    home: Path | None = None,
) -> Path:
    """Return the persistent per-user models directory (read-only; never creates it)."""
    env_map = _resolve_env(env)
    explicit = _env_value(env_map, "POLYSTRATA_MODELS_DIR")
    if explicit:
        return Path(explicit).expanduser()
    return persistent_data_dir(env_map, windows=windows, home=home) / "models"


def serve_cache_dir(
    env: Mapping[str, str] | None = None,
    *,
    windows: bool | None = None,
    home: Path | None = None,
) -> Path:
    """Return the per-user cache directory for extracted tokenizers and ephemeral serve state."""
    return _control_paths.state_base(environ=env, windows=windows, home=home) / "serve-cache"


def bundled_engine_dir(env: Mapping[str, str] | None = None) -> Path | None:
    """Return the bundled engine directory if configured and present on disk."""
    env_map = _resolve_env(env)
    eng_raw = _env_value(env_map, "POLYSTRATA_ENGINE_DIR")
    if eng_raw:
        eng = Path(eng_raw).expanduser()
        if eng.is_dir():
            return eng
    bundle_raw = _env_value(env_map, "POLYSTRATA_BUNDLE_ROOT")
    if bundle_raw:
        eng = Path(bundle_raw).expanduser() / "engine"
        if eng.is_dir():
            return eng
    return None


def path_dedup_key(path: Path | str) -> str:
    """Normalize a path for deduplication without crashing on cross-drive Windows paths."""
    raw = str(path)
    if _WIN_DRIVE_OR_UNC_RE.match(raw):
        norm = raw.replace("/", "\\")
        while len(norm) > 3 and norm.endswith("\\"):
            norm = norm[:-1]
        parts: list[str] = []
        prefix = ""
        if norm.startswith("\\\\"):
            rest = norm[2:].split("\\")
            prefix = "\\\\"
            for seg in rest:
                if not seg or seg == ".":
                    continue
                if seg == ".." and len(parts) > 2:
                    parts.pop()
                else:
                    parts.append(seg)
            return (prefix + "\\".join(parts)).lower()
        prefix = norm[:2]
        for seg in norm[2:].split("\\"):
            if not seg or seg == ".":
                continue
            if seg == ".." and parts:
                parts.pop()
            elif seg != "..":
                parts.append(seg)
        joined = "\\".join(parts)
        return f"{prefix}\\{joined}".lower() if joined else f"{prefix}\\".lower()
    return os.path.normcase(os.path.abspath(raw))


def config_search_dirs(
    terminal_root: Path,
    env: Mapping[str, str] | None = None,
    *,
    windows: bool | None = None,
    home: Path | None = None,
) -> list[Path]:
    """Return deduplicated model config search directories in deterministic priority order.

    Order:
    1. Explicit ``POLYSTRATA_CONFIG_DIR`` (when non-empty)
    2. :func:`persistent_config_dir`
    3. ``terminal_root`` (source checkout legacy compatibility)
    """
    env_map = _resolve_env(env)
    candidates: list[Path] = []
    explicit = _env_value(env_map, "POLYSTRATA_CONFIG_DIR")
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.append(persistent_config_dir(env_map, windows=windows, home=home))
    candidates.append(Path(terminal_root))

    out: list[Path] = []
    seen: set[str] = set()
    for cand in candidates:
        key = path_dedup_key(cand)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out
