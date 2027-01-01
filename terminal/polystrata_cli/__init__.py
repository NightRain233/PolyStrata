"""PolyStrata CLI extensions: Coding Agent launchers, environment doctor, and safe self-updater."""
from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

from pathlib import Path
from typing import Mapping


def _read_version_file(path: Path) -> str | None:
    """Read the first non-empty line from a small UTF-8 VERSION file, rejecting control chars."""
    try:
        if not path.is_file() or path.stat().st_size > 4096:
            return None
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip(" \t")
        if not line:
            continue
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in line):
            return None
        return line
    return None


def product_version(*, env: Mapping[str, str] | None = None) -> str:
    """Return the PolyStrata product version string."""
    env_map = os.environ if env is None else env
    bundle_root = (env_map.get("POLYSTRATA_BUNDLE_ROOT") or "").strip()
    if bundle_root:
        try:
            bundle_ver_path = Path(bundle_root).expanduser() / "VERSION"
        except (OSError, ValueError, RuntimeError):
            bundle_ver_path = None
        if bundle_ver_path is not None:
            ver = _read_version_file(bundle_ver_path)
            if ver:
                return ver

    pkg_root = Path(__file__).resolve().parents[1]
    ver = _read_version_file(pkg_root / "VERSION")
    if ver:
        return ver

    parent_root = pkg_root.parent
    try:
        is_git_checkout = (parent_root / ".git").exists()
    except OSError:
        is_git_checkout = False
    if not is_git_checkout:
        ver = _read_version_file(parent_root / "VERSION")
        if ver:
            return ver

    try:
        from strata_cli import PRODUCT_VERSION

        if isinstance(PRODUCT_VERSION, str) and PRODUCT_VERSION.strip():
            return PRODUCT_VERSION.strip()
    except Exception:
        pass
    return "0.0.0"


from .agents import (  # noqa: E402
    AgentSpec,
    ContextBudget,
    LaunchPlan,
    agent_command_names,
    compute_context_budget,
    get_agent,
    launch_agent,
    list_agents,
    prepare_launch,
    register_agent,
    run_agent_cli,
)
from .daemon import (  # noqa: E402
    DaemonError,
    run_status_cli,
    run_stop_cli,
)
from .doctor import (  # noqa: E402
    CheckResult,
    DoctorEnv,
    DoctorReport,
    format_doctor_text,
    run_doctor,
    run_doctor_cli,
)
from .probe import (  # noqa: E402
    ProbeError,
    ServerCapabilities,
    is_loopback_host,
    merge_no_proxy,
    probe_server,
    resolve_server_target,
)
from .serve_cmd import run_serve_cli  # noqa: E402
from .setup_cmd import run_setup_cli  # noqa: E402
from .updater import (  # noqa: E402
    InstallOrigin,
    UpdateError,
    UpdateResult,
    detect_install_origin,
    maybe_notify_update,
    perform_update,
    run_update_cli,
    safe_extract_archive,
)
from . import user_dirs  # noqa: E402

__all__ = [
    "AgentSpec",
    "CheckResult",
    "ContextBudget",
    "DaemonError",
    "DoctorEnv",
    "DoctorReport",
    "InstallOrigin",
    "LaunchPlan",
    "ProbeError",
    "ServerCapabilities",
    "UpdateError",
    "UpdateResult",
    "agent_command_names",
    "compute_context_budget",
    "detect_install_origin",
    "format_doctor_text",
    "get_agent",
    "is_loopback_host",
    "launch_agent",
    "list_agents",
    "maybe_notify_update",
    "merge_no_proxy",
    "perform_update",
    "prepare_launch",
    "probe_server",
    "product_version",
    "register_agent",
    "resolve_server_target",
    "run_agent_cli",
    "run_doctor",
    "run_doctor_cli",
    "run_serve_cli",
    "run_setup_cli",
    "run_status_cli",
    "run_stop_cli",
    "run_update_cli",
    "safe_extract_archive",
    "user_dirs",
]
