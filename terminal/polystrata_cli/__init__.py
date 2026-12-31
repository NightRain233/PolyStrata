"""PolyStrata CLI extensions: Coding Agent launchers, environment doctor, and safe self-updater."""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

from pathlib import Path


def product_version() -> str:
    """Return the PolyStrata product version string."""
    try:
        from strata_cli import PRODUCT_VERSION

        if isinstance(PRODUCT_VERSION, str) and PRODUCT_VERSION.strip():
            return PRODUCT_VERSION.strip()
    except Exception:
        pass
    root = Path(__file__).resolve().parents[1]
    try:
        text = (root / "VERSION").read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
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
