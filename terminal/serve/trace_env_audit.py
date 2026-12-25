"""Opt-in startup audit of unknown engine STRATA_* environment variables backed by settings-register.json.

Zero-overhead when TTRACE (--trace-events / STRATA_TRACE_EVENTS=1) is disabled: the register file
is never opened and no environment scan or stderr output occurs.
"""

from __future__ import annotations

import difflib
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

DEFAULT_REGISTER_PATH = Path(__file__).resolve().parents[1] / "data" / "settings-register.json"
_TRUTHY = frozenset(("1", "true", "yes", "on"))
_SUGGESTION_CUTOFF = 0.72

# Engine-namespace prefixes governed by terminal/data/settings-register.json.
# Non-engine STRATA_* variables (e.g. STRATA_API_KEY, STRATA_OFFLINE, STRATA_COALESCE_*) belong
# to the server/CLI/launcher layer and are skipped unless explicitly marked retired in the register.
ENGINE_ENV_PREFIXES: tuple[str, ...] = (
    "STRATA_POLY_",
    "STRATA_METAL_",
    "STRATA_CUDA_",
    "STRATA_HIP_",
    "STRATA_SYCL_",
    "STRATA_VULKAN_",
)

# Legitimate engine-prefixed env vars read outside settings_register.py's engine-src scan
# (terminal/serve, terminal/setup.py, terminal/strata_control, terminal/tools, engine/sycl/include).
EXTRA_KNOWN_ENGINE_PREFIX_ENVS: frozenset[str] = frozenset((
    "STRATA_HIP_ARCHS",
    "STRATA_POLY_COMPILER_LAUNCHER",
    "STRATA_POLY_CONV_CACHE_MIB",
    "STRATA_POLY_HIP_DELTA",
    "STRATA_POLY_MSVC_Z7",
    "STRATA_POLY_PREBUILT_URL",
    "STRATA_SYCL_A770_FAST",
    "STRATA_SYCL_BIN",
    "STRATA_SYCL_ROOT",
))


def trace_events_enabled(
    cfg: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    args: Sequence[str] | None = (),
) -> bool:
    """Return True iff --trace-events / cfg["trace_events"] / STRATA_TRACE_EVENTS enables TTRACE."""
    if isinstance(args, Sequence) and not isinstance(args, (str, bytes, bytearray)):
        if any(a == "--trace-events" for a in args):
            return True
    want = cfg.get("trace_events") if isinstance(cfg, Mapping) else None
    if isinstance(want, bool):
        return want
    cfg_env = cfg.get("env") if isinstance(cfg, Mapping) else None
    if isinstance(cfg_env, Mapping) and "STRATA_TRACE_EVENTS" in cfg_env:
        val = cfg_env.get("STRATA_TRACE_EVENTS")
        raw = "" if val is None else str(val).strip().lower()
    else:
        env_map = os.environ if environ is None else environ
        val = env_map.get("STRATA_TRACE_EVENTS") if isinstance(env_map, Mapping) else None
        raw = "" if val is None else str(val).strip().lower()
    return raw in _TRUTHY


def _load_register(register_path: str | os.PathLike[str]) -> tuple[set[str], dict[str, str]] | None:
    """Load active and retired STRATA_* names from settings-register.json; None if unavailable."""
    try:
        raw = Path(register_path).read_text(encoding="utf-8")
        doc = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(doc, dict):
        return None
    settings = doc.get("settings")
    if not isinstance(settings, list):
        return None
    active: set[str] = set()
    retired: dict[str, str] = {}
    for entry in settings:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name.startswith("STRATA_"):
            continue
        if entry.get("status") == "retired":
            retired[name] = str(entry.get("retired_in") or "")
        else:
            active.add(name)
    return active, retired


def find_unknown_strata_envs(
    environ: Mapping[str, str],
    register_path: str | os.PathLike[str] = DEFAULT_REGISTER_PATH,
) -> list[dict[str, str | None]] | None:
    """Return sorted unknown engine-prefix (or retired) STRATA_* env vars with suggestions.

    Audits keys under ENGINE_ENV_PREFIXES against settings-register.json (plus
    EXTRA_KNOWN_ENGINE_PREFIX_ENVS), and also flags any STRATA_* key explicitly marked
    ``status == "retired"`` in the register. Non-engine server/CLI STRATA_* keys (such as
    STRATA_API_KEY, STRATA_OFFLINE, STRATA_SLO_LOG) are not flagged.

    Returns None when ``register_path`` is missing or unreadable (e.g. trimmed packaged installs),
    allowing callers to degrade gracefully without raising.
    """
    loaded = _load_register(register_path)
    if loaded is None:
        return None
    active_names, retired_names = loaded
    known_names = active_names | EXTRA_KNOWN_ENGINE_PREFIX_ENVS
    strata_keys = sorted(k for k in environ if isinstance(k, str) and k.startswith("STRATA_"))
    if not strata_keys:
        return []
    known_sorted: list[str] | None = None
    unknown: list[dict[str, str | None]] = []
    for name in strata_keys:
        if name in known_names:
            continue
        if name in retired_names:
            item: dict[str, str | None] = {"name": name, "suggestion": None}
            if retired_names[name]:
                item["retired_in"] = retired_names[name]
            unknown.append(item)
            continue
        if not name.startswith(ENGINE_ENV_PREFIXES):
            continue
        if known_sorted is None:
            known_sorted = sorted(known_names)
        matches = difflib.get_close_matches(name, known_sorted, n=1, cutoff=_SUGGESTION_CUTOFF)
        unknown.append({"name": name, "suggestion": matches[0] if matches else None})
    return unknown


def build_env_audit_event(
    unknown_envs: Sequence[Mapping[str, Any]],
    ts_ms: int | None = None,
) -> dict[str, Any]:
    """Build a compact TTRACE ``env_audit`` event payload (variable names only, never values)."""
    return {
        "kind": "env_audit",
        "ts_ms": int(time.time() * 1000) if ts_ms is None else int(ts_ms),
        "unknown_strata_envs": [dict(entry) for entry in unknown_envs],
    }


def format_env_audit_warning(unknown_envs: Sequence[Mapping[str, Any]]) -> str:
    """Format a concise single-line stderr warning for unknown STRATA_* env vars."""
    parts: list[str] = []
    for entry in unknown_envs:
        name = str(entry.get("name") or "")
        suggestion = entry.get("suggestion")
        retired_in = entry.get("retired_in")
        if suggestion:
            parts.append(f"{name} (did you mean {suggestion}?)")
        elif retired_in:
            parts.append(f"{name} (retired in {retired_in})")
        else:
            parts.append(name)
    return "[strata] warning: unknown STRATA_* env var(s): " + ", ".join(parts)


def audit_startup_envs(
    environ: Mapping[str, str],
    *,
    cfg: Mapping[str, Any] | None = None,
    args: Sequence[str] | None = (),
    register_path: str | os.PathLike[str] = DEFAULT_REGISTER_PATH,
    trace_events: Any = None,
    trace_lock: Any = None,
    stderr: TextIO | None = None,
    ts_ms: int | None = None,
) -> dict[str, Any] | None:
    """Run the startup STRATA_* audit once when TTRACE is enabled; strict no-op when disabled."""
    if not trace_events_enabled(cfg=cfg, environ=environ, args=args):
        return None
    effective_env: Mapping[str, str] = environ
    cfg_env = cfg.get("env") if isinstance(cfg, Mapping) else None
    if isinstance(cfg_env, Mapping) and cfg_env:
        merged = dict(environ)
        for k, v in cfg_env.items():
            merged[str(k)] = "" if v is None else str(v)
        effective_env = merged
    unknown = find_unknown_strata_envs(effective_env, register_path=register_path)
    if not unknown:
        return None
    ev = build_env_audit_event(unknown, ts_ms=ts_ms)
    if trace_events is not None:
        if trace_lock is not None:
            with trace_lock:
                trace_events.append(ev)
        else:
            trace_events.append(ev)
    out = sys.stderr if stderr is None else stderr
    print(format_env_audit_warning(unknown), file=out, flush=True)
    return ev
