"""Coding Agent registry and zero-disk process-isolated launchers for PolyStrata."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from strata_control.childenv import windows_passthrough_kwargs

from .probe import (
    ProbeError,
    ServerCapabilities,
    first_effective_api_key,
    has_effective_api_key,
    is_loopback_host,
    merge_no_proxy,
    probe_server,
    resolve_server_target,
)

ROOT = Path(__file__).resolve().parents[1]

_FALLBACK_CONTEXT = 32768
_LOCAL_DUMMY_KEY = "polystrata-local"
_REDACTED = "<redacted>"


@dataclass(frozen=True)
class ContextBudget:
    """Safe context and compaction limits derived from a server's reported context window."""

    context: int
    input_tokens: int
    output_tokens: int
    compact_threshold: int
    compact_buffer: int
    simple_mode: bool
    is_fallback: bool


def compute_context_budget(max_context: int | None) -> ContextBudget:
    """Compute output/compaction token budgets for Coding Agents from *max_context*."""
    if max_context is None or isinstance(max_context, bool) or int(max_context) <= 0:
        context = _FALLBACK_CONTEXT
        is_fallback = True
    else:
        context = max(4096, int(max_context))
        is_fallback = False

    if context <= 8192:
        output_tokens = min(2048, max(512, context // 4))
    else:
        output_tokens = min(16384, max(4096, context // 8))
    output_tokens = min(output_tokens, context // 2)

    input_tokens = max(1024, context - output_tokens)
    compact_threshold = max(
        min(input_tokens // 2, 1024),
        min(int(input_tokens * 0.65), max(1024, input_tokens - 2048)),
    )
    compact_buffer = max(1024, input_tokens - compact_threshold)
    simple_mode = context <= 40960
    return ContextBudget(
        context=context,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        compact_threshold=compact_threshold,
        compact_buffer=compact_buffer,
        simple_mode=simple_mode,
        is_fallback=is_fallback,
    )


@dataclass
class LaunchPlan:
    """Zero-disk, process-isolated launch specification produced by an Agent adapter."""

    agent: str
    executable: str
    argv: list[str]
    env: dict[str, str]
    server: ServerCapabilities
    budget: ContextBudget
    env_overrides: dict[str, str] = field(default_factory=dict)
    env_removed: list[str] = field(default_factory=list)
    claude_settings_override: dict[str, Any] | None = None


PlanBuilder = Callable[
    [ServerCapabilities, ContextBudget, Mapping[str, str], Sequence[str], str],
    LaunchPlan,
]


@dataclass(frozen=True)
class AgentSpec:
    """Declarative metadata and plan builder for a supported Coding Agent CLI."""

    name: str
    executable: str
    display_name: str
    install_url: str
    install_cmd: str
    builder: PlanBuilder
    aliases: tuple[str, ...] = ()
    description: str = ""


_AGENTS: dict[str, AgentSpec] = {}
_ALIASES: dict[str, str] = {}


def register_agent(spec: AgentSpec, *, overwrite: bool = False) -> None:
    """Register a Coding Agent adapter and its aliases in the global registry."""
    key = spec.name.strip().lower()
    if not key:
        raise ValueError("AgentSpec.name must be non-empty")
    if not overwrite and key in _AGENTS:
        raise ValueError(f"Agent {key!r} is already registered")
    for alias in spec.aliases:
        alias_key = alias.strip().lower()
        if not alias_key:
            continue
        if not overwrite and (alias_key in _AGENTS or alias_key in _ALIASES):
            raise ValueError(f"Agent alias {alias_key!r} is already registered")
    _AGENTS[key] = spec
    for alias in spec.aliases:
        alias_key = alias.strip().lower()
        if alias_key and alias_key != key:
            _ALIASES[alias_key] = key


def get_agent(name: str) -> AgentSpec | None:
    """Look up a registered AgentSpec by canonical name or alias."""
    key = (name or "").strip().lower()
    if key in _AGENTS:
        return _AGENTS[key]
    canonical = _ALIASES.get(key)
    return _AGENTS.get(canonical) if canonical else None


def list_agents() -> list[AgentSpec]:
    """Return registered AgentSpecs in registration order."""
    return list(_AGENTS.values())


def agent_command_names() -> list[str]:
    """Return all registered agent command names and aliases."""
    names: list[str] = []
    for key, spec in _AGENTS.items():
        names.append(key)
        for alias in spec.aliases:
            alias_key = alias.strip().lower()
            if alias_key and alias_key not in names:
                names.append(alias_key)
    return names


def _toml_string(value: str) -> str:
    """Safely encode *value* as a TOML basic string literal."""
    out = ['"']
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\r":
            out.append("\\r")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


_CLAUDE_ROUTING_KEYS: tuple[str, ...] = (
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
)
_CLAUDE_STRIP_VARS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_VERTEX_BASE_URL",
    "ANTHROPIC_FOUNDRY_API_KEY",
)
_CLAUDE_PROXY_CONFLICT_KEYS: tuple[str, ...] = (
    "NO_PROXY",
    "no_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
)
_CLAUDE_SETTINGS_CONFLICT_KEYS: frozenset[str] = (
    frozenset(_CLAUDE_STRIP_VARS) | frozenset(_CLAUDE_ROUTING_KEYS) | frozenset(_CLAUDE_PROXY_CONFLICT_KEYS)
)
_CODEX_STRIP_VARS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "CODEX_API_KEY",
)
_OPENCODE_STRIP_VARS: tuple[str, ...] = (
    "OPENCODE_CONFIG",
    "OPENCODE_CONFIG_DIR",
    "OPENCODE_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "GEMINI_API_KEY",
    "GOOGLE_GENERATIVE_AI_API_KEY",
    "OPENROUTER_API_KEY",
)


def _strip_env_vars(env: dict[str, str], keys: Sequence[str]) -> list[str]:
    removed: list[str] = []
    for key in keys:
        if key in env:
            env.pop(key, None)
            removed.append(key)
    return removed


def _detect_claude_conflicting_settings_env(
    base_env: Mapping[str, str],
    cwd: Path | None = None,
) -> set[str]:
    """Read-only scan of Claude Code settings files for conflicting `env` keys."""
    user_dirs: list[Path] = []
    seen_dirs: set[str] = set()

    def _add_user_dir(path: Path) -> None:
        norm = os.path.normcase(os.path.normpath(str(path)))
        if norm not in seen_dirs:
            seen_dirs.add(norm)
            user_dirs.append(path)

    cfg_dir_raw = (base_env.get("CLAUDE_CONFIG_DIR") or "").strip()
    if cfg_dir_raw:
        _add_user_dir(Path(cfg_dir_raw).expanduser())
    else:
        home_keys = ("USERPROFILE", "HOME") if os.name == "nt" else ("HOME", "USERPROFILE")
        for key in home_keys:
            val = (base_env.get(key) or "").strip()
            if val:
                _add_user_dir(Path(val).expanduser() / ".claude")
        if not user_dirs:
            _add_user_dir(Path.home() / ".claude")

    try:
        proj_dir = Path.cwd() if cwd is None else Path(cwd)
    except OSError:
        proj_dir = None

    candidates: list[Path] = []
    for udir in user_dirs:
        candidates.extend([udir / "settings.json", udir / "settings.local.json"])
    if proj_dir is not None:
        candidates.extend([proj_dir / ".claude" / "settings.json", proj_dir / ".claude" / "settings.local.json"])

    found: set[str] = set()
    for path in candidates:
        try:
            if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
                continue
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        env_obj = data.get("env")
        if not isinstance(env_obj, dict):
            continue
        for key in env_obj:
            if isinstance(key, str) and key in _CLAUDE_SETTINGS_CONFLICT_KEYS:
                found.add(key)
    return found


def _has_settings_flag(extra_args: Sequence[str]) -> bool:
    return any(tok == "--settings" or tok.startswith("--settings=") for tok in extra_args)


@contextlib.contextmanager
def _ephemeral_claude_settings_file(payload: Mapping[str, Any]) -> Iterator[Path]:
    """Write a short-lived owner-only `settings.json` so secrets and raw JSON never enter argv."""
    from strata_control import private_files

    td_path = Path(tempfile.mkdtemp(prefix="polystrata-claude-settings-"))
    settings_path = td_path / "settings.json"
    try:
        try:
            if os.name != "nt":
                os.chmod(td_path, 0o700)
            else:
                private_files.restrict_to_current_user(td_path, directory=True)
        except OSError:
            pass
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if os.name != "nt":
            fd = os.open(str(settings_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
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
            settings_path.write_bytes(data)
            try:
                private_files.restrict_to_current_user(settings_path, directory=False)
            except OSError:
                pass
        yield settings_path
    finally:
        # Wipe any API key before unlink in case Windows AV/Node holds a transient delete lock.
        if settings_path.is_file():
            try:
                settings_path.write_bytes(b"{}")
            except OSError:
                pass
            try:
                settings_path.unlink(missing_ok=True)
            except OSError:
                pass
        shutil.rmtree(td_path, ignore_errors=True)


def _build_claude_plan(
    server: ServerCapabilities,
    budget: ContextBudget,
    base_env: Mapping[str, str],
    extra_args: Sequence[str],
    executable: str,
) -> LaunchPlan:
    env = dict(base_env)
    removed = _strip_env_vars(env, _CLAUDE_STRIP_VARS)

    token = server.api_key or _LOCAL_DUMMY_KEY
    overrides: dict[str, str] = {
        "ANTHROPIC_BASE_URL": server.root_url,
        "ANTHROPIC_AUTH_TOKEN": token,
        "ANTHROPIC_MODEL": server.model_id,
        "ANTHROPIC_SMALL_FAST_MODEL": server.model_id,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": server.model_id,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": server.model_id,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": server.model_id,
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(budget.context),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(budget.output_tokens),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
    }
    if budget.simple_mode and "CLAUDE_CODE_SIMPLE" not in base_env:
        overrides["CLAUDE_CODE_SIMPLE"] = "1"

    env.update(overrides)
    env = merge_no_proxy(env, server.root_url)
    overrides["NO_PROXY"] = env["NO_PROXY"]
    overrides["no_proxy"] = env["no_proxy"]

    argv = [executable, *extra_args]
    claude_settings_override: dict[str, Any] | None = None
    if not _has_settings_flag(extra_args):
        conflicting = _detect_claude_conflicting_settings_env(base_env)
        if conflicting:
            settings_env: dict[str, str] = {key: overrides[key] for key in _CLAUDE_ROUTING_KEYS}
            settings_env["NO_PROXY"] = overrides["NO_PROXY"]
            settings_env["no_proxy"] = overrides["no_proxy"]
            for key in sorted(conflicting):
                if key in _CLAUDE_STRIP_VARS:
                    settings_env[key] = ""
            # Always use a 0o600 temp settings.json at launch so secrets never enter argv
            # and Windows `claude.cmd` never sees inline JSON quotes/metacharacters.
            claude_settings_override = {"env": settings_env}

    return LaunchPlan(
        agent="claude",
        executable=executable,
        argv=argv,
        env=env,
        server=server,
        budget=budget,
        env_overrides=overrides,
        env_removed=removed,
        claude_settings_override=claude_settings_override,
    )


def _build_codex_plan(
    server: ServerCapabilities,
    budget: ContextBudget,
    base_env: Mapping[str, str],
    extra_args: Sequence[str],
    executable: str,
) -> LaunchPlan:
    env = dict(base_env)
    removed = _strip_env_vars(env, _CODEX_STRIP_VARS)

    overrides: dict[str, str] = {
        "POLYSTRATA_API_KEY": server.api_key or _LOCAL_DUMMY_KEY,
    }
    env.update(overrides)
    env = merge_no_proxy(env, server.root_url)
    overrides["NO_PROXY"] = env["NO_PROXY"]
    overrides["no_proxy"] = env["no_proxy"]

    argv = [
        executable,
        "-c",
        f"model={_toml_string(server.model_id)}",
        "-c",
        'model_provider="polystrata"',
        "-c",
        f"model_context_window={budget.context}",
        "-c",
        f"model_auto_compact_token_limit={budget.compact_threshold}",
        "-c",
        "check_for_update_on_startup=false",
        "-c",
        'model_providers.polystrata.name="PolyStrata (local)"',
        "-c",
        f"model_providers.polystrata.base_url={_toml_string(server.v1_url)}",
        "-c",
        'model_providers.polystrata.wire_api="responses"',
        "-c",
        'model_providers.polystrata.env_key="POLYSTRATA_API_KEY"',
        "-c",
        "model_providers.polystrata.stream_idle_timeout_ms=600000",
        "-c",
        'model_providers.polystrata.capabilities.remote_compaction="unsupported"',
        *extra_args,
    ]

    return LaunchPlan(
        agent="codex",
        executable=executable,
        argv=argv,
        env=env,
        server=server,
        budget=budget,
        env_overrides=overrides,
        env_removed=removed,
    )


def _render_opencode_config_json(server: ServerCapabilities, budget: ContextBudget, *, redact: bool = False) -> str:
    api_key = _REDACTED if (redact and server.api_key) else (server.api_key or _LOCAL_DUMMY_KEY)
    reasoning_cap: Any
    if server.reasoning:
        reasoning_cap = {
            "supported": True,
            "effort": list(server.reasoning_efforts) if server.reasoning_efforts else ["low", "medium", "high"],
            "toggle": True,
        }
        if server.default_reasoning_effort:
            reasoning_cap["default"] = server.default_reasoning_effort
    else:
        reasoning_cap = False

    payload = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"polystrata/{server.model_id}",
        "small_model": f"polystrata/{server.model_id}",
        "autoupdate": False,
        "share": "disabled",
        "compaction": {
            "auto": True,
            "buffer": budget.compact_buffer,
        },
        "providers": {
            "polystrata": {
                "package": "@opencode/ai/providers/openai-compatible",
                "name": "PolyStrata (local)",
                "settings": {
                    "baseURL": server.v1_url,
                    "apiKey": api_key,
                },
                "models": {
                    server.model_id: {
                        "name": f"{server.model_id} (PolyStrata, local)",
                        "type": "chat",
                        "capabilities": {
                            "tools": True,
                            "input": ["text", "image"] if server.vision else ["text"],
                            "output": ["text"],
                            "reasoning": reasoning_cap,
                        },
                        "compatibility": {
                            "reasoningField": "reasoning_content",
                        },
                        "limit": {
                            "context": budget.context,
                            "input": budget.input_tokens,
                            "output": budget.output_tokens,
                        },
                    }
                },
            }
        },
    }
    return json.dumps(payload, separators=(",", ":"))


def _build_opencode_plan(
    server: ServerCapabilities,
    budget: ContextBudget,
    base_env: Mapping[str, str],
    extra_args: Sequence[str],
    executable: str,
) -> LaunchPlan:
    env = dict(base_env)
    removed = _strip_env_vars(env, _OPENCODE_STRIP_VARS)

    overrides: dict[str, str] = {
        "OPENCODE_CONFIG_CONTENT": _render_opencode_config_json(server, budget, redact=False),
    }
    env.update(overrides)
    env = merge_no_proxy(env, server.root_url)
    overrides["NO_PROXY"] = env["NO_PROXY"]
    overrides["no_proxy"] = env["no_proxy"]

    return LaunchPlan(
        agent="opencode",
        executable=executable,
        argv=[executable, *extra_args],
        env=env,
        server=server,
        budget=budget,
        env_overrides=overrides,
        env_removed=removed,
    )


def _register_builtin_agents() -> None:
    register_agent(
        AgentSpec(
            name="claude",
            executable="claude",
            display_name="Claude Code",
            install_url="https://docs.anthropic.com/en/docs/claude-code/overview",
            install_cmd="npm install -g @anthropic-ai/claude-code",
            builder=_build_claude_plan,
            aliases=("claude-code",),
            description="Launch Claude Code against a local PolyStrata server.",
        ),
        overwrite=True,
    )
    register_agent(
        AgentSpec(
            name="codex",
            executable="codex",
            display_name="OpenAI Codex CLI",
            install_url="https://github.com/openai/codex",
            install_cmd="npm install -g @openai/codex",
            builder=_build_codex_plan,
            aliases=(),
            description="Launch OpenAI Codex CLI against a local PolyStrata server.",
        ),
        overwrite=True,
    )
    register_agent(
        AgentSpec(
            name="opencode",
            executable="opencode",
            display_name="OpenCode",
            install_url="https://opencode.ai/docs",
            install_cmd="npm install -g opencode-ai",
            builder=_build_opencode_plan,
            aliases=(),
            description="Launch OpenCode against a local PolyStrata server.",
        ),
        overwrite=True,
    )


_register_builtin_agents()


def _redact_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    redacted = text.replace(secret, _REDACTED)
    json_escaped = json.dumps(secret)[1:-1]
    if json_escaped and json_escaped != secret:
        redacted = redacted.replace(json_escaped, _REDACTED)
    return redacted


def plan_to_redacted_dict(plan: LaunchPlan) -> dict[str, Any]:
    """Serialize *plan* for --dry-run output without ever exposing a real API key."""
    secret = plan.server.api_key
    secret_vars = frozenset({"ANTHROPIC_AUTH_TOKEN", "POLYSTRATA_API_KEY", "API_KEY", "AUTH_TOKEN"})
    env_out: dict[str, str] = {}
    for key, val in plan.env_overrides.items():
        if key == "OPENCODE_CONFIG_CONTENT" and secret:
            try:
                parsed_cfg = json.loads(val)
                settings = parsed_cfg.get("providers", {}).get("polystrata", {}).get("settings")
                if isinstance(settings, dict) and "apiKey" in settings:
                    settings["apiKey"] = _REDACTED
                env_out[key] = _redact_secret(json.dumps(parsed_cfg, separators=(",", ":")), secret)
                continue
            except ValueError:
                pass
        if secret and (key in secret_vars or secret in val):
            env_out[key] = _REDACTED if val == secret else _redact_secret(val, secret)
        else:
            env_out[key] = _redact_secret(val, secret)

    if plan.claude_settings_override is not None and plan.argv:
        raw_argv = [plan.argv[0], "--settings", "<ephemeral-settings.json>", *plan.argv[1:]]
    else:
        raw_argv = list(plan.argv)

    return {
        "agent": plan.agent,
        "executable": plan.executable,
        "argv": [_redact_secret(arg, secret) for arg in raw_argv],
        "server": {
            "root_url": plan.server.root_url,
            "v1_url": plan.server.v1_url,
            "model_id": plan.server.model_id,
            "max_context": plan.server.max_context,
            "context_reported": plan.server.context_reported,
            "vision": plan.server.vision,
            "reasoning": plan.server.reasoning,
            "reasoning_efforts": list(plan.server.reasoning_efforts),
            "default_reasoning_effort": plan.server.default_reasoning_effort,
            "api_key_set": bool(secret),
        },
        "budget": {
            "context": plan.budget.context,
            "input_tokens": plan.budget.input_tokens,
            "output_tokens": plan.budget.output_tokens,
            "compact_threshold": plan.budget.compact_threshold,
            "compact_buffer": plan.budget.compact_buffer,
            "simple_mode": plan.budget.simple_mode,
            "is_fallback": plan.budget.is_fallback,
        },
        "env_overrides": env_out,
        "env_removed": list(plan.env_removed),
    }


def prepare_launch(
    agent_name: str,
    server: ServerCapabilities,
    *,
    base_env: Mapping[str, str] | None = None,
    extra_args: Sequence[str] = (),
    executable: str | None = None,
) -> LaunchPlan:
    """Build a zero-disk, isolated LaunchPlan for *agent_name* against *server*."""
    spec = get_agent(agent_name)
    if spec is None:
        known = ", ".join(a.name for a in list_agents())
        raise ProbeError("unknown_agent", f"Unknown agent {agent_name!r}. Supported: {known}.", exit_code=2)
    budget = compute_context_budget(server.max_context)
    env_map = os.environ if base_env is None else base_env
    return spec.builder(server, budget, env_map, list(extra_args), executable or spec.executable)


@dataclass
class _ParsedAgentArgs:
    url: str | None = None
    port: int | None = None
    api_key: str | None = None
    model: str | None = None
    dry_run: bool = False
    no_auto_start: bool = False
    as_json: bool = False
    show_help: bool = False
    extra_args: list[str] = field(default_factory=list)


def _format_agent_help(spec: AgentSpec) -> str:
    return (
        f"usage: polystrata {spec.name} [--url URL | --port PORT] [--api-key KEY] [--model MODEL]\n"
        f"                  [--no-auto-start] [--dry-run] [--json] [-- <{spec.executable} args...>]\n\n"
        f"{spec.description or f'Launch {spec.display_name} against a local PolyStrata server.'}\n\n"
        "PolyStrata options:\n"
        "  --url URL         PolyStrata server URL (default: POLYSTRATA_URL, STRATA_URL, or http://127.0.0.1:8080)\n"
        "  --port PORT       Local PolyStrata server port (mutually exclusive with --url)\n"
        "  --api-key KEY     Bearer token (default: POLYSTRATA_API_KEY or STRATA_API_KEY)\n"
        "  --model MODEL     Override the model ID reported by the server\n"
        "  --no-auto-start   Fail immediately if no local server is running instead of auto-starting one\n"
        "  --dry-run         Print the isolated launch configuration without starting the agent\n"
        "  --json            With --dry-run, emit redacted JSON\n"
        f"  -- ...            Pass all following arguments verbatim to `{spec.executable}`\n"
    )


def _parse_agent_args(argv: Sequence[str]) -> _ParsedAgentArgs:
    parsed = _ParsedAgentArgs()
    # Tentatively captured --json slots (insert_pos in extra_args) in case --dry-run is absent.
    pending_json_positions: list[int] = []
    saw_positional = False
    i = 0
    total = len(argv)
    while i < total:
        tok = argv[i]
        if tok == "--":
            parsed.extra_args.extend(argv[i + 1 :])
            break
        if tok in ("-h", "--help"):
            if saw_positional:
                parsed.extra_args.append(tok)
                i += 1
                continue
            parsed.show_help = True
            return parsed
        if tok == "--dry-run":
            parsed.dry_run = True
            i += 1
            continue
        if tok == "--no-auto-start":
            parsed.no_auto_start = True
            i += 1
            continue
        if tok == "--json":
            if saw_positional and not parsed.dry_run:
                parsed.extra_args.append(tok)
            else:
                parsed.as_json = True
                pending_json_positions.append(len(parsed.extra_args))
            i += 1
            continue

        matched_opt = False
        for opt_name in ("--url", "--port", "--api-key", "--model"):
            if tok == opt_name or tok.startswith(opt_name + "="):
                matched_opt = True
                if tok == opt_name:
                    if i + 1 >= total:
                        raise ProbeError("invalid_args", f"Option {opt_name} requires a value.", exit_code=2)
                    val = argv[i + 1]
                    i += 2
                else:
                    val = tok.split("=", 1)[1]
                    i += 1
                if opt_name == "--url":
                    parsed.url = val
                elif opt_name == "--port":
                    try:
                        parsed.port = int(val)
                    except ValueError as exc:
                        raise ProbeError(
                            "invalid_args", f"Invalid --port value {val!r}: expected an integer.", exit_code=2
                        ) from exc
                elif opt_name == "--api-key":
                    parsed.api_key = val
                elif opt_name == "--model":
                    parsed.model = val
                break
        if not matched_opt:
            if not tok.startswith("-"):
                saw_positional = True
            parsed.extra_args.append(tok)
            i += 1

    if not parsed.dry_run and pending_json_positions:
        for offset, pos in enumerate(pending_json_positions):
            parsed.extra_args.insert(pos + offset, "--json")
        parsed.as_json = False
    return parsed


def _read_config_json(entry: Mapping[str, Any]) -> dict[str, Any]:
    try:
        raw = json.loads(Path(entry["config"]).read_text(encoding="utf-8-sig"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _read_config_port(entry: Mapping[str, Any], cfg_data: Mapping[str, Any] | None = None) -> int:
    data = _read_config_json(entry) if cfg_data is None else cfg_data
    raw = data.get("port")
    if isinstance(raw, int) and not isinstance(raw, bool) and 1 <= raw <= 65535:
        return raw
    return 8080


def _try_auto_start_installed_model(
    *,
    initial_root_url: str,
    port: int | None,
    resolved_key: str,
    model: str | None,
    env_map: Mapping[str, str],
    root: Path,
    probe_fn: Callable[..., ServerCapabilities],
    auto_start_fn: Callable[..., Any] | None,
    err_stream: Any,
) -> tuple[ServerCapabilities | None, int | None]:
    """Discover an installed runnable model, auto-start it in background if needed, and probe it.

    Returns ``(caps, None)`` on success, ``(None, exit_code)`` on a handled failure (already
    reported to *err_stream*), or ``(None, None)`` if no installed model could be selected so
    the caller should surface the original unreachable ProbeError.
    """
    from serve import models as registry

    from . import daemon, serve_cmd, user_dirs

    models = registry.discover_dirs(user_dirs.config_search_dirs(root, env=env_map))
    entry: dict[str, Any] | None = None
    if model:
        cand = registry.find(models, model)
        if cand is not None and cand.get("status") != "unavailable":
            entry = cand
    else:
        for cand in models:
            if cand.get("status") != "unavailable":
                entry = cand
                break

    if entry is None:
        return None, None

    cfg_data = _read_config_json(entry)
    cfg_host = str(cfg_data.get("host") or "127.0.0.1")
    target_port = port if port is not None else _read_config_port(entry, cfg_data)
    effective_key = (
        resolved_key
        if has_effective_api_key(resolved_key)
        else first_effective_api_key(cfg_data.get("api_key"))
    )
    target_url = f"http://{daemon._format_url_host(daemon._probe_host_for(cfg_host))}:{target_port}"

    if target_url != initial_root_url:
        try:
            return probe_fn(
                target_url,
                api_key=effective_key,
                model_override=(entry["id"] if model else None),
            ), None
        except ProbeError as exc:
            if exc.kind != "unreachable" or exc.exit_code != 3:
                err_stream.write(f"polystrata: {exc.message}\n")
                return None, exc.exit_code

    err_stream.write(f"polystrata: server not running; starting {entry['id']!r} in background...\n")
    flush_fn = getattr(err_stream, "flush", None)
    if callable(flush_fn):
        flush_fn()

    started_res: Any = None
    try:
        if auto_start_fn is not None:
            started_res = auto_start_fn(
                entry,
                port=target_port,
                api_key=resolved_key or "",
                env=env_map,
                stdout=err_stream,
                stderr=err_stream,
            )
        else:
            started_res = serve_cmd.start_installed_daemon(
                entry,
                port=target_port,
                api_key=resolved_key or "",
                env=env_map,
                stdout=err_stream,
                stderr=err_stream,
                terminal_root=root,
            )
    except (serve_cmd.ServeError, daemon.DaemonError) as exc:
        err_stream.write(f"polystrata: {exc.message}\n")
        return None, exc.exit_code
    except KeyboardInterrupt:
        return None, 130

    started_rec: Mapping[str, Any] | None = None
    if isinstance(started_res, tuple) and started_res and isinstance(started_res[0], Mapping):
        started_rec = started_res[0]
    elif isinstance(started_res, Mapping):
        started_rec = started_res

    bound_host = str(started_rec.get("host") or cfg_host) if started_rec is not None else cfg_host
    bound_port_raw = started_rec.get("port") if started_rec is not None else None
    bound_port = (
        int(bound_port_raw)
        if isinstance(bound_port_raw, int) and not isinstance(bound_port_raw, bool) and 1 <= bound_port_raw <= 65535
        else target_port
    )
    probe_url = f"http://{daemon._format_url_host(daemon._probe_host_for(bound_host))}:{bound_port}"

    try:
        return probe_fn(probe_url, api_key=effective_key, model_override=(entry["id"] if model else None)), None
    except ProbeError as exc:
        err_stream.write(f"polystrata: {exc.message}\n")
        return None, exc.exit_code


def launch_agent(
    agent_name: str,
    *,
    url: str | None = None,
    port: int | None = None,
    api_key: str | None = None,
    model: str | None = None,
    extra_args: Sequence[str] = (),
    dry_run: bool = False,
    no_auto_start: bool = False,
    as_json: bool = False,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    runner: Callable[..., Any] | None = None,
    probe_fn: Callable[..., ServerCapabilities] = probe_server,
    auto_start_fn: Callable[..., Any] | None = None,
    terminal_root: Path | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """Resolve CLI, probe server, prepare isolated zero-disk launch plan, and execute (or dry-run)."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    env_map = os.environ if env is None else env
    root = ROOT if terminal_root is None else Path(terminal_root)

    spec = get_agent(agent_name)
    if spec is None:
        known = ", ".join(a.name for a in list_agents())
        err_stream.write(f"polystrata: unknown agent {agent_name!r} (available: {known})\n")
        return 2

    resolved_exe = which(spec.executable)
    if not resolved_exe:
        err_stream.write(
            f"polystrata: `{spec.executable}` ({spec.display_name}) was not found in PATH.\n"
            f"  Install: {spec.install_cmd}\n"
            f"  Docs:    {spec.install_url}\n"
        )
        return 127

    try:
        root_url, resolved_key = resolve_server_target(url, port, api_key, env=env)
    except ProbeError as exc:
        err_stream.write(f"polystrata: {exc.message}\n")
        return exc.exit_code

    try:
        caps = probe_fn(root_url, api_key=resolved_key, model_override=model)
    except ProbeError as exc:
        target_host = urllib.parse.urlsplit(root_url).hostname or ""
        explicit_env_url = bool((env_map.get("POLYSTRATA_URL") or env_map.get("STRATA_URL") or "").strip())
        can_auto_start = (
            exc.kind == "unreachable"
            and exc.exit_code == 3
            and not dry_run
            and not no_auto_start
            and url is None
            and not explicit_env_url
            and is_loopback_host(target_host)
        )
        if can_auto_start:
            started_caps, fail_rc = _try_auto_start_installed_model(
                initial_root_url=root_url,
                port=port,
                resolved_key=resolved_key,
                model=model,
                env_map=env_map,
                root=root,
                probe_fn=probe_fn,
                auto_start_fn=auto_start_fn,
                err_stream=err_stream,
            )
            if started_caps is not None:
                caps = started_caps
            elif fail_rc is not None:
                return fail_rc
            else:
                err_stream.write(f"polystrata: {exc.message}\n")
                return exc.exit_code
        else:
            err_stream.write(f"polystrata: {exc.message}\n")
            return exc.exit_code

    plan = prepare_launch(
        spec.name,
        caps,
        base_env=env,
        extra_args=extra_args,
        executable=resolved_exe,
    )
    if dry_run:
        redacted = plan_to_redacted_dict(plan)
        if as_json:
            out_stream.write(json.dumps(redacted, indent=2) + "\n")
        else:
            out_stream.write(
                f"Agent:  {redacted['agent']} ({redacted['executable']})\n"
                f"Server: {redacted['server']['root_url']}  model={redacted['server']['model_id']}  "
                f"context={redacted['budget']['context']}\n"
                f"Argv:   {redacted['argv']}\n"
                f"Env:    {json.dumps(redacted['env_overrides'], sort_keys=True)}\n"
            )
        return 0

    try:
        if plan.claude_settings_override is not None:
            with _ephemeral_claude_settings_file(plan.claude_settings_override) as settings_path:
                run_argv = [plan.argv[0], "--settings", str(settings_path), *plan.argv[1:]]
                if runner is not None:
                    proc = runner(run_argv, env=plan.env, **windows_passthrough_kwargs())
                else:
                    proc = subprocess.run(run_argv, env=plan.env, **windows_passthrough_kwargs())
        else:
            if runner is not None:
                proc = runner(plan.argv, env=plan.env, **windows_passthrough_kwargs())
            else:
                proc = subprocess.run(plan.argv, env=plan.env, **windows_passthrough_kwargs())
        return int(getattr(proc, "returncode", 0))
    except KeyboardInterrupt:
        return 130


def run_agent_cli(
    agent_name: str,
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    runner: Callable[..., Any] | None = None,
    probe_fn: Callable[..., ServerCapabilities] = probe_server,
    auto_start_fn: Callable[..., Any] | None = None,
    terminal_root: Path | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """Parse CLI flags for an agent subcommand and invoke :func:`launch_agent`."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    spec = get_agent(agent_name)
    if spec is None:
        known = ", ".join(a.name for a in list_agents())
        err_stream.write(f"polystrata: unknown agent {agent_name!r} (available: {known})\n")
        return 2

    try:
        parsed = _parse_agent_args(argv)
    except ProbeError as exc:
        err_stream.write(f"polystrata: {exc.message}\n")
        return exc.exit_code

    if parsed.show_help:
        out_stream.write(_format_agent_help(spec))
        return 0

    return launch_agent(
        spec.name,
        url=parsed.url,
        port=parsed.port,
        api_key=parsed.api_key,
        model=parsed.model,
        extra_args=parsed.extra_args,
        dry_run=parsed.dry_run,
        no_auto_start=parsed.no_auto_start,
        as_json=parsed.as_json,
        env=env,
        which=which,
        runner=runner,
        probe_fn=probe_fn,
        auto_start_fn=auto_start_fn,
        terminal_root=terminal_root,
        stdout=out_stream,
        stderr=err_stream,
    )
