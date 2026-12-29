"""Coding Agent registry and zero-disk process-isolated launchers for PolyStrata."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from strata_control.childenv import windows_passthrough_kwargs

from .probe import ProbeError, ServerCapabilities, merge_no_proxy, probe_server, resolve_server_target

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

    return LaunchPlan(
        agent="claude",
        executable=executable,
        argv=[executable, *extra_args],
        env=env,
        server=server,
        budget=budget,
        env_overrides=overrides,
        env_removed=removed,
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

    return {
        "agent": plan.agent,
        "executable": plan.executable,
        "argv": [_redact_secret(arg, secret) for arg in plan.argv],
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
    as_json: bool = False
    show_help: bool = False
    extra_args: list[str] = field(default_factory=list)


def _format_agent_help(spec: AgentSpec) -> str:
    return (
        f"usage: polystrata {spec.name} [--url URL | --port PORT] [--api-key KEY] [--model MODEL]\n"
        f"                  [--dry-run] [--json] [-- <{spec.executable} args...>]\n\n"
        f"{spec.description or f'Launch {spec.display_name} against a local PolyStrata server.'}\n\n"
        "PolyStrata options:\n"
        "  --url URL       PolyStrata server URL (default: POLYSTRATA_URL, STRATA_URL, or http://127.0.0.1:8080)\n"
        "  --port PORT     Local PolyStrata server port (mutually exclusive with --url)\n"
        "  --api-key KEY   Bearer token (default: POLYSTRATA_API_KEY or STRATA_API_KEY)\n"
        "  --model MODEL   Override the model ID reported by the server\n"
        "  --dry-run       Print the isolated launch configuration without starting the agent\n"
        "  --json          With --dry-run, emit redacted JSON\n"
        f"  -- ...          Pass all following arguments verbatim to `{spec.executable}`\n"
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


def launch_agent(
    agent_name: str,
    *,
    url: str | None = None,
    port: int | None = None,
    api_key: str | None = None,
    model: str | None = None,
    extra_args: Sequence[str] = (),
    dry_run: bool = False,
    as_json: bool = False,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    runner: Callable[..., Any] | None = None,
    probe_fn: Callable[..., ServerCapabilities] = probe_server,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """Resolve CLI, probe server, prepare isolated zero-disk launch plan, and execute (or dry-run)."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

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
        caps = probe_fn(root_url, api_key=resolved_key, model_override=model)
    except ProbeError as exc:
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
        as_json=parsed.as_json,
        env=env,
        which=which,
        runner=runner,
        probe_fn=probe_fn,
        stdout=out_stream,
        stderr=err_stream,
    )
