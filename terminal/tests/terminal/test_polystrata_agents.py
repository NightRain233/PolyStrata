"""Unit tests for PolyStrata server probing, context budgeting, and isolated Coding Agent launchers."""
from __future__ import annotations

import http.server
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from polystrata_cli.agents import (  # noqa: E402
    _AGENTS,
    _ALIASES,
    AgentSpec,
    LaunchPlan,
    compute_context_budget,
    get_agent,
    launch_agent,
    list_agents,
    prepare_launch,
    register_agent,
    run_agent_cli,
)
from polystrata_cli.probe import (  # noqa: E402
    ProbeError,
    ServerCapabilities,
    is_loopback_host,
    merge_no_proxy,
    probe_server,
    resolve_server_target,
)


class _MockServer:
    """Thread-backed local HTTP server bound to 127.0.0.1:0 for deterministic probe tests."""

    def __init__(self, routes: dict[str, tuple[int, object]], *, required_bearer: str | None = None) -> None:
        self.routes = routes
        self.required_bearer = required_bearer
        self.seen_paths: list[str] = []
        self.seen_headers: dict[str, dict[str, str]] = {}
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parent.seen_paths.append(self.path)
                parent.seen_headers[self.path] = {k.lower(): v for k, v in self.headers.items()}
                if parent.required_bearer and self.path != "/health":
                    auth = self.headers.get("Authorization", "")
                    if auth != f"Bearer {parent.required_bearer}":
                        body = json.dumps({"error": {"message": "unauthorized"}}).encode("utf-8")
                        self.send_response(401)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                status, payload = parent.routes.get(self.path, (404, {"error": "not found"}))
                if status in (301, 302, 307, 308) and isinstance(payload, str):
                    self.send_response(status)
                    self.send_header("Location", payload)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if isinstance(payload, bytes):
                    body = payload
                    ctype = "text/plain"
                elif isinstance(payload, str):
                    body = payload.encode("utf-8")
                    ctype = "text/plain"
                else:
                    body = json.dumps(payload).encode("utf-8")
                    ctype = "application/json"
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _MockServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _standard_routes(*, max_ctx: int = 131072, vision: bool = True, efforts: list[str] | None = None) -> dict[str, tuple[int, object]]:
    effs = ["low", "medium", "high"] if efforts is None else efforts
    return {
        "/health": (
            200,
            {
                "status": "ok",
                "service": "strata",
                "model": "qwen3.8-flash-next",
                "max_context": max_ctx,
                "images": vision,
                "loaded": True,
            },
        ),
        "/v1/models": (
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": "qwen3.8-flash-next",
                        "object": "model",
                        "status": {"value": "loaded"},
                        "aliases": ["qwen", "flash"],
                        "max_context_length": max_ctx,
                        "supported_reasoning_efforts": effs,
                        "architecture": {
                            "input_modalities": ["text", "image"] if vision else ["text"],
                            "output_modalities": ["text"],
                        },
                    },
                    {
                        "id": "qwen",
                        "alias_of": "qwen3.8-flash-next",
                        "status": {"value": "loaded"},
                        "max_context_length": max_ctx,
                        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                    },
                    {
                        "id": "flux-image-only",
                        "status": {"value": "loaded"},
                        "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]},
                    },
                ],
            },
        ),
        "/v1/status": (
            200,
            {
                "service": "strata",
                "model": "qwen3.8-flash-next",
                "loaded": True,
                "cache_max_tokens": max_ctx,
                "context": {"native": max_ctx},
                "vision": {"enabled": vision},
                "reasoning_effort": {"default_effort": "medium", "supported_efforts": effs},
                "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            },
        ),
    }


class TestProbeAndNoProxy(unittest.TestCase):
    def test_resolve_target_precedence_and_normalization(self) -> None:
        url, key = resolve_server_target(
            "HTTP://127.0.0.1:9090/V1/",
            None,
            "explicit-key",
            env={"POLYSTRATA_URL": "http://127.0.0.1:8081", "POLYSTRATA_API_KEY": "env-key"},
        )
        self.assertEqual(url, "http://127.0.0.1:9090")
        self.assertEqual(key, "explicit-key")

        url2, key2 = resolve_server_target(
            None,
            8088,
            None,
            env={"POLYSTRATA_URL": "http://127.0.0.1:7777", "POLYSTRATA_API_KEY": "ps-key", "STRATA_API_KEY": "st-key"},
        )
        self.assertEqual(url2, "http://127.0.0.1:8088")
        self.assertEqual(key2, "ps-key")

        url3, key3 = resolve_server_target(None, None, None, env={"STRATA_URL": "http://localhost:8090/v1", "STRATA_API_KEY": "st-key"})
        self.assertEqual(url3, "http://localhost:8090")
        self.assertEqual(key3, "st-key")

        url4, key4 = resolve_server_target(None, None, None, env={})
        self.assertEqual(url4, "http://127.0.0.1:8080")
        self.assertEqual(key4, "")

    def test_resolve_target_conflicts_and_validation(self) -> None:
        with self.assertRaises(ProbeError) as ctx:
            resolve_server_target("http://127.0.0.1:8080", 8080, None, env={})
        self.assertEqual(ctx.exception.exit_code, 2)

        for bad_url in ("ftp://127.0.0.1:8080", "http://127.0.0.1:99999", "http://127.0.0.1:0", "not-a-url"):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(ProbeError) as ctx2:
                    resolve_server_target(bad_url, None, None, env={})
                self.assertEqual(ctx2.exception.exit_code, 2)

    def test_loopback_and_no_proxy_merge(self) -> None:
        for host in ("localhost", "LOCALHOST", "127.0.0.1", "127.0.0.2", "::1", "[::1]"):
            self.assertTrue(is_loopback_host(host), host)
        for host in ("10.0.0.1", "example.com", "0.0.0.0", ""):
            self.assertFalse(is_loopback_host(host), host)

        orig = {"NO_PROXY": "corp.local, LocalHost,  ", "no_proxy": "internal.net,CORP.LOCAL"}
        merged = merge_no_proxy(orig, "http://127.0.0.2:8080")
        self.assertEqual(orig["NO_PROXY"], "corp.local, LocalHost,  ")
        self.assertEqual(merged["NO_PROXY"], merged["no_proxy"])
        parts = merged["NO_PROXY"].split(",")
        self.assertEqual(parts, ["corp.local", "LocalHost", "internal.net", "127.0.0.1", "::1", "127.0.0.2"])

        merged_v6 = merge_no_proxy({}, "http://[::1]:8080")
        self.assertEqual(merged_v6["NO_PROXY"], "127.0.0.1,localhost,::1")

    def test_probe_live_capabilities_and_proxy_immunity(self) -> None:
        with _MockServer(_standard_routes(max_ctx=131072, vision=True)) as srv:
            with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1", "HTTPS_PROXY": "http://127.0.0.1:1"}):
                caps = probe_server(srv.url)
        self.assertEqual(caps.model_id, "qwen3.8-flash-next")
        self.assertEqual(caps.max_context, 131072)
        self.assertTrue(caps.context_reported)
        self.assertTrue(caps.vision)
        self.assertTrue(caps.reasoning)
        self.assertEqual(caps.reasoning_efforts, ["low", "medium", "high"])
        self.assertEqual(caps.default_reasoning_effort, "medium")
        self.assertEqual(caps.available_models, ["qwen3.8-flash-next"])
        self.assertNotIn("flux-image-only", caps.available_models)

    def test_probe_model_alias_and_not_found(self) -> None:
        with _MockServer(_standard_routes()) as srv:
            caps = probe_server(srv.url, model_override="FLASH")
            self.assertEqual(caps.model_id, "qwen3.8-flash-next")
            with self.assertRaises(ProbeError) as ctx:
                probe_server(srv.url, model_override="nonexistent-model")
        self.assertEqual(ctx.exception.kind, "model_not_found")
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("qwen3.8-flash-next", ctx.exception.message)

    def test_probe_error_paths(self) -> None:
        dead_port = _unused_local_port()
        with self.assertRaises(ProbeError) as ctx:
            probe_server(f"http://127.0.0.1:{dead_port}", timeout=1.0)
        self.assertEqual(ctx.exception.kind, "unreachable")
        self.assertEqual(ctx.exception.exit_code, 3)

        with _MockServer({"/health": (200, {"service": "other-app"})}) as srv:
            with self.assertRaises(ProbeError) as ctx2:
                probe_server(srv.url)
        self.assertEqual(ctx2.exception.kind, "not_polystrata")
        self.assertEqual(ctx2.exception.exit_code, 3)

        with _MockServer({"/health": (200, "<html>not json</html>")}) as srv:
            with self.assertRaises(ProbeError) as ctx3:
                probe_server(srv.url)
        self.assertEqual(ctx3.exception.kind, "not_polystrata")

        with _MockServer(
            {"/health": (200, {"service": "strata", "loaded": False, "model": ""}), "/v1/models": (200, {"data": []})}
        ) as srv:
            with self.assertRaises(ProbeError) as ctx4:
                probe_server(srv.url)
        self.assertEqual(ctx4.exception.kind, "no_model_loaded")
        self.assertEqual(ctx4.exception.exit_code, 3)

        with _MockServer(_standard_routes(), required_bearer="top-secret") as srv:
            with self.assertRaises(ProbeError) as ctx5:
                probe_server(srv.url, api_key="wrong")
            self.assertEqual(ctx5.exception.kind, "auth_failed")
            self.assertEqual(ctx5.exception.exit_code, 4)
            ok = probe_server(srv.url, api_key="top-secret")
            self.assertEqual(ok.model_id, "qwen3.8-flash-next")

        with _MockServer(
            {
                "/health": (200, {"service": "strata", "loaded": True, "model": "qwen"}),
                "/v1/models": (503, {"error": {"message": "backend restarting"}}),
            }
        ) as srv:
            with self.assertRaises(ProbeError) as ctx6:
                probe_server(srv.url)
        self.assertEqual(ctx6.exception.kind, "server_error")
        self.assertEqual(ctx6.exception.exit_code, 3)

    def test_probe_health_no_auth_no_cross_host_redirect_and_unloaded_model_caps(self) -> None:
        routes = {
            "/health": (
                200,
                {
                    "service": "strata",
                    "loaded": True,
                    "model": "vision-reasoner",
                    "max_context": 131072,
                    "images": True,
                },
            ),
            "/v1/models": (
                200,
                {
                    "data": [
                        {
                            "id": "vision-reasoner",
                            "status": {"value": "loaded"},
                            "max_context_length": 131072,
                            "supported_reasoning_efforts": ["low", "high"],
                            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
                        },
                        {
                            "id": "text-only-preset",
                            "status": {"value": "unloaded"},
                            "max_context_length": 16384,
                            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                        },
                    ]
                },
            ),
            "/v1/status": (
                200,
                {
                    "service": "strata",
                    "model": "vision-reasoner",
                    "loaded": True,
                    "vision": {"enabled": True},
                    "reasoning_effort": {"default_effort": "high", "supported_efforts": ["low", "high"]},
                },
            ),
        }
        with _MockServer(routes, required_bearer="secret-xyz") as srv:
            caps = probe_server(srv.url, api_key="secret-xyz", model_override="text-only-preset")
            self.assertNotIn("authorization", srv.seen_headers["/health"])
            self.assertEqual(srv.seen_headers["/v1/models"].get("authorization"), "Bearer secret-xyz")
            self.assertEqual(srv.seen_headers["/v1/status"].get("authorization"), "Bearer secret-xyz")
        self.assertEqual(caps.model_id, "text-only-preset")
        self.assertEqual(caps.max_context, 16384)
        self.assertFalse(caps.vision)
        self.assertFalse(caps.reasoning)
        self.assertEqual(caps.reasoning_efforts, [])
        self.assertIsNone(caps.default_reasoning_effort)
        self.assertFalse(caps.loaded)

        with _MockServer({"/health": (302, "http://evil.example/health")}) as srv_redir:
            with self.assertRaises(ProbeError) as ctx:
                probe_server(srv_redir.url, api_key="secret-xyz")
        self.assertEqual(ctx.exception.kind, "unreachable")

    def test_probe_unreported_context_fallback(self) -> None:
        routes = {
            "/health": (200, {"service": "strata", "loaded": True, "model": "mini-model", "max_context": 0}),
            "/v1/models": (
                200,
                {
                    "data": [
                        {
                            "id": "mini-model",
                            "status": {"value": "loaded"},
                            "max_context_length": 0,
                            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                        }
                    ]
                },
            ),
            "/v1/status": (404, {"error": "not found"}),
        }
        with _MockServer(routes) as srv:
            caps = probe_server(srv.url)
        self.assertIsNone(caps.max_context)
        self.assertFalse(caps.context_reported)
        budget = compute_context_budget(caps.max_context)
        self.assertTrue(budget.is_fallback)
        self.assertEqual(budget.context, 32768)
        self.assertTrue(budget.simple_mode)


class TestContextBudget(unittest.TestCase):
    def test_windows_8k_to_256k(self) -> None:
        cases = [
            (None, 32768, 4096, True, True),
            (0, 32768, 4096, True, True),
            (8192, 8192, 2048, True, False),
            (32768, 32768, 4096, True, False),
            (65536, 65536, 8192, False, False),
            (131072, 131072, 16384, False, False),
            (262144, 262144, 16384, False, False),
        ]
        for raw, exp_ctx, exp_out, exp_simple, exp_fb in cases:
            with self.subTest(raw=raw):
                b = compute_context_budget(raw)
                self.assertEqual(b.context, exp_ctx)
                self.assertEqual(b.output_tokens, exp_out)
                self.assertEqual(b.input_tokens, exp_ctx - exp_out)
                self.assertLessEqual(b.output_tokens, b.context // 2)
                self.assertGreaterEqual(b.compact_threshold, 1024)
                self.assertLess(b.compact_threshold, b.input_tokens)
                self.assertGreaterEqual(b.compact_buffer, 1024)
                self.assertEqual(b.simple_mode, exp_simple)
                self.assertEqual(b.is_fallback, exp_fb)


class TestAgentLaunchers(unittest.TestCase):
    def test_claude_codex_opencode_zero_disk_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as fake_home_str:
            fake_home = Path(fake_home_str)
            base_env = {
                "HOME": str(fake_home),
                "XDG_CONFIG_HOME": str(fake_home / ".config"),
                "ANTHROPIC_API_KEY": "sk-ant-cloud-secret",
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
                "ANTHROPIC_AUTH_TOKEN": "old-tok",
                "CLAUDE_CODE_USE_BEDROCK": "1",
                "CLAUDE_CODE_USE_VERTEX": "1",
                "CLAUDE_CODE_USE_FOUNDRY": "1",
                "CLAUDE_CODE_OAUTH_TOKEN": "oauth-cloud",
                "ANTHROPIC_CUSTOM_HEADERS": "X-Foo: bar",
                "ANTHROPIC_BEDROCK_BASE_URL": "https://bedrock.invalid",
                "ANTHROPIC_VERTEX_BASE_URL": "https://vertex.invalid",
                "ANTHROPIC_FOUNDRY_API_KEY": "foundry-secret",
                "OPENAI_API_KEY": "sk-openai-cloud-secret",
                "OPENAI_BASE_URL": "https://api.openai.com/v1",
                "CODEX_API_KEY": "codex-cloud-secret",
                "OPENCODE_CONFIG": str(fake_home / "stale-opencode.json"),
                "OPENCODE_CONFIG_DIR": str(fake_home / "stale-dir"),
                "OPENCODE_API_KEY": "oc-cloud-secret",
                "GEMINI_API_KEY": "gem-secret",
                "GOOGLE_GENERATIVE_AI_API_KEY": "google-secret",
                "OPENROUTER_API_KEY": "or-secret",
                "NO_PROXY": "corp.internal",
            }
            with _MockServer(_standard_routes(max_ctx=32768, vision=True), required_bearer="local-secret-99") as srv:
                with mock.patch("tempfile.mkdtemp") as mkd:
                    # 1. Claude (and alias claude-code)
                    seen: dict[str, object] = {}

                    def _runner(argv, *, env, **kwargs):
                        seen["argv"] = list(argv)
                        seen["env"] = dict(env)
                        return type("P", (), {"returncode": 0})()

                    rc = run_agent_cli(
                        "claude-code",
                        ["--url", srv.url, "--api-key", "local-secret-99", "-p", "fix tests", "--", "--model", "passthrough"],
                        env=base_env,
                        which=lambda name: f"/fake/bin/{name}",
                        runner=_runner,
                    )
                    self.assertEqual(rc, 0)
                    self.assertEqual(seen["argv"], ["/fake/bin/claude", "-p", "fix tests", "--model", "passthrough"])
                    c_env = seen["env"]
                    assert isinstance(c_env, dict)
                    self.assertEqual(c_env["ANTHROPIC_BASE_URL"], srv.url)
                    self.assertNotIn("/v1", c_env["ANTHROPIC_BASE_URL"])
                    self.assertEqual(c_env["ANTHROPIC_AUTH_TOKEN"], "local-secret-99")
                    for stripped in (
                        "ANTHROPIC_API_KEY",
                        "CLAUDE_CODE_USE_BEDROCK",
                        "CLAUDE_CODE_USE_VERTEX",
                        "CLAUDE_CODE_USE_FOUNDRY",
                        "CLAUDE_CODE_OAUTH_TOKEN",
                        "ANTHROPIC_CUSTOM_HEADERS",
                        "ANTHROPIC_BEDROCK_BASE_URL",
                        "ANTHROPIC_VERTEX_BASE_URL",
                        "ANTHROPIC_FOUNDRY_API_KEY",
                    ):
                        self.assertNotIn(stripped, c_env, f"claude must strip {stripped}")
                    for var in (
                        "ANTHROPIC_MODEL",
                        "ANTHROPIC_SMALL_FAST_MODEL",
                        "ANTHROPIC_DEFAULT_SONNET_MODEL",
                        "ANTHROPIC_DEFAULT_OPUS_MODEL",
                        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                    ):
                        self.assertEqual(c_env[var], "qwen3.8-flash-next")
                    self.assertEqual(c_env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768")
                    self.assertEqual(c_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "4096")
                    self.assertEqual(c_env["CLAUDE_CODE_SIMPLE"], "1")
                    self.assertEqual(c_env["DISABLE_TELEMETRY"], "1")
                    self.assertIn("127.0.0.1", c_env["NO_PROXY"])
                    self.assertIn("corp.internal", c_env["no_proxy"])

                    # 2. Codex: 100% zero-disk via CLI `-c` overrides + private env vars (no CODEX_HOME)
                    codex_seen: dict[str, object] = {}

                    def _codex_runner(argv, *, env, **kwargs):
                        codex_seen["argv"] = list(argv)
                        codex_seen["env"] = dict(env)
                        return type("P", (), {"returncode": 7})()

                    rc_codex = launch_agent(
                        "codex",
                        url=srv.url,
                        api_key="local-secret-99",
                        extra_args=["--full-auto", "fix bug"],
                        env=base_env,
                        which=lambda name: f"/fake/bin/{name}",
                        runner=_codex_runner,
                    )
                    self.assertEqual(rc_codex, 7)
                    codex_argv = codex_seen["argv"]
                    codex_env = codex_seen["env"]
                    assert isinstance(codex_argv, list) and isinstance(codex_env, dict)
                    self.assertEqual(codex_argv[0], "/fake/bin/codex")
                    self.assertEqual(codex_argv[-2:], ["--full-auto", "fix bug"])
                    self.assertIn('model="qwen3.8-flash-next"', codex_argv)
                    self.assertIn('model_provider="polystrata"', codex_argv)
                    self.assertIn("model_context_window=32768", codex_argv)
                    self.assertIn(f'model_providers.polystrata.base_url="{srv.url}/v1"', codex_argv)
                    self.assertIn('model_providers.polystrata.wire_api="responses"', codex_argv)
                    self.assertIn('model_providers.polystrata.env_key="POLYSTRATA_API_KEY"', codex_argv)
                    self.assertIn("model_providers.polystrata.stream_idle_timeout_ms=600000", codex_argv)
                    self.assertIn('model_providers.polystrata.capabilities.remote_compaction="unsupported"', codex_argv)
                    self.assertNotIn("CODEX_HOME", codex_env)
                    for stripped in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_KEY"):
                        self.assertNotIn(stripped, codex_env, f"codex must strip {stripped}")
                    self.assertEqual(codex_env["POLYSTRATA_API_KEY"], "local-secret-99")
                    self.assertIn("127.0.0.1", codex_env["NO_PROXY"])

                    # 3. OpenCode: 100% zero-disk via OPENCODE_CONFIG_CONTENT inline JSON + nested providers.polystrata.models
                    oc_seen: dict[str, object] = {}

                    def _oc_runner(argv, *, env, **kwargs):
                        oc_seen["argv"] = list(argv)
                        oc_seen["env"] = dict(env)
                        raise KeyboardInterrupt()

                    rc_oc = launch_agent(
                        "opencode",
                        url=srv.url,
                        api_key="local-secret-99",
                        env=base_env,
                        which=lambda name: f"/fake/bin/{name}",
                        runner=_oc_runner,
                    )
                    self.assertEqual(rc_oc, 130)
                    oc_env = oc_seen["env"]
                    assert isinstance(oc_env, dict)
                    for stripped in (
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
                    ):
                        self.assertNotIn(stripped, oc_env, f"opencode must strip {stripped}")
                    cfg = json.loads(oc_env["OPENCODE_CONFIG_CONTENT"])
                    self.assertNotIn("models", cfg, "models must be nested under providers.polystrata.models")
                    self.assertEqual(cfg["model"], "polystrata/qwen3.8-flash-next")
                    self.assertEqual(cfg["small_model"], "polystrata/qwen3.8-flash-next")
                    self.assertIs(cfg["autoupdate"], False)
                    self.assertEqual(cfg["share"], "disabled")
                    provider = cfg["providers"]["polystrata"]
                    self.assertEqual(provider["settings"]["baseURL"], f"{srv.url}/v1")
                    self.assertEqual(provider["settings"]["apiKey"], "local-secret-99")
                    m_cfg = provider["models"]["qwen3.8-flash-next"]
                    self.assertEqual(m_cfg["name"], "qwen3.8-flash-next (PolyStrata, local)")
                    self.assertEqual(m_cfg["type"], "chat")
                    self.assertTrue(m_cfg["capabilities"]["tools"])
                    self.assertEqual(m_cfg["capabilities"]["input"], ["text", "image"])
                    self.assertEqual(m_cfg["capabilities"]["output"], ["text"])
                    self.assertEqual(
                        m_cfg["capabilities"]["reasoning"],
                        {"supported": True, "effort": ["low", "medium", "high"], "toggle": True, "default": "medium"},
                    )
                    self.assertEqual(m_cfg["compatibility"]["reasoningField"], "reasoning_content")
                    self.assertEqual(m_cfg["limit"]["context"], 32768)

                    # Zero temp directories created across all three built-in agents
                    mkd.assert_not_called()

            # Assert global user configs were NEVER touched
            self.assertFalse((fake_home / ".claude").exists())
            self.assertFalse((fake_home / ".codex").exists())
            self.assertFalse((fake_home / ".config" / "opencode").exists())

    def test_codex_toml_escaping_prevents_injection(self) -> None:
        caps = ServerCapabilities(
            root_url="http://127.0.0.1:8080",
            v1_url="http://127.0.0.1:8080/v1",
            api_key="",
            model_id='evil"\n[injected]\nx = "1',
            max_context=65536,
            context_reported=True,
            vision=False,
            reasoning=False,
        )
        plan = prepare_launch("codex", caps, base_env={})
        model_arg = next(a for a in plan.argv if a.startswith("model="))
        self.assertEqual(model_arg, r'model="evil\"\n[injected]\nx = \"1"')
        self.assertNotIn("\n", model_arg)

    def test_missing_cli_returns_127_without_creating_temp_dirs(self) -> None:
        err = io.StringIO()
        with mock.patch("tempfile.mkdtemp") as mkd:
            rc = launch_agent("codex", which=lambda _: None, stderr=err)
        self.assertEqual(rc, 127)
        mkd.assert_not_called()
        msg = err.getvalue()
        self.assertIn("codex", msg)
        self.assertIn("https://github.com/openai/codex", msg)
        self.assertIn("npm install -g @openai/codex", msg)

    def test_dry_run_json_redacts_api_key(self) -> None:
        secret = 'ps-live-"quoted"-secret-42'
        with _MockServer(_standard_routes(), required_bearer=secret) as srv:
            for agent in ("claude", "codex", "opencode"):
                with self.subTest(agent=agent):
                    out = io.StringIO()
                    rc = run_agent_cli(
                        agent,
                        ["--url", srv.url, "--api-key", secret, "--dry-run", "--json"],
                        env={},
                        which=lambda name: f"/fake/bin/{name}",
                        stdout=out,
                    )
                    self.assertEqual(rc, 0)
                    raw = out.getvalue()
                    self.assertNotIn(secret, raw)
                    self.assertNotIn("quoted", raw)
                    parsed = json.loads(raw)
                    self.assertEqual(parsed["agent"], agent)
                    self.assertTrue(parsed["server"]["api_key_set"])
                    self.assertNotIn("config_files", parsed)
                    if agent == "opencode":
                        oc_cfg = json.loads(parsed["env_overrides"]["OPENCODE_CONFIG_CONTENT"])
                        self.assertEqual(oc_cfg["providers"]["polystrata"]["settings"]["apiKey"], "<redacted>")

    def test_agent_json_flag_passed_through_without_dry_run(self) -> None:
        with _MockServer(_standard_routes()) as srv:
            seen: list[list[str]] = []

            def _runner(argv, *, env, **kwargs):
                seen.append(list(argv))
                return type("P", (), {"returncode": 0})()

            rc1 = run_agent_cli(
                "codex",
                ["--url", srv.url, "exec", "--json", "hello"],
                env={},
                which=lambda _: "/fake/bin/codex",
                runner=_runner,
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(seen[-1][-3:], ["exec", "--json", "hello"])

            rc2 = run_agent_cli(
                "codex",
                ["--url", srv.url, "--json", "exec", "hello"],
                env={},
                which=lambda _: "/fake/bin/codex",
                runner=_runner,
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(seen[-1][-3:], ["--json", "exec", "hello"])

    def test_extensible_registry_custom_agent(self) -> None:
        def _build_hermes(server, budget, base_env, extra_args, executable) -> LaunchPlan:
            env = dict(base_env)
            env["HERMES_BASE_URL"] = server.v1_url
            return LaunchPlan(
                agent="hermes",
                executable=executable,
                argv=[executable, *extra_args],
                env=env,
                server=server,
                budget=budget,
                env_overrides={"HERMES_BASE_URL": server.v1_url},
            )

        spec = AgentSpec(
            name="hermes",
            executable="hermes",
            display_name="Hermes Agent",
            install_url="https://example.invalid/hermes",
            install_cmd="pip install hermes",
            builder=_build_hermes,
            aliases=("hm",),
        )
        register_agent(spec)
        try:
            self.assertIs(get_agent("hermes"), spec)
            self.assertIs(get_agent("hm"), spec)
            self.assertIn(spec, list_agents())
            with _MockServer(_standard_routes()) as srv:
                called: list[tuple[list[str], str]] = []
                rc = run_agent_cli(
                    "hm",
                    ["--url", srv.url, "run", "task"],
                    env={},
                    which=lambda _: "/fake/bin/hermes",
                    runner=lambda argv, env, **kw: (
                        called.append((list(argv), env["HERMES_BASE_URL"])),
                        type("P", (), {"returncode": 0})(),
                    )[1],
                )
            self.assertEqual(rc, 0)
            self.assertEqual(called, [(["/fake/bin/hermes", "run", "task"], f"{srv.url}/v1")])
        finally:
            _AGENTS.pop("hermes", None)
            _ALIASES.pop("hm", None)


if __name__ == "__main__":
    unittest.main()
