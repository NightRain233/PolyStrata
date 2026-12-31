#!/usr/bin/env python3
"""Offline unit tests for examples/realtime-demo/agent_bridge.py (stdlib only)."""
from __future__ import annotations

import http.client
import importlib.util
import io
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().with_name("agent_bridge.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("agent_bridge", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["agent_bridge"] = module
    spec.loader.exec_module(module)
    return module


bridge = _load_module()


class _BridgeTestCase(unittest.TestCase):
    def start_bridge(self, **kwargs):
        kwargs.setdefault("host", "127.0.0.1")
        kwargs.setdefault("port", 0)
        kwargs.setdefault("quiet", True)
        config = bridge.BridgeConfig(**kwargs)
        server = bridge.create_server(config)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2.0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        host, port = server.server_address[:2]
        return server, host, port

    def request(
        self,
        host: str,
        port: int,
        method: str,
        path: str,
        body: bytes | dict | None = None,
        headers: dict[str, str] | None = None,
        content_length_override: str | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        try:
            req_headers = dict(headers or {})
            payload = b""
            if isinstance(body, dict):
                payload = json.dumps(body).encode("utf-8")
                req_headers.setdefault("Content-Type", "application/json")
            elif isinstance(body, bytes):
                payload = body
            if content_length_override is not None:
                req_headers["Content-Length"] = content_length_override
            elif body is not None:
                req_headers["Content-Length"] = str(len(payload))
            conn.request(method, path, body=payload if content_length_override is None else None, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, data
        finally:
            conn.close()

    def request_json(self, *args, **kwargs):
        status, headers, raw = self.request(*args, **kwargs)
        parsed = json.loads(raw.decode("utf-8")) if raw else {}
        return status, headers, parsed


class TestCliAndConfig(unittest.TestCase):
    def test_reject_non_loopback_host(self):
        stderr = io.StringIO()
        with mock.patch.object(sys, "stderr", stderr):
            rc = bridge.main(["--host", "0.0.0.0", "--port", "0"])
        self.assertNotEqual(rc, 0)
        self.assertIn("non-loopback", stderr.getvalue().lower())

    def test_reject_invalid_sandbox(self):
        stderr = io.StringIO()
        with mock.patch.object(sys, "stderr", stderr):
            rc = bridge.main(["--sandbox", "invalid-mode"])
        self.assertNotEqual(rc, 0)
        self.assertIn("sandbox", stderr.getvalue().lower())

    def test_reject_missing_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist"
            with self.assertRaises(ValueError):
                bridge.BridgeConfig(cwd=missing)

    def test_timeout_clamped_to_one_second(self):
        cfg = bridge.BridgeConfig(timeout=0.01)
        self.assertEqual(cfg.timeout, 1.0)


class TestHttpCorsAuthAndValidation(_BridgeTestCase):
    def test_health_and_cors_allow_reject(self):
        _, host, port = self.start_bridge(backend="echo")

        # No Origin header allowed
        status, headers, data = self.request_json(host, port, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["backend"], "echo")
        self.assertTrue(data["async_default"])
        self.assertFalse(data["auth_required"])
        self.assertNotIn("access-control-allow-origin", headers)

        # Allowed loopback origins echoed verbatim (never '*')
        for origin in ("http://127.0.0.1:8080", "http://localhost:8088"):
            status, headers, _ = self.request_json(
                host, port, "GET", "/health", headers={"Origin": origin}
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("access-control-allow-origin"), origin)
            self.assertNotEqual(headers.get("access-control-allow-origin"), "*")

            opt_status, opt_headers, _ = self.request(
                host, port, "OPTIONS", "/tool", headers={"Origin": origin}
            )
            self.assertEqual(opt_status, 204)
            self.assertEqual(opt_headers.get("access-control-allow-origin"), origin)
            self.assertIn("X-Bridge-Token", opt_headers.get("access-control-allow-headers", ""))
            self.assertIn("Authorization", opt_headers.get("access-control-allow-headers", ""))
            self.assertEqual(opt_headers.get("access-control-max-age"), "600")

        # Disallowed origins rejected on both OPTIONS and API calls
        for bad_origin in ("https://evil.example", "http://127.0.0.1.evil.example", "null"):
            status, headers, _ = self.request_json(
                host, port, "GET", "/health", headers={"Origin": bad_origin}
            )
            self.assertEqual(status, 403)
            self.assertNotIn("access-control-allow-origin", headers)

            opt_status, opt_headers, _ = self.request(
                host, port, "OPTIONS", "/tool", headers={"Origin": bad_origin}
            )
            self.assertEqual(opt_status, 403)
            self.assertNotIn("access-control-allow-origin", opt_headers)

            post_status, _, _ = self.request_json(
                host,
                port,
                "POST",
                "/tool",
                body={"name": "list_agent_tasks", "arguments": {}},
                headers={"Origin": bad_origin},
            )
            self.assertEqual(post_status, 403)

    def test_optional_token_auth(self):
        secret = "test-secret-token-value"
        _, host, port = self.start_bridge(backend="echo", token=secret)

        # /health reports auth_required=True without exposing token
        status, _, health = self.request_json(host, port, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["auth_required"])

        # Missing or wrong token -> 401
        for bad_hdrs in (
            {},
            {"X-Bridge-Token": "wrong"},
            {"Authorization": "Bearer wrong"},
            {"Authorization": "Basic abc"},
        ):
            status, _, _ = self.request_json(host, port, "GET", "/jobs", headers=bad_hdrs)
            self.assertEqual(status, 401)
            status, _, _ = self.request_json(
                host,
                port,
                "POST",
                "/tool",
                body={"name": "list_agent_tasks", "arguments": {}},
                headers=bad_hdrs,
            )
            self.assertEqual(status, 401)

        # Valid X-Bridge-Token -> 200
        status, _, data = self.request_json(
            host, port, "GET", "/jobs", headers={"X-Bridge-Token": secret}
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["jobs"], [])

        # Valid Authorization: Bearer -> 200
        status, _, data = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={"name": "list_agent_tasks", "arguments": {}},
            headers={"Authorization": f"Bearer {secret}"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ok")

        # OPTIONS preflight with allowed local origin still succeeds without token
        status, _, _ = self.request(
            host, port, "OPTIONS", "/tool", headers={"Origin": "http://127.0.0.1:8088"}
        )
        self.assertEqual(status, 204)

    def test_request_validation_errors(self):
        _, host, port = self.start_bridge(backend="echo")

        # Invalid JSON
        status, _, data = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body=b"{not json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_json")

        # Oversized body (>1 MiB)
        status, _, data = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body=None,
            headers={"Content-Type": "application/json"},
            content_length_override=str(bridge.MAX_BODY_BYTES + 1),
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "body_too_large")

        # Empty task
        status, _, data = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={"name": "run_local_agent_task", "arguments": {"task": "   "}},
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_task")

        # Oversized task
        status, _, data = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={
                "name": "run_local_agent_task",
                "arguments": {"task": "x" * (bridge.MAX_TASK_CHARS + 1)},
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "task_too_long")

        # Unknown tool
        status, _, data = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={"name": "nope_tool", "arguments": {}},
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "unknown_tool")
        self.assertEqual(data["name"], "nope_tool")

        # Missing arguments field
        status, _, data = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={"name": "list_agent_tasks"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_arguments")

        # Non-existent job -> 404
        status, _, data = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={"name": "get_agent_task_status", "arguments": {"job_id": "missing"}},
        )
        self.assertEqual(status, 404)
        self.assertEqual(data["status"], "not_found")
        self.assertEqual(data["job_id"], "missing")

    def test_get_agent_task_status_job_id_and_task_id_alias(self):
        _, host, port = self.start_bridge(backend="echo", async_default=False)

        status, _, created = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={"name": "run_local_agent_task", "arguments": {"task": "alias check"}},
        )
        self.assertEqual(status, 200)
        job_id = created["job_id"]

        for args in (
            {"job_id": job_id},
            {"job_id": f"  {job_id}  "},
            {"task_id": job_id},
            {"job_id": "", "task_id": job_id},
            {"job_id": "   ", "task_id": f"  {job_id}  "},
        ):
            with self.subTest(valid_args=args):
                s, _, rec = self.request_json(
                    host,
                    port,
                    "POST",
                    "/tool",
                    body={"name": "get_agent_task_status", "arguments": args},
                )
                self.assertEqual(s, 200)
                self.assertEqual(rec["job_id"], job_id)
                self.assertEqual(rec["status"], "completed")
                self.assertEqual(rec["stdout"], "[echo] alias check")

        # Legacy alias for non-existent job -> 404 with trimmed job_id
        s, _, missing = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={"name": "get_agent_task_status", "arguments": {"task_id": "  missing-id  "}},
        )
        self.assertEqual(s, 404)
        self.assertEqual(missing["status"], "not_found")
        self.assertEqual(missing["job_id"], "missing-id")

        # Missing, blank, or non-string job_id and task_id -> 400
        for bad_args in (
            {},
            {"job_id": ""},
            {"job_id": "   "},
            {"task_id": ""},
            {"task_id": "   "},
            {"job_id": "", "task_id": "   "},
            {"job_id": 123},
            {"task_id": 456},
            {"job_id": None, "task_id": ["not-a-str"]},
        ):
            with self.subTest(invalid_args=bad_args):
                s, _, err = self.request_json(
                    host,
                    port,
                    "POST",
                    "/tool",
                    body={"name": "get_agent_task_status", "arguments": bad_args},
                )
                self.assertEqual(s, 400)
                self.assertEqual(err["error"], "invalid_job_id")
                self.assertIn("task_id", err["message"])


class TestEchoAndEviction(_BridgeTestCase):
    def test_echo_async_lifecycle(self):
        _, host, port = self.start_bridge(backend="echo")

        status, _, started = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={
                "name": "run_local_agent_task",
                "call_id": "call-123",
                "arguments": {"task": "check status"},
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(started["status"], "started")
        self.assertEqual(started["backend"], "echo")
        self.assertEqual(started["task"], "check status")
        job_id = started["job_id"]

        # Poll get_agent_task_status until completed
        final = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            s, _, rec = self.request_json(
                host,
                port,
                "POST",
                "/tool",
                body={"name": "get_agent_task_status", "arguments": {"job_id": job_id}},
            )
            self.assertEqual(s, 200)
            if rec["status"] == "completed":
                final = rec
                break
            time.sleep(0.02)
        self.assertIsNotNone(final)
        self.assertEqual(final["exit_code"], 0)
        self.assertEqual(final["stdout"], "[echo] check status")
        self.assertEqual(final["call_id"], "call-123")

        # GET /jobs/<id>
        s, _, job_get = self.request_json(host, port, "GET", f"/jobs/{job_id}")
        self.assertEqual(s, 200)
        self.assertEqual(job_get["job_id"], job_id)
        self.assertEqual(job_get["status"], "completed")

        # list_agent_tasks
        s, _, listed = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={"name": "list_agent_tasks", "arguments": {"limit": 10}},
        )
        self.assertEqual(s, 200)
        self.assertEqual(listed["status"], "ok")
        self.assertEqual(listed["jobs"][0]["job_id"], job_id)

    def test_echo_sync_modes(self):
        # Per-call sync in arguments
        _, host, port = self.start_bridge(backend="echo")
        s, _, res = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={
                "name": "run_local_agent_task",
                "arguments": {"task": "hello sync", "sync": True},
            },
        )
        self.assertEqual(s, 200)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["stdout"], "[echo] hello sync")

        # Top-level sync flag
        s, _, res = self.request_json(
            host,
            port,
            "POST",
            "/tool",
            body={
                "name": "run_local_agent_task",
                "sync": True,
                "arguments": {"task": "top sync"},
            },
        )
        self.assertEqual(s, 200)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["stdout"], "[echo] top sync")

        # Server --sync-default (async_default=False)
        _, shost, sport = self.start_bridge(backend="echo", async_default=False)
        s, _, health = self.request_json(shost, sport, "GET", "/health")
        self.assertEqual(s, 200)
        self.assertFalse(health["async_default"])
        s, _, res = self.request_json(
            shost,
            sport,
            "POST",
            "/tool",
            body={"name": "run_local_agent_task", "arguments": {"task": "default sync"}},
        )
        self.assertEqual(s, 200)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["stdout"], "[echo] default sync")

    def test_bounded_job_eviction(self):
        _, host, port = self.start_bridge(backend="echo", async_default=False, max_jobs=3)
        job_ids = []
        for idx in range(5):
            s, _, res = self.request_json(
                host,
                port,
                "POST",
                "/tool",
                body={"name": "run_local_agent_task", "arguments": {"task": f"job-{idx}"}},
            )
            self.assertEqual(s, 200)
            job_ids.append(res["job_id"])

        s, _, listed = self.request_json(host, port, "GET", "/jobs")
        self.assertEqual(s, 200)
        kept = [j["job_id"] for j in listed["jobs"]]
        self.assertEqual(kept, list(reversed(job_ids[-3:])))

        # Evicted oldest jobs return 404
        s, _, _ = self.request_json(host, port, "GET", f"/jobs/{job_ids[0]}")
        self.assertEqual(s, 404)


class TestSubprocessBackends(_BridgeTestCase):
    def _write_fake_bin(self, directory: Path, name: str, body: str) -> str:
        script = directory / name
        script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        return str(script)

    def test_codex_argv_cwd_and_no_shell_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "repo"
            workdir.mkdir()
            injected_marker = workdir / "should_not_exist"
            fake_codex = self._write_fake_bin(
                Path(tmp),
                "fake_codex",
                "import json, os, sys\n"
                "print(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd()}))\n",
            )
            task = f"summarize; touch {injected_marker} ; rm -rf /"
            _, host, port = self.start_bridge(
                backend="codex",
                cwd=workdir,
                sandbox="read-only",
                codex_bin=fake_codex,
                async_default=False,
            )
            s, _, res = self.request_json(
                host,
                port,
                "POST",
                "/tool",
                body={"name": "run_local_agent_task", "arguments": {"task": task}},
            )
            self.assertEqual(s, 200)
            self.assertEqual(res["status"], "completed")
            self.assertFalse(injected_marker.exists())
            observed = json.loads(res["stdout"])
            self.assertEqual(
                observed["argv"],
                ["exec", "--sandbox", "read-only", "-C", str(workdir.resolve()), task],
            )
            self.assertEqual(observed["cwd"], str(workdir.resolve()))

    def test_claude_argv_cwd_and_shell_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp).resolve()
            task = "echo hi; rm -rf /"
            fake_proc = mock.Mock()
            fake_proc.communicate.return_value = (b"claude ok", b"")
            fake_proc.returncode = 0
            fake_proc.poll.return_value = 0

            cfg = bridge.BridgeConfig(
                backend="claude",
                cwd=workdir,
                claude_bin="custom-claude",
                async_default=False,
            )
            mgr = bridge.JobManager(cfg)
            with mock.patch.object(subprocess, "Popen", return_value=fake_proc) as popen_mock:
                res = mgr.run_sync(task)

            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["stdout"], "claude ok")
            popen_mock.assert_called_once()
            args, kwargs = popen_mock.call_args
            self.assertEqual(args[0], ["custom-claude", "-p", task])
            self.assertIs(kwargs["shell"], False)
            self.assertEqual(kwargs["cwd"], str(workdir))

    def test_codex_uses_shell_false_and_no_bypass_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp).resolve()
            cfg = bridge.BridgeConfig(
                backend="codex",
                cwd=workdir,
                sandbox="workspace-write",
                codex_bin="custom-codex",
                async_default=False,
            )
            argv = bridge.build_command(cfg, "run tests")
            self.assertEqual(
                argv,
                ["custom-codex", "exec", "--sandbox", "workspace-write", "-C", str(workdir), "run tests"],
            )
            self.assertFalse(any("bypass" in part for part in argv))

            fake_proc = mock.Mock()
            fake_proc.communicate.return_value = (b"x" * 20, b"e" * 20)
            fake_proc.returncode = 0
            fake_proc.poll.return_value = 0
            cfg_trunc = bridge.BridgeConfig(
                backend="codex",
                cwd=workdir,
                codex_bin="custom-codex",
                max_output_bytes=8,
                async_default=False,
            )
            mgr = bridge.JobManager(cfg_trunc)
            with mock.patch.object(subprocess, "Popen", return_value=fake_proc) as popen_mock:
                res = mgr.run_sync("run tests")
            self.assertIs(popen_mock.call_args.kwargs["shell"], False)
            self.assertEqual(res["stdout"], "x" * 8)
            self.assertTrue(res["stdout_truncated"])
            self.assertEqual(res["stderr"], "e" * 8)
            self.assertTrue(res["stderr_truncated"])

    def test_codex_skip_git_repo_check_flag(self):
        parser = bridge.build_parser()
        default_args = parser.parse_args([])
        self.assertFalse(default_args.skip_git_repo_check)
        opted_in_args = parser.parse_args(["--skip-git-repo-check"])
        self.assertTrue(opted_in_args.skip_git_repo_check)

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp).resolve()
            cfg_default = bridge.BridgeConfig(
                backend="codex",
                cwd=workdir,
                sandbox="workspace-write",
                codex_bin="custom-codex",
                skip_git_repo_check=default_args.skip_git_repo_check,
            )
            default_argv = bridge.build_command(cfg_default, "check repo")
            self.assertNotIn("--skip-git-repo-check", default_argv)
            self.assertEqual(
                default_argv,
                ["custom-codex", "exec", "--sandbox", "workspace-write", "-C", str(workdir), "check repo"],
            )

            cfg_skip = bridge.BridgeConfig(
                backend="codex",
                cwd=workdir,
                sandbox="workspace-write",
                codex_bin="custom-codex",
                skip_git_repo_check=opted_in_args.skip_git_repo_check,
            )
            skip_argv = bridge.build_command(cfg_skip, "check repo")
            self.assertEqual(
                skip_argv,
                [
                    "custom-codex",
                    "exec",
                    "--sandbox",
                    "workspace-write",
                    "--skip-git-repo-check",
                    "-C",
                    str(workdir),
                    "check repo",
                ],
            )

            cfg_claude = bridge.BridgeConfig(
                backend="claude",
                cwd=workdir,
                claude_bin="custom-claude",
                skip_git_repo_check=True,
            )
            self.assertEqual(bridge.build_command(cfg_claude, "check repo"), ["custom-claude", "-p", "check repo"])

    def test_subprocess_timeout_kills_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_claude = self._write_fake_bin(
                Path(tmp),
                "slow_claude",
                "import sys, time\n"
                "print('partial', flush=True)\n"
                "time.sleep(30)\n",
            )
            _, host, port = self.start_bridge(
                backend="claude",
                cwd=Path(tmp),
                claude_bin=fake_claude,
                timeout=1.0,
                async_default=False,
            )
            started = time.monotonic()
            s, _, res = self.request_json(
                host,
                port,
                "POST",
                "/tool",
                body={"name": "run_local_agent_task", "arguments": {"task": "hang forever"}},
            )
            elapsed = time.monotonic() - started
            self.assertEqual(s, 200)
            self.assertEqual(res["status"], "timed_out")
            self.assertTrue(res["timed_out"])
            self.assertLess(elapsed, 5.0)
            self.assertIn("timed out", res["error"].lower())


if __name__ == "__main__":
    unittest.main()
