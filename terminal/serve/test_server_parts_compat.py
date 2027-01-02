"""Compatibility checks for subsystems extracted from serve/server.py into serve/server_parts/.

Verifies:
- Every extracted key symbol remains importable from `serve.server` and preserves object identity
  with its defining `serve.server_parts.*` module.
- `mock.patch("serve.server.*")` calls take effect inside the extracted modules (`body_limit` inside
  `http_handler`, `lan_addresses` and `_main` inside `launcher`).
- Direct script execution (`python3 terminal/serve/server.py --help`) and module execution
  (`PYTHONPATH=terminal python3 -m serve.server --help`) both exit 0 cleanly.
"""
from __future__ import annotations

import ast
import http.client
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import server  # noqa: E402
from serve.server_parts import (  # noqa: E402
    base,
    http_handler,
    launcher,
    mcp_loop,
    script_guard,
    telemetry,
    think_budget,
    vision_engine,
)


class ServerPartsExports(unittest.TestCase):
    def test_key_symbols_remain_importable_and_identical(self):
        expected = [
            ("ScriptGuard", script_guard),
            ("ScriptVocab", script_guard),
            ("Vision", vision_engine),
            ("card_free_mib", vision_engine),
            ("openai_chunks", http_handler),
            ("structured_chunks", http_handler),
            ("anthropic_events", http_handler),
            ("body_limit", http_handler),
            ("make_handler", http_handler),
            ("lan_addresses", launcher),
            ("machine_ip", launcher),
            ("serve", launcher),
            ("_main", launcher),
            ("main", launcher),
            ("_StrataProgressTracker", telemetry),
            ("ConvCacheLog", telemetry),
            ("diagnose_bottleneck", telemetry),
            ("prompt_progress", telemetry),
            ("_THINK_BUDGET_INT32_MAX", think_budget),
            ("closed_with", think_budget),
            ("_kmp_lps", think_budget),
            ("_kmp_step", think_budget),
            ("_advance_think_budget_cfg", think_budget),
            ("budget_tokens", think_budget),
            ("run_with_mcp", mcp_loop),
        ]
        for name, mod in expected:
            with self.subTest(name=name, module=mod.__name__):
                self.assertTrue(hasattr(server, name), f"serve.server missing {name}")
                self.assertIs(getattr(server, name), getattr(mod, name))


class ServerPartsMockPatchCompat(unittest.TestCase):
    def test_body_limit_patch_takes_effect_in_http_handler(self):
        tok = server.ByteTokenizer()
        tpl = server.ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        svc = server.Service(server.MockEngine(tok, ["ok"]), tok, tpl)
        httpd = server.serve(svc, host="127.0.0.1", port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]

        payload = json.dumps({"messages": [{"role": "user", "content": "hello world"}]}).encode("utf-8")
        with mock.patch("serve.server.body_limit", return_value=4):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            self.addCleanup(conn.close)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
            )
            resp = conn.getresponse()
            resp.read()
        self.assertEqual(resp.status, 413)

    def test_lan_addresses_patch_takes_effect_in_launcher(self):
        with mock.patch("serve.server.lan_addresses", return_value=["192.0.2.42"]):
            self.assertEqual(server.machine_ip(), "192.0.2.42")
            self.assertEqual(launcher.machine_ip(), "192.0.2.42")
            self.assertIn("192.0.2.42", server.host_names_for("0.0.0.0"))
            self.assertIn("192.0.2.42", launcher.host_names_for("0.0.0.0"))

    def test_main_patch_takes_effect_in_launcher(self):
        with mock.patch("serve.server._main", return_value=77) as mocked_main, \
             mock.patch.dict(os.environ, {"STRATA_BLOCKING_CONSOLE": "1"}):
            rc = server.main(["--help"])
        self.assertEqual(rc, 77)
        mocked_main.assert_called_once()


class ServerEntryPointModes(unittest.TestCase):
    def test_script_and_module_help_both_exit_zero(self):
        server_py = ROOT / "serve" / "server.py"
        base_env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
        base_env["PYTHONDONTWRITEBYTECODE"] = "1"

        with tempfile.TemporaryDirectory() as tmp:
            script_res = subprocess.run(
                [sys.executable, str(server_py), "--help"],
                cwd=tmp,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(script_res.returncode, 0, script_res.stderr[-800:])
            self.assertIn("usage:", script_res.stdout)
            self.assertNotIn("ModuleNotFoundError", script_res.stderr)

            mod_env = {**base_env, "PYTHONPATH": str(ROOT)}
            mod_res = subprocess.run(
                [sys.executable, "-m", "serve.server", "--help"],
                cwd=tmp,
                env=mod_env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(mod_res.returncode, 0, mod_res.stderr[-800:])
            self.assertIn("usage:", mod_res.stdout)
            self.assertNotIn("ModuleNotFoundError", mod_res.stderr)
            self.assertNotIn("RuntimeWarning", mod_res.stderr)

    def test_script_and_module_main_avoid_split_brain(self):
        server_py = ROOT / "serve" / "server.py"
        base_env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
        base_env["PYTHONDONTWRITEBYTECODE"] = "1"

        script_probe = """
import importlib.util, sys
server_py = sys.argv[1]
sys.argv = [server_py, "--help"]
spec = importlib.util.spec_from_file_location("__main__", server_py)
mod = importlib.util.module_from_spec(spec)
sys.modules["__main__"] = mod
try:
    spec.loader.exec_module(mod)
except SystemExit as exc:
    assert exc.code == 0, exc.code
import serve
from serve.server import CVEC_STATE, SwitchFailed
from serve.server_parts.base import _srv
assert sys.modules["serve.server"] is mod
assert serve.server is mod
assert CVEC_STATE is mod.CVEC_STATE
assert SwitchFailed is mod.SwitchFailed
assert _srv() is mod
"""
        module_probe = """
import runpy, sys
seen = {}
orig_exit = sys.exit
def probe_exit(code=0):
    seen["main"] = sys.modules["__main__"]
    seen["serve_server"] = sys.modules.get("serve.server")
    orig_exit(code)
sys.exit = probe_exit
sys.argv = ["serve.server", "--help"]
try:
    runpy.run_module("serve.server", run_name="__main__", alter_sys=True)
except SystemExit as exc:
    assert exc.code == 0, exc.code
import serve
from serve.server import CVEC_STATE, SwitchFailed
from serve.server_parts.base import _srv
main_mod = seen["main"]
assert main_mod is not None
assert seen["serve_server"] is main_mod
assert sys.modules["serve.server"] is main_mod
assert serve.server is main_mod
assert CVEC_STATE is main_mod.CVEC_STATE
assert SwitchFailed is main_mod.SwitchFailed
assert _srv() is main_mod
"""
        with tempfile.TemporaryDirectory() as tmp:
            r_script = subprocess.run(
                [sys.executable, "-c", script_probe, str(server_py)],
                cwd=tmp,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_script.returncode, 0, r_script.stderr[-800:])

            r_mod = subprocess.run(
                [sys.executable, "-c", module_probe],
                cwd=tmp,
                env={**base_env, "PYTHONPATH": str(ROOT)},
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_mod.returncode, 0, r_mod.stderr[-800:])


class ServerPartsSrvHelperAndAudit(unittest.TestCase):
    def test_srv_helper_is_deduplicated(self):
        self.assertIs(vision_engine._srv, base._srv)
        self.assertIs(http_handler._srv, base._srv)
        self.assertIs(launcher._srv, base._srv)

    def test_srv_matches_exact_server_py_and_rejects_decoy_main(self):
        server_py = (ROOT / "serve" / "server.py").resolve()
        real_main = types.SimpleNamespace(__file__=str(server_py))
        saved_srv = sys.modules.pop("serve.server", None)
        saved_main = sys.modules.get("__main__")
        try:
            sys.modules["__main__"] = real_main
            self.assertIs(base._srv(), real_main)
        finally:
            if saved_main is not None:
                sys.modules["__main__"] = saved_main
            if saved_srv is not None:
                sys.modules["serve.server"] = saved_srv

        # Verify in a clean subprocess that decoy __main__.__file__ values ending in "server.py"
        # never hijack _srv() and instead load the real serve.server module.
        decoy_probe = """
import sys, types
from pathlib import Path
from serve.server_parts import base
expected = Path(sys.argv[1]).resolve()
for decoy_path in ("/tmp/test_server.py", "/tmp/mcp_fake_server.py", "/tmp/other/server.py"):
    sys.modules.pop("serve.server", None)
    decoy = types.SimpleNamespace(__file__=decoy_path)
    sys.modules["__main__"] = decoy
    got = base._srv()
    assert got is not decoy, f"decoy hijacked _srv(): {decoy_path}"
    assert Path(got.__file__).resolve() == expected, (got.__file__, expected)
"""
        env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run(
            [sys.executable, "-c", decoy_probe, str(server_py)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-800:])

    def test_no_debugger_audit_catches_srv_prefixed_spawns(self):
        from tests.terminal import test_no_debugger_children as audit

        for expr in (
            "_srv().popen('vision', ['strata-vision'])",
            "_srv().subprocess.run(['nvidia-smi'])",
            "_srv().subprocess.Popen(['strata'])",
            "_srv().lifeline.popen('vision', ['strata-vision'])",
            "_srv().os.system('echo hi')",
        ):
            with self.subTest(expr=expr):
                self.assertTrue(audit._is_spawn(ast.parse(expr, mode="eval").body))
        self.assertEqual(audit.spawn_sites().get("serve/server_parts/vision_engine.py"), 2)


if __name__ == "__main__":
    unittest.main()
