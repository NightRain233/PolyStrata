"""CLI dispatch, backward compatibility, and repository guard tests for `terminal/polystrata.py`."""
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

import polystrata  # noqa: E402
from polystrata_cli import product_version  # noqa: E402
from polystrata_cli.agents import _AGENTS, _ALIASES, AgentSpec, LaunchPlan  # noqa: E402


class TestPolystrataCliDispatch(unittest.TestCase):
    def test_version_flag(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = polystrata.main(["--version"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), f"PolyStrata {product_version()}")

    def test_list_models_backward_compatibility(self) -> None:
        with mock.patch.object(polystrata, "list_models", return_value=0) as m_list, mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify:
            rc = polystrata.main(["--list-models", "--port", "8085", "--api-key", "k1"])
        self.assertEqual(rc, 0)
        m_list.assert_called_once_with(8085, "k1")
        m_notify.assert_called_once()

    def test_agent_subcommands_and_passthrough_dispatch(self) -> None:
        for cmd in ("claude", "claude-code", "codex", "opencode"):
            with self.subTest(cmd=cmd):
                order: list[str] = []

                def _notify(c, *, as_json=False):
                    order.append(f"notify:{c}:{as_json}")

                def _run_agent(c, sub):
                    order.append(f"run:{c}")
                    return 0

                with mock.patch("polystrata_cli.run_agent_cli", side_effect=_run_agent) as m_agent, mock.patch.object(
                    polystrata, "_notify_update_safe", side_effect=_notify
                ):
                    rc = polystrata.main([cmd, "--port", "8082", "-p", "hi", "--", "--json"])
                self.assertEqual(rc, 0)
                m_agent.assert_called_once_with(cmd, ["--port", "8082", "-p", "hi", "--", "--json"])
                # Notification runs BEFORE agent dispatch; --json after `--` is not PolyStrata's --json
                self.assertEqual(order, [f"notify:{cmd.lower()}:False", f"run:{cmd}"])

        # --dry-run --json sets as_json=True; exec --json without --dry-run keeps as_json=False
        with mock.patch("polystrata_cli.run_agent_cli", return_value=0), mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify:
            polystrata.main(["codex", "--dry-run", "--json"])
            m_notify.assert_called_once_with("codex", as_json=True)
        with mock.patch("polystrata_cli.run_agent_cli", return_value=0), mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify2:
            polystrata.main(["codex", "exec", "--json", "hi"])
            m_notify2.assert_called_once_with("codex", as_json=False)

    def test_help_flags_do_not_trigger_update_notification(self) -> None:
        for argv in (["doctor", "--help"], ["claude", "--help"], ["codex", "-h"]):
            with self.subTest(argv=argv):
                target = "polystrata_cli.run_doctor_cli" if argv[0] == "doctor" else "polystrata_cli.run_agent_cli"
                with mock.patch(target, return_value=0), mock.patch.object(polystrata, "_notify_update_safe") as m_n:
                    self.assertEqual(polystrata.main(argv), 0)
                m_n.assert_not_called()

    def test_doctor_and_update_dispatch(self) -> None:
        with mock.patch("polystrata_cli.run_doctor_cli", return_value=0) as m_doc, mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify:
            rc = polystrata.main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        m_doc.assert_called_once_with(["--json"])
        m_notify.assert_called_once_with("doctor", as_json=True)

        with mock.patch("polystrata_cli.run_update_cli", return_value=0) as m_upd, mock.patch.object(
            polystrata, "_notify_update_safe"
        ) as m_notify:
            rc = polystrata.main(["update", "--check"])
        self.assertEqual(rc, 0)
        m_upd.assert_called_once()
        self.assertEqual(m_upd.call_args.args[0], ["--check"])
        m_notify.assert_not_called()

    def test_dynamic_registered_agent_routes_without_modifying_dispatcher(self) -> None:
        spec = AgentSpec(
            name="pi",
            executable="pi",
            display_name="Pi Agent",
            install_url="https://example.invalid/pi",
            install_cmd="npm install -g pi",
            builder=lambda s, b, e, a, x: LaunchPlan("pi", x, [x, *a], dict(e), s, b),
        )
        from polystrata_cli.agents import register_agent

        register_agent(spec)
        try:
            with mock.patch("polystrata_cli.run_agent_cli", return_value=0) as m_agent, mock.patch.object(
                polystrata, "_notify_update_safe"
            ):
                rc = polystrata.main(["pi", "--dry-run"])
            self.assertEqual(rc, 0)
            m_agent.assert_called_once_with("pi", ["--dry-run"])
        finally:
            _AGENTS.pop("pi", None)
            _ALIASES.pop("pi", None)

    def test_missing_model_in_legacy_mode_errors_with_exit_2(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            with mock.patch.object(polystrata, "_attach_running_server", return_value=None), mock.patch(
                "sys.stderr", io.StringIO()
            ):
                polystrata.main(["chat"])
        self.assertEqual(ctx.exception.code, 2)

    def test_wmi_guard_and_naming_invariants(self) -> None:
        sys.path.insert(0, str(TERMINAL_DIR / "tests" / "terminal"))
        sys.path.insert(0, str(TERMINAL_DIR / "tools"))
        import polystrata_names  # noqa: E402
        import test_wmi_guard  # noqa: E402

        self.assertIsNone(test_wmi_guard.guard_problem(TERMINAL_DIR / "polystrata.py"))
        self.assertIsNone(test_wmi_guard.guard_problem(TERMINAL_DIR / "polystrata_cli" / "__init__.py"))

        checked = [TERMINAL_DIR / "polystrata.py", *sorted((TERMINAL_DIR / "polystrata_cli").glob("*.py"))]
        for path in checked:
            text = path.read_text(encoding="utf-8")
            self.assertEqual(
                polystrata_names.rename(text),
                text,
                f"Standalone product name violation in {path.relative_to(TERMINAL_DIR)}",
            )


if __name__ == "__main__":
    unittest.main()
