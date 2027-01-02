"""Unit tests for opt-in exact `top_k` wire passthrough (`top_k=0` / `top_k > 64`) on `strata-poly`.

    python -m unittest serve.test_exact_top_k -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import runconfig  # noqa: E402
from serve import server as S  # noqa: E402
from serve.server import (  # noqa: E402
    StrataEngine,
    configured_exact_top_k,
    parse_exact_top_k,
    resolve_exact_top_k,
)
from serve.server_parts.http_api import (  # noqa: E402
    check_request_sampling,
    sampling_defaults_from_config,
)


STUB_ENGINE = r"""import sys
from pathlib import Path

log_path = Path(sys.argv[sys.argv.index("--wire-log") + 1])
batch = int(sys.argv[sys.argv.index("--batch") + 1]) if "--batch" in sys.argv else 0
if batch:
    print(f"INFO batch_slots={batch}", flush=True)
print("READY 4096 stop", flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if line == "QUIT":
        break
    if line.startswith(("GEN ", "BGEN ")):
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        parts = line.split()
        if parts[0] == "BGEN":
            slot = int(parts[1])
            print("T 42", flush=True)
            print("DONE 1 1 1 1 length", flush=True)
            print(f"BADM {slot} 0", flush=True)
        else:
            print("T 42", flush=True)
            print("DONE 1 1 1 1 length", flush=True)
"""


def _clean_env(**overrides: str) -> dict[str, str]:
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in ("STRATA_SERVE_EXACT_TOP_K", "STRATA_POLY_FAST_TOPP")
    }
    base.update(overrides)
    return base


class SamplingKeysExactTopK(unittest.TestCase):
    def keys(self, sampling: dict, **kw) -> list[str]:
        return StrataEngine.sampling_keys(sampling, **kw).split()

    def test_default_exact_top_k_false_is_unchanged(self):
        self.assertIn("top_k=1", self.keys({"temperature": 0.7, "top_k": 1}))
        self.assertIn("top_k=20", self.keys({"temperature": 0.7, "top_k": 20}))
        self.assertIn("top_k=64", self.keys({"temperature": 0.7, "top_k": 64}))
        self.assertIn("top_k=64", self.keys({"temperature": 0.7, "top_k": 0}))
        self.assertIn("top_k=64", self.keys({"temperature": 0.7, "top_k": 100}))
        self.assertIn("top_k=64", self.keys({"temperature": 0.7, "top_k": 2**40}))
        for bad in (-1, -100, True, False, 2.5, "20", None):
            self.assertFalse(
                [k for k in self.keys({"temperature": 0.7, "top_k": bad}) if k.startswith("top_k=")],
                bad,
            )

    def test_exact_top_k_true_emits_zero_and_large_values_capped_to_int32_max(self):
        self.assertIn("top_k=0", self.keys({"temperature": 0.7, "top_k": 0}, exact_top_k=True))
        self.assertIn("top_k=1", self.keys({"temperature": 0.7, "top_k": 1}, exact_top_k=True))
        self.assertIn("top_k=64", self.keys({"temperature": 0.7, "top_k": 64}, exact_top_k=True))
        self.assertIn("top_k=100", self.keys({"temperature": 0.7, "top_k": 100}, exact_top_k=True))
        self.assertIn(
            "top_k=2147483647",
            self.keys({"temperature": 0.7, "top_k": 2147483647}, exact_top_k=True),
        )
        self.assertIn(
            "top_k=2147483647",
            self.keys({"temperature": 0.7, "top_k": 2**40}, exact_top_k=True),
        )
        # Omitted or None top_k with exact_top_k=True and T>0 emits top_k=0 (prevents sampler.hpp default top_k=20)
        self.assertIn("top_k=0", self.keys({"temperature": 0.7}, exact_top_k=True))
        self.assertIn("top_k=0", self.keys({"temperature": 0.7, "top_k": None}, exact_top_k=True))
        for bad in (-1, -5, True, False, 2.5, "0"):
            self.assertFalse(
                [
                    k
                    for k in self.keys({"temperature": 0.7, "top_k": bad}, exact_top_k=True)
                    if k.startswith("top_k=")
                ],
                bad,
            )

    def test_exact_top_k_fails_closed_for_hy4_and_split(self):
        for kw in (
            {"hy4": True, "exact_top_k": True},
            {"split": True, "exact_top_k": True},
            {"hy4": True, "split": True, "exact_top_k": True},
        ):
            with self.subTest(kw=kw):
                self.assertIn("top_k=64", self.keys({"temperature": 0.7, "top_k": 0}, **kw))
                self.assertIn("top_k=64", self.keys({"temperature": 0.7, "top_k": 100}, **kw))
                self.assertIn("top_k=20", self.keys({"temperature": 0.7, "top_k": 20}, **kw))


class ExactTopKResolutionAndRestart(unittest.TestCase):
    def test_precedence_matrix_on_poly_engine(self):
        with mock.patch.dict(os.environ, _clean_env(), clear=True):
            # Unified sampling contract: exact_top_k defaults ON for strata-poly (opt-out via exact_top_k=False or env=0)
            self.assertEqual(resolve_exact_top_k(True), (True, False))

            # Explicit STRATA_SERVE_EXACT_TOP_K truthy values
            for on in ("1", "true", "TRUE", "yes", " on "):
                self.assertEqual(
                    resolve_exact_top_k(True, env={"STRATA_SERVE_EXACT_TOP_K": on}),
                    (True, False),
                    on,
                )

            # Explicit STRATA_SERVE_EXACT_TOP_K falsy or unknown values fail closed
            for off in ("0", "false", "NO", "off", "bogus", "2"):
                self.assertEqual(
                    resolve_exact_top_k(
                        True,
                        env={"STRATA_SERVE_EXACT_TOP_K": off, "STRATA_POLY_FAST_TOPP": "1"},
                    ),
                    (False, False),
                    off,
                )

            # Auto-couple with STRATA_POLY_FAST_TOPP=1 when STRATA_SERVE_EXACT_TOP_K is unset or blank
            self.assertEqual(
                resolve_exact_top_k(True, env={"STRATA_POLY_FAST_TOPP": "1"}),
                (True, False),
            )
            self.assertEqual(
                resolve_exact_top_k(
                    True,
                    env={"STRATA_SERVE_EXACT_TOP_K": "   ", "STRATA_POLY_FAST_TOPP": "true"},
                ),
                (True, False),
            )

            # Explicit exact_top_k bool overrides both env vars
            self.assertEqual(
                resolve_exact_top_k(
                    True,
                    exact_top_k=False,
                    env={"STRATA_SERVE_EXACT_TOP_K": "1", "STRATA_POLY_FAST_TOPP": "1"},
                ),
                (False, False),
            )
            self.assertEqual(
                resolve_exact_top_k(
                    True,
                    exact_top_k=True,
                    env={"STRATA_SERVE_EXACT_TOP_K": "0", "STRATA_POLY_FAST_TOPP": "0"},
                ),
                (True, False),
            )

    def test_env_dict_takes_priority_over_os_environ(self):
        # STRATA_SERVE_EXACT_TOP_K is a server-side toggle: explicit env overrides os.environ, else falls back
        with mock.patch.dict(
            os.environ,
            _clean_env(STRATA_SERVE_EXACT_TOP_K="1", STRATA_POLY_FAST_TOPP="1"),
            clear=True,
        ):
            self.assertEqual(resolve_exact_top_k(True), (True, False))
            self.assertEqual(
                resolve_exact_top_k(True, env={"STRATA_SERVE_EXACT_TOP_K": "0"}),
                (False, False),
            )
            self.assertEqual(
                resolve_exact_top_k(True, env={"UNRELATED": "1"}),
                (True, False),
            )

        with mock.patch.dict(
            os.environ,
            _clean_env(STRATA_SERVE_EXACT_TOP_K="0", STRATA_POLY_FAST_TOPP="0"),
            clear=True,
        ):
            self.assertEqual(
                resolve_exact_top_k(True, env={"STRATA_SERVE_EXACT_TOP_K": "1"}),
                (True, False),
            )
            self.assertEqual(
                resolve_exact_top_k(
                    True,
                    env={"STRATA_SERVE_EXACT_TOP_K": "", "STRATA_POLY_FAST_TOPP": "1"},
                ),
                (True, False),
            )

        # STRATA_POLY_FAST_TOPP=1 stays True; explicit env={} still uses strata-poly default True unless overridden off
        with mock.patch.dict(
            os.environ,
            _clean_env(STRATA_POLY_FAST_TOPP="1"),
            clear=True,
        ):
            self.assertEqual(resolve_exact_top_k(True, env=None), (True, False))
            self.assertEqual(resolve_exact_top_k(True, env={}), (True, False))
            self.assertEqual(resolve_exact_top_k(True, env={"STRATA_SERVE_EXACT_TOP_K": "0"}), (False, False))
            self.assertEqual(
                resolve_exact_top_k(True, env={"STRATA_POLY_FAST_TOPP": "1"}),
                (True, False),
            )

    def test_strata_engine_poly_detection_and_non_poly_fail_closed_warning(self):
        with mock.patch.dict(os.environ, _clean_env(), clear=True):
            # Poly binaries recognize exact_top_k
            for exe in (
                "strata-poly",
                "/opt/bin/strata-poly",
                "/opt/bin/strata-poly.exe",
                "strata-glm",
            ):
                eng = StrataEngine(exe, [], lazy=True)
                self.assertTrue(eng.poly_engine, exe)
                self.assertTrue(eng.exact_top_k, exe)

                eng_fast = StrataEngine(exe, [], env={"STRATA_POLY_FAST_TOPP": "1"}, lazy=True)
                self.assertTrue(eng_fast.exact_top_k, exe)

                eng_off = StrataEngine(
                    exe, [], env={"STRATA_POLY_FAST_TOPP": "1"}, lazy=True, exact_top_k=False
                )
                self.assertFalse(eng_off.exact_top_k, exe)

            # Non-poly binaries ALWAYS fail closed to False, and warn once if explicitly requested
            for exe in ("strata", "/opt/bin/strata.exe", "strata-split-4", "strata-hy4"):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    eng_default = StrataEngine(
                        exe, [], env={"STRATA_POLY_FAST_TOPP": "1"}, lazy=True
                    )
                self.assertFalse(eng_default.poly_engine, exe)
                self.assertFalse(eng_default.exact_top_k, exe)
                self.assertEqual(buf.getvalue(), "", exe)

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    eng_req = StrataEngine(exe, [], lazy=True, exact_top_k=True)
                self.assertFalse(eng_req.exact_top_k, exe)
                self.assertIn(
                    "[strata] exact_top_k is only supported by strata-poly; keeping top_k<=64 clamp",
                    buf.getvalue(),
                )

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    eng_env = StrataEngine(
                        exe, [], env={"STRATA_SERVE_EXACT_TOP_K": "1"}, lazy=True
                    )
                self.assertFalse(eng_env.exact_top_k, exe)
                self.assertIn(
                    "[strata] exact_top_k is only supported by strata-poly; keeping top_k<=64 clamp",
                    buf.getvalue(),
                )

    def test_restart_preserves_explicit_exact_top_k_and_warns_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / "stub.py"
            wire_log = root / "wire.log"
            script.write_text(STUB_ENGINE, encoding="utf-8")
            real_popen = S.subprocess.Popen

            def fake_popen(cmd, **kw):
                return real_popen([sys.executable, "-u", str(script), *cmd[1:]], **kw)

            with mock.patch.dict(os.environ, _clean_env(), clear=True), mock.patch.object(
                S.subprocess, "Popen", fake_popen
            ):
                eng_on = StrataEngine(
                    "strata-poly", ["--wire-log", str(wire_log)], exact_top_k=True
                )
                try:
                    self.assertTrue(eng_on.exact_top_k)
                    with mock.patch.dict(
                        os.environ, _clean_env(STRATA_SERVE_EXACT_TOP_K="0"), clear=True
                    ):
                        eng_on.restart(tries=1)
                    self.assertTrue(eng_on.exact_top_k)
                finally:
                    eng_on.close()

                eng_off = StrataEngine(
                    "strata-poly",
                    ["--wire-log", str(wire_log)],
                    env={"STRATA_POLY_FAST_TOPP": "1"},
                    exact_top_k=False,
                )
                try:
                    self.assertFalse(eng_off.exact_top_k)
                    with mock.patch.dict(
                        os.environ, _clean_env(STRATA_SERVE_EXACT_TOP_K="1"), clear=True
                    ):
                        eng_off.restart(tries=1)
                    self.assertFalse(eng_off.exact_top_k)
                finally:
                    eng_off.close()

                # Snapshotted child env with STRATA_SERVE_EXACT_TOP_K=0 stays False across restart()
                # even if os.environ["STRATA_POLY_FAST_TOPP"] is mutated to "1" later
                snap_env = _clean_env(STRATA_SERVE_EXACT_TOP_K="0")
                eng_snap = StrataEngine(
                    "strata-poly",
                    ["--wire-log", str(wire_log)],
                    env=snap_env,
                )
                try:
                    self.assertFalse(eng_snap.exact_top_k)
                    with mock.patch.dict(
                        os.environ, _clean_env(STRATA_POLY_FAST_TOPP="1"), clear=True
                    ):
                        eng_snap.restart(tries=1)
                    self.assertFalse(eng_snap.exact_top_k)
                finally:
                    eng_snap.close()

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    eng_non_poly = StrataEngine(
                        "strata", ["--wire-log", str(wire_log)], exact_top_k=True
                    )
                    try:
                        eng_non_poly.restart(tries=1)
                        self.assertFalse(eng_non_poly.exact_top_k)
                    finally:
                        eng_non_poly.close()
                self.assertEqual(
                    buf.getvalue().count(
                        "[strata] exact_top_k is only supported by strata-poly; keeping top_k<=64 clamp"
                    ),
                    1,
                )


class ExactTopKConfigValidationAndPlumbing(unittest.TestCase):
    def test_parse_and_configured_exact_top_k(self):
        self.assertIsNone(parse_exact_top_k(None))
        self.assertIs(parse_exact_top_k(True), True)
        self.assertIs(parse_exact_top_k(False), False)
        self.assertIsNone(configured_exact_top_k({}))
        self.assertIs(configured_exact_top_k({"exact_top_k": True}), True)
        self.assertIs(configured_exact_top_k({"exact_top_k": False}), False)
        for bad in ("yes", "true", "1", 1, 0, 1.0, [], {}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_exact_top_k(bad)
            with self.subTest(cfg_bad=bad), self.assertRaises(ValueError):
                configured_exact_top_k({"exact_top_k": bad})

    def test_runconfig_accepts_bool_and_rejects_non_bool(self):
        base = {"exe": "engine/strata-poly", "args": ["--model", "m.gguf"]}
        view = runconfig.view(base, "strata-qwen4.json")
        entry = next(k for k in view["keys"] if k["key"] == "exact_top_k")
        self.assertEqual(entry["kind"], "bool")
        self.assertIsNone(entry["value"])

        new_on, changed = runconfig.apply(base, {"exact_top_k": True})
        self.assertIs(new_on["exact_top_k"], True)
        self.assertEqual(changed, ["exact_top_k"])
        new_off, _ = runconfig.apply(new_on, {"exact_top_k": False})
        self.assertIs(new_off["exact_top_k"], False)
        new_unset, _ = runconfig.apply(new_off, {"exact_top_k": None})
        self.assertNotIn("exact_top_k", new_unset)

        for bad in ("yes", 1, 0, "true"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                runconfig.apply(base, {"exact_top_k": bad})

    def test_sampling_validators_still_accept_top_k_zero(self):
        self.assertEqual(sampling_defaults_from_config({"sampling": {"top_k": 0}})["top_k"], 0)
        req = {"temperature": 0.8, "top_p": 0.95, "top_k": 0}
        check_request_sampling(req)
        self.assertEqual(req["top_k"], 0)

    def test_main_rejects_non_bool_exact_top_k_in_config_json(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in ("yes", 1):
                bad_cfg = Path(td) / f"bad-{bad}.json"
                bad_cfg.write_text(json.dumps({"exact_top_k": bad}), encoding="utf-8")
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    S.main(["--engine", "mock", "--config", str(bad_cfg)])
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("exact_top_k", err.getvalue())

    def test_start_model_validates_and_forwards_exact_top_k(self):
        seen_kwargs: list[dict] = []

        class CaptureEngine:
            def __init__(self, exe, args, cwd=None, log=None, env=None, lazy=False, **kw):
                seen_kwargs.append({"exe": exe, "exact_top_k": kw.get("exact_top_k")})
                self.info = {}
                self.spawn = (exe, list(args), cwd, log, env, False, None)
                self.batch = 0

        cfg = {
            "exe": "/opt/strata-poly",
            "args": ["--model", "m.gguf", "--max-context", "4096"],
            "exact_top_k": True,
        }
        with mock.patch.object(S, "StrataEngine", CaptureEngine), mock.patch.object(
            S, "effort_end_args", lambda *a, **kw: None
        ), mock.patch.object(S, "resolve_effort_end", lambda *a, **kw: (False, None)), mock.patch.object(
            S, "configure_batch_telemetry_env", lambda *a, **kw: None
        ), mock.patch.object(S, "warn_budget_over_ram", lambda *a, **kw: None), mock.patch.object(
            S, "card_note", lambda *a, **kw: None
        ), mock.patch.object(S, "engine_arch_note", lambda *a, **kw: None), mock.patch.object(
            S, "igpu_split_warning", lambda *a, **kw: None
        ), mock.patch.object(S, "desktop_vram_note", lambda *a, **kw: None):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                S.start_model(cfg, tok=None, lazy=True)
            self.assertEqual(seen_kwargs, [{"exe": "/opt/strata-poly", "exact_top_k": True}])

            with self.assertRaises(SystemExit) as ctx:
                with contextlib.redirect_stdout(io.StringIO()):
                    S.start_model({**cfg, "exact_top_k": "yes"}, tok=None, lazy=True)
            self.assertIn("exact_top_k", str(ctx.exception))

            # start_replicas and start_split forward exact_top_k to every StrataEngine
            seen_kwargs.clear()
            rcfg = {**cfg, "gpu": [0, 1], "replicas": 2}
            with contextlib.redirect_stdout(io.StringIO()):
                S.start_replicas(rcfg, [[0], [1]], "/opt/strata-poly", [], lazy=True)
            self.assertEqual(
                seen_kwargs,
                [
                    {"exe": "/opt/strata-poly", "exact_top_k": True},
                    {"exe": "/opt/strata-poly", "exact_top_k": True},
                ],
            )

            seen_kwargs.clear()
            with tempfile.TemporaryDirectory() as td:
                scfg = {
                    **cfg,
                    "split_serve": {
                        "prefill_gpu": 0,
                        "decode_gpu": 1,
                        "dir": td,
                        "shared_arena": False,
                    },
                }
                from serve import split as split_mod
                spec = split_mod.split_spec(scfg)
                with contextlib.redirect_stdout(io.StringIO()):
                    S.start_split(scfg, spec, "/opt/strata-poly", [], lazy=True)
            self.assertEqual(
                seen_kwargs,
                [
                    {"exe": "/opt/strata-poly", "exact_top_k": True},
                    {"exe": "/opt/strata-poly", "exact_top_k": True},
                ],
            )

    def test_start_engine_or_fallback_rejects_bad_exact_top_k_without_fallback(self):
        started: list[str] = []

        class CaptureEngine:
            def __init__(self, exe, args, cwd=None, log=None, env=None, lazy=False, **kw):
                started.append(exe)
                self.info = {}

        cfg = {
            "exe": "/opt/strata-split-2",
            "args": ["--model", "m.gguf"],
            "exact_top_k": "yes",
            "split_fallback": {
                "exe": "/opt/strata-poly",
                "args": ["--model", "m.gguf", "--layer-split", "auto"],
            },
        }
        with mock.patch.object(S, "StrataEngine", CaptureEngine), mock.patch.object(
            S, "effort_end_args", lambda *a, **kw: None
        ), mock.patch.object(S, "configure_batch_telemetry_env", lambda *a, **kw: None):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(ValueError):
                S.start_engine_or_fallback(cfg, cfg["exe"], [], {}, True, None)
        self.assertEqual(started, [])
        self.assertEqual(out.getvalue(), "")


class ExactTopKWireLineEndToEnd(unittest.TestCase):
    def _run_wire(
        self,
        exe: str,
        *,
        batch: int,
        max_new: int,
        sampling: dict,
        exact_top_k: bool | None = None,
        env: dict | None = None,
    ) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / "stub.py"
            wire_log = root / "wire.log"
            script.write_text(STUB_ENGINE, encoding="utf-8")
            real_popen = S.subprocess.Popen

            def fake_popen(cmd, **kw):
                return real_popen([sys.executable, "-u", str(script), *cmd[1:]], **kw)

            args = ["--wire-log", str(wire_log)]
            if batch:
                args += ["--batch", str(batch)]

            with mock.patch.dict(os.environ, _clean_env(), clear=True), mock.patch.object(
                S.subprocess, "Popen", fake_popen
            ):
                eng = StrataEngine(exe, args, env=env, exact_top_k=exact_top_k)
                try:
                    cancel = threading.Event()
                    if batch:
                        toks = list(eng.generate_batched([1, 2, 3], max_new, sampling, cancel))
                    else:
                        toks = list(eng._generate_solo([1, 2, 3], max_new, sampling, cancel))
                    self.assertIn(42, toks)
                finally:
                    eng.close()
            return wire_log.read_text(encoding="utf-8").splitlines()

    def test_generate_solo_wire_lines(self):
        # Default ON on strata-poly forwards exact top_k=0; explicit exact_top_k=False clamps to 64
        lines_default = self._run_wire(
            "strata-poly",
            batch=0,
            max_new=2,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
        )
        self.assertEqual(len(lines_default), 1)
        self.assertTrue(lines_default[0].startswith("GEN "), lines_default[0])
        self.assertIn(" top_k=0 ", f" {lines_default[0]} ")

        lines_clamped = self._run_wire(
            "strata-poly",
            batch=0,
            max_new=2,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
            exact_top_k=False,
        )
        self.assertTrue(lines_clamped[0].startswith("GEN "), lines_clamped[0])
        self.assertIn(" top_k=64 ", f" {lines_clamped[0]} ")

        # Explicit exact_top_k=True on strata-poly forwards exact top_k=0 and top_k=128
        lines_zero = self._run_wire(
            "strata-poly",
            batch=0,
            max_new=2,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
            exact_top_k=True,
        )
        self.assertTrue(lines_zero[0].startswith("GEN "), lines_zero[0])
        self.assertIn(" top_k=0 ", f" {lines_zero[0]} ")

        lines_wide = self._run_wire(
            "strata-poly",
            batch=0,
            max_new=2,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 128},
            env={"STRATA_POLY_FAST_TOPP": "1"},
        )
        self.assertTrue(lines_wide[0].startswith("GEN "), lines_wide[0])
        self.assertIn(" top_k=128 ", f" {lines_wide[0]} ")

        # Upstream strata always clamps even when exact_top_k=True is passed
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lines_upstream = self._run_wire(
                "strata",
                batch=0,
                max_new=2,
                sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
                exact_top_k=True,
            )
        self.assertIn(" top_k=64 ", f" {lines_upstream[0]} ")

    def test_generate_batch_bgen_and_solo_fastpath_wire_lines(self):
        # max_new=1 on batch=2 forces BGEN wire line (default ON on strata-poly; opt-out clamps to 64)
        bgen_default = self._run_wire(
            "strata-poly",
            batch=2,
            max_new=1,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
        )
        self.assertTrue(bgen_default[0].startswith("BGEN "), bgen_default[0])
        self.assertIn(" top_k=0 ", f" {bgen_default[0]} ")

        bgen_clamped = self._run_wire(
            "strata-poly",
            batch=2,
            max_new=1,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
            exact_top_k=False,
        )
        self.assertTrue(bgen_clamped[0].startswith("BGEN "), bgen_clamped[0])
        self.assertIn(" top_k=64 ", f" {bgen_clamped[0]} ")

        bgen_exact_zero = self._run_wire(
            "strata-poly",
            batch=2,
            max_new=1,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
            exact_top_k=True,
        )
        self.assertTrue(bgen_exact_zero[0].startswith("BGEN "), bgen_exact_zero[0])
        self.assertIn(" top_k=0 ", f" {bgen_exact_zero[0]} ")

        bgen_exact_wide = self._run_wire(
            "strata-poly",
            batch=2,
            max_new=1,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 256},
            env={"STRATA_SERVE_EXACT_TOP_K": "1"},
        )
        self.assertTrue(bgen_exact_wide[0].startswith("BGEN "), bgen_exact_wide[0])
        self.assertIn(" top_k=256 ", f" {bgen_exact_wide[0]} ")

        # max_new=2 on idle batch=2 exercises _generate_batch solo fast-path GEN
        batch_solo_exact = self._run_wire(
            "strata-poly",
            batch=2,
            max_new=2,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
            env={"STRATA_POLY_FAST_TOPP": "1"},
        )
        self.assertTrue(batch_solo_exact[0].startswith("GEN "), batch_solo_exact[0])
        self.assertIn(" top_k=0 ", f" {batch_solo_exact[0]} ")

        # Explicit STRATA_SERVE_EXACT_TOP_K=0 overrides STRATA_POLY_FAST_TOPP=1
        bgen_override_off = self._run_wire(
            "strata-poly",
            batch=2,
            max_new=1,
            sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 0},
            env={"STRATA_POLY_FAST_TOPP": "1", "STRATA_SERVE_EXACT_TOP_K": "0"},
        )
        self.assertTrue(bgen_override_off[0].startswith("BGEN "), bgen_override_off[0])
        self.assertIn(" top_k=64 ", f" {bgen_override_off[0]} ")


if __name__ == "__main__":
    unittest.main()
