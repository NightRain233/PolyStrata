"""Unified Sampling & Penalty Contract tests.

Covers:
1. Static 100% architecture registry coverage against `engine/src/poly/model_probe.hpp`
   and `terminal/setup.py` via `canonical_arch()`.
2. `EngineCapabilities` matrix (`strata-poly`, upstream `strata`, `split`, `hy4`) and
   capability-aware wire serialization (`top_k=0` omission fix, `penalty_last_n=-1` vs
   positive window for non-poly engines, `pen_from` indexing).
3. Abolition of `mtp_greedy`, explicit `temperature=0` greedy + `CARD_PENALTIES` stripping,
   `repeat_last_n=-1` passthrough, `launcher.model_settings` `model_arch` preservation, and
   unknown third-party GGUF safe fallback (`{"temperature": 0.7, "top_p": 0.9}`).
4. Real HTTP -> `StrataEngine` -> mock subprocess `stdin` end-to-end pipeline contract tests
   across ALL FOUR routes (`POST /v1/chat/completions`, `POST /v1/responses`,
   `POST /v1/messages`, and `GET /props`), asserting directly on raw `GEN`/`BGEN` wire lines.

    python3 -m unittest terminal/serve/test_sampling_contract.py -v
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
import urllib.request
from pathlib import Path
from unittest import mock

TERM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TERM_ROOT.parent
if str(TERM_ROOT) not in sys.path:
    sys.path.insert(0, str(TERM_ROOT))

from serve import server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    Service,
    StrataEngine,
    check_request_sampling,
    model_settings,
    sampling_defaults_from_config,
    serve,
)
from serve.server_parts.base import EFFORT_TEXT  # noqa: E402
from serve.server_parts.sampling_contract import (  # noqa: E402
    ARCH_SAMPLING_REGISTRY,
    CARD_PENALTIES,
    GENERIC_SAFE_SAMPLING,
    MODEL_CARD_SAMPLING,
    EngineCapabilities,
    asks_greedy,
    canonical_arch,
    engine_capabilities,
    model_card_sampling,
    non_poly_penalty_window,
    request_asks_sampling,
    resolve_config_model_arch,
    resolve_default_sampling,
    resolve_request_sampling,
    resolve_service_arch,
    serialize_pen_from_key,
    serialize_sampling_keys,
)


# Tiny mock engine subprocess that speaks the exact PolyStrata stdin/stdout wire protocol and records
# EVERY raw `GEN` / `GENI` / `BGEN` line written to its `stdin` verbatim into `--wire-log`.
WIRE_STUB_ENGINE = r"""import json
import sys
from pathlib import Path

spec = {}
if "--spec-file" in sys.argv:
    spec = json.loads(Path(sys.argv[sys.argv.index("--spec-file") + 1]).read_text(encoding="utf-8"))
log_path = Path(sys.argv[sys.argv.index("--wire-log") + 1])
if "--replies-file" in sys.argv:
    replies = json.loads(Path(sys.argv[sys.argv.index("--replies-file") + 1]).read_text(encoding="utf-8"))
elif "replies" in spec:
    replies = spec["replies"]
else:
    replies = json.loads(sys.argv[sys.argv.index("--replies") + 1])
ready_line = spec.get("ready", sys.argv[sys.argv.index("--ready") + 1] if "--ready" in sys.argv else "READY 4096 stop")
info_line = spec.get("info", sys.argv[sys.argv.index("--info") + 1] if "--info" in sys.argv else "")
batch = int(spec.get("batch", sys.argv[sys.argv.index("--batch") + 1] if "--batch" in sys.argv else 0))
yield_once = int(spec.get("yield_once", sys.argv[sys.argv.index("--yield-once") + 1] if "--yield-once" in sys.argv else 0))
resume_val = int(spec.get("resume", sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else 1))
finish_stop = bool(spec.get("finish_stop", "--finish-stop" in sys.argv))
if batch:
    print(f"INFO batch_slots={batch}", flush=True)
if info_line:
    print(info_line, flush=True)
print(ready_line, flush=True)

call_idx = 0
did_yield = False
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line == "STOP":
        continue
    if line.startswith(("GEN ", "GENI ", "BGEN ", "BGENI ")):
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        parts = line.split()
        is_bgen = parts[0].startswith("BGEN")
        if is_bgen and yield_once > 0 and not did_yield:
            did_yield = True
            slot = int(parts[1])
            n_ids = len([x for x in parts[-1].split(",") if x])
            y_reused = min(resume_val, yield_once)
            if y_reused > 0:
                print(f"RESUME {y_reused}", flush=True)
            print(f"YIELDED {slot} {yield_once}", flush=True)
            print(f"DONE 0 {yield_once} 1.0 0.0 cancel 0 0 {y_reused}", flush=True)
            print(f"BADM {slot} 0", flush=True)
            continue
        toks = replies[min(call_idx, len(replies) - 1)]
        call_idx += 1
        max_new = int(parts[2]) if is_bgen else int(parts[1])
        emit = toks[:max_new] if max_new > 0 else []
        n_ids = len([x for x in parts[-1].split(",") if x])
        reused = min(resume_val, n_ids)
        if reused > 0:
            print(f"RESUME {reused}", flush=True)
        for t in emit:
            print(f"T {t}", flush=True)
        finish = "stop" if (finish_stop or (emit and emit[-1] == 0)) else "length"
        print(f"DONE {len(emit)} {n_ids} 1.0 1.0 {finish} 0 0 {reused}", flush=True)
        if is_bgen:
            slot = int(parts[1])
            print(f"BADM {slot} 0", flush=True)
"""


def _clean_exact_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k not in ("STRATA_SERVE_EXACT_TOP_K", "STRATA_POLY_FAST_TOPP")
    }


def _parse_gen_wire_keys(line: str) -> tuple[str, int, dict[str, str], list[int]]:
    """Parse raw `GEN <max_new> [k=v ...] <id,id,...>` line from mock engine stdin."""
    parts = line.strip().split()
    cmd = parts[0]
    if cmd == "BGEN":
        max_new = int(parts[2])
        opt_parts = parts[3:-1]
    else:
        max_new = int(parts[1])
        opt_parts = parts[2:-1]
    kv: dict[str, str] = {}
    for p in opt_parts:
        k, eq, v = p.partition("=")
        if eq:
            kv[k] = v
    ids = [int(x) for x in parts[-1].split(",") if x]
    return cmd, max_new, kv, ids


class _HttpWireHarness:
    """Spins up a real HTTP server (`serve`) wired to a real `StrataEngine` subprocess logging raw stdin."""

    def __init__(
        self,
        exe: str,
        *,
        model_arch: str | None,
        has_mtp: bool = False,
        replies_text: list[str] | None = None,
        info_line: str = "",
        ready_line: str = "READY 4096 stop",
        exact_top_k: bool | None = None,
        batch: int = 0,
        finish_stop: bool = False,
    ):
        self.exe = exe
        self.model_arch = model_arch
        self.has_mtp = has_mtp
        self.replies_text = replies_text or ["<think>\nok\n</think>\n\nhello"]
        self.info_line = info_line
        self.ready_line = ready_line
        self.exact_top_k = exact_top_k
        self.batch = batch
        self.finish_stop = finish_stop
        self._td = None
        self._patches = []
        self.spawned_cmds: list[list[str]] = []
        self.wire_log: Path | None = None
        self.eng: StrataEngine | None = None
        self.svc: Service | None = None
        self.httpd = None
        self.base = ""

    def __enter__(self) -> "_HttpWireHarness":
        self._td = tempfile.TemporaryDirectory()
        try:
            root = Path(self._td.name)
            script = root / "wire_stub.py"
            self.wire_log = root / "wire.log"
            spec_path = root / "spec.json"
            script.write_text(WIRE_STUB_ENGINE, encoding="utf-8")

            tok = ByteTokenizer()
            eos_tail = tok.encode("<|im_end|>", parse_special=True) if self.finish_stop else []
            replies_ids = [tok.encode(txt) + eos_tail for txt in self.replies_text]
            spec_path.write_text(
                json.dumps(
                    {
                        "replies": replies_ids,
                        "ready": self.ready_line,
                        "info": self.info_line,
                        "batch": self.batch,
                        "finish_stop": self.finish_stop,
                    }
                ),
                encoding="utf-8",
            )
            real_popen = S.subprocess.Popen

            def fake_popen(cmd, **kw):
                full_cmd = [sys.executable, "-u", str(script), *cmd[1:]]
                self.spawned_cmds.append(full_cmd)
                return real_popen(full_cmd, **kw)

            env_patch = mock.patch.dict(os.environ, _clean_exact_env(), clear=True)
            env_patch.start()
            self._patches.append(env_patch)
            popen_patch = mock.patch.object(S.subprocess, "Popen", fake_popen)
            popen_patch.start()
            self._patches.append(popen_patch)

            args = [
                "--wire-log",
                str(self.wire_log),
                "--spec-file",
                str(spec_path),
            ]
            self.eng = StrataEngine(self.exe, args, exact_top_k=self.exact_top_k)
            self.svc = Service(
                self.eng,
                tok,
                ChatTemplate(TERM_ROOT / "serve" / "chat_template.jinja"),
                model_name="test-model",
            )
            self.svc.model_arch = self.model_arch
            self.svc.has_mtp = self.has_mtp
            self.httpd = serve(self.svc, port=0)
            self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, tb):
        httpd, self.httpd = self.httpd, None
        if httpd is not None:
            try:
                httpd.shutdown()
            finally:
                httpd.server_close()
        eng, self.eng = self.eng, None
        if eng is not None:
            eng.close()
        patches, self._patches = self._patches, []
        for p in reversed(patches):
            p.stop()
        td, self._td = self._td, None
        if td is not None:
            td.cleanup()

    def clear_wire(self) -> None:
        if self.wire_log is not None and self.wire_log.exists():
            self.wire_log.write_text("", encoding="utf-8")

    def wire_lines(self) -> list[str]:
        if self.wire_log is None or not self.wire_log.exists():
            return []
        return [ln for ln in self.wire_log.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def get(self, path: str) -> tuple[int, dict]:
        with urllib.request.urlopen(self.base + path, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))


class ArchSamplingRegistryContract(unittest.TestCase):
    """100% architecture coverage across model_probe.hpp and terminal/setup.py."""

    def test_100pct_model_probe_and_setup_architectures_registered(self):
        probe_src = (REPO_ROOT / "engine" / "src" / "poly" / "model_probe.hpp").read_text(encoding="utf-8")
        m = re.search(
            r"inline bool is_arch_supported_on_backend\b.*?\n\}\n",
            probe_src,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "is_arch_supported_on_backend not found in model_probe.hpp")
        probe_archs = set(re.findall(r'arch\s*==\s*"([^"]+)"', m.group(0)))
        self.assertGreaterEqual(len(probe_archs), 14, f"unexpectedly small model_probe arch set: {probe_archs}")

        import setup as setup_mod  # noqa: E402

        setup_archs: set[str] = set()
        for vals in getattr(setup_mod, "POLY_GGUF_ARCHS", {}).values():
            setup_archs.update(vals)
        for tbl_name in (
            "FAMILIES",
            "OWN_PATH_FAMILIES",
            "HY4_FAMILIES",
            "QWEN4_FAMILIES",
            "POLY_NVFP4_FAMILIES",
        ):
            tbl = getattr(setup_mod, tbl_name, {})
            if isinstance(tbl, dict):
                for entry in tbl.values():
                    if isinstance(entry, dict) and entry.get("arch"):
                        setup_archs.add(entry["arch"])
        self.assertIn("hy4flash", setup_archs)
        self.assertIn("qwen4exp", setup_archs)
        self.assertIn("qwen35moe", setup_archs)

        all_supported = probe_archs | setup_archs
        missing = [a for a in sorted(all_supported) if canonical_arch(a) not in ARCH_SAMPLING_REGISTRY]
        self.assertEqual(missing, [], f"Supported architectures missing from ARCH_SAMPLING_REGISTRY: {missing}")

        # Every registered entry must provide non-greedy thinking + instruct defaults
        self.assertIs(MODEL_CARD_SAMPLING, ARCH_SAMPLING_REGISTRY)
        for arch, modes in ARCH_SAMPLING_REGISTRY.items():
            for mode in ("thinking", "instruct"):
                self.assertIn(mode, modes, (arch, mode))
                temp = modes[mode].get("temperature")
                self.assertIsInstance(temp, (int, float), (arch, mode))
                self.assertGreater(float(temp), 0.0, f"{arch}.{mode} must be non-greedy")

        # Qwen4 thinking card must remain unchanged (no unverified presence_penalty)
        self.assertEqual(
            ARCH_SAMPLING_REGISTRY["qwen4exp"]["thinking"],
            {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        )
        self.assertNotIn("presence_penalty", ARCH_SAMPLING_REGISTRY["qwen4exp"]["thinking"])

    def test_canonical_arch_normalization(self):
        self.assertEqual(canonical_arch("qwen4"), "qwen4exp")
        self.assertEqual(canonical_arch("QWEN4"), "qwen4exp")
        self.assertEqual(canonical_arch("glm5next"), "glm5-next")
        self.assertEqual(canonical_arch("  GLM5-NEXT \n"), "glm5-next")
        self.assertEqual(canonical_arch("muse_glimmer"), "muse-glimmer")
        self.assertEqual(canonical_arch("museglimmer"), "muse-glimmer")
        self.assertEqual(canonical_arch("inkling2_loop"), "inkling2")
        self.assertEqual(canonical_arch("QWEN4EXP"), "qwen4exp")
        self.assertIsNone(canonical_arch(None))
        self.assertIsNone(canonical_arch(""))
        self.assertIsNone(canonical_arch("   "))
        self.assertEqual(canonical_arch("custom_gguf_v1"), "custom_gguf_v1")

    def test_qwen4_alias_resolves_to_qwen4exp_card_and_emits_top_k_20(self):
        self.assertEqual(canonical_arch("qwen4"), "qwen4exp")
        self.assertEqual(canonical_arch("QWEN4"), "qwen4exp")
        self.assertEqual(
            model_card_sampling("qwen4", True),
            {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        )
        self.assertEqual(
            model_card_sampling("qwen4", False),
            {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
        )
        self.assertEqual(resolve_config_model_arch({"arch": "qwen4"}, poly=True), "qwen4exp")
        resolved = resolve_request_sampling(arch="qwen4", thinking=True, sampling={})
        wire = serialize_sampling_keys(resolved, caps=engine_capabilities(poly=True)).split()
        self.assertIn("temperature=1.0", wire)
        self.assertIn("top_p=0.95", wire)
        self.assertIn("top_k=20", wire)
        self.assertNotIn("top_k=0", wire)

    def test_unknown_third_party_gguf_falls_back_to_safe_non_greedy(self):
        self.assertEqual(GENERIC_SAFE_SAMPLING, {"temperature": 0.7, "top_p": 0.9})
        self.assertEqual(model_card_sampling("unknown_third_party_gguf", True), {"temperature": 0.7, "top_p": 0.9})
        self.assertEqual(model_card_sampling("unknown_third_party_gguf", False), {"temperature": 0.7, "top_p": 0.9})
        self.assertEqual(
            resolve_request_sampling(arch="third_party_moe", thinking=True, sampling={}),
            {"temperature": 0.7, "top_p": 0.9},
        )
        self.assertEqual(
            resolve_request_sampling(arch=None, thinking=True, sampling={}, fallback_generic=True),
            {"temperature": 0.7, "top_p": 0.9},
        )
        # Explicit greedy still works on unknown arch
        resolved_greedy = resolve_request_sampling(
            arch="third_party_moe", thinking=True, sampling={"temperature": 0}
        )
        self.assertEqual(resolved_greedy["temperature"], 0)

    def test_launcher_model_settings_preserves_poly_arch(self):
        for raw, expected in (
            ("qwen4exp", "qwen4exp"),
            ("glm5-next", "glm5-next"),
            ("glm5next", "glm5-next"),
            ("deepseek4", "deepseek4"),
            ("gemma4", "gemma4"),
            ("nemochonk", "nemochonk"),
            ("muse_glimmer", "muse-glimmer"),
            ("inkling2_loop", "inkling2"),
            ("custom_gguf", "custom_gguf"),
        ):
            cfg = {"exe": "engine/strata-poly", "arch": raw, "model_name": f"m-{raw}"}
            self.assertEqual(model_settings(cfg)["model_arch"], expected, raw)
            self.assertEqual(resolve_config_model_arch(cfg, poly=True), expected, raw)

        # Upstream strata without arch defaults to qwen4exp; strata-poly without arch stays None until runtime fallback
        self.assertEqual(resolve_config_model_arch({"exe": "engine/strata"}, poly=False), "qwen4exp")
        self.assertIsNone(resolve_config_model_arch({"exe": "engine/strata-poly"}, poly=True))


class CapabilitiesAndWireSerializationContract(unittest.TestCase):
    """EngineCapabilities, top_k=0 omission fix, penalty_last_n=-1 vs non-poly window, pen_from."""

    def test_engine_capabilities_matrix(self):
        poly = engine_capabilities(poly=True)
        self.assertEqual(
            poly,
            EngineCapabilities(
                poly=True,
                split=False,
                hy4=False,
                supports_pen_from=True,
                supports_penalty_last_n_all=True,
                supports_exact_top_k=True,
            ),
        )
        poly_clamped = engine_capabilities(poly=True, exact_top_k=False)
        self.assertFalse(poly_clamped.supports_exact_top_k)
        self.assertTrue(poly_clamped.supports_penalty_last_n_all)
        self.assertTrue(poly_clamped.supports_pen_from)

        strata = engine_capabilities(poly=False)
        self.assertEqual(
            strata,
            EngineCapabilities(
                poly=False,
                split=False,
                hy4=False,
                supports_pen_from=True,
                supports_penalty_last_n_all=False,
                supports_exact_top_k=False,
            ),
        )
        # Non-poly always fails closed on exact_top_k even if exact_top_k=True is passed
        self.assertFalse(engine_capabilities(poly=False, exact_top_k=True).supports_exact_top_k)

        for kind_kw in ({"poly": True, "split": True}, {"poly": False, "split": True},
                        {"poly": True, "hy4": True}, {"poly": False, "hy4": True}):
            caps = engine_capabilities(**kind_kw)
            self.assertFalse(caps.supports_pen_from, kind_kw)
            self.assertFalse(caps.supports_penalty_last_n_all, kind_kw)
            self.assertFalse(caps.supports_exact_top_k, kind_kw)

    def test_poly_top_k_omission_and_penalty_last_n_all(self):
        poly = engine_capabilities(poly=True)
        # Omitted top_k with T > 0 explicitly emits top_k=0
        k_omit = serialize_sampling_keys({"temperature": 0.8, "top_p": 0.95}, caps=poly).split()
        self.assertIn("temperature=0.8", k_omit)
        self.assertIn("top_p=0.95", k_omit)
        self.assertIn("top_k=0", k_omit)

        # Explicit top_k=20 is preserved verbatim
        k_explicit = serialize_sampling_keys({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, caps=poly).split()
        self.assertIn("top_k=20", k_explicit)
        self.assertNotIn("top_k=0", k_explicit)

        # Greedy (T=0) with omitted top_k does NOT emit top_k=0
        k_greedy = serialize_sampling_keys({"temperature": 0}, caps=poly).split()
        self.assertEqual(k_greedy, [])

        # Active penalty with omitted or -1 penalty_last_n emits penalty_last_n=-1
        for pln in (None, -1):
            body = {"temperature": 0.7, "presence_penalty": 1.5}
            if pln is not None:
                body["penalty_last_n"] = pln
            toks = serialize_sampling_keys(body, caps=poly).split()
            self.assertIn("penalty_present=1.5", toks)
            self.assertIn("penalty_last_n=-1", toks, pln)

        # Explicit positive penalty_last_n and explicit 0 disable are respected verbatim
        toks_pos = serialize_sampling_keys(
            {"temperature": 0.7, "presence_penalty": 1.5, "penalty_last_n": 128}, caps=poly
        ).split()
        self.assertIn("penalty_last_n=128", toks_pos)
        toks_zero = serialize_sampling_keys(
            {"temperature": 0.7, "presence_penalty": 1.5, "penalty_last_n": 0}, caps=poly
        ).split()
        self.assertIn("penalty_last_n=0", toks_zero)

    def test_upstream_strata_split_hy4_never_emit_penalty_last_n_minus_one(self):
        self.assertEqual(non_poly_penalty_window(None), 4096)
        self.assertEqual(non_poly_penalty_window(32), 256)
        self.assertEqual(non_poly_penalty_window(512), 512)
        self.assertEqual(non_poly_penalty_window(8192), 4096)

        for name, caps in (
            ("strata", engine_capabilities(poly=False)),
            ("split", engine_capabilities(poly=False, split=True)),
            ("hy4", engine_capabilities(poly=False, hy4=True)),
        ):
            for pln in (None, -1):
                for max_toks, want_win in ((None, 4096), (64, 256), (512, 512), (8192, 4096)):
                    s = {"temperature": 0.7, "presence_penalty": 1.5}
                    if pln is not None:
                        s["penalty_last_n"] = pln
                    wire = serialize_sampling_keys(s, caps=caps, max_tokens=max_toks).split()
                    self.assertNotIn("penalty_last_n=-1", wire, (name, pln, max_toks))
                    self.assertIn(f"penalty_last_n={want_win}", wire, (name, pln, max_toks))
                    self.assertNotIn("top_k=0", wire, (name, pln, max_toks))

            # Explicit positive window is preserved; explicit 0 disable is preserved
            self.assertIn(
                "penalty_last_n=300",
                serialize_sampling_keys(
                    {"presence_penalty": 1.5, "penalty_last_n": 300}, caps=caps, max_tokens=1024
                ).split(),
            )
            self.assertIn(
                "penalty_last_n=0",
                serialize_sampling_keys(
                    {"presence_penalty": 1.5, "penalty_last_n": 0}, caps=caps, max_tokens=1024
                ).split(),
            )

    def test_pen_from_serialization_per_engine(self):
        poly = engine_capabilities(poly=True)
        strata = engine_capabilities(poly=False)
        split = engine_capabilities(poly=False, split=True)
        hy4 = engine_capabilities(poly=False, hy4=True)

        self.assertEqual(serialize_pen_from_key(100, 120, caps=poly), " pen_from=100")
        self.assertEqual(serialize_pen_from_key(100, 120, caps=strata), " pen_from=99")
        self.assertEqual(serialize_pen_from_key(100, 120, caps=split), "")
        self.assertEqual(serialize_pen_from_key(100, 120, caps=hy4), "")
        # Fresh leg (prompt_len <= orig_len) emits nothing
        self.assertEqual(serialize_pen_from_key(100, 100, caps=poly), "")
        self.assertEqual(serialize_pen_from_key(100, 100, caps=strata), "")
        self.assertEqual(serialize_pen_from_key(0, 10, caps=strata), "")

    def test_check_request_sampling_and_config_preserve_minus_one(self):
        req_int = {"presence_penalty": 1.2, "repeat_last_n": -1}
        check_request_sampling(req_int)
        self.assertEqual(req_int["penalty_last_n"], -1)

        req_str = {"presence_penalty": 1.2, "repeat_last_n": "-1"}
        check_request_sampling(req_str)
        self.assertEqual(req_str["penalty_last_n"], -1)

        # OpenAI penalty_last_n wins over repeat_last_n when both provided
        req_both = {"repeat_last_n": -1, "penalty_last_n": 128}
        check_request_sampling(req_both)
        self.assertEqual(req_both["penalty_last_n"], 128)

        # Config sampling accepts penalty_last_n=-1 and repeat_last_n=-1, rejects -2
        self.assertEqual(
            sampling_defaults_from_config({"sampling": {"penalty_last_n": -1}}),
            {"penalty_last_n": -1},
        )
        self.assertEqual(
            sampling_defaults_from_config({"sampling": {"repeat_last_n": -1}}),
            {"penalty_last_n": -1},
        )
        with self.assertRaises(SystemExit):
            sampling_defaults_from_config({"sampling": {"penalty_last_n": -2}})

    def test_resolution_precedence_and_greedy_card_penalty_strip(self):
        # Zero-param request gets card defaults
        r0 = resolve_request_sampling(arch="qwen35moe", thinking=True, sampling={})
        self.assertEqual(r0, {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5})

        # Explicit temperature=0 strips CARD_PENALTIES
        r_greedy = resolve_request_sampling(arch="qwen35moe", thinking=True, sampling={"temperature": 0})
        self.assertEqual(r_greedy["temperature"], 0)
        for p in CARD_PENALTIES:
            self.assertNotIn(p, r_greedy)

        # Precedence: request > shared > sampling_defaults > card
        r_prec = resolve_request_sampling(
            arch="qwen4exp",
            thinking=True,
            sampling={"top_p": 0.88},
            sampling_defaults={"temperature": 0.5, "top_p": 0.9, "top_k": 40},
            shared={"temperature": 0.6},
        )
        self.assertEqual(r_prec["temperature"], 0.6)
        self.assertEqual(r_prec["top_p"], 0.88)
        self.assertEqual(r_prec["top_k"], 40)

        # Helper sanity checks
        self.assertTrue(asks_greedy({"temperature": 0}))
        self.assertFalse(asks_greedy({"temperature": 0.7}, {"temperature": 0}))
        self.assertFalse(request_asks_sampling({}))
        self.assertTrue(request_asks_sampling({"presence_penalty": 0.5}))

    def test_sampling_keys_poly_default_exact_top_k_and_replica_arch_resolution(self):
        # P2-4: StrataEngine.sampling_keys(..., poly=True) aligns with engine_capabilities(poly=True)
        # (supports_exact_top_k=True by default; explicit exact_top_k=False disables; poly=False stays off).
        k_poly = StrataEngine.sampling_keys({"temperature": 0.8}, poly=True).split()
        self.assertIn("temperature=0.8", k_poly)
        self.assertIn("top_k=0", k_poly)

        k_poly_off = StrataEngine.sampling_keys({"temperature": 0.8}, poly=True, exact_top_k=False).split()
        self.assertNotIn("top_k=0", k_poly_off)
        k_poly_clamp = StrataEngine.sampling_keys(
            {"temperature": 0.8, "top_k": 0}, poly=True, exact_top_k=False
        ).split()
        self.assertIn("top_k=64", k_poly_clamp)

        k_non_poly = StrataEngine.sampling_keys({"temperature": 0.8}).split()
        self.assertNotIn("top_k=0", k_non_poly)

        # P2-5: resolve_service_arch must not stop on a lazy-unloaded replica 0 (info == {}).
        lazy_r0 = SimpleNamespace(arch=None, info={})
        live_r1 = SimpleNamespace(arch=None, info={"arch": "muse_glimmer"})
        svc_stub = SimpleNamespace(model_arch=None, engine=SimpleNamespace(engines=[lazy_r0, live_r1]))
        self.assertEqual(resolve_service_arch(svc_stub), "muse-glimmer")


class EndToEndHttpToMockEngineStdinContract(unittest.TestCase):
    """End-to-end HTTP (`POST /v1/chat/completions`, `/v1/responses`, `/v1/messages`,
    `GET /props`) -> `StrataEngine` -> raw mock engine `stdin` wire-line assertions."""

    def _post_all_three_routes(
        self,
        h: _HttpWireHarness,
        *,
        extra_chat: dict | None = None,
        extra_responses: dict | None = None,
        extra_messages: dict | None = None,
    ) -> dict[str, str]:
        """Issue one request to each of the 3 real POST routes and return the raw stdin GEN line for each."""
        routes = (
            (
                "/v1/chat/completions",
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    **(extra_chat or {}),
                },
            ),
            (
                "/v1/responses",
                {
                    "model": "test-model",
                    "input": "hi",
                    "store": False,
                    "max_output_tokens": 16,
                    **(extra_responses or {}),
                },
            ),
            (
                "/v1/messages",
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    **(extra_messages or {}),
                },
            ),
        )
        captured: dict[str, str] = {}
        for path, body in routes:
            h.clear_wire()
            code, resp = h.post(path, body)
            self.assertEqual(code, 200, (path, resp))
            lines = h.wire_lines()
            self.assertGreaterEqual(len(lines), 1, f"{path} produced no stdin GEN line")
            captured[path] = lines[-1]
        return captured

    def test_e2e_zero_param_mtp_poly_glm5_emits_non_greedy_and_top_k_zero(self):
        """Zero-param HTTP requests on MTP-enabled strata-poly (glm5-next, card omits top_k) must emit
        non-greedy temperature + top_k=0 on mock engine stdin across all 3 POST routes + /props."""
        with _HttpWireHarness("strata-poly", model_arch="glm5-next", has_mtp=True) as h:
            code, props = h.get("/props")
            self.assertEqual(code, 200)
            params = props["default_generation_settings"]["params"]
            self.assertEqual(params["temperature"], 1.0)
            self.assertEqual(params["top_p"], 0.95)

            wires = self._post_all_three_routes(h)
            for path, line in wires.items():
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertEqual(kv.get("temperature"), "1.0", (path, line))
                self.assertEqual(kv.get("top_p"), "0.95", (path, line))
                self.assertEqual(kv.get("top_k"), "0", (path, line))

    def test_e2e_zero_param_mtp_poly_qwen4_and_qwen35moe(self):
        """Zero-param HTTP requests on MTP-enabled strata-poly emit exact card top_k=20 (Qwen4) and
        penalty_last_n=-1 when card penalties are active (Qwen3.6 / Qwen4 instruct)."""
        with _HttpWireHarness("strata-poly", model_arch="qwen4exp", has_mtp=True) as h:
            # Thinking mode: temperature=1.0, top_p=0.95, top_k=20, NO penalty_present
            wires_think = self._post_all_three_routes(h)
            for path, line in wires_think.items():
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertEqual(kv.get("temperature"), "1.0", (path, line))
                self.assertEqual(kv.get("top_p"), "0.95", (path, line))
                self.assertEqual(kv.get("top_k"), "20", (path, line))
                self.assertNotIn("penalty_present", kv, (path, line))
                self.assertNotIn("penalty_last_n", kv, (path, line))

            # Instruct (non-thinking) mode: temperature=0.7, top_p=0.8, top_k=20, penalty_present=1.5, penalty_last_n=-1
            wires_inst = self._post_all_three_routes(
                h,
                extra_chat={"reasoning_effort": "off"},
                extra_responses={"reasoning": {"effort": "none"}},
                extra_messages={"thinking": {"type": "disabled"}},
            )
            for path, line in wires_inst.items():
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertEqual(kv.get("temperature"), "0.7", (path, line))
                self.assertEqual(kv.get("top_p"), "0.8", (path, line))
                self.assertEqual(kv.get("top_k"), "20", (path, line))
                self.assertEqual(kv.get("penalty_present"), "1.5", (path, line))
                self.assertEqual(kv.get("penalty_last_n"), "-1", (path, line))

        with _HttpWireHarness("strata-poly", model_arch="qwen35moe", has_mtp=True) as h:
            code, props = h.get("/props")
            self.assertEqual(code, 200)
            params = props["default_generation_settings"]["params"]
            self.assertEqual(params["temperature"], 1.0)
            self.assertEqual(params["presence_penalty"], 1.5)

            wires = self._post_all_three_routes(h)
            for path, line in wires.items():
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertEqual(kv.get("temperature"), "1.0", (path, line))
                self.assertEqual(kv.get("top_k"), "20", (path, line))
                self.assertEqual(kv.get("penalty_present"), "1.5", (path, line))
                self.assertEqual(kv.get("penalty_last_n"), "-1", (path, line))

    def test_e2e_zero_param_upstream_strata_never_emits_penalty_last_n_minus_one(self):
        """Upstream `strata` (0B diff) MUST NEVER receive `penalty_last_n=-1` on stdin; receives positive >= 256."""
        with _HttpWireHarness("strata", model_arch="qwen35moe", has_mtp=True) as h:
            wires = self._post_all_three_routes(
                h,
                extra_chat={"max_tokens": 512},
                extra_responses={"max_output_tokens": 512},
                extra_messages={"max_tokens": 512},
            )
            for path, line in wires.items():
                self.assertNotIn("penalty_last_n=-1", line, (path, line))
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertEqual(kv.get("temperature"), "1.0", (path, line))
                self.assertEqual(kv.get("penalty_present"), "1.5", (path, line))
                pln = int(kv["penalty_last_n"])
                self.assertGreaterEqual(pln, 256, (path, line))
                self.assertLessEqual(pln, 4096, (path, line))
                self.assertEqual(pln, 512, (path, line))

            # Small max_tokens=16 is floored at 256 (never < 256 and never -1)
            wires_small = self._post_all_three_routes(h)
            for path, line in wires_small.items():
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertEqual(int(kv["penalty_last_n"]), 256, (path, line))

    def test_e2e_explicit_temperature_zero_strips_card_penalties_on_stdin(self):
        """Explicit `temperature=0` on all 3 routes emits greedy (no temperature=, no card penalties) on stdin."""
        with _HttpWireHarness("strata-poly", model_arch="qwen35moe", has_mtp=True) as h:
            wires = self._post_all_three_routes(
                h,
                extra_chat={"temperature": 0},
                extra_responses={"temperature": 0},
                extra_messages={"temperature": 0},
            )
            for path, line in wires.items():
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertNotIn("temperature", kv, (path, line))
                self.assertNotIn("penalty_present", kv, (path, line))
                self.assertNotIn("penalty_last_n", kv, (path, line))

    def test_e2e_explicit_repeat_last_n_minus_one_from_http_json(self):
        """Explicit `repeat_last_n=-1` in HTTP JSON reaches stdin as `penalty_last_n=-1` on strata-poly
        and as a positive integer (`>= 256`) on upstream `strata` across all 3 POST routes."""
        extra = {"temperature": 0.7, "presence_penalty": 1.2, "repeat_last_n": -1}
        with _HttpWireHarness("strata-poly", model_arch="glm5-next", has_mtp=True) as h_poly:
            wires_poly = self._post_all_three_routes(
                h_poly, extra_chat=extra, extra_responses=extra, extra_messages=extra
            )
            for path, line in wires_poly.items():
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertEqual(kv.get("penalty_present"), "1.2", (path, line))
                self.assertEqual(kv.get("penalty_last_n"), "-1", (path, line))
                self.assertEqual(kv.get("top_k"), "0", (path, line))

        with _HttpWireHarness("strata", model_arch="qwen4exp", has_mtp=True) as h_strata:
            wires_strata = self._post_all_three_routes(
                h_strata, extra_chat=extra, extra_responses=extra, extra_messages=extra
            )
            for path, line in wires_strata.items():
                self.assertNotIn("penalty_last_n=-1", line, (path, line))
                _, _, kv, _ = _parse_gen_wire_keys(line)
                self.assertEqual(kv.get("penalty_present"), "1.2", (path, line))
                pln = int(kv["penalty_last_n"])
                self.assertGreaterEqual(pln, 256, (path, line))
                self.assertLessEqual(pln, 4096, (path, line))

    def test_e2e_continuation_leg_emits_pen_from_per_engine_capability(self):
        """Multi-pass continuation leg triggered through real HTTP (`reasoning_budget_tokens` wrap-up) writes:
        - `pen_from=<orig_len>` on `strata-poly`
        - `pen_from=<orig_len - 1>` on upstream `strata`
        - NO `pen_from` on `strata-split-2` and `strata-hy4`."""
        # Leg 1 emits ongoing thinking tokens past budget=4 (prompt already opens <think>\n);
        # max_tokens=256 leaves ample room for ByteTokenizer's wrap-up closing sentence (~115 bytes) + Leg 2!
        replies = ["abcdefghijklmno", "final answer"]

        for exe, arch, expect_mode in (
            ("strata-poly", "qwen4exp", "poly"),
            ("strata", "qwen4exp", "strata"),
            ("strata-split-2", "qwen4exp", "none"),
            ("strata-hy4", "hy4flash", "none"),
        ):
            with self.subTest(exe=exe):
                with _HttpWireHarness(exe, model_arch=arch, has_mtp=True, replies_text=replies) as h:
                    h.clear_wire()
                    code, resp = h.post(
                        "/v1/chat/completions",
                        {
                            "model": "test-model",
                            "messages": [{"role": "user", "content": "think step by step"}],
                            "max_tokens": 256,
                            "reasoning_budget_tokens": 4,
                        },
                    )
                    self.assertEqual(code, 200, (exe, resp))
                    lines = h.wire_lines()
                    self.assertGreaterEqual(len(lines), 2, f"{exe}: expected >=2 legs, got {lines}")
                    _, _, kv1, ids1 = _parse_gen_wire_keys(lines[0])
                    _, _, kv2, ids2 = _parse_gen_wire_keys(lines[1])
                    self.assertNotIn("pen_from", kv1, (exe, lines[0]))
                    self.assertGreater(len(ids2), len(ids1), (exe, len(ids1), len(ids2)))
                    if expect_mode == "poly":
                        self.assertEqual(kv2.get("pen_from"), str(len(ids1)), (exe, lines[1]))
                    elif expect_mode == "strata":
                        self.assertEqual(kv2.get("pen_from"), str(len(ids1) - 1), (exe, lines[1]))
                    else:
                        self.assertNotIn("pen_from", kv2, (exe, lines[1]))

    def test_e2e_unknown_arch_and_omitted_poly_arch_never_collapse_to_greedy(self):
        """Unknown third-party GGUF arch and strata-poly with omitted arch both emit safe non-greedy defaults."""
        for arch in ("custom_third_party_gguf", None):
            with self.subTest(arch=arch):
                with _HttpWireHarness("strata-poly", model_arch=arch, has_mtp=True) as h:
                    code, props = h.get("/props")
                    self.assertEqual(code, 200)
                    params = props["default_generation_settings"]["params"]
                    self.assertEqual(params["temperature"], 0.7)
                    self.assertEqual(params["top_p"], 0.9)

                    wires = self._post_all_three_routes(h)
                    for path, line in wires.items():
                        _, _, kv, _ = _parse_gen_wire_keys(line)
                        self.assertEqual(kv.get("temperature"), "0.7", (arch, path, line))
                        self.assertEqual(kv.get("top_p"), "0.9", (arch, path, line))
                        self.assertEqual(kv.get("top_k"), "0", (arch, path, line))

    def test_e2e_explicit_penalty_last_n_zero_reaches_stdin_verbatim(self):
        """P2-5: Explicit `penalty_last_n=0` in HTTP JSON reaches mock engine stdin as `penalty_last_n=0`
        on BOTH strata-poly and upstream strata across all 3 POST routes (never coerced to -1/64/4096)."""
        extra = {"temperature": 0.7, "presence_penalty": 1.2, "penalty_last_n": 0}
        for exe, arch in (("strata-poly", "qwen4exp"), ("strata", "qwen4exp")):
            with self.subTest(exe=exe):
                with _HttpWireHarness(exe, model_arch=arch, has_mtp=True) as h:
                    wires = self._post_all_three_routes(
                        h, extra_chat=extra, extra_responses=extra, extra_messages=extra
                    )
                    for path, line in wires.items():
                        _, _, kv, _ = _parse_gen_wire_keys(line)
                        self.assertEqual(kv.get("penalty_present"), "1.2", (exe, path, line))
                        self.assertEqual(kv.get("penalty_last_n"), "0", (exe, path, line))

    def test_e2e_recover_prompt_pen_from_longer_and_shorter_prefix(self):
        """P1-2: `recover_prompt` continuations must recompute `pen_from` to `len(recover_prompt) - len(raw_ids)`
        for BOTH shorter rewritten prefixes (`xhigh -> low`) AND longer rewritten prefixes (`medium -> low`)."""
        loop_text = "Need maybe Agent support agent seven b. " * 700
        finish_text = "Verified.\n</think>\nComplete solution."

        # Build trailing effort-system-turn prompts (#458 effort_position="end"), which focused_recovery_prompt
        # rewrites for BOTH xhigh -> low (shorter: 207 -> 136) AND medium -> low (longer: 100 -> 136).
        for effort, expect_delta in (("xhigh", "shorter"), ("medium", "longer")):
            with self.subTest(effort=effort, expect_delta=expect_delta):
                with _HttpWireHarness(
                    "strata-poly",
                    model_arch="qwen4exp",
                    has_mtp=True,
                    replies_text=[loop_text, finish_text],
                    ready_line="READY 65536 stop",
                ) as h:
                    h.svc.answer_room = False
                    h.svc.reasoning_loop_recovery = "recover"
                    tok = h.svc.tok
                    def _make_prompt(eff: str) -> list[int]:
                        return tok.encode(
                            "<|im_start|>system\nBase system.<|im_end|>\n"
                            "<|im_start|>user\nSolve task<|im_end|>\n"
                            "<|im_start|>system\n"
                            + EFFORT_TEXT[eff]
                            + "<|im_end|>\n"
                            "<|im_start|>assistant\n<think>\n",
                            parse_special=True,
                        )
                    ids = _make_prompt(effort)
                    h.clear_wire()
                    events = list(h.svc.run(ids, True, [], 40000, {}, threading.Event()))
                    self.assertTrue(any(k == "done" for k, _ in events))
                    lines = h.wire_lines()
                    self.assertEqual(len(lines), 2, f"{effort}: expected 2 legs (initial + recover), got {len(lines)}")
                    _, _, kv1, ids1 = _parse_gen_wire_keys(lines[0])
                    _, _, kv2, ids2 = _parse_gen_wire_keys(lines[1])
                    self.assertNotIn("pen_from", kv1)
                    self.assertIn("pen_from", kv2, lines[1])
                    pen_from_2 = int(kv2["pen_from"])
                    low_prefix = _make_prompt("low")
                    self.assertEqual(pen_from_2, len(low_prefix), (effort, pen_from_2, len(low_prefix), len(ids1)))
                    self.assertEqual(ids2[:pen_from_2], low_prefix)
                    self.assertGreater(len(ids2), pen_from_2)
                    if expect_delta == "shorter":
                        self.assertLess(pen_from_2, len(ids1))
                    else:
                        self.assertGreater(pen_from_2, len(ids1))

    def test_e2e_batch_bgen_continuation_pen_from_and_orig_len_accounting(self):
        """P1-3 & P2-5: Under `--batch 2` (`BGEN`), continuation legs send `pen_from=<pen_from_orig>` on stdin
        while keeping `orig_len = len(prompt)` intact for `RESUME` / `reused` / `BYIELD` accounting."""
        # Part A: direct BGEN (`max_new=1` forces BGEN path) with BYIELD retry + RESUME=8 on 10-tok prompt + pen_from=4
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / "wire_stub.py"
            wire_log = root / "wire.log"
            replies_file = root / "replies.json"
            script.write_text(WIRE_STUB_ENGINE, encoding="utf-8")
            replies_file.write_text(json.dumps([[42]]), encoding="utf-8")
            real_popen = S.subprocess.Popen

            def fake_popen(cmd, **kw):
                return real_popen([sys.executable, "-u", str(script), *cmd[1:]], **kw)

            with mock.patch.dict(os.environ, _clean_exact_env(), clear=True), mock.patch.object(
                S.subprocess, "Popen", fake_popen
            ):
                eng = StrataEngine(
                    "strata-poly",
                    [
                        "--wire-log",
                        str(wire_log),
                        "--replies-file",
                        str(replies_file),
                        "--batch",
                        "2",
                        "--yield-once",
                        "6",
                        "--resume",
                        "8",
                    ],
                )
                try:
                    cancel = threading.Event()
                    cancel._strata_pen_from = 4
                    prompt_10 = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
                    seen_resumes: list[tuple[int, int]] = []
                    recorded_prompt_lens: list[int] = []
                    orig_record = eng._record_recent_seq

                    def spy_record(seq, prompt_len, *a, **kw):
                        recorded_prompt_lens.append(prompt_len)
                        return orig_record(seq, prompt_len, *a, **kw)

                    class _Tracker:
                        last_stage = None

                        def mark_resume(self, r, total):
                            seen_resumes.append((r, total))
                            return False

                        def mark_prefilling_unknown(self):
                            return False

                        def mark_progress(self, *a, **kw):
                            return False

                        def mark_prefilling(self, *a, **kw):
                            return False

                        def close(self):
                            return None

                    cancel._strata_progress = _Tracker()
                    with mock.patch.object(eng, "_record_recent_seq", side_effect=spy_record):
                        toks = list(
                            eng.generate_batched(
                                prompt_10,
                                1,
                                {"temperature": 0.7, "presence_penalty": 1.5},
                                cancel,
                            )
                        )
                    self.assertIn(42, toks)
                    # Leg 1 (yielded at 6 with resume=6) + Leg 2 (resume=8 on 10-token prompt):
                    # RESUME must report total=10 (orig_len), NEVER clamped to pen_from=4!
                    self.assertIn((6, 10), seen_resumes, seen_resumes)
                    self.assertIn((8, 10), seen_resumes, seen_resumes)
                    self.assertEqual(eng.last.get("reused"), 6, eng.last)  # leg 1's reused preserved by prefill_leg_stats
                    self.assertEqual(eng.last.get("prompt_tokens"), 10, eng.last)
                    self.assertEqual(eng.slot_live[0], None)  # cleaned up after completion
                    # _record_recent_seq must receive yielded_read=6 then orig_len=10 (NEVER pen_from=4)!
                    self.assertEqual(recorded_prompt_lens, [6, 10], recorded_prompt_lens)
                finally:
                    eng.close()

            lines = [ln for ln in wire_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2, f"expected 2 BGEN lines (BYIELD + retry), got {lines}")
            for ln in lines:
                cmd, _, kv, ids = _parse_gen_wire_keys(ln)
                self.assertEqual(cmd, "BGEN", ln)
                self.assertEqual(len(ids), 10, ln)
                self.assertEqual(kv.get("pen_from"), "4", ln)
                self.assertEqual(kv.get("penalty_last_n"), "-1", ln)
                self.assertEqual(kv.get("top_k"), "0", ln)

        # Part B: Real HTTP `/v1/chat/completions` on `batch=2` triggering 2-leg wrap continuation
        with _HttpWireHarness(
            "strata-poly",
            model_arch="qwen4exp",
            has_mtp=True,
            replies_text=["abcdefghijklmno", "final answer"],
            batch=2,
        ) as h:
            h.clear_wire()
            code, resp = h.post(
                "/v1/chat/completions",
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "think step by step"}],
                    "max_tokens": 256,
                    "reasoning_budget_tokens": 4,
                },
            )
            self.assertEqual(code, 200, resp)
            lines = h.wire_lines()
            self.assertGreaterEqual(len(lines), 2, lines)
            _, _, kv1, ids1 = _parse_gen_wire_keys(lines[0])
            _, _, kv2, ids2 = _parse_gen_wire_keys(lines[1])
            self.assertNotIn("pen_from", kv1, lines[0])
            self.assertGreater(len(ids2), len(ids1))
            self.assertEqual(kv2.get("pen_from"), str(len(ids1)), lines[1])

    def test_e2e_tool_markup_retry_advances_pen_from_without_forced_text(self):
        """tool_markup_retry without forced_text omits pen_from on Pass 2 so strata-poly anchors
        penalty_from at len(prompt), avoiding penalizing Pass 1 dead markup or Pass 2 retry instructions."""
        tools = [{
            "type": "function",
            "function": {
                "name": "pwsh",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }]
        bad_call = "<tool_call>\n<function=exec>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        good_call = "<tool_call>\n<function=pwsh>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        with _HttpWireHarness(
            "strata-poly",
            model_arch="qwen4exp",
            has_mtp=True,
            replies_text=[bad_call, good_call],
            ready_line="READY 8192 stop",
            finish_stop=True,
        ) as h:
            h.clear_wire()
            code, resp = h.post(
                "/v1/chat/completions",
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "list files"}],
                    "tools": tools,
                    "reasoning_effort": "off",
                    "max_tokens": 1024,
                },
            )
            self.assertEqual(code, 200, resp)
            self.assertEqual(resp["choices"][0]["finish_reason"], "tool_calls", resp)
            self.assertEqual(
                [c["function"]["name"] for c in resp["choices"][0]["message"]["tool_calls"]],
                ["pwsh"],
            )
            lines = h.wire_lines()
            self.assertEqual(len(lines), 2, f"expected 2 GEN legs (initial + tool_markup_retry), got {lines}")
            _, _, kv1, ids1 = _parse_gen_wire_keys(lines[0])
            _, _, kv2, ids2 = _parse_gen_wire_keys(lines[1])
            self.assertEqual(kv1.get("penalty_last_n"), "-1", lines[0])
            self.assertEqual(kv2.get("penalty_last_n"), "-1", lines[1])
            self.assertEqual(kv2.get("penalty_present"), "1.5", lines[1])
            self.assertNotIn("pen_from", kv1, lines[0])
            self.assertGreater(len(ids2), len(ids1))
            # Pass 2 MUST omit pen_from (so strata-poly sets s.penalty_from = len(ids2)),
            # never carrying stale Pass-1 len(ids1).
            self.assertNotIn("pen_from", kv2, lines[1])

    def test_e2e_tool_markup_retry_advances_pen_from_with_forced_text(self):
        """tool_markup_retry with forced_text (tool_choice='required') sets Pass 2 pen_from right at
        len(prompt) - len(forced_ids), strictly after the synthetic retry note."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "pwsh",
                    "description": "Run a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"],
                    },
                },
            },
        ]
        forced_prefix = "<tool_call>\n"
        bad_body = "<function=exec>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        good_body = "<function=pwsh>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        with _HttpWireHarness(
            "strata-poly",
            model_arch="qwen4exp",
            has_mtp=True,
            replies_text=[bad_body, good_body],
            ready_line="READY 8192 stop",
            finish_stop=True,
        ) as h:
            h.clear_wire()
            code, resp = h.post(
                "/v1/chat/completions",
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "list files"}],
                    "tools": tools,
                    "tool_choice": "required",
                    "reasoning_effort": "off",
                    "max_tokens": 1024,
                },
            )
            self.assertEqual(code, 200, resp)
            self.assertEqual(resp["choices"][0]["finish_reason"], "tool_calls", resp)
            self.assertEqual(
                [c["function"]["name"] for c in resp["choices"][0]["message"]["tool_calls"]],
                ["pwsh"],
            )
            lines = h.wire_lines()
            self.assertEqual(len(lines), 2, f"expected 2 GEN legs (initial + forced tool_markup_retry), got {lines}")
            _, _, kv1, ids1 = _parse_gen_wire_keys(lines[0])
            _, _, kv2, ids2 = _parse_gen_wire_keys(lines[1])
            self.assertEqual(kv2.get("penalty_last_n"), "-1", lines[1])
            self.assertEqual(kv2.get("penalty_present"), "1.5", lines[1])
            self.assertNotIn("pen_from", kv1, lines[0])
            self.assertIn("pen_from", kv2, lines[1])
            forced_ids = h.svc.tok.encode(forced_prefix, parse_special=True)
            pen_from_2 = int(kv2["pen_from"])
            self.assertEqual(pen_from_2, len(ids2) - len(forced_ids), (pen_from_2, len(ids2), len(forced_ids)))
            self.assertGreater(pen_from_2, len(ids1), (pen_from_2, len(ids1)))
            self.assertEqual(h.svc.tok.decode(ids2[pen_from_2:]), forced_prefix)

    def test_wire_harness_uses_short_argv_and_restores_popen_on_enter_failure(self):
        """Large stub replies stay in spec.json (never exceeding Windows CreateProcessW 32 KB argv limit),
        and __enter__ failures always unwind subprocess.Popen / env patches and temp dirs."""
        huge_reply = "Need maybe Agent support agent seven b. " * 750
        with _HttpWireHarness(
            "strata-poly",
            model_arch="qwen4exp",
            replies_text=[huge_reply],
        ) as h:
            self.assertTrue(h.spawned_cmds)
            for cmd in h.spawned_cmds:
                self.assertLess(sum(len(a) for a in cmd), 2048, cmd)

        orig_popen = S.subprocess.Popen
        harness = _HttpWireHarness("strata-poly", model_arch="qwen4exp", replies_text=["ok"])
        with mock.patch.object(
            sys.modules[__name__],
            "StrataEngine",
            side_effect=OSError("simulated CreateProcess failure"),
        ):
            with self.assertRaisesRegex(OSError, "simulated CreateProcess failure"):
                harness.__enter__()
        self.assertIs(S.subprocess.Popen, orig_popen)
        self.assertIsNone(harness._td)
        self.assertEqual(harness._patches, [])


if __name__ == "__main__":
    unittest.main()
