"""Offline tests for Muse-Glimmer-1.5-30B (`--family muse`) setup registration, SafeTensors DFlash2 drafter,
CUDA/HIP PC install, Apple Silicon Metal install (`setup_mac.py` + `metal_poly_setup.py`), `strata_mcp.install_plan`,
`--custom-gguf`, shell completions, and `polystrata setup` CLI.
Offline only: no GPU, no real downloads, nothing written outside temp folders.

    PYTHONPATH=terminal python3 -B -m unittest -v terminal/tools/test_setup_muse.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "engine" / "metal"))

import setup  # noqa: E402
import setup_mac as M  # noqa: E402
from polystrata_cli import setup_cmd  # noqa: E402
from strata_control import driver_floor  # noqa: E402
from tools import metal_poly_setup as P  # noqa: E402
from tools import strata_inspect, strata_mcp  # noqa: E402

REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
REV = "3fd47b689ebdc2e160b537717cae869a85e1811a"
DFLASH2_REPO = "meta-models/Muse-Glimmer-1.5-30B-assistant"
DFLASH2_REV = "f8417c127ef82fd30337acd210ea2a89c9f9f65c"
HEX = re.compile(r"^[0-9a-f]{64}$")

MMPROJ_FILE = "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"

EXPECTED_GGUF_PINS = {
    "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf": (
        15686273120, "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"),
    "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf": (
        14115152160, "8a52c27e22b8b87391d601a379ba122d27dc7e23b97ac7a477e85ea34cf8e5e0"),
    "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf": (
        26245435936, "0ebdc4f468f57a18a26afb9bb1d62cef9afb8d98d88c2dc669a6632412606bfc"),
    "Muse-Glimmer-1.5-30B-Q8_0.gguf": (
        29612982336, "3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f"),
    MMPROJ_FILE: (
        2055298080, "c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48"),
}

EXPECTED_DFLASH2_PINS = {
    "config.json": (
        1173, "95cc5118840ab82671bce4f68b05d670b27794a1c7eedc4fdfe15e39a404f92c"),
    "model.safetensors": (
        5544328424, "8efd4ed1bdafd9f0b606a58a5c6d7fe36ae56cc0b64989140a0c5f1a8cbeecfa"),
}


def _quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*args, **kw), out.getvalue()


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_muse_gguf(
    path: Path,
    *,
    arch: str = "muse-glimmer",
    blocks: int = 52,
    n_head: int = 32,
    n_kv: int = 2,
    key_len: int = 128,
    val_len: int = 128,
    window: int = 2048,
    pattern=None,
) -> Path:
    """Write a minimal valid GGUF v3 file with Muse-Glimmer metadata and one tiny dense tensor."""
    kvs = [
        ("general.architecture", 8, _gguf_str(arch)),
        (f"{arch}.block_count", 4, struct.pack("<I", blocks)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 6656)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", n_head)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", n_kv)),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", key_len)),
        (f"{arch}.attention.value_length", 4, struct.pack("<I", val_len)),
        (f"{arch}.attention.sliding_window", 4, struct.pack("<I", window)),
    ]
    if pattern is None:
        pat = [((i + 1) % 4) != 0 for i in range(blocks)]
        kvs.append((f"{arch}.attention.sliding_window_pattern", 9,
                    struct.pack("<IQ", 7, len(pat)) + struct.pack(f"<{len(pat)}?", *pat)))
    elif isinstance(pattern, int):
        kvs.append((f"{arch}.attention.sliding_window_pattern", 4, struct.pack("<I", pattern)))
    elif isinstance(pattern, list):
        kvs.append((f"{arch}.attention.sliding_window_pattern", 9,
                    struct.pack("<IQ", 7, len(pattern)) + struct.pack(f"<{len(pattern)}?", *pattern)))

    tensor_info = (
        _gguf_str("blk.0.ffn_gate.weight")
        + struct.pack("<I", 2)
        + struct.pack("<QQ", 4, 4)
        + struct.pack("<I", 0)   # F32
        + struct.pack("<Q", 0)   # offset 0
    )
    head = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, len(kvs))
        + b"".join(_gguf_str(k) + struct.pack("<I", t) + v for k, t, v in kvs)
        + tensor_info
    )
    pad = (-len(head)) % 32
    payload = b"\x00" * (4 * 4 * 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + b"\x00" * pad + payload)
    return path


def _muse_header(
    arch: str = "muse-glimmer",
    *,
    blocks: int = 52,
    n_head: int = 32,
    n_kv: int = 2,
    key_len: int | None = 128,
    val_len: int | None = 128,
    window: int = 2048,
    pattern=None,
    omit_pattern: bool = False,
):
    meta = {
        "general.architecture": arch,
        f"{arch}.block_count": blocks,
        f"{arch}.embedding_length": 6656,
        f"{arch}.attention.head_count": n_head,
        f"{arch}.attention.head_count_kv": n_kv,
        f"{arch}.attention.sliding_window": window,
    }
    if key_len is not None:
        meta[f"{arch}.attention.key_length"] = key_len
    if val_len is not None:
        meta[f"{arch}.attention.value_length"] = val_len
    if not omit_pattern:
        meta[f"{arch}.attention.sliding_window_pattern"] = (
            [((i + 1) % 4) != 0 for i in range(blocks)] if pattern is None else pattern
        )
    return SimpleNamespace(metadata=meta, tensors=[])


class PinsAndRegistration(unittest.TestCase):
    def test_revisions_and_all_pins(self):
        self.assertEqual(setup.HF_REVISIONS[REPO], REV)
        self.assertEqual(setup.HF_REVISIONS[DFLASH2_REPO], DFLASH2_REV)
        self.assertEqual(setup.MUSE_DFLASH2_REPO, DFLASH2_REPO)
        self.assertEqual(setup.MUSE_DFLASH2_FILES, EXPECTED_DFLASH2_PINS)
        self.assertIn("muse", setup.FAMILIES)
        keys = list(setup.FAMILIES)
        self.assertEqual(keys.index("muse"), keys.index("nemochonk") + 1)

        fam = setup.FAMILIES["muse"]
        self.assertEqual(fam["title"], "Muse-Glimmer-1.5-30B")
        self.assertEqual(fam["by"], "Meta; quantized by Unsloth")
        self.assertEqual(fam["engine"], "poly")
        self.assertEqual(fam["arch"], "muse-glimmer")
        self.assertEqual(fam["tag"], "muse-")
        self.assertEqual(fam["name"], "muse-glimmer-1.5-30b")
        self.assertEqual(fam["file"], "Muse-Glimmer-1.5-30B-{q}.gguf")
        self.assertEqual(fam["shards"], 1)
        self.assertEqual(fam["hf"], f"https://huggingface.co/{REPO}/resolve/{REV}/")
        self.assertTrue(fam["vision"])
        self.assertTrue(fam.get("vision_elastic"))
        self.assertEqual(fam["vision_gpu_min_gb"], 15.0)
        self.assertEqual(fam["mmproj_hf"], f"https://huggingface.co/{REPO}/resolve/{REV}/")
        self.assertEqual(fam["mmproj"], MMPROJ_FILE)
        self.assertEqual(fam["vision_gb"], 2.1)
        self.assertEqual(fam["vision_vram_gb"], 2.8)
        self.assertEqual(fam["dflash2_repo"], DFLASH2_REPO)
        self.assertEqual(fam["dflash2_hf"], f"https://huggingface.co/{DFLASH2_REPO}/resolve/{DFLASH2_REV}/")
        self.assertEqual(fam["dflash2_files"], EXPECTED_DFLASH2_PINS)
        self.assertEqual(fam["dflash2_dir"], "muse-dflash2")
        self.assertTrue(fam["experimental"])
        self.assertTrue(fam["windows"])
        self.assertTrue(fam["custom_sizes"])
        self.assertTrue(fam["one_card"])
        self.assertEqual(fam["ran_on_gb"], 24)
        self.assertEqual(fam["row_bytes"], 13 * 2 * 2 * 128 * 2)
        self.assertEqual(fam["default_context"], 32768)
        self.assertEqual(fam["contexts"], [8192, 32768, 65536, 131072])
        self.assertEqual(fam["mac_measured"], ("UD-Q4_K_XL",))

        self.assertEqual(list(setup.family_models("muse")), ["UD-Q4_K_XL", "UD-Q3_K_XL", "UD-Q6_K_XL", "Q8_0"])
        expected_specs = {
            "UD-Q4_K_XL": (21.2, 24, 0.0, 17.5),
            "UD-Q3_K_XL": (19.7, 20, 0.0, 15.8),
            "UD-Q6_K_XL": (31.8, 36, 0.0, 28.0),
            "Q8_0": (35.2, 40, 0.0, 31.5),
        }
        dflash2_bytes = sum(sz for sz, _ in EXPECTED_DFLASH2_PINS.values())
        for q, (dl, ram, arena, beside) in expected_specs.items():
            d = fam["models"][q]
            self.assertEqual(d["download_gb"], dl, q)
            self.assertEqual(d["ram_gb"], ram, q)
            self.assertEqual(d["arena_gb"], arena, q)
            self.assertEqual(d["vram_beside_gb"], beside, q)
            self.assertNotIn("draft_model", d, "DFlash2 uses SafeTensors dflash2_files, not a .gguf draft_model")
            model_file = setup.model_file(fam, q, 1)
            total_gb = (EXPECTED_GGUF_PINS[model_file][0] + dflash2_bytes) / 1e9
            self.assertAlmostEqual(total_gb, dl, delta=0.06, msg=q)

        self.assertEqual(len(fam["sha256"]), 5)
        self.assertEqual(fam["sha256"], EXPECTED_GGUF_PINS)
        self.assertEqual(setup.REPO_PINS[REPO], EXPECTED_GGUF_PINS)
        self.assertEqual(setup.REPO_PINS[DFLASH2_REPO], EXPECTED_DFLASH2_PINS)
        for name, (size, sha) in EXPECTED_GGUF_PINS.items():
            self.assertIsInstance(size, int)
            self.assertGreater(size, 1000)
            self.assertRegex(sha, HEX, name)
            self.assertEqual(setup.file_pin(fam["hf"] + name), (size, sha))
        for name, (size, sha) in EXPECTED_DFLASH2_PINS.items():
            self.assertIsInstance(size, int)
            self.assertGreater(size, 1000)
            self.assertRegex(sha, HEX, name)
            self.assertEqual(setup.file_pin(fam["dflash2_hf"] + name), (size, sha))

    def test_arch_kv_ecosystem_completions_and_cli_help(self):
        self.assertEqual(setup.POLY_GGUF_ARCHS["muse"], ("muse-glimmer", "muse_glimmer"))
        self.assertIn("muse", setup.POLY_KV["q8_0"])
        self.assertIn("muse", setup.POLY_KV["nvfp4"])
        self.assertIn("muse", P.Q8_FAMILIES)
        self.assertIn("muse", P.NVFP4_FAMILIES)
        self.assertIn("muse", M.MAC_POLY_FAMILIES)
        self.assertIn("muse", M.smaller_model_catalog())
        self.assertIn("muse", M.model_catalog())

        self.assertEqual(strata_inspect.POLY_ARCHS["muse-glimmer"], "Muse-Glimmer-1.5-30B")
        self.assertEqual(strata_inspect.POLY_ARCHS["muse_glimmer"], "Muse-Glimmer-1.5-30B")

        self.assertIn("muse", strata_mcp.FALLBACK_FAMILIES)
        fb = strata_mcp.FALLBACK_FAMILIES["muse"]
        self.assertEqual(list(fb["models"]), list(setup.FAMILIES["muse"]["models"]))
        self.assertEqual(fb["title"], "Muse-Glimmer-1.5-30B")
        self.assertEqual(fb["mac_measured"], ("UD-Q4_K_XL",))
        for q, d in setup.FAMILIES["muse"]["models"].items():
            self.assertEqual(fb["models"][q]["download_gb"], d["download_gb"])

        setup_src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("muse = Muse-Glimmer-1.5-30B", setup_src)
        self.assertIn("muse", setup_cmd._HELP_TEXT)

        comp_dir = REPO_ROOT / "tools" / "packaging" / "completions"
        for fname in ("polystrata.bash", "polystrata.fish", "polystrata.ps1", "_polystrata"):
            text = (comp_dir / fname).read_text(encoding="utf-8")
            self.assertIn("muse", text, fname)

    def test_dense_sizing_helpers_and_parallel_note(self):
        sizes = setup.family_models("muse")
        self.assertEqual(setup.poly_default(sizes, ram=32.0, vram_gb=24.0), "UD-Q4_K_XL")
        self.assertEqual(setup.poly_default(sizes, ram=32.0, vram_gb=18.0), "UD-Q3_K_XL")
        self.assertEqual(setup.poly_default(sizes, ram=16.0, vram_gb=24.0), "UD-Q3_K_XL")
        self.assertEqual(setup.poly_default(sizes, ram=32.0, vram_gb=12.0), "UD-Q3_K_XL")
        self.assertEqual(setup.poly_ram_need(sizes["UD-Q4_K_XL"], 24.0), 24.0)
        self.assertEqual(setup.poly_ram_need(sizes["Q8_0"], 48.0), 40.0)
        self.assertTrue(setup.poly_fits(sizes["UD-Q4_K_XL"], 32.0, 24.0, False))
        self.assertFalse(setup.poly_fits(sizes["UD-Q4_K_XL"], 32.0, 16.0, False))
        self.assertFalse(setup.poly_fits(sizes["Q8_0"], 64.0, 24.0, False))
        self.assertIn("does not fit", setup.poly_verdict(sizes["UD-Q4_K_XL"], 32.0, 16.0, False))
        self.assertNotIn("before any expert", setup.poly_verdict(sizes["UD-Q4_K_XL"], 32.0, 16.0, False))
        self.assertIn("fits by setup's estimate (~24 GB of RAM", setup.poly_verdict(sizes["UD-Q4_K_XL"], 32.0, 24.0, False))
        self.assertIn("swap while loading", setup.poly_verdict(sizes["UD-Q4_K_XL"], 16.0, 24.0, False))

        for asked in (None, 1, 4):
            lines = setup.poly_parallel_note(asked, sizes["UD-Q4_K_XL"], 24.0)
            self.assertTrue(lines)
            self.assertFalse(any("expert" in ln.lower() for ln in lines), lines)

    @mock.patch.object(setup.sys, "platform", "linux")
    def test_poly_kv_card_for_nvfp4(self):
        self.assertTrue(setup.poly_kv_card("nvfp4", {"arch": "80"}, False))
        self.assertTrue(setup.poly_kv_card("nvfp4", {"arch": "89"}, False))
        self.assertTrue(setup.poly_kv_card("fp4", {"arch": "120"}, False))
        self.assertFalse(setup.poly_kv_card("nvfp4", {"arch": "75"}, False))
        self.assertFalse(setup.poly_kv_card("nvfp4", {"arch": "89"}, True))
        self.assertFalse(setup.poly_kv_card("fp4", {"arch": "gfx1201"}, True))


class CudaPcSetup(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="strata-muse-pc-")
        self.t = Path(self._tmp.name)
        self.downloads: list[str] = []
        self.verified: list[tuple[str, int, str]] = []
        self.runs: list[list[str]] = []
        self.built: list[list[str]] = []

    def tearDown(self):
        self._tmp.cleanup()

    def _run_setup(
        self,
        extra_argv=(),
        *,
        model: str | None = "UD-Q4_K_XL",
        vram: float = 24.0,
        ram: float = 32.0,
        arch: str = "89",
        hip: bool = False,
        n_gpus: int = 1,
        custom_gguf: Path | None = None,
        free_gb_fn=None,
        extra_patches=(),
    ):
        self.downloads, self.verified, self.runs, self.built = [], [], [], []
        if hip:
            nv_gpus = []
            amd_list = [{"index": i, "name": "AMD Radeon RX 7900 XTX", "vram_gb": vram, "arch": arch}
                        for i in range(n_gpus)]
        else:
            nv_gpus = [{"index": i, "name": "NVIDIA GeForce RTX 4090", "vram_gb": vram, "arch": arch,
                        "driver": "580.97"} for i in range(n_gpus)]
            amd_list = []

        def fake_download(url, dst, what=None):
            self.downloads.append(url)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"")
            setup.mark(dst)

        def fake_build_cuda(gpu, yes, llama, vision="none", toolkit=13, portable=False, **kw):
            self.built.append(gpu["archs"])
            eng = self.t / setup.ENGINE_POLY_DIR
            eng.mkdir(exist_ok=True)
            (eng / "BUILD.json").write_text(json.dumps({"source": "local", "cuda_dirs": ["/cuda/lib64"]}))
            return eng

        def fake_build_hip(gpu, llama, portable=False, **kw):
            self.built.append(gpu["archs"])
            eng = self.t / setup.ENGINE_POLY_DIR
            eng.mkdir(exist_ok=True)
            (eng / "BUILD.json").write_text(json.dumps({"source": "local-hip"}))
            return eng

        argv = ["setup.py"]
        if custom_gguf is not None:
            argv += ["--custom-gguf", str(custom_gguf)]
        else:
            argv += ["--family", "muse"]
            if model is not None:
                argv += ["--model", model]
        argv += ["--yes", "--no-start", "--models-dir", str(self.t / "models"), *extra_argv]

        patches = [
            mock.patch.dict(os.environ, {"STRATA_FEED_MODELS": "0"}),
            mock.patch.object(setup.sys, "platform", "linux"),
            mock.patch.object(setup, "POLY_PREBUILT_URL", ""),
            mock.patch.dict(setup._CUDA12_FLOORS, clear=True),
            mock.patch.object(driver_floor, "from_feed", return_value=None),
            mock.patch.object(setup, "ROOT", self.t),
            mock.patch.object(setup, "_CONTROL_HOME", self.t),
            mock.patch.object(setup, "WIN", False),
            mock.patch.object(setup, "GPU_PICK", None),
            mock.patch.object(setup, "data_folder", lambda d, *a, **k: (self.t / "data", [])),
            mock.patch.object(setup, "installed_configs", lambda: []),
            mock.patch.object(setup, "gpus", lambda: nv_gpus),
            mock.patch.object(setup, "amd_gpus", lambda *a: amd_list),
            mock.patch.object(setup, "amd_device_access_problem", lambda *a, **k: None),
            mock.patch.object(setup, "get_poly_prebuilt_hip", lambda *a, **k: False),
            mock.patch.object(setup, "get_poly_prebuilt", lambda *a, **k: False),
            mock.patch.object(setup, "ram_gb", lambda: ram),
            mock.patch.object(setup, "cpu_info", lambda: ("Test CPU", True, True)),
            mock.patch.object(setup, "cpu_cores", lambda: None),
            mock.patch.object(setup, "page_file_gb", lambda: 16.0),
            mock.patch.object(setup, "free_gb", free_gb_fn or (lambda p: 500.0)),
            mock.patch.object(setup, "pip_install", lambda *a, **k: None),
            mock.patch.object(setup, "get_llama_cpp", lambda: None),
            mock.patch.object(setup, "get_prebuilt", mock.Mock(side_effect=AssertionError("the Qwen engine"))),
            mock.patch.object(setup, "build_engine_poly", fake_build_cuda),
            mock.patch.object(setup, "build_engine_poly_hip", fake_build_hip),
            mock.patch.object(setup, "download", fake_download),
            mock.patch.object(setup, "whole_shard", lambda s: False),
            mock.patch.object(setup, "check_shards", lambda shards: None),
            mock.patch.object(setup, "verify_sha256",
                              lambda s, size, sha, own=False: self.verified.append((s.name, size, sha))),
            mock.patch.object(setup, "verify_poly_own",
                              lambda s, size, sha, fam: self.verified.append((s.name, size, sha))),
            mock.patch.object(setup, "run", lambda cmd, *a, **k: self.runs.append([str(x) for x in cmd])),
            mock.patch.object(setup, "write_run_script", lambda tag, cfg, port, *_: self.t / f"start-{tag}.sh"),
            mock.patch.object(setup, "start", mock.Mock(side_effect=AssertionError("started"))),
            mock.patch.object(sys, "argv", argv),
            *extra_patches,
        ]
        with contextlib.ExitStack() as st:
            for p in patches:
                st.enter_context(p)
            code, out = _quiet(setup.main)
        cfgs = sorted(self.t.glob("strata-muse-*.json"))
        cfg = json.loads(cfgs[-1].read_text(encoding="utf-8")) if cfgs else None
        return code, out, cfg

    def test_all_four_sizes_install_with_safetensors_dflash2(self):
        fam = setup.FAMILIES["muse"]
        df2_dir = self.t / "data" / "drafters" / "muse-dflash2"
        cases = [
            ("UD-Q4_K_XL", 24.0, 32.0),
            ("UD-Q3_K_XL", 24.0, 32.0),
            ("UD-Q6_K_XL", 32.0, 48.0),
            ("Q8_0", 48.0, 64.0),
        ]
        for q, vram, ram in cases:
            with self.subTest(model=q):
                for f in self.t.glob("strata-muse-*.json"):
                    f.unlink()
                # Clear drafters dir so each subtest verifies exact downloads
                if df2_dir.exists():
                    for child in df2_dir.iterdir():
                        child.unlink()
                code, out, cfg = self._run_setup(model=q, vram=vram, ram=ram)
                self.assertEqual(code, 0, out)
                model_file = f"Muse-Glimmer-1.5-30B-{q}.gguf"
                self.assertEqual(
                    self.downloads,
                    [fam["hf"] + model_file, fam["dflash2_hf"] + "config.json",
                     fam["dflash2_hf"] + "model.safetensors"],
                )
                self.assertEqual(
                    self.verified,
                    [
                        (model_file, *EXPECTED_GGUF_PINS[model_file]),
                        ("config.json", *EXPECTED_DFLASH2_PINS["config.json"]),
                        ("model.safetensors", *EXPECTED_DFLASH2_PINS["model.safetensors"]),
                    ],
                )
                args = cfg["args"]
                self.assertEqual(args[args.index("--max-context") + 1], "32768")
                self.assertEqual(Path(args[args.index("--model") + 1]).name, model_file)
                self.assertEqual(Path(args[args.index("--draft-model") + 1]), df2_dir / "model.safetensors")
                self.assertEqual(cfg.get("drafting"), "dflash2")
                self.assertEqual(cfg["model_name"], f"muse-glimmer-1.5-30b-{q.lower()}")
                self.assertEqual(cfg["display_name"], f"Muse-Glimmer-1.5-30B {q}")
                self.assertNotIn("--kv", args)
                self.assertNotIn("vision", cfg)
                self.assertNotIn("expert cache", out.lower())

    def test_no_draft_skips_dflash2_emits_flag_and_persists_until_mtp_on(self):
        fam = setup.FAMILIES["muse"]
        df2_dir = self.t / "data" / "drafters" / "muse-dflash2"
        code, out, cfg = self._run_setup(["--no-draft"], model="UD-Q4_K_XL", vram=24.0, ram=32.0)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.downloads, [fam["hf"] + "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"])
        self.assertNotIn("--draft-model", cfg["args"])
        self.assertIn("--no-draft", cfg["args"])
        self.assertIs(cfg.get("mtp"), False)
        self.assertNotIn("drafting", cfg)

        # Idempotent rerun without --no-draft keeps drafting off and does not download DFlash2
        code2, out2, cfg2 = self._run_setup(model="UD-Q4_K_XL", vram=24.0, ram=32.0)
        self.assertEqual(code2, 0, out2)
        self.assertEqual(self.downloads, [])
        self.assertNotIn("--draft-model", cfg2["args"])
        self.assertIn("--no-draft", cfg2["args"])
        self.assertIs(cfg2.get("mtp"), False)

        # --mtp on restores SafeTensors DFlash2 and removes --no-draft / "mtp"
        code3, out3, cfg3 = self._run_setup(["--mtp", "on"], model="UD-Q4_K_XL", vram=24.0, ram=32.0)
        self.assertEqual(code3, 0, out3)
        self.assertEqual(
            self.downloads,
            [fam["dflash2_hf"] + "config.json", fam["dflash2_hf"] + "model.safetensors"],
        )
        self.assertEqual(Path(cfg3["args"][cfg3["args"].index("--draft-model") + 1]), df2_dir / "model.safetensors")
        self.assertNotIn("--no-draft", cfg3["args"])
        self.assertNotIn("mtp", cfg3)
        self.assertEqual(cfg3.get("drafting"), "dflash2")

        # Switching back to --no-draft drops carried --draft-model and "drafting"
        code4, out4, cfg4 = self._run_setup(["--no-draft"], model="UD-Q4_K_XL", vram=24.0, ram=32.0)
        self.assertEqual(code4, 0, out4)
        self.assertNotIn("--draft-model", cfg4["args"])
        self.assertIn("--no-draft", cfg4["args"])
        self.assertNotIn("drafting", cfg4)
        self.assertIs(cfg4.get("mtp"), False)

    def test_vision_modes_yes_gpu_cpu_and_15gb_elastic_threshold(self):
        fam = setup.FAMILIES["muse"]
        cases = [
            ("yes", 24.0, True, 1024),
            ("yes", 20.0, True, 1024),   # vision_gpu_min_gb = 15.0 (elastic GPU vision) -> GPU on 20 GB card
            ("yes", 16.0, True, 1024),   # vision_gpu_min_gb = 15.0 (elastic GPU vision) -> GPU on 16 GB card
            ("yes", 12.0, False, 300),   # below 15.0 GB threshold -> CPU
            ("gpu", 24.0, True, 1024),
            ("cpu", 24.0, False, 300),
        ]
        for mode, vram, want_gpu, want_tokens in cases:
            with self.subTest(vision=mode, vram=vram):
                for f in self.t.glob("strata-muse-*.json"):
                    f.unlink()
                mm_dir = self.t / "models" / "muse-UD-Q4_K_XL"
                for p in (mm_dir / MMPROJ_FILE, mm_dir / (MMPROJ_FILE + ".done")):
                    p.unlink(missing_ok=True)
                code, out, cfg = self._run_setup(["--vision", mode], model="UD-Q4_K_XL", vram=vram, ram=32.0)
                self.assertEqual(code, 0, out)
                self.assertIn(fam["mmproj_hf"] + MMPROJ_FILE, self.downloads)
                self.assertIn((MMPROJ_FILE, *EXPECTED_GGUF_PINS[MMPROJ_FILE]), self.verified)
                vis = cfg["vision"]
                self.assertEqual(Path(vis["mmproj"]).name, MMPROJ_FILE)
                self.assertEqual(vis["gpu"], want_gpu)
                self.assertEqual(vis["max_tokens"], want_tokens)
                if not want_gpu:
                    self.assertIn("threads", vis)

    def test_kv_formats_and_idempotent_rerun(self):
        code, out, cfg = self._run_setup(["--kv", "q8_0"], model="UD-Q4_K_XL", vram=24.0, ram=32.0)
        self.assertEqual(code, 0, out)
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")
        self.assertNotIn("not used with Muse-Glimmer-1.5-30B", out)

        code, out, cfg = self._run_setup(["--kv", "nvfp4"], model="UD-Q4_K_XL", vram=24.0, ram=32.0, arch="89")
        self.assertEqual(code, 0, out)
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "nvfp4")

        code, out, cfg = self._run_setup(["--kv", "fp4"], model="UD-Q4_K_XL", vram=24.0, ram=32.0, arch="120")
        self.assertEqual(code, 0, out)
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "nvfp4")
        self.assertNotIn("not used with Muse-Glimmer-1.5-30B", out)

        code2, out2, cfg2 = self._run_setup(model="UD-Q4_K_XL", vram=24.0, ram=32.0, arch="120")
        self.assertEqual(code2, 0, out2)
        self.assertEqual(cfg2["args"][cfg2["args"].index("--kv") + 1], "nvfp4")

        code3, out3, cfg3 = self._run_setup(["--kv", "fp16"], model="UD-Q4_K_XL", vram=24.0, ram=32.0, arch="120")
        self.assertEqual(code3, 0, out3)
        self.assertNotIn("--kv", cfg3["args"])

    def test_gguf_dir_and_custom_gguf_with_safetensors_dflash2(self):
        fam = setup.FAMILIES["muse"]
        df2_dir = self.t / "data" / "drafters" / "muse-dflash2"
        # 1) --gguf-dir skips model download and fetches SafeTensors DFlash2 into data/drafters/muse-dflash2
        gdir = self.t / "my-muse"
        gdir.mkdir()
        model_file = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
        (gdir / model_file).write_bytes(b"stub")
        code, out, cfg = self._run_setup(["--gguf-dir", str(gdir)], model="UD-Q4_K_XL", vram=24.0, ram=32.0)
        self.assertEqual(code, 0, out)
        self.assertEqual(
            self.downloads,
            [fam["dflash2_hf"] + "config.json", fam["dflash2_hf"] + "model.safetensors"],
        )
        self.assertEqual(Path(cfg["args"][cfg["args"].index("--model") + 1]), gdir / model_file)
        self.assertEqual(Path(cfg["args"][cfg["args"].index("--draft-model") + 1]), df2_dir / "model.safetensors")

        # 2) --custom-gguf with offered quant reuses existing verified SafeTensors DFlash2
        cdir = self.t / "custom-offered"
        cdir.mkdir()
        _write_muse_gguf(cdir / model_file, arch="muse-glimmer")
        for f in self.t.glob("strata-muse-*.json"):
            f.unlink()
        code2, out2, cfg2 = self._run_setup(custom_gguf=cdir, vram=24.0, ram=32.0)
        self.assertEqual(code2, 0, out2)
        self.assertEqual(self.downloads, [])
        self.assertEqual(Path(cfg2["args"][cfg2["args"].index("--model") + 1]), cdir / model_file)
        self.assertEqual(Path(cfg2["args"][cfg2["args"].index("--draft-model") + 1]), df2_dir / "model.safetensors")

        # 3) --custom-gguf with unoffered quant (Q4_K_M, arch muse_glimmer) gets SafeTensors DFlash2 (and skips on --no-draft)
        cdir2 = self.t / "custom-q4km"
        cdir2.mkdir()
        q4km = _write_muse_gguf(cdir2 / "Muse-Glimmer-1.5-30B-Q4_K_M.gguf", arch="muse_glimmer")
        saved_models = dict(setup.FAMILIES["muse"]["models"])
        try:
            for f in self.t.glob("strata-muse-*.json"):
                f.unlink()
            code3, out3, cfg3 = self._run_setup(custom_gguf=q4km, vram=24.0, ram=32.0)
            self.assertEqual(code3, 0, out3)
            self.assertEqual(Path(cfg3["args"][cfg3["args"].index("--model") + 1]), q4km)
            self.assertEqual(Path(cfg3["args"][cfg3["args"].index("--draft-model") + 1]), df2_dir / "model.safetensors")
            self.assertIn("not one setup offers", out3)

            for f in self.t.glob("strata-muse-*.json"):
                f.unlink()
            code4, out4, cfg4 = self._run_setup(["--no-draft"], custom_gguf=q4km, vram=24.0, ram=32.0)
            self.assertEqual(code4, 0, out4)
            self.assertNotIn("--draft-model", cfg4["args"])
            self.assertIn("--no-draft", cfg4["args"])
        finally:
            setup.FAMILIES["muse"]["models"].clear()
            setup.FAMILIES["muse"]["models"].update(saved_models)

    def test_dflash2_split_and_same_drive_disk_space_checks(self):
        fam = setup.FAMILIES["muse"]
        data_root = self.t / "data"
        data_root.mkdir(exist_ok=True)
        df2_dir = data_root / "drafters" / "muse-dflash2"
        real_stat = os.stat
        real_fail = setup.fail

        class _StatProxy:
            def __init__(self, st, dev):
                self._st = st
                self.st_dev = dev

            def __getattr__(self, name):
                return getattr(self._st, name)

        data_prefixes = (os.path.abspath(data_root), os.path.realpath(data_root))

        def _split_stat(path, *a, **kw):
            st = real_stat(path, *a, **kw)
            ap = os.path.abspath(os.fspath(path))
            if any(ap == pref or ap.startswith(pref + os.sep) for pref in data_prefixes):
                return _StatProxy(st, st.st_dev + 1)
            return st

        # (a) --custom-gguf on a tight/read-only source volume (0.5 GB free) while data has 50 GB free:
        #     disk check succeeds without charging models_dir and downloads DFlash2 into data/drafters/muse-dflash2.
        ro_dir = self.t / "ro-source"
        ro_dir.mkdir()
        ro_file = _write_muse_gguf(ro_dir / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", arch="muse-glimmer")
        checked_paths: list[Path] = []

        def free_ro(p: Path) -> float:
            checked_paths.append(p)
            ap = os.path.abspath(p)
            if any(ap == pref or ap.startswith(pref + os.sep) for pref in data_prefixes):
                return 50.0
            return 0.5

        code_a, out_a, cfg_a = self._run_setup(
            custom_gguf=ro_file, vram=24.0, ram=32.0,
            free_gb_fn=free_ro,
            extra_patches=(mock.patch.object(setup.os, "stat", side_effect=_split_stat),),
        )
        self.assertEqual(code_a, 0, out_a)
        self.assertEqual(
            self.downloads,
            [fam["dflash2_hf"] + "config.json", fam["dflash2_hf"] + "model.safetensors"],
        )
        self.assertEqual(Path(cfg_a["args"][cfg_a["args"].index("--draft-model") + 1]), df2_dir / "model.safetensors")
        self.assertFalse(any(os.path.abspath(p) == os.path.abspath(ro_dir) for p in checked_paths), checked_paths)

        # Clear drafter files before subsequent disk space tests.
        for child in df2_dir.iterdir():
            child.unlink()
        for f in self.t.glob("strata-muse-*.json"):
            f.unlink()

        # (b) Split-drive tight data volume (models_dir=100 GB, data=3 GB): fails naming df2_root (~8 GB needed);
        #     with 10 GB free on data (>= ~7.54 GB for DFlash2 + 2 GB margin) split-drive succeeds.
        def free_tight_data(p: Path) -> float:
            ap = os.path.abspath(p)
            if any(ap == pref or ap.startswith(pref + os.sep) for pref in data_prefixes):
                return 3.0
            return 100.0

        failures_b: list[tuple[str, str | None]] = []

        def _cap_fail_b(msg, hint=None, **kw):
            failures_b.append((str(msg), hint))
            real_fail(msg, hint, **kw)

        with self.assertRaises(SystemExit) as cm_b:
            self._run_setup(
                model="UD-Q4_K_XL", vram=24.0, ram=32.0,
                free_gb_fn=free_tight_data,
                extra_patches=(
                    mock.patch.object(setup.os, "stat", side_effect=_split_stat),
                    mock.patch.object(setup, "fail", side_effect=_cap_fail_b),
                ),
            )
        self.assertNotEqual(cm_b.exception.code, 0)
        self.assertEqual(len(failures_b), 1)
        self.assertIn(str(data_root), failures_b[0][0])
        self.assertIn("need ~8 GB", failures_b[0][0])
        self.assertIn("--no-draft", failures_b[0][1] or "")

        def free_ok_split_data(p: Path) -> float:
            ap = os.path.abspath(p)
            if any(ap == pref or ap.startswith(pref + os.sep) for pref in data_prefixes):
                return 10.0
            return 100.0

        code_b2, out_b2, _ = self._run_setup(
            model="UD-Q4_K_XL", vram=24.0, ram=32.0,
            free_gb_fn=free_ok_split_data,
            extra_patches=(mock.patch.object(setup.os, "stat", side_effect=_split_stat),),
        )
        self.assertEqual(code_b2, 0, out_b2)

        # (c) Same-drive fresh install where models_dir does NOT exist yet:
        #     model (~15.7 GB) + DFlash2 (~5.5 GB) + 2 GB = ~23.2 GB (> 22 GB free), and with vision +2.1 GB = ~25.3 GB (> 24 GB free).
        #     Both must fail even though each component individually fits in 22 / 24 GB and models_dir does not exist yet.
        for child in df2_dir.iterdir():
            child.unlink()
        models_dir = self.t / "models" / "muse-UD-Q4_K_XL"
        if models_dir.exists():
            shutil.rmtree(models_dir)
        self.assertFalse(models_dir.exists())

        for extra, free_val, want_need in (([], 22.0, "need ~23 GB"), (["--vision", "yes"], 24.0, "need ~25 GB")):
            with self.subTest(extra=extra, free_val=free_val):
                self.assertFalse(models_dir.exists())
                failures_c: list[tuple[str, str | None]] = []

                def _cap_fail_c(msg, hint=None, **kw):
                    failures_c.append((str(msg), hint))
                    real_fail(msg, hint, **kw)

                with self.assertRaises(SystemExit) as cm_c:
                    self._run_setup(
                        extra, model="UD-Q4_K_XL", vram=24.0, ram=32.0,
                        free_gb_fn=lambda p, v=free_val: v,
                        extra_patches=(mock.patch.object(setup, "fail", side_effect=_cap_fail_c),),
                    )
                self.assertNotEqual(cm_c.exception.code, 0)
                self.assertEqual(len(failures_c), 1)
                self.assertIn(str(data_root), failures_c[0][0])
                self.assertIn(want_need, failures_c[0][0])
                self.assertFalse(models_dir.exists())

    def test_negative_and_edge_cases(self):
        # 1) <24 GB VRAM warning on 16 GB card (and 20 GB card with UD-Q3_K_XL)
        code, out, _ = self._run_setup(model="UD-Q4_K_XL", vram=16.0, ram=32.0)
        self.assertEqual(code, 0, out)
        self.assertIn("takes about 17.5 GB of VRAM", out)
        self.assertIn("going on with 16 GB of VRAM", out)

        code20, out20, _ = self._run_setup(model="UD-Q3_K_XL", vram=20.0, ram=32.0)
        self.assertEqual(code20, 0, out20)
        self.assertIn("has run on no card under 24 GB", out20)

        # 2) HIP warns untested on AMD, skips DFlash2 download, and rejects --kv nvfp4 / fp4 cleanly
        for kv_arg in ("nvfp4", "fp4"):
            with self.subTest(hip_kv=kv_arg):
                for f in self.t.glob("strata-muse-*.json"):
                    f.unlink()
                code_h, out_h, cfg_h = self._run_setup(["--kv", kv_arg], model="UD-Q4_K_XL", vram=24.0, ram=32.0,
                                                       arch="gfx1100", hip=True)
                self.assertEqual(code_h, 0, out_h)
                self.assertIn("on the AMD card has not been tried", out_h)
                self.assertIn("--kv nvfp4 needs an NVIDIA card from Ampere on", out_h)
                self.assertNotIn("--kv", cfg_h["args"])
                self.assertNotIn("--draft-model", cfg_h["args"])
                self.assertFalse(any("safetensors" in u for u in self.downloads), self.downloads)

        # 3) <SM80 Turing CUDA card rejects --kv nvfp4 cleanly
        for f in self.t.glob("strata-muse-*.json"):
            f.unlink()
        code_t, out_t, cfg_t = self._run_setup(["--kv", "nvfp4"], model="UD-Q4_K_XL", vram=24.0, ram=32.0, arch="75")
        self.assertEqual(code_t, 0, out_t)
        self.assertIn("--kv nvfp4 needs an NVIDIA card from Ampere on", out_t)
        self.assertNotIn("--kv", cfg_t["args"])

        # 4) Invalid size rejected (both unknown quant and quant from another family)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            self._run_setup(model="Q4_0", vram=24.0, ram=32.0)
        self.assertNotEqual(cm.exception.code, 0)
        with self.assertRaises(SystemExit) as cm_other:
            self._run_setup(model="Q4_K_M", vram=24.0, ram=32.0)
        self.assertNotEqual(cm_other.exception.code, 0)

        # 5) Invalid --context rejected
        with self.assertRaises(SystemExit) as cm2:
            self._run_setup(["--context", "8"], model="UD-Q4_K_XL", vram=24.0, ram=32.0)
        self.assertNotEqual(cm2.exception.code, 0)
        with self.assertRaises(SystemExit) as cm3:
            self._run_setup(["--context", "2000000"], model="UD-Q4_K_XL", vram=24.0, ram=32.0)
        self.assertNotEqual(cm3.exception.code, 0)

        # 6) Multi-GPU warns one_card only and uses single card
        code_m, out_m, cfg_m = self._run_setup(["--gpus", "0,1"], model="UD-Q4_K_XL", vram=24.0, ram=64.0, n_gpus=2)
        self.assertEqual(code_m, 0, out_m)
        self.assertIn("runs on one card so far", out_m)
        self.assertNotIn("layer_split", cfg_m)


class MacMetalSetup(unittest.TestCase):
    def _run_mac(
        self,
        argv,
        *,
        ram_gb=64,
        chip="Apple M5 Pro",
        perf_cores=10,
        prev_cfg=None,
        arch="muse-glimmer",
        seed_dflash2=True,
        no_download_models=True,
    ):
        with tempfile.TemporaryDirectory(prefix="strata-muse-mac-") as tmp:
            root = Path(tmp)
            fam = setup.FAMILIES["muse"]
            for q in setup.family_models("muse"):
                _write_muse_gguf(root / setup.model_file(fam, q, 1), arch=arch)
            (root / MMPROJ_FILE).write_bytes(b"fixture-mmproj")
            df2_dir = root / "drafters" / "muse-dflash2"
            if seed_dflash2:
                df2_dir.mkdir(parents=True, exist_ok=True)
                for fname in EXPECTED_DFLASH2_PINS:
                    (df2_dir / fname).write_bytes(b"fixture-dflash2")
            if prev_cfg is not None:
                (root / "strata-muse-ud-q4_k_xl.json").write_text(json.dumps(prev_cfg), encoding="utf-8")

            warns: list[str] = []
            says: list[str] = []
            downloads: list[str] = []

            def fake_download(url, dst, what=None):
                downloads.append(url)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"dl")
                setup.mark(dst)

            with contextlib.ExitStack() as stack:
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, "ROOT", new=root)
                patch(setup, "_CONTROL_HOME", new=root)
                patch(setup, "feed_models_setup")
                patch(M, "mac_configs", return_value=[])
                patch(M, "mac_info", return_value={
                    "chip": chip, "ram_gb": ram_gb, "macos": "26.0", "arm64": True,
                    "clt": "/tools", "perf_cores": perf_cores,
                })
                patch(setup, "data_folder", return_value=(root, []))
                patch(setup, "free_gb", return_value=1000)
                patch(setup, "pip_install")
                patch(setup, "llama_override", return_value=root / "llama")
                patch(M, "build_engine", return_value=root / "strata-poly")
                patch(M, "build_vision", return_value=root / "strata-vision")
                patch(setup, "download", side_effect=fake_download)
                patch(setup, "done", side_effect=lambda p: Path(p).is_file())
                patch(setup, "verify_sha256")
                patch(setup, "check_shards")
                patch(setup, "run")
                patch(setup, "find_in", return_value=None)
                patch(M.shutil, "copyfile")
                patch(setup, "write_run_script", return_value=root / "run.sh")
                patch(M, "start", side_effect=AssertionError("started"))
                patch(setup, "warn", side_effect=lambda msg, *a: warns.append(str(msg)))
                patch(setup, "say", side_effect=lambda msg="", *a: says.append(str(msg)))
                patch(setup, "ok")
                patch(setup, "step")
                extra = ["--no-download-models"] if no_download_models else []
                rc = M.main(["--family", "muse", "--gguf-dir", str(root), "--yes", "--no-start", *extra, *argv])
            cfgs = sorted(root.glob("strata-muse-*.json"))
            cfg = json.loads(cfgs[-1].read_text(encoding="utf-8")) if cfgs else None
            return rc, cfg, warns, says, downloads

    def test_mac_default_size_context_and_safetensors_dflash2_across_ram_tiers(self):
        for ram_gb, want_model, want_ctx in ((32, "UD-Q4_K_XL", "32768"), (64, "UD-Q4_K_XL", "32768"),
                                             (256, "UD-Q4_K_XL", "32768"), (16, "UD-Q3_K_XL", "8192")):
            with self.subTest(ram_gb=ram_gb):
                rc, cfg, _, says, downloads = self._run_mac(["--vision", "no"], ram_gb=ram_gb)
                self.assertEqual(rc, 0)
                self.assertEqual(downloads, [])
                args = cfg["args"]
                self.assertEqual(Path(args[args.index("--model") + 1]).name, f"Muse-Glimmer-1.5-30B-{want_model}.gguf")
                self.assertEqual(args[args.index("--max-context") + 1], want_ctx)
                draft_path = Path(args[args.index("--draft-model") + 1])
                self.assertEqual(draft_path.name, "model.safetensors")
                self.assertEqual(draft_path.parent.name, "muse-dflash2")
                self.assertEqual(cfg.get("drafting"), "dflash2")
                self.assertEqual(cfg["arch"], "muse-glimmer")
                self.assertEqual(cfg["backend"], "metal")
                self.assertNotIn("--kv", args)
                self.assertTrue(any("effective KV format: q8_0" in s for s in says), says)

    def test_mac_downloads_safetensors_dflash2_and_skips_on_no_draft(self):
        fam = setup.FAMILIES["muse"]
        rc, cfg, _, _, downloads = self._run_mac(
            ["--vision", "no"], ram_gb=64, seed_dflash2=False, no_download_models=False,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            downloads,
            [fam["dflash2_hf"] + "config.json", fam["dflash2_hf"] + "model.safetensors"],
        )
        self.assertEqual(Path(cfg["args"][cfg["args"].index("--draft-model") + 1]).name, "model.safetensors")
        self.assertEqual(cfg.get("drafting"), "dflash2")

        rc_nd, cfg_nd, _, _, downloads_nd = self._run_mac(
            ["--vision", "no", "--no-draft"], ram_gb=64, seed_dflash2=False, no_download_models=False,
        )
        self.assertEqual(rc_nd, 0)
        self.assertEqual(downloads_nd, [])
        self.assertNotIn("--draft-model", cfg_nd["args"])
        self.assertIn("--no-draft", cfg_nd["args"])
        self.assertIs(cfg_nd.get("mtp"), False)
        self.assertNotIn("drafting", cfg_nd)

    def test_mac_poly_kv_and_vision_and_draft_persistence(self):
        for cli_kv, want_kv in (("q8_0", "q8_0"), ("nvfp4", "nvfp4"), ("fp4", "nvfp4"), ("fp16", "fp16")):
            with self.subTest(poly_kv=cli_kv):
                rc, cfg, _, says, _ = self._run_mac(["--vision", "no", "--poly-kv", cli_kv], ram_gb=64)
                self.assertEqual(rc, 0)
                self.assertEqual(P.flag_value(cfg["args"], "--kv"), want_kv)
                self.assertTrue(any(f"effective KV format: {want_kv}" in s for s in says), says)

        rc_gpu, cfg_gpu, warns_gpu, _, _ = self._run_mac(["--vision", "gpu"], ram_gb=64)
        self.assertEqual(rc_gpu, 0)
        self.assertTrue(cfg_gpu["vision"]["gpu"])
        self.assertEqual(Path(cfg_gpu["vision"]["mmproj"]).name, MMPROJ_FILE)
        self.assertNotIn("threads", cfg_gpu["vision"])
        self.assertFalse(any("no Metal kernels" in w for w in warns_gpu))

        rc_cpu, cfg_cpu, _, _, _ = self._run_mac(["--vision", "cpu"], ram_gb=64, perf_cores=12)
        self.assertEqual(rc_cpu, 0)
        self.assertFalse(cfg_cpu["vision"]["gpu"])
        self.assertEqual(cfg_cpu["vision"]["threads"], 12)

        rc_nd, cfg_nd, _, _, _ = self._run_mac(["--vision", "no", "--no-draft"], ram_gb=64)
        self.assertEqual(rc_nd, 0)
        self.assertNotIn("--draft-model", cfg_nd["args"])
        self.assertIn("--no-draft", cfg_nd["args"])
        self.assertIs(cfg_nd.get("mtp"), False)
        self.assertNotIn("drafting", cfg_nd)

        rc_keep, cfg_keep, _, _, _ = self._run_mac(["--vision", "no"], ram_gb=64, prev_cfg=cfg_nd)
        self.assertEqual(rc_keep, 0)
        self.assertNotIn("--draft-model", cfg_keep["args"])
        self.assertIn("--no-draft", cfg_keep["args"])
        self.assertIs(cfg_keep.get("mtp"), False)

        rc_on, cfg_on, _, _, _ = self._run_mac(["--vision", "no", "--mtp", "on"], ram_gb=64, prev_cfg=cfg_nd)
        self.assertEqual(rc_on, 0)
        self.assertIn("--draft-model", cfg_on["args"])
        self.assertNotIn("--no-draft", cfg_on["args"])
        self.assertNotIn("mtp", cfg_on)
        self.assertEqual(cfg_on.get("drafting"), "dflash2")

        # Switching from enabled dflash2 back to --no-draft clears carried "drafting" and "--draft-model"
        rc_off, cfg_off, _, _, _ = self._run_mac(["--vision", "no", "--no-draft"], ram_gb=64, prev_cfg=cfg_on)
        self.assertEqual(rc_off, 0)
        self.assertNotIn("--draft-model", cfg_off["args"])
        self.assertIn("--no-draft", cfg_off["args"])
        self.assertNotIn("drafting", cfg_off)
        self.assertIs(cfg_off.get("mtp"), False)

    def test_metal_poly_setup_kv_validation_estimator_and_no_defer_rank(self):
        ap = argparse.ArgumentParser()
        ap.add_argument("--family")
        P.add_arguments(ap)
        for kv in ("fp16", "q8_0", "nvfp4", "fp4"):
            P.validate(ap.parse_args(["--family", "muse", "--poly-kv", kv]), M.MAC_POLY_FAMILIES)
        with self.assertRaises(ValueError):
            P.validate(ap.parse_args(["--family", "muse", "--poly-kv", "q4_0"]), M.MAC_POLY_FAMILIES)

        # kv_header_error wording reflects Qwen4 % 16 vs Muse-Glimmer % 32
        err_empty = P.kv_header_error([], "nvfp4")
        self.assertIn("multiple of 16 for Qwen4 / multiple of 32 for Muse-Glimmer", err_empty)
        err_bad_dim = P.kv_header_error([_muse_header("muse-glimmer", key_len=48, val_len=48)], "nvfp4")
        self.assertIn("multiple of 16 for Qwen4 / multiple of 32 for Muse-Glimmer", err_bad_dim)

        for arch in ("muse-glimmer", "muse_glimmer"):
            hdr = _muse_header(arch)
            self.assertIsNone(P.kv_header_error([hdr], "q8_0"))
            self.assertIsNone(P.kv_header_error([hdr], "nvfp4"))
            self.assertIsNone(P.kv_header_error([hdr], "fp4"))

            self.assertIsNotNone(P.kv_header_error([_muse_header(arch, key_len=48, val_len=48)], "q8_0"))
            self.assertIsNotNone(P.kv_header_error([_muse_header(arch, key_len=128, val_len=64)], "q8_0"))
            self.assertIsNotNone(P.kv_header_error([_muse_header(arch, n_head=64, n_kv=2)], "nvfp4"))

            swa_rows = 3072
            q8_row = 2 * 2 * (128 + 8)      # 544
            nv4_row = 2 * 2 * (64 + 8)      # 288
            fp16_row = 2 * 2 * 256          # 1024

            est_auto = P.estimate([hdr], 32768, kv="auto", memory="balanced", parallel=1, prompt_batch=1024)
            self.assertIsNone(est_auto["reason"])
            self.assertEqual(est_auto["kv_format"], "q8_0")
            self.assertEqual(est_auto["attention_layers"], 52)
            self.assertEqual(est_auto["recurrent_bytes"], 0)
            self.assertEqual(est_auto["kv_initial_bytes"], 39 * q8_row * swa_rows + 13 * q8_row * 4096)
            self.assertEqual(est_auto["kv_max_bytes"], 39 * q8_row * swa_rows + 13 * q8_row * 32768)

            est_nv4 = P.estimate([hdr], 32768, kv="fp4", memory="legacy", parallel=2, prompt_batch=1024)
            self.assertEqual(est_nv4["kv_format"], "nvfp4")
            self.assertEqual(est_nv4["sequence_count"], 3)
            self.assertEqual(est_nv4["kv_max_bytes"], (39 * q8_row * swa_rows + 13 * nv4_row * 32768) * 3)
            self.assertEqual(est_nv4["kv_initial_bytes"], est_nv4["kv_max_bytes"])

            est_fp16 = P.estimate([_muse_header(arch, omit_pattern=True)], 32768, kv="fp16", memory="balanced")
            self.assertEqual(est_fp16["kv_format"], "fp16")
            self.assertEqual(est_fp16["kv_max_bytes"], 39 * fp16_row * swa_rows + 13 * fp16_row * 32768)

            est_scalar_pat = P.estimate([_muse_header(arch, pattern=4)], 32768, kv="q8_0", memory="balanced")
            self.assertEqual(est_scalar_pat["kv_max_bytes"], est_auto["kv_max_bytes"])

        # recommend_poly_args must NOT emit --defer-rank 0 for dense muse even under partial_cache
        muse_plan = P.recommend_poly_args(
            {"chip": "Apple M4", "ram_gb": 24.0},
            family="muse",
            model="UD-Q4_K_XL",
            model_spec=setup.FAMILIES["muse"]["models"]["UD-Q4_K_XL"],
            context=32768,
            parallel=1,
        )
        self.assertEqual(muse_plan["regime"], "partial_cache")
        self.assertNotIn("--defer-rank", muse_plan["args"])

        # Sanity: MoE family under partial_cache still gets --defer-rank 0
        moe_plan = P.recommend_poly_args(
            {"chip": "Apple M4", "ram_gb": 16.0},
            family="qwen4",
            model="UD-Q4_K_XL",
            model_spec=setup.QWEN4_FAMILIES["qwen4"]["models"]["UD-Q4_K_XL"],
            context=32768,
            parallel=1,
        )
        self.assertEqual(moe_plan["regime"], "partial_cache")
        self.assertIn("--defer-rank", moe_plan["args"])


class StrataMcpMacPlan(unittest.TestCase):
    def test_install_plan_on_mac_picks_ud_q4_k_xl_on_32gb_and_64gb(self):
        for ram_gb, want_model in ((256.0, "UD-Q4_K_XL"), (64.0, "UD-Q4_K_XL"),
                                   (32.0, "UD-Q4_K_XL"), (16.0, "UD-Q3_K_XL")):
            with self.subTest(ram_gb=ram_gb):
                s = strata_mcp.Strata(ROOT)
                hw = {
                    "mac": {"chip": "Apple M5 Pro", "unified_gb": ram_gb, "macos": "26.0", "arm64": True},
                    "ram_gb": ram_gb,
                    "gpus": [{"index": 0, "vendor": "apple", "name": "Apple M5 Pro", "usable": True,
                              "vram_gb": 0.0, "unified_gb": ram_gb}],
                    "engine_vendor": "metal",
                    "nvidia_smi": False,
                }
                with mock.patch.object(s, "hardware", return_value=hw), \
                        mock.patch.object(s, "disk_free", return_value=500.0):
                    plan, args = strata_mcp.Tools(s).install_plan(
                        family="muse", model=None, context=None, vision=None, kv=None,
                        gpu=None, gpus=None, backend=None, low_ram=None, port=None, data_dir=None,
                    )
                self.assertEqual(plan["family"], "muse")
                self.assertEqual(plan["model"], want_model)
                self.assertIn("--family", args)
                self.assertEqual(args[args.index("--model") + 1], want_model)


class PolystrataCliForwarding(unittest.TestCase):
    def test_polystrata_setup_forwards_family_muse(self):
        seen = []

        def fake_runner(cmd, **kw):
            seen.append((list(cmd), kw))
            return SimpleNamespace(returncode=0)

        out, err = io.StringIO(), io.StringIO()
        rc = setup_cmd.run_setup_cli(
            ["--family", "muse", "--model", "UD-Q4_K_XL", "--kv", "nvfp4", "--vision", "gpu", "--yes", "--no-start"],
            runner=fake_runner,
            stdout=out,
            stderr=err,
            terminal_root=ROOT,
        )
        self.assertEqual(rc, 0, err.getvalue())
        self.assertEqual(len(seen), 1)
        cmd, _ = seen[0]
        self.assertEqual(Path(cmd[1]), ROOT / "setup.py")
        self.assertEqual(
            cmd[2:],
            ["--family", "muse", "--model", "UD-Q4_K_XL", "--kv", "nvfp4", "--vision", "gpu", "--yes", "--no-start"],
        )

    def test_polystrata_setup_help_mentions_muse(self):
        out, err = io.StringIO(), io.StringIO()
        rc = setup_cmd.run_setup_cli(["--help"], stdout=out, stderr=err, terminal_root=ROOT)
        self.assertEqual(rc, 0)
        self.assertIn("muse", out.getvalue())


if __name__ == "__main__":
    unittest.main()
