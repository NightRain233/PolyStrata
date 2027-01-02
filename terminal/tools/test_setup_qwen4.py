"""Tests for Qwen4-35B-A3B on strata-poly (--family qwen4, pinned Unsloth 2-shard GGUF & DFlash2 hashes,
strata-poly installer config, shard-2 PLE hardlink reuse, --inspect / --custom-gguf, and
strata_control.models.plan_import). No GPU or network needed.

    python -m pytest terminal/tools/test_setup_qwen4.py
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import setup  # noqa: E402
import strata_inspect as SI  # noqa: E402
from strata_control import drafting, gguf_preflight, models as sc_models  # noqa: E402
from serve import server as S  # noqa: E402

HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
GPU_NV = {"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch": 89, "driver": "581.57", "count": 1}
GPU_AMD = {"index": 0, "name": "Radeon RX 9070 XT", "vram_gb": 16.0, "arch": "gfx1201", "archs": ["gfx1201"], "count": 1}


def stage_shipped_profile(root: Path):
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    name = setup.QWEN4_FAMILIES["qwen4"]["profile"]
    (data / name).write_bytes((ROOT / "data" / name).read_bytes())


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*args, **kw), out.getvalue()


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "qwen4exp",
    embd: int = 2048,
    blocks: int = 41,
    nextn: int = 1,
    experts: int = 256,
    pre: str = "qwen4",
    include_merges: bool = True,
    extra_tensors: tuple[str, ...] = (),
) -> None:
    """Write a minimal valid GGUF v3 file with bounded metadata + small F32/Q8_0 tensors for inspect & preflight tests."""
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _gguf_str(arch)),
        ("general.alignment", 4, struct.pack("<I", 32)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", embd)),
        (f"{arch}.block_count", 4, struct.pack("<I", blocks)),
        (f"{arch}.expert_count", 4, struct.pack("<I", experts)),
        ("tokenizer.ggml.model", 8, _gguf_str("gpt2")),
        ("tokenizer.ggml.pre", 8, _gguf_str(pre)),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _gguf_str("a") + _gguf_str("b")),
    ]
    if nextn:
        kvs.append((f"{arch}.nextn_predict_layers", 4, struct.pack("<I", nextn)))
    if include_merges:
        kvs.append(("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + _gguf_str("a b")))

    last_blk = blocks - 1
    tensor_specs = [
        ("output_norm.weight", [embd], 0, embd * 4),
        ("blk.0.ffn_gate_exps.weight", [32, 1, 1], 8, 34),
        (f"blk.{last_blk}.ffn_gate_exps.weight", [32, 1, 1], 8, 34),
        *((name, [8], 0, 32) for name in extra_tensors),
    ]
    buf = bytearray()
    buf += b"GGUF" + struct.pack("<IQQ", 3, len(tensor_specs), len(kvs))
    for k, vtype, raw in kvs:
        buf += _gguf_str(k) + struct.pack("<I", vtype) + raw
    off = 0
    payload = bytearray()
    for name, dims, ttype, nbytes in tensor_specs:
        buf += _gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, off)
        payload += b"\x00" * nbytes
        pad = (-nbytes) % 32
        payload += b"\x00" * pad
        off += nbytes + pad
    pad_hdr = (-len(buf)) % 32
    buf += b"\x00" * pad_hdr
    buf += payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


class Qwen4CatalogAndPins(unittest.TestCase):
    def test_qwen4_is_isolated_from_pinned_tables_and_uses_strata_poly(self):
        self.assertNotIn("qwen4", setup.FAMILIES)
        self.assertNotIn("qwen4", setup.OWN_PATH_FAMILIES)
        self.assertIn("qwen4", setup.QWEN4_FAMILIES)
        self.assertEqual(setup.QWEN4_FAMILIES["qwen4"]["engine"], "poly")
        self.assertFalse(hasattr(setup, "ENGINE_Q4_LITE_DIR"))
        self.assertFalse(hasattr(setup, "get_q4_lite_prebuilt"))

    def test_revisions_and_all_file_pins_are_valid(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]
        self.assertRegex(setup.HF_REVISIONS[setup.QWEN4_REPO], HEX40)
        self.assertRegex(setup.HF_REVISIONS[setup.QWEN4_DFLASH2_REPO], HEX40)
        self.assertIn(setup.QWEN4_REPO, setup.REPO_PINS)
        self.assertIn(setup.QWEN4_DFLASH2_REPO, setup.REPO_PINS)
        self.assertEqual(fam["arch"], "qwen4exp")
        self.assertEqual(fam["tag"], "qwen4-")

        expected_menu = ("UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-Q4_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL")
        self.assertEqual(tuple(fam["models"]), expected_menu)
        for m in expected_menu:
            self.assertIn(m, fam["models"])
            sizes = []
            for i in (1, 2):
                fname = fam["file"].format(q=m, i=i)
                self.assertIn(fname, fam["sha256"])
                sz, sha = fam["sha256"][fname]
                sizes.append(sz)
                self.assertGreater(sz, 10_000_000_000)
                self.assertRegex(sha, HEX64)
                url = fam["hf"].format(q=m) + fname
                self.assertEqual(setup.file_pin(url), (sz, sha))
            self.assertAlmostEqual(fam["models"][m]["download_gb"], sum(sizes) / 1e9, places=1)

        # Unsloth Dynamic v3.5 (e1bd2361e1) updated 5 shard-1 files (3 size+SHA, 2 same-size SHA)
        self.assertEqual(
            fam["sha256"]["Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"],
            (12999819360, "b8c795d710b3c5c52a2546948237c2816d2b968ac1555ff6e357e85b265fbbad"),
        )
        self.assertEqual(
            fam["sha256"]["Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"],
            (16161538144, "ba1ed0ef5fb65487e798b3cda07960e525329a6de4f99370507962f0cf124e70"),
        )
        self.assertEqual(
            fam["sha256"]["Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"],
            (19360743520, "00a6fed8ad4548162940ba7e112ab9150f416fd452da5b78394bfc043aa9b5be"),
        )
        self.assertEqual(
            fam["sha256"]["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"],
            (25096552544, "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce"),
        )
        self.assertEqual(
            fam["sha256"]["Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"],
            (41651081312, "2a199b175fe27557ead317ce53982960ea8c9d507fa35cee965664155fe572de"),
        )

        # Shared 11.52 GB IQ4_NL PLE shard across UD-IQ2_XS..UD-Q4_K_XL
        iq4_ple = {fam["sha256"][fam["file"].format(q=m, i=2)]
                   for m in ("UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-Q4_K_XL")}
        self.assertEqual(len(iq4_ple), 1)
        # Shared 21.76 GB Q8_0 PLE shard across UD-Q6_K_XL & UD-Q8_K_XL
        q8_ple = {fam["sha256"][fam["file"].format(q=m, i=2)] for m in ("UD-Q6_K_XL", "UD-Q8_K_XL")}
        self.assertEqual(len(q8_ple), 1)
        self.assertNotEqual(iq4_ple, q8_ple)

        # Vision mmproj, optional standalone MTP, and DFlash2 drafter pins (verified LF bytes for config.json)
        self.assertEqual(setup.file_pin(fam["mmproj_hf"] + fam["mmproj"])[0], 902822144)
        self.assertEqual(setup.file_pin(fam["mtp_hf"] + fam["mtp_file"])[0], 2006805984)
        self.assertEqual(
            setup.file_pin(fam["dflash2_hf"] + "config.json"),
            (2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
        )
        self.assertEqual(
            setup.file_pin(fam["dflash2_hf"] + "model.safetensors"),
            (790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
        )

    def test_dblaze_ft_pins(self):
        repo = setup.QWEN4_DBLAZE_REPO
        self.assertEqual(setup.HF_REVISIONS[repo], "e51eddfdceab82247fa024e14487ce8f47d159cf")
        self.assertIs(setup.REPO_PINS[repo], setup.QWEN4_DBLAZE_FILES)
        base = setup.hf(repo)
        self.assertEqual(setup.file_pin(base + "model.safetensors"),
                         (790326352, "cc242be6e4a6933f2c87b6855414304241b413d746ca3d5de9bd111ae1429d2c"))
        self.assertEqual(setup.file_pin(base + "config.json"),
                         (2109, "1a901f78a885734542585aeef95c977b36ea49f3a839a050f7ca061fcd4c6cb5"))
        for name in ("LICENSE", "NOTICE"):          # Apache-2.0: its licence and notices stay with the copy
            sz, sha = setup.file_pin(base + name)
            self.assertGreater(sz, 1000)
            self.assertRegex(sha, HEX64)
        self.assertEqual(set(setup.QWEN4_DFLASH2_DRAFTERS), {"radixark", "dblaze-ft"})
        self.assertEqual(setup.QWEN4_DFLASH2_DRAFTERS["radixark"][0], setup.QWEN4_DFLASH2_REPO)

    def test_recommended_size_by_ram(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]
        self.assertEqual(setup.qwen4_recommended_size(fam, 16.0), "UD-IQ2_XS")
        self.assertEqual(setup.qwen4_recommended_size(fam, 20.0), "UD-Q2_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 24.0), "UD-Q3_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 32.0), "UD-Q4_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 64.0), "UD-Q4_K_XL")

    def test_hf_revisions_integrity_and_docs_sync(self):
        """Offline integrity guard for HF_REVISIONS (#471): valid repo/40-hex pins, no known-404 SHAs,
        and docs/models/qwen4.md stays in sync with setup.HF_REVISIONS[QWEN4_REPO]."""
        repo_re = re.compile(r"^[^/\s]+/[^/\s]+$")
        dead_revs = {
            "742bc191ff171a5678cc369d5d82436612426e23",  # unsloth/Qwen4-35B-A3B-GGUF (#471)
            "0912d33141f77e10705345a6732bfd83f0252fdc",  # LiquidAI/LFM2.5-24B-A2B-GGUF (#471)
        }
        self.assertGreaterEqual(len(setup.HF_REVISIONS), 30)
        for repo, rev in setup.HF_REVISIONS.items():
            with self.subTest(repo=repo):
                self.assertRegex(repo, repo_re)
                self.assertRegex(rev, HEX40)
                self.assertNotIn(rev, dead_revs)

        self.assertEqual(
            setup.HF_REVISIONS["unsloth/Qwen4-35B-A3B-GGUF"],
            "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
        )
        self.assertEqual(
            setup.HF_REVISIONS[setup.QWEN4_GSQ_REPO],
            "5ad37d0645bfce69cab202c1077fad1243e25bed",
        )
        self.assertEqual(
            setup.HF_REVISIONS["LiquidAI/LFM2.5-24B-A2B-GGUF"],
            "d790f111166905bfb36a81e12a403701ac23a1ca",
        )

        # Every hf() URL across setup catalogs must point to a pinned repo in HF_REVISIONS (or an explicit REV_PINS commit)
        url_re = re.compile(r"^https?://[^/]+/(?P<repo>[^/]+/[^/]+)/resolve/(?P<rev>[0-9a-f]{40})/")
        rev_pin_keys = set(setup.REV_PINS)
        for catalog in (setup.FAMILIES, setup.OWN_PATH_FAMILIES, setup.HY4_FAMILIES, setup.QWEN4_FAMILIES):
            for fam_name, fam in catalog.items():
                urls = [fam[k] for k in ("hf", "mmproj_hf", "draft_hf", "template_hf", "mtp_hf", "dflash2_hf")
                        if isinstance(fam.get(k), str)]
                for m_cfg in (fam.get("models") or {}).values():
                    if isinstance(m_cfg, dict):
                        for k in ("hf", "mmproj_hf", "draft_hf"):
                            if isinstance(m_cfg.get(k), str):
                                urls.append(m_cfg[k])
                for u in urls:
                    m = url_re.match(u)
                    self.assertIsNotNone(m, f"{fam_name}: unpinned URL {u}")
                    repo, rev = m.group("repo"), m.group("rev")
                    self.assertIn(repo, setup.HF_REVISIONS)
                    if (repo, rev) not in rev_pin_keys:
                        self.assertEqual(rev, setup.HF_REVISIONS[repo], f"{fam_name}: stale rev in {u}")

        qwen4_doc = (ROOT.parent / "docs" / "models" / "qwen4.md").read_text(encoding="utf-8")
        self.assertIn(setup.HF_REVISIONS[setup.QWEN4_REPO], qwen4_doc)
        self.assertIn(setup.HF_REVISIONS[setup.QWEN4_GSQ_REPO], qwen4_doc)
        self.assertNotIn("742bc191ff171a5678cc369d5d82436612426e23", qwen4_doc)
        self.assertNotIn("85a51187d937d87d799be9a10fa30732ee31432c", qwen4_doc)
        self.assertNotIn("3260a77d6f04ad2a5b227b1915b6a1d148140fad", qwen4_doc)
        self.assertNotIn("59927ab1c064e8e822557d052bc92023ec7e26c3", qwen4_doc)

    @unittest.skipUnless(
        os.environ.get("STRATA_LIVE_HF_CHECK") == "1",
        "offline by default; set STRATA_LIVE_HF_CHECK=1 to verify all HF_REVISIONS against Hugging Face",
    )
    def test_hf_revisions_live_api(self):
        for repo, rev in setup.HF_REVISIONS.items():
            url = f"https://huggingface.co/api/models/{repo}/revision/{rev}"
            req = urllib.request.Request(url, headers={"User-Agent": "polystrata-hf-pin-check"})
            with self.subTest(repo=repo, rev=rev):
                with urllib.request.urlopen(req, timeout=20) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(payload.get("sha"), rev)


class Qwen4InspectCustomGgufAndPreflight(unittest.TestCase):
    def test_inspect_and_plan_import_identify_qwen4_on_strata_poly(self):
        with tempfile.TemporaryDirectory() as tmp:
            q4 = Path(tmp) / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            fn = Path(tmp) / "Qwen3.8-Flash-Next-Q2_0-00001-of-00002.gguf"
            _write_synthetic_gguf(q4, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
            _write_synthetic_gguf(fn, embd=2560, blocks=48, nextn=0, experts=512, pre="qwen35")

            from quantscope import Source
            arch_q4, ts_q4 = SI.read_headers([Source(q4.name, q4.stat().st_size, path=str(q4))])
            fp_q4 = SI.fingerprint(arch_q4, ts_q4)
            self.assertEqual(fp_q4.get("shape"), "q4_lite")
            kind, sentence = SI.verdict(fp_q4, SI.load_fingerprints())
            self.assertEqual(kind, "family")
            self.assertIn("Qwen4-35B-A3B", sentence)
            self.assertIn("strata-poly", sentence)
            self.assertNotIn("strata-q4-lite", sentence)
            self.assertIn("--family qwen4", sentence)

            arch_fn, ts_fn = SI.read_headers([Source(fn.name, fn.stat().st_size, path=str(fn))])
            fp_fn = SI.fingerprint(arch_fn, ts_fn)
            self.assertNotIn("shape", fp_fn)

            # setup.resolve_custom_gguf resolves Qwen4-35B-A3B -> ("qwen4", "UD-Q4_K_XL", [q4])
            fam, model, shards = setup.resolve_custom_gguf(str(q4))
            self.assertEqual((fam, model, shards), ("qwen4", "UD-Q4_K_XL", [q4]))

            # gguf_preflight + models.plan_import recognize Qwen4 on strata-poly even with empty merges
            q4_no_merges = Path(tmp) / "Qwen4-35B-A3B-UD-IQ2_XS.gguf"
            _write_synthetic_gguf(q4_no_merges, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4", include_merges=False)
            self.assertEqual(gguf_preflight.qwen4_geometry(q4_no_merges), (2048, 41))
            plan = sc_models.plan_import(str(q4_no_merges))
            self.assertEqual(plan["issues"], [])
            self.assertEqual(plan["candidate_selection"]["family"], "qwen4")
            self.assertEqual(plan["candidate_selection"]["model"], "UD-IQ2_XS")
            self.assertEqual(plan["candidate_selection"]["engine"], "strata-poly")

    def test_qwen4_mtp_sidecar_scans_later_shards(self):
        """Multi-shard custom GGUF where blk.40.nextn.eh_proj.weight resides in a later shard (#481)."""
        with tempfile.TemporaryDirectory() as tmp:
            s1 = Path(tmp) / "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"
            s2 = Path(tmp) / "Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf"
            _write_synthetic_gguf(s1, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
            _write_synthetic_gguf(
                s2, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4",
                extra_tensors=("blk.40.nextn.eh_proj.weight",),
            )
            has_own, sidecar = setup.qwen4_mtp_sidecar([s1, s2])
            self.assertTrue(has_own)
            self.assertIsNone(sidecar)


class InstallQwen4OnStrataPoly(unittest.TestCase):
    def _base_args(self, t: Path, **overrides) -> argparse.Namespace:
        defaults = dict(
            family="qwen4", model="UD-Q4_K_XL", check=False, yes=True, vision="gpu",
            models_dir=str(t / "models"), gguf_dir=None, context=65536, rope_scaling=None,
            rope_scale=None, kv=None, resident_budget_gib=None, low_ram="auto",
            vram_reserve_mib=None, host=None, api_key=None, browser=None, no_start=True,
            data_dir=str(t / "data"), gpu=None, build=False, drafter=None, mtp=None,
            no_draft=False, max_compatibility=False, _custom_gguf_shards=None, warm_start=None,
            vision_tokens=None, parallel=None, layer_split=None, dflash2_drafter=None,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def _run_install(self, t: Path, a: argparse.Namespace | None, *, gpu=None, hip: bool = False, verify=None):
        gpu = gpu or GPU_NV
        stage_shipped_profile(t)
        eng = t / setup.ENGINE_POLY_DIR
        eng.mkdir(parents=True, exist_ok=True)
        (eng / setup.POLY_EXE).write_text("strata-poly", encoding="utf-8")
        (eng / setup.VEXE).write_text("strata-vision", encoding="utf-8")
        (eng / "BUILD.json").write_text(json.dumps({
            "source": "release", "backend": "hip" if hip else "cuda", "archs": [89], "version": "0.1.66",
        }), encoding="utf-8")

        ran_cmds: list[list[str]] = []
        downloaded: list[tuple[str, Path]] = []

        def fake_download(url, dst, what=None):
            downloaded.append((url, dst))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"stub")
            setup.mark(dst)

        def fake_run(cmd, **kw):
            ran_cmds.append([str(c) for c in cmd])
            if any("strata_tokenizer.py" in str(c) for c in cmd):
                out_dir = Path(cmd[cmd.index("--out") + 1])
                (out_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
                (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

        with mock.patch.object(setup, "ROOT", t), \
                mock.patch.object(setup, "home", lambda: t), \
                mock.patch.object(setup, "free_gb", lambda p: 500.0), \
                mock.patch.object(setup, "pip_install", lambda *a, **k: None), \
                mock.patch.object(setup, "get_llama_cpp", lambda: None), \
                mock.patch.object(setup, "get_poly_prebuilt", lambda g: True), \
                mock.patch.object(setup, "get_poly_prebuilt_hip", lambda g: True), \
                mock.patch.object(setup, "build_engine_poly", lambda *a, **k: eng), \
                mock.patch.object(setup, "build_engine_poly_hip", lambda *a, **k: eng), \
                mock.patch.object(setup, "engine_lib_dirs", lambda e: []), \
                mock.patch.object(setup, "download", fake_download), \
                mock.patch.object(setup, "check_shards", lambda shards: None), \
                mock.patch.object(setup, "verify_sha256", verify or (lambda *a, **k: None)), \
                mock.patch.object(setup, "run", fake_run), \
                mock.patch.object(setup, "write_run_script", lambda tag, cfg, port, *_: t / f"run-{tag}.bat"):
            if a is None:
                rc, out = quiet(setup.main)
            else:
                rc, out = quiet(setup.install_qwen4, a, a.family, gpu, hip, 13, [], 64.0, t / "data", [], 8080, None)
        return rc, out, eng, ran_cmds, downloaded

    def test_custom_gguf_finds_shared_projector(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            folder = t / "UD-IQ2_XS"
            folder.mkdir()
            model = folder / "Qwen4-35B-A3B-UD-IQ2_XS.gguf"
            _write_synthetic_gguf(model, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
            projector = t / "mmproj-BF16.gguf"
            projector.write_bytes(b"stub")
            fam = setup.QWEN4_FAMILIES["qwen4"]
            gpu = dict(GPU_NV, arch="89")
            argv = ["setup.py", "--custom-gguf", str(folder), "--vision", "gpu", "--mtp", "off", "--yes", "--no-start"]
            # Exercise CLI detection and dispatch with no explicit family, size or GGUF directory.
            with mock.patch.object(sys, "argv", argv), mock.patch.object(setup.sys, "platform", "linux"), \
                    mock.patch.dict(fam["sha256"], {projector.name: (4, "unused")}), \
                    mock.patch.multiple(setup, GPU_PICK=None, OLD_GPUS=False, move_over_old_layout=lambda: None,
                                        installed_configs=lambda: [], data_folder_for=lambda a: (t / "data", []),
                                        gpus=lambda: [gpu], amd_gpus=lambda: [], gpu_info=lambda i: gpu,
                                        cpu_info=lambda: ("Test CPU", True, False), ram_gb=lambda: 64.0,
                                        page_file_gb=lambda: None, pcie_link=lambda i: None):
                rc, out, _, _, downloads = self._run_install(t, None)
            self.assertEqual(rc, 0, out)
            cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["vision"]["model"], str(model))
            self.assertEqual(cfg["vision"]["mmproj"], str(projector))
            self.assertEqual(downloads, [])

    def test_gguf_dir_finds_vision_projector_in_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fam = setup.QWEN4_FAMILIES["qwen4"]
            folder = t / "UD-IQ2_XS"
            folder.mkdir()
            for i in range(1, fam["shards"] + 1):
                (folder / fam["file"].format(q=folder.name, i=i)).touch()
            projector = t / fam["mmproj"]
            projector.write_bytes(b"stub")
            a = self._base_args(t, model=folder.name, gguf_dir=str(folder), mtp="off")
            real_verify = setup.verify_sha256

            def verify(path, *args, **kwargs):
                if path == projector:
                    real_verify(path, *args, **kwargs)

            digest = hashlib.sha256(b"stub").hexdigest()
            with mock.patch.dict(fam["sha256"], {projector.name: (4, digest)}), mock.patch.object(setup, "ROOT", t):
                rc, _, _, _, downloads = self._run_install(t, a, verify=verify)
                self.assertFalse(projector.with_name(projector.name + ".done").exists())
                self.assertEqual(setup._kept_mark(projector).read_text(), "sha256 " + digest)
            self.assertEqual(rc, 0)
            cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["vision"]["mmproj"], str(projector))
            self.assertFalse(any(dst.name == projector.name for _, dst in downloads))

    def test_new_pack_gets_shipped_profile_and_rerun_keeps_learned_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self._base_args(root)
            self._run_install(root, args)
            config = json.loads((root / "strata-qwen4-ud-q4_k_xl.json").read_text())
            profile = Path(config["args"][config["args"].index("--expert-profile") + 1])
            shipped = ROOT / "data" / "expert-profile-qwen4.txt"
            self.assertEqual(profile.read_bytes(), shipped.read_bytes())
            profile.write_text("0 1 42\n")
            self._run_install(root, args)
            self.assertEqual(profile.read_text(), "0 1 42\n")

    def test_install_qwen4_uses_strata_poly_tokenizer_and_no_iq_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._base_args(t, drafter="dflash2", vision="gpu", kv="q8_0")
            rc, _out, eng, ran_cmds, _dl = self._run_install(t, a)
            self.assertEqual(rc, 0)

            # Uses strata_tokenizer.py directly, NEVER iq_pack.py
            self.assertTrue(any("strata_tokenizer.py" in " ".join(c) for c in ran_cmds))
            self.assertFalse(any("iq_pack.py" in " ".join(c) for c in ran_cmds))

            cfg_path = t / "strata-qwen4-ud-q4_k_xl.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["exe"], str(eng / setup.POLY_EXE))
            self.assertEqual(cfg["arch"], "qwen4exp")
            self.assertNotIn("shape", cfg)
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertEqual(cfg["drafting"], "dflash2")
            self.assertEqual(drafting.normalize(cfg["drafting"]), "dflash2")
            self.assertIn("--model", cfg["args"])
            self.assertTrue(cfg["args"][cfg["args"].index("--model") + 1].endswith("00001-of-00002.gguf"))
            self.assertNotIn("--pack", cfg["args"])
            self.assertNotIn("--ple-gguf", cfg["args"])
            self.assertNotIn("--vision", cfg["args"])   # strata-poly has no --vision CLI flag
            self.assertIn("--draft-model", cfg["args"])
            self.assertTrue(cfg["args"][cfg["args"].index("--draft-model") + 1].endswith("model.safetensors"))
            # server.engine_args() must preserve strata-poly's --draft-model when cfg["drafting"] == "dflash2"
            resolved_args = S.engine_args(cfg, announce=False)
            self.assertIn("--draft-model", resolved_args)
            self.assertEqual(resolved_args[resolved_args.index("--draft-model") + 1],
                             cfg["args"][cfg["args"].index("--draft-model") + 1])
            self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")
            self.assertEqual(cfg["vision"]["exe"], str(eng / setup.VEXE))
            self.assertTrue(cfg["vision"]["gpu"])

            # Roundtrip via choices_from_config
            ch = setup.choices_from_config(cfg_path)
            self.assertEqual((ch["family"], ch["model"], ch["context"], ch["kv"], ch["vision"]),
                             ("qwen4", "UD-Q4_K_XL", 65536, "q8_0", "gpu"))

    def test_dflash2_drafter_dblaze_ft_fetches_its_own_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._base_args(t, drafter="dflash2", dflash2_drafter="dblaze-ft", vision="no")
            rc, out, _eng, _cmds, downloads = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            self.assertIn("nxtlvltech/DBlaze-FT-Qwen4-35B-A3B", out)
            got = {dst.name: url for url, dst in downloads if dst.parent.name == "qwen4-dblaze-ft"}
            self.assertEqual(set(got), {"model.safetensors", "config.json", "LICENSE", "NOTICE"})
            for name, url in got.items():
                self.assertTrue(url.startswith(setup.hf(setup.QWEN4_DBLAZE_REPO)), url)
                self.assertEqual(setup.file_pin(url), setup.QWEN4_DBLAZE_FILES[name])
            self.assertFalse(any(dst.parent.name == "qwen4-dflash2" for _, dst in downloads))
            cfg = json.loads((t / "strata-qwen4-ud-q4_k_xl.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["drafting"], "dflash2")
            dm = cfg["args"][cfg["args"].index("--draft-model") + 1]
            self.assertTrue(dm.endswith("qwen4-dblaze-ft" + os.sep + "model.safetensors"), dm)
            self.assertEqual(S.engine_args(cfg, announce=False)[S.engine_args(cfg, announce=False).index("--draft-model") + 1], dm)

    def test_dflash2_drafter_default_and_without_dflash2(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # radixark spelled out: the same files and folder as no choice at all
            a = self._base_args(t, drafter="dflash2", dflash2_drafter="radixark", vision="no")
            rc, out, _eng, _cmds, downloads = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            self.assertIn("RadixArk/Qwen4-35B-A3B-Dflash2", out)
            self.assertEqual({dst.name for _, dst in downloads if dst.parent.name == "qwen4-dflash2"},
                             {"model.safetensors", "config.json"})
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # dblaze-ft without --drafter dflash2: a warning, no DFlash2 download, the MTP config as before
            a = self._base_args(t, dflash2_drafter="dblaze-ft", vision="no")
            rc, out, _eng, _cmds, downloads = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            self.assertIn("--dflash2-drafter dblaze-ft is used with --drafter dflash2 only", out)
            self.assertFalse(any(dst.parent.name.startswith("qwen4-d") for _, dst in downloads))
            cfg = json.loads((t / "strata-qwen4-ud-q4_k_xl.json").read_text(encoding="utf-8"))
            self.assertNotIn("drafting", cfg)

    def test_mtp_off_passes_no_draft_and_shard2_hardlink_reuses_ple_across_tiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Pre-seed UD-IQ2_XS shard 2 (same 11.52 GB IQ4_NL PLE hash as UD-Q4_K_XL)
            other_dir = t / "models" / "qwen4-UD-IQ2_XS"
            other_dir.mkdir(parents=True)
            other_ple = other_dir / "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"
            other_ple.write_bytes(b"ple-table-data")
            setup.mark(other_ple)

            a = self._base_args(t, mtp="off", vision="no")
            rc, _out, _eng, _cmds, dl = self._run_install(t, a)
            self.assertEqual(rc, 0)
            cfg = json.loads((t / "strata-qwen4-ud-q4_k_xl.json").read_text(encoding="utf-8"))
            self.assertIn("--no-draft", cfg["args"])
            self.assertFalse(cfg.get("mtp", True))
            self.assertNotIn("vision", cfg)
            # Only shard 1 was downloaded; shard 2 was hardlinked from UD-IQ2_XS
            dl_names = [p.name for _url, p in dl]
            self.assertEqual(dl_names, ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"])
            s2 = t / "models" / "qwen4-UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            self.assertIn(s2.parent.name, {p.name for p in (t / "models").iterdir()})
            self.assertEqual(s2.read_bytes(), b"ple-table-data")

    def _single_file_model(self, folder: Path, *sidecars: str, probe: bool = True) -> Path:
        """A single-file GGUF without the draft block (llama.cpp --no-mtp: 40 blocks, no nextn key) and MTP sidecars."""
        main = folder / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
        _write_synthetic_gguf(main, blocks=40, nextn=0)
        for name in sidecars:
            _write_synthetic_gguf(folder / name, blocks=41, nextn=1,
                                  extra_tensors=("blk.40.nextn.eh_proj.weight",) if probe else ())
        return main

    def test_mtp_sidecar_is_found_for_a_file_without_the_draft_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Unsloth's layout: the block is in the file (blk.40, nextn_predict_layers = 1): no sidecar is looked for
            own = t / "own" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            _write_synthetic_gguf(own, blocks=41, nextn=1, extra_tensors=("blk.40.nextn.eh_proj.weight",))
            _write_synthetic_gguf(own.with_name("mtp-Qwen4-35B-A3B-Q8_0.gguf"), blocks=41, nextn=1,
                                  extra_tensors=("blk.40.nextn.eh_proj.weight",))
            self.assertEqual(setup.qwen4_mtp_sidecar([own]), (True, None))

            # the model's own quantization before Q8_0, Q8_0 before any other
            both = self._single_file_model(t / "both", "mtp-Qwen4-35B-A3B-Uncensored-BF16.gguf",
                                           "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
                                           "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
            self.assertEqual(setup.qwen4_mtp_sidecar([both]),
                             (False, both.with_name("mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")))
            q8 = self._single_file_model(t / "q8", "mtp-Qwen4-35B-A3B-Uncensored-BF16.gguf",
                                         "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")
            self.assertEqual(setup.qwen4_mtp_sidecar([q8]),
                             (False, q8.with_name("mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")))

            # a sidecar named after this model before another model's, whatever its quantization; another model's
            # is taken when it is the only one
            mixed = self._single_file_model(t / "mixed", "mtp-Qwen4-35B-A3B-Q4_K_M.gguf",
                                            "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")
            self.assertEqual(setup.qwen4_mtp_sidecar([mixed]),
                             (False, mixed.with_name("mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")))
            other = self._single_file_model(t / "other", "mtp-Qwen4-35B-A3B-Q8_0.gguf")
            self.assertEqual(setup.qwen4_mtp_sidecar([other]),
                             (False, other.with_name("mtp-Qwen4-35B-A3B-Q8_0.gguf")))

            # no sidecar, or one without the block after the model's last: nothing to pass
            self.assertEqual(setup.qwen4_mtp_sidecar([self._single_file_model(t / "none")]), (False, None))
            bad = self._single_file_model(t / "bad", "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", probe=False)
            self.assertEqual(setup.qwen4_mtp_sidecar([bad]), (False, None))

    def test_custom_single_file_gguf_passes_its_mtp_sidecar_as_draft_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            main = self._single_file_model(t / "mine", "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
            sidecar = main.with_name("mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
            fam = setup.QWEN4_FAMILIES["qwen4"]
            size = dict(fam["models"]["UD-Q4_K_XL"], about="your own file")
            with mock.patch.dict(fam["models"], {"Q4_K_M": size}):
                a = self._base_args(t, model="Q4_K_M", vision="no", _custom_gguf_shards=[main])
                rc, out, _eng, _cmds, dl = self._run_install(t, a)
                self.assertEqual(rc, 0)
                self.assertEqual(dl, [])                   # one's own files: nothing is downloaded
                self.assertIn("MTP sidecar mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", out)
                cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-uncensored-q4_k_m.json").read_text(encoding="utf-8"))
                args = cfg["args"]
                self.assertEqual(args[args.index("--model") + 1], str(main))
                self.assertEqual(args[args.index("--draft-model") + 1], str(sidecar))
                self.assertNotIn("--no-draft", args)
                self.assertNotIn("drafting", cfg)          # the model's own MTP, not DFlash2
                # the server keeps a .gguf draft block for strata-poly, with drafting unset and with "mtp" asked by name
                for asked in (cfg, {**cfg, "drafting": "mtp"}):
                    resolved = S.engine_args(asked, announce=False)
                    self.assertEqual(resolved[resolved.index("--draft-model") + 1], str(sidecar))

                # --mtp off: no sidecar is passed
                a = self._base_args(t, model="Q4_K_M", vision="no", mtp="off", _custom_gguf_shards=[main])
                rc, _out, _eng, _cmds, _dl = self._run_install(t, a)
                self.assertEqual(rc, 0)
                cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-uncensored-q4_k_m.json").read_text(encoding="utf-8"))
                self.assertNotIn("--draft-model", cfg["args"])
                self.assertIn("--no-draft", cfg["args"])

        # without a sidecar the model is installed, with a warning, and runs without drafting (a folder of its own:
        # the config above keeps "mtp": false until --mtp on)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            alone = self._single_file_model(t / "alone")
            with mock.patch.dict(fam["models"], {"Q4_K_M": size}):
                a = self._base_args(t, model="Q4_K_M", vision="no", _custom_gguf_shards=[alone])
                rc, out, _eng, _cmds, _dl = self._run_install(t, a)
                self.assertEqual(rc, 0)
                self.assertIn("no draft block of its own", out)
                cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-uncensored-q4_k_m.json").read_text(encoding="utf-8"))
                self.assertNotIn("--draft-model", cfg["args"])

    def _gsq_install(self, t: Path, model: str = "IQ3_XXS", **overrides):
        """The install_qwen4 answers for the GSQ-RCO family (`_run_install` passes the family name itself)."""
        return self._base_args(t, family="qwen4-gsq", model=model, vision="no", **overrides)

    def test_qwen4_gsq_catalog_pins_and_recommendation(self):
        fam = setup.QWEN4_FAMILIES["qwen4-gsq"]
        self.assertEqual(fam["engine"], "poly")
        self.assertEqual(fam["arch"], "qwen4exp")
        self.assertEqual(fam["tag"], "qwen4-gsq-")
        self.assertNotEqual(fam["title"], setup.QWEN4_FAMILIES["qwen4"]["title"])
        self.assertEqual(list(fam["models"]), ["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"])
        self.assertRegex(setup.HF_REVISIONS[setup.QWEN4_GSQ_REPO], HEX40)
        self.assertIn(setup.QWEN4_GSQ_REPO, setup.REPO_PINS)
        self.assertIs(setup.REPO_PINS[setup.QWEN4_GSQ_REPO], setup.QWEN4_GSQ_FILES)
        for q in fam["models"]:
            name = fam["file"].format(q=q, i=1)
            self.assertIn(name, setup.QWEN4_GSQ_FILES)
            size, sha = setup.QWEN4_GSQ_FILES[name]
            self.assertRegex(sha, HEX64)
            self.assertGreater(size, 10_000_000_000)
            self.assertTrue(fam["hf"].format(q=q).endswith("/"))
            # the file's second shard is the n-gram table: the same bytes as Unsloth's UD-Q6_K_XL / UD-Q8_K_XL shard 2,
            # so the qwen4 path's cross-tier sharing finds it and every size's folder gets a link, not a download
            second = name.replace("-00001-", "-00002-")
            self.assertEqual(setup.model_file(fam, q, 2), second)
            self.assertNotIn(second, setup.QWEN4_GSQ_FILES)     # a name the Hub does not publish is not pinned
            self.assertEqual(setup.table_pin(fam, second),
                             setup.QWEN4_FILES["Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"])
            self.assertEqual(setup.shard_pin(fam, second), setup.table_pin(fam, second))
            d = fam["models"][q]
            self.assertAlmostEqual(d["download_gb"],
                                   setup.QWEN4_GSQ_FILES[name][0] / 1e9 + d["ple_gb"], places=1)
        self.assertEqual(setup.QWEN4_GSQ_FILES[fam["shard2_file"]][0], 21_760_487_616)
        self.assertIsNone(setup.table_pin(fam, fam["shard2_file"]))   # the table's own name is its plain pin
        self.assertIsNone(setup.shard_pin(fam, "something-else.gguf"))
        self.assertTrue(fam["shard2_hf"].endswith("/ngram/"))
        self.assertTrue(setup.file_pin(fam["shard2_hf"] + fam["shard2_file"]))
        # shard 2 is fetched from ngram/ under the table's own name, not from a -00002-of-00002.gguf the Hub lacks
        self.assertEqual(setup.shard_url(fam, "IQ3_XXS", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"),
                         fam["shard2_hf"] + fam["shard2_file"])
        self.assertTrue(setup.shard_url(fam, "IQ3_XXS", fam["file"].format(q="IQ3_XXS", i=1) + "").endswith(
            fam["file"].format(q="IQ3_XXS", i=1)))
        self.assertEqual(setup.file_pin(fam["hf"] + fam["file"].format(q="IQ2_S", i=1))[0], 13_386_391_840)
        self.assertEqual(setup.qwen4_recommended_size(fam, 16), "IQ2_S")
        self.assertEqual(setup.qwen4_recommended_size(fam, 20), "Q2_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 24), "IQ3_XXS")
        self.assertEqual(setup.qwen4_recommended_size(fam, 32), "IQ3_S")
        self.assertEqual(setup.qwen4_recommended_size(fam, 64), "IQ3_S")
        self.assertEqual(setup.qwen4_recommended_size(setup.QWEN4_FAMILIES["qwen4"], 32), "UD-Q4_K_XL")
        # the n-gram table is not counted as model files by the fit label
        from strata_control import fit_label
        self.assertEqual(fit_label.files_gb("qwen4-gsq", "IQ2_S", fam["models"]["IQ2_S"]), 13.3)

    def test_qwen4_gsq_installs_one_file_plus_the_shared_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._gsq_install(t)
            rc, out, _eng, cmds, dl = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            urls = [u for u, _ in dl]
            self.assertEqual(len(urls), 2, urls)       # shard 1 and the n-gram table; never the 40.96 GB BF16 one
            self.assertTrue(any(u.endswith("/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf") for u in urls), urls)
            self.assertTrue(any(u.endswith("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf") for u in urls), urls)
            models_dir = t / "models"
            folder = models_dir / "qwen4-gsq-IQ3_XXS"
            shard2 = folder / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            self.assertTrue(shard2.is_file(), shard2)
            self.assertTrue(setup.done(shard2))
            # the engine opens the second file as -00002-of-00002.gguf beside shard 1
            self.assertIn(str(folder / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"), cmds[-1])
            cfg = json.loads((t / "strata-qwen4-gsq-iq3_xxs.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["arch"], "qwen4exp")
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-gsq-rco-iq3_xxs")
            self.assertEqual(cfg["display_name"], "Qwen4-35B-A3B GSQ-RCO IQ3_XXS")
            args = cfg["args"]
            self.assertTrue(args[args.index("--model") + 1].endswith("-IQ3_XXS-00001-of-00002.gguf"))
            self.assertNotIn("--draft-model", args)    # the MTP block is inside shard 1
            self.assertEqual(setup.choices_from_config(t / "strata-qwen4-gsq-iq3_xxs.json")["family"], "qwen4-gsq")

    def test_qwen4_gsq_reuses_a_table_another_qwen4_size_already_has(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            models_dir = t / "models"
            other = models_dir / "qwen4-qwen4-35b-a3b-ud-q6_k_xl"
            other.mkdir(parents=True)
            sibling = other / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
            sibling.write_bytes(b"stub")
            setup.mark(sibling, f"sha256 {setup.QWEN4_GSQ_FILES[setup.QWEN4_FAMILIES['qwen4-gsq']['shard2_file']][1]}")
            a = self._gsq_install(t)
            rc, out, _eng, _cmds, dl = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            self.assertFalse(any("/ngram/" in u for u, _ in dl), dl)   # the identical table is already on the disk
            linked = models_dir / "qwen4-gsq-IQ3_XXS" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            self.assertTrue(linked.is_file(), linked)
            if hasattr(os, "link"):                                   # the same bytes, not 21.8 GB copied
                self.assertEqual(linked.stat().st_ino, sibling.stat().st_ino)

    def test_qwen4_gsq_verifies_a_linked_table_against_the_pin_of_its_own_name(self):
        """The name in each size's folder is not on the Hub: the SHA-256 check must ask the family's shard 2, not the
        file name, or a link (and a finished download) would be refused with a KeyError."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            models_dir = t / "models"
            folder = models_dir / "qwen4-gsq-IQ3_XXS"
            folder.mkdir(parents=True)
            first = folder / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            first.write_bytes(b"stub")
            setup.mark(first)
            # a shard 2 of the pinned size, marked as verified: the mark is what verify_sha256 trusts
            second = folder / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            second.write_bytes(b"x" * 16)
            os.truncate(second, setup.shard_pin(setup.QWEN4_FAMILIES["qwen4-gsq"], second.name)[0])
            pin = setup.shard_pin(setup.QWEN4_FAMILIES["qwen4-gsq"], second.name)
            setup.mark(second, f"sha256 {pin[1]}")
            a = self._gsq_install(t, gguf_dir=str(folder))
            seen = []
            rc, out, _eng, _cmds, dl = self._run_install(t, a, verify=lambda p, size, sha, **kw: seen.append((p.name, sha)))
            self.assertEqual(rc, 0, out)
            self.assertEqual(dl, [])                                 # both files are there
            self.assertIn((second.name, pin[1]), seen)

    def test_qwen4_does_not_link_incomplete_sibling_shard2(self):
        """A partial/unmarked sibling shard 2 (interrupted download without .done) must never be hardlinked."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            models_dir = t / "models"
            other = models_dir / "qwen4-UD-Q2_K_XL"
            other.mkdir(parents=True)
            partial = other / "Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf"
            partial.write_bytes(b"partial-unmarked")
            a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no")
            rc, out, _eng, _cmds, dl = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            urls = [u for u, _ in dl]
            self.assertTrue(any(u.endswith("Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf") for u in urls), urls)

    def test_install_qwen4_leaves_unmarked_pinned_shards_for_download_verification(self):
        """#4088 parity: install_qwen4 uses mark_whole_unless_pinned so pre-existing unmarked pinned shards
        (both qwen4 and qwen4-gsq, including the shared ngram/ shard 2) go through download()'s SHA-256 check."""
        for family, model in (("qwen4", "UD-Q4_K_XL"), ("qwen4-gsq", "IQ3_XXS")):
            with self.subTest(family=family, model=model), tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                fam = setup.QWEN4_FAMILIES[family]
                folder = t / "models" / (fam["tag"] + model)
                folder.mkdir(parents=True)
                shards = [folder / fam["file"].format(q=model, i=i) for i in (1, 2)]
                for s in shards:
                    s.write_bytes(b"existing-unmarked-shard")
                a = self._base_args(t, family=family, model=model, vision="no")
                with mock.patch.object(setup, "whole_shard", return_value=True):
                    rc, out, _eng, _cmds, dl = self._run_install(t, a)
                self.assertEqual(rc, 0, out)
                downloaded_paths = [dst for _, dst in dl]
                self.assertEqual(downloaded_paths, shards, "unmarked pinned shards must not be skipped via whole mark")

    def test_install_qwen4_marks_whole_for_gguf_dir_own_files(self):
        """User-supplied --gguf-dir files keep their whole mark and are not downloaded."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fam = setup.QWEN4_FAMILIES["qwen4"]
            folder = t / "own-qwen4"
            folder.mkdir()
            shards = [folder / fam["file"].format(q="UD-Q4_K_XL", i=i) for i in (1, 2)]
            for s in shards:
                s.write_bytes(b"own-gguf")
            a = self._base_args(t, family="qwen4", model="UD-Q4_K_XL", gguf_dir=str(folder), vision="no")
            with mock.patch.object(setup, "whole_shard", return_value=True):
                rc, out, _eng, _cmds, dl = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            self.assertEqual(dl, [])
            for s in shards:
                self.assertTrue(setup.done(s))
                self.assertIn("whole", s.with_name(s.name + ".done").read_text(encoding="utf-8"))

    def test_existing_3260a77d6f_shard1_on_disk_upgrade_behavior(self):
        """Existing-user compatibility when older 3260a77d6f (2026-12-09) Shard 1 files remain on disk
        after upgrading pins to Unsloth Dynamic v3.5 (e1bd2361e1)."""
        fam = setup.QWEN4_FAMILIES["qwen4"]
        iq4_ple_sha = setup.QWEN4_FILES["Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"][1]

        # 1) Managed models/ dir, size-changed quant (UD-Q4_K_XL: 24,719,106,144 -> 25,096,552,544):
        #    verify_sha256 fails cleanly without deleting the existing shard, telling the user to delete & rerun.
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            folder = t / "models" / "qwen4-UD-Q4_K_XL"
            folder.mkdir(parents=True)
            s1 = folder / fam["file"].format(q="UD-Q4_K_XL", i=1)
            s2 = folder / fam["file"].format(q="UD-Q4_K_XL", i=2)
            s1.write_bytes(b"old-3260a77d6f-ud-q4-k-xl-shard1")
            s2.write_bytes(b"unchanged-ple-shard2")
            setup.mark(s1, "sha256 df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6")
            setup.mark(s2, f"sha256 {iq4_ple_sha}")
            a = self._base_args(t, family="qwen4", model="UD-Q4_K_XL", vision="no")
            lines: list[str] = []
            with mock.patch.object(setup, "say", lambda msg="": lines.append(str(msg))), \
                    self.assertRaises(SystemExit) as cm:
                self._run_install(t, a, verify=setup.verify_sha256)
            self.assertEqual(cm.exception.code, 1)
            out = "\n".join(lines)
            self.assertIn("not 25,096,552,544", out)
            self.assertIn("delete it and run setup again", out)
            self.assertTrue(s1.is_file(), "managed size-mismatch shard must not be deleted automatically")
            self.assertTrue(s2.is_file())

        # 2) Managed models/ dir, same-size / SHA-changed quant (UD-Q2_K_XL: 16,161,538,144 unchanged, SHA updated):
        #    verify_sha256 hashes the file, preserves it non-destructively via keep_bad (.bad), clears .done, and fails;
        #    a subsequent setup run downloads only shard 1 while reusing the unchanged shard 2.
        q2_s1_name = fam["file"].format(q="UD-Q2_K_XL", i=1)
        q2_new_size, q2_new_sha = setup.QWEN4_FILES[q2_s1_name]
        self.assertEqual(q2_new_size, 16161538144)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            folder = t / "models" / "qwen4-UD-Q2_K_XL"
            folder.mkdir(parents=True)
            s1 = folder / q2_s1_name
            s2 = folder / fam["file"].format(q="UD-Q2_K_XL", i=2)
            old_bytes = b"old-3260a77d6f-ud-q2-k-xl-shard1"
            old_sha = hashlib.sha256(old_bytes).hexdigest()
            s1.write_bytes(old_bytes)
            s2.write_bytes(b"unchanged-ple-shard2")
            setup.mark(s1, f"sha256 {old_sha}")
            setup.mark(s2, f"sha256 {iq4_ple_sha}")
            a = self._base_args(t, family="qwen4", model="UD-Q2_K_XL", vision="no")
            lines = []
            with mock.patch.dict(setup.QWEN4_FILES, {q2_s1_name: (len(old_bytes), q2_new_sha)}), \
                    mock.patch.object(setup, "say", lambda msg="": lines.append(str(msg))), \
                    self.assertRaises(SystemExit) as cm:
                self._run_install(t, a, verify=setup.verify_sha256)
            self.assertEqual(cm.exception.code, 1)
            out = "\n".join(lines)
            self.assertIn("does not match the pinned SHA-256", out)
            self.assertIn(q2_new_sha, out)
            self.assertFalse(s1.exists())
            self.assertFalse(setup.done(s1))
            bad = s1.with_name(s1.name + ".bad")
            self.assertTrue(bad.is_file(), "old same-size shard must be preserved as .bad")
            self.assertEqual(bad.read_bytes(), old_bytes)
            # Re-running setup fetches only shard 1; unchanged shard 2 is kept without re-download
            rc2, out2, _, _, dl2 = self._run_install(t, a)
            self.assertEqual(rc2, 0, out2)
            self.assertEqual([dst.name for _, dst in dl2], [q2_s1_name])

        # 3) --gguf-dir (own=True) with complete older 3260a77d6f GGUFs (both size-changed and same-size):
        #    verify_sha256 warns and keeps using the user's complete files as-is with zero downloads.
        for model, match_size in (("UD-Q4_K_XL", False), ("UD-Q2_K_XL", True)):
            with self.subTest(gguf_dir_model=model), tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                folder = t / f"own-{model}"
                folder.mkdir()
                s1 = folder / fam["file"].format(q=model, i=1)
                s2 = folder / fam["file"].format(q=model, i=2)
                _write_synthetic_gguf(s1, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
                _write_synthetic_gguf(s2, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
                setup.mark(s2, f"sha256 {iq4_ple_sha}")
                a = self._base_args(t, family="qwen4", model=model, gguf_dir=str(folder), vision="no")
                patch_ctx = (
                    mock.patch.dict(setup.QWEN4_FILES, {s1.name: (s1.stat().st_size, setup.QWEN4_FILES[s1.name][1])})
                    if match_size else contextlib.nullcontext()
                )
                with patch_ctx:
                    rc, out, _, _, dl = self._run_install(t, a, verify=setup.verify_sha256)
                self.assertEqual(rc, 0, out)
                self.assertEqual(dl, [])
                self.assertIn("complete GGUF file, so PolyStrata uses it as it is", out)
                self.assertTrue(s1.is_file())
                self.assertFalse(s1.with_name(s1.name + ".bad").exists())

        # 4) Managed models/ dir, unchanged quants (UD-IQ4_XS, UD-Q6_K_XL):
        #    existing 3260a77d6f .done marks match v3.5 pins immediately with zero re-hashing or re-download.
        for model in ("UD-IQ4_XS", "UD-Q6_K_XL"):
            with self.subTest(unchanged_model=model), tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                folder = t / "models" / f"qwen4-{model}"
                folder.mkdir(parents=True)
                for i in (1, 2):
                    s = folder / fam["file"].format(q=model, i=i)
                    s.write_bytes(b"unchanged-shard")
                    setup.mark(s, f"sha256 {setup.QWEN4_FILES[s.name][1]}")
                a = self._base_args(t, family="qwen4", model=model, vision="no")
                with mock.patch.object(setup, "_hash_file", side_effect=AssertionError("must not re-hash")):
                    rc, out, _, _, dl = self._run_install(t, a, verify=setup.verify_sha256)
                self.assertEqual(rc, 0, out)
                self.assertEqual(dl, [])

    def _swift_install(self, t: Path, model: str = "IQ3_XXS", **overrides):
        """The install_qwen4 answers for UkisAI's Swift GSQ-RCO family (`_run_install` passes the family name itself)."""
        return self._base_args(t, family="qwen4-gsq-swift", model=model, vision="no", **overrides)

    def test_qwen4_gsq_swift_catalog_pins_and_recommendation(self):
        fam = setup.QWEN4_FAMILIES["qwen4-gsq-swift"]
        self.assertEqual(fam["engine"], "poly")
        self.assertEqual(fam["arch"], "qwen4exp")
        self.assertEqual(fam["tag"], "qwen4-gsq-swift-")
        self.assertNotEqual(fam["title"], setup.QWEN4_FAMILIES["qwen4-gsq"]["title"])
        self.assertEqual(list(fam["models"]), ["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"])
        self.assertRegex(setup.HF_REVISIONS[setup.QWEN4_SWIFT_REPO], HEX40)
        self.assertIn(setup.QWEN4_SWIFT_REPO, setup.REPO_PINS)
        self.assertIs(setup.REPO_PINS[setup.QWEN4_SWIFT_REPO], setup.QWEN4_SWIFT_GSQ_FILES)
        for q in fam["models"]:
            name = fam["file"].format(q=q, i=1)
            self.assertIn(name, setup.QWEN4_SWIFT_GSQ_FILES)
            size, sha = setup.QWEN4_SWIFT_GSQ_FILES[name]
            self.assertRegex(sha, HEX64)
            self.assertGreater(size, 10_000_000_000)
            self.assertTrue(fam["hf"].format(q=q).endswith("/"))
            # the file's second shard is the n-gram table: the same bytes ISTA-DASLab's builds and Unsloth's Q6_K_XL
            # shard 2 use, so the cross-tier sharing finds it and every size's folder gets a link, not a download
            second = name.replace("-00001-", "-00002-")
            self.assertEqual(setup.model_file(fam, q, 2), second)
            self.assertNotIn(second, setup.QWEN4_SWIFT_GSQ_FILES)   # a name the Hub does not publish is not pinned
            self.assertEqual(setup.table_pin(fam, second),
                             setup.QWEN4_FILES["Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"])
            self.assertEqual(setup.shard_pin(fam, second), setup.table_pin(fam, second))
            d = fam["models"][q]
            self.assertAlmostEqual(d["download_gb"],
                                   setup.QWEN4_SWIFT_GSQ_FILES[name][0] / 1e9 + d["ple_gb"], places=1)
        self.assertEqual(setup.QWEN4_SWIFT_GSQ_FILES[fam["shard2_file"]][0], 21_760_487_616)
        self.assertIsNone(setup.table_pin(fam, fam["shard2_file"]))  # the table's own name is its plain pin
        self.assertIsNone(setup.shard_pin(fam, "something-else.gguf"))
        self.assertTrue(fam["shard2_hf"].endswith("/ngram/"))
        self.assertTrue(setup.file_pin(fam["shard2_hf"] + fam["shard2_file"]))
        # shard 2 is fetched from ngram/ under the table's own name, not from a -00002-of-00002.gguf the Hub lacks
        self.assertEqual(setup.shard_url(fam, "IQ3_XXS", "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"),
                         fam["shard2_hf"] + fam["shard2_file"])
        self.assertEqual(setup.file_pin(fam["hf"] + fam["file"].format(q="IQ2_S", i=1))[0], 13_386_391_776)
        self.assertEqual(setup.qwen4_recommended_size(fam, 16), "IQ2_S")
        self.assertEqual(setup.qwen4_recommended_size(fam, 20), "Q2_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 24), "IQ3_XXS")
        self.assertEqual(setup.qwen4_recommended_size(fam, 32), "IQ3_S")
        self.assertEqual(setup.qwen4_recommended_size(fam, 64), "IQ3_S")
        # the n-gram table is not counted as model files by the fit label
        from strata_control import fit_label
        self.assertEqual(fit_label.files_gb("qwen4-gsq-swift", "IQ2_S", fam["models"]["IQ2_S"]), 13.3)

    def test_qwen4_gsq_swift_installs_one_file_plus_the_shared_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._swift_install(t)
            rc, out, _eng, cmds, dl = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            urls = [u for u, _ in dl]
            self.assertEqual(len(urls), 2, urls)      # shard 1 and the n-gram table; never the 40.96 GB BF16 one
            self.assertTrue(any(u.endswith("/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file") for u in urls), urls)
            self.assertTrue(any(u.endswith("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf") for u in urls), urls)
            models_dir = t / "models"
            folder = models_dir / "qwen4-gsq-swift-IQ3_XXS"
            shard2 = folder / "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            self.assertTrue(shard2.is_file(), shard2)
            self.assertTrue(setup.done(shard2))
            # the engine opens the second file as -00002-of-00002.gguf beside shard 1
            self.assertIn(str(folder / "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"), cmds[-1])
            cfg = json.loads((t / "strata-qwen4-gsq-swift-iq3_xxs.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["arch"], "qwen4exp")
            self.assertEqual(cfg["model_name"], "swift-qwen4-35b-a3b-gsq-rco-iq3_xxs")
            self.assertEqual(cfg["display_name"], "Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS")
            args = cfg["args"]
            self.assertTrue(args[args.index("--model") + 1].endswith("-IQ3_XXS-00001-of-00002.gguf"))
            self.assertNotIn("--draft-model", args)   # the MTP block is inside shard 1
            self.assertEqual(setup.choices_from_config(t / "strata-qwen4-gsq-swift-iq3_xxs.json")["family"],
                             "qwen4-gsq-swift")

    def test_qwen4_gsq_swift_reuses_a_table_another_qwen4_size_already_has(self):
        """The Swift table is the same bytes the ISTA-DASLab GSQ-RCO builds link: a finished copy anywhere in the
        qwen4 model folders is hardlinked into the Swift folder, not downloaded again."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            models_dir = t / "models"
            other = models_dir / "qwen4-gsq-IQ3_XXS"
            other.mkdir(parents=True)
            sibling = other / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            sibling.write_bytes(b"stub")
            setup.mark(sibling, f"sha256 {setup.QWEN4_SWIFT_GSQ_FILES[setup.QWEN4_FAMILIES['qwen4-gsq-swift']['shard2_file']][1]}")
            a = self._swift_install(t)
            rc, out, _eng, _cmds, dl = self._run_install(t, a)
            self.assertEqual(rc, 0, out)
            self.assertFalse(any("/ngram/" in u for u, _ in dl), dl)  # the identical table is already on the disk
            linked = models_dir / "qwen4-gsq-swift-IQ3_XXS" / "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            self.assertTrue(linked.is_file(), linked)
            if hasattr(os, "link"):                                   # the same bytes, not 21.8 GB copied
                self.assertEqual(linked.stat().st_ino, sibling.stat().st_ino)

    def test_qwen4_gsq_swift_verifies_a_linked_table_against_the_pin_of_its_own_name(self):
        """The name in each size's folder is not on the Hub: the SHA-256 check must ask the family's shard 2, not the
        file name, or a link (and a finished download) would be refused with a KeyError."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            models_dir = t / "models"
            folder = models_dir / "qwen4-gsq-swift-IQ3_XXS"
            folder.mkdir(parents=True)
            first = folder / "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            first.write_bytes(b"stub")
            setup.mark(first)
            # a shard 2 of the pinned size, marked as verified: the mark is what verify_sha256 trusts
            second = folder / "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
            second.write_bytes(b"x" * 16)
            os.truncate(second, setup.shard_pin(setup.QWEN4_FAMILIES["qwen4-gsq-swift"], second.name)[0])
            pin = setup.shard_pin(setup.QWEN4_FAMILIES["qwen4-gsq-swift"], second.name)
            setup.mark(second, f"sha256 {pin[1]}")
            a = self._swift_install(t, gguf_dir=str(folder))
            seen = []
            rc, out, _eng, _cmds, dl = self._run_install(t, a, verify=lambda p, size, sha, **kw: seen.append((p.name, sha)))
            self.assertEqual(rc, 0, out)
            self.assertEqual(dl, [])                                 # both files are there
            self.assertIn((second.name, pin[1]), seen)

    def test_choices_from_config_prefers_longest_tag_without_shadowing_feed_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            feed_cfg = t / "strata-qwen4-test-iq3_s.json"
            feed_cfg.write_text(json.dumps({"args": ["--max-context", "32768"], "port": 8080}), encoding="utf-8")
            fake_fam = {
                "title": "Feed Test", "tag": "qwen4-test-", "models": {"IQ3_S": {}},
            }
            with mock.patch.dict(setup.FAMILIES, {"qwen4-test": fake_fam}):
                ch = setup.choices_from_config(feed_cfg)
            self.assertEqual((ch["family"], ch["model"]), ("qwen4-test", "IQ3_S"))

    def test_macos_setup_mac_supports_qwen4_on_strata_poly(self):
        metal_dir = str(ROOT.parent / "engine" / "metal")
        if metal_dir not in sys.path:
            sys.path.insert(0, metal_dir)
        import setup_mac as M  # noqa: E402

        # qwen4 is formally exposed as a Metal strata-poly family in --list-models
        self.assertIn("qwen4", M.MAC_POLY_FAMILIES)
        self.assertEqual(M.model_catalog()["qwen4"]["metal_engine"], "strata-poly")
        with mock.patch.dict(os.environ, {"STRATA_FEED_MODELS": "0"}):
            rc_list, out_list = quiet(M.main, ["--list-models"])
        self.assertEqual(rc_list, 0)
        self.assertIn("qwen4: Qwen4-35B-A3B", out_list)
        self.assertIn("UD-IQ2_XS", out_list)
        self.assertIn("UD-Q4_K_XL", out_list)

        # Install on Metal with embedded MTP on by default, --mtp off -> --no-draft, and shard-2 PLE hardlink reuse
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "engine"
            root.mkdir()
            stage_shipped_profile(root.parent / "terminal")
            models_dir = root / "models"
            other_dir = models_dir / "qwen4-UD-IQ2_XS"
            other_dir.mkdir(parents=True)
            other_ple = other_dir / "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"
            other_ple.write_bytes(b"ple-table-data")
            setup.mark(other_ple)

            downloaded: list[Path] = []

            def fake_download(url, dst, what=None):
                downloaded.append(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"shard1-stub")
                setup.mark(dst)

            def fake_run(cmd, **kw):
                if any("strata_tokenizer.py" in str(c) for c in cmd):
                    out_dir = Path(cmd[cmd.index("--out") + 1])
                    (out_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

            with mock.patch.dict(os.environ, {"STRATA_FEED_MODELS": "0"}), \
                    mock.patch.object(M, "ROOT", root), \
                    mock.patch.object(setup, "_CONTROL_HOME", root), \
                    mock.patch.object(setup, "feed_models_setup"), \
                    mock.patch.object(M, "mac_configs", return_value=[]), \
                    mock.patch.object(M, "mac_info", return_value={
                        "chip": "Apple M5 Ultra", "ram_gb": 256, "macos": "27.2.1",
                        "arm64": True, "clt": "/tools", "perf_cores": 24,
                    }), \
                    mock.patch.object(setup, "data_folder", return_value=(root, [])), \
                    mock.patch.object(setup, "free_gb", return_value=500.0), \
                    mock.patch.object(setup, "pip_install"), \
                    mock.patch.object(setup, "llama_override", return_value=root / "llama"), \
                    mock.patch.object(M, "build_engine", return_value=root / "strata-poly"), \
                    mock.patch.object(setup, "download", side_effect=fake_download), \
                    mock.patch.object(setup, "verify_sha256"), \
                    mock.patch.object(setup, "check_shards"), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "find_in", return_value=None), \
                    mock.patch.object(setup, "write_run_script", return_value=root / "run.sh"), \
                    mock.patch.object(M, "start", side_effect=AssertionError("should not start")):
                rc, _ = quiet(M.main, [
                    "--family", "qwen4", "--model", "UD-Q4_K_XL", "--models-dir", str(models_dir),
                    "--yes", "--no-start", "--vision", "no",
                ])
                self.assertEqual(rc, 0)
                cfg_path = root / "strata-qwen4-ud-q4_k_xl.json"
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(cfg["backend"], "metal")
                self.assertEqual(cfg["arch"], "qwen4exp")
                self.assertEqual(Path(cfg["exe"]).name, "strata-poly")
                self.assertNotIn("--pack", cfg["args"])
                self.assertNotIn("--no-draft", cfg["args"])
                self.assertEqual([p.name for p in downloaded], ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"])
                s2 = models_dir / "qwen4-UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
                self.assertEqual(s2.read_bytes(), b"ple-table-data")

                # Re-running with --mtp off appends --no-draft and persists mtp=False
                rc2, _ = quiet(M.main, [
                    "--family", "qwen4", "--model", "UD-Q4_K_XL", "--models-dir", str(models_dir),
                    "--yes", "--no-start", "--vision", "no", "--mtp", "off",
                ])
                self.assertEqual(rc2, 0)
                cfg2 = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertIn("--no-draft", cfg2["args"])
                self.assertFalse(cfg2.get("mtp", True))

                # Re-running with --mtp on --drafter dflash2 fetches DFlash2 and writes --draft-model + drafting="dflash2"
                rc3, _ = quiet(M.main, [
                    "--family", "qwen4", "--model", "UD-Q4_K_XL", "--models-dir", str(models_dir),
                    "--yes", "--no-start", "--vision", "no", "--mtp", "on", "--drafter", "dflash2",
                ])
                self.assertEqual(rc3, 0)
                cfg3 = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(cfg3.get("drafting"), "dflash2")
                self.assertNotIn("--no-draft", cfg3["args"])
                self.assertIn("--draft-model", cfg3["args"])
                dm_val = cfg3["args"][cfg3["args"].index("--draft-model") + 1]
                self.assertTrue(dm_val.endswith("qwen4-dflash2" + os.sep + "model.safetensors"))
                self.assertTrue((root / "drafters" / "qwen4-dflash2" / "config.json").is_file())
                self.assertTrue((root / "drafters" / "qwen4-dflash2" / "model.safetensors").is_file())


class Qwen4Nvfp4KvTests(unittest.TestCase):
    """Issue #577: --kv nvfp4 (and CLI alias fp4) for Qwen4 on NVIDIA CUDA SM80+ and Apple Silicon Metal."""

    GPU_SM86 = {"index": 0, "name": "RTX 3060 Laptop", "vram_gb": 6.0, "arch": "86", "driver": "580.0", "count": 1}
    GPU_SM75 = {"index": 0, "name": "RTX 2060 Super", "vram_gb": 8.0, "arch": "75", "driver": "580.0", "count": 1}
    GPU_APPLE = {"index": 0, "name": "Apple Silicon", "vram_gb": 16.0, "arch": None, "driver": "Metal", "count": 1}

    def _base_args(self, t: Path, **overrides) -> argparse.Namespace:
        return InstallQwen4OnStrataPoly._base_args(self, t, **overrides)

    def _run_install(self, t: Path, a: argparse.Namespace | None, *, gpu=None, hip: bool = False, verify=None):
        return InstallQwen4OnStrataPoly._run_install(self, t, a, gpu=gpu, hip=hip, verify=verify)

    def test_poly_kv_card_gates_nvfp4_and_fp4(self):
        with mock.patch.object(setup.sys, "platform", "linux"):
            for kv in ("nvfp4", "fp4"):
                self.assertTrue(setup.poly_kv_card(kv, {"arch": 80}, hip=False))
                self.assertTrue(setup.poly_kv_card(kv, self.GPU_SM86, hip=False))
                self.assertTrue(setup.poly_kv_card(kv, {"arch": "120"}, hip=False))
                self.assertFalse(setup.poly_kv_card(kv, self.GPU_SM75, hip=False))
                self.assertFalse(setup.poly_kv_card(kv, {"arch": None}, hip=False))
                self.assertFalse(setup.poly_kv_card(kv, {}, hip=False))
                self.assertFalse(setup.poly_kv_card(kv, GPU_AMD, hip=True))
                self.assertFalse(setup.poly_kv_card(kv, self.GPU_SM86, hip=True))
        with mock.patch.object(setup.sys, "platform", "darwin"):
            for kv in ("nvfp4", "fp4"):
                self.assertTrue(setup.poly_kv_card(kv, self.GPU_APPLE, hip=False))
                self.assertTrue(setup.poly_kv_card(kv, {}, hip=False))
                self.assertFalse(setup.poly_kv_card(kv, self.GPU_APPLE, hip=True))
                self.assertFalse(setup.poly_kv_card(kv, self.GPU_SM86, hip=True))
            self.assertFalse(setup.poly_kv_card("fp8", self.GPU_SM86, hip=False))

    def test_qwen4_accepts_nvfp4_and_fp4_on_sm86_and_roundtrips(self):
        with mock.patch.object(setup.sys, "platform", "linux"):
            for fam_name, model, cfg_name in (
                ("qwen4", "UD-IQ2_XS", "strata-qwen4-ud-iq2_xs.json"),
                ("qwen4-gsq", "IQ2_S", "strata-qwen4-gsq-iq2_s.json"),
                ("qwen4-gsq-swift", "IQ2_S", "strata-qwen4-gsq-swift-iq2_s.json"),
            ):
                for cli_kv in ("nvfp4", "fp4"):
                    with self.subTest(family=fam_name, kv=cli_kv), tempfile.TemporaryDirectory() as tmp:
                        t = Path(tmp)
                        a = self._base_args(t, family=fam_name, model=model, vision="no", kv=cli_kv)
                        rc, out, _eng, _cmds, _dl = self._run_install(t, a, gpu=self.GPU_SM86, hip=False)
                        self.assertEqual(rc, 0, out)
                        self.assertNotIn("keeping fp16", out)
                        cfg_path = t / cfg_name
                        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                        self.assertIn("--kv", cfg["args"])
                        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "nvfp4")

                        # Roundtrip through choices_from_config and rerun preservation via poly_saved_kv
                        ch = setup.choices_from_config(cfg_path)
                        self.assertEqual(ch["kv"], "nvfp4")
                        a_rerun = self._base_args(t, family=fam_name, model=model, vision="no", kv=None)
                        rc2, out2, _, _, _ = self._run_install(t, a_rerun, gpu=self.GPU_SM86, hip=False)
                        self.assertEqual(rc2, 0, out2)
                        cfg2 = json.loads(cfg_path.read_text(encoding="utf-8"))
                        self.assertEqual(cfg2["args"][cfg2["args"].index("--kv") + 1], "nvfp4")

                        # Explicit --kv fp16 resets back to default (omits --kv)
                        a_fp16 = self._base_args(t, family=fam_name, model=model, vision="no", kv="fp16")
                        rc3, out3, _, _, _ = self._run_install(t, a_fp16, gpu=self.GPU_SM86, hip=False)
                        self.assertEqual(rc3, 0, out3)
                        cfg3 = json.loads(cfg_path.read_text(encoding="utf-8"))
                        self.assertNotIn("--kv", cfg3["args"])

            # Hand-edited --kv fp4 in an existing config also normalizes to nvfp4 in choices_from_config
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "strata-qwen4-ud-iq2_xs.json"
                p.write_text(json.dumps({"args": ["--max-context", "32768", "--kv", "fp4"]}), encoding="utf-8")
                self.assertEqual(setup.choices_from_config(p)["kv"], "nvfp4")

    def test_qwen4_default_without_kv_stays_fp16(self):
        with mock.patch.object(setup.sys, "platform", "linux"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no", kv=None)
            rc, out, _, _, _ = self._run_install(t, a, gpu=self.GPU_SM86, hip=False)
            self.assertEqual(rc, 0, out)
            cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertNotIn("--kv", cfg["args"])

    def test_qwen4_accepts_nvfp4_and_fp4_on_metal(self):
        with mock.patch.object(setup.sys, "platform", "darwin"):
            for cli_kv in ("nvfp4", "fp4"):
                with self.subTest(kv=cli_kv), tempfile.TemporaryDirectory() as tmp:
                    t = Path(tmp)
                    a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no", kv=cli_kv)
                    rc, out, _, _, _ = self._run_install(t, a, gpu=self.GPU_APPLE, hip=False)
                    self.assertEqual(rc, 0, out)
                    self.assertNotIn("keeping fp16", out)
                    cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
                    self.assertIn("--kv", cfg["args"])
                    self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "nvfp4")

    def test_qwen4_warns_and_keeps_fp16_on_sm75_and_hip(self):
        cases = [
            ("sm75_nvfp4", "linux", self.GPU_SM75, False, "nvfp4"),
            ("sm75_fp4", "linux", self.GPU_SM75, False, "fp4"),
            ("hip_nvfp4", "linux", GPU_AMD, True, "nvfp4"),
        ]
        for label, plat, gpu, hip, cli_kv in cases:
            with self.subTest(label=label), mock.patch.object(setup.sys, "platform", plat), \
                    tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no", kv=cli_kv)
                rc, out, _, _, _ = self._run_install(t, a, gpu=gpu, hip=hip)
                self.assertEqual(rc, 0, out)
                self.assertIn(f"--kv {cli_kv} needs an NVIDIA CUDA card from Ampere (SM80) on", out)
                self.assertIn("keeping fp16 attention caches", out)
                cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
                self.assertNotIn("--kv", cfg["args"])

    def test_qwen4_multi_gpu_warns_when_any_card_is_below_sm80(self):
        with mock.patch.object(setup.sys, "platform", "linux"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            stage_shipped_profile(t)
            c0 = dict(self.GPU_SM86, index=0, count=2)
            c1 = dict(self.GPU_SM75, index=1, count=2)
            a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no", kv="nvfp4")
            eng = t / setup.ENGINE_POLY_DIR
            eng.mkdir(parents=True, exist_ok=True)
            (eng / setup.POLY_EXE).write_text("strata-poly", encoding="utf-8")
            (eng / "BUILD.json").write_text(json.dumps({"source": "release", "backend": "cuda", "archs": [75, 86]}),
                                            encoding="utf-8")

            def fake_download(url, dst, what=None):
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"stub")
                setup.mark(dst)

            def fake_run(cmd, **kw):
                if any("strata_tokenizer.py" in str(c) for c in cmd):
                    out_dir = Path(cmd[cmd.index("--out") + 1])
                    (out_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

            with mock.patch.multiple(
                setup, ROOT=t, home=lambda: t, free_gb=lambda p: 500.0, pip_install=lambda *a, **k: None,
                get_llama_cpp=lambda: None, get_poly_prebuilt=lambda g: True, build_engine_poly=lambda *a, **k: eng,
                engine_lib_dirs=lambda e: [], download=fake_download, check_shards=lambda s: None,
                verify_sha256=lambda *a, **k: None, run=fake_run, gpus=lambda: [c0, c1],
                write_run_script=lambda tag, cfg, port, *_: t / f"run-{tag}.bat",
            ):
                rc, out = quiet(setup.install_qwen4, a, "qwen4", c0, False, 13, [0, 1], 64.0, t / "data", [], 8080, None)
            self.assertEqual(rc, 0, out)
            self.assertIn("Ampere (SM80)", out)
            cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertNotIn("--kv", cfg["args"])

    def test_cli_main_accepts_kv_nvfp4_and_fp4_for_qwen4_custom_gguf(self):
        for cli_kv in ("nvfp4", "fp4"):
            with self.subTest(kv=cli_kv), tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                folder = t / "UD-IQ2_XS"
                folder.mkdir()
                model = folder / "Qwen4-35B-A3B-UD-IQ2_XS.gguf"
                _write_synthetic_gguf(model, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
                gpu = dict(self.GPU_SM86)
                argv = ["setup.py", "--custom-gguf", str(folder), "--kv", cli_kv,
                        "--vision", "no", "--mtp", "off", "--yes", "--no-start"]
                with mock.patch.object(sys, "argv", argv), mock.patch.object(setup.sys, "platform", "linux"), \
                        mock.patch.multiple(setup, GPU_PICK=None, OLD_GPUS=False, move_over_old_layout=lambda: None,
                                            installed_configs=lambda: [], data_folder_for=lambda a: (t / "data", []),
                                            gpus=lambda: [gpu], amd_gpus=lambda: [], gpu_info=lambda i: gpu,
                                            cpu_info=lambda: ("Test CPU", True, False), ram_gb=lambda: 32.0,
                                            page_file_gb=lambda: None, pcie_link=lambda i: None):
                    rc, out, _, _, _ = self._run_install(t, None, gpu=gpu, hip=False)
                self.assertEqual(rc, 0, out)
                cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-ud-iq2_xs.json").read_text(encoding="utf-8"))
                self.assertIn("--kv", cfg["args"])
                self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "nvfp4")

    def test_non_qwen4_families_warn_or_reject_nvfp4(self):
        # Non-Qwen4 strata-poly family (e.g. qwen36): POLY_KV does not include nvfp4/fp4 -> warns and drops
        for cli_kv in ("nvfp4", "fp4"):
            self.assertNotIn("qwen36", setup.POLY_KV.get(cli_kv, ()))
            self.assertNotIn("inkling", setup.POLY_KV.get(cli_kv, ()))
            self.assertNotIn(cli_kv, setup.STRATA_KV)

        # End-to-end Flash-Next family rejects --kv nvfp4 cleanly with SystemExit
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gpu = dict(self.GPU_SM86, vram_gb=24.0)
            argv = ["setup.py", "--family", "qwen", "--model", "IQ3_XXS", "--kv", "nvfp4", "--yes", "--no-start"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(setup.sys, "platform", "linux"), \
                    mock.patch.multiple(setup, ROOT=t, GPU_PICK=None, OLD_GPUS=False,
                                        move_over_old_layout=lambda: None, installed_configs=lambda: [],
                                        data_folder_for=lambda a: (t / "data", []),
                                        gpus=lambda: [gpu], amd_gpus=lambda: [], gpu_info=lambda i: gpu,
                                        cpu_info=lambda: ("Test CPU", True, False), ram_gb=lambda: 64.0,
                                        page_file_gb=lambda: None, pcie_link=lambda i: None):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
                    setup.main()
            self.assertNotEqual(cm.exception.code, 0)
            self.assertIn("has no --kv nvfp4", out.getvalue())

        # Non-Qwen4 strata-poly family (qwen36) via poly_setup warns --kv is not used and omits --kv
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gpu = dict(GPU_NV)
            eng = t / setup.ENGINE_POLY_DIR
            eng.mkdir(parents=True, exist_ok=True)
            (eng / setup.POLY_EXE).write_text("strata-poly", encoding="utf-8")
            (eng / "BUILD.json").write_text(json.dumps({"source": "release", "backend": "cuda", "archs": [89]}),
                                            encoding="utf-8")
            q36_model = next(iter(setup.family_models("qwen36")))
            a = self._base_args(t, family="qwen36", model=q36_model, vision="no", kv="nvfp4",
                                kv_streaming="auto", draft_vocab=None, calibrate=False,
                                experimental_speed_projection="off")

            def fake_download(url, dst, what=None):
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"stub")
                setup.mark(dst)

            def fake_run(cmd, **kw):
                if any("strata_tokenizer.py" in str(c) for c in cmd):
                    out_dir = Path(cmd[cmd.index("--out") + 1])
                    (out_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

            with mock.patch.object(setup.sys, "platform", "linux"), mock.patch.multiple(
                setup, ROOT=t, home=lambda: t, free_gb=lambda p: 500.0, pip_install=lambda *a, **k: None,
                get_llama_cpp=lambda: None, get_poly_prebuilt=lambda g: True, build_engine_poly=lambda *a, **k: eng,
                engine_lib_dirs=lambda e: [], download=fake_download, check_shards=lambda s: None,
                verify_sha256=lambda *a, **k: None, run=fake_run,
                write_run_script=lambda tag, cfg, port, *_: t / f"run-{tag}.bat",
            ):
                rc, out = quiet(setup.poly_setup, a, "qwen36", gpu, False, 13, [], 64.0, t / "data", [], 8080, None)
            self.assertEqual(rc, 0, out)
            self.assertIn("not used with Qwen3.6-35B-A3B", out)
            self.assertIn("--kv", out)
            cfg = json.loads((t / f"strata-qwen36-{q36_model.lower()}.json").read_text(encoding="utf-8"))
            self.assertNotIn("--kv", cfg["args"])


class Qwen4WindowsReserveGuardTests(unittest.TestCase):
    """#8413: install_qwen4 writes the Windows WDDM VRAM floor on discrete cards (e.g. 640 MiB on 8 GB RTX 5060
    Laptop) while keeping Linux, UMA iGPUs, and explicit --vram-reserve-mib untouched."""

    GPU_5060_8G = {"index": 0, "name": "RTX 5060 Laptop", "vram_gb": 8.0, "arch": "120", "driver": "595.0", "count": 1}
    GPU_UMA = {"index": 0, "name": "Radeon 8060S", "vram_gb": 64.0, "arch": "gfx1151", "archs": ["gfx1151"], "uma": True, "count": 1}

    def _base_args(self, t: Path, **overrides) -> argparse.Namespace:
        return InstallQwen4OnStrataPoly._base_args(self, t, **overrides)

    def _run_install(self, t: Path, a: argparse.Namespace, *, gpu=None, hip: bool = False):
        return InstallQwen4OnStrataPoly._run_install(self, t, a, gpu=gpu, hip=hip)

    def test_windows_discrete_sets_wddm_floor_and_honors_explicit_override(self):
        for vram, want in ((8.0, "640"), (12.0, "960"), (16.0, "1280")):
            with self.subTest(vram=vram), mock.patch.object(setup.sys, "platform", "win32"), \
                    tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                gpu = dict(self.GPU_5060_8G, vram_gb=vram)
                a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no", vram_reserve_mib=None)
                rc, out, _, _, _ = self._run_install(t, a, gpu=gpu, hip=False)
                self.assertEqual(rc, 0, out)
                cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
                self.assertIn("--vram-reserve-mib", cfg["args"])
                self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], want)

        # Explicit --vram-reserve-mib wins on Windows
        with mock.patch.object(setup.sys, "platform", "win32"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no", vram_reserve_mib=512)
            rc, out, _, _, _ = self._run_install(t, a, gpu=self.GPU_5060_8G, hip=False)
            self.assertEqual(rc, 0, out)
            cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], "512")

    def test_linux_and_uma_igpu_do_not_get_windows_wddm_reserve(self):
        with mock.patch.object(setup.sys, "platform", "linux"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no", vram_reserve_mib=None)
            rc, out, _, _, _ = self._run_install(t, a, gpu=self.GPU_5060_8G, hip=False)
            self.assertEqual(rc, 0, out)
            cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertNotIn("--vram-reserve-mib", cfg["args"])

        with mock.patch.object(setup.sys, "platform", "win32"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._base_args(t, family="qwen4", model="UD-IQ2_XS", vision="no", vram_reserve_mib=None)
            rc, out, _, _, _ = self._run_install(t, a, gpu=self.GPU_UMA, hip=True)
            self.assertEqual(rc, 0, out)
            cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertNotIn("--vram-reserve-mib", cfg["args"])


class Qwen4ThreeBitKvGuardrailAndBasinKvQsaTests(unittest.TestCase):
    """3-bit weight KV guardrail, hardware-tier advisory recommendations, and opt-in BasinKV-QSA wiring."""

    GPU_SM89_24G = {"index": 0, "name": "RTX 4090 D", "vram_gb": 24.0, "arch": 89, "driver": "580.0", "count": 1}
    GPU_SM120_8G = {"index": 0, "name": "RTX 5060 Laptop", "vram_gb": 8.0, "arch": "120", "driver": "595.0", "count": 1}
    GPU_APPLE_M4_16G = {
        "index": 0, "name": "Apple M4", "chip": "Apple M4", "vram_gb": 16.0, "unified_gb": 16.0,
        "arch": None, "driver": "Metal", "vendor": "apple", "uma": True, "count": 1,
    }

    def _base_args(self, t: Path, **overrides) -> argparse.Namespace:
        defaults = dict(
            basinkv=False,
            basinkv_resident=None,
            basinkv_cap=None,
            basinkv_index=None,
            basinkv_kv_quant=None,
            basinkv_hot_quant=None,
            basinkv_qsa=False,
            basinkv_pool_mib=None,
            basinkv_alpha=None,
            basinkv_beta=None,
        )
        defaults.update(overrides)
        return InstallQwen4OnStrataPoly._base_args(self, t, **defaults)

    def _run_install(self, t: Path, a: argparse.Namespace, *, gpu=None, hip: bool = False, ram: float = 64.0, adopted=None):
        gpu = gpu or self.GPU_SM89_24G
        stage_shipped_profile(t)
        eng = t / setup.ENGINE_POLY_DIR
        eng.mkdir(parents=True, exist_ok=True)
        (eng / setup.POLY_EXE).write_text("strata-poly", encoding="utf-8")
        (eng / setup.VEXE).write_text("strata-vision", encoding="utf-8")
        (eng / "BUILD.json").write_text(json.dumps({
            "source": "release", "backend": "hip" if hip else "cuda", "archs": [89], "version": "0.1.66",
        }), encoding="utf-8")

        def fake_download(url, dst, what=None):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"stub")
            setup.mark(dst)

        def fake_run(cmd, **kw):
            if any("strata_tokenizer.py" in str(c) for c in cmd):
                out_dir = Path(cmd[cmd.index("--out") + 1])
                (out_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
                (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

        with mock.patch.object(setup, "ROOT", t), \
                mock.patch.object(setup, "home", lambda: t), \
                mock.patch.object(setup, "free_gb", lambda p: 500.0), \
                mock.patch.object(setup, "pip_install", lambda *a, **k: None), \
                mock.patch.object(setup, "get_llama_cpp", lambda: None), \
                mock.patch.object(setup, "get_poly_prebuilt", lambda g: True), \
                mock.patch.object(setup, "get_poly_prebuilt_hip", lambda g: True), \
                mock.patch.object(setup, "build_engine_poly", lambda *a, **k: eng), \
                mock.patch.object(setup, "build_engine_poly_hip", lambda *a, **k: eng), \
                mock.patch.object(setup, "engine_lib_dirs", lambda e: []), \
                mock.patch.object(setup, "download", fake_download), \
                mock.patch.object(setup, "check_shards", lambda shards: None), \
                mock.patch.object(setup, "verify_sha256", lambda *a, **k: None), \
                mock.patch.object(setup, "run", fake_run), \
                mock.patch.object(setup, "write_run_script", lambda tag, cfg, port, *_: t / f"run-{tag}.bat"):
            rc, out = quiet(setup.install_qwen4, a, a.family, gpu, hip, 13, [], ram, t / "data", [], 8080, adopted)
        return rc, out

    def test_qwen4_is_3bit_quant_positive_and_negative_cases(self):
        positives = [
            ("IQ3_XXS", (), None),
            ("IQ3_XS", (), None),
            ("IQ3_S", (), None),
            ("IQ3_M", (), None),
            ("Q3_K", (), None),
            ("Q3_K_S", (), None),
            ("Q3_K_M", (), None),
            ("Q3_K_L", (), None),
            ("UD-Q3_K_XL", (), None),
            ("iq3_s", (), None),
            ("ud-q3_k_xl", (), None),
            ("qwen4-gsq", (), None),
            ("qwen4-gsq-swift", (), None),
            ("QWEN4-GSQ", (), None),
            (None, (), "qwen4-gsq"),
            (None, (), "qwen4-gsq-swift"),
            ("custom", (Path("/tmp/Qwen4-35B-A3B-IQ3_S.gguf"),), None),
            ("custom", [
                Path("/tmp/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
                Path("/tmp/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
            ], None),
            ("custom", [
                Path("/tmp/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
                Path("/tmp/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
            ], "qwen4-gsq"),
            ("custom", Path("/tmp/Qwen4-35B-A3B-Q3_K_M.gguf"), None),
        ]
        for model, shards, fam in positives:
            with self.subTest(case="pos", model=model, shards=shards, fam=fam):
                self.assertTrue(setup.qwen4_is_3bit_quant(model, shards=shards, family=fam))

        negatives = [
            ("UD-Q4_K_XL", (), None),
            ("UD-Q4_K_XL", (), "qwen4-gsq"),
            ("IQ2_S", (), "qwen4-gsq"),
            ("Q2_K_XL", (), "qwen4-gsq"),
            ("IQ2_S", (), "qwen4-gsq-swift"),
            ("Q2_K_XL", (), "qwen4-gsq-swift"),
            ("UD-IQ2_XS", (), "qwen4"),
            ("custom", [Path("/tmp/Qwen4-35B-A3B-UD-Q4_K_XL.gguf")], "qwen4-gsq"),
            ("UD-IQ4_XS", (), None),
            ("Q4_K_M", (), None),
            ("Q6_K", (), None),
            ("Q8_0", (), None),
            ("BF16", (), None),
            ("NVFP4", (), None),
            ("Qwen4-35B-A3B.gguf", (), None),
            ("custom", [Path("/models/IQ3_S/Qwen4-35B-A3B-UD-Q4_K_XL.gguf")], None),
            ("custom", [Path("/models/Q3_K_M/Qwen4-35B-A3B-Q8_0.gguf")], None),
            (None, (), None),
            ("", (), ""),
            (None, None, None),
        ]
        for model, shards, fam in negatives:
            with self.subTest(case="neg", model=model, shards=shards, fam=fam):
                self.assertFalse(setup.qwen4_is_3bit_quant(model, shards=shards, family=fam))

    def test_qwen4_recommended_kv_invariant_verified_tiers_and_unmeasured_none(self):
        # Hard invariant: NEVER recommend nvfp4 for any 3-bit quant on any tier
        three_bit_models = ("IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "Q3_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "UD-Q3_K_XL")
        tiers = [
            (self.GPU_SM89_24G, 64.0, False, False),
            (self.GPU_SM120_8G, 32.0, False, False),
            (self.GPU_APPLE_M4_16G, 16.0, True, False),
            ({"name": "Apple M5", "chip": "Apple M5", "unified_gb": 16.0, "uma": True}, 16.0, True, False),
            ({"name": "RTX 5090", "arch": 120, "vram_gb": 32.0}, 64.0, False, False),
            (GPU_AMD, 64.0, False, True),
        ]
        for m in three_bit_models:
            for gpu, ram, mac, hip in tiers:
                rec = setup.qwen4_recommended_kv(m, gpu=gpu, ram_gb=ram, is_mac=mac, hip=hip)
                if rec is not None:
                    self.assertNotEqual(rec["kv"], "nvfp4", (m, gpu))
                    self.assertNotIn("nvfp4", rec["args"], (m, gpu))

        # Verified Tier 1: Apple M4 16 GB Metal + 3-bit (q8_0 via precision_guard; --basinkv stays opt-in only)
        rec_m4 = setup.qwen4_recommended_kv("IQ3_XXS", family="qwen4-gsq", gpu=self.GPU_APPLE_M4_16G, ram_gb=16.0, is_mac=True)
        self.assertIsNotNone(rec_m4)
        self.assertEqual(rec_m4["tier"], "apple_m4_16gb")
        self.assertEqual(rec_m4["kv"], "q8_0")
        self.assertFalse(rec_m4["basinkv"])
        self.assertEqual(rec_m4["args"], ["--kv", "q8_0"])

        # Verified Tier 2: CUDA SM120 8 GB + 3-bit (supports both int and "sm_120" arch forms)
        for arch_val in (120, "120", "sm_120"):
            rec_5060 = setup.qwen4_recommended_kv(
                "IQ3_S", family="qwen4-gsq", gpu={**self.GPU_SM120_8G, "arch": arch_val}, ram_gb=32.0, is_mac=False,
            )
            self.assertIsNotNone(rec_5060)
            self.assertEqual(rec_5060["tier"], "cuda_sm120_8gb")
            self.assertEqual(rec_5060["kv"], "q8_0")
            self.assertFalse(rec_5060["basinkv"])
            self.assertEqual(rec_5060["args"], ["--kv", "q8_0"])

        # Verified Tier 3: CUDA SM89 24 GB + 4-bit (supports int and "sm_89")
        for arch_val in (89, "89", "sm_89"):
            rec_4090 = setup.qwen4_recommended_kv(
                "UD-Q4_K_XL", family="qwen4", gpu={**self.GPU_SM89_24G, "arch": arch_val}, ram_gb=64.0, is_mac=False,
            )
            self.assertIsNotNone(rec_4090)
            self.assertEqual(rec_4090["tier"], "cuda_sm89_24gb")
            self.assertEqual(rec_4090["kv"], "nvfp4")
            self.assertFalse(rec_4090["basinkv"])
            self.assertEqual(rec_4090["args"], ["--kv", "nvfp4"])

        # Unmeasured tiers and wrong quants MUST return None (zero extrapolation)
        unmeasured = [
            # Apple Silicon unmeasured chips / RAM bands / wrong quant
            ("IQ3_XXS", "qwen4-gsq", {"chip": "Apple M5", "unified_gb": 16.0, "uma": True}, 16.0, True, False),
            ("IQ3_XXS", "qwen4-gsq", {"chip": "Apple M4 Pro", "unified_gb": 16.0, "uma": True}, 16.0, True, False),
            ("IQ3_XXS", "qwen4-gsq", {"chip": "Apple M4 Max", "unified_gb": 16.0, "uma": True}, 16.0, True, False),
            ("IQ3_XXS", "qwen4-gsq", {"chip": "Apple M4 Ultra", "unified_gb": 16.0, "uma": True}, 16.0, True, False),
            ("IQ3_XXS", "qwen4-gsq", {"chip": "Apple M3", "unified_gb": 24.0, "uma": True}, 24.0, True, False),
            ("IQ3_XXS", "qwen4-gsq", {"chip": "Apple M4", "unified_gb": 24.0, "uma": True}, 24.0, True, False),
            ("IQ3_XXS", "qwen4-gsq", {"name": "Apple Silicon", "vram_gb": 16.0}, 16.0, True, False),
            ("UD-Q4_K_XL", "qwen4", self.GPU_APPLE_M4_16G, 16.0, True, False),
            ("IQ2_S", "qwen4-gsq", self.GPU_APPLE_M4_16G, 16.0, True, False),
            ("Q2_K_XL", "qwen4-gsq", self.GPU_APPLE_M4_16G, 16.0, True, False),
            # Unmeasured CUDA VRAM / arch / wrong quant
            ("UD-Q4_K_XL", "qwen4", {"arch": 89, "vram_gb": 48.0}, 64.0, False, False),
            ("UD-Q4_K_XL", "qwen4", {"arch": 89, "vram_gb": 16.0}, 64.0, False, False),
            ("UD-Q4_K_XL", "qwen4", {"arch": 86, "vram_gb": 24.0}, 64.0, False, False),
            ("IQ3_S", "qwen4-gsq", {"arch": 86, "vram_gb": 8.0}, 32.0, False, False),
            ("IQ3_S", "qwen4-gsq", self.GPU_SM89_24G, 64.0, False, False),
            ("IQ2_S", "qwen4-gsq", self.GPU_SM120_8G, 32.0, False, False),
            ("Q2_K_XL", "qwen4-gsq", self.GPU_SM120_8G, 32.0, False, False),
            ("UD-Q4_K_XL", "qwen4", self.GPU_SM120_8G, 32.0, False, False),
            ("UD-Q8_K_XL", "qwen4", self.GPU_SM89_24G, 64.0, False, False),
            # AMD HIP & UMA iGPUs
            ("IQ3_S", "qwen4-gsq", GPU_AMD, 64.0, False, True),
            ("UD-Q4_K_XL", "qwen4", {"arch": 89, "vram_gb": 24.0}, 64.0, False, True),
            ("IQ3_S", "qwen4-gsq", {"arch": "gfx1151", "archs": ["gfx1151"], "vram_gb": 64.0, "uma": True}, 64.0, False, False),
            ("UD-Q4_K_XL", "qwen4", {"arch": 89, "vram_gb": 24.0, "uma": True}, 64.0, False, False),
            # Malformed arch / memory values
            ("UD-Q4_K_XL", "qwen4", {"arch": True, "vram_gb": 24.0}, 64.0, False, False),
            ("UD-Q4_K_XL", "qwen4", {"arch": 89, "vram_gb": float("nan")}, 64.0, False, False),
        ]
        for model, fam, gpu, ram, mac, hip in unmeasured:
            with self.subTest(model=model, fam=fam, gpu=gpu, ram=ram, mac=mac, hip=hip):
                self.assertIsNone(setup.qwen4_recommended_kv(model, family=fam, gpu=gpu, ram_gb=ram, is_mac=mac, hip=hip))

    def test_guardrail1_warns_on_3bit_nvfp4_honors_flag_and_silent_on_4bit(self):
        with mock.patch.object(setup.sys, "platform", "linux"):
            for fam, model, cli_kv, cfg_name in (
                ("qwen4", "UD-Q3_K_XL", "nvfp4", "strata-qwen4-ud-q3_k_xl.json"),
                ("qwen4-gsq", "IQ3_S", "fp4", "strata-qwen4-gsq-iq3_s.json"),
                ("qwen4-gsq", "IQ2_S", "nvfp4", "strata-qwen4-gsq-iq2_s.json"),
            ):
                with self.subTest(fam=fam, model=model, kv=cli_kv), tempfile.TemporaryDirectory() as tmp:
                    t = Path(tmp)
                    a = self._base_args(t, family=fam, model=model, vision="no", kv=cli_kv)
                    rc, out = self._run_install(t, a, gpu=self.GPU_SM120_8G)
                    self.assertEqual(rc, 0, out)
                    self.assertIn("[precision-guard] WARNING", out)
                    self.assertIn("<4-bit weights", out)
                    self.assertIn("--kv q8_0", out)
                    self.assertNotIn("keeping fp16", out)
                    cfg_path = t / cfg_name
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "nvfp4")

                    # Re-run with saved --kv nvfp4 also emits the guardrail warning and keeps --kv nvfp4
                    a_rerun = self._base_args(t, family=fam, model=model, vision="no", kv=None)
                    rc2, out2 = self._run_install(t, a_rerun, gpu=self.GPU_SM120_8G)
                    self.assertEqual(rc2, 0, out2)
                    self.assertIn("[precision-guard] WARNING", out2)
                    self.assertNotIn("keeping fp16", out2)
                    cfg2 = json.loads(cfg_path.read_text(encoding="utf-8"))
                    self.assertEqual(cfg2["args"][cfg2["args"].index("--kv") + 1], "nvfp4")

            # 4-bit UD-Q4_K_XL emits NO 3-bit warning
            with tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                a4 = self._base_args(t, family="qwen4", model="UD-Q4_K_XL", vision="no", kv="nvfp4")
                rc4, out4 = self._run_install(t, a4, gpu=self.GPU_SM89_24G)
                self.assertEqual(rc4, 0, out4)
                self.assertNotIn("3-bit Qwen4 weights", out4)
                cfg4 = json.loads((t / "strata-qwen4-ud-q4_k_xl.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg4["args"][cfg4["args"].index("--kv") + 1], "nvfp4")

    def test_install_qwen4_basinkv_qsa_macos_idempotency_update_and_switch_to_kv(self):
        with mock.patch.object(setup.sys, "platform", "darwin"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg_path = t / "strata-qwen4-gsq-iq3_xxs.json"
            # 1. Opt-in BasinKV-QSA on Apple M4 16 GB Metal (with uma=True)
            a1 = self._base_args(
                t,
                family="qwen4-gsq",
                model="IQ3_XXS",
                vision="no",
                basinkv=True,
                basinkv_index="sphere",
                basinkv_kv_quant="wht_int4",
                basinkv_hot_quant="q8_0",
                basinkv_qsa=True,
                basinkv_pool_mib="384",
            )
            rc1, out1 = self._run_install(t, a1, gpu=self.GPU_APPLE_M4_16G, ram=16.0)
            self.assertEqual(rc1, 0, out1)
            self.assertNotIn("AMD UMA iGPU", out1)
            cfg1 = json.loads(cfg_path.read_text(encoding="utf-8"))
            want_bkv = [
                "--basinkv",
                "--basinkv-index", "sphere",
                "--basinkv-kv-quant", "wht_int4",
                "--basinkv-hot-quant", "q8_0",
                "--basinkv-qsa",
                "--basinkv-pool-mib", "384",
            ]
            for tok in want_bkv:
                self.assertIn(tok, cfg1["args"])
            self.assertEqual(cfg1["args"].count("--basinkv"), 1)
            self.assertEqual(cfg1["args"].count("--basinkv-pool-mib"), 1)

            # 2. Re-run without BasinKV CLI args: idempotent, no duplicate flags
            a2 = self._base_args(t, family="qwen4-gsq", model="IQ3_XXS", vision="no")
            rc2, out2 = self._run_install(t, a2, gpu=self.GPU_APPLE_M4_16G, ram=16.0)
            self.assertEqual(rc2, 0, out2)
            cfg2 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg2["args"], cfg1["args"])

            # 3. Clean update changing --basinkv-pool-mib to 512
            a3 = self._base_args(
                t,
                family="qwen4-gsq",
                model="IQ3_XXS",
                vision="no",
                basinkv=True,
                basinkv_index="sphere",
                basinkv_kv_quant="wht_int4",
                basinkv_hot_quant="q8_0",
                basinkv_qsa=True,
                basinkv_pool_mib="512",
            )
            rc3, out3 = self._run_install(t, a3, gpu=self.GPU_APPLE_M4_16G, ram=16.0)
            self.assertEqual(rc3, 0, out3)
            cfg3 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg3["args"].count("--basinkv-pool-mib"), 1)
            self.assertEqual(cfg3["args"][cfg3["args"].index("--basinkv-pool-mib") + 1], "512")

            # Seed stale top-level basinkv* keys, then switch to --kv q8_0: both args and top-level keys cleared
            cfg3.update({"basinkv": True, "basinkv_qsa": True, "basinkv_pool_mib": 512, "basinkv_hot_quant": "q8_0"})
            cfg_path.write_text(json.dumps(cfg3), encoding="utf-8")
            a4 = self._base_args(t, family="qwen4-gsq", model="IQ3_XXS", vision="no", kv="q8_0")
            rc4, out4 = self._run_install(t, a4, gpu=self.GPU_APPLE_M4_16G, ram=16.0)
            self.assertEqual(rc4, 0, out4)
            cfg4 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg4["args"][cfg4["args"].index("--kv") + 1], "q8_0")
            self.assertFalse(any(str(x).startswith("--basinkv") for x in cfg4["args"]), cfg4["args"])
            for k in setup.BASINKV_CONFIG_KEYS:
                self.assertNotIn(k, cfg4)

            # Orphan --basinkv-qsa without --basinkv warns (singular grammar) and is ignored
            a5 = self._base_args(t, family="qwen4-gsq", model="IQ3_XXS", vision="no", kv="fp16", basinkv_qsa=True)
            rc5, out5 = self._run_install(t, a5, gpu=self.GPU_APPLE_M4_16G, ram=16.0)
            self.assertEqual(rc5, 0, out5)
            self.assertIn("--basinkv-qsa requires --basinkv and is ignored", out5)
            cfg5 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertFalse(any(str(x).startswith("--basinkv") for x in cfg5["args"]))

            # Multiple orphan flags use plural grammar
            a6 = self._base_args(
                t, family="qwen4-gsq", model="IQ3_XXS", vision="no", kv="fp16",
                basinkv_qsa=True, basinkv_pool_mib="384",
            )
            rc6, out6 = self._run_install(t, a6, gpu=self.GPU_APPLE_M4_16G, ram=16.0)
            self.assertEqual(rc6, 0, out6)
            self.assertIn("--basinkv-qsa, --basinkv-pool-mib require --basinkv and are ignored", out6)

    def test_reconcile_legacy_user_args_equals_form_and_stale_top_level_basinkv(self):
        with mock.patch.object(setup.sys, "platform", "linux"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg_path = t / "strata-qwen4-gsq-iq3_s.json"
            # Initial install to get a baseline config
            a0 = self._base_args(t, family="qwen4-gsq", model="IQ3_S", vision="no")
            rc0, out0 = self._run_install(t, a0, gpu=self.GPU_SM89_24G)
            self.assertEqual(rc0, 0, out0)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            legacy_bkv = ["--basinkv", "--basinkv-qsa", "--basinkv-hot-quant", "q8_0", "--basinkv-pool-mib", "384"]

            # 1a. Legacy user_args with --basinkv* must NOT revert an updated --basinkv-pool-mib 512 back to 384
            cfg["args"] = list(cfg["args"]) + legacy_bkv
            cfg["user_args"] = list(legacy_bkv)
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            a_upd = self._base_args(
                t, family="qwen4-gsq", model="IQ3_S", vision="no",
                basinkv=True, basinkv_qsa=True, basinkv_hot_quant="q8_0", basinkv_pool_mib="512",
            )
            rc_upd, out_upd = self._run_install(t, a_upd, gpu=self.GPU_SM89_24G)
            self.assertEqual(rc_upd, 0, out_upd)
            cfg_upd = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg_upd["args"].count("--basinkv-pool-mib"), 1)
            self.assertEqual(cfg_upd["args"][cfg_upd["args"].index("--basinkv-pool-mib") + 1], "512")
            self.assertNotIn("user_args", cfg_upd)

            # 1b. Legacy user_args with --basinkv* must NOT survive switching to --kv q8_0 or --kv fp16
            from strata_control import user_args as UA
            for target_kv in ("q8_0", "fp16"):
                cfg_seed = json.loads(cfg_path.read_text(encoding="utf-8"))
                cfg_seed["user_args"] = list(legacy_bkv)
                stripped = UA.flat([g for g in UA.groups(cfg_seed["args"])
                                    if UA.flag_of(g).split("=", 1)[0] not in setup.BASINKV_CLI_FLAGS])
                cfg_seed["args"] = stripped + legacy_bkv
                cfg_path.write_text(json.dumps(cfg_seed), encoding="utf-8")
                a_sw = self._base_args(t, family="qwen4-gsq", model="IQ3_S", vision="no", kv=target_kv)
                rc_sw, out_sw = self._run_install(t, a_sw, gpu=self.GPU_SM89_24G)
                self.assertEqual(rc_sw, 0, out_sw)
                cfg_sw = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertFalse(any(str(x).startswith("--basinkv") for x in cfg_sw["args"]), cfg_sw["args"])
                self.assertNotIn("user_args", cfg_sw)
                if target_kv == "q8_0":
                    self.assertEqual(cfg_sw["args"][cfg_sw["args"].index("--kv") + 1], "q8_0")
                else:
                    self.assertNotIn("--kv", cfg_sw["args"])

            # 1c. Legacy user_args with --kv q8_0 must NOT survive switching to --basinkv --basinkv-qsa
            cfg_kv = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_kv["user_args"] = ["--kv", "q8_0", "--spec", "4"]
            cfg_kv["args"] = list(cfg_kv["args"]) + ["--kv", "q8_0", "--spec", "4"]
            cfg_path.write_text(json.dumps(cfg_kv), encoding="utf-8")
            a_bkv = self._base_args(t, family="qwen4-gsq", model="IQ3_S", vision="no", basinkv=True, basinkv_qsa=True)
            rc_bkv, out_bkv = self._run_install(t, a_bkv, gpu=self.GPU_SM89_24G)
            self.assertEqual(rc_bkv, 0, out_bkv)
            cfg_bkv = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertNotIn("--kv", cfg_bkv["args"])
            self.assertIn("--basinkv", cfg_bkv["args"])
            self.assertIn("--basinkv-qsa", cfg_bkv["args"])
            self.assertEqual(cfg_bkv.get("user_args"), ["--spec", "4"])

            # 2. Hand-edited '='-form --basinkv-pool-mib=384 is deduplicated on re-run and removed on --kv q8_0
            cfg_eq = json.loads(cfg_path.read_text(encoding="utf-8"))
            stripped_eq = UA.flat([g for g in UA.groups(cfg_eq["args"])
                                   if UA.flag_of(g).split("=", 1)[0] not in setup.BASINKV_CLI_FLAGS])
            cfg_eq["args"] = stripped_eq + ["--basinkv", "--basinkv-qsa", "--basinkv-pool-mib=384"]
            cfg_path.write_text(json.dumps(cfg_eq), encoding="utf-8")
            a_rerun = self._base_args(t, family="qwen4-gsq", model="IQ3_S", vision="no")
            rc_rr, out_rr = self._run_install(t, a_rerun, gpu=self.GPU_SM89_24G)
            self.assertEqual(rc_rr, 0, out_rr)
            cfg_rr = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertFalse(any(str(x).startswith("--basinkv-pool-mib=") for x in cfg_rr["args"]), cfg_rr["args"])
            self.assertEqual(cfg_rr["args"].count("--basinkv-pool-mib"), 1)
            self.assertEqual(cfg_rr["args"][cfg_rr["args"].index("--basinkv-pool-mib") + 1], "384")

            cfg_rr["args"].append("--basinkv-pool-mib=384")
            cfg_path.write_text(json.dumps(cfg_rr), encoding="utf-8")
            a_q8 = self._base_args(t, family="qwen4-gsq", model="IQ3_S", vision="no", kv="q8_0")
            rc_q8, out_q8 = self._run_install(t, a_q8, gpu=self.GPU_SM89_24G)
            self.assertEqual(rc_q8, 0, out_q8)
            cfg_q8 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertFalse(any(str(x).startswith("--basinkv") for x in cfg_q8["args"]), cfg_q8["args"])
            self.assertEqual(S.poly_basinkv_args(cfg_q8, cfg_q8["args"]), [])

            # 4a. Stale top-level basinkv=True + invalid basinkv_hot_quant="bad" is cleared cleanly
            cfg_bad = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_bad.update({"basinkv": True, "basinkv_hot_quant": "bad"})
            cfg_path.write_text(json.dumps(cfg_bad), encoding="utf-8")
            rc_bad, out_bad = self._run_install(t, self._base_args(t, family="qwen4-gsq", model="IQ3_S", vision="no"),
                                                gpu=self.GPU_SM89_24G)
            self.assertEqual(rc_bad, 0, out_bad)
            self.assertIn("ignoring invalid saved BasinKV settings", out_bad)
            cfg_bad_after = json.loads(cfg_path.read_text(encoding="utf-8"))
            for k in setup.BASINKV_CONFIG_KEYS:
                self.assertNotIn(k, cfg_bad_after)
            self.assertEqual(S.poly_basinkv_args(cfg_bad_after, cfg_bad_after["args"]), [])

            # 4b. Stale top-level basinkv=True on AMD UMA iGPU is skipped AND cleared so server never injects --basinkv
            uma_gpu = {"index": 0, "name": "Radeon 8060S", "vram_gb": 64.0, "arch": "gfx1151",
                       "archs": ["gfx1151"], "vendor": "amd", "uma": True, "count": 1}
            cfg_uma = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_uma.update({"basinkv": True, "basinkv_qsa": True})
            cfg_path.write_text(json.dumps(cfg_uma), encoding="utf-8")
            rc_uma, out_uma = self._run_install(t, self._base_args(t, family="qwen4-gsq", model="IQ3_S", vision="no"),
                                                gpu=uma_gpu, hip=True)
            self.assertEqual(rc_uma, 0, out_uma)
            self.assertIn("skipping --basinkv on AMD UMA iGPU", out_uma)
            cfg_uma_after = json.loads(cfg_path.read_text(encoding="utf-8"))
            for k in setup.BASINKV_CONFIG_KEYS:
                self.assertNotIn(k, cfg_uma_after)
            self.assertEqual(S.poly_basinkv_args(cfg_uma_after, cfg_uma_after["args"]), [])

        # 4c. Stale top-level basinkv=True without QSA on macOS is skipped AND cleared
        with mock.patch.object(setup.sys, "platform", "darwin"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg_path = t / "strata-qwen4-gsq-iq3_xxs.json"
            cfg_path.write_text(json.dumps({
                "args": ["--max-context", "65536", "--kv", "q8_0"],
                "basinkv": True,
            }), encoding="utf-8")
            a_mac = self._base_args(t, family="qwen4-gsq", model="IQ3_XXS", vision="no")
            rc_mac, out_mac = self._run_install(t, a_mac, gpu=self.GPU_APPLE_M4_16G, ram=16.0)
            self.assertEqual(rc_mac, 0, out_mac)
            self.assertIn("skipping --basinkv on Apple Silicon Metal", out_mac)
            cfg_mac_after = json.loads(cfg_path.read_text(encoding="utf-8"))
            for k in setup.BASINKV_CONFIG_KEYS:
                self.assertNotIn(k, cfg_mac_after)
            self.assertEqual(S.poly_basinkv_args(cfg_mac_after, cfg_mac_after["args"]), [])

    def test_adopted_cross_backend_basinkv_warns_and_succeeds_and_cli_fails_fast(self):
        with mock.patch.object(setup.sys, "platform", "linux"), tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            old_dir = t / "earlier"
            old_dir.mkdir()
            adopted = old_dir / "strata-qwen4-gsq-iq3_s.json"
            adopted.write_text(json.dumps({
                "args": ["--max-context", "65536", "--basinkv", "--basinkv-qsa", "--basinkv-pool-mib", "384"],
                "basinkv": True,
                "basinkv_pool_mib": 384,
            }), encoding="utf-8")
            # Cross-backend adoption onto AMD HIP: gracefully warns & ignores invalid saved BasinKV pool
            a = self._base_args(t, family="qwen4-gsq", model="IQ3_S", vision="no")
            rc, out = self._run_install(t, a, gpu=GPU_AMD, hip=True, adopted=adopted)
            self.assertEqual(rc, 0, out)
            self.assertIn("ignoring invalid saved BasinKV settings", out)
            cfg = json.loads((t / "strata-qwen4-gsq-iq3_s.json").read_text(encoding="utf-8"))
            self.assertFalse(any(str(x).startswith("--basinkv") for x in cfg["args"]), cfg["args"])
            for k in setup.BASINKV_CONFIG_KEYS:
                self.assertNotIn(k, cfg)
            self.assertEqual(S.poly_basinkv_args(cfg, cfg["args"]), [])

            # Explicit CLI --basinkv --basinkv-pool-mib 384 on AMD HIP fails fast in Step 2 before download
            a_bad = self._base_args(
                t, family="qwen4-gsq", model="IQ3_S", vision="no", basinkv=True, basinkv_pool_mib="384",
            )
            dl_mock = mock.Mock(side_effect=AssertionError("download must not be called"))
            out_bad = io.StringIO()
            with mock.patch.object(setup, "ROOT", t), \
                    mock.patch.object(setup, "home", lambda: t), \
                    mock.patch.object(setup, "free_gb", lambda p: 500.0), \
                    mock.patch.object(setup, "download", dl_mock), \
                    contextlib.redirect_stdout(out_bad), \
                    self.assertRaises(SystemExit) as cm:
                setup.install_qwen4(a_bad, "qwen4-gsq", GPU_AMD, True, 13, [], 64.0, t / "data", [], 8080, None)
            self.assertNotEqual(cm.exception.code, 0)
            dl_mock.assert_not_called()
            self.assertIn("--basinkv-pool-mib is supported only on CUDA and Metal", out_bad.getvalue())

    def test_default_non_interactive_install_qwen4_args_byte_identical_with_advisory_tip(self):
        cases = [
            ("sm89_24gb_4bit", "linux", "qwen4", "UD-Q4_K_XL", self.GPU_SM89_24G, 64.0, "strata-qwen4-ud-q4_k_xl.json", "--kv nvfp4"),
            ("sm120_8gb_3bit", "linux", "qwen4-gsq", "IQ3_S", self.GPU_SM120_8G, 32.0, "strata-qwen4-gsq-iq3_s.json", "--kv q8_0"),
            ("apple_m4_16gb_3bit", "darwin", "qwen4-gsq", "IQ3_XXS", self.GPU_APPLE_M4_16G, 16.0, "strata-qwen4-gsq-iq3_xxs.json", "--kv q8_0"),
        ]
        for label, plat, fam, model, gpu, ram, cfg_name, tip_needle in cases:
            with self.subTest(label=label), mock.patch.object(setup.sys, "platform", plat), \
                    tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                a = self._base_args(t, family=fam, model=model, vision="no", kv=None)
                rc, out = self._run_install(t, a, gpu=gpu, ram=ram)
                self.assertEqual(rc, 0, out)
                self.assertIn("Tip:", out)
                self.assertIn(tip_needle, out)
                cfg = json.loads((t / cfg_name).read_text(encoding="utf-8"))
                self.assertNotIn("--kv", cfg["args"])
                self.assertFalse(any(str(x).startswith("--basinkv") for x in cfg["args"]), cfg["args"])

    def test_launch_catalog_resolves_qwen4_and_poly_nvfp4_families(self):
        """Regression for #1542: Catalog.tag_of() / model_folder() / sizes() / Runner.model_title must resolve QWEN4_FAMILIES and POLY_NVFP4_FAMILIES."""
        from strata_cli.launch.catalog import Catalog, _merge_families
        from strata_cli.launch.runner import Runner
        from types import SimpleNamespace
        from tools import strata_mcp

        class _StubStrata:
            def own_families(self):
                return {}

            def setup_module(self):
                return setup

            def tables(self):
                return (setup.MODELS, setup.FAMILIES, setup.CONTEXTS, {})

            def sizes_of(self, models, family):
                dummy = object.__new__(strata_mcp.Strata)
                dummy.setup_module = lambda: setup
                return strata_mcp.Strata.sizes_of(dummy, models, family)

            def sizes(self, family):
                dummy = object.__new__(strata_mcp.Strata)
                dummy.setup_module = lambda: setup
                dummy.tables = self.tables
                return strata_mcp.Strata.sizes(dummy, family)

        cat = object.__new__(Catalog)
        cat.strata = _StubStrata()
        cat.tables = cat.strata.tables

        merged = _merge_families(cat, setup.FAMILIES)
        for fam_key in ("qwen4", "qwen4-gsq", "qwen4-gsq-swift"):
            self.assertIn(fam_key, merged)
            self.assertEqual(set(cat.strata.sizes(fam_key)), set(setup.QWEN4_FAMILIES[fam_key]["models"]))
        self.assertEqual(cat.tag_of("qwen4", "UD-Q4_K_XL"), "qwen4-ud-q4_k_xl")
        self.assertEqual(cat.model_name_of("qwen4", "UD-Q4_K_XL"), "qwen4-35b-a3b-ud-q4_k_xl")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(cat.model_folder(Path(tmp), "qwen4", "UD-Q4_K_XL"), Path(tmp) / "models" / "qwen4-UD-Q4_K_XL")
        class _StubRunner(Runner):
            @property
            def catalog(self):
                return cat

        runner = object.__new__(_StubRunner)
        runner.s = SimpleNamespace(family="qwen4")
        self.assertEqual(runner.model_title(), setup.QWEN4_FAMILIES["qwen4"]["title"])
        for nvfp4_fam, nvfp4_cfg in setup.POLY_NVFP4_FAMILIES.items():
            self.assertIn(nvfp4_fam, merged)
            first_model = next(iter(nvfp4_cfg["models"]))
            self.assertIn(first_model, cat.strata.sizes(nvfp4_fam))
            self.assertEqual(cat.tag_of(nvfp4_fam, first_model), (nvfp4_cfg.get("tag", "") + first_model).lower())
            runner.s = SimpleNamespace(family=nvfp4_fam)
            self.assertEqual(runner.model_title(), nvfp4_cfg["title"])
        dummy_mcp = object.__new__(strata_mcp.Strata)
        dummy_mcp.setup_module = lambda: setup
        own_names = strata_mcp.Strata.own_size_names(dummy_mcp)
        self.assertIn("UD-Q4_K_XL", own_names)


if __name__ == "__main__":
    unittest.main()
