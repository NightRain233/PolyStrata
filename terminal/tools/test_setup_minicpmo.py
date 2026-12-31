"""Tests for MiniCPM-o 5.5 35B-A3B setup registration, full-duplex omni attachments (audio/, tts/, token2wav-gguf/),
ModelScope mapping, and optional strata-omni source-build wiring across setup.py and engine/metal/setup_mac.py.
Offline only: no GPU, no real downloads, nothing written outside temp folders.

    PYTHONPATH=terminal python3 -B -m unittest -v terminal/tools/test_setup_minicpmo.py
"""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "engine" / "metal"))
import setup  # noqa: E402
import setup_mac as M  # noqa: E402
from tools import metal_poly_setup as P  # noqa: E402
from tools import test_setup_glm as glm_tests  # noqa: E402

REPO = "openbmb/MiniCPM-o-5_5-gguf"
REV = "002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b"
HEX = re.compile(r"^[0-9a-f]{64}$")

EXPECTED_PINS = {
    "MiniCPM-o-5_5-Q4_K_M.gguf": (
        21166323776, "20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b"),
    "MiniCPM-o-5_5-mix_q3gud_im.gguf": (
        15504013792, "7354163f4b4a0bead0727d789b60d503c025357b6de007182a42f5a128bd6f66"),
    "MiniCPM-o-5_5-Q8_0.gguf": (
        36902474176, "daac3b0b06c8f5b0c87d84dab83f60ea3c2008b02d5b2fc1c274c75e34a9ae57"),
    "MiniCPM-o-5_5-vision-F16.gguf": (
        1106898496, "f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b"),
    "MiniCPM-o-5_5-audio-F16.gguf": (
        630791392, "b7e0f0c105a0acfd4da33c858c50e69a2bb57f68f81d8fdf89f26cd386f45cef"),
    "MiniCPM-o-5_5-tts-F16.gguf": (
        837197888, "124ecc2d496e5cd44a694bb47db9fbc2247d73be987e77ce979591f9be03f521"),
    "MiniCPM-o-5_5-projector-F16.gguf": (
        4331808, "3e60e7ecb957016c24c502f23358af95127116e6010445439ef063176f7353fd"),
    "causal_hift.gguf": (
        83079104, "9bbba4ea8d102c6c31d20d889c054c3845eb99c5180959acd8b5f234a8415a73"),
    "encoder.gguf": (
        151338848, "b8184d7a78d5bc40ae88aee946fdec898f4dd07f10fc966258dc951dc5db93b8"),
    "flow_extra.gguf": (
        13663232, "df73ff4e43f7b1f96b8ffcf546c5d0fc49fa177c3d9f6d5c4b9acfe9e61c4905"),
    "flow_matching.gguf": (
        458250144, "f8d710a1bd986f2a4e8e826df42580f10b7f700150a653c4f6534d0bb8b00ad7"),
    "prompt_cache.gguf": (
        211612928, "419aeed1da6d65e37453b93e3f71637176ac3fc04900f59151b8dd0aa6ed3486"),
}

EXPECTED_OMNI_FILES = (
    "audio/MiniCPM-o-5_5-audio-F16.gguf",
    "tts/MiniCPM-o-5_5-tts-F16.gguf",
    "tts/MiniCPM-o-5_5-projector-F16.gguf",
    "token2wav-gguf/causal_hift.gguf",
    "token2wav-gguf/encoder.gguf",
    "token2wav-gguf/flow_extra.gguf",
    "token2wav-gguf/flow_matching.gguf",
    "token2wav-gguf/prompt_cache.gguf",
)


def _quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*args, **kw), out.getvalue()


class PinsAndRegistration(unittest.TestCase):
    def test_revision_and_all_12_pins(self):
        self.assertEqual(setup.HF_REVISIONS[REPO], REV)
        self.assertIn("minicpmo", setup.FAMILIES)
        keys = list(setup.FAMILIES)
        self.assertEqual(keys.index("minicpmo"), keys.index("minicpmv") + 1)

        fam = setup.FAMILIES["minicpmo"]
        self.assertEqual(fam["engine"], "poly")
        self.assertTrue(fam["vision"])
        self.assertTrue(fam["experimental"])
        self.assertTrue(fam["windows"])
        self.assertEqual(fam["shards"], 1)
        self.assertEqual(fam["tag"], "minicpmo-")
        self.assertEqual(fam["name"], "minicpm-o-5.5-35b-a3b")
        self.assertEqual(fam["file"], "MiniCPM-o-5_5-{q}.gguf")
        self.assertEqual(fam["hf"], f"https://huggingface.co/{REPO}/resolve/{REV}/")
        self.assertEqual(fam["mmproj_hf"], f"https://huggingface.co/{REPO}/resolve/{REV}/vision/")
        self.assertEqual(fam["mmproj"], "MiniCPM-o-5_5-vision-F16.gguf")
        self.assertEqual(fam["omni_hf"], f"https://huggingface.co/{REPO}/resolve/{REV}/")
        self.assertEqual(fam["omni_gb"], 2.4)
        self.assertEqual(fam["omni_files"], EXPECTED_OMNI_FILES)
        self.assertEqual(fam["vision_gb"], 1.1)
        self.assertEqual(fam["vision_vram_gb"], 2.0)
        self.assertEqual(fam["ran_on_gb"], 8)
        self.assertEqual(fam["row_bytes"], 26624)
        self.assertEqual(fam["batch_gb"], 0.4)

        self.assertEqual(list(setup.family_models("minicpmo")), ["Q4_K_M", "mix_q3gud_im", "Q8_0"])
        self.assertEqual(fam["models"]["Q4_K_M"]["download_gb"], 21.2)
        self.assertEqual(fam["models"]["Q4_K_M"]["ram_gb"], 28)
        self.assertEqual(fam["models"]["Q4_K_M"]["arena_gb"], 19.5)
        self.assertEqual(fam["models"]["Q4_K_M"]["vram_beside_gb"], 3.4)
        self.assertEqual(fam["models"]["mix_q3gud_im"]["download_gb"], 15.5)
        self.assertEqual(fam["models"]["mix_q3gud_im"]["ram_gb"], 16)
        self.assertEqual(fam["models"]["mix_q3gud_im"]["arena_gb"], 13.8)
        self.assertEqual(fam["models"]["mix_q3gud_im"]["vram_beside_gb"], 3.4)
        self.assertEqual(fam["models"]["Q8_0"]["download_gb"], 36.9)
        self.assertEqual(fam["models"]["Q8_0"]["ram_gb"], 44)
        self.assertEqual(fam["models"]["Q8_0"]["arena_gb"], 34.5)
        self.assertEqual(fam["models"]["Q8_0"]["vram_beside_gb"], 3.4)

        self.assertEqual(len(fam["sha256"]), 12)
        self.assertEqual(fam["sha256"], EXPECTED_PINS)
        self.assertEqual(setup.REPO_PINS[REPO], EXPECTED_PINS)
        for name, (size, sha) in EXPECTED_PINS.items():
            self.assertIsInstance(size, int)
            self.assertGreater(size, 1000)
            self.assertRegex(sha, HEX, name)

        omni_sum_gb = sum(EXPECTED_PINS[Path(rel).name][0] for rel in EXPECTED_OMNI_FILES) / 1e9
        self.assertAlmostEqual(omni_sum_gb, fam["omni_gb"], delta=0.05)

    def test_kv_and_metal_poly_families(self):
        self.assertIn("minicpmo", setup.POLY_KV["q8_0"])
        self.assertIn("minicpmo", P.Q8_FAMILIES)
        self.assertIn("minicpmo", P.GDN_FAMILIES)
        self.assertIn("minicpmo", M.MAC_POLY_FAMILIES)
        self.assertIn("minicpmo", M.smaller_model_catalog())
        self.assertIn("minicpmo", M.model_catalog())

        # --poly-kv q8_0 validates cleanly for minicpmo and mentions minicpmo in error message
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--family")
        P.add_arguments(ap)
        P.validate(ap.parse_args(["--family", "minicpmo", "--poly-kv", "q8_0"]), M.MAC_POLY_FAMILIES)
        with self.assertRaises(ValueError) as cm:
            P.validate(ap.parse_args(["--family", "lfm25", "--poly-kv", "q8_0"]), M.MAC_POLY_FAMILIES)
        self.assertIn("minicpmo", str(cm.exception))

    def test_cli_help_mentions_minicpmo(self):
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("minicpmo = MiniCPM-o 5.5 35B-A3B", src)


class ModelScopeMapping(unittest.TestCase):
    def setUp(self):
        setup._sources.clear()
        setup._ms_files.clear()
        self.addCleanup(setup._sources.clear)
        self.addCleanup(setup._ms_files.clear)

    def test_all_asset_paths_map_to_modelscope_master(self):
        fam = setup.FAMILIES["minicpmo"]
        cases = [
            (fam["hf"] + "MiniCPM-o-5_5-Q4_K_M.gguf", "MiniCPM-o-5_5-Q4_K_M.gguf"),
            (fam["hf"] + "MiniCPM-o-5_5-mix_q3gud_im.gguf", "MiniCPM-o-5_5-mix_q3gud_im.gguf"),
            (fam["hf"] + "MiniCPM-o-5_5-Q8_0.gguf", "MiniCPM-o-5_5-Q8_0.gguf"),
            (fam["mmproj_hf"] + fam["mmproj"], "vision/MiniCPM-o-5_5-vision-F16.gguf"),
            *((fam["omni_hf"] + rel, rel) for rel in EXPECTED_OMNI_FILES),
        ]
        for hf_url, rel in cases:
            with self.subTest(rel=rel):
                self.assertEqual(setup.ms_file(hf_url), (REPO, rel))
                self.assertEqual(
                    setup.ms_url(REPO, rel),
                    f"https://www.modelscope.cn/models/{REPO}/resolve/master/{rel}",
                )
                self.assertEqual(setup.file_pin(hf_url), EXPECTED_PINS[Path(rel).name])

    def test_download_with_modelscope_fetches_nested_omni_and_vision_paths(self):
        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_HEAD(self):
                self.server.seen.append(("HEAD", self.path))
                super().do_HEAD()

            def do_GET(self):
                self.server.seen.append(("GET", self.path))
                super().do_GET()

        fam = setup.FAMILIES["minicpmo"]
        test_rels = [
            "MiniCPM-o-5_5-Q4_K_M.gguf",
            "vision/MiniCPM-o-5_5-vision-F16.gguf",
            "audio/MiniCPM-o-5_5-audio-F16.gguf",
            "tts/MiniCPM-o-5_5-tts-F16.gguf",
            "token2wav-gguf/causal_hift.gguf",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            www = Path(tmp) / "www"
            out_dir = Path(tmp) / "out"
            fake_pins = {}
            api_files = []
            for rel in test_rels:
                payload = f"payload-for-{rel}".encode() * 64
                f = www / "models" / REPO / "resolve" / "master" / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(payload)
                sha = hashlib.sha256(payload).hexdigest()
                fake_pins[Path(rel).name] = (len(payload), sha)
                api_files.append({"Path": rel, "Size": len(payload), "Sha256": sha})
            api_file = www / "api" / "v1" / "models" / REPO / "repo" / "files"
            api_file.parent.mkdir(parents=True, exist_ok=True)
            api_file.write_text(json.dumps({"Data": {"Files": api_files}}), encoding="utf-8")

            server = http.server.ThreadingHTTPServer(
                ("127.0.0.1", 0), lambda *a, **k: QuietHandler(*a, directory=str(www), **k)
            )
            server.seen = []
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

            endpoint = f"http://127.0.0.1:{server.server_address[1]}"
            pins = {**setup.REPO_PINS, REPO: fake_pins}
            with mock.patch.dict(os.environ, {"STRATA_SOURCE": "modelscope", "MODELSCOPE_ENDPOINT": endpoint}), \
                    mock.patch.object(setup, "REPO_PINS", pins), \
                    mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"), mock.patch.object(setup, "warn"):
                for rel in test_rels:
                    url = fam["omni_hf"] + rel
                    dst = out_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    setup.download(url, dst, rel)
                    self.assertTrue(dst.is_file())
                    self.assertTrue(setup.done(dst))
                    self.assertIn(f"sha256 {fake_pins[Path(rel).name][1]}", setup.mark_text(dst))
            got_paths = {p for m, p in server.seen if m == "GET" and p.startswith("/models/")}
            for rel in test_rels:
                self.assertIn(f"/models/{REPO}/resolve/master/{rel}", got_paths)


class OmniHelpers(unittest.TestCase):
    def test_omni_missing_gb_accounts_for_present_and_part_files(self):
        fam = setup.FAMILIES["minicpmo"]
        self.assertEqual(setup.omni_missing_gb(setup.FAMILIES["minicpmv"], Path(".")), 0.0)
        total_bytes = sum(EXPECTED_PINS[Path(rel).name][0] for rel in EXPECTED_OMNI_FILES)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "minicpmo-Q4_K_M"
            # Missing dir: full pinned sum
            self.assertAlmostEqual(setup.omni_missing_gb(fam, d), total_bytes / 1e9, places=6)

            # One file complete (.done), one file with 100 MB .part
            audio = d / "audio/MiniCPM-o-5_5-audio-F16.gguf"
            audio.parent.mkdir(parents=True)
            audio.write_bytes(b"done")
            setup.mark(audio)

            tts_part = d / "tts/MiniCPM-o-5_5-tts-F16.gguf.part"
            tts_part.parent.mkdir(parents=True)
            tts_part.write_bytes(b"x" * 100_000)

            expected_rem = total_bytes - EXPECTED_PINS["MiniCPM-o-5_5-audio-F16.gguf"][0] - 100_000
            self.assertAlmostEqual(setup.omni_missing_gb(fam, d), expected_rem / 1e9, places=6)

            # All 8 present and marked done -> 0.0
            for rel in EXPECTED_OMNI_FILES:
                p = d / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"ok")
                setup.mark(p)
            self.assertEqual(setup.omni_missing_gb(fam, d), 0.0)

    def test_download_omni_files_sibling_reuse_and_corrupt_sibling_fallback(self):
        fam = setup.FAMILIES["minicpmo"]
        with tempfile.TemporaryDirectory() as tmp:
            models_root = Path(tmp) / "models"
            sib_dir = models_root / "minicpmo-Q4_K_M"
            target_dir = models_root / "minicpmo-Q8_0"
            target_dir.mkdir(parents=True)

            good_bytes = {}
            sha_map = {}
            for rel in EXPECTED_OMNI_FILES:
                name = Path(rel).name
                data = f"good-{rel}".encode() * 32
                good_bytes[rel] = data
                sha_map[name] = (len(data), hashlib.sha256(data).hexdigest())
                sib_file = sib_dir / rel
                sib_file.parent.mkdir(parents=True, exist_ok=True)
                if rel == "token2wav-gguf/encoder.gguf":
                    # Same byte size, corrupted contents
                    sib_file.write_bytes(b"X" * len(data))
                else:
                    sib_file.write_bytes(data)

            downloaded = []

            def fake_dl(url, dst, what=None):
                downloaded.append((url, Path(dst), what))
                rel = Path(dst).relative_to(target_dir).as_posix()
                Path(dst).write_bytes(good_bytes[rel])
                setup.mark(Path(dst))

            warns = []
            with mock.patch.object(setup, "download", side_effect=fake_dl), \
                    mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"), \
                    mock.patch.object(setup, "warn", side_effect=lambda msg: warns.append(msg)):
                paths = setup.download_omni_files(fam, target_dir, sha=sha_map, models_root=models_root)

            self.assertEqual(len(paths), 8)
            # Only the corrupted sibling file was freshly downloaded
            self.assertEqual(len(downloaded), 1)
            self.assertEqual(downloaded[0][0], fam["omni_hf"] + "token2wav-gguf/encoder.gguf")
            self.assertEqual(downloaded[0][2], "full-duplex attachment (token2wav-gguf/encoder.gguf)")
            self.assertTrue(any("token2wav-gguf/encoder.gguf" in w and "SHA-256" in w for w in warns), warns)

            # Valid siblings were hardlinked; corrupt sibling itself was untouched
            for rel in EXPECTED_OMNI_FILES:
                dst = target_dir / rel
                sib = sib_dir / rel
                self.assertEqual(dst.read_bytes(), good_bytes[rel])
                if rel == "token2wav-gguf/encoder.gguf":
                    self.assertNotEqual(dst.stat().st_ino, sib.stat().st_ino)
                    self.assertEqual(sib.read_bytes(), b"X" * len(good_bytes[rel]))
                else:
                    self.assertEqual(dst.stat().st_ino, sib.stat().st_ino)

    def test_download_omni_files_no_download_fails_when_missing(self):
        fam = setup.FAMILIES["minicpmo"]
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(setup, "say"), \
                    mock.patch.object(setup, "download", side_effect=AssertionError("must not download")):
                with self.assertRaises(SystemExit):
                    setup.download_omni_files(fam, Path(tmp) / "empty", no_download=True)

    def test_path_traversal_and_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "models" / "minicpmo-Q4_K_M"
            outside = Path(tmp) / "outside"
            base.mkdir(parents=True)
            outside.mkdir()
            (base / "audio").symlink_to(outside, target_is_directory=True)

            bad_cases = (
                ("../escape.gguf", "traversal"),
                ("audio/../../escape.gguf", "nested traversal"),
                (str(outside / "abs.gguf"), "absolute path"),
                ("audio/MiniCPM-o-5_5-audio-F16.gguf", "symlink escape"),
            )
            for rel, label in bad_cases:
                bad_fam = {
                    "title": "MiniCPM-o",
                    "hf": "https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/resolve/" + REV + "/",
                    "omni_files": (rel,),
                    "sha256": {Path(rel).name: (16, "0" * 64)},
                }
                with self.subTest(case=label, fn="omni_missing_gb"), mock.patch.object(setup, "say"):
                    with self.assertRaises(SystemExit):
                        setup.omni_missing_gb(bad_fam, base)
                with self.subTest(case=label, fn="download_omni_files"), mock.patch.object(setup, "say"), \
                        mock.patch.object(setup, "download", side_effect=AssertionError("must not download")), \
                        mock.patch.object(setup, "verify_sha256", side_effect=AssertionError("must not verify")):
                    with self.assertRaises(SystemExit):
                        setup.download_omni_files(bad_fam, base)
            self.assertEqual(list(outside.iterdir()), [], "outside directory must stay untouched")

    def test_download_omni_files_skip_hash_still_verifies_fresh_downloads(self):
        fam = setup.FAMILIES["minicpmo"]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "minicpmo-Q4_K_M"
            verified = []

            def fake_dl(url, dst, what=None):
                Path(dst).write_bytes(b"fresh")
                setup.mark(Path(dst))

            with mock.patch.object(setup, "download", side_effect=fake_dl), \
                    mock.patch.object(setup, "verify_sha256",
                                      side_effect=lambda p, size, sha, own=False: verified.append((Path(p).name, own))), \
                    mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"):
                setup.download_omni_files(fam, target, skip_hash=True)
            self.assertEqual([n for n, _ in verified], [Path(r).name for r in EXPECTED_OMNI_FILES])
            self.assertTrue(all(own is False for _, own in verified))

            # User-owned already-present files with skip_hash=True skip verification and write nothing
            verified.clear()
            own_dir = Path(tmp) / "user_custom"
            for rel in EXPECTED_OMNI_FILES:
                p = own_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"custom")
            with mock.patch.object(setup, "download", side_effect=AssertionError("must not download")), \
                    mock.patch.object(setup, "verify_sha256",
                                      side_effect=lambda p, size, sha, own=False: verified.append(Path(p).name)), \
                    mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"):
                setup.download_omni_files(fam, own_dir, own_dir=True, skip_hash=True)
            self.assertEqual(verified, [])
            self.assertEqual(list(own_dir.rglob("*.done")), [])


class PolySetupEndToEnd(unittest.TestCase):
    setUp, tearDown = glm_tests.Main.setUp, glm_tests.Main.tearDown

    def main(self, *args, **kwargs):
        with mock.patch.object(setup.sys, "platform", "linux"):
            return glm_tests.Main.main(self, *args, **kwargs)

    def test_install_creates_omni_layout_verifies_and_skips_on_rerun(self):
        fam = setup.FAMILIES["minicpmo"]
        code, out, cfg = self.main(family="minicpmo", model="Q4_K_M", ram=64.0, vram=16.0)
        self.assertEqual(code, 0, out)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["model_name"], "minicpm-o-5.5-35b-a3b-q4_k_m")
        self.assertEqual(cfg["display_name"], "MiniCPM-o 5.5 35B-A3B Q4_K_M")

        models_dir = self.t / "models" / "minicpmo-Q4_K_M"
        expected_urls = [
            fam["hf"] + "MiniCPM-o-5_5-Q4_K_M.gguf",
            *(fam["omni_hf"] + rel for rel in EXPECTED_OMNI_FILES),
        ]
        self.assertEqual(self.downloads, expected_urls)

        # Verify exact directory layout expected by duplex_bridges.py
        for rel in EXPECTED_OMNI_FILES:
            dest = models_dir / rel
            self.assertTrue(dest.is_file(), f"missing {dest}")
            self.assertTrue(setup.done(dest), f"missing .done for {dest}")
        self.assertTrue((models_dir / "audio").is_dir())
        self.assertTrue((models_dir / "tts").is_dir())
        self.assertTrue((models_dir / "token2wav-gguf").is_dir())

        # Verify SHA-256 verification called for main GGUF + all 8 omni files
        expected_verified = [
            ("MiniCPM-o-5_5-Q4_K_M.gguf", *EXPECTED_PINS["MiniCPM-o-5_5-Q4_K_M.gguf"]),
            *((Path(rel).name, *EXPECTED_PINS[Path(rel).name]) for rel in EXPECTED_OMNI_FILES),
        ]
        self.assertEqual(self.verified, expected_verified)

        # Idempotent rerun: 0 downloads when files are already present and marked done
        self.downloads, self.runs, self.verified = [], [], []
        code2, out2, _ = self.main(argv=["--setup"], family="minicpmo", model="Q4_K_M", ram=64.0, vram=16.0)
        self.assertEqual(code2, 0, out2)
        self.assertEqual(self.downloads, [], f"rerun must skip downloads, got {self.downloads}")

    def test_install_with_vision_and_kv_q8_0(self):
        fam = setup.FAMILIES["minicpmo"]
        code, out, cfg = self.main(
            argv=["--vision", "gpu", "--kv", "q8_0"],
            family="minicpmo", model="mix_q3gud_im", ram=64.0, vram=31.84,
        )
        self.assertEqual(code, 0, out)
        self.assertIn(fam["mmproj_hf"] + fam["mmproj"], self.downloads)
        for rel in EXPECTED_OMNI_FILES:
            self.assertIn(fam["omni_hf"] + rel, self.downloads)
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")
        self.assertTrue(cfg["vision"]["gpu"])
        self.assertEqual(Path(cfg["vision"]["mmproj"]).name, "MiniCPM-o-5_5-vision-F16.gguf")

    def test_disk_space_check_includes_omni_attachments(self):
        models_dir = self.t / "models" / "minicpmo-mix_q3gud_im"
        models_dir.mkdir(parents=True)
        main_gguf = models_dir / "MiniCPM-o-5_5-mix_q3gud_im.gguf"
        main_gguf.write_bytes(b"main")
        setup.mark(main_gguf)

        # With main GGUF already present (have_model=True), missing need is omni (~2.39 GB) + 2 GB = ~4.39 GB.
        # 3.0 GB free must fail; 6.0 GB free must pass.
        orig_free_gb = setup.free_gb

        def run_with_free(free_val):
            orig_patch = mock.patch.object

            def intercept_patch(target, attr, *a, **k):
                if target is setup and attr == "free_gb":
                    return orig_patch(target, attr, lambda p: free_val)
                return orig_patch(target, attr, *a, **k)

            with mock.patch.object(mock.patch, "object", side_effect=intercept_patch):
                return self.main(family="minicpmo", model="mix_q3gud_im", ram=64.0, vram=16.0)

        code_low, out_low, _ = run_with_free(3.0)
        self.assertEqual(code_low, 1, out_low)
        self.assertIn("not enough free disk space", out_low)

        code_ok, out_ok, _ = run_with_free(6.0)
        self.assertEqual(code_ok, 0, out_ok)
        self.assertIs(setup.free_gb, orig_free_gb)

    def test_gguf_dir_with_only_main_gguf_leaves_gguf_dir_untouched_and_uses_models_root(self):
        fam = setup.FAMILIES["minicpmo"]
        gguf_dir = self.t / "user-gguf"
        gguf_dir.mkdir()
        main_file = gguf_dir / "MiniCPM-o-5_5-Q4_K_M.gguf"
        main_file.write_bytes(b"user-main-gguf")

        free_paths = []
        orig_patch = mock.patch.object

        def intercept_free(target, attr, *a, **k):
            if target is setup and attr == "free_gb":
                return orig_patch(target, attr, lambda p: free_paths.append(Path(p)) or 500.0)
            return orig_patch(target, attr, *a, **k)

        with mock.patch.object(mock.patch, "object", side_effect=intercept_free):
            code, out, cfg = self.main(
                argv=["--gguf-dir", str(gguf_dir)],
                family="minicpmo", model="Q4_K_M", ram=64.0, vram=16.0,
            )
        self.assertEqual(code, 0, out)
        self.assertIsNotNone(cfg)

        # User's --gguf-dir must remain completely untouched (no subdirs, no attachments, no .done marks)
        self.assertEqual(sorted(gguf_dir.rglob("*")), [main_file])

        # Omni attachments and disk-space check target models_root / minicpmo-Q4_K_M
        fallback_dir = self.t / "models" / "minicpmo-Q4_K_M"
        self.assertIn(fallback_dir, free_paths)
        self.assertEqual(self.downloads, [fam["omni_hf"] + rel for rel in EXPECTED_OMNI_FILES])
        for rel in EXPECTED_OMNI_FILES:
            self.assertTrue((fallback_dir / rel).is_file(), rel)

    def test_gguf_dir_with_all_omni_files_verifies_readonly_with_zero_writes(self):
        fam = setup.FAMILIES["minicpmo"]
        gguf_dir = self.t / "user-full-omni"
        gguf_dir.mkdir()
        main_file = gguf_dir / "MiniCPM-o-5_5-Q4_K_M.gguf"
        main_file.write_bytes(b"user-main-gguf")

        sha_override = {**fam["sha256"]}
        expected_files = [main_file]
        for rel in EXPECTED_OMNI_FILES:
            p = gguf_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            data = f"real-omni-{rel}".encode() * 32
            p.write_bytes(data)
            sha_override[Path(rel).name] = (len(data), hashlib.sha256(data).hexdigest())
            expected_files.append(p)

        # Exercise REAL verify_sha256 (not mocked) on omni attachments to prove zero .done files inside gguf_dir
        real_verify = setup.verify_sha256
        orig_patch = mock.patch.object

        def keep_real_verify(target, attr, *a, **k):
            if target is setup and attr == "verify_sha256":
                return orig_patch(target, attr, real_verify)
            return orig_patch(target, attr, *a, **k)

        saved_own = list(setup._OWN_DIRS)
        try:
            with mock.patch.dict(fam, {"sha256": sha_override}), \
                    mock.patch.object(mock.patch, "object", side_effect=keep_real_verify):
                code, out, _ = self.main(
                    argv=["--gguf-dir", str(gguf_dir)],
                    family="minicpmo", model="Q4_K_M", ram=64.0, vram=16.0,
                )
        finally:
            setup._OWN_DIRS[:] = saved_own

        self.assertEqual(code, 0, out)
        self.assertEqual(self.downloads, [], "all files already in --gguf-dir; must not download")
        self.assertEqual(list(gguf_dir.rglob("*.done")), [], "must write zero .done marks inside --gguf-dir")
        # Only the original files + their 3 subdirs exist in gguf_dir
        self.assertEqual(sorted(p for p in gguf_dir.rglob("*") if p.is_file()), sorted(expected_files))
        # Nothing downloaded into models_root / minicpmo-Q4_K_M either
        self.assertFalse((self.t / "models" / "minicpmo-Q4_K_M").exists())


class OmniSourceBuildWiring(unittest.TestCase):
    def _run_build_poly(self, root: Path, *, omni_cmake_text: str | None = None,
                        prior_meta: dict | None = None, prior_omni: bool = False):
        eng = root / setup.ENGINE_POLY_DIR
        eng.mkdir(parents=True, exist_ok=True)
        (eng / setup.POLY_EXE).write_bytes(b"poly")
        if prior_omni:
            (eng / setup.OMNI_EXE).write_bytes(b"omni-old")
        if omni_cmake_text is not None:
            omni_dir = root / "tools" / "omni"
            omni_dir.mkdir(parents=True, exist_ok=True)
            (omni_dir / "CMakeLists.txt").write_text(omni_cmake_text, encoding="utf-8")
        if prior_meta is not None:
            (eng / "BUILD.json").write_text(json.dumps(prior_meta), encoding="utf-8")

        built = []

        def fake_cmake(src_dir, bdir, target, defs, vcvars, bat):
            built.append((Path(src_dir), Path(bdir), target, list(defs)))
            bdir.mkdir(parents=True, exist_ok=True)
            if target == "strata-poly":
                (bdir / setup.POLY_EXE).write_bytes(b"poly-new")
            elif target == "strata-omni":
                (bdir / "bin").mkdir(parents=True, exist_ok=True)
                (bdir / "bin" / setup.OMNI_EXE).write_bytes(b"omni-new")

        with mock.patch.object(setup, "ROOT", root), \
                mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                mock.patch.object(setup, "install_build_tools", return_value=(str(root / "nvcc"), None)), \
                mock.patch.object(setup, "cuda_lib_dirs", return_value=[]), \
                mock.patch.object(setup, "source_version", return_value="test"), \
                mock.patch.object(setup, "source_hash",
                                  side_effect=lambda parts: "OMNI1" if parts == setup.OMNI_SOURCES else "ENG1"):
            _, out = _quiet(setup.build_engine_poly, {"arch": "86", "archs": [86]}, True, None)
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        return built, meta, (eng / setup.OMNI_EXE).is_file(), out

    def test_skips_omni_cleanly_when_cmakelists_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            built, meta, has_omni, _ = self._run_build_poly(
                root,
                omni_cmake_text=None,
                prior_meta={"source": "local", "archs": [86], "toolkit": 13, "src": "ENG1", "vision": "none"},
            )
            self.assertEqual(built, [])
            self.assertFalse(has_omni)
            self.assertNotIn("omni_src", meta)

    def test_builds_cpu_omni_when_no_cuda_option_and_skips_on_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            built, meta, has_omni, _ = self._run_build_poly(
                root,
                omni_cmake_text="project(strata_omni)\nadd_executable(strata-omni main.cpp)\n",
                prior_meta={"source": "local", "archs": [86], "toolkit": 13, "src": "ENG1", "vision": "none"},
            )
            self.assertEqual([t for _, _, t, _ in built], ["strata-omni"])
            _, bdir, _, defs = built[0]
            self.assertEqual(bdir, root / "build-omni-poly")
            self.assertNotIn("-DSTRATA_OMNI_CUDA=ON", defs)
            self.assertTrue(has_omni)
            self.assertEqual(meta["omni_src"], "OMNI1")

            # Unchanged source -> skipped completely
            built2, meta2, has_omni2, _ = self._run_build_poly(
                root,
                omni_cmake_text="project(strata_omni)\nadd_executable(strata-omni main.cpp)\n",
                prior_meta=meta,
                prior_omni=True,
            )
            self.assertEqual(built2, [])
            self.assertTrue(has_omni2)
            self.assertEqual(meta2["omni_src"], "OMNI1")

    def test_builds_cuda_omni_only_when_cmakelists_declares_strata_omni_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            built, meta, has_omni, _ = self._run_build_poly(
                root,
                omni_cmake_text="project(strata_omni)\noption(STRATA_OMNI_CUDA \"CUDA\" OFF)\n",
                prior_meta={"source": "local", "archs": [86], "toolkit": 13, "src": "ENG1", "vision": "none"},
            )
            self.assertEqual([t for _, _, t, _ in built], ["strata-omni"])
            _, bdir, _, defs = built[0]
            self.assertEqual(bdir, root / "build-omni-poly")
            self.assertIn("-DSTRATA_OMNI_CUDA=ON", defs)
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", defs)
            self.assertTrue(has_omni)
            self.assertEqual(meta["omni_src"], "OMNI1")

    def test_built_omni_exe_finds_bin_release_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "build-omni-poly"
            exe = bdir / "bin" / "Release" / setup.OMNI_EXE
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"exe")
            self.assertEqual(setup._built_omni_exe(bdir), exe)

    def test_hip_linux_builds_cpu_omni_when_present_and_skips_when_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eng = root / setup.ENGINE_POLY_DIR
            eng.mkdir()
            (eng / setup.POLY_EXE).write_bytes(b"poly")
            (eng / "BUILD.json").write_text(
                json.dumps({"source": "local-hip", "backend": "hip", "archs": ["gfx1100"], "src": "ENG1"}),
                encoding="utf-8",
            )
            built = []

            def fake_cmake(src_dir, bdir, target, defs, vcvars, bat):
                built.append((target, list(defs), Path(bdir)))
                bdir.mkdir(parents=True, exist_ok=True)
                (bdir / setup.OMNI_EXE).write_bytes(b"omni-hip")

            with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "WIN", False), \
                    mock.patch.object(setup.shutil, "which", return_value="/usr/bin/g++"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(setup, "hip_build_archs", return_value=["gfx1100"]), \
                    mock.patch.object(setup, "source_hash",
                                      side_effect=lambda p: "OMNI1" if p == setup.OMNI_SOURCES else "ENG1"):
                # Absent: nothing built
                _quiet(setup.build_engine_poly_hip, {"arch": "gfx1100"}, None)
                self.assertEqual(built, [])
                # Present: CPU build into build-omni-poly and copied to engine-poly/strata-omni
                omni_dir = root / "tools" / "omni"
                omni_dir.mkdir(parents=True)
                (omni_dir / "CMakeLists.txt").write_text("project(strata_omni)\n", encoding="utf-8")
                _quiet(setup.build_engine_poly_hip, {"arch": "gfx1100"}, None)
                self.assertEqual([t for t, _, _ in built], ["strata-omni"])
                self.assertEqual(built[0][2], root / "build-omni-poly")
                self.assertNotIn("-DSTRATA_OMNI_CUDA=ON", built[0][1])
                self.assertTrue((eng / setup.OMNI_EXE).is_file())
                meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["omni_src"], "OMNI1")
                # Rerun: skipped
                built.clear()
                _quiet(setup.build_engine_poly_hip, {"arch": "gfx1100"}, None)
                self.assertEqual(built, [])

    def test_hip_linux_missing_cpp_compiler_fails_cleanly_for_omni_only_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eng = root / setup.ENGINE_POLY_DIR
            eng.mkdir()
            (eng / setup.POLY_EXE).write_bytes(b"poly")
            (eng / "BUILD.json").write_text(
                json.dumps({"source": "local-hip", "backend": "hip", "archs": ["gfx1100"], "src": "ENG1"}),
                encoding="utf-8",
            )
            omni_dir = root / "tools" / "omni"
            omni_dir.mkdir(parents=True)
            (omni_dir / "CMakeLists.txt").write_text("project(strata_omni)\n", encoding="utf-8")
            out = io.StringIO()
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "WIN", False), \
                    mock.patch.object(setup.shutil, "which", return_value=None), \
                    mock.patch.object(setup, "cmake_build", side_effect=AssertionError("must not invoke cmake")), \
                    mock.patch.object(setup, "hip_build_archs", return_value=["gfx1100"]), \
                    mock.patch.object(setup, "source_hash",
                                      side_effect=lambda p: "OMNI1" if p == setup.OMNI_SOURCES else "ENG1"), \
                    contextlib.redirect_stdout(out):
                with self.assertRaises(SystemExit):
                    setup.build_engine_poly_hip({"arch": "gfx1100"}, None)
            self.assertIn("a C++ compiler", out.getvalue())


class MacSetupMinicpmo(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"STRATA_FEED_MODELS": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_build_omni_absent_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng_root = Path(tmp) / "engine"
            eng_root.mkdir()
            with mock.patch.object(M, "ROOT", new=eng_root), \
                    mock.patch.object(M.subprocess, "call", side_effect=AssertionError("must not invoke cmake")):
                self.assertIsNone(M.build_omni())

    def test_build_omni_present_builds_caches_and_rebuilds_on_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            eng_root = repo / "engine"
            eng_root.mkdir()
            omni_dir = repo / "terminal" / "tools" / "omni"
            omni_dir.mkdir(parents=True)
            cmake_file = omni_dir / "CMakeLists.txt"
            cmake_file.write_text("project(strata_omni)\n", encoding="utf-8")
            main_cpp = omni_dir / "main.cpp"
            main_cpp.write_text("int main(){return 0;}\n", encoding="utf-8")

            cmds = []

            def fake_call(cmd, **kw):
                cmds.append(list(cmd))
                if Path(cmd[0]).stem.lower() == "ninja":
                    out_bin = eng_root / "build-omni" / "bin" / "strata-omni"
                    out_bin.parent.mkdir(parents=True, exist_ok=True)
                    out_bin.write_bytes(b"omni-metal")
                return 0

            with mock.patch.object(M, "ROOT", new=eng_root), \
                    mock.patch.object(M.S, "ensure_build_tools"), \
                    mock.patch.object(M.S, "say"), mock.patch.object(M.S, "ok"), \
                    mock.patch.object(M.subprocess, "call", side_effect=fake_call):
                exe1 = M.build_omni()
                self.assertEqual(exe1, eng_root / "build-omni" / "bin" / "strata-omni")
                self.assertEqual(len(cmds), 2)
                self.assertTrue((eng_root / "build-omni" / "BUILD.json").is_file())

                # Unchanged sources: skipped
                cmds.clear()
                exe2 = M.build_omni()
                self.assertEqual(exe2, exe1)
                self.assertEqual(cmds, [])

                # Changed source: rebuilt
                main_cpp.write_text("int main(){return 42;}\n", encoding="utf-8")
                exe3 = M.build_omni()
                self.assertEqual(exe3, exe1)
                self.assertEqual(len(cmds), 2)

    def test_build_omni_fails_and_does_not_stamp_when_binary_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            eng_root = repo / "engine"
            eng_root.mkdir()
            omni_dir = repo / "terminal" / "tools" / "omni"
            omni_dir.mkdir(parents=True)
            (omni_dir / "CMakeLists.txt").write_text("project(strata_omni)\n", encoding="utf-8")
            with mock.patch.object(M, "ROOT", new=eng_root), \
                    mock.patch.object(M.S, "ensure_build_tools"), \
                    mock.patch.object(M.S, "say"), mock.patch.object(M.S, "ok"), \
                    mock.patch.object(M.subprocess, "call", return_value=0):
                with self.assertRaises(SystemExit):
                    M.build_omni()
            self.assertFalse((eng_root / "build-omni" / "BUILD.json").exists())

    def test_setup_mac_gguf_dir_with_only_main_gguf_leaves_gguf_dir_untouched(self):
        from contextlib import ExitStack
        fam = setup.FAMILIES["minicpmo"]
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            repo = Path(tmp)
            eng_root = repo / "engine"
            eng_root.mkdir()
            gguf_dir = repo / "user-gguf"
            gguf_dir.mkdir()
            main_file = gguf_dir / "MiniCPM-o-5_5-mix_q3gud_im.gguf"
            main_file.write_bytes(b"user-main-gguf")
            models_root = repo / "models"
            downloads = []

            def fake_dl(url, dst, what=None):
                downloads.append(url)
                p = Path(dst)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"fixture")
                setup.mark(p)

            def patch(obj, name, **kw):
                return stack.enter_context(mock.patch.object(obj, name, **kw))

            patch(M, "ROOT", new=eng_root)
            patch(setup, "_CONTROL_HOME", new=repo)
            patch(setup, "feed_models_setup")
            patch(M, "mac_configs", return_value=[])
            patch(M, "mac_info", return_value={
                "chip": "Apple M4", "ram_gb": 32.0, "macos": "26.0", "arm64": True,
                "clt": "/tools", "perf_cores": 8,
            })
            patch(setup, "data_folder", return_value=(repo / "data", []))
            patch(setup, "free_gb", return_value=500.0)
            patch(setup, "pip_install")
            patch(setup, "llama_override", return_value=None)
            patch(M, "build_engine", return_value=eng_root / "strata-poly")
            patch(M, "build_omni", return_value=None)
            patch(setup, "download", side_effect=fake_dl)
            patch(setup, "done", side_effect=lambda p: Path(p) == main_file or setup.mark_text(Path(p)) is not None)
            patch(setup, "verify_sha256")
            patch(setup, "check_shards")
            patch(setup, "run")
            patch(setup, "find_in", return_value=None)
            patch(setup, "write_setup_config")
            patch(setup, "write_run_script", return_value=repo / "run.sh")
            patch(M, "start", side_effect=AssertionError("no start"))
            for fn in ("say", "ok", "step", "warn"):
                patch(setup, fn)

            rc = M.main([
                "--family", "minicpmo", "--model", "mix_q3gud_im",
                "--gguf-dir", str(gguf_dir), "--models-dir", str(models_root),
                "--yes", "--no-start", "--vision", "no",
            ])
            self.assertEqual(rc, 0)
            # User's --gguf-dir must remain untouched
            self.assertEqual(sorted(gguf_dir.rglob("*")), [main_file])
            # All 8 omni attachments downloaded under models_root / minicpmo-mix_q3gud_im
            fallback_dir = models_root / "minicpmo-mix_q3gud_im"
            self.assertEqual(downloads, [fam["omni_hf"] + rel for rel in EXPECTED_OMNI_FILES])
            for rel in EXPECTED_OMNI_FILES:
                self.assertTrue((fallback_dir / rel).is_file(), rel)

    def test_setup_poly_downloads_omni_checks_disk_and_copies_omni_exe(self):
        from contextlib import ExitStack
        fam = setup.FAMILIES["minicpmo"]
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            repo = Path(tmp)
            eng_root = repo / "engine"
            eng_root.mkdir()
            build_dir = eng_root / "build-metal"
            build_dir.mkdir()
            poly_exe = build_dir / "strata-poly"
            poly_exe.write_bytes(b"poly")
            built_omni = eng_root / "build-omni" / "bin" / "strata-omni"
            built_omni.parent.mkdir(parents=True)
            built_omni.write_bytes(b"omni-mac")

            models_root = repo / "models"
            downloads = []
            verified = []
            warns = []

            def fake_dl(url, dst, what=None):
                downloads.append(url)
                p = Path(dst)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"fixture")
                setup.mark(p)

            def patch(obj, name, **kw):
                return stack.enter_context(mock.patch.object(obj, name, **kw))

            patch(M, "ROOT", new=eng_root)
            patch(setup, "_CONTROL_HOME", new=repo)
            patch(setup, "feed_models_setup")
            patch(M, "mac_configs", return_value=[])
            patch(M, "mac_info", return_value={
                "chip": "Apple M4", "ram_gb": 32.0, "macos": "26.0", "arm64": True,
                "clt": "/tools", "perf_cores": 8,
            })
            patch(setup, "data_folder", return_value=(repo / "data", []))
            # 18 GB free < (15.5 + 2.39 + 2.0 = 19.89 GB) triggers disk-space warning
            patch(setup, "free_gb", return_value=18.0)
            patch(setup, "pip_install")
            patch(setup, "llama_override", return_value=None)
            patch(M, "build_engine", return_value=poly_exe)
            patch(M, "build_omni", return_value=built_omni)
            patch(setup, "download", side_effect=fake_dl)
            patch(setup, "verify_sha256",
                  side_effect=lambda p, size, sha, own=False: verified.append((Path(p).name, size, sha)))
            patch(setup, "check_shards")
            patch(setup, "run")
            patch(setup, "find_in", return_value=None)
            write = patch(setup, "write_setup_config")
            patch(setup, "write_run_script", return_value=repo / "run.sh")
            patch(M, "start", side_effect=AssertionError("no start"))
            patch(setup, "warn", side_effect=lambda msg: warns.append(msg))
            for fn in ("say", "ok", "step"):
                patch(setup, fn)

            rc = M.main([
                "--family", "minicpmo", "--model", "mix_q3gud_im",
                "--models-dir", str(models_root), "--yes", "--no-start", "--vision", "no",
            ])
            self.assertEqual(rc, 0)

            # Disk check warned using omni_missing_gb
            self.assertTrue(any("are needed on the disk" in w for w in warns), warns)

            # Main GGUF + all 8 omni attachments downloaded into models_root / minicpmo-mix_q3gud_im / ...
            folder = models_root / "minicpmo-mix_q3gud_im"
            self.assertEqual(downloads, [
                fam["hf"] + "MiniCPM-o-5_5-mix_q3gud_im.gguf",
                *(fam["omni_hf"] + rel for rel in EXPECTED_OMNI_FILES),
            ])
            for rel in EXPECTED_OMNI_FILES:
                self.assertTrue((folder / rel).is_file(), rel)

            # SHA-256 verified for main GGUF + all 8 omni files
            self.assertEqual(verified, [
                ("MiniCPM-o-5_5-mix_q3gud_im.gguf", *EXPECTED_PINS["MiniCPM-o-5_5-mix_q3gud_im.gguf"]),
                *((Path(rel).name, *EXPECTED_PINS[Path(rel).name]) for rel in EXPECTED_OMNI_FILES),
            ])

            # strata-omni copied beside strata-poly (exe.parent / "strata-omni")
            copied_omni = poly_exe.parent / "strata-omni"
            self.assertTrue(copied_omni.is_file())
            self.assertEqual(copied_omni.read_bytes(), b"omni-mac")

            cfg = write.call_args.args[1]
            self.assertEqual(cfg["backend"], "metal")
            self.assertEqual(cfg["model_name"], "minicpm-o-5.5-35b-a3b-mix_q3gud_im")


if __name__ == "__main__":
    unittest.main()
