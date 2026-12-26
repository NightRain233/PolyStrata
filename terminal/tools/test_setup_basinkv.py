#!/usr/bin/env python3
"""Unit tests for opt-in BasinKV CLI & config wiring in terminal/setup.py and terminal/serve/server.py."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from serve import server  # noqa: E402


def _ns(**kwargs):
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
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


class TestBasinKvSetupAndServer(unittest.TestCase):
    def test_default_off_returns_empty(self):
        self.assertEqual(setup.poly_basinkv_args("qwen36", _ns(), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("groot", _ns(), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("inkling", _ns(), is_mac=False), [])
        self.assertEqual(server.poly_basinkv_args({}, ["--model", "x.gguf"]), [])
        self.assertEqual(server.poly_basinkv_args({"basinkv": False}, ["--model", "x.gguf"]), [])

    def test_opt_in_supported_families(self):
        for fam in ("qwen36", "qwen4", "groot", "ornith", "ornith122", "tiel", "clover", "inkling"):
            args = setup.poly_basinkv_args(
                fam,
                _ns(
                    basinkv=True,
                    basinkv_resident=4096,
                    basinkv_cap=12,
                    basinkv_index="sphere",
                    basinkv_kv_quant="wht_int4",
                    basinkv_alpha=0.25,
                    basinkv_beta=0.15,
                ),
                is_mac=False,
            )
            self.assertEqual(
                args,
                [
                    "--basinkv",
                    "--basinkv-resident", "4096",
                    "--basinkv-cap", "12",
                    "--basinkv-index", "sphere",
                    "--basinkv-kv-quant", "wht_int4",
                    "--basinkv-alpha", "0.25",
                    "--basinkv-beta", "0.15",
                ],
            )

    def test_unsupported_family_and_macos_return_empty(self):
        self.assertEqual(setup.poly_basinkv_args("gemma4", _ns(basinkv=True), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("glm", _ns(basinkv=True), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("qwen36", _ns(basinkv=True), is_mac=True), [])
        self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True), is_mac=True), [])
        self.assertEqual(setup.poly_basinkv_args("groot", _ns(basinkv=True), is_mac=True), [])
        self.assertEqual(setup.poly_basinkv_args("inkling", _ns(basinkv=True), is_mac=True), [])

    def test_uma_igpu_skips_basinkv(self):
        for arch in ("gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1151:sramecc-:xnack-"):
            gpu = {"arch": arch, "archs": [arch], "vendor": "amd"}
            self.assertTrue(setup.is_uma_igpu(gpu))
            self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True), is_mac=False, gpu=gpu), [])
            self.assertEqual(setup.poly_basinkv_args("qwen36", _ns(basinkv=True), is_mac=False, gpu=gpu), [])
            self.assertEqual(setup.poly_basinkv_args("inkling", _ns(basinkv=True), is_mac=False, gpu=gpu), [])
        # Generic UMA device flag (e.g. GB10 / Strix Halo) also skips BasinKV
        uma_gpu = {"arch": "sm_121", "vendor": "nvidia", "uma": True}
        self.assertTrue(setup.is_uma_igpu(uma_gpu))
        self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True), is_mac=False, gpu=uma_gpu), [])
        # Discrete AMD dGPUs still allow opt-in --basinkv
        for arch in ("gfx1100", "gfx1101", "gfx1201", "gfx1201:sramecc-:xnack-"):
            dgpu = {"arch": arch, "archs": [arch], "vendor": "amd"}
            self.assertFalse(setup.is_uma_igpu(dgpu))
            self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True), is_mac=False, gpu=dgpu), ["--basinkv"])

    def test_setup_validation_errors(self):
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_resident=100), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_cap=0), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_cap=65), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_index="bad"), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_kv_quant="fp4"), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_alpha=1.5), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_beta=-0.1), is_mac=False)

    def test_server_config_passthrough_and_dedup(self):
        cfg = {
            "basinkv": True,
            "basinkv_resident": 2048,
            "basinkv_cap": 8,
            "basinkv_index": "quest",
            "basinkv_kv_quant": "int8",
            "basinkv_alpha": 0.25,
            "basinkv_beta": 0.1,
        }
        out = server.poly_basinkv_args(cfg, ["--model", "qwen36.gguf"])
        self.assertEqual(
            out,
            [
                "--basinkv",
                "--basinkv-resident", "2048",
                "--basinkv-cap", "8",
                "--basinkv-index", "quest",
                "--basinkv-kv-quant", "int8",
                "--basinkv-alpha", "0.25",
                "--basinkv-beta", "0.1",
            ],
        )
        # Does not duplicate flags already present in args
        existing = ["--basinkv", "--basinkv-resident", "4096"]
        out2 = server.poly_basinkv_args(cfg, existing)
        self.assertNotIn("--basinkv", out2)
        self.assertNotIn("--basinkv-resident", out2)
        self.assertIn("--basinkv-cap", out2)

    def test_new_basinkv_flags_valid_values_and_forwarding(self):
        cuda_gpu = {"arch": 89, "vendor": "nvidia", "vram_gb": 24.0}
        for fam in ("qwen4", "qwen4-gsq", "qwen4-gsq-swift"):
            args = setup.poly_basinkv_args(
                fam,
                _ns(
                    basinkv=True,
                    basinkv_resident=2048,
                    basinkv_cap=8,
                    basinkv_index="sphere",
                    basinkv_kv_quant="wht_int4",
                    basinkv_hot_quant="q8_0",
                    basinkv_qsa=True,
                    basinkv_pool_mib=384,
                    basinkv_alpha=0.25,
                    basinkv_beta=0.1,
                ),
                is_mac=False,
                gpu=cuda_gpu,
            )
            self.assertEqual(
                args,
                [
                    "--basinkv",
                    "--basinkv-resident", "2048",
                    "--basinkv-cap", "8",
                    "--basinkv-index", "sphere",
                    "--basinkv-kv-quant", "wht_int4",
                    "--basinkv-hot-quant", "q8_0",
                    "--basinkv-qsa",
                    "--basinkv-pool-mib", "384",
                    "--basinkv-alpha", "0.25",
                    "--basinkv-beta", "0.1",
                ],
            )
        # Pool value normalization: auto, off, none, 0, leading zeros
        for raw, want in (("auto", "auto"), ("AUTO", "auto"), ("off", "0"), ("none", "0"), ("0", "0"), ("00", "0"), (0, "0"), ("512", "512")):
            args = setup.poly_basinkv_args(
                "qwen4",
                _ns(basinkv=True, basinkv_hot_quant="fp16", basinkv_pool_mib=raw),
                is_mac=False,
                gpu=cuda_gpu,
            )
            self.assertEqual(args, ["--basinkv", "--basinkv-hot-quant", "fp16", "--basinkv-pool-mib", want])
        # Pool disabled ("0"/"off") is allowed on inkling and AMD HIP dGPU
        amd_dgpu = {"arch": "gfx1201", "archs": ["gfx1201"], "vendor": "amd"}
        self.assertEqual(
            setup.poly_basinkv_args("inkling", _ns(basinkv=True, basinkv_hot_quant="fp16", basinkv_pool_mib="off"), is_mac=False, gpu=cuda_gpu),
            ["--basinkv", "--basinkv-hot-quant", "fp16", "--basinkv-pool-mib", "0"],
        )
        self.assertEqual(
            setup.poly_basinkv_args("qwen4", _ns(basinkv=True, basinkv_pool_mib="0"), is_mac=False, gpu=amd_dgpu, hip=True),
            ["--basinkv", "--basinkv-pool-mib", "0"],
        )

    def test_new_basinkv_flags_validation_errors(self):
        cuda_gpu = {"arch": 89, "vendor": "nvidia", "vram_gb": 24.0}
        amd_dgpu = {"arch": "gfx1201", "archs": ["gfx1201"], "vendor": "amd"}
        # Invalid --basinkv-hot-quant and inkling restriction
        for bad_hot in ("int8", "nvfp4", "", 8):
            with self.assertRaises(ValueError):
                setup.poly_basinkv_args("qwen4", _ns(basinkv=True, basinkv_hot_quant=bad_hot), is_mac=False, gpu=cuda_gpu)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("inkling", _ns(basinkv=True, basinkv_hot_quant="q8_0"), is_mac=False, gpu=cuda_gpu)
        # --basinkv-qsa rejected on non-Qwen4 families
        for fam in ("qwen36", "groot", "ornith", "ornith122", "tiel", "clover", "inkling"):
            with self.assertRaises(ValueError):
                setup.poly_basinkv_args(fam, _ns(basinkv=True, basinkv_qsa=True), is_mac=False, gpu=cuda_gpu)
        # Invalid --basinkv-pool-mib values
        for bad_pool in (-1, -5, "12x", "", True, False, 1.5, "1000000000000", 1_000_000_000_000, "-1"):
            with self.assertRaises(ValueError):
                setup.poly_basinkv_args("qwen4", _ns(basinkv=True, basinkv_pool_mib=bad_pool), is_mac=False, gpu=cuda_gpu)
        # Active pool rejected on inkling and on AMD HIP dGPU
        for active_pool in (384, "384", "auto"):
            with self.assertRaises(ValueError):
                setup.poly_basinkv_args("inkling", _ns(basinkv=True, basinkv_pool_mib=active_pool), is_mac=False, gpu=cuda_gpu)
            with self.assertRaises(ValueError):
                setup.poly_basinkv_args("qwen4", _ns(basinkv=True, basinkv_pool_mib=active_pool), is_mac=False, gpu=amd_dgpu, hip=True)
            with self.assertRaises(ValueError):
                setup.poly_basinkv_args("qwen4", _ns(basinkv=True, basinkv_pool_mib=active_pool), is_mac=False, gpu=amd_dgpu, hip=False)

    def test_macos_metal_qsa_gating_and_non_mac_uma_skip(self):
        apple_m4 = {"vendor": "apple", "uma": True, "name": "Apple M4", "unified_gb": 16.0}
        # Non-Qwen4 and plain --basinkv without --basinkv-qsa return [] on macOS
        self.assertEqual(setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_qsa=True), is_mac=True, gpu=apple_m4), [])
        self.assertEqual(setup.poly_basinkv_args("inkling", _ns(basinkv=True, basinkv_qsa=True), is_mac=True, gpu=apple_m4), [])
        self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True, basinkv_qsa=False), is_mac=True, gpu=apple_m4), [])
        # Qwen4 families with --basinkv --basinkv-qsa succeed on Apple Silicon Metal even when gpu has uma=True
        for fam in ("qwen4", "qwen4-gsq", "qwen4-gsq-swift"):
            out = setup.poly_basinkv_args(
                fam,
                _ns(
                    basinkv=True,
                    basinkv_index="sphere",
                    basinkv_kv_quant="wht_int4",
                    basinkv_hot_quant="q8_0",
                    basinkv_qsa=True,
                    basinkv_pool_mib=384,
                ),
                is_mac=True,
                gpu=apple_m4,
            )
            self.assertEqual(
                out,
                [
                    "--basinkv",
                    "--basinkv-index", "sphere",
                    "--basinkv-kv-quant", "wht_int4",
                    "--basinkv-hot-quant", "q8_0",
                    "--basinkv-qsa",
                    "--basinkv-pool-mib", "384",
                ],
            )
        # Non-Mac UMA iGPUs still return [] even with basinkv_qsa=True
        for uma_gpu in (
            {"arch": "gfx1151", "archs": ["gfx1151"], "vendor": "amd", "uma": True},
            {"arch": "sm_121", "vendor": "nvidia", "uma": True},
        ):
            self.assertEqual(
                setup.poly_basinkv_args("qwen4", _ns(basinkv=True, basinkv_qsa=True), is_mac=False, gpu=uma_gpu),
                [],
            )

    def test_server_new_basinkv_keys_dedup_validation_and_idempotency(self):
        cfg = {
            "basinkv": True,
            "basinkv_index": "sphere",
            "basinkv_kv_quant": "wht_int4",
            "basinkv_hot_quant": "Q8_0",
            "basinkv_qsa": True,
            "basinkv_pool_mib": 384,
        }
        base = ["--model", "qwen4.gguf"]
        out = server.poly_basinkv_args(cfg, base)
        self.assertEqual(
            out,
            [
                "--basinkv",
                "--basinkv-index", "sphere",
                "--basinkv-kv-quant", "wht_int4",
                "--basinkv-hot-quant", "q8_0",
                "--basinkv-qsa",
                "--basinkv-pool-mib", "384",
            ],
        )
        # Strictly idempotent on repeated invocation
        self.assertEqual(server.poly_basinkv_args(cfg, base + out), [])

        # basinkv_qsa False does not emit --basinkv-qsa; pool variants (auto, 0, off)
        for pool_in, pool_out in (("auto", "auto"), (0, "0"), ("off", "0"), ("none", "0"), ("0384", "384")):
            out_p = server.poly_basinkv_args(
                {"basinkv": True, "basinkv_qsa": False, "basinkv_pool_mib": pool_in},
                base,
            )
            self.assertEqual(out_p, ["--basinkv", "--basinkv-pool-mib", pool_out])
            self.assertEqual(server.poly_basinkv_args({"basinkv": True, "basinkv_qsa": False, "basinkv_pool_mib": pool_in}, base + out_p), [])

        # Invalid/wrong-type JSON values are safely ignored
        bad_cfg = {
            "basinkv": True,
            "basinkv_hot_quant": "bad",
            "basinkv_qsa": "yes",
            "basinkv_pool_mib": -5,
        }
        self.assertEqual(server.poly_basinkv_args(bad_cfg, base), ["--basinkv"])
        for bad_pool in (True, False, 1.5, "", "12x", "1000000000000"):
            self.assertEqual(server.poly_basinkv_args({"basinkv": True, "basinkv_pool_mib": bad_pool}, base), ["--basinkv"])

        # Dedup against --flag, --flag=val, --kv-sparse, and --basinkv-paged
        existing = [
            "--kv-sparse",
            "--basinkv-index=quest",
            "--basinkv-hot-quant=fp16",
            "--basinkv-qsa",
            "--basinkv-paged",
        ]
        out_dedup = server.poly_basinkv_args(cfg, existing)
        self.assertEqual(out_dedup, ["--basinkv-kv-quant", "wht_int4"])
        self.assertEqual(server.poly_basinkv_args(cfg, existing + out_dedup), [])

        existing_eq = ["--basinkv", "--basinkv-pool-mib=512"]
        out_eq = server.poly_basinkv_args({"basinkv": True, "basinkv_pool_mib": 384}, existing_eq)
        self.assertEqual(out_eq, [])

    def test_choices_from_config_and_poly_saved_basinkv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Round-trip from args (including --basinkv-paged and --kv-sparse)
            p_args = t / "strata-qwen4-gsq-iq3_xxs.json"
            p_args.write_text(json.dumps({
                "args": [
                    "--max-context", "65536",
                    "--basinkv",
                    "--basinkv-resident", "2048",
                    "--basinkv-cap", "8",
                    "--basinkv-index", "sphere",
                    "--basinkv-kv-quant", "wht_int4",
                    "--basinkv-hot-quant", "q8_0",
                    "--basinkv-qsa",
                    "--basinkv-pool-mib", "384",
                    "--basinkv-alpha", "0.25",
                    "--basinkv-beta", "0.15",
                ],
            }), encoding="utf-8")
            saved = setup.poly_saved_basinkv([p_args])
            self.assertEqual(saved, {
                "basinkv": True,
                "basinkv_resident": 2048,
                "basinkv_cap": 8,
                "basinkv_index": "sphere",
                "basinkv_kv_quant": "wht_int4",
                "basinkv_hot_quant": "q8_0",
                "basinkv_qsa": True,
                "basinkv_pool_mib": "384",
                "basinkv_alpha": 0.25,
                "basinkv_beta": 0.15,
            })
            ch = setup.choices_from_config(p_args)
            for k, v in saved.items():
                self.assertEqual(ch[k], v, k)

            # Round-trip from top-level JSON keys (and args take precedence when both exist)
            p_top = t / "strata-qwen4-ud-q3_k_xl.json"
            p_top.write_text(json.dumps({
                "args": ["--max-context", "32768"],
                "basinkv": True,
                "basinkv_index": "sphere",
                "basinkv_kv_quant": "wht_int4",
                "basinkv_hot_quant": "q8_0",
                "basinkv_qsa": True,
                "basinkv_pool_mib": 384,
            }), encoding="utf-8")
            saved_top = setup.poly_saved_basinkv([p_top])
            self.assertTrue(saved_top["basinkv"])
            self.assertTrue(saved_top["basinkv_qsa"])
            self.assertEqual(saved_top["basinkv_hot_quant"], "q8_0")
            self.assertEqual(saved_top["basinkv_pool_mib"], "384")
            ch_top = setup.choices_from_config(p_top)
            self.assertTrue(ch_top["basinkv"])
            self.assertTrue(ch_top["basinkv_qsa"])
            self.assertEqual(ch_top["basinkv_pool_mib"], "384")

            # Aliases --kv-sparse and --basinkv-paged, and args overriding top-level keys
            p_alias = t / "strata-qwen36-ud-q4_k_xl.json"
            p_alias.write_text(json.dumps({
                "args": ["--max-context", "65536", "--kv-sparse", "--basinkv-paged", "--basinkv-hot-quant", "q8_0"],
                "basinkv": True,
                "basinkv_hot_quant": "fp16",
                "basinkv_pool_mib": 256,
            }), encoding="utf-8")
            saved_alias = setup.poly_saved_basinkv([p_alias])
            self.assertTrue(saved_alias["basinkv"])
            self.assertEqual(saved_alias["basinkv_pool_mib"], "auto")
            self.assertEqual(saved_alias["basinkv_hot_quant"], "q8_0")
            ch_alias = setup.choices_from_config(p_alias)
            self.assertTrue(ch_alias["basinkv"])
            self.assertEqual(ch_alias["basinkv_pool_mib"], "auto")
            self.assertEqual(ch_alias["basinkv_hot_quant"], "q8_0")

            # Disabled config returns {} and defaults in choices_from_config
            p_off = t / "strata-qwen4-ud-q4_k_xl.json"
            p_off.write_text(json.dumps({"args": ["--max-context", "65536"]}), encoding="utf-8")
            self.assertEqual(setup.poly_saved_basinkv([p_off]), {})
            ch_off = setup.choices_from_config(p_off)
            self.assertFalse(ch_off["basinkv"])
            self.assertFalse(ch_off["basinkv_qsa"])
            self.assertIsNone(ch_off["basinkv_pool_mib"])

    def test_write_setup_config_preserves_hand_edited_basinkv_for_setup_mac(self):
        """Global SETUP_CHOICE_FLAGS does not strip --basinkv*, so setup_mac.py calling write_setup_config
        without _reconcile_basinkv_carried still preserves Mac users' hand-edited BasinKV-QSA flags."""
        for flag in setup.BASINKV_CLI_FLAGS:
            self.assertNotIn(flag, setup.SETUP_CHOICE_FLAGS)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "strata-qwen4-gsq-iq3_xxs.json"
            base = ["--model", "m.gguf", "--max-context", "65536"]
            hand = ["--basinkv", "--basinkv-qsa", "--basinkv-pool-mib", "384"]
            cfg_path.write_text(json.dumps({
                "exe": "/opt/strata-poly",
                "args": base + hand,
                "args_written": base,
            }), encoding="utf-8")
            fresh = {"exe": "/opt/strata-poly", "args": list(base)}
            with contextlib.redirect_stdout(io.StringIO()):
                setup.write_setup_config(cfg_path, fresh)
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["args"], base + hand)
            self.assertEqual(saved.get("user_args"), hand)

    def test_poly_setup_fails_fast_in_step2_on_invalid_basinkv_qsa_before_download(self):
        """poly_setup with --basinkv --basinkv-qsa on qwen36 fails in Step 2 before any download
        and does not emit a contradictory 'not used with' warning first."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gpu = {"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch": 89, "driver": "580.0", "count": 1}
            q36_model = next(iter(setup.family_models("qwen36")))
            a = argparse.Namespace(
                family="qwen36", model=q36_model, check=False, yes=True, vision="no",
                models_dir=str(t / "models"), gguf_dir=None, context=32768, rope_scaling=None,
                rope_scale=None, kv=None, kv_streaming="auto", resident_budget_gib=None,
                low_ram="auto", vram_reserve_mib=None, host=None, api_key=None, browser=None,
                no_start=True, data_dir=str(t / "data"), gpu=None, build=False, drafter=None,
                mtp=None, no_draft=False, max_compatibility=False, _custom_gguf_shards=None,
                warm_start=None, vision_tokens=None, parallel=None, layer_split=None,
                draft_vocab=None, calibrate=False, experimental_speed_projection="off",
                inkling_small_card=None,
                basinkv=True, basinkv_resident=None, basinkv_cap=None, basinkv_index=None,
                basinkv_kv_quant=None, basinkv_hot_quant=None, basinkv_qsa=True,
                basinkv_pool_mib=None, basinkv_alpha=None, basinkv_beta=None,
            )
            dl_mock = mock.Mock(side_effect=AssertionError("download must not be called"))
            pip_mock = mock.Mock(side_effect=AssertionError("pip_install must not be called"))
            out = io.StringIO()
            with mock.patch.object(setup.sys, "platform", "linux"), \
                    mock.patch.multiple(setup, ROOT=t, home=lambda: t, free_gb=lambda p: 500.0,
                                        pip_install=pip_mock, download=dl_mock), \
                    contextlib.redirect_stdout(out), \
                    self.assertRaises(SystemExit) as cm:
                setup.poly_setup(a, "qwen36", gpu, False, 13, [], 64.0, t / "data", [], 8080, None)
            self.assertNotEqual(cm.exception.code, 0)
            dl_mock.assert_not_called()
            pip_mock.assert_not_called()
            text = out.getvalue()
            self.assertIn("--basinkv-qsa is supported only for Qwen4 families", text)
            self.assertNotIn("not used with", text)


if __name__ == "__main__":
    unittest.main()
