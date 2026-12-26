"""Tests for model-quant Decision Mode calibration registry and calibrate_decision.py."""
import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = TERMINAL_DIR / "tools"
for _p in (str(TERMINAL_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate_decision as cal_cli  # noqa: E402
from serve import decision_calibration as dcal  # noqa: E402


class CalibrationRegistryTests(unittest.TestCase):
    def test_shipped_qwen4_iq3s_default_and_cold_q2(self):
        gguf = r"C:\Users\ASUS\.simplexai\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
        p_def = dcal.resolve_calibration("qwen4-35b-a3b-gsq-rco-iq3_s", ["--model", gguf])
        self.assertIsNotNone(p_def)
        self.assertTrue(p_def.calibrated)
        self.assertEqual(p_def.variant, "default")
        self.assertAlmostEqual(p_def.temperature, 1.1313)
        self.assertFalse(p_def.fast.balanced)
        self.assertEqual(p_def.fast.adaptive_margin, 0.0)
        self.assertTrue(p_def.standard.balanced)
        self.assertEqual(p_def.standard.adaptive_margin, 3.5)

        p_q2 = dcal.resolve_calibration("qwen4-35b-a3b-gsq-rco-iq3_s", ["--model", gguf, "--cold-q2-lut"])
        self.assertIsNotNone(p_q2)
        self.assertEqual(p_q2.variant, "cold_q2")
        self.assertAlmostEqual(p_q2.temperature, 1.1129)
        self.assertEqual(p_q2.standard.adaptive_margin, 4.5)

    def test_rejects_uncalibrated_quant_even_with_aliased_model_id(self):
        # Different quant GGUFs MUST NOT inherit IQ3_S's calibrated entry via a reused alias.
        for other_gguf in (
            "/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "/models/Qwen4-35B-A3B-Q2_0-00001-of-00002.gguf",
            "/models/Gemma-4-26B-A4B-Q3_K_M.gguf",
        ):
            self.assertIsNone(
                dcal.resolve_calibration("qwen4-35b-a3b-gsq-rco-iq3_s", ["--model", other_gguf]),
                f"unexpected calibration match for {other_gguf}",
            )
        self.assertIsNone(dcal.resolve_calibration("unknown-model", []))

    def test_rejects_missing_runtime_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "cal.json"
            reg.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "prompt_format": "num_bracket_en",
                        "entries": {
                            "demo-q4": {
                                "match": {"model_ids": ["demo-q4"], "gguf_globs": ["Demo-Q4*.gguf"]},
                                "variants": {
                                    "default": {
                                        "temperature": 1.1,
                                        "fast": {"balanced": False, "adaptive_margin": 0.0, "threshold": 0.85},
                                        "standard": {"balanced": True, "adaptive_margin": 3.0, "threshold": 0.85},
                                    }
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(dcal.resolve_calibration("demo-q4", ["--model", "Demo-Q4.gguf"], path=reg))
            self.assertIsNone(
                dcal.resolve_calibration("demo-q4", ["--model", "Demo-Q4.gguf", "--cold-q2-lut"], path=reg)
            )

    def test_gguf_sha256_verification_and_stat_cache_invalidation(self):
        good_bytes = b"calibrated-gguf-content-v1"
        bad_bytes = b"tampered-gguf-content-with-different-length"
        good_sha = hashlib.sha256(good_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gguf = tmp_dir / "Demo-SHA-Q4.gguf"
            gguf.write_bytes(good_bytes)
            reg = tmp_dir / "cal.json"
            reg.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "prompt_format": "num_bracket_en",
                        "entries": {
                            "demo-sha": {
                                "match": {
                                    "model_ids": ["demo-sha"],
                                    "gguf_globs": ["Demo-SHA*.gguf"],
                                    "gguf_sha256": [good_sha.upper()],
                                },
                                "variants": {
                                    "default": {
                                        "temperature": 1.25,
                                        "fast": {"balanced": False, "adaptive_margin": 0.0, "threshold": 0.85},
                                        "standard": {"balanced": True, "adaptive_margin": 3.0, "threshold": 0.85},
                                    }
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(dcal.extract_model_path(["--model", str(gguf)]), str(gguf))
            self.assertEqual(dcal.extract_model_path([f"--model={gguf}"]), str(gguf))
            self.assertEqual(dcal.extract_model_path(["--native", str(gguf)]), str(gguf))

            # 1) Real GGUF with matching filename + matching SHA-256 resolves cleanly.
            with dcal._SHA256_LOCK:
                dcal._SHA256_CACHE.clear()
            resolved = dcal.resolve_calibration("demo-sha", ["--model", str(gguf)], path=reg)
            self.assertIsNotNone(resolved)
            self.assertAlmostEqual(resolved.temperature, 1.25)

            # Second lookup on unchanged file hits the (realpath, size, mtime_ns) cache without re-hashing.
            with mock.patch("serve.decision_calibration.hashlib.sha256", side_effect=AssertionError("should use cache")):
                cached_res = dcal.resolve_calibration("demo-sha", ["--model", str(gguf)], path=reg)
            self.assertIsNotNone(cached_res)
            self.assertAlmostEqual(cached_res.temperature, 1.25)

            # 2) Replacing file content (size/mtime change) invalidates cache and fails closed (returns None).
            st_before = gguf.stat()
            gguf.write_bytes(bad_bytes)
            os.utime(gguf, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 1_000_000))
            self.assertIsNone(dcal.resolve_calibration("demo-sha", ["--model", str(gguf)], path=reg))

            # 3) Restoring valid content with updated mtime invalidates cache again and resolves.
            st_mid = gguf.stat()
            gguf.write_bytes(good_bytes)
            os.utime(gguf, ns=(st_mid.st_atime_ns, st_mid.st_mtime_ns + 1_000_000))
            restored = dcal.resolve_calibration("demo-sha", ["--model", str(gguf)], path=reg)
            self.assertIsNotNone(restored)
            self.assertAlmostEqual(restored.temperature, 1.25)

            # Non-existent synthetic path keeps existing filename-glob match behavior.
            synthetic = dcal.resolve_calibration("demo-sha", ["--model", "Demo-SHA-Synthetic.gguf"], path=reg)
            self.assertIsNotNone(synthetic)

    def test_relative_model_path_resolved_against_cwd_and_service_spawn_cwd(self):
        from serve import decision as decision_api
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service
        from serve.test_server import MockEngine

        good_bytes = b"relative-calibrated-gguf"
        bad_bytes = b"relative-tampered-gguf"
        good_sha = hashlib.sha256(good_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "models"
            model_dir.mkdir()
            gguf = model_dir / "Demo-Rel-Q4.gguf"
            gguf.write_bytes(good_bytes)
            reg = Path(tmp) / "cal.json"
            reg.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "prompt_format": "num_bracket_en",
                        "entries": {
                            "demo-rel": {
                                "match": {
                                    "model_ids": ["demo-rel"],
                                    "gguf_globs": ["Demo-Rel*.gguf"],
                                    "gguf_sha256": [good_sha],
                                },
                                "variants": {
                                    "default": {
                                        "temperature": 1.15,
                                        "fast": {"balanced": False, "adaptive_margin": 0.0, "threshold": 0.85},
                                        "standard": {"balanced": True, "adaptive_margin": 3.0, "threshold": 0.85},
                                    }
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            with dcal._SHA256_LOCK:
                dcal._SHA256_CACHE.clear()
            ok = dcal.resolve_calibration("demo-rel", ["--model", "Demo-Rel-Q4.gguf"], path=reg, cwd=model_dir)
            self.assertIsNotNone(ok)
            self.assertAlmostEqual(ok.temperature, 1.15)

            # Service.decision_calibration() forwards engine.spawn[2] as cwd.
            tok = ByteTokenizer()
            eng = MockEngine(tok, "</think>\n\nok")
            eng.spawn = ("strata-poly", ["--model", "Demo-Rel-Q4.gguf"], str(model_dir), None, None, False, None)
            svc = Service(eng, tok, ChatTemplate(TERMINAL_DIR / "serve/chat_template.jinja"), model_name="demo-rel")
            with mock.patch.dict(os.environ, {"STRATA_DECISION_CALIBRATION": str(reg)}):
                self.assertEqual(svc._decision_engine_cwd(), str(model_dir))
                prof = svc.decision_calibration()
                self.assertAlmostEqual(prof.temperature, 1.15)

                # Tampering with the file under engine.spawn[2] fails closed (raises DecisionError).
                st_before = gguf.stat()
                gguf.write_bytes(bad_bytes)
                os.utime(gguf, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 1_000_000))
                self.assertIsNone(
                    dcal.resolve_calibration("demo-rel", ["--model", "Demo-Rel-Q4.gguf"], path=reg, cwd=model_dir)
                )
                with self.assertRaises(decision_api.DecisionError):
                    svc.decision_calibration()

            # Non-tuple or short/non-path spawn[2] safely yields None.
            for bad_spawn in (None, ("exe", ["--model", "x.gguf"]), ("exe", [], None), ("exe", [], ""), ("exe", [], 123)):
                eng.spawn = bad_spawn
                self.assertIsNone(svc._decision_engine_cwd())

    def test_file_sha256_single_flight_dedup_and_error_recovery(self):
        data = b"single-flight-gguf-payload"
        expected = hashlib.sha256(data).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "sf.gguf"
            gguf.write_bytes(data)

            # 1) N concurrent cold lookups compute SHA-256 exactly ONCE.
            with dcal._SHA256_LOCK:
                dcal._SHA256_CACHE.clear()
                dcal._SHA256_INFLIGHT.clear()

            n_threads = 6
            entered = threading.Event()
            release = threading.Event()
            hash_calls = 0
            call_mu = threading.Lock()
            real_sha256 = hashlib.sha256

            def slow_sha256(*args, **kwargs):
                nonlocal hash_calls
                with call_mu:
                    hash_calls += 1
                entered.set()
                release.wait(timeout=5.0)
                return real_sha256(*args, **kwargs)

            results: list[str] = []
            errors: list[Exception] = []

            def worker():
                try:
                    results.append(dcal._file_sha256(gguf))
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            with mock.patch("serve.decision_calibration.hashlib.sha256", side_effect=slow_sha256):
                threads = [threading.Thread(target=worker) for _ in range(n_threads)]
                for t in threads:
                    t.start()
                self.assertTrue(entered.wait(timeout=5.0))
                # Wait until all other threads are blocked on single-flight before releasing leader.
                deadline = threading.Event()
                while len(results) == 0 and len(errors) == 0:
                    if sum(1 for t in threads if t.is_alive()) == n_threads:
                        break
                    deadline.wait(0.005)
                threading.Event().wait(0.05)
                release.set()
                for t in threads:
                    t.join(timeout=5.0)

            self.assertEqual(errors, [])
            self.assertEqual(results, [expected] * n_threads)
            self.assertEqual(hash_calls, 1)
            with dcal._SHA256_LOCK:
                self.assertEqual(dcal._SHA256_INFLIGHT, {})

            # 2) If leader raises an exception, waiters unblock (no deadlock) and recover on retry.
            with dcal._SHA256_LOCK:
                dcal._SHA256_CACHE.clear()
                dcal._SHA256_INFLIGHT.clear()

            fail_entered = threading.Event()
            fail_release = threading.Event()
            attempt = 0

            def flaky_sha256(*args, **kwargs):
                nonlocal attempt
                with call_mu:
                    attempt += 1
                    cur = attempt
                if cur == 1:
                    fail_entered.set()
                    fail_release.wait(timeout=5.0)
                    raise OSError("transient read failure")
                return real_sha256(*args, **kwargs)

            results2: list[str] = []
            errors2: list[Exception] = []

            def worker2():
                try:
                    results2.append(dcal._file_sha256(gguf))
                except Exception as exc:  # noqa: BLE001
                    errors2.append(exc)

            with mock.patch("serve.decision_calibration.hashlib.sha256", side_effect=flaky_sha256):
                t1 = threading.Thread(target=worker2)
                t2 = threading.Thread(target=worker2)
                t1.start()
                self.assertTrue(fail_entered.wait(timeout=5.0))
                t2.start()
                threading.Event().wait(0.05)
                fail_release.set()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)

            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertEqual(len(errors2), 1)
            self.assertIsInstance(errors2[0], OSError)
            self.assertEqual(results2, [expected])
            self.assertEqual(attempt, 2)
            with dcal._SHA256_LOCK:
                self.assertEqual(dcal._SHA256_INFLIGHT, {})


class CalibrationFitTests(unittest.TestCase):
    def test_fit_from_rows_and_write_registry_roundtrip(self):
        screens = cal_cli.build_screens()
        self.assertEqual(len(screens), 16)
        self.assertEqual(sum(len(t) for _, sp, _, t in screens if sp == "dev"), 50)
        self.assertEqual(sum(len(t) for _, sp, _, t in screens if sp == "holdout"), 48)

        # Build clean synthetic trials covering all 16 pages (50 dev + 48 holdout)
        rows = []
        for idx, split, screen, tasks in screens:
            opts = list(screen.options().keys())
            for q_idx, (goal, exp) in enumerate(tasks):
                gold = exp if isinstance(exp, str) else f"t{exp}"
                # Include a few overconfident errors on Dev so optimal NLL temperature T > 1.0
                logits_f = {k: (8.0 if k == gold else 2.0) for k in opts}
                logits_r = {k: (8.5 if k == gold else 2.0) for k in opts}
                if q_idx == 2:
                    # Borderline sample corrected by reverse pass
                    other = next(k for k in opts if k != gold)
                    logits_f[other] = 7.2
                elif split == "dev" and idx in (0, 3, 6) and q_idx == 4:
                    other = next(k for k in opts if k != gold)
                    logits_f[other] = 10.0
                    logits_f[gold] = 5.0
                rows.append(
                    {
                        "id": f"P{idx:02d}-Q{q_idx:02d}",
                        "split": split,
                        "page": idx,
                        "app": screen.app,
                        "goal": goal,
                        "gold": gold,
                        "warm_fwd": {"logits": logits_f, "margin_logit": cal_cli.lmargin(logits_f), "ms": 150.0},
                        "cold_fwd": {"logits": logits_f, "margin_logit": cal_cli.lmargin(logits_f), "ms": 600.0},
                        "warm_rev": {"logits": logits_r, "margin_logit": cal_cli.lmargin(logits_r), "ms": 150.0},
                        "warm_postchat": {"logits": logits_f, "margin_logit": cal_cli.lmargin(logits_f), "ms": 150.0},
                    }
                )

        summary = cal_cli.fit_from_rows(rows, "demo-q4")
        self.assertGreater(summary["temperature"], 0.25)
        self.assertIn(summary["standard_adaptive_margin"], cal_cli.TAU_GRID)
        self.assertEqual(summary["standard"]["holdout"]["n"], 48)
        self.assertEqual(summary["standard"]["holdout"]["at450_ok"], 48)
        self.assertEqual(summary["standard"]["all_wc_gated_flips"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "ax_trials.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
            )
            reg_path = Path(tmp) / "reg.json"
            ns = type(
                "NS",
                (),
                {
                    "input": run_dir,
                    "model_id": "demo-q4",
                    "model_family": "demo",
                    "quantization": "Q4_K_M",
                    "variant": "default",
                    "threshold": 0.85,
                    "gguf_glob": ["Demo-Q4_K_M*.gguf"],
                    "gguf_sha256": [],
                    "hardware": "unit-test",
                    "engine_commit": "test",
                    "write_registry": reg_path,
                },
            )()
            cal_cli.cmd_fit(ns)
            resolved = dcal.resolve_calibration("demo-q4", ["--model", "Demo-Q4_K_M.gguf"], path=reg_path)
            self.assertIsNotNone(resolved)
            self.assertAlmostEqual(resolved.temperature, summary["temperature"])
            self.assertEqual(resolved.standard.adaptive_margin, summary["standard_adaptive_margin"])


if __name__ == "__main__":
    unittest.main()
