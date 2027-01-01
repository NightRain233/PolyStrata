"""Comprehensive unit tests for `serve.autotune` (Auto-Tuner v2).

Covers:
- Mac Apple Silicon, Linux 4x RTX PRO 6000 (Busy-GPU/Dogfood Guard), and Windows RTX 5060 8G WDDM probes
- `--ram-limit-mb` 16 GB & `--vram-limit-mb` 8 GB software simulation & tier/candidate adaptation
- Zero-arg installed config discovery (`discover_installed_config`) & companion DFlash2/MTP/PLE discovery
- Hardware+model+driver+vram_limit fingerprint invalidation
- Dual-track planner (`lossless`, `balanced`, `max-speed`) + `--help` flag filtering
- Stage 1.5 joint synergy synthesis (`synthesize_joint_candidates`) without grid explosion
- Quality gate (`evaluate_output_quality`): exact T=0, coherent KV quant, garble/loop/low-overlap rejection
- OOM protection & automatic VRAM-degrade safe fallback
- Zero-zombie timeout process tree kill
- Ambient interference & thermal throttling detection + automatic dirty-retry
- Independent Verification Gate rollback per track (`best_lossless` & `best_max_speed`)
- Atomic `~/.polystrata/autotune_profiles.json` store, track selection, stale sidecar path guard
- Default-on `server.py --profile auto` (0-ms fast-path when store missing, auto-apply on match, `--profile off`)
- `setup.py` `--autotune` / `--no-autotune` integration hook
- External `--workload <path>` plugin hook and CLI `--probe-only --dry-run --json`
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TERMINAL = Path(__file__).resolve().parent.parent
if str(_TERMINAL) not in sys.path:
    sys.path.insert(0, str(_TERMINAL))

from serve.autotune.cli import run_tune_cli
from serve.autotune.planner import (
    Candidate,
    candidate_dedup_key,
    plan_candidates,
    synthesize_joint_candidates,
)
from serve.autotune.probe import (
    AmbientMonitor,
    AmbientSummary,
    HardwareProbe,
    hardware_fingerprint,
    probe_hardware,
)
from serve.autotune.runner import (
    EngineRunner,
    RunMetrics,
    _extract_json_object,
    _run_external_workload,
    _run_subprocess,
    evaluate_output_quality,
)
from serve.autotune.search import compute_composite_score, run_search
from serve.autotune.store import (
    SCHEMA_VERSION,
    ProfileStore,
    apply_profile_to_config,
    discover_companion_assets,
    discover_installed_config,
    effective_profile_env,
    merge_cli_args,
    resolve_config_paths,
    select_profile_track,
)


def _mock_nvidia_4gpu_all_busy(argv, _timeout):
    cmd = " ".join(argv)
    if "--query-gpu=" in cmd:
        return "\n".join(
            [
                "0, GPU-0000, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 12.0, 97887, 32000, 65887, 0, 30, 15.5, 600, 2600, 3100, P8, 575.51, 5, 16",
                "1, GPU-1111, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 12.0, 97887, 64000, 33887, 0, 35, 144.6, 600, 2600, 3100, P0, 575.51, 5, 16",
                "2, GPU-2222, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 12.0, 97887, 40000, 57887, 0, 29, 13.5, 600, 2600, 3100, P8, 575.51, 5, 16",
                "3, GPU-3333, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 12.0, 97887, 72000, 25887, 0, 32, 72.6, 600, 2600, 3100, P2, 575.51, 5, 16",
            ]
        )
    if "--query-compute-apps=" in cmd:
        return "\n".join(
            [
                "GPU-0000, 1001, /usr/local/bin/strata-poly, 32000",
                "GPU-1111, 1002, /usr/local/bin/strata-poly, 64000",
                "GPU-2222, 1003, /usr/local/bin/strata-poly, 40000",
                "GPU-3333, 1004, /usr/local/bin/strata-poly, 72000",
            ]
        )
    return None


def _mock_nvidia_partial_idle(argv, _timeout):
    cmd = " ".join(argv)
    if "--query-gpu=" in cmd:
        return "\n".join(
            [
                "0, GPU-A, NVIDIA GeForce RTX 4090 D, 8.9, 24564, 55, 24509, 0, 33, 20.0, 425, 2520, 2520, P8, 570.12, 4, 16",
                "1, GPU-B, NVIDIA GeForce RTX 4090 D, 8.9, 24564, 21957, 2607, 82, 68, 320.0, 425, 2520, 2520, P0, 570.12, 4, 16",
            ]
        )
    if "--query-compute-apps=" in cmd:
        return "GPU-B, 99999, /usr/bin/python3, 21900"
    return None


def _mock_win_5060_8g(argv, _timeout):
    cmd = " ".join(argv)
    if "--query-gpu=" in cmd:
        return "0, GPU-WIN, NVIDIA GeForce RTX 5060 Laptop GPU, 12.0, 8151, 1450, 6701, 8, 42, 12.0, 115, 2400, 2600, P8, 576.02, 5, 8"
    if "--query-compute-apps=" in cmd:
        return "GPU-WIN, 2232, C:\\Windows\\System32\\dwm.exe, [N/A]\nGPU-WIN, 8812, C:\\Windows\\System32\\ShellHost.exe, [N/A]"
    return None


def _mock_mac_pmset(argv, _timeout):
    if argv[:2] == ["pmset", "-g"]:
        return "Note: No thermal warning level has been recorded\nCPU_Speed_Limit = 100"
    return None


_ALL_FLAGS = {
    "--kv", "--threads", "--vram-reserve-mib", "--vram-pool", "--max-vram-mib",
    "--kv-block-cache", "--prompt-batch", "--ple-direct", "--prefill-prefetch",
    "--pool-uncached", "--basinkv", "--basinkv-hot-quant", "--ram-experts-mib",
    "--pin-workers", "--hc-fp8", "--dflash2", "--draft-model", "--no-draft",
    "--window", "--partial-window", "--mtp-window", "--draft-screen", "--leviathan",
    "--swap-adaptive", "--layer-split",
}


class ProbeAndGuardTests(unittest.TestCase):
    def test_4gpu_all_busy_dogfood_guard_blocks_engine(self):
        p = probe_hardware(
            idle_only=True,
            skip_disk_bench=True,
            run_fn=_mock_nvidia_4gpu_all_busy,
            os_override="linux",
        )
        self.assertEqual(p.platform_tier, "linux_cuda_multi_workstation")
        self.assertEqual(len(p.gpus), 4)
        self.assertEqual(p.idle_gpu_indices, [])
        self.assertEqual(p.busy_gpu_indices, [0, 1, 2, 3])
        self.assertEqual(p.selected_gpus, [])
        self.assertTrue(all(g.sm_arch == "sm_120" for g in p.gpus))
        self.assertTrue(any("NO_IDLE_GPU_AVAILABLE" in w for w in p.warnings))

        called = []
        rep = run_search(
            p,
            [Candidate(id="B0", label="Baseline", is_baseline=True)],
            lambda c, r: called.append((c.id, r)) or RunMetrics(candidate_id=c.id, rung=r, ok=True),
            fingerprint="fp_4gpu_busy",
        )
        self.assertEqual(rep.status, "blocked_busy_gpu")
        self.assertTrue(rep.rollback_to_default)
        self.assertEqual(called, [])

    def test_vram_limit_simulation_and_fingerprint_separation(self):
        p24 = probe_hardware(skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")
        p8 = probe_hardware(vram_limit_mib=8192, skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")
        self.assertEqual(p24.platform_tier, "linux_cuda_high_vram")
        self.assertEqual(p8.platform_tier, "linux_cuda_mid_vram")
        self.assertEqual(p8.gpus[0].vram_total_mib, 8192)
        self.assertLessEqual(p8.gpus[0].safe_vram_mib, 7000)
        self.assertNotEqual(
            hardware_fingerprint(p24, model_path="Qwen4.gguf"),
            hardware_fingerprint(p8, model_path="Qwen4.gguf"),
        )
        cands = plan_candidates(
            p8,
            model_path="Qwen4-35B.gguf",
            supported_flags=_ALL_FLAGS,
            mode="balanced",
            preset="balanced",
            max_context=16384,
        )
        # B0 and all arms must enforce --max-vram-mib (8192 - 768 = 7424 MiB context headroom)
        self.assertIn("--max-vram-mib", cands[0].args)
        self.assertIn("7424", cands[0].args)
        self.assertTrue(any(c.id == "speed_kv_nvfp4" for c in cands))
        self.assertTrue(any(c.id == "speed_basinkv_q8" for c in cands))

    def test_windows_5060_8g_dual_track_and_16g_simulation(self):
        with mock.patch("serve.autotune.probe._probe_ram_mib", return_value=(32768, 24576)):
            p = probe_hardware(
                ram_limit_mib=16384,
                idle_only=True,
                skip_disk_bench=True,
                run_fn=_mock_win_5060_8g,
                os_override="windows",
            )
        self.assertEqual(p.platform_tier, "win_wddm_small")
        self.assertEqual(p.effective_ram_mib, 16384)
        self.assertEqual(p.selected_gpus, [0])

        # Lossless preset: zero lossy arms and never --pool-uncached on Windows
        cands_ll = plan_candidates(
            p,
            model_path="Qwen4-35B-A3B-UD-IQ3_S.gguf",
            supported_flags=_ALL_FLAGS,
            mode="fast",
            preset="lossless",
            has_ple_gguf=True,
        )
        self.assertEqual(cands_ll[0].id, "B0")
        self.assertIn("--ram-experts-mib", cands_ll[0].args)
        self.assertTrue(all(c.lossless for c in cands_ll))
        self.assertFalse(any("--pool-uncached" in c.args for c in cands_ll))
        self.assertTrue(any(c.id == "win_16g_vram_safe" for c in cands_ll))

        # Default balanced preset: includes BOTH lossless AND max-speed arms
        cands_bal = plan_candidates(
            p,
            model_path="Qwen4-35B-A3B-UD-IQ3_S.gguf",
            supported_flags=_ALL_FLAGS,
            mode="balanced",
            preset="balanced",
            max_context=16384,
            has_ple_gguf=True,
        )
        self.assertTrue(any(c.lossless and not c.is_baseline for c in cands_bal))
        self.assertTrue(any(not c.lossless and c.quality_tier == "max_speed" for c in cands_bal))
        self.assertTrue(any(c.id == "speed_kv_nvfp4" for c in cands_bal))

    def test_auto_discovery_of_companion_dflash2_and_installed_config(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            iso = root / "isolated_user_env"
            mod_dir = root / "models"
            mod_dir.mkdir()
            m1 = mod_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
            m2 = mod_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
            m1.write_bytes(b"g1")
            m2.write_bytes(b"g2")
            df2 = mod_dir / "Qwen4-DFlash2-drafter"
            df2.mkdir()
            (df2 / "config.json").write_text("{}", encoding="utf-8")
            (df2 / "model.safetensors").write_bytes(b"st")

            iso_env = {
                "POLYSTRATA_CONFIG_DIR": str(iso / "cfg"),
                "POLYSTRATA_DATA_DIR": str(iso / "data"),
                "POLYSTRATA_MODELS_DIR": str(iso / "models"),
                "LOCALAPPDATA": str(iso / "localappdata"),
                "XDG_CONFIG_HOME": str(iso / "xdg_cfg"),
                "XDG_DATA_HOME": str(iso / "xdg_data"),
                "STRATA_CONTROL_INSTALL": "",
                "STRATA_INSTALL_DIR": "",
            }
            with mock.patch.dict(os.environ, iso_env, clear=False), mock.patch.object(Path, "home", return_value=iso):
                comp = discover_companion_assets(str(m1))
                self.assertTrue(comp["has_ple"])
                self.assertEqual(Path(comp["ple_shard"]).resolve(), m2.resolve())
                self.assertEqual(comp["ple_gguf"], "")
                self.assertEqual(len(comp["draft_models"]), 1)
                self.assertEqual(Path(comp["draft_models"][0]).resolve(), df2.resolve())
                self.assertEqual(comp["draft_kind"][comp["draft_models"][0]], "dflash2")

                # Planner must generate auto DFlash2 lossless arm when companion drafter found
                p = probe_hardware(skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")
                cands = plan_candidates(
                    p,
                    model_path=str(m1),
                    supported_flags=_ALL_FLAGS,
                    mode="balanced",
                    preset="balanced",
                    discovered_drafts=comp["draft_models"],
                    discovered_draft_kinds=comp["draft_kind"],
                    has_ple_gguf=True,
                )
                df_arm = next((c for c in cands if c.id == "draft_dflash2_w8"), None)
                self.assertIsNotNone(df_arm)
                self.assertTrue(df_arm.lossless)
                self.assertIn("--dflash2", df_arm.args)
                self.assertIn("--draft-screen", df_arm.args)

                # Zero-arg installed config discovery prefers runnable strata-poly config
                exe = root / "strata-poly"
                exe.write_bytes(b"bin")
                cfg_p = root / "strata-qwen4.json"
                cfg_p.write_text(
                    json.dumps({"exe": str(exe), "model_name": "Qwen4-35B", "args": ["--model", str(m1)]}),
                    encoding="utf-8",
                )
                found = discover_installed_config(root)
                self.assertEqual(found.resolve(), cfg_p.resolve())
                self.assertEqual(discover_installed_config(root, model_query="qwen4").resolve(), cfg_p.resolve())
                self.assertIsNone(discover_installed_config(root, model_query="nonexistent"))

    def test_synthesize_joint_candidates_combines_orthogonal_winners(self):
        c_draft = Candidate(id="draft_dflash2_w8", label="DFlash2", args=["--dflash2", "/tmp/df2", "--window", "8"], category="draft", lossless=True)
        c_io = Candidate(id="cuda_ple_direct_prefetch", label="PLE", args=["--ple-direct", "--prompt-batch", "2048"], category="io", lossless=True)
        c_kv = Candidate(id="speed_kv_nvfp4", label="NVFP4", args=["--kv", "nvfp4", "--hc-fp8", "--prompt-batch", "2048"], category="kv_quant", lossless=False)
        existing = {tuple(c_draft.args), tuple(c_io.args), tuple(c_kv.args)}
        joint = synthesize_joint_candidates(
            [(1.65, c_draft), (1.08, c_io), (1.12, c_kv)],
            existing_arg_keys=existing,
            supported_flags=_ALL_FLAGS,
        )
        ids = [c.id for c in joint]
        self.assertIn("joint_lossless", ids)
        self.assertIn("joint_max_speed", ids)
        j_ll = next(c for c in joint if c.id == "joint_lossless")
        j_ms = next(c for c in joint if c.id == "joint_max_speed")
        self.assertTrue(j_ll.lossless)
        self.assertIn("--dflash2", j_ll.args)
        self.assertIn("--ple-direct", j_ll.args)
        self.assertFalse(j_ms.lossless)
        self.assertIn("--dflash2", j_ms.args)
        self.assertIn("--kv", j_ms.args)
        self.assertIn("nvfp4", j_ms.args)
        self.assertIn("--hc-fp8", j_ms.args)

    def test_mac_16g_simulation_and_flag_filtering(self):
        with mock.patch("serve.autotune.probe._probe_ram_mib", return_value=(65536, 48000)):
            p_full = probe_hardware(skip_disk_bench=True, run_fn=_mock_mac_pmset, os_override="darwin")
            p_16g = probe_hardware(ram_limit_mib=16384, skip_disk_bench=True, run_fn=_mock_mac_pmset, os_override="darwin")
        self.assertEqual(p_full.effective_ram_mib, 65536)
        self.assertEqual(p_16g.effective_ram_mib, 16384)
        self.assertEqual(p_16g.platform_tier, "mac_16g")
        self.assertEqual(p_16g.backend, "metal")
        self.assertTrue(p_16g.gpus[0].unified_memory)
        self.assertNotEqual(
            hardware_fingerprint(p_full, model_path="Qwen4-35B.gguf"),
            hardware_fingerprint(p_16g, model_path="Qwen4-35B.gguf"),
        )
        p_nv = probe_hardware(skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")
        cands = plan_candidates(
            p_nv,
            model_path="Qwen4-35B.gguf",
            supported_flags={"--kv", "--threads", "--prompt-batch"},
            mode="full",
            preset="max-speed",
        )
        for c in cands:
            for tok in c.args:
                if tok.startswith("--"):
                    self.assertIn(tok, {"--kv", "--threads", "--prompt-batch"})


class DualTrackSearchAndQualityTests(unittest.TestCase):
    def _dummy_probe(self) -> HardwareProbe:
        return probe_hardware(skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")

    def test_quality_gate_accepts_coherent_kv_quant_and_rejects_garble_or_loop(self):
        base = "Paged KV caching allocates fixed-size memory blocks on demand to avoid fragmentation and reuse shared prompt prefixes across agent turns."
        coherent_kv = "Paged KV caching allocates fixed-size memory blocks dynamically to prevent fragmentation and reuse shared prompt prefixes across turns."
        garbled = "\ufffd\ufffd\ufffd\ufffd\ufffd\x01\x02 broken output"
        loop_text = " ".join(["the same token"] * 30)
        unrelated = "banana purple xylophone quantum giraffe zebra nebula accordion telescope"

        q_ok = evaluate_output_quality(coherent_kv, base, is_token_ids=False, json_valid=True)
        self.assertTrue(q_ok["coherence_ok"])
        self.assertFalse(q_ok["t0_exact"])
        self.assertGreater(q_ok["overlap_score"], 0.5)

        q_garble = evaluate_output_quality(garbled, base, is_token_ids=False, json_valid=True)
        self.assertFalse(q_garble["coherence_ok"])

        q_loop = evaluate_output_quality(loop_text, base, is_token_ids=False, json_valid=True)
        self.assertFalse(q_loop["coherence_ok"])

        q_unrel = evaluate_output_quality(unrelated, base, is_token_ids=False, json_valid=True)
        self.assertFalse(q_unrel["coherence_ok"])

    def test_dual_track_balanced_vs_max_speed_and_no_silent_degradation(self):
        p = self._dummy_probe()
        cands = [
            Candidate(id="B0", label="Base", is_baseline=True),
            Candidate(id="C_ll_draft", label="DFlash2", args=["--dflash2", "/tmp/df2", "--window", "8"], category="draft", lossless=True),
            Candidate(id="C_ll_bad_t0", label="Bad T0", args=["--prompt-batch", "4096"], category="prefill", lossless=True),
            Candidate(id="C_ms_nvfp4", label="KV nvfp4", args=["--kv", "nvfp4", "--hc-fp8"], category="kv_quant", lossless=False),
            Candidate(id="C_ms_garble", label="Broken KV", args=["--kv", "q4_0"], category="kv_quant", lossless=False),
        ]
        base_txt = "Paged KV caches reduce memory fragmentation by allocating blocks on demand across multi-turn requests."
        kv_txt = "Paged KV caches prevent memory fragmentation by allocating blocks dynamically across multi-turn requests."

        def measure(c: Candidate, rung: int) -> RunMetrics:
            if c.id == "B0":
                return RunMetrics(
                    candidate_id="B0", rung=rung, ok=True,
                    prefill_tok_s=1500.0, decode_tok_s=70.0, ttft_ms=600.0, concurrent_tok_s=120.0,
                    t0_hash="base1111", t0_full=base_txt, json_valid=True, peak_vram_mib=18000,
                )
            if c.id == "C_ll_bad_t0":
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True,
                    prefill_tok_s=2400.0, decode_tok_s=115.0, ttft_ms=350.0, concurrent_tok_s=200.0,
                    t0_hash="DIFF9999", t0_full=kv_txt, json_valid=True,
                )
            if c.id == "C_ms_garble":
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True,
                    prefill_tok_s=2500.0, decode_tok_s=140.0, ttft_ms=300.0, concurrent_tok_s=240.0,
                    t0_hash="garb", t0_full="\ufffd\ufffd\ufffd\ufffd\ufffd", json_valid=True,
                )
            if c.id == "C_ll_draft":
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True,
                    prefill_tok_s=1550.0, decode_tok_s=105.0, ttft_ms=580.0, concurrent_tok_s=165.0,
                    t0_hash="base1111", t0_full=base_txt, json_valid=True, peak_vram_mib=18500,
                )
            if c.id == "C_ms_nvfp4":
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True,
                    prefill_tok_s=1700.0, decode_tok_s=85.0, ttft_ms=520.0, concurrent_tok_s=155.0,
                    t0_hash="kv222222", t0_full=kv_txt, json_valid=True, peak_vram_mib=16000,
                )
            # Synthesized joint_max_speed (C_ll_draft + C_ms_nvfp4)
            return RunMetrics(
                candidate_id=c.id, rung=rung, ok=True,
                prefill_tok_s=1850.0, decode_tok_s=126.0, ttft_ms=480.0, concurrent_tok_s=210.0,
                t0_hash="kv333333", t0_full=kv_txt, json_valid=True, peak_vram_mib=16200,
            )

        # 1) Balanced preset: computes BOTH tracks, persists both, activates strict best_lossless!
        rep_bal = run_search(p, cands, measure, fingerprint="fp_dual", preset="balanced", supported_flags=_ALL_FLAGS, cooldown_s=0.0)
        self.assertEqual(rep_bal.status, "improved")
        self.assertEqual(rep_bal.quality_tier, "lossless")
        self.assertEqual(rep_bal.winner_id, "C_ll_draft")
        self.assertIsNotNone(rep_bal.best_lossless)
        self.assertIsNotNone(rep_bal.best_max_speed)
        self.assertEqual(rep_bal.best_lossless.winner_id, "C_ll_draft")
        self.assertEqual(rep_bal.best_max_speed.winner_id, "joint_max_speed")
        self.assertGreater(rep_bal.best_max_speed.gain_pct, rep_bal.best_lossless.gain_pct)

        # 2) max-speed preset: explicitly activates verified joint_max_speed and marks quality_tier="max_speed"
        rep_ms = run_search(p, cands, measure, fingerprint="fp_dual", preset="max-speed", supported_flags=_ALL_FLAGS, cooldown_s=0.0)
        self.assertEqual(rep_ms.winner_id, "joint_max_speed")
        self.assertEqual(rep_ms.quality_tier, "max_speed")

        # Profile entry must carry both tracks while remaining schema_version=1
        entry = rep_bal.to_profile_entry("Qwen4-35B.gguf")
        self.assertEqual(entry["schema_version"], SCHEMA_VERSION)
        self.assertIn("tracks", entry)
        self.assertEqual(entry["tracks"]["best_lossless"]["winner_id"], "C_ll_draft")
        self.assertEqual(entry["tracks"]["best_max_speed"]["winner_id"], "joint_max_speed")

    def test_verification_failure_rolls_back_to_b0(self):
        p = self._dummy_probe()
        cands = [
            Candidate(id="B0", label="Base", is_baseline=True),
            Candidate(id="C_flaky", label="Flaky", args=["--prompt-batch", "2048"], lossless=True),
        ]
        calls = {"C_flaky": 0}

        def measure(c: Candidate, rung: int) -> RunMetrics:
            if c.id == "B0":
                return RunMetrics(
                    candidate_id="B0", rung=rung, ok=True,
                    prefill_tok_s=1000.0, decode_tok_s=50.0, ttft_ms=500.0,
                    concurrent_tok_s=90.0, t0_hash="basehash", json_valid=True,
                )
            calls["C_flaky"] += 1
            if calls["C_flaky"] <= 2:
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True,
                    prefill_tok_s=1300.0, decode_tok_s=65.0, ttft_ms=380.0,
                    concurrent_tok_s=120.0, t0_hash="basehash", json_valid=True,
                )
            return RunMetrics(
                candidate_id=c.id, rung=rung, ok=True,
                prefill_tok_s=1300.0, decode_tok_s=65.0, ttft_ms=380.0,
                concurrent_tok_s=120.0, t0_hash="CORRUPTED", json_valid=True,
            )

        rep = run_search(p, cands, measure, fingerprint="fp_rollback", preset="lossless", cooldown_s=0.0)
        self.assertEqual(rep.status, "kept_baseline")
        self.assertTrue(rep.rollback_to_default)
        self.assertFalse(rep.verified)
        self.assertEqual(rep.winner_id, "B0")

    def test_oom_on_baseline_triggers_degrade_safe_fallback(self):
        p = self._dummy_probe()
        cands = [
            Candidate(id="B0", label="Base", is_baseline=True),
            Candidate(id="C_garble", label="Garbled degrade", args=["--kv", "q4_0"], is_degrade_safe=True, lossless=False),
            Candidate(id="C_safe", label="Safe degrade", args=["--kv", "q8_0", "--vram-pool"], is_degrade_safe=True, lossless=False),
        ]

        def measure(c: Candidate, rung: int) -> RunMetrics:
            if c.id == "B0":
                return RunMetrics(candidate_id="B0", rung=rung, ok=False, failure_kind="oom", error="cudaMalloc OOM")
            if c.id == "C_garble":
                return RunMetrics(
                    candidate_id="C_garble", rung=rung, ok=True,
                    prefill_tok_s=1500.0, decode_tok_s=70.0, ttft_ms=480.0,
                    t0_hash="bad", t0_full="\ufffd\ufffd\ufffd\ufffd\ufffd", json_valid=True,
                )
            return RunMetrics(
                candidate_id="C_safe", rung=rung, ok=True,
                prefill_tok_s=1400.0, decode_tok_s=62.0, ttft_ms=520.0,
                concurrent_tok_s=100.0, t0_hash="safehash",
                t0_full="Paged KV caches reduce fragmentation across turns.", json_valid=True,
            )

        # Under balanced preset: garbled fallback rejected; clean lossy fallback MUST NOT silently activate!
        rep_bal = run_search(p, cands, measure, fingerprint="fp_oom_bal", preset="balanced", cooldown_s=0.0)
        self.assertEqual(rep_bal.status, "kept_baseline")
        self.assertTrue(rep_bal.rollback_to_default)
        self.assertEqual(rep_bal.quality_tier, "lossless")
        self.assertIsNotNone(rep_bal.best_max_speed)
        self.assertEqual(rep_bal.best_max_speed.winner_id, "C_safe")
        self.assertTrue(rep_bal.best_max_speed.verified)

        # Under explicit --preset max-speed: garbled fallback still rejected; clean fallback activates.
        rep_ms = run_search(p, cands, measure, fingerprint="fp_oom_ms", preset="max-speed", cooldown_s=0.0)
        self.assertEqual(rep_ms.status, "improved")
        self.assertTrue(rep_ms.verified)
        self.assertEqual(rep_ms.winner_id, "C_safe")
        self.assertEqual(rep_ms.quality_tier, "max_speed")

    def test_ambient_thermal_throttle_and_dirty_retry(self):
        mon = AmbientMonitor([0], interval_s=0.05)
        mon._samples = [
            {"temp_c": 70.0, "clock_sm_mhz": 2500, "gpu_util_pct": 95.0, "cpu_busy_pct": 97.0},
            {"temp_c": 86.0, "clock_sm_mhz": 1800, "gpu_util_pct": 90.0, "cpu_busy_pct": 98.0},
        ]
        summ = mon.summarize()
        self.assertTrue(summ.throttled)
        self.assertTrue(summ.noisy)

        # Idle P8 clock during load must not false-positive throttle
        mon_idle = AmbientMonitor([0], interval_s=0.05)
        mon_idle._samples = [
            {"temp_c": 42.0, "clock_sm_mhz": 210, "gpu_util_pct": 0.0, "cpu_busy_pct": 25.0},
            {"temp_c": 65.0, "clock_sm_mhz": 2520, "gpu_util_pct": 96.0, "cpu_busy_pct": 35.0},
            {"temp_c": 66.0, "clock_sm_mhz": 2505, "gpu_util_pct": 94.0, "cpu_busy_pct": 30.0},
        ]
        self.assertFalse(mon_idle.summarize().throttled)

        p = self._dummy_probe()
        counts = {"B0": 0, "C1": 0}
        cands = [
            Candidate(id="B0", label="Base", is_baseline=True),
            Candidate(id="C1", label="Fast", args=["--prompt-batch", "2048"], lossless=True),
        ]

        def measure(c: Candidate, rung: int) -> RunMetrics:
            counts[c.id] += 1
            amb = AmbientSummary(
                throttled=(c.id == "C1" and counts["C1"] == 1),
                reasons=["gpu_temp=86C"] if (c.id == "C1" and counts["C1"] == 1) else [],
            )
            return RunMetrics(
                candidate_id=c.id, rung=rung, ok=True,
                prefill_tok_s=1200.0 if c.id == "B0" else 1500.0,
                decode_tok_s=60.0 if c.id == "B0" else 72.0,
                ttft_ms=500.0, concurrent_tok_s=100.0 if c.id == "B0" else 120.0,
                t0_hash="same", json_valid=True, ambient=amb,
            )

        rep = run_search(p, cands, measure, fingerprint="fp_retry", preset="lossless", cooldown_s=0.0)
        self.assertEqual(rep.status, "improved")
        self.assertGreaterEqual(counts["C1"], 4)


class ProcessStoreLauncherAndSetupTests(unittest.TestCase):
    def test_timeout_kills_process_tree_cleanly(self):
        rc, _out, _err, timed_out = _run_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=os.environ,
            timeout_s=0.6,
        )
        self.assertTrue(timed_out)
        self.assertEqual(rc, -9)

    def test_atomic_store_track_selection_and_stale_sidecar_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store_path = root / "autotune_profiles.json"
            df2_dir = root / "dflash2"
            df2_dir.mkdir()
            store = ProfileStore(store_path)
            entry = {
                "model": "Qwen4-35B.gguf",
                "verified": True,
                "rollback_to_default": False,
                "quality_tier": "lossless",
                "winner_id": "draft_dflash2_w8",
                "gain_pct": 42.0,
                "recommended_args": ["--dflash2", str(df2_dir), "--window", "8"],
                "recommended_env": {},
                "tracks": {
                    "best_lossless": {
                        "verified": True,
                        "rollback_to_default": False,
                        "quality_tier": "lossless",
                        "winner_id": "draft_dflash2_w8",
                        "gain_pct": 42.0,
                        "recommended_args": ["--dflash2", str(df2_dir), "--window", "8"],
                        "recommended_env": {},
                    },
                    "best_max_speed": {
                        "verified": True,
                        "rollback_to_default": False,
                        "quality_tier": "max_speed",
                        "winner_id": "joint_max_speed",
                        "gain_pct": 61.5,
                        "recommended_args": ["--dflash2", str(df2_dir), "--kv", "nvfp4", "--hc-fp8"],
                        "recommended_env": {},
                    },
                },
            }
            store.save("fp_v2", entry)
            loaded = store.get("fp_v2")
            self.assertIsNotNone(loaded)
            self.assertEqual(select_profile_track(loaded, "lossless")["winner_id"], "draft_dflash2_w8")
            self.assertEqual(select_profile_track(loaded, "max-speed")["winner_id"], "joint_max_speed")

            base_cfg = {"exe": "strata-poly", "args": ["--model", "m.gguf", "--kv", "fp16"], "env": {}}
            applied_ms = apply_profile_to_config(base_cfg, loaded, preset="max-speed")
            self.assertIn("--dflash2", applied_ms["args"])
            self.assertIn("nvfp4", applied_ms["args"])
            self.assertNotIn("fp16", applied_ms["args"])

            # If companion drafter dir was deleted after tuning, apply_profile_to_config must fail closed!
            df2_dir.rmdir()
            self.assertEqual(apply_profile_to_config(base_cfg, loaded, preset="auto")["args"], base_cfg["args"])

    def test_server_launcher_default_auto_fastpath_and_track_apply(self):
        from serve.server_parts import launcher

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe_f = root / "strata-poly"
            mod_f = root / "m.gguf"
            exe_f.write_bytes(b"bin")
            mod_f.write_bytes(b"gguf")
            cfg_file = root / "strata-qwen4.json"
            base = {
                "exe": "strata-poly",
                "cwd": ".",
                "args": ["--model", "m.gguf", "--threads", "8"],
                "user_args": ["--threads", "8", "--lookup", "0"],
                "args_written": ["--model", "m.gguf", "--threads", "8"],
                "env": {},
            }
            missing_store = root / "does_not_exist.json"
            # Missing store file must NOT invoke probe_hardware at all (0-ms fast-path for fresh users & unit tests)
            with mock.patch("serve.autotune.probe.probe_hardware", side_effect=AssertionError("must not probe")):
                self.assertEqual(launcher._apply_autotune_profile(base, "auto", str(missing_store), str(cfg_file)), base)
                self.assertEqual(launcher._apply_autotune_profile(base, "off", str(missing_store), str(cfg_file)), base)

            paths = resolve_config_paths(base, str(cfg_file))
            sp = root / "profiles.json"
            p = probe_hardware(skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")
            fp_ag = hardware_fingerprint(p, model_path=paths["model"], engine_path=paths["exe"], goal="agent")
            ProfileStore(sp).save(
                fp_ag,
                {
                    "model": "m.gguf",
                    "verified": True,
                    "rollback_to_default": False,
                    "quality_tier": "lossless",
                    "winner_id": "cuda_p2048_pin",
                    "gain_pct": 11.2,
                    "recommended_args": ["--prompt-batch", "2048", "--threads", "12"],
                    "recommended_env": {},
                    "tracks": {
                        "best_lossless": {
                            "verified": True,
                            "rollback_to_default": False,
                            "quality_tier": "lossless",
                            "winner_id": "cuda_p2048_pin",
                            "gain_pct": 11.2,
                            "recommended_args": ["--prompt-batch", "2048", "--threads", "12"],
                            "recommended_env": {},
                        },
                        "best_max_speed": {
                            "verified": True,
                            "rollback_to_default": False,
                            "quality_tier": "max_speed",
                            "winner_id": "speed_kv_nvfp4",
                            "gain_pct": 28.4,
                            "recommended_args": ["--kv", "nvfp4", "--prompt-batch", "2048", "--threads", "12"],
                            "recommended_env": {},
                        },
                    },
                },
            )
            with mock.patch("serve.autotune.probe.probe_hardware", return_value=p):
                applied_auto = launcher._apply_autotune_profile(base, "auto", str(sp), str(cfg_file))
                applied_ms = launcher._apply_autotune_profile(base, "max-speed", str(sp), str(cfg_file))
                applied_off = launcher._apply_autotune_profile(base, "off", str(sp), str(cfg_file))
            # Explicit user_args (--threads 8) MUST be preserved instead of clobbered!
            self.assertEqual(applied_auto["args"], ["--model", "m.gguf", "--threads", "8", "--prompt-batch", "2048"])
            self.assertEqual(applied_ms["args"], ["--model", "m.gguf", "--threads", "8", "--kv", "nvfp4", "--prompt-batch", "2048"])
            self.assertEqual(applied_off, base)
            self.assertEqual(applied_auto["user_args"], ["--threads", "8", "--lookup", "0"])

            # Explicit --profile off MUST override STRATA_PROFILE=max-speed env var!
            with mock.patch.dict(os.environ, {"STRATA_PROFILE": "max-speed"}):
                with mock.patch("serve.autotune.probe.probe_hardware", return_value=p):
                    self.assertEqual(launcher._apply_autotune_profile(base, "off", str(sp), str(cfg_file)), base)
                    # When profile_mode is None (CLI omitted), STRATA_PROFILE takes effect:
                    env_ms = launcher._apply_autotune_profile(base, None, str(sp), str(cfg_file))
                    self.assertIn("nvfp4", env_ms["args"])

            # Verify --goal decode / prefill profiles also match cleanly in launcher!
            fp_dec = hardware_fingerprint(p, model_path=paths["model"], engine_path=paths["exe"], goal="decode")
            sp_dec = root / "profiles_dec.json"
            ProfileStore(sp_dec).save(
                fp_dec,
                {
                    "model": "m.gguf",
                    "verified": True,
                    "rollback_to_default": False,
                    "quality_tier": "lossless",
                    "winner_id": "decode_win",
                    "gain_pct": 14.0,
                    "recommended_args": ["--prompt-batch", "4096"],
                    "recommended_env": {},
                },
            )
            with mock.patch("serve.autotune.probe.probe_hardware", return_value=p):
                dec_applied = launcher._apply_autotune_profile(base, "auto", str(sp_dec), str(cfg_file))
            self.assertIn("4096", dec_applied["args"])

    def test_redteam_regressions_mutex_dmtp_long_t0_thinking_json_and_multigpu(self):
        from serve.autotune.runner import EngineRunner, _http_sse_completion
        from serve.autotune.store import discover_companion_assets

        # 1) Complete BasinKV / kv-block-stage-above / dmtp mutexes
        m1 = merge_cli_args(
            ["--model", "m.gguf", "--kv-block-cache", "1024", "--kv-block-stage-above", "2048"],
            ["--basinkv", "--basinkv-hot-quant", "q8_0"],
        )
        self.assertNotIn("--kv-block-stage-above", m1)
        self.assertNotIn("--kv-block-cache", m1)
        m2 = merge_cli_args(
            ["--model", "m.gguf", "--basinkv", "--basinkv-qsa", "--basinkv-pool-mib", "4096", "--basinkv-alpha", "0.5"],
            ["--kv", "q8_0"],
        )
        for bad_f in ("--basinkv", "--basinkv-qsa", "--basinkv-pool-mib", "--basinkv-alpha"):
            self.assertNotIn(bad_f, m2)
        m3 = merge_cli_args(["--model", "m.gguf", "--dflash2", "/tmp/df"], ["--dmtp", "/tmp/dm"])
        self.assertNotIn("--dflash2", m3)
        self.assertIn("--dmtp", m3)

        # 2) Companion DMTP emits --dmtp (not --draft-model), and Darwin skips non-QSA BasinKV
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mod = root / "Qwen4-35B-00001-OF-00002.gguf"
            mod2 = root / "Qwen4-35B-00002-OF-00002.gguf"
            dmtp_dir = root / "Qwen4-DMTP"
            dmtp_dir.mkdir()
            (dmtp_dir / "config.json").write_text("{}", encoding="utf-8")
            (dmtp_dir / "model.safetensors").write_bytes(b"weights")
            mod.write_bytes(b"a")
            mod2.write_bytes(b"b")
            comp = discover_companion_assets(str(mod))
            self.assertTrue(comp["has_ple"])
            self.assertEqual(comp["ple_shard"], str(mod2))
            self.assertEqual(comp["ple_gguf"], "")
            self.assertEqual(comp["draft_kind"][str(dmtp_dir)], "dmtp")

            p_mac = probe_hardware(ram_limit_mib=16384, skip_disk_bench=True, run_fn=lambda cmd, t: "", os_override="darwin")
            cands_mac = plan_candidates(
                p_mac,
                model_path=str(mod),
                supported_flags=set(),
                preset="balanced",
                max_context=16384,
                discovered_drafts=comp["draft_models"],
                discovered_draft_kinds=comp["draft_kind"],
                has_ple_gguf=True,
            )
            dmtp_cand = next(c for c in cands_mac if c.id == "draft_dmtp_auto")
            self.assertIn("--dmtp", dmtp_cand.args)
            self.assertNotIn("--draft-model", dmtp_cand.args)
            self.assertNotIn("speed_basinkv_q8", [c.id for c in cands_mac])

            # DFlash2/DMTP directory weight change must invalidate hardware_fingerprint
            fp1 = hardware_fingerprint(p_mac, model_path=str(mod), draft_model=str(dmtp_dir))
            (dmtp_dir / "model.safetensors").write_bytes(b"weights_updated_v2")
            fp2 = hardware_fingerprint(p_mac, model_path=str(mod), draft_model=str(dmtp_dir))
            self.assertNotEqual(fp1, fp2)

        # 3) Long-context T=0 mismatch and empty t0_hash must be rejected under strict_t0; CLI json_valid=None logs n/a
        p = probe_hardware(skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")
        cands_long = [
            Candidate(id="B0", label="Base", is_baseline=True),
            Candidate(id="C_bad_long", label="Bad long", args=["--kv-block-cache", "1024"], lossless=True),
            Candidate(id="C_empty_hash", label="Empty hash", args=["--ple-direct"], lossless=True),
            Candidate(id="C_good", label="Good", args=["--prompt-batch", "2048"], lossless=True),
        ]

        def meas_long(c: Candidate, rung: int) -> RunMetrics:
            if c.id == "C_bad_long":
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True, prefill_tok_s=1800, decode_tok_s=90,
                    ttft_ms=300, t0_hash="short_ok", long_t0_hash="long_WRONG", json_valid=None,
                )
            if c.id == "C_empty_hash":
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True, prefill_tok_s=1800, decode_tok_s=90,
                    ttft_ms=300, t0_hash="", long_t0_hash="long_ok", json_valid=None,
                )
            return RunMetrics(
                candidate_id=c.id, rung=rung, ok=True,
                prefill_tok_s=1200 if c.id == "B0" else 1600,
                decode_tok_s=60 if c.id == "B0" else 78,
                ttft_ms=500 if c.id == "B0" else 380,
                t0_hash="short_ok", long_t0_hash="long_ok", json_valid=None,
            )

        rep_long = run_search(p, cands_long, meas_long, fingerprint="fp_long", preset="lossless", cooldown_s=0.0)
        self.assertEqual(rep_long.winner_id, "C_good")
        self.assertIn("JSON=n/a (cli)", rep_long.reason)

        # 4) SSE separates reasoning_content from content so JSON gate never matches braces inside thinking!
        import io
        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"The user wants {\\"ok\\": true} JSON."}}]}\n',
            b'data: {"choices":[{"delta":{"content":""},"finish_reason":"length"}],"usage":{"completion_tokens":16,"prompt_tokens":10}}\n',
            b'data: [DONE]\n',
        ]

        class _FakeResp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        with mock.patch("serve.autotune.runner._LOOPBACK_OPENER.open", return_value=_FakeResp(b"".join(sse_lines))):
            r_sse = _http_sse_completion("http://127.0.0.1:1", "qwen4", "hi", 64, extra_body={"reasoning_effort": "none"})
        self.assertEqual(r_sse["content"], "")
        self.assertIn("ok", r_sse["reasoning_content"])
        self.assertIsNone(_extract_json_object(r_sse["content"]))

        # 5) Multi-GPU preservation on B0 & config metadata parity (gpu, max_context, config_max_vram_mib, component:)
        p_mg = probe_hardware(requested_gpus=[0, 1], idle_only=False, skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")
        r_mg = EngineRunner(p_mg, preserve_multi_gpu=True)
        try:
            self.assertEqual(r_mg._active_gpus(Candidate(id="B0", label="Base", is_baseline=True)), [0, 1])
        finally:
            r_mg.close()

        meta = resolve_config_paths(
            {
                "exe": "component:strata-engine",
                "gpu": "1,2",
                "args": ["--model", "m.gguf", "--max-context", "16384", "--max-vram-mib", "7424", "--layer-split", "auto"],
            }
        )
        self.assertEqual(meta["gpus"], [1, 2])
        self.assertEqual(meta["max_context"], 16384)
        self.assertEqual(meta["config_max_vram_mib"], 7424)
        self.assertTrue(meta["has_layer_split"])
        self.assertEqual(meta["exe_ref"], "component:strata-engine")
        self.assertFalse(meta["exe"].endswith("\\component:strata-engine") or meta["exe"].endswith("/component:strata-engine"))

        # 6) Symmetric CLI vs launcher fingerprinting on heterogeneous dual-GPU (cfg["gpu"]=1) & config --max-vram-mib
        def _mock_het_2gpu(cmd, timeout=5.0):
            s = " ".join(cmd)
            if "--query-gpu=" in s:
                return (
                    "0, GPU-A, NVIDIA GeForce RTX 4090 D, 8.9, 24564, 50, 24514, 0, 35, 20, 425, 2500, 2520, P0, 580.0, 4, 16\n"
                    "1, GPU-B, NVIDIA GeForce RTX 5060 Laptop GPU, 12.0, 8192, 50, 8142, 0, 38, 12, 115, 2200, 2400, P0, 580.0, 4, 8\n"
                )
            return ""

        with tempfile.TemporaryDirectory() as td2:
            r2 = Path(td2)
            ex = r2 / "strata-poly"
            md = r2 / "qwen4.gguf"
            ex.write_bytes(b"e")
            md.write_bytes(b"m")
            cfg_het = {
                "exe": str(ex),
                "gpu": 1,
                "args": ["--model", str(md), "--max-vram-mib", "7424", "--max-context", "16384"],
                "env": {},
            }
            cfg_p = r2 / "strata-het.json"
            cfg_p.write_text(json.dumps(cfg_het), encoding="utf-8")
            m_het = resolve_config_paths(cfg_het, str(cfg_p))
            p_cli = probe_hardware(requested_gpus=m_het["gpus"], idle_only=True, skip_disk_bench=True, run_fn=_mock_het_2gpu, os_override="linux")
            p_srv = probe_hardware(requested_gpus=m_het["gpus"], idle_only=False, skip_disk_bench=True, run_fn=_mock_het_2gpu, os_override="linux")
            fp_cli = hardware_fingerprint(p_cli, model_path=m_het["model"], engine_path=m_het["exe"], config_max_vram_mib=m_het["config_max_vram_mib"])
            fp_srv = hardware_fingerprint(p_srv, model_path=m_het["model"], engine_path=m_het["exe"], config_max_vram_mib=m_het["config_max_vram_mib"])
            self.assertEqual(fp_cli, fp_srv)
            self.assertEqual(p_cli.selected_gpus, [1])

    def test_redteam_r2_descendant_pids_coherence_symmetry_and_fingerprints(self):
        import subprocess
        import time
        from serve.autotune.runner import _descendant_pids, _hash_text
        from serve.autotune.store import effective_profile_args

        # 1) BLOCKER-1: _descendant_pids finds real child subprocess (including after os.setpgid on POSIX & ctypes on Windows)
        child_code = (
            "import os, subprocess, sys, time; "
            "c = subprocess.Popen([sys.executable, '-c', 'import os, time; "
            "hasattr(os, \"setpgid\") and os.setpgid(0, 0); time.sleep(15)']); "
            "print(c.pid, flush=True); time.sleep(15)"
        )
        kw = {"start_new_session": True} if os.name != "nt" else {}
        parent = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            **kw,
        )
        try:
            assert parent.stdout is not None
            child_pid = int(parent.stdout.readline().strip())
            time.sleep(0.15)
            found = _descendant_pids(parent.pid)
            self.assertIn(parent.pid, found)
            self.assertIn(child_pid, found)
        finally:
            from serve.autotune.runner import _kill_process_tree
            _kill_process_tree(parent)
            if parent.stdout is not None:
                parent.stdout.close()

        # 2) BLOCKER-2: Lossless fallback garble AND --allow-t0-drift lossless garble MUST be rejected!
        p = probe_hardware(skip_disk_bench=True, run_fn=_mock_nvidia_partial_idle, os_override="linux")
        cands_fb = [
            Candidate(id="B0", label="Base", is_baseline=True),
            Candidate(id="C_garb_ll", label="Garble LL", args=["--vram-pool"], is_degrade_safe=True, lossless=True),
        ]

        def meas_fb(c: Candidate, rung: int) -> RunMetrics:
            if c.id == "B0":
                return RunMetrics(candidate_id="B0", rung=rung, ok=False, failure_kind="oom", error="OOM")
            return RunMetrics(
                candidate_id="C_garb_ll", rung=rung, ok=True, prefill_tok_s=1200, decode_tok_s=50,
                ttft_ms=500, t0_hash="garb1234", t0_full="\ufffd\ufffd\ufffd\ufffd\ufffd\x01\x02 broken", json_valid=True,
            )

        rep_fb = run_search(p, cands_fb, meas_fb, fingerprint="fp_fb_garb", preset="balanced", cooldown_s=0.0)
        self.assertEqual(rep_fb.status, "failed")

        cands_drift = [
            Candidate(id="B0", label="Base", is_baseline=True),
            Candidate(id="C_garb_drift", label="Garble LL", args=["--prompt-batch", "2048"], lossless=True),
        ]

        def meas_drift(c: Candidate, rung: int) -> RunMetrics:
            if c.id == "B0":
                return RunMetrics(
                    candidate_id="B0", rung=rung, ok=True, prefill_tok_s=1000, decode_tok_s=50, ttft_ms=500,
                    t0_hash="ok0", t0_full="Paged KV cache reduces fragmentation cleanly.", json_valid=True,
                )
            return RunMetrics(
                candidate_id="C_garb_drift", rung=rung, ok=True, prefill_tok_s=1500, decode_tok_s=80, ttft_ms=300,
                t0_hash="bad0", t0_full="\ufffd\ufffd\ufffd\ufffd\ufffd\x01\x02", json_valid=True,
            )

        rep_drift = run_search(p, cands_drift, meas_drift, fingerprint="fp_drift_garb", preset="lossless", strict_t0=False, cooldown_s=0.0)
        self.assertEqual(rep_drift.status, "kept_baseline")

        # 3) MAJOR-1: Compound joint_lossless (--kv-block-cache + --prompt-batch) MUST NOT bypass strict long_t0_hash!
        cands_joint = [
            Candidate(id="B0", label="Base", is_baseline=True),
            Candidate(id="joint_bad", label="Joint bad", args=["--kv-block-cache", "1024", "--prompt-batch", "2048"], lossless=True),
            Candidate(id="pure_pb", label="Pure PB", args=["--prompt-batch", "2048", "--threads", "8"], lossless=True),
        ]

        def meas_joint(c: Candidate, rung: int) -> RunMetrics:
            if c.id == "B0":
                return RunMetrics(
                    candidate_id="B0", rung=rung, ok=True, prefill_tok_s=1000, decode_tok_s=50, ttft_ms=500,
                    t0_hash="s_ok", t0_full="Paged KV explanation.",
                    long_t0_hash="l_ok", long_t0_full="The final identifier is POLY-19-OK confirmed in summary.", json_valid=True,
                )
            if c.id == "joint_bad":
                return RunMetrics(
                    candidate_id="joint_bad", rung=rung, ok=True, prefill_tok_s=1800, decode_tok_s=90, ttft_ms=300,
                    t0_hash="s_ok", t0_full="Paged KV explanation.",
                    long_t0_hash="l_corrupt", long_t0_full="The final identifier is POLY-99-BAD confirmed in summary.", json_valid=True,
                )
            return RunMetrics(
                candidate_id="pure_pb", rung=rung, ok=True, prefill_tok_s=1400, decode_tok_s=65, ttft_ms=380,
                t0_hash="s_ok", t0_full="Paged KV explanation.",
                long_t0_hash="l_tie", long_t0_full="The final identifier is POLY-19-OK confirmed in this summary.", json_valid=True,
            )

        rep_j = run_search(p, cands_joint, meas_joint, fingerprint="fp_j", preset="lossless", cooldown_s=0.0)
        self.assertEqual(rep_j.winner_id, "pure_pb")
        self.assertIn("short-exact/long-chunk-checked", rep_j.reason)
        self.assertNotIn("T=0 parity=exact", rep_j.reason)

        # 4) MAJOR-2: Heterogeneous 2-GPU busy-1 omitted cfg["gpu"] matches cli.py vs launcher.py!
        def _mock_het_busy1(cmd, timeout=5.0):
            s = " ".join(cmd)
            if "--query-gpu=" in s:
                return (
                    "0, GPU-A, NVIDIA GeForce RTX 4090 D, 8.9, 24564, 50, 24514, 0, 35, 20, 425, 2500, 2520, P0, 580.0, 4, 16\n"
                    "1, GPU-B, NVIDIA GeForce RTX 5060 Laptop GPU, 12.0, 8192, 6000, 2192, 85, 65, 90, 115, 2200, 2400, P0, 580.0, 4, 8\n"
                )
            if "--query-compute-apps=" in s:
                return "GPU-B, 9999, python, 5900\n"
            return ""

        p_c = probe_hardware(idle_only=True, skip_disk_bench=True, run_fn=_mock_het_busy1, os_override="linux")
        p_s = probe_hardware(idle_only=False, skip_disk_bench=True, run_fn=_mock_het_busy1, os_override="linux")
        self.assertEqual(
            hardware_fingerprint(p_c, model_path="m.gguf", multi_gpu=False),
            hardware_fingerprint(p_s, model_path="m.gguf", multi_gpu=False),
        )

        # 5) MAJOR-3 + MINOR-1 + MINOR-3: Hand-edited args vs args_written preserved, symmetric mutexes, _hash_text("") == ""
        self.assertEqual(_hash_text(""), "")
        self.assertEqual(_hash_text("   "), "")
        prof_rec = {
            "verified": True, "rollback_to_default": False, "quality_tier": "max_speed", "winner_id": "w", "gain_pct": 10.0,
            "recommended_args": ["--threads", "12", "--prompt-batch", "2048", "--no-draft", "--kv", "nvfp4"],
            "recommended_env": {},
        }
        cfg_hand = {
            "exe": "strata-poly",
            "args": ["--model", "m.gguf", "--threads", "4", "--draft-screen", "--basinkv-qsa"],
            "args_written": ["--model", "m.gguf", "--threads", "8"],
            "user_args": ["--draft-screen", "--basinkv-qsa"],
            "env": {},
        }
        eff = effective_profile_args(cfg_hand, prof_rec, preset="auto")
        self.assertEqual(eff, ["--prompt-batch", "2048"])
        out_hand = apply_profile_to_config(cfg_hand, prof_rec, preset="auto")
        self.assertIn("--threads", out_hand["args"])
        self.assertEqual(out_hand["args"][out_hand["args"].index("--threads") + 1], "4")
        self.assertNotIn("--no-draft", out_hand["args"])
        self.assertNotIn("--kv", out_hand["args"])
        self.assertIn("--prompt-batch", out_hand["args"])

        # 6) R3 MAJOR-1: _CONFIG_SOURCE_PATHS fallback survives component:* -> abs exe expansion on --switch-on-request!
        from serve.server_parts import launcher
        with tempfile.TemporaryDirectory() as td3:
            sub = Path(td3) / "submodel"
            sub.mkdir()
            (sub / "model.gguf").write_bytes(b"gguf-bytes")
            cfg_c = sub / "strata-comp.json"
            cfg_c.write_text(
                json.dumps({"exe": "component:strata-poly", "cwd": ".", "model_name": "CompM", "args": ["--model", "model.gguf"]}),
                encoding="utf-8",
            )
            loaded_c = launcher.run_config(str(cfg_c))
            # Simulate with_component_engine(cfg) mutating cfg["exe"] to an expanded absolute path
            mutated_c = dict(loaded_c)
            mutated_c["exe"] = str(sub / "strata-poly-expanded")
            sk = launcher._cfg_source_key(mutated_c)
            recovered = launcher._CONFIG_SOURCE_PATHS.get(sk) or launcher._CONFIG_SOURCE_PATHS.get((sk[0], "", sk[2], sk[3]))
            self.assertEqual(recovered, str(cfg_c.resolve()))

        # 7) R3 MAJOR-2: AmbientMonitor closes TOCTOU window when child engine spawns mid nvidia-smi!
        calls = {"n": 0}

        def _racy_pids():
            calls["n"] += 1
            # First call (before nvidia-smi): only server PID 100. Second call (after nvidia-smi): child PID 200 spawned!
            return {100} if calls["n"] <= 1 else {100, 200}

        def _mock_smi(cmd, timeout=2.0):
            s = " ".join(cmd)
            if "--query-gpu=" in s:
                return "GPU-UUID-0, 2700, 42, 2400, 50\n"
            if "--query-compute-apps=" in s:
                return "GPU-UUID-0, 200, 2682\n"
            return ""

        mon_race = AmbientMonitor([0], is_darwin=False, own_pids_fn=_racy_pids)
        mon_race._baseline_foreign_vram_mib = 0
        with (
            mock.patch("serve.autotune.probe.shutil.which", return_value="/usr/bin/nvidia-smi"),
            mock.patch("serve.autotune.probe._run_cmd", side_effect=_mock_smi),
        ):
            samp = mon_race._default_sample()
        self.assertEqual(calls["n"], 2)
        self.assertEqual(samp.get("external_vram_delta_mib", 0), 0)
        mon_race._samples = [samp]
        self.assertFalse(mon_race.summarize().noisy)

        # 8) R3 MINOR-1: compute_composite_score must NOT compare conc=2 against conc=1 (no score inflation!)
        b_c1 = RunMetrics(candidate_id="B0", rung=1, ok=True, prefill_tok_s=1000, decode_tok_s=50, concurrent_tok_s=50, concurrency=1, ttft_ms=500)
        c_c2 = RunMetrics(candidate_id="C1", rung=2, ok=True, prefill_tok_s=1000, decode_tok_s=50, concurrent_tok_s=100, concurrency=2, ttft_ms=500)
        self.assertAlmostEqual(compute_composite_score(c_c2, b_c1), 1.0, places=3)

    def test_merge_cli_args_draft_mutex_and_kv_mutex(self):
        merged_nodraft = merge_cli_args(
            ["--model", "m.gguf", "--dflash2", "/tmp/df", "--window", "8", "--draft-screen", "--threads", "8"],
            ["--no-draft", "--threads", "12"],
        )
        self.assertNotIn("--dflash2", merged_nodraft)
        self.assertNotIn("--window", merged_nodraft)
        self.assertNotIn("--draft-screen", merged_nodraft)
        self.assertIn("--no-draft", merged_nodraft)

        merged_kv = merge_cli_args(
            ["--model", "m.gguf", "--kv=fp16", "--kv-block-cache", "1024", "--threads", "8"],
            ["--basinkv", "--basinkv-hot-quant", "q8_0", "--threads", "12"],
        )
        self.assertNotIn("--kv=fp16", merged_kv)
        self.assertNotIn("--kv-block-cache", merged_kv)
        self.assertIn("--basinkv", merged_kv)

    def test_setup_maybe_run_autotune_hook(self):
        import setup as setup_mod

        class _Args:
            autotune = False
            no_autotune = True
            check = False
            yes = True
            no_start = True
            output = "human"

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "strata-qwen4.json"
            cfg.write_text("{}", encoding="utf-8")
            # --no-autotune skips cleanly without calling subprocess
            with mock.patch.object(setup_mod.subprocess, "call", side_effect=AssertionError("must not call")):
                self.assertIsNone(setup_mod.maybe_run_autotune(_Args(), cfg))

            # --autotune invokes polystrata.py tune --config <cfg> --fast
            a2 = _Args()
            a2.no_autotune = False
            a2.autotune = True
            seen = []
            with mock.patch.object(setup_mod.subprocess, "call", side_effect=lambda cmd: seen.append(cmd) or 0):
                self.assertTrue(setup_mod.maybe_run_autotune(a2, cfg))
            self.assertEqual(len(seen), 1)
            self.assertIn("tune", seen[0])
            self.assertIn("--fast", seen[0])
            self.assertIn(str(cfg), seen[0])

    def test_external_workload_and_cli_probe_dry_run_v2(self):
        with tempfile.TemporaryDirectory() as td:
            plug = Path(td) / "linger_stub.py"
            plug.write_text(
                "def run_workload(base_url, api_key, model, context):\n"
                "    return {'prefill_tok_s': 2100.0, 'decode_tok_s': 95.5, 'concurrent_tok_s': 180.0, "
                "'ttft_ms': 420.0, 't0_hash': 'ext123', 'json_valid': True, 'tag': context['tier']}\n",
                encoding="utf-8",
            )
            res = _run_external_workload(
                plug, base_url="http://127.0.0.1:9999", api_key="", model="test", context={"tier": "mac_16g"}, timeout_s=10.0
            )
            self.assertEqual(res["decode_tok_s"], 95.5)

        self.assertEqual(_extract_json_object('<think>ok</think>\n```json\n{"status":"ok"}\n```'), {"status": "ok"})
        buf_out = []
        with (
            mock.patch("serve.autotune.probe._probe_ram_mib", return_value=(65536, 48000)),
            mock.patch("builtins.print", side_effect=lambda *a, **kw: buf_out.append(" ".join(str(x) for x in a))),
        ):
            rc = run_tune_cli(["--probe-only", "--dry-run", "--ram-limit-mb", "16384", "--vram-limit-mb", "8192", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads("\n".join(buf_out))
        self.assertEqual(parsed["schema_version"], 1)
        self.assertEqual(parsed["preset"], "balanced")
        self.assertEqual(parsed["probe"]["effective_ram_mib"], 16384)
        self.assertEqual(parsed["probe"]["vram_limit_mib"], 8192)
        self.assertGreaterEqual(len(parsed["candidates"]), 1)

    def test_composite_score_penalizes_vram_overrun_and_throttle(self):
        b = RunMetrics(candidate_id="B0", rung=2, ok=True, prefill_tok_s=1000, decode_tok_s=50, concurrent_tok_s=90, ttft_ms=500)
        c_clean = RunMetrics(candidate_id="C1", rung=2, ok=True, prefill_tok_s=1100, decode_tok_s=55, concurrent_tok_s=100, ttft_ms=450, peak_vram_mib=6000)
        c_hot = RunMetrics(candidate_id="C2", rung=2, ok=True, prefill_tok_s=1100, decode_tok_s=55, concurrent_tok_s=100, ttft_ms=450, peak_vram_mib=8000, ambient=AmbientSummary(throttled=True))
        self.assertGreater(
            compute_composite_score(c_clean, b, safe_vram_mib=6500),
            compute_composite_score(c_hot, b, safe_vram_mib=6500),
        )

    def test_runner_build_env_sets_ggml_no_backtrace(self):
        probe = HardwareProbe(
            os_name="linux",
            platform_tier="linux_cuda_24g",
            backend="cuda",
            cpu_model="x86_64",
            cpu_logical=16,
            cpu_physical=8,
            cpu_p_cores=8,
            cpu_features=["avx2"],
            numa_nodes=1,
            ram_total_mib=65536,
            ram_available_mib=48000,
            ram_limit_mib=None,
            effective_ram_mib=48000,
            safe_cpu_threads=6,
            disk_seq_mb_s=3000.0,
            disk_rand_mb_s=200.0,
            thermal_state="nominal",
            gpus=[],
            idle_gpu_indices=[0],
            busy_gpu_indices=[],
            selected_gpus=[0],
            probe_ms=1.0,
        )
        runner = EngineRunner(probe, engine_path="/tmp/strata-poly", model_path="/tmp/m.gguf")
        try:
            clean_env = {k: v for k, v in os.environ.items() if k not in ("GGML_NO_BACKTRACE", "STRATA_BACKTRACE")}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                env = runner._build_env(Candidate(id="B0", label="base", is_baseline=True))
                self.assertEqual(env.get("GGML_NO_BACKTRACE"), "1")
            bt_env = dict(clean_env)
            bt_env["STRATA_BACKTRACE"] = "1"
            with mock.patch.dict(os.environ, bt_env, clear=True):
                env_bt = runner._build_env(Candidate(id="B0", label="base", is_baseline=True))
                self.assertNotIn("GGML_NO_BACKTRACE", env_bt)
        finally:
            runner.close()

    def test_stream_chat_rejects_sse_error_payload_and_finish_reason(self):
        from serve.autotune import runner as runner_mod

        class _FakeResp:
            def __init__(self, lines: list[bytes]):
                self._lines = list(lines)

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def __iter__(self):
                return iter(self._lines)

        with mock.patch.object(
            runner_mod._LOOPBACK_OPENER,
            "open",
            return_value=_FakeResp([
                b'data: {"error":{"message":"cuda oom during decode"}}\n',
                b"data: [DONE]\n",
            ]),
        ):
            with self.assertRaisesRegex(RuntimeError, "cuda oom during decode"):
                runner_mod._http_sse_completion("http://127.0.0.1:18080", "m", "hi", max_tokens=8)

        with mock.patch.object(
            runner_mod._LOOPBACK_OPENER,
            "open",
            return_value=_FakeResp([
                b'data: {"choices":[{"delta":{"content":"x"},"finish_reason":"error"}]}\n',
                b"data: [DONE]\n",
            ]),
        ):
            with self.assertRaisesRegex(RuntimeError, "finish_reason=error"):
                runner_mod._http_sse_completion("http://127.0.0.1:18080", "m", "hi", max_tokens=8)

    def test_launcher_autotune_preserves_vision_vram_reserve_floor(self):
        from serve.server_parts import launcher

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe_f = root / "strata-poly"
            mod_f = root / "m.gguf"
            exe_f.write_bytes(b"bin")
            mod_f.write_bytes(b"gguf")
            cfg_file = root / "strata-qwen4.json"
            base = {
                "exe": "strata-poly",
                "cwd": ".",
                "args": ["--model", "m.gguf", "--vram-reserve-mib", "1800"],
                "vision": {"gpu": True, "exe": "strata-vision"},
                "env": {},
            }
            paths = resolve_config_paths(base, str(cfg_file))
            fake_p = HardwareProbe(
                os_name="linux",
                platform_tier="linux_cuda_pro",
                backend="cuda",
                cpu_model="x86_64",
                cpu_logical=32,
                cpu_physical=16,
                cpu_p_cores=16,
                cpu_features=["avx512f"],
                numa_nodes=1,
                ram_total_mib=131072,
                ram_available_mib=100000,
                ram_limit_mib=None,
                effective_ram_mib=100000,
                safe_cpu_threads=12,
                disk_seq_mb_s=4000.0,
                disk_rand_mb_s=300.0,
                thermal_state="nominal",
                gpus=[],
                idle_gpu_indices=[0],
                busy_gpu_indices=[],
                selected_gpus=[0],
                probe_ms=1.0,
            )
            fp = hardware_fingerprint(
                fake_p,
                model_path=paths["model"],
                engine_path=paths["exe"],
                draft_model=paths["draft_model"],
                goal="agent",
                config_max_vram_mib=None,
                multi_gpu=False,
            )
            sp = root / "profiles.json"
            ProfileStore(sp).save(
                fp,
                {
                    "verified": True,
                    "rollback_to_default": False,
                    "quality_tier": "lossless",
                    "winner_id": "cuda_vram_pool_tight",
                    "gain_pct": 8.5,
                    "recommended_args": ["--vram-pool", "--vram-reserve-mib", "512"],
                    "recommended_env": {},
                },
            )
            with mock.patch("serve.autotune.probe.probe_hardware", return_value=fake_p):
                out = launcher._apply_autotune_profile(base, "auto", str(sp), str(cfg_file))
            self.assertIn("--vram-pool", out["args"])
            idx = out["args"].index("--vram-reserve-mib")
            self.assertEqual(out["args"][idx + 1], "1800")

    def test_discover_installed_config_honors_user_dirs_and_companion_data_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Name terminal_root with 'a_' prefix and user dirs with 'z_' prefix to verify
            # search-root precedence wins over lexicographical path ordering.
            term_dir = root / "a_terminal"
            term_dir.mkdir()
            cfg_dir = root / "z_user_cfg"
            cfg_dir.mkdir()
            data_dir = root / "z_user_data"
            models_dir = root / "z_user_models"
            df2_dir = data_dir / "dflash2" / "Qwen4-DFlash2"
            df2_dir.mkdir(parents=True)
            (df2_dir / "config.json").write_text("{}", encoding="utf-8")
            (df2_dir / "model.safetensors").write_bytes(b"st")
            models_df2 = models_dir / "Qwen4-DFlash2-ModelsDir"
            models_df2.mkdir(parents=True)
            (models_df2 / "config.json").write_text("{}", encoding="utf-8")
            (models_df2 / "model.safetensors").write_bytes(b"st")
            nested_mod = data_dir / "models" / "qwen4" / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
            nested_mod.parent.mkdir(parents=True)
            nested_mod.write_bytes(b"gguf")
            exe_f = root / "strata-poly"
            exe_f.write_bytes(b"bin")
            cfg_payload = json.dumps({"exe": str(exe_f), "args": ["--model", str(nested_mod)], "model_name": "qwen4"})
            term_cfg = term_dir / "strata-qwen4.json"
            term_cfg.write_text(cfg_payload, encoding="utf-8")
            user_cfg = cfg_dir / "strata-qwen4.json"
            user_cfg.write_text(cfg_payload, encoding="utf-8")

            # 1) Explicit POLYSTRATA_CONFIG_DIR beats competing runnable config in terminal_root
            with mock.patch.dict(
                os.environ,
                {
                    "POLYSTRATA_CONFIG_DIR": str(cfg_dir),
                    "POLYSTRATA_DATA_DIR": str(data_dir),
                    "POLYSTRATA_MODELS_DIR": str(models_dir),
                },
                clear=False,
            ):
                found = discover_installed_config(term_dir)
                self.assertIsNotNone(found)
                self.assertEqual(found.resolve(), user_cfg.resolve())
                assets = discover_companion_assets(str(nested_mod))
                self.assertIn(str(df2_dir), assets["draft_models"])
                self.assertIn(str(models_df2), assets["draft_models"])

            # 2) Default persistent_config_dir() (LOCALAPPDATA / XDG_CONFIG_HOME) also beats terminal_root
            def_base = root / "z_default_base"
            def_cfg_dir = (def_base / "PolyStrata" / "config") if os.name == "nt" else (def_base / "polystrata")
            def_cfg_dir.mkdir(parents=True)
            def_cfg = def_cfg_dir / "strata-qwen4.json"
            def_cfg.write_text(cfg_payload, encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {
                    "POLYSTRATA_CONFIG_DIR": "",
                    "STRATA_CONTROL_INSTALL": "",
                    "STRATA_INSTALL_DIR": "",
                    "LOCALAPPDATA": str(def_base),
                    "XDG_CONFIG_HOME": str(def_base),
                },
                clear=False,
            ):
                found_def = discover_installed_config(term_dir)
                self.assertIsNotNone(found_def)
                self.assertEqual(found_def.resolve(), def_cfg.resolve())

            # 3) OSError from Path.cwd() and PermissionError from Path.is_dir() must not crash
            with mock.patch.dict(os.environ, {"POLYSTRATA_CONFIG_DIR": str(cfg_dir)}, clear=False):
                with mock.patch.object(Path, "cwd", side_effect=OSError("deleted cwd")):
                    found_nocwd = discover_installed_config(term_dir)
                    self.assertEqual(found_nocwd.resolve(), user_cfg.resolve())
                with mock.patch.object(Path, "is_dir", side_effect=PermissionError("denied")):
                    res = discover_companion_assets(str(nested_mod))
                    self.assertEqual(res["draft_models"], [])

    def test_mac_24g_closed_loop_memory_layer_planner_and_tier_isolation(self):
        expected_base_env = {
            "STRATA_METAL_AIMD_UMA": "1",
            "STRATA_METAL_DISK_KV_DIRECT_MOUNT": "1",
            "STRATA_METAL_KV_COLD_INTERLEAVE": "1",
            "STRATA_METAL_FAST_LOAD": "1",
            "STRATA_METAL_GROW_FAST_LOAD": "1",
            "STRATA_METAL_HK_FLAT_PREFILL": "1",
            "STRATA_METAL_MMQ_SIZED_ALLOC": "1",
            "STRATA_METAL_END_READ_STAGE_FREE": "1",
            "STRATA_METAL_END_READ_UNCLAMP": "1",
            "STRATA_METAL_MOE_AGG_WINDOW": "12288",
            "STRATA_METAL_PARTIAL_AUTO_WINDOW": "3",
            "STRATA_POLY_BCO_WARM_RESUME": "1",
        }
        expected_qwen4_env = {**expected_base_env, "STRATA_PLE_GLOBAL_PREFETCH": "1"}

        with mock.patch("serve.autotune.probe._probe_ram_mib", return_value=(24576, 18000)):
            p_24g = probe_hardware(skip_disk_bench=True, run_fn=_mock_mac_pmset, os_override="darwin")
        self.assertEqual(p_24g.platform_tier, "mac_24g")
        self.assertEqual(p_24g.backend, "metal")
        self.assertEqual(p_24g.effective_ram_mib, 24576)

        # 1) Qwen4 on mac_24g in fast mode (8K): mac_24g_aimd_memory_layer is first non-baseline arm
        cands_q4_fast = plan_candidates(
            p_24g,
            model_path="Qwen4-35B-A3B-UD-IQ3_S.gguf",
            supported_flags=_ALL_FLAGS,
            mode="fast",
            preset="balanced",
            max_context=8192,
            has_ple_gguf=True,
        )
        self.assertEqual(cands_q4_fast[0].id, "B0")
        self.assertEqual(cands_q4_fast[1].id, "mac_24g_aimd_memory_layer")
        m24_q4 = cands_q4_fast[1]
        self.assertTrue(m24_q4.lossless)
        self.assertEqual(m24_q4.quality_tier, "lossless")
        self.assertTrue(m24_q4.is_degrade_safe)
        self.assertEqual(m24_q4.category, "memory")
        self.assertIn("--ple-direct", m24_q4.args)
        self.assertNotIn("--kv-block-cache", m24_q4.args)
        self.assertIn("--threads", m24_q4.args)
        self.assertEqual(m24_q4.env, expected_qwen4_env)
        ids_fast = [c.id for c in cands_q4_fast]
        self.assertNotIn("mac_prompt_4096", ids_fast)
        self.assertNotIn("mac_partial_w8", ids_fast)
        self.assertIn("mac_prompt_2048_prefetch", ids_fast)
        self.assertIn("mac_ple_direct_p2048", ids_fast)

        # Qwen4 on mac_24g in balanced mode at 16K & 64K: NEVER emits bare --kv-block-cache on mac_24g_aimd_memory_layer
        for long_ctx in (16384, 65536):
            cands_q4_bal = plan_candidates(
                p_24g,
                model_path="Qwen4-35B-A3B-UD-IQ3_S.gguf",
                supported_flags=_ALL_FLAGS,
                mode="balanced",
                preset="balanced",
                max_context=long_ctx,
                has_ple_gguf=True,
            )
            ids_bal = [c.id for c in cands_q4_bal]
            self.assertEqual(ids_bal[1], "mac_24g_aimd_memory_layer")
            self.assertNotIn("--kv-block-cache", cands_q4_bal[1].args)
            self.assertIn("--ple-direct", cands_q4_bal[1].args)
            self.assertEqual(cands_q4_bal[1].env, expected_qwen4_env)
            self.assertIn("mac_prompt_2048_prefetch", ids_bal)
            self.assertIn("mac_ple_direct_p2048", ids_bal)
            self.assertIn("mac_partial_w4", ids_bal)
            self.assertIn("mac_kv_block_safe", ids_bal)
            self.assertNotIn("mac_prompt_4096", ids_bal)
            self.assertNotIn("mac_partial_w8", ids_bal)
            self.assertFalse(any("--prompt-batch" in c.args and "4096" in c.args for c in cands_q4_bal))
            self.assertFalse(any("--partial-window" in c.args and "8" in c.args for c in cands_q4_bal))

            # joint_max_speed combining mac_24g_aimd_memory_layer + speed_kv_k8v4 never emits --kv-block-cache
            c_k8v4 = next(c for c in cands_q4_bal if c.id == "speed_kv_k8v4")
            joint_k8v4 = synthesize_joint_candidates(
                [(1.20, cands_q4_bal[1]), (1.15, c_k8v4)],
                existing_arg_keys={candidate_dedup_key(c.args, c.env) for c in cands_q4_bal},
                supported_flags=_ALL_FLAGS,
            )
            j_ms = next(c for c in joint_k8v4 if c.id == "joint_max_speed")
            self.assertIn("--kv", j_ms.args)
            self.assertIn("k8v4", j_ms.args)
            self.assertNotIn("--kv-block-cache", j_ms.args)
            self.assertEqual(j_ms.env, expected_qwen4_env)

        # 2) Qwen3.6 (qwen35moe) at 16K on mac_24g: no --kv-block-cache, no --ple-direct, no STRATA_PLE_GLOBAL_PREFETCH
        cands_q36 = plan_candidates(
            p_24g,
            model_path="Qwen3.6-30B-A3B.gguf",
            supported_flags=_ALL_FLAGS,
            mode="balanced",
            preset="balanced",
            max_context=16384,
            has_ple_gguf=False,
        )
        m24_q36 = next(c for c in cands_q36 if c.id == "mac_24g_aimd_memory_layer")
        self.assertNotIn("--kv-block-cache", m24_q36.args)
        self.assertNotIn("--ple-direct", m24_q36.args)
        self.assertEqual(m24_q36.env, expected_base_env)
        self.assertNotIn("STRATA_PLE_GLOBAL_PREFETCH", m24_q36.env)

        # 3) Binary lacking --ple-direct in supported_flags retains mac_24g_aimd_memory_layer without --ple-direct/prefetch
        cands_no_ple_flag = plan_candidates(
            p_24g,
            model_path="Qwen4-35B-A3B-UD-IQ3_S.gguf",
            supported_flags=_ALL_FLAGS - {"--ple-direct"},
            mode="fast",
            preset="lossless",
            max_context=16384,
            has_ple_gguf=True,
        )
        m24_nople = next((c for c in cands_no_ple_flag if c.id == "mac_24g_aimd_memory_layer"), None)
        self.assertIsNotNone(m24_nople)
        self.assertNotIn("--ple-direct", m24_nople.args)
        self.assertNotIn("--kv-block-cache", m24_nople.args)
        self.assertEqual(m24_nople.env, expected_base_env)
        self.assertNotIn("STRATA_PLE_GLOBAL_PREFETCH", m24_nople.env)

        # 4) Non-Qwen4 model without PLE on mac_24g: no --ple-direct and no STRATA_PLE_GLOBAL_PREFETCH
        cands_muse = plan_candidates(
            p_24g,
            model_path="Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
            supported_flags=_ALL_FLAGS,
            mode="balanced",
            preset="lossless",
            max_context=8192,
            has_ple_gguf=False,
        )
        m24_muse = next(c for c in cands_muse if c.id == "mac_24g_aimd_memory_layer")
        self.assertNotIn("--ple-direct", m24_muse.args)
        self.assertNotIn("--kv-block-cache", m24_muse.args)
        self.assertEqual(m24_muse.env, expected_base_env)
        self.assertNotIn("STRATA_PLE_GLOBAL_PREFETCH", m24_muse.env)
        ids_muse = [c.id for c in cands_muse]
        self.assertNotIn("mac_ple_direct_p2048", ids_muse)
        self.assertNotIn("mac_prompt_4096", ids_muse)
        self.assertNotIn("mac_partial_w8", ids_muse)

        # 5) mac_16g and mac_high_mem preserve existing behavior unchanged
        with mock.patch("serve.autotune.probe._probe_ram_mib", return_value=(16384, 12000)):
            p_16g = probe_hardware(skip_disk_bench=True, run_fn=_mock_mac_pmset, os_override="darwin")
        with mock.patch("serve.autotune.probe._probe_ram_mib", return_value=(65536, 48000)):
            p_64g = probe_hardware(skip_disk_bench=True, run_fn=_mock_mac_pmset, os_override="darwin")
        self.assertEqual(p_16g.platform_tier, "mac_16g")
        self.assertEqual(p_64g.platform_tier, "mac_high_mem")

        ids_16g = [
            c.id
            for c in plan_candidates(
                p_16g,
                model_path="Qwen4-35B.gguf",
                supported_flags=_ALL_FLAGS,
                mode="balanced",
                preset="lossless",
                has_ple_gguf=True,
            )
        ]
        self.assertIn("mac_16g_swap_ple", ids_16g)
        self.assertNotIn("mac_24g_aimd_memory_layer", ids_16g)
        self.assertNotIn("mac_prompt_4096", ids_16g)
        self.assertNotIn("mac_partial_w8", ids_16g)

        ids_64g = [
            c.id
            for c in plan_candidates(
                p_64g,
                model_path="Qwen4-35B.gguf",
                supported_flags=_ALL_FLAGS,
                mode="balanced",
                preset="lossless",
                has_ple_gguf=True,
            )
        ]
        self.assertIn("mac_prompt_4096", ids_64g)
        self.assertIn("mac_partial_w8", ids_64g)
        self.assertNotIn("mac_24g_aimd_memory_layer", ids_64g)
        self.assertNotIn("mac_16g_swap_ple", ids_64g)

    def test_candidate_env_dedup_and_joint_synthesis(self):
        # 1) candidate_dedup_key backward compatibility & env discrimination
        self.assertEqual(candidate_dedup_key(["--threads", "6"]), ("--threads", "6"))
        self.assertEqual(candidate_dedup_key(["--threads", "6"], None), ("--threads", "6"))
        self.assertEqual(candidate_dedup_key(["--threads", "6"], {}), ("--threads", "6"))
        k_env_a = candidate_dedup_key(["--threads", "6"], {"B": "2", "A": "1"})
        k_env_b = candidate_dedup_key(["--threads", "6"], {"A": "1", "B": "2"})
        k_env_c = candidate_dedup_key(["--threads", "6"], {"A": "1", "B": "3"})
        self.assertEqual(k_env_a, ("--threads", "6", "__ENV__", "A=1", "B=2"))
        self.assertEqual(k_env_a, k_env_b)
        self.assertNotEqual(k_env_a, k_env_c)
        self.assertNotEqual(k_env_a, candidate_dedup_key(["--threads", "6"], {}))

        # 2) plan_candidates delegates dedup to candidate_dedup_key and keeps same-args different-env arms
        with mock.patch("serve.autotune.probe._probe_ram_mib", return_value=(24576, 18000)):
            p_24g = probe_hardware(skip_disk_bench=True, run_fn=_mock_mac_pmset, os_override="darwin")
        with mock.patch(
            "serve.autotune.planner.candidate_dedup_key", wraps=candidate_dedup_key
        ) as dedup_spy:
            cands_24 = plan_candidates(
                p_24g,
                model_path="Muse-Glimmer-1.5-30B.gguf",
                supported_flags=_ALL_FLAGS,
                mode="balanced",
                preset="lossless",
            )
            self.assertGreaterEqual(dedup_spy.call_count, len(cands_24))
        keys_24 = [candidate_dedup_key(c.args, c.env) for c in cands_24]
        self.assertEqual(len(keys_24), len(set(keys_24)))
        # Directly verify plan_candidates keeps an arm whose args match B0 when its env differs
        with mock.patch(
            "serve.autotune.planner._budget_base_args",
            return_value=[],
        ):
            orig_cand = Candidate

            def _same_args_b0_wrapper(*args, **kwargs):
                c = orig_cand(*args, **kwargs)
                if c.id == "mac_24g_aimd_memory_layer":
                    c.args = []
                return c

            with mock.patch("serve.autotune.planner.Candidate", side_effect=_same_args_b0_wrapper):
                cands_same_args = plan_candidates(
                    p_24g,
                    model_path="Muse-Glimmer-1.5-30B.gguf",
                    supported_flags=_ALL_FLAGS,
                    mode="fast",
                    preset="lossless",
                )
        self.assertEqual(cands_same_args[0].id, "B0")
        self.assertEqual(cands_same_args[0].args, [])
        self.assertEqual(cands_same_args[1].id, "mac_24g_aimd_memory_layer")
        self.assertEqual(cands_same_args[1].args, [])
        self.assertIn("STRATA_METAL_AIMD_UMA", cands_same_args[1].env)

        # 3) synthesize_joint_candidates merges & preserves env (high score overrides overlap) + legacy tuple(args) compat
        c_mem = Candidate(
            id="mac_24g_aimd_memory_layer",
            label="24G mem",
            args=["--ple-direct", "--threads", "6"],
            env={"STRATA_METAL_AIMD_UMA": "1", "STRATA_METAL_MOE_AGG_WINDOW": "12288", "CONFLICT_K": "high"},
            category="memory",
            lossless=True,
        )
        c_pf = Candidate(
            id="mac_prompt_2048_prefetch",
            label="Prefill 2048",
            args=["--prompt-batch", "2048", "--prefill-prefetch", "--threads", "6"],
            env={"STRATA_METAL_FAST_LOAD": "1", "CONFLICT_K": "low"},
            category="prefill",
            lossless=True,
        )
        c_kv = Candidate(
            id="speed_kv_nvfp4",
            label="KV nvfp4",
            args=["--kv", "nvfp4", "--prompt-batch", "2048", "--threads", "6"],
            env={"KV_ONLY": "1", "CONFLICT_K": "ms"},
            category="kv_quant",
            lossless=False,
        )
        # Seed existing_arg_keys using legacy {tuple(args)} INCLUDING the merged_ll args with NO env:
        # joint_lossless must still be synthesized because its merged env differs from empty env!
        merged_ll_args_no_env = ("--prompt-batch", "2048", "--prefill-prefetch", "--ple-direct", "--threads", "6")
        existing_legacy = {tuple(c_mem.args), tuple(c_pf.args), tuple(c_kv.args), merged_ll_args_no_env}
        joint = synthesize_joint_candidates(
            [(1.25, c_mem), (1.10, c_pf), (1.18, c_kv)],
            existing_arg_keys=existing_legacy,
            supported_flags=_ALL_FLAGS,
        )
        j_ll = next(c for c in joint if c.id == "joint_lossless")
        j_ms = next(c for c in joint if c.id == "joint_max_speed")
        self.assertEqual(
            j_ll.env,
            {
                "STRATA_METAL_AIMD_UMA": "1",
                "STRATA_METAL_MOE_AGG_WINDOW": "12288",
                "STRATA_METAL_FAST_LOAD": "1",
                "CONFLICT_K": "high",
            },
        )
        self.assertEqual(
            j_ms.env,
            {
                "STRATA_METAL_AIMD_UMA": "1",
                "STRATA_METAL_MOE_AGG_WINDOW": "12288",
                "STRATA_METAL_FAST_LOAD": "1",
                "KV_ONLY": "1",
                "CONFLICT_K": "ms",
            },
        )

        # Historical env-less dedup compatibility: existing tuple(merged_args) suppresses duplicate env-less joint arm
        c_plain_a = Candidate(id="a", label="A", args=["--ple-direct"], category="io", lossless=True)
        c_plain_b = Candidate(id="b", label="B", args=["--prompt-batch", "2048"], category="prefill", lossless=True)
        existing_plain = {("--prompt-batch", "2048", "--ple-direct")}
        self.assertEqual(
            synthesize_joint_candidates(
                [(1.2, c_plain_a), (1.1, c_plain_b)],
                existing_arg_keys=existing_plain,
                supported_flags=_ALL_FLAGS,
            ),
            [],
        )

        # 4) run_search seen_keys distinguishes same-args different-env candidates AND preserves env through joint synthesis
        cands_search = [
            Candidate(id="B0", label="Base", args=["--threads", "6"], env={}, is_baseline=True),
            Candidate(
                id="C_env_mem",
                label="Env mem",
                args=["--threads", "6"],
                env={"STRATA_METAL_AIMD_UMA": "1", "STRATA_METAL_DISK_KV_DIRECT_MOUNT": "1"},
                category="memory",
                lossless=True,
            ),
            Candidate(
                id="C_pf",
                label="Prefill",
                args=["--prompt-batch", "2048", "--threads", "6"],
                env={},
                category="prefill",
                lossless=True,
            ),
        ]
        seen_ids: list[str] = []

        def _measure_env(c: Candidate, rung: int) -> RunMetrics:
            seen_ids.append(c.id)
            if c.id == "B0":
                return RunMetrics(
                    candidate_id="B0", rung=rung, ok=True,
                    prefill_tok_s=1000.0, decode_tok_s=40.0, ttft_ms=500.0, concurrent_tok_s=70.0,
                    t0_hash="same_t0", long_t0_hash="same_long", json_valid=True,
                )
            if c.id == "C_env_mem":
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True,
                    prefill_tok_s=1150.0, decode_tok_s=48.0, ttft_ms=440.0, concurrent_tok_s=84.0,
                    t0_hash="same_t0", long_t0_hash="same_long", json_valid=True,
                )
            if c.id == "C_pf":
                return RunMetrics(
                    candidate_id=c.id, rung=rung, ok=True,
                    prefill_tok_s=1250.0, decode_tok_s=42.0, ttft_ms=400.0, concurrent_tok_s=74.0,
                    t0_hash="same_t0", long_t0_hash="same_long", json_valid=True,
                )
            # Synthesized joint_lossless must carry C_env_mem's env!
            self.assertEqual(c.env.get("STRATA_METAL_AIMD_UMA"), "1")
            self.assertEqual(c.env.get("STRATA_METAL_DISK_KV_DIRECT_MOUNT"), "1")
            return RunMetrics(
                candidate_id=c.id, rung=rung, ok=True,
                prefill_tok_s=1350.0, decode_tok_s=52.0, ttft_ms=360.0, concurrent_tok_s=92.0,
                t0_hash="same_t0", long_t0_hash="same_long", json_valid=True,
            )

        rep = run_search(
            p_24g,
            cands_search,
            _measure_env,
            fingerprint="fp_env_joint",
            preset="lossless",
            supported_flags=_ALL_FLAGS,
            cooldown_s=0.0,
        )
        self.assertIn("joint_lossless", seen_ids)
        self.assertEqual(rep.status, "improved")
        self.assertEqual(rep.winner_id, "joint_lossless")
        self.assertEqual(
            rep.recommended_env,
            {"STRATA_METAL_AIMD_UMA": "1", "STRATA_METAL_DISK_KV_DIRECT_MOUNT": "1"},
        )

    def test_mac_24g_e2e_cli_profile_store_and_server_launcher_env_apply(self):
        from serve.server_parts import launcher

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe_f = root / "strata-poly"
            mod_f = root / "Qwen4-35B-A3B-UD-IQ3_S.gguf"
            exe_f.write_bytes(b"bin")
            mod_f.write_bytes(b"gguf")
            cfg_file = root / "strata-qwen4.json"
            base_cfg = {
                "exe": str(exe_f),
                "cwd": str(root),
                "model_name": "Qwen4-35B",
                "args": ["--model", str(mod_f), "--threads", "4"],
                "user_args": ["--threads", "4"],
                "args_written": ["--model", str(mod_f), "--threads", "4"],
                "env": {"EXISTING_KEY": "keep"},
            }
            cfg_file.write_text(json.dumps(base_cfg), encoding="utf-8")
            store_path = root / "autotune_profiles.json"

            with mock.patch("serve.autotune.probe._probe_ram_mib", return_value=(24576, 18000)):
                p_24g = probe_hardware(skip_disk_bench=True, run_fn=_mock_mac_pmset, os_override="darwin")
            self.assertEqual(p_24g.platform_tier, "mac_24g")

            def _mock_run_cand(_self, cand: Candidate, rung: int) -> RunMetrics:
                if cand.id == "mac_24g_aimd_memory_layer":
                    return RunMetrics(
                        candidate_id=cand.id, rung=rung, ok=True,
                        prefill_tok_s=1380.0, decode_tok_s=58.0, ttft_ms=340.0, concurrent_tok_s=95.0,
                        t0_hash="m24_t0_ok", long_t0_hash="m24_long_ok", json_valid=True,
                    )
                if cand.id == "B0":
                    return RunMetrics(
                        candidate_id="B0", rung=rung, ok=True,
                        prefill_tok_s=1000.0, decode_tok_s=45.0, ttft_ms=480.0, concurrent_tok_s=72.0,
                        t0_hash="m24_t0_ok", long_t0_hash="m24_long_ok", json_valid=True,
                    )
                return RunMetrics(
                    candidate_id=cand.id, rung=rung, ok=True,
                    prefill_tok_s=1020.0, decode_tok_s=45.5, ttft_ms=470.0, concurrent_tok_s=73.0,
                    t0_hash="m24_t0_ok", long_t0_hash="m24_long_ok", json_valid=True,
                )

            buf_out: list[str] = []
            with (
                mock.patch("serve.autotune.cli.probe_hardware", return_value=p_24g),
                mock.patch("serve.autotune.cli.discover_supported_flags", return_value=_ALL_FLAGS),
                mock.patch("serve.autotune.cli.EngineRunner.warmup", return_value=None),
                mock.patch("serve.autotune.cli.EngineRunner.run_candidate", _mock_run_cand),
                mock.patch("builtins.print", side_effect=lambda *a, **kw: buf_out.append(" ".join(str(x) for x in a))),
            ):
                rc = run_tune_cli(
                    [
                        "--config", str(cfg_file),
                        "--profile-path", str(store_path),
                        "--fast",
                        "--preset", "lossless",
                        "--json",
                    ]
                )

            self.assertEqual(rc, 0)
            rep = json.loads("\n".join(buf_out))
            self.assertEqual(rep["status"], "improved")
            self.assertEqual(rep["winner_id"], "mac_24g_aimd_memory_layer")
            self.assertTrue(rep["verified"])
            expected_env = {
                "STRATA_METAL_AIMD_UMA": "1",
                "STRATA_METAL_DISK_KV_DIRECT_MOUNT": "1",
                "STRATA_METAL_KV_COLD_INTERLEAVE": "1",
                "STRATA_METAL_FAST_LOAD": "1",
                "STRATA_METAL_GROW_FAST_LOAD": "1",
                "STRATA_METAL_HK_FLAT_PREFILL": "1",
                "STRATA_METAL_MMQ_SIZED_ALLOC": "1",
                "STRATA_METAL_END_READ_STAGE_FREE": "1",
                "STRATA_METAL_END_READ_UNCLAMP": "1",
                "STRATA_METAL_MOE_AGG_WINDOW": "12288",
                "STRATA_METAL_PARTIAL_AUTO_WINDOW": "3",
                "STRATA_POLY_BCO_WARM_RESUME": "1",
                "STRATA_PLE_GLOBAL_PREFETCH": "1",
            }
            self.assertEqual(rep["recommended_env"], expected_env)

            # Verify persisted ProfileStore entry & apply_profile_to_config
            stored = ProfileStore(store_path).get(rep["fingerprint"])
            self.assertIsNotNone(stored)
            self.assertEqual(stored["recommended_env"], expected_env)

            applied_direct = apply_profile_to_config(base_cfg, stored, preset="auto", environ={})
            self.assertIn("--ple-direct", applied_direct["args"])
            self.assertEqual(applied_direct["args"][applied_direct["args"].index("--threads") + 1], "4")
            for k, v in expected_env.items():
                self.assertEqual(applied_direct["env"].get(k), v)
            self.assertEqual(applied_direct["env"].get("EXISTING_KEY"), "keep")

            # Verify server.py launcher merges recommended_env cleanly & logs effective env on startup
            srv_logs: list[str] = []
            with (
                mock.patch("serve.autotune.probe.probe_hardware", return_value=p_24g),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("builtins.print", side_effect=lambda *a, **kw: srv_logs.append(" ".join(str(x) for x in a))),
            ):
                applied_srv = launcher._apply_autotune_profile(base_cfg, "auto", str(store_path), str(cfg_file))
            self.assertIn("--ple-direct", applied_srv["args"])
            self.assertEqual(applied_srv["args"][applied_srv["args"].index("--threads") + 1], "4")
            for k, v in expected_env.items():
                self.assertEqual(applied_srv["env"].get(k), v)
            self.assertEqual(applied_srv["env"].get("EXISTING_KEY"), "keep")
            self.assertTrue(any("env=" in ln and "STRATA_METAL_AIMD_UMA=1" in ln for ln in srv_logs))

            # Verify explicit cfg["env"] pins & shell os.environ overrides are NEVER clobbered
            pinned_cfg = {
                **base_cfg,
                "args": ["--model", str(mod_f), "--threads", "4", "--ple-direct"],
                "user_args": ["--threads", "4", "--ple-direct"],
                "env": {"EXISTING_KEY": "keep", "STRATA_METAL_AIMD_UMA": "0"},
            }
            eff_env_pin = effective_profile_env(
                pinned_cfg,
                stored,
                preset="auto",
                environ={"STRATA_METAL_MOE_AGG_WINDOW": "8192"},
            )
            self.assertNotIn("STRATA_METAL_AIMD_UMA", eff_env_pin)
            self.assertNotIn("STRATA_METAL_MOE_AGG_WINDOW", eff_env_pin)
            self.assertEqual(eff_env_pin.get("STRATA_METAL_KV_COLD_INTERLEAVE"), "1")
            self.assertEqual(eff_env_pin.get("STRATA_POLY_BCO_WARM_RESUME"), "1")

            applied_pin = apply_profile_to_config(
                pinned_cfg,
                stored,
                preset="auto",
                environ={"STRATA_METAL_MOE_AGG_WINDOW": "8192"},
            )
            self.assertEqual(applied_pin["env"]["STRATA_METAL_AIMD_UMA"], "0")
            self.assertNotIn("STRATA_METAL_MOE_AGG_WINDOW", applied_pin["env"])
            self.assertEqual(applied_pin["env"]["STRATA_METAL_DISK_KV_DIRECT_MOUNT"], "1")
            self.assertEqual(applied_pin["env"]["EXISTING_KEY"], "keep")

            # Also verify launcher._apply_autotune_profile respects both pins AND logs env when eff_args is empty!
            pin_logs: list[str] = []
            with (
                mock.patch("serve.autotune.probe.probe_hardware", return_value=p_24g),
                mock.patch.dict(os.environ, {"STRATA_METAL_MOE_AGG_WINDOW": "8192"}, clear=True),
                mock.patch("builtins.print", side_effect=lambda *a, **kw: pin_logs.append(" ".join(str(x) for x in a))),
            ):
                applied_srv_pin = launcher._apply_autotune_profile(pinned_cfg, "auto", str(store_path), str(cfg_file))
            self.assertEqual(applied_srv_pin["env"]["STRATA_METAL_AIMD_UMA"], "0")
            self.assertNotIn("STRATA_METAL_MOE_AGG_WINDOW", applied_srv_pin["env"])
            self.assertEqual(applied_srv_pin["env"]["STRATA_METAL_DISK_KV_DIRECT_MOUNT"], "1")
            self.assertTrue(
                any(
                    "autotune profile applied" in ln
                    and "env=" in ln
                    and "STRATA_METAL_DISK_KV_DIRECT_MOUNT=1" in ln
                    and "STRATA_METAL_AIMD_UMA=" not in ln
                    and "STRATA_METAL_MOE_AGG_WINDOW=" not in ln
                    for ln in pin_logs
                )
            )

            # Verify None value in recommended_env never deletes pinned keys & stale sidecar blocks env too
            prof_none = {
                **stored,
                "recommended_env": {
                    "EXISTING_KEY": None,
                    "STRATA_METAL_AIMD_UMA": None,
                    "STRATA_METAL_FAST_LOAD": "1",
                },
            }
            applied_none = apply_profile_to_config(
                pinned_cfg, prof_none, preset="auto", environ={"STRATA_METAL_MOE_AGG_WINDOW": "8192"}
            )
            self.assertEqual(applied_none["env"]["EXISTING_KEY"], "keep")
            self.assertEqual(applied_none["env"]["STRATA_METAL_AIMD_UMA"], "0")
            self.assertEqual(applied_none["env"]["STRATA_METAL_FAST_LOAD"], "1")

            prof_stale = {
                **stored,
                "recommended_args": ["--dflash2", str(root / "missing_dflash2"), "--ple-direct"],
            }
            self.assertEqual(effective_profile_env(base_cfg, prof_stale, preset="auto", environ={}), {})
            self.assertEqual(apply_profile_to_config(base_cfg, prof_stale, preset="auto", environ={}), base_cfg)

            # Verify serve.autotune re-exports effective_profile_env
            import serve.autotune as autotune_pkg
            self.assertIs(autotune_pkg.effective_profile_env, effective_profile_env)

            # Verify CLI --dry-run and non-JSON + --report-md visibly surface candidate & active env vars
            dry_lines: list[str] = []
            with (
                mock.patch("serve.autotune.cli.probe_hardware", return_value=p_24g),
                mock.patch("serve.autotune.cli.discover_supported_flags", return_value=_ALL_FLAGS),
                mock.patch("builtins.print", side_effect=lambda *a, **kw: dry_lines.append(" ".join(str(x) for x in a))),
            ):
                rc_dry = run_tune_cli(["--config", str(cfg_file), "--dry-run", "--fast", "--preset", "lossless"])
            self.assertEqual(rc_dry, 0)
            dry_txt = "\n".join(dry_lines)
            self.assertIn("mac_24g_aimd_memory_layer", dry_txt)
            self.assertIn("env=", dry_txt)
            self.assertIn("STRATA_METAL_AIMD_UMA=1", dry_txt)
            self.assertIn("STRATA_METAL_KV_COLD_INTERLEAVE=1", dry_txt)

            md_path = root / "report.md"
            human_lines: list[str] = []
            with (
                mock.patch("serve.autotune.cli.probe_hardware", return_value=p_24g),
                mock.patch("serve.autotune.cli.discover_supported_flags", return_value=_ALL_FLAGS),
                mock.patch("serve.autotune.cli.EngineRunner.warmup", return_value=None),
                mock.patch("serve.autotune.cli.EngineRunner.run_candidate", _mock_run_cand),
                mock.patch("builtins.print", side_effect=lambda *a, **kw: human_lines.append(" ".join(str(x) for x in a))),
            ):
                rc_md = run_tune_cli(
                    [
                        "--config", str(cfg_file),
                        "--no-save",
                        "--fast",
                        "--preset", "lossless",
                        "--report-md", str(md_path),
                    ]
                )
            self.assertEqual(rc_md, 0)
            human_txt = "\n".join(human_lines)
            self.assertIn("Active :", human_txt)
            self.assertIn("env=", human_txt)
            self.assertIn("STRATA_METAL_AIMD_UMA=1", human_txt)
            md_txt = md_path.read_text(encoding="utf-8")
            self.assertIn("**Active Env**:", md_txt)
            self.assertIn("STRATA_METAL_AIMD_UMA=1", md_txt)
            self.assertIn("STRATA_POLY_BCO_WARM_RESUME=1", md_txt)


if __name__ == "__main__":
    unittest.main()
