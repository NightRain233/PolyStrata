"""Gate 8A: Consumer hardware default-config matrix contract tests.

Sweeps the full Cartesian product of consumer PC & Mac configurations:
- Discrete VRAM in {8, 12, 16, 24} GiB x RAM in {16, 32, 64} GiB x OS in {Windows, Linux}
- Apple Silicon UMA RAM in {16, 24, 64} GiB on macOS
- CPU topologies: (6C/12T uniform SMT), (8C/16T uniform SMT), (6P+8E hybrid)
- Qwen4 quantizations: 2-bit (IQ2_S, UD-Q2_K_XL), 3-bit (IQ3_XXS, IQ3_S), 4-bit (UD-Q4_K_XL)

Verifies:
1. 0 cases emit --kv nvfp4 on ANY unmeasured fallback tier OR ANY <3.75 bpw quantization.
2. 0 cases emit --snap-dtype fp16.
3. Non-hybrid uniform SMT CPUs (6C/12T, 8C/16T) cap default threads at <= physical_cores
   (6 and 8 respectively), while hybrid CPUs (6P+8E) preserve hybrid_pool_workers (9).
4. Tight-VRAM (<= 16 GiB, e.g. 8G / 12G RTX 5070 / 16G RTX 4060 Ti) partially-resident
   Qwen4 configs trigger draft_vocab even with 32/64 GiB host RAM, gracefully warn without
   crashing when draft_vocab.bin is absent on disk, and honor overrides / incompatibilities.

Pure CPU, zero GPU required.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(TERMINAL_ROOT), str(TERMINAL_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import setup  # noqa: E402
from serve import linger_profile as LP  # noqa: E402
from serve.server_parts import precision_guard as PG  # noqa: E402

GIB = 1024 * 1024 * 1024

CPU_TOPOLOGIES: tuple[tuple[str, dict], ...] = (
    ("6c12t_uniform", {"physical_cores": 6, "logical_cores": 12, "perf_cores": 0, "eff_cores": 0, "is_hybrid": False}),
    ("8c16t_uniform", {"physical_cores": 8, "logical_cores": 16, "perf_cores": 0, "eff_cores": 0, "is_hybrid": False}),
    ("6p8e_hybrid", {"physical_cores": 14, "logical_cores": 20, "perf_cores": 6, "eff_cores": 8, "is_hybrid": True}),
)

QWEN4_QUANTS: tuple[tuple[str, float, float], ...] = (
    ("IQ2_S", 3.3, 10.1),
    ("UD-Q2_K_XL", 2.4, 13.3),
    ("IQ3_XXS", 3.4, 12.1),
    ("IQ3_S", 3.5, 13.1),
    ("UD-Q4_K_XL", 3.1, 21.4),
)


def _qwen4_model(quant: str, dense_gib: float, expert_gib: float) -> dict:
    return {
        "path": f"/models/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf",
        "arch": "qwen4exp",
        "raw_arch": "qwen4exp",
        "display_name": f"Qwen4-35B-A3B-{quant}",
        "quantization": quant,
        "supported": True,
        "is_dense": False,
        "is_moe": True,
        "layers": 41,
        "nextn_layers": 1,
        "attention_layers": 11,
        "swa_layers": 0,
        "gdn_layers": 30,
        "heads": 16,
        "kv_heads": 2,
        "head_dim": 256,
        "v_head_dim": 256,
        "gqa_ratio": 8,
        "context_trained": 262144,
        "expert_count": 256,
        "expert_used_count": 8,
        "has_mtp": True,
        "has_ple": True,
        "ple_direct_supported": True,
        "ssm": {"state_size": 128, "group_count": 16, "time_step_rank": 32, "inner_size": 4096},
        "dense_non_ple_bytes": int(dense_gib * GIB),
        "expert_bytes": int(expert_gib * GIB),
        "ple_bytes": int(11.5 * GIB),
        "aux_bytes": 0,
        "split_complete": True,
        "nvfp4_kv_supported": True,
        "q8_kv_supported": True,
    }


def _discrete_gpu_for_vram(vram_gib: int) -> tuple[str, tuple[int, int], int]:
    if vram_gib == 8:
        return ("NVIDIA GeForce RTX 5060", (12, 0), 30)
    if vram_gib == 12:
        return ("NVIDIA GeForce RTX 5070", (12, 0), 48)
    if vram_gib == 16:
        return ("NVIDIA GeForce RTX 4060 Ti", (8, 9), 34)
    return ("NVIDIA GeForce RTX 4090 D", (8, 9), 114)


def _flag_val(args: list[str], flag: str) -> str | None:
    if flag not in args:
        return None
    idx = args.index(flag)
    return args[idx + 1] if idx + 1 < len(args) else None


class ConsumerDefaultConfigMatrixTests(unittest.TestCase):
    def test_discrete_and_mac_cartesian_default_matrix(self):
        with tempfile.TemporaryDirectory() as td:
            real_vocab = Path(td) / "draft_vocab.bin"
            real_vocab.write_bytes(b"\x00" * 64)

            checked = 0
            tight_vram_draft_vocab_hits = 0

            # 1. Discrete GPU matrix: VRAM {8, 12, 16, 24} x RAM {16, 32, 64} x OS {windows, linux} x 3 CPUs x 5 Qwen4 quants
            for vram_gib in (8, 12, 16, 24):
                gpu_name, sm, sm_count = _discrete_gpu_for_vram(vram_gib)
                for ram_gib in (16, 32, 64):
                    for plat in ("windows", "linux"):
                        for cpu_label, cpu_cfg in CPU_TOPOLOGIES:
                            host = {
                                "platform": plat,
                                "backend": "cuda",
                                "topology": "discrete_gpu",
                                "gpu_name": gpu_name,
                                "gpu_cores": sm_count,
                                "sm_major": sm[0],
                                "sm_minor": sm[1],
                                "vram_total_mib": vram_gib * 1024,
                                "vram_available_mib": int(vram_gib * 1024 * 0.9),
                                "ram_total_mib": ram_gib * 1024,
                                "ram_available_mib": int(ram_gib * 1024 * 0.8),
                                "is_windows": (plat == "windows"),
                                "is_wddm": (plat == "windows"),
                                **cpu_cfg,
                            }
                            for quant, dense_g, expert_g in QWEN4_QUANTS:
                                model = _qwen4_model(quant, dense_g, expert_g)
                                plan = LP.plan_linger_profile(
                                    model,
                                    host,
                                    mode="linger",
                                    overrides={"draft_vocab_file": str(real_vocab)},
                                )
                                sp = plan["strata_profile"]
                                args = sp["args"]
                                bpw = plan["effective_bpw"]
                                checked += 1

                                # Assertion 1: 0 cases emit --kv nvfp4 on unmeasured fallback OR < 3.75 bpw
                                if (not plan["matched_whitelist"]) or bpw is None or bpw < PG.BIT3_BPW_THRESHOLD:
                                    self.assertNotEqual(sp["kv"], "nvfp4", (vram_gib, ram_gib, plat, cpu_label, quant))
                                    self.assertNotIn("nvfp4", args, (vram_gib, ram_gib, plat, cpu_label, quant))
                                    self.assertFalse(sp["basinkv"], (vram_gib, ram_gib, plat, cpu_label, quant))

                                # Assertion 2: 0 cases emit --snap-dtype fp16
                                self.assertNotEqual(sp["snap_dtype"], "fp16", (vram_gib, ram_gib, plat, cpu_label, quant))
                                self.assertNotEqual(_flag_val(args, "--snap-dtype"), "fp16")

                                # Assertion 3: non-hybrid SMT CPUs cap default threads <= physical_cores; 6P+8E hybrid -> 9
                                thr = sp["threads"]
                                self.assertIsNotNone(thr, (cpu_label, vram_gib, ram_gib, plat))
                                self.assertEqual(_flag_val(args, "--threads"), str(thr))
                                if not cpu_cfg["is_hybrid"]:
                                    self.assertLessEqual(
                                        thr, cpu_cfg["physical_cores"], (cpu_label, thr, cpu_cfg["physical_cores"])
                                    )
                                    self.assertEqual(thr, cpu_cfg["physical_cores"])
                                else:
                                    self.assertEqual(thr, 9)  # 6 - 1 + 8 // 2

                                # Assertion 4: tight VRAM (<= 16 GiB) partially-resident Qwen4 triggers draft_vocab even on 32/64G RAM
                                if vram_gib <= 16:
                                    # 8G/12G/16G cannot hold 13.4..24.5 GiB + reserve + runtime + 2 GiB headroom -> partial residency
                                    self.assertTrue(sp["draft_vocab"], (vram_gib, ram_gib, plat, quant))
                                    self.assertEqual(_flag_val(args, "--draft-vocab-file"), str(real_vocab))
                                    tight_vram_draft_vocab_hits += 1
                                else:
                                    # 24G VRAM does not trigger tight-VRAM draft_vocab
                                    self.assertFalse(sp["draft_vocab"], (vram_gib, ram_gib, plat, quant))
                                    self.assertNotIn("--draft-vocab-file", args)

            # 2. Apple Silicon UMA matrix: RAM {16, 24, 64} GiB on macOS x 5 Qwen4 quants
            for chip, ram_gib, cores in (
                ("Apple M4", 16, 10),
                ("Apple M3", 24, 10),
                ("Apple M5 Pro", 64, 20),
                ("Apple M2", 24, 10),  # unmeasured fallback Mac
            ):
                host = {
                    "platform": "darwin",
                    "backend": "metal",
                    "topology": "apple_uma",
                    "chip": chip,
                    "gpu_name": chip,
                    "gpu_cores": cores,
                    "ram_total_mib": ram_gib * 1024,
                    "vram_total_mib": int(ram_gib * 1024 * 0.75),
                    "ram_available_mib": int(ram_gib * 1024 * 0.7),
                    "is_windows": False,
                    "is_wddm": False,
                    "physical_cores": 10,
                    "logical_cores": 10,  # Apple Silicon has no SMT
                    "is_hybrid": False,
                }
                for quant, dense_g, expert_g in QWEN4_QUANTS:
                    model = _qwen4_model(quant, dense_g, expert_g)
                    plan = LP.plan_linger_profile(
                        model, host, mode="linger", overrides={"draft_vocab_file": str(real_vocab)},
                    )
                    sp = plan["strata_profile"]
                    args = sp["args"]
                    bpw = plan["effective_bpw"]
                    checked += 1

                    if (not plan["matched_whitelist"]) or bpw is None or bpw < PG.BIT3_BPW_THRESHOLD:
                        self.assertNotEqual(sp["kv"], "nvfp4", (chip, ram_gib, quant))
                        self.assertEqual(sp["kv"], "q8_0", (chip, ram_gib, quant))
                    self.assertNotEqual(sp["snap_dtype"], "fp16", (chip, ram_gib, quant))
                    # Non-SMT Apple Silicon (logical == physical) does not emit redundant --threads
                    self.assertIsNone(sp["threads"])
                    self.assertNotIn("--threads", args)
                    if ram_gib <= 24:
                        self.assertTrue(sp["draft_vocab"], (chip, ram_gib, quant))
                        self.assertEqual(_flag_val(args, "--draft-vocab-file"), str(real_vocab))
                    else:
                        self.assertFalse(sp["draft_vocab"], (chip, ram_gib, quant))
                        self.assertNotIn("--draft-vocab-file", args)

            self.assertEqual(checked, 4 * 3 * 2 * 3 * 5 + 4 * 5)
            self.assertEqual(tight_vram_draft_vocab_hits, 3 * 3 * 2 * 3 * 5)

    def test_rtx_5070_12g_windows_6c12t_community_regression_guard(self):
        """Exact regression test for RTX 5070 12G / 32G RAM / 6C12T Windows feedback."""
        host = {
            "platform": "windows",
            "backend": "cuda",
            "topology": "discrete_gpu",
            "gpu_name": "NVIDIA GeForce RTX 5070",
            "gpu_cores": 48,
            "sm_major": 12,
            "sm_minor": 0,
            "vram_total_mib": 12 * 1024,
            "vram_available_mib": 11 * 1024,
            "ram_total_mib": 32 * 1024,
            "ram_available_mib": 24 * 1024,
            "is_windows": True,
            "is_wddm": True,
            "physical_cores": 6,
            "logical_cores": 12,
            "is_hybrid": False,
        }
        with tempfile.TemporaryDirectory() as td:
            real_vocab = Path(td) / "draft_vocab.bin"
            real_vocab.write_bytes(b"\x00" * 64)
            for quant, dense_g, expert_g in QWEN4_QUANTS:
                plan = LP.plan_linger_profile(
                    _qwen4_model(quant, dense_g, expert_g),
                    host,
                    mode="linger",
                    overrides={"draft_vocab_file": str(real_vocab)},
                )
                sp = plan["strata_profile"]
                self.assertEqual(plan["tier_id"], "cuda-discrete-fallback-10to20g")
                self.assertFalse(plan["matched_whitelist"])
                # Even 4-bit UD-Q4_K_XL on unmeasured 12G RTX 5070 defaults to q8_0 (never nvfp4!)
                self.assertEqual(sp["kv"], "q8_0", quant)
                self.assertEqual(sp["snap_dtype"], "bf16", quant)
                self.assertEqual(sp["threads"], 6, quant)
                self.assertEqual(_flag_val(sp["args"], "--threads"), "6")
                self.assertTrue(sp["draft_vocab"], quant)
                self.assertEqual(_flag_val(sp["args"], "--draft-vocab-file"), str(real_vocab))

    def test_draft_vocab_missing_file_graceful_degradation_and_overrides(self):
        host_5070 = {
            "platform": "windows",
            "backend": "cuda",
            "topology": "discrete_gpu",
            "gpu_name": "NVIDIA GeForce RTX 5070",
            "sm_major": 12,
            "sm_minor": 0,
            "vram_total_mib": 12 * 1024,
            "ram_total_mib": 32 * 1024,
            "is_windows": True,
            "is_wddm": True,
            "physical_cores": 6,
            "logical_cores": 12,
            "is_hybrid": False,
        }
        model = _qwen4_model("IQ3_XXS", 3.4, 12.1)

        # 1. Missing draft_vocab.bin on disk -> gracefully omit flag and emit structured warning (no crash)
        plan_missing = LP.plan_linger_profile(
            model,
            host_5070,
            mode="linger",
            overrides={"draft_vocab_file": "/nonexistent/path/draft_vocab.bin"},
        )
        self.assertFalse(plan_missing["strata_profile"]["draft_vocab"])
        self.assertNotIn("--draft-vocab-file", plan_missing["strata_profile"]["args"])
        self.assertTrue(
            any("draft vocabulary file not found" in w for w in plan_missing["precision_guard_warnings"]),
            plan_missing["precision_guard_warnings"],
        )

        # 2. Explicit --no-draft-vocab (draft_vocab=False) overrides tight-VRAM auto trigger
        with tempfile.TemporaryDirectory() as td:
            real_vocab = Path(td) / "draft_vocab.bin"
            real_vocab.write_bytes(b"\x00" * 64)
            plan_off = LP.plan_linger_profile(
                model,
                host_5070,
                mode="linger",
                overrides={"draft_vocab": False, "draft_vocab_file": str(real_vocab)},
            )
            self.assertFalse(plan_off["strata_profile"]["draft_vocab"])
            self.assertNotIn("--draft-vocab-file", plan_off["strata_profile"]["args"])

            # 3. Incompatible explicit integer --draft-vocab cap in extra_args disables --draft-vocab-file
            plan_cap = LP.plan_linger_profile(
                model,
                host_5070,
                mode="linger",
                overrides={"draft_vocab_file": str(real_vocab), "extra_args": ["--draft-vocab", "65536"]},
            )
            self.assertFalse(plan_cap["strata_profile"]["draft_vocab"])
            self.assertNotIn("--draft-vocab-file", plan_cap["strata_profile"]["args"])

            # 4. Incompatible --batch-mtp flag reported directly via resolve_auto_draft_vocab disables cleanly
            dv_incompat = PG.resolve_auto_draft_vocab(
                arch="qwen4exp",
                topology="discrete_gpu",
                vram_gib=12.0,
                ram_gib=32.0,
                all_weights_resident=False,
                batch_mtp_incompatible=True,
            )
            self.assertFalse(dv_incompat["enabled"])

            # 5. Explicit --threads override always wins over uniform SMT cap
            plan_thr = LP.plan_linger_profile(
                model,
                host_5070,
                mode="linger",
                overrides={"threads": 4},
            )
            self.assertEqual(plan_thr["strata_profile"]["threads"], 4)
            self.assertEqual(_flag_val(plan_thr["strata_profile"]["args"], "--threads"), "4")

    def test_setup_and_linger_profile_cpu_thread_parity(self):
        self.assertEqual(setup.poly_default_threads(None, phys_logical=(6, 12)), 6)
        self.assertEqual(setup.poly_default_threads(None, phys_logical=(8, 16)), 8)
        self.assertIsNone(setup.poly_default_threads(None, phys_logical=(8, 8)))
        self.assertEqual(setup.poly_default_threads((6, 8)), 9)
        self.assertEqual(setup.poly_default_threads((8, 16)), 15)
        self.assertIsNone(setup.poly_default_threads((8, 8)))
        self.assertEqual(
            PG.resolve_default_cpu_threads(physical_cores=6, logical_cores=12, is_hybrid=False),
            setup.poly_default_threads(None, phys_logical=(6, 12)),
        )

    def test_p0_2_hybrid_intel_cpu_from_tune_machine_never_capped_as_uniform_smt(self):
        """Hybrid Intel CPUs (14900K 24C/32T, 13600K 14C/20T) reported with hybrid=True by
        tune_machine.cpu() must NEVER be misclassified as uniform SMT and forced to --threads 24/14."""
        from strata_control import tune_machine

        for model_name, phys, log in (
            ("Intel Core i9-14900K", 24, 32),
            ("Intel Core i5-13600K", 14, 20),
        ):
            cpu_payload = {"model": model_name, "physical": phys, "logical": log, "hybrid": True}
            with self.subTest(cpu=model_name):
                # 1. setup.cpu_smt_topology() + setup.poly_default_threads(None)
                with mock.patch.object(tune_machine, "cpu", return_value=cpu_payload):
                    self.assertEqual(setup.cpu_smt_topology(), (phys, log, True))
                    self.assertIsNone(setup.poly_default_threads(None))

                # 2. linger_profile.probe_host_resources() + plan_linger_profile()
                fake_card = mock.Mock(index=0, vram_mib=12 * 1024, free_mib=11 * 1024, cc="12.0")
                fake_card.name = "NVIDIA GeForce RTX 5070"
                with mock.patch.object(LP._tune_machine, "cpu", return_value=cpu_payload), \
                        mock.patch.object(LP._sysinfo, "system", return_value="Linux"), \
                        mock.patch.object(LP._sysinfo, "is_windows", return_value=False), \
                        mock.patch.object(LP._cgroup_memory, "ram_bytes", return_value=(32 * GIB, 28 * GIB)), \
                        mock.patch.object(LP._split_engine, "probe_nvidia_cards", return_value=[fake_card]), \
                        mock.patch.object(LP._split_engine, "probe_amd_cards", return_value=[]):
                    host = LP.probe_host_resources(allow_test_env=False)
                self.assertEqual(host["physical_cores"], phys)
                self.assertEqual(host["logical_cores"], log)
                self.assertTrue(host["is_hybrid"])
                plan = LP.plan_linger_profile(_qwen4_model("IQ3_XXS", 3.4, 12.1), host, mode="linger")
                self.assertIsNone(plan["strata_profile"]["threads"])
                self.assertNotIn("--threads", plan["strata_profile"]["args"])


if __name__ == "__main__":
    unittest.main()
