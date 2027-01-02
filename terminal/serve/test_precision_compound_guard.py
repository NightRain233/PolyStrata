"""Gate 8A-3: Comprehensive contract tests for the unified precision compound-invariant guard.

Proves invariants B1, B2, B3 and single-kernel parity across:
- serve/server_parts/precision_guard.py
- serve/linger_profile.py
- setup.py
- tools/strata_mcp.py
- tools/metal_poly_setup.py

Pure Python, zero GPU required, executes in < 2 seconds.
"""
from __future__ import annotations

import struct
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
from tools import gguf_reader as GR  # noqa: E402
from tools import metal_poly_setup as MPS  # noqa: E402
from tools import strata_mcp as MCP  # noqa: E402

GIB = 1024 * 1024 * 1024

SUB3_QUANTS = ("IQ2_S", "UD-Q2_K_XL", "IQ2_XS", "Q2_0")
BIT3_QUANTS = ("IQ3_XXS", "IQ3_S", "UD-Q3_K_XL")
BIT4PLUS_QUANTS = ("UD-IQ4_XS", "Q4_K_M", "UD-Q4_K_XL", "NVFP4", "Q6_K_XL", "Q8_0")
ALL_SWEEP_QUANTS = SUB3_QUANTS + BIT3_QUANTS + BIT4PLUS_QUANTS


def _apple_host(chip: str, ram_gib: int, gpu_cores: int) -> dict:
    return {
        "platform": "darwin",
        "backend": "metal",
        "topology": "apple_uma",
        "chip": chip,
        "gpu_name": chip,
        "gpu_cores": gpu_cores,
        "ram_total_mib": ram_gib * 1024,
        "vram_total_mib": int(ram_gib * 1024 * 0.75),
        "ram_available_mib": int(ram_gib * 1024 * 0.7),
        "is_windows": False,
        "is_wddm": False,
    }


def _cuda_host(
    *,
    plat: str = "linux",
    gpu_name: str = "NVIDIA GeForce RTX 4090 D",
    vram_gib: int = 24,
    ram_gib: int = 64,
    sm: tuple[int, int] = (8, 9),
    sm_count: int = 114,
    is_wddm: bool = False,
    topology: str = "discrete_gpu",
) -> dict:
    return {
        "platform": plat,
        "backend": "cuda",
        "topology": topology,
        "gpu_name": gpu_name,
        "gpu_cores": sm_count,
        "sm_major": sm[0],
        "sm_minor": sm[1],
        "vram_total_mib": vram_gib * 1024,
        "vram_available_mib": int(vram_gib * 1024 * 0.9),
        "ram_total_mib": ram_gib * 1024,
        "ram_available_mib": int(ram_gib * 1024 * 0.8),
        "is_windows": (plat == "windows"),
        "is_wddm": is_wddm,
    }


def _other_host(backend: str, *, vram_gib: int, ram_gib: int, topology: str = "discrete_gpu") -> dict:
    return {
        "platform": "linux",
        "backend": backend,
        "topology": topology,
        "gpu_name": f"Test {backend.upper()}",
        "gpu_cores": 64 if backend != "cpu" else 0,
        "sm_major": 0,
        "sm_minor": 0,
        "vram_total_mib": vram_gib * 1024,
        "vram_available_mib": int(vram_gib * 1024 * 0.9),
        "ram_total_mib": ram_gib * 1024,
        "ram_available_mib": int(ram_gib * 1024 * 0.8),
        "is_windows": False,
        "is_wddm": False,
    }


def _qwen4_model(quant: str, *, dense_gib: float = 3.2, expert_gib: float = 12.5, q8_ok: bool = True) -> dict:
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
        "q8_kv_supported": q8_ok,
    }


def _muse_model(quant: str, *, dense_gib: float = 16.0, q8_ok: bool = True) -> dict:
    return {
        "path": f"/models/Muse-Glimmer-1.5-30B-{quant}.gguf",
        "arch": "muse-glimmer",
        "raw_arch": "muse-glimmer",
        "display_name": f"Muse-Glimmer-1.5-30B-{quant}",
        "quantization": quant,
        "supported": True,
        "is_dense": True,
        "is_moe": False,
        "layers": 52,
        "nextn_layers": 0,
        "attention_layers": 13,
        "swa_layers": 39,
        "sliding_window": 2048,
        "gdn_layers": 0,
        "heads": 32,
        "kv_heads": 2,
        "head_dim": 128,
        "v_head_dim": 128,
        "gqa_ratio": 16,
        "context_trained": 131072,
        "expert_count": 0,
        "expert_used_count": 0,
        "has_mtp": False,
        "has_ple": False,
        "ple_direct_supported": False,
        "ssm": {"state_size": None, "group_count": None, "time_step_rank": None, "inner_size": None},
        "dense_non_ple_bytes": int(dense_gib * GIB),
        "expert_bytes": 0,
        "ple_bytes": 0,
        "aux_bytes": 0,
        "split_complete": True,
        "nvfp4_kv_supported": True,
        "q8_kv_supported": q8_ok,
    }


def _write_synthetic_gguf(path: Path, kv: dict, tensors: list[tuple[str, list[int], int, int]]) -> None:
    """Write a minimal valid GGUF v3 header for inspect_model_gguf tensor-type tests."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(kv))

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    for k, v in kv.items():
        buf += _pack_str(k)
        if isinstance(v, str):
            buf += struct.pack("<I", 8) + _pack_str(v)
        elif isinstance(v, int):
            buf += struct.pack("<II", 4, v)
        else:
            raise TypeError(v)

    for name, dims, ggml_type, offset in tensors:
        buf += _pack_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", ggml_type)
        buf += struct.pack("<Q", offset)

    # Pad to 32-byte alignment + minimal data payload
    rem = len(buf) % 32
    if rem:
        buf += b"\x00" * (32 - rem)
    buf += b"\x00" * 4096
    path.write_bytes(bytes(buf))


ALL_HARDWARE_TIERS: list[tuple[str, dict, str]] = [
    # 5 verified Apple Silicon whitelist tiers
    ("apple9-m4-16g", _apple_host("Apple M4", 16, 10), "apple9-m4-16g"),
    ("apple10-m5-16g", _apple_host("Apple M5", 16, 8), "apple10-m5-16g"),
    ("apple9-m3-24g", _apple_host("Apple M3", 24, 10), "apple9-m3-24g"),
    ("apple10-pro-64g", _apple_host("Apple M5 Pro", 64, 20), "apple10-pro-64g"),
    ("apple10-ultra-96g+", _apple_host("Apple M5 Ultra", 192, 80), "apple10-ultra-96g+"),
    # 4 Apple Silicon conservative fallbacks
    ("apple-uma-fallback-le18g", _apple_host("Apple M1", 16, 8), "apple-uma-fallback-le18g"),
    ("apple-uma-fallback-19to47g", _apple_host("Apple M2", 24, 10), "apple-uma-fallback-19to47g"),
    ("apple-uma-fallback-48to95g", _apple_host("Apple M4 Pro", 48, 20), "apple-uma-fallback-48to95g"),
    ("apple-uma-fallback-ge96g", _apple_host("Apple M4 Max", 128, 40), "apple-uma-fallback-ge96g"),
    # 5 verified CUDA whitelist tiers (plus partial variant -> 6 cases)
    ("sm120-8g-wddm-32g", _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=32, sm=(12, 0), sm_count=30, is_wddm=True), "sm120-8g-wddm-32g"),
    ("sm89-16g-wddm-32g", _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 4060 Ti", vram_gib=16, ram_gib=32, sm=(8, 9), sm_count=34, is_wddm=True), "sm89-16g-wddm-32g"),
    ("sm89-24g-linux-resident", _cuda_host(plat="linux", gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=64, sm=(8, 9), sm_count=114), "sm89-24g-linux-resident"),
    ("sm89-24g-linux-partial", _cuda_host(plat="linux", gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=32, sm=(8, 9), sm_count=114), "sm89-24g-linux-partial"),
    ("sm120-96g-linux", _cuda_host(plat="linux", gpu_name="NVIDIA RTX PRO 6000 Blackwell", vram_gib=96, ram_gib=128, sm=(12, 0), sm_count=188), "sm120-96g-linux"),
    ("sm121-gb10-128g-uma", _cuda_host(plat="linux", gpu_name="NVIDIA GB10", vram_gib=128, ram_gib=128, sm=(12, 1), sm_count=48, topology="cuda_uma"), "sm121-gb10-128g-uma"),
    # CUDA UMA & discrete fallbacks (including pre-Ampere SM75 Turing)
    ("cuda-uma-fallback-lt64g", _cuda_host(plat="linux", gpu_name="NVIDIA UMA Dev", vram_gib=48, ram_gib=48, sm=(12, 1), sm_count=48, topology="cuda_uma"), "cuda-uma-fallback-lt64g"),
    ("cuda-discrete-fallback-le10g-sm86", _cuda_host(plat="linux", gpu_name="NVIDIA RTX 3060", vram_gib=8, ram_gib=32, sm=(8, 6), sm_count=28), "cuda-discrete-fallback-le10g"),
    ("cuda-discrete-fallback-10to20g-sm75", _cuda_host(plat="linux", gpu_name="NVIDIA RTX 2080 Ti", vram_gib=12, ram_gib=32, sm=(7, 5), sm_count=68), "cuda-discrete-fallback-10to20g"),
    ("cuda-discrete-fallback-20to48g-sm86", _cuda_host(plat="linux", gpu_name="NVIDIA RTX 3090", vram_gib=24, ram_gib=32, sm=(8, 6), sm_count=82), "cuda-discrete-fallback-20to48g"),
    ("cuda-discrete-fallback-ge48g-sm90", _cuda_host(plat="linux", gpu_name="NVIDIA H100", vram_gib=80, ram_gib=128, sm=(9, 0), sm_count=132), "cuda-discrete-fallback-ge48g"),
    # ROCm / HIP fallbacks
    ("rocm-fallback-le16g", _other_host("hip", vram_gib=12, ram_gib=32), "rocm-fallback-le16g"),
    ("rocm-fallback-16to48g", _other_host("hip", vram_gib=24, ram_gib=32), "rocm-fallback-16to48g"),
    ("rocm-fallback-ge48g", _other_host("hip", vram_gib=64, ram_gib=128), "rocm-fallback-ge48g"),
    # SYCL fallbacks
    ("sycl-fallback-le16g", _other_host("sycl", vram_gib=12, ram_gib=32), "sycl-fallback-le16g"),
    ("sycl-fallback-gt16g", _other_host("sycl", vram_gib=24, ram_gib=32), "sycl-fallback-gt16g"),
    # CPU fallback
    ("cpu-fallback", _other_host("cpu", vram_gib=0, ram_gib=32, topology="cpu_only"), "cpu-fallback"),
]


class PrecisionGuardClassificationTests(unittest.TestCase):
    def test_quant_class_boundaries_and_unknown_failsafe(self):
        for q in ("IQ1_S", "IQ1_M", "UD-IQ1_M", "IQ2_XXS", "UD-IQ2_XXS", "Q2_0", "UD-Q2_0",
                  "IQ2_XS", "UD-IQ2_XS", "IQ2_S", "Q2_K_XL", "UD-Q2_K_XL", "Gyro-S",
                  "APEX-I-NANOPLUS", "APEX-I-MINI"):
            with self.subTest(sub3=q):
                bpw = PG.estimate_effective_bpw(quant_name=q)
                self.assertIsNotNone(bpw)
                self.assertLess(bpw, PG.SUB3_BPW_THRESHOLD)
                self.assertEqual(PG.quant_class(quant_name=q), "sub3")
                self.assertEqual(PG.quality_tier_for_quant(q), PG.QUALITY_TIER_MEMORY_SAVING_2BIT)
                self.assertTrue(PG.is_sub4_quant(q))

        for q in ("IQ3_XXS", "UD-IQ3_XXS", "IQ3_S", "Q3_K_M", "UD-Q3_K_XL", "3.0BIT",
                  "REAP50-Q3_K_M", "mix_q3gud_im", "Gyro-M", "APEX-I-COMPACT", "SQ-64"):
            with self.subTest(bit3=q):
                bpw = PG.estimate_effective_bpw(quant_name=q)
                self.assertIsNotNone(bpw)
                self.assertGreaterEqual(bpw, PG.SUB3_BPW_THRESHOLD)
                self.assertLess(bpw, PG.BIT3_BPW_THRESHOLD)
                self.assertEqual(PG.quant_class(quant_name=q), "bit3")
                self.assertIsNone(PG.quality_tier_for_quant(q))
                self.assertTrue(PG.is_sub4_quant(q))

        for q in ("IQ4_XS", "UD-IQ4_XS", "UD-IQ4_XS-v31", "Q4_K_M", "UD-Q4_K_XL", "QAT-UD-Q4_K_XL",
                  "QAD-Q4_0", "MXFP4_MOE", "NVFP4", "NVFP4-NVIDIA", "NVFP4-QAD", "UD-Q5_K_XL",
                  "Q6_K", "UD-Q6_K_XL", "Q8_0", "UD-Q8_K_XL", "BF16", "F16", "APEX-I-QUALITY",
                  "SQ-96", "SQ-128"):
            with self.subTest(bit4plus=q):
                bpw = PG.estimate_effective_bpw(quant_name=q)
                self.assertIsNotNone(bpw)
                self.assertGreaterEqual(bpw, PG.BIT3_BPW_THRESHOLD)
                self.assertEqual(PG.quant_class(quant_name=q), "bit4plus")
                self.assertIsNone(PG.quality_tier_for_quant(q))
                self.assertFalse(PG.is_sub4_quant(q))

        # Unknown quant failsafe: MUST NOT promote to bit4plus or auto-enable nvfp4
        self.assertIsNone(PG.estimate_effective_bpw(path="/models/custom-weights.gguf"))
        self.assertEqual(PG.quant_class(path="/models/custom-weights.gguf"), "unknown")
        self.assertTrue(PG.is_sub4_quant(path="/models/custom-weights.gguf"))
        dec = PG.resolve_auto_kv(
            {"path": "/models/custom-weights.gguf", "nvfp4_kv_supported": True, "q8_kv_supported": True},
            backend="metal",
            prefer_kv="nvfp4",
        )
        self.assertEqual(dec["kv"], "q8_0")
        self.assertEqual(dec["upgraded_from"], "nvfp4")

    def test_gguf_tensor_histogram_and_ple_exclusion(self):
        # Numeric GGML type IDs and harmonic byte-weighted bpw
        self.assertEqual(PG.quant_class(tensor_types={22: 10_000_000_000}), "sub3")   # IQ2_S
        self.assertEqual(PG.quant_class(tensor_types={18: 12_000_000_000}), "bit3")   # pure IQ3_XXS stays bit3, never sub3
        self.assertIsNone(PG.quality_tier_for_quant(tensor_types={18: 12_000_000_000}))
        self.assertEqual(PG.quant_class(tensor_types={12: 18_000_000_000}), "bit4plus")  # Q4_K

        # Spoofed filename with 2-bit tensors is caught by histogram min()
        spoof = {"quantization": "UD-Q4_K_XL", "tensor_types": {"IQ2_XS": 10_000_000_000}}
        self.assertEqual(PG.quant_class(spoof), "sub3")
        self.assertEqual(
            PG.resolve_auto_kv(
                {**spoof, "nvfp4_kv_supported": True, "q8_kv_supported": True},
                backend="cuda",
                sm=(8, 9),
                prefer_kv="nvfp4",
            )["kv"],
            "q8_0",
        )

        # Aux shards (ngram-Q8_0, mmproj-BF16, mtp-Q8_0) do NOT override real quant;
        # real model files containing -MTP- in the middle ARE still parsed.
        self.assertEqual(
            PG.quant_class(shards=[Path("/m/Qwen4-35B-A3B-ngram-Q8_0.gguf"), Path("/m/mmproj-BF16.gguf")]),
            "unknown",
        )
        self.assertEqual(
            PG.quant_class(path="/m/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf"),
            "bit4plus",
        )

        # End-to-end inspect_model_gguf excludes Q8_0 PLE & F32 1D norms when computing expert bpw
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "custom-unnamed.gguf"
            _write_synthetic_gguf(
                gguf,
                kv={
                    "general.architecture": "qwen4exp",
                    "qwen4exp.block_count": 40,
                    "qwen4exp.attention.head_count": 16,
                    "qwen4exp.attention.head_count_kv": 2,
                    "qwen4exp.attention.key_length": 256,
                    "qwen4exp.attention.value_length": 256,
                    "qwen4exp.expert_count": 256,
                    "qwen4exp.expert_used_count": 8,
                    "qwen4exp.context_length": 262144,
                },
                tensors=[
                    # Huge Q8_0 PLE table (ggml_type=8) + F32 norm (type=0) + IQ3_XXS experts (type=18)
                    ("per_layer_token_embd.weight", [248000, 1024], 8, 0),
                    ("blk.0.attn_norm.weight", [2048], 0, 1024),
                    ("blk.0.ffn_gate_exps.weight", [2048, 512, 256], 18, 2048),
                    ("blk.0.ffn_up_exps.weight", [2048, 512, 256], 18, 3072),
                ],
            )
            info = LP.inspect_model_gguf(gguf)
            self.assertEqual(info["quant_class"], "bit3")
            self.assertIn("IQ3_XXS", info["tensor_types"])
            self.assertNotIn("Q8_0", info["tensor_types"])


class Gate8A3CartesianContractTests(unittest.TestCase):
    def test_cartesian_all_tiers_x_all_quants_qwen4_and_muse(self):
        """Exhaustive sweep: 26 tiers x 13 quants x 2 architectures = 676 plans."""
        checked = 0
        saw_bit4_nvfp4 = 0
        saw_bf16_snap = 0
        saw_f32_snap_omitted = 0

        for tier_label, host, expected_tier in ALL_HARDWARE_TIERS:
            for arch in ("qwen4exp", "muse-glimmer"):
                for quant in ALL_SWEEP_QUANTS:
                    if expected_tier == "sm89-24g-linux-partial":
                        # Force partial residency on 24G 4090D
                        model = (
                            _qwen4_model(quant, dense_gib=3.5, expert_gib=18.0)
                            if arch == "qwen4exp"
                            else _muse_model(quant, dense_gib=22.5)
                        )
                    else:
                        model = _qwen4_model(quant) if arch == "qwen4exp" else _muse_model(quant)

                    plan = LP.plan_linger_profile(model, host, mode="linger")
                    sp = plan["strata_profile"]
                    args = sp["args"]
                    qclass = plan["quant_class"]
                    bpw = plan["effective_bpw"]
                    checked += 1

                    # Confirm tier routing matched expectation (for qwen4; muse may fit resident on 24G)
                    if arch == "qwen4exp":
                        self.assertEqual(plan["tier_id"], expected_tier, (tier_label, quant))

                    # HARD ASSERTION 1 (Invariant B1):
                    # - < 3.75 bpw NEVER emits --kv nvfp4 or auto --basinkv on ANY tier
                    # - Unmeasured fallback tiers (matched_whitelist=False) NEVER emit --kv nvfp4 even for 4-bit weights!
                    if bpw is None or bpw < PG.BIT3_BPW_THRESHOLD or not plan["matched_whitelist"]:
                        self.assertNotEqual(sp["kv"], "nvfp4", (tier_label, arch, quant, sp["kv"]))
                        self.assertNotIn("nvfp4", args, (tier_label, arch, quant, args))
                        self.assertFalse(sp["basinkv"], (tier_label, arch, quant))
                        self.assertNotIn("--basinkv", args, (tier_label, arch, quant, args))
                        self.assertEqual(sp["kv"], "q8_0", (tier_label, arch, quant))
                    else:
                        self.assertEqual(qclass, "bit4plus")
                        if sp["kv"] == "nvfp4":
                            saw_bit4_nvfp4 += 1

                    # HARD ASSERTION 2 (Invariant B2): 0 tiers emit --snap-dtype fp16
                    self.assertNotEqual(sp["snap_dtype"], "fp16", (tier_label, arch, quant))
                    if "--snap-dtype" in args:
                        self.assertNotEqual(args[args.index("--snap-dtype") + 1], "fp16", (tier_label, arch, quant))

                    if arch == "qwen4exp":
                        backend = host["backend"]
                        sm = (host.get("sm_major", 0), host.get("sm_minor", 0))
                        ram_gib = host["ram_total_mib"] / 1024.0
                        if backend in ("hip", "sycl", "cpu") or ram_gib >= 48.0 or (backend == "cuda" and sm != (0, 0) and sm < (8, 0)):
                            self.assertIsNone(sp["snap_dtype"], (tier_label, quant, sp["snap_dtype"]))
                            self.assertNotIn("--snap-dtype", args, (tier_label, quant))
                            saw_f32_snap_omitted += 1
                        elif backend == "metal" and ram_gib < 48.0:
                            self.assertEqual(sp["snap_dtype"], "bf16", (tier_label, quant))
                            self.assertEqual(args[args.index("--snap-dtype") + 1], "bf16")
                            saw_bf16_snap += 1
                        elif backend == "cuda" and sm >= (8, 0) and ram_gib < 48.0 and expected_tier in (
                            "sm120-8g-wddm-32g", "sm89-16g-wddm-32g", "sm89-24g-linux-partial",
                            "cuda-discrete-fallback-le10g", "cuda-discrete-fallback-10to20g",
                        ):
                            self.assertEqual(sp["snap_dtype"], "bf16", (tier_label, quant))
                            saw_bf16_snap += 1
                        elif backend == "cuda" and expected_tier == "cuda-discrete-fallback-20to48g":
                            # 15.7 GiB Qwen4 fits resident in 24G VRAM -> engine default f32; partial residency uses bf16
                            self.assertIsNone(sp["snap_dtype"], (tier_label, quant))
                            saw_f32_snap_omitted += 1

        self.assertEqual(checked, len(ALL_HARDWARE_TIERS) * 2 * len(ALL_SWEEP_QUANTS))
        self.assertGreater(saw_bit4_nvfp4, 0, "bit4plus must retain --kv nvfp4 on supported tiers")
        self.assertGreater(saw_bf16_snap, 0, "constrained Metal/CUDA SM>=8.0 tiers must emit --snap-dtype bf16")
        self.assertGreater(saw_f32_snap_omitted, 0, "HIP/SYCL/CPU/SM<8.0/>=48G tiers must default to f32")

    def test_all_linger_modes_enforce_invariants_and_q8_unsupported_fp16_fallback(self):
        hosts = (
            _apple_host("Apple M4", 16, 10),
            _apple_host("Apple M3", 24, 10),
            _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=32, sm=(12, 0), sm_count=30, is_wddm=True),
            _cuda_host(plat="linux", gpu_name="NVIDIA RTX 2080 Ti", vram_gib=12, ram_gib=32, sm=(7, 5), sm_count=68),
        )
        for mode in LP.VALID_MODES:
            for host in hosts:
                for q in ("IQ2_S", "IQ3_XXS"):
                    plan = LP.plan_linger_profile(_qwen4_model(q), host, mode=mode)
                    sp = plan["strata_profile"]
                    self.assertNotEqual(sp["kv"], "nvfp4", (mode, host["gpu_name"], q))
                    self.assertNotEqual(sp["snap_dtype"], "fp16", (mode, host["gpu_name"], q))
                    self.assertFalse(sp["basinkv"], (mode, host["gpu_name"], q))

        # When q8_0 KV is unsupported on a <4-bit model, auto nvfp4 upgrades safely to fp16
        plan_no_q8 = LP.plan_linger_profile(
            _qwen4_model("IQ3_XXS", q8_ok=False),
            _apple_host("Apple M4", 16, 10),
            mode="linger",
        )
        self.assertEqual(plan_no_q8["strata_profile"]["kv"], "fp16")

    def test_explicit_overrides_honored_with_precision_guard_warning(self):
        m4 = _apple_host("Apple M4", 16, 10)
        for q in ("IQ2_S", "IQ3_XXS"):
            with self.subTest(quant=q):
                plan = LP.plan_linger_profile(_qwen4_model(q), m4, mode="linger", overrides={"kv": "nvfp4"})
                self.assertEqual(plan["strata_profile"]["kv"], "nvfp4")
                self.assertTrue(
                    any("[precision-guard] WARNING" in w and "--kv nvfp4" in w for w in plan["warnings"]),
                    plan["warnings"],
                )
                self.assertTrue(
                    any("[precision-guard] WARNING" in w for w in plan["precision_guard_warnings"]),
                    plan["precision_guard_warnings"],
                )

        # Explicit --kv nvfp4 on 4-bit emits NO precision-guard warning
        plan4 = LP.plan_linger_profile(_qwen4_model("UD-Q4_K_XL"), m4, mode="linger", overrides={"kv": "nvfp4"})
        self.assertEqual(plan4["strata_profile"]["kv"], "nvfp4")
        self.assertEqual(plan4["precision_guard_warnings"], [])

        # Explicit --snap-dtype fp16 IS allowed and emits [precision-guard] WARNING
        plan_fp16 = LP.plan_linger_profile(
            _qwen4_model("IQ3_XXS"), m4, mode="linger", overrides={"snap_dtype": "fp16"},
        )
        self.assertEqual(plan_fp16["strata_profile"]["snap_dtype"], "fp16")
        self.assertTrue(
            any("[precision-guard] WARNING" in w and "--snap-dtype fp16" in w for w in plan_fp16["precision_guard_warnings"]),
            plan_fp16["precision_guard_warnings"],
        )


class SingleKernelParityTests(unittest.TestCase):
    def test_qwen4_gsq_rec_order_monotonic_and_shared(self):
        expected = ("IQ3_S", "IQ3_XXS", "Q2_K_XL", "IQ2_S")
        self.assertEqual(PG.QWEN4_GSQ_REC_ORDER, expected)
        bpws = [PG.estimate_effective_bpw(quant_name=q) for q in expected]
        self.assertEqual(bpws, [3.5, 3.25, 3.0, 2.75])
        self.assertTrue(all(a > b for a, b in zip(bpws, bpws[1:])))

        for fam_key in ("qwen4-gsq", "qwen4-gsq-swift"):
            fam = setup.QWEN4_FAMILIES[fam_key]
            self.assertEqual(fam["rec"], expected, fam_key)
            self.assertEqual(setup.qwen4_recommended_size(fam, 64.0), "IQ3_S", fam_key)
            self.assertEqual(setup.qwen4_recommended_size(fam, 32.0), "IQ3_S", fam_key)
            self.assertEqual(setup.qwen4_recommended_size(fam, 24.0), "IQ3_XXS", fam_key)
            self.assertEqual(setup.qwen4_recommended_size(fam, 20.0), "Q2_K_XL", fam_key)
            self.assertEqual(setup.qwen4_recommended_size(fam, 16.0), "IQ2_S", fam_key)

    def test_every_sub3_entry_in_setup_and_mcp_has_memory_saving_2bit_tier(self):
        # 1. Check all catalog dicts in setup.py
        setup_sub3_count = 0
        for q, d in setup.MODELS.items():
            qc = PG.quant_class(quant_name=q)
            if qc == "sub3":
                self.assertEqual(d.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, ("MODELS", q))
                setup_sub3_count += 1
            else:
                self.assertNotEqual(d.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, ("MODELS", q))

        for table_name, table in (
            ("FAMILIES", setup.FAMILIES),
            ("OWN_PATH_FAMILIES", setup.OWN_PATH_FAMILIES),
            ("HY4_FAMILIES", setup.HY4_FAMILIES),
            ("QWEN4_FAMILIES", setup.QWEN4_FAMILIES),
            ("POLY_NVFP4_FAMILIES", setup.POLY_NVFP4_FAMILIES),
        ):
            for fam_key, fam in table.items():
                for q, d in (fam.get("models") or {}).items():
                    qc = PG.quant_class(quant_name=q, family=fam_key)
                    if qc == "sub3":
                        self.assertEqual(
                            d.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, (table_name, fam_key, q)
                        )
                        setup_sub3_count += 1
                    else:
                        self.assertNotEqual(
                            d.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, (table_name, fam_key, q)
                        )
        self.assertGreaterEqual(setup_sub3_count, 12)

        # 2. Check FALLBACK tables and live model_table / _mac_model_table in strata_mcp.py
        for q, d in MCP.FALLBACK_MODELS.items():
            qc = PG.quant_class(quant_name=q)
            if qc == "sub3":
                self.assertEqual(d.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, ("FALLBACK_MODELS", q))
            else:
                self.assertNotEqual(d.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, ("FALLBACK_MODELS", q))

        for fam_key, fam in MCP.FALLBACK_FAMILIES.items():
            for q, d in (fam.get("models") or {}).items():
                qc = PG.quant_class(quant_name=q, family=fam_key)
                if qc == "sub3":
                    self.assertEqual(
                        d.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, ("FALLBACK_FAMILIES", fam_key, q)
                    )
                else:
                    self.assertNotEqual(
                        d.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, ("FALLBACK_FAMILIES", fam_key, q)
                    )

        s = MCP.Strata(TERMINAL_ROOT)
        pc_rows = s.model_table({"ram_gb": 64.0, "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "usable": True}]})
        mcp_sub3_seen = 0
        for fam_row in pc_rows:
            for sz in fam_row["sizes"]:
                qc = PG.quant_class(quant_name=sz["model"], family=fam_row["family"])
                if qc == "sub3":
                    self.assertEqual(sz.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, (fam_row["family"], sz["model"]))
                    mcp_sub3_seen += 1
                else:
                    self.assertNotEqual(sz.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, (fam_row["family"], sz["model"]))
        self.assertGreater(mcp_sub3_seen, 0)

        mac_rows = s._mac_model_table({"ram_gb": 32.0, "mac": {"chip": "Apple M4", "unified_gb": 32.0}, "gpus": []})
        for fam_row in mac_rows:
            for sz in fam_row["sizes"]:
                qc = PG.quant_class(quant_name=sz["model"], family=fam_row["family"])
                if qc == "sub3":
                    self.assertEqual(sz.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, ("mac", fam_row["family"], sz["model"]))
                else:
                    self.assertNotEqual(sz.get("quality_tier"), PG.QUALITY_TIER_MEMORY_SAVING_2BIT, ("mac", fam_row["family"], sz["model"]))

    def test_four_surface_decision_parity_zero_drift(self):
        """linger_profile, setup, strata_mcp, and metal_poly_setup share the exact precision_guard kernel."""
        self.assertIs(LP._precision_guard, PG)
        self.assertIs(setup._precision_guard, PG)
        self.assertIs(MCP._precision_guard, PG)
        self.assertIs(MPS._precision_guard, PG)

        # 1. KV auto decision parity across linger_profile, setup.qwen4_recommended_kv, and metal_poly_setup
        m4_host = _apple_host("Apple M4", 16, 10)
        lp_iq3 = LP.plan_linger_profile(_qwen4_model("IQ3_XXS"), m4_host, mode="linger")
        setup_iq3 = setup.qwen4_recommended_kv(
            "IQ3_XXS", family="qwen4-gsq",
            gpu={"chip": "Apple M4", "unified_gb": 16.0, "uma": True}, ram_gb=16.0, is_mac=True,
        )
        mps_iq3 = MPS.recommend_poly_args(
            {"chip": "Apple M4", "ram_gb": 16.0},
            family="qwen4-gsq", model="IQ3_XXS",
            model_spec=setup.QWEN4_FAMILIES["qwen4-gsq"]["models"]["IQ3_XXS"],
            context=32768, parallel=2,
        )
        self.assertEqual(lp_iq3["strata_profile"]["kv"], "q8_0")
        self.assertEqual(setup_iq3["kv"], "q8_0")
        self.assertFalse(setup_iq3["basinkv"])
        self.assertEqual(MPS.flag_value(mps_iq3["args"], "--kv"), "q8_0")
        self.assertNotIn("--basinkv", mps_iq3["args"])
        # Snap dtype parity: both linger_profile and metal_poly_setup emit bf16 (never fp16)
        self.assertEqual(lp_iq3["strata_profile"]["snap_dtype"], "bf16")
        self.assertEqual(MPS.flag_value(mps_iq3["args"], "--snap-dtype"), "bf16")

        # 2. 4-bit Qwen4 parity: retains nvfp4 KV + bf16 snap on constrained Metal / CUDA SM89 24G
        mps_q4 = MPS.recommend_poly_args(
            {"chip": "Apple M3", "ram_gb": 24.0},
            family="qwen4", model="UD-Q4_K_XL",
            model_spec=setup.QWEN4_FAMILIES["qwen4"]["models"]["UD-Q4_K_XL"],
            context=32768, parallel=2,
        )
        lp_q4 = LP.plan_linger_profile(_qwen4_model("UD-Q4_K_XL"), _apple_host("Apple M3", 24, 10), mode="linger")
        self.assertEqual(lp_q4["strata_profile"]["kv"], "nvfp4")
        self.assertEqual(MPS.flag_value(mps_q4["args"], "--kv"), "nvfp4")
        self.assertEqual(lp_q4["strata_profile"]["snap_dtype"], "bf16")
        self.assertEqual(MPS.flag_value(mps_q4["args"], "--snap-dtype"), "bf16")

        # 3. Explicit --kv nvfp4 warning parity across linger_profile and strata_mcp.install_plan
        s = MCP.Strata(TERMINAL_ROOT)
        tools = MCP.Tools(s)
        pc_hw = {"ram_gb": 32.0, "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia"}]}
        with mock.patch.object(s, "hardware", return_value=pc_hw), \
                mock.patch.object(s, "disk_free", return_value=500.0):
            plan_mcp, args_mcp = tools.install_plan(
                "muse", "UD-Q3_K_XL", 32768, "no", "nvfp4", None, None, None, None, None, None,
            )
        lp_muse_q3 = LP.plan_linger_profile(
            _muse_model("UD-Q3_K_XL"),
            _cuda_host(plat="linux", gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=32, sm=(8, 9)),
            overrides={"kv": "nvfp4"},
        )
        self.assertEqual(plan_mcp["precision_guard_warnings"], lp_muse_q3["precision_guard_warnings"])
        self.assertEqual(len(plan_mcp["precision_guard_warnings"]), 1)
        self.assertIn("[precision-guard] WARNING", plan_mcp["precision_guard_warnings"][0])
        self.assertIn("--kv", args_mcp)

    def test_zero_extrapolation_mac_defaults_and_muse_24g_warning(self):
        # 16G / 24G Mac Qwen4 default quant packs stay intact (zero unmeasured quant swaps)
        gsq_models = setup.QWEN4_FAMILIES["qwen4-gsq"]["models"]
        q4_models = setup.QWEN4_FAMILIES["qwen4"]["models"]
        self.assertEqual(PG.recommend_qwen4_size("qwen4-gsq", gsq_models, 16.0, is_mac=True), "IQ2_S")
        self.assertEqual(PG.recommend_qwen4_size("qwen4-gsq", gsq_models, 24.0, is_mac=True), "IQ3_XXS")
        self.assertEqual(PG.recommend_qwen4_size("qwen4", q4_models, 32.0, is_mac=True), "UD-Q3_K_XL")
        self.assertEqual(PG.recommend_qwen4_size("qwen4", q4_models, 48.0, is_mac=True), "UD-Q4_K_XL")

        # Muse 24G Mac UMA emits safety warning; 32G Mac and discrete CUDA 24G PC do NOT
        self.assertIsNotNone(PG.mac_uma_dense_warning("muse", "UD-Q4_K_XL", 24.0))
        self.assertIsNone(PG.mac_uma_dense_warning("muse", "UD-Q4_K_XL", 32.0))
        self.assertIsNone(PG.mac_uma_dense_warning("muse", "UD-Q3_K_XL", 24.0))
        # Discrete CUDA catalog spec remains 24 GB (no regression for discrete GPU PCs)
        self.assertEqual(setup.FAMILIES["muse"]["models"]["UD-Q4_K_XL"]["ram_gb"], 24)


def _write_real_gguf_v3(path: Path, metadata: dict[str, object], tensors: list[tuple[str, list[int], int]]) -> None:
    """Write a minimal valid GGUF v3 header file parseable by ``tools.gguf_reader.GGUFFile``."""
    out = bytearray()
    out += struct.pack("<IIQQ", GR.GGUF_MAGIC, 3, len(tensors), len(metadata))

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    for k, v in metadata.items():
        out += _pack_str(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + _pack_str(v)
        elif isinstance(v, int):
            out += struct.pack("<II", 4, v)
        else:
            raise TypeError(f"unsupported metadata value {v!r}")

    offset = 0
    for name, shape, type_id in tensors:
        out += _pack_str(name)
        out += struct.pack("<I", len(shape))
        for d in shape:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", type_id, offset)
        tname = GR.GGML_TYPES[type_id]
        elems = 1
        for d in shape:
            elems *= d
        blk_e, blk_b = GR.BLOCK_GEOMETRY[tname]
        nbytes = max(32, (elems // blk_e) * blk_b)
        offset += ((nbytes + 31) // 32) * 32

    path.write_bytes(bytes(out))


class ReviewerHardeningRegressionTests(unittest.TestCase):
    """Targeted regression tests covering real GGUF TensorInfo.shape, GGML ID parity,
    Apple Silicon whitelist sharing, setup rerun reconciliation, CUDA SM(0,0) snap,
    warning surfacing, and token/class consistency."""

    def test_p0_1_real_gguf_tensorinfo_shape_dense_2bit_and_3bit(self):
        """Real GGUFFile/TensorInfo (.shape, no .dims) classifies custom-named dense
        2-bit/3-bit GGUFs as sub3/bit3 (excluding 1D F32 norms) and blocks --kv nvfp4."""
        for type_id, expected_class, expected_bpw in (
            (10, "sub3", 2.625),   # Q2_K
            (18, "bit3", 3.0625),  # IQ3_XXS
        ):
            with self.subTest(type_id=type_id, expected_class=expected_class):
                with tempfile.TemporaryDirectory() as td:
                    gguf_path = Path(td) / "custom-dense-model.gguf"
                    meta = {
                        "general.architecture": "muse-glimmer",
                        "muse-glimmer.block_count": 4,
                        "muse-glimmer.embedding_length": 4096,
                        "muse-glimmer.attention.head_count": 16,
                        "muse-glimmer.attention.head_count_kv": 8,
                        "muse-glimmer.attention.key_length": 256,
                        "muse-glimmer.attention.value_length": 256,
                        "muse-glimmer.context_length": 65536,
                    }
                    tensors = [
                        ("blk.0.attn_norm.weight", [4096], 0),   # 1D F32 norm (must be excluded)
                        ("blk.1.attn_norm.weight", [4096], 0),   # 1D F32 norm (must be excluded)
                        ("blk.2.ffn_norm.weight", [4096], 0),    # 1D F32 norm (must be excluded)
                        ("blk.0.attn_q.weight", [4096, 4096], type_id),
                        ("blk.0.ffn_gate.weight", [4096, 8192], type_id),
                    ]
                    _write_real_gguf_v3(gguf_path, meta, tensors)
                    gf = GR.GGUFFile(gguf_path)
                    # Confirm real TensorInfo uses .shape and has no .dims attribute
                    self.assertFalse(hasattr(gf.tensors[0], "dims"))
                    self.assertEqual(gf.tensors[0].shape, [4096])

                    # 1. metal_poly_setup._header_tensor_types + recommend_poly_args (even on whitelist Apple M3 24G)
                    hdr_hist = MPS._header_tensor_types([gf])
                    self.assertNotIn("F32", hdr_hist)
                    self.assertAlmostEqual(PG.estimate_effective_bpw(tensor_types=hdr_hist), expected_bpw, places=3)
                    self.assertEqual(PG.quant_class(tensor_types=hdr_hist), expected_class)
                    mplan = MPS.recommend_poly_args(
                        {"chip": "Apple M3", "ram_gb": 24.0, "gpu_cores": 10},
                        family="muse",
                        model="",
                        model_spec={"download_gb": 16.0, "arena_gb": 0.0, "dense_gb": 16.0},
                        context=32768,
                        parallel=2,
                        headers=[gf],
                    )
                    self.assertEqual(MPS.flag_value(mplan["args"], "--kv"), "q8_0")
                    self.assertNotEqual(MPS.flag_value(mplan["args"], "--kv"), "nvfp4")

                    # 2. linger_profile.inspect_model_gguf + plan_linger_profile
                    minfo = LP.inspect_model_gguf(gguf_path)
                    self.assertNotIn("F32", minfo["tensor_types"])
                    self.assertEqual(minfo["quant_class"], expected_class)
                    self.assertAlmostEqual(minfo["effective_bpw"], expected_bpw, places=3)
                    lplan = LP.plan_linger_profile(minfo, _apple_host("Apple M3", 24, 10), mode="linger")
                    self.assertEqual(lplan["strata_profile"]["kv"], "q8_0")
                    self.assertNotEqual(lplan["strata_profile"]["kv"], "nvfp4")

    def test_p0_3_shared_apple_silicon_whitelist_parity(self):
        """linger_profile and metal_poly_setup share the exact 5-tier Apple Silicon whitelist."""
        # Measured whitelist tiers -> True
        for gen, tier, ram, cores, exp_id in (
            (4, "base", 16.0, 10, "apple9-m4-16g"),
            (5, "base", 16.0, 10, "apple10-m5-16g"),
            (3, "base", 24.0, 10, "apple9-m3-24g"),
            (5, "pro", 64.0, 20, "apple10-pro-64g"),
            (5, "ultra", 96.0, 60, "apple10-ultra-96g+"),
        ):
            self.assertEqual(PG.match_apple_silicon_whitelist_tier(gen, tier, ram, cores), exp_id)
            self.assertTrue(PG.is_apple_silicon_whitelist_tier(gen, tier, ram, cores))

        # Unmeasured tiers -> False (never auto-enable --kv nvfp4 in either surface)
        for chip, gen, tier, ram, cores in (
            ("Apple M1", 1, "base", 16.0, 8),
            ("Apple M2", 2, "base", 24.0, 10),
            ("Apple M4", 4, "base", 24.0, 10),
            ("Apple M4 Max", 4, "max", 48.0, 32),
            ("Apple M5 Max", 5, "max", 128.0, 48),
        ):
            with self.subTest(chip=chip, ram=ram):
                self.assertFalse(PG.is_apple_silicon_whitelist_tier(gen, tier, ram, cores))
                lp = LP.plan_linger_profile(_qwen4_model("UD-Q4_K_XL"), _apple_host(chip, int(ram), cores), mode="linger")
                self.assertFalse(lp["matched_whitelist"])
                self.assertNotEqual(lp["strata_profile"]["kv"], "nvfp4")
                mp = MPS.recommend_poly_args(
                    {"chip": chip, "ram_gb": ram, "gpu_cores": cores},
                    family="qwen4",
                    model="UD-Q4_K_XL",
                    model_spec=setup.QWEN4_FAMILIES["qwen4"]["models"]["UD-Q4_K_XL"],
                    context=65536,
                    parallel=2,
                )
                self.assertNotEqual(MPS.flag_value(mp["args"], "--kv"), "nvfp4")

    def test_p1_1_ggml_type_id_parity_with_gguf_reader(self):
        """GGML_TYPE_ID_TO_NAME matches gguf_reader.GGML_TYPES 1:1 and every type has a BPW."""
        self.assertEqual(PG.GGML_TYPE_ID_TO_NAME, GR.GGML_TYPES)
        for tid, tname in GR.GGML_TYPES.items():
            self.assertIn(tname, PG.GGML_TYPE_BPW, (tid, tname))

        # Direct numeric GGML ID classification checks
        self.assertEqual(PG.quant_class(tensor_types={40: 10**10}), "bit4plus")  # 40 = NVFP4
        self.assertAlmostEqual(PG.estimate_effective_bpw(tensor_types={40: 10**10}), 4.5, places=3)
        self.assertEqual(PG.quant_class(tensor_types={42: 10**10}), "sub3")      # 42 = Q2_0
        self.assertAlmostEqual(PG.estimate_effective_bpw(tensor_types={42: 10**10}), 2.25, places=3)
        self.assertEqual(PG.quant_class(tensor_types={147: 10**10}), "sub3")     # 147 = TQP5
        self.assertAlmostEqual(PG.estimate_effective_bpw(tensor_types={147: 10**10}), 2.625, places=3)

    def test_p1_2_setup_draft_vocab_carried_reconciliation_and_no_draft_custom_gguf(self):
        """Carried --draft-vocab / --no-draft strips auto --draft-vocab-file; no-draft GGUF skips it."""
        for user_flag_tokens in (["--draft-vocab", "65536"], ["--draft-vocab=65536"], ["--no-draft"]):
            with self.subTest(user_flags=user_flag_tokens):
                done = {
                    "args": ["--model", "m.gguf", "--draft-vocab-file", "/data/draft_vocab.bin", *user_flag_tokens]
                }
                setup._reconcile_draft_vocab_carried(done, auto_added=True)
                self.assertNotIn("--draft-vocab-file", done["args"])
                for tok in user_flag_tokens:
                    self.assertIn(tok, done["args"])

        # Without incompatible user flags, auto-added --draft-vocab-file stays
        done_keep = {"args": ["--model", "m.gguf", "--draft-vocab-file", "/data/draft_vocab.bin"]}
        setup._reconcile_draft_vocab_carried(done_keep, auto_added=True)
        self.assertIn("--draft-vocab-file", done_keep["args"])

        # Custom GGUF with no embedded MTP / sidecar / DFlash2 (draft_enabled=False) does not enable draft_vocab
        dv = PG.resolve_auto_draft_vocab(
            arch="qwen4exp", topology="discrete_gpu", vram_gib=12.0, ram_gib=32.0,
            all_weights_resident=False, draft_enabled=False,
        )
        self.assertFalse(dv["enabled"])

    def test_p2_1_warning_surfacing_in_report_plan_and_run_qwen4_sh(self):
        """metal_poly_setup.report_plan and run-qwen4.sh surface precision_guard_warnings and drop fp16 snapshot docs."""
        cfg = {"args": ["--metal-optimize", "--metal-memory", "balanced", "--kv", "nvfp4"]}
        plan = MPS.apply_auto_profile(
            cfg,
            mock.Mock(poly_profile="lossless"),
            {},
            info={"chip": "Apple M4", "ram_gb": 16.0},
            family="qwen4-gsq",
            model="IQ3_XXS",
            model_spec=setup.QWEN4_FAMILIES["qwen4-gsq"]["models"]["IQ3_XXS"],
            context=24576,
            parallel=2,
        )
        lines: list[str] = []
        MPS.report_plan(plan, lines.append)
        self.assertTrue(any("[precision-guard] WARNING" in ln for ln in lines), lines)

        sh_text = (TERMINAL_ROOT / "tools" / "run-qwen4.sh").read_text(encoding="utf-8")
        self.assertNotIn("fp16 快照", sh_text)
        self.assertIn("precision_guard_warnings", sh_text)

    def test_p2_2_cuda_unknown_sm_conservatively_uses_f32_snap(self):
        """CUDA unknown SM (0, 0) conservatively falls back to f32 snap; verified SM >= 8.0 uses bf16."""
        unk = PG.resolve_auto_snap_dtype(arch="qwen4exp", backend="cuda", sm=(0, 0), ram_gib=32.0)
        self.assertIsNone(unk["snap_dtype"])
        self.assertEqual(unk["effective_dtype"], "f32")

        amp = PG.resolve_auto_snap_dtype(arch="qwen4exp", backend="cuda", sm=(8, 0), ram_gib=32.0)
        self.assertEqual(amp["snap_dtype"], "bf16")
        self.assertEqual(amp["effective_dtype"], "bf16")

    def test_p2_3_iq3_xxs_warning_consistency_and_lowest_bpw_token_matching(self):
        """Pure IQ3_XXS warning matches bit3 class; multi-quant & Windows backslash filenames pick lowest bpw."""
        dec = PG.resolve_auto_kv(
            {"nvfp4_kv_supported": True, "q8_kv_supported": True},
            backend="metal",
            explicit_kv="nvfp4",
            tensor_types={"IQ3_XXS": 10**10},
        )
        self.assertEqual(dec["quant_class"], "bit3")
        self.assertEqual(len(dec["warnings"]), 1)
        self.assertIn("(bit3,", dec["warnings"][0])
        self.assertNotIn("(sub3,", dec["warnings"][0])

        # Multi-quant filename selects lowest-bpw token (IQ3_XXS, NOT Q8_0)
        self.assertEqual(PG.quant_class(path="/models/Q8_0-PLE-IQ3_XXS.gguf"), "bit3")
        self.assertAlmostEqual(PG.estimate_effective_bpw(path="/models/Q8_0-PLE-IQ3_XXS.gguf"), 3.25, places=2)
        # Windows backslash path normalized on all OSes (folder UD-Q4_K_XL ignored; basename IQ3_XXS wins)
        self.assertEqual(PG.quant_class(path=r"C:\Models\UD-Q4_K_XL\custom-IQ3_XXS.gguf"), "bit3")
        self.assertEqual(PG.quant_class(path=r"C:\Models\BF16\Q8_0-PLE-IQ2_S.gguf"), "sub3")


if __name__ == "__main__":
    unittest.main()
