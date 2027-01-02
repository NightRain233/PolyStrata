"""Comprehensive unit tests for terminal/serve/linger_profile.py.

Covers:
1. Synthetic real GGUF v3 binary multi-shard + standalone --ple-gguf aggregation and 4-bucket byte splits
   (Qwen4 MoE, Muse-Glimmer dense + SWA/global patterns, Qwen35MoE, DeepSeek4, aux DFlash2/mmproj, missing shards).
2. All 10 hardware-verified whitelist tiers (5 Apple Silicon Metal + 5 Win/Linux CUDA including 4090D resident/partial).
3. Zero-extrapolation unmeasured conservative fallbacks (Apple Silicon, CUDA, ROCm, SYCL, CPU).
4. Three-color admission across 3+1 physical memory topologies (discrete_gpu, apple_uma, cuda_uma, cpu_only),
   MoE vs dense contrast, Windows commit_limit, external reserves, CUDA SM < 7.5, DGX Spark UMA clamping,
   Host RAM elastic ladder (--ple-direct + --ram-experts-mib).
5. Pure-function idempotency & immutability, strict 0-env boundary, concurrent --dflash2, CLI exit codes &
   atomic --write-profile, host probe mocks, and full strata-poly CLI flag legality against engine/src/poly/.
"""
from __future__ import annotations

import copy
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
REPO_ROOT = TERMINAL.parent
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import linger_profile as LP  # noqa: E402
from strata_control import split_engine as SE  # noqa: E402

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

# ggml type ids from tools/gguf_reader.py
_GGML_F32 = 0
_GGML_F16 = 1
_GGML_Q4_K = 12
_GGML_Q8_0 = 8
_GGML_IQ3_XXS = 18
_GGML_IQ4_NL = 20


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_meta_entry(key: str, val: object) -> bytes:
    out = _gguf_str(key)
    if isinstance(val, bool):
        return out + struct.pack("<I?", 7, val)
    if isinstance(val, int):
        return out + struct.pack("<II", 4, val)
    if isinstance(val, str):
        return out + struct.pack("<I", 8) + _gguf_str(val)
    if isinstance(val, list):
        if all(isinstance(x, bool) for x in val):
            return out + struct.pack("<IIQ", 9, 7, len(val)) + struct.pack(f"<{len(val)}?", *val)
        if all(isinstance(x, int) and not isinstance(x, bool) for x in val):
            return out + struct.pack("<IIQ", 9, 4, len(val)) + struct.pack(f"<{len(val)}I", *val)
    raise TypeError(f"unsupported synthetic GGUF metadata value for {key}: {val!r}")


def _write_gguf_v3(path: Path, metadata: dict[str, object], tensors: list[tuple[str, list[int], int]]) -> Path:
    """Write a valid GGUF v3 binary header (parseable by tools/gguf_reader.py GGUFFile)."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for k, v in metadata.items():
        buf.extend(_gguf_meta_entry(k, v))
    offset = 0
    for name, shape, type_id in tensors:
        buf.extend(_gguf_str(name))
        buf.extend(struct.pack("<I", len(shape)))
        buf.extend(struct.pack(f"<{len(shape)}Q", *shape))
        buf.extend(struct.pack("<IQ", type_id, offset))
        offset += 64
    pad = (32 - (len(buf) % 32)) % 32
    buf.extend(b"\x00" * pad)
    path.write_bytes(bytes(buf))
    return path


def _qwen4_model_summary(*, dense_gib: float = 3.2, expert_gib: float = 12.5, ple_gib: float = 11.5) -> dict:
    return {
        "path": "/models/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf",
        "arch": "qwen4exp",
        "raw_arch": "qwen4exp",
        "display_name": "Qwen4-35B-A3B",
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
        "dense_bytes": int(dense_gib * GIB),
        "expert_bytes": int(expert_gib * GIB),
        "ple_bytes": int(ple_gib * GIB),
        "aux_bytes": 0,
        "split_complete": True,
        "nvfp4_kv_supported": True,
        "q8_kv_supported": True,
    }


def _muse_model_summary(*, dense_gib: float = 18.0) -> dict:
    return {
        "path": "/models/Muse-Glimmer-30B-Q4_K.gguf",
        "arch": "muse-glimmer",
        "raw_arch": "muse_glimmer",
        "display_name": "Muse-Glimmer-30B",
        "supported": True,
        "is_dense": True,
        "is_moe": False,
        "layers": 48,
        "nextn_layers": 0,
        "attention_layers": 12,
        "swa_layers": 36,
        "sliding_window": 4096,
        "gdn_layers": 0,
        "heads": 32,
        "kv_heads": 4,
        "head_dim": 128,
        "v_head_dim": 128,
        "gqa_ratio": 8,
        "context_trained": 131072,
        "expert_count": 0,
        "expert_used_count": 0,
        "has_mtp": False,
        "has_ple": False,
        "ple_direct_supported": False,
        "ssm": {"state_size": None, "group_count": None, "time_step_rank": None, "inner_size": None},
        "dense_non_ple_bytes": int(dense_gib * GIB),
        "dense_bytes": int(dense_gib * GIB),
        "expert_bytes": 0,
        "ple_bytes": 0,
        "aux_bytes": 0,
        "split_complete": True,
        "nvfp4_kv_supported": True,
        "q8_kv_supported": True,
    }


def _apple_host(chip: str, ram_gib: float, gpu_cores: int = 0, *, ram_avail_mib: int | None = None,
                ext_ram: int = 0, ext_vram: int = 0, autotune_disabled: bool = False) -> dict:
    return {
        "platform": "darwin",
        "backend": "metal",
        "topology": "apple_uma",
        "chip": chip,
        "gpu_cores": gpu_cores,
        "ram_total_mib": int(round(ram_gib * 1024)),
        "ram_available_mib": ram_avail_mib,
        "external_ram_reserve_mib": ext_ram,
        "external_vram_reserve_mib": ext_vram,
        "autotune_disabled": autotune_disabled,
    }


def _cuda_host(
    *,
    plat: str = "linux",
    gpu_name: str = "NVIDIA GeForce RTX 4090 D",
    vram_gib: float = 24.0,
    ram_gib: float = 64.0,
    sm: tuple[int, int] = (8, 9),
    sm_count: int = 114,
    is_wddm: bool = False,
    topology: str | None = None,
    vram_avail_mib: int | None = None,
    ram_avail_mib: int | None = None,
    commit_avail_mib: int | None = None,
    ext_ram: int = 0,
    ext_vram: int = 0,
) -> dict:
    return {
        "platform": plat,
        "backend": "cuda",
        "topology": topology or ("cuda_uma" if sm == (12, 1) else "discrete_gpu"),
        "gpu_name": gpu_name,
        "gpu_cores": sm_count,
        "sm_major": sm[0],
        "sm_minor": sm[1],
        "is_wddm": is_wddm,
        "is_windows": (plat == "windows"),
        "vram_total_mib": int(round(vram_gib * 1024)),
        "vram_available_mib": vram_avail_mib,
        "ram_total_mib": int(round(ram_gib * 1024)),
        "ram_available_mib": ram_avail_mib,
        "commit_available_mib": commit_avail_mib,
        "external_ram_reserve_mib": ext_ram,
        "external_vram_reserve_mib": ext_vram,
    }


def _flag_value(args: list[str], flag: str) -> str | None:
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            return args[i + 1]
    return None


class TestInspectModelGguf(unittest.TestCase):
    def test_qwen4_multishard_ple_aux_and_missing_shard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meta_s1 = {
                "general.architecture": "qwen4exp",
                "general.name": "Qwen4-35B-A3B",
                "split.no": 0,
                "split.count": 3,
                "qwen4exp.block_count": 5,
                "qwen4exp.nextn_predict_layers": 1,
                "qwen4exp.attention.head_count": 16,
                "qwen4exp.attention.head_count_kv": 2,
                "qwen4exp.attention.key_length": 256,
                "qwen4exp.attention.value_length": 256,
                "qwen4exp.context_length": 262144,
                "qwen4exp.expert_count": 256,
                "qwen4exp.expert_used_count": 8,
                "qwen4exp.ssm.state_size": 128,
                "qwen4exp.ssm.group_count": 16,
                "qwen4exp.ssm.time_step_rank": 32,
                "qwen4exp.ssm.inner_size": 4096,
            }
            s1 = _write_gguf_v3(
                root / "Qwen4-35B-A3B-IQ3_XXS-00001-of-00003.gguf",
                meta_s1,
                [
                    ("token_embd.weight", [256, 4], _GGML_F16),                 # 1024 * 2 = 2048 B dense
                    ("blk.0.attn_qkv_gate.weight", [256, 2], _GGML_Q8_0),       # 16 blocks * 34 = 544 B dense
                    ("blk.1.attn_qkv.weight", [256, 2], _GGML_Q8_0),            # 544 B dense
                    ("blk.2.attn_qkv_gate.weight", [256, 2], _GGML_Q8_0),       # 544 B dense
                    ("blk.3.attn_k.weight", [256, 2], _GGML_Q8_0),              # 544 B dense
                ],
            )
            s2 = _write_gguf_v3(
                root / "Qwen4-35B-A3B-IQ3_XXS-00002-of-00003.gguf",
                {"general.architecture": "qwen4exp", "split.no": 1, "split.count": 3},
                [
                    ("blk.0.ffn_gate_exps.weight", [256, 16], _GGML_IQ3_XXS),   # 16 blocks * 98 = 1568 B expert
                    ("blk.1.ffn_down_exps.weight", [256, 16], _GGML_IQ3_XXS),   # 1568 B expert
                    ("blk.4.attn_k.weight", [256, 2], _GGML_Q8_0),              # 544 B dense (nextn layer)
                    ("blk.4.nextn.eh_proj.weight", [256, 1], _GGML_F16),        # 512 B dense
                ],
            )
            s3 = _write_gguf_v3(
                root / "Qwen4-35B-A3B-IQ3_XXS-00003-of-00003.gguf",
                {"general.architecture": "qwen4exp", "split.no": 2, "split.count": 3},
                [
                    ("per_layer_token_embd.weight", [256, 8], _GGML_IQ4_NL),    # 64 blocks * 18 = 1152 B PLE
                ],
            )
            df2_dir = root / "dflash2"
            df2_dir.mkdir()
            (df2_dir / "model.safetensors").write_bytes(b"\x00" * 4096)
            (df2_dir / "config.json").write_text("{}", encoding="utf-8")  # not a weight file
            mmproj = root / "mmproj-BF16.gguf"
            mmproj.write_bytes(b"\x00" * 2048)

            # Directory input auto-selects 00001-of-00003 and aggregates all 3 shards + aux
            info = LP.inspect_model_gguf(root, dflash2_path=df2_dir, mmproj_path=mmproj)
            self.assertTrue(info["header_parsed"])
            self.assertTrue(info["supported"])
            self.assertEqual(info["reason"], "")
            self.assertTrue(info["split_complete"])
            self.assertEqual(info["missing_shards"], [])
            self.assertEqual(len(info["shards_found"]), 3)
            self.assertEqual(info["arch"], "qwen4exp")
            self.assertFalse(info["is_dense"])
            self.assertTrue(info["is_moe"])
            self.assertEqual(info["layers"], 5)
            self.assertEqual(info["attention_layers"], 2)  # blk.3 + blk.4
            self.assertEqual(info["gdn_layers"], 3)        # blk.0, 1, 2
            self.assertEqual(info["swa_layers"], 0)
            self.assertTrue(info["has_mtp"])
            self.assertTrue(info["has_ple"])
            self.assertTrue(info["ple_direct_supported"])
            self.assertEqual(info["ple_bytes"], 1152)
            self.assertEqual(info["expert_bytes"], 3136)
            self.assertEqual(info["dense_non_ple_bytes"], 2048 + 544 * 5 + 512)
            self.assertEqual(info["dense_bytes"], info["dense_non_ple_bytes"])
            self.assertEqual(info["dflash2_bytes"], 4096)
            self.assertEqual(info["mmproj_bytes"], 2048)
            self.assertEqual(info["aux_bytes"], 6144)
            self.assertEqual(info["total_file_bytes"], s1.stat().st_size + s2.stat().st_size + s3.stat().st_size)
            self.assertEqual(info["kv_per_token_f16_bytes"], 2 * 2 * (256 + 256) * 2)
            self.assertTrue(info["nvfp4_kv_supported"])
            self.assertTrue(info["q8_kv_supported"])
            self.assertIn("nvfp4", info["supported_kv_formats"])
            self.assertEqual(info["quantization"], "IQ3_XXS")

            # H2: When tail shard 3 AND explicit --ple-gguf BOTH exist, do NOT double-count ple_bytes,
            # while still counting any non-PLE tensors in tail shard 3!
            s3_with_extra = _write_gguf_v3(
                root / "Qwen4-35B-A3B-IQ3_XXS-00003-of-00003.gguf",
                {"general.architecture": "qwen4exp", "split.no": 2, "split.count": 3},
                [
                    ("per_layer_token_embd.weight", [256, 8], _GGML_IQ4_NL),    # 1152 B shadowed by --ple-gguf
                    ("output_norm.weight", [256], _GGML_F32),                   # 1024 B non-PLE must remain counted!
                ],
            )
            standalone_ple = _write_gguf_v3(
                root / "standalone-ple.gguf",
                {"general.architecture": "qwen4exp"},
                [("per_layer_token_embd.weight", [256, 16], _GGML_IQ4_NL)],  # 128 * 18 = 2304 B
            )
            info_both_ple = LP.inspect_model_gguf(s1, ple_gguf=standalone_ple)
            self.assertTrue(info_both_ple["split_complete"])
            self.assertEqual(info_both_ple["ple_bytes"], 2304)  # NOT 2304 + 1152!
            self.assertEqual(info_both_ple["dense_non_ple_bytes"], 2048 + 544 * 5 + 512 + 1024)

            # H1: Entering from non-first shard 2 while shard 1 exists promotes shard 1 as primary_path and keeps full metadata!
            info_s2_promoted = LP.inspect_model_gguf(s2)
            self.assertTrue(info_s2_promoted["split_complete"])
            self.assertEqual(Path(info_s2_promoted["path"]).resolve(), s1.resolve())
            self.assertEqual(info_s2_promoted["layers"], 5)
            self.assertEqual(info_s2_promoted["kv_heads"], 2)
            self.assertEqual(info_s2_promoted["head_dim"], 256)
            self.assertTrue(info_s2_promoted["nvfp4_kv_supported"])
            plan_from_s2 = LP.plan_linger_profile(info_s2_promoted, _apple_host("Apple M4", 16, 10))
            self.assertEqual(_flag_value(plan_from_s2["strata_profile"]["args"], "--model"), str(s1))
            # IQ3_XXS is <4-bit (bit3): compound precision guard upgrades auto nvfp4 -> q8_0
            self.assertEqual(plan_from_s2["strata_profile"]["kv"], "q8_0")

            # Standalone --ple-gguf replaces missing tail shard 3 of 3 cleanly
            s3_with_extra.unlink()
            info_ple = LP.inspect_model_gguf(s1, ple_gguf=standalone_ple)
            self.assertTrue(info_ple["split_complete"])
            self.assertTrue(info_ple["supported"])
            self.assertEqual(info_ple["ple_bytes"], 2304)
            self.assertEqual(info_ple["expert_bytes"], 3136)

            # Without --ple-gguf and with shard 3 deleted -> missing_shards detected -> admission red, unlock=0 (L1)!
            info_missing = LP.inspect_model_gguf(s1)
            self.assertFalse(info_missing["split_complete"])
            self.assertFalse(info_missing["supported"])
            self.assertTrue(bool(info_missing["reason"]))
            self.assertEqual(len(info_missing["missing_shards"]), 1)
            plan_miss = LP.plan_linger_profile(info_missing, _apple_host("Apple M5 Ultra", 128, 64))
            self.assertEqual(plan_miss["admission"], "red")
            self.assertFalse(plan_miss["fits_now"])
            self.assertEqual(plan_miss["bottleneck_pool"], "none")
            self.assertEqual(plan_miss["error_code"], "missing_shards")
            self.assertEqual(plan_miss["minimum_unlock_bytes"], 0)
            self.assertEqual(set(plan_miss["min_startup_mib"].keys()), {"vram", "ram", "uma", "commit_limit"})

            # Non-first shard entry (00002-of-00003): promotes shard 1 and detects missing shard 3!
            info_from_s2_miss3 = LP.inspect_model_gguf(s2)
            self.assertFalse(info_from_s2_miss3["split_complete"])
            self.assertEqual(Path(info_from_s2_miss3["path"]).resolve(), s1.resolve())
            self.assertEqual(len(info_from_s2_miss3["missing_shards"]), 1)
            self.assertIn("00003-of-00003.gguf", info_from_s2_miss3["missing_shards"][0])

            # With --ple-gguf on qwen4exp, non-first shard entry promotes shard 1 and allows missing trailing shard 3...
            info_from_s2_ple = LP.inspect_model_gguf(s2, ple_gguf=standalone_ple)
            self.assertTrue(info_from_s2_ple["split_complete"])
            self.assertEqual(Path(info_from_s2_ple["path"]).resolve(), s1.resolve())
            self.assertEqual(info_from_s2_ple["reason"], "")
            self.assertEqual(info_from_s2_ple["ple_bytes"], 2304)

            # ...but still detects missing shard 1!
            s1.unlink()
            info_from_s2_miss1 = LP.inspect_model_gguf(s2, ple_gguf=standalone_ple)
            self.assertFalse(info_from_s2_miss1["split_complete"])
            self.assertEqual(len(info_from_s2_miss1["missing_shards"]), 1)
            self.assertIn("00001-of-00003.gguf", info_from_s2_miss1["missing_shards"][0])

            # H4: Renamed multi-shard GGUF (no -00001-of-NNNNN suffix) still detects incomplete split & missing split.no=0!
            renamed_s1 = _write_gguf_v3(
                root / "renamed_part_a.gguf",
                {**meta_s1, "split.no": 0, "split.count": 3},
                [("token_embd.weight", [256, 4], _GGML_F16)],
            )
            info_ren1 = LP.inspect_model_gguf(renamed_s1)
            self.assertFalse(info_ren1["split_complete"])
            self.assertFalse(info_ren1["supported"])
            self.assertTrue(bool(info_ren1["missing_shards"]))

            renamed_s2 = _write_gguf_v3(
                root / "renamed_part_b.gguf",
                {"general.architecture": "qwen4exp", "split.no": 1, "split.count": 2},
                [("blk.0.ffn_gate_exps.weight", [256, 16], _GGML_IQ3_XXS)],
            )
            info_ren2 = LP.inspect_model_gguf(renamed_s2)
            self.assertFalse(info_ren2["split_complete"])
            self.assertTrue(any("split.no=0" in m for m in info_ren2["missing_shards"]))

            # H4: Directory scan excludes mmproj-*.gguf even if it sorts alphabetically before model.gguf!
            mm_dir = root / "mmproj_dir"
            mm_dir.mkdir()
            _write_gguf_v3(mm_dir / "aaa-mmproj-BF16.gguf", {"general.architecture": "clip"}, [])
            real_model = _write_gguf_v3(
                mm_dir / "zzz-model.gguf",
                {
                    "general.architecture": "muse_glimmer",
                    "muse_glimmer.block_count": 4,
                    "muse_glimmer.attention.head_count": 32,
                    "muse_glimmer.attention.head_count_kv": 4,
                    "muse_glimmer.attention.key_length": 128,
                    "muse_glimmer.attention.value_length": 128,
                },
                [("token_embd.weight", [256, 4], _GGML_Q4_K)],
            )
            info_dir = LP.inspect_model_gguf(mm_dir)
            self.assertEqual(Path(info_dir["path"]).resolve(), real_model.resolve())
            self.assertEqual(info_dir["arch"], "muse-glimmer")

            # L2: Unknown GGML type falls back to offset-diff sizing and sets estimated_only=True
            unk_path = root / "unknown_type.gguf"
            _write_gguf_v3(
                unk_path,
                {
                    "general.architecture": "qwen4exp",
                    "qwen4exp.block_count": 2,
                    "qwen4exp.attention.head_count": 16,
                    "qwen4exp.attention.head_count_kv": 2,
                    "qwen4exp.attention.key_length": 256,
                    "qwen4exp.attention.value_length": 256,
                },
                [
                    ("blk.0.ffn_gate_exps.weight", [256, 4], 255),  # unknown type id 255, offset 0..64 -> 64 B
                    ("blk.0.attn_k.weight", [256, 2], _GGML_Q8_0),  # offset 64
                ],
            )
            with unk_path.open("ab") as fh:
                fh.write(b"\x00" * 1024)
            info_unk = LP.inspect_model_gguf(unk_path)
            self.assertTrue(info_unk["estimated_only"])
            self.assertEqual(info_unk["expert_bytes"], 64)

            # M1: Per-layer head_count_kv list containing zeros (e.g. lfm2moe / nemochonk) + Q8/BasinKV arch sets
            lfm_path = _write_gguf_v3(
                root / "lfm2moe-Q4_K.gguf",
                {
                    "general.architecture": "lfm2moe",
                    "lfm2moe.block_count": 4,
                    "lfm2moe.expert_count": 32,
                    "lfm2moe.expert_used_count": 4,
                    "lfm2moe.attention.head_count": 32,
                    "lfm2moe.attention.head_count_kv": [0, 0, 8, 0],
                    "lfm2moe.attention.key_length": 128,
                    "lfm2moe.attention.value_length": 128,
                },
                [("blk.2.attn_k.weight", [256, 2], _GGML_F16)],
            )
            lfm_info = LP.inspect_model_gguf(lfm_path)
            self.assertEqual(lfm_info["kv_heads"], 8)
            self.assertTrue(lfm_info["q8_kv_supported"])
            self.assertIn("nemochonk", LP.BASINKV_ARCHES)
            self.assertIn("nemochonk", LP.Q8_KV_ARCHES)
            self.assertIn("clover_moe", LP.Q8_KV_ARCHES)
            self.assertIn("laguna", LP.Q8_KV_ARCHES)

    def test_muse_glimmer_dense_and_swa_patterns(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_meta = {
                "general.architecture": "muse_glimmer",
                "general.name": "Muse-Glimmer-30B",
                "muse_glimmer.block_count": 8,
                "muse_glimmer.attention.head_count": 32,
                "muse_glimmer.attention.head_count_kv": 4,
                "muse_glimmer.attention.key_length": 128,
                "muse_glimmer.attention.value_length": 128,
                "muse_glimmer.attention.sliding_window": 4096,
                "muse_glimmer.context_length": 131072,
            }
            tensors = [
                ("token_embd.weight", [256, 4], _GGML_Q4_K),         # 4 * 144 = 576 B
                ("blk.0.ffn_gate.weight", [256, 8], _GGML_Q4_K),     # 8 * 144 = 1152 B
            ]
            # 1) Default stride 4 -> 8 layers = 2 global + 6 SWA
            p_def = _write_gguf_v3(root / "muse-default-Q4_K.gguf", base_meta, tensors)
            i_def = LP.inspect_model_gguf(p_def)
            self.assertEqual(i_def["arch"], "muse-glimmer")
            self.assertTrue(i_def["is_dense"])
            self.assertFalse(i_def["is_moe"])
            self.assertEqual(i_def["expert_bytes"], 0)
            self.assertEqual(i_def["ple_bytes"], 0)
            self.assertFalse(i_def["ple_direct_supported"])
            self.assertEqual(i_def["dense_non_ple_bytes"], 576 + 1152)
            self.assertEqual(i_def["attention_layers"], 2)
            self.assertEqual(i_def["swa_layers"], 6)
            self.assertEqual(i_def["gdn_layers"], 0)
            self.assertTrue(i_def["nvfp4_kv_supported"])
            self.assertTrue(i_def["q8_kv_supported"])

            # 2) Explicit array pattern: [1, 0, 1, 0, 1, 0, 1, 0] -> 4 SWA + 4 global
            p_arr = _write_gguf_v3(
                root / "muse-arr-Q4_K.gguf",
                {**base_meta, "muse_glimmer.attention.sliding_window_pattern": [True, False] * 4},
                tensors,
            )
            i_arr = LP.inspect_model_gguf(p_arr)
            self.assertEqual(i_arr["attention_layers"], 4)
            self.assertEqual(i_arr["swa_layers"], 4)

            # 3) Explicit integer stride 2 -> 4 global + 4 SWA
            p_int = _write_gguf_v3(
                root / "muse-stride2-Q4_K.gguf",
                {**base_meta, "muse_glimmer.attention.sliding_window_pattern": 2},
                tensors,
            )
            i_int = LP.inspect_model_gguf(p_int)
            self.assertEqual(i_int["attention_layers"], 4)
            self.assertEqual(i_int["swa_layers"], 4)

    def test_other_moe_families_and_stub_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # DeepSeek4 using .experts. naming
            ds_path = _write_gguf_v3(
                root / "DeepSeek-V4-Q4_K.gguf",
                {
                    "general.architecture": "deepseek4",
                    "deepseek4.block_count": 4,
                    "deepseek4.expert_count": 128,
                    "deepseek4.expert_used_count": 8,
                    "deepseek4.attention.head_count": 16,
                    "deepseek4.attention.head_count_kv": 16,
                    "deepseek4.attention.key_length": 128,
                    "deepseek4.attention.value_length": 128,
                },
                [
                    ("blk.0.attn_k.weight", [256, 2], _GGML_F16),
                    ("blk.0.experts.0.gate.weight", [256, 4], _GGML_Q4_K),
                ],
            )
            ds = LP.inspect_model_gguf(ds_path)
            self.assertEqual(ds["arch"], "deepseek4")
            self.assertTrue(ds["is_moe"])
            self.assertEqual(ds["expert_bytes"], 4 * 144)
            self.assertFalse(ds["nvfp4_kv_supported"])
            self.assertFalse(ds["ple_direct_supported"])

            # Stub 4-byte GGUF
            stub = root / "stub.gguf"
            stub.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                LP.inspect_model_gguf(stub, allow_unparsed=False)
            fb = LP.inspect_model_gguf(stub, allow_unparsed=True, fallback_arch="qwen4exp")
            self.assertFalse(fb["header_parsed"])
            self.assertTrue(fb["estimated_only"])
            self.assertIsNotNone(fb["parse_error"])
            self.assertEqual(fb["arch"], "qwen4exp")


class TestWhitelistAndFallbackMatrix(unittest.TestCase):
    def test_all_10_verified_whitelist_tiers(self):
        q4 = _qwen4_model_summary()
        q4_large = _qwen4_model_summary(dense_gib=3.5, expert_gib=21.0, ple_gib=11.5)
        muse = _muse_model_summary()

        # 1. apple9-m4-16g
        p1 = LP.plan_linger_profile(q4, _apple_host("Apple M4", 16, 10), mode="linger")
        sp1 = p1["strata_profile"]
        self.assertEqual(p1["tier_id"], "apple9-m4-16g")
        self.assertTrue(p1["matched_whitelist"])
        self.assertEqual((sp1["context"], sp1["max_context"], sp1["parallel"], sp1["kv"], sp1["kv_whole"], sp1["snap_dtype"],
                          sp1["ple_mode"], sp1["prompt_batch"], sp1["conversation_cache_mib"],
                          sp1["shared_prefix_mib"], sp1["min_free_mib"], sp1["swap_adaptive"],
                          sp1["radix_prefix"], sp1["draft_vocab"], sp1["conversation_cache_disk_mib"],
                          sp1["park_checkpoints"], sp1["lossless"], sp1["metal_memory"],
                          sp1["vram_reserve_mib"], sp1["batch_mtp"], sp1["dflash2_concurrent"]),
                         (24576, 24576, 2, "q8_0", False, "bf16", "direct", 256, 512, 512, 1024, True, True, True,
                          512, 2, True, "balanced", None, "auto", False))
        self.assertEqual(p1["env"], {})
        # 4-bit Qwen4 retains native --kv nvfp4 while using --snap-dtype bf16
        q4_bit4 = {**q4, "path": "/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"}
        p1_4bit = LP.plan_linger_profile(q4_bit4, _apple_host("Apple M4", 16, 10), mode="linger")
        self.assertEqual((p1_4bit["strata_profile"]["kv"], p1_4bit["strata_profile"]["snap_dtype"]), ("nvfp4", "bf16"))

        # 2. apple10-m5-16g
        p2 = LP.plan_linger_profile(q4, _apple_host("Apple M5", 16, 8), mode="linger")
        self.assertEqual(p2["tier_id"], "apple10-m5-16g")
        self.assertTrue(p2["matched_whitelist"])
        self.assertEqual(p2["strata_profile"]["prompt_batch"], 512)
        self.assertFalse(p2["strata_profile"]["dflash2_concurrent"])

        # 3. apple9-m3-24g
        p3 = LP.plan_linger_profile(q4, _apple_host("Apple M3", 24, 10), mode="linger")
        sp3 = p3["strata_profile"]
        self.assertEqual(p3["tier_id"], "apple9-m3-24g")
        self.assertTrue(p3["matched_whitelist"])
        self.assertEqual((sp3["context"], sp3["parallel"], sp3["kv"], sp3["conversation_cache_mib"],
                          sp3["shared_prefix_mib"], sp3["min_free_mib"], sp3["prompt_batch"], sp3["lossless"],
                          sp3["dflash2_concurrent"]),
                         (32768, 2, "q8_0", 1024, 512, 1536, 256, True, False))

        # 4. apple10-pro-64g (Qwen4 + Muse)
        p4_q = LP.plan_linger_profile(q4, _apple_host("Apple M5 Pro", 64, 20), mode="linger")
        sp4 = p4_q["strata_profile"]
        self.assertEqual(p4_q["tier_id"], "apple10-pro-64g")
        self.assertTrue(p4_q["matched_whitelist"])
        self.assertEqual((sp4["context"], sp4["parallel"], sp4["decode_quantum"], sp4["kv"], sp4["kv_whole"],
                          sp4["ple_mode"], sp4["prompt_batch"], sp4["conversation_cache_mib"],
                          sp4["shared_prefix_mib"], sp4["lossless"], sp4["dflash2_concurrent"]),
                         (65536, 4, 8, "q8_0", False, "mmap", None, 2048, 2048, True, True))
        self.assertNotIn("--kv-whole", sp4["args"])

        p4_m = LP.plan_linger_profile(muse, _apple_host("Apple M5 Pro", 64, 20), mode="linger")
        self.assertEqual(p4_m["tier_id"], "apple10-pro-64g")
        self.assertIsNone(p4_m["strata_profile"]["ple_mode"])
        self.assertIsNone(p4_m["strata_profile"]["batch_mtp"])
        self.assertNotIn("--ple-mmap", p4_m["strata_profile"]["args"])
        self.assertNotIn("--ple-direct", p4_m["strata_profile"]["args"])
        self.assertNotIn("--batch-mtp", p4_m["strata_profile"]["args"])

        # 5. apple10-ultra-96g+
        p5 = LP.plan_linger_profile(q4, _apple_host("Apple M5 Ultra", 256, 80), mode="linger")
        sp5 = p5["strata_profile"]
        self.assertEqual(p5["tier_id"], "apple10-ultra-96g+")
        self.assertTrue(p5["matched_whitelist"])
        self.assertEqual((sp5["context"], sp5["parallel"], sp5["decode_quantum"], sp5["kv"], sp5["kv_whole"],
                          sp5["conversation_cache_mib"], sp5["shared_prefix_mib"], sp5["lossless"],
                          sp5["dflash2_concurrent"]),
                         (131072, 8, 16, "q8_0", False, 8192, 8192, True, True))
        self.assertNotIn("--kv-whole", sp5["args"])
        self.assertEqual(p5["env"], {})

        # 6. sm120-8g-wddm-32g (Win RTX 5060 8G + 32G RAM)
        p6 = LP.plan_linger_profile(
            q4,
            _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=32,
                       sm=(12, 0), sm_count=30, is_wddm=True),
            mode="linger",
        )
        sp6 = p6["strata_profile"]
        self.assertEqual(p6["tier_id"], "sm120-8g-wddm-32g")
        self.assertTrue(p6["matched_whitelist"])
        self.assertEqual((sp6["context"], sp6["parallel"], sp6["kv"], sp6["kv_block_cache"],
                          sp6["ple_mode"], sp6["snap_dtype"], sp6["conversation_cache_mib"],
                          sp6["shared_prefix_mib"], sp6["metal_memory"], sp6["dflash2_concurrent"]),
                         (32768, 2, "q8_0", True, "direct", "bf16", 1024, 512, None, False))
        self.assertIn("--kv-block-cache", sp6["args"])
        self.assertNotIn("--metal-optimize", sp6["args"])
        self.assertNotIn("--vram-reserve-mib", sp6["args"])
        p6_4bit = LP.plan_linger_profile(
            q4_bit4,
            _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=32,
                       sm=(12, 0), sm_count=30, is_wddm=True),
            mode="linger",
        )
        self.assertEqual((p6_4bit["strata_profile"]["kv"], p6_4bit["strata_profile"]["snap_dtype"]), ("nvfp4", "bf16"))

        # 7. sm89-16g-wddm-32g (Win RTX 4060 Ti 16G + 32G RAM)
        p7 = LP.plan_linger_profile(
            q4,
            _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 4060 Ti", vram_gib=16, ram_gib=32,
                       sm=(8, 9), sm_count=34, is_wddm=True),
            mode="linger",
        )
        self.assertEqual(p7["tier_id"], "sm89-16g-wddm-32g")
        self.assertTrue(p7["matched_whitelist"])
        self.assertEqual(p7["strata_profile"]["shared_prefix_mib"], 1024)
        self.assertTrue(p7["strata_profile"]["kv_block_cache"])
        self.assertFalse(p7["strata_profile"]["dflash2_concurrent"])

        # 8a. sm89-24g-linux-resident
        p8r = LP.plan_linger_profile(
            q4,
            _cuda_host(plat="linux", gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=64,
                       sm=(8, 9), sm_count=114, is_wddm=False),
            mode="linger",
        )
        self.assertEqual(p8r["tier_id"], "sm89-24g-linux-resident")
        self.assertTrue(p8r["matched_whitelist"])
        self.assertEqual((p8r["strata_profile"]["context"], p8r["strata_profile"]["parallel"],
                          p8r["strata_profile"]["kv_block_cache"], p8r["strata_profile"]["ple_mode"],
                          p8r["strata_profile"]["dflash2_concurrent"]),
                         (65536, 4, False, "mmap", True))

        # 8b. sm89-24g-linux-partial
        p8p = LP.plan_linger_profile(
            q4_large,
            _cuda_host(plat="linux", gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=32,
                       sm=(8, 9), sm_count=114, is_wddm=False),
            mode="linger",
        )
        self.assertEqual(p8p["tier_id"], "sm89-24g-linux-partial")
        self.assertTrue(p8p["matched_whitelist"])
        self.assertEqual((p8p["strata_profile"]["context"], p8p["strata_profile"]["parallel"],
                          p8p["strata_profile"]["kv_block_cache"], p8p["strata_profile"]["ple_mode"],
                          p8p["strata_profile"]["snap_dtype"], p8p["strata_profile"]["dflash2_concurrent"]),
                         (65536, 2, True, "direct", "bf16", False))

        # L3: 24 GiB RTX 4090 D headroom calibration: 21.5 GiB Qwen4 -> partial, 15.7 GiB Qwen4 & 18.0 GiB Muse -> resident
        h_4090d = _cuda_host(plat="linux", gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=64,
                             sm=(8, 9), sm_count=114, is_wddm=False)
        q4_215 = _qwen4_model_summary(dense_gib=3.5, expert_gib=18.0, ple_gib=11.5)  # 21.5 GiB weights
        self.assertEqual(LP.plan_linger_profile(q4_215, h_4090d)["tier_id"], "sm89-24g-linux-partial")
        self.assertEqual(LP.plan_linger_profile(q4, h_4090d)["tier_id"], "sm89-24g-linux-resident")
        self.assertEqual(LP.plan_linger_profile(muse, h_4090d)["tier_id"], "sm89-24g-linux-resident")

        # 9. sm120-96g-linux
        p9 = LP.plan_linger_profile(
            q4,
            _cuda_host(plat="linux", gpu_name="NVIDIA RTX PRO 6000 Blackwell", vram_gib=96, ram_gib=128,
                       sm=(12, 0), sm_count=188, is_wddm=False),
            mode="linger",
        )
        sp9 = p9["strata_profile"]
        self.assertEqual(p9["tier_id"], "sm120-96g-linux")
        self.assertTrue(p9["matched_whitelist"])
        self.assertEqual((sp9["context"], sp9["parallel"], sp9["decode_quantum"], sp9["kv"], sp9["kv_whole"],
                          sp9["conversation_cache_mib"], sp9["shared_prefix_mib"], sp9["dflash2_concurrent"]),
                         (131072, 8, 16, "q8_0", False, 8192, 8192, True))

        # 10. sm121-gb10-128g-uma
        p10 = LP.plan_linger_profile(
            q4,
            _cuda_host(plat="linux", gpu_name="NVIDIA GB10", vram_gib=128, ram_gib=128,
                       sm=(12, 1), sm_count=48, is_wddm=False, topology="cuda_uma"),
            mode="linger",
        )
        sp10 = p10["strata_profile"]
        self.assertEqual(p10["tier_id"], "sm121-gb10-128g-uma")
        self.assertTrue(p10["matched_whitelist"])
        self.assertEqual((sp10["context"], sp10["parallel"], sp10["decode_quantum"], sp10["kv"], sp10["kv_whole"],
                          sp10["dflash2_concurrent"]),
                         (131072, 8, 16, "q8_0", False, True))

    def test_zero_extrapolation_unmeasured_fallbacks(self):
        q4 = _qwen4_model_summary()
        unmeasured_hosts = [
            ("M1 16G", _apple_host("Apple M1", 16, 8), "apple-uma-fallback-le18g", 24576, 2),
            ("M2 24G", _apple_host("Apple M2", 24, 10), "apple-uma-fallback-19to47g", 32768, 2),
            ("M3 16G", _apple_host("Apple M3", 16, 10), "apple-uma-fallback-le18g", 24576, 2),
            ("M4 48G", _apple_host("Apple M4 Pro", 48, 20), "apple-uma-fallback-48to95g", 32768, 2),
            ("M4 128G", _apple_host("Apple M4 Max", 128, 40), "apple-uma-fallback-ge96g", 65536, 4),
            ("M5 24G", _apple_host("Apple M5", 24, 10), "apple-uma-fallback-19to47g", 32768, 2),
            ("M5 48G", _apple_host("Apple M5 Pro", 48, 20), "apple-uma-fallback-48to95g", 32768, 2),
            ("M6 Ultra 256G", _apple_host("Apple M6 Ultra", 256, 80), "apple-uma-fallback-ge96g", 65536, 4),
            ("L4 24G 58SM", _cuda_host(gpu_name="NVIDIA L4", vram_gib=24, ram_gib=64, sm=(8, 9), sm_count=58),
             "cuda-discrete-fallback-20to48g", 32768, 2),
            ("RTX 3090 24G", _cuda_host(gpu_name="NVIDIA GeForce RTX 3090", vram_gib=24, ram_gib=64, sm=(8, 6), sm_count=82),
             "cuda-discrete-fallback-20to48g", 32768, 2),
            ("Win 5060 8G 16G RAM", _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=16,
                                               sm=(12, 0), sm_count=30, is_wddm=True),
             "cuda-discrete-fallback-le10g", 16384, 2),
            ("Win 4090 24G", _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 4090", vram_gib=24, ram_gib=64,
                                        sm=(8, 9), sm_count=128, is_wddm=True),
             "cuda-discrete-fallback-20to48g", 32768, 2),
            ("CUDA UMA 48G", _cuda_host(plat="linux", gpu_name="NVIDIA GB10 Dev", vram_gib=48, ram_gib=48,
                                        sm=(12, 1), sm_count=48, topology="cuda_uma"),
             "cuda-uma-fallback-lt64g", 32768, 2),
            ("CUDA UMA 80G", _cuda_host(plat="linux", gpu_name="NVIDIA GB10 Dev", vram_gib=80, ram_gib=80,
                                        sm=(12, 1), sm_count=48, topology="cuda_uma"),
             "cuda-uma-fallback-64to99g", 65536, 4),
            # H5: Tightened zero-extrapolation guards (GH200 sm_90, RTX 4000 SFF Ada, M4 Pro 16G, M3 Pro 24G, M5 Max 128G)
            ("GH200 sm_90 480G UMA", _cuda_host(plat="linux", gpu_name="NVIDIA GH200 480GB", vram_gib=480, ram_gib=480,
                                                sm=(9, 0), sm_count=132, topology="cuda_uma"),
             "cuda-uma-fallback-ge100g", 65536, 4),
            ("RTX 4000 SFF Ada 20G", _cuda_host(plat="linux", gpu_name="NVIDIA RTX 4000 SFF Ada Generation", vram_gib=20,
                                                ram_gib=64, sm=(8, 9), sm_count=0),
             "cuda-discrete-fallback-20to48g", 32768, 2),
            ("M4 Pro 16G 16c", _apple_host("Apple M4 Pro", 16, 16), "apple-uma-fallback-le18g", 24576, 2),
            ("M3 Pro 24G 14c", _apple_host("Apple M3 Pro", 24, 14), "apple-uma-fallback-19to47g", 32768, 2),
            ("M5 Max 128G 48c", _apple_host("Apple M5 Max", 128, 48), "apple-uma-fallback-ge96g", 65536, 4),
        ]
        for label, host, exp_tier, exp_ctx, exp_par in unmeasured_hosts:
            with self.subTest(case=label):
                plan = LP.plan_linger_profile(q4, host, mode="linger")
                self.assertFalse(plan["matched_whitelist"], label)
                self.assertEqual(plan["tier_id"], exp_tier, label)
                self.assertEqual(plan["strata_profile"]["context"], exp_ctx, label)
                self.assertEqual(plan["strata_profile"]["parallel"], exp_par, label)
                self.assertFalse(plan["strata_profile"]["kv_whole"], label)
                self.assertFalse(plan["strata_profile"]["dflash2_concurrent"], label)
                self.assertTrue(plan["strata_profile"]["lossless"], label)
                self.assertIn(plan["bottleneck_pool"], LP.VALID_BOTTLENECK_POOLS, label)
                self.assertEqual(plan["env"], {})

        # M4: Unknown CUDA SM (0, 0) must NOT auto-select --kv nvfp4 across all modes
        h_unk_sm = _cuda_host(plat="linux", gpu_name="NVIDIA Generic GPU", vram_gib=16, ram_gib=32, sm=(0, 0), sm_count=0)
        for mode in ("linger", "linger-batch2", "multi", "single"):
            p_unk = LP.plan_linger_profile(q4, h_unk_sm, mode=mode, overrides={"context": 32768})
            self.assertEqual(p_unk["strata_profile"]["kv"], "q8_0", mode)

        # Non-CUDA / non-Metal backends never emit --metal-* or --kv nvfp4
        for label, host, prefix in (
            ("ROCm", {"platform": "linux", "backend": "rocm", "topology": "discrete_gpu",
                      "vram_total_mib": 24576, "ram_total_mib": 65536}, "rocm-fallback-"),
            ("SYCL", {"platform": "linux", "backend": "sycl", "topology": "discrete_gpu",
                      "vram_total_mib": 16384, "ram_total_mib": 32768}, "sycl-fallback-"),
            ("CPU", {"platform": "linux", "backend": "cpu", "topology": "cpu_only",
                     "vram_total_mib": 0, "ram_total_mib": 65536}, "cpu-fallback"),
        ):
            with self.subTest(backend=label):
                plan = LP.plan_linger_profile(q4, host, mode="linger")
                self.assertFalse(plan["matched_whitelist"])
                self.assertTrue(plan["tier_id"].startswith(prefix), plan["tier_id"])
                args = plan["strata_profile"]["args"]
                self.assertNotIn("--metal-optimize", args)
                self.assertNotIn("--metal-memory", args)
                self.assertNotEqual(_flag_value(args, "--kv"), "nvfp4")


class TestThreeTierAdmissionAndTopologies(unittest.TestCase):
    def test_moe_vs_dense_admission_across_small_and_large_hosts(self):
        q4 = _qwen4_model_summary()
        muse = _muse_model_summary(dense_gib=18.0)

        # Small hosts: Qwen4-35B MoE -> yellow (elastic streaming); Muse-30B dense -> red (hard block)
        for label, host, exp_pool in (
            ("Win 5060 8G", _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=32,
                                       sm=(12, 0), sm_count=30, is_wddm=True), "vram"),
            ("Mac M4 16G", _apple_host("Apple M4", 16, 10), "uma"),
        ):
            with self.subTest(small_host=label):
                pq = LP.plan_linger_profile(q4, host, mode="linger")
                self.assertEqual(pq["admission"], "yellow")
                self.assertEqual(pq["admission_tier"], 2)
                self.assertTrue(pq["fits_now"])
                self.assertTrue(pq["degraded"])
                self.assertTrue(pq["memory_pressure_warning"])
                self.assertEqual(pq["bottleneck_pool"], exp_pool)
                self.assertIsNone(pq["error_code"])
                self.assertEqual(pq["minimum_memory_bytes"], pq["load_need_bytes"])
                self.assertEqual(pq["minimum_unlock_bytes"], 0)
                if exp_pool == "uma":
                    self.assertEqual(pq["host_ram_bytes"], 0)
                    self.assertGreater(pq["min_startup_mib"]["vram"], 0)
                    self.assertGreater(pq["min_startup_mib"]["uma"], 0)
                    self.assertEqual(pq["min_startup_mib"]["ram"], 0)
                    self.assertEqual(pq["min_startup_mib"]["commit_limit"], 0)
                else:
                    # Windows 8G WDDM: commit_limit calculated even when commit_available_mib is None;
                    # VRAM reserve included (~5.1-5.8 GiB floor); union target_total_mib does not double-count experts
                    self.assertGreater(pq["min_startup_mib"]["commit_limit"], pq["min_startup_mib"]["vram"])
                    self.assertEqual(pq["min_startup_mib"]["uma"], 0)
                    self.assertEqual(pq["memory_breakdown_mib"]["vram_reserve_mib"], 768.0)
                    self.assertGreaterEqual(pq["min_startup_mib"]["vram"], 5000)
                    self.assertLessEqual(pq["min_startup_mib"]["vram"], 5900)
                    # Union target must be strictly less than naive vram_target + ram_target (no double counting)
                    self.assertLess(
                        pq["target_memory_bytes"],
                        pq["memory_bytes"] + pq["host_ram_bytes"],
                    )
                    self.assertGreater(pq["host_ram_bytes"], 0)
                    self.assertNotEqual(pq["host_ram_bytes"], host["ram_total_mib"] * MIB)

                pm = LP.plan_linger_profile(muse, host, mode="linger")
                self.assertEqual(pm["admission"], "red")
                self.assertEqual(pm["admission_tier"], 3)
                self.assertFalse(pm["fits_now"])
                self.assertEqual(pm["bottleneck_pool"], exp_pool)
                self.assertEqual(pm["offload_mode"], "blocked")
                if exp_pool == "uma":
                    # L4: Apple UMA GPU-cap red compares same-pool Metal GPU floor against Metal GPU budget
                    self.assertEqual(pm["load_need_bytes"], pm["min_startup_mib"]["vram"] * MIB)
                else:
                    self.assertEqual(pm["minimum_memory_bytes"], pm["load_need_bytes"])
                self.assertGreater(pm["minimum_unlock_bytes"], 0)

        # L4: 8 GiB Mac running a compact 2 GiB dense model must not be falsely blocked by 1.5 GiB gpu_budget_gb
        small_dense = _muse_model_summary(dense_gib=2.0)
        p_8g_small = LP.plan_linger_profile(small_dense, _apple_host("Apple M4", 8, 10), mode="linger")
        self.assertTrue(p_8g_small["fits_now"])
        self.assertGreater(p_8g_small["host"]["metal_working_set_mib"], 5000)

        # Win 4G / low available VRAM on Qwen4-35B triggers red on vram
        p_low_vram = LP.plan_linger_profile(
            q4,
            _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=32,
                       sm=(12, 0), sm_count=30, is_wddm=True, vram_avail_mib=4200),
            mode="linger",
        )
        self.assertEqual(p_low_vram["admission"], "red")
        self.assertEqual(p_low_vram["bottleneck_pool"], "vram")
        self.assertEqual(p_low_vram["memory_breakdown_mib"]["vram_reserve_mib"], 512.0)
        self.assertEqual(p_low_vram["minimum_memory_bytes"], p_low_vram["load_need_bytes"])

        # Large hosts: both Qwen4 & Muse -> green
        for label, host in (
            ("M5 Pro 64G", _apple_host("Apple M5 Pro", 64, 20)),
            ("M5 Ultra 256G", _apple_host("Apple M5 Ultra", 256, 80)),
            ("PRO 6000 96G", _cuda_host(gpu_name="NVIDIA RTX PRO 6000", vram_gib=96, ram_gib=128, sm=(12, 0), sm_count=188)),
            ("DGX Spark 128G", _cuda_host(gpu_name="NVIDIA GB10", vram_gib=128, ram_gib=128, sm=(12, 1), sm_count=48,
                                          topology="cuda_uma")),
        ):
            for mlabel, model in (("Qwen4", q4), ("Muse", muse)):
                with self.subTest(large_host=label, model=mlabel):
                    plan = LP.plan_linger_profile(model, host, mode="linger")
                    self.assertEqual(plan["admission"], "green")
                    self.assertEqual(plan["admission_tier"], 1)
                    self.assertTrue(plan["fits_now"])
                    self.assertFalse(plan["degraded"])
                    self.assertFalse(plan["memory_pressure_warning"])
                    self.assertEqual(plan["offload_mode"], "full_gpu")
                    self.assertEqual(plan["bottleneck_pool"], "none")
                    self.assertIsNone(plan["error_code"])
                    self.assertGreater(plan["memory_bytes"], 0)
                    if plan["topology"] in ("apple_uma", "cuda_uma"):
                        self.assertEqual(plan["host_ram_bytes"], 0)
                    if mlabel == "Qwen4" and plan["strata_profile"]["ple_mode"] == "mmap":
                        self.assertEqual(plan["memory_breakdown_mib"]["ple_min_mib"], 512.0)
                        self.assertAlmostEqual(plan["memory_breakdown_mib"]["ple_target_mib"], 11.5 * 1024, delta=1.0)

    def test_windows_commit_limit_sm_floor_external_reserves_dgx_uma_and_ram_ladder(self):
        q4 = _qwen4_model_summary()

        # 1. Windows commit_available_mib insufficient -> red + bottleneck_pool="commit_limit"
        p_commit = LP.plan_linger_profile(
            q4,
            _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=32,
                       sm=(12, 0), sm_count=30, is_wddm=True, commit_avail_mib=2048),
        )
        self.assertEqual(p_commit["admission"], "red")
        self.assertEqual(p_commit["bottleneck_pool"], "commit_limit")
        self.assertFalse(p_commit["fits_now"])

        # 2. CUDA SM < 7.5 -> red + bottleneck_pool="none" + error_code="unsupported_gpu_sm" + unlock=0 (L1)
        p_old_sm = LP.plan_linger_profile(
            q4,
            _cuda_host(gpu_name="NVIDIA GTX 1080 Ti", vram_gib=11, ram_gib=32, sm=(6, 1), sm_count=28),
        )
        self.assertEqual(p_old_sm["admission"], "red")
        self.assertEqual(p_old_sm["bottleneck_pool"], "none")
        self.assertEqual(p_old_sm["error_code"], "unsupported_gpu_sm")
        self.assertEqual(p_old_sm["minimum_unlock_bytes"], 0)
        self.assertEqual(set(p_old_sm["min_startup_mib"].keys()), {"vram", "ram", "uma", "commit_limit"})

        # 2b. Unsupported arch -> red + bottleneck_pool="none" + error_code="unsupported_arch" + unlock=0 (L1)
        p_bad_arch = LP.plan_linger_profile(
            {**q4, "arch": "unknown_arch", "raw_arch": "unknown_arch", "supported": False, "reason": "nope"},
            _apple_host("Apple M5 Pro", 64, 20),
        )
        self.assertEqual(p_bad_arch["admission"], "red")
        self.assertEqual(p_bad_arch["bottleneck_pool"], "none")
        self.assertEqual(p_bad_arch["error_code"], "unsupported_arch")
        self.assertEqual(p_bad_arch["minimum_unlock_bytes"], 0)

        # M2: Windows commit_min_mib when ram_experts_mib == 0 does NOT re-add cold experts or emit duplicate reduction note
        q4_16g_exp = _qwen4_model_summary(dense_gib=3.2, expert_gib=16.0, ple_gib=11.5)
        p_win_ram0 = LP.plan_linger_profile(
            q4_16g_exp,
            _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=5,
                       sm=(12, 0), sm_count=30, is_wddm=True, commit_avail_mib=8192),
        )
        self.assertEqual(p_win_ram0["strata_profile"]["ram_experts_mib"], 0)
        self.assertEqual(
            p_win_ram0["min_startup_mib"]["commit_limit"],
            p_win_ram0["min_startup_mib"]["vram"] + p_win_ram0["min_startup_mib"]["ram"],
        )
        self.assertFalse(any("reduced cold expert RAM pool to 0" in r for r in p_win_ram0["reasons"]))

        # M3: Discrete --kv-block-cache Host RAM KV mirror counted in ram_min_startup_mib -> blocks 8 GiB RAM + 128K*8 fp16!
        p_bc_oom = LP.plan_linger_profile(
            q4,
            _cuda_host(plat="linux", gpu_name="NVIDIA GeForce RTX 4060", vram_gib=8, ram_gib=8, sm=(8, 9), sm_count=24),
            overrides={"context": 131072, "batch": 8, "kv": "fp16"},
        )
        self.assertTrue(p_bc_oom["strata_profile"]["kv_block_cache"])
        self.assertGreater(p_bc_oom["memory_breakdown_mib"]["kv_ram_min_mib"], 20000.0)
        self.assertEqual(p_bc_oom["admission"], "red")
        self.assertEqual(p_bc_oom["bottleneck_pool"], "ram")

        # 3. External reserve transitions: green -> yellow -> red
        base_64 = _apple_host("Apple M5 Pro", 64, 20)
        self.assertEqual(LP.plan_linger_profile(q4, base_64)["admission"], "green")
        self.assertEqual(
            LP.plan_linger_profile(q4, {**base_64, "external_ram_reserve_mib": 32768})["admission"],
            "yellow",
        )
        self.assertEqual(
            LP.plan_linger_profile(q4, {**base_64, "external_ram_reserve_mib": 44032})["admission"],
            "red",
        )

        # 4. DGX Spark cuda_uma: low cudaMemGetInfo free (page cache) + ample MemAvailable stays green (no false red!)
        p_spark = LP.plan_linger_profile(
            q4,
            _cuda_host(gpu_name="NVIDIA GB10", vram_gib=128, ram_gib=128, sm=(12, 1), sm_count=48,
                       topology="cuda_uma", vram_avail_mib=4096, ram_avail_mib=114688),
        )
        self.assertEqual(p_spark["admission"], "green")
        self.assertTrue(p_spark["fits_now"])

        # 5. Host RAM elasticity ladder on discrete CUDA MoE: auto --ple-direct + --ram-experts-mib (None -> 5632 -> 2048 -> 0)
        q4_16g_exp = _qwen4_model_summary(dense_gib=3.2, expert_gib=16.0, ple_gib=11.5)
        for ram_gib, exp_ram_exp in ((48, None), (14, 5632), (8, 2048), (5, 0)):
            with self.subTest(tight_ram_gib=ram_gib):
                p_ram = LP.plan_linger_profile(
                    q4_16g_exp,
                    _cuda_host(plat="linux", gpu_name="NVIDIA RTX 4060", vram_gib=8, ram_gib=ram_gib,
                               sm=(8, 9), sm_count=24),
                )
                self.assertEqual(p_ram["strata_profile"]["ple_mode"], "direct")
                self.assertEqual(p_ram["strata_profile"]["ram_experts_mib"], exp_ram_exp)
                if exp_ram_exp is None:
                    self.assertNotIn("--ram-experts-mib", p_ram["strata_profile"]["args"])
                else:
                    self.assertEqual(_flag_value(p_ram["strata_profile"]["args"], "--ram-experts-mib"), str(exp_ram_exp))

        # 6. CPU-only: runnable is always yellow (never green, bottleneck_pool="none"); too small is red ("ram")
        p_cpu_ok = LP.plan_linger_profile(q4, {"platform": "linux", "backend": "cpu", "ram_total_mib": 65536})
        self.assertEqual(p_cpu_ok["admission"], "yellow")
        self.assertEqual(p_cpu_ok["bottleneck_pool"], "none")
        self.assertEqual(p_cpu_ok["offload_mode"], "cpu_only")
        self.assertEqual(p_cpu_ok["min_startup_mib"]["vram"], 0)
        self.assertEqual(p_cpu_ok["min_startup_mib"]["uma"], 0)
        self.assertGreater(p_cpu_ok["min_startup_mib"]["ram"], 0)
        self.assertEqual(p_cpu_ok["host_ram_bytes"], p_cpu_ok["memory_bytes"])
        p_cpu_red = LP.plan_linger_profile(q4, {"platform": "linux", "backend": "cpu", "ram_total_mib": 4096})
        self.assertEqual(p_cpu_red["admission"], "red")
        self.assertEqual(p_cpu_red["bottleneck_pool"], "ram")
        self.assertEqual(p_cpu_red["minimum_memory_bytes"], p_cpu_red["load_need_bytes"])

        # 7. Explicit --vram-reserve-mib override: only emitted when explicitly passed, affects discrete VRAM floor
        p_vr_def = LP.plan_linger_profile(
            q4, _cuda_host(gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=64, sm=(8, 9), sm_count=114),
        )
        self.assertIsNone(p_vr_def["strata_profile"]["vram_reserve_mib"])
        self.assertNotIn("--vram-reserve-mib", p_vr_def["strata_profile"]["args"])
        p_vr_ovr = LP.plan_linger_profile(
            q4,
            _cuda_host(gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=64, sm=(8, 9), sm_count=114),
            overrides={"vram_reserve_mib": 2048},
        )
        self.assertEqual(p_vr_ovr["strata_profile"]["vram_reserve_mib"], 2048)
        self.assertEqual(_flag_value(p_vr_ovr["strata_profile"]["args"], "--vram-reserve-mib"), "2048")
        self.assertEqual(p_vr_ovr["memory_breakdown_mib"]["vram_reserve_mib"], 2048.0)
        self.assertGreater(p_vr_ovr["min_startup_mib"]["vram"], p_vr_def["min_startup_mib"]["vram"])


class TestInvariantsValidationCliAndFlags(unittest.TestCase):
    def test_dflash2_concurrent_vs_explicit_solo_and_immutability(self):
        q4 = _qwen4_model_summary()
        host = _apple_host("Apple M5 Ultra", 256, 80)
        model_before = copy.deepcopy(q4)
        host_before = copy.deepcopy(host)
        overrides = {"dflash2": "/models/qwen4-dflash2"}
        ovr_before = copy.deepcopy(overrides)

        p1 = LP.plan_linger_profile(q4, host, mode="linger", overrides=overrides)
        p2 = LP.plan_linger_profile(q4, host, mode="linger", overrides=overrides)
        self.assertEqual(p1, p2)
        self.assertEqual(q4, model_before)
        self.assertEqual(host, host_before)
        self.assertEqual(overrides, ovr_before)

        # Concurrent DFlash2 on verified tier (M5 Ultra): keeps 8 slots, drafting="dflash2", omits --batch-mtp, no warning
        sp = p1["strata_profile"]
        self.assertEqual(sp["parallel"], 8)
        self.assertEqual(sp["drafting"], "dflash2")
        self.assertTrue(sp["dflash2_concurrent"])
        self.assertIsNone(sp["batch_mtp"])
        self.assertEqual(_flag_value(sp["args"], "--dflash2"), "/models/qwen4-dflash2")
        self.assertNotIn("--batch-mtp", sp["args"])
        self.assertFalse(any("concurrent --dflash2" in w for w in p1["warnings"]))
        self.assertEqual(p1["env"], {})

        # Concurrent DFlash2 on non-verified tier (M4 16G): still keeps parallel=2 (never forces solo), adds non-blocking warning
        p_m4_df2 = LP.plan_linger_profile(q4, _apple_host("Apple M4", 16, 10), mode="linger", overrides=overrides)
        self.assertEqual(p_m4_df2["strata_profile"]["parallel"], 2)
        self.assertFalse(p_m4_df2["strata_profile"]["dflash2_concurrent"])
        self.assertEqual(p_m4_df2["strata_profile"]["drafting"], "dflash2")
        self.assertNotIn("--batch-mtp", p_m4_df2["strata_profile"]["args"])
        self.assertTrue(any("concurrent --dflash2" in w for w in p_m4_df2["warnings"]))

        # Parsed Qwen4 WITHOUT NextN/MTP layers must NOT emit --batch-mtp auto
        q4_no_mtp = {**q4, "has_mtp": False, "mtp": False, "nextn_layers": 0, "header_parsed": True}
        p_nomtp = LP.plan_linger_profile(q4_no_mtp, host, mode="linger")
        self.assertNotIn("--batch-mtp", p_nomtp["strata_profile"]["args"])
        self.assertIsNone(p_nomtp["strata_profile"]["batch_mtp"])

        # Explicit --batch 0 or --batch 1 switches solo
        for solo_b in (0, 1):
            ps = LP.plan_linger_profile(q4, host, mode="linger", overrides={"dflash2": "/models/df2", "batch": solo_b})
            self.assertEqual(ps["strata_profile"]["parallel"], 0)
            self.assertEqual(ps["strata_profile"]["drafting"], "dflash2")
            self.assertNotIn("--batch-mtp", ps["strata_profile"]["args"])

    def test_input_validation_errors(self):
        q4 = _qwen4_model_summary()
        host = _apple_host("Apple M4", 16, 10)
        with self.assertRaises(ValueError):
            LP.plan_linger_profile(q4, host, mode="invalid-mode")
        with self.assertRaises(ValueError):
            LP.plan_linger_profile(q4, host, overrides={"effort_position": "end"})
        with self.assertRaises(ValueError):
            LP.plan_linger_profile(q4, host, overrides={"stage_mib": 128, "stage_fit": True})
        for bad_host in (
            {**host, "ram_total_mib": -1},
            {**host, "ram_total_mib": True},
            {**host, "ram_total_mib": float("nan")},
            {**host, "ram_total_mib": float("inf")},
        ):
            with self.assertRaises(ValueError):
                LP.plan_linger_profile(q4, bad_host)
        for bad_ovr in (
            {"context": 0}, {"batch": -1}, {"batch": True}, {"prompt_batch": 0},
            {"prefill_bias_max": 16}, {"vram_reserve_mib": 128}, {"vram_reserve_mib": True},
            # H3: Explicit illegal --kv combinations raise ValueError
            {"kv": "int8"},   # gemma4 only
            {"kv": "fp8"},    # inkling2 only
        ):
            with self.assertRaises(ValueError):
                LP.plan_linger_profile(q4, host, overrides=bad_ovr)

        # H3: Additional explicit --kv / --basinkv / --kv-block-cache engine.cpp alignment checks
        h_sycl = {"platform": "linux", "backend": "sycl", "topology": "discrete_gpu", "vram_total_mib": 16384, "ram_total_mib": 32768}
        h_hip = {"platform": "linux", "backend": "hip", "topology": "discrete_gpu", "vram_total_mib": 24576, "ram_total_mib": 65536}
        h_cpu = {"platform": "linux", "backend": "cpu", "topology": "cpu_only", "vram_total_mib": 0, "ram_total_mib": 65536}
        # k8v4 forbidden on SYCL and non-qwen4
        with self.assertRaises(ValueError):
            LP.plan_linger_profile(q4, h_sycl, overrides={"kv": "k8v4"})
        with self.assertRaises(ValueError):
            LP.plan_linger_profile(_muse_model_summary(), host, overrides={"kv": "k8v4"})
        with self.assertRaises(ValueError):
            LP.plan_linger_profile(_muse_model_summary(), host, overrides={"kv": "q4_0"})
        # BasinKV disallowed on SYCL / CPU -> warns and falls back without --basinkv
        for h_no_bkv in (h_sycl, h_cpu):
            p_nb = LP.plan_linger_profile(q4, h_no_bkv, overrides={"basinkv": True})
            self.assertFalse(p_nb["strata_profile"]["basinkv"])
            self.assertNotIn("--basinkv", p_nb["strata_profile"]["args"])
            self.assertTrue(any("BasinKV" in w for w in p_nb["warnings"]))
        # BasinKV on HIP omits --basinkv-pool-mib and sets basinkv_pool_mib=None
        p_hip_bkv = LP.plan_linger_profile(q4, h_hip, overrides={"basinkv": True})
        self.assertTrue(p_hip_bkv["strata_profile"]["basinkv"])
        self.assertIsNone(p_hip_bkv["strata_profile"]["basinkv_pool_mib"])
        self.assertNotIn("--basinkv-pool-mib", p_hip_bkv["strata_profile"]["args"])
        # Inkling2 BasinKV omits --basinkv-pool-mib & --basinkv-hot-quant, and disallows --dflash2
        inkling_model = {
            **q4, "arch": "inkling2_loop", "raw_arch": "inkling2_loop",
            "head_dim": 128, "v_head_dim": 128, "relative_length": 16,
            "ple_direct_supported": False, "has_ple": False, "ple_bytes": 0,
            "nvfp4_kv_supported": False, "q8_kv_supported": True, "q4_kv_supported": True,
        }
        p_ink_bkv = LP.plan_linger_profile(inkling_model, host, overrides={"basinkv": True})
        self.assertTrue(p_ink_bkv["strata_profile"]["basinkv"])
        self.assertIsNone(p_ink_bkv["strata_profile"]["basinkv_pool_mib"])
        self.assertNotIn("--basinkv-pool-mib", p_ink_bkv["strata_profile"]["args"])
        self.assertNotIn("--basinkv-hot-quant", p_ink_bkv["strata_profile"]["args"])
        p_ink_df2 = LP.plan_linger_profile(inkling_model, host, overrides={"basinkv": True, "dflash2": "/models/df2"})
        self.assertFalse(p_ink_df2["strata_profile"]["basinkv"])
        self.assertNotIn("--basinkv", p_ink_df2["strata_profile"]["args"])
        # Metal --kv-block-cache disallowed with --kv k8v4 / --kv q4_0
        p_m_k8v4 = LP.plan_linger_profile(q4, host, overrides={"kv": "k8v4"})
        self.assertFalse(p_m_k8v4["strata_profile"]["kv_block_cache"])
        self.assertNotIn("--kv-block-cache", p_m_k8v4["strata_profile"]["args"])

    def test_cli_json_write_profile_red_exit_0_and_bad_args_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            muse_path = _write_gguf_v3(
                root / "muse-Q4_K.gguf",
                {
                    "general.architecture": "muse_glimmer",
                    "muse_glimmer.block_count": 4,
                    "muse_glimmer.attention.head_count": 32,
                    "muse_glimmer.attention.head_count_kv": 4,
                    "muse_glimmer.attention.key_length": 128,
                    "muse_glimmer.attention.value_length": 128,
                    "muse_glimmer.attention.sliding_window": 4096,
                },
                [("blk.0.ffn_gate.weight", [256, 4], _GGML_Q4_K)],
            )
            host_path = root / "host.json"
            # Tiny 1 GiB VRAM -> Muse dense is still small here, force red via external_vram_reserve_mib=2048
            host_path.write_text(json.dumps(_cuda_host(vram_gib=1.0, ram_gib=16.0, sm=(8, 9), sm_count=20)), encoding="utf-8")
            profile_out = root / "out" / "strata-profile.json"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = LP.main([
                    "--model", str(muse_path),
                    "--host-json", str(host_path),
                    "--external-vram-reserve-mib", "2048",
                    "--write-profile", str(profile_out),
                    "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["schema_version"], LP.SCHEMA_VERSION)
            self.assertEqual(payload["admission"], "red")
            self.assertTrue(profile_out.is_file())
            self.assertEqual(json.loads(profile_out.read_text(encoding="utf-8")), payload)

            # Invalid CLI arguments -> exit code 2
            err = io.StringIO()
            with redirect_stderr(err):
                rc_bad = LP.main(["--model", str(muse_path), "--stage-mib", "128", "--stage-fit"])
            self.assertEqual(rc_bad, 2)

    def test_probe_host_resources_mocks_windows_linux_and_macos(self):
        # 1. Windows mock: verifies _wmi guard call + in-process GlobalMemoryStatusEx + NVIDIA card
        win_card = SE.Card(index=0, name="NVIDIA GeForce RTX 5060", vram_mib=8192, cc=120, vendor="nvidia", free_mib=7600)
        with mock.patch.object(LP._sysinfo, "block_wmi") as bwmi, \
                mock.patch.object(LP._sysinfo, "system", return_value="Windows"), \
                mock.patch.object(LP._sysinfo, "is_windows", return_value=True), \
                mock.patch.object(LP._sysinfo, "machine", return_value="AMD64"), \
                mock.patch.object(LP, "_windows_memory_status", return_value={
                    "ram_total_mib": 32768, "ram_available_mib": 24000,
                    "commit_limit_mib": 40960, "commit_available_mib": 30000,
                }), \
                mock.patch.object(LP._split_engine, "probe_nvidia_cards", return_value=[win_card]):
            h_win = LP.probe_host_resources()
        bwmi.assert_called_once()
        self.assertEqual(h_win["platform"], "windows")
        self.assertEqual(h_win["backend"], "cuda")
        self.assertEqual(h_win["topology"], "discrete_gpu")
        self.assertTrue(h_win["is_wddm"])
        self.assertEqual((h_win["sm_major"], h_win["sm_minor"]), (12, 0))
        self.assertEqual(h_win["commit_available_mib"], 30000)

        # 2. Linux DGX Spark mock
        spark_card = SE.Card(index=0, name="NVIDIA GB10", vram_mib=131072, cc=121, vendor="nvidia", free_mib=16384)
        with mock.patch.object(LP._sysinfo, "system", return_value="Linux"), \
                mock.patch.object(LP._sysinfo, "is_windows", return_value=False), \
                mock.patch.object(LP._sysinfo, "machine", return_value="aarch64"), \
                mock.patch.object(LP._cgroup_memory, "ram_bytes", return_value=(128 * GIB, 110 * GIB)), \
                mock.patch.object(LP._split_engine, "probe_nvidia_cards", return_value=[spark_card]):
            h_spark = LP.probe_host_resources()
        self.assertEqual(h_spark["topology"], "cuda_uma")
        self.assertEqual(h_spark["vram_total_mib"], 131072)
        self.assertEqual(h_spark["ram_available_mib"], 110 * 1024)

        # 3. macOS Apple Silicon mock
        with mock.patch.object(LP._sysinfo, "system", return_value="Darwin"), \
                mock.patch.object(LP._sysinfo, "is_windows", return_value=False), \
                mock.patch.object(LP._sysinfo, "machine", return_value="arm64"), \
                mock.patch.object(LP._mac_fit, "mac_info", return_value={
                    "chip": "Apple M5 Pro", "ram_gb": 64.0, "arm64": True, "perf_cores": 10,
                }), \
                mock.patch.object(LP._mac_fit, "probe_gpu_cores", return_value=20), \
                mock.patch.object(LP._tune_machine, "memory", return_value={"total_mib": 65536, "available_mib": 48000}):
            h_mac = LP.probe_host_resources()
        self.assertEqual(h_mac["backend"], "metal")
        self.assertEqual(h_mac["topology"], "apple_uma")
        self.assertEqual((h_mac["apple_gen"], h_mac["apple_tier"], h_mac["gpu_cores"]), (5, "pro", 20))
        self.assertGreater(h_mac["metal_working_set_mib"], 40000)

        # 4. M5: Linux Intel/SYCL pure sysfs probe (zero subprocesses) + synthetic_mode isolation
        with tempfile.TemporaryDirectory() as drm_td:
            c0 = Path(drm_td) / "card0" / "device"
            c0.mkdir(parents=True)
            (c0 / "vendor").write_text("0x8086\n", encoding="utf-8")
            (c0 / "lmem_total_bytes").write_text(str(16 * GIB) + "\n", encoding="utf-8")
            (c0 / "lmem_avail_bytes").write_text(str(14 * GIB) + "\n", encoding="utf-8")
            (c0 / "product_name").write_text("Intel Arc A770\n", encoding="utf-8")
            (Path(drm_td) / "card0-DP-1").mkdir()  # connector dir must be ignored
            cards = LP._probe_intel_drm_cards(drm_td)
            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["name"], "Intel Arc A770")
            self.assertEqual(cards[0]["vram_mib"], 16384)
            self.assertEqual(cards[0]["free_mib"], 14336)

            with mock.patch.object(LP._sysinfo, "system", return_value="Linux"), \
                    mock.patch.object(LP._sysinfo, "is_windows", return_value=False), \
                    mock.patch.object(LP._sysinfo, "machine", return_value="x86_64"), \
                    mock.patch.object(LP._cgroup_memory, "ram_bytes", return_value=(32 * GIB, 24 * GIB)), \
                    mock.patch.object(LP._split_engine, "probe_nvidia_cards", return_value=[]), \
                    mock.patch.object(LP._split_engine, "probe_amd_cards", return_value=[]), \
                    mock.patch.object(LP, "_probe_intel_drm_cards", return_value=cards):
                h_arc = LP.probe_host_resources()
            self.assertEqual(h_arc["backend"], "sycl")
            self.assertEqual(h_arc["topology"], "discrete_gpu")
            self.assertEqual(h_arc["vram_total_mib"], 16384)
            self.assertEqual(h_arc["vram_available_mib"], 14336)
            self.assertEqual(h_arc["gpu_name"], "Intel Arc A770")

        # M5: POLYSTRATA_TEST_CHIP alone triggers synthetic_mode without leaking host gpu_cores / ram_available_mib
        with mock.patch.object(LP._sysinfo, "system", return_value="Darwin"), \
                mock.patch.object(LP._mac_fit, "probe_gpu_cores") as mock_gc, \
                mock.patch.object(LP._tune_machine, "memory") as mock_tm:
            h_syn = LP.probe_host_resources(env={"POLYSTRATA_TEST_CHIP": "Apple M5"}, allow_test_env=True)
        mock_gc.assert_not_called()
        mock_tm.assert_not_called()
        self.assertEqual(h_syn["gpu_cores"], 0)
        self.assertIsNone(h_syn["ram_available_mib"])
        self.assertEqual(h_syn["ram_total_mib"], 16384)

    def test_all_emitted_flags_are_parsed_by_strata_poly_cpp(self):
        poly_dir = REPO_ROOT / "engine" / "src" / "poly"
        cli_sources = "\n".join(
            (poly_dir / name).read_text(encoding="utf-8")
            for name in ("main.cpp", "cli_options.cpp")
        )
        parsed = set(re.findall(r'a == "(--[a-z0-9-]+)"', cli_sources))
        self.assertIn("--ple-direct", parsed)
        self.assertIn("--kv-block-cache", parsed)

        models = (_qwen4_model_summary(), _muse_model_summary())
        hosts = (
            _apple_host("Apple M4", 16, 10),
            _apple_host("Apple M5", 16, 8),
            _apple_host("Apple M3", 24, 10),
            _apple_host("Apple M5 Pro", 64, 20),
            _apple_host("Apple M5 Ultra", 256, 80),
            _cuda_host(plat="windows", gpu_name="NVIDIA GeForce RTX 5060", vram_gib=8, ram_gib=32, sm=(12, 0), is_wddm=True),
            _cuda_host(plat="linux", gpu_name="NVIDIA GeForce RTX 4090 D", vram_gib=24, ram_gib=12, sm=(8, 9), sm_count=114),
            _cuda_host(plat="linux", gpu_name="NVIDIA RTX PRO 6000", vram_gib=96, ram_gib=128, sm=(12, 0), sm_count=188),
            _cuda_host(plat="linux", gpu_name="NVIDIA GB10", vram_gib=128, ram_gib=128, sm=(12, 1), topology="cuda_uma"),
            {"platform": "linux", "backend": "hip", "topology": "discrete_gpu", "vram_total_mib": 24576, "ram_total_mib": 65536},
            {"platform": "linux", "backend": "sycl", "topology": "discrete_gpu", "vram_total_mib": 16384, "ram_total_mib": 32768},
            {"platform": "linux", "backend": "cpu", "topology": "cpu_only", "vram_total_mib": 0, "ram_total_mib": 65536},
        )
        override_sets = (
            {},
            {"force_fast": True, "cache_dir": "/tmp/c", "prefix_dir": "/tmp/p", "pin_dir": "/tmp/pin"},
            {"basinkv": True, "trace": True, "expert_profile": "/tmp/ep.txt"},
            {"dflash2": "/tmp/df2", "draft_vocab": True, "draft_vocab_file": "/tmp/dv.bin"},
            {"kv_whole": True, "window": 4, "stage_mib": 192, "no_stage_fit": True, "moe_agg": True, "vram_reserve_mib": 1024},
        )

        emitted: set[str] = set()
        for m in models:
            for h in hosts:
                for mode in LP.VALID_MODES:
                    for ovr in override_sets:
                        plan = LP.plan_linger_profile(m, h, mode=mode, overrides=ovr)
                        self.assertIn(plan["bottleneck_pool"], LP.VALID_BOTTLENECK_POOLS)
                        self.assertEqual(set(plan["min_startup_mib"].keys()), {"vram", "ram", "uma", "commit_limit"})
                        emitted.update(tok for tok in plan["strata_profile"]["args"] if tok.startswith("--"))

        self.assertEqual(sorted(emitted - parsed), [])


if __name__ == "__main__":
    unittest.main()
