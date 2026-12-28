#!/usr/bin/env python3
"""GPU-free, torch-free unit tests for terminal/tools/nvfp4_poly_pack.py and terminal/setup.py's
explicit Blackwell (sm_120+) --family qwen4-nvfp4 opt-in integration.

    python3 -m unittest -v terminal.tools.test_nvfp4_poly_pack
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

TERM_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _p in (str(TERM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nvfp4_local_pack as LP  # noqa: E402
import nvfp4_poly_pack as PP  # noqa: E402
import setup  # noqa: E402
from strata_gguf import GGMLQuantizationType as Q, GGUFReader  # noqa: E402
from strata_quants import dequantize  # noqa: E402
from strata_tokenizer import Tokenizer  # noqa: E402


# -------------------------------------------------------------------------------------- synthetic safetensors helpers
def _write_safetensors_shard(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a valid safetensors file: tensors maps name -> (st_dtype, shape, raw_bytes)."""
    hdr: dict[str, object] = {}
    payload = bytearray()
    off = 0
    for name, (dt, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        payload += raw
        off += len(raw)
    hj = json.dumps(hdr).encode("utf-8")
    hj += b" " * ((-len(hj)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + payload)


def _bf16_entry(arr_f32: np.ndarray) -> tuple[str, list[int], bytes]:
    bits = LP.f32_to_bf16_bits(arr_f32.astype(np.float32))
    return ("BF16", list(arr_f32.shape), np.ascontiguousarray(bits, dtype="<u2").tobytes())


def _f32_entry(arr_f32: np.ndarray) -> tuple[str, list[int], bytes]:
    a = np.ascontiguousarray(arr_f32, dtype="<f4")
    return ("F32", list(a.shape), a.tobytes())


def _i64_entry(vals: list[int]) -> tuple[str, list[int], bytes]:
    a = np.array(vals, dtype="<i8")
    return ("I64", list(a.shape), a.tobytes())


def _make_nvfp4_pair(
    rng: np.random.Generator, rows: int, cols: int
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Generate valid random ModelOpt NVFP4 (weight_u8, scale_u8, scale2) with sign=0 and no NaN."""
    assert cols % 64 == 0
    w_u8 = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    # Valid non-negative finite E4M3FN bytes: 0x01..0x7E (non-zero, no sign bit, no NaN 0x7F)
    sc_u8 = rng.integers(0x18, 0x50, size=(rows, cols // 16), dtype=np.uint8)
    s2 = np.float32(rng.uniform(5e-5, 5e-3))
    return w_u8, sc_u8, s2


def _write_synthetic_tokenizer(folder: Path, vocab_size: int) -> dict[str, int]:
    """Write a complete pure-Python tiktoken.model + tokenizer_config.json (256 bytes + BPE merges + specials)."""
    lines: list[str] = []
    # Ranks 0..255: all 256 raw single bytes
    for b in range(256):
        lines.append(f"{base64.b64encode(bytes([b])).decode('ascii')} {b}")
    # Multi-byte BPE tokens reachable by binary merges, plus 1 UTF-8 Chinese word and 1 emoji
    extra_tokens: list[bytes] = [
        b"He",
        b"ll",
        b"lo",
        b"Hel",
        b"Hello",
        b" w",
        b"or",
        b"ld",
        b" wor",
        b" world",
        "你".encode("utf-8")[:2],
        "你".encode("utf-8"),
        "好".encode("utf-8")[:2],
        "好".encode("utf-8"),
        "你好".encode("utf-8"),
        "🚀".encode("utf-8")[:2],
        "🚀".encode("utf-8")[2:],
        "🚀".encode("utf-8"),
    ]
    rank = 256
    for tok in extra_tokens:
        lines.append(f"{base64.b64encode(tok).decode('ascii')} {rank}")
        rank += 1
    (folder / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Control tokens near the end of vocab
    pad_id = vocab_size - 8
    im_start_id = vocab_size - 7
    im_end_id = vocab_size - 6
    think_s = vocab_size - 5
    think_e = vocab_size - 4
    added = {
        str(pad_id): {"content": "<|endoftext|>", "special": True},
        str(im_start_id): {"content": "<|im_start|>", "special": True},
        str(im_end_id): {"content": "<|im_end|>", "special": True},
        str(think_s): {"content": "<think>", "special": True},
        str(think_e): {"content": "</think>", "special": True},
    }
    tok_cfg = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "added_tokens_decoder": added,
        "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
    }
    (folder / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")
    return {"pad_id": pad_id, "im_start_id": im_start_id, "im_end_id": im_end_id}


def build_synthetic_qwen4_checkpoint(
    folder: Path,
    *,
    seed: int = 1234,
    use_language_model_prefix: bool = True,
    use_csf_scales: bool = False,
    include_mtp: bool = True,
    mtp_fused: bool = True,
    mtp_nvfp4_unfused: bool = False,
    include_ple_shards: bool = True,
) -> dict[str, object]:
    """Build a complete tiny 2-layer Qwen4 ModelOpt NVFP4 HF Safetensors checkpoint (GDN + QSA/PLE + MTP)."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)

    # Compact valid Qwen4 geometry for fast GPU-free end-to-end tests
    n_layers = 2
    n_experts = 4
    n_exp_used = 2
    n_embd = 64
    moe_ff = 64
    shexp_ff = 64
    nk, nv, hk, hv = 2, 4, 16, 16
    d_inner = nv * hv
    conv_dim = 2 * nk * hk + d_inner
    conv_k = 4
    n_heads, n_kv_heads, head_dim = 2, 2, 32
    idx_heads, idx_dim, idx_budget, idx_ratio = 2, 16, 8, 4
    hc, hc_lr = 2, 16
    hc_dim = hc * n_embd
    vocab_size = 320

    ple_ngram = 3
    ple_heads_per_ngram = 1  # (3 - 1) * 1 = 2 heads -> ple_row_dim = 64 / 2 = 32 (divisible by Q8_0/Q4_0 block 32)
    ple_conv_k = 4
    ple_row_dim = n_embd // ((ple_ngram - 1) * ple_heads_per_ngram)
    ple_rows_per_shard = 32
    ple_n_shards = 2
    # 45-bit multipliers (exceed float32's 24-bit mantissa to catch any accidental float32 cast!)
    ple_multipliers = [24123456789011, 17987654321013, 31415926535897]
    ple_offsets = [0, 32]
    ple_vocab_sizes = [32, 32]

    tok_ids = _write_synthetic_tokenizer(folder, vocab_size)

    tc = {
        "model_type": "qwen4exp_text",
        "num_hidden_layers": n_layers,
        "hidden_size": n_embd,
        "vocab_size": vocab_size,
        "num_experts": n_experts,
        "num_experts_per_tok": n_exp_used,
        "moe_intermediate_size": moe_ff,
        "shared_expert_intermediate_size": shexp_ff,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 32768,
        "hc_count": hc,
        "hc_lowrank": hc_lr,
        "indexer_n_heads": idx_heads,
        "indexer_head_dim": idx_dim,
        "indexer_budget": idx_budget,
        "indexer_compress_ratio": idx_ratio,
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "linear_key_head_dim": hk,
        "linear_value_head_dim": hv,
        "linear_conv_kernel_dim": conv_k,
        "layer_types": ["linear_attention", "full_attention"],
        "full_attention_interval": 2,
        "rope_parameters": {
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.5,  # rope_dim = 16 -> 8 pairs; mrope_section [3, 3, 2]
            "mrope_section": [3, 3, 2],
        },
        "ple_layer_ids": [2],  # 1-based -> layer 1 (0-based)
        "ngram_size": ple_ngram,
        "heads_per_ngram": ple_heads_per_ngram,
        "ple_conv_kernel_size": ple_conv_k,
        "split_ngram_parts": ple_n_shards if include_ple_shards else 0,
        "eos_token_id": [tok_ids["pad_id"], tok_ids["im_end_id"]],
        "image_token_id": tok_ids["pad_id"],
        "tie_word_embeddings": False,
    }
    root_cfg = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": tc,
    }
    (folder / "config.json").write_text(json.dumps(root_cfg, indent=2), encoding="utf-8")

    pfx = "model.language_model." if use_language_model_prefix else "model."
    shard_main: dict[str, tuple[str, list[int], bytes]] = {}
    shard_exps: dict[str, tuple[str, list[int], bytes]] = {}
    shard_ple: dict[str, tuple[str, list[int], bytes]] = {}

    def rand_bf16(shape: tuple[int, ...], scale: float = 0.25) -> tuple[str, list[int], bytes]:
        return _bf16_entry((rng.standard_normal(shape) * scale).astype(np.float32))

    # Top-level tensors
    shard_main[pfx + "embed_tokens.weight"] = rand_bf16((vocab_size, n_embd))
    shard_main["lm_head.weight"] = rand_bf16((vocab_size, n_embd))
    shard_main[pfx + "hyper_connection_mixer.hc_norm.weight"] = rand_bf16((hc_dim,), 0.1)
    shard_main[pfx + "hyper_connection_mixer.input_mix_weight_down.weight"] = rand_bf16((hc_lr, hc_dim))
    shard_main[pfx + "hyper_connection_mixer.input_mix_weight_up.weight"] = rand_bf16((hc_dim, hc_lr))

    def add_hc(dst: dict, sp: str) -> None:
        dst[sp + "hc_norm.weight"] = rand_bf16((hc_dim,), 0.1)
        dst[sp + "input_mix_weight_down.weight"] = rand_bf16((hc_lr, hc_dim))
        dst[sp + "block_inject_weight.weight"] = rand_bf16((hc, hc_dim))
        dst[sp + "input_mix_weight_up.weight"] = rand_bf16((hc_dim, hc_lr))

    for il in range(n_layers):
        lp = f"{pfx}layers.{il}."
        add_hc(shard_main, lp + "attn_hyper_connection.")
        add_hc(shard_main, lp + "mlp_hyper_connection.")

        if il == 0:
            # GDN layer
            la = lp + "linear_attn."
            shard_main[la + "A_log"] = _f32_entry(rng.uniform(-2.0, 0.5, size=(nv,)).astype(np.float32))
            shard_main[la + "dt_bias"] = _f32_entry(rng.uniform(-0.5, 0.5, size=(nv,)).astype(np.float32))
            # Give distinct values to detect any accidental +1.0f on ssm_norm
            shard_main[la + "norm.weight"] = _f32_entry(np.linspace(0.2, 1.7, hv, dtype=np.float32))
            shard_main[la + "conv1d.weight"] = _f32_entry(rng.standard_normal((conv_dim, 1, conv_k)).astype(np.float32) * 0.2)
            shard_main[la + "in_proj_qkv.weight"] = rand_bf16((conv_dim, n_embd))
            shard_main[la + "in_proj_z.weight"] = rand_bf16((d_inner, n_embd))
            shard_main[la + "in_proj_b.weight"] = rand_bf16((nv, n_embd))
            shard_main[la + "in_proj_a.weight"] = rand_bf16((nv, n_embd))
            shard_main[la + "out_proj.weight"] = rand_bf16((n_embd, d_inner))
        else:
            # Full attention + QSA indexer + PLE layer
            sa = lp + "self_attn."
            shard_main[sa + "q_proj.weight"] = rand_bf16((2 * n_heads * head_dim, n_embd))
            shard_main[sa + "k_proj.weight"] = rand_bf16((n_kv_heads * head_dim, n_embd))
            shard_main[sa + "v_proj.weight"] = rand_bf16((n_kv_heads * head_dim, n_embd))
            shard_main[sa + "o_proj.weight"] = rand_bf16((n_embd, n_heads * head_dim))
            shard_main[sa + "q_norm.weight"] = rand_bf16((head_dim,), 0.1)
            shard_main[sa + "k_norm.weight"] = rand_bf16((head_dim,), 0.1)
            shard_main[sa + "indexer.index_qk_proj.weight"] = rand_bf16(((idx_heads + 1) * idx_dim, n_embd))
            shard_main[sa + "indexer.q_layernorm.weight"] = rand_bf16((idx_dim,), 0.1)
            shard_main[sa + "indexer.k_layernorm.weight"] = rand_bf16((idx_dim,), 0.1)

            # PLE layer 1 projections + exact 64-bit hash constants
            shard_main[lp + "ple.norm_key.weight"] = rand_bf16((hc_dim,), 0.1)
            shard_main[lp + "ple.norm_query.weight"] = rand_bf16((hc_dim,), 0.1)
            shard_main[lp + "ple.norm_conv.weight"] = rand_bf16((hc_dim,), 0.1)
            shard_main[lp + "ple.conv1d.weight"] = _f32_entry(rng.standard_normal((hc_dim, 1, ple_conv_k)).astype(np.float32) * 0.2)
            shard_main[lp + "ple.key_proj.weight"] = rand_bf16((hc_dim, n_embd))
            shard_main[lp + "ple.value_proj.weight"] = rand_bf16((n_embd, n_embd))
            shard_main[lp + "ple.ple_embedding.layer_multipliers"] = _i64_entry(ple_multipliers)
            shard_main[lp + "ple.ple_embedding.ngram_heads_offsets"] = _i64_entry(ple_offsets)
            shard_main[lp + "ple.ple_embedding.ngram_heads_vocab_sizes"] = _i64_entry(ple_vocab_sizes)

            if include_ple_shards:
                # Shared FP8 scale (BF16 scalar) + 2 FP8 E4M3FN shards
                shard_ple[lp + "ple.ple_embedding.ngram_embedding.weight_scale"] = _bf16_entry(np.array([0.002], dtype=np.float32))
                for s_idx in range(ple_n_shards):
                    # Valid finite FP8 E4M3FN bytes (avoid NaN 0x7F / 0xFF)
                    mag = rng.integers(0x10, 0x60, size=(ple_rows_per_shard, ple_row_dim), dtype=np.uint8)
                    sgn = (rng.integers(0, 2, size=(ple_rows_per_shard, ple_row_dim), dtype=np.uint8) << np.uint8(7))
                    fp8 = (mag | sgn).astype(np.uint8)
                    shard_ple[lp + f"ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"] = (
                        "F8_E4M3",
                        [ple_rows_per_shard, ple_row_dim],
                        fp8.tobytes(),
                    )

        # Router + shared expert
        shard_main[lp + "mlp.gate.weight"] = rand_bf16((n_experts, n_embd))
        shard_main[lp + "mlp.shared_expert_gate.weight"] = rand_bf16((1, n_embd))
        shard_main[lp + "mlp.shared_expert.gate_proj.weight"] = rand_bf16((shexp_ff, n_embd))
        shard_main[lp + "mlp.shared_expert.up_proj.weight"] = rand_bf16((shexp_ff, n_embd))
        shard_main[lp + "mlp.shared_expert.down_proj.weight"] = rand_bf16((n_embd, shexp_ff))

        # Trunk routed experts: ModelOpt NVFP4
        for e in range(n_experts):
            for proj, rows, cols in (
                ("gate_proj", moe_ff, n_embd),
                ("up_proj", moe_ff, n_embd),
                ("down_proj", n_embd, moe_ff),
            ):
                eb = f"{lp}mlp.experts.{e}.{proj}."
                w_u8, sc_u8, s2 = _make_nvfp4_pair(rng, rows, cols)
                shard_exps[eb + "weight"] = ("U8", list(w_u8.shape), w_u8.tobytes())
                if use_csf_scales:
                    fixed, exc = LP.csf_encode(sc_u8)
                    shard_exps[eb + "weight_scale" + LP.CSF_FIXED] = ("U8", list(fixed.shape), fixed.tobytes())
                    shard_exps[eb + "weight_scale" + LP.CSF_EXC] = ("U32", list(exc.shape), exc.astype("<u4").tobytes())
                else:
                    shard_exps[eb + "weight_scale"] = ("F8_E4M3", list(sc_u8.shape), sc_u8.tobytes())
                shard_exps[eb + "weight_scale_2"] = ("F32", [], struct.pack("<f", float(s2)))

    # Native MTP head
    if include_mtp:
        mp = "mtp."
        ml = mp + "layers.0."
        shard_main[mp + "fc_embedding.weight"] = rand_bf16((n_embd, n_embd))
        shard_main[mp + "fc_hidden.weight"] = rand_bf16((n_embd, n_embd))
        shard_main[mp + "pre_fc_norm_embedding.weight"] = rand_bf16((n_embd,), 0.1)
        shard_main[mp + "pre_fc_norm_hidden.weight"] = rand_bf16((hc_dim,), 0.1)
        shard_main[mp + "hyper_connection_mixer.hc_norm.weight"] = rand_bf16((hc_dim,), 0.1)
        shard_main[mp + "hyper_connection_mixer.input_mix_weight_down.weight"] = rand_bf16((hc_lr, hc_dim))
        shard_main[mp + "hyper_connection_mixer.input_mix_weight_up.weight"] = rand_bf16((hc_dim, hc_lr))
        add_hc(shard_main, ml + "attn_hyper_connection.")
        add_hc(shard_main, ml + "mlp_hyper_connection.")
        sa = ml + "self_attn."
        shard_main[sa + "q_proj.weight"] = rand_bf16((2 * n_heads * head_dim, n_embd))
        shard_main[sa + "k_proj.weight"] = rand_bf16((n_kv_heads * head_dim, n_embd))
        shard_main[sa + "v_proj.weight"] = rand_bf16((n_kv_heads * head_dim, n_embd))
        shard_main[sa + "o_proj.weight"] = rand_bf16((n_embd, n_heads * head_dim))
        shard_main[sa + "q_norm.weight"] = rand_bf16((head_dim,), 0.1)
        shard_main[sa + "k_norm.weight"] = rand_bf16((head_dim,), 0.1)
        shard_main[sa + "indexer.index_qk_proj.weight"] = rand_bf16(((idx_heads + 1) * idx_dim, n_embd))
        shard_main[sa + "indexer.q_layernorm.weight"] = rand_bf16((idx_dim,), 0.1)
        shard_main[sa + "indexer.k_layernorm.weight"] = rand_bf16((idx_dim,), 0.1)
        shard_main[ml + "mlp.gate.weight"] = rand_bf16((n_experts, n_embd))
        shard_main[ml + "mlp.shared_expert_gate.weight"] = rand_bf16((1, n_embd))
        shard_main[ml + "mlp.shared_expert.gate_proj.weight"] = rand_bf16((shexp_ff, n_embd))
        shard_main[ml + "mlp.shared_expert.up_proj.weight"] = rand_bf16((shexp_ff, n_embd))
        shard_main[ml + "mlp.shared_expert.down_proj.weight"] = rand_bf16((n_embd, shexp_ff))

        if mtp_fused:
            shard_main[ml + "mlp.experts.gate_up_proj"] = rand_bf16((n_experts, 2 * moe_ff, n_embd))
            shard_main[ml + "mlp.experts.down_proj"] = rand_bf16((n_experts, n_embd, moe_ff))
        else:
            for e in range(n_experts):
                for proj, rows, cols in (
                    ("gate_proj", moe_ff, n_embd),
                    ("up_proj", moe_ff, n_embd),
                    ("down_proj", n_embd, moe_ff),
                ):
                    eb = f"{ml}mlp.experts.{e}.{proj}."
                    if mtp_nvfp4_unfused:
                        w_u8, sc_u8, s2 = _make_nvfp4_pair(rng, rows, cols)
                        shard_exps[eb + "weight"] = ("U8", list(w_u8.shape), w_u8.tobytes())
                        shard_exps[eb + "weight_scale"] = ("F8_E4M3", list(sc_u8.shape), sc_u8.tobytes())
                        shard_exps[eb + "weight_scale_2"] = ("F32", [], struct.pack("<f", float(s2)))
                    else:
                        shard_main[eb + "weight"] = rand_bf16((rows, cols))

    # Write 3 safetensors shards + index.json
    weight_map: dict[str, str] = {}
    shard_blobs = [
        ("model-00001-of-00003.safetensors", shard_main),
        ("model-00002-of-00003.safetensors", shard_exps),
    ]
    if shard_ple:
        shard_blobs.append(("model-00003-of-00003.safetensors", shard_ple))
    for fn, tensors in shard_blobs:
        _write_safetensors_shard(folder / fn, tensors)
        for k in tensors:
            weight_map[k] = fn
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    return {
        "tok_ids": tok_ids,
        "ple_multipliers": ple_multipliers,
        "ple_offsets": ple_offsets,
        "ple_vocab_sizes": ple_vocab_sizes,
    }


def _run_quiet(fn, *args, **kwargs):
    buf = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = fn(*args, **kwargs)
    return rc, buf.getvalue(), err.getvalue()


# -------------------------------------------------------------------------------------- 1. NVFP4 repack & fail-closed
class TestNvfp4RepackAndFailClosed(unittest.TestCase):
    def test_hand_verified_bit_layout_and_dequant_parity(self):
        # 1 row of 64 values: codes 0..15 repeated 4 times; scales [0x38, 0x39, 0x3A, 0x3B] (all >= 0, finite)
        codes = (np.arange(64) % 16).astype(np.uint8)
        w_u8 = (codes[0::2] | (codes[1::2] << np.uint8(4))).reshape(1, 32)
        sc_u8 = np.array([[0x38, 0x39, 0x3A, 0x3B]], dtype=np.uint8)
        s2 = np.float32(0.00125)

        packed = PP.repack_modelopt_nvfp4(w_u8, sc_u8, "hand_test")
        self.assertEqual(packed.shape, (1, 36))
        self.assertEqual(packed[0, :4].tolist(), [0x38, 0x39, 0x3A, 0x3B])
        # Within each 16-elem sub-block: elem j in low nibble, elem j+8 in high nibble
        sub0 = packed[0, 4:12]
        self.assertEqual([int(b & 0x0F) for b in sub0], list(range(8)))
        self.assertEqual([int(b >> 4) for b in sub0], list(range(8, 16)))

        ref = LP.nvfp4_dequant(w_u8, sc_u8, float(s2))
        got = dequantize(packed, Q.NVFP4).astype(np.float32) * s2
        self.assertEqual(float(np.abs(ref - got).max()), 0.0)
        self.assertTrue(
            np.array_equal((ref + np.float32(0)).view(np.uint32), (got + np.float32(0)).view(np.uint32))
        )

    def test_random_matrices_bit_exact_and_csf_roundtrip(self):
        rng = np.random.default_rng(42)
        for rows, cols in ((16, 64), (32, 128), (64, 256)):
            with self.subTest(rows=rows, cols=cols):
                w_u8, sc_u8, s2 = _make_nvfp4_pair(rng, rows, cols)
                # Plain repack
                packed = PP.repack_modelopt_nvfp4(w_u8, sc_u8, f"rand_{rows}x{cols}")
                ref = LP.nvfp4_dequant(w_u8, sc_u8, float(s2))
                got = dequantize(packed, Q.NVFP4).reshape(rows, cols).astype(np.float32) * s2
                self.assertEqual(float(np.abs(ref - got).max()), 0.0)
                self.assertTrue(
                    np.array_equal((ref + np.float32(0)).view(np.uint32), (got + np.float32(0)).view(np.uint32))
                )
                # CSF encode -> decode -> repack
                fixed, exc = LP.csf_encode(sc_u8)
                decoded = LP.csf_decode(fixed, exc)
                self.assertTrue(np.array_equal(decoded, sc_u8))
                packed_csf = PP.repack_modelopt_nvfp4(w_u8, decoded, f"csf_{rows}x{cols}")
                self.assertTrue(np.array_equal(packed_csf, packed))

    def test_fail_closed_on_sign_bit_nan_bad_k_and_bad_scale2(self):
        w = np.zeros((4, 32), dtype=np.uint8)
        sc = np.full((4, 4), 0x38, dtype=np.uint8)

        # Sign bit set (0x80 / 0xB8) must raise ValueError naming tensor
        sc_neg = sc.copy()
        sc_neg[1, 2] = 0xB8
        with self.assertRaisesRegex(ValueError, "neg_scale.*sign_bit_set=1"):
            PP.repack_modelopt_nvfp4(w, sc_neg, "neg_scale")

        # NaN byte 0x7F must raise ValueError naming tensor
        sc_nan = sc.copy()
        sc_nan[0, 3] = 0x7F
        with self.assertRaisesRegex(ValueError, "nan_scale.*nan=1"):
            PP.repack_modelopt_nvfp4(w, sc_nan, "nan_scale")

        # Non-multiple of 64 K (K=32 -> half_k=16) must raise ValueError
        with self.assertRaisesRegex(ValueError, "multiple of 64"):
            PP.repack_modelopt_nvfp4(np.zeros((4, 16), dtype=np.uint8), np.full((4, 2), 0x38, dtype=np.uint8), "bad_k")

        # Invalid weight_scale_2 (0.0, negative, NaN, inf) in StreamingCheckpoint.read_f32_scalar
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            tensors = {
                "s_zero": ("F32", [], struct.pack("<f", 0.0)),
                "s_neg": ("F32", [], struct.pack("<f", -0.5)),
                "s_nan": ("F32", [], struct.pack("<f", float("nan"))),
                "s_inf": ("F32", [], struct.pack("<f", float("inf"))),
                "s_ok_bf16": _bf16_entry(np.array([0.25], dtype=np.float32)),
            }
            _write_safetensors_shard(p / "model.safetensors", tensors)
            with PP.StreamingCheckpoint(p) as ck:
                for bad_key in ("s_zero", "s_neg", "s_nan", "s_inf"):
                    with self.assertRaises(ValueError, msg=bad_key):
                        ck.read_f32_scalar(bad_key)
                self.assertAlmostEqual(ck.read_f32_scalar("s_ok_bf16"), 0.25, places=6)

    def test_out_of_order_bpe_rank_emits_exact_two_part_merge(self):
        # Component "人力" has HIGHER rank (310) than the combined token "人力资源" (300).
        # _bpe_split_for_merge must stop at len(parts)==2 without imposing a max_rank ceiling,
        # matching official Qwen4 UD-Q4_K_XL merges 100%.
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
            # Build UTF-8 byte components so every prefix/pair is reachable by binary merges
            c_ren = "人".encode("utf-8")
            c_li = "力".encode("utf-8")
            c_zi = "资".encode("utf-8")
            c_yuan = "源".encode("utf-8")
            entries = [
                (c_ren[:2], 256),
                (c_ren, 257),
                (c_li[:2], 258),
                (c_li, 259),
                (c_zi[:2], 260),
                (c_zi, 261),
                (c_yuan[:2], 262),
                (c_yuan, 263),
                (c_zi + c_yuan, 290),             # "资源" lower rank than combined
                (c_ren + c_li + c_zi + c_yuan, 300),  # "人力资源" combined token
                (c_ren + c_li, 310),              # "人力" HIGHER rank than combined!
            ]
            for raw, rank in entries:
                lines.append(f"{base64.b64encode(raw).decode('ascii')} {rank}")
            (folder / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (folder / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<|im_end|>", "added_tokens_decoder": {"315": {"content": "<|im_end|>", "special": True}}}),
                encoding="utf-8",
            )

            mergeable = {bytes([b]): b for b in range(256)}
            for raw, rank in entries:
                mergeable[raw] = rank
            parts = PP._bpe_split_for_merge(mergeable, c_ren + c_li + c_zi + c_yuan)
            self.assertEqual(parts, [c_ren + c_li, c_zi + c_yuan])

            kvs = dict((k, v) for k, v, _, _ in PP.build_tokenizer_kvs(folder, {"vocab_size": 320}, {}))
            want_merge = f"{PP._bytes_to_bpe_str(c_ren + c_li)} {PP._bytes_to_bpe_str(c_zi + c_yuan)}"
            self.assertIn(want_merge, kvs["tokenizer.ggml.merges"])


# -------------------------------------------------------------------------------------- 2. End-to-end convert & verify
class TestSyntheticQwen4EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ckpt = self.root / "qwen4_tiny_nvfp4"
        self.meta = build_synthetic_qwen4_checkpoint(self.ckpt, seed=2026)

    def tearDown(self):
        self.tmp.cleanup()

    def test_inspect_json_and_human(self):
        rc, out_json, _ = _run_quiet(PP.main, ["inspect", "--model", str(self.ckpt), "--json"])
        self.assertEqual(rc, 0)
        info = json.loads(out_json)
        self.assertEqual(info["architecture"], "qwen4exp")
        self.assertEqual(info["num_hidden_layers"], 2)
        self.assertEqual(info["num_experts"], 4)
        self.assertEqual(info["nvfp4_trunk_expert_projections"], 2 * 4 * 3)
        self.assertTrue(info["has_mtp"])
        self.assertTrue(info["has_ple_config"])
        self.assertEqual(info["ple_shard_count"], 2)
        self.assertEqual(info["ple_total_rows"], 64)
        self.assertGreater(info["estimated_shard1_bytes_q8_0"], 0)
        self.assertGreater(info["estimated_shard2_bytes_ple"], 0)

        rc2, out_h, _ = _run_quiet(PP.main, ["inspect", "--model", str(self.ckpt)])
        self.assertEqual(rc2, 0)
        self.assertIn("qwen4exp", out_h)
        self.assertIn("24 / 24", out_h)

    def test_two_shard_convert_verify_all_invariants_and_tokenizer_roundtrip(self):
        out_base = self.root / "out" / "tiny-qwen4.gguf"
        rc, out, err = _run_quiet(
            PP.main,
            [
                "convert",
                "--model", str(self.ckpt),
                "--outfile", str(out_base),
                "--ple-mode", "q8_0",
                "--chunk-rows", "64",
                "--verify",
                "--all-experts",
            ],
        )
        self.assertEqual(rc, 0, out + err)
        self.assertIn("nvfp4_max_abs_err=0.000e+00", out)
        self.assertIn("RESULT: PASS", out)

        shard1 = out_base.parent / "tiny-qwen4-00001-of-00002.gguf"
        shard2 = out_base.parent / "tiny-qwen4-00002-of-00002.gguf"
        manifest = Path(str(shard1) + ".manifest.json")
        self.assertTrue(shard1.is_file())
        self.assertTrue(shard2.is_file())
        self.assertTrue(manifest.is_file())

        # Check split.* metadata on both shards
        rd1 = GGUFReader(str(shard1))
        rd2 = GGUFReader(str(shard2))
        self.assertEqual(rd1.fields["split.no"].contents(), 0)
        self.assertEqual(rd1.fields["split.count"].contents(), 2)
        self.assertEqual(rd2.fields["split.no"].contents(), 1)
        self.assertEqual(rd2.fields["split.count"].contents(), 2)
        total_t = len(rd1.tensors) + len(rd2.tensors)
        self.assertEqual(rd1.fields["split.tensors.count"].contents(), total_t)
        self.assertEqual(rd2.fields["split.tensors.count"].contents(), total_t)
        self.assertEqual([t.name for t in rd2.tensors], ["per_layer_token_embd.weight"])
        self.assertEqual(rd2.tensors[0].tensor_type, Q.Q8_0)

        # Exact 45-bit UINT64 PLE hash constants preserved without float rounding
        self.assertEqual(rd1.fields["qwen4exp.ple.layer_multipliers"].contents(), self.meta["ple_multipliers"])
        self.assertEqual(rd1.fields["qwen4exp.ple.head_offsets"].contents(), self.meta["ple_offsets"])
        self.assertEqual(rd1.fields["qwen4exp.ple.head_vocab_sizes"].contents(), self.meta["ple_vocab_sizes"])
        self.assertEqual(rd1.fields["qwen4exp.block_count"].contents(), 3)
        self.assertEqual(rd1.fields["qwen4exp.nextn_predict_layers"].contents(), 1)

        # Verify raw ssm_norm (no +1) vs +1 norms, GDN [b, a] order, fused down_inject, indexer BF16 split, MTP eh_proj
        T1 = {t.name: t for t in rd1.tensors}
        with PP.StreamingCheckpoint(self.ckpt) as ck:
            # ssm_norm MUST NOT have +1.0f added
            src_ssm_norm = ck.read_bf16_as_f32("model.language_model.layers.0.linear_attn.norm.weight")
            got_ssm_norm = np.asarray(T1["blk.0.ssm_norm.weight"].data, dtype=np.float32)
            self.assertTrue(np.allclose(got_ssm_norm, src_ssm_norm, atol=1e-6))
            self.assertGreater(float(np.abs(got_ssm_norm - (src_ssm_norm + 1.0)).min()), 0.5)

            # hc_attn_norm MUST have +1.0f added
            src_hc_norm = ck.read_bf16_as_f32("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
            got_hc_norm = np.asarray(T1["blk.0.hc_attn_norm.weight"].data, dtype=np.float32)
            self.assertTrue(np.allclose(got_hc_norm, src_hc_norm + 1.0, atol=1e-6))

            # ssm_beta_alpha is [b, a] order with V-head reorder
            b_re = PP._reorder_v_heads(ck.read_bf16_as_f32("model.language_model.layers.0.linear_attn.in_proj_b.weight"), 0, 2, 2, 1)
            a_re = PP._reorder_v_heads(ck.read_bf16_as_f32("model.language_model.layers.0.linear_attn.in_proj_a.weight"), 0, 2, 2, 1)
            got_ba = dequantize(np.ascontiguousarray(T1["blk.0.ssm_beta_alpha.weight"].data), T1["blk.0.ssm_beta_alpha.weight"].tensor_type)
            self.assertGreater(PP._cosine(np.concatenate([b_re, a_re], axis=0), got_ba), 0.999)

            # Indexer Q/K split is BF16
            self.assertEqual(T1["blk.1.indexer.q_proj.weight"].tensor_type, Q.BF16)
            self.assertEqual(T1["blk.1.indexer.k_proj.weight"].tensor_type, Q.BF16)
            self.assertEqual(T1["blk.1.ple_key.weight"].tensor_type, Q.BF16)
            self.assertEqual(T1["blk.1.ple_value.weight"].tensor_type, Q.BF16)

            # MTP blk.2 experts are NOT NVFP4
            for role in ("gate", "up", "down"):
                self.assertNotEqual(T1[f"blk.2.ffn_{role}_exps.weight"].tensor_type, Q.NVFP4)

        # Tokenizer round-trip (ASCII + UTF-8 Chinese + emoji + special control tokens)
        tok = Tokenizer.from_gguf(shard1)
        self.assertEqual(tok.pre, "qwen4")
        for sample in ("Hello world!", "你好世界 🚀", "<|im_start|>user\nHello world!<|im_end|>"):
            ids = tok.encode(sample, parse_special=True)
            self.assertTrue(ids)
            self.assertEqual(tok.decode(ids), sample)
        self.assertEqual(tok.encode("<|im_end|>", parse_special=True), [self.meta["tok_ids"]["im_end_id"]])

    def test_single_file_ple_none_and_external_ple_gguf_reuse(self):
        # First produce a valid shard-2 PLE GGUF
        two_shard = self.root / "two" / "m.gguf"
        rc0, out0, err0 = _run_quiet(PP.main, ["convert", "--model", str(self.ckpt), "--outfile", str(two_shard), "--ple-mode", "q8_0"])
        self.assertEqual(rc0, 0, out0 + err0)
        ple_shard = two_shard.parent / "m-00002-of-00002.gguf"

        # Now convert single-file with --ple-gguf reuse
        single = self.root / "single" / "m-nvfp4.gguf"
        rc1, out1, err1 = _run_quiet(
            PP.main,
            [
                "convert",
                "--model", str(self.ckpt),
                "--outfile", str(single),
                "--ple-mode", "none",
                "--ple-gguf", str(ple_shard),
                "--verify",
            ],
        )
        self.assertEqual(rc1, 0, out1 + err1)
        self.assertTrue(single.is_file())
        rd = GGUFReader(str(single))
        self.assertNotIn("split.no", rd.fields)
        self.assertNotIn("split.count", rd.fields)
        self.assertNotIn("per_layer_token_embd.weight", {t.name for t in rd.tensors})
        self.assertIn("ple_worst_cos=", out1)

        # Invalid --ple-gguf (wrong dimensions) must fail upfront before writing output
        bad_ple = self.root / "bad_ple.gguf"
        w = PP.StreamingGGUFWriter(bad_ple)
        w.add_string("general.architecture", "qwen4exp")
        w.add_tensor_spec("per_layer_token_embd.weight", (32, 16), Q.Q8_0)  # wrong row count (16 != 64)
        w.open()
        w.write_tensor("per_layer_token_embd.weight", bytes(16 * 34))
        w.finish()

        bad_out = self.root / "single" / "should_not_exist.gguf"
        with self.assertRaisesRegex(ValueError, "rows 16 != expected 64"):
            PP.main(["convert", "--model", str(self.ckpt), "--outfile", str(bad_out), "--ple-gguf", str(bad_ple)])
        self.assertFalse(bad_out.exists())

        # --ple-gguf with forbidden types Q.I8 or Q.NVFP4 must be rejected in BOTH convert and verify
        for bad_qtype, bad_label, extra_bytes in (
            (Q.I8, "I8", 64 * 32),
            (Q.NVFP4, "NVFP4", 64 * 36),  # shape (64, 64) for NVFP4 to satisfy K%64==0
        ):
            with self.subTest(bad_ple_type=bad_label):
                bad_t_ple = self.root / f"bad_ple_{bad_label.lower()}.gguf"
                w = PP.StreamingGGUFWriter(bad_t_ple)
                w.add_string("general.architecture", "qwen4exp")
                dims = (64, 64) if bad_qtype == Q.NVFP4 else (32, 64)
                w.add_tensor_spec("per_layer_token_embd.weight", dims, bad_qtype)
                w.open()
                w.write_tensor("per_layer_token_embd.weight", bytes(extra_bytes))
                w.finish()
                with self.assertRaisesRegex(ValueError, bad_label):
                    PP.main(["convert", "--model", str(self.ckpt), "--outfile", str(bad_out), "--ple-gguf", str(bad_t_ple)])
                self.assertFalse(bad_out.exists())
                rc_v, _, err_v = _run_quiet(
                    PP.main, ["verify", "--model", str(self.ckpt), "--gguf", str(single), "--ple-gguf", str(bad_t_ple)]
                )
                self.assertNotEqual(rc_v, 0)
                self.assertIn(bad_label, err_v)

    def test_dense_bf16_no_mtp_dry_run_tmp_dir_template_and_disk_check(self):
        # 1. --dry-run writes zero files
        dry_out = self.root / "dry" / "m.gguf"
        rc, out, err = _run_quiet(PP.main, ["convert", "--model", str(self.ckpt), "--outfile", str(dry_out), "--dry-run"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("dry-run", out)
        self.assertFalse(dry_out.parent.exists())

        # 2. Low free disk space fails cleanly before writing
        low_out = self.root / "low" / "m.gguf"
        fake_du = shutil._ntuple_diskusage(1024, 1024, 64)
        with mock.patch.object(shutil, "disk_usage", return_value=fake_du):
            with self.assertRaises(OSError) as ctx:
                PP.main(["convert", "--model", str(self.ckpt), "--outfile", str(low_out)])
        self.assertIn("not enough free disk space", str(ctx.exception))
        self.assertFalse(low_out.exists())

        # 2b. Cross-FS --tmp-dir disk check requires peak s1 + s2 (not just max(s1, s2))
        cross_out = self.root / "cross_out" / "m.gguf"
        cross_tmp = self.root / "cross_tmp"
        cross_out.parent.mkdir(parents=True, exist_ok=True)
        cross_tmp.mkdir(parents=True, exist_ok=True)
        # Measure exact planned shard1 and shard2 sizes from dry-run output
        rc_d, out_d, _ = _run_quiet(
            PP.main, ["convert", "--model", str(self.ckpt), "--outfile", str(cross_out), "--ple-mode", "bf16", "--dry-run"]
        )
        self.assertEqual(rc_d, 0)
        import re as _re
        sizes_found = [int(m.replace(",", "")) for m in _re.findall(r"([0-9,]+) B\)", out_d)]
        self.assertEqual(len(sizes_found), 2, out_d)
        s1_sz, s2_sz = sizes_found
        # Set tmp_dir free space strictly between max(s1,s2)+margin and (s1+s2)+margin
        mid_free = max(s1_sz, s2_sz) + PP._DISK_MARGIN_BYTES + max(1, min(s1_sz, s2_sz) // 2)
        self.assertLess(mid_free, s1_sz + s2_sz + PP._DISK_MARGIN_BYTES)

        real_stat = os.stat
        tmp_resolved = cross_tmp.resolve()

        def fake_stat(p, *args, **kwargs):
            st = real_stat(p, *args, **kwargs)
            fake_dev = 999999 if Path(p).resolve() == tmp_resolved else 111111
            return mock.Mock(st_dev=fake_dev, st_size=st.st_size, st_mode=st.st_mode)

        def fake_du_cross(p):
            if Path(p).resolve() == tmp_resolved:
                return shutil._ntuple_diskusage(1 << 40, 0, mid_free)
            return shutil._ntuple_diskusage(1 << 40, 0, 1 << 39)

        with mock.patch.object(os, "stat", side_effect=fake_stat), mock.patch.object(shutil, "disk_usage", side_effect=fake_du_cross):
            with self.assertRaises(OSError) as ctx_cross:
                PP.main([
                    "convert", "--model", str(self.ckpt), "--outfile", str(cross_out),
                    "--ple-mode", "bf16", "--tmp-dir", str(cross_tmp),
                ])
        self.assertIn("not enough free disk space in --tmp-dir", str(ctx_cross.exception))
        self.assertFalse(cross_out.exists())

        # 3. --dense-dtype bf16 --no-mtp --single-file --tmp-dir
        tmp_stage = self.root / "staging"
        bf16_out = self.root / "bf16" / "m-bf16.gguf"
        rc, out, err = _run_quiet(
            PP.main,
            [
                "convert",
                "--model", str(self.ckpt),
                "--outfile", str(bf16_out),
                "--dense-dtype", "bf16",
                "--no-mtp",
                "--ple-mode", "bf16",
                "--single-file",
                "--tmp-dir", str(tmp_stage),
                "--verify",
            ],
        )
        self.assertEqual(rc, 0, out + err)
        self.assertTrue(bf16_out.is_file())
        self.assertEqual(list(tmp_stage.glob("*.part")), [])  # zero leftover .part files
        rd = GGUFReader(str(bf16_out))
        T = {t.name: t for t in rd.tensors}
        self.assertEqual(rd.fields["qwen4exp.block_count"].contents(), 2)
        self.assertNotIn("qwen4exp.nextn_predict_layers", rd.fields)
        self.assertFalse(any(n.startswith("blk.2.") for n in T))
        self.assertEqual(T["token_embd.weight"].tensor_type, Q.BF16)
        self.assertEqual(T["blk.0.attn_qkv_gate.weight"].tensor_type, Q.BF16)
        self.assertEqual(T["blk.1.attn_q.weight"].tensor_type, Q.BF16)
        self.assertEqual(T["per_layer_token_embd.weight"].tensor_type, Q.BF16)

        # 4. --template-gguf copies tokenizer.* verbatim
        tmpl_out = self.root / "tmpl" / "m-tmpl.gguf"
        rc, out, err = _run_quiet(
            PP.main,
            [
                "convert",
                "--model", str(self.ckpt),
                "--outfile", str(tmpl_out),
                "--ple-mode", "none",
                "--no-mtp",
                "--template-gguf", str(bf16_out),
                "--verify",
            ],
        )
        self.assertEqual(rc, 0, out + err)
        rd_t = GGUFReader(str(tmpl_out))
        self.assertEqual(rd_t.fields["tokenizer.ggml.tokens"].contents(), rd.fields["tokenizer.ggml.tokens"].contents())
        self.assertEqual(rd_t.fields["tokenizer.ggml.merges"].contents(), rd.fields["tokenizer.ggml.merges"].contents())

    def test_csf_scales_model_prefix_and_unfused_nvfp4_mtp(self):
        ckpt2 = self.root / "qwen4_csf_unfused"
        build_synthetic_qwen4_checkpoint(
            ckpt2,
            seed=99,
            use_language_model_prefix=False,
            use_csf_scales=True,
            include_mtp=True,
            mtp_fused=False,
            mtp_nvfp4_unfused=True,
            include_ple_shards=False,
        )
        out_path = self.root / "csf_out" / "m.gguf"
        rc, out, err = _run_quiet(
            PP.main,
            ["convert", "--model", str(ckpt2), "--outfile", str(out_path), "--mtp-dtype", "q4_0", "--verify", "--all-experts"],
        )
        self.assertEqual(rc, 0, out + err)
        rd = GGUFReader(str(out_path))
        T = {t.name: t for t in rd.tensors}
        # Trunk experts are NVFP4; unfused NVFP4 MTP experts were dequantized to Q4_0 (never type 40)
        self.assertEqual(T["blk.0.ffn_gate_exps.weight"].tensor_type, Q.NVFP4)
        self.assertEqual(T["blk.2.ffn_gate_exps.weight"].tensor_type, Q.Q4_0)

    def test_unfused_nvfp4_mtp_sign_or_nan_scale_and_fp8_ple_nan_fail_closed(self):
        # 1. Unfused NVFP4 MTP with sign-bit (0xB8) or NaN (0x7F) scale byte must fail closed
        for bad_byte, err_pat in ((0xB8, "sign_bit_set=1"), (0x7F, "nan=1")):
            with self.subTest(bad_mtp_scale=hex(bad_byte)):
                bad_ckpt = self.root / f"bad_mtp_{bad_byte:02x}"
                build_synthetic_qwen4_checkpoint(
                    bad_ckpt, seed=101, include_mtp=True, mtp_fused=False, mtp_nvfp4_unfused=True, include_ple_shards=False
                )
                # Patch 1 scale byte inside mtp.layers.0.mlp.experts.0.gate_proj.weight_scale in shard 2
                idx = json.loads((bad_ckpt / "model.safetensors.index.json").read_text(encoding="utf-8"))
                tname = "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale"
                sfile = bad_ckpt / idx["weight_map"][tname]
                raw = bytearray(sfile.read_bytes())
                hlen = struct.unpack_from("<Q", raw, 0)[0]
                hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
                off0 = 8 + hlen + hdr[tname]["data_offsets"][0]
                raw[off0] = bad_byte
                sfile.write_bytes(raw)

                out_p = self.root / f"bad_mtp_out_{bad_byte:02x}.gguf"
                with self.assertRaisesRegex(ValueError, err_pat):
                    PP.main(["convert", "--model", str(bad_ckpt), "--outfile", str(out_p)])
                self.assertFalse(out_p.exists())

        # 2. FP8 E4M3FN PLE shard containing NaN (0x7F or 0xFF) must fail closed during conversion
        for bad_fp8 in (0x7F, 0xFF):
            with self.subTest(bad_ple_fp8=hex(bad_fp8)):
                bad_ple_ckpt = self.root / f"bad_ple_fp8_{bad_fp8:02x}"
                build_synthetic_qwen4_checkpoint(bad_ple_ckpt, seed=102, include_ple_shards=True)
                idx = json.loads((bad_ple_ckpt / "model.safetensors.index.json").read_text(encoding="utf-8"))
                tname = next(k for k in idx["weight_map"] if k.endswith(".ngram_embedding.shard_0.weight"))
                sfile = bad_ple_ckpt / idx["weight_map"][tname]
                raw = bytearray(sfile.read_bytes())
                hlen = struct.unpack_from("<Q", raw, 0)[0]
                hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
                off0 = 8 + hlen + hdr[tname]["data_offsets"][0]
                raw[off0 + 3] = bad_fp8
                sfile.write_bytes(raw)

                out_p = self.root / f"bad_ple_out_{bad_fp8:02x}.gguf"
                with self.assertRaisesRegex(ValueError, "FP8 E4M3FN NaN"):
                    PP.main(["convert", "--model", str(bad_ple_ckpt), "--outfile", str(out_p), "--ple-mode", "q8_0"])
                self.assertFalse(out_p.exists())

    def test_tokenizer_json_pure_python_fallback_roundtrip(self):
        # Build a synthetic checkpoint with tokenizer.json ONLY (no tiktoken.model)
        tj_ckpt = self.root / "qwen4_tokenizer_json_only"
        meta = build_synthetic_qwen4_checkpoint(tj_ckpt, seed=303, include_ple_shards=False)
        # Convert tiktoken.model into HuggingFace tokenizer.json and delete tiktoken.model
        tk_kvs = dict((k, v) for k, v, _, _ in PP.build_tokenizer_kvs(tj_ckpt, {"vocab_size": 320}, {}))
        toks = tk_kvs["tokenizer.ggml.tokens"]
        ttypes = tk_kvs["tokenizer.ggml.token_type"]
        merges_str = tk_kvs["tokenizer.ggml.merges"]
        vocab_map = {toks[i]: i for i in range(len(toks)) if ttypes[i] == 1}
        added_tokens = [
            {"id": i, "content": toks[i], "special": True}
            for i in range(len(toks))
            if ttypes[i] == 3
        ]
        # Verify HuggingFace non-special added control tokens ("special": false) such as
        # <think> and <tool_call> are still emitted as CONTROL (type 3) so parse_special=True matches them.
        think_id = next(x["id"] for x in added_tokens if x["content"] == "<think>")
        for x in added_tokens:
            if x["content"] == "<think>":
                x["special"] = False
        tool_call_id = 319
        added_tokens.append({"id": tool_call_id, "content": "<tool_call>", "special": False})
        tok_cfg_p = tj_ckpt / "tokenizer_config.json"
        tok_cfg = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
        tok_cfg["added_tokens_decoder"][str(think_id)]["special"] = False
        tok_cfg["added_tokens_decoder"][str(tool_call_id)] = {"content": "<tool_call>", "special": False}
        tok_cfg_p.write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")

        # Mix string and 2-element list merge formats to verify both are accepted
        mixed_merges = [m.split(" ") if idx % 2 == 0 else m for idx, m in enumerate(merges_str)]
        (tj_ckpt / "tokenizer.json").write_text(
            json.dumps({
                "version": "1.0",
                "added_tokens": added_tokens,
                "model": {"type": "BPE", "vocab": vocab_map, "merges": mixed_merges},
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (tj_ckpt / "tiktoken.model").unlink()

        out_p = self.root / "tj_out" / "m.gguf"
        rc, out, err = _run_quiet(PP.main, ["convert", "--model", str(tj_ckpt), "--outfile", str(out_p), "--verify"])
        self.assertEqual(rc, 0, out + err)

        tok = Tokenizer.from_gguf(out_p)
        self.assertEqual(tok.pre, "qwen4")
        for sample in ("Hello world!", "你好 🚀", "<|im_start|>assistant\n你好 world!<|im_end|>"):
            ids = tok.encode(sample, parse_special=True)
            self.assertTrue(ids)
            self.assertEqual(tok.decode(ids), sample)
        self.assertEqual(tok.encode("<|im_end|>", parse_special=True), [meta["tok_ids"]["im_end_id"]])
        self.assertEqual(tok.encode("<think>", parse_special=True), [think_id])
        self.assertGreater(len(tok.encode("<think>", parse_special=False)), 1)
        self.assertEqual(tok.encode("<tool_call>", parse_special=True), [tool_call_id])
        self.assertGreater(len(tok.encode("<tool_call>", parse_special=False)), 1)

    def test_ple_eos_token_id_resolves_endoftext_regardless_of_list_order(self):
        # eos_token_id = [im_end_id, pad_id]: <|endoftext|> (pad_id) is second, matching HF Qwen4 list ordering
        rev_ckpt = self.root / "qwen4_eos_list_rev"
        meta = build_synthetic_qwen4_checkpoint(rev_ckpt, seed=404, include_ple_shards=True)
        cfg_p = rev_ckpt / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["text_config"]["eos_token_id"] = [meta["tok_ids"]["im_end_id"], meta["tok_ids"]["pad_id"]]
        cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        out_p = self.root / "eos_rev_out" / "m.gguf"
        rc, out, err = _run_quiet(
            PP.main, ["convert", "--model", str(rev_ckpt), "--outfile", str(out_p), "--ple-mode", "none", "--verify"]
        )
        self.assertEqual(rc, 0, out + err)
        rd = GGUFReader(str(out_p))
        self.assertEqual(rd.fields["qwen4exp.ple.eos_token_id"].contents(), meta["tok_ids"]["pad_id"])

    def test_negative_verifier_catches_nibble_scale_and_policy_corruptions(self):
        base = self.root / "neg" / "m.gguf"
        rc, out, err = _run_quiet(
            PP.main, ["convert", "--model", str(self.ckpt), "--outfile", str(base), "--ple-mode", "none"]
        )
        self.assertEqual(rc, 0, out + err)

        rd = GGUFReader(str(base))
        T = {t.name: t for t in rd.tensors}

        # 1. Corrupt 1 NVFP4 nibble in blk.0.ffn_gate_exps.weight
        bad_nib = self.root / "neg" / "bad_nib.gguf"
        blob = bytearray(base.read_bytes())
        wt = T["blk.0.ffn_gate_exps.weight"]
        blob[wt.data_offset + 5] ^= 0x01  # flip 1 bit inside first block's qs byte
        bad_nib.write_bytes(blob)
        rc_nib, out_nib, err_nib = _run_quiet(
            PP.main, ["verify", "--model", str(self.ckpt), "--gguf", str(bad_nib), "--all-experts"]
        )
        self.assertNotEqual(rc_nib, 0)
        self.assertIn("NVFP4 bitwise mismatch", err_nib)

        # 2. Corrupt 1 .scale float in blk.1.ffn_down_exps.scale
        bad_sc = self.root / "neg" / "bad_sc.gguf"
        blob = bytearray(base.read_bytes())
        st = T["blk.1.ffn_down_exps.scale"]
        orig_val = struct.unpack_from("<f", blob, st.data_offset + 4)[0]
        struct.pack_into("<f", blob, st.data_offset + 4, orig_val * 1.05)
        bad_sc.write_bytes(blob)
        rc_sc, out_sc, err_sc = _run_quiet(
            PP.main, ["verify", "--model", str(self.ckpt), "--gguf", str(bad_sc)]
        )
        self.assertNotEqual(rc_sc, 0)
        self.assertIn("scale bitwise mismatch", err_sc)

        # 3. Change a dense tensor's type ID in GGUF tensor info header to NVFP4 (40) -> policy violation
        # Use a tensor whose dims are divisible by 64 so GGUFReader parses it cleanly as NVFP4!
        # Wait: blk.0.ffn_gate_shexp.weight is [64, 64] (Q8_0 = 64*2*34 = 4352 B vs NVFP4 = 64*36 = 2304 B <= 4352 B -> valid slice!)
        bad_pol = self.root / "neg" / "bad_pol.gguf"
        blob = bytearray(base.read_bytes())
        dt = T["blk.0.ffn_gate_shexp.weight"]
        info_pos = dt.field.offset
        name_len = struct.unpack_from("<Q", blob, info_pos)[0]
        ndims_pos = info_pos + 8 + name_len
        ndims = struct.unpack_from("<I", blob, ndims_pos)[0]
        type_pos = ndims_pos + 4 + 8 * ndims
        self.assertEqual(struct.unpack_from("<I", blob, type_pos)[0], int(Q.Q8_0))
        struct.pack_into("<I", blob, type_pos, int(Q.NVFP4))
        bad_pol.write_bytes(blob)
        rc_pol, out_pol, err_pol = _run_quiet(
            PP.main, ["verify", "--model", str(self.ckpt), "--gguf", str(bad_pol)]
        )
        self.assertNotEqual(rc_pol, 0)
        self.assertIn("policy redline violated", err_pol)


# -------------------------------------------------------------------------------------- 3. setup.py Blackwell opt-in
class TestSetupQwen4Nvfp4BlackwellOptIn(unittest.TestCase):
    def test_hardware_gate_accepts_only_nvidia_blackwell_sm120_plus(self):
        # Accepted Blackwell cards
        for card in (
            {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 32.0, "arch": 120},
            {"index": 0, "name": "NVIDIA RTX PRO 6000 Blackwell", "vram_gb": 96.0, "arch": "120"},
            {"index": 0, "name": "NVIDIA GB10", "vram_gb": 128.0, "arch": 121},
            {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "sm_120a"},
            {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "12.0"},
        ):
            with self.subTest(ok=card):
                self.assertIsNone(setup.qwen4_nvfp4_hardware_error(card, False, platform="linux"))

        # Multi-GPU all Blackwell accepted
        all_bw = [
            {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": 120},
            {"index": 1, "name": "GB10", "vram_gb": 128.0, "arch": 121},
        ]
        self.assertIsNone(
            setup.qwen4_nvfp4_hardware_error(all_bw[0], False, multi=[0, 1], platform="linux", all_gpus=all_bw)
        )

        # Rejected hardware must clearly name the reason and recommend UD-Q4_K_XL and IQ3_XXS
        rejects = [
            ("macOS", None, False, None, "darwin", None),
            ("AMD HIP", {"index": 0, "name": "Radeon RX 9070 XT", "vram_gb": 16.0, "arch": "gfx1201"}, True, None, "linux", None),
            ("sm_75", {"index": 0, "name": "RTX 2080 Ti", "vram_gb": 11.0, "arch": 75}, False, None, "linux", None),
            ("sm_86", {"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "arch": 86}, False, None, "linux", None),
            ("sm_89", {"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch": 89}, False, None, "linux", None),
            ("sm_90", {"index": 0, "name": "H100", "vram_gb": 80.0, "arch": 90}, False, None, "linux", None),
            ("no GPU", None, False, None, "linux", None),
            (
                "mixed sm_120 + sm_89",
                {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": 120},
                False,
                [0, 1],
                "linux",
                [
                    {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": 120},
                    {"index": 1, "name": "RTX 4090", "vram_gb": 24.0, "arch": 89},
                ],
            ),
            (
                "multi missing GPU from pool (fail-closed)",
                {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": 120},
                False,
                [0, 1],
                "linux",
                [{"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": 120}],
            ),
        ]
        for label, gpu, hip, multi, plat, all_g in rejects:
            with self.subTest(reject=label):
                err = setup.qwen4_nvfp4_hardware_error(gpu, hip, multi=multi, platform=plat, all_gpus=all_g)
                self.assertIsNotNone(err)
                assert err is not None
                self.assertIn("UD-Q4_K_XL", err)
                self.assertIn("IQ3_XXS", err)

    def test_existing_qwen4_and_catalogs_unchanged(self):
        self.assertNotIn("qwen4-nvfp4", setup.FAMILIES)
        self.assertNotIn("qwen4-nvfp4", setup.OWN_PATH_FAMILIES)
        self.assertNotIn("qwen4-nvfp4", setup.HY4_FAMILIES)
        self.assertNotIn("qwen4-nvfp4", setup.QWEN4_FAMILIES)
        self.assertIn("qwen4-nvfp4", setup.POLY_NVFP4_FAMILIES)

        fam = setup.QWEN4_FAMILIES["qwen4"]
        self.assertEqual(setup.qwen4_recommended_size(fam, 16.0), "UD-IQ2_XS")
        self.assertEqual(setup.qwen4_recommended_size(fam, 24.0), "UD-Q3_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 32.0), "UD-Q4_K_XL")

    def test_inspect_nvfp4_checkpoint_runs_pure_stdlib_without_numpy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Indexed multi-shard checkpoint (with 2 PLE shards)
            indexed = root / "indexed_ckpt"
            build_synthetic_qwen4_checkpoint(indexed, seed=505, include_ple_shards=True)
            # 2. Single-file unindexed checkpoint (no model.safetensors.index.json, 1 PLE shard in header)
            single = root / "single_ckpt"
            single.mkdir()
            (single / "config.json").write_text(
                json.dumps({"text_config": {"ple_layer_ids": [2]}}), encoding="utf-8"
            )
            _write_safetensors_shard(
                single / "model.safetensors",
                {
                    "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": ("F8_E4M3", [4, 8], bytes(32)),
                    "model.embed_tokens.weight": ("BF16", [4, 8], bytes(64)),
                },
            )
            # Block both numpy and nvfp4_poly_pack imports to prove pre-pip_install safety
            with mock.patch.dict(sys.modules, {"numpy": None, "nvfp4_poly_pack": None}):
                info_idx = setup._inspect_nvfp4_checkpoint(indexed)
                info_one = setup._inspect_nvfp4_checkpoint(single)
            self.assertEqual(info_idx, {"has_ple_config": True, "ple_shard_count": 2})
            self.assertEqual(info_one, {"has_ple_config": True, "ple_shard_count": 1})

    def _run_setup_main(
        self,
        tmp_root: Path,
        argv: list[str],
        *,
        platform: str = "linux",
        nv_gpus: list[dict] | None = None,
        amd_list: list[dict] | None = None,
        ram_gb: float = 64.0,
    ) -> tuple[int, str]:
        data_dir = tmp_root / "data"
        eng_dir = tmp_root / setup.ENGINE_POLY_DIR
        eng_dir.mkdir(parents=True, exist_ok=True)
        (eng_dir / setup.POLY_EXE).write_bytes(b"poly")
        (eng_dir / "BUILD.json").write_text(json.dumps({"archs": [120], "source": "local"}), encoding="utf-8")
        # Stage shipped expert profile into tmp_root/data
        shipped_dir = tmp_root / "data"
        shipped_dir.mkdir(parents=True, exist_ok=True)
        prof_name = setup.QWEN4_FAMILIES["qwen4"]["profile"]
        (shipped_dir / prof_name).write_bytes((TERM_DIR / "data" / prof_name).read_bytes())

        nv = list(nv_gpus) if nv_gpus is not None else []
        amd = list(amd_list) if amd_list is not None else []
        out = io.StringIO()
        code = 0

        def fake_gpu_info(idx=None):
            if idx is not None:
                for g in nv:
                    if g["index"] == idx:
                        return dict(g)
            return dict(nv[0])

        patches = [
            mock.patch.object(setup.sys, "platform", platform),
            mock.patch.object(setup.sys, "argv", ["setup.py", *argv]),
            mock.patch.object(setup, "ROOT", tmp_root),
            mock.patch.object(setup, "WIN", False),
            mock.patch.object(setup, "CONTROL", False),
            mock.patch.object(setup, "gpus", lambda: [dict(g) for g in nv]),
            mock.patch.object(setup, "gpu_info", fake_gpu_info),
            mock.patch.object(setup, "amd_gpus", lambda *a, **k: [dict(g) for g in amd]),
            mock.patch.object(setup, "ram_gb", lambda: ram_gb),
            mock.patch.object(setup, "cpu_info", lambda: ("Test CPU", True, False)),
            mock.patch.object(setup, "is_arm64", lambda: False),
            mock.patch.object(setup, "pcie_link", lambda *a, **k: None),
            mock.patch.object(setup, "page_file_gb", lambda: None),
            mock.patch.object(setup, "pip_install", lambda *a, **k: None),
            mock.patch.object(setup, "get_llama_cpp", lambda: None),
            mock.patch.object(setup, "get_poly_prebuilt", lambda *a, **k: None),
            mock.patch.object(setup, "build_engine_poly", lambda *a, **k: eng_dir),
            mock.patch.object(setup, "engine_lib_dirs", lambda *a, **k: []),
            mock.patch.object(setup, "data_folder_for", lambda *a, **k: (data_dir, [])),
            mock.patch.object(setup, "installed_configs", lambda: []),
            mock.patch.object(setup, "move_over_old_layout", lambda: None),
            mock.patch.object(setup, "mac_setup", side_effect=AssertionError("mac_setup must not run for qwen4-nvfp4")),
        ]
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    code = setup.main()
                except SystemExit as ex:
                    code = ex.code if isinstance(ex.code, int) else 1
        return code, out.getvalue()

    def test_setup_main_rejects_non_blackwell_macos_and_amd_without_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. macOS
            code, out = self._run_setup_main(root, ["--family", "qwen4-nvfp4", "--yes", "--no-start"], platform="darwin")
            self.assertNotEqual(code, 0)
            self.assertIn("macOS", out)
            self.assertIn("UD-Q4_K_XL", out)

            # 2. RTX 4090 (sm_89)
            rtx4090 = [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "arch": "89", "driver": "580.65", "count": 1}]
            code, out = self._run_setup_main(
                root, ["--family", "qwen4-nvfp4", "--yes", "--no-start"], platform="linux", nv_gpus=rtx4090
            )
            self.assertNotEqual(code, 0)
            self.assertIn("sm_89", out)
            self.assertIn("UD-Q4_K_XL", out)

            # 3. AMD HIP (both with AMD GPU and with no AMD GPU present)
            rx9070 = [{"index": 0, "name": "Radeon RX 9070 XT", "vram_gb": 16.0, "arch": "gfx1201"}]
            for amd_cards in (rx9070, []):
                code, out = self._run_setup_main(
                    root,
                    ["--family", "qwen4-nvfp4", "--backend", "hip", "--yes", "--no-start"],
                    platform="linux",
                    nv_gpus=[],
                    amd_list=amd_cards,
                )
                self.assertNotEqual(code, 0)
                self.assertIn("AMD HIP", out)
                self.assertIn("IQ3_XXS", out)

            # 4. Intel Arc SYCL via setup.main()
            code, out = self._run_setup_main(
                root,
                ["--family", "qwen4-nvfp4", "--backend", "sycl", "--yes", "--no-start"],
                platform="linux",
                nv_gpus=[],
            )
            self.assertNotEqual(code, 0)
            self.assertIn("Intel Arc", out)
            self.assertIn("UD-Q4_K_XL", out)

            # 5. --check --family qwen4-nvfp4 fails on sm_89 (consistent with install)
            code, out = self._run_setup_main(
                root,
                ["--family", "qwen4-nvfp4", "--check"],
                platform="linux",
                nv_gpus=rtx4090,
            )
            self.assertNotEqual(code, 0)
            self.assertIn("sm_89", out)
            self.assertIn("UD-Q4_K_XL", out)

    def test_setup_main_blackwell_end_to_end_and_ple_gguf_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "tiny-qwen4-modelopt"
            build_synthetic_qwen4_checkpoint(ckpt, seed=777)

            rtx5090 = [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 32.0, "arch": "120", "driver": "580.65", "count": 1}]

            # 1. Self-contained 2-shard conversion via setup.main()
            code, out = self._run_setup_main(
                root,
                ["--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt), "--yes", "--no-start"],
                platform="linux",
                nv_gpus=rtx5090,
            )
            self.assertEqual(code, 0, out[-2500:])
            cfg_path = root / "strata-qwen4-nvfp4-tiny-qwen4-modelopt.json"
            self.assertTrue(cfg_path.is_file(), out[-2500:])
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["arch"], "qwen4exp")
            self.assertEqual(cfg["env"]["STRATA_POLY_CUDA_MOE_NVFP4"], "1")
            self.assertTrue(Path(cfg["tokenizer"], "vocab.json").is_file())
            model_arg = Path(cfg["args"][cfg["args"].index("--model") + 1])
            self.assertTrue(model_arg.is_file())
            self.assertTrue(model_arg.name.endswith("-00001-of-00002.gguf"))
            ple_shard2 = model_arg.with_name(model_arg.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
            self.assertTrue(ple_shard2.is_file())
            self.assertNotIn("--ple-gguf", cfg["args"])

            # Round-trip via choices_from_config() recovers safetensors_dir and NVFP4 flags
            ch = setup.choices_from_config(cfg_path)
            self.assertEqual(ch["family"], "qwen4-nvfp4")
            self.assertEqual(ch["model"], "NVFP4")
            self.assertEqual(ch["context"], 32768)
            self.assertEqual(ch["safetensors_dir"], str(ckpt.resolve()))
            self.assertEqual(ch["nvfp4_dense_dtype"], "q8_0")
            self.assertEqual(ch["nvfp4_ple_mode"], "q8_0")

            # 2. Idempotent re-run skips conversion via .verify.done
            with mock.patch.object(setup, "run", side_effect=AssertionError("should not re-run convert/tokenizer")):
                code2, out2 = self._run_setup_main(
                    root,
                    ["--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt), "--yes", "--no-start"],
                    platform="linux",
                    nv_gpus=rtx5090,
                )
            self.assertEqual(code2, 0, out2[-2500:])
            self.assertIn("already converted and verified", out2)

            # 2b. .verify.done invalidation on flag change (--nvfp4-dense-dtype bf16) triggers re-convert + tokenizer refresh
            ran_cmds: list[list[str]] = []
            real_run = setup.run

            def spy_run(cmd, *args, **kwargs):
                ran_cmds.append([str(x) for x in cmd])
                return real_run(cmd, *args, **kwargs)

            with mock.patch.object(setup, "run", side_effect=spy_run):
                code_bf, out_bf = self._run_setup_main(
                    root,
                    [
                        "--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt),
                        "--nvfp4-dense-dtype", "bf16", "--yes", "--no-start",
                    ],
                    platform="linux",
                    nv_gpus=rtx5090,
                )
            self.assertEqual(code_bf, 0, out_bf[-2500:])
            self.assertTrue(any("nvfp4_poly_pack.py" in " ".join(c) for c in ran_cmds), ran_cmds)
            self.assertTrue(any("strata_tokenizer.py" in " ".join(c) for c in ran_cmds), ran_cmds)

            # 2c. .verify.done invalidation on missing shard 2 triggers re-convert + tokenizer refresh
            ran_cmds.clear()
            ple_shard2.unlink()
            with mock.patch.object(setup, "run", side_effect=spy_run):
                code_s2, out_s2 = self._run_setup_main(
                    root,
                    [
                        "--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt),
                        "--nvfp4-dense-dtype", "bf16", "--yes", "--no-start",
                    ],
                    platform="linux",
                    nv_gpus=rtx5090,
                )
            self.assertEqual(code_s2, 0, out_s2[-2500:])
            self.assertTrue(ple_shard2.is_file())
            self.assertTrue(any("nvfp4_poly_pack.py" in " ".join(c) for c in ran_cmds), ran_cmds)
            self.assertTrue(any("strata_tokenizer.py" in " ".join(c) for c in ran_cmds), ran_cmds)

            # 2d. .verify.done invalidation when source config.json changes triggers re-convert + tokenizer refresh
            ran_cmds.clear()
            cfg_json_p = ckpt / "config.json"
            cfg_json_p.write_text(cfg_json_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with mock.patch.object(setup, "run", side_effect=spy_run):
                code_src, out_src = self._run_setup_main(
                    root,
                    [
                        "--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt),
                        "--nvfp4-dense-dtype", "bf16", "--yes", "--no-start",
                    ],
                    platform="linux",
                    nv_gpus=rtx5090,
                )
            self.assertEqual(code_src, 0, out_src[-2500:])
            self.assertTrue(any("nvfp4_poly_pack.py" in " ".join(c) for c in ran_cmds), ran_cmds)
            self.assertTrue(any("strata_tokenizer.py" in " ".join(c) for c in ran_cmds), ran_cmds)

            # 2d2. .verify.done invalidation when tokenizer_config.json changes in place triggers re-convert + tokenizer refresh
            ran_cmds.clear()
            tok_cfg_p = ckpt / "tokenizer_config.json"
            tok_cfg_p.write_text(tok_cfg_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with mock.patch.object(setup, "run", side_effect=spy_run):
                code_tok, out_tok = self._run_setup_main(
                    root,
                    [
                        "--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt),
                        "--nvfp4-dense-dtype", "bf16", "--yes", "--no-start",
                    ],
                    platform="linux",
                    nv_gpus=rtx5090,
                )
            self.assertEqual(code_tok, 0, out_tok[-2500:])
            self.assertTrue(any("nvfp4_poly_pack.py" in " ".join(c) for c in ran_cmds), ran_cmds)
            self.assertTrue(any("strata_tokenizer.py" in " ".join(c) for c in ran_cmds), ran_cmds)

            # 2d3. .verify.done invalidation when a .safetensors shard mtime changes in place triggers re-convert
            ran_cmds.clear()
            shard0_p = sorted(ckpt.glob("*.safetensors"))[0]
            st0 = shard0_p.stat()
            os.utime(shard0_p, ns=(st0.st_atime_ns, st0.st_mtime_ns + 1_000_000_000))
            with mock.patch.object(setup, "run", side_effect=spy_run):
                code_sh, out_sh = self._run_setup_main(
                    root,
                    [
                        "--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt),
                        "--nvfp4-dense-dtype", "bf16", "--yes", "--no-start",
                    ],
                    platform="linux",
                    nv_gpus=rtx5090,
                )
            self.assertEqual(code_sh, 0, out_sh[-2500:])
            self.assertTrue(any("nvfp4_poly_pack.py" in " ".join(c) for c in ran_cmds), ran_cmds)
            self.assertTrue(any("strata_tokenizer.py" in " ".join(c) for c in ran_cmds), ran_cmds)

            # 2e. --nvfp4-ple-mode none WITHOUT --nvfp4-ple-gguf fails upfront when checkpoint configures PLE
            code_nople, out_nople = self._run_setup_main(
                root,
                [
                    "--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt),
                    "--nvfp4-ple-mode", "none", "--yes", "--no-start",
                ],
                platform="linux",
                nv_gpus=rtx5090,
            )
            self.assertNotEqual(code_nople, 0)
            self.assertIn("--nvfp4-ple-gguf", out_nople)

            # 2f. after_carry clears previously saved "mtp": False when re-running with --mtp on
            code_off, out_off = self._run_setup_main(
                root,
                [
                    "--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt),
                    "--nvfp4-dense-dtype", "bf16", "--mtp", "off", "--yes", "--no-start",
                ],
                platform="linux",
                nv_gpus=rtx5090,
            )
            self.assertEqual(code_off, 0, out_off[-2500:])
            cfg_off = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIs(cfg_off.get("mtp"), False)
            self.assertIn("--no-draft", cfg_off["args"])

            code_on, out_on = self._run_setup_main(
                root,
                [
                    "--family", "qwen4-nvfp4", "--safetensors-dir", str(ckpt),
                    "--nvfp4-dense-dtype", "bf16", "--mtp", "on", "--yes", "--no-start",
                ],
                platform="linux",
                nv_gpus=rtx5090,
            )
            self.assertEqual(code_on, 0, out_on[-2500:])
            cfg_on = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertNotIn("mtp", cfg_on)
            self.assertNotIn("--no-draft", cfg_on["args"])

            # 3. External --nvfp4-ple-gguf passes --ple-gguf to strata-poly config
            root2 = root / "ext_ple_run"
            root2.mkdir()
            code3, out3 = self._run_setup_main(
                root2,
                [
                    "--family", "qwen4-nvfp4",
                    "--safetensors-dir", str(ckpt),
                    "--nvfp4-ple-gguf", str(ple_shard2),
                    "--yes", "--no-start",
                ],
                platform="linux",
                nv_gpus=rtx5090,
            )
            self.assertEqual(code3, 0, out3[-2500:])
            cfg3_path = root2 / "strata-qwen4-nvfp4-tiny-qwen4-modelopt.json"
            cfg3 = json.loads(cfg3_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg3["env"]["STRATA_POLY_CUDA_MOE_NVFP4"], "1")
            self.assertIn("--ple-gguf", cfg3["args"])
            self.assertEqual(cfg3["args"][cfg3["args"].index("--ple-gguf") + 1], str(ple_shard2.resolve()))
            ch3 = setup.choices_from_config(cfg3_path)
            self.assertEqual(ch3["nvfp4_ple_gguf"], str(ple_shard2.resolve()))


if __name__ == "__main__":
    unittest.main()
