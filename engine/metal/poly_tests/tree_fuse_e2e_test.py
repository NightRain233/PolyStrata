"""Synthetic Metal Qwen4 E2E parity test for Metal tree verify & fused tree draft:
Verifies full-graph Metal Tree Verify (t=12 & t=16, including GDN RO tree at n==16,
PLE RO tree, dense->QSA full-context transition) + Single-Sync Fused Tree Draft
(STRATA_METAL_DF2_FUSE_NEXT=1) produces 100% identical greedy tokens to single-token
baseline and uncaptured/unfused runs.
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile


def f32_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def write_synth_dflash2(dst_dir: str) -> None:
    rng = random.Random(42)
    N = 512
    L = 1
    NH = 4
    NKV = 1
    HD = 128
    I = 512
    V = 256
    B = 8
    KS = 2
    GRP = 16
    RANK = 256
    TAPS = [0, 1, 2]
    TAP_N = len(TAPS) * N
    HQ = NH * HD
    KV = NKV * HD
    DYN_R = 2 * KS * (N // GRP)

    specs = [
        ("fc.weight", [N, TAP_N], 0.05, 0.0),
        ("hidden_norm.weight", [N], 0.1, 1.0),
        ("norm.weight", [N], 0.1, 1.0),
        ("candidate_selector.hidden_projection.weight", [RANK, N], 0.05, 0.0),
        ("candidate_selector.predecessor_codebook", [V, RANK], 0.1, 0.0),
        ("candidate_selector.successor_codebook", [V, RANK], 0.1, 0.0),
    ]
    for l in range(L):
        p = f"layers.{l}."
        specs.extend([
            (p + "input_layernorm.weight", [N], 0.1, 1.0),
            (p + "post_attention_layernorm.weight", [N], 0.1, 1.0),
            (p + "self_attn.q_norm.weight", [HD], 0.1, 1.0),
            (p + "self_attn.k_norm.weight", [HD], 0.1, 1.0),
            (p + "attention_conv.base_kernel", [2, 2, N], 0.05, 0.5),
            (p + "mlp_conv.base_kernel", [2, 2, N], 0.05, 0.5),
            (p + "attention_conv.kernel_projection.weight", [DYN_R, N], 0.05, 0.0),
            (p + "mlp_conv.kernel_projection.weight", [DYN_R, N], 0.05, 0.0),
            (p + "self_attn.q_proj.weight", [HQ, N], 0.05, 0.0),
            (p + "self_attn.k_proj.weight", [KV, N], 0.05, 0.0),
            (p + "self_attn.v_proj.weight", [KV, N], 0.05, 0.0),
            (p + "self_attn.o_proj.weight", [N, HQ], 0.05, 0.0),
            (p + "mlp.gate_proj.weight", [I, N], 0.05, 0.0),
            (p + "mlp.up_proj.weight", [I, N], 0.05, 0.0),
            (p + "mlp.down_proj.weight", [N, I], 0.05, 0.0),
        ])

    header = {}
    blobs = []
    off = 0
    for name, shape, scale, bias in specs:
        count = 1
        for d in shape:
            count *= d
        vals = [f32_to_bf16_u16(bias + rng.uniform(-scale, scale)) for _ in range(count)]
        raw = struct.pack(f"<{count}H", *vals)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)

    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with open(os.path.join(dst_dir, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)

    cfg = {
        "hidden_size": N,
        "vocab_size": V,
        "draft_vocab_size": V,
        "num_hidden_layers": L,
        "intermediate_size": I,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "is_causal": True,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "rope_theta": 10000000.0,
        "block_size": B,
        "dflash_config": {
            "block_size": B,
            "target_layer_ids": TAPS,
            "mask_token_id": V - 1,
            "conv_kernel_size": KS,
            "conv_group_size": GRP,
            "selector_rank": RANK,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def run_case(exe: str, model: str, tokens: str, max_new: int, extra_args, env_overrides):
    e = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("STRATA_POLY_TREE")
        and k not in ("STRATA_POLY_FULL_GRAPH", "STRATA_METAL_DF2_FUSE_NEXT", "STRATA_POLY_DCUT_FORCE_MAX")
    }
    e.update(env_overrides)
    cmd = [
        exe,
        "--model",
        model,
        "--tokens",
        tokens,
        "--max-new",
        str(max_new),
        "--max-context",
        "128",
        "--prompt-batch",
        "32",
        "--threads",
        "2",
        *extra_args,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=e)
    assert r.returncode == 0, f"rc={r.returncode} cmd={cmd} env={env_overrides}\nSTDERR:\n{r.stderr}"
    out_lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    assert out_lines, f"empty stdout for {cmd}\nSTDERR:\n{r.stderr}"
    return out_lines[0], r.stderr


def main() -> int:
    exe, model = sys.argv[1:3]
    with tempfile.TemporaryDirectory(prefix="poly_df2_tree_e2e_") as df2_dir:
        write_synth_dflash2(df2_dir)

        # Prompt A (short, 6 tokens -> max_new=24 crosses dense->QSA limit at pos=19 mid-generation)
        # Prompt B (long, 28 tokens -> max_new=20 runs entirely inside full-context Tree QSA)
        prompts = [
            ("short_dense_to_qsa", "1,2,3,4,5,6", 24),
            ("long_full_qsa", ",".join(str((i % 250) + 1) for i in range(28)), 20),
        ]

        for pname, toks, max_new in prompts:
            base, _ = run_case(exe, model, toks, max_new, ["--no-draft", "--window", "1"], {})

            modes = [
                (
                    "linear_fused_fg",
                    ["--dflash2", df2_dir],
                    {"STRATA_POLY_TREE": "0", "STRATA_POLY_FULL_GRAPH": "1", "STRATA_METAL_DF2_FUSE_NEXT": "1"},
                    False,
                ),
                (
                    "tree12_fg_fused",
                    ["--dflash2", df2_dir],
                    {
                        "STRATA_POLY_TREE": "1",
                        "STRATA_POLY_TREE_NODES": "12",
                        "STRATA_POLY_DCUT_FORCE_MAX": "1",
                        "STRATA_POLY_FULL_GRAPH": "1",
                        "STRATA_METAL_DF2_FUSE_NEXT": "1",
                    },
                    True,
                ),
                (
                    "tree16_fg_fused",
                    ["--dflash2", df2_dir],
                    {
                        "STRATA_POLY_TREE": "1",
                        "STRATA_POLY_TREE_NODES": "16",
                        "STRATA_POLY_DCUT_FORCE_MAX": "1",
                        "STRATA_POLY_FULL_GRAPH": "1",
                        "STRATA_METAL_DF2_FUSE_NEXT": "1",
                    },
                    True,
                ),
                (
                    "tree16_uncap_unfused",
                    ["--dflash2", df2_dir],
                    {
                        "STRATA_POLY_TREE": "1",
                        "STRATA_POLY_TREE_NODES": "16",
                        "STRATA_POLY_DCUT_FORCE_MAX": "1",
                        "STRATA_POLY_FULL_GRAPH": "0",
                        "STRATA_METAL_DF2_FUSE_NEXT": "0",
                    },
                    True,
                ),
            ]

            for mname, args, env, expect_tree in modes:
                out, err = run_case(exe, model, toks, max_new, args, env)
                assert out == base, (
                    f"MISMATCH [{pname}/{mname}]:\n  got : {out}\n  base: {base}\nSTDERR:\n{err}"
                )
                if expect_tree:
                    assert "lattice-ddtree" in err.lower() and "full-ctx qsa" in err.lower(), (
                        f"Expected Lattice-DDTree full-ctx QSA activation in [{pname}/{mname}] stderr:\n{err}"
                    )
                    assert "fused dflash2 draft skipped" not in err.lower(), (
                        f"Unexpected fused tree draft skip in [{pname}/{mname}]:\n{err}"
                    )
                print(f"[PASS] {pname} / {mname}: exact match ({len(out.split(','))} tokens)")

    print("tree_fuse_e2e_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
