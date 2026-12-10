#!/usr/bin/env python3
"""End-to-end Metal regression tests for Feature 2 (--prefill-cache-bias, --prefill-cache-bias-max,
--prefill-prefetch):
  1. Combined --cache-bias 0.5 --prefill-cache-bias 1.0 (and 16.0) keeps decode vs short-prefill routing distinct.
  2. Chunked long prompt (> --prefill-cache-bias-max) stays bit-identical to default.
  3. BYIELD/YIELDED preemption in --batch mode preserves original unread length across interleaved requests so a
     short remaining tail never activates --prefill-cache-bias.
  4. --serve INFO reports prefill_cache_bias / prefill_cache_bias_max / prefill_prefetch cleanly.
"""
from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} <strata-poly> <tiny-qwen35moe.gguf> [tiny-lfm.gguf]", file=sys.stderr)
        return 2
    exe, qwen = sys.argv[1], sys.argv[2]
    lfm = sys.argv[3] if len(sys.argv) > 3 else None

    env = dict(os.environ, STRATA_GPU_EXPERTS="1", STRATA_FREEZE_EXPERTS="1")
    toks_64 = ",".join(str((i % 20) + 1) for i in range(64))
    toks_320 = ",".join(str((i % 20) + 1) for i in range(320))
    toks_other = ",".join(str((i % 15) + 30) for i in range(10))

    def run_top(extra: list[str], prompt_batch: int = 64) -> tuple[list[str], str, str]:
        r = subprocess.run(
            [exe, "--model", qwen, "--tokens", toks_64, "--max-new", "4", "--max-context", "256",
             "--prompt-batch", str(prompt_batch), "--threads", "2", "--no-draft", "--top-probs", "3", *extra],
            text=True, capture_output=True, env=env, timeout=60,
        )
        assert r.returncode == 0, r.stderr
        tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
        return tops, r.stdout.strip(), r.stderr

    # 1. Default vs explicit 0 -> bit-identical + no TTFT startup log
    t_def, o_def, err_def = run_top([])
    t_zero, o_zero, err_zero = run_top(["--prefill-cache-bias", "0"])
    assert t_def == t_zero and o_def == o_zero, (t_def, t_zero)
    assert "prefill TTFT opt" not in err_def and "prefill TTFT opt" not in err_zero

    # 2. Combined --cache-bias + --prefill-cache-bias keeps decode and short-prefill routing distinct.
    #    Use prefill bias 4.0 (exceeds the synthetic fixture's router logit gap so prefill routing actually flips
    #    on pure-GPU metal_ring without relying on legacy CPU-spare rounding differences) as well as 16.0.
    t_dec, _, _ = run_top(["--cache-bias", "0.5"])
    t_pf, _, _ = run_top(["--prefill-cache-bias", "4.0"])
    t_both, _, _ = run_top(["--cache-bias", "0.5", "--prefill-cache-bias", "4.0"])
    t_dec_hi, _, _ = run_top(["--cache-bias", "16.0"])
    t_pf_hi, _, _ = run_top(["--prefill-cache-bias", "16.0"])
    t_both_hi, _, _ = run_top(["--cache-bias", "0.5", "--prefill-cache-bias", "16.0"])
    assert t_both != t_dec, (t_both, t_dec)
    assert t_both != t_pf, (t_both, t_pf)
    assert t_both_hi != t_dec_hi, (t_both_hi, t_dec_hi)
    assert t_both_hi != t_pf_hi, (t_both_hi, t_pf_hi)

    # 3. Chunked long prompt (64 > max 48, prompt-batch=32) stays bit-identical to default,
    #    while max 256 activates prefill_cache_bias across both the 32-token and 31-token chunks.
    #    Use --kv fp16 for the short32 logit delta check so Q8_0 KV quantization step boundaries on the
    #    tiny synthetic fixture do not mask the 1-expert routing delta, and still check default q8_0 long32 parity.
    t_def32, _, _ = run_top([], prompt_batch=32)
    t_long32, _, _ = run_top(["--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "48"], prompt_batch=32)
    assert t_def32 == t_long32, (t_def32, t_long32)
    t_def32_f16, _, _ = run_top(["--kv", "fp16"], prompt_batch=32)
    t_long32_f16, _, _ = run_top(["--kv", "fp16", "--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "48"], prompt_batch=32)
    t_short32_f16, _, _ = run_top(["--kv", "fp16", "--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "256"], prompt_batch=32)
    assert t_def32_f16 == t_long32_f16, (t_def32_f16, t_long32_f16)
    assert t_def32_f16 != t_short32_f16, (t_def32_f16, t_short32_f16)

    # 4. BYIELD/YIELDED preemption in --batch 2 --serve mode (with an interleaved request overwriting seq 0
    #    so resumption exercises from_slot() + yielded_unread preservation!)
    def run_yield(extra_flags: list[str]) -> tuple[list[str], list[str], list[str]]:
        cmd = [exe, "--model", qwen, "--serve", "--max-context", "512", "--prompt-batch", "32",
               "--threads", "2", "--no-draft", "--batch", "2", *extra_flags]
        # BGEN 0 starts 320-token prompt (> 256), BYIELD 0 parks after 256 tokens (64 tokens left);
        # BGEN 1 runs an unrelated 40-token prompt on seq 0 (evicting seq 0's prefix);
        # BGEN 0 resumes the 320-token prompt via from_slot(slot 0), reading the remaining 64 tokens!
        script = (
            f"BGEN 0 4 {toks_320}\n"
            f"BYIELD 0\n"
            f"BGEN 1 2 {toks_other}\n"
            f"BGEN 0 4 {toks_320}\n"
            f"QUIT\n"
        )
        r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, timeout=60)
        assert r.returncode == 0, r.stderr
        lines = r.stdout.splitlines()
        yielded = [l for l in lines if l.startswith("YIELDED ")]
        resumes = [l for l in lines if l.startswith("RESUME ")]
        toks = [l for l in lines if l.startswith("T ") or l.startswith("BT ")]
        return yielded, resumes, toks

    y_def, r_def, tok_def = run_yield([])
    y_pf, r_pf, tok_pf = run_yield(["--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "256"])
    assert y_def == ["YIELDED 0 256"] and y_pf == ["YIELDED 0 256"], (y_def, y_pf)
    assert "RESUME 256" in r_def and "RESUME 256" in r_pf, (r_def, r_pf)
    assert tok_def == tok_pf, (tok_def, tok_pf)

    # 5. --serve INFO line + --prefill-prefetch + --prefill-cache-bias-max 4096
    r_srv = subprocess.run(
        [exe, "--model", qwen, "--serve", "--max-context", "256", "--threads", "2", "--no-draft",
         "--prefill-cache-bias", "0.75", "--prefill-cache-bias-max", "4096", "--prefill-prefetch"],
        input="QUIT\n", text=True, capture_output=True, env=env, timeout=60,
    )
    assert r_srv.returncode == 0, r_srv.stderr
    info = [l for l in r_srv.stdout.splitlines() if l.startswith("INFO ")][0]
    assert "prefill_cache_bias=0.75" in info and "prefill_cache_bias_max=4096" in info and "prefill_prefetch=1" in info, info

    # 5b. 17..31 token prompt (26 tokens -> read(25) + eval(1)) on partial-cache Metal routes through batched
    #     moe_rows() + prefill_cache_bias instead of pure CPU Engine::moe(). Verify:
    #       - --prefill-cache-bias 16.0 changes generated top-probs vs default (proving moe_rows(25) + prefill_bias_active(25)),
    #       - --cache-bias 16.0 + --prefill-cache-bias 16.0 stays distinct from both --cache-bias alone and --prefill-cache-bias alone,
    #       - default 26-token prompt with --prefill-prefetch and --prefill-cache-bias-max 4096 succeeds cleanly.
    toks_26 = ",".join(str((i % 20) + 1) for i in range(26))

    def run_top_26(extra: list[str]) -> tuple[list[str], str]:
        r = subprocess.run(
            [exe, "--model", qwen, "--tokens", toks_26, "--max-new", "4", "--max-context", "256",
             "--prompt-batch", "64", "--threads", "2", "--no-draft", "--top-probs", "3", *extra],
            text=True, capture_output=True, env=env, timeout=60,
        )
        assert r.returncode == 0, r.stderr
        tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
        return tops, r.stdout.strip()

    t26_def, _ = run_top_26(["--prefill-prefetch"])
    t26_pf, _ = run_top_26(["--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "4096", "--prefill-prefetch"])
    assert t26_pf != t26_def, ("26-token Metal prompt did not activate prefill_cache_bias in moe_rows()", t26_def, t26_pf)
    # Use --kv fp16 for the combined distinctness check so Q8_0 KV quantization steps on the tiny synthetic
    # fixture do not mask the 1-expert routing delta (same as Section 3 above).
    t26_pf_f16, _ = run_top_26(["--kv", "fp16", "--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "4096"])
    t26_dec_f16, _ = run_top_26(["--kv", "fp16", "--cache-bias", "16.0"])
    t26_both_f16, _ = run_top_26(["--kv", "fp16", "--cache-bias", "16.0", "--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "4096"])
    assert t26_both_f16 != t26_dec_f16, ("26-token Metal prompt prefill_cache_bias did not stay distinct from decode cache_bias", t26_dec_f16, t26_both_f16)
    assert t26_both_f16 != t26_pf_f16, ("decode cache_bias did not stay distinct from 26-token prefill_cache_bias", t26_pf_f16, t26_both_f16)

    # 6. Unsupported architecture rejects --prefill-cache-bias
    if lfm:
        r_lfm = subprocess.run(
            [exe, "--model", lfm, "--tokens", "1,2,3", "--max-new", "1", "--no-draft", "--prefill-cache-bias", "0.5"],
            text=True, capture_output=True, env=env, timeout=30,
        )
        assert r_lfm.returncode != 0 and "qwen35moe and qwen4exp" in r_lfm.stderr, (r_lfm.returncode, r_lfm.stderr)

    # 7. Metal async double-buffered staging ring (--stage-ring auto/1 vs 0) bit-identical parity on multi-pack
    #    layer-major Engine::read() (320 tokens, prompt-batch=64 -> 5 packs, exercising async stagers_ overlap,
    #    resident half hits, cross-layer pre-staging, and ahead==false prefill_cache_bias parity).
    def run_320(extra: list[str], extra_env: dict[str, str] | None = None) -> tuple[list[str], str, str]:
        e = dict(env)
        if extra_env:
            e.update(extra_env)
        r = subprocess.run(
            [exe, "--model", qwen, "--tokens", toks_320, "--max-new", "4", "--max-context", "512",
             "--prompt-batch", "64", "--stage-ahead", "64", "--threads", "2", "--no-draft", "--top-probs", "3", *extra],
            text=True, capture_output=True, env=e, timeout=60,
        )
        assert r.returncode == 0, r.stderr
        tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
        return tops, r.stdout.strip(), r.stderr

    t_ring0, o_ring0, _ = run_320(["--stage-ring", "0"])
    t_ring_auto, o_ring_auto, _ = run_320([])
    t_ring1, o_ring1, _ = run_320(["--stage-ring", "1"])
    assert t_ring_auto == t_ring0 and o_ring_auto == o_ring0, (t_ring_auto, t_ring0)
    assert t_ring1 == t_ring0 and o_ring1 == o_ring0, (t_ring1, t_ring0)

    # Also verify Metal async ring with --prefill-cache-bias active (ahead==false path).
    t_ring0_pb, o_ring0_pb, _ = run_320(["--stage-ring", "0", "--prefill-cache-bias", "1.0", "--prefill-cache-bias-max", "4096"])
    t_ring1_pb, o_ring1_pb, _ = run_320(["--stage-ring", "1", "--prefill-cache-bias", "1.0", "--prefill-cache-bias-max", "4096"])
    assert t_ring1_pb == t_ring0_pb and o_ring1_pb == o_ring0_pb, (t_ring1_pb, t_ring0_pb)

    # 7b. Multi-turn prefill -> decode -> prefill -> decode bit-identical parity (--stage-ring 0 vs 1 vs auto):
    #     ensures decode stage_ overwrites and reset_call_state() invalidate mstage_half_[0..1] cleanly across turns.
    toks_320_b = ",".join(str(((i * 7 + 5) % 20) + 1) for i in range(320))

    def run_multi_turn_ring(extra: list[str]) -> list[str]:
        cmd = [exe, "--model", qwen, "--serve", "--max-context", "512", "--prompt-batch", "64",
               "--stage-ahead", "64", "--threads", "2", "--no-draft", *extra]
        script = f"GEN 6 {toks_320}\nGEN 6 {toks_320_b}\nGEN 6 {toks_320}\nQUIT\n"
        r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, timeout=60)
        assert r.returncode == 0, r.stderr
        return [l for l in r.stdout.splitlines() if l.startswith(("T ", "RESUME "))]

    mt_ring0 = run_multi_turn_ring(["--stage-ring", "0"])
    mt_ring_auto = run_multi_turn_ring([])
    mt_ring1 = run_multi_turn_ring(["--stage-ring", "1"])
    assert mt_ring_auto == mt_ring0, (mt_ring_auto, mt_ring0)
    assert mt_ring1 == mt_ring0, (mt_ring1, mt_ring0)

    # 8. STRATA_METAL_SME_PREFILL bounded-RAM cold-expert streaming (simulates 16 GB M4 partial-cache with pool_
    #    active, reading cold experts via read_file() into reusable sme_expert_buf_ concurrently with Metal GPU).
    toks_128 = ",".join(str((i % 20) + 1) for i in range(128))

    def run_sme(extra_env: dict[str, str], extra_args: list[str] | None = None) -> tuple[list[str], str]:
        e = dict(env)
        e.update(extra_env)
        r = subprocess.run(
            [exe, "--model", qwen, "--tokens", toks_128, "--max-new", "4", "--max-context", "256",
             "--prompt-batch", "128", "--ram-experts-mib", "1", "--threads", "2", "--no-draft", "--top-probs", "3",
             *(extra_args or [])],
            text=True, capture_output=True, env=e, timeout=60,
        )
        assert r.returncode == 0, r.stderr
        tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
        return tops, r.stdout.strip()

    _, o_sme0 = run_sme({"STRATA_METAL_SME_PREFILL": "0"})
    _, o_sme_f32_25 = run_sme({"STRATA_METAL_SME_PREFILL": "0.25", "STRATA_METAL_SME_MIN_ROWS": "1", "STRATA_METAL_SME_FP32": "1"})
    _, o_sme_f32_all = run_sme({"STRATA_METAL_SME_PREFILL": "1.0", "STRATA_METAL_SME_MIN_ROWS": "1", "STRATA_METAL_SME_FP32": "1"})
    _, o_sme_f16_25 = run_sme({"STRATA_METAL_SME_PREFILL": "0.25", "STRATA_METAL_SME_MIN_ROWS": "1"})
    assert o_sme_f32_25 == o_sme0 and o_sme_f32_all == o_sme0, (o_sme0, o_sme_f32_25, o_sme_f32_all)
    assert o_sme_f16_25 == o_sme0, (o_sme0, o_sme_f16_25)

    # 8b. Per-request auto SME prefill (STRATA_METAL_SME_PREFILL=auto + unset default) on pbias-active <= 1024 prompt
    #     must stay parity-equivalent with STRATA_METAL_SME_PREFILL=0.
    pb_args = ["--prefill-cache-bias", "1.0", "--prefill-cache-bias-max", "4096"]
    _, o_pb_sme0 = run_sme({"STRATA_METAL_SME_PREFILL": "0"}, pb_args)
    _, o_pb_sme_auto = run_sme({"STRATA_METAL_SME_PREFILL": "auto", "STRATA_METAL_SME_MIN_ROWS": "1"}, pb_args)
    e_unset = {k: v for k, v in env.items() if k != "STRATA_METAL_SME_PREFILL"}
    e_unset["STRATA_METAL_SME_MIN_ROWS"] = "1"
    r_pb_unset = subprocess.run(
        [exe, "--model", qwen, "--tokens", toks_128, "--max-new", "4", "--max-context", "256",
         "--prompt-batch", "128", "--ram-experts-mib", "1", "--threads", "2", "--no-draft", "--top-probs", "3", *pb_args],
        text=True, capture_output=True, env=e_unset, timeout=60,
    )
    assert r_pb_unset.returncode == 0, r_pb_unset.stderr
    assert o_pb_sme_auto == o_pb_sme0, (o_pb_sme0, o_pb_sme_auto)
    assert r_pb_unset.stdout.strip() == o_pb_sme0, (o_pb_sme0, r_pb_unset.stdout.strip())

    # 9. P0-1 opt-in Metal sorted/parallel staging (STRATA_METAL_STAGE_SORT=1 + STRATA_METAL_STAGERS=1,4,8):
    #    100% bit-identical logits/tokens vs default on both --stage-ring 1 and --stage-ring 0, plus invalid env error.
    def run_320_env(extra_args: list[str], extra_env: dict[str, str]) -> tuple[list[str], str, str]:
        e = dict(env)
        e.update(extra_env)
        r = subprocess.run(
            [exe, "--model", qwen, "--tokens", toks_320, "--max-new", "4", "--max-context", "512",
             "--prompt-batch", "64", "--stage-ahead", "64", "--threads", "2", "--no-draft", "--top-probs", "3",
             *extra_args],
            text=True, capture_output=True, env=e, timeout=60,
        )
        assert r.returncode == 0, r.stderr
        tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
        return tops, r.stdout.strip(), r.stderr

    t_sdef, o_sdef, err_sdef = run_320_env(["--stage-ring", "1"], {})
    assert "Metal staging opt:" not in err_sdef, err_sdef
    for stagers in ("1", "4", "8"):
        t_ss, o_ss, err_ss = run_320_env(["--stage-ring", "1"],
                                         {"STRATA_METAL_STAGE_SORT": "1", "STRATA_METAL_STAGERS": stagers})
        assert t_ss == t_sdef and o_ss == o_sdef, (stagers, t_ss, t_sdef)
        assert f"stage_sort=on stagers={stagers}" in err_ss, err_ss
    t_ss0, o_ss0, _ = run_320_env(["--stage-ring", "0"], {"STRATA_METAL_STAGE_SORT": "1", "STRATA_METAL_STAGERS": "8"})
    assert t_ss0 == t_sdef and o_ss0 == o_sdef, (t_ss0, t_sdef)

    for bad_env in (
        {"STRATA_METAL_STAGERS": "0"},
        {"STRATA_METAL_STAGERS": "17"},
        {"STRATA_METAL_STAGERS": "abc"},
        {"STRATA_METAL_STAGE_SORT": "2"},
        {"STRATA_METAL_SME_LONG": "2"},
    ):
        e = dict(env)
        e.update(bad_env)
        r_bad = subprocess.run(
            [exe, "--model", qwen, "--tokens", toks_64, "--max-new", "1", "--max-context", "256",
             "--prompt-batch", "64", "--threads", "2", "--no-draft"],
            text=True, capture_output=True, env=e, timeout=60,
        )
        assert r_bad.returncode != 0, f"expected failure for {bad_env}"

    # 10. P0-1 --prefill-cache-bias-max 0 (unlimited) + --prefill-skip-weight on unbiased long prefill (route_card=true):
    t_pb0, o_pb0, _ = run_320_env(["--kv", "fp16", "--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "0"], {})
    t_pb48, _, _ = run_320_env(["--kv", "fp16", "--prefill-cache-bias", "16.0", "--prefill-cache-bias-max", "48"], {})
    t_nopb, _, _ = run_320_env(["--kv", "fp16"], {})
    assert t_pb48 == t_nopb and t_pb0 != t_nopb, (t_pb0, t_nopb)
    r_info0 = subprocess.run(
        [exe, "--model", qwen, "--serve", "--max-context", "256", "--prompt-batch", "64", "--threads", "2",
         "--no-draft", "--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "0"],
        input="QUIT\n", text=True, capture_output=True, env=env, timeout=60,
    )
    assert r_info0.returncode == 0 and "prefill_cache_bias_max=0" in r_info0.stdout, r_info0.stdout

    # --prefill-skip-weight -1 byte-identical to default; on n_used=2 tiny-qwen35moe Top-2 protection keeps
    # 0 left out; on an n_used=4 copy (same weights, expert_used_count patched 2 -> 4) unbiased route_card() prefill
    # pruning fires tail_experts > 0, alters output vs unpruned (proving GPU reads host-pruned ids_/w, not d_ids_/d_wts_),
    # and stays finite & deterministic across 2 runs!
    import re, struct, tempfile
    t_sw_def, o_sw_def, err_sw_def = run_320_env(["--tail-renorm"], {})
    t_sw_neg, o_sw_neg, err_sw_neg = run_320_env(["--tail-renorm", "--prefill-skip-weight", "-1"], {})
    assert t_sw_neg == t_sw_def and o_sw_neg == o_sw_def, (t_sw_neg, t_sw_def)
    assert "prefill skip weight" not in err_sw_def and "prefill skip weight" not in err_sw_neg

    raw_qwen = bytearray(open(qwen, "rb").read())
    key = b"qwen35moe.expert_used_count"
    pos = raw_qwen.find(struct.pack("<Q", len(key)) + key)
    assert pos >= 0, "qwen35moe.expert_used_count not found in tiny-qwen35moe.gguf"
    val_off = pos + 8 + len(key)
    vtype, old_used = struct.unpack_from("<II", raw_qwen, val_off)
    assert vtype == 4 and old_used == 2, (vtype, old_used)
    struct.pack_into("<I", raw_qwen, val_off + 4, 4)
    with tempfile.TemporaryDirectory() as td:
        qwen4u = os.path.join(td, "tiny-qwen35moe-used4.gguf")
        with open(qwen4u, "wb") as f:
            f.write(raw_qwen)

        def run_q4u(extra_args: list[str]) -> tuple[list[str], str, str]:
            r = subprocess.run(
                [exe, "--model", qwen4u, "--tokens", toks_320, "--max-new", "4", "--max-context", "512",
                 "--prompt-batch", "64", "--stage-ahead", "64", "--kv", "fp16", "--threads", "2", "--no-draft",
                 "--top-probs", "3", *extra_args],
                text=True, capture_output=True, env=env, timeout=60,
            )
            assert r.returncode == 0, r.stderr
            tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
            return tops, r.stdout.strip(), r.stderr

        t4_def, o4_def, err4_def = run_q4u(["--tail-renorm"])
        t4_neg, o4_neg, err4_neg = run_q4u(["--tail-renorm", "--prefill-skip-weight", "-1"])
        assert t4_neg == t4_def and o4_neg == o4_def, (t4_neg, t4_def)
        assert "prefill skip weight" not in err4_def and "prefill skip weight" not in err4_neg

        # --prefill-skip-weight 0 disables prefill pruning even when --skip-weight 0.5 and pbias are active
        # (only the few single-token decode/last-token calls still apply decode --skip-weight, vs >500 with -1).
        _, _, err4_inh = run_q4u(["--tail-renorm", "--skip-weight", "0.5", "--prefill-skip-weight", "-1",
                                  "--prefill-cache-bias", "1.0", "--prefill-cache-bias-max", "0"])
        _, _, err4_zero = run_q4u(["--tail-renorm", "--skip-weight", "0.5", "--prefill-skip-weight", "0",
                                   "--prefill-cache-bias", "1.0", "--prefill-cache-bias-max", "0"])
        m_inh = re.search(r"(\d+) left out", err4_inh)
        m_z = re.search(r"(\d+) left out", err4_zero)
        assert m_inh and m_z and int(m_inh.group(1)) > 500 and int(m_z.group(1)) < 60, (err4_inh, err4_zero)

        # Pure unbiased long prefill (pbias=false, route_card=true) with --prefill-skip-weight 0.5 --tail-renorm
        t4_hi1, o4_hi1, err4_hi1 = run_q4u(["--tail-renorm", "--prefill-skip-weight", "0.5"])
        t4_hi2, o4_hi2, _ = run_q4u(["--tail-renorm", "--prefill-skip-weight", "0.5"])
        assert t4_hi1 == t4_hi2 and o4_hi1 == o4_hi2, (t4_hi1, t4_hi2)
        m_left = re.search(r"(\d+) left out", err4_hi1)
        assert m_left and int(m_left.group(1)) > 0, err4_hi1
        assert t4_hi1 != t4_def, "pruned unbiased prefill must change logits (GPU must use host-pruned ids_/w)"
        assert not any("nan" in l.lower() or "inf" in l.lower() for l in t4_hi1), t4_hi1

    for bad_cli in (
        ["--prefill-cache-bias-max", "-1"],
        ["--prefill-cache-bias-max", "31"],
        ["--prefill-cache-bias-max", "1048577"],
        ["--prefill-skip-weight", "-0.5"],
        ["--prefill-skip-weight", "1.0"],
        ["--prefill-skip-weight", "nan"],
    ):
        r_bad = subprocess.run(
            [exe, "--model", qwen, "--tokens", toks_64, "--max-new", "1", "--max-context", "256",
             "--prompt-batch", "64", "--threads", "2", "--no-draft", *bad_cli],
            text=True, capture_output=True, env=env, timeout=60,
        )
        assert r_bad.returncode == 2, f"expected rc=2 for {bad_cli}, got {r_bad.returncode}: {r_bad.stderr}"

    # 11. P0-1 STRATA_METAL_SME_LONG=1 on ahead=true long prefill + --prompt-batch 512 sanity
    _, o_sme_long0 = run_sme({"STRATA_METAL_SME_PREFILL": "0"}, ["--stage-ahead", "64"])
    _, o_sme_long1 = run_sme({"STRATA_METAL_SME_PREFILL": "auto", "STRATA_METAL_SME_LONG": "1",
                              "STRATA_METAL_SME_MIN_ROWS": "1"}, ["--stage-ahead", "64"])
    assert o_sme_long1 == o_sme_long0, (o_sme_long0, o_sme_long1)

    r_pb512 = subprocess.run(
        [exe, "--model", qwen, "--tokens", toks_320, "--max-new", "4", "--max-context", "512",
         "--prompt-batch", "512", "--threads", "2", "--no-draft", "--top-probs", "3"],
        text=True, capture_output=True, env=env, timeout=60,
    )
    assert r_pb512.returncode == 0, r_pb512.stderr
    assert r_pb512.stdout.strip() == o_sdef, (r_pb512.stdout.strip(), o_sdef)

    print("prefill_ttft_e2e_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
