#!/usr/bin/env python3
"""End-to-end Metal regression tests for Phase 2 (Track 2A + Track 2B):
Whole-Layer Token-Aggregated Streaming MoE (--moe-agg / STRATA_METAL_MOE_AGG=1) + contiguous FP16 gather_half
+ non-indexed poly_mm + concurrent GPU + CPU SME2 (STRATA_METAL_SME_LONG=1 / STRATA_METAL_SME_PREFILL):
  1. tiny-qwen35moe.gguf (4 experts, n_used=2, STRATA_GPU_EXPERTS=1, STRATA_FREEZE_EXPERTS=1):
     - Multi-pack & single-expert overflow stress (256 tokens, --prompt-batch 32 -> 8 packs, rr_cap=64,
       avg 128 rows/expert > rr_cap): --moe-agg and STRATA_METAL_MOE_AGG=1 match default greedy tokens and
       top-1 probs (max_abs_diff < 1e-4), BOTH with --no-draft AND with --window 4 draft enabled,
       and profiler confirms poly_gather_half_v8 + poly_moe_gather_add_v4 execute with NO poly_mm_idx_.
     - Combined --stage-fit --moe-agg AND --moe-agg --stage-ring 0 (non-ring fallback): both match default.
     - Mixed GPU + CPU SME2 (--stage-fit --moe-agg + STRATA_METAL_SME_LONG=1 STRATA_METAL_SME_MIN_ROWS=1),
       both FP16 BNNS (tol=5e-3) and STRATA_METAL_SME_FP32=1 (tol=1e-4), plus 100% CPU SME2
       (STRATA_METAL_SME_PREFILL=1.0 STRATA_METAL_SME_MIN_ROWS=1 STRATA_METAL_SME_FP32=1, tol=1e-4).
     - Tiny tail pack (133 tokens, --prompt-batch 32 -> 4 packs of 32 + 1 pack of 5 < moe_stage_min_rows()):
       --moe-agg matches default greedy tokens and top-1 probs.
     - Checkpoint / prefix reuse in --serve mode (marks at turn_at=160 saved in Phase A, then resumed!)
       both GPU-only AND with STRATA_METAL_SME_LONG=1 + dynamic agg_h_cpu_ resize (224 -> 2200 -> RESUME 160).
     - --serve INFO moe_agg=0/1, --no-moe-agg, STRATA_METAL_MOE_AGG=0, and invalid STRATA_METAL_MOE_AGG=maybe
       fail-fast.
  2. tiny-lfm.gguf (no shared expert -> exercises Lfm2Moe::moe_shared zeroing agg_fo_):
     - 160 tokens, --prompt-batch 32, --moe-agg matches default greedy tokens and top-1 probs.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def parse_top1(top_lines: list[str]) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for line in top_lines:
        parts = line.split()
        assert len(parts) >= 2 and parts[0] == "top", line
        tok_s, prob_s = parts[1].split(":", 1)
        out.append((int(tok_s), float(prob_s)))
    return out


def assert_top1_close(got_lines: list[str], ref_lines: list[str], label: str, tol: float = 1e-4) -> None:
    got = parse_top1(got_lines)
    ref = parse_top1(ref_lines)
    assert len(got) == len(ref) and len(got) > 0, (label, got_lines, ref_lines)
    max_diff = 0.0
    for i, ((gt, gp), (rt, rp)) in enumerate(zip(got, ref)):
        assert gt == rt, f"{label}: top-1 token mismatch at step {i}: got={gt} ({gp}) ref={rt} ({rp})"
        diff = abs(gp - rp)
        max_diff = max(max_diff, diff)
        assert diff < tol, f"{label}: top-1 prob diff {diff:.3e} >= {tol} at step {i}: got={gp} ref={rp}"


def main() -> int:
    if len(sys.argv) < 4:
        print(f"usage: {sys.argv[0]} <strata-poly> <tiny-qwen35moe.gguf> <tiny-lfm.gguf>", file=sys.stderr)
        return 2
    exe, qwen, lfm = sys.argv[1], sys.argv[2], sys.argv[3]

    base_env = dict(os.environ, STRATA_GPU_EXPERTS="1", STRATA_FREEZE_EXPERTS="1")
    for k in (
        "STRATA_METAL_MOE_AGG",
        "STRATA_METAL_STAGE_FIT",
        "STRATA_METAL_ZERO_COPY_RES",
        "STRATA_METAL_MM_INDEXED",
        "STRATA_POLY_STAGE_RING",
        "STRATA_METAL_STAGE_RING",
        "STRATA_METAL_SME_LONG",
        "STRATA_METAL_SME_PREFILL",
        "STRATA_METAL_SME_SHARE",
        "STRATA_METAL_SME_MIN_ROWS",
        "STRATA_METAL_SME_FP32",
        "STRATA_METAL_MOE_DQ_MIN_ROWS",
        "STRATA_METAL_GDN_CHUNK",
        "STRATA_METAL_GDN_CHUNK_JT",
        "STRATA_METAL_DQ_CACHE",
        "STRATA_METAL_DQ_CACHE_MIB",
        "STRATA_METAL_Q4_PREFILL_F16",
    ):
        base_env.pop(k, None)

    toks_256 = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(256))
    toks_133 = ",".join(str((i * 5 + 1) % 240 + 1) for i in range(133))
    toks_160 = ",".join(str((i * 11 + 2) % 240 + 1) for i in range(160))

    def run_cli(
        model: str,
        tokens: str,
        extra: list[str],
        extra_env: dict[str, str] | None = None,
        with_draft: bool = False,
        max_ctx: int = 512,
        expect_fail: bool = False,
    ) -> tuple[int, list[str], str, str]:
        env = dict(base_env)
        if extra_env:
            env.update(extra_env)
        cmd = [
            exe, "--model", model, "--tokens", tokens, "--max-new", "4", "--max-context", str(max_ctx),
            "--prompt-batch", "32", "--stage-ahead", "32", "--threads", "2", "--top-probs", "3",
        ]
        if with_draft:
            cmd += ["--window", "4"]
        else:
            cmd += ["--no-draft"]
        cmd += extra
        r = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=60)
        if not expect_fail:
            assert r.returncode == 0, f"cmd={cmd}\nenv_delta={extra_env}\nstderr={r.stderr}"
        tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
        return r.returncode, tops, r.stdout.strip(), r.stderr

    # 1a. Multi-pack & single-expert overflow stress on tiny-qwen35moe (256 tokens, b=32 -> 8 packs, rr_cap=64)
    _, t_def, o_def, err_def = run_cli(qwen, toks_256, [], with_draft=False)
    assert len(t_def) >= 4, (t_def, err_def)

    _, t_agg, o_agg, err_agg = run_cli(
        qwen, toks_256, ["--moe-agg"], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"}, with_draft=False
    )
    assert "poly_gather_half_v8" in err_agg, ("--moe-agg did not execute poly_gather_half_v8", err_agg)
    assert "poly_moe_gather_add_v4" in err_agg, ("--moe-agg did not execute poly_moe_gather_add_v4", err_agg)
    assert "poly_mm_idx_" not in err_agg, ("--moe-agg unexpectedly executed poly_mm_idx_", err_agg)
    assert o_agg == o_def, (o_agg, o_def)
    assert_top1_close(t_agg, t_def, "qwen_256_cli_nodraft")

    # 2-pack (!host) path: 64 tokens -> read(63) with b=32 -> 2 packs in r0 halves without h_res_
    toks_64 = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(64))
    _, t_64_def, o_64_def, _ = run_cli(qwen, toks_64, [], with_draft=False)
    _, t_64_agg, o_64_agg, err_64_agg = run_cli(
        qwen, toks_64, ["--moe-agg"], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"}, with_draft=False
    )
    assert "poly_gather_half_v8" in err_64_agg, ("2-pack --moe-agg did not execute poly_gather_half_v8", err_64_agg)
    assert "poly_moe_gather_add_v4" in err_64_agg, ("2-pack --moe-agg did not execute poly_moe_gather_add_v4", err_64_agg)
    assert "poly_mm_idx_" not in err_64_agg, ("2-pack --moe-agg unexpectedly executed poly_mm_idx_", err_64_agg)
    assert o_64_agg == o_64_def, (o_64_agg, o_64_def)
    assert_top1_close(t_64_agg, t_64_def, "qwen_64_2pack_nohost")

    _, t_env, o_env, _ = run_cli(qwen, toks_256, [], {"STRATA_METAL_MOE_AGG": "1"}, with_draft=False)
    assert o_env == o_def, (o_env, o_def)
    assert_top1_close(t_env, t_def, "qwen_256_env_nodraft")

    # --no-moe-agg and STRATA_METAL_MOE_AGG=0 stay bit-identical to default
    _, t_noagg, o_noagg, _ = run_cli(qwen, toks_256, ["--moe-agg", "--no-moe-agg"], with_draft=False)
    assert o_noagg == o_def and t_noagg == t_def, (o_noagg, o_def, t_noagg, t_def)

    _, t_env0, o_env0, _ = run_cli(qwen, toks_256, ["--moe-agg"], {"STRATA_METAL_MOE_AGG": "0"}, with_draft=False)
    assert o_env0 == o_def and t_env0 == t_def, (o_env0, o_def, t_env0, t_def)

    # Draft enabled (--window 4)
    _, t_ddef, o_ddef, err_ddef = run_cli(qwen, toks_256, [], with_draft=True)
    assert len(t_ddef) >= 4, (t_ddef, err_ddef)

    _, t_dagg, o_dagg, _ = run_cli(qwen, toks_256, ["--moe-agg"], with_draft=True)
    assert o_dagg == o_ddef, (o_dagg, o_ddef)
    assert_top1_close(t_dagg, t_ddef, "qwen_256_cli_draft")

    _, t_denv, o_denv, _ = run_cli(qwen, toks_256, [], {"STRATA_METAL_MOE_AGG": "1"}, with_draft=True)
    assert o_denv == o_ddef, (o_denv, o_ddef)
    assert_top1_close(t_denv, t_ddef, "qwen_256_env_draft")

    # 1b. Combined --stage-fit --moe-agg AND --moe-agg --stage-ring 0 (non-ring fallback)
    _, t_sfit_agg, o_sfit_agg, err_sfit_agg = run_cli(qwen, toks_256, ["--stage-fit", "--moe-agg"], with_draft=False)
    assert "--stage-fit: Metal stage buffer" in err_sfit_agg, err_sfit_agg
    assert o_sfit_agg == o_def, (o_sfit_agg, o_def)
    assert_top1_close(t_sfit_agg, t_def, "qwen_256_stage_fit_agg")

    _, t_noring, o_noring, _ = run_cli(qwen, toks_256, ["--moe-agg", "--stage-ring", "0"], with_draft=False)
    assert o_noring == o_def, (o_noring, o_def)
    assert_top1_close(t_noring, t_def, "qwen_256_agg_stage_ring_0")

    # 1b2. Concurrent GPU + CPU SME2 inside moe_rows_agg (--stage-fit --moe-agg, 256 tokens, b=32)
    _, t_sme_f16, o_sme_f16, err_sme_f16 = run_cli(
        qwen, toks_256, ["--stage-fit", "--moe-agg"],
        {
            "STRATA_METAL_SME_LONG": "1",
            "STRATA_METAL_SME_MIN_ROWS": "1",
            "STRATA_METAL_PROF": "1",
            "STRATA_METAL_PROFILE": "1",
        },
        with_draft=False,
    )
    assert "poly_gather_half_v8" in err_sme_f16, ("mixed SME2 did not execute GPU poly_gather_half_v8", err_sme_f16)
    assert "poly_mm_idx_" not in err_sme_f16, ("mixed SME2 unexpectedly executed poly_mm_idx_", err_sme_f16)
    assert o_sme_f16 == o_def, (o_sme_f16, o_def)
    assert_top1_close(t_sme_f16, t_def, "qwen_256_agg_sme_mixed_f16", tol=5e-3)

    _, t_sme_f32, o_sme_f32, _ = run_cli(
        qwen, toks_256, ["--stage-fit", "--moe-agg"],
        {"STRATA_METAL_SME_LONG": "1", "STRATA_METAL_SME_MIN_ROWS": "1", "STRATA_METAL_SME_FP32": "1"},
        with_draft=False,
    )
    assert o_sme_f32 == o_def, (o_sme_f32, o_def)
    assert_top1_close(t_sme_f32, t_def, "qwen_256_agg_sme_mixed_f32", tol=1e-4)

    # 100% CPU SME2 (STRATA_METAL_SME_PREFILL=1.0, STRATA_METAL_SME_MIN_ROWS=1, STRATA_METAL_SME_FP32=1)
    _, t_sme_all, o_sme_all, err_sme_all = run_cli(
        qwen, toks_256, ["--stage-fit", "--moe-agg"],
        {
            "STRATA_METAL_SME_PREFILL": "1.0",
            "STRATA_METAL_SME_MIN_ROWS": "1",
            "STRATA_METAL_SME_FP32": "1",
            "STRATA_METAL_PROF": "1",
            "STRATA_METAL_PROFILE": "1",
        },
        with_draft=False,
    )
    assert "poly_gather_half_v8" not in err_sme_all, ("100% CPU SME2 should skip GPU MoE kernels", err_sme_all)
    assert "poly_moe_gather_add_v4" not in err_sme_all, ("100% CPU SME2 should skip GPU moe_gather_add", err_sme_all)
    assert o_sme_all == o_def, (o_sme_all, o_def)
    assert_top1_close(t_sme_all, t_def, "qwen_256_agg_sme_100pct_f32", tol=1e-4)

    # 1c. Tiny tail pack (133 tokens, b=32 -> 4 packs of 32 + 1 pack of 5 < moe_stage_min_rows())
    _, t_133_def, o_133_def, _ = run_cli(qwen, toks_133, [], with_draft=False)
    _, t_133_agg, o_133_agg, _ = run_cli(qwen, toks_133, ["--moe-agg"], with_draft=False)
    assert o_133_agg == o_133_def, (o_133_agg, o_133_def)
    assert_top1_close(t_133_agg, t_133_def, "qwen_133_tiny_tail")

    # 1d. Checkpoint / prefix reuse in --serve mode (marks at turn_at=160 saved in Phase A, then resumed!)
    prefix_160 = [(i * 9 + 5) % 240 + 1 for i in range(160)]
    suffix_a = [(i * 3 + 17) % 240 + 1 for i in range(64)]
    suffix_b = [(i * 13 + 29) % 240 + 1 for i in range(20)]
    prompt_a = ",".join(map(str, prefix_160 + suffix_a))
    prompt_b = ",".join(map(str, prefix_160 + suffix_b))

    def run_serve_prefix(extra: list[str]) -> tuple[str, list[str], list[str], list[str]]:
        cmd = [
            exe, "--model", qwen, "--serve", "--max-context", "512", "--prompt-batch", "32",
            "--stage-ahead", "32", "--threads", "2", "--no-draft",
            "--conversation-cache-mib", "64", "--conversation-cache-min-tokens", "1",
            "--conversation-cache-min-free-mib", "0", *extra,
        ]
        script = (
            f"GEN 4 temperature=0 turn_at=160 {prompt_a}\n"
            f"GEN 4 temperature=0 {prompt_b}\n"
            "QUIT\n"
        )
        r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=base_env, timeout=60)
        assert r.returncode == 0, (cmd, r.stderr)
        lines = r.stdout.splitlines()
        info = [l for l in lines if l.startswith("INFO ")]
        assert info, lines
        resumes = [l for l in lines if l.startswith("RESUME ")]
        # Split generated tokens per request around DONE
        reqs: list[list[str]] = [[]]
        for l in lines:
            if l.startswith("T "):
                reqs[-1].append(l)
            elif l.startswith("DONE "):
                reqs.append([])
        assert len(reqs) >= 2 and len(reqs[0]) == 4 and len(reqs[1]) == 4, (reqs, lines)
        return info[0], resumes, reqs[0], reqs[1]

    info_def, res_def, g1_def, g2_def = run_serve_prefix([])
    info_agg, res_agg, g1_agg, g2_agg = run_serve_prefix(["--moe-agg"])
    assert "moe_agg=0" in info_def, info_def
    assert "moe_agg=1" in info_agg, info_agg
    assert res_def == res_agg and "RESUME 160" in res_agg, (res_def, res_agg)
    assert g1_agg == g1_def, (g1_agg, g1_def)
    assert g2_agg == g2_def, (g2_agg, g2_def)

    # 1d2. --serve multi-request with STRATA_METAL_SME_LONG=1 exercising dynamic agg_h_cpu_ resize
    #      (224 -> 2200 tokens, crossing both 1024 and 2048 granularity boundaries) + turn_at=160 RESUME 160!
    prompt_big = ",".join(str((i * 17 + 11) % 240 + 1) for i in range(2200))

    def run_serve_sme_resize(extra: list[str], extra_env: dict[str, str] | None = None):
        env = dict(base_env)
        if extra_env:
            env.update(extra_env)
        cmd = [
            exe, "--model", qwen, "--serve", "--trace-events", "--max-context", "4096",
            "--prompt-batch", "32", "--stage-ahead", "32", "--threads", "2", "--no-draft",
            "--conversation-cache-mib", "64", "--conversation-cache-min-tokens", "1",
            "--conversation-cache-min-free-mib", "0", *extra,
        ]
        script = (
            f"GEN 4 temperature=0 turn_at=160 {prompt_a}\n"
            f"GEN 4 temperature=0 {prompt_big}\n"
            f"GEN 4 temperature=0 {prompt_b}\n"
            "QUIT\n"
        )
        r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, timeout=120)
        assert r.returncode == 0, (cmd, extra_env, r.stderr)
        lines = r.stdout.splitlines()
        resumes = [l for l in lines if l.startswith("RESUME ")]
        reqs: list[list[str]] = [[]]
        for l in lines:
            if l.startswith("T "):
                reqs[-1].append(l)
            elif l.startswith("DONE "):
                reqs.append([])
        assert len(reqs) >= 3 and all(len(reqs[i]) == 4 for i in range(3)), (reqs, lines)
        traces = []
        for l in lines:
            if l.startswith("TTRACE "):
                traces.append(json.loads(l[7:]))
        return resumes, reqs[:3], traces

    res_rdef, greqs_def, _ = run_serve_sme_resize([])
    res_rsme, greqs_sme, traces_sme = run_serve_sme_resize(
        ["--stage-fit", "--moe-agg"],
        {"STRATA_METAL_SME_LONG": "1", "STRATA_METAL_SME_MIN_ROWS": "1", "STRATA_METAL_SME_FP32": "1"},
    )
    assert res_rdef == res_rsme and "RESUME 160" in res_rsme, (res_rdef, res_rsme)
    assert greqs_sme == greqs_def, (greqs_sme, greqs_def)
    prefill_traces = [ev for ev in traces_sme if ev.get("kind") == "prefill_chunk"]
    assert len(prefill_traces) >= 2 and all(ev.get("cpu_experts", 0) > 0 for ev in prefill_traces[:2]), prefill_traces
    # In --serve, prompt(N) runs read(N-1) via moe_rows_agg() + step(1) for the last token (<= 2 layers * 2 used = 4
    # GPU experts not counted in batch_cached/batch_staged). Verify CPU SME2 rows are NOT double-counted into batch_*.
    for ev in prefill_traces[:2]:
        batch_gpu = ev["batch_cached"] + ev["batch_staged"]
        assert ev["gpu_experts"] + ev["cpu_experts"] == ev["chunk_tokens"] * 4, ev
        assert 0 <= ev["gpu_experts"] - batch_gpu <= 4, ev

    # Also verify FP16 BNNS mode in --serve multi-request resize + RESUME 160 completes cleanly with cpu_experts > 0.
    res_rsme_f16, greqs_sme_f16, traces_sme_f16 = run_serve_sme_resize(
        ["--stage-fit", "--moe-agg"],
        {"STRATA_METAL_SME_LONG": "1", "STRATA_METAL_SME_MIN_ROWS": "1"},
    )
    assert "RESUME 160" in res_rsme_f16, res_rsme_f16
    assert greqs_sme_f16[0] == greqs_def[0] and greqs_sme_f16[2] == greqs_def[2], (greqs_sme_f16, greqs_def)
    prefill_traces_f16 = [ev for ev in traces_sme_f16 if ev.get("kind") == "prefill_chunk"]
    assert len(prefill_traces_f16) >= 2 and all(ev.get("cpu_experts", 0) > 0 for ev in prefill_traces_f16[:2]), prefill_traces_f16
    for ev in prefill_traces_f16[:2]:
        batch_gpu = ev["batch_cached"] + ev["batch_staged"]
        assert ev["gpu_experts"] + ev["cpu_experts"] == ev["chunk_tokens"] * 4, ev
        assert 0 <= ev["gpu_experts"] - batch_gpu <= 4, ev

    # 100% CPU SME2 in --serve: batch_cached and batch_staged must BOTH be 0 (no CPU rows double-counted).
    res_rsme_100, greqs_sme_100, traces_sme_100 = run_serve_sme_resize(
        ["--stage-fit", "--moe-agg"],
        {"STRATA_METAL_SME_PREFILL": "1.0", "STRATA_METAL_SME_MIN_ROWS": "1", "STRATA_METAL_SME_FP32": "1"},
    )
    assert "RESUME 160" in res_rsme_100 and greqs_sme_100 == greqs_def, (res_rsme_100, greqs_sme_100, greqs_def)
    prefill_traces_100 = [ev for ev in traces_sme_100 if ev.get("kind") == "prefill_chunk"]
    assert len(prefill_traces_100) >= 2, prefill_traces_100
    for ev in prefill_traces_100[:2]:
        assert ev["batch_cached"] == 0 and ev["batch_staged"] == 0, ev
        assert ev["cpu_experts"] >= (ev["chunk_tokens"] - 1) * 4, ev

    # 1e. --serve INFO moe_agg=0/1 CLI/env precedence + invalid STRATA_METAL_MOE_AGG=maybe fail-fast
    for srv_flags, srv_env, want in (
        ([], {}, "moe_agg=0"),
        (["--moe-agg"], {}, "moe_agg=1"),
        ([], {"STRATA_METAL_MOE_AGG": "1"}, "moe_agg=1"),
        (["--moe-agg", "--no-moe-agg"], {}, "moe_agg=0"),
        (["--moe-agg"], {"STRATA_METAL_MOE_AGG": "0"}, "moe_agg=0"),
    ):
        e = dict(base_env)
        e.update(srv_env)
        rs = subprocess.run(
            [exe, "--model", qwen, "--serve", "--max-context", "256", "--threads", "2", "--no-draft", *srv_flags],
            input="QUIT\n", text=True, capture_output=True, env=e, timeout=60,
        )
        assert rs.returncode == 0, rs.stderr
        info_lines = [l for l in rs.stdout.splitlines() if l.startswith("INFO ")]
        assert info_lines and want in info_lines[0], (srv_flags, srv_env, info_lines)

    rc_bad, _, _, err_bad = run_cli(qwen, toks_133, [], {"STRATA_METAL_MOE_AGG": "maybe"}, expect_fail=True)
    assert rc_bad != 0 and "STRATA_METAL_MOE_AGG" in err_bad, (rc_bad, err_bad)

    # 1f. Phase 3 Wave 3B opt-in switches: STRATA_METAL_MOE_DQ_MIN_ROWS=128 + STRATA_METAL_DQ_CACHE=1 +
    #     STRATA_METAL_GDN_CHUNK=1 + STRATA_METAL_Q4_PREFILL_F16=1 on tiny-qwen35moe:
    #     - At --prompt-batch 64 (rr_cap=128, dense rows=64 < 128), poly_dq_ only triggers from moe_rows_agg!
    #       Also verify zero-fragmentation: poly_moe_gather_add_v4 dispatch count stays low (not split per expert).
    #     - At --prompt-batch 128 (4 packs of 128 rows), dense projections trigger poly_dq_q8_0, and
    #       STRATA_METAL_DQ_CACHE=1 strictly reduces poly_dq_q8_0 dispatch count vs DQ_CACHE=0.
    def kernel_calls(prof_stderr: str, prefix: str) -> int:
        total = 0
        for line in prof_stderr.splitlines():
            m = re.match(r"^\s*([A-Za-z0-9_]+)\s+\S+\s+(\d+)\s+", line)
            if m and m.group(1).startswith(prefix):
                total += int(m.group(2))
        return total

    toks_512 = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(512))
    _, t_512_def, o_512_def, _ = run_cli(qwen, toks_512, ["--prompt-batch", "64"], with_draft=False, max_ctx=1024)
    _, t_512_agg0, o_512_agg0, err_512_agg0 = run_cli(
        qwen, toks_512, ["--prompt-batch", "64", "--moe-agg"],
        {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"},
        with_draft=False, max_ctx=1024,
    )
    assert "poly_dq_" not in err_512_agg0, ("default --moe-agg (DQ_MIN_ROWS=0) unexpectedly ran poly_dq_", err_512_agg0)
    assert o_512_agg0 == o_512_def, (o_512_agg0, o_512_def)
    assert_top1_close(t_512_agg0, t_512_def, "qwen_512_agg_default")
    base_gather_add = kernel_calls(err_512_agg0, "poly_moe_gather_add_v4")
    assert base_gather_add > 0, err_512_agg0

    _, t_512_w3b, o_512_w3b, err_512_w3b = run_cli(
        qwen, toks_512, ["--prompt-batch", "64", "--moe-agg"],
        {
            "STRATA_METAL_MOE_DQ_MIN_ROWS": "128",
            "STRATA_METAL_DQ_CACHE": "1",
            "STRATA_METAL_GDN_CHUNK": "1",
            "STRATA_METAL_Q4_PREFILL_F16": "1",
            "STRATA_METAL_PROF": "1",
            "STRATA_METAL_PROFILE": "1",
        },
        with_draft=False, max_ctx=1024,
    )
    assert "poly_dq_q8_0" in err_512_w3b, ("STRATA_METAL_MOE_DQ_MIN_ROWS=128 did not execute poly_dq_q8_0", err_512_w3b)
    w3b_gather_add = kernel_calls(err_512_w3b, "poly_moe_gather_add_v4")
    assert w3b_gather_add <= base_gather_add + 8, (
        "STRATA_METAL_MOE_DQ_MIN_ROWS fragmented sub-batches",
        base_gather_add, w3b_gather_add, err_512_w3b,
    )
    assert o_512_w3b == o_512_def, (o_512_w3b, o_512_def)
    assert_top1_close(t_512_w3b, t_512_def, "qwen_512_wave3b_all_flags", tol=1e-4)

    # Dense DqCache hit verification across 4x128 packs (--prompt-batch 128 --moe-agg)
    _, t_512_b128_nc, o_512_b128_nc, err_b128_nc = run_cli(
        qwen, toks_512, ["--prompt-batch", "128", "--moe-agg"],
        {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"},
        with_draft=False, max_ctx=1024,
    )
    _, t_512_b128_dc, o_512_b128_dc, err_b128_dc = run_cli(
        qwen, toks_512, ["--prompt-batch", "128", "--moe-agg"],
        {"STRATA_METAL_DQ_CACHE": "1", "STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"},
        with_draft=False, max_ctx=1024,
    )
    dq_nc = kernel_calls(err_b128_nc, "poly_dq_")
    dq_dc = kernel_calls(err_b128_dc, "poly_dq_")
    assert dq_nc > 0 and dq_dc > 0 and dq_dc < dq_nc, (
        "STRATA_METAL_DQ_CACHE=1 did not reduce dense poly_dq_ dispatches across 4 packs",
        dq_nc, dq_dc, err_b128_nc, err_b128_dc,
    )
    assert o_512_b128_dc == o_512_b128_nc, (o_512_b128_dc, o_512_b128_nc)
    assert_top1_close(t_512_b128_dc, t_512_b128_nc, "qwen_512_b128_dq_cache", tol=1e-4)

    for env_k, bad_vals in (
        ("STRATA_METAL_MOE_DQ_MIN_ROWS", ("-1", "abc")),
        ("STRATA_METAL_DQ_CACHE", ("maybe",)),
        ("STRATA_METAL_DQ_CACHE_MIB", ("-1", "abc")),
        ("STRATA_METAL_Q4_PREFILL_F16", ("maybe",)),
        ("STRATA_METAL_GDN_CHUNK", ("bogus",)),
        ("STRATA_METAL_GDN_CHUNK_JT", ("24",)),
    ):
        for bv in bad_vals:
            rc_b, _, _, err_b = run_cli(qwen, toks_133, [], {env_k: bv}, expect_fail=True)
            assert rc_b != 0 and env_k in err_b, (env_k, bv, rc_b, err_b)

    # Partial-tail pack regression on tiny-qwen35moe with Q4_PREFILL_F16=1 (133 = 64+64+5, tail < kStageRows)
    _, t_133_q35_def, o_133_q35_def, _ = run_cli(
        qwen, toks_133, ["--prompt-batch", "64", "--moe-agg"], with_draft=False, max_ctx=512
    )
    _, t_133_q35_f16, o_133_q35_f16, _ = run_cli(
        qwen, toks_133, ["--prompt-batch", "64", "--moe-agg"],
        {"STRATA_METAL_Q4_PREFILL_F16": "1"}, with_draft=False, max_ctx=512,
    )
    assert o_133_q35_f16 == o_133_q35_def, (o_133_q35_f16, o_133_q35_def)
    assert_top1_close(t_133_q35_f16, t_133_q35_def, "qwen35_133_tail_f16", tol=1e-4)

    # 2. tiny-lfm.gguf (no shared expert -> exercises Lfm2Moe::moe_shared zeroing agg_fo_)
    _, t_lfm_def, o_lfm_def, err_lfm_def = run_cli(lfm, toks_160, [], with_draft=False)
    assert len(t_lfm_def) >= 4, (t_lfm_def, err_lfm_def)
    _, t_lfm_agg, o_lfm_agg, err_lfm_agg = run_cli(
        lfm, toks_160, ["--moe-agg"], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"}, with_draft=False
    )
    assert "poly_gather_half_v8" in err_lfm_agg, ("lfm --moe-agg did not execute poly_gather_half_v8", err_lfm_agg)
    assert "poly_moe_gather_add_v4" in err_lfm_agg, ("lfm --moe-agg did not execute poly_moe_gather_add_v4", err_lfm_agg)
    assert "poly_mm_idx_" not in err_lfm_agg, ("lfm --moe-agg unexpectedly executed poly_mm_idx_", err_lfm_agg)
    assert o_lfm_agg == o_lfm_def, (o_lfm_agg, o_lfm_def)
    assert_top1_close(t_lfm_agg, t_lfm_def, "lfm_160_agg")

    # 3. Synthetic 4-layer qwen4exp E2E regression tests (Q8_0 ffn_gate_inp.weight + GDN + QSA Attn):
    #    (a) Partial tail pack (133 = 64+64+5, tail < kStageRows) with STRATA_METAL_Q4_PREFILL_F16=1:
    #        verifies lin_raw never feeds FP16 to native_mmvq Q8_1 (Critical #1 regression).
    #    (b) Multi-pack 4-layer qwen4exp (512 = 4x128) with STRATA_METAL_Q4_PREFILL_F16=1 + STRATA_METAL_DQ_CACHE=1:
    #        verifies direct FP16 hc_attn + hc_ffn output (q4_gr_gate_mean_vec4_f16in_1_4 on all 4*4*2=32 calls,
    #        zero q4_gr_gate_mean_vec4_f16in_0_4, fewer poly_tohalf) AND cross-layer deferred q4_gr_write
    #        (q4_gr_write_kernel drops from 16 to 4) while matching baseline tokens and probs (High #2 regression).
    def write_tiny_qwen4exp(path: Path) -> None:
        def gstr(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        def pack_data(name: str, shape: tuple[int, ...], gtype: int, norm: bool = False) -> bytes:
            n = 1
            for d in shape:
                n *= d
            if norm:
                vals = [1.0] * n
            elif name.endswith("ssm_a"):
                vals = [-0.5 - 0.1 * i for i in range(n)]
            else:
                bias = float(sum(ord(c) for c in name) % 97) * 0.13
                vals = [0.04 * math.sin(float(i) * 0.079 + bias) for i in range(n)]
            if gtype == 0:
                return struct.pack(f"<{n}f", *vals)
            if gtype == 8:
                assert n % 32 == 0
                out = bytearray((n // 32) * 34)
                for b in range(n // 32):
                    blk = vals[b * 32:(b + 1) * 32]
                    amax = max(abs(v) for v in blk)
                    d = amax / 127.0
                    inv = (1.0 / d) if d > 0.0 else 0.0
                    off = b * 34
                    struct.pack_into("<e", out, off, d)
                    for j, v in enumerate(blk):
                        out[off + 2 + j] = max(-127, min(127, int(round(v * inv)))) & 0xFF
                return bytes(out)
            raise ValueError(gtype)

        arch = "qwen4exp"
        n_blocks = 5
        rec_list = [1, 0, 1, 0, 0]
        compress_ratios = [0, 4, 0, 4, 4]
        kvs = [
            ("general.architecture", 8, arch),
            (f"{arch}.block_count", 4, n_blocks),
            (f"{arch}.embedding_length", 4, 256),
            (f"{arch}.vocab_size", 4, 256),
            (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-5),
            (f"{arch}.expert_count", 4, 4),
            (f"{arch}.expert_used_count", 4, 2),
            (f"{arch}.expert_feed_forward_length", 4, 256),
            (f"{arch}.expert_shared_feed_forward_length", 4, 256),
            (f"{arch}.hyper_connection.count", 4, 4),
            (f"{arch}.hyper_connection.low_rank", 4, 256),
            (f"{arch}.attention.head_count", 4, 4),
            (f"{arch}.attention.head_count_kv", 4, 2),
            (f"{arch}.attention.key_length", 4, 64),
            (f"{arch}.attention.value_length", 4, 64),
            (f"{arch}.attention.indexer.head_count", 4, 2),
            (f"{arch}.attention.indexer.key_length", 4, 64),
            (f"{arch}.attention.indexer.top_k", 4, 16),
            (f"{arch}.ssm.state_size", 4, 64),
            (f"{arch}.ssm.group_count", 4, 2),
            (f"{arch}.ssm.time_step_rank", 4, 4),
            (f"{arch}.ssm.inner_size", 4, 256),
            (f"{arch}.ssm.conv_kernel", 4, 4),
            (f"{arch}.rope.freq_base", 6, 10000.0),
            (f"{arch}.attention.recurrent_layers", 9, (4, rec_list)),
            (f"{arch}.attention.compress_ratios", 9, (4, compress_ratios)),
            (f"{arch}.nextn_predict_layers", 4, 1),
        ]
        specs = [
            ("token_embd.weight", (256, 256), 8, False),
            ("output_hc_norm.weight", (1024,), 0, True),
            ("output_hc_down.weight", (1024, 256), 8, False),
            ("output_hc_up.weight", (256, 1024), 8, False),
            ("output.weight", (256, 256), 8, False),
        ]
        for il in range(n_blocks):
            p = f"blk.{il}."
            specs += [
                (p + "hc_attn_norm.weight", (1024,), 0, True),
                (p + "hc_attn_down_inject.weight", (1024, 260), 8, False),
                (p + "hc_attn_up.weight", (256, 1024), 8, False),
                (p + "hc_ffn_norm.weight", (1024,), 0, True),
                (p + "hc_ffn_down_inject.weight", (1024, 260), 8, False),
                (p + "hc_ffn_up.weight", (256, 1024), 8, False),
            ]
            if rec_list[il]:
                specs += [
                    (p + "attn_qkv_gate.weight", (256, 768), 8, False),
                    (p + "ssm_beta_alpha.weight", (256, 8), 8, False),
                    (p + "ssm_conv1d.weight", (4, 512), 0, False),
                    (p + "ssm_dt.bias", (4,), 0, False),
                    (p + "ssm_a", (4,), 0, False),
                    (p + "ssm_norm.weight", (64,), 0, True),
                    (p + "ssm_out.weight", (256, 256), 8, False),
                ]
            else:
                specs += [
                    (p + "attn_q.weight", (256, 512), 8, False),
                    (p + "attn_k.weight", (256, 128), 8, False),
                    (p + "attn_v.weight", (256, 128), 8, False),
                    (p + "attn_q_norm.weight", (64,), 0, True),
                    (p + "attn_k_norm.weight", (64,), 0, True),
                    (p + "attn_output.weight", (256, 256), 8, False),
                ]
                if il < 4:
                    specs += [
                        (p + "indexer.q_proj.weight", (256, 128), 8, False),
                        (p + "indexer.k_proj.weight", (256, 64), 8, False),
                        (p + "indexer.q_norm.weight", (64,), 0, True),
                        (p + "indexer.k_norm.weight", (64,), 0, True),
                    ]
            if il == 4:
                specs += [
                    (p + "nextn.eh_proj.weight", (512, 256), 8, False),
                    (p + "nextn.enorm.weight", (256,), 0, True),
                    (p + "nextn.hnorm.weight", (1024,), 0, True),
                    (p + "nextn.hc_head_norm.weight", (1024,), 0, True),
                    (p + "nextn.hc_head_down.weight", (1024, 256), 8, False),
                    (p + "nextn.hc_head_up.weight", (256, 1024), 8, False),
                ]
            specs += [
                # Q8_0 router weight explicitly exercises quantized router_scores on partial tail packs (< kStageRows).
                (p + "ffn_gate_inp.weight", (256, 4), 8, False),
                (p + "ffn_gate_shexp.weight", (256, 256), 8, False),
                (p + "ffn_up_shexp.weight", (256, 256), 8, False),
                (p + "ffn_down_shexp.weight", (256, 256), 8, False),
                (p + "ffn_gate_inp_shexp.weight", (256,), 0, False),
                (p + "ffn_gate_up_exps.weight", (256, 512, 4), 8, False),
                (p + "ffn_down_exps.weight", (256, 256, 4), 8, False),
            ]
        payloads, offsets, cur = [], [], 0
        for name, shape, gtype, is_norm in specs:
            data = pack_data(name, shape, gtype, is_norm)
            offsets.append(cur)
            payloads.append(data)
            cur = (cur + len(data) + 31) & ~31
        buf = bytearray()
        buf += b"GGUF"
        buf += struct.pack("<IQQ", 3, len(specs), len(kvs))
        for k, vtype, val in kvs:
            buf += gstr(k) + struct.pack("<I", vtype)
            if vtype == 4:
                buf += struct.pack("<I", val)
            elif vtype == 6:
                buf += struct.pack("<f", val)
            elif vtype == 8:
                buf += gstr(val)
            elif vtype == 9:
                et, items = val
                buf += struct.pack("<IQ", et, len(items))
                for x in items:
                    buf += struct.pack("<I", x)
        for (name, shape, gtype, _), off in zip(specs, offsets):
            buf += gstr(name) + struct.pack("<I", len(shape))
            for d in shape:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", gtype, off)
        buf += b"\x00" * ((-len(buf)) & 31)
        for data in payloads:
            buf += data + b"\x00" * ((-len(data)) & 31)
        path.write_bytes(buf)

    with tempfile.TemporaryDirectory(prefix="poly_q4_p3_") as td:
        q4_gguf = str(Path(td) / "tiny-qwen4exp.gguf")
        write_tiny_qwen4exp(Path(q4_gguf))

        # (3a) Partial tail pack (133 = 64+64+5): Q8_0 router + Q8_0 shared expert with Q4_PREFILL_F16=1
        _, t_q4_133_base, o_q4_133_base, _ = run_cli(
            q4_gguf, toks_133, ["--prompt-batch", "64", "--moe-agg"], with_draft=False, max_ctx=512
        )
        _, t_q4_133_f16, o_q4_133_f16, _ = run_cli(
            q4_gguf, toks_133, ["--prompt-batch", "64", "--moe-agg"],
            {"STRATA_METAL_Q4_PREFILL_F16": "1"}, with_draft=False, max_ctx=512,
        )
        assert o_q4_133_f16 == o_q4_133_base, (o_q4_133_f16, o_q4_133_base)
        assert_top1_close(t_q4_133_f16, t_q4_133_base, "qwen4_133_tail_f16", tol=2e-3)

        # (3b) 4-layer 512-token (4x128) Q4_PREFILL_F16=1 + DQ_CACHE=1: direct FP16 hc_attn+hc_ffn & deferred gr_write
        _, t_q4_512_base, o_q4_512_base, err_q4_512_base = run_cli(
            q4_gguf, toks_512, ["--prompt-batch", "128", "--moe-agg"],
            {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"},
            with_draft=False, max_ctx=1024,
        )
        _, t_q4_512_f16, o_q4_512_f16, err_q4_512_f16 = run_cli(
            q4_gguf, toks_512, ["--prompt-batch", "128", "--moe-agg"],
            {
                "STRATA_METAL_Q4_PREFILL_F16": "1",
                "STRATA_METAL_DQ_CACHE": "1",
                "STRATA_METAL_PROF": "1",
                "STRATA_METAL_PROFILE": "1",
            },
            with_draft=False, max_ctx=1024,
        )
        assert o_q4_512_f16 == o_q4_512_base, (o_q4_512_f16, o_q4_512_base)
        assert_top1_close(t_q4_512_f16, t_q4_512_base, "qwen4_512_f16_defer", tol=2e-3)

        f16_gm1 = kernel_calls(err_q4_512_f16, "q4_gr_gate_mean_vec4_f16in_1_4")
        f16_gm0 = kernel_calls(err_q4_512_f16, "q4_gr_gate_mean_vec4_f16in_0_4")
        assert f16_gm1 == 32 and f16_gm0 == 0, (
            "expected direct FP16 output on all 32 trunk GR calls (4 layers x 4 packs x 2)",
            f16_gm1, f16_gm0, err_q4_512_f16,
        )
        base_tohalf = kernel_calls(err_q4_512_base, "poly_tohalf")
        f16_tohalf = kernel_calls(err_q4_512_f16, "poly_tohalf")
        assert f16_tohalf < base_tohalf, (
            "Q4_PREFILL_F16=1 did not eliminate poly_tohalf calls", base_tohalf, f16_tohalf, err_q4_512_f16
        )
        base_grw = kernel_calls(err_q4_512_base, "q4_gr_write_kernel")
        f16_grw = kernel_calls(err_q4_512_f16, "q4_gr_write_kernel")
        assert base_grw >= 16 and f16_grw < base_grw, (
            "cross-layer deferred q4_gr_write did not reduce q4_gr_write_kernel calls",
            base_grw, f16_grw, err_q4_512_base, err_q4_512_f16,
        )

    print("prefill_phase2_e2e_test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
