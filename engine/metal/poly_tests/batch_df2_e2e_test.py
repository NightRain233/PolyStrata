"""Synthetic Metal Qwen4 E2E parity test for concurrent batch DFlash2:
Verifies concurrent batch DFlash2 (--serve --batch 4 --dflash2, STRATA_POLY_BATCH_DF2=1)
using multi-seq Copy-on-Commit RO-GDN/PLE + unified varlen step_windows()/keep_step()
+ lazy per-slot batched DFlash2Drafter produces bit-identical greedy tokens to
single-stream --window 1 --no-draft baseline across:
  1) 4 simultaneous shared-prefix BGEN requests (full 31-row windows 8,8,8,7)
  2) Staggered independent requests with varying lengths, max_new, mid-batch slot
     completion + new request admission, and 1 -> 4 -> 1 active transitions
  3) STRATA_POLY_BATCH_DF2=0 rollback (clean fallback to --batch-mtp / plain batch)
"""
import json
import os
import queue
import random
import struct
import subprocess
import sys
import tempfile
import threading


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


def fmt(ids):
    return ",".join(str(t) for t in ids)


def clean_env(overrides):
    e = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("STRATA_POLY_TREE")
        and k not in (
            "STRATA_POLY_BATCH_ADAPT_BUDGET",
            "STRATA_POLY_BATCH_DF2",
            "STRATA_POLY_HYBRID_DF2",
            "STRATA_POLY_DCUT_FORCE_MAX",
            "STRATA_POLY_FULL_GRAPH",
            "STRATA_METAL_DF2_FUSE_NEXT",
        )
    }
    e["STRATA_FREEZE_EXPERTS"] = "1"
    e.update(overrides)
    return e


def run_single_baseline(exe: str, model: str, prompt_ids, max_new: int):
    cmd = [
        exe,
        "--model", model,
        "--tokens", fmt(prompt_ids),
        "--max-new", str(max_new),
        "--max-context", "128",
        "--prompt-batch", "32",
        "--threads", "2",
        "--kv-whole",
        "--cpu-share", "0",
        "--no-draft",
        "--window", "1",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=clean_env({}))
    assert r.returncode == 0, f"baseline failed rc={r.returncode}\nSTDERR:\n{r.stderr}"
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    assert lines, f"empty baseline stdout\nSTDERR:\n{r.stderr}"
    return [int(x) for x in lines[0].split(",")]


def start_serve(exe: str, model: str, df2_dir: str, env_overrides):
    cmd = [
        exe,
        "--model", model,
        "--serve",
        "--batch", "4",
        "--dflash2", df2_dir,
        "--max-context", "128",
        "--prompt-batch", "32",
        "--threads", "2",
        "--kv-whole",
        "--cpu-share", "0",
        "--conversation-cache-mib", "0",
        "--conversation-cache-min-free-mib", "0",
    ]
    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
        bufsize=1,
        env=clean_env(env_overrides),
    )
    q = queue.Queue()

    def reader():
        for line in proc.stdout:
            q.put(line.rstrip())
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    return proc, q, log


def read_until_ready(q, timeout=60):
    buf = []
    while True:
        line = q.get(timeout=timeout)
        assert line is not None, f"engine exited before READY; saw {buf}"
        assert not line.startswith("ERR"), f"unexpected ERR: {line}"
        assert not line.startswith("SERR"), f"unexpected SERR: {line}"
        buf.append(line)
        if line.startswith("READY "):
            return buf


def run_shared_prefix_batch(exe: str, model: str, df2_dir: str, prompts, max_new: int, env_overrides, expect_active: bool):
    proc, q, log = start_serve(exe, model, df2_dir, env_overrides)
    try:
        read_until_ready(q)
        # Submit all 4 shared-prefix requests simultaneously so slots 0..3 decode concurrently.
        cmd_block = "".join(
            f"BGEN {slot} {max_new} temperature=0 {fmt(p)}\n" for slot, p in enumerate(prompts)
        )
        proc.stdin.write(cmd_block)
        proc.stdin.flush()

        pending_first = None
        toks = {i: [] for i in range(len(prompts))}
        done = set()
        bdones = []
        while len(done) < len(prompts):
            line = q.get(timeout=90)
            assert line is not None, f"engine ended early; done={done}"
            assert not line.startswith("ERR"), f"ERR: {line}"
            assert not line.startswith("SERR"), f"SERR: {line}"
            if line.startswith("T "):
                pending_first = int(line.split()[1])
            elif line.startswith("BADM "):
                parts = line.split()
                s = int(parts[1])
                act = int(parts[2])
                assert pending_first is not None, f"BADM without T: {line}"
                toks[s].append(pending_first)
                pending_first = None
                if act == 0:
                    done.add(s)
            elif line.startswith("BT "):
                parts = line.split()
                toks[int(parts[1])].append(int(parts[2]))
            elif line.startswith("BDONE "):
                done.add(int(line.split()[1]))
                bdones.append(line)

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0

        log.seek(0)
        stderr_txt = log.read()
        if expect_active:
            assert "batch ro-gdn/ple verify active" in stderr_txt.lower(), (
                f"Expected batch RO-GDN/PLE verify activation in stderr:\n{stderr_txt}"
            )
            assert all("drafts=" in b for b in bdones), f"Expected drafts= stats in BDONE lines: {bdones}"
        else:
            assert "batch ro-gdn/ple verify active" not in stderr_txt.lower(), (
                f"Expected STRATA_POLY_BATCH_DF2=0 rollback without batch RO-GDN/PLE:\n{stderr_txt}"
            )
        return [toks[i] for i in range(len(prompts))]
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def run_staggered_transitions(exe: str, model: str, df2_dir: str, reqs, env_overrides):
    """Exercise 1 -> 4 -> 3 -> 4 (mid-batch slot reuse) -> 1 active transitions."""
    proc, q, log = start_serve(exe, model, df2_dir, env_overrides)
    try:
        read_until_ready(q)
        # reqs: list of 5 (name, prompt_ids, max_new)
        # 1) Start req 0 alone on slot 0 -> let it generate at least 4 solo tokens (solo DFlash2)
        proc.stdin.write(f"BGEN 0 {reqs[0][2]} temperature=0 {fmt(reqs[0][1])}\n")
        proc.stdin.flush()

        pending_first = None
        active_req_in_slot = {}
        results = {}
        admitted_wave2 = False
        admitted_req4 = False

        def handle_line(line):
            nonlocal pending_first
            assert line is not None, f"engine ended early; results={list(results.keys())}"
            assert not line.startswith("ERR"), f"ERR: {line}"
            assert not line.startswith("SERR"), f"SERR: {line}"
            if line.startswith("T "):
                pending_first = int(line.split()[1])
            elif line.startswith("BADM "):
                parts = line.split()
                s = int(parts[1])
                act = int(parts[2])
                assert pending_first is not None, f"BADM without T: {line}"
                rname = active_req_in_slot[s]
                results[rname] = [pending_first]
                pending_first = None
                if act == 0:
                    del active_req_in_slot[s]
            elif line.startswith("BT "):
                parts = line.split()
                s = int(parts[1])
                results[active_req_in_slot[s]].append(int(parts[2]))
            elif line.startswith("BDONE "):
                s = int(line.split()[1])
                del active_req_in_slot[s]

        active_req_in_slot[0] = reqs[0][0]
        while len(results.get(reqs[0][0], [])) < 5 and 0 in active_req_in_slot:
            handle_line(q.get(timeout=60))

        # 2) Admit reqs 1, 2, 3 onto slots 1, 2, 3 while slot 0 is still active (1 -> 4 transition!)
        assert 0 in active_req_in_slot, "req 0 should still be active for 1 -> 4 transition"
        for idx, slot in ((1, 1), (2, 2), (3, 3)):
            active_req_in_slot[slot] = reqs[idx][0]
        proc.stdin.write(
            "".join(
                f"BGEN {slot} {reqs[idx][2]} temperature=0 {fmt(reqs[idx][1])}\n"
                for idx, slot in ((1, 1), (2, 2), (3, 3))
            )
        )
        proc.stdin.flush()
        admitted_wave2 = True

        # 3) Wait until the first of slots 1..3 finishes, then immediately admit req 4 onto that freed slot
        #    while other slots are still decoding; then drain down to 1 active slot -> 0!
        while len(results) < len(reqs) or active_req_in_slot:
            handle_line(q.get(timeout=90))
            if admitted_wave2 and not admitted_req4:
                for free_slot in (1, 2, 3):
                    if free_slot not in active_req_in_slot and reqs[free_slot][0] in results:
                        active_req_in_slot[free_slot] = reqs[4][0]
                        proc.stdin.write(
                            f"BGEN {free_slot} {reqs[4][2]} temperature=0 {fmt(reqs[4][1])}\n"
                        )
                        proc.stdin.flush()
                        admitted_req4 = True
                        break

        assert admitted_req4, "req 4 was never admitted onto a freed slot"

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0

        log.seek(0)
        stderr_txt = log.read()
        assert "batch ro-gdn/ple verify active" in stderr_txt.lower(), (
            f"Expected batch RO-GDN/PLE verify activation in staggered stderr:\n{stderr_txt}"
        )
        return results
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def main() -> int:
    exe, model = sys.argv[1:3]
    with tempfile.TemporaryDirectory(prefix="poly_batch_df2_e2e_") as df2_dir:
        write_synth_dflash2(df2_dir)

        # Scenario 1 & 3: 4 shared-prefix requests (prefix=16, distinct suffixes, max_new=24 crosses QSA boundary)
        prefix = [((i * 19 + 3) % 240) + 1 for i in range(16)]
        shared_prompts = [
            prefix + [11, 22, 33, 44],
            prefix + [55, 66, 77, 88, 99],
            prefix + [101, 102, 103],
            prefix + [150, 160, 170, 180, 190, 200],
        ]
        shared_base = [run_single_baseline(exe, model, p, 24) for p in shared_prompts]

        # 1) Concurrent batch DFlash2 ON (force full windows with DCUT_FORCE_MAX=1 so 8,8,8,7 = 31 rows execute)
        env_on = {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_DCUT_FORCE_MAX": "1"}
        got_shared = run_shared_prefix_batch(exe, model, df2_dir, shared_prompts, 24, env_on, expect_active=True)
        for i in range(4):
            assert got_shared[i] == shared_base[i], (
                f"Shared-prefix batch DF2 mismatch slot {i}:\n  got : {got_shared[i]}\n  base: {shared_base[i]}"
            )

        # 2) Staggered independent requests (varying prompt lengths, varying max_new, 1 -> 4 -> mid-batch reuse -> 1)
        staggered = [
            ("req0_long_solo_to_batch", [((i * 13 + 7) % 240) + 1 for i in range(8)], 30),
            ("req1_short_finishes_first", [((i * 23 + 7) % 240) + 1 for i in range(12)], 8),
            ("req2_mid_len", [((i * 31 + 13) % 240) + 1 for i in range(22)], 18),
            ("req3_longest_tail", [((i * 37 + 17) % 240) + 1 for i in range(15)], 36),
            ("req4_mid_batch_admit", [((i * 41 + 9) % 240) + 1 for i in range(10)], 16),
        ]
        stag_base = {name: run_single_baseline(exe, model, p, mn) for name, p, mn in staggered}
        got_stag = run_staggered_transitions(exe, model, df2_dir, staggered, env_on)
        for name, _, _ in staggered:
            assert got_stag[name] == stag_base[name], (
                f"Staggered batch DF2 mismatch [{name}]:\n  got : {got_stag[name]}\n  base: {stag_base[name]}"
            )

        # 3) Phase 3 adaptive cross-lane budget allocator ON vs static Phase 2B rollback (=0)
        env_adapt_on = {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_BATCH_ADAPT_BUDGET": "1"}
        got_adapt_on = run_shared_prefix_batch(exe, model, df2_dir, shared_prompts, 24, env_adapt_on, expect_active=True)
        for i in range(4):
            assert got_adapt_on[i] == shared_base[i], (
                f"Adaptive budget ON mismatch slot {i}:\n  got : {got_adapt_on[i]}\n  base: {shared_base[i]}"
            )

        env_adapt_off = {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_BATCH_ADAPT_BUDGET": "0"}
        got_adapt_off = run_shared_prefix_batch(exe, model, df2_dir, shared_prompts, 24, env_adapt_off, expect_active=True)
        for i in range(4):
            assert got_adapt_off[i] == shared_base[i], (
                f"Adaptive budget OFF (Phase 2B rollback) mismatch slot {i}:\n  got : {got_adapt_off[i]}\n  base: {shared_base[i]}"
            )

        # 4) Rollback switch STRATA_POLY_BATCH_DF2=0
        env_off = {"STRATA_POLY_BATCH_DF2": "0"}
        got_off = run_shared_prefix_batch(exe, model, df2_dir, shared_prompts, 24, env_off, expect_active=False)
        for i in range(4):
            assert got_off[i] == shared_base[i], (
                f"Rollback STRATA_POLY_BATCH_DF2=0 mismatch slot {i}:\n  got : {got_off[i]}\n  base: {shared_base[i]}"
            )

    print(
        "batch_df2_e2e_test: ALL PASSED (4x shared-prefix, staggered 1->4->reuse->1, "
        "adaptive budget ON/OFF, and STRATA_POLY_BATCH_DF2=0 rollback)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
