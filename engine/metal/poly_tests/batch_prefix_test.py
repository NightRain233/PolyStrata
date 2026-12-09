"""End-to-end Metal test for opt-in --batch shallow shared-prefix KV + recurrent state reuse
and strict byte-identical default behavior when --shared-prefix-mib 0.
"""
import os
import queue
import subprocess
import sys
import tempfile
import threading

exe, model = sys.argv[1:3]
extra = sys.argv[3:] or ["--no-draft"]

# Deterministic synthetic token sequences within vocab_size=256 (avoiding 0).
SYS = [((i * 37 + 11) % 250) + 1 for i in range(260)]
SUF_A = [((i * 13 + 3) % 250) + 1 for i in range(20)]
SUF_B = [((i * 17 + 7) % 250) + 1 for i in range(24)]
NOISE = [((i * 29 + 5) % 250) + 1 for i in range(40)]

PROMPT_A = SYS + SUF_A
PROMPT_B = SYS + SUF_B


def fmt(ids):
    return ",".join(str(t) for t in ids)


def start_proc(shared_prefix_mib):
    env = os.environ.copy()
    env["STRATA_FREEZE_EXPERTS"] = "1"
    cmd = [
        exe, "--model", model, "--serve",
        "--max-context", "512",
        "--prompt-batch", "32",
        "--threads", "2",
        "--batch", "2",
        "--kv-whole",
        "--cpu-share", "0",
        "--conversation-cache-mib", "0",
        "--conversation-cache-min-free-mib", "0",
        *extra,
    ]
    if shared_prefix_mib is not None:
        cmd += ["--shared-prefix-mib", str(shared_prefix_mib)]
    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
        text=True, bufsize=1, env=env,
    )
    lines = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    return proc, lines, log


def parse_info(info_line):
    out = {}
    for kv in info_line.split()[1:]:
        k, _, v = kv.partition("=")
        out[k] = int(v) if v.lstrip("-").isdigit() else v
    return out


def read_until(lines, pred, timeout=60):
    buf = []
    while True:
        line = lines.get(timeout=timeout)
        assert line is not None, f"engine ended early; saw {buf}"
        assert not line.startswith("ERR"), f"unexpected ERR: {line}; saw {buf}"
        assert not line.startswith("SERR"), f"unexpected SERR: {line}; saw {buf}"
        buf.append(line)
        if pred(line):
            return buf


def baseline_tokens(prompt_ids, max_new):
    proc, lines, log = start_proc(None)  # default: --shared-prefix-mib omitted (= 0)
    try:
        ready = read_until(lines, lambda l: l.startswith("READY "))
        info_lines = [l for l in ready if l.startswith("INFO ")]
        assert info_lines, ready
        info = parse_info(info_lines[0])
        assert info.get("shared_prefix_mib") == 0, info
        assert info.get("prefix_at") == 0, info

        proc.stdin.write(f"BGEN 0 {max_new} temperature=0 {fmt(prompt_ids)}\n")
        proc.stdin.flush()
        adm = read_until(lines, lambda l: l.startswith("BADM 0 "))
        first = [int(l.split()[1]) for l in adm if l.startswith("T ")]
        assert len(first) == 1, adm
        toks = list(first)
        if adm[-1] == "BADM 0 1":
            rest = read_until(lines, lambda l: l.startswith("BDONE 0 "))
            toks += [int(l.split()[2]) for l in rest if l.startswith("BT 0 ")]
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
        return toks
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def run_concurrent_batch(shared_prefix_mib, want_resume_b):
    proc, lines, log = start_proc(shared_prefix_mib)
    try:
        ready = read_until(lines, lambda l: l.startswith("READY "))
        info = parse_info([l for l in ready if l.startswith("INFO ")][0])
        expected_mib = shared_prefix_mib or 0
        assert info.get("shared_prefix_mib") == expected_mib, info
        assert info.get("prefix_at") == (1 if expected_mib > 0 else 0), info

        # Queue Request A (stays active in slot 0), unrelated short request on slot 1 (wipes Sequence 0),
        # and Request B on slot 1 sharing SYS (reuses 260 tokens iff shared_prefix_mib > 0).
        proc.stdin.write(
            f"BGEN 0 48 temperature=0 prefix_at=260 {fmt(PROMPT_A)}\n"
            f"BGEN 1 1 temperature=0 {fmt(NOISE)}\n"
            f"BGEN 1 12 temperature=0 prefix_at=260 {fmt(PROMPT_B)}\n"
        )
        proc.stdin.flush()

        slot_toks = {0: [], 1: []}
        bdone = {}
        badms = []
        current_bgen_idx = -1
        bgen_resumes = []
        bgen_first = []
        slot0_done_before_b_admit = None

        while len(bdone) < 2:
            line = lines.get(timeout=60)
            assert line is not None, f"engine ended early; bdone={bdone}"
            assert not line.startswith("ERR"), line
            assert not line.startswith("SERR"), line
            if line.startswith("RESUME "):
                current_bgen_idx += 1
                bgen_resumes.append(int(line.split()[1]))
            elif line.startswith("T "):
                bgen_first.append((current_bgen_idx, int(line.split()[1])))
            elif line.startswith("BADM "):
                parts = line.split()
                badms.append((int(parts[1]), int(parts[2])))
                if len(badms) == 3:
                    slot0_done_before_b_admit = 0 in bdone
            elif line.startswith("BT "):
                parts = line.split()
                slot_toks[int(parts[1])].append(int(parts[2]))
            elif line.startswith("BDONE "):
                parts = line.split()
                bdone[int(parts[1])] = line

        assert bgen_resumes == [0, 0, want_resume_b], f"expected [0, 0, {want_resume_b}], got {bgen_resumes}"
        assert badms == [(0, 1), (1, 0), (1, 1)], f"unexpected BADM sequence: {badms}"
        assert slot0_done_before_b_admit is False, "slot 0 must still be actively generating when Request B admits"

        toks_a = [bgen_first[0][1]] + slot_toks[0]
        toks_b = [bgen_first[2][1]] + slot_toks[1]

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0

        log.seek(0)
        diag = log.read()
        if expected_mib > 0:
            assert "shared prefix cache: captured 260 tokens" in diag, diag
            assert "restored 260 tokens (shared prefix)" in diag, diag
        else:
            assert "shared prefix cache:" not in diag, diag
        return toks_a, toks_b
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


# 0. Verify CLI rejects invalid --shared-prefix-mib values cleanly
for bad in ("-1", "abc"):
    rc = subprocess.run(
        [exe, "--model", model, "--serve", "--shared-prefix-mib", bad],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert rc.returncode == 2, (bad, rc.returncode, rc.stderr)

# 1. Exact uncached baselines (default --shared-prefix-mib 0)
base_a = baseline_tokens(PROMPT_A, 48)
base_b = baseline_tokens(PROMPT_B, 12)
assert len(base_a) >= 2 and len(base_b) >= 2

# 2. Default --shared-prefix-mib 0: INFO prefix_at=0, no auto-prefix capture even if prefix_at=260 sent, bit-identical tokens
off_a, off_b = run_concurrent_batch(None, want_resume_b=0)
assert off_a == base_a, f"Default (off) Request A tokens mismatch: {off_a} != {base_a}"
assert off_b == base_b, f"Default (off) Request B tokens mismatch: {off_b} != {base_b}"

# 3. Opt-in --shared-prefix-mib 64: RESUME 260 during active batch, bit-identical greedy tokens
on_a, on_b = run_concurrent_batch(64, want_resume_b=260)
assert on_a == base_a, f"Shared-prefix Request A tokens mismatch: {on_a} != {base_a}"
assert on_b == base_b, f"Shared-prefix Request B tokens mismatch: {on_b} != {base_b}"


def test_basinkv_between_step_preserves_seq0():
    """Fix 1 (P0): reclaim_idle_for_step() inside between() must NEVER drop/reset mid-prefill seq 0.
    Uses exact block-boundary arithmetic (pool=481 blks of 16 tok) with 2 active batch slots
    (so step(seq0_busy=true) needs 2 blocks while Piece 1 leaves free=1, passing on_eval_done's
    1-block check and deterministically triggering reclaim_idle_for_step() on the first step(true)).
    """
    env = os.environ.copy()
    env["STRATA_FREEZE_EXPERTS"] = "1"

    p1_s = [((i * 5 + 3) % 250) + 1 for i in range(10)]
    p2_a = [((i * 17 + 9) % 250) + 1 for i in range(140)]
    p2_b = [((i * 17 + 9) % 250) + 1 for i in range(148)]

    def single_token_basinkv(prompt):
        cmd_ref = [
            exe, "--model", model, "--serve",
            "--max-context", "8192",
            "--prompt-batch", "128",
            "--threads", "2",
            "--no-draft",
            "--basinkv",
            "--basinkv-resident", "256",
            "--basinkv-pool-mib", "1",
            "--basinkv-hot-quant", "q8_0",
        ]
        p = subprocess.run(
            cmd_ref, input=f"GEN 1 temperature=0 {fmt(prompt)}\nQUIT\n",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=120,
        )
        assert p.returncode == 0, p.stderr
        toks = [int(l.split()[1]) for l in p.stdout.splitlines() if l.startswith("T ")]
        assert len(toks) == 1, p.stdout
        return toks[0]

    ref_a = single_token_basinkv(p2_a)
    ref_b = single_token_basinkv(p2_b)

    # Case A (--batch 3, no inactive slot to reclaim):
    # slot 0 = 7568 tok (472 sealed blks) + slot 1 = 10 tok (0 blks) + Piece 1 of p2_a = 128 tok (8 blks)
    # -> 480/481 blks (free=1). First step(seq0_busy=true) needs 2 blks -> must NOT drop seq 0;
    # ends slots 0 & 1 cleanly (BDONE 0/1 1 length), leaving seq 0 100% intact for Piece 2 & RESUME 140.
    cmd_a = [
        exe, "--model", model, "--serve",
        "--max-context", "8192",
        "--prompt-batch", "128",
        "--threads", "2",
        "--batch", "3",
        "--no-draft",
        "--basinkv",
        "--basinkv-resident", "256",
        "--basinkv-pool-mib", "1",
        "--basinkv-hot-quant", "q8_0",
    ]
    p0_a = [((i * 13 + 5) % 250) + 1 for i in range(7568)]
    script_a = (
        f"BGEN 0 20 temperature=0 {fmt(p0_a)}\n"
        f"BGEN 1 20 temperature=0 {fmt(p1_s)}\n"
        f"BGEN 2 2 temperature=0 {fmt(p2_a)}\n"
        f"GEN 1 temperature=0 {fmt(p2_a + [99])}\n"
        "QUIT\n"
    )
    proc = subprocess.Popen(cmd_a, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    out, err = proc.communicate(script_a, timeout=120)
    assert proc.returncode == 0, f"P0-A exited {proc.returncode}:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    out_lines = out.splitlines()
    assert not any(l.startswith("ERR ") for l in out_lines), f"P0-A unexpected ERR:\n{out}\nERR:\n{err}"
    assert any(l.startswith("BDONE 0 1 length ") for l in out_lines), f"P0-A expected BDONE 0 1 length:\n{out}\nERR:\n{err}"
    assert any(l.startswith("BDONE 1 1 length ") for l in out_lines), f"P0-A expected BDONE 1 1 length:\n{out}\nERR:\n{err}"
    assert "BasinKV paged cold pool exhausted before decode: need 2 blocks for 2 active seq(s), free=1" in err, err
    assert "BADM 2 1" in out_lines, f"P0-A BGEN 2 must complete cleanly:\n{out}\nERR:\n{err}"
    t_lines = [int(l.split()[1]) for l in out_lines if l.startswith("T ")]
    assert len(t_lines) >= 3 and t_lines[2] == ref_a, f"P0-A BGEN 2 token corrupted: got {t_lines}, expected T[2]={ref_a}"
    resumes = [int(l.split()[1]) for l in out_lines if l.startswith("RESUME ")]
    assert resumes == [0, 0, 0, 140], f"P0-A seq 0 prefix corruption detected: {resumes}\nOUT:\n{out}\nERR:\n{err}"

    # Case B (--batch 4, inactive finished slot 3 holds 19 blks):
    # slot 3 = 320 tok (19 blks, inactive) + slot 0 = 7264 tok (453 blks) + slot 1 = 10 tok (0 blks)
    # + Piece 1 of p2_b = 128 tok (8 blks) -> 480/481 blks (free=1). First step(seq0_busy=true) needs 2 blks,
    # MUST skip Tier 2 (seq 0) and reclaim Tier 3 (inactive slot 3, freeing 19 blks), so BT 0 & BT 1 succeed,
    # BGEN 2 produces exact baseline token ref_b, RESUME 148 succeeds, and slot 3 is no longer resumable.
    cmd_b = [
        exe, "--model", model, "--serve",
        "--max-context", "8192",
        "--prompt-batch", "128",
        "--threads", "2",
        "--batch", "4",
        "--no-draft",
        "--basinkv",
        "--basinkv-resident", "256",
        "--basinkv-pool-mib", "1",
        "--basinkv-hot-quant", "q8_0",
    ]
    p_idle = [((i * 7 + 2) % 250) + 1 for i in range(320)]
    p0_b = [((i * 13 + 5) % 250) + 1 for i in range(7264)]
    script_b = (
        f"BGEN 3 1 temperature=0 {fmt(p_idle)}\n"
        f"BGEN 0 20 temperature=0 {fmt(p0_b)}\n"
        f"BGEN 1 20 temperature=0 {fmt(p1_s)}\n"
        f"BGEN 2 2 temperature=0 {fmt(p2_b)}\n"
        f"GEN 1 temperature=0 {fmt(p2_b + [99])}\n"
        "QUIT\n"
    )
    proc_b = subprocess.Popen(cmd_b, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    out_b, err_b = proc_b.communicate(script_b, timeout=120)
    assert proc_b.returncode == 0, f"P0-B exited {proc_b.returncode}:\nSTDOUT:\n{out_b}\nSTDERR:\n{err_b}"
    out_b_lines = out_b.splitlines()
    assert not any(l.startswith("ERR ") for l in out_b_lines), f"P0-B unexpected ERR:\n{out_b}\nERR:\n{err_b}"
    assert "BADM 3 0" in out_b_lines and "BADM 0 1" in out_b_lines and "BADM 1 1" in out_b_lines and "BADM 2 1" in out_b_lines, out_b_lines
    assert any(l.startswith("BT 0 ") for l in out_b_lines) and any(l.startswith("BT 1 ") for l in out_b_lines), (
        f"P0-B expected BT 0 and BT 1 to succeed after Tier 3 reclamation:\n{out_b}\nERR:\n{err_b}"
    )
    assert not any(l.startswith("BDONE 0 1 length") for l in out_b_lines), f"P0-B unexpected early BDONE:\n{out_b}"
    assert "BasinKV paged cold pool exhausted" not in err_b, f"P0-B unexpected pool exhaustion:\n{err_b}"
    t_b = [int(l.split()[1]) for l in out_b_lines if l.startswith("T ")]
    assert len(t_b) >= 4 and t_b[3] == ref_b, f"P0-B BGEN 2 token corrupted: got {t_b}, expected T[3]={ref_b}"
    resumes_b = [int(l.split()[1]) for l in out_b_lines if l.startswith("RESUME ")]
    assert resumes_b == [0, 0, 0, 0, 148], f"P0-B expected intact seq 0 RESUME 148, got {resumes_b}\nOUT:\n{out_b}"


def test_basinkv_bco_tail_graceful_skip():
    """Fix 2 (P1): BCO tail engine.step() under tight BasinKV pool skips gracefully instead of killing the engine."""
    env = os.environ.copy()
    env["STRATA_FREEZE_EXPERTS"] = "1"
    cmd = [
        exe, "--model", model, "--serve",
        "--max-context", "8192",
        "--prompt-batch", "64",
        "--threads", "2",
        "--batch", "4",
        "--no-draft",
        "--basinkv",
        "--basinkv-resident", "256",
        "--basinkv-pool-mib", "1",
        "--basinkv-hot-quant", "q8_0",
    ]
    p0 = [((i * 11 + 3) % 250) + 1 for i in range(6240)]
    lead = [((i * 13 + 5) % 250) + 1 for i in range(10)]
    co2 = [((i * 19 + 7) % 250) + 1 for i in range(1441)]
    co3 = [((i * 29 + 3) % 250) + 1 for i in range(17)]
    follow = [((i * 23 + 1) % 250) + 1 for i in range(40)]
    script = (
        f"BGEN 0 20 temperature=0 {fmt(p0)}\n"
        f"BCO 2 {fmt(co2)}\n"
        f"BCO 3 {fmt(co3)}\n"
        f"BGEN 1 2 temperature=0 {fmt(lead)}\n"
        f"BGEN 2 2 temperature=0 {fmt(follow)}\n"
        "QUIT\n"
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    out, err = proc.communicate(script, timeout=120)
    assert proc.returncode == 0, f"P1 BCO test crashed/exited {proc.returncode}:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    out_lines = out.splitlines()
    assert not any(l.startswith("ERR ") for l in out_lines), f"unexpected ERR on graceful BCO skip:\n{out}\nERR:\n{err}"
    assert not any(l.startswith("BCOK ") for l in out_lines), f"BCOK must not be emitted when BCO tail skipped:\n{out}"
    assert "BCO tail skipped (" in err, f"expected BCO tail skip diagnostic in stderr:\n{err}"
    assert "BADM 0 1" in out_lines and "BADM 1 1" in out_lines and "BADM 2 1" in out_lines, (
        f"lead and follow-up BGEN must all succeed after graceful BCO tail skip:\n{out}\nERR:\n{err}"
    )


if "qwen" in os.path.basename(model).lower() and "q8_0" not in extra:
    test_basinkv_between_step_preserves_seq0()
    test_basinkv_bco_tail_graceful_skip()

print("batch_prefix_test: default-off parity + opt-in shared-prefix RESUME 260 during active batch passed")
