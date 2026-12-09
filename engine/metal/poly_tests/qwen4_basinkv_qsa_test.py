"""End-to-end Metal tests for Qwen4 --basinkv-qsa + summary-index skip (#557 + #591).

Exercises a synthetic 4-trunk + 1-MTP qwen4exp GGUF where trunk attention layers (blk.1, blk.3)
have QSA indexer weights (compress_ratio=4) while MTP draft blk.4 has compress_ratio=4 in metadata
WITHOUT indexer tensors (proving MTP is strictly excluded from QSA loading/allocation/selection).
"""
import math
import os
from pathlib import Path
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading

exe, build_dir = sys.argv[1:3]
build_dir = Path(build_dir)


def _gguf_str(s: str) -> bytes:
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def _pack_tensor_data(name, shape, gtype, norm=False):
    n = 1
    for d in shape:
        n *= d
    if norm:
        vals = [1.0] * n
    else:
        bias = float(sum(ord(c) for c in name) % 97) * 0.13
        vals = [0.04 * math.sin(float(i) * 0.079 + bias) for i in range(n)]
    if gtype == 0:  # F32
        return struct.pack(f'<{n}f', *vals)
    if gtype == 8:  # Q8_0 (32 values -> fp16 d + 32 int8)
        assert n % 32 == 0
        out = bytearray((n // 32) * 34)
        for b in range(n // 32):
            blk = vals[b * 32:(b + 1) * 32]
            amax = max(abs(v) for v in blk)
            d = amax / 127.0
            inv = (1.0 / d) if d > 0.0 else 0.0
            off = b * 34
            struct.pack_into('<e', out, off, d)
            for j, v in enumerate(blk):
                q = max(-127, min(127, int(round(v * inv))))
                out[off + 2 + j] = q & 0xFF
        return bytes(out)
    raise ValueError(f'unsupported synthetic type {gtype}')


def write_tiny_qwen4exp_qsa(path: Path, idx_block: int = 4) -> None:
    """Write a 4-trunk (2 GDN + 2 QSA attn) + 1-MTP synthetic qwen4exp GGUF.

    blk.0: GDN
    blk.1: Full Attn + QSA indexer (compress_ratio=idx_block)
    blk.2: GDN
    blk.3: Full Attn + QSA indexer (compress_ratio=idx_block)
    blk.4: MTP draft Full Attn (compress_ratio=4 in metadata, NO indexer tensors on purpose!)
    """
    arch = 'qwen4exp'
    n_blocks = 5
    rec_list = [1, 0, 1, 0, 0]
    compress_ratios = [0, idx_block, 0, idx_block, 4]
    idx_top_k = max(16, idx_block * 4)
    kvs = [
        ('general.architecture', 8, arch),
        (f'{arch}.block_count', 4, n_blocks),
        (f'{arch}.embedding_length', 4, 256),
        (f'{arch}.vocab_size', 4, 256),
        (f'{arch}.attention.layer_norm_rms_epsilon', 6, 1e-5),
        (f'{arch}.expert_count', 4, 4),
        (f'{arch}.expert_used_count', 4, 2),
        (f'{arch}.expert_feed_forward_length', 4, 256),
        (f'{arch}.expert_shared_feed_forward_length', 4, 256),
        (f'{arch}.hyper_connection.count', 4, 4),
        (f'{arch}.hyper_connection.low_rank', 4, 256),
        (f'{arch}.attention.head_count', 4, 4),
        (f'{arch}.attention.head_count_kv', 4, 2),
        (f'{arch}.attention.key_length', 4, 64),
        (f'{arch}.attention.value_length', 4, 64),
        (f'{arch}.attention.indexer.head_count', 4, 2),
        (f'{arch}.attention.indexer.key_length', 4, 64),
        (f'{arch}.attention.indexer.top_k', 4, idx_top_k),
        (f'{arch}.ssm.state_size', 4, 64),
        (f'{arch}.ssm.group_count', 4, 2),
        (f'{arch}.ssm.time_step_rank', 4, 4),
        (f'{arch}.ssm.inner_size', 4, 256),
        (f'{arch}.ssm.conv_kernel', 4, 4),
        (f'{arch}.rope.freq_base', 6, 10000.0),
        (f'{arch}.attention.recurrent_layers', 9, (4, rec_list)),
        (f'{arch}.attention.compress_ratios', 9, (4, compress_ratios)),
        (f'{arch}.nextn_predict_layers', 4, 1),
    ]

    specs = [
        ('token_embd.weight', (256, 256), 8, False),
        ('output_hc_norm.weight', (1024,), 0, True),
        ('output_hc_down.weight', (1024, 256), 8, False),
        ('output_hc_up.weight', (256, 1024), 8, False),
        ('output.weight', (256, 256), 8, False),
    ]

    for il in range(n_blocks):
        p = f'blk.{il}.'
        specs += [
            (p + 'hc_attn_norm.weight', (1024,), 0, True),
            (p + 'hc_attn_down_inject.weight', (1024, 260), 8, False),
            (p + 'hc_attn_up.weight', (256, 1024), 8, False),
            (p + 'hc_ffn_norm.weight', (1024,), 0, True),
            (p + 'hc_ffn_down_inject.weight', (1024, 260), 8, False),
            (p + 'hc_ffn_up.weight', (256, 1024), 8, False),
        ]
        if rec_list[il]:
            specs += [
                (p + 'attn_qkv_gate.weight', (256, 768), 8, False),
                (p + 'ssm_beta_alpha.weight', (256, 8), 8, False),
                (p + 'ssm_conv1d.weight', (4, 512), 0, False),
                (p + 'ssm_dt.bias', (4,), 0, False),
                (p + 'ssm_a', (4,), 0, False),
                (p + 'ssm_norm.weight', (64,), 0, True),
                (p + 'ssm_out.weight', (256, 256), 8, False),
            ]
        else:
            specs += [
                (p + 'attn_q.weight', (256, 512), 8, False),
                (p + 'attn_k.weight', (256, 128), 8, False),
                (p + 'attn_v.weight', (256, 128), 8, False),
                (p + 'attn_q_norm.weight', (64,), 0, True),
                (p + 'attn_k_norm.weight', (64,), 0, True),
                (p + 'attn_output.weight', (256, 256), 8, False),
            ]
            # Trunk QSA layers (blk.1, blk.3) have indexer weights; MTP blk.4 deliberately omits them.
            if il < 4:
                specs += [
                    (p + 'indexer.q_proj.weight', (256, 128), 8, False),
                    (p + 'indexer.k_proj.weight', (256, 64), 8, False),
                    (p + 'indexer.q_norm.weight', (64,), 0, True),
                    (p + 'indexer.k_norm.weight', (64,), 0, True),
                ]
        if il == 4:
            specs += [
                (p + 'nextn.eh_proj.weight', (512, 256), 8, False),
                (p + 'nextn.enorm.weight', (256,), 0, True),
                (p + 'nextn.hnorm.weight', (1024,), 0, True),
                (p + 'nextn.hc_head_norm.weight', (1024,), 0, True),
                (p + 'nextn.hc_head_down.weight', (1024, 256), 8, False),
                (p + 'nextn.hc_head_up.weight', (256, 1024), 8, False),
            ]
        specs += [
            (p + 'ffn_gate_inp.weight', (256, 4), 0, False),
            (p + 'ffn_gate_shexp.weight', (256, 256), 8, False),
            (p + 'ffn_up_shexp.weight', (256, 256), 8, False),
            (p + 'ffn_down_shexp.weight', (256, 256), 8, False),
            (p + 'ffn_gate_inp_shexp.weight', (256,), 0, False),
            (p + 'ffn_gate_up_exps.weight', (256, 512, 4), 8, False),
            (p + 'ffn_down_exps.weight', (256, 256, 4), 8, False),
        ]

    payloads, offsets = [], []
    cur = 0
    for name, shape, gtype, is_norm in specs:
        data = _pack_tensor_data(name, shape, gtype, is_norm)
        offsets.append(cur)
        payloads.append(data)
        cur = (cur + len(data) + 31) & ~31

    buf = bytearray()
    buf += b'GGUF'
    buf += struct.pack('<IQQ', 3, len(specs), len(kvs))
    for k, vtype, val in kvs:
        buf += _gguf_str(k)
        buf += struct.pack('<I', vtype)
        if vtype == 4:
            buf += struct.pack('<I', val)
        elif vtype == 6:
            buf += struct.pack('<f', val)
        elif vtype == 8:
            buf += _gguf_str(val)
        elif vtype == 9:
            et, items = val
            buf += struct.pack('<IQ', et, len(items))
            for x in items:
                buf += struct.pack('<I', x)
    for (name, shape, gtype, _), off in zip(specs, offsets):
        buf += _gguf_str(name)
        buf += struct.pack('<I', len(shape))
        for d in shape:
            buf += struct.pack('<Q', d)
        buf += struct.pack('<IQ', gtype, off)
    pad = (-len(buf)) & 31
    buf += b'\x00' * pad
    for data in payloads:
        buf += data
        p = (-len(data)) & 31
        if p:
            buf += b'\x00' * p
    path.write_bytes(buf)


def fmt_ids(ids):
    return ','.join(str(x) for x in ids)


def run_cli(model, tokens, *options, expect_err=None, env=None):
    cmd = [
        exe, '--model', str(model), '--tokens', fmt_ids(tokens),
        '--max-new', '12', '--max-context', '512', '--prompt-batch', '64',
        '--threads', '2', '--vram-reserve-mib', '0', *options,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=90, env=env)
    if expect_err is not None:
        assert res.returncode != 0 and expect_err in res.stderr, (
            f'expected error {expect_err!r}, got rc={res.returncode}\nstderr:\n{res.stderr}')
    else:
        assert res.returncode == 0, f'rc={res.returncode}\ncmd={cmd}\nstderr:\n{res.stderr}'
    return res.stdout, res.stderr


def start_serve(model: Path, *options, env=None):
    use_env = dict(os.environ if env is None else env)
    use_env['STRATA_FREEZE_EXPERTS'] = '1'
    cmd = [
        exe, '--model', str(model), '--serve',
        '--max-context', '512', '--prompt-batch', '64', '--threads', '2', '--vram-reserve-mib', '0',
        '--conversation-cache-mib', '0', '--conversation-cache-min-free-mib', '0',
        *options,
    ]
    log = tempfile.TemporaryFile(mode='w+')
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                            text=True, bufsize=1, env=use_env)
    lines = queue.Queue()

    def reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    return proc, lines, log


def read_until(lines, pred, allow_serr=False, timeout=60.0):
    buf = []
    while True:
        line = lines.get(timeout=timeout)
        assert line is not None, f'engine exited early; saw {buf}'
        if not allow_serr:
            assert not line.startswith('ERR') and not line.startswith('SERR'), f'unexpected error: {line}; saw {buf}'
        buf.append(line)
        if pred(line):
            return buf


def stop_serve(proc, log) -> str:
    try:
        if proc.poll() is None and proc.stdin is not None:
            proc.stdin.write('QUIT\n')
            proc.stdin.flush()
            proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.seek(0)
        stderr_txt = log.read()
        log.close()
    return stderr_txt


with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    q4_qsa = tmp_dir / 'tiny-qwen4exp-qsa.gguf'
    write_tiny_qwen4exp_qsa(q4_qsa)
    q35_model = build_dir / 'tiny-qwen35moe.gguf'

    LONG_PROMPT = [((i * 19 + 7) % 240) + 1 for i in range(300)]   # > 256 resident_tokens!
    SYS_282 = [((i * 37 + 11) % 240) + 1 for i in range(282)]      # > 256 resident_tokens & non-multiple of 4!
    SUF_A = [((i * 13 + 3) % 240) + 1 for i in range(20)]
    SUF_B = [((i * 17 + 5) % 240) + 1 for i in range(20)]
    NOISE_40 = [((i * 29 + 9) % 240) + 1 for i in range(40)]

    # 1) Fast-fail validation: --basinkv-qsa without --basinkv, on non-qwen4exp model, and non-divisor/oversized idx_block
    run_cli(q4_qsa, [1, 2, 3, 4], '--no-draft', '--basinkv-qsa',
            expect_err='--basinkv-qsa requires --basinkv')
    assert q35_model.exists(), f'missing fixture {q35_model}'
    run_cli(q35_model, [1, 2, 3, 4], '--no-draft', '--basinkv', '--basinkv-resident', '256', '--basinkv-qsa',
            expect_err='--basinkv-qsa is supported only for Qwen4 (qwen4exp) models')
    for bad_idx_block in (6, 24):
        bad_qsa = tmp_dir / f'tiny-qwen4exp-qsa-idx{bad_idx_block}.gguf'
        write_tiny_qwen4exp_qsa(bad_qsa, idx_block=bad_idx_block)
        run_cli(bad_qsa, [1, 2, 3, 4], '--no-draft', '--basinkv', '--basinkv-resident', '256', '--basinkv-qsa',
                expect_err='multiple of QSA idx_block')

    # 2) Default opt-in invariant: --basinkv without --basinkv-qsa works and does NOT enable QSA
    _, err_noqsa = run_cli(q4_qsa, LONG_PROMPT, '--window', '2', '--basinkv', '--basinkv-resident', '256')
    assert 'BasinKV-QSA' not in err_noqsa, err_noqsa

    # 3) Single-seq --basinkv --basinkv-qsa at long context (> 256 resident):
    #    (a) With MTP draft (blk.4 lacks indexer tensors -> proves MTP exclusion + summary_first_layer=2)
    out_qsa1, err_qsa1 = run_cli(
        q4_qsa, LONG_PROMPT, '--window', '2', '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256')
    out_qsa2, _ = run_cli(
        q4_qsa, LONG_PROMPT, '--window', '2', '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256')
    assert 'Qwen4 BasinKV-QSA: trunk indexer resident' in err_qsa1, err_qsa1
    assert 'summary_first_layer=2' in err_qsa1, err_qsa1
    assert out_qsa1 == out_qsa2, 'single-seq BasinKV-QSA with MTP draft must be deterministic'

    #    (b) With --no-draft + --basinkv-paged + --basinkv-hot-quant q8_0 + --basinkv-index sphere + wht_int4
    #        (all 2 layers skipped -> summary_first_layer=2 == n_layers, idx == d_wht_signs only!)
    _, err_nodraft = run_cli(
        q4_qsa, LONG_PROMPT, '--no-draft', '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')
    assert 'summary_first_layer=2' in err_nodraft and 'hot=q8_0, pool=paged' in err_nodraft, err_nodraft

    #    (c) With MTP draft + paged + q8_0 hot + sphere + partial GPU expert cache (exercises Metal Doorbell)
    partial_env = dict(os.environ, STRATA_GPU_EXPERTS='8')
    _, err_mtp_combo = run_cli(
        q4_qsa, LONG_PROMPT, '--window', '2', '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4',
        env=partial_env)
    assert 'summary_first_layer=2' in err_mtp_combo and 'hot=q8_0, pool=paged' in err_mtp_combo, err_mtp_combo

    # 4) Multi-seq --batch 2 + --check-batch 2 + --check-stagger at long context (> 256 resident):
    #    (a) --no-draft + paged + q8_0 hot + sphere
    _, err_b2_nodraft = run_cli(
        q4_qsa, LONG_PROMPT, '--no-draft', '--batch', '2', '--check-batch', '2', '--check-stagger',
        '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')
    assert 'summary_first_layer=2' in err_b2_nodraft and 'hot=q8_0, pool=paged' in err_b2_nodraft, err_b2_nodraft

    #    (b) --batch-mtp on + partial GPU expert cache (exact parity with --defer-rank -1 and with bell=0 --defer-rank 0)
    _, err_b2_mtp = run_cli(
        q4_qsa, LONG_PROMPT, '--window', '2', '--batch', '2', '--check-batch', '2', '--check-stagger',
        '--batch-mtp', 'on', '--defer-rank', '-1',
        '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4',
        env=partial_env)
    assert 'check-batch: --batch-mtp:' in err_b2_mtp and 'summary_first_layer=2' in err_b2_mtp, err_b2_mtp

    _, err_b2_mtp_nb = run_cli(
        q4_qsa, LONG_PROMPT, '--window', '2', '--batch', '2', '--check-batch', '2', '--check-stagger',
        '--batch-mtp', 'on', '--defer-rank', '0',
        '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4',
        env=dict(partial_env, STRATA_METAL_BELL='0'))
    assert 'check-batch: --batch-mtp:' in err_b2_mtp_nb and 'summary_first_layer=2' in err_b2_mtp_nb, err_b2_mtp_nb

    #    (c) Direct Chunked Metal Doorbell (--defer-rank 0 + --batch-mtp on + STRATA_GPU_EXPERTS=8) concurrent
    #        long-context BGEN determinism check (note: --defer-rank 0 applies 1-layer expert deferral in Direct
    #        Chunked Doorbell step(), whereas solo non-recorded direct_ eval() does not defer, so verify via
    #        concurrent BGEN execution & determinism across two runs).
    bell_flags = (
        '--window', '2', '--batch', '2', '--batch-mtp', 'on', '--defer-rank', '0',
        '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4',
    )
    bell_runs = []
    for _ in range(2):
        proc, lines, log = start_serve(q4_qsa, *bell_flags, env=partial_env)
        try:
            read_until(lines, lambda l: l.startswith('READY '))
            proc.stdin.write(
                f'BGEN 0 12 temperature=0 {fmt_ids(SYS_282 + SUF_A)}\n'
                f'BGEN 1 12 temperature=0 {fmt_ids(SYS_282 + SUF_B)}\n'
            )
            proc.stdin.flush()
            toks = {0: [], 1: []}
            done_set = set()
            cur_slot = -1
            while len(done_set) < 2:
                line = lines.get(timeout=90)
                assert line is not None and not line.startswith('ERR') and not line.startswith('SERR'), line
                if line.startswith('BADM '):
                    parts = line.split()
                    s = int(parts[1])
                    if parts[2] == '0':
                        done_set.add(s)
                elif line.startswith('T '):
                    cur_slot += 1
                    toks[cur_slot].append(int(line.split()[1]))
                elif line.startswith('BT '):
                    parts = line.split()
                    toks[int(parts[1])].append(int(parts[2]))
                elif line.startswith('BDONE '):
                    done_set.add(int(line.split()[1]))
            assert len(toks[0]) == 12 and len(toks[1]) == 12, toks
            bell_runs.append(toks)
        finally:
            bell_err = stop_serve(proc, log)
            assert 'summary_first_layer=2' in bell_err and 'hot=q8_0, pool=paged' in bell_err, bell_err
    assert bell_runs[0] == bell_runs[1], f'Direct Chunked Metal Doorbell QSA batch-mtp non-deterministic: {bell_runs}'

    # 5) Conversation cache SAVE / RESTORE round-trip (non-multiple-of-4 length=290 -> idx_pool + idx_raw_ring tail)
    #    + row_format_tag rejection across QSA vs non-QSA sessions!
    sess_qsa = tmp_dir / 'session_qsa.bin'
    sess_noqsa = tmp_dir / 'session_noqsa.bin'
    prompt_290 = LONG_PROMPT[:290]   # 290 % 4 == 2 -> 72 complete idx_pool blocks + 2-token idx_raw_ring tail
    follow_306 = prompt_290 + SUF_A[:16]

    qsa_serve_flags = ('--no-draft', '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
                       '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')
    noqsa_serve_flags = ('--no-draft', '--basinkv', '--basinkv-resident', '256',
                         '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')

    proc, lines, log = start_serve(q4_qsa, *qsa_serve_flags)
    try:
        read_until(lines, lambda l: l.startswith('READY '))
        proc.stdin.write(f'GEN 1 temperature=0 {fmt_ids(prompt_290)}\n')
        proc.stdin.flush()
        gen0 = read_until(lines, lambda l: l.startswith('DONE '))
        t0 = [int(l.split()[1]) for l in gen0 if l.startswith('T ')]
        assert len(t0) == 1, gen0
        # Save session at 290 tokens (290 % 4 == 2 -> 72 complete idx_pool blocks + 2-token idx_raw_ring tail!)
        proc.stdin.write(f'SAVE {sess_qsa}\n')
        proc.stdin.flush()
        saved = read_until(lines, lambda l: l.startswith('SAVED '))
        assert any(l.startswith('SAVED 290 ') for l in saved), saved

        # Continue from saved conversation (exact prefix = prompt_290 + SUF_A[:16])
        cont_prompt = prompt_290 + t0 + SUF_A[:16]
        proc.stdin.write(f'GEN 10 temperature=0 {fmt_ids(cont_prompt)}\n')
        proc.stdin.flush()
        gen_cont = read_until(lines, lambda l: l.startswith('DONE '))
        expected_cont_toks = [int(l.split()[1]) for l in gen_cont if l.startswith('T ')]
        assert len(expected_cont_toks) == 10, gen_cont
    finally:
        stop_serve(proc, log)

    # Restore in a fresh --basinkv --basinkv-qsa process and verify identical continuation tokens
    proc, lines, log = start_serve(q4_qsa, *qsa_serve_flags)
    try:
        read_until(lines, lambda l: l.startswith('READY '))
        proc.stdin.write(f'RESTORE {sess_qsa}\n')
        proc.stdin.flush()
        restored = read_until(lines, lambda l: l.startswith('RESTORED '))
        assert any(l.startswith('RESTORED 290 ') for l in restored), restored
        proc.stdin.write(f'GEN 10 temperature=0 {fmt_ids(cont_prompt)}\n')
        proc.stdin.flush()
        gen_res = read_until(lines, lambda l: l.startswith('DONE '))
        assert any(l == 'RESUME 290' for l in gen_res), gen_res
        restored_cont_toks = [int(l.split()[1]) for l in gen_res if l.startswith('T ')]
        assert restored_cont_toks == expected_cont_toks, (
            f'QSA session restore mismatch: {restored_cont_toks} != {expected_cont_toks}')
    finally:
        stop_serve(proc, log)

    # Cross-mode rejection 1: QSA session rejected by non-QSA --basinkv process (row_format_tag :qsa)
    proc, lines, log = start_serve(q4_qsa, *noqsa_serve_flags)
    try:
        read_until(lines, lambda l: l.startswith('READY '))
        proc.stdin.write(f'RESTORE {sess_qsa}\n')
        proc.stdin.flush()
        rej1 = read_until(lines, lambda l: l.startswith('SERR ') or l.startswith('RESTORED '), allow_serr=True)
        assert any(l.startswith('SERR ') for l in rej1), f'expected SERR rejecting QSA session on non-QSA: {rej1}'
        # Also save a non-QSA session for cross-mode rejection 2
        proc.stdin.write(f'GEN 1 temperature=0 {fmt_ids(prompt_290)}\n')
        proc.stdin.flush()
        read_until(lines, lambda l: l.startswith('DONE '))
        proc.stdin.write(f'SAVE {sess_noqsa}\n')
        proc.stdin.flush()
        read_until(lines, lambda l: l.startswith('SAVED '))
    finally:
        stop_serve(proc, log)

    # Cross-mode rejection 2: non-QSA session rejected by QSA --basinkv --basinkv-qsa process
    proc, lines, log = start_serve(q4_qsa, *qsa_serve_flags)
    try:
        read_until(lines, lambda l: l.startswith('READY '))
        proc.stdin.write(f'RESTORE {sess_noqsa}\n')
        proc.stdin.flush()
        rej2 = read_until(lines, lambda l: l.startswith('SERR ') or l.startswith('RESTORED '), allow_serr=True)
        assert any(l.startswith('SERR ') for l in rej2), f'expected SERR rejecting non-QSA session on QSA: {rej2}'
    finally:
        stop_serve(proc, log)

    # 6) CoW shared-prefix mount under --basinkv-paged --basinkv-qsa (Option A QSA idx_pool sidecar!):
    #    Verify CoW-mounted B.idx_pool + KV produce the EXACT same tokens as fresh prefill for PROMPT_B > 256 tok!
    cow_flags = (
        '--no-draft', '--batch', '2',
        '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4',
    )
    prompt_a = SYS_282 + SUF_A
    prompt_b = SYS_282 + SUF_B

    # 6a: Fresh prefill baseline for prompt_b (--shared-prefix-mib 0)
    proc, lines, log = start_serve(q4_qsa, *cow_flags, '--shared-prefix-mib', '0')
    try:
        read_until(lines, lambda l: l.startswith('READY '))
        proc.stdin.write(f'BGEN 0 12 temperature=0 {fmt_ids(prompt_b)}\n')
        proc.stdin.flush()
        adm = read_until(lines, lambda l: l.startswith('BADM 0 '))
        fresh_b = [int(l.split()[1]) for l in adm if l.startswith('T ')]
        if adm[-1] == 'BADM 0 1':
            rest = read_until(lines, lambda l: l.startswith('BDONE 0 '))
            fresh_b += [int(l.split()[2]) for l in rest if l.startswith('BT 0 ')]
        assert len(fresh_b) == 12, fresh_b
    finally:
        stop_serve(proc, log)

    # 6b: CoW capture on prompt_a (prefix_at=282, non-multiple of 4 -> tests Option A idx_pool sidecar + idx_raw_ring tail!),
    #     wipe seq 0 with NOISE_40, CoW mount on prompt_b (prefix_at=282)
    proc, lines, log = start_serve(q4_qsa, *cow_flags, '--shared-prefix-mib', '64')
    try:
        read_until(lines, lambda l: l.startswith('READY '))
        proc.stdin.write(
            f'BGEN 0 24 temperature=0 prefix_at=282 {fmt_ids(prompt_a)}\n'
            f'BGEN 1 1 temperature=0 {fmt_ids(NOISE_40)}\n'
            f'BGEN 1 12 temperature=0 prefix_at=282 {fmt_ids(prompt_b)}\n'
        )
        proc.stdin.flush()
        slot_toks = {0: [], 1: []}
        bgen_resumes = []
        bgen_first = []
        cur_idx = -1
        bdone_count = 0
        # Wait until slot 0 and the second slot 1 request (3 BGENs total; noise has max_new=1 -> BADM 1 0) finish
        badms = 0
        slot0_done = False
        slot1_b_done = False
        while not (slot0_done and slot1_b_done):
            line = lines.get(timeout=90)
            assert line is not None, 'engine exited early during CoW test'
            assert not line.startswith('ERR') and not line.startswith('SERR'), line
            if line.startswith('RESUME '):
                cur_idx += 1
                bgen_resumes.append(int(line.split()[1]))
            elif line.startswith('T '):
                bgen_first.append((cur_idx, int(line.split()[1])))
            elif line.startswith('BADM '):
                badms += 1
                parts = line.split()
                if badms == 3 and parts[2] == '0':
                    slot1_b_done = True
            elif line.startswith('BT '):
                parts = line.split()
                slot_toks[int(parts[1])].append(int(parts[2]))
            elif line.startswith('BDONE '):
                parts = line.split()
                s = int(parts[1])
                if s == 0:
                    slot0_done = True
                elif s == 1 and badms >= 3:
                    slot1_b_done = True
                bdone_count += 1
    finally:
        cow_stderr = stop_serve(proc, log)

    assert '[CoW]' in cow_stderr, f'expected [CoW] shared-prefix mount in stderr:\n{cow_stderr}'
    assert len(bgen_resumes) == 3 and bgen_resumes[2] == 282, (
        f'expected RESUME 282 for CoW prompt_b, got {bgen_resumes}\nstderr:\n{cow_stderr}')
    first_b = [tok for idx, tok in bgen_first if idx == 2]
    cow_b = first_b + slot_toks[1]
    assert cow_b == fresh_b, f'CoW-mounted QSA output mismatch: {cow_b} != {fresh_b}\nstderr:\n{cow_stderr}'

    # 7) Combined Track B (--draft-vocab-file) x Track C (--basinkv --basinkv-qsa --basinkv-paged --basinkv-hot-quant q8_0 --basinkv-index sphere):
    #    Exercise zero-copy indexed-row MTP draft vocab alongside BasinKV-QSA on both single-stream (--window 2) and --batch 2 --batch-mtp on.
    draft_vocab = tmp_dir / 'draft_vocab_64.bin'
    curated_ids = [((i * 37 + 13) % 256) for i in range(64)]
    assert len(set(curated_ids)) == 64 and max(curated_ids) < 256
    draft_vocab.write_bytes(struct.pack('<64i', *curated_ids))
    seam_flags = (
        '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4',
        '--draft-vocab-file', str(draft_vocab),
    )
    out_seam_ref, _ = run_cli(
        q4_qsa, LONG_PROMPT, '--no-draft',
        '--basinkv', '--basinkv-qsa', '--basinkv-resident', '256',
        '--basinkv-paged', '--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')
    out_seam_solo, err_seam_solo = run_cli(q4_qsa, LONG_PROMPT, '--window', '2', *seam_flags)
    assert 'MTP curated draft vocab (64/256 rows' in err_seam_solo, err_seam_solo
    assert 'Qwen4 BasinKV-QSA: trunk indexer resident' in err_seam_solo, err_seam_solo
    assert 'summary_first_layer=2' in err_seam_solo and 'hot=q8_0, pool=paged' in err_seam_solo, err_seam_solo
    assert out_seam_solo == out_seam_ref, (
        f'Track B x Track C solo MTP output mismatch vs no-draft baseline:\n{out_seam_solo!r}\n!=\n{out_seam_ref!r}')

    _, err_seam_batch = run_cli(
        q4_qsa, LONG_PROMPT, '--window', '2', '--batch', '2', '--check-batch', '2', '--check-stagger',
        '--batch-mtp', 'on', *seam_flags)
    assert 'MTP curated draft vocab (64/256 rows' in err_seam_batch, err_seam_batch
    assert 'summary_first_layer=2' in err_seam_batch and 'hot=q8_0, pool=paged' in err_seam_batch, err_seam_batch

    # 8) Combined Track B (--draft-vocab-file) x Track C (--basinkv-qsa) x P3 direct-chunked Metal Doorbell
    #    (partial-cache STRATA_GPU_EXPERTS=8, --defer-rank 0, STRATA_METAL_BELL_CHUNK=1):
    #    - 8a: Short prompt tail (len=5, 1 < n < kStageRows) proves Qwen4::can_direct_bell(n) prevents
    #          append_prefill_chunk_seq_f32() deadlock inside metal_bell_in_pass(), matching host bell=0!
    #    - 8b: Long prompt (> 256, non-multiple of 64 tail) exercises direct-chunked bell_defer_ windows
    #          across pos + n > res with QSA selection, matching host bell=0 output!
    #    - 8c: Batch-2 --batch-mtp on with partial-cache direct-chunked bell_defer_ + QSA + curated vocab.
    host_env = dict(os.environ, STRATA_GPU_EXPERTS='8', STRATA_METAL_BELL='0')
    bell_env = dict(os.environ, STRATA_GPU_EXPERTS='8', STRATA_METAL_BELL_CHUNK='1')
    bell_env.pop('STRATA_METAL_BELL', None)

    SHORT_TAIL_PROMPT = [1, 2, 3, 4, 5]
    out_short_host, _ = run_cli(q4_qsa, SHORT_TAIL_PROMPT, '--window', '2', '--defer-rank', '0', *seam_flags, env=host_env)
    out_short_bell, err_short_bell = run_cli(
        q4_qsa, SHORT_TAIL_PROMPT, '--window', '2', '--defer-rank', '0', *seam_flags, env=bell_env)
    assert out_short_bell == out_short_host, (
        f'short prompt tail direct-bell x BasinKV-QSA mismatch:\n{out_short_bell!r}\n!=\n{out_short_host!r}\n'
        f'stderr:\n{err_short_bell}')

    out_long_host, _ = run_cli(q4_qsa, LONG_PROMPT, '--window', '2', '--defer-rank', '0', *seam_flags, env=host_env)
    out_long_bell, err_long_bell = run_cli(
        q4_qsa, LONG_PROMPT, '--window', '2', '--defer-rank', '0', *seam_flags, env=bell_env)
    assert out_long_bell == out_long_host, (
        f'long prompt direct-bell x BasinKV-QSA mismatch:\n{out_long_bell!r}\n!=\n{out_long_host!r}\n'
        f'stderr:\n{err_long_bell}')

    _, err_bell_batch = run_cli(
        q4_qsa, LONG_PROMPT, '--window', '2', '--defer-rank', '0',
        '--batch', '2', '--check-batch', '2', '--check-stagger', '--batch-mtp', 'on',
        *seam_flags, env=bell_env)
    assert 'MTP curated draft vocab (64/256 rows' in err_bell_batch, err_bell_batch
    assert 'summary_first_layer=2' in err_bell_batch and 'hot=q8_0, pool=paged' in err_bell_batch, err_bell_batch

print('Qwen4 Metal BasinKV-QSA E2E: validation, opt-in default, single-seq (MTP + no-draft + paged/q8_0/sphere), '
      'batch-2 + batch-mtp doorbell, SAVE/RESTORE + row_format_tag rejection, paged CoW prefix mount, '
      'Track B x Track C (--draft-vocab-file x --basinkv-qsa), and P3 direct-chunked bell_defer_ seam ALL PASSED')
