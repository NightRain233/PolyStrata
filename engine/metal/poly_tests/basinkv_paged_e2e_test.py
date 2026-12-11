"""End-to-end Metal test for the opt-in paged shared BasinKV cold pool (--basinkv-pool-mib / --basinkv-paged).

Reuses basinkv_batch_qsa_test.py's synthetic qwen4exp writer and its run/serve helpers. Prompts are longer than
--basinkv-resident 256, so cold blocks are flushed and gathered. Checks:
  1) misconfiguration messages;
  2) paged answers == static answers (qwen35moe and qwen4exp; fp16 and q8_0/sphere/wht_int4; graphs and launches);
  3) --batch 2 --check-batch with the paged pool;
  4) served BGEN with two concurrent long requests == their solo answers;
  5) an exhausted pool refuses a prompt or ends the step's answers with `length`, and the engine goes on;
  6) the shared-prefix cache: CoW capture, mount, the file in --shared-prefix-dir, restart and hydrate;
  7) --basinkv-qsa with CoW prefixes (two sequences mounting one snapshot);
  8) a snapshot evicted under pool pressure falls back to its file or to reading the prefix again.
"""
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading

_helpers = Path(__file__).with_name('basinkv_batch_qsa_test.py').read_text()
exec(compile(_helpers.split('\nwith tempfile.TemporaryDirectory() as tmp:')[0], 'basinkv_batch_qsa_test.py', 'exec'))


def serve_until(model, options, commands, n_end, then):
    """--serve over `commands` until `n_end` lines BDONE/ERR were seen, then `then` and QUIT.
    Returns (rc, stdout lines, stderr)."""
    cmd = [exe, '--model', str(model), '--serve', '--prompt-batch', '64', '--threads', '2', '--vram-reserve-mib', '0',
           '--conversation-cache-mib', '0', '--conversation-cache-min-free-mib', '0', *options]
    log = tempfile.TemporaryFile(mode='w+')
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    lines = queue.Queue()
    threading.Thread(target=lambda: ([lines.put(l.rstrip()) for l in proc.stdout], lines.put(None)), daemon=True).start()
    out = []
    try:
        proc.stdin.write(commands)
        proc.stdin.flush()
        ended = 0
        while ended < n_end:
            line = lines.get(timeout=120)
            assert line is not None, f'engine ended early; saw {out}'
            out.append(line)
            if line.startswith('BDONE ') or line.startswith('ERR '):
                ended += 1
        proc.stdin.write(then + 'QUIT\n')
        proc.stdin.flush()
        rc = proc.wait(timeout=60)
        while (line := lines.get(timeout=30)) is not None:
            out.append(line)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.seek(0)
        err = log.read()
        log.close()
    return rc, [l for l in out if not l.startswith('SESSION ') and not l.startswith('BT ')], err

with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    q4 = tmp_dir / 'tiny-qwen4exp-qsa.gguf'
    write_tiny_qwen4exp_qsa(q4)
    q35 = build_dir / 'tiny-qwen35moe.gguf'
    assert q35.exists(), f'missing fixture {q35}'

    LONG = [((i * 19 + 7) % 240) + 1 for i in range(300)]
    SYS = [((i * 37 + 11) % 240) + 1 for i in range(282)]
    SUF_A = [((i * 13 + 3) % 240) + 1 for i in range(20)]
    SUF_B = [((i * 17 + 5) % 240) + 1 for i in range(20)]
    RES = ('--basinkv-resident', '256')
    Q8_SPHERE = ('--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')
    PAGED = ('--basinkv-paged',)
    POOL = ('--basinkv-pool-mib', '1')

    # 1) Misconfiguration
    run_cli(q35, [1, 2, 3, 4], '--no-draft', '--basinkv-paged', expect_err='--basinkv-pool-mib/--basinkv-paged requires --basinkv')
    run_cli(q35, [1, 2, 3, 4], '--no-draft', '--basinkv', '--basinkv-pool-mib', 'lots',
            expect_err='--basinkv-pool-mib lots: expected 0, off, auto or a positive number of MiB')
    _, err = run_cli(q35, [1, 2, 3, 4], '--no-draft', '--basinkv', *RES, '--basinkv-pool-mib', 'off')
    assert 'paged cold pool' not in err, err

    # 2) Paged == static, past the hot slab. The fixtures must really have a full-attention BasinKV layer.
    for model, opts in (
        (q35, ('--no-draft', '--basinkv', *RES)),
        (q35, ('--no-draft', '--basinkv', *RES, *Q8_SPHERE)),
        (q35, ('--no-draft', '--no-graphs', '--basinkv', *RES)),
        (q4, ('--no-draft', '--basinkv', *RES)),
        (q4, ('--no-draft', '--basinkv', *RES, *Q8_SPHERE)),
        (q4, ('--window', '2', '--basinkv', *RES)),
        (q4, ('--no-draft', '--basinkv', '--basinkv-qsa', *RES)),
    ):
        want, err = run_cli(model, LONG, *opts)
        assert 'attn layers' in err and 'paged cold pool' not in err, err
        for paged in (PAGED, POOL):
            got, err = run_cli(model, LONG, *opts, *paged)
            assert 'BasinKV paged cold pool' in err, err
            assert got == want, f'paged answer differs from static ({model.name} {opts} {paged}):\n{got!r}\n!=\n{want!r}'

    # 3) --batch 2: every batched sequence gives its solo answer with the paged pool
    for model, opts in (
        (q35, ('--no-draft', '--basinkv', *RES, *PAGED)),
        (q35, ('--no-draft', '--basinkv', *RES, *Q8_SPHERE, *PAGED)),
        (q4, ('--no-draft', '--basinkv', *RES, *PAGED)),
        (q4, ('--no-draft', '--basinkv', '--basinkv-qsa', *RES, *PAGED)),
    ):
        _, err = run_cli(model, LONG, '--batch', '2', '--check-batch', '2', '--check-stagger', *opts)
        assert_check_batch(err, 12)

    # 4) Served batch: two concurrent long requests give exactly their solo answers (static and paged alike)
    for model in (q35, q4):
        opts = ('--no-draft', '--basinkv', *RES)
        pa, pb = SYS + SUF_A, SYS + SUF_B
        solo_a = batch_tokens(serve(model, ('--batch', '2', *opts), f'BGEN 0 12 temperature=0 {fmt_ids(pa)}\n', 1)[0])[0]
        solo_b = batch_tokens(serve(model, ('--batch', '2', *opts), f'BGEN 1 12 temperature=0 {fmt_ids(pb)}\n', 1)[0])[1]
        both = batch_tokens(serve(model, ('--batch', '2', *opts, *PAGED),
                                  f'BGEN 0 12 temperature=0 {fmt_ids(pa)}\nBGEN 1 12 temperature=0 {fmt_ids(pb)}\n', 2)[0])
        assert len(solo_a) == 12 and len(solo_b) == 12, (solo_a, solo_b)
        assert both.get(0) == solo_a and both.get(1) == solo_b, (
            f'concurrent paged batch differs from static solo ({model.name}):\n{both}\n{solo_a}\n{solo_b}')

    # 5) Pool exhaustion (1 MiB = 481 blocks of the tiny qwen35moe's one attention layer, 3 sequences x 512 blocks
    #    static): the engine refuses or ends answers, keeps the rest and takes the next request.
    EXH = ('--batch', '2', '--no-draft', '--basinkv', *RES, '--max-context', '8192', '--basinkv-pool-mib', '1')
    P4000 = [((i * 37 + 11) % 240) + 1 for i in range(4000)]
    NEXT = 'GEN 3 temperature=0 1,2,3,4,5\n'
    #    a) both prompts fit; their answers run out of blocks together: the step's answers end with `length`
    p3500 = [((i * 13 + 3) % 240) + 1 for i in range(3500)]
    rc, out, err = serve_until(q35, EXH, f'BGEN 0 200 temperature=0 {fmt_ids(P4000)}\nBGEN 1 200 temperature=0 '
                               f'{fmt_ids(p3500)}\n', 2, NEXT)
    assert rc == 0 and 'shared by 3 sequence(s)' in err, (rc, err[-2000:])
    ends = [l.split() for l in out if l.startswith('BDONE ')]
    assert len(ends) == 2 and all(e[3] == 'length' and int(e[2]) < 200 for e in ends), out
    assert "paged cold pool exhausted" in err and "the step's 2 answers end here" in err, err[-2000:]
    assert not any(l.startswith('ERR') for l in out), out
    assert sum(1 for l in out if l.startswith('T ')) >= 3 + 2 and out[-1].startswith('DONE 3 5 '), out
    #    b) the second prompt does not fit: it is refused, the first answer runs to its end
    q4000 = [((i * 13 + 3) % 240) + 1 for i in range(4000)]
    rc, out, err = serve_until(q35, EXH, f'BGEN 0 200 temperature=0 {fmt_ids(P4000)}\nBGEN 1 200 temperature=0 '
                               f'{fmt_ids(q4000)}\n', 2, NEXT)
    assert rc == 0, (rc, err[-2000:])
    assert any(l.startswith('ERR ') and 'paged cold pool exhausted' in l for l in out), out
    assert any(l.startswith('BDONE 0 200 length') for l in out), out
    assert out[-1].startswith('DONE 3 5 '), out
    #    c) the same prompt twice: the second slot shares the first one's cold blocks, and both answers run to their end
    rc, out, err = serve_until(q35, EXH, f'BGEN 0 200 temperature=0 {fmt_ids(P4000)}\nBGEN 1 200 temperature=0 '
                               f'{fmt_ids(P4000)}\n', 2, NEXT)
    assert rc == 0 and 'RESUME 3999' in out, (rc, out)
    assert any(l.startswith('BDONE 0 200 length') for l in out) and any(l.startswith('BDONE 1 200 length') for l in out), out

    # 6) Shared-prefix cache with the paged pool: the capture is a CoW snapshot and the next request mounts it. A mount
    #    gives what continuing the original sequence gives: the answer of a fresh read split at the same prefix_at. A
    #    file in --shared-prefix-dir is the usual one: a restart reads it back as rows (paged and static alike), and
    #    that gives what a host copy gives in a static run. (A host copy is rebuilt from the quantized cold rows, so
    #    it may differ from a fresh read on a near-tie; that is the static path's behavior and is unchanged.)
    def gen_tokens(out):
        return [int(l.split()[1]) for l in out if l.startswith('T ')]

    noise = [((i * 29 + 1) % 240) + 1 for i in range(40)]
    P = len(SYS)
    for model in (q35, q4):
        base = ('--no-draft', '--basinkv', *RES)
        pa, pb = SYS + SUF_A, SYS + SUF_B
        sp0 = ('--shared-prefix-mib', '64')
        reuse = (f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pa)}\nGEN 8 temperature=0 {fmt_ids(noise)}\n'
                 f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n')
        fresh = gen_tokens(serve(model, (*base, *PAGED, *sp0), f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n')[0])
        assert len(fresh) == 8, fresh
        assert gen_tokens(serve(model, (*base, *sp0), f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n')[0]) == fresh
        host = gen_tokens(serve(model, (*base, *sp0), reuse)[0])[-8:]
        for first, second in ((PAGED, PAGED), (PAGED, ()), ((), PAGED)):
            d = tmp_dir / f'sp-{model.stem}-{len(first)}{len(second)}'
            d.mkdir()
            sp = (*sp0, '--shared-prefix-dir', str(d))
            out, err = serve(model, (*base, *first, *sp), reuse)
            cow = '(CoW, ' if first else '('
            assert f'shared prefix cache: captured {P} tokens {cow}' in err, err[-3000:]
            assert f'RESUME {P}' in out, out
            got = gen_tokens(out)[-8:]
            if first:
                assert f'restored {P} tokens (shared prefix) [CoW]' in err, err[-3000:]
                assert got == fresh, f'CoW mount ({model.name}) differs from continuing the original: {got} != {fresh}'
            else:
                assert got == host, f'host copy ({model.name}) changed: {got} != {host}'
            assert list(d.iterdir()), f'no shared-prefix file in {d}'
            # restart: the file is read back as a host copy, by a paged or a static engine
            out, err = serve(model, (*base, *second, *sp), f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n')
            assert f'shared prefix cache: loaded {P} tokens from disk' in err, err[-3000:]
            assert f'RESUME {P}' in out, out
            assert gen_tokens(out) == host, f'hydrated prefix ({model.name} {first}->{second}) differs from a host copy'

    # 7) --basinkv-qsa with CoW prefixes (ported from the fork's qwen4_basinkv_qsa_test.py, cases 3b, 4a and 6): the
    #    snapshot keeps the trunk indexer's pooled block keys too. 282 is not a multiple of the indexer block (4), so
    #    the open indexer block comes back from the checkpoint.
    QSA = ('--no-draft', '--basinkv', '--basinkv-qsa', *RES)
    for opts in (QSA, (*QSA, *Q8_SPHERE)):
        _, err = run_cli(q4, LONG, *opts, *PAGED)
        assert 'BasinKV-QSA' in err and 'BasinKV paged cold pool' in err, err
        _, err = run_cli(q4, LONG, '--batch', '2', '--check-batch', '2', '--check-stagger', *opts, *PAGED)
        assert_check_batch(err, 12)
        sp0 = ('--shared-prefix-mib', '64')
        pa, pb = SYS + SUF_A, SYS + SUF_B
        fresh = gen_tokens(serve(q4, (*opts, *PAGED, *sp0), f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n')[0])
        assert len(fresh) == 8, fresh
        out, err = serve(q4, (*opts, *PAGED, *sp0),
                         f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pa)}\nGEN 8 temperature=0 {fmt_ids(noise)}\n'
                         f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n')
        assert f'captured {P} tokens (CoW, ' in err and f'restored {P} tokens (shared prefix) [CoW]' in err, err[-3000:]
        assert gen_tokens(out)[-8:] == fresh, f'QSA CoW mount ({opts}) differs from continuing the original'
        # two sequences mount the same snapshot and give the same answer
        b3 = ('--batch', '3', *opts, *PAGED, *sp0)
        out, err = serve(q4, b3, f'BGEN 0 1 temperature=0 prefix_at={P} {fmt_ids(pa)}\n'
                                 f'BGEN 2 1 temperature=0 {fmt_ids(noise)}\n'
                                 f'BGEN 0 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n'
                                 f'BGEN 2 1 temperature=0 {fmt_ids(noise[::-1])}\n'
                                 f'BGEN 1 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n', 5)
        assert err.count(f'restored {P} tokens (shared prefix) [CoW]') == 2, err[-3000:]
        toks = batch_tokens(out)
        assert toks.get(0) == toks.get(1) and len(toks[0]) == 8, toks

    # 8) Pool pressure evicts a CoW snapshot: the next request reads the prefix from its file (disk-backed) or reads
    #    it again (RAM only), with the answers of those paths.
    for opts in (('--no-draft', '--basinkv', *RES), QSA):
        small = (*opts, '--max-context', '8192', '--basinkv-pool-mib', '1', '--shared-prefix-mib', '64')
        _, err = run_cli(q4, [1, 2, 3, 4], *small[:-2])
        blocks = int(err.split('BasinKV paged cold pool: ')[1].split()[0])
        layers = int(err.split('BasinKV')[2].split(' attn layers')[0].split()[-1]) if 'attn layers' in err else 2
        filler = [((i * 7 + 2) % 240) + 1 for i in range(16 * (blocks // layers - 6))]
        pa, pb = SYS + SUF_A, SYS + SUF_B
        fresh = gen_tokens(serve(q4, small, f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n')[0])
        for with_dir in (False, True):
            d = tmp_dir / f'evict-{len(opts)}-{int(with_dir)}'
            d.mkdir()
            sp = ('--shared-prefix-dir', str(d)) if with_dir else ()
            out, err = serve(q4, (*small, *sp),
                             f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pa)}\n'
                             f'GEN 1 temperature=0 {fmt_ids(filler)}\n'
                             f'GEN 8 temperature=0 prefix_at={P} {fmt_ids(pb)}\n')
            assert f'captured {P} tokens (CoW, ' in err, err[-3000:]
            assert f'restored {P} tokens (shared prefix) [CoW]' not in err, 'the snapshot should have been evicted'
            got = gen_tokens(out)[-8:]
            if with_dir:
                assert f'loaded {P} tokens from disk' in err and f'RESUME {P}' in out, err[-3000:]
                host = gen_tokens(serve(q4, (*small[:-2], *small[-2:], *sp), f'GEN 8 temperature=0 {fmt_ids(pb)}\n')[0])
                assert got == host, f'evicted CoW prefix read from disk differs from the file read alone: {got} != {host}'
            else:
                assert 'RESUME 0' in out[-12:], out[-12:]
                assert got == fresh, f'evicted CoW prefix read again differs: {got} != {fresh}'

print('basinkv_paged_e2e_test: ALL PASSED')
