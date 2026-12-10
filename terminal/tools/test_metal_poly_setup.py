"""Mac poly controls and GGUF-derived memory estimates; no GPU/network/model payloads."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tools import metal_poly_setup as P
from tools import test_setup_mac as H

M = H.M


def args(*argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--family')
    P.add_arguments(parser)
    return parser.parse_args(argv)


def inkling_header(arch='inkling2_loop', *, key_length=128, value_length=None, relative_length=16, heads=None):
    vlen = key_length if value_length is None else value_length
    pattern24 = [i % 6 != 5 for i in range(24)]
    if arch == 'inkling2':
        # Unsloth top-level inkling2: block_count=48 visits, expanded pattern of 48 entries
        pattern = pattern24[:6] + pattern24[6:18] * 3 + pattern24[18:]
        meta = {
            'general.architecture': 'inkling2',
            'inkling2.block_count': 48,
            'inkling2.attention.head_count_kv': [8] * 48 if heads is None else heads,
            'inkling2.attention.key_length': key_length,
            'inkling2.attention.value_length': vlen,
            'inkling2.attention.sliding_window': 1024,
            'inkling2.attention.sliding_window_pattern': pattern,
            'inkling2.loop.core_start': 6,
            'inkling2.loop.core_end': 18,
            'inkling2.num_loops': 3,
        }
        if relative_length is not None:
            meta['inkling2.attention.relative_length'] = relative_length
    else:
        meta = {
            'general.architecture': 'inkling2_loop',
            'inkling2_loop.block_count': 24,
            'inkling2_loop.attention.head_count_kv': [8] * 24 if heads is None else heads,
            'inkling2_loop.attention.key_length': key_length,
            'inkling2_loop.attention.value_length': vlen,
            'inkling2_loop.attention.sliding_window': 1024,
            'inkling2_loop.attention.sliding_window_pattern': pattern24,
            'inkling2_loop.loop.start': 6,
            'inkling2_loop.loop.end': 18,
            'inkling2_loop.loop.count': 3,
        }
        if relative_length is not None:
            meta['inkling2_loop.attention.relative_length'] = relative_length
    return SimpleNamespace(metadata=meta, tensors=[])


def header(draft=True):
    meta = {'general.architecture': 'qwen35moe', 'qwen35moe.block_count': 41 if draft else 40,
            'qwen35moe.nextn_predict_layers': int(draft), 'qwen35moe.attention.head_count_kv': 2,
            'qwen35moe.attention.key_length': 256, 'qwen35moe.attention.value_length': 256, 'qwen35moe.ssm.state_size': 128,
            'qwen35moe.ssm.group_count': 16, 'qwen35moe.ssm.time_step_rank': 32,
            'qwen35moe.ssm.inner_size': 4096}
    names = [f'blk.{i}.attn_k.weight' if i % 4 == 3 or i == 40 else f'blk.{i}.attn_qkv.weight'
             for i in range(41 if draft else 40)]
    if draft:
        names.append('blk.40.nextn.eh_proj.weight')
    return SimpleNamespace(metadata=meta, tensors=[SimpleNamespace(name=n) for n in names])


class Options(unittest.TestCase):
    def setUp(self):
        H.no_feed(self)               # the installer runs below call test_setup_mac's tests directly, without their setUp

    def test_defaults_enable_optimization_and_balanced_memory(self):
        a = args('--family', 'tiel')
        self.assertFalse(P.requested(a))
        command = ['--model', 'existing.gguf']
        P.apply_options(command, a, {})
        self.assertEqual(command, ['--model', 'existing.gguf', '--metal-optimize', '--metal-memory', 'balanced'])

    def test_explicit_flags_and_scoped_preservation(self):
        old = {'args': ['--metal-optimize', '--metal-memory', 'balanced', '--kv', 'q8_0', '--custom', 'x']}
        command = []
        P.apply_options(command, args('--family', 'tiel'), old)
        self.assertEqual(command, old['args'][:-2])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-memory', 'legacy', '--poly-kv', 'fp16'), old)
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'legacy', '--kv', 'fp16'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-optimize'), {})
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'balanced'])

    def test_saved_opt_outs_and_explicit_overrides(self):
        old = {'args': ['--no-metal-optimize', '--metal-memory', 'legacy', '--kv', 'fp16']}
        command = []
        P.apply_options(command, args('--family', 'tiel'), old)
        self.assertEqual(command, old['args'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-optimize', '--metal-memory', 'balanced',
                                      '--poly-kv', 'q8_0'), old)
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'balanced', '--kv', 'q8_0'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--no-metal-optimize'), {'args': ['--metal-optimize']})
        self.assertEqual(command, ['--no-metal-optimize', '--metal-memory', 'balanced'])
        for argv, enabled in ((['--metal-optimize', '--no-metal-optimize'], False),
                              (['--no-metal-optimize', '--metal-optimize'], True)):
            self.assertEqual(args('--family', 'tiel', *argv).metal_optimize, enabled)
            command = []
            P.apply_options(command, args('--family', 'tiel'), {'args': argv})
            self.assertEqual(command[0], '--metal-optimize' if enabled else '--no-metal-optimize')

    def test_non_poly_and_unsupported_q8_rejected_before_setup(self):
        for argv in (['--family', 'qwen', '--metal-optimize'],
                     ['--family', 'qwen', '--no-metal-optimize'],
                     ['--family', 'lfm25', '--poly-kv', 'q8_0'],
                     ['--metal-memory', 'balanced']):
            with self.subTest(argv=argv), mock.patch.object(M.S, 'data_folder', side_effect=AssertionError('side effect')):
                with self.assertRaises(SystemExit) as ex:
                    M.main(argv)
                self.assertEqual(ex.exception.code, 2)
        for family in P.Q8_FAMILIES:
            P.validate(args('--family', family, '--poly-kv', 'q8_0'), M.MAC_POLY_FAMILIES)
        P.validate(args('--family', 'lfm25', '--poly-kv', 'fp16'), M.MAC_POLY_FAMILIES)

    def test_broken_existing_config_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'cfg.json'
            self.assertEqual(P.read_config(p), {})
            p.write_text('[]')
            self.assertEqual(P.read_config(p), {})
            p.write_text(json.dumps({'args': ['--metal-optimize']}))
            self.assertEqual(P.read_config(p)['args'], ['--metal-optimize'])

    def test_actual_setup_defaults_and_estimate_policy(self):
        captured = []
        original_apply = P.apply_options
        def apply(command, a, old, **kw):
            original_apply(command, a, {}, **kw)
            captured.append(command.copy())
        with mock.patch.object(P, 'apply_options', side_effect=apply), \
                mock.patch.object(P, 'read_headers', return_value=([header()], None)), \
                mock.patch.object(P, 'estimate', wraps=P.estimate) as estimate:
            H.SmallerModelSetup('test_existing_files_keep_shared_server_features').test_existing_files_keep_shared_server_features()
        self.assertTrue(captured)
        for command in captured:
            self.assertIn('--metal-optimize', command)
            self.assertEqual(P.flag_value(command, '--metal-memory'), 'balanced')
            self.assertIsNone(P.flag_value(command, '--kv'))
        self.assertTrue(estimate.call_args_list)
        for call in estimate.call_args_list:
            self.assertEqual(call.kwargs['memory'], 'balanced')
            self.assertEqual(call.kwargs['kv'], 'auto')

    def test_actual_setup_forwards_options(self):
        # Reuse the no-download installer harness over every poly family, with legal options.
        original = M.main
        captured = []
        def run(argv):
            family = argv[argv.index('--family') + 1]
            kv = 'q8_0' if family in P.Q8_FAMILIES else 'fp16'
            extra = ['--metal-optimize', '--metal-memory', 'balanced', '--poly-kv', kv]
            return original(argv + extra)
        original_apply = P.apply_options
        def apply(command, a, old, **kw):
            original_apply(command, a, old, **kw)
            captured.append(command.copy())
        with mock.patch.object(M, 'main', side_effect=run), mock.patch.object(P, 'apply_options', side_effect=apply), \
                mock.patch.object(P, 'read_headers', return_value=([header()], None)):
            H.SmallerModelSetup('test_existing_files_keep_shared_server_features').test_existing_files_keep_shared_server_features()
        self.assertTrue(captured)
        for command in captured:
            self.assertIn('--metal-optimize', command)
            self.assertEqual(P.flag_value(command, '--metal-memory'), 'balanced')
            self.assertIn(P.flag_value(command, '--kv'), ('fp16', 'q8_0'))
        self.assertTrue(any(P.flag_value(command, '--kv') == 'q8_0' for command in captured))

    def test_inkling_kv_attn_requant_and_prompt_flag_validation(self):
        # Inkling accepts q8_0, q4_0, and --attn-requant
        for argv in (['--family', 'inkling', '--poly-kv', 'q8_0'],
                     ['--family', 'inkling', '--poly-kv', 'q4_0'],
                     ['--family', 'qwen4', '--poly-kv', 'q8_0'],
                     ['--family', 'inkling', '--attn-requant', 'q5_k'],
                     ['--family', 'inkling', '--attn-requant', 'off'],
                     ['--family', 'inkling', '--prompt-cache', '0'],
                     ['--family', 'inkling', '--prompt-batch', '512'],
                     ['--family', 'inkling', '--prompt-batch', '4096'],
                     ['--family', 'tiel', '--prompt-cache', '2'],
                     ['--family', 'tiel', '--prompt-batch', '256']):
            with self.subTest(ok=argv):
                a = args(*argv)
                self.assertTrue(P.requested(a))
                P.validate(a, M.MAC_POLY_FAMILIES)
        # Rejected combinations
        for argv in (['--family', 'lfm25', '--poly-kv', 'q4_0'],
                     ['--family', 'tiel', '--poly-kv', 'q4_0'],
                     ['--family', 'qwen4', '--poly-kv', 'q4_0'],
                     ['--family', 'tiel', '--attn-requant', 'q5_k'],
                     ['--family', 'lfm25', '--attn-requant', 'off'],
                     ['--family', 'inkling', '--prompt-cache', '-1'],
                     ['--family', 'inkling', '--prompt-batch', '0'],
                     ['--family', 'inkling', '--prompt-batch', '-16'],
                     ['--family', 'inkling', '--prompt-batch', '4097'],
                     ['--family', 'qwen', '--attn-requant', 'q5_k'],
                     ['--family', 'qwen', '--prompt-cache', '1'],
                     ['--family', 'qwen', '--prompt-batch', '512']):
            with self.subTest(bad=argv):
                with self.assertRaises(ValueError):
                    P.validate(args(*argv), M.MAC_POLY_FAMILIES)

    def test_small_mac_inkling_defaults_opt_outs_and_big_mac_unchanged(self):
        # <= 20 GB Mac gets Inkling memory-saving defaults
        for ram_gb in (16, 18, 20):
            self.assertTrue(P.is_small_mac_inkling('inkling', ram_gb))
            command = []
            P.apply_options(command, args('--family', 'inkling'), {}, family='inkling', ram_gb=ram_gb)
            self.assertEqual(command, [
                '--metal-optimize', '--metal-memory', 'balanced',
                '--kv', 'q8_0', '--attn-requant', 'q5_k', '--prompt-cache', '1', '--prompt-batch', '512',
            ])
        # Explicit opt-outs override small-Mac defaults AND survive setup reruns
        command = []
        P.apply_options(
            command,
            args('--family', 'inkling', '--poly-kv', 'fp16', '--attn-requant', 'off',
                 '--prompt-cache', '6', '--prompt-batch', '1024'),
            {},
            family='inkling',
            ram_gb=16,
        )
        self.assertEqual(command, [
            '--metal-optimize', '--metal-memory', 'balanced',
            '--kv', 'fp16', '--attn-requant', 'off', '--prompt-cache', '6', '--prompt-batch', '1024',
        ])
        rerun = []
        P.apply_options(rerun, args('--family', 'inkling'), {'args': command}, family='inkling', ram_gb=16)
        self.assertEqual(rerun, command)
        # --prompt-cache 0 overrides small-Mac default 1 and survives reruns
        zero = []
        P.apply_options(zero, args('--family', 'inkling', '--prompt-cache', '0'), {}, family='inkling', ram_gb=16)
        self.assertEqual(P.flag_value(zero, '--prompt-cache'), '0')
        zero_rerun = []
        P.apply_options(zero_rerun, args('--family', 'inkling'), {'args': zero}, family='inkling', ram_gb=16)
        self.assertEqual(P.flag_value(zero_rerun, '--prompt-cache'), '0')
        # Pre-existing flags in args are replaced, never duplicated
        dup = ['--model', 'm.gguf', '--kv', 'fp16', '--prompt-cache=4', '--prompt-batch=1024', '--no-metal-optimize']
        P.apply_options(dup, args('--family', 'inkling'), {}, family='inkling', ram_gb=16)
        self.assertEqual(dup.count('--kv'), 1)
        self.assertEqual(dup.count('--prompt-cache'), 1)
        self.assertEqual(dup.count('--prompt-batch'), 1)
        self.assertEqual(P.flag_value(dup, '--kv'), 'q8_0')
        self.assertEqual(P.flag_value(dup, '--prompt-cache'), '1')
        self.assertEqual(P.flag_value(dup, '--prompt-batch'), '512')
        self.assertNotIn('--no-metal-optimize', dup)
        # Unknown RAM (0.0) and > 20 GB Macs do NOT get forced small-Mac defaults
        for ram_gb in (0, 0.0, None, 24, 24.0, 32, 256):
            self.assertFalse(P.is_small_mac_inkling('inkling', ram_gb))
            big = []
            P.apply_options(big, args('--family', 'inkling'), {}, family='inkling', ram_gb=ram_gb)
            self.assertEqual(big, ['--metal-optimize', '--metal-memory', 'balanced'])
            self.assertIsNone(P.flag_value(big, '--prompt-batch'))
        # Small-Mac Inkling with parallel >= 2 does NOT auto-default --kv q8_0 (which would disable batching)
        par = []
        P.apply_options(par, args('--family', 'inkling'), {}, family='inkling', ram_gb=16, parallel=2)
        self.assertEqual(par, [
            '--metal-optimize', '--metal-memory', 'balanced',
            '--attn-requant', 'q5_k', '--prompt-cache', '1', '--prompt-batch', '512',
        ])
        # Non-inkling on 16 GB Mac does NOT get Inkling defaults
        self.assertFalse(P.is_small_mac_inkling('tiel', 16))
        self.assertFalse(P.is_small_mac_inkling('qwen4', 16))
        other = []
        P.apply_options(other, args('--family', 'tiel'), {}, family='tiel', ram_gb=16)
        self.assertEqual(other, ['--metal-optimize', '--metal-memory', 'balanced'])

    def test_setup_mac_gguf_header_check_for_inkling_kv_formats(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        draft_name = Path(fam['models'][model]['draft_model']).name
        qwen4_hdr = SimpleNamespace(metadata={'general.architecture': 'qwen4exp'}, tensors=[])
        self.assertIsNone(P.kv_header_error([qwen4_hdr], 'q8_0'))
        self.assertIsNotNone(P.kv_header_error([qwen4_hdr], 'q4_0'))
        cases = [
            ('q8_0', [inkling_header('inkling2_loop')], True),
            ('q8_0', [inkling_header('inkling2')], True),
            ('q8_0', [inkling_header('inkling2_loop', key_length=64)], True),
            ('q8_0', [qwen4_hdr], True),
            ('q8_0', [inkling_header('inkling2_loop', key_length=48)], False),
            ('q8_0', [inkling_header('inkling2_loop', key_length=128, value_length=64)], False),
            ('q4_0', [inkling_header('inkling2_loop')], True),
            ('q4_0', [inkling_header('inkling2')], True),
            ('q4_0', [header()], False),
            ('q4_0', [qwen4_hdr], False),
            ('q4_0', [inkling_header('inkling2_loop', key_length=64)], False),
            ('q4_0', [inkling_header('inkling2_loop', key_length=48)], False),
            ('q4_0', [inkling_header('inkling2_loop', key_length=128, value_length=64)], False),
            ('q4_0', [inkling_header('inkling2_loop', relative_length=8)], False),
            ('q4_0', [inkling_header('inkling2_loop', relative_length=None)], False),
            ('q4_0', [], False),
        ]
        for kv, hdrs, should_pass in cases:
            with self.subTest(kv=kv, ok=should_pass), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp)
                (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
                (root / draft_name).write_bytes(b'fixture')
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': 16, 'macos': '26.0', 'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=1000)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                write = patch(M.S, 'write_setup_config')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=(hdrs, None if hdrs else 'missing'))
                for fn in ('say', 'ok', 'step', 'warn'):
                    patch(M.S, fn)
                argv = ['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                        '--no-start', '--no-download-models', '--vision', 'no', '--poly-kv', kv,
                        '--prompt-batch', '512']
                if should_pass:
                    self.assertEqual(M.main(argv), 0)
                    cfg = write.call_args.args[1]
                    self.assertEqual(P.flag_value(cfg['args'], '--kv'), kv)
                    self.assertEqual(P.flag_value(cfg['args'], '--attn-requant'), 'q5_k')
                    self.assertEqual(P.flag_value(cfg['args'], '--prompt-cache'), '1')
                    self.assertEqual(P.flag_value(cfg['args'], '--prompt-batch'), '512')
                else:
                    with self.assertRaises(SystemExit):
                        M.main(argv)

    def test_auto_default_kv_strips_with_warning_and_inherited_kv_fails_on_bad_header(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        draft_name = Path(fam['models'][model]['draft_model']).name
        def run_once(root, extra_argv, hdrs, *, real_write=False):
            with ExitStack() as stack:
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': 16, 'macos': '26.0', 'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=1000)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                write = None if real_write else patch(M.S, 'write_setup_config')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=(hdrs, None if hdrs else 'missing'))
                warns = patch(M.S, 'warn')
                for fn in ('say', 'ok', 'step'):
                    patch(M.S, fn)
                argv = ['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                        '--no-start', '--no-download-models', '--vision', 'no', *extra_argv]
                rc = M.main(argv)
                return rc, (None if real_write else write.call_args.args[1]), [str(c.args[0]) for c in warns.call_args_list]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
            (root / draft_name).write_bytes(b'fixture')
            # 1) Auto-defaulted --kv q8_0 with missing/incompatible header warns and strips --kv instead of failing
            rc, cfg, warns = run_once(root, [], [])
            self.assertEqual(rc, 0)
            self.assertIsNone(P.flag_value(cfg['args'], '--kv'))
            self.assertTrue(any('skipped automatic --kv q8_0' in w for w in warns), warns)

            # 2) Explicit --parallel 2 with explicit --poly-kv q8_0 warns about one-sequence mode
            rc, cfg, warns = run_once(root, ['--parallel', '2', '--poly-kv', 'q8_0'], [inkling_header()])
            self.assertEqual(rc, 0)
            self.assertTrue(any('one sequence at a time' in w for w in warns), warns)

            # 3) Inherited --kv q4_0 from saved config MUST fail when header becomes incompatible
            rc, _, _ = run_once(root, ['--poly-kv', 'q4_0'], [inkling_header()], real_write=True)
            self.assertEqual(rc, 0)
            with self.assertRaises(SystemExit):
                run_once(root, [], [inkling_header(relative_length=8)], real_write=True)

    def test_explicit_cli_overrides_beat_hand_edited_user_args_on_rerun(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        tag = fam['tag'] + model
        draft_name = Path(fam['models'][model]['draft_model']).name
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
            (root / draft_name).write_bytes(b'fixture')
            def run_real(extra_argv):
                with ExitStack() as stack:
                    def patch(obj, name, **kw):
                        return stack.enter_context(mock.patch.object(obj, name, **kw))
                    patch(M, 'ROOT', new=root)
                    patch(M.S, '_CONTROL_HOME', new=root)
                    patch(M.S, 'feed_models_setup')
                    patch(M, 'mac_configs', return_value=[])
                    patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': 16, 'macos': '26.0', 'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                    patch(M.S, 'data_folder', return_value=(root, []))
                    patch(M.S, 'free_gb', return_value=1000)
                    patch(M.S, 'pip_install')
                    patch(M.S, 'llama_override', return_value=root / 'llama')
                    patch(M, 'build_engine', return_value=root / 'strata-poly')
                    patch(M.S, 'download', side_effect=AssertionError('download'))
                    patch(M.S, 'done', return_value=True)
                    patch(M.S, 'verify_sha256')
                    patch(M.S, 'check_shards')
                    patch(M.S, 'run')
                    patch(M.S, 'find_in', return_value=None)
                    patch(M.shutil, 'copyfile')
                    patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                    patch(M, 'start', side_effect=AssertionError('start'))
                    patch(P, 'read_headers', return_value=([inkling_header()], None))
                    for fn in ('say', 'ok', 'step', 'warn'):
                        patch(M.S, fn)
                    return M.main(['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                                   '--no-start', '--no-download-models', '--vision', 'no', *extra_argv])
            # Run 1: initial 16 GB Inkling setup writes config with real S.write_setup_config
            self.assertEqual(run_real([]), 0)
            cfg_path = root / f'strata-{tag.lower()}.json'
            saved = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertEqual(P.flag_value(saved['args'], '--kv'), 'q8_0')
            self.assertEqual(P.flag_value(saved['args'], '--attn-requant'), 'q5_k')
            self.assertEqual(P.flag_value(saved['args'], '--prompt-cache'), '1')
            self.assertEqual(P.flag_value(saved['args'], '--prompt-batch'), '512')
            # User hand-edits the config JSON
            edited = list(saved['args'])
            edited[edited.index('--attn-requant') + 1] = 'q4_0'
            edited[edited.index('--prompt-cache') + 1] = '0'
            edited[edited.index('--metal-optimize')] = '--no-metal-optimize'
            saved['args'] = edited
            cfg_path.write_text(json.dumps(saved), encoding='utf-8')
            # Run 2: explicit CLI flags MUST override the hand edits and strip conflicting --no-metal-optimize
            self.assertEqual(run_real(['--attn-requant', 'off', '--prompt-cache', '6',
                                       '--poly-kv', 'fp16', '--metal-optimize']), 0)
            after = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertEqual(P.flag_value(after['args'], '--attn-requant'), 'off')
            self.assertEqual(P.flag_value(after['args'], '--prompt-cache'), '6')
            self.assertEqual(P.flag_value(after['args'], '--kv'), 'fp16')
            self.assertIn('--metal-optimize', after['args'])
            self.assertNotIn('--no-metal-optimize', after['args'])
            self.assertNotIn('--no-metal-optimize', after.get('user_args', []))
            # Run 3: explicit --no-metal-optimize strips --metal-optimize from both args and user_args
            self.assertEqual(run_real(['--no-metal-optimize']), 0)
            after3 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIn('--no-metal-optimize', after3['args'])
            self.assertNotIn('--metal-optimize', after3['args'])
            self.assertNotIn('--metal-optimize', after3.get('user_args', []))

    def test_small_mac_inkling_draft_defaults_opt_in_and_clearing(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        tag = fam['tag'] + model
        draft_name = Path(fam['models'][model]['draft_model']).name

        def run_real(root, ram_gb, extra_argv):
            with ExitStack() as stack:
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': ram_gb, 'macos': '26.0',
                                                   'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=1000)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=([inkling_header()], None))
                for fn in ('say', 'ok', 'step', 'warn'):
                    patch(M.S, fn)
                return M.main(['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                               '--no-start', '--no-download-models', '--vision', 'no', *extra_argv])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
            cfg_path = root / f'strata-{tag.lower()}.json'

            # 1) Fresh 16 GB Inkling defaults to mtp: False and no --draft-model, without requiring draft file
            self.assertEqual(run_real(root, 16.0, []), 0)
            cfg1 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(cfg1.get('mtp'), False)
            self.assertNotIn('--draft-model', cfg1['args'])
            self.assertEqual(P.flag_value(cfg1['args'], '--prompt-batch'), '512')

            # 2) Passing --mtp on enables --draft-model, replaces stale mtp: False with mtp: True,
            #    strips stale --no-draft from user_args, and survives a subsequent bare rerun
            (root / draft_name).write_bytes(b'fixture')
            cfg1['user_args'] = ['--no-draft']
            cfg1['args'] = [*cfg1['args'], '--no-draft']
            cfg_path.write_text(json.dumps(cfg1), encoding='utf-8')
            self.assertEqual(run_real(root, 16.0, ['--mtp', 'on']), 0)
            cfg2 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(cfg2.get('mtp'), True)
            self.assertEqual(P.flag_value(cfg2['args'], '--draft-model'), str(root / draft_name))
            self.assertNotIn('--no-draft', cfg2['args'])
            self.assertNotIn('user_args', cfg2)

            self.assertEqual(run_real(root, 16.0, []), 0)
            cfg2_rerun = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(cfg2_rerun.get('mtp'), True)
            self.assertEqual(P.flag_value(cfg2_rerun['args'], '--draft-model'), str(root / draft_name))

            # 3) Passing --no-draft or --mtp off clears a hand-edited --draft-model from user_args and args
            for flag_argv in (['--no-draft'], ['--mtp', 'off']):
                cfg_dirty = json.loads(cfg_path.read_text(encoding='utf-8'))
                cfg_dirty['user_args'] = ['--draft-model', str(root / 'custom-draft.safetensors')]
                cfg_dirty['args'] = [*cfg_dirty['args'], '--draft-model', str(root / 'custom-draft.safetensors')]
                cfg_path.write_text(json.dumps(cfg_dirty), encoding='utf-8')
                self.assertEqual(run_real(root, 16.0, flag_argv), 0)
                cleared = json.loads(cfg_path.read_text(encoding='utf-8'))
                self.assertIs(cleared.get('mtp'), False)
                self.assertNotIn('--draft-model', cleared['args'])
                self.assertNotIn('user_args', cleared)

            # 4) Bare rerun with mtp: False and hand-edited user_args --draft-model strips the contradiction
            cfg_contra = json.loads(cfg_path.read_text(encoding='utf-8'))
            cfg_contra['mtp'] = False
            cfg_contra['user_args'] = ['--draft-model', str(root / 'custom-draft.safetensors')]
            cfg_path.write_text(json.dumps(cfg_contra), encoding='utf-8')
            self.assertEqual(run_real(root, 16.0, []), 0)
            cleaned = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(cleaned.get('mtp'), False)
            self.assertNotIn('--draft-model', cleaned['args'])
            self.assertNotIn('user_args', cleaned)

            # 5) Pre-change 16 GB config with --draft-model=<path> (equals form, no mtp key) keeps drafting
            cfg_eq = {'args': ['--model', str(root / M.S.model_file(fam, model, 1)),
                               f'--draft-model={root / draft_name}']}
            cfg_path.write_text(json.dumps(cfg_eq), encoding='utf-8')
            self.assertEqual(run_real(root, 16.0, []), 0)
            after_eq = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(after_eq.get('mtp'), True)
            self.assertEqual(P.flag_value(after_eq['args'], '--draft-model'), str(root / draft_name))

            # 6) Pre-change 16 GB config with --draft-model (no mtp key) survives --parallel 2 -> --parallel 1
            cfg_legacy = {'args': ['--model', str(root / M.S.model_file(fam, model, 1)),
                                   '--draft-model', str(root / draft_name)]}
            cfg_path.write_text(json.dumps(cfg_legacy), encoding='utf-8')
            self.assertEqual(run_real(root, 16.0, ['--parallel', '2']), 0)
            after_par2 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertEqual(after_par2.get('parallel'), 2)
            self.assertIs(after_par2.get('mtp'), True)
            self.assertNotIn('--draft-model', after_par2['args'])
            self.assertEqual(run_real(root, 16.0, ['--parallel', '1']), 0)
            after_par1 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertEqual(after_par1.get('parallel'), 1)
            self.assertIs(after_par1.get('mtp'), True)
            self.assertEqual(P.flag_value(after_par1['args'], '--draft-model'), str(root / draft_name))

        with tempfile.TemporaryDirectory() as tmp24:
            root24 = Path(tmp24)
            (root24 / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
            (root24 / draft_name).write_bytes(b'fixture')
            cfg24_path = root24 / f'strata-{tag.lower()}.json'

            # 7) Fresh 24 GB Inkling keeps --draft-model by default, does not set mtp or --prompt-batch
            self.assertEqual(run_real(root24, 24.0, []), 0)
            cfg24 = json.loads(cfg24_path.read_text(encoding='utf-8'))
            self.assertNotIn('mtp', cfg24)
            self.assertEqual(P.flag_value(cfg24['args'], '--draft-model'), str(root24 / draft_name))
            self.assertIsNone(P.flag_value(cfg24['args'], '--prompt-batch'))

            # 8) 24 GB Inkling: --no-draft sets mtp: False, and --mtp on removes mtp instead of keeping False
            self.assertEqual(run_real(root24, 24.0, ['--no-draft']), 0)
            cfg24_off = json.loads(cfg24_path.read_text(encoding='utf-8'))
            self.assertIs(cfg24_off.get('mtp'), False)
            self.assertNotIn('--draft-model', cfg24_off['args'])
            self.assertEqual(run_real(root24, 24.0, ['--mtp', 'on']), 0)
            cfg24_on = json.loads(cfg24_path.read_text(encoding='utf-8'))
            self.assertNotIn('mtp', cfg24_on)
            self.assertEqual(P.flag_value(cfg24_on['args'], '--draft-model'), str(root24 / draft_name))

    def test_small_mac_inkling_vision_max_tokens_and_prompt_batch(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        tag = fam['tag'] + model
        mmproj_name = fam['mmproj']

        def run_vision(extra_argv):
            with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp)
                (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
                (root / mmproj_name).write_bytes(b'fixture')
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': 16.0, 'macos': '26.0',
                                                   'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=1000)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M, 'build_vision', return_value=root / 'strata-vision')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=([inkling_header()], None))
                warns = patch(M.S, 'warn')
                for fn in ('say', 'ok', 'step'):
                    patch(M.S, fn)
                rc = M.main(['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                             '--no-start', '--no-download-models', '--vision', 'yes', *extra_argv])
                cfg = json.loads((root / f'strata-{tag.lower()}.json').read_text(encoding='utf-8'))
                return rc, cfg, [str(c.args[0]) for c in warns.call_args_list]

        # 1) 16 GB Inkling + --vision yes (no --vision-tokens): caps vision max_tokens to prompt-batch 512
        rc, cfg1, warns1 = run_vision([])
        self.assertEqual(rc, 0)
        self.assertEqual(P.flag_value(cfg1['args'], '--prompt-batch'), '512')
        self.assertEqual(cfg1['vision']['max_tokens'], 512)
        self.assertFalse(any('exceeds --prompt-batch' in w for w in warns1), warns1)

        # 2) 16 GB Inkling + --vision yes --vision-tokens 1024 (no --prompt-batch): raises --prompt-batch to 1024
        rc, cfg2, warns2 = run_vision(['--vision-tokens', '1024'])
        self.assertEqual(rc, 0)
        self.assertEqual(P.flag_value(cfg2['args'], '--prompt-batch'), '1024')
        self.assertEqual(cfg2['vision']['max_tokens'], 1024)
        self.assertFalse(any('exceeds --prompt-batch' in w for w in warns2), warns2)

        # 3) Explicit conflict --vision-tokens 1024 --prompt-batch 512: keeps both and warns
        rc, cfg3, warns3 = run_vision(['--vision-tokens', '1024', '--prompt-batch', '512'])
        self.assertEqual(rc, 0)
        self.assertEqual(P.flag_value(cfg3['args'], '--prompt-batch'), '512')
        self.assertEqual(cfg3['vision']['max_tokens'], 1024)
        self.assertTrue(any('--vision-tokens 1024 exceeds --prompt-batch 512' in w for w in warns3), warns3)


class Estimates(unittest.TestCase):
    def test_auto_format_uses_geometry_and_unknown_stays_unknown(self):
        h = header()
        auto = P.estimate([h], 256000, kv='auto', memory='balanced')
        explicit = P.estimate([h], 256000, kv='q8_0', memory='balanced')
        self.assertEqual(auto, explicit)
        h.metadata['qwen35moe.attention.key_length'] = 48
        h.metadata['qwen35moe.attention.value_length'] = 48
        self.assertEqual(P.estimate([h], 8192, kv='auto')['kv_format'], 'fp16')
        del h.metadata['qwen35moe.attention.key_length']
        unknown = P.estimate([h], 8192, kv='auto')
        self.assertIsNone(unknown['kv_max_bytes'])
        self.assertNotIn('kv_format', unknown)
        self.assertIsNone(P.estimate([], 8192, kv='auto')['kv_initial_bytes'])

    def test_tiel_256k_includes_draft_and_balanced_initial(self):
        legacy = P.estimate([header()], 256000)
        self.assertEqual(legacy['kv_max_bytes'], 5767168000)
        self.assertEqual(legacy['kv_initial_bytes'], legacy['kv_max_bytes'])
        self.assertEqual(legacy['attention_layers'], 11)
        self.assertTrue(legacy['draft_enabled'])
        balanced = P.estimate([header()], 256000, memory='balanced')
        self.assertEqual(balanced['kv_initial_bytes'], 11 * 2048 * 4096)
        self.assertEqual(balanced['kv_max_bytes'], legacy['kv_max_bytes'])
        self.assertEqual(P.estimate([header()], 1024, memory='balanced')['kv_initial_bytes'], 11 * 2048 * 1024)

    def test_q8_and_parallel_base_slot(self):
        estimate = P.estimate([header()], 8192, kv='q8_0', parallel=3)
        self.assertEqual(estimate['sequence_count'], 4)
        self.assertEqual(estimate['kv_max_bytes'], 11 * (2 * 2 * (256 + 8 * 2)) * 8192 * 4)
        self.assertEqual(P.estimate([header()], 8192, batch=2)['sequence_count'], 3)
        self.assertEqual(P.estimate([header()], 8192, parallel=1)['sequence_count'], 1)

    def test_disabled_missing_and_separate_draft(self):
        self.assertEqual(P.estimate([header()], 8192, draft=False)['attention_layers'], 10)
        plain = header(False)
        self.assertFalse(P.estimate([plain], 8192)['draft_enabled'])
        draft = header()
        draft.tensors = [t for t in draft.tensors if t.name.startswith('blk.40.')]
        self.assertEqual(P.estimate([plain, draft], 8192)['attention_layers'], 11)

    def test_recurrent_state_is_separate_from_unknown_working_memory(self):
        e = P.estimate([header()], 8192, parallel=2)
        self.assertEqual(e['recurrent_bytes'], 30 * (3 * (2 * 16 * 128 + 4096) + 32 * 128 * 128) * 4 * 3)
        self.assertIsNone(e['working_bytes'])
        h = header()
        del h.metadata['qwen35moe.ssm.state_size']
        self.assertIsNone(P.estimate([h], 8192)['recurrent_bytes'])

    def test_missing_geometry_and_unsupported_architecture_are_unknown(self):
        for h in (SimpleNamespace(metadata={'general.architecture': 'gemma4'}, tensors=[]),
                  SimpleNamespace(metadata={'general.architecture': 'qwen35moe'}, tensors=[])):
            self.assertIsNone(P.estimate([h], 8192)['kv_max_bytes'])
        h = header()
        h.tensors.pop(0)
        self.assertIsNone(P.estimate([h], 8192)['kv_max_bytes'])
        self.assertIsNone(P.estimate([], 8192)['kv_max_bytes'])
        self.assertIsNone(P.estimate([header()], 8192, parallel='invalid')['kv_max_bytes'])
        lines = []
        P.report(P.estimate([], 8192), lines.append)
        self.assertIn('initially unknown', lines[0])
        self.assertIn('not a total memory requirement', lines[-1])

    def test_inkling_estimates_for_fp16_q8_q4_and_incomplete_headers(self):
        # Inkling 2 Mini: 24 layers, core [6, 18) x 3 -> 48 visits = 8 full + 40 SWA.
        # 8 KV heads, dim=128, sliding_window=1024, prompt_batch=1024 -> swa_rows=2048.
        h_loop = inkling_header('inkling2_loop')
        h_unsloth = inkling_header('inkling2')
        for h in (h_loop, h_unsloth):
            auto = P.estimate([h], 32768, kv='auto', memory='balanced')
            fp16 = P.estimate([h], 32768, kv='fp16', memory='balanced')
            self.assertEqual(auto, fp16)
            self.assertEqual(fp16['kv_format'], 'fp16')
            self.assertEqual(fp16['attention_layers'], 48)
            self.assertEqual(fp16['sequence_count'], 1)
            self.assertFalse(fp16['draft_enabled'])
            self.assertIsNone(fp16['reason'])
            fp16_row = 2 * 8 * 128 * 2
            self.assertEqual(fp16['kv_initial_bytes'], (40 * 2048 + 8 * 4096) * fp16_row)
            self.assertEqual(fp16['kv_max_bytes'], (40 * 2048 + 8 * 32768) * fp16_row)

            q8 = P.estimate([h], 32768, kv='q8_0', memory='balanced')
            q8_row = 2 * 8 * (128 + 4 * 2)
            self.assertEqual(q8['kv_format'], 'q8_0')
            self.assertEqual(q8['kv_initial_bytes'], (40 * 2048 + 8 * 4096) * q8_row)
            self.assertEqual(q8['kv_max_bytes'], (40 * 2048 + 8 * 32768) * q8_row)

            q4 = P.estimate([h], 32768, kv='q4_0', memory='balanced')
            q4_row = 2 * 8 * (64 + 4 * 2)
            self.assertEqual(q4['kv_format'], 'q4_0')
            self.assertEqual(q4['kv_initial_bytes'], (40 * 2048 + 8 * 4096) * q4_row)
            self.assertEqual(q4['kv_max_bytes'], (40 * 2048 + 8 * 32768) * q4_row)

        # Legacy memory allocates full context up front; scalar head_count_kv & custom prompt_batch work
        h_scalar = inkling_header('inkling2_loop', heads=8)
        legacy = P.estimate([h_scalar], 8192, kv='q8_0', memory='legacy', prompt_batch=512, draft=False)
        q8_row = 2 * 8 * (128 + 4 * 2)
        self.assertEqual(legacy['kv_initial_bytes'], (40 * 1536 + 8 * 8192) * q8_row)
        self.assertEqual(legacy['kv_max_bytes'], legacy['kv_initial_bytes'])
        self.assertFalse(legacy['draft_enabled'])

        # Incomplete or inconsistent Inkling headers stay unknown
        for drop in ('inkling2_loop.loop.count', 'inkling2_loop.attention.sliding_window',
                     'inkling2_loop.attention.sliding_window_pattern', 'inkling2_loop.attention.key_length'):
            bad = inkling_header('inkling2_loop')
            del bad.metadata[drop]
            unknown = P.estimate([bad], 8192, kv='q8_0')
            self.assertIsNone(unknown['kv_max_bytes'])
            self.assertNotIn('kv_format', unknown)
        # Parallel slots: Inkling q8_0/q4_0 force single sequence (slots=1); fp16 scales with slots
        fp16_par = P.estimate([h_loop], 8192, kv='fp16', memory='balanced', parallel=4)
        self.assertEqual(fp16_par['sequence_count'], 5)
        self.assertFalse(fp16_par['draft_enabled'])
        for qkv in ('q8_0', 'q4_0'):
            qpar = P.estimate([h_loop], 8192, kv=qkv, memory='balanced', parallel=4)
            qone = P.estimate([h_loop], 8192, kv=qkv, memory='balanced', parallel=1)
            self.assertEqual(qpar['sequence_count'], 1)
            self.assertEqual(qpar['kv_max_bytes'], qone['kv_max_bytes'])
            self.assertFalse(qpar['draft_enabled'])

        bad_dim = inkling_header('inkling2_loop', key_length=48)
        self.assertIsNone(P.estimate([bad_dim], 8192, kv='q8_0')['kv_max_bytes'])
        self.assertIsNone(P.estimate([bad_dim], 8192, kv='q4_0')['kv_max_bytes'])
        self.assertIsNotNone(P.estimate([bad_dim], 8192, kv='fp16')['kv_max_bytes'])
        # q4_0 additionally requires dim == 128 and attention.relative_length == 16
        dim64 = inkling_header('inkling2_loop', key_length=64)
        self.assertIsNotNone(P.estimate([dim64], 8192, kv='q8_0')['kv_max_bytes'])
        self.assertIsNone(P.estimate([dim64], 8192, kv='q4_0')['kv_max_bytes'])
        bad_rel = inkling_header('inkling2_loop', relative_length=8)
        self.assertIsNotNone(P.estimate([bad_rel], 8192, kv='q8_0')['kv_max_bytes'])
        self.assertIsNone(P.estimate([bad_rel], 8192, kv='q4_0')['kv_max_bytes'])
        no_rel = inkling_header('inkling2_loop', relative_length=None)
        self.assertIsNone(P.estimate([no_rel], 8192, kv='q4_0')['kv_max_bytes'])

    def test_bad_gguf_is_unknown_without_download(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'tiny.gguf'
            p.write_bytes(b'bad')
            headers, why = P.read_headers([p])
            self.assertEqual(headers, [])
            self.assertIn('unavailable', why)


if __name__ == '__main__':
    unittest.main()
