"""Unit tests for opt-in `_PREFIX_TOK_CACHE` sizing and `--shared-prefix-slots` plumbing.

    python3 -m pytest terminal/serve/test_prefix_tok_cache_limits.py -v
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[1]
if str(TERM_DIR) not in sys.path:
    sys.path.insert(0, str(TERM_DIR))

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    MockEngine,
    Service,
    effective_shared_prefix_slots,
    engine_args,
    main as server_main,
    model_settings,
)
from serve.server_parts.prefix_tok_cache import resolve_prefix_tok_cache_limits  # noqa: E402
from serve.test_parallel import _make_mini_bpe_tokenizer  # noqa: E402

_TOK_CACHE_ENV_KEYS = (
    "STRATA_PREFIX_TOK_CACHE_MAX_ENTRIES",
    "STRATA_PREFIX_TOK_CACHE_MAX_MIB",
    "STRATA_PREFIX_TOK_CACHE_MAX_SIBLINGS",
)


def _clean_tok_cache_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _TOK_CACHE_ENV_KEYS}
    if extra:
        env.update(extra)
    return env


def _make_service(tok=None) -> Service:
    if tok is None:
        tok = _make_mini_bpe_tokenizer()
    tpl = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")
    eng = MockEngine(tok, "ok", max_context=1 << 20)
    return Service(eng, tok, tpl)


class PrefixTokCacheLimitsTests(unittest.TestCase):
    def test_default_off_byte_identity_and_monkeypatch_compat(self):
        with mock.patch.dict(os.environ, _clean_tok_cache_env(), clear=True):
            self.assertEqual(
                resolve_prefix_tok_cache_limits(
                    server._PREFIX_TOK_CACHE_MAX_ENTRIES,
                    server._PREFIX_TOK_CACHE_MAX_BYTES,
                    server._PREFIX_TOK_CACHE_MAX_SIBLINGS_PER_HEAD,
                ),
                (8, 12 * 1024 * 1024, 2),
            )
            # Existing monkeypatches of server._PREFIX_TOK_CACHE_MAX_* remain effective when env is unset.
            with mock.patch.object(server, "_PREFIX_TOK_CACHE_MAX_ENTRIES", 5), \
                 mock.patch.object(server, "_PREFIX_TOK_CACHE_MAX_BYTES", 123456), \
                 mock.patch.object(server, "_PREFIX_TOK_CACHE_MAX_SIBLINGS_PER_HEAD", 4):
                self.assertEqual(
                    resolve_prefix_tok_cache_limits(
                        server._PREFIX_TOK_CACHE_MAX_ENTRIES,
                        server._PREFIX_TOK_CACHE_MAX_BYTES,
                        server._PREFIX_TOK_CACHE_MAX_SIBLINGS_PER_HEAD,
                    ),
                    (5, 123456, 4),
                )
                # 5-arg callers of _should_skip_sibling_put honor monkeypatched globals too.
                hit_meta = (8000, 8200, True)
                self.assertTrue(
                    server._should_skip_sibling_put(hit_meta, 8200, 50000, 100000, same_head_count=1)
                )
                self.assertFalse(
                    server._should_skip_sibling_put(hit_meta, 8200, 1000, 1000, same_head_count=3)
                )
                self.assertTrue(
                    server._should_skip_sibling_put(hit_meta, 8200, 1000, 1000, same_head_count=4)
                )

    def test_valid_env_overrides_clamps_and_hostile_inputs(self):
        defaults = (8, 12 * 1024 * 1024, 2)

        with mock.patch.dict(
            os.environ,
            _clean_tok_cache_env({
                "STRATA_PREFIX_TOK_CACHE_MAX_ENTRIES": "64",
                "STRATA_PREFIX_TOK_CACHE_MAX_MIB": "256",
                "STRATA_PREFIX_TOK_CACHE_MAX_SIBLINGS": "32",
            }),
            clear=True,
        ):
            self.assertEqual(resolve_prefix_tok_cache_limits(*defaults), (64, 256 * 1024 * 1024, 32))

        # Lower positive bound (1) and upper clamps (999999 -> 256 / 1024 MiB / 128).
        with mock.patch.dict(
            os.environ,
            _clean_tok_cache_env({
                "STRATA_PREFIX_TOK_CACHE_MAX_ENTRIES": "1",
                "STRATA_PREFIX_TOK_CACHE_MAX_MIB": "1",
                "STRATA_PREFIX_TOK_CACHE_MAX_SIBLINGS": "1",
            }),
            clear=True,
        ):
            self.assertEqual(resolve_prefix_tok_cache_limits(*defaults), (1, 1 * 1024 * 1024, 1))

        with mock.patch.dict(
            os.environ,
            _clean_tok_cache_env({
                "STRATA_PREFIX_TOK_CACHE_MAX_ENTRIES": "999999",
                "STRATA_PREFIX_TOK_CACHE_MAX_MIB": "999999",
                "STRATA_PREFIX_TOK_CACHE_MAX_SIBLINGS": "999999",
            }),
            clear=True,
        ):
            self.assertEqual(resolve_prefix_tok_cache_limits(*defaults), (256, 1024 * 1024 * 1024, 128))

        # Zero, negative, empty, whitespace, float, non-integer, and huge-digit hostile inputs fall back cleanly.
        for bad in ("0", "-1", "-999", "", "   ", "abc", "12.5", "64m", "1_000", "True", "9" * 5000):
            with mock.patch.dict(
                os.environ,
                _clean_tok_cache_env({
                    "STRATA_PREFIX_TOK_CACHE_MAX_ENTRIES": bad,
                    "STRATA_PREFIX_TOK_CACHE_MAX_MIB": bad,
                    "STRATA_PREFIX_TOK_CACHE_MAX_SIBLINGS": bad,
                }),
                clear=True,
            ):
                self.assertEqual(
                    resolve_prefix_tok_cache_limits(*defaults),
                    defaults,
                    f"hostile input {bad!r} should fall back to defaults",
                )

    def test_end_to_end_24_sessions_and_8_siblings_default_vs_team_scale(self):
        tok = _make_mini_bpe_tokenizer()
        # Build 24 distinct sessions (unique head_hash) plus 8 siblings sharing one repo prefix head_hash.
        unique_prompts = [
            f"session_{s:02d}_root:\n"
            + "".join(f"s{s:02d}_row_{i:03d}: metric status ok value={(i * 7 + s) % 97}\n" for i in range(140))
            for s in range(24)
        ]
        repo_head = "shared_repo_prefix:\n" + "".join(
            f"repo_file_{i:03d}: shared context status ok value={(i * 13) % 101}\n" for i in range(140)
        )
        sibling_prompts = [
            repo_head + f"agent_branch_{b:02d}: summarize shard {b:02d} status.\n"
            for b in range(8)
        ]
        # Sanity: all prompts exceed _PREFIX_TOK_CACHE_MIN_CHARS, unique heads are distinct, siblings share one head.
        self.assertGreater(len(repo_head), server._PREFIX_TOK_CACHE_MIN_CHARS)
        unique_heads = {hash(p[:server._PREFIX_TOK_CACHE_MIN_CHARS]) for p in unique_prompts}
        self.assertEqual(len(unique_heads), 24)
        repo_head_hash = hash(repo_head[:server._PREFIX_TOK_CACHE_MIN_CHARS])
        self.assertNotIn(repo_head_hash, unique_heads)
        for sp in sibling_prompts:
            self.assertEqual(hash(sp[:server._PREFIX_TOK_CACHE_MIN_CHARS]), repo_head_hash)

        unique_ids = [tok.encode(p, parse_special=True) for p in unique_prompts]
        sibling_ids = [tok.encode(p, parse_special=True) for p in sibling_prompts]

        def populate(svc: Service) -> None:
            svc.prompts = None
            for p, ids in zip(unique_prompts, unique_ids):
                got, meta = svc._try_shared_prefix_encode(p, ())
                self.assertIsNone(got)
                svc._shared_prefix_tok_cache_put(p, (), ids, hit_meta=meta)
            for idx, (sp, sids) in enumerate(zip(sibling_prompts, sibling_ids)):
                got, meta = svc._try_shared_prefix_encode(sp, (), head_hash=repo_head_hash)
                if idx == 0:
                    self.assertIsNone(got)
                    self.assertIsNone(meta)
                    svc._shared_prefix_tok_cache_put(sp, (), sids, head_hash=repo_head_hash, hit_meta=None)
                else:
                    self.assertEqual(got, sids)
                    self.assertIsNotNone(meta)
                    svc._shared_prefix_tok_cache_put(sp, (), sids, head_hash=repo_head_hash, hit_meta=meta)

        # 1) Default limits (8 entries, 12 MiB, 2 siblings/head): older sessions evicted and siblings capped at 2.
        with mock.patch.dict(os.environ, _clean_tok_cache_env({"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}), clear=True):
            svc_default = _make_service(tok)
            populate(svc_default)
            self.assertLessEqual(len(svc_default._shared_prefix_tok_cache), server._PREFIX_TOK_CACHE_MAX_ENTRIES)
            repo_entries_default = [
                e for e in svc_default._shared_prefix_tok_cache.values() if e.head_hash == repo_head_hash
            ]
            self.assertEqual(len(repo_entries_default), server._PREFIX_TOK_CACHE_MAX_SIBLINGS_PER_HEAD)
            # Earliest sessions were evicted from the 8-entry LRU and miss.
            miss_ids, _ = svc_default._try_shared_prefix_encode(unique_prompts[0] + "turn2_followup\n", ())
            self.assertIsNone(miss_ids)

        # 2) Team-scale env overrides (64 entries, 64 MiB, 16 siblings/head): all 24 sessions + all 8 siblings stay
        #    cached and hit cleanly with bit-exact token IDs.
        with mock.patch.dict(
            os.environ,
            _clean_tok_cache_env({
                "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
                "STRATA_PREFIX_TOK_CACHE_MAX_ENTRIES": "64",
                "STRATA_PREFIX_TOK_CACHE_MAX_MIB": "64",
                "STRATA_PREFIX_TOK_CACHE_MAX_SIBLINGS": "16",
            }),
            clear=True,
        ):
            svc_team = _make_service(tok)
            populate(svc_team)
            self.assertEqual(len(svc_team._shared_prefix_tok_cache), 24 + 8)
            repo_entries_team = [
                e for e in svc_team._shared_prefix_tok_cache.values() if e.head_hash == repo_head_hash
            ]
            self.assertEqual(len(repo_entries_team), 8)

            # Every one of the 24 sessions hits incrementally on a Wave-2 follow-up turn.
            for idx, p in enumerate(unique_prompts):
                followup = p + f"wave2_user_turn_{idx:02d}: ok\n"
                want = tok.encode(followup, parse_special=True)
                got, meta = svc_team._try_shared_prefix_encode(followup, ())
                self.assertEqual(got, want, f"session {idx} should hit cache cleanly")
                self.assertIsNotNone(meta)

            # Every one of the 8 siblings hits cleanly (exact and follow-up).
            for idx, sp in enumerate(sibling_prompts):
                got_exact, meta_exact = svc_team._try_shared_prefix_encode(sp, (), head_hash=repo_head_hash)
                self.assertEqual(got_exact, sibling_ids[idx], f"sibling {idx} exact hit mismatch")
                self.assertIsNotNone(meta_exact)

                followup = sp + f"sibling_wave2_{idx:02d}: ok\n"
                want = tok.encode(followup, parse_special=True)
                got_inc, meta_inc = svc_team._try_shared_prefix_encode(followup, (), head_hash=repo_head_hash)
                self.assertEqual(got_inc, want, f"sibling {idx} follow-up hit mismatch")
                self.assertIsNotNone(meta_inc)


class SharedPrefixSlotsConfigAndCliTests(unittest.TestCase):
    def test_effective_shared_prefix_slots_validation(self):
        self.assertIsNone(effective_shared_prefix_slots({}))
        self.assertIsNone(effective_shared_prefix_slots({"shared_prefix_slots": None, "args": ["--model", "m.gguf"]}))

        for valid in (1, 4, 32, 256):
            self.assertEqual(effective_shared_prefix_slots({"shared_prefix_slots": valid}), valid)
            self.assertEqual(
                effective_shared_prefix_slots({"args": ["--model", "m.gguf", "--shared-prefix-slots", str(valid)]}),
                valid,
            )
            self.assertEqual(
                effective_shared_prefix_slots({"args": [f"--shared-prefix-slots={valid}"]}),
                valid,
            )

        for bad in (0, -1, 257, True, False, 4.5, "16", "abc"):
            with self.assertRaises(ValueError, msg=f"config value {bad!r} must fail"):
                effective_shared_prefix_slots({"shared_prefix_slots": bad})

        for bad_arg in ("0", "-1", "257", "abc", "12.5", "", " 8 "):
            with self.assertRaises(ValueError, msg=f"arg value {bad_arg!r} must fail"):
                effective_shared_prefix_slots({"args": ["--shared-prefix-slots", bad_arg]})
        with self.assertRaises(ValueError):
            effective_shared_prefix_slots({"args": ["--shared-prefix-slots"]})

    def test_engine_args_forwarding_and_backward_compatibility(self):
        with tempfile.TemporaryDirectory() as d:
            new_dir = Path(d) / "new"
            old_dir = Path(d) / "old"
            new_dir.mkdir()
            old_dir.mkdir()
            new_exe = new_dir / "strata-poly"
            old_exe = old_dir / "strata-poly"
            new_exe.write_bytes(b"strata-poly binary supporting --shared-prefix-slots flag")
            old_exe.write_bytes(b"older strata-poly binary without new slot flag")

            base_new = {"exe": str(new_exe), "args": ["--model", "m.gguf"]}
            base_old = {"exe": str(old_exe), "args": ["--model", "m.gguf"]}

            # Default-OFF: unset / None forwards nothing (byte-identical).
            self.assertEqual(engine_args(base_new, str(new_exe)), ["--model", "m.gguf"])
            self.assertEqual(
                engine_args({**base_new, "shared_prefix_slots": None}, str(new_exe)),
                ["--model", "m.gguf"],
            )

            # Explicitly set + binary supports flag -> forwarded.
            self.assertEqual(
                engine_args({**base_new, "shared_prefix_slots": 32}, str(new_exe)),
                ["--model", "m.gguf", "--shared-prefix-slots", "32"],
            )
            self.assertEqual(
                engine_args({**base_new, "shared_prefix_slots": 1}, str(new_exe)),
                ["--model", "m.gguf", "--shared-prefix-slots", "1"],
            )
            self.assertEqual(
                engine_args({**base_new, "shared_prefix_slots": 256}, str(new_exe)),
                ["--model", "m.gguf", "--shared-prefix-slots", "256"],
            )

            # Old binary lacking --shared-prefix-slots -> skipped gracefully.
            self.assertEqual(
                engine_args({**base_old, "shared_prefix_slots": 32}, str(old_exe)),
                ["--model", "m.gguf"],
            )

            # Missing / unreadable binary path -> engine_has_text returns None -> skipped gracefully.
            missing_exe = str(Path(d) / "missing" / "strata-poly")
            self.assertEqual(
                engine_args({"exe": missing_exe, "args": ["--model", "m.gguf"], "shared_prefix_slots": 32}, missing_exe),
                ["--model", "m.gguf"],
            )

            # Top-level config / CLI override replaces older --shared-prefix-slots in args (space and '=' forms).
            self.assertEqual(
                engine_args(
                    {
                        "exe": str(new_exe),
                        "args": ["--model", "m.gguf", "--shared-prefix-slots", "8"],
                        "shared_prefix_slots": 32,
                    },
                    str(new_exe),
                ),
                ["--model", "m.gguf", "--shared-prefix-slots", "32"],
            )
            self.assertEqual(
                engine_args(
                    {
                        "exe": str(new_exe),
                        "args": ["--model", "m.gguf", "--shared-prefix-slots=8"],
                        "shared_prefix_slots": 32,
                    },
                    str(new_exe),
                ),
                ["--model", "m.gguf", "--shared-prefix-slots", "32"],
            )

            # Args-only --shared-prefix-slots (space and '=' forms): canonicalized for new binary, stripped for old.
            self.assertEqual(
                engine_args(
                    {
                        "exe": str(new_exe),
                        "args": ["--model", "m.gguf", "--shared-prefix-slots", "8"],
                    },
                    str(new_exe),
                ),
                ["--model", "m.gguf", "--shared-prefix-slots", "8"],
            )
            self.assertEqual(
                engine_args(
                    {
                        "exe": str(new_exe),
                        "args": ["--model", "m.gguf", "--shared-prefix-slots=16"],
                    },
                    str(new_exe),
                ),
                ["--model", "m.gguf", "--shared-prefix-slots", "16"],
            )
            # Old binary with --shared-prefix-slots in args (with or without top-level override) strips cleanly.
            self.assertEqual(
                engine_args(
                    {
                        "exe": str(old_exe),
                        "args": ["--model", "m.gguf", "--shared-prefix-slots", "8"],
                    },
                    str(old_exe),
                ),
                ["--model", "m.gguf"],
            )
            self.assertEqual(
                engine_args(
                    {
                        "exe": str(old_exe),
                        "args": ["--model", "m.gguf", "--shared-prefix-slots", "8"],
                        "shared_prefix_slots": 32,
                    },
                    str(old_exe),
                ),
                ["--model", "m.gguf"],
            )
            self.assertEqual(
                engine_args(
                    {
                        "exe": str(old_exe),
                        "args": ["--model", "m.gguf", "--shared-prefix-slots=16"],
                    },
                    str(old_exe),
                ),
                ["--model", "m.gguf"],
            )

            # Relative cfg["exe"] + cfg["cwd"] resolves accurately for both new and old binaries.
            self.assertEqual(
                engine_args(
                    {
                        "exe": "new/strata-poly",
                        "cwd": d,
                        "args": ["--model", "m.gguf"],
                        "shared_prefix_slots": 24,
                    },
                ),
                ["--model", "m.gguf", "--shared-prefix-slots", "24"],
            )
            self.assertEqual(
                engine_args(
                    {
                        "exe": "old/strata-poly",
                        "cwd": d,
                        "args": ["--model", "m.gguf", "--shared-prefix-slots", "8"],
                        "shared_prefix_slots": 24,
                    },
                ),
                ["--model", "m.gguf"],
            )
            self.assertEqual(
                engine_args(
                    {
                        "exe": "new/strata-poly",
                        "cwd": d,
                        "args": ["--model", "m.gguf", "--shared-prefix-slots=16"],
                    },
                    "new/strata-poly",
                ),
                ["--model", "m.gguf", "--shared-prefix-slots", "16"],
            )

            with self.assertRaises(ValueError):
                engine_args(
                    {
                        "exe": str(new_exe),
                        "args": ["--model", "m.gguf", "--shared-prefix-slots", "0"],
                    },
                    str(new_exe),
                )

            # Non-poly engine does not receive strata-poly-only flag.
            non_poly_exe = new_dir / "strata"
            non_poly_exe.write_bytes(b"binary with --shared-prefix-slots")
            self.assertEqual(
                engine_args(
                    {"exe": str(non_poly_exe), "args": ["--model", "m.gguf"], "shared_prefix_slots": 16},
                    str(non_poly_exe),
                ),
                ["--model", "m.gguf"],
            )

            # Invalid values raise ValueError in engine_args even on older binaries.
            for bad in (0, -1, 257, "abc"):
                with self.assertRaises(ValueError):
                    engine_args({**base_old, "shared_prefix_slots": bad}, str(old_exe))

    def test_model_settings_and_cli_validation(self):
        cfg = {"exe": "strata-poly", "args": ["--model", "m.gguf"]}
        self.assertIsNone(model_settings(cfg)["shared_prefix_slots"])
        self.assertEqual(model_settings({**cfg, "shared_prefix_slots": 16})["shared_prefix_slots"], 16)
        st = model_settings({**cfg, "shared_prefix_slots": 16}, overrides={"shared_prefix_slots": 64})
        self.assertEqual(st["shared_prefix_slots"], 64)

        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja"))
        svc.apply_settings(st)
        self.assertEqual(svc.shared_prefix_slots, 64)

        for bad in (0, -1, 257, "abc", True):
            with self.assertRaises(ValueError):
                model_settings({**cfg, "shared_prefix_slots": bad})
            with self.assertRaises(ValueError):
                model_settings(cfg, overrides={"shared_prefix_slots": bad})

        with tempfile.TemporaryDirectory() as d:
            bad_cfg_path = Path(d) / "bad_slots.json"
            bad_cfg_path.write_text(
                json.dumps({"exe": "strata-poly", "args": ["--model", "m.gguf"], "shared_prefix_slots": 257}),
                encoding="utf-8",
            )
            bad_args_path = Path(d) / "bad_slots_args.json"
            bad_args_path.write_text(
                json.dumps({"exe": "strata-poly", "args": ["--model", "m.gguf", "--shared-prefix-slots", "0"]}),
                encoding="utf-8",
            )
            for bad_argv, expect in (
                (["--engine", "mock", "--shared-prefix-slots", "0"], "1..256"),
                (["--engine", "mock", "--shared-prefix-slots", "257"], "1..256"),
                (["--engine", "mock", "--shared-prefix-slots", "-1"], "1..256"),
                (["--engine", "mock", "--shared-prefix-slots", "abc"], "invalid int"),
                (["--engine", "mock", "--config", str(bad_cfg_path)], "1..256"),
                (["--engine", "mock", "--config", str(bad_args_path)], "1..256"),
            ):
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                    server_main(bad_argv)
                self.assertEqual(cm.exception.code, 2, (bad_argv, err.getvalue()))
                self.assertIn(expect, err.getvalue())


if __name__ == "__main__":
    unittest.main()
