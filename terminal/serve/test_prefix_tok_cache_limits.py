"""Unit tests for opt-in `_PREFIX_TOK_CACHE` sizing and `--shared-prefix-slots` plumbing.

    python3 -m pytest terminal/serve/test_prefix_tok_cache_limits.py -v
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[1]
if str(TERM_DIR) not in sys.path:
    sys.path.insert(0, str(TERM_DIR))
if str(TERM_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(TERM_DIR / "tools"))

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    ClientGone,
    MockEngine,
    Service,
    effective_shared_prefix_slots,
    engine_args,
    main as server_main,
    model_settings,
)
from serve.server_parts.prefix_tok_cache import (  # noqa: E402
    LONG_TOK_SERIALIZE_MIN_CHARS,
    acquire_long_tok_lock,
    resolve_prefix_tok_cache_limits,
)
from serve.test_parallel import _make_mini_bpe_tokenizer  # noqa: E402
from strata_tokenizer import PromptEncoder  # noqa: E402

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


def _build_shared_prefix(tag: str = "shared", n_rows: int = 160) -> str:
    return "".join(
        f"{tag}_row_{i:04d}: metric status ok value={(i * 17) % 997}\n"
        for i in range(n_rows)
    )


def _build_long_text(tag: str, min_chars: int = LONG_TOK_SERIALIZE_MIN_CHARS + 1024) -> str:
    chunks: list[str] = []
    total = 0
    i = 0
    while total < min_chars:
        line = f"{tag}_line_{i:04d}: payload alpha beta gamma value={(i * 29) % 991}\n"
        chunks.append(line)
        total += len(line)
        i += 1
    return "".join(chunks)


class _HandoffRaceLock:
    """Deterministic lock wrapper that triggers `cancel.set()` immediately after acquiring."""

    def __init__(self, cancel: threading.Event, *, fail_nonblocking: bool = True):
        self._lock = threading.Lock()
        self._cancel = cancel
        self._fail_nonblocking = fail_nonblocking
        self.acquire_calls = 0
        self.release_calls = 0

    def acquire(self, blocking: bool = True, timeout: float = -1):
        self.acquire_calls += 1
        if not blocking and self._fail_nonblocking:
            return False
        got = self._lock.acquire() if timeout < 0 else self._lock.acquire(timeout=timeout)
        if got:
            self._cancel.set()
        return got

    def release(self) -> None:
        self.release_calls += 1
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()


class LongTokGilAntiConvoyTests(unittest.TestCase):
    def _prime_indexed_shared_prefix(self, svc: Service, shared: str) -> None:
        svc.encode_prompt([{"role": "user", "content": shared + "PRIME_SEED\n"}], None, {})
        entries = list(svc._shared_prefix_tok_cache.values())
        self.assertGreaterEqual(len(entries), 1)
        for entry in entries:
            server._ensure_entry_byte_index(svc.tok, entry)
            self.assertIsNotNone(entry.cum_bytes)

    def test_acquire_long_tok_lock_boundaries_cancel_race_and_exceptions(self):
        self.assertEqual(LONG_TOK_SERIALIZE_MIN_CHARS, 16384)

        # 1) lock is None or n_chars < min_chars bypasses completely (zero lock interaction).
        held = threading.Lock()
        held.acquire()
        try:
            pre_cancel = threading.Event()
            pre_cancel.set()
            entered = False
            with acquire_long_tok_lock(None, LONG_TOK_SERIALIZE_MIN_CHARS + 5000, cancel=pre_cancel,
                                       client_gone_exc=ClientGone):
                entered = True
            self.assertTrue(entered)

            entered = False
            with acquire_long_tok_lock(held, LONG_TOK_SERIALIZE_MIN_CHARS - 1, cancel=pre_cancel,
                                       client_gone_exc=ClientGone):
                entered = True
            self.assertTrue(entered)
        finally:
            held.release()

        # 2) Pre-cancelled caller raises client_gone_exc (or InterruptedError when None) without acquiring lock.
        lock = threading.Lock()
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(ClientGone):
            with acquire_long_tok_lock(lock, LONG_TOK_SERIALIZE_MIN_CHARS, cancel=cancel, client_gone_exc=ClientGone):
                self.fail("must not enter body when already cancelled")
        self.assertFalse(lock.locked())

        with self.assertRaises(InterruptedError):
            with acquire_long_tok_lock(lock, LONG_TOK_SERIALIZE_MIN_CHARS, cancel=cancel):
                self.fail("must not enter body when already cancelled")
        self.assertFalse(lock.locked())

        # 3) Post-acquire cancellation race (both blocking-timeout handoff and non-blocking handoff):
        #    lock is released cleanly and body is never executed.
        for fail_nb in (True, False):
            race_cancel = threading.Event()
            race_lock = _HandoffRaceLock(race_cancel, fail_nonblocking=fail_nb)
            body_ran = False
            with self.assertRaises(ClientGone):
                with acquire_long_tok_lock(race_lock, LONG_TOK_SERIALIZE_MIN_CHARS, cancel=race_cancel,
                                           client_gone_exc=ClientGone):
                    body_ran = True
            self.assertFalse(body_ran)
            self.assertEqual(race_lock.release_calls, 1)
            self.assertFalse(race_lock.locked())

        # 4) Exception inside body releases lock cleanly.
        with self.assertRaises(RuntimeError):
            with acquire_long_tok_lock(lock, LONG_TOK_SERIALIZE_MIN_CHARS, client_gone_exc=ClientGone):
                self.assertTrue(lock.locked())
                raise RuntimeError("boom")
        self.assertFalse(lock.locked())

        # 5) before_acquire callback: skipped when bypassed (< min_chars or lock is None), called before acquire otherwise.
        before_calls: list[bool] = []
        with acquire_long_tok_lock(None, LONG_TOK_SERIALIZE_MIN_CHARS + 10,
                                   before_acquire=lambda: before_calls.append(True)):
            pass
        with acquire_long_tok_lock(lock, LONG_TOK_SERIALIZE_MIN_CHARS - 1,
                                   before_acquire=lambda: before_calls.append(True)):
            pass
        self.assertEqual(before_calls, [])
        with acquire_long_tok_lock(lock, LONG_TOK_SERIALIZE_MIN_CHARS,
                                   before_acquire=lambda: before_calls.append(lock.locked())):
            self.assertTrue(lock.locked())
        self.assertEqual(before_calls, [False])
        self.assertFalse(lock.locked())

    def test_short_tail_shared_prefix_stays_lockfree_and_concurrent(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        shared = _build_shared_prefix("short_tail")
        self.assertGreater(len(shared), server._PREFIX_TOK_CACHE_MIN_CHARS)
        n_threads = 4
        msgs_list = [[{"role": "user", "content": shared + f"short_q_{i}: summarize status.\n"}] for i in range(n_threads)]
        expected = [
            tok.encode(svc.render_prompt(m, None, {}), parse_special=True)
            for m in msgs_list
        ]

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            self._prime_indexed_shared_prefix(svc, shared)

            barrier = threading.Barrier(n_threads, timeout=5.0)
            orig_encode = tok.encode
            in_flight = 0
            max_in_flight = 0
            state_lock = threading.Lock()

            def spy_encode(text, parse_special=False, plain=()):
                nonlocal in_flight, max_in_flight
                self.assertLess(len(text), LONG_TOK_SERIALIZE_MIN_CHARS)
                with state_lock:
                    in_flight += 1
                    if in_flight > max_in_flight:
                        max_in_flight = in_flight
                try:
                    barrier.wait()
                    return orig_encode(text, parse_special=parse_special, plain=plain)
                finally:
                    with state_lock:
                        in_flight -= 1

            # Hold _long_tok_lock across all 4 short-tail shared-prefix hits: proves zero lock interaction AND concurrency.
            with mock.patch.object(tok, "encode", side_effect=spy_encode), svc._long_tok_lock:
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    got = list(pool.map(lambda m: svc.encode_prompt(m, None, {}), msgs_list))

            self.assertEqual(got, expected)
            self.assertGreaterEqual(max_in_flight, 2)
            self.assertEqual(max_in_flight, n_threads)
            self.assertGreaterEqual(svc._shared_prefix_tok_hits, n_threads)

    def test_long_tail_shared_prefix_serializes_with_bit_exact_ids(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        shared = _build_shared_prefix("long_tail")
        n_threads = 4
        msgs_list = [
            [{"role": "user", "content": shared + _build_long_text(f"unique_tail_{i}")}]
            for i in range(n_threads)
        ]
        expected = [
            tok.encode(svc.render_prompt(m, None, {}), parse_special=True)
            for m in msgs_list
        ]

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            self._prime_indexed_shared_prefix(svc, shared)

            start_barrier = threading.Barrier(n_threads, timeout=5.0)
            orig_encode = tok.encode
            in_flight = 0
            max_in_flight = 0
            encode_calls = 0
            state_lock = threading.Lock()

            def spy_encode(text, parse_special=False, plain=()):
                nonlocal in_flight, max_in_flight, encode_calls
                self.assertGreaterEqual(len(text), LONG_TOK_SERIALIZE_MIN_CHARS)
                self.assertTrue(svc._long_tok_lock.locked())
                with state_lock:
                    encode_calls += 1
                    in_flight += 1
                    if in_flight > max_in_flight:
                        max_in_flight = in_flight
                try:
                    time.sleep(0.03)
                    return orig_encode(text, parse_special=parse_special, plain=plain)
                finally:
                    with state_lock:
                        in_flight -= 1

            def run_one(m):
                start_barrier.wait()
                return svc.encode_prompt(m, None, {})

            with mock.patch.object(tok, "encode", side_effect=spy_encode):
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    got = list(pool.map(run_one, msgs_list))

            self.assertEqual(got, expected)
            self.assertEqual(encode_calls, n_threads)
            self.assertEqual(max_in_flight, 1)
            self.assertGreaterEqual(svc._shared_prefix_tok_hits, n_threads)
            self.assertFalse(svc._long_tok_lock.locked())

    def test_cold_s0_long_prompts_serialize_in_prompt_encoder_and_no_prompts(self):
        tok = _make_mini_bpe_tokenizer()
        n_threads = 4
        # Distinct first 4096 chars => distinct head_hash (cold S0 miss) and no PromptEncoder prefix match (src is None).
        msgs_list = [
            [{"role": "user", "content": _build_long_text(f"cold_s0_req_{i}")}]
            for i in range(n_threads)
        ]

        # 1) PromptEncoder path (src is None)
        svc_pe = _make_service(tok)
        self.assertIsInstance(svc_pe.prompts, PromptEncoder)
        expected = [
            tok.encode(svc_pe.render_prompt(m, None, {}), parse_special=True)
            for m in msgs_list
        ]

        start_barrier = threading.Barrier(n_threads, timeout=5.0)
        orig_encode_marked = tok.encode_marked
        in_flight = 0
        max_in_flight = 0
        marked_calls = 0
        state_lock = threading.Lock()

        def spy_encode_marked(text, parse_special=False, plain=()):
            nonlocal in_flight, max_in_flight, marked_calls
            self.assertGreaterEqual(len(text), LONG_TOK_SERIALIZE_MIN_CHARS)
            self.assertTrue(svc_pe._long_tok_lock.locked())
            with state_lock:
                marked_calls += 1
                in_flight += 1
                if in_flight > max_in_flight:
                    max_in_flight = in_flight
            try:
                time.sleep(0.03)
                return orig_encode_marked(text, parse_special=parse_special, plain=plain)
            finally:
                with state_lock:
                    in_flight -= 1

        def run_pe(m):
            start_barrier.wait()
            return svc_pe.encode_prompt(m, None, {})

        with mock.patch.object(tok, "encode_marked", side_effect=spy_encode_marked):
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                got_pe = list(pool.map(run_pe, msgs_list))

        self.assertEqual(got_pe, expected)
        self.assertEqual(marked_calls, n_threads)
        self.assertEqual(max_in_flight, 1)
        self.assertFalse(svc_pe._long_tok_lock.locked())

        # 2) self.prompts is None fallback path
        svc_raw = _make_service(tok)
        svc_raw.prompts = None
        start_barrier_raw = threading.Barrier(n_threads, timeout=5.0)
        orig_encode = tok.encode
        in_flight = 0
        max_in_flight = 0
        raw_calls = 0

        def spy_raw_encode(text, parse_special=False, plain=()):
            nonlocal in_flight, max_in_flight, raw_calls
            self.assertGreaterEqual(len(text), LONG_TOK_SERIALIZE_MIN_CHARS)
            self.assertTrue(svc_raw._long_tok_lock.locked())
            with state_lock:
                raw_calls += 1
                in_flight += 1
                if in_flight > max_in_flight:
                    max_in_flight = in_flight
            try:
                time.sleep(0.03)
                return orig_encode(text, parse_special=parse_special, plain=plain)
            finally:
                with state_lock:
                    in_flight -= 1

        def run_raw(m):
            start_barrier_raw.wait()
            return svc_raw.encode_prompt(m, None, {})

        with mock.patch.object(tok, "encode", side_effect=spy_raw_encode):
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                got_raw = list(pool.map(run_raw, msgs_list))

        self.assertEqual(got_raw, expected)
        self.assertEqual(raw_calls, n_threads)
        self.assertEqual(max_in_flight, 1)
        self.assertFalse(svc_raw._long_tok_lock.locked())

    def test_multiturn_short_tail_prompt_encoder_not_blocked_by_long_tok_lock(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        self.assertIsInstance(svc.prompts, PromptEncoder)

        turn1_msgs = [
            {"role": "user", "content": _build_long_text("turn1_context", min_chars=20000)},
            {"role": "assistant", "content": "Understood."},
        ]
        turn2_msgs = turn1_msgs + [{"role": "user", "content": "Short follow-up question?"}]
        turn2_rendered = svc.render_prompt(turn2_msgs, None, {})
        self.assertGreater(len(turn2_rendered), 20000)
        want_turn2 = tok.encode(turn2_rendered, parse_special=True)

        # Prime Turn 1 so PromptEncoder holds the 20K+ conversation with a special-token boundary near its end.
        svc.encode_prompt(turn1_msgs, None, {})
        self.assertEqual(len(svc.prompts.entries), 1)

        # Hold _long_tok_lock in the main thread while Turn 2 runs: Turn 2's incremental tail is << 16384 chars
        # so it must NOT block on _long_tok_lock.
        result_box: dict[str, object] = {}
        orig_encode_marked = tok.encode_marked
        pe_marked_lens: list[int] = []

        def spy_turn2_marked(text, parse_special=False, plain=()):
            pe_marked_lens.append(len(text))
            return orig_encode_marked(text, parse_special=parse_special, plain=plain)

        def worker():
            try:
                t0 = time.monotonic()
                result_box["ids"] = svc.encode_prompt(turn2_msgs, None, {})
                result_box["elapsed"] = time.monotonic() - t0
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                result_box["exc"] = exc

        with mock.patch.object(tok, "encode_marked", side_effect=spy_turn2_marked), svc._long_tok_lock:
            th = threading.Thread(target=worker)
            th.start()
            th.join(timeout=2.0)
            self.assertFalse(th.is_alive(), "short-tail multi-turn PromptEncoder must not block on _long_tok_lock")

        self.assertNotIn("exc", result_box)
        self.assertEqual(result_box["ids"], want_turn2)
        self.assertEqual(len(pe_marked_lens), 1)
        self.assertLess(pe_marked_lens[0], LONG_TOK_SERIALIZE_MIN_CHARS)
        self.assertGreater(svc.prompts.last_reused, LONG_TOK_SERIALIZE_MIN_CHARS)

        # Verify PromptEncoder.encode_known_prefix passes segment length to encode_guard on both incremental and miss paths.
        seen_lens: list[int] = []
        pe = PromptEncoder(tok)
        p1 = svc.render_prompt(turn1_msgs, None, {})
        p2 = turn2_rendered
        p_other = _build_long_text("unrelated", min_chars=18000)

        def rec_guard(n: int):
            seen_lens.append(n)
            return acquire_long_tok_lock(None, n)

        self.assertEqual(pe.encode(p1, encode_guard=rec_guard), tok.encode(p1, parse_special=True))
        self.assertEqual(seen_lens[-1], len(p1))
        self.assertEqual(
            pe.encode_known_prefix(p2, shared_chars=len(p1) - 16, encode_guard=rec_guard),
            want_turn2,
        )
        self.assertLess(seen_lens[-1], LONG_TOK_SERIALIZE_MIN_CHARS)
        self.assertEqual(
            pe.encode_known_prefix(p_other, shared_chars=len(p1), encode_guard=rec_guard),
            tok.encode(p_other, parse_special=True),
        )
        self.assertEqual(seen_lens[-1], len(p_other))

    def test_cancel_while_queued_on_long_tok_lock_exits_fast_without_encoding(self):
        tok = _make_mini_bpe_tokenizer()
        shared = _build_shared_prefix("cancel_wait")

        # Case 1: Path A (shared-prefix long tail)
        svc_a = _make_service(tok)
        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            self._prime_indexed_shared_prefix(svc_a, shared)
            long_tail_msgs = [{"role": "user", "content": shared + _build_long_text("cancel_tail")}]
            cancel = threading.Event()
            encode_calls = 0
            raised: list[BaseException] = []

            def spy_encode(*args, **kwargs):
                nonlocal encode_calls
                encode_calls += 1
                raise AssertionError("tokenizer must not be called after cancel")

            def waiter():
                try:
                    svc_a.encode_prompt(long_tail_msgs, None, {}, cancel=cancel)
                except BaseException as exc:
                    raised.append(exc)

            with mock.patch.object(tok, "encode", side_effect=spy_encode), svc_a._long_tok_lock:
                th = threading.Thread(target=waiter)
                th.start()
                time.sleep(0.04)
                self.assertTrue(th.is_alive())
                t_cancel = time.monotonic()
                cancel.set()
                th.join(timeout=1.0)
                dt = time.monotonic() - t_cancel

            self.assertFalse(th.is_alive())
            self.assertLess(dt, 0.25)
            self.assertEqual(len(raised), 1)
            self.assertIsInstance(raised[0], ClientGone)
            self.assertEqual(encode_calls, 0)
            self.assertFalse(svc_a._long_tok_lock.locked())

        # Case 2: Path B (cold PromptEncoder long prompt) and Path B2 (prompts=None)
        for use_prompts in (True, False):
            svc_b = _make_service(tok)
            if not use_prompts:
                svc_b.prompts = None
            cold_msgs = [{"role": "user", "content": _build_long_text(f"cancel_cold_{use_prompts}")}]
            cancel = threading.Event()
            calls = 0
            raised = []

            def spy_block(*args, **kwargs):
                nonlocal calls
                calls += 1
                raise AssertionError("tokenizer must not be called for cancelled waiter")

            patch_attr = "encode_marked" if use_prompts else "encode"

            def waiter_b():
                try:
                    svc_b.encode_prompt(cold_msgs, None, {}, cancel=cancel)
                except BaseException as exc:
                    raised.append(exc)

            with mock.patch.object(tok, patch_attr, side_effect=spy_block), svc_b._long_tok_lock:
                th = threading.Thread(target=waiter_b)
                th.start()
                time.sleep(0.04)
                self.assertTrue(th.is_alive())
                t_cancel = time.monotonic()
                cancel.set()
                th.join(timeout=1.0)
                dt = time.monotonic() - t_cancel

            self.assertFalse(th.is_alive())
            self.assertLess(dt, 0.25)
            self.assertEqual(len(raised), 1)
            self.assertIsInstance(raised[0], ClientGone)
            self.assertEqual(calls, 0)
            self.assertFalse(svc_b._long_tok_lock.locked())

    def test_post_acquire_cancel_race_and_exception_safety_on_service(self):
        tok = _make_mini_bpe_tokenizer()
        shared = _build_shared_prefix("race_svc")

        # 1) Post-acquire cancel race on Path A (_try_shared_prefix_encode)
        svc = _make_service(tok)
        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            self._prime_indexed_shared_prefix(svc, shared)
            cancel = threading.Event()
            race_lock = _HandoffRaceLock(cancel, fail_nonblocking=True)
            svc._long_tok_lock = race_lock
            long_tail_msgs = [{"role": "user", "content": shared + _build_long_text("race_tail")}]
            tok_called = 0

            def spy_encode(*args, **kwargs):
                nonlocal tok_called
                tok_called += 1
                raise AssertionError("tok.encode must not run after post-acquire cancel")

            with mock.patch.object(tok, "encode", side_effect=spy_encode):
                with self.assertRaises(ClientGone):
                    svc.encode_prompt(long_tail_msgs, None, {}, cancel=cancel)
            self.assertEqual(tok_called, 0)
            self.assertEqual(race_lock.release_calls, 1)
            self.assertFalse(race_lock.locked())

        # 2) Post-acquire cancel race on Path B (cold PromptEncoder)
        svc_b = _make_service(tok)
        cancel_b = threading.Event()
        race_lock_b = _HandoffRaceLock(cancel_b, fail_nonblocking=True)
        svc_b._long_tok_lock = race_lock_b
        cold_msgs = [{"role": "user", "content": _build_long_text("race_cold")}]
        marked_called = 0

        def spy_marked(*args, **kwargs):
            nonlocal marked_called
            marked_called += 1
            raise AssertionError("tok.encode_marked must not run after post-acquire cancel")

        with mock.patch.object(tok, "encode_marked", side_effect=spy_marked):
            with self.assertRaises(ClientGone):
                svc_b.encode_prompt(cold_msgs, None, {}, cancel=cancel_b)
        self.assertEqual(marked_called, 0)
        self.assertEqual(race_lock_b.release_calls, 1)
        self.assertFalse(race_lock_b.locked())

        # 3) Exception safety on Path A & Path B: lock released cleanly and subsequent call succeeds.
        svc_exc = _make_service(tok)
        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            self._prime_indexed_shared_prefix(svc_exc, shared)
            fail_tail = [{"role": "user", "content": shared + _build_long_text("exc_tail_1")}]
            ok_tail = [{"role": "user", "content": shared + _build_long_text("exc_tail_2")}]
            want_ok = tok.encode(svc_exc.render_prompt(ok_tail, None, {}), parse_special=True)
            with mock.patch.object(tok, "encode", side_effect=RuntimeError("tail_encode_failed")):
                with self.assertRaises(RuntimeError):
                    svc_exc.encode_prompt(fail_tail, None, {})
            self.assertFalse(svc_exc._long_tok_lock.locked())
            self.assertEqual(svc_exc.encode_prompt(ok_tail, None, {}), want_ok)

            fail_cold = [{"role": "user", "content": _build_long_text("exc_cold_1")}]
            ok_cold = [{"role": "user", "content": _build_long_text("exc_cold_2")}]
            want_cold = tok.encode(svc_exc.render_prompt(ok_cold, None, {}), parse_special=True)
            with mock.patch.object(tok, "encode_marked", side_effect=RuntimeError("cold_encode_failed")):
                with self.assertRaises(RuntimeError):
                    svc_exc.encode_prompt(fail_cold, None, {})
            self.assertFalse(svc_exc._long_tok_lock.locked())
            self.assertEqual(svc_exc.encode_prompt(ok_cold, None, {}), want_cold)

    def test_service_new_and_custom_prompts_stub_compatibility(self):
        tok = _make_mini_bpe_tokenizer()
        shared = _build_shared_prefix("bare_double")
        full_svc = _make_service(tok)

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            self._prime_indexed_shared_prefix(full_svc, shared)
            long_prompt = full_svc.render_prompt(
                [{"role": "user", "content": shared + _build_long_text("double_tail")}],
                None,
                {},
            )
            want = tok.encode(long_prompt, parse_special=True)

            # Bare Service.__new__(Service) without _long_tok_lock attribute works cleanly.
            double = Service.__new__(Service)
            double.tok = tok
            double.prompts = None
            double._prompt_cache_lock = full_svc._prompt_cache_lock
            double._shared_prefix_tok_cache = full_svc._shared_prefix_tok_cache
            double._shared_prefix_tok_hits = 0
            double._shared_prefix_tok_gen = full_svc._shared_prefix_tok_gen
            double._prompt_cache_scope = full_svc._prompt_cache_scope
            self.assertFalse(hasattr(double, "_long_tok_lock"))

            got, meta = double._try_shared_prefix_encode(long_prompt, ())
            self.assertEqual(got, want)
            self.assertIsNotNone(meta)

        # Custom self.prompts stub without _supports_encode_guard / encode_guard kwarg works cleanly.
        class _LegacyPromptsStub:
            def __init__(self):
                self.lock = threading.Lock()
                self.entries: list = []
                self.last_reused = 0
                self.calls = 0

            def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
                self.calls += 1
                return tok.encode(text, parse_special=True, plain=plain)

        svc_stub = _make_service(tok)
        stub = _LegacyPromptsStub()
        svc_stub.prompts = stub
        cold_msgs = [{"role": "user", "content": _build_long_text("legacy_stub_prompt")}]
        want_stub = tok.encode(svc_stub.render_prompt(cold_msgs, None, {}), parse_special=True)
        self.assertEqual(svc_stub.encode_prompt(cold_msgs, None, {}), want_stub)
        self.assertEqual(stub.calls, 1)

        # Inner TypeError inside an encode_guard-supporting encoder is NOT swallowed.
        class _BrokenInnerTypeErrorPrompts:
            _supports_encode_guard = True

            def __init__(self):
                self.lock = threading.Lock()
                self.entries: list = []
                self.last_reused = 0

            def encode(self, text: str, plain=(), store: bool = True, *, encode_guard=None) -> list[int]:
                raise TypeError("inner_type_error_must_propagate")

        svc_err = _make_service(tok)
        svc_err.prompts = _BrokenInnerTypeErrorPrompts()
        with self.assertRaisesRegex(TypeError, "inner_type_error_must_propagate"):
            svc_err.encode_prompt(cold_msgs, None, {})

        # Monkeypatching a real PromptEncoder's `.encode` with a legacy 3-arg side_effect works cleanly.
        svc_patched = _make_service(tok)
        orig_pe_encode = svc_patched.prompts.encode
        patched_calls = 0

        def legacy_three_arg(prompt, plain, store):
            nonlocal patched_calls
            patched_calls += 1
            return orig_pe_encode(prompt, plain, store)

        with mock.patch.object(svc_patched.prompts, "encode", side_effect=legacy_three_arg):
            self.assertEqual(svc_patched.encode_prompt(cold_msgs, None, {}), want_stub)
        self.assertEqual(patched_calls, 1)

        # Monkeypatching `.encode` with `wraps=legacy_three_arg` also invokes 3-arg cleanly (zero TypeError).
        wraps_legacy_calls = 0

        def wrapped_legacy(prompt, plain, store):
            nonlocal wraps_legacy_calls
            wraps_legacy_calls += 1
            return orig_pe_encode(prompt, plain, store)

        svc_wraps = _make_service(tok)
        with mock.patch.object(svc_wraps.prompts, "encode", wraps=wrapped_legacy):
            self.assertEqual(svc_wraps.encode_prompt(cold_msgs, None, {}), want_stub)
        self.assertEqual(wraps_legacy_calls, 1)

        # Monkeypatching `.encode` with `wraps=guard_aware_fn` forwards `encode_guard`.
        received_guards: list[object] = []

        def guard_aware_fn(prompt, plain=(), store=True, *, encode_guard=None):
            received_guards.append(encode_guard)
            return orig_pe_encode(prompt, plain, store, encode_guard=encode_guard)

        svc_wraps_guard = _make_service(tok)
        with mock.patch.object(svc_wraps_guard.prompts, "encode", wraps=guard_aware_fn):
            self.assertEqual(svc_wraps_guard.encode_prompt(cold_msgs, None, {}), want_stub)
        self.assertEqual(len(received_guards), 1)
        self.assertTrue(callable(received_guards[0]))

        # PromptEncoder.encode_known_prefix advertises `_supports_encode_guard` and keeps 3-arg override compat on miss.
        self.assertIs(PromptEncoder.encode_known_prefix._supports_encode_guard, True)

        class _ThreeArgEncodeSub(PromptEncoder):
            def __init__(self, t):
                super().__init__(t)
                self.override_calls = 0

            def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
                self.override_calls += 1
                return super().encode(text, plain, store)

        sub_pe = _ThreeArgEncodeSub(tok)
        miss_text = "miss_prompt_text_for_subclass_check\n"
        self.assertEqual(
            sub_pe.encode_known_prefix(miss_text, shared_chars=16),
            tok.encode(miss_text, parse_special=True),
        )
        self.assertEqual(sub_pe.override_calls, 1)

    def test_unindexed_long_tail_releases_sp_encode_lock_no_hol_blocking(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        e1_prefix = _build_shared_prefix("hol_e1")
        e2_prefix = _build_shared_prefix("hol_e2")
        c2_t1_msgs = [
            {"role": "user", "content": _build_long_text("hol_c2_ctx", min_chars=20000)},
            {"role": "assistant", "content": "Acknowledged."},
        ]
        c2_t2_msgs = c2_t1_msgs + [{"role": "user", "content": "Short Turn 2 follow-up?"}]
        a_msgs = [{"role": "user", "content": e1_prefix + _build_long_text("hol_a_long_tail")}]
        d_msgs = [{"role": "user", "content": _build_shared_prefix("hol_d_fresh_5k", n_rows=100)}]
        e_msgs = [{"role": "user", "content": e2_prefix + "short_e2_followup\n"}]

        want_a = tok.encode(svc.render_prompt(a_msgs, None, {}), parse_special=True)
        want_c = tok.encode(svc.render_prompt(c2_t2_msgs, None, {}), parse_special=True)
        want_d = tok.encode(svc.render_prompt(d_msgs, None, {}), parse_special=True)
        want_e = tok.encode(svc.render_prompt(e_msgs, None, {}), parse_special=True)
        self.assertGreater(len(svc.render_prompt(d_msgs, None, {})), server._PREFIX_TOK_CACHE_MIN_CHARS)
        self.assertLess(len(svc.render_prompt(d_msgs, None, {})), LONG_TOK_SERIALIZE_MIN_CHARS)

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
            "STRATA_SHARED_PREFIX_PREINDEX": "0",
        }):
            # Prime un-indexed E1, un-indexed E2, and 20K conversation C2 in PromptEncoder.
            svc.encode_prompt([{"role": "user", "content": e1_prefix + "SEED_E1\n"}], None, {})
            svc.encode_prompt([{"role": "user", "content": e2_prefix + "SEED_E2\n"}], None, {})
            svc.encode_prompt(c2_t1_msgs, None, {})

            e1_hh = hash(svc.render_prompt([{"role": "user", "content": e1_prefix + "SEED_E1\n"}], None, {})[
                :server._PREFIX_TOK_CACHE_MIN_CHARS
            ])
            e2_hh = hash(svc.render_prompt([{"role": "user", "content": e2_prefix + "SEED_E2\n"}], None, {})[
                :server._PREFIX_TOK_CACHE_MIN_CHARS
            ])
            e1_entry = next(e for e in svc._shared_prefix_tok_cache.values() if e.head_hash == e1_hh)
            e2_entry = next(e for e in svc._shared_prefix_tok_cache.values() if e.head_hash == e2_hh)
            self.assertIsNone(e1_entry.cum_bytes)
            self.assertIsNone(e2_entry.cum_bytes)

            res_a: dict[str, object] = {}

            def run_a():
                try:
                    res_a["ids"] = svc.encode_prompt(a_msgs, None, {})
                except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                    res_a["exc"] = exc

            # Thread B (main thread) holds _long_tok_lock; Thread A hits un-indexed E1 with a long tail,
            # builds E1's index, releases _sp_encode_lock, and blocks on _long_tok_lock.
            with svc._long_tok_lock:
                th_a = threading.Thread(target=run_a)
                th_a.start()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if e1_entry.offset_checked and not svc._sp_encode_lock.locked():
                        break
                    time.sleep(0.005)
                self.assertTrue(e1_entry.offset_checked, "Thread A must build E1 byte index")
                self.assertFalse(svc._sp_encode_lock.locked(), "Thread A must release _sp_encode_lock before _long_tok_lock")
                self.assertTrue(th_a.is_alive(), "Thread A must remain blocked waiting for _long_tok_lock")

                # While Thread A is blocked on _long_tok_lock and Thread B still holds it,
                # Threads C (20K conv short Turn 2), D (fresh 5K short prompt), and E (un-indexed E2 short tail)
                # must ALL complete cleanly in < 0.5 s.
                t0 = time.monotonic()
                with ThreadPoolExecutor(max_workers=3) as pool:
                    fut_c = pool.submit(svc.encode_prompt, c2_t2_msgs, None, {})
                    fut_d = pool.submit(svc.encode_prompt, d_msgs, None, {})
                    fut_e = pool.submit(svc.encode_prompt, e_msgs, None, {})
                    got_c = fut_c.result(timeout=0.5)
                    got_d = fut_d.result(timeout=0.5)
                    got_e = fut_e.result(timeout=0.5)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 0.5)
                self.assertEqual(got_c, want_c)
                self.assertEqual(got_d, want_d)
                self.assertEqual(got_e, want_e)
                self.assertIsNotNone(e2_entry.cum_bytes)
                self.assertTrue(th_a.is_alive(), "Thread A must still be waiting while Thread B holds _long_tok_lock")

            # Once Thread B releases _long_tok_lock, Thread A completes bit-exact with no lock leaks or double-release.
            th_a.join(timeout=2.0)
            self.assertFalse(th_a.is_alive())
            self.assertNotIn("exc", res_a)
            self.assertEqual(res_a["ids"], want_a)
            self.assertFalse(svc._sp_encode_lock.locked())
            self.assertFalse(svc._long_tok_lock.locked())

    def test_unindexed_long_tail_cancel_after_sp_release_no_leak_or_double_release(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        e1_prefix = _build_shared_prefix("cancel_rel_e1")
        seed_msgs = [{"role": "user", "content": e1_prefix + "SEED_E1\n"}]
        long_msgs = [{"role": "user", "content": e1_prefix + _build_long_text("cancel_rel_tail")}]

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
            "STRATA_SHARED_PREFIX_PREINDEX": "0",
        }):
            svc.encode_prompt(seed_msgs, None, {})
            e1_entry = next(iter(svc._shared_prefix_tok_cache.values()))
            self.assertIsNone(e1_entry.cum_bytes)

            cancel = threading.Event()
            raised: list[BaseException] = []
            tok_calls = 0

            def spy_encode(*args, **kwargs):
                nonlocal tok_calls
                tok_calls += 1
                raise AssertionError("tokenizer must not be called for cancelled unindexed long-tail waiter")

            def run_waiter():
                try:
                    svc.encode_prompt(long_msgs, None, {}, cancel=cancel)
                except BaseException as exc:
                    raised.append(exc)

            with mock.patch.object(tok, "encode", side_effect=spy_encode), svc._long_tok_lock:
                th = threading.Thread(target=run_waiter)
                th.start()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if e1_entry.offset_checked and not svc._sp_encode_lock.locked():
                        break
                    time.sleep(0.005)
                self.assertTrue(e1_entry.offset_checked)
                self.assertFalse(svc._sp_encode_lock.locked())
                self.assertTrue(th.is_alive())

                t_cancel = time.monotonic()
                cancel.set()
                th.join(timeout=1.0)
                dt = time.monotonic() - t_cancel

            self.assertFalse(th.is_alive())
            self.assertLess(dt, 0.25)
            self.assertEqual(len(raised), 1)
            self.assertIsInstance(raised[0], ClientGone)
            self.assertEqual(tok_calls, 0)
            self.assertFalse(svc._sp_encode_lock.locked())
            self.assertFalse(svc._long_tok_lock.locked())
            # Verify _sp_encode_lock can be cleanly acquired and released (no corruption/double-release).
            self.assertTrue(svc._sp_encode_lock.acquire(blocking=False))
            svc._sp_encode_lock.release()

    def test_head_prefix_ids_guards_long_prefixes_and_bypasses_short(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)

        # Short head prefix (< 16384 chars) bypasses _long_tok_lock completely.
        short_head = [{"role": "system", "content": "Short system instructions."}]
        want_short = svc._head_prefix_ids(short_head, None, {})
        with svc._long_tok_lock:
            self.assertEqual(svc._head_prefix_ids(short_head, None, {}), want_short)

        # Long head prefixes (>= 16384 chars) serialize strictly under _long_tok_lock with bit-exact IDs.
        n_threads = 4
        heads = [[{"role": "system", "content": _build_long_text(f"head_pfx_{i}")}] for i in range(n_threads)]
        expected = [svc._head_prefix_ids(h, None, {}) for h in heads]

        start_barrier = threading.Barrier(n_threads, timeout=5.0)
        orig_encode = tok.encode
        in_flight = 0
        max_in_flight = 0
        calls = 0
        state_lock = threading.Lock()

        def spy_head_encode(text, parse_special=False, plain=()):
            nonlocal in_flight, max_in_flight, calls
            self.assertGreaterEqual(len(text), LONG_TOK_SERIALIZE_MIN_CHARS)
            self.assertTrue(svc._long_tok_lock.locked())
            with state_lock:
                calls += 1
                in_flight += 1
                if in_flight > max_in_flight:
                    max_in_flight = in_flight
            try:
                time.sleep(0.03)
                return orig_encode(text, parse_special=parse_special, plain=plain)
            finally:
                with state_lock:
                    in_flight -= 1

        def run_head(h):
            start_barrier.wait()
            return svc._head_prefix_ids(h, None, {})

        with mock.patch.object(tok, "encode", side_effect=spy_head_encode):
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                got = list(pool.map(run_head, heads))

        self.assertEqual(got, expected)
        self.assertEqual(calls, n_threads)
        self.assertEqual(max_in_flight, 1)
        self.assertFalse(svc._long_tok_lock.locked())


if __name__ == "__main__":
    unittest.main()
