"""Unit and protocol tests for Pillar 3 Track B4 Python TTFT fast paths.

Covers:
1. Fast C-loop `StrataEngine._encode_bin_tokens`: bit-exact equivalence, fallback for custom
   `__int__`-convertible iterables, `OverflowError` on out-of-range int32, and 128K speed sanity.
2. Zero-copy `Service._ids_digest`: bit-exact SHA-256 equivalence against `.tobytes()`.
3. Zero-copy `memoryview` byte-LCP fast-path in `StrataEngine._coalesce`: bit-exact LCP,
   verified `memoryview` dispatch, clean fallback on missing/mismatched/stale/non-bytes/big-endian,
   and `cancel._strata_prompt_bytes` synchronization across `generate_batched` legs.
4. Opt-in `STRATA_SHARED_PREFIX_PREINDEX` background `cum_bytes` pre-indexing: env toggle parsing,
   default-OFF zero-thread guarantee, opt-in async pre-indexing + lock-free hit, short/checked/missing
   `token_bytes` skips, bounded single-worker queue under burst, concurrent foreground dedup via
   `entry.index_lock`, and exception resilience.
"""
from __future__ import annotations

import array
import hashlib
import os
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[2]
for _p in (str(TERM_DIR), str(TERM_DIR / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    MockEngine,
    Service,
    StrataEngine,
    _shared_prefix_preindex_enabled,
)
from serve.test_parallel import FakeEngineCase, _make_mini_bpe_tokenizer  # noqa: E402


def _ref_encode_bin_tokens(prompt) -> bytes:
    arr = array.array("i", (int(t) for t in prompt))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _ref_ids_digest(ids) -> bytes:
    return hashlib.sha256(array.array("q", ids).tobytes()).digest()


def _ref_lcp(a, b) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


class _CustomInt:
    """Implements only `__int__` (not `__index__`), triggering `array.array('i', prompt)` TypeError fallback."""

    def __init__(self, v: int):
        self._v = v

    def __int__(self) -> int:
        return self._v


class _CustomIntIterable:
    def __init__(self, values):
        self._values = list(values)

    def __iter__(self):
        return (_CustomInt(v) for v in self._values)


def _bare_coalesce_engine(batch: int = 6) -> StrataEngine:
    e = object.__new__(StrataEngine)
    e.batch = batch
    e.slot_groups = 1
    e.slot_group = [0] * batch
    e.slot_order = list(range(batch))
    e.slot_busy = [False] * batch
    e.slot_held = [[] for _ in range(batch)]
    e.slot_used = [float(b) for b in range(batch)]
    e.slot_gs = 0
    e.slot_cv = threading.Condition()
    e.slot_claims = set()
    e.slot_live = [None] * batch
    e.active_decode_slots = set()
    e.slot_co_ok = set()
    e.slot_co_ok_ts = {}
    e.arrivals = []
    e.gen = 1
    e.info = {"batch_slots": batch, "co_read": 1, "radix_prefix": 1}
    e.slot_busy[0] = True
    return e


def _make_service(tok=None, max_context: int = 1 << 20) -> Service:
    if tok is None:
        tok = _make_mini_bpe_tokenizer()
    tpl = ChatTemplate(TERM_DIR / "serve" / "chat_template.jinja")
    eng = MockEngine(tok, "ok", max_context=max_context)
    return Service(eng, tok, tpl)


def _make_long_prompt(tok, min_tokens: int = 2100, tag: str = "A") -> tuple[str, list[int]]:
    lines = [
        f"entry_{tag}_{i:04d}: node_{i % 37} metric_status=ok score={(i * 19 + 7) % 991}\n"
        for i in range(420)
    ]
    text = "".join(lines)
    ids = tok.encode(text, parse_special=True)
    while len(ids) < min_tokens or len(text) < server._PREFIX_TOK_CACHE_MIN_CHARS + 512:
        text += f"extra_{tag}_{len(ids)}: value={(len(ids) * 13) % 997} status=ready\n"
        ids = tok.encode(text, parse_special=True)
    return text, ids


def _wait_until(pred, timeout: float = 5.0, interval: float = 0.005) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())


class EncodeBinTokensTests(unittest.TestCase):
    def test_bit_exact_across_sequence_types_and_boundaries(self):
        boundary_vals = [0, 1, -1, 42, -42, -(1 << 31), (1 << 31) - 1, 248045]
        cases = [
            [],
            (),
            array.array("i"),
            boundary_vals,
            tuple(boundary_vals),
            array.array("i", boundary_vals),
            array.array("q", boundary_vals),
            [_CustomInt(v) for v in boundary_vals],
            _CustomIntIterable(boundary_vals),
            list(range(-512, 512)),
        ]
        for seq in cases:
            got = StrataEngine._encode_bin_tokens(seq)
            want = _ref_encode_bin_tokens(seq)
            self.assertIsInstance(got, bytes)
            self.assertEqual(got, want, f"mismatch for {type(seq).__name__}")
        # Explicit little-endian struct check on boundary values.
        self.assertEqual(
            StrataEngine._encode_bin_tokens(boundary_vals),
            struct.pack(f"<{len(boundary_vals)}i", *boundary_vals),
        )

    def test_single_pass_iterators_and_bytes_like_inputs(self):
        # Single-pass generator / iterator with non-__index__ items must never drop prefix elements.
        got_gen = StrataEngine._encode_bin_tokens(_CustomInt(v) for v in [10, 20, 30])
        self.assertEqual(got_gen, struct.pack("<3i", 10, 20, 30))

        got_iter = StrataEngine._encode_bin_tokens(iter([10, 20, _CustomInt(30), 40]))
        self.assertEqual(got_iter, struct.pack("<4i", 10, 20, 30, 40))

        # bytes and bytearray must encode each byte integer as an int32 (never via frombytes).
        raw_bytes = b"\x01\x02\x03\x04"
        got_bytes = StrataEngine._encode_bin_tokens(raw_bytes)
        self.assertEqual(len(got_bytes), 16)
        self.assertEqual(got_bytes, _ref_encode_bin_tokens(raw_bytes))
        self.assertEqual(got_bytes, struct.pack("<4i", 1, 2, 3, 4))

        raw_ba = bytearray(b"\x01\x02\x03")
        got_ba = StrataEngine._encode_bin_tokens(raw_ba)
        self.assertEqual(len(got_ba), 12)
        self.assertEqual(got_ba, _ref_encode_bin_tokens(raw_ba))
        self.assertEqual(got_ba, struct.pack("<3i", 1, 2, 3))

    def test_overflow_raises_overflow_error(self):
        for bad in ([1 << 31], [-(1 << 31) - 1], [0, 1, 1 << 31], [_CustomInt(1 << 31)]):
            with self.assertRaises(OverflowError):
                StrataEngine._encode_bin_tokens(bad)

    def test_128k_performance_sanity(self):
        prompt = list(range(131072))
        # Warm once, then take the minimum over 5 consecutive runs with a conservative ceiling.
        warm = StrataEngine._encode_bin_tokens(prompt)
        times = []
        got = warm
        for _ in range(5):
            t0 = time.perf_counter()
            got = StrataEngine._encode_bin_tokens(prompt)
            times.append(time.perf_counter() - t0)
        best_dt = min(times)
        self.assertEqual(got, warm)
        self.assertEqual(len(got), 131072 * 4)
        self.assertEqual(struct.unpack_from("<i", got, 0)[0], 0)
        self.assertEqual(struct.unpack_from("<i", got, (131072 - 1) * 4)[0], 131071)
        self.assertLess(best_dt, 0.25, f"min _encode_bin_tokens(131072) took {best_dt * 1000:.2f} ms (expected < 250 ms)")


class IdsDigestTests(unittest.TestCase):
    def test_bit_exact_equivalence(self):
        cases = [
            [],
            (),
            [0],
            [1, 2, 3],
            (42, 99, 248045),
            [-(1 << 63), -1, 0, 1, (1 << 63) - 1],
            array.array("q", [-(1 << 63), -7, 0, 123456789012345, (1 << 63) - 1]),
            array.array("i", [-100, 0, 100, 248045]),
            list(range(131072)),
        ]
        for ids in cases:
            got = Service._ids_digest(ids)
            want = _ref_ids_digest(ids)
            self.assertIsInstance(got, bytes)
            self.assertEqual(len(got), 32)
            self.assertEqual(got, want, f"SHA-256 mismatch for len={len(ids)} type={type(ids).__name__}")

        with self.assertRaises(OverflowError):
            Service._ids_digest([1 << 63])


class CoalesceByteLcpFastPathTests(unittest.TestCase):
    def test_memoryview_fast_path_invoked_and_bit_exact(self):
        e = _bare_coalesce_engine(batch=6)
        shared = list(range(10, 2058))  # 2048 shared tokens
        lead_prompt = shared + [9001] * 32
        lead_cancel = threading.Event()
        lead_cancel._strata_prompt_bytes = StrataEngine._encode_bin_tokens(lead_prompt)

        # Follower prompts spanning: below min LCP (500), exact min LCP (1024), mid (1500), full match (2080).
        f_prompts = [
            shared[:500] + [7001] * 1600,
            shared[:1024] + [7002] * 1100,
            shared[:1500] + [7003] * 600,
            list(lead_prompt),
        ]
        now = time.monotonic()
        e.wait_lens = []
        for p in f_prompts:
            rq = threading.Event()
            rq._strata_prompt_bytes = StrataEngine._encode_bin_tokens(p)
            e.wait_lens.append([len(p), now, True, p, rq])

        sent: list[tuple[int, list[int], bytes | None]] = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, prompt, payload_bytes))

        calls: list[tuple[type, str | None, type, str | None, int]] = []
        orig_lcp = StrataEngine._lcp_len

        def spy_lcp(a, b):
            res = orig_lcp(a, b)
            calls.append((type(a), getattr(a, "format", None), type(b), getattr(b, "format", None), res))
            return res

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(e, "_lcp_len", side_effect=spy_lcp), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 100), \
             mock.patch.object(server, "COALESCE_TOKENS", 1 << 20), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            picked_n = e._coalesce(lead_cancel, lead_prompt, skip_wait=True)

        # Followers 1, 2, 3 share >= 1024 tokens; follower 0 shares only 500 -> skipped in shared_only mode.
        self.assertEqual(picked_n, 3)
        self.assertEqual(len(sent), 3)
        self.assertEqual(len(calls), len(f_prompts), "each follower LCP must be memoized once across has_shared_waiter and pick loop")
        expected_lcps = [_ref_lcp(lead_prompt, p) for p in f_prompts]
        self.assertEqual([c[4] for c in calls], expected_lcps)
        if sys.byteorder == "little":
            for ta, fa, tb, fb, _ in calls:
                self.assertIs(ta, memoryview)
                self.assertEqual(fa, "i")
                self.assertIs(tb, memoryview)
                self.assertEqual(fb, "i")

    def test_fallback_when_missing_mismatched_nonbytes_or_big_endian(self):
        shared = list(range(100, 1500))
        lead_prompt = shared + [1] * 20
        f_prompt = shared + [2] * 20
        want_lcp = _ref_lcp(lead_prompt, f_prompt)
        lead_ok_bytes = StrataEngine._encode_bin_tokens(lead_prompt)
        f_ok_bytes = StrataEngine._encode_bin_tokens(f_prompt)

        scenarios = [
            ("lead_missing", None, f_ok_bytes, None),
            ("follower_missing", lead_ok_bytes, None, None),
            ("follower_truncated_stale", lead_ok_bytes, f_ok_bytes[:-4], None),
            ("follower_overlong_stale", lead_ok_bytes, f_ok_bytes + b"\x00\x00\x00\x00", None),
            ("lead_wrong_length", lead_ok_bytes[:-4], f_ok_bytes, None),
            ("lead_bytearray_nonbytes", bytearray(lead_ok_bytes), f_ok_bytes, None),
            ("follower_bytearray_nonbytes", lead_ok_bytes, bytearray(f_ok_bytes), None),
            ("big_endian_fallback", lead_ok_bytes, f_ok_bytes, "big"),
        ]
        for name, l_bytes, f_bytes, force_byteorder in scenarios:
            with self.subTest(case=name):
                e = _bare_coalesce_engine(batch=4)
                lead_cancel = threading.Event()
                if l_bytes is not None:
                    lead_cancel._strata_prompt_bytes = l_bytes
                rq = threading.Event()
                if f_bytes is not None:
                    rq._strata_prompt_bytes = f_bytes
                e.wait_lens = [[len(f_prompt), time.monotonic(), True, f_prompt, rq]]
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

                seen_types = []
                orig_lcp = StrataEngine._lcp_len

                def spy_lcp(a, b):
                    res = orig_lcp(a, b)
                    seen_types.append((type(a), type(b), res))
                    return res

                bo_ctx = (
                    mock.patch.object(server.sys, "byteorder", force_byteorder)
                    if force_byteorder is not None
                    else mock.patch.dict(os.environ, {})
                )
                with bo_ctx, \
                     mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
                     mock.patch.object(e, "_lcp_len", side_effect=spy_lcp), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 100), \
                     mock.patch.object(server, "COALESCE_TOKENS", 1 << 20), \
                     mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
                    picked_n = e._coalesce(lead_cancel, lead_prompt, skip_wait=True)

                self.assertEqual(picked_n, 1)
                self.assertEqual(sent, [1])
                self.assertEqual(seen_types, [(list, list, want_lcp)])

    def test_check_leader_fork_safe_uses_memoryview_when_shared_sp_off(self):
        e = _bare_coalesce_engine(batch=4)
        # Warm-unread radix branch triggers _check_leader_fork_safe -> _lead_lcp(prompt, rq=rq) even when shared_sp=0.
        n_tok = 5000
        lead_prompt = list(range(1, n_tok + 1))
        f_prompt = list(lead_prompt)
        lead_cancel = threading.Event()
        lead_cancel._strata_prompt_bytes = StrataEngine._encode_bin_tokens(lead_prompt)
        rq = threading.Event()
        rq._strata_prompt_bytes = StrataEngine._encode_bin_tokens(f_prompt)
        e.wait_lens = [[len(f_prompt), time.monotonic(), True, f_prompt, rq]]
        e.arrivals = [time.monotonic(), time.monotonic()]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        def fake_warm_unread(prompt, **kw):
            e._last_warm_linear_unread = len(prompt)
            return 100  # < linear unread -> radix branch > 4096 triggers _check_leader_fork_safe

        calls = []
        orig_lcp = StrataEngine._lcp_len

        def spy_lcp(a, b):
            res = orig_lcp(a, b)
            calls.append((type(a), getattr(a, "format", None), type(b), getattr(b, "format", None), res))
            return res

        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "0",
            "STRATA_COALESCE_WARM_UNREAD": "1",
        }), \
             mock.patch.object(e, "_estimate_coalesce_warm_unread_locked", side_effect=fake_warm_unread), \
             mock.patch.object(e, "_lcp_len", side_effect=spy_lcp), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_TOKENS", 2000), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            picked_n = e._coalesce(lead_cancel, lead_prompt, skip_wait=True, lead_unread=100)

        self.assertEqual(picked_n, 1)
        self.assertEqual(sent, [1])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][4], n_tok)
        if sys.byteorder == "little":
            self.assertEqual(calls[0][:4], (memoryview, "i", memoryview, "i"))


class GenerateBatchedPromptBytesSyncTests(FakeEngineCase):
    def test_clears_stale_strata_prompt_bytes_when_bin_tok_disabled(self):
        self.start(2, bin_tok=True)
        cancel = threading.Event()
        cancel._strata_prompt_bytes = b"\xde\xad\xbe\xef" * 10
        prompt = [65, 66, 67, 68]
        with mock.patch.dict(os.environ, {"STRATA_BIN_TOK": "0"}):
            out = [t for t in self.engine.generate_batched(prompt, 4, {}, cancel) if t is not None]
        self.assertTrue(out)
        self.assertIsNone(getattr(cancel, "_strata_prompt_bytes", None))

    def test_solo_to_batch_promotion_keeps_strata_prompt_bytes_synced(self):
        self.start(2, slot_cache=True, bin_tok=True)
        long_prompt = self.svc.tok.encode("LONGREPLY sync prompt bytes check", parse_special=True)
        long_cancel = threading.Event()
        observed: list[tuple[str, int, bytes | None, bytes | None, bytes]] = []
        orig_send_gen = self.engine._send_gen

        def spy_send_gen(cmd, max_new, opts, p, embeddings=None, slot=None, payload_bytes=None):
            if len(p) >= len(long_prompt) and list(p[:len(long_prompt)]) == long_prompt:
                observed.append((
                    cmd,
                    len(p),
                    payload_bytes,
                    getattr(long_cancel, "_strata_prompt_bytes", None),
                    StrataEngine._encode_bin_tokens(p),
                ))
            return orig_send_gen(cmd, max_new, opts, p, embeddings=embeddings, slot=slot, payload_bytes=payload_bytes)

        def wait_log_count(prefix, count, timeout=10.0):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self.log.exists():
                    lines = self.log.read_text().splitlines()
                    if sum(1 for ln in lines if ln.startswith(prefix)) >= count:
                        return lines
                time.sleep(0.01)
            self.fail(f"timed out waiting for {count} {prefix!r} lines")

        long_out: list[int] = []
        errors: list[str] = []

        def run_long():
            try:
                long_out.extend(
                    t for t in self.engine.generate_batched(long_prompt, 200, {}, long_cancel) if t is not None
                )
            except Exception as exc:
                errors.append(repr(exc))

        with mock.patch.dict(os.environ, {"STRATA_BIN_TOK": "1"}), \
             mock.patch.object(server, "EOS_IDS", {257}), \
             mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen):
            t_long = threading.Thread(target=run_long)
            t_long.start()
            wait_log_count("GEN ", 1)
            time.sleep(0.08)
            peer = self.chat("peer promote", max_tokens=16)
            self.assertEqual(peer["choices"][0]["message"]["content"], "ok, done.")
            t_long.join(30)

        self.assertFalse(t_long.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(long_out)
        # Must have observed both solo GEN and promoted BGEN with extended prompt_bytes synced on cancel.
        cmds = [row[0] for row in observed]
        self.assertIn("GEN", cmds)
        self.assertIn("BGEN", cmds)
        bgen_rows = [row for row in observed if row[0] == "BGEN"]
        self.assertTrue(any(r[1] > len(long_prompt) for r in bgen_rows), f"expected promoted BGEN > {len(long_prompt)}, got {bgen_rows}")
        for cmd, plen, payload_b, cancel_b, want_b in observed:
            self.assertEqual(payload_b, want_b, f"{cmd} payload_bytes mismatch at len={plen}")
            self.assertEqual(cancel_b, want_b, f"{cmd} cancel._strata_prompt_bytes out of sync at len={plen}")


class SharedPrefixPreindexTests(unittest.TestCase):
    def test_env_toggle_parsing(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SHARED_PREFIX_PREINDEX", None)
            self.assertFalse(_shared_prefix_preindex_enabled())
        for off_val in ("", " ", "\t\n", "0", "false", "FALSE", "off", "Off", "no", "NO", "2", "enabled", "auto"):
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_PREINDEX": off_val}):
                self.assertFalse(_shared_prefix_preindex_enabled(), f"expected False for {off_val!r}")
        for on_val in ("1", " 1 ", "true", "TRUE", " True ", "on", "ON", "yes", "Yes", "\tyes\n"):
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_PREINDEX": on_val}):
                self.assertTrue(_shared_prefix_preindex_enabled(), f"expected True for {on_val!r}")

    def test_default_off_spawns_zero_threads(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        text, ids = _make_long_prompt(tok, min_tokens=2100, tag="off")
        self.assertGreaterEqual(len(ids), 2048)

        for val in (None, "0"):
            with mock.patch.dict(os.environ, {}, clear=False):
                if val is None:
                    os.environ.pop("STRATA_SHARED_PREFIX_PREINDEX", None)
                else:
                    os.environ["STRATA_SHARED_PREFIX_PREINDEX"] = val
                svc._shared_prefix_tok_cache_put(text, (), ids)
                self.assertIsNone(svc._sp_preindex_thread)
                entry = next(iter(svc._shared_prefix_tok_cache.values()))
                self.assertFalse(entry.offset_checked)
                self.assertIsNone(entry.cum_bytes)

    def test_opt_in_on_preindexes_long_entry_async_without_cache_lock_and_enables_lockfree_hit(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        svc._SP_PREINDEX_IDLE_S = 0.2
        shared, shared_ids = _make_long_prompt(tok, min_tokens=2100, tag="on")
        self.assertGreaterEqual(len(shared_ids), 2048)

        lock_held_during_index: list[bool] = []
        orig_tb = tok.token_bytes

        def spy_token_bytes(tid: int) -> bytes:
            # _prompt_cache_lock must NEVER be held by the background pre-indexer.
            if not lock_held_during_index:
                acq = svc._prompt_cache_lock.acquire(blocking=False)
                if acq:
                    svc._prompt_cache_lock.release()
                    lock_held_during_index.append(False)
                else:
                    lock_held_during_index.append(True)
            return orig_tb(tid)

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
            "STRATA_SHARED_PREFIX_PREINDEX": "1",
        }), mock.patch.object(tok, "token_bytes", side_effect=spy_token_bytes):
            svc._shared_prefix_tok_cache_put(shared, (), shared_ids)
            entry = next(iter(svc._shared_prefix_tok_cache.values()))
            self.assertTrue(_wait_until(lambda: entry.offset_checked, timeout=5.0), "background pre-index did not finish")
            self.assertIsNotNone(entry.cum_bytes)
            self.assertEqual(len(entry.cum_bytes), len(shared_ids) + 1)
            self.assertEqual(lock_held_during_index, [False])

            # Next shared-prefix hit must see cum_bytes already built and bypass _sp_encode_lock completely.
            variant = shared + "followup_tail: summarize metrics 42\n"
            want_ids = tok.encode(variant, parse_special=True)
            with svc._sp_encode_lock:
                # Hold _sp_encode_lock across the call: only a lock-free hit can succeed immediately!
                got_ids, hit_meta = svc._try_shared_prefix_encode_serialized(variant, ())
            self.assertEqual(got_ids, want_ids)
            self.assertIsNotNone(hit_meta)
            self.assertTrue(hit_meta[2])

    def test_skips_short_already_checked_and_missing_token_bytes(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        short_text = "x" * (server._PREFIX_TOK_CACHE_MIN_CHARS + 16)
        short_ids = list(range(2047))

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_PREINDEX": "1"}):
            # 1) < 2048 tokens: must not enqueue or spawn worker.
            svc._shared_prefix_tok_cache_put(short_text, (), short_ids)
            self.assertIsNone(svc._sp_preindex_thread)
            self.assertEqual(len(svc._sp_preindex_q), 0)

            # 2) Already offset_checked entry re-put: must not enqueue or spawn worker.
            long_text, long_ids = _make_long_prompt(tok, min_tokens=2100, tag="checked")
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_PREINDEX": "0"}):
                svc._shared_prefix_tok_cache_put(long_text, (), long_ids)
            entry = next(e for e in svc._shared_prefix_tok_cache.values() if e.text == long_text)
            entry.offset_checked = True
            svc._shared_prefix_tok_cache_put(long_text, (), long_ids)
            self.assertIsNone(svc._sp_preindex_thread)

            # 3) Tokenizer without callable token_bytes: must not enqueue or spawn worker.
            svc_no_tb = _make_service(tok)
            no_tb_tok = SimpleNamespace(encode=tok.encode, decode=tok.decode)
            svc_no_tb.tok = no_tb_tok
            svc_no_tb._shared_prefix_tok_cache_put(long_text, (), long_ids)
            self.assertIsNone(svc_no_tb._sp_preindex_thread)

    def test_bounded_queue_single_worker_under_burst(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        svc._SP_PREINDEX_IDLE_S = 0.2
        first_entered = threading.Event()
        release_gate = threading.Event()
        worker_threads: set[threading.Thread] = set()
        orig_tb = tok.token_bytes

        def gated_token_bytes(tid: int) -> bytes:
            worker_threads.add(threading.current_thread())
            if not first_entered.is_set():
                first_entered.set()
                release_gate.wait(timeout=5.0)
            return orig_tb(tid)

        prompts = [_make_long_prompt(tok, min_tokens=2060, tag=f"b{i:02d}") for i in range(12)]
        threads_seen = set()

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_PREINDEX": "1"}), \
             mock.patch.object(tok, "token_bytes", side_effect=gated_token_bytes):
            try:
                # Trigger worker on entry 0 and wait until it is actively inside token_bytes.
                svc._shared_prefix_tok_cache_put(prompts[0][0], (), prompts[0][1])
                entry0 = next(iter(svc._shared_prefix_tok_cache.values()))
                self.assertTrue(first_entered.wait(timeout=5.0))
                t0_worker = svc._sp_preindex_thread
                self.assertIsNotNone(t0_worker)
                threads_seen.add(t0_worker)

                # Rapid burst while worker is blocked: must not block caller, must cap deque <= 4, must not spawn >1 thread.
                t_start = time.perf_counter()
                for text, ids in prompts[1:]:
                    svc._shared_prefix_tok_cache_put(text, (), ids)
                    threads_seen.add(svc._sp_preindex_thread)
                    with svc._sp_preindex_cv:
                        self.assertLessEqual(len(svc._sp_preindex_q), 4)
                burst_dt = time.perf_counter() - t_start
                self.assertLess(burst_dt, 1.0, f"burst puts blocked for {burst_dt:.3f}s")
                self.assertEqual(len(threads_seen), 1, "burst spawned more than one worker thread")

                # Verify oldest pending entries were dropped so the 4 newest remain queued.
                with svc._sp_preindex_cv:
                    queued_texts = [e.text for _, e in svc._sp_preindex_q]
                self.assertEqual(queued_texts, [p[0] for p in prompts[-4:]])

                release_gate.set()
                # Wait for entry 0 + the 4 newest entries to finish indexing.
                newest_entries = [entry0] + [
                    e for e in svc._shared_prefix_tok_cache.values()
                    if e.text in {p[0] for p in prompts[-4:]}
                ]
                self.assertEqual(len(newest_entries), 5)
                self.assertTrue(_wait_until(lambda: all(e.offset_checked for e in newest_entries), timeout=5.0))
                for e in newest_entries:
                    self.assertIsNotNone(e.cum_bytes)
                self.assertEqual(worker_threads, {t0_worker})
            finally:
                release_gate.set()

    def test_concurrent_foreground_dedups_token_bytes_on_index_lock(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        svc._SP_PREINDEX_IDLE_S = 0.2
        shared, shared_ids = _make_long_prompt(tok, min_tokens=2100, tag="dedup")
        variant = shared + "concurrent_foreground_suffix: ok=1\n"
        want_ids = tok.encode(variant, parse_special=True)

        bg_entered = threading.Event()
        release_bg = threading.Event()
        tb_by_tid: dict[int, int] = {}
        tb_lock = threading.Lock()
        orig_tb = tok.token_bytes

        def counting_gated_tb(tid: int) -> bytes:
            me = threading.get_ident()
            with tb_lock:
                first = (not tb_by_tid)
                tb_by_tid[me] = tb_by_tid.get(me, 0) + 1
            if first:
                bg_entered.set()
                release_bg.wait(timeout=5.0)
            return orig_tb(tid)

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_PREINDEX": "1",
        }), mock.patch.object(tok, "token_bytes", side_effect=counting_gated_tb):
            t_fg = None
            try:
                svc._shared_prefix_tok_cache_put(shared, (), shared_ids)
                self.assertTrue(bg_entered.wait(timeout=5.0))
                bg_tid = svc._sp_preindex_thread.ident

                fg_res: dict = {}
                fg_err: list[str] = []

                def run_fg():
                    try:
                        fg_res["out"] = svc._try_shared_prefix_encode(variant, ())
                    except Exception as exc:
                        fg_err.append(repr(exc))

                t_fg = threading.Thread(target=run_fg)
                t_fg.start()
                fg_tid = t_fg.ident
                # Give foreground thread time to reach entry.index_lock while background worker holds it.
                time.sleep(0.05)
                self.assertTrue(t_fg.is_alive())
                release_bg.set()
                t_fg.join(timeout=5.0)
            finally:
                release_bg.set()
                if t_fg is not None and t_fg.is_alive():
                    t_fg.join(timeout=5.0)

        self.assertFalse(t_fg.is_alive())
        self.assertEqual(fg_err, [])
        got_ids, hit_meta = fg_res["out"]
        self.assertEqual(got_ids, want_ids)
        self.assertIsNotNone(hit_meta)
        self.assertTrue(hit_meta[2])
        # Background worker computed token_bytes exactly once for all cached tokens; foreground
        # waited on entry.index_lock and only decoded the short overlap window (<= OVERLAP_TOKS).
        self.assertEqual(tb_by_tid.get(bg_tid, 0), len(shared_ids))
        self.assertLessEqual(tb_by_tid.get(fg_tid, 0), server._PREFIX_TOK_CACHE_OVERLAP_TOKS)

    def test_background_exception_ignored_cleanly_and_worker_recovers(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        svc._SP_PREINDEX_IDLE_S = 0.2
        text1, ids1 = _make_long_prompt(tok, min_tokens=2060, tag="boom1")
        text2, ids2 = _make_long_prompt(tok, min_tokens=2060, tag="boom2")

        calls = [0]
        orig_ensure = server._ensure_entry_byte_index

        def flaky_ensure(t, entry, cancel=None):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("injected preindex failure")
            return orig_ensure(t, entry, cancel=cancel)

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_PREINDEX": "1"}), \
             mock.patch.object(server, "_ensure_entry_byte_index", side_effect=flaky_ensure):
            svc._shared_prefix_tok_cache_put(text1, (), ids1)
            self.assertTrue(_wait_until(lambda: calls[0] >= 1, timeout=5.0))
            svc._shared_prefix_tok_cache_put(text2, (), ids2)
            entry2 = next(e for e in svc._shared_prefix_tok_cache.values() if e.text == text2)
            self.assertTrue(_wait_until(lambda: entry2.offset_checked, timeout=5.0))
            self.assertIsNotNone(entry2.cum_bytes)

    def test_info_auto_shared_prefix_preindex_and_env_override(self):
        from types import SimpleNamespace
        from serve.server_parts.coalesce_auto import RESTART_FRESH_COALESCE_INFO_KEYS

        self.assertIn("shared_prefix_preindex_auto", RESTART_FRESH_COALESCE_INFO_KEYS)
        self.assertIn("shared_prefix_preindex_auto", StrataEngine._RESTART_FRESH_INFO_KEYS)

        eng_ultra = SimpleNamespace(info={"shared_prefix_preindex_auto": 1})
        eng_pro_muse = SimpleNamespace(info={"coalesce_shared_prefix_auto": 1, "coalesce_warm_unread_auto": 1})
        eng_base = SimpleNamespace(info={})

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SHARED_PREFIX_PREINDEX", None)
            self.assertTrue(_shared_prefix_preindex_enabled(eng_ultra))
            self.assertTrue(_shared_prefix_preindex_enabled(SimpleNamespace(decode=eng_ultra)))
            self.assertTrue(_shared_prefix_preindex_enabled(SimpleNamespace(engines=[eng_ultra, eng_ultra])))
            self.assertFalse(_shared_prefix_preindex_enabled(SimpleNamespace(engines=[eng_ultra, eng_base])))
            self.assertFalse(_shared_prefix_preindex_enabled(eng_pro_muse))
            self.assertFalse(_shared_prefix_preindex_enabled(eng_base))
            self.assertFalse(_shared_prefix_preindex_enabled(None))

            # Explicit env=0 disables even when engine advertises shared_prefix_preindex_auto=1
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_PREINDEX": "0"}, clear=False):
                self.assertFalse(_shared_prefix_preindex_enabled(eng_ultra))

            # Service._shared_prefix_tok_cache_put triggers background preindex via engine INFO (0 env)
            tok = _make_mini_bpe_tokenizer()
            svc = _make_service(tok)
            svc._SP_PREINDEX_IDLE_S = 0.2
            svc.engine.info = {"shared_prefix_preindex_auto": 1}
            text, ids = _make_long_prompt(tok, min_tokens=2100, tag="auto")
            svc._shared_prefix_tok_cache_put(text, (), ids)
            entry = next(iter(svc._shared_prefix_tok_cache.values()))
            self.assertTrue(_wait_until(lambda: entry.offset_checked, timeout=5.0))
            self.assertIsNotNone(entry.cum_bytes)

            # Explicit env=0 suppresses background preindex even with shared_prefix_preindex_auto=1
            svc2 = _make_service(tok)
            svc2.engine.info = {"shared_prefix_preindex_auto": 1}
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_PREINDEX": "0"}, clear=False):
                svc2._shared_prefix_tok_cache_put(text, (), ids)
                self.assertIsNone(svc2._sp_preindex_thread)
                entry2 = next(iter(svc2._shared_prefix_tok_cache.values()))
                self.assertFalse(entry2.offset_checked)


if __name__ == "__main__":
    unittest.main()
