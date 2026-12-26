"""Unit tests for shared-prefix tokenizer lock serialization and pick_slot / _slot_prefix optimization.

    python3 -m pytest terminal/serve/test_shared_prefix_lock_and_pick_slot.py -v
"""
from __future__ import annotations

import os
import random
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[1]
for _p in (str(TERM_DIR), str(TERM_DIR / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, ClientGone, MockEngine, Service, StrataEngine  # noqa: E402
from serve.test_parallel import _make_mini_bpe_tokenizer  # noqa: E402


def _make_service(tok=None, max_context: int = 1 << 20) -> Service:
    if tok is None:
        tok = _make_mini_bpe_tokenizer()
    tpl = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")
    eng = MockEngine(tok, "ok", max_context=max_context)
    return Service(eng, tok, tpl)


def _ref_slot_prefix(eng: StrataEngine, b: int, prompt: list[int]) -> int:
    """Reference naive implementation of StrataEngine._slot_prefix without turn caching."""
    h = eng.slot_held[b]
    if not h:
        return 0
    if len(h) < len(prompt) and prompt[:len(h)] == h:
        return len(h)
    turn_id = eng.TURN_ID
    last = -1
    for idx in range(len(h) - 1, -1, -1):
        if h[idx] == turn_id:
            last = idx
            break
    if last < 0:
        return 0

    def agree(slot: int) -> int:
        sh = eng.slot_held[slot]
        n = min(len(sh), len(prompt))
        k = 0
        while k < n and sh[k] == prompt[k]:
            k += 1
        return k

    lo = agree(b)
    if 0 < last < len(prompt) and last <= lo:
        return last
    i = min(lo, len(prompt) - 1, last - 1)
    if i < eng.BRANCH_BOUNDARY_MIN:
        return 0
    found_branch = -1
    for idx in range(i, eng.BRANCH_BOUNDARY_MIN - 1, -1):
        if h[idx] == turn_id:
            found_branch = idx
            break
    if found_branch < 0:
        return 0
    if not any(agree(c) < found_branch for c in range(eng.batch) if c != b and eng.slot_held[c]):
        return 0
    return found_branch


def _ref_pick_slot(eng: StrataEngine, prompt: list[int]) -> int | None:
    """Reference naive implementation of StrataEngine.pick_slot."""
    free = [b for b in eng.slot_order if not eng.slot_busy[b]]
    if not free:
        return None
    gs = getattr(eng, "slot_gs", 0)
    if gs > 1:
        def fills_hole(b):
            g0 = b - b % gs
            return any(eng.slot_busy[x] for x in range(b + 1, g0 + gs))
        return min(free, key=lambda b: (not fills_hole(b), eng.slot_order.index(b)))
    best = max(free, key=lambda b: _ref_slot_prefix(eng, b, prompt))
    if _ref_slot_prefix(eng, best, prompt) >= (eng.SLOT_PREFIX_MIN if eng.slot_groups > 1 else 1):
        return best
    busy_in = {}
    for b in range(eng.batch):
        if eng.slot_busy[b]:
            busy_in[eng.slot_group[b]] = busy_in.get(eng.slot_group[b], 0) + 1
    return min(
        free,
        key=lambda b: (
            busy_in.get(eng.slot_group[b], 0) if eng.slot_groups > 1 else 0,
            bool(eng.slot_held[b]),
            len(eng.slot_held[b]) >= eng.SIDE_REQUEST_MIN,
            eng.slot_used[b],
        ),
    )


def _bare_engine(
    batch: int,
    slot_groups: int = 1,
    slot_order: list[int] | None = None,
    branch_min: int | None = None,
    turn_id: int | None = None,
) -> StrataEngine:
    e = object.__new__(StrataEngine)
    e.batch = batch
    e.slot_groups = slot_groups
    gs = batch // slot_groups
    e.slot_group = [b // gs for b in range(batch)]
    e.slot_order = list(slot_order) if slot_order is not None else list(range(batch))
    e.slot_busy = [False] * batch
    e.slot_held = [[] for _ in range(batch)]
    e.slot_used = [float(b) for b in range(batch)]
    e.slot_gs = 0
    if branch_min is not None:
        e.BRANCH_BOUNDARY_MIN = branch_min
    if turn_id is not None:
        e.TURN_ID = turn_id
    return e


class SharedPrefixEncodeSerializationTests(unittest.TestCase):
    def test_32_thread_concurrent_shared_prefix_burst_bit_exact_and_serialized(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        ref = _make_service(tok)
        ref.prompts = None

        shared = "".join(
            f"row_{i:04d}: the metric status on node_{i % 31} is ok value={(i * 17) % 997}\n"
            for i in range(600)
        )
        self.assertGreater(len(shared), server._PREFIX_TOK_CACHE_MIN_CHARS)
        n_threads = 32
        suffixes = [f"burst_worker_{i:02d}: summarize shard {i * 13} metric={i * 7}\n" for i in range(n_threads)]

        # Reference unlocked tokenization with shared-prefix cache disabled.
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "0"}):
            expected = [
                ref.encode_prompt([{"role": "user", "content": shared + s}], None, {}, store=False)
                for s in suffixes
            ]

        active_inside = 0
        max_inside = 0
        in_lock = threading.Lock()
        orig_try = svc._try_shared_prefix_encode

        def spy_try(prompt, plain, head_hash=None):
            nonlocal active_inside, max_inside
            with in_lock:
                active_inside += 1
                if active_inside > max_inside:
                    max_inside = active_inside
            try:
                return orig_try(prompt, plain, head_hash=head_hash)
            finally:
                with in_lock:
                    active_inside -= 1

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "0",
        }):
            # Prime the shared prefix cache with one request.
            svc.encode_prompt([{"role": "user", "content": shared + "READY"}], None, {})
            self.assertGreater(len(svc._shared_prefix_tok_cache), 0)

            barrier = threading.Barrier(n_threads)
            results: dict[int, list[int]] = {}
            errors: list[tuple[int, str]] = []

            def worker(idx: int):
                try:
                    barrier.wait(timeout=5.0)
                    msgs = [{"role": "user", "content": shared + suffixes[idx]}]
                    results[idx] = svc.encode_prompt(msgs, None, {})
                except Exception as exc:
                    errors.append((idx, repr(exc)))

            with mock.patch.object(svc, "_try_shared_prefix_encode", side_effect=spy_try):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), n_threads)
        for i in range(n_threads):
            self.assertEqual(results[i], expected[i], f"thread {i} token mismatch")
        self.assertEqual(max_inside, 1, f"expected serialized execution, saw {max_inside} concurrent calls")
        self.assertGreaterEqual(svc._shared_prefix_tok_hits, n_threads)

    def test_cancel_while_waiting_on_sp_encode_lock_raises_promptly_without_leak(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        shared = "".join(f"row_{i:04d}: the metric status ok value={i * 5}\n" for i in range(250))

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            svc.encode_prompt([{"role": "user", "content": shared + "prime"}], None, {})
            prompt = svc.render_prompt([{"role": "user", "content": shared + "waiter"}], None, {})

            # Case 1: Lock held by another thread; waiter cancels mid-wait and exits in < 0.25s.
            holder_acquired = threading.Event()
            release_holder = threading.Event()

            def holder():
                with svc._sp_encode_lock:
                    holder_acquired.set()
                    release_holder.wait(timeout=5.0)

            th = threading.Thread(target=holder)
            th.start()
            self.assertTrue(holder_acquired.wait(timeout=2.0))

            cancel = threading.Event()
            waiter_exc: list[Exception] = []
            waiter_dt: list[float] = []

            def waiter():
                t0 = time.monotonic()
                try:
                    svc._try_shared_prefix_encode_serialized(prompt, (), cancel=cancel)
                except Exception as exc:
                    waiter_exc.append(exc)
                finally:
                    waiter_dt.append(time.monotonic() - t0)

            tw = threading.Thread(target=waiter)
            tw.start()
            time.sleep(0.02)
            cancel.set()
            tw.join(timeout=2.0)
            release_holder.set()
            th.join(timeout=2.0)

            self.assertFalse(tw.is_alive())
            self.assertEqual(len(waiter_exc), 1)
            self.assertIsInstance(waiter_exc[0], ClientGone)
            self.assertLess(waiter_dt[0], 0.25, f"cancelled waiter waited too long: {waiter_dt[0]:.3f}s")
            # Lock must not be leaked.
            self.assertTrue(svc._sp_encode_lock.acquire(blocking=False))
            svc._sp_encode_lock.release()

            # Case 2: Cancel becomes set right after acquire() succeeds -> still raises ClientGone and releases lock.
            cancel_post = threading.Event()

            class CancelOnAcquireLock:
                def __init__(self):
                    self.released = 0

                def acquire(self, timeout=-1):
                    cancel_post.set()
                    return True

                def release(self):
                    self.released += 1

            fake_lock = CancelOnAcquireLock()
            with mock.patch.object(svc, "_sp_encode_lock", fake_lock), \
                 mock.patch.object(svc, "_try_shared_prefix_encode") as spy_inner:
                with self.assertRaises(ClientGone):
                    svc._try_shared_prefix_encode_serialized(prompt, (), cancel=cancel_post)
                self.assertEqual(fake_lock.released, 1, "lock must be released when post-acquire cancel triggers")
                spy_inner.assert_not_called()

            # Case 3: End-to-end encode_prompt with cancel while _sp_encode_lock is held.
            cancel_e2e = threading.Event()
            e2e_exc: list[Exception] = []
            e2e_dt: list[float] = []
            with svc._sp_encode_lock:
                def run_e2e():
                    t0 = time.monotonic()
                    try:
                        svc.encode_prompt(
                            [{"role": "user", "content": shared + "e2e_waiter"}], None, {}, cancel=cancel_e2e
                        )
                    except Exception as exc:
                        e2e_exc.append(exc)
                    finally:
                        e2e_dt.append(time.monotonic() - t0)

                te = threading.Thread(target=run_e2e)
                te.start()
                time.sleep(0.02)
                cancel_e2e.set()
                te.join(timeout=2.0)

            self.assertEqual(len(e2e_exc), 1)
            self.assertIsInstance(e2e_exc[0], ClientGone)
            self.assertLess(e2e_dt[0], 0.25)
            self.assertTrue(svc._sp_encode_lock.acquire(blocking=False))
            svc._sp_encode_lock.release()

    def test_cold_miss_does_not_hold_sp_encode_lock_for_prompts_or_tok_encode(self):
        # Verify both prompts.encode() path and prompts=None tok.encode() path leave _sp_encode_lock unheld.
        for use_prompts in (True, False):
            with self.subTest(use_prompts=use_prompts):
                tok = _make_mini_bpe_tokenizer()
                svc = _make_service(tok)
                if not use_prompts:
                    svc.prompts = None

                primed_prefix = "".join(f"alpha_{i:04d}: the metric status ok value={i * 3}\n" for i in range(250))
                cold_prefix = "".join(f"beta_{i:04d}: distinct payload status ok value={i * 7}\n" for i in range(250))

                with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
                    # Prime prefix A so _shared_prefix_tok_cache is non-empty.
                    svc.encode_prompt([{"role": "user", "content": primed_prefix + "prime"}], None, {})

                    entered_cold = threading.Event()
                    release_cold = threading.Event()
                    lock_free_during_cold = []
                    hit_while_cold_blocked = []

                    if use_prompts:
                        orig_encode = svc.prompts.encode

                        def slow_cold_encode(prompt, plain, store):
                            if "beta_0000:" in prompt:
                                entered_cold.set()
                                self.assertTrue(release_cold.wait(timeout=5.0))
                            return orig_encode(prompt, plain, store)

                        patch_ctx = mock.patch.object(svc.prompts, "encode", side_effect=slow_cold_encode)
                    else:
                        orig_encode = tok.encode

                        def slow_cold_encode(text, *a, **kw):
                            if "beta_0000:" in text:
                                entered_cold.set()
                                self.assertTrue(release_cold.wait(timeout=5.0))
                            return orig_encode(text, *a, **kw)

                        patch_ctx = mock.patch.object(tok, "encode", side_effect=slow_cold_encode)

                    cold_err: list[Exception] = []
                    follower_err: list[Exception] = []
                    with patch_ctx:
                        def run_cold():
                            try:
                                svc.encode_prompt([{"role": "user", "content": cold_prefix + "cold"}], None, {})
                            except Exception as exc:
                                cold_err.append(exc)

                        def run_singleflight_follower():
                            try:
                                svc.encode_prompt(
                                    [{"role": "user", "content": cold_prefix + "cold_follower"}], None, {}
                                )
                            except Exception as exc:
                                follower_err.append(exc)

                        tc = threading.Thread(target=run_cold)
                        tc.start()
                        self.assertTrue(entered_cold.wait(timeout=2.0))

                        # Start a single-flight follower waiting on existing_ev.wait(...) for cold_prefix.
                        tf = threading.Thread(target=run_singleflight_follower)
                        tf.start()
                        time.sleep(0.03)

                        # _sp_encode_lock MUST be free while both the slow cold-miss leader AND waiting follower run.
                        acquired = svc._sp_encode_lock.acquire(blocking=False)
                        lock_free_during_cold.append(acquired)
                        if acquired:
                            svc._sp_encode_lock.release()

                        # A fast hit on prefix A must also complete immediately while prefix B's cold miss is blocked.
                        hit_ids = svc.encode_prompt([{"role": "user", "content": primed_prefix + "fast_hit"}], None, {})
                        hit_while_cold_blocked.append(len(hit_ids))

                        release_cold.set()
                        tc.join(timeout=5.0)
                        tf.join(timeout=5.0)

                    self.assertEqual(cold_err, [])
                    self.assertEqual(follower_err, [])
                    self.assertEqual(lock_free_during_cold, [True])
                    self.assertEqual(len(hit_while_cold_blocked), 1)
                    self.assertGreater(hit_while_cold_blocked[0], 0)

    def test_empty_cache_and_short_prompt_short_circuit_lock_free(self):
        svc = _make_service()
        long_prompt = "x" * (server._PREFIX_TOK_CACHE_MIN_CHARS + 128)
        short_prompt = "x" * (server._PREFIX_TOK_CACHE_MIN_CHARS - 1)

        # Hold _sp_encode_lock from the current thread: lock-free short-circuits must return immediately without deadlock.
        with svc._sp_encode_lock:
            self.assertEqual(svc._try_shared_prefix_encode_serialized(long_prompt, ()), (None, None))
            svc._shared_prefix_tok_cache[("dummy",)] = object()
            try:
                self.assertEqual(svc._try_shared_prefix_encode_serialized(short_prompt, ()), (None, None))
            finally:
                svc._shared_prefix_tok_cache.clear()

    def test_service_new_double_without_sp_encode_lock_works_cleanly(self):
        tok = ByteTokenizer()
        full_svc = _make_service(tok)
        full_svc.prompts = None
        shared = "".join(f"line_{i:04d}: sample telemetry ok value={i}\n" for i in range(260))

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            full_svc.encode_prompt([{"role": "user", "content": shared + "first"}], None, {})
            prompt2 = full_svc.render_prompt([{"role": "user", "content": shared + "second"}], None, {})
            want = tok.encode(prompt2, parse_special=True)

            # Construct a bare Service double via __new__ without _sp_encode_lock.
            double = Service.__new__(Service)
            double.tok = tok
            double.prompts = None
            double._prompt_cache_lock = full_svc._prompt_cache_lock
            double._shared_prefix_tok_cache = full_svc._shared_prefix_tok_cache
            double._shared_prefix_tok_hits = 0
            double._shared_prefix_tok_gen = full_svc._shared_prefix_tok_gen
            double._prompt_cache_scope = full_svc._prompt_cache_scope
            self.assertFalse(hasattr(double, "_sp_encode_lock"))

            ids, meta = double._try_shared_prefix_encode_serialized(prompt2, ())
            self.assertEqual(ids, want)
            self.assertIsNotNone(meta)
            self.assertEqual(double._shared_prefix_tok_hits, 1)

    def test_lockfree_hit_explicit_zero_preserves_serialization(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        shared = "".join(
            f"row_{i:04d}: the metric status on node_{i % 31} is ok value={(i * 17) % 997}\n"
            for i in range(250)
        )
        n_threads = 32
        active_inside = 0
        max_inside = 0
        in_lock = threading.Lock()
        orig_try = svc._try_shared_prefix_encode

        def spy_try(prompt, plain, head_hash=None):
            nonlocal active_inside, max_inside
            with in_lock:
                active_inside += 1
                if active_inside > max_inside:
                    max_inside = active_inside
            try:
                return orig_try(prompt, plain, head_hash=head_hash)
            finally:
                with in_lock:
                    active_inside -= 1

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "0",
        }):
            svc.encode_prompt([{"role": "user", "content": shared + "PRIME"}], None, {})
            # Build byte index on the primed entry so only the flag keeps serialization active.
            prime_entry = next(iter(svc._shared_prefix_tok_cache.values()))
            svc.encode_prompt([{"role": "user", "content": shared + "INDEX"}], None, {})
            self.assertTrue(prime_entry.offset_checked)
            barrier = threading.Barrier(n_threads)
            errors: list[Exception] = []

            def worker(idx: int):
                try:
                    barrier.wait(timeout=5.0)
                    svc.encode_prompt([{"role": "user", "content": shared + f"w_{idx:02d}"}], None, {})
                except Exception as exc:
                    errors.append(exc)

            with mock.patch.object(svc, "_try_shared_prefix_encode", side_effect=spy_try):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)

        self.assertEqual(errors, [])
        self.assertEqual(max_inside, 1)

    def test_lockfree_hit_enabled_32_threads_concurrent_bit_exact_and_safe(self):
        for use_prompts in (True, False):
            with self.subTest(use_prompts=use_prompts):
                tok = _make_mini_bpe_tokenizer()
                svc = _make_service(tok)
                ref = _make_service(tok)
                ref.prompts = None
                if not use_prompts:
                    svc.prompts = None

                shared = "".join(
                    f"row_{i:04d}: the metric status on node_{i % 31} is ok value={(i * 17) % 997}\n"
                    for i in range(400)
                )
                n_threads = 32
                suffixes = [f"lf_worker_{i:02d}: summarize shard {i * 13} metric={i * 7}\n" for i in range(n_threads)]

                with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "0"}):
                    expected = [
                        ref.encode_prompt([{"role": "user", "content": shared + s}], None, {}, store=False)
                        for s in suffixes
                    ]

                active_inside = 0
                max_inside = 0
                saw_concurrent = threading.Event()
                in_lock = threading.Lock()
                orig_try = svc._try_shared_prefix_encode

                def spy_try(prompt, plain, head_hash=None):
                    nonlocal active_inside, max_inside
                    with in_lock:
                        active_inside += 1
                        if active_inside > max_inside:
                            max_inside = active_inside
                        if active_inside >= 2:
                            saw_concurrent.set()
                    if not saw_concurrent.is_set():
                        saw_concurrent.wait(timeout=0.1)
                    try:
                        return orig_try(prompt, plain, head_hash=head_hash)
                    finally:
                        with in_lock:
                            active_inside -= 1

                with mock.patch.dict(os.environ, {
                    "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
                    "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
                }):
                    svc.encode_prompt([{"role": "user", "content": shared + "PRIME"}], None, {})
                    prime_entry = next(iter(svc._shared_prefix_tok_cache.values()))
                    svc.encode_prompt([{"role": "user", "content": shared + "INDEX"}], None, {})
                    self.assertTrue(prime_entry.offset_checked)

                    barrier = threading.Barrier(n_threads)
                    results: dict[int, list[int]] = {}
                    errors: list[tuple[int, str]] = []

                    def worker(idx: int):
                        try:
                            barrier.wait(timeout=5.0)
                            results[idx] = svc.encode_prompt(
                                [{"role": "user", "content": shared + suffixes[idx]}], None, {}
                            )
                        except Exception as exc:
                            errors.append((idx, repr(exc)))

                    with mock.patch.object(svc, "_try_shared_prefix_encode", side_effect=spy_try):
                        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
                        for t in threads:
                            t.start()
                        for t in threads:
                            t.join(timeout=30.0)

                    # Pre-cancelled call must raise ClientGone promptly without touching _sp_encode_lock.
                    pre_cancel = threading.Event()
                    pre_cancel.set()
                    prompt_c = svc.render_prompt([{"role": "user", "content": shared + "CANCEL"}], None, {})
                    with svc._sp_encode_lock:
                        with self.assertRaises(ClientGone):
                            svc._try_shared_prefix_encode_serialized(prompt_c, (), cancel=pre_cancel)
                    self.assertTrue(svc._sp_encode_lock.acquire(blocking=False))
                    svc._sp_encode_lock.release()

                    # Bare Service.__new__ double without _sp_encode_lock also works with flag=1.
                    double = Service.__new__(Service)
                    double.tok = tok
                    double.prompts = None
                    double._prompt_cache_lock = svc._prompt_cache_lock
                    double._shared_prefix_tok_cache = svc._shared_prefix_tok_cache
                    double._shared_prefix_tok_hits = 0
                    double._shared_prefix_tok_gen = svc._shared_prefix_tok_gen
                    double._prompt_cache_scope = svc._prompt_cache_scope
                    got_d, meta_d = double._try_shared_prefix_encode_serialized(prompt_c, ())
                    self.assertIsNotNone(meta_d)
                    self.assertEqual(got_d, tok.encode(prompt_c, parse_special=True))

                self.assertEqual(errors, [])
                self.assertEqual(len(results), n_threads)
                for i in range(n_threads):
                    self.assertEqual(results[i], expected[i], f"thread {i} token mismatch")
                self.assertGreater(max_inside, 1, "expected concurrent execution when LOCKFREE_HIT=1 on indexed entry")
                self.assertGreaterEqual(svc._shared_prefix_tok_hits, n_threads)
                if use_prompts:
                    self.assertGreater(svc.prompts.last_reused, 0)

    def test_lockfree_hit_unindexed_first_hit_serializes_and_wakes_on_index_ready(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        shared = "".join(f"row_{i:04d}: metric status ok value={i * 11}\n" for i in range(250))

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            svc.encode_prompt([{"role": "user", "content": shared + "PRIME"}], None, {})
            entries = list(svc._shared_prefix_tok_cache.values())
            self.assertEqual(len(entries), 1)
            entry = entries[0]
            self.assertFalse(entry.offset_checked)

            # Part 1: Waiter starts while _sp_encode_lock is held and entry is un-indexed;
            # once offset_checked flips True mid-wait, waiter proceeds without waiting for lock release.
            prompt_w = svc.render_prompt([{"role": "user", "content": shared + "waiter"}], None, {})
            want_w = tok.encode(prompt_w, parse_special=True)
            waiter_res: list[list[int] | None] = []
            waiter_err: list[Exception] = []

            with svc._sp_encode_lock:
                def run_waiter():
                    try:
                        ids, _ = svc._try_shared_prefix_encode_serialized(prompt_w, ())
                        waiter_res.append(ids)
                    except Exception as exc:
                        waiter_err.append(exc)

                tw = threading.Thread(target=run_waiter)
                tw.start()
                time.sleep(0.02)
                self.assertTrue(tw.is_alive(), "un-indexed waiter must serialize on _sp_encode_lock")
                server._ensure_entry_byte_index(tok, entry)
                tw.join(timeout=1.0)
                self.assertFalse(tw.is_alive(), "waiter must proceed promptly once offset_checked flips True")

            self.assertEqual(waiter_err, [])
            self.assertEqual(waiter_res, [want_w])
            self.assertTrue(svc._sp_encode_lock.acquire(blocking=False))
            svc._sp_encode_lock.release()

            # Part 2: Reset offset_checked=False on a fresh entry and fire 16 concurrent threads;
            # byte-index build (tok.token_bytes scan) must execute only ONCE for that entry.
            svc._shared_prefix_tok_cache.clear()
            svc._shared_prefix_tok_bytes = 0
            svc.encode_prompt([{"role": "user", "content": shared + "PRIME2"}], None, {})
            entry2 = next(iter(svc._shared_prefix_tok_cache.values()))
            self.assertFalse(entry2.offset_checked)

            orig_tb = tok.token_bytes
            build_calls = 0
            build_lock = threading.Lock()
            orig_ensure = server._ensure_entry_byte_index

            def spy_ensure(t, ent):
                nonlocal build_calls
                if ent is entry2 and not ent.offset_checked:
                    with build_lock:
                        build_calls += 1
                return orig_ensure(t, ent)

            # Spy inside index_lock by counting token_bytes calls while entry2.offset_checked is False
            # (decode() overlap checks run only after offset_checked flips True).
            tb_calls = 0

            def spy_tb(i):
                nonlocal tb_calls
                if not entry2.offset_checked:
                    with build_lock:
                        tb_calls += 1
                return orig_tb(i)

            barrier = threading.Barrier(16)
            errs: list[Exception] = []

            def worker(idx: int):
                try:
                    barrier.wait(timeout=5.0)
                    svc.encode_prompt([{"role": "user", "content": shared + f"init_{idx:02d}"}], None, {})
                except Exception as exc:
                    errs.append(exc)

            with mock.patch.object(server, "_ensure_entry_byte_index", side_effect=spy_ensure), \
                 mock.patch.object(tok, "token_bytes", side_effect=spy_tb):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)

            self.assertEqual(errs, [])
            self.assertTrue(entry2.offset_checked)
            self.assertEqual(build_calls, 1, f"expected 1 index build, saw {build_calls}")
            self.assertEqual(tb_calls, len(entry2.ids), "token_bytes index scan must execute exactly once")

    def test_lockfree_hit_cancel_on_unindexed_and_index_lock_without_leak(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        shared = "".join(f"row_{i:04d}: metric status ok value={i * 13}\n" for i in range(250))

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            svc.encode_prompt([{"role": "user", "content": shared + "PRIME"}], None, {})
            entry = next(iter(svc._shared_prefix_tok_cache.values()))
            self.assertFalse(entry.offset_checked)
            prompt = svc.render_prompt([{"role": "user", "content": shared + "waiter"}], None, {})

            # Case 1: Mid-wait cancel on _sp_encode_lock while entry is un-indexed.
            cancel1 = threading.Event()
            exc1: list[Exception] = []
            dt1: list[float] = []
            with svc._sp_encode_lock:
                def wait_sp():
                    t0 = time.monotonic()
                    try:
                        svc._try_shared_prefix_encode_serialized(prompt, (), cancel=cancel1)
                    except Exception as exc:
                        exc1.append(exc)
                    finally:
                        dt1.append(time.monotonic() - t0)

                t1 = threading.Thread(target=wait_sp)
                t1.start()
                time.sleep(0.02)
                cancel1.set()
                t1.join(timeout=1.0)
                self.assertFalse(t1.is_alive())
            self.assertEqual(len(exc1), 1)
            self.assertIsInstance(exc1[0], ClientGone)
            self.assertLess(dt1[0], 0.25)
            self.assertTrue(svc._sp_encode_lock.acquire(blocking=False))
            svc._sp_encode_lock.release()

            # Case 2: Mid-wait cancel on entry.index_lock via _try_shared_prefix_encode(cancel=...).
            cancel2 = threading.Event()
            exc2: list[Exception] = []
            dt2: list[float] = []
            with entry.index_lock:
                def wait_idx():
                    t0 = time.monotonic()
                    try:
                        svc._try_shared_prefix_encode(prompt, (), cancel=cancel2)
                    except Exception as exc:
                        exc2.append(exc)
                    finally:
                        dt2.append(time.monotonic() - t0)

                t2 = threading.Thread(target=wait_idx)
                t2.start()
                time.sleep(0.02)
                cancel2.set()
                t2.join(timeout=1.0)
                self.assertFalse(t2.is_alive())
            self.assertEqual(len(exc2), 1)
            self.assertIsInstance(exc2[0], ClientGone)
            self.assertLess(dt2[0], 0.25)
            self.assertTrue(entry.index_lock.acquire(blocking=False))
            entry.index_lock.release()

            # Case 3: Cancel set right after index_lock.acquire() succeeds -> raises ClientGone and releases lock.
            cancel3 = threading.Event()

            class CancelOnAcquireIdxLock:
                def __init__(self):
                    self.released = 0

                def acquire(self, timeout=-1):
                    cancel3.set()
                    return True

                def release(self):
                    self.released += 1

            fake_idx = CancelOnAcquireIdxLock()
            with mock.patch.object(entry, "index_lock", fake_idx):
                with self.assertRaises(ClientGone):
                    server._ensure_entry_byte_index(tok, entry, cancel=cancel3)
            self.assertEqual(fake_idx.released, 1)

    def test_lockfree_hit_exact_match_eviction_two_entries_and_generic_fallback(self):
        # Subtest 1: Concurrent exact-match hit (32 threads) + concurrent eviction safety.
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        shared = "".join(f"row_{i:04d}: metric status ok value={i * 17}\n" for i in range(260))
        exact_msgs = [{"role": "user", "content": shared + "EXACT"}]

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "1",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "1",
        }):
            want_exact = svc.encode_prompt(exact_msgs, None, {})
            exact_entry = next(iter(svc._shared_prefix_tok_cache.values()))
            server._ensure_entry_byte_index(tok, exact_entry)
            self.assertIsNotNone(exact_entry.cum_bytes)
            exact_prompt = svc.render_prompt(exact_msgs, None, {})

            active = 0
            max_active = 0
            saw_conc = threading.Event()
            cnt_lock = threading.Lock()
            orig_try = svc._try_shared_prefix_encode

            def spy_exact(prompt, plain, head_hash=None, cancel=None):
                nonlocal active, max_active
                with cnt_lock:
                    active += 1
                    if active > max_active:
                        max_active = active
                    if active >= 2:
                        saw_conc.set()
                if not saw_conc.is_set():
                    saw_conc.wait(timeout=0.1)
                try:
                    return orig_try(prompt, plain, head_hash=head_hash, cancel=cancel)
                finally:
                    with cnt_lock:
                        active -= 1

            barrier = threading.Barrier(32)
            exact_res: list[list[int] | None] = [None] * 32
            exact_errs: list[Exception] = []

            def exact_worker(idx: int):
                try:
                    barrier.wait(timeout=5.0)
                    ids, _ = svc._try_shared_prefix_encode_serialized(exact_prompt, ())
                    exact_res[idx] = ids
                except Exception as exc:
                    exact_errs.append(exc)

            with mock.patch.object(svc, "_try_shared_prefix_encode", side_effect=spy_exact):
                threads = [threading.Thread(target=exact_worker, args=(i,)) for i in range(32)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)

            self.assertEqual(exact_errs, [])
            self.assertGreater(max_active, 1)
            for ids in exact_res:
                self.assertEqual(ids, want_exact)
            self.assertGreaterEqual(svc._shared_prefix_tok_hits, 32)

            # Concurrent eviction while 16 workers call _try_shared_prefix_encode_serialized.
            evict_stop = threading.Event()
            evict_errs: list[Exception] = []

            def evictor():
                try:
                    for _ in range(40):
                        if evict_stop.is_set():
                            break
                        with svc._prompt_cache_lock:
                            svc._shared_prefix_tok_cache.clear()
                            svc._shared_prefix_tok_bytes = 0
                        svc._shared_prefix_tok_cache_put(exact_prompt, (), want_exact)
                        ev_ent = next(iter(svc._shared_prefix_tok_cache.values()), None)
                        if ev_ent is not None:
                            server._ensure_entry_byte_index(tok, ev_ent)
                except Exception as exc:
                    evict_errs.append(exc)

            def reader():
                try:
                    for _ in range(30):
                        got, _ = svc._try_shared_prefix_encode_serialized(exact_prompt, ())
                        if got is not None and got != want_exact:
                            raise AssertionError("corrupt ids during concurrent eviction")
                except Exception as exc:
                    evict_errs.append(exc)

            te = threading.Thread(target=evictor)
            trs = [threading.Thread(target=reader) for _ in range(16)]
            te.start()
            for t in trs:
                t.start()
            for t in trs:
                t.join(timeout=10.0)
            evict_stop.set()
            te.join(timeout=5.0)
            self.assertEqual(evict_errs, [])

            # Subtest 2: Two entries with same head_hash (A indexed, B un-indexed with longer LCP).
            # Workers bypass _sp_encode_lock because A has cum_bytes, pick B, and build B's index ONCE via index_lock.
            svc._shared_prefix_tok_cache.clear()
            svc._shared_prefix_tok_bytes = 0
            extra_mid = "".join(f"mid_{i:03d}: extra shared context line={i}\n" for i in range(40))
            prompt_a = svc.render_prompt([{"role": "user", "content": shared + "ENTRY_A"}], None, {})
            prompt_b = svc.render_prompt([{"role": "user", "content": shared + extra_mid + "ENTRY_B"}], None, {})
            ids_a = tok.encode(prompt_a, parse_special=True)
            ids_b = tok.encode(prompt_b, parse_special=True)
            hh = hash(prompt_a[:server._PREFIX_TOK_CACHE_MIN_CHARS])
            self.assertEqual(hh, hash(prompt_b[:server._PREFIX_TOK_CACHE_MIN_CHARS]))
            svc._shared_prefix_tok_cache_put(prompt_a, (), ids_a, head_hash=hh)
            entry_a = next(iter(svc._shared_prefix_tok_cache.values()))
            server._ensure_entry_byte_index(tok, entry_a)
            self.assertIsNotNone(entry_a.cum_bytes)
            svc._shared_prefix_tok_cache_put(prompt_b, (), ids_b, head_hash=hh)
            entry_b = [e for e in svc._shared_prefix_tok_cache.values() if e is not entry_a][0]
            self.assertFalse(entry_b.offset_checked)

            query_b = [svc.render_prompt([{"role": "user", "content": shared + extra_mid + f"q_{i:02d}"}], None, {})
                       for i in range(16)]
            want_b = [tok.encode(q, parse_special=True) for q in query_b]
            orig_tb = tok.token_bytes
            b_tb_calls = 0
            b_lock = threading.Lock()

            def spy_tb_b(i):
                nonlocal b_tb_calls
                if not entry_b.offset_checked:
                    with b_lock:
                        b_tb_calls += 1
                return orig_tb(i)

            b_barrier = threading.Barrier(16)
            b_res: list[list[int] | None] = [None] * 16
            b_errs: list[Exception] = []

            def b_worker(idx: int):
                try:
                    b_barrier.wait(timeout=5.0)
                    got, _ = svc._try_shared_prefix_encode_serialized(query_b[idx], (), head_hash=hh)
                    b_res[idx] = got
                except Exception as exc:
                    b_errs.append(exc)

            with mock.patch.object(tok, "token_bytes", side_effect=spy_tb_b):
                threads = [threading.Thread(target=b_worker, args=(i,)) for i in range(16)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)

            self.assertEqual(b_errs, [])
            self.assertTrue(entry_b.offset_checked)
            self.assertEqual(b_tb_calls, len(entry_b.ids))
            self.assertEqual(b_res, want_b)

            # Subtest 3: Generic fallback entry (offset_checked=True, cum_bytes=None) stays serialized on _sp_encode_lock.
            gtok = ByteTokenizer()
            gsvc = _make_service(gtok)
            gsvc.prompts = None
            gsvc.encode_prompt([{"role": "user", "content": shared + "G_PRIME"}], None, {})
            g_entry = next(iter(gsvc._shared_prefix_tok_cache.values()))
            server._ensure_entry_byte_index(gtok, g_entry)
            self.assertTrue(g_entry.offset_checked)
            self.assertIsNone(g_entry.cum_bytes)
            g_prompts = [gsvc.render_prompt([{"role": "user", "content": shared + f"g_{i:02d}"}], None, {})
                         for i in range(16)]
            g_active = 0
            g_max = 0
            g_lock = threading.Lock()
            g_orig = gsvc._try_shared_prefix_encode

            def g_spy(prompt, plain, head_hash=None, cancel=None):
                nonlocal g_active, g_max
                with g_lock:
                    g_active += 1
                    if g_active > g_max:
                        g_max = g_active
                try:
                    return g_orig(prompt, plain, head_hash=head_hash, cancel=cancel)
                finally:
                    with g_lock:
                        g_active -= 1

            g_barrier = threading.Barrier(16)
            g_errs: list[Exception] = []

            def g_worker(idx: int):
                try:
                    g_barrier.wait(timeout=5.0)
                    gsvc._try_shared_prefix_encode_serialized(g_prompts[idx], ())
                except Exception as exc:
                    g_errs.append(exc)

            with mock.patch.object(gsvc, "_try_shared_prefix_encode", side_effect=g_spy):
                threads = [threading.Thread(target=g_worker, args=(i,)) for i in range(16)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)

            self.assertEqual(g_errs, [])
            self.assertEqual(g_max, 1, "cum_bytes=None generic fallback must stay serialized on _sp_encode_lock")

    def test_default_zero_env_enables_both_toggles_and_independent_disable(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SHARED_PREFIX_TOK_CACHE", None)
            os.environ.pop("STRATA_SHARED_PREFIX_LOCKFREE_HIT", None)
            self.assertTrue(server._shared_prefix_tok_cache_enabled())
            self.assertTrue(server._shared_prefix_lockfree_hit_enabled())

        for blank in ("", "   "):
            with mock.patch.dict(os.environ, {
                "STRATA_SHARED_PREFIX_TOK_CACHE": blank,
                "STRATA_SHARED_PREFIX_LOCKFREE_HIT": blank,
            }):
                self.assertTrue(server._shared_prefix_tok_cache_enabled())
                self.assertTrue(server._shared_prefix_lockfree_hit_enabled())

        for off_val in ("0", "false", "FALSE", "off", "OFF", "no", "NO"):
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": off_val}, clear=False):
                os.environ.pop("STRATA_SHARED_PREFIX_LOCKFREE_HIT", None)
                self.assertFalse(server._shared_prefix_tok_cache_enabled())
                self.assertTrue(server._shared_prefix_lockfree_hit_enabled())
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_LOCKFREE_HIT": off_val}, clear=False):
                os.environ.pop("STRATA_SHARED_PREFIX_TOK_CACHE", None)
                self.assertTrue(server._shared_prefix_tok_cache_enabled())
                self.assertFalse(server._shared_prefix_lockfree_hit_enabled())

        for on_val in ("1", "true", "TRUE", "on", "ON", "yes", "Yes"):
            with mock.patch.dict(os.environ, {
                "STRATA_SHARED_PREFIX_TOK_CACHE": on_val,
                "STRATA_SHARED_PREFIX_LOCKFREE_HIT": on_val,
            }):
                self.assertTrue(server._shared_prefix_tok_cache_enabled())
                self.assertTrue(server._shared_prefix_lockfree_hit_enabled())

    def test_default_zero_env_32_thread_burst_runs_lockfree_and_bit_exact(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        ref = _make_service(tok)
        ref.prompts = None

        shared = "".join(
            f"row_{i:04d}: the metric status on node_{i % 31} is ok value={(i * 17) % 997}\n"
            for i in range(400)
        )
        n_threads = 32
        suffixes = [f"zero_env_{i:02d}: summarize shard {i * 19} metric={i * 11}\n" for i in range(n_threads)]

        with mock.patch.dict(os.environ, {
            "STRATA_SHARED_PREFIX_TOK_CACHE": "0",
            "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "0",
        }):
            expected = [
                ref.encode_prompt([{"role": "user", "content": shared + s}], None, {}, store=False)
                for s in suffixes
            ]

        active_inside = 0
        max_inside = 0
        saw_concurrent = threading.Event()
        in_lock = threading.Lock()
        orig_try = svc._try_shared_prefix_encode

        def spy_try(prompt, plain, head_hash=None, cancel=None):
            nonlocal active_inside, max_inside
            with in_lock:
                active_inside += 1
                if active_inside > max_inside:
                    max_inside = active_inside
                if active_inside >= 2:
                    saw_concurrent.set()
            if not saw_concurrent.is_set():
                saw_concurrent.wait(timeout=0.1)
            try:
                return orig_try(prompt, plain, head_hash=head_hash, cancel=cancel)
            finally:
                with in_lock:
                    active_inside -= 1

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SHARED_PREFIX_TOK_CACHE", None)
            os.environ.pop("STRATA_SHARED_PREFIX_LOCKFREE_HIT", None)

            # Prime and index entry under 0-env default.
            svc.encode_prompt([{"role": "user", "content": shared + "PRIME"}], None, {})
            prime_entry = next(iter(svc._shared_prefix_tok_cache.values()))
            svc.encode_prompt([{"role": "user", "content": shared + "INDEX"}], None, {})
            self.assertTrue(prime_entry.offset_checked)
            self.assertIsNotNone(prime_entry.cum_bytes)

            barrier = threading.Barrier(n_threads)
            results: dict[int, list[int]] = {}
            errors: list[tuple[int, str]] = []

            def worker(idx: int):
                try:
                    barrier.wait(timeout=5.0)
                    results[idx] = svc.encode_prompt(
                        [{"role": "user", "content": shared + suffixes[idx]}], None, {}
                    )
                except Exception as exc:
                    errors.append((idx, repr(exc)))

            with mock.patch.object(svc, "_try_shared_prefix_encode", side_effect=spy_try):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), n_threads)
        for i in range(n_threads):
            self.assertEqual(results[i], expected[i], f"thread {i} token mismatch")
        self.assertGreater(max_inside, 1, "expected lock-free concurrent hits under 0-env default")
        self.assertGreaterEqual(svc._shared_prefix_tok_hits, n_threads)

        # Defensive publication order: utf8_bytes and is_ascii must be published before cum_bytes and offset_checked.
        write_order: list[str] = []

        class OrderTrackingEntry(server._SharedPrefixTokEntry):
            def __setattr__(self, name, value):
                if name in ("utf8_bytes", "is_ascii", "cum_bytes", "offset_checked"):
                    write_order.append(name)
                super().__setattr__(name, value)

        utf8_text = "你好，世界！" + shared[:2048]
        utf8_ids = tok.encode(utf8_text, parse_special=True)
        tracked = OrderTrackingEntry(("s",), hash(utf8_text[:1024]), utf8_text, (), utf8_ids, sys.getsizeof(utf8_text))
        write_order.clear()
        cum_b, utf8_b, is_asc = server._ensure_entry_byte_index(tok, tracked)
        self.assertIsNotNone(cum_b)
        self.assertIsNotNone(utf8_b)
        self.assertFalse(is_asc)
        self.assertLess(write_order.index("utf8_bytes"), write_order.index("cum_bytes"))
        self.assertLess(write_order.index("is_ascii"), write_order.index("cum_bytes"))
        self.assertLess(write_order.index("cum_bytes"), write_order.index("offset_checked"))

    def test_default_zero_env_multi_room_branch_cancel_forget_clear_and_caps(self):
        tok = _make_mini_bpe_tokenizer()
        svc = _make_service(tok)
        ref = _make_service(tok)
        ref.prompts = None

        room_a = "room_alpha_hdr:\n" + "".join(
            f"alpha_row_{i:04d}: metric status ok value={i * 3}\n" for i in range(280)
        )
        room_b = "room_beta_hdr:\n" + "".join(
            f"beta_row_{i:04d}: metric status ok value={i * 5}\n" for i in range(280)
        )
        room_c = "room_gamma_hdr:\n" + "".join(
            f"gamma_row_{i:04d}: metric status ok value={i * 7}\n" for i in range(280)
        )
        branch1_extra = "".join(f"branch1_step_{i:03d}: reasoning details ok\n" for i in range(110))
        branch2_extra = "".join(f"branch2_step_{i:03d}: alternative path details ok\n" for i in range(110))
        self.assertGreater(len(branch1_extra), server._PREFIX_TOK_CACHE_GOOD_TAIL_CHARS)

        def ref_encode(content: str) -> list[int]:
            with mock.patch.dict(os.environ, {
                "STRATA_SHARED_PREFIX_TOK_CACHE": "0",
                "STRATA_SHARED_PREFIX_LOCKFREE_HIT": "0",
            }):
                return ref.encode_prompt([{"role": "user", "content": content}], None, {}, store=False)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SHARED_PREFIX_TOK_CACHE", None)
            os.environ.pop("STRATA_SHARED_PREFIX_LOCKFREE_HIT", None)

            # 1) Multi-room A -> B -> C -> A: returning to Room A hits cache bit-exact.
            for content in (room_a + "turn 0", room_b + "turn 0", room_c + "turn 0"):
                got = svc.encode_prompt([{"role": "user", "content": content}], None, {})
                self.assertEqual(got, ref_encode(content))
            hits_before = svc._shared_prefix_tok_hits
            got_a1 = svc.encode_prompt([{"role": "user", "content": room_a + "turn 1"}], None, {})
            self.assertEqual(got_a1, ref_encode(room_a + "turn 1"))
            self.assertGreater(svc._shared_prefix_tok_hits, hits_before)

            # 2) Forked branches off Room A both stay bit-exact and advance branch anchors.
            for content in (
                room_a + branch1_extra + "b1_q0",
                room_a + branch1_extra + "b1_q1",
                room_a + branch2_extra + "b2_q0",
                room_a + branch2_extra + "b2_q1",
            ):
                got = svc.encode_prompt([{"role": "user", "content": content}], None, {})
                self.assertEqual(got, ref_encode(content))

            # 3) Mid-wait cancel (ClientGone) on un-indexed _sp_encode_lock and entry.index_lock without lock leaks.
            room_cancel = "room_cancel_hdr:\n" + "".join(
                f"cancel_row_{i:04d}: metric status ok value={i * 11}\n" for i in range(250)
            )
            svc.encode_prompt([{"role": "user", "content": room_cancel + "prime"}], None, {})
            cancel_prompt = svc.render_prompt([{"role": "user", "content": room_cancel + "wait"}], None, {})
            cancel_hh = hash(cancel_prompt[:server._PREFIX_TOK_CACHE_MIN_CHARS])
            cancel_entry = next(
                e for e in svc._shared_prefix_tok_cache.values() if e.head_hash == cancel_hh
            )
            self.assertFalse(cancel_entry.offset_checked)

            c_sp = threading.Event()
            sp_errs: list[Exception] = []
            sp_dt: list[float] = []
            with svc._sp_encode_lock:
                def wait_sp():
                    t0 = time.monotonic()
                    try:
                        svc._try_shared_prefix_encode_serialized(cancel_prompt, (), cancel=c_sp)
                    except Exception as exc:
                        sp_errs.append(exc)
                    finally:
                        sp_dt.append(time.monotonic() - t0)

                t_sp = threading.Thread(target=wait_sp)
                t_sp.start()
                time.sleep(0.02)
                c_sp.set()
                t_sp.join(timeout=1.0)
            self.assertEqual(len(sp_errs), 1)
            self.assertIsInstance(sp_errs[0], ClientGone)
            self.assertLess(sp_dt[0], 0.25)
            self.assertTrue(svc._sp_encode_lock.acquire(blocking=False))
            svc._sp_encode_lock.release()

            c_idx = threading.Event()
            idx_errs: list[Exception] = []
            idx_dt: list[float] = []
            with cancel_entry.index_lock:
                def wait_idx():
                    t0 = time.monotonic()
                    try:
                        svc._try_shared_prefix_encode(cancel_prompt, (), cancel=c_idx)
                    except Exception as exc:
                        idx_errs.append(exc)
                    finally:
                        idx_dt.append(time.monotonic() - t0)

                t_idx = threading.Thread(target=wait_idx)
                t_idx.start()
                time.sleep(0.02)
                c_idx.set()
                t_idx.join(timeout=1.0)
            self.assertEqual(len(idx_errs), 1)
            self.assertIsInstance(idx_errs[0], ClientGone)
            self.assertLess(idx_dt[0], 0.25)
            self.assertTrue(cancel_entry.index_lock.acquire(blocking=False))
            cancel_entry.index_lock.release()

            # 4) Strict entry, byte, and per-head sibling caps under room + sibling churn.
            for r in range(12):
                body = f"cap_room_{r:02d}:\n" + (f"cap_row_{r:02d} status ok\n" * 240)
                svc.encode_prompt([{"role": "user", "content": body + "seed"}], None, {})
            sib_base = "cap_sib_room:\n" + ("cap_sib_row status ok\n" * 240)
            sib_p0 = svc.render_prompt([{"role": "user", "content": sib_base + "s_00"}], None, {})
            sib_hh = hash(sib_p0[:server._PREFIX_TOK_CACHE_MIN_CHARS])
            for s in range(8):
                svc.encode_prompt([{"role": "user", "content": sib_base + f"s_{s:02d}"}], None, {})

            self.assertLessEqual(len(svc._shared_prefix_tok_cache), server._PREFIX_TOK_CACHE_MAX_ENTRIES)
            self.assertLessEqual(svc._shared_prefix_tok_bytes, server._PREFIX_TOK_CACHE_MAX_BYTES)
            self.assertEqual(
                svc._shared_prefix_tok_bytes,
                sum(e.text_bytes for e in svc._shared_prefix_tok_cache.values()),
            )
            sib_count = sum(1 for e in svc._shared_prefix_tok_cache.values() if e.head_hash == sib_hh)
            self.assertLessEqual(sib_count, server._PREFIX_TOK_CACHE_MAX_SIBLINGS_PER_HEAD)

            # 5) forget_prompt evicts matching entry and updates byte accounting.
            forgot_content = "forget_room:\n" + ("forget_row status ok\n" * 240) + "refused"
            forgot_ids = svc.encode_prompt([{"role": "user", "content": forgot_content}], None, {})
            self.assertTrue(any(e.ids == forgot_ids for e in svc._shared_prefix_tok_cache.values()))
            svc.forget_prompt(forgot_ids)
            self.assertFalse(any(e.ids == forgot_ids for e in svc._shared_prefix_tok_cache.values()))
            self.assertEqual(
                svc._shared_prefix_tok_bytes,
                sum(e.text_bytes for e in svc._shared_prefix_tok_cache.values()),
            )

            # 6) _read_tokenizer clears the cache completely.
            svc._read_tokenizer(tok)
            self.assertEqual(len(svc._shared_prefix_tok_cache), 0)
            self.assertEqual(svc._shared_prefix_tok_bytes, 0)


class PickSlotAndSlotPrefixTests(unittest.TestCase):
    def test_exact_continuation_and_equal_length_and_no_turn_id(self):
        T = 248045
        e = _bare_engine(batch=4, branch_min=8, turn_id=T)
        e.slot_held = [
            [1, 2, 3, 4, 5],        # no TURN_ID
            [1, 2, 3, T, 5, 6],     # has TURN_ID at 3
            [10, 20, 30],           # no TURN_ID
            [],
        ]
        turn_cache: dict = {}

        # Exact continuation (len(h) < len(prompt) and prompt[:len(h)] == h).
        p_cont = [1, 2, 3, 4, 5, 6]
        self.assertEqual(e._slot_prefix(0, p_cont, {}, _turn_cache=turn_cache), 5)
        self.assertEqual(e._slot_prefix(0, p_cont, {}, _turn_cache=None), 5)
        self.assertEqual(e.pick_slot(p_cont, _turn_cache=turn_cache), 0)

        # Exact equality (len(h) == len(prompt)): NOT a continuation; slot 0 has no TURN_ID -> 0, slot 1 has TURN_ID.
        p_eq0 = [1, 2, 3, 4, 5]
        self.assertEqual(e._slot_prefix(0, p_eq0, {}, _turn_cache=turn_cache), 0)
        self.assertIn(0, turn_cache)
        self.assertEqual(turn_cache[0][2], -1)
        self.assertIsNone(turn_cache[0][3])
        # Second call reuses cached last=-1.
        self.assertEqual(e._slot_prefix(0, [1, 2, 99], {}, _turn_cache=turn_cache), 0)

        # Last TURN_ID continuation: agrees through index 3 (T), diverges after.
        p_turn = [1, 2, 3, T, 99, 100]
        self.assertEqual(e._slot_prefix(1, p_turn, {}, _turn_cache=turn_cache), 3)
        self.assertEqual(e._slot_prefix(1, p_turn, {}, _turn_cache=None), 3)
        self.assertEqual(turn_cache[1][2], 3)

        # Exact equality on slot 1: last=3 < len(prompt)=6 and lo=6 >= 3 -> returns last=3.
        p_eq1 = [1, 2, 3, T, 5, 6]
        self.assertEqual(e._slot_prefix(1, p_eq1, {}, _turn_cache=turn_cache), _ref_slot_prefix(e, 1, p_eq1))
        self.assertEqual(e._slot_prefix(1, p_eq1, {}, _turn_cache=turn_cache), 3)

        # TURN_ID only at index 0 -> last=0 -> must return 0.
        e.slot_held[2] = [T, 7, 8, 9]
        p_zero = [T, 7, 8, 99]
        self.assertEqual(e._slot_prefix(2, p_zero, {}, _turn_cache=turn_cache), 0)
        self.assertEqual(_ref_slot_prefix(e, 2, p_zero), 0)

    def test_branch_boundaries_exact_edges_and_shared_system_filter(self):
        T = 248045
        BMIN = 10
        e = _bare_engine(batch=3, branch_min=BMIN, turn_id=T)

        # Shared system prefix of length 12 with TURN_ID at index 10 (right at BRANCH_BOUNDARY_MIN).
        sys_pfx = list(range(100, 110)) + [T, 200]
        # Slot 0 has branch turns at 10 (shared with slot 1), 15 (unique), and 19 (right at last - 1), plus last=20.
        h0 = sys_pfx + [301, 302, 303, T, 304, 305, 306, T, T, 307, 308]
        # Verify indices: len(sys_pfx)=12 -> 12:301, 13:302, 14:303, 15:T, 16:304, 17:305, 18:306, 19:T, 20:T
        self.assertEqual(h0[10], T)
        self.assertEqual(h0[15], T)
        self.assertEqual(h0[19], T)
        self.assertEqual(h0[20], T)
        # Slot 1 shares sys_pfx (including T at 10) then diverges at index 12.
        h1 = sys_pfx + [401, 402, 403, T, 404, 405]
        # Slot 2 has NO branch turns between BMIN and last.
        h2 = list(range(500, 510)) + [510, 511, 512, 513, 514, 515, T, 516]
        e.slot_held = [h0, h1, h2]

        turn_cache: dict = {}

        # 1. Branch right at last - 1 (index 19): both lo == last - 1 and len(prompt) == last enter branch fallback
        #    with i == last - 1 == 19; unique to slot 0 (slot 1 agrees 12 < 19, slot 2 agrees 0 < 19).
        p_last_m1 = h0[:19] + [999, 998]
        self.assertEqual(e._slot_prefix(0, p_last_m1, {}, _turn_cache=turn_cache), 19)
        self.assertEqual(_ref_slot_prefix(e, 0, p_last_m1), 19)
        self.assertEqual(turn_cache[0][3], [10, 15, 19])
        p_len_eq_last = h0[:20]
        self.assertEqual(e._slot_prefix(0, p_len_eq_last, {}, _turn_cache=turn_cache), 19)
        self.assertEqual(_ref_slot_prefix(e, 0, p_len_eq_last), 19)

        # 2. Branch at index 15 (prompt diverges at 17, between 15 and 19): reuses cached branch_turns.
        p_mid = h0[:17] + [888, 887]
        self.assertEqual(e._slot_prefix(0, p_mid, {}, _turn_cache=turn_cache), 15)
        self.assertEqual(_ref_slot_prefix(e, 0, p_mid), 15)

        # 3. Branch right at BRANCH_BOUNDARY_MIN (index 10):
        #    Here slot 2 agrees 0 < 10 (different conversation), so index 10 IS unique relative to slot 2 -> returns 10!
        p_bmin = h0[:12] + [777, 776, 775]
        self.assertEqual(e._slot_prefix(0, p_bmin, {}, _turn_cache=turn_cache), 10)
        self.assertEqual(_ref_slot_prefix(e, 0, p_bmin), 10)

        # 4. Now make slot 2 ALSO share sys_pfx: every other held slot agrees >= 12 >= 10 -> shared system boundary -> 0!
        e.slot_held[2] = sys_pfx + [601, 602, 603, T, 604]
        self.assertEqual(e._slot_prefix(0, p_bmin, {}, _turn_cache=turn_cache), 0)
        self.assertEqual(_ref_slot_prefix(e, 0, p_bmin), 0)
        # While index 15 is still unique to slot 0 (slots 1 and 2 agree only 12 < 15).
        self.assertEqual(e._slot_prefix(0, p_mid, {}, _turn_cache=turn_cache), 15)

        # 5. Slot with zero branch turns in [BMIN, last): caches empty list [] (not None) and returns 0.
        e.slot_held[2] = h2
        p_no_branch = h2[:15] + [999, 998, 997]
        self.assertEqual(e._slot_prefix(2, p_no_branch, {}, _turn_cache=turn_cache), 0)
        self.assertEqual(_ref_slot_prefix(e, 2, p_no_branch), 0)
        self.assertEqual(turn_cache[2][3], [])
        # Repeat query hits cached empty list cleanly.
        self.assertEqual(e._slot_prefix(2, h2[:14] + [991, 992], {}, _turn_cache=turn_cache), 0)

    def test_slot_groups_prefix_min_tie_breaking_and_single_eval_per_free_slot(self):
        T = 248045
        # Custom non-ascending slot_order to prove strict `>` preserves first-wins order in `free`.
        e = _bare_engine(batch=4, slot_groups=2, slot_order=[3, 1, 2, 0], branch_min=16, turn_id=T)
        e.SLOT_PREFIX_MIN = 20
        e.slot_used = [1.0, 2.0, 3.0, 4.0]

        # Tie between slot 3 and slot 2 (both match 25 tokens >= SLOT_PREFIX_MIN): slot 3 appears earlier in slot_order.
        pfx25 = list(range(1, 26))
        e.slot_held = [
            list(range(1, 10)),    # slot 0: short match (9 < 20)
            list(range(1, 15)),    # slot 1: short match (14 < 20)
            list(pfx25),           # slot 2: 25
            list(pfx25),           # slot 3: 25 (first in slot_order)
        ]
        prompt = pfx25 + [900, 901]
        self.assertEqual(e.pick_slot(prompt), 3)
        self.assertEqual(e.pick_slot(prompt), _ref_pick_slot(e, prompt))

        # Below SLOT_PREFIX_MIN (prefix 14 < 20): must NOT pick by prefix; must use group spread / empty / LRU.
        e.slot_held[2] = list(range(800, 810))
        e.slot_held[3] = list(range(900, 910))
        e.slot_busy[0] = True  # group 0 has 1 busy slot; group 1 (slots 2, 3) has 0 busy slots.
        short_prompt = list(range(1, 15)) + [999]
        got = e.pick_slot(short_prompt)
        want = _ref_pick_slot(e, short_prompt)
        self.assertEqual(got, want)
        self.assertEqual(got, 2)  # group 1 least recently used (slot_used[2]=3.0 < slot_used[3]=4.0)

        # Verify each free slot is evaluated at most ONCE per pick_slot() (duplicate held_prefix(best) eliminated).
        calls = []
        orig_prefix = e._slot_prefix

        def count_prefix(b, p, agreed, _turn_cache=None):
            calls.append(b)
            return orig_prefix(b, p, agreed, _turn_cache=_turn_cache)

        with mock.patch.object(e, "_slot_prefix", side_effect=count_prefix):
            e.pick_slot(short_prompt)
        free_slots = [b for b in e.slot_order if not e.slot_busy[b]]
        self.assertEqual(calls, free_slots, "each free slot must be evaluated exactly once")

    def test_mutated_slot_held_invalidation_with_and_without_turn_cache(self):
        T = 248045
        e = _bare_engine(batch=2, branch_min=6, turn_id=T)
        h0 = [1, 2, 3, 4, 5, 6, T, 7, 8, T, 9]
        e.slot_held = [h0, [99, 98, 97]]

        turn_cache: dict = {}
        # 1. Initial call caches last=9.
        self.assertEqual(e._slot_prefix(0, [1, 2, 3, 4, 5, 6, T, 7, 8, T, 99], {}, _turn_cache=turn_cache), 9)
        self.assertEqual(turn_cache[0][2], 9)

        # 2. In-place append of a later TURN_ID changes len(h) -> invalidates turn_cache entry.
        h0.extend([10, 11, T, 12])
        p_after_append = h0[:14] + [999]
        self.assertEqual(e._slot_prefix(0, p_after_append, {}, _turn_cache=turn_cache), 13)
        self.assertEqual(_ref_slot_prefix(e, 0, p_after_append), 13)
        self.assertEqual(turn_cache[0][1], len(h0))
        self.assertEqual(turn_cache[0][2], 13)

        # 3. Rebinding slot_held[0] to a DIFFERENT list with the EXACT SAME length -> invalidates via `entry[0] is h`.
        same_len_no_turn = list(range(100, 100 + len(h0)))
        self.assertEqual(len(same_len_no_turn), len(h0))
        e.slot_held[0] = same_len_no_turn
        p_rebound = same_len_no_turn[:10] + [999]
        self.assertEqual(e._slot_prefix(0, p_rebound, {}, _turn_cache=turn_cache), 0)
        self.assertEqual(turn_cache[0][0] is same_len_no_turn, True)
        self.assertEqual(turn_cache[0][2], -1)

        # 4. Standalone call (_turn_cache=None) handles even same-object, same-length element overwrite cleanly.
        same_len_no_turn[8] = T
        p_inplace_elem = same_len_no_turn[:9] + [999]
        self.assertEqual(e._slot_prefix(0, p_inplace_elem, {}, _turn_cache=None), 8)
        self.assertEqual(_ref_slot_prefix(e, 0, p_inplace_elem), 8)

    def test_randomized_parity_against_reference_across_turn_cache_modes(self):
        T = 248045
        rng = random.Random(20261225)
        for slot_groups in (1, 2):
            batch = 8
            slot_order = list(range(batch))
            rng.shuffle(slot_order)
            e = _bare_engine(batch=batch, slot_groups=slot_groups, slot_order=slot_order, branch_min=12, turn_id=T)
            e.SLOT_PREFIX_MIN = 10
            e.SIDE_REQUEST_MIN = 20

            shared_root = [100 + i for i in range(14)]
            shared_root[12] = T
            for b in range(batch):
                if b == 0:
                    e.slot_held[b] = []
                elif b == 1:
                    e.slot_held[b] = [rng.randint(1, 50) for _ in range(18)]  # no TURN_ID
                else:
                    buf = list(shared_root) if (b % 2 == 0) else [200 + b * 10 + i for i in range(14)]
                    for k in range(rng.randint(8, 30)):
                        buf.append(T if rng.random() < 0.22 else rng.randint(1, 40))
                    e.slot_held[b] = buf
                e.slot_used[b] = rng.uniform(0.0, 100.0)

            shared_cache: dict = {}
            for _ in range(60):
                # Generate prompts from exact continuations, turn continuations, branches, exact equals, or fresh chats.
                kind = rng.choice(("cont", "eq", "turn", "branch", "fresh"))
                src = rng.choice([h for h in e.slot_held if h])
                if kind == "cont":
                    prompt = list(src) + [rng.randint(1, 50) for _ in range(rng.randint(1, 5))]
                elif kind == "eq":
                    prompt = list(src)
                elif kind == "turn":
                    cut = rng.randint(1, len(src))
                    prompt = list(src[:cut]) + [rng.randint(500, 600) for _ in range(rng.randint(1, 10))]
                elif kind == "branch":
                    cut = rng.randint(12, len(src))
                    prompt = list(src[:cut]) + [rng.randint(700, 800) for _ in range(rng.randint(1, 8))]
                else:
                    prompt = [rng.randint(900, 999) for _ in range(rng.randint(5, 30))]

                for b in range(batch):
                    want_p = _ref_slot_prefix(e, b, prompt)
                    got_nocache = e._slot_prefix(b, prompt, {}, _turn_cache=None)
                    got_cached = e._slot_prefix(b, prompt, {}, _turn_cache=shared_cache)
                    self.assertEqual(got_nocache, want_p, (slot_groups, kind, b))
                    self.assertEqual(got_cached, want_p, (slot_groups, kind, b))

                want_slot = _ref_pick_slot(e, prompt)
                self.assertEqual(e.pick_slot(prompt, _turn_cache=None), want_slot)
                self.assertEqual(e.pick_slot(prompt, _turn_cache=shared_cache), want_slot)

    def test_coalesce_passes_scoped_turn_cache_and_clears_claimed_slots(self):
        T = StrataEngine.TURN_ID
        batch = 6
        e = _bare_engine(batch=batch, slot_groups=1, branch_min=16, turn_id=T)
        e.slot_cv = threading.Condition()
        e.slot_claims = set()
        e.slot_live = [None] * batch
        e.slot_active_prompt = [[] for _ in range(batch)]
        e.active_decode_slots = set()
        e.slot_co_ok = set()
        e.slot_co_ok_ts = {}
        e.arrivals = []
        e.wait_lens = []
        e.gen = 1
        e.info = {"batch_slots": batch, "co_read": 1}
        e.slot_busy[0] = True  # lead slot already busy
        e.active_decode_slots.add(0)

        # Populate warm buffers in slots 1..5.
        for b in range(1, batch):
            e.slot_held[b] = [b * 1000 + i for i in range(40)] + [T, b * 1000 + 41, b * 1000 + 42]

        sent: list[tuple[int, list[int]]] = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, prompt))

        # Spy on pick_slot to inspect the _turn_cache dict instance passed across followers.
        seen_caches: list[tuple[int, dict | None, set[int]]] = []
        orig_pick = e.pick_slot

        def spy_pick(prompt, _turn_cache=None):
            slot = orig_pick(prompt, _turn_cache=_turn_cache)
            seen_caches.append((slot, _turn_cache, set(_turn_cache.keys()) if _turn_cache is not None else set()))
            return slot

        now = time.monotonic()
        lead_cancel = threading.Event()
        lead_prompt = [9000 + i for i in range(64)]
        f1 = threading.Event()
        f2 = threading.Event()
        f3 = threading.Event()
        # f1 continues slot 3's turn; f2 continues slot 5's turn; f3 is a fresh prompt.
        p1 = e.slot_held[3][:41] + [7001 + i for i in range(20)]
        p2 = e.slot_held[5][:41] + [7101 + i for i in range(20)]
        p3 = [8000 + i for i in range(64)]
        e.arrivals.extend([now, now, now, now])
        e.wait_lens = [
            [len(p1), now, True, p1, f1],
            [len(p2), now, True, p2, f2],
            [len(p3), now, True, p3, f3],
        ]

        with mock.patch.object(e, "pick_slot", side_effect=spy_pick), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            e._coalesce(lead_cancel, lead_prompt, skip_wait=True)

        self.assertEqual([s for s, _ in sent], [3, 5, 1])
        self.assertEqual(len(seen_caches), 3)
        # All 3 pick_slot calls inside one _coalesce() share the exact same _turn_cache dict.
        cache_obj = seen_caches[0][1]
        self.assertIsInstance(cache_obj, dict)
        self.assertIs(seen_caches[1][1], cache_obj)
        self.assertIs(seen_caches[2][1], cache_obj)
        # Claimed slots (3, 5, 1) had slot_held cleared and were popped from pick_turn_cache immediately.
        for claimed in (3, 5, 1):
            self.assertEqual(e.slot_held[claimed], [])
            self.assertNotIn(claimed, cache_obj)
        # Unclaimed warm slots (2, 4) remained cached inside pick_turn_cache.
        self.assertIn(2, cache_obj)
        self.assertIn(4, cache_obj)
        # When follower 2 ran, slot 3 had already been popped from cache_obj.
        self.assertNotIn(3, seen_caches[1][2])
        # When follower 3 ran, slots 3 and 5 had already been popped from cache_obj.
        self.assertNotIn(3, seen_caches[2][2])
        self.assertNotIn(5, seen_caches[2][2])

    def test_coalesce_remains_compatible_with_one_arg_pick_slot_override(self):
        e = _bare_engine(batch=4, slot_groups=1)
        e.slot_cv = threading.Condition()
        e.slot_claims = set()
        e.slot_live = [None] * 4
        e.active_decode_slots = set()
        e.arrivals = []
        e.wait_lens = []
        e.gen = 1
        e.info = {"batch_slots": 4, "co_read": 1}
        e.slot_busy[0] = True
        e.pick_slot = lambda prompt: next((i for i, b in enumerate(e.slot_busy) if not b), None)
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        now = time.monotonic()
        f1 = threading.Event()
        e.arrivals.extend([now, now])
        e.wait_lens = [[40, now, True, [2] * 40, f1]]
        with mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            e._coalesce(threading.Event(), [1] * 40, skip_wait=True)
        self.assertEqual(sent, [1])

    def test_slot_prefix_avoids_slot_agree_on_exact_continuation_and_no_turn_mismatch(self):
        T = 248045
        e = _bare_engine(batch=3, branch_min=8, turn_id=T)
        e.slot_held = [
            list(range(10, 110)),   # slot 0: exact continuation, no TURN_ID
            list(range(200, 300)),  # slot 1: endpoint mismatch, no TURN_ID
            [10] + list(range(500, 598)) + [109],  # slot 2: same first & last token, interior mismatch, no TURN_ID
        ]
        prompt = list(range(10, 110)) + [999, 998]

        with mock.patch.object(e, "_slot_agree", wraps=e._slot_agree) as spy_agree:
            agreed: dict = {}
            # Exact continuation must NOT invoke _slot_agree and must cache agreed[0] = len(h).
            self.assertEqual(e._slot_prefix(0, prompt, agreed), 100)
            self.assertEqual(agreed.get(0), 100)
            # Re-checking with agreed[0] already populated must also stay off _slot_agree.
            self.assertEqual(e._slot_prefix(0, prompt, agreed), 100)
            # Mismatching no-TURN_ID slots (both endpoint mismatch and interior mismatch) must NOT invoke _slot_agree.
            self.assertEqual(e._slot_prefix(1, prompt, agreed), 0)
            self.assertEqual(e._slot_prefix(2, prompt, agreed), 0)
            self.assertEqual(spy_agree.call_count, 0, "_slot_agree must not run on exact continuation or no-TURN_ID mismatch")

    def test_pick_slot_calls_three_arg_slot_prefix_override_without_turn_cache_kwarg(self):
        e = _bare_engine(batch=3, slot_groups=1)
        e.slot_held = [[1, 2], [1, 2, 3, 4], [1]]
        seen = []

        def three_arg_prefix(b, prompt, agreed):
            seen.append(b)
            h = e.slot_held[b]
            return len(h) if len(h) < len(prompt) and prompt[:len(h)] == h else 0

        e._slot_prefix = three_arg_prefix
        self.assertEqual(e.pick_slot([1, 2, 3, 4, 5]), 1)
        self.assertEqual(seen, [0, 1, 2])

    def test_coalesce_mock_side_effect_one_arg_pick_slot_called_once_per_follower(self):
        e = _bare_engine(batch=4, slot_groups=1)
        e.slot_cv = threading.Condition()
        e.slot_claims = set()
        e.slot_live = [None] * 4
        e.active_decode_slots = set()
        e.arrivals = []
        e.wait_lens = []
        e.gen = 1
        e.info = {"batch_slots": 4, "co_read": 1}
        e.slot_busy[0] = True
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        now = time.monotonic()
        f1 = threading.Event()
        f2 = threading.Event()
        e.arrivals.extend([now, now, now])
        e.wait_lens = [
            [40, now, True, [2] * 40, f1],
            [40, now, True, [3] * 40, f2],
        ]
        one_arg = lambda prompt: next((i for i, b in enumerate(e.slot_busy) if not b), None)
        with mock.patch.object(e, "pick_slot", side_effect=one_arg) as mock_pick, \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            e._coalesce(threading.Event(), [1] * 40, skip_wait=True)

        self.assertEqual(sent, [1, 2])
        self.assertEqual(mock_pick.call_count, 2, "1-arg MagicMock side_effect must be invoked exactly once per follower")

    def test_coalesce_26_identical_16k_followers_slashes_lcp_calls_and_preserves_order(self):
        T = StrataEngine.TURN_ID
        batch = 64
        pfx_len = 16384
        shared_pfx = [100 + (i % 500) for i in range(pfx_len)]
        shared_pfx[9000] = T  # shared system/history boundary >= BRANCH_BOUNDARY_MIN
        lead_prompt = shared_pfx + [2000 + i for i in range(25)]

        e = _bare_engine(batch=batch, slot_groups=1, branch_min=8192, turn_id=T)
        e.slot_cv = threading.Condition()
        e.slot_claims = set()
        e.slot_live = [None] * batch
        e.slot_active_prompt = [[] for _ in range(batch)]
        e.active_decode_slots = set()
        e.slot_co_ok = set()
        e.slot_co_ok_ts = {}
        e.arrivals = []
        e.wait_lens = []
        e.gen = 1
        e.info = {"batch_slots": batch, "co_read": 1, "radix_prefix": 1}
        e.slot_busy[0] = True
        e.active_decode_slots.add(0)

        # 19 idle held slots sharing the 16K prefix with a later TURN_ID in the suffix (matches Wave 5 shape:
        # every held slot enters _slot_agree + branch check and returns 0 because boundary 9000 is shared).
        for b in range(1, 20):
            e.slot_held[b] = shared_pfx + [3000 + b, 3100 + b, T, 3200 + b, 3300 + b]
        # Slots 20..63 are empty.

        n_followers = 26
        now = time.monotonic()
        followers = []
        for i in range(n_followers):
            p = shared_pfx + [4000 + i] + [5000 + j for j in range(24)]
            rq = threading.Event()
            followers.append([len(p), now, True, p, rq])
        e.wait_lens = followers

        # Compute reference slot picks on a clone of the initial slot state.
        ref_e = _bare_engine(batch=batch, slot_groups=1, branch_min=8192, turn_id=T)
        ref_e.slot_busy = list(e.slot_busy)
        ref_e.slot_held = [list(h) for h in e.slot_held]
        expected_slots = []
        for entry in followers:
            s = _ref_pick_slot(ref_e, entry[3])
            expected_slots.append(s)
            ref_e.slot_busy[s] = True
            ref_e.slot_held[s] = []

        sent: list[int] = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(e, "_lcp_len", wraps=e._lcp_len) as spy_lcp, \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 100), \
             mock.patch.object(server, "COALESCE_TOKENS", 1 << 20), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            picked_n = e._coalesce(threading.Event(), lead_prompt, skip_wait=True)

        self.assertEqual(picked_n, n_followers)
        self.assertEqual(sent, expected_slots)
        # 26 unique follower LCPs + 19 unique held-slot LCPs = 45 (<= 2 * 26 = 52, vs 520 before).
        self.assertLessEqual(spy_lcp.call_count, 2 * n_followers,
                             f"expected <= {2 * n_followers} _lcp_len calls, got {spy_lcp.call_count}")
        self.assertEqual(spy_lcp.call_count, n_followers + 19)

    def test_coalesce_memos_lead_lcp_across_has_shared_waiter_and_picked(self):
        e = _bare_engine(batch=4, slot_groups=1)
        e.slot_cv = threading.Condition()
        e.slot_claims = set()
        e.slot_live = [None] * 4
        e.active_decode_slots = set()
        e.slot_co_ok = set()
        e.slot_co_ok_ts = {}
        e.arrivals = []
        e.gen = 1
        e.info = {"batch_slots": 4, "co_read": 1, "radix_prefix": 1}
        e.slot_busy[0] = True
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        shared = [7] * 1200
        lead_prompt = shared + [1] * 16
        f_prompt = shared + [2] * 16
        now = time.monotonic()
        e.wait_lens = [[len(f_prompt), now, True, f_prompt, threading.Event()]]

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(e, "_lcp_len", wraps=e._lcp_len) as spy_lcp, \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 100), \
             mock.patch.object(server, "COALESCE_TOKENS", 1 << 20), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            picked_n = e._coalesce(threading.Event(), lead_prompt, skip_wait=True)

        self.assertEqual(picked_n, 1)
        self.assertEqual(sent, [1])
        self.assertEqual(spy_lcp.call_count, 1)

    def test_slot_agree_cached_exact_parity_and_ref_slot_cleanup(self):
        import array as _array

        T = 248045
        e = _bare_engine(batch=5, branch_min=16, turn_id=T)
        # _lcp_len_seq start-offset edge cases (list and int32 array).
        a_list = [1, 2, 3, 4, 5, 6, 7]
        b_list = [1, 2, 3, 4, 9, 6, 7]
        self.assertEqual(StrataEngine._lcp_len_seq(a_list, b_list, 7, start=-3), 4)
        self.assertEqual(StrataEngine._lcp_len_seq(a_list, b_list, 7, start=2), 4)
        self.assertEqual(StrataEngine._lcp_len_seq(a_list, b_list, 7, start=4), 4)
        self.assertEqual(StrataEngine._lcp_len_seq(a_list, b_list, 5, start=7), 5)
        self.assertEqual(StrataEngine._lcp_len_seq(a_list, a_list, 7, start=3), 7)
        a_arr = _array.array("i", a_list)
        b_arr = _array.array("i", b_list)
        self.assertEqual(StrataEngine._lcp_len_seq(a_arr, b_arr, 7, start=2), 4)
        self.assertEqual(StrataEngine._lcp_len_seq(a_arr, a_arr, 7, start=3), 7)

        ref_prompt = list(range(100)) + [T] + [900] * 10
        h0 = list(range(100)) + [T] + [800] * 30 + [T, 801]         # a == 101; diverges from ref at 101
        h1 = list(range(80)) + [700] * 20                           # a == 80 (< d cases)
        h2 = list(range(100)) + [T] + [900] * 5 + [750] * 20        # a == 106 (> d cases)
        h3 = [555] * 40                                              # a == 0
        e.slot_held = [h0, h1, h2, h3, []]

        prompts = [
            list(range(100)) + [T] + [800] * 20 + [600] * 5,  # d == a == 101, shares 20 extra tokens with h0!
            list(range(100)) + [T] + [777] * 10,              # d == a == 101, h0[101] != p[101]
            list(range(90)) + [666] * 20,                     # d == 90 (d > a for h1, d < a for h0/h2)
            list(range(100)) + [T] + [900] * 10 + [611] * 5,  # d == 111 (> a for all)
            [555] * 30 + [622] * 5,                           # d == 0, a == 0 for h3 (fallback to _slot_agree)
        ]
        ref_slots: dict = {}
        ref_prompts = {id(p): (p, StrataEngine._lcp_len(ref_prompt, p)) for p in prompts}
        turn_cache = {
            StrataEngine._TURN_CACHE_REF_KEY: (ref_prompt, len(ref_prompt), ref_slots, ref_prompts),
        }
        for p in prompts:
            for b in range(len(e.slot_held)):
                got = e._slot_prefix(b, p, {}, _turn_cache=turn_cache)
                want = _ref_slot_prefix(e, b, p)
                self.assertEqual(got, want, (b, p[:5], p[-5:]))
                if e.slot_held[b]:
                    agreed_got = e._slot_agree_cached(b, p, {}, turn_cache)
                    agreed_want = StrataEngine._lcp_len(e.slot_held[b], p)
                    self.assertEqual(agreed_got, agreed_want, (b, p[:5], p[-5:]))

        # Verify _coalesce clears both pick_turn_cache[slot] and pick_ref_slots[slot] when claiming a slot.
        e2 = _bare_engine(batch=4, slot_groups=1, branch_min=16, turn_id=T)
        e2.slot_cv = threading.Condition()
        e2.slot_claims = set()
        e2.slot_live = [None] * 4
        e2.slot_active_prompt = [[] for _ in range(4)]
        e2.active_decode_slots = set()
        e2.slot_co_ok = set()
        e2.slot_co_ok_ts = {}
        e2.arrivals = []
        e2.gen = 1
        e2.info = {"batch_slots": 4, "co_read": 1, "radix_prefix": 1}
        e2.slot_busy[0] = True
        pfx = [10 + (i % 97) for i in range(1100)]
        e2.slot_held[1] = pfx + [T, 200, 201]
        e2.slot_held[2] = pfx + [T, 300, 301]
        e2._send_bco = lambda slot, prompt, payload_bytes=None: None
        seen_turn_caches = []
        orig_pick = e2.pick_slot

        def spy_pick(prompt, _turn_cache=None):
            seen_turn_caches.append(_turn_cache)
            return orig_pick(prompt, _turn_cache=_turn_cache)

        now = time.monotonic()
        lead = pfx + [T, 400, 401]
        f1 = pfx + [T, 200, 999]
        f2 = pfx + [T, 500, 501]
        e2.arrivals.extend([now, now, now])
        e2.wait_lens = [
            [len(f1), now, True, f1, threading.Event()],
            [len(f2), now, True, f2, threading.Event()],
        ]
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(e2, "pick_slot", side_effect=spy_pick), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_TOKENS", 1 << 20), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            e2._coalesce(threading.Event(), lead, skip_wait=True)

        tc = seen_turn_caches[0]
        ref_slots_used = tc[StrataEngine._TURN_CACHE_REF_KEY][2]
        self.assertNotIn(1, tc)
        self.assertNotIn(1, ref_slots_used)
        self.assertNotIn(2, tc)
        self.assertNotIn(2, ref_slots_used)

    def test_lcp_len_seq_neg_lim_ref_fallbacks_warm_unread_and_zero_retention(self):
        import gc
        import weakref

        # Negative / zero lim must return 0 before clamping start.
        self.assertEqual(StrataEngine._lcp_len_seq([1], [1], -5), 0)
        self.assertEqual(StrataEngine._lcp_len_seq([1], [1], 0, start=3), 0)

        T = StrataEngine.TURN_ID
        e = _bare_engine(batch=3, branch_min=16, turn_id=T)
        h_eq = [10, 20, 30, 40, 50]
        ref_p = [10, 20, 30, 40, 50]
        e.slot_held = [h_eq, [10, 20, 99, 88], []]
        p_same_len = list(h_eq)
        p_longer = list(h_eq) + [60, 70]

        # d == a == len(h) and d == a == len(prompt) (a >= lim branch).
        ref_prompts = {
            id(p_same_len): (p_same_len, 5),
            id(p_longer): (p_longer, 5),
        }
        tc = {StrataEngine._TURN_CACHE_REF_KEY: (ref_p, len(ref_p), {}, ref_prompts)}
        self.assertEqual(e._slot_agree_cached(0, p_same_len, {}, tc), 5)
        self.assertEqual(e._slot_agree_cached(0, p_longer, {}, tc), 5)

        # Fallback to _slot_agree when len(ref_prompt) != ref_len.
        ref_p_mut = list(ref_p)
        tc_len_mismatch = {StrataEngine._TURN_CACHE_REF_KEY: (ref_p_mut, len(ref_p_mut) + 1, {}, ref_prompts)}
        with mock.patch.object(e, "_slot_agree", wraps=e._slot_agree) as spy_agree:
            self.assertEqual(e._slot_agree_cached(0, p_same_len, {}, tc_len_mismatch), 5)
            self.assertEqual(spy_agree.call_count, 1)

        # Fallback to _slot_agree when p_rec[0] is not prompt (recycled id guard).
        other_list = list(p_same_len)
        tc_id_mismatch = {StrataEngine._TURN_CACHE_REF_KEY: (ref_p, len(ref_p), {}, {id(p_same_len): (other_list, 0)})}
        with mock.patch.object(e, "_slot_agree", wraps=e._slot_agree) as spy_agree:
            self.assertEqual(e._slot_agree_cached(0, p_same_len, {}, tc_id_mismatch), 5)
            self.assertEqual(spy_agree.call_count, 1)

        # warm_unread=True with _turn_cache=pick_turn_cache + weakref zero-retention check after _coalesce returns.
        class _TrackList(list):
            pass

        e2 = _bare_engine(batch=6, slot_groups=1, branch_min=16, turn_id=T)
        e2.slot_cv = threading.Condition()
        e2.slot_claims = set()
        e2.slot_live = [None] * 6
        e2.slot_active_prompt = [[] for _ in range(6)]
        e2.active_decode_slots = set()
        e2.slot_co_ok = set()
        e2.slot_co_ok_ts = {}
        e2.arrivals = []
        e2.gen = 1
        e2.info = {"batch_slots": 6, "co_read": 1, "radix_prefix": 1}
        e2.slot_busy[0] = True
        pfx = [10 + (i % 89) for i in range(1100)]
        held1 = _TrackList(pfx + [T, 200, 201])
        lead = _TrackList(pfx + [T, 300, 301])
        f1 = _TrackList(pfx + [T, 200, 999])
        f2 = _TrackList(pfx + [T, 400, 401])
        e2.slot_held[1] = held1
        sent = []
        e2._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
        now = time.monotonic()
        e2.arrivals.extend([now, now, now])
        e2.wait_lens = [
            [len(f1), now, True, f1, threading.Event()],
            [len(f2), now, True, f2, threading.Event()],
        ]
        w_lead = weakref.ref(lead)
        w_held1 = weakref.ref(held1)
        w_f1 = weakref.ref(f1)
        w_f2 = weakref.ref(f2)

        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WARM_UNREAD": "1",
        }), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_TOKENS", 1 << 20), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            picked_n = e2._coalesce(threading.Event(), lead, skip_wait=True)

        self.assertEqual(picked_n, 2)
        self.assertEqual(sent, [1, 2])
        # Drop external references; _coalesce must retain zero refs to lead, claimed held1, or followers.
        e2.wait_lens.clear()
        del lead, held1, f1, f2
        gc.collect()
        self.assertIsNone(w_lead())
        self.assertIsNone(w_held1())
        self.assertIsNone(w_f1())
        self.assertIsNone(w_f2())


if __name__ == "__main__":
    unittest.main()
