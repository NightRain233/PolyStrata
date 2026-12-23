"""Unit and protocol tests for opt-in STRATA_COALESCE_SOLO_WAIT.

Verifies that:
- Default OFF (unset / 0) keeps solo GEN zero-wait and byte-identical to baseline even when
  COALESCE_WAIT_MS > 0.
- Opt-in STRATA_COALESCE_SOLO_WAIT=1 enables solo-wait and in-flight tokenization coalescing
  for concurrent non-shared requests (e.g. C=2 with STRATA_COALESCE_MIN_REQS=2) even when
  STRATA_COALESCE_SHARED_PREFIX=0 and shared_prefix_mib=0 / radix_prefix=0.
- Zero solo overhead when COALESCE_WAIT_MS=0 or when the prompt cannot fit another follower
  within COALESCE_TOKENS.
- Cancellation and sibling tokenization errors exit promptly without leaking ctl, slots, or
  tokenizing counters.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[2]
if str(TERM_DIR) not in sys.path:
    sys.path.insert(0, str(TERM_DIR))

from serve import server
from serve.test_parallel import FakeEngineCase


class CoalesceSoloWaitTests(FakeEngineCase):
    def _start_plain_co(self, *, slots: int = 2, ctx: int = 65536):
        # Plain co_read=1 engine WITHOUT --radix-prefix or --shared-prefix-mib,
        # so _coalesce_shared_prefix_enabled() is always False.
        self.start(slots=slots, more=("--co-read", "--ctx", str(ctx), "--bintok"))
        self.assertFalse(self.engine._coalesce_shared_prefix_enabled())

    def test_default_off_skips_solo_wait_even_with_wait_ms_set(self):
        self._start_plain_co(slots=2)
        p = [65 + (i % 26) for i in range(400)]

        for env_val in (None, "", "0", "false", "off", "no"):
            send_delays = []
            orig_send_gen = self.engine._send_gen

            def spy_send_gen(*a, **kw):
                send_delays.append(time.monotonic() - t0)
                return orig_send_gen(*a, **kw)

            with mock.patch.dict(os.environ, {}, clear=False):
                if env_val is None:
                    os.environ.pop("STRATA_COALESCE_SOLO_WAIT", None)
                else:
                    os.environ["STRATA_COALESCE_SOLO_WAIT"] = env_val
                os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
                self.assertFalse(self.engine._coalesce_solo_wait_enabled())
                t0 = time.monotonic()
                with mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 250):
                    out = [t for t in self.engine.generate_batched(p, 4, {}, threading.Event()) if t is not None]
            self.assertTrue(out)
            self.assertTrue(send_delays and send_delays[0] < 0.10,
                            f"default OFF (env={env_val!r}) must not sleep COALESCE_WAIT_MS; delayed {send_delays}")

        lines = self.log.read_text().splitlines()
        self.assertTrue(any(l.startswith("GEN ") for l in lines), f"expected solo GEN; log={lines}")
        self.assertFalse(any(l.startswith("BCO ") for l in lines), f"unexpected BCO; log={lines}")

    def test_opt_in_toggle_values_and_co_n_guard(self):
        self._start_plain_co(slots=2)
        for on_val in ("1", "true", "on", "yes", "TRUE"):
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SOLO_WAIT": on_val}, clear=False):
                os.environ.pop("STRATA_COALESCE_PREFILL", None)
                self.assertTrue(self.engine._coalesce_solo_wait_enabled(), f"expected enabled for {on_val!r}")
        # Disabled when STRATA_COALESCE_PREFILL=0 forces _co_n() <= 1.
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SOLO_WAIT": "1", "STRATA_COALESCE_PREFILL": "0"}), \
             mock.patch.object(server, "COALESCE_PREFILL", 0):
            self.assertFalse(self.engine._coalesce_solo_wait_enabled())

    def test_simultaneous_c2_unrelated_prompts_wait_for_tokenizing_and_emit_bco(self):
        self._start_plain_co(slots=2)
        # Distinct unrelated prompts (lcp == 0), each 1200 tokens; est_tokens=8800 tests the
        # realistic 8K char/4 estimate (> COALESCE_TOKENS // 2 = 8192) still fitting within budget.
        p0 = [65 + (i % 20) for i in range(1200)]
        p1 = [97 + ((i * 3 + 7) % 20) for i in range(1200)]
        c0, c1 = threading.Event(), threading.Event()
        sig0 = hash("doc-alpha-" + ("a" * 4096))
        sig1 = hash("doc-beta-" + ("b" * 4096))
        self.engine.begin_tokenizing(c0, prefix_sig=sig0, est_tokens=8800)
        self.engine.begin_tokenizing(c1, prefix_sig=sig1, est_tokens=8800)
        self.assertEqual(self.engine._tokenizing_reqs, 2)

        out, errs, bco_counts = {}, [], []
        orig_coalesce = self.engine._coalesce

        def spy_coalesce(cancel, lead_prompt, skip_wait=False):
            n = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait)
            bco_counts.append(n)
            return n

        def run(idx, prompt, cancel, tok_delay_s):
            try:
                if tok_delay_s:
                    time.sleep(tok_delay_s)
                out[idx] = [t for t in self.engine.generate_batched(prompt, 8, {}, cancel) if t is not None]
            except Exception as e:
                errs.append((idx, repr(e)))
            finally:
                self.engine.end_tokenizing(cancel)

        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SOLO_WAIT": "1",
            "STRATA_COALESCE_SHARED_PREFIX": "0",
        }), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_coalesce), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 80):
            t0 = threading.Thread(target=run, args=(0, p0, c0, 0.0))
            t1 = threading.Thread(target=run, args=(1, p1, c1, 0.025))
            t0.start()
            t1.start()
            t0.join(30)
            t1.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 2)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        self.assertTrue(bco_counts and bco_counts[0] == 1, f"expected 1 BCO follower; got {bco_counts}")
        lines = self.log.read_text().splitlines()
        self.assertFalse(any(l.startswith("GEN ") for l in lines), f"expected zero solo GEN; log={lines}")
        first_bgen = next(i for i, l in enumerate(lines) if l.startswith("BGEN "))
        bcos_before = [l for l in lines[:first_bgen] if l.startswith("BCO ")]
        self.assertEqual(len(bcos_before), 1, f"expected BCO before first BGEN; log={lines[:10]}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

    def test_solo_wait_wakes_on_sibling_begin_tokenizing_and_coalesces_in_second_phase(self):
        self._start_plain_co(slots=2)
        # Req A enters solo-wait while alone (already_waited_co=True).
        # At t=15ms Req B starts tokenizing (wakes Req A into _coalesce(skip_wait=True)).
        # At t=40ms Req B finishes tokenizing and enters wait_lens -> _coalesce MUST capture it!
        p0 = [65 + (i % 19) for i in range(800)]
        p1 = [97 + ((i * 5 + 1) % 19) for i in range(800)]
        c0, c1 = threading.Event(), threading.Event()
        out, errs = {}, []

        def run_a():
            try:
                out[0] = [t for t in self.engine.generate_batched(p0, 8, {}, c0) if t is not None]
            except Exception as e:
                errs.append((0, repr(e)))

        def run_b():
            try:
                time.sleep(0.015)
                self.engine.begin_tokenizing(c1)
                time.sleep(0.025)
                out[1] = [t for t in self.engine.generate_batched(p1, 8, {}, c1) if t is not None]
            except Exception as e:
                errs.append((1, repr(e)))
            finally:
                self.engine.end_tokenizing(c1)

        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SOLO_WAIT": "1",
            "STRATA_COALESCE_SHARED_PREFIX": "0",
        }), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 120):
            ta = threading.Thread(target=run_a)
            tb = threading.Thread(target=run_b)
            ta.start()
            tb.start()
            ta.join(30)
            tb.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 2)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        lines = self.log.read_text().splitlines()
        self.assertFalse(any(l.startswith("GEN ") for l in lines), f"expected zero solo GEN; log={lines}")
        self.assertTrue(any(l.startswith("BCO ") for l in lines), f"expected BCO coalescing; log={lines}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

    def test_solo_zero_wait_when_wait_ms_zero_and_oversized_prompt_skips_wait(self):
        self._start_plain_co(slots=2)
        p_short = [65 + (i % 26) for i in range(400)]
        coalesce_calls = []
        send_delays = []
        orig_send_gen = self.engine._send_gen

        def spy_send_gen(*a, **kw):
            send_delays.append(time.monotonic() - t0)
            return orig_send_gen(*a, **kw)

        # 1) STRATA_COALESCE_SOLO_WAIT=1 + COALESCE_WAIT_MS=0 + tok_inflight=0 -> 0 ms wait, solo GEN.
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SOLO_WAIT": "1",
            "STRATA_COALESCE_SHARED_PREFIX": "0",
        }), \
             mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (coalesce_calls.append(1), 0)[1]), \
             mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            c = threading.Event()
            with self.engine.track_tokenizing(c):
                t0 = time.monotonic()
                out = [t for t in self.engine.generate_batched(p_short, 4, {}, c) if t is not None]
        self.assertTrue(out)
        self.assertEqual(coalesce_calls, [], "solo request with WAIT_MS=0 must bypass _coalesce and take GEN")
        self.assertTrue(send_delays and send_delays[0] < 0.05, f"expected 0-wait solo GEN; delayed {send_delays}")
        self.assertEqual(self.engine._tokenizing_reqs, 0)

        # 2) Prompt too large to fit any non-shared follower (len + 32 > COALESCE_TOKENS) with shared_sp=0
        #    skips solo-wait immediately even when COALESCE_WAIT_MS=300.
        p_huge = [65 + (i % 26) for i in range(500)]
        send_delays.clear()
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SOLO_WAIT": "1",
            "STRATA_COALESCE_SHARED_PREFIX": "0",
        }), \
             mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 300):
            t0 = time.monotonic()
            out2 = [t for t in self.engine.generate_batched(p_huge, 4, {}, threading.Event()) if t is not None]
        self.assertTrue(out2)
        self.assertTrue(send_delays and send_delays[0] < 0.10,
                        f"oversized non-shared prompt must skip solo wait; delayed {send_delays}")

        # 3) _coalesce() skips 150ms tokenizing wait immediately for an oversized non-shared sibling.
        lead_c = threading.Event()
        sib_c = threading.Event()
        self.engine.begin_tokenizing(sib_c, prefix_sig=hash("other-" + ("x" * 4096)), est_tokens=64000)
        try:
            with mock.patch.dict(os.environ, {
                "STRATA_COALESCE_SOLO_WAIT": "1",
                "STRATA_COALESCE_SHARED_PREFIX": "0",
            }), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                t_co = time.monotonic()
                picked = self.engine._coalesce(lead_c, p_short, skip_wait=True)
                dt_co = time.monotonic() - t_co
        finally:
            self.engine.end_tokenizing(sib_c)
        self.assertEqual(picked, 0)
        self.assertLess(dt_co, 0.025, f"oversized non-shared sibling must not block _coalesce; took {dt_co*1000:.1f} ms")

    def test_respects_coalesce_min_reqs_threshold(self):
        self._start_plain_co(slots=2)
        p0 = [65 + (i % 20) for i in range(500)]
        p1 = [97 + ((i * 7 + 3) % 20) for i in range(500)]
        lead_c = threading.Event()
        wait_c = threading.Event()
        now = time.monotonic()
        with self.engine.slot_cv:
            self.engine.arrivals.extend([now, now])
            self.engine.wait_lens.append([len(p1), now, True, p1, wait_c])
        try:
            with mock.patch.dict(os.environ, {
                "STRATA_COALESCE_SOLO_WAIT": "1",
                "STRATA_COALESCE_SHARED_PREFIX": "0",
            }), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                self.assertEqual(self.engine._coalesce(lead_c, p0, skip_wait=True), 0)
        finally:
            with self.engine.slot_cv:
                self.engine.wait_lens.clear()

    def test_cancel_during_solo_wait_and_coalesce_releases_ctl_and_slots(self):
        self._start_plain_co(slots=2)
        p = [65 + (i % 26) for i in range(400)]

        # 1) Cancel while waiting in solo-wait (slot_cv): sends nothing, leaks nothing.
        c1 = threading.Event()

        def cancel_c1():
            time.sleep(0.02)
            c1.set()
            with self.engine.slot_cv:
                self.engine.slot_cv.notify_all()

        t_c1 = threading.Thread(target=cancel_c1)
        t_c1.start()
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SOLO_WAIT": "1",
            "STRATA_COALESCE_SHARED_PREFIX": "0",
        }), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250):
            toks1 = [t for t in self.engine.generate_batched(p, 8, {}, c1) if t is not None]
        t_c1.join(5)
        self.assertEqual(toks1, [])
        sent1 = self.log.read_text().splitlines() if self.log.exists() else []
        self.assertEqual(sent1, [], f"cancelled solo-wait must send nothing; log={sent1}")
        self.assertTrue(self.engine.ctl.acquire(blocking=False), "ctl leaked after solo-wait cancel")
        self.engine.ctl.release()
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine._tokenizing_reqs, 0)

        # 2) Cancel while waiting in _coalesce() for a slow tokenizing sibling: sends nothing, leaks nothing.
        slow_sib = threading.Event()
        self.engine.begin_tokenizing(slow_sib)
        c2 = threading.Event()

        def cancel_c2():
            time.sleep(0.02)
            c2.set()
            with self.engine.slot_cv:
                self.engine.slot_cv.notify_all()

        t_c2 = threading.Thread(target=cancel_c2)
        t_c2.start()
        try:
            with mock.patch.dict(os.environ, {
                "STRATA_COALESCE_SOLO_WAIT": "1",
                "STRATA_COALESCE_SHARED_PREFIX": "0",
            }), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                toks2 = [t for t in self.engine.generate_batched(p, 8, {}, c2) if t is not None]
        finally:
            t_c2.join(5)
            self.engine.end_tokenizing(slow_sib)
        self.assertEqual(toks2, [])
        sent2 = self.log.read_text().splitlines() if self.log.exists() else []
        self.assertEqual(sent2, [], f"cancelled _coalesce wait must send nothing; log={sent2}")
        self.assertTrue(self.engine.ctl.acquire(blocking=False), "ctl leaked after _coalesce cancel")
        self.engine.ctl.release()
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine._tokenizing_reqs, 0)

        # 3) Sibling error during tokenization wakes leader immediately (does not hit 150ms cap).
        bad_sib = threading.Event()
        lead_c3 = threading.Event()
        bgen_delays = []
        orig_send_gen = self.engine._send_gen

        def spy_bgen(cmd, *a, **kw):
            if cmd == "BGEN":
                bgen_delays.append(time.monotonic() - t0)
            return orig_send_gen(cmd, *a, **kw)

        def fail_sib():
            try:
                with self.engine.track_tokenizing(bad_sib):
                    time.sleep(0.015)
                    raise ValueError("simulated prepare error")
            except ValueError:
                pass

        t_sib = threading.Thread(target=fail_sib)
        t_sib.start()
        deadline = time.monotonic() + 2.0
        while self.engine._tokenizing_reqs == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(self.engine._tokenizing_reqs, 1)

        t0 = time.monotonic()
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SOLO_WAIT": "1",
            "STRATA_COALESCE_SHARED_PREFIX": "0",
        }), \
             mock.patch.object(self.engine, "_send_gen", side_effect=spy_bgen), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            toks3 = [t for t in self.engine.generate_batched(p, 4, {}, lead_c3) if t is not None]
        t_sib.join(5)
        self.assertTrue(toks3)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        self.assertTrue(bgen_delays and bgen_delays[0] < 0.08,
                        f"sibling error must wake leader immediately; got {bgen_delays}")

    def test_coalesce_skips_wait_when_no_slot_or_decode_room_available(self):
        self._start_plain_co(slots=2)
        p = [65 + (i % 26) for i in range(400)]
        lead_c = threading.Event()
        sib_c = threading.Event()
        self.engine.begin_tokenizing(sib_c)
        try:
            # 1) Under --batch 2 with both slots busy (decode_room == 0) and a 3rd request actively
            #    tokenizing, _coalesce() must return 0 immediately (< 30 ms) without stalling self.ctl
            #    for 150 ms or COALESCE_WAIT_MS.
            with self.engine.slot_cv:
                self.engine.slot_busy[0] = True
                self.engine.slot_busy[1] = True
                self.engine.active_decode_slots.update({0, 1})
            with mock.patch.dict(os.environ, {
                "STRATA_COALESCE_SOLO_WAIT": "1",
                "STRATA_COALESCE_SHARED_PREFIX": "0",
            }), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 80):
                t0 = time.monotonic()
                picked = self.engine._coalesce(lead_c, p, skip_wait=False)
                dt = time.monotonic() - t0
            self.assertEqual(picked, 0)
            self.assertLess(dt, 0.030, f"_coalesce() must not stall when no follower slot is free; took {dt*1000:.1f} ms")

            # 2) If room drops to 0 mid-wait while holding ctl, _coalesce() breaks out immediately and returns 0.
            with self.engine.slot_cv:
                self.engine.slot_busy[0] = True
                self.engine.slot_busy[1] = False
                self.engine.active_decode_slots.clear()
                self.engine.active_decode_slots.add(0)

            def exhaust_room():
                time.sleep(0.015)
                with self.engine.slot_cv:
                    self.engine.slot_busy[1] = True
                    self.engine.active_decode_slots.add(1)
                    self.engine.slot_cv.notify_all()

            t_ex = threading.Thread(target=exhaust_room)
            t_ex.start()
            with mock.patch.dict(os.environ, {
                "STRATA_COALESCE_SOLO_WAIT": "1",
                "STRATA_COALESCE_SHARED_PREFIX": "0",
            }), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 80):
                t1 = time.monotonic()
                picked2 = self.engine._coalesce(lead_c, p, skip_wait=False)
                dt2 = time.monotonic() - t1
            t_ex.join(5)
            self.assertEqual(picked2, 0)
            self.assertLess(dt2, 0.075, f"_coalesce() must abort wait once room drops to 0; took {dt2*1000:.1f} ms")
        finally:
            self.engine.end_tokenizing(sib_c)
            with self.engine.slot_cv:
                self.engine.slot_busy[0] = False
                self.engine.slot_busy[1] = False
                self.engine.active_decode_slots.clear()
                self.engine.slot_cv.notify_all()


if __name__ == "__main__":
    unittest.main()
