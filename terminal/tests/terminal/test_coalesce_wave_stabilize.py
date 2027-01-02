"""Unit and protocol tests for fast _lcp_len / _slot_agree and opt-in STRATA_COALESCE_WAVE_STABILIZE.

Verifies that:
- StrataEngine._lcp_len and _slot_agree match an element-by-element reference across boundary
  lengths, heterogeneous sequence types (list, tuple, array('i'), array('Q'), memoryview),
  non-int32 token values, and memoize per-slot results in `agreed`.
- Default-OFF (STRATA_COALESCE_WAVE_STABILIZE unset/0/false): keeps in-flight tokenization wait
  at 0.150 s and BCOK priority / co_wait TTL at 0.25 s.
- Opt-in ON (STRATA_COALESCE_WAVE_STABILIZE=1/true/on/yes): raises tokenization wait cap to
  0.400 s (still waking immediately on tokenizing completion or cancel) and raises BCOK priority
  TTL to 1.0 s in both _co_ok_state_locked and generate_batched (co_wait=1), while still expiring
  stalled clients cleanly and honoring explicit instance CO_OK_PRIORITY_TTL_S overrides.
"""
from __future__ import annotations

import array
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[2]
if str(TERM_DIR) not in sys.path:
    sys.path.insert(0, str(TERM_DIR))

from serve import server
from serve.server import StrataEngine
from serve.test_parallel import FakeEngineCase


def _ref_lcp(a, b) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


class LcpAndSlotAgreeTests(unittest.TestCase):
    def test_lcp_len_equivalence_across_boundaries_and_types(self):
        # Empty, single-element, boundary lengths around 256-step / exponential stepping, differing lengths.
        boundary_lengths = (0, 1, 2, 127, 128, 255, 256, 257, 511, 512, 768, 769, 16392)
        for length in boundary_lengths:
            base = list(range(length))
            self.assertEqual(StrataEngine._lcp_len(base, list(base)), length)
            self.assertEqual(StrataEngine._lcp_len(base, base + [999999]), length)
            self.assertEqual(StrataEngine._lcp_len(base + [999999], base), length)
            if length > 0:
                positions = sorted({
                    p for p in (0, 1, 2, 127, 128, 254, 255, 256, 257, 511, 512, 767, 768, 8192, length - 1)
                    if p < length
                })
                for pos in positions:
                    other = list(base)
                    other[pos] = -1
                    want = _ref_lcp(base, other)
                    self.assertEqual(want, pos)
                    self.assertEqual(StrataEngine._lcp_len(base, other), want, f"len={length} pos={pos}")

        # Heterogeneous sequence types and matching / mismatched buffer formats.
        a_list = list(range(1000))
        b_list = list(range(1000))
        b_list[600] = 999999
        a_tuple = tuple(a_list)
        b_tuple = tuple(b_list)
        a_arr_i = array.array("i", a_list)
        b_arr_i = array.array("i", b_list)
        a_arr_q = array.array("Q", a_list)
        b_arr_q = array.array("Q", b_list)
        a_mv_i = memoryview(a_arr_i)
        b_mv_i = memoryview(b_arr_i)
        a_mv_q = memoryview(a_arr_q)
        b_mv_q = memoryview(b_arr_q)

        pairs = [
            (a_list, b_list),
            (a_tuple, b_tuple),
            (a_list, b_tuple),
            (a_tuple, b_list),
            (a_arr_i, b_arr_i),
            (a_arr_q, b_arr_q),
            (a_mv_i, b_mv_i),
            (a_mv_q, b_mv_q),
            (a_mv_i[100:], b_mv_i[100:]),
            (a_mv_q[100:], b_mv_q[100:]),
            (a_list, b_arr_i),
            (a_arr_i, b_arr_q),
            (a_mv_i, b_list),
            (a_mv_i, b_mv_q),
        ]
        for x, y in pairs:
            self.assertEqual(
                StrataEngine._lcp_len(x, y),
                _ref_lcp(x, y),
                f"mismatch for types ({type(x).__name__}, {type(y).__name__})",
            )

        # Non-int32 token values must not trigger OverflowError on lists, tuples, or uint64 arrays.
        big_a = [2**31 + i for i in range(400)]
        big_b = list(big_a)
        big_b[257] = 2**40
        self.assertEqual(StrataEngine._lcp_len(big_a, big_b), 257)
        self.assertEqual(StrataEngine._lcp_len(tuple(big_a), tuple(big_b)), 257)
        self.assertEqual(
            StrataEngine._lcp_len(array.array("Q", big_a), array.array("Q", big_b)),
            257,
        )
        neg_a = [-2**31 - 5] * 300
        neg_b = list(neg_a)
        neg_b[256] = 0
        self.assertEqual(StrataEngine._lcp_len(neg_a, neg_b), 256)

    def test_slot_agree_equivalence_and_memoization(self):
        eng = StrataEngine.__new__(StrataEngine)
        prompt = list(range(16392))
        eng.slot_held = [
            [],
            [0],
            [999],
            list(range(255)),
            list(range(256)),
            list(range(256)) + [999],
            list(range(257)) + [999],
            list(range(16392)),
            list(range(16391)) + [999],
            list(range(20000)),
        ]
        eng.batch = len(eng.slot_held)

        agreed: dict[int, int] = {}
        for b, h in enumerate(eng.slot_held):
            got = eng._slot_agree(b, prompt, agreed)
            want = _ref_lcp(h, prompt)
            self.assertEqual(got, want, f"slot {b}: got {got}, want {want}")
            self.assertEqual(agreed[b], want)

        # Memoization: second call for the same slot returns cached result without calling _lcp_len again.
        eng.slot_held[7] = []
        with mock.patch.object(StrataEngine, "_lcp_len", side_effect=AssertionError("should use cached agreed")):
            self.assertEqual(eng._slot_agree(7, prompt, agreed), 16392)

    def test_slot_agree_16x16_at_16k_performance_sanity(self):
        eng = StrataEngine.__new__(StrataEngine)
        prefix = list(range(16384))
        eng.slot_held = [prefix[:16300] + [100000 + b] * 84 for b in range(16)]
        eng.batch = 16
        prompts = [prefix[:16300] + [200000 + p] * 84 for p in range(16)]

        t0 = time.perf_counter()
        results = []
        for p in prompts:
            agreed: dict[int, int] = {}
            for b in range(16):
                results.append(eng._slot_agree(b, p, agreed))
        dt = time.perf_counter() - t0

        self.assertTrue(all(r == 16300 for r in results))
        self.assertLess(dt, 1.0, f"16x16 _slot_agree at 16K tokens took {dt*1000:.1f} ms (expected well under 1000 ms)")


class CoalesceWaveStabilizeUnitTests(unittest.TestCase):
    @staticmethod
    def _make_fake_eng(*, co_wave: int = 1, slots: int = 4):
        e = SimpleNamespace(
            batch=slots,
            waiting=0,
            wait_lens=[],
            arrivals=[],
            ctl_epoch=0,
            starting=False,
            live=True,
            gen=1,
            info={
                "co_wave": co_wave,
                "co_read": 1,
                "batch_slots": slots,
                "radix_prefix": 1,
                "shared_prefix_mib": 64,
            },
            slot_busy=[False] * slots,
            slot_claims=set(),
            slot_co_ok=set(),
            slot_co_ok_ts={},
            slot_live=[None] * slots,
            slot_active_prompt=[[] for _ in range(slots)],
            active_decode_slots=set(),
            slot_paused=set(),
            slot_cv=threading.Condition(),
            ctl=threading.Lock(),
            _tokenizing={},
        )
        e._coalesce_shared_prefix_enabled = lambda: StrataEngine._coalesce_shared_prefix_enabled(e)
        return e

    def test_toggle_default_off_and_opt_in_values(self):
        eng = StrataEngine.__new__(StrataEngine)
        for off_val in (None, "", "   ", "0", "false", "FALSE", "off", "no", "2"):
            with mock.patch.dict(os.environ, {}, clear=False):
                if off_val is None:
                    os.environ.pop("STRATA_COALESCE_WAVE_STABILIZE", None)
                else:
                    os.environ["STRATA_COALESCE_WAVE_STABILIZE"] = off_val
                self.assertFalse(StrataEngine._coalesce_wave_stabilize_enabled(), f"expected OFF for {off_val!r}")
                self.assertEqual(StrataEngine._co_ok_priority_ttl_for(eng), 0.25)

        for on_val in ("1", "true", "on", "yes", "TRUE", "  Yes  "):
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_STABILIZE": on_val}, clear=False):
                self.assertTrue(StrataEngine._coalesce_wave_stabilize_enabled(), f"expected ON for {on_val!r}")
                self.assertEqual(StrataEngine._co_ok_priority_ttl_for(eng), 1.0)

    def test_ttl_helper_honors_instance_and_class_overrides(self):
        real_eng = StrataEngine.__new__(StrataEngine)
        fake_eng = self._make_fake_eng()

        # Without instance override, ON raises TTL to 1.0 for both real instances and SimpleNamespace doubles.
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_STABILIZE": "1"}, clear=False):
            self.assertEqual(StrataEngine._co_ok_priority_ttl_for(real_eng), 1.0)
            self.assertEqual(StrataEngine._co_ok_priority_ttl_for(fake_eng), 1.0)

            # Instance override takes precedence even when STRATA_COALESCE_WAVE_STABILIZE=1.
            real_eng.CO_OK_PRIORITY_TTL_S = 0.06
            fake_eng.CO_OK_PRIORITY_TTL_S = 0.06
            self.assertEqual(StrataEngine._co_ok_priority_ttl_for(real_eng), 0.06)
            self.assertEqual(StrataEngine._co_ok_priority_ttl_for(fake_eng), 0.06)

        # Default OFF honors instance override and class override.
        del real_eng.CO_OK_PRIORITY_TTL_S
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_WAVE_STABILIZE", None)
            self.assertEqual(StrataEngine._co_ok_priority_ttl_for(fake_eng), 0.06)
            with mock.patch.object(StrataEngine, "CO_OK_PRIORITY_TTL_S", 0.12):
                self.assertEqual(StrataEngine._co_ok_priority_ttl_for(real_eng), 0.12)

    def test_co_ok_state_locked_ttl_off_on_override_and_stale_cleanup(self):
        e = self._make_fake_eng()
        e.slot_busy[0] = True
        e.slot_busy[1] = True
        e.slot_co_ok.add(1)
        e.slot_co_ok_ts[1] = 100.0

        follower = threading.Event()
        follower._strata_preslot = 1
        other = threading.Event()

        now = [100.0]

        def fake_monotonic():
            return now[0]

        env_base = {"STRATA_COALESCE_WAVE_SIZE": "2", "STRATA_COALESCE_SHARED_PREFIX": "1"}

        # 1) Default-OFF: active at +0.20 s, expired at +0.26 s.
        with mock.patch.dict(os.environ, env_base, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=fake_monotonic):
            os.environ.pop("STRATA_COALESCE_WAVE_STABILIZE", None)
            now[0] = 100.20
            with e.slot_cv:
                must_yield, is_mine, rem = StrataEngine._co_ok_state_locked(e, other)
                self.assertTrue(must_yield)
                self.assertFalse(is_mine)
                self.assertAlmostEqual(rem, 0.05, places=6)
                self.assertEqual(StrataEngine._co_ok_state_locked(e, follower), (False, True, None))

            now[0] = 100.26
            with e.slot_cv:
                self.assertEqual(StrataEngine._co_ok_state_locked(e, other), (False, False, None))

        # 2) Opt-in ON: still active at +0.50 s, expires cleanly at +1.01 s.
        with mock.patch.dict(os.environ, {**env_base, "STRATA_COALESCE_WAVE_STABILIZE": "1"}, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=fake_monotonic):
            now[0] = 100.50
            with e.slot_cv:
                must_yield, is_mine, rem = StrataEngine._co_ok_state_locked(e, other)
                self.assertTrue(must_yield)
                self.assertFalse(is_mine)
                self.assertAlmostEqual(rem, 0.50, places=6)
                self.assertEqual(StrataEngine._co_ok_state_locked(e, follower), (False, True, None))

            now[0] = 101.01
            with e.slot_cv:
                self.assertEqual(StrataEngine._co_ok_state_locked(e, other), (False, False, None))

            # 3) Explicit instance override is honored even when STRATA_COALESCE_WAVE_STABILIZE=1.
            e.CO_OK_PRIORITY_TTL_S = 0.06
            try:
                now[0] = 100.04
                with e.slot_cv:
                    must_yield, is_mine, rem = StrataEngine._co_ok_state_locked(e, other)
                    self.assertTrue(must_yield)
                    self.assertFalse(is_mine)
                    self.assertAlmostEqual(rem, 0.02, places=6)
                now[0] = 100.07
                with e.slot_cv:
                    self.assertEqual(StrataEngine._co_ok_state_locked(e, other), (False, False, None))
            finally:
                del e.CO_OK_PRIORITY_TTL_S

            # 4) Stale slot_co_ok cleanup when slot_busy[1] becomes False.
            now[0] = 100.10
            e.slot_busy[1] = False
            with e.slot_cv:
                self.assertEqual(StrataEngine._co_ok_state_locked(e, other), (False, False, None))
            self.assertEqual(e.slot_co_ok, set())
            self.assertEqual(e.slot_co_ok_ts, {})

    def test_coalesce_tok_wait_cap_default_off_vs_opt_in_on_early_exit_and_cancel(self):
        """Deterministic synthetic-clock test for _coalesce() in-flight tokenization wait (0.150 s vs 0.400 s)."""
        shared_prefix = [100 + (i % 50) for i in range(1200)]
        lead_prompt = shared_prefix + [1, 2, 3, 4]
        follower_prompt = shared_prefix + [5, 6, 7, 8]

        class _FakeCond:
            def __init__(self, on_wait):
                self._on_wait = on_wait
                self.timeouts: list[float] = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def wait(self, timeout=None):
                self.timeouts.append(timeout)
                self._on_wait(timeout)

            def notify_all(self):
                pass

        def make_eng(on_wait):
            eng = StrataEngine.__new__(StrataEngine)
            eng.batch = 4
            eng.gen = 1
            eng.info = {"co_read": 1, "co_wave": 1, "batch_slots": 4, "radix_prefix": 1, "shared_prefix_mib": 64}
            eng.slot_busy = [True, False, False, False]
            eng.slot_claims = {0}
            eng.slot_held = [[] for _ in range(4)]
            eng.slot_active_prompt = [[] for _ in range(4)]
            eng.slot_live = [None] * 4
            eng.slot_order = [0, 1, 2, 3]
            eng.slot_group = [0] * 4
            eng.slot_used = [0] * 4
            eng.slot_co_ok = set()
            eng.slot_co_ok_ts = {}
            eng.active_decode_slots = {0}
            eng.wait_lens = []
            eng.arrivals = []
            eng._tokenizing = {}
            eng._tokenizing_reqs = 0
            eng.slot_cv = _FakeCond(on_wait)
            eng.sent_bcos = []
            eng._send_bco = lambda slot, prompt, payload_bytes=None: eng.sent_bcos.append(("BCO", slot))
            return eng

        # 1) Default-OFF: cap is 0.150 s; sibling finishing at 0.220 s is missed.
        clock = [1000.0]
        lead_c = threading.Event()
        sib_c = threading.Event()

        def on_wait_off(timeout):
            clock[0] += 0.080

        eng_off = make_eng(on_wait_off)
        eng_off.begin_tokenizing(sib_c, prefix_sig=None, est_tokens=len(follower_prompt))
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            os.environ.pop("STRATA_COALESCE_WAVE_STABILIZE", None)
            picked = eng_off._coalesce(lead_c, lead_prompt, skip_wait=True)
        self.assertEqual(picked, 0)
        self.assertEqual(len(eng_off.slot_cv.timeouts), 2)
        self.assertAlmostEqual(eng_off.slot_cv.timeouts[0], 0.150, places=6)
        self.assertAlmostEqual(eng_off.slot_cv.timeouts[1], 0.070, places=6)

        # 2) Opt-in ON: cap is 0.400 s; sibling arriving at +0.250 s (> 0.150 s) is captured in same wave.
        clock = [2000.0]
        lead_c2 = threading.Event()
        sib_c2 = threading.Event()

        def on_wait_on_capture(timeout):
            clock[0] += 0.125
            if clock[0] >= 2000.250:
                eng_on.end_tokenizing(sib_c2)
                eng_on.wait_lens.append([len(follower_prompt), clock[0], True, follower_prompt, sib_c2])

        eng_on = make_eng(on_wait_on_capture)
        eng_on.begin_tokenizing(sib_c2, prefix_sig=None, est_tokens=len(follower_prompt))
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WAVE_STABILIZE": "1",
        }, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            picked2 = eng_on._coalesce(lead_c2, lead_prompt, skip_wait=True)
        self.assertEqual(picked2, 1)
        self.assertEqual(len(eng_on.slot_cv.timeouts), 2)
        self.assertAlmostEqual(eng_on.slot_cv.timeouts[0], 0.400, places=6)
        self.assertAlmostEqual(eng_on.slot_cv.timeouts[1], 0.275, places=6)
        self.assertEqual(eng_on.sent_bcos, [("BCO", 1)])
        self.assertEqual(getattr(sib_c2, "_strata_preslot", None), 1)

        # 3) Opt-in ON: immediate early exit when tokenizing finishes at +0.040 s (does not sleep to 0.400 s).
        clock = [3000.0]
        lead_c3 = threading.Event()
        sib_c3 = threading.Event()

        def on_wait_early(timeout):
            clock[0] += 0.040
            eng_early.end_tokenizing(sib_c3)

        eng_early = make_eng(on_wait_early)
        eng_early.begin_tokenizing(sib_c3, prefix_sig=None, est_tokens=len(follower_prompt))
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WAVE_STABILIZE": "1",
        }, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            picked3 = eng_early._coalesce(lead_c3, lead_prompt, skip_wait=True)
        self.assertEqual(picked3, 0)
        self.assertEqual(len(eng_early.slot_cv.timeouts), 1)
        self.assertAlmostEqual(eng_early.slot_cv.timeouts[0], 0.400, places=6)
        self.assertAlmostEqual(clock[0], 3000.040, places=6)

        # 4) Opt-in ON: cancellation during TOKWAIT aborts immediately without emitting BCO.
        clock = [4000.0]
        lead_c4 = threading.Event()
        sib_c4 = threading.Event()

        def on_wait_cancel(timeout):
            clock[0] += 0.050
            lead_c4.set()

        eng_cancel = make_eng(on_wait_cancel)
        eng_cancel.begin_tokenizing(sib_c4, prefix_sig=None, est_tokens=len(follower_prompt))
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WAVE_STABILIZE": "1",
        }, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            picked4 = eng_cancel._coalesce(lead_c4, lead_prompt, skip_wait=True)
        self.assertEqual(picked4, 0)
        self.assertEqual(len(eng_cancel.slot_cv.timeouts), 1)
        self.assertEqual(eng_cancel.sent_bcos, [])

        # 5) Opt-in ON: stalled sibling still expires cleanly at 0.400 s.
        clock = [5000.0]
        lead_c5 = threading.Event()
        sib_c5 = threading.Event()

        def on_wait_stall(timeout):
            clock[0] += 0.150

        eng_stall = make_eng(on_wait_stall)
        eng_stall.begin_tokenizing(sib_c5, prefix_sig=None, est_tokens=len(follower_prompt))
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WAVE_STABILIZE": "1",
        }, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            picked5 = eng_stall._coalesce(lead_c5, lead_prompt, skip_wait=True)
        self.assertEqual(picked5, 0)
        self.assertEqual(len(eng_stall.slot_cv.timeouts), 3)
        self.assertAlmostEqual(eng_stall.slot_cv.timeouts[0], 0.400, places=6)
        self.assertAlmostEqual(eng_stall.slot_cv.timeouts[1], 0.250, places=6)
        self.assertAlmostEqual(eng_stall.slot_cv.timeouts[2], 0.100, places=6)

        # 6) Engine INFO auto (`coalesce_wave_stabilize_auto=1`) with unset env raises tok_wait_s to 0.400 s,
        #    and explicit STRATA_COALESCE_WAVE_STABILIZE=0 rolls back to 0.150 s.
        clock = [6000.0]
        lead_c6 = threading.Event()
        sib_c6 = threading.Event()

        def on_wait_auto(timeout):
            clock[0] += 0.125
            if clock[0] >= 6000.250:
                eng_auto.end_tokenizing(sib_c6)
                eng_auto.wait_lens.append([len(follower_prompt), clock[0], True, follower_prompt, sib_c6])

        eng_auto = make_eng(on_wait_auto)
        eng_auto.info["coalesce_wave_stabilize_auto"] = 1
        eng_auto.begin_tokenizing(sib_c6, prefix_sig=None, est_tokens=len(follower_prompt))
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            os.environ.pop("STRATA_COALESCE_WAVE_STABILIZE", None)
            picked6 = eng_auto._coalesce(lead_c6, lead_prompt, skip_wait=True)
        self.assertEqual(picked6, 1)
        self.assertAlmostEqual(eng_auto.slot_cv.timeouts[0], 0.400, places=6)
        self.assertEqual(eng_auto.sent_bcos, [("BCO", 1)])

        clock = [7000.0]
        lead_c7 = threading.Event()
        sib_c7 = threading.Event()

        def on_wait_env0(timeout):
            clock[0] += 0.080

        eng_env0 = make_eng(on_wait_env0)
        eng_env0.info["coalesce_wave_stabilize_auto"] = 1
        eng_env0.begin_tokenizing(sib_c7, prefix_sig=None, est_tokens=len(follower_prompt))
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WAVE_STABILIZE": "0",
        }, clear=False), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            picked7 = eng_env0._coalesce(lead_c7, lead_prompt, skip_wait=True)
        self.assertEqual(picked7, 0)
        self.assertAlmostEqual(eng_env0.slot_cv.timeouts[0], 0.150, places=6)

    def test_info_auto_wave_stabilize_helper_multi_engine_and_restart_fresh_keys(self):
        from serve.server_parts.coalesce_auto import (
            RESTART_FRESH_COALESCE_INFO_KEYS,
            coalesce_wave_stabilize_allowed,
        )

        self.assertIn("coalesce_wave_stabilize_auto", RESTART_FRESH_COALESCE_INFO_KEYS)
        self.assertTrue(RESTART_FRESH_COALESCE_INFO_KEYS.issubset(StrataEngine._RESTART_FRESH_INFO_KEYS))

        e_auto = self._make_fake_eng()
        e_auto.info["coalesce_wave_stabilize_auto"] = 1
        e_auto_str = self._make_fake_eng()
        e_auto_str.info["coalesce_wave_stabilize_auto"] = "1"
        e_base = self._make_fake_eng()

        # Direct helper checks: unset/empty defers to INFO, explicit env overrides, MultiEngine fails closed.
        self.assertFalse(coalesce_wave_stabilize_allowed(None, None))
        self.assertFalse(coalesce_wave_stabilize_allowed(e_base, None))
        self.assertTrue(coalesce_wave_stabilize_allowed(e_auto, None))
        self.assertTrue(coalesce_wave_stabilize_allowed(e_auto, "  "))
        self.assertTrue(coalesce_wave_stabilize_allowed(e_auto_str, ""))
        self.assertFalse(coalesce_wave_stabilize_allowed(e_auto, "0"))
        self.assertFalse(coalesce_wave_stabilize_allowed(e_auto, "false"))
        self.assertTrue(coalesce_wave_stabilize_allowed(e_base, "1"))
        self.assertTrue(coalesce_wave_stabilize_allowed(None, "yes"))
        self.assertTrue(coalesce_wave_stabilize_allowed(SimpleNamespace(decode=e_auto), None))
        self.assertFalse(coalesce_wave_stabilize_allowed(SimpleNamespace(decode=e_base), None))
        self.assertTrue(coalesce_wave_stabilize_allowed(SimpleNamespace(engines=[e_auto, e_auto_str]), None))
        self.assertFalse(coalesce_wave_stabilize_allowed(SimpleNamespace(engines=[e_auto, e_base]), None))
        self.assertFalse(coalesce_wave_stabilize_allowed(SimpleNamespace(engines=[e_auto, None]), None))

        # StrataEngine staticmethod + TTL helper honor INFO auto and env=0 override.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_WAVE_STABILIZE", None)
            self.assertFalse(StrataEngine._coalesce_wave_stabilize_enabled())
            self.assertFalse(StrataEngine._coalesce_wave_stabilize_enabled(e_base))
            self.assertTrue(StrataEngine._coalesce_wave_stabilize_enabled(e_auto))
            self.assertEqual(StrataEngine._co_ok_priority_ttl_for(e_base), 0.25)
            self.assertEqual(StrataEngine._co_ok_priority_ttl_for(e_auto), 1.0)
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_STABILIZE": "0"}, clear=False):
            self.assertFalse(StrataEngine._coalesce_wave_stabilize_enabled(e_auto))
            self.assertEqual(StrataEngine._co_ok_priority_ttl_for(e_auto), 0.25)


class CoalesceWaveStabilizeProtocolTests(FakeEngineCase):
    def test_generate_batched_co_wait_honors_stabilize_ttl_and_instance_override(self):
        """generate_batched() uses the same effective BCOK TTL for co_wait=1 as _co_ok_state_locked()."""
        self.start(
            slots=4,
            more=("--co-read", "--radix-prefix", "--shared-prefix-mib", "64", "--ctx", "65536", "--bintok"),
        )
        self.engine.info["co_wave"] = 1
        prompt = [65 + (i % 26) for i in range(1300)]

        def run_with_sibling_age(age_s: float, *, stabilize: str | None, override_ttl: float | None = None) -> str:
            sent_bgens: list[tuple[int, str]] = []
            orig_send_gen = self.engine._send_gen

            def spy_send_gen(cmd, max_new, opts, p, embeddings=None, slot=None, payload_bytes=None):
                if cmd == "BGEN":
                    sent_bgens.append((slot, opts))
                return orig_send_gen(cmd, max_new, opts, p, embeddings=embeddings, slot=slot, payload_bytes=payload_bytes)

            now = time.monotonic()
            follower_cancel = threading.Event()
            follower_cancel._strata_preslot = 1
            follower_cancel._strata_preslot_gen = self.engine.gen

            with self.engine.slot_cv:
                # Reserve slot 1 as a BCOK-confirmed follower and slot 2 as a sibling BCOK follower of age `age_s`.
                self.engine.slot_busy[1] = True
                self.engine.slot_claims.add(1)
                self.engine.active_decode_slots.add(1)
                self.engine.slot_co_ok.add(1)
                self.engine.slot_co_ok_ts[1] = now

                self.engine.slot_busy[2] = True
                self.engine.slot_claims.add(2)
                self.engine.active_decode_slots.add(2)
                self.engine.slot_co_ok.add(2)
                self.engine.slot_co_ok_ts[2] = now - age_s

            env = {"STRATA_COALESCE_SHARED_PREFIX": "1", "STRATA_COALESCE_WAVE_SIZE": "4"}
            if override_ttl is not None:
                self.engine.CO_OK_PRIORITY_TTL_S = override_ttl
            try:
                with mock.patch.dict(os.environ, env, clear=False), \
                     mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                    if stabilize is None:
                        os.environ.pop("STRATA_COALESCE_WAVE_STABILIZE", None)
                    else:
                        os.environ["STRATA_COALESCE_WAVE_STABILIZE"] = stabilize
                    out = [t for t in self.engine.generate_batched(prompt, 4, {}, follower_cancel) if t is not None]
                self.assertTrue(out)
                self.assertEqual(len(sent_bgens), 1)
                self.assertEqual(sent_bgens[0][0], 1)
                return sent_bgens[0][1]
            finally:
                if override_ttl is not None and "CO_OK_PRIORITY_TTL_S" in self.engine.__dict__:
                    del self.engine.CO_OK_PRIORITY_TTL_S
                with self.engine.slot_cv:
                    self.engine.slot_busy[2] = False
                    self.engine.slot_claims.discard(2)
                    self.engine.active_decode_slots.discard(2)
                    self.engine.slot_co_ok.discard(2)
                    self.engine.slot_co_ok_ts.pop(2, None)
                    self.engine.slot_cv.notify_all()

        # 1) Default-OFF: sibling aged 0.50 s (> 0.25 s) is expired -> no co_wait=1.
        opts_off = run_with_sibling_age(0.50, stabilize=None)
        self.assertNotIn("co_wait=1", opts_off)

        # 2) Opt-in ON: sibling aged 0.50 s (< 1.0 s) is still fresh -> emits co_wait=1.
        opts_on = run_with_sibling_age(0.50, stabilize="1")
        self.assertIn("co_wait=1", opts_on)

        # 3) Opt-in ON: sibling aged 1.05 s (> 1.0 s) expires cleanly -> no co_wait=1.
        opts_expired = run_with_sibling_age(1.05, stabilize="1")
        self.assertNotIn("co_wait=1", opts_expired)

        # 4) Opt-in ON with instance override CO_OK_PRIORITY_TTL_S=0.20: sibling aged 0.50 s is expired -> no co_wait=1.
        opts_override = run_with_sibling_age(0.50, stabilize="1", override_ttl=0.20)
        self.assertNotIn("co_wait=1", opts_override)

        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())


if __name__ == "__main__":
    unittest.main()
