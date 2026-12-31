"""Unit and protocol tests for opt-in STRATA_COALESCE_WAIT_WAKE and lossless _lcp_chars memoization/pruning.

Verifies that:
- STRATA_COALESCE_WAIT_WAKE defaults OFF (byte-identical baseline time.sleep path, zero extra slot_cv.wait() calls)
  and turns ON only for 1/true/on/yes.
- When ON, _coalesce() replaces blocking time.sleep in both the 10 ms initial burst probe and the main burst
  gather window with interruptible slot_cv.wait():
  * wakes immediately when compatible followers fill the wave (both via wait_lens + notify_all and _take_control()),
  * wakes early in the 10 ms initial probe when recent >= co_min_reqs,
  * preserves the full gather timeout under partial bursts even with spurious wakeups,
  * exits promptly on leader cancel.set() even without slot_cv.notify_all(),
  * yields immediately when a background leader observes a foreground waiter (including on SimpleNamespace doubles),
  * ignores incompatible-priority and cancelled (rq.is_set()) waiters so they never trigger premature wakeup.
- End-to-end FakeEngineCase protocol test confirms a staggered 4-request shared-prefix burst wakes early,
  coalesces into 1 BCO wave, completes well below COALESCE_WAIT_MS, and leaks no slot claims or decode permits.
- _lcp_chars identity fast-path and _try_shared_prefix_encode() per-call memoization + PromptEncoder pruning
  deduplicate shared str comparisons, skip dominated/short entries with zero _lcp_chars calls, and remain
  100% equivalent to the unpruned reference across boundary conditions.
"""
from __future__ import annotations

import bisect
import collections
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

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    MockEngine,
    PRIORITY_BACKGROUND,
    PRIORITY_FOREGROUND,
    Service,
    StrataEngine,
)
from serve.test_parallel import FakeEngineCase, _make_mini_bpe_tokenizer  # noqa: E402


def _make_engine(n: int = 4, *, co_read: int = 1, radix_prefix: int = 1, shared_prefix_mib: int = 64) -> StrataEngine:
    """Create a headless StrataEngine with full coalesce state (no subprocess)."""
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = n
    e.slot_order = list(range(n))
    e.slot_groups = 1
    e.slot_group = [0] * n
    e.slot_gs = 0
    e.slot_busy = [False] * n
    e.slot_held = [[] for _ in range(n)]
    e._slot_held_epoch = [-1] * n
    e.slot_used = [0.0] * n
    e.slot_live = [None] * n
    e.slot_active_prompt = [[] for _ in range(n)]
    e.slot_claims = set()
    e.slot_releasing = set()
    e.active_decode_slots = set()
    e.slot_co_ok = set()
    e.slot_co_ok_ts = {}
    e._orphan_seen = {}
    e.slot_cv = threading.Condition()
    e.waiting = 0
    e.admitting = 0
    e.wait_lens = []
    e.ctl_epoch = 0
    e.arrivals = collections.deque(maxlen=max(64, n + 4))
    e.ctl = threading.Lock()
    e.gen = 1
    e.ended = False
    e.info = {
        "batch_slots": n,
        "co_read": co_read,
        "radix_prefix": radix_prefix,
        "shared_prefix_mib": shared_prefix_mib,
    }
    e.alive = lambda: True
    return e


def _make_ns_engine(n: int = 4) -> SimpleNamespace:
    """Create a minimal SimpleNamespace test double for StrataEngine._coalesce()."""
    e = SimpleNamespace(
        batch=n,
        slot_order=list(range(n)),
        slot_groups=1,
        slot_group=[0] * n,
        slot_gs=0,
        slot_busy=[False] * n,
        slot_held=[[] for _ in range(n)],
        slot_used=[0.0] * n,
        slot_live=[None] * n,
        slot_active_prompt=[[] for _ in range(n)],
        slot_claims=set(),
        slot_releasing=set(),
        active_decode_slots=set(),
        slot_co_ok=set(),
        slot_co_ok_ts={},
        slot_cv=threading.Condition(),
        waiting=0,
        admitting=0,
        wait_lens=[],
        ctl_epoch=0,
        arrivals=collections.deque(maxlen=64),
        ctl=threading.Lock(),
        gen=1,
        info={"batch_slots": n, "co_read": 1, "radix_prefix": 0, "shared_prefix_mib": 0},
        _tokenizing={},
        _tokenizing_reqs=0,
    )
    e._co_n = lambda: StrataEngine._co_n(e)
    e._request_priority = StrataEngine._request_priority
    e._foreground_waiting = lambda: False
    e._bco_multi_wave_auto_enabled = lambda: False
    e._coalesce_warm_unread_enabled = lambda: False
    e._coalesce_tokens_limit = lambda: StrataEngine._coalesce_tokens_limit(e)
    e._coalesce_wait_ms = lambda: StrataEngine._coalesce_wait_ms(e)
    e._coalesce_min_reqs = lambda: StrataEngine._coalesce_min_reqs(e)
    e._coalesce_shared_prefix_enabled = lambda: False
    e._coalesce_solo_wait_enabled = lambda: False
    e._effective_max_active_decode = lambda: n
    e._lcp_len = StrataEngine._lcp_len
    e._lcp_len_seq = StrataEngine._lcp_len_seq
    e.pick_slot = lambda prompt: StrataEngine.pick_slot(e, prompt)
    e._slot_prefix = lambda b, prompt, agreed: StrataEngine._slot_prefix(e, b, prompt, agreed)
    e._slot_agree = lambda b, prompt, agreed: StrataEngine._slot_agree(e, b, prompt, agreed)
    e._claim_slot = lambda b, **kw: StrataEngine._claim_slot(e, b, **kw)
    e.sent_bcos = []
    e._send_bco = lambda slot, prompt, payload_bytes=None: e.sent_bcos.append((slot, len(prompt)))
    return e


def _prompt(seed: int, length: int = 200) -> list[int]:
    base = 1000 + seed * 1000
    return [base + (i % 500) for i in range(length)]


class _ClockCond:
    """Deterministic virtual-clock Condition double for unit-testing _coalesce() wait loops."""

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


class _SyncCV:
    """Real threading.Condition wrapper that signals a callback immediately before waiting."""

    def __init__(self, orig_cv, on_wait):
        self._orig = orig_cv
        self._on_wait = on_wait

    def __enter__(self):
        return self._orig.__enter__()

    def __exit__(self, *a):
        return self._orig.__exit__(*a)

    def wait(self, timeout=None):
        override = self._on_wait(timeout)
        return self._orig.wait(timeout=timeout if override is None else override)

    def notify_all(self):
        return self._orig.notify_all()


class CoalesceWaitWakeUnitTests(unittest.TestCase):
    _CLEAN_ENVS = (
        "STRATA_COALESCE_WAIT_WAKE",
        "STRATA_COALESCE_WARM_UNREAD",
        "STRATA_COALESCE_SHARED_PREFIX",
        "STRATA_COALESCE_SOLO_WAIT",
        "STRATA_COALESCE_WAVE_SIZE",
        "STRATA_COALESCE_TOKENS",
        "STRATA_COALESCE_MIN_REQS",
        "STRATA_COALESCE_WAIT_MS",
    )

    def _clean_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in self._CLEAN_ENVS}
        if extra:
            env.update(extra)
        return env

    def test_toggle_default_off_and_opt_in_values(self):
        for off_val in (None, "", "   ", "0", "false", "FALSE", "off", "OFF", "no", "NO", "2", "enabled"):
            extra = {} if off_val is None else {"STRATA_COALESCE_WAIT_WAKE": off_val}
            with mock.patch.dict(os.environ, self._clean_env(extra), clear=True):
                self.assertFalse(
                    StrataEngine._coalesce_wait_wake_enabled(),
                    f"expected OFF for {off_val!r}",
                )

        for on_val in ("1", "true", "TRUE", "on", "ON", "yes", " Yes "):
            with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": on_val}), clear=True):
                self.assertTrue(
                    StrataEngine._coalesce_wait_wake_enabled(),
                    f"expected ON for {on_val!r}",
                )

    def test_info_auto_wait_wake_wait_ms_and_restart_fresh_keys(self):
        from types import SimpleNamespace
        from serve.server_parts.coalesce_auto import RESTART_FRESH_COALESCE_INFO_KEYS

        self.assertTrue(RESTART_FRESH_COALESCE_INFO_KEYS.issubset(StrataEngine._RESTART_FRESH_INFO_KEYS))

        e_ultra = _make_engine(n=4, co_read=1)
        e_ultra.info["coalesce_wait_wake_auto"] = 1
        e_ultra.info["coalesce_wait_ms_auto"] = 60

        e_pro_muse = _make_engine(n=4, co_read=1)
        e_pro_muse.info["coalesce_shared_prefix_auto"] = 1
        e_pro_muse.info["coalesce_warm_unread_auto"] = 1

        e_base = _make_engine(n=4, co_read=1)

        with mock.patch.dict(os.environ, self._clean_env(), clear=True), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 25):
            # Direct StrataEngine, SplitEngine (.decode), and homogeneous MultiEngine (.engines)
            self.assertTrue(StrataEngine._coalesce_wait_wake_enabled(e_ultra))
            self.assertTrue(StrataEngine._coalesce_wait_wake_enabled(SimpleNamespace(decode=e_ultra)))
            self.assertTrue(StrataEngine._coalesce_wait_wake_enabled(SimpleNamespace(engines=[e_ultra, e_ultra])))
            self.assertFalse(StrataEngine._coalesce_wait_wake_enabled(SimpleNamespace(engines=[e_ultra, e_base])))
            self.assertEqual(e_ultra._coalesce_wait_ms(), 60)

            # Pro Muse (only coalesce_shared_prefix_auto + warm_unread_auto) and baseline stay 100% OFF / COALESCE_WAIT_MS
            self.assertFalse(StrataEngine._coalesce_wait_wake_enabled(e_pro_muse))
            self.assertEqual(e_pro_muse._coalesce_wait_ms(), 25)
            self.assertFalse(StrataEngine._coalesce_wait_wake_enabled(e_base))
            self.assertEqual(e_base._coalesce_wait_ms(), 25)
            self.assertFalse(StrataEngine._coalesce_wait_wake_enabled(None))

            # Single-slot (batch<=1) or non-co_read (co_read!=1) engines do not auto-promote coalesce_wait_ms_auto
            e_single = _make_engine(n=1, co_read=1)
            e_single.info["coalesce_wait_ms_auto"] = 60
            e_noco = _make_engine(n=4, co_read=0)
            e_noco.info["coalesce_wait_ms_auto"] = 60
            self.assertEqual(e_single._coalesce_wait_ms(), 25)
            self.assertEqual(e_noco._coalesce_wait_ms(), 25)

            # Explicit env=0 cleanly overrides engine INFO keys (atomic opt-out)
            with mock.patch.dict(
                os.environ,
                {"STRATA_COALESCE_WAIT_WAKE": "0", "STRATA_COALESCE_WAIT_MS": "0"},
                clear=False,
            ):
                self.assertFalse(StrataEngine._coalesce_wait_wake_enabled(e_ultra))
                self.assertEqual(e_ultra._coalesce_wait_ms(), 0)

            # Explicit STRATA_COALESCE_WAIT_MS=15 overrides coalesce_wait_ms_auto=60
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAIT_MS": "15"}, clear=False):
                self.assertEqual(e_ultra._coalesce_wait_ms(), 15)

            # String "1" / "60" values also accepted
            e_str = _make_engine(n=4, co_read=1)
            e_str.info["coalesce_wait_wake_auto"] = "1"
            e_str.info["coalesce_wait_ms_auto"] = "60"
            self.assertTrue(StrataEngine._coalesce_wait_wake_enabled(e_str))
            self.assertEqual(e_str._coalesce_wait_ms(), 60)

            # _coalesce() uses wait_wake from engine INFO without any env var set (uses slot_cv.wait, 0 time.sleep)
            e_ultra.slot_busy[0] = True
            e_ultra.slot_claims.add(0)
            e_ultra.active_decode_slots.add(0)
            now = time.monotonic()
            e_ultra.arrivals.extend([now, now, now])
            p0, p1, p2 = _prompt(0), _prompt(1), _prompt(2)
            e_ultra.wait_lens = [
                [len(p1), now, True, p1, threading.Event()],
                [len(p2), now, True, p2, threading.Event()],
            ]
            sent: list[int] = []
            e_ultra._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
            orig_cv = e_ultra.slot_cv
            waits = 0

            class _SpyCV:
                def __enter__(self):
                    return orig_cv.__enter__()

                def __exit__(self, *a):
                    return orig_cv.__exit__(*a)

                def wait(self, timeout=None):
                    nonlocal waits
                    waits += 1
                    return orig_cv.wait(timeout=timeout)

                def notify_all(self):
                    return orig_cv.notify_all()

            e_ultra.slot_cv = _SpyCV()
            sleeps: list[float] = []
            with mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                 mock.patch.object(server.time, "sleep", side_effect=lambda s: sleeps.append(s)):
                picked = e_ultra._coalesce(threading.Event(), p0, skip_wait=False)
            self.assertEqual(picked, 2)
            self.assertEqual(len(sent), 2)
            self.assertEqual(sleeps, [])
            self.assertGreaterEqual(waits, 1)

    def test_default_off_byte_identical_uses_sleep_and_zero_cv_wait(self):
        for off_val in (None, "0"):
            with self.subTest(env=off_val):
                # 1) Main burst gather window (Site 2): calls time.sleep(co_wait_ms/1000) and 0 slot_cv.wait().
                e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
                e.slot_busy[0] = True
                e.slot_claims.add(0)
                e.active_decode_slots.add(0)
                now = time.monotonic()
                e.arrivals.extend([now, now, now])
                p0, p1, p2 = _prompt(0), _prompt(1), _prompt(2)
                e.wait_lens = [
                    [len(p1), now, True, p1, threading.Event()],
                    [len(p2), now, True, p2, threading.Event()],
                ]
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

                orig_cv = e.slot_cv
                waits = 0

                class SpyCV:
                    def __enter__(self):
                        return orig_cv.__enter__()

                    def __exit__(self, *a):
                        return orig_cv.__exit__(*a)

                    def wait(self, timeout=None):
                        nonlocal waits
                        waits += 1
                        return orig_cv.wait(timeout=timeout)

                    def notify_all(self):
                        return orig_cv.notify_all()

                e.slot_cv = SpyCV()
                sleeps: list[float] = []
                extra = {} if off_val is None else {"STRATA_COALESCE_WAIT_WAKE": off_val}
                with mock.patch.dict(os.environ, self._clean_env(extra), clear=True), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 120), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                     mock.patch.object(server.time, "sleep", side_effect=lambda s: sleeps.append(s)):
                    picked = e._coalesce(threading.Event(), p0, skip_wait=False)
                self.assertEqual(picked, 2)
                self.assertEqual(len(sent), 2)
                self.assertEqual(waits, 0)
                self.assertEqual(sleeps, [0.120])

                # 2) Initial 10 ms probe (Site 1) + Site 2: calls time.sleep(0.010) then time.sleep(0.120), 0 cv waits.
                e2 = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
                e2.slot_busy[0] = True
                e2.slot_claims.add(0)
                e2.active_decode_slots.add(0)
                e2.arrivals.append(now)
                sent2 = []
                e2._send_bco = lambda slot, prompt, payload_bytes=None: sent2.append(slot)
                orig_cv2 = e2.slot_cv
                waits2 = 0

                class SpyCV2:
                    def __enter__(self):
                        return orig_cv2.__enter__()

                    def __exit__(self, *a):
                        return orig_cv2.__exit__(*a)

                    def wait(self, timeout=None):
                        nonlocal waits2
                        waits2 += 1
                        return orig_cv2.wait(timeout=timeout)

                    def notify_all(self):
                        return orig_cv2.notify_all()

                e2.slot_cv = SpyCV2()
                sleeps2: list[float] = []

                def fake_sleep(s: float):
                    sleeps2.append(s)
                    if s == 0.010:
                        ts = time.monotonic()
                        e2.arrivals.extend([ts, ts])
                        e2.wait_lens.append([len(p1), ts, True, p1, threading.Event()])
                        e2.wait_lens.append([len(p2), ts, True, p2, threading.Event()])

                with mock.patch.dict(os.environ, self._clean_env(extra), clear=True), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 120), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                     mock.patch.object(server.time, "sleep", side_effect=fake_sleep):
                    picked2 = e2._coalesce(threading.Event(), p0, skip_wait=False)
                self.assertEqual(picked2, 2)
                self.assertEqual(len(sent2), 2)
                self.assertEqual(waits2, 0)
                self.assertEqual(sleeps2, [0.010, 0.120])

    def test_early_wake_main_burst_window_wait_lens_and_take_control(self):
        # Case A: 3rd follower joins via wait_lens + real slot_cv.notify_all() once leader enters wait (co_wait_ms=1500).
        e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        now = time.monotonic()
        p0, p1, p2, p3 = _prompt(0), _prompt(1), _prompt(2), _prompt(3)
        c1, c2, c3 = threading.Event(), threading.Event(), threading.Event()
        e.arrivals.extend([now, now, now])
        e.wait_lens = [
            [len(p1), now, True, p1, c1],
            [len(p2), now, True, p2, c2],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        thread_ready = threading.Event()
        wait_entered = threading.Event()
        e.slot_cv = _SyncCV(e.slot_cv, lambda _t: wait_entered.set())

        def add_third():
            thread_ready.set()
            if not wait_entered.wait(timeout=5.0):
                return
            with e.slot_cv:
                ts = time.monotonic()
                e.wait_lens.append([len(p3), ts, True, p3, c3])
                e.arrivals.append(ts)
                e.slot_cv.notify_all()

        t = threading.Thread(target=add_third)
        t.start()
        try:
            self.assertTrue(thread_ready.wait(timeout=5.0), "producer thread never started")
            with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 1500), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                t0 = time.monotonic()
                picked = e._coalesce(threading.Event(), p0, skip_wait=False)
                dt = time.monotonic() - t0
        finally:
            t.join(5)

        self.assertTrue(wait_entered.is_set(), "leader never entered Site 2 wait")
        self.assertEqual(picked, 3)
        self.assertEqual(len(sent), 3)
        self.assertLess(dt, 0.75, f"expected early wake < 750 ms (<< 1500 ms), took {dt * 1000:.1f} ms")
        for c in (c1, c2, c3):
            self.assertIsNotNone(getattr(c, "_strata_preslot", None))

        # Case B: 3rd follower joins through real StrataEngine._take_control() once leader enters wait (co_wait_ms=1500).
        e2 = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e2.slot_busy[0] = True
        e2.slot_claims.add(0)
        e2.active_decode_slots.add(0)
        now2 = time.monotonic()
        c2_1, c2_2, c2_3 = threading.Event(), threading.Event(), threading.Event()
        e2.arrivals.extend([now2, now2, now2])
        e2.wait_lens = [
            [len(p1), now2, True, p1, c2_1],
            [len(p2), now2, True, p2, c2_2],
        ]
        sent2 = []
        e2._send_bco = lambda slot, prompt, payload_bytes=None: sent2.append(slot)

        thread_ready2 = threading.Event()
        wait_entered2 = threading.Event()
        e2.slot_cv = _SyncCV(e2.slot_cv, lambda _t: wait_entered2.set())

        def third_via_take_control():
            thread_ready2.set()
            if not wait_entered2.wait(timeout=5.0):
                return
            gen = e2._take_control(c2_3, len(p3), new=True, prompt=p3)
            try:
                for _ in gen:
                    if c2_3.is_set():
                        break
            except StopIteration:
                pass

        e2.ctl.acquire()
        t2 = threading.Thread(target=third_via_take_control)
        t2.start()
        preslot_after_coalesce = None
        try:
            self.assertTrue(thread_ready2.wait(timeout=5.0), "producer thread never started")
            with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 1500), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                t0 = time.monotonic()
                picked2 = e2._coalesce(threading.Event(), p0, skip_wait=False)
                dt2 = time.monotonic() - t0
                preslot_after_coalesce = getattr(c2_3, "_strata_preslot", None)
        finally:
            c2_3.set()
            with e2.slot_cv:
                e2.slot_cv.notify_all()
            e2.ctl.release()
            t2.join(5)

        self.assertTrue(wait_entered2.is_set(), "leader never entered Site 2 wait")
        self.assertEqual(picked2, 3)
        self.assertEqual(len(sent2), 3)
        self.assertLess(dt2, 0.75, f"expected _take_control early wake < 750 ms (<< 1500 ms), took {dt2 * 1000:.1f} ms")
        self.assertIsNotNone(preslot_after_coalesce)
        self.assertIsNone(getattr(c2_3, "_strata_preslot", None))

    def test_early_wake_initial_10ms_probe_and_main_window(self):
        # Part A: deterministic synthetic clock proves Site 1 wakes early at +3 ms (< 10 ms)
        # when recent reaches co_min_reqs, then Site 2 wakes early when 3rd follower arrives.
        p0, p1, p2, p3 = _prompt(0), _prompt(1), _prompt(2), _prompt(3)
        c1, c2, c3 = threading.Event(), threading.Event(), threading.Event()
        clock = [1000.0]

        e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        e.arrivals.append(clock[0])
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        step = [0]

        def on_wait(timeout):
            step[0] += 1
            if step[0] == 1:
                # 2 followers arrive 3 ms into the 10 ms initial burst probe -> recent=3 >= co_min_reqs.
                clock[0] += 0.003
                e.arrivals.extend([clock[0], clock[0]])
                e.wait_lens.append([len(p1), clock[0], True, p1, c1])
                e.wait_lens.append([len(p2), clock[0], True, p2, c2])
            elif step[0] == 2:
                # 3rd follower arrives 4 ms into the 250 ms main burst window -> compat=3 == want_followers.
                clock[0] += 0.004
                e.arrivals.append(clock[0])
                e.wait_lens.append([len(p3), clock[0], True, p3, c3])

        e.slot_cv = _ClockCond(on_wait)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(threading.Event(), p0, skip_wait=False)

        self.assertEqual(picked, 3)
        self.assertEqual(len(sent), 3)
        self.assertEqual(len(e.slot_cv.timeouts), 2)
        self.assertAlmostEqual(e.slot_cv.timeouts[0], 0.010, places=6)
        self.assertAlmostEqual(e.slot_cv.timeouts[1], 0.010, places=6)
        self.assertAlmostEqual(clock[0], 1000.007, places=6)

        # Part B: real threading.Condition test (Site 1 -> Site 2 early wake end-to-end),
        # synchronized via _SyncCV events so thread scheduling jitter cannot outrace Site 1 or Site 2.
        e2 = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e2.slot_busy[0] = True
        e2.slot_claims.add(0)
        e2.active_decode_slots.add(0)
        e2.arrivals.append(time.monotonic())
        sent2 = []
        e2._send_bco = lambda slot, prompt, payload_bytes=None: sent2.append(slot)

        thread_ready = threading.Event()
        probe_entered = threading.Event()
        gather_entered = threading.Event()

        def on_sync_wait(timeout):
            if not e2.wait_lens:
                probe_entered.set()
                # Guard Site 1's 10 ms probe wait against Windows CI scheduler jitter (>15 ms) so
                # arrive_wave() always delivers its real notify_all() before the probe times out.
                return max(timeout, 1.0) if timeout is not None else None
            gather_entered.set()
            return None

        e2.slot_cv = _SyncCV(e2.slot_cv, on_sync_wait)

        def arrive_wave():
            thread_ready.set()
            if not probe_entered.wait(timeout=5.0):
                return
            with e2.slot_cv:
                ts = time.monotonic()
                e2.arrivals.extend([ts, ts])
                e2.wait_lens.append([len(p1), ts, True, p1, threading.Event()])
                e2.wait_lens.append([len(p2), ts, True, p2, threading.Event()])
                e2.slot_cv.notify_all()
            if not gather_entered.wait(timeout=5.0):
                return
            with e2.slot_cv:
                ts = time.monotonic()
                e2.arrivals.append(ts)
                e2.wait_lens.append([len(p3), ts, True, p3, threading.Event()])
                e2.slot_cv.notify_all()

        t = threading.Thread(target=arrive_wave)
        t.start()
        try:
            self.assertTrue(thread_ready.wait(timeout=5.0), "producer thread never started")
            with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 1500), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                t0 = time.monotonic()
                picked2 = e2._coalesce(threading.Event(), p0, skip_wait=False)
                dt2 = time.monotonic() - t0
        finally:
            t.join(5)

        self.assertTrue(probe_entered.is_set(), "leader never entered Site 1 wait")
        self.assertTrue(gather_entered.is_set(), "leader never entered Site 2 wait")
        self.assertEqual(picked2, 3)
        self.assertEqual(len(sent2), 3)
        self.assertLess(dt2, 0.75, f"expected probe+gather early wake < 750 ms (<< 1500 ms), took {dt2 * 1000:.1f} ms")

    def test_full_timeout_preserved_under_partial_burst_with_spurious_wakeups(self):
        base = 1000.0
        clock = [base]
        e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        p0, p1, p2 = _prompt(0), _prompt(1), _prompt(2)
        c1, c2 = threading.Event(), threading.Event()
        e.arrivals.extend([base, base, base])
        e.wait_lens = [
            [len(p1), base, True, p1, c1],
            [len(p2), base, True, p2, c2],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        spurious = [0]

        def on_wait(timeout):
            if spurious[0] < 5:
                # Simulate 5 spurious wakeups advancing only 8 ms (< 10 ms slice) without adding waiters.
                spurious[0] += 1
                clock[0] += min(0.008, timeout)
            else:
                clock[0] += timeout

        e.slot_cv = _ClockCond(on_wait)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 70), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(threading.Event(), p0, skip_wait=False)

        self.assertEqual(picked, 2)
        self.assertEqual(len(sent), 2)
        self.assertEqual(spurious[0], 5)
        self.assertGreaterEqual(len(e.slot_cv.timeouts), 7)
        self.assertAlmostEqual(clock[0], base + 0.070, places=6)
        self.assertIsNotNone(getattr(c1, "_strata_preslot", None))
        self.assertIsNotNone(getattr(c2, "_strata_preslot", None))

    def test_cancellation_wakeup_without_cv_notify(self):
        p0, p1, p2 = _prompt(0), _prompt(1), _prompt(2)

        # Site 2: cancel.set() on 2nd wait (+15 ms) WITHOUT slot_cv.notify_all() returns immediately after that wait.
        base1 = 1000.0
        clock1 = [base1]
        step1 = [0]
        e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        e.arrivals.extend([base1, base1, base1])
        e.wait_lens = [
            [len(p1), base1, True, p1, threading.Event()],
            [len(p2), base1, True, p2, threading.Event()],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
        lead_cancel = threading.Event()

        def on_wait1(timeout):
            step1[0] += 1
            if step1[0] == 1:
                clock1[0] += timeout
            elif step1[0] == 2:
                clock1[0] += 0.005
                lead_cancel.set()  # intentionally NO slot_cv.notify_all()
            else:
                clock1[0] += timeout

        e.slot_cv = _ClockCond(on_wait1)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock1[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(lead_cancel, p0, skip_wait=False)

        self.assertEqual(picked, 0)
        self.assertEqual(sent, [])
        self.assertEqual(len(e.slot_cv.timeouts), 2)
        self.assertAlmostEqual(e.slot_cv.timeouts[0], 0.010, places=6)
        self.assertAlmostEqual(e.slot_cv.timeouts[1], 0.010, places=6)
        self.assertAlmostEqual(clock1[0], base1 + 0.015, places=6)

        # Site 1: cancel.set() during initial 10 ms probe (+3 ms) returns 0 immediately without entering Site 2.
        base2 = 2000.0
        clock2 = [base2]
        step2 = [0]
        e2 = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e2.slot_busy[0] = True
        e2.slot_claims.add(0)
        e2.active_decode_slots.add(0)
        e2.arrivals.append(base2)
        sent2 = []
        e2._send_bco = lambda slot, prompt, payload_bytes=None: sent2.append(slot)
        lead_cancel2 = threading.Event()

        def on_wait2(timeout):
            step2[0] += 1
            if step2[0] == 1:
                clock2[0] += 0.003
                lead_cancel2.set()
            else:
                clock2[0] += timeout

        e2.slot_cv = _ClockCond(on_wait2)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock2[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked2 = e2._coalesce(lead_cancel2, p0, skip_wait=False)

        self.assertEqual(picked2, 0)
        self.assertEqual(sent2, [])
        self.assertEqual(len(e2.slot_cv.timeouts), 1)
        self.assertAlmostEqual(e2.slot_cv.timeouts[0], 0.010, places=6)
        self.assertAlmostEqual(clock2[0], base2 + 0.003, places=6)

    def test_background_leader_yields_to_foreground_waiter_and_ns_double(self):
        p0, p1, p2, p3 = _prompt(0), _prompt(1), _prompt(2), _prompt(3)

        # 1) Full StrataEngine, Site 2: background leader yields immediately when a foreground waiter arrives.
        base1 = 1000.0
        clock1 = [base1]
        step1 = [0]
        e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        lead_bg = threading.Event()
        lead_bg._strata_priority = PRIORITY_BACKGROUND
        bg1 = threading.Event()
        bg1._strata_priority = PRIORITY_BACKGROUND
        e._bg_arrivals = collections.deque([base1, base1, base1], maxlen=64)
        e.wait_lens = [[len(p1), base1, True, p1, bg1, PRIORITY_BACKGROUND]]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        def on_wait1(timeout):
            step1[0] += 1
            if step1[0] == 1:
                clock1[0] += timeout
            elif step1[0] == 2:
                clock1[0] += 0.005
                fg = threading.Event()
                fg._strata_priority = PRIORITY_FOREGROUND
                e.wait_lens.append([len(p2), clock1[0], True, p2, fg, PRIORITY_FOREGROUND])
                e.arrivals.append(clock1[0])
            else:
                clock1[0] += timeout

        e.slot_cv = _ClockCond(on_wait1)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock1[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2):
            picked = e._coalesce(lead_bg, p0, skip_wait=False)

        self.assertEqual(picked, 0)
        self.assertEqual(sent, [])
        self.assertEqual(len(e.slot_cv.timeouts), 2)
        self.assertAlmostEqual(clock1[0], base1 + 0.015, places=6)

        # 2) Simultaneous arrival of final background follower AND foreground waiter still yields (return 0).
        base2 = 2000.0
        clock2 = [base2]
        step2 = [0]
        e_sim = _make_engine(n=3, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e_sim.slot_busy[0] = True
        e_sim.slot_claims.add(0)
        e_sim.active_decode_slots.add(0)
        lead_bg_sim = threading.Event()
        lead_bg_sim._strata_priority = PRIORITY_BACKGROUND
        bg_s1 = threading.Event()
        bg_s1._strata_priority = PRIORITY_BACKGROUND
        e_sim._bg_arrivals = collections.deque([base2, base2, base2], maxlen=64)
        e_sim.wait_lens = [[len(p1), base2, True, p1, bg_s1, PRIORITY_BACKGROUND]]
        sent_sim = []
        e_sim._send_bco = lambda slot, prompt, payload_bytes=None: sent_sim.append(slot)

        def on_wait2(timeout):
            step2[0] += 1
            if step2[0] == 1:
                clock2[0] += timeout
            elif step2[0] == 2:
                clock2[0] += 0.005
                bg_s2 = threading.Event()
                bg_s2._strata_priority = PRIORITY_BACKGROUND
                fg_s = threading.Event()
                fg_s._strata_priority = PRIORITY_FOREGROUND
                e_sim.wait_lens.append([len(p2), clock2[0], True, p2, bg_s2, PRIORITY_BACKGROUND])
                e_sim.wait_lens.append([len(p3), clock2[0], True, p3, fg_s, PRIORITY_FOREGROUND])
            else:
                clock2[0] += timeout

        e_sim.slot_cv = _ClockCond(on_wait2)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock2[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2):
            picked_sim = e_sim._coalesce(lead_bg_sim, p0, skip_wait=False)

        self.assertEqual(picked_sim, 0)
        self.assertEqual(sent_sim, [])
        self.assertEqual(len(e_sim.slot_cv.timeouts), 2)
        self.assertAlmostEqual(clock2[0], base2 + 0.015, places=6)

        # 3) Site 1: background leader yields immediately when foreground waiter arrives during 10 ms probe.
        base3 = 3000.0
        clock3 = [base3]
        step3 = [0]
        e_probe = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e_probe.slot_busy[0] = True
        e_probe.slot_claims.add(0)
        e_probe.active_decode_slots.add(0)
        lead_bg_p = threading.Event()
        lead_bg_p._strata_priority = PRIORITY_BACKGROUND
        e_probe._bg_arrivals = collections.deque([base3], maxlen=64)
        sent_p = []
        e_probe._send_bco = lambda slot, prompt, payload_bytes=None: sent_p.append(slot)

        def on_wait3(timeout):
            step3[0] += 1
            if step3[0] == 1:
                clock3[0] += 0.002
                fg_p = threading.Event()
                fg_p._strata_priority = PRIORITY_FOREGROUND
                e_probe.wait_lens.append([len(p2), clock3[0], True, p2, fg_p, PRIORITY_FOREGROUND])
                e_probe.arrivals.append(clock3[0])
            else:
                clock3[0] += timeout

        e_probe.slot_cv = _ClockCond(on_wait3)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock3[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_p = e_probe._coalesce(lead_bg_p, p0, skip_wait=False)

        self.assertEqual(picked_p, 0)
        self.assertEqual(sent_p, [])
        self.assertEqual(len(e_probe.slot_cv.timeouts), 1)
        self.assertAlmostEqual(e_probe.slot_cv.timeouts[0], 0.010, places=6)
        self.assertAlmostEqual(clock3[0], base3 + 0.002, places=6)

        # 4) SimpleNamespace test double (no _foreground_waiting_locked attribute): bg-yield works cleanly.
        base4 = 4000.0
        clock4 = [base4]
        step4 = [0]
        ns = _make_ns_engine(n=4)
        ns.slot_busy[0] = True
        ns.slot_claims.add(0)
        ns.active_decode_slots.add(0)
        lead_bg_ns = threading.Event()
        lead_bg_ns._strata_priority = PRIORITY_BACKGROUND
        bg_ns = threading.Event()
        bg_ns._strata_priority = PRIORITY_BACKGROUND
        ns._bg_arrivals = collections.deque([base4, base4, base4], maxlen=64)
        ns.wait_lens = [[len(p1), base4, True, p1, bg_ns, PRIORITY_BACKGROUND]]

        def on_wait4(timeout):
            step4[0] += 1
            if step4[0] == 1:
                clock4[0] += timeout
            elif step4[0] == 2:
                clock4[0] += 0.005
                fg_ns = threading.Event()
                fg_ns._strata_priority = PRIORITY_FOREGROUND
                ns.wait_lens.append([len(p2), clock4[0], True, p2, fg_ns, PRIORITY_FOREGROUND])
            else:
                clock4[0] += timeout

        ns.slot_cv = _ClockCond(on_wait4)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock4[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2):
            picked_ns = StrataEngine._coalesce(ns, lead_bg_ns, p0, skip_wait=False)

        self.assertEqual(picked_ns, 0)
        self.assertEqual(ns.sent_bcos, [])
        self.assertEqual(len(ns.slot_cv.timeouts), 2)
        self.assertAlmostEqual(clock4[0], base4 + 0.015, places=6)

    def test_incompat_priority_and_cancelled_waiters_do_not_trigger_early_wake(self):
        # Foreground leader waiting for 3 followers (co_wait_ms=70); 2 valid fg followers already queued.
        # Adding a background waiter + a cancelled fg waiter at +12 ms must NOT trigger early wakeup.
        base = 1000.0
        clock = [base]
        step = [0]
        e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        p0, p1, p2, p3, p4 = _prompt(0), _prompt(1), _prompt(2), _prompt(3), _prompt(4)
        c1, c2 = threading.Event(), threading.Event()
        c_bg = threading.Event()
        c_bg._strata_priority = PRIORITY_BACKGROUND
        c_dead = threading.Event()
        c_dead.set()
        e.arrivals.extend([base, base, base])
        e.wait_lens = [
            [len(p1), base, True, p1, c1, PRIORITY_FOREGROUND],
            [len(p2), base, True, p2, c2, PRIORITY_FOREGROUND],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        def on_wait(timeout):
            step[0] += 1
            if step[0] == 1:
                clock[0] += timeout
            elif step[0] == 2:
                clock[0] += 0.002  # +12 ms
                e.wait_lens.append([len(p3), clock[0], True, p3, c_bg, PRIORITY_BACKGROUND])
                e.wait_lens.append([len(p4), clock[0], True, p4, c_dead, PRIORITY_FOREGROUND])
            else:
                clock[0] += timeout

        e.slot_cv = _ClockCond(on_wait)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 70), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(threading.Event(), p0, skip_wait=False)

        self.assertEqual(picked, 2)
        self.assertEqual(len(sent), 2)
        self.assertGreaterEqual(len(e.slot_cv.timeouts), 7)
        self.assertAlmostEqual(clock[0], base + 0.070, places=6)
        self.assertIsNotNone(getattr(c1, "_strata_preslot", None))
        self.assertIsNotNone(getattr(c2, "_strata_preslot", None))
        self.assertIsNone(getattr(c_bg, "_strata_preslot", None))
        self.assertIsNone(getattr(c_dead, "_strata_preslot", None))

    def test_ineligible_priority_compatible_waiters_do_not_trigger_early_wake(self):
        """Priority-compatible waiters ineligible for pick (prompt=None, <32 tok, _strata_co=True,
        BCOK-confirmed _strata_preslot, mismatched _strata_cvec, _strata_decision.field) must NOT
        wake Site 2 early, while genuine eligible followers wake Site 2 immediately."""
        p0, p1, p2, p3 = _prompt(0), _prompt(1), _prompt(2), _prompt(3)
        p_short = _prompt(9, length=16)

        def _make_ineligible_entries(ts: float, bcok_slot: int) -> list[list[object]]:
            c_none = threading.Event()
            c_short = threading.Event()
            c_co = threading.Event()
            c_co._strata_co = True
            c_bcok = threading.Event()
            c_bcok._strata_preslot = bcok_slot
            c_bcok._strata_preslot_gen = 1
            c_cvec = threading.Event()
            c_cvec._strata_cvec = 2
            c_dec = threading.Event()
            c_dec._strata_decision = SimpleNamespace(field="tools")
            return [
                [0, ts, False, None, c_none, PRIORITY_FOREGROUND],
                [len(p_short), ts, True, p_short, c_short, PRIORITY_FOREGROUND],
                [len(p3), ts, True, p3, c_co, PRIORITY_FOREGROUND],
                [len(p3), ts, True, p3, c_bcok, PRIORITY_FOREGROUND],
                [len(p3), ts, True, p3, c_cvec, PRIORITY_FOREGROUND],
                [len(p3), ts, True, p3, c_dec, PRIORITY_FOREGROUND],
            ]

        def _setup_engine(base_ts: float, on_wait):
            # n=5 with slots 0 (leader) and 4 (BCOK-confirmed follower) busy -> 3 free slots (eff_want=3).
            eng = _make_engine(n=5, co_read=1, radix_prefix=0, shared_prefix_mib=0)
            eng.slot_busy[0] = True
            eng.slot_claims.add(0)
            eng.active_decode_slots.add(0)
            eng.slot_busy[4] = True
            eng.slot_claims.add(4)
            eng.active_decode_slots.add(4)
            eng.slot_co_ok.add(4)
            eng.slot_co_ok_ts[4] = base_ts
            eng.arrivals.extend([base_ts, base_ts, base_ts])
            c_lead = threading.Event()
            c_lead._strata_cvec = 1
            c1 = threading.Event()
            c1._strata_cvec = 1
            c2 = threading.Event()
            c2._strata_cvec = 1
            eng.wait_lens = [
                [len(p1), base_ts, True, p1, c1, PRIORITY_FOREGROUND],
                [len(p2), base_ts, True, p2, c2, PRIORITY_FOREGROUND],
            ]
            eng.slot_cv = _ClockCond(on_wait)
            sent = []
            eng._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
            return eng, c_lead, sent

        # 1) Adding all 6 priority-compatible ineligible waiters at +10 ms must NOT wake Site 2 early (co_wait_ms=70).
        base1 = 1000.0
        clock1 = [base1]
        step1 = [0]

        def on_wait1(timeout):
            step1[0] += 1
            clock1[0] += timeout
            if step1[0] == 1:
                e1.wait_lens.extend(_make_ineligible_entries(clock1[0], bcok_slot=4))

        e1, lead1, sent1 = _setup_engine(base1, on_wait1)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock1[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 70), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked1 = e1._coalesce(lead1, p0, skip_wait=False)

        self.assertEqual(picked1, 2)
        self.assertEqual(len(sent1), 2)
        self.assertGreaterEqual(len(e1.slot_cv.timeouts), 7)
        self.assertAlmostEqual(clock1[0], base1 + 0.070, places=6)

        # 2) Positive control (co_wait_ms=250): ineligible waiters at +10 ms do NOT wake Site 2
        #    (continues through +20 ms), then a 3rd genuine eligible follower at +25 ms wakes Site 2 immediately.
        base2 = 2000.0
        clock2 = [base2]
        step2 = [0]
        c3 = threading.Event()
        c3._strata_cvec = 1

        def on_wait2(timeout):
            step2[0] += 1
            if step2[0] == 1:
                clock2[0] += timeout  # +10 ms
                e2.wait_lens.extend(_make_ineligible_entries(clock2[0], bcok_slot=4))
            elif step2[0] == 2:
                clock2[0] += timeout  # +20 ms (proves no early wake on ineligible waiters)
            elif step2[0] == 3:
                clock2[0] += 0.005    # +25 ms
                e2.wait_lens.append([len(p3), clock2[0], True, p3, c3, PRIORITY_FOREGROUND])
                e2.arrivals.append(clock2[0])
            else:
                clock2[0] += timeout

        e2, lead2, sent2 = _setup_engine(base2, on_wait2)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock2[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked2 = e2._coalesce(lead2, p0, skip_wait=False)

        self.assertEqual(picked2, 3)
        self.assertEqual(len(sent2), 3)
        self.assertEqual(len(e2.slot_cv.timeouts), 3)
        self.assertAlmostEqual(clock2[0], base2 + 0.025, places=6)
        self.assertIsNotNone(getattr(c3, "_strata_preslot", None))

        # 3) Non-shared room cap: when only 2 free slots remain (avail_room_locked() == 2 < want_followers=3),
        #    having 2 eligible followers already queued breaks out of Site 2 immediately with zero waits.
        base3 = 3000.0
        clock3 = [base3]
        e3 = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        e3.slot_busy[0] = True
        e3.slot_claims.add(0)
        e3.active_decode_slots.add(0)
        e3.slot_busy[3] = True
        e3.slot_claims.add(3)
        e3.active_decode_slots.add(3)
        e3.arrivals.extend([base3, base3, base3])
        e3.wait_lens = [
            [len(p1), base3, True, p1, threading.Event(), PRIORITY_FOREGROUND],
            [len(p2), base3, True, p2, threading.Event(), PRIORITY_FOREGROUND],
        ]
        e3.slot_cv = _ClockCond(lambda timeout: clock3.__setitem__(0, clock3[0] + timeout))
        sent3 = []
        e3._send_bco = lambda slot, prompt, payload_bytes=None: sent3.append(slot)
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock3[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 250), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked3 = e3._coalesce(threading.Event(), p0, skip_wait=False)
        self.assertEqual(picked3, 2)
        self.assertEqual(len(sent3), 2)
        self.assertEqual(len(e3.slot_cv.timeouts), 0)
        self.assertAlmostEqual(clock3[0], base3, places=6)

    def test_site1_early_wake_carries_unused_probe_budget_into_site2(self):
        """Unused Site 1 10 ms probe time is carried into Site 2's deadline (preserving 10 ms + co_wait_ms
        worst-case gather window) while still waking immediately when all want_followers become eligible."""
        p0, p1, p2, p3 = _prompt(0), _prompt(1), _prompt(2), _prompt(3)

        def _make_clk_eng(on_wait):
            eng = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
            eng.slot_busy[0] = True
            eng.slot_claims.add(0)
            eng.active_decode_slots.add(0)
            eng.slot_cv = _ClockCond(on_wait)
            sent: list[int] = []
            eng._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
            return eng, sent

        # Subcase A: Site 1 wakes early at +1 ms (9 ms unused -> s1_carry_s=0.009).
        # Under partial burst (only 2 of 3 followers arrive), Site 2 waits through 20 + 9 = 29 ms
        # (total 30 ms == 10 ms + co_wait_ms), NOT truncated to 21 ms.
        clock_a = [1000.0]
        step_a = [0]

        def on_wait_a(timeout):
            step_a[0] += 1
            if step_a[0] == 1:
                clock_a[0] += 0.001
                eng_a.arrivals.extend([clock_a[0], clock_a[0]])
                eng_a.wait_lens.append([len(p1), clock_a[0], True, p1, threading.Event()])
                eng_a.wait_lens.append([len(p2), clock_a[0], True, p2, threading.Event()])
            else:
                clock_a[0] += timeout

        eng_a, sent_a = _make_clk_eng(on_wait_a)
        eng_a.arrivals.append(clock_a[0])
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock_a[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 20), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_a = eng_a._coalesce(threading.Event(), p0, skip_wait=False)

        self.assertEqual(picked_a, 2)
        self.assertEqual(len(sent_a), 2)
        self.assertAlmostEqual(clock_a[0], 1000.030, places=6)
        self.assertEqual(len(eng_a.slot_cv.timeouts), 4)
        self.assertAlmostEqual(eng_a.slot_cv.timeouts[0], 0.010, places=6)
        self.assertAlmostEqual(eng_a.slot_cv.timeouts[1], 0.010, places=6)
        self.assertAlmostEqual(eng_a.slot_cv.timeouts[2], 0.010, places=6)
        self.assertAlmostEqual(eng_a.slot_cv.timeouts[3], 0.009, places=6)

        # Subcase B: Straggler arriving at t=+25 ms (past 1+20=21 ms, within 10+20=30 ms) IS captured
        # and wakes Site 2 immediately at +25 ms without waiting until +30 ms.
        clock_b = [2000.0]
        step_b = [0]
        c3_b = threading.Event()

        def on_wait_b(timeout):
            step_b[0] += 1
            if step_b[0] == 1:
                clock_b[0] += 0.001
                eng_b.arrivals.extend([clock_b[0], clock_b[0]])
                eng_b.wait_lens.append([len(p1), clock_b[0], True, p1, threading.Event()])
                eng_b.wait_lens.append([len(p2), clock_b[0], True, p2, threading.Event()])
            elif step_b[0] in (2, 3):
                clock_b[0] += timeout  # +10 ms each -> 2000.011, 2000.021
            elif step_b[0] == 4:
                clock_b[0] += 0.004    # 2000.025 (inside carried 9 ms tail)
                eng_b.arrivals.append(clock_b[0])
                eng_b.wait_lens.append([len(p3), clock_b[0], True, p3, c3_b])

        eng_b, sent_b = _make_clk_eng(on_wait_b)
        eng_b.arrivals.append(clock_b[0])
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock_b[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 20), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_b = eng_b._coalesce(threading.Event(), p0, skip_wait=False)

        self.assertEqual(picked_b, 3)
        self.assertEqual(len(sent_b), 3)
        self.assertAlmostEqual(clock_b[0], 2000.025, places=6)
        self.assertIsNotNone(getattr(c3_b, "_strata_preslot", None))

        # Subcase C: When Site 1 is skipped (recent >= co_min_reqs already), s1_carry_s == 0.0
        # so Site 2 waits exactly co_wait_ms (20 ms), not 30 ms.
        clock_c = [3000.0]

        def on_wait_c(timeout):
            clock_c[0] += timeout

        eng_c, sent_c = _make_clk_eng(on_wait_c)
        eng_c.arrivals.extend([clock_c[0], clock_c[0], clock_c[0]])
        eng_c.wait_lens = [
            [len(p1), clock_c[0], True, p1, threading.Event()],
            [len(p2), clock_c[0], True, p2, threading.Event()],
        ]
        with mock.patch.dict(os.environ, self._clean_env({"STRATA_COALESCE_WAIT_WAKE": "1"}), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock_c[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 20), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_c = eng_c._coalesce(threading.Event(), p0, skip_wait=False)

        self.assertEqual(picked_c, 2)
        self.assertEqual(len(sent_c), 2)
        self.assertAlmostEqual(clock_c[0], 3000.020, places=6)
        self.assertEqual(len(eng_c.slot_cv.timeouts), 2)

    def test_site2_shared_prefix_o1_short_circuit_and_ineligible_guard(self):
        """With shared_sp=True, Site 2 skips O(N) eligible_waiters_locked() while len(wait_lens) < want_followers,
        breaks immediately once want_followers eligible entries arrive, and still guards against ineligible entries
        when len(wait_lens) >= want_followers."""
        shared = [100 + (i % 50) for i in range(1200)]
        prompts = [shared + [5000 + r * 100 + j for j in range(40)] for r in range(8)]

        # Subcase A: 7-follower burst arriving one-by-one. While len(wait_lens) < 7 (2..6),
        # Site 2 short-circuits in O(1) (0 _request_priority calls between wakeups); on the 7th,
        # eligible_waiters_locked() runs and breaks immediately at t=+5 ms (<< 60 ms).
        clock_a = [1000.0]
        prio_calls_a = [0]
        per_wakeup_prio: list[int] = []
        next_idx = [3]  # prompts[1], prompts[2] already queued before Site 2

        def on_wait_a(timeout):
            if per_wakeup_prio or len(eng_a.slot_cv.timeouts) > 1:
                per_wakeup_prio.append(prio_calls_a[0])
            prio_calls_a[0] = 0
            clock_a[0] += 0.001
            idx = next_idx[0]
            next_idx[0] += 1
            if idx < 8:
                eng_a.arrivals.append(clock_a[0])
                eng_a.wait_lens.append([len(prompts[idx]), clock_a[0], True, prompts[idx], threading.Event(), PRIORITY_FOREGROUND])

        eng_a = _make_engine(n=8, co_read=1, radix_prefix=1, shared_prefix_mib=64)
        eng_a.slot_busy[0] = True
        eng_a.slot_claims.add(0)
        eng_a.active_decode_slots.add(0)
        eng_a.arrivals.extend([clock_a[0], clock_a[0], clock_a[0]])
        eng_a.wait_lens = [
            [len(prompts[1]), clock_a[0], True, prompts[1], threading.Event(), PRIORITY_FOREGROUND],
            [len(prompts[2]), clock_a[0], True, prompts[2], threading.Event(), PRIORITY_FOREGROUND],
        ]
        eng_a.slot_cv = _ClockCond(on_wait_a)
        sent_a: list[int] = []
        eng_a._send_bco = lambda slot, prompt, payload_bytes=None: sent_a.append(slot)
        orig_rp = StrataEngine._request_priority

        def spy_rp_a(rq):
            prio_calls_a[0] += 1
            return orig_rp(rq)

        eng_a._request_priority = spy_rp_a
        with mock.patch.dict(os.environ, self._clean_env({
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WAIT_WAKE": "1",
        }), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock_a[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 60), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_a = eng_a._coalesce(threading.Event(), prompts[0], skip_wait=False)

        self.assertEqual(picked_a, 7)
        self.assertEqual(len(sent_a), 7)
        self.assertAlmostEqual(clock_a[0], 1000.005, places=6)
        self.assertEqual(len(eng_a.slot_cv.timeouts), 5)
        # Wakeups with len(wait_lens) == 3, 4, 5, 6 all took the O(1) short-circuit (0 scans).
        self.assertEqual(per_wakeup_prio, [0, 0, 0, 0], f"expected O(1) short-circuit; got {per_wakeup_prio}")
        # Once len(wait_lens) reached 7, eligible_waiters_locked() scanned all 7 entries (plus pick loop).
        self.assertGreaterEqual(prio_calls_a[0], 7)

        # Subcase B: len(wait_lens) >= want_followers (5 eligible + 3 ineligible = 8 >= 7) must NOT break
        # prematurely; when the remaining 2 eligible followers arrive at +20 ms, Site 2 wakes immediately.
        clock_b = [2000.0]
        step_b = [0]

        def on_wait_b(timeout):
            step_b[0] += 1
            clock_b[0] += timeout
            if step_b[0] == 2:
                # At +20 ms, add the 6th and 7th genuine eligible shared-prefix followers.
                for idx in (6, 7):
                    eng_b.arrivals.append(clock_b[0])
                    eng_b.wait_lens.append([len(prompts[idx]), clock_b[0], True, prompts[idx], threading.Event(), PRIORITY_FOREGROUND])

        eng_b = _make_engine(n=8, co_read=1, radix_prefix=1, shared_prefix_mib=64)
        eng_b.slot_busy[0] = True
        eng_b.slot_claims.add(0)
        eng_b.active_decode_slots.add(0)
        eng_b.arrivals.extend([clock_b[0]] * 6)
        c_co = threading.Event()
        c_co._strata_co = True
        eng_b.wait_lens = [
            *[
                [len(prompts[idx]), clock_b[0], True, prompts[idx], threading.Event(), PRIORITY_FOREGROUND]
                for idx in range(1, 6)
            ],
            [0, clock_b[0], False, None, threading.Event(), PRIORITY_FOREGROUND],
            [16, clock_b[0], True, _prompt(9, length=16), threading.Event(), PRIORITY_FOREGROUND],
            [len(prompts[6]), clock_b[0], True, prompts[6], c_co, PRIORITY_FOREGROUND],
        ]
        eng_b.slot_cv = _ClockCond(on_wait_b)
        sent_b: list[int] = []
        eng_b._send_bco = lambda slot, prompt, payload_bytes=None: sent_b.append(slot)

        with mock.patch.dict(os.environ, self._clean_env({
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WAIT_WAKE": "1",
        }), clear=True), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock_b[0]), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 60), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_b = eng_b._coalesce(threading.Event(), prompts[0], skip_wait=False)

        self.assertEqual(picked_b, 7)
        self.assertEqual(len(sent_b), 7)
        self.assertEqual(len(eng_b.slot_cv.timeouts), 2)
        self.assertAlmostEqual(clock_b[0], 2000.020, places=6)


class CoalesceWaitWakeProtocolTests(FakeEngineCase):
    def test_e2e_staggered_shared_prefix_burst_wakes_early_in_single_bco_wave(self):
        self.start(
            slots=4,
            more=("--co-read", "--radix-prefix", "--shared-prefix-mib", "64", "--ctx", "65536", "--bintok"),
        )
        shared = [65 + (i % 26) for i in range(1500)]
        prompts = [shared + [65 + ((i + 3 * r) % 26) for i in range(60)] for r in range(4)]

        out: dict[int, list[int]] = {}
        errs: list[tuple[int, str]] = []
        bco_counts: list[int] = []
        coalesce_durations: list[float] = []
        first_bgen_at: list[float] = []
        orig_coalesce = self.engine._coalesce
        orig_send_bco = self.engine._send_bco
        orig_send_gen = self.engine._send_gen

        def spy_coalesce(cancel, lead_prompt, skip_wait=False, **kw):
            tc0 = time.monotonic()
            n = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait, **kw)
            coalesce_durations.append(time.monotonic() - tc0)
            bco_counts.append(n)
            return n

        def spy_send_bco(slot, prompt, payload_bytes=None):
            orig_send_bco(slot, prompt, payload_bytes=payload_bytes)
            # FakeEngine logs BCO without emitting BCOK; mirror engine BCOK confirmation so followers
            # take their pre-filled slots without re-entering _coalesce().
            with self.engine.slot_cv:
                if 0 <= slot < len(self.engine.slot_busy) and self.engine.slot_busy[slot]:
                    self.engine.slot_co_ok.add(slot)
                    self.engine.slot_co_ok_ts[slot] = time.monotonic()
                    self.engine.slot_cv.notify_all()

        def spy_send_gen(cmd, *a, **kw):
            if cmd == "BGEN" and not first_bgen_at:
                first_bgen_at.append(time.monotonic())
            return orig_send_gen(cmd, *a, **kw)

        def run(idx: int, delay_s: float):
            if delay_s:
                time.sleep(delay_s)
            try:
                out[idx] = [t for t in self.engine.generate_batched(prompts[idx], 8, {}, threading.Event()) if t is not None]
            except Exception as exc:
                errs.append((idx, repr(exc)))

        env = {
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_COALESCE_WAIT_WAKE": "1",
        }
        with mock.patch.dict(os.environ, env, clear=False), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_coalesce), \
             mock.patch.object(self.engine, "_send_bco", side_effect=spy_send_bco), \
             mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 1500):
            # Hold ctl briefly so requests 0 and 1 register together (recent=2 >= COALESCE_MIN_REQS=2,
            # skip_wait=False -> enters Site 2's 1500 ms gather window directly without racing Site 1's 10 ms probe),
            # then release ctl and stagger requests 2 and 3 (~5 ms and ~15 ms).
            self.engine.ctl.acquire()
            try:
                t0_th = threading.Thread(target=run, args=(0, 0.0))
                t1_th = threading.Thread(target=run, args=(1, 0.0))
                t0_th.start()
                t1_th.start()
                reg_deadline = time.monotonic() + 5.0
                while time.monotonic() < reg_deadline:
                    with self.engine.slot_cv:
                        if self.engine.waiting >= 2:
                            break
                    time.sleep(0.001)
                with self.engine.slot_cv:
                    self.assertGreaterEqual(self.engine.waiting, 2)
                t_start = time.monotonic()
            finally:
                self.engine.ctl.release()

            t2_th = threading.Thread(target=run, args=(2, 0.005))
            t3_th = threading.Thread(target=run, args=(3, 0.015))
            t2_th.start()
            t3_th.start()
            for th in (t0_th, t1_th, t2_th, t3_th):
                th.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 4)
        for idx in range(4):
            self.assertTrue(out[idx], f"request {idx} produced no tokens")
        self.assertEqual(bco_counts, [3], f"expected 1 wave coalescing all 3 followers; got {bco_counts}")
        self.assertEqual(len(coalesce_durations), 1)
        self.assertLess(
            coalesce_durations[0], 0.75,
            f"expected early-wake _coalesce < 750 ms (<< 1500 ms), took {coalesce_durations[0] * 1000:.1f} ms",
        )
        self.assertTrue(first_bgen_at, "expected BGEN to be sent")
        first_bgen_delay = first_bgen_at[0] - t_start
        self.assertLess(
            first_bgen_delay, 0.80,
            f"expected ctl->BCO->first BGEN < 800 ms (<< 1500 ms), took {first_bgen_delay * 1000:.1f} ms",
        )
        lines = self.log.read_text().splitlines()
        self.assertFalse(any(l.startswith("GEN ") for l in lines), f"unexpected solo GEN; log={lines}")
        first_bgen = next(i for i, l in enumerate(lines) if l.startswith("BGEN "))
        bcos_before = [l for l in lines[:first_bgen] if l.startswith("BCO ")]
        self.assertEqual(len(bcos_before), 3, f"expected 3 BCO before first BGEN; log={lines[:10]}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine.slot_co_ok, set())


class SharedPrefixLcpMemoAndPruningTests(unittest.TestCase):
    @staticmethod
    def _make_service(tok=None) -> Service:
        if tok is None:
            tok = _make_mini_bpe_tokenizer()
        tpl = ChatTemplate(TERM_DIR / "serve" / "chat_template.jinja")
        eng = MockEngine(tok, "ok", max_context=1 << 20)
        return Service(eng, tok, tpl)

    @staticmethod
    def _ref_pe_should_defer(pe_entries, prompt: str, plain_t, pe_margin: int, best_lcp: int, gap: int) -> bool:
        """Exact unpruned baseline decision for PromptEncoder deferral in _try_shared_prefix_encode()."""
        pe_best_c = 0
        for pe_e in pe_entries:
            pe_same = server._plain_spans_agree_until(pe_e[1], plain_t, server._lcp_chars(pe_e[0], prompt))
            pe_k = bisect.bisect_right(pe_e[3], pe_same - pe_margin) - 1
            if pe_k >= 0 and pe_e[3][pe_k] > pe_best_c:
                pe_best_c = pe_e[3][pe_k]
        return pe_best_c >= best_lcp - gap

    def test_lcp_chars_identity_fast_path_and_correctness(self):
        self.assertEqual(server._lcp_chars("", ""), 0)
        s_short = "hello world"
        self.assertEqual(server._lcp_chars(s_short, s_short), len(s_short))

        # Identity fast-path handles a multi-megabyte identical str in O(1) time.
        big = "abcdef0123456789" * 131072  # 2 MiB
        t0 = time.perf_counter()
        self.assertEqual(server._lcp_chars(big, big), len(big))
        dt = time.perf_counter() - t0
        self.assertLess(dt, 0.5)

        # Distinct str objects with differences across 4096-byte doubling boundaries.
        base = "a" * 16384
        for pos in (0, 1, 4095, 4096, 4097, 8191, 8192, 12287, 12288, 12289, 16383):
            other = base[:pos] + "b" + base[pos + 1:]
            self.assertEqual(server._lcp_chars(base, other), pos, f"mismatch at pos={pos}")
        self.assertEqual(server._lcp_chars(base, base + "tail"), len(base))

    def test_shared_str_object_calls_lcp_chars_once(self):
        tok = _make_mini_bpe_tokenizer()
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}, clear=False):
            svc = self._make_service(tok)
            shared_body = "shared_prefix_doc:\n" + "".join(
                f"row_{i:04d}: metric status ok value={(i * 13) % 97}\n" for i in range(220)
            )
            p_seed = shared_body + "seed_branch_tail: summarize shard 0.\n"
            p_query = shared_body + "query_branch_tail: summarize shard 1.\n"
            self.assertGreater(len(shared_body), server._PREFIX_TOK_CACHE_MIN_CHARS)
            seed_ids = tok.encode(p_seed, parse_special=True)
            want_ids = tok.encode(p_query, parse_special=True)
            svc._shared_prefix_tok_cache_put(p_seed, (), seed_ids)

            # Case 1: PromptEncoder holds the EXACT SAME `p_seed` str with a boundary past `pe_same`
            # so pruning does NOT skip it, yet `pe_best_c` stays below `pe_min_need` -> cache hit!
            pe_bounds_miss = [256, len(p_seed) - 2]
            svc.prompts = SimpleNamespace(
                lock=threading.Lock(),
                entries=[(p_seed, (), seed_ids, pe_bounds_miss, [10, len(seed_ids) - 1])],
                last_reused=0,
            )
            with mock.patch.object(server, "_lcp_chars", wraps=server._lcp_chars) as lcp_spy:
                got, meta = svc._try_shared_prefix_encode(p_query, ())
            self.assertEqual(got, want_ids)
            self.assertIsNotNone(meta)
            self.assertEqual(
                lcp_spy.call_count, 1,
                f"shared str between cache and PromptEncoder must call _lcp_chars once; got {lcp_spy.call_count}",
            )

            # Case 2: PromptEncoder holds the EXACT SAME `p_seed` str with a boundary >= pe_min_need -> defers to PE,
            # still calling _lcp_chars only ONCE!
            pe_bounds_hit = [len(shared_body) - 128]
            svc.prompts = SimpleNamespace(
                lock=threading.Lock(),
                entries=[(p_seed, (), seed_ids, pe_bounds_hit, [100])],
                last_reused=0,
            )
            with mock.patch.object(server, "_lcp_chars", wraps=server._lcp_chars) as lcp_spy:
                got2, meta2 = svc._try_shared_prefix_encode(p_query, ())
            self.assertIsNone(got2)
            self.assertIsNone(meta2)
            self.assertEqual(
                lcp_spy.call_count, 1,
                f"shared str deferral must still call _lcp_chars once; got {lcp_spy.call_count}",
            )

    def test_pruned_prompt_encoder_entries_invoke_zero_lcp_chars(self):
        tok = _make_mini_bpe_tokenizer()
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}, clear=False):
            svc = self._make_service(tok)
            shared_body = "prune_test_prefix:\n" + "".join(
                f"line_{i:04d}: shared context status ok value={(i * 17) % 89}\n" for i in range(220)
            )
            p_seed = shared_body + "seed_end_0.\n"
            p_query = shared_body + "query_end_1.\n"
            seed_ids = tok.encode(p_seed, parse_special=True)
            want_ids = tok.encode(p_query, parse_special=True)
            svc._shared_prefix_tok_cache_put(p_seed, (), seed_ids)

            best_lcp = server._lcp_chars(p_seed, p_query)
            pe_margin = max(int(getattr(tok, "max_special_len", 1) or 1) - 1, 0)
            pe_min_need = best_lcp - server._PREFIX_TOK_CACHE_PE_GAP_CHARS
            self.assertGreater(pe_min_need, 1000)

            # All 4 PromptEncoder entries are distinct str objects that MUST be pruned before _cached_lcp:
            # 1) empty pe_bounds
            e_empty = ("unrelated_empty_" + ("x" * (best_lcp + 500)), (), [], [], [])
            # 2) pe_bounds[-1] < pe_min_need
            e_short_bound = ("unrelated_bound_" + ("y" * (best_lcp + 500)), (), [], [100, pe_min_need - 1], [10, 50])
            # 3) len(pe_text) - pe_margin < pe_min_need (even with synthetic high bound)
            short_len = max(1, pe_min_need + pe_margin - 1)
            e_short_len = ("z" * short_len, (), [], [pe_min_need + 50], [50])
            svc.prompts = SimpleNamespace(
                lock=threading.Lock(),
                entries=[e_empty, e_short_bound, e_short_len],
                last_reused=0,
            )

            seen_args: list[str] = []
            orig_lcp = server._lcp_chars

            def spy_lcp(a: str, b: str) -> int:
                seen_args.append(a)
                return orig_lcp(a, b)

            with mock.patch.object(server, "_lcp_chars", side_effect=spy_lcp):
                got, meta = svc._try_shared_prefix_encode(p_query, ())

            self.assertEqual(got, want_ids)
            self.assertIsNotNone(meta)
            # Only p_seed from _shared_prefix_tok_cache was passed to _lcp_chars; 0 PromptEncoder entries were scanned.
            self.assertEqual(len(seen_args), 1)
            self.assertIs(seen_args[0], p_seed)

            # Early-exit test: once PE entry 0 reaches pe_min_need, PE entry 1 (distinct unpruned str) is NOT scanned.
            pe_win_text = str(shared_body + "pe_winner_tail.\n")
            pe_after_text = str(shared_body + "pe_after_tail_should_skip.\n")
            svc.prompts = SimpleNamespace(
                lock=threading.Lock(),
                entries=[
                    (pe_win_text, (), seed_ids, [pe_min_need], [100]),
                    (pe_after_text, (), seed_ids, [pe_min_need + 100], [120]),
                ],
                last_reused=0,
            )
            seen_args.clear()
            with mock.patch.object(server, "_lcp_chars", side_effect=spy_lcp):
                got2, meta2 = svc._try_shared_prefix_encode(p_query, ())
            self.assertIsNone(got2)
            self.assertIsNone(meta2)
            self.assertEqual(len(seen_args), 2)
            self.assertIs(seen_args[0], p_seed)
            self.assertIs(seen_args[1], pe_win_text)

    def test_pruning_equivalence_vs_reference_across_boundary_cases(self):
        tok = _make_mini_bpe_tokenizer()
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}, clear=False):
            svc = self._make_service(tok)
            shared_body = "equiv_prefix_doc:\n" + "".join(
                f"rec_{i:04d}: metric status ok value={(i * 19) % 103}\n" for i in range(220)
            )
            p_seed = shared_body + "seed_branch_alpha.\n"
            p_query = shared_body + "query_branch_beta.\n"
            seed_ids = tok.encode(p_seed, parse_special=True)
            want_ids = tok.encode(p_query, parse_special=True)
            svc._shared_prefix_tok_cache_put(p_seed, (), seed_ids)

            best_lcp = server._lcp_chars(p_seed, p_query)
            gap = server._PREFIX_TOK_CACHE_PE_GAP_CHARS
            pe_min_need = best_lcp - gap
            self.assertGreater(pe_min_need, 2000)

            pe_text_exact = shared_body + "other_branch_gamma.\n"
            pe_text_shorter = shared_body[:pe_min_need + 10] + "short_branch.\n"

            # Matrix of (name, max_special_len, gap_override, query_plain, pe_entries)
            cases = [
                ("empty_pe_entries", 8, gap, (), []),
                ("exact_boundary_below", 8, gap, (), [(pe_text_exact, (), [], [pe_min_need - 1], [1])]),
                ("exact_boundary_equal", 8, gap, (), [(pe_text_exact, (), [], [pe_min_need], [1])]),
                ("exact_boundary_above", 8, gap, (), [(pe_text_exact, (), [], [pe_min_need + 1], [1])]),
                # Margin cuts right around pe_min_need on pe_text_shorter (lcp == pe_min_need + 10):
                # margin=10 -> pe_same - margin == pe_min_need (HIT); margin=11 -> pe_min_need - 1 (MISS).
                ("margin_exact_hit", 11, gap, (), [(pe_text_shorter, (), [], [pe_min_need], [1])]),
                ("margin_exact_miss", 12, gap, (), [(pe_text_shorter, (), [], [pe_min_need], [1])]),
                ("margin_zero", 1, gap, (), [(pe_text_shorter, (), [], [pe_min_need + 10], [1])]),
                # Plain span disagreement before vs after pe_min_need + margin.
                (
                    "plain_diff_blocks_pe",
                    8,
                    gap,
                    ((pe_min_need - 50, pe_min_need - 20),),
                    [(pe_text_exact, (), [], [pe_min_need], [1])],
                ),
                (
                    "plain_agree_allows_pe",
                    8,
                    gap,
                    ((100, 120),),
                    [(pe_text_exact, ((100, 120),), [], [pe_min_need], [1])],
                ),
                (
                    "plain_diff_after_cut_allows_pe",
                    8,
                    gap,
                    ((pe_min_need + 50, pe_min_need + 60),),
                    [(pe_text_exact, (), [], [pe_min_need], [1])],
                ),
                # Mixed multi-entry: empty + short + failing plain + winning entry.
                (
                    "multi_entry_last_wins",
                    8,
                    gap,
                    (),
                    [
                        ("x" * 100, (), [], [], []),
                        (pe_text_exact, (), [], [500, pe_min_need - 1], [1, 2]),
                        (pe_text_exact, ((10, 20),), [], [pe_min_need + 100], [1]),
                        (pe_text_exact, (), [], [pe_min_need + 20], [1]),
                    ],
                ),
                # pe_min_need == 0 and pe_min_need < 0 -> always defer to PromptEncoder (matches baseline pe_best_c=0).
                ("best_lcp_eq_gap", 8, best_lcp, (), []),
                ("best_lcp_lt_gap", 8, best_lcp + 256, (), []),
            ]

            for name, max_sp_len, gap_ov, q_plain, pe_entries in cases:
                with self.subTest(case=name):
                    # When query has plain spans inside shared_body, seed cache entry with matching plain spans
                    # so best_lcp stays unchanged and only the PromptEncoder check varies.
                    svc._shared_prefix_tok_cache.clear()
                    svc._shared_prefix_tok_bytes = 0
                    case_seed_ids = tok.encode(p_seed, parse_special=True, plain=q_plain) if q_plain else seed_ids
                    case_want_ids = tok.encode(p_query, parse_special=True, plain=q_plain) if q_plain else want_ids
                    svc._shared_prefix_tok_cache_put(p_seed, q_plain, case_seed_ids)
                    svc.prompts = SimpleNamespace(
                        lock=threading.Lock(),
                        entries=pe_entries,
                        last_reused=0,
                    )
                    pe_margin = max(max_sp_len - 1, 0)
                    want_defer = self._ref_pe_should_defer(
                        pe_entries, p_query, tuple(sorted(q_plain)), pe_margin, best_lcp, gap_ov
                    )
                    with mock.patch.object(tok, "max_special_len", max_sp_len), \
                         mock.patch.object(server, "_PREFIX_TOK_CACHE_PE_GAP_CHARS", gap_ov):
                        got, meta = svc._try_shared_prefix_encode(p_query, q_plain)
                    if want_defer:
                        self.assertIsNone(got, f"case {name}: expected deferral to PromptEncoder")
                        self.assertIsNone(meta)
                    else:
                        self.assertEqual(got, case_want_ids, f"case {name}: expected cache hit with exact ids")
                        self.assertIsNotNone(meta)

            # Exception inside self.prompts.entries degrades cleanly to cache hit (matching baseline except pass).
            class _BrokenPrompts:
                def __init__(self):
                    self.lock = threading.Lock()
                    self.last_reused = 0

                @property
                def entries(self):
                    raise RuntimeError("boom")

            svc._shared_prefix_tok_cache.clear()
            svc._shared_prefix_tok_bytes = 0
            svc._shared_prefix_tok_cache_put(p_seed, (), seed_ids)
            svc.prompts = _BrokenPrompts()
            got_err, meta_err = svc._try_shared_prefix_encode(p_query, ())
            self.assertEqual(got_err, want_ids)
            self.assertIsNotNone(meta_err)


if __name__ == "__main__":
    unittest.main()
