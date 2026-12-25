"""Unit and protocol tests for warm-resident unread-token coalescing (STRATA_COALESCE_WARM_UNREAD).

Run with stdlib unittest or pytest:
    PYTHONPATH=terminal python3 -m unittest -v serve.test_coalesce_warm_unread
    python3 -m pytest terminal/serve/test_coalesce_warm_unread.py
"""
from __future__ import annotations

import collections
import contextlib
import io
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[1]
if str(TERM_DIR) not in sys.path:
    sys.path.insert(0, str(TERM_DIR))

from serve import server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402
from serve.test_parallel import FakeEngineCase  # noqa: E402


def _make_engine(n: int = 8, *, co_read: int = 1, radix_prefix: int = 0, shared_prefix_mib: int = 0) -> StrataEngine:
    """Create a headless StrataEngine with full slot-picking & coalesce state (no subprocess)."""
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


def _seed_warm_slot(e: StrataEngine, slot: int, tokens: list[int], *, valid: bool = True) -> None:
    """Populate `e.slot_held[slot]` and stamp its epoch identically to BDONE/BYIELD."""
    with e.slot_cv:
        e.slot_held[slot] = list(tokens)
        e._stamp_slot_held_locked(slot, valid=valid)


def _conv_tokens(room: int, length: int, *, offset: int = 0) -> list[int]:
    """Distinct token stream per conversation room (unique first token -> zero cross-room prefix match)."""
    base = 1000 + room * 10000
    return [base + ((i + offset) % 9000) for i in range(length)]


class CoalesceWarmUnreadUnitTests(unittest.TestCase):
    """Fast unit tests for toggle, held-slot unread estimator, budgeting, rollback safety, and logging."""

    def test_toggle_defaults_off_and_validates_capabilities(self):
        e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_WARM_UNREAD", None)
            self.assertFalse(e._coalesce_warm_unread_enabled())
        for raw in ("", "   ", "0", "false", "FALSE", "off", "no", "2", "enabled"):
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": raw}):
                self.assertFalse(e._coalesce_warm_unread_enabled(), f"expected False for {raw!r}")
        for raw in ("1", "true", "TRUE", " True ", "on", "ON", "yes", "Yes"):
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": raw}):
                self.assertTrue(e._coalesce_warm_unread_enabled(), f"expected True for {raw!r}")

        # Requires batch > 1 and co_read == 1 (does NOT require radix_prefix or shared_prefix_mib).
        e_single = _make_engine(n=1, co_read=1)
        e_noco = _make_engine(n=4, co_read=0)
        e_noinfo = _make_engine(n=4, co_read=1)
        e_noinfo.info = None
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}):
            self.assertFalse(e_single._coalesce_warm_unread_enabled())
            self.assertFalse(e_noco._coalesce_warm_unread_enabled())
            self.assertFalse(e_noinfo._coalesce_warm_unread_enabled())

    def test_toggle_honors_engine_auto_flag_and_explicit_override(self):
        e = _make_engine(n=4, co_read=1, radix_prefix=0, shared_prefix_mib=0)
        for auto_val in (1, "1", True):
            e.info["coalesce_warm_unread_auto"] = auto_val
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("STRATA_COALESCE_WARM_UNREAD", None)
                self.assertTrue(e._coalesce_warm_unread_enabled(), f"expected True for auto={auto_val!r}")
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "   "}):
                self.assertTrue(e._coalesce_warm_unread_enabled(), f"expected True for whitespace env, auto={auto_val!r}")
            for raw in ("0", "false", "off", "no"):
                with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": raw}):
                    self.assertFalse(e._coalesce_warm_unread_enabled(), f"explicit {raw!r} must override auto={auto_val!r}")

        for auto_val in (None, 0, "0", False):
            if auto_val is None:
                e.info.pop("coalesce_warm_unread_auto", None)
            else:
                e.info["coalesce_warm_unread_auto"] = auto_val
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("STRATA_COALESCE_WARM_UNREAD", None)
                self.assertFalse(e._coalesce_warm_unread_enabled(), f"expected False for auto={auto_val!r}")

        # Capability checks still gate engine auto-promotion.
        e_single = _make_engine(n=1, co_read=1)
        e_single.info["coalesce_warm_unread_auto"] = 1
        e_noco = _make_engine(n=4, co_read=0)
        e_noco.info["coalesce_warm_unread_auto"] = 1
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_WARM_UNREAD", None)
            self.assertFalse(e_single._coalesce_warm_unread_enabled())
            self.assertFalse(e_noco._coalesce_warm_unread_enabled())

    def test_restart_does_not_carry_stale_coalesce_warm_unread_auto(self):
        self.assertIn("coalesce_warm_unread_auto", StrataEngine._RESTART_FRESH_INFO_KEYS)

        e = _make_engine(n=4, co_read=1)
        e._info_lock = threading.Lock()
        e.spawn = ("missing-executable", [])
        e.close = lambda: None
        e._clear_recent_seqs = lambda **kw: None
        e.info["context"] = 8192
        e.info["coalesce_warm_unread_auto"] = 1

        def fake_init_omitting_auto(self_obj, *_args, **_kwargs):
            self_obj.info = {"batch_slots": 4, "co_read": 1}

        with mock.patch.object(StrataEngine, "__init__", fake_init_omitting_auto), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_WARM_UNREAD", None)
            e.restart(tries=1)
            self.assertNotIn("coalesce_warm_unread_auto", e.info)
            self.assertEqual(e.info["context"], 8192)
            self.assertFalse(e._coalesce_warm_unread_enabled())

        def fake_init_with_auto(self_obj, *_args, **_kwargs):
            self_obj.info = {"batch_slots": 4, "co_read": 1, "coalesce_warm_unread_auto": 1}

        with mock.patch.object(StrataEngine, "__init__", fake_init_with_auto), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_WARM_UNREAD", None)
            e.restart(tries=1)
            self.assertEqual(e.info["coalesce_warm_unread_auto"], 1)
            self.assertTrue(e._coalesce_warm_unread_enabled())

    def test_estimate_held_slot_unread_locked_rules(self):
        e = _make_engine(n=2)
        with e.slot_cv:
            # Empty prompt / empty held / short / mismatched first token / short LCP -> full length (or 0 for empty).
            self.assertEqual(e._estimate_held_slot_unread_locked([], [1] * 200, radix_prefix=False), 0)
            self.assertEqual(e._estimate_held_slot_unread_locked([1] * 200, [], radix_prefix=False), 200)
            self.assertEqual(e._estimate_held_slot_unread_locked([1] * 100, [1] * 100, radix_prefix=True), 100)
            self.assertEqual(e._estimate_held_slot_unread_locked([1] * 200, [1] * 100, radix_prefix=True), 200)
            self.assertEqual(e._estimate_held_slot_unread_locked([2] * 200, [1] * 200, radix_prefix=True), 200)
            short_lcp_held = [1] * 100 + [2] * 200
            short_lcp_prompt = [1] * 100 + [3] * 200
            self.assertEqual(e._estimate_held_slot_unread_locked(short_lcp_prompt, short_lcp_held, radix_prefix=True), 300)

            # Same-room continuation: lcp == len(held) -> exact unread suffix even without radix_prefix.
            held = _conv_tokens(1, 1565)
            prompt = held + [99] * 35
            self.assertEqual(e._estimate_held_slot_unread_locked(prompt, held, radix_prefix=False), 35)

            # Minor tail margin delta (within WAIT_EST_TAIL_MARGIN=16): exact lcp reused.
            held_tail = held[:-10] + [77] * 10
            self.assertEqual(e._estimate_held_slot_unread_locked(prompt, held_tail, radix_prefix=False), 45)

            # Exact replay: clamped to >= 1.
            self.assertEqual(e._estimate_held_slot_unread_locked(held, held, radix_prefix=False), 1)

            # Non-radix mid-history branch MUST conservatively budget full len(prompt) (never checkpoint-step!).
            held_2000 = _conv_tokens(2, 2000)
            branch_1480 = held_2000[:1480] + [88] * 320  # len=1800, lcp=1480 < 2000 - WAIT_EST_TAIL_MARGIN
            self.assertEqual(e._estimate_held_slot_unread_locked(branch_1480, held_2000, radix_prefix=False), 1800)
            self.assertEqual(e._estimate_held_slot_unread_locked(branch_1480, held_2000, radix_prefix=True), 320)

            long_held = _conv_tokens(3, 5000)
            branch_3000 = long_held[:3000] + [88] * 500  # lcp=3000 > WAIT_EST_CHECKPOINT_STEP (2048)
            self.assertEqual(e._estimate_held_slot_unread_locked(branch_3000, long_held, radix_prefix=False), 3500)
            self.assertEqual(e._estimate_held_slot_unread_locked(branch_3000, long_held, radix_prefix=True), 500)

            branch_1500 = long_held[:1500] + [88] * 500
            self.assertEqual(e._estimate_held_slot_unread_locked(branch_1500, long_held, radix_prefix=False), 2000)
            self.assertEqual(e._estimate_held_slot_unread_locked(branch_1500, long_held, radix_prefix=True), 500)

    def test_64_warm_concurrent_turns_coalesce_in_single_wave_only_when_enabled(self):
        """64 warm 1600-tok rooms (35 unread each, not in _recent_seqs) fragment to 9 followers when OFF,
        and coalesce all 63 followers in 1 wave when STRATA_COALESCE_WARM_UNREAD=1."""
        n = 64
        held_len, unread = 1565, 35
        helds = [_conv_tokens(r, held_len) for r in range(n)]
        prompts = [helds[r] + [500000 + r * 100 + j for j in range(unread)] for r in range(n)]

        def run_wave(env_val: str | None):
            e = _make_engine(n=n, co_read=1)
            for r in range(n):
                _seed_warm_slot(e, r, helds[r])
            # Leader owns slot 0 (already claimed before _coalesce).
            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.active_decode_slots.add(0)

            now = time.monotonic()
            e.arrivals.extend([now] * n)
            waiter_cancels = [threading.Event() for _ in range(n - 1)]
            # e[0] is full 1600 (simulating RECENT_SEQ_MAX=8 / STRATA_ADMIT_LONG_PREFIX_EST=0 misses).
            for idx in range(1, n):
                e.wait_lens.append([len(prompts[idx]), now, True, prompts[idx], waiter_cancels[idx - 1]])

            sent = []
            e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

            pick_calls = 0
            orig_pick = e.pick_slot

            def spy_pick(p):
                nonlocal pick_calls
                pick_calls += 1
                return orig_pick(p)

            buf = io.StringIO()
            with mock.patch.object(e, "pick_slot", side_effect=spy_pick), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                 mock.patch.dict(os.environ, {}, clear=False), \
                 contextlib.redirect_stdout(buf):
                if env_val is None:
                    os.environ.pop("STRATA_COALESCE_WARM_UNREAD", None)
                    picked = e._coalesce(threading.Event(), prompts[0], skip_wait=True)
                else:
                    os.environ["STRATA_COALESCE_WARM_UNREAD"] = env_val
                    picked = e._coalesce(threading.Event(), prompts[0], skip_wait=True, lead_unread=unread)
            return picked, sent, pick_calls, buf.getvalue(), waiter_cancels, e

        # Default OFF (unset) and explicit "0": 1600 + 9*1600 = 16000 <= 16384; 10th overflows.
        for off_val in (None, "0"):
            picked, sent, _, log_out, _, _ = run_wave(off_val)
            self.assertEqual(picked, 9, f"expected 9 followers when OFF ({off_val!r}), got {picked}")
            self.assertEqual(len(sent), 9)
            self.assertIn(
                "[strata] coalesce: 9 waiting prompt(s) (14400 tokens) read with this request's 1600",
                log_out,
            )

        # Opt-in ON: 35 + 63*35 = 2240 <= 16384 -> all 63 followers picked in 1 wave!
        picked_on, sent_on, pick_calls_on, log_on, cancels_on, eng_on = run_wave("1")
        self.assertEqual(picked_on, 63)
        self.assertEqual(len(sent_on), 63)
        self.assertEqual([slot for slot, _ in sent_on], list(range(1, n)))
        # Cand slot peeked once per candidate and reused without calling pick_slot a second time.
        self.assertEqual(pick_calls_on, 63)
        self.assertIn(
            "[strata] coalesce: 63 waiting prompt(s) (2205 unread/100800 total tokens) "
            "read with this request's 35 unread/1600 total",
            log_on,
        )
        for idx, c in enumerate(cancels_on, start=1):
            self.assertEqual(getattr(c, "_strata_preslot", None), idx)
            self.assertTrue(getattr(c, "_strata_co", False))
            self.assertTrue(eng_on.slot_busy[idx])

    def test_cold_prompts_obey_full_budget_and_rejected_slots_stay_untouched(self):
        """Cold prompts still obey full len(prompt) budget; budget-rejected candidates leave slot_held & slot state intact."""
        n = 16
        prompts = [_conv_tokens(r, 1600) for r in range(n)]
        e = _make_engine(n=n, co_read=1)
        # Populate unrelated held tokens in slots 1..15 to prove rejection never wipes slot_held!
        unrelated_held = [_conv_tokens(100 + r, 500) for r in range(n)]
        for r in range(n):
            _seed_warm_slot(e, r, unrelated_held[r])
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)

        now = time.monotonic()
        e.arrivals.extend([now] * n)
        cancels = [threading.Event() for _ in range(n - 1)]
        for idx in range(1, n):
            e.wait_lens.append([len(prompts[idx]), now, True, prompts[idx], cancels[idx - 1]])

        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(threading.Event(), prompts[0], skip_wait=True)

        # Cold budget: 1600 + 9*1600 = 16000 <= 16384; followers 10..15 rejected.
        self.assertEqual(picked, 9)
        self.assertEqual(len(sent), 9)
        picked_slots = {slot for slot, _ in sent}
        self.assertEqual(len(picked_slots), 9)

        # Rejected followers must not have preslots or _strata_co set.
        for c in cancels[9:]:
            self.assertIsNone(getattr(c, "_strata_preslot", None))
            self.assertFalse(getattr(c, "_strata_co", False))

        # Every unpicked slot must remain completely untouched (busy=False, claims/active/live/held intact).
        unpicked_slots = set(range(1, n)) - picked_slots
        self.assertEqual(len(unpicked_slots), 6)
        for b in unpicked_slots:
            self.assertFalse(e.slot_busy[b])
            self.assertNotIn(b, e.slot_claims)
            self.assertNotIn(b, e.active_decode_slots)
            self.assertIsNone(e.slot_live[b])
            self.assertEqual(e.slot_held[b], unrelated_held[b])

    def test_mixed_warm_and_cold_burst_budgets_each_appropriately(self):
        """Warm lead + cold 10K (fits) + cold 10K (rejected) + warm followers (all fit)."""
        e = _make_engine(n=10, co_read=1)
        lead_held = _conv_tokens(0, 1565)
        lead_prompt = lead_held + [900001 + j for j in range(35)]
        _seed_warm_slot(e, 0, lead_held)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)

        cold1 = _conv_tokens(50, 10000)
        cold2 = _conv_tokens(51, 10000)
        warm_prompts = []
        for s in range(3, 8):
            h = _conv_tokens(s, 1565)
            _seed_warm_slot(e, s, h)
            warm_prompts.append(h + [910000 + s * 100 + j for j in range(35)])

        now = time.monotonic()
        e.arrivals.extend([now] * 8)
        c_cold1, c_cold2 = threading.Event(), threading.Event()
        c_warms = [threading.Event() for _ in warm_prompts]
        e.wait_lens = [
            [len(cold1), now, True, cold1, c_cold1],
            [len(cold2), now, True, cold2, c_cold2],
            *[[len(wp), now, True, wp, cw] for wp, cw in zip(warm_prompts, c_warms)],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True, lead_unread=35)

        # 35 (lead) + 10000 (cold1) + 5*35 (warms) = 10210 <= 16384; cold2 (20035 > 16384) rejected.
        self.assertEqual(picked, 6)
        self.assertIsNotNone(getattr(c_cold1, "_strata_preslot", None))
        self.assertIsNone(getattr(c_cold2, "_strata_preslot", None))
        for cw in c_warms:
            self.assertIsNotNone(getattr(cw, "_strata_preslot", None))

    def test_decode_cap_and_parked_recent_seq_linear_continuation(self):
        """COALESCE_DECODE_CAP checks lead_eff when ON; both lead and follower strictly match parked
        _recent_seqs linear continuations (empty slot_held) while ignoring optimistic waiter e[0]."""
        e = _make_engine(n=6, co_read=1)
        lead_held = _conv_tokens(0, 1565)
        lead_prompt = lead_held + [800001 + j for j in range(35)]
        e._record_recent_seq(lead_held, len(lead_held))
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)

        # Follower 1: empty slot_held, parked linear continuation in _recent_seqs (40 unread).
        f1_parked = _conv_tokens(1, 1560)
        f1_prompt = f1_parked + [801000 + j for j in range(40)]
        e._record_recent_seq(f1_parked, 1500)
        # Follower 2: warm slot 2 with 45 unread.
        f2_held = _conv_tokens(2, 1555)
        f2_prompt = f2_held + [802000 + j for j in range(45)]
        _seed_warm_slot(e, 2, f2_held)
        # Follower 3: cold 1600-tok prompt with optimistic e[0]=20 -> e[0] MUST be ignored -> 1600 > 512 -> rejected!
        f3_prompt = _conv_tokens(3, 1600)

        now = time.monotonic()
        e.arrivals.extend([now] * 4)
        c1, c2, c3 = threading.Event(), threading.Event(), threading.Event()
        e.wait_lens = [
            [len(f1_prompt), now, True, f1_prompt, c1],
            [len(f2_prompt), now, True, f2_prompt, c2],
            [20, now, True, f3_prompt, c3],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        # Default OFF with COALESCE_DECODE_CAP=512: len(lead_prompt)=1600 >= 256 -> returns 0.
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "0"}), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(threading.Event(), lead_prompt, skip_wait=True), 0)
        self.assertEqual(sent, [])

        # Opt-in ON with lead_unread=None: strict helper yields 35 (< 256); picks f1 (parked 40) + f2 (held 45),
        # and rejects f3 (full 1600 despite e[0]=20).
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True)
        self.assertEqual(picked, 2)
        self.assertIsNotNone(getattr(c1, "_strata_preslot", None))
        self.assertEqual(getattr(c2, "_strata_preslot", None), 2)
        self.assertIsNone(getattr(c3, "_strata_preslot", None))

        # Cold lead (no _recent_seqs hit, no lead_unread) with COALESCE_DECODE_CAP=512 still returns 0 even when ON!
        cold_lead = _conv_tokens(99, 1600)
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(threading.Event(), cold_lead, skip_wait=True), 0)

    def test_combined_with_shared_prefix_uses_tighter_warm_unread_bound(self):
        """When both STRATA_COALESCE_SHARED_PREFIX=1 and STRATA_COALESCE_WARM_UNREAD=1 are enabled,
        eff_lead and eff_follower take min(shared suffix, warm unread)."""
        e = _make_engine(n=6, co_read=1, radix_prefix=1, shared_prefix_mib=64)
        shared = [(i % 200) + 10 for i in range(4000)]
        lead_held = shared + [300 + (i % 50) for i in range(2950)]
        lead_prompt = lead_held + [901] * 50  # 7000 total; shared suffix=3000, warm unread=50
        f_sh_held = shared + [400 + (i % 50) for i in range(2960)]
        f_sh_prompt = f_sh_held + [902] * 40  # 7000 total; shared suffix=3000, warm unread=40
        f_ns_held = _conv_tokens(2, 5000)
        f_ns_prompt = f_ns_held + [903] * 60  # 5060 total; non-shared, warm unread=60

        _seed_warm_slot(e, 0, lead_held)
        _seed_warm_slot(e, 1, f_sh_held)
        _seed_warm_slot(e, 2, f_ns_held)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)

        now = time.monotonic()
        e.arrivals.extend([now] * 3)
        c_sh, c_ns = threading.Event(), threading.Event()
        e.wait_lens = [
            [len(f_sh_prompt), now, True, f_sh_prompt, c_sh],
            [len(f_ns_prompt), now, True, f_ns_prompt, c_ns],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        # With COALESCE_TOKENS=256: shared-prefix alone would budget 3000 + 3000 = 6000 > 256 (0 picked);
        # with warm_unread ALSO on: eff_lead=50, eff_sh=40, eff_ns=60 -> total 150 <= 256 -> BOTH picked!
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1", "STRATA_COALESCE_WARM_UNREAD": "0"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 256), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(threading.Event(), lead_prompt, skip_wait=True), 0)

        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1", "STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 256), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             contextlib.redirect_stdout(buf):
            picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True, lead_unread=50)
        self.assertEqual(picked, 2)
        self.assertEqual([s for s, _ in sent], [1, 2])
        self.assertIn("read with this request's 50 suffix/7000 total", buf.getvalue())

    def test_stale_slot_held_epoch_and_multimodal_invalid_fallback_to_full_budget(self):
        """After _clear_recent_seqs() / _note_cvec() flip / valid=False multimodal stamp,
        _valid_slot_held_locked returns () and both lead & followers charge full len(prompt)."""
        helds = [_conv_tokens(r, 1565) for r in range(6)]
        prompts = [helds[r] + [600000 + r * 100 + j for j in range(35)] for r in range(6)]

        def run_invalidated(invalidate):
            e = _make_engine(n=6, co_read=1)
            e._note_cvec(0)
            for r in range(6):
                _seed_warm_slot(e, r, helds[r])
            e._record_recent_seq(helds[0], len(helds[0]))
            invalidate(e)

            with e.slot_cv:
                lead_held = e._valid_slot_held_locked(0)
                lead_unread = e._estimate_held_slot_unread_locked(prompts[0], lead_held, radix_prefix=False)
                self.assertEqual(lead_held, ())
                self.assertEqual(lead_unread, len(prompts[0]))

            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.active_decode_slots.add(0)
            now = time.monotonic()
            e.arrivals.extend([now] * 6)
            cancels = [threading.Event() for _ in range(5)]
            for idx in range(1, 6):
                e.wait_lens.append([len(prompts[idx]), now, True, prompts[idx], cancels[idx - 1]])
            sent = []
            e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

            # Tight budget (1024 < 1600): if stale slot_held were trusted (35*6=210), all 5 would pick;
            # because epoch is invalidated, 0 must be picked!
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                 mock.patch.object(server, "COALESCE_TOKENS", 1024), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                picked_tight = e._coalesce(threading.Event(), prompts[0], skip_wait=True, lead_unread=lead_unread)
            self.assertEqual(picked_tight, 0)
            self.assertEqual(sent, [])

            # COALESCE_DECODE_CAP=512 must NOT be bypassed either (lead_eff=1600 >= 256 -> returns 0).
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_DECODE_CAP", 512), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                picked_cap = e._coalesce(threading.Event(), prompts[0], skip_wait=True, lead_unread=lead_unread)
            self.assertEqual(picked_cap, 0)
            self.assertEqual(sent, [])

        # Case 1: flush_cache / _clear_recent_seqs bumps _slot_hint_epoch.
        run_invalidated(lambda eng: eng._clear_recent_seqs())
        # Case 2: cvec flip bumps _slot_hint_epoch and clears _recent_seqs.
        run_invalidated(lambda eng: eng._note_cvec(1))
        # Case 3: multimodal slots stamped with valid=False (_slot_held_epoch[slot] = -1).
        def mark_multimodal(eng):
            eng._recent_seqs.clear()
            with eng.slot_cv:
                for r in range(6):
                    eng._stamp_slot_held_locked(r, valid=False)
        run_invalidated(mark_multimodal)

    def test_branched_prompts_budget_full_length_without_radix_and_discount_with_radix(self):
        """Non-radix branched prompts (held len 2000, branch len 1800, lcp=1480) MUST conservatively
        budget full 1800 tokens (never over-coalescing beyond COALESCE_TOKENS even when _estimate_waiter_unread
        / e[0] returns an optimistic smaller estimate); radix_prefix=True still permits lcp discounting."""
        n = 32
        helds = [_conv_tokens(r, 2000) for r in range(n)]
        # Branch at token 1480 (< 2000 - WAIT_EST_TAIL_MARGIN), total length 1800.
        branches = [helds[r][:1480] + [600000 + r * 1000 + j for j in range(320)] for r in range(n)]

        def run_branch_wave(*, radix_prefix: int):
            e = _make_engine(n=n, co_read=1, radix_prefix=radix_prefix)
            for r in range(n):
                _seed_warm_slot(e, r, helds[r])
                # Record with prompt_len=1490 (simulating Turn 1 prompt=1490 + reply=510 -> held=2000):
                # _estimate_waiter_unread() sees lcp=1480 >= 1490-16 and returns 320 for queue ordering!
                e._record_recent_seq(helds[r], 1490)
            # Confirm queue-ordering _estimate_waiter_unread() stays untouched (returns 320 on recent entries).
            self.assertEqual(e._estimate_waiter_unread(branches[-1]), 320)

            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.active_decode_slots.add(0)
            now = time.monotonic()
            e.arrivals.extend([now] * n)
            cancels = [threading.Event() for _ in range(n - 1)]
            # Put optimistic e[0]=320 in wait_lens (as _take_control would from _estimate_waiter_unread).
            for idx in range(1, n):
                e.wait_lens.append([320, now, True, branches[idx], cancels[idx - 1]])
            sent = []
            e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

            with e.slot_cv:
                lead_unread = e._estimate_coalesce_warm_unread_locked(
                    branches[0], cvec=None, cand_slot=0, radix_prefix=bool(radix_prefix),
                )
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                picked = e._coalesce(threading.Event(), branches[0], skip_wait=True, lead_unread=lead_unread)
            return lead_unread, picked, sent

        # Non-radix (e.g. GDN / linear recurrent cache): each branch MUST budget full 1800 ->
        # 1800 + 8 * 1800 = 16200 <= 16384, 9th overflows (18000 > 16384) -> exactly 8 followers!
        lead_nr, picked_nr, sent_nr = run_branch_wave(radix_prefix=0)
        self.assertEqual(lead_nr, 1800)
        self.assertEqual(picked_nr, 8)
        self.assertEqual(len(sent_nr), 8)

        # Also verify lead_unread=None on a non-radix >2048 branch (lcp=3000) does NOT use checkpoint rounding!
        e_chk = _make_engine(n=6, co_read=1, radix_prefix=0)
        long_helds = [_conv_tokens(r, 5000) for r in range(6)]
        long_branches = [long_helds[r][:3000] + [650000 + r * 1000 + j for j in range(500)] for r in range(6)]
        for r in range(6):
            _seed_warm_slot(e_chk, r, long_helds[r])
            e_chk._record_recent_seq(long_helds[r], 4500)
        # Queue-ordering _estimate_waiter_unread still uses WAIT_EST_CHECKPOINT_STEP (3500 - 2048 = 1452).
        self.assertEqual(e_chk._estimate_waiter_unread(long_branches[0]), 3500 - 2048)
        e_chk.slot_busy[0] = True
        e_chk.slot_claims.add(0)
        e_chk.active_decode_slots.add(0)
        now = time.monotonic()
        e_chk.arrivals.extend([now] * 6)
        e_chk.wait_lens = [[1452, now, True, long_branches[idx], threading.Event()] for idx in range(1, 6)]
        e_chk._send_bco = lambda slot, prompt, payload_bytes=None: None
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 8000), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            # Budget 8000: full 3500 + 3500 = 7000 <= 8000 (1 follower), 3rd would be 10500 > 8000!
            # (If checkpoint rounding 1452 were used, all 5 would have fit: 6 * 1452 = 8712 -> 4 followers!)
            self.assertEqual(e_chk._coalesce(threading.Event(), long_branches[0], skip_wait=True), 1)

        # Radix prefix tree (radix_prefix=1): arbitrary lcp >= WAIT_EST_MIN_LCP IS genuinely reusable ->
        # 320 + 31 * 320 = 10240 <= 16384 -> all 31 followers coalesce in 1 wave!
        lead_rx, picked_rx, sent_rx = run_branch_wave(radix_prefix=1)
        self.assertEqual(lead_rx, 320)
        self.assertEqual(picked_rx, 31)
        self.assertEqual(len(sent_rx), 31)

    def test_compact_recent_seq_entry_strict_linear_vs_branch_rules(self):
        """Under STRATA_ADMIT_LONG_PREFIX_EST=1 (>8192 tokens -> _RecentSeqEntry), strict helper discounts
        linear continuations and conservatively budgets full prompt on mid-sequence branches (unless radix_prefix)."""
        e = _make_engine(n=4, co_read=1, radix_prefix=0)
        seq = _conv_tokens(1, 10000)
        with mock.patch.object(server, "ADMIT_LONG_PREFIX_EST", True):
            entry = e._record_recent_seq(seq, 9000)
            self.assertIsInstance(entry, server._RecentSeqEntry)
            lin_prompt = seq + [999001 + j for j in range(40)]
            branch_prompt = seq[:9000] + [999501 + j for j in range(200)]  # lcp=9000 == prompt_len, < seq_len-16
            with e.slot_cv:
                self.assertEqual(
                    e._estimate_coalesce_warm_unread_locked(lin_prompt, cand_slot=0, radix_prefix=False),
                    40,
                )
                self.assertEqual(
                    e._estimate_coalesce_warm_unread_locked(branch_prompt, cand_slot=0, radix_prefix=False),
                    len(branch_prompt),
                )
                self.assertEqual(
                    e._estimate_coalesce_warm_unread_locked(branch_prompt, cand_slot=0, radix_prefix=True),
                    200,
                )

    def test_unconfirmed_warm_preslots_recoalesce_and_respect_bcok_and_epoch(self):
        """If engine does not emit BCOK for tail warm followers, the next wave re-coalesces them via retry_slot
        without leaking slots; BCOK-confirmed slots are never re-sent; epoch bump falls back to full length."""
        e = _make_engine(n=6, co_read=1)
        helds = [_conv_tokens(r, 1565) for r in range(6)]
        prompts = [helds[r] + [750000 + r * 100 + j for j in range(35)] for r in range(6)]
        for r in range(6):
            _seed_warm_slot(e, r, helds[r])
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)

        now = time.monotonic()
        e.arrivals.extend([now] * 6)
        c0 = threading.Event()
        cancels = [threading.Event() for _ in range(5)]  # followers 1..5
        for idx in range(1, 6):
            e.wait_lens.append([len(prompts[idx]), now, True, prompts[idx], cancels[idx - 1]])

        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        # Wave 1: picks all 5 warm followers into preslots 1..5, saving _strata_warm_unread_est=35.
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_w1 = e._coalesce(c0, prompts[0], skip_wait=True, lead_unread=35)
        self.assertEqual(picked_w1, 5)
        self.assertEqual([s for s, _ in sent], [1, 2, 3, 4, 5])
        self.assertEqual(len(e.active_decode_slots), 6)

        # Simulate engine emitting BCOK only for slots 1 & 2, skipping tail slots 3, 4, 5.
        # Follower 3 leaves wait_lens to become Wave 2's leader (its slot 3 is not in slot_co_ok).
        with e.slot_cv:
            e.slot_co_ok.add(1)
            e.slot_co_ok.add(2)
            e.wait_lens = [item for item in e.wait_lens if item[4] is not cancels[2]]
        sent.clear()

        # Wave 2: leader (follower 3, lead_unread=35) MUST re-coalesce unconfirmed slots 4 & 5 via retry_slot
        # even when active_decode_slots is full (6/6) and COALESCE_TOKENS=512, while skipping BCOK'd 1 & 2!
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_w2 = e._coalesce(cancels[2], prompts[3], skip_wait=True, lead_unread=35)
        self.assertEqual(picked_w2, 2)
        self.assertEqual([s for s, _ in sent], [4, 5])
        self.assertEqual(len(e.active_decode_slots), 6)

        # Confirm slots 4 & 5 via BCOK -> subsequent _coalesce() must NOT re-BCO them!
        sent.clear()
        with e.slot_cv:
            e.slot_co_ok.add(4)
            e.slot_co_ok.add(5)
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(cancels[2], prompts[3], skip_wait=True, lead_unread=35), 0)
        self.assertEqual(sent, [])

        # Unconfirm slot 5 and bump _slot_hint_epoch -> saved _strata_warm_unread_est is now stale,
        # so slot 5 falls back to full 1600 (> 512) and is NOT re-coalesced under tight budget!
        with e.slot_cv:
            e.slot_co_ok.discard(5)
        e._clear_recent_seqs()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(cancels[2], prompts[3], skip_wait=True, lead_unread=35), 0)
        self.assertEqual(sent, [])

    def test_out_of_int32_token_does_not_raise_overflow_or_corrupt_slots(self):
        """Follower/lead prompts containing >INT32_MAX ints must not raise OverflowError or corrupt slots."""
        e = _make_engine(n=4, co_read=1)
        huge = (1 << 31) + 5
        held0 = _conv_tokens(0, 1565)
        held1 = _conv_tokens(1, 1565)
        held2 = _conv_tokens(2, 1565)
        _seed_warm_slot(e, 0, held0)
        _seed_warm_slot(e, 1, held1)
        _seed_warm_slot(e, 2, held2)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)

        p0 = held0 + [huge] * 35
        p1 = held1 + [huge] * 35
        p2 = held2 + [huge] * 35
        with e.slot_cv:
            self.assertEqual(e._estimate_held_slot_unread_locked(p1, held1, radix_prefix=False), 35)

        now = time.monotonic()
        e.arrivals.extend([now] * 3)
        c1, c2 = threading.Event(), threading.Event()
        e.wait_lens = [
            [len(p1), now, True, p1, c1],
            [len(p2), now, True, p2, c2],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(threading.Event(), p0, skip_wait=True, lead_unread=35)
        self.assertEqual(picked, 2)
        self.assertEqual([s for s, _ in sent], [1, 2])
        self.assertEqual(e.slot_claims, {0, 1, 2})
        self.assertFalse(e.slot_busy[3])

    def test_compact_recent_seq_hashes_computed_outside_slot_cv_lock(self):
        """With compact `_RecentSeqEntry` items, `_coalesce()` must compute `_hash_token_blocks`
        only while `slot_cv` is NOT held (both for lead and followers), and clear lead's cache."""

        class TrackingCondition:
            def __init__(self):
                self._cv = threading.Condition()
                self.held = 0

            def __enter__(self):
                self._cv.__enter__()
                self.held += 1
                return self

            def __exit__(self, *args):
                self.held -= 1
                return self._cv.__exit__(*args)

            def wait(self, timeout=None):
                self.held -= 1
                try:
                    return self._cv.wait(timeout=timeout)
                finally:
                    self.held += 1

            def notify_all(self):
                return self._cv.notify_all()

            def notify(self, n=1):
                return self._cv.notify(n)

        n = 5
        e = _make_engine(n=n, co_read=1)
        tracker_cv = TrackingCondition()
        e.slot_cv = tracker_cv

        seqs = [_conv_tokens(r, 10000) for r in range(n)]
        prompts = [seqs[r] + [880000 + r * 100 + j for j in range(40)] for r in range(n)]
        with mock.patch.object(server, "ADMIT_LONG_PREFIX_EST", True):
            for r in range(n):
                entry = e._record_recent_seq(seqs[r], 9500)
                self.assertIsInstance(entry, server._RecentSeqEntry)

        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        now = time.monotonic()
        e.arrivals.extend([now] * n)
        lead_cancel = threading.Event()
        cancels = [threading.Event() for _ in range(n - 1)]
        for idx in range(1, n):
            e.wait_lens.append([len(prompts[idx]), now, True, prompts[idx], cancels[idx - 1]])
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        hash_lock_states: list[bool] = []
        orig_hash = StrataEngine._hash_token_blocks

        def spy_hash(tok_mv, block_size, max_blocks=None):
            hash_lock_states.append(tracker_cv.held > 0)
            return orig_hash(tok_mv, block_size, max_blocks=max_blocks)

        with mock.patch.object(server, "ADMIT_LONG_PREFIX_EST", True), \
             mock.patch.object(e, "_hash_token_blocks", side_effect=spy_hash), \
             mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(lead_cancel, prompts[0], skip_wait=True)

        self.assertEqual(picked, n - 1)
        self.assertEqual(len(sent), n - 1)
        self.assertGreaterEqual(len(hash_lock_states), n)
        self.assertFalse(any(hash_lock_states), f"_hash_token_blocks called under slot_cv: {hash_lock_states}")
        self.assertIsNone(getattr(lead_cancel, "_strata_warm_hash_cache", None))

        # Releasing preslots / cancelling cleans up follower hash caches too.
        for c in cancels:
            self.assertIsNotNone(getattr(c, "_strata_warm_hash_cache", None))
            e._release_preslot(c)
            self.assertIsNone(getattr(c, "_strata_warm_hash_cache", None))

    def test_retry_slot_epoch_recompute_writes_back_and_reuses_cache(self):
        """After an epoch bump, retry_slot recomputes f_unread, writes back _strata_warm_unread_est and
        _strata_warm_unread_epoch, and a subsequent wave at the same epoch reuses the cache without recomputing."""
        e = _make_engine(n=4, co_read=1)
        helds = [_conv_tokens(r, 1565) for r in range(4)]
        prompts = [helds[r] + [760000 + r * 100 + j for j in range(35)] for r in range(4)]
        for r in range(4):
            _seed_warm_slot(e, r, helds[r])
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)

        now = time.monotonic()
        e.arrivals.extend([now] * 4)
        c0 = threading.Event()
        c1, c2, c3 = threading.Event(), threading.Event(), threading.Event()
        e.wait_lens = [
            [len(prompts[1]), now, True, prompts[1], c1],
            [len(prompts[2]), now, True, prompts[2], c2],
            [len(prompts[3]), now, True, prompts[3], c3],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        # Wave 1 (epoch 0): picks followers 1, 2, 3 into preslots 1, 2, 3 with est=35, epoch=0.
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(c0, prompts[0], skip_wait=True, lead_unread=35), 3)
        self.assertEqual(c2._strata_warm_unread_est, 35)
        self.assertEqual(c2._strata_warm_unread_epoch, 0)
        self.assertEqual(c3._strata_warm_unread_est, 35)
        self.assertEqual(c3._strata_warm_unread_epoch, 0)

        # Follower 1 becomes Wave 2 leader; bump epoch via _clear_recent_seqs() (epoch -> 1).
        # Record fresh _recent_seqs for follower 2 (45 unread) and leave follower 3 cold (1600 unread).
        with e.slot_cv:
            e.wait_lens = [item for item in e.wait_lens if item[4] is not c1]
        e._clear_recent_seqs()
        e._record_recent_seq(helds[2][:-10], len(helds[2][:-10]))
        cur_ep = e._slot_hint_epoch
        self.assertEqual(cur_ep, 1)

        est_calls = 0
        orig_est = e._estimate_coalesce_warm_unread_locked

        def spy_est(*args, **kwargs):
            nonlocal est_calls
            est_calls += 1
            return orig_est(*args, **kwargs)

        sent.clear()
        with mock.patch.object(e, "_estimate_coalesce_warm_unread_locked", side_effect=spy_est), \
             mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_w2 = e._coalesce(c1, prompts[1], skip_wait=True, lead_unread=35)
        self.assertEqual(picked_w2, 1)
        self.assertEqual([s for s, _ in sent], [2])
        self.assertEqual(est_calls, 2)
        self.assertEqual(c2._strata_warm_unread_est, 45)
        self.assertEqual(c2._strata_warm_unread_epoch, cur_ep)
        self.assertEqual(c3._strata_warm_unread_est, len(prompts[3]))
        self.assertEqual(c3._strata_warm_unread_epoch, cur_ep)

        # Wave 3 at the SAME epoch: both c2 (warm) and c3 (cold) reuse cached estimates with 0 recomputation.
        est_calls = 0
        sent.clear()
        with mock.patch.object(e, "_estimate_coalesce_warm_unread_locked", side_effect=spy_est), \
             mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_w3 = e._coalesce(c1, prompts[1], skip_wait=True, lead_unread=35)
        self.assertEqual(picked_w3, 1)
        self.assertEqual([s for s, _ in sent], [2])
        self.assertEqual(est_calls, 0)

    def test_warm_hash_cache_cleared_on_take_control_cancel_and_preslot_without_slot(self):
        e = _make_engine(n=2, co_read=1)
        seq = _conv_tokens(1, 10000)
        prompt = seq + [12345] * 40
        c_no_slot = threading.Event()
        got = e._get_prompt_compact_hashes(prompt, len(seq), 40, cache_obj=c_no_slot)
        self.assertIsNotNone(got)
        self.assertIsNotNone(c_no_slot._strata_warm_hash_cache)
        e._release_preslot(c_no_slot)
        self.assertIsNone(c_no_slot._strata_warm_hash_cache)

        c_cancel = threading.Event()
        e._get_prompt_compact_hashes(prompt, len(seq), 40, cache_obj=c_cancel)
        self.assertIsNotNone(c_cancel._strata_warm_hash_cache)
        c_cancel.set()
        e.ctl.acquire()
        try:
            gen = e._take_control(c_cancel, len(prompt), new=True, prompt=prompt)
            with self.assertRaises(StopIteration) as stop:
                while True:
                    next(gen)
            self.assertIs(stop.exception.value, False)
        finally:
            e.ctl.release()
        self.assertIsNone(c_cancel._strata_warm_hash_cache)

    def test_warm_hash_cache_atomic_read_survives_concurrent_clear(self):
        """Clearing `_strata_warm_hash_cache` immediately on read or from a racing thread must never raise."""
        e = _make_engine(n=2, co_read=1)
        seq = _conv_tokens(1, 10000)
        prompt = seq + [54321] * 40
        expected_pmv, expected_hashes = e._get_prompt_compact_hashes(prompt, len(seq), 40, cache_obj=None)

        # 1) Deterministic TOCTOU probe: clear the attribute on the very first read of `_strata_warm_hash_cache`.
        class ClearingOnRead:
            def __init__(self):
                self._val = None
                self.reads = 0

            @property
            def _strata_warm_hash_cache(self):
                self.reads += 1
                val = self._val
                if val is not None:
                    self._val = None
                return val

            @_strata_warm_hash_cache.setter
            def _strata_warm_hash_cache(self, v):
                self._val = v

        probe = ClearingOnRead()
        e._get_prompt_compact_hashes(prompt, len(seq), 40, cache_obj=probe)
        self.assertIsNotNone(probe._val)
        with mock.patch.object(e, "_hash_token_blocks", side_effect=AssertionError("should hit atomic cache")):
            got_pmv, got_hashes = e._get_prompt_compact_hashes(prompt, len(seq), 40, cache_obj=probe)
        self.assertEqual(bytes(got_pmv), bytes(expected_pmv))
        self.assertEqual(bytes(got_hashes), bytes(expected_hashes))
        self.assertIsNone(probe._val)
        self.assertEqual(probe.reads, 2)  # 1 miss on initial populate + 1 atomic hit read

        # 2) Real concurrent stress: one thread repeatedly clears while another reads/repopulates.
        shared = threading.Event()
        stop_evt = threading.Event()
        errors: list[Exception] = []

        def clearer():
            try:
                while not stop_evt.is_set():
                    StrataEngine._clear_warm_hash_cache(shared)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=clearer)
        t.start()
        try:
            for _ in range(200):
                res = e._get_prompt_compact_hashes(prompt, len(seq), 40, cache_obj=shared)
                self.assertIsNotNone(res)
                self.assertEqual(len(res[0]), len(expected_pmv))
                self.assertEqual(len(res[1]), len(expected_hashes))
        finally:
            stop_evt.set()
            t.join(timeout=5.0)
        self.assertEqual(errors, [])
        StrataEngine._clear_warm_hash_cache(shared)
        self.assertIsNone(shared._strata_warm_hash_cache)


class CoalesceWarmUnreadProtocolTests(FakeEngineCase):
    """End-to-end generate_batched() tests verifying lead_held_unread capture and Default-OFF spy compatibility."""

    def test_generate_batched_captures_lead_slot_held_before_clear_and_keeps_off_call_signature(self):
        self.start(slots=6, more=("--co-read", "--ctx", "32768", "--bintok"))

        # Populate warm slot_held on all 6 slots (simulating completed Turn 1 across 6 conversations).
        held_len, unread = 1565, 35
        helds = [_conv_tokens(r, held_len) for r in range(6)]
        prompts = [helds[r] + [700000 + r * 100 + j for j in range(unread)] for r in range(6)]
        with self.engine.slot_cv:
            for r in range(6):
                self.engine.slot_held[r] = list(helds[r])
                self.engine._stamp_slot_held_locked(r)
                self.engine.slot_used[r] = time.monotonic()

        # 1) Default-OFF: generate_batched() MUST invoke _coalesce(cancel, prompt, skip_wait=...) WITHOUT lead_unread kwarg,
        # preserving 100% compatibility with existing 3-arg spy_coalesce mocks in test_parallel.py.
        off_calls = []
        orig_coalesce = self.engine._coalesce

        def strict_3arg_spy(cancel, lead_prompt, skip_wait=False):
            off_calls.append((len(lead_prompt), skip_wait))
            return orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait)

        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(self.engine, "_coalesce", side_effect=strict_3arg_spy), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            os.environ.pop("STRATA_COALESCE_WARM_UNREAD", None)
            # Mark slot 1 busy briefly so request 0 enters batched path instead of solo GEN.
            with self.engine.slot_cv:
                self.engine.slot_busy[1] = True
                self.engine.slot_claims.add(1)
            try:
                toks = [t for t in self.engine.generate_batched(prompts[0], 4, {}, threading.Event()) if t is not None]
            finally:
                with self.engine.slot_cv:
                    self.engine.slot_busy[1] = False
                    self.engine.slot_claims.discard(1)
        self.assertTrue(len(toks) > 0)
        self.assertEqual(len(off_calls), 1)

        # 2) Opt-in STRATA_COALESCE_WARM_UNREAD=1: re-seed warm held tokens on all 6 slots, hold ctl while
        # 5 followers queue into wait_lens, then verify leader passes lead_unread=35 (captured before slot_held clear)
        # and coalesces all 5 followers in ONE wave even when COALESCE_TOKENS=1024 (< single 1600-tok prompt!).
        self.engine._clear_recent_seqs()
        with self.engine.slot_cv:
            for r in range(6):
                self.engine.slot_held[r] = list(helds[r])
                self.engine._stamp_slot_held_locked(r)
                self.engine.slot_used[r] = time.monotonic()

        seen_lead_unreads = []
        picked_counts = []

        def spy_warm_coalesce(cancel, lead_prompt, skip_wait=False, lead_unread=None):
            seen_lead_unreads.append(lead_unread)
            n = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait, lead_unread=lead_unread)
            picked_counts.append(n)
            return n

        out, errs = {}, []
        self.engine.ctl.acquire()

        def run_req(idx: int):
            try:
                out[idx] = [t for t in self.engine.generate_batched(prompts[idx], 4, {}, threading.Event()) if t is not None]
            except Exception as exc:
                errs.append((idx, repr(exc)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_warm_coalesce), \
             mock.patch.object(server, "COALESCE_TOKENS", 1024), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            threads = [threading.Thread(target=run_req, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self.engine.slot_cv:
                    if len(self.engine.wait_lens) == 6:
                        break
                time.sleep(0.005)
            self.engine.ctl.release()
            for t in threads:
                t.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 6)
        self.assertTrue(seen_lead_unreads, "expected leader to invoke _coalesce")
        self.assertEqual(seen_lead_unreads[0], unread, f"expected lead_unread={unread}, got {seen_lead_unreads}")
        self.assertEqual(picked_counts[0], 5, f"expected all 5 warm followers in one wave, got {picked_counts}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

        # 3) After _clear_recent_seqs() (stale _slot_held_epoch without re-stamp), generate_batched()
        # MUST pass full len(prompt) as lead_unread and NOT coalesce under tight COALESCE_TOKENS=1024!
        self.engine._clear_recent_seqs()
        seen_lead_unreads.clear()
        picked_counts.clear()
        out.clear()
        errs.clear()
        self.engine.ctl.acquire()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_warm_coalesce), \
             mock.patch.object(server, "COALESCE_TOKENS", 1024), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            threads = [threading.Thread(target=run_req, args=(i,)) for i in range(3)]
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self.engine.slot_cv:
                    if len(self.engine.wait_lens) == 3:
                        break
                time.sleep(0.005)
            self.engine.ctl.release()
            for t in threads:
                t.join(30)
        self.assertEqual(errs, [])
        self.assertEqual(len(out), 3)
        self.assertEqual(seen_lead_unreads[0], len(prompts[0]))
        self.assertEqual(picked_counts[0], 0)
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

    def test_generate_batched_compact_hashes_outside_slot_cv_and_cleared_after_completion(self):
        self.start(slots=4, more=("--co-read", "--ctx", "32768", "--bintok"))

        seqs = [_conv_tokens(r, 10000) for r in range(4)]
        prompts = [seqs[r] + [710000 + r * 100 + j for j in range(35)] for r in range(4)]
        with mock.patch.object(server, "ADMIT_LONG_PREFIX_EST", True):
            for r in range(4):
                entry = self.engine._record_recent_seq(seqs[r], 9500)
                self.assertIsInstance(entry, server._RecentSeqEntry)

        orig_cv = self.engine.slot_cv
        tls = threading.local()

        class TrackingCV:
            def __enter__(self):
                orig_cv.__enter__()
                tls.held = getattr(tls, "held", 0) + 1
                return self

            def __exit__(self, *args):
                tls.held = max(0, getattr(tls, "held", 0) - 1)
                return orig_cv.__exit__(*args)

            def wait(self, timeout=None):
                tls.held = max(0, getattr(tls, "held", 0) - 1)
                try:
                    return orig_cv.wait(timeout=timeout)
                finally:
                    tls.held = getattr(tls, "held", 0) + 1

            def notify_all(self):
                return orig_cv.notify_all()

            def notify(self, n=1):
                return orig_cv.notify(n)

        self.engine.slot_cv = TrackingCV()
        hash_under_lock: list[bool] = []
        orig_hash = StrataEngine._hash_token_blocks

        def spy_hash(tok_mv, block_size, max_blocks=None):
            hash_under_lock.append(getattr(tls, "held", 0) > 0)
            return orig_hash(tok_mv, block_size, max_blocks=max_blocks)

        cancels = [threading.Event() for _ in range(4)]
        out, errs = {}, []
        self.engine.ctl.acquire()

        def run_req(idx: int):
            try:
                out[idx] = [t for t in self.engine.generate_batched(prompts[idx], 4, {}, cancels[idx]) if t is not None]
            except Exception as exc:  # noqa: BLE001
                errs.append((idx, repr(exc)))

        with mock.patch.object(server, "ADMIT_LONG_PREFIX_EST", True), \
             mock.patch.object(self.engine, "_hash_token_blocks", side_effect=spy_hash), \
             mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 1024), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            threads = [threading.Thread(target=run_req, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with orig_cv:
                    if len(self.engine.wait_lens) == 4:
                        break
                time.sleep(0.005)
            self.engine.ctl.release()
            for t in threads:
                t.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 4)
        self.assertTrue(hash_under_lock, "expected compact _hash_token_blocks calls")
        self.assertFalse(any(hash_under_lock), f"_hash_token_blocks called while holding slot_cv: {hash_under_lock}")
        for c in cancels:
            self.assertIsNone(getattr(c, "_strata_warm_hash_cache", None))


if __name__ == "__main__":
    unittest.main()
