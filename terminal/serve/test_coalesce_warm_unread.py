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

    def test_4way_32k_turn1_radix_long_branch_not_coalesced_with_and_without_hold(self):
        """4-way 32K Turn 1 (--radix-prefix + 32,750 shared + 1,701..2,009 unique suffix):
        long mid-branch suffixes (>512 tok) must NOT coalesce into checkpoint-less BCO followers."""
        e_bound = _make_engine(n=4, co_read=1, radix_prefix=1)
        self.assertEqual(e_bound._warm_unread_from_lcp(32750 + 512, 32750, 34750, radix_prefix=True), 512)
        self.assertIsNone(e_bound._warm_unread_from_lcp(32750 + 513, 32750, 34750, radix_prefix=True))
        self.assertIsNone(e_bound._warm_unread_from_lcp(32750 + 512, 32750, 34750, radix_prefix=False))
        self.assertEqual(e_bound._warm_unread_from_lcp(34750 + 1701, 34750, 34750, radix_prefix=False), 1701)

        shared_32750 = [100 + (i % 500) for i in range(32750)]
        suffix_lens = (1701, 1815, 1920, 2009)
        prompts = [
            shared_32750 + [200000 + r * 5000 + j for j in range(slen)]
            for r, slen in enumerate(suffix_lens)
        ]
        prev_branch_seq = shared_32750 + [990000 + j for j in range(1850)]

        for warm_mode in ("mid_branch_slot", "exact_prefix_recent"):
            for has_hold in (False, True):
                with self.subTest(warm_mode=warm_mode, has_hold=has_hold):
                    e = _make_engine(n=4, co_read=1, radix_prefix=1)
                    if warm_mode == "mid_branch_slot":
                        for r in range(4):
                            _seed_warm_slot(e, r, prev_branch_seq)
                        e._record_recent_seq(prev_branch_seq, len(prev_branch_seq))
                    else:
                        for r in range(4):
                            _seed_warm_slot(e, r, shared_32750)
                        e._record_recent_seq(shared_32750, len(shared_32750))
                    saved_held = [list(e.slot_held[r]) for r in range(4)]

                    e.slot_busy[0] = True
                    e.slot_claims.add(0)
                    e.active_decode_slots.add(0)
                    now = time.monotonic()
                    e.arrivals.extend([now] * 4)
                    lead_cancel = threading.Event()
                    lead_cancel._strata_has_hold = has_hold
                    cancels = [threading.Event() for _ in range(3)]
                    for idx, c in enumerate(cancels, start=1):
                        c._strata_has_hold = has_hold
                        e.wait_lens.append([len(prompts[idx]), now, True, prompts[idx], c])

                    sent = []
                    e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

                    with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                         mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                         mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                         mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                        picked = e._coalesce(lead_cancel, prompts[0], skip_wait=True)

                    self.assertEqual(picked, 0)
                    self.assertEqual(sent, [])
                    for idx, c in enumerate(cancels, start=1):
                        self.assertIsNone(getattr(c, "_strata_preslot", None))
                        self.assertFalse(getattr(c, "_strata_co", False))
                        self.assertFalse(e.slot_busy[idx])
                        self.assertNotIn(idx, e.slot_claims)
                        self.assertNotIn(idx, e.active_decode_slots)
                        self.assertEqual(e.slot_held[idx], saved_held[idx])

    def test_4way_32k_turn2_long_non_forkable_followers_not_coalesced_with_and_without_hold(self):
        """4-way 32K Turn 2 (~35,064 linear +50 unread; leader resumes at 34,799 while diverging at 32,750):
        followers cannot fork from leader (lead_resume_est > lead_lcp) and must NOT enter Pass-0-only BCO."""
        shared_32750 = [100 + (i % 500) for i in range(32750)]
        lead_held = shared_32750 + [300000 + j for j in range(2049)]  # 34,799
        lead_prompt = lead_held + [399000 + j for j in range(50)]    # 34,849 (lead_unread=50, resume=34,799)
        f_helds = [
            shared_32750 + [310000 + r * 5000 + j for j in range(2264)]  # 35,014
            for r in range(1, 4)
        ]
        f_prompts = [
            h + [390000 + r * 100 + j for j in range(50)]  # 35,064 (+50 linear unread)
            for r, h in enumerate(f_helds, start=1)
        ]

        for radix_prefix in (0, 1):
            for has_hold in (False, True):
                with self.subTest(radix_prefix=radix_prefix, has_hold=has_hold):
                    e = _make_engine(n=4, co_read=1, radix_prefix=radix_prefix)
                    _seed_warm_slot(e, 0, lead_held)
                    e._record_recent_seq(lead_held, len(lead_held))
                    for r, h in enumerate(f_helds, start=1):
                        _seed_warm_slot(e, r, h)
                        e._record_recent_seq(h, len(h))

                    e.slot_busy[0] = True
                    e.slot_claims.add(0)
                    e.active_decode_slots.add(0)
                    now = time.monotonic()
                    e.arrivals.extend([now] * 4)
                    lead_cancel = threading.Event()
                    lead_cancel._strata_has_hold = has_hold
                    cancels = [threading.Event() for _ in range(3)]
                    for idx, (fp, c) in enumerate(zip(f_prompts, cancels), start=1):
                        c._strata_has_hold = has_hold
                        e.wait_lens.append([len(fp), now, True, fp, c])

                    sent = []
                    e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

                    with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                         mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                         mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                         mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                        picked = e._coalesce(lead_cancel, lead_prompt, skip_wait=True, lead_unread=50)

                    self.assertEqual(picked, 0)
                    self.assertEqual(sent, [])
                    for idx, (h, c) in enumerate(zip(f_helds, cancels), start=1):
                        self.assertIsNone(getattr(c, "_strata_preslot", None))
                        self.assertFalse(getattr(c, "_strata_co", False))
                        self.assertFalse(e.slot_busy[idx])
                        self.assertNotIn(idx, e.slot_claims)
                        self.assertNotIn(idx, e.active_decode_slots)
                        self.assertEqual(e.slot_held[idx], h)

    def test_16x32k_and_8x64k_shared_prefix_short_suffix_coalesce_in_one_wave(self):
        """16x32K (32,813 tok) and 8x64K (65,580 tok) shared-prefix short-suffix (~45 tok, no HOLD_KEY)
        must still coalesce all 15 / 7 followers in a single wave."""
        cases = (
            ("16x32k_warm_base", 16, 32768, 45, False, False),
            ("16x32k_warm_sibling", 16, 32768, 45, True, False),
            ("8x64k_warm_base", 8, 65536, 44, False, False),
            ("8x64k_warm_sibling_compact", 8, 65536, 44, True, True),
        )
        for name, n, pfx_len, suf_len, warm_sibling, long_est in cases:
            with self.subTest(case=name):
                shared = [200 + (i % 600) for i in range(pfx_len)]
                prompts = [
                    shared + [500000 + r * 100 + j for j in range(suf_len)]
                    for r in range(n)
                ]
                warm_seq = shared + ([999000 + j for j in range(suf_len)] if warm_sibling else [])

                e = _make_engine(n=n, co_read=1, radix_prefix=1)
                with mock.patch.object(server, "ADMIT_LONG_PREFIX_EST", long_est):
                    e._record_recent_seq(warm_seq, len(warm_seq))
                    e.slot_busy[0] = True
                    e.slot_claims.add(0)
                    e.active_decode_slots.add(0)

                    now = time.monotonic()
                    e.arrivals.extend([now] * n)
                    cancels = [threading.Event() for _ in range(n - 1)]
                    for idx, c in enumerate(cancels, start=1):
                        e.wait_lens.append([len(prompts[idx]), now, True, prompts[idx], c])

                    sent = []
                    e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

                    with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                         mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                         mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                         mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                        picked = e._coalesce(threading.Event(), prompts[0], skip_wait=True)

                self.assertEqual(picked, n - 1)
                self.assertEqual(len(sent), n - 1)
                for c in cancels:
                    self.assertIsNotNone(getattr(c, "_strata_preslot", None))
                    self.assertTrue(getattr(c, "_strata_co", False))

    def test_long_prompt_with_hold_key_blocks_bco_and_short_medium_64x1600_with_hold_preserved(self):
        """HOLD_KEY blocks >16K short-suffix shared-prefix BCO followers while preserving 64x1.6K linear waves."""
        # Part A: >16K short-suffix shared prefix with HOLD_KEY is blocked; non-hold sibling still coalesces.
        shared = [200 + (i % 600) for i in range(32768)]
        prompts_32k = [shared + [550000 + r * 100 + j for j in range(45)] for r in range(4)]

        e = _make_engine(n=4, co_read=1, radix_prefix=1)
        e._record_recent_seq(shared, len(shared))
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        now = time.monotonic()
        e.arrivals.extend([now] * 4)
        c1, c2, c3 = threading.Event(), threading.Event(), threading.Event()
        c1._strata_has_hold = True
        c2._strata_has_hold = True
        c3._strata_has_hold = False
        e.wait_lens = [
            [len(prompts_32k[1]), now, True, prompts_32k[1], c1],
            [len(prompts_32k[2]), now, True, prompts_32k[2], c2],
            [len(prompts_32k[3]), now, True, prompts_32k[3], c3],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked = e._coalesce(threading.Event(), prompts_32k[0], skip_wait=True)

        self.assertEqual(picked, 1)
        self.assertEqual(len(sent), 1)
        self.assertIsNone(getattr(c1, "_strata_preslot", None))
        self.assertIsNone(getattr(c2, "_strata_preslot", None))
        self.assertIsNotNone(getattr(c3, "_strata_preslot", None))

        # Part B: 64x1.6K linear warm continuation (<=16384) WITH HOLD_KEY still coalesces all 63 followers in 1 wave.
        n = 64
        helds = [_conv_tokens(r, 1565) for r in range(n)]
        prompts_1600 = [helds[r] + [560000 + r * 100 + j for j in range(35)] for r in range(n)]
        for radix_prefix in (0, 1):
            with self.subTest(short_medium_radix=radix_prefix):
                e64 = _make_engine(n=n, co_read=1, radix_prefix=radix_prefix)
                for r in range(n):
                    _seed_warm_slot(e64, r, helds[r])
                e64.slot_busy[0] = True
                e64.slot_claims.add(0)
                e64.active_decode_slots.add(0)
                now = time.monotonic()
                e64.arrivals.extend([now] * n)
                lead_c = threading.Event()
                lead_c._strata_has_hold = True
                f_cancels = [threading.Event() for _ in range(n - 1)]
                for idx, c in enumerate(f_cancels, start=1):
                    c._strata_has_hold = True
                    e64.wait_lens.append([len(prompts_1600[idx]), now, True, prompts_1600[idx], c])
                sent64 = []
                e64._send_bco = lambda slot, prompt, payload_bytes=None: sent64.append((slot, len(prompt)))

                with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                    picked64 = e64._coalesce(lead_c, prompts_1600[0], skip_wait=True, lead_unread=35)

                self.assertEqual(picked64, 63)
                self.assertEqual(len(sent64), 63)

    def test_retry_slot_reevaluates_leader_fork_safe_across_different_leaders(self):
        """Wave 1 leader at 32,768 caches _strata_warm_unread_est=45 on unconfirmed retry_slot followers;
        Wave 2 leader at 34,799 (lead_resume_est > lead_lcp) MUST re-check leader_fork_safe and reject them
        without corrupting the cached leader-independent estimate."""
        e = _make_engine(n=4, co_read=1, radix_prefix=1)
        shared_32k = [200 + (i % 600) for i in range(32768)]
        e._record_recent_seq(shared_32k, len(shared_32k))

        lead_a = shared_32k + [610000 + j for j in range(45)]  # 32,813; resume=32,768
        f1 = shared_32k + [611000 + j for j in range(45)]      # 32,813
        f2 = shared_32k + [612000 + j for j in range(45)]      # 32,813
        # Different leader forked at 32,750 and continued to 34,799 (+50 Turn 2 -> 34,849, resume=34,799).
        lead_b = shared_32k[:32750] + [620000 + j for j in range(2099)]
        lead_c = shared_32k + [630000 + j for j in range(45)]  # 32,813; resume=32,768

        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        now = time.monotonic()
        e.arrivals.extend([now] * 4)
        c1, c2 = threading.Event(), threading.Event()
        e.wait_lens = [
            [len(f1), now, True, f1, c1],
            [len(f2), now, True, f2, c2],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        # Wave 1: leader A (resume=32,768 <= lcp=32,768) picks f1 & f2 and caches est=45; no BCOK arrives.
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_w1 = e._coalesce(threading.Event(), lead_a, skip_wait=True, lead_unread=45)
        self.assertEqual(picked_w1, 2)
        self.assertEqual([s for s, _ in sent], [1, 2])
        self.assertEqual(c1._strata_warm_unread_est, 45)
        self.assertEqual(c2._strata_warm_unread_est, 45)
        self.assertEqual(c1._strata_warm_unread_epoch, 0)
        self.assertEqual(c2._strata_warm_unread_epoch, 0)

        # Wave 2: leader B (resume=34,799 > lcp=32,750) at the SAME epoch must reject retry_slot f1 & f2!
        sent.clear()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_w2 = e._coalesce(threading.Event(), lead_b, skip_wait=True, lead_unread=50)
        self.assertEqual(picked_w2, 0)
        self.assertEqual(sent, [])
        # Cached leader-independent estimates remain intact (45), not overwritten with leader-specific clamp.
        self.assertEqual(c1._strata_warm_unread_est, 45)
        self.assertEqual(c2._strata_warm_unread_est, 45)

        # Wave 3: leader C (resume=32,768 <= lcp=32,768) at the SAME epoch re-coalesces f1 & f2 using cache.
        sent.clear()
        est_calls = 0
        orig_est = e._estimate_coalesce_warm_unread_locked

        def spy_est(*args, **kwargs):
            nonlocal est_calls
            est_calls += 1
            return orig_est(*args, **kwargs)

        with mock.patch.object(e, "_estimate_coalesce_warm_unread_locked", side_effect=spy_est), \
             mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_w3 = e._coalesce(threading.Event(), lead_c, skip_wait=True, lead_unread=45)
        self.assertEqual(picked_w3, 2)
        self.assertEqual([s for s, _ in sent], [1, 2])
        self.assertEqual(est_calls, 0)

    def test_cold_or_hold_suppressed_and_early_resume_leader_block_long_follower(self):
        """P1-1a/1b: cold or HOLD_KEY-suppressed leader (lead_resume_est == 0) and early-resume leader
        (len(prompt) - lead_resume_est > 512) must block >16K followers from entering BCO."""
        # P1-1a (cold leader): lead=16,000 cold (resume=0), follower=16,400 warm (unread=300, lcp=15,950).
        shared_15950 = [100 + (i % 500) for i in range(15950)]
        lead_16k = shared_15950 + [800000 + j for j in range(50)]      # 16,000
        f_held = shared_15950 + [810000 + j for j in range(150)]       # 16,100
        f_16400 = f_held + [820000 + j for j in range(300)]            # 16,400 (>16,384), linear unread=300

        for mode in ("cold_leader_non_radix", "cold_leader_radix_slot", "hold_suppressed_leader"):
            with self.subTest(mode=mode):
                e = _make_engine(n=4, co_read=1, radix_prefix=0 if mode == "cold_leader_non_radix" else 1)
                if mode == "hold_suppressed_leader":
                    # Warm mid-branch entry would discount lead_16k to 50 unread when radix_prefix=True,
                    # but leader HOLD_KEY disables lead_radix -> lead_eff=16,000 -> lead_resume_est=0.
                    lead_branch_seed = shared_15950 + [900000 + j for j in range(1000)]
                    _seed_warm_slot(e, 0, lead_branch_seed)
                    e._record_recent_seq(lead_branch_seed, len(lead_branch_seed))
                _seed_warm_slot(e, 1, f_held)
                e.slot_busy[0] = True
                e.slot_claims.add(0)
                e.active_decode_slots.add(0)
                now = time.monotonic()
                e.arrivals.extend([now] * 4)
                lead_c = threading.Event()
                lead_c._strata_has_hold = (mode == "hold_suppressed_leader")
                fc = threading.Event()
                e.wait_lens = [[len(f_16400), now, True, f_16400, fc]]
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

                with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                    # In cold_leader_radix_slot, generate_batched() evaluates cand_slot=0 (empty) + empty _recent_seqs
                    # and passes lead_unread=len(lead_16k) (=16,000, lead_resume_est=0).
                    lu = len(lead_16k) if mode == "cold_leader_radix_slot" else None
                    picked = e._coalesce(lead_c, lead_16k, skip_wait=True, lead_unread=lu)

                self.assertEqual(picked, 0)
                self.assertEqual(sent, [])
                self.assertIsNone(getattr(fc, "_strata_preslot", None))
                self.assertFalse(e.slot_busy[1])
                self.assertEqual(e.slot_held[1], f_held)

        # P1-1b (early-resume leader): lead=32,813 resumes at 20,000 (lead_eff=12,813);
        # follower=32,813 shares 32,768 (f_unread=45), but actual fork suffix 32,813-20,000=12,813 > 512.
        shared_32768 = [200 + (i % 600) for i in range(32768)]
        lead_32k = shared_32768 + [830000 + j for j in range(45)]
        f_32k = shared_32768 + [840000 + j for j in range(45)]
        e_early = _make_engine(n=4, co_read=1, radix_prefix=1)
        e_early._record_recent_seq(shared_32768, len(shared_32768))
        e_early.slot_busy[0] = True
        e_early.slot_claims.add(0)
        e_early.active_decode_slots.add(0)
        now = time.monotonic()
        e_early.arrivals.extend([now] * 4)
        fc_early = threading.Event()
        e_early.wait_lens = [[len(f_32k), now, True, f_32k, fc_early]]
        sent_early = []
        e_early._send_bco = lambda slot, prompt, payload_bytes=None: sent_early.append((slot, len(prompt)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            picked_early = e_early._coalesce(threading.Event(), lead_32k, skip_wait=True, lead_unread=12813)

        self.assertEqual(picked_early, 0)
        self.assertEqual(sent_early, [])
        self.assertIsNone(getattr(fc_early, "_strata_preslot", None))
        self.assertFalse(e_early.slot_busy[1])

    def test_strict_prefix_follower_rejected_and_exact_duplicate_obeys_hold_gate(self):
        """P1-2: strict-prefix follower (len == lead_resume_est) is rejected; exact duplicate (no HOLD_KEY)
        is allowed to coalesce, while exact duplicate >16K with HOLD_KEY remains blocked."""
        lead_prompt = [300 + (i % 600) for i in range(32860)]  # resume at 32,800 (lead_unread=60)
        strict_prefix = lead_prompt[:32800]

        def run_case(follower_prompt, *, has_hold: bool):
            e = _make_engine(n=4, co_read=1, radix_prefix=1)
            e._record_recent_seq(strict_prefix, len(strict_prefix))
            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.active_decode_slots.add(0)
            now = time.monotonic()
            e.arrivals.extend([now] * 4)
            fc = threading.Event()
            fc._strata_has_hold = has_hold
            e.wait_lens = [[len(follower_prompt), now, True, follower_prompt, fc]]
            sent = []
            e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True, lead_unread=60)
            return picked, sent, fc, e

        # 1) Strict prefix follower (len == lead_resume_est == 32,800): violates C++ `len >= fork_pos + 1`.
        p_pref, sent_pref, fc_pref, e_pref = run_case(strict_prefix, has_hold=False)
        self.assertEqual(p_pref, 0)
        self.assertEqual(sent_pref, [])
        self.assertIsNone(getattr(fc_pref, "_strata_preslot", None))
        self.assertFalse(e_pref.slot_busy[1])

        # 2) Exact duplicate without HOLD_KEY: matches C++ `c.ids == ids` -> coalesces cleanly.
        p_dup, sent_dup, fc_dup, _ = run_case(list(lead_prompt), has_hold=False)
        self.assertEqual(p_dup, 1)
        self.assertEqual(len(sent_dup), 1)
        self.assertIsNotNone(getattr(fc_dup, "_strata_preslot", None))

        # 3) Exact duplicate >16K WITH HOLD_KEY: still blocked by `not rq_has_hold`.
        p_hold, sent_hold, fc_hold, e_hold = run_case(list(lead_prompt), has_hold=True)
        self.assertEqual(p_hold, 0)
        self.assertEqual(sent_hold, [])
        self.assertIsNone(getattr(fc_hold, "_strata_preslot", None))
        self.assertFalse(e_hold.slot_busy[1])

    def test_leader_fork_safe_charges_actual_fork_suffix_without_polluting_raw_est(self):
        """P2: when leader resumes earlier than lead_lcp (e.g. compact block alignment at 32,512),
        follower budget must charge actual fork suffix (301), not optimistic f_raw_unread (45),
        while preserving leader-independent f_raw_unread=45 in _strata_warm_unread_est."""
        shared_32768 = [200 + (i % 600) for i in range(32768)]
        lead_prompt = shared_32768 + [850000 + j for j in range(45)]  # 32,813; lead_unread=301 -> resume=32,512
        f_prompt = shared_32768 + [860000 + j for j in range(45)]     # 32,813; f_raw_unread=45; fork suffix=301
        lead_eff = 301

        def run_budget(tok_limit: int):
            e = _make_engine(n=4, co_read=1, radix_prefix=1)
            e._record_recent_seq(shared_32768, len(shared_32768))
            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.active_decode_slots.add(0)
            now = time.monotonic()
            e.arrivals.extend([now] * 4)
            fc = threading.Event()
            e.wait_lens = [[len(f_prompt), now, True, f_prompt, fc]]
            sent = []
            e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                 mock.patch.object(server, "COALESCE_TOKENS", tok_limit), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True, lead_unread=lead_eff)
            return picked, sent, fc

        # Under tight budget (lead_eff + 200): actual fork suffix 301 overflows (301 + 301 > 501) -> rejected!
        p_tight, sent_tight, fc_tight = run_budget(lead_eff + 200)
        self.assertEqual(p_tight, 0)
        self.assertEqual(sent_tight, [])
        self.assertIsNone(getattr(fc_tight, "_strata_preslot", None))

        # Under exact budget (lead_eff + 301): 301 + 301 == 602 fits -> accepted, and raw est stays 45!
        p_exact, sent_exact, fc_exact = run_budget(lead_eff + 301)
        self.assertEqual(p_exact, 1)
        self.assertEqual(len(sent_exact), 1)
        self.assertEqual(fc_exact._strata_warm_unread_est, 45)

    def test_warm_tok_wait_cold_long_prompt_does_not_wait_on_tokenizing_peers(self):
        """#1335 4-way 32K Turn 1 (32,750 shared + 1,701..2,009 cold suffix):
        - Cold or mid-branch (`lead_eff == len(lead_prompt) > COALESCE_TOKENS`): `warm_tok_wait` is False,
          so `_coalesce()` does NOT call `slot_cv.wait` even with matching-prefix peers tokenizing.
        - Exact-prefix base warm (`lead_eff == 1,701`): followers with 1,815..2,009 suffixes are still
          rejected by `leader_fork_safe` (`picked == 0`, preserving `reread_512=0`)."""
        shared_32750 = [100 + (i % 500) for i in range(32750)]
        lead_prompt = shared_32750 + [200000 + j for j in range(1701)]
        prev_branch_seq = shared_32750 + [990000 + j for j in range(1850)]
        shared_sig = hash("32k-turn1-" + ("a" * 4096))

        for mode in ("cold", "mid_branch_slot"):
            with self.subTest(mode=mode):
                e = _make_engine(n=4, co_read=1, radix_prefix=1)
                e.info["coalesce_warm_unread_auto"] = 1
                if mode == "mid_branch_slot":
                    _seed_warm_slot(e, 0, prev_branch_seq)
                    e._record_recent_seq(prev_branch_seq, len(prev_branch_seq))
                e.slot_busy[0] = True
                e.slot_claims.add(0)
                e.active_decode_slots.add(0)

                lead_c = threading.Event()
                lead_c._strata_prefix_sig = shared_sig
                sibs = [threading.Event() for _ in range(3)]
                for sc in sibs:
                    e.begin_tokenizing(sc, prefix_sig=shared_sig, est_tokens=34500)

                orig_cv = e.slot_cv
                wait_calls = 0

                class CountingCV:
                    def __enter__(self):
                        return orig_cv.__enter__()

                    def __exit__(self, *args):
                        return orig_cv.__exit__(*args)

                    def wait(self, timeout=None):
                        nonlocal wait_calls
                        wait_calls += 1
                        return orig_cv.wait(timeout=timeout)

                    def notify_all(self):
                        return orig_cv.notify_all()

                    def notify(self, n=1):
                        return orig_cv.notify(n)

                e.slot_cv = CountingCV()
                e._send_bco = lambda slot, prompt, payload_bytes=None: self.fail("cold 32K Turn 1 must not send BCO")
                try:
                    with mock.patch.dict(os.environ, {}, clear=False), \
                         mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                         mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                         mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                        for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                            os.environ.pop(k, None)
                        t0 = time.monotonic()
                        picked = e._coalesce(lead_c, lead_prompt, skip_wait=False)
                        dt = time.monotonic() - t0
                finally:
                    e.slot_cv = orig_cv
                    for sc in sibs:
                        e.end_tokenizing(sc)

                self.assertEqual(picked, 0)
                self.assertEqual(wait_calls, 0, f"{mode}: cold long prompt must skip warm_tok_wait without calling slot_cv.wait")
                self.assertLess(dt, 0.025, f"{mode}: cold long prompt must not stall on tokenizing peers; took {dt * 1000:.1f} ms")

        # Exact-prefix base warm (`lead_eff == 1701 <= 16384`): peers finish tokenizing into wait_lens
        # with 1815..2009 cold suffixes -> `leader_fork_safe` rejects all of them (`picked == 0`).
        e_ex = _make_engine(n=4, co_read=1, radix_prefix=1)
        e_ex.info["coalesce_warm_unread_auto"] = 1
        e_ex._record_recent_seq(shared_32750, len(shared_32750))
        e_ex.slot_busy[0] = True
        e_ex.slot_claims.add(0)
        e_ex.active_decode_slots.add(0)
        lead_c_ex = threading.Event()
        lead_c_ex._strata_prefix_sig = shared_sig
        f_prompts = [shared_32750 + [210000 + r * 5000 + j for j in range(s)] for r, s in enumerate((1815, 1920, 2009))]
        f_cancels = [threading.Event() for _ in f_prompts]
        for fc in f_cancels:
            e_ex.begin_tokenizing(fc, prefix_sig=shared_sig, est_tokens=34600)
        e_ex._send_bco = lambda slot, prompt, payload_bytes=None: self.fail("exact_prefix_recent >512 suffix must not BCO")

        def finish_tok():
            time.sleep(0.005)
            with e_ex.slot_cv:
                ts = time.monotonic()
                for fp, fc in zip(f_prompts, f_cancels):
                    e_ex._end_tokenizing_locked(fc)
                    e_ex.wait_lens.append([len(fp), ts, True, fp, fc])
                    e_ex.arrivals.append(ts)
                e_ex.slot_cv.notify_all()

        t_fin = threading.Thread(target=finish_tok)
        t_fin.start()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                picked_ex = e_ex._coalesce(lead_c_ex, lead_prompt, skip_wait=False)
        finally:
            t_fin.join(5)
            for fc in f_cancels:
                e_ex.end_tokenizing(fc)
        self.assertEqual(picked_ex, 0)

    def test_warm_tok_wait_skips_non_shared_long_peer_and_honors_explicit_zero_rollback(self):
        """Non-shared long tokenizing peers (distinct prefix_sig, est_tokens > est_cap) must not cause
        head-of-line blocking; explicit STRATA_COALESCE_WARM_UNREAD=0 disables warm_tok_wait completely."""
        e = _make_engine(n=4, co_read=1, radix_prefix=1)
        e.info["coalesce_warm_unread_auto"] = 1
        shared = [200 + (i % 600) for i in range(20000)]
        lead_prompt = shared + [500000 + j for j in range(45)]
        e._record_recent_seq(shared, len(shared))
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)

        lead_sig = hash("lead-warm-" + ("z" * 4096))
        lead_c = threading.Event()
        lead_c._strata_prefix_sig = lead_sig

        orig_cv = e.slot_cv
        wait_calls = 0

        class CountingCV:
            def __enter__(self):
                return orig_cv.__enter__()

            def __exit__(self, *args):
                return orig_cv.__exit__(*args)

            def wait(self, timeout=None):
                nonlocal wait_calls
                wait_calls += 1
                return orig_cv.wait(timeout=timeout)

            def notify_all(self):
                return orig_cv.notify_all()

            def notify(self, n=1):
                return orig_cv.notify(n)

        e.slot_cv = CountingCV()
        e._send_bco = lambda slot, prompt, payload_bytes=None: None

        # 1) Distinct long peers (est_tokens=64000 > est_cap) with 0 or 1 waiter: 0 wait calls, < 20 ms.
        other_sibs = [threading.Event() for _ in range(3)]
        for idx, sc in enumerate(other_sibs):
            e.begin_tokenizing(sc, prefix_sig=hash(f"unrelated-{idx}-" + ("q" * 4096)), est_tokens=64000)
        try:
            for n_waiters in (0, 1):
                wait_calls = 0
                e.wait_lens = (
                    [[len(lead_prompt), time.monotonic(), True, lead_prompt, threading.Event()]]
                    if n_waiters == 1
                    else []
                )
                with mock.patch.dict(os.environ, {}, clear=False), \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                    for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                        os.environ.pop(k, None)
                    t0 = time.monotonic()
                    picked = e._coalesce(lead_c, lead_prompt, skip_wait=False, lead_unread=45)
                    dt = time.monotonic() - t0
                self.assertEqual(picked, 0)
                self.assertEqual(wait_calls, 0, f"unrelated long peers caused slot_cv.wait (n_waiters={n_waiters})")
                self.assertLess(dt, 0.020, f"unrelated long peers blocked leader for {dt * 1000:.1f} ms")
        finally:
            e.wait_lens.clear()
            for sc in other_sibs:
                e.end_tokenizing(sc)

        # 2) Matching-prefix peers tokenizing, but explicit STRATA_COALESCE_WARM_UNREAD=0 overrides auto=1:
        #    _coalesce() must NOT call slot_cv.wait and must return 0 immediately.
        same_sibs = [threading.Event() for _ in range(3)]
        for sc in same_sibs:
            e.begin_tokenizing(sc, prefix_sig=lead_sig, est_tokens=20045)
        wait_calls = 0
        try:
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "0"}, clear=False), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
                os.environ.pop("STRATA_COALESCE_SOLO_WAIT", None)
                t0 = time.monotonic()
                picked = e._coalesce(lead_c, lead_prompt, skip_wait=False, lead_unread=45)
                dt = time.monotonic() - t0
        finally:
            e.slot_cv = orig_cv
            for sc in same_sibs:
                e.end_tokenizing(sc)

        self.assertEqual(picked, 0)
        self.assertEqual(wait_calls, 0, "STRATA_COALESCE_WARM_UNREAD=0 must disable warm_tok_wait cleanly")
        self.assertLess(dt, 0.020, f"rollback STRATA_COALESCE_WARM_UNREAD=0 stalled for {dt * 1000:.1f} ms")

    def test_warm_burst_settle_bridges_tokenizing_gap_wakes_early_and_respects_guards(self):
        """Bounded adaptive burst-settle bridges brief _tokenizing_tokens==0 gaps on confirmed bursts
        (len(wait_lens) >= 2), wakes immediately at want_followers or cancel, enforces MAX_S cap,
        and never runs on skip_wait=True, C=1..2, WAIT_MS>0, or full slots."""
        shared = [200 + (i % 600) for i in range(4096)]

        # 1) Confirmed burst (2 initial waiters, 5 late followers arriving 1 ms apart after tok momentarily hits 0)
        #    coalesces all 7 followers in ONE wave and wakes immediately once len(wait_lens) == want_followers.
        e = _make_engine(n=8, co_read=1, radix_prefix=1)
        e.info["coalesce_warm_unread_auto"] = 1
        e._record_recent_seq(shared, len(shared))
        prompts = [shared + [600000 + r * 100 + j for j in range(45)] for r in range(8)]
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        now = time.monotonic()
        e.arrivals.extend([now] * 3)
        cancels = [threading.Event() for _ in range(7)]
        for idx in range(2):
            e.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], cancels[idx]])
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        def arrive_rest():
            # Arrive followers 2..6 in small staggered steps (simulating HTTP accept/JSON parse jitter)
            # with a large idle cap to prove reaching want_followers wakes immediately.
            for idx in range(2, 7):
                time.sleep(0.002)
                with e.slot_cv:
                    ts = time.monotonic()
                    e.wait_lens.append([len(prompts[idx + 1]), ts, True, prompts[idx + 1], cancels[idx]])
                    e.arrivals.append(ts)
                    e.slot_cv.notify_all()

        t_arr = threading.Thread(target=arrive_rest)
        t_arr.start()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(e, "COALESCE_WARM_SETTLE_IDLE_S", 0.080), \
                 mock.patch.object(e, "COALESCE_WARM_SETTLE_MAX_S", 0.200), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                picked = e._coalesce(threading.Event(), prompts[0], skip_wait=False, lead_unread=45)
                dt = time.monotonic() - t0
        finally:
            t_arr.join(5)

        self.assertEqual(picked, 7, f"settle must gather all 7 followers in 1 wave; got {picked}")
        self.assertEqual(len(sent), 7)
        self.assertLess(dt, 0.070, f"settle must wake immediately upon reaching want_followers; took {dt * 1000:.1f} ms")

        # 2) Guards: skip_wait=True, len(wait_lens) < 2, COALESCE_WAIT_MS > 0, and no free slots -> 0 slot_cv.wait calls.
        for case_name, skip_w, n_wait, wait_ms, fill_slots in (
            ("skip_wait_true", True, 2, 0, False),
            ("single_waiter_c2", False, 1, 0, False),
            ("zero_waiters", False, 0, 0, False),
            ("explicit_wait_ms", False, 2, 1, False),
            ("no_free_slots", False, 2, 0, True),
        ):
            with self.subTest(guard=case_name):
                eg = _make_engine(n=8, co_read=1, radix_prefix=1)
                eg.info["coalesce_warm_unread_auto"] = 1
                eg._record_recent_seq(shared, len(shared))
                eg.slot_busy[0] = True
                eg.slot_claims.add(0)
                eg.active_decode_slots.add(0)
                if fill_slots:
                    for s in range(1, 8):
                        eg.slot_busy[s] = True
                        eg.active_decode_slots.add(s)
                ts = time.monotonic()
                eg.arrivals.extend([ts] * (n_wait + 1))
                for idx in range(n_wait):
                    eg.wait_lens.append([len(prompts[idx + 1]), ts, True, prompts[idx + 1], threading.Event()])
                eg._send_bco = lambda slot, prompt, payload_bytes=None: None
                orig_cv = eg.slot_cv
                waits = 0

                class SpyCV:
                    def __enter__(self):
                        return orig_cv.__enter__()

                    def __exit__(self, *args):
                        return orig_cv.__exit__(*args)

                    def wait(self, timeout=None):
                        nonlocal waits
                        waits += 1
                        return orig_cv.wait(timeout=timeout)

                    def notify_all(self):
                        return orig_cv.notify_all()

                    def notify(self, n=1):
                        return orig_cv.notify(n)

                eg.slot_cv = SpyCV()
                with mock.patch.dict(os.environ, {}, clear=False), \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", wait_ms), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                     mock.patch.object(server.time, "sleep", lambda _s: None):
                    for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                        os.environ.pop(k, None)
                    eg._coalesce(threading.Event(), prompts[0], skip_wait=skip_w, lead_unread=45)
                self.assertEqual(waits, 0, f"expected 0 slot_cv.wait calls for {case_name}; got {waits}")

        # 3) Hard MAX_S cap & cancel exit during settle & waiter-drop/spurious-notify does not reset idle window.
        ec = _make_engine(n=64, co_read=1, radix_prefix=1)
        ec.info["coalesce_warm_unread_auto"] = 1
        ec._record_recent_seq(shared, len(shared))
        ec.slot_busy[0] = True
        ec.slot_claims.add(0)
        ec.active_decode_slots.add(0)
        ts = time.monotonic()
        ec.arrivals.extend([ts] * 3)
        ec.wait_lens = [
            [len(prompts[1]), ts, True, prompts[1], threading.Event()],
            [len(prompts[2]), ts, True, prompts[2], threading.Event()],
        ]
        sent_c = []
        ec._send_bco = lambda slot, prompt, payload_bytes=None: sent_c.append(slot)
        lead_cancel = threading.Event()

        def cancel_soon():
            time.sleep(0.008)
            lead_cancel.set()
            with ec.slot_cv:
                ec.slot_cv.notify_all()

        t_can = threading.Thread(target=cancel_soon)
        t_can.start()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(ec, "COALESCE_WARM_SETTLE_IDLE_S", 0.200), \
                 mock.patch.object(ec, "COALESCE_WARM_SETTLE_MAX_S", 0.200), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                picked_c = ec._coalesce(lead_cancel, prompts[0], skip_wait=False, lead_unread=45)
                dt_c = time.monotonic() - t0
        finally:
            t_can.join(5)
        self.assertEqual(picked_c, 0)
        self.assertEqual(sent_c, [])
        self.assertLess(dt_c, 0.060, f"cancelled leader during settle must exit immediately; took {dt_c * 1000:.1f} ms")

        # Continuous trickle is capped at COALESCE_WARM_SETTLE_MAX_S (8 ms default), not stalled indefinitely.
        em = _make_engine(n=64, co_read=1, radix_prefix=1)
        em.info["coalesce_warm_unread_auto"] = 1
        em._record_recent_seq(shared, len(shared))
        em.slot_busy[0] = True
        em.slot_claims.add(0)
        em.active_decode_slots.add(0)
        ts = time.monotonic()
        em.arrivals.extend([ts] * 3)
        em.wait_lens = [
            [len(prompts[1]), ts, True, prompts[1], threading.Event()],
            [len(prompts[2]), ts, True, prompts[2], threading.Event()],
        ]
        em._send_bco = lambda slot, prompt, payload_bytes=None: None
        stop_trickle = threading.Event()

        def trickle():
            idx = 3
            while not stop_trickle.is_set() and idx < 40:
                time.sleep(0.001)
                with em.slot_cv:
                    p_i = shared + [650000 + idx * 100 + j for j in range(45)]
                    em.wait_lens.append([len(p_i), time.monotonic(), True, p_i, threading.Event()])
                    em.arrivals.append(time.monotonic())
                    em.slot_cv.notify_all()
                idx += 1

        t_tr = threading.Thread(target=trickle)
        t_tr.start()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                picked_m = em._coalesce(threading.Event(), prompts[0], skip_wait=False, lead_unread=45)
                dt_m = time.monotonic() - t0
        finally:
            stop_trickle.set()
            t_tr.join(5)
        self.assertGreaterEqual(picked_m, 2)
        self.assertLess(dt_m, 0.060, f"settle must obey MAX_S cap even under trickle; took {dt_m * 1000:.1f} ms")

    def test_warm_tok_wait_tight_budgets_cold_leader_and_strict_est_cap_zero_waits(self):
        """MAJOR #1:
        - Tight COALESCE_DECODE_CAP=512 (warm lead_eff=35 -> budget 477) + unrelated 8K tokenizer -> 0 waits.
        - Cold 16,000-tok leader (budget 384) + unrelated 8K tokenizer -> 0 waits.
        - Cold 4,096-tok leader (lead_warm_prefix == 0) + same-prefix 64K tokenizer -> 0 waits.
        - Warm leader (lead_eff=45, budget 16,339) + unrelated 18K cold tokenizer -> 0 waits (no 1.25x inflation)."""

        def run_case(
            *,
            lead_prompt: list[int],
            lead_unread: int,
            sib_same_sig: bool,
            sib_est_tokens: int,
            decode_cap: int = 0,
            busy_other_slot: bool = False,
        ):
            e = _make_engine(n=4, co_read=1, radix_prefix=1)
            e.info["coalesce_warm_unread_auto"] = 1
            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.active_decode_slots.add(0)
            if busy_other_slot:
                e.slot_busy[1] = True
                e.slot_claims.add(1)
                e.active_decode_slots.add(1)

            lead_sig = hash("lead-sig-major1-" + ("a" * 4096))
            sib_sig = lead_sig if sib_same_sig else hash("other-sig-major1-" + ("b" * 4096))
            lead_c = threading.Event()
            lead_c._strata_prefix_sig = lead_sig
            sib_c = threading.Event()
            e.begin_tokenizing(sib_c, prefix_sig=sib_sig, est_tokens=sib_est_tokens)

            orig_cv = e.slot_cv
            wait_calls = 0

            class CountingCV:
                def __enter__(self):
                    return orig_cv.__enter__()

                def __exit__(self, *args):
                    return orig_cv.__exit__(*args)

                def wait(self, timeout=None):
                    nonlocal wait_calls
                    wait_calls += 1
                    return orig_cv.wait(timeout=timeout)

                def notify_all(self):
                    return orig_cv.notify_all()

                def notify(self, n=1):
                    return orig_cv.notify(n)

            e.slot_cv = CountingCV()
            e._send_bco = lambda slot, prompt, payload_bytes=None: None
            try:
                with mock.patch.dict(os.environ, {}, clear=False), \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_DECODE_CAP", decode_cap), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                    for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                        os.environ.pop(k, None)
                    t0 = time.monotonic()
                    picked = e._coalesce(lead_c, lead_prompt, skip_wait=False, lead_unread=lead_unread)
                    dt = time.monotonic() - t0
            finally:
                e.slot_cv = orig_cv
                e.end_tokenizing(sib_c)
            return picked, wait_calls, dt

        warm_20k = [200 + (i % 500) for i in range(20045)]
        cold_16k = _conv_tokens(10, 16000)
        cold_4k = _conv_tokens(11, 4096)

        cases = (
            ("decode_cap_512_vs_8k", warm_20k, 35, False, 8000, 512, True),
            ("cold_16k_vs_8k", cold_16k, 16000, False, 8000, 0, False),
            ("cold_4k_vs_same_prefix_64k", cold_4k, 4096, True, 64000, 0, False),
            ("warm_vs_unrelated_18k", warm_20k, 45, False, 18000, 0, False),
        )
        for name, prompt, unread, same_sig, est, dcap, busy_other in cases:
            with self.subTest(case=name):
                picked, wait_calls, dt = run_case(
                    lead_prompt=prompt,
                    lead_unread=unread,
                    sib_same_sig=same_sig,
                    sib_est_tokens=est,
                    decode_cap=dcap,
                    busy_other_slot=busy_other,
                )
                self.assertEqual(picked, 0)
                self.assertEqual(wait_calls, 0, f"{name}: expected 0 slot_cv.wait calls, got {wait_calls}")
                self.assertLess(dt, 0.020, f"{name}: stalled {dt * 1000:.1f} ms")

    def test_quiesce_batch_and_turn_end_tokenizing_to_prevent_circular_wait(self):
        """MAJOR #2: multimodal _quiesce_batch() and _turn() must call engine.end_tokenizing(cancel)
        before waiting on live_reqs / fifo, breaking any circular wait with a live text leader."""
        e = _make_engine(n=4, co_read=1, radix_prefix=1)
        e.info["coalesce_warm_unread_auto"] = 1
        shared = [200 + (i % 500) for i in range(4096)]
        lead_prompt = shared + [500000 + j for j in range(45)]
        e._record_recent_seq(shared, len(shared))
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        e._send_bco = lambda slot, prompt, payload_bytes=None: None

        # Minimal Service shell carrying _quiesce_batch and _turn state.
        svc = object.__new__(server.Service)
        svc.engine = e
        svc.status_lock = threading.Lock()
        svc._vision_cond = threading.Condition(svc.status_lock)
        svc._vision_quiesce_depth = 0
        svc._vision_quiescing = False
        svc.live_reqs = 1
        svc.vram_wait_s = 5.0
        svc.queue_timeout_s = None
        svc.fifo = threading.Lock()

        mm_cancel = threading.Event()
        e.begin_tokenizing(mm_cancel)
        self.assertEqual(e._tokenizing_reqs, 1)

        mm_entered_quiesce = threading.Event()
        mm_done = threading.Event()
        mm_err: list[str] = []

        def run_mm():
            try:
                mm_entered_quiesce.set()
                with svc._quiesce_batch(mm_cancel, timeout=2.0):
                    pass
            except Exception as exc:  # noqa: BLE001
                mm_err.append(repr(exc))
            finally:
                mm_done.set()

        t_mm = threading.Thread(target=run_mm)
        t_mm.start()
        mm_entered_quiesce.wait(2.0)

        # Text leader enters _coalesce() while holding live_reqs=1: because _quiesce_batch() drops
        # mm_cancel from _tokenizing_tokens immediately before waiting on live_reqs, the leader
        # wakes promptly (not stalled for 150 ms!) and releases live_reqs so multimodal proceeds.
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                os.environ.pop(k, None)
            t0 = time.monotonic()
            picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=False, lead_unread=45)
            dt_lead = time.monotonic() - t0

        with svc.status_lock:
            svc.live_reqs = 0
            svc._vision_cond.notify_all()
        t_mm.join(5.0)
        self.assertEqual(picked, 0)
        self.assertEqual(mm_err, [])
        self.assertTrue(mm_done.is_set())
        self.assertEqual(e._tokenizing_reqs, 0)
        self.assertLess(dt_lead, 0.050, f"text leader stalled on multimodal _quiesce_batch: {dt_lead * 1000:.1f} ms")

        # Also verify _turn(cancel) releases end_tokenizing(cancel) before blocking on self.fifo.
        mm2_cancel = threading.Event()
        e.begin_tokenizing(mm2_cancel)
        self.assertEqual(e._tokenizing_reqs, 1)
        svc.fifo.acquire()
        t2_done = threading.Event()

        def run_mm2():
            with svc._turn(mm2_cancel):
                pass
            t2_done.set()

        t2 = threading.Thread(target=run_mm2)
        t2.start()
        deadline = time.monotonic() + 2.0
        while e._tokenizing_reqs != 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(e._tokenizing_reqs, 0, "_turn(cancel) must call end_tokenizing before blocking on fifo")
        svc.fifo.release()
        t2.join(5.0)
        self.assertTrue(t2_done.is_set())

    def test_background_leader_exits_coalesce_immediately_when_foreground_arrives(self):
        """MAJOR #3: a PRIORITY_BACKGROUND leader waiting in _coalesce() (tok_wait or burst-settle)
        must return 0 immediately as soon as a PRIORITY_FOREGROUND request arrives."""
        shared = [200 + (i % 600) for i in range(4096)]
        prompts = [shared + [610000 + r * 100 + j for j in range(45)] for r in range(5)]

        for phase in ("tok_wait", "burst_settle"):
            with self.subTest(phase=phase):
                e = _make_engine(n=8, co_read=1, radix_prefix=1)
                e.info["coalesce_warm_unread_auto"] = 1
                e._record_recent_seq(shared, len(shared))
                e.slot_busy[0] = True
                e.slot_claims.add(0)
                e.active_decode_slots.add(0)
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

                lead_c = threading.Event()
                lead_c._strata_priority = server.PRIORITY_BACKGROUND
                lead_c._strata_prefix_sig = hash("bg-lead-" + ("k" * 4096))

                bg_sib = threading.Event()
                bg_sib._strata_priority = server.PRIORITY_BACKGROUND
                if phase == "tok_wait":
                    e.begin_tokenizing(bg_sib, prefix_sig=lead_c._strata_prefix_sig, est_tokens=len(prompts[1]))
                else:
                    ts = time.monotonic()
                    e.arrivals.extend([ts] * 3)
                    for idx in (1, 2):
                        c_bg = threading.Event()
                        c_bg._strata_priority = server.PRIORITY_BACKGROUND
                        e.wait_lens.append([len(prompts[idx]), ts, True, prompts[idx], c_bg, server.PRIORITY_BACKGROUND])

                fg_c = threading.Event()
                fg_c._strata_priority = server.PRIORITY_FOREGROUND

                def arrive_fg():
                    time.sleep(0.010)
                    with e.slot_cv:
                        ts_fg = time.monotonic()
                        e.wait_lens.append([len(prompts[3]), ts_fg, True, prompts[3], fg_c, server.PRIORITY_FOREGROUND])
                        e.arrivals.append(ts_fg)
                        e.slot_cv.notify_all()

                t_fg = threading.Thread(target=arrive_fg)
                t_fg.start()
                try:
                    with mock.patch.dict(os.environ, {}, clear=False), \
                         mock.patch.object(e, "COALESCE_WARM_SETTLE_IDLE_S", 0.200), \
                         mock.patch.object(e, "COALESCE_WARM_SETTLE_MAX_S", 0.200), \
                         mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                         mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                         mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                        for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                            os.environ.pop(k, None)
                        t0 = time.monotonic()
                        picked = e._coalesce(lead_c, prompts[0], skip_wait=False, lead_unread=45)
                        dt = time.monotonic() - t0
                finally:
                    t_fg.join(5.0)
                    e.end_tokenizing(bg_sib)

                self.assertEqual(picked, 0, f"{phase}: background leader must abort coalescing for foreground")
                self.assertEqual(sent, [])
                self.assertLess(dt, 0.060, f"{phase}: background leader did not preempt promptly ({dt * 1000:.1f} ms)")

    def test_avail_room_and_eligible_waiter_count_stop_wait_once_free_slots_filled(self):
        """MINOR #5: _coalesce() bounds wait target by live avail_room (min(free_slots, decode_room))
        and counts only eligible waiters (ignoring cancelled, slot_co_ok, prompt=None, cvec mismatch,
        and decision.field entries)."""
        shared = [200 + (i % 600) for i in range(4096)]
        prompts = [shared + [620000 + r * 100 + j for j in range(45)] for r in range(8)]

        # 1) n=8 (want_followers=7), but 5 slots are already busy decoding -> avail_room=2.
        #    With 2 eligible waiters already queued and a matching-prefix peer still tokenizing,
        #    _coalesce() must exit with 0 waits and pick the 2 eligible followers immediately!
        e = _make_engine(n=8, co_read=1, radix_prefix=1)
        e.info["coalesce_warm_unread_auto"] = 1
        e._record_recent_seq(shared, len(shared))
        for s in range(6):  # slot 0 (leader) + slots 1..5 busy -> only slots 6, 7 free (avail_room=2)
            e.slot_busy[s] = True
            e.slot_claims.add(s)
            e.active_decode_slots.add(s)

        lead_sig = hash("avail-room-" + ("r" * 4096))
        lead_c = threading.Event()
        lead_c._strata_prefix_sig = lead_sig
        lead_c._strata_cvec = 0
        sib_tok = threading.Event()
        e.begin_tokenizing(sib_tok, prefix_sig=lead_sig, est_tokens=len(prompts[3]))

        ts = time.monotonic()
        e.arrivals.extend([ts] * 3)
        c1, c2 = threading.Event(), threading.Event()
        c1._strata_cvec = 0
        c2._strata_cvec = 0
        e.wait_lens = [
            [len(prompts[1]), ts, True, prompts[1], c1],
            [len(prompts[2]), ts, True, prompts[2], c2],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
        orig_cv = e.slot_cv
        wait_calls = 0

        class CountingCV:
            def __enter__(self):
                return orig_cv.__enter__()

            def __exit__(self, *args):
                return orig_cv.__exit__(*args)

            def wait(self, timeout=None):
                nonlocal wait_calls
                wait_calls += 1
                return orig_cv.wait(timeout=timeout)

            def notify_all(self):
                return orig_cv.notify_all()

            def notify(self, n=1):
                return orig_cv.notify(n)

        e.slot_cv = CountingCV()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                picked = e._coalesce(lead_c, prompts[0], skip_wait=False, lead_unread=45)
        finally:
            e.slot_cv = orig_cv
            e.end_tokenizing(sib_tok)

        self.assertEqual(picked, 2)
        self.assertEqual(sent, [6, 7])
        self.assertEqual(wait_calls, 0, "must stop immediately once eligible waiters fill avail_room=2")

        # 2) Ineligible entries in wait_lens (cancelled, prompt=None, cvec mismatch, decision.field, slot_co_ok)
        #    must NOT trigger the cur_waiters >= 2 burst-settle!
        e2 = _make_engine(n=8, co_read=1, radix_prefix=1)
        e2.info["coalesce_warm_unread_auto"] = 1
        e2._record_recent_seq(shared, len(shared))
        e2.slot_busy[0] = True
        e2.slot_claims.add(0)
        e2.active_decode_slots.add(0)
        e2.slot_busy[1] = True
        e2.slot_claims.add(1)
        e2.slot_co_ok.add(1)

        lead_c2 = threading.Event()
        lead_c2._strata_cvec = 0
        c_ok = threading.Event()
        c_ok._strata_cvec = 0
        c_can = threading.Event()
        c_can.set()
        c_cvec = threading.Event()
        c_cvec._strata_cvec = 1
        c_dec = threading.Event()
        c_dec._strata_decision = type("_Dec", (), {"field": "choice"})()
        c_co_ok = threading.Event()
        c_co_ok._strata_preslot = 1
        c_co_ok._strata_preslot_gen = e2.gen

        ts2 = time.monotonic()
        e2.arrivals.extend([ts2] * 6)
        e2.wait_lens = [
            [len(prompts[1]), ts2, True, prompts[1], c_ok],      # only 1 eligible waiter!
            [len(prompts[2]), ts2, True, prompts[2], c_can],     # cancelled
            [len(prompts[3]), ts2, True, None, threading.Event()],  # prompt is None
            [len(prompts[4]), ts2, True, prompts[4], c_cvec],    # mismatched cvec
            [len(prompts[5]), ts2, True, prompts[5], c_dec],     # decision field
            [len(prompts[6]), ts2, True, prompts[6], c_co_ok],   # already confirmed in slot_co_ok
        ]
        e2._send_bco = lambda slot, prompt, payload_bytes=None: None
        orig_cv2 = e2.slot_cv
        waits2 = 0

        class CountingCV2:
            def __enter__(self):
                return orig_cv2.__enter__()

            def __exit__(self, *args):
                return orig_cv2.__exit__(*args)

            def wait(self, timeout=None):
                nonlocal waits2
                waits2 += 1
                return orig_cv2.wait(timeout=timeout)

            def notify_all(self):
                return orig_cv2.notify_all()

            def notify(self, n=1):
                return orig_cv2.notify(n)

        e2.slot_cv = CountingCV2()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                e2._coalesce(lead_c2, prompts[0], skip_wait=False, lead_unread=45)
        finally:
            e2.slot_cv = orig_cv2

        self.assertEqual(waits2, 0, "ineligible wait_lens entries must not trigger cur_waiters >= 2 settle wait")

    def test_cold_4x8k_unshared_zero_warm_tok_wait_and_matches_off_baseline(self):
        """Cold 4x8K unshared (distinct prefix_sig, lead_eff == len(lead_prompt)):
        - 0 warm_tok_wait / can_warm_settle slot_cv.wait calls while unrelated 8K peers tokenize or queue;
        - exact parity with STRATA_COALESCE_WARM_UNREAD=0 for both 8230-tok (0 picked) and 8000-tok (1 picked)."""
        for plen, want_picked_queued in ((8230, 0), (8000, 1)):
            with self.subTest(plen=plen):
                prompts = [_conv_tokens(r, plen) for r in range(4)]

                # 1) Tokenizing unrelated cold 8K peers: 0 slot_cv.wait calls, < 20 ms, 0 BCO.
                e = _make_engine(n=4, co_read=1, radix_prefix=1)
                e.info["coalesce_warm_unread_auto"] = 1
                e.slot_busy[0] = True
                e.slot_claims.add(0)
                e.active_decode_slots.add(0)

                lead_c = threading.Event()
                lead_c._strata_prefix_sig = hash(f"cold-8k-lead-{plen}-" + ("a" * 4096))
                sibs = [threading.Event() for _ in range(3)]
                for idx, sc in enumerate(sibs, start=1):
                    e.begin_tokenizing(
                        sc,
                        prefix_sig=hash(f"cold-8k-sib-{plen}-{idx}-" + ("b" * 4096)),
                        est_tokens=plen,
                    )

                orig_cv = e.slot_cv
                wait_calls = 0

                class CountingCV:
                    def __enter__(self):
                        return orig_cv.__enter__()

                    def __exit__(self, *args):
                        return orig_cv.__exit__(*args)

                    def wait(self, timeout=None):
                        nonlocal wait_calls
                        wait_calls += 1
                        return orig_cv.wait(timeout=timeout)

                    def notify_all(self):
                        return orig_cv.notify_all()

                    def notify(self, n=1):
                        return orig_cv.notify(n)

                e.slot_cv = CountingCV()
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))
                try:
                    with mock.patch.dict(os.environ, {}, clear=False), \
                         mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                         mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                         mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                        for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                            os.environ.pop(k, None)
                        t0 = time.monotonic()
                        picked_tok = e._coalesce(lead_c, prompts[0], skip_wait=False)
                        dt = time.monotonic() - t0
                finally:
                    e.slot_cv = orig_cv
                    for sc in sibs:
                        e.end_tokenizing(sc)

                self.assertEqual(picked_tok, 0)
                self.assertEqual(sent, [])
                self.assertEqual(wait_calls, 0, "cold 8K leader must not enter warm_tok_wait on unrelated peers")
                self.assertLess(dt, 0.020)

                # 2) 2 unrelated cold 8K waiters already queued (cur_waiters == 2 < avail_room == 3):
                #    0 settle waits and identical picked count to STRATA_COALESCE_WARM_UNREAD=0.
                picked_by_env = {}
                for env_val in ("0", "1"):
                    eq = _make_engine(n=4, co_read=1, radix_prefix=1)
                    eq.slot_busy[0] = True
                    eq.slot_claims.add(0)
                    eq.active_decode_slots.add(0)
                    now = time.monotonic()
                    eq.arrivals.extend([now] * 3)
                    eq.wait_lens = [
                        [plen, now, True, prompts[1], threading.Event()],
                        [plen, now, True, prompts[2], threading.Event()],
                    ]
                    eq._send_bco = lambda slot, prompt, payload_bytes=None: None
                    orig_cv_q = eq.slot_cv
                    waits_q = 0

                    class CountingCVQ:
                        def __enter__(self):
                            return orig_cv_q.__enter__()

                        def __exit__(self, *args):
                            return orig_cv_q.__exit__(*args)

                        def wait(self, timeout=None):
                            nonlocal waits_q
                            waits_q += 1
                            return orig_cv_q.wait(timeout=timeout)

                        def notify_all(self):
                            return orig_cv_q.notify_all()

                        def notify(self, n=1):
                            return orig_cv_q.notify(n)

                    eq.slot_cv = CountingCVQ()
                    try:
                        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": env_val}, clear=False), \
                             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                            os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
                            os.environ.pop("STRATA_COALESCE_SOLO_WAIT", None)
                            picked_by_env[env_val] = eq._coalesce(threading.Event(), prompts[0], skip_wait=False)
                    finally:
                        eq.slot_cv = orig_cv_q
                    self.assertEqual(waits_q, 0, f"cold leader (env={env_val}) must not enter burst-settle wait")
                self.assertEqual(picked_by_env["0"], want_picked_queued)
                self.assertEqual(picked_by_env["1"], picked_by_env["0"])

    def test_warm_4x8k_unshared_mid_branch_rejects_non_shared_bco_and_zero_waits(self):
        """Warm 4x8K unshared Wave 2 (distinct prefix_sig, 0% shared prefix, mid-sequence radix branch
        ~30 unread after Wave 1 cold_q + 128 gen):
        - rejects destructive non-shared BCO across slot_held, post-eviction _recent_seqs (exact & compact),
          and direct lead_unread=30 callers;
        - performs 0 warm_tok_wait / settle waits for distinct-prefix 8K peers;
        - preserves single-wave coalescing for shared-prefix 4x8K / 4x32K mid-branch waves and 64x1600 linear rooms."""
        bases_8200 = [_conv_tokens(r, 8200) for r in range(4)]
        wave1_seqs = [
            bases_8200[r] + [400000 + r * 500 + j for j in range(30)] + [450000 + r * 500 + j for j in range(128)]
            for r in range(4)
        ]
        wave2_prompts = [bases_8200[r] + [500000 + r * 500 + j for j in range(30)] for r in range(4)]

        modes = (
            ("slot_held_and_recent", True, False, None),
            ("post_eviction_recent_only", False, False, None),
            ("post_eviction_compact_recent", False, True, None),
            ("direct_lead_unread_30", True, False, 30),
        )
        for mode, seed_slots, long_est, explicit_lu in modes:
            with self.subTest(mode=mode):
                e = _make_engine(n=4, co_read=1, radix_prefix=1)
                e.info["coalesce_warm_unread_auto"] = 1
                with mock.patch.object(server, "ADMIT_LONG_PREFIX_EST", long_est):
                    for r in range(4):
                        if seed_slots:
                            _seed_warm_slot(e, r, wave1_seqs[r])
                        else:
                            # Evicted / mismatched slot_held while _recent_seqs still remembers Wave 1.
                            _seed_warm_slot(e, r, _conv_tokens(100 + r, 500))
                        e._record_recent_seq(wave1_seqs[r], 8230)
                saved_held = [list(e.slot_held[r]) for r in range(4)]
                e.slot_busy[0] = True
                e.slot_claims.add(0)
                e.active_decode_slots.add(0)

                lead_c = threading.Event()
                lead_c._strata_prefix_sig = hash(f"warm-8k-lead-{mode}-" + ("a" * 4096))
                tok_sibs = [threading.Event() for _ in range(3)]
                for idx, sc in enumerate(tok_sibs, start=1):
                    e.begin_tokenizing(
                        sc,
                        prefix_sig=hash(f"warm-8k-sib-{mode}-{idx}-" + ("b" * 4096)),
                        est_tokens=len(wave2_prompts[idx]),
                    )

                now = time.monotonic()
                e.arrivals.extend([now] * 3)
                # Put 2 disjoint 8K peers in wait_lens (cur_waiters=2 < avail_room=3) AND 1 still tokenizing.
                e.end_tokenizing(tok_sibs[0])
                e.end_tokenizing(tok_sibs[1])
                f_cancels = [threading.Event(), threading.Event()]
                e.wait_lens = [
                    [len(wave2_prompts[1]), now, True, wave2_prompts[1], f_cancels[0]],
                    [len(wave2_prompts[2]), now, True, wave2_prompts[2], f_cancels[1]],
                ]

                orig_cv = e.slot_cv
                wait_calls = 0

                class CountingCV:
                    def __enter__(self):
                        return orig_cv.__enter__()

                    def __exit__(self, *args):
                        return orig_cv.__exit__(*args)

                    def wait(self, timeout=None):
                        nonlocal wait_calls
                        wait_calls += 1
                        return orig_cv.wait(timeout=timeout)

                    def notify_all(self):
                        return orig_cv.notify_all()

                    def notify(self, n=1):
                        return orig_cv.notify(n)

                e.slot_cv = CountingCV()
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))
                try:
                    with mock.patch.object(server, "ADMIT_LONG_PREFIX_EST", long_est), \
                         mock.patch.dict(os.environ, {}, clear=False), \
                         mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                         mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                         mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                        for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                            os.environ.pop(k, None)
                        t0 = time.monotonic()
                        picked = e._coalesce(lead_c, wave2_prompts[0], skip_wait=False, lead_unread=explicit_lu)
                        dt = time.monotonic() - t0
                finally:
                    e.slot_cv = orig_cv
                    e.end_tokenizing(tok_sibs[2])

                self.assertEqual(picked, 0, f"{mode}: unshared 8230-tok mid-branch must not BCO-coalesce")
                self.assertEqual(sent, [])
                self.assertEqual(wait_calls, 0, f"{mode}: unshared 8K mid-branch must do 0 tok/settle waits")
                self.assertLess(dt, 0.020)
                for idx, fc in enumerate(f_cancels, start=1):
                    self.assertIsNone(getattr(fc, "_strata_preslot", None))
                    self.assertFalse(getattr(fc, "_strata_co", False))
                    self.assertFalse(e.slot_busy[idx])
                    self.assertEqual(e.slot_held[idx], saved_held[idx])

        # Exact parity check at 8030 tokens (8030 + 8030 = 16060 <= 16384, 3*8030 = 24090 > 16384):
        # ON must match OFF (at most 1 follower, NEVER 3 followers from 30+30+30+30 mis-estimate).
        bases_8000 = [_conv_tokens(r, 8000) for r in range(4)]
        w1_8000 = [bases_8000[r] + [410000 + r * 500 + j for j in range(158)] for r in range(4)]
        w2_8030 = [bases_8000[r] + [510000 + r * 500 + j for j in range(30)] for r in range(4)]
        for env_val in ("0", "1"):
            e8 = _make_engine(n=4, co_read=1, radix_prefix=1)
            for r in range(4):
                _seed_warm_slot(e8, r, w1_8000[r])
                e8._record_recent_seq(w1_8000[r], 8030)
            e8.slot_busy[0] = True
            e8.slot_claims.add(0)
            e8.active_decode_slots.add(0)
            now = time.monotonic()
            e8.arrivals.extend([now] * 4)
            e8.wait_lens = [[len(w2_8030[r]), now, True, w2_8030[r], threading.Event()] for r in range(1, 4)]
            e8._send_bco = lambda slot, prompt, payload_bytes=None: None
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": env_val}), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                picked_8030 = e8._coalesce(threading.Event(), w2_8030[0], skip_wait=True)
            self.assertEqual(picked_8030, 1, f"8030-tok unshared warm (env={env_val}) must budget full 8030 (pick 1, not 3)")

        # Positive controls: shared-prefix 4x8K and 4x32K Wave 2 mid-branches STILL coalesce all 3 followers!
        for pfx_len in (8200, 32768):
            with self.subTest(shared_mid_branch=pfx_len):
                shared_pfx = [200 + (i % 600) for i in range(pfx_len)]
                w1_sh = shared_pfx + [420000 + j for j in range(158)]
                w2_sh = [shared_pfx + [520000 + r * 100 + j for j in range(30)] for r in range(4)]
                es = _make_engine(n=4, co_read=1, radix_prefix=1)
                es.info["coalesce_warm_unread_auto"] = 1
                for r in range(4):
                    _seed_warm_slot(es, r, w1_sh)
                es._record_recent_seq(w1_sh, pfx_len + 30)
                es.slot_busy[0] = True
                es.slot_claims.add(0)
                es.active_decode_slots.add(0)
                now = time.monotonic()
                es.arrivals.extend([now] * 4)
                sh_cancels = [threading.Event() for _ in range(3)]
                es.wait_lens = [[len(w2_sh[r]), now, True, w2_sh[r], sh_cancels[r - 1]] for r in range(1, 4)]
                sh_sent = []
                es._send_bco = lambda slot, prompt, payload_bytes=None: sh_sent.append(slot)
                with mock.patch.dict(os.environ, {}, clear=False), \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                    for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                        os.environ.pop(k, None)
                    picked_sh = es._coalesce(threading.Event(), w2_sh[0], skip_wait=True)
                self.assertEqual(picked_sh, 3, f"shared {pfx_len} mid-branch must coalesce all 3 followers in 1 wave")
                self.assertEqual(len(sh_sent), 3)

    def test_warm_4x8k_unshared_retry_slot_preserves_linear_est_across_leaders(self):
        """A >4K mid-branch follower assigned a retry_slot by a shared-prefix Wave 1 leader caches both
        _strata_warm_unread_est=30 and _strata_warm_linear_est=8230; a disjoint Wave 2 leader at the same
        epoch must reject it (fallback to 8230), and a shared Wave 3 leader re-coalesces it with 0 recomputes."""
        shared_8200 = [200 + (i % 600) for i in range(8200)]
        w1_shared = shared_8200 + [430000 + j for j in range(158)]
        lead_sh1 = shared_8200 + [530000 + j for j in range(30)]
        f1 = shared_8200 + [531000 + j for j in range(30)]
        f2 = shared_8200 + [532000 + j for j in range(30)]
        lead_sh3 = shared_8200 + [533000 + j for j in range(30)]

        # Disjoint 8230-tok Wave 2 leader (own Wave 1 mid-branch in _recent_seqs).
        other_8200 = _conv_tokens(9, 8200)
        w1_other = other_8200 + [440000 + j for j in range(158)]
        lead_disjoint = other_8200 + [540000 + j for j in range(30)]

        e = _make_engine(n=4, co_read=1, radix_prefix=1)
        e._record_recent_seq(w1_shared, 8230)
        e._record_recent_seq(w1_other, 8230)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        now = time.monotonic()
        e.arrivals.extend([now] * 4)
        c1, c2 = threading.Event(), threading.Event()
        e.wait_lens = [
            [len(f1), now, True, f1, c1],
            [len(f2), now, True, f2, c2],
        ]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

        # Wave 1 (shared leader): picks f1 & f2, caching raw est=30 and linear est=8230.
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(threading.Event(), lead_sh1, skip_wait=True), 2)
        self.assertEqual(c1._strata_warm_unread_est, 30)
        self.assertEqual(c1._strata_warm_linear_est, 8230)
        self.assertEqual(c2._strata_warm_unread_est, 30)
        self.assertEqual(c2._strata_warm_linear_est, 8230)

        # Wave 2 (disjoint 8230 mid-branch leader at same epoch): rejects both f1 & f2 (8230+8230 > 16384).
        sent.clear()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(threading.Event(), lead_disjoint, skip_wait=True), 0)
        self.assertEqual(sent, [])
        self.assertEqual(c1._strata_warm_unread_est, 30)
        self.assertEqual(c1._strata_warm_linear_est, 8230)

        # Wave 3 (shared leader at same epoch): re-coalesces both from cache with 0 follower recomputations.
        sent.clear()
        est_calls = 0
        orig_est = e._estimate_coalesce_warm_unread_locked

        def spy_est(*args, **kwargs):
            nonlocal est_calls
            est_calls += 1
            return orig_est(*args, **kwargs)

        with mock.patch.object(e, "_estimate_coalesce_warm_unread_locked", side_effect=spy_est), \
             mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            self.assertEqual(e._coalesce(threading.Event(), lead_sh3, skip_wait=True, lead_unread=30), 2)
        self.assertEqual(sent, [1, 2])
        self.assertEqual(est_calls, 0)

    def test_lead_nonshared_radix_branch_monotonic_budget_and_log_mixed_order(self):
        """Under lead_nonshared_radix_branch (len=8230, lead_eff=30, lead_linear_eff=8230), eff_lead
        must stay monotonically latched at lead_linear_eff once any non-fork follower is picked,
        regardless of arrival order ([F1_nonfork, F2_forksafe] vs [F2_forksafe, F1_nonfork]), and
        the coalesce log must report lead_linear_eff whenever a non-fork follower was admitted."""
        shared_8200 = [200 + (i % 600) for i in range(8200)]
        w1_lead = shared_8200 + [460000 + j for j in range(158)]
        lead_prompt = shared_8200 + [560000 + j for j in range(30)]  # 8230: unread=30, linear=8230
        f1_nonfork = _conv_tokens(11, 1600)                         # disjoint cold 1600: f_unread=1600
        f2_forksafe = shared_8200 + [561000 + j for j in range(30)]  # 8230, lcp=8200: fork_safe, f_unread=30

        # Case 1 (tight budget = 9850): 8230 + 1600 = 9830 <= 9850, 8230 + 1600 + 30 = 9860 > 9850.
        # Both arrival orders must strictly respect co_tok_lim=9850 (pick only 1 follower).
        tight_cases = (
            ("tight_nonfork_first", [("nonfork", f1_nonfork), ("forksafe", f2_forksafe)], [len(f1_nonfork)], "8230 unread/8230 total"),
            ("tight_forksafe_first", [("forksafe", f2_forksafe), ("nonfork", f1_nonfork)], [len(f2_forksafe)], "30 unread/8230 total"),
        )
        for name, followers, want_lens, want_log_lead in tight_cases:
            with self.subTest(case=name):
                e = _make_engine(n=4, co_read=1, radix_prefix=1)
                e._record_recent_seq(w1_lead, 8230)
                e.slot_busy[0] = True
                e.slot_claims.add(0)
                e.active_decode_slots.add(0)
                now = time.monotonic()
                e.arrivals.extend([now] * 3)
                cancels = {tag: threading.Event() for tag, _ in followers}
                e.wait_lens = [[len(p), now, True, p, cancels[tag]] for tag, p in followers]
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(len(prompt))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), \
                     mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}, clear=False), \
                     mock.patch.object(server, "COALESCE_TOKENS", 9850), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                    os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
                    os.environ.pop("STRATA_COALESCE_SOLO_WAIT", None)
                    picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True)
                self.assertEqual(picked, 1, f"{name}: must not exceed co_tok_lim=9850; sent={sent}")
                self.assertEqual(sent, want_lens)
                rejected_tag = followers[1][0]
                self.assertIsNone(getattr(cancels[rejected_tag], "_strata_preslot", None))
                self.assertFalse(getattr(cancels[rejected_tag], "_strata_co", False))
                self.assertIn(f"read with this request's {want_log_lead}", buf.getvalue())

        # Case 2 (loose budget = 9900): 8230 + 1600 + 30 = 9860 <= 9900.
        # Both arrival orders admit both followers and MUST log lead_linear_eff=8230 (not 30).
        for name, followers in (
            ("loose_nonfork_first", [("nonfork", f1_nonfork), ("forksafe", f2_forksafe)]),
            ("loose_forksafe_first", [("forksafe", f2_forksafe), ("nonfork", f1_nonfork)]),
        ):
            with self.subTest(case=name):
                e = _make_engine(n=4, co_read=1, radix_prefix=1)
                e._record_recent_seq(w1_lead, 8230)
                e.slot_busy[0] = True
                e.slot_claims.add(0)
                e.active_decode_slots.add(0)
                now = time.monotonic()
                e.arrivals.extend([now] * 3)
                e.wait_lens = [[len(p), now, True, p, threading.Event()] for _, p in followers]
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(len(prompt))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), \
                     mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}, clear=False), \
                     mock.patch.object(server, "COALESCE_TOKENS", 9900), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                    os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
                    os.environ.pop("STRATA_COALESCE_SOLO_WAIT", None)
                    picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True)
                self.assertEqual(picked, 2, f"{name}: both followers fit within 9900; sent={sent}")
                self.assertIn("read with this request's 8230 unread/8230 total", buf.getvalue())
                self.assertNotIn("read with this request's 30 unread/8230 total", buf.getvalue())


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

    def test_generate_batched_hold_key_blocks_long_bco_and_cleans_up_for_reused_cancel_pass2(self):
        """End-to-end generate_batched(): HOLD_KEY on >16K short-suffix shared prefix sets _strata_has_hold
        (blocking BCO follower coalescing) and cleans it up in finally so reusing the same cancel in Pass 2
        does not leak a stale True flag."""
        self.start(slots=4, more=("--co-read", "--radix-prefix", "--ctx", "65536", "--bintok"))

        shared = [200 + (i % 600) for i in range(32768)]
        prompts = [shared + [720000 + r * 100 + j for j in range(45)] for r in range(3)]
        self.engine._record_recent_seq(shared, len(shared))

        reused_cancel = threading.Event()
        orig_coalesce = self.engine._coalesce

        # Pass 1: all 3 requests carry HOLD_KEY (including reused_cancel) -> _strata_has_hold=True blocks BCO.
        pass1_obs: list[tuple[bool, list[bool], int]] = []

        def spy_pass1(cancel, lead_prompt, skip_wait=False, lead_unread=None):
            with self.engine.slot_cv:
                waiter_holds = [bool(getattr(e[4], "_strata_has_hold", False)) for e in self.engine.wait_lens if len(e) > 4]
            picked = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait, lead_unread=lead_unread)
            pass1_obs.append((bool(getattr(cancel, "_strata_has_hold", False)), waiter_holds, picked))
            return picked

        p1_cancels = [reused_cancel, threading.Event(), threading.Event()]
        p1_out, p1_errs = {}, []
        self.engine.ctl.acquire()

        def run_p1(idx: int):
            try:
                p1_out[idx] = [
                    t for t in self.engine.generate_batched(
                        prompts[idx], 4, {server.HOLD_KEY: (16, 257)}, p1_cancels[idx]
                    )
                    if t is not None
                ]
            except Exception as exc:  # noqa: BLE001
                p1_errs.append((idx, repr(exc)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_pass1), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            ts = [threading.Thread(target=run_p1, args=(i,)) for i in range(3)]
            for t in ts:
                t.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self.engine.slot_cv:
                    if len(self.engine.wait_lens) == 3:
                        break
                time.sleep(0.005)
            self.engine.ctl.release()
            for t in ts:
                t.join(30)

        self.assertEqual(p1_errs, [])
        self.assertEqual(len(p1_out), 3)
        self.assertTrue(pass1_obs)
        self.assertTrue(pass1_obs[0][0], "leader should carry _strata_has_hold=True during Pass 1")
        self.assertEqual(pass1_obs[0][1], [True, True], "waiters should carry _strata_has_hold=True during Pass 1")
        self.assertEqual(pass1_obs[0][2], 0, "HOLD_KEY followers >16K must not coalesce in Pass 1")
        for c in p1_cancels:
            self.assertFalse(getattr(c, "_strata_has_hold", False), "Pass 1 finally must clear _strata_has_hold")

        # Pass 2: reuse the exact same `reused_cancel` WITHOUT HOLD_KEY -> flag stays False and wave coalesces!
        self.engine._clear_recent_seqs()
        self.engine._record_recent_seq(shared, len(shared))
        pass2_obs: list[tuple[bool, list[bool], int]] = []

        def spy_pass2(cancel, lead_prompt, skip_wait=False, lead_unread=None):
            with self.engine.slot_cv:
                waiter_holds = [bool(getattr(e[4], "_strata_has_hold", False)) for e in self.engine.wait_lens if len(e) > 4]
            picked = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait, lead_unread=lead_unread)
            pass2_obs.append((bool(getattr(cancel, "_strata_has_hold", False)), waiter_holds, picked))
            return picked

        p2_cancels = [reused_cancel, threading.Event(), threading.Event()]
        p2_out, p2_errs = {}, []
        self.engine.ctl.acquire()

        def run_p2(idx: int):
            try:
                p2_out[idx] = [
                    t for t in self.engine.generate_batched(prompts[idx], 4, {}, p2_cancels[idx])
                    if t is not None
                ]
            except Exception as exc:  # noqa: BLE001
                p2_errs.append((idx, repr(exc)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_pass2), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            ts = [threading.Thread(target=run_p2, args=(i,)) for i in range(3)]
            for t in ts:
                t.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self.engine.slot_cv:
                    if len(self.engine.wait_lens) == 3:
                        break
                time.sleep(0.005)
            self.engine.ctl.release()
            for t in ts:
                t.join(30)

        self.assertEqual(p2_errs, [])
        self.assertEqual(len(p2_out), 3)
        self.assertTrue(pass2_obs)
        self.assertFalse(pass2_obs[0][0])
        self.assertEqual(pass2_obs[0][1], [False, False])
        self.assertEqual(pass2_obs[0][2], 2, "Pass 2 without HOLD_KEY must coalesce both >16K short-suffix followers")
        for c in p2_cancels:
            self.assertFalse(getattr(c, "_strata_has_hold", False))

        # Early cancel before _take_control returns must also clear _strata_has_hold.
        early_cancel = threading.Event()
        early_cancel.set()
        early_out = [
            t for t in self.engine.generate_batched(prompts[0], 4, {server.HOLD_KEY: (16, 257)}, early_cancel)
            if t is not None
        ]
        self.assertEqual(early_out, [])
        self.assertFalse(getattr(early_cancel, "_strata_has_hold", False))

    def test_generate_batched_cvec_retry_preserves_has_hold_after_preslot_release_and_clears_on_exit(self):
        """P2: if _cvec_try returns False once and _release_preslot_locked runs before re-entering _cvec_wait,
        generate_batched() must keep cancel._strata_has_hold=True for the retry and clear it to False on exit."""
        self.start(slots=4, more=("--co-read", "--radix-prefix", "--ctx", "32768", "--bintok"))

        prompt = _conv_tokens(1, 512)
        cancel = threading.Event()
        take_ctrl_holds: list[bool] = []
        coalesce_holds: list[bool] = []
        release_locked_calls = 0
        cvec_try_calls = 0

        orig_take_ctrl = self.engine._take_control
        orig_cvec_try = self.engine._cvec_try
        orig_rel_locked = self.engine._release_preslot_locked
        orig_coalesce = self.engine._coalesce

        def spy_take_ctrl(c, *args, **kwargs):
            if c is cancel:
                take_ctrl_holds.append(bool(getattr(c, "_strata_has_hold", False)))
            return (yield from orig_take_ctrl(c, *args, **kwargs))

        def spy_rel_locked(c):
            nonlocal release_locked_calls
            if c is cancel and getattr(c, "_strata_preslot", None) is not None:
                release_locked_calls += 1
            return orig_rel_locked(c)

        def flaky_cvec_try(my_cvec, born, cvec_gen_id):
            nonlocal cvec_try_calls
            cvec_try_calls += 1
            if cvec_try_calls == 1:
                # Simulate a preslot assigned while waiting so _release_preslot_locked actually executes.
                with self.engine.slot_cv:
                    self.engine.slot_busy[1] = True
                    self.engine.slot_claims.add(1)
                    self.engine.active_decode_slots.add(1)
                    cancel._strata_preslot = 1
                    cancel._strata_preslot_gen = born
                    cancel._strata_co = True
                return False
            return orig_cvec_try(my_cvec, born, cvec_gen_id)

        def spy_coalesce(c, lead_prompt, skip_wait=False, lead_unread=None):
            if c is cancel:
                coalesce_holds.append(bool(getattr(c, "_strata_has_hold", False)))
            return orig_coalesce(c, lead_prompt, skip_wait=skip_wait, lead_unread=lead_unread)

        # Keep slot 2 briefly marked busy so generate_batched takes the batched path and invokes _coalesce.
        with self.engine.slot_cv:
            self.engine.slot_busy[2] = True
            self.engine.slot_claims.add(2)
        try:
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "1"}), \
                 mock.patch.object(self.engine, "_take_control", side_effect=spy_take_ctrl), \
                 mock.patch.object(self.engine, "_cvec_try", side_effect=flaky_cvec_try), \
                 mock.patch.object(self.engine, "_release_preslot_locked", side_effect=spy_rel_locked), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=spy_coalesce), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                out = [
                    t for t in self.engine.generate_batched(prompt, 4, {server.HOLD_KEY: (16, 257)}, cancel)
                    if t is not None
                ]
        finally:
            with self.engine.slot_cv:
                self.engine.slot_busy[2] = False
                self.engine.slot_claims.discard(2)

        self.assertTrue(len(out) > 0)
        self.assertEqual(cvec_try_calls, 2)
        self.assertEqual(release_locked_calls, 1)
        self.assertEqual(take_ctrl_holds, [True, True], "_strata_has_hold must remain True across _cvec_try retry")
        self.assertEqual(coalesce_holds, [True], "_coalesce must observe _strata_has_hold=True after retry")
        self.assertFalse(getattr(cancel, "_strata_has_hold", False), "finally must clear _strata_has_hold on exit")
        self.assertFalse(self.engine.slot_busy[1])
        self.assertNotIn(1, self.engine.slot_claims)

    def test_warm_unread_auto_0env_burst_coalesces_in_one_wave_without_solo_escape(self):
        """Under default 0-env (coalesce_warm_unread_auto=1, SHARED_PREFIX off, SOLO_WAIT off, WAIT_MS=0),
        a warm-unread leader does NOT escape solo while siblings are in begin_tokenizing() and captures
        all matching-prefix >16K followers in ONE single BCO wave."""
        self.start(slots=8, more=("--co-read", "--radix-prefix", "--ctx", "65536", "--bintok"))
        self.engine.info["coalesce_warm_unread_auto"] = 1

        shared = [65 + (i % 26) for i in range(20000)]
        prompts = [shared + [65 + ((i + 1 + s * 5) % 26) for i in range(45)] for s in range(4)]
        self.engine._record_recent_seq(shared, len(shared))

        shared_sig = hash("warm-20k-shared-" + ("w" * 4096))
        cancels = [threading.Event() for _ in range(4)]
        for c in cancels:
            self.engine.begin_tokenizing(c, prefix_sig=shared_sig, est_tokens=len(prompts[0]))
        self.assertEqual(self.engine._tokenizing_reqs, 4)

        out, errs, bco_batches = {}, [], []
        orig_coalesce = self.engine._coalesce

        def spy_coalesce(cancel, lead_prompt, skip_wait=False, lead_unread=None):
            n = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait, lead_unread=lead_unread)
            bco_batches.append(n)
            return n

        def run(idx: int, tok_delay_s: float):
            try:
                if tok_delay_s:
                    time.sleep(tok_delay_s)
                out[idx] = [t for t in self.engine.generate_batched(prompts[idx], 4, {}, cancels[idx]) if t is not None]
            except Exception as exc:  # noqa: BLE001
                errs.append((idx, repr(exc)))
            finally:
                self.engine.end_tokenizing(cancels[idx])

        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_coalesce), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                os.environ.pop(k, None)
            self.assertFalse(self.engine._coalesce_shared_prefix_enabled())
            self.assertFalse(self.engine._coalesce_solo_wait_enabled())
            self.assertTrue(self.engine._coalesce_warm_unread_enabled())
            threads = [
                threading.Thread(target=run, args=(0, 0.0)),
                threading.Thread(target=run, args=(1, 0.015)),
                threading.Thread(target=run, args=(2, 0.030)),
                threading.Thread(target=run, args=(3, 0.045)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 4)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        lines = self.log.read_text().splitlines()
        self.assertFalse(
            any(l.startswith("GEN ") for l in lines),
            f"warm_unread leader must not escape to solo GEN while siblings tokenize; log={lines[:12]}",
        )
        self.assertTrue(bco_batches and bco_batches[0] == 3, f"expected 3 followers in 1 wave; got {bco_batches}")
        first_bgen = next(i for i, l in enumerate(lines) if l.startswith("BGEN "))
        bcos_before = [l for l in lines[:first_bgen] if l.startswith("BCO ")]
        self.assertEqual(len(bcos_before), 3, f"expected 3 BCOs before first BGEN; log={lines[:12]}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

    def test_warm_unread_auto_c1_solo_zero_wait_and_decision_field_bypasses_wait(self):
        """True C=1 solo request under default 0-env (coalesce_warm_unread_auto=1, COALESCE_WAIT_MS=0)
        takes solo GEN with 0 ms wait and ZERO slot_cv.wait calls; decision-field requests also bypass wait."""
        self.start(slots=4, more=("--co-read", "--radix-prefix", "--ctx", "32768", "--bintok"))
        self.engine.info["coalesce_warm_unread_auto"] = 1

        prompt = [65 + (i % 26) for i in range(1500)]
        orig_cv = self.engine.slot_cv
        wait_calls = 0

        class CountingCV:
            def __enter__(self):
                return orig_cv.__enter__()

            def __exit__(self, *args):
                return orig_cv.__exit__(*args)

            def wait(self, timeout=None):
                nonlocal wait_calls
                wait_calls += 1
                return orig_cv.wait(timeout=timeout)

            def notify_all(self):
                return orig_cv.notify_all()

            def notify(self, n=1):
                return orig_cv.notify(n)

        self.engine.slot_cv = CountingCV()
        coalesce_calls = []
        send_delays = []
        orig_send_gen = self.engine._send_gen

        def spy_send_gen(*a, **kw):
            send_delays.append(time.monotonic() - t0)
            return orig_send_gen(*a, **kw)

        cancel = threading.Event()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (coalesce_calls.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                with self.engine.track_tokenizing(cancel):
                    self.assertEqual(self.engine._tokenizing_reqs, 1)
                    t0 = time.monotonic()
                    out = [t for t in self.engine.generate_batched(prompt, 4, {}, cancel) if t is not None]
        finally:
            self.engine.slot_cv = orig_cv

        self.assertTrue(out)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        self.assertEqual(wait_calls, 0, "C=1 solo with COALESCE_WAIT_MS=0 must never call slot_cv.wait")
        self.assertEqual(coalesce_calls, [], "C=1 solo must bypass _coalesce and take solo GEN")
        self.assertTrue(send_delays and send_delays[0] < 0.05, f"expected 0-wait solo GEN; delayed {send_delays}")
        lines = self.log.read_text().splitlines()
        self.assertTrue(any(l.startswith("GEN ") for l in lines), f"expected solo GEN; log={lines}")

        # Decision-field request must NOT be held back from solo GEN by an in-flight tokenizing peer.
        sib_c = threading.Event()
        self.engine.begin_tokenizing(sib_c)
        dec_c = threading.Event()
        dec_c._strata_decision = type("_Dec", (), {"field": "choice", "wire": lambda self: ""})()
        dec_coalesce = []
        sent_before = len(lines)
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (dec_coalesce.append(1), 0)[1]), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                out_dec = [t for t in self.engine.generate_batched(prompt, 4, {}, dec_c) if t is not None]
        finally:
            self.engine.end_tokenizing(sib_c)
        self.assertTrue(out_dec)
        self.assertEqual(dec_coalesce, [])
        new_lines = self.log.read_text().splitlines()[sent_before:]
        self.assertTrue(any(l.startswith("GEN ") for l in new_lines), f"decision field must take solo GEN; log={new_lines}")

        # MAJOR #4: STRATA_COALESCE_WAIT_MS=50 with SHARED_PREFIX=0, SOLO_WAIT=0, warm_unread=1 ->
        # C=1 solo still does NOT enter solo sleep (0 slot_cv.wait calls, straight to solo GEN).
        wait_calls = 0
        coalesce_calls.clear()
        send_delays.clear()
        sent_before = len(self.log.read_text().splitlines())
        self.engine.slot_cv = CountingCV()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (coalesce_calls.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 50):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                out_w50 = [t for t in self.engine.generate_batched(prompt, 4, {}, threading.Event()) if t is not None]
        finally:
            self.engine.slot_cv = orig_cv

        self.assertTrue(out_w50)
        self.assertEqual(wait_calls, 0, "WAIT_MS=50 with SOLO_WAIT=0/SHARED_PREFIX=0 must not sleep on C=1 solo")
        self.assertEqual(coalesce_calls, [])
        self.assertTrue(send_delays and send_delays[0] < 0.030, f"expected immediate solo GEN with WAIT_MS=50; delayed {send_delays}")
        new_lines = self.log.read_text().splitlines()[sent_before:]
        self.assertTrue(any(l.startswith("GEN ") for l in new_lines), f"expected solo GEN with WAIT_MS=50; log={new_lines}")

        # MAJOR #2: unrelated 64K tokenizer must NOT kick a <=16K solo request out of solo GEN under 0-env.
        other_64k = threading.Event()
        self.engine.begin_tokenizing(other_64k, prefix_sig=hash("other-64k-solo-" + ("x" * 4096)), est_tokens=64000)
        solo_c = threading.Event()
        solo_c._strata_prefix_sig = hash("solo-1500-" + ("y" * 4096))
        coalesce_calls.clear()
        send_delays.clear()
        sent_before = len(self.log.read_text().splitlines())
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (coalesce_calls.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                out_solo = [t for t in self.engine.generate_batched(prompt, 4, {}, solo_c) if t is not None]
        finally:
            self.engine.end_tokenizing(other_64k)

        self.assertTrue(out_solo)
        self.assertEqual(coalesce_calls, [], "unrelated 64K tokenizer must not kick solo request out of solo GEN")
        self.assertTrue(send_delays and send_delays[0] < 0.030)
        new_lines = self.log.read_text().splitlines()[sent_before:]
        self.assertTrue(any(l.startswith("GEN ") for l in new_lines), f"expected solo GEN despite unrelated 64K peer; log={new_lines}")

    def test_warm_unread_auto_hol_skip_cancel_and_explicit_zero_rollback_e2e(self):
        """End-to-end generate_batched() checks under coalesce_warm_unread_auto=1:
        (1) unrelated 64K tokenizing peers neither kick a >16K solo request out of solo GEN nor HOL-block BGEN;
        (2) cancelled leader exits wait cleanly without sending BGEN or leaking ctl/slots;
        (3) sibling error wakes leader immediately;
        (4) explicit STRATA_COALESCE_WARM_UNREAD=0 restores solo GEN baseline."""
        self.start(slots=4, more=("--co-read", "--radix-prefix", "--ctx", "65536", "--bintok"))
        self.engine.info["coalesce_warm_unread_auto"] = 1

        shared = [65 + (i % 26) for i in range(20000)]
        lead_prompt = shared + [65 + ((i + 3) % 26) for i in range(45)]
        self.engine._record_recent_seq(shared, len(shared))
        lead_sig = hash("warm-e2e-lead-" + ("m" * 4096))

        # 1a) Unrelated 64K peers in begin_tokenizing -> >16K solo request stays on solo GEN (< 30 ms, no _coalesce).
        lead_c1 = threading.Event()
        lead_c1._strata_prefix_sig = lead_sig
        other_sibs = [threading.Event() for _ in range(3)]
        for idx, sc in enumerate(other_sibs):
            self.engine.begin_tokenizing(sc, prefix_sig=hash(f"other-64k-{idx}-" + ("n" * 4096)), est_tokens=64000)
        gen_delays_1 = []
        bgen_delays = []
        coalesce_calls_1 = []
        orig_send_gen = self.engine._send_gen

        def spy_gen_or_bgen(cmd, *a, **kw):
            if cmd == "GEN":
                gen_delays_1.append(time.monotonic() - t0)
            elif cmd == "BGEN":
                bgen_delays.append(time.monotonic() - t0)
            return orig_send_gen(cmd, *a, **kw)

        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (coalesce_calls_1.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_gen_or_bgen), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                out1 = [t for t in self.engine.generate_batched(lead_prompt, 4, {}, lead_c1) if t is not None]
        finally:
            for sc in other_sibs:
                self.engine.end_tokenizing(sc)

        self.assertTrue(out1)
        self.assertEqual(coalesce_calls_1, [], "unrelated 64K peers must not kick >16K request out of solo GEN")
        self.assertTrue(gen_delays_1 and gen_delays_1[0] < 0.030, f"unrelated long peers delayed solo GEN: {gen_delays_1}")
        self.assertEqual(self.engine._tokenizing_reqs, 0)

        # 1b) When another slot IS busy (BGEN path), unrelated 64K peers still cause 0 HOL block in _coalesce().
        lead_c1b = threading.Event()
        lead_c1b._strata_prefix_sig = lead_sig
        other_sibs_b = [threading.Event() for _ in range(3)]
        for idx, sc in enumerate(other_sibs_b):
            self.engine.begin_tokenizing(sc, prefix_sig=hash(f"other-64k-b-{idx}-" + ("p" * 4096)), est_tokens=64000)
        bgen_delays.clear()
        with self.engine.slot_cv:
            self.engine.slot_busy[3] = True
            self.engine.slot_claims.add(3)
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_gen_or_bgen), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                out1b = [t for t in self.engine.generate_batched(lead_prompt, 4, {}, lead_c1b) if t is not None]
        finally:
            with self.engine.slot_cv:
                self.engine.slot_busy[3] = False
                self.engine.slot_claims.discard(3)
            for sc in other_sibs_b:
                self.engine.end_tokenizing(sc)

        self.assertTrue(out1b)
        self.assertTrue(bgen_delays and bgen_delays[0] < 0.030, f"unrelated long peers blocked BGEN: {bgen_delays}")
        self.assertEqual(self.engine._tokenizing_reqs, 0)

        # 2) Cancelled leader waiting for matching-prefix tokenizing peer exits promptly with 0 commands & 0 leaks.
        sent_before = len(self.log.read_text().splitlines())
        slow_sib = threading.Event()
        self.engine.begin_tokenizing(slow_sib, prefix_sig=lead_sig, est_tokens=len(lead_prompt))
        lead_c2 = threading.Event()
        lead_c2._strata_prefix_sig = lead_sig

        def cancel_soon():
            time.sleep(0.015)
            lead_c2.set()
            with self.engine.slot_cv:
                self.engine.slot_cv.notify_all()

        t_can = threading.Thread(target=cancel_soon)
        t_can.start()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                out2 = [t for t in self.engine.generate_batched(lead_prompt, 4, {}, lead_c2) if t is not None]
                dt2 = time.monotonic() - t0
        finally:
            t_can.join(5)
            self.engine.end_tokenizing(slow_sib)

        self.assertEqual(out2, [])
        self.assertLess(dt2, 0.080, f"cancelled leader did not exit promptly: {dt2 * 1000:.1f} ms")
        self.assertEqual(len(self.log.read_text().splitlines()), sent_before, "cancelled leader must send nothing")
        self.assertTrue(self.engine.ctl.acquire(blocking=False), "ctl leaked after warm_tok_wait cancel")
        self.engine.ctl.release()
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

        # 3) Sibling prepare error wakes waiting leader immediately without hitting 150 ms cap.
        err_sib = threading.Event()
        lead_c3 = threading.Event()
        lead_c3._strata_prefix_sig = lead_sig
        bgen_delays.clear()

        def fail_sib():
            try:
                with self.engine.track_tokenizing(err_sib, prefix_sig=lead_sig, est_tokens=len(lead_prompt)):
                    time.sleep(0.015)
                    raise ValueError("bad sibling")
            except ValueError:
                pass

        t_sib = threading.Thread(target=fail_sib)
        t_sib.start()
        deadline = time.monotonic() + 2.0
        while self.engine._tokenizing_reqs == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(self.engine._tokenizing_reqs, 1)

        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(self.engine, "_send_gen", side_effect=spy_gen_or_bgen), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            for k in ("STRATA_COALESCE_WARM_UNREAD", "STRATA_COALESCE_SHARED_PREFIX", "STRATA_COALESCE_SOLO_WAIT"):
                os.environ.pop(k, None)
            t0 = time.monotonic()
            out3 = [t for t in self.engine.generate_batched(lead_prompt, 4, {}, lead_c3) if t is not None]
        t_sib.join(5)
        self.assertTrue(out3)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        self.assertTrue(bgen_delays and bgen_delays[0] < 0.080, f"sibling error must wake leader early: {bgen_delays}")

        # 4) Explicit STRATA_COALESCE_WARM_UNREAD=0 rollback: leader takes solo GEN immediately despite tokenizing peer.
        sent_before = len(self.log.read_text().splitlines())
        rb_sib = threading.Event()
        self.engine.begin_tokenizing(rb_sib, prefix_sig=lead_sig, est_tokens=len(lead_prompt))
        rb_coalesce = []
        gen_delays = []

        def spy_gen(cmd, *a, **kw):
            if cmd == "GEN":
                gen_delays.append(time.monotonic() - t0)
            return orig_send_gen(cmd, *a, **kw)

        try:
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WARM_UNREAD": "0"}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (rb_coalesce.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_gen), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
                os.environ.pop("STRATA_COALESCE_SOLO_WAIT", None)
                t0 = time.monotonic()
                out4 = [t for t in self.engine.generate_batched(lead_prompt, 4, {}, threading.Event()) if t is not None]
        finally:
            self.engine.end_tokenizing(rb_sib)

        self.assertTrue(out4)
        self.assertEqual(rb_coalesce, [], "STRATA_COALESCE_WARM_UNREAD=0 must restore solo GEN baseline")
        self.assertTrue(gen_delays and gen_delays[0] < 0.050, f"expected immediate solo GEN on rollback; delayed {gen_delays}")
        new_lines = self.log.read_text().splitlines()[sent_before:]
        self.assertTrue(any(l.startswith("GEN ") for l in new_lines), f"expected solo GEN on rollback; log={new_lines}")

    def test_bco_multi_wave_auto_two_32k_prompts_coalesce_e2e_zero_env(self):
        """Under bco_multi_wave_auto=1 + bco_max_rows=131072 with all coalesce envs unset,
        two concurrent cold 32K prompts coalesce end-to-end (BCO + BGEN, no solo GEN)."""
        self.start(slots=4, more=("--co-read", "--ctx", "65536", "--bintok"))
        self.engine.info["bco_multi_wave_auto"] = 1
        self.engine.info["bco_max_rows"] = 131072

        p0 = [65 + ((i * 3) % 26) for i in range(32768)]
        p1 = [65 + ((i * 5 + 7) % 26) for i in range(32768)]
        results: list[list[int]] = [[], []]
        errors: list[BaseException] = []
        barrier = threading.Barrier(2)

        def worker(idx: int, prompt: list[int]):
            try:
                barrier.wait(timeout=5.0)
                if idx == 1:
                    time.sleep(0.005)
                results[idx] = [t for t in self.engine.generate_batched(prompt, 4, {}, threading.Event()) if t is not None]
            except BaseException as exc:
                errors.append(exc)

        env_keys = (
            "STRATA_COALESCE_TOKENS",
            "STRATA_COALESCE_MIN_REQS",
            "STRATA_COALESCE_WAIT_MS",
            "STRATA_COALESCE_SOLO_WAIT",
            "STRATA_COALESCE_WARM_UNREAD",
            "STRATA_COALESCE_SHARED_PREFIX",
        )
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            for k in env_keys:
                os.environ.pop(k, None)
            t0 = threading.Thread(target=worker, args=(0, p0))
            t1 = threading.Thread(target=worker, args=(1, p1))
            t0.start()
            t1.start()
            t0.join(30)
            t1.join(30)

        self.assertEqual(errors, [])
        self.assertTrue(results[0], "first 32K prompt produced no output")
        self.assertTrue(results[1], "second 32K prompt produced no output")
        lines = self.log.read_text().splitlines()
        self.assertTrue(any(l.startswith("BCO ") for l in lines), f"expected BCO coalescing for 2x32K; log={lines}")
        self.assertTrue(any(l.startswith("BGEN ") for l in lines), f"expected BGEN leader for 2x32K; log={lines}")
        self.assertFalse(any(l.startswith("GEN ") for l in lines), f"expected no solo GEN fallback for 2x32K burst; log={lines}")

    def test_bco_multi_wave_auto_decision_field_bypasses_solo_wait_and_tok_holdback(self):
        """Under bco_multi_wave_auto=1 (auto solo_wait=True, wait_ms=50), a calibrated decision-field
        request bypasses solo-wait and in-flight tokenizing holdback, going straight to solo GEN (< 30 ms)."""
        self.start(slots=4, more=("--co-read", "--ctx", "32768", "--bintok"))
        self.engine.info["bco_multi_wave_auto"] = 1
        self.engine.info["bco_max_rows"] = 131072

        prompt = [65 + (i % 26) for i in range(1500)]
        orig_cv = self.engine.slot_cv
        wait_calls = 0

        class CountingCV:
            def __enter__(self):
                return orig_cv.__enter__()

            def __exit__(self, *args):
                return orig_cv.__exit__(*args)

            def wait(self, timeout=None):
                nonlocal wait_calls
                wait_calls += 1
                return orig_cv.wait(timeout=timeout)

            def notify_all(self):
                return orig_cv.notify_all()

            def notify(self, n=1):
                return orig_cv.notify(n)

        env_keys = (
            "STRATA_COALESCE_TOKENS",
            "STRATA_COALESCE_MIN_REQS",
            "STRATA_COALESCE_WAIT_MS",
            "STRATA_COALESCE_SOLO_WAIT",
            "STRATA_COALESCE_WARM_UNREAD",
            "STRATA_COALESCE_SHARED_PREFIX",
        )

        # (1) Alone under bco_multi_wave_auto=1 (50 ms auto solo_wait): decision request takes solo GEN with 0 waits.
        coalesce_calls = []
        send_delays = []
        orig_send_gen = self.engine._send_gen

        def spy_send_gen(cmd, *a, **kw):
            send_delays.append((cmd, time.monotonic() - t0))
            return orig_send_gen(cmd, *a, **kw)

        dec_c1 = threading.Event()
        dec_c1._strata_decision = type("_Dec", (), {"field": "choice", "wire": lambda self: ""})()
        self.engine.slot_cv = CountingCV()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (coalesce_calls.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in env_keys:
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                out1 = [t for t in self.engine.generate_batched(prompt, 4, {}, dec_c1) if t is not None]
        finally:
            self.engine.slot_cv = orig_cv

        self.assertTrue(out1)
        self.assertEqual(wait_calls, 0, "decision request must not enter 50 ms solo-wait under bco_multi_wave_auto=1")
        self.assertEqual(coalesce_calls, [])
        self.assertTrue(send_delays and send_delays[0][0] == "GEN" and send_delays[0][1] < 0.030,
                        f"expected immediate solo GEN; got {send_delays}")

        # (2) With an in-flight tokenizing peer (and even SHARED_PREFIX=1): decision request STILL takes solo GEN immediately.
        sib_c = threading.Event()
        self.engine.begin_tokenizing(sib_c)
        dec_c2 = threading.Event()
        dec_c2._strata_decision = type("_Dec", (), {"field": "choice", "wire": lambda self: ""})()
        wait_calls = 0
        coalesce_calls.clear()
        send_delays.clear()
        sent_before = len(self.log.read_text().splitlines())
        self.engine.slot_cv = CountingCV()
        try:
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (coalesce_calls.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in env_keys:
                    if k != "STRATA_COALESCE_SHARED_PREFIX":
                        os.environ.pop(k, None)
                t0 = time.monotonic()
                out2 = [t for t in self.engine.generate_batched(prompt, 4, {}, dec_c2) if t is not None]
        finally:
            self.engine.slot_cv = orig_cv
            self.engine.end_tokenizing(sib_c)

        self.assertTrue(out2)
        self.assertEqual(wait_calls, 0)
        self.assertEqual(coalesce_calls, [])
        self.assertTrue(send_delays and send_delays[0][0] == "GEN" and send_delays[0][1] < 0.030,
                        f"expected immediate solo GEN despite tokenizing peer; got {send_delays}")
        new_lines = self.log.read_text().splitlines()[sent_before:]
        self.assertTrue(any(l.startswith("GEN ") for l in new_lines), f"expected solo GEN; log={new_lines}")
        self.assertFalse(any(l.startswith("BGEN ") for l in new_lines), f"decision request must not enter BGEN; log={new_lines}")

    def test_cold_and_warm_4x8k_unshared_solo_gen_and_zero_destructive_bco_e2e(self):
        """End-to-end generate_batched() under coalesce_warm_unread_auto=1 (--radix-prefix):
        (A) Cold 4x8K unshared: leader takes solo GEN immediately despite unrelated 8K peers tokenizing;
        (B) Warm 4x8K unshared mid-branch: solo leader takes solo GEN despite unrelated 8K peers tokenizing,
            and simultaneous 4x8K queued burst sends 0 destructive BCO commands;
        (C) Warm 4x1.6K linear non-shared rooms still prevent solo escape and coalesce all 3 followers in 1 wave."""
        self.start(slots=4, more=("--co-read", "--radix-prefix", "--ctx", "65536", "--bintok"))
        self.engine.info["coalesce_warm_unread_auto"] = 1

        bases = [_conv_tokens(r, 8200) for r in range(4)]
        w1_seqs = [
            bases[r] + [400000 + r * 500 + j for j in range(30)] + [450000 + r * 500 + j for j in range(128)]
            for r in range(4)
        ]
        w2_prompts = [bases[r] + [500000 + r * 500 + j for j in range(30)] for r in range(4)]

        orig_send_gen = self.engine._send_gen
        clean_envs = (
            "STRATA_COALESCE_WARM_UNREAD",
            "STRATA_COALESCE_SHARED_PREFIX",
            "STRATA_COALESCE_SOLO_WAIT",
            "STRATA_COALESCE_TOKENS",
            "STRATA_COALESCE_WAIT_MS",
            "STRATA_COALESCE_MIN_REQS",
        )

        # (A) Cold 4x8K unshared: unrelated 8K peers tokenizing must NOT kick leader out of solo GEN.
        cold_sibs = [threading.Event() for _ in range(3)]
        for idx, sc in enumerate(cold_sibs, start=1):
            self.engine.begin_tokenizing(
                sc,
                prefix_sig=hash(f"e2e-cold-8k-{idx}-" + ("c" * 4096)),
                est_tokens=len(w2_prompts[idx]),
            )
        lead_a = threading.Event()
        lead_a._strata_prefix_sig = hash("e2e-cold-8k-0-" + ("a" * 4096))
        co_calls_a = []
        gen_delays_a = []

        def spy_gen_a(cmd, *a, **kw):
            if cmd == "GEN":
                gen_delays_a.append(time.monotonic() - t0)
            return orig_send_gen(cmd, *a, **kw)

        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (co_calls_a.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_gen_a), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in clean_envs:
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                out_a = [t for t in self.engine.generate_batched(w2_prompts[0], 4, {}, lead_a) if t is not None]
        finally:
            for sc in cold_sibs:
                self.engine.end_tokenizing(sc)

        self.assertTrue(out_a)
        self.assertEqual(co_calls_a, [], "cold 8K unshared leader must stay on solo GEN")
        self.assertTrue(gen_delays_a and gen_delays_a[0] < 0.050, f"cold 8K solo GEN delayed: {gen_delays_a}")

        # (B1) Warm 4x8K unshared mid-branch: unrelated 8K peers tokenizing still must NOT kick leader out of solo GEN.
        self.engine._clear_recent_seqs()
        with self.engine.slot_cv:
            for r in range(4):
                self.engine.slot_held[r] = list(w1_seqs[r])
                self.engine._stamp_slot_held_locked(r)
                self.engine.slot_used[r] = time.monotonic()
        for r in range(4):
            self.engine._record_recent_seq(w1_seqs[r], 8230)

        warm_sibs = [threading.Event() for _ in range(3)]
        for idx, sc in enumerate(warm_sibs, start=1):
            self.engine.begin_tokenizing(
                sc,
                prefix_sig=hash(f"e2e-warm-8k-{idx}-" + ("d" * 4096)),
                est_tokens=len(w2_prompts[idx]),
            )
        lead_b1 = threading.Event()
        lead_b1._strata_prefix_sig = hash("e2e-warm-8k-0-" + ("e" * 4096))
        co_calls_b1 = []
        sent_before_b1 = len(self.log.read_text().splitlines())
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (co_calls_b1.append(1), 0)[1]), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in clean_envs:
                    os.environ.pop(k, None)
                out_b1 = [t for t in self.engine.generate_batched(w2_prompts[0], 4, {}, lead_b1) if t is not None]
        finally:
            for sc in warm_sibs:
                self.engine.end_tokenizing(sc)

        self.assertTrue(out_b1)
        self.assertEqual(co_calls_b1, [], "warm 8K unshared mid-branch must not escape solo GEN for unrelated 8K peers")
        lines_b1 = self.log.read_text().splitlines()[sent_before_b1:]
        self.assertTrue(any(l.startswith("GEN ") for l in lines_b1))

        # (B2) Simultaneous 4x8K warm unshared queued burst: 0 destructive BCOs sent, clean completion, no leaked attrs.
        self.engine._clear_recent_seqs()
        with self.engine.slot_cv:
            for r in range(4):
                self.engine.slot_held[r] = list(w1_seqs[r])
                self.engine._stamp_slot_held_locked(r)
                self.engine.slot_used[r] = time.monotonic()
        for r in range(4):
            self.engine._record_recent_seq(w1_seqs[r], 8230)

        sent_before_b2 = len(self.log.read_text().splitlines())
        picked_b2 = []
        orig_coalesce = self.engine._coalesce

        def spy_co_b2(cancel, lead_prompt, skip_wait=False, lead_unread=None):
            n = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait, lead_unread=lead_unread)
            picked_b2.append(n)
            return n

        b2_cancels = [threading.Event() for _ in range(4)]
        b2_out, b2_errs = {}, []
        self.engine.ctl.acquire()

        def run_b2(idx: int):
            try:
                b2_out[idx] = [t for t in self.engine.generate_batched(w2_prompts[idx], 4, {}, b2_cancels[idx]) if t is not None]
            except Exception as exc:  # noqa: BLE001
                b2_errs.append((idx, repr(exc)))

        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_co_b2), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            for k in clean_envs:
                os.environ.pop(k, None)
            threads = [threading.Thread(target=run_b2, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self.engine.slot_cv:
                    if len(self.engine.wait_lens) == 4:
                        break
                time.sleep(0.005)
            self.engine.ctl.release()
            for t in threads:
                t.join(30)

        self.assertEqual(b2_errs, [])
        self.assertEqual(len(b2_out), 4)
        self.assertTrue(picked_b2 and all(n == 0 for n in picked_b2), f"expected 0 BCO picks on warm 4x8K unshared; got {picked_b2}")
        lines_b2 = self.log.read_text().splitlines()[sent_before_b2:]
        self.assertFalse(any(l.startswith("BCO ") for l in lines_b2), f"unexpected BCO on warm 4x8K unshared; log={lines_b2[:12]}")
        for c in b2_cancels:
            self.assertIsNone(getattr(c, "_strata_lead_linear_unread", None))
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

        # (C) Positive control: 4x1.6K warm linear rooms (<=4096) with distinct prefix_sig still prevent
        #     solo escape (even with slot_used cleared so _turn_in_slot is False) and coalesce all 3 followers
        #     in 1 single BCO wave under COALESCE_TOKENS=4096 (where cold/OFF 4x1600=6400 would split).
        self.engine._clear_recent_seqs()
        held_1600 = [_conv_tokens(20 + r, 1565) for r in range(4)]
        prompts_1600 = [held_1600[r] + [610000 + r * 100 + j for j in range(35)] for r in range(4)]
        with self.engine.slot_cv:
            for r in range(4):
                self.engine.slot_held[r] = list(held_1600[r])
                self.engine._stamp_slot_held_locked(r)
                self.engine.slot_used[r] = 0.0
        c_cancels = [threading.Event() for _ in range(4)]
        for r, c in enumerate(c_cancels):
            self.engine.begin_tokenizing(
                c,
                prefix_sig=hash(f"warm-1600-room-{r}-" + ("r" * 4096)),
                est_tokens=len(prompts_1600[r]),
            )
        sent_before_c = len(self.log.read_text().splitlines())
        picked_c = []

        def spy_co_c(cancel, lead_prompt, skip_wait=False, lead_unread=None):
            n = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait, lead_unread=lead_unread)
            picked_c.append(n)
            return n

        c_out, c_errs = {}, []

        def run_c(idx: int, delay_s: float):
            try:
                if delay_s:
                    time.sleep(delay_s)
                c_out[idx] = [t for t in self.engine.generate_batched(prompts_1600[idx], 4, {}, c_cancels[idx]) if t is not None]
            except Exception as exc:  # noqa: BLE001
                c_errs.append((idx, repr(exc)))
            finally:
                self.engine.end_tokenizing(c_cancels[idx])

        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(self.engine, "_coalesce", side_effect=spy_co_c), \
             mock.patch.object(server, "COALESCE_TOKENS", 4096), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3):
            for k in clean_envs:
                os.environ.pop(k, None)
            ts = [threading.Thread(target=run_c, args=(i, i * 0.012)) for i in range(4)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(30)

        self.assertEqual(c_errs, [])
        self.assertEqual(len(c_out), 4)
        self.assertTrue(picked_c and picked_c[0] == 3, f"warm 4x1.6K linear rooms must coalesce all 3 followers; got {picked_c}")
        lines_c = self.log.read_text().splitlines()[sent_before_c:]
        self.assertFalse(any(l.startswith("GEN ") for l in lines_c), f"warm 1.6K linear room escaped solo: {lines_c[:10]}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

    def test_cold_8k_leader_stays_solo_gen_with_prerender_none_none_peer_e2e(self):
        """Real HTTP pre-render peers register begin_tokenizing(sib) with prefix_sig=None, est_tokens=None.
        Under coalesce_warm_unread_auto=1 (with SHARED_PREFIX/SOLO_WAIT off), a cold 8K leader with no warm
        prefix hint must stay on solo GEN instead of bouncing into BGEN/_coalesce; once warm-resident,
        the same pre-render peer holds back solo GEN so warm shared-prefix bursts coalesce."""
        self.start(slots=4, more=("--co-read", "--radix-prefix", "--ctx", "65536", "--bintok"))
        self.engine.info["coalesce_warm_unread_auto"] = 1
        self.engine._clear_recent_seqs()

        cold_8k = _conv_tokens(0, 8230)
        orig_send_gen = self.engine._send_gen
        clean_envs = (
            "STRATA_COALESCE_WARM_UNREAD",
            "STRATA_COALESCE_SHARED_PREFIX",
            "STRATA_COALESCE_SOLO_WAIT",
            "STRATA_COALESCE_TOKENS",
            "STRATA_COALESCE_WAIT_MS",
            "STRATA_COALESCE_MIN_REQS",
        )

        # (1) Completely cold 8K leader facing a pre-render (prefix_sig=None, est_tokens=None) peer:
        #     must go straight to solo GEN with 0 _coalesce calls and 0 BGEN/BCO commands.
        prerender_sib = threading.Event()
        self.engine.begin_tokenizing(prerender_sib)  # prefix_sig=None, est_tokens=None
        co_calls = []
        gen_delays = []
        sent_before = len(self.log.read_text().splitlines())

        def spy_gen(cmd, *a, **kw):
            if cmd == "GEN":
                gen_delays.append(time.monotonic() - t0)
            return orig_send_gen(cmd, *a, **kw)

        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (co_calls.append(1), 0)[1]), \
                 mock.patch.object(self.engine, "_send_gen", side_effect=spy_gen), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in clean_envs:
                    os.environ.pop(k, None)
                t0 = time.monotonic()
                out_cold = [t for t in self.engine.generate_batched(cold_8k, 4, {}, threading.Event()) if t is not None]
        finally:
            self.engine.end_tokenizing(prerender_sib)

        self.assertTrue(out_cold)
        self.assertEqual(co_calls, [], "cold 8K leader must not bounce into _coalesce for pre-render (None, None) peer")
        self.assertTrue(gen_delays and gen_delays[0] < 0.050, f"cold 8K solo GEN delayed: {gen_delays}")
        new_lines = self.log.read_text().splitlines()[sent_before:]
        self.assertTrue(any(l.startswith("GEN ") for l in new_lines), f"expected solo GEN; log={new_lines}")
        self.assertFalse(any(l.startswith(("BGEN ", "BCO ")) for l in new_lines), f"unexpected BGEN/BCO: {new_lines}")

        # (2) Positive control: once the 8K prefix IS warm-resident in _recent_seqs, a pre-render
        #     (None, None) peer DOES prevent solo escape and routes leader through _coalesce/BGEN.
        self.engine._record_recent_seq(cold_8k[:8200], 8200)
        warm_sib = threading.Event()
        self.engine.begin_tokenizing(warm_sib)
        warm_co_calls = []
        sent_before_w = len(self.log.read_text().splitlines())
        orig_coalesce = self.engine._coalesce

        def release_sib_soon():
            time.sleep(0.015)
            self.engine.end_tokenizing(warm_sib)

        t_rel = threading.Thread(target=release_sib_soon)
        t_rel.start()
        try:
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(
                     self.engine,
                     "_coalesce",
                     side_effect=lambda *a, **kw: (warm_co_calls.append(1), orig_coalesce(*a, **kw))[1],
                 ), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3):
                for k in clean_envs:
                    os.environ.pop(k, None)
                out_warm = [t for t in self.engine.generate_batched(cold_8k, 4, {}, threading.Event()) if t is not None]
        finally:
            t_rel.join(5)
            self.engine.end_tokenizing(warm_sib)

        self.assertTrue(out_warm)
        self.assertEqual(len(warm_co_calls), 1, "warm 8K leader must enter _coalesce when pre-render peer is active")
        warm_lines = self.log.read_text().splitlines()[sent_before_w:]
        self.assertTrue(any(l.startswith("BGEN ") for l in warm_lines), f"expected BGEN for warm 8K leader; log={warm_lines}")
        self.assertFalse(any(l.startswith("GEN ") for l in warm_lines), f"warm 8K leader escaped solo: {warm_lines}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())


class BcoMultiWaveAutoCoalesceUnitTests(unittest.TestCase):
    """Unit tests for 0-env bco_multi_wave_auto + bco_max_rows coalescing handshake in StrataEngine."""

    _ENV_KEYS = (
        "STRATA_COALESCE_TOKENS",
        "STRATA_COALESCE_MIN_REQS",
        "STRATA_COALESCE_WAIT_MS",
        "STRATA_COALESCE_SOLO_WAIT",
    )

    def _clean_env(self):
        return mock.patch.dict(os.environ, {}, clear=False)

    def test_auto_defaults_when_engine_advertises_bco_multi_wave_auto(self):
        e = _make_engine(n=4, co_read=1)
        e.info["bco_multi_wave_auto"] = 1
        e.info["bco_max_rows"] = 131072
        with self._clean_env(), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            for k in self._ENV_KEYS:
                os.environ.pop(k, None)
            self.assertTrue(e._bco_multi_wave_auto_enabled())
            self.assertEqual(e._coalesce_tokens_limit(), 131072)
            self.assertTrue(e._coalesce_solo_wait_enabled())
            self.assertEqual(e._coalesce_min_reqs(), 2)
            self.assertEqual(e._coalesce_wait_ms(), 50)

        # Malformed or smaller bco_max_rows falls back safely to max(COALESCE_TOKENS, bco_max_rows).
        for bad_rows in (None, "", "invalid", 0, -5, 4096):
            e.info["bco_max_rows"] = bad_rows
            with self._clean_env(), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384):
                os.environ.pop("STRATA_COALESCE_TOKENS", None)
                self.assertEqual(e._coalesce_tokens_limit(), 16384)

        # String "1" / bool True also accepted for bco_multi_wave_auto; batch<=1 or co_read!=1 disables.
        for auto_val in ("1", True):
            e.info["bco_multi_wave_auto"] = auto_val
            e.info["bco_max_rows"] = "131072"
            with self._clean_env(), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in self._ENV_KEYS:
                    os.environ.pop(k, None)
                self.assertTrue(e._bco_multi_wave_auto_enabled())
                self.assertEqual(e._coalesce_tokens_limit(), 131072)
                self.assertTrue(e._coalesce_solo_wait_enabled())
                self.assertEqual(e._coalesce_min_reqs(), 2)
                self.assertEqual(e._coalesce_wait_ms(), 50)

        e_single = _make_engine(n=1, co_read=1)
        e_single.info["bco_multi_wave_auto"] = 1
        e_single.info["bco_max_rows"] = 131072
        e_noco = _make_engine(n=4, co_read=0)
        e_noco.info["bco_multi_wave_auto"] = 1
        e_noco.info["bco_max_rows"] = 131072
        with self._clean_env(), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            for k in self._ENV_KEYS:
                os.environ.pop(k, None)
            for eng in (e_single, e_noco):
                self.assertFalse(eng._bco_multi_wave_auto_enabled())
                self.assertEqual(eng._coalesce_tokens_limit(), 16384)
                self.assertFalse(eng._coalesce_solo_wait_enabled())
                self.assertEqual(eng._coalesce_min_reqs(), 3)
                self.assertEqual(eng._coalesce_wait_ms(), 0)

    def test_explicit_env_overrides_bco_multi_wave_auto(self):
        e = _make_engine(n=4, co_read=1)
        e.info["bco_multi_wave_auto"] = 1
        e.info["bco_max_rows"] = 131072

        # Explicit rollback env matching module globals.
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SOLO_WAIT": "0",
            "STRATA_COALESCE_TOKENS": "16384",
            "STRATA_COALESCE_MIN_REQS": "3",
            "STRATA_COALESCE_WAIT_MS": "0",
        }, clear=False), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            self.assertFalse(e._coalesce_solo_wait_enabled())
            self.assertEqual(e._coalesce_tokens_limit(), 16384)
            self.assertEqual(e._coalesce_min_reqs(), 3)
            self.assertEqual(e._coalesce_wait_ms(), 0)

        # Dynamic post-import os.environ overrides with values distinct from module globals (16384/3/0).
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_TOKENS": " 32768 ",
            "STRATA_COALESCE_MIN_REQS": " 4 ",
            "STRATA_COALESCE_WAIT_MS": " 15 ",
        }, clear=False), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            self.assertEqual(e._coalesce_tokens_limit(), 32768)
            self.assertEqual(e._coalesce_min_reqs(), 4)
            self.assertEqual(e._coalesce_wait_ms(), 15)

        # Clamps match server_parts/base.py: tokens>=256, min_reqs>=2, wait_ms>=0.
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_TOKENS": "0",
            "STRATA_COALESCE_MIN_REQS": "0",
            "STRATA_COALESCE_WAIT_MS": "-5",
        }, clear=False), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            self.assertEqual(e._coalesce_tokens_limit(), 256)
            self.assertEqual(e._coalesce_min_reqs(), 2)
            self.assertEqual(e._coalesce_wait_ms(), 0)

        # Invalid non-integer env values fall back to module globals (not auto defaults).
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_TOKENS": "not-an-int",
            "STRATA_COALESCE_MIN_REQS": "abc",
            "STRATA_COALESCE_WAIT_MS": "12.5",
        }, clear=False), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 7):
            self.assertEqual(e._coalesce_tokens_limit(), 16384)
            self.assertEqual(e._coalesce_min_reqs(), 3)
            self.assertEqual(e._coalesce_wait_ms(), 7)

        # When envs are unset and bco_multi_wave_auto is absent, mock.patch.object(server, "COALESCE_*") applies.
        e_base = _make_engine(n=4, co_read=1)
        with self._clean_env(), \
             mock.patch.object(server, "COALESCE_TOKENS", 8192), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 5), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 25):
            for k in self._ENV_KEYS:
                os.environ.pop(k, None)
            self.assertEqual(e_base._coalesce_tokens_limit(), 8192)
            self.assertEqual(e_base._coalesce_min_reqs(), 5)
            self.assertEqual(e_base._coalesce_wait_ms(), 25)

        for falsy in ("0", "false", "FALSE", "off", "OFF", "no", "NO"):
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SOLO_WAIT": falsy}, clear=False):
                self.assertFalse(e._coalesce_solo_wait_enabled(), f"expected False for {falsy!r}")

    def test_absence_of_bco_multi_wave_auto_preserves_baseline_defaults(self):
        e = _make_engine(n=4, co_read=1)
        for val in (None, 0, "0", False):
            if val is None:
                e.info.pop("bco_multi_wave_auto", None)
            else:
                e.info["bco_multi_wave_auto"] = val
            e.info["bco_max_rows"] = 131072
            with self._clean_env(), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in self._ENV_KEYS:
                    os.environ.pop(k, None)
                self.assertFalse(e._bco_multi_wave_auto_enabled())
                self.assertEqual(e._coalesce_tokens_limit(), 16384)
                self.assertFalse(e._coalesce_solo_wait_enabled())
                self.assertEqual(e._coalesce_min_reqs(), 3)
                self.assertEqual(e._coalesce_wait_ms(), 0)

            # Explicit STRATA_COALESCE_SOLO_WAIT=1 still enables solo-wait even without bco_multi_wave_auto.
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SOLO_WAIT": "1"}, clear=False):
                self.assertTrue(e._coalesce_solo_wait_enabled())

    def test_two_32k_prompts_coalesce_with_zero_envs_under_bco_multi_wave_auto(self):
        """With bco_multi_wave_auto=1 + bco_max_rows=131072 and all coalesce envs unset,
        two cold 32K prompts coalesce (min_reqs=2, co_tok_lim=131072); without the flag, 0 picked."""
        p0 = _conv_tokens(1, 32768)
        p1 = _conv_tokens(2, 32768)

        def run_case(auto_on: bool, extra_env: dict[str, str] | None = None):
            e = _make_engine(n=4, co_read=1)
            if auto_on:
                e.info["bco_multi_wave_auto"] = 1
                e.info["bco_max_rows"] = 131072
            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.active_decode_slots.add(0)
            now = time.monotonic()
            e.arrivals.extend([now, now])
            c1 = threading.Event()
            e.wait_lens.append([len(p1), now, True, p1, c1])
            sent = []
            e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))
            with self._clean_env(), \
                 mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                 mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                for k in self._ENV_KEYS:
                    os.environ.pop(k, None)
                if extra_env:
                    os.environ.update(extra_env)
                picked = e._coalesce(threading.Event(), p0, skip_wait=True)
            return picked, sent

        # Baseline (no bco_multi_wave_auto): 2 requests < min_reqs=3 and 65536 > 16384 -> 0 picked.
        picked_base, sent_base = run_case(auto_on=False)
        self.assertEqual(picked_base, 0)
        self.assertEqual(sent_base, [])

        # Auto ON (0 envs): min_reqs=2 and co_tok_lim=131072 -> follower coalesced!
        picked_auto, sent_auto = run_case(auto_on=True)
        self.assertEqual(picked_auto, 1)
        self.assertEqual(len(sent_auto), 1)

        # Auto ON + explicit STRATA_COALESCE_TOKENS=16384 -> 65536 > 16384 -> 0 picked.
        picked_cap, sent_cap = run_case(auto_on=True, extra_env={"STRATA_COALESCE_TOKENS": "16384"})
        self.assertEqual(picked_cap, 0)
        self.assertEqual(sent_cap, [])

        # Auto ON + explicit STRATA_COALESCE_MIN_REQS=3 -> 2 < 3 -> 0 picked.
        picked_min, sent_min = run_case(auto_on=True, extra_env={"STRATA_COALESCE_MIN_REQS": "3"})
        self.assertEqual(picked_min, 0)
        self.assertEqual(sent_min, [])

    def test_restart_strips_stale_bco_multi_wave_auto_and_bco_max_rows(self):
        self.assertIn("bco_multi_wave_auto", StrataEngine._RESTART_FRESH_INFO_KEYS)
        self.assertIn("bco_max_rows", StrataEngine._RESTART_FRESH_INFO_KEYS)

        e = _make_engine(n=4, co_read=1)
        e._info_lock = threading.Lock()
        e.spawn = ("missing-executable", [])
        e.close = lambda: None
        e._clear_recent_seqs = lambda **kw: None
        e.info["context"] = 8192
        e.info["bco_multi_wave_auto"] = 1
        e.info["bco_max_rows"] = 131072

        def fake_init_omitting_bco(self_obj, *_args, **_kwargs):
            self_obj.info = {"batch_slots": 4, "co_read": 1}

        with mock.patch.object(StrataEngine, "__init__", fake_init_omitting_bco), \
             self._clean_env(), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 3), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            for k in self._ENV_KEYS:
                os.environ.pop(k, None)
            e.restart(tries=1)
            self.assertNotIn("bco_multi_wave_auto", e.info)
            self.assertNotIn("bco_max_rows", e.info)
            self.assertEqual(e.info["context"], 8192)
            self.assertFalse(e._bco_multi_wave_auto_enabled())
            self.assertEqual(e._coalesce_tokens_limit(), 16384)
            self.assertFalse(e._coalesce_solo_wait_enabled())
            self.assertEqual(e._coalesce_min_reqs(), 3)
            self.assertEqual(e._coalesce_wait_ms(), 0)


if __name__ == "__main__":
    unittest.main()
