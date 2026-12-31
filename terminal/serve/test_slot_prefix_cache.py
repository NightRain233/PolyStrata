"""Unit tests for persistent per-slot turn-boundary cache, O(1) empty-branch fast path,
and `_coalesce()` non-shared leader early-exit.

    python3 -m pytest terminal/serve/test_slot_prefix_cache.py -v
"""
from __future__ import annotations

import array
import gc
import os
import random
import sys
import threading
import time
import unittest
import weakref
from pathlib import Path
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[1]
for _p in (str(TERM_DIR), str(TERM_DIR / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402
from serve.server_parts import slot_prefix_cache as spc  # noqa: E402


def _ref_slot_prefix(eng: StrataEngine, b: int, prompt) -> int:
    """Naive reference implementation of StrataEngine._slot_prefix."""
    h = eng.slot_held[b]
    if not h:
        return 0
    if len(h) < len(prompt) and list(prompt[:len(h)]) == list(h):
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


def _ref_pick_slot(eng: StrataEngine, prompt) -> int | None:
    """Naive reference implementation of StrataEngine.pick_slot."""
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
    batch: int = 8,
    *,
    slot_groups: int = 1,
    branch_min: int | None = None,
    turn_id: int | None = None,
    radix_prefix: int = 1,
) -> StrataEngine:
    e = object.__new__(StrataEngine)
    e.batch = batch
    e.slot_groups = slot_groups
    gs = batch // slot_groups
    e.slot_group = [b // gs for b in range(batch)]
    e.slot_order = list(range(batch))
    e.slot_busy = [False] * batch
    e.slot_held = [[] for _ in range(batch)]
    e._slot_held_epoch = [-1] * batch
    e._slot_hint_epoch = 0
    e.slot_used = [float(b) for b in range(batch)]
    e.slot_gs = 0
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
    e.info = {"batch_slots": batch, "co_read": 1, "radix_prefix": radix_prefix}
    e._send_bco = lambda slot, prompt, payload_bytes=None: None
    if branch_min is not None:
        e.BRANCH_BOUNDARY_MIN = branch_min
    if turn_id is not None:
        e.TURN_ID = turn_id
    return e


class SlotPrefixCacheEquivalenceTests(unittest.TestCase):
    def test_shared_prefix_4repo_266k_empty_branch_fast_path_zero_slot_agree_and_exact_parity(self):
        """Shared-prefix 4-repo 266K shape: 4 repos x slots of 266K tokens (195K shared repo prefix
        + 71K unique suffix, chat template `<|im_end|>\\n<|im_start|>assistant\\n` at tail) must
        match naive reference and avoid `_slot_agree` on every non-matching single-turn slot."""
        T = StrataEngine.TURN_ID
        IM_END = 248046
        NL = 198
        ASSISTANT = 77091

        batch = 16
        e = _bare_engine(batch=batch, branch_min=8192, turn_id=T)
        # 4 repos sharing 195K prefix per repo + 71K unique suffix + template tail
        repo_pfxs = [[1000 + r * 500 + (i % 400) for i in range(195000)] for r in range(4)]
        for r in range(4):
            repo_pfxs[r][0] = T  # system <|im_start|> at index 0 (< BRANCH_BOUNDARY_MIN)

        def make_repo_prompt(repo: int, req_id: int) -> list[int]:
            suffix = [50000 + repo * 10000 + req_id * 17 + (i % 997) for i in range(70996)]
            return repo_pfxs[repo] + suffix + [IM_END, NL, T, ASSISTANT, NL]

        # Fill 8 idle slots (2 per repo) with completed 266K held streams (prompt + 5 decoded tokens).
        for b in range(8):
            e.slot_held[b] = make_repo_prompt(b % 4, b) + [900 + j for j in range(5)]
            e.slot_used[b] = float(b + 1)

        # Query a NEW request in repo 0 (shares 195K prefix with slots 0 & 4, differs in 71K suffix).
        q_new = make_repo_prompt(0, 99)
        with mock.patch.object(e, "_slot_agree", wraps=e._slot_agree) as spy_agree:
            got_slot = e.pick_slot(q_new)
            self.assertEqual(got_slot, 8)  # first empty slot
            self.assertEqual(spy_agree.call_count, 0, "empty-branch fast path must avoid _slot_agree")

        # Verify persistent cache populated once and reused on subsequent calls with zero rescans.
        with mock.patch.object(spc, "_scan_all_turns", wraps=spc._scan_all_turns) as spy_scan, \
             mock.patch.object(e, "_slot_agree", wraps=e._slot_agree) as spy_agree:
            for r in range(4):
                q = make_repo_prompt(r, 100 + r)
                self.assertEqual(e.pick_slot(q), 8)
            self.assertEqual(spy_scan.call_count, 0, "subsequent pick_slot calls must hit persistent cache")
            self.assertEqual(spy_agree.call_count, 0, "empty-branch fast path must not invoke _slot_agree")

        # Turn-checkpoint continuation of slot 5 (same prompt up to last <|im_start|>, different reply).
        base5 = e.slot_held[5]
        last5 = len(base5) - 8  # index of trailing T before ASSISTANT, NL + 5 reply tokens
        self.assertEqual(base5[last5], T)
        q_turn5 = base5[:last5] + [T, 1234, 5678, 9012]
        self.assertEqual(e.pick_slot(q_turn5), 5)
        self.assertEqual(e._slot_prefix(5, q_turn5, {}), last5)

        # Exact full-prefix continuation of slot 3.
        q_full3 = e.slot_held[3] + [777, 888, 999]
        self.assertEqual(e.pick_slot(q_full3), 3)
        self.assertEqual(e._slot_prefix(3, q_full3, {}), len(e.slot_held[3]))

    def test_empty_branch_fast_path_does_not_pollute_agreed_when_other_slot_has_longer_branch(self):
        """If slot 0 matches via empty-branch fast path with `last=300` while true LCP is 350,
        leaving `agreed[0]` unset ensures slot 1's shared-boundary check at `i=320` computes
        slot 0's true LCP (350 >= 320) instead of a stale clamped `300 < 320`."""
        T = 248045
        BMIN = 200
        e = _bare_engine(batch=2, branch_min=BMIN, turn_id=T)
        root = [10 + (i % 50) for i in range(360)]
        # Slot 0 has T ONLY at 300 (empty branch_turns in [200, 300), last=300), and slot 1 shares
        # identical tokens with h0 through 350 (branch T at 300, last=355): for prompt matching
        # h0[:350] + [777], slot 1's branch candidate is i=300, which slot 0 ALSO agrees past
        # (350 >= 300) -> shared by every other held slot -> slot 1 MUST return 0!
        h0 = list(root)
        h0[300] = T
        h1 = list(h0[:350]) + [999, 998, 997, 996, 995, T, 888]
        e.slot_held = [h0, h1]

        prompt = list(h0[:350]) + [777, 776, 775]
        agreed: dict = {}
        got0 = e._slot_prefix(0, prompt, agreed)
        got1 = e._slot_prefix(1, prompt, agreed)
        self.assertEqual(got0, _ref_slot_prefix(e, 0, prompt))
        self.assertEqual(got1, _ref_slot_prefix(e, 1, prompt))
        self.assertEqual(got0, 300)
        self.assertEqual(got1, 0)

        # Now test when slot 1 has a branch at 320 and h0 shares all 350 tokens with h1 (except T at 320
        # only exists in h1, wait if h1[320]==T and h0[320]==T then h0 has branch_turns=[300], not empty;
        # if h0[320]!=T then agree(0)==320 == i, so NOT < i!). Either way agreed[0] must be exact (320), not 300!
        h1_b = list(h0[:320]) + [T] + list(h0[321:350]) + [999, 998, T, 888]
        e.slot_held = [h0, h1_b]
        prompt_b = list(h1_b[:340]) + [777]
        agreed_b: dict = {}
        self.assertEqual(e._slot_prefix(0, prompt_b, agreed_b), _ref_slot_prefix(e, 0, prompt_b))
        self.assertEqual(e._slot_prefix(1, prompt_b, agreed_b), _ref_slot_prefix(e, 1, prompt_b))
        self.assertEqual(e._slot_prefix(1, prompt_b, agreed_b), 0)

    def test_persistent_cache_append_promote_truncate_replace_clear_and_config_changes(self):
        T = 248045
        BMIN = 260
        e = _bare_engine(batch=3, branch_min=BMIN, turn_id=T)

        # 1. Start with persisted buffer (>= PERSIST_MIN_LEN) with one turn at 270.
        h0 = [10 + (i % 97) for i in range(300)]
        h0[270] = T
        e.slot_held[0] = h0
        e.slot_held[1] = [500 + (i % 97) for i in range(320)]  # distinct conversation

        self.assertEqual(e._slot_prefix(0, h0[:275] + [999], {}), 270)
        self.assertIn(0, e._slot_turn_cache)
        entry1 = e._slot_turn_cache[0]
        self.assertEqual((entry1[1], entry1[4], entry1[5]), (300, 270, []))
        old_bt_ref = entry1[5]

        # 2. Tail append without turn_id: O(delta) update, no full rescan.
        h0.extend([11, 12, 13, 14, 15])
        with mock.patch.object(spc, "_scan_all_turns", wraps=spc._scan_all_turns) as spy_scan:
            self.assertEqual(e._slot_prefix(0, h0[:275] + [999], {}), 270)
            self.assertEqual(spy_scan.call_count, 0)
        self.assertEqual(e._slot_turn_cache[0][1], 305)
        self.assertEqual(e._slot_turn_cache[0][4], 270)
        self.assertEqual(e._slot_turn_cache[0][5], [])

        # 3. Tail append WITH two new turn_ids (at 306 and 310): promotes old last=270 AND 306 into branch_turns!
        h0.extend([20, T, 21, 22, 23, T, 24])
        with mock.patch.object(spc, "_scan_all_turns", wraps=spc._scan_all_turns) as spy_scan:
            p_branch = h0[:308] + [888, 887]
            self.assertEqual(e._slot_prefix(0, p_branch, {}), 306)
            self.assertEqual(_ref_slot_prefix(e, 0, p_branch), 306)
            self.assertEqual(spy_scan.call_count, 0, "tail append must use incremental O(delta) scan")
        self.assertEqual(e._slot_turn_cache[0][4], 310)
        self.assertEqual(e._slot_turn_cache[0][5], [270, 306])
        # Old branch_turns list must NOT have been mutated in place.
        self.assertEqual(old_bt_ref, [])

        # 4. Append starting from last < BMIN (must NOT promote old last into branch_turns).
        h2 = [30 + (i % 83) for i in range(260)]
        h2[100] = T  # < BMIN=260
        e.slot_held[2] = h2
        self.assertEqual(e._slot_prefix(2, h2[:105] + [777], {}), 100)
        self.assertEqual((e._slot_turn_cache[2][4], e._slot_turn_cache[2][5]), (100, []))
        h2.extend([T, 1, 2, T, 3])  # T at 260 (>= BMIN) and 263
        self.assertEqual(e._slot_prefix(2, h2[:262] + [777], {}), 260)
        self.assertEqual((e._slot_turn_cache[2][4], e._slot_turn_cache[2][5]), (263, [260]))

        # 5. In-place truncation staying >= PERSIST_MIN_LEN triggers full rescan.
        del h0[307:]
        self.assertEqual(e._slot_prefix(0, h0[:290] + [999], {}), 270)
        self.assertEqual((e._slot_turn_cache[0][1], e._slot_turn_cache[0][4], e._slot_turn_cache[0][5]), (307, 306, [270]))

        # 6. In-place truncation dropping < PERSIST_MIN_LEN evicts persistent entry & stays exact.
        del h0[100:]
        h0[50] = T
        self.assertEqual(e._slot_prefix(0, h0[:60] + [999], {}), 50)
        self.assertNotIn(0, e._slot_turn_cache)

        # 7. Growing back across PERSIST_MIN_LEN boundary populates persistent entry cleanly.
        h0.extend([40 + (i % 71) for i in range(200)])
        h0[280] = T
        self.assertEqual(e._slot_prefix(0, h0[:290] + [999], {}), 280)
        self.assertIn(0, e._slot_turn_cache)
        self.assertEqual((e._slot_turn_cache[0][4], e._slot_turn_cache[0][5]), (280, []))

        # 8. In-place tail_sig / key-position overwrite invalidates persistent entry cleanly.
        h0[280] = 77  # overwrite last turn token with non-turn token!
        self.assertEqual(e._slot_prefix(0, h0[:60] + [999], {}), 50)
        self.assertEqual(e._slot_turn_cache[0][4], 50)

        # 9. TURN_ID or BRANCH_BOUNDARY_MIN change invalidates persistent entry cleanly.
        T2 = 248099
        h0[290] = T2
        e.TURN_ID = T2
        self.assertEqual(e._slot_prefix(0, h0[:295] + [999], {}), 290)
        self.assertEqual(e._slot_turn_cache[0][2], T2)
        e.BRANCH_BOUNDARY_MIN = 40
        e.TURN_ID = T
        h0[285] = T
        self.assertEqual(e._slot_prefix(0, h0[:60] + [999], {}), 50)
        self.assertEqual(e._slot_turn_cache[0][3], 40)
        self.assertEqual(e._slot_turn_cache[0][5], [50])

        # 10. Rebinding slot_held[0] to [] or calling h.clear() drops persistent reference (weakref check).
        class _TrackList(list):
            pass

        tracked = _TrackList([10 + (i % 50) for i in range(300)] + [T, 1, 2])
        w_ref = weakref.ref(tracked)
        e.slot_held[0] = tracked
        self.assertEqual(e._slot_prefix(0, tracked[:301] + [999], {}), 300)
        self.assertIn(0, e._slot_turn_cache)
        e.slot_held[0] = []
        self.assertEqual(e._slot_prefix(0, [1, 2, 3], {}), 0)
        self.assertNotIn(0, e._slot_turn_cache)
        del tracked
        gc.collect()
        self.assertIsNone(w_ref(), "clearing slot_held must drop strong reference in _slot_turn_cache")

    def test_edge_cases_absent_turn_zero_turn_short_prompt_and_non_list_prompt(self):
        T = 248045
        e = _bare_engine(batch=4, branch_min=300, turn_id=T)
        e.slot_held = [
            [10 + (i % 50) for i in range(320)],                   # slot 0: no TURN_ID (last == -1)
            [T] + [20 + (i % 50) for i in range(319)],             # slot 1: TURN_ID only at 0 (last == 0)
            [30 + (i % 50) for i in range(310)] + [T, 1, 2, 3],    # slot 2: last == 310, empty branch_turns
            [40 + (i % 50) for i in range(310)] + [T, 4, 5, 6],    # slot 3: last == 310
        ]
        # last == -1
        self.assertEqual(e._slot_prefix(0, e.slot_held[0][:200] + [999], {}), 0)
        # last == 0
        self.assertEqual(e._slot_prefix(1, e.slot_held[1][:200] + [999], {}), 0)
        # len(prompt) <= last (both < last and == last)
        self.assertEqual(e._slot_prefix(2, e.slot_held[2][:300], {}), 0)
        self.assertEqual(e._slot_prefix(2, e.slot_held[2][:310], {}), 0)
        # tuple and array.array prompts must also match reference exactly!
        p_turn_list = e.slot_held[2][:310] + [T, 99, 98]
        p_full_list = e.slot_held[2] + [77, 88]
        for p in (tuple(p_turn_list), array.array("i", p_turn_list), tuple(p_full_list), array.array("i", p_full_list)):
            self.assertEqual(e._slot_prefix(2, p, {}), _ref_slot_prefix(e, 2, p))

    def test_randomized_fuzz_parity_large_buffers_with_mutations_and_multi_turn_branches(self):
        """Fuzz persistent cache + empty-branch fast path + multi-turn bisect against naive reference
        across 260..700-token buffers with 0..10 turns, shared roots, appends, truncations, replacements."""
        T = 248045
        BMIN = 260
        rng = random.Random(20260409)
        batch = 6
        e = _bare_engine(batch=batch, branch_min=BMIN, turn_id=T)
        root = [100 + (i % 73) for i in range(320)]
        root[270] = T
        root[295] = T

        def make_buf(idx: int) -> list[int]:
            kind = rng.choice(("empty", "no_turn", "single_turn", "multi_shared", "multi_unique"))
            if kind == "empty":
                return []
            if kind == "no_turn":
                return [200 + idx * 10 + (i % 41) for i in range(rng.randint(260, 420))]
            if kind == "single_turn":
                body = [300 + (idx % 2) * 50 + (i % 47) for i in range(rng.randint(280, 400))]
                body.extend([T, 11, 12, 13])
                return body
            if kind == "multi_shared":
                buf = list(root)
            else:
                buf = [400 + idx * 20 + (i % 53) for i in range(320)]
            for _ in range(rng.randint(1, 8)):
                buf.extend([500 + rng.randint(1, 30) for _ in range(rng.randint(5, 25))])
                buf.append(T)
            buf.extend([600 + rng.randint(1, 20) for _ in range(rng.randint(2, 15))])
            return buf

        for b in range(batch):
            e.slot_held[b] = make_buf(b)

        scoped_cache: dict = {}
        for step in range(80):
            # Interleave realistic mutations every few steps.
            if step % 5 == 1:
                mb = rng.randrange(batch)
                op = rng.choice(("append", "truncate", "replace", "clear"))
                if op == "append" and e.slot_held[mb]:
                    extra = [rng.choice([T, 701, 702, 703, 704]) for _ in range(rng.randint(1, 12))]
                    e.slot_held[mb].extend(extra)
                elif op == "truncate" and len(e.slot_held[mb]) > 50:
                    cut = rng.randint(20, len(e.slot_held[mb]) - 1)
                    del e.slot_held[mb][cut:]
                elif op == "replace":
                    e.slot_held[mb] = make_buf(mb)
                else:
                    e.slot_held[mb] = []
                scoped_cache.pop(mb, None)

            non_empty = [h for h in e.slot_held if h]
            if not non_empty:
                prompt = [800 + i for i in range(300)]
            else:
                src = rng.choice(non_empty)
                qkind = rng.choice(("cont", "eq", "turn", "branch", "fresh"))
                if qkind == "cont":
                    prompt = list(src) + [901, 902, 903]
                elif qkind == "eq":
                    prompt = list(src)
                elif qkind == "turn":
                    cut = rng.randint(1, len(src))
                    prompt = list(src[:cut]) + [910, 911, 912]
                elif qkind == "branch":
                    cut = rng.randint(min(len(src), BMIN), len(src))
                    prompt = list(src[:cut]) + [920, 921, 922]
                else:
                    prompt = [950 + (i % 37) for i in range(rng.randint(280, 420))]

            for b in range(batch):
                want = _ref_slot_prefix(e, b, prompt)
                self.assertEqual(e._slot_prefix(b, prompt, {}, _turn_cache=None), want, (step, b))
                self.assertEqual(e._slot_prefix(b, prompt, {}, _turn_cache=scoped_cache), want, (step, b))
            want_slot = _ref_pick_slot(e, prompt)
            self.assertEqual(e.pick_slot(prompt, _turn_cache=None), want_slot, step)
            self.assertEqual(e.pick_slot(prompt, _turn_cache=scoped_cache), want_slot, step)


class CoalesceEarlyExitTests(unittest.TestCase):
    def test_non_shared_warm_unread_leader_exceeding_co_tok_lim_early_exits_without_pick_slot(self):
        """When not shared_sp and warm_unread=True, lead_eff >= co_tok_lim must return 0 immediately
        without calling pick_slot or estimating any follower."""
        T = StrataEngine.TURN_ID
        batch = 64
        e = _bare_engine(batch=batch, branch_min=8192, turn_id=T)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        e.active_decode_slots.add(0)
        # Seed 32 idle held slots (shared-prefix multi-slot shape).
        pfx = [100 + (i % 300) for i in range(2000)]
        for b in range(1, 33):
            e.slot_held[b] = pfx + [5000 + b * 10 + j for j in range(500)] + [T, 1, 2]
            e._stamp_slot_held_locked(b)

        now = time.monotonic()
        lead_prompt = pfx + [7000 + j for j in range(72000)]
        waiters = []
        for i in range(63):
            p = pfx + [8000 + i * 100 + j for j in range(1000)]
            waiters.append([len(p), now, True, p, threading.Event()])
        e.wait_lens = waiters
        e.arrivals = [now] * 64

        for lead_unread in (71700, 16384):  # strictly > and exact == boundary
            with self.subTest(lead_unread=lead_unread):
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
                with mock.patch.dict(os.environ, {
                    "STRATA_COALESCE_WARM_UNREAD": "1",
                    "STRATA_COALESCE_SHARED_PREFIX": "0",
                }), \
                     mock.patch.object(e, "pick_slot", wraps=e.pick_slot) as spy_pick, \
                     mock.patch.object(e, "_estimate_coalesce_warm_unread_locked",
                                       wraps=e._estimate_coalesce_warm_unread_locked) as spy_est, \
                     mock.patch.object(e, "_estimate_coalesce_warm_unread_pair_locked",
                                       wraps=e._estimate_coalesce_warm_unread_pair_locked) as spy_pair, \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 50), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                     mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
                    t0 = time.monotonic()
                    picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=False, lead_unread=lead_unread)
                    dt = time.monotonic() - t0
                self.assertEqual(picked, 0)
                self.assertEqual(sent, [])
                self.assertEqual(spy_pick.call_count, 0, "early exit must skip pick_slot completely")
                self.assertEqual(spy_est.call_count, 0, "early exit must skip follower warm-unread estimation")
                self.assertEqual(spy_pair.call_count, 0, "early exit must skip lead_linear_eff fallback scan")
                self.assertLess(dt, 0.04, f"early exit must not sleep COALESCE_WAIT_MS (slept {dt:.3f}s)")

    def test_non_shared_cold_leader_exceeding_co_tok_lim_early_exits_and_tight_boundary_still_coalesces(self):
        """When not shared_sp and warm_unread=False:
        - len(lead_prompt) + 32 > co_tok_lim (e.g. 20000 or 16353) -> early exit without pick_slot.
        - len(lead_prompt) + 32 == co_tok_lim (16352 + 32 == 16384) -> STILL coalesces 32-token follower!"""
        e = _bare_engine(batch=4)
        e.slot_busy[0] = True
        e.active_decode_slots.add(0)
        now = time.monotonic()
        e.arrivals = [now, now, now]
        f32 = [42] * 32
        e.wait_lens = [[len(f32), now, True, f32, threading.Event()]]

        # Oversized leaders (20000 and exact boundary 16353 -> 16353 + 32 = 16385 > 16384): early exit.
        for lead_len in (20000, 16353):
            with self.subTest(lead_len=lead_len):
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
                with mock.patch.dict(os.environ, {
                    "STRATA_COALESCE_WARM_UNREAD": "0",
                    "STRATA_COALESCE_SHARED_PREFIX": "0",
                }), \
                     mock.patch.object(e, "pick_slot", wraps=e.pick_slot) as spy_pick, \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                     mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
                    picked = e._coalesce(threading.Event(), [7] * lead_len, skip_wait=True)
                self.assertEqual(picked, 0)
                self.assertEqual(sent, [])
                self.assertEqual(spy_pick.call_count, 0)

        # Exact tight boundary: 16352 + 32 == 16384 -> MUST still coalesce the 32-token follower!
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_WARM_UNREAD": "0",
            "STRATA_COALESCE_SHARED_PREFIX": "0",
        }), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            picked = e._coalesce(threading.Event(), [7] * 16352, skip_wait=True)
        self.assertEqual(picked, 1)
        self.assertEqual(sent, [1])

    def test_non_shared_warm_unread_leader_under_co_tok_lim_still_coalesces(self):
        """When not shared_sp and warm_unread=True, lead_eff < co_tok_lim (8000 and tight boundary 16383)
        must still coalesce eligible warm followers."""
        for lead_eff, f_new in ((8000, 100), (16383, 1)):
            with self.subTest(lead_eff=lead_eff, f_new=f_new):
                e = _bare_engine(batch=4, radix_prefix=1)
                e.slot_busy[0] = True
                e.active_decode_slots.add(0)
                held1 = [100 + (i % 500) for i in range(1500)]
                e.slot_held[1] = list(held1)
                e._stamp_slot_held_locked(1)
                f_prompt = list(held1) + [90000 + j for j in range(f_new)]
                now = time.monotonic()
                e.arrivals = [now, now]
                e.wait_lens = [[len(f_prompt), now, True, f_prompt, threading.Event()]]
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
                lead_prompt = [500 + (i % 500) for i in range(20000)]

                with mock.patch.dict(os.environ, {
                    "STRATA_COALESCE_WARM_UNREAD": "1",
                    "STRATA_COALESCE_SHARED_PREFIX": "0",
                }), \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                     mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
                    picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True, lead_unread=lead_eff)
                self.assertEqual(picked, 1)
                self.assertEqual(sent, [1])

    def test_shared_sp_enabled_does_not_falsely_early_exit_when_lead_exceeds_co_tok_lim(self):
        """When shared_sp=True and lead_eff = 71700 > co_tok_lim = 16384, shared-prefix suffix
        subtraction can reduce eff_lead below shared_tok_lim -> must NOT early-exit!"""
        shared_pfx = [100 + (i % 600) for i in range(72000)]
        lead_prompt = shared_pfx + [80000 + j for j in range(200)]   # 72,200 tokens
        f_prompt = shared_pfx + [90000 + j for j in range(200)]      # 72,200 tokens, lcp=72,000 -> suffix=200

        for warm_env in ("0", "1"):
            with self.subTest(warm_unread=warm_env):
                e = _bare_engine(batch=4, radix_prefix=1)
                e.slot_busy[0] = True
                e.active_decode_slots.add(0)
                now = time.monotonic()
                e.arrivals = [now, now]
                e.wait_lens = [[len(f_prompt), now, True, f_prompt, threading.Event()]]
                sent = []
                e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)

                with mock.patch.dict(os.environ, {
                    "STRATA_COALESCE_SHARED_PREFIX": "1",
                    "STRATA_COALESCE_WARM_UNREAD": warm_env,
                }), \
                     mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                     mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                     mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                     mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
                    picked = e._coalesce(
                        threading.Event(), lead_prompt, skip_wait=True,
                        lead_unread=71700 if warm_env == "1" else None,
                    )
                self.assertEqual(picked, 1)
                self.assertEqual(sent, [1])

    def test_warm_unread_multi_turn_coalesce_uses_lazy_ref_lcp_and_preserves_exact_slot_order(self):
        """Under warm_unread=True, shared_sp=False with lead_eff < co_tok_lim and multi-turn held slots
        (non-empty branch_turns), lazy _TURN_CACHE_REF_KEY accelerates _slot_agree_cached while keeping
        exact slot selection parity."""
        T = StrataEngine.TURN_ID
        batch = 32
        shared_pfx = [100 + (i % 500) for i in range(12000)]
        shared_pfx[9000] = T  # shared boundary >= BRANCH_BOUNDARY_MIN -> non-empty branch_turns

        e = _bare_engine(batch=batch, branch_min=8192, turn_id=T, radix_prefix=1)
        e.slot_busy[0] = True
        e.active_decode_slots.add(0)
        for b in range(1, 13):
            e.slot_held[b] = shared_pfx + [3000 + b, 3100 + b, T, 3200 + b, 3300 + b]
            e._stamp_slot_held_locked(b)
        e._record_recent_seq(shared_pfx, len(shared_pfx))

        lead_prompt = shared_pfx + [2000 + i for i in range(60)]
        now = time.monotonic()
        followers = []
        for i in range(10):
            p = shared_pfx + [4000 + i] + [5000 + j for j in range(59)]
            followers.append([len(p), now, True, p, threading.Event()])
        e.wait_lens = followers
        e.arrivals = [now] * 12

        ref_e = _bare_engine(batch=batch, branch_min=8192, turn_id=T, radix_prefix=1)
        ref_e.slot_busy = list(e.slot_busy)
        ref_e.slot_held = [list(h) for h in e.slot_held]
        expected_slots = []
        for entry in followers:
            s = _ref_pick_slot(ref_e, entry[3])
            expected_slots.append(s)
            ref_e.slot_busy[s] = True
            ref_e.slot_held[s] = []

        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "0",
            "STRATA_COALESCE_WARM_UNREAD": "1",
        }), \
             mock.patch.object(e, "_lcp_len", wraps=e._lcp_len) as spy_lcp, \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            picked = e._coalesce(threading.Event(), lead_prompt, skip_wait=True, lead_unread=60)

        self.assertEqual(picked, len(followers))
        self.assertEqual(sent, expected_slots)
        # 10 follower _lead_lcp + 12 held-slot ref LCPs = 22 (vs 10 * 12 = 120 without ref table!).
        self.assertLessEqual(spy_lcp.call_count, len(followers) + 12)

    def test_radix_branch_lead_eff_below_limit_with_large_linear_eff_still_coalesces_fork_safe_follower(self):
        """Early-exit must check `lead_eff` (not `lead_linear_eff`): a radix-branched leader with
        `lead_eff=100 < co_tok_lim` and `lead_linear_eff=20000 > co_tok_lim` can still coalesce a
        fork-safe follower sharing the leader's resume point."""
        e = _bare_engine(batch=4, radix_prefix=1)
        e.slot_busy[0] = True
        e.active_decode_slots.add(0)
        shared_20k = [100 + (i % 600) for i in range(20000)]
        e._record_recent_seq(shared_20k, len(shared_20k))
        lead_prompt = shared_20k + [70000 + j for j in range(100)]
        f_prompt = shared_20k + [80000 + j for j in range(100)]
        now = time.monotonic()
        e.arrivals = [now, now]
        e.wait_lens = [[len(f_prompt), now, True, f_prompt, threading.Event()]]
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append(slot)
        lead_cancel = threading.Event()
        lead_cancel._strata_lead_linear_unread = 20100  # > COALESCE_TOKENS=16384

        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "0",
            "STRATA_COALESCE_WARM_UNREAD": "1",
        }), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 0):
            picked = e._coalesce(lead_cancel, lead_prompt, skip_wait=True, lead_unread=100)
        self.assertEqual(picked, 1)
        self.assertEqual(sent, [1])

        # With COALESCE_DECODE_CAP=512 and active decode (slot 0 busy), lead_unread=256 >= 256 early-exits
        # without calling pick_slot or _estimate_coalesce_warm_unread_pair_locked.
        e2 = _bare_engine(batch=4, radix_prefix=1)
        e2.slot_busy[0] = True
        e2.active_decode_slots.add(0)
        e2.arrivals = [now, now]
        e2.wait_lens = [[len(f_prompt), now, True, f_prompt, threading.Event()]]
        with mock.patch.dict(os.environ, {
            "STRATA_COALESCE_SHARED_PREFIX": "0",
            "STRATA_COALESCE_WARM_UNREAD": "1",
        }), \
             mock.patch.object(e2, "pick_slot", wraps=e2.pick_slot) as spy_pick, \
             mock.patch.object(e2, "_estimate_coalesce_warm_unread_pair_locked",
                               wraps=e2._estimate_coalesce_warm_unread_pair_locked) as spy_pair, \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
             mock.patch.object(server, "COALESCE_DECODE_CAP", 512):
            self.assertEqual(e2._coalesce(threading.Event(), lead_prompt, skip_wait=True, lead_unread=256), 0)
            self.assertEqual(spy_pick.call_count, 0)
            self.assertEqual(spy_pair.call_count, 0)


if __name__ == "__main__":
    unittest.main()
