"""Unit tests for automatic shared-prefix BCO coalescing on hardware-verified CUDA tiers
(`coalesce_shared_prefix_bco_auto=1` + `bco_cold_prefix_split=1`) and `4x8K_unsh` non-regression.

Run:
    PYTHONPATH=terminal python3 -m unittest -v serve.test_coalesce_shared_prefix_bco
    python3 -m pytest terminal/serve/test_coalesce_shared_prefix_bco.py
"""
from __future__ import annotations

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
from serve.server_parts.coalesce_auto import (  # noqa: E402
    coalesce_shared_prefix_bco_auto,
    coalesce_shared_prefix_mode,
    coalesce_shared_prefix_tokens_limit,
    coalesce_should_wait_tokenizing_locked,
    coalesce_solo_tok_inflight,
    coalesce_tok_wait_budgets,
)
from serve.test_coalesce_warm_unread import _make_engine  # noqa: E402


class SharedPrefixBcoAutoTests(unittest.TestCase):
    def _make_sm89_engine(self, *, slots: int = 8, ctx: int = 65536):
        eng = _make_engine(n=slots, co_read=1, radix_prefix=1, shared_prefix_mib=64)
        eng.info.update({
            "arch": "qwen4exp",
            "all_cached": 1,
            "ctx": ctx,
            "bco_cold_prefix_split": 1,
            "coalesce_warm_unread_auto": 1,
            "coalesce_shared_prefix_bco_auto": 1,
        })
        return eng

    def test_bco_auto_gating_and_explicit_rollbacks(self):
        eng = self._make_sm89_engine()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
            os.environ.pop("STRATA_COALESCE_TOKENS", None)
            self.assertTrue(coalesce_shared_prefix_bco_auto(eng.info))
            self.assertEqual(eng._coalesce_shared_prefix_mode(), (True, True))
            self.assertTrue(eng._coalesce_shared_prefix_enabled())
            self.assertEqual(
                coalesce_shared_prefix_tokens_limit(eng.info, None, 16384, True),
                36864,
            )
            # Explicit STRATA_COALESCE_TOKENS overrides auto lift.
            self.assertEqual(
                coalesce_shared_prefix_tokens_limit(eng.info, "16384", 16384, True),
                16384,
            )
            # Explicit STRATA_COALESCE_SHARED_PREFIX=0 disables cleanly.
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "0"}):
                self.assertEqual(eng._coalesce_shared_prefix_mode(), (False, False))
                self.assertFalse(eng._coalesce_shared_prefix_enabled())
            # Explicit STRATA_COALESCE_SHARED_PREFIX=1 uses full shared-prefix mode (bco_auto_only=False).
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
                self.assertEqual(eng._coalesce_shared_prefix_mode(), (True, False))

        # Restart-fresh hygiene: engine restart must never carry over stale coalesce_shared_prefix_bco_auto.
        self.assertIn("coalesce_shared_prefix_bco_auto", server.StrataEngine._RESTART_FRESH_INFO_KEYS)

        # Unmeasured tiers (e.g. sm120-96g-linux / sm121-gb10-128g-uma) advertise bco_cold_prefix_split=1 +
        # coalesce_warm_unread_auto=1 WITHOUT coalesce_shared_prefix_bco_auto=1 -> MUST stay strictly OFF.
        no_bco_auto = dict(eng.info)
        no_bco_auto.pop("coalesce_shared_prefix_bco_auto")
        self.assertFalse(coalesce_shared_prefix_bco_auto(no_bco_auto))
        self.assertEqual(coalesce_shared_prefix_mode(eng, no_bco_auto, None), (False, False))

        # Missing bco_cold_prefix_split or radix/shared-prefix caching also stays OFF.
        no_split = dict(eng.info)
        no_split.pop("bco_cold_prefix_split")
        self.assertEqual(coalesce_shared_prefix_mode(eng, no_split, None), (False, False))

        no_prefix_cache = dict(eng.info)
        no_prefix_cache["radix_prefix"] = 0
        no_prefix_cache["shared_prefix_mib"] = 0
        self.assertEqual(coalesce_shared_prefix_mode(eng, no_prefix_cache, None), (False, False))

    def test_nvfp4_8x32k_coalesces_all_7_followers_in_one_bco_split_wave(self):
        """NVFP4 8x32K (28,638 shared prefix + 4,229 unique suffix = 32,867 tokens, batch=8, ctx=65536)
        coalesces all 7 followers in 1 BCO cold-prefix split wave under default 0-env."""
        eng = self._make_sm89_engine(slots=8, ctx=65536)
        shared = [(i % 251) + 10 for i in range(28638)]
        prompts = [shared + [((i + 1 + s * 37) % 251) + 10 for i in range(4229)] for s in range(8)]
        self.assertEqual(len(prompts[0]), 32867)

        lead_cancel = threading.Event()
        waiter_cancels = [threading.Event() for _ in range(7)]
        bco_calls = []

        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(eng, "_send_bco", side_effect=lambda s, p, payload_bytes=None: bco_calls.append((s, len(p)))), \
             mock.patch.object(server, "COALESCE_TOKENS", 16384), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
            os.environ.pop("STRATA_COALESCE_TOKENS", None)
            now = time.monotonic()
            with eng.slot_cv:
                eng.arrivals.extend([now] * 8)
                for idx in range(7):
                    eng.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiter_cancels[idx]])
            picked = eng._coalesce(lead_cancel, prompts[0], skip_wait=True)
            self.assertEqual(picked, 7)
            self.assertEqual(len(bco_calls), 7)

            # Release preslots and verify explicit STRATA_COALESCE_TOKENS=16384 caps to 2 followers (3*4229=12687).
            for c in waiter_cancels:
                eng._release_preslot(c)
            bco_calls.clear()
            waiter_cancels2 = [threading.Event() for _ in range(7)]
            with eng.slot_cv:
                eng.wait_lens.clear()
                for idx in range(7):
                    eng.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiter_cancels2[idx]])
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_TOKENS": "16384"}):
                picked_capped = eng._coalesce(lead_cancel, prompts[0], skip_wait=True)
            self.assertEqual(picked_capped, 2)
            for c in waiter_cancels2:
                eng._release_preslot(c)

            # Explicit STRATA_COALESCE_SHARED_PREFIX=0 rolls back to 0 followers on 32K prompts.
            bco_calls.clear()
            waiter_cancels3 = [threading.Event() for _ in range(7)]
            with eng.slot_cv:
                eng.wait_lens.clear()
                for idx in range(7):
                    eng.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiter_cancels3[idx]])
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "0"}):
                self.assertEqual(eng._coalesce(lead_cancel, prompts[0], skip_wait=True), 0)

    def test_4x8k_unshared_never_stalls_on_tokenizing_peers(self):
        """Unshared-burst guard: cold 0%-shared 4x8K_unsh bursts with distinct prefix_sig MUST NOT stall
        on in-flight tokenizing siblings or force unshared BCO (tok_inflight == 0, non_shared_budget == 0)."""
        eng = self._make_sm89_engine(slots=8, ctx=65536)
        prompts_8k = [[((i + s * 97) % 251) + 10 for i in range(8192)] for s in range(4)]
        cancels = [threading.Event() for _ in range(4)]
        for idx, c in enumerate(cancels):
            eng.begin_tokenizing(c, prefix_sig=hash(f"unshared-prompt-{idx}"), est_tokens=8192)
        try:
            with eng.slot_cv:
                tok_unsh = coalesce_solo_tok_inflight(
                    eng, cancels[0], prompts_8k[0],
                    co_wait_on=False, bco_sp_only=True, warm_unread_on=True,
                    co_tok_lim=16384, min_shared_lcp=server.COALESCE_SHARED_PREFIX_MIN_LCP,
                    max_nonshared_radix=eng.COALESCE_WARM_UNREAD_MAX_NONSHARED_RADIX_BRANCH,
                    my_cvec=None, my_priority=server.PRIORITY_FOREGROUND,
                )
            self.assertEqual(tok_unsh, 0, "0%-shared 4x8K must NOT wait on unrelated tokenizing siblings")

            ns_budget, strict = coalesce_tok_wait_budgets(
                solo_wait=False, warm_tok_wait=False, bco_sp_only=True,
                co_tok_lim=16384, warm_unread=True, lead_len=8192, lead_eff=8192,
                lead_nonshared_radix_branch=False, max_nonshared_radix=512,
            )
            self.assertEqual((ns_budget, strict), (0, True))
            with eng.slot_cv:
                self.assertFalse(coalesce_should_wait_tokenizing_locked(
                    eng, cancels[0], getattr(cancels[0], "_strata_prefix_sig", None),
                    bco_sp_only=True, solo_wait=False, warm_tok_wait=False,
                    allow_shared_prefix=True, non_shared_budget=ns_budget, strict_budget=strict,
                    lead_priority=server.PRIORITY_FOREGROUND,
                ))
        finally:
            for c in cancels:
                eng.end_tokenizing(c)

        # Contrast: matching prefix_sig on 8x32K DOES trigger tok_inflight == 1 so leader enters _coalesce().
        shared_cancels = [threading.Event() for _ in range(2)]
        shared_sig = hash("shared-28k-prefix-signature")
        for c in shared_cancels:
            eng.begin_tokenizing(c, prefix_sig=shared_sig, est_tokens=32867)
        try:
            p_32k = [42] * 32867
            with eng.slot_cv:
                tok_sh = coalesce_solo_tok_inflight(
                    eng, shared_cancels[0], p_32k,
                    co_wait_on=False, bco_sp_only=True, warm_unread_on=True,
                    co_tok_lim=16384, min_shared_lcp=server.COALESCE_SHARED_PREFIX_MIN_LCP,
                    max_nonshared_radix=eng.COALESCE_WARM_UNREAD_MAX_NONSHARED_RADIX_BRANCH,
                    my_cvec=None, my_priority=server.PRIORITY_FOREGROUND,
                )
            self.assertEqual(tok_sh, 1, "matching-prefix 8x32K must wait to coalesce in BCO split wave")
        finally:
            for c in shared_cancels:
                eng.end_tokenizing(c)

    def test_4x8k_unshared_ignores_http_prerender_none_none_peers(self):
        """Real HTTP pre-render peers call begin_tokenizing(peer_cancel) with (prefix_sig=None, est_tokens=None)
        before chat-template rendering finishes. Under bco_sp_only=True and cold leader (warm_hint=False),
        both coalesce_solo_tok_inflight and _coalesce MUST ignore (None, None) peers (tok_inflight == 0,
        stays solo GEN without stalling)."""
        eng = self._make_sm89_engine(slots=8, ctx=65536)
        prompt_8k = [((i * 13) % 251) + 10 for i in range(8192)]
        lead_cancel = threading.Event()
        lead_sig = hash("cold-8k-leader-sig")
        lead_cancel._strata_prefix_sig = lead_sig
        peer_cancels = [threading.Event() for _ in range(3)]
        for pc in peer_cancels:
            eng.begin_tokenizing(pc)  # Real HTTP pre-render registration: (prefix_sig=None, est_tokens=None)
        try:
            with eng.slot_cv:
                # 1) Leader with non-None prefix_sig vs (None, None) pre-render peers -> tok_inflight == 0.
                tok_inflight = coalesce_solo_tok_inflight(
                    eng, lead_cancel, prompt_8k,
                    co_wait_on=False, bco_sp_only=True, warm_unread_on=True,
                    co_tok_lim=16384, min_shared_lcp=server.COALESCE_SHARED_PREFIX_MIN_LCP,
                    max_nonshared_radix=eng.COALESCE_WARM_UNREAD_MAX_NONSHARED_RADIX_BRANCH,
                    my_cvec=None, my_priority=server.PRIORITY_FOREGROUND,
                )
                self.assertEqual(tok_inflight, 0)
                self.assertFalse(coalesce_should_wait_tokenizing_locked(
                    eng, lead_cancel, lead_sig,
                    bco_sp_only=True, solo_wait=False, warm_tok_wait=False,
                    allow_shared_prefix=True, non_shared_budget=0, strict_budget=True,
                    lead_priority=server.PRIORITY_FOREGROUND,
                ))
                # 2) Leader with prefix_sig=None vs (None, None) pre-render peers -> ALSO 0 / False.
                lead_none = threading.Event()
                self.assertEqual(coalesce_solo_tok_inflight(
                    eng, lead_none, prompt_8k,
                    co_wait_on=False, bco_sp_only=True, warm_unread_on=True,
                    co_tok_lim=16384, min_shared_lcp=server.COALESCE_SHARED_PREFIX_MIN_LCP,
                    max_nonshared_radix=eng.COALESCE_WARM_UNREAD_MAX_NONSHARED_RADIX_BRANCH,
                    my_cvec=None, my_priority=server.PRIORITY_FOREGROUND,
                ), 0)
                self.assertFalse(coalesce_should_wait_tokenizing_locked(
                    eng, lead_none, None,
                    bco_sp_only=True, solo_wait=False, warm_tok_wait=False,
                    allow_shared_prefix=True, non_shared_budget=0, strict_budget=True,
                    lead_priority=server.PRIORITY_FOREGROUND,
                ))

            # 3) End-to-end _coalesce() must return immediately (0 followers, zero wait) even with skip_wait=False!
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
                t0 = time.monotonic()
                picked = eng._coalesce(lead_cancel, prompt_8k, skip_wait=False)
                dt = time.monotonic() - t0
                self.assertEqual(picked, 0)
                self.assertLess(dt, 0.08, f"_coalesce stalled {dt:.3f}s on (None, None) pre-render peers")

            # 4) Once a peer updates to a matching non-None prefix_sig, BOTH predicates wake/wait (== 1 / True).
            eng.update_tokenizing(peer_cancels[0], prefix_sig=lead_sig, est_tokens=32867)
            with eng.slot_cv:
                self.assertEqual(coalesce_solo_tok_inflight(
                    eng, lead_cancel, prompt_8k,
                    co_wait_on=False, bco_sp_only=True, warm_unread_on=True,
                    co_tok_lim=16384, min_shared_lcp=server.COALESCE_SHARED_PREFIX_MIN_LCP,
                    max_nonshared_radix=eng.COALESCE_WARM_UNREAD_MAX_NONSHARED_RADIX_BRANCH,
                    my_cvec=None, my_priority=server.PRIORITY_FOREGROUND,
                ), 1)
                self.assertTrue(coalesce_should_wait_tokenizing_locked(
                    eng, lead_cancel, lead_sig,
                    bco_sp_only=True, solo_wait=False, warm_tok_wait=False,
                    allow_shared_prefix=True, non_shared_budget=0, strict_budget=True,
                    lead_priority=server.PRIORITY_FOREGROUND,
                ))
        finally:
            for pc in peer_cancels:
                eng.end_tokenizing(pc)


if __name__ == "__main__":
    unittest.main()
