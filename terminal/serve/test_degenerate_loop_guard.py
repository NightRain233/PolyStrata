"""Exhaustive parity & boundary tests for DegenerateLoopGuard and reasoning_token_loop_period."""
from __future__ import annotations

import random
import unittest

from serve.server_parts.base import (
    DEGENERATE_LOOP_MAX_PERIOD,
    DEGENERATE_LOOP_MIN_CYCLES,
    DEGENERATE_LOOP_WINDOW,
    LOOP_TOKEN_MAX_PERIOD,
    LOOP_TOKEN_MIN_CYCLES,
    LOOP_TOKEN_MIN_SPAN,
    DegenerateLoopGuard,
    _DEGENERATE_SIG_ROTATE,
    _DEGENERATE_SIG_SPAN,
    _find_primitive_suffix_period,
    reasoning_token_loop_period,
)
from serve.server_parts.engines import ByteTokenizer


def _ref_find_primitive_suffix_period(
    ids: list[int],
    max_period: int,
    min_cycles: int,
    min_span: int,
) -> tuple[int, int] | None:
    n_ids = len(ids)
    if n_ids < min_span:
        return None
    last_tok = ids[-1]
    max_p = min(max_period, n_ids // min_cycles)
    for p in range(1, max_p + 1):
        if ids[-1 - p] != last_tok or ids[-1 - 2 * p] != last_tok:
            continue
        span = p * min_cycles
        if span < min_span:
            span = min_span
        if n_ids < span:
            continue
        start = n_ids - span
        if ids[start + p:] == ids[start:n_ids - p]:
            return p, span
    return None


class _DictTok:
    def __init__(self, table: dict[int, str]):
        self._table = table

    def decode(self, ids: list[int]) -> str:
        return "".join(self._table.get(i, f"w{i} ") for i in ids)


class DegenerateLoopGuardOptimizationTests(unittest.TestCase):
    def test_signature_span_matches_minimum_overlap_theorem(self):
        min_overlap = min(
            max(DEGENERATE_LOOP_WINDOW, p * DEGENERATE_LOOP_MIN_CYCLES) - p
            for p in range(1, DEGENERATE_LOOP_MAX_PERIOD + 1)
        )
        self.assertEqual(_DEGENERATE_SIG_SPAN, min_overlap)

    def test_exhaustive_periods_1_to_128_trigger_at_exact_index(self):
        # Verify every single period p in 1..128 triggers at the exact span boundary with zero false negatives.
        # Use "<parameter=x" (matches _LOOP_STRUCT_TAG_RE without closing ">") so p=1 exercises rule (b)
        # rather than pre-empting on rule (a) orphan_structural_tags(8) at token 8.
        tag_tok = 900001
        tok = _DictTok({tag_tok: "<parameter=x"})
        for p in range(1, DEGENERATE_LOOP_MAX_PERIOD + 1):
            span = max(DEGENERATE_LOOP_WINDOW, p * DEGENERATE_LOOP_MIN_CYCLES)
            # Build primitive unit of exact length p (distinct non-tag tokens + one tag token at slot 0).
            unit = [tag_tok] + [10000 + p * 200 + j for j in range(1, p)]
            # Prepend 5 unique non-repeating tokens so trigger is strictly at offset 5 + span - 1.
            prefix = [1, 2, 3, 4, 5]
            reps = (span + p - 1) // p + 1
            stream = prefix + (unit * reps)
            guard = DegenerateLoopGuard(tok)
            hit_at = None
            hit_msg = None
            for idx, tid in enumerate(stream):
                res = guard.feed(tid, tok.decode([tid]), state="content")
                if res is not None:
                    hit_at = idx
                    hit_msg = res
                    break
            self.assertEqual(hit_msg, f"repeating_tag_loop(period={p},tokens={span})", f"p={p}")
            self.assertEqual(hit_at, len(prefix) + span - 1, f"p={p}")

    def test_dict_rotation_trim_and_plain_batch_handoff_boundaries(self):
        tag_tok = 900002
        tok = _DictTok({tag_tok: "</think>"})
        for prefix_len in (250, _DEGENERATE_SIG_ROTATE - 1, _DEGENERATE_SIG_ROTATE, _DEGENERATE_SIG_ROTATE + 1, 384, 768, 900):
            for p in (17, 42, 43, 128):
                with self.subTest(prefix_len=prefix_len, p=p):
                    span = max(DEGENERATE_LOOP_WINDOW, p * DEGENERATE_LOOP_MIN_CYCLES)
                    prefix = [500000 + i for i in range(prefix_len)]
                    unit = [tag_tok] + [200000 + j for j in range(1, p)]
                    reps = (span + p - 1) // p + 1
                    tail = unit * reps
                    guard = DegenerateLoopGuard(tok)
                    # Feed prefix via record_plain_batch in mixed chunks, then feed repeating tail token-by-token.
                    pos = 0
                    while pos < len(prefix):
                        chunk = prefix[pos:pos + 19]
                        guard.record_plain_batch(chunk, "plain ")
                        pos += len(chunk)
                    # Also deliver first (span - 5) tokens of repeating tail via batch, last 5 via feed().
                    split = max(0, span - 5)
                    guard.record_plain_batch(tail[:split], "repeat ")
                    got = None
                    for tid in tail[split:]:
                        res = guard.feed(tid, tok.decode([tid]), state="content")
                        if res is not None:
                            got = res
                            break
                    self.assertEqual(got, f"repeating_tag_loop(period={p},tokens={span})")

        # Reset must clear signature state so post-reset sequences behave identically to a fresh guard.
        guard = DegenerateLoopGuard(tok)
        guard.record_plain_batch(list(range(300)), "x" * 300)
        guard.reset()
        self.assertEqual(guard._abs_pos, 0)
        self.assertEqual(len(guard._sig_cur), 0)
        self.assertEqual(len(guard._sig_prev), 0)
        unit = [tag_tok] + [300000 + j for j in range(1, 42)]
        got = None
        for tid in unit * 4:
            res = guard.feed(tid, tok.decode([tid]), state="content")
            if res is not None:
                got = res
                break
        self.assertEqual(got, "repeating_tag_loop(period=42,tokens=128)")

    def test_find_primitive_suffix_period_and_reasoning_loop_fuzz_parity(self):
        bt = ByteTokenizer()
        rng = random.Random(20270102)
        for case in range(250):
            n = rng.randint(80, 420)
            if case % 2 == 0:
                p = rng.randint(1, min(140, n // 3))
                unit = [rng.randint(65, 90) for _ in range(p)]
                if case % 6 == 0:
                    unit = bt.encode("alpha beta gamma ")[:p] or unit
                    p = len(unit)
                pre = [rng.randint(65, 90) for _ in range(max(0, n - p * 4))]
                seq = pre + unit * 4
            else:
                alpha = rng.randint(2, 30)
                seq = [rng.randint(65, 65 + alpha) for _ in range(n)]
            self.assertEqual(
                _find_primitive_suffix_period(seq, DEGENERATE_LOOP_MAX_PERIOD, DEGENERATE_LOOP_MIN_CYCLES, DEGENERATE_LOOP_WINDOW),
                _ref_find_primitive_suffix_period(seq, DEGENERATE_LOOP_MAX_PERIOD, DEGENERATE_LOOP_MIN_CYCLES, DEGENERATE_LOOP_WINDOW),
            )
            self.assertEqual(
                _find_primitive_suffix_period(seq, LOOP_TOKEN_MAX_PERIOD, LOOP_TOKEN_MIN_CYCLES, LOOP_TOKEN_MIN_SPAN),
                _ref_find_primitive_suffix_period(seq, LOOP_TOKEN_MAX_PERIOD, LOOP_TOKEN_MIN_CYCLES, LOOP_TOKEN_MIN_SPAN),
            )
            # Also confirm reasoning_token_loop_period returns primitive period cleanly.
            got_p = reasoning_token_loop_period(seq, bt)
            if got_p is not None:
                self.assertGreaterEqual(got_p, 2)
                self.assertLessEqual(got_p, LOOP_TOKEN_MAX_PERIOD)


if __name__ == "__main__":
    unittest.main()
