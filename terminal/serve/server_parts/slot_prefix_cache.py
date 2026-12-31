"""Persistent per-slot turn-boundary cache & fast `_slot_prefix` lookup for StrataEngine.

Extracted into `serve/server_parts/slot_prefix_cache.py` so `serve/server.py` stays compact.
"""
from __future__ import annotations

import bisect

# Persist per-slot turn indices in `eng._slot_turn_cache` at or above this length so short
# synthetic test lists (which may mutate elements in place without changing length) always scan
# fresh (~1 us), while real prompts/conversations get O(1) persistent turn-boundary lookups.
PERSIST_MIN_LEN = 256


def invalidate_slot_turn_cache(eng, slot: int | None = None) -> None:
    """Drop cached turn-boundary metadata for `slot` (or all slots when `slot is None`)."""
    cache = eng.__dict__.get("_slot_turn_cache")
    if cache:
        if slot is None:
            cache.clear()
        else:
            cache.pop(slot, None)


def _compute_tail_sig(h, length: int) -> tuple[int, int, int, int, int]:
    return (
        h[0],
        h[length >> 2],
        h[length >> 1],
        h[(length * 3) >> 2],
        h[length - 1],
    )


def _sig_matches(
    h,
    cached_len: int,
    turn_id: int,
    last: int,
    branch_turns: list[int],
    sig: tuple[int, int, int, int, int],
) -> bool:
    if (
        h[0] != sig[0]
        or h[cached_len - 1] != sig[4]
        or h[cached_len >> 1] != sig[2]
        or h[cached_len >> 2] != sig[1]
        or h[(cached_len * 3) >> 2] != sig[3]
    ):
        return False
    if last >= 0 and h[last] != turn_id:
        return False
    if branch_turns and (h[branch_turns[0]] != turn_id or h[branch_turns[-1]] != turn_id):
        return False
    return True


def _find_turns_in_range(h, turn_id: int, start: int, stop: int) -> list[int]:
    """Return all indices `idx` in `[start, stop)` where `h[idx] == turn_id`, in ascending order."""
    if start >= stop:
        return []
    out: list[int] = []
    if isinstance(h, (list, tuple)):
        idx_fn = h.index
        pos = start
        try:
            while pos < stop:
                idx = idx_fn(turn_id, pos, stop)
                out.append(idx)
                pos = idx + 1
        except ValueError:
            pass
    else:
        for idx in range(start, stop):
            if h[idx] == turn_id:
                out.append(idx)
    return out


def _scan_all_turns(h, lh: int, turn_id: int, branch_min: int) -> tuple[int, list[int]]:
    """Return `(last_turn, branch_turns)` for `h[:lh]` where `branch_turns` holds all
    indices in `[max(0, branch_min), last_turn)` matching `turn_id` in ascending order."""
    bmin = branch_min if branch_min > 0 else 0
    turns_ge = _find_turns_in_range(h, turn_id, bmin, lh)
    if turns_ge:
        last = turns_ge.pop()
        return last, turns_ge
    head_end = lh if lh < bmin else bmin
    if head_end <= 0:
        return -1, []
    head_turns = _find_turns_in_range(h, turn_id, 0, head_end)
    if head_turns:
        return head_turns[-1], []
    return -1, []


def _apply_tail_append(
    h,
    cached_len: int,
    lh: int,
    turn_id: int,
    branch_min: int,
    last: int,
    branch_turns: list[int],
) -> tuple[int, list[int]]:
    """Incrementally update `(last, branch_turns)` for newly appended slice `h[cached_len:lh]`."""
    new_turns = _find_turns_in_range(h, turn_id, cached_len, lh)
    if not new_turns:
        return last, branch_turns
    bmin = branch_min if branch_min > 0 else 0
    promoted: list[int] = []
    if last >= bmin:
        promoted.append(last)
    for idx in new_turns[:-1]:
        if idx >= bmin:
            promoted.append(idx)
    new_branch = (branch_turns + promoted) if promoted else branch_turns
    return new_turns[-1], new_branch


def lookup_slot_turns(
    eng,
    b: int,
    h,
    turn_id: int,
    branch_min: int,
    _turn_cache: dict | None,
) -> tuple[int, list[int]]:
    """Return `(last_turn, branch_turns)` for `h = eng.slot_held[b]`, using caller-scoped
    `_turn_cache` and/or the engine's persistent self-validating `_slot_turn_cache`."""
    lh = len(h)
    if _turn_cache is not None:
        entry = _turn_cache.get(b)
        if entry is not None and entry[0] is h and entry[1] == lh:
            last = entry[2]
            if last < 0:
                return -1, []
            bt = entry[3]
            if bt is not None:
                return last, bt
            bmin = branch_min if branch_min > 0 else 0
            bt = _find_turns_in_range(h, turn_id, bmin, last)
            _turn_cache[b] = (h, lh, last, bt)
            return last, bt

    persist = eng.__dict__.get("_slot_turn_cache")
    if lh >= PERSIST_MIN_LEN:
        if persist is None:
            persist = eng.__dict__.setdefault("_slot_turn_cache", {})
        p_entry = persist.get(b)
        if p_entry is not None:
            h_ref, c_len, c_tid, c_bmin, c_last, c_bt, c_sig = p_entry
            if h_ref is h and c_tid == turn_id and c_bmin == branch_min:
                if lh == c_len and _sig_matches(h, c_len, turn_id, c_last, c_bt, c_sig):
                    if _turn_cache is not None:
                        _turn_cache[b] = (h, lh, c_last, None if c_last < 0 else c_bt)
                    return c_last, c_bt
                if lh > c_len and _sig_matches(h, c_len, turn_id, c_last, c_bt, c_sig):
                    last, bt = _apply_tail_append(h, c_len, lh, turn_id, branch_min, c_last, c_bt)
                    persist[b] = (h, lh, turn_id, branch_min, last, bt, _compute_tail_sig(h, lh))
                    if _turn_cache is not None:
                        _turn_cache[b] = (h, lh, last, None if last < 0 else bt)
                    return last, bt
        last, bt = _scan_all_turns(h, lh, turn_id, branch_min)
        persist[b] = (h, lh, turn_id, branch_min, last, bt, _compute_tail_sig(h, lh))
        if _turn_cache is not None:
            _turn_cache[b] = (h, lh, last, None if last < 0 else bt)
        return last, bt

    if persist is not None and b in persist:
        persist.pop(b, None)
    last, bt = _scan_all_turns(h, lh, turn_id, branch_min)
    if _turn_cache is not None:
        _turn_cache[b] = (h, lh, last, None if last < 0 else bt)
    return last, bt


def slot_agree_cached(eng, b: int, prompt, agreed: dict, _turn_cache: dict | None) -> int:
    """Exact `_slot_agree` accelerated by a single-`_coalesce()` reference LCP table when present."""
    if b in agreed:
        return agreed[b]
    if _turn_cache is not None:
        ref_state = _turn_cache.get(eng._TURN_CACHE_REF_KEY)
        if ref_state is not None:
            if len(ref_state) == 5:
                ref_prompt, ref_len, ref_slots, ref_prompts, ref_lcp_fn = ref_state
            else:
                ref_prompt, ref_len, ref_slots, ref_prompts = ref_state
                ref_lcp_fn = None
            if len(ref_prompt) == ref_len:
                p_rec = ref_prompts.get(id(prompt))
                if p_rec is None and ref_lcp_fn is not None:
                    p_rec = (prompt, ref_lcp_fn(prompt))
                if p_rec is not None and p_rec[0] is prompt:
                    d = p_rec[1]
                    h = eng.slot_held[b]
                    s_rec = ref_slots.get(b)
                    if s_rec is not None and s_rec[0] is h and s_rec[1] == len(h):
                        a = s_rec[2]
                    else:
                        a = eng._lcp_len(ref_prompt, h)
                        ref_slots[b] = (h, len(h), a)
                    if d != a:
                        val = a if a < d else d
                        agreed[b] = val
                        return val
                    if a > 0:
                        lim = min(len(h), len(prompt))
                        val = (
                            a
                            if (a >= lim or h[a] != prompt[a])
                            else eng._lcp_len_seq(h, prompt, lim, start=a)
                        )
                        agreed[b] = val
                        return val
    return eng._slot_agree(b, prompt, agreed)


def slot_prefix(eng, b: int, prompt, agreed: dict, _turn_cache: dict | None = None) -> int:
    """What of `prompt` slot `b`'s cache serves (caller holds `slot_cv`): the slot's whole held
    stream when `prompt` continues it, else its turn checkpoint at the last `<|im_start|>`, else
    an earlier unique message-boundary checkpoint (`>= BRANCH_BOUNDARY_MIN`)."""
    h = eng.slot_held[b]
    if not h:
        invalidate_slot_turn_cache(eng, b)
        return 0
    lh = len(h)
    lp = len(prompt)
    if lh < lp:
        if b in agreed:
            if agreed[b] == lh:
                return lh
        elif (
            h[-1] == prompt[lh - 1]
            and h[0] == prompt[0]
            and h[lh >> 1] == prompt[lh >> 1]
            and h[(lh * 3) >> 2] == prompt[(lh * 3) >> 2]
        ):
            if isinstance(h, list) and isinstance(prompt, list):
                if prompt[:lh] == h:
                    agreed[b] = lh
                    return lh
            elif eng._slot_agree_cached(b, prompt, agreed, _turn_cache) == lh:
                return lh
    last, branch_turns = lookup_slot_turns(
        eng, b, h, eng.TURN_ID, eng.BRANCH_BOUNDARY_MIN, _turn_cache,
    )
    if last < 0:
        return 0
    if not branch_turns:
        # O(1) empty-branch fast path: with zero earlier turn boundaries in [BRANCH_BOUNDARY_MIN, last),
        # `last` (iff 0 < last < len(prompt) and prompt[:last] == h[:last]) is the sole non-zero outcome.
        # Probe tail-interior positions before `last - 1` (often chat-template `\n` / `<|im_end|>`) so
        # shared-prefix prompts with distinct suffixes reject in O(1) without slicing or LCP scans.
        if not (0 < last < lp):
            return 0
        if b in agreed:
            return last if last <= agreed[b] else 0
        tail_probe = last - 4 if last >= 4 else 0
        if (
            h[tail_probe] == prompt[tail_probe]
            and h[(last * 7) >> 3] == prompt[(last * 7) >> 3]
            and h[(last * 3) >> 2] == prompt[(last * 3) >> 2]
            and h[last >> 1] == prompt[last >> 1]
            and h[last - 1] == prompt[last - 1]
            and h[0] == prompt[0]
        ):
            if isinstance(h, list) and isinstance(prompt, list):
                if prompt[:last] == h[:last]:
                    return last
            elif eng._slot_agree_cached(b, prompt, agreed, _turn_cache) >= last:
                return last
        return 0
    lo = eng._slot_agree_cached(b, prompt, agreed, _turn_cache)
    if 0 < last < lp and last <= lo:
        return last
    i = min(lo, lp - 1, last - 1)
    if i < eng.BRANCH_BOUNDARY_MIN:
        return 0
    pos = bisect.bisect_right(branch_turns, i) - 1
    if pos < 0:
        return 0
    i = branch_turns[pos]
    if not any(
        eng._slot_agree_cached(c, prompt, agreed, _turn_cache) < i
        for c in range(eng.batch)
        if c != b and eng.slot_held[c]
    ):
        return 0
    return i
