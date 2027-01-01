"""Ultra-long prefill micro-wave staging and prefix-affinity admission helpers.

Extracted into `serve/server_parts/ul_wave.py` so `serve/server.py` stays compact and modular.
All helpers fail closed when `info["ul_wave"]` is absent/falsy or when no UL slot is staged.
Staged slot signatures live in dedicated `eng._ul_wave_slot_sigs` (never inside `slot_live`),
keeping `/slots` and `/v1/status` payloads strictly free of internal fields.
"""
from __future__ import annotations

import time

from serve.server_parts.engines import PRIORITY_FOREGROUND

UL_WAVE_SIG_OFFSETS = (0, 4096, 16384, 32768, 49152, 65536, 98304, 131072)
UL_WAVE_SIG_MIN_MATCH = 3
_UL_WAVE_SIG_UNSET = object()


def _cancel_is_set(rq) -> bool:
    is_set = getattr(rq, "is_set", None)
    return bool(is_set()) if callable(is_set) else False


def ul_wave_prefix_sig(prompt) -> tuple[tuple[int, ...], ...] | None:
    """Compact multi-offset prefix fingerprint for >=64K UL prompts (None on short or non-sequence inputs)."""
    if prompt is None or isinstance(prompt, (str, bytes, bytearray)):
        return None
    try:
        n = len(prompt)
    except TypeError:
        return None
    if n < 65536:
        return None
    try:
        return tuple(
            tuple(prompt[off:off + 8])
            for off in UL_WAVE_SIG_OFFSETS
            if n >= off + 8
        )
    except (TypeError, IndexError):
        return None


def ul_wave_sig_match_depth(sig_a, sig_b) -> int:
    """Number of contiguous matching prefix checkpoints from offset 0."""
    if not sig_a or not sig_b:
        return 0
    lim = min(len(sig_a), len(sig_b))
    depth = 0
    while depth < lim and sig_a[depth] == sig_b[depth]:
        depth += 1
    return depth


def ul_wave_entry_sig(entry):
    """Return cached UL prefix signature for a wait_lens entry (computing at most once per cancel)."""
    prompt = entry[3] if len(entry) > 3 else None
    if prompt is None:
        return None
    rq = entry[4] if len(entry) > 4 else None
    if rq is not None:
        cached = getattr(rq, "_strata_ul_wave_sig", _UL_WAVE_SIG_UNSET)
        if cached is not _UL_WAVE_SIG_UNSET:
            return cached
    sig = ul_wave_prefix_sig(prompt)
    if rq is not None:
        try:
            rq._strata_ul_wave_sig = sig
        except AttributeError:
            pass
    return sig


def clear_ul_wave_sig_cache(cancel) -> None:
    """Clear cached UL prefix signature from `cancel` so nothing lingers across turns."""
    if cancel is None or not hasattr(cancel, "_strata_ul_wave_sig"):
        return
    try:
        delattr(cancel, "_strata_ul_wave_sig")
    except AttributeError:
        try:
            cancel._strata_ul_wave_sig = _UL_WAVE_SIG_UNSET
        except AttributeError:
            pass


def ul_wave_set_slot_sig_locked(eng, slot: int, sig) -> None:
    """Store staged UL wave prefix signature for `slot` in dedicated internal table (caller holds slot_cv)."""
    sigs = eng.__dict__.setdefault("_ul_wave_slot_sigs", {})
    if sig is None:
        sigs.pop(slot, None)
    else:
        sigs[slot] = sig


def ul_wave_clear_slot_sig_locked(eng, slot: int) -> bool:
    """Clear staged UL wave prefix signature for `slot`; returns True if one was present (caller holds slot_cv)."""
    sigs = eng.__dict__.get("_ul_wave_slot_sigs")
    if not sigs:
        return False
    return sigs.pop(slot, None) is not None


def ul_wave_clear_all_slot_sigs_locked(eng) -> None:
    """Clear all staged UL wave prefix signatures on engine start/restart."""
    sigs = eng.__dict__.get("_ul_wave_slot_sigs")
    if sigs:
        sigs.clear()


def ul_wave_staged_sigs_locked(eng) -> tuple:
    """Return all distinct active staged UL micro-wave prefix signatures (caller holds slot_cv)."""
    if not bool((getattr(eng, "info", None) or {}).get("ul_wave")):
        return ()
    slot_live = eng.__dict__.get("slot_live")
    slot_busy = getattr(eng, "slot_busy", ())
    slot_sigs = eng.__dict__.get("_ul_wave_slot_sigs")
    if not slot_live or not slot_busy or not slot_sigs:
        return ()
    releasing = getattr(eng, "slot_releasing", ())
    out = []
    seen = set()
    for b, lv in enumerate(slot_live):
        if (
            b < len(slot_busy)
            and slot_busy[b]
            and b not in releasing
            and isinstance(lv, dict)
            and lv.get("state") == "reading"
            and lv.get("first_token") is None
        ):
            sig = slot_sigs.get(b)
            if sig and sig not in seen:
                seen.add(sig)
                out.append(sig)
    return tuple(out)


def ul_wave_staged_sig_locked(eng):
    """Return the first active staged UL micro-wave prefix signature, or None (caller holds slot_cv)."""
    sigs = ul_wave_staged_sigs_locked(eng)
    return sigs[0] if sigs else None


def ul_wave_admit_next_locked(eng, entry_priority_fn, admit_short_first: int, admit_max_wait_s: float):
    """Select next admission entry from `eng.wait_lens` (caller holds slot_cv)."""
    now = time.monotonic()
    ordered = [
        e for e in eng.wait_lens
        if len(e) > 2 and e[2] and not (len(e) > 4 and _cancel_is_set(e[4]))
    ]
    if not ordered:
        return None
    staged_sigs = ul_wave_staged_sigs_locked(eng)
    if not staged_sigs:
        return min(ordered, key=lambda e: (
            0 if entry_priority_fn(e) == PRIORITY_FOREGROUND else 1,
            0 if (admit_max_wait_s > 0 and now - e[1] >= admit_max_wait_s) else 1,
            0 if e[0] <= admit_short_first else 1,
            e[0] if e[0] <= admit_short_first else 0,
            e[1],
        ))
    short_thresh = admit_short_first if admit_short_first > 0 else 8192

    def _key(e):
        prio = 0 if entry_priority_fn(e) == PRIORITY_FOREGROUND else 1
        aged = 0 if (admit_max_wait_s > 0 and now - e[1] >= admit_max_wait_s) else 1
        is_short = 0 if e[0] <= short_thresh else 1
        short_len = e[0] if is_short == 0 else 0
        aff = 0
        if prio == 0 and is_short == 1:
            w_sig = ul_wave_entry_sig(e)
            if w_sig is not None:
                depth = max(ul_wave_sig_match_depth(s, w_sig) for s in staged_sigs)
                if depth >= UL_WAVE_SIG_MIN_MATCH:
                    aff = depth
        return (prio, aged, is_short, short_len, -aff, e[1])

    return min(ordered, key=_key)


def ul_wave_should_skip_co_wait_locked(eng, slot: int) -> bool:
    """True when another non-releasing batch slot is currently staged (reading with first_token=None)."""
    slot_live = eng.__dict__.get("slot_live")
    if slot_live is None:
        return False
    releasing = getattr(eng, "slot_releasing", ())
    for b, lv in enumerate(slot_live):
        if (
            b != slot
            and b < len(eng.slot_busy)
            and eng.slot_busy[b]
            and b not in releasing
            and isinstance(lv, dict)
            and lv.get("state") == "reading"
            and lv.get("first_token") is None
        ):
            return True
    return False


def ul_wave_decide_stage_locked(eng, slot: int, cancel, my_ul_sig, entry_priority_fn) -> bool:
    """Decide whether to emit `ul_wave=1` (caller holds slot_cv); enforces pure same-prefix flush."""
    cap = eng._effective_max_active_decode()
    active_decode = eng.__dict__.setdefault("active_decode_slots", set())
    free_slots = eng._free_batch_slots_locked()
    releasing = getattr(eng, "slot_releasing", ())
    slot_sigs = eng.__dict__.get("_ul_wave_slot_sigs")
    staged_same_sig = 0
    if my_ul_sig is not None and slot_sigs:
        slot_live = eng.__dict__.get("slot_live")
        if slot_live is not None:
            for b, lv in enumerate(slot_live):
                if (
                    b != slot
                    and b < len(eng.slot_busy)
                    and eng.slot_busy[b]
                    and b not in releasing
                    and isinstance(lv, dict)
                    and lv.get("state") == "reading"
                    and lv.get("first_token") is None
                    and ul_wave_sig_match_depth(slot_sigs.get(b), my_ul_sig) >= UL_WAVE_SIG_MIN_MATCH
                ):
                    staged_same_sig += 1
    ul_fg_waiters = 0
    ul_fg_waiters_same_sig = 0
    short_fg_waiters = 0
    if free_slots >= 1 and len(active_decode) < cap:
        for e in eng.wait_lens:
            rq = e[4] if len(e) > 4 else None
            if rq is None or rq is cancel or _cancel_is_set(rq):
                continue
            if entry_priority_fn(e) != PRIORITY_FOREGROUND:
                continue
            if getattr(rq, "_strata_preslot", None) is not None:
                continue
            w_unread = int(e[0]) if len(e) > 0 and e[0] is not None else 0
            w_prompt = e[3] if len(e) > 3 else None
            w_plen = len(w_prompt) if isinstance(w_prompt, (list, tuple)) and w_prompt else w_unread
            if w_unread < 8192 or w_plen < 8192:
                short_fg_waiters += 1
                break
            if w_plen >= 65536 and w_unread >= 32768:
                ul_fg_waiters += 1
                if my_ul_sig is not None and ul_wave_sig_match_depth(ul_wave_entry_sig(e), my_ul_sig) >= UL_WAVE_SIG_MIN_MATCH:
                    ul_fg_waiters_same_sig += 1
    return ul_fg_waiters >= 1 and short_fg_waiters == 0 and (staged_same_sig == 0 or ul_fg_waiters_same_sig >= 1)
