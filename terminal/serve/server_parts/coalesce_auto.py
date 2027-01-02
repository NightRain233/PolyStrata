"""Server-side auto-coalesce & shared-prefix pre-index INFO gating helpers.

Extracted into `serve/server_parts/coalesce_auto.py` so `serve/server.py` stays compact and modular.
All helpers honor explicit environment overrides over engine INFO capability flags and fail closed
when `eng` is None or when any sub-engine in a MultiEngine/SplitEngine does not advertise the key.
"""
from __future__ import annotations

from serve.server_parts.engines import PRIORITY_BACKGROUND, PRIORITY_FOREGROUND
from serve.server_parts.muse_glimmer import coalesce_shared_prefix_allowed

RESTART_FRESH_COALESCE_INFO_KEYS = frozenset((
    "coalesce_shared_prefix_bco_auto",
    "coalesce_wait_wake_auto",
    "coalesce_wait_ms_auto",
    "coalesce_wave_stabilize_auto",
    "shared_prefix_preindex_auto",
))

_TRUTHY_WORDS = frozenset(("1", "true", "on", "yes"))
_MAX_AUTO_COALESCE_WAIT_MS = 5000
_BCO_AUTO_SHARED_PREFIX_SUFFIX_CAP = 36864


def coalesce_shared_prefix_bco_auto(info: dict) -> bool:
    """True when the engine explicitly advertises `coalesce_shared_prefix_bco_auto=1`
    alongside `bco_cold_prefix_split=1` and radix/shared-prefix caching
    (strictly hardware-verified tiers such as `sm89-24g-linux-resident`)."""
    if info.get("coalesce_shared_prefix_bco_auto") not in (1, "1", True):
        return False
    if info.get("bco_cold_prefix_split") not in (1, "1", True):
        return False
    return int(info.get("shared_prefix_mib") or 0) > 0 or info.get("radix_prefix") == 1


def coalesce_shared_prefix_mode(eng, info: dict, raw_env: str | None) -> tuple[bool, bool]:
    """Resolve shared-prefix coalescing `(enabled, bco_auto_only)`:
    - Explicit env, engine `coalesce_shared_prefix_auto=1`, or Muse Glimmer BCO split -> `(True, False)`
    - Explicit env falsy -> `(False, False)`
    - Engine `coalesce_shared_prefix_bco_auto=1` + `bco_cold_prefix_split=1` -> `(True, True)`
      (shared-only tokenizing wait so 0%-shared bursts like 4x8K_unsh never stall or force unshared BCO).
    """
    if coalesce_shared_prefix_allowed(eng, info, raw_env):
        return True, False
    if raw_env is not None and raw_env.strip() != "":
        return False, False
    if coalesce_shared_prefix_bco_auto(info):
        return True, True
    return False, False


def coalesce_shared_prefix_tokens_limit(
    info: dict,
    raw_env: str | None,
    base_limit: int,
    bco_auto_only: bool,
    *,
    decode_cap: int = 0,
    has_active_decode: bool = False,
) -> int:
    """Effective shared-prefix suffix token budget. Honors explicit `STRATA_COALESCE_TOKENS` and
    `COALESCE_DECODE_CAP`; under `bco_auto_only`, lifts the shared-prefix suffix cap up to
    `min(36864, ctx)` so an 8x32K (28.6K shared + 4.2K suffix) burst coalesces in one BCO split wave
    while unshared followers stay bounded by `base_limit`."""
    if (raw_env is not None and raw_env.strip() != "") or not bco_auto_only:
        return base_limit
    try:
        ctx = int(info.get("ctx") or 0)
    except (TypeError, ValueError):
        ctx = 0
    cap = min(_BCO_AUTO_SHARED_PREFIX_SUFFIX_CAP, ctx) if ctx > 0 else _BCO_AUTO_SHARED_PREFIX_SUFFIX_CAP
    lim = max(base_limit, cap)
    if decode_cap > 0 and has_active_decode:
        lim = min(lim, decode_cap)
    return lim


def coalesce_tok_wait_budgets(
    *,
    solo_wait: bool,
    warm_tok_wait: bool,
    bco_sp_only: bool,
    co_tok_lim: int,
    warm_unread: bool,
    lead_len: int,
    lead_eff: int,
    lead_nonshared_radix_branch: bool,
    max_nonshared_radix: int,
) -> tuple[int | None, bool]:
    """Return `(non_shared_budget, strict_tok_budget)` for `_coalesce()`'s tokenizing wait loop.
    Under `bco_sp_only` (without `solo_wait` or `warm_tok_wait`), forces `(0, True)` so 0%-shared
    bursts never stall waiting on unrelated tokenizing peers."""
    if solo_wait:
        return max(0, co_tok_lim - (lead_eff if warm_unread else lead_len)), False
    if warm_tok_wait:
        budget = 0 if lead_nonshared_radix_branch else min(max(0, co_tok_lim - lead_eff), max_nonshared_radix)
        return budget, True
    if bco_sp_only:
        return 0, True
    return None, False


def coalesce_has_matching_prefix_sig_tokenizing_locked(
    eng,
    exclude_token,
    lead_prefix_sig,
    *,
    lead_priority=None,
) -> bool:
    """True iff an active, priority-compatible tokenizing peer advertises an exact non-None
    `prefix_sig == lead_prefix_sig`. Strictly ignores `(prefix_sig=None, est_tokens=None)` HTTP
    pre-render peers so cold 0%-shared bursts never stall waiting on unrelated siblings."""
    if lead_prefix_sig is None:
        return False
    tokens = eng.__dict__.get("_tokenizing_tokens")
    if not isinstance(tokens, dict) or not tokens:
        return False
    for tok, meta in tokens.items():
        if tok is exclude_token:
            continue
        if callable(getattr(tok, "is_set", None)) and tok.is_set():
            continue
        if lead_priority is not None:
            tp = eng._request_priority(tok)
            if (lead_priority == PRIORITY_BACKGROUND and tp == PRIORITY_FOREGROUND) or (
                lead_priority == PRIORITY_FOREGROUND and tp == PRIORITY_BACKGROUND
            ):
                continue
        sig = meta[0] if isinstance(meta, tuple) and len(meta) == 2 else None
        if sig is not None and sig == lead_prefix_sig:
            return True
    return False


def coalesce_should_wait_tokenizing_locked(
    eng,
    exclude_token,
    lead_prefix_sig,
    *,
    bco_sp_only: bool,
    solo_wait: bool,
    warm_tok_wait: bool,
    allow_shared_prefix: bool,
    non_shared_budget: int | None,
    strict_budget: bool,
    lead_priority=None,
) -> bool:
    """Tokenizing-peer wait predicate for `_coalesce()`. Under `bco_sp_only` without `solo_wait` or
    `warm_tok_wait`, waits ONLY on peers with a matching non-None `prefix_sig` (ignoring HTTP
    pre-render `(None, None)` peers)."""
    if bco_sp_only and not solo_wait and not warm_tok_wait:
        if not allow_shared_prefix:
            return False
        return coalesce_has_matching_prefix_sig_tokenizing_locked(
            eng, exclude_token, lead_prefix_sig, lead_priority=lead_priority,
        )
    return eng._tokenizing_should_wait_locked(
        exclude_token,
        lead_prefix_sig,
        allow_shared_prefix=allow_shared_prefix,
        non_shared_budget=non_shared_budget,
        strict_budget=strict_budget,
        lead_priority=lead_priority,
    )


def coalesce_solo_tok_inflight(
    eng,
    cancel,
    prompt,
    *,
    co_wait_on: bool,
    bco_sp_only: bool,
    warm_unread_on: bool,
    co_tok_lim: int,
    min_shared_lcp: int,
    max_nonshared_radix: int,
    my_cvec,
    my_priority,
) -> int:
    """Determine `tok_inflight` under `slot_cv` for `generate_batched()`'s `alone` fast-path gate."""
    if co_wait_on:
        return eng._tokenizing_active_locked(lead_priority=my_priority)
    warm_hint = warm_unread_on and eng._has_warm_prefix_hint_locked(prompt, cvec=my_cvec)
    if bco_sp_only and not warm_hint:
        if len(prompt) < min_shared_lcp:
            return 0
        return 1 if coalesce_has_matching_prefix_sig_tokenizing_locked(
            eng,
            cancel,
            getattr(cancel, "_strata_prefix_sig", None),
            lead_priority=my_priority,
        ) else 0
    if not warm_hint:
        return 0
    non_shared_budget = (
        min(co_tok_lim, max_nonshared_radix)
        if len(prompt) <= max_nonshared_radix
        else 0
    )
    return 1 if eng._tokenizing_should_wait_locked(
        cancel,
        getattr(cancel, "_strata_prefix_sig", None),
        allow_shared_prefix=(len(prompt) >= min_shared_lcp),
        non_shared_budget=non_shared_budget,
        strict_budget=True,
        lead_priority=my_priority,
    ) else 0


def _engine_info_targets(eng) -> list:
    """Return concrete engine objects carrying `.info` for StrataEngine, MultiEngine, or SplitEngine."""
    if eng is None:
        return []
    raw_engines = getattr(eng, "engines", None)
    if isinstance(raw_engines, (list, tuple)) and raw_engines:
        return list(raw_engines)
    dec = getattr(eng, "decode", None)
    if dec is not None and not callable(dec):
        return [dec]
    return [eng]


def _all_targets_flag(eng, key: str) -> bool:
    """True iff `eng` resolves to >= 1 non-None target and every target advertises `key` truthy."""
    targets = _engine_info_targets(eng)
    if not targets:
        return False
    for t in targets:
        if t is None:
            return False
        info = getattr(t, "info", None) or {}
        if info.get(key) not in (1, "1", True):
            return False
    return True


def coalesce_wait_wake_allowed(eng, raw_env: str | None) -> bool:
    """Resolve STRATA_COALESCE_WAIT_WAKE: explicit env > engine INFO `coalesce_wait_wake_auto=1`."""
    if raw_env is not None and raw_env.strip() != "":
        return raw_env.strip().lower() in _TRUTHY_WORDS
    return _all_targets_flag(eng, "coalesce_wait_wake_auto")


def coalesce_wave_stabilize_allowed(eng, raw_env: str | None) -> bool:
    """Resolve STRATA_COALESCE_WAVE_STABILIZE: explicit env > engine INFO `coalesce_wave_stabilize_auto=1`."""
    if raw_env is not None and raw_env.strip() != "":
        return raw_env.strip().lower() in _TRUTHY_WORDS
    return _all_targets_flag(eng, "coalesce_wave_stabilize_auto")


def coalesce_wait_ms_effective(
    eng, raw_env: str | None, default_ms: int, bco_multi_wave_auto: bool
) -> int:
    """Resolve effective coalescing wait window (ms):
    explicit STRATA_COALESCE_WAIT_MS > 50 (when bco_multi_wave_auto) > engine INFO `coalesce_wait_ms_auto` > default_ms.
    """
    if raw_env is not None and raw_env.strip() != "":
        try:
            return max(0, int(raw_env.strip()))
        except ValueError:
            return default_ms
    if bco_multi_wave_auto:
        return 50
    targets = _engine_info_targets(eng)
    if targets:
        vals: list[int] = []
        for t in targets:
            if t is None:
                return default_ms
            if hasattr(t, "batch") and (getattr(t, "batch", 0) or 0) <= 1:
                return default_ms
            info = getattr(t, "info", None) or {}
            if info.get("co_read") != 1:
                return default_ms
            raw_auto = info.get("coalesce_wait_ms_auto")
            if raw_auto is None or isinstance(raw_auto, bool):
                return default_ms
            try:
                v = int(str(raw_auto).strip())
            except (TypeError, ValueError):
                return default_ms
            if v <= 0:
                return default_ms
            vals.append(min(v, _MAX_AUTO_COALESCE_WAIT_MS))
        if vals:
            return max(default_ms, min(vals))
    return default_ms


def shared_prefix_preindex_allowed(eng, raw_env: str | None) -> bool:
    """Resolve STRATA_SHARED_PREFIX_PREINDEX: explicit env > engine INFO `shared_prefix_preindex_auto=1`."""
    if raw_env is not None and raw_env.strip() != "":
        return raw_env.strip().lower() in _TRUTHY_WORDS
    return _all_targets_flag(eng, "shared_prefix_preindex_auto")
