"""Server-side auto-coalesce & shared-prefix pre-index INFO gating helpers.

Extracted into `serve/server_parts/coalesce_auto.py` so `serve/server.py` stays compact and modular.
All helpers honor explicit environment overrides over engine INFO capability flags and fail closed
when `eng` is None or when any sub-engine in a MultiEngine/SplitEngine does not advertise the key.
"""
from __future__ import annotations

RESTART_FRESH_COALESCE_INFO_KEYS = frozenset((
    "coalesce_wait_wake_auto",
    "coalesce_wait_ms_auto",
    "shared_prefix_preindex_auto",
))

_TRUTHY_WORDS = frozenset(("1", "true", "on", "yes"))
_MAX_AUTO_COALESCE_WAIT_MS = 5000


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
