"""Opt-in sizing helpers for the shared-prefix tokenizer cache and `--shared-prefix-slots`.

Default behavior stays byte-identical when no environment override or `--shared-prefix-slots`
setting is provided.
"""
from __future__ import annotations

import os
import re
from collections.abc import Mapping

_STRICT_INT_RE = re.compile(r"[+-]?[0-9]+")

PREFIX_TOK_CACHE_MAX_ENTRIES_MIN = 1
PREFIX_TOK_CACHE_MAX_ENTRIES_MAX = 256
PREFIX_TOK_CACHE_MAX_MIB_MIN = 1
PREFIX_TOK_CACHE_MAX_MIB_MAX = 1024
PREFIX_TOK_CACHE_MAX_SIBLINGS_MIN = 1
PREFIX_TOK_CACHE_MAX_SIBLINGS_MAX = 128

SHARED_PREFIX_SLOTS_MIN = 1
SHARED_PREFIX_SLOTS_MAX = 256


def _parse_pos_int_env(name: str, lo: int, hi: int, environ: Mapping[str, str]) -> int | None:
    raw = environ.get(name)
    if raw is None:
        return None
    s = raw.strip()
    if not s or not _STRICT_INT_RE.fullmatch(s):
        return None
    try:
        val = int(s)
    except ValueError:
        return None
    if val <= 0:
        return None
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def resolve_prefix_tok_cache_limits(
    default_entries: int,
    default_bytes: int,
    default_siblings: int,
) -> tuple[int, int, int]:
    """Resolve effective `(max_entries, max_bytes, max_siblings)` for `_PREFIX_TOK_CACHE`.

    Optional environment overrides (strict positive integer; unset, empty, non-integer, or `<= 0`
    falls back cleanly to the corresponding `default_*` argument):
      - `STRATA_PREFIX_TOK_CACHE_MAX_ENTRIES`: clamped to `[1, 256]`
      - `STRATA_PREFIX_TOK_CACHE_MAX_MIB`: MiB clamped to `[1, 1024]`, returned in bytes
      - `STRATA_PREFIX_TOK_CACHE_MAX_SIBLINGS`: clamped to `[1, 128]`
    """
    env = os.environ
    entries = _parse_pos_int_env(
        "STRATA_PREFIX_TOK_CACHE_MAX_ENTRIES",
        PREFIX_TOK_CACHE_MAX_ENTRIES_MIN,
        PREFIX_TOK_CACHE_MAX_ENTRIES_MAX,
        env,
    )
    mib = _parse_pos_int_env(
        "STRATA_PREFIX_TOK_CACHE_MAX_MIB",
        PREFIX_TOK_CACHE_MAX_MIB_MIN,
        PREFIX_TOK_CACHE_MAX_MIB_MAX,
        env,
    )
    siblings = _parse_pos_int_env(
        "STRATA_PREFIX_TOK_CACHE_MAX_SIBLINGS",
        PREFIX_TOK_CACHE_MAX_SIBLINGS_MIN,
        PREFIX_TOK_CACHE_MAX_SIBLINGS_MAX,
        env,
    )
    return (
        default_entries if entries is None else entries,
        default_bytes if mib is None else mib * 1024 * 1024,
        default_siblings if siblings is None else siblings,
    )


def _last_flag_value(tokens: list[str], flag: str) -> tuple[bool, str | None]:
    found = False
    val: str | None = None
    prefix = flag + "="
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == flag:
            found = True
            if i + 1 < len(tokens):
                val = str(tokens[i + 1])
                i += 2
            else:
                val = None
                i += 1
            continue
        if isinstance(tok, str) and tok.startswith(prefix):
            found = True
            val = tok[len(prefix):]
        i += 1
    return found, val


def resolve_engine_bin_path(exe: str | None, cfg: dict) -> str | None:
    """Resolve `exe` (or `cfg["exe"]`) against `cfg["cwd"]` when relative."""
    raw = exe or cfg.get("exe")
    if not raw or not isinstance(raw, (str, os.PathLike)):
        return None
    path = os.fspath(raw)
    if not path:
        return None
    if not os.path.isabs(path):
        cwd = cfg.get("cwd")
        if isinstance(cwd, (str, os.PathLike)) and os.fspath(cwd):
            return os.path.join(os.fspath(cwd), path)
    return path


def effective_shared_prefix_slots(cfg: dict, args: list[str] | None = None) -> int | None:
    """Resolved `--shared-prefix-slots` cap from top-level config key or engine args (`None` = engine default)."""
    if "shared_prefix_slots" in cfg and cfg["shared_prefix_slots"] is not None:
        raw = cfg["shared_prefix_slots"]
        if isinstance(raw, bool) or not isinstance(raw, int) or not (SHARED_PREFIX_SLOTS_MIN <= raw <= SHARED_PREFIX_SLOTS_MAX):
            raise ValueError(
                f'"shared_prefix_slots" must be a whole number in {SHARED_PREFIX_SLOTS_MIN}..{SHARED_PREFIX_SLOTS_MAX}, not {raw!r}'
            )
        return raw
    if args is not None:
        tokens = list(args)
    else:
        tokens = list(cfg.get("args") or [])
        ua = cfg.get("user_args")
        if isinstance(ua, list):
            tokens += ua
    found, raw_arg = _last_flag_value(tokens, "--shared-prefix-slots")
    if found:
        if raw_arg is None:
            raise ValueError(
                f'"--shared-prefix-slots" requires a whole number in {SHARED_PREFIX_SLOTS_MIN}..{SHARED_PREFIX_SLOTS_MAX}'
            )
        if not raw_arg or not _STRICT_INT_RE.fullmatch(raw_arg):
            raise ValueError(
                f'"--shared-prefix-slots" must be a whole number in {SHARED_PREFIX_SLOTS_MIN}..{SHARED_PREFIX_SLOTS_MAX}, not {raw_arg!r}'
            )
        try:
            val = int(raw_arg)
        except ValueError:
            raise ValueError(
                f'"--shared-prefix-slots" must be a whole number in {SHARED_PREFIX_SLOTS_MIN}..{SHARED_PREFIX_SLOTS_MAX}, not {raw_arg!r}'
            ) from None
        if not (SHARED_PREFIX_SLOTS_MIN <= val <= SHARED_PREFIX_SLOTS_MAX):
            raise ValueError(
                f'"--shared-prefix-slots" must be a whole number in {SHARED_PREFIX_SLOTS_MIN}..{SHARED_PREFIX_SLOTS_MAX}, not {raw_arg!r}'
            )
        return val
    return None
