"""Opt-in sizing helpers for the shared-prefix tokenizer cache and `--shared-prefix-slots`.

Default behavior stays byte-identical when no environment override or `--shared-prefix-slots`
setting is provided.
"""
from __future__ import annotations

import array
import os
import re
import threading
import unicodedata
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


def _lcp_chars(a: str, b: str) -> int:
    """Longest common character prefix length via doubling 4 KiB slices + bisect.

    Mirrors `strata_tokenizer.common_prefix_len` to avoid importing `regex` at top-level in `server.py`.
    """
    if a is b:
        return len(a)
    n = min(len(a), len(b))
    lo, step = 0, 4096
    while lo < n:
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, min(step * 2, 1 << 20)
    else:
        return n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def _plain_spans_agree_until(a, b, limit: int) -> int:
    """First position below `limit` where two sorted disjoint `plain` span tuples differ, or `limit`.

    Mirrors `strata_tokenizer.plain_agree_until` to avoid importing `regex` at top-level in `server.py`.
    """
    if not a and not b:
        return limit
    ca = [(x, min(y, limit)) for x, y in a if x < limit and y > x]
    cb = [(x, min(y, limit)) for x, y in b if x < limit and y > x]
    for (xa, ya), (xb, yb) in zip(ca, cb):
        if (xa, ya) != (xb, yb):
            return min(xa, xb) if xa != xb else min(ya, yb)
    if len(ca) != len(cb):
        longer = ca if len(ca) > len(cb) else cb
        return longer[min(len(ca), len(cb))][0]
    return limit


def _is_safe_tok_split_boundary(prompt: str, pos: int, is_raw: bool) -> bool:
    """True when `pos` is a provable pre-tokenizer barrier so no regex piece or BPE merge crosses it."""
    if pos <= 0 or pos >= len(prompt):
        return False
    prev = prompt[pos - 1]
    nxt = prompt[pos]
    # 1) Universal newline barrier (for raw SentencePiece / Gemma 4, GEMMA4_PATTERN = r"[^\n]+|\n+" splits
    #    strictly on `\n` after replacing spaces with `▁`, so indented lines starting with space/tab are exact).
    if prev == "\n":
        if is_raw:
            return nxt not in ("\r", "\n") and not unicodedata.category(nxt).startswith("M")
        return (nxt not in ("\r", "\n", " ", "\t", "/")
                and not nxt.isspace()
                and not unicodedata.category(nxt).startswith("M"))
    if is_raw:
        return False
    # 2) Non-raw word-to-space-word barrier: "<alnum> <alpha>".
    if prev.isascii() and prev.isalnum() and nxt == " " and pos + 1 < len(prompt):
        n2 = prompt[pos + 1]
        if n2.isascii() and n2.isalpha():
            return True
    # 3) Non-raw digit-to-punctuation barrier (e.g. minified JSON): "<digit>[,}];:]".
    if prev.isascii() and prev.isdigit() and nxt in (",", "}", "]", ";", ":"):
        return True
    # 4) Non-raw letter-to-digit barrier: "<letter><digit>".
    if prev.isalpha() and not unicodedata.category(prev).startswith("M") and nxt.isascii() and nxt.isdigit():
        return True
    # 5) Non-raw letter-to-CJK-punctuation barrier (no apostrophe contractions).
    if prev.isalpha() and not unicodedata.category(prev).startswith("M") and nxt in ("，", "。", "！", "？", "；", "：", "、"):
        return True
    return False


def _find_tok_split_candidates(prompt: str, lo: int, hi: int, is_raw: bool, limit: int = 16) -> list[int]:
    """Candidate split positions in `(lo, hi]`, preferring `\\n\\n`, then `\\n`, then non-raw piece barriers."""
    if hi <= lo:
        return []
    out: list[int] = []
    seen: set[int] = set()
    p = hi
    while len(out) < limit and p > lo:
        idx = prompt.rfind("\n\n", lo, p)
        if idx < 0:
            break
        cand = idx + 2
        if cand <= hi and cand not in seen and _is_safe_tok_split_boundary(prompt, cand, is_raw):
            out.append(cand)
            seen.add(cand)
        p = idx
    p = hi
    while len(out) < limit and p > lo:
        idx = prompt.rfind("\n", lo, p)
        if idx < 0:
            break
        cand = idx + 1
        if cand <= hi and cand not in seen and _is_safe_tok_split_boundary(prompt, cand, is_raw):
            out.append(cand)
            seen.add(cand)
        p = idx
    if is_raw or len(out) >= limit:
        return out
    for pos in range(hi, lo, -1):
        if pos not in seen and _is_safe_tok_split_boundary(prompt, pos, is_raw):
            out.append(pos)
            seen.add(pos)
            if len(out) >= limit:
                break
    return out


def _safe_tok_decode(tok, ids: list[int]) -> str | None:
    """Decode `ids` rejecting split UTF-8 byte sequences (never returning a silent replacement char)."""
    try:
        return tok.decode(ids, errors="strict")
    except TypeError:
        try:
            s = tok.decode(ids)
        except Exception:
            return None
        return None if "\ufffd" in s else s
    except Exception:
        return None


def _tok_has_special_near(tok, prompt: str, lo: int, hi: int) -> bool:
    """True if any special token overlaps `prompt[lo:hi]`."""
    lo = max(0, lo)
    hi = min(len(prompt), hi)
    if lo >= hi:
        return False
    has_sp = getattr(tok, "has_special_in_range", None)
    if has_sp is not None:
        return has_sp(prompt, lo, hi)
    sp_re = getattr(tok, "_special_re", None)
    if sp_re is not None:
        return sp_re.search(prompt, lo, hi) is not None
    specials = getattr(tok, "special_tokens", None)
    if isinstance(specials, dict) and specials:
        sub = prompt[lo:hi]
        return any(s in sub for s in specials)
    specials_seq = getattr(tok, "SPECIALS", None) or getattr(tok, "control_tokens", None)
    if specials_seq:
        sub = prompt[lo:hi]
        return any(s in sub for s in specials_seq)
    sub = prompt[lo:hi]
    return ("<|" in sub) or ("|>" in sub) or ("<think>" in sub) or ("</think>" in sub)


def _decode_prefix_near(tok, ids: list[int], idx: int, lo_k: int, hi_k: int) -> tuple[int, str] | None:
    for delta in (0, -1, -2, -3, 1, 2, 3):
        k = idx + delta
        if lo_k <= k <= hi_k:
            d = _safe_tok_decode(tok, ids[:k])
            if d is not None:
                return k, d
    return None


def _find_generic_cut_index(tok, cached_str: str, cached_ids: list[int], prompt: str,
                            target_chars: int, max_k: int) -> tuple[int, str] | None:
    """Safeguarded interpolated search for exact token index `k` with `decode(cached_ids[:k]) == prompt[:target_chars]`."""
    if max_k < 1 or target_chars <= 0:
        return None
    lo_k, hi_k = 1, max_k
    lo_len, hi_len = 0, len(cached_str)
    mid = max(lo_k, min(hi_k, int(len(cached_ids) * target_chars / max(1, len(cached_str)))))
    visited: set[int] = set()
    for _ in range(20):
        if lo_k > hi_k:
            break
        if mid in visited:
            mid = (lo_k + hi_k) // 2
            if mid in visited:
                break
        res = _decode_prefix_near(tok, cached_ids, mid, lo_k, hi_k)
        if res is None:
            break
        k, d = res
        visited.add(mid)
        visited.add(k)
        dlen = len(d)
        if dlen == target_chars:
            return (k, d) if prompt.startswith(d) else None
        if dlen < target_chars:
            lo_k = k + 1
            lo_len = dlen
        else:
            hi_k = k - 1
            hi_len = dlen
        if lo_k > hi_k:
            break
        if hi_len > lo_len and lo_len < target_chars < hi_len:
            est = lo_k + int((hi_k - lo_k) * (target_chars - lo_len) / (hi_len - lo_len))
        else:
            est = (lo_k + hi_k) // 2
        mid = max(lo_k, min(hi_k, est))
    return None


class _SharedPrefixTokEntry:
    __slots__ = ("scope", "head_hash", "text", "plain", "ids", "text_bytes",
                 "cum_bytes", "utf8_bytes", "is_ascii", "offset_checked", "index_lock")

    def __init__(self, scope: tuple, head_hash: int, text: str, plain: tuple, ids: list[int], text_bytes: int):
        self.scope = scope
        self.head_hash = head_hash
        self.text = text
        self.plain = plain
        self.ids = ids
        self.text_bytes = text_bytes
        self.cum_bytes: array.array | None = None
        self.utf8_bytes: bytes | None = None
        self.is_ascii: bool = False
        self.offset_checked: bool = False
        self.index_lock = threading.Lock()
