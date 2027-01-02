"""Opt-in sizing helpers for the shared-prefix tokenizer cache and `--shared-prefix-slots`.

Default behavior stays byte-identical when no environment override or `--shared-prefix-slots`
setting is provided.
"""
from __future__ import annotations

import array
import contextlib
import inspect
import itertools
import os
import re
import threading
import unicodedata
from collections.abc import Mapping
from operator import itemgetter

_STRICT_INT_RE = re.compile(r"[+-]?[0-9]+")

PREFIX_TOK_CACHE_MAX_ENTRIES_MIN = 1
PREFIX_TOK_CACHE_MAX_ENTRIES_MAX = 256
PREFIX_TOK_CACHE_MAX_MIB_MIN = 1
PREFIX_TOK_CACHE_MAX_MIB_MAX = 1024
PREFIX_TOK_CACHE_MAX_SIBLINGS_MIN = 1
PREFIX_TOK_CACHE_MAX_SIBLINGS_MAX = 128

SHARED_PREFIX_SLOTS_MIN = 1
SHARED_PREFIX_SLOTS_MAX = 256

LONG_TOK_SERIALIZE_MIN_CHARS = 16384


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


def _should_skip_sibling_put_impl(
    hit_meta: tuple[int, int, bool] | None,
    prompt_len: int,
    text_bytes: int,
    cache_bytes: int,
    same_head_count: int,
    max_bytes: int,
    max_siblings: int,
    grow_chars: int,
    good_tail_chars: int,
) -> bool:
    if hit_meta is None:
        return False
    reused_chars, base_len, base_indexed = hit_meta
    if not (base_indexed and reused_chars * 4 >= prompt_len * 3):
        return False
    if prompt_len <= base_len + 16384 and cache_bytes + text_bytes > max_bytes:
        return True
    if (prompt_len <= base_len + grow_chars
            and (prompt_len - reused_chars) <= good_tail_chars
            and same_head_count >= max_siblings):
        return True
    return False


def _shared_prefix_tok_cache_enabled() -> bool:
    """STRATA_SHARED_PREFIX_TOK_CACHE toggle (default on; 0/false/off/no disables)."""
    raw = os.environ.get("STRATA_SHARED_PREFIX_TOK_CACHE")
    if raw is None or raw.strip() == "":
        return True
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _shared_prefix_lockfree_hit_enabled() -> bool:
    """STRATA_SHARED_PREFIX_LOCKFREE_HIT toggle (default on; 0/false/off/no disables)."""
    raw = os.environ.get("STRATA_SHARED_PREFIX_LOCKFREE_HIT")
    if raw is None or raw.strip() == "":
        return True
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _ensure_entry_byte_index_impl(
    tok, entry: _SharedPrefixTokEntry, cancel=None, *, client_gone_exc=None
) -> tuple[array.array | None, bytes | None, bool]:
    """Lazily build exact cumulative UTF-8 byte offsets once per reused cached entry (never holds `_prompt_cache_lock`)."""
    lock = entry.index_lock
    if cancel is not None:
        if cancel.is_set():
            raise (client_gone_exc() if client_gone_exc is not None else InterruptedError("cancelled"))
        while not lock.acquire(timeout=0.05):
            if cancel.is_set():
                raise (client_gone_exc() if client_gone_exc is not None else InterruptedError("cancelled"))
    else:
        lock.acquire()
    try:
        if cancel is not None and cancel.is_set():
            raise (client_gone_exc() if client_gone_exc is not None else InterruptedError("cancelled"))
        if entry.offset_checked:
            return entry.cum_bytes, entry.utf8_bytes, entry.is_ascii
        tb = getattr(tok, "token_bytes", None)
        cum_bytes = None
        utf8_bytes = None
        is_ascii = False
        if callable(tb):
            try:
                pieces = [tb(i) for i in entry.ids]
                full_bytes = b"".join(pieces)
                raw_utf8 = entry.text.encode("utf-8")
                if full_bytes == raw_utf8 and len(raw_utf8) < (1 << 32):
                    cum_bytes = array.array("I", itertools.accumulate(map(len, pieces), initial=0))
                    is_ascii = (len(raw_utf8) == len(entry.text))
                    utf8_bytes = None if is_ascii else raw_utf8
            except Exception:
                cum_bytes = None
                utf8_bytes = None
                is_ascii = False
        entry.utf8_bytes = utf8_bytes
        entry.is_ascii = is_ascii
        entry.cum_bytes = cum_bytes
        entry.offset_checked = True
        return cum_bytes, utf8_bytes, is_ascii
    finally:
        lock.release()


def _sp_candidate_state_locked(cache, scope, head_hash: int) -> int:
    """Return candidate state for `(scope, head_hash)`: 0=none, 1=unindexed only, 2=at least one indexed."""
    state = 0
    for e in cache.values():
        if getattr(e, "scope", None) == scope and getattr(e, "head_hash", None) == head_hash:
            if getattr(e, "cum_bytes", None) is not None:
                return 2
            state = 1
    return state


@contextlib.contextmanager
def acquire_long_tok_lock(
    lock,
    n_chars: int,
    cancel=None,
    *,
    min_chars: int = LONG_TOK_SERIALIZE_MIN_CHARS,
    poll_s: float = 0.05,
    client_gone_exc=None,
    before_acquire=None,
):
    """Serialize long Python BPE tokenizations (`n_chars >= min_chars`) to prevent GIL convoying.

    Short segments (`n_chars < min_chars`) or `lock is None` bypass locking completely without invoking
    `before_acquire`.
    """
    if lock is None or n_chars < min_chars:
        yield
        return
    if before_acquire is not None:
        before_acquire()
    if cancel is not None and cancel.is_set():
        raise (client_gone_exc() if client_gone_exc is not None else InterruptedError("cancelled"))
    if not lock.acquire(blocking=False):
        if cancel is None:
            lock.acquire()
        else:
            while not lock.acquire(timeout=poll_s):
                if cancel.is_set():
                    raise (client_gone_exc() if client_gone_exc is not None else InterruptedError("cancelled"))
    try:
        if cancel is not None and cancel.is_set():
            raise (client_gone_exc() if client_gone_exc is not None else InterruptedError("cancelled"))
        yield
    finally:
        lock.release()


def _prompts_encode_supports_guard(prompts, enc_fn) -> bool:
    """True when `enc_fn` (`prompts.encode`) accepts the `encode_guard` keyword argument.

    O(1) fast path on unpatched `PromptEncoder.encode`; falls back to signature inspection only when
    `prompts` declares `_supports_encode_guard = True` but `.encode` was overridden or monkeypatched.
    """
    if getattr(enc_fn, "_supports_encode_guard", None) is True:
        return True
    if getattr(prompts, "_supports_encode_guard", None) is not True:
        return False
    target = getattr(enc_fn, "side_effect", None)
    if not callable(target):
        target = getattr(enc_fn, "_mock_wraps", None)
    probe = target if callable(target) else enc_fn
    if getattr(probe, "_supports_encode_guard", None) is True:
        return True
    try:
        sig = inspect.signature(probe)
    except (TypeError, ValueError):
        return False
    return "encode_guard" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


_FROZEN_TRUE = (bool, True)
_FROZEN_FALSE = (bool, False)
_FROZEN_EMPTY_DICT = ("dict", ())
_FROZEN_EMPTY_LIST = ("list", ())
_FROZEN_EMPTY_TUPLE = ("tuple", ())
_ITEM0 = itemgetter(0)


def _freeze_dict_mixed(v):
    return (
        "dict",
        tuple(
            (_freeze_val(k), _freeze_val(val))
            for k, val in sorted(v.items(), key=lambda kv: (kv[0].__class__.__qualname__, repr(kv[0])))
        ),
    )


def _freeze_val(v):
    """Canonical hashable representation of nested JSON/Python values for prompt caches.

    Preserves exact type distinctions required for cache isolation (`True != 1`, `False != 0`,
    `0 != 0.0`, `str`/`int` subclasses vs base types, `list != tuple`, mixed-type dict keys,
    sets/frozensets, and unhashable objects) while using exact-type C-level fast paths for
    standard JSON structures.
    """
    t = type(v)
    if t is str or t is int or v is None:
        return v
    if t is bool:
        return _FROZEN_TRUE if v else _FROZEN_FALSE
    if t is dict:
        n = len(v)
        if n == 0:
            return _FROZEN_EMPTY_DICT
        if n == 1:
            (k0, v0), = v.items()
            if type(k0) is str:
                return ("dict", ((k0, _freeze_val(v0)),))
            return _freeze_dict_mixed(v)
        if n == 2:
            (k0, v0), (k1, v1) = v.items()
            if type(k0) is str and type(k1) is str:
                fv0 = _freeze_val(v0)
                fv1 = _freeze_val(v1)
                if k0 < k1:
                    return ("dict", ((k0, fv0), (k1, fv1)))
                return ("dict", ((k1, fv1), (k0, fv0)))
            return _freeze_dict_mixed(v)
        for k in v:
            if type(k) is not str:
                return _freeze_dict_mixed(v)
        return ("dict", tuple([(k, _freeze_val(v[k])) for k in sorted(v)]))
    if t is list:
        if not v:
            return _FROZEN_EMPTY_LIST
        return ("list", tuple(map(_freeze_val, v)))
    if t is float:
        return (float, v)
    if t is tuple:
        if not v:
            return _FROZEN_EMPTY_TUPLE
        return ("tuple", tuple(map(_freeze_val, v)))
    if isinstance(v, dict):
        if not v:
            return _FROZEN_EMPTY_DICT
        for k in v:
            if type(k) is not str:
                return _freeze_dict_mixed(v)
        return ("dict", tuple([(k, _freeze_val(val)) for k, val in sorted(v.items(), key=_ITEM0)]))
    if isinstance(v, list):
        return ("list", tuple(map(_freeze_val, v)))
    if isinstance(v, tuple):
        return ("tuple", tuple(map(_freeze_val, v)))
    if isinstance(v, (set, frozenset)):
        return (t, tuple(sorted(map(_freeze_val, v), key=repr)))
    try:
        hash(v)
        return (t, v)
    except TypeError:
        return (t, repr(v))


def wrap_frozen_openai_tools(frozen_tools):
    """Wrap pre-frozen tools to match `_freeze_val([{"type": "function", "function": t} for t in tools])`."""
    if (
        isinstance(frozen_tools, tuple)
        and len(frozen_tools) == 2
        and frozen_tools[0] in ("list", "tuple")
    ):
        return (
            "list",
            tuple(("dict", (("function", ft), ("type", "function"))) for ft in frozen_tools[1]),
        )
    return None


def find_render_inc_prefix(inc_cache, lock, target_key, min_len_excl: int, n_msg: int, frozen_msgs: tuple):
    """Find the most recent cached rendered prefix matching `frozen_msgs[:k_len]` under `lock`.

    Performs an O(1) tail-message equality check before comparing the full prefix tuple so no
    `_freeze_val` recursion runs while holding `lock`.
    """
    with lock:
        for (k_len, c_key), (frozen_prefix, prefix_raw) in reversed(inc_cache.items()):
            if c_key == target_key and min_len_excl < k_len < n_msg:
                if frozen_prefix and frozen_msgs[k_len - 1] == frozen_prefix[-1] and frozen_msgs[:k_len] == frozen_prefix:
                    return k_len, prefix_raw
    return None


def resolve_inkling_inc_suffix(filtered: list, k_len: int) -> list | None:
    """Build incremental Inkling suffix with unnamed tool results back-filled from `filtered[:k_len]`, or None."""
    suffix = list(filtered[k_len:])
    for idx, m in enumerate(suffix):
        if isinstance(m, dict) and m.get("role") == "tool" and not m.get("name") and m.get("tool_call_id"):
            tcid = m["tool_call_id"]
            p_hits = [
                tc["function"]["name"]
                for prev in filtered[:k_len]
                if isinstance(prev, dict) and prev.get("role") == "assistant" and prev.get("tool_calls")
                for tc in prev["tool_calls"]
                if isinstance(tc, dict) and tc.get("id") == tcid and isinstance(tc.get("function"), dict)
                and tc["function"].get("name")
            ]
            s_hits = [
                tc["function"]["name"]
                for prev in suffix
                if isinstance(prev, dict) and prev.get("role") == "assistant" and prev.get("tool_calls")
                for tc in prev["tool_calls"]
                if isinstance(tc, dict) and tc.get("id") == tcid and isinstance(tc.get("function"), dict)
                and tc["function"].get("name")
            ]
            if len(p_hits) == 1 and not s_hits:
                suffix[idx] = {**m, "name": p_hits[0]}
            elif p_hits:
                return None
    return suffix
