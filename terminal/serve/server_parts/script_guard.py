"""Moved unchanged out of serve/server.py (file split): the Unicode script guard subsystem. `serve.server` imports
these names back, so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import re
import threading

from serve.server_parts.engines import ByteTokenizer


# ---- Opt-in Unicode Script Leakage Guard (--script-filter off|auto|ban-cjk, Basalt #1967) ----
SCRIPT_CJK = 1 << 0
SCRIPT_HANGUL = 1 << 1
SCRIPT_KANA = 1 << 2
SCRIPT_CYRILLIC = 1 << 3
SCRIPT_THAI = 1 << 4
SCRIPT_ARABIC = 1 << 5
SCRIPT_HEBREW = 1 << 6
SCRIPT_DEVANAGARI = 1 << 7
SCRIPT_GREEK = 1 << 8
NUM_GUARDED_SCRIPTS = 9
# Greek intentionally excluded from default auto-ban to avoid math/formula false positives (#1967).
ALL_GUARDED_SCRIPTS = (
    SCRIPT_CJK | SCRIPT_HANGUL | SCRIPT_KANA | SCRIPT_CYRILLIC
    | SCRIPT_THAI | SCRIPT_ARABIC | SCRIPT_HEBREW | SCRIPT_DEVANAGARI
)
SCRIPT_FILTER_MODES = ("off", "auto", "ban-cjk")
SCRIPT_AUTO_PENALTY = -10.0
SCRIPT_HARD_BAN = -100.0
SCRIPT_UNLOCK_WINDOW = 16

_SCRIPT_RANGES = (
    (0x0370, 0x03FF, SCRIPT_GREEK),       # Greek and Coptic
    (0x1F00, 0x1FFF, SCRIPT_GREEK),       # Greek Extended
    (0x0400, 0x052F, SCRIPT_CYRILLIC),    # Cyrillic + Supplement
    (0x0590, 0x05FF, SCRIPT_HEBREW),      # Hebrew
    (0xFB1D, 0xFB4F, SCRIPT_HEBREW),      # Hebrew Presentation Forms
    (0x0600, 0x06FF, SCRIPT_ARABIC),      # Arabic
    (0x0750, 0x077F, SCRIPT_ARABIC),      # Arabic Supplement
    (0x08A0, 0x08FF, SCRIPT_ARABIC),      # Arabic Extended-A
    (0x0900, 0x097F, SCRIPT_DEVANAGARI),  # Devanagari
    (0xA8E0, 0xA8FF, SCRIPT_DEVANAGARI),  # Devanagari Extended
    (0x0E00, 0x0E7F, SCRIPT_THAI),        # Thai
    (0x1100, 0x11FF, SCRIPT_HANGUL),      # Hangul Jamo
    (0x3130, 0x318F, SCRIPT_HANGUL),      # Hangul Compatibility Jamo
    (0xAC00, 0xD7AF, SCRIPT_HANGUL),      # Hangul Syllables
    (0x3040, 0x30FF, SCRIPT_KANA),        # Hiragana + Katakana
    (0xFF65, 0xFF9F, SCRIPT_KANA),        # Halfwidth Katakana
    (0x3000, 0x303F, SCRIPT_CJK),         # CJK Symbols and Punctuation
    (0x3400, 0x4DBF, SCRIPT_CJK),         # CJK Extension A
    (0x4E00, 0x9FFF, SCRIPT_CJK),         # CJK Unified Ideographs
    (0xF900, 0xFAFF, SCRIPT_CJK),         # CJK Compatibility Ideographs
    (0xFF01, 0xFF60, SCRIPT_CJK),         # Fullwidth ASCII / Punctuation
    (0x20000, 0x2EBEF, SCRIPT_CJK),       # CJK Extensions B-F
)


def _build_script_regexes():
    by_mask: dict[int, list[str]] = {}
    other_ranges: list[str] = []
    for lo, hi, mask in _SCRIPT_RANGES:
        rng = f"\\U{lo:08x}-\\U{hi:08x}"
        by_mask.setdefault(mask, []).append(rng)
        if mask != SCRIPT_CJK:
            other_ranges.append(rng)
    cjk_re = re.compile("[" + "".join(by_mask[SCRIPT_CJK]) + "]")
    other_union_re = re.compile("[" + "".join(other_ranges) + "]")
    other_per_script = tuple(
        (mask, re.compile("[" + "".join(rngs) + "]"))
        for mask, rngs in by_mask.items()
        if mask != SCRIPT_CJK
    )
    return cjk_re, other_union_re, other_per_script


_CJK_SCRIPT_RE, _OTHER_SCRIPTS_UNION_RE, _OTHER_SCRIPT_RES = _build_script_regexes()


def _codepoint_script(cp: int) -> int:
    if cp < 0x0370:
        return 0
    if cp < 0x3000:
        if cp <= 0x052F:
            return SCRIPT_GREEK if cp <= 0x03FF else SCRIPT_CYRILLIC
        if cp <= 0x08FF:
            if cp < 0x0590:
                return 0
            if cp <= 0x05FF:
                return SCRIPT_HEBREW
            if cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF:
                return SCRIPT_ARABIC
            return 0
        if cp <= 0x097F:
            return SCRIPT_DEVANAGARI
        if 0x0E00 <= cp <= 0x0E7F:
            return SCRIPT_THAI
        if 0x1100 <= cp <= 0x11FF:
            return SCRIPT_HANGUL
        if 0x1F00 <= cp <= 0x1FFF:
            return SCRIPT_GREEK
        return 0
    if cp <= 0x9FFF:
        if cp >= 0x4E00 or 0x3400 <= cp <= 0x4DBF or cp <= 0x303F:
            return SCRIPT_CJK
        if cp <= 0x30FF:
            return SCRIPT_KANA
        if 0x3130 <= cp <= 0x318F:
            return SCRIPT_HANGUL
        return 0
    if cp <= 0xD7AF:
        if cp >= 0xAC00:
            return SCRIPT_HANGUL
        if 0xA8E0 <= cp <= 0xA8FF:
            return SCRIPT_DEVANAGARI
        return 0
    if cp <= 0xFFFF:
        if 0xF900 <= cp <= 0xFAFF or 0xFF01 <= cp <= 0xFF60:
            return SCRIPT_CJK
        if 0xFB1D <= cp <= 0xFB4F:
            return SCRIPT_HEBREW
        if 0xFF65 <= cp <= 0xFF9F:
            return SCRIPT_KANA
        return 0
    if 0x20000 <= cp <= 0x2EBEF:
        return SCRIPT_CJK
    return 0


def _classify_str_scripts(s: str) -> int:
    if not s or s.isascii():
        return 0
    if len(s) <= 32:
        mask = 0
        for ch in s:
            cp = ord(ch)
            if cp >= 0x0370:
                mask |= _codepoint_script(cp)
        return mask
    if max(s) < "\u0370":
        return 0
    mask = 0
    if _CJK_SCRIPT_RE.search(s) is not None:
        mask |= SCRIPT_CJK
    m = _OTHER_SCRIPTS_UNION_RE.search(s)
    if m is not None:
        mask |= _codepoint_script(ord(m.group(0)))
        pos = m.end()
        if pos < len(s):
            for bit, pat in _OTHER_SCRIPT_RES:
                if (mask & bit) == 0 and pat.search(s, pos) is not None:
                    mask |= bit
    return mask


def classify_utf8_scripts(raw: bytes | bytearray | memoryview | str) -> int:
    """Return ScriptMask bits present in UTF-8 bytes or str, including incomplete BPE UTF-8 lead bytes (#1967)."""
    if isinstance(raw, str):
        return _classify_str_scripts(raw)
    b = raw if isinstance(raw, bytes) else bytes(raw)
    if not b or b.isascii():
        return 0
    try:
        return _classify_str_scripts(b.decode("utf-8"))
    except UnicodeDecodeError:
        pass
    n = len(b)
    i = 0
    mask = 0
    while i < n:
        lead = b[i]
        if lead < 0x80:
            i += 1
            continue
        if (lead & 0xE0) == 0xC0:
            if i + 1 < n and (b[i + 1] & 0xC0) == 0x80:
                cp = ((lead & 0x1F) << 6) | (b[i + 1] & 0x3F)
                mask |= _codepoint_script(cp)
                i += 2
            else:
                i += 1
        elif (lead & 0xF0) == 0xE0:
            if i + 2 < n and (b[i + 1] & 0xC0) == 0x80 and (b[i + 2] & 0xC0) == 0x80:
                cp = ((lead & 0x0F) << 12) | ((b[i + 1] & 0x3F) << 6) | (b[i + 2] & 0x3F)
                mask |= _codepoint_script(cp)
                i += 3
            else:
                # Incomplete 3-byte lead byte split across BPE tokens (#1967):
                # 0xE4..0xE9 strictly covers U+4000..U+9FFF (CJK); 0xEA (>=0xB0) & 0xEB..0xEC cover Hangul.
                if 0xE4 <= lead <= 0xE9:
                    mask |= SCRIPT_CJK
                elif lead == 0xEA and i + 1 < n and b[i + 1] >= 0xB0:
                    mask |= SCRIPT_HANGUL
                elif 0xEB <= lead <= 0xEC:
                    mask |= SCRIPT_HANGUL
                i += 2 if (i + 1 < n and (b[i + 1] & 0xC0) == 0x80) else 1
        elif (lead & 0xF8) == 0xF0:
            if (i + 3 < n and (b[i + 1] & 0xC0) == 0x80
                    and (b[i + 2] & 0xC0) == 0x80 and (b[i + 3] & 0xC0) == 0x80):
                cp = (((lead & 0x07) << 18) | ((b[i + 1] & 0x3F) << 12)
                      | ((b[i + 2] & 0x3F) << 6) | (b[i + 3] & 0x3F))
                mask |= _codepoint_script(cp)
                i += 4
            else:
                i += 1
        else:
            i += 1
    return mask


def validate_script_filter(value, key: str = "script_filter") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in SCRIPT_FILTER_MODES:
        raise ValueError(f"{key}: expected 'off', 'auto', or 'ban-cjk', not {value!r}")
    return value


def validate_thinking_max_codeblocks(value, key: str = "thinking_max_codeblocks") -> int | None:
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key}: expected a whole number >= 0, not {value!r}")
    return value


def _extract_prompt_scripts(req: dict | None) -> int:
    """Scan all request prompt messages (including system turn per #1967) for present Unicode scripts."""
    if not isinstance(req, dict):
        return 0
    mask = 0

    def scan_obj(obj) -> None:
        nonlocal mask
        if isinstance(obj, str):
            mask |= classify_utf8_scripts(obj)
        elif isinstance(obj, list):
            for item in obj:
                scan_obj(item)
        elif isinstance(obj, dict):
            for k in ("content", "text", "prompt", "instructions"):
                if k in obj:
                    scan_obj(obj[k])

    for field in ("system", "instructions", "messages", "input", "prompt"):
        if field in req:
            scan_obj(req[field])
    return mask


class ScriptVocab:
    """Per-vocabulary script bitmask & bounded thread-safe logit_bias dict cache."""
    MAX_CACHED_BIASES = 64

    def __init__(self, tok, exclude_ids: set[int] | frozenset[int] = frozenset()):
        self._lock = threading.Lock()
        self._cache: dict[tuple[int, bool], dict[int, float]] = {}
        self.scripts: list[int] = []
        self._build(tok, exclude_ids)

    def _build(self, tok, exclude_ids) -> None:
        special = set(exclude_ids or ())
        if hasattr(tok, "special_tokens") and isinstance(tok.special_tokens, dict):
            special.update(tok.special_tokens.values())
        if hasattr(tok, "tokens") and isinstance(tok.tokens, (list, tuple)):
            n = len(tok.tokens)
            scripts = [0] * n
            token_bytes = getattr(tok, "token_bytes", None)
            ttypes = getattr(tok, "token_types", None)
            for i in range(n):
                if i in special or (ttypes and i < len(ttypes) and ttypes[i] in (3, 4)):
                    continue
                try:
                    raw = token_bytes(i) if callable(token_bytes) else str(tok.tokens[i]).encode("utf-8", "ignore")
                except Exception:
                    continue
                if raw and not (isinstance(raw, (bytes, bytearray)) and raw.isascii()):
                    scripts[i] = classify_utf8_scripts(raw)
            self.scripts = scripts
        elif isinstance(tok, ByteTokenizer):
            scripts = [0] * 256
            for b in range(256):
                if b not in special:
                    scripts[b] = classify_utf8_scripts(bytes([b]))
            self.scripts = scripts

    def token_script(self, token_id: int) -> int:
        if 0 <= token_id < len(self.scripts):
            return self.scripts[token_id]
        return 0

    def prompt_scripts(self, ids: list[int]) -> int:
        mask = 0
        s = self.scripts
        n = len(s)
        for tid in ids:
            if 0 <= tid < n:
                mask |= s[tid]
        return mask

    def bias_dict(self, banned_mask: int, hard_ban: bool) -> dict[int, float]:
        if not banned_mask or not self.scripts:
            return {}
        key = (banned_mask, bool(hard_ban))
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached
            if len(self._cache) >= self.MAX_CACHED_BIASES:
                self._cache.clear()
            val = SCRIPT_HARD_BAN if hard_ban else SCRIPT_AUTO_PENALTY
            out = {i: val for i, m in enumerate(self.scripts) if (m & banned_mask) != 0}
            self._cache[key] = out
            return out


class ScriptGuard:
    """Per-request script leakage state with adaptive unlock in 'auto' mode (Basalt #1967)."""

    def __init__(self):
        self.on = False
        self.hard_ban = False
        self.banned_mask = 0
        self.emitted_pos = 0
        self.last_hit_pos = [-1] * NUM_GUARDED_SCRIPTS

    def begin(self, mode: str, sv: ScriptVocab | None, prompt_ids: list[int], extra_allowed: int = 0) -> None:
        self.on = False
        self.hard_ban = False
        self.banned_mask = 0
        self.emitted_pos = 0
        self.last_hit_pos = [-1] * NUM_GUARDED_SCRIPTS
        if mode == "off":
            return
        if mode == "ban-cjk":
            self.on = True
            self.hard_ban = True
            self.banned_mask = SCRIPT_CJK | SCRIPT_HANGUL
            return
        pmask = (sv.prompt_scripts(prompt_ids) if sv is not None else 0) | extra_allowed
        allowed = pmask & ALL_GUARDED_SCRIPTS
        if (pmask & SCRIPT_KANA) != 0:
            allowed |= SCRIPT_CJK  # Japanese uses Kanji alongside Kana
        self.banned_mask = ALL_GUARDED_SCRIPTS & ~allowed
        self.on = self.banned_mask != 0

    def observe_token(self, sv: ScriptVocab | None, token_id: int, piece: str = "") -> bool:
        """Record an emitted token; in soft 'auto' mode returns True if a suppressed script just unlocked."""
        if not self.on or not self.banned_mask:
            self.emitted_pos += 1
            return False
        bits = ((sv.token_script(token_id) if sv is not None else 0) | classify_utf8_scripts(piece)) & self.banned_mask
        hit_pos = self.emitted_pos
        self.emitted_pos += 1
        if not bits or self.hard_ban:
            return False
        unlocked = False
        for b in range(NUM_GUARDED_SCRIPTS):
            bit = 1 << b
            if (bits & bit) == 0:
                continue
            prev = self.last_hit_pos[b]
            if prev >= 0 and (hit_pos - prev) <= SCRIPT_UNLOCK_WINDOW:
                self.banned_mask &= ~bit
                self.last_hit_pos[b] = -1
                unlocked = True
            else:
                self.last_hit_pos[b] = hit_pos
        if self.banned_mask == 0:
            self.on = False
        return unlocked

    def strip_hard_banned(self, piece: str) -> str:
        """Fallback text filter when an engine does not accept logit_bias in ban-cjk mode."""
        if not self.on or not self.hard_ban or not piece or piece.isascii():
            return piece
        if (_classify_str_scripts(piece) & self.banned_mask) == 0:
            return piece
        return "".join(ch for ch in piece if (_codepoint_script(ord(ch)) & self.banned_mask) == 0)
