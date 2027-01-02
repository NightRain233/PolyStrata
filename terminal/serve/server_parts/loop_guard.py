"""Single source of truth for full-phase loop protection, recovery helpers, and telemetry.

`UnifiedLoopGuard` covers every generation phase (`reasoning`, `rcall`, `content`, `call`,
`json`, `invoke`) across both per-token streaming and batched plain-text fast paths:

  * L1 `single_token_run`: >= 256 consecutive identical token IDs in any phase.
  * L2 `exact_token_cycle`: primitive suffix verbatim token-ID cycle (period 2..256),
    stratified by phase:
      - `reasoning` / `rcall`: >= 3 full cycles, span >= max(96, 3 * p) (early wrap).
      - `content` / `call` / `json` / `invoke`: conservative non-structural threshold
        (>= 4 full cycles, span >= max(192, 4 * p) for p <= 192; >= 3 full cycles for
        giant verbatim periods 193..256, span >= 579) with >= 4 non-literal alphabetic/CJK
        characters so SQL migrations, boilerplate unit tests, JSON arrays, enums, wide
        markdown tables, and parallel glossaries stay at 0% false positives.
  * L3 `structural_tag_storm`: consecutive orphan/malformed structural tags (>= 8),
    nested malformed tool-call storms (>= 4 think closers + >= 4 tool opens), or
    structural-tag / malformed-tool repeating cycles (p <= 128, span >= max(128, 3 * p)).
  * L4 `reasoning_prose_loop`: reasoning-phase passage repetition (`reasoning_repeat_coverage`)
    and short-line hesitation loops (`reasoning_hesitation_score`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

from serve.frontend import INK_END, INK_MSG, INK_TEXT_OPEN, THINK_END
from serve.server_parts.base import (
    CTX_SLACK,
    DEGENERATE_LOOP_MAX_PERIOD,
    DEGENERATE_LOOP_MIN_CYCLES,
    DEGENERATE_LOOP_WINDOW,
    DEGENERATE_NESTED_TAG_LIMIT,
    DEGENERATE_ORPHAN_TAG_LIMIT,
    LOOP_COVERAGE,
    LOOP_HESITATION_THRESHOLD,
    LOOP_TOKEN_MAX_PERIOD,
    LOOP_TOKEN_MIN_CYCLES,
    LOOP_TOKEN_MIN_PERIOD,
    LOOP_TOKEN_MIN_SPAN,
    REASONING_CLOSE,
    REASONING_WRAP_UP,
    REPEAT_STOP_TOKENS,
    _DEGENERATE_SIG_ROTATE,
    _DEGENERATE_SIG_SPAN,
    _LOOP_NUMERIC_PUNCT_ONLY_RE,
    _LOOP_STRUCT_TAG_RE,
    _MALFORMED_TOOL_OPEN_RE,
    _NESTED_THINK_CLOSE_RE,
    _NESTED_TOOL_OPEN_RE,
    _TRIVIAL_LOOP_UNIT_RE,
    _find_primitive_suffix_period,
    focused_recovery_prompt,
    reasoning_hesitation_score,
    reasoning_repeat_coverage,
    trailing_orphan_structural_tags,
)

RING_SIZE = 768
TEXT_WINDOW_CHARS = 2048
CHECK_STRIDE = 16

SINGLE_TOKEN_RUN_LIMIT = REPEAT_STOP_TOKENS

REASONING_CYCLE_MIN_PERIOD = LOOP_TOKEN_MIN_PERIOD
REASONING_CYCLE_MAX_PERIOD = LOOP_TOKEN_MAX_PERIOD
REASONING_CYCLE_MIN_CYCLES = LOOP_TOKEN_MIN_CYCLES
REASONING_CYCLE_MIN_SPAN = LOOP_TOKEN_MIN_SPAN

# Content / call non-structural hard-abort thresholds are deliberately more conservative
# than reasoning-phase wrap thresholds to keep legitimate repetitive output at FP == 0%.
CONTENT_CYCLE_MIN_PERIOD = 2
CONTENT_CYCLE_MAX_PERIOD = 192
CONTENT_CYCLE_MIN_CYCLES = 4
CONTENT_CYCLE_MIN_SPAN = 192
CONTENT_GIANT_CYCLE_MIN_CYCLES = 3
CONTENT_GIANT_CYCLE_MAX_PERIOD = 256

_REASONING_STATES = frozenset(("reasoning", "rcall"))
_CALL_STATES = frozenset(("call", "json", "invoke"))
_CONTENT_AND_CALL_STATES = frozenset(("content", "call", "json", "invoke"))
_JSON_LITERAL_RE = re.compile(r"\b(?:true|false|null|none|nan|inf)\b", re.IGNORECASE)
_JSON_KV_LINE_RE = re.compile(
    r'^"[^"\r\n]{1,64}"\s*:\s*'
    r'(?:"[^"\r\n]{0,64}"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|\[[^\]\r\n]{0,64}\]|\{[^\}\r\n]{0,64}\}),?$'
)
_JSON_BRACE_LINE_RE = re.compile(r"^[\{\}\[\],]+$")

HY4_THINK_END = "</think:opensource>"
MUSE_EOM_TAG = "<|eom|>"
MUSE_START_TAG = "<|start|>"
MUSE_CLOSE_TO_USER = "<|eom|><|start|>assistant to=user<|message|>"


def _json_short_values_ok(obj) -> bool:
    """True when a parsed JSON value holds only compact scalar/key-value fields (not looping prose)."""
    if isinstance(obj, dict):
        if not obj or len(obj) > 16:
            return False
        return all(isinstance(k, str) and len(k) <= 64 and _json_short_values_ok(v) for k, v in obj.items())
    if isinstance(obj, list):
        return len(obj) <= 8 and all(_json_short_values_ok(x) for x in obj)
    if isinstance(obj, str):
        return len(obj) <= 64 and len(obj.split()) <= 4
    return obj is None or isinstance(obj, (bool, int, float))


def _is_structured_data_unit(unit: str) -> bool:
    """True when `unit` (possibly cyclically rotated by suffix slicing) is a legitimate repeating
    structured data row: compact JSON object/key-value array entry or Markdown table row."""
    if len(unit) > 320:
        return False
    nl = unit.find("\n")
    canon = (unit[nl + 1:] + unit[:nl + 1]) if nl >= 0 else unit
    lines = [ln.strip() for ln in canon.splitlines() if ln.strip()]
    if not lines:
        return False

    if all(
        ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 2
        and all(len(cell.split()) <= 6 for cell in ln.strip("|").split("|"))
        for ln in lines
    ):
        return True

    cand = canon.strip().rstrip(",")
    if cand.startswith("{") and cand.endswith("}"):
        try:
            parsed = json.loads(cand)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and _json_short_values_ok(parsed):
            return True

    if nl < 0 and "{" in unit and "}" in unit:
        brace = unit.find("{")
        rot = (unit[brace:] + unit[:brace]).strip().rstrip(",")
        if rot.startswith("{") and rot.endswith("}"):
            try:
                parsed = json.loads(rot)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and _json_short_values_ok(parsed):
                return True

    if len(lines) >= 2 and all(
        _JSON_BRACE_LINE_RE.fullmatch(ln) or _JSON_KV_LINE_RE.fullmatch(ln) for ln in lines
    ):
        return True
    return False


def _phase_bucket(phase: str) -> str:
    if phase in _REASONING_STATES:
        return "reasoning"
    if phase in _CALL_STATES:
        return "call"
    return "content"


def _alpha_cjk_count(text: str, *, strip_json_literals: bool = False) -> int:
    s = _JSON_LITERAL_RE.sub("", text) if strip_json_literals else text
    return sum(1 for c in s if c.isalpha())


@dataclass(frozen=True)
class LoopHit:
    """Structured loop detection hit exposed in logs, history, and telemetry."""

    level: str          # "L1" | "L2" | "L3" | "L4"
    kind: str           # "single_token_run" | "exact_token_cycle" | "structural_tag_storm" | "reasoning_prose_loop"
    phase: str          # "reasoning" | "rcall" | "content" | "call" | "json" | "invoke"
    period: int = 0     # 1 for L1, p in [2, 256] for L2, structural period or 0 for L3, 0 for L4
    span: int = 0
    detail: str = ""
    coverage: float = 0.0
    hesitation: float = 0.0

    def summary(self) -> str:
        parts = [f"phase={self.phase}", f"period={self.period}"]
        if self.span:
            parts.append(f"span={self.span}")
        if self.detail:
            parts.append(self.detail)
        return f"{self.level}:{self.kind}({','.join(parts)})"

    def as_dict(self) -> dict:
        out = {
            "level": self.level,
            "kind": self.kind,
            "phase": self.phase,
            "period": self.period,
            "span": self.span,
        }
        if self.detail:
            out["detail"] = self.detail
        if self.coverage:
            out["coverage"] = round(self.coverage, 3)
        if self.hesitation:
            out["hesitation"] = round(self.hesitation, 3)
        return out


def new_loop_guard_telemetry() -> dict:
    """Fresh structured counter map for UnifiedLoopGuard / Service.totals."""
    return {
        "hits_by_level": {"L1": 0, "L2": 0, "L3": 0, "L4": 0},
        "hits_by_phase": {"reasoning": 0, "content": 0, "call": 0},
        "hits_total": 0,
        "wraps": 0,
        "aborts": 0,
        "close_retries": 0,
    }


def copy_loop_guard_telemetry(tel: dict | None) -> dict:
    base = new_loop_guard_telemetry()
    if not isinstance(tel, dict):
        return base
    for lv in ("L1", "L2", "L3", "L4"):
        base["hits_by_level"][lv] = int((tel.get("hits_by_level") or {}).get(lv, 0))
    for ph in ("reasoning", "content", "call"):
        base["hits_by_phase"][ph] = int((tel.get("hits_by_phase") or {}).get(ph, 0))
    for k in ("hits_total", "wraps", "aborts", "close_retries"):
        base[k] = int(tel.get(k, 0))
    return base


def record_loop_hit_telemetry(tel: dict, hit: LoopHit) -> None:
    tel["hits_total"] = int(tel.get("hits_total", 0)) + 1
    by_lvl = tel.setdefault("hits_by_level", {"L1": 0, "L2": 0, "L3": 0, "L4": 0})
    by_lvl[hit.level] = int(by_lvl.get(hit.level, 0)) + 1
    by_ph = tel.setdefault("hits_by_phase", {"reasoning": 0, "content": 0, "call": 0})
    bucket = _phase_bucket(hit.phase)
    by_ph[bucket] = int(by_ph.get(bucket, 0)) + 1


def record_loop_action_telemetry(tel: dict, action: str) -> None:
    if action in ("wraps", "aborts", "close_retries"):
        tel[action] = int(tel.get(action, 0)) + 1


def merge_service_loop_telemetry(totals: dict, guard_tel: dict | None) -> None:
    """Fold a request's UnifiedLoopGuard counters into Service.totals['loop_guard']."""
    if not isinstance(guard_tel, dict):
        return
    dst = totals.get("loop_guard")
    if not isinstance(dst, dict):
        dst = new_loop_guard_telemetry()
        totals["loop_guard"] = dst
    for lv in ("L1", "L2", "L3", "L4"):
        dst["hits_by_level"][lv] = int(dst["hits_by_level"].get(lv, 0)) + int(
            (guard_tel.get("hits_by_level") or {}).get(lv, 0)
        )
    for ph in ("reasoning", "content", "call"):
        dst["hits_by_phase"][ph] = int(dst["hits_by_phase"].get(ph, 0)) + int(
            (guard_tel.get("hits_by_phase") or {}).get(ph, 0)
        )
    for k in ("hits_total", "wraps", "aborts", "close_retries"):
        dst[k] = int(dst.get(k, 0)) + int(guard_tel.get(k, 0))


def loop_guard_prometheus_rows(totals: dict) -> list[tuple[str, str, str, int]]:
    lg = totals.get("loop_guard")
    if not isinstance(lg, dict):
        lg = new_loop_guard_telemetry()
    return [
        ("strata:loop_guard_hits_total", "counter",
         "Total loop detections across all generation phases (L1/L2/L3/L4)",
         int(lg.get("hits_total", 0))),
        ("strata:loop_guard_wraps_total", "counter",
         "Reasoning loops cleanly wrapped into final answers",
         int(lg.get("wraps", 0))),
        ("strata:loop_guard_aborts_total", "counter",
         "Generations stopped early by UnifiedLoopGuard",
         int(lg.get("aborts", 0))),
        ("strata:loop_guard_close_retries_total", "counter",
         "Replies continued once after stopping inside reasoning without an answer",
         int(lg.get("close_retries", 0))),
    ]


class UnifiedLoopGuard:
    """Full-phase, bounded-memory loop circuit breaker (L1/L2/L3/L4) with structured telemetry."""

    def __init__(
        self,
        tok,
        *,
        repeat_stop_tokens: int = SINGLE_TOKEN_RUN_LIMIT,
        enable_content_guard: bool = True,
        enable_reasoning_cycles: bool = True,
        check_stride: int = CHECK_STRIDE,
    ):
        self._tok = tok
        self._repeat_stop_tokens = max(0, int(repeat_stop_tokens))
        self._enable_content_guard = bool(enable_content_guard)
        self._enable_reasoning_cycles = bool(enable_reasoning_cycles)
        self._check_stride = max(1, int(check_stride))

        self._ids: list[int] = []
        self._text: str = ""
        self._since_check: int = 0
        self._run_tok: int | None = None
        self._run_len: int = 0
        self._run_in_reasoning: bool | None = None

        self.has_malformed_tool: bool = False
        self._in_call: bool = False
        self._saw_nested_struct: bool = False
        self._call_tail: str = ""
        self._nested_think_closers: int = 0
        self._nested_tool_opens: int = 0
        self._last_phase: str | None = None
        self._abs_pos: int = 0
        self._sig_cur: dict[tuple[int, ...], int] = {}
        self._sig_prev: dict[tuple[int, ...], int] = {}
        self._last_sig_prev: int | None = None

        self.telemetry: dict = new_loop_guard_telemetry()

    @property
    def run_tok(self) -> int | None:
        return self._run_tok

    @property
    def run_len(self) -> int:
        return self._run_len

    def fast_path_ok(self) -> bool:
        """True when plain-text tokens without '<', '>', or '[' can batch through plain SSE
        while still feeding `feed_plain_batch` for L1/L2 loop checks."""
        return (
            not self.has_malformed_tool
            and not self._in_call
            and "<" not in self._text
            and "[|" not in self._text
        )

    def reset(self) -> None:
        """Reset phase ring/text/tag trackers (preserves accumulated per-request telemetry)."""
        self._ids.clear()
        self._text = ""
        self._since_check = 0
        self._run_tok = None
        self._run_len = 0
        self._run_in_reasoning = None
        self.has_malformed_tool = False
        self._in_call = False
        self._saw_nested_struct = False
        self._call_tail = ""
        self._nested_think_closers = 0
        self._nested_tool_opens = 0
        self._last_phase = None
        self._abs_pos = 0
        self._sig_cur.clear()
        self._sig_prev.clear()
        self._last_sig_prev = None

    def _emit(self, hit: LoopHit) -> LoopHit:
        record_loop_hit_telemetry(self.telemetry, hit)
        return hit

    def _record_sig_at(self, ids: list[int], end_idx: int) -> int | None:
        """Record the 8-point strided signature ending at `ids[end_idx]` and return its previous
        absolute position if seen within the two-generation rolling window (>= 256 tokens)."""
        sig = (
            ids[end_idx],
            ids[end_idx - 1],
            ids[end_idx - 2],
            ids[end_idx - 3],
            ids[end_idx - 16],
            ids[end_idx - 32],
            ids[end_idx - 64],
            ids[end_idx - 85],
        )
        cur = self._sig_cur
        prev = cur.get(sig)
        if prev is None:
            prev = self._sig_prev.get(sig)
        pos = self._abs_pos
        cur[sig] = pos
        if len(cur) >= _DEGENERATE_SIG_ROTATE:
            self._sig_prev = cur
            self._sig_cur = {}
        return prev

    def _append_id(self, token_id: int) -> None:
        ids = self._ids
        ids.append(token_id)
        if len(ids) >= RING_SIZE * 2:
            del ids[:-RING_SIZE]
        self._abs_pos += 1
        n_ids = len(ids)
        self._last_sig_prev = self._record_sig_at(ids, n_ids - 1) if n_ids >= _DEGENERATE_SIG_SPAN else None

    def _append_text(self, piece: str) -> None:
        if piece:
            self._text = (self._text + piece)[-TEXT_WINDOW_CHARS:]

    def _update_run(self, token_id: int, state: str) -> LoopHit | None:
        in_reasoning = state in _REASONING_STATES
        if self._run_in_reasoning is not None and in_reasoning != self._run_in_reasoning:
            self._run_tok = token_id
            self._run_len = 1
            self._run_in_reasoning = in_reasoning
        elif token_id == self._run_tok:
            self._run_len += 1
        else:
            self._run_tok = token_id
            self._run_len = 1
            self._run_in_reasoning = in_reasoning
        if self._repeat_stop_tokens and self._run_len >= self._repeat_stop_tokens:
            return self._emit(LoopHit(
                level="L1",
                kind="single_token_run",
                phase=state,
                period=1,
                span=self._run_len,
                detail=f"token_id={token_id}",
            ))
        return None

    def _check_token_cycle(self, state: str) -> LoopHit | None:
        ids = self._ids
        n_ids = len(ids)
        if n_ids < REASONING_CYCLE_MIN_SPAN:
            return None

        if state in _REASONING_STATES:
            if not self._enable_reasoning_cycles:
                return None
            # Reasoning min_span=96, p=32 has overlap 64 < _DEGENERATE_SIG_SPAN (86), so scan directly
            # via C-level index jumps without the 86-tok signature gate.
            found = _find_primitive_suffix_period(
                ids,
                REASONING_CYCLE_MAX_PERIOD,
                REASONING_CYCLE_MIN_CYCLES,
                REASONING_CYCLE_MIN_SPAN,
            )
            if found is None:
                return None
            p, span = found
            if p < REASONING_CYCLE_MIN_PERIOD:
                return None
            unit = self._tok.decode(ids[-p:])
            if (
                not unit.strip()
                or _TRIVIAL_LOOP_UNIT_RE.fullmatch(unit)
                or _LOOP_NUMERIC_PUNCT_ONLY_RE.fullmatch(unit)
                or _alpha_cjk_count(unit, strip_json_literals=True) < 4
            ):
                return None
            return self._emit(LoopHit(
                level="L2",
                kind="exact_token_cycle",
                phase=state,
                period=p,
                span=span,
                coverage=1.0,
                detail=f"tokens={span}",
            ))

        if state not in _CONTENT_AND_CALL_STATES or not self._enable_content_guard:
            return None

        if n_ids < DEGENERATE_LOOP_WINDOW:
            return None

        # Every valid content/call cycle (L3 p<=128, L2 p<=192, L2 giant p<=256) has overlap
        # (span - p) >= 86 tokens and period <= 256 == _DEGENERATE_SIG_ROTATE, so its 8-point
        # strided signature MUST have occurred within the last 256 tokens (zero false negatives).
        if (
            self._last_sig_prev is None
            or (self._abs_pos - self._last_sig_prev) > CONTENT_GIANT_CYCLE_MAX_PERIOD
        ):
            return None

        # Find the smallest (primitive) verbatim period up to CONTENT_GIANT_CYCLE_MAX_PERIOD
        # using C-level `list.index()` to jump directly to occurrences of `last_tok`.
        max_p = min(CONTENT_GIANT_CYCLE_MAX_PERIOD, n_ids // DEGENERATE_LOOP_MIN_CYCLES)
        if max_p < 1:
            return None
        last_idx = n_ids - 1
        last_tok = ids[last_idx]
        win_lo = last_idx - max_p
        idx_fn = ids.index
        hits: list[int] = []
        cur = win_lo
        while cur < last_idx:
            try:
                h = idx_fn(last_tok, cur, last_idx)
            except ValueError:
                break
            hits.append(h)
            cur = h + 1
        for idx in reversed(hits):
            p = last_idx - idx
            if idx < p or ids[idx - p] != last_tok:
                continue

            # 1) Fast L3 structural / malformed-tool repeating cycle (period 1..128, >=3 cycles, span >= 128)
            if p <= DEGENERATE_LOOP_MAX_PERIOD:
                span3 = max(DEGENERATE_LOOP_WINDOW, p * DEGENERATE_LOOP_MIN_CYCLES)
                if n_ids >= span3:
                    start3 = n_ids - span3
                    if ids[start3 + p:] == ids[start3:n_ids - p]:
                        unit = self._tok.decode(ids[-p:])
                        if _LOOP_STRUCT_TAG_RE.search(unit + unit):
                            return self._emit(LoopHit(
                                level="L3",
                                kind="structural_tag_storm",
                                phase=state,
                                period=p,
                                span=span3,
                                detail=f"repeating_tag_loop(period={p},tokens={span3})",
                            ))
                        if self.has_malformed_tool and unit.strip() and not _TRIVIAL_LOOP_UNIT_RE.fullmatch(unit):
                            return self._emit(LoopHit(
                                level="L3",
                                kind="structural_tag_storm",
                                phase=state,
                                period=p,
                                span=span3,
                                detail=f"repeating_tool_loop(period={p},tokens={span3})",
                            ))
                        # Primitive period p < 2 is single-token run (handled by L1)
                        if p < CONTENT_CYCLE_MIN_PERIOD:
                            return None
                        # 2) Conservative L2 non-structural content/call cycle: >= 4 consecutive cycles, span >= max(192, 4*p)
                        span4 = max(CONTENT_CYCLE_MIN_SPAN, p * CONTENT_CYCLE_MIN_CYCLES)
                        if n_ids >= span4 and ids[-1 - 3 * p] == last_tok:
                            start4 = n_ids - span4
                            if ids[start4 + p:] == ids[start4:n_ids - p]:
                                if self._is_nontrivial_content_unit(unit):
                                    return self._emit(LoopHit(
                                        level="L2",
                                        kind="exact_token_cycle",
                                        phase=state,
                                        period=p,
                                        span=span4,
                                        detail=f"tokens={span4}",
                                    ))
                        # Stop on the primitive period so trivial units never slip through at 2p/3p/4p.
                        return None

            # 3) Longer periods p in (128, 192]: require >= 4 full verbatim cycles (span = 4*p <= 768)
            elif p <= CONTENT_CYCLE_MAX_PERIOD:
                span4 = p * CONTENT_CYCLE_MIN_CYCLES
                if n_ids >= span4 and ids[-1 - 3 * p] == last_tok:
                    start4 = n_ids - span4
                    if ids[start4 + p:] == ids[start4:n_ids - p]:
                        unit = self._tok.decode(ids[-p:])
                        if self._is_nontrivial_content_unit(unit):
                            return self._emit(LoopHit(
                                level="L2",
                                kind="exact_token_cycle",
                                phase=state,
                                period=p,
                                span=span4,
                                detail=f"tokens={span4}",
                            ))
                        return None

            # 4) Giant verbatim periods p in (192, 256]: >= 3 full verbatim cycles (span >= 579 <= 768)
            else:
                span3 = p * CONTENT_GIANT_CYCLE_MIN_CYCLES
                if n_ids >= span3:
                    start3 = n_ids - span3
                    if ids[start3 + p:] == ids[start3:n_ids - p]:
                        unit = self._tok.decode(ids[-p:])
                        if self._is_nontrivial_content_unit(unit):
                            return self._emit(LoopHit(
                                level="L2",
                                kind="exact_token_cycle",
                                phase=state,
                                period=p,
                                span=span3,
                                detail=f"tokens={span3}",
                            ))
                        return None
        return None

    @staticmethod
    def _is_nontrivial_content_unit(unit: str) -> bool:
        if (
            not unit.strip()
            or _TRIVIAL_LOOP_UNIT_RE.fullmatch(unit)
            or _LOOP_NUMERIC_PUNCT_ONLY_RE.fullmatch(unit)
            or _is_structured_data_unit(unit)
        ):
            return False
        return _alpha_cjk_count(unit, strip_json_literals=True) >= 4

    def feed_plain_batch(
        self,
        token_ids,
        text: str,
        *,
        state: str = "content",
        check_cycles: bool = True,
    ) -> LoopHit | None:
        """Feed a plain-text fast-path batch (eliminating the fast_path_ok() blind spot).

        Checks L1 (`single_token_run`) on every token and L2 (`exact_token_cycle`) every
        `CHECK_STRIDE` tokens in O(1) amortized time."""
        if state not in _REASONING_STATES and state not in _CONTENT_AND_CALL_STATES:
            return None
        if self._last_phase is not None and (
            (self._last_phase in _REASONING_STATES) != (state in _REASONING_STATES)
        ):
            self.reset()
        self._last_phase = state

        if text:
            self._append_text(text)

        stride = self._check_stride
        for tid in token_ids:
            l1 = self._update_run(tid, state)
            if l1 is not None:
                return l1
            self._append_id(tid)
            self._since_check += 1
            if check_cycles and self._since_check >= stride:
                self._since_check = 0
                hit = self._check_token_cycle(state)
                if hit is not None:
                    return hit
        return None

    record_plain_batch = feed_plain_batch

    def check_single_token_run(self, token_id: int, *, state: str) -> LoopHit | None:
        """Advance L1 single-token run tracker before emitting the token to the client."""
        return self._update_run(token_id, state)

    def feed(
        self,
        token_id: int,
        piece: str,
        *,
        state: str,
        malformed_tool: bool = False,
        check_run: bool = True,
        check_cycles: bool = True,
    ) -> LoopHit | None:
        """Feed one generated token and its decoded piece across any generation phase."""
        if state not in _REASONING_STATES and state not in _CONTENT_AND_CALL_STATES:
            return None
        if self._last_phase is not None and (
            (self._last_phase in _REASONING_STATES) != (state in _REASONING_STATES)
        ):
            self.reset()
        self._last_phase = state

        if check_run:
            l1 = self._update_run(token_id, state)
            if l1 is not None:
                return l1

        self._append_id(token_id)
        if piece:
            self._append_text(piece)

        if state in _CONTENT_AND_CALL_STATES and self._enable_content_guard:
            if malformed_tool:
                self.has_malformed_tool = True
            elif ">" in piece and "<tool_call>" in self._text[-96:].lower():
                if _MALFORMED_TOOL_OPEN_RE.search(self._text[-96:]):
                    self.has_malformed_tool = True

            # L3a: nested structural-tag storms inside an unclosed tool call after malformed markup
            if state in _CALL_STATES:
                if not self._in_call:
                    self._in_call = True
                    self._saw_nested_struct = False
                    self._call_tail = ""
                    self._nested_think_closers = 0
                    self._nested_tool_opens = 0
                elif piece:
                    prev_tail = self._call_tail
                    combined = prev_tail + piece
                    if ">" in piece:
                        cut = len(prev_tail)
                        thinks_added = sum(1 for m in _NESTED_THINK_CLOSE_RE.finditer(combined) if m.end() > cut)
                        opens_added = sum(1 for m in _NESTED_TOOL_OPEN_RE.finditer(combined) if m.end() > cut)
                        if thinks_added or opens_added:
                            self._saw_nested_struct = True
                        if self.has_malformed_tool:
                            self._nested_think_closers += thinks_added
                            self._nested_tool_opens += opens_added
                            if (
                                self._nested_think_closers >= DEGENERATE_NESTED_TAG_LIMIT
                                and self._nested_tool_opens >= DEGENERATE_NESTED_TAG_LIMIT
                            ):
                                return self._emit(LoopHit(
                                    level="L3",
                                    kind="structural_tag_storm",
                                    phase=state,
                                    period=0,
                                    span=self._nested_think_closers + self._nested_tool_opens,
                                    detail=(
                                        f"nested_malformed_tool_loop("
                                        f"thinks={self._nested_think_closers},calls={self._nested_tool_opens})"
                                    ),
                                ))
                    self._call_tail = combined[-32:]
            elif self._in_call:
                self._in_call = False
                self._saw_nested_struct = False
                self._call_tail = ""
                self._nested_think_closers = 0
                self._nested_tool_opens = 0

            # L3b: consecutive orphan / malformed structural tags (immediate check on '>')
            if ">" in piece:
                tag_run = trailing_orphan_structural_tags(self._text, DEGENERATE_ORPHAN_TAG_LIMIT)
                if tag_run >= DEGENERATE_ORPHAN_TAG_LIMIT:
                    return self._emit(LoopHit(
                        level="L3",
                        kind="structural_tag_storm",
                        phase=state,
                        period=0,
                        span=tag_run,
                        detail=f"orphan_structural_tags({tag_run})",
                    ))

        self._since_check += 1
        force_tag_check = bool(
            state in _CONTENT_AND_CALL_STATES
            and self._enable_content_guard
            and (">" in piece or self.has_malformed_tool or self._saw_nested_struct)
        )
        if check_cycles and (self._since_check >= self._check_stride or force_tag_check):
            if self._since_check >= self._check_stride:
                self._since_check = 0
            hit = self._check_token_cycle(state)
            if hit is not None:
                return hit
        return None

    def check_reasoning_prose(self, reasoning_text: str, *, wrap_mode: bool = True) -> tuple[LoopHit | None, float, float]:
        """L4 reasoning prose loop check (passage repetition + short-line hesitation).

        Returns `(hit_or_None, repeat_coverage, hesitation_score)`."""
        repeat_coverage = reasoning_repeat_coverage(reasoning_text)
        hesitation_score = reasoning_hesitation_score(reasoning_text) if wrap_mode else 0.0
        if repeat_coverage >= LOOP_COVERAGE or (wrap_mode and hesitation_score >= LOOP_HESITATION_THRESHOLD):
            hit = self._emit(LoopHit(
                level="L4",
                kind="reasoning_prose_loop",
                phase="reasoning",
                period=0,
                coverage=repeat_coverage,
                hesitation=hesitation_score,
                detail=f"ngram={repeat_coverage:.3f},hesitation={hesitation_score:.3f}",
            ))
            return hit, repeat_coverage, hesitation_score
        return None, repeat_coverage, hesitation_score


# ------------------------------------------------------------------ server & config helpers
def set_pen_from_orig_len(cancel, orig_len: int | None) -> None:
    """Attach or clear continuation `pen_from` origin prompt length on `cancel` without mutating sampling dicts."""
    if cancel is None:
        return
    try:
        setattr(cancel, "_strata_pen_from", orig_len)
        setattr(cancel, "_strata_pen_from_orig_len", orig_len)
    except (AttributeError, TypeError):
        pass


def resolve_think_end_id(tok, think_end: str | None, *, call_format: str = "function", parser_cls=None) -> int | None:
    """Resolve the tokenizer's single dedicated token ID for `think_end` (e.g. `</think>`, `</think:opensource>`,
    `<channel|>`, `[/THINK]`).

    Returns None when the tokenizer does not map `think_end` to a single dedicated token, or for
    multi-purpose channel-delimiter parsers (Inkling, Muse Glimmer)."""
    if not think_end or call_format in ("inkling", "muse_glimmer"):
        return None
    if parser_cls is not None and getattr(parser_cls, "__name__", "") in (
        "InklingOutputParser",
        "MuseGlimmerOutputParser",
    ):
        return None
    if tok is None or not hasattr(tok, "encode"):
        return None
    try:
        end_ids = tok.encode(think_end, parse_special=True)
    except Exception:
        return None
    if len(end_ids) != 1:
        return None
    tid = int(end_ids[0])
    specials = getattr(tok, "special_tokens", None)
    if isinstance(specials, dict):
        return tid if specials.get(think_end) == tid else None
    return tid


def normalize_reasoning_loop_recovery(cfg: dict):
    """Resolve config `reasoning_loop_recovery`.

    Default is `"wrap"`. Explicit `false` / `"off"` disables it; `"abort"` aliases `"stop"`;
    `true` aliases legacy `"recover"`. Anything else raises ValueError."""
    loops = cfg.get("reasoning_loop_recovery", "wrap")
    if loops is True:
        return "recover"
    if loops is False or loops == "off":
        return False
    if loops == "abort":
        return "stop"
    if loops in ("stop", "recover", "wrap"):
        return loops
    raise ValueError(
        f'"reasoning_loop_recovery" must be false, "off", "stop", "abort", "recover" or "wrap", not {loops!r}'
    )


def prepare_recover_prompt(svc, ids, raw_ids, rec_entry, *, emb, hy4_images, n: int, max_new: int):
    """Build the low-effort recovery continuation prompt for `reasoning_loop_recovery="recover"`."""
    if emb or hy4_images or n >= max_new:
        return None
    recover_prompt = None
    used_layer1 = False
    if rec_entry is not None and rec_entry[0] == ids:
        action = rec_entry[1]
        if action == "skip":
            used_layer1 = True
        else:
            try:
                low_ids = action()
                used_layer1 = True
            except Exception:
                low_ids = None
            if low_ids is not None:
                recover_prompt = low_ids + list(raw_ids)
    if not used_layer1:
        recover_prompt = focused_recovery_prompt(svc.tok, ids, raw_ids)
    ctx_now = svc.reported_ctx()
    if recover_prompt is not None and ctx_now > CTX_SLACK and len(recover_prompt) >= ctx_now - CTX_SLACK:
        recover_prompt = None
    return recover_prompt


def apply_recover_sampling(sampling: dict | None) -> dict | None:
    """Raise only temperature (>= 1.0) and presence_penalty (>= 1.5) for recovery without mutating caller dict."""
    want = (
        max(1.0, float((sampling or {}).get("temperature") or 0)),
        max(1.5, float((sampling or {}).get("presence_penalty") or 0)),
    )
    if want != tuple(float((sampling or {}).get(k) or 0) for k in ("temperature", "presence_penalty")):
        return {**(sampling or {}), "temperature": want[0], "presence_penalty": want[1]}
    return sampling


def build_wrap_text(
    call_format: str,
    parser,
    force: str | None,
    tail: str,
    *,
    wrap: bool,
    compact_think: bool,
    grammar_spec,
    is_tool_grammar: bool,
    closed_with_fn,
    close_only: bool = False,
) -> str:
    """Build the continuation bridge text for thinking wrap-up, reasoning_close_retry, or forced tool-call opening
    across all model families (Qwen/DeepSeek/GLM/Gemma4/Mistral/Inkling/MuseGlimmer/Hy4)."""
    parser_name = parser.__class__.__name__
    is_inkling = call_format == "inkling" or parser_name == "InklingOutputParser"
    is_muse = call_format == "muse_glimmer" or parser_name == "MuseGlimmerOutputParser"
    if wrap or close_only:
        prefix = "" if close_only else REASONING_WRAP_UP.partition("\n" + THINK_END)[0]
        if is_inkling:
            if grammar_spec is not None and not is_tool_grammar and not force:
                return prefix + INK_END + INK_TEXT_OPEN
            return prefix + INK_END + (force or INK_MSG)
        if is_muse:
            if force and force.startswith(MUSE_START_TAG):
                return prefix + MUSE_EOM_TAG + force
            return prefix + MUSE_CLOSE_TO_USER + (force or "")
        think_end = HY4_THINK_END if parser_name == "Hy4OutputParser" else getattr(parser, "think_end", THINK_END)
        base = REASONING_CLOSE if close_only else REASONING_WRAP_UP
        return closed_with_fn(base, think_end, compact=compact_think) + (force or "")
    if is_inkling or is_muse:
        return force or ""
    return "\n" * (2 - (len(tail) - len(tail.rstrip("\n")))) + (force or "")


def feed_bridge_tokens(
    extra,
    *,
    parser,
    detok,
    cut,
    note_fn,
    raw_ids,
    n: int,
    thinking_n: int,
    st,
    rate,
    loop_guard,
    closing_reasoning: bool = False,
):
    """Feed synthetic wrap/close/force bridge tokens through the parser and reset loop_guard."""
    if closing_reasoning and parser.state in ("reasoning", "rcall") and hasattr(parser, "_reset_track"):
        parser._reset_track()
    out = []
    for t in extra:
        n += 1
        raw_ids.append(t)
        thinking_n += parser.state in ("reasoning", "rcall")
        evs = cut(parser.feed(detok.push(t), token_id=t))
        note_fn(n, evs, st, rate)
        out.extend(evs)
    loop_guard.reset()
    return n, thinking_n, out


def log_wrap_transition(
    svc,
    st,
    trace,
    loop_guard,
    *,
    n: int,
    thought: int,
    recovery_count: int,
    repeat_coverage: float,
    loop_wrap_score,
    loop_wrap_period,
    loop_wrap_hit,
    wrap_reason: str,
) -> tuple[int, str]:
    """Record wrap telemetry/history and log why thinking was wrapped up."""
    if loop_wrap_score is not None:
        recovery_count += 1
        record_loop_action_telemetry(loop_guard.telemetry, "wraps")
        svc._record_reasoning_recovery(st, trace, recovery_count, repeat_coverage, hesitation_score=loop_wrap_score)
        hit_obj = loop_wrap_hit or LoopHit(
            level="L2" if loop_wrap_period else "L4",
            kind="exact_token_cycle" if loop_wrap_period else "reasoning_prose_loop",
            phase="reasoning", period=loop_wrap_period or 0,
            coverage=repeat_coverage, hesitation=loop_wrap_score,
        )
        print(format_loop_hit_log(hit_obj, n, action="wrap"), flush=True)
    elif wrap_reason:
        print(f"[strata] thinking {wrap_reason}: wrapping up the thinking", flush=True)
        wrap_reason = ""
    else:
        print(f"[strata] thinking budget reached ({thought} tokens): wrapping up the thinking", flush=True)
    return recovery_count, wrap_reason


def format_loop_hit_log(hit: LoopHit, n: int, *, action: str, tok=None, run_tok=None) -> str:
    """Structured single-line server log message naming level, kind, phase, and period."""
    meta = f"level={hit.level} kind={hit.kind} phase={hit.phase} period={hit.period}"
    if action == "wrap":
        return (
            f"[strata] reasoning loop detected at {n} tokens ({meta}, "
            f"ngram={hit.coverage:.3f}, hesitation={hit.hesitation:.3f}): "
            'wrapping up thinking (reasoning_loop_recovery: "wrap")'
        )
    if hit.level == "L1" and tok is not None and run_tok is not None:
        return (
            f"[strata] the reply repeated one token ({tok.decode([run_tok])!r}) "
            f"{hit.span} times in a row ({meta}): ended as \"length\" (repeat_stop_tokens in "
            "strata-<model>.json; 0 turns this off). If a new request with a short prompt does the "
            "same, restart the server and report it (#606)"
        )
    if action == "stop":
        return (
            f"[strata] the thinking repeated the same passages ({meta}, coverage={hit.coverage:.3f}) at "
            f"{n} tokens: ended as \"length\" (reasoning_loop_recovery: \"stop\" in "
            "strata-<model>.json; remove it to turn this off)"
        )
    return (
        f"[strata] degenerate loop guard triggered ({hit.summary()}; {meta}) at {n} tokens: "
        'ended as "length" (STRATA_DEGENERATE_LOOP_GUARD=0 turns this off)'
    )


def record_parser_finish_totals(
    totals: dict,
    parser,
    *,
    declared: list[str],
    closest_declared_fn,
    status_lock,
) -> list[dict]:
    """Record rescued/stray/repaired/unread parser totals, emit logs, and return rejected tool metadata."""
    if parser.rescued or parser.refused:
        totals["tool_calls_from_reasoning"] = totals.get("tool_calls_from_reasoning", 0) + parser.rescued
        print(
            f"[strata] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept as "
            "reasoning (quoted, or the turn did not end on a stop)",
            flush=True,
        )
    if getattr(parser, "stray_think", 0):
        totals["stray_think_closers"] = totals.get("stray_think_closers", 0) + parser.stray_think
        print(
            f"[strata] {parser.stray_think} extra closing think tag(s) in the answer were dropped (the model wrote one "
            "while thinking, so the rest of its reasoning went out as the answer; a call after it still counts)",
            flush=True,
        )
    if getattr(parser, "stray_open", 0):
        totals["stray_call_openers"] = totals.get("stray_call_openers", 0) + parser.stray_open
        print(
            "[strata] the reply started with a <tool_call> that opened no call although thinking was off: the opener was "
            "dropped and the text after it read as reasoning (up to a closing think tag; calls in it as calls in the thinking)",
            flush=True,
        )
    if getattr(parser, "notes", None):
        totals["tool_args_repaired"] = totals.get("tool_args_repaired", 0) + len(parser.notes)
        print(
            f"[strata] {len(parser.notes)} tool call argument(s) repaired: {'; '.join(sorted(set(parser.notes)))}",
            flush=True,
        )
    rejected: list[dict] = []
    if parser.unread:
        named = getattr(parser, "unread_names", None)
        print(
            f"[strata] {parser.unread} <tool_call> block(s) in the answer did not read as a call of a declared "
            "tool and went back as text (a name the request did not declare, or a form the template does "
            "not use)"
            + (f"; the names the model wrote: {', '.join(named)}" if named else "")
            + "; the response carries them as strata_rejected_tool_calls, /metrics counts them",
            flush=True,
        )
        with status_lock:
            totals["tool_calls_unread"] = totals.get("tool_calls_unread", 0) + parser.unread
        for nm in named or []:
            entry = {"name": nm, "reason": "undeclared"}
            near = closest_declared_fn(nm, declared)
            if near:
                entry["closest_declared"] = near
            rejected.append(entry)
    return rejected
