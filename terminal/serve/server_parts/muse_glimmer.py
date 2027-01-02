"""Meta Muse Glimmer 1.5 (`muse-glimmer`) output parser and server helpers.

Extracted into `serve/server_parts/muse_glimmer.py` so `serve/server.py` and `serve/frontend.py` stay modular
and well within file-size limits while keeping all public `MUSE_*` constants and `MuseGlimmerOutputParser`
re-exported from `serve.frontend`.
"""
from __future__ import annotations

import json
import re

from serve.frontend import (
    Event,
    OutputParser,
    ToolCall,
    _held_tail,
    param_value,
    tool_arguments,
)

MUSE_START = "<|start|>"
MUSE_ASSIST_START = "<|start|>assistant"
MUSE_MESSAGE = "<|message|>"
MUSE_EOM = "<|eom|>"
MUSE_EOT = "<|eot|>"
MUSE_END_OF_TEXT = "<|end_of_text|>"
MUSE_ATEM_OPEN = "<atem:function_calls>"
MUSE_ATEM_CLOSE = "</atem:function_calls>"
MUSE_HEADER_MAX = 256
_MUSE_END_TAGS = (MUSE_EOM, MUSE_EOT, MUSE_END_OF_TEXT, MUSE_ASSIST_START)
_MUSE_COMMENTARY_HOLD_TAGS = _MUSE_END_TAGS + (MUSE_ATEM_OPEN,)
_MUSE_HDR_TO_RE = re.compile(r"^(?:<\|start\|>)?\s*(?:assistant\b\s*)?to=([^\s<>]+)\s*$")
_MUSE_ATEM_INVOKE_OPEN_RE = re.compile(r"""<atem:invoke\s+name=(?:"([^"<>]+)"|'([^'<>]+)')\s*>""")
_MUSE_ATEM_PARAM_OPEN_RE = re.compile(r"""<atem:parameter\s+name=(?:"([^"<>]+)"|'([^'<>]+)')[^>]*>""")
_MUSE_ATEM_PARAM_END = "</atem:parameter>"
_MUSE_ATEM_INVOKE_END = "</atem:invoke>"

MUSE_GLIMMER_ARCHS = frozenset(("muse-glimmer", "muse_glimmer", "museglimmer"))


def is_muse_glimmer_arch(arch) -> bool:
    """True when `arch` names the Muse Glimmer dense model family."""
    if not isinstance(arch, str):
        return False
    return arch.strip().lower() in MUSE_GLIMMER_ARCHS


def muse_glimmer_bco_split_auto(eng, info=None) -> bool:
    """Lock-and-key zero-extrapolation gate: True strictly when the engine is pure dense Muse Glimmer
    AND advertises `bco_cold_prefix_split=1` in INFO (only emitted on verified tiers with autotune on
    or explicit engine cold-prefix split opt-in). Supports MultiEngine (.engines) and SplitEngine (.decode)."""
    if info is not None:
        arch = info.get("arch") or (getattr(eng, "arch", None) if eng is not None else None)
        return is_muse_glimmer_arch(arch) and info.get("bco_cold_prefix_split") in (1, "1", True)
    if eng is None:
        return False
    raw_engines = getattr(eng, "engines", None)
    if isinstance(raw_engines, (list, tuple)) and raw_engines:
        targets = raw_engines
    else:
        dec = getattr(eng, "decode", None)
        targets = [dec] if (dec is not None and not callable(dec)) else [eng]
    eng_arch = getattr(eng, "arch", None)
    for t in targets:
        if t is None:
            return False
        t_info = getattr(t, "info", None) or {}
        arch = t_info.get("arch") or getattr(t, "arch", None) or eng_arch
        if not (is_muse_glimmer_arch(arch) and t_info.get("bco_cold_prefix_split") in (1, "1", True)):
            return False
    return bool(targets)


def coalesce_shared_prefix_allowed(eng, info: dict, raw_env: str | None) -> bool:
    """Resolve shared-prefix coalescing eligibility given an already-read `STRATA_COALESCE_SHARED_PREFIX`
    env value: explicit env wins; when unset, honors engine `coalesce_shared_prefix_auto=1` (with either
    `shared_prefix_mib>0` or `radix_prefix==1`) or pure dense Muse Glimmer `bco_cold_prefix_split=1`
    (requiring both `shared_prefix_mib>0` and `radix_prefix==1`)."""
    if raw_env is not None and raw_env.strip() != "":
        if raw_env.strip().lower() not in ("1", "true", "on", "yes"):
            return False
        return int(info.get("shared_prefix_mib") or 0) > 0 or info.get("radix_prefix") == 1
    if info.get("coalesce_shared_prefix_auto") in (1, "1", True):
        return int(info.get("shared_prefix_mib") or 0) > 0 or info.get("radix_prefix") == 1
    if not muse_glimmer_bco_split_auto(eng, info):
        return False
    return int(info.get("shared_prefix_mib") or 0) > 0 and info.get("radix_prefix") == 1


def muse_glimmer_stop_ids(tokenizer) -> set[int]:
    """Muse Glimmer uses `<|eom|>` between internal messages (`to=self` -> `to=user` / parallel tool calls);
    ONLY `<|eot|>` and `<|end_of_text|>` stop generation. Never put `<|eom|>` in stop_ids or engine.eos_ids."""
    special = getattr(tokenizer, "special_ids", None) or {}
    stop_ids = {
        special[k]
        for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id")
        if k in special
    }
    if not stop_ids and special.get("eos") is not None:
        stop_ids = {int(special["eos"])}
    for end in (MUSE_EOT, MUSE_END_OF_TEXT):
        ids = tokenizer.encode(end, parse_special=True)
        if len(ids) == 1:
            stop_ids.add(ids[0])
    if "tokenizer.ggml.eom_token_id" in special:
        stop_ids.discard(special["tokenizer.ggml.eom_token_id"])
    eom_ids = tokenizer.encode(MUSE_EOM, parse_special=True)
    if len(eom_ids) == 1:
        stop_ids.discard(eom_ids[0])
    return stop_ids


def normalize_muse_glimmer_effort(kwargs: dict, off: bool) -> None:
    """Muse Glimmer's chat_template.jinja raises unless reasoning_effort is in ('low', 'medium', 'high', 'xhigh')."""
    if off:
        kwargs["reasoning_effort"] = "low"
        return
    if "reasoning_effort" not in kwargs:
        return
    raw = kwargs["reasoning_effort"]
    if raw is None:
        kwargs.pop("reasoning_effort", None)
        return
    eff = str(raw).strip().lower()
    if eff in ("low", "medium", "high", "xhigh"):
        kwargs["reasoning_effort"] = eff
    elif eff in ("none", "off", "minimal", "disabled", "false"):
        kwargs["reasoning_effort"] = "low"
    elif eff in ("max", "maximum"):
        kwargs["reasoning_effort"] = "xhigh"
    else:
        kwargs.pop("reasoning_effort", None)


def normalize_muse_tool_args(messages):
    """Muse Glimmer's chat_template.jinja requires every assistant tool_call.function.arguments to be a dict.
    HTTP routes already normalize via frontend.tool_arguments; this also protects direct render/encode callers."""
    out = None
    for idx, m in enumerate(messages):
        tcs = m.get("tool_calls") if isinstance(m, dict) else None
        if not tcs:
            if out is not None:
                out.append(m)
            continue
        changed = False
        new_tcs = []
        for c in tcs:
            fn = c.get("function") if isinstance(c, dict) else None
            if isinstance(fn, dict) and not isinstance(fn.get("arguments"), dict):
                changed = True
                new_tcs.append({**c, "function": {**fn, "arguments": tool_arguments(fn.get("arguments"))}})
            else:
                new_tcs.append(c)
        if changed:
            if out is None:
                out = list(messages[:idx])
            out.append({**m, "tool_calls": new_tcs})
        elif out is not None:
            out.append(m)
    return out if out is not None else messages


def _muse_header_prefix_ok(s: str) -> bool:
    """True while `s` can still grow into a Muse Glimmer header (`[optional <|start|>assistant] to=RECIP<|message|>`)."""
    if "\n" in s or "\r" in s or len(s) > MUSE_HEADER_MAX:
        return False
    t = s.lstrip(" \t")
    if not t:
        return True
    if t.startswith(MUSE_START):
        t = t[len(MUSE_START):].lstrip(" \t")
        if not t:
            return True
    elif MUSE_START.startswith(t):
        return True
    if t.startswith("assistant"):
        rest = t[len("assistant"):]
        if not rest:
            return True
        if rest[0] in " \t":
            t = rest.lstrip(" \t")
            if not t:
                return True
        elif MUSE_MESSAGE.startswith(rest):
            return True
        else:
            return False
    elif "assistant".startswith(t):
        return True
    if t.startswith("to="):
        return True
    if "to=".startswith(t):
        return True
    if MUSE_MESSAGE.startswith(t):
        return True
    return False


def _muse_find_param_end(body: str, start: int) -> int:
    """Index of the `</atem:parameter>` closing the parameter value starting at `start` (tolerating literal
    `</atem:parameter>` inside a string value unless followed by the next parameter/invoke close)."""
    pos = start
    while True:
        at = body.find(_MUSE_ATEM_PARAM_END, pos)
        if at < 0:
            return -1
        tail = body[at + len(_MUSE_ATEM_PARAM_END):].lstrip()
        if not tail or tail.startswith("<atem:parameter") or tail.startswith(_MUSE_ATEM_INVOKE_END):
            return at
        pos = at + len(_MUSE_ATEM_PARAM_END)


class MuseGlimmerOutputParser(OutputParser):
    """The parser for Meta Muse Glimmer 1.5 ATEM replies.

    The prompt ends with `<|start|>assistant`, so the first block begins directly with ` to=<recipient><|message|>...`
    (an optional `<|start|>assistant` prefix is also accepted).  Subsequent blocks in the same turn are separated by
    `<|eom|><|start|>assistant to=<recipient><|message|>...`, and the turn ends at `<|eot|>` or `<|end_of_text|>`:
      * `to=self` -> `Event("reasoning", ...)` (streamed incrementally without buffering)
      * `to=user` -> `Event("content", ...)` (literal `<atem:function_calls>` stays content)
      * `to=commentary` -> streams `Event("content", ...)` incrementally while scanning for embedded
        `<atem:function_calls>...</atem:function_calls>` blocks (unless `plain_content=True`)
      * `to=<tool_name>` with `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`
        -> `ToolCall` events (multiple invokes, consecutive ATEM blocks, dotted namespace normalization against declared
        tools, and consecutive `<|eom|>` tool blocks supported; malformed or undeclared calls fall back cleanly to
        `Event("content", ...)`)."""

    STATES = {"between": "content", "header": "header", "reasoning": "reasoning", "content": "text", "call": "call"}

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False,
                 call_format: str = "muse_glimmer", opened: bool = False, compact_think: bool = False,
                 plain_content: bool = False, think_end_id: int | None = None):
        self.mode = "content" if opened else "header"
        self.recipient = ""
        self._commentary_lead = False
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=False,
                         declared_only=declared_only, deferred=deferred, call_format="function", opened=False,
                         plain_content=plain_content, think_end_id=think_end_id)
        self.call_format = "muse_glimmer"
        self.buf = ""
        self.mode = "content" if opened else "header"
        self.recipient = ""
        self._commentary_lead = False

    @property
    def state(self) -> str:
        mode = getattr(self, "mode", None)
        return self.STATES[mode] if mode is not None else self._state

    @state.setter
    def state(self, value: str) -> None:
        self._state = value

    @property
    def clean(self) -> bool:
        return not self.buf

    def feed(self, delta: str, *, token_id: int | None = None) -> list[Event]:
        if (not self.buf and delta and self.mode in ("reasoning", "content")
                and not self._commentary_lead and "<" not in delta):
            return [Event(self.mode, delta)]
        self.buf += delta
        return self._read(False)

    def finish(self, reason: str | None = None) -> list[Event]:
        return self._read(True)

    def _emit_calls(self, calls: list[ToolCall]) -> list[Event]:
        out: list[Event] = []
        for call in calls:
            if self.stream_tools:
                out.append(Event("tool_start", call=call))
                out.append(Event("tool_args", json.dumps(call.arguments, ensure_ascii=False), call=call))
            out.append(Event("tool_call", call=call))
        return out

    def _resolve_atem_name(self, raw_name: str) -> str:
        """Resolve an ATEM invoke name against declared tools and aliases, including dotted namespace forms."""
        raw_name = raw_name.strip()
        if not raw_name:
            return ""
        if raw_name in self.schemas:
            return raw_name
        aliased = self.aliases.get(raw_name)
        if aliased and self._callable(aliased):
            return aliased
        if "." in raw_name and self.schemas:
            head, _ = raw_name.split(".", 1)
            last = raw_name.rsplit(".", 1)[-1]
            head_name = (head if head in self.schemas else self.aliases.get(head, "")) if head else ""
            last_name = (last if last in self.schemas else self.aliases.get(last, "")) if last else ""
            if head_name and last_name:
                if head_name == last_name:
                    return head_name
                if self.recipient == head or self.recipient == head_name:
                    return head_name
                return last_name
            if last_name:
                return last_name
            if head_name:
                return head_name
        if self._callable(raw_name):
            return raw_name
        return ""

    def _parse_single_atem_inner(self, inner: str) -> list[ToolCall] | None:
        """Parse the `<atem:invoke>...</atem:invoke>` entries inside one `<atem:function_calls>` block."""
        calls: list[ToolCall] = []
        pos = 0
        while pos < len(inner):
            ws = inner[pos:].lstrip()
            if not ws:
                break
            pos = len(inner) - len(ws)
            m_inv = _MUSE_ATEM_INVOKE_OPEN_RE.match(inner, pos)
            if not m_inv:
                return None
            raw_name = m_inv.group(1) if m_inv.group(1) is not None else m_inv.group(2)
            name = self._resolve_atem_name(raw_name)
            if not name:
                return None
            inv_start = m_inv.end()
            # Scan parameters inside this invoke until </atem:invoke>
            args: dict[str, object] = {}
            p_pos = inv_start
            props = {}
            schema = self.schemas.get(name) or {}
            params_obj = schema.get("parameters")
            if isinstance(params_obj, dict) and isinstance(params_obj.get("properties"), dict):
                props = params_obj["properties"]
            closed_inv = False
            while p_pos < len(inner):
                rest = inner[p_pos:].lstrip()
                p_pos = len(inner) - len(rest)
                if inner.startswith(_MUSE_ATEM_INVOKE_END, p_pos):
                    pos = p_pos + len(_MUSE_ATEM_INVOKE_END)
                    closed_inv = True
                    break
                m_par = _MUSE_ATEM_PARAM_OPEN_RE.match(inner, p_pos)
                if not m_par:
                    return None
                key = (m_par.group(1) if m_par.group(1) is not None else m_par.group(2)).strip()
                val_start = m_par.end()
                val_end = _muse_find_param_end(inner, val_start)
                if val_end < 0:
                    return None
                val_str = inner[val_start:val_end]
                prop = props.get(key)
                declared = prop.get("type") if isinstance(prop, dict) else None
                args[key] = param_value(val_str, declared)
                p_pos = val_end + len(_MUSE_ATEM_PARAM_END)
            if not closed_inv:
                return None
            calls.append(ToolCall(name, args))
        return calls or None

    def _parse_atem_block(self, body: str) -> list[Event]:
        """Parse one or more ATEM `<atem:function_calls>...</atem:function_calls>` blocks, or fall back to content."""
        if not body:
            return []
        out: list[Event] = []
        cursor = 0
        while cursor < len(body):
            start = body.find(MUSE_ATEM_OPEN, cursor)
            if start < 0:
                tail = body[cursor:]
                if cursor == 0 or tail.strip():
                    out.append(Event("content", tail))
                break
            end = body.find(MUSE_ATEM_CLOSE, start + len(MUSE_ATEM_OPEN))
            if end < 0:
                out.append(Event("content", body[cursor:]))
                break
            inner = body[start + len(MUSE_ATEM_OPEN):end]
            calls = self._parse_single_atem_inner(inner)
            block_end = end + len(MUSE_ATEM_CLOSE)
            if not calls:
                out.append(Event("content", body[cursor:block_end]))
                cursor = block_end
                continue
            before = body[cursor:start]
            if before.strip():
                out.append(Event("content", before))
            out.extend(self._emit_calls(calls))
            cursor = block_end
        return out

    @staticmethod
    def _find_block_end(s: str, start: int = 0) -> tuple[int, str] | None:
        best_at = -1
        best_tag = ""
        for tag in _MUSE_END_TAGS:
            at = s.find(tag, start)
            if at >= 0 and (best_at < 0 or at < best_at):
                best_at, best_tag = at, tag
        return (best_at, best_tag) if best_at >= 0 else None

    def _fallback_header_to_content(self, out: list[Event]) -> None:
        self.recipient = ""
        self._commentary_lead = False
        if self.buf.startswith(MUSE_ASSIST_START):
            out.append(Event("content", MUSE_ASSIST_START))
            self.buf = self.buf[len(MUSE_ASSIST_START):]
        self.mode = "content"

    def _read(self, final: bool) -> list[Event]:
        out: list[Event] = []
        while True:
            s = self.buf
            if not s:
                return out

            if self.mode == "between":
                if s.startswith(MUSE_EOM):
                    self.buf = s[len(MUSE_EOM):]
                    continue
                if s.startswith(MUSE_EOT):
                    self.buf = s[len(MUSE_EOT):]
                    continue
                if s.startswith(MUSE_END_OF_TEXT):
                    self.buf = s[len(MUSE_END_OF_TEXT):]
                    continue
                if s[0].isspace():
                    self.buf = s.lstrip()
                    continue
                if not final and _held_tail(s, (MUSE_EOM, MUSE_EOT, MUSE_END_OF_TEXT)) == len(s):
                    return out
                self.recipient = ""
                self._commentary_lead = False
                self.mode = "header"
                continue

            if self.mode == "header":
                if s.startswith(MUSE_EOM):
                    self.buf = s[len(MUSE_EOM):]
                    self.recipient = ""
                    self._commentary_lead = False
                    self.mode = "between"
                    continue
                if s.startswith(MUSE_EOT):
                    self.buf = s[len(MUSE_EOT):]
                    self.recipient = ""
                    self._commentary_lead = False
                    self.mode = "between"
                    continue
                if s.startswith(MUSE_END_OF_TEXT):
                    self.buf = s[len(MUSE_END_OF_TEXT):]
                    self.recipient = ""
                    self._commentary_lead = False
                    self.mode = "between"
                    continue
                msg_at = s.find(MUSE_MESSAGE)
                end_hit = self._find_block_end(s, len(MUSE_START) if s.startswith(MUSE_START) else 0)
                if end_hit is not None and (msg_at < 0 or end_hit[0] < msg_at):
                    # A block terminator arrived before <|message|>: not a header, fall back to content.
                    self._fallback_header_to_content(out)
                    continue
                if msg_at >= 0:
                    hdr = s[:msg_at]
                    m = _MUSE_HDR_TO_RE.match(hdr)
                    if m:
                        recip = m.group(1)
                        self.recipient = recip
                        self._commentary_lead = (recip == "commentary") and not self.plain_content
                        self.buf = s[msg_at + len(MUSE_MESSAGE):]
                        if recip == "self":
                            self.mode = "reasoning"
                        elif recip in ("user", "commentary"):
                            self.mode = "content"
                        else:
                            self.mode = "call"
                        continue
                    stripped_hdr = hdr.strip()
                    if stripped_hdr in ("", "assistant", MUSE_START, MUSE_ASSIST_START):
                        self.recipient = "user"
                        self._commentary_lead = False
                        self.buf = s[msg_at + len(MUSE_MESSAGE):]
                        self.mode = "content"
                        continue
                    self._fallback_header_to_content(out)
                    continue
                if not final and _muse_header_prefix_ok(s):
                    return out
                if final and s.strip() in ("", MUSE_START, MUSE_ASSIST_START):
                    self.buf = ""
                    return out
                self._fallback_header_to_content(out)
                continue

            if self.mode == "call":
                scan_from = 0
                unclosed_open = False
                end_hit = None
                while True:
                    block_end = self._find_block_end(s, scan_from)
                    open_at = s.find(MUSE_ATEM_OPEN, scan_from)
                    if open_at < 0 or (block_end is not None and block_end[0] < open_at):
                        end_hit = block_end
                        break
                    close_at = s.find(MUSE_ATEM_CLOSE, open_at + len(MUSE_ATEM_OPEN))
                    if close_at < 0:
                        unclosed_open = True
                        break
                    scan_from = close_at + len(MUSE_ATEM_CLOSE)

                if unclosed_open:
                    # No </atem:function_calls> yet: wait unless a hard turn/message transition closes a broken call.
                    eom_next = s.find(MUSE_EOM + MUSE_ASSIST_START, scan_from)
                    eot_at = s.find(MUSE_EOT, scan_from)
                    eof_at = s.find(MUSE_END_OF_TEXT, scan_from)
                    hard = [i for i in (eom_next, eot_at, eof_at) if i >= 0]
                    if hard:
                        at = min(hard)
                        tag = (MUSE_EOM if at == eom_next else MUSE_EOT if at == eot_at else MUSE_END_OF_TEXT)
                        end_hit = (at, tag)
                    elif not final:
                        return out
                    else:
                        end_hit = self._find_block_end(s, scan_from)
                elif end_hit is None and not final:
                    return out

                if end_hit is None:
                    out.extend(self._parse_atem_block(s))
                    self.buf = ""
                    self.recipient = ""
                    self._commentary_lead = False
                    self.mode = "between"
                    return out
                at, tag = end_hit
                out.extend(self._parse_atem_block(s[:at]))
                self.recipient = ""
                self._commentary_lead = False
                if tag == MUSE_ASSIST_START:
                    self.buf = s[at:]
                    self.mode = "header"
                else:
                    self.buf = s[at + len(tag):]
                    self.mode = "between"
                continue

            # mode in ("reasoning", "content")
            end_hit = self._find_block_end(s)
            if not self.plain_content and self.mode == "content" and self.recipient == "commentary":
                atem_at = s.find(MUSE_ATEM_OPEN)
                if atem_at >= 0 and (end_hit is None or atem_at < end_hit[0]):
                    if atem_at > 0 and (not self._commentary_lead or s[:atem_at].strip()):
                        out.append(Event("content", s[:atem_at]))
                    self._commentary_lead = False
                    self.buf = s[atem_at:]
                    self.mode = "call"
                    continue
                if end_hit is None:
                    if final:
                        out.append(Event("content", s))
                        self.buf = ""
                        self._commentary_lead = False
                        return out
                    hold = _held_tail(s, _MUSE_COMMENTARY_HOLD_TAGS)
                    emit = s[:len(s) - hold]
                    if self._commentary_lead and not emit.strip():
                        return out
                    if emit:
                        self._commentary_lead = False
                        out.append(Event("content", emit))
                    self.buf = s[len(emit):]
                    return out
            elif end_hit is None:
                if final:
                    out.append(Event(self.mode, s))
                    self.buf = ""
                    return out
                hold = _held_tail(s, _MUSE_END_TAGS)
                emit = s[:len(s) - hold]
                if emit:
                    out.append(Event(self.mode, emit))
                self.buf = s[len(emit):]
                return out
            at, tag = end_hit
            if at > 0:
                out.append(Event(self.mode, s[:at]))
            self.recipient = ""
            self._commentary_lead = False
            if tag == MUSE_ASSIST_START:
                self.buf = s[at:]
                self.mode = "header"
            else:
                self.buf = s[at + len(tag):]
                self.mode = "between"
            continue


_FRONTEND_EXPORTS = (
    "MUSE_START",
    "MUSE_ASSIST_START",
    "MUSE_MESSAGE",
    "MUSE_EOM",
    "MUSE_EOT",
    "MUSE_END_OF_TEXT",
    "MUSE_ATEM_OPEN",
    "MUSE_ATEM_CLOSE",
    "MUSE_HEADER_MAX",
    "MuseGlimmerOutputParser",
)

# If this module was imported before serve.frontend finished initializing, bind the re-exports on serve.frontend.
import serve.frontend as _frontend  # noqa: E402

if not hasattr(_frontend, "MuseGlimmerOutputParser"):
    for _name in _FRONTEND_EXPORTS:
        setattr(_frontend, _name, globals()[_name])
