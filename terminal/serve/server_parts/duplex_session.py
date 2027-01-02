"""MiniCPM-o 5.5 full-duplex 1 s TDM session orchestrator.

Pure Python 3.10+ standard library with zero new environment switches and zero edits to `serve/server.py`.
Coordinates:
  - Non-blocking duplex lease isolation on `Service` (never holds `svc.fifo` across a live session).
  - Incremental Canvas M-RoPE (`DuplexCanvasTracker`) + automatic turn-boundary `SSLIDE` compaction.
  - Elastic Vision restart + `VisionShmEntry` refcount pinning + static-screen frame deduplication.
  - Single-`SFEED` merged 2-span SVE1 staging (Vision 64 emb + Audio 10 emb) per 1 s TDM unit.
  - Dual-process `omni_audio` / `omni_acoustic` isolation + Thread-3 async acoustic pipeline (`turn_gen` barge-in).
  - Anti-HOL scheduler (Thread-1 WS Reader + Thread-2 TDM Worker + Thread-3 Acoustic Worker) with `< 50 ms` barge-in.
"""
from __future__ import annotations

import collections
import contextlib
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import uuid

from serve.server_parts.duplex_acoustic import (
    AcousticJob,
    DuplexAcousticWorker,
    snapshot_hidden_slots,
)
from serve.server_parts.duplex_bridges import (
    BIN_TAG_AUDIO_OUT,
    BIN_TAG_AUDIO_PCM16,
    BIN_TAG_TTS_PCM24K,
    BIN_TAG_VIDEO_JPEG,
    DEFAULT_AUDIO_RING_SECONDS,
    DEFAULT_MAX_NON_SPOKEN_TOKENS,
    DEFAULT_MAX_SPOKEN_TOKENS,
    DEFAULT_TTFA_BURST_AUDIO_TOKS,
    DEFAULT_TTFA_FIRST_TOKENS,
    DEFAULT_TTS_FINAL_AUDIO_TOKS,
    DEFAULT_TTS_FIRST_AUDIO_TOKS,
    DEFAULT_TTS_MAX_AUDIO_TOKS,
    DEFAULT_TTS_TEXT_EOS,
    DEFAULT_UNIT_SAMPLES,
    DuplexBusyError,
    DuplexCanvasTracker,
    DuplexError,
    DuplexProtocolError,
    DuplexTimeoutError,
    FrameDedupFilter,
    LatestFrameSlot,
    OUTPUT_SAMPLE_RATE,
    OmniCompanionBridge,
    OmniSidecarClient,
    PcmRingBuffer,
    PolyDuplexBridge,
    SgenResult,
    SgenToken,
    _T2W_REQUIRED_FILES,
    _parse_kv_fields,
    _parse_sve1_records_bytes,
    _quote_wire_path,
    _read_sve1_raw_bytes,
    _unwrap_strata_engine,
    discover_omni_paths,
    discover_t2w_dir,
    merge_sve1_sources,
    pcm16le_to_f32le,
    read_sve1_records,
    split_audio_and_acoustic_bridges,
)
from serve.server_parts.duplex_ws import (
    DEFAULT_KEEPALIVE_S,
    WsClosed,
    WsConnection,
    WsError,
    WsMessage,
    WsProtocolError,
    accept_websocket,
)
from serve.server_parts.minicpmo import Pos3dSpan

# Exact MiniCPM-o 5.5 full-duplex special token defaults (dynamically resolved against tokenizer first).
MINICPMO55_DUPLEX_TOKENS: dict[str, int] = {
    "<unit>": 248094,
    "</unit>": 248095,
    "<user_video_slot>": 248144,
    "</user_video_slot>": 248145,
    "<user_audio_slot>": 248146,
    "</user_audio_slot>": 248147,
    "<input_event_slot>": 248148,
    "</input_event_slot>": 248149,
    "<ai_spoken_slot>": 248159,
    "</ai_spoken_slot>": 248160,
    "<ai_non_spoken_slot>": 248161,
    "</ai_non_spoken_slot>": 248162,
    "<|listen|>": 248102,
    "<|speak|>": 248103,
    "<|chunk_eos|>": 248114,
    "<|turn_eos|>": 248143,
    "<|tts_pad|>": 248117,
    "<|no_action|>": 248163,
    "<|non_spoken_eos|>": 248164,
    "<image>": 248078,
    "</image>": 248079,
    "<unk>": 248077,
    "<think>": 248068,
    "</think>": 248069,
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<tool_response>": 248066,
    "</tool_response>": 248067,
}

# ChatML, multimodal, and TTS control tokens filtered from spoken output.
_EXTRA_CONTROL_TOKENS: dict[str, int] = {
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|vision_pad|>": 248055,
    "<|image_pad|>": 248056,
    "<|video_pad|>": 248057,
    "<|audio_start|>": 248070,
    "<|audio_end|>": 248071,
    "<tts_pad>": 248072,
    "<tts_text_bos>": 248073,
    "<tts_text_eod>": 248074,
    "<tts_text_bos_single>": 248075,
    "<|audio_pad|>": 248076,
    "<|audio|>": 248096,
    "<|spk_bos|>": 248097,
    "<|spk|>": 248098,
    "<|spk_eos|>": 248099,
    "<|tts_bos|>": 248100,
    "<|tts_eos|>": 248101,
    "<|interrupt|>": 248104,
    "<|vad_start|>": 248105,
    "<|vad_end|>": 248106,
    "<|chunk_bos|>": 248113,
    "<|chunk_tts_bos|>": 248115,
    "<|chunk_tts_eos|>": 248116,
}

_SLOT_BOUNDARY_KEYS: tuple[str, ...] = (
    "<unit>",
    "</unit>",
    "<user_video_slot>",
    "</user_video_slot>",
    "<user_audio_slot>",
    "</user_audio_slot>",
    "<input_event_slot>",
    "</input_event_slot>",
    "<ai_spoken_slot>",
    "</ai_spoken_slot>",
    "<ai_non_spoken_slot>",
    "</ai_non_spoken_slot>",
)

_SPOKEN_EXTRA_BAN_KEYS: tuple[str, ...] = (
    "<|tts_pad|>",
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|tts_bos|>",
    "<|tts_eos|>",
    "<|chunk_tts_bos|>",
    "<|chunk_tts_eos|>",
)

_CONTROL_TAG_RE = re.compile(
    r"<\|(?:endoftext|im_start|im_end|tts_bos|tts_eos|tts_pad|"
    r"chunk_bos|chunk_eos|chunk_tts_bos|chunk_tts_eos|turn_eos|"
    r"listen|speak|spk_bos|spk|spk_eos|"
    r"audio|audio_start|audio_end|audio_pad|"
    r"vision_start|vision_end|vision_pad|image_pad|video_pad|"
    r"vad_start|vad_end|interrupt|no_action|non_spoken_eos|timbre_\d+)\|>"
)
_CONTROL_TAG_PARTIAL_RE = re.compile(r"(?:<|<\|[a-z0-9_]{0,24}|<\|[a-z0-9_]{1,23}\|)$")

_STATE_INIT_LOCK = threading.Lock()
_WS_BURST_MAX_FRAMES = 16
_WS_AUDIO_COALESCE_S = 0.005


# ------------------------------------------------------------------ non-blocking duplex lease on Service

_DUPLEX_BLOCKED_POST_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/messages",
    "/v1/responses",
    "/unload",
    "/load",
    "/v1/unload",
    "/v1/load",
    "/v1/vram",
    "/v1/cache/flush",
})


def is_duplex_blocked_post_path(path: str) -> bool:
    """Return True for HTTP POST routes that mutate or use the engine pipe/lifecycle."""
    return (
        path in _DUPLEX_BLOCKED_POST_PATHS
        or path.startswith("/slots/")
        or path.startswith("/api/models/")
    )


def _ensure_duplex_attrs(svc: Any) -> threading.Lock:
    lock = getattr(svc, "_duplex_lock", None)
    if lock is not None:
        return lock
    with _STATE_INIT_LOCK:
        lock = getattr(svc, "_duplex_lock", None)
        if lock is None:
            lock = threading.Lock()
            setattr(svc, "_duplex_lock", lock)
            if not hasattr(svc, "_duplex_active"):
                setattr(svc, "_duplex_active", False)
            if not hasattr(svc, "_duplex_http_inflight"):
                setattr(svc, "_duplex_http_inflight", 0)
    return lock


def is_duplex_active(svc: Any) -> bool:
    """Fast lock-free check used by `http_handler.py` to fail concurrent HTTP inference/control with 503."""
    return bool(getattr(svc, "_duplex_active", False))


def enter_http_admission(svc: Any) -> bool:
    """Atomically admit an HTTP engine/control request iff no full-duplex session is active (prevents TOCTOU)."""
    lock = _ensure_duplex_attrs(svc)
    with lock:
        if getattr(svc, "_duplex_active", False):
            return False
        setattr(svc, "_duplex_http_inflight", int(getattr(svc, "_duplex_http_inflight", 0)) + 1)
        return True


def leave_http_admission(svc: Any) -> None:
    """Release an HTTP engine/control admission slot."""
    lock = _ensure_duplex_attrs(svc)
    with lock:
        cur = int(getattr(svc, "_duplex_http_inflight", 0))
        setattr(svc, "_duplex_http_inflight", max(0, cur - 1))


def touch_duplex_activity(svc: Any) -> None:
    """Refresh `svc.last_request_at` so `Service.unload(idle_for=...)` never kills an active duplex engine."""
    if svc is not None and hasattr(svc, "last_request_at"):
        svc.last_request_at = time.time()


def _release_duplex_vision_defer(svc: Any) -> None:
    """Release the duplex lease's elastic-vision pin (idempotent)."""
    if svc is None:
        return
    status_lock = getattr(svc, "status_lock", None)
    with (status_lock if status_lock is not None else contextlib.nullcontext()):
        if getattr(svc, "_duplex_owned_vision_defer", False):
            setattr(svc, "_duplex_owned_vision_defer", False)
            if hasattr(svc, "_vision_deferred_depth"):
                svc._vision_deferred_depth = max(0, int(getattr(svc, "_vision_deferred_depth", 0) or 0) - 1)
            vcond = getattr(svc, "_vision_cond", None)
            if vcond is not None:
                vcond.notify_all()


def acquire_duplex_lease(svc: Any) -> bool:
    """Atomically claim the single full-duplex lease on `svc` iff no duplex or HTTP engine request is inflight."""
    lock = _ensure_duplex_attrs(svc)
    with lock:
        if getattr(svc, "_duplex_active", False) or int(getattr(svc, "_duplex_http_inflight", 0)) > 0:
            return False
        setattr(svc, "_duplex_active", True)

    now = time.time()
    status_lock = getattr(svc, "status_lock", None)
    status = getattr(svc, "status", None)
    with (status_lock if status_lock is not None else contextlib.nullcontext()):
        if isinstance(status, dict):
            cur = status.get("busy", 0)
            status["busy"] = (int(cur) if isinstance(cur, (bool, int)) else 0) + 1
            if not status.get("started"):
                status["started"] = now
                setattr(svc, "_duplex_owned_started", True)
            if not status.get("phase"):
                status["phase"] = "duplex"
                setattr(svc, "_duplex_owned_phase", True)
        if hasattr(svc, "_vision_deferred_depth") and not getattr(svc, "_duplex_owned_vision_defer", False):
            svc._vision_deferred_depth = int(getattr(svc, "_vision_deferred_depth", 0) or 0) + 1
            setattr(svc, "_duplex_owned_vision_defer", True)
        touch_duplex_activity(svc)
    return True


def release_duplex_lease(svc: Any) -> None:
    """Release the full-duplex lease on `svc` and restore `svc.status['busy']`."""
    lock = _ensure_duplex_attrs(svc)
    was_active = False
    with lock:
        was_active = bool(getattr(svc, "_duplex_active", False))
        setattr(svc, "_duplex_active", False)

    if was_active:
        status_lock = getattr(svc, "status_lock", None)
        status = getattr(svc, "status", None)
        with (status_lock if status_lock is not None else contextlib.nullcontext()):
            if isinstance(status, dict):
                cur = status.get("busy", 0)
                nxt = max(0, (int(cur) if isinstance(cur, (bool, int)) else 0) - 1)
                status["busy"] = False if nxt == 0 else nxt
                if nxt == 0:
                    if getattr(svc, "_duplex_owned_started", False):
                        status.pop("started", None)
                        setattr(svc, "_duplex_owned_started", False)
                    if getattr(svc, "_duplex_owned_phase", False):
                        status.pop("phase", None)
                        setattr(svc, "_duplex_owned_phase", False)
            if getattr(svc, "_duplex_owned_vision_defer", False):
                setattr(svc, "_duplex_owned_vision_defer", False)
                if hasattr(svc, "_vision_deferred_depth"):
                    svc._vision_deferred_depth = max(0, int(getattr(svc, "_vision_deferred_depth", 0) or 0) - 1)
                vcond = getattr(svc, "_vision_cond", None)
                if vcond is not None:
                    vcond.notify_all()
            touch_duplex_activity(svc)


def _with_brief_fifo(svc: Any, fn: Callable[[], Any], *, timeout_s: float = 5.0) -> Any:
    """Bracket a brief `SOPEN` / `SCLOSE` transition with `svc.fifo` without holding it across the session."""
    fifo = getattr(svc, "fifo", None)
    if fifo is None:
        return fn()
    acquired = fifo.acquire(timeout=timeout_s)
    if not acquired:
        raise DuplexBusyError("engine busy while opening or closing duplex session")
    try:
        return fn()
    finally:
        fifo.release()


# ------------------------------------------------------------------ token resolution, decoder & tool parser


def _tok_encode(tokenizer: Any, text: str, *, parse_special: bool = True) -> list[int]:
    if not text or tokenizer is None:
        return []
    try:
        return [int(t) for t in tokenizer.encode(text, parse_special=parse_special)]
    except TypeError:
        return [int(t) for t in tokenizer.encode(text)]


@dataclass(frozen=True)
class DuplexTokenMap:
    ids: dict[str, int]
    control_ids: frozenset[int]
    spoken_stop_ids: tuple[int, ...]
    spoken_ban_ids: tuple[int, ...]
    non_spoken_stop_ids: tuple[int, ...]
    pad_id: int

    def __getitem__(self, key: str) -> int:
        return self.ids[key]


def resolve_duplex_tokens(tokenizer: Any = None) -> DuplexTokenMap:
    """Resolve MiniCPM-o 5.5 duplex special tokens dynamically from `tokenizer`, falling back to defaults."""
    resolved: dict[str, int] = {}
    for table in (MINICPMO55_DUPLEX_TOKENS, _EXTRA_CONTROL_TOKENS):
        for tok_str, default_id in table.items():
            tid = default_id
            if tokenizer is not None:
                try:
                    enc = _tok_encode(tokenizer, tok_str, parse_special=True)
                    if len(enc) == 1:
                        tid = int(enc[0])
                except Exception:
                    tid = default_id
            resolved[tok_str] = tid

    control_set: set[int] = set(resolved.values())
    if tokenizer is not None:
        for attr in ("special_tokens", "special_ids"):
            mapping = getattr(tokenizer, attr, None)
            if isinstance(mapping, dict):
                for val in mapping.values():
                    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                        control_set.add(int(val))
        ctrl_toks = getattr(tokenizer, "control_tokens", None)
        tok_ids = getattr(tokenizer, "ids", None)
        if ctrl_toks is not None and isinstance(tok_ids, dict):
            for tok_str in ctrl_toks:
                val = tok_ids.get(tok_str)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    control_set.add(int(val))

    spoken_stop = (
        resolved["<|listen|>"],
        resolved["<|chunk_eos|>"],
        resolved["<|turn_eos|>"],
    )
    spoken_ban = tuple(dict.fromkeys(
        [resolved[k] for k in _SLOT_BOUNDARY_KEYS] + [resolved[k] for k in _SPOKEN_EXTRA_BAN_KEYS]
    ))
    non_spoken_stop = (
        resolved["</ai_non_spoken_slot>"],
        resolved["<|no_action|>"],
        resolved["<|non_spoken_eos|>"],
        resolved["</unit>"],
        resolved["</tool_call>"],
        resolved["<|im_end|>"],
        resolved["<|endoftext|>"],
    )
    return DuplexTokenMap(
        ids=resolved,
        control_ids=frozenset(control_set),
        spoken_stop_ids=spoken_stop,
        spoken_ban_ids=spoken_ban,
        non_spoken_stop_ids=non_spoken_stop,
        pad_id=resolved["<unk>"],
    )


class _IncrementalDecoder:
    """Decode BPE token IDs incrementally without splitting UTF-8 or leaking `<|...|>` control tags."""

    def __init__(self, tokenizer: Any):
        self._tok = tokenizer
        self._ids: list[int] = []
        self._emitted = ""
        self._pending = ""

    def push(self, token_id: int) -> str:
        if self._tok is None:
            return ""
        self._ids.append(int(token_id))
        decoded = self._tok.decode(self._ids)
        if decoded.endswith("\ufffd"):
            return ""
        if decoded.startswith(self._emitted):
            raw_delta = decoded[len(self._emitted) :]
            self._emitted = decoded
        else:
            self._emitted = decoded
            raw_delta = decoded
        if not raw_delta:
            return ""
        if not self._pending and "<" not in raw_delta:
            return raw_delta
        buf = self._pending + raw_delta
        self._pending = ""
        if "<" in buf:
            buf = _CONTROL_TAG_RE.sub("", buf)
            m = _CONTROL_TAG_PARTIAL_RE.search(buf)
            if m is not None:
                self._pending = m.group(0)
                buf = buf[: m.start()]
        return buf

    def flush(self) -> str:
        raw_tail = ""
        if self._tok is not None and self._ids:
            decoded = self._tok.decode(self._ids)
            raw_tail = decoded[len(self._emitted) :] if decoded.startswith(self._emitted) else ""
        self._ids.clear()
        self._emitted = ""
        pending = self._pending + raw_tail
        self._pending = ""
        if not pending:
            return ""
        if "<" not in pending:
            return pending
        return _CONTROL_TAG_RE.sub("", pending)

    def reset(self) -> None:
        self._ids.clear()
        self._emitted = ""
        self._pending = ""


def _parse_clamped_int(msg: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    raw = msg.get(key)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, val))


def _parse_bool_opt(msg: dict[str, Any], key: str, default: bool) -> bool:
    raw = msg.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off", ""):
            return False
    return default


_TOOLS_PROMPT_TAIL = (
    "</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
    "value_1\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)


def _format_duplex_tools_prompt(tools: Any) -> str:
    """Format tools into MiniCPM-o 5.5's official chat_template.jinja XML tools block."""
    if not isinstance(tools, list):
        return ""
    lines: list[str] = []
    for entry in tools:
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("function"), dict):
            norm = {"type": str(entry.get("type") or "function"), "function": dict(entry["function"])}
        else:
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            fn_obj: dict[str, Any] = {"name": name}
            if entry.get("description") is not None:
                fn_obj["description"] = str(entry["description"])
            if isinstance(entry.get("parameters"), dict):
                fn_obj["parameters"] = entry["parameters"]
            norm = {"type": str(entry.get("type") or "function"), "function": fn_obj}
        lines.append(json.dumps(norm, ensure_ascii=False))
    if not lines:
        return ""
    return "# Tools\n\nYou have access to the following functions:\n\n<tools>\n" + "\n".join(lines) + "\n" + _TOOLS_PROMPT_TAIL


_XML_FUNC_CALL_RE = re.compile(r"<function=\s*([^<>\n]+?)\s*>(.*?)(?:</function>|$)", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=\s*([^<>\n]+?)\s*>(.*?)</parameter>", re.DOTALL)


def _parse_tool_call_payload(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip():
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        call_id = obj.get("tool_call_id") or obj.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            call_id = f"call_{uuid.uuid4().hex[:12]}"
        return {"tool_call_id": call_id, "name": obj["name"].strip(), "arguments": args}
    m = _XML_FUNC_CALL_RE.search(text)
    if m is None or not m.group(1).strip():
        return None
    xml_args: dict[str, Any] = {}
    for pm in _XML_PARAM_RE.finditer(m.group(2)):
        key, val_str = pm.group(1).strip(), pm.group(2).strip()
        if not key:
            continue
        val: Any = val_str
        if val_str and (val_str[0] in "{[-0123456789" or val_str in ("true", "false", "null")):
            try:
                parsed = json.loads(val_str)
                if isinstance(parsed, (dict, list, int, float, bool)) or parsed is None:
                    val = parsed
            except ValueError:
                pass
        xml_args[key] = val
    return {"tool_call_id": f"call_{uuid.uuid4().hex[:12]}", "name": m.group(1).strip(), "arguments": xml_args}


# ------------------------------------------------------------------ three-thread Anti-HOL TDM runner


@contextlib.contextmanager
def _win_timer_period_1ms() -> Any:
    """Raise Windows multimedia timer resolution to 1 ms for the duration of a duplex session."""
    if sys.platform != "win32":
        yield
        return
    winmm = None
    began = False
    try:
        import ctypes

        winmm = ctypes.windll.winmm
        began = int(winmm.timeBeginPeriod(1)) == 0
    except (OSError, AttributeError, ValueError):
        began = False
    try:
        yield
    finally:
        if began and winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except (OSError, AttributeError):
                pass


class DuplexSessionRunner:
    """Three-thread Anti-HOL full-duplex scheduler (WS Reader + TDM Worker + Async Acoustic Worker)."""

    def __init__(
        self,
        ws: WsConnection,
        svc: Any,
        *,
        initial_message: WsMessage | None = None,
        bridge: Any = None,
        omni: Any = None,
        audio_omni: Any = None,
        acoustic_omni: Any = None,
        vision_encoder: Any = None,
        on_acoustic_turn_done: Callable[[int, bool], None] | None = None,
        on_unit_done: Callable[[int, str, int, bool], None] | None = None,
    ):
        self._ws = ws
        self._svc = svc
        self._initial_message = initial_message
        self._on_unit_done = on_unit_done
        self._tok = getattr(svc, "tok", None)
        self._tokens = resolve_duplex_tokens(self._tok)
        self._bridge = bridge if bridge is not None else self._build_bridge(svc)

        if audio_omni is not None or acoustic_omni is not None:
            self._omni_audio = audio_omni if audio_omni is not None else omni
            self._omni_acoustic = acoustic_omni if acoustic_omni is not None else omni
            self._omni = omni if omni is not None else (self._omni_acoustic or self._omni_audio)
        elif omni is not None:
            self._omni_audio = omni
            self._omni_acoustic = omni
            self._omni = omni
        else:
            self._omni_audio, self._omni_acoustic = self._build_omni_pair(svc)
            self._omni = self._omni_acoustic

        self._vision = vision_encoder if vision_encoder is not None else self._resolve_vision(svc)

        self._canvas = DuplexCanvasTracker()
        self._audio_buf = PcmRingBuffer()
        self._latest_frame = LatestFrameSlot()
        self._frame_dedup = FrameDedupFilter()
        self._pending_events: collections.deque[tuple[str, str]] = collections.deque()

        self._work_lock = threading.Lock()
        self._work_cond = threading.Condition(self._work_lock)
        self._emit_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._unit_cancel = threading.Event()
        self._barge_in_event = threading.Event()
        self._ttfa_burst_lock = threading.Lock()
        self._ttfa_burst_seq = 0
        self._active_ttfa_burst_id = 0
        self._ttfa_short_burst_ready = False

        self._acoustic = DuplexAcousticWorker(
            self._omni_acoustic,
            send_json=self._safe_send_json,
            send_binary=self._safe_send_binary,
            emit_lock=self._emit_lock,
            on_error=self._on_acoustic_error,
            on_turn_audio_done=on_acoustic_turn_done,
            on_short_ttfa_burst=self._on_short_ttfa_burst,
            on_audio_flushed=self._on_audio_flushed,
        )

        self._started = False
        self._input_mode = "omni"
        self._enable_thinking = False
        self._has_tools = False
        self._fc_duplex = False
        self._use_non_spoken_slot = False
        self._max_spoken = DEFAULT_MAX_SPOKEN_TOKENS
        self._max_non_spoken = DEFAULT_MAX_NON_SPOKEN_TOKENS
        self._unit_samples = DEFAULT_UNIT_SAMPLES
        self._unit_interval_s = 1.0
        self._commit_requested = False
        self._commit_force_unit = False
        self._commit_force_speak = False
        self._commit_seq = 0
        self._barge_in_pending = 0

        # Session tuning options (configured via optional JSON fields on session.start; zero env switches).
        self._kv_slide_enabled = True
        self._kv_slide_trigger_ratio = 0.75
        self._kv_slide_keep_ratio = 0.40
        self._async_acoustic = True
        self._ttfa_first_tokens = DEFAULT_TTFA_FIRST_TOKENS
        self._ttfa_burst_audio_toks = DEFAULT_TTFA_BURST_AUDIO_TOKS
        self._tts_first_audio_toks = DEFAULT_TTS_FIRST_AUDIO_TOKS
        self._tts_max_audio_toks = DEFAULT_TTS_MAX_AUDIO_TOKS
        self._tts_final_audio_toks = DEFAULT_TTS_FINAL_AUDIO_TOKS
        self._tts_text_eos = DEFAULT_TTS_TEXT_EOS
        self._system_prefix_end = 0

        self._barge_in_played_ms: float | None = None
        self._tts_reset_pending = False
        self._tts_turn_started = False
        self._is_speaking = False
        self._has_pre_speak_snap = False
        self._open_slot_state = "closed"
        self._deferred_close_ids: list[int] = []
        self._unit_emitted_speak_tag = False
        self._speak_tag_in_snap = False
        self._spoken_tokens: list[tuple[int, float]] = []
        self._speak_start_mono = 0.0
        self._last_audio_rx_at: float | None = None
        self._unit_index = 0
        self._worker_thread: threading.Thread | None = None
        self._close_reason = "peer_closed"
        self._defer_work_notify = False
        self._deferred_work_notify = False
        self._burst_flush_immediate = False
        self._burst_audio_woke = False
        self._burst_saw_commit = False

    @staticmethod
    def _build_bridge(svc: Any) -> Any:
        factory = getattr(svc, "_duplex_bridge_factory", None)
        if callable(factory):
            return factory(svc)
        return PolyDuplexBridge(getattr(svc, "engine", None))

    @staticmethod
    def _build_omni_pair(svc: Any) -> tuple[Any, Any]:
        factory = getattr(svc, "_duplex_omni_factory", None)
        if callable(factory):
            shared = factory(svc)
            return (shared, shared)
        return split_audio_and_acoustic_bridges(svc)

    @staticmethod
    def _resolve_vision(svc: Any) -> Any:
        custom = getattr(svc, "_duplex_vision_encoder", None)
        if custom is not None:
            return custom
        return getattr(svc, "vision", None)

    def _on_acoustic_error(self, exc: Exception) -> None:
        if not self._stop_event.is_set():
            self._safe_send_json({"type": "error", "code": "acoustic_error", "message": str(exc)})

    def _invalidate_ttfa_burst(self) -> None:
        with self._ttfa_burst_lock:
            self._active_ttfa_burst_id = 0
            self._ttfa_short_burst_ready = False

    def _consume_ttfa_short_burst(self) -> bool:
        with self._ttfa_burst_lock:
            if self._ttfa_short_burst_ready and self._active_ttfa_burst_id > 0:
                self._active_ttfa_burst_id = 0
                self._ttfa_short_burst_ready = False
                return True
            return False

    def _on_short_ttfa_burst(self, gen: int, burst_id: int) -> None:
        with self._ttfa_burst_lock:
            if (
                burst_id > 0
                and burst_id == self._active_ttfa_burst_id
                and gen == self._acoustic.generation
                and not self._barge_in_event.is_set()
                and not self._stop_event.is_set()
            ):
                self._ttfa_short_burst_ready = True

    def _on_audio_flushed(self, gen: int, burst_id: int) -> None:
        with self._ttfa_burst_lock:
            if burst_id > 0 and burst_id == self._active_ttfa_burst_id:
                self._active_ttfa_burst_id = 0
                self._ttfa_short_burst_ready = False

    def _safe_send_json(self, payload: dict[str, Any]) -> None:
        if self._ws.closed:
            return
        try:
            self._ws.send_json(payload)
        except WsError:
            self._stop_event.set()
            self._unit_cancel.set()

    def _safe_send_binary(self, data: bytes) -> None:
        if self._ws.closed or not data:
            return
        try:
            self._ws.send_binary(data)
        except WsError:
            self._stop_event.set()
            self._unit_cancel.set()

    def send_tts_pcm(self, unit_index: int, seq: int, pcm16_24k: bytes) -> None:
        """Binary audio downlink helper: `0x11 + u32(unit_idx) + u32(seq) + PCM16@24kHz`."""
        if not pcm16_24k:
            return
        self._safe_send_binary(struct.pack("<BII", BIN_TAG_AUDIO_OUT, int(unit_index), int(seq)) + pcm16_24k)

    def _encode_vision_frame(self, jpeg_bytes: bytes, held_shm: list[Any]) -> tuple[Any, float] | None:
        if self._vision is None or not jpeg_bytes:
            return None
        t0 = time.perf_counter()
        if callable(self._vision):
            res = self._vision(jpeg_bytes)
        else:
            is_starting = getattr(self._vision, "is_starting", None)
            wait_ready = getattr(self._vision, "wait_ready", None)
            if callable(is_starting) and is_starting() and callable(wait_ready):
                wait_ready()
            alive_fn = getattr(self._vision, "alive", None)
            restart_fn = getattr(self._vision, "restart", None)
            if callable(alive_fn) and not alive_fn() and callable(restart_fn):
                restart_fn()
            if getattr(self._vision, "supports_overview", False):
                res = self._vision.encode(jpeg_bytes, overview_only=True)
            else:
                res = self._vision.encode(jpeg_bytes)
        src = res[0] if isinstance(res, tuple) and len(res) >= 1 else res
        if src is None:
            return None
        if self._svc is not None and hasattr(self._svc, "last_image_at"):
            self._svc.last_image_at = time.time()
        retain_fn = getattr(src, "retain", None)
        release_fn = getattr(src, "release", None)
        if callable(retain_fn) and callable(release_fn):
            retain_fn()
            held_shm.append(src)
        return (src, (time.perf_counter() - t0) * 1000.0)

    def _parse_start_options(self, msg: dict[str, Any]) -> int:
        self._kv_slide_enabled = bool(msg.get("kv_slide_enabled", True))
        try:
            trig = float(msg.get("kv_slide_trigger_ratio", 0.75))
        except (TypeError, ValueError):
            trig = 0.75
        self._kv_slide_trigger_ratio = max(0.50, min(0.92, trig))
        try:
            keep = float(msg.get("kv_slide_keep_ratio", 0.40))
        except (TypeError, ValueError):
            keep = 0.40
        keep_hi = min(0.65, self._kv_slide_trigger_ratio - 0.10 - 1e-6)
        self._kv_slide_keep_ratio = max(0.15, min(keep_hi, keep))

        vision_dedup = bool(msg.get("vision_dedup", True))
        try:
            kf_s = max(0.0, float(msg.get("vision_keyframe_interval_s", 25.0)))
        except (TypeError, ValueError):
            kf_s = 25.0
        try:
            min_ms = max(0, int(msg.get("vision_min_interval_ms", 800)))
        except (TypeError, ValueError):
            min_ms = 800
        try:
            diff_th = max(0.0, min(1.0, float(msg.get("vision_diff_threshold", 0.015))))
        except (TypeError, ValueError):
            diff_th = 0.015
        self._frame_dedup = FrameDedupFilter(
            enabled=vision_dedup,
            keyframe_interval_s=kf_s,
            min_interval_ms=min_ms,
            diff_threshold=diff_th,
        )

        self._async_acoustic = bool(msg.get("async_acoustic", True))
        raw_ttfa_val = msg.get("ttfa_first_tokens", DEFAULT_TTFA_FIRST_TOKENS)
        if raw_ttfa_val is None:
            raw_ttfa = DEFAULT_TTFA_FIRST_TOKENS
        else:
            try:
                raw_ttfa = int(raw_ttfa_val)
            except (TypeError, ValueError):
                raw_ttfa = DEFAULT_TTFA_FIRST_TOKENS
        self._ttfa_first_tokens = 0 if raw_ttfa <= 0 else max(3, min(8, raw_ttfa))
        self._ttfa_burst_audio_toks = _parse_clamped_int(msg, "ttfa_burst_audio_toks", DEFAULT_TTFA_BURST_AUDIO_TOKS, 8, 100)
        self._tts_first_audio_toks = _parse_clamped_int(msg, "tts_first_audio_toks", DEFAULT_TTS_FIRST_AUDIO_TOKS, 8, 250)
        self._tts_max_audio_toks = _parse_clamped_int(msg, "tts_max_audio_toks", DEFAULT_TTS_MAX_AUDIO_TOKS, 8, 250)
        self._tts_final_audio_toks = _parse_clamped_int(msg, "tts_final_audio_toks", DEFAULT_TTS_FINAL_AUDIO_TOKS, 25, 400)
        self._tts_text_eos = _parse_bool_opt(msg, "tts_text_eos", DEFAULT_TTS_TEXT_EOS)

        self._max_non_spoken = max(1, min(256, int(msg.get("max_non_spoken_tokens_per_unit", DEFAULT_MAX_NON_SPOKEN_TOKENS))))
        self._unit_samples = max(160, min(64000, int(msg.get("unit_samples", DEFAULT_UNIT_SAMPLES))))
        self._unit_interval_s = max(0.05, min(10.0, float(msg.get("unit_interval_ms", 1000)) / 1000.0))
        return max(1, int(msg.get("max_spoken_tokens_per_unit", DEFAULT_MAX_SPOKEN_TOKENS)))

    def _start_session(self, msg: dict[str, Any]) -> None:
        self._burst_flush_immediate = True
        if self._started:
            self._safe_send_json({"type": "error", "code": "already_started", "message": "session already started"})
            return

        mode = str(msg.get("input_mode", "omni")).strip().lower()
        if mode not in ("omni", "audio", "text"):
            self._safe_send_json({"type": "error", "code": "invalid_input_mode", "message": f"unsupported input_mode: {mode!r}"})
            return

        self._input_mode = mode
        tools = msg.get("tools")
        self._has_tools = isinstance(tools, list) and bool(tools)
        self._enable_thinking = bool(msg.get("enable_thinking", False))
        self._fc_duplex = bool(msg.get("fc_duplex", False))
        self._use_non_spoken_slot = self._enable_thinking or self._has_tools or self._fc_duplex
        self._tts_turn_started = False
        self._invalidate_ttfa_burst()
        requested_max_spoken = self._parse_start_options(msg)

        # Native audio/text sessions never encode video frames: unload any idle elastic vision encoder
        # safely BEFORE SOPEN (while still pinned against background idle-down) and release the pin
        # only once teardown did not report "busy".
        if self._input_mode in ("audio", "text"):
            idle_fn = getattr(self._svc, "_vision_idle_down", None)
            idle_res: Any = "nothing"
            if callable(idle_fn):
                try:
                    idle_res = idle_fn(force=True)
                except Exception:
                    idle_res = "busy"
            if idle_res != "busy":
                _release_duplex_vision_defer(self._svc)

        def _open_engine() -> None:
            ensure = getattr(self._svc, "ensure_loaded", None)
            if callable(ensure):
                ensure()
            self._bridge.sopen()

        try:
            _with_brief_fifo(self._svc, _open_engine)
        except DuplexBusyError as exc:
            self._close_reason = "session_busy"
            self._safe_send_json({"type": "error", "code": "session_busy", "message": str(exc)})
            self._stop_event.set()
            return
        except DuplexProtocolError as exc:
            self._close_reason = "engine_error"
            self._safe_send_json({"type": "error", "code": "engine_error", "message": str(exc)})
            self._stop_event.set()
            return

        # Pre-warm strata-omni sidecar(s) in parallel with system prompt prefill so Turn 0 avoids cold spawn stalls.
        prewarm_targets: list[Any] = []
        if self._input_mode in ("omni", "audio") and getattr(self._omni_audio, "has_audio", False):
            prewarm_targets.append(self._omni_audio)
        # Keep macOS split acoustic sidecar lazy in omni/audio modes to preserve UMA headroom on 16 GB Apple Silicon during listen-only periods.
        skip_macos_split_acoustic = (
            sys.platform == "darwin"
            and self._input_mode in ("omni", "audio")
            and self._omni_audio is not None
            and self._omni_acoustic is not self._omni_audio
        )
        if (
            not skip_macos_split_acoustic
            and (
                getattr(self._omni_acoustic, "has_tts", False)
                or getattr(self._omni_acoustic, "has_t2w", False)
            )
            and not any(c is self._omni_acoustic for c in prewarm_targets)
        ):
            prewarm_targets.append(self._omni_acoustic)
        for client in prewarm_targets:
            prewarm_fn = getattr(client, "prewarm", None)
            if callable(prewarm_fn):
                prewarm_fn()

        # Clamp max spoken tokens per unit to the engine's hidden ring capacity (default 64) to prevent slot wraparound.
        ring_cap = max(
            1,
            int(getattr(self._bridge, "ring_slots", PolyDuplexBridge.DEFAULT_RING_SLOTS) or PolyDuplexBridge.DEFAULT_RING_SLOTS),
        )
        self._max_spoken = min(requested_max_spoken, ring_cap)

        sys_prompt = str(msg.get("system_prompt") or "")
        sys_parts: list[str] = []
        if self._has_tools:
            tools_block = _format_duplex_tools_prompt(tools)
            if tools_block:
                sys_parts.append(tools_block)
        if sys_prompt:
            sys_parts.append(sys_prompt)
        if sys_parts:
            full_sys = "\n\n".join(sys_parts)
            im_start = _tok_encode(self._tok, "<|im_start|>", parse_special=True)
            im_end = _tok_encode(self._tok, "<|im_end|>", parse_special=True)
            if len(im_start) == 1 and len(im_end) == 1:
                nl_ids = _tok_encode(self._tok, "\n", parse_special=False)
                sys_ids = im_start + _tok_encode(self._tok, f"system\n{full_sys}", parse_special=False) + im_end + nl_ids
            else:
                sys_ids = _tok_encode(self._tok, full_sys, parse_special=False)
            if sys_ids:
                self._bridge.sfeed(sys_ids, want_logits=False)
                self._canvas.advance_linear(len(sys_ids))
        self._system_prefix_end = self._canvas.seq_pos

        if self._async_acoustic:
            self._acoustic.start()

        self._started = True
        self._worker_thread = threading.Thread(
            target=self._tdm_worker_loop,
            daemon=True,
            name="strata-duplex-tdm",
        )
        self._worker_thread.start()
        self._safe_send_json({
            "type": "session.ready",
            "input_mode": self._input_mode,
            "has_audio": bool(getattr(self._omni_audio, "has_audio", False)),
            "has_tts": bool(getattr(self._omni_acoustic, "has_tts", False)),
            "has_t2w": bool(getattr(self._omni_acoustic, "has_t2w", False)),
            "has_vision": self._vision is not None,
            "unit_samples": self._unit_samples,
            "output_sample_rate": OUTPUT_SAMPLE_RATE,
        })

    def _notify_work_locked(self) -> None:
        """Wake Thread-2 immediately, or coalesce until Thread-1 finishes draining a non-blocking WS burst."""
        if self._defer_work_notify:
            self._deferred_work_notify = True
        else:
            self._work_cond.notify_all()

    def _trigger_barge_in_immediate(self, played_ms: float) -> None:
        """Immediate Thread-1 barge-in path (< 50 ms): mark barge-in first, then bump acoustic `turn_gen` and STOP engine."""
        self._burst_flush_immediate = True
        with self._work_cond:
            self._barge_in_played_ms = max(0.0, float(played_ms))
            self._barge_in_pending += 1
            self._barge_in_event.set()
            self._unit_cancel.set()
            self._tts_reset_pending = True
            self._defer_work_notify = False
            self._deferred_work_notify = False
            self._work_cond.notify_all()
        self._acoustic.cancel_and_reset()
        self._invalidate_ttfa_burst()
        self._bridge.stop()

    def _handle_json_message(self, raw_text: str) -> None:
        try:
            msg = json.loads(raw_text)
        except ValueError:
            self._safe_send_json({"type": "error", "code": "invalid_json", "message": "expected a JSON object"})
            return
        if not isinstance(msg, dict):
            self._safe_send_json({"type": "error", "code": "invalid_json", "message": "expected a JSON object"})
            return
        mtype = msg.get("type")
        if mtype == "session.start":
            self._start_session(msg)
            return
        if mtype == "session.close":
            self._burst_flush_immediate = True
            self._close_reason = "client_request"
            self._stop_event.set()
            self._unit_cancel.set()
            self._acoustic.cancel_and_reset()
            self._invalidate_ttfa_burst()
            self._bridge.stop()
            with self._work_cond:
                self._defer_work_notify = False
                self._deferred_work_notify = False
                self._work_cond.notify_all()
            return
        if not self._started:
            self._safe_send_json({"type": "error", "code": "not_started", "message": "send session.start first"})
            return
        if mtype == "input.text":
            text = str(msg.get("text") or "")
            force_speak = bool(msg.get("force_speak", False))
            with self._work_cond:
                self._pending_events.append(("text", text))
                if force_speak:
                    self._commit_force_speak = True
                self._notify_work_locked()
            return
        if mtype == "input.tool_result":
            raw_content = msg.get("content", "")
            content_str = raw_content if isinstance(raw_content, str) else json.dumps(raw_content, ensure_ascii=False)
            with self._work_cond:
                self._pending_events.append(("tool_result", content_str))
                self._notify_work_locked()
            return
        if mtype == "input.clear":
            self._audio_buf.clear()
            return
        if mtype == "unit.commit":
            self._burst_saw_commit = True
            force_unit, force_speak = bool(msg.get("force_unit", False)), bool(msg.get("force_speak", False))
            try:
                commit_seq = int(msg.get("commit_seq", 0) or 0)
            except (TypeError, ValueError):
                commit_seq = 0
            commit_text = msg.get("text")
            with self._work_cond:
                self._commit_seq = max(self._commit_seq, commit_seq)
                if isinstance(commit_text, str) and commit_text:
                    self._pending_events.append(("text", commit_text))
                if force_unit or self._has_unconsumed_input_locked():
                    self._commit_requested = True
                    self._commit_force_unit = self._commit_force_unit or force_unit
                    self._commit_force_speak = self._commit_force_speak or force_speak
                    self._notify_work_locked()
            return
        if mtype == "control.barge_in":
            raw_ms = msg.get("played_ms", 0.0)
            try:
                played_ms = float(raw_ms)
            except (TypeError, ValueError):
                played_ms = 0.0
            self._trigger_barge_in_immediate(played_ms)
            return
        self._safe_send_json({"type": "error", "code": "unknown_type", "message": f"unknown message type: {mtype!r}"})

    def _handle_binary_message(self, payload: bytes) -> None:
        if not payload:
            self._safe_send_json({"type": "error", "code": "empty_binary", "message": "empty binary frame"})
            return
        tag = payload[0]
        body = payload[1:]
        if tag == BIN_TAG_AUDIO_PCM16:
            if len(body) >= 2:
                avail = self._audio_buf.push(body)
                with self._work_cond:
                    self._last_audio_rx_at = time.monotonic()
                    if self._started and avail >= self._unit_samples:
                        self._burst_audio_woke = True
                        self._notify_work_locked()
            return
        if tag == BIN_TAG_VIDEO_JPEG:
            self._latest_frame.put(body)
            return
        self._safe_send_json({"type": "error", "code": "invalid_binary_tag", "message": f"unknown binary tag 0x{tag:02x}"})

    def _non_spoken_close_ids(self, last_ns_tid: int | None) -> list[int]:
        tok = self._tokens
        if last_ns_tid == tok["</unit>"]:
            return []
        if last_ns_tid == tok["</ai_non_spoken_slot>"]:
            return [tok["</unit>"]]
        return [tok["</ai_non_spoken_slot>"], tok["</unit>"]]

    def _spoken_slot_close_suffix(self) -> list[int]:
        tok = self._tokens
        if self._use_non_spoken_slot:
            return [
                tok["</ai_spoken_slot>"],
                tok["<ai_non_spoken_slot>"],
                tok["<|no_action|>"],
                tok["</ai_non_spoken_slot>"],
                tok["</unit>"],
            ]
        return [tok["</ai_spoken_slot>"], tok["</unit>"]]

    def _flush_deferred_close(self) -> float:
        """Flush any deferred unit-close or barge-in replay tokens before slide or follow-up barge-in."""
        if not self._deferred_close_ids:
            return 0.0
        ids = list(self._deferred_close_ids)
        t0 = time.perf_counter()
        self._bridge.sfeed(ids, want_logits=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._deferred_close_ids.clear()
        self._canvas.advance_linear(len(ids))
        self._canvas.record_unit_boundary(self._canvas.seq_pos)
        return elapsed_ms

    def _maybe_slide_kv(self) -> None:
        """Compact older completed units via `SSLIDE` when KV occupancy crosses `kv_slide_trigger_ratio`."""
        if not self._kv_slide_enabled:
            return
        sslide_fn = getattr(self._bridge, "sslide", None)
        if not callable(sslide_fn):
            return
        max_ctx = int(getattr(self._bridge, "max_context", 0) or 0) or int(getattr(self._svc, "max_context", 0) or 0)
        if max_ctx < 1024:
            return
        trigger_pos = min(int(max_ctx * self._kv_slide_trigger_ratio), max_ctx - 512)
        if self._canvas.seq_pos + len(self._deferred_close_ids) < trigger_pos:
            return

        if self._deferred_close_ids:
            self._flush_deferred_close()

        if self._open_slot_state != "closed":
            if self._canvas.seq_pos < max_ctx - 384:
                return
            tok = self._tokens
            if self._open_slot_state == "spoken":
                close_ids = [tok["<|turn_eos|>"]] + self._spoken_slot_close_suffix()
            else:
                close_ids = self._non_spoken_close_ids(None)
            if close_ids:
                self._bridge.sfeed(close_ids, want_logits=False)
                self._canvas.advance_linear(len(close_ids))
            self._open_slot_state = "closed"
            self._is_speaking = False
            if self._tts_turn_started:
                self._tts_turn_started = False
                self._invalidate_ttfa_burst()
                if getattr(self._omni_acoustic, "has_t2w", False) and not self._stop_event.is_set():
                    eos_job = self._build_acoustic_job(
                        self._acoustic.generation,
                        max(0, self._unit_index - 1),
                        [],
                        max_audio_toks=self._tts_final_audio_toks,
                        is_first_tts_chunk=False,
                        is_turn_eos=True,
                    )
                    if self._async_acoustic:
                        self._acoustic.enqueue(eos_job)
                    else:
                        self._acoustic.run_inline(eos_job)
            self._canvas.record_unit_boundary(self._canvas.seq_pos)

        target_keep_recent = max(256, int(max_ctx * self._kv_slide_keep_ratio) - self._system_prefix_end)
        max_drop_end = self._canvas.seq_pos - target_keep_recent
        candidates = [b for b in self._canvas.unit_boundaries if self._system_prefix_end < b <= max_drop_end]
        if candidates:
            drop_end = candidates[-1]
        else:
            fallback = [b for b in self._canvas.unit_boundaries if self._system_prefix_end < b < self._canvas.seq_pos]
            drop_end = fallback[-1] if fallback else None
        if drop_end is None:
            return

        try:
            new_pos, dropped, slide_ms = sslide_fn(self._system_prefix_end, drop_end)
        except DuplexProtocolError as exc:
            self._kv_slide_enabled = False
            print(f"[strata] duplex SSLIDE rejected ({exc}); disabling auto KV slide for session", flush=True)
            return
        self._canvas.compact(self._system_prefix_end, drop_end)
        self._has_pre_speak_snap = False
        self._unit_emitted_speak_tag = False
        self._speak_tag_in_snap = False
        self._spoken_tokens.clear()
        self._safe_send_json({
            "type": "context.slid",
            "keep_prefix": self._system_prefix_end,
            "drop_end": drop_end,
            "dropped": int(dropped),
            "pos": int(new_pos),
            "ms": round(float(slide_ms), 2),
        })

    def _execute_barge_in_worker(self, *, last_ns_tid: int | None = None) -> None:
        with self._work_cond:
            played_ms = self._barge_in_played_ms if self._barge_in_played_ms is not None else 0.0
            self._barge_in_played_ms = None
            self._barge_in_pending = max(0, self._barge_in_pending - 1)
            if self._barge_in_pending == 0:
                self._barge_in_event.clear()
            need_tts_reset = self._tts_reset_pending
            self._tts_reset_pending = False

        # Re-bump turn_gen and drain any job race-enqueued before Thread-2 observed _barge_in_event.
        self._acoustic.cancel_and_reset()
        if self._async_acoustic:
            # Thread-3 performs TTS_RESET + T2W_RESET atomically; wait briefly only if Thread-3 is idle.
            self._acoustic.wait_reset_if_idle(timeout=0.05)
        elif need_tts_reset:
            try:
                flush_fn = getattr(self._omni_acoustic, "flush_pending_tts_reset", None)
                if callable(flush_fn):
                    flush_fn()
                else:
                    tts_rst = getattr(self._omni_acoustic, "tts_reset", None)
                    if callable(tts_rst):
                        tts_rst()
                    t2w_rst = getattr(self._omni_acoustic, "t2w_reset", None)
                    if callable(t2w_rst):
                        t2w_rst()
            except Exception:
                pass
            self._acoustic.reset_inline_state()

        restored = False
        replayed = 0
        tok = self._tokens
        can_restore_spoken = (
            self._open_slot_state in ("spoken", "closed")
            and self._has_pre_speak_snap
            and bool(self._spoken_tokens)
        )
        if can_restore_spoken:
            # SRESTORE rewinds past any deferred closing tokens from the just-finished speaking unit.
            self._deferred_close_ids.clear()
            self._bridge.srestore("pre_speak")
            self._canvas.restore("pre_speak")
            restored = True
            spoken = list(self._spoken_tokens)
            n_spoken = len(spoken)
            if n_spoken > 0 and played_ms > 0.0:
                last_ts = spoken[-1][1]
                est_ms_per_tok = 1000.0 / max(1, self._max_spoken)
                total_ms = max(last_ts, n_spoken * est_ms_per_tok)
                ratio = max(0.0, min(1.0, played_ms / total_ms))
                replayed = int(round(n_spoken * ratio))
            if replayed > 0:
                if self._speak_tag_in_snap:
                    prefix = [tid for tid, _ in spoken[:replayed]]
                else:
                    prefix = ([tok["<|speak|>"]] if self._unit_emitted_speak_tag else []) + [
                        tid for tid, _ in spoken[:replayed]
                    ]
            else:
                prefix = []
            replay_ids = prefix + [tok["<|turn_eos|>"]] + self._spoken_slot_close_suffix()
            # Defer replay SFEED to the next unit's SFEED (or next slide/barge-in flush) so barge_in.ack stays non-blocking.
            self._deferred_close_ids = list(replay_ids)
            self._open_slot_state = "closed"
        else:
            if self._deferred_close_ids:
                self._flush_deferred_close()
            if self._open_slot_state == "spoken":
                # Interrupted before emitting spoken text in this unit: defer closing the open <ai_spoken_slot>.
                end_tok = tok["<|turn_eos|>"] if self._is_speaking else tok["<|listen|>"]
                replay_ids = [end_tok] + self._spoken_slot_close_suffix()
                self._deferred_close_ids = list(replay_ids)
                self._open_slot_state = "closed"
            elif self._open_slot_state == "non_spoken":
                close_ids = self._non_spoken_close_ids(last_ns_tid)
                if close_ids:
                    self._deferred_close_ids = list(close_ids)
                else:
                    self._canvas.record_unit_boundary(self._canvas.seq_pos)
                self._open_slot_state = "closed"

        if self._input_mode == "omni":
            self._frame_dedup.reset()
        self._is_speaking = False
        self._has_pre_speak_snap = False
        self._unit_emitted_speak_tag = False
        self._speak_tag_in_snap = False
        self._spoken_tokens.clear()
        self._tts_turn_started = False
        self._invalidate_ttfa_burst()
        self._unit_cancel.clear()
        touch_duplex_activity(self._svc)
        with self._emit_lock:
            self._safe_send_json({
                "type": "barge_in.ack",
                "played_ms": played_ms,
                "replayed_tokens": replayed,
                "restored": restored,
            })

    def _has_unconsumed_input_locked(self) -> bool:
        if self._pending_events:
            return True
        if self._input_mode == "omni" and self._latest_frame.has_frame():
            return True
        if self._input_mode in ("omni", "audio") and self._audio_buf.available_samples() > 0:
            return True
        return False

    def _has_unit_work_locked(self) -> bool:
        if self._barge_in_event.is_set():
            return True
        if self._defer_work_notify:
            return False
        if self._pending_events:
            return True
        if self._input_mode in ("omni", "audio") and self._audio_buf.available_samples() >= self._unit_samples:
            return True
        if self._commit_requested:
            if self._commit_force_unit or self._has_unconsumed_input_locked():
                return True
            self._commit_requested = False
        return False

    def _build_acoustic_job(
        self,
        unit_gen: int,
        unit_idx: int,
        pairs: list[tuple[int, int]],
        *,
        max_audio_toks: int,
        is_first_tts_chunk: bool,
        is_turn_eos: bool,
        append_text_eos: bool = False,
        burst_id: int = 0,
    ) -> AcousticJob:
        if pairs:
            tids = [tid for tid, _slot in pairs]
            slots = [slot for _tid, slot in pairs]
            shm_path = getattr(self._bridge, "hidden_shm_path", None)
            n_embd = int(getattr(self._bridge, "n_embd", 0) or 0)
            alloc_fn = getattr(self._bridge, "alloc_temp_file", None)
            snap_path, snap_slots, owned = snapshot_hidden_slots(shm_path, slots, n_embd, alloc_fn=alloc_fn)
        else:
            tids = []
            snap_path, snap_slots, owned = (None, [], False)
        return AcousticJob(
            gen=unit_gen,
            unit_index=unit_idx,
            tok_ids=tids,
            hidden_path=snap_path,
            hidden_slots=snap_slots,
            max_audio_toks=int(max_audio_toks),
            is_first_tts_chunk=bool(is_first_tts_chunk),
            is_turn_eos=bool(is_turn_eos),
            t2w_flush=True,  # token2wav.cpp gates early flush on kForceFlushMinTokens=10 while keeping kLookaheadTokens=3.
            owned_hidden_path=owned,
            append_text_eos=bool(append_text_eos),
            burst_id=int(burst_id),
        )

    def _encode_audio_pcm16(self, pcm16: bytes, *, reset: bool) -> tuple[Path | None, float]:
        t_a0 = time.perf_counter()
        pcm16_fn = getattr(self._omni_audio, "audio_encode_pcm16", None)
        if callable(pcm16_fn):
            audio_path = pcm16_fn(pcm16, reset=reset)
        else:
            f32 = pcm16le_to_f32le(pcm16)
            audio_path = self._omni_audio.audio_encode(f32, reset=reset)
        return (audio_path, (time.perf_counter() - t_a0) * 1000.0)

    def _run_one_unit(self) -> None:
        with self._work_cond:
            events: list[tuple[str, str]] = []
            while self._pending_events:
                events.append(self._pending_events.popleft())
            self._commit_requested = False
            force_unit, force_speak = self._commit_force_unit, self._commit_force_speak
            self._commit_force_unit = self._commit_force_speak = False
            consumed_commit_seq = self._commit_seq

        pcm16 = (
            self._audio_buf.pop_samples(self._unit_samples, pad_silence=False)
            if self._input_mode in ("omni", "audio")
            else b""
        )
        jpeg = self._latest_frame.take() if self._input_mode == "omni" else None

        vision_dedup_skipped = False
        if jpeg is not None and not self._frame_dedup.should_accept(
            jpeg, allow_keyframe=not self._is_speaking
        ):
            jpeg = None
            vision_dedup_skipped = True

        if not self._is_speaking and not events and not pcm16 and jpeg is None and not force_unit:
            return

        # Compact older completed units before opening/snapshotting the next unit.
        self._maybe_slide_kv()

        # New unit begins: invalidate any previous unit's pre_speak snapshot before feeding new user inputs.
        self._has_pre_speak_snap = False
        self._unit_emitted_speak_tag = False
        self._speak_tag_in_snap = False
        self._spoken_tokens.clear()

        unit_idx = self._unit_index
        self._unit_index += 1
        t_unit0 = time.perf_counter()
        vision_ms = 0.0
        audio_ms = 0.0
        feed_ms = 0.0
        llm_ms = 0.0
        tts_ms = 0.0
        t2w_ms = 0.0
        acoustic_queued = False

        temp_files: list[Path] = []
        held_shm: list[Any] = []
        try:
            vision_src: Any = None
            audio_path: Path | None = None
            want_vision = (jpeg is not None) and (self._vision is not None)
            want_audio = bool(pcm16) and bool(getattr(self._omni_audio, "has_audio", False))

            if want_vision and want_audio:
                audio_box: list[tuple[Path | None, float]] = []
                audio_err: list[BaseException] = []

                def _run_audio() -> None:
                    try:
                        audio_box.append(self._encode_audio_pcm16(pcm16, reset=(unit_idx == 0)))
                    except BaseException as exc:
                        audio_err.append(exc)

                audio_thread = threading.Thread(
                    target=_run_audio,
                    name="strata-duplex-audio-enc",
                    daemon=True,
                )
                audio_thread.start()
                vision_exc: BaseException | None = None
                try:
                    vres = self._encode_vision_frame(jpeg, held_shm)
                    if vres is not None:
                        vision_src, vision_ms = vres
                except BaseException as exc:
                    vision_exc = exc
                finally:
                    audio_thread.join()
                    if audio_box:
                        audio_path, audio_ms = audio_box[0]
                        if isinstance(audio_path, Path):
                            temp_files.append(audio_path)

                if vision_exc is not None:
                    raise vision_exc
                if audio_err:
                    raise audio_err[0]
            else:
                if jpeg is not None:
                    vres = self._encode_vision_frame(jpeg, held_shm)
                    if vres is not None:
                        vision_src, vision_ms = vres
                if want_audio:
                    audio_path, audio_ms = self._encode_audio_pcm16(pcm16, reset=(unit_idx == 0))
                    if isinstance(audio_path, Path):
                        temp_files.append(audio_path)

            # Merge Vision (first 8x8 thumbnail record) + Audio (10 emb) into ONE SVE1 file.
            sve_inputs: list[tuple[Any, bool]] = []
            if vision_src is not None:
                sve_inputs.append((vision_src, True))
            if audio_path is not None:
                sve_inputs.append((audio_path, False))

            merged_sve_path: Path | None = None
            vision_rec: tuple[int, int, int] | None = None
            audio_rec: tuple[int, int, int] | None = None
            if sve_inputs:
                alloc_fn = getattr(self._bridge, "alloc_temp_file", None)
                merged_sve_path = (
                    alloc_fn(".sve")
                    if callable(alloc_fn)
                    else Path(tempfile.gettempdir()) / f"strata-duplex-{uuid.uuid4().hex[:12]}.sve"
                )
                temp_files.append(merged_sve_path)
                _, sve_recs = merge_sve1_sources(sve_inputs, merged_sve_path)
                rec_idx = 0
                if vision_src is not None:
                    vision_rec = sve_recs[rec_idx]
                    rec_idx += 1
                if audio_path is not None:
                    audio_rec = sve_recs[rec_idx]

            tok = self._tokens
            unit_ids: list[int] = []
            deferred = list(self._deferred_close_ids)
            if deferred:
                unit_ids.extend(deferred)
                self._canvas.advance_linear(len(deferred))
                self._canvas.record_unit_boundary(self._canvas.seq_pos)
            unit_ids.append(tok["<unit>"])
            self._canvas.advance_linear(1)

            unit_spans: list[Pos3dSpan] = []
            if vision_rec is not None:
                v_n, v_nx, v_ny = vision_rec
                unit_ids.append(tok["<user_video_slot>"])
                self._canvas.advance_linear(1)
                unit_ids.append(tok["<image>"])
                unit_ids.extend([tok.pad_id] * v_n)
                unit_ids.append(tok["</image>"])
                unit_spans.append(self._canvas.add_vision_frame(grid_w=v_nx, grid_h=v_ny))
                unit_ids.append(tok["</user_video_slot>"])
                self._canvas.advance_linear(1)

            if audio_rec is not None:
                a_n, _a_nx, _a_ny = audio_rec
                unit_ids.append(tok["<user_audio_slot>"])
                unit_ids.extend([tok.pad_id] * a_n)
                unit_ids.append(tok["</user_audio_slot>"])
                self._canvas.advance_linear(a_n + 2)

            if events:
                ev_ids: list[int] = []
                nl_ids = _tok_encode(self._tok, "\n", parse_special=False)
                for idx, (ev_kind, ev_body) in enumerate(events):
                    if idx > 0 and nl_ids:
                        ev_ids.extend(nl_ids)
                    if ev_kind == "tool_result":
                        ev_ids.append(tok["<tool_response>"])
                        ev_ids.extend(_tok_encode(self._tok, "\n" + ev_body + "\n", parse_special=False))
                        ev_ids.append(tok["</tool_response>"])
                    else:
                        ev_ids.extend(_tok_encode(self._tok, ev_body, parse_special=False))
                unit_ids.append(tok["<input_event_slot>"])
                unit_ids.extend(ev_ids)
                unit_ids.append(tok["</input_event_slot>"])
                self._canvas.advance_linear(len(ev_ids) + 2)

            unit_ids.append(tok["<ai_spoken_slot>"])
            self._canvas.advance_linear(1)

            fuse_force_speak = bool(force_speak and not self._has_tools and not self._is_speaking)
            if fuse_force_speak:
                unit_ids.append(tok["<|speak|>"])
                self._canvas.advance_linear(1)

            pos3d_spec: str | None = None
            if unit_spans:
                pos3d_spec, sp3d_file = self._canvas.pack_spans(unit_spans)
                if sp3d_file is not None:
                    temp_files.append(sp3d_file)

            t_f0 = time.perf_counter()
            self._bridge.sfeed(
                unit_ids,
                embeddings=merged_sve_path,
                image_pad=(tok.pad_id if merged_sve_path is not None else None),
                pos3d=pos3d_spec,
                want_logits=True,
            )
            feed_ms = (time.perf_counter() - t_f0) * 1000.0
            self._deferred_close_ids.clear()
            self._open_slot_state = "spoken"
            if fuse_force_speak:
                self._is_speaking = True
        finally:
            for shm_entry in held_shm:
                try:
                    shm_entry.release()
                except Exception:
                    pass
            for fp in temp_files:
                try:
                    fp.unlink(missing_ok=True)
                except OSError:
                    pass

        if self._barge_in_event.is_set():
            self._execute_barge_in_worker()
            return
        if self._stop_event.is_set():
            return

        # Unconditionally refresh per-unit `pre_speak` snapshot so barge-in never erases prior units or current user input.
        self._bridge.ssnap("pre_speak")
        self._canvas.snapshot("pre_speak")
        self._has_pre_speak_snap = True
        self._unit_emitted_speak_tag = False
        self._speak_tag_in_snap = fuse_force_speak
        self._spoken_tokens.clear()
        self._speak_start_mono = time.perf_counter()

        unit_gen = self._acoustic.generation
        action = "speak" if self._is_speaking else "listen"
        saw_turn_eos = False
        emitted_tool_call = False
        in_spoken_think = False
        in_spoken_tool = False
        spoken_tool_ids: list[int] = []
        unit_tts_pairs: list[tuple[int, int]] = []
        speak_dec = _IncrementalDecoder(self._tok)
        think_dec = _IncrementalDecoder(self._tok)

        def _on_spoken_token(st: SgenToken) -> None:
            nonlocal action, saw_turn_eos, emitted_tool_call, in_spoken_think, in_spoken_tool, acoustic_queued
            self._canvas.advance_linear(1)
            tid = st.token_id
            if tid == tok["<|listen|>"]:
                action = "listen"
                if self._is_speaking:
                    saw_turn_eos = True
                    self._is_speaking = False
                return
            if tid == tok["<|speak|>"]:
                action = "speak"
                self._is_speaking = True
                self._unit_emitted_speak_tag = True
                return
            if tid == tok["<|turn_eos|>"]:
                saw_turn_eos = True
                self._is_speaking = False
                return
            if tid == tok["<|chunk_eos|>"]:
                return
            if tid == tok["<think>"]:
                in_spoken_think = True
                think_dec.reset()
                return
            if tid == tok["</think>"]:
                in_spoken_think = False
                tail = think_dec.flush()
                if tail:
                    self._safe_send_json({"type": "text.delta", "unit_index": unit_idx, "channel": "think", "text": tail, "token_id": tid})
                return
            if tid == tok["<tool_call>"]:
                in_spoken_tool = True
                spoken_tool_ids.clear()
                return
            if tid == tok["</tool_call>"]:
                in_spoken_tool = False
                raw_tool = self._tok.decode(spoken_tool_ids) if self._tok is not None else ""
                spoken_tool_ids.clear()
                parsed = _parse_tool_call_payload(raw_tool)
                if parsed is not None:
                    emitted_tool_call = True
                    self._safe_send_json({"type": "tool.call", "unit_index": unit_idx, **parsed})
                return
            if tid in tok.control_ids:
                return
            if in_spoken_think:
                piece = think_dec.push(tid)
                if piece:
                    self._safe_send_json({"type": "text.delta", "unit_index": unit_idx, "channel": "think", "text": piece, "token_id": tid})
                return
            if in_spoken_tool:
                spoken_tool_ids.append(tid)
                return

            # Ordinary spoken text token: emit text.delta, record timestamp, and stage for TTS.
            action = "speak"
            self._is_speaking = True
            ts_ms = (time.perf_counter() - self._speak_start_mono) * 1000.0
            self._spoken_tokens.append((tid, ts_ms))
            piece = speak_dec.push(tid)
            if piece:
                self._safe_send_json({
                    "type": "text.delta",
                    "unit_index": unit_idx,
                    "channel": "speak",
                    "text": piece,
                    "token_id": tid,
                })
            if st.hidden_slot is not None:
                unit_tts_pairs.append((tid, st.hidden_slot))
                if (
                    self._async_acoustic
                    and self._ttfa_first_tokens > 0
                    and not self._tts_turn_started
                    and len(unit_tts_pairs) == self._ttfa_first_tokens
                    and getattr(self._omni_acoustic, "has_tts", False)
                    and not self._unit_cancel.is_set()
                    and not self._barge_in_event.is_set()
                    and not self._stop_event.is_set()
                ):
                    with self._ttfa_burst_lock:
                        self._ttfa_burst_seq += 1
                        bid = self._ttfa_burst_seq
                        self._active_ttfa_burst_id = bid
                        self._ttfa_short_burst_ready = False
                    burst_job = self._build_acoustic_job(
                        unit_gen,
                        unit_idx,
                        unit_tts_pairs,
                        max_audio_toks=self._ttfa_burst_audio_toks,
                        is_first_tts_chunk=True,
                        is_turn_eos=False,
                        append_text_eos=False,
                        burst_id=bid,
                    )
                    if self._acoustic.enqueue(burst_job):
                        acoustic_queued = True
                    else:
                        self._invalidate_ttfa_burst()
                    unit_tts_pairs.clear()
                    self._tts_turn_started = True
                elif (
                    self._async_acoustic
                    and self._ttfa_first_tokens > 0
                    and self._tts_turn_started
                    and len(unit_tts_pairs) >= 2
                    and getattr(self._omni_acoustic, "has_tts", False)
                    and not self._unit_cancel.is_set()
                    and not self._barge_in_event.is_set()
                    and not self._stop_event.is_set()
                    and self._consume_ttfa_short_burst()
                ):
                    # Initial TTFA burst produced < 10 S3 codes so Token2Wav held back audio;
                    # enqueue one mid-unit top-up chunk (reset=0, t2w_flush=True, full _tts_max_audio_toks
                    # budget so accumulated tokens never truncate) to cross kForceFlushMinTokens=10.
                    topup_job = self._build_acoustic_job(
                        unit_gen,
                        unit_idx,
                        unit_tts_pairs,
                        max_audio_toks=self._tts_max_audio_toks,
                        is_first_tts_chunk=False,
                        is_turn_eos=False,
                        append_text_eos=False,
                    )
                    if self._acoustic.enqueue(topup_job):
                        acoustic_queued = True
                    unit_tts_pairs.clear()

        extra_ban: list[int] = ([] if self._enable_thinking else [tok["<think>"], tok["</think>"]]) + (
            [tok["<|listen|>"], tok["<|speak|>"]] if (force_speak and not self._has_tools) else []
        )
        spoken_ban = tuple(dict.fromkeys([*tok.spoken_ban_ids, *extra_ban])) if extra_ban else tok.spoken_ban_ids
        sgen_spoken = self._bridge.sgen(
            self._max_spoken,
            stop=tok.spoken_stop_ids,
            ban=spoken_ban,
            hidden=True,
            on_token=_on_spoken_token,
            cancel=self._unit_cancel,
        )
        llm_ms += sgen_spoken.elapsed_ms

        tail_speak = speak_dec.flush()
        if tail_speak and not self._barge_in_event.is_set():
            self._safe_send_json({"type": "text.delta", "unit_index": unit_idx, "channel": "speak", "text": tail_speak, "token_id": -1})

        if self._barge_in_event.is_set():
            self._execute_barge_in_worker()
            return
        if self._stop_event.is_set():
            return

        has_tts = bool(getattr(self._omni_acoustic, "has_tts", False))
        has_t2w = bool(getattr(self._omni_acoustic, "has_t2w", False))
        need_tts = bool(unit_tts_pairs) and has_tts
        need_eos_flush = (
            (not need_tts)
            and saw_turn_eos
            and (
                (has_t2w and (self._tts_turn_started or self._acoustic.t2w_turn_started))
                or (has_tts and self._tts_text_eos and self._tts_turn_started)
            )
        )
        if (
            (need_tts or need_eos_flush)
            and not self._unit_cancel.is_set()
            and not self._barge_in_event.is_set()
            and not self._stop_event.is_set()
        ):
            self._invalidate_ttfa_burst()
            is_first_tts_chunk = (not self._tts_turn_started) if need_tts else False
            if saw_turn_eos:
                max_audio = self._tts_final_audio_toks
            elif is_first_tts_chunk:
                max_audio = self._tts_first_audio_toks
            else:
                max_audio = self._tts_max_audio_toks
            job = self._build_acoustic_job(
                unit_gen,
                unit_idx,
                unit_tts_pairs if need_tts else [],
                max_audio_toks=max_audio,
                is_first_tts_chunk=is_first_tts_chunk,
                is_turn_eos=saw_turn_eos,
                append_text_eos=bool(self._tts_text_eos and saw_turn_eos and (need_tts or self._tts_turn_started)),
            )
            if need_tts:
                self._tts_turn_started = True
            if self._async_acoustic:
                if self._acoustic.enqueue(job):
                    acoustic_queued = True
            else:
                step_tts_ms, step_t2w_ms = self._acoustic.run_inline(job)
                tts_ms += step_tts_ms
                t2w_ms += step_t2w_ms

        if self._barge_in_event.is_set():
            self._execute_barge_in_worker()
            return
        if self._stop_event.is_set():
            return

        # Invalidate any in-flight Unit-0 TTFA burst_id before leaving the spoken phase so a late
        # Thread-3 callback can never fire a spurious top-up in Unit 1 or a subsequent turn.
        self._invalidate_ttfa_burst()
        if saw_turn_eos:
            self._tts_turn_started = False

        if self._use_non_spoken_slot:
            non_spoken_open = [tok["</ai_spoken_slot>"], tok["<ai_non_spoken_slot>"]]
            t_f1 = time.perf_counter()
            self._bridge.sfeed(non_spoken_open, want_logits=True)
            feed_ms += (time.perf_counter() - t_f1) * 1000.0
            self._canvas.advance_linear(len(non_spoken_open))
            self._open_slot_state = "non_spoken"

            in_think = False
            in_tool = False
            ns_think_dec = _IncrementalDecoder(self._tok)
            ns_tool_ids: list[int] = []

            def _on_non_spoken_token(st: SgenToken) -> None:
                nonlocal in_think, in_tool, emitted_tool_call
                self._canvas.advance_linear(1)
                tid = st.token_id
                if tid in (tok["<|no_action|>"], tok["<|non_spoken_eos|>"], tok["</ai_non_spoken_slot>"], tok["</unit>"]):
                    return
                if tid == tok["<think>"]:
                    in_think = True
                    ns_think_dec.reset()
                    return
                if tid == tok["</think>"]:
                    in_think = False
                    tail = ns_think_dec.flush()
                    if tail:
                        self._safe_send_json({"type": "text.delta", "unit_index": unit_idx, "channel": "think", "text": tail, "token_id": tid})
                    return
                if tid == tok["<tool_call>"]:
                    in_tool = True
                    ns_tool_ids.clear()
                    return
                if tid == tok["</tool_call>"]:
                    in_tool = False
                    raw = self._tok.decode(ns_tool_ids) if self._tok is not None else ""
                    ns_tool_ids.clear()
                    parsed = _parse_tool_call_payload(raw)
                    if parsed is not None:
                        emitted_tool_call = True
                        self._safe_send_json({"type": "tool.call", "unit_index": unit_idx, **parsed})
                    return
                if tid in tok.control_ids:
                    return
                if in_think:
                    piece = ns_think_dec.push(tid)
                    if piece:
                        self._safe_send_json({
                            "type": "text.delta",
                            "unit_index": unit_idx,
                            "channel": "think",
                            "text": piece,
                            "token_id": tid,
                        })
                elif in_tool:
                    ns_tool_ids.append(tid)

            ns_ban = () if self._enable_thinking else (tok["<think>"], tok["</think>"])
            sgen_ns = self._bridge.sgen(
                self._max_non_spoken,
                stop=tok.non_spoken_stop_ids,
                ban=ns_ban,
                hidden=False,
                on_token=_on_non_spoken_token,
                cancel=self._unit_cancel,
            )
            llm_ms += sgen_ns.elapsed_ms
            last_ns_tid = sgen_ns.tokens[-1].token_id if sgen_ns.tokens else None

            if self._barge_in_event.is_set():
                self._execute_barge_in_worker(last_ns_tid=last_ns_tid)
                return
            if self._stop_event.is_set():
                return

            unit_close = self._non_spoken_close_ids(last_ns_tid)
        else:
            unit_close = [tok["</ai_spoken_slot>"], tok["</unit>"]]

        if saw_turn_eos and not emitted_tool_call:
            self._safe_send_json({"type": "turn.eos", "unit_index": unit_idx})

        if (
            unit_close
            and not self._use_non_spoken_slot
            and not emitted_tool_call
            and not saw_turn_eos
        ):
            self._deferred_close_ids = list(unit_close)
            self._open_slot_state = "closed"
        else:
            if unit_close:
                t_f2 = time.perf_counter()
                self._bridge.sfeed(unit_close, want_logits=False)
                feed_ms += (time.perf_counter() - t_f2) * 1000.0
                self._canvas.advance_linear(len(unit_close))
            self._open_slot_state = "closed"
            self._canvas.record_unit_boundary(self._canvas.seq_pos)
        if emitted_tool_call or not self._spoken_tokens:
            self._has_pre_speak_snap = False
            self._unit_emitted_speak_tag = False
            self._speak_tag_in_snap = False
            self._spoken_tokens.clear()
        if emitted_tool_call and not self._fc_duplex:
            self._is_speaking = False
        touch_duplex_activity(self._svc)

        total_ms = (time.perf_counter() - t_unit0) * 1000.0
        self._safe_send_json({
            "type": "unit.state",
            "unit_index": unit_idx,
            "action": action,
            "acoustic_queued": acoustic_queued,
            "vision_dedup_skipped": vision_dedup_skipped,
            "timings_ms": {
                "vision": round(vision_ms, 2),
                "audio": round(audio_ms, 2),
                "feed": round(feed_ms, 2),
                "llm": round(llm_ms, 2),
                "tts": round(tts_ms, 2),
                "t2w": round(t2w_ms, 2),
                "total": round(total_ms, 2),
            },
        })
        if self._on_unit_done is not None:
            with self._work_cond:
                has_more_work = bool(
                    self._is_speaking
                    or self._has_unconsumed_input_locked()
                    or self._commit_requested
                    or self._commit_force_unit
                )
                eff_commit_seq = consumed_commit_seq if has_more_work else self._commit_seq
            self._on_unit_done(unit_idx, action, eff_commit_seq, has_more_work)

    def _tdm_worker_loop(self) -> None:
        try:
            last_unit_at = time.monotonic()
            while not self._stop_event.is_set():
                with self._work_cond:
                    while not self._stop_event.is_set() and not self._has_unit_work_locked():
                        if self._defer_work_notify:
                            self._work_cond.wait(timeout=0.05)
                            continue
                        now = time.monotonic()
                        frame_age = self._latest_frame.frame_age()
                        if self._is_speaking:
                            live_mic_active = (
                                self._input_mode in ("omni", "audio")
                                and self._last_audio_rx_at is not None
                                and (now - self._last_audio_rx_at) < 0.35
                            )
                            has_tts = bool(getattr(self._omni_acoustic, "has_tts", False))
                            if (
                                self._input_mode in ("omni", "audio")
                                and has_tts
                                and not live_mic_active
                                and self._acoustic.pending_count < 2
                            ):
                                break
                            rem = self._unit_interval_s - (now - last_unit_at)
                            if rem <= 0.0:
                                break
                            wait_s = min(0.25, rem)
                        elif frame_age is not None:
                            rem = self._unit_interval_s - frame_age
                            if rem <= 0.0:
                                break
                            wait_s = min(0.25, rem)
                        else:
                            wait_s = 0.25
                        self._work_cond.wait(timeout=wait_s)
                if self._stop_event.is_set():
                    return
                if self._barge_in_event.is_set():
                    self._execute_barge_in_worker()
                    last_unit_at = time.monotonic()
                    continue
                unit_started_at = time.monotonic()
                self._run_one_unit()
                last_unit_at = unit_started_at
        except Exception as exc:
            self._deferred_close_ids.clear()
            self._acoustic.cancel_and_reset()
            if not self._stop_event.is_set():
                self._safe_send_json({"type": "error", "code": "worker_error", "message": str(exc)})
                self._stop_event.set()
                self._unit_cancel.set()

    def _reset_engine_on_close_failure(self) -> None:
        """Reset/unload the underlying engine if `SCLOSE` failed so stale duplex state never poisons HTTP."""
        print("[strata] duplex SCLOSE failed or timed out; resetting engine to protect subsequent HTTP requests", flush=True)
        raw_eng = getattr(self._svc, "engine", None)
        unwrapped = _unwrap_strata_engine(raw_eng)
        candidates: list[Any] = []
        for obj in (raw_eng, unwrapped):
            if obj is not None and obj not in candidates:
                candidates.append(obj)
        for method_name in ("unload", "close"):
            for obj in candidates:
                fn = getattr(obj, method_name, None)
                if callable(fn):
                    try:
                        fn()
                        return
                    except Exception:
                        pass

    def _close_omni_bridges(self) -> None:
        seen: set[int] = set()
        for bridge in (self._omni_audio, self._omni_acoustic, self._omni):
            if bridge is None or id(bridge) in seen:
                continue
            seen.add(id(bridge))
            close_fn = getattr(bridge, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def _dispatch_ws_message(self, msg: WsMessage) -> None:
        if msg.is_text:
            self._handle_json_message(msg.text)
        elif msg.is_binary:
            self._handle_binary_message(msg.payload)

    def _finish_burst(self, burst_err: bool = False) -> None:
        with self._work_cond:
            if burst_err:
                self._stop_event.set()
                self._unit_cancel.set()
            self._defer_work_notify = False
            had_deferred = self._deferred_work_notify
            self._deferred_work_notify = False
            if not burst_err and (
                had_deferred
                or self._has_unit_work_locked()
                or self._is_speaking
                or self._latest_frame.has_frame()
            ):
                self._work_cond.notify_all()

    def run(self) -> None:
        """Run Thread-1 (WS Reader) until session closes or peer disconnects; clean up 100% in `finally`."""
        with _win_timer_period_1ms():
            try:
                first_msg = self._initial_message
                self._initial_message = None
                if first_msg is not None and not self._stop_event.is_set():
                    self._dispatch_ws_message(first_msg)
                while not self._stop_event.is_set():
                    try:
                        msg = self._ws.recv_frame(timeout=0.5)
                    except WsProtocolError as exc:
                        self._close_reason = f"protocol_error:{exc.code}"
                        break
                    except WsClosed as exc:
                        self._close_reason = f"ws_closed:{exc.code}"
                        break
                    if msg is None:
                        continue
                    if not self._started:
                        self._dispatch_ws_message(msg)
                        continue
                    with self._work_cond:
                        self._defer_work_notify = True
                        self._deferred_work_notify = False
                    self._burst_flush_immediate = False
                    self._burst_audio_woke = False
                    self._burst_saw_commit = False
                    coalesce_deadline: float | None = None
                    burst_err = False
                    try:
                        self._dispatch_ws_message(msg)
                        burst_count = 1
                        while (
                            burst_count < _WS_BURST_MAX_FRAMES
                            and not self._stop_event.is_set()
                            and not self._burst_flush_immediate
                        ):
                            try:
                                extra = self._ws.recv_frame(timeout=0.0)
                            except WsProtocolError as exc:
                                self._close_reason = f"protocol_error:{exc.code}"
                                burst_err = True
                                break
                            except WsClosed as exc:
                                self._close_reason = f"ws_closed:{exc.code}"
                                burst_err = True
                                break
                            if extra is None:
                                with self._work_cond:
                                    want_coalesce = (
                                        isinstance(self._ws, WsConnection)
                                        and self._deferred_work_notify
                                        and self._burst_audio_woke
                                        and not self._burst_saw_commit
                                        and not self._burst_flush_immediate
                                    )
                                if want_coalesce:
                                    if coalesce_deadline is None:
                                        coalesce_deadline = time.monotonic() + _WS_AUDIO_COALESCE_S
                                    rem = coalesce_deadline - time.monotonic()
                                    if rem > 0.0:
                                        try:
                                            extra = self._ws.recv_frame(timeout=rem)
                                        except WsProtocolError as exc:
                                            self._close_reason = f"protocol_error:{exc.code}"
                                            burst_err = True
                                            break
                                        except WsClosed as exc:
                                            self._close_reason = f"ws_closed:{exc.code}"
                                            burst_err = True
                                            break
                                if extra is None:
                                    break
                            self._dispatch_ws_message(extra)
                            burst_count += 1
                    finally:
                        self._finish_burst(burst_err=burst_err)
                    if burst_err:
                        break
            except Exception as exc:
                self._close_reason = "internal_error"
                self._safe_send_json({"type": "error", "code": "internal_error", "message": str(exc)})
            finally:
                self._stop_event.set()
                self._unit_cancel.set()
                # Unblock Thread-2 and Thread-3 lock-free before joining them.
                self._acoustic.cancel_and_reset()
                self._bridge.stop()
                self._close_omni_bridges()
                self._acoustic.stop(drain=False, timeout=2.0)
                with self._work_cond:
                    self._work_cond.notify_all()
                if self._worker_thread is not None and self._worker_thread.is_alive():
                    self._worker_thread.join(timeout=5.0)
                self._deferred_close_ids.clear()
                worker_stuck = self._worker_thread is not None and self._worker_thread.is_alive()
                sclose_ok = False
                if worker_stuck:
                    self._reset_engine_on_close_failure()
                    cleanup_tmp = getattr(self._bridge, "cleanup_temp_dir", None)
                    if callable(cleanup_tmp):
                        cleanup_tmp()
                else:
                    try:
                        res = _with_brief_fifo(self._svc, self._bridge.close, timeout_s=2.0)
                        sclose_ok = (res is not False)
                    except Exception:
                        try:
                            res = self._bridge.close()
                            sclose_ok = (res is not False)
                        except Exception:
                            sclose_ok = False
                    if not sclose_ok:
                        self._reset_engine_on_close_failure()
                if not self._ws.closed and self._close_reason == "client_request":
                    self._safe_send_json({"type": "session.closed", "reason": self._close_reason})
                self._ws.close(1000, self._close_reason)


DuplexSessionHandler = DuplexSessionRunner


def handle_duplex_websocket(handler: Any, svc: Any, *, keepalive_s: float = DEFAULT_KEEPALIVE_S) -> None:
    """Entry point invoked from `http_handler.py` `do_GET` for `/v1/realtime` and `/v1/duplex/ws`."""
    ws = accept_websocket(handler, svc, keepalive_s=keepalive_s)
    if ws is None:
        return
    proto = getattr(ws, "realtime_protocol", "auto")
    if not acquire_duplex_lease(svc):
        busy_msg = "another full-duplex session is already active"
        err_body = (
            {"type": "error", "event_id": f"evt_{uuid.uuid4().hex[:16]}", "error": {"type": "server_error", "code": "session_busy", "message": busy_msg}}
            if proto == "openai"
            else {"type": "error", "code": "session_busy", "message": busy_msg}
        )
        try:
            ws.send_json(err_body)
        except WsError:
            pass
        ws.close(1013, "session_busy")
        return
    try:
        from serve.server_parts.duplex_openai_rt import OPENAI_REALTIME_CLIENT_TYPES, OpenAIRealtimeAdapter

        if proto == "openai":
            OpenAIRealtimeAdapter(ws, svc).run()
            return
        if proto == "polystrata":
            DuplexSessionRunner(ws, svc).run()
            return
        first_msg: WsMessage | None = None
        while not ws.closed:
            try:
                first_msg = ws.recv_frame(timeout=0.5)
            except (WsClosed, WsProtocolError):
                first_msg = None
                break
            if first_msg is not None:
                break
        if first_msg is None:
            ws.close(1000, "peer_closed")
            return
        use_openai = False
        if first_msg.is_text:
            try:
                first_obj = json.loads(first_msg.text)
                use_openai = isinstance(first_obj, dict) and first_obj.get("type") in OPENAI_REALTIME_CLIENT_TYPES
            except ValueError:
                pass
        (OpenAIRealtimeAdapter if use_openai else DuplexSessionRunner)(ws, svc, initial_message=first_msg).run()
    finally:
        release_duplex_lease(svc)
