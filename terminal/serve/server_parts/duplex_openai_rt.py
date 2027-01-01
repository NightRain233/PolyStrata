"""OpenAI Realtime API compatibility adapter over PolyStrata's full-duplex TDM runner.

Pure Python 3.10+ standard library only (zero external dependencies, zero new environment switches).
Wraps ``DuplexSessionRunner`` via an in-process thread-safe virtual WebSocket proxy so the native
``polystrata.v1`` protocol stays 100% byte-identical while OpenAI Realtime SDKs and browser clients
can speak standard ``/v1/realtime`` events (plus backward-compatible vision extensions).
"""
from __future__ import annotations

import array
import base64
import binascii
import collections
import copy
from dataclasses import dataclass, field
import json
import math
import queue
import struct
import sys
import threading
from typing import Any, Callable
import uuid

from serve.server_parts.duplex_bridges import BIN_TAG_AUDIO_OUT, BIN_TAG_AUDIO_PCM16, BIN_TAG_VIDEO_JPEG
from serve.server_parts.duplex_session import DuplexSessionRunner
from serve.server_parts.duplex_ws import OP_BINARY, OP_TEXT, WsClosed, WsConnection, WsError, WsMessage, WsProtocolError

OPENAI_REALTIME_CLIENT_TYPES: frozenset[str] = frozenset({
    "session.update",
    "input_audio_buffer.append",
    "input_audio_buffer.commit",
    "input_audio_buffer.clear",
    "input_image_buffer.append",
    "conversation.item.create",
    "conversation.item.truncate",
    "response.create",
    "response.cancel",
})

MAX_IMAGE_BYTES = 4 * 1024 * 1024
_DEFAULT_TURN_DETECTION: dict[str, Any] = {
    "type": "server_vad",
    "threshold": 0.5,
    "prefix_padding_ms": 300,
    "silence_duration_ms": 500,
    "create_response": True,
    "interrupt_response": True,
}


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _normalize_openai_tools(raw_tools: Any) -> list[dict[str, Any]]:
    """Normalize flat Realtime tools and nested Chat Completions tools into one canonical list."""
    if not isinstance(raw_tools, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in raw_tools:
        if not isinstance(entry, dict):
            continue
        src = entry["function"] if isinstance(entry.get("function"), dict) else entry
        name = src.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        desc = src.get("description")
        params = src.get("parameters")
        out.append({
            "type": "function",
            "name": name.strip(),
            "description": str(desc) if isinstance(desc, str) else "",
            "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}},
        })
    return out


def _decode_image_payload(raw_value: Any) -> tuple[bytes | None, str | None]:
    """Decode raw base64 or ``data:image/...;base64,...`` image bytes with a strict 4 MiB ceiling."""
    if isinstance(raw_value, dict):
        raw_value = raw_value.get("url")
    if not isinstance(raw_value, str):
        return (None, "image payload must be a base64 string or data URI")
    text = raw_value.strip()
    if not text:
        return (None, "image payload is empty")
    if text.lower().startswith("data:"):
        header, sep, body = text.partition(",")
        if not sep or ";base64" not in header.lower():
            return (None, "data URI must be base64-encoded")
        b64_text = body.strip()
    elif "://" in text[:24]:
        return (None, "remote image URLs are not supported; send base64 or a data URI")
    else:
        b64_text = text
    if len(b64_text) > (MAX_IMAGE_BYTES * 4 // 3) + 64:
        return (None, f"image exceeds maximum size ({MAX_IMAGE_BYTES} bytes)")
    try:
        decoded = base64.b64decode(b64_text, validate=True)
    except (ValueError, binascii.Error):
        return (None, "invalid base64 image data")
    if not decoded:
        return (None, "image payload decoded to 0 bytes")
    if len(decoded) > MAX_IMAGE_BYTES:
        return (None, f"image exceeds maximum size ({MAX_IMAGE_BYTES} bytes)")
    return (decoded, None)


# ------------------------------------------------------------------ pure-stdlib 24 kHz -> 16 kHz PCM16 resampler


class Pcm24kTo16kResampler:
    """Streaming pure-stdlib 24 kHz -> 16 kHz mono PCM16 LE resampler (exact 3:2 linear interpolation).

    Maintains a 1-byte odd-chunk carry plus up to 2 leftover input samples across chunk boundaries so
    arbitrary chunk splits produce bit-identical output to single-shot conversion with zero clicks.
    """

    def __init__(self) -> None:
        self._byte_carry: bytes = b""
        self._sample_carry: array.array = array.array("h")

    def reset(self) -> None:
        self._byte_carry = b""
        self._sample_carry = array.array("h")

    def process(self, pcm16_24k: bytes) -> bytes:
        if not pcm16_24k:
            return b""
        raw = self._byte_carry + pcm16_24k if self._byte_carry else pcm16_24k
        if len(raw) & 1:
            self._byte_carry, raw = raw[-1:], raw[:-1]
        else:
            self._byte_carry = b""
        if not raw:
            return b""

        incoming = array.array("h")
        incoming.frombytes(raw)
        if sys.byteorder != "little":
            incoming.byteswap()
        if self._sample_carry:
            samples = array.array("h", self._sample_carry)
            samples.extend(incoming)
        else:
            samples = incoming

        n_groups = len(samples) // 3
        used = n_groups * 3
        self._sample_carry = array.array("h", samples[used:])
        if n_groups == 0:
            return b""

        out = array.array("h", [0]) * (2 * n_groups)
        out[0::2] = samples[0:used:3]
        out[1::2] = array.array("h", ((b + c) >> 1 for b, c in zip(samples[1:used:3], samples[2:used:3])))
        if sys.byteorder != "little":
            out.byteswap()
        return out.tobytes()

    def flush(self) -> bytes:
        """Emit any trailing 1-2 buffered samples at turn commit and clear carry state."""
        self._byte_carry = b""
        if not self._sample_carry:
            return b""
        out = array.array("h", self._sample_carry)
        self._sample_carry = array.array("h")
        if sys.byteorder != "little":
            out.byteswap()
        return out.tobytes()


# ------------------------------------------------------------------ lightweight RMS VAD tracker


class _SimpleVadTracker:
    """Pure-stdlib RMS energy voice-activity tracker for OpenAI Realtime ``server_vad``."""

    def __init__(self, turn_detection: dict[str, Any] | None = None) -> None:
        self.enabled, self.threshold, self.prefix_padding_ms, self.silence_duration_ms = False, 0.5, 300, 500
        self.interrupt_response, self.create_response = True, True
        self._in_speech, self._audio_ms, self._voiced_ms, self._silence_ms = False, 0.0, 0.0, 0.0
        self._item_id: str | None = None
        self.configure(turn_detection)

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def configure(self, turn_detection: dict[str, Any] | None) -> None:
        if not isinstance(turn_detection, dict):
            self.enabled, self._in_speech, self._voiced_ms, self._silence_ms = False, False, 0.0, 0.0
            return
        self.enabled = True
        try:
            self.threshold = max(0.0, min(1.0, float(turn_detection.get("threshold", 0.5))))
        except (TypeError, ValueError):
            self.threshold = 0.5
        raw_pad = turn_detection.get("prefix_padding_ms", 300)
        if isinstance(raw_pad, bool):
            self.prefix_padding_ms = 300
        else:
            try:
                self.prefix_padding_ms = max(0, min(2000, int(raw_pad)))
            except (TypeError, ValueError):
                self.prefix_padding_ms = 300
        try:
            self.silence_duration_ms = max(50, int(turn_detection.get("silence_duration_ms", 500)))
        except (TypeError, ValueError):
            self.silence_duration_ms = 500
        self.interrupt_response = bool(turn_detection.get("interrupt_response", True))
        self.create_response = bool(turn_detection.get("create_response", True))

    def reset(self) -> None:
        self._in_speech, self._audio_ms, self._voiced_ms, self._silence_ms, self._item_id = False, 0.0, 0.0, 0.0, None

    def consume_item_id(self) -> str | None:
        item_id = self._item_id
        self._item_id, self._in_speech, self._voiced_ms, self._silence_ms = None, False, 0.0, 0.0
        return item_id

    def feed(self, pcm16_16k: bytes, *, assistant_speaking: bool = False) -> list[tuple[str, int, str]]:
        usable = len(pcm16_16k) & ~1
        if usable <= 0:
            return []
        n_samples = usable // 2
        chunk_ms = n_samples * 1000.0 / 16000.0
        if not self.enabled:
            self._audio_ms += chunk_ms
            return []

        samples = array.array("h")
        samples.frombytes(pcm16_16k[:usable])
        if sys.byteorder != "little":
            samples.byteswap()
        rms = math.sqrt(sum(s * s for s in samples) / n_samples) / 32768.0
        rms_threshold = max(0.005, min(0.5, self.threshold * 0.06))
        if assistant_speaking and not self._in_speech:
            eff_threshold = min(0.8, rms_threshold * 1.8)
            onset_ms = max(float(self.prefix_padding_ms), 400.0)
        else:
            eff_threshold = rms_threshold
            onset_ms = float(self.prefix_padding_ms)

        events: list[tuple[str, int, str]] = []
        if rms >= eff_threshold:
            self._silence_ms = 0.0
            if not self._in_speech:
                self._voiced_ms += chunk_ms
                if self._voiced_ms >= onset_ms:
                    self._in_speech = True
                    self._item_id = _new_id("item")
                    start_ms = max(0, int(round(self._audio_ms + chunk_ms - self._voiced_ms)))
                    events.append(("speech_started", start_ms, self._item_id))
        elif self._in_speech:
            self._silence_ms += chunk_ms
            if self._silence_ms >= float(self.silence_duration_ms):
                self._in_speech = False
                self._voiced_ms = 0.0
                events.append(("speech_stopped", int(round(self._audio_ms + chunk_ms)), self._item_id or _new_id("item")))
        else:
            self._voiced_ms = 0.0
        self._audio_ms += chunk_ms
        return events


# ------------------------------------------------------------------ in-process Virtual WS Proxy


class _VirtualDuplexWs:
    """Thread-safe in-process WsConnection stand-in bridging OpenAIRealtimeAdapter and DuplexSessionRunner."""

    def __init__(
        self,
        *,
        on_json: Callable[[dict[str, Any]], None],
        on_binary: Callable[[bytes], None],
        on_close: Callable[[int, str], None],
    ) -> None:
        self._on_json, self._on_binary, self._on_close = on_json, on_binary, on_close
        self._rx_queue: queue.Queue[WsMessage | None] = queue.Queue()
        self._lock = threading.Lock()
        self._closed, self._close_code, self._close_reason = False, 1000, ""

    @property
    def closed(self) -> bool:
        return self._closed

    def enqueue_json(self, obj: dict[str, Any]) -> None:
        if not self._closed:
            payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._rx_queue.put(WsMessage(opcode=OP_TEXT, payload=payload))

    def enqueue_binary(self, data: bytes) -> None:
        if not self._closed:
            self._rx_queue.put(WsMessage(opcode=OP_BINARY, payload=bytes(data)))

    def recv_frame(self, timeout: float | None = 0.5) -> WsMessage | None:
        try:
            msg = self._rx_queue.get(timeout=timeout)
        except queue.Empty:
            if self._closed:
                raise WsClosed(self._close_code, self._close_reason) from None
            return None
        if msg is None:
            raise WsClosed(self._close_code, self._close_reason)
        return msg

    def send_json(self, obj: Any) -> None:
        if self._closed:
            raise WsClosed(self._close_code, self._close_reason)
        if isinstance(obj, dict):
            self._on_json(obj)

    def send_binary(self, data: bytes) -> None:
        if self._closed:
            raise WsClosed(self._close_code, self._close_reason)
        self._on_binary(bytes(data))

    def close(self, code: int = 1000, reason: str = "") -> None:
        fire_cb = False
        with self._lock:
            if not self._closed:
                self._closed, self._close_code, self._close_reason = True, int(code), str(reason)
                self._rx_queue.put(None)
                fire_cb = True
        if fire_cb:
            self._on_close(int(code), str(reason))


# ------------------------------------------------------------------ OpenAI Realtime Adapter


@dataclass
class _ActiveResponse:
    response_id: str
    modalities: list[str]
    expect_audio: bool
    output_items: list[dict[str, Any]] = field(default_factory=list)
    msg_item_id: str | None = None
    msg_output_index: int = -1
    part_added: bool = False
    part_type: str = "audio"
    transcript: list[str] = field(default_factory=list)
    audio_emitted: bool = False
    audio_done: bool = False
    turn_eos_seen: bool = False
    acoustic_failed: bool = False
    defer_finalize: bool = False
    max_unit_index: int = -1
    paired_with_response_create: bool = False
    from_unpaired_client_input: bool = False


class OpenAIRealtimeAdapter:
    """OpenAI Realtime API protocol adapter backed by PolyStrata's ``DuplexSessionRunner``."""

    def __init__(
        self,
        ws: WsConnection,
        svc: Any,
        *,
        initial_message: WsMessage | None = None,
        bridge: Any = None,
        omni: Any = None,
        vision_encoder: Any = None,
    ) -> None:
        self._ws, self._svc, self._initial_message = ws, svc, initial_message
        self._bridge_override, self._omni_override, self._vision_override = bridge, omni, vision_encoder

        self._session: dict[str, Any] = {
            "id": _new_id("sess"),
            "object": "realtime.session",
            "model": str(getattr(svc, "model", "") or "minicpm-o-5.5"),
            "modalities": ["text", "audio"],
            "instructions": "",
            "voice": "alloy",
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_transcription": None,
            "turn_detection": dict(_DEFAULT_TURN_DETECTION),
            "tools": [],
            "tool_choice": "auto",
            "temperature": 0.8,
            "max_response_output_tokens": "inf",
        }
        self._canonical_tools: list[dict[str, Any]] = []
        self._resampler = Pcm24kTo16kResampler()
        self._pcm16k_byte_carry = b""
        self._vad = _SimpleVadTracker(self._session["turn_detection"])
        self._vad_pre_roll: collections.deque[bytes] = collections.deque()
        self._vad_pre_roll_bytes: int = 0

        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._close_reason = "peer_closed"

        self._vws: _VirtualDuplexWs | None = None
        self._runner: DuplexSessionRunner | None = None
        self._runner_thread: threading.Thread | None = None
        self._runner_started = self._runner_failed = False
        self._ready_event = threading.Event()
        self._ready_ok = self._ready_error_emitted = False
        self._runner_caps: dict[str, bool] = {"has_audio": False, "has_tts": False, "has_t2w": False, "has_vision": False}

        self._resp: _ActiveResponse | None = None
        self._last_item_id: str | None = None
        self._pending_barge_acks: int = 0
        self._next_commit_seq: int = 0
        self._pending_explicit_commits: collections.deque[int] = collections.deque()
        self._pending_instructions_update: str | None = None
        self._last_finalized_unit_index: int = -1
        self._last_unit_state_index: int = -1
        self._turn_unit_pending_for: int | None = None
        self._unpaired_input_min_units: collections.deque[int] = collections.deque()
        self._unpaired_completed_auto_response: bool = False
        self._buffered_audio_for_commit: bool = False
        self._pending_audio_meta: tuple[int, int, bool] | None = None

    def _emit(self, payload: dict[str, Any]) -> None:
        if self._ws.closed:
            return
        if "event_id" not in payload:
            payload = {"event_id": _new_id("evt"), **payload}
        try:
            self._ws.send_json(payload)
        except WsError:
            self._stop_event.set()

    def _emit_error(self, message: str, *, code: str = "invalid_request_error", err_type: str = "invalid_request_error") -> None:
        self._emit({"type": "error", "error": {"type": err_type, "code": code, "message": str(message)}})

    # ---- lazy DuplexSessionRunner lifecycle

    def _choose_input_mode(self, *, saw_audio: bool = False, saw_image: bool = False) -> str:
        has_vision = (
            self._vision_override is not None
            or getattr(self._svc, "_duplex_vision_encoder", None) is not None
            or getattr(self._svc, "vision", None) is not None
        )
        return "omni" if (saw_image or has_vision) else "audio"

    def _ensure_runner_started(self, *, saw_audio: bool = False, saw_image: bool = False) -> bool:
        if self._runner_started:
            return True
        if self._runner_failed:
            return False

        input_mode = self._choose_input_mode(saw_audio=saw_audio, saw_image=saw_image)
        self._ready_event.clear()
        self._ready_ok = self._ready_error_emitted = False

        self._vws = _VirtualDuplexWs(on_json=self._on_runner_json, on_binary=self._on_runner_binary, on_close=self._on_runner_close)
        self._runner = DuplexSessionRunner(
            self._vws,  # type: ignore[arg-type]
            self._svc,
            bridge=self._bridge_override,
            omni=self._omni_override,
            vision_encoder=self._vision_override,
            on_acoustic_turn_done=self._on_acoustic_turn_done,
            on_unit_done=self._on_runner_unit_done,
        )
        self._runner_thread = threading.Thread(target=self._runner.run, daemon=True, name="strata-openai-rt-runner")
        self._runner_thread.start()

        with self._state_lock:
            instructions = str(self._session.get("instructions") or "").strip()
            tools_copy = copy.deepcopy(self._canonical_tools)
        start_msg: dict[str, Any] = {"type": "session.start", "input_mode": input_mode, "async_acoustic": True}
        if instructions:
            start_msg["system_prompt"] = instructions
        if tools_copy:
            start_msg["tools"] = tools_copy
        self._vws.enqueue_json(start_msg)

        if not self._ready_event.wait(timeout=30.0):
            self._runner_failed = True
            self._emit_error("timed out starting duplex session", code="session_timeout", err_type="server_error")
            self._stop_event.set()
            return False
        if not self._ready_ok:
            self._runner_failed = True
            if not self._ready_error_emitted:
                self._emit_error("failed to start duplex session", code="session_start_failed", err_type="server_error")
            self._stop_event.set()
            return False
        self._runner_started = True
        return True

    # ---- response & barge-in state machine (caller holds self._state_lock)

    def _next_unit_index_locked(self) -> int:
        resp_unit = self._resp.max_unit_index if self._resp is not None else -1
        return max(self._last_unit_state_index, self._last_finalized_unit_index, resp_unit) + 1

    def _record_unpaired_input_locked(self, target_unit: int) -> None:
        if not self._unpaired_input_min_units or self._unpaired_input_min_units[-1] < target_unit:
            self._unpaired_input_min_units.append(target_unit)

    def _ensure_response_locked(self) -> _ActiveResponse:
        if self._resp is not None:
            return self._resp
        paired = False
        if self._pending_explicit_commits:
            self._pending_explicit_commits.popleft()
            paired = True
        from_unpaired_input = False
        if not paired and self._unpaired_input_min_units:
            self._unpaired_input_min_units.popleft()
            from_unpaired_input = True
        self._unpaired_completed_auto_response = False
        modalities = list(self._session.get("modalities") or ["text", "audio"])
        expect_audio = bool("audio" in modalities and self._runner_caps.get("has_tts") and self._runner_caps.get("has_t2w"))
        resp = _ActiveResponse(
            response_id=_new_id("resp"),
            modalities=modalities,
            expect_audio=expect_audio,
            part_type="audio" if "audio" in modalities else "text",
            paired_with_response_create=paired,
            from_unpaired_client_input=from_unpaired_input,
        )
        self._resp = resp
        self._emit({
            "type": "response.created",
            "response": {"id": resp.response_id, "object": "realtime.response", "status": "in_progress", "status_details": None, "output": [], "modalities": list(modalities)},
        })
        return resp

    def _ensure_message_part_locked(self) -> _ActiveResponse:
        resp = self._ensure_response_locked()
        if resp.msg_item_id is None:
            resp.msg_item_id = _new_id("item")
            resp.msg_output_index = len(resp.output_items)
            self._emit({
                "type": "response.output_item.added",
                "response_id": resp.response_id,
                "output_index": resp.msg_output_index,
                "item": {"id": resp.msg_item_id, "object": "realtime.item", "type": "message", "status": "in_progress", "role": "assistant", "content": []},
            })
        if not resp.part_added:
            resp.part_added = True
            part = {"type": "audio", "transcript": ""} if resp.part_type == "audio" else {"type": "text", "text": ""}
            self._emit({
                "type": "response.content_part.added",
                "response_id": resp.response_id,
                "item_id": resp.msg_item_id,
                "output_index": resp.msg_output_index,
                "content_index": 0,
                "part": part,
            })
        return resp

    def _close_message_item_locked(self, *, status: str) -> None:
        resp = self._resp
        if resp is None or resp.msg_item_id is None:
            return
        full_text = "".join(resp.transcript)
        base = {"response_id": resp.response_id, "item_id": resp.msg_item_id, "output_index": resp.msg_output_index, "content_index": 0}
        content: list[dict[str, Any]] = []
        if resp.part_added:
            if resp.part_type == "audio":
                if status == "completed":
                    if resp.audio_emitted and not resp.audio_done:
                        resp.audio_done = True
                        self._emit({"type": "response.audio.done", **base})
                    self._emit({"type": "response.audio_transcript.done", **base, "transcript": full_text})
                part_obj: dict[str, Any] = {"type": "audio", "transcript": full_text}
            else:
                if status == "completed":
                    self._emit({"type": "response.text.done", **base, "text": full_text})
                part_obj = {"type": "text", "text": full_text}
            self._emit({"type": "response.content_part.done", **base, "part": part_obj})
            content.append(part_obj)
        item_obj = {"id": resp.msg_item_id, "object": "realtime.item", "type": "message", "status": status, "role": "assistant", "content": content}
        self._emit({"type": "response.output_item.done", "response_id": resp.response_id, "output_index": resp.msg_output_index, "item": item_obj})
        resp.output_items.append(item_obj)
        self._last_item_id = resp.msg_item_id
        resp.msg_item_id, resp.part_added = None, False

    def _finalize_response_locked(self, *, status: str, cancel_reason: str | None = None) -> None:
        resp = self._resp
        if resp is None:
            return
        if resp.msg_item_id is not None:
            self._close_message_item_locked(status="completed" if status == "completed" else "incomplete")
        if resp.max_unit_index > self._last_finalized_unit_index:
            self._last_finalized_unit_index = resp.max_unit_index
        status_details = {"type": "cancelled", "reason": cancel_reason or "client_cancelled"} if status == "cancelled" else None
        self._emit({
            "type": "response.done",
            "response": {"id": resp.response_id, "object": "realtime.response", "status": status, "status_details": status_details, "output": list(resp.output_items), "modalities": list(resp.modalities)},
        })
        if resp.max_unit_index >= 0:
            while self._unpaired_input_min_units and self._unpaired_input_min_units[0] <= resp.max_unit_index:
                self._unpaired_input_min_units.popleft()
        if (
            self._turn_unit_pending_for is not None
            and resp.max_unit_index >= self._turn_unit_pending_for
            and not self._unpaired_input_min_units
            and not self._pending_explicit_commits
        ):
            self._turn_unit_pending_for = None
        self._unpaired_completed_auto_response = (
            status == "completed"
            and resp.from_unpaired_client_input
            and not resp.paired_with_response_create
            and not self._unpaired_input_min_units
        )
        self._resp = None

    def _cancel_active_locked(self, *, reason: str = "client_cancelled") -> bool:
        """Cancel any active/pending response under ``self._state_lock``; returns True if runner barge-in must be queued."""
        self._pending_explicit_commits.clear()
        self._turn_unit_pending_for = None
        self._unpaired_input_min_units.clear()
        self._unpaired_completed_auto_response = False
        if self._resp is not None:
            self._finalize_response_locked(status="cancelled", cancel_reason=reason)
        if self._runner_started and self._vws is not None and not self._vws.closed:
            self._pending_barge_acks += 1
            self._pending_audio_meta = None
            return True
        return False

    def _on_acoustic_turn_done(self, unit_idx: int, _emitted_pcm: bool) -> None:
        with self._state_lock:
            if self._pending_barge_acks > 0 or self._resp is None:
                return
            if unit_idx >= 0 and unit_idx <= self._last_finalized_unit_index:
                return
            if unit_idx >= 0:
                self._resp.max_unit_index = max(self._resp.max_unit_index, unit_idx)
            if self._resp.part_type == "audio" and self._resp.audio_emitted and not self._resp.audio_done:
                self._resp.audio_done = True
                self._emit({
                    "type": "response.audio.done",
                    "response_id": self._resp.response_id,
                    "item_id": self._resp.msg_item_id,
                    "output_index": self._resp.msg_output_index,
                    "content_index": 0,
                })
            else:
                self._resp.audio_done = True
            if self._resp.turn_eos_seen and not self._resp.defer_finalize:
                self._finalize_response_locked(status="completed")

    def _on_runner_unit_done(self, unit_idx: int, action: str, consumed_commit_seq: int, has_more_work: bool) -> None:
        with self._state_lock:
            while self._unpaired_input_min_units and self._unpaired_input_min_units[0] <= unit_idx:
                self._unpaired_input_min_units.popleft()
            if (
                self._pending_barge_acks == 0
                and action == "listen"
                and self._resp is None
                and unit_idx > self._last_finalized_unit_index
                and not has_more_work
                and bool(self._pending_explicit_commits)
                and consumed_commit_seq >= self._pending_explicit_commits[0]
            ):
                resp = self._ensure_response_locked()
                resp.max_unit_index = max(resp.max_unit_index, unit_idx)
                self._finalize_response_locked(status="completed")

    # ---- Runner -> OpenAI Realtime translation callbacks

    def _on_runner_json(self, payload: dict[str, Any]) -> None:
        mtype = payload.get("type")
        if mtype == "session.ready":
            for k in ("has_audio", "has_tts", "has_t2w", "has_vision"):
                self._runner_caps[k] = bool(payload.get(k, False))
            self._ready_ok = True
            self._ready_event.set()
            return
        if mtype == "error":
            code = str(payload.get("code") or "server_error")
            self._emit_error(str(payload.get("message") or "internal duplex error"), code=code, err_type="server_error")
            if not self._ready_event.is_set():
                self._ready_ok, self._ready_error_emitted = False, True
                self._ready_event.set()
            if code == "acoustic_error":
                with self._state_lock:
                    if self._resp is not None:
                        self._resp.acoustic_failed = True
                        if self._resp.turn_eos_seen and not self._resp.defer_finalize:
                            st = "completed" if (self._resp.transcript or self._resp.audio_emitted) else "failed"
                            self._finalize_response_locked(status=st)
            return
        if mtype == "barge_in.ack":
            with self._state_lock:
                self._pending_barge_acks = max(0, self._pending_barge_acks - 1)
                self._pending_audio_meta = None
                if not self._unpaired_input_min_units and not self._pending_explicit_commits:
                    self._turn_unit_pending_for = None
                if self._resp is not None:
                    self._finalize_response_locked(status="cancelled", cancel_reason="client_cancelled")
            return
        if mtype == "text.delta":
            delta = str(payload.get("text") or "")
            if payload.get("channel") != "speak" or not delta:
                return
            unit_idx = int(payload.get("unit_index", -1))
            with self._state_lock:
                if self._pending_barge_acks > 0:
                    return
                resp = self._ensure_message_part_locked()
                if unit_idx >= 0:
                    resp.max_unit_index = max(resp.max_unit_index, unit_idx)
                resp.transcript.append(delta)
                ev_type = "response.audio_transcript.delta" if resp.part_type == "audio" else "response.text.delta"
                self._emit({"type": ev_type, "response_id": resp.response_id, "item_id": resp.msg_item_id, "output_index": resp.msg_output_index, "content_index": 0, "delta": delta})
            return
        if mtype == "tts.audio":
            unit_idx = int(payload.get("unit_index", -1))
            with self._state_lock:
                if self._pending_barge_acks > 0:
                    return
                if unit_idx >= 0 and unit_idx <= self._last_finalized_unit_index:
                    return
                if self._resp is not None and unit_idx >= 0:
                    self._resp.max_unit_index = max(self._resp.max_unit_index, unit_idx)
                self._pending_audio_meta = (unit_idx, int(payload.get("seq", -1)), bool(payload.get("eos", False)))
            return
        if mtype == "turn.eos":
            unit_idx = int(payload.get("unit_index", -1))
            with self._state_lock:
                if self._pending_barge_acks > 0 or self._resp is None:
                    return
                if unit_idx >= 0:
                    self._resp.max_unit_index = max(self._resp.max_unit_index, unit_idx)
                self._resp.turn_eos_seen = True
                wait_audio = (
                    self._resp.expect_audio
                    and not self._resp.audio_done
                    and not self._resp.acoustic_failed
                    and (bool(self._resp.transcript) or self._resp.audio_emitted)
                )
                if not wait_audio and not self._resp.defer_finalize:
                    self._finalize_response_locked(status="completed")
            return
        if mtype == "unit.state":
            unit_idx = int(payload.get("unit_index", -1))
            with self._state_lock:
                if unit_idx > self._last_unit_state_index:
                    self._last_unit_state_index = unit_idx
                if self._turn_unit_pending_for is not None and unit_idx >= self._turn_unit_pending_for:
                    self._turn_unit_pending_for = None
                if (
                    self._resp is not None
                    and self._resp.turn_eos_seen
                    and not self._resp.defer_finalize
                    and not payload.get("acoustic_queued", False)
                ):
                    acoustic = getattr(self._runner, "_acoustic", None)
                    if acoustic is None or acoustic.wait_idle(timeout=0.0):
                        self._finalize_response_locked(status="completed")
            return
        if mtype == "tool.call":
            unit_idx = int(payload.get("unit_index", -1))
            need_drain_filler = False
            with self._state_lock:
                if self._pending_barge_acks > 0:
                    return
                if self._resp is not None and self._resp.msg_item_id is not None and self._resp.expect_audio and not self._resp.audio_done:
                    self._resp.defer_finalize = True
                    need_drain_filler = True
            if need_drain_filler:
                acoustic = getattr(self._runner, "_acoustic", None)
                if acoustic is not None:
                    acoustic.wait_idle(timeout=2.0)
            with self._state_lock:
                if self._pending_barge_acks > 0:
                    return
                if self._resp is not None:
                    self._resp.defer_finalize = False
                resp = self._ensure_response_locked()
                if unit_idx >= 0:
                    resp.max_unit_index = max(resp.max_unit_index, unit_idx)
                if resp.msg_item_id is not None:
                    self._close_message_item_locked(status="completed")
                call_id = str(payload.get("tool_call_id") or _new_id("call"))
                name = str(payload.get("name") or "")
                raw_args = payload.get("arguments", {})
                args_json = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
                item_id, out_idx = _new_id("item"), len(resp.output_items)
                base = {"response_id": resp.response_id, "item_id": item_id, "output_index": out_idx, "call_id": call_id}
                self._emit({
                    "type": "response.output_item.added",
                    "response_id": resp.response_id,
                    "output_index": out_idx,
                    "item": {"id": item_id, "object": "realtime.item", "type": "function_call", "status": "in_progress", "call_id": call_id, "name": name, "arguments": ""},
                })
                self._emit({"type": "response.function_call_arguments.delta", **base, "delta": args_json})
                self._emit({"type": "response.function_call_arguments.done", **base, "name": name, "arguments": args_json})
                done_item = {"id": item_id, "object": "realtime.item", "type": "function_call", "status": "completed", "call_id": call_id, "name": name, "arguments": args_json}
                self._emit({"type": "response.output_item.done", "response_id": resp.response_id, "output_index": out_idx, "item": done_item})
                resp.output_items.append(done_item)
                self._last_item_id = item_id
                self._finalize_response_locked(status="completed")

    def _on_runner_binary(self, data: bytes) -> None:
        if len(data) < 9 or data[0] != BIN_TAG_AUDIO_OUT:
            return
        unit_idx, seq = struct.unpack_from("<II", data, 1)
        pcm = data[9:]
        with self._state_lock:
            if self._pending_barge_acks > 0:
                self._pending_audio_meta = None
                return
            if unit_idx <= self._last_finalized_unit_index:
                if self._pending_audio_meta is not None and self._pending_audio_meta[0] == unit_idx:
                    self._pending_audio_meta = None
                return
            meta, self._pending_audio_meta = self._pending_audio_meta, None
            is_eos = bool(meta is not None and meta[0] == unit_idx and meta[1] == seq and meta[2])
            if "audio" not in (self._session.get("modalities") or ()):
                if is_eos and self._resp is not None and self._resp.turn_eos_seen and not self._resp.defer_finalize:
                    self._finalize_response_locked(status="completed")
                return
            if self._resp is None and not pcm:
                return
            resp = self._ensure_message_part_locked()
            resp.max_unit_index = max(resp.max_unit_index, unit_idx)
            base = {"response_id": resp.response_id, "item_id": resp.msg_item_id, "output_index": resp.msg_output_index, "content_index": 0}
            if pcm and resp.part_type == "audio":
                resp.audio_emitted = True
                self._emit({"type": "response.audio.delta", **base, "delta": base64.b64encode(pcm).decode("ascii")})
            if is_eos:
                if resp.part_type == "audio" and not resp.audio_done:
                    resp.audio_done = True
                    self._emit({"type": "response.audio.done", **base})
                if resp.turn_eos_seen and not resp.defer_finalize:
                    self._finalize_response_locked(status="completed")

    def _on_runner_close(self, _code: int, _reason: str) -> None:
        if not self._ready_event.is_set():
            self._ready_ok = False
            self._ready_event.set()
        self._stop_event.set()

    # ---- OpenAI Realtime client -> Runner translation

    def _handle_session_update(self, msg: dict[str, Any]) -> None:
        cfg = msg.get("session")
        if not isinstance(cfg, dict):
            self._emit_error("session.update requires a 'session' object", code="invalid_session")
            return
        new_mods: list[str] | None = None
        if "modalities" in cfg:
            raw_mods = cfg["modalities"]
            if not isinstance(raw_mods, list) or not raw_mods or any(m not in ("text", "audio") for m in raw_mods):
                self._emit_error("modalities must be a non-empty list of 'text' and/or 'audio'", code="invalid_modalities")
                return
            new_mods = list(dict.fromkeys(raw_mods))
        new_in_fmt: str | None = None
        if "input_audio_format" in cfg:
            fmt = str(cfg["input_audio_format"] or "").strip().lower()
            if fmt not in ("pcm16", "pcm16_16k"):
                self._emit_error(f"unsupported input_audio_format: {fmt!r}", code="unsupported_audio_format")
                return
            new_in_fmt = fmt
        new_out_fmt: str | None = None
        if "output_audio_format" in cfg:
            ofmt = str(cfg["output_audio_format"] or "").strip().lower()
            if ofmt != "pcm16":
                self._emit_error(f"unsupported output_audio_format: {ofmt!r}", code="unsupported_audio_format")
                return
            new_out_fmt = ofmt
        has_td = "turn_detection" in cfg
        new_td: dict[str, Any] | None = None
        if has_td:
            td = cfg["turn_detection"]
            if td is not None and not isinstance(td, dict):
                self._emit_error("turn_detection must be an object or null", code="invalid_turn_detection")
                return
            new_td = {**_DEFAULT_TURN_DETECTION, **td} if isinstance(td, dict) else None
        has_tools = "tools" in cfg
        norm_tools = _normalize_openai_tools(cfg["tools"]) if has_tools else None

        with self._state_lock:
            if has_tools and self._runner_started and norm_tools != self._canonical_tools:
                self._emit_error(
                    "updating tools after session start is not supported; send session.update before the first audio, image, or message event",
                    code="tools_update_unsupported",
                )
                return
            self._unpaired_completed_auto_response = False
            if new_mods is not None:
                self._session["modalities"] = new_mods
            if new_in_fmt is not None and new_in_fmt != self._session["input_audio_format"]:
                self._resampler.reset()
                self._pcm16k_byte_carry = b""
                self._session["input_audio_format"] = new_in_fmt
            if new_out_fmt is not None:
                self._session["output_audio_format"] = new_out_fmt
            if "voice" in cfg and isinstance(cfg["voice"], str) and cfg["voice"].strip():
                self._session["voice"] = cfg["voice"].strip()
            if "input_audio_transcription" in cfg:
                self._session["input_audio_transcription"] = cfg["input_audio_transcription"]
            if has_td:
                self._session["turn_detection"] = new_td
                self._vad.configure(new_td)
                if new_td is None:
                    self._clear_vad_pre_roll()
            if has_tools and norm_tools is not None and not self._runner_started:
                self._canonical_tools = norm_tools
                self._session["tools"] = copy.deepcopy(norm_tools)
            if "tool_choice" in cfg:
                self._session["tool_choice"] = cfg["tool_choice"]
            if "temperature" in cfg and isinstance(cfg["temperature"], (int, float)) and not isinstance(cfg["temperature"], bool):
                self._session["temperature"] = float(cfg["temperature"])
            if "max_response_output_tokens" in cfg:
                self._session["max_response_output_tokens"] = cfg["max_response_output_tokens"]
            if "instructions" in cfg and cfg["instructions"] is not None:
                text_inst = str(cfg["instructions"])
                if text_inst != self._session["instructions"]:
                    self._session["instructions"] = text_inst
                    if self._runner_started:
                        self._pending_instructions_update = text_inst
            snap = copy.deepcopy(self._session)
        self._emit({"type": "session.updated", "session": snap})

    def _vad_pre_roll_cap_bytes(self) -> int:
        cap_ms = min(2000, max(self._vad.prefix_padding_ms, 200))
        return cap_ms * 32

    def _clear_vad_pre_roll(self) -> None:
        self._vad_pre_roll.clear()
        self._vad_pre_roll_bytes = 0

    def _push_vad_pre_roll(self, pcm16_16k: bytes) -> None:
        if not pcm16_16k:
            return
        cap = self._vad_pre_roll_cap_bytes()
        if len(pcm16_16k) >= cap:
            self._vad_pre_roll.clear()
            trimmed = pcm16_16k[-cap:] if cap > 0 else b""
            if len(trimmed) & 1:
                trimmed = trimmed[1:]
            if trimmed:
                self._vad_pre_roll.append(trimmed)
            self._vad_pre_roll_bytes = len(trimmed)
            return
        self._vad_pre_roll.append(pcm16_16k)
        self._vad_pre_roll_bytes += len(pcm16_16k)
        while self._vad_pre_roll_bytes > cap and self._vad_pre_roll:
            excess = self._vad_pre_roll_bytes - cap
            head = self._vad_pre_roll[0]
            if len(head) <= excess:
                self._vad_pre_roll.popleft()
                self._vad_pre_roll_bytes -= len(head)
            else:
                drop = excess + (excess & 1)
                if drop >= len(head):
                    self._vad_pre_roll.popleft()
                    self._vad_pre_roll_bytes -= len(head)
                else:
                    self._vad_pre_roll[0] = head[drop:]
                    self._vad_pre_roll_bytes -= drop

    def _flush_vad_pre_roll(self) -> None:
        if not self._vad_pre_roll or self._vws is None:
            self._clear_vad_pre_roll()
            return
        while self._vad_pre_roll:
            chunk = self._vad_pre_roll.popleft()
            if chunk:
                self._vws.enqueue_binary(bytes([BIN_TAG_AUDIO_PCM16]) + chunk)
        self._vad_pre_roll_bytes = 0

    def _handle_input_audio_append(self, msg: dict[str, Any]) -> None:
        raw_b64 = msg.get("audio")
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            self._emit_error("input_audio_buffer.append requires non-empty base64 'audio'", code="invalid_audio")
            return
        try:
            pcm_raw = base64.b64decode(raw_b64, validate=True)
        except (ValueError, binascii.Error):
            self._emit_error("invalid base64 in input_audio_buffer.append", code="invalid_audio")
            return
        if not pcm_raw or not self._ensure_runner_started(saw_audio=True):
            return

        with self._state_lock:
            in_fmt = self._session["input_audio_format"]
            vad_enabled = self._vad.enabled
            resp_active = self._resp is not None
            turn_pending = self._turn_unit_pending_for is not None
            if not vad_enabled:
                self._unpaired_completed_auto_response = False
                self._buffered_audio_for_commit = True
        if in_fmt == "pcm16_16k":
            buf = self._pcm16k_byte_carry + pcm_raw if self._pcm16k_byte_carry else pcm_raw
            self._pcm16k_byte_carry, pcm16_16k = (buf[-1:], buf[:-1]) if (len(buf) & 1) else (b"", buf)
        else:
            pcm16_16k = self._resampler.process(pcm_raw)
        if not pcm16_16k or self._vws is None:
            return

        was_in_speech = self._vad.in_speech
        speech_started = False
        speech_stopped = False
        for ev_kind, ev_ms, ev_item_id in self._vad.feed(pcm16_16k, assistant_speaking=resp_active):
            if ev_kind == "speech_started":
                speech_started = True
                send_runner_barge = False
                with self._state_lock:
                    self._unpaired_completed_auto_response = False
                    self._emit({"type": "input_audio_buffer.speech_started", "audio_start_ms": ev_ms, "item_id": ev_item_id})
                    if self._resp is not None and self._vad.interrupt_response:
                        send_runner_barge = self._cancel_active_locked(reason="turn_detected")
                if send_runner_barge and self._vws is not None:
                    self._vws.enqueue_json({"type": "control.barge_in", "played_ms": 0.0})
            elif ev_kind == "speech_stopped":
                speech_stopped = True
                self._emit({"type": "input_audio_buffer.speech_stopped", "audio_end_ms": ev_ms, "item_id": ev_item_id})

        if not vad_enabled:
            self._vws.enqueue_binary(bytes([BIN_TAG_AUDIO_PCM16]) + pcm16_16k)
        elif was_in_speech or self._vad.in_speech or speech_started or speech_stopped:
            if not was_in_speech and (speech_started or self._vad.in_speech):
                self._flush_vad_pre_roll()
            self._buffered_audio_for_commit = True
            self._vws.enqueue_binary(bytes([BIN_TAG_AUDIO_PCM16]) + pcm16_16k)
        elif resp_active or turn_pending:
            self._vws.enqueue_binary(bytes([BIN_TAG_AUDIO_PCM16]) + pcm16_16k)
        else:
            self._push_vad_pre_roll(pcm16_16k)
        if speech_stopped and self._vad.create_response:
            with self._state_lock:
                self._unpaired_completed_auto_response = False
                idle = self._resp is None
                if idle:
                    pending_inst = self._pending_instructions_update
                    self._pending_instructions_update = None
                    self._buffered_audio_for_commit = False
                    target_unit = self._next_unit_index_locked()
                    while self._unpaired_input_min_units and self._unpaired_input_min_units[0] <= target_unit:
                        self._unpaired_input_min_units.popleft()
                    self._turn_unit_pending_for = target_unit
                else:
                    pending_inst = None
            if idle:
                tail = self._resampler.flush()
                self._pcm16k_byte_carry = b""
                if tail:
                    self._vws.enqueue_binary(bytes([BIN_TAG_AUDIO_PCM16]) + tail)
                item_id = self._vad.consume_item_id() or _new_id("item")
                prev_id, self._last_item_id = self._last_item_id, item_id
                self._emit({"type": "input_audio_buffer.committed", "previous_item_id": prev_id, "item_id": item_id})
                commit_msg: dict[str, Any] = {"type": "unit.commit"}
                if pending_inst:
                    commit_msg["text"] = pending_inst
                self._vws.enqueue_json(commit_msg)

    def _handle_input_audio_clear(self) -> None:
        self._resampler.reset()
        self._pcm16k_byte_carry = b""
        self._vad.reset()
        self._clear_vad_pre_roll()
        with self._state_lock:
            self._buffered_audio_for_commit = False
            self._turn_unit_pending_for = None
            self._unpaired_input_min_units.clear()
            self._unpaired_completed_auto_response = False
        if self._runner_started and self._vws is not None:
            self._vws.enqueue_json({"type": "input.clear"})
        self._emit({"type": "input_audio_buffer.cleared"})

    def _handle_input_audio_commit(self) -> None:
        if not self._ensure_runner_started(saw_audio=True):
            return
        self._pcm16k_byte_carry = b""
        has_pre_roll = self._vad_pre_roll_bytes > 0
        tail = b""
        if self._vws is not None:
            self._flush_vad_pre_roll()
            tail = self._resampler.flush()
            if tail:
                self._vws.enqueue_binary(bytes([BIN_TAG_AUDIO_PCM16]) + tail)
        item_id = self._vad.consume_item_id() or _new_id("item")
        prev_id, self._last_item_id = self._last_item_id, item_id
        with self._state_lock:
            pending_inst = self._pending_instructions_update
            self._pending_instructions_update = None
            self._unpaired_completed_auto_response = False
            if self._runner is None:
                has_commit_work = has_pre_roll or bool(pending_inst) or self._buffered_audio_for_commit
            else:
                has_audio = (
                    has_pre_roll
                    or (self._buffered_audio_for_commit and bool(tail))
                    or self._runner._audio_buf.available_samples() > 0
                    or (
                        self._buffered_audio_for_commit
                        and self._vws is not None
                        and not self._vws._rx_queue.empty()
                    )
                )
                has_commit_work = bool(pending_inst) or has_audio
            self._buffered_audio_for_commit = False
            if has_commit_work:
                if self._resp is not None:
                    self._resp.from_unpaired_client_input = False
                target_unit = self._next_unit_index_locked()
                self._record_unpaired_input_locked(target_unit)
                self._turn_unit_pending_for = target_unit
        self._emit({"type": "input_audio_buffer.committed", "previous_item_id": prev_id, "item_id": item_id})
        if self._vws is not None:
            commit_msg: dict[str, Any] = {"type": "unit.commit"}
            if pending_inst:
                commit_msg["text"] = pending_inst
            self._vws.enqueue_json(commit_msg)

    def _handle_input_image_append(self, msg: dict[str, Any]) -> None:
        jpeg_bytes, err = _decode_image_payload(msg.get("image") if "image" in msg else msg.get("image_url"))
        if err is not None or jpeg_bytes is None:
            self._emit_error(err or "invalid image payload", code="invalid_image")
            return
        if self._ensure_runner_started(saw_image=True) and self._vws is not None:
            with self._state_lock:
                self._unpaired_completed_auto_response = False
            self._vws.enqueue_binary(bytes([BIN_TAG_VIDEO_JPEG]) + jpeg_bytes)

    def _handle_conversation_item_create(self, msg: dict[str, Any]) -> None:
        item = msg.get("item")
        if not isinstance(item, dict):
            self._emit_error("conversation.item.create requires an 'item' object", code="invalid_item")
            return
        item_type = str(item.get("type") or "")
        item_id = str(item.get("id") or _new_id("item"))
        prev_id = msg.get("previous_item_id") if "previous_item_id" in msg else self._last_item_id

        if item_type == "message":
            raw_content = item.get("content")
            parts = raw_content if isinstance(raw_content, list) else ([{"type": "input_text", "text": str(raw_content)}] if isinstance(raw_content, str) else [])
            texts: list[str] = []
            images: list[bytes] = []
            for part in parts:
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "")
                if ptype in ("input_text", "text") and part.get("text"):
                    texts.append(str(part["text"]))
                elif ptype == "input_image":
                    img_bytes, err = _decode_image_payload(part.get("image_url") if "image_url" in part else part.get("image"))
                    if err is not None or img_bytes is None:
                        self._emit_error(err or "invalid input_image", code="invalid_image")
                        return
                    images.append(img_bytes)
            if not self._ensure_runner_started(saw_image=bool(images)):
                return
            with self._state_lock:
                has_tools = bool(self._canonical_tools)
                pending_inst = self._pending_instructions_update if texts else None
                self._unpaired_completed_auto_response = False
                if texts:
                    self._pending_instructions_update = None
                    self._buffered_audio_for_commit = False
                    if self._resp is not None:
                        self._resp.from_unpaired_client_input = False
                    target_unit = self._next_unit_index_locked()
                    self._record_unpaired_input_locked(target_unit)
                    self._turn_unit_pending_for = target_unit
            self._last_item_id = item_id
            self._emit({
                "type": "conversation.item.created",
                "previous_item_id": prev_id,
                "item": {"id": item_id, "object": "realtime.item", "type": "message", "status": "completed", "role": str(item.get("role") or "user"), "content": parts},
            })
            if self._vws is not None:
                for img_bytes in images:
                    self._vws.enqueue_binary(bytes([BIN_TAG_VIDEO_JPEG]) + img_bytes)
                if texts:
                    all_texts = ([pending_inst] if pending_inst else []) + texts
                    self._vws.enqueue_json({"type": "input.text", "text": "\n".join(all_texts), "force_speak": not has_tools})
            return

        if item_type == "function_call_output":
            call_id, output = str(item.get("call_id") or ""), item.get("output", "")
            if not self._ensure_runner_started():
                return
            with self._state_lock:
                pending_inst = self._pending_instructions_update
                self._pending_instructions_update = None
                self._unpaired_completed_auto_response = False
                self._buffered_audio_for_commit = False
                if self._resp is not None:
                    self._resp.from_unpaired_client_input = False
                target_unit = self._next_unit_index_locked()
                self._record_unpaired_input_locked(target_unit)
                self._turn_unit_pending_for = target_unit
            self._last_item_id = item_id
            self._emit({
                "type": "conversation.item.created",
                "previous_item_id": prev_id,
                "item": {"id": item_id, "object": "realtime.item", "type": "function_call_output", "status": "completed", "call_id": call_id, "output": output},
            })
            if self._vws is not None:
                if pending_inst:
                    self._vws.enqueue_json({"type": "input.text", "text": pending_inst})
                self._vws.enqueue_json({"type": "input.tool_result", "tool_call_id": call_id, "content": output})
            return

        self._emit_error(f"unsupported conversation item type: {item_type!r}", code="invalid_item_type")

    def _handle_conversation_item_truncate(self, msg: dict[str, Any]) -> None:
        item_id = str(msg.get("item_id") or "")
        try:
            content_index = int(msg.get("content_index", 0) or 0)
        except (TypeError, ValueError):
            content_index = 0
        try:
            audio_end_ms = max(0.0, float(msg.get("audio_end_ms", 0) or 0))
        except (TypeError, ValueError):
            audio_end_ms = 0.0
        send_runner_barge = False
        with self._state_lock:
            self._unpaired_completed_auto_response = False
            if self._resp is not None:
                send_runner_barge = self._cancel_active_locked(reason="client_cancelled")
        if send_runner_barge and self._vws is not None:
            self._vws.enqueue_json({"type": "control.barge_in", "played_ms": audio_end_ms})
        self._emit({"type": "conversation.item.truncated", "item_id": item_id, "content_index": content_index, "audio_end_ms": int(round(audio_end_ms))})

    def _handle_response_create(self, msg: dict[str, Any]) -> None:
        if not self._ensure_runner_started():
            return
        resp_cfg = msg.get("response")
        explicit_inst = str(resp_cfg["instructions"]) if (isinstance(resp_cfg, dict) and resp_cfg.get("instructions")) else ""
        with self._state_lock:
            pending_inst = self._pending_instructions_update
            self._pending_instructions_update = None
            has_tools = bool(self._canonical_tools)
            combined_text = "\n\n".join(p for p in (pending_inst, explicit_inst) if p)
            already_responding = self._resp is not None
            if already_responding and not combined_text:
                if self._unpaired_input_min_units:
                    self._unpaired_input_min_units.popleft()
                    return
                if (
                    self._resp is not None
                    and self._resp.from_unpaired_client_input
                    and not self._resp.paired_with_response_create
                ):
                    self._resp.paired_with_response_create = True
                    self._resp.from_unpaired_client_input = False
                    return
            if not already_responding and not combined_text and self._unpaired_completed_auto_response:
                self._unpaired_completed_auto_response = False
                return
            self._unpaired_completed_auto_response = False
            if self._unpaired_input_min_units:
                self._unpaired_input_min_units.popleft()
            unit_in_flight = self._turn_unit_pending_for is not None
            need_force_unit = bool(combined_text) or (not already_responding and not unit_in_flight)
            seq = self._next_commit_seq + 1
            self._next_commit_seq = seq
            if not already_responding or bool(combined_text):
                self._pending_explicit_commits.append(seq)
                self._turn_unit_pending_for = self._next_unit_index_locked()
        if self._vws is not None:
            commit_msg: dict[str, Any] = {
                "type": "unit.commit",
                "force_unit": need_force_unit,
                "force_speak": not has_tools,
                "commit_seq": seq,
            }
            if combined_text:
                commit_msg["text"] = combined_text
            self._vws.enqueue_json(commit_msg)

    def _handle_response_cancel(self) -> None:
        send_runner_barge = False
        with self._state_lock:
            self._unpaired_completed_auto_response = False
            if self._resp is None and not self._pending_explicit_commits:
                self._unpaired_input_min_units.clear()
                self._emit_error("Cancellation failed: no active response found", code="response_cancel_not_active")
                return
            send_runner_barge = self._cancel_active_locked(reason="client_cancelled")
        if send_runner_barge and self._vws is not None:
            self._vws.enqueue_json({"type": "control.barge_in", "played_ms": 0.0})

    def _handle_client_text(self, raw_text: str) -> None:
        try:
            msg = json.loads(raw_text)
        except ValueError:
            self._emit_error("expected a valid JSON object", code="invalid_json")
            return
        if not isinstance(msg, dict):
            self._emit_error("expected a JSON object", code="invalid_json")
            return
        mtype = msg.get("type")
        if mtype == "session.update":
            self._handle_session_update(msg)
        elif mtype == "input_audio_buffer.append":
            self._handle_input_audio_append(msg)
        elif mtype == "input_audio_buffer.clear":
            self._handle_input_audio_clear()
        elif mtype == "input_audio_buffer.commit":
            self._handle_input_audio_commit()
        elif mtype == "input_image_buffer.append":
            self._handle_input_image_append(msg)
        elif mtype == "conversation.item.create":
            self._handle_conversation_item_create(msg)
        elif mtype == "conversation.item.truncate":
            self._handle_conversation_item_truncate(msg)
        elif mtype == "response.create":
            self._handle_response_create(msg)
        elif mtype == "response.cancel":
            self._handle_response_cancel()
        else:
            self._emit_error(f"unknown event type: {mtype!r}", code="unknown_event_type")

    def _handle_client_binary(self, payload: bytes) -> None:
        if not payload:
            self._emit_error("empty binary frame", code="invalid_binary")
            return
        tag, body = payload[0], payload[1:]
        if tag == BIN_TAG_VIDEO_JPEG:
            if not body or len(body) > MAX_IMAGE_BYTES:
                self._emit_error("invalid binary JPEG frame size", code="invalid_image")
                return
            if self._ensure_runner_started(saw_image=True) and self._vws is not None:
                with self._state_lock:
                    self._unpaired_completed_auto_response = False
                self._vws.enqueue_binary(bytes([BIN_TAG_VIDEO_JPEG]) + body)
            return
        self._emit_error(f"unsupported binary frame tag 0x{tag:02x}", code="invalid_binary_tag")

    def _dispatch_message(self, msg: WsMessage) -> None:
        if msg.is_text:
            self._handle_client_text(msg.text)
        elif msg.is_binary:
            self._handle_client_binary(msg.payload)

    def run(self) -> None:
        """Serve the OpenAI Realtime WebSocket session until client disconnect or fatal error."""
        try:
            with self._state_lock:
                init_session = copy.deepcopy(self._session)
            self._emit({"type": "session.created", "session": init_session})
            first_msg = self._initial_message
            self._initial_message = None
            if first_msg is not None and not self._stop_event.is_set():
                self._dispatch_message(first_msg)
            while not self._stop_event.is_set() and not self._ws.closed:
                try:
                    msg = self._ws.recv_frame(timeout=0.5)
                except WsProtocolError as exc:
                    self._close_reason = f"protocol_error:{exc.code}"
                    break
                except WsClosed as exc:
                    self._close_reason = f"ws_closed:{exc.code}"
                    break
                if msg is not None:
                    self._dispatch_message(msg)
        except Exception as exc:
            self._close_reason = "internal_error"
            self._emit_error(str(exc), code="internal_error", err_type="server_error")
        finally:
            self._stop_event.set()
            if self._vws is not None:
                if self._runner_started and not self._vws.closed:
                    self._vws.enqueue_json({"type": "session.close"})
                self._vws.close(1000, "adapter_closed")
            if self._runner_thread is not None and self._runner_thread.is_alive():
                self._runner_thread.join(timeout=15.0)
            self._ws.close(1000, self._close_reason)
