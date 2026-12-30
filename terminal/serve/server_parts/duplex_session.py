"""MiniCPM-o 5.5 full-duplex 1 s TDM session orchestrator, Canvas M-RoPE tracker, and engine/omni bridges.

Pure Python 3.10+ standard library with zero new environment switches and zero edits to `serve/server.py`.
Coordinates:
  - Non-blocking duplex lease isolation on `Service` (never holds `svc.fifo` across a live session).
  - Incremental Canvas M-RoPE (`DuplexCanvasTracker`) reusing `serve.server_parts.minicpmo` SP3D helpers.
  - Single-`SFEED` merged 2-span SVE1 staging (Vision 64 emb + Audio 10 emb) per 1 s TDM unit.
  - `PolyDuplexBridge` for `strata-poly` (`SOPEN`/`SFEED`/`SGEN`/`SSNAP`/`SRESTORE`/`SCLOSE` + `STOP`).
  - `OmniSidecarClient` for resident `strata-omni --serve` with graceful degradation when GGUFs are absent.
  - Anti-HOL dual-thread scheduler (Thread-1 WS Reader + Thread-2 TDM Unit Worker) with `< 50 ms` barge-in.
"""
from __future__ import annotations

import array
import collections
import contextlib
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import selectors
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import urllib.parse
import uuid

from serve.server_parts.duplex_ws import (
    DEFAULT_KEEPALIVE_S,
    WsClosed,
    WsConnection,
    WsError,
    WsProtocolError,
    accept_websocket,
)
from serve.server_parts.minicpmo import (
    Pos3dSpan,
    _SVE1_MAGIC,
    encode_sp3d,
    pack_pos3d_spec,
)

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

BIN_TAG_AUDIO_PCM16 = 0x01
BIN_TAG_VIDEO_JPEG = 0x02
BIN_TAG_AUDIO_OUT = 0x11
BIN_TAG_TTS_PCM24K = BIN_TAG_AUDIO_OUT
OUTPUT_SAMPLE_RATE = 24000

_T2W_REQUIRED_FILES: tuple[str, ...] = (
    "encoder.gguf",
    "flow_matching.gguf",
    "flow_extra.gguf",
    "causal_hift.gguf",
    "prompt_cache.gguf",
)

DEFAULT_UNIT_SAMPLES = 16000
DEFAULT_AUDIO_RING_SECONDS = 4
DEFAULT_MAX_SPOKEN_TOKENS = 12
DEFAULT_MAX_NON_SPOKEN_TOKENS = 24
DEFAULT_TTS_FIRST_AUDIO_TOKS = 28
DEFAULT_TTS_MAX_AUDIO_TOKS = 25

_STATE_INIT_LOCK = threading.Lock()


class DuplexError(RuntimeError):
    """Base error for full-duplex session orchestration."""


class DuplexProtocolError(DuplexError):
    """Raised when `strata-poly` or `strata-omni` returns an error or disconnects."""


class DuplexTimeoutError(DuplexProtocolError):
    """Raised on transient read timeout while waiting on `strata-poly` or `strata-omni`."""


class DuplexBusyError(DuplexError):
    """Raised when the engine or duplex slot cannot be acquired."""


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


# ------------------------------------------------------------------ token resolution & incremental decode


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
    for tok_str, default_id in MINICPMO55_DUPLEX_TOKENS.items():
        tid = default_id
        if tokenizer is not None:
            try:
                enc = _tok_encode(tokenizer, tok_str, parse_special=True)
                if len(enc) == 1:
                    tid = int(enc[0])
            except Exception:
                tid = default_id
        resolved[tok_str] = tid

    spoken_stop = (
        resolved["<|listen|>"],
        resolved["<|chunk_eos|>"],
        resolved["<|turn_eos|>"],
    )
    spoken_ban = tuple(dict.fromkeys(
        [resolved[k] for k in _SLOT_BOUNDARY_KEYS] + [resolved["<|tts_pad|>"]]
    ))
    non_spoken_stop = (
        resolved["</ai_non_spoken_slot>"],
        resolved["<|no_action|>"],
        resolved["<|non_spoken_eos|>"],
        resolved["</unit>"],
    )
    return DuplexTokenMap(
        ids=resolved,
        control_ids=frozenset(resolved.values()),
        spoken_stop_ids=spoken_stop,
        spoken_ban_ids=spoken_ban,
        non_spoken_stop_ids=non_spoken_stop,
        pad_id=resolved["<unk>"],
    )


class _IncrementalDecoder:
    """Decode BPE token IDs incrementally without splitting multi-byte UTF-8 characters."""

    def __init__(self, tokenizer: Any):
        self._tok = tokenizer
        self._ids: list[int] = []
        self._emitted = ""

    def push(self, token_id: int) -> str:
        if self._tok is None:
            return ""
        self._ids.append(int(token_id))
        decoded = self._tok.decode(self._ids)
        if decoded.endswith("\ufffd"):
            return ""
        if decoded.startswith(self._emitted):
            delta = decoded[len(self._emitted) :]
            self._emitted = decoded
            return delta
        self._emitted = decoded
        return decoded

    def flush(self) -> str:
        if self._tok is None or not self._ids:
            return ""
        decoded = self._tok.decode(self._ids)
        delta = decoded[len(self._emitted) :] if decoded.startswith(self._emitted) else ""
        self._ids.clear()
        self._emitted = ""
        return delta

    def reset(self) -> None:
        self._ids.clear()
        self._emitted = ""


# ------------------------------------------------------------------ incremental Canvas M-RoPE & SVE1 merger


class DuplexCanvasTracker:
    """Incremental Canvas M-RoPE position tracker synchronized with `strata-poly` KV rows and `SSNAP`/`SRESTORE`.

    Reuses `Pos3dSpan`, `encode_sp3d`, and `pack_pos3d_spec` from `serve.server_parts.minicpmo`.
    """

    def __init__(self) -> None:
        self.row_index: int = 0
        self.cursor: int = 0
        self.spans: list[Pos3dSpan] = []
        self._snapshots: dict[str, tuple[int, int, int]] = {}

    def advance_linear(self, count: int) -> None:
        n = int(count)
        if n < 0:
            raise ValueError(f"linear advance count must be >= 0, got {n}")
        self.row_index += n
        self.cursor += n

    def add_vision_frame(self, grid_w: int = 8, grid_h: int = 8) -> Pos3dSpan:
        """Append one unsliced `<image> [grid_w*grid_h emb] </image>` Canvas M-RoPE span (default 8x8 -> n=66)."""
        gw = int(grid_w)
        gh = int(grid_h)
        if gw < 1 or gh < 1:
            raise ValueError(f"invalid vision grid ({gw}x{gh})")
        base_row = self.row_index
        base = self.cursor
        halo = max(base - 1, 0)
        thw: list[int] = [base, halo, halo]  # <image>
        for r in range(gh):
            hr = base + r
            for c in range(gw):
                thw.extend((base, hr, base + c))
        thw.extend((base, base + gh, base + gw))  # </image>
        n_rows = 2 + gw * gh
        after_pos = base + max(gh, gw) + 1
        span = Pos3dSpan(at=base_row, n=n_rows, after_pos=after_pos, thw=tuple(thw))
        self.spans.append(span)
        self.row_index += n_rows
        self.cursor = after_pos
        return span

    def snapshot(self, tag: str) -> tuple[int, int]:
        self._snapshots[tag] = (self.row_index, self.cursor, len(self.spans))
        return (self.row_index, self.cursor)

    def restore(self, tag: str) -> tuple[int, int]:
        if tag not in self._snapshots:
            raise KeyError(f"unknown Canvas M-RoPE snapshot tag: {tag!r}")
        row_idx, cur, n_spans = self._snapshots[tag]
        self.row_index = row_idx
        self.cursor = cur
        del self.spans[n_spans:]
        return (self.row_index, self.cursor)

    @staticmethod
    def encode_spans(spans: Sequence[Pos3dSpan]) -> bytes:
        return encode_sp3d(spans)

    @staticmethod
    def pack_spans(spans: Sequence[Pos3dSpan], sp3d_dir: Path | str | None = None) -> tuple[str, Path | None]:
        return pack_pos3d_spec(spans, sp3d_dir=sp3d_dir)


def _read_sve1_raw_bytes(source: Path | str | bytes | Any) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if hasattr(source, "read_bytes") and callable(source.read_bytes):
        return bytes(source.read_bytes())
    return Path(source).read_bytes()


def _parse_sve1_records_bytes(raw: bytes, *, first_only: bool = False) -> tuple[bytes, list[tuple[int, int, int, int]]]:
    """Validate SVE1 records in `raw`, returning `(selected_bytes, [(n, nx, ny, n_embd), ...])`."""
    total = len(raw)
    if total < 20:
        raise ValueError("truncated SVE1 payload")
    off = 0
    recs: list[tuple[int, int, int, int]] = []
    while off < total:
        if total - off < 20:
            raise ValueError("truncated SVE1 header")
        magic, n, nx, ny, n_embd = struct.unpack_from("<5i", raw, off)
        if magic != _SVE1_MAGIC or n < 1 or nx < 1 or ny < 1 or nx * ny != n or n_embd < 1:
            raise ValueError(f"invalid SVE1 header: magic=0x{magic:08x} n={n} nx={nx} ny={ny} n_embd={n_embd}")
        rec_bytes = 20 + n * n_embd * 4
        if total - off < rec_bytes:
            raise ValueError("truncated SVE1 float payload")
        recs.append((int(n), int(nx), int(ny), int(n_embd)))
        off += rec_bytes
        if first_only:
            return (raw[:off], recs)
    return (raw, recs)


def merge_sve1_sources(
    sources: Sequence[tuple[Path | str | bytes | Any, bool]],
    out_path: Path,
) -> tuple[Path, list[tuple[int, int, int]]]:
    """Combine multiple SVE1 sources `(source, first_record_only)` into one multi-span SVE1 file.

    Returns `(out_path, [(n, nx, ny), ...])` for exact single-`SFEED` multimodal injection.
    """
    chunks: list[bytes] = []
    out_recs: list[tuple[int, int, int]] = []
    expected_embd: int | None = None
    for src, first_only in sources:
        raw = _read_sve1_raw_bytes(src)
        selected, recs = _parse_sve1_records_bytes(raw, first_only=first_only)
        for n, nx, ny, n_embd in recs:
            if expected_embd is None:
                expected_embd = n_embd
            elif n_embd != expected_embd:
                raise ValueError(f"SVE1 n_embd mismatch: {n_embd} != {expected_embd}")
            out_recs.append((n, nx, ny))
        chunks.append(selected)
    out_path.write_bytes(b"".join(chunks))
    return (out_path, out_recs)


# ------------------------------------------------------------------ audio ring buffer & latest-frame slot


def pcm16le_to_f32le(pcm16_bytes: bytes) -> bytes:
    """Convert raw mono PCM16 LE bytes to normalized [-1, 1) float32 LE bytes using pure stdlib."""
    usable = len(pcm16_bytes) & ~1
    if usable == 0:
        return b""
    samples = array.array("h")
    samples.frombytes(pcm16_bytes[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    scale = 1.0 / 32768.0
    f32 = array.array("f", (s * scale for s in samples))
    if sys.byteorder != "little":
        f32.byteswap()
    return f32.tobytes()


class PcmRingBuffer:
    """Bounded thread-safe PCM16 byte ring buffer (drops oldest samples on overflow for Anti-HOL)."""

    def __init__(self, max_samples: int = DEFAULT_UNIT_SAMPLES * DEFAULT_AUDIO_RING_SECONDS):
        self._max_bytes = max(2, int(max_samples) * 2)
        self._buf = bytearray()
        self._lock = threading.Lock()
        self.dropped_bytes = 0

    def push(self, pcm16_bytes: bytes) -> int:
        usable = len(pcm16_bytes) & ~1
        if usable <= 0:
            return self.available_samples()
        chunk = pcm16_bytes[:usable]
        with self._lock:
            self._buf.extend(chunk)
            excess = len(self._buf) - self._max_bytes
            if excess > 0:
                excess = (excess + 1) & ~1
                del self._buf[:excess]
                self.dropped_bytes += excess
            return len(self._buf) // 2

    def available_samples(self) -> int:
        with self._lock:
            return len(self._buf) // 2

    def pop_samples(self, n_samples: int, *, pad_silence: bool = False) -> bytes:
        want_bytes = max(0, int(n_samples) * 2)
        with self._lock:
            if not self._buf:
                return b""
            take = min(len(self._buf), want_bytes)
            out = bytes(self._buf[:take])
            del self._buf[:take]
        if pad_silence and len(out) < want_bytes:
            out += b"\x00" * (want_bytes - len(out))
        return out

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


class LatestFrameSlot:
    """Single-slot latest JPEG frame buffer (overwrites stale frames to eliminate video backlog)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: bytes | None = None
        self._frame_at: float = 0.0
        self.dropped_frames = 0

    def put(self, jpeg_bytes: bytes) -> None:
        if not jpeg_bytes:
            return
        with self._lock:
            if self._frame is not None:
                self.dropped_frames += 1
            self._frame = bytes(jpeg_bytes)
            self._frame_at = time.monotonic()

    def has_frame(self) -> bool:
        with self._lock:
            return self._frame is not None

    def frame_age(self) -> float | None:
        with self._lock:
            if self._frame is None:
                return None
            return max(0.0, time.monotonic() - self._frame_at)

    def take(self) -> bytes | None:
        with self._lock:
            frame = self._frame
            self._frame = None
            self._frame_at = 0.0
            return frame

    def clear(self) -> None:
        with self._lock:
            self._frame = None
            self._frame_at = 0.0


# ------------------------------------------------------------------ strata-poly duplex bridge


@dataclass(frozen=True)
class SgenToken:
    token_id: int
    hidden_slot: int | None = None


@dataclass(frozen=True)
class SgenResult:
    tokens: list[SgenToken]
    stop_reason: str = "stop"
    stopped_by_token: int | None = None
    elapsed_ms: float = 0.0


def _unwrap_strata_engine(engine: Any) -> Any:
    """Resolve the underlying `StrataEngine` across `ReplicaPool` (`.engines`) and `SplitEngine` (`.decode`)."""
    if engine is None:
        return None
    raw_engines = getattr(engine, "engines", None)
    if isinstance(raw_engines, (list, tuple)) and raw_engines:
        return raw_engines[0]
    dec = getattr(engine, "decode", None)
    if dec is not None and not callable(dec):
        return dec
    return engine


def _parse_kv_fields(parts: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in parts:
        if "=" in part:
            k, _, v = part.partition("=")
            out[k] = v
    return out


def _quote_wire_path(path: Path | str) -> str:
    """Percent-encode wire file paths (preserving `/` and Windows drive `:`) so spaces/special chars never split tokens."""
    return urllib.parse.quote(str(path), safe="/:")


class PolyDuplexBridge:
    """Wire bridge for `strata-poly` session commands (`SOPEN`/`SFEED`/`SGEN`/`SSNAP`/`SRESTORE`/`SCLOSE`/`STOP`)."""

    DEFAULT_RING_SLOTS = 64

    def __init__(self, engine: Any, *, timeout_s: float = 30.0):
        self._engine = _unwrap_strata_engine(engine)
        self._timeout_s = float(timeout_s)
        self._temp_dir: Path | None = None
        self.hidden_shm_path: Path | None = None
        self.ring_slots: int = self.DEFAULT_RING_SLOTS
        self._opened = False
        self._io_lock = threading.Lock()
        self._send_lock = threading.Lock()

    def _ensure_temp_dir(self) -> Path:
        if self._temp_dir is None:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="strata-duplex-"))
        return self._temp_dir

    def alloc_temp_file(self, suffix: str) -> Path:
        return self._ensure_temp_dir() / f"u-{uuid.uuid4().hex[:12]}{suffix}"

    def _send_line(self, line: str) -> None:
        eng = self._engine
        if eng is None:
            raise DuplexProtocolError("no strata-poly engine attached")
        with self._send_lock:
            send_fn = getattr(eng, "_send", None)
            if callable(send_fn):
                send_fn(line)
                return
            proc = getattr(eng, "proc", None)
            stdin = getattr(proc, "stdin", None)
            if stdin is None:
                raise DuplexProtocolError("strata-poly stdin pipe unavailable")
            stdin.write(line + "\n")
            stdin.flush()

    def _readline(self, timeout_s: float) -> str:
        eng = self._engine
        if eng is None:
            raise DuplexProtocolError("no strata-poly engine attached")
        lines_q = getattr(eng, "lines", None)
        if lines_q is not None:
            try:
                line = lines_q.get(timeout=timeout_s)
            except queue.Empty:
                raise DuplexTimeoutError("timed out waiting for strata-poly response") from None
            if line is None:
                raise DuplexProtocolError("strata-poly process exited")
            return str(line).strip()
        proc = getattr(eng, "proc", None)
        stdout = getattr(proc, "stdout", None)
        if stdout is None:
            raise DuplexProtocolError("strata-poly stdout unavailable")
        raw = stdout.readline()
        if not raw:
            raise DuplexProtocolError("strata-poly process exited")
        return str(raw).strip()

    def _expect_ok(self, prefixes: tuple[str, ...], *, timeout_s: float | None = None) -> dict[str, str]:
        deadline = time.monotonic() + (self._timeout_s if timeout_s is None else float(timeout_s))
        while True:
            left = deadline - time.monotonic()
            if left <= 0.0:
                raise DuplexTimeoutError("timed out waiting for strata-poly response")
            line = self._readline(max(0.05, left))
            if not line or line.startswith("PP "):
                continue
            if line.startswith(("SERR ", "ERR ", "SOPEN_ERR", "SFEED_ERR", "SGEN_ERR", "SSNAP_ERR", "SRESTORE_ERR", "SCLOSE_ERR")):
                raise DuplexProtocolError(line)
            if any(line == p or line.startswith(p + " ") for p in prefixes):
                return _parse_kv_fields(line.split()[1:])

    def sopen(self, *, hidden: bool = True, snap_slots: int = 2) -> dict[str, str]:
        with self._io_lock:
            self.hidden_shm_path = self._ensure_temp_dir() / "hidden.bin" if hidden else None
            parts = ["SOPEN", f"hidden={1 if hidden else 0}", f"snap_slots={int(snap_slots)}"]
            if self.hidden_shm_path is not None:
                parts.append(f"hidden_shm={_quote_wire_path(self.hidden_shm_path)}")
            self._send_line(" ".join(parts))
            info = self._expect_ok(("SOPENED", "SOPEN_OK", "OK"))
            raw_ring = info.get("ring")
            if raw_ring is not None and raw_ring.isdigit() and int(raw_ring) > 0:
                self.ring_slots = int(raw_ring)
            else:
                self.ring_slots = self.DEFAULT_RING_SLOTS
            self._opened = True
            return info

    def sfeed(
        self,
        ids: Sequence[int],
        *,
        embeddings: Path | str | None = None,
        image_pad: int | None = None,
        pos3d: str | None = None,
        want_logits: bool = True,
        snap: str | None = None,
    ) -> dict[str, str]:
        with self._io_lock:
            parts = ["SFEED", f"want_logits={1 if want_logits else 0}"]
            if pos3d:
                parts.append(f"pos3d={pos3d}")
            if embeddings is not None:
                emb_str = str(embeddings)
                if not emb_str.startswith(("file:", "shm:", "mix:")):
                    emb_str = "file:" + _quote_wire_path(emb_str)
                parts.append(f"emb={emb_str}")
            if image_pad is not None:
                parts.append(f"pad={int(image_pad)}")
            if snap:
                parts.append(f"snap={snap}")
            parts.append(",".join(str(int(t)) for t in ids))
            self._send_line(" ".join(parts))
            return self._expect_ok(("SFEED_DONE", "SFEED_OK", "OK"))

    def sgen(
        self,
        max_new: int,
        *,
        stop: Sequence[int] = (),
        ban: Sequence[int] = (),
        hidden: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        on_token: Callable[[SgenToken], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> SgenResult:
        t0 = time.monotonic()
        tokens: list[SgenToken] = []
        stop_reason = "length"
        stopped_by: int | None = None
        stop_sent = False
        with self._io_lock:
            parts = ["SGEN", str(int(max_new)), f"hidden={1 if hidden else 0}"]
            if stop:
                parts.append("stop=" + ",".join(str(int(x)) for x in stop))
            if ban:
                parts.append("ban=" + ",".join(str(int(x)) for x in ban))
            if temperature is not None:
                parts.append(f"temperature={temperature}")
            if top_p is not None:
                parts.append(f"top_p={top_p}")
            if top_k is not None:
                parts.append(f"top_k={int(top_k)}")
            if seed is not None:
                parts.append(f"seed={int(seed)}")
            self._send_line(" ".join(parts))

            deadline = time.monotonic() + self._timeout_s
            while True:
                if cancel is not None and cancel.is_set() and not stop_sent:
                    stop_sent = True
                    try:
                        self._send_line("STOP")
                    except DuplexProtocolError:
                        pass
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise DuplexTimeoutError("timed out waiting for strata-poly SGEN response")
                left = max(0.05, min(0.25, rem))
                try:
                    line = self._readline(left)
                except DuplexTimeoutError:
                    if time.monotonic() < deadline:
                        continue
                    raise
                if not line or line.startswith("PP "):
                    continue
                if line.startswith(("SERR ", "ERR ", "SGEN_ERR")):
                    raise DuplexProtocolError(line)
                if line.startswith(("ST ", "T ")):
                    tok_parts = line.split()
                    tid = int(tok_parts[1])
                    h_slot: int | None = None
                    if len(tok_parts) >= 3:
                        if tok_parts[2].startswith("hidden="):
                            val = int(tok_parts[2].split("=", 1)[1])
                            h_slot = val if val >= 0 else None
                        elif tok_parts[2].lstrip("-").isdigit():
                            val = int(tok_parts[2])
                            h_slot = val if val >= 0 else None
                    st = SgenToken(token_id=tid, hidden_slot=h_slot)
                    tokens.append(st)
                    if on_token is not None:
                        on_token(st)
                    continue
                if line in ("SDONE", "SGEN_DONE") or line.startswith(("SDONE ", "SGEN_DONE ", "DONE ")):
                    kv = _parse_kv_fields(line.split()[1:])
                    stop_reason = kv.get("finish") or kv.get("reason") or ("cancelled" if stop_sent else "stop")
                    if "stop_token" in kv and kv["stop_token"].lstrip("-").isdigit():
                        stopped_by = int(kv["stop_token"])
                    elif tokens and tokens[-1].token_id in stop:
                        stopped_by = tokens[-1].token_id
                    break
        return SgenResult(
            tokens=tokens,
            stop_reason=stop_reason,
            stopped_by_token=stopped_by,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        )

    def ssnap(self, tag: str) -> dict[str, str]:
        with self._io_lock:
            self._send_line(f"SSNAP {tag}")
            return self._expect_ok(("SSNAP_DONE", "SSNAP_OK", "OK"))

    def srestore(self, tag: str) -> dict[str, str]:
        with self._io_lock:
            self._send_line(f"SRESTORE {tag}")
            return self._expect_ok(("SRESTORE_DONE", "SRESTORE_OK", "OK"))

    def stop(self) -> None:
        """Asynchronous interrupt callable from Thread-1 without waiting on `_io_lock`."""
        try:
            self._send_line("STOP")
        except Exception:
            pass

    def sclose(self, *, timeout_s: float = 3.0) -> bool:
        """Close the active engine session; returns False if `SCLOSE` failed or timed out."""
        with self._io_lock:
            if not self._opened:
                return True
            self._opened = False
            try:
                self._send_line("SCLOSE")
                self._expect_ok(("SCLOSED", "SCLOSE_OK", "OK"), timeout_s=timeout_s)
                return True
            except Exception:
                return False

    def cleanup_temp_dir(self) -> None:
        """Delete per-session temp directory (`hidden.bin` and scratch `.sve` files) idempotently."""
        self.hidden_shm_path = None
        tmp = self._temp_dir
        self._temp_dir = None
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)

    def close(self) -> bool:
        ok = True
        try:
            ok = self.sclose()
        finally:
            self.cleanup_temp_dir()
        return ok


# ------------------------------------------------------------------ strata-omni sidecar client


def _first_gguf(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    for cand in sorted(folder.iterdir()):
        if cand.is_file() and cand.suffix.lower() == ".gguf":
            return cand
    return None


def _discover_tts_and_projector(folder: Path) -> tuple[Path | None, Path | None]:
    if not folder.is_dir():
        return (None, None)
    ggufs = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() == ".gguf"]
    if not ggufs:
        return (None, None)
    proj = next((p for p in ggufs if "projector" in p.name.lower()), None)
    tts = next((p for p in ggufs if p != proj), None) or proj
    return (tts, proj if proj != tts else None)


def _candidate_model_dirs(svc: Any) -> list[Path]:
    eng = _unwrap_strata_engine(getattr(svc, "engine", None))
    dirs: list[Path] = []
    for arg in getattr(eng, "args", None) or ():
        if isinstance(arg, str) and arg.lower().endswith(".gguf"):
            p = Path(arg)
            for cand in (p.parent, p.parent.parent):
                if cand not in dirs:
                    dirs.append(cand)
            break
    cfg_path = getattr(svc, "config_path", None)
    if cfg_path:
        p = Path(str(cfg_path)).parent
        if p not in dirs:
            dirs.append(p)
    return dirs


def discover_omni_paths(svc: Any) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    """Auto-discover `(strata_omni_exe, audio_gguf, tts_gguf, projector_gguf)` beside engine and model dir."""
    eng = _unwrap_strata_engine(getattr(svc, "engine", None))
    exe_name = "strata-omni.exe" if os.name == "nt" else "strata-omni"
    omni_exe: Path | None = None
    eng_exe = getattr(eng, "exe", None)
    if eng_exe:
        cand = Path(str(eng_exe)).resolve().parent / exe_name
        if cand.is_file():
            omni_exe = cand
    if omni_exe is None:
        found = shutil.which(exe_name)
        if found:
            omni_exe = Path(found)

    audio_gguf: Path | None = None
    tts_gguf: Path | None = None
    projector_gguf: Path | None = None
    for base in _candidate_model_dirs(svc):
        if audio_gguf is None:
            audio_gguf = _first_gguf(base / "audio")
        if tts_gguf is None:
            tts_gguf, projector_gguf = _discover_tts_and_projector(base / "tts")
    return (omni_exe, audio_gguf, tts_gguf, projector_gguf)


def discover_t2w_dir(svc: Any) -> Path | None:
    """Auto-discover a `token2wav-gguf` directory containing all 5 required Token2Wav GGUF files."""
    seen: set[Path] = set()
    for base in _candidate_model_dirs(svc):
        for cand in (base / "token2wav-gguf", base / "token2wav", base, base.parent / "token2wav-gguf"):
            if cand in seen:
                continue
            seen.add(cand)
            if cand.is_dir() and all((cand / fn).is_file() for fn in _T2W_REQUIRED_FILES):
                return cand
    return None


class OmniSidecarClient:
    """On-demand resident `strata-omni --serve` client with strict timeouts and lock-free `close()`."""

    def __init__(
        self,
        omni_exe: Path | str | None = None,
        audio_gguf: Path | str | None = None,
        tts_gguf: Path | str | None = None,
        projector_gguf: Path | str | None = None,
        *,
        t2w_dir: Path | str | None = None,
        timeout_s: float = 15.0,
    ):
        self._exe = Path(omni_exe) if omni_exe else None
        self._audio_gguf = Path(audio_gguf) if audio_gguf else None
        self._tts_gguf = Path(tts_gguf) if tts_gguf else None
        self._projector_gguf = Path(projector_gguf) if projector_gguf else None
        self._t2w_dir = Path(t2w_dir) if t2w_dir else None
        self._t2w_ready: bool | None = None
        self._timeout_s = max(0.05, float(timeout_s))
        self._proc: subprocess.Popen[bytes] | None = None
        self._rx_buf = bytearray()
        self._work_dir: Path | None = None
        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._tts_reset_needed = False
        self._t2w_reset_needed = False
        self._closed = False

    @classmethod
    def from_service(cls, svc: Any) -> OmniSidecarClient:
        exe, audio_gguf, tts_gguf, projector_gguf = discover_omni_paths(svc)
        return cls(
            omni_exe=exe,
            audio_gguf=audio_gguf,
            tts_gguf=tts_gguf,
            projector_gguf=projector_gguf,
            t2w_dir=discover_t2w_dir(svc),
        )

    @property
    def has_audio(self) -> bool:
        return self._exe is not None and self._audio_gguf is not None

    @property
    def has_tts(self) -> bool:
        return self._exe is not None and self._tts_gguf is not None

    @property
    def has_t2w(self) -> bool:
        return bool(self._exe and self._t2w_dir) and (self._t2w_ready is not False)

    def _ensure_work_dir(self) -> Path:
        if self._work_dir is None:
            self._work_dir = Path(tempfile.mkdtemp(prefix="strata-omni-"))
        return self._work_dir

    @staticmethod
    def _close_proc_streams(proc: subprocess.Popen[bytes]) -> None:
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    @classmethod
    def _terminate_proc(
        cls,
        proc: subprocess.Popen[bytes],
        *,
        send_quit: bool = False,
        close_streams: bool = True,
    ) -> None:
        if send_quit:
            try:
                if proc.stdin is not None and proc.poll() is None:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
            except OSError:
                pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if close_streams:
            cls._close_proc_streams(proc)

    def _ensure_started_locked(self) -> bool:
        if self._closed or not (self.has_audio or self.has_tts or self.has_t2w):
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        self._rx_buf.clear()
        cmd = [str(self._exe), "--serve"]
        if self._audio_gguf is not None:
            cmd += ["--audio", str(self._audio_gguf)]
        if self._tts_gguf is not None:
            cmd += ["--tts", str(self._tts_gguf)]
        if self._projector_gguf is not None:
            cmd += ["--projector", str(self._projector_gguf)]
        if self._t2w_dir is not None:
            cmd += ["--t2w-dir", str(self._t2w_dir)]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            cwd=str(self._ensure_work_dir()),
        )
        line = self._readline_locked()
        if not line.startswith("READY"):
            proc = self._proc
            self._proc = None
            if proc is not None:
                self._terminate_proc(proc)
            raise DuplexProtocolError(f"strata-omni failed to start: {line!r}")
        kv = _parse_kv_fields(line.split()[1:])
        if "t2w" in kv:
            self._t2w_ready = kv["t2w"] == "1"
        return True

    def _readline_locked(self) -> str:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise DuplexProtocolError("strata-omni stdout unavailable")
        nl = self._rx_buf.find(b"\n")
        if nl >= 0:
            line = bytes(self._rx_buf[:nl]).decode("utf-8", "replace").strip()
            del self._rx_buf[: nl + 1]
            return line

        if os.name == "nt":
            raw = proc.stdout.readline()
            if not raw:
                raise DuplexProtocolError("strata-omni exited unexpectedly")
            return raw.decode("utf-8", "replace").strip()

        fd = proc.stdout.fileno()
        deadline = time.monotonic() + self._timeout_s
        sel = selectors.DefaultSelector()
        try:
            sel.register(fd, selectors.EVENT_READ)
            while True:
                if self._closed:
                    raise DuplexProtocolError("strata-omni closed")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    self._proc = None
                    self._terminate_proc(proc)
                    raise DuplexTimeoutError("strata-omni timed out")
                ready = sel.select(min(0.1, rem))
                if not ready:
                    continue
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    raise DuplexProtocolError("strata-omni exited unexpectedly")
                self._rx_buf.extend(chunk)
                nl = self._rx_buf.find(b"\n")
                if nl >= 0:
                    line = bytes(self._rx_buf[:nl]).decode("utf-8", "replace").strip()
                    del self._rx_buf[: nl + 1]
                    return line
        finally:
            try:
                sel.close()
            except OSError:
                pass

    def _send_locked(self, line: str) -> str:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise DuplexProtocolError("strata-omni stdin unavailable")
        try:
            proc.stdin.write((line + "\n").encode("utf-8"))
            proc.stdin.flush()
        except OSError as exc:
            raise DuplexProtocolError(f"strata-omni write failed: {exc}") from None
        resp = self._readline_locked()
        if resp.startswith("ERR"):
            raise DuplexProtocolError(resp)
        return resp

    def request_tts_reset(self) -> None:
        """Lock-free atomic flag callable from Thread-1 on barge-in (zero TOCTOU against `self._lock`)."""
        with self._ctrl_lock:
            self._tts_reset_needed = True

    def request_t2w_reset(self) -> None:
        """Lock-free atomic Token2Wav reset flag callable from Thread-1 on barge-in."""
        with self._ctrl_lock:
            self._t2w_reset_needed = True

    def _consume_pending_tts_reset_locked(self) -> bool:
        with self._ctrl_lock:
            needed = self._tts_reset_needed
            self._tts_reset_needed = False
        if needed and self._proc is not None and self._proc.poll() is None and self.has_tts:
            try:
                self._send_locked("TTS_RESET")
            except Exception:
                pass
        return needed

    def _consume_pending_t2w_reset_locked(self) -> bool:
        with self._ctrl_lock:
            needed = self._t2w_reset_needed
            self._t2w_reset_needed = False
        if needed and self._proc is not None and self._proc.poll() is None and self.has_t2w:
            try:
                self._send_locked("T2W_RESET")
            except Exception:
                pass
        return needed

    def flush_pending_tts_reset(self) -> None:
        if not (self.has_tts or self.has_t2w):
            return
        with self._lock:
            self._consume_pending_tts_reset_locked()
            self._consume_pending_t2w_reset_locked()

    def audio_encode(self, pcm_f32_bytes: bytes, *, reset: bool = False) -> Path | None:
        """Encode 16 kHz mono float32 PCM bytes into an SVE1 embeddings file, or None when audio is unavailable."""
        if not self.has_audio or not pcm_f32_bytes:
            return None
        usable = len(pcm_f32_bytes) & ~3
        if usable <= 0:
            return None
        raw = pcm_f32_bytes[:usable]
        # strata-omni requires >= 1600 samples (0.1 s @ 16 kHz); right-pad short tails with silence.
        min_bytes = 1600 * 4
        if len(raw) < min_bytes:
            raw = raw + b"\x00" * (min_bytes - len(raw))
        n_samples = len(raw) // 4
        with self._lock:
            if not self._ensure_started_locked():
                return None
            wd = self._ensure_work_dir()
            uid = uuid.uuid4().hex[:12]
            in_path = wd / f"a-{uid}.f32"
            out_path = wd / f"a-{uid}.sve"
            in_path.write_bytes(raw)
            try:
                self._send_locked(
                    f"AUDIO_ENCODE {_quote_wire_path(in_path)} {n_samples} {_quote_wire_path(out_path)} "
                    f"reset={1 if reset else 0}"
                )
            finally:
                in_path.unlink(missing_ok=True)
            return out_path

    def tts_step(
        self,
        hidden_path: Path | str | None,
        slots: Sequence[int],
        token_ids: Sequence[int],
        *,
        max_audio_toks: int = DEFAULT_TTS_MAX_AUDIO_TOKS,
        reset: bool = False,
    ) -> tuple[list[int], bool, float]:
        """Generate 25 Hz S3 speech codes from spoken hidden states -> `(s3_codes, eos, elapsed_ms)`."""
        if not self.has_tts or not token_ids or not slots or hidden_path is None:
            return ([], False, 0.0)
        t0 = time.monotonic()
        with self._lock:
            if not self._ensure_started_locked():
                return ([], False, 0.0)
            was_pending = self._consume_pending_tts_reset_locked()
            eff_reset = bool(reset or was_pending)
            n_tok = len(token_ids)
            s_arg = ",".join(str(int(s)) for s in slots)
            t_arg = ",".join(str(int(t)) for t in token_ids)
            resp = self._send_locked(
                f"TTS_STEP {n_tok} {_quote_wire_path(hidden_path)} {s_arg} {t_arg} {int(max_audio_toks)} "
                f"reset={1 if eff_reset else 0}"
            )
        kv = _parse_kv_fields(resp.split()[1:])
        raw_codes = kv.get("codes", "")
        codes = [int(c) for c in raw_codes.split(",") if c.strip().lstrip("-").isdigit()] if raw_codes else []
        eos = kv.get("eos", "0") in ("1", "true", "True")
        ms = float(kv["ms"]) if "ms" in kv else (time.monotonic() - t0) * 1000.0
        return (codes, eos, ms)

    def t2w_step(
        self,
        codes: Sequence[int],
        *,
        final: bool = False,
        flush: bool = True,
        reset: bool = False,
    ) -> tuple[bytes, int, float]:
        """Synthesize 24 kHz mono PCM16 audio from S3 codes -> `(pcm16_bytes, n_samples, elapsed_ms)`."""
        valid = [int(c) for c in codes if isinstance(c, int) and not isinstance(c, bool) and c >= 0]
        if not self.has_t2w or (not valid and not final):
            return (b"", 0, 0.0)
        t0 = time.monotonic()
        with self._lock:
            if not self._ensure_started_locked() or not self.has_t2w:
                return (b"", 0, 0.0)
            was_pending = self._consume_pending_t2w_reset_locked()
            eff_reset = bool(reset or was_pending)
            codes_arg = ",".join(str(c) for c in valid) if valid else "-"
            out_path = self._ensure_work_dir() / f"w-{uuid.uuid4().hex[:12]}.pcm16"
            try:
                resp = self._send_locked(
                    f"T2W_STEP {codes_arg} {_quote_wire_path(out_path)} "
                    f"final={1 if final else 0} flush={1 if flush else 0} reset={1 if eff_reset else 0}"
                )
                pcm16 = out_path.read_bytes() if out_path.is_file() else b""
            finally:
                out_path.unlink(missing_ok=True)
        kv = _parse_kv_fields(resp.split()[1:])
        n_samples = int(kv["samples"]) if kv.get("samples", "").isdigit() else (len(pcm16) // 2)
        ms = float(kv["ms"]) if "ms" in kv else (time.monotonic() - t0) * 1000.0
        return (pcm16, n_samples, ms)

    def t2w_reset(self) -> None:
        if not self.has_t2w:
            return
        with self._lock:
            with self._ctrl_lock:
                self._t2w_reset_needed = False
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._send_locked("T2W_RESET")
                except Exception:
                    pass

    def tts_reset(self) -> None:
        if not self.has_tts:
            return
        with self._lock:
            with self._ctrl_lock:
                self._tts_reset_needed = False
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._send_locked("TTS_RESET")
                except Exception:
                    pass

    def audio_reset(self) -> None:
        if not self.has_audio:
            return
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._send_locked("AUDIO_RESET")
                except Exception:
                    pass

    def close(self) -> None:
        """Lock-free shutdown: kills child first, then closes pipe fds and work_dir after draining `_lock`."""
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is not None:
            got_lock = self._lock.acquire(blocking=False)
            try:
                self._terminate_proc(proc, send_quit=got_lock, close_streams=False)
            finally:
                if got_lock:
                    self._lock.release()
        got_wd = self._lock.acquire(timeout=0.5)
        try:
            if proc is not None:
                self._close_proc_streams(proc)
            wd = self._work_dir
            self._work_dir = None
        finally:
            if got_wd:
                self._lock.release()
        if wd is not None:
            shutil.rmtree(wd, ignore_errors=True)


# ------------------------------------------------------------------ tool-call parsing helper


def _parse_tool_call_payload(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    call_id = obj.get("tool_call_id") or obj.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        call_id = f"call_{uuid.uuid4().hex[:12]}"
    return {"tool_call_id": call_id, "name": name.strip(), "arguments": args}


# ------------------------------------------------------------------ dual-thread Anti-HOL TDM runner


class DuplexSessionRunner:
    """Two-thread Anti-HOL full-duplex session scheduler (Thread-1 WS Reader + Thread-2 TDM Worker)."""

    def __init__(
        self,
        ws: WsConnection,
        svc: Any,
        *,
        bridge: Any = None,
        omni: Any = None,
        vision_encoder: Any = None,
    ):
        self._ws = ws
        self._svc = svc
        self._tok = getattr(svc, "tok", None)
        self._tokens = resolve_duplex_tokens(self._tok)
        self._bridge = bridge if bridge is not None else self._build_bridge(svc)
        self._omni = omni if omni is not None else self._build_omni(svc)
        self._vision = vision_encoder if vision_encoder is not None else self._resolve_vision(svc)

        self._canvas = DuplexCanvasTracker()
        self._audio_buf = PcmRingBuffer()
        self._latest_frame = LatestFrameSlot()
        self._pending_events: collections.deque[str] = collections.deque()

        self._work_lock = threading.Lock()
        self._work_cond = threading.Condition(self._work_lock)
        self._stop_event = threading.Event()
        self._unit_cancel = threading.Event()
        self._barge_in_event = threading.Event()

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

        self._barge_in_played_ms: float | None = None
        self._tts_reset_pending = False
        self._tts_turn_started = False
        self._t2w_turn_started = False
        self._audio_out_seq = 0
        self._is_speaking = False
        self._has_pre_speak_snap = False
        self._open_slot_state = "closed"
        self._unit_emitted_speak_tag = False
        self._spoken_tokens: list[tuple[int, float]] = []
        self._speak_start_mono = 0.0
        self._unit_index = 0
        self._worker_thread: threading.Thread | None = None
        self._close_reason = "peer_closed"

    @staticmethod
    def _build_bridge(svc: Any) -> Any:
        factory = getattr(svc, "_duplex_bridge_factory", None)
        if callable(factory):
            return factory(svc)
        return PolyDuplexBridge(getattr(svc, "engine", None))

    @staticmethod
    def _build_omni(svc: Any) -> Any:
        factory = getattr(svc, "_duplex_omni_factory", None)
        if callable(factory):
            return factory(svc)
        return OmniSidecarClient.from_service(svc)

    @staticmethod
    def _resolve_vision(svc: Any) -> Any:
        custom = getattr(svc, "_duplex_vision_encoder", None)
        if custom is not None:
            return custom
        return getattr(svc, "vision", None)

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
        """Phase 3B binary audio downlink helper: `0x11 + u32(unit_idx) + u32(seq) + PCM16@24kHz`."""
        if not pcm16_24k:
            return
        self._safe_send_binary(struct.pack("<BII", BIN_TAG_AUDIO_OUT, int(unit_index), int(seq)) + pcm16_24k)

    def _encode_vision_frame(self, jpeg_bytes: bytes) -> tuple[Any, float] | None:
        if self._vision is None or not jpeg_bytes:
            return None
        t0 = time.monotonic()
        if callable(self._vision):
            res = self._vision(jpeg_bytes)
        else:
            res = self._vision.encode(jpeg_bytes)
        src = res[0] if isinstance(res, tuple) and len(res) >= 1 else res
        if src is None:
            return None
        return (src, (time.monotonic() - t0) * 1000.0)

    def _start_session(self, msg: dict[str, Any]) -> None:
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
        self._t2w_turn_started = False
        self._audio_out_seq = 0
        requested_max_spoken = max(1, int(msg.get("max_spoken_tokens_per_unit", DEFAULT_MAX_SPOKEN_TOKENS)))
        self._max_non_spoken = max(1, min(256, int(msg.get("max_non_spoken_tokens_per_unit", DEFAULT_MAX_NON_SPOKEN_TOKENS))))
        self._unit_samples = max(160, min(64000, int(msg.get("unit_samples", DEFAULT_UNIT_SAMPLES))))
        self._unit_interval_s = max(0.05, min(10.0, float(msg.get("unit_interval_ms", 1000)) / 1000.0))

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

        # Clamp max spoken tokens per unit to the engine's hidden ring capacity (default 64) to prevent slot wraparound.
        ring_cap = max(1, int(getattr(self._bridge, "ring_slots", PolyDuplexBridge.DEFAULT_RING_SLOTS) or PolyDuplexBridge.DEFAULT_RING_SLOTS))
        self._max_spoken = min(requested_max_spoken, ring_cap)

        sys_prompt = str(msg.get("system_prompt") or "")
        sys_parts: list[str] = []
        if sys_prompt:
            sys_parts.append(sys_prompt)
        if self._has_tools:
            sys_parts.append("# Tools\n" + json.dumps(tools, ensure_ascii=False))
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
            "has_audio": bool(getattr(self._omni, "has_audio", False)),
            "has_tts": bool(getattr(self._omni, "has_tts", False)),
            "has_t2w": bool(getattr(self._omni, "has_t2w", False)),
            "has_vision": self._vision is not None,
            "unit_samples": self._unit_samples,
            "output_sample_rate": OUTPUT_SAMPLE_RATE,
        })

    def _trigger_barge_in_immediate(self, played_ms: float) -> None:
        """Immediate Thread-1 barge-in path (< 50 ms): flag atomic TTS/T2W reset before waking worker, then STOP engine."""
        req_tts = getattr(self._omni, "request_tts_reset", None)
        if callable(req_tts):
            req_tts()
        req_t2w = getattr(self._omni, "request_t2w_reset", None)
        if callable(req_t2w):
            req_t2w()
        with self._work_cond:
            self._barge_in_played_ms = max(0.0, float(played_ms))
            self._barge_in_event.set()
            self._unit_cancel.set()
            self._tts_reset_pending = True
            self._work_cond.notify_all()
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
            self._close_reason = "client_request"
            self._stop_event.set()
            self._unit_cancel.set()
            self._bridge.stop()
            with self._work_cond:
                self._work_cond.notify_all()
            return
        if not self._started:
            self._safe_send_json({"type": "error", "code": "not_started", "message": "send session.start first"})
            return
        if mtype == "input.text":
            text = str(msg.get("text") or "")
            with self._work_cond:
                self._pending_events.append(text)
                self._work_cond.notify_all()
            return
        if mtype == "input.tool_result":
            payload = {
                "type": "tool_result",
                "tool_call_id": str(msg.get("tool_call_id") or ""),
                "content": msg.get("content", ""),
            }
            with self._work_cond:
                self._pending_events.append(json.dumps(payload, ensure_ascii=False))
                self._work_cond.notify_all()
            return
        if mtype == "unit.commit":
            with self._work_cond:
                if self._has_unconsumed_input_locked():
                    self._commit_requested = True
                    self._work_cond.notify_all()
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
            avail = self._audio_buf.push(body)
            if self._started and avail >= self._unit_samples:
                with self._work_cond:
                    self._work_cond.notify_all()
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

    def _execute_barge_in_worker(self, *, last_ns_tid: int | None = None) -> None:
        with self._work_cond:
            played_ms = self._barge_in_played_ms if self._barge_in_played_ms is not None else 0.0
            self._barge_in_played_ms = None
            self._barge_in_event.clear()
            need_tts_reset = self._tts_reset_pending
            self._tts_reset_pending = False

        if need_tts_reset:
            try:
                flush_fn = getattr(self._omni, "flush_pending_tts_reset", None)
                if callable(flush_fn):
                    flush_fn()
                else:
                    self._omni.tts_reset()
                    t2w_rst = getattr(self._omni, "t2w_reset", None)
                    if callable(t2w_rst):
                        t2w_rst()
            except Exception:
                pass

        restored = False
        replayed = 0
        tok = self._tokens
        can_restore_spoken = (
            self._open_slot_state in ("spoken", "closed")
            and self._has_pre_speak_snap
            and bool(self._spoken_tokens)
        )
        if can_restore_spoken:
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
                prefix = ([tok["<|speak|>"]] if self._unit_emitted_speak_tag else []) + [tid for tid, _ in spoken[:replayed]]
            else:
                prefix = []
            replay_ids = prefix + [tok["<|turn_eos|>"]] + self._spoken_slot_close_suffix()
            self._bridge.sfeed(replay_ids, want_logits=False)
            self._canvas.advance_linear(len(replay_ids))
            self._open_slot_state = "closed"
        elif self._open_slot_state == "spoken":
            # Interrupted before emitting spoken text in this unit: close the open <ai_spoken_slot> cleanly.
            end_tok = tok["<|turn_eos|>"] if self._is_speaking else tok["<|listen|>"]
            replay_ids = [end_tok] + self._spoken_slot_close_suffix()
            self._bridge.sfeed(replay_ids, want_logits=False)
            self._canvas.advance_linear(len(replay_ids))
            self._open_slot_state = "closed"
        elif self._open_slot_state == "non_spoken":
            close_ids = self._non_spoken_close_ids(last_ns_tid)
            if close_ids:
                self._bridge.sfeed(close_ids, want_logits=False)
                self._canvas.advance_linear(len(close_ids))
            self._open_slot_state = "closed"

        self._is_speaking = False
        self._has_pre_speak_snap = False
        self._unit_emitted_speak_tag = False
        self._spoken_tokens.clear()
        self._tts_turn_started = False
        self._t2w_turn_started = False
        self._unit_cancel.clear()
        touch_duplex_activity(self._svc)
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
        if self._pending_events:
            return True
        if self._input_mode in ("omni", "audio") and self._audio_buf.available_samples() >= self._unit_samples:
            return True
        if self._commit_requested:
            if self._has_unconsumed_input_locked():
                return True
            self._commit_requested = False
        return False

    def _run_one_unit(self) -> None:
        with self._work_cond:
            events: list[str] = []
            while self._pending_events:
                events.append(self._pending_events.popleft())
            self._commit_requested = False

        pcm16 = (
            self._audio_buf.pop_samples(self._unit_samples, pad_silence=False)
            if self._input_mode in ("omni", "audio")
            else b""
        )
        jpeg = self._latest_frame.take() if self._input_mode == "omni" else None

        if not self._is_speaking and not events and not pcm16 and jpeg is None:
            return

        # New unit begins: invalidate any previous unit's pre_speak snapshot before feeding new user inputs.
        self._has_pre_speak_snap = False
        self._unit_emitted_speak_tag = False
        self._spoken_tokens.clear()

        unit_idx = self._unit_index
        self._unit_index += 1
        t_unit0 = time.monotonic()
        vision_ms = 0.0
        audio_ms = 0.0
        feed_ms = 0.0
        llm_ms = 0.0
        tts_ms = 0.0
        t2w_ms = 0.0

        temp_files: list[Path] = []
        try:
            vision_src: Any = None
            if jpeg is not None:
                vres = self._encode_vision_frame(jpeg)
                if vres is not None:
                    vision_src, vision_ms = vres

            audio_path: Path | None = None
            if pcm16 and getattr(self._omni, "has_audio", False):
                t_a0 = time.monotonic()
                f32 = pcm16le_to_f32le(pcm16)
                audio_path = self._omni.audio_encode(f32, reset=(unit_idx == 0))
                audio_ms = (time.monotonic() - t_a0) * 1000.0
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

            self._bridge.ssnap("pre_unit")
            self._canvas.snapshot("pre_unit")

            tok = self._tokens
            unit_ids: list[int] = [tok["<unit>"]]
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
                ev_text = "\n".join(events)
                ev_ids = _tok_encode(self._tok, ev_text, parse_special=False)
                unit_ids.append(tok["<input_event_slot>"])
                unit_ids.extend(ev_ids)
                unit_ids.append(tok["</input_event_slot>"])
                self._canvas.advance_linear(len(ev_ids) + 2)

            unit_ids.append(tok["<ai_spoken_slot>"])
            self._canvas.advance_linear(1)

            pos3d_spec: str | None = None
            if unit_spans:
                pos3d_spec, sp3d_file = self._canvas.pack_spans(unit_spans)
                if sp3d_file is not None:
                    temp_files.append(sp3d_file)

            t_f0 = time.monotonic()
            self._bridge.sfeed(
                unit_ids,
                embeddings=merged_sve_path,
                image_pad=(tok.pad_id if merged_sve_path is not None else None),
                pos3d=pos3d_spec,
                want_logits=True,
            )
            feed_ms = (time.monotonic() - t_f0) * 1000.0
            self._open_slot_state = "spoken"
        finally:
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
        self._spoken_tokens.clear()
        self._speak_start_mono = time.monotonic()

        # Spoken slot SGEN (hidden=True): strictly filter control tokens, <think>, and <tool_call> from TTS.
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
            nonlocal action, saw_turn_eos, emitted_tool_call, in_spoken_think, in_spoken_tool
            self._canvas.advance_linear(1)
            tid = st.token_id
            if tid == tok["<|listen|>"]:
                action = "listen"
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

            # Ordinary spoken text token: emit text.delta, record timestamp, and batch for single unit TTS call.
            action = "speak"
            self._is_speaking = True
            ts_ms = (time.monotonic() - self._speak_start_mono) * 1000.0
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

        sgen_spoken = self._bridge.sgen(
            self._max_spoken,
            stop=tok.spoken_stop_ids,
            ban=tok.spoken_ban_ids,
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

        # Single unit-batched TTS call (first chunk of a spoken turn: 28 codes + reset; continuation chunks: 25 codes).
        tts_codes: list[int] = []
        tts_eos = False
        if (
            unit_tts_pairs
            and getattr(self._omni, "has_tts", False)
            and not self._unit_cancel.is_set()
            and not self._barge_in_event.is_set()
        ):
            is_first_tts_chunk = not self._tts_turn_started
            tts_tids = [tid for tid, _slot in unit_tts_pairs]
            tts_slots = [slot for _tid, slot in unit_tts_pairs]
            max_audio = DEFAULT_TTS_FIRST_AUDIO_TOKS if is_first_tts_chunk else DEFAULT_TTS_MAX_AUDIO_TOKS
            tts_codes, tts_eos, step_ms = self._omni.tts_step(
                getattr(self._bridge, "hidden_shm_path", None),
                tts_slots,
                tts_tids,
                max_audio_toks=max_audio,
                reset=is_first_tts_chunk,
            )
            self._tts_turn_started = True
            tts_ms += step_ms
            if (
                (tts_codes or tts_eos)
                and not self._barge_in_event.is_set()
                and not self._unit_cancel.is_set()
                and not self._stop_event.is_set()
            ):
                self._safe_send_json({
                    "type": "tts.codes",
                    "unit_index": unit_idx,
                    "codes": tts_codes,
                    "eos": bool(tts_eos),
                })

        # Streaming Token2Wav 24 kHz PCM16 synthesis (keeps tts.codes JSON intact for backward compatibility).
        # Finalize Token2Wav ONLY on LLM <|turn_eos|>, never on per-unit TTS chunk eos, to keep seamless audio across units.
        t2w_final = bool(saw_turn_eos)
        if (
            getattr(self._omni, "has_t2w", False)
            and (tts_codes or (saw_turn_eos and self._t2w_turn_started))
            and not self._unit_cancel.is_set()
            and not self._barge_in_event.is_set()
            and not self._stop_event.is_set()
        ):
            pcm16_out, n_samples, step_t2w_ms = self._omni.t2w_step(
                tts_codes,
                final=t2w_final,
                flush=True,
                reset=not self._t2w_turn_started,
            )
            self._t2w_turn_started = not t2w_final
            t2w_ms += step_t2w_ms
            if pcm16_out and not self._barge_in_event.is_set() and not self._unit_cancel.is_set() and not self._stop_event.is_set():
                seq = self._audio_out_seq
                self._audio_out_seq += 1
                self._safe_send_json({
                    "type": "tts.audio",
                    "unit_index": unit_idx,
                    "seq": seq,
                    "sample_rate": OUTPUT_SAMPLE_RATE,
                    "channels": 1,
                    "samples": n_samples,
                    "eos": t2w_final,
                })
                self._safe_send_binary(struct.pack("<BII", BIN_TAG_AUDIO_OUT, unit_idx, seq) + pcm16_out)

        if self._barge_in_event.is_set():
            self._execute_barge_in_worker()
            return
        if self._stop_event.is_set():
            return

        if saw_turn_eos:
            self._tts_turn_started = False
            self._t2w_turn_started = False
            self._safe_send_json({"type": "turn.eos", "unit_index": unit_idx})

        if self._use_non_spoken_slot:
            # Non-spoken slot (hidden=False, NEVER enters TTS): handle <|no_action|>, <think>, and <tool_call>.
            non_spoken_open = [tok["</ai_spoken_slot>"], tok["<ai_non_spoken_slot>"]]
            t_f1 = time.monotonic()
            self._bridge.sfeed(non_spoken_open, want_logits=True)
            feed_ms += (time.monotonic() - t_f1) * 1000.0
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

            sgen_ns = self._bridge.sgen(
                self._max_non_spoken,
                stop=tok.non_spoken_stop_ids,
                ban=(),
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

        if unit_close:
            t_f2 = time.monotonic()
            self._bridge.sfeed(unit_close, want_logits=False)
            feed_ms += (time.monotonic() - t_f2) * 1000.0
            self._canvas.advance_linear(len(unit_close))
        self._open_slot_state = "closed"
        # Preserve this unit's pre_speak snapshot across the post-unit playback window unless it emitted a <tool_call>
        # or produced no spoken tokens (next unit clears it before feeding new user inputs).
        if emitted_tool_call or not self._spoken_tokens:
            self._has_pre_speak_snap = False
            self._unit_emitted_speak_tag = False
            self._spoken_tokens.clear()
        touch_duplex_activity(self._svc)

        total_ms = (time.monotonic() - t_unit0) * 1000.0
        self._safe_send_json({
            "type": "unit.state",
            "unit_index": unit_idx,
            "action": action,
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

    def _tdm_worker_loop(self) -> None:
        try:
            last_unit_at = time.monotonic()
            while not self._stop_event.is_set():
                with self._work_cond:
                    while not self._stop_event.is_set() and not self._has_unit_work_locked():
                        now = time.monotonic()
                        frame_age = self._latest_frame.frame_age()
                        if self._is_speaking:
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
                self._run_one_unit()
                last_unit_at = time.monotonic()
        except Exception as exc:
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

    def run(self) -> None:
        """Run Thread-1 (WS Reader) until session closes or peer disconnects; clean up 100% in `finally`."""
        try:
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
                if msg.is_text:
                    self._handle_json_message(msg.text)
                elif msg.is_binary:
                    self._handle_binary_message(msg.payload)
        except Exception as exc:
            self._close_reason = "internal_error"
            self._safe_send_json({"type": "error", "code": "internal_error", "message": str(exc)})
        finally:
            self._stop_event.set()
            self._unit_cancel.set()
            # Unblock worker first: stop engine AND kill/close omni lock-free before joining Thread-2.
            self._bridge.stop()
            try:
                self._omni.close()
            except Exception:
                pass
            with self._work_cond:
                self._work_cond.notify_all()
            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=5.0)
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


def handle_duplex_websocket(
    handler: Any,
    svc: Any,
    *,
    keepalive_s: float = DEFAULT_KEEPALIVE_S,
) -> None:
    """Entry point invoked from `http_handler.py` `do_GET` for `/v1/realtime` and `/v1/duplex/ws`."""
    ws = accept_websocket(handler, svc, keepalive_s=keepalive_s)
    if ws is None:
        return
    if not acquire_duplex_lease(svc):
        try:
            ws.send_json({
                "type": "error",
                "code": "session_busy",
                "message": "another full-duplex session is already active",
            })
        except WsError:
            pass
        ws.close(1013, "session_busy")
        return
    try:
        runner = DuplexSessionRunner(ws, svc)
        runner.run()
    finally:
        release_duplex_lease(svc)
