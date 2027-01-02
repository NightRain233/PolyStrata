"""Infrastructure, Canvas M-RoPE tracker, frame deduplication, and process bridges for full-duplex sessions.

Pure Python 3.10+ standard library (optional Pillow acceleration for visual frame dedup with stdlib SHA-256 fallback),
zero new environment switches, and zero edits to `serve/server.py`.
"""
from __future__ import annotations

import array
from dataclasses import dataclass
import hashlib
import io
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

from serve.server_parts.minicpmo import (
    Pos3dSpan,
    _SVE1_MAGIC,
    encode_sp3d,
    pack_pos3d_spec,
    read_sve1_records,
)

try:
    from PIL import Image as _PIL_Image  # type: ignore[import-not-found]
except Exception:
    _PIL_Image = None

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
DEFAULT_MAX_NON_SPOKEN_TOKENS = 96
DEFAULT_TTS_FIRST_AUDIO_TOKS = 75
DEFAULT_TTS_MAX_AUDIO_TOKS = 75
DEFAULT_TTS_FINAL_AUDIO_TOKS = 180
DEFAULT_TTFA_FIRST_TOKENS = 4
DEFAULT_TTFA_BURST_AUDIO_TOKS = 16
DEFAULT_TTS_TEXT_EOS = True


class DuplexError(RuntimeError):
    """Base error for full-duplex session orchestration."""


class DuplexProtocolError(DuplexError):
    """Raised when `strata-poly` or `strata-omni` returns an error or disconnects."""


class DuplexTimeoutError(DuplexProtocolError):
    """Raised on transient read timeout while waiting on `strata-poly` or `strata-omni`."""


class DuplexBusyError(DuplexError):
    """Raised when the engine or duplex slot cannot be acquired."""


# ------------------------------------------------------------------ incremental Canvas M-RoPE & SVE1 merger


class DuplexCanvasTracker:
    """Incremental Canvas M-RoPE position tracker synchronized with `strata-poly` KV rows, `SSNAP`/`SRESTORE`, and `SSLIDE`.

    Reuses `Pos3dSpan`, `encode_sp3d`, and `pack_pos3d_spec` from `serve.server_parts.minicpmo`.
    """

    def __init__(self) -> None:
        self.row_index: int = 0
        self.cursor: int = 0
        self.spans: list[Pos3dSpan] = []
        self.unit_boundaries: list[int] = []
        self._snapshots: dict[str, tuple[int, int, int, int]] = {}

    @property
    def seq_pos(self) -> int:
        return self.row_index

    @seq_pos.setter
    def seq_pos(self, value: int) -> None:
        self.row_index = int(value)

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

    def record_unit_boundary(self, seq_pos: int | None = None) -> None:
        """Record a clean `</unit>` KV row boundary eligible for turn-boundary `SSLIDE` compaction."""
        pos = self.row_index if seq_pos is None else int(seq_pos)
        if pos < 0:
            raise ValueError(f"unit boundary must be >= 0, got {pos}")
        if not self.unit_boundaries or pos > self.unit_boundaries[-1]:
            self.unit_boundaries.append(pos)
        elif pos not in self.unit_boundaries:
            self.unit_boundaries.append(pos)
            self.unit_boundaries.sort()

    def compact(self, keep_prefix: int, drop_end: int) -> int:
        """Compact KV rows `[keep_prefix, drop_end)` matching engine `SSLIDE` while keeping `cursor` monotonic."""
        kp = int(keep_prefix)
        de = int(drop_end)
        if not (0 <= kp < de <= self.row_index):
            raise ValueError(
                f"invalid compact range keep_prefix={kp} drop_end={de} for seq_pos={self.row_index}"
            )
        dropped = de - kp
        self.row_index -= dropped

        new_spans: list[Pos3dSpan] = []
        for sp in self.spans:
            if sp.at + sp.n <= kp:
                new_spans.append(sp)
            elif sp.at >= de:
                new_spans.append(
                    Pos3dSpan(at=sp.at - dropped, n=sp.n, after_pos=sp.after_pos, thw=sp.thw)
                )
        self.spans = new_spans

        new_bounds: list[int] = []
        for b in self.unit_boundaries:
            if b <= kp:
                new_bounds.append(b)
            elif b > de:
                new_bounds.append(b - dropped)
        self.unit_boundaries = new_bounds

        # Engine SSLIDE invalidates all SSNAP slots.
        self._snapshots.clear()
        return dropped

    def snapshot(self, tag: str) -> tuple[int, int]:
        self._snapshots[tag] = (self.row_index, self.cursor, len(self.spans), len(self.unit_boundaries))
        return (self.row_index, self.cursor)

    def restore(self, tag: str) -> tuple[int, int]:
        if tag not in self._snapshots:
            raise KeyError(f"unknown Canvas M-RoPE snapshot tag: {tag!r}")
        row_idx, cur, n_spans, n_bounds = self._snapshots[tag]
        self.row_index = row_idx
        self.cursor = cur
        del self.spans[n_spans:]
        del self.unit_boundaries[n_bounds:]
        self.unit_boundaries = [b for b in self.unit_boundaries if b <= row_idx]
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


# ------------------------------------------------------------------ audio ring buffer, latest-frame slot & dedup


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
    """Single-slot latest JPEG frame buffer (overwrites stale frames and drops aged frames on `take()`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slot: tuple[bytes, float] | None = None
        self.dropped_frames = 0
        self.dropped_stale = 0

    def put(self, jpeg_bytes: bytes, *, ts_mono: float | None = None) -> None:
        if not jpeg_bytes:
            return
        now = time.monotonic() if ts_mono is None else float(ts_mono)
        with self._lock:
            if self._slot is not None:
                self.dropped_frames += 1
            self._slot = (bytes(jpeg_bytes), now)

    def has_frame(self) -> bool:
        with self._lock:
            return self._slot is not None

    def frame_age(self, *, now: float | None = None) -> float | None:
        with self._lock:
            if self._slot is None:
                return None
            ts = self._slot[1]
        cur = time.monotonic() if now is None else float(now)
        return max(0.0, cur - ts)

    def take(self, max_age_s: float = 2.5, *, now: float | None = None) -> bytes | None:
        with self._lock:
            slot = self._slot
            self._slot = None
        if slot is None:
            return None
        frame, frame_at = slot
        cur = time.monotonic() if now is None else float(now)
        if max_age_s > 0.0 and (cur - frame_at) > max_age_s:
            with self._lock:
                self.dropped_stale += 1
            return None
        return frame

    def clear(self) -> None:
        with self._lock:
            self._slot = None


class FrameDedupFilter:
    """Lightweight static-screen frame deduplicator with 16x16 PIL grayscale L1 diff and SHA-256 fallback."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        keyframe_interval_s: float = 25.0,
        min_interval_ms: int = 800,
        diff_threshold: float = 0.015,
    ) -> None:
        self.enabled = bool(enabled)
        self.keyframe_interval_s = max(0.0, float(keyframe_interval_s))
        self.min_interval_ms = max(0, int(min_interval_ms))
        self.diff_threshold = max(0.0, min(1.0, float(diff_threshold)))
        self._last_sig: tuple[str, bytes] | None = None
        self._last_accepted_at: float = 0.0
        self.accepted = 0
        self.skipped = 0

    @staticmethod
    def _compute_signature(jpeg_bytes: bytes) -> tuple[str, bytes]:
        if _PIL_Image is not None:
            try:
                with _PIL_Image.open(io.BytesIO(jpeg_bytes)) as img:
                    thumb = img.convert("L").resize((16, 16))
                    return ("gray16", thumb.tobytes())
            except Exception:
                pass
        return ("sha256", hashlib.sha256(jpeg_bytes).digest())

    @staticmethod
    def _signature_diff(a: tuple[str, bytes], b: tuple[str, bytes]) -> float:
        if a[0] == "gray16" and b[0] == "gray16" and len(a[1]) == len(b[1]) and a[1]:
            return sum(abs(x - y) for x, y in zip(a[1], b[1])) / (255.0 * len(a[1]))
        return 0.0 if a == b else 1.0

    def reset(self) -> None:
        """Reset dedup state (for example on barge-in) so the next frame is accepted immediately."""
        self._last_sig = None
        self._last_accepted_at = 0.0

    def should_accept(
        self,
        jpeg_bytes: bytes,
        *,
        now: float | None = None,
        allow_keyframe: bool = True,
    ) -> bool:
        if not jpeg_bytes:
            return False
        t = time.monotonic() if now is None else float(now)
        if not self.enabled:
            self._last_accepted_at = t
            self.accepted += 1
            return True

        sig = self._compute_signature(jpeg_bytes)
        if self._last_sig is None:
            self._last_sig = sig
            self._last_accepted_at = t
            self.accepted += 1
            return True

        dt_s = max(0.0, t - self._last_accepted_at)
        if allow_keyframe and self.keyframe_interval_s > 0.0 and dt_s >= self.keyframe_interval_s:
            self._last_sig = sig
            self._last_accepted_at = t
            self.accepted += 1
            return True

        if dt_s * 1000.0 < float(self.min_interval_ms):
            self.skipped += 1
            return False

        diff = self._signature_diff(self._last_sig, sig)
        if diff >= self.diff_threshold:
            self._last_sig = sig
            self._last_accepted_at = t
            self.accepted += 1
            return True

        self.skipped += 1
        return False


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
    """Wire bridge for `strata-poly` session verbs (`SOPEN`/`SFEED`/`SGEN`/`SSNAP`/`SRESTORE`/`SSLIDE`/`SCLOSE`/`STOP`)."""

    DEFAULT_RING_SLOTS = 64

    def __init__(self, engine: Any, *, timeout_s: float = 30.0):
        self._engine = _unwrap_strata_engine(engine)
        self._timeout_s = float(timeout_s)
        self._temp_dir: Path | None = None
        self.hidden_shm_path: Path | None = None
        self.ring_slots: int = self.DEFAULT_RING_SLOTS
        self.max_context: int = 0
        self.n_embd: int = 0
        self.pos: int = 0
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
            if line.startswith((
                "SERR ",
                "ERR ",
                "SOPEN_ERR",
                "SFEED_ERR",
                "SGEN_ERR",
                "SSNAP_ERR",
                "SRESTORE_ERR",
                "SSLIDE_ERR",
                "SCLOSE_ERR",
            )):
                raise DuplexProtocolError(line)
            if any(line == p or line.startswith(p + " ") for p in prefixes):
                return _parse_kv_fields(line.split()[1:])

    def _update_pos_from_kv(self, kv: dict[str, str]) -> None:
        raw_pos = kv.get("pos")
        if raw_pos is not None and raw_pos.isdigit():
            self.pos = int(raw_pos)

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
            raw_ctx = info.get("max_ctx")
            self.max_context = int(raw_ctx) if (raw_ctx is not None and raw_ctx.isdigit() and int(raw_ctx) > 0) else 0
            raw_embd = info.get("embd")
            self.n_embd = int(raw_embd) if (raw_embd is not None and raw_embd.isdigit() and int(raw_embd) > 0) else 0
            self.pos = 0
            self._update_pos_from_kv(info)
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
            kv = self._expect_ok(("SFEED_DONE", "SFEED_OK", "OK"))
            self._update_pos_from_kv(kv)
            return kv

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
        t0 = time.perf_counter()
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
                    self._update_pos_from_kv(kv)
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
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def ssnap(self, tag: str) -> dict[str, str]:
        with self._io_lock:
            self._send_line(f"SSNAP {tag}")
            kv = self._expect_ok(("SSNAP_DONE", "SSNAP_OK", "OK"))
            self._update_pos_from_kv(kv)
            return kv

    def srestore(self, tag: str) -> dict[str, str]:
        with self._io_lock:
            self._send_line(f"SRESTORE {tag}")
            kv = self._expect_ok(("SRESTORE_DONE", "SRESTORE_OK", "OK"))
            self._update_pos_from_kv(kv)
            return kv

    def sslide(self, keep_prefix: int, drop_end: int) -> tuple[int, int, float]:
        """Compact KV cache `[keep_prefix, drop_end)` via `SSLIDE` -> `(new_pos, dropped, elapsed_ms)`."""
        kp = int(keep_prefix)
        de = int(drop_end)
        if kp < 0 or de <= kp:
            raise ValueError(f"invalid SSLIDE range: keep={kp} drop_end={de}")
        t0 = time.perf_counter()
        with self._io_lock:
            self._send_line(f"SSLIDE keep={kp} drop_end={de}")
            kv = self._expect_ok(("SSLIDE_DONE", "SSLIDE_OK", "OK"))
        dropped = int(kv["dropped"]) if kv.get("dropped", "").isdigit() else (de - kp)
        new_pos = int(kv["pos"]) if kv.get("pos", "").isdigit() else max(0, self.pos - dropped)
        ms = float(kv["ms"]) if "ms" in kv else (time.perf_counter() - t0) * 1000.0
        self.pos = new_pos
        return (new_pos, dropped, ms)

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
        """Delete per-session temp directory (`hidden.bin` and scratch `.sve`/`.f32` files) idempotently."""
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

    def _add_gguf_dirs(path_val: Any) -> bool:
        if isinstance(path_val, (str, Path)):
            s = str(path_val)
            if s.lower().endswith(".gguf"):
                p = Path(s)
                for cand in (p.parent, p.parent.parent):
                    if cand not in dirs:
                        dirs.append(cand)
                return True
        return False

    _add_gguf_dirs(getattr(eng, "model_path", None))
    raw_args = getattr(eng, "args", None)
    if not raw_args:
        spawn = getattr(eng, "spawn", None)
        if isinstance(spawn, (tuple, list)) and len(spawn) >= 2:
            raw_args = spawn[1]
    for arg in raw_args or ():
        if _add_gguf_dirs(arg):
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
    if not eng_exe:
        spawn = getattr(eng, "spawn", None)
        if isinstance(spawn, (tuple, list)) and len(spawn) >= 1:
            eng_exe = spawn[0]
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
        startup_timeout_s: float | None = None,
    ):
        self._exe = Path(omni_exe) if omni_exe else None
        self._audio_gguf = Path(audio_gguf) if audio_gguf else None
        self._tts_gguf = Path(tts_gguf) if tts_gguf else None
        self._projector_gguf = Path(projector_gguf) if projector_gguf else None
        self._t2w_dir = Path(t2w_dir) if t2w_dir else None
        self._t2w_ready: bool | None = None
        self._supports_pcm16: bool = False
        self._timeout_s = max(0.05, float(timeout_s))
        self._startup_timeout_s = (
            max(0.05, float(startup_timeout_s))
            if startup_timeout_s is not None
            else max(self._timeout_s, 60.0)
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._win_rx_q: queue.Queue[bytes | None] | None = None
        self._win_reader_proc: subprocess.Popen[bytes] | None = None
        self._win_reader_thread: threading.Thread | None = None
        self._rx_buf = bytearray()
        self._work_dir: Path | None = None
        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._prewarm_started = False
        self._prewarm_thread: threading.Thread | None = None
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
    def _close_proc_streams(proc: subprocess.Popen[bytes], *, close_stdout: bool = True) -> None:
        streams = (proc.stdin, proc.stdout) if close_stdout else (proc.stdin,)
        for stream in streams:
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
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
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout=0.5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            if os.name == "nt":
                try:
                    from strata_control.childenv import windows_no_window_kwargs

                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=3.0,
                        **windows_no_window_kwargs(),
                    )
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
            try:
                if proc.poll() is None:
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

    @classmethod
    def _stop_proc_and_reader(
        cls,
        proc: subprocess.Popen[bytes],
        reader: threading.Thread | None,
        *,
        send_quit: bool = False,
        close_streams: bool = True,
    ) -> None:
        cls._terminate_proc(proc, send_quit=send_quit, close_streams=False)
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=0.5)
        if close_streams:
            close_stdout = reader is None or not reader.is_alive()
            cls._close_proc_streams(proc, close_stdout=close_stdout)

    def _ensure_started_locked(self) -> bool:
        if self._closed or not (self.has_audio or self.has_tts or self.has_t2w):
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        old_proc = self._proc
        old_reader = self._win_reader_thread if (old_proc is not None and self._win_reader_proc is old_proc) else None
        self._proc = None
        self._supports_pcm16 = False
        self._win_rx_q = None
        self._win_reader_proc = None
        self._win_reader_thread = None
        if old_proc is not None:
            self._stop_proc_and_reader(old_proc, old_reader, send_quit=False, close_streams=True)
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
        from strata_control.childenv import quiet_crash_env, windows_no_window_kwargs
        env = quiet_crash_env(dict(os.environ))
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            env=env,
            cwd=str(self._ensure_work_dir()),
            **windows_no_window_kwargs(),
        )
        if self._closed:
            self._terminate_proc(proc, send_quit=False, close_streams=True)
            raise DuplexProtocolError("strata-omni closed")
        reader: threading.Thread | None = None
        if os.name == "nt":
            stdout = proc.stdout
            if stdout is None:
                self._terminate_proc(proc, send_quit=False, close_streams=True)
                raise DuplexProtocolError("strata-omni stdout unavailable")
            q: queue.Queue[bytes | None] = queue.Queue()

            def _win_reader(pipe: Any, out_q: queue.Queue[bytes | None]) -> None:
                buf = bytearray()
                try:
                    while True:
                        chunk = pipe.read(65536)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        while True:
                            nl = buf.find(b"\n")
                            if nl < 0:
                                break
                            out_q.put(bytes(buf[: nl + 1]))
                            del buf[: nl + 1]
                except (OSError, ValueError):
                    pass
                finally:
                    out_q.put(None)

            reader = threading.Thread(
                target=_win_reader,
                args=(stdout, q),
                name="strata-omni-win-reader",
                daemon=True,
            )
            try:
                reader.start()
            except Exception:
                self._win_rx_q = None
                self._win_reader_proc = None
                self._win_reader_thread = None
                self._terminate_proc(proc, send_quit=False, close_streams=True)
                raise
            self._win_rx_q = q
            self._win_reader_proc = proc
            self._win_reader_thread = reader
        self._proc = proc
        if self._closed:
            if self._proc is proc:
                self._proc = None
            if self._win_reader_proc is proc:
                self._win_rx_q = None
                self._win_reader_proc = None
                self._win_reader_thread = None
            self._stop_proc_and_reader(proc, reader, send_quit=False, close_streams=True)
            raise DuplexProtocolError("strata-omni closed")
        try:
            line = self._readline_locked(timeout_s=self._startup_timeout_s)
        except Exception:
            cur_proc = self._proc
            cur_reader = self._win_reader_thread if (cur_proc is not None and self._win_reader_proc is cur_proc) else None
            self._proc = None
            self._win_rx_q = None
            self._win_reader_proc = None
            self._win_reader_thread = None
            if cur_proc is not None:
                self._stop_proc_and_reader(cur_proc, cur_reader, send_quit=False, close_streams=True)
            raise
        if not line.startswith("READY"):
            cur_proc = self._proc
            cur_reader = self._win_reader_thread if (cur_proc is not None and self._win_reader_proc is cur_proc) else None
            self._proc = None
            self._win_rx_q = None
            self._win_reader_proc = None
            self._win_reader_thread = None
            if cur_proc is not None:
                self._stop_proc_and_reader(cur_proc, cur_reader, send_quit=False, close_streams=True)
            raise DuplexProtocolError(f"strata-omni failed to start: {line!r}")
        kv = _parse_kv_fields(line.split()[1:])
        if "t2w" in kv:
            self._t2w_ready = kv["t2w"] == "1"
        self._supports_pcm16 = kv.get("pcm16") == "1"
        return True

    def _readline_locked(self, *, timeout_s: float | None = None) -> str:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise DuplexProtocolError("strata-omni stdout unavailable")
        nl = self._rx_buf.find(b"\n")
        if nl >= 0:
            line = bytes(self._rx_buf[:nl]).decode("utf-8", "replace").strip()
            del self._rx_buf[: nl + 1]
            return line

        if os.name == "nt":
            q = self._win_rx_q
            reader = self._win_reader_thread if self._win_reader_proc is proc else None
            if self._win_reader_proc is not proc or q is None:
                raise DuplexProtocolError("strata-omni reader unavailable")
            eff_timeout = self._timeout_s if timeout_s is None else max(0.05, float(timeout_s))
            deadline = time.monotonic() + eff_timeout
            while True:
                if self._closed:
                    raise DuplexProtocolError("strata-omni closed")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    claimed = self._proc is proc
                    if not claimed:
                        raise DuplexProtocolError("strata-omni closed")
                    self._proc = None
                    if self._win_reader_proc is proc:
                        self._win_rx_q = None
                        self._win_reader_proc = None
                        self._win_reader_thread = None
                    self._stop_proc_and_reader(proc, reader, send_quit=False, close_streams=True)
                    raise DuplexTimeoutError("strata-omni timed out")
                try:
                    item = q.get(timeout=min(0.1, rem))
                except queue.Empty:
                    continue
                if self._closed:
                    raise DuplexProtocolError("strata-omni closed")
                if item is None or not item:
                    raise DuplexProtocolError("strata-omni exited unexpectedly")
                return item.decode("utf-8", "replace").strip()

        fd = proc.stdout.fileno()
        eff_timeout = self._timeout_s if timeout_s is None else max(0.05, float(timeout_s))
        deadline = time.monotonic() + eff_timeout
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

    def _prewarm_run(self) -> None:
        try:
            with self._lock:
                if not self._closed:
                    self._ensure_started_locked()
        except Exception:
            pass
        finally:
            if self._closed:
                cur_proc: subprocess.Popen[bytes] | None = None
                cur_reader: threading.Thread | None = None
                wd: Path | None = None
                with self._lock:
                    cur_proc = self._proc
                    cur_reader = (
                        self._win_reader_thread
                        if (cur_proc is not None and self._win_reader_proc is cur_proc)
                        else None
                    )
                    self._proc = None
                    self._win_rx_q = None
                    self._win_reader_proc = None
                    self._win_reader_thread = None
                    wd = self._work_dir
                    self._work_dir = None
                if cur_proc is not None:
                    self._stop_proc_and_reader(cur_proc, cur_reader, send_quit=False, close_streams=True)
                if wd is not None:
                    shutil.rmtree(wd, ignore_errors=True)

    def prewarm(self) -> None:
        """Asynchronously spawn and load `strata-omni --serve` in the background (idempotent)."""
        if self._closed or self._exe is None or not (self.has_audio or self.has_tts or self.has_t2w):
            return
        with self._ctrl_lock:
            if self._prewarm_started or self._closed:
                return
            self._prewarm_started = True
            t = threading.Thread(target=self._prewarm_run, name="strata-omni-prewarm", daemon=True)
            self._prewarm_thread = t
            try:
                t.start()
            except Exception:
                self._prewarm_started = False
                self._prewarm_thread = None
                raise

    def _audio_encode_f32_locked(self, raw: bytes, *, reset: bool) -> Path:
        # strata-omni requires >= 1600 samples (0.1 s @ 16 kHz); right-pad short tails with silence.
        min_bytes = 1600 * 4
        if len(raw) < min_bytes:
            raw = raw + b"\x00" * (min_bytes - len(raw))
        n_samples = len(raw) // 4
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

    def audio_encode(self, pcm_f32_bytes: bytes, *, reset: bool = False) -> Path | None:
        """Encode 16 kHz mono float32 PCM bytes into an SVE1 embeddings file, or None when audio is unavailable."""
        if not self.has_audio or not pcm_f32_bytes:
            return None
        usable = len(pcm_f32_bytes) & ~3
        if usable <= 0:
            return None
        raw = pcm_f32_bytes[:usable]
        with self._lock:
            if not self._ensure_started_locked():
                return None
            return self._audio_encode_f32_locked(raw, reset=reset)

    def audio_encode_pcm16(self, pcm16_bytes: bytes, *, reset: bool = False) -> Path | None:
        """Encode 16 kHz mono PCM16 LE bytes natively when `strata-omni` advertises `pcm16=1`, else float32 fallback."""
        if not self.has_audio or not pcm16_bytes:
            return None
        usable = len(pcm16_bytes) & ~1
        if usable <= 0:
            return None
        raw16 = pcm16_bytes[:usable]
        with self._lock:
            if not self._ensure_started_locked():
                return None
            if self._supports_pcm16:
                min_bytes = 1600 * 2
                if len(raw16) < min_bytes:
                    raw16 = raw16 + b"\x00" * (min_bytes - len(raw16))
                n_samples = len(raw16) // 2
                wd = self._ensure_work_dir()
                uid = uuid.uuid4().hex[:12]
                in_path = wd / f"a-{uid}.pcm16"
                out_path = wd / f"a-{uid}.sve"
                in_path.write_bytes(raw16)
                try:
                    self._send_locked(
                        f"AUDIO_ENCODE pcm16:{_quote_wire_path(in_path)} {n_samples} {_quote_wire_path(out_path)} "
                        f"reset={1 if reset else 0}"
                    )
                finally:
                    in_path.unlink(missing_ok=True)
                return out_path
            return self._audio_encode_f32_locked(pcm16le_to_f32le(raw16), reset=reset)

    def tts_step(
        self,
        hidden_path: Path | str | None,
        slots: Sequence[int],
        token_ids: Sequence[int],
        *,
        max_audio_toks: int = DEFAULT_TTS_MAX_AUDIO_TOKS,
        reset: bool = False,
        text_eos: bool = False,
    ) -> tuple[list[int], bool, float]:
        """Generate 25 Hz S3 speech codes from spoken hidden states -> `(s3_codes, eos, elapsed_ms)`."""
        if not self.has_tts:
            return ([], False, 0.0)
        is_zero_tok_eos = (not token_ids) and bool(text_eos)
        if not is_zero_tok_eos and (not token_ids or not slots or hidden_path is None):
            return ([], False, 0.0)
        t0 = time.perf_counter()
        with self._lock:
            if not self._ensure_started_locked():
                return ([], False, 0.0)
            was_pending = self._consume_pending_tts_reset_locked()
            eff_reset = bool(reset or was_pending)
            if is_zero_tok_eos:
                cmd = f"TTS_STEP 0 - - - {int(max_audio_toks)} reset={1 if eff_reset else 0} text_eos=1"
            else:
                n_tok = len(token_ids)
                s_arg = ",".join(str(int(s)) for s in slots)
                t_arg = ",".join(str(int(t)) for t in token_ids)
                cmd = (
                    f"TTS_STEP {n_tok} {_quote_wire_path(hidden_path)} {s_arg} {t_arg} {int(max_audio_toks)} "
                    f"reset={1 if eff_reset else 0}"
                )
                if text_eos:
                    cmd += " text_eos=1"
            resp = self._send_locked(cmd)
        kv = _parse_kv_fields(resp.split()[1:])
        raw_codes = kv.get("codes", "")
        codes = [int(c) for c in raw_codes.split(",") if c.strip().lstrip("-").isdigit()] if raw_codes else []
        eos = kv.get("eos", "0") in ("1", "true", "True")
        ms = float(kv["ms"]) if "ms" in kv else (time.perf_counter() - t0) * 1000.0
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
        t0 = time.perf_counter()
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
        ms = float(kv["ms"]) if "ms" in kv else (time.perf_counter() - t0) * 1000.0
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
        """Lock-free shutdown: kills child first, joins reader, then closes pipe fds and work_dir after draining `_lock`."""
        self._closed = True
        proc = self._proc
        reader = self._win_reader_thread if (proc is not None and self._win_reader_proc is proc) else None
        self._proc = None
        self._win_rx_q = None
        self._win_reader_proc = None
        self._win_reader_thread = None
        if proc is not None:
            got_lock = self._lock.acquire(blocking=False)
            try:
                self._stop_proc_and_reader(proc, reader, send_quit=got_lock, close_streams=False)
            finally:
                if got_lock:
                    self._lock.release()
        with self._ctrl_lock:
            prewarm_th = self._prewarm_thread
            self._prewarm_thread = None
        if prewarm_th is not None and prewarm_th.is_alive() and prewarm_th is not threading.current_thread():
            prewarm_th.join(timeout=1.5)
        got_wd = self._lock.acquire(timeout=0.5)
        wd: Path | None = None
        if got_wd:
            try:
                if proc is not None:
                    close_stdout = reader is None or not reader.is_alive()
                    self._close_proc_streams(proc, close_stdout=close_stdout)
                wd = self._work_dir
                self._work_dir = None
            finally:
                self._lock.release()
        if wd is not None:
            shutil.rmtree(wd, ignore_errors=True)


OmniCompanionBridge = OmniSidecarClient

_DUAL_OMNI_MIN_VRAM_MIB = 20 * 1024


def _detect_cuda_total_mib(svc: Any) -> int | None:
    """Return total VRAM in MiB for the active CUDA device, or None when unknown/non-CUDA/macOS."""
    if sys.platform == "darwin":
        return None
    cfg = getattr(svc, "cfg", None) or getattr(svc, "config", None)
    if not isinstance(cfg, dict):
        cfg_path = getattr(svc, "config_path", None)
        if cfg_path:
            try:
                loaded = json.loads(Path(str(cfg_path)).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg = loaded
            except (OSError, ValueError, TypeError):
                cfg = None
    if isinstance(cfg, dict):
        cfg_env = cfg.get("env")
        has_explicit_gpu = (
            cfg.get("cuda_device") not in (None, "")
            or cfg.get("gpu") is not None
            or cfg.get("gpus") is not None
            or (isinstance(cfg_env, dict) and "CUDA_VISIBLE_DEVICES" in cfg_env)
        )
        try:
            from serve.server_parts.launcher import _cuda_gpu_total_mib

            total = _cuda_gpu_total_mib(cfg)
            if isinstance(total, int) and not isinstance(total, bool) and total > 0:
                return total
        except Exception:
            pass
        if has_explicit_gpu:
            return None
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    cmd = ["nvidia-smi"]
    if cvd is not None:
        toks = [t.strip() for t in cvd.split(",") if t.strip()]
        if not toks or toks[0].lower() in ("-1", "none"):
            return None
        cmd += ["-i", toks[0]]
    cmd += ["--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    try:
        from strata_control.childenv import windows_no_window_kwargs

        r = subprocess.run(
            cmd,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=3.0,
            **windows_no_window_kwargs(),
        )
        if r.returncode != 0:
            return None
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return None
        total_mib = int(round(float(lines[0].split(",", 1)[0].strip())))
        return total_mib if total_mib > 0 else None
    except Exception:
        return None


def split_audio_and_acoustic_bridges(svc: Any) -> tuple[OmniSidecarClient, OmniSidecarClient]:
    """Build dual-process `(omni_audio, omni_acoustic)` bridges when both roles have weights and VRAM allows.

    When both audio GGUF and TTS/Token2Wav weights exist, spawns two dedicated lightweight `strata-omni` clients:
      - `omni_audio`: `--audio` only (serves Thread-2 `AUDIO_ENCODE` with zero lock contention).
      - `omni_acoustic`: `--tts [--projector] [--t2w-dir]` only (serves Thread-3 `TTS_STEP`/`T2W_STEP`).
    On non-macOS CUDA GPUs with `< 20 GiB` total VRAM, shares one combined process to avoid a second CUDA context.
    Falls back to a single shared instance when only one role (or neither) is present.
    """
    exe, audio_gguf, tts_gguf, projector_gguf = discover_omni_paths(svc)
    t2w_dir = discover_t2w_dir(svc)
    has_audio = exe is not None and audio_gguf is not None
    has_acoustic = exe is not None and (tts_gguf is not None or t2w_dir is not None)
    if has_audio and has_acoustic:
        total_mib = _detect_cuda_total_mib(svc) if sys.platform != "darwin" else None
        if not (total_mib is not None and 0 < total_mib < _DUAL_OMNI_MIN_VRAM_MIB):
            omni_audio = OmniSidecarClient(omni_exe=exe, audio_gguf=audio_gguf)
            omni_acoustic = OmniSidecarClient(
                omni_exe=exe,
                tts_gguf=tts_gguf,
                projector_gguf=projector_gguf,
                t2w_dir=t2w_dir,
            )
            return (omni_audio, omni_acoustic)
    single = OmniSidecarClient(
        omni_exe=exe,
        audio_gguf=audio_gguf,
        tts_gguf=tts_gguf,
        projector_gguf=projector_gguf,
        t2w_dir=t2w_dir,
    )
    return (single, single)
