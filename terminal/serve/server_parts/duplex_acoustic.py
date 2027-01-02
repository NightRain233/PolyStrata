"""Thread-3 asynchronous acoustic pipeline (`TTS_STEP` + `T2W_STEP`) with atomic `turn_gen` barge-in.

Decouples spoken LLM generation on Thread-2 from acoustic synthesis (~180-220 ms) while preserving:
  - Per-job private hidden-state `.f32` snapshots so `HiddenRingShm` wraparound never corrupts queued TTS jobs.
  - Lock-free / non-blocking `cancel_and_reset()` callable from Thread-1 on `control.barge_in`.
  - Four generation checkpoints plus `_emit_lock` serialization so ZERO stale `tts.codes` or `0x11` PCM16
    frames can ever escape after `barge_in.ack`.
  - Guaranteed `finally:` unlink of every owned per-job `.f32` file on normal completion, barge-in, or shutdown.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
from pathlib import Path
import struct
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import uuid

from serve.server_parts.duplex_bridges import BIN_TAG_AUDIO_OUT, OUTPUT_SAMPLE_RATE

# Mirrors Token2Wav::kForceFlushMinTokens in terminal/tools/omni/token2wav.cpp.
_T2W_FORCE_FLUSH_MIN_TOKENS = 10


def _unlink_quiet(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def snapshot_hidden_slots(
    shm_path: Path | str | None,
    slots: Sequence[int],
    n_embd: int,
    alloc_fn: Callable[[str], Path] | None = None,
) -> tuple[Path | None, list[int], bool]:
    """Copy `slots` hidden vectors out of `HiddenRingShm` into a contiguous private `.f32` file.

    Returns `(path, effective_slots, owned_hidden_path)`:
      - When `shm_path` is a real mmap file covering the requested slots and `n_embd > 0`, writes `len(slots)`
        contiguous float32 rows to a fresh `.f32` temp file and returns `(priv_path, [0], True)` so
        `strata-omni` `TTS_STEP` reads `0..k-1` contiguously from offset 0.
      - When `shm_path` is None, missing, `n_embd <= 0`, or too small (e.g. mocked unit-test bridge), returns
        `(shm_path, list(slots), False)` cleanly without copying.
    """
    slot_list = [int(s) for s in slots]
    if shm_path is None or not slot_list or int(n_embd) <= 0:
        return (Path(shm_path) if shm_path is not None else None, slot_list, False)

    src = Path(shm_path)
    try:
        if not src.is_file():
            return (src, slot_list, False)
        fsize = src.stat().st_size
    except OSError:
        return (src, slot_list, False)

    row_bytes = int(n_embd) * 4
    if any(s < 0 or (s + 1) * row_bytes > fsize for s in slot_list):
        return (src, slot_list, False)

    buf = bytearray(len(slot_list) * row_bytes)
    with src.open("rb") as fh:
        for idx, slot in enumerate(slot_list):
            fh.seek(slot * row_bytes)
            chunk = fh.read(row_bytes)
            if len(chunk) != row_bytes:
                return (src, slot_list, False)
            off = idx * row_bytes
            buf[off : off + row_bytes] = chunk

    priv_path = (
        alloc_fn(".f32")
        if callable(alloc_fn)
        else Path(tempfile.gettempdir()) / f"strata-hidden-{uuid.uuid4().hex[:12]}.f32"
    )
    try:
        priv_path.write_bytes(buf)
    except Exception:
        _unlink_quiet(priv_path)
        raise
    return (priv_path, [0], True)


@dataclass
class AcousticJob:
    """Single queued acoustic synthesis unit (or Unit-0 TTFA burst / turn-EOS flush)."""

    gen: int
    unit_index: int
    tok_ids: list[int]
    hidden_path: Path | None
    hidden_slots: list[int]
    max_audio_toks: int
    is_first_tts_chunk: bool
    is_turn_eos: bool
    t2w_flush: bool = True
    owned_hidden_path: bool = False
    append_text_eos: bool = False
    burst_id: int = 0


class DuplexAcousticWorker:
    """Thread-3 worker executing `TTS_STEP` + `T2W_STEP` + atomic resets off the Thread-2 LLM path."""

    def __init__(
        self,
        acoustic_omni: Any,
        *,
        send_json: Callable[[dict[str, Any]], None],
        send_binary: Callable[[bytes], None],
        emit_lock: threading.Lock | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_turn_audio_done: Callable[[int, bool], None] | None = None,
        on_short_ttfa_burst: Callable[[int, int], None] | None = None,
        on_audio_flushed: Callable[[int, int], None] | None = None,
        output_sample_rate: int = OUTPUT_SAMPLE_RATE,
    ) -> None:
        self._omni = acoustic_omni
        self._send_json = send_json
        self._send_binary = send_binary
        self._emit_lock = emit_lock if emit_lock is not None else threading.Lock()
        self._on_error = on_error
        self._on_turn_audio_done = on_turn_audio_done
        self._on_short_ttfa_burst = on_short_ttfa_burst
        self._on_audio_flushed = on_audio_flushed
        self._output_sample_rate = int(output_sample_rate)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: collections.deque[AcousticJob] = collections.deque()
        self._generation: int = 0
        self._pending_reset: bool = False
        self._busy: bool = False
        self._stopped: bool = False

        self._t2w_turn_started: bool = False
        self._audio_out_seq: int = 0
        self._thread: threading.Thread | None = None

    @property
    def emit_lock(self) -> threading.Lock:
        return self._emit_lock

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def t2w_turn_started(self) -> bool:
        return self._t2w_turn_started

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue) + (1 if self._busy else 0)

    def start(self) -> None:
        with self._lock:
            if self._stopped or (self._thread is not None and self._thread.is_alive()):
                return
            th = threading.Thread(
                target=self._run_loop,
                daemon=True,
                name="strata-duplex-acoustic",
            )
            self._thread = th
            th.start()

    def enqueue(self, job: AcousticJob) -> bool:
        """Queue `job` iff not stopped and `job.gen` matches current generation; unlinks rejected owned files."""
        accepted = False
        with self._lock:
            if not self._stopped and job.gen == self._generation:
                self._queue.append(job)
                self._cond.notify_all()
                accepted = True
        if not accepted and job.owned_hidden_path:
            _unlink_quiet(job.hidden_path)
        return accepted

    def cancel_and_reset(self) -> int:
        """Atomically bump `turn_gen`, drop & unlink all queued jobs, and schedule Thread-3 `TTS_RESET`/`T2W_RESET`.

        Safe to invoke directly from Thread-1 on `control.barge_in`: never blocks on `tts_step`/`t2w_step`
        or on `_emit_lock`.
        """
        req_tts = getattr(self._omni, "request_tts_reset", None)
        if callable(req_tts):
            req_tts()
        req_t2w = getattr(self._omni, "request_t2w_reset", None)
        if callable(req_t2w):
            req_t2w()

        dropped: list[AcousticJob] = []
        with self._lock:
            self._generation += 1
            new_gen = self._generation
            while self._queue:
                dropped.append(self._queue.popleft())
            self._pending_reset = True
            self._cond.notify_all()

        for job in dropped:
            if job.owned_hidden_path:
                _unlink_quiet(job.hidden_path)
        return new_gen

    def wait_reset_if_idle(self, timeout: float = 0.05) -> None:
        """If Thread-3 is not mid-job, wait briefly for its pending reset to apply without delaying active barge-in."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lock:
            while not self._stopped and self._pending_reset and not self._busy:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return
                self._cond.wait(timeout=rem)

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Wait until all queued jobs and resets finish (returns False on timeout)."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        with self._lock:
            while not self._stopped and (self._busy or bool(self._queue) or self._pending_reset):
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return False
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait(timeout=0.1)
            return True

    def stop(self, *, drain: bool = False, timeout: float = 3.0) -> None:
        """Stop Thread-3, optionally draining queued work first, and unlink all remaining owned hidden files."""
        if drain:
            self.wait_idle(timeout=timeout)
        dropped: list[AcousticJob] = []
        with self._lock:
            self._stopped = True
            self._generation += 1
            while self._queue:
                dropped.append(self._queue.popleft())
            self._cond.notify_all()
            th = self._thread
        for job in dropped:
            if job.owned_hidden_path:
                _unlink_quiet(job.hidden_path)
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout)

    def _is_current(self, gen: int) -> bool:
        with self._lock:
            return (not self._stopped) and (self._generation == gen)

    def _emit_if_current(self, gen: int, fn: Callable[[], None]) -> bool:
        with self._emit_lock:
            if not self._is_current(gen):
                return False
            fn()
            return True

    def _apply_reset(self) -> None:
        self._t2w_turn_started = False
        tts_rst = getattr(self._omni, "tts_reset", None)
        if callable(tts_rst):
            try:
                tts_rst()
            except Exception:
                pass
        t2w_rst = getattr(self._omni, "t2w_reset", None)
        if callable(t2w_rst):
            try:
                t2w_rst()
            except Exception:
                pass

    def _process_job(self, job: AcousticJob) -> tuple[float, float]:
        tts_ms = 0.0
        t2w_ms = 0.0

        # Checkpoint 1: before TTS_STEP
        if not self._is_current(job.gen):
            return (tts_ms, t2w_ms)

        tts_codes: list[int] = []
        tts_eos = False
        if (job.tok_ids or job.append_text_eos) and getattr(self._omni, "has_tts", False):
            if job.tok_ids:
                tts_kwargs: dict[str, Any] = {
                    "max_audio_toks": job.max_audio_toks,
                    "reset": job.is_first_tts_chunk,
                }
                if job.append_text_eos:
                    tts_kwargs["text_eos"] = True
                tts_codes, tts_eos, step_ms = self._omni.tts_step(
                    job.hidden_path,
                    job.hidden_slots,
                    job.tok_ids,
                    **tts_kwargs,
                )
            else:
                tts_codes, tts_eos, step_ms = self._omni.tts_step(
                    None,
                    [],
                    [],
                    max_audio_toks=job.max_audio_toks,
                    reset=False,
                    text_eos=True,
                )
            tts_ms += step_ms

        # Checkpoint 2: after TTS_STEP, before emitting tts.codes
        if not self._is_current(job.gen):
            return (tts_ms, t2w_ms)

        if tts_codes or tts_eos:
            sent = self._emit_if_current(
                job.gen,
                lambda: self._send_json({
                    "type": "tts.codes",
                    "unit_index": job.unit_index,
                    "codes": tts_codes,
                    "eos": bool(tts_eos),
                }),
            )
            if not sent:
                return (tts_ms, t2w_ms)

        # Checkpoint 3: before T2W_STEP
        if not self._is_current(job.gen):
            return (tts_ms, t2w_ms)

        t2w_final = bool(job.is_turn_eos)
        has_t2w = bool(getattr(self._omni, "has_t2w", False))
        pcm16_out = b""
        n_samples = 0
        if has_t2w and (tts_codes or (t2w_final and self._t2w_turn_started)):
            pcm16_out, n_samples, step_t2w_ms = self._omni.t2w_step(
                tts_codes,
                final=t2w_final,
                flush=job.t2w_flush,
                reset=not self._t2w_turn_started,
            )
            self._t2w_turn_started = not t2w_final
            t2w_ms += step_t2w_ms
        elif t2w_final:
            self._t2w_turn_started = False

        if self._is_current(job.gen):
            if (
                job.burst_id > 0
                and job.is_first_tts_chunk
                and not t2w_final
                and bool(job.tok_ids)
                and getattr(self._omni, "has_tts", False)
                and has_t2w
                and len(tts_codes) < _T2W_FORCE_FLUSH_MIN_TOKENS
                and not tts_eos
                and not pcm16_out
            ):
                if self._on_short_ttfa_burst is not None:
                    self._on_short_ttfa_burst(job.gen, job.burst_id)
            elif (pcm16_out or t2w_final) and self._on_audio_flushed is not None:
                self._on_audio_flushed(job.gen, job.burst_id)

        # Checkpoint 4: after T2W_STEP, before emitting tts.audio + binary 0x11 PCM16
        if pcm16_out and self._is_current(job.gen):
            def _emit_audio() -> None:
                seq = self._audio_out_seq
                self._audio_out_seq += 1
                self._send_json({
                    "type": "tts.audio",
                    "unit_index": job.unit_index,
                    "seq": seq,
                    "sample_rate": self._output_sample_rate,
                    "channels": 1,
                    "samples": n_samples,
                    "eos": t2w_final,
                })
                self._send_binary(
                    struct.pack("<BII", BIN_TAG_AUDIO_OUT, int(job.unit_index), int(seq)) + pcm16_out
                )

            self._emit_if_current(job.gen, _emit_audio)
        elif t2w_final and self._on_turn_audio_done is not None and self._is_current(job.gen):
            self._emit_if_current(job.gen, lambda: self._on_turn_audio_done(job.unit_index, False))

        return (tts_ms, t2w_ms)

    def run_inline(self, job: AcousticJob) -> tuple[float, float]:
        """Run one job synchronously on the caller's thread (used when `async_acoustic=False`)."""
        try:
            return self._process_job(job)
        finally:
            if job.owned_hidden_path:
                _unlink_quiet(job.hidden_path)

    def reset_inline_state(self) -> None:
        """Reset local acoustic turn state for synchronous (`async_acoustic=False`) barge-in handling."""
        self._t2w_turn_started = False

    def _run_loop(self) -> None:
        while True:
            job: AcousticJob | None = None
            do_reset = False
            with self._lock:
                while not self._stopped and not self._pending_reset and not self._queue:
                    self._cond.wait(timeout=0.25)
                if self._stopped:
                    return
                if self._pending_reset:
                    self._pending_reset = False
                    do_reset = True
                    self._busy = True
                elif self._queue:
                    job = self._queue.popleft()
                    self._busy = True

            if do_reset:
                try:
                    self._apply_reset()
                finally:
                    with self._lock:
                        self._busy = False
                        self._cond.notify_all()
                continue

            if job is not None:
                try:
                    self._process_job(job)
                except Exception as exc:
                    if self._on_error is not None:
                        self._emit_if_current(job.gen, lambda e=exc: self._on_error(e))
                finally:
                    if job.owned_hidden_path:
                        _unlink_quiet(job.hidden_path)
                    with self._lock:
                        self._busy = False
                        self._cond.notify_all()
