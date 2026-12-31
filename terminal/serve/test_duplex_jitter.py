"""Focused unit tests for duplex micro-jitter fixes (acoustic lookahead & static keyframe deferral)."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.server_parts.duplex_acoustic import AcousticJob, DuplexAcousticWorker  # noqa: E402
from serve.server_parts.duplex_bridges import (  # noqa: E402
    BIN_TAG_AUDIO_PCM16,
    FrameDedupFilter,
    SgenResult,
    SgenToken,
)
from serve.server_parts.duplex_session import DuplexSessionRunner, resolve_duplex_tokens  # noqa: E402


class _FakeWs:
    closed = False

    def __init__(self) -> None:
        self.json_events: list[dict] = []
        self.binary_events: list[bytes] = []

    def send_json(self, payload: dict) -> None:
        self.json_events.append(payload)

    def send_binary(self, data: bytes) -> None:
        self.binary_events.append(data)

    def close(self, _code: int = 1000, _reason: str = "") -> None:
        self.closed = True


class _FakeTok:
    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        return [] if text.startswith("<") else [1]

    def decode(self, ids: list[int]) -> str:
        return "w" * len(ids)


class _BlockingTtsOmni:
    has_audio = False
    has_tts = True
    has_t2w = False

    def __init__(self) -> None:
        self.first_entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def tts_step(self, _h, _s, _t, **_kw):
        self.calls += 1
        if self.calls == 1:
            self.first_entered.set()
            self.release.wait(timeout=3.0)
        return ([101], False, 1.0)

    def tts_reset(self) -> None:
        pass

    def t2w_reset(self) -> None:
        pass


class _ScriptedBridge:
    ring_slots = 64
    max_context = 4096
    n_embd = 0
    hidden_shm_path = None

    def __init__(self, script: list[list[tuple[int, int | None]]]) -> None:
        self._script = script
        self._idx = 0
        self.sgen_times: list[float] = []
        self.sgen_event = threading.Event()

    def sopen(self) -> dict:
        return {"ring": "64", "max_ctx": "4096", "embd": "0"}

    def sfeed(self, _ids, **_kw) -> dict:
        return {"pos": "0"}

    def ssnap(self, _tag: str) -> dict:
        return {"pos": "0"}

    def srestore(self, _tag: str) -> dict:
        return {"pos": "0"}

    def sgen(self, _max_new: int, *, on_token=None, **_kw) -> SgenResult:
        self.sgen_times.append(time.monotonic())
        toks = self._script[self._idx] if self._idx < len(self._script) else []
        self._idx += 1
        out: list[SgenToken] = []
        for tid, slot in toks:
            st = SgenToken(token_id=tid, hidden_slot=slot)
            out.append(st)
            if on_token is not None:
                on_token(st)
        if self._idx >= 2:
            self.sgen_event.set()
        return SgenResult(tokens=out, stop_reason="stop", elapsed_ms=1.0)

    def stop(self) -> None:
        pass

    def close(self) -> bool:
        return True


def _make_job(gen: int, unit_idx: int) -> AcousticJob:
    return AcousticJob(
        gen=gen,
        unit_index=unit_idx,
        tok_ids=[10],
        hidden_path=None,
        hidden_slots=[0],
        max_audio_toks=20,
        is_first_tts_chunk=(unit_idx == 0),
        is_turn_eos=False,
    )


class TestDuplexJitterFixes(unittest.TestCase):
    def test_frame_dedup_default_25s_and_allow_keyframe(self):
        dedup = FrameDedupFilter()
        self.assertEqual(dedup.keyframe_interval_s, 25.0)

        # First frame accepted even when allow_keyframe=False.
        self.assertTrue(dedup.should_accept(b"FRAME_A", now=10.0, allow_keyframe=False))
        # Static frame rejected before 25 s even when allow_keyframe=True.
        self.assertFalse(dedup.should_accept(b"FRAME_A", now=15.0, allow_keyframe=True))
        self.assertFalse(dedup.should_accept(b"FRAME_A", now=34.9, allow_keyframe=True))
        # Pure static keepalive at >= 25 s deferred while allow_keyframe=False.
        self.assertFalse(dedup.should_accept(b"FRAME_A", now=35.5, allow_keyframe=False))
        # Static keepalive accepted once allow_keyframe=True.
        self.assertTrue(dedup.should_accept(b"FRAME_A", now=36.0, allow_keyframe=True))
        # Real screen change accepted after min_interval_ms even when allow_keyframe=False.
        self.assertTrue(dedup.should_accept(b"FRAME_B", now=37.0, allow_keyframe=False))

    def test_session_default_keyframe_and_speaking_deferral(self):
        ws = _FakeWs()
        runner = DuplexSessionRunner(
            ws,
            SimpleNamespace(tok=_FakeTok()),
            bridge=_ScriptedBridge([]),
            omni=_BlockingTtsOmni(),
        )
        runner._parse_start_options({})
        self.assertEqual(runner._frame_dedup.keyframe_interval_s, 25.0)

        # Prime dedup with frame A.
        self.assertTrue(runner._frame_dedup.should_accept(b"FRAME_A", now=1.0, allow_keyframe=False))
        # Simulate _run_one_unit calling dedup while speaking vs idle.
        runner._is_speaking = True
        self.assertFalse(
            runner._frame_dedup.should_accept(b"FRAME_A", now=30.0, allow_keyframe=not runner._is_speaking)
        )
        self.assertTrue(
            runner._frame_dedup.should_accept(b"FRAME_B", now=30.5, allow_keyframe=not runner._is_speaking)
        )
        runner._is_speaking = False
        self.assertTrue(
            runner._frame_dedup.should_accept(b"FRAME_B", now=60.0, allow_keyframe=not runner._is_speaking)
        )

    def test_acoustic_worker_pending_count_lifecycle(self):
        omni = _BlockingTtsOmni()
        ws = _FakeWs()
        worker = DuplexAcousticWorker(omni, send_json=ws.send_json, send_binary=ws.send_binary)
        self.assertEqual(worker.pending_count, 0)
        worker.start()
        try:
            self.assertTrue(worker.enqueue(_make_job(0, 0)))
            self.assertTrue(omni.first_entered.wait(timeout=2.0))
            self.assertEqual(worker.pending_count, 1)  # 1 busy, 0 queued
            self.assertTrue(worker.enqueue(_make_job(0, 1)))
            self.assertEqual(worker.pending_count, 2)  # 1 busy, 1 queued
            omni.release.set()
            self.assertTrue(worker.wait_idle(timeout=2.0))
            self.assertEqual(worker.pending_count, 0)

            # cancel_and_reset drops queued jobs cleanly.
            omni2 = _BlockingTtsOmni()
            worker2 = DuplexAcousticWorker(omni2, send_json=ws.send_json, send_binary=ws.send_binary)
            worker2.start()
            try:
                self.assertTrue(worker2.enqueue(_make_job(0, 0)))
                self.assertTrue(omni2.first_entered.wait(timeout=2.0))
                self.assertTrue(worker2.enqueue(_make_job(0, 1)))
                self.assertEqual(worker2.pending_count, 2)
                worker2.cancel_and_reset()
                self.assertEqual(worker2.pending_count, 1)  # only the in-flight job remains until unblocked
                omni2.release.set()
                self.assertTrue(worker2.wait_idle(timeout=2.0))
                self.assertEqual(worker2.pending_count, 0)
            finally:
                omni2.release.set()
                worker2.stop()
        finally:
            omni.release.set()
            worker.stop()

    def test_last_audio_rx_at_ignores_empty_and_odd_byte(self):
        runner = DuplexSessionRunner(
            _FakeWs(),
            SimpleNamespace(tok=_FakeTok()),
            bridge=_ScriptedBridge([]),
            omni=_BlockingTtsOmni(),
        )
        self.assertIsNone(runner._last_audio_rx_at)
        runner._handle_binary_message(bytes([BIN_TAG_AUDIO_PCM16]))
        self.assertIsNone(runner._last_audio_rx_at)
        runner._handle_binary_message(bytes([BIN_TAG_AUDIO_PCM16, 0x01]))
        self.assertIsNone(runner._last_audio_rx_at)
        runner._handle_binary_message(bytes([BIN_TAG_AUDIO_PCM16, 0x01, 0x02]))
        self.assertIsNotNone(runner._last_audio_rx_at)

    def _run_lookahead_case(self, *, last_audio_age_s: float | None, pending_target: int, interval_s: float) -> float:
        tok = _FakeTok()
        T = resolve_duplex_tokens(tok)
        script = [
            [(T["<|speak|>"], 0), (100, 1), (T["<|chunk_eos|>"], 2)],
            [(101, 3), (T["<|turn_eos|>"], 4)],
        ]
        bridge = _ScriptedBridge(script)
        omni = _BlockingTtsOmni()
        runner = DuplexSessionRunner(
            _FakeWs(),
            SimpleNamespace(tok=tok),
            bridge=bridge,
            omni=omni,
        )
        runner._started = True
        runner._input_mode = "audio"
        runner._unit_interval_s = interval_s
        runner._async_acoustic = True
        runner._is_speaking = True
        if last_audio_age_s is not None:
            runner._last_audio_rx_at = time.monotonic() - last_audio_age_s

        # Seed pending_count directly without running the acoustic thread so the queue depth is deterministic.
        if pending_target == 1:
            runner._acoustic._busy = True
        elif pending_target == 2:
            runner._acoustic._busy = True
            runner._acoustic.enqueue(_make_job(0, 99))

        runner._worker_thread = threading.Thread(target=runner._tdm_worker_loop, daemon=True)
        # Queue an initial unit.commit to run Unit 0 immediately, then observe gap to Unit 1.
        with runner._work_cond:
            runner._commit_requested = True
            runner._commit_force_unit = True
        t0 = time.monotonic()
        runner._worker_thread.start()
        try:
            finished = bridge.sgen_event.wait(timeout=0.9)
            if not finished:
                return time.monotonic() - t0
            return bridge.sgen_times[1] - bridge.sgen_times[0]
        finally:
            runner._stop_event.set()
            runner._unit_cancel.set()
            with runner._work_cond:
                runner._work_cond.notify_all()
            runner._worker_thread.join(timeout=2.0)

    def test_speaking_continuation_lookahead_and_caps(self):
        # 1) Dry mic + pending_count < 2 -> pipelines immediately (no 5 s sleep).
        gap_fast = self._run_lookahead_case(last_audio_age_s=1.0, pending_target=0, interval_s=5.0)
        self.assertLess(gap_fast, 0.25)

        # 2) Dry mic + pending_count == 2 -> capped (waits for unit_interval / pending drain).
        gap_capped = self._run_lookahead_case(last_audio_age_s=1.0, pending_target=2, interval_s=5.0)
        self.assertGreaterEqual(gap_capped, 0.5)

        # 3) Live mic (< 0.35 s ago) + pending_count < 2 -> honors unit_interval_s pacing.
        gap_live = self._run_lookahead_case(last_audio_age_s=0.05, pending_target=0, interval_s=0.45)
        self.assertGreaterEqual(gap_live, 0.30)


if __name__ == "__main__":
    unittest.main()
