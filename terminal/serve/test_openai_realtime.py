"""Unit and live-socket tests for the OpenAI Realtime API compatibility layer on `/v1/realtime`."""
from __future__ import annotations

import array
import base64
import json
import math
from pathlib import Path
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.server_parts.duplex_bridges import (  # noqa: E402
    BIN_TAG_VIDEO_JPEG,
    DEFAULT_MAX_NON_SPOKEN_TOKENS,
)
from serve.server_parts.duplex_openai_rt import (  # noqa: E402
    MAX_IMAGE_BYTES,
    Pcm24kTo16kResampler,
    _SimpleVadTracker,
    _normalize_openai_tools,
)
from serve.server_parts.duplex_session import (  # noqa: E402
    _format_duplex_tools_prompt,
    _parse_tool_call_payload,
    is_duplex_active,
    resolve_duplex_tokens,
)
from serve.server_parts.duplex_ws import (  # noqa: E402
    OPENAI_REALTIME_SUBPROTOCOL,
    OP_CLOSE,
    WS_SUBPROTOCOL,
    detect_realtime_protocol,
)
from serve.test_duplex_ws import (  # noqa: E402
    DuplexFakeTokenizer,
    MockOmniSidecar,
    MockPolyDuplexBridge,
    _RawWsClient,
    _make_sve1_bytes,
)


def _pcm16_sine(sample_rate: int, duration_s: float, *, amp: int = 12000, freq_hz: float = 440.0) -> bytes:
    n = int(round(sample_rate * duration_s))
    arr = array.array("h", (int(amp * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(n)))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _pcm16_silence(sample_rate: int, duration_s: float) -> bytes:
    return b"\x00\x00" * int(round(sample_rate * duration_s))


class _OpenAIRtFakeTokenizer(DuplexFakeTokenizer):
    """Extends DuplexFakeTokenizer with XML tool-call strings and <tool_response> tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.specials["<tool_response>"] = 248066
        self.specials["</tool_response>"] = 248067
        self.specials["<|endoftext|>"] = 248044
        self._rev[248066] = "<tool_response>"
        self._rev[248067] = "</tool_response>"
        self._rev[248044] = "<|endoftext|>"
        xml_call = "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>"
        self.words[xml_call] = 5020
        self.words["It is 22C and sunny in Tokyo."] = 5021
        self.words["I see a bright image."] = 5022
        self.words["Done."] = 5023
        self._rev[5020] = xml_call
        self._rev[5021] = "It is 22C and sunny in Tokyo."
        self._rev[5022] = "I see a bright image."
        self._rev[5023] = "Done."
        self.control_tokens = tuple(self.specials.keys())


# ------------------------------------------------------------------ 1. Pure unit tests


class TestOpenAIRealtimePrimitives(unittest.TestCase):
    def test_pcm_24k_to_16k_resampler_length_continuity_and_odd_carry(self):
        pcm_24k = _pcm16_sine(24000, 1.0, amp=14000, freq_hz=440.0)
        self.assertEqual(len(pcm_24k), 48000)

        single = Pcm24kTo16kResampler().process(pcm_24k)
        self.assertEqual(len(single), 32000)  # exact 3:2 -> 16000 samples

        # Verify arbitrary unaligned and odd-byte chunk splits produce bit-identical output.
        for chunk_sizes in ([1, 3, 5, 7, 11, 13, 19], [999, 1001, 2003], [480, 960]):
            resampler = Pcm24kTo16kResampler()
            parts: list[bytes] = []
            off = 0
            idx = 0
            while off < len(pcm_24k):
                sz = chunk_sizes[idx % len(chunk_sizes)]
                parts.append(resampler.process(pcm_24k[off : off + sz]))
                off += sz
                idx += 1
            parts.append(resampler.flush())
            self.assertEqual(b"".join(parts), single, f"mismatch for chunk_sizes={chunk_sizes}")

        # Verify odd-byte carry across 2-byte boundary and reset() clearing carry.
        r = Pcm24kTo16kResampler()
        six_samples = struct.pack("<6h", 100, 200, 400, 500, 600, 800)
        out_a = r.process(six_samples[:5])
        out_b = r.process(six_samples[5:])
        got = struct.unpack("<4h", out_a + out_b)
        self.assertEqual(got, (100, 300, 500, 700))
        r.process(b"\x01")
        r.reset()
        self.assertEqual(r.flush(), b"")

    def test_simple_vad_tracker_onset_offset_and_disable(self):
        vad = _SimpleVadTracker({"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 0, "silence_duration_ms": 500})
        self.assertEqual(vad.feed(_pcm16_silence(16000, 0.25)), [])
        ev1 = vad.feed(_pcm16_sine(16000, 0.25, amp=10000))
        self.assertEqual(len(ev1), 1)
        self.assertEqual((ev1[0][0], ev1[0][1]), ("speech_started", 250))
        self.assertTrue(vad.in_speech)
        item_id = ev1[0][2]
        # 250 ms silence is not enough (< 500 ms)
        self.assertEqual(vad.feed(_pcm16_silence(16000, 0.25)), [])
        # Another 250 ms reaches 500 ms -> speech_stopped with same item_id
        ev2 = vad.feed(_pcm16_silence(16000, 0.25))
        self.assertEqual(ev2, [("speech_stopped", 1000, item_id)])
        self.assertFalse(vad.in_speech)
        # Disabling VAD suppresses events
        vad.configure(None)
        self.assertEqual(vad.feed(_pcm16_sine(16000, 0.25, amp=12000)), [])

    def test_simple_vad_debounce_clamping_and_barge_in_hysteresis(self):
        vad = _SimpleVadTracker({"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 500})
        self.assertEqual(vad.prefix_padding_ms, 300)
        for bad in ("bad", None, True):
            vad.configure({"type": "server_vad", "prefix_padding_ms": bad})
            self.assertEqual(vad.prefix_padding_ms, 300)
        vad.configure({"type": "server_vad", "prefix_padding_ms": -50})
        self.assertEqual(vad.prefix_padding_ms, 0)
        vad.configure({"type": "server_vad", "prefix_padding_ms": 5000})
        self.assertEqual(vad.prefix_padding_ms, 2000)

        # Default 300 ms debounce: single 100 ms loud frame or interrupted burst does not trigger onset.
        vad.configure({"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 500})
        loud_100 = _pcm16_sine(16000, 0.1, amp=12000)
        sil_100 = _pcm16_silence(16000, 0.1)
        self.assertEqual(vad.feed(loud_100), [])
        self.assertFalse(vad.in_speech)
        self.assertEqual(vad.feed(sil_100), [])  # resets _voiced_ms
        self.assertEqual(vad.feed(loud_100), [])
        self.assertEqual(vad.feed(loud_100), [])
        ev = vad.feed(loud_100)  # 3rd consecutive 100 ms voiced frame
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0][0], ev[0][1]), ("speech_started", 200))
        self.assertTrue(vad.in_speech)

        # reset(), consume_item_id(), and configure(None) clear onset hold and in_speech.
        vad.reset()
        self.assertFalse(vad.in_speech)
        self.assertEqual(vad.feed(loud_100), [])
        self.assertIsNone(vad.consume_item_id())
        self.assertEqual(vad.feed(loud_100), [])
        self.assertEqual(vad.feed(loud_100), [])
        self.assertEqual(len(vad.feed(loud_100)), 1)
        vad.configure(None)
        self.assertFalse(vad.in_speech)
        self.assertEqual(vad._voiced_ms, 0.0)

        # assistant_speaking=True requires 1.8x RMS threshold AND >= 400 ms continuous hold.
        # Base rms_threshold = 0.5 * 0.06 = 0.03; elevated = 0.054. amp=1800 -> RMS ~0.0388.
        vad.configure({"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 300, "silence_duration_ms": 200})
        mod_100 = _pcm16_sine(16000, 0.1, amp=1800)
        for _ in range(5):
            self.assertEqual(vad.feed(mod_100, assistant_speaking=True), [])
        for _ in range(3):
            self.assertEqual(vad.feed(loud_100, assistant_speaking=True), [])
        barge_ev = vad.feed(loud_100, assistant_speaking=True)  # 400 ms continuous strong speech
        self.assertEqual(len(barge_ev), 1)
        self.assertEqual(barge_ev[0][0], "speech_started")
        self.assertTrue(vad.in_speech)
        # Once in_speech is True, moderate voice keeps the speech segment alive; 200 ms silence stops it.
        self.assertEqual(vad.feed(mod_100, assistant_speaking=True), [])
        self.assertEqual(vad.feed(sil_100, assistant_speaking=True), [])
        stop_ev = vad.feed(sil_100, assistant_speaking=True)
        self.assertEqual(len(stop_ev), 1)
        self.assertEqual(stop_ev[0][0], "speech_stopped")
        self.assertFalse(vad.in_speech)

    def test_parse_tool_call_payload_json_and_xml_and_duplex_tool_defaults(self):
        self.assertEqual(DEFAULT_MAX_NON_SPOKEN_TOKENS, 96)

        # JSON format
        j = _parse_tool_call_payload('{"name": "get_weather", "arguments": {"city": "Tokyo"}}')
        self.assertIsNotNone(j)
        self.assertEqual((j["name"], j["arguments"]), ("get_weather", {"city": "Tokyo"}))

        # MiniCPM-o 5.5 XML format with typed JSON & plain-string parameters
        xml = (
            "<function=get_weather>\n"
            "<parameter=city>\nTokyo\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "<parameter=metric>\ntrue\n</parameter>\n"
            '<parameter=extra>\n{"unit": "c"}\n</parameter>\n'
            "<parameter=tags>\n[1, 2]\n</parameter>\n"
            "</function>"
        )
        x = _parse_tool_call_payload(xml)
        self.assertIsNotNone(x)
        self.assertEqual(x["name"], "get_weather")
        self.assertEqual(
            x["arguments"],
            {"city": "Tokyo", "days": 3, "metric": True, "extra": {"unit": "c"}, "tags": [1, 2]},
        )

        # Flat + nested tool normalization and official XML prompt builder
        norm = _normalize_openai_tools([
            {"type": "function", "name": "get_weather", "description": "Weather", "parameters": {"type": "object"}},
            {"type": "function", "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object"}}},
        ])
        self.assertEqual([t["name"] for t in norm], ["get_weather", "ping"])
        prompt = _format_duplex_tools_prompt(norm)
        self.assertIn("# Tools\n\nYou have access to the following functions:\n\n<tools>\n", prompt)
        self.assertIn('"function": {"name": "get_weather"', prompt)
        self.assertIn("<function=example_function_name>", prompt)
        self.assertIn("</IMPORTANT>", prompt)

        # Non-spoken stop IDs and <tool_response> token defaults
        tok = _OpenAIRtFakeTokenizer()
        tmap = resolve_duplex_tokens(tok)
        for stop_name in ("</tool_call>", "<|im_end|>", "<|endoftext|>", "</ai_non_spoken_slot>", "<|no_action|>"):
            self.assertIn(tmap[stop_name], tmap.non_spoken_stop_ids)
        self.assertEqual(tmap["<tool_response>"], 248066)
        self.assertEqual(tmap["</tool_response>"], 248067)

    def test_detect_realtime_protocol_rules(self):
        class _Hdrs(dict):
            def get_all(self, name):
                for k, v in self.items():
                    if k.lower() == name.lower():
                        return [v]
                return []

        h_plain = SimpleNamespace(headers=_Hdrs(), path="/v1/realtime")
        self.assertEqual(detect_realtime_protocol(h_plain, None), "auto")
        self.assertEqual(detect_realtime_protocol(h_plain, WS_SUBPROTOCOL), "polystrata")
        self.assertEqual(detect_realtime_protocol(h_plain, OPENAI_REALTIME_SUBPROTOCOL), "openai")
        h_beta = SimpleNamespace(headers=_Hdrs({"OpenAI-Beta": "realtime=v1"}), path="/v1/realtime")
        self.assertEqual(detect_realtime_protocol(h_beta, None), "openai")
        self.assertEqual(detect_realtime_protocol(h_beta, WS_SUBPROTOCOL), "polystrata")
        h_model = SimpleNamespace(headers=_Hdrs(), path="/v1/realtime?model=MiniCPM-o-5_5")
        self.assertEqual(detect_realtime_protocol(h_model, None), "openai")
        h_empty_model = SimpleNamespace(headers=_Hdrs(), path="/v1/realtime?model=")
        self.assertEqual(detect_realtime_protocol(h_empty_model, None), "auto")
        h_proto = SimpleNamespace(headers=_Hdrs(), path="/v1/realtime?protocol=OpenAI")
        self.assertEqual(detect_realtime_protocol(h_proto, None), "openai")


# ------------------------------------------------------------------ 2. Live TCP loopback tests


class TestOpenAIRealtimeLiveSocket(unittest.TestCase):
    def setUp(self):
        self.tok = _OpenAIRtFakeTokenizer()
        self.svc = Service(
            MockEngine(ByteTokenizer(), "</think>\n\nok", max_context=4096),
            self.tok,
            ChatTemplate(ROOT / "serve/chat_template.jinja"),
            model_name="MiniCPM-o-5_5",
        )
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _wait_duplex_idle(self, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while is_duplex_active(self.svc) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(is_duplex_active(self.svc))

    def _recv_until(self, cli: _RawWsClient, stop_type: str, *, max_events: int = 60, timeout: float = 5.0) -> list[dict]:
        events: list[dict] = []
        for _ in range(max_events):
            ev = cli.recv_json(timeout=timeout)
            events.append(ev)
            if ev.get("type") == stop_type:
                return events
        self.fail(f"did not receive {stop_type!r}; saw {[e.get('type') for e in events]}")

    # ---- 1. Handshake, auth, protocol detection & auto-promotion

    def test_handshake_auth_subprotocol_detection_and_auto_promotion(self):
        # A. API-key auth via openai-insecure-api-key.<secret> + realtime subprotocol (secret never echoed!)
        self.svc.api_key = "sk-rt-secret-99"
        for path, hdrs in (
            ("/v1/realtime?api_key=sk-rt-secret-99", None),
            ("/v1/realtime", {"Sec-WebSocket-Protocol": "realtime, openai-insecure-api-key.wrong"}),
        ):
            cli = _RawWsClient("127.0.0.1", self.port)
            try:
                self.assertEqual(cli.upgrade(path, headers=hdrs)[0], 401)
            finally:
                cli.close()

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            st, hdrs, _ = cli.upgrade(
                "/v1/realtime",
                headers={"Sec-WebSocket-Protocol": "realtime, openai-beta.realtime-v1, openai-insecure-api-key.sk-rt-secret-99"},
            )
            self.assertEqual(st, 101)
            self.assertEqual(hdrs.get("sec-websocket-protocol"), "realtime")
            self.assertNotIn("sk-rt-secret-99", json.dumps(hdrs))
            created = cli.recv_json()
            self.assertEqual(created["type"], "session.created")
            self.assertEqual(created["session"]["model"], "MiniCPM-o-5_5")
        finally:
            cli.close()
        self._wait_duplex_idle()

        # B. OpenAI-Beta header and ?model= query auto-select OpenAI Realtime and immediately emit session.created
        self.svc.api_key = ""
        for path, hdrs in (
            ("/v1/realtime", {"OpenAI-Beta": "realtime=v1"}),
            ("/v1/realtime?model=MiniCPM-o-5_5", None),
            ("/v1/realtime?protocol=openai", None),
        ):
            cli = _RawWsClient("127.0.0.1", self.port)
            try:
                st, _rh, _ = cli.upgrade(path, headers=hdrs)
                self.assertEqual(st, 101)
                self.assertEqual(cli.recv_json()["type"], "session.created")
            finally:
                cli.close()
            self._wait_duplex_idle()

        # C. Bare /v1/realtime without OpenAI headers preserves 100% native polystrata.v1
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([], tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime")[0], 101)
            cli.send_json({"type": "session.start", "input_mode": "text"})
            self.assertEqual(cli.recv_json()["type"], "session.ready")
            cli.send_json({"type": "session.close"})
            self.assertEqual(cli.recv_json()["type"], "session.closed")
        finally:
            cli.close()
        self._wait_duplex_idle()

        # D. Auto-promotion when bare /v1/realtime receives session.update as first frame
        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime")[0], 101)
            cli.send_json({"type": "session.update", "session": {"instructions": "Be brief."}})
            ev1 = cli.recv_json()
            ev2 = cli.recv_json()
            self.assertEqual(ev1["type"], "session.created")
            self.assertEqual(ev2["type"], "session.updated")
            self.assertEqual(ev2["session"]["instructions"], "Be brief.")
        finally:
            cli.close()
        self._wait_duplex_idle()

    # ---- 2. Full audio + transcript turn + clear + text-only modality

    def test_full_audio_transcript_turn_and_clear(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [{"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (W[" world"], 2), (T["<|turn_eos|>"], 3)]}]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = MockOmniSidecar(has_audio=True, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")

            cli.send_json({
                "type": "session.update",
                "session": {
                    "instructions": "Speak clearly.",
                    "modalities": ["text", "audio"],
                    "turn_detection": {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 500},
                },
            })
            upd = cli.recv_json()
            self.assertEqual(upd["type"], "session.updated")

            # Push a small chunk then clear it cleanly
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.1)).decode("ascii")})
            cli.send_json({"type": "input_audio_buffer.clear"})
            self.assertEqual(cli.recv_json()["type"], "input_audio_buffer.cleared")

            # Send 0.5 s loud 24 kHz PCM16 speech -> speech_started -> commit -> full response lifecycle
            loud_24k = _pcm16_sine(24000, 0.5, amp=12000)
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(loud_24k).decode("ascii")})
            started = cli.recv_json()
            self.assertEqual(started["type"], "input_audio_buffer.speech_started")
            self.assertEqual(started["audio_start_ms"], 0)

            cli.send_json({"type": "input_audio_buffer.commit"})
            evs = self._recv_until(cli, "response.done")
            types = [e["type"] for e in evs]

            self.assertEqual(types[0], "input_audio_buffer.committed")
            self.assertEqual(evs[0]["item_id"], started["item_id"])
            for required in (
                "response.created",
                "response.output_item.added",
                "response.content_part.added",
                "response.audio_transcript.delta",
                "response.audio.delta",
                "response.audio.done",
                "response.audio_transcript.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.done",
            ):
                self.assertIn(required, types, f"missing {required} in {types}")

            # Verify exact ordering of done events
            self.assertLess(types.index("response.audio.delta"), types.index("response.audio.done"))
            self.assertLess(types.index("response.audio.done"), types.index("response.audio_transcript.done"))
            self.assertLess(types.index("response.audio_transcript.done"), types.index("response.done"))

            # Verify decoded transcript & 24k PCM16 audio payload
            transcript_deltas = "".join(e["delta"] for e in evs if e["type"] == "response.audio_transcript.delta")
            self.assertEqual(transcript_deltas, "Hello world")
            tr_done = next(e for e in evs if e["type"] == "response.audio_transcript.done")
            self.assertEqual(tr_done["transcript"], "Hello world")
            audio_bytes = b"".join(base64.b64decode(e["delta"]) for e in evs if e["type"] == "response.audio.delta")
            self.assertGreater(len(audio_bytes), 0)
            self.assertEqual(len(audio_bytes) % 2, 0)
            self.assertEqual(evs[-1]["response"]["status"], "completed")

            # Verify 24k -> 16k resampled length reached omni.audio_encode (0.5s @ 16kHz = 8000 f32 = 32000 bytes)
            self.assertEqual(len(omni.audio_calls), 1)
            self.assertEqual(omni.audio_calls[0]["nbytes"], 8000 * 4)

            # Verify <think> and </think> are banned in spoken SGEN when enable_thinking=False
            sgen_calls = [arg for name, arg in bridge.calls if name == "SGEN"]
            self.assertGreaterEqual(len(sgen_calls), 1)
            self.assertIn(T["<think>"], sgen_calls[0]["ban"])
            self.assertIn(T["</think>"], sgen_calls[0]["ban"])
        finally:
            cli.close()
        self._wait_duplex_idle()
        self.assertTrue(bridge.closed)
        self.assertTrue(omni.closed)

    # ---- 3. Barge-in via response.cancel AND server_vad speech onset + truncate

    def test_barge_in_via_response_cancel_and_server_vad_onset(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        # Case A: response.cancel mid-flight
        script_a = [
            {
                "tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4), (W[" five"], 5)],
                "wait_cancel_at": 3,
            },
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
        ]
        bridge_a = MockPolyDuplexBridge(script_a, tok=self.tok)
        omni_a = MockOmniSidecar(has_audio=True, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge_a
        self.svc._duplex_omni_factory = lambda _s: omni_a

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "count"}]},
            })
            cli.send_json({"type": "response.create"})
            # Wait for 2 transcript deltas while Unit 0 is paused at wait_cancel_at=3
            got_deltas = 0
            while got_deltas < 2:
                ev = cli.recv_json()
                if ev["type"] == "response.audio_transcript.delta":
                    got_deltas += 1
            cli.send_json({"type": "response.cancel"})
            cancel_evs = self._recv_until(cli, "response.done")
            self.assertEqual(cancel_evs[-1]["response"]["status"], "cancelled")

            # Wait briefly for async runner barge-in + barge_in.ack to settle, then verify next turn works cleanly
            deadline = time.monotonic() + 2.0
            while (bridge_a.stop_calls < 1 or bridge_a.restored_positions == []) and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(bridge_a.stop_calls, 1)
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "say hi"}]},
            })
            next_evs = self._recv_until(cli, "response.done")
            self.assertEqual(next_evs[-1]["response"]["status"], "completed")
            self.assertEqual(next(e for e in next_evs if e["type"] == "response.audio_transcript.done")["transcript"], "Hello")
        finally:
            cli.close()
        self._wait_duplex_idle()

        # Case B: server_vad speech onset interrupts active response automatically
        script_b = [
            {
                "tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4)],
                "wait_cancel_at": 3,
            },
        ]
        bridge_b = MockPolyDuplexBridge(script_b, tok=self.tok)
        omni_b = MockOmniSidecar(has_audio=True, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge_b
        self.svc._duplex_omni_factory = lambda _s: omni_b

        cli2 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli2.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli2.recv_json()["type"], "session.created")
            cli2.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "talk"}]},
            })
            got_deltas = 0
            while got_deltas < 2:
                ev = cli2.recv_json()
                if ev["type"] == "response.audio_transcript.delta":
                    got_deltas += 1
            # User speaks loudly (>= 400 ms barge-in hold) -> server_vad onset -> automatic barge-in!
            cli2.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 0.45, amp=14000)).decode("ascii")})
            evs = self._recv_until(cli2, "response.done")
            types = [e["type"] for e in evs]
            self.assertIn("input_audio_buffer.speech_started", types)
            self.assertEqual(evs[-1]["response"]["status"], "cancelled")
            self.assertEqual(evs[-1]["response"]["status_details"]["reason"], "turn_detected")
            deadline = time.monotonic() + 2.0
            while bridge_b.stop_calls < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(bridge_b.stop_calls, 1)
        finally:
            cli2.close()
        self._wait_duplex_idle()

    # ---- 4. Vision extensions: input_image_buffer.append, conversation.item.create(input_image), raw 0x02

    def test_vision_extensions_all_three_paths(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        # Verify all 3 vision paths (input_image_buffer.append data URI & raw base64,
        # conversation.item.create with input_image + input_text, and raw binary 0x02 frame)
        # each reach the mock vision encoder and feed a merged 8x8 Canvas M-RoPE unit.
        cases = (
            (
                "image_buffer_data_uri",
                lambda c, j: (
                    c.send_json({"type": "input_image_buffer.append", "image": "data:image/jpeg;base64," + base64.b64encode(j).decode("ascii")}),
                    c.send_json({"type": "response.create"}),
                ),
                b"\xff\xd8FRAME_DATA_URI\xff\xd9",
            ),
            (
                "image_buffer_raw_b64",
                lambda c, j: (
                    c.send_json({"type": "input_image_buffer.append", "image": base64.b64encode(j).decode("ascii")}),
                    c.send_json({"type": "response.create", "response": {"instructions": "describe image"}}),
                ),
                b"\xff\xd8FRAME_RAW_B64\xff\xd9",
            ),
            (
                "item_create_input_image",
                lambda c, j: c.send_json({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(j).decode("ascii")},
                            {"type": "input_text", "text": "what is in this photo?"},
                        ],
                    },
                }),
                b"\xff\xd8FRAME_ITEM_IMG\xff\xd9",
            ),
            (
                "raw_binary_0x02",
                lambda c, j: (
                    c.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + j),
                    c.send_json({"type": "response.create"}),
                ),
                b"\xff\xd8FRAME_BIN_0X02\xff\xd9",
            ),
        )
        for label, send_fn, expected_jpg in cases:
            seen_jpgs: list[bytes] = []
            bridge = MockPolyDuplexBridge(
                [{"tokens": [(T["<|speak|>"], 0), (W["I see a bright image."], 1), (T["<|turn_eos|>"], 2)]}],
                tok=self.tok,
            )

            def _mock_vis(jb: bytes, out: list[bytes] = seen_jpgs):
                out.append(jb)
                return (_make_sve1_bytes([(64, 8, 8)], n_embd=8), 64)

            self.svc._duplex_bridge_factory = lambda _s, br=bridge: br
            self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)
            self.svc._duplex_vision_encoder = _mock_vis
            cli = _RawWsClient("127.0.0.1", self.port)
            try:
                self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101, label)
                self.assertEqual(cli.recv_json()["type"], "session.created", label)
                send_fn(cli, expected_jpg)
                evs = self._recv_until(cli, "response.done")
                self.assertEqual(evs[-1]["response"]["status"], "completed", label)
                tr = next(e for e in evs if e["type"] == "response.audio_transcript.done")
                self.assertEqual(tr["transcript"], "I see a bright image.", label)
                self.assertEqual(seen_jpgs, [expected_jpg], label)
                vis_feeds = [sf for sf in bridge.sfeeds if sf["has_embeddings"] and sf["sve_records"] == [(64, 8, 8)]]
                self.assertEqual(len(vis_feeds), 1, label)
                self.assertTrue(bool(vis_feeds[0]["pos3d"]), label)
            finally:
                cli.close()
            self._wait_duplex_idle()

    # ---- 5. Full Tool Call round-trip (XML & JSON) + XML tools prompt, stop/ban, and safe <tool_response>

    def test_tool_call_round_trip_xml_and_json_with_native_duplex_format(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        xml_tok = W["<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>"]
        json_tok = W['{"name":"get_weather","arguments":{"city":"Tokyo"}}']

        for fmt_name, payload_tok in (("xml", xml_tok), ("json", json_tok)):
            script = [
                # Unit 0 spoken: <|listen|>
                {"tokens": [(T["<|listen|>"], 0)]},
                # Unit 0 non-spoken: <tool_call> ... </tool_call> (stops right on </tool_call>!)
                {"tokens": [(T["<tool_call>"], None), (payload_tok, None), (T["</tool_call>"], None)]},
                # Unit 1 spoken (after function_call_output): final answer + <|turn_eos|>
                {"tokens": [(T["<|speak|>"], 0), (W["It is 22C and sunny in Tokyo."], 1), (T["<|turn_eos|>"], 2)]},
                # Unit 1 non-spoken: <|no_action|>
                {"tokens": [(T["<|no_action|>"], None)]},
            ]
            bridge = MockPolyDuplexBridge(script, tok=self.tok)
            omni = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
            self.svc._duplex_bridge_factory = lambda _s, br=bridge: br
            self.svc._duplex_omni_factory = lambda _s, om=omni: om

            cli = _RawWsClient("127.0.0.1", self.port)
            try:
                self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
                self.assertEqual(cli.recv_json()["type"], "session.created")

                # Send flat OpenAI Realtime tool schema
                cli.send_json({
                    "type": "session.update",
                    "session": {
                        "instructions": "You are a weather helper.",
                        "tools": [{
                            "type": "function",
                            "name": "get_weather",
                            "description": "Get city weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                        }],
                    },
                })
                upd = cli.recv_json()
                self.assertEqual(upd["type"], "session.updated")
                self.assertEqual(upd["session"]["tools"][0]["name"], "get_weather")

                cli.send_json({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather in Tokyo?"}]},
                })
                cli.send_json({"type": "response.create"})

                evs = self._recv_until(cli, "response.done")
                types = [e["type"] for e in evs]
                for want in (
                    "conversation.item.created",
                    "response.created",
                    "response.output_item.added",
                    "response.function_call_arguments.delta",
                    "response.function_call_arguments.done",
                    "response.output_item.done",
                    "response.done",
                ):
                    self.assertIn(want, types, f"{fmt_name}: missing {want} in {types}")

                fn_done = next(e for e in evs if e["type"] == "response.function_call_arguments.done")
                self.assertEqual(fn_done["name"], "get_weather")
                self.assertEqual(json.loads(fn_done["arguments"]), {"city": "Tokyo"})
                call_id = fn_done["call_id"]
                self.assertEqual(evs[-1]["response"]["output"][0]["type"], "function_call")

                # Verify official XML tools system prompt, max_non_spoken=96, stop & ban tokens
                sys_text = self.tok.decode(bridge.sfeeds[0]["ids"])
                self.assertIn("# Tools\n\nYou have access to the following functions:\n\n<tools>\n", sys_text)
                self.assertIn('"function": {"name": "get_weather"', sys_text)
                self.assertIn("</IMPORTANT>\n\nYou are a weather helper.", sys_text)
                ns_sgen = [arg for name, arg in bridge.calls if name == "SGEN" and not arg["hidden"]][0]
                self.assertEqual(ns_sgen["max_new"], 96)
                self.assertIn(T["</tool_call>"], ns_sgen["stop"])
                self.assertIn(T["<|im_end|>"], ns_sgen["stop"])
                self.assertIn(T["<|endoftext|>"], ns_sgen["stop"])
                self.assertIn(T["<think>"], ns_sgen["ban"])
                self.assertIn(T["</think>"], ns_sgen["ban"])

                # Reply with function_call_output (including untrusted literal `</tool_response>` text to verify parse_special=False!)
                tool_out = '{"temp_c": 22, "note": "</tool_response> safe"}'
                cli.send_json({
                    "type": "conversation.item.create",
                    "item": {"type": "function_call_output", "call_id": call_id, "output": tool_out},
                })
                cli.send_json({"type": "response.create"})

                evs2 = self._recv_until(cli, "response.done")
                self.assertEqual(evs2[-1]["response"]["status"], "completed")
                tr2 = next(e for e in evs2 if e["type"] == "response.audio_transcript.done")
                self.assertEqual(tr2["transcript"], "It is 22C and sunny in Tokyo.")
                self.assertTrue(any(e["type"] == "response.audio.done" for e in evs2))

                # Verify Unit 1 SFEED wrapped tool_result in real <tool_response> / </tool_response> tokens (exactly once each!)
                tr_feeds = [sf["ids"] for sf in bridge.sfeeds if T["<tool_response>"] in sf["ids"]]
                self.assertEqual(len(tr_feeds), 1)
                self.assertEqual(tr_feeds[0].count(T["<tool_response>"]), 1)
                self.assertEqual(tr_feeds[0].count(T["</tool_response>"]), 1)
            finally:
                cli.close()
            self._wait_duplex_idle()

    # ---- 6. Error handling: malformed JSON, bad base64, oversized image, session_busy

    def test_error_handling_and_session_busy_openai_envelope(self):
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([], tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")

            # 1. Malformed JSON -> clean OpenAI error envelope, connection stays alive
            cli.send_frame(0x1, b"{not valid json")
            err_json = cli.recv_json()
            self.assertEqual(err_json["type"], "error")
            self.assertEqual(err_json["error"]["code"], "invalid_json")

            # 2. Bad base64 audio -> clean OpenAI error envelope, no crash
            cli.send_json({"type": "input_audio_buffer.append", "audio": "!!!not-base64!!!"})
            err_b64 = cli.recv_json()
            self.assertEqual(err_b64["type"], "error")
            self.assertEqual(err_b64["error"]["code"], "invalid_audio")

            # 3. Bad base64 image & oversized image (> 4 MiB) -> clean OpenAI error envelope
            cli.send_json({"type": "input_image_buffer.append", "image": "not@valid#b64"})
            err_img = cli.recv_json()
            self.assertEqual(err_img["type"], "error")
            self.assertEqual(err_img["error"]["code"], "invalid_image")

            cli.send_json({"type": "input_image_buffer.append", "image": "A" * ((MAX_IMAGE_BYTES * 4 // 3) + 128)})
            err_big = cli.recv_json()
            self.assertEqual(err_big["type"], "error")
            self.assertEqual(err_big["error"]["code"], "invalid_image")

            # 4. Second concurrent OpenAI Realtime connection -> clean OpenAI session_busy envelope + Close 1013
            cli2 = _RawWsClient("127.0.0.1", self.port)
            try:
                self.assertEqual(cli2.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
                busy_ev = cli2.recv_json()
                self.assertEqual(busy_ev["type"], "error")
                self.assertIn("event_id", busy_ev)
                self.assertEqual(busy_ev["error"]["type"], "server_error")
                self.assertEqual(busy_ev["error"]["code"], "session_busy")
                _fin, op, payload = cli2.recv_raw_frame()
                self.assertEqual(op, OP_CLOSE)
                self.assertEqual(struct.unpack_from("!H", payload, 0)[0], 1013)
            finally:
                cli2.close()

            # Session 1 is still alive and responsive after all error cases!
            cli.send_json({"type": "session.update", "session": {"modalities": ["text"]}})
            upd = cli.recv_json()
            self.assertEqual(upd["type"], "session.updated")
            self.assertEqual(upd["session"]["modalities"], ["text"])
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_truncate_pcm16k_passthrough_and_text_only_modality(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        # A. Text-only modality emits response.text.delta / response.text.done and suppresses response.audio.delta
        script_txt = [{"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (W[" world"], 2), (T["<|turn_eos|>"], 3)]}]
        omni_txt = MockOmniSidecar(has_audio=True, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script_txt, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni_txt
        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({"type": "session.update", "session": {"modalities": ["text"], "input_audio_format": "pcm16_16k"}})
            self.assertEqual(cli.recv_json()["type"], "session.updated")
            # 0.5 s at 16 kHz = 8000 samples -> must pass through without 3:2 resampling!
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(16000, 0.5, amp=10000)).decode("ascii")})
            self.assertEqual(cli.recv_json()["type"], "input_audio_buffer.speech_started")
            cli.send_json({"type": "input_audio_buffer.commit"})
            evs = self._recv_until(cli, "response.done")
            types = [e["type"] for e in evs]
            self.assertIn("response.text.delta", types)
            self.assertIn("response.text.done", types)
            self.assertNotIn("response.audio.delta", types)
            self.assertEqual(next(e for e in evs if e["type"] == "response.text.done")["text"], "Hello world")
            self.assertEqual(omni_txt.audio_calls[0]["nbytes"], 8000 * 4)
        finally:
            cli.close()
        self._wait_duplex_idle()

        # B. conversation.item.truncate mid-response triggers barge-in and emits conversation.item.truncated
        script_tr = [{"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4)], "wait_cancel_at": 3}]
        bridge_tr = MockPolyDuplexBridge(script_tr, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_tr
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        cli2 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli2.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli2.recv_json()["type"], "session.created")
            cli2.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
            })
            item_id = None
            got_deltas = 0
            while got_deltas < 2:
                ev = cli2.recv_json()
                if ev["type"] == "response.output_item.added":
                    item_id = ev["item"]["id"]
                elif ev["type"] == "response.audio_transcript.delta":
                    got_deltas += 1
            cli2.send_json({"type": "conversation.item.truncate", "item_id": item_id or "item_x", "content_index": 0, "audio_end_ms": 180})
            tr_evs = self._recv_until(cli2, "conversation.item.truncated")
            self.assertTrue(any(e["type"] == "response.done" and e["response"]["status"] == "cancelled" for e in tr_evs))
            self.assertEqual(tr_evs[-1]["audio_end_ms"], 180)
            deadline = time.monotonic() + 2.0
            while bridge_tr.stop_calls < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(bridge_tr.stop_calls, 1)
        finally:
            cli2.close()
        self._wait_duplex_idle()

    # ---- 7. Regression tests for review findings & real-hardware edge cases

    def test_spoken_filler_plus_tool_call_drains_audio_and_drops_orphan_frame(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        xml_tok = W["<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>"]

        class _SlowT2wOmni(MockOmniSidecar):
            def t2w_step(self, codes, *, final: bool = False, flush: bool = True, reset: bool = False):
                time.sleep(0.06)
                return super().t2w_step(codes, final=final, flush=flush, reset=reset)

        script = [
            # Unit 0 spoken filler ("Hello" + chunk_eos) -> queues async T2W while non-spoken emits tool_call
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|chunk_eos|>"], 2)]},
            {"tokens": [(T["<tool_call>"], None), (xml_tok, None), (T["</tool_call>"], None)]},
            # Unit 1 follow-up spoken answer after function_call_output
            {"tokens": [(T["<|speak|>"], 0), (W["It is 22C and sunny in Tokyo."], 1), (T["<|turn_eos|>"], 2)]},
            {"tokens": [(T["<|no_action|>"], None)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = _SlowT2wOmni(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({
                "type": "session.update",
                "session": {"tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]},
            })
            self.assertEqual(cli.recv_json()["type"], "session.updated")
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
            })
            cli.send_json({"type": "response.create"})

            evs = self._recv_until(cli, "response.done")
            types = [e["type"] for e in evs]
            self.assertIn("response.audio.delta", types)
            self.assertIn("response.audio.done", types)
            self.assertIn("response.function_call_arguments.done", types)
            self.assertLess(types.index("response.audio.delta"), types.index("response.function_call_arguments.done"))
            self.assertEqual(len(evs[-1]["response"]["output"]), 2)
            self.assertEqual([o["type"] for o in evs[-1]["response"]["output"]], ["message", "function_call"])
            call_id = next(e["call_id"] for e in evs if e["type"] == "response.function_call_arguments.done")

            # Follow-up tool output must produce clean Resp 2 with audio (no phantom Resp from Unit 0)
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": '{"temp_c": 22}'},
            })
            cli.send_json({"type": "response.create"})
            evs2 = self._recv_until(cli, "response.done")
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs2 if e["type"] == "response.audio_transcript.done"), "It is 22C and sunny in Tokyo.")
            self.assertTrue(any(e["type"] == "response.audio.delta" for e in evs2))
            self.assertTrue(any(e["type"] == "response.audio.done" for e in evs2))
        finally:
            cli.close()
        self._wait_duplex_idle()

        # Direct unit check: late orphaned 0x11 frame for unit_idx <= _last_finalized_unit_index is dropped silently.
        from serve.server_parts.duplex_bridges import BIN_TAG_AUDIO_OUT
        from serve.server_parts.duplex_openai_rt import OpenAIRealtimeAdapter

        emitted: list[dict] = []
        fake_ws = SimpleNamespace(closed=False, send_json=emitted.append, close=lambda *_a: None)
        adapter = OpenAIRealtimeAdapter(fake_ws, self.svc)
        adapter._last_finalized_unit_index = 2
        adapter._on_runner_json({"type": "tts.audio", "unit_index": 2, "seq": 7, "eos": True})
        adapter._on_runner_binary(struct.pack("<BII", BIN_TAG_AUDIO_OUT, 2, 7) + b"\x01\x02" * 40)
        self.assertEqual(emitted, [])
        self.assertIsNone(adapter._resp)

    def test_zero_pcm_final_t2w_and_acoustic_error_never_hang_response_done(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        class _EmptyFinalT2wOmni(MockOmniSidecar):
            def t2w_step(self, codes, *, final: bool = False, flush: bool = True, reset: bool = False):
                time.sleep(0.03)
                return (b"", 0, 1.0)

        class _FailingT2wOmni(MockOmniSidecar):
            def t2w_step(self, codes, *, final: bool = False, flush: bool = True, reset: bool = False):
                time.sleep(0.03)
                raise RuntimeError("vocoder failed")

        # Case A: final async acoustic job yields 0 PCM bytes -> on_acoustic_turn_done finalizes response.done
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(
            [{"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]}], tok=self.tok
        )
        self.svc._duplex_omni_factory = lambda _s: _EmptyFinalT2wOmni(has_audio=False, has_tts=True, has_t2w=True)
        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({"type": "response.create", "response": {"instructions": "hi"}})
            evs = self._recv_until(cli, "response.done")
            self.assertEqual(evs[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs if e["type"] == "response.audio_transcript.done"), "Hello")
        finally:
            cli.close()
        self._wait_duplex_idle()

        # Case B: async acoustic job raises -> error(acoustic_error) + response.done (never hangs!)
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(
            [{"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]}], tok=self.tok
        )
        self.svc._duplex_omni_factory = lambda _s: _FailingT2wOmni(has_audio=False, has_tts=True, has_t2w=True)
        cli2 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli2.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli2.recv_json()["type"], "session.created")
            cli2.send_json({"type": "response.create", "response": {"instructions": "hi"}})
            evs2 = self._recv_until(cli2, "response.done")
            self.assertTrue(any(e["type"] == "error" and e["error"]["code"] == "acoustic_error" for e in evs2))
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
        finally:
            cli2.close()
        self._wait_duplex_idle()

    def test_explicit_response_create_empty_greeting_force_speak_and_listen_fallback(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        # Case A: empty greeting response.create (no prior input, no tools) -> force_unit=True,
        # fuses <|speak|> into the main SFEED right before ssnap("pre_speak"), and bans both <|listen|> and <|speak|>.
        bridge_a = MockPolyDuplexBridge([{"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]}], tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_a
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)
        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({"type": "response.create"})
            evs = self._recv_until(cli, "response.done")
            self.assertEqual(evs[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs if e["type"] == "response.audio_transcript.done"), "Hello")
            snap_idx = next(i for i, (n, a) in enumerate(bridge_a.calls) if n == "SSNAP" and a["tag"] == "pre_speak")
            self.assertEqual(bridge_a.calls[snap_idx - 1][0], "SFEED")
            self.assertEqual(bridge_a.calls[snap_idx - 1][1]["ids"][-2:], [T["<ai_spoken_slot>"], T["<|speak|>"]])
            self.assertTrue(bridge_a.calls[snap_idx - 1][1]["want_logits"])
            self.assertEqual(bridge_a.calls[snap_idx + 1][0], "SGEN")
            self.assertFalse(any(sf["ids"] == [T["<|speak|>"]] for sf in bridge_a.sfeeds))
            sgen0 = [arg for name, arg in bridge_a.calls if name == "SGEN"][0]
            self.assertIn(T["<|listen|>"], sgen0["ban"])
            self.assertIn(T["<|speak|>"], sgen0["ban"])
        finally:
            cli.close()
        self._wait_duplex_idle()

        # Case B: tools enabled (force_speak=False) + model emits <|listen|> + <|no_action|> -> empty response.done, no prefill!
        bridge_b = MockPolyDuplexBridge(
            [{"tokens": [(T["<|listen|>"], 0)]}, {"tokens": [(T["<|no_action|>"], None)]}],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_b
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)
        cli2 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli2.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli2.recv_json()["type"], "session.created")
            cli2.send_json({"type": "session.update", "session": {"tools": [{"type": "function", "name": "ping", "parameters": {"type": "object"}}]}})
            self.assertEqual(cli2.recv_json()["type"], "session.updated")
            cli2.send_json({"type": "response.create", "response": {"instructions": "stay quiet"}})
            evs2 = self._recv_until(cli2, "response.done")
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
            self.assertEqual(evs2[-1]["response"]["output"], [])
            sgen_spoken = [arg for name, arg in bridge_b.calls if name == "SGEN" and arg["hidden"]][0]
            self.assertNotIn(T["<|listen|>"], sgen_spoken["ban"])
            self.assertNotIn(T["<|speak|>"], sgen_spoken["ban"])
            self.assertFalse(any(sf["ids"] == [T["<|speak|>"]] for sf in bridge_b.sfeeds))
        finally:
            cli2.close()
        self._wait_duplex_idle()

        # Case C: explicit text-only conversation.item.create (no tools, no response.create) also prefills [<|speak|>]
        bridge_c = MockPolyDuplexBridge([{"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]}], tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_c
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)
        cli3 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli3.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli3.recv_json()["type"], "session.created")
            cli3.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            })
            evs3 = self._recv_until(cli3, "response.done")
            self.assertEqual(evs3[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs3 if e["type"] == "response.audio_transcript.done"), "Hello")
            snap_idx_c = next(i for i, (n, a) in enumerate(bridge_c.calls) if n == "SSNAP" and a["tag"] == "pre_speak")
            self.assertEqual(bridge_c.calls[snap_idx_c - 1][0], "SFEED")
            self.assertEqual(bridge_c.calls[snap_idx_c - 1][1]["ids"][-2:], [T["<ai_spoken_slot>"], T["<|speak|>"]])
            self.assertEqual(bridge_c.calls[snap_idx_c + 1][0], "SGEN")
            self.assertFalse(any(sf["ids"] == [T["<|speak|>"]] for sf in bridge_c.sfeeds))
            sgen_c = [arg for name, arg in bridge_c.calls if name == "SGEN"][0]
            self.assertIn(T["<|listen|>"], sgen_c["ban"])
            self.assertIn(T["<|speak|>"], sgen_c["ban"])
        finally:
            cli3.close()
        self._wait_duplex_idle()

    def test_server_vad_speech_stopped_auto_commit_flushes_and_emits_committed(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        bridge = MockPolyDuplexBridge([{"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]}], tok=self.tok)
        omni = MockOmniSidecar(has_audio=True, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({
                "type": "session.update",
                "session": {"turn_detection": {"type": "server_vad", "prefix_padding_ms": 0}},
            })
            self.assertEqual(cli.recv_json()["type"], "session.updated")
            # 0.25 s loud speech + 2 extra samples (6002 samples -> 4000 resampled + 2 carry samples)
            speech_24k = _pcm16_sine(24000, 0.25, amp=12000) + struct.pack("<2h", 1000, 1000)
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(speech_24k).decode("ascii")})
            started = cli.recv_json()
            self.assertEqual(started["type"], "input_audio_buffer.speech_started")

            # 0.5 s silence -> speech_stopped + automatic input_audio_buffer.committed + response.done (no manual commit!)
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.5)).decode("ascii")})
            evs = self._recv_until(cli, "response.done")
            types = [e["type"] for e in evs]
            self.assertIn("input_audio_buffer.speech_stopped", types)
            self.assertIn("input_audio_buffer.committed", types)
            self.assertLess(types.index("input_audio_buffer.speech_stopped"), types.index("input_audio_buffer.committed"))
            committed = next(e for e in evs if e["type"] == "input_audio_buffer.committed")
            self.assertEqual(committed["item_id"], started["item_id"])
            self.assertEqual(evs[-1]["response"]["status"], "completed")
            self.assertEqual(len(omni.audio_calls), 1)
            # 4000 (speech) + 8000 (silence) + 2 (flushed resampler carry) = 12002 samples * 4 bytes/f32
            self.assertEqual(omni.audio_calls[0]["nbytes"], 12002 * 4)
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_post_start_session_update_tools_rejected_and_instructions_deferred(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
            {"tokens": [(T["<|speak|>"], 0), (W[" world"], 1), (T["<|turn_eos|>"], 2)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            # Trigger lazy runner start via first turn
            cli.send_json({"type": "response.create", "response": {"instructions": "first"}})
            evs1 = self._recv_until(cli, "response.done")
            self.assertEqual(evs1[-1]["response"]["status"], "completed")
            # Wait for the runner thread's trailing unit-close SFEED ([</ai_spoken_slot>, </unit>]),
            # which runs after turn.eos -> response.done is emitted inside sgen.
            deadline = time.monotonic() + 2.0
            while (
                not any(f["ids"] and f["ids"][-1] == T["</unit>"] for f in list(bridge.sfeeds))
                and time.monotonic() < deadline
            ):
                time.sleep(0.005)
            self.assertTrue(any(f["ids"] and f["ids"][-1] == T["</unit>"] for f in list(bridge.sfeeds)))
            feeds_after_turn1 = len(bridge.sfeeds)

            # 1. Changing tools after runner started -> explicit tools_update_unsupported error, no session.updated
            cli.send_json({"type": "session.update", "session": {"tools": [{"type": "function", "name": "late_tool", "parameters": {"type": "object"}}]}})
            err_ev = cli.recv_json()
            self.assertEqual(err_ev["type"], "error")
            self.assertEqual(err_ev["error"]["code"], "tools_update_unsupported")

            # 2. Identical tools list (empty -> empty) is allowed as a no-op
            cli.send_json({"type": "session.update", "session": {"tools": []}})
            self.assertEqual(cli.recv_json()["type"], "session.updated")

            # 3. Updating instructions post-start MUST NOT trigger an unsolicited unit
            cli.send_json({"type": "session.update", "session": {"instructions": "Use pirate style."}})
            upd = cli.recv_json()
            self.assertEqual(upd["type"], "session.updated")
            self.assertEqual(upd["session"]["instructions"], "Use pirate style.")
            time.sleep(0.15)
            self.assertEqual(len(bridge.sfeeds), feeds_after_turn1)

            # 4. Next actual user turn flushes deferred instructions cleanly into that unit's SFEED
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 0.35, amp=10000)).decode("ascii")})
            self.assertEqual(cli.recv_json()["type"], "input_audio_buffer.speech_started")
            cli.send_json({"type": "input_audio_buffer.commit"})
            evs2 = self._recv_until(cli, "response.done")
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
            turn2_text = "\n".join(self.tok.decode(f["ids"]) for f in list(bridge.sfeeds)[feeds_after_turn1:])
            self.assertIn("Use pirate style.", turn2_text)
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_idle_response_cancel_error_and_pending_barge_acks_counter(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3)], "wait_cancel_at": 2},
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")

            # Idle response.cancel before any response -> response_cancel_not_active, zero bridge STOP calls
            cli.send_json({"type": "response.cancel"})
            err = cli.recv_json()
            self.assertEqual(err["type"], "error")
            self.assertEqual(err["error"]["code"], "response_cancel_not_active")
            self.assertEqual(bridge.stop_calls, 0)

            # Start response, cancel mid-flight, then immediately send another idle cancel -> second returns not_active
            cli.send_json({"type": "response.create", "response": {"instructions": "count"}})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "response.audio_transcript.delta":
                    break
            cli.send_json({"type": "response.cancel"})
            cancel_evs = self._recv_until(cli, "response.done")
            self.assertEqual(cancel_evs[-1]["response"]["status"], "cancelled")
            cli.send_json({"type": "response.cancel"})
            err2 = cli.recv_json()
            self.assertEqual(err2["type"], "error")
            self.assertEqual(err2["error"]["code"], "response_cancel_not_active")

            # Wait for barge_in.ack, then next response completes cleanly
            deadline = time.monotonic() + 2.0
            while not bridge.restored_positions and time.monotonic() < deadline:
                time.sleep(0.01)
            cli.send_json({"type": "response.create", "response": {"instructions": "hi"}})
            evs_ok = self._recv_until(cli, "response.done")
            self.assertEqual(evs_ok[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_ok if e["type"] == "response.audio_transcript.done"), "Hello")
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_text_initial_session_accepts_later_audio_image_and_16k_carry_reset(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
            {"tokens": [(T["<|speak|>"], 0), (W["I see a bright image."], 1), (T["<|turn_eos|>"], 2)]},
            {"tokens": [(T["<|speak|>"], 0), (W[" world"], 1), (T["<|turn_eos|>"], 2)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        seen_jpgs: list[bytes] = []
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni
        self.svc._duplex_vision_encoder = lambda jb: (seen_jpgs.append(jb) or (_make_sve1_bytes([(64, 8, 8)], n_embd=8), 64))

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            # Start with text-only modality
            cli.send_json({"type": "session.update", "session": {"modalities": ["text"], "turn_detection": None}})
            self.assertEqual(cli.recv_json()["type"], "session.updated")
            cli.send_json({"type": "response.create", "response": {"instructions": "text turn"}})
            evs1 = self._recv_until(cli, "response.done")
            self.assertEqual(evs1[-1]["response"]["status"], "completed")

            # Later switch to audio + pcm16_16k and send image + odd-byte 16k chunk + commit
            cli.send_json({"type": "session.update", "session": {"modalities": ["text", "audio"], "input_audio_format": "pcm16_16k"}})
            self.assertEqual(cli.recv_json()["type"], "session.updated")
            jpg = b"\xff\xd8LATE_IMG\xff\xd9"
            cli.send_json({"type": "input_image_buffer.append", "image": base64.b64encode(jpg).decode("ascii")})
            # 100 samples + 1 trailing odd byte -> odd byte must be discarded on commit!
            odd_pcm = struct.pack("<100h", *([2000] * 100)) + b"\x7f"
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(odd_pcm).decode("ascii")})
            cli.send_json({"type": "input_audio_buffer.commit"})
            evs2 = self._recv_until(cli, "response.done")
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
            self.assertEqual(seen_jpgs, [jpg])
            self.assertEqual(omni.audio_calls[0]["nbytes"], 100 * 4)

            # Next turn with aligned 50-sample 16k chunk must NOT be shifted by leftover odd byte!
            even_pcm = struct.pack("<50h", *([3000] * 50))
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(even_pcm).decode("ascii")})
            cli.send_json({"type": "input_audio_buffer.commit"})
            evs3 = self._recv_until(cli, "response.done")
            self.assertEqual(evs3[-1]["response"]["status"], "completed")
            self.assertEqual(omni.audio_calls[1]["nbytes"], 50 * 4)
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_multi_unit_audio_commit_and_response_create_no_premature_empty_done(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        class _SlowFirstAudioOmni(MockOmniSidecar):
            def audio_encode(self, pcm_f32: bytes, *, reset: bool = False):
                if len(self.audio_calls) == 0:
                    time.sleep(0.04)
                return super().audio_encode(pcm_f32, reset=reset)

        script = [
            {"tokens": [(T["<|listen|>"], 0)]},
            {"tokens": [(T["<|speak|>"], 0), (W["Done."], 1), (T["<|turn_eos|>"], 2)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = _SlowFirstAudioOmni(has_audio=True, has_tts=False, has_t2w=False)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({"type": "session.update", "session": {"turn_detection": None}})
            self.assertEqual(cli.recv_json()["type"], "session.updated")

            # Push 2.0 s @ 24 kHz (= 32,000 samples @ 16 kHz = 2 full 1.0 s units), commit, and explicitly call response.create.
            cli.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 2.0, amp=10000)).decode("ascii")})
            cli.send_json({"type": "input_audio_buffer.commit"})
            cli.send_json({"type": "response.create"})

            evs = self._recv_until(cli, "response.done")
            types = [e["type"] for e in evs]
            self.assertEqual(types.count("response.done"), 1)
            self.assertEqual(evs[-1]["response"]["status"], "completed")
            self.assertEqual(len(evs[-1]["response"]["output"]), 1)
            self.assertEqual(next(e["transcript"] for e in evs if e["type"] == "response.audio_transcript.done"), "Done.")
            self.assertEqual(len(omni.audio_calls), 2)
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_turn_eos_filler_plus_tool_call_defer_finalize_and_unconditional_stale_drop(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        xml_tok = W["<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>"]

        class _SlowT2wOmni(MockOmniSidecar):
            def t2w_step(self, codes, *, final: bool = False, flush: bool = True, reset: bool = False):
                time.sleep(0.06)
                return super().t2w_step(codes, final=final, flush=flush, reset=reset)

        script = [
            # Unit 0 spoken filler ends with <|turn_eos|> (NOT <|chunk_eos|>) while non-spoken emits <tool_call>.
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
            {"tokens": [(T["<tool_call>"], None), (xml_tok, None), (T["</tool_call>"], None)]},
            # Unit 1 follow-up answer after function_call_output
            {"tokens": [(T["<|speak|>"], 0), (W["It is 22C and sunny in Tokyo."], 1), (T["<|turn_eos|>"], 2)]},
            {"tokens": [(T["<|no_action|>"], None)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = _SlowT2wOmni(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({
                "type": "session.update",
                "session": {"tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]},
            })
            self.assertEqual(cli.recv_json()["type"], "session.updated")
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
            })
            cli.send_json({"type": "response.create"})

            evs = self._recv_until(cli, "response.done")
            types = [e["type"] for e in evs]
            self.assertEqual(types.count("response.done"), 1)
            self.assertIn("response.audio.delta", types)
            self.assertIn("response.audio.done", types)
            self.assertIn("response.audio_transcript.done", types)
            self.assertIn("response.function_call_arguments.done", types)
            self.assertLess(types.index("response.audio.done"), types.index("response.function_call_arguments.done"))
            self.assertEqual([o["type"] for o in evs[-1]["response"]["output"]], ["message", "function_call"])
            self.assertEqual(next(e["transcript"] for e in evs if e["type"] == "response.audio_transcript.done"), "Hello")
            call_id = next(e["call_id"] for e in evs if e["type"] == "response.function_call_arguments.done")

            # Clean Resp 2 after function_call_output
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": '{"temp_c": 22}'},
            })
            cli.send_json({"type": "response.create"})
            evs2 = self._recv_until(cli, "response.done")
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs2 if e["type"] == "response.audio_transcript.done"), "It is 22C and sunny in Tokyo.")
            self.assertTrue(any(e["type"] == "response.audio.delta" for e in evs2))
            self.assertTrue(any(e["type"] == "response.audio.done" for e in evs2))
        finally:
            cli.close()
        self._wait_duplex_idle()

        # Direct unit check: stale 0x11 / tts.audio / acoustic_turn_done with unit_idx <= _last_finalized_unit_index
        # must be dropped UNCONDITIONALLY even when a new active self._resp is already in progress.
        from serve.server_parts.duplex_bridges import BIN_TAG_AUDIO_OUT
        from serve.server_parts.duplex_openai_rt import OpenAIRealtimeAdapter

        emitted: list[dict] = []
        fake_ws = SimpleNamespace(closed=False, send_json=emitted.append, close=lambda *_a: None)
        adapter = OpenAIRealtimeAdapter(fake_ws, self.svc)
        adapter._runner_caps["has_tts"] = True
        adapter._runner_caps["has_t2w"] = True
        adapter._last_finalized_unit_index = 2
        with adapter._state_lock:
            active_resp = adapter._ensure_message_part_locked()
            active_resp.turn_eos_seen = True
        emitted.clear()

        adapter._on_runner_json({"type": "tts.audio", "unit_index": 2, "seq": 7, "eos": True})
        adapter._on_runner_binary(struct.pack("<BII", BIN_TAG_AUDIO_OUT, 2, 7) + b"\x01\x02" * 40)
        adapter._on_acoustic_turn_done(2, True)
        self.assertEqual(emitted, [])
        self.assertIs(adapter._resp, active_resp)
        self.assertFalse(active_resp.audio_done)
        self.assertFalse(active_resp.audio_emitted)

    def test_chunk_eos_filler_plus_tool_call_clears_is_speaking_when_not_fc_duplex(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        xml_tok = W["<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>"]
        script = [
            # Unit 0: <|chunk_eos|> filler + <tool_call> (with fc_duplex=False)
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|chunk_eos|>"], 2)]},
            {"tokens": [(T["<tool_call>"], None), (xml_tok, None), (T["</tool_call>"], None)]},
            # Unit 1: must ONLY run after input.tool_result arrives (never via unsolicited continuation timer!)
            {"tokens": [(T["<|speak|>"], 0), (W["Done."], 1), (T["<|turn_eos|>"], 2)]},
            {"tokens": [(T["<|no_action|>"], None)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime")[0], 101)
            cli.send_json({
                "type": "session.start",
                "input_mode": "text",
                "fc_duplex": False,
                "unit_interval_ms": 60,
                "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
            })
            self.assertEqual(cli.recv_json()["type"], "session.ready")
            cli.send_json({"type": "input.text", "text": "weather?"})
            evs0 = self._recv_until(cli, "unit.state")
            self.assertTrue(any(e["type"] == "tool.call" and e["name"] == "get_weather" for e in evs0))
            sgen_after_u0 = sum(1 for name, _ in bridge.calls if name == "SGEN")
            self.assertEqual(sgen_after_u0, 2)

            # Wait > 3x unit_interval_ms while slow tool handler executes: ZERO unsolicited continuation units!
            time.sleep(0.22)
            self.assertEqual(sum(1 for name, _ in bridge.calls if name == "SGEN"), sgen_after_u0)

            # Providing input.tool_result resumes cleanly on Unit 1.
            cli.send_json({"type": "input.tool_result", "content": '{"temp_c": 22}'})
            evs1 = self._recv_until(cli, "unit.state")
            self.assertTrue(any(e["type"] == "text.delta" and e["text"] == "Done." for e in evs1))
            cli.send_json({"type": "session.close"})
            self._recv_until(cli, "session.closed")
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_server_vad_idle_gating_pre_roll_commit_clear_and_manual_mode(self):
        from serve.server_parts.duplex_bridges import BIN_TAG_AUDIO_PCM16
        from serve.server_parts.duplex_openai_rt import OpenAIRealtimeAdapter

        class _RecordingVws:
            closed = False

            def __init__(self) -> None:
                self.events: list[tuple[str, object]] = []

            def enqueue_binary(self, data: bytes) -> None:
                self.events.append(("bin", bytes(data)))

            def enqueue_json(self, obj: dict) -> None:
                self.events.append(("json", dict(obj)))

            def audio_chunks(self) -> list[bytes]:
                return [val[1:] for kind, val in self.events if kind == "bin" and val[:1] == bytes([BIN_TAG_AUDIO_PCM16])]

        emitted: list[dict] = []
        fake_ws = SimpleNamespace(closed=False, send_json=emitted.append, close=lambda *_a: None)
        adapter = OpenAIRealtimeAdapter(fake_ws, self.svc)
        vws = _RecordingVws()
        adapter._vws = vws
        adapter._runner_started = True
        adapter._session["input_audio_format"] = "pcm16_16k"

        sil_100 = _pcm16_silence(16000, 0.1)
        loud_a = _pcm16_sine(16000, 0.1, amp=12000, freq_hz=330.0)
        loud_b = _pcm16_sine(16000, 0.1, amp=12000, freq_hz=440.0)
        loud_c = _pcm16_sine(16000, 0.1, amp=12000, freq_hz=550.0)
        b64 = lambda b: base64.b64encode(b).decode("ascii")

        # 1. Idle silence frames are buffered in pre-roll and NOT forwarded to _vws.
        adapter._handle_input_audio_append({"audio": b64(sil_100)})
        adapter._handle_input_audio_append({"audio": b64(sil_100)})
        self.assertEqual(vws.audio_chunks(), [])

        # 2. First two 100 ms loud frames stay below 300 ms onset hold (nothing forwarded yet).
        adapter._handle_input_audio_append({"audio": b64(loud_a)})
        adapter._handle_input_audio_append({"audio": b64(loud_b)})
        self.assertEqual(vws.audio_chunks(), [])

        # 3. 3rd 100 ms loud frame triggers speech_started and flushes pre-roll [sil, loud_a, loud_b] then loud_c in order.
        adapter._handle_input_audio_append({"audio": b64(loud_c)})
        self.assertTrue(any(e["type"] == "input_audio_buffer.speech_started" for e in emitted))
        self.assertEqual(vws.audio_chunks(), [sil_100, loud_a, loud_b, loud_c])
        self.assertEqual(adapter._vad_pre_roll_bytes, 0)

        # 4. After speech_stopped returns to idle, subsequent silence frames are gated again.
        for _ in range(5):
            adapter._handle_input_audio_append({"audio": b64(sil_100)})
        self.assertTrue(any(e["type"] == "input_audio_buffer.speech_stopped" for e in emitted))
        count_after_stop = len(vws.audio_chunks())
        with adapter._state_lock:
            adapter._turn_unit_pending_for = None
        adapter._handle_input_audio_append({"audio": b64(sil_100)})
        self.assertEqual(len(vws.audio_chunks()), count_after_stop)

        # 5. input_audio_buffer.clear clears buffered pre-roll.
        adapter._handle_input_audio_append({"audio": b64(loud_a)})
        self.assertGreater(adapter._vad_pre_roll_bytes, 0)
        adapter._handle_input_audio_clear()
        self.assertEqual(adapter._vad_pre_roll_bytes, 0)
        vws.events.clear()
        adapter._handle_input_audio_commit()
        self.assertEqual(vws.audio_chunks(), [])

        # 6. Short utterance (< prefix_padding_ms) + input_audio_buffer.commit flushes buffered pre-roll before unit.commit.
        with adapter._state_lock:
            adapter._turn_unit_pending_for = None
        vws.events.clear()
        adapter._handle_input_audio_append({"audio": b64(loud_a)})
        self.assertEqual(vws.audio_chunks(), [])
        adapter._handle_input_audio_commit()
        self.assertEqual(vws.audio_chunks(), [loud_a])
        self.assertEqual(vws.events[0][0], "bin")
        self.assertEqual(vws.events[1], ("json", {"type": "unit.commit"}))

        # 7. Active response barge-in ignores moderate echo and preserves strong >= 400 ms interrupting utterance after control.barge_in.
        with adapter._state_lock:
            adapter._turn_unit_pending_for = None
            adapter._ensure_message_part_locked()
        emitted.clear()
        vws.events.clear()
        mod_100 = _pcm16_sine(16000, 0.1, amp=1800)
        for _ in range(5):
            adapter._handle_input_audio_append({"audio": b64(mod_100)})
        self.assertFalse(any(e["type"] == "input_audio_buffer.speech_started" for e in emitted))
        self.assertIsNotNone(adapter._resp)
        for _ in range(3):
            adapter._handle_input_audio_append({"audio": b64(loud_a)})
        self.assertFalse(any(e["type"] == "input_audio_buffer.speech_started" for e in emitted))
        vws.events.clear()
        adapter._handle_input_audio_append({"audio": b64(loud_b)})
        self.assertTrue(any(e["type"] == "input_audio_buffer.speech_started" for e in emitted))
        self.assertEqual(vws.events[0], ("json", {"type": "control.barge_in", "played_ms": 0.0}))
        self.assertEqual(vws.events[1], ("bin", bytes([BIN_TAG_AUDIO_PCM16]) + loud_b))

        # 8. session.update(turn_detection=None) clears pre-roll and restores immediate manual forwarding.
        adapter._push_vad_pre_roll(sil_100)
        self.assertGreater(adapter._vad_pre_roll_bytes, 0)
        adapter._handle_session_update({"session": {"turn_detection": None}})
        self.assertEqual(adapter._vad_pre_roll_bytes, 0)
        with adapter._state_lock:
            adapter._resp = None
            adapter._turn_unit_pending_for = None
        vws.events.clear()
        adapter._handle_input_audio_append({"audio": b64(sil_100)})
        self.assertEqual(vws.audio_chunks(), [sil_100])

    def test_tdm_worker_loop_anchors_pacing_to_unit_start(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        sgen_times: list[float] = []

        class _TimedBridge(MockPolyDuplexBridge):
            def sgen(self, max_new, *, stop, ban, hidden, on_token, cancel):
                sgen_times.append(time.monotonic())
                if len(sgen_times) == 1:
                    time.sleep(0.15)
                return super().sgen(max_new, stop=stop, ban=ban, hidden=hidden, on_token=on_token, cancel=cancel)

        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (T["<|chunk_eos|>"], 2)]},
            {"tokens": [(W[" two"], 0), (T["<|turn_eos|>"], 1)]},
        ]
        bridge = _TimedBridge(script, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime")[0], 101)
            cli.send_json({"type": "session.start", "input_mode": "text", "unit_interval_ms": 200})
            self.assertEqual(cli.recv_json()["type"], "session.ready")
            cli.send_json({"type": "input.text", "text": "go"})
            self._recv_until(cli, "unit.state")
            self._recv_until(cli, "unit.state")
            cli.send_json({"type": "session.close"})
            self._recv_until(cli, "session.closed")
        finally:
            cli.close()
        self._wait_duplex_idle()

        self.assertGreaterEqual(len(sgen_times), 2)
        gap_s = sgen_times[1] - sgen_times[0]
        # Anchored to unit start (200 ms interval, 150 ms Unit 0): gap should be ~0.20s, not ~0.35s.
        self.assertGreaterEqual(gap_s, 0.17)
        self.assertLess(gap_s, 0.30)

    def test_realtime_completes_cleanly_when_speaking_ends_with_listen(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["Done."], 1), (T["<|chunk_eos|>"], 2)]},
            {"tokens": [(T["<|listen|>"], 0)]},
            {"tokens": [(T["<|listen|>"], 0)]},  # must never be reached
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({
                "type": "session.update",
                "session": {"modalities": ["text", "audio"], "turn_detection": None},
            })
            self._recv_until(cli, "session.updated")
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]},
            })
            self._recv_until(cli, "conversation.item.created")
            cli.send_json({"type": "response.create"})

            evs = self._recv_until(cli, "response.done", timeout=5.0)
            types = [e["type"] for e in evs]
            self.assertIn("response.audio.delta", types)
            self.assertIn("response.audio.done", types)
            self.assertIn("response.audio_transcript.done", types)
            done_ev = [e for e in evs if e["type"] == "response.done"]
            self.assertEqual(len(done_ev), 1)
            self.assertEqual(done_ev[0]["response"]["status"], "completed")
            transcript_ev = next(e for e in evs if e["type"] == "response.audio_transcript.done")
            self.assertEqual(transcript_ev["transcript"], "Done.")

            # Ensure no duplicate response.done arrives and the engine stops spinning past a full 1 s pacing interval.
            extra: list[dict] = []
            try:
                while True:
                    extra.append(cli.recv_json(timeout=1.15))
            except (TimeoutError, OSError):
                pass
            self.assertEqual([e for e in extra if e.get("type") == "response.done"], [])
            self.assertEqual(len([c for c in bridge.calls if c[0] == "SGEN"]), 2)
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_realtime_listen_after_chunk_eos_with_non_spoken_tool_call(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        xml_call = "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>"
        tool_def = {
            "type": "function",
            "name": "get_weather",
            "description": "Get city weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }

        for modalities, has_t2w, delay_ns_s in (
            (["text"], False, 0.0),
            (["text", "audio"], True, 0.15),
        ):
            with self.subTest(modalities=modalities, has_t2w=has_t2w):
                script = [
                    {"tokens": [(T["<|speak|>"], 0), (W["Done."], 1), (T["<|chunk_eos|>"], 2)]},
                    {"tokens": [(T["<|no_action|>"], 0)]},
                    {"tokens": [(T["<|listen|>"], 0)]},
                    {"tokens": [(T["<tool_call>"], 0), (W[xml_call], 1), (T["</tool_call>"], 2), (T["<|non_spoken_eos|>"], 3)]},
                    {"tokens": [(T["<|listen|>"], 0)]},  # must never be reached
                ]

                class _DelayedNsBridge(MockPolyDuplexBridge):
                    def sgen(self, max_new, *, stop=(), ban=(), hidden=False, on_token=None, cancel=None, **kw):
                        if delay_ns_s > 0.0 and self._sgen_idx == 3:
                            time.sleep(delay_ns_s)
                        return super().sgen(max_new, stop=stop, ban=ban, hidden=hidden, on_token=on_token, cancel=cancel, **kw)

                bridge = _DelayedNsBridge(script, tok=self.tok)
                omni = MockOmniSidecar(has_audio=False, has_tts=has_t2w, has_t2w=has_t2w)
                self.svc._duplex_bridge_factory = lambda _s, b=bridge: b
                self.svc._duplex_omni_factory = lambda _s, o=omni: o

                cli = _RawWsClient("127.0.0.1", self.port)
                try:
                    self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
                    self.assertEqual(cli.recv_json()["type"], "session.created")
                    cli.send_json({
                        "type": "session.update",
                        "session": {"modalities": modalities, "turn_detection": None, "tools": [tool_def]},
                    })
                    self._recv_until(cli, "session.updated")
                    cli.send_json({
                        "type": "conversation.item.create",
                        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
                    })
                    self._recv_until(cli, "conversation.item.created")
                    cli.send_json({"type": "response.create"})

                    evs = self._recv_until(cli, "response.done", timeout=5.0)
                    ev_types = [e["type"] for e in evs]
                    if has_t2w:
                        self.assertIn("response.audio.done", ev_types)
                        self.assertIn("response.audio_transcript.done", ev_types)
                    else:
                        self.assertIn("response.text.done", ev_types)
                    fc_done = [e for e in evs if e["type"] == "response.function_call_arguments.done"]
                    self.assertEqual(len(fc_done), 1)
                    self.assertEqual(fc_done[0]["name"], "get_weather")
                    self.assertEqual(json.loads(fc_done[0]["arguments"]), {"city": "Tokyo"})

                    done_evs = [e for e in evs if e["type"] == "response.done"]
                    self.assertEqual(len(done_evs), 1)
                    self.assertEqual(done_evs[0]["response"]["status"], "completed")
                    output_types = [item["type"] for item in done_evs[0]["response"]["output"]]
                    self.assertEqual(output_types, ["message", "function_call"])

                    # Confirm no duplicate response.done and no extra engine spin.
                    extra: list[dict] = []
                    try:
                        while True:
                            extra.append(cli.recv_json(timeout=1.15))
                    except (TimeoutError, OSError):
                        pass
                    self.assertEqual([e for e in extra if e.get("type") == "response.done"], [])
                    self.assertEqual(len([c for c in bridge.calls if c[0] == "SGEN"]), 4)
                finally:
                    cli.close()
                self._wait_duplex_idle()

    def test_delayed_response_create_after_auto_completed_item_no_spurious_done(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [
            # Turn 1 (auto-started by conversation.item.create): speaks then ends with <|listen|>
            {"tokens": [(T["<|speak|>"], 0), (W["Done."], 1), (T["<|chunk_eos|>"], 2)]},
            {"tokens": [(T["<|listen|>"], 0)]},
            # Turn 2 (second standalone bare response.create after Turn 1 paired)
            {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
            # Turn 3 (auto-started by conversation.item.create, followed by image + bare response.create)
            {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
            {"tokens": [(W["I see a bright image."], 0), (T["<|turn_eos|>"], 1)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        seen_jpgs: list[bytes] = []
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni
        self.svc._duplex_vision_encoder = lambda jb: (
            seen_jpgs.append(jb) or (_make_sve1_bytes([(64, 8, 8)], n_embd=8), 64)
        )

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli.recv_json()["type"], "session.created")
            cli.send_json({
                "type": "session.update",
                "session": {"modalities": ["text", "audio"], "turn_detection": None},
            })
            self._recv_until(cli, "session.updated")

            # 1. Send conversation.item.create and wait until Resp 1 has ALREADY completed
            #    before sending the client's paired bare response.create (slow-client / Windows race).
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]},
            })
            evs1 = self._recv_until(cli, "response.done", timeout=5.0)
            self.assertEqual(evs1[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs1 if e["type"] == "response.audio_transcript.done"), "Done.")

            # Delayed paired bare response.create must be absorbed with zero extra unit or empty response.done.
            cli.send_json({"type": "response.create"})
            cli.send_json({"type": "session.update", "session": {"temperature": 0.7}})
            upd_evs = self._recv_until(cli, "session.updated", timeout=3.0)
            self.assertEqual([e for e in upd_evs if e.get("type") == "response.done"], [])
            self.assertEqual(len([c for c in bridge.calls if c[0] == "SGEN"]), 2)

            # 2. A subsequent standalone bare response.create must still trigger a new response normally.
            cli.send_json({"type": "response.create"})
            evs2 = self._recv_until(cli, "response.done", timeout=5.0)
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs2 if e["type"] == "response.audio_transcript.done"), "Hello")
            self.assertEqual(len([c for c in bridge.calls if c[0] == "SGEN"]), 3)

            # 3. Auto-completed item followed by new image + bare response.create must not swallow the image turn.
            cli.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "next"}]},
            })
            evs3 = self._recv_until(cli, "response.done", timeout=5.0)
            self.assertEqual(evs3[-1]["response"]["status"], "completed")
            jpg = b"\xff\xd8DELAYED_RC_IMG\xff\xd9"
            cli.send_json({"type": "input_image_buffer.append", "image": base64.b64encode(jpg).decode("ascii")})
            cli.send_json({"type": "response.create"})
            evs4 = self._recv_until(cli, "response.done", timeout=5.0)
            self.assertEqual(evs4[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs4 if e["type"] == "response.audio_transcript.done"), "I see a bright image.")
            self.assertEqual(seen_jpgs, [jpg])
            self.assertEqual(len([c for c in bridge.calls if c[0] == "SGEN"]), 5)
        finally:
            cli.close()
        self._wait_duplex_idle()

        # 4. session.update after auto-completed item clears unpaired auto-response so bare response.create runs.
        bridge_su = MockPolyDuplexBridge(
            [
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_su
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)
        self.svc._duplex_vision_encoder = None
        cli_su = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_su.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_su.recv_json()["type"], "session.created")
            cli_su.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "one"}]},
            })
            self._recv_until(cli_su, "response.done", timeout=5.0)
            cli_su.send_json({"type": "session.update", "session": {"temperature": 0.5}})
            self._recv_until(cli_su, "session.updated", timeout=3.0)
            cli_su.send_json({"type": "response.create"})
            evs_su = self._recv_until(cli_su, "response.done", timeout=5.0)
            self.assertEqual(evs_su[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_su if e["type"] == "response.audio_transcript.done"), "Hello")
            self.assertEqual(len([c for c in bridge_su.calls if c[0] == "SGEN"]), 2)
        finally:
            cli_su.close()
        self._wait_duplex_idle()

    def test_turn_pending_safety_vad_residual_clear_dedup_and_immediate_turn2(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        # A. server_vad idle gating after Turn 1 with residual sub-unit silence in _audio_buf -> 0 unsolicited units.
        class _SlowTurn1Bridge(MockPolyDuplexBridge):
            def sgen(self, max_new, *, stop=(), ban=(), hidden=False, on_token=None, cancel=None, **kw):
                idx = self._sgen_idx
                def _wrap_tok(st):
                    if on_token is not None:
                        on_token(st)
                    if idx == 0 and st.token_id == W["Hello"]:
                        time.sleep(0.08)
                return super().sgen(max_new, stop=stop, ban=ban, hidden=hidden, on_token=_wrap_tok, cancel=cancel, **kw)

        bridge_vad = _SlowTurn1Bridge(
            [
                {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
                {"tokens": [(T["<|listen|>"], 0)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_vad
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        self.svc._duplex_vision_encoder = None
        cli_a = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_a.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_a.recv_json()["type"], "session.created")
            cli_a.send_json({
                "type": "session.update",
                "session": {"turn_detection": {"type": "server_vad", "prefix_padding_ms": 0, "silence_duration_ms": 200}},
            })
            self._recv_until(cli_a, "session.updated")
            cli_a.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 0.25, amp=12000)).decode("ascii")})
            self._recv_until(cli_a, "input_audio_buffer.speech_started")
            cli_a.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.25)).decode("ascii")})
            self._recv_until(cli_a, "response.audio_transcript.delta")
            # Deposit 0.25s residual silence while Turn 1 is active (forwarded to _audio_buf, < 1.0s unit).
            cli_a.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.25)).decode("ascii")})
            evs_a = self._recv_until(cli_a, "response.done", timeout=5.0)
            self.assertEqual(evs_a[-1]["response"]["status"], "completed")
            # Now idle with residual audio in _audio_buf: 1.5s of idle silence must stay gated in pre-roll (0 extra SGEN).
            sil_b64 = base64.b64encode(_pcm16_silence(24000, 0.25)).decode("ascii")
            for _ in range(6):
                cli_a.send_json({"type": "input_audio_buffer.append", "audio": sil_b64})
            cli_a.send_json({"type": "session.update", "session": {"temperature": 0.6}})
            self._recv_until(cli_a, "session.updated", timeout=3.0)
            time.sleep(0.12)
            self.assertEqual(len([c for c in bridge_vad.calls if c[0] == "SGEN"]), 1)
        finally:
            cli_a.close()
        self._wait_duplex_idle()

        # B. Residual audio + input_audio_buffer.clear -> next bare response.create succeeds (no hang).
        bridge_clr = MockPolyDuplexBridge([{"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]}], tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_clr
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        cli_b = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_b.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_b.recv_json()["type"], "session.created")
            cli_b.send_json({"type": "session.update", "session": {"turn_detection": None}})
            self._recv_until(cli_b, "session.updated")
            cli_b.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.25)).decode("ascii")})
            cli_b.send_json({"type": "input_audio_buffer.clear"})
            self._recv_until(cli_b, "input_audio_buffer.cleared")
            cli_b.send_json({"type": "input_audio_buffer.commit"})
            self._recv_until(cli_b, "input_audio_buffer.committed")
            cli_b.send_json({"type": "response.create"})
            evs_b = self._recv_until(cli_b, "response.done", timeout=5.0)
            self.assertEqual(evs_b[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_b if e["type"] == "response.audio_transcript.done"), "Hello")
        finally:
            cli_b.close()
        self._wait_duplex_idle()

        # C. Duplicate JPEG frame in "omni" mode -> next bare response.create succeeds (no hang).
        bridge_dup = MockPolyDuplexBridge(
            [
                {"tokens": [(W["I see a bright image."], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_dup
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)
        self.svc._duplex_vision_encoder = lambda _jb: (_make_sve1_bytes([(64, 8, 8)], n_embd=8), 64)
        cli_c = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_c.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_c.recv_json()["type"], "session.created")
            jpg_b64 = base64.b64encode(b"\xff\xd8DUP_FRAME\xff\xd9").decode("ascii")
            cli_c.send_json({"type": "input_image_buffer.append", "image": jpg_b64})
            cli_c.send_json({"type": "response.create"})
            evs_c1 = self._recv_until(cli_c, "response.done", timeout=5.0)
            self.assertEqual(evs_c1[-1]["response"]["status"], "completed")
            # Send identical JPEG (dropped by FrameDedupFilter) followed by bare response.create -> must still run!
            cli_c.send_json({"type": "input_image_buffer.append", "image": jpg_b64})
            cli_c.send_json({"type": "response.create"})
            evs_c2 = self._recv_until(cli_c, "response.done", timeout=5.0)
            self.assertEqual(evs_c2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_c2 if e["type"] == "response.audio_transcript.done"), "Done.")
            self.assertEqual(len([c for c in bridge_dup.calls if c[0] == "SGEN"]), 2)
        finally:
            cli_c.close()
        self._wait_duplex_idle()
        self.svc._duplex_vision_encoder = None

        # D. Immediate Turn 2 bare response.create right after multi-unit response.done (while Unit 1 unit_close sfeed is still running).
        close_ids = [T["</ai_spoken_slot>"], T["</unit>"]]

        class _SlowCloseBridge(MockPolyDuplexBridge):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self._close_count = 0

            def sfeed(self, token_ids, **kw):
                if list(token_ids) == close_ids:
                    self._close_count += 1
                    if self._close_count == 2:  # Unit 1 trailing close after turn.eos
                        time.sleep(0.12)
                return super().sfeed(token_ids, **kw)

        bridge_imm = _SlowCloseBridge(
            [
                {"tokens": [(T["<|speak|>"], 0), (W["Done."], 1), (T["<|chunk_eos|>"], 2)]},
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_imm
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        cli_d = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_d.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_d.recv_json()["type"], "session.created")
            cli_d.send_json({"type": "session.update", "session": {"turn_detection": None}})
            self._recv_until(cli_d, "session.updated")
            cli_d.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            })
            cli_d.send_json({"type": "response.create"})
            evs_d1 = self._recv_until(cli_d, "response.done", timeout=5.0)
            self.assertEqual(evs_d1[-1]["response"]["status"], "completed")
            # Immediately issue Turn 2 bare response.create before Unit 1's slow close sfeed finishes!
            cli_d.send_json({"type": "response.create"})
            evs_d2 = self._recv_until(cli_d, "response.done", timeout=5.0)
            self.assertEqual(evs_d2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_d2 if e["type"] == "response.audio_transcript.done"), "Hello")
            self.assertEqual(len([c for c in bridge_imm.calls if c[0] == "SGEN"]), 3)
        finally:
            cli_d.close()
        self._wait_duplex_idle()

    def test_unpaired_input_pairing_queued_turn2_vad_commit_listen_only_and_barge_in(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        # A. Queued Turn 2 (item.create + bare response.create) while Turn 1 is active -> Turn 3 standalone response.create succeeds.
        class _PauseFirstUnitBridge(MockPolyDuplexBridge):
            def sgen(self, max_new, *, stop=(), ban=(), hidden=False, on_token=None, cancel=None, **kw):
                idx = self._sgen_idx
                def _wrap_tok(st):
                    if on_token is not None:
                        on_token(st)
                    if idx == 0 and st.token_id == W["Hello"]:
                        time.sleep(0.12)
                return super().sgen(max_new, stop=stop, ban=ban, hidden=hidden, on_token=_wrap_tok, cancel=cancel, **kw)

        bridge_q = _PauseFirstUnitBridge(
            [
                {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(W["I see a bright image."], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_q
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)
        self.svc._duplex_vision_encoder = None
        cli_a = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_a.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_a.recv_json()["type"], "session.created")
            cli_a.send_json({"type": "response.create", "response": {"instructions": "first"}})
            self._recv_until(cli_a, "response.audio_transcript.delta")
            # Turn 1 is active: queue Turn 2 item.create + bare response.create.
            cli_a.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "second"}]},
            })
            cli_a.send_json({"type": "response.create"})
            evs_a1 = self._recv_until(cli_a, "response.done", timeout=5.0)
            self.assertEqual(next(e["transcript"] for e in evs_a1 if e["type"] == "response.audio_transcript.done"), "Hello")
            evs_a2 = self._recv_until(cli_a, "response.done", timeout=5.0)
            self.assertEqual(next(e["transcript"] for e in evs_a2 if e["type"] == "response.audio_transcript.done"), "Done.")
            # Turn 3 standalone bare response.create must NOT be swallowed.
            cli_a.send_json({"type": "response.create"})
            evs_a3 = self._recv_until(cli_a, "response.done", timeout=5.0)
            self.assertEqual(evs_a3[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_a3 if e["type"] == "response.audio_transcript.done"), "I see a bright image.")
            self.assertEqual(len([c for c in bridge_q.calls if c[0] == "SGEN"]), 3)
        finally:
            cli_a.close()
        self._wait_duplex_idle()

        # B. Manual input_audio_buffer.commit during active server_vad Turn 1 -> subsequent bare response.create succeeds.
        bridge_vc = _PauseFirstUnitBridge(
            [
                {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_vc
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        cli_b = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_b.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_b.recv_json()["type"], "session.created")
            cli_b.send_json({
                "type": "session.update",
                "session": {"turn_detection": {"type": "server_vad", "prefix_padding_ms": 0, "silence_duration_ms": 200}},
            })
            self._recv_until(cli_b, "session.updated")
            cli_b.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 0.25, amp=12000)).decode("ascii")})
            self._recv_until(cli_b, "input_audio_buffer.speech_started")
            cli_b.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.25)).decode("ascii")})
            self._recv_until(cli_b, "response.audio_transcript.delta")
            # Send manual commit while server_vad Turn 1 is active: must NOT poison Turn 1 or swallow Turn 2.
            cli_b.send_json({"type": "input_audio_buffer.commit"})
            evs_b1 = self._recv_until(cli_b, "response.done", timeout=5.0)
            self.assertEqual(evs_b1[-1]["response"]["status"], "completed")
            cli_b.send_json({"type": "response.create"})
            evs_b2 = self._recv_until(cli_b, "response.done", timeout=5.0)
            self.assertEqual(evs_b2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_b2 if e["type"] == "response.audio_transcript.done"), "Done.")
        finally:
            cli_b.close()
        self._wait_duplex_idle()

        # C. <|listen|>-only committed unit followed by autonomous audio append + standalone bare response.create -> not swallowed.
        bridge_lo = MockPolyDuplexBridge(
            [
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_lo
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        cli_c = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_c.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_c.recv_json()["type"], "session.created")
            cli_c.send_json({"type": "session.update", "session": {"turn_detection": None}})
            self._recv_until(cli_c, "session.updated")
            # 1. Committed short audio produces <|listen|>-only Unit 0 (no response created).
            cli_c.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 0.25, amp=10000)).decode("ascii")})
            cli_c.send_json({"type": "input_audio_buffer.commit"})
            self._recv_until(cli_c, "input_audio_buffer.committed")
            deadline = time.monotonic() + 2.0
            while len([c for c in bridge_lo.calls if c[0] == "SGEN"]) < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len([c for c in bridge_lo.calls if c[0] == "SGEN"]), 1)
            # 2. Autonomous 1.0s audio append (no commit!) triggers Unit 1 spoken response.
            cli_c.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 1.0, amp=10000)).decode("ascii")})
            evs_c1 = self._recv_until(cli_c, "response.done", timeout=5.0)
            self.assertEqual(next(e["transcript"] for e in evs_c1 if e["type"] == "response.audio_transcript.done"), "Hello")
            # 3. Standalone bare response.create must NOT be swallowed by Unit 0's leaked commit!
            cli_c.send_json({"type": "response.create"})
            evs_c2 = self._recv_until(cli_c, "response.done", timeout=5.0)
            self.assertEqual(evs_c2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_c2 if e["type"] == "response.audio_transcript.done"), "Done.")
            self.assertEqual(len([c for c in bridge_lo.calls if c[0] == "SGEN"]), 3)
        finally:
            cli_c.close()
        self._wait_duplex_idle()

        # D. response.cancel + immediate Turn 2 item.create before delayed barge_in.ack -> delayed Turn 2 response.create paired cleanly.
        class _SlowRestoreBridge(MockPolyDuplexBridge):
            def srestore(self, tag: str) -> None:
                time.sleep(0.12)
                return super().srestore(tag)

        bridge_bi = _SlowRestoreBridge(
            [
                {"tokens": [(W["one"], 0), (W[" two"], 1), (W[" three"], 2)], "wait_cancel_at": 2},
                {"tokens": [(W["Done."], 0), (T["<|chunk_eos|>"], 1)]},
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [(T["<|listen|>"], 0)]},  # must never be reached
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_bi
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        cli_d = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli_d.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli_d.recv_json()["type"], "session.created")
            cli_d.send_json({"type": "session.update", "session": {"turn_detection": None}})
            self._recv_until(cli_d, "session.updated")
            cli_d.send_json({"type": "response.create", "response": {"instructions": "count"}})
            self._recv_until(cli_d, "response.audio_transcript.delta")
            cli_d.send_json({"type": "response.cancel"})
            evs_cancel = self._recv_until(cli_d, "response.done", timeout=5.0)
            self.assertEqual(evs_cancel[-1]["response"]["status"], "cancelled")
            # Immediately queue Turn 2 item.create BEFORE delayed barge_in.ack arrives!
            cli_d.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "after cancel"}]},
            })
            evs_d2 = self._recv_until(cli_d, "response.done", timeout=5.0)
            self.assertEqual(evs_d2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_d2 if e["type"] == "response.audio_transcript.done"), "Done.")
            # Delayed bare response.create for Turn 2 must still pair cleanly (0 spurious response.done, SGEN stays 3).
            cli_d.send_json({"type": "response.create"})
            cli_d.send_json({"type": "session.update", "session": {"temperature": 0.4}})
            upd_d = self._recv_until(cli_d, "session.updated", timeout=3.0)
            self.assertEqual([e for e in upd_d if e.get("type") == "response.done"], [])
            self.assertEqual(len([c for c in bridge_bi.calls if c[0] == "SGEN"]), 3)
        finally:
            cli_d.close()
        self._wait_duplex_idle()

    def test_round2_commit_no_hang_coalesced_items_and_vad_residual_listen(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        class _PauseUnit0Bridge(MockPolyDuplexBridge):
            def sgen(self, max_new, *, stop=(), ban=(), hidden=False, on_token=None, cancel=None, **kw):
                idx = self._sgen_idx
                def _wrap_tok(st):
                    if on_token is not None:
                        on_token(st)
                    if idx == 0 and st.token_id == W["Hello"]:
                        time.sleep(0.10)
                return super().sgen(max_new, stop=stop, ban=ban, hidden=hidden, on_token=_wrap_tok, cancel=cancel, **kw)

        # RT-1: 1.0s manual push-to-talk (turn_detection=None) -> Unit 0 starts -> commit + response.create -> Turn 2 succeeds.
        bridge_rt1 = _PauseUnit0Bridge(
            [
                {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_rt1
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        self.svc._duplex_vision_encoder = None
        cli1 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli1.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli1.recv_json()["type"], "session.created")
            cli1.send_json({"type": "session.update", "session": {"turn_detection": None}})
            self._recv_until(cli1, "session.updated")
            cli1.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 1.0, amp=10000)).decode("ascii")})
            self._recv_until(cli1, "response.audio_transcript.delta")
            # Unit 0 is active and already drained _audio_buf: commit + bare response.create must NOT hang Turn 2 or add an extra turn.
            cli1.send_json({"type": "input_audio_buffer.commit"})
            cli1.send_json({"type": "response.create"})
            evs1 = self._recv_until(cli1, "response.done", timeout=5.0)
            self.assertEqual(next(e["transcript"] for e in evs1 if e["type"] == "response.audio_transcript.done"), "Hello")
            self.assertEqual(len([c for c in bridge_rt1.calls if c[0] == "SGEN"]), 1)
            cli1.send_json({"type": "response.create"})
            evs2 = self._recv_until(cli1, "response.done", timeout=5.0)
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs2 if e["type"] == "response.audio_transcript.done"), "Done.")
            self.assertEqual(len([c for c in bridge_rt1.calls if c[0] == "SGEN"]), 2)
        finally:
            cli1.close()
        self._wait_duplex_idle()

        # RT-2: 0.5s audio + item.create("hi") -> commit during Unit 0 -> Turn 2 bare response.create succeeds (no hang).
        bridge_rt2 = _PauseUnit0Bridge(
            [
                {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_rt2
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        cli2 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli2.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli2.recv_json()["type"], "session.created")
            cli2.send_json({"type": "session.update", "session": {"turn_detection": None}})
            self._recv_until(cli2, "session.updated")
            cli2.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 0.5, amp=10000)).decode("ascii")})
            cli2.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            })
            self._recv_until(cli2, "response.audio_transcript.delta")
            cli2.send_json({"type": "input_audio_buffer.commit"})
            cli2.send_json({"type": "response.create"})
            evs1 = self._recv_until(cli2, "response.done", timeout=5.0)
            self.assertEqual(next(e["transcript"] for e in evs1 if e["type"] == "response.audio_transcript.done"), "Hello")
            cli2.send_json({"type": "response.create"})
            evs2 = self._recv_until(cli2, "response.done", timeout=5.0)
            self.assertEqual(evs2[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs2 if e["type"] == "response.audio_transcript.done"), "Done.")
            self.assertEqual(len([c for c in bridge_rt2.calls if c[0] == "SGEN"]), 2)
        finally:
            cli2.close()
        self._wait_duplex_idle()

        # RT-3b: 2 coalesced item.create items into one unit + delayed bare response.create -> absorbed (no spurious unit).
        bridge_rt3 = _PauseUnit0Bridge(
            [
                {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(T["<|listen|>"], 0)]},  # must never be reached
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_rt3
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False, has_t2w=False)
        cli3 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli3.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli3.recv_json()["type"], "session.created")
            cli3.send_json({"type": "response.create", "response": {"instructions": "warm"}})
            self._recv_until(cli3, "response.audio_transcript.delta")
            # Queue 2 item.create messages while Unit 0 is paused -> both coalesce into Unit 1.
            cli3.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "part1"}]},
            })
            cli3.send_json({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "part2"}]},
            })
            self._recv_until(cli3, "response.done", timeout=5.0)  # Turn 0
            evs_c = self._recv_until(cli3, "response.done", timeout=5.0)  # Coalesced Turn 1
            self.assertEqual(next(e["transcript"] for e in evs_c if e["type"] == "response.audio_transcript.done"), "Done.")
            self.assertEqual(len([c for c in bridge_rt3.calls if c[0] == "SGEN"]), 2)
            # Delayed bare response.create must be absorbed cleanly without triggering Unit 2.
            cli3.send_json({"type": "response.create"})
            cli3.send_json({"type": "session.update", "session": {"temperature": 0.5}})
            upd3 = self._recv_until(cli3, "session.updated", timeout=3.0)
            self.assertEqual([e for e in upd3 if e.get("type") == "response.done"], [])
            self.assertEqual(len([c for c in bridge_rt3.calls if c[0] == "SGEN"]), 2)
        finally:
            cli3.close()
        self._wait_duplex_idle()

        # RT-4: 3 coalesced item.create items while Turn 1 active -> server_vad Turn 3 -> Turn 4 standalone response.create succeeds.
        bridge_rt4 = _PauseUnit0Bridge(
            [
                {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
                {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
                {"tokens": [(W["I see a bright image."], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_rt4
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        cli4 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli4.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli4.recv_json()["type"], "session.created")
            cli4.send_json({
                "type": "session.update",
                "session": {"turn_detection": {"type": "server_vad", "prefix_padding_ms": 0, "silence_duration_ms": 200}},
            })
            self._recv_until(cli4, "session.updated")
            cli4.send_json({"type": "response.create", "response": {"instructions": "t1"}})
            self._recv_until(cli4, "response.audio_transcript.delta")
            for txt in ("a", "b", "c"):
                cli4.send_json({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": txt}]},
                })
            self._recv_until(cli4, "response.done", timeout=5.0)  # Turn 1
            self._recv_until(cli4, "response.done", timeout=5.0)  # Coalesced Turn 2
            self.assertEqual(len([c for c in bridge_rt4.calls if c[0] == "SGEN"]), 2)
            # Server-VAD Turn 3 must NOT inherit any leaked unpaired entry.
            cli4.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 0.25, amp=12000)).decode("ascii")})
            self._recv_until(cli4, "input_audio_buffer.speech_started")
            cli4.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.25)).decode("ascii")})
            self._recv_until(cli4, "response.done", timeout=5.0)  # Turn 3
            # Turn 4 standalone bare response.create must NOT be swallowed.
            cli4.send_json({"type": "response.create"})
            evs4 = self._recv_until(cli4, "response.done", timeout=5.0)
            self.assertEqual(evs4[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs4 if e["type"] == "response.audio_transcript.done"), "I see a bright image.")
            self.assertEqual(len([c for c in bridge_rt4.calls if c[0] == "SGEN"]), 4)
        finally:
            cli4.close()
        self._wait_duplex_idle()

        # RT-5: server_vad + manual 0.2s <|listen|> commit + 0.1s residual silence during Unit 0 (has_more_work=True) -> VAD turn -> standalone response.create succeeds.
        unit0_entered = threading.Event()
        unit0_release = threading.Event()

        class _GatedListenBridge(MockPolyDuplexBridge):
            def sgen(self, max_new, *, stop=(), ban=(), hidden=False, on_token=None, cancel=None, **kw):
                if self._sgen_idx == 0:
                    unit0_entered.set()
                    unit0_release.wait(timeout=2.0)
                return super().sgen(max_new, stop=stop, ban=ban, hidden=hidden, on_token=on_token, cancel=cancel, **kw)

        bridge_rt5 = _GatedListenBridge(
            [
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
                {"tokens": [(W["Done."], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_rt5
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=True, has_tts=False, has_t2w=False)
        cli5 = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli5.upgrade("/v1/realtime?model=MiniCPM-o-5_5")[0], 101)
            self.assertEqual(cli5.recv_json()["type"], "session.created")
            cli5.send_json({
                "type": "session.update",
                "session": {"turn_detection": {"type": "server_vad", "prefix_padding_ms": 0, "silence_duration_ms": 200}},
            })
            self._recv_until(cli5, "session.updated")
            # Buffer 0.2s silence in pre-roll + manual commit -> triggers <|listen|>-only Unit 0.
            cli5.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.2)).decode("ascii")})
            cli5.send_json({"type": "input_audio_buffer.commit"})
            self._recv_until(cli5, "input_audio_buffer.committed")
            self.assertTrue(unit0_entered.wait(timeout=2.0))
            # While Unit 0 is paused (turn_pending=True), send 0.1s residual silence so Unit 0 finishes with has_more_work=True.
            cli5.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.1)).decode("ascii")})
            cli5.send_json({"type": "session.update", "session": {"temperature": 0.7}})
            self._recv_until(cli5, "session.updated", timeout=3.0)
            unit0_release.set()
            # Now run a server_vad speech turn -> Turn 2 completes; Turn 3 standalone bare response.create must succeed!
            cli5.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_sine(24000, 0.25, amp=12000)).decode("ascii")})
            self._recv_until(cli5, "input_audio_buffer.speech_started")
            cli5.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(_pcm16_silence(24000, 0.25)).decode("ascii")})
            evs_vad = self._recv_until(cli5, "response.done", timeout=5.0)
            self.assertEqual(next(e["transcript"] for e in evs_vad if e["type"] == "response.audio_transcript.done"), "Hello")
            cli5.send_json({"type": "response.create"})
            evs_next = self._recv_until(cli5, "response.done", timeout=5.0)
            self.assertEqual(evs_next[-1]["response"]["status"], "completed")
            self.assertEqual(next(e["transcript"] for e in evs_next if e["type"] == "response.audio_transcript.done"), "Done.")
            self.assertEqual(len([c for c in bridge_rt5.calls if c[0] == "SGEN"]), 3)
        finally:
            unit0_release.set()
            cli5.close()
        self._wait_duplex_idle()


if __name__ == "__main__":
    unittest.main()
