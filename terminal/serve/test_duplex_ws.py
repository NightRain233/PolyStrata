"""Unit and loopback end-to-end tests for pure-stdlib RFC 6455 WebSocket and MiniCPM-o 5.5 full-duplex TDM."""
from __future__ import annotations

import base64
import collections
import contextlib
import http.client
import json
import os
from pathlib import Path
import queue
import socket
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.server_parts import vision_shm  # noqa: E402
from serve.server_parts.duplex_session import (  # noqa: E402
    AcousticJob, BIN_TAG_AUDIO_OUT, BIN_TAG_AUDIO_PCM16, BIN_TAG_VIDEO_JPEG,
    DEFAULT_TTFA_BURST_AUDIO_TOKS, DEFAULT_TTFA_FIRST_TOKENS, DEFAULT_TTS_FINAL_AUDIO_TOKS,
    DEFAULT_TTS_FIRST_AUDIO_TOKS,
    DEFAULT_TTS_MAX_AUDIO_TOKS, DEFAULT_TTS_TEXT_EOS,
    DuplexAcousticWorker, DuplexCanvasTracker, DuplexProtocolError, DuplexSessionHandler,
    DuplexTimeoutError, FrameDedupFilter, LatestFrameSlot, MINICPMO55_DUPLEX_TOKENS,
    OUTPUT_SAMPLE_RATE, OmniCompanionBridge, OmniSidecarClient, PcmRingBuffer,
    PolyDuplexBridge, SgenResult, SgenToken, _IncrementalDecoder, _read_sve1_raw_bytes, acquire_duplex_lease,
    discover_omni_paths, discover_t2w_dir, enter_http_admission, is_duplex_active,
    leave_http_admission, merge_sve1_sources, pcm16le_to_f32le, release_duplex_lease,
    resolve_duplex_tokens, snapshot_hidden_slots, split_audio_and_acoustic_bridges,
)
from serve.server_parts.duplex_ws import (  # noqa: E402
    OP_BINARY, OP_CLOSE, OP_CONTINUATION, OP_PING, OP_PONG, OP_TEXT, WsClosed,
    WsConnection, WsMessage, WsProtocolError, compute_accept_key, drain_rfile_buffer, encode_frame,
    is_ws_origin_allowed,
)
from serve.server_parts.minicpmo import decode_sp3d, read_sve1_records  # noqa: E402


def _make_sve1_bytes(records: list[tuple[int, int, int]], n_embd: int = 8) -> bytes:
    parts: list[bytes] = []
    for n, nx, ny in records:
        assert nx * ny == n
        parts.append(struct.pack("<5i", 0x31455653, n, nx, ny, n_embd))
        parts.append(struct.pack(f"<{n * n_embd}f", *([0.25] * (n * n_embd))))
    return b"".join(parts)


def _write_fake_omni_exe(folder: Path, py_body: str, name: str = "strata-omni") -> Path:
    if os.name == "nt":
        py = folder / f"{name}_impl.py"
        py.write_text(py_body, encoding="utf-8")
        cmd = folder / f"{name}.cmd"
        cmd.write_text(f'@"{sys.executable}" -u "{py}" %*\r\n', encoding="utf-8")
        return cmd
    exe = folder / name
    exe.write_text(f"#!{sys.executable}\n{py_body}", encoding="utf-8")
    os.chmod(exe, 0o755)
    return exe


class _RawWsClient:
    """Minimal pure-stdlib RFC 6455 client for real loopback socket tests."""

    def __init__(self, host: str, port: int):
        self.sock = socket.create_connection((host, port), timeout=5.0)
        try:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self.buf = bytearray()

    def upgrade(
        self,
        path: str = "/v1/realtime",
        *,
        headers: dict[str, str] | None = None,
        ws_key: str = "dGhlIHNhbXBsZSBub25jZQ==",
        pipelined: bytes = b"",
    ) -> tuple[int, dict[str, str], bytes]:
        hdrs = {
            "Host": f"127.0.0.1:{self.sock.getpeername()[1]}",
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": ws_key,
            "Sec-WebSocket-Version": "13",
        }
        if headers:
            hdrs.update(headers)
        lines = [f"GET {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()] + ["", ""]
        self.sock.sendall("\r\n".join(lines).encode("ascii") + pipelined)

        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            self.buf.extend(chunk)
        sep = self.buf.find(b"\r\n\r\n")
        if sep < 0:
            raise AssertionError(f"incomplete HTTP response: {bytes(self.buf)!r}")
        head = bytes(self.buf[:sep]).decode("latin-1")
        del self.buf[: sep + 4]
        head_lines = head.split("\r\n")
        status = int(head_lines[0].split()[1])
        resp_headers: dict[str, str] = {}
        for ln in head_lines[1:]:
            if ":" in ln:
                k, _, v = ln.partition(":")
                resp_headers[k.strip().lower()] = v.strip()
        body = b""
        if status != 101:
            cl = int(resp_headers.get("content-length", "0") or "0")
            while len(self.buf) < cl:
                chunk = self.sock.recv(4096)
                if not chunk:
                    break
                self.buf.extend(chunk)
            body = bytes(self.buf[:cl])
            del self.buf[:cl]
        return status, resp_headers, body

    def send_frame(self, opcode: int, payload: bytes = b"", *, fin: bool = True, mask: bytes | None = b"\x12\x34\x56\x78") -> None:
        self.sock.sendall(encode_frame(opcode, payload, fin=fin, mask_key=mask))

    def send_json(self, obj: dict) -> None:
        self.send_frame(OP_TEXT, json.dumps(obj).encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self.send_frame(OP_BINARY, data)

    def _recv_exact(self, n: int, timeout: float = 5.0) -> bytes:
        self.sock.settimeout(timeout)
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("socket closed by server")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def recv_raw_frame(self, timeout: float = 5.0) -> tuple[bool, int, bytes]:
        b0, b1 = self._recv_exact(2, timeout=timeout)
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2, timeout=timeout))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8, timeout=timeout))[0]
        if masked:
            raise AssertionError("server frame must NOT be masked")
        payload = self._recv_exact(length, timeout=timeout) if length else b""
        return fin, opcode, payload

    def recv_any(self, timeout: float = 5.0) -> tuple[str, object]:
        while True:
            _fin, op, payload = self.recv_raw_frame(timeout=timeout)
            if op == OP_PING:
                self.send_frame(OP_PONG, payload)
                continue
            if op == OP_PONG:
                continue
            if op == OP_TEXT:
                return ("json", json.loads(payload.decode("utf-8")))
            if op == OP_BINARY:
                return ("binary", payload)
            raise AssertionError(f"unexpected opcode 0x{op:x} payload={payload!r}")

    def recv_json(self, timeout: float = 5.0) -> dict:
        kind, val = self.recv_any(timeout=timeout)
        if kind != "json":
            raise AssertionError(f"expected text JSON frame, got {kind}")
        return val  # type: ignore[return-value]

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class DuplexFakeTokenizer:
    """Tokenizer supporting all MiniCPM-o 5.5 duplex special tokens plus deterministic word tokens."""

    def __init__(self) -> None:
        self.specials = dict(MINICPMO55_DUPLEX_TOKENS)
        self.specials["<|im_start|>"] = 248000
        self.specials["<|im_end|>"] = 248001
        self.words: dict[str, int] = {
            "Hello": 5001,
            " world": 5002,
            "secret": 5003,
            "check weather": 5004,
            '{"name":"get_weather","arguments":{"city":"Tokyo"}}': 5005,
            "one": 5011,
            " two": 5012,
            " three": 5013,
            " four": 5014,
            " five": 5015,
            " six": 5016,
        }
        self._rev: dict[int, str] = {v: k for k, v in self.specials.items()}
        for text, tid in self.words.items():
            self._rev[tid] = text
        self.control_tokens = tuple(self.specials.keys())

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if parse_special and text in self.specials:
            return [self.specials[text]]
        if text in self.words:
            return [self.words[text]]
        return [ord(ch) for ch in text]

    def decode(self, ids) -> str:
        parts: list[str] = []
        for tid in ids:
            tid_i = int(tid)
            if tid_i in self._rev:
                parts.append(self._rev[tid_i])
            elif 0 <= tid_i < 256:
                parts.append(chr(tid_i))
        return "".join(parts)


class MockPolyDuplexBridge:
    """Deterministic scripted mock of `PolyDuplexBridge` verifying SOPEN/SFEED/SGEN/SSNAP/SRESTORE/SSLIDE/STOP/SCLOSE."""

    def __init__(
        self,
        script: list[dict],
        *,
        tok: DuplexFakeTokenizer,
        ring_slots: int = 64,
        max_context: int = 0,
        n_embd: int = 0,
        fail_sclose: bool = False,
    ):
        self._script = list(script)
        self._tok = tok
        self._temp_dir = Path(tempfile.mkdtemp(prefix="test-duplex-mock-"))
        self.hidden_shm_path: Path | None = self._temp_dir / "hidden.bin"
        self.ring_slots = int(ring_slots)
        self.max_context = int(max_context)
        self.n_embd = int(n_embd)
        if self.n_embd > 0:
            rows = bytearray()
            for slot_i in range(self.ring_slots):
                rows.extend(struct.pack(f"<{self.n_embd}f", *([float(slot_i + 1)] * self.n_embd)))
            self.hidden_shm_path.write_bytes(rows)
        else:
            self.hidden_shm_path.write_bytes(b"\x00" * 64)
        self._fail_sclose = bool(fail_sclose)
        self.calls: list[tuple[str, dict]] = []
        self.sfeeds: list[dict] = []
        self.sslides: list[tuple[int, int, int]] = []
        self.pos = 0
        self.snaps: dict[str, int] = {}
        self.restored_positions: list[tuple[str, int]] = []
        self.stop_event = threading.Event()
        self.stop_calls = 0
        self.closed = False
        self._sgen_idx = 0

    def alloc_temp_file(self, suffix: str) -> Path:
        return self._temp_dir / f"m-{len(self.calls)}-{time.monotonic_ns()}{suffix}"

    def sopen(self, *, hidden: bool = True, snap_slots: int = 2) -> dict[str, str]:
        self.calls.append(("SOPEN", {"hidden": hidden, "snap_slots": snap_slots}))
        info = {"pos": "0", "ring": str(self.ring_slots)}
        if self.max_context > 0:
            info["max_ctx"] = str(self.max_context)
        if self.n_embd > 0:
            info["embd"] = str(self.n_embd)
        return info

    def sslide(self, keep_prefix: int, drop_end: int) -> tuple[int, int, float]:
        dropped = int(drop_end) - int(keep_prefix)
        self.pos = max(0, self.pos - dropped)
        self.snaps.clear()
        self.sslides.append((int(keep_prefix), int(drop_end), self.pos))
        self.calls.append(("SSLIDE", {"keep_prefix": int(keep_prefix), "drop_end": int(drop_end), "pos": self.pos}))
        return (self.pos, dropped, 1.5)

    def sfeed(self, ids, *, embeddings=None, image_pad=None, pos3d=None, want_logits=True) -> dict[str, str]:
        sve_records = read_sve1_records(embeddings) if embeddings is not None else []
        sp3d_spans = []
        if pos3d and pos3d.startswith("inline:"):
            sp3d_spans = decode_sp3d(base64.b64decode(pos3d[len("inline:") :]))
        rec = {
            "ids": list(ids),
            "base_pos": self.pos,
            "has_embeddings": embeddings is not None,
            "sve_records": sve_records,
            "image_pad": image_pad,
            "pos3d": pos3d,
            "sp3d_spans": sp3d_spans,
            "want_logits": want_logits,
        }
        self.pos += len(ids)
        self.sfeeds.append(rec)
        self.calls.append(("SFEED", rec))
        return {"ok": "1"}

    def sgen(self, max_new, *, stop=(), ban=(), hidden=False, on_token=None, cancel=None, **_kw) -> SgenResult:
        self.calls.append(("SGEN", {"max_new": max_new, "stop": tuple(stop), "ban": tuple(ban), "hidden": hidden}))
        step = self._script[self._sgen_idx] if self._sgen_idx < len(self._script) else {"tokens": []}
        self._sgen_idx += 1
        out: list[SgenToken] = []
        delay_at = step.get("wait_cancel_at")
        entered = step.get("entered_event")
        if entered is not None:
            entered.set()
        items = step.get("tokens", [])
        if delay_at == 0 and not items:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if (cancel is not None and cancel.is_set()) or self.stop_event.is_set():
                    return SgenResult(tokens=out, stop_reason="cancel", elapsed_ms=1.0)
                time.sleep(0.005)
        for idx, item in enumerate(items):
            if delay_at is not None and idx == delay_at:
                # Wait up to 3 s for barge-in STOP/cancel during live mid-flight generation.
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if (cancel is not None and cancel.is_set()) or self.stop_event.is_set():
                        return SgenResult(tokens=out, stop_reason="cancel", elapsed_ms=1.0)
                    time.sleep(0.005)
            if (cancel is not None and cancel.is_set()) or self.stop_event.is_set():
                return SgenResult(tokens=out, stop_reason="cancel", elapsed_ms=1.0)
            tid, hslot = item if isinstance(item, tuple) else (item, idx if hidden else None)
            st = SgenToken(token_id=int(tid), hidden_slot=hslot if hidden else None)
            out.append(st)
            self.pos += 1
            if on_token is not None:
                on_token(st)
        return SgenResult(tokens=out, stop_reason="stop", elapsed_ms=1.0)

    def ssnap(self, tag: str) -> dict[str, str]:
        self.snaps[tag] = self.pos
        self.calls.append(("SSNAP", {"tag": tag, "pos": self.pos}))
        return {"tag": tag, "pos": str(self.pos)}

    def srestore(self, tag: str) -> dict[str, str]:
        self.stop_event.clear()
        if tag in self.snaps:
            self.pos = self.snaps[tag]
        self.restored_positions.append((tag, self.pos))
        self.calls.append(("SRESTORE", {"tag": tag, "pos": self.pos}))
        return {"tag": tag, "pos": str(self.pos)}

    def stop(self) -> None:
        self.stop_calls += 1
        self.stop_event.set()
        self.calls.append(("STOP", {}))

    def sclose(self) -> bool:
        self.calls.append(("SCLOSE", {}))
        return not self._fail_sclose

    def close(self) -> bool:
        ok = self.sclose()
        self.closed = True
        if self._temp_dir.exists():
            import shutil
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        self.hidden_shm_path = None
        return ok


class MockOmniSidecar:
    """Mock `OmniSidecarClient` tracking audio_encode, tts_step, t2w_step, resets, and close calls."""

    def __init__(self, *, has_audio: bool = True, has_tts: bool = True, has_t2w: bool = False):
        self.has_audio = has_audio
        self.has_tts = has_tts
        self.has_t2w = has_t2w
        self._dir = Path(tempfile.mkdtemp(prefix="test-omni-mock-"))
        self.audio_calls: list[dict] = []
        self.tts_calls: list[dict] = []
        self.t2w_calls: list[dict] = []
        self.tts_resets = 0
        self.t2w_resets = 0
        self.closed = False

    def audio_encode(self, pcm_f32_bytes: bytes, *, reset: bool = False) -> Path | None:
        if not self.has_audio:
            return None
        self.audio_calls.append({"nbytes": len(pcm_f32_bytes), "reset": reset})
        out = self._dir / f"aud-{len(self.audio_calls)}.sve"
        out.write_bytes(_make_sve1_bytes([(10, 10, 1)], n_embd=8))
        return out

    def tts_step(self, hidden_path, slots, token_ids, *, max_audio_toks=DEFAULT_TTS_MAX_AUDIO_TOKS, reset=False, text_eos=False):
        if not self.has_tts or (not token_ids and not text_eos):
            return ([], False, 0.0)
        self.tts_calls.append({
            "hidden_path": None if hidden_path is None else str(hidden_path),
            "slots": list(slots),
            "token_ids": list(token_ids),
            "max_audio_toks": max_audio_toks,
            "reset": reset,
            "text_eos": bool(text_eos),
        })
        if not token_ids:
            return ([301, 302], True, 2.0)
        codes = [100 + int(token_ids[0]) % 50, 200 + int(slots[0])]
        return (codes, False, 2.5)

    def t2w_step(self, codes, *, final: bool = False, flush: bool = True, reset: bool = False):
        if not self.has_t2w:
            return (b"", 0, 0.0)
        self.t2w_calls.append({"codes": list(codes), "final": final, "flush": flush, "reset": reset})
        n_samples = max(480, len(codes) * 960)
        pcm16 = struct.pack("<h", 1234) * n_samples
        return (pcm16, n_samples, 3.2)

    def tts_reset(self) -> None:
        self.tts_resets += 1

    def t2w_reset(self) -> None:
        self.t2w_resets += 1

    def audio_reset(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True
        if self._dir.exists():
            import shutil
            shutil.rmtree(self._dir, ignore_errors=True)


# ------------------------------------------------------------------ 1. RFC 6455 unit tests


class TestRfc6455Framing(unittest.TestCase):
    def test_accept_key_rfc_vector(self):
        self.assertEqual(
            compute_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
        )

    def test_masked_text_binary_and_extended_lengths(self):
        s_srv, s_cli = socket.socketpair()
        try:
            ws = WsConnection(s_srv, keepalive_s=0)
            for payload in (b"hello", b"x" * 300, b"y" * 70000):
                frame = encode_frame(OP_BINARY, payload, mask_key=b"\xaa\xbb\xcc\xdd")
                t = threading.Thread(target=s_cli.sendall, args=(frame,), daemon=True)
                t.start()
                msg = ws.recv_frame(timeout=2.0)
                t.join(timeout=2.0)
                self.assertIsNotNone(msg)
                self.assertTrue(msg.is_binary)
                self.assertEqual(msg.payload, payload)
            ws.close()
        finally:
            s_srv.close()
            s_cli.close()

    def test_unmasked_client_frame_rejected_with_1002(self):
        s_srv, s_cli = socket.socketpair()
        try:
            ws = WsConnection(s_srv, keepalive_s=0)
            s_cli.sendall(encode_frame(OP_TEXT, b"unmasked", mask_key=None))
            with self.assertRaises(WsProtocolError) as ctx:
                ws.recv_frame(timeout=2.0)
            self.assertEqual(ctx.exception.code, 1002)
            # Server must have sent a Close frame with code 1002.
            raw = s_cli.recv(64)
            self.assertGreaterEqual(len(raw), 4)
            self.assertEqual(raw[0] & 0x0F, OP_CLOSE)
            self.assertEqual(struct.unpack_from("!H", raw, 2)[0], 1002)
        finally:
            s_srv.close()
            s_cli.close()

    def test_fragmented_continuation_with_interleaved_ping_pong(self):
        s_srv, s_cli = socket.socketpair()
        try:
            ws = WsConnection(s_srv, keepalive_s=0)
            mask = b"\x01\x02\x03\x04"
            s_cli.sendall(
                encode_frame(OP_TEXT, b"part1-", fin=False, mask_key=mask)
                + encode_frame(OP_PING, b"ping-mid", fin=True, mask_key=mask)
                + encode_frame(OP_CONTINUATION, b"part2-", fin=False, mask_key=mask)
                + encode_frame(OP_CONTINUATION, b"part3", fin=True, mask_key=mask)
            )
            msg = ws.recv_frame(timeout=2.0)
            self.assertIsNotNone(msg)
            self.assertEqual(msg.text, "part1-part2-part3")

            # Verify automatic Pong frame for interleaved Ping.
            pong_raw = s_cli.recv(64)
            self.assertEqual(pong_raw[0] & 0x0F, OP_PONG)
            self.assertEqual(pong_raw[2 : 2 + pong_raw[1]], b"ping-mid")
            ws.close()
        finally:
            s_srv.close()
            s_cli.close()

    def test_oversized_single_and_fragmented_messages_rejected_1009(self):
        s_srv, s_cli = socket.socketpair()
        try:
            ws = WsConnection(s_srv, max_message_bytes=128, keepalive_s=0)
            s_cli.sendall(encode_frame(OP_BINARY, b"A" * 129, mask_key=b"\x01\x01\x01\x01"))
            with self.assertRaises(WsProtocolError) as ctx:
                ws.recv_frame(timeout=2.0)
            self.assertEqual(ctx.exception.code, 1009)
        finally:
            s_srv.close()
            s_cli.close()

        s_srv2, s_cli2 = socket.socketpair()
        try:
            ws2 = WsConnection(s_srv2, max_message_bytes=128, keepalive_s=0)
            mask = b"\x02\x02\x02\x02"
            s_cli2.sendall(
                encode_frame(OP_BINARY, b"A" * 80, fin=False, mask_key=mask)
                + encode_frame(OP_CONTINUATION, b"B" * 60, fin=True, mask_key=mask)
            )
            with self.assertRaises(WsProtocolError) as ctx2:
                ws2.recv_frame(timeout=2.0)
            self.assertEqual(ctx2.exception.code, 1009)
        finally:
            s_srv2.close()
            s_cli2.close()

    def test_close_handshake_and_rfile_drain_no_block_no_loss(self):
        # 1. Clean Close handshake
        s_srv, s_cli = socket.socketpair()
        try:
            ws = WsConnection(s_srv, keepalive_s=0)
            s_cli.sendall(encode_frame(OP_CLOSE, struct.pack("!H", 1000) + b"bye", mask_key=b"\x09\x08\x07\x06"))
            with self.assertRaises(WsClosed) as ctx:
                ws.recv_frame(timeout=2.0)
            self.assertEqual(ctx.exception.code, 1000)
            self.assertEqual(ctx.exception.reason, "bye")
            echo = s_cli.recv(64)
            self.assertEqual(echo[0] & 0x0F, OP_CLOSE)
            self.assertEqual(struct.unpack_from("!H", echo, 2)[0], 1000)
        finally:
            s_srv.close()
            s_cli.close()

        # 2. rfile pre-buffer drain: pipelined bytes preserved AND empty buffer returns immediately
        s1, s2 = socket.socketpair()
        try:
            rf = s1.makefile("rb", -1)
            pipelined = encode_frame(OP_TEXT, b"pipelined-first", mask_key=b"\x11\x22\x33\x44")
            s2.sendall(b"GET /v1/realtime HTTP/1.1\r\n\r\n" + pipelined)
            self.assertEqual(rf.readline(), b"GET /v1/realtime HTTP/1.1\r\n")
            self.assertEqual(rf.readline(), b"\r\n")
            drained = drain_rfile_buffer(rf, s1)
            self.assertEqual(drained, pipelined)
            # Second drain on empty socket must NOT block.
            t0 = time.monotonic()
            self.assertEqual(drain_rfile_buffer(rf, s1), b"")
            self.assertLess(time.monotonic() - t0, 0.2)
            ws = WsConnection(s1, initial_buf=drained, keepalive_s=0)
            msg = ws.recv_frame(timeout=1.0)
            self.assertIsNotNone(msg)
            self.assertEqual(msg.text, "pipelined-first")
            ws.close()
            rf.close()
        finally:
            s1.close()
            s2.close()


# ------------------------------------------------------------------ 2. Canvas M-RoPE, SVE1, Omni & Bridge unit tests


class TestDuplexPrimitives(unittest.TestCase):
    def test_canvas_tracker_8x8_and_snapshot_restore(self):
        tracker = DuplexCanvasTracker()
        tracker.advance_linear(10)  # system prompt
        tracker.snapshot("pre_unit")
        tracker.advance_linear(2)  # <unit>, <user_video_slot>
        span = tracker.add_vision_frame(8, 8)
        self.assertEqual(span.at, 12)
        self.assertEqual(span.n, 66)
        self.assertEqual(span.after_pos, 12 + 9)
        self.assertEqual(span.thw[:3], (12, 11, 11))  # <image> halo
        self.assertEqual(span.thw[3:6], (12, 12, 12))  # (0, 0)
        self.assertEqual(span.thw[-6:-3], (12, 19, 19))  # (7, 7)
        self.assertEqual(span.thw[-3:], (12, 20, 20))  # </image>
        self.assertEqual(tracker.row_index, 12 + 66)
        self.assertEqual(tracker.cursor, 21)

        raw = tracker.encode_spans([span])
        self.assertEqual(decode_sp3d(raw), [span])

        tracker.advance_linear(14)  # </user_video_slot> + audio + <ai_spoken_slot>
        tracker.snapshot("pre_speak")
        tracker.advance_linear(6)
        self.assertEqual(tracker.row_index, 98)
        self.assertEqual(tracker.cursor, 41)
        tracker.restore("pre_speak")
        self.assertEqual(tracker.row_index, 92)
        self.assertEqual(tracker.cursor, 35)
        self.assertEqual(len(tracker.spans), 1)

        tracker.restore("pre_unit")
        self.assertEqual(tracker.row_index, 10)
        self.assertEqual(tracker.cursor, 10)
        self.assertEqual(tracker.spans, [])

    def test_merge_sve1_extracts_single_8x8_thumbnail_plus_audio(self):
        with tempfile.TemporaryDirectory() as td:
            # Vision file with 1 thumbnail (8x8=64) + 2 extra slices (must keep ONLY thumbnail!).
            vis_path = Path(td) / "vis.sve"
            vis_path.write_bytes(_make_sve1_bytes([(64, 8, 8), (64, 8, 8), (64, 8, 8)], n_embd=8))
            aud_path = Path(td) / "aud.sve"
            aud_path.write_bytes(_make_sve1_bytes([(10, 10, 1)], n_embd=8))
            merged = Path(td) / "merged.sve"
            out_path, recs = merge_sve1_sources([(vis_path, True), (aud_path, False)], merged)
            self.assertEqual(out_path, merged)
            self.assertEqual(recs, [(64, 8, 8), (10, 10, 1)])
            self.assertEqual(read_sve1_records(merged), [(64, 8, 8), (10, 10, 1)])

    def test_pcm_ring_buffer_and_f32_conversion(self):
        ring = PcmRingBuffer(max_samples=8)
        ring.push(struct.pack("<6h", 1, 2, 3, 4, 5, 6))
        ring.push(struct.pack("<4h", 7, 8, 9, 10))
        self.assertEqual(ring.available_samples(), 8)
        self.assertEqual(ring.dropped_bytes, 4)
        got = struct.unpack("<8h", ring.pop_samples(8))
        self.assertEqual(got, (3, 4, 5, 6, 7, 8, 9, 10))

        f32 = struct.unpack("<3f", pcm16le_to_f32le(struct.pack("<3h", 0, 16384, -32768)))
        self.assertAlmostEqual(f32[0], 0.0, places=5)
        self.assertAlmostEqual(f32[1], 0.5, places=5)
        self.assertAlmostEqual(f32[2], -1.0, places=5)

    def test_omni_sidecar_graceful_fallback_without_ggufs(self):
        omni = OmniSidecarClient(omni_exe=None, audio_gguf=None, tts_gguf=None)
        self.assertFalse(omni.has_audio)
        self.assertFalse(omni.has_tts)
        self.assertIsNone(omni.audio_encode(b"\x00" * 64, reset=True))
        self.assertEqual(omni.tts_step("/tmp/h.bin", [0], [42]), ([], False, 0.0))
        omni.tts_reset()
        omni.audio_reset()
        omni.close()

    def test_omni_sidecar_wire_protocol_matches_strata_omni(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_audio = td_path / "audio.gguf"
            fake_tts = td_path / "tts.gguf"
            fake_proj = td_path / "projector.gguf"
            hidden_bin = td_path / "hidden.bin"
            for p in (fake_audio, fake_tts, fake_proj, hidden_bin):
                p.write_bytes(b"\x00" * 32)
            script = (
                "import struct, sys, urllib.parse\n"
                "print('READY audio=1 tts=1 t2w=0 backend=cpu', flush=True)\n"
                "for raw in sys.stdin:\n"
                "    toks = raw.strip().split()\n"
                "    if not toks:\n"
                "        continue\n"
                "    cmd = toks[0]\n"
                "    if cmd == 'AUDIO_ENCODE':\n"
                "        assert len(toks) >= 4 and int(toks[2]) >= 1600, toks\n"
                "        with open(urllib.parse.unquote(toks[3]), 'wb') as f:\n"
                "            f.write(struct.pack('<5i', 0x31455653, 10, 10, 1, 8))\n"
                "            f.write(b'\\x00' * (10 * 8 * 4))\n"
                "        print('AUDIO_OK tokens=10 kv_len=50 ms=3.50', flush=True)\n"
                "    elif cmd == 'AUDIO_RESET':\n"
                "        print('AUDIO_RESET_OK', flush=True)\n"
                "    elif cmd == 'TTS_STEP':\n"
                "        assert len(toks) >= 6 and int(toks[1]) == 2, toks\n"
                "        assert toks[3] == '0,1' and toks[4] == '5001,5002' and toks[5] == '25', toks\n"
                "        print('TTS_OK count=3 eos=1 ms=4.20 codes=11,22,33', flush=True)\n"
                "    elif cmd == 'TTS_RESET':\n"
                "        print('TTS_RESET_OK', flush=True)\n"
                "    elif cmd == 'QUIT':\n"
                "        print('BYE', flush=True)\n"
                "        break\n"
                "    else:\n"
                "        print('ERR unknown ' + cmd, flush=True)\n"
            )
            fake_exe = _write_fake_omni_exe(td_path, script)

            omni = OmniSidecarClient(fake_exe, fake_audio, fake_tts, fake_proj)
            try:
                self.assertTrue(omni.has_audio)
                self.assertTrue(omni.has_tts)
                sve = omni.audio_encode(b"\x00" * 400, reset=True)
                self.assertIsNotNone(sve)
                self.assertEqual(read_sve1_records(sve), [(10, 10, 1)])
                codes, eos, ms = omni.tts_step(hidden_bin, [0, 1], [5001, 5002], max_audio_toks=25, reset=True)
                self.assertEqual(codes, [11, 22, 33])
                self.assertTrue(eos)
                self.assertAlmostEqual(ms, 4.2, places=2)
                omni.tts_reset()
                omni.audio_reset()
            finally:
                omni.close()

    def test_audio_encode_pcm16_native_and_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_audio = td_path / "audio.gguf"
            fake_audio.write_bytes(b"\x00" * 32)

            # 1) Native pcm16=1 capability: sends `pcm16:<path>`, trims odd byte, pads short tail to 1600*2 bytes.
            native_log = td_path / "native.json"
            native_script = (
                "import json, struct, sys, urllib.parse\n"
                "print('READY audio=1 tts=0 t2w=0 backend=cpu pcm16=1', flush=True)\n"
                "recs = []\n"
                "for raw in sys.stdin:\n"
                "    toks = raw.strip().split()\n"
                "    if not toks: continue\n"
                "    if toks[0] == 'AUDIO_ENCODE':\n"
                "        spec, n_s, out_spec = toks[1], int(toks[2]), toks[3]\n"
                "        assert spec.startswith('pcm16:'), spec\n"
                "        in_p = urllib.parse.unquote(spec[len('pcm16:'):])\n"
                "        data = open(in_p, 'rb').read()\n"
                "        recs.append({'spec': spec, 'n_samples': n_s, 'nbytes': len(data), "
                "'head': list(struct.unpack_from('<4h', data, 0)), "
                "'tail_nonzero': any(data[8:]) if n_s == 1600 else None, 'opts': toks[4:]})\n"
                f"        open({str(native_log)!r}, 'w', encoding='utf-8').write(json.dumps(recs))\n"
                "        with open(urllib.parse.unquote(out_spec), 'wb') as f:\n"
                "            f.write(struct.pack('<5i', 0x31455653, 10, 10, 1, 8))\n"
                "            f.write(b'\\x00' * (10 * 8 * 4))\n"
                "        print('AUDIO_OK tokens=10 kv_len=50 ms=1.20', flush=True)\n"
                "    elif toks[0] == 'QUIT':\n"
                "        print('BYE', flush=True); break\n"
            )
            native_exe = _write_fake_omni_exe(td_path, native_script, name="strata-omni-pcm16")
            omni_nat = OmniSidecarClient(native_exe, fake_audio, None)
            try:
                self.assertIsNone(omni_nat.audio_encode_pcm16(b"", reset=True))
                self.assertIsNone(omni_nat.audio_encode_pcm16(b"\x01", reset=True))

                # 4 samples + 1 odd trailing byte -> trimmed to 8 bytes, padded to 1600*2 = 3200 bytes.
                short_pcm = struct.pack("<4h", 0, 16384, -32768, 8192) + b"\x7f"
                sve1 = omni_nat.audio_encode_pcm16(short_pcm, reset=True)
                self.assertIsNotNone(sve1)
                self.assertTrue(omni_nat._supports_pcm16)
                self.assertEqual(read_sve1_records(sve1), [(10, 10, 1)])
                assert omni_nat._work_dir is not None
                self.assertEqual(list(omni_nat._work_dir.glob("*.pcm16")), [])

                # Full 1s (16000 samples = 32000 bytes) -> exact byte length, reset=0.
                full_pcm = struct.pack("<4h", 1, -2, 3, -4) * 4000
                sve2 = omni_nat.audio_encode_pcm16(full_pcm, reset=False)
                self.assertIsNotNone(sve2)
                self.assertEqual(list(omni_nat._work_dir.glob("*.pcm16")), [])
            finally:
                omni_nat.close()

            nrecs = json.loads(native_log.read_text(encoding="utf-8"))
            self.assertEqual(len(nrecs), 2)
            self.assertTrue(nrecs[0]["spec"].startswith("pcm16:"))
            self.assertEqual((nrecs[0]["n_samples"], nrecs[0]["nbytes"]), (1600, 3200))
            self.assertEqual(nrecs[0]["head"], [0, 16384, -32768, 8192])
            self.assertFalse(nrecs[0]["tail_nonzero"])
            self.assertEqual(nrecs[0]["opts"], ["reset=1"])
            self.assertEqual((nrecs[1]["n_samples"], nrecs[1]["nbytes"]), (16000, 32000))
            self.assertEqual(nrecs[1]["head"], [1, -2, 3, -4])
            self.assertEqual(nrecs[1]["opts"], ["reset=0"])

            # 2) Legacy sidecar without pcm16=1: falls back to float32 wire format cleanly.
            legacy_log = td_path / "legacy.json"
            legacy_script = (
                "import json, struct, sys, urllib.parse\n"
                "print('READY audio=1 tts=0 t2w=0 backend=cpu', flush=True)\n"
                "for raw in sys.stdin:\n"
                "    toks = raw.strip().split()\n"
                "    if not toks: continue\n"
                "    if toks[0] == 'AUDIO_ENCODE':\n"
                "        spec, n_s, out_spec = toks[1], int(toks[2]), toks[3]\n"
                "        assert not spec.startswith('pcm16:'), spec\n"
                "        in_p = urllib.parse.unquote(spec)\n"
                "        data = open(in_p, 'rb').read()\n"
                "        rec = {'spec': spec, 'n_samples': n_s, 'nbytes': len(data), "
                "'head': list(struct.unpack_from('<3f', data, 0)), 'opts': toks[4:]}\n"
                f"        open({str(legacy_log)!r}, 'w', encoding='utf-8').write(json.dumps(rec))\n"
                "        with open(urllib.parse.unquote(out_spec), 'wb') as f:\n"
                "            f.write(struct.pack('<5i', 0x31455653, 10, 10, 1, 8))\n"
                "            f.write(b'\\x00' * (10 * 8 * 4))\n"
                "        print('AUDIO_OK tokens=10 kv_len=50 ms=1.20', flush=True)\n"
                "    elif toks[0] == 'QUIT':\n"
                "        print('BYE', flush=True); break\n"
            )
            legacy_exe = _write_fake_omni_exe(td_path, legacy_script, name="strata-omni-legacy")
            omni_leg = OmniSidecarClient(legacy_exe, fake_audio, None)
            try:
                sve_leg = omni_leg.audio_encode_pcm16(struct.pack("<3h", 0, 16384, -32768), reset=True)
                self.assertIsNotNone(sve_leg)
                self.assertFalse(omni_leg._supports_pcm16)
                assert omni_leg._work_dir is not None
                self.assertEqual(list(omni_leg._work_dir.glob("*.f32")), [])
            finally:
                omni_leg.close()

            lrec = json.loads(legacy_log.read_text(encoding="utf-8"))
            self.assertFalse(lrec["spec"].startswith("pcm16:"))
            self.assertEqual((lrec["n_samples"], lrec["nbytes"]), (1600, 6400))
            self.assertAlmostEqual(lrec["head"][0], 0.0, places=5)
            self.assertAlmostEqual(lrec["head"][1], 0.5, places=5)
            self.assertAlmostEqual(lrec["head"][2], -1.0, places=5)
            self.assertEqual(lrec["opts"], ["reset=1"])

    def test_poly_duplex_bridge_wire_protocol_and_cleanup(self):
        sent: list[str] = []
        lines_q: queue.Queue[str] = queue.Queue()

        def fake_send(line: str) -> None:
            sent.append(line)
            if line.startswith("SOPEN "):
                lines_q.put("SOPENED pos=0 embd=2048 state_bytes=1024 ring=64")
            elif line.startswith("SSNAP "):
                lines_q.put("SSNAP_DONE tag=pre_unit pos=0 ms=0.20")
            elif line.startswith("SFEED "):
                lines_q.put("SFEED_DONE pos=2 ms=1.10")
            elif line.startswith("SGEN "):
                lines_q.put("ST 5001 0")
                lines_q.put("ST 248114 1")
                lines_q.put("SDONE produced=2 pos=4 finish=stop ms=2.50")
            elif line.startswith("SRESTORE "):
                lines_q.put("SRESTORE_DONE tag=pre_unit pos=0 ms=0.15")
            elif line == "SCLOSE":
                lines_q.put("SCLOSED")

        fake_eng = SimpleNamespace(_send=fake_send, lines=lines_q)
        bridge = PolyDuplexBridge(fake_eng, timeout_s=5.0)
        opened = bridge.sopen(hidden=True, snap_slots=2)
        self.assertEqual(opened.get("ring"), "64")
        tmp_dir = bridge._temp_dir
        self.assertIsNotNone(tmp_dir)
        self.assertTrue(tmp_dir.is_dir())
        bridge.ssnap("pre_unit")
        bridge.sfeed([248094, 248159], embeddings="/tmp/unit.sve", image_pad=248077, want_logits=True)
        seen: list[SgenToken] = []
        res = bridge.sgen(8, stop=(248114,), ban=(248117,), hidden=True, temperature=0.6, on_token=seen.append)
        self.assertEqual([(t.token_id, t.hidden_slot) for t in seen], [(5001, 0), (248114, 1)])
        self.assertEqual(res.stop_reason, "stop")
        self.assertEqual(res.stopped_by_token, 248114)
        bridge.srestore("pre_unit")
        bridge.close()
        self.assertFalse(tmp_dir.exists())
        self.assertTrue(any(c.startswith("SOPEN hidden=1 snap_slots=2 hidden_shm=") for c in sent))
        self.assertTrue(any("emb=file:/tmp/unit.sve" in c and "pad=248077" in c for c in sent))
        self.assertTrue(any("temperature=0.6" in c and c.startswith("SGEN 8 ") for c in sent))
        self.assertIn("SCLOSE", sent)


# ------------------------------------------------------------------ 3. Security, Concurrency & Loopback E2E tests


class TestDuplexHttpAndE2E(unittest.TestCase):
    def setUp(self):
        self.tok = DuplexFakeTokenizer()
        self.svc = Service(
            MockEngine(ByteTokenizer(), "</think>\n\nok", max_context=4096),
            self.tok,
            ChatTemplate(ROOT / "serve/chat_template.jinja"),
        )
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _http_call(self, method: str, path: str, *, headers: dict[str, str] | None = None, body: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = {"Host": f"127.0.0.1:{self.port}", **(headers or {})}
            raw = None
            if body is not None:
                raw = json.dumps(body).encode("utf-8")
                hdrs.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", "replace")
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def test_origin_cswsh_guard_without_api_key(self):
        for ok in ("http://localhost:3000", "http://127.0.0.1:8080", "http://[::1]:5173", "app://linger", "tauri://localhost", "file://"):
            self.assertTrue(is_ws_origin_allowed(ok))
        for bad in ("https://evil.example", "http://192.168.1.9:8000", "null", ""):
            self.assertFalse(is_ws_origin_allowed(bad))
        for bad_origin in ("https://evil.example", "null", "http://192.168.1.9"):
            cli = _RawWsClient("127.0.0.1", self.port)
            try:
                self.assertEqual(cli.upgrade("/v1/realtime", headers={"Origin": bad_origin})[0], 403)
            finally:
                cli.close()
        for ok_origin in ("http://localhost:3000", "http://127.0.0.1:9999", "tauri://localhost", "app://desktop"):
            cli = _RawWsClient("127.0.0.1", self.port)
            try:
                status, hdrs, _ = cli.upgrade("/v1/realtime", headers={"Origin": ok_origin})
                self.assertEqual((status, hdrs.get("sec-websocket-accept")), (101, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="))
                cli.send_json({"type": "session.close"})
                self.assertEqual(cli.recv_json()["type"], "session.closed")
            finally:
                cli.close()
            self._wait_duplex_idle()

    def test_api_key_auth_bearer_subprotocol_and_no_query_key(self):
        self.svc.api_key = "sk-duplex-secret-42"
        for path, hdrs in (
            ("/v1/realtime", None),
            ("/v1/realtime?api_key=sk-duplex-secret-42", None),
            ("/v1/duplex/ws", {"Sec-WebSocket-Protocol": "polystrata.v1, bearer.sk-wrong"}),
        ):
            cli = _RawWsClient("127.0.0.1", self.port)
            try:
                self.assertEqual(cli.upgrade(path, headers=hdrs)[0], 401)
            finally:
                cli.close()
        for path, req_hdrs, want_proto in (
            ("/v1/duplex/ws", {"Sec-WebSocket-Protocol": "polystrata.v1, bearer.sk-duplex-secret-42"}, "polystrata.v1"),
            ("/v1/realtime", {"Authorization": "Bearer sk-duplex-secret-42", "Origin": "https://remote.example"}, None),
        ):
            cli = _RawWsClient("127.0.0.1", self.port)
            try:
                status, hdrs, _ = cli.upgrade(path, headers=req_hdrs)
                self.assertEqual(status, 101)
                if want_proto is not None:
                    self.assertEqual(hdrs.get("sec-websocket-protocol"), want_proto)
                    self.assertNotIn("sk-duplex-secret-42", json.dumps(hdrs))
                cli.send_json({"type": "session.close"})
                self.assertEqual(cli.recv_json()["type"], "session.closed")
            finally:
                cli.close()
            self._wait_duplex_idle()

    def _wait_duplex_idle(self, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while is_duplex_active(self.svc) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(is_duplex_active(self.svc))

    def test_e2e_loopback_full_duplex_listen_speak_tool_bargein_and_concurrency(self):
        T = resolve_duplex_tokens(self.tok)
        W = self.tok.words

        script = [
            # Unit 0 spoken: <|listen|>
            {"tokens": [(T["<|listen|>"], 0)]},
            # Unit 0 non-spoken: <|no_action|>
            {"tokens": [(T["<|no_action|>"], None)]},
            # Unit 1 spoken: <|speak|> + adversarial <think>secret</think> (must NEVER enter TTS!) + Hello world + <|chunk_eos|>
            {
                "tokens": [
                    (T["<|speak|>"], 0),
                    (T["<think>"], 1),
                    (W["secret"], 2),
                    (T["</think>"], 3),
                    (W["Hello"], 4),
                    (W[" world"], 5),
                    (T["<|chunk_eos|>"], 6),
                ]
            },
            # Unit 1 non-spoken: <think>check weather</think><tool_call>{...}</tool_call><|non_spoken_eos|>
            {
                "tokens": [
                    (T["<think>"], None),
                    (W["check weather"], None),
                    (T["</think>"], None),
                    (T["<tool_call>"], None),
                    (W['{"name":"get_weather","arguments":{"city":"Tokyo"}}'], None),
                    (T["</tool_call>"], None),
                    (T["<|non_spoken_eos|>"], None),
                ]
            },
            # Unit 2 spoken: streams 4 tokens then pauses for mid-flight barge-in STOP/cancel
            {
                "tokens": [
                    (W["one"], 0),
                    (W[" two"], 1),
                    (W[" three"], 2),
                    (W[" four"], 3),
                    (W[" five"], 4),
                    (W[" six"], 5),
                ],
                "wait_cancel_at": 4,
            },
            # Unit 3 recovery after barge-in: listen + no_action
            {"tokens": [(T["<|listen|>"], 0)]},
            {"tokens": [(T["<|no_action|>"], None)]},
        ]

        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = MockOmniSidecar(has_audio=True, has_tts=True)
        vision_calls: list[int] = []

        def mock_vision_encode(jpeg_bytes: bytes) -> tuple[bytes, int]:
            vision_calls.append(len(jpeg_bytes))
            # Return multi-record SVE1 to verify single 8x8 thumbnail extraction.
            return (_make_sve1_bytes([(64, 8, 8), (64, 8, 8)], n_embd=8), 64)

        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni
        self.svc._duplex_vision_encoder = mock_vision_encode

        # Pipeline `session.start` right behind HTTP Upgrade headers to test rfile pre-buffer handoff end-to-end!
        start_payload = json.dumps({
            "type": "session.start",
            "system_prompt": "You are MiniCPM-o.",
            "tools": [{"name": "get_weather", "parameters": {"type": "object"}}],
            "enable_thinking": True,
            "input_mode": "omni",
            "max_spoken_tokens_per_unit": 12,
            "max_non_spoken_tokens_per_unit": 24,
            "unit_samples": 16000,
            "unit_interval_ms": 5000,
        }).encode("utf-8")
        pipelined_start = encode_frame(OP_TEXT, start_payload, mask_key=b"\x31\x41\x59\x26")

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            status, hdrs, _ = cli.upgrade("/v1/realtime", pipelined=pipelined_start)
            self.assertEqual(status, 101)
            self.assertEqual(hdrs.get("sec-websocket-accept"), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")

            ready = cli.recv_json()
            self.assertEqual(ready["type"], "session.ready")
            self.assertTrue(ready["has_audio"])
            self.assertTrue(ready["has_tts"])
            self.assertTrue(ready["has_vision"])
            self.assertTrue(is_duplex_active(self.svc))

            # Verify initial system prompt SFEED carries exact <|im_start|>system\n...<|im_end|>\n framing.
            self.assertGreaterEqual(len(bridge.sfeeds), 1)
            sys_ids = bridge.sfeeds[0]["ids"]
            self.assertEqual(sys_ids[0], self.tok.specials["<|im_start|>"])
            self.assertEqual(sys_ids[-2:], [self.tok.specials["<|im_end|>"], ord("\n")])

            # Concurrency check while duplex session is active:
            # 1) POST /v1/chat/completions, /v1/responses, /v1/messages return 503 + Retry-After: 1 immediately
            for ep in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                t0 = time.monotonic()
                st_code, st_hdrs, st_body = self._http_call(
                    "POST", ep, body={"model": "m", "messages": [{"role": "user", "content": "hi"}]}
                )
                self.assertEqual(st_code, 503, f"{ep}: {st_body}")
                self.assertLess(time.monotonic() - t0, 1.0)
                lower_hdrs = {k.lower(): v for k, v in st_hdrs.items()}
                self.assertEqual(lower_hdrs.get("retry-after"), "1")
                parsed_err = json.loads(st_body)
                self.assertEqual(parsed_err["error"]["message"], "full-duplex session active")

            # 2) GET /status and GET /v1/models remain 200 OK without blocking
            st_code, _, _ = self._http_call("GET", "/status")
            self.assertEqual(st_code, 200)
            st_code, _, _ = self._http_call("GET", "/v1/models")
            self.assertEqual(st_code, 200)

            # 3) Second concurrent WS session receives session_busy error + Close 1013
            cli2 = _RawWsClient("127.0.0.1", self.port)
            try:
                st2, _, _ = cli2.upgrade("/v1/duplex/ws")
                self.assertEqual(st2, 101)
                err2 = cli2.recv_json()
                self.assertEqual(err2["type"], "error")
                self.assertEqual(err2["code"], "session_busy")
            finally:
                cli2.close()

            # ---- Unit 0: 1s PCM16@16kHz + JPEG -> listen ----
            pcm_1s = b"\x00\x01" * 16000
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8OLD_DROPPED\xff\xd9")
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8FRESH_JPEG_0\xff\xd9")
            cli.send_binary(bytes([BIN_TAG_AUDIO_PCM16]) + pcm_1s)

            u0 = cli.recv_json()
            self.assertEqual(u0["type"], "unit.state")
            self.assertEqual(u0["unit_index"], 0)
            self.assertEqual(u0["action"], "listen")
            for k in ("vision", "audio", "feed", "llm", "tts", "total"):
                self.assertIn(k, u0["timings_ms"])
            self.assertEqual(len(vision_calls), 1)
            self.assertEqual(len(omni.tts_calls), 0)

            # Verify Unit 0 used single merged 2-span SVE1 [(64,8,8), (10,10,1)] + Canvas M-RoPE SP3D
            unit0_feeds = [f for f in bridge.sfeeds if f["has_embeddings"]]
            self.assertEqual(len(unit0_feeds), 1)
            self.assertEqual(unit0_feeds[0]["sve_records"], [(64, 8, 8), (10, 10, 1)])
            self.assertEqual(len(unit0_feeds[0]["sp3d_spans"]), 1)
            sp0 = unit0_feeds[0]["sp3d_spans"][0]
            self.assertEqual(sp0.n, 66)
            self.assertEqual(sp0.after_pos, sp0.thw[0] + 9)

            # ---- Unit 1: 1s PCM16 + JPEG -> speak + adversarial TTS filter + tool.call ----
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8FRESH_JPEG_1\xff\xd9")
            cli.send_binary(bytes([BIN_TAG_AUDIO_PCM16]) + pcm_1s)

            u1_events: list[dict] = []
            u1_state = False
            u1_tts = False
            while not (u1_state and u1_tts):
                ev = cli.recv_json()
                u1_events.append(ev)
                if ev["type"] == "unit.state" and ev["unit_index"] == 1:
                    u1_state = True
                elif ev["type"] == "tts.codes" and ev["unit_index"] == 1:
                    u1_tts = True

            speak_deltas = [e["text"] for e in u1_events if e["type"] == "text.delta" and e["channel"] == "speak"]
            think_deltas = [e["text"] for e in u1_events if e["type"] == "text.delta" and e["channel"] == "think"]
            tts_events = [e for e in u1_events if e["type"] == "tts.codes"]
            tool_events = [e for e in u1_events if e["type"] == "tool.call"]

            self.assertEqual(speak_deltas, ["Hello", " world"])
            self.assertEqual(think_deltas, ["secret", "check weather"])
            self.assertEqual(len(tts_events), 1)
            self.assertEqual(len(tool_events), 1)
            self.assertEqual(tool_events[0]["name"], "get_weather")
            self.assertEqual(tool_events[0]["arguments"], {"city": "Tokyo"})

            # CRITICAL INVARIANT: single unit-batched TTS call with ONLY ordinary spoken tokens ("Hello", " world"),
            # first chunk max_audio_toks=DEFAULT_TTS_FIRST_AUDIO_TOKS & reset=True; NEVER <|speak|>, <think>, "secret",
            # </think>, <|chunk_eos|>, "check weather", or <tool_call>!
            self.assertEqual(len(omni.tts_calls), 1)
            self.assertEqual(omni.tts_calls[0]["token_ids"], [W["Hello"], W[" world"]])
            self.assertEqual(omni.tts_calls[0]["slots"], [4, 5])
            self.assertEqual(omni.tts_calls[0]["max_audio_toks"], DEFAULT_TTS_FIRST_AUDIO_TOKS)
            self.assertTrue(omni.tts_calls[0]["reset"])
            self.assertFalse(omni.tts_calls[0]["text_eos"])

            # ---- Unit 2: input.tool_result -> mid-flight control.barge_in ----
            cli.send_json({
                "type": "input.tool_result",
                "tool_call_id": tool_events[0]["tool_call_id"],
                "content": {"temp_c": 22},
            })

            # Wait for the 4th spoken token (" four") to arrive while mock SGEN pauses at wait_cancel_at=4
            seen_u2_speak: list[str] = []
            while len(seen_u2_speak) < 4:
                ev = cli.recv_json()
                if ev["type"] == "text.delta" and ev["unit_index"] == 2 and ev["channel"] == "speak":
                    seen_u2_speak.append(ev["text"])

            t_barge = time.monotonic()
            cli.send_json({"type": "control.barge_in", "played_ms": 250})
            ack = None
            while True:
                ev = cli.recv_json()
                if ev["type"] == "barge_in.ack":
                    ack = ev
                    break
            barge_ms = (time.monotonic() - t_barge) * 1000.0
            self.assertIsNotNone(ack)
            self.assertTrue(ack["restored"])
            self.assertGreater(ack["replayed_tokens"], 0)
            self.assertLess(ack["replayed_tokens"], 6)
            self.assertLess(barge_ms, 500.0)
            self.assertGreaterEqual(bridge.stop_calls, 1)
            self.assertGreaterEqual(omni.tts_resets, 1)
            self.assertTrue(any(name == "SRESTORE" and arg["tag"] == "pre_speak" for name, arg in bridge.calls))
            # Non-blocking barge_in.ack defers replay SFEED until recovery turn; send recovery input and verify replay prefix.
            feeds_at_ack = len(bridge.sfeeds)
            cli.send_json({"type": "input.text", "text": "ok"})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 3:
                    break
            recovery_ids = bridge.sfeeds[feeds_at_ack]["ids"]
            u3_start = recovery_ids.index(T["<unit>"])
            self.assertIn(T["<|turn_eos|>"], recovery_ids[:u3_start])

            # ---- Clean close ----
            cli.send_json({"type": "session.close"})
            closed = cli.recv_json()
            self.assertEqual(closed["type"], "session.closed")
        finally:
            cli.close()

        self._wait_duplex_idle()
        self.assertTrue(bridge.closed)
        self.assertTrue(omni.closed)
        self.assertFalse(bridge._temp_dir.exists())

    def test_abrupt_disconnect_releases_lease_and_cleans_resources(self):
        bridge = MockPolyDuplexBridge([], tok=self.tok)
        omni = MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        status, _, _ = cli.upgrade("/v1/realtime")
        self.assertEqual(status, 101)
        cli.send_json({"type": "session.start", "input_mode": "text"})
        self.assertEqual(cli.recv_json()["type"], "session.ready")
        self.assertTrue(is_duplex_active(self.svc))

        # Abruptly drop TCP socket without sending WS Close or session.close.
        cli.close()

        self._wait_duplex_idle()
        self.assertTrue(bridge.closed)
        self.assertTrue(omni.closed)
        self.assertFalse(bridge._temp_dir.exists())

        # Verify HTTP inference works again immediately after lease release.
        st_code, _, body = self._http_call(
            "POST",
            "/v1/chat/completions",
            body={"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_code, 200, body)

    def test_audio_only_batch_tts_28_then_25_no_empty_video_slot_no_non_spoken_and_no_ghost_commit(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (T["<|chunk_eos|>"], 4)]},
            {"tokens": [(W[" four"], 0), (W[" five"], 1), (T["<|chunk_eos|>"], 2)]},
            {"tokens": [(W[" six"], 0), (T["<|turn_eos|>"], 1)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = MockOmniSidecar(has_audio=True, has_tts=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni
        start = {"type": "session.start", "system_prompt": "You are a voice assistant.", "input_mode": "audio", "enable_thinking": False, "unit_samples": 16000, "unit_interval_ms": 5000}
        with self._ws_session(start) as cli:
            sys_ids = bridge.sfeeds[0]["ids"]
            self.assertEqual((sys_ids[0], sys_ids[-2:]), (self.tok.specials["<|im_start|>"], [self.tok.specials["<|im_end|>"], ord("\n")]))

            def _send_audio_unit(u_idx: int) -> list[dict]:
                cli.send_binary(bytes([BIN_TAG_AUDIO_PCM16]) + (b"\x00\x01" * 16000))
                cli.send_json({"type": "unit.commit"})
                evs, st, cd = [], False, False
                while not (st and cd):
                    ev = cli.recv_json()
                    evs.append(ev)
                    st = st or (ev["type"] == "unit.state" and ev["unit_index"] == u_idx)
                    cd = cd or (ev["type"] == "tts.codes" and ev["unit_index"] == u_idx)
                return evs

            _send_audio_unit(0)
            u0_feed = [f for f in bridge.sfeeds if f["has_embeddings"]][0]
            self.assertNotIn(T["<user_video_slot>"], u0_feed["ids"])
            self.assertNotIn(T["</user_video_slot>"], u0_feed["ids"])
            self.assertIn(T["<user_audio_slot>"], u0_feed["ids"])
            self.assertIn(T["</user_audio_slot>"], u0_feed["ids"])
            self.assertEqual(u0_feed["sve_records"], [(10, 10, 1)])
            # Non-EOS speaking unit defers [</ai_spoken_slot>, </unit>] into Unit 1's SFEED (no standalone close SFEED).
            self.assertIs(bridge.sfeeds[-1], u0_feed)
            self.assertEqual(len(omni.tts_calls), 1)
            self.assertEqual((omni.tts_calls[0]["token_ids"], omni.tts_calls[0]["slots"], omni.tts_calls[0]["max_audio_toks"], omni.tts_calls[0]["reset"], omni.tts_calls[0]["text_eos"]), ([W["one"], W[" two"], W[" three"]], [1, 2, 3], DEFAULT_TTS_FIRST_AUDIO_TOKS, True, False))

            cli.send_json({"type": "unit.commit"})
            time.sleep(0.05)
            _send_audio_unit(1)
            u1_feed = [f for f in bridge.sfeeds if f["has_embeddings"]][1]
            self.assertEqual(u1_feed["ids"][:3], [T["</ai_spoken_slot>"], T["</unit>"], T["<unit>"]])
            self.assertEqual(len(omni.tts_calls), 2)
            self.assertEqual((omni.tts_calls[1]["token_ids"], omni.tts_calls[1]["slots"], omni.tts_calls[1]["max_audio_toks"], omni.tts_calls[1]["reset"], omni.tts_calls[1]["text_eos"]), ([W[" four"], W[" five"]], [0, 1], DEFAULT_TTS_MAX_AUDIO_TOKS, False, False))

            u2_events = _send_audio_unit(2)
            self.assertEqual(bridge.sfeeds[-1]["ids"], [T["</ai_spoken_slot>"], T["</unit>"]])
            self.assertEqual(len(omni.tts_calls), 3)
            self.assertEqual((omni.tts_calls[2]["token_ids"], omni.tts_calls[2]["max_audio_toks"], omni.tts_calls[2]["reset"], omni.tts_calls[2]["text_eos"]), ([W[" six"]], DEFAULT_TTS_FINAL_AUDIO_TOKS, False, True))
            self.assertTrue(any(e["type"] == "turn.eos" and e["unit_index"] == 2 for e in u2_events))

            cli.send_json({"type": "unit.commit"})
            time.sleep(0.05)
        self.assertEqual((len([c for c in bridge.calls if c[0] == "SGEN"]), len(omni.audio_calls)), (3, 3))

    # ---- Regression tests for P0-1..3 and P1-1..6 ----

    def test_p0_1_slow_writer_timeout_and_nonblocking_close_no_deadlock(self):
        def _shrink(*socks: socket.socket) -> None:
            for s in socks:
                for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                    try:
                        s.setsockopt(socket.SOL_SOCKET, opt, 4096)
                    except OSError:
                        pass

        # Case A: write timeout fires cleanly on a stalled peer whose receive buffer is never drained.
        s_srv, s_cli = socket.socketpair()
        try:
            _shrink(s_srv, s_cli)
            ws = WsConnection(s_srv, keepalive_s=0, write_timeout_s=0.15)
            t0 = time.monotonic()
            with self.assertRaises(WsClosed):
                for _ in range(64):
                    ws.send_binary(b"X" * 262144)
            self.assertLess(time.monotonic() - t0, 1.5)
            self.assertTrue(ws.closed)
            ws.close()
        finally:
            s_srv.close()
            s_cli.close()

        # Case B: close() from another thread never deadlocks on _send_lock held by a blocked writer.
        s_srv2, s_cli2 = socket.socketpair()
        try:
            _shrink(s_srv2, s_cli2)
            ws2 = WsConnection(s_srv2, keepalive_s=0, write_timeout_s=5.0)
            writer_exc: list[BaseException] = []

            def _writer() -> None:
                try:
                    for _ in range(64):
                        ws2.send_binary(b"Y" * 262144)
                except BaseException as exc:
                    writer_exc.append(exc)

            wt = threading.Thread(target=_writer, daemon=True)
            wt.start()
            time.sleep(0.05)
            t0 = time.monotonic()
            ws2.close(1000, "abort slow peer")
            wt.join(timeout=1.5)
            self.assertLess(time.monotonic() - t0, 1.5)
            self.assertFalse(wt.is_alive())
            self.assertTrue(writer_exc and isinstance(writer_exc[0], WsClosed))
        finally:
            s_srv2.close()
            s_cli2.close()

    def test_p0_2_lease_blocks_idle_unload_http_toctou_and_control_routes(self):
        # 1. In-flight HTTP admission blocks acquire_duplex_lease atomically (no TOCTOU).
        self.assertTrue(enter_http_admission(self.svc))
        self.assertFalse(acquire_duplex_lease(self.svc))
        leave_http_admission(self.svc)
        self.assertTrue(acquire_duplex_lease(self.svc))
        self.assertFalse(enter_http_admission(self.svc))
        self.assertGreater(self.svc.status["busy"], 0)
        self.assertIsNotNone(self.svc.last_request_at)
        release_duplex_lease(self.svc)
        self.assertFalse(self.svc.status["busy"])

        # 2. While a real duplex session is active: idle_unload is blocked and control POST routes return 503.
        unloaded_called = []
        self.svc.engine.unload = lambda: unloaded_called.append(True)
        self.svc.engine.alive = lambda: True

        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([], tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text"}):
            self.assertGreater(self.svc.status["busy"], 0)
            self.assertEqual(self.svc.unload(idle_for=0.0), "busy")
            self.assertEqual(unloaded_called, [])
            for ctrl_path in ("/unload", "/load", "/v1/unload", "/v1/load", "/v1/vram", "/v1/cache/flush", "/slots/0?action=save", "/api/models/unload"):
                code, hdrs, body = self._http_call("POST", ctrl_path, body={})
                self.assertEqual(code, 503, f"{ctrl_path}: {body}")
                self.assertEqual({k.lower(): v for k, v in hdrs.items()}.get("retry-after"), "1")
            self.assertEqual(self._http_call("GET", "/status")[0], 200)
            self.assertEqual(self._http_call("GET", "/v1/models")[0], 200)
        self.assertFalse(self.svc.status["busy"])

    def test_p0_3_omni_timeout_lockfree_close_and_sclose_failure_reset(self):
        if os.name != "nt":
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                fake_audio = td_path / "audio.gguf"
                fake_audio.write_bytes(b"\x00" * 16)
                hang_exe = _write_fake_omni_exe(
                    td_path,
                    "import sys, time\n"
                    "print('READY audio=1 tts=0 t2w=0 backend=cpu', flush=True)\n"
                    "for raw in sys.stdin:\n"
                    "    if raw.strip().startswith('AUDIO_ENCODE'):\n"
                    "        time.sleep(30)\n",
                )

                # Case A: strict timeout_s fires quickly and kills hung child.
                omni_t = OmniSidecarClient(hang_exe, fake_audio, None, timeout_s=0.25)
                try:
                    t0 = time.monotonic()
                    with self.assertRaises(DuplexTimeoutError):
                        omni_t.audio_encode(b"\x00" * 6400, reset=True)
                    self.assertLess(time.monotonic() - t0, 1.5)
                finally:
                    omni_t.close()

                # Case B: close() from another thread unblocks a hung readline() without lock deadlock.
                omni_c = OmniSidecarClient(hang_exe, fake_audio, None, timeout_s=10.0)
                err_box: list[BaseException] = []

                def _caller() -> None:
                    try:
                        omni_c.audio_encode(b"\x00" * 6400, reset=True)
                    except BaseException as exc:
                        err_box.append(exc)

                th = threading.Thread(target=_caller, daemon=True)
                th.start()
                time.sleep(0.1)
                t0 = time.monotonic()
                omni_c.close()
                th.join(timeout=2.0)
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertFalse(th.is_alive())
                self.assertTrue(err_box)

        # Case C: failed sclose() prefers unload() over close() on underlying engine (so next HTTP auto-restarts).
        eng_ops: list[str] = []
        self.svc.engine.unload = lambda: eng_ops.append("unload")
        self.svc.engine.close = lambda: eng_ops.append("close")
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([], tok=self.tok, fail_sclose=True)
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text"}):
            pass
        self.assertEqual(eng_ops, ["unload"])

    def test_p1_1_per_unit_bargein_preserves_prior_unit_and_non_speaking_closes_slot(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script_a = [
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|chunk_eos|>"], 2)]},
            {"tokens": [(T["<tool_call>"], None), (W['{"name":"get_weather","arguments":{"city":"Tokyo"}}'], None), (T["</tool_call>"], None), (T["<|non_spoken_eos|>"], None)]},
            {"tokens": [(W["one"], 0), (W[" two"], 1), (W[" three"], 2), (W[" four"], 3)], "wait_cancel_at": 2},
            {"tokens": [(T["<|listen|>"], 0)]},
            {"tokens": [(T["<|no_action|>"], None)]},
        ]
        bridge_a = MockPolyDuplexBridge(script_a, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_a
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=True)
        with self._ws_session({"type": "session.start", "input_mode": "text", "tools": [{"name": "get_weather"}], "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "weather?"})
            tool_call_id = None
            while True:
                ev = cli.recv_json()
                if ev["type"] == "tool.call":
                    tool_call_id = ev["tool_call_id"]
                if ev["type"] == "unit.state" and ev["unit_index"] == 0:
                    break
            unit0_end_pos = bridge_a.pos
            self.assertIsNotNone(tool_call_id)
            cli.send_json({"type": "input.tool_result", "tool_call_id": tool_call_id, "content": {"temp": 20}})
            got_u1 = 0
            while got_u1 < 2:
                ev = cli.recv_json()
                got_u1 += int(ev["type"] == "text.delta" and ev["unit_index"] == 1 and ev["channel"] == "speak")
            feeds_before_barge = len(bridge_a.sfeeds)
            cli.send_json({"type": "control.barge_in", "played_ms": 100})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "barge_in.ack":
                    self.assertTrue(ev["restored"])
                    break
            self.assertEqual((len(bridge_a.restored_positions), bridge_a.restored_positions[0][0]), (1, "pre_speak"))
            self.assertGreater(bridge_a.restored_positions[0][1], unit0_end_pos)
            # Non-blocking barge_in.ack defers replay SFEED to recovery turn.
            self.assertEqual(len(bridge_a.sfeeds), feeds_before_barge)
            cli.send_json({"type": "input.text", "text": "recover"})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 2:
                    break
            rec_ids = bridge_a.sfeeds[feeds_before_barge]["ids"]
            replay_ids = rec_ids[: rec_ids.index(T["<unit>"])]
            self.assertNotIn(T["<|speak|>"], replay_ids)
            self.assertEqual(replay_ids[-1], T["</unit>"])

        # Case B: Non-speaking barge-in while paused inside sgen_ns defers closing </ai_non_spoken_slot></unit> to next unit.
        ns_entered = threading.Event()
        bridge_b = MockPolyDuplexBridge(
            [
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [], "wait_cancel_at": 0, "entered_event": ns_entered},
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [(T["<|no_action|>"], None)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge_b
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text", "enable_thinking": True, "unit_interval_ms": 5000}) as cli2:
            cli2.send_json({"type": "input.text", "text": "hi"})
            self.assertTrue(ns_entered.wait(timeout=2.0))
            feeds_before_ns_barge = len(bridge_b.sfeeds)
            cli2.send_json({"type": "control.barge_in", "played_ms": 0})
            ack = cli2.recv_json()
            self.assertEqual((ack["type"], ack["restored"]), ("barge_in.ack", False))
            self.assertEqual(len(bridge_b.sfeeds), feeds_before_ns_barge)
            cli2.send_json({"type": "input.text", "text": "next"})
            while True:
                ev = cli2.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 1:
                    break
            rec_b = bridge_b.sfeeds[feeds_before_ns_barge]["ids"]
            self.assertEqual(rec_b[: rec_b.index(T["<unit>"])], [T["</ai_non_spoken_slot>"], T["</unit>"]])

    def test_p1_2_and_p1_3_non_spoken_dedup_close_and_ring_clamp(self):
        T = resolve_duplex_tokens(self.tok)
        script = [
            {"tokens": [(T["<|listen|>"], 0)]}, {"tokens": [(T["</ai_non_spoken_slot>"], None)]},
            {"tokens": [(T["<|listen|>"], 0)]}, {"tokens": [(T["</unit>"], None)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok, ring_slots=64)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        start = {"type": "session.start", "input_mode": "text", "enable_thinking": True, "max_spoken_tokens_per_unit": 128, "unit_interval_ms": 5000}
        with self._ws_session(start) as cli:
            cli.send_json({"type": "input.text", "text": "u0"})
            self.assertEqual(cli.recv_json()["unit_index"], 0)
            self.assertEqual(bridge.sfeeds[-1]["ids"], [T["</unit>"]])
            feeds_before_u1 = len(bridge.sfeeds)
            cli.send_json({"type": "input.text", "text": "u1"})
            self.assertEqual(cli.recv_json()["unit_index"], 1)
            self.assertEqual(len(bridge.sfeeds) - feeds_before_u1, 2)
            spoken_sgens = [arg for name, arg in bridge.calls if name == "SGEN" and arg["hidden"]]
            self.assertTrue(spoken_sgens and all(g["max_new"] == 64 for g in spoken_sgens))

    def test_p1_4_percent_encode_paths_with_spaces(self):
        sent_poly: list[str] = []
        lines_q: queue.Queue[str] = queue.Queue()

        def fake_send(line: str) -> None:
            sent_poly.append(line)
            if line.startswith("SOPEN "):
                lines_q.put("SOPENED pos=0 embd=8 state_bytes=64 ring=64")
            elif line.startswith("SFEED "):
                lines_q.put("SFEED_DONE pos=1 ms=0.1")
            elif line == "SCLOSE":
                lines_q.put("SCLOSED")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            space_dir = td_path / "space dir"
            space_dir.mkdir()
            bridge = PolyDuplexBridge(SimpleNamespace(_send=fake_send, lines=lines_q))
            bridge._temp_dir = space_dir
            bridge.sopen()
            bridge.sfeed([1], embeddings=space_dir / "my unit.sve", image_pad=248077)
            bridge.sclose()
            self.assertTrue(any("hidden_shm=" in c and "%20" in c and " " not in c.split("hidden_shm=")[1] for c in sent_poly))
            self.assertTrue(any("emb=file:" in c and "my%20unit.sve" in c for c in sent_poly))

            # Verify OmniSidecarClient percent-encodes paths with spaces in AUDIO_ENCODE and TTS_STEP.
            seen_cmds = td_path / "seen.txt"
            fake_audio = td_path / "audio.gguf"
            fake_tts = td_path / "tts.gguf"
            hidden_bin = space_dir / "hidden file.bin"
            for p in (fake_audio, fake_tts, hidden_bin):
                p.write_bytes(b"\x00" * 16)
            fake_omni = _write_fake_omni_exe(
                td_path,
                "import sys, urllib.parse\n"
                "print('READY audio=1 tts=1 t2w=0 backend=cpu', flush=True)\n"
                "for raw in sys.stdin:\n"
                "    s = raw.strip()\n"
                "    if not s: continue\n"
                f"    with open({str(seen_cmds)!r}, 'a', encoding='utf-8') as f: f.write(s + '\\n')\n"
                "    toks = s.split()\n"
                "    if toks[0] == 'AUDIO_ENCODE':\n"
                "        out_p = urllib.parse.unquote(toks[3])\n"
                "        open(out_p, 'wb').write(b'SVE1')\n"
                "        print('AUDIO_OK tokens=10 kv_len=50 ms=1.0', flush=True)\n"
                "    elif toks[0] == 'TTS_STEP':\n"
                "        print('TTS_OK count=1 eos=0 ms=1.0 codes=7', flush=True)\n"
                "    elif toks[0] == 'QUIT':\n"
                "        print('BYE', flush=True); break\n",
            )
            omni = OmniSidecarClient(fake_omni, fake_audio, fake_tts)
            omni._work_dir = space_dir / "sub dir"
            omni._work_dir.mkdir(parents=True, exist_ok=True)
            try:
                omni.audio_encode(b"\x00" * 6400, reset=True)
                omni.tts_step(hidden_bin, [0], [42], max_audio_toks=25, reset=True)
            finally:
                omni.close()
            logged = seen_cmds.read_text(encoding="utf-8").splitlines()
            aud_line = next(l for l in logged if l.startswith("AUDIO_ENCODE "))
            tts_line = next(l for l in logged if l.startswith("TTS_STEP "))
            self.assertEqual(len(aud_line.split()), 5)
            self.assertIn("%20", aud_line)
            self.assertEqual(len(tts_line.split()), 7)
            self.assertIn("hidden%20file.bin", tts_line)

    def test_p1_5_subprotocol_strict_rfc6455_and_trusted_origin(self):
        # 1. Without api_key, configured trusted_origins passes while unknown Origin stays 403.
        self.svc.trusted_origins = ["https://app.example"]
        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            st, _, _ = cli.upgrade("/v1/realtime", headers={"Origin": "https://app.example"})
            self.assertEqual(st, 101)
            cli.send_json({"type": "session.close"})
            self.assertEqual(cli.recv_json()["type"], "session.closed")
        finally:
            cli.close()
        self._wait_duplex_idle()

        cli_bad = _RawWsClient("127.0.0.1", self.port)
        try:
            st_bad, _, _ = cli_bad.upgrade("/v1/realtime", headers={"Origin": "https://evil.example"})
            self.assertEqual(st_bad, 403)
        finally:
            cli_bad.close()

        # 2. With api_key, offering ONLY `bearer.<key>` (without `polystrata.v1`) authenticates
        #    and does NOT echo an unoffered Sec-WebSocket-Protocol header (RFC 6455 §4.1).
        self.svc.api_key = "sk-only-bearer-proto"
        cli_b = _RawWsClient("127.0.0.1", self.port)
        try:
            st_b, hdrs_b, _ = cli_b.upgrade(
                "/v1/realtime",
                headers={"Sec-WebSocket-Protocol": "bearer.sk-only-bearer-proto"},
            )
            self.assertEqual(st_b, 101)
            self.assertNotIn("sec-websocket-protocol", hdrs_b)
            self.assertNotIn("sk-only-bearer-proto", json.dumps(hdrs_b))
            cli_b.send_json({"type": "session.close"})
            self.assertEqual(cli_b.recv_json()["type"], "session.closed")
        finally:
            cli_b.close()
        self._wait_duplex_idle()

    def test_p1_6_sgen_engine_eof_fails_immediately_not_30s(self):
        lines_q: queue.Queue[str | None] = queue.Queue()

        def fake_send(line: str) -> None:
            if line.startswith("SGEN "):
                lines_q.put(None)  # Immediate EOF / engine crash

        bridge = PolyDuplexBridge(SimpleNamespace(_send=fake_send, lines=lines_q), timeout_s=30.0)
        t0 = time.monotonic()
        with self.assertRaises(DuplexProtocolError) as ctx:
            bridge.sgen(8, hidden=True)
        self.assertNotIsInstance(ctx.exception, DuplexTimeoutError)
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_between_unit_playback_window_bargein_restores_and_respects_tool_call(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script1 = [
            {"tokens": [
                (T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3),
                (W[" four"], 4), (W[" five"], 5), (W[" six"], 6), (T["<|chunk_eos|>"], 7),
            ]},
            {"tokens": [(T["<|listen|>"], 0)]},
        ]
        bridge1 = MockPolyDuplexBridge(script1, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge1
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=True)
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "tell me a story"})
            u0_state = False
            u0_tts = 0
            while not (u0_state and u0_tts == 2):
                ev = cli.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 0:
                    self.assertEqual(ev["action"], "speak")
                    u0_state = True
                elif ev["type"] == "tts.codes" and ev["unit_index"] == 0:
                    u0_tts += 1
            feeds_before_barge1 = len(bridge1.sfeeds)
            cli.send_json({"type": "control.barge_in", "played_ms": 300})
            ack = cli.recv_json()
            self.assertEqual((ack["type"], ack["restored"]), ("barge_in.ack", True))
            self.assertTrue(0 < ack["replayed_tokens"] < 6)
            self.assertEqual(bridge1.restored_positions, [("pre_speak", bridge1.restored_positions[0][1])])
            # Deferred speaking-unit close was discarded before SRESTORE, and replay is deferred until recovery turn.
            self.assertEqual(len(bridge1.sfeeds), feeds_before_barge1)
            cli.send_json({"type": "input.text", "text": "next"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            rec1 = bridge1.sfeeds[feeds_before_barge1]["ids"]
            replay = rec1[: rec1.index(T["<unit>"])]
            self.assertEqual(replay[0], T["<|speak|>"])
            self.assertEqual(replay[-3:], [T["<|turn_eos|>"], T["</ai_spoken_slot>"], T["</unit>"]])

        script2 = [
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (W[" world"], 2), (T["<|chunk_eos|>"], 3)]},
            {"tokens": [(T["<tool_call>"], None), (W['{"name":"get_weather","arguments":{"city":"Tokyo"}}'], None), (T["</tool_call>"], None), (T["<|non_spoken_eos|>"], None)]},
        ]
        bridge2 = MockPolyDuplexBridge(script2, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge2
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=True)
        with self._ws_session({"type": "session.start", "input_mode": "text", "tools": [{"name": "get_weather"}], "unit_interval_ms": 5000}) as cli2:
            cli2.send_json({"type": "input.text", "text": "weather?"})
            u0_state2 = u0_tts2 = False
            while not (u0_state2 and u0_tts2):
                ev = cli2.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 0:
                    u0_state2 = True
                elif ev["type"] == "tts.codes" and ev["unit_index"] == 0:
                    u0_tts2 = True
            cli2.send_json({"type": "control.barge_in", "played_ms": 300})
            ack2 = cli2.recv_json()
            self.assertEqual((ack2["type"], ack2["restored"], bridge2.restored_positions), ("barge_in.ack", False, []))

    # ---- Phase 3B Token2Wav 24 kHz streaming regressions ----

    def test_p3b_discover_t2w_dir_complete_and_partial(self):
        required = ("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf", "prompt_cache.gguf")
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td)
            llm_gguf = model_dir / "minicpmo.gguf"
            llm_gguf.write_bytes(b"GGUF")
            fake_svc = SimpleNamespace(engine=SimpleNamespace(exe=None, args=[str(llm_gguf)]), config_path=None)

            # Backward-compat 4-tuple check + missing t2w dir returns None.
            self.assertEqual(len(discover_omni_paths(fake_svc)), 4)
            self.assertIsNone(discover_t2w_dir(fake_svc))

            # Partial dir (4 of 5 files) must degrade to None.
            t2w_dir = model_dir / "token2wav-gguf"
            t2w_dir.mkdir()
            for fn in required[:-1]:
                (t2w_dir / fn).write_bytes(b"GGUF")
            self.assertIsNone(discover_t2w_dir(fake_svc))

            # Complete 5-file dir is discovered cleanly.
            (t2w_dir / required[-1]).write_bytes(b"GGUF")
            self.assertEqual(discover_t2w_dir(fake_svc), t2w_dir)

    def test_p3b_omni_sidecar_t2w_step_percent_encode_and_atomic_reset(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            t2w_dir = td_path / "t2w dir" / "token2wav-gguf"
            t2w_dir.mkdir(parents=True)
            seen_cmds = td_path / "t2w_cmds.txt"
            fake_omni = _write_fake_omni_exe(
                td_path,
                "import struct, sys, urllib.parse\n"
                "assert '--t2w-dir' in sys.argv, sys.argv\n"
                "t2w_flag = '0' if 'degrade' in sys.argv[sys.argv.index('--t2w-dir') + 1] else '1'\n"
                "print(f'READY audio=0 tts=0 t2w={t2w_flag} backend=cpu', flush=True)\n"
                "for raw in sys.stdin:\n"
                "    s = raw.strip()\n"
                "    if not s: continue\n"
                f"    with open({str(seen_cmds)!r}, 'a', encoding='utf-8') as f: f.write(s + '\\n')\n"
                "    toks = s.split()\n"
                "    if toks[0] == 'T2W_STEP':\n"
                "        out_p = urllib.parse.unquote(toks[2])\n"
                "        n_samp = 480 if toks[1] == '-' else 960\n"
                "        open(out_p, 'wb').write(struct.pack('<h', 77) * n_samp)\n"
                "        print(f'T2W_OK samples={n_samp} sr=24000 ms=2.10', flush=True)\n"
                "    elif toks[0] == 'T2W_RESET':\n"
                "        print('T2W_RESET_OK', flush=True)\n"
                "    elif toks[0] == 'QUIT':\n"
                "        print('BYE', flush=True); break\n",
            )

            omni = OmniSidecarClient(fake_omni, t2w_dir=t2w_dir)
            work_sub = td_path / "work space"
            work_sub.mkdir()
            omni._work_dir = work_sub
            try:
                self.assertTrue(omni.has_t2w)
                pcm, n_samp, ms = omni.t2w_step([10, -1, 20], final=False, flush=True, reset=True)
                self.assertEqual(n_samp, 960)
                self.assertEqual(len(pcm), 960 * 2)
                self.assertAlmostEqual(ms, 2.1, places=1)
                self.assertEqual(list(work_sub.glob("*.pcm16")), [])

                # Atomic barge-in reset + flush_pending_tts_reset sends T2W_RESET; final=1 empty codes uses '-'.
                omni.request_t2w_reset()
                omni.flush_pending_tts_reset()
                pcm2, n_samp2, _ = omni.t2w_step([], final=True, flush=True, reset=False)
                self.assertEqual(n_samp2, 480)
                self.assertEqual(len(pcm2), 480 * 2)
            finally:
                omni.close()

            logged = seen_cmds.read_text(encoding="utf-8").splitlines()
            self.assertIn("T2W_RESET", logged)
            step1 = next(l for l in logged if l.startswith("T2W_STEP 10,20 "))
            step2 = next(l for l in logged if l.startswith("T2W_STEP - "))
            self.assertIn("%20", step1)
            self.assertIn("final=0 flush=1 reset=1", step1)
            self.assertIn("final=1 flush=1 reset=0", step2)

            # Sidecar returning READY t2w=0 degrades has_t2w cleanly to False.
            deg_dir = td_path / "degrade"
            deg_dir.mkdir()
            omni_deg = OmniSidecarClient(fake_omni, t2w_dir=deg_dir)
            try:
                self.assertEqual(omni_deg.t2w_step([1, 2]), (b"", 0, 0.0))
                self.assertFalse(omni_deg.has_t2w)
            finally:
                omni_deg.close()

    def test_p3b_e2e_realtime_t2w_binary_audio_and_bargein_reset(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (W[" world"], 2), (T["<|chunk_eos|>"], 3)]},
            {"tokens": [(W["one"], 0), (W[" two"], 1), (W[" three"], 2)], "wait_cancel_at": 2},
            {"tokens": [(T["<|speak|>"], 0), (W[" four"], 1), (T["<|turn_eos|>"], 2)]},
        ]
        omni = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni
        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime")[0], 101)
            cli.send_json({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000})
            ready = cli.recv_json()
            self.assertEqual((ready["type"], ready["has_t2w"], ready["output_sample_rate"]), ("session.ready", True, OUTPUT_SAMPLE_RATE))

            def _drain_unit(u_idx: int) -> tuple[list[dict], list[bytes]]:
                js, bins, st, cd, au = [], [], False, False, False
                while not (st and cd and au and len(bins) >= 1):
                    kind, val = cli.recv_any()
                    if kind == "binary":
                        bins.append(val)  # type: ignore[arg-type]
                    else:
                        ev = val  # type: ignore[assignment]
                        js.append(ev)
                        if ev["type"] == "unit.state" and ev["unit_index"] == u_idx:
                            st = True
                        elif ev["type"] == "tts.codes" and ev["unit_index"] == u_idx:
                            cd = True
                        elif ev["type"] == "tts.audio" and ev["unit_index"] == u_idx:
                            au = True
                return js, bins

            cli.send_json({"type": "input.text", "text": "hello"})
            u0_json, u0_bin = _drain_unit(0)
            self.assertIn("t2w", next(e for e in u0_json if e["type"] == "unit.state")["timings_ms"])
            self.assertEqual(len([e for e in u0_json if e["type"] == "tts.codes"]), 1)
            aud0 = [e for e in u0_json if e["type"] == "tts.audio"]
            self.assertEqual(len(aud0), 1)
            self.assertEqual((aud0[0]["unit_index"], aud0[0]["seq"], aud0[0]["sample_rate"], aud0[0]["channels"], aud0[0]["eos"]), (0, 0, 24000, 1, False))
            self.assertEqual((len(u0_bin), struct.unpack_from("<BII", u0_bin[0], 0), len(u0_bin[0]) - 9), (1, (BIN_TAG_AUDIO_OUT, 0, 0), aud0[0]["samples"] * 2))
            self.assertEqual((omni.t2w_calls[0]["reset"], omni.t2w_calls[0]["final"]), (True, False))

            cli.send_json({"type": "input.text", "text": "more"})
            seen_u1_deltas = 0
            while seen_u1_deltas < 2:
                kind, val = cli.recv_any()
                self.assertEqual(kind, "json")
                if val["type"] == "text.delta" and val["unit_index"] == 1:  # type: ignore[index]
                    seen_u1_deltas += 1
            cli.send_json({"type": "control.barge_in", "played_ms": 100})
            while True:
                kind, val = cli.recv_any()
                self.assertEqual(kind, "json", "barge-in must not emit residual binary 0x11 audio")
                if val["type"] == "barge_in.ack":  # type: ignore[index]
                    self.assertTrue(val["restored"])  # type: ignore[index]
                    break
            self.assertGreaterEqual(omni.t2w_resets, 1)
            self.assertEqual(len(omni.t2w_calls), 1)

            cli.send_json({"type": "input.text", "text": "next"})
            u2_json, u2_bin = _drain_unit(2)
            aud2 = [e for e in u2_json if e["type"] == "tts.audio"]
            self.assertEqual((len(aud2), aud2[0]["seq"], aud2[0]["eos"]), (1, 1, True))
            self.assertEqual((len(u2_bin), struct.unpack_from("<BII", u2_bin[0], 0)), (1, (BIN_TAG_AUDIO_OUT, 2, 1)))
            self.assertEqual((omni.t2w_calls[1]["reset"], omni.t2w_calls[1]["final"], omni.tts_calls[1]["max_audio_toks"]), (True, True, DEFAULT_TTS_FINAL_AUDIO_TOKS))

            cli.send_json({"type": "session.close"})
            self.assertEqual(cli.recv_json()["type"], "session.closed")
        finally:
            cli.close()
        self._wait_duplex_idle()

    def test_p3b_bargein_during_t2w_step_thinking_mode_restores_and_no_spurious_reset(self):
        T = resolve_duplex_tokens(self.tok)
        W = self.tok.words

        t2w_entered = threading.Event()
        t2w_release = threading.Event()

        class BlockingT2wOmni(MockOmniSidecar):
            def __init__(self):
                super().__init__(has_audio=False, has_tts=True, has_t2w=True)
                self._ctrl_lock = threading.Lock()
                self._tts_req = False
                self._t2w_req = False
                self.reset_seen_in_flush: list[tuple[bool, bool]] = []

            def request_tts_reset(self) -> None:
                with self._ctrl_lock:
                    self._tts_req = True

            def request_t2w_reset(self) -> None:
                with self._ctrl_lock:
                    self._t2w_req = True

            def flush_pending_tts_reset(self) -> None:
                with self._ctrl_lock:
                    r_tts, r_t2w = self._tts_req, self._t2w_req
                    self._tts_req = False
                    self._t2w_req = False
                self.reset_seen_in_flush.append((r_tts, r_t2w))
                if r_tts:
                    self.tts_resets += 1
                if r_t2w:
                    self.t2w_resets += 1

            def t2w_step(self, codes, *, final: bool = False, flush: bool = True, reset: bool = False):
                if len(self.t2w_calls) == 0:
                    t2w_entered.set()
                    t2w_release.wait(timeout=3.0)
                return super().t2w_step(codes, final=final, flush=flush, reset=reset)

        # Unit 0: spoken emits <|turn_eos|> (enable_thinking=True -> would enter non-spoken slot if not early-exited!)
        # Unit 1: fresh turn spoken + non-spoken <|no_action|>
        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (W[" world"], 2), (T["<|turn_eos|>"], 3)]},
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (T["<|turn_eos|>"], 2)]},
            {"tokens": [(T["<|no_action|>"], None)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok)
        omni = BlockingT2wOmni()
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni

        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime")[0], 101)
            cli.send_json({
                "type": "session.start",
                "input_mode": "text",
                "enable_thinking": True,
                "async_acoustic": False,
                "unit_interval_ms": 5000,
            })
            self.assertEqual(cli.recv_json()["type"], "session.ready")

            # Unit 0 blocks inside t2w_step(); send barge-in while blocked, then release t2w_step().
            cli.send_json({"type": "input.text", "text": "speak now"})
            self.assertTrue(t2w_entered.wait(timeout=2.0))
            cli.send_json({"type": "control.barge_in", "played_ms": 0})
            time.sleep(0.03)
            t2w_release.set()

            u0_events: list[tuple[str, object]] = []
            while True:
                kind, val = cli.recv_any()
                u0_events.append((kind, val))
                if kind == "json" and val["type"] == "barge_in.ack":  # type: ignore[index]
                    self.assertTrue(val["restored"])  # type: ignore[index]
                    self.assertEqual(val["replayed_tokens"], 0)  # type: ignore[index]
                    break

            # Must NOT emit tts.audio, binary 0x11, spurious turn.eos, or spurious unit.state for interrupted Unit 0!
            self.assertEqual([k for k, _ in u0_events if k == "binary"], [])
            u0_types = [v["type"] for k, v in u0_events if k == "json"]  # type: ignore[index]
            for forbidden in ("tts.audio", "turn.eos", "unit.state"):
                self.assertNotIn(forbidden, u0_types)
            self.assertEqual(len(bridge.restored_positions), 1)
            self.assertEqual(bridge.restored_positions[0][0], "pre_speak")
            self.assertEqual(omni.reset_seen_in_flush, [(True, True)])
            self.assertEqual(omni.t2w_resets, 1)

            # Next turn synthesizes completely with NO late spurious extra reset.
            cli.send_json({"type": "input.text", "text": "next turn"})
            u1_json: list[dict] = []
            u1_bin: list[bytes] = []
            while True:
                kind, val = cli.recv_any()
                if kind == "binary":
                    u1_bin.append(val)  # type: ignore[arg-type]
                else:
                    ev = val  # type: ignore[assignment]
                    u1_json.append(ev)
                    if ev["type"] == "unit.state" and ev["unit_index"] == 1:
                        break
            self.assertEqual(len([e for e in u1_json if e["type"] == "tts.audio"]), 1)
            self.assertEqual(len([e for e in u1_json if e["type"] == "turn.eos"]), 1)
            self.assertEqual(len(u1_bin), 1)
            self.assertEqual(struct.unpack_from("<BII", u1_bin[0], 0), (BIN_TAG_AUDIO_OUT, 1, 0))
            self.assertEqual(omni.t2w_resets, 1)
            self.assertFalse(omni._t2w_req)

            cli.send_json({"type": "session.close"})
            self.assertEqual(cli.recv_json()["type"], "session.closed")
        finally:
            cli.close()
        self._wait_duplex_idle()

    # ---- Phase 3C stability, SSLIDE, frame dedup, dual-omni & async acoustic tests ----

    @contextlib.contextmanager
    def _ws_session(self, start_msg: dict, *, close_gracefully: bool = True):
        cli = _RawWsClient("127.0.0.1", self.port)
        try:
            self.assertEqual(cli.upgrade("/v1/realtime")[0], 101)
            cli.send_json(start_msg)
            self.assertEqual(cli.recv_json()["type"], "session.ready")
            yield cli
            if close_gracefully:
                cli.send_json({"type": "session.close"})
                self.assertEqual(cli.recv_json()["type"], "session.closed")
        finally:
            cli.close()
            self._wait_duplex_idle()

    def test_p3c_vision_shm_read_bytes_and_symmetric_retain_release(self):
        import os
        from multiprocessing.shared_memory import SharedMemory

        sve1, aud1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8), _make_sve1_bytes([(10, 10, 1)], n_embd=8)
        with tempfile.TemporaryDirectory() as td:
            aud_path = Path(td) / "aud.sve"
            aud_path.write_bytes(aud1)
            if os.name != "nt" and vision_shm.shm_available():
                shm = SharedMemory(name=f"sv3c_{os.getpid()}", create=True, size=len(sve1))
                entry = None
                try:
                    shm.buf[:len(sve1)] = sve1
                    entry = vision_shm.VisionShmEntry("/" + shm.name, len(sve1), "0123456789abcdef", 64)
                    self.assertEqual((entry.read_header(), entry.read_bytes(), _read_sve1_raw_bytes(entry)), (sve1[:20], sve1, sve1))
                    _, recs = merge_sve1_sources([(entry, True), (aud_path, False)], Path(td) / "merged.sve")
                    self.assertEqual(recs, [(64, 8, 8), (10, 10, 1)])
                    entry.nbytes = 0
                    self.assertEqual(entry.read_bytes(), b"")
                finally:
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        pass
                    if entry is not None:
                        entry.close()
                        with self.assertRaises(RuntimeError):
                            entry.read_bytes()
                    shm.close()

        class TrackingShmEntry:
            def __init__(self, data: bytes):
                self._data, self.refcount, self.retain_calls, self.release_calls, self.read_refcounts = data, 0, 0, 0, []

            def retain(self) -> None:
                self.refcount += 1
                self.retain_calls += 1

            def release(self) -> None:
                self.refcount -= 1
                self.release_calls += 1

            def read_bytes(self) -> bytes:
                self.read_refcounts.append(self.refcount)
                return self._data

        T = resolve_duplex_tokens(self.tok)
        good_entry, bad_entry = TrackingShmEntry(sve1), TrackingShmEntry(b"BAD!")
        entries = [good_entry, bad_entry]
        bridge = MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = lambda _jpg: (entries.pop(0), 64)
        with self._ws_session({"type": "session.start", "input_mode": "omni", "vision_dedup": False, "unit_interval_ms": 5000}, close_gracefully=False) as cli:
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8G\xff\xd9")
            cli.send_json({"type": "input.text", "text": "ok"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            self.assertEqual((good_entry.retain_calls, good_entry.release_calls, good_entry.refcount, good_entry.read_refcounts), (1, 1, 0, [1]))
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8B\xff\xd9")
            cli.send_json({"type": "input.text", "text": "boom"})
            self.assertEqual(cli.recv_json()["type"], "error")
            self.assertEqual((bad_entry.retain_calls, bad_entry.release_calls, bad_entry.refcount), (1, 1, 0))
            self.assertEqual(list(bridge._temp_dir.glob("*.sve")), [])

    def test_p3c_elastic_vision_auto_restart_before_encode(self):
        T = resolve_duplex_tokens(self.tok)
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)

        class ElasticVisionStub:
            def __init__(self):
                self._alive, self.events = False, []

            def alive(self) -> bool:
                return self._alive

            def restart(self) -> None:
                self.events.append("restart")
                self._alive = True

            def encode(self, _jpeg_bytes: bytes):
                assert self._alive, "restart() must be called before encode()"
                self.events.append("encode")
                return (sve1, 64)

        ev_vision = ElasticVisionStub()
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = ev_vision
        with self._ws_session({"type": "session.start", "input_mode": "omni", "unit_interval_ms": 5000}) as cli:
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8FRAME\xff\xd9")
            cli.send_json({"type": "input.text", "text": "see"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            self.assertEqual(ev_vision.events, ["restart", "encode"])

    def test_p3c_frame_dedup_filter_and_bargein_reset(self):
        slot = LatestFrameSlot()
        slot.put(b"stale", ts_mono=100.0)
        self.assertIsNone(slot.take(max_age_s=2.5, now=103.0))
        self.assertEqual(slot.dropped_stale, 1)

        dedup = FrameDedupFilter(enabled=True, keyframe_interval_s=5.0, min_interval_ms=800, diff_threshold=0.015)
        self.assertTrue(dedup.should_accept(b"FRAME_A", now=10.0))
        self.assertFalse(dedup.should_accept(b"FRAME_A", now=11.0))
        self.assertFalse(dedup.should_accept(b"FRAME_B", now=10.5))
        self.assertTrue(dedup.should_accept(b"FRAME_B", now=11.0))
        self.assertTrue(dedup.should_accept(b"FRAME_B", now=16.0))
        dedup.reset()
        self.assertTrue(dedup.should_accept(b"FRAME_B", now=16.1))

        T = resolve_duplex_tokens(self.tok)
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)
        vision_calls: list[bytes] = []
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}] * 3, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = lambda jpg: (vision_calls.append(jpg) or sve1, 64)
        with self._ws_session({"type": "session.start", "input_mode": "omni", "vision_dedup": True, "unit_interval_ms": 5000}) as cli:
            for tag, skipped, n_vis in (("u0", False, 1), ("u1", True, 1)):
                cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8SAME\xff\xd9")
                cli.send_json({"type": "input.text", "text": tag})
                self.assertEqual(cli.recv_json()["vision_dedup_skipped"], skipped)
                self.assertEqual(len(vision_calls), n_vis)
            cli.send_json({"type": "control.barge_in", "played_ms": 0})
            self.assertEqual(cli.recv_json()["type"], "barge_in.ack")
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8SAME\xff\xd9")
            cli.send_json({"type": "input.text", "text": "u2"})
            self.assertFalse(cli.recv_json()["vision_dedup_skipped"])
            self.assertEqual(len(vision_calls), 2)

    def test_p3c_canvas_compact_and_auto_sslide_monotonic_sp3d(self):
        lines_q: queue.Queue[str] = queue.Queue()

        def fake_send(line: str) -> None:
            if line.startswith("SOPEN "):
                lines_q.put("SOPEN_OK pos=0 embd=16 ring=64 max_ctx=2048")
            elif line == "SSLIDE keep=20 drop_end=120":
                lines_q.put("SSLIDE_DONE pos=420 dropped=100 ms=1.25")
            elif line.startswith("SSLIDE "):
                lines_q.put("SERR invalid slide")
            elif line == "SCLOSE":
                lines_q.put("SCLOSED")

        wire_bridge = PolyDuplexBridge(SimpleNamespace(_send=fake_send, lines=lines_q))
        try:
            wire_bridge.sopen()
            self.assertEqual((wire_bridge.max_context, wire_bridge.n_embd), (2048, 16))
            self.assertEqual(wire_bridge.sslide(20, 120), (420, 100, 1.25))
            self.assertEqual(wire_bridge.pos, 420)
            with self.assertRaises(DuplexProtocolError):
                wire_bridge.sslide(20, 30)
        finally:
            wire_bridge.close()

        tr = DuplexCanvasTracker()
        tr.advance_linear(20)
        tr.add_vision_frame(8, 8)
        tr.advance_linear(14)
        b1 = tr.seq_pos
        tr.record_unit_boundary(b1)
        tr.add_vision_frame(8, 8)
        tr.advance_linear(14)
        tr.record_unit_boundary(tr.seq_pos)
        tr.snapshot("pre_speak")
        cur_before = tr.cursor
        self.assertEqual(tr.compact(20, b1), 80)
        self.assertEqual((tr.seq_pos, tr.cursor, tr.unit_boundaries), (100, cur_before, [100]))
        with self.assertRaises(KeyError):
            tr.restore("pre_speak")
        sp_after = tr.add_vision_frame(8, 8)
        self.assertEqual((sp_after.at, sp_after.thw[0]), (100, cur_before))

        T = resolve_duplex_tokens(self.tok)
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)
        bridge = MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}] * 9, tok=self.tok, max_context=1024)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = lambda _jpg: (sve1, 64)
        slid_events: list[dict] = []
        start_cfg = {
            "type": "session.start", "system_prompt": "Sys.", "input_mode": "omni", "vision_dedup": False,
            "kv_slide_enabled": True, "kv_slide_trigger_ratio": 0.50, "kv_slide_keep_ratio": 0.30, "unit_interval_ms": 5000,
        }
        with self._ws_session(start_cfg) as cli:
            for u in range(9):
                cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + f"\xff\xd8F{u}\xff\xd9".encode())
                cli.send_json({"type": "input.text", "text": f"m{u}"})
                while True:
                    ev = cli.recv_json()
                    if ev["type"] == "context.slid":
                        slid_events.append(ev)
                    elif ev["type"] == "unit.state" and ev["unit_index"] == u:
                        break

        self.assertGreaterEqual(len(slid_events), 1)
        kp, de, new_pos = bridge.sslides[0]
        self.assertEqual((slid_events[0]["keep_prefix"], slid_events[0]["drop_end"], slid_events[0]["pos"], slid_events[0]["dropped"]), (kp, de, new_pos, de - kp))
        self.assertTrue(kp < de and new_pos < 512)
        vis_feeds = [f for f in bridge.sfeeds if f["sp3d_spans"]]
        self.assertEqual(len(vis_feeds), 9)
        prev_after = -1
        for f in vis_feeds:
            sp = f["sp3d_spans"][0]
            self.assertGreaterEqual(sp.thw[0], prev_after)
            prev_after = sp.after_pos
        self.assertLess(vis_feeds[-1]["sp3d_spans"][0].at, sum(len(f["ids"]) for f in vis_feeds))

    def test_p3c_async_acoustic_overlap_and_atomic_turn_gen_bargein(self):
        self.assertIs(OmniCompanionBridge, OmniSidecarClient)
        self.assertTrue(callable(DuplexSessionHandler))
        with tempfile.TemporaryDirectory() as td:
            md = Path(td)
            exe = md / ("strata-omni.exe" if sys.platform == "win32" else "strata-omni")
            exe.write_bytes(b"bin")
            for sub, names in (("audio", ("a.gguf",)), ("tts", ("t.gguf", "projector.gguf")),
                               ("token2wav-gguf", ("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf", "prompt_cache.gguf"))):
                (md / sub).mkdir()
                for fn in names:
                    (md / sub / fn).write_bytes(b"G")
            (md / "llm.gguf").write_bytes(b"G")
            from unittest import mock

            with mock.patch("serve.server_parts.duplex_bridges._detect_cuda_total_mib", return_value=24576):
                o_aud, o_aco = split_audio_and_acoustic_bridges(
                    SimpleNamespace(engine=SimpleNamespace(exe=str(exe), args=[str(md / "llm.gguf")]), config_path=None)
                )
            self.assertIsNot(o_aud, o_aco)
            self.assertTrue(o_aud.has_audio and not o_aud.has_tts and not o_aud.has_t2w)
            self.assertTrue((not o_aco.has_audio) and o_aco.has_tts and o_aco.has_t2w)

        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        u0_in, u0_go = threading.Event(), threading.Event()
        u1_in, u1_go, u1_sgen = threading.Event(), threading.Event(), threading.Event()

        class OverlapOmni(MockOmniSidecar):
            def __init__(self):
                super().__init__(has_audio=False, has_tts=True, has_t2w=True)
                self.seen_priv, self.ops = [], []

            def tts_step(self, hidden_path, slots, token_ids, *, max_audio_toks=DEFAULT_TTS_MAX_AUDIO_TOKS, reset=False, text_eos=False):
                idx = len(self.tts_calls)
                self.ops.append(f"tts:{idx}")
                p = Path(str(hidden_path))
                self.seen_priv.append(p)
                assert p.is_file() and slots == [0], (p, slots)
                if idx == 0:
                    u0_in.set()
                    u0_go.wait(timeout=3.0)
                elif idx == 1:
                    u1_in.set()
                    u1_go.wait(timeout=3.0)
                return super().tts_step(hidden_path, slots, token_ids, max_audio_toks=max_audio_toks, reset=reset, text_eos=text_eos)

            def tts_reset(self) -> None:
                self.ops.append("tts_reset")
                super().tts_reset()

            def t2w_reset(self) -> None:
                self.ops.append("t2w_reset")
                super().t2w_reset()

        script = [
            {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (W[" world"], 2), (T["<|chunk_eos|>"], 3)]},
            {"tokens": [(W["one"], 4), (W[" two"], 5), (T["<|chunk_eos|>"], 6)], "entered_event": u1_sgen},
            {"tokens": [(T["<|speak|>"], 0), (W[" four"], 1), (T["<|turn_eos|>"], 2)]},
        ]
        bridge = MockPolyDuplexBridge(script, tok=self.tok, n_embd=8)
        omni = OverlapOmni()
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: omni
        try:
            with self._ws_session({"type": "session.start", "input_mode": "text", "async_acoustic": True, "unit_interval_ms": 5000}) as cli:
                cli.send_json({"type": "input.text", "text": "u0"})
                self.assertTrue(u0_in.wait(timeout=2.0))
                cli.send_json({"type": "input.text", "text": "u1"})
                self.assertTrue(u1_sgen.wait(timeout=2.0), "Unit 1 SGEN must overlap Unit 0 TTS+T2W")
                u0_go.set()
                self.assertTrue(u1_in.wait(timeout=2.0))
                cli.send_json({"type": "control.barge_in", "played_ms": 0})
                while True:
                    kind, val = cli.recv_any()
                    if kind == "json" and val["type"] == "barge_in.ack":  # type: ignore[index]
                        break
                u1_go.set()
                time.sleep(0.05)

                cli.send_json({"type": "input.text", "text": "u2"})
                post_json, post_bin = [], []
                u2_state = u2_codes = u2_audio = False
                while not (u2_state and u2_codes and u2_audio and len(post_bin) >= 1):
                    kind, val = cli.recv_any()
                    if kind == "binary":
                        post_bin.append(val)
                    else:
                        post_json.append(val)
                        if val["type"] == "unit.state" and val["unit_index"] == 2:  # type: ignore[index]
                            self.assertTrue(val["acoustic_queued"])  # type: ignore[index]
                            u2_state = True
                        elif val["type"] == "tts.codes" and val["unit_index"] == 2:  # type: ignore[index]
                            u2_codes = True
                        elif val["type"] == "tts.audio" and val["unit_index"] == 2:  # type: ignore[index]
                            u2_audio = True

                self.assertEqual([e for e in post_json if e["type"] in ("tts.codes", "tts.audio") and e["unit_index"] == 1], [])
                self.assertTrue(all(struct.unpack_from("<BII", bf, 0)[1] == 2 for bf in post_bin))
                self.assertLess(omni.ops.index("tts_reset"), omni.ops.index("tts:2"))
                self.assertLess(omni.ops.index("t2w_reset"), omni.ops.index("tts:2"))
                self.assertEqual(len(omni.seen_priv), 3)
                deadline = time.monotonic() + 1.0
                while any(pf.exists() for pf in omni.seen_priv) and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertTrue(all(not pf.exists() for pf in omni.seen_priv))
                self.assertEqual(list(bridge._temp_dir.glob("*.f32")), [])
        finally:
            u0_go.set()
            u1_go.set()

    def test_p3c_ttfa_first_tokens_burst_mode(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [{"tokens": [
            (T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3),
            (W[" four"], 4), (W[" five"], 5), (W[" six"], 6), (T["<|chunk_eos|>"], 7),
        ]}]
        omni = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni
        with self._ws_session({"type": "session.start", "input_mode": "text", "async_acoustic": True, "ttfa_first_tokens": 4, "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "count"})
            n_codes = n_audio = n_bin = 0
            got_state = False
            while not (got_state and n_codes == 2 and n_audio == 2 and n_bin == 2):
                kind, val = cli.recv_any()
                if kind == "binary":
                    n_bin += 1
                elif val["type"] == "unit.state" and val["unit_index"] == 0:  # type: ignore[index]
                    got_state = True
                elif val["type"] == "tts.codes" and val["unit_index"] == 0:  # type: ignore[index]
                    n_codes += 1
                elif val["type"] == "tts.audio" and val["unit_index"] == 0:  # type: ignore[index]
                    n_audio += 1
            self.assertEqual(len(omni.tts_calls), 2)
            self.assertEqual(omni.tts_calls[0]["token_ids"], [W["one"], W[" two"], W[" three"], W[" four"]])
            self.assertEqual((omni.tts_calls[0]["max_audio_toks"], omni.tts_calls[0]["reset"]), (DEFAULT_TTFA_BURST_AUDIO_TOKS, True))
            self.assertEqual(omni.tts_calls[1]["token_ids"], [W[" five"], W[" six"]])
            self.assertEqual((omni.tts_calls[1]["max_audio_toks"], omni.tts_calls[1]["reset"]), (DEFAULT_TTS_MAX_AUDIO_TOKS, False))

    def test_ttfa_default_early_burst_opt_out_and_no_dead_pre_unit_ssnap(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        script = [{"tokens": [
            (T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3),
            (W[" four"], 4), (W[" five"], 5), (W[" six"], 6), (T["<|chunk_eos|>"], 7),
        ]}]

        # 1. Default session.start (omitting ttfa_first_tokens) activates early burst at 4 spoken tokens
        #    with max_audio_toks == 16, calls ssnap("pre_speak"), and NEVER calls dead ssnap("pre_unit").
        bridge_def = MockPolyDuplexBridge(script, tok=self.tok)
        omni_def = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge_def
        self.svc._duplex_omni_factory = lambda _s: omni_def
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "count"})
            n_codes = n_audio = n_bin = 0
            got_state = False
            while not (got_state and n_codes == 2 and n_audio == 2 and n_bin == 2):
                kind, val = cli.recv_any()
                if kind == "binary":
                    n_bin += 1
                elif val["type"] == "unit.state" and val["unit_index"] == 0:  # type: ignore[index]
                    got_state = True
                elif val["type"] == "tts.codes" and val["unit_index"] == 0:  # type: ignore[index]
                    n_codes += 1
                elif val["type"] == "tts.audio" and val["unit_index"] == 0:  # type: ignore[index]
                    n_audio += 1
        self.assertEqual(len(omni_def.tts_calls), 2)
        self.assertEqual(omni_def.tts_calls[0]["token_ids"], [W["one"], W[" two"], W[" three"], W[" four"]])
        self.assertEqual((omni_def.tts_calls[0]["max_audio_toks"], omni_def.tts_calls[0]["reset"]), (16, True))
        self.assertEqual(omni_def.tts_calls[1]["token_ids"], [W[" five"], W[" six"]])
        self.assertEqual((omni_def.tts_calls[1]["max_audio_toks"], omni_def.tts_calls[1]["reset"]), (DEFAULT_TTS_MAX_AUDIO_TOKS, False))
        ssnap_tags = [args["tag"] for name, args in bridge_def.calls if name == "SSNAP"]
        self.assertEqual(ssnap_tags, ["pre_speak"])
        self.assertNotIn("pre_unit", ssnap_tags)

        # 2. Explicit ttfa_first_tokens=0 cleanly disables early burst (single TTS_STEP call for all 6 tokens).
        bridge_off = MockPolyDuplexBridge(script, tok=self.tok)
        omni_off = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge_off
        self.svc._duplex_omni_factory = lambda _s: omni_off
        with self._ws_session({"type": "session.start", "input_mode": "text", "ttfa_first_tokens": 0, "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "count"})
            n_codes = n_audio = n_bin = 0
            got_state = False
            while not (got_state and n_codes == 1 and n_audio == 1 and n_bin == 1):
                kind, val = cli.recv_any()
                if kind == "binary":
                    n_bin += 1
                elif val["type"] == "unit.state" and val["unit_index"] == 0:  # type: ignore[index]
                    got_state = True
                elif val["type"] == "tts.codes" and val["unit_index"] == 0:  # type: ignore[index]
                    n_codes += 1
                elif val["type"] == "tts.audio" and val["unit_index"] == 0:  # type: ignore[index]
                    n_audio += 1
        self.assertEqual(len(omni_off.tts_calls), 1)
        self.assertEqual(
            omni_off.tts_calls[0]["token_ids"],
            [W["one"], W[" two"], W[" three"], W[" four"], W[" five"], W[" six"]],
        )
        self.assertEqual((omni_off.tts_calls[0]["max_audio_toks"], omni_off.tts_calls[0]["reset"]), (DEFAULT_TTS_FIRST_AUDIO_TOKS, True))
        self.assertEqual([args["tag"] for name, args in bridge_off.calls if name == "SSNAP"], ["pre_speak"])

    def test_p3c_lease_defers_elastic_vision_unload_and_refreshes_last_image_at(self):
        self.assertEqual(self.svc._vision_deferred_depth, 0)
        self.assertTrue(acquire_duplex_lease(self.svc))
        self.assertEqual(self.svc._vision_deferred_depth, 1)
        release_duplex_lease(self.svc)
        release_duplex_lease(self.svc)
        self.assertEqual(self.svc._vision_deferred_depth, 0)

        T = resolve_duplex_tokens(self.tok)
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)
        self.svc.last_image_at = 0.0
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = lambda _jpg: (sve1, 64)
        with self._ws_session({"type": "session.start", "input_mode": "omni", "unit_interval_ms": 5000}) as cli:
            self.assertEqual(self.svc._vision_deferred_depth, 1)
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8IMG\xff\xd9")
            cli.send_json({"type": "input.text", "text": "ping"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            self.assertGreater(self.svc.last_image_at, 0.0)
        self.assertEqual(self.svc._vision_deferred_depth, 0)

    def test_p3c_sslide_protocol_error_disables_slide_without_worker_error(self):
        class RejectSlideBridge(MockPolyDuplexBridge):
            def __init__(self, script, *, tok):
                super().__init__(script, tok=tok, max_context=1024)
                self.slide_attempts = 0

            def sslide(self, keep_prefix: int, drop_end: int):
                self.slide_attempts += 1
                raise DuplexProtocolError("SSLIDE unsupported with --basinkv")

        T = resolve_duplex_tokens(self.tok)
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)
        bridge = RejectSlideBridge([{"tokens": [(T["<|listen|>"], 0)]}] * 9, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = lambda _jpg: (sve1, 64)
        cfg = {"type": "session.start", "system_prompt": "Sys.", "input_mode": "omni", "vision_dedup": False, "kv_slide_trigger_ratio": 0.50, "kv_slide_keep_ratio": 0.30, "unit_interval_ms": 5000}
        with self._ws_session(cfg) as cli:
            for u in range(9):
                cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + f"\xff\xd8B{u}\xff\xd9".encode())
                cli.send_json({"type": "input.text", "text": f"m{u}"})
                ev = cli.recv_json()
                self.assertEqual((ev["type"], ev["unit_index"]), ("unit.state", u))
        self.assertEqual(bridge.slide_attempts, 1)

    def test_p3c_stale_acoustic_error_dropped_and_bargein_ordering_drains_race_job(self):
        # 1. Stale cancelled acoustic job raising must NOT emit acoustic_error; reset flags set before Thread-3 wakes.
        entered, go = threading.Event(), threading.Event()
        ops: list[str] = []
        errors: list[Exception] = []

        class FailingOmni(MockOmniSidecar):
            def request_tts_reset(self): ops.append("req_tts")
            def request_t2w_reset(self): ops.append("req_t2w")
            def tts_reset(self): ops.append("tts_reset")
            def t2w_reset(self): ops.append("t2w_reset")
            def tts_step(self, hidden_path, slots, token_ids, *, max_audio_toks=DEFAULT_TTS_MAX_AUDIO_TOKS, reset=False, text_eos=False):
                if token_ids == [1]:
                    entered.set()
                    go.wait(timeout=2.0)
                    raise RuntimeError("stale boom")
                raise RuntimeError("live boom")

        worker = DuplexAcousticWorker(FailingOmni(has_audio=False, has_tts=True), send_json=lambda _p: None, send_binary=lambda _b: None, on_error=errors.append)
        worker.start()
        try:
            self.assertTrue(worker.enqueue(AcousticJob(gen=0, unit_index=0, tok_ids=[1], hidden_path=None, hidden_slots=[0], max_audio_toks=14, is_first_tts_chunk=True, is_turn_eos=False)))
            self.assertTrue(entered.wait(timeout=2.0))
            gen1 = worker.cancel_and_reset()
            go.set()
            self.assertTrue(worker.wait_idle(timeout=2.0))
            self.assertEqual(errors, [])
            self.assertLess(ops.index("req_tts"), ops.index("tts_reset"))
            self.assertLess(ops.index("req_t2w"), ops.index("t2w_reset"))
            # Live current-generation error still surfaces cleanly.
            self.assertTrue(worker.enqueue(AcousticJob(gen=gen1, unit_index=1, tok_ids=[2], hidden_path=None, hidden_slots=[0], max_audio_toks=14, is_first_tts_chunk=True, is_turn_eos=False)))
            self.assertTrue(worker.wait_idle(timeout=2.0))
            self.assertEqual([str(e) for e in errors], ["live boom"])
        finally:
            go.set()
            worker.stop()

        # 2. _trigger_barge_in_immediate sets _barge_in_event BEFORE cancel_and_reset; _execute_barge_in_worker drains race job before barge_in.ack.
        sent: list[dict] = []
        fake_ws = SimpleNamespace(closed=False, send_json=sent.append, send_binary=lambda _b: None, close=lambda *_a: None)
        bridge = MockPolyDuplexBridge([], tok=self.tok)
        runner = DuplexSessionHandler(fake_ws, self.svc, bridge=bridge, omni=MockOmniSidecar(has_audio=False, has_tts=True))
        observed: list[tuple[bool, bool]] = []
        orig_cancel = runner._acoustic.cancel_and_reset

        def spy_cancel() -> int:
            observed.append((runner._barge_in_event.is_set(), runner._unit_cancel.is_set()))
            return orig_cancel()

        runner._acoustic.cancel_and_reset = spy_cancel  # type: ignore[method-assign]
        runner._trigger_barge_in_immediate(50.0)
        self.assertEqual(observed, [(True, True)])
        gen_after_t1 = runner._acoustic.generation
        race_file = bridge.alloc_temp_file(".f32")
        race_file.write_bytes(b"\x00" * 32)
        self.assertTrue(runner._acoustic.enqueue(AcousticJob(gen=gen_after_t1, unit_index=0, tok_ids=[9], hidden_path=race_file, hidden_slots=[0], max_audio_toks=14, is_first_tts_chunk=True, is_turn_eos=False, owned_hidden_path=True)))
        runner._execute_barge_in_worker()
        self.assertGreater(runner._acoustic.generation, gen_after_t1)
        self.assertEqual(len(runner._acoustic._queue), 0)
        self.assertFalse(race_file.exists())
        self.assertEqual(sent[-1]["type"], "barge_in.ack")
        bridge.close()

    def test_p3c_discover_omni_and_t2w_from_strata_engine_spawn_and_model_path(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir, model_dir = root / "bin", root / "model"
            bin_dir.mkdir()
            model_dir.mkdir()
            poly_exe = bin_dir / ("strata-poly.exe" if sys.platform == "win32" else "strata-poly")
            omni_exe = bin_dir / ("strata-omni.exe" if sys.platform == "win32" else "strata-omni")
            for p in (poly_exe, omni_exe):
                p.write_bytes(b"bin")
            llm_gguf = model_dir / "minicpmo.gguf"
            llm_gguf.write_bytes(b"G")
            for sub, names in (("audio", ("a.gguf",)), ("tts", ("t.gguf", "projector.gguf")),
                               ("token2wav-gguf", ("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf", "prompt_cache.gguf"))):
                (model_dir / sub).mkdir()
                for fn in names:
                    (model_dir / sub / fn).write_bytes(b"G")
            # Real StrataEngine shape: ONLY .spawn and .model_path (NO .exe and NO .args).
            eng = SimpleNamespace(spawn=(str(poly_exe), ["--model", str(llm_gguf)], str(root), None, {}, False, 4), model_path=str(llm_gguf))
            svc = SimpleNamespace(engine=eng, config_path=None)
            self.assertEqual(discover_omni_paths(svc), (omni_exe.resolve(), model_dir / "audio/a.gguf", model_dir / "tts/t.gguf", model_dir / "tts/projector.gguf"))
            self.assertEqual(discover_t2w_dir(svc), model_dir / "token2wav-gguf")
            # Also verify fallback to spawn[1] args when model_path is non-.gguf (e.g. "pack/full").
            eng_spawn_only = SimpleNamespace(spawn=(str(poly_exe), ["--model", str(llm_gguf)]), model_path="pack/full")
            self.assertEqual(discover_t2w_dir(SimpleNamespace(engine=eng_spawn_only, config_path=None)), model_dir / "token2wav-gguf")

    def test_p3c_polish_resolve_tokens_ban_and_harvest(self):
        tok = DuplexFakeTokenizer()
        tok.special_tokens = {"<|timbre_3|>": 248120, "<|custom_ctrl|>": 248199, "bad_bool": True}
        tok.special_ids = {"eos": 248044, "none_val": None}
        tok.ids = {"<|ctrl_only|>": 248198}
        tok.control_tokens = ("<|ctrl_only|>",)
        tmap = resolve_duplex_tokens(tok)
        for name in ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|tts_eos|>", "<|tts_bos|>", "<|chunk_tts_bos|>", "<|chunk_tts_eos|>"):
            self.assertIn(tmap[name], tmap.spoken_ban_ids)
            self.assertIn(tmap[name], tmap.control_ids)
        for harvested in (248120, 248199, 248198):
            self.assertIn(harvested, tmap.control_ids)
        self.assertNotIn(1, tmap.control_ids)
        for active in ("<|listen|>", "<|speak|>", "<|chunk_eos|>", "<|turn_eos|>"):
            self.assertNotIn(tmap[active], tmap.spoken_ban_ids)

    def test_p3c_polish_spoken_control_token_and_streaming_tag_sanitizer(self):
        # 1. Direct _IncrementalDecoder streaming sanitization, normal `<` preservation, UTF-8 \ufffd, and reset().
        tok = DuplexFakeTokenizer()
        tok.special_tokens = {"<|timbre_1|>": 248121}
        extra = {5100: "<|", 5101: "tts", 5102: "_eos", 5103: "|>", 5104: "a ", 5105: "<", 5106: " b", 5107: "1 < 2", 5108: "foo>", 5109: "|", 5110: ">", 5111: "im_end"}
        tok._rev.update(extra)
        dec = _IncrementalDecoder(tok)
        out = "".join(dec.push(i) for i in (5001, 5100, 5101, 5102, 5103, 5104, 5105, 5106, 5100, 5111, 5109, 5110, 5105, 5108)) + dec.flush()
        self.assertEqual(out, "Helloa < b<foo>")
        dec.reset()
        self.assertEqual(dec.push(5104) + dec.push(5105) + dec.flush(), "a <")
        # UTF-8 multi-byte split (\ufffd) must still defer until complete codepoint.
        byte_tok = ByteTokenizer()
        bdec = _IncrementalDecoder(byte_tok)
        zh = "中".encode("utf-8")
        self.assertEqual([bdec.push(b) for b in zh], ["", "", "中"])

        # 2. E2E _on_spoken_token drops single-ID <|tts_eos|>/<|im_end|>/<|timbre_1|> (neither text.delta nor TTS_STEP)
        #    AND strips multi-token spelled-out "<|" + "tts" + "_eos" + "|>" while keeping "a < b" / "1 < 2" verbatim!
        self.tok = tok
        self.svc.tok = tok
        T = resolve_duplex_tokens(tok)
        script = [{"tokens": [
            (T["<|speak|>"], 0), (5001, 1), (T["<|tts_eos|>"], 2), (T["<|im_end|>"], 3), (248121, 4),
            (5100, 5), (5101, 6), (5102, 7), (5103, 8), (5104, 9), (5105, 10), (5106, 11), (5107, 12), (T["<|turn_eos|>"], 13),
        ]}]
        omni = MockOmniSidecar(has_audio=False, has_tts=True)
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script, tok=tok)
        self.svc._duplex_omni_factory = lambda _s: omni
        with self._ws_session({"type": "session.start", "input_mode": "text", "max_spoken_tokens_per_unit": 20, "ttfa_first_tokens": 0, "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "go"})
            deltas, got_state, got_tts = [], False, False
            while not (got_state and got_tts):
                ev = cli.recv_json()
                if ev["type"] == "text.delta" and ev["channel"] == "speak":
                    deltas.append(ev["text"])
                elif ev["type"] == "unit.state":
                    got_state = True
                elif ev["type"] == "tts.codes":
                    got_tts = True
        self.assertEqual("".join(deltas), "Helloa < b1 < 2")
        self.assertEqual(len(omni.tts_calls), 1)
        for dropped_id in (T["<|tts_eos|>"], T["<|im_end|>"], 248121):
            self.assertNotIn(dropped_id, omni.tts_calls[0]["token_ids"])

    def test_p3c_polish_omni_tts_step_text_eos_wire_format(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seen = td_p / "cmds.txt"
            tts_g, hbin = td_p / "tts.gguf", td_p / "hidden.bin"
            for p in (tts_g, hbin):
                p.write_bytes(b"\x00" * 16)
            exe = _write_fake_omni_exe(
                td_p,
                "import sys\nprint('READY audio=0 tts=1 t2w=0 backend=cpu', flush=True)\n"
                f"for ln in sys.stdin:\n s = ln.strip()\n if not s: continue\n"
                f" with open({str(seen)!r}, 'a', encoding='utf-8') as f: f.write(s + '\\n')\n"
                " if s.startswith('TTS_STEP '): print('TTS_OK count=1 eos=1 ms=1.0 codes=9', flush=True)\n"
                " elif s == 'QUIT': print('BYE', flush=True); break\n",
            )
            omni = OmniCompanionBridge(exe, None, tts_g)
            try:
                omni.tts_step(hbin, [0, 1], [5001, 5002], max_audio_toks=25, reset=True)
                omni.tts_step(hbin, [0, 1], [5001, 5002], max_audio_toks=120, reset=False, text_eos=True)
                self.assertEqual(omni.tts_step(None, [], [], max_audio_toks=180, text_eos=False), ([], False, 0.0))
                codes0, eos0, _ = omni.tts_step(None, [], [], max_audio_toks=180, text_eos=True)
                self.assertEqual((codes0, eos0), ([9], True))
            finally:
                omni.close()
            cmds = [l for l in seen.read_text(encoding="utf-8").splitlines() if l.startswith("TTS_STEP ")]
            self.assertEqual(len(cmds), 3)
            self.assertEqual(len(cmds[0].split()), 7)
            self.assertNotIn("text_eos=", cmds[0])
            self.assertEqual(len(cmds[1].split()), 8)
            self.assertTrue(cmds[1].endswith(" text_eos=1"))
            self.assertEqual(cmds[2], "TTS_STEP 0 - - - 180 reset=0 text_eos=1")

    def test_p3c_polish_session_start_tts_cadence_and_text_eos_plumbing(self):
        self.assertEqual(
            (DEFAULT_TTS_FIRST_AUDIO_TOKS, DEFAULT_TTS_MAX_AUDIO_TOKS, DEFAULT_TTS_FINAL_AUDIO_TOKS, DEFAULT_TTFA_FIRST_TOKENS, DEFAULT_TTFA_BURST_AUDIO_TOKS, DEFAULT_TTS_TEXT_EOS),
            (75, 75, 180, 4, 16, True),
        )
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        # Case A: custom first/max/final audio toks with default tts_text_eos=True (ONLY on saw_turn_eos=True).
        script_a = [
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (T["<|chunk_eos|>"], 2)]},
            {"tokens": [(W[" two"], 0), (T["<|chunk_eos|>"], 1)]},
            {"tokens": [(W[" three"], 0), (T["<|turn_eos|>"], 1)]},
        ]
        omni_a = MockOmniSidecar(has_audio=False, has_tts=True)
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script_a, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni_a
        start_a = {"type": "session.start", "input_mode": "text", "tts_first_audio_toks": 32, "tts_max_audio_toks": 18, "tts_final_audio_toks": 95, "unit_interval_ms": 5000}
        with self._ws_session(start_a) as cli:
            for u in range(3):
                cli.send_json({"type": "input.text", "text": f"u{u}"})
                st = cd = False
                while not (st and cd):
                    ev = cli.recv_json()
                    st = st or (ev["type"] == "unit.state" and ev["unit_index"] == u)
                    cd = cd or (ev["type"] == "tts.codes" and ev["unit_index"] == u)
        self.assertEqual([(c["max_audio_toks"], c["reset"], c["text_eos"]) for c in omni_a.tts_calls], [(32, True, False), (18, False, False), (95, False, True)])

        # Case B: ttfa_burst_audio_toks + invalid values fall back to defaults + tts_text_eos=False opt-out disables text_eos.
        script_b = [{"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4), (T["<|turn_eos|>"], 5)]}]
        omni_b = MockOmniSidecar(has_audio=False, has_tts=True)
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script_b, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni_b
        start_b = {"type": "session.start", "input_mode": "text", "async_acoustic": True, "ttfa_first_tokens": 3, "ttfa_burst_audio_toks": 20, "tts_final_audio_toks": "bad", "tts_first_audio_toks": True, "tts_max_audio_toks": None, "tts_text_eos": False, "unit_interval_ms": 5000}
        with self._ws_session(start_b) as cli:
            cli.send_json({"type": "input.text", "text": "burst"})
            st, n_cd = False, 0
            while not (st and n_cd == 2):
                ev = cli.recv_json()
                st = st or ev["type"] == "unit.state"
                n_cd += int(ev["type"] == "tts.codes")
        self.assertEqual([(c["max_audio_toks"], c["reset"], c["text_eos"]) for c in omni_b.tts_calls], [(20, True, False), (DEFAULT_TTS_FINAL_AUDIO_TOKS, False, False)])

    def test_p3c_polish_zero_token_turn_eos_flush(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        # Unit 0: speaks + <|chunk_eos|>; Unit 1: 0-token <|turn_eos|> -> flushes TtsLlama; Unit 2: empty <|turn_eos|> -> no flush!
        for has_t2w in (True, False):
            script = [
                {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (T["<|chunk_eos|>"], 3)]},
                {"tokens": [(T["<|turn_eos|>"], 0)]},
                {"tokens": [(T["<|turn_eos|>"], 0)]},
            ]
            omni = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=has_t2w)
            self.svc._duplex_bridge_factory = lambda _s, sc=script: MockPolyDuplexBridge(sc, tok=self.tok)
            self.svc._duplex_omni_factory = lambda _s, om=omni: om
            start = {"type": "session.start", "input_mode": "text", "tts_text_eos": True, "tts_final_audio_toks": 180, "unit_interval_ms": 5000}
            with self._ws_session(start) as cli:
                for u, expect_tts in ((0, True), (1, True), (2, False)):
                    cli.send_json({"type": "input.text", "text": f"u{u}"})
                    st = cd = False
                    got_au = not (has_t2w and expect_tts)
                    got_bin = not (has_t2w and expect_tts)
                    while not (st and (cd or not expect_tts) and got_au and got_bin):
                        kind, val = cli.recv_any()
                        if kind == "binary":
                            got_bin = True
                        else:
                            st = st or (val["type"] == "unit.state" and val["unit_index"] == u)  # type: ignore[index]
                            cd = cd or (val["type"] == "tts.codes" and val["unit_index"] == u)  # type: ignore[index]
                            got_au = got_au or (val["type"] == "tts.audio" and val["unit_index"] == u)  # type: ignore[index]
            self.assertEqual(len(omni.tts_calls), 2)
            self.assertEqual((omni.tts_calls[0]["token_ids"], omni.tts_calls[0]["reset"], omni.tts_calls[0]["text_eos"]), ([W["one"], W[" two"]], True, False))
            self.assertEqual(omni.tts_calls[1], {"hidden_path": None, "slots": [], "token_ids": [], "max_audio_toks": 180, "reset": False, "text_eos": True})
            if has_t2w:
                self.assertEqual(len(omni.t2w_calls), 2)
                self.assertEqual((omni.t2w_calls[1]["codes"], omni.t2w_calls[1]["final"], omni.t2w_calls[1]["reset"]), ([301, 302], True, False))

    def test_listen_while_speaking_terminates_turn_flushes_tts_and_does_not_spin(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        # (a) Unit 0 speaks + <|chunk_eos|> (_is_speaking stays True); Unit 1 emits <|listen|> instead of <|turn_eos|>.
        #     Must emit exactly one turn.eos, flush TTS/T2W with is_turn_eos=True & text_eos=True,
        #     reset _is_speaking=False, and NOT spin into Unit 2+.
        script_a = [
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (T["<|chunk_eos|>"], 3)]},
            {"tokens": [(T["<|listen|>"], 0)]},
            {"tokens": [(T["<|listen|>"], 0)]},  # must never be reached
        ]
        bridge_a = MockPolyDuplexBridge(script_a, tok=self.tok)
        omni_a = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge_a
        self.svc._duplex_omni_factory = lambda _s: omni_a
        start_a = {
            "type": "session.start",
            "input_mode": "text",
            "tts_text_eos": True,
            "tts_final_audio_toks": 180,
            "unit_interval_ms": 50,
        }
        events_a: list[dict] = []
        bin_count_a = 0
        with self._ws_session(start_a) as cli:
            cli.send_json({"type": "input.text", "text": "go"})
            got_u1_state = got_u1_eos_audio = got_u1_bin = False
            while not (got_u1_state and got_u1_eos_audio and got_u1_bin):
                kind, val = cli.recv_any(timeout=5.0)
                if kind == "binary":
                    bin_count_a += 1
                    assert isinstance(val, bytes)
                    if len(val) >= 9 and val[0] == BIN_TAG_AUDIO_OUT:
                        _tag, u_idx, _seq = struct.unpack_from("<BII", val, 0)
                        if u_idx == 1:
                            got_u1_bin = True
                    continue
                assert isinstance(val, dict)
                events_a.append(val)
                if val["type"] == "unit.state" and val["unit_index"] == 1:
                    got_u1_state = True
                elif val["type"] == "tts.audio" and val["unit_index"] == 1 and val.get("eos"):
                    got_u1_eos_audio = True
            # Wait >4 pacing intervals to verify worker does NOT spin Unit 2+.
            try:
                while True:
                    kind, val = cli.recv_any(timeout=0.25)
                    if kind == "binary":
                        bin_count_a += 1
                    elif isinstance(val, dict):
                        events_a.append(val)
            except (TimeoutError, OSError):
                pass

        turn_eos_evs = [e for e in events_a if e["type"] == "turn.eos"]
        unit_states = [e for e in events_a if e["type"] == "unit.state"]
        self.assertEqual([e["unit_index"] for e in turn_eos_evs], [1])
        self.assertEqual([(e["unit_index"], e["action"]) for e in unit_states], [(0, "speak"), (1, "listen")])
        self.assertEqual(len([c for c in bridge_a.calls if c[0] == "SGEN"]), 2)
        self.assertEqual(len(omni_a.tts_calls), 2)
        self.assertEqual(
            (omni_a.tts_calls[0]["token_ids"], omni_a.tts_calls[0]["reset"], omni_a.tts_calls[0]["text_eos"]),
            ([W["one"], W[" two"]], True, False),
        )
        self.assertEqual(
            omni_a.tts_calls[1],
            {"hidden_path": None, "slots": [], "token_ids": [], "max_audio_toks": 180, "reset": False, "text_eos": True},
        )
        self.assertEqual(len(omni_a.t2w_calls), 2)
        self.assertEqual(
            (omni_a.t2w_calls[1]["codes"], omni_a.t2w_calls[1]["final"], omni_a.t2w_calls[1]["reset"]),
            ([301, 302], True, False),
        )
        self.assertGreaterEqual(bin_count_a, 2)

        # (b) Normal idle <|listen|> when not speaking emits zero turn.eos and zero TTS flush.
        script_b = [{"tokens": [(T["<|listen|>"], 0)]}]
        bridge_b = MockPolyDuplexBridge(script_b, tok=self.tok)
        omni_b = MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True)
        self.svc._duplex_bridge_factory = lambda _s: bridge_b
        self.svc._duplex_omni_factory = lambda _s: omni_b
        events_b: list[dict] = []
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 50}) as cli:
            cli.send_json({"type": "input.text", "text": "idle"})
            while True:
                ev = cli.recv_json(timeout=5.0)
                events_b.append(ev)
                if ev["type"] == "unit.state":
                    break
            try:
                while True:
                    kind, val = cli.recv_any(timeout=0.15)
                    if kind == "json" and isinstance(val, dict):
                        events_b.append(val)
            except (TimeoutError, OSError):
                pass
        self.assertEqual([e for e in events_b if e["type"] == "turn.eos"], [])
        self.assertEqual(len(omni_b.tts_calls), 0)
        self.assertEqual(len(omni_b.t2w_calls), 0)
        self.assertEqual(len([c for c in bridge_b.calls if c[0] == "SGEN"]), 1)

    def test_split_omni_bridge_vram_aware_selection(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            md = Path(td)
            exe = md / ("strata-omni.exe" if sys.platform == "win32" else "strata-omni")
            exe.write_bytes(b"bin")
            for sub, names in (
                ("audio", ("a.gguf",)),
                ("tts", ("t.gguf", "projector.gguf")),
                (
                    "token2wav-gguf",
                    ("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf", "prompt_cache.gguf"),
                ),
            ):
                (md / sub).mkdir()
                for fn in names:
                    (md / sub / fn).write_bytes(b"G")
            (md / "llm.gguf").write_bytes(b"G")
            fake_svc = SimpleNamespace(
                engine=SimpleNamespace(exe=str(exe), args=[str(md / "llm.gguf")]),
                config_path=None,
            )

            with mock.patch("serve.server_parts.duplex_bridges.sys.platform", "linux"):
                for total_mib, expect_single in ((8192, True), (16384, True), (24576, False), (None, False)):
                    with self.subTest(total_mib=total_mib):
                        with mock.patch(
                            "serve.server_parts.duplex_bridges._detect_cuda_total_mib",
                            return_value=total_mib,
                        ):
                            a, b = split_audio_and_acoustic_bridges(fake_svc)
                        if expect_single:
                            self.assertIs(a, b)
                            self.assertTrue(a.has_audio and a.has_tts and a.has_t2w)
                        else:
                            self.assertIsNot(a, b)
                            self.assertTrue(a.has_audio and not a.has_tts and not a.has_t2w)
                            self.assertTrue((not b.has_audio) and b.has_tts and b.has_t2w)

            # macOS skips VRAM detection and retains dual-process split.
            with mock.patch("serve.server_parts.duplex_bridges.sys.platform", "darwin"):
                with mock.patch(
                    "serve.server_parts.duplex_bridges._detect_cuda_total_mib",
                    return_value=8192,
                ) as det_mock:
                    a, b = split_audio_and_acoustic_bridges(fake_svc)
                det_mock.assert_not_called()
                self.assertIsNot(a, b)

            # _detect_cuda_total_mib loads config_path JSON and honors explicit GPU selectors without fallback.
            from serve.server_parts.duplex_bridges import _detect_cuda_total_mib

            cfg_json = md / "cfg.json"
            cfg_json.write_text(json.dumps({"cuda_device": 1}), encoding="utf-8")
            svc_cfg_path = SimpleNamespace(config_path=str(cfg_json))
            with mock.patch("serve.server_parts.duplex_bridges.sys.platform", "linux"):
                with mock.patch(
                    "serve.server_parts.launcher._cuda_gpu_total_mib",
                    return_value=16384,
                ) as probe_mock, mock.patch(
                    "serve.server_parts.duplex_bridges.subprocess.run",
                ) as run_mock:
                    self.assertEqual(_detect_cuda_total_mib(svc_cfg_path), 16384)
                probe_mock.assert_called_once_with({"cuda_device": 1})
                run_mock.assert_not_called()

                svc_hidden = SimpleNamespace(cfg={"env": {"CUDA_VISIBLE_DEVICES": "-1"}})
                with mock.patch(
                    "serve.server_parts.launcher._cuda_gpu_total_mib",
                    return_value=None,
                ) as probe_mock, mock.patch(
                    "serve.server_parts.duplex_bridges.subprocess.run",
                ) as run_mock:
                    self.assertIsNone(_detect_cuda_total_mib(svc_hidden))
                probe_mock.assert_called_once_with({"env": {"CUDA_VISIBLE_DEVICES": "-1"}})
                run_mock.assert_not_called()

    def test_mac16g_encode_vision_frame_overview_opt_in(self):
        T = resolve_duplex_tokens(self.tok)
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)

        class VisionStub:
            def __init__(self, supports_overview: bool):
                self.supports_overview = supports_overview
                self.calls: list[dict] = []

            def alive(self) -> bool:
                return True

            def encode(self, jpeg_bytes: bytes, **kwargs):
                self.calls.append({"nbytes": len(jpeg_bytes), "kwargs": dict(kwargs)})
                return (sve1, 64)

        for supports_overview, want_kwargs in ((True, {"overview_only": True}), (False, {})):
            with self.subTest(supports_overview=supports_overview):
                stub = VisionStub(supports_overview)
                self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
                self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
                self.svc._duplex_vision_encoder = stub
                with self._ws_session({"type": "session.start", "input_mode": "omni", "unit_interval_ms": 5000}) as cli:
                    cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8OV\xff\xd9")
                    cli.send_json({"type": "input.text", "text": "look"})
                    self.assertEqual(cli.recv_json()["type"], "unit.state")
                self.assertEqual(len(stub.calls), 1)
                self.assertEqual(stub.calls[0]["kwargs"], want_kwargs)

    def test_mac16g_deferred_unit_close_all_state_machine_branches(self):
        """Explicit state-machine verification for coalesced deferred `unit_close` (`_deferred_close_ids`):
        proves never misses a flush and never double-flushes across all 6 branches."""
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        close_pair = [T["</ai_spoken_slot>"], T["</unit>"]]
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)

        def count_close_pairs(sfeeds: list[dict]) -> int:
            flat: list[int] = []
            for sf in sfeeds:
                flat.extend(sf["ids"])
            return sum(1 for i in range(len(flat) - 1) if flat[i : i + 2] == close_pair)

        # ---- Branch 1: 2 consecutive listen units coalesce into 2 sfeed calls (not 4) with exact pos3d offset ----
        bridge1 = MockPolyDuplexBridge(
            [{"tokens": [(T["<|listen|>"], 0)]}, {"tokens": [(T["<|listen|>"], 0)]}],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge1
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = lambda _jpg: (sve1, 64)
        with self._ws_session({"type": "session.start", "input_mode": "omni", "vision_dedup": False, "unit_interval_ms": 5000}) as cli:
            for u in range(2):
                cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + f"\xff\xd8L{u}\xff\xd9".encode())
                cli.send_json({"type": "input.text", "text": f"listen{u}"})
                ev = cli.recv_json()
                self.assertEqual((ev["type"], ev["unit_index"], ev["action"]), ("unit.state", u, "listen"))
        self.assertEqual(len(bridge1.sfeeds), 2, f"expected 2 coalesced sfeeds, got {len(bridge1.sfeeds)}")
        self.assertEqual(bridge1.sfeeds[0]["ids"][0], T["<unit>"])
        self.assertEqual(bridge1.sfeeds[1]["ids"][:3], [*close_pair, T["<unit>"]])
        self.assertEqual(count_close_pairs(bridge1.sfeeds), 1)
        for sf in bridge1.sfeeds:
            sp = sf["sp3d_spans"][0]
            self.assertEqual(sp.at, sf["base_pos"] + sf["ids"].index(T["<image>"]))
        # Unit 1's vision span starts at exactly Unit 0's end + 2 (deferred close) + 2 (<unit>, <user_video_slot>).
        self.assertEqual(
            bridge1.sfeeds[1]["sp3d_spans"][0].at,
            bridge1.sfeeds[1]["base_pos"] + 4,
        )

        # ---- Branch 2: SSLIDE flushes deferred close BEFORE sliding so drop_end lands on complete unit boundary ----
        bridge2 = MockPolyDuplexBridge(
            [{"tokens": [(T["<|listen|>"], 0)]}] * 9,
            tok=self.tok,
            max_context=1024,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge2
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = lambda _jpg: (sve1, 64)
        start_slide = {
            "type": "session.start",
            "system_prompt": "Sys.",
            "input_mode": "omni",
            "vision_dedup": False,
            "kv_slide_enabled": True,
            "kv_slide_trigger_ratio": 0.50,
            "kv_slide_keep_ratio": 0.30,
            "unit_interval_ms": 5000,
        }
        with self._ws_session(start_slide) as cli:
            for u in range(9):
                cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + f"\xff\xd8S{u}\xff\xd9".encode())
                cli.send_json({"type": "input.text", "text": f"s{u}"})
                while True:
                    ev = cli.recv_json()
                    if ev["type"] == "unit.state" and ev["unit_index"] == u:
                        break
        self.assertGreaterEqual(len(bridge2.sslides), 1)
        slide_call_idx = next(i for i, (name, _arg) in enumerate(bridge2.calls) if name == "SSLIDE")
        # Immediately preceding SSLIDE must be the explicit deferred-close flush [</ai_spoken_slot>, </unit>].
        prev_name, prev_arg = bridge2.calls[slide_call_idx - 1]
        self.assertEqual(prev_name, "SFEED")
        self.assertEqual(prev_arg["ids"], close_pair)
        self.assertFalse(prev_arg["want_logits"])
        # The unit SFEED immediately AFTER SSLIDE must start cleanly with <unit>, NEVER double-flushing close_pair!
        next_sfeed = next(arg for name, arg in bridge2.calls[slide_call_idx + 1 :] if name == "SFEED")
        self.assertEqual(next_sfeed["ids"][0], T["<unit>"])
        self.assertNotEqual(next_sfeed["ids"][:2], close_pair)
        # Verify drop_end matches an exact </unit> token boundary in pre-slide KV history.
        pre_slide_kv: list[int] = []
        for name, arg in bridge2.calls[:slide_call_idx]:
            if name == "SFEED":
                pre_slide_kv.extend(arg["ids"])
            elif name == "SGEN":
                pre_slide_kv.append(T["<|listen|>"])
        kp, de, _new_pos = bridge2.sslides[0]
        self.assertGreater(de, kp)
        self.assertEqual(pre_slide_kv[de - 1], T["</unit>"])
        # Total close_pair across 9 listen units = 8 (Units 0..7 flushed/coalesced; Unit 8 deferred at clean close).
        self.assertEqual(count_close_pairs(bridge2.sfeeds), 8)

        # ---- Branch 3: control.barge_in flushes deferred close once; subsequent new unit never double-flushes ----
        bridge3 = MockPolyDuplexBridge(
            [{"tokens": [(T["<|listen|>"], 0)]}, {"tokens": [(T["<|listen|>"], 0)]}],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge3
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "u0"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            self.assertEqual(len(bridge3.sfeeds), 1)
            cli.send_json({"type": "control.barge_in", "played_ms": 0})
            ack = cli.recv_json()
            self.assertEqual((ack["type"], ack["restored"]), ("barge_in.ack", False))
            self.assertEqual(len(bridge3.sfeeds), 2)
            self.assertEqual(bridge3.sfeeds[1]["ids"], close_pair)
            self.assertFalse(bridge3.sfeeds[1]["want_logits"])
            cli.send_json({"type": "input.text", "text": "u1"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
        self.assertEqual(len(bridge3.sfeeds), 3)
        self.assertEqual(bridge3.sfeeds[2]["ids"][0], T["<unit>"])
        self.assertEqual(count_close_pairs(bridge3.sfeeds), 1)

        # ---- Branch 4: listen unit followed directly by speak AND by force_speak ----
        # 4a) Natural speak after deferred listen unit
        bridge4a = MockPolyDuplexBridge(
            [
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|turn_eos|>"], 2)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge4a
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "l0"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            cli.send_json({"type": "input.text", "text": "s1"})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 1:
                    break
        # sfeeds: [U0_open, close+U1_open, U1_close] -> 3 total, exactly 2 close pairs.
        self.assertEqual(len(bridge4a.sfeeds), 3)
        self.assertEqual(bridge4a.sfeeds[1]["ids"][:3], [*close_pair, T["<unit>"]])
        self.assertEqual(bridge4a.sfeeds[2]["ids"], close_pair)
        self.assertEqual(count_close_pairs(bridge4a.sfeeds), 2)

        # 4b) force_speak after deferred listen unit
        bridge4b = MockPolyDuplexBridge(
            [
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge4b
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "l0"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            cli.send_json({"type": "input.text", "text": "fs1", "force_speak": True})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 1:
                    break
        # sfeeds: [U0_open, close+U1_open+<|speak|>, U1_close] -> 3 total (fused <|speak|>), exactly 2 close pairs.
        self.assertEqual(len(bridge4b.sfeeds), 3)
        self.assertEqual(bridge4b.sfeeds[1]["ids"][:3], [*close_pair, T["<unit>"]])
        self.assertEqual(bridge4b.sfeeds[1]["ids"][-2:], [T["<ai_spoken_slot>"], T["<|speak|>"]])
        self.assertEqual(bridge4b.sfeeds[2]["ids"], close_pair)
        self.assertEqual(count_close_pairs(bridge4b.sfeeds), 2)

        # ---- Branch 5: listen unit -> tool_call / input.tool_result / turn_eos ----
        # 5a) Listen unit -> input.tool_result + spoken-slot <tool_call> -> immediate close -> Unit 2 clean start
        bridge5a = MockPolyDuplexBridge(
            [
                {"tokens": [(T["<|listen|>"], 0)]},
                {"tokens": [
                    (T["<tool_call>"], 0),
                    (W['{"name":"get_weather","arguments":{"city":"Tokyo"}}'], 1),
                    (T["</tool_call>"], 2),
                    (T["<|turn_eos|>"], 3),
                ]},
                {"tokens": [(T["<|listen|>"], 0)]},
            ],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge5a
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "l0"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            cli.send_json({"type": "input.tool_result", "tool_call_id": "call_1", "content": {"ok": 1}})
            got_tool = False
            while True:
                ev = cli.recv_json()
                if ev["type"] == "tool.call":
                    got_tool = True
                elif ev["type"] == "unit.state" and ev["unit_index"] == 1:
                    break
            self.assertTrue(got_tool)
            cli.send_json({"type": "input.text", "text": "after_tool"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
        # sfeeds: [U0_open, close+U1_open(with <tool_response>), U1_close, U2_open] -> 4 total, 2 close pairs.
        self.assertEqual(len(bridge5a.sfeeds), 4)
        self.assertEqual(bridge5a.sfeeds[1]["ids"][:3], [*close_pair, T["<unit>"]])
        self.assertIn(T["<tool_response>"], bridge5a.sfeeds[1]["ids"])
        self.assertEqual(bridge5a.sfeeds[2]["ids"], close_pair)
        self.assertEqual(bridge5a.sfeeds[3]["ids"][0], T["<unit>"])
        self.assertEqual(count_close_pairs(bridge5a.sfeeds), 2)

        # 5b) Listen unit -> empty <|turn_eos|> unit closes immediately (no deferral on saw_turn_eos)
        bridge5b = MockPolyDuplexBridge(
            [{"tokens": [(T["<|listen|>"], 0)]}, {"tokens": [(T["<|turn_eos|>"], 0)]}],
            tok=self.tok,
        )
        self.svc._duplex_bridge_factory = lambda _s: bridge5b
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "l0"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            cli.send_json({"type": "input.text", "text": "eos1"})
            saw_eos_ev = False
            while True:
                ev = cli.recv_json()
                if ev["type"] == "turn.eos":
                    saw_eos_ev = True
                elif ev["type"] == "unit.state" and ev["unit_index"] == 1:
                    break
            self.assertTrue(saw_eos_ev)
        self.assertEqual(len(bridge5b.sfeeds), 3)
        self.assertEqual(bridge5b.sfeeds[1]["ids"][:3], [*close_pair, T["<unit>"]])
        self.assertEqual(bridge5b.sfeeds[2]["ids"], close_pair)
        self.assertEqual(count_close_pairs(bridge5b.sfeeds), 2)

        # ---- Branch 6: exception / session close paths clear _deferred_close_ids cleanly (no residue) ----
        # 6a) Clean session.close after deferred listen unit clears _deferred_close_ids.
        sent6a: list[dict] = []
        msgs6a: collections.deque[WsMessage | None] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "u0"}).encode()),
        ])
        u0_done_ev = threading.Event()

        class _StepWs:
            def __init__(self):
                self.closed = False

            def recv_frame(self, timeout=0.5):
                if msgs6a:
                    return msgs6a.popleft()
                if u0_done_ev.wait(timeout=0.05):
                    return WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.close"}).encode())
                return None

            def send_json(self, p):
                sent6a.append(p)
                if p.get("type") == "unit.state":
                    u0_done_ev.set()

            def send_binary(self, _b):
                pass

            def close(self, *_a):
                self.closed = True

        bridge6a = MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
        runner6a = DuplexSessionHandler(_StepWs(), self.svc, bridge=bridge6a, omni=MockOmniSidecar(has_audio=False, has_tts=False))
        runner6a.run()
        self.assertEqual(runner6a._deferred_close_ids, [])
        self.assertTrue(any(e.get("type") == "session.closed" for e in sent6a))

        # 6b) Exception during next unit sfeed clears _deferred_close_ids cleanly.
        class _FailSecondSfeedBridge(MockPolyDuplexBridge):
            def sfeed(self, ids, **kwargs):
                if len(self.sfeeds) >= 1:
                    raise DuplexProtocolError("injected sfeed failure")
                return super().sfeed(ids, **kwargs)

        sent6b: list[dict] = []
        msgs6b: collections.deque[WsMessage | None] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "u0"}).encode()),
        ])
        u0_done_6b = threading.Event()
        pushed_u1 = False

        class _ErrWs:
            def __init__(self):
                self.closed = False

            def recv_frame(self, timeout=0.5):
                nonlocal pushed_u1
                if msgs6b:
                    return msgs6b.popleft()
                if not pushed_u1 and u0_done_6b.wait(timeout=0.05):
                    pushed_u1 = True
                    return WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "u1_boom"}).encode())
                time.sleep(0.02)
                return None

            def send_json(self, p):
                sent6b.append(p)
                if p.get("type") == "unit.state":
                    u0_done_6b.set()

            def send_binary(self, _b):
                pass

            def close(self, *_a):
                self.closed = True

        bridge6b = _FailSecondSfeedBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
        runner6b = DuplexSessionHandler(_ErrWs(), self.svc, bridge=bridge6b, omni=MockOmniSidecar(has_audio=False, has_tts=False))
        runner6b.run()
        self.assertEqual(runner6b._deferred_close_ids, [])
        self.assertTrue(any(e.get("type") == "error" and e.get("code") == "worker_error" for e in sent6b))

    def test_start_session_prewarms_omni_clients_deduplicated(self):
        from unittest import mock

        class PrewarmSpyOmni(MockOmniSidecar):
            def __init__(self, tag: str, log: list[str] | None = None, **kw):
                super().__init__(**kw)
                self.tag = tag
                self._log = log
                self.prewarm_calls = 0

            def prewarm(self) -> None:
                self.prewarm_calls += 1
                if self._log is not None:
                    self._log.append(f"prewarm:{self.tag}")

        # 1) Shared omni client in omni mode is prewarmed once BEFORE system prompt sfeed (on both linux and darwin).
        for plat in ("linux", "darwin"):
            order: list[str] = []

            class SpyBridge(MockPolyDuplexBridge):
                def sfeed(self, ids, **kw):
                    order.append("sfeed")
                    return super().sfeed(ids, **kw)

            shared = PrewarmSpyOmni("shared", log=order, has_audio=True, has_tts=True, has_t2w=True)
            self.svc._duplex_bridge_factory = lambda _s, cls=SpyBridge: cls([], tok=self.tok)
            self.svc._duplex_omni_factory = lambda _s, sh=shared: sh
            with mock.patch("serve.server_parts.duplex_session.sys.platform", plat):
                with self._ws_session({"type": "session.start", "system_prompt": "Hi", "input_mode": "omni"}):
                    pass
            self.assertEqual(shared.prewarm_calls, 1, f"plat={plat}")
            self.assertLess(order.index("prewarm:shared"), order.index("sfeed"), f"plat={plat}")

        # 2) Dual-process audio + acoustic clients:
        #    - linux: both prewarmed in omni/audio mode; only acoustic in text mode.
        #    - darwin: acoustic stays lazy in omni/audio mode (UMA headroom); prewarmed in text mode.
        cases = (
            ("linux", "omni", 1, 1),
            ("linux", "audio", 1, 1),
            ("linux", "text", 0, 1),
            ("darwin", "omni", 1, 0),
            ("darwin", "audio", 1, 0),
            ("darwin", "text", 0, 1),
        )
        for plat, mode, want_audio, want_acoustic in cases:
            aud_cli = PrewarmSpyOmni("aud", has_audio=True, has_tts=False, has_t2w=False)
            aco_cli = PrewarmSpyOmni("aco", has_audio=False, has_tts=True, has_t2w=True)
            sent: list[dict] = []
            fake_ws = SimpleNamespace(closed=False, send_json=sent.append, send_binary=lambda _b: None, close=lambda *_a: None)
            bridge = MockPolyDuplexBridge([], tok=self.tok)
            runner = DuplexSessionHandler(
                fake_ws,
                self.svc,
                bridge=bridge,
                audio_omni=aud_cli,
                acoustic_omni=aco_cli,
            )
            try:
                with mock.patch("serve.server_parts.duplex_session.sys.platform", plat):
                    runner._start_session({"type": "session.start", "input_mode": mode, "async_acoustic": False})
                self.assertEqual(aud_cli.prewarm_calls, want_audio, f"plat={plat} mode={mode}")
                self.assertEqual(aco_cli.prewarm_calls, want_acoustic, f"plat={plat} mode={mode}")
            finally:
                runner._stop_event.set()
                with runner._work_cond:
                    runner._work_cond.notify_all()
                if runner._worker_thread is not None:
                    runner._worker_thread.join(timeout=2.0)
                bridge.close()
                aud_cli.close()
                aco_cli.close()

    def test_concurrent_vision_audio_overlap_and_exception_cleanup(self):
        T = resolve_duplex_tokens(self.tok)
        sve_vis = _make_sve1_bytes([(64, 8, 8)], n_embd=8)

        # Case A: 80 ms mock vision + 80 ms mock audio_encode_pcm16 overlap in < 135 ms wall time.
        class SlowPcm16Omni(MockOmniSidecar):
            def __init__(self, delay_s: float = 0.08, fail: bool = False):
                super().__init__(has_audio=True, has_tts=False)
                self._delay_s = delay_s
                self._fail = fail
                self.pcm16_calls: list[tuple[int, bool]] = []
                self.created_paths: list[Path] = []

            def audio_encode_pcm16(self, pcm16_bytes: bytes, *, reset: bool = False) -> Path | None:
                self.pcm16_calls.append((len(pcm16_bytes), reset))
                time.sleep(self._delay_s)
                if self._fail:
                    raise RuntimeError("audio boom")
                out = self._dir / f"aud-p16-{len(self.pcm16_calls)}.sve"
                out.write_bytes(_make_sve1_bytes([(10, 10, 1)], n_embd=8))
                self.created_paths.append(out)
                return out

        def slow_vision(_jpg: bytes) -> tuple[bytes, int]:
            time.sleep(0.08)
            return (sve_vis, 64)

        bridge_a = MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
        omni_a = SlowPcm16Omni(delay_s=0.08)
        self.svc._duplex_bridge_factory = lambda _s: bridge_a
        self.svc._duplex_omni_factory = lambda _s: omni_a
        self.svc._duplex_vision_encoder = slow_vision
        with self._ws_session({"type": "session.start", "input_mode": "omni", "vision_dedup": False, "unit_interval_ms": 5000}) as cli:
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8PAR\xff\xd9")
            t0 = time.monotonic()
            cli.send_binary(bytes([BIN_TAG_AUDIO_PCM16]) + (b"\x00\x01" * 16000))
            ev = cli.recv_json()
            wall_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(ev["type"], "unit.state")
            self.assertLess(wall_ms, 135.0, f"vision||audio did not overlap: wall={wall_ms:.1f} ms")
            self.assertGreaterEqual(ev["timings_ms"]["vision"], 65.0)
            self.assertGreaterEqual(ev["timings_ms"]["audio"], 65.0)
            self.assertEqual(omni_a.pcm16_calls, [(32000, True)])
            self.assertEqual(len(omni_a.audio_calls), 0)
            self.assertTrue(all(not p.exists() for p in omni_a.created_paths))

        # Case B: Vision raises while audio succeeds and returns temp file -> audio temp file MUST be unlinked!
        omni_b = SlowPcm16Omni(delay_s=0.03, fail=False)

        def failing_vision(_jpg: bytes):
            time.sleep(0.01)
            raise RuntimeError("vision boom")

        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([], tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni_b
        self.svc._duplex_vision_encoder = failing_vision
        with self._ws_session({"type": "session.start", "input_mode": "omni", "vision_dedup": False, "unit_interval_ms": 5000}, close_gracefully=False) as cli:
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8FAILV\xff\xd9")
            cli.send_binary(bytes([BIN_TAG_AUDIO_PCM16]) + (b"\x00\x01" * 16000))
            err_ev = cli.recv_json()
            self.assertEqual(err_ev["type"], "error")
            self.assertIn("vision boom", err_ev["message"])
            self.assertEqual(len(omni_b.created_paths), 1)
            self.assertFalse(omni_b.created_paths[0].exists(), "leaked audio .sve temp file when vision raised")

        # Case C: Audio raises while vision succeeds and retains SHM -> SHM entry MUST be released!
        class TrackingShmEntry:
            def __init__(self, data: bytes):
                self._data = data
                self.refcount = 0
                self.retain_calls = 0
                self.release_calls = 0

            def retain(self) -> None:
                self.refcount += 1
                self.retain_calls += 1

            def release(self) -> None:
                self.refcount -= 1
                self.release_calls += 1

            def read_bytes(self) -> bytes:
                return self._data

        shm_entry = TrackingShmEntry(sve_vis)
        omni_c = SlowPcm16Omni(delay_s=0.02, fail=True)
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([], tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni_c
        self.svc._duplex_vision_encoder = lambda _jpg: (shm_entry, 64)
        with self._ws_session({"type": "session.start", "input_mode": "omni", "vision_dedup": False, "unit_interval_ms": 5000}, close_gracefully=False) as cli:
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8SHM\xff\xd9")
            cli.send_binary(bytes([BIN_TAG_AUDIO_PCM16]) + (b"\x00\x01" * 16000))
            err_ev = cli.recv_json()
            self.assertEqual(err_ev["type"], "error")
            self.assertIn("audio boom", err_ev["message"])
            self.assertEqual((shm_entry.retain_calls, shm_entry.release_calls, shm_entry.refcount), (1, 1, 0))

    def test_win_timer_period_1ms_pairs_begin_and_end_including_on_exception(self):
        import ctypes
        from unittest import mock
        from serve.server_parts import duplex_session as ds

        calls: list[tuple[str, int]] = []

        class FakeWinmm:
            def __init__(self, rc: int = 0):
                self.rc = rc

            def timeBeginPeriod(self, ms: int) -> int:
                calls.append(("begin", ms))
                return self.rc

            def timeEndPeriod(self, ms: int) -> int:
                calls.append(("end", ms))
                return 0

        # 1. Normal exit on win32 pairs timeBeginPeriod(1) and timeEndPeriod(1).
        fake_windll = SimpleNamespace(winmm=FakeWinmm(rc=0))
        with mock.patch.object(ds.sys, "platform", "win32"), mock.patch.object(ctypes, "windll", fake_windll, create=True):
            with ds._win_timer_period_1ms():
                self.assertEqual(calls, [("begin", 1)])
        self.assertEqual(calls, [("begin", 1), ("end", 1)])

        # 2. Exception raised inside context still invokes timeEndPeriod(1).
        calls.clear()
        with mock.patch.object(ds.sys, "platform", "win32"), mock.patch.object(ctypes, "windll", fake_windll, create=True):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                with ds._win_timer_period_1ms():
                    self.assertEqual(calls, [("begin", 1)])
                    raise RuntimeError("boom")
        self.assertEqual(calls, [("begin", 1), ("end", 1)])

        # 3. Non-zero return from timeBeginPeriod skips timeEndPeriod.
        calls.clear()
        fail_windll = SimpleNamespace(winmm=FakeWinmm(rc=97))
        with mock.patch.object(ds.sys, "platform", "win32"), mock.patch.object(ctypes, "windll", fail_windll, create=True):
            with ds._win_timer_period_1ms():
                pass
        self.assertEqual(calls, [("begin", 1)])

        # 4. Non-win32 platform is a no-op without touching winmm.
        calls.clear()
        with mock.patch.object(ds.sys, "platform", "linux"), mock.patch.object(ctypes, "windll", fake_windll, create=True):
            with ds._win_timer_period_1ms():
                pass
        self.assertEqual(calls, [])

    # ---- M5-1 TTFA, WS burst coalescing, deferred close/barge-in, short-burst top-up & vision hygiene ----

    def test_m5_1_ws_burst_coalescing_and_immediate_bargein(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        pcm_1s = b"\x00\x01" * 16000

        # A. Real WsConnection.recv_frame(timeout=0.0): 0 ms wait on empty socket, drains kernel TCP buffer when ready.
        s_srv, s_cli = socket.socketpair()
        try:
            for sock in (s_srv, s_cli):
                for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                    try:
                        if sock.getsockopt(socket.SOL_SOCKET, opt) < 65536:
                            sock.setsockopt(socket.SOL_SOCKET, opt, 65536)
                    except OSError:
                        pass
            ws = WsConnection(s_srv, keepalive_s=0)
            t0 = time.monotonic()
            self.assertIsNone(ws.recv_frame(timeout=0.0))
            self.assertLess(time.monotonic() - t0, 0.1)

            mask = b"\x11\x22\x33\x44"
            f1 = encode_frame(OP_BINARY, bytes([BIN_TAG_AUDIO_PCM16]) + pcm_1s, mask_key=mask)
            f2 = encode_frame(OP_TEXT, json.dumps({"type": "input.text", "text": "hello"}).encode(), mask_key=mask)
            f3 = encode_frame(OP_TEXT, json.dumps({"type": "unit.commit", "force_speak": True}).encode(), mask_key=mask)
            s_cli.sendall(f1 + f2 + f3)
            m1 = ws.recv_frame(timeout=2.0)
            m2 = ws.recv_frame(timeout=0.0)
            m3 = ws.recv_frame(timeout=0.0)
            m4 = ws.recv_frame(timeout=0.0)
            self.assertIsNotNone(m1)
            self.assertIsNotNone(m2)
            self.assertIsNotNone(m3)
            self.assertIsNone(m4)
            assert m1 is not None and m2 is not None and m3 is not None
            self.assertTrue(m1.is_binary and m1.payload[0] == BIN_TAG_AUDIO_PCM16)
            self.assertEqual(json.loads(m2.text)["type"], "input.text")
            self.assertEqual(json.loads(m3.text)["type"], "unit.commit")
            ws.close()
        finally:
            s_srv.close()
            s_cli.close()

        # B. Pre-loaded FakeWs burst: session.start flushes immediately; audio + input.text + unit.commit(force_speak)
        #    coalesce into ONE Unit 0 (no wasted <|listen|> preemption); session.close stops drain without swallowing past close.
        u0_done = threading.Event()
        sent_b: list[dict] = []
        pre_frames: collections.deque[WsMessage] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "audio", "unit_samples": 16000, "unit_interval_ms": 5000}).encode()),
            WsMessage(opcode=OP_BINARY, payload=bytes([BIN_TAG_AUDIO_PCM16]) + pcm_1s),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "hi"}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "unit.commit", "force_speak": True}).encode()),
        ])
        post_close_frames: collections.deque[WsMessage] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.close"}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "must_not_read"}).encode()),
        ])
        close_pushed = False

        class _BurstFakeWs:
            def __init__(self):
                self.closed = False

            def recv_frame(self, timeout=0.5):
                nonlocal close_pushed
                if pre_frames:
                    return pre_frames.popleft()
                if not close_pushed:
                    if timeout == 0.0:
                        return None
                    if u0_done.wait(timeout=2.0):
                        close_pushed = True
                        return post_close_frames.popleft()
                    return None
                if post_close_frames:
                    return post_close_frames.popleft()
                return None

            def send_json(self, p):
                sent_b.append(p)
                if p.get("type") == "unit.state" and p.get("unit_index") == 0:
                    u0_done.set()

            def send_binary(self, _b):
                pass

            def close(self, *_a):
                self.closed = True

        bridge_b = MockPolyDuplexBridge([{"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]}], tok=self.tok)
        omni_b = MockOmniSidecar(has_audio=True, has_tts=False)
        runner_b = DuplexSessionHandler(_BurstFakeWs(), self.svc, bridge=bridge_b, omni=omni_b)
        runner_b.run()
        self.assertEqual(len([c for c in bridge_b.calls if c[0] == "SGEN"]), 1)
        u0_ids = bridge_b.sfeeds[0]["ids"]
        self.assertIn(T["<user_audio_slot>"], u0_ids)
        self.assertIn(T["<input_event_slot>"], u0_ids)
        self.assertEqual(u0_ids[-2:], [T["<ai_spoken_slot>"], T["<|speak|>"]])
        # Frame queued after session.close must NEVER have been consumed.
        self.assertEqual(len(post_close_frames), 1)
        self.assertTrue(any(e.get("type") == "session.closed" for e in sent_b))

        # C. control.barge_in inside a burst executes immediately (stops burst before trailing frames!).
        sgen_entered = threading.Event()
        barge_acked = threading.Event()
        sent_c: list[dict] = []
        burst_c: collections.deque[WsMessage] = collections.deque([
            WsMessage(opcode=OP_BINARY, payload=bytes([BIN_TAG_AUDIO_PCM16]) + pcm_1s),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "control.barge_in", "played_ms": 100}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "trailing_after_barge"}).encode()),
        ])
        stage_c = 0
        stop_seen_before_trailing = False

        class _BargeBurstWs:
            def __init__(self):
                self.closed = False

            def recv_frame(self, timeout=0.5):
                nonlocal stage_c, stop_seen_before_trailing
                if stage_c == 0:
                    stage_c = 1
                    return WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "audio", "unit_samples": 16000, "unit_interval_ms": 5000}).encode())
                if stage_c == 1:
                    stage_c = 2
                    return WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "u0"}).encode())
                if stage_c == 2:
                    if timeout == 0.0:
                        return None
                    if sgen_entered.wait(timeout=2.0):
                        stage_c = 3
                        return burst_c.popleft()
                    return None
                if stage_c == 3 and burst_c:
                    nxt = burst_c[0]
                    if nxt.is_text and "trailing_after_barge" in nxt.text:
                        # Must NOT be read with timeout=0.0 in the same burst as control.barge_in!
                        if timeout == 0.0:
                            raise AssertionError("control.barge_in failed to flush burst immediately")
                        stop_seen_before_trailing = bridge_c.stop_calls >= 1
                        if not barge_acked.wait(timeout=2.0):
                            return None
                        stage_c = 4
                        return WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.close"}).encode())
                    return burst_c.popleft()
                return None

            def send_json(self, p):
                sent_c.append(p)
                if p.get("type") == "barge_in.ack":
                    barge_acked.set()

            def send_binary(self, _b):
                pass

            def close(self, *_a):
                self.closed = True

        bridge_c = MockPolyDuplexBridge(
            [{"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2)], "wait_cancel_at": 2, "entered_event": sgen_entered}],
            tok=self.tok,
        )
        runner_c = DuplexSessionHandler(_BargeBurstWs(), self.svc, bridge=bridge_c, omni=MockOmniSidecar(has_audio=False, has_tts=False))
        runner_c.run()
        self.assertTrue(barge_acked.is_set())
        self.assertTrue(stop_seen_before_trailing)

        # D. Burst cap (<= 16 frames): 20 back-to-back input.text frames flush notify_all after 16 and deliver all 20.
        notify_sizes: list[int] = []
        done_d = threading.Event()
        frames_d: collections.deque[WsMessage] = collections.deque(
            [WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}).encode())]
            + [WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": f"t{i}"}).encode()) for i in range(20)]
        )
        closed_d = False

        class _CapWs:
            def __init__(self):
                self.closed = False

            def recv_frame(self, timeout=0.5):
                nonlocal closed_d
                if frames_d:
                    return frames_d.popleft()
                if not closed_d:
                    if timeout == 0.0:
                        return None
                    if done_d.wait(timeout=2.0):
                        closed_d = True
                        return WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.close"}).encode())
                return None

            def send_json(self, p):
                if p.get("type") == "unit.state" and not frames_d:
                    # Wait until all 20 text events have been consumed into sfeeds.
                    decoded = "".join(self.tok_ref.decode(sf["ids"]) for sf in bridge_d.sfeeds)
                    if "t19" in decoded:
                        done_d.set()

            def send_binary(self, _b):
                pass

            def close(self, *_a):
                self.closed = True

        bridge_d = MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}] * 5, tok=self.tok)
        ws_d = _CapWs()
        ws_d.tok_ref = self.tok  # type: ignore[attr-defined]
        runner_d = DuplexSessionHandler(ws_d, self.svc, bridge=bridge_d, omni=MockOmniSidecar(has_audio=False, has_tts=False))
        orig_finish = runner_d._finish_burst

        def _spy_finish(burst_err: bool = False) -> None:
            if runner_d._deferred_work_notify:
                notify_sizes.append(len(runner_d._pending_events))
            orig_finish(burst_err=burst_err)

        runner_d._finish_burst = _spy_finish  # type: ignore[method-assign]
        runner_d.run()
        self.assertGreaterEqual(len(notify_sizes), 2)
        self.assertLessEqual(notify_sizes[0], 16)
        all_text_d = "".join(self.tok.decode(sf["ids"]) for sf in bridge_d.sfeeds)
        for i in range(20):
            self.assertIn(f"t{i}", all_text_d)

        # F. P1-3: _has_unit_work_locked() returns False while _defer_work_notify=True (even with >= unit_samples),
        #    returns True immediately on _barge_in_event, and _finish_burst(burst_err=False) wakes parked worker.
        u0_ran_f = threading.Event()

        class _SignalBridge(MockPolyDuplexBridge):
            def sgen(self, *a, **kw):
                u0_ran_f.set()
                return super().sgen(*a, **kw)

        br_f = _SignalBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
        fake_ws_f = SimpleNamespace(closed=False, send_json=lambda _p: None, send_binary=lambda _b: None, close=lambda *_a: None)
        runner_f = DuplexSessionHandler(fake_ws_f, self.svc, bridge=br_f, omni=MockOmniSidecar(has_audio=True, has_tts=False))
        runner_f._started = True
        runner_f._input_mode = "audio"
        runner_f._unit_samples = 16000
        runner_f._audio_buf.push(pcm_1s)
        with runner_f._work_cond:
            runner_f._defer_work_notify = True
            self.assertFalse(runner_f._has_unit_work_locked())
            runner_f._barge_in_event.set()
            self.assertTrue(runner_f._has_unit_work_locked())
            runner_f._barge_in_event.clear()
            self.assertFalse(runner_f._has_unit_work_locked())
        # Park real Thread-2 while _defer_work_notify=True; verify it does NOT run Unit 0 until _finish_burst(False).
        runner_f._worker_thread = threading.Thread(target=runner_f._tdm_worker_loop, daemon=True)
        runner_f._worker_thread.start()
        try:
            self.assertFalse(u0_ran_f.wait(timeout=0.12), "Thread-2 preempted mid-burst while _defer_work_notify=True")
            runner_f._finish_burst(burst_err=False)
            self.assertTrue(u0_ran_f.wait(timeout=2.0), "_finish_burst(False) failed to wake Thread-2")
        finally:
            runner_f._stop_event.set()
            with runner_f._work_cond:
                runner_f._work_cond.notify_all()
            runner_f._worker_thread.join(timeout=2.0)
            br_f.close()

        # G. P2-5: Mid-burst WsClosed (audio frame followed by WsClosed in same burst) must NOT run _run_one_unit().
        g_msgs: collections.deque[WsMessage | str] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "audio", "unit_samples": 16000, "unit_interval_ms": 5000}).encode()),
            WsMessage(opcode=OP_BINARY, payload=bytes([BIN_TAG_AUDIO_PCM16]) + pcm_1s),
            "RAISE_CLOSED",
        ])

        class _MidBurstCloseWs:
            def __init__(self):
                self.closed = False

            def recv_frame(self, timeout=0.5):
                if g_msgs:
                    item = g_msgs.popleft()
                    if item == "RAISE_CLOSED":
                        raise WsClosed(1006, "mid-burst drop")
                    return item
                raise WsClosed(1006, "eof")

            def send_json(self, _p):
                pass

            def send_binary(self, _b):
                pass

            def close(self, *_a):
                self.closed = True

        br_g = MockPolyDuplexBridge([{"tokens": [(T["<|listen|>"], 0)]}], tok=self.tok)
        runner_g = DuplexSessionHandler(_MidBurstCloseWs(), self.svc, bridge=br_g, omni=MockOmniSidecar(has_audio=True, has_tts=False))
        runner_g.run()
        self.assertEqual(len(br_g.sfeeds), 0)
        self.assertEqual(len([c for c in br_g.calls if c[0] == "SGEN"]), 0)

        # E. Real loopback TCP (WsConnection): 10 consecutive sessions sending audio + input.text + unit.commit
        #    in 3 separate client send() calls MUST coalesce 10/10 into ONE action=="speak" Unit 0!
        for trial in range(10):
            bridge_e = MockPolyDuplexBridge(
                [
                    {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
                    {"tokens": [(T["<|listen|>"], 0)]},  # must NEVER be reached!
                ],
                tok=self.tok,
            )
            omni_e = MockOmniSidecar(has_audio=True, has_tts=False)
            self.svc._duplex_bridge_factory = lambda _s, b=bridge_e: b
            self.svc._duplex_omni_factory = lambda _s, o=omni_e: o
            with self._ws_session(
                {"type": "session.start", "input_mode": "audio", "unit_samples": 16000, "unit_interval_ms": 5000}
            ) as cli:
                cli.send_binary(bytes([BIN_TAG_AUDIO_PCM16]) + pcm_1s)
                cli.send_json({"type": "input.text", "text": "hi", "force_speak": True})
                cli.send_json({"type": "unit.commit", "force_unit": True, "force_speak": True})
                u0_state: dict | None = None
                while u0_state is None:
                    ev = cli.recv_json()
                    if ev["type"] == "unit.state":
                        u0_state = ev
            self.assertEqual(
                (u0_state["unit_index"], u0_state["action"]),
                (0, "speak"),
                f"trial={trial} raced into listen preemption: {u0_state}",
            )
            self.assertEqual(len([c for c in bridge_e.calls if c[0] == "SGEN"]), 1, f"trial={trial}")
            u0_e_ids = bridge_e.sfeeds[0]["ids"]
            self.assertIn(T["<user_audio_slot>"], u0_e_ids, f"trial={trial}")
            self.assertIn(T["<input_event_slot>"], u0_e_ids, f"trial={trial}")
            self.assertEqual(u0_e_ids[-2:], [T["<ai_spoken_slot>"], T["<|speak|>"]], f"trial={trial}")

    def test_m5_2_fused_force_speak_canvas_and_bargein_no_duplicate_speak_tag(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)

        # Case A: force_speak=True with vision pos3d -> fused <|speak|> in main SFEED, barge-in with played_ms>0
        #         does NOT prepend duplicate <|speak|>, and recovery turn keeps exact pos3d alignment.
        script_a = [
            {"tokens": [(W["one"], 0), (W[" two"], 1), (W[" three"], 2), (W[" four"], 3)], "wait_cancel_at": 3},
            {"tokens": [(W["Hello"], 0), (T["<|turn_eos|>"], 1)]},
        ]
        bridge_a = MockPolyDuplexBridge(script_a, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_a
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        self.svc._duplex_vision_encoder = lambda _jpg: (sve1, 64)
        with self._ws_session({"type": "session.start", "input_mode": "omni", "vision_dedup": False, "unit_interval_ms": 5000}) as cli:
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8V0\xff\xd9")
            cli.send_json({"type": "input.text", "text": "describe", "force_speak": True})
            seen = 0
            while seen < 3:
                ev = cli.recv_json()
                seen += int(ev["type"] == "text.delta" and ev["unit_index"] == 0)

            # Main SFEED fused <|speak|> right before SSNAP("pre_speak") (NO standalone [<|speak|>] SFEED!).
            self.assertEqual(len(bridge_a.sfeeds), 1)
            u0_sf = bridge_a.sfeeds[0]
            self.assertEqual(u0_sf["ids"][-2:], [T["<ai_spoken_slot>"], T["<|speak|>"]])
            self.assertEqual(u0_sf["sp3d_spans"][0].at, u0_sf["base_pos"] + u0_sf["ids"].index(T["<image>"]))
            snap_idx = next(i for i, (n, a) in enumerate(bridge_a.calls) if n == "SSNAP" and a["tag"] == "pre_speak")
            self.assertEqual(bridge_a.calls[snap_idx - 1][0], "SFEED")
            self.assertEqual(bridge_a.calls[snap_idx + 1][0], "SGEN")

            cli.send_json({"type": "control.barge_in", "played_ms": 200})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "barge_in.ack":
                    self.assertTrue(ev["restored"])
                    self.assertGreater(ev["replayed_tokens"], 0)
                    replayed_n = ev["replayed_tokens"]
                    break
            self.assertEqual(len(bridge_a.sfeeds), 1)

            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8V1\xff\xd9")
            cli.send_json({"type": "input.text", "text": "next", "force_speak": True})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 1:
                    break

        # Recovery SFEED prepends replay_ids WITHOUT duplicate <|speak|>, then <unit> ... <ai_spoken_slot> <|speak|>.
        u1_sf = bridge_a.sfeeds[1]
        u1_cut = u1_sf["ids"].index(T["<unit>"])
        replay_prefix = u1_sf["ids"][:u1_cut]
        self.assertNotIn(T["<|speak|>"], replay_prefix)
        self.assertEqual(replay_prefix[:replayed_n], [W["one"], W[" two"], W[" three"]][:replayed_n])
        self.assertEqual(replay_prefix[replayed_n:], [T["<|turn_eos|>"], T["</ai_spoken_slot>"], T["</unit>"]])
        self.assertEqual(u1_sf["ids"][-2:], [T["<ai_spoken_slot>"], T["<|speak|>"]])
        self.assertEqual(u1_sf["sp3d_spans"][0].at, u1_sf["base_pos"] + u1_sf["ids"].index(T["<image>"]))

        # Case B: force_speak=True with played_ms=0 (replayed=0) -> replay_ids is [<|turn_eos|>, </ai_spoken_slot>, </unit>].
        script_b = [
            {"tokens": [(W["one"], 0), (W[" two"], 1)], "wait_cancel_at": 1},
            {"tokens": [(T["<|listen|>"], 0)]},
        ]
        bridge_b = MockPolyDuplexBridge(script_b, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_b
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "go", "force_speak": True})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "text.delta":
                    break
            cli.send_json({"type": "control.barge_in", "played_ms": 0})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "barge_in.ack":
                    self.assertEqual((ev["restored"], ev["replayed_tokens"]), (True, 0))
                    break
            cli.send_json({"type": "input.text", "text": "after"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
        rec_b = bridge_b.sfeeds[1]["ids"]
        self.assertEqual(rec_b[: rec_b.index(T["<unit>"])], [T["<|turn_eos|>"], T["</ai_spoken_slot>"], T["</unit>"]])

    def test_m5_3_speaking_unit_deferred_close_bargein_discard_and_sslide(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        close_pair = [T["</ai_spoken_slot>"], T["</unit>"]]
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)

        # A. Between-unit barge-in after non-EOS speaking unit discards deferred close before SRESTORE (0 wasted SFEED!).
        script_a = [
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (T["<|chunk_eos|>"], 4)]},
            {"tokens": [(T["<|listen|>"], 0)]},
        ]
        bridge_a = MockPolyDuplexBridge(script_a, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_a
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "u0"})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 0:
                    break
            # Unit 0 deferred [</ai_spoken_slot>, </unit>]: only 1 SFEED so far.
            self.assertEqual(len(bridge_a.sfeeds), 1)
            cli.send_json({"type": "control.barge_in", "played_ms": 200})
            ack = cli.recv_json()
            self.assertEqual((ack["type"], ack["restored"]), ("barge_in.ack", True))
            # ZERO SFEED before SRESTORE or barge_in.ack: deferred close was discarded!
            self.assertEqual(len(bridge_a.sfeeds), 1)
            cli.send_json({"type": "input.text", "text": "u1"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
        u1_ids = bridge_a.sfeeds[1]["ids"]
        replay = u1_ids[: u1_ids.index(T["<unit>"])]
        self.assertEqual(replay[0], T["<|speak|>"])
        self.assertEqual(replay[-3:], [T["<|turn_eos|>"], *close_pair])
        # Verify close_pair appears ONLY once (no stale pre-barge-in deferred close leaked).
        self.assertEqual(sum(1 for i in range(len(replay) - 1) if replay[i : i + 2] == close_pair), 1)

        # B. SSLIDE during consecutive deferred speaking units flushes close cleanly and lands drop_end on </unit>.
        script_b = [{"tokens": [(T["<|speak|>"], 0), (W["Hello"], 1), (T["<|chunk_eos|>"], 2)]}] * 9
        bridge_b = MockPolyDuplexBridge(script_b, tok=self.tok, max_context=1024)
        self.svc._duplex_bridge_factory = lambda _s: bridge_b
        self.svc._duplex_vision_encoder = lambda _jpg: (sve1, 64)
        cfg_b = {
            "type": "session.start", "system_prompt": "Sys.", "input_mode": "omni", "vision_dedup": False,
            "kv_slide_enabled": True, "kv_slide_trigger_ratio": 0.50, "kv_slide_keep_ratio": 0.30, "unit_interval_ms": 5000,
        }
        with self._ws_session(cfg_b) as cli:
            for u in range(9):
                cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + f"\xff\xd8SP{u}\xff\xd9".encode())
                cli.send_json({"type": "input.text", "text": f"s{u}"})
                while True:
                    ev = cli.recv_json()
                    if ev["type"] == "unit.state" and ev["unit_index"] == u:
                        break
        self.assertGreaterEqual(len(bridge_b.sslides), 1)
        slide_idx = next(i for i, (n, _a) in enumerate(bridge_b.calls) if n == "SSLIDE")
        self.assertEqual(bridge_b.calls[slide_idx - 1][0], "SFEED")
        self.assertEqual(bridge_b.calls[slide_idx - 1][1]["ids"], close_pair)
        next_sf = next(a for n, a in bridge_b.calls[slide_idx + 1 :] if n == "SFEED")
        self.assertEqual(next_sf["ids"][0], T["<unit>"])
        pre_kv: list[int] = []
        sgen_i = 0
        for n, a in bridge_b.calls[:slide_idx]:
            if n == "SFEED":
                pre_kv.extend(a["ids"])
            elif n == "SGEN":
                pre_kv.extend([tid for tid, _ in script_b[sgen_i]["tokens"]])
                sgen_i += 1
        _kp, de, _new_pos = bridge_b.sslides[0]
        self.assertEqual(pre_kv[de - 1], T["</unit>"])

    def test_m5_4_nonblocking_bargein_ack_deferred_replay_double_bargein_sslide_and_dedup(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words
        close_pair = [T["</ai_spoken_slot>"], T["</unit>"]]
        sve1 = _make_sve1_bytes([(64, 8, 8)], n_embd=8)

        # A. Double barge-in before next unit: 1st defers replay_ids (0 SFEED), 2nd flushes once, next unit has NO duplicate!
        script_a = [
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3)], "wait_cancel_at": 3},
            {"tokens": [(T["<|listen|>"], 0)]},
        ]
        bridge_a = MockPolyDuplexBridge(script_a, tok=self.tok)
        self.svc._duplex_bridge_factory = lambda _s: bridge_a
        self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
        with self._ws_session({"type": "session.start", "input_mode": "text", "unit_interval_ms": 5000}) as cli:
            cli.send_json({"type": "input.text", "text": "start"})
            seen = 0
            while seen < 2:
                ev = cli.recv_json()
                seen += int(ev["type"] == "text.delta")
            feeds_u0 = len(bridge_a.sfeeds)
            # First barge-in: restores pre_speak, defers replay_ids, 0 SFEED before ack.
            cli.send_json({"type": "control.barge_in", "played_ms": 200})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "barge_in.ack":
                    self.assertTrue(ev["restored"])
                    self.assertGreater(ev["replayed_tokens"], 0)
                    break
            self.assertEqual(len(bridge_a.sfeeds), feeds_u0)

            # Second barge-in before any next unit: flushes deferred replay_ids cleanly once.
            cli.send_json({"type": "control.barge_in", "played_ms": 0})
            ack2 = cli.recv_json()
            self.assertEqual((ack2["type"], ack2["restored"], ack2["replayed_tokens"]), ("barge_in.ack", False, 0))
            self.assertEqual(len(bridge_a.sfeeds), feeds_u0 + 1)
            flushed = bridge_a.sfeeds[-1]["ids"]
            self.assertEqual(flushed[0], T["<|speak|>"])
            self.assertEqual(flushed[-3:], [T["<|turn_eos|>"], *close_pair])

            # Recovery unit starts directly with <unit> (NO duplicate replay!).
            cli.send_json({"type": "input.text", "text": "recover"})
            self.assertEqual(cli.recv_json()["type"], "unit.state")
            self.assertEqual(bridge_a.sfeeds[-1]["ids"][0], T["<unit>"])

        # B. SSLIDE triggered right after barge-in flushes deferred replay_ids BEFORE SSLIDE!
        script_b = (
            [{"tokens": [(T["<|listen|>"], 0)]}] * 6
            + [{"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3)], "wait_cancel_at": 3}]
            + [{"tokens": [(T["<|listen|>"], 0)]}]
        )
        bridge_b = MockPolyDuplexBridge(script_b, tok=self.tok, max_context=1024)
        self.svc._duplex_bridge_factory = lambda _s: bridge_b
        self.svc._duplex_vision_encoder = lambda _jpg: (sve1, 64)
        cfg_b = {
            "type": "session.start", "system_prompt": "Sys.", "input_mode": "omni", "vision_dedup": False,
            "kv_slide_enabled": True, "kv_slide_trigger_ratio": 0.50, "kv_slide_keep_ratio": 0.30, "unit_interval_ms": 5000,
        }
        with self._ws_session(cfg_b) as cli:
            for u in range(6):
                cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + f"\xff\xd8SL{u}\xff\xd9".encode())
                cli.send_json({"type": "input.text", "text": f"m{u}"})
                while True:
                    ev = cli.recv_json()
                    if ev["type"] == "unit.state" and ev["unit_index"] == u:
                        break
            # Unit 6 pushes KV over 512 (trigger_ratio=0.50 * 1024) and gets barged-in mid-speak.
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8SL6\xff\xd9")
            cli.send_json({"type": "input.text", "text": "m6"})
            seen6 = 0
            while seen6 < 2:
                ev = cli.recv_json()
                seen6 += int(ev["type"] == "text.delta" and ev["unit_index"] == 6)
            cli.send_json({"type": "control.barge_in", "played_ms": 150})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "barge_in.ack":
                    self.assertTrue(ev["restored"])
                    break
            # Unit 7 triggers SSLIDE: must flush deferred replay_ids cleanly BEFORE SSLIDE.
            cli.send_binary(bytes([BIN_TAG_VIDEO_JPEG]) + b"\xff\xd8SL7\xff\xd9")
            cli.send_json({"type": "input.text", "text": "m7"})
            while True:
                ev = cli.recv_json()
                if ev["type"] == "unit.state" and ev["unit_index"] == 7:
                    break
        self.assertGreaterEqual(len(bridge_b.sslides), 1)
        last_slide_idx = max(i for i, (n, _a) in enumerate(bridge_b.calls) if n == "SSLIDE")
        self.assertEqual(bridge_b.calls[last_slide_idx - 1][0], "SFEED")
        pre_slide_flush = bridge_b.calls[last_slide_idx - 1][1]["ids"]
        self.assertIn(T["<|turn_eos|>"], pre_slide_flush)
        self.assertEqual(pre_slide_flush[-2:], close_pair)
        post_slide_sf = next(a for n, a in bridge_b.calls[last_slide_idx + 1 :] if n == "SFEED")
        self.assertEqual(post_slide_sf["ids"][0], T["<unit>"])

        # C. _frame_dedup.reset() is ONLY invoked on barge-in when input_mode == "omni".
        for mode, want_resets in (("audio", 0), ("text", 0), ("omni", 1)):
            sent_m: list[dict] = []
            fake_ws = SimpleNamespace(closed=False, send_json=sent_m.append, send_binary=lambda _b: None, close=lambda *_a: None)
            br = MockPolyDuplexBridge([], tok=self.tok)
            runner = DuplexSessionHandler(fake_ws, self.svc, bridge=br, omni=MockOmniSidecar(has_audio=False, has_tts=False))
            runner._input_mode = mode
            resets: list[bool] = []
            orig_reset = runner._frame_dedup.reset
            runner._frame_dedup.reset = lambda r=resets, fn=orig_reset: (r.append(True), fn())  # type: ignore[method-assign]
            runner._execute_barge_in_worker()
            br.close()
            self.assertEqual(len(resets), want_resets, f"mode={mode}")

    def test_m5_5_short_ttfa_burst_under_10_codes_topup(self):
        T, W = resolve_duplex_tokens(self.tok), self.tok.words

        class _BufferingT2wOmni(MockOmniSidecar):
            """Mimics Token2Wav kForceFlushMinTokens=10: holds codes until pending >= 10 or final=True."""

            def __init__(self, code_counts: list[int], *, first_eos: bool = False):
                super().__init__(has_audio=False, has_tts=True, has_t2w=True)
                self._counts = list(code_counts)
                self._first_eos = first_eos
                self._pending: list[int] = []
                self.t2w_emitted_samples: list[int] = []

            def tts_step(self, hidden_path, slots, token_ids, *, max_audio_toks=DEFAULT_TTS_MAX_AUDIO_TOKS, reset=False, text_eos=False):
                idx = len(self.tts_calls)
                self.tts_calls.append({
                    "hidden_path": None if hidden_path is None else str(hidden_path),
                    "slots": list(slots),
                    "token_ids": list(token_ids),
                    "max_audio_toks": max_audio_toks,
                    "reset": reset,
                    "text_eos": bool(text_eos),
                })
                n = self._counts[idx] if idx < len(self._counts) else 10
                codes = [100 + idx * 20 + i for i in range(n)]
                eos = self._first_eos if idx == 0 else False
                return (codes, eos, 1.5)

            def t2w_step(self, codes, *, final: bool = False, flush: bool = True, reset: bool = False):
                if reset:
                    self._pending.clear()
                self._pending.extend(codes)
                self.t2w_calls.append({"codes": list(codes), "final": final, "flush": flush, "reset": reset})
                if len(self._pending) >= 10 or (final and self._pending):
                    n_samples = len(self._pending) * 480
                    self._pending.clear()
                    self.t2w_emitted_samples.append(n_samples)
                    return (struct.pack("<h", 42) * n_samples, n_samples, 2.0)
                self.t2w_emitted_samples.append(0)
                return (b"", 0, 0.1)

        class _PauseAfterNBridge(MockPolyDuplexBridge):
            def __init__(self, script, *, tok, pause_fn, pause_at: int = 4):
                super().__init__(script, tok=tok)
                self._pause_fn = pause_fn
                self._pause_at = int(pause_at)

            def sgen(self, max_new, *, stop=(), ban=(), hidden=False, on_token=None, cancel=None, **kw):
                step = self._script[self._sgen_idx] if self._sgen_idx < len(self._script) else {"tokens": []}
                self._sgen_idx += 1
                out: list[SgenToken] = []
                spoken_emitted = 0
                for idx, item in enumerate(step.get("tokens", [])):
                    tid, hslot = item if isinstance(item, tuple) else (item, idx if hidden else None)
                    st = SgenToken(token_id=int(tid), hidden_slot=hslot if hidden else None)
                    out.append(st)
                    self.pos += 1
                    if on_token is not None:
                        on_token(st)
                    if tid in W.values():
                        spoken_emitted += 1
                        if spoken_emitted == self._pause_at:
                            self._pause_fn()
                return SgenResult(tokens=out, stop_reason="stop", elapsed_ms=1.0)

        # Case A: Initial 4-token burst produces 6 < 10 codes (T2W returns 0 samples) -> ONE immediate top-up
        #         after 2 more tokens with reset=False, flush=True, full _tts_max_audio_toks -> flushes real PCM16 mid-unit!
        long_unit = [
            (T["<|speak|>"], 0),
            (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4),
            (W[" five"], 5), (W[" six"], 6),
            (W["one"], 7), (W[" two"], 8), (W[" three"], 9), (W[" four"], 10),
            (T["<|chunk_eos|>"], 11),
        ]
        sent_a: list[dict] = []
        bins_a: list[bytes] = []
        u0_done_a = threading.Event()
        omni_a = _BufferingT2wOmni([6, 6, 10])
        runner_box: list[DuplexSessionHandler] = []
        bridge_a = _PauseAfterNBridge(
            [{"tokens": long_unit}],
            tok=self.tok,
            pause_fn=lambda: runner_box[0]._acoustic.wait_idle(timeout=2.0),
        )
        msgs_a: collections.deque[WsMessage] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "text", "async_acoustic": True, "unit_interval_ms": 5000}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "go"}).encode()),
        ])

        class _TopupWs:
            def __init__(self, msgs, done_ev, sent_list, bin_list):
                self.closed = False
                self._msgs = msgs
                self._done = done_ev
                self._sent = sent_list
                self._bins = bin_list
                self._sent_close = False

            def recv_frame(self, timeout=0.5):
                if self._msgs:
                    return self._msgs.popleft()
                if not self._sent_close:
                    if timeout == 0.0:
                        return None
                    if self._done.wait(timeout=2.0):
                        self._sent_close = True
                        return WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.close"}).encode())
                return None

            def send_json(self, p):
                self._sent.append(p)
                if p.get("type") == "unit.state":
                    self._done.set()

            def send_binary(self, b):
                self._bins.append(b)

            def close(self, *_a):
                self.closed = True

        ws_a = _TopupWs(msgs_a, u0_done_a, sent_a, bins_a)
        runner_a = DuplexSessionHandler(ws_a, self.svc, bridge=bridge_a, omni=omni_a)
        runner_box.append(runner_a)

        def _send_a(p):
            sent_a.append(p)
            if p.get("type") == "unit.state":
                threading.Thread(
                    target=lambda: (runner_a._acoustic.wait_idle(timeout=2.0), u0_done_a.set()),
                    daemon=True,
                ).start()

        ws_a.send_json = _send_a  # type: ignore[method-assign]
        runner_a.run()

        self.assertEqual(len(omni_a.tts_calls), 3)
        self.assertEqual(len(omni_a.tts_calls[0]["token_ids"]), 4)
        self.assertEqual((omni_a.tts_calls[0]["max_audio_toks"], omni_a.tts_calls[0]["reset"]), (DEFAULT_TTFA_BURST_AUDIO_TOKS, True))
        # Top-up job: 2 tokens, full _tts_max_audio_toks budget (P1-1: never truncate), reset=False (preserves TtsLlama KV!).
        self.assertEqual(omni_a.tts_calls[1]["token_ids"], [W[" five"], W[" six"]])
        self.assertEqual((omni_a.tts_calls[1]["max_audio_toks"], omni_a.tts_calls[1]["reset"]), (DEFAULT_TTS_MAX_AUDIO_TOKS, False))
        # Remaining 4 tokens at end of unit with normal max_audio_toks.
        self.assertEqual(len(omni_a.tts_calls[2]["token_ids"]), 4)
        self.assertEqual((omni_a.tts_calls[2]["max_audio_toks"], omni_a.tts_calls[2]["reset"]), (DEFAULT_TTS_MAX_AUDIO_TOKS, False))
        # T2W held call 0 (6 < 10 -> 0 samples) and flushed on call 1 (6+6=12 >= 10 -> audio emitted!).
        self.assertEqual(omni_a.t2w_emitted_samples[0], 0)
        self.assertGreater(omni_a.t2w_emitted_samples[1], 0)
        self.assertTrue(omni_a.t2w_calls[1]["flush"])
        self.assertFalse(omni_a.t2w_calls[1]["reset"])
        self.assertEqual(len(bins_a), 2)

        # Case A2 (P1-1): Late short-burst callback after Thread-2 already accumulated 6 tokens in unit_tts_pairs
        #                 uses max_audio_toks == DEFAULT_TTS_MAX_AUDIO_TOKS (NOT DEFAULT_TTFA_BURST_AUDIO_TOKS=16!).
        burst_gate = threading.Event()
        burst_entered = threading.Event()

        class _DelayedBurstOmni(_BufferingT2wOmni):
            def tts_step(self, hidden_path, slots, token_ids, *, max_audio_toks=DEFAULT_TTS_MAX_AUDIO_TOKS, reset=False, text_eos=False):
                if len(self.tts_calls) == 0:
                    burst_entered.set()
                    burst_gate.wait(timeout=2.0)
                return super().tts_step(hidden_path, slots, token_ids, max_audio_toks=max_audio_toks, reset=reset, text_eos=text_eos)

        sent_a2: list[dict] = []
        bins_a2: list[bytes] = []
        u0_done_a2 = threading.Event()
        omni_a2 = _DelayedBurstOmni([6, 12, 10])
        runner_box_a2: list[DuplexSessionHandler] = []
        unit_a2 = [
            (T["<|speak|>"], 0),
            (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4),
            # 5 tokens accumulate BEFORE burst finishes, then 6th token triggers topup with len(unit_tts_pairs)==6!
            (W[" five"], 5), (W[" six"], 6), (W["one"], 7), (W[" two"], 8), (W[" three"], 9),
            (W[" four"], 10),
            (W[" five"], 11),
            (T["<|chunk_eos|>"], 12),
        ]

        def _release_at_9() -> None:
            burst_entered.wait(timeout=2.0)
            burst_gate.set()
            runner_box_a2[0]._acoustic.wait_idle(timeout=2.0)

        bridge_a2 = _PauseAfterNBridge([{"tokens": unit_a2}], tok=self.tok, pause_fn=_release_at_9, pause_at=9)
        msgs_a2: collections.deque[WsMessage] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "text", "async_acoustic": True, "unit_interval_ms": 5000}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "go"}).encode()),
        ])
        ws_a2 = _TopupWs(msgs_a2, u0_done_a2, sent_a2, bins_a2)
        runner_a2 = DuplexSessionHandler(ws_a2, self.svc, bridge=bridge_a2, omni=omni_a2)
        runner_box_a2.append(runner_a2)
        ws_a2.send_json = lambda p: (sent_a2.append(p), threading.Thread(target=lambda: (runner_a2._acoustic.wait_idle(timeout=2.0), u0_done_a2.set()), daemon=True).start() if p.get("type") == "unit.state" else None)  # type: ignore[method-assign]
        runner_a2.run()
        self.assertEqual(len(omni_a2.tts_calls), 3)
        self.assertEqual(len(omni_a2.tts_calls[1]["token_ids"]), 6)
        self.assertEqual(omni_a2.tts_calls[1]["max_audio_toks"], DEFAULT_TTS_MAX_AUDIO_TOKS)
        self.assertNotEqual(omni_a2.tts_calls[1]["max_audio_toks"], DEFAULT_TTFA_BURST_AUDIO_TOKS)

        # Case B: One-shot guarantee even if top-up STILL leaves < 10 codes (6 + 2 = 8 < 10 -> still only 1 top-up!).
        sent_b: list[dict] = []
        bins_b: list[bytes] = []
        u0_done_b = threading.Event()
        omni_b = _BufferingT2wOmni([6, 2, 10])
        runner_box_b: list[DuplexSessionHandler] = []
        bridge_b = _PauseAfterNBridge(
            [{"tokens": long_unit}],
            tok=self.tok,
            pause_fn=lambda: runner_box_b[0]._acoustic.wait_idle(timeout=2.0),
        )
        msgs_b: collections.deque[WsMessage] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "text", "async_acoustic": True, "unit_interval_ms": 5000}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "go"}).encode()),
        ])
        ws_b = _TopupWs(msgs_b, u0_done_b, sent_b, bins_b)
        runner_b = DuplexSessionHandler(ws_b, self.svc, bridge=bridge_b, omni=omni_b)
        runner_box_b.append(runner_b)
        ws_b.send_json = lambda p: (sent_b.append(p), threading.Thread(target=lambda: (runner_b._acoustic.wait_idle(timeout=2.0), u0_done_b.set()), daemon=True).start() if p.get("type") == "unit.state" else None)  # type: ignore[method-assign]
        runner_b.run()
        self.assertEqual(len(omni_b.tts_calls), 3)

        # Case B2: 0-code initial TTFA burst ([0, 10, 10]) also triggers the one-shot top-up cleanly.
        sent_b2: list[dict] = []
        bins_b2: list[bytes] = []
        u0_done_b2 = threading.Event()
        omni_b2 = _BufferingT2wOmni([0, 10, 10])
        runner_box_b2: list[DuplexSessionHandler] = []
        bridge_b2 = _PauseAfterNBridge(
            [{"tokens": long_unit}],
            tok=self.tok,
            pause_fn=lambda: runner_box_b2[0]._acoustic.wait_idle(timeout=2.0),
        )
        msgs_b2: collections.deque[WsMessage] = collections.deque([
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "text", "async_acoustic": True, "unit_interval_ms": 5000}).encode()),
            WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "go"}).encode()),
        ])
        ws_b2 = _TopupWs(msgs_b2, u0_done_b2, sent_b2, bins_b2)
        runner_b2 = DuplexSessionHandler(ws_b2, self.svc, bridge=bridge_b2, omni=omni_b2)
        runner_box_b2.append(runner_b2)
        ws_b2.send_json = lambda p: (sent_b2.append(p), threading.Thread(target=lambda: (runner_b2._acoustic.wait_idle(timeout=2.0), u0_done_b2.set()), daemon=True).start() if p.get("type") == "unit.state" else None)  # type: ignore[method-assign]
        runner_b2.run()
        self.assertEqual(len(omni_b2.tts_calls), 3)
        self.assertEqual(omni_b2.tts_calls[1]["token_ids"], [W[" five"], W[" six"]])
        self.assertEqual((omni_b2.tts_calls[1]["max_audio_toks"], omni_b2.tts_calls[1]["reset"]), (DEFAULT_TTS_MAX_AUDIO_TOKS, False))
        # Call 0 emitted 0 codes (skipped T2W), so top-up call 1 starts T2W (reset=True, flush=True) and emits audio!
        self.assertEqual(len(omni_b2.t2w_calls), 2)
        self.assertTrue(omni_b2.t2w_calls[0]["reset"])
        self.assertTrue(omni_b2.t2w_calls[0]["flush"])
        self.assertGreater(omni_b2.t2w_emitted_samples[0], 0)
        self.assertEqual(len(bins_b2), 2)

        # Case C: Initial burst >= 10 codes OR eos=True -> NO top-up (only 2 tts_calls: burst + end-of-unit).
        for counts, first_eos in (([10, 10], False), ([6, 10], True)):
            sent_c: list[dict] = []
            bins_c: list[bytes] = []
            u0_done_c = threading.Event()
            omni_c = _BufferingT2wOmni(counts, first_eos=first_eos)
            runner_box_c: list[DuplexSessionHandler] = []
            bridge_c = _PauseAfterNBridge(
                [{"tokens": long_unit}],
                tok=self.tok,
                pause_fn=lambda: runner_box_c[0]._acoustic.wait_idle(timeout=2.0),
            )
            msgs_c: collections.deque[WsMessage] = collections.deque([
                WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "session.start", "input_mode": "text", "async_acoustic": True, "unit_interval_ms": 5000}).encode()),
                WsMessage(opcode=OP_TEXT, payload=json.dumps({"type": "input.text", "text": "go"}).encode()),
            ])
            ws_c = _TopupWs(msgs_c, u0_done_c, sent_c, bins_c)
            runner_c = DuplexSessionHandler(ws_c, self.svc, bridge=bridge_c, omni=omni_c)
            runner_box_c.append(runner_c)
            ws_c.send_json = lambda p, sc=sent_c, rc=runner_c, dc=u0_done_c: (sc.append(p), threading.Thread(target=lambda: (rc._acoustic.wait_idle(timeout=2.0), dc.set()), daemon=True).start() if p.get("type") == "unit.state" else None)  # type: ignore[method-assign]
            runner_c.run()
            self.assertEqual(len(omni_c.tts_calls), 2, f"counts={counts} first_eos={first_eos}")
            self.assertFalse(runner_c._ttfa_short_burst_ready)

        # Case D (P1-2): Locked burst_id + gen rejects stale pre-barge-in or mismatched burst_id atomically.
        fake_ws_d = SimpleNamespace(closed=False, send_json=lambda _p: None, send_binary=lambda _b: None, close=lambda *_a: None)
        br_d = MockPolyDuplexBridge([], tok=self.tok)
        runner_d = DuplexSessionHandler(fake_ws_d, self.svc, bridge=br_d, omni=MockOmniSidecar(has_audio=False, has_tts=True, has_t2w=True))
        gen0 = runner_d._acoustic.generation
        runner_d._active_ttfa_burst_id = 7
        runner_d._on_short_ttfa_burst(gen0, 0)  # burst_id=0 (non-burst job) ignored
        self.assertFalse(runner_d._ttfa_short_burst_ready)
        runner_d._on_short_ttfa_burst(gen0, 6)  # stale burst_id ignored
        self.assertFalse(runner_d._ttfa_short_burst_ready)
        runner_d._on_short_ttfa_burst(gen0, 7)  # active burst_id accepted
        self.assertTrue(runner_d._ttfa_short_burst_ready)
        runner_d._trigger_barge_in_immediate(0.0)
        self.assertFalse(runner_d._ttfa_short_burst_ready)
        self.assertEqual(runner_d._active_ttfa_burst_id, 0)
        runner_d._on_short_ttfa_burst(gen0, 7)  # stale (gen0, bid=7) after barge-in ignored!
        self.assertFalse(runner_d._ttfa_short_burst_ready)
        br_d.close()

        # Case E (P1-2):
        #  E1) ttfa_first_tokens=0: Unit 0 end-of-unit job emitting <10 codes does NOT trigger mid-unit top-up in Unit 1.
        script_e1 = [
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (T["<|chunk_eos|>"], 3)]},
            {"tokens": [(W[" three"], 0), (W[" four"], 1), (W[" five"], 2), (W[" six"], 3), (T["<|turn_eos|>"], 4)]},
        ]
        omni_e1 = _BufferingT2wOmni([6, 10])
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script_e1, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni_e1
        with self._ws_session(
            {"type": "session.start", "input_mode": "text", "async_acoustic": True, "ttfa_first_tokens": 0, "unit_interval_ms": 5000}
        ) as cli:
            cli.send_json({"type": "input.text", "text": "u0"})
            while True:
                kind, val = cli.recv_any()
                if kind == "json" and val["type"] == "unit.state" and val["unit_index"] == 0:  # type: ignore[index]
                    break
            cli.send_json({"type": "input.text", "text": "u1"})
            got_u1_st = got_u1_audio = got_u1_bin = False
            while not (got_u1_st and got_u1_audio and got_u1_bin):
                kind, val = cli.recv_any()
                if kind == "binary":
                    if len(val) >= 9 and struct.unpack_from("<BII", val, 0)[1] == 1:  # type: ignore[arg-type]
                        got_u1_bin = True
                elif kind == "json":
                    if val["type"] == "unit.state" and val["unit_index"] == 1:  # type: ignore[index]
                        got_u1_st = True
                    elif val["type"] == "tts.audio" and val["unit_index"] == 1:  # type: ignore[index]
                        got_u1_audio = True
        self.assertEqual(len(omni_e1.tts_calls), 2)
        self.assertEqual(len(omni_e1.tts_calls[1]["token_ids"]), 4)

        #  E2) Late Unit-0 burst_job callback arriving AFTER Unit 0 queued its tail job (or across turn_eos into Turn 2)
        #      is ignored via invalidated burst_id (no spurious Unit-1 top-up, no Turn-2 double top-up).
        e2_u0_gate = threading.Event()
        e2_u0_entered = threading.Event()

        class _LateU0BurstOmni(_BufferingT2wOmni):
            def tts_step(self, hidden_path, slots, token_ids, *, max_audio_toks=DEFAULT_TTS_MAX_AUDIO_TOKS, reset=False, text_eos=False):
                if len(self.tts_calls) == 0:
                    e2_u0_entered.set()
                    e2_u0_gate.wait(timeout=2.0)
                return super().tts_step(hidden_path, slots, token_ids, max_audio_toks=max_audio_toks, reset=reset, text_eos=text_eos)

        script_e2 = [
            # Unit 0: 5 tokens -> burst(4) + tail(1) + <|chunk_eos|>; burst finishes LATE after Unit 0 ended!
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4), (W[" five"], 5), (T["<|chunk_eos|>"], 6)]},
            # Unit 1: 4 tokens + <|turn_eos|> -> must NOT fire a spurious top-up after token 2!
            {"tokens": [(W["one"], 0), (W[" two"], 1), (W[" three"], 2), (W[" four"], 3), (T["<|turn_eos|>"], 4)]},
        ]
        omni_e2 = _LateU0BurstOmni([6, 2, 10])
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script_e2, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni_e2
        try:
            with self._ws_session(
                {"type": "session.start", "input_mode": "text", "async_acoustic": True, "unit_interval_ms": 5000}
            ) as cli:
                cli.send_json({"type": "input.text", "text": "u0"})
                while True:
                    kind, val = cli.recv_any()
                    if kind == "json" and val["type"] == "unit.state" and val["unit_index"] == 0:  # type: ignore[index]
                        break
                self.assertTrue(e2_u0_entered.wait(timeout=2.0))
                # Release Unit 0's burst_job AFTER Unit 0 ended & queued its tail job; wait for both to finish (6+2=8<10!).
                e2_u0_gate.set()
                u0_codes_seen = 0
                while u0_codes_seen < 2:
                    kind, val = cli.recv_any()
                    if kind == "json" and val["type"] == "tts.codes" and val["unit_index"] == 0:  # type: ignore[index]
                        u0_codes_seen += 1
                # Now run Unit 1 (4 tokens + <|turn_eos|>): MUST be ONE TTS call (all 4 tokens), NO spurious Unit-1 top-up!
                cli.send_json({"type": "input.text", "text": "u1"})
                got_u1_st = got_u1_audio = got_u1_bin = False
                while not (got_u1_st and got_u1_audio and got_u1_bin):
                    kind, val = cli.recv_any()
                    if kind == "binary":
                        if len(val) >= 9 and struct.unpack_from("<BII", val, 0)[1] == 1:  # type: ignore[arg-type]
                            got_u1_bin = True
                    elif kind == "json":
                        if val["type"] == "unit.state" and val["unit_index"] == 1:  # type: ignore[index]
                            got_u1_st = True
                        elif val["type"] == "tts.audio" and val["unit_index"] == 1:  # type: ignore[index]
                            got_u1_audio = True
        finally:
            e2_u0_gate.set()
        self.assertEqual(len(omni_e2.tts_calls), 3)
        self.assertEqual(len(omni_e2.tts_calls[2]["token_ids"]), 4)

        #  E3) Cross-turn isolation: Turn 1 (4 tokens + <|turn_eos|>) delays burst_job (bid=1) past turn.eos;
        #      Turn 2 runs its own >=10-code burst (bid=2) -> late bid=1 callback cannot fire a Turn-2 top-up!
        e3_t1_gate = threading.Event()
        e3_t1_entered = threading.Event()

        class _CrossTurnBurstOmni(_BufferingT2wOmni):
            def tts_step(self, hidden_path, slots, token_ids, *, max_audio_toks=DEFAULT_TTS_MAX_AUDIO_TOKS, reset=False, text_eos=False):
                if len(self.tts_calls) == 0:
                    e3_t1_entered.set()
                    e3_t1_gate.wait(timeout=2.0)
                return super().tts_step(hidden_path, slots, token_ids, max_audio_toks=max_audio_toks, reset=reset, text_eos=text_eos)

        script_e3 = [
            # Turn 1 (Unit 0): 4 tokens (enqueues bid=1) + <|turn_eos|> (invalidates bid=1)
            {"tokens": [(T["<|speak|>"], 0), (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4), (T["<|turn_eos|>"], 5)]},
            # Turn 2 (Unit 1): 8 tokens + <|turn_eos|> -> burst(4, bid=2, >=10 codes) + tail(4) -> must be 2 TTS calls (NO top-up!)
            {"tokens": [
                (T["<|speak|>"], 0),
                (W["one"], 1), (W[" two"], 2), (W[" three"], 3), (W[" four"], 4),
                (W[" five"], 5), (W[" six"], 6), (W["one"], 7), (W[" two"], 8),
                (T["<|turn_eos|>"], 9),
            ]},
        ]
        # Calls: [0]=Turn1 burst(6<10), [1]=Turn1 eos-flush(0-tok -> 10), [2]=Turn2 burst(10>=10), [3]=Turn2 tail(10)
        omni_e3 = _CrossTurnBurstOmni([6, 10, 10, 10])
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge(script_e3, tok=self.tok)
        self.svc._duplex_omni_factory = lambda _s: omni_e3
        try:
            with self._ws_session(
                {"type": "session.start", "input_mode": "text", "async_acoustic": True, "unit_interval_ms": 5000}
            ) as cli:
                cli.send_json({"type": "input.text", "text": "t1"})
                while True:
                    kind, val = cli.recv_any()
                    if kind == "json" and val["type"] == "unit.state" and val["unit_index"] == 0:  # type: ignore[index]
                        break
                self.assertTrue(e3_t1_entered.wait(timeout=2.0))
                # Release Turn 1's short burst AFTER Turn 1 ended with turn_eos, then immediately send Turn 2!
                e3_t1_gate.set()
                cli.send_json({"type": "input.text", "text": "t2"})
                got_u1_st = False
                u1_eos_seq: int | None = None
                u1_eos_bin = False
                while not (got_u1_st and u1_eos_seq is not None and u1_eos_bin):
                    kind, val = cli.recv_any()
                    if kind == "binary":
                        if len(val) >= 9:  # type: ignore[arg-type]
                            _tag, u_idx, seq = struct.unpack_from("<BII", val, 0)  # type: ignore[arg-type]
                            if u_idx == 1 and u1_eos_seq is not None and seq == u1_eos_seq:
                                u1_eos_bin = True
                    elif kind == "json":
                        if val["type"] == "unit.state" and val["unit_index"] == 1:  # type: ignore[index]
                            got_u1_st = True
                        elif val["type"] == "tts.audio" and val["unit_index"] == 1 and val.get("eos"):  # type: ignore[index]
                            u1_eos_seq = int(val["seq"])  # type: ignore[index]
        finally:
            e3_t1_gate.set()
        # Total TTS calls: Turn 1 (burst + 0-tok eos flush) + Turn 2 (burst + 4-tok tail) = 4 (NO spurious Turn-2 top-up!).
        self.assertEqual(len(omni_e3.tts_calls), 4)
        self.assertEqual(len(omni_e3.tts_calls[2]["token_ids"]), 4)
        self.assertEqual(len(omni_e3.tts_calls[3]["token_ids"]), 4)

    def test_m5_6_audio_text_vision_hygiene(self):
        # 1. Native audio/text sessions run _vision_idle_down(force=True) BEFORE releasing pin (depth==1 during call)
        #    and BEFORE SOPEN, then drop _vision_deferred_depth to 0 iff idle-down != "busy".
        for mode in ("audio", "text"):
            order: list[str] = []
            depth_during_idle: list[int] = []

            class _OrderBridge(MockPolyDuplexBridge):
                def sopen(self, **kw):
                    order.append("sopen")
                    return super().sopen(**kw)

            def _fake_idle_down(force: bool = False) -> str:
                depth_during_idle.append(self.svc._vision_deferred_depth)
                order.append(f"idle_down:{force}")
                return "down"

            self.svc._vision_idle_down = _fake_idle_down  # type: ignore[method-assign]
            self.svc._duplex_bridge_factory = lambda _s, cls=_OrderBridge: cls([], tok=self.tok)
            self.svc._duplex_omni_factory = lambda _s: MockOmniSidecar(has_audio=False, has_tts=False)
            with self._ws_session({"type": "session.start", "input_mode": mode, "unit_interval_ms": 5000}):
                self.assertEqual(self.svc._vision_deferred_depth, 0, f"mode={mode}")
            self.assertEqual(self.svc._vision_deferred_depth, 0, f"mode={mode}")
            self.assertEqual(depth_during_idle, [1], f"mode={mode}")
            self.assertEqual(order, ["idle_down:True", "sopen"], f"mode={mode}")

        # 2. If _vision_idle_down returns "busy" under handle_duplex_websocket, keep pin at 1 during session, drop to 0 on close.
        self.svc._vision_idle_down = lambda force=False: "busy"  # type: ignore[method-assign]
        self.svc._duplex_bridge_factory = lambda _s: MockPolyDuplexBridge([], tok=self.tok)
        with self._ws_session({"type": "session.start", "input_mode": "audio", "unit_interval_ms": 5000}):
            self.assertEqual(self.svc._vision_deferred_depth, 1)
        self.assertEqual(self.svc._vision_deferred_depth, 0)

        # 3. Direct DuplexSessionRunner (without acquire_duplex_lease, depth==0) + "busy" idle-down leaves depth==0 (no leak!).
        self.assertEqual(self.svc._vision_deferred_depth, 0)
        self.svc._vision_idle_down = lambda force=False: "busy"  # type: ignore[method-assign]
        fake_ws_dir = SimpleNamespace(closed=False, send_json=lambda _p: None, send_binary=lambda _b: None, close=lambda *_a: None)
        br_dir = MockPolyDuplexBridge([], tok=self.tok)
        runner_dir = DuplexSessionHandler(fake_ws_dir, self.svc, bridge=br_dir, omni=MockOmniSidecar(has_audio=False, has_tts=False))
        try:
            runner_dir._start_session({"type": "session.start", "input_mode": "audio", "async_acoustic": False})
            self.assertEqual(self.svc._vision_deferred_depth, 0)
        finally:
            runner_dir._stop_event.set()
            with runner_dir._work_cond:
                runner_dir._work_cond.notify_all()
            if runner_dir._worker_thread is not None:
                runner_dir._worker_thread.join(timeout=2.0)
            br_dir.close()
        self.assertEqual(self.svc._vision_deferred_depth, 0)

        # 4. Omni mode keeps _vision_deferred_depth pinned at 1 and does NOT call _vision_idle_down.
        omni_idle_calls: list[bool] = []
        self.svc._vision_idle_down = lambda force=False: (omni_idle_calls.append(force) or "down")  # type: ignore[method-assign]
        with self._ws_session({"type": "session.start", "input_mode": "omni", "unit_interval_ms": 5000}):
            self.assertEqual(self.svc._vision_deferred_depth, 1)
        self.assertEqual(self.svc._vision_deferred_depth, 0)
        self.assertEqual(omni_idle_calls, [])


if __name__ == "__main__":
    unittest.main()
