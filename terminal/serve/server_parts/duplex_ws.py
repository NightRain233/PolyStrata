"""Pure Python stdlib RFC 6455 WebSocket server for PolyStrata full-duplex sessions.

Zero external dependencies and zero new environment switches. Handles upgrade validation,
CSWSH origin enforcement, API-key authentication (Bearer header / x-api-key / subprotocol
``bearer.<key>`` without echoing secrets or accepting URL query keys), BaseHTTPRequestHandler
socket handoff (``body_read=True``, ``close_connection=True``, non-blocking ``rfile`` pre-buffer
drain, stall-timeout removal), masked frame decoding, fragmentation reassembly, control frames,
thread-safe sending, and background Ping keepalive.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import io
import json
import selectors
import socket
import ssl
import struct
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

from serve.server_parts.http_api import key_matches, origin_allowed

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_SUBPROTOCOL = "polystrata.v1"
OPENAI_REALTIME_SUBPROTOCOL = "realtime"
_OPENAI_KEY_SUBPROTO_PREFIX = "openai-insecure-api-key."

OP_CONTINUATION = 0x0
OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA

_VALID_OPCODES = frozenset({
    OP_CONTINUATION,
    OP_TEXT,
    OP_BINARY,
    OP_CLOSE,
    OP_PING,
    OP_PONG,
})

MAX_MESSAGE_BYTES = 8 * 1024 * 1024
MAX_CONTROL_PAYLOAD = 125
DEFAULT_KEEPALIVE_S = 10.0
DEFAULT_WRITE_TIMEOUT_S = 5.0
_RX_CHUNK_BYTES = 65536
_RX_COMPACT_THRESHOLD = 65536

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DESKTOP_ORIGIN_SCHEMES = frozenset({"app", "tauri", "file"})


class WsError(Exception):
    """Base error raised by the WebSocket transport."""


class WsProtocolError(WsError):
    """RFC 6455 protocol violation with the corresponding close status code."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = int(code)
        self.message = message


class WsClosed(WsError):
    """Raised when the WebSocket connection has been closed cleanly or abruptly."""

    def __init__(self, code: int = 1000, reason: str = ""):
        super().__init__(f"WebSocket closed ({code}: {reason})" if reason else f"WebSocket closed ({code})")
        self.code = int(code)
        self.reason = reason


@dataclass(frozen=True)
class WsMessage:
    """One complete reassembled RFC 6455 data message (text or binary)."""

    opcode: int
    payload: bytes

    @property
    def is_text(self) -> bool:
        return self.opcode == OP_TEXT

    @property
    def is_binary(self) -> bool:
        return self.opcode == OP_BINARY

    @property
    def text(self) -> str:
        return self.payload.decode("utf-8")


def compute_accept_key(ws_key: str) -> str:
    """Compute the RFC 6455 ``Sec-WebSocket-Accept`` header value."""
    digest = hashlib.sha1((ws_key.strip() + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _header_values(headers: Any, name: str) -> list[str]:
    if headers is None:
        return []
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        vals = get_all(name) or []
        return [str(v) for v in vals if v is not None]
    val = headers.get(name) if hasattr(headers, "get") else None
    return [str(val)] if val is not None else []


def _header_tokens(headers: Any, name: str) -> list[str]:
    tokens: list[str] = []
    for raw in _header_values(headers, name):
        for part in raw.split(","):
            tok = part.strip()
            if tok:
                tokens.append(tok)
    return tokens


def is_websocket_upgrade(handler: Any) -> bool:
    """Return True iff ``handler`` carries a valid RFC 6455 WebSocket upgrade request."""
    headers = getattr(handler, "headers", None)
    if headers is None:
        return False
    conn_tokens = {t.lower() for t in _header_tokens(headers, "Connection")}
    if "upgrade" not in conn_tokens:
        return False
    upgrade_tokens = {t.lower() for t in _header_tokens(headers, "Upgrade")}
    if "websocket" not in upgrade_tokens:
        return False
    version = (headers.get("Sec-WebSocket-Version") or "").strip()
    if version != "13":
        return False
    ws_key = (headers.get("Sec-WebSocket-Key") or "").strip()
    if not ws_key or not ws_key.isascii():
        return False
    return True


def is_ws_origin_allowed(origin: str, svc: Any = None, host: str | None = None) -> bool:
    """CSWSH guard when no API key is set: allow loopback, local desktop schemes, and configured trusted origins."""
    raw = (origin or "").strip()
    if not raw or raw.lower() == "null":
        return False
    scheme, sep, _rest = raw.partition("://")
    scheme_low = scheme.lower()
    if not sep or not scheme_low:
        return False
    if scheme_low in _DESKTOP_ORIGIN_SCHEMES:
        return True
    if scheme_low not in ("http", "https"):
        return False
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if hostname and (hostname in _LOOPBACK_HOSTS or hostname.endswith(".localhost")):
        return True
    if svc is not None:
        host_names = getattr(svc, "host_names", ()) or ()
        trusted = getattr(svc, "trusted_origins", ()) or ()
        cors = getattr(svc, "cors_origins", ()) or ()
        return origin_allowed(raw, host, host_names, [*trusted, *cors])
    return False


def _check_ws_auth(handler: Any, svc: Any) -> tuple[bool, int, str, str, str | None]:
    """Validate API-key auth or CSWSH Origin policy.

    Returns ``(ok, http_status, error_type, message, selected_subprotocol)``.
    Never accepts credentials from URL query parameters and never echoes ``bearer.<key>``,
    ``openai-insecure-api-key.<key>``, or an unoffered subprotocol (strict RFC 6455 §4.1).
    """
    headers = getattr(handler, "headers", None)
    proto_tokens = _header_tokens(headers, "Sec-WebSocket-Protocol")
    if WS_SUBPROTOCOL in proto_tokens:
        selected_proto: str | None = WS_SUBPROTOCOL
    elif OPENAI_REALTIME_SUBPROTOCOL in proto_tokens:
        selected_proto = OPENAI_REALTIME_SUBPROTOCOL
    else:
        selected_proto = None

    api_key = getattr(svc, "api_key", "") if svc is not None else ""
    if api_key:
        candidates: list[str] = []
        auth = (headers.get("Authorization") or "") if headers is not None else ""
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
            if tok:
                candidates.append(tok)
        x_key = (headers.get("x-api-key") or "").strip() if headers is not None else ""
        if x_key:
            candidates.append(x_key)
        for ptok in proto_tokens:
            if ptok.startswith("bearer.") and len(ptok) > 7:
                candidates.append(ptok[7:])
            elif ptok.startswith(_OPENAI_KEY_SUBPROTO_PREFIX) and len(ptok) > len(_OPENAI_KEY_SUBPROTO_PREFIX):
                candidates.append(ptok[len(_OPENAI_KEY_SUBPROTO_PREFIX) :])
        matched = False
        for cand in candidates:
            if key_matches(cand, api_key):
                matched = True
        if not matched:
            return (False, 401, "authentication_error", "missing or wrong API key", None)
        return (True, 101, "", "", selected_proto)

    origins = _header_values(headers, "Origin")
    if len(origins) > 1:
        return (False, 403, "forbidden", "multiple Origin headers are not allowed", None)
    if len(origins) == 1:
        host = headers.get("Host") if headers is not None else None
        if not is_ws_origin_allowed(origins[0], svc=svc, host=host):
            return (
                False,
                403,
                "forbidden",
                f"WebSocket origin {origins[0]!r} is not allowed without an API key",
                None,
            )
    return (True, 101, "", "", selected_proto)


def detect_realtime_protocol(handler: Any, selected_proto: str | None) -> str:
    """Classify a WebSocket upgrade as ``"polystrata"``, ``"openai"``, or ``"auto"``."""
    if selected_proto == WS_SUBPROTOCOL:
        return "polystrata"
    if selected_proto == OPENAI_REALTIME_SUBPROTOCOL:
        return "openai"
    headers = getattr(handler, "headers", None)
    for val in _header_values(headers, "OpenAI-Beta"):
        if "realtime" in val.lower():
            return "openai"
    raw_path = getattr(handler, "path", "") or ""
    if raw_path:
        try:
            qs = parse_qs(urlsplit(str(raw_path)).query, keep_blank_values=False)
        except ValueError:
            qs = {}
        for val in qs.get("protocol", ()):
            if val.strip().lower() == "openai":
                return "openai"
        for val in qs.get("model", ()):
            if val.strip():
                return "openai"
    return "auto"


def _send_http_error(handler: Any, status: int, err_type: str, message: str) -> None:
    payload = {"error": {"type": err_type, "message": message}}
    handler.close_connection = True
    json_fn = getattr(handler, "_json", None)
    if callable(json_fn):
        json_fn(status, payload)
        return
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Connection", "close")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()


def drain_rfile_buffer(rfile: Any, sock: Any) -> bytes:
    """Drain any pre-buffered bytes from ``handler.rfile`` without blocking on an empty socket."""
    if rfile is None:
        return b""
    if isinstance(rfile, io.BytesIO):
        return rfile.read()
    peek = getattr(rfile, "peek", None)
    read1 = getattr(rfile, "read1", None)
    if not callable(peek) or not callable(read1):
        return b""
    prev_timeout = None
    have_sock = sock is not None and hasattr(sock, "gettimeout") and hasattr(sock, "setblocking")
    try:
        if have_sock:
            prev_timeout = sock.gettimeout()
            sock.setblocking(False)
        try:
            peeked = peek(1)
        except (BlockingIOError, ssl.SSLWantReadError, ssl.SSLWantWriteError, OSError):
            return b""
        if not peeked:
            return b""
        try:
            return bytes(read1(len(peeked)))
        except (BlockingIOError, ssl.SSLWantReadError, ssl.SSLWantWriteError, OSError):
            return b""
    finally:
        if have_sock:
            try:
                sock.settimeout(prev_timeout)
            except OSError:
                pass


def apply_mask(data: bytes | bytearray | memoryview, mask: bytes) -> bytes:
    """Fast pure-stdlib RFC 6455 4-byte XOR masking/unmasking."""
    n = len(data)
    if n == 0:
        return b""
    if len(mask) != 4:
        raise ValueError("WebSocket mask must be 4 bytes")
    full_mask = mask * (n // 4) + mask[: n % 4]
    return (int.from_bytes(data, "little") ^ int.from_bytes(full_mask, "little")).to_bytes(n, "little")


def encode_frame(
    opcode: int,
    payload: bytes = b"",
    *,
    fin: bool = True,
    mask_key: bytes | None = None,
) -> bytes:
    """Encode a single RFC 6455 WebSocket frame (server frames use ``mask_key=None``)."""
    if opcode not in _VALID_OPCODES:
        raise ValueError(f"unsupported WebSocket opcode: 0x{opcode:x}")
    if opcode >= 0x8 and (not fin or len(payload) > MAX_CONTROL_PAYLOAD):
        raise ValueError("control frames must be unfragmented and <= 125 bytes")
    n = len(payload)
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    mask_bit = 0x80 if mask_key is not None else 0x00
    if n < 126:
        header = struct.pack("!BB", b0, mask_bit | n)
    elif n < 65536:
        header = struct.pack("!BBH", b0, mask_bit | 126, n)
    else:
        header = struct.pack("!BBQ", b0, mask_bit | 127, n)
    if mask_key is None:
        return header + payload
    if len(mask_key) != 4:
        raise ValueError("mask_key must be 4 bytes")
    return header + mask_key + apply_mask(payload, mask_key)


class WsConnection:
    """Thread-safe RFC 6455 WebSocket connection over a raw TCP/TLS socket."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        initial_buf: bytes = b"",
        require_mask: bool = True,
        max_message_bytes: int = MAX_MESSAGE_BYTES,
        keepalive_s: float = DEFAULT_KEEPALIVE_S,
        write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S,
        selected_subprotocol: str | None = None,
        realtime_protocol: str = "auto",
    ):
        self._sock = sock
        self._require_mask = bool(require_mask)
        self._max_message_bytes = int(max_message_bytes)
        self._keepalive_s = float(keepalive_s)
        self._write_timeout_s = max(0.05, float(write_timeout_s))
        self.selected_subprotocol: str | None = selected_subprotocol
        self.realtime_protocol: str = str(realtime_protocol or "auto")

        self._rx_buf = bytearray(initial_buf)
        self._rx_pos = 0
        self._frag_opcode: int | None = None
        self._frag_chunks: list[bytes] = []
        self._frag_size = 0

        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._fd_lock = threading.Lock()
        self._fd_users = 0
        self._closing_requested = False
        self._sock_closed = False

        self._closed = False
        self._close_sent = False
        self._close_code = 1000
        self._close_reason = ""
        self._closed_event = threading.Event()
        self._last_rx_at = time.monotonic()

        try:
            self._sock.setblocking(False)
        except OSError:
            pass

        self._selector: selectors.BaseSelector | None = selectors.DefaultSelector()
        try:
            self._selector.register(self._sock, selectors.EVENT_READ)
        except (OSError, ValueError):
            self._close_selector_and_sock_locked()
            self._closed = True
            self._closed_event.set()

        self._keepalive_thread: threading.Thread | None = None
        if self._keepalive_s > 0 and not self._closed:
            self._keepalive_thread = threading.Thread(
                target=self._keepalive_loop,
                daemon=True,
                name="strata-ws-keepalive",
            )
            self._keepalive_thread.start()

    @property
    def closed(self) -> bool:
        return self._closed

    def _close_selector_and_sock_locked(self) -> None:
        """Close selector and socket once no thread holds an active fd reference (caller holds `_fd_lock`)."""
        if self._sock_closed:
            return
        self._sock_closed = True
        sel = self._selector
        self._selector = None
        if sel is not None:
            try:
                sel.close()
            except OSError:
                pass
        try:
            self._sock.close()
        except OSError:
            pass

    def _acquire_fd(self) -> bool:
        with self._fd_lock:
            if self._sock_closed or self._closing_requested:
                return False
            self._fd_users += 1
            return True

    def _release_fd(self) -> None:
        with self._fd_lock:
            self._fd_users = max(0, self._fd_users - 1)
            if self._fd_users == 0 and self._closing_requested and not self._sock_closed:
                self._close_selector_and_sock_locked()

    def _shutdown_sock_best_effort(self) -> None:
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _keepalive_loop(self) -> None:
        miss_limit = max(self._keepalive_s * 3.5, 5.0)
        while not self._closed_event.wait(self._keepalive_s):
            if self._closed:
                return
            if time.monotonic() - self._last_rx_at > miss_limit:
                self.close(1001, "keepalive timeout")
                return
            try:
                self.send_ping(b"ka")
            except WsError:
                self.close(1006, "keepalive send failed")
                return

    def _write_all_bounded(self, data: bytes, timeout_s: float, *, allow_closed: bool = False) -> None:
        """Non-blocking chunked write with bounded selector timeout so slow peers can never deadlock `_send_lock`."""
        if not data:
            return
        if not self._acquire_fd():
            raise WsClosed(self._close_code, self._close_reason)
        wsel: selectors.BaseSelector | None = None
        try:
            view = memoryview(data)
            sent = 0
            total = len(data)
            deadline = time.monotonic() + max(0.05, float(timeout_s))
            while sent < total:
                if not allow_closed and self._closed:
                    raise WsClosed(self._close_code, self._close_reason)
                wait_event = selectors.EVENT_WRITE
                try:
                    n = self._sock.send(view[sent:])
                    if n <= 0:
                        raise OSError("socket send returned 0")
                    sent += n
                    continue
                except (BlockingIOError, ssl.SSLWantWriteError):
                    wait_event = selectors.EVENT_WRITE
                except ssl.SSLWantReadError:
                    wait_event = selectors.EVENT_READ
                except OSError as exc:
                    self._mark_closed(1006, str(exc))
                    self._shutdown_sock_best_effort()
                    raise WsClosed(1006, str(exc)) from None

                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    self._mark_closed(1006, "write timeout")
                    self._shutdown_sock_best_effort()
                    raise WsClosed(1006, "write timeout")
                if wsel is None:
                    wsel = selectors.DefaultSelector()
                    wsel.register(self._sock, wait_event)
                else:
                    try:
                        wsel.modify(self._sock, wait_event)
                    except (KeyError, ValueError):
                        wsel.register(self._sock, wait_event)
                try:
                    wsel.select(min(0.1, rem))
                except (OSError, ValueError) as exc:
                    self._mark_closed(1006, str(exc))
                    self._shutdown_sock_best_effort()
                    raise WsClosed(1006, str(exc)) from None
        finally:
            if wsel is not None:
                try:
                    wsel.close()
                except OSError:
                    pass
            self._release_fd()

    def _send_raw_frame(self, opcode: int, payload: bytes = b"", *, fin: bool = True) -> None:
        frame = encode_frame(opcode, payload, fin=fin, mask_key=None)
        with self._send_lock:
            if self._closed:
                raise WsClosed(self._close_code, self._close_reason)
            self._write_all_bounded(frame, self._write_timeout_s, allow_closed=False)

    def send_text(self, text: str) -> None:
        self._send_raw_frame(OP_TEXT, text.encode("utf-8"))

    def send_json(self, obj: Any) -> None:
        self.send_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))

    def send_binary(self, data: bytes) -> None:
        self._send_raw_frame(OP_BINARY, bytes(data))

    def send_ping(self, payload: bytes = b"") -> None:
        self._send_raw_frame(OP_PING, bytes(payload[:MAX_CONTROL_PAYLOAD]))

    def send_pong(self, payload: bytes = b"") -> None:
        self._send_raw_frame(OP_PONG, bytes(payload[:MAX_CONTROL_PAYLOAD]))

    def _mark_closed(self, code: int = 1000, reason: str = "") -> None:
        with self._state_lock:
            if not self._closed:
                self._closed = True
                self._close_code = int(code)
                self._close_reason = reason
                self._closed_event.set()

    def close(self, code: int = 1000, reason: str = "") -> None:
        """Atomically close connection without ever deadlocking on a blocked writer or racing `select()`."""
        # 1. Mark closed first so no new data frames can follow OP_CLOSE.
        self._mark_closed(code, reason)

        # 2. Best-effort non-blocking Close frame: never stall if a writer is blocked on a slow peer.
        reason_bytes = reason.encode("utf-8")[: MAX_CONTROL_PAYLOAD - 2].decode("utf-8", "ignore").encode("utf-8")
        payload = struct.pack("!H", int(code)) + reason_bytes
        if self._send_lock.acquire(blocking=False):
            try:
                if not self._close_sent:
                    self._close_sent = True
                    try:
                        self._write_all_bounded(
                            encode_frame(OP_CLOSE, payload, fin=True, mask_key=None),
                            min(0.5, self._write_timeout_s),
                            allow_closed=True,
                        )
                    except (WsError, OSError):
                        pass
            finally:
                self._send_lock.release()

        # 3. Lock-free shutdown wakes any blocked reader/writer immediately; actual fd/selector close runs once refcount hits 0.
        self._shutdown_sock_best_effort()
        with self._fd_lock:
            self._closing_requested = True
            if self._fd_users == 0 and not self._sock_closed:
                self._close_selector_and_sock_locked()

    def _fail_protocol(self, code: int, message: str) -> None:
        self.close(code, message)
        raise WsProtocolError(code, message)

    def _compact_rx(self) -> None:
        if self._rx_pos == 0:
            return
        if self._rx_pos >= len(self._rx_buf):
            self._rx_buf.clear()
            self._rx_pos = 0
        elif self._rx_pos >= _RX_COMPACT_THRESHOLD:
            del self._rx_buf[: self._rx_pos]
            self._rx_pos = 0

    def _try_parse_frame(self) -> tuple[bool, int, bytes] | None:
        avail = len(self._rx_buf) - self._rx_pos
        if avail < 2:
            return None
        pos = self._rx_pos
        b0 = self._rx_buf[pos]
        b1 = self._rx_buf[pos + 1]
        if b0 & 0x70:
            self._fail_protocol(1002, "non-zero reserved bits")
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        if opcode not in _VALID_OPCODES:
            self._fail_protocol(1002, f"unsupported opcode 0x{opcode:x}")
        masked = bool(b1 & 0x80)
        if self._require_mask and not masked:
            self._fail_protocol(1002, "client frame must be masked")
        if opcode >= 0x8 and not fin:
            self._fail_protocol(1002, "control frame must not be fragmented")

        len_code = b1 & 0x7F
        hdr_len = 2
        if len_code == 126:
            hdr_len += 2
        elif len_code == 127:
            hdr_len += 8
        if masked:
            hdr_len += 4
        if avail < hdr_len:
            return None

        off = pos + 2
        if len_code < 126:
            payload_len = len_code
        elif len_code == 126:
            payload_len = struct.unpack_from("!H", self._rx_buf, off)[0]
            off += 2
        else:
            payload_len = struct.unpack_from("!Q", self._rx_buf, off)[0]
            if payload_len & (1 << 63):
                self._fail_protocol(1002, "invalid 64-bit payload length")
            off += 8

        if opcode >= 0x8 and payload_len > MAX_CONTROL_PAYLOAD:
            self._fail_protocol(1002, "control frame payload exceeds 125 bytes")
        if payload_len > self._max_message_bytes:
            self._fail_protocol(1009, "message exceeds maximum size")
        if opcode == OP_CONTINUATION and self._frag_size + payload_len > self._max_message_bytes:
            self._fail_protocol(1009, "fragmented message exceeds maximum size")

        total_len = hdr_len + payload_len
        if avail < total_len:
            return None

        mask_key = b""
        if masked:
            mask_key = bytes(self._rx_buf[off : off + 4])
            off += 4
        raw_payload = bytes(self._rx_buf[off : off + payload_len])
        self._rx_pos = pos + total_len
        self._compact_rx()
        payload = apply_mask(raw_payload, mask_key) if masked else raw_payload
        self._last_rx_at = time.monotonic()
        return (fin, opcode, payload)

    def _read_more(self, deadline: float | None) -> bool:
        """Read more bytes from the socket up to ``deadline``. Returns False on timeout."""
        if self._closed:
            raise WsClosed(self._close_code, self._close_reason)
        if not self._acquire_fd():
            raise WsClosed(self._close_code, self._close_reason)
        try:
            has_tls_pending = isinstance(self._sock, ssl.SSLSocket) and self._sock.pending() > 0
            if not has_tls_pending:
                sel = self._selector
                if sel is None:
                    raise WsClosed(self._close_code, self._close_reason)
                wait = None if deadline is None else max(0.0, deadline - time.monotonic())
                if wait is not None and wait <= 0.0:
                    ready = sel.select(0.0)
                    if not ready:
                        return False
                else:
                    try:
                        ready = sel.select(wait)
                    except (OSError, ValueError):
                        self._mark_closed(1006, "selector closed")
                        raise WsClosed(self._close_code, self._close_reason) from None
                    if not ready:
                        return False

            try:
                chunk = self._sock.recv(_RX_CHUNK_BYTES)
            except (BlockingIOError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
                return False
            except OSError as exc:
                self._mark_closed(1006, str(exc))
                raise WsClosed(1006, str(exc)) from None

            if not chunk:
                self._mark_closed(1006, "peer disconnected")
                raise WsClosed(1006, "peer disconnected")
            self._rx_buf.extend(chunk)
            return True
        finally:
            self._release_fd()

    def recv_frame(self, timeout: float | None = 0.5) -> WsMessage | None:
        """Receive one complete data message (Text/Binary), handling Ping/Pong/Close/Continuation.

        Returns ``None`` on timeout without losing buffered partial frames.
        Raises ``WsClosed`` on clean/abrupt close and ``WsProtocolError`` on RFC violations.
        """
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        while True:
            parsed = self._try_parse_frame()
            if parsed is None:
                if self._closed:
                    raise WsClosed(self._close_code, self._close_reason)
                if not self._read_more(deadline):
                    return None
                continue

            fin, opcode, payload = parsed
            if opcode == OP_PING:
                try:
                    self.send_pong(payload)
                except WsClosed:
                    raise
                continue

            if opcode == OP_PONG:
                continue

            if opcode == OP_CLOSE:
                code = 1000
                reason = ""
                if len(payload) == 1:
                    self._fail_protocol(1002, "invalid 1-byte close payload")
                elif len(payload) >= 2:
                    code = struct.unpack_from("!H", payload, 0)[0]
                    try:
                        reason = payload[2:].decode("utf-8")
                    except UnicodeDecodeError:
                        self._fail_protocol(1007, "invalid UTF-8 in close reason")
                self.close(code, reason)
                raise WsClosed(code, reason)

            if opcode in (OP_TEXT, OP_BINARY):
                if self._frag_opcode is not None:
                    self._fail_protocol(1002, "new data frame before fragmented message ended")
                if fin:
                    if opcode == OP_TEXT:
                        try:
                            payload.decode("utf-8")
                        except UnicodeDecodeError:
                            self._fail_protocol(1007, "invalid UTF-8 in text frame")
                    return WsMessage(opcode=opcode, payload=payload)
                self._frag_opcode = opcode
                self._frag_chunks = [payload]
                self._frag_size = len(payload)
                continue

            if opcode == OP_CONTINUATION:
                if self._frag_opcode is None:
                    self._fail_protocol(1002, "unexpected continuation frame")
                if self._frag_size + len(payload) > self._max_message_bytes:
                    self._fail_protocol(1009, "fragmented message exceeds maximum size")
                self._frag_chunks.append(payload)
                self._frag_size += len(payload)
                if fin:
                    full_payload = b"".join(self._frag_chunks)
                    msg_opcode = self._frag_opcode
                    self._frag_opcode = None
                    self._frag_chunks.clear()
                    self._frag_size = 0
                    if msg_opcode == OP_TEXT:
                        try:
                            full_payload.decode("utf-8")
                        except UnicodeDecodeError:
                            self._fail_protocol(1007, "invalid UTF-8 in fragmented text message")
                    return WsMessage(opcode=msg_opcode, payload=full_payload)
                continue


def accept_websocket(
    handler: Any,
    svc: Any = None,
    *,
    keepalive_s: float = DEFAULT_KEEPALIVE_S,
    max_message_bytes: int = MAX_MESSAGE_BYTES,
    write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S,
) -> WsConnection | None:
    """Perform RFC 6455 handshake on a ``BaseHTTPRequestHandler`` and return a ``WsConnection``.

    Returns ``None`` if the upgrade was rejected with HTTP 400 / 401 / 403.
    """
    if not is_websocket_upgrade(handler):
        _send_http_error(handler, 400, "invalid_request_error", "invalid WebSocket upgrade headers")
        return None

    ok, status, err_type, message, selected_proto = _check_ws_auth(handler, svc)
    if not ok:
        _send_http_error(handler, status, err_type, message)
        return None

    ws_key = (handler.headers.get("Sec-WebSocket-Key") or "").strip()
    accept = compute_accept_key(ws_key)

    handler.send_response(101, "Switching Protocols")
    handler.send_header("Upgrade", "websocket")
    handler.send_header("Connection", "Upgrade")
    handler.send_header("Sec-WebSocket-Accept", accept)
    if selected_proto:
        handler.send_header("Sec-WebSocket-Protocol", selected_proto)
    handler.end_headers()
    handler.wfile.flush()

    # Critical BaseHTTPRequestHandler handoff invariants:
    # 1. Mark body_read=True so _drain_body() never touches the upgraded socket.
    # 2. Mark close_connection=True so handle() exits its HTTP keep-alive loop after WS ends.
    # 3. Drain any pipelined bytes already buffered in handler.rfile without blocking.
    # 4. Clear the 120 s HTTP stall timeout on the raw socket.
    handler.body_read = True
    handler.close_connection = True
    initial_buf = drain_rfile_buffer(getattr(handler, "rfile", None), getattr(handler, "connection", None))
    sock = handler.connection
    try:
        sock.settimeout(None)
    except OSError:
        pass

    realtime_protocol = detect_realtime_protocol(handler, selected_proto)

    return WsConnection(
        sock,
        initial_buf=initial_buf,
        require_mask=True,
        max_message_bytes=max_message_bytes,
        keepalive_s=keepalive_s,
        write_timeout_s=write_timeout_s,
        selected_subprotocol=selected_proto,
        realtime_protocol=realtime_protocol,
    )
