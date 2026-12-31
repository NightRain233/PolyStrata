"""Unit tests for hardened HTTP/HTTPS orphan client disconnect detection (_probe_client_disconnected / _watch_client)."""
from __future__ import annotations

import errno
import select
import socket
import ssl
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve.server_parts import http_handler


def _loopback_pair() -> tuple[socket.socket, socket.socket]:
    """Create a connected TCP loopback socket pair (portable on Windows, Linux, and macOS)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.connect(("127.0.0.1", port))
    acc, _ = srv.accept()
    srv.close()
    return cli, acc


class _FakeSock:
    def __init__(self, *, recv_exc=None, recv_data=b"", so_err=0):
        self.recv_exc = recv_exc
        self.recv_data = recv_data
        self.so_err = so_err
        self.last_flags = None

    def getsockopt(self, level, optname):
        return self.so_err

    def recv(self, n, flags=0):
        self.last_flags = flags
        if self.recv_exc is not None:
            raise self.recv_exc
        return self.recv_data


class _FakeSelect:
    def __init__(self, r=(), x=(), exc=None):
        self.r = list(r)
        self.x = list(x)
        self.exc = exc

    def select(self, rlist, wlist, xlist, timeout):
        if self.exc is not None:
            raise self.exc
        return (self.r, [], self.x)


class TestProbeClientDisconnected(unittest.TestCase):
    def test_live_idle_socket_is_not_disconnected(self):
        cli, srv = _loopback_pair()
        try:
            self.assertFalse(http_handler._probe_client_disconnected(srv, select, socket))
        finally:
            cli.close()
            srv.close()

    def test_pipelined_unread_bytes_is_not_disconnected(self):
        cli, srv = _loopback_pair()
        try:
            cli.sendall(b"X")
            # Wait briefly for kernel delivery
            select.select([srv], [], [], 1.0)
            self.assertFalse(http_handler._probe_client_disconnected(srv, select, socket))
            # Byte must still be unconsumed (MSG_PEEK)
            self.assertEqual(srv.recv(1), b"X")
        finally:
            cli.close()
            srv.close()

    def test_clean_peer_fin_reports_disconnected(self):
        cli, srv = _loopback_pair()
        try:
            cli.shutdown(socket.SHUT_WR)
            cli.close()
            deadline = time.monotonic() + 2.0
            state = False
            while time.monotonic() < deadline:
                state = http_handler._probe_client_disconnected(srv, select, socket)
                if state is True:
                    break
                time.sleep(0.01)
            self.assertTrue(state)
        finally:
            srv.close()

    def test_hard_tcp_rst_reports_disconnected(self):
        cli, srv = _loopback_pair()
        try:
            cli.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            cli.close()
            deadline = time.monotonic() + 2.0
            state = False
            while time.monotonic() < deadline:
                state = http_handler._probe_client_disconnected(srv, select, socket)
                if state is True:
                    break
                time.sleep(0.01)
            self.assertTrue(state)
        finally:
            srv.close()

    def test_local_closed_socket_returns_none(self):
        cli, srv = _loopback_pair()
        try:
            srv.close()
            self.assertIsNone(http_handler._probe_client_disconnected(srv, select, socket))
        finally:
            cli.close()

    def test_errno_classification_and_so_error(self):
        # Disconnect errnos (e.g. ENOTCONN / ESHUTDOWN / WSAENETRESET / SSLEOFError) -> True
        for err in (
            OSError(errno.ENOTCONN, "not connected"),
            OSError(errno.ESHUTDOWN, "shutdown"),
            OSError(10052, "WSAENETRESET"),
            OSError(10054, "WSAECONNRESET"),
            ssl.SSLEOFError("eof"),
            ConnectionResetError("rst"),
        ):
            s = _FakeSock(recv_exc=err)
            self.assertTrue(http_handler._probe_client_disconnected(s, _FakeSelect(r=[s]), socket), repr(err))

        # Would-block / SSLWantRead -> False (still alive)
        for err in (
            BlockingIOError(errno.EAGAIN, "again"),
            ssl.SSLWantReadError("want read"),
            ssl.SSLWantWriteError("want write"),
            OSError(10035, "WSAEWOULDBLOCK"),
        ):
            s = _FakeSock(recv_exc=err)
            self.assertFalse(http_handler._probe_client_disconnected(s, _FakeSelect(r=[s]), socket), repr(err))

        # Local close (EBADF / WSAENOTSOCK / ValueError) -> None (quiet exit, no false disconnect)
        for err in (
            OSError(errno.EBADF, "bad fd"),
            OSError(10038, "WSAENOTSOCK"),
            ValueError("closed"),
        ):
            s = _FakeSock(recv_exc=err)
            self.assertIsNone(http_handler._probe_client_disconnected(s, _FakeSelect(r=[s]), socket), repr(err))

        # Exceptional socket with non-zero SO_ERROR -> True immediately even without readable
        s_err = _FakeSock(so_err=errno.ECONNRESET)
        self.assertTrue(http_handler._probe_client_disconnected(s_err, _FakeSelect(x=[s_err]), socket))

    def test_ssl_socket_uses_raw_tcp_peek_without_value_error(self):
        class _DummySSLSocket(ssl.SSLSocket):
            def __init__(self, pending_n: int):
                self._pending_n = pending_n

            def pending(self):
                return self._pending_n

            def getsockopt(self, level, optname):
                return 0

        # Buffered plaintext in OpenSSL -> False without touching raw socket
        s_buf = _DummySSLSocket(pending_n=12)
        self.assertFalse(http_handler._probe_client_disconnected(s_buf, _FakeSelect(r=[s_buf]), socket))

        # Empty OpenSSL buffer -> raw socket.socket.recv peek returning b"" reports True (EOF)
        s_eof = _DummySSLSocket(pending_n=0)
        with mock.patch.object(socket.socket, "recv", return_value=b"") as m_recv:
            self.assertTrue(http_handler._probe_client_disconnected(s_eof, _FakeSelect(r=[s_eof]), socket))
            m_recv.assert_called_once()

    def test_watch_client_cancels_quickly_on_disconnect(self):
        cli, srv = _loopback_pair()
        try:
            class _Svc:
                def __init__(self):
                    self.status_lock = threading.Lock()
                    self.active_cancels = set()
                    self.disconnected = threading.Event()

                def note_client_disconnect(self, cancel):
                    cancel.set()
                    self.disconnected.set()

            svc = _Svc()
            handler_cls = http_handler.make_handler(svc)
            h = handler_cls.__new__(handler_cls)
            h.connection = srv
            h.record = {}
            cancel = threading.Event()

            with mock.patch.object(http_handler, "_CLIENT_WATCH_INTERVAL_S", 0.05):
                h._watch_client(cancel)
                t0 = time.monotonic()
                cli.close()
                self.assertTrue(svc.disconnected.wait(timeout=1.5))
                elapsed = time.monotonic() - t0
                self.assertTrue(cancel.is_set())
                self.assertEqual(h.record.get("outcome"), "disconnected")
                self.assertLess(elapsed, 0.8)
                h.watch_done.set()
        finally:
            try:
                cli.close()
            except OSError:
                pass
            srv.close()

    def test_stop_watch_client_ignores_post_reply_client_close(self):
        cli, srv = _loopback_pair()
        try:
            class _Svc:
                def __init__(self):
                    self.status_lock = threading.Lock()
                    self.active_cancels = set()
                    self.disconnected = threading.Event()

                def note_client_disconnect(self, cancel):
                    cancel.set()
                    self.disconnected.set()

            svc = _Svc()
            handler_cls = http_handler.make_handler(svc)
            h = handler_cls.__new__(handler_cls)
            h.connection = srv
            h.record = {}
            cancel = threading.Event()

            with mock.patch.object(http_handler, "_CLIENT_WATCH_INTERVAL_S", 0.02):
                h._watch_client(cancel)
                h._stop_watch_client()
                cli.close()
                self.assertFalse(svc.disconnected.wait(timeout=0.15))
                self.assertFalse(cancel.is_set())
                self.assertNotIn("outcome", h.record)
        finally:
            try:
                cli.close()
            except OSError:
                pass
            srv.close()


if __name__ == "__main__":
    unittest.main()
