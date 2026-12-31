"""Skydive's optional preencoder and session-scoped reference protocol."""
import base64
import collections
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

from serve import images as images_api
from serve import server as S
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, Vision, serve
from serve.server_parts.vision_preencode import (
    FrameStore,
    MAX_EXPANDED,
    PREFIX,
    can_admit_preencode,
    checked_data,
    checked_data_bytes,
    frame_key,
    frame_key_bytes,
    parse_optional_scope,
    preencode,
    scope,
)
from serve.test_server import CTX, MockEngine, UnloadableEngine

ROOT = Path(__file__).resolve().parents[1]
URL = "data:image/jpeg;base64,AA=="
KEY = frame_key(URL)
URL2 = "data:image/png;base64,AQ=="
KEY2 = frame_key(URL2)
# Minimal valid 1x1 RGB PNG for unmocked Vision.normalize() + resident subprocess E2E test.
PNG_1X1_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
PNG_1X1_KEY = frame_key(PNG_1X1_URL)

FAKE_RESIDENT_READER = (
    "import os, struct, sys\n"
    "print('READY 16 own', flush=True)\n"
    "for line in sys.stdin:\n"
    "    p = line.split()\n"
    "    if p[:1] == ['QUIT']:\n"
    "        break\n"
    "    if p[:1] == ['ENC'] and len(p) == 3 and os.path.exists(p[1]):\n"
    "        hdr = struct.pack('<5i', 0x31455653, 4, 2, 2, 16)\n"
    "        open(p[2], 'wb').write(hdr + b'\\x00' * (4 * 16 * 4))\n"
    "        print('OK 4 2 2 1', flush=True)\n"
    "    else:\n"
    "        print('ERR unexpected', flush=True)\n"
)


def wire(*urls):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": u} for u in urls]}]


def owner(session="test", auth="Bearer A"):
    return scope({"x-linger-skydive-session-id": session, "Authorization": auth})


def service():
    reader = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True,
                             prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
                             lookup_emb_cached=Mock(return_value=None))
    return SimpleNamespace(vision=reader, fifo=threading.Lock(), draining=False, admission_reserved=0,
                           _batch_slots_busy=lambda: False,
                           slots_status=lambda queued=0: [{"id": 0, "phase": "idle", "is_processing": False}],
                           try_use_loaded_model=lambda _: contextlib.nullcontext((True, None)),
                           _concurrent_vision_encode_enabled=lambda: False,
                           _encode_vision_items=Mock(return_value={0: (object(), 748)}))


class VisionPreencodeTest(unittest.TestCase):
    def test_preencode_reuses_embeddings_without_generation(self):
        svc = service()
        for hit in (None, (object(), 748)):
            svc.vision.lookup_emb_cached.return_value = hit
            code, result = preencode(svc, owner(), {"image_url": URL}, threading.Event())
            self.assertEqual(code, 200)
            self.assertEqual(result, dict(status="ready", image_id=KEY, tokens=748, cached=bool(hit)))
        svc._encode_vision_items.assert_called_once()
        self.assertFalse(svc.fifo.locked())
        messages = wire(dict(url=PREFIX + KEY))
        self.assertEqual(svc.vision.frame_store.hydrate(owner(), messages), [])
        self.assertEqual(messages, wire(dict(url=URL)))

    def test_foreground_and_backpressure(self):
        svc = service()
        svc.admission_reserved = 1
        svc.slots_status = lambda queued=0: [{"id": 0, "phase": "generating", "is_processing": True}]
        self.assertEqual(preencode(svc, owner(), {}, None)[0], 429)
        svc._concurrent_vision_encode_enabled = lambda: True
        # Unowned foreground reservation must still be rejected even with concurrent encode enabled.
        self.assertEqual(preencode(svc, owner(), dict(image_url=URL), None)[0], 429)
        # Same-session foreground reservation allows concurrent preencode once store.worker is free.
        svc._inference_owners = collections.Counter({owner(): 1})
        with svc.vision.frame_store.worker:
            self.assertEqual(preencode(svc, owner(), {}, None)[0], 429)
        svc._encode_vision_items.assert_not_called()
        with svc.fifo:
            self.assertEqual(preencode(svc, owner(), dict(image_url=URL), None)[0], 200)

    def test_no_switch_no_load_and_cleanup_after_error(self):
        svc = service()
        svc.vision.alive = lambda: False
        self.assertEqual(preencode(svc, owner(), {}, None)[0], 503)
        svc.vision.alive = lambda: True
        svc._encode_vision_items.side_effect = ValueError("cancelled")
        with self.assertRaises(ValueError):
            preencode(svc, owner(), {"image_url": URL}, None)
        self.assertFalse(svc.fifo.locked())
        self.assertFalse(svc.vision.frame_store.worker.locked())
        self.assertFalse(svc.vision.frame_store.entries)

    def test_reference_expiry_session_and_credentials(self):
        clock = Mock(return_value=0)
        store = FrameStore(clock=clock, ttl=1)
        store.hydrate(owner(), wire(dict(url=URL, blob_key=KEY)))
        for who in (owner("another"), owner(auth="Bearer B")):
            self.assertEqual(store.hydrate(who, wire(dict(url=PREFIX + KEY))), [KEY])
        clock.return_value = 2
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [KEY])
        self.assertEqual(store.size, 0)

    def test_scope_matches_authorized_credential_normalization(self):
        canonical = scope({"x-linger-skydive-session-id": "s1", "Authorization": "Bearer secret"})
        self.assertEqual(canonical, scope({"X-Linger-Skydive-Session-Id": "s1", "authorization": "bearer  secret "}))
        self.assertEqual(canonical, scope({"x-linger-skydive-session-id": "s1", "x-api-key": "secret"}))
        self.assertEqual(canonical, scope({"x-linger-skydive-session-id": "s1", "X-API-Key": " secret "}))
        self.assertNotEqual(canonical, scope({"x-linger-skydive-session-id": "s1", "Authorization": "Bearer other"}))

    def test_hydrate_refreshes_ttl_and_lru_order(self):
        clock = Mock(return_value=0)
        store = FrameStore(clock=clock, ttl=10)
        store.remember(owner(), KEY, URL)
        clock.return_value = 5
        store.remember(owner(), KEY2, URL2)
        clock.return_value = 8
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [])
        clock.return_value = 16
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY2))), [KEY2])
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [])
        clock.return_value = 27
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [KEY])
        self.assertEqual(store.size, 0)

    def test_unload_refuses_active_preencode_lease_or_worker(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(frame_store=FrameStore(), unload=Mock())
        with svc.try_use_loaded_model(None) as (leased, _):
            self.assertTrue(leased)
            self.assertEqual(svc.unload(), "busy")
        with svc.vision.frame_store.worker:
            self.assertEqual(svc.unload(), "busy")
        self.assertTrue(eng.alive())
        self.assertEqual(svc.unload(), "unloaded")
        svc.vision.unload.assert_called_once()

    def test_http_routes_check_model_and_hydrate_across_auth_headers(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                      model_name="qwen4-35b")
        svc.api_key = "secret"
        svc.strict_model = True
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True,
                                     prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
                                     lookup_emb_cached=Mock(return_value=None),
                                     unload=Mock())
        svc._encode_vision_items = Mock(return_value={0: (object(), 748)})
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(path, body, headers):
            req = urllib.request.Request(
                base + path,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "0"}):
            code, _ = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": URL},
                           {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 404)
            code, body = post("/v1/chat/completions", {"model": "qwen4-35b", "messages": wire(dict(url=PREFIX + KEY))},
                              {"x-api-key": "secret", "X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Frames": "1"})
            self.assertEqual(code, 409)
            self.assertEqual(body["missingKeys"], [])

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}):
            code, body = post("/v1/vision/preencode", {"model": "wrong-model", "image_url": URL},
                              {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 404)
            self.assertEqual(body["error"]["code"], "model_not_found")
            svc._encode_vision_items.assert_not_called()

            code, body = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": URL},
                              {"Authorization": "bearer  secret ", "X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 200)
            self.assertEqual(body, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})

            # Missing key reports 409 with exact key, while the preencoded key resolves via x-api-key.
            code, body = post("/v1/chat/completions",
                              {"model": "qwen4-35b", "messages": wire(dict(url=PREFIX + KEY), dict(url=PREFIX + KEY2))},
                              {"x-api-key": "secret", "X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Frames": "1"})
            self.assertEqual(code, 409)
            self.assertEqual(body["missingKeys"], [KEY2])

    def test_http_routes_fail_closed_without_api_key(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.api_key = ""
        svc.strict_model = True
        store = FrameStore()
        store.remember(scope({"X-Linger-Skydive-Session-Id": "sess1"}), KEY, URL)
        svc.vision = SimpleNamespace(
            frame_store=store,
            alive=lambda: True,
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            unload=Mock(),
        )
        svc._encode_vision_items = Mock(return_value={0: (object(), 748)})
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(path, body, headers):
            req = urllib.request.Request(
                base + path,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}):
            code, body = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": URL},
                              {"X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 403)
            self.assertEqual(body, {"error": {"message": "vision preencode requires --api-key"}})
            svc._encode_vision_items.assert_not_called()

            # Even when an entry exists in frame_store, unauthenticated X-Skydive-Frames returns 409 with empty
            # missingKeys so clients fall back to inline images without probing key existence.
            code, body = post("/v1/chat/completions",
                              {"model": "qwen4-35b", "messages": wire(dict(url=PREFIX + KEY))},
                              {"X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Frames": "1"})
            self.assertEqual(code, 409)
            self.assertEqual(body, {"missingKeys": [], "error": "frame cache requires --api-key"})

            # Configuring svc.api_key restores both routes cleanly.
            svc.api_key = "secret"
            code, body = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": URL},
                              {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 200)
            self.assertEqual(body, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})

            code, body = post("/v1/chat/completions",
                              {"model": "qwen4-35b", "messages": wire(dict(url=PREFIX + KEY), dict(url=PREFIX + KEY2))},
                              {"x-api-key": "secret", "X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Frames": "1"})
            self.assertEqual(code, 409)
            self.assertEqual(body["missingKeys"], [KEY2])

    def test_elastic_reader_is_rejected_with_503(self):
        svc = service()
        svc.vision.elastic = True
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 503)
        self.assertEqual(reply, {"status": "unavailable", "reason": "elastic_vision"})
        svc._encode_vision_items.assert_not_called()
        self.assertFalse(svc.vision.frame_store.entries)

    def test_503_refusal_reasons_and_backward_compatible_status(self):
        # 1. Lease failures preserve status == reason (or "unavailable") and mirror into reason.
        for lease_reason, expected in (
            ("unloaded", "unloaded"),
            ("busy", "busy"),
            ("model_not_loaded", "model_not_loaded"),
            (None, "unavailable"),
        ):
            with self.subTest(lease_reason=lease_reason):
                svc = service()
                svc.draining = True  # not leased must take precedence over draining
                svc.try_use_loaded_model = lambda _, r=lease_reason: contextlib.nullcontext((False, r))
                code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
                self.assertEqual(code, 503)
                self.assertEqual(reply, {"status": expected, "reason": expected})

        # 2. Draining takes precedence over missing/dead reader.
        svc = service()
        svc.draining = True
        svc.vision = None
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 503)
        self.assertEqual(reply, {"status": "unavailable", "reason": "draining"})

        # 3. Missing vision reader.
        svc = service()
        svc.vision = None
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 503)
        self.assertEqual(reply, {"status": "unavailable", "reason": "no_vision_reader"})

        # 4. Elastic reader.
        svc = service()
        svc.vision.elastic = True
        svc.vision.alive = lambda: False
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 503)
        self.assertEqual(reply, {"status": "unavailable", "reason": "elastic_vision"})

        # 5. Reader starting asynchronously vs stopped.
        svc = service()
        svc.vision.alive = lambda: False
        svc.vision.is_starting = lambda: True
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 503)
        self.assertEqual(reply, {"status": "unavailable", "reason": "reader_starting"})

        svc.vision.is_starting = lambda: False
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 503)
        self.assertEqual(reply, {"status": "unavailable", "reason": "reader_not_running"})

    def test_macos_ram_gating_for_concurrent_preencode_during_foreground_load(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        eng.batch = 2
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: True,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            unload=Mock(),
        )
        svc._encode_vision_items = Mock(return_value={0: (object(), 748)})

        with patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "darwin"):
            # <= 24 GiB macOS remains guarded and returns 429 when foreground is busy.
            for small_ram in (16 * (1 << 30), 24 * (1 << 30)):
                with self.subTest(small_ram=small_ram), \
                        patch.object(S, "_darwin_total_ram_bytes", return_value=small_ram):
                    svc.admission_reserved = 1
                    try:
                        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
                        self.assertEqual(code, 429)
                        self.assertEqual(reply, {"status": "busy"})
                    finally:
                        svc.admission_reserved = 0

                    with svc.status_lock:
                        svc.live_reqs[1] = ({}, None)
                    try:
                        self.assertEqual(preencode(svc, owner(), {"image_url": URL}, threading.Event())[0], 429)
                    finally:
                        with svc.status_lock:
                            svc.live_reqs.clear()

                    with svc.fifo:
                        self.assertEqual(preencode(svc, owner(), {"image_url": URL}, threading.Event())[0], 429)
            svc._encode_vision_items.assert_not_called()

            # > 24 GiB macOS rejects unowned busy foreground and batch-mode fifo contention,
            # while allowing same-session actively generating foreground (batch without fifo, solo with fifo).
            with patch.object(S, "_darwin_total_ram_bytes", return_value=64 * (1 << 30)):
                # Unowned busy foreground -> 429 even on 64 GiB macOS.
                svc.reserve_inference()
                with svc.status_lock:
                    svc.status.update(busy=True, first_token=time.time(), queued=0)
                    svc.live_reqs[1] = ({}, None)
                try:
                    self.assertEqual(preencode(svc, owner(), {"image_url": URL}, threading.Event())[0], 429)
                finally:
                    svc.release_inference()
                    with svc.status_lock:
                        svc.status.update(busy=False, first_token=None, queued=0)
                        svc.live_reqs.clear()

                # Same-session generating in --batch 2 mode: rejected if fifo is locked (maintenance/image-gen),
                # allowed when fifo is free.
                svc.reserve_inference(owner=owner())
                with svc.status_lock:
                    svc.status.update(busy=True, first_token=time.time(), queued=0)
                    svc.live_reqs[1] = ({}, None)
                try:
                    with svc.fifo:
                        self.assertEqual(preencode(svc, owner(), {"image_url": URL}, threading.Event())[0], 429)
                    code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
                    self.assertEqual(code, 200)
                    self.assertEqual(reply, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})
                finally:
                    svc.release_inference(owner=owner())
                    with svc.status_lock:
                        svc.status.update(busy=False, first_token=None, queued=0)
                        svc.live_reqs.clear()
                svc._encode_vision_items.assert_called_once()

                # Same-session generating in solo mode (batch=0): allowed even while solo generation holds fifo.
                eng.batch = 0
                svc._encode_vision_items.reset_mock()
                svc.reserve_inference(owner=owner())
                with svc.status_lock:
                    svc.status.update(busy=True, first_token=time.time(), queued=0)
                try:
                    with svc.fifo:
                        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
                        self.assertEqual(code, 200)
                        self.assertEqual(reply, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})
                finally:
                    eng.batch = 2
                    svc.release_inference(owner=owner())
                    with svc.status_lock:
                        svc.status.update(busy=False, first_token=None, queued=0)
                svc._encode_vision_items.assert_called_once()

    def test_health_and_v1_status_capability_discovery_matrix(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def get(path, auth=False):
            hdrs = {"Authorization": "Bearer secret"} if auth else {}
            req = urllib.request.Request(base + path, headers=hdrs)
            with urllib.request.urlopen(req, timeout=10) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, headers, json.loads(resp.read())

        def assert_caps(expect_dedup: bool, expect_conc: bool, *, label: str):
            self.assertEqual(svc.vision_preencode_available(), expect_dedup, label)
            self.assertEqual(svc.vision_concurrent_preencode_available(), expect_conc, label)
            for ep in ("/health", "/api/health", "/v1/status"):
                code, hdrs, body = get(ep, auth=(ep == "/v1/status" and bool(svc.api_key)))
                self.assertEqual(code, 200, (label, ep))
                self.assertIs(body["linger_frame_dedup"], expect_dedup, (label, ep))
                self.assertIs(body["vision_concurrent_encode"], expect_conc, (label, ep))
                self.assertEqual(hdrs.get("x-linger-frame-dedup"), "1" if expect_dedup else None, (label, ep))
                self.assertEqual(hdrs.get("x-vision-concurrent-encode"), "1" if expect_conc else None, (label, ep))

        def make_reader(*, alive=True, is_starting=False, elastic=False, cpu_only=False, on_cpu=False):
            return SimpleNamespace(
                frame_store=FrameStore(),
                alive=lambda: alive,
                is_starting=lambda: is_starting,
                elastic=elastic,
                cpu_only=cpu_only,
                on_cpu=on_cpu,
                unload=Mock(),
            )

        with patch.object(sys, "platform", "linux"):
            # STRATA_VISION_PREENCODE=0 -> both False even with live resident reader + api_key + CONCURRENT=1.
            svc.api_key = "secret"
            svc.vision = make_reader()
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "0", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                assert_caps(False, False, label="preencode_env_off")

            # Missing --api-key -> both False even with both env vars on.
            svc.api_key = ""
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                assert_caps(False, False, label="missing_api_key")

            # Text-only (vision=None, has_vision=False) -> both False.
            svc.api_key = "secret"
            svc.vision = None
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                assert_caps(False, False, label="text_only")

            # In-process vision (has_vision()=True, vision=None) -> both False.
            orig_has_vision = svc.has_vision
            svc.has_vision = lambda: True
            try:
                with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                    assert_caps(False, False, label="in_process_vision_only")
            finally:
                svc.has_vision = orig_has_vision

            # Elastic vision -> both False.
            svc.vision = make_reader(elastic=True)
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                assert_caps(False, False, label="elastic_vision")

            # Stopped reader (alive=False, is_starting=False) -> both False.
            svc.vision = make_reader(alive=False, is_starting=False)
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                assert_caps(False, False, label="stopped_reader")

            # Starting resident reader (alive=False, is_starting=True) -> linger_frame_dedup=True.
            svc.vision = make_reader(alive=False, is_starting=True)
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "0"}):
                assert_caps(True, False, label="starting_reader_idle_only")
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                assert_caps(True, True, label="starting_reader_concurrent")

            # Live resident GPU reader + STRATA_VISION_CONCURRENT_ENCODE=0 -> dedup=True, concurrent=False.
            svc.vision = make_reader(alive=True)
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "0"}):
                assert_caps(True, False, label="live_gpu_concurrent_off")

            # Live resident GPU reader + STRATA_VISION_CONCURRENT_ENCODE=1 on Linux -> both True.
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                assert_caps(True, True, label="live_gpu_linux_concurrent_on")

            # CPU reader (on_cpu=True) -> dedup=True, concurrent=False.
            svc.vision = make_reader(alive=True, on_cpu=True)
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                assert_caps(True, False, label="live_on_cpu_concurrent_on")

            # Draining -> both False.
            svc.vision = make_reader(alive=True)
            svc.draining = True
            try:
                with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                    assert_caps(False, False, label="draining")
            finally:
                svc.draining = False

            # Unloaded engine -> both False.
            eng.unload()
            try:
                with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                    assert_caps(False, False, label="unloaded")
            finally:
                eng.restart()

        # Darwin RAM gating: 64 GiB -> both True; 16 GiB -> dedup=True, concurrent=False.
        svc.api_key = "secret"
        svc.vision = make_reader(alive=True)
        with patch.object(sys, "platform", "darwin"), \
                patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
            with patch.object(S, "_darwin_total_ram_bytes", return_value=64 * (1 << 30)):
                assert_caps(True, True, label="live_gpu_darwin_64g")
            with patch.object(S, "_darwin_total_ram_bytes", return_value=16 * (1 << 30)):
                assert_caps(True, False, label="live_gpu_darwin_16g")

    def test_log_vision_preencode_status_silent_by_default_and_diagnostic_when_requested(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.api_key = "secret"
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            unload=Mock(),
        )

        def capture(env):
            buf = io.StringIO()
            with patch.dict(os.environ, env, clear=False):
                for k in ("STRATA_VISION_PREENCODE", "STRATA_VISION_CONCURRENT_ENCODE"):
                    if k not in env:
                        os.environ.pop(k, None)
                with contextlib.redirect_stdout(buf):
                    svc.log_vision_preencode_status()
            return buf.getvalue()

        # Default (both unset or "0"): prints zero lines.
        self.assertEqual(capture({}), "")
        self.assertEqual(capture({"STRATA_VISION_PREENCODE": "0", "STRATA_VISION_CONCURRENT_ENCODE": "0"}), "")

        with patch.object(sys, "platform", "linux"):
            # Preencode enabled, idle-only.
            out = capture({"STRATA_VISION_PREENCODE": "1"})
            self.assertEqual(
                out.strip(),
                "[strata] vision: preencode enabled (idle-only; set STRATA_VISION_CONCURRENT_ENCODE=1 for concurrent encode)",
            )

            # Preencode + concurrent active.
            out = capture({"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"})
            self.assertEqual(out.strip(), "[strata] vision: preencode enabled (concurrent encode active)")

            # Preencode active, concurrent inactive (cpu_vision).
            svc.vision.on_cpu = True
            out = capture({"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"})
            self.assertIn("[strata] vision: preencode enabled (concurrent encode inactive: cpu_vision - ", out)
            svc.vision.on_cpu = False

            # Preencode requested but inactive (missing api_key).
            svc.api_key = ""
            out = capture({"STRATA_VISION_PREENCODE": "1"})
            self.assertIn("[strata] vision: STRATA_VISION_PREENCODE=1 requested but inactive (api_key_required: ", out)
            svc.api_key = "secret"

            # Preencode requested but inactive (elastic_vision).
            svc.vision.elastic = True
            out = capture({"STRATA_VISION_PREENCODE": "1"})
            self.assertIn("[strata] vision: STRATA_VISION_PREENCODE=1 requested but inactive (elastic_vision: ", out)
            svc.vision.elastic = False

            # Concurrent only (without STRATA_VISION_PREENCODE=1): active.
            out = capture({"STRATA_VISION_CONCURRENT_ENCODE": "1"})
            self.assertEqual(
                out.strip(),
                "[strata] vision: concurrent GPU vision encode enabled (STRATA_VISION_CONCURRENT_ENCODE=1)",
            )

            # Concurrent only: inactive (elastic_vision).
            svc.vision.elastic = True
            out = capture({"STRATA_VISION_CONCURRENT_ENCODE": "1"})
            self.assertIn("[strata] vision: STRATA_VISION_CONCURRENT_ENCODE=1 requested but inactive (elastic_vision: ", out)
            svc.vision.elastic = False

        # Darwin <= 24 GiB diagnostic for both combined and standalone concurrent encode.
        with patch.object(sys, "platform", "darwin"), \
                patch.object(S, "_darwin_total_ram_bytes", return_value=16 * (1 << 30)):
            out = capture({"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"})
            self.assertIn("[strata] vision: preencode enabled (concurrent encode inactive: darwin_small_ram - ", out)
            out = capture({"STRATA_VISION_CONCURRENT_ENCODE": "1"})
            self.assertIn(
                "[strata] vision: STRATA_VISION_CONCURRENT_ENCODE=1 requested but inactive (darwin_small_ram: ",
                out,
            )

    def test_log_vision_preencode_status_dual_env_when_preencode_inactive(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.api_key = ""  # makes STRATA_VISION_PREENCODE=1 inactive (api_key_required)
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            unload=Mock(),
        )

        def capture(env):
            buf = io.StringIO()
            with patch.dict(os.environ, env, clear=False):
                with contextlib.redirect_stdout(buf):
                    svc.log_vision_preencode_status()
            return buf.getvalue().splitlines()

        # Both env vars=1, missing --api-key, eligible Linux resident GPU reader:
        # emits preencode inactive line AND concurrent GPU encode active line.
        with patch.object(sys, "platform", "linux"):
            lines = capture({"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"})
            self.assertEqual(len(lines), 2, lines)
            self.assertIn("STRATA_VISION_PREENCODE=1 requested but inactive (api_key_required:", lines[0])
            self.assertEqual(
                lines[1],
                "[strata] vision: concurrent GPU vision encode enabled (STRATA_VISION_CONCURRENT_ENCODE=1)",
            )

        # Both env vars=1, missing --api-key, 16 GiB macOS:
        # emits BOTH api_key_required and darwin_small_ram diagnostics.
        with patch.object(sys, "platform", "darwin"), \
                patch.object(S, "_darwin_total_ram_bytes", return_value=16 * (1 << 30)):
            lines = capture({"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"})
            self.assertEqual(len(lines), 2, lines)
            self.assertIn("STRATA_VISION_PREENCODE=1 requested but inactive (api_key_required:", lines[0])
            self.assertIn("STRATA_VISION_CONCURRENT_ENCODE=1 requested but inactive (darwin_small_ram:", lines[1])

    def test_preencode_mid_call_on_cpu_flip_never_enters_blocking_quiesce_or_fifo(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        eng.batch = 2

        # Case 1: on_cpu flips True during prepare_keys() (before _encode_vision_items) -> 429 fast skip.
        svc1 = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        reader1 = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            lookup_emb_cached=Mock(return_value=None),
            unload=Mock(),
        )

        def _flip_during_prepare(_imgs, _cancel=None):
            reader1.on_cpu = True
            return [(b"0", "k", "m")]

        reader1.prepare_keys = _flip_during_prepare
        svc1.vision = reader1
        svc1._encode_vision_items = Mock(side_effect=AssertionError("must skip before _encode_vision_items"))
        quiesce_calls1 = 0

        @contextlib.contextmanager
        def _forbid_quiesce1(*_a, **_kw):
            nonlocal quiesce_calls1
            quiesce_calls1 += 1
            raise AssertionError("preencode must never enter blocking _quiesce_batch")
            yield  # pragma: no cover

        svc1._quiesce_batch = _forbid_quiesce1
        with patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "linux"):
            svc1.reserve_inference(owner=owner())
            with svc1.status_lock:
                svc1.status.update(busy=True, first_token=time.time(), queued=0)
                svc1.live_reqs[1] = ({}, None)
            try:
                code, reply = preencode(svc1, owner(), {"image_url": URL}, threading.Event())
            finally:
                svc1.release_inference(owner=owner())
                with svc1.status_lock:
                    svc1.status.update(busy=False, first_token=None, queued=0)
                    svc1.live_reqs.clear()
        self.assertEqual(code, 429)
        self.assertEqual(reply, {"status": "busy"})
        self.assertEqual(quiesce_calls1, 0)
        svc1._encode_vision_items.assert_not_called()

        # Case 2a (batch=2): on_cpu flips True inside _encode_vision_items (during _wait_vision_ready) ->
        # allow_quiesce=False + holding_fifo=True prevent blocking _quiesce_batch and fifo re-acquisition.
        svc2 = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        reader2 = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            encode_all=Mock(return_value=[(object(), 748)]),
            unload=Mock(),
        )
        svc2.vision = reader2
        quiesce_calls2 = 0

        @contextlib.contextmanager
        def _forbid_quiesce2(*_a, **_kw):
            nonlocal quiesce_calls2
            quiesce_calls2 += 1
            raise AssertionError("preencode must never enter blocking _quiesce_batch even if on_cpu flips mid-call")
            yield  # pragma: no cover

        def _flip_during_wait(*_a, **_kw):
            reader2.on_cpu = True

        svc2._quiesce_batch = _forbid_quiesce2
        svc2._wait_vision_ready = _flip_during_wait
        with patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "linux"):
            svc2.reserve_inference(owner=owner())
            with svc2.status_lock:
                svc2.status.update(busy=True, first_token=time.time(), queued=0)
                svc2.live_reqs[1] = ({}, None)
            try:
                code, reply = preencode(svc2, owner(), {"image_url": URL}, threading.Event())
            finally:
                svc2.release_inference(owner=owner())
                with svc2.status_lock:
                    svc2.status.update(busy=False, first_token=None, queued=0)
                    svc2.live_reqs.clear()
        self.assertEqual(code, 200)
        self.assertEqual(reply, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})
        self.assertEqual(quiesce_calls2, 0)
        reader2.encode_all.assert_called_once()
        self.assertFalse(reader2.frame_store.worker.locked())

        # Case 2b (solo, batch=0): with svc.fifo held by solo generation, on_cpu flip inside _wait_vision_ready
        # still never re-acquires svc.fifo or enters _quiesce_batch.
        eng_solo = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc3 = Service(eng_solo, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        reader3 = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            encode_all=Mock(return_value=[(object(), 748)]),
            unload=Mock(),
        )
        svc3.vision = reader3
        svc3._quiesce_batch = _forbid_quiesce2
        svc3._wait_vision_ready = lambda *_a, **_kw: setattr(reader3, "on_cpu", True)
        with patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "linux"):
            svc3.reserve_inference(owner=owner())
            with svc3.status_lock:
                svc3.status.update(busy=True, first_token=time.time(), queued=0)
            try:
                with svc3.fifo:
                    code, reply = preencode(svc3, owner(), {"image_url": URL}, threading.Event())
            finally:
                svc3.release_inference(owner=owner())
                with svc3.status_lock:
                    svc3.status.update(busy=False, first_token=None, queued=0)
        self.assertEqual(code, 200)
        self.assertEqual(reply, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})
        self.assertEqual(quiesce_calls2, 0)
        reader3.encode_all.assert_called_once()
        self.assertFalse(reader3.frame_store.worker.locked())

    def test_vision_capability_helpers_snapshot_vision_once(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)

        class _FlippingVisionService(Service):
            def __init__(self, *args, **kwargs):
                self._vision_seq = []
                self.vision_reads = 0
                super().__init__(*args, **kwargs)

            @property
            def vision(self):
                self.vision_reads += 1
                if self._vision_seq:
                    return self._vision_seq.pop(0)
                return None

            @vision.setter
            def vision(self, value):
                self._vision_seq = [value]

        resident = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
        )
        elastic = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=True,
            cpu_only=False,
            on_cpu=False,
        )

        svc = _FlippingVisionService(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.api_key = "secret"

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "linux"):
            # vision_preencode_status snapshots self.vision once (second read would return None).
            svc._vision_seq = [resident, None]
            svc.vision_reads = 0
            self.assertEqual(svc.vision_preencode_status(), (True, None))
            self.assertEqual(svc.vision_reads, 1)

            # _concurrent_vision_encode_status snapshots self.vision once (second read would return elastic).
            svc._vision_seq = [resident, elastic]
            svc.vision_reads = 0
            self.assertEqual(svc._concurrent_vision_encode_status(), (True, None))
            self.assertEqual(svc.vision_reads, 1)

            # vision_preencode_capabilities snapshots self.vision once across both checks.
            svc._vision_seq = [resident, None]
            svc.vision_reads = 0
            self.assertEqual(svc.vision_preencode_capabilities(), (True, True))
            self.assertEqual(svc.vision_reads, 1)

            svc._vision_seq = [elastic, resident]
            svc.vision_reads = 0
            self.assertEqual(svc.vision_preencode_capabilities(), (False, False))
            self.assertEqual(svc.vision_reads, 1)

            # log_vision_preencode_status also snapshots self.vision once.
            svc._vision_seq = [resident, None]
            svc.vision_reads = 0
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                svc.log_vision_preencode_status()
            self.assertEqual(svc.vision_reads, 1)
            self.assertEqual(buf.getvalue().strip(), "[strata] vision: preencode enabled (concurrent encode active)")

    def test_start_async_completion_race_order_in_status_and_preencode(self):
        # 1. preencode() re-checks alive() when is_starting() is False after initial alive()==False,
        # closing the start_async() completion transition window.
        svc = service()
        alive_results = iter([False, True])
        svc.vision.alive = lambda: next(alive_results, True)
        svc.vision.is_starting = lambda: False
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 200)
        self.assertEqual(reply, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})

        # 2. vision_preencode_status() checks is_starting() strictly BEFORE alive().
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        real_svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        real_svc.api_key = "secret"
        calls: list[str] = []

        def _starting_true():
            calls.append("is_starting")
            return True

        def _alive_true():
            calls.append("alive")
            return True

        def _starting_false():
            calls.append("is_starting")
            return False

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}):
            real_svc.vision = SimpleNamespace(elastic=False, is_starting=_starting_true, alive=_alive_true)
            self.assertEqual(real_svc.vision_preencode_status(), (True, None))
            self.assertEqual(calls, ["is_starting"])

            calls.clear()
            real_svc.vision = SimpleNamespace(elastic=False, is_starting=_starting_false, alive=_alive_true)
            self.assertEqual(real_svc.vision_preencode_status(), (True, None))
            self.assertEqual(calls, ["is_starting", "alive"])

    def test_non_concurrent_batch_live_reqs_and_replicas_return_429_without_quiesce(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        eng.batch = 2
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True, elastic=False,
                                     prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
                                     lookup_emb_cached=Mock(return_value=None), unload=Mock())
        seen_quiescing = []

        def fake_encode(*_a, **_kw):
            seen_quiescing.append((svc._vision_quiescing, svc._vision_quiesce_depth))
            return {0: (object(), 748)}

        svc._encode_vision_items = Mock(side_effect=fake_encode)

        # Active --batch live_reqs must yield 429 immediately without tripping _vision_quiescing.
        with svc.status_lock:
            svc.live_reqs[1] = ({}, None)
        try:
            self.assertEqual(preencode(svc, owner(), {"image_url": URL}, threading.Event())[0], 429)
            self.assertFalse(svc._vision_quiescing)
            self.assertEqual(svc._vision_quiesce_depth, 0)
        finally:
            with svc.status_lock:
                svc.live_reqs.clear()

        # Replicas engine busy slot is detected by _batch_slots_busy() -> 429.
        eng.engines = [SimpleNamespace(slot_busy=[False]), SimpleNamespace(slot_busy=[True])]
        try:
            self.assertTrue(svc._batch_slots_busy())
            self.assertEqual(preencode(svc, owner(), {"image_url": URL}, threading.Event())[0], 429)
        finally:
            del eng.engines

        # Idle --batch service reserves quiesce non-blockingly around encode, then clears it.
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 200)
        self.assertEqual(reply["image_id"], KEY)
        self.assertEqual(seen_quiescing, [(True, 1)])
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(svc._vision_quiesce_depth, 0)

    def test_ephemeral_pin_skip_bypasses_hydrate_without_409(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True, unload=Mock())
        svc.unload()
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        body = {
            "model": "qwen4-35b",
            "stream": False,
            "strata_pin": {"name": "warm", "resident": "cache"},
            "messages": wire(dict(url=PREFIX + KEY)),
        }
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-Skydive-Frames": "1"},
            method="POST",
        )
        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "0"}):
            with urllib.request.urlopen(req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read())
        self.assertTrue(payload["strata_pin"]["skipped"])
        self.assertEqual(payload["strata_pin"]["reason"], "unloaded")

    def test_unload_orphan_encoder_and_images_make_room_sync_with_preencode(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        vision_alive = [True]
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: vision_alive[0],
            unload=Mock(side_effect=lambda: vision_alive.__setitem__(0, False)),
        )
        # Engine already died, but preencode still holds frame_store.worker -> unload returns busy.
        eng.unload()
        with svc.vision.frame_store.worker:
            self.assertEqual(svc.unload(), "busy")
        svc.vision.unload.assert_not_called()
        self.assertEqual(svc.unload(), "not loaded")
        svc.vision.unload.assert_called_once()

        # images._make_room(policy="unload") waits for frame_store.worker before unloading vision.
        svc.vision.unload.reset_mock()
        vision_alive[0] = True
        gen = SimpleNamespace(dir=Path(tempfile.gettempdir()), _say=lambda _m: None)
        order = []
        svc.vision.unload.side_effect = lambda: order.append("vision_unload")
        svc.vision.frame_store.worker.acquire()
        done = threading.Event()

        def run_make_room():
            images_api._make_room(svc, gen, "unload", 0)
            done.set()

        t = threading.Thread(target=run_make_room)
        t.start()
        time.sleep(0.08)
        self.assertFalse(done.is_set())
        self.assertEqual(order, [])
        order.append("worker_release")
        svc.vision.frame_store.worker.release()
        t.join(timeout=5)
        self.assertTrue(done.is_set())
        self.assertEqual(order, ["worker_release", "vision_unload"])

    def test_gpu_turn_cancel_while_waiting_preencode_resets_busy_without_saving_session(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        eng.session_file = Mock(return_value={"tokens": 10})
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True, unload=Mock())
        gen = SimpleNamespace(
            cfg={"gpu_policy": "unload"},
            reload="lazy",
            dir=Path(tempfile.gettempdir()),
            _say=lambda _m: None,
        )
        cancel = threading.Event()
        svc.vision.frame_store.worker.acquire()
        try:
            def trigger_cancel():
                time.sleep(0.05)
                cancel.set()

            t = threading.Thread(target=trigger_cancel)
            t.start()
            with self.assertRaises(Exception):
                with images_api.gpu_turn(svc, gen, {"width": 512, "height": 512}, cancel):
                    self.fail("gpu_turn should have cancelled while waiting for preencode")
            t.join(timeout=5)
        finally:
            svc.vision.frame_store.worker.release()
        self.assertFalse(svc.status["busy"])
        self.assertFalse(svc.fifo.locked())
        eng.session_file.assert_not_called()
        svc.vision.unload.assert_not_called()
        self.assertTrue(eng.alive())

    def test_gpu_turn_and_make_room_timeout_waiting_preencode_worker_cleans_up_state(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        eng.batch = 2
        eng.ctl = threading.Lock()
        eng.session_file = Mock(return_value={"tokens": 10})
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True, unload=Mock())
        notes: list[str] = []
        gen = SimpleNamespace(
            cfg={"gpu_policy": "unload", "max_n": 1, "max_side": 1024},
            policy="unload",
            reload="lazy",
            dir=Path(tempfile.gettempdir()),
            _say=notes.append,
        )
        svc.vision.frame_store.worker.acquire()
        try:
            with patch.object(images_api, "VISION_UNLOAD_WAIT_S", 0.1):
                t0 = time.monotonic()
                with self.assertRaisesRegex(images_api.ImageJobFailed, "timed out waiting for vision preencode worker"):
                    with images_api.gpu_turn(svc, gen, {"width": 512, "height": 512}):
                        self.fail("gpu_turn should have timed out while worker lock was held")
                elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.0)
            self.assertTrue(any("timed out waiting for vision preencode worker" in m for m in notes))
            self.assertFalse(svc.status["busy"])
            self.assertEqual(svc.status["queued"], 0)
            self.assertFalse(svc.fifo.locked())
            self.assertFalse(eng.ctl.locked())
            self.assertTrue(svc.vision.frame_store.worker.locked())
            eng.session_file.assert_not_called()
            svc.vision.unload.assert_not_called()
            self.assertTrue(eng.alive())

            # Over HTTP, /v1/images/generations maps ImageJobFailed cleanly to 500 JSON and leaves busy=False.
            svc.images = gen
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            req = urllib.request.Request(
                f"http://127.0.0.1:{httpd.server_address[1]}/v1/images/generations",
                data=json.dumps({"prompt": "a red fox", "size": "512x512"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with patch.object(images_api, "VISION_UNLOAD_WAIT_S", 0.1):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=10)
            with ctx.exception as err:
                self.assertEqual(err.code, 500)
                payload = json.loads(err.read())
            self.assertEqual(payload["error"]["code"], "image_generation_failed")
            self.assertIn("timed out waiting for vision preencode worker", payload["error"]["message"])
            self.assertFalse(svc.status["busy"])
            self.assertFalse(svc.fifo.locked())
            self.assertFalse(eng.ctl.locked())
        finally:
            svc.vision.frame_store.worker.release()

    def test_concurrent_preencode_never_acquires_fifo_if_reader_dies_mid_call(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        reader_alive = [True]
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            elastic=False,
            cpu_only=False,
            alive=lambda: reader_alive[0],
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            encode_all=Mock(side_effect=ValueError("the picture reader is not running")),
        )
        svc._wait_vision_ready = lambda *_a, **_kw: reader_alive.__setitem__(0, False)
        with patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "1"}):
            with patch.object(svc, "_concurrent_vision_encode_enabled", return_value=True):
                svc.reserve_inference(owner=owner())
                with svc.status_lock:
                    svc.status.update(busy=True, first_token=time.time(), queued=0)
                try:
                    with svc.fifo:
                        # Must fail fast without trying to acquire svc.fifo (which would invert locks with gpu_turn).
                        with self.assertRaisesRegex(ValueError, "not running"):
                            preencode(svc, owner(), {"image_url": URL}, threading.Event())
                finally:
                    svc.release_inference(owner=owner())
                    with svc.status_lock:
                        svc.status.update(busy=False, first_token=None, queued=0)
        self.assertFalse(svc.vision.frame_store.worker.locked())

    def test_blob_key_null_and_atomic_validation_without_store_pollution(self):
        store = FrameStore(limit=len(URL) + len(URL2))
        msgs = wire(dict(url=URL, blob_key=None))
        self.assertEqual(store.hydrate(owner(), msgs), [])
        self.assertEqual(msgs, wire(dict(url=URL)))
        self.assertEqual(store.size, 0)

        # Invalid later part (bad blob_key) must not commit earlier valid blob_key or mutate messages.
        bad_msgs = wire(dict(url=URL, blob_key=KEY), dict(url=URL2, blob_key="f" * 24))
        with self.assertRaises(ValueError):
            store.hydrate(owner(), bad_msgs)
        self.assertEqual(store.size, 0)
        self.assertEqual(bad_msgs[0]["content"][0]["image_url"].get("blob_key"), KEY)

        # Exceeding MAX_EXPANDED must also leave FrameStore clean.
        big_url = "data:image/jpeg;base64," + base64.b64encode(b"\x00" * 64).decode("ascii")
        big_key = frame_key(big_url)
        with patch("serve.server_parts.vision_preencode.MAX_EXPANDED", len(big_url) - 1):
            with self.assertRaises(ValueError):
                store.hydrate(owner(), wire(dict(url=big_url, blob_key=big_key)))
        self.assertEqual(store.size, 0)

    def test_end_to_end_resident_vision_preencode_hits_cache_in_prepare(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        v = Vision.__new__(Vision)
        v.spawn = ([sys.executable, "-c", FAKE_RESIDENT_READER], None, None)
        v.fallback = None
        v.dir = Path(tmp.name) / "vision"
        v.dir.mkdir()
        v.cache = {}
        v.meta_cache = collections.OrderedDict()
        v.lock = threading.Lock()
        v.frame_store = FrameStore()
        v.max_tokens = 0
        v.elastic = False
        v.cpu_only = True
        v.on_cpu = True
        v.proc = None
        v.stopped = True
        v.supports_shm = False
        v._in_shm = None
        v._start()
        self.addCleanup(v.shutdown)

        tok = ByteTokenizer()
        eng = MockEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
        self.addCleanup(svc.drop_embeddings)

        # 1. Preencode once through the real resident subprocess.
        code, reply = preencode(svc, owner(), {"image_url": PNG_1X1_URL}, threading.Event())
        self.assertEqual(code, 200)
        self.assertEqual(reply, {"status": "ready", "image_id": PNG_1X1_KEY, "tokens": 4, "cached": False})

        # 2. Rehydrate reference and run Service.prepare() -> must hit Vision.cache with 0 misses.
        raw_msgs = wire(dict(url=PREFIX + PNG_1X1_KEY))
        self.assertEqual(v.frame_store.hydrate(owner(), raw_msgs), [])
        hydrated_url = raw_msgs[0]["content"][0]["image_url"]["url"]
        self.assertEqual(hydrated_url, PNG_1X1_URL)
        with patch.object(v, "encode", side_effect=AssertionError("should not re-encode")), \
                patch.object(v, "encode_prepared", side_effect=AssertionError("should not re-encode")):
            svc.prepare([{"role": "user", "content": [{"type": "image", "source": hydrated_url}]}], None, {}, 16)
        tel = svc.embeddings.telemetry
        self.assertGreater(tel["vision_hit"], 0)
        self.assertEqual(tel["vision_miss"], 0)

    def test_bounds_duplicates_and_malformed_inputs(self):
        store = FrameStore(limit=len(URL))
        messages = wire(dict(url=URL, blob_key=KEY), dict(url=PREFIX + KEY))
        self.assertFalse(store.hydrate(owner(), messages))
        self.assertEqual(messages, wire(dict(url=URL), dict(url=URL)))
        store.remember(owner("other"), KEY, URL)
        self.assertEqual(store.size, len(URL))
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [KEY])
        with self.assertRaises(ValueError):
            store.hydrate(owner(), wire(dict(url=URL, blob_key="f"*24)))
        with self.assertRaises(ValueError):
            scope({})
        for url in ["file:///etc/hosts", "https://example.com/foo", "data:image/jpeg;base64,!", None]:
            with self.assertRaises(ValueError):
                checked_data(url)
            with self.assertRaises(ValueError):
                checked_data_bytes(url)

    def test_preencode_decodes_base64_once(self):
        svc = service()
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 200)
        self.assertEqual(reply["image_id"], KEY)
        # prepare_keys must receive raw decoded bytes (b"\x00"), not the base64 data URL.
        called_sources = svc.vision.prepare_keys.call_args[0][0]
        self.assertEqual(called_sources, [b"\x00"])
        self.assertEqual(checked_data_bytes(URL), (URL, b"\x00"))

    def test_frame_key_bytes_parity_and_validation(self):
        lengths = (0, 1, 2, 3, 4, 49151, 49152, 49153, 98304, 98305)
        for fmt in ("jpeg", "png"):
            for n in lengths:
                with self.subTest(fmt=fmt, length=n):
                    raw = bytes((i * 73 + 19) & 0xFF for i in range(n))
                    full_url = f"data:image/{fmt};base64,{base64.b64encode(raw).decode('ascii')}"
                    self.assertEqual(frame_key_bytes(fmt, raw), frame_key(full_url))
        for bad_fmt in ("webp", "gif", "", "JPEG"):
            with self.assertRaises(ValueError):
                frame_key_bytes(bad_fmt, b"\x00")

    def test_frame_store_remember_bytes_accounting_eviction_and_overwrite(self):
        clock = Mock(return_value=0)
        raw1 = b"\xff\xd8" + (b"\xab" * 98)  # 100 raw bytes (would be 159 bytes as data: URL)
        key1 = frame_key_bytes("jpeg", raw1)
        raw2 = b"\x89PNG" + (b"\xcd" * 56)   # 60 raw bytes
        key2 = frame_key_bytes("png", raw2)

        store = FrameStore(limit=150, ttl=10, clock=clock)
        store.remember_bytes(owner(), key1, "jpeg", raw1)
        self.assertEqual(store.size, len(raw1))

        # Invalid format rejected before touching store.
        with self.assertRaises(ValueError):
            store.remember_bytes(owner(), key1, "webp", raw1)
        self.assertEqual(store.size, len(raw1))

        # Overwrite _RawFrame with inline str URL -> exact size delta.
        url1 = f"data:image/jpeg;base64,{base64.b64encode(raw1).decode('ascii')}"
        store.limit = len(url1) + 200
        store.remember(owner(), key1, url1)
        self.assertEqual(store.size, len(url1))

        # Overwrite inline str URL back with _RawFrame -> exact size delta drops back to raw bytes.
        store.remember_bytes(owner(), key1, "jpeg", raw1)
        self.assertEqual(store.size, len(raw1))

        # Size-based eviction drops oldest _RawFrame cleanly.
        store.limit = 120
        clock.return_value = 1
        store.remember_bytes(owner(), key2, "png", raw2)
        self.assertEqual(store.size, len(raw2))
        self.assertNotIn((owner(), key1), store.entries)
        self.assertIn((owner(), key2), store.entries)

        # TTL eviction reclaims size cleanly to 0.
        clock.return_value = 12
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + key2))), [key2])
        self.assertEqual(store.size, 0)

    def test_frame_store_hydrate_raw_frame_prefetch_fallback_tool_and_budget(self):
        raw = b"\xff\xd8\xff\xe0" + (b"\x5a" * 60)
        key = frame_key_bytes("jpeg", raw)
        expected_data_url = f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}"
        store = FrameStore()
        store.remember_bytes(owner(), key, "jpeg", raw)

        # 1. Backward-compatible hydrate(prefetched_out=None): materializes data: URL into image["url"].
        msgs_default = wire(dict(url=PREFIX + key))
        self.assertEqual(store.hydrate(owner(), msgs_default), [])
        self.assertEqual(msgs_default, wire(dict(url=expected_data_url)))

        # 2. Zero-base64 hydrate(prefetched_out={}) on non-tool message: rewrites each validated part to a
        # unique per-occurrence request-local ref URL and populates prefetched_out with raw bytes.
        msgs_prefetch = wire(dict(url=PREFIX + key), dict(url=PREFIX + key))
        prefetched: dict[str, bytes] = {}
        with patch("serve.server_parts.vision_preencode.base64.b64encode",
                   side_effect=AssertionError("must not base64-encode on prefetch hydrate")):
            self.assertEqual(store.hydrate(owner(), msgs_prefetch, prefetched_out=prefetched), [])
        ref0 = msgs_prefetch[0]["content"][0]["image_url"]["url"]
        ref1 = msgs_prefetch[0]["content"][1]["image_url"]["url"]
        self.assertTrue(ref0.startswith(f"{PREFIX}{key}?ref=0:"), ref0)
        self.assertTrue(ref1.startswith(f"{PREFIX}{key}?ref=1:"), ref1)
        self.assertNotEqual(ref0, ref1)
        self.assertEqual(prefetched, {ref0: raw, ref1: raw})
        self.assertNotIn(PREFIX + key, prefetched)

        # 2b. Crafted linger-blob://<K>?ref=... directly from client is rejected as invalid image ID.
        with self.assertRaisesRegex(ValueError, "invalid image ID"):
            store.hydrate(owner(), wire(dict(url=f"{PREFIX}{key}?ref=0:deadbeef01234567")), prefetched_out={})

        # 3. Tool messages always materialize inline data: URL even when prefetched_out is provided.
        tool_msgs = [{"role": "tool", "content": [{"type": "image_url", "image_url": {"url": PREFIX + key}}]}]
        prefetched_tool: dict[str, bytes] = {}
        self.assertEqual(store.hydrate(owner(), tool_msgs, prefetched_out=prefetched_tool), [])
        self.assertEqual(tool_msgs[0]["content"][0]["image_url"]["url"], expected_data_url)
        self.assertEqual(prefetched_tool, {})

        # 4. Atomic on missing key: prefetched_out and image URLs remain untouched when another key is missing.
        prefetched_missing: dict[str, bytes] = {}
        msgs_missing = wire(dict(url=PREFIX + key), dict(url=PREFIX + KEY2))
        self.assertEqual(store.hydrate(owner(), msgs_missing, prefetched_out=prefetched_missing), [KEY2])
        self.assertEqual(msgs_missing, wire(dict(url=PREFIX + key), dict(url=PREFIX + KEY2)))
        self.assertEqual(prefetched_missing, {})

        # 5. Atomic on MAX_EXPANDED overflow: raises ValueError and leaves prefetched_out empty.
        prefetched_overflow: dict[str, bytes] = {}
        with patch("serve.server_parts.vision_preencode.MAX_EXPANDED", len(raw) - 1):
            with self.assertRaises(ValueError):
                store.hydrate(owner(), wire(dict(url=PREFIX + key)), prefetched_out=prefetched_overflow)
        self.assertEqual(prefetched_overflow, {})

    def test_conv_digest_and_restore_reasoning_invariant_across_blob_ref_and_inline_fallback(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

        raw = b"\xff\xd8\xff\xe0" + (b"\x42" * 64)
        key = frame_key_bytes("jpeg", raw)
        inline_url = f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}"

        m_ref1 = [{"role": "user", "content": [{"type": "image", "source": f"{PREFIX}{key}?ref=0:aaaa1111bbbb2222"}]}]
        m_ref2 = [{"role": "user", "content": [{"type": "image", "source": f"{PREFIX}{key}?ref=0:cccc3333dddd4444"}]}]
        m_bare = [{"role": "user", "content": [{"type": "image", "source": f"{PREFIX}{key}"}]}]
        m_inline = [{"role": "user", "content": [{"type": "image", "source": inline_url}]}]

        d_ref1 = svc._conv_digest(m_ref1)
        self.assertEqual(d_ref1, svc._conv_digest(m_ref2))
        self.assertEqual(d_ref1, svc._conv_digest(m_bare))
        self.assertEqual(d_ref1, svc._conv_digest(m_inline))

        # Turn 1 recorded under ref1 restores cleanly on Turn 2 under inline fallback (e.g. 409/MCP) and ref2.
        svc._record_prompt_digest([1, 2, 3], d_ref1)
        svc._remember_reasoning([1, 2, 3], "answer", (), "preserved thought")

        for label, turn2_user in (("inline_fallback", m_inline), ("new_nonce_ref", m_ref2), ("bare_ref", m_bare)):
            with self.subTest(transition=label):
                restored = svc._restore_reasoning(turn2_user + [{"role": "assistant", "content": "answer"}])
                self.assertEqual(restored[1].get("reasoning_content"), "preserved thought")

    def test_non_hydrated_chat_calls_openai_without_extra_kwargs(self):
        store = FrameStore()
        svc = SimpleNamespace(
            api_key="secret",
            vision=SimpleNamespace(frame_store=store),
            begin_request=lambda path, req: None,
            drop_embeddings=lambda: None,
            reserve_inference=lambda owner=None: True,
            release_inference=lambda owner=None: None,
            use_model=lambda model, cancel: contextlib.nullcontext(),
            check_model=lambda req: None,
        )
        H = S.make_handler(svc)
        seen_reqs = []

        def one_arg_openai(req):
            seen_reqs.append(req)

        for label, headers in (
            ("plain_chat", {}),
            ("skydive_frames_no_raw_hit", {
                "Authorization": "Bearer secret",
                "X-Linger-Skydive-Session-Id": "sess1",
                "X-Skydive-Frames": "1",
            }),
        ):
            with self.subTest(case=label), patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}):
                h = H.__new__(H)
                h.path = "/v1/chat/completions"
                h.headers = headers
                h.record, h.watch_done, h.answer_started = None, None, False
                h.held = contextlib.ExitStack()
                h._watch_client = lambda cancel: None
                h._authorized = lambda: True
                h._foreign_page = lambda: False
                h._body = lambda: json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
                h._json = lambda code, body, headers=None: self.fail(f"unexpected _json({code}, {body})")
                h._openai = one_arg_openai
                h._post()
        self.assertEqual(len(seen_reqs), 2)

    def test_parse_optional_scope_and_v1_loads_permission_matrix(self):
        # parse_optional_scope covers absent, empty, malformed, and valid session headers without raising.
        self.assertEqual(parse_optional_scope({}), (None, False))
        self.assertEqual(parse_optional_scope({"X-Linger-Skydive-Session-Id": ""}), (None, False))
        self.assertEqual(parse_optional_scope({"X-Linger-Skydive-Session-Id": "   "}), (None, True))
        self.assertEqual(parse_optional_scope({"X-Linger-Skydive-Session-Id": "bad session!"}), (None, True))
        self.assertEqual(
            parse_optional_scope({"X-Linger-Skydive-Session-Id": "sess-a", "Authorization": "Bearer secret"}),
            (scope({"X-Linger-Skydive-Session-Id": "sess-a", "Authorization": "Bearer secret"}), False),
        )

        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.api_key = "secret"

        def make_reader(*, alive=True, is_starting=False, elastic=False, cpu_only=False, on_cpu=False):
            return SimpleNamespace(
                frame_store=FrameStore(),
                lock=threading.Lock(),
                alive=lambda: alive,
                is_starting=lambda: is_starting,
                elastic=elastic,
                cpu_only=cpu_only,
                on_cpu=on_cpu,
                prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
                lookup_emb_cached=Mock(return_value=None),
                unload=Mock(),
            )

        svc.vision = make_reader()
        svc._encode_vision_items = Mock(return_value={0: (object(), 748)})
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def get_loads(session=None, auth="Bearer secret"):
            hdrs = {}
            if auth is not None:
                hdrs["Authorization"] = auth
            if session is not None:
                hdrs["X-Linger-Skydive-Session-Id"] = session
            req = urllib.request.Request(base + "/v1/loads", headers=hdrs)
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())

        def post_preencode(session="sess-a", auth="Bearer secret"):
            hdrs = {"Content-Type": "application/json", "Authorization": auth}
            if session is not None:
                hdrs["X-Linger-Skydive-Session-Id"] = session
            req = urllib.request.Request(
                base + "/v1/vision/preencode",
                data=json.dumps({"model": "qwen4-35b", "image_url": URL}).encode(),
                headers=hdrs,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        owner_a = owner("sess-a", "Bearer secret")
        owner_b = owner("sess-b", "Bearer secret")
        owner_other_cred = owner("sess-a", "Bearer other-secret")

        with patch.object(sys, "platform", "linux"):
            # 1) Preencode disabled -> both vision fields False.
            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "0", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                st, body = get_loads("sess-a")
                self.assertEqual(st, 200)
                self.assertIs(body["idle"], True)
                self.assertIs(body["vision_concurrent_encode"], False)
                self.assertIs(body["vision_preencode_allowed"], False)

            with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}):
                # 2) Missing api_key -> vision_preencode_allowed=False.
                svc.api_key = ""
                st, body = get_loads("sess-a", auth=None)
                self.assertEqual(st, 200)
                self.assertIs(body["vision_concurrent_encode"], False)
                self.assertIs(body["vision_preencode_allowed"], False)
                svc.api_key = "secret"

                # 3) Elastic vision and starting reader -> vision_preencode_allowed=False.
                svc.vision = make_reader(elastic=True)
                _, body = get_loads("sess-a")
                self.assertIs(body["vision_concurrent_encode"], False)
                self.assertIs(body["vision_preencode_allowed"], False)

                svc.vision = make_reader(alive=False, is_starting=True)
                _, body = get_loads("sess-a")
                self.assertIs(body["vision_concurrent_encode"], True)
                self.assertIs(body["vision_preencode_allowed"], False)

                # 4) Live resident reader + idle -> allowed with valid session OR absent session;
                # malformed session header returns HTTP 200 with vision_preencode_allowed=False.
                svc.vision = make_reader(alive=True)
                for sess_hdr, expect_ok in (("sess-a", True), (None, True), ("", True), ("bad session!", False), ("a" * 129, False)):
                    st, body = get_loads(sess_hdr)
                    self.assertEqual(st, 200, sess_hdr)
                    self.assertIs(body["idle"], True, sess_hdr)
                    self.assertIs(body["busy"], False, sess_hdr)
                    self.assertEqual(body["in_flight"], 0, sess_hdr)
                    self.assertEqual(body["queued"], 0, sess_hdr)
                    self.assertIs(body["vision_concurrent_encode"], True, sess_hdr)
                    self.assertIs(body["vision_preencode_allowed"], expect_ok, sess_hdr)

                # 5) Idle contention blockers: fifo locked, store.worker locked, reader.lock locked,
                # _pin_lock locked, gate.has_waiting_switch -> all fail closed.
                with svc.fifo:
                    self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                    self.assertEqual(post_preencode("sess-a")[0], 429)
                with svc.vision.frame_store.worker:
                    self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                    self.assertEqual(post_preencode("sess-a")[0], 429)
                with svc.vision.lock:
                    self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                    self.assertEqual(post_preencode("sess-a")[0], 429)
                with svc._pin_lock:
                    self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                    self.assertEqual(post_preencode("sess-a")[0], 429)
                with patch.object(type(svc.gate), "has_waiting_switch", new_callable=lambda: property(lambda _s: True)):
                    self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                    self.assertEqual(post_preencode("sess-a")[0], 429)

                # 6) Busy solo foreground: SAME session actively generating -> allowed, while idle stays False!
                svc.reserve_inference(owner=owner_a)
                with svc.status_lock:
                    svc.status.update(busy=True, first_token=time.time(), queued=0)
                    svc.real_requests_pending = 2  # simulates _hold_interactive() + Service.run()
                    svc.terminal_requests["req1"] = {"id": "req1", "state": "admitted"}
                try:
                    with svc.fifo:  # solo generation holds fifo
                        _, b_same = get_loads("sess-a")
                        self.assertIs(b_same["idle"], False)
                        self.assertIs(b_same["busy"], True)
                        self.assertGreaterEqual(b_same["in_flight"], 1)
                        self.assertEqual(b_same["queued"], 0)
                        self.assertEqual(b_same["slots"], [{"id": 0, "phase": "generating", "is_processing": True}])
                        self.assertIs(b_same["vision_concurrent_encode"], True)
                        self.assertIs(b_same["vision_preencode_allowed"], True)
                        self.assertEqual(post_preencode("sess-a")[0], 200)

                        # Missing session header on busy /v1/loads -> fail closed!
                        self.assertIs(get_loads(None)[1]["vision_preencode_allowed"], False)

                        # Different session ID (same credential) -> False & 429.
                        self.assertIs(get_loads("sess-b")[1]["vision_preencode_allowed"], False)
                        self.assertEqual(post_preencode("sess-b")[0], 429)

                        # Different credential (same session ID) -> False & 429.
                        self.assertIs(svc.v1_loads(owner=owner_other_cred)["vision_preencode_allowed"], False)
                        self.assertEqual(preencode(svc, owner_other_cred, {"image_url": URL}, threading.Event())[0], 429)

                        # Same session still prefilling (first_token=None) -> False & 429.
                        with svc.status_lock:
                            svc.status["first_token"] = None
                        try:
                            b_pre = get_loads("sess-a")[1]
                            self.assertIs(b_pre["idle"], False)
                            self.assertEqual(b_pre["slots"], [{"id": 0, "phase": "prefilling", "is_processing": True}])
                            self.assertIs(b_pre["vision_preencode_allowed"], False)
                            self.assertEqual(post_preencode("sess-a")[0], 429)
                        finally:
                            with svc.status_lock:
                                svc.status["first_token"] = time.time()

                        # Concurrent encode OFF while same session generating -> False & 429.
                        with patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "0"}):
                            b_off = get_loads("sess-a")[1]
                            self.assertIs(b_off["vision_concurrent_encode"], False)
                            self.assertIs(b_off["vision_preencode_allowed"], False)
                            self.assertEqual(post_preencode("sess-a")[0], 429)

                        # Non-empty queue -> False & 429.
                        with svc.status_lock:
                            svc.status["queued"] = 1
                        try:
                            b_q = get_loads("sess-a")[1]
                            self.assertEqual(b_q["queued"], 1)
                            self.assertIs(b_q["vision_preencode_allowed"], False)
                            self.assertEqual(post_preencode("sess-a")[0], 429)
                        finally:
                            with svc.status_lock:
                                svc.status["queued"] = 0

                        # Maintenance / image-gen phases -> False & 429.
                        for phase_name in ("generating an image", "saving the session", "restoring a session"):
                            with svc.status_lock:
                                svc.status["phase"] = phase_name
                            try:
                                self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False, phase_name)
                                self.assertEqual(post_preencode("sess-a")[0], 429, phase_name)
                            finally:
                                with svc.status_lock:
                                    svc.status.pop("phase", None)

                        # Extra untracked Service.run() (term_count > adm_reserved) -> False & 429.
                        with svc.status_lock:
                            svc.terminal_requests["req_extra"] = {"id": "req_extra", "state": "admitted"}
                        try:
                            self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                            self.assertEqual(post_preencode("sess-a")[0], 429)
                        finally:
                            with svc.status_lock:
                                svc.terminal_requests.pop("req_extra", None)

                        # Extra untracked _interactive_preempt() (real_pending > 2 * adm_reserved) -> False & 429.
                        with svc.status_lock:
                            svc.real_requests_pending = 3
                        try:
                            self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                            self.assertEqual(post_preencode("sess-a")[0], 429)
                        finally:
                            with svc.status_lock:
                                svc.real_requests_pending = 2

                        # Quiescing active -> False & 429.
                        with svc.status_lock:
                            svc._vision_quiescing = True
                        try:
                            self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                            self.assertEqual(post_preencode("sess-a")[0], 429)
                        finally:
                            with svc.status_lock:
                                svc._vision_quiescing = False

                        # Mixed owners: same session + another session -> False & 429.
                        svc.reserve_inference(owner=owner_b)
                        try:
                            self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                            self.assertEqual(post_preencode("sess-a")[0], 429)
                        finally:
                            svc.release_inference(owner=owner_b)

                        # Mixed owners: same session + unowned request -> False & 429.
                        svc.reserve_inference()
                        try:
                            self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                            self.assertEqual(post_preencode("sess-a")[0], 429)
                        finally:
                            svc.release_inference()
                finally:
                    svc.release_inference(owner=owner_a)
                    with svc.status_lock:
                        svc.status.update(busy=False, first_token=None, queued=0)
                        svc.real_requests_pending = 0
                        svc.terminal_requests.clear()

                # 7) Busy unowned foreground -> False & 429.
                svc.reserve_inference()
                with svc.status_lock:
                    svc.status.update(busy=True, first_token=time.time(), queued=0)
                try:
                    self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                    self.assertEqual(post_preencode("sess-a")[0], 429)
                finally:
                    svc.release_inference()
                    with svc.status_lock:
                        svc.status.update(busy=False, first_token=None, queued=0)

                # 8) Busy --batch 2 mode: slot 0 generating for sess-a, slot 1 idle -> allowed;
                # fifo locked (maintenance/image-gen) or slot 0 prefilling -> False & 429.
                eng.batch = 2
                eng.slots_view = lambda: [
                    {"slot": 0, "state": "decoding", "prompt_tokens": 32, "first_token": 1.0},
                    {"slot": 1, "state": "idle", "prompt_tokens": 0, "first_token": None},
                ]
                svc.reserve_inference(owner=owner_a)
                with svc.status_lock:
                    svc.status.update(busy=True, first_token=time.time(), queued=0)
                    svc.live_reqs[1] = ({}, None)
                    svc.real_requests_pending = 2
                try:
                    b_bat = get_loads("sess-a")[1]
                    self.assertIs(b_bat["idle"], False)
                    self.assertIs(b_bat["busy"], True)
                    self.assertEqual(b_bat["queued"], 0)
                    self.assertIs(b_bat["vision_concurrent_encode"], True)
                    self.assertIs(b_bat["vision_preencode_allowed"], True)
                    self.assertEqual(post_preencode("sess-a")[0], 200)

                    # Batch fifo held (e.g. image-gen / maintenance) -> False & 429.
                    with svc.fifo:
                        self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                        self.assertEqual(post_preencode("sess-a")[0], 429)

                    # Batch slot reading (prefilling) -> False & 429.
                    eng.slots_view = lambda: [
                        {"slot": 0, "state": "reading", "prompt_tokens": 32, "first_token": None},
                        {"slot": 1, "state": "idle", "prompt_tokens": 0, "first_token": None},
                    ]
                    self.assertIs(get_loads("sess-a")[1]["vision_preencode_allowed"], False)
                    self.assertEqual(post_preencode("sess-a")[0], 429)
                finally:
                    eng.batch = 0
                    del eng.slots_view
                    svc.release_inference(owner=owner_a)
                    with svc.status_lock:
                        svc.status.update(busy=False, first_token=None, queued=0)
                        svc.live_reqs.clear()
                        svc.real_requests_pending = 0

    def test_preencode_mid_call_race_reverification_returns_429(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        owner_a = owner("sess-a", "Bearer secret")
        owner_b = owner("sess-b", "Bearer secret")

        for mode in ("busy_concurrent", "idle_non_concurrent"):
            for race in ("other_session_reserves", "queue_non_empty", "waiting_switch", "pin_lock_held"):
                with self.subTest(mode=mode, race=race):
                    svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
                    svc.api_key = "secret"
                    cleanup_fns = []

                    def _trigger_race(_imgs, _cancel=None):
                        if race == "other_session_reserves":
                            svc.reserve_inference(owner=owner_b)
                            cleanup_fns.append(lambda: svc.release_inference(owner=owner_b))
                        elif race == "queue_non_empty":
                            with svc.status_lock:
                                svc.status["queued"] = 1
                            def _clear_q():
                                with svc.status_lock:
                                    svc.status["queued"] = 0
                            cleanup_fns.append(_clear_q)
                        elif race == "waiting_switch":
                            p = patch.object(
                                type(svc.gate), "has_waiting_switch", new_callable=lambda: property(lambda _s: True)
                            )
                            p.start()
                            cleanup_fns.append(p.stop)
                        elif race == "pin_lock_held":
                            svc._pin_lock.acquire()
                            cleanup_fns.append(svc._pin_lock.release)
                        return [(b"0", "k", "m")]

                    svc.vision = SimpleNamespace(
                        frame_store=FrameStore(),
                        lock=threading.Lock(),
                        alive=lambda: True,
                        is_starting=lambda: False,
                        elastic=False,
                        cpu_only=False,
                        on_cpu=False,
                        prepare_keys=_trigger_race,
                        lookup_emb_cached=Mock(return_value=None),
                        unload=Mock(),
                    )
                    svc._encode_vision_items = Mock(side_effect=AssertionError("must abort before _encode_vision_items"))

                    env = {"STRATA_VISION_CONCURRENT_ENCODE": "1" if mode == "busy_concurrent" else "0"}
                    with patch.dict(os.environ, env), patch.object(sys, "platform", "linux"):
                        if mode == "busy_concurrent":
                            svc.reserve_inference(owner=owner_a)
                            with svc.status_lock:
                                svc.status.update(busy=True, first_token=time.time(), queued=0)
                        try:
                            code, reply = preencode(svc, owner_a, {"image_url": URL}, threading.Event())
                        finally:
                            for fn in reversed(cleanup_fns):
                                fn()
                            if mode == "busy_concurrent":
                                svc.release_inference(owner=owner_a)
                                with svc.status_lock:
                                    svc.status.update(busy=False, first_token=None, queued=0)
                    self.assertEqual(code, 429)
                    self.assertEqual(reply, {"status": "busy"})
                    svc._encode_vision_items.assert_not_called()
                    self.assertFalse(svc.fifo.locked())
                    self.assertFalse(svc.vision.frame_store.worker.locked())

    def test_e2e_live_streaming_chat_loads_and_same_session_concurrent_preencode(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        v = Vision.__new__(Vision)
        v.spawn = ([sys.executable, "-c", FAKE_RESIDENT_READER], None, None)
        v.fallback = None
        v.dir = Path(tmp.name) / "vision"
        v.dir.mkdir()
        v.cache = {}
        v.meta_cache = collections.OrderedDict()
        v.lock = threading.Lock()
        v.frame_store = FrameStore()
        v.max_tokens = 0
        v.elastic = False
        v.cpu_only = False
        v.on_cpu = False
        v.proc = None
        v.stopped = True
        v.supports_shm = False
        v._in_shm = None
        v._start()
        self.addCleanup(v.shutdown)

        tok = ByteTokenizer()
        gen_entered = threading.Event()
        allow_finish = threading.Event()
        block_on_first = [True]

        class _StreamingEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                toks = self.tok.encode("</think>\n\nhello world", parse_special=True)
                yield toks[0]
                if block_on_first[0]:
                    block_on_first[0] = False
                    gen_entered.set()
                    allow_finish.wait(timeout=10.0)
                for t in toks[1:]:
                    if cancel is not None and cancel.is_set():
                        break
                    yield t
                self.last = {
                    "generated": len(toks),
                    "prompt_tokens": len(ids),
                    "prompt_ms": 5.0,
                    "decode_ms": 10.0,
                    "finish": "stop",
                    "reused": 0,
                }

        eng = _StreamingEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v, model_name="qwen4-35b")
        svc.api_key = "secret"
        self.addCleanup(svc.drop_embeddings)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def http_get(path, headers):
            req = urllib.request.Request(base + path, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read())

        def http_post(path, body, headers):
            req = urllib.request.Request(
                base + path,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, e.read()

        stream_res: dict = {}

        def _run_foreground():
            try:
                code, raw = http_post(
                    "/v1/chat/completions",
                    {"model": "qwen4-35b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess-a"},
                )
                stream_res["code"] = code
                stream_res["body"] = raw
            except BaseException as exc:  # pragma: no cover
                stream_res["err"] = exc

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "linux"):
            fg_thread = threading.Thread(target=_run_foreground, daemon=True)
            fg_thread.start()
            try:
                self.assertTrue(gen_entered.wait(timeout=10.0))
                # Wait until token 1 has been noted and slot 0 reports phase == "generating".
                deadline = time.monotonic() + 5.0
                loads_a = {}
                while time.monotonic() < deadline:
                    _, loads_a = http_get(
                        "/v1/loads",
                        {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess-a"},
                    )
                    if loads_a.get("slots") and loads_a["slots"][0].get("phase") == "generating":
                        break
                    time.sleep(0.01)

                self.assertIs(loads_a["idle"], False)
                self.assertIs(loads_a["busy"], True)
                self.assertGreaterEqual(loads_a["in_flight"], 1)
                self.assertEqual(loads_a["queued"], 0)
                self.assertEqual(loads_a["slots"][0]["phase"], "generating")
                self.assertIs(loads_a["vision_concurrent_encode"], True)
                self.assertIs(loads_a["vision_preencode_allowed"], True)

                _, loads_b = http_get(
                    "/v1/loads",
                    {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess-b"},
                )
                self.assertIs(loads_b["idle"], False)
                self.assertIs(loads_b["vision_preencode_allowed"], False)

                _, loads_anon = http_get("/v1/loads", {"Authorization": "Bearer secret"})
                self.assertIs(loads_anon["idle"], False)
                self.assertIs(loads_anon["vision_preencode_allowed"], False)

                # Competing session preencode is rejected with 429.
                code_b, raw_b = http_post(
                    "/v1/vision/preencode",
                    {"model": "qwen4-35b", "image_url": PNG_1X1_URL},
                    {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess-b"},
                )
                self.assertEqual(code_b, 429)
                self.assertEqual(json.loads(raw_b), {"status": "busy"})

                # Same-session concurrent preencode succeeds while foreground is generating!
                code_a, raw_a = http_post(
                    "/v1/vision/preencode",
                    {"model": "qwen4-35b", "image_url": PNG_1X1_URL},
                    {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess-a"},
                )
                self.assertEqual(code_a, 200)
                self.assertEqual(
                    json.loads(raw_a),
                    {"status": "ready", "image_id": PNG_1X1_KEY, "tokens": 4, "cached": False},
                )
            finally:
                allow_finish.set()
                fg_thread.join(timeout=10.0)

            self.assertNotIn("err", stream_res)
            self.assertEqual(stream_res.get("code"), 200)
            deadline = time.monotonic() + 2.0
            while svc.admission_reserved and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(dict(svc._inference_owners), {})
            self.assertEqual(svc.admission_reserved, 0)

            # Next turn using linger-blob://<PNG_1X1_KEY> hits Vision.cache with 0 re-encodes!
            captured_tel = []
            orig_prepare = svc.prepare

            def _spy_prepare(*args, **kwargs):
                res = orig_prepare(*args, **kwargs)
                captured_tel.append(dict(svc.embeddings.telemetry))
                return res

            with patch.object(svc, "prepare", side_effect=_spy_prepare), \
                    patch.object(v, "encode", side_effect=AssertionError("should not re-encode")), \
                    patch.object(v, "encode_prepared", side_effect=AssertionError("should not re-encode")):
                code_next, raw_next = http_post(
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-35b",
                        "stream": False,
                        "messages": wire(dict(url=PREFIX + PNG_1X1_KEY)),
                    },
                    {
                        "Authorization": "Bearer secret",
                        "X-Linger-Skydive-Session-Id": "sess-a",
                        "X-Skydive-Frames": "1",
                    },
                )
            self.assertEqual(code_next, 200)
            self.assertIn("choices", json.loads(raw_next))
            self.assertTrue(captured_tel)
            self.assertGreater(captured_tel[-1]["vision_hit"], 0)
            self.assertEqual(captured_tel[-1]["vision_miss"], 0)

    def test_inference_owner_cleanup_on_http_error_paths(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.api_key = "secret"
        svc.strict_model = True
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def raw_post(payload_bytes: bytes, headers: dict):
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=payload_bytes,
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        def wait_released(expected_reserved: int = 0):
            deadline = time.monotonic() + 2.0
            while svc.admission_reserved != expected_reserved and time.monotonic() < deadline:
                time.sleep(0.005)

        hdrs = {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess-err"}

        # 1) 400 bad JSON
        code, _ = raw_post(b"{not valid json", hdrs)
        self.assertEqual(code, 400)
        wait_released(0)
        self.assertEqual(svc.admission_reserved, 0)
        self.assertEqual(dict(svc._inference_owners), {})

        # 2) 404 model_not_found
        code, body = raw_post(json.dumps({"model": "wrong-model", "messages": [{"role": "user", "content": "x"}]}).encode(), hdrs)
        self.assertEqual(code, 404)
        self.assertEqual(body["error"]["code"], "model_not_found")
        wait_released(0)
        self.assertEqual(svc.admission_reserved, 0)
        self.assertEqual(dict(svc._inference_owners), {})

        # 3) 429 admission_full
        svc.max_queue = 0
        svc.reserve_inference(owner=owner("other", "Bearer secret"))
        try:
            code, body = raw_post(json.dumps({"model": "qwen4-35b", "messages": [{"role": "user", "content": "x"}]}).encode(), hdrs)
            self.assertEqual(code, 429)
            self.assertEqual(body["error"]["code"], "admission_full")
            wait_released(1)
            self.assertEqual(svc.admission_reserved, 1)
            self.assertEqual(dict(svc._inference_owners), {owner("other", "Bearer secret"): 1})
        finally:
            svc.release_inference(owner=owner("other", "Bearer secret"))
            svc.max_queue = None
        self.assertEqual(svc.admission_reserved, 0)
        self.assertEqual(dict(svc._inference_owners), {})

        # 4) 503 server_draining
        svc.draining = True
        try:
            code, body = raw_post(json.dumps({"model": "qwen4-35b", "messages": [{"role": "user", "content": "x"}]}).encode(), hdrs)
            self.assertEqual(code, 503)
            self.assertEqual(body["error"]["code"], "server_draining")
        finally:
            svc.draining = False
        wait_released(0)
        self.assertEqual(svc.admission_reserved, 0)
        self.assertEqual(dict(svc._inference_owners), {})

    def test_loads_and_preencode_do_not_log_api_key_or_session_id(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        secret_key = "SUPER_SECRET_API_KEY_987654321"
        secret_sess = "PRIVATE_SKYDIVE_SESSION_TOKEN_XYZ"
        bad_sess = "PRIVATE_BAD_SESSION!@#$"
        svc.api_key = secret_key
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            lock=threading.Lock(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            unload=Mock(),
        )
        svc._encode_vision_items = Mock(return_value={0: (object(), 748)})
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        out_buf, err_buf = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "linux"), \
                contextlib.redirect_stdout(out_buf), \
                contextlib.redirect_stderr(err_buf):
            # GET /v1/loads with valid & malformed session IDs
            for s_hdr in (secret_sess, bad_sess):
                req = urllib.request.Request(
                    base + "/v1/loads",
                    headers={"Authorization": f"Bearer {secret_key}", "X-Linger-Skydive-Session-Id": s_hdr},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)

            # POST /v1/vision/preencode: 200, 400 (bad image), 429 (busy), 503 (draining)
            def do_post(body, s_hdr=secret_sess):
                req = urllib.request.Request(
                    base + "/v1/vision/preencode",
                    data=json.dumps(body).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {secret_key}",
                        "X-Linger-Skydive-Session-Id": s_hdr,
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return resp.status
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code

            self.assertEqual(do_post({"model": "qwen4-35b", "image_url": URL}), 200)
            self.assertEqual(do_post({"model": "qwen4-35b", "image_url": "https://example.com/x.jpg"}), 400)
            self.assertEqual(do_post({"model": "qwen4-35b", "image_url": URL}, s_hdr=bad_sess), 400)
            with svc.vision.frame_store.worker:
                self.assertEqual(do_post({"model": "qwen4-35b", "image_url": URL}), 429)
            svc.draining = True
            try:
                self.assertEqual(do_post({"model": "qwen4-35b", "image_url": URL}), 503)
            finally:
                svc.draining = False

        combined_logs = out_buf.getvalue() + err_buf.getvalue()
        for sensitive in (secret_key, secret_sess, bad_sess):
            self.assertNotIn(sensitive, combined_logs)

    def test_stale_non_inference_phase_after_image_gen_or_slot_action_recovers_idle_preencode(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.api_key = "secret"
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            lock=threading.Lock(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            unload=Mock(),
        )
        svc._encode_vision_items = Mock(return_value={0: (object(), 748)})
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def get_loads():
            req = urllib.request.Request(
                base + "/v1/loads",
                headers={"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess-a"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())

        def post_preencode():
            req = urllib.request.Request(
                base + "/v1/vision/preencode",
                data=json.dumps({"model": "qwen4-35b", "image_url": URL}).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer secret",
                    "X-Linger-Skydive-Session-Id": "sess-a",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "linux"):
            # 1) Real images.gpu_turn() leaves status["phase"] == "generating an image" with busy=False on exit.
            gen = SimpleNamespace(
                cfg={"gpu_policy": "keep"},
                policy="keep",
                reload="lazy",
                dir=Path(tempfile.gettempdir()),
                _say=lambda _m: None,
            )
            with images_api.gpu_turn(svc, gen, {"width": 512, "height": 512}):
                st_busy, body_busy = get_loads()
                self.assertEqual(st_busy, 200)
                self.assertIs(body_busy["idle"], False)
                self.assertIs(body_busy["vision_preencode_allowed"], False)
                self.assertEqual(post_preencode()[0], 429)

            self.assertEqual(svc.status.get("phase"), "generating an image")
            self.assertIs(svc.status.get("busy"), False)
            st_after, body_after = get_loads()
            self.assertEqual(st_after, 200)
            self.assertIs(body_after["idle"], True)
            self.assertIs(body_after["vision_preencode_allowed"], True)
            self.assertEqual(post_preencode()[0], 200)

            # 2) Slot save / restore leave stale phase with busy=False on completion.
            for phase_name in ("generating an image", "saving the session", "restoring a session"):
                with self.subTest(stale_phase=phase_name):
                    with svc.status_lock:
                        svc.status.update(busy=True, phase=phase_name, first_token=None, prompt_tokens=None)
                    self.assertIs(get_loads()[1]["vision_preencode_allowed"], False)
                    self.assertEqual(post_preencode()[0], 429)

                    with svc.status_lock:
                        svc.status["busy"] = False
                    # Phase intentionally remains stale, matching Service.slot_action() and images.gpu_turn().
                    self.assertEqual(svc.status.get("phase"), phase_name)
                    _, body = get_loads()
                    self.assertIs(body["idle"], True)
                    self.assertIs(body["vision_preencode_allowed"], True)
                    self.assertEqual(post_preencode()[0], 200)

    def test_v1_loads_and_can_admit_acquire_status_lock_once_atomically(self):
        class _CountingLock:
            def __init__(self, on_enter=None):
                self._lock = threading.Lock()
                self.entries = 0
                self.on_enter = on_enter

            def __enter__(self):
                self._lock.acquire()
                self.entries += 1
                if self.on_enter is not None:
                    self.on_enter(self.entries)
                return self

            def __exit__(self, exc_type, exc, tb):
                self._lock.release()
                return False

            def acquire(self, *a, **kw):
                ok = self._lock.acquire(*a, **kw)
                if ok:
                    self.entries += 1
                return ok

            def release(self):
                self._lock.release()

            def locked(self):
                return self._lock.locked()

        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.api_key = "secret"
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            lock=threading.Lock(),
            alive=lambda: True,
            is_starting=lambda: False,
            elastic=False,
            cpu_only=False,
            on_cpu=False,
            unload=Mock(),
        )
        owner_a = owner("sess-a", "Bearer secret")
        owner_b = owner("sess-b", "Bearer secret")

        counting_lock = _CountingLock()
        svc.status_lock = counting_lock
        svc.admission_changed = threading.Condition(counting_lock._lock)

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                patch.object(sys, "platform", "linux"):
            # 1) build_v1_loads() acquires status_lock strictly ONCE.
            counting_lock.entries = 0
            body = svc.v1_loads(owner=owner_a)
            self.assertEqual(counting_lock.entries, 1)
            self.assertIs(body["idle"], True)
            self.assertIs(body["vision_preencode_allowed"], True)

            # 2) can_admit_preencode() acquires status_lock strictly ONCE when load_snap is None.
            counting_lock.entries = 0
            self.assertTrue(
                can_admit_preencode(
                    svc, reader=svc.vision, owner=owner_a, concurrent=True, check_worker_lock=True
                )
            )
            self.assertEqual(counting_lock.entries, 1)

            # 3) Concurrent competing session attempting reserve_inference() cannot interleave mid-snapshot:
            # it blocks until the single status_lock critical section exits, and subsequent checks reject owner_a.
            svc.reserve_inference(owner=owner_a)
            with svc.status_lock:
                svc.status.update(busy=True, first_token=time.time(), queued=0)
            try:
                in_snapshot = threading.Event()
                competing_started = threading.Event()
                competing_acquired = threading.Event()
                competing_thread = None

                def _spawn_competing(entry_idx):
                    nonlocal competing_thread
                    if entry_idx == 1 and not in_snapshot.is_set():
                        in_snapshot.set()

                        def _reserve_b():
                            competing_started.set()
                            svc.reserve_inference(owner=owner_b)
                            competing_acquired.set()

                        competing_thread = threading.Thread(target=_reserve_b, daemon=True)
                        competing_thread.start()
                        competing_started.wait(timeout=2.0)
                        time.sleep(0.02)
                        # Competing reserve_inference must remain blocked while single status_lock section runs.
                        self.assertFalse(competing_acquired.is_set())

                counting_lock.entries = 0
                counting_lock.on_enter = _spawn_competing
                try:
                    snap_body = svc.v1_loads(owner=owner_a)
                finally:
                    counting_lock.on_enter = None

                self.assertEqual(counting_lock.entries, 1)
                self.assertIs(snap_body["vision_preencode_allowed"], True)
                self.assertIsNotNone(competing_thread)
                competing_thread.join(timeout=2.0)
                self.assertTrue(competing_acquired.is_set())

                # Now that owner_b reserved, both v1_loads and can_admit_preencode atomically reject owner_a.
                counting_lock.entries = 0
                after_body = svc.v1_loads(owner=owner_a)
                self.assertEqual(counting_lock.entries, 1)
                self.assertIs(after_body["vision_preencode_allowed"], False)
                self.assertFalse(
                    can_admit_preencode(
                        svc, reader=svc.vision, owner=owner_a, concurrent=True, check_worker_lock=True
                    )
                )
            finally:
                if owner_b in svc._inference_owners:
                    svc.release_inference(owner=owner_b)
                svc.release_inference(owner=owner_a)
                with svc.status_lock:
                    svc.status.update(busy=False, first_token=None, queued=0)

    def test_can_admit_and_v1_loads_reject_uninitialized_max_context_without_type_error(self):
        tok = ByteTokenizer()
        owner_a = owner("sess-a", "Bearer secret")

        for label, attrs in (
            ("max_context_zero_no_known_ctx", {"max_context": 0}),
            ("max_context_none_known_ctx_none", {"max_context": None, "known_ctx": None}),
            ("max_context_zero_known_ctx_zero", {"max_context": 0, "known_ctx": 0}),
        ):
            with self.subTest(case=label):
                eng = SimpleNamespace(alive=lambda: True, **attrs)
                svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
                svc.api_key = "secret"
                svc.vision = SimpleNamespace(
                    frame_store=FrameStore(),
                    lock=threading.Lock(),
                    alive=lambda: True,
                    is_starting=lambda: False,
                    elastic=False,
                    cpu_only=False,
                    on_cpu=False,
                    unload=Mock(),
                )
                with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1", "STRATA_VISION_CONCURRENT_ENCODE": "1"}), \
                        patch.object(sys, "platform", "linux"):
                    if attrs.get("max_context") is not None:
                        # Consistent with try_use_loaded_model() returning (False, "busy").
                        with svc.try_use_loaded_model(None) as (leased, reason):
                            self.assertFalse(leased)
                            self.assertEqual(reason, "busy")
                    body = svc.v1_loads(owner=owner_a)
                    self.assertIs(body["vision_preencode_allowed"], False)
                    self.assertFalse(
                        can_admit_preencode(
                            svc, reader=svc.vision, owner=owner_a, concurrent=True, check_worker_lock=True
                        )
                    )

    def test_can_admit_fails_closed_when_slots_missing_or_empty(self):
        owner_a = owner("sess-a", "Bearer secret")

        for mode in ("idle", "busy_same_session"):
            for case_name, slots_mode in (
                ("no_slots_status_attr", "absent"),
                ("slots_status_empty_list", "empty"),
                ("load_snap_slots_none", "snap_none"),
                ("load_snap_slots_empty", "snap_empty"),
            ):
                with self.subTest(mode=mode, case=case_name):
                    svc = service()
                    if mode == "busy_same_session":
                        svc.admission_reserved = 1
                        svc._inference_owners = collections.Counter({owner_a: 1})
                        svc._concurrent_vision_encode_enabled = lambda: True

                    load_snap = None
                    if slots_mode == "absent":
                        del svc.slots_status
                    elif slots_mode == "empty":
                        svc.slots_status = lambda queued=0: []
                    elif slots_mode == "snap_none":
                        load_snap = {"slots": None}
                    elif slots_mode == "snap_empty":
                        load_snap = {"slots": []}

                    self.assertFalse(
                        can_admit_preencode(
                            svc,
                            reader=svc.vision,
                            owner=owner_a,
                            concurrent=(mode == "busy_same_session"),
                            check_worker_lock=True,
                            load_snap=load_snap,
                        )
                    )


if __name__ == "__main__":
    unittest.main()
