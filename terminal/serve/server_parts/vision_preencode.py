"""Opt-in Skydive frame references. The actual embeddings stay in Vision.cache."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import os
import re
import secrets
import sys
import threading
import time
from collections import OrderedDict

from serve.server_parts import vision_shm

PREFIX = "linger-blob://"
VISION_SHM_PREFIX = "vision_shm://"
MAX_FRAME = 4 << 20
MAX_EXPANDED = 32 << 20


def frame_key(url: str) -> str:
    return hashlib.sha256(url.encode("ascii")).hexdigest()[:24]


def frame_key_bytes(fmt: str, raw_bytes: bytes) -> str:
    if fmt not in ("jpeg", "png"):
        raise ValueError(f"unsupported image format: {fmt!r}")
    h = hashlib.sha256()
    h.update(f"data:image/{fmt};base64,".encode("ascii"))
    mv = memoryview(raw_bytes)
    for off in range(0, len(mv), 49152):
        h.update(base64.b64encode(mv[off:off + 49152]))
    return h.hexdigest()[:24]


class _RawFrame:
    __slots__ = ("fmt", "data")

    def __init__(self, fmt: str, data: bytes):
        self.fmt = fmt
        self.data = data

    def expanded_url_len(self) -> int:
        return len(f"data:image/{self.fmt};base64,") + 4 * ((len(self.data) + 2) // 3)

    def to_data_url(self) -> str:
        return f"data:image/{self.fmt};base64,{base64.b64encode(self.data).decode('ascii')}"


def _entry_size(payload: str | _RawFrame) -> int:
    return len(payload.data) if isinstance(payload, _RawFrame) else len(payload)


def checked_data_bytes(url) -> tuple[str, bytes]:
    if not isinstance(url, str) or len(url) > MAX_FRAME or not url.isascii():
        raise ValueError("expected an inline image up to 4 MiB")
    header, _, data = url.partition(",")
    if header not in ("data:image/jpeg;base64", "data:image/png;base64") or not data:
        raise ValueError("expected a JPEG or PNG data URL")
    raw = base64.b64decode(data, validate=True)
    return url, raw


def checked_data(url):
    return checked_data_bytes(url)[0]


def _header(headers, name: str) -> str:
    value = headers.get(name)
    if value is not None:
        return value
    lower = name.lower()
    for key, val in headers.items():
        if key.lower() == lower:
            return val
    return ""


def api_credential(headers) -> str:
    """Match server._authorized(): normalize Bearer casing/whitespace and x-api-key."""
    auth = _header(headers, "Authorization")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return _header(headers, "x-api-key").strip()


def scope(headers):
    session = _header(headers, "x-linger-skydive-session-id")
    if not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", session):
        raise ValueError("missing or invalid Skydive session")
    credential = api_credential(headers)
    return (hashlib.sha256(credential.encode()).digest(), session)


class FrameStore:
    """Bounded, per-vision-reader staging for lossless rehydration and KV-prefix reuse."""

    def __init__(self, limit=32 << 20, ttl=120, clock=time.monotonic):
        self.entries = OrderedDict()
        self.size = 0
        self.limit, self.ttl, self.clock = limit, ttl, clock
        self.lock = threading.Lock()
        self.worker = threading.Lock()

    def _expire(self, now):
        while self.entries:
            _, deadline = next(iter(self.entries.values()))
            if deadline > now and self.size <= self.limit and len(self.entries) <= 128:
                break
            _, (payload, _) = self.entries.popitem(last=False)
            self.size -= _entry_size(payload)

    def remember(self, owner, key, url):
        with self.lock:
            now = self.clock()
            previous = self.entries.pop((owner, key), None)
            self.size += _entry_size(url) - (_entry_size(previous[0]) if previous else 0)
            self.entries[owner, key] = (url, now + self.ttl)
            self._expire(now)

    def remember_bytes(self, owner, key, fmt: str, raw_bytes: bytes):
        if fmt not in ("jpeg", "png"):
            raise ValueError(f"unsupported image format: {fmt!r}")
        frame = _RawFrame(fmt, bytes(raw_bytes))
        with self.lock:
            now = self.clock()
            previous = self.entries.pop((owner, key), None)
            self.size += len(frame.data) - (_entry_size(previous[0]) if previous else 0)
            self.entries[owner, key] = (frame, now + self.ttl)
            self._expire(now)

    def hydrate(self, owner, messages, *, prefetched_out: dict[str, bytes] | None = None):
        missing = set()
        expanded = 0
        pending_inline = {}
        to_remember = []
        to_replace = []
        to_prefetch = []
        to_refresh = []
        to_strip = []
        nonce = None
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        for message in messages:
            role = message.get("role") if isinstance(message, dict) else None
            parts = message.get("content") if isinstance(message, dict) else None
            for part in parts if isinstance(parts, list) else ():
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    continue
                image = part.get("image_url")
                if not isinstance(image, dict) or not isinstance(image.get("url"), str):
                    continue
                url = image["url"]
                part_bytes = len(url)
                if url.startswith(PREFIX):
                    key = url[len(PREFIX):]
                    if not re.fullmatch("[0-9a-f]{24}", key):
                        raise ValueError("invalid image ID")
                    hit_payload = pending_inline.get(key)
                    if hit_payload is None:
                        with self.lock:
                            self._expire(self.clock())
                            hit = self.entries.get((owner, key))
                        if hit:
                            hit_payload = hit[0]
                            to_refresh.append(key)
                    if hit_payload is None:
                        missing.add(key)
                        continue
                    if isinstance(hit_payload, _RawFrame):
                        if prefetched_out is not None and role != "tool":
                            if nonce is None:
                                nonce = secrets.token_hex(8)
                            ref_url = f"{PREFIX}{key}?ref={len(to_prefetch)}:{nonce}"
                            part_bytes = len(hit_payload.data)
                            to_prefetch.append((image, ref_url, hit_payload.data))
                        else:
                            part_bytes = hit_payload.expanded_url_len()
                            to_replace.append((image, hit_payload))
                    else:
                        part_bytes = len(hit_payload)
                        to_replace.append((image, hit_payload))
                elif url.startswith(VISION_SHM_PREFIX):
                    if "blob_key" in image:
                        to_strip.append(image)
                    continue
                elif "blob_key" in image:
                    key = image.get("blob_key")
                    to_strip.append(image)
                    if key is not None:
                        if not isinstance(key, str) or frame_key(checked_data(url)) != key:
                            raise ValueError("incorrect image ID")
                        pending_inline[key] = url
                        to_remember.append((key, url))
                expanded += part_bytes
                if expanded > MAX_EXPANDED:
                    raise ValueError("expanded image budget exceeded")
        # Apply store/message mutations only after every part passes validation.
        for image in to_strip:
            image.pop("blob_key", None)
        if to_refresh:
            with self.lock:
                now = self.clock()
                self._expire(now)
                for key in to_refresh:
                    hit = self.entries.get((owner, key))
                    if hit:
                        self.entries[owner, key] = (hit[0], now + self.ttl)
                        self.entries.move_to_end((owner, key))
        for key, url in to_remember:
            self.remember(owner, key, url)
        if not missing:
            materialized: dict[int, str] = {}
            for image, resolved in to_replace:
                if isinstance(resolved, _RawFrame):
                    url_str = materialized.get(id(resolved))
                    if url_str is None:
                        url_str = resolved.to_data_url()
                        materialized[id(resolved)] = url_str
                    image["url"] = url_str
                else:
                    image["url"] = resolved
            if prefetched_out is not None:
                for image, ref_url, raw_data in to_prefetch:
                    image["url"] = ref_url
                    prefetched_out[ref_url] = raw_data
        return sorted(missing)


def _foreground_busy_locked(service) -> bool:
    return bool(
        getattr(service, "admission_reserved", 0)
        or getattr(service, "live_reqs", None)
        or getattr(service, "_vision_quiescing", False)
        or service._batch_slots_busy()
    )


def preencode(service, owner, req, cancel):
    """One speculative job maximum. Never load another model or queue behind generation."""
    with service.try_use_loaded_model(req.get("model")) as (leased, reason):
        if not leased:
            detail = reason or "unavailable"
            return 503, {"status": detail, "reason": detail}
        if getattr(service, "draining", False):
            return 503, {"status": "unavailable", "reason": "draining"}
        reader = getattr(service, "vision", None)
        if reader is None:
            return 503, {"status": "unavailable", "reason": "no_vision_reader"}
        if getattr(reader, "elastic", False):
            return 503, {"status": "unavailable", "reason": "elastic_vision"}
        alive_fn = getattr(reader, "alive", None)
        if not (callable(alive_fn) and alive_fn()):
            starting_fn = getattr(reader, "is_starting", None)
            if callable(starting_fn) and starting_fn():
                return 503, {"status": "unavailable", "reason": "reader_starting"}
            if not (callable(alive_fn) and alive_fn()):
                return 503, {"status": "unavailable", "reason": "reader_not_running"}
        store = reader.frame_store
        if not store.worker.acquire(blocking=False):
            return 429, {"status": "busy"}
        try:
            # Keep the normal GPU turn policy. Skip instead of pausing an active batch.
            concurrent = service._concurrent_vision_encode_enabled()
            status_lock = getattr(service, "status_lock", None) or contextlib.nullcontext()
            if not concurrent:
                with status_lock:
                    if _foreground_busy_locked(service):
                        return 429, {"status": "busy"}
            raw_url = req.get("image_url")
            shm_fmt = None
            url = None
            if isinstance(raw_url, str) and raw_url.startswith(VISION_SHM_PREFIX):
                if not vision_shm.shm_enabled() or not vision_shm.shm_available():
                    raise ValueError("vision_shm is unavailable")
                raw_bytes, shm_fmt, _, _ = vision_shm.read_input_shm_url(raw_url, max_bytes=MAX_FRAME)
                prepared = reader.prepare_keys([raw_bytes], cancel)
                key = frame_key_bytes(shm_fmt, raw_bytes)
            else:
                url, raw_bytes = checked_data_bytes(raw_url)
                prepared = reader.prepare_keys([raw_bytes], cancel)
                key = frame_key(url)
            hit = reader.lookup_emb_cached(prepared[0][1])
            if hit is None:
                if not concurrent and not service.fifo.acquire(blocking=False):
                    return 429, {"status": "busy"}
                quiesced = False
                try:
                    if concurrent:
                        if not service._concurrent_vision_encode_enabled():
                            return 429, {"status": "busy"}
                    else:
                        with status_lock:
                            if _foreground_busy_locked(service):
                                return 429, {"status": "busy"}
                            if (getattr(getattr(service, "engine", None), "batch", 0)
                                    and hasattr(service, "_vision_quiesce_depth")):
                                service._vision_quiesce_depth += 1
                                service._vision_quiescing = True
                                quiesced = True
                    # Preencode rejects elastic readers, so never re-enter svc.fifo or blocking _quiesce_batch
                    # inside _encode_vision_items.
                    result = service._encode_vision_items(
                        prepared, [0], [], cancel, {}, holding_fifo=True, allow_quiesce=False
                    )[0]
                finally:
                    if quiesced:
                        with status_lock:
                            service._vision_quiesce_depth -= 1
                            if service._vision_quiesce_depth == 0:
                                service._vision_quiescing = False
                                cond = getattr(service, "_vision_cond", None)
                                if cond is not None:
                                    cond.notify_all()
                    if not concurrent:
                        service.fifo.release()
            else:
                result = hit
            if shm_fmt is not None:
                store.remember_bytes(owner, key, shm_fmt, raw_bytes)
            else:
                store.remember(owner, key, url)
            return 200, {"status": "ready", "image_id": key, "tokens": result[1], "cached": hit is not None}
        finally:
            store.worker.release()


def enabled():
    return os.environ.get("STRATA_VISION_PREENCODE") == "1"


_UNSET = object()

_VISION_STATUS_HINTS = {
    "api_key_required": "start the server with --api-key",
    "elastic_vision": "set vision.elastic=false (or use --batch) for a resident reader",
    "no_vision_reader": "no separate vision reader is configured",
    "reader_not_running": "the vision reader is not running",
    "unloaded": "the model is not loaded",
    "draining": "the server is shutting down",
    "cpu_vision": "requires a GPU vision reader",
    "darwin_small_ram": "requires more than 24 GiB unified RAM on macOS",
}


def canonical_image_digest_ref(src) -> str:
    """Canonical image key for conversation digests: invariant across `linger-blob://<K>?ref=...`,
    `linger-blob://<K>`, and inline JPEG/PNG data URLs without re-encoding raw frame bytes."""
    if isinstance(src, str):
        if src.startswith(PREFIX):
            return src.split("?", 1)[0]
        if src.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")) and src.isascii():
            return PREFIX + frame_key(src)
    return str(src or "")


def preencode_status(service, *, vision=_UNSET) -> tuple[bool, str | None]:
    """Whether `/v1/vision/preencode` and Skydive frame dedup are currently usable, plus disabled reason."""
    reader = getattr(service, "vision", None) if vision is _UNSET else vision
    if not enabled():
        return False, "env_disabled"
    if not bool(getattr(service, "api_key", "")):
        return False, "api_key_required"
    if getattr(service, "draining", False):
        return False, "draining"
    if callable(getattr(service, "loaded", None)) and not service.loaded():
        return False, "unloaded"
    if reader is None:
        return False, "no_vision_reader"
    if getattr(reader, "elastic", False):
        return False, "elastic_vision"
    starting_fn = getattr(reader, "is_starting", None)
    if callable(starting_fn) and starting_fn():
        return True, None
    alive_fn = getattr(reader, "alive", None)
    if not (callable(alive_fn) and alive_fn()):
        return False, "reader_not_running"
    return True, None


def concurrent_status(service, *, vision=_UNSET, darwin_ram_fn, darwin_small_ram_max) -> tuple[bool, str | None]:
    """Whether opt-in concurrent GPU vision encoding (`STRATA_VISION_CONCURRENT_ENCODE=1`) is active."""
    reader = getattr(service, "vision", None) if vision is _UNSET else vision
    if os.environ.get("STRATA_VISION_CONCURRENT_ENCODE") != "1":
        return False, "env_disabled"
    if reader is None:
        return False, "no_vision_reader"
    if getattr(reader, "elastic", False):
        return False, "elastic_vision"
    if getattr(reader, "cpu_only", False) or getattr(reader, "on_cpu", False):
        return False, "cpu_vision"
    if sys.platform == "darwin":
        ram = darwin_ram_fn()
        if ram is None or ram <= darwin_small_ram_max:
            return False, "darwin_small_ram"
    return True, None


def capabilities(service) -> tuple[bool, bool]:
    """Single-snapshot `(linger_frame_dedup, vision_concurrent_encode)` pair."""
    reader = getattr(service, "vision", None)
    dedup = service.vision_preencode_status(vision=reader)[0]
    if not dedup:
        return False, False
    return True, service._concurrent_vision_encode_status(vision=reader)[0]


def log_status(service) -> None:
    pre_env = enabled()
    conc_env = os.environ.get("STRATA_VISION_CONCURRENT_ENCODE") == "1"
    if not pre_env and not conc_env:
        return
    reader = getattr(service, "vision", None)
    hints = _VISION_STATUS_HINTS

    def _log_standalone_concurrent() -> None:
        conc_ok, conc_reason = service._concurrent_vision_encode_status(vision=reader)
        if conc_ok:
            print(
                "[strata] vision: concurrent GPU vision encode enabled (STRATA_VISION_CONCURRENT_ENCODE=1)",
                flush=True,
            )
        else:
            hint = hints.get(conc_reason or "", conc_reason or "unavailable")
            print(
                f"[strata] vision: STRATA_VISION_CONCURRENT_ENCODE=1 requested but inactive "
                f"({conc_reason}: {hint})",
                flush=True,
            )

    if pre_env:
        pre_ok, pre_reason = service.vision_preencode_status(vision=reader)
        if pre_ok:
            if conc_env:
                conc_ok, conc_reason = service._concurrent_vision_encode_status(vision=reader)
                if conc_ok:
                    print("[strata] vision: preencode enabled (concurrent encode active)", flush=True)
                else:
                    hint = hints.get(conc_reason or "", conc_reason or "unavailable")
                    print(
                        f"[strata] vision: preencode enabled (concurrent encode inactive: {conc_reason} - {hint})",
                        flush=True,
                    )
            else:
                print(
                    "[strata] vision: preencode enabled (idle-only; set STRATA_VISION_CONCURRENT_ENCODE=1 "
                    "for concurrent encode)",
                    flush=True,
                )
        else:
            hint = hints.get(pre_reason or "", pre_reason or "unavailable")
            print(
                f"[strata] vision: STRATA_VISION_PREENCODE=1 requested but inactive ({pre_reason}: {hint})",
                flush=True,
            )
            if conc_env:
                _log_standalone_concurrent()
    else:
        _log_standalone_concurrent()
