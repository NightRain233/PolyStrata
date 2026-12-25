#!/usr/bin/env python3
"""Unit and mocked ThreadingHTTPServer tests for tools/bench_agent_ux_gate.py.

Pure Python 3.9+ stdlib only, zero GPU, zero network outside loopback mocks.
"""

from __future__ import annotations

import ast
import base64
import ctypes
import http.server
import io
import json
import os
import re
import socketserver
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
import zlib
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_agent_ux_gate as gate  # noqa: E402


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockGateState:
    def __init__(
        self,
        *,
        api_key: str | None = "unit-key",
        model_id: str = "mock-agent-model",
        engine_log: Path | None = None,
        server_log: Path | None = None,
    ) -> None:
        self.api_key = api_key
        self.model_id = model_id
        self.engine_log = engine_log
        self.server_log = server_log
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.trace_events: list[dict[str, Any]] = []
        self.trace_enabled = True

        # Behavior switches for negative tests
        self.reasoning_delay_s = 0.005
        self.answer_delay_s = 0.004
        self.reasoning_chunks = 6
        self.answer_chunks = 4
        self.tool_call_override: list[dict[str, Any]] | None = None
        self.wedge_post_cancel = False
        self.wedge_mode = "http500"  # "http500" | "reset"
        self.saw_cancel_probe = False
        self.soak_cold_recompute_on_visit2 = False
        self.soak_itl_spike_s = 0.0
        self.reject_optional_field: str | None = None
        self.omit_usage = False

        # Vision controls
        self.vision_status: dict[str, Any] | None = {"enabled": True, "available": True}
        self.vision_status_404 = False
        self.vision_http_error: tuple[int, str] | None = None
        self.vision_http_error_turn = 1
        self.vision_extra_miss = 0
        self.emit_slo_vision = True
        self.seen_image_uris: dict[int, list[str]] = {}
        self.cua_turn_counter = 0

        # Anthropic controls
        self.anthropic_turn_counter = 0
        self.anthropic_turn2_cache_read: int | None = 1800
        self.anthropic_malformed: str | None = None  # "missing_stop" | "orphan_delta" | "trailing_event" | "error_event"
        self.anthropic_emit_tool_use = True

        # Responses controls
        self.responses_turn_counter = 0
        self.responses_turn2_cached: int | None = 1750
        self.responses_malformed: str | None = None  # "event_mismatch" | "missing_completed" | "failed" | "bad_seq"
        self.responses_emit_fc = True

        # Log controls
        self.draft_accepted = 42
        self.draft_total = 50
        self.emit_fallback_lines: list[str] = []

        # Concurrent agent soak controls
        self.concurrent_content_delay_s = 0.003
        self.concurrent_fail_seed = False
        self.concurrent_fail_cancel_retry = False
        self.concurrent_cache_miss = False

    def append_engine_log(self, line: str) -> None:
        if not self.engine_log:
            return
        with self.lock:
            with self.engine_log.open("a", encoding="utf-8") as f:
                f.write(line.rstrip("\n") + "\n")

    def append_server_log(self, line: str) -> None:
        if not self.server_log:
            return
        with self.lock:
            with self.server_log.open("a", encoding="utf-8") as f:
                f.write(line.rstrip("\n") + "\n")


def _extract_chat_text(msgs: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text") or ""))
    return "\n".join(parts)


def _extract_image_uris(msgs: list[dict[str, Any]]) -> list[str]:
    uris: list[str] = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    url = (p.get("image_url") or {}).get("url")
                    if isinstance(url, str):
                        uris.append(url)
    return uris


def _make_mock_handler(state: MockGateState):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _start_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        def _write_sse(self, text: str) -> bool:
            try:
                self.wfile.write(text.encode("utf-8"))
                self.wfile.flush()
                return True
            except OSError:
                self.close_connection = True
                return False

        def _check_auth(self, *, anthropic: bool = False) -> bool:
            if not state.api_key:
                return True
            want_bearer = f"Bearer {state.api_key}"
            if self.headers.get("Authorization") != want_bearer:
                self._send_json(401, {"error": "unauthorized"})
                return False
            if anthropic and self.headers.get("x-api-key") != state.api_key:
                self._send_json(401, {"error": "missing x-api-key"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": state.model_id}]})
                return
            if self.path == "/v1/status":
                if state.vision_status_404:
                    self._send_json(404, {"error": "not found"})
                    return
                self._send_json(200, {"vision": state.vision_status})
                return
            if self.path.startswith("/v1/trace") and state.trace_enabled:
                with state.lock:
                    evs = list(state.trace_events)
                self._send_json(
                    200,
                    {
                        "schema": "polystrata.trace/v1",
                        "server_time_ms": int(time.time() * 1000),
                        "engine": {"model": state.model_id, "binary_trace": True},
                        "events": evs,
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            is_anthropic = self.path == "/v1/messages"
            if not self._check_auth(anthropic=is_anthropic):
                return
            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(raw_body)
            with state.lock:
                state.requests.append({"path": self.path, "headers": dict(self.headers), "body": payload})

            if self.path == "/v1/chat/completions":
                self._handle_chat(payload)
                return
            if self.path == "/v1/messages":
                if self.headers.get("anthropic-version") != "2023-06-01":
                    self._send_json(400, {"error": "missing anthropic-version"})
                    return
                self._handle_anthropic(payload)
                return
            if self.path == "/v1/responses":
                self._handle_responses(payload)
                return
            self._send_json(404, {"error": "unknown path"})

        def _handle_chat(self, payload: dict[str, Any]) -> None:
            if state.reject_optional_field and state.reject_optional_field in payload:
                self._send_json(400, {"error": f"unknown field {state.reject_optional_field}"})
                return

            msgs = payload.get("messages") or []
            full_txt = _extract_chat_text(msgs)
            last_user = _extract_chat_text([msgs[-1]]) if msgs else ""
            sys_txt = _extract_chat_text([msgs[0]]) if msgs and msgs[0].get("role") == "system" else ""
            tools = payload.get("tools") or []
            img_uris = _extract_image_uris(msgs)

            # Post-cancel probe
            if "Reply with OK only." in last_user:
                state.saw_cancel_probe = True
                if state.wedge_post_cancel:
                    if state.wedge_mode == "reset":
                        self.connection.close()
                        self.close_connection = True
                        return
                    self._send_json(500, {"error": "engine wedged after cancel"})
                    return
                self._stream_openai_reply(
                    content_chunks=["OK"],
                    reasoning_chunks=[],
                    prompt_tokens=16,
                    cached_tokens=0,
                    reasoning_tokens=0,
                )
                return

            # Vision CUA turn
            if img_uris or "review screenshots" in last_user:
                with state.lock:
                    state.cua_turn_counter += 1
                    turn_no = state.cua_turn_counter
                    state.seen_image_uris[turn_no] = list(img_uris)
                if state.vision_http_error and turn_no == state.vision_http_error_turn:
                    code, msg = state.vision_http_error
                    self._send_json(code, {"error": msg})
                    return
                m_new = re.search(r"new=(\d+),\s*total=(\d+)", last_user)
                n_new = int(m_new.group(1)) if m_new else len(img_uris)
                n_tot = int(m_new.group(2)) if m_new else len(img_uris)
                v_miss = n_new + state.vision_extra_miss
                v_hit = max(0, n_tot - n_new)
                if state.emit_slo_vision:
                    slo_obj = {
                        "queue_wait_ms": 0.5,
                        "vision_ms": 12.5 * max(1, v_miss),
                        "vision_hit": v_hit,
                        "vision_miss": v_miss,
                        "vision_kv_skip": 0,
                        "quiesce_ms": 0.0,
                        "prefill_ms": 30.0,
                        "prefill_tps": 1000.0,
                        "decode_ms": 50.0,
                        "decode_tps": 40.0,
                        "solo_switches": 0,
                        "d_per_r": 0.8,
                    }
                    state.append_server_log("[strata] slo: " + json.dumps(slo_obj, separators=(",", ":")))
                self._stream_openai_reply(
                    content_chunks=["Click ", "Next."],
                    reasoning_chunks=[],
                    prompt_tokens=200 + n_tot * 100,
                    cached_tokens=100 if turn_no > 1 else 0,
                    reasoning_tokens=0,
                    content_delay_s=0.004,
                )
                return

            # Concurrent background text request during CUA
            if "Background ping" in last_user:
                slo_obj = {
                    "queue_wait_ms": 0.2,
                    "vision_ms": 0.0,
                    "vision_hit": 0,
                    "vision_miss": 0,
                    "vision_kv_skip": 0,
                    "quiesce_ms": 0.0,
                    "prefill_ms": 5.0,
                    "prefill_tps": 800.0,
                    "decode_ms": 10.0,
                    "decode_tps": 50.0,
                    "solo_switches": 0,
                    "d_per_r": 0.7,
                }
                state.append_server_log("[strata] slo: " + json.dumps(slo_obj, separators=(",", ":")))
                self._stream_openai_reply(
                    content_chunks=["OK"],
                    reasoning_chunks=[],
                    prompt_tokens=24,
                    cached_tokens=0,
                    reasoning_tokens=0,
                )
                return

            # Tool call request
            if tools:
                if state.tool_call_override is not None:
                    tcs = state.tool_call_override
                else:
                    tcs = [
                        {
                            "index": 0,
                            "id": "call_metrics_1",
                            "type": "function",
                            "function": {
                                "name": "inspect_service_metrics",
                                "arguments": json.dumps({
                                    "service": "gateway",
                                    "window_minutes": 15,
                                    "include_latency_hist": True,
                                }),
                            },
                        }
                    ]
                self._start_sse()
                if tcs:
                    self._write_sse(
                        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": tcs}}]}) + "\n\n"
                    )
                self._write_sse(
                    "data: "
                    + json.dumps({
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 18},
                    })
                    + "\n\n"
                )
                self._write_sse("data: [DONE]\n\n")
                return

            # Mid-stream cancel long generation
            if "12-point explanation" in last_user:
                self._start_sse()
                for idx in range(60):
                    if not self._write_sse(
                        "data: "
                        + json.dumps({"choices": [{"index": 0, "delta": {"content": f"step{idx} "}}]})
                        + "\n\n"
                    ):
                        return
                    time.sleep(0.01)
                self._write_sse("data: [DONE]\n\n")
                return

            # Multi-room soak turn
            if "ISOLATED ROOM " in sys_txt:
                m_vis = re.search(r"visit\s+(\d+)", last_user)
                visit = int(m_vis.group(1)) if m_vis else 1
                if visit >= 2:
                    state.append_engine_log(
                        "strata-poly: conversation cache: restored 4096 tokens (exact) in 18.5 ms; "
                        "parked=2 bytes=209715200 evictions=0"
                    )
                cached = 0 if (visit == 1 or (state.soak_cold_recompute_on_visit2 and visit == 2)) else 3500
                self._stream_openai_reply(
                    content_chunks=["Room ", "reply ", "ok."],
                    reasoning_chunks=[],
                    prompt_tokens=4100,
                    cached_tokens=cached,
                    reasoning_tokens=0,
                    content_delay_s=0.002,
                    itl_spike_s=state.soak_itl_spike_s if visit == 2 else 0.0,
                )
                return

            # Side turn in multiroom soak
            if "Tiny side call" in sys_txt:
                state.append_engine_log(
                    "strata-poly: conversation cache: parked 4096 tokens in 9.0 ms; parked=3 bytes=300000000 evictions=0"
                )
                self._stream_openai_reply(
                    content_chunks=["Side ", "ready."],
                    reasoning_chunks=[],
                    prompt_tokens=80,
                    cached_tokens=0,
                    reasoning_tokens=0,
                )
                return

            # Concurrent agent soak: post-cancel retry on room history
            if "Post-cancel retry" in last_user:
                if state.concurrent_fail_cancel_retry:
                    self._send_json(500, {"error": "slot wedged after concurrent cancel"})
                    return
                self._stream_openai_reply(
                    content_chunks=["Retry ", "confirmed ", "ok."],
                    reasoning_chunks=[],
                    prompt_tokens=8200,
                    cached_tokens=0 if state.concurrent_cache_miss else 7800,
                    reasoning_tokens=0,
                    content_delay_s=state.concurrent_content_delay_s,
                )
                return

            # Concurrent agent soak: cold intruder
            if "UNRELATED COLD INTRUDER" in sys_txt:
                self._stream_openai_reply(
                    content_chunks=["Intruder ", "summary ", "done."],
                    reasoning_chunks=[],
                    prompt_tokens=4096,
                    cached_tokens=0,
                    reasoning_tokens=0,
                    content_delay_s=state.concurrent_content_delay_s,
                )
                return

            # Concurrent agent soak: side title
            if last_user.startswith("Side title #"):
                self._stream_openai_reply(
                    content_chunks=["Room ", "Status ", "Check"],
                    reasoning_chunks=[],
                    prompt_tokens=48,
                    cached_tokens=0,
                    reasoning_tokens=0,
                    content_delay_s=state.concurrent_content_delay_s,
                )
                return

            # Concurrent agent soak: seed and room waves
            if "SHARED CODEBASE CONTEXT FOR CONCURRENT AGENT SESSIONS" in sys_txt:
                if last_user.startswith("Seed warmup:"):
                    if state.concurrent_fail_seed:
                        self._send_json(500, {"error": "seed warmup backend error"})
                        return
                    self._stream_openai_reply(
                        content_chunks=["Seed ", "context ", "loaded."],
                        reasoning_chunks=[],
                        prompt_tokens=8192,
                        cached_tokens=0,
                        reasoning_tokens=0,
                        content_delay_s=state.concurrent_content_delay_s,
                    )
                    return
                cached = 0 if state.concurrent_cache_miss else 7800
                self._stream_openai_reply(
                    content_chunks=["Wave ", "room ", "reply ", "ok."],
                    reasoning_chunks=[],
                    prompt_tokens=8250,
                    cached_tokens=cached,
                    reasoning_tokens=0,
                    content_delay_s=state.concurrent_content_delay_s,
                )
                return

            # Realistic sampling turn
            state.append_engine_log(
                f"strata serve: prompt 128 tokens = 64 reused + 64 read in 20 ms (3200.0 tok/s), "
                f"60 generated in 1000 ms (60.0 tok/s), drafts accepted {state.draft_accepted} of {state.draft_total}"
            )
            for fb_line in state.emit_fallback_lines:
                state.append_server_log(fb_line)
            if state.trace_enabled:
                with state.lock:
                    state.trace_events.append({
                        "kind": "decode_window",
                        "ts_ms": int(time.time() * 1000),
                        "dur_ms": 120.0,
                        "tokens": 6,
                        "gpu_experts": 100,
                        "cpu_experts": 20,
                    })
            r_chunks = [f"think{i} " for i in range(state.reasoning_chunks)]
            c_chunks = [f"ans{i} " for i in range(state.answer_chunks)]
            self._stream_openai_reply(
                content_chunks=c_chunks,
                reasoning_chunks=r_chunks,
                prompt_tokens=128,
                cached_tokens=64,
                reasoning_tokens=len(r_chunks),
                reasoning_delay_s=state.reasoning_delay_s,
                content_delay_s=state.answer_delay_s,
            )

        def _stream_openai_reply(
            self,
            *,
            content_chunks: list[str],
            reasoning_chunks: list[str],
            prompt_tokens: int,
            cached_tokens: int,
            reasoning_tokens: int,
            reasoning_delay_s: float = 0.0,
            content_delay_s: float = 0.0,
            itl_spike_s: float = 0.0,
        ) -> None:
            self._start_sse()
            for i, tok in enumerate(reasoning_chunks):
                if i > 0 and reasoning_delay_s > 0:
                    time.sleep(reasoning_delay_s)
                self._write_sse(
                    "data: " + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": tok}}]}) + "\n\n"
                )
            for i, tok in enumerate(content_chunks):
                if i == 1 and itl_spike_s > 0:
                    time.sleep(itl_spike_s)
                elif i > 0 and content_delay_s > 0:
                    time.sleep(content_delay_s)
                self._write_sse(
                    "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": tok}}]}) + "\n\n"
                )
            final_chunk: dict[str, Any] = {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            if not state.omit_usage:
                comp = len(reasoning_chunks) + len(content_chunks)
                usage: dict[str, Any] = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                }
                if reasoning_tokens > 0:
                    usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
                final_chunk["usage"] = usage
            self._write_sse("data: " + json.dumps(final_chunk) + "\n\n")
            self._write_sse("data: [DONE]\n\n")

        def _handle_anthropic(self, payload: dict[str, Any]) -> None:
            is_title = int(payload.get("max_tokens") or 0) == 100 and not payload.get("tools")
            with state.lock:
                if not is_title:
                    state.anthropic_turn_counter += 1
                turn_no = state.anthropic_turn_counter

            self._start_sse()
            def emit(ename: str, obj: dict[str, Any]) -> None:
                self._write_sse(f"event: {ename}\ndata: {json.dumps(obj)}\n\n")

            if state.anthropic_malformed == "error_event" and not is_title:
                emit("error", {"type": "error", "error": {"message": "boom"}})
                return

            emit("message_start", {"type": "message_start", "message": {"id": "msg_1", "role": "assistant"}})
            if state.anthropic_malformed == "orphan_delta" and not is_title:
                emit(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "oops"}},
                )
            elif is_title:
                emit("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
                emit("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Config Check"}})
                emit("content_block_stop", {"type": "content_block_stop", "index": 0})
            elif turn_no == 1 and state.anthropic_emit_tool_use:
                emit(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read_config_key", "input": {}},
                    },
                )
                emit(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": '{"key": "cache_mode"}'},
                    },
                )
                emit("content_block_stop", {"type": "content_block_stop", "index": 0})
            else:
                emit("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
                emit("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "cache_mode is enabled."}})
                emit("content_block_stop", {"type": "content_block_stop", "index": 0})

            cache_read = 0
            if not is_title and turn_no >= 2:
                cache_read = 0 if state.anthropic_turn2_cache_read is None else state.anthropic_turn2_cache_read
            emit(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use" if (not is_title and turn_no == 1 and state.anthropic_emit_tool_use) else "end_turn"},
                    "usage": {
                        "input_tokens": 1,
                        "cache_creation_input_tokens": 100,
                        "cache_read_input_tokens": cache_read,
                        "output_tokens": 12,
                    },
                },
            )
            if state.anthropic_malformed == "missing_stop" and not is_title:
                return
            emit("message_stop", {"type": "message_stop"})
            if state.anthropic_malformed == "trailing_event" and not is_title:
                emit("ping", {"type": "ping"})

        def _handle_responses(self, payload: dict[str, Any]) -> None:
            meta = payload.get("client_metadata") or {}
            is_title = "x-codex-turn-metadata" in meta
            with state.lock:
                if not is_title:
                    state.responses_turn_counter += 1
                turn_no = state.responses_turn_counter

            self._start_sse()
            seq = 0
            def emit(ename: str, data: dict[str, Any], *, override_seq: int | None = None) -> None:
                nonlocal seq
                cur_seq = seq if override_seq is None else override_seq
                seq += 1
                obj = {"type": data.pop("type", ename), "sequence_number": cur_seq, **data}
                self._write_sse(f"event: {ename}\ndata: {json.dumps(obj)}\n\n")

            emit("response.created", {"response": {"id": "resp_1", "status": "in_progress"}})
            if state.responses_malformed == "failed" and not is_title:
                emit("response.failed", {"response": {"id": "resp_1", "status": "failed"}})
                return
            if state.responses_malformed == "event_mismatch" and not is_title:
                emit("response.output_text.delta", {"type": "response.wrong.type", "delta": "x"})
            elif state.responses_malformed == "bad_seq" and not is_title:
                emit("response.in_progress", {"response": {"id": "resp_1"}}, override_seq=0)

            out_items: list[dict[str, Any]]
            if not is_title and turn_no == 1 and state.responses_emit_fc:
                fc_item = {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_flag_1",
                    "name": "read_status_flag",
                    "arguments": '{"flag":"kv_warm"}',
                }
                emit("response.output_item.added", {"item": fc_item})
                emit("response.output_item.done", {"item": fc_item})
                out_items = [fc_item]
            else:
                msg_item = {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Title" if is_title else "kv_warm is true."}],
                }
                emit("response.output_item.done", {"item": msg_item})
                out_items = [msg_item]

            if state.responses_malformed == "missing_completed" and not is_title:
                return
            cached = 0
            if not is_title and turn_no >= 2:
                cached = 0 if state.responses_turn2_cached is None else state.responses_turn2_cached
            emit(
                "response.completed",
                {
                    "response": {
                        "id": "resp_1",
                        "status": "completed",
                        "output": out_items,
                        "usage": {
                            "input_tokens": 2100,
                            "output_tokens": 12,
                            "input_tokens_details": {"cached_tokens": cached},
                        },
                    }
                },
            )

    return Handler


@contextmanager
def run_mock_server(state: MockGateState):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
    host, port = srv.server_address
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = gate.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


def _parse_png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    chunks: list[tuple[bytes, bytes]] = []
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        crc_got = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        crc_exp = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        assert crc_got == crc_exp, f"CRC mismatch on chunk {ctype!r}"
        chunks.append((ctype, cdata))
        pos += 12 + length
    return chunks


class BenchAgentUxGateTests(unittest.TestCase):
    def test_01_all_six_suites_pass_end_to_end_and_png_integrity(self) -> None:
        # Verify PNG structure, distinctness, and caching first.
        cache = gate.PngCache(size=32)
        p0 = cache.get_bytes(0)
        p1 = cache.get_bytes(1)
        p0_again = cache.get_bytes(0)
        self.assertIs(p0, p0_again)
        self.assertNotEqual(p0, p1)
        self.assertEqual(cache.get_data_uri(0), "data:image/png;base64," + base64.b64encode(p0).decode("ascii"))
        chunks = _parse_png_chunks(p0)
        self.assertEqual([c[0] for c in chunks], [b"IHDR", b"IDAT", b"IEND"])
        w, h, bdepth, ctype, comp, flt, inter = struct.unpack(">IIBBBBB", chunks[0][1])
        self.assertEqual((w, h, bdepth, ctype, comp, flt, inter), (32, 32, 8, 2, 0, 0, 0))
        decompressed = zlib.decompress(chunks[1][1])
        self.assertEqual(len(decompressed), 32 * (1 + 32 * 3))

        with tempfile.TemporaryDirectory() as td:
            eng_log = Path(td) / "engine.log"
            srv_log = Path(td) / "server.log"
            eng_log.write_text(
                "strata-poly: loaded in 1.2 s; 120 of 256 routed experts in VRAM (4.5 GiB)\n",
                encoding="utf-8",
            )
            srv_log.write_text("", encoding="utf-8")
            report_path = Path(td) / "report.json"
            trace_path = Path(td) / "trace.json"
            state = MockGateState(engine_log=eng_log, server_log=srv_log)

            with (
                mock.patch.object(gate, "count_open_fds", return_value=24),
                mock.patch.object(gate, "get_process_rss_mib", return_value=512.0),
                mock.patch.object(gate, "get_swap_used_mib", return_value=128.0),
                mock.patch.object(gate, "get_vram_used_mib", return_value=4096.0),
                run_mock_server(state) as url,
            ):
                rc, stdout, stderr = _run_cli([
                    "--url", url,
                    "--api-key", "unit-key",
                    "--engine-log", str(eng_log),
                    "--server-log", str(srv_log),
                    "--server-pid", str(os.getpid()),
                    "--suites", "all",
                    "--sampling-turns", "2",
                    "--cancel-settle-s", "0.02",
                    "--soak-prefix-tokens", "256",
                    "--soak-turns", "6",
                    "--soak-delta-tokens", "64",
                    "--cua-turns", "4",
                    "--cua-min-images", "2",
                    "--cua-max-images", "4",
                    "--cua-image-size", "32",
                    "--cua-concurrent-bg",
                    "--cua-bg-workers", "2",
                    "--protocol-prefix-tokens", "256",
                    "--save", str(report_path),
                    "--save-trace", str(trace_path),
                ])

            self.assertEqual(rc, 0, f"stdout={stdout}\nstderr={stderr}")
            self.assertTrue(state.saw_cancel_probe)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["schema"], "agent-ux-gate.v1")
            self.assertEqual(report["schema_version"], 1)
            self.assertEqual(report["overall_status"], "PASS")
            self.assertEqual(report["failed_suites"], [])
            for sname in gate.ALL_SUITES:
                self.assertEqual(report["suites"][sname]["status"], "PASS", sname)
            # CUA final turn should add 0 new images and reuse earlier data URIs verbatim
            cua = report["suites"]["cua_multiturn_vision"]
            self.assertEqual(cua["image_schedule"], [2, 3, 4, 4])
            self.assertEqual(cua["turns"][-1]["new_images_this_turn"], 0)
            self.assertGreaterEqual(len(cua["bg_requests"]), 2)
            self.assertTrue(all(r["ok"] for r in cua["bg_requests"]))
            self.assertEqual(state.seen_image_uris[1][:2], state.seen_image_uris[4][:2])
            self.assertEqual(cua["vision_recompute_total"], 0)
            # Protocol suites checked tool_result / function_call_output continuations
            anth_posts = [r["body"] for r in state.requests if r["path"] == "/v1/messages"]
            self.assertEqual(len(anth_posts), 3)
            self.assertEqual(anth_posts[2]["messages"][-1]["content"][0]["type"], "tool_result")
            resp_posts = [r["body"] for r in state.requests if r["path"] == "/v1/responses"]
            self.assertEqual(len(resp_posts), 3)
            self.assertEqual(resp_posts[1]["reasoning"], {"effort": "none"})
            self.assertEqual(resp_posts[1]["max_output_tokens"], 100)
            self.assertEqual(resp_posts[2]["input"][-1]["type"], "function_call_output")
            # Compact report strips raw sample arrays and internal _-prefixed keys
            for sname, sdata in report["suites"].items():
                self.assertNotIn("itl_ms_samples", sdata, sname)
                self.assertNotIn("ttft_ms_samples", sdata, sname)
                self.assertFalse([k for k in sdata if k.startswith("_")], f"{sname}: {list(sdata)}")
            for sname in ("realistic_sampling", "multiroom_soak", "cua_multiturn_vision"):
                sdata = report["suites"][sname]
                for field in ("ttft_ms_p50", "ttft_ms_p90", "itl_max_ms", "itl_p90_ms", "itl_sample_count"):
                    self.assertIn(field, sdata, f"{sname} missing {field}")
                self.assertGreater(sdata["itl_sample_count"], 0, sname)
            # Engine & trace summaries populated
            self.assertEqual(report["engine"]["vram_experts"], 120)
            self.assertTrue(trace_path.exists())
            self.assertEqual(report["fallback_reasons"]["sam_disabled"], 0)
            self.assertEqual(report["fallback_reasons"]["kv_cow_miss"], 0)
            self.assertGreaterEqual(report["slo"]["restore_count"], 1)
            # Tool-call request runs under realistic T=0.6 + thinking sampling params
            tc_reqs = [
                r["body"] for r in state.requests
                if r["path"] == "/v1/chat/completions" and r["body"].get("tools")
            ]
            self.assertEqual(len(tc_reqs), 1)
            self.assertEqual(tc_reqs[0]["temperature"], 0.6)
            self.assertEqual(tc_reqs[0]["top_p"], 0.95)
            self.assertEqual(tc_reqs[0]["presence_penalty"], 0.2)
            self.assertEqual(tc_reqs[0]["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(tc_reqs[0]["max_tokens"], 1024)

    def test_02_sam_speed_drop_fails_exit_2(self) -> None:
        state = MockGateState()
        state.reasoning_delay_s = 0.05  # ~20 tok/s
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "realistic_sampling",
                "--sampling-turns", "2",
                "--cancel-settle-s", "0.01",
                "--min-thinking-p10-tps", "100.0",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("FAIL", stdout)

    def test_03_invalid_tool_call_variants_fail(self) -> None:
        bad_cases = [
            [],  # empty
            [{"index": 0, "id": "c1", "type": "function", "function": {"name": "wrong", "arguments": "{}"}}],
            [{"index": 0, "id": "c1", "type": "function", "function": {
                "name": "inspect_service_metrics",
                "arguments": json.dumps({"service": "gw", "window_minutes": True, "include_latency_hist": False}),
            }}],  # bool for int
            [{"index": 0, "id": "c1", "type": "function", "function": {
                "name": "inspect_service_metrics",
                "arguments": json.dumps({"service": "gw", "window_minutes": 15, "include_latency_hist": False, "extra": 1}),
            }}],  # extra key
            [{"index": 0, "id": "c1", "type": "function", "function": {
                "name": "inspect_service_metrics",
                "arguments": json.dumps({"service": "gw", "window_minutes": 15}),
            }}],  # missing key
            [{"index": 0, "id": "c1", "type": "function", "function": {
                "name": "inspect_service_metrics",
                "arguments": json.dumps({"service": "  ", "window_minutes": 15, "include_latency_hist": True}),
            }}],  # empty str
            [{"index": 0, "id": "c1", "type": "function", "function": {
                "name": "inspect_service_metrics",
                "arguments": json.dumps({"service": "gw", "window_minutes": 1441, "include_latency_hist": True}),
            }}],  # out of range
        ]
        for idx, tcs in enumerate(bad_cases):
            ok, _reason = gate.validate_inspect_service_metrics_call(tcs)
            self.assertFalse(ok, f"case {idx} should fail: {tcs}")

        state = MockGateState()
        state.tool_call_override = bad_cases[2]
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "realistic_sampling",
                "--sampling-turns", "1",
                "--cancel-settle-s", "0.01",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("tool-call invalid", stdout)

    def test_04_mid_stream_cancel_wedged_probe_fails(self) -> None:
        for mode in ("http500", "reset"):
            state = MockGateState()
            state.wedge_post_cancel = True
            state.wedge_mode = mode
            with run_mock_server(state) as url:
                rc, stdout, _ = _run_cli([
                    "--url", url, "--api-key", "unit-key",
                    "--suites", "realistic_sampling",
                    "--sampling-turns", "1",
                    "--cancel-settle-s", "0.01",
                ])
            self.assertEqual(rc, 2, f"mode={mode} stdout={stdout}")
            self.assertIn("post-cancel probe failed", stdout)

    def test_05_multiroom_soak_cold_recompute_fails(self) -> None:
        state = MockGateState()
        state.soak_cold_recompute_on_visit2 = True
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "multiroom_soak",
                "--soak-prefix-tokens", "256",
                "--soak-turns", "6",
                "--soak-delta-tokens", "64",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("cold recompute", stdout)

    def test_06_multiroom_soak_fd_leak_and_parsers(self) -> None:
        # Test macOS lsof parser strictly filtering numeric FD column.
        lsof_sample = (
            "COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\n"
            "python3  1234 user  cwd    DIR   1,15      640  123 /work\n"
            "python3  1234 user  txt    REG   1,15   123456  456 /bin/python3\n"
            "python3  1234 user    0u   CHR   16,1     0t0  789 /dev/ttys001\n"
            "python3  1234 user    3r   REG   1,15     512  101 /tmp/a\n"
            "python3  1234 user    4w   REG   1,15     512  102 /tmp/b\n"
            "python3  1234 user    5    REG   1,15     512  103 /tmp/c\n"
            "python3  1234 user    6-   REG   1,15     512  104 /tmp/d\n"
            "python3  1234 user  mem    REG   1,15   4096   105 /lib/foo.dylib\n"
        )
        self.assertEqual(gate.parse_lsof_fd_count(lsof_sample), 5)

        # Test Linux /proc/<pid>/fd and /proc/<pid>/status helpers via mock.
        with (
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.object(os, "listdir", return_value=["0", "1", "2", "3", "4", "5", "6"]),
        ):
            self.assertEqual(gate.count_open_fds(42), 7)
        self.assertEqual(gate.parse_proc_status_rss_mib("Name:\tpy\nVmRSS:\t  10240 kB\n"), 10.0)

        # Monotonic FD leak fails multiroom_soak.
        fd_seq = iter([10, 14, 18, 25])
        state = MockGateState()
        with (
            mock.patch.object(gate, "count_open_fds", side_effect=lambda _pid: next(fd_seq, 25)),
            mock.patch.object(gate, "get_process_rss_mib", return_value=100.0),
            mock.patch.object(gate, "get_swap_used_mib", return_value=50.0),
            mock.patch.object(gate, "get_vram_used_mib", return_value=None),
            run_mock_server(state) as url,
        ):
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--server-pid", "9999",
                "--suites", "multiroom_soak",
                "--soak-prefix-tokens", "256",
                "--soak-turns", "6",
                "--soak-delta-tokens", "64",
                "--max-fd-delta", "8",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("fd_delta=", stdout)

    def test_07_multiroom_soak_itl_spike_fails(self) -> None:
        state = MockGateState()
        state.soak_itl_spike_s = 0.08
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "multiroom_soak",
                "--soak-prefix-tokens", "256",
                "--soak-turns", "6",
                "--soak-delta-tokens", "64",
                "--max-itl-ms", "30.0",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("itl_max_ms=", stdout)

    def test_08_cua_vision_thrash_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv_log = Path(td) / "server.log"
            srv_log.write_text("", encoding="utf-8")
            state = MockGateState(server_log=srv_log)
            state.vision_extra_miss = 2
            with run_mock_server(state) as url:
                rc, stdout, _ = _run_cli([
                    "--url", url, "--api-key", "unit-key",
                    "--server-log", str(srv_log),
                    "--suites", "cua_multiturn_vision",
                    "--cua-turns", "3",
                    "--cua-min-images", "2",
                    "--cua-max-images", "4",
                    "--cua-image-size", "16",
                    "--max-vision-recompute", "0",
                ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("vision_recompute_total=", stdout)

    def test_09_cua_skip_vs_fail_semantics(self) -> None:
        # HTTP 500 MUST FAIL (never SKIPPED)
        state = MockGateState()
        state.vision_http_error = (500, "internal vision crash")
        state.vision_http_error_turn = 1
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "cua_multiturn_vision",
                "--cua-turns", "2", "--cua-min-images", "1", "--cua-max-images", "2", "--cua-image-size", "16",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("FAIL", stdout)

        # HTTP 400 without text-only wording MUST FAIL
        state = MockGateState()
        state.vision_http_error = (400, "invalid image payload format")
        state.vision_http_error_turn = 1
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "cua_multiturn_vision",
                "--cua-turns", "2", "--cua-min-images", "1", "--cua-max-images", "2", "--cua-image-size", "16",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("FAIL", stdout)

        # Turn-2 HTTP 400 even with text-only wording MUST FAIL
        state = MockGateState()
        state.vision_http_error = (400, "started without the vision encoder")
        state.vision_http_error_turn = 2
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "cua_multiturn_vision",
                "--cua-turns", "2", "--cua-min-images", "1", "--cua-max-images", "2", "--cua-image-size", "16",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("FAIL", stdout)

        # Explicit vision.enabled=False in /v1/status -> SKIPPED (exit 0)
        state = MockGateState()
        state.vision_status = {"enabled": False, "available": False}
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "cua_multiturn_vision",
                "--cua-turns", "2", "--cua-min-images", "1", "--cua-max-images", "2", "--cua-image-size", "16",
            ])
        self.assertEqual(rc, 0, stdout)
        self.assertIn("SKIPPED", stdout)

        # Turn-1 HTTP 400 with explicit text-only wording -> SKIPPED (exit 0)
        state = MockGateState()
        state.vision_status_404 = True
        state.vision_http_error = (400, "this server was started without the vision encoder")
        state.vision_http_error_turn = 1
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "cua_multiturn_vision",
                "--cua-turns", "2", "--cua-min-images", "1", "--cua-max-images", "2", "--cua-image-size", "16",
            ])
        self.assertEqual(rc, 0, stdout)
        self.assertIn("SKIPPED", stdout)

    def test_10_protocol_anthropic_negative_cases(self) -> None:
        # Cache evicted by 100-token title call
        state = MockGateState()
        state.anthropic_turn2_cache_read = 0
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "protocol_anthropic",
                "--protocol-prefix-tokens", "256",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("cache_read_input_tokens=0", stdout)

        # Malformed SSE lifecycles
        for kind in ("missing_stop", "orphan_delta", "trailing_event", "error_event"):
            state = MockGateState()
            state.anthropic_malformed = kind
            with run_mock_server(state) as url:
                rc, stdout, _ = _run_cli([
                    "--url", url, "--api-key", "unit-key",
                    "--suites", "protocol_anthropic",
                    "--protocol-prefix-tokens", "256",
                ])
            self.assertEqual(rc, 2, f"kind={kind} stdout={stdout}")
            self.assertIn("invalid SSE", stdout)

    def test_11_protocol_responses_negative_cases(self) -> None:
        # Turn-2 cached_tokens == 0
        state = MockGateState()
        state.responses_turn2_cached = 0
        with run_mock_server(state) as url:
            rc, stdout, _ = _run_cli([
                "--url", url, "--api-key", "unit-key",
                "--suites", "protocol_responses",
                "--protocol-prefix-tokens", "256",
            ])
        self.assertEqual(rc, 2, stdout)
        self.assertIn("cached_tokens=0", stdout)

        for kind in ("event_mismatch", "missing_completed", "failed", "bad_seq"):
            state = MockGateState()
            state.responses_malformed = kind
            with run_mock_server(state) as url:
                rc, stdout, _ = _run_cli([
                    "--url", url, "--api-key", "unit-key",
                    "--suites", "protocol_responses",
                    "--protocol-prefix-tokens", "256",
                ])
            self.assertEqual(rc, 2, f"kind={kind} stdout={stdout}")
            self.assertIn("invalid SSE", stdout)

    def test_12_slo_audit_parsing_and_fail_on_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng_log = Path(td) / "engine.log"
            srv_log = Path(td) / "server.log"
            report_path = Path(td) / "slo.json"
            eng_log.write_text(
                "strata serve: prompt 100 tokens = 50 reused + 50 read in 10 ms (5000.0 tok/s), "
                "40 generated in 500 ms (80.0 tok/s), drafts accepted 30 of 40\n"
                "strata-poly: conversation cache: restored 2048 tokens (exact) in 14.2 ms; parked=1 bytes=100 evictions=0\n"
                "strata-poly: starting again without a drafter\n"
                "strata-poly: host RAM pressure (avail=1500 MiB < soft_floor=2048 MiB): released 64 MiB\n",
                encoding="utf-8",
            )
            srv_log.write_text(
                '[strata] slo: {"queue_wait_ms":1.0,"vision_ms":25.0,"vision_hit":3,"vision_miss":1,'
                '"vision_kv_skip":0,"quiesce_ms":0.0,"prefill_ms":20.0,"prefill_tps":500.0,'
                '"decode_ms":40.0,"decode_tps":60.0,"solo_switches":0,"d_per_r":0.75,'
                '"fallback_reason":"ro_verify_off"}\n'
                "note: evicted 1 parked entry under pressure\n"
                '{"fallback_reason":"custom_dynamic_fb"}\n',
                encoding="utf-8",
            )
            state = MockGateState(engine_log=eng_log, server_log=srv_log)
            state.trace_events.append({
                "kind": "decode_window",
                "ts_ms": int(time.time() * 1000),
                "dur_ms": 50.0,
                "tokens": 5,
                "fallback_reason": "trace_dynamic_fb",
            })
            with run_mock_server(state) as url:
                rc_ok, stdout_ok, _ = _run_cli([
                    "--url", url, "--api-key", "unit-key",
                    "--engine-log", str(eng_log),
                    "--server-log", str(srv_log),
                    "--suites", "slo_audit",
                    "--save", str(report_path),
                ])
                rc_fail, stdout_fail, _ = _run_cli([
                    "--url", url, "--api-key", "unit-key",
                    "--engine-log", str(eng_log),
                    "--server-log", str(srv_log),
                    "--suites", "slo_audit",
                    "--fail-on-fallback", "ro_verify_off",
                ])
                rc_any, stdout_any, _ = _run_cli([
                    "--url", url, "--api-key", "unit-key",
                    "--engine-log", str(eng_log),
                    "--server-log", str(srv_log),
                    "--suites", "slo_audit",
                    "--fail-on-fallback", "any",
                ])

            self.assertEqual(rc_ok, 0, stdout_ok)
            self.assertEqual(rc_fail, 2, stdout_fail)
            self.assertEqual(rc_any, 2, stdout_any)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            fb = report["fallback_reasons"]
            self.assertGreaterEqual(fb["sam_disabled"], 1)
            self.assertGreaterEqual(fb["ro_verify_off"], 1)
            self.assertGreaterEqual(fb["kv_cow_miss"], 1)
            self.assertGreaterEqual(fb["swap_throttled"], 1)
            self.assertEqual(fb["custom_dynamic_fb"], 1)
            self.assertEqual(fb["trace_dynamic_fb"], 1)
            self.assertEqual(report["slo"]["restore_count"], 1)
            self.assertEqual(report["slo"]["restore_ms_p50"], 14.2)
            self.assertEqual(report["slo"]["vision_ms_total"], 25.0)
            self.assertEqual(report["slo"]["vision_hit_total"], 3)
            self.assertEqual(report["slo"]["vision_miss_total"], 1)
            self.assertEqual(report["slo"]["draft_acc_pct"], 75.0)

    def test_13_dry_run_no_url_no_network(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dry.json"
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network must not be called")):
                rc, stdout, stderr = _run_cli([
                    "--dry-run",
                    "--suites", "all",
                    "--save", str(out_path),
                ])
            self.assertEqual(rc, 0, f"stdout={stdout}\nstderr={stderr}")
            rep = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["schema"], "agent-ux-gate.v1")
            self.assertEqual(rep["mode"], "dry_run")
            self.assertEqual(rep["overall_status"], "PASS")
            cua_plan = rep["suites"]["cua_multiturn_vision"]["plan"]
            self.assertEqual(cua_plan["image_schedule"][-1], 16)
            self.assertEqual(cua_plan["image_schedule"][-2], 16)

    def test_14_save_compare_and_diff_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_path = Path(td) / "base.json"
            good_path = Path(td) / "good.json"
            bad_path = Path(td) / "bad.json"
            base = {
                "schema": "agent-ux-gate.v1",
                "overall_status": "PASS",
                "headline": {
                    "thinking_tps_p10": 50.0,
                    "thinking_tps_p50": 60.0,
                    "answer_tps_p50": 70.0,
                    "ttft_ms_p50": 100.0,
                    "ttft_ms_p90": 150.0,
                    "itl_max_ms": 40.0,
                    "cached_tokens_hit_pct": 100.0,
                    "draft_acc_pct": 80.0,
                    "vision_ms_p50": 20.0,
                    "restore_ms_p50": 15.0,
                    "fd_delta": 0,
                    "swap_delta_mib": 0.0,
                    "all_suites_pass": True,
                },
            }
            good = json.loads(json.dumps(base))
            good["headline"]["thinking_tps_p10"] = 55.0
            good["headline"]["vision_ms_p50"] = None
            bad = json.loads(json.dumps(base))
            bad["headline"]["thinking_tps_p10"] = 40.0

            base_path.write_text(json.dumps(base), encoding="utf-8")
            good_path.write_text(json.dumps(good), encoding="utf-8")
            bad_path.write_text(json.dumps(bad), encoding="utf-8")

            rc_good, out_good, _ = _run_cli([
                "--diff-only", str(base_path), str(good_path), "--fail-on-regression",
            ])
            rc_bad, out_bad, _ = _run_cli([
                "--diff-only", str(base_path), str(bad_path), "--fail-on-regression",
            ])
            rc_bad_nofail, _out_bnf, _ = _run_cli([
                "--diff-only", str(base_path), str(bad_path),
            ])
            self.assertEqual(rc_good, 0, out_good)
            self.assertIn("IMPROVED", out_good)
            self.assertEqual(rc_bad, 2, out_bad)
            self.assertIn("REGRESSED", out_bad)
            self.assertEqual(rc_bad_nofail, 0)

            # Live --compare path
            state = MockGateState()
            with run_mock_server(state) as url:
                rc_live, out_live, _ = _run_cli([
                    "--url", url, "--api-key", "unit-key",
                    "--suites", "realistic_sampling,slo_audit",
                    "--sampling-turns", "1",
                    "--cancel-settle-s", "0.01",
                    "--compare", str(base_path),
                    "--fail-on-regression",
                ])
            self.assertIn("Agent UX Gate Diff", out_live)
            self.assertIn(rc_live, (0, 2))

    def test_15_log_truncation_rotation_optional_retry_usage_none_and_py39_compat(self) -> None:
        # Log truncation and inode rotation safety.
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "srv.log"
            log_path.write_text("line1\nline2\n" * 50, encoding="utf-8")
            cur = gate.LogTailCursor(log_path)
            mark = cur.mark()
            # Truncate shorter than offset
            log_path.write_text('[strata] slo: {"vision_ms":5.0,"vision_hit":1,"vision_miss":0}\n', encoding="utf-8")
            parsed_trunc = gate.parse_structured_logs(cur.read_text_since(mark))
            self.assertEqual(len(parsed_trunc["slo_records"]), 1)

            # Rotate (replace inode with a larger file than previous marker)
            mark2 = cur.mark()
            rotated = Path(td) / "srv.log.new"
            rotated.write_text(
                "pad " * 100 + '\n[strata] slo: {"vision_ms":9.0,"vision_hit":2,"vision_miss":0}\n',
                encoding="utf-8",
            )
            rotated.replace(log_path)
            parsed_rot = gate.parse_structured_logs(cur.read_text_since(mark2))
            self.assertEqual(len(parsed_rot["slo_records"]), 1)
            self.assertEqual(parsed_rot["slo_records"][0]["vision_ms"], 9.0)

        # HTTP 400 retry drops only rejected optional field; omitted usage returns cached_tokens=None.
        state = MockGateState()
        state.reject_optional_field = "presence_penalty"
        state.omit_usage = True
        with run_mock_server(state) as url:
            res = gate.stream_chat_completion_ux(
                url,
                state.model_id,
                [{"role": "user", "content": "hello"}],
                max_tokens=32,
                presence_penalty=0.2,
                chat_template_kwargs={"enable_thinking": True},
                api_key="unit-key",
            )
        self.assertTrue(res["warnings"])
        self.assertIn("presence_penalty", res["warnings"][0])
        self.assertIsNone(res["cached_tokens"])
        self.assertEqual(res["thinking_tps_source"], "chunk_fallback")

        # Verify thinking_tps_source usage_proportional path.
        tps_prop = gate._compute_reasoning_answer_tps(
            reasoning="a" * 30,
            content="b" * 10,
            reasoning_ts=[1.0, 1.5],
            content_ts=[1.6, 1.8],
            usage={"completion_tokens": 40},
        )
        self.assertEqual(tps_prop["thinking_tps_source"], "usage_proportional")
        self.assertIsNotNone(tps_prop["thinking_tps"])
        self.assertIsNotNone(tps_prop["answer_tps"])

        # AST Python 3.9 syntax guard (no Match/Case, no runtime X | Y outside annotations).
        for py_path in (TOOLS_DIR / "bench_agent_ux_gate.py", Path(__file__).resolve()):
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
            self.assertIn("from __future__ import annotations", src)
            for node in ast.walk(tree):
                self.assertNotIn(type(node).__name__, ("Match", "match_case"), str(py_path))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance":
                    if len(node.args) == 2:
                        self.assertFalse(
                            isinstance(node.args[1], ast.BinOp) and isinstance(node.args[1].op, ast.BitOr),
                            f"runtime X | Y in isinstance in {py_path}",
                        )

    def test_16_chunked_sse_mid_stream_cancel_and_stall_timeout(self) -> None:
        release_stall = threading.Event()
        stall_mode = {"active": False}

        class ChunkedHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _write_chunk(self, data: bytes) -> bool:
                try:
                    self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                    self.wfile.flush()
                    return True
                except OSError:
                    self.close_connection = True
                    return False

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                last_user = _extract_chat_text([payload["messages"][-1]]) if payload.get("messages") else ""

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                if "Reply with OK only." in last_user:
                    ev = (
                        "data: "
                        + json.dumps({"choices": [{"index": 0, "delta": {"content": "OK"}}]})
                        + "\n\n"
                    ).encode("utf-8")
                    self._write_chunk(ev)
                    self._write_chunk(b"data: [DONE]\n\n")
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                    return

                for i in range(10):
                    raw_ev = (
                        "data: "
                        + json.dumps({"choices": [{"index": 0, "delta": {"content": f"piece-{i} "}}]})
                        + "\n\n"
                    ).encode("utf-8")
                    mid = len(raw_ev) // 2
                    if not self._write_chunk(raw_ev[:mid]):
                        return
                    if not self._write_chunk(raw_ev[mid:]):
                        return
                    if stall_mode["active"] and i == 0:
                        release_stall.wait(timeout=5.0)
                        return
                    time.sleep(0.01)
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ChunkedHandler)
        host, port = srv.server_address
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://{host}:{port}"
            res = gate.run_mid_stream_cancel(
                url,
                "mock-chunked-model",
                cancel_after_chunks=3,
                cancel_after_s=5.0,
                cancel_settle_s=0.01,
                timeout_s=300.0,
            )
            self.assertTrue(res["passed"], res)
            self.assertEqual(res["chunks_read"], 3)
            self.assertTrue(res["aborted"])
            self.assertTrue(res["probe"]["non_empty"])

            # Verify cancel_after_s bounds socket timeout instead of hanging for 300s.
            stall_mode["active"] = True
            t0 = time.monotonic()
            res_stall = gate.run_mid_stream_cancel(
                url,
                "mock-chunked-model",
                cancel_after_chunks=3,
                cancel_after_s=1.0,
                cancel_settle_s=0.01,
                timeout_s=300.0,
            )
            elapsed = time.monotonic() - t0
            self.assertFalse(res_stall["passed"], res_stall)
            self.assertLess(elapsed, 2.5)
            self.assertIn("socket error", res_stall["error"] or "")
        finally:
            release_stall.set()
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)

    def test_17_slo_audit_serve_line_low_draft_offers_marks_sam_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng_log = Path(td) / "engine.log"
            eng_log.write_text(
                "strata serve: prompt 128 tokens = 64 reused + 64 read in 20 ms (3200.0 tok/s), "
                "200 generated in 4000 ms (50.0 tok/s), drafts accepted 4 of 12\n",
                encoding="utf-8",
            )
            eng_cur = gate.LogTailCursor(eng_log)
            audit = gate.run_suite_slo_audit(
                suite_results={},
                engine_cursor=eng_cur,
                server_cursor=None,
                trace_events=[],
                fail_on_fallback="sam_disabled",
                scan_from_zero=True,
            )
            self.assertEqual(audit["status"], "FAIL")
            self.assertEqual(audit["fallback_reasons"]["sam_disabled"], 1)
            self.assertTrue(
                any(ev.get("source") == "engine_serve_line" and ev.get("key") == "sam_disabled"
                    for ev in audit["fallback_events"])
            )

            # Short healthy replies (<32 generated tokens) must not falsely flag sam_disabled.
            eng_log.write_text(
                "strata serve: prompt 128 tokens = 64 reused + 64 read in 20 ms (3200.0 tok/s), "
                "9 generated in 48 ms (186.2 tok/s), drafts accepted 6 of 9\n"
                "strata serve: prompt 128 tokens = 64 reused + 64 read in 20 ms (3200.0 tok/s), "
                "13 generated in 69 ms (188.6 tok/s), drafts accepted 7 of 8\n",
                encoding="utf-8",
            )
            eng_cur_short = gate.LogTailCursor(eng_log)
            audit_short = gate.run_suite_slo_audit(
                suite_results={},
                engine_cursor=eng_cur_short,
                server_cursor=None,
                trace_events=[],
                fail_on_fallback="sam_disabled",
                scan_from_zero=True,
            )
            self.assertEqual(audit_short["status"], "PASS")
            self.assertEqual(audit_short["fallback_reasons"]["sam_disabled"], 0)

            # Should not double-count if raw line already explicitly mentions sam_disabled.
            eng_log.write_text(
                "strata serve: prompt 128 tokens = 64 reused + 64 read in 20 ms (3200.0 tok/s), "
                "200 generated in 4000 ms (50.0 tok/s), drafts accepted 4 of 12 [sam_disabled]\n",
                encoding="utf-8",
            )
            eng_cur2 = gate.LogTailCursor(eng_log)
            audit2 = gate.run_suite_slo_audit(
                suite_results={},
                engine_cursor=eng_cur2,
                server_cursor=None,
                trace_events=[],
                fail_on_fallback="sam_disabled",
                scan_from_zero=True,
            )
            self.assertEqual(audit2["fallback_reasons"]["sam_disabled"], 1)

            # validate_responses_sse stays strict on response.incomplete by default.
            inc_events = [
                ("response.created", json.dumps({"type": "response.created", "sequence_number": 0, "response": {"id": "r1"}}), False),
                ("response.incomplete", json.dumps({"type": "response.incomplete", "sequence_number": 1, "response": {"id": "r1"}}), False),
            ]
            self.assertFalse(gate.validate_responses_sse(inc_events)["valid"])
            self.assertTrue(gate.validate_responses_sse(inc_events, allow_incomplete=True)["valid"])

    def test_18_win32_handle_count_rss_and_sample_resources(self) -> None:
        fake_handle = 0x00000123456789AB  # 64-bit handle (> 32-bit range)

        # Invalid or out-of-DWORD-range PIDs return None cleanly on win32 without calling OpenProcess or subprocess.
        def fake_open_must_not_run(*_args: Any) -> int:
            raise AssertionError("OpenProcess must not be called for invalid/out-of-range PID")

        fake_k32_guard = types.SimpleNamespace(OpenProcess=fake_open_must_not_run)
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", types.SimpleNamespace(kernel32=fake_k32_guard), create=True),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not spawn subprocess")),
        ):
            for bad_pid in (None, 0, -5, 0x1_0000_0000):
                self.assertIsNone(gate.count_open_fds(bad_pid))
                self.assertIsNone(gate.get_process_rss_mib(bad_pid))

        # 1) count_open_fds on win32: success + CloseHandle called + argtypes/restype checked
        closed_handles: list[int] = []
        opened_calls: list[tuple[int, int, int]] = []

        def fake_open_ok(access: int, inherit: int, pid: int) -> int:
            opened_calls.append((access, inherit, pid))
            return fake_handle

        def fake_close(handle: int) -> int:
            closed_handles.append(handle)
            return 1

        def fake_get_handles_ok(handle: int, count_ref: Any) -> int:
            self.assertEqual(handle, fake_handle)
            count_ref._obj.value = 317
            return 1

        fake_k32_ok = types.SimpleNamespace(
            OpenProcess=fake_open_ok,
            CloseHandle=fake_close,
            GetProcessHandleCount=fake_get_handles_ok,
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", types.SimpleNamespace(kernel32=fake_k32_ok), create=True),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not call lsof")),
        ):
            self.assertEqual(gate.count_open_fds(4321), 317)
        self.assertEqual(opened_calls, [(0x1000, 0, 4321)])
        self.assertEqual(closed_handles, [fake_handle])
        self.assertEqual(fake_open_ok.argtypes, [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32])
        self.assertEqual(fake_open_ok.restype, ctypes.c_void_p)
        self.assertEqual(fake_close.argtypes, [ctypes.c_void_p])
        self.assertEqual(fake_close.restype, ctypes.c_int)
        self.assertEqual(fake_get_handles_ok.argtypes, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)])
        self.assertEqual(fake_get_handles_ok.restype, ctypes.c_int)

        # 2) count_open_fds on win32: OpenProcess failure -> None, no CloseHandle, no lsof
        closed_open_fail: list[int] = []

        def fake_open_fail(access: int, inherit: int, pid: int) -> int:
            return 0

        def fake_close_unused(handle: int) -> int:
            closed_open_fail.append(handle)
            return 1

        fake_k32_open_fail = types.SimpleNamespace(
            OpenProcess=fake_open_fail,
            CloseHandle=fake_close_unused,
            GetProcessHandleCount=fake_get_handles_ok,
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", types.SimpleNamespace(kernel32=fake_k32_open_fail), create=True),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not call lsof")),
        ):
            self.assertIsNone(gate.count_open_fds(4321))
        self.assertEqual(closed_open_fail, [])

        # 3) count_open_fds on win32: GetProcessHandleCount failure -> None, CloseHandle STILL called
        closed_hc_fail: list[int] = []

        def fake_close_hc_fail(handle: int) -> int:
            closed_hc_fail.append(handle)
            return 1

        def fake_get_handles_fail(handle: int, count_ref: Any) -> int:
            return 0

        fake_k32_hc_fail = types.SimpleNamespace(
            OpenProcess=fake_open_ok,
            CloseHandle=fake_close_hc_fail,
            GetProcessHandleCount=fake_get_handles_fail,
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", types.SimpleNamespace(kernel32=fake_k32_hc_fail), create=True),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not call lsof")),
        ):
            self.assertIsNone(gate.count_open_fds(4321))
        self.assertEqual(closed_hc_fail, [fake_handle])

        # 4) get_process_rss_mib on win32: K32GetProcessMemoryInfo success (>4 GiB) + CloseHandle + argtypes/restype
        closed_rss_ok: list[int] = []

        def fake_close_rss_ok(handle: int) -> int:
            closed_rss_ok.append(handle)
            return 1

        def fake_mem_info_ok(handle: int, pmc_ref: Any, cb: int) -> int:
            self.assertEqual(handle, fake_handle)
            pmc = pmc_ref._obj
            self.assertEqual(cb, ctypes.sizeof(gate._Win32ProcessMemoryCounters))
            self.assertEqual(pmc.cb, cb)
            # 5120.5 MiB -> tests >4 GiB 64-bit c_size_t
            pmc.WorkingSetSize = int(5120.5 * 1024 * 1024)
            return 1

        fake_k32_rss_ok = types.SimpleNamespace(
            OpenProcess=fake_open_ok,
            CloseHandle=fake_close_rss_ok,
            K32GetProcessMemoryInfo=fake_mem_info_ok,
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", types.SimpleNamespace(kernel32=fake_k32_rss_ok), create=True),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not call ps")),
        ):
            self.assertEqual(gate.get_process_rss_mib(9001), 5120.5)
        self.assertEqual(closed_rss_ok, [fake_handle])
        self.assertEqual(
            fake_mem_info_ok.argtypes,
            [ctypes.c_void_p, ctypes.POINTER(gate._Win32ProcessMemoryCounters), ctypes.c_uint32],
        )
        self.assertEqual(fake_mem_info_ok.restype, ctypes.c_int)

        # 5) get_process_rss_mib on win32: psapi.GetProcessMemoryInfo fallback + failure closes handle without calling ps
        closed_rss_psapi: list[int] = []

        def fake_close_psapi(handle: int) -> int:
            closed_rss_psapi.append(handle)
            return 1

        def fake_psapi_mem_ok(handle: int, pmc_ref: Any, cb: int) -> int:
            pmc_ref._obj.WorkingSetSize = 256 * 1024 * 1024 + 524288  # 256.5 MiB
            return 1

        fake_windll_psapi = types.SimpleNamespace(
            kernel32=types.SimpleNamespace(OpenProcess=fake_open_ok, CloseHandle=fake_close_psapi),
            psapi=types.SimpleNamespace(GetProcessMemoryInfo=fake_psapi_mem_ok),
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", fake_windll_psapi, create=True),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not call ps")),
        ):
            self.assertEqual(gate.get_process_rss_mib(9001), 256.5)
        self.assertEqual(closed_rss_psapi, [fake_handle])

        closed_rss_fail: list[int] = []

        def fake_close_rss_fail(handle: int) -> int:
            closed_rss_fail.append(handle)
            return 1

        def fake_mem_info_fail(handle: int, pmc_ref: Any, cb: int) -> int:
            return 0

        fake_k32_rss_fail = types.SimpleNamespace(
            OpenProcess=fake_open_ok,
            CloseHandle=fake_close_rss_fail,
            K32GetProcessMemoryInfo=fake_mem_info_fail,
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", types.SimpleNamespace(kernel32=fake_k32_rss_fail), create=True),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not call ps")),
        ):
            self.assertIsNone(gate.get_process_rss_mib(9001))
        self.assertEqual(closed_rss_fail, [fake_handle])

        # Missing windll returns None for both without calling lsof or ps.
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", None, create=True),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not spawn subprocess")),
        ):
            self.assertIsNone(gate.count_open_fds(4321))
            self.assertIsNone(gate.get_process_rss_mib(4321))

        # 6) sample_resources integrates Win32 handles, RSS, and pagefile swap telemetry cleanly.
        def fake_get_sys_info(info_ref: Any) -> None:
            info_ref._obj.dwPageSize = 4096

        def fake_enum_pf(cb: Any, ctx: Any) -> int:
            pf_cls = gate.get_swap_used_mib.__globals__["_Win32EnumPageFileInfo"]
            pf = pf_cls(cb=ctypes.sizeof(pf_cls), TotalSize=131072, TotalInUse=32768, PeakUsage=65536)
            cb(ctx, ctypes.pointer(pf), "C:\\pagefile.sys")
            return 1

        def fake_winfunctype(*_sig: Any) -> Any:
            return lambda fn: fn

        combined_windll = types.SimpleNamespace(
            kernel32=types.SimpleNamespace(
                OpenProcess=fake_open_ok,
                CloseHandle=fake_close_rss_ok,
                GetProcessHandleCount=fake_get_handles_ok,
                K32GetProcessMemoryInfo=fake_mem_info_ok,
                GetSystemInfo=fake_get_sys_info,
                K32EnumPageFilesW=fake_enum_pf,
            )
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(gate.ctypes, "windll", combined_windll, create=True),
            mock.patch.object(gate.ctypes, "WINFUNCTYPE", fake_winfunctype, create=True),
            mock.patch.object(gate, "get_vram_used_mib", return_value=3072.0),
            mock.patch.object(gate.subprocess, "check_output", side_effect=AssertionError("must not call lsof/ps/sysctl")),
        ):
            sample = gate.sample_resources(4321, 0, "win32_before")
        self.assertEqual(sample["label"], "win32_before")
        self.assertEqual(sample["open_fds"], 317)
        self.assertEqual(sample["rss_mib"], 5120.5)
        self.assertEqual(sample["swap_used_mib"], 128.0)
        self.assertEqual(sample["vram_used_mib"], 3072.0)

    def test_19_parse_suites_arg_and_opt_in_concurrent_soak(self) -> None:
        self.assertEqual(
            gate.ALL_SUITES,
            (
                "realistic_sampling",
                "multiroom_soak",
                "cua_multiturn_vision",
                "protocol_anthropic",
                "protocol_responses",
                "slo_audit",
            ),
        )
        self.assertEqual(gate.OPTIONAL_SUITES, ("concurrent_agent_soak",))
        self.assertEqual(gate.VALID_SUITES, gate.ALL_SUITES + gate.OPTIONAL_SUITES)

        # "all" remains byte-identical to ALL_SUITES.
        self.assertEqual(gate.parse_suites_arg("all"), list(gate.ALL_SUITES))
        self.assertEqual(gate.parse_suites_arg(" ALL "), list(gate.ALL_SUITES))

        # Opt-in standalone and combined with "all", keeping slo_audit last and deduplicated.
        self.assertEqual(gate.parse_suites_arg("concurrent_agent_soak"), ["concurrent_agent_soak"])
        combined = gate.parse_suites_arg("all,concurrent_agent_soak")
        self.assertEqual(
            combined,
            [
                "realistic_sampling",
                "multiroom_soak",
                "cua_multiturn_vision",
                "protocol_anthropic",
                "protocol_responses",
                "concurrent_agent_soak",
                "slo_audit",
            ],
        )
        self.assertEqual(
            gate.parse_suites_arg("slo_audit,concurrent_agent_soak,concurrent_agent_soak"),
            ["concurrent_agent_soak", "slo_audit"],
        )

        # Unknown suite raises ValueError listing valid suites including opt-in.
        with self.assertRaises(ValueError) as ctx:
            gate.parse_suites_arg("no_such_suite")
        self.assertIn("concurrent_agent_soak", str(ctx.exception))

        # CLI bounds checks reject invalid concurrent_agent_soak args.
        for bad_args in (
            ["--dry-run", "--suites", "concurrent_agent_soak", "--concurrent-rooms", "1"],
            ["--dry-run", "--suites", "concurrent_agent_soak", "--concurrent-max-tokens", "8"],
            ["--dry-run", "--suites", "concurrent_agent_soak", "--concurrent-cold-intruders", "-1"],
            ["--dry-run", "--suites", "concurrent_agent_soak", "--concurrent-cancel-probes", "-1"],
            ["--dry-run", "--suites", "concurrent_agent_soak", "--concurrent-max-itl-p95-ms", "0"],
        ):
            rc, _out, err = _run_cli(bad_args)
            self.assertNotEqual(rc, 0, f"expected non-zero exit for {bad_args}, err={err}")

    def test_20_dry_run_concurrent_agent_soak_and_additive_slo_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_single = Path(td) / "dry_conc.json"
            out_combo = Path(td) / "dry_combo.json"
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network must not be called")):
                rc1, stdout1, stderr1 = _run_cli([
                    "--dry-run",
                    "--suites", "concurrent_agent_soak",
                    "--concurrent-prefix-tokens", "4096",
                    "--concurrent-rooms", "4",
                    "--concurrent-max-tokens", "64",
                    "--concurrent-think-budget", "128",
                    "--concurrent-cold-intruders", "2",
                    "--concurrent-cancel-probes", "1",
                    "--concurrent-max-itl-p95-ms", "250.0",
                    "--save", str(out_single),
                ])
                rc2, stdout2, stderr2 = _run_cli([
                    "--dry-run",
                    "--suites", "all,concurrent_agent_soak",
                    "--cua-image-size", "16",
                    "--save", str(out_combo),
                ])

            self.assertEqual(rc1, 0, f"stdout={stdout1}\nstderr={stderr1}")
            self.assertEqual(rc2, 0, f"stdout={stdout2}\nstderr={stderr2}")

            rep1 = json.loads(out_single.read_text(encoding="utf-8"))
            self.assertEqual(rep1["overall_status"], "PASS")
            self.assertEqual(rep1["suites_requested"], ["concurrent_agent_soak"])
            plan1 = rep1["suites"]["concurrent_agent_soak"]["plan"]
            self.assertEqual(plan1["concurrent_prefix_tokens"], 4096)
            self.assertEqual(plan1["concurrent_rooms"], 4)
            self.assertEqual(plan1["concurrent_max_tokens"], 64)
            self.assertEqual(plan1["concurrent_think_budget"], 128)
            self.assertEqual(plan1["concurrent_cold_intruders"], 2)
            self.assertEqual(plan1["concurrent_cancel_probes"], 1)
            self.assertEqual(plan1["concurrent_max_itl_p95_ms"], 250.0)
            self.assertEqual(plan1["waves"], ["seed", "burst", "mixed_collision", "warm_resume"])
            for k in ("ttft_ms_p95", "itl_p50_ms", "itl_p95_ms"):
                self.assertIn(k, rep1["slo"])

            rep2 = json.loads(out_combo.read_text(encoding="utf-8"))
            self.assertEqual(rep2["overall_status"], "PASS")
            self.assertEqual(rep2["suites_requested"][-1], "slo_audit")
            self.assertIn("concurrent_agent_soak", rep2["suites"])
            self.assertIn("plan", rep2["suites"]["concurrent_agent_soak"])
            for k in ("ttft_ms_p95", "itl_p50_ms", "itl_p95_ms"):
                self.assertIn(k, rep2["slo"])

    def test_21_concurrent_agent_soak_end_to_end_and_slo_rollup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng_log = Path(td) / "engine.log"
            eng_log.write_text("", encoding="utf-8")
            report_path = Path(td) / "conc_report.json"
            state = MockGateState(engine_log=eng_log)

            with (
                mock.patch.object(gate, "count_open_fds", return_value=32),
                mock.patch.object(gate, "get_process_rss_mib", return_value=640.0),
                mock.patch.object(gate, "get_swap_used_mib", return_value=64.0),
                mock.patch.object(gate, "get_vram_used_mib", return_value=8192.0),
                run_mock_server(state) as url,
            ):
                rc, stdout, stderr = _run_cli([
                    "--url", url,
                    "--api-key", "unit-key",
                    "--engine-log", str(eng_log),
                    "--server-pid", str(os.getpid()),
                    "--suites", "concurrent_agent_soak,slo_audit",
                    "--concurrent-prefix-tokens", "256",
                    "--concurrent-rooms", "4",
                    "--concurrent-max-tokens", "32",
                    "--concurrent-think-budget", "64",
                    "--concurrent-cold-intruders", "1",
                    "--concurrent-cancel-probes", "1",
                    "--cancel-settle-s", "0.01",
                    "--save", str(report_path),
                ])

            self.assertEqual(rc, 0, f"stdout={stdout}\nstderr={stderr}")
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["overall_status"], "PASS")
            self.assertEqual(rep["failed_suites"], [])
            conc = rep["suites"]["concurrent_agent_soak"]
            self.assertEqual(conc["status"], "PASS")
            self.assertEqual(rep["suites"]["slo_audit"]["status"], "PASS")

            # Compactness: internal _-prefixed keys stripped from saved report.
            self.assertFalse([k for k in conc if k.startswith("_")])

            # All 3 waves populated + seed.
            waves = conc["waves"]
            self.assertTrue(waves["seed"]["ok"])
            for wname in ("burst", "mixed_collision", "warm_resume"):
                w = waves[wname]
                self.assertEqual(w["ok_count"], w["total"], wname)
                self.assertGreater(w["total"], 0, wname)
                self.assertGreater(w["agg_decode_tps"], 0.0, wname)
                for mkey in (
                    "ttft_p50_ms",
                    "ttft_p95_ms",
                    "ttft_max_ms",
                    "itl_p50_ms",
                    "itl_p95_ms",
                    "itl_max_ms",
                ):
                    self.assertIsNotNone(w[mkey], f"{wname}.{mkey}")
                self.assertEqual(w["cache_hit_pct"], 100.0, wname)

            # Wave 2 sub-workloads passed.
            w2 = waves["mixed_collision"]
            self.assertTrue(w2["cold_intruders"]["passed"])
            self.assertEqual(w2["cold_intruders"]["ok_count"], 1)
            self.assertTrue(w2["side_titles"]["passed"])
            self.assertEqual(w2["side_titles"]["ok_count"], 2)
            self.assertTrue(w2["cancel_retries"]["passed"])
            self.assertEqual(w2["cancel_retries"]["ok_count"], 1)
            self.assertTrue(w2["cancel_retries"]["results"][0]["probe"]["non_empty"])

            # Suite-level metrics & returning cache retention.
            self.assertGreater(conc["agg_decode_tps"], 0.0)
            for mkey in ("ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms", "itl_p95_ms", "itl_max_ms"):
                self.assertIsNotNone(conc[mkey], mkey)
            self.assertEqual(conc["returning_visits"], 4)
            self.assertEqual(conc["returning_cache_hits"], 4)

            # Top-level resources pulled from concurrent_agent_soak when multiroom_soak absent.
            self.assertEqual([s["label"] for s in rep["resources"]["samples"]], ["before", "mid", "after"])
            self.assertEqual(rep["resources"]["fd_delta"], 0)

            # SLO rollup includes new tail-latency percentiles and cache hit pct.
            slo = rep["slo"]
            self.assertIsNotNone(slo["ttft_ms_p95"])
            self.assertIsNotNone(slo["itl_p50_ms"])
            self.assertIsNotNone(slo["itl_p95_ms"])
            self.assertEqual(slo["cached_tokens_hit_pct"], 100.0)

            # Verify reasoning_budget_tokens was passed on room turns and omitted on seed/side titles.
            chat_bodies = [r["body"] for r in state.requests if r["path"] == "/v1/chat/completions"]
            room_bodies = [
                b for b in chat_bodies
                if "Concurrent room " in _extract_chat_text([b["messages"][-1]])
            ]
            seed_bodies = [
                b for b in chat_bodies
                if _extract_chat_text([b["messages"][-1]]).startswith("Seed warmup:")
            ]
            self.assertGreaterEqual(len(room_bodies), 12)
            self.assertTrue(all(b.get("reasoning_budget_tokens") == 64 for b in room_bodies))
            self.assertEqual(len(seed_bodies), 1)
            self.assertNotIn("reasoning_budget_tokens", seed_bodies[0])

    def test_22_concurrent_agent_soak_negative_and_zero_probe_edge_cases(self) -> None:
        # (a) Exceeding --concurrent-max-itl-p95-ms fails cleanly with exit 2.
        state_itl = MockGateState()
        state_itl.concurrent_content_delay_s = 0.025
        with run_mock_server(state_itl) as url:
            rc_itl, out_itl, _ = _run_cli([
                "--url", url,
                "--api-key", "unit-key",
                "--suites", "concurrent_agent_soak",
                "--concurrent-prefix-tokens", "256",
                "--concurrent-rooms", "2",
                "--concurrent-max-tokens", "32",
                "--concurrent-cold-intruders", "0",
                "--concurrent-cancel-probes", "0",
                "--concurrent-max-itl-p95-ms", "10.0",
            ])
        self.assertEqual(rc_itl, 2, out_itl)
        self.assertIn("itl_p95_ms=", out_itl)
        self.assertIn("--concurrent-max-itl-p95-ms", out_itl)

        # (b) Post-cancel retry HTTP 500 fails cleanly with exit 2.
        state_retry = MockGateState()
        state_retry.concurrent_fail_cancel_retry = True
        with tempfile.TemporaryDirectory() as td:
            rep_retry_path = Path(td) / "retry_fail.json"
            with run_mock_server(state_retry) as url:
                rc_retry, out_retry, _ = _run_cli([
                    "--url", url,
                    "--api-key", "unit-key",
                    "--suites", "concurrent_agent_soak",
                    "--concurrent-prefix-tokens", "256",
                    "--concurrent-rooms", "2",
                    "--concurrent-max-tokens", "32",
                    "--concurrent-cold-intruders", "0",
                    "--concurrent-cancel-probes", "1",
                    "--cancel-settle-s", "0.01",
                    "--save", str(rep_retry_path),
                ])
            self.assertEqual(rc_retry, 2, out_retry)
            self.assertIn("cancel probe", out_retry)
            rep_retry = json.loads(rep_retry_path.read_text(encoding="utf-8"))
            self.assertEqual(rep_retry["overall_status"], "FAIL")
            self.assertFalse(rep_retry["suites"]["concurrent_agent_soak"]["waves"]["mixed_collision"]["cancel_retries"]["passed"])

        # (c) cold_intruders=0 & cancel_probes=0 edge case passes cleanly.
        state_zero = MockGateState()
        with tempfile.TemporaryDirectory() as td:
            rep_zero_path = Path(td) / "zero_probes.json"
            with run_mock_server(state_zero) as url:
                rc_zero, out_zero, _ = _run_cli([
                    "--url", url,
                    "--api-key", "unit-key",
                    "--suites", "concurrent_agent_soak",
                    "--concurrent-prefix-tokens", "256",
                    "--concurrent-rooms", "2",
                    "--concurrent-max-tokens", "32",
                    "--concurrent-cold-intruders", "0",
                    "--concurrent-cancel-probes", "0",
                    "--save", str(rep_zero_path),
                ])
            self.assertEqual(rc_zero, 0, out_zero)
            rep_zero = json.loads(rep_zero_path.read_text(encoding="utf-8"))
            self.assertEqual(rep_zero["overall_status"], "PASS")
            w2_zero = rep_zero["suites"]["concurrent_agent_soak"]["waves"]["mixed_collision"]
            self.assertEqual(w2_zero["cold_intruders"]["total"], 0)
            self.assertTrue(w2_zero["cold_intruders"]["passed"])
            self.assertEqual(w2_zero["cancel_retries"]["total"], 0)
            self.assertTrue(w2_zero["cancel_retries"]["passed"])

        # (d) Seed failure returns FAIL cleanly without crashing.
        state_seed = MockGateState()
        state_seed.concurrent_fail_seed = True
        with tempfile.TemporaryDirectory() as td:
            rep_seed_path = Path(td) / "seed_fail.json"
            with run_mock_server(state_seed) as url:
                rc_seed, out_seed, _ = _run_cli([
                    "--url", url,
                    "--api-key", "unit-key",
                    "--suites", "concurrent_agent_soak",
                    "--concurrent-prefix-tokens", "256",
                    "--concurrent-rooms", "2",
                    "--concurrent-max-tokens", "32",
                    "--save", str(rep_seed_path),
                ])
            self.assertEqual(rc_seed, 2, out_seed)
            self.assertIn("seed warmup failed", out_seed)
            rep_seed = json.loads(rep_seed_path.read_text(encoding="utf-8"))
            self.assertEqual(rep_seed["overall_status"], "FAIL")
            self.assertFalse(rep_seed["suites"]["concurrent_agent_soak"]["waves"]["seed"]["ok"])


if __name__ == "__main__":
    unittest.main()
