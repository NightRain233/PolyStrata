"""Moved out of serve/server.py (file split): SSE stream adapters and HTTP request handler. `serve.server` imports
these names back, so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import contextlib
import errno
import ipaddress
import json
from json.encoder import encode_basestring as _encode_basestring
import re
import socket as _socket_mod
import ssl as _ssl_mod
import threading
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from serve.server_parts.base import _srv
from serve.server_parts.monitor_json import MONITOR_CHARS, dump_bounded
from serve.server_parts import duplex_session as _duplex_session, duplex_ws as _duplex_ws

_CLIENT_WATCH_INTERVAL_S = 0.2
_CLIENT_DISCONNECT_ERRNOS = frozenset({
    errno.ECONNRESET,
    errno.EPIPE,
    errno.ECONNABORTED,
    errno.ENOTCONN,
    errno.ESHUTDOWN,
    errno.ETIMEDOUT,
    getattr(errno, "ENETRESET", 102),
    # Explicit Winsock error codes for cross-platform safety on Windows.
    10052,  # WSAENETRESET
    10053,  # WSAECONNABORTED
    10054,  # WSAECONNRESET
    10057,  # WSAENOTCONN
    10058,  # WSAESHUTDOWN
    10060,  # WSAETIMEDOUT
})
_CLIENT_LOCAL_CLOSE_ERRNOS = frozenset({
    errno.EBADF,
    10038,  # WSAENOTSOCK
})
_CLIENT_WOULDBLOCK_ERRNOS = frozenset({
    errno.EAGAIN,
    getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
    10035,  # WSAEWOULDBLOCK
})

_SSE_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode


def _encode_openai_sse_chunk(c, state: list, fast_ext=None) -> bytes:
    """Byte-exact fast SSE framing for hot OpenAI chat.completion.chunk deltas (content, reasoning, tool_args).

    Uses zero-allocation key-order unpacking, caches header prefixes across tokens (including when
    `stream_options.include_usage=True`), and uses C-level `encode_basestring` / `_fast_stream` with exact
    fallback to `_SSE_JSON_ENCODE`.
    """
    if type(c) is dict and len(c) == 5:
        k0, k1, k2, k3, k4 = c
        if k0 == "id" and k1 == "object" and k2 == "created" and k3 == "model" and k4 == "choices":
            choices = c["choices"]
            if type(choices) is list and len(choices) == 1:
                ch = choices[0]
                if type(ch) is dict and len(ch) == 3:
                    c0, c1, c2 = ch
                    if (
                        c0 == "index" and c1 == "delta" and c2 == "finish_reason"
                        and type(ch["index"]) is int and ch["index"] == 0
                        and ch["finish_reason"] is None
                    ):
                        delta = ch["delta"]
                        if type(delta) is dict and len(delta) == 1:
                            cid, obj, created, model = c["id"], c["object"], c["created"], c["model"]
                            if type(cid) is str and type(obj) is str and type(created) is int and type(model) is str:
                                if "content" in delta:
                                    dval = delta["content"]
                                    if type(dval) is str:
                                        if not (state and cid == state[0] and obj == state[1] and created == state[2] and model == state[3]):
                                            meta_s = (
                                                'data: {"id": ' + _encode_basestring(cid)
                                                + ', "object": ' + _encode_basestring(obj)
                                                + ', "created": ' + str(created)
                                                + ', "model": ' + _encode_basestring(model)
                                                + ', "choices": [{"index": 0, "delta": {'
                                            )
                                            meta_b = meta_s.encode()
                                            state[:] = [
                                                cid, obj, created, model,
                                                meta_s + '"content": ',
                                                meta_s + '"reasoning_content": ',
                                                meta_s + '"tool_calls": [{"index": ',
                                                meta_b + b'"content": ',
                                                meta_b + b'"reasoning_content": ',
                                                b'}, "finish_reason": null}]}\n\n',
                                            ]
                                        if fast_ext is not None:
                                            frame = fast_ext.sse_delta_frame(state[7], dval, state[9])
                                            if frame is not None:
                                                return frame
                                        return f'{state[4]}{_encode_basestring(dval)}}}, "finish_reason": null}}]}}\n\n'.encode()
                                elif "reasoning_content" in delta:
                                    dval = delta["reasoning_content"]
                                    if type(dval) is str:
                                        if not (state and cid == state[0] and obj == state[1] and created == state[2] and model == state[3]):
                                            meta_s = (
                                                'data: {"id": ' + _encode_basestring(cid)
                                                + ', "object": ' + _encode_basestring(obj)
                                                + ', "created": ' + str(created)
                                                + ', "model": ' + _encode_basestring(model)
                                                + ', "choices": [{"index": 0, "delta": {'
                                            )
                                            meta_b = meta_s.encode()
                                            state[:] = [
                                                cid, obj, created, model,
                                                meta_s + '"content": ',
                                                meta_s + '"reasoning_content": ',
                                                meta_s + '"tool_calls": [{"index": ',
                                                meta_b + b'"content": ',
                                                meta_b + b'"reasoning_content": ',
                                                b'}, "finish_reason": null}]}\n\n',
                                            ]
                                        if fast_ext is not None:
                                            frame = fast_ext.sse_delta_frame(state[8], dval, state[9])
                                            if frame is not None:
                                                return frame
                                        return f'{state[5]}{_encode_basestring(dval)}}}, "finish_reason": null}}]}}\n\n'.encode()
                                elif "tool_calls" in delta:
                                    dval = delta["tool_calls"]
                                    if type(dval) is list and len(dval) == 1:
                                        tc = dval[0]
                                        if type(tc) is dict and len(tc) == 2:
                                            t0, t1 = tc
                                            if t0 == "index" and t1 == "function" and type(tc["index"]) is int:
                                                fn = tc["function"]
                                                if type(fn) is dict and len(fn) == 1 and "arguments" in fn:
                                                    args = fn["arguments"]
                                                    if type(args) is str:
                                                        if not (state and cid == state[0] and obj == state[1] and created == state[2] and model == state[3]):
                                                            meta_s = (
                                                                'data: {"id": ' + _encode_basestring(cid)
                                                                + ', "object": ' + _encode_basestring(obj)
                                                                + ', "created": ' + str(created)
                                                                + ', "model": ' + _encode_basestring(model)
                                                                + ', "choices": [{"index": 0, "delta": {'
                                                            )
                                                            meta_b = meta_s.encode()
                                                            state[:] = [
                                                                cid, obj, created, model,
                                                                meta_s + '"content": ',
                                                                meta_s + '"reasoning_content": ',
                                                                meta_s + '"tool_calls": [{"index": ',
                                                                meta_b + b'"content": ',
                                                                meta_b + b'"reasoning_content": ',
                                                                b'}, "finish_reason": null}]}\n\n',
                                                            ]
                                                        return (
                                                            f'{state[6]}{tc["index"]}, "function": {{"arguments": '
                                                            f'{_encode_basestring(args)}}}}}]}}'
                                                            ', "finish_reason": null}]}\n\n'
                                                        ).encode()
    return b"data: " + _SSE_JSON_ENCODE(c).encode() + b"\n\n"


def _encode_anthropic_sse_event(name: str, e, state: list) -> bytes:
    """Byte-exact fast SSE framing for Anthropic `content_block_delta` text/thinking/input_json chunks."""
    if name == "content_block_delta" and type(e) is dict and len(e) == 3:
        k0, k1, k2 = e
        if k0 == "type" and k1 == "index" and k2 == "delta" and e["type"] == "content_block_delta":
            idx = e["index"]
            delta = e["delta"]
            if type(idx) is int and type(delta) is dict and len(delta) == 2:
                d0, d1 = delta
                if d0 == "type":
                    dt = delta["type"]
                    if (
                        (dt == "text_delta" and d1 == "text")
                        or (dt == "thinking_delta" and d1 == "thinking")
                        or (dt == "input_json_delta" and d1 == "partial_json")
                    ):
                        val = delta[d1]
                        if type(val) is str:
                            if not (state and state[0] == idx and state[1] == dt):
                                state[:] = [
                                    idx, dt,
                                    f'event: content_block_delta\ndata: {{"type": "content_block_delta", "index": {idx}, '
                                    f'"delta": {{"type": "{dt}", "{d1}": ',
                                ]
                            return f"{state[2]}{_encode_basestring(val)}}}}}\n\n".encode()
    return f"event: {name}\ndata: {_SSE_JSON_ENCODE(e)}\n\n".encode()


def _encode_responses_sse_event(e, state: list) -> bytes:
    """Byte-exact fast SSE framing for OpenAI Responses API delta events."""
    if type(e) is dict:
        et = e.get("type")
        n = len(e)
        if et == "response.output_text.delta" and n == 7:
            k0, k1, k2, k3, k4, k5, k6 = e
            if (
                k0 == "type" and k1 == "sequence_number" and k2 == "item_id"
                and k3 == "output_index" and k4 == "content_index" and k5 == "delta" and k6 == "logprobs"
            ):
                seq, item_id, oi, ci, delta, lp = (
                    e["sequence_number"], e["item_id"], e["output_index"], e["content_index"], e["delta"], e["logprobs"],
                )
                if (
                    type(seq) is int and type(item_id) is str and type(oi) is int
                    and type(ci) is int and type(delta) is str and type(lp) is list and not lp
                ):
                    if not (state and state[0] == et and state[1] == item_id and state[2] == oi and state[3] == ci):
                        state[:] = [
                            et, item_id, oi, ci,
                            'event: response.output_text.delta\ndata: {"type": "response.output_text.delta", "sequence_number": ',
                            f', "item_id": {_encode_basestring(item_id)}, "output_index": {oi}, "content_index": {ci}, "delta": ',
                            ', "logprobs": []}\n\n',
                        ]
                    return f"{state[4]}{seq}{state[5]}{_encode_basestring(delta)}{state[6]}".encode()
        elif et == "response.reasoning_text.delta" and n == 6:
            k0, k1, k2, k3, k4, k5 = e
            if (
                k0 == "type" and k1 == "sequence_number" and k2 == "item_id"
                and k3 == "output_index" and k4 == "content_index" and k5 == "delta"
            ):
                seq, item_id, oi, ci, delta = (
                    e["sequence_number"], e["item_id"], e["output_index"], e["content_index"], e["delta"],
                )
                if type(seq) is int and type(item_id) is str and type(oi) is int and type(ci) is int and type(delta) is str:
                    if not (state and state[0] == et and state[1] == item_id and state[2] == oi and state[3] == ci):
                        state[:] = [
                            et, item_id, oi, ci,
                            'event: response.reasoning_text.delta\ndata: {"type": "response.reasoning_text.delta", "sequence_number": ',
                            f', "item_id": {_encode_basestring(item_id)}, "output_index": {oi}, "content_index": {ci}, "delta": ',
                            '}\n\n',
                        ]
                    return f"{state[4]}{seq}{state[5]}{_encode_basestring(delta)}{state[6]}".encode()
        elif (et == "response.function_call_arguments.delta" or et == "response.custom_tool_call_input.delta") and n == 5:
            k0, k1, k2, k3, k4 = e
            if k0 == "type" and k1 == "sequence_number" and k2 == "item_id" and k3 == "output_index" and k4 == "delta":
                seq, item_id, oi, delta = e["sequence_number"], e["item_id"], e["output_index"], e["delta"]
                if type(seq) is int and type(item_id) is str and type(oi) is int and type(delta) is str:
                    if not (state and state[0] == et and state[1] == item_id and state[2] == oi and state[3] == -1):
                        state[:] = [
                            et, item_id, oi, -1,
                            f'event: {et}\ndata: {{"type": "{et}", "sequence_number": ',
                            f', "item_id": {_encode_basestring(item_id)}, "output_index": {oi}, "delta": ',
                            '}\n\n',
                        ]
                    return f"{state[4]}{seq}{state[5]}{_encode_basestring(delta)}{state[6]}".encode()
    return f"event: {e['type']}\ndata: {_SSE_JSON_ENCODE(e)}\n\n".encode()


def _probe_client_disconnected(sock, select_mod=None, socket_mod=None) -> bool | None:
    """Non-blocking client liveness probe for active HTTP/HTTPS requests.

    Returns:
      True  - peer closed (EOF), sent TCP RST, errored (SO_ERROR != 0), or hit a disconnect errno.
      False - peer appears alive (idle, EAGAIN/SSLWantRead, or unread pipelined bytes present).
      None  - local server closed the socket (EBADF / fileno < 0 / ValueError); caller should exit quietly.
    """
    if sock is None:
        return None
    if select_mod is None:
        select_mod = _srv().select
    if socket_mod is None:
        socket_mod = _srv().socket
    try:
        readable, _, exceptional = select_mod.select([sock], [], [sock], 0)
    except ValueError:
        return None
    except (ConnectionError, TimeoutError):
        return True
    except OSError as exc:
        if exc.errno in _CLIENT_LOCAL_CLOSE_ERRNOS:
            return None
        if exc.errno in _CLIENT_DISCONNECT_ERRNOS:
            return True
        return None

    if exceptional:
        try:
            so_err = sock.getsockopt(socket_mod.SOL_SOCKET, socket_mod.SO_ERROR)
            if so_err:
                return True
        except (AttributeError, OSError, ValueError):
            pass

    if not readable:
        return False

    flags = socket_mod.MSG_PEEK | getattr(socket_mod, "MSG_DONTWAIT", 0)
    try:
        if isinstance(sock, _ssl_mod.SSLSocket):
            # stdlib SSLSocket.recv() rejects non-zero flags (MSG_PEEK) with ValueError;
            # check buffered decrypted bytes first, then peek raw TCP socket without disturbing TLS state.
            if sock.pending() > 0:
                return False
            data = _socket_mod.socket.recv(sock, 1, flags)
        else:
            data = sock.recv(1, flags)
        return data == b""
    except (_ssl_mod.SSLWantReadError, _ssl_mod.SSLWantWriteError, BlockingIOError):
        return False
    except (_ssl_mod.SSLEOFError, ConnectionError, TimeoutError):
        return True
    except ValueError:
        return None
    except OSError as exc:
        if exc.errno in _CLIENT_WOULDBLOCK_ERRNOS:
            return False
        if exc.errno in _CLIENT_DISCONNECT_ERRNOS:
            return True
        if exc.errno in _CLIENT_LOCAL_CLOSE_ERRNOS:
            return None
        return None


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None,
                  suppress_tools=False):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which a client that asked for the tools reads.  `force`: see Service.run."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(_srv().time.time())
    model = svc.model_for(req)
    strata_progress = getattr(cancel, "_strata_progress", None)
    # llama.cpp's flag, and its default: a client that wants prompt progress asks for it, and nothing changes for one
    # that does not.  When opt-in per-request X-Strata-Progress is active, it supersedes legacy global prompt_progress
    # so concurrent requests never cross-talk or emit progress chunks after the assistant role chunk.
    want_progress = bool(req.get("return_progress")) and strata_progress is None

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    # #2391: the role-only chunk goes out right before the first data chunk, not before the prompt is read: a client
    # that times the first data chunk (llama-benchy's TTFR / est_ppt) would otherwise see a prefill of ~0 ms.  vLLM
    # and llama.cpp send it with the engine's first output too.  The keep-alive comments are not data and go first.
    opened = False
    sse_fast = getattr(cancel, "_strata_sse_fast", None)

    def first():
        nonlocal opened
        if opened:
            return ()
        opened = True
        if sse_fast is not None:
            meta_head = (
                b'data: {"id": ' + json.dumps(cid, ensure_ascii=False).encode()
                + b', "object": "chat.completion.chunk", "created": ' + str(created).encode("ascii")
                + b', "model": ' + json.dumps(model, ensure_ascii=False).encode()
                + b', "choices": [{"index": 0, "delta": {'
            )
            sse_fast["prefixes"] = (meta_head + b'"content": ', meta_head + b'"reasoning_content": ')
            sse_fast["suffix"] = b'}, "finish_reason": null}]}\n\n'
            sse_fast["opened"] = True
        return (chunk({"role": "assistant", "content": ""}),)

    lp = _srv().LogprobEntries(svc, _srv().allowed_ids(req), cancel) if _srv().top_logprobs(req) is not None else None

    def with_lp(c, key):
        got = lp.spell(svc.engine, c["choices"][0]["delta"][key]) if lp is not None else None
        if got:
            c["choices"][0]["logprobs"] = {key: got}
        return c
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came (#211)
    answered_done = False                          # the run's own end (its "done" event) arrived
    born = getattr(svc.engine, "gen", None)        # the engine process this request is on (read again with every event: a start inside the run is its own)
    run_kw = {"suppress_tools": True} if suppress_tools else {}
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                                       declared_only=True, **run_kw):
        born = getattr(svc.engine, "gen", born)
        if kind == "ping":
            # a PP line or queue wait: emit opt-in per-request strata_progress events before first output token
            sp = strata_progress.take_pending() if strata_progress is not None else None
            if sp is not None:
                yield (_srv()._STRATA_PROGRESS_EVENT, sp)
                if want_progress:
                    pp = _srv().prompt_progress(svc)
                    if pp is not None:
                        yield from first()
                        yield {**chunk({}), "prompt_progress": pp}
                continue
            # a PP line: the prompt is being read and there is nothing to say yet.  It used to be only the SSE comment;
            # now it carries the progress when the client asked, and stays the comment when there is nothing to report.
            pp = _srv().prompt_progress(svc) if want_progress else None
            if pp is not None:
                yield from first()
            yield None if pp is None else {**chunk({}), "prompt_progress": pp}
        elif kind == "mcp":
            if strata_progress is not None:
                strata_progress.close()
            yield from first()
            c = chunk({})
            c["strata_mcp"] = x
            yield c
        elif kind == "sse_batch":
            if strata_progress is not None:
                strata_progress.close()
            yield (_srv()._RAW_SSE_BATCH, x[0], x[1], x[2])
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                if strata_progress is not None:
                    strata_progress.close()
                yield from first()
                yield with_lp(chunk({"reasoning_content": ev.text}), "reasoning_content")
            elif ev.kind == "content" and ev.text:
                if strata_progress is not None:
                    strata_progress.close()
                yield from first()
                yield with_lp(chunk({"content": ev.text}), "content")
            elif ev.kind == "tool_start":
                if strata_progress is not None:
                    strata_progress.close()
                streamed[ev.call.id] = calls
                calls += 1
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                if strata_progress is not None:
                    strata_progress.close()
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                if strata_progress is not None:
                    strata_progress.close()
                yield from first()
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            answered_done = True
            if strata_progress is not None:
                strata_progress.close()
            # a streamed call without its final tool_call is one the output ended inside: not "tool_calls" (#211)
            yield from first()                     # an empty answer still opens with the role
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            if x.get("rejected_tool_calls"):
                last["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796: only when a call was refused as undeclared
            if x.get("unread_tool_markup"):
                last["strata_unread_tool_markup"] = x["unread_tool_markup"]
            yield last
    if not answered_done and not cancel.is_set():
        # Every admitted request ends with a "done" event that carries its finish reason. A run that simply stopped (a 200 with one chunk and no
        # finish_reason, in 0.2 s, while the engine never logged the request: #3961) used to read to the client as an empty answer that worked, and
        # /health stayed ok. It is an error now, counted in the log, so a client's retry can tell it from an answer.
        print("[strata] a request ended without an answer and without a finish reason; it is answered as an error", flush=True)
        # the engine is ended so "the next request restarts it" is true - but only that engine process, and only while nobody is on it (the turn is taken
        # without waiting): this runs after the run released its turn, and a request admitted since must not be killed by it
        ended = svc.end_engine_if_unchanged(born)
        lost = _srv().EngineDied("the engine ended the request without an answer")
        lost.restarts = bool(ended)                 # "the next request restarts it" only where the engine really was ended (not with batch slots, replicas, another request on it)
        raise lost


def structured_chunks(chunks, validator):
    """Buffer structured streams so a client never receives unvalidated content.  A turn that calls a tool is not the
    final answer: from its first call on, what was held goes out as it is and the rest streams unchecked, as
    /v1/responses does."""
    buffered = []
    heartbeat = _srv().time.monotonic()
    try:
        for chunk in chunks:
            if buffered is None:
                yield chunk
                continue
            if isinstance(chunk, tuple) and len(chunk) == 2 and chunk[0] is _srv()._STRATA_PROGRESS_EVENT:
                heartbeat = _srv().time.monotonic()
                yield chunk
                continue
            progress = isinstance(chunk, dict) and "prompt_progress" in chunk
            if isinstance(chunk, dict) and not progress and (chunk.get("choices") or [{}])[0].get("delta", {}).get("tool_calls"):
                yield from buffered
                yield chunk
                buffered = None
                continue
            if chunk is not None and not progress:
                buffered.append(chunk)      # a progress chunk carries no content: there is nothing in it to validate
            if chunk is None or progress or _srv().time.monotonic() - heartbeat >= 1:
                heartbeat = _srv().time.monotonic()
                yield chunk if progress else None
        if buffered is None:
            return
        result = _srv().openai_collect(buffered)
        choice = result["choices"][0]
        content = _srv().validated_json(choice["message"]["content"], validator, choice["finish_reason"])
        # logprobs: the entries spell what the model wrote, which this function replaces with the
        # canonical JSON.  `_structured_logprobs` gives back the form the tokens spell, or None.
        content, logprobs = _srv()._structured_logprobs(choice, content)
        yield buffered[0]
        delta = {"content": content}
        if choice["message"].get("reasoning_content"):
            delta["reasoning_content"] = choice["message"]["reasoning_content"]
        piece = {"index": 0, "delta": delta, "finish_reason": None}
        if logprobs:
            piece["logprobs"] = logprobs
        yield {**buffered[0], "choices": [piece]}
        end = buffered[-1]
        if end["choices"][0].get("logprobs"):
            # those entries went out in the piece above (or were dropped with it): the closing
            # chunk must not carry a second copy
            end = {**end, "choices": [{k: v for k, v in end["choices"][0].items() if k != "logprobs"}]}
        yield end
    finally:
        chunks.close()


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, deferred=False,
                     note=None, suppress_tools=False, cache_marks=None):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model_for(req), "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came (#211)
    run_kw = {"suppress_tools": True} if suppress_tools else {}
    if cache_marks:
        run_kw["cache_marks"] = cache_marks
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True,
                           deferred=deferred, **run_kw):
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if note is not None and x.get("timings"):
                note(timings=x["timings"])          # the monitor's speed: Anthropic's events have no field for it
            if open_kind is not None:
                yield close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts (message_start could only say the whole prompt): what was read now stays for the next
            # request, a cache write; input_tokens keeps the last token, as 0 makes Claude Code count the prompt twice (#1013)
            reused = max(0, min(x.get("reused") or 0, len(ids) - 1))
            read_now = len(ids) - reused
            delta_event = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                           "usage": {"input_tokens": 1, "cache_creation_input_tokens": read_now - 1,
                                     "cache_read_input_tokens": reused, "output_tokens": x["completion_tokens"]}}
            if x.get("rejected_tool_calls"):
                delta_event["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796
            if x.get("unread_tool_markup"):
                delta_event["strata_unread_tool_markup"] = x["unread_tool_markup"]
            yield "message_delta", delta_event
            yield "message_stop", {"type": "message_stop"}


# ------------------------------------------------------------------------------------------------ HTTP
CHUNKED_BODY_MAX = 256 << 20                # #893: the most a Transfer-Encoding: chunked body may hold (read into memory)


def body_limit() -> int:
    """The most a request body may hold, in bytes (read into memory): 256 MiB, which is a million-token conversation
    with room to spare; STRATA_MAX_BODY_MIB changes it (0 or an unreadable value: the default).  A larger one is
    answered 413 before it is read (a Content-Length of 10 TB used to be read until the client gave up)."""
    try:
        mib = int(_srv().os.environ.get("STRATA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else _srv().CHUNKED_BODY_MAX


def make_handler(svc: Service):
    def _stop_watch(handler) -> None:
        done = getattr(handler, "watch_done", None)
        if done is not None:
            with svc.status_lock:
                done.set()

    class Handler(BaseHTTPRequestHandler):
        timeout = _srv().PEER_STALL_S
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        record = None                                       # #332: this request's monitor record, if kept
        watch_done = None                                   # #430 #431: stops this request's disconnect watcher
        cancel = None                                       # set when this request's client hangs up (_watch_client)
        held = None                                         # #38: what the request holds until it ends (its model)
        cancel_event = None                                 # active generation owned by this handler
        body_read = False                                   # whether a handler took this request's body
        _sse_chunked = False
        _conn_header_sent = False
        _is_chunked = False
        _content_length = 0
        DRAIN_SECONDS = 5                                   # the longest an unread body is read and dropped

        def log_message(self, fmt, *args):
            pass

        def handle_one_request(self):
            self.answer_started = False
            self.body_read = False
            self.record = None
            self.watch_done = None
            self.cancel = None
            self.cancel_event = None
            self._tok_tracked = set()
            self.held = contextlib.ExitStack()
            self._sse_chunked = False
            self._conn_header_sent = False
            self._is_chunked = False
            self._content_length = 0
            try:
                self.connection.settimeout(self.timeout)
            except OSError:
                pass
            try:
                super().handle_one_request()
            finally:
                self._drain_body()
                try:
                    self.connection.settimeout(self.timeout)
                except OSError:
                    pass

        def send_response_only(self, code, message=None):
            if getattr(self, "request_version", "") == "HTTP/1.0":
                orig = self.protocol_version
                self.protocol_version = "HTTP/1.0"
                try:
                    super().send_response_only(code, message)
                finally:
                    self.protocol_version = orig
                return
            super().send_response_only(code, message)

        def send_header(self, keyword, value):
            if keyword.lower() == "connection":
                self._conn_header_sent = True
            super().send_header(keyword, value)

        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)

        def send_error(self, code, message=None, explain=None):
            self.close_connection = True
            super().send_error(code, message, explain)

        def _chunked(self) -> bool:
            """#893: a body sent as Transfer-Encoding: chunked (a relay or proxy that does not buffer it).  By RFC 9112
            it wins over a Content-Length."""
            return bool(getattr(self, "_is_chunked", False))

        def _validate_framing(self) -> bool:
            """RFC 9112 §6.1 / §6.3 framing validation via get_all() to prevent HTTP/1.1 keep-alive smuggling."""
            te_raw = self.headers.get_all("Transfer-Encoding") or []
            cl_raw = self.headers.get_all("Content-Length") or []
            if te_raw:
                tokens = [t.strip().lower() for h in te_raw for t in h.split(",")]
                if len(te_raw) > 1 or not tokens or any(not p for p in tokens):
                    self.close_connection = True
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "malformed or duplicate Transfer-Encoding"}})
                    return False
                if tokens != ["chunked"]:
                    code = 501 if any(p != "chunked" for p in tokens) else 400
                    self.close_connection = True
                    self._json(code, {"error": {"type": "invalid_request_error", "message": "unsupported Transfer-Encoding"}})
                    return False
            cl_val = 0
            if cl_raw:
                cl_tokens = [t.strip() for h in cl_raw for t in h.split(",")]
                if not cl_tokens or any((not t or not t.isascii() or not t.isdigit()) for t in cl_tokens):
                    self.close_connection = True
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "invalid Content-Length"}})
                    return False
                cl_vals = [int(t) for t in cl_tokens]
                if len(set(cl_vals)) != 1:
                    self.close_connection = True
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "conflicting Content-Length headers"}})
                    return False
                cl_val = cl_vals[0]
            if te_raw and cl_raw and not self.close_connection:
                self.close_connection = True
                self._json(400, {"error": {"type": "invalid_request_error", "message": "conflicting Transfer-Encoding and Content-Length"}})
                return False
            self._is_chunked = bool(te_raw)
            self._content_length = 0 if te_raw else cl_val
            return True

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None) -> bytes:
            """Decode a chunked body: at most `limit` bytes (BadBody 413 beyond it - the size is checked before a chunk
            is read, so a huge announced chunk is never allocated), BadBody 400 for a malformed one.  keep=False reads
            and drops it (the drain); `deadline` (monotonic) ends the read early."""
            parts, total = [], 0
            try:
                while True:
                    if deadline is not None:
                        wait = deadline - _srv().time.monotonic()
                        if wait <= 0:
                            self.close_connection = True
                            return b"".join(parts)
                        self.connection.settimeout(wait)
                    line = self.rfile.readline(1025)
                    if not line.endswith(b"\n"):
                        raise _srv().BadBody(400, "malformed chunked request body")
                    try:
                        size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise _srv().BadBody(400, "malformed chunk size in the request body") from None
                    if size < 0:
                        raise _srv().BadBody(400, "malformed chunk size in the request body")
                    if size == 0:
                        for _ in range(64):                       # the trailers, including the final blank line
                            trailer = self.rfile.readline(8193)
                            if trailer == b"\r\n":
                                return b"".join(parts)
                            if not trailer.endswith(b"\r\n"):
                                raise _srv().BadBody(400, "malformed or incomplete chunked request trailers")
                        raise _srv().BadBody(400, "too many chunked request trailers")
                    total += size
                    if total > limit:
                        self.close_connection = True
                        raise _srv().BadBody(413, f"the request body is larger than {limit >> 20} MiB")
                    left = size
                    while left > 0:
                        piece = self.rfile.read(min(left, 1 << 20))
                        if not piece:
                            raise _srv().BadBody(400, "the chunked request body ended early")
                        left -= len(piece)
                        if keep:
                            parts.append(piece)
                    if self.rfile.read(2) != b"\r\n":
                        raise _srv().BadBody(400, "malformed chunked request body")
            except (_srv().BadBody, OSError):
                self.close_connection = True
                raise

        def _body(self) -> bytes:
            self.body_read = True
            limit = _srv().body_limit()
            if self._chunked():
                try:
                    return self._read_chunked(limit)
                except (_srv().BadBody, OSError):
                    self.close_connection = True
                    raise
            length = int(getattr(self, "_content_length", 0))
            if length < 0:
                self.close_connection = True
                raise _srv().BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True               # the body is not read: the connection ends with the answer
                raise _srv().BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
            raw = self.rfile.read(length)
            if len(raw) != length:
                self.close_connection = True
                raise _srv().BadBody(400, "the request body ended early")
            return raw

        def _drain_body(self):
            """An answer sent before the body was read (a 401, a 403, /load, a method with no handler) must not close
            the connection on unread bytes: the close then sends a reset, and a client that sends its body after the
            headers (http.client, urllib, requests) gets a connection error instead of the answer.  So the body is
            read and dropped here, once, after an answer, in pieces so that its size is never held in memory.  What
            has not arrived DRAIN_SECONDS later is left unread: the limit is time, so that a conversation of many
            megabytes, at any speed the client has, still gets its answer."""
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            limit = _srv().body_limit()
            if self._chunked():
                try:
                    self._read_chunked(limit, keep=False, deadline=_srv().time.monotonic() + self.DRAIN_SECONDS)
                except (_srv().BadBody, OSError):
                    self.close_connection = True
                return
            left = int(getattr(self, "_content_length", 0))
            if left <= 0:
                return
            if left > limit:
                self.close_connection = True
                return
            deadline = _srv().time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - _srv().time.monotonic()) > 0:
                    self.connection.settimeout(wait)         # a client that never sends what it announced
                    piece = self.rfile.read1(min(left, 1 << 20))   # one socket read: read() would wait for it all
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                self.close_connection = True
            if left > 0:
                self.close_connection = True

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            conn_tokens = {
                t.strip().lower()
                for h in self.headers.get_all("Connection", ())
                for t in h.split(",")
                if t.strip()
            }
            if "close" in conn_tokens:
                self.close_connection = True
            elif getattr(self, "request_version", "") == "HTTP/1.0" and "keep-alive" in conn_tokens:
                self.close_connection = False
            if not self._validate_framing():
                return False
            host = self.headers.get("Host")
            if svc.api_key or _srv().host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            self.close_connection = True
            print(f"[strata] refused a request for Host {host!r} from {self.client_address[0]}: not a name this server "
                  f"answers to (add it to \"allowed_hosts\" in the config or STRATA_ALLOWED_HOSTS, or set an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching PolyStrata under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (strata-<model>.json) or to "
                             f"the STRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which "
                             f"turns this check off"}})
            return False

        def _foreign_page(self, body: bool = True) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON.  No Origin (curl, the SDKs, other servers): any content type, as before.
            The /v1 foreign-Origin rule (owner 11-16, the same contract as the app host's /v1): an Origin header
            that is present but empty is another site too, and GET /v1 goes through the same check (body=False:
            no content type to check)."""
            origin = self.headers.get("Origin")
            if svc.api_key or origin is None:
                return False
            if not _srv().origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[strata] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                                 f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") "
                                 f"in the config"}})
                return True
            if body and not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):
            if not getattr(self, "_conn_header_sent", False):
                self.send_header("Connection", "close" if self.close_connection else "keep-alive")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.2 s: non-blocking select + MSG_PEEK|MSG_DONTWAIT (+ raw TCP peek for TLS sockets and
            SO_ERROR/errno classification) detects EOF/RST immediately without falsely tripping on local closes."""
            done = self.watch_done = threading.Event()
            self.cancel_event = cancel
            with svc.status_lock:
                svc.active_cancels.add(cancel)
            sock = self.connection

            def watch():
                while not done.wait(_CLIENT_WATCH_INTERVAL_S) and not cancel.is_set():
                    state = _probe_client_disconnected(sock, _srv().select, _srv().socket)
                    if state is None:
                        return
                    if state:
                        with svc.status_lock:
                            if done.is_set():
                                return
                            if self.record is not None:
                                self.record["outcome"] = "disconnected"
                        svc.note_client_disconnect(cancel)
                        return

            threading.Thread(target=watch, daemon=True, name="strata-client-watch").start()

        def _stop_watch_client(self) -> None:
            _stop_watch(self)

        def _note(self, **values):
            """#332: what the monitor shows about this request (nothing when the monitor is off)."""
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _begin_tokenizing(self, cancel) -> None:
            eng = getattr(svc, "engine", None)
            begin = getattr(eng, "begin_tokenizing", None)
            if begin is None or cancel is None:
                return
            tracked = self.__dict__.setdefault("_tok_tracked", set())
            key = (id(eng), id(cancel))
            if key in tracked:
                return
            tracked.add(key)
            begin(cancel)
            if self.held is not None:
                end = getattr(eng, "end_tokenizing", None)
                if end is not None:
                    self.held.callback(end, cancel)

        def _end_tokenizing(self, cancel) -> None:
            eng = getattr(svc, "engine", None)
            end = getattr(eng, "end_tokenizing", None)
            if end is not None and cancel is not None:
                end(cancel)

        def _cors(self):
            """#321: CORS headers for an API path (/v1/*) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None, retry_after=None):
            path = self.path.split("?")[0].rstrip("/")
            if code >= 400 and isinstance(obj.get("error"), dict) and \
                    _srv().V1_V1_ALIASES.get(path, path) in ("/v1/messages", "/v1/messages/count_tokens"):
                # Anthropic's error shape: @ai-sdk/anthropic drops the message of a body without the top-level type
                request_id = "req_" + (self.record["id"] if self.record is not None else uuid.uuid4().hex[:12])
                error = {**obj["error"], "type": _srv().anthropic_error_type(code, obj["error"].get("type"))}
                obj = {"type": "error", **obj, "error": error, "request_id": request_id}
                headers = {**(headers or {}), "request-id": request_id}
            if self.record is not None:
                preview, truncated = dump_bounded(obj, MONITOR_CHARS, indent=2)
                with svc.status_lock:
                    self.record["http_status"] = code
                    self.record.update(response=preview, response_truncated=truncated)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            if code >= 400 and not getattr(self, "body_read", False):
                if (
                    code in (400, 401, 403, 413, 415, 501)
                    or getattr(self, "_is_chunked", False)
                    or int(getattr(self, "_content_length", 0) or 0) > _srv().body_limit()
                ):
                    self.close_connection = True
            body = json.dumps(obj, ensure_ascii=False).encode()
            _stop_watch(self)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if _srv().key_matches(given, svc.api_key):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _authorized_telemetry(self) -> bool:
            if not svc.api_key and not svc.telemetry_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if (svc.api_key and _srv().key_matches(given, svc.api_key)) or \
                    (svc.telemetry_key and _srv().key_matches(given, svc.telemetry_key)):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong telemetry key"}})
            return False

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path in ("/v1/realtime", "/v1/duplex/ws") and _duplex_ws.is_websocket_upgrade(self):
                _duplex_session.handle_duplex_websocket(self, svc)
                return
            if path.startswith("/v1/") and self._foreign_page(body=False):
                return
            if path.startswith("/tool-media/"):
                if not self._authorized():
                    return
                name = path[len("/tool-media/"):]
                hub = svc.mcp
                if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name) or not hub or not hub.media_dir:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                file = Path(hub.media_dir) / name
                if not file.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[file.suffix])
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = _srv().ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            sub = _srv().web_subtree_file(path)
            if path.startswith("/web/locales/"):
                # the page's translations (serve/web/locales/<lang>.json): only whitelisted names, never a path out of
                # that folder
                if sub is None:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = sub[0].read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", sub[1])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = _srv().ROOT / "serve" / "web" / name
                ext = _srv().os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", prometheus.CONTENT_TYPE)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    return
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/v1/trace":
                if self._authorized_telemetry():
                    qs = parse_qs(urlsplit(self.path).query)
                    def _qint(name):
                        vals = qs.get(name)
                        if not vals:
                            return None
                        try:
                            return int(vals[0])
                        except (TypeError, ValueError):
                            return None
                    self._json(200, svc.trace_snapshot(since_ms=_qint("since_ms"), until_ms=_qint("until_ms")))
                return
            if path == "/v1/telemetry":
                if self._authorized_telemetry():
                    from strata_cli.client import normalize_legacy
                    snapshot = normalize_legacy(svc.metrics(), svc.v1_status())
                    snapshot["source"] = "server-v1"
                    snapshot["work"]["slots_requested"] = getattr(svc, "requested_slots", None)
                    # Keep /metrics' established slot shape intact; enrich only this versioned contract.
                    replica_engines = (getattr(svc.engine, "engines", None)
                                       if hasattr(svc.engine, "replica_view") else None)
                    if replica_engines:
                        groups, live_slots, replica_by_slot = [], [], []
                        group_base = 0
                        all_batched = True
                        for replica, child in enumerate(replica_engines):
                            count = int(getattr(child, "batch", 0) or 0)
                            all_batched = all_batched and count > 0
                            count = max(1, count)
                            child_groups = getattr(child, "slot_group", [])
                            child_live = getattr(child, "slot_live", [])
                            for local in range(count):
                                group = child_groups[local] if local < len(child_groups) else None
                                groups.append(group_base + group if type(group) is int and group >= 0 else None)
                                live_slots.append(child_live[local] if local < len(child_live) else None)
                                replica_by_slot.append(replica)
                            group_base += int(getattr(child, "slot_groups", 0) or 0)
                        snapshot["work"]["groups"] = group_base if all_batched and group_base > 0 else None
                    else:
                        groups = getattr(svc.engine, "slot_group", [])
                        live_slots = getattr(svc.engine, "slot_live", [])
                        replica_by_slot = []
                    for slot in snapshot["work"]["slots"]:
                        i = slot.get("slot")
                        if type(i) is int and 0 <= i < len(groups):
                            slot["group"] = groups[i]
                        if type(i) is int and 0 <= i < len(replica_by_slot):
                            slot["replica"] = replica_by_slot[i]
                        if type(i) is int and 0 <= i < len(live_slots) and live_slots[i]:
                            slot["request_id"] = live_slots[i].get("request_id")
                    slot_by_id = {slot.get("request_id"): slot for slot in snapshot["work"]["slots"]
                                  if slot.get("request_id")}
                    with svc.status_lock:
                        active = list(svc.terminal_requests.values())
                        snapshot["activity"] = {"last_seq": svc.terminal_event_seq,
                                                "events": list(svc.terminal_events)[-32:]}
                        draining = svc.draining
                        admission_reserved = svc.admission_reserved
                        admission_rejected = svc.admission_rejected
                        queue_timeouts = svc.queue_timeouts
                        client_disconnect_cancels = svc.client_disconnect_cancels
                        in_flight_tokens = (sum(max(0, int(st.get("generated") or 0))
                                                for st, _ in svc.live_reqs.values())
                                            if svc.live_reqs else
                                            max(0, int(svc.status.get("generated") or 0))
                                            if svc.status.get("busy") else 0)
                        output_counter = int(svc.totals.get("output_tokens") or 0) + in_flight_tokens
                    snapshot["instance"]["id"] = svc.instance_id
                    snapshot["instance"]["state"] = "draining" if draining else "ready"
                    if getattr(svc, "launch_attestation", None) is not None:
                        snapshot["instance"]["launch_attestation"] = svc.launch_attestation
                    snapshot["rates"]["output_tokens_server_counter"] = output_counter
                    snapshot["work"]["requests_omitted"] = max(0, len(active) - 50)
                    snapshot["work"].update(max_queue=svc.max_queue, queue_timeout_s=svc.queue_timeout_s,
                                            queue_timeouts=queue_timeouts,
                                            client_disconnect_cancels=client_disconnect_cancels,
                                            admission_limit=svc.admission_limit(),
                                            admission_reserved=admission_reserved,
                                            admission_rejected=admission_rejected,
                                            oldest_queue_s=max((max(0, _srv().time.time() - row["queued_at"])
                                                                for row in active if row["state"] in ("queued", "waiting")),
                                                               default=0))
                    snapshot["work"]["requests"] = [
                        {**row, "state": slot_by_id[row["id"]]["state"] if row["id"] in slot_by_id else row["state"],
                         "slot": slot_by_id[row["id"]]["slot"] if row["id"] in slot_by_id else None,
                         "group": slot_by_id[row["id"]]["group"] if row["id"] in slot_by_id else None,
                         "replica": slot_by_id[row["id"]]["replica"] if row["id"] in slot_by_id else row.get("replica"),
                         "generated": slot_by_id[row["id"]].get("generated") if row["id"] in slot_by_id else None,
                         "prompt_read": slot_by_id[row["id"]].get("prompt_read") if row["id"] in slot_by_id else None}
                        for row in active[:50]]
                    snapshot["quality"]["request_correlation"] = "reported"
                    batch_sample = (getattr(svc.engine, "terminal_batch_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_batches = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_batch_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(batch_sample_windows=sample["windows"],
                                           batch_sample_rows=sample["processed_rows"],
                                           batch_sample_active_rows=sample["active_rows"],
                                           batch_sample_span_s=sample["elapsed_ms"] / 1000.0,
                                           batch_sample_age_s=max(0.0, _srv().time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_batches.append(row)
                        snapshot["work"]["replica_batches"] = replica_batches
                    if batch_sample:
                        windows = batch_sample["windows"]
                        snapshot["work"].update(effective_rows_window=batch_sample["processed_rows"] / windows,
                                                batch_active_rows_window=batch_sample["active_rows"] / windows,
                                                batch_sample_windows=windows,
                                                batch_sample_rows=batch_sample["processed_rows"],
                                                batch_sample_active_rows=batch_sample["active_rows"],
                                                batch_sample_span_s=batch_sample["elapsed_ms"] / 1000.0,
                                                batch_sample_age_s=max(0.0, _srv().time.monotonic() -
                                                                       batch_sample["observed_monotonic"]))
                        snapshot["quality"]["batch_window_rows"] = "measured"
                        snapshot["quality"]["batch_window_source"] = "engine_bstat"
                    stage_sample = (getattr(svc.engine, "terminal_stage_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_stage_samples = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_stage_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(stage_sample_elapsed_us=sample["elapsed_us"],
                                           stage_in_flight_us=sample["in_flight_us"],
                                           stage_sample_age_s=max(0.0, _srv().time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_stage_samples.append(row)
                        snapshot["work"]["replica_stage_samples"] = replica_stage_samples
                    if stage_sample:
                        snapshot["work"].update(stage_sample_elapsed_us=stage_sample["elapsed_us"],
                                                stage_in_flight_us=stage_sample["in_flight_us"],
                                                stage_sample_age_s=max(0.0, _srv().time.monotonic() -
                                                                       stage_sample["observed_monotonic"]))
                        snapshot["quality"]["stage_in_flight_source"] = "engine_pstat_host_span"
                    indices = list(getattr(svc, "gpu_indices", []) or [])
                    visibility = list(getattr(svc, "terminal_visibility_order", []) or [])
                    reported = (list(getattr(svc.engine, "terminal_stages", []) or [])
                                if svc.loaded() and not replica_engines else [])
                    stages = [{**stage, "device_index":
                               visibility[stage["engine_ordinal"]]
                               if stage["engine_ordinal"] < len(visibility) else None}
                              for stage in reported]
                    snapshot["topology"]["selected_devices"] = indices if replica_engines else visibility or indices
                    replica_devices = getattr(svc, "replica_gpu_groups", []) if replica_engines else []
                    snapshot["topology"]["replica_devices"] = [
                        {"replica": i, "devices": list(devices)}
                        for i, devices in enumerate(replica_devices[:16])]
                    replica_stages = []
                    for replica, child in enumerate((replica_engines or [])[:16]):
                        child_reported = (list(getattr(child, "terminal_stages", []) or [])
                                          if child.alive() else [])
                        spawn = getattr(child, "spawn", None)
                        child_env = spawn[4] if isinstance(spawn, tuple) and len(spawn) > 4 else None
                        child_visibility = _srv().visible_device_order(child_env, getattr(svc, "backend", None))
                        configured_cards = (set(replica_devices[replica])
                                            if replica < len(replica_devices) else set())
                        child_stages = []
                        for stage in child_reported:
                            ordinal = stage["engine_ordinal"]
                            card = (child_visibility[ordinal]
                                    if type(ordinal) is int and 0 <= ordinal < len(child_visibility) else None)
                            child_stages.append({**stage, "device_index": card if card in configured_cards else None})
                        replica_stages.append({"replica": replica, "stages": child_stages})
                    snapshot["topology"]["replica_stages"] = replica_stages
                    snapshot["topology"]["mode"] = ("layer split (engine reported)" if stages else
                                                     getattr(svc, "terminal_topology_mode", None))
                    snapshot["topology"]["configured_split"] = getattr(svc, "terminal_configured_split", None)
                    snapshot["topology"]["stages"] = stages
                    snapshot["topology"]["resolved"] = bool(stages) and all(
                        stage["device_index"] is not None for stage in stages)
                    snapshot["topology"]["source"] = "engine_start_log" if stages else None
                    snapshot["quality"]["placement"] = ("reported" if snapshot["topology"]["resolved"] else
                                                         "partial" if stages else "unavailable")
                    present = {d.get("index") for d in snapshot["devices"]}
                    for index in indices:
                        if index not in present:
                            snapshot["devices"].append({"index": index, "name": None, "mem_used": None,
                                                        "mem_total": None, "util": None, "temp": None, "power": None})
                    self._json(200, snapshot)
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    request_id = parse_qs(urlsplit(self.path).query).get("id", [None])[0]
                    records = svc.request_records(request_id)
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "retention": 100, "persistent": False,
                                                          "loaded": svc.loaded(), "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/api/expert-heat":                   # #5723: the web page's Experts view (serve/expert_heat.py)
                if self._authorized():
                    try:
                        cfg = _srv().runconfig.load(svc.config_path) if svc.config_path else None
                    except (OSError, ValueError):
                        cfg = None
                    self._json(*_srv().expert_heat.view(cfg))
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/config":                            # #564: the Settings view's keys of the run config
                if self._authorized():
                    self._config_get()
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web page's Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "" or (path == "/api-monitor" and svc.api_monitor):
                body = (_srv().ROOT / "serve" / "web" / ("monitor.html" if path else "index.html")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                if not path:
                    self.send_header("Content-Security-Policy", _srv().PAGE_CSP)     # the page has no frames
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                has_images = svc.vision is not None or svc.has_vision()
                dedup, concurrent_encode = svc.vision_preencode_capabilities()
                vshm = bool(svc.vision_shm_input_enabled() and self._is_loopback_client())
                hdrs = {}
                if dedup:
                    hdrs["X-Linger-Frame-Dedup"] = "1"
                if concurrent_encode:
                    hdrs["X-Vision-Concurrent-Encode"] = "1"
                if vshm:
                    hdrs["X-Skydive-Vision-Shm"] = "1"
                self._json(
                    200,
                    {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                     "images": has_images, "api_key": bool(svc.api_key),
                     "linger_frame_dedup": dedup,
                     "vision_concurrent_encode": concurrent_encode,
                     "vision_shm": vshm,
                     "image_generation": svc.images is not None, "api_monitor": svc.api_monitor,
                     "cvec": dict(_srv().CVEC_STATE),
                     "loaded": svc.loaded(), "service": "strata"},
                    headers=hdrs or None,
                )
            elif path.startswith("/v1/images/files/"):
                # response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
                f = svc.images.file(path[len("/v1/images/files/"):]) if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps the newest images only)"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                    s_live = ({**s, **dict(list(svc.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
                              if svc.live_reqs else s)
                now = _srv().time.time()
                live = svc._live_state(s_live, now)
                tel = svc.telemetry.snapshot() if getattr(svc, "telemetry", None) else {"now": {}}
                eng = {"model": svc.model, "max_context": svc.reported_ctx(),
                       **dict(getattr(svc.engine, "info", {}) or {})}
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                s["bottleneck"] = _srv().diagnose_bottleneck(live, tel["now"], eng)
                self._json(200, s)
            elif path in ("/v1/models", "/models") or path.startswith(("/v1/models/", "/models/")):
                if self._authorized():
                    data = svc.v1_models()
                    if path in ("/v1/models", "/models"):
                        self._json(200, {"object": "list", "data": data})
                    else:                                 # #5460: GET /v1/models/{model_id} (OpenAI model retrieve)
                        head = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
                        asked = unquote(path[len(head):])
                        item = next((m for m in data if m["id"] == asked), None)
                        if item is None:
                            self._json(404, {"error": {"message": f"The model '{asked}' does not exist",
                                                       "type": "invalid_request_error", "param": "model",
                                                       "code": "model_not_found"}})
                        else:
                            self._json(200, item)
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    self._json(200, svc.slots_status())
            elif path == "/v1/status":
                if self._authorized():
                    body = svc.v1_status(loopback=self._is_loopback_client())
                    hdrs = {}
                    if body.get("linger_frame_dedup"):
                        hdrs["X-Linger-Frame-Dedup"] = "1"
                    if body.get("vision_concurrent_encode"):
                        hdrs["X-Vision-Concurrent-Encode"] = "1"
                    if body.get("vision_shm"):
                        hdrs["X-Skydive-Vision-Shm"] = "1"
                    self._json(200, body, headers=hdrs or None)
            elif path == "/v1/loads":
                if self._authorized():
                    headers = getattr(self, "headers", None) or {}
                    loads_owner, session_invalid = _srv().vision_preencode.parse_optional_scope(headers)
                    self._json(200, svc.v1_loads(owner=loads_owner, session_invalid=session_invalid))
            elif path in ("/api/models", "/api/models/current"):
                if self._authorized():
                    models = svc.models()
                    current = next((e for e in models if e["current"]), None)
                    if path == "/api/models":
                        self._json(200, {"models": models, "current": current["id"] if current else None})
                    else:
                        self._json(200, {"model": current, "name": svc.model, "loaded": svc.loaded()})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                self._post()
            except _srv().BadBody as e:                              # #893: a malformed or oversized chunked body
                self.close_connection = True
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
            finally:
                if self.held is not None:
                    self.held.close()

        def _post(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            path = _srv().V1_V1_ALIASES.get(path, path)         # an Anthropic client given ".../v1" as its base posts /v1/v1/messages
            if path.startswith("/v1/") and self._foreign_page():
                return
            eff_path = "/v1/chat/completions" if (
                path in ("/v1/classifier", "/v1/systemone") and _srv().os.getenv("STRATA_DECISION_MODE") == "1"
            ) else path
            if _duplex_session.is_duplex_blocked_post_path(eff_path):
                if not _duplex_session.enter_http_admission(svc):
                    self._json(503, {"error": {"message": "full-duplex session active", "type": "server_busy"}}, retry_after=1)
                    return
                self.held.callback(_duplex_session.leave_http_admission, svc)
            if path == "/settings":
                self._settings()
                return
            if path == "/config":
                self._config_post()
                return
            if path == "/api/cvec":                          # the Monitor's global cvec toggle; key checked above
                # API key: same as any POST - Authorization: Bearer <key> or x-api-key: <key> (OpenAI-style header).
                # JSON from PolyStrata's own page only, as /settings: else a plain form POST from any site flips cvec.
                if not self._own_page("the control vector can be toggled"):
                    return
                if not _srv().CVEC_STATE["loaded"]:
                    # No control vector loaded: ignore the toggle, report it as a no-op instead of an error.
                    self._json(200, {"loaded": False, "enabled": False, "ignored": True})
                    return
                try:
                    req = json.loads(self._body() or b"{}")
                except ValueError:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "bad JSON"}})
                    return
                if not isinstance(req, dict):
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "body must be a JSON object"}})
                    return
                on = req.get("on")
                if not isinstance(on, bool):
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "'on' must be true or false"}})
                    return
                prev_on = _srv().CVEC_STATE["enabled"]
                _srv().CVEC_STATE["enabled"] = on
                if on != prev_on:
                    targets = getattr(svc.engine, "engines", None) or (svc.engine,)
                    for eng in targets:
                        if eng is not None and hasattr(eng, "_clear_recent_seqs"):
                            eng._clear_recent_seqs()
                print(f"[strata] control vector {'on' if on else 'off'} globally (web toggle)", flush=True)
                self._json(200, {"loaded": True, "enabled": on})
                return
            if path in ("/api/models/load", "/api/models/unload"):
                self._models_post(path)
                return
            if path in ("/unload", "/load") and not self._control_body():
                return
            # JSON from PolyStrata's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load") and not self._own_page("the model can be loaded or unloaded"):
                return
            # the same for the slot files: else any site could overwrite a saved conversation or replace the live one
            if path.startswith("/slots/") and not self._own_page("conversations can be saved or restored"):
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    wait_s = _srv().unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except _srv().EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load()
                    self._json(200, {"status": "loaded"})
                except (_srv().GpuBusy, _srv().EngineStarting) as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                except _srv().EngineDied as e:                      # #2497: a program that cannot start (or died at READY)
                    self._json(503, {"error": {"type": "server_error", "message": _srv().died_note(e)}})
                except _srv().EngineStuck as e:                     # is a 503 with the reason, as on the request routes,
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})   # not a dropped connection
                return
            # Reuse chat admission, model leases, disconnect handling and usage accounting.
            classifier = path in ("/v1/classifier", "/v1/systemone") and _srv().os.getenv("STRATA_DECISION_MODE") == "1"
            if classifier:
                path = "/v1/chat/completions"
            reserved = False
            inference_owner = None
            try:
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    headers = getattr(self, "headers", None) or {}
                    inference_owner, _ = _srv().vision_preencode.parse_optional_scope(headers)
                    reserved = (
                        svc.reserve_inference(owner=inference_owner)
                        if inference_owner is not None
                        else svc.reserve_inference()
                    )
                    if reserved is None:
                        error = {"type": "server_error", "code": "server_draining",
                                 "message": "this instance is draining; retry against the next instance"}
                        body = _srv().responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(503, body, retry_after=1)
                        return
                    if not reserved:
                        error = {"type": "rate_limit_error", "code": "admission_full",
                                 "message": "the inference admission limit is full; retry later"}
                        body = _srv().responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(429, body, retry_after=1)
                        return
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                decision = _srv().decision_api.Choice(req) if classifier else None
                if decision is not None:
                    req = decision.chat(req.get("model"))
                if path.startswith("/v1/responses/"):        # retrieve/delete/cancel/compact: nothing is stored
                    self._json(404, _srv().responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    if req.get("model") not in (None, svc.model):
                        # #38: with switch_on_request another installed model's name loads it (and is not loaded to
                        # unload); any other name is not found, as before
                        other = svc.requested_model(req.get("model"))
                        if other is None:
                            self._json(404, {"error": {"message": "model not found"}})
                            return
                        if not other["current"]:
                            if path == "/v1/load":
                                svc.switch_model(other["id"])
                            self._json(200, {"status": "loaded" if path == "/v1/load" else "not loaded",
                                             **svc.v1_status()})
                            return
                    if path == "/v1/unload":
                        wait_s = _srv().unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise _srv().ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise _srv().ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise _srv().ModelBusy("a request is running or queued")
                            svc.ensure_loaded()
                            svc.last_request_at = _srv().time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/vram":                       # #533: give VRAM back to other programs, or take it
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    d = req.get("device")                     # per-GPU (#533): free only this CUDA card; null/absent: every card.
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    if d is not None and (isinstance(d, bool) or not isinstance(d, int) or d < 0):
                        raise ValueError("device: a CUDA device index (0 or more), or null for every card")
                    if d is not None and r is None:
                        raise ValueError("device needs an explicit reserve_mib to free")
                    try:
                        self._json(200, svc.vram(r, d))
                    except _srv().EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/cache/flush":
                    if not self._own_page("cached conversations can be flushed"):
                        return
                    raw_timeout = req.get("timeout_ms")
                    if raw_timeout is None:
                        timeout_ms = 2500
                    elif isinstance(raw_timeout, bool) or not isinstance(raw_timeout, int) or raw_timeout < 100 or raw_timeout > 30000:
                        raise ValueError("timeout_ms: a whole number of milliseconds in 100..30000")
                    else:
                        timeout_ms = raw_timeout
                    raw_evict = req.get("evict_ram")
                    if raw_evict is not None:
                        if not isinstance(raw_evict, bool):
                            raise ValueError("evict_ram: must be a boolean")
                        evict_ram = raw_evict
                    else:
                        q_evict = parse_qs(urlsplit(self.path).query).get("evict_ram")
                        if q_evict:
                            val = (q_evict[0] or "").strip().lower()
                            if val in ("1", "true", "yes", "on"):
                                evict_ram = True
                            elif val in ("0", "false", "no", "off", ""):
                                evict_ram = False
                            else:
                                raise ValueError("evict_ram: query parameter must be 0/1 or true/false")
                        else:
                            evict_ram = False
                    try:
                        self._json(200, svc.flush_cache(timeout_ms=timeout_ms, evict_ram=evict_ram))
                    except _srv().EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/vision/preencode":
                    if not _srv().vision_preencode.enabled():
                        return self._json(404, {"error": {"message": "preencode disabled"}})
                    if not getattr(svc, "api_key", ""):
                        return self._json(403, {"error": {"message": "vision preencode requires --api-key"}})
                    headers = getattr(self, "headers", None) or {}
                    raw_img_url = req.get("image_url")
                    if (isinstance(raw_img_url, str) and raw_img_url.startswith("vision_shm://")) or (
                        _srv().vision_preencode._header(headers, "x-skydive-vision-shm") == "1"
                    ):
                        if not self._require_vision_shm_access():
                            return
                    model_err = svc.check_model(req)
                    if model_err is not None:
                        return self._json(404, {"error": model_err})
                    owner = _srv().vision_preencode.scope(headers)
                    self.cancel = threading.Event()
                    self.cancel._strata_priority = _srv().parse_request_priority(headers, req)
                    self._watch_client(self.cancel)
                    code, reply = _srv().vision_preencode.preencode(svc, owner, req, self.cancel)
                    return self._json(code, reply)
                self._ephemeral_skip = None
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    model_err = svc.check_model(req)
                    if model_err is not None:
                        self._json(404, _srv().responses_error_body(model_err["message"], "invalid_request_error",
                                                             code="model_not_found")
                                   if path == "/v1/responses" else {"error": model_err})
                        return
                    ephemeral_pin = _srv().parse_strata_pin(req) if path == "/v1/chat/completions" else None
                    self.record = svc.begin_request(path, req)
                    # #38: the request holds its model to its end (no switch comes between its prompt and its answer);
                    # with switch_on_request a request naming another installed model loads it first.  Its client is
                    # watched from here (#430 #431, #1999), so a client that leaves while it waits gives up its place.
                    self.cancel = threading.Event()
                    self.cancel._strata_priority = _srv().parse_request_priority(getattr(self, "headers", None), req)
                    self._watch_client(self.cancel)
                    if ephemeral_pin is not None and ephemeral_pin["resident"] == "cache":
                        _, skip_reason = self.held.enter_context(svc.try_use_loaded_model(
                            req.get("model"),
                            require_transactional=bool(ephemeral_pin.get("require_transactional")),
                        ))
                        if skip_reason is not None:
                            self._ephemeral_skip = (skip_reason, ephemeral_pin["name"])
                    else:
                        self.held.enter_context(svc.use_model(req.get("model"), self.cancel))
                        self._begin_tokenizing(self.cancel)
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except _srv().EngineDied as e:                  # EngineSilent included: the engine was ended
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/v1/chat/completions":
                    headers = getattr(self, "headers", None) or {}
                    hydrated_blobs: dict[str, bytes] | None = None
                    if self._ephemeral_skip is None and _srv().vision_preencode._header(headers, "x-skydive-frames") == "1":
                        if not _srv().vision_preencode.enabled() or svc.vision is None:
                            return self._json(409, {"missingKeys": [], "error": "frame cache unavailable"})
                        if not getattr(svc, "api_key", ""):
                            return self._json(409, {"missingKeys": [], "error": "frame cache requires --api-key"})
                        owner = _srv().vision_preencode.scope(headers)
                        if req.get("strata_mcp") is True:
                            missing = svc.vision.frame_store.hydrate(owner, req.get("messages"))
                        else:
                            hydrated_blobs = {}
                            missing = svc.vision.frame_store.hydrate(
                                owner, req.get("messages"), prefetched_out=hydrated_blobs
                            )
                        if missing:
                            return self._json(409, {"missingKeys": missing})
                    if decision is not None:
                        self.cancel._strata_decision = decision
                    if hydrated_blobs:
                        self._openai(req, prefetched_frames=hydrated_blobs)
                    else:
                        self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                elif path == "/v1/images/generations":
                    self._images(req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except _srv().decision_api.DecisionError as e:
                self._json(503, {"error": {"type": "decision_error", "message": str(e)}})
            except _srv().EngineNonFinite as e:                    # #879, twice: not the request's fault
                print(f"[strata] 503: {e}", flush=True)
                self._json(503, _srv().responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except ValueError as e:
                print(f"[strata] 400 invalid request: {e}", flush=True)
                if path == "/v1/responses":
                    self._json(400, _srv().responses_error_body(str(e)))
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except _srv().ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except _srv().QueueWaitExpired as e:
                error = {"type": "rate_limit_error", "code": "queue_wait_timeout", "message": str(e)}
                self._note(error=error)
                body = _srv().responses_error_body(str(e), "server_error", code="queue_wait_timeout") \
                    if path == "/v1/responses" else {"error": error}
                self._json(429, body, retry_after=1)
            except _srv().StructuredOutputError as e:
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                          "message": str(e)}})
            except _srv().SwitchFailed as e:                        # #38: the model the request named did not start
                self._json(503, _srv().responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except (_srv().GpuBusy, _srv().EngineStarting) as e:
                ra = getattr(e, "retry_after", None)       # #1997 / #1994: a refusal that is worth retrying
                self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:
                # a body that is JSON but the wrong shape ("messages": 5, a content part that is a number): a 400 that
                # says so, with the traceback in the log, instead of a dropped connection - unless the answer began
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[strata] 400 malformed request ({type(e).__name__}: {e}):\n" + traceback.format_exc(),
                      flush=True)
                body = {"error": {"type": "invalid_request_error",
                                  "message": f"the request is malformed ({type(e).__name__}: {e})"}}
                self._json(400, _srv().responses_error_body(body["error"]["message"]) if path == "/v1/responses" else body)
            except _srv().EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, {"error": {"type": "server_error", "message": _srv().died_note(e)}})
            except _srv().EngineStuck as e:                         # an unload or restart that could not end the engine
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except (_srv().ClientGone, _srv().QueueCancelled):             # #1999: the client left while the request was prepared or queued
                self._note(outcome="disconnected")
            except (ConnectionError, TimeoutError):
                self._note(outcome="disconnected")
                raise                                        # as before #332: the server's own handling
            except _srv().BadBody:
                raise
            except Exception as e:
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[strata] 500 internal error ({type(e).__name__}: {e}):\n" + traceback.format_exc(), flush=True)
                self._note(error=f"{type(e).__name__}: {e}")
                message = f"internal server error ({type(e).__name__}: {e})"
                self._json(500, _srv().responses_error_body(message, "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": message}})
            finally:
                _stop_watch(self)
                if self.held is not None:
                    self.held.close()                        # #38: the model is free to switch
                if reserved:
                    if inference_owner is not None:
                        svc.release_inference(owner=inference_owner)
                    else:
                        svc.release_inference()
                svc.drop_embeddings()                        # the images' file of a request that never got to run()
                if self.cancel_event is not None:
                    with svc.status_lock:
                        svc.active_cancels.discard(self.cancel_event)
                record = self.record
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(_srv().time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = _srv().time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    svc.request_trace.record = None

        def _images(self, req):
            """POST /v1/images/generations (serve/images.py): one sd-cli job in the GPU's turn."""
            gen = svc.images
            if gen is None:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "images_not_set_up",
                                           "message": "image generation is not set up on this server (run setup "
                                                      "with --images qwen-image)"}})
                return
            job = _srv().images_api.parse_request(req, gen.cfg)        # ImageRequestError (a ValueError): 400
            svc.last_request_at = _srv().time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            print(f"[strata] image: {job['width']}x{job['height']}, n={job['n']}, {job['steps']} steps, "
                  f"seed {job['seed']}", flush=True)
            try:
                with _srv().images_api.gpu_turn(svc, gen, job, cancel) as policy:
                    images, figures = gen.run(job, cancel)
            except _srv().images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "image_generation_failed",
                                           "message": str(e)}})
                return
            figures["gpu_policy"] = policy
            print(f"[strata] image done in {figures['seconds']:.1f} s ({policy})", flush=True)
            host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            self._json(200, gen.response(images, job, figures, f"{scheme}://{host}"))

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            _srv().refresh_minicpmo_state(svc)
            if svc.has_mtp and not _srv().request_asks_sampling(svc.shared, svc.sampling_defaults):
                card_defaults = {}
            elif getattr(svc, "minicpmo", False):
                card_defaults = {} if _srv().asks_greedy(svc.shared, svc.sampling_defaults) else _srv().minicpmo_sampling(False)
            else:
                card_defaults = _srv().model_card_sampling(
                    svc.model_arch, True, greedy=_srv().asks_greedy(svc.shared, svc.sampling_defaults),
                )
            defaults = {**card_defaults,
                        **svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),   # #1004: the batch slots
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "reasoning_effort": svc.reasoning_effort_info(),
                     "modalities": {"vision": svc.has_vision()}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "PolyStrata " + str(version)
            self._json(200, props)

        def _control_body(self) -> bool:
            """Consume the unused control body before replying/closing (Windows otherwise sends a TCP reset)."""
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(2.0)
                    self._read_chunked(65536, keep=False)
                except _srv().BadBody as e:
                    self.close_connection = True
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self.close_connection = True
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            length = int(getattr(self, "_content_length", 0))
            if not 0 <= length <= 65536:
                self.close_connection = True
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                complete = len(self.rfile.read(length)) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True                    # nothing left for the drain to wait for (#594)
            if not complete:
                self.close_connection = True
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _models_post(self, path):
            """POST /api/models/load {"model": name}: switch to that model (Service.switch_model).
            POST /api/models/unload: stop the one that is loaded; the next request, or a load, starts it again."""
            if self._chunked():
                self.close_connection = True
                self._json(400, {"error": {"message": "chunked Transfer-Encoding is not supported on this route"}})
                return
            length = int(getattr(self, "_content_length", 0))
            if not 0 <= length <= 65536:
                self.close_connection = True
                self._json(400, {"error": {"message": "send a JSON object of at most 64 KiB"}})
                return
            if not self._own_page("the model can be switched"):
                return
            self.body_read = True
            raw = self.rfile.read(length) if length else b""
            try:
                req = json.loads(raw or b"{}")
                if not isinstance(req, dict):
                    raise ValueError
            except ValueError:
                self._json(400, {"error": {"message": "send a JSON object"}})
                return
            if path.endswith("/unload"):
                try:
                    r = svc.unload()
                except _srv().EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            name = req.get("model")
            if not isinstance(name, str) or not name.strip():
                self._json(400, {"error": {"message": 'send {"model": "<name>"}; GET /api/models lists the names'}})
                return
            try:
                self._json(200, {"status": "loaded", "model": svc.switch_model(name)})
            except KeyError:
                self._json(404, {"error": {"message": f"no model named {name!r}",
                                           "models": [e["id"] for e in svc.models()]}})
            except _srv().ModelBusy as e:
                self._json(409, {"error": {"type": "busy", "message": str(e)}})
            except ValueError as e:
                self._json(422, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except (_srv().SwitchFailed, _srv().GpuBusy, _srv().EngineStuck, RuntimeError, OSError) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what} only from PolyStrata's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _config_get(self):
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                cfg = _srv().runconfig.load(svc.config_path)
            except (OSError, ValueError) as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be read: {e}"}})
                return
            self._json(200, _srv().runconfig.view(cfg, svc.config_path))

        def _config_post(self):
            """#564: change a few documented keys of the run config - JSON from PolyStrata's own page only, as
            /settings (the key is checked before); every other key of the file stays as it is."""
            body = self._body()
            if not self._own_page("the run config can be changed"):
                return
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                req = json.loads(body or b"{}")
                with svc.config_lock:
                    cfg = _srv().runconfig.load(svc.config_path)
                    new, changed = _srv().runconfig.apply(cfg, req.get("set") if isinstance(req, dict) else None)
                    if changed:
                        bak = _srv().runconfig.save(svc.config_path, new)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be written: {e}"}})
                return
            if changed:
                print(f"[strata] the Settings view changed {', '.join(changed)} in {Path(svc.config_path).name} "
                      f"(the earlier file: {bak.name}); used from the next start", flush=True)
            self._json(200, {**_srv().runconfig.view(new, svc.config_path), "changed": changed})
        def _foreign_origin(self) -> bool:
            """A web page of another origin sent this.  The Origin must be this server's own address (host and port),
            or an origin the config trusts (trusted_origins: the web app behind a reverse proxy or tunnel); no Origin
            is a client that is no browser.  Headers a proxy adds (X-Forwarded-*, CF-Ray, CF-Connecting-IP) prove
            nothing about the page that sent the request, so they open nothing."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                origin not in svc.trusted_origins

        def _is_loopback_client(self) -> bool:
            if self._foreign_origin():
                return False
            headers = getattr(self, "headers", None)
            if headers is not None:
                for hdr in ("X-Forwarded-For", "Forwarded", "CF-Connecting-IP", "X-Real-IP", "Via", "True-Client-IP"):
                    val = _srv().vision_preencode._header(headers, hdr)
                    if val is not None and str(val).strip():
                        return False
            addr = (getattr(self, "client_address", None) or ("",))[0]
            if not isinstance(addr, str) or not addr:
                return False
            host = addr.split("%", 1)[0].strip()
            if host in ("localhost", "127.0.0.1", "::1"):
                return True
            try:
                ip = ipaddress.ip_address(host)
                mapped = getattr(ip, "ipv4_mapped", None)
                if mapped is not None:
                    ip = mapped
                return bool(ip.is_loopback)
            except ValueError:
                return False

        def _require_vision_shm_access(self) -> bool:
            if not self._is_loopback_client():
                self._json(403, {"error": {"type": "forbidden",
                                           "message": "vision_shm is only permitted from authenticated loopback sessions"}})
                return False
            if not getattr(svc, "api_key", ""):
                self._json(403, {"error": {"type": "forbidden",
                                           "message": "vision_shm requires --api-key"}})
                return False
            if not _srv().shm_enabled() or not _srv().shm_available():
                raise ValueError("vision_shm is unavailable")
            return True

        def _prefetch_vision_shm(self, messages) -> dict[str, bytes] | None:
            shm_urls = [src for src in _srv().images_of(messages) if isinstance(src, str) and src.startswith("vision_shm://")]
            headers = getattr(self, "headers", None) or {}
            has_shm_hdr = _srv().vision_preencode._header(headers, "x-skydive-vision-shm") == "1"
            if not shm_urls and not has_shm_hdr:
                return {}
            if not self._require_vision_shm_access():
                return None
            out: dict[str, bytes] = {}
            by_key: dict[tuple[str, int, str], bytes] = {}
            total_bytes = 0
            for src in shm_urls:
                if src in out:
                    continue
                name, byte_len, fmt, _, _ = _srv().parse_vision_shm_url(src, max_bytes=_srv().vision_preencode.MAX_FRAME)
                canon = (name, byte_len, fmt)
                cached = by_key.get(canon)
                if cached is not None:
                    out[src] = cached
                    continue
                if len(by_key) >= _srv().MAX_PREFETCH_SHM_IMAGES:
                    raise ValueError("vision_shm image count budget exceeded")
                if total_bytes + byte_len > _srv().MAX_PREFETCH_SHM_BYTES:
                    raise ValueError("vision_shm total byte budget exceeded")
                raw_bytes = _srv().read_input_shm_bytes(name, byte_len, expected_fmt=fmt, max_bytes=_srv().vision_preencode.MAX_FRAME)
                by_key[canon] = raw_bytes
                total_bytes += len(raw_bytes)
                out[src] = raw_bytes
            return out

        def _no_local_images(self, messages, allowed_refs: dict[str, bytes] | None = None):
            """Local filesystem image paths are disabled over the HTTP API by default (even for non-browser clients
            that omit Origin) so an HTTP caller cannot read or probe arbitrary files on this computer.  Foreign
            origins are always refused.  When explicitly opted in via svc.image_dirs (--allow-image-dir /
            allow_image_dirs), same-origin, trusted-origin, and non-browser clients may reference regular files
            strictly inside those resolved directories.  data:, http(s)://, strata-tool-media:, vision_shm://, and
            request-hydrated linger-blob:// references pass here (http(s) URLs are SSRF-checked in Vision.download;
            strata-tool-media: is confined to mcp.media_dir; vision_shm:// is gated by _prefetch_vision_shm to
            authenticated loopback requests; linger-blob:// passes only when hydrated into allowed_refs for this
            authenticated request).  Raises ValueError (HTTP 400)."""
            srv = _srv()
            foreign = self._foreign_origin()
            allowed_dirs = None
            for src in srv.images_of(messages):
                if srv._is_data_url(src) or srv._is_http_url(src):
                    continue
                if allowed_refs and src in allowed_refs and not foreign:
                    continue
                if (srv._is_tool_media_ref(src) or srv._is_vision_shm_url(src)) and not foreign:
                    continue
                if foreign:
                    raise ValueError("a web page of another origin cannot have a file on this computer read as an "
                                     "image: send it as a data: URL (or add the page's origin to the config's "
                                     "trusted_origins)")
                if not svc.image_dirs:
                    raise ValueError("local image file paths are disabled over the HTTP API: send a data: or "
                                     "http(s) URL (or opt in with --allow-image-dir / allow_image_dirs)")
                if allowed_dirs is None:
                    allowed_dirs = srv.image_dirs_of(svc.image_dirs)
                srv._validate_local_image_path(src, allowed_dirs=allowed_dirs)

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                              "message": 'the body must be {"defaults": {...}} to set them, '
                                                         'or {"defaults": null} to clear them'}})
                    return
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[strata] other apps now use the settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[strata] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            use_chunked = (getattr(self, "request_version", "") >= "HTTP/1.1") and not self.close_connection
            self._sse_chunked = use_chunked
            if not use_chunked:
                self.close_connection = True
            self._note(http_status=200)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            if use_chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self._cors()
            self.end_headers()
            # (#4271) a stuck write ends as OSError: disconnected.  The connection's own PEER_STALL_S deadline stays the
            # bound when it is the shorter one: one stall rule for every socket operation.
            limits = [x for x in (_srv().STREAM_WRITE_TIMEOUT_S, self.timeout) if x]     # self.timeout: PEER_STALL_S when the class was made
            if limits:
                try:
                    self.connection.settimeout(min(limits))
                except OSError:
                    pass

        def _sse_write(self, data: bytes) -> None:
            if not data:
                return
            if self._sse_chunked:
                self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
            else:
                self.wfile.write(data)

        def _sse_end(self) -> None:
            _stop_watch(self)
            if self._sse_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        def _capture(self, items, api):
            """Retain bounded input/output for the monitor without changing the API response (the items as they
            are when the monitor is off)."""
            if self.record is None:
                return items
            return self._captured(items, api)

        def _captured(self, items, api):
            record = self.record
            limit = MONITOR_CHARS
            with svc.status_lock:
                out_len = len(record.get("output") or "") + sum(
                    len(p) for p in (record.get("_output_parts") or ())
                )
                reas_len = len(record.get("reasoning") or "") + sum(
                    len(p) for p in (record.get("_reasoning_parts") or ())
                )
                out_trunc = bool(record.get("output_truncated"))
                reas_trunc = bool(record.get("reasoning_truncated"))
            out_trunc_pub = out_trunc
            reas_trunc_pub = reas_trunc
            out_pending: list[str] = []
            reas_pending: list[str] = []
            srv_mod = _srv()
            monotonic = srv_mod.time.monotonic
            last_flush = monotonic()
            flush_interval = 0.05
            raw_sse_batch = srv_mod._RAW_SSE_BATCH
            progress_ev = srv_mod._STRATA_PROGRESS_EVENT

            def _publish_pending(usage=None, timings=None) -> None:
                nonlocal out_trunc_pub, reas_trunc_pub, last_flush
                with svc.status_lock:
                    if out_pending:
                        parts = record.get("_output_parts")
                        if parts is None:
                            record["_output_parts"] = list(out_pending)
                        else:
                            parts.extend(out_pending)
                        out_pending.clear()
                    if out_trunc and not out_trunc_pub:
                        record["output_truncated"] = True
                        out_trunc_pub = True
                    if reas_pending:
                        parts = record.get("_reasoning_parts")
                        if parts is None:
                            record["_reasoning_parts"] = list(reas_pending)
                        else:
                            parts.extend(reas_pending)
                        reas_pending.clear()
                    if reas_trunc and not reas_trunc_pub:
                        record["reasoning_truncated"] = True
                        reas_trunc_pub = True
                    if usage:
                        record["usage"] = usage
                    if timings:
                        record["timings"] = timings
                last_flush = monotonic()

            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            if isinstance(item, tuple):
                                if len(item) == 2 and item[0] is progress_ev:
                                    yield item
                                    continue
                                if len(item) == 4 and item[0] is raw_sse_batch:
                                    field, joined = item[1], item[3]
                                    content = joined if field == "content" else ""
                                    reasoning = joined if field == "reasoning_content" else ""
                                    usage, timings = None, None
                                else:
                                    delta = item["choices"][0]["delta"]
                                    content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                                    usage, timings = item.get("usage"), item.get("timings")
                            else:
                                delta = item["choices"][0]["delta"]
                                content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                                usage, timings = item.get("usage"), item.get("timings")
                        elif api == "responses":
                            kind = item["type"]
                            content = item["delta"] if kind == "response.output_text.delta" else ""
                            reasoning = item["delta"] if kind == "response.reasoning_text.delta" else ""
                            usage, timings = (item.get("response") or {}).get("usage"), None
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None

                        if content:
                            if out_len >= limit:
                                out_trunc = True
                            else:
                                rem = limit - out_len
                                if len(content) > rem:
                                    out_pending.append(content[:rem])
                                    out_len = limit
                                    out_trunc = True
                                else:
                                    out_pending.append(content)
                                    out_len += len(content)
                        if reasoning:
                            if reas_len >= limit:
                                reas_trunc = True
                            else:
                                rem = limit - reas_len
                                if len(reasoning) > rem:
                                    reas_pending.append(reasoning[:rem])
                                    reas_len = limit
                                    reas_trunc = True
                                else:
                                    reas_pending.append(reasoning)
                                    reas_len += len(reasoning)

                        dirty = bool(
                            out_pending or reas_pending
                            or (out_trunc and not out_trunc_pub)
                            or (reas_trunc and not reas_trunc_pub)
                        )
                        if usage or timings:
                            _publish_pending(usage, timings)
                        elif dirty and (monotonic() - last_flush) >= flush_interval:
                            _publish_pending()
                    yield item
            finally:
                try:
                    close = getattr(items, "close", None)
                    if close is not None:
                        close()
                finally:
                    with svc.status_lock:
                        rec_out_parts = record.pop("_output_parts", None)
                        if rec_out_parts or out_pending:
                            pieces: list[str] = []
                            cur_out = record.get("output") or ""
                            if cur_out:
                                pieces.append(cur_out)
                            if rec_out_parts:
                                pieces.extend(rec_out_parts)
                            if out_pending:
                                pieces.extend(out_pending)
                                out_pending.clear()
                            record["output"] = "".join(pieces)
                        if out_trunc and not out_trunc_pub:
                            record["output_truncated"] = True
                        rec_reas_parts = record.pop("_reasoning_parts", None)
                        if rec_reas_parts or reas_pending:
                            pieces = []
                            cur_reas = record.get("reasoning") or ""
                            if cur_reas:
                                pieces.append(cur_reas)
                            if rec_reas_parts:
                                pieces.extend(rec_reas_parts)
                            if reas_pending:
                                pieces.extend(reas_pending)
                                reas_pending.clear()
                            record["reasoning"] = "".join(pieces)
                        if reas_trunc and not reas_trunc_pub:
                            record["reasoning_truncated"] = True

        def _hold_interactive(self):
            if self.cancel.is_set():
                raise _srv().ClientGone()
            self.held.enter_context(svc._interactive_preempt())

        def _openai(self, req, prefetched_frames: dict[str, bytes] | None = None):
            ephemeral_skip = getattr(self, "_ephemeral_skip", None)
            self._ephemeral_skip = None
            ephemeral_skip_reason, ephemeral_pin_name = ephemeral_skip if ephemeral_skip is not None else (None, None)
            def _pin_prefill_chunks(pin_info, model_override=None):
                cid = "chatcmpl-" + uuid.uuid4().hex[:24]
                created = int(_srv().time.time())
                model = model_override if model_override is not None else svc.model_for(req)
                if pin_info.get("skipped"):
                    usage = {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    }
                else:
                    usage = {
                        "prompt_tokens": pin_info["prompt_tokens"],
                        "completion_tokens": 0,
                        "total_tokens": pin_info["prompt_tokens"],
                        "prompt_tokens_details": {"cached_tokens": pin_info["cached_tokens"]},
                    }

                def pin_chunks():
                    yield {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                        "finish_reason": None}]}
                    yield {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                           "usage": usage, "strata_pin": pin_info}

                return self._capture(pin_chunks(), "openai")

            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            use_mcp = False
            constrained_spec = None
            validator = None
            chunks = None
            if ephemeral_skip_reason is not None:
                # Short-circuit before touching unlocked mutable `svc` state (`tok`, `shared`, `engine`, etc.)
                # when no ModelGate lease is held.
                raw_model = req.get("model")
                model_label = raw_model if isinstance(raw_model, str) and raw_model else (svc.model or "")
                pin_name = ephemeral_pin_name
                if pin_name is None:
                    spec = _srv().parse_strata_pin(req)
                    pin_name = spec["name"] if spec is not None else ""
                chunks = _pin_prefill_chunks({
                    "name": pin_name,
                    "tokens": 0,
                    "bytes": 0,
                    "resident": "cache",
                    "cached_tokens": 0,
                    "prompt_tokens": 0,
                    "prompt_ms": 0.0,
                    "pin_ms": 0.0,
                    "preempted": 0,
                    "skipped": True,
                    "reason": ephemeral_skip_reason,
                }, model_override=model_label)
            else:
                req = svc.with_shared(req, "openai")
                if isinstance(req, dict) and any(k in req for k in (*_srv()._GRAMMAR_KEYS, _srv().THINK_BUDGET_KEY)):
                    req = {k: v for k, v in req.items() if k not in (*_srv()._GRAMMAR_KEYS, _srv().THINK_BUDGET_KEY)}
                pin_spec = _srv().parse_strata_pin(req)
                _srv().bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
                messages, tools, kw = _srv().openai_to_messages(req)
                _srv().require_messages(messages)                # an empty conversation is a 400, as OpenAI answers it, not a reply to nothing
                self._no_local_images(messages, allowed_refs=prefetched_frames)
                prefetched_shm = self._prefetch_vision_shm(messages)
                if prefetched_shm is None:
                    return
                prefetched_images = {**(prefetched_frames or {}), **prefetched_shm}
                no_tools = _srv().tool_choice_of(req.get("tool_choice"))[0] == "none"
                prompt_tools = tools
                active_tools = None if no_tools else tools
                force = svc.force_text(_srv().forced_call(req.get("tool_choice"), active_tools))      # a bad value is a 400 before anything is sent
                messages, validator = _srv().prepare_format(req.get("response_format"), messages, with_tools=bool(prompt_tools))
                if validator is not None and req.get("strata_mcp"):
                    raise ValueError("structured response_format with MCP is not supported")
                if pin_spec is not None and pin_spec["resident"] == "cache":
                    skip_reason = None
                    if getattr(svc.engine, "starting", False):
                        skip_reason = "busy"
                    elif not svc.loaded():
                        skip_reason = "unloaded"
                    elif getattr(svc.engine, "max_context", 0) <= 0 and getattr(svc.engine, "known_ctx", 0) <= 0:
                        skip_reason = "busy"
                    elif bool(pin_spec.get("require_transactional")) and not svc._engine_supports_ephemeral_transactional():
                        skip_reason = "unsupported"
                    if skip_reason is not None:
                        chunks = _pin_prefill_chunks({
                            "name": pin_spec["name"],
                            "tokens": 0,
                            "bytes": 0,
                            "resident": "cache",
                            "cached_tokens": 0,
                            "prompt_tokens": 0,
                            "prompt_ms": 0.0,
                            "pin_ms": 0.0,
                            "preempted": 0,
                            "skipped": True,
                            "reason": skip_reason,
                        })
                else:
                    svc.load()
                    self._begin_tokenizing(self.cancel)
            if chunks is None:
                limit_new = _srv().token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
                limit_old = _srv().token_limit(req.get("max_tokens"), "max_tokens")      # (both checked, whichever is used)
                max_req = max_new = limit_new or limit_old or 0                   # 0/-1: the rest
                # No cap of our own on the reply's length when logprobs are asked for: the reply is already bounded by
                # max_tokens (by the rest of the context when it is not sent), which is the only bound OpenAI and vLLM
                # put on it either.  A reply that is not streamed does hold every entry (its token, bytes and up to 20
                # alternatives) until it ends, so a long one holds a lot: streaming hands each entry out with its chunk.
                _srv().refuse_for_split(svc.engine, req)                 # (before the batch-slot rule below: its message would say to run without --parallel)
                if _srv().top_logprobs(req) is not None and _srv().batch_slots_on(svc.engine) and max_req != 1:
                    # --parallel/--batch: a slot's "BT <slot> <id>" lines carry no LP line, and the batched loop never
                    # calls emit_lp_line (src/program/generate.cpp); an admission -- a max_tokens 1 request -- is read
                    # as GEN 1, which does write them.  Past that one token a reply would hold entries for a prefix
                    # only, which a client cannot tell from the model's own answer, so the longer one is refused.
                    raise ValueError('logprobs is available with "parallel" (batch slots) only for max_tokens 1; '
                                     'run the server without "--parallel" for longer replies')
                n_vocab = len(getattr(svc.tok, "tokens", ())) or None
                if _srv().top_logprobs(req) is not None and n_vocab:
                    # emit_lp_line indexes the logits row with each named id as given, so an id past the vocabulary
                    # would read out of bounds: refused here, before anything is sent
                    bad = [i for i in _srv().allowed_ids(req) if i >= n_vocab]
                    if bad:
                        raise ValueError(f"allowed_token_ids: {bad[0]} is outside the vocabulary "
                                         f"(0..{n_vocab - 1})")
                _srv().bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
                use_mcp = (not no_tools) and req.get("strata_mcp") is True and svc.mcp is not None      # the request's opt-in (serve/mcp.py)
                own = {t.get("name") for t in active_tools or [] if isinstance(t, dict)}   # #592: a second line of defence
                if use_mcp:
                    if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                        return
                    svc.mcp.wait(10)                                  # servers still starting (only right after start)
                    extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                    use_mcp = bool(extra)
                    prompt_tools = active_tools = (active_tools or []) + extra or None
                if force and use_mcp:
                    raise ValueError("a forced tool_choice with MCP tools is not supported")
                svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
                _srv().validate_script_filter(req.get("script_filter"))
                _srv().validate_thinking_max_codeblocks(req.get("thinking_max_codeblocks"))
                _srv().stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
                _srv().check_request_sampling(req)                       # ... and a sampling field of the wrong type
                ids, thinking, max_new = svc.prepare(
                    messages, prompt_tools, kw, max_new, force=force, req=req, cancel=cancel,
                    prefetched_images=prefetched_images,
                )
                decision = getattr(cancel, "_strata_decision", None)
                if decision is not None:
                    if (getattr(svc.engine, "info", None) or {}).get("decision") != 1 or max_new != 1:
                        raise _srv().decision_api.DecisionError("a decision-enabled strata-poly engine is required")
                    decision.configure_calibration(svc.decision_calibration())
                    decision.bind(svc.tok)
                    if decision.stable and svc.engine.info.get("decision_stable") != 1:
                        raise _srv().decision_api.DecisionError("stable_field requires stable decision support")
                    if decision.field is not None:
                        if svc.engine.info.get("decision_kv") != 1:
                            raise _srv().decision_api.DecisionError(
                                "decision KV requires an updated engine, --shared-prefix-mib and >=3 checkpoints")
                        ids = decision.checkpoints(svc.tok, ids)
                    else:
                        ids = decision.append_prefix(svc.tok, ids)
                pin_resolved = req.pop("_strata_pin_resolved", None)
                if pin_resolved is not None:
                    self._end_tokenizing(cancel)
                _srv()._debug_req("openai", req, messages, prompt_tools, max_new, thinking, len(ids))
                if pin_resolved is not None and pin_resolved["prefill_only"]:
                    pin_info = svc.pin_prefix(
                        pin_resolved["name"], pin_resolved["prefix_ids"],
                        resident=pin_resolved["resident"], cancel=cancel,
                        require_transactional=bool(pin_resolved.get("require_transactional")),
                    )
                    chunks = _pin_prefill_chunks(pin_info)
                else:
                    pin_info = None
                    if pin_resolved is not None:
                        pin_info = svc.pin_prefix(
                            pin_resolved["name"], pin_resolved["prefix_ids"],
                            resident=pin_resolved["resident"], cancel=cancel,
                            require_transactional=bool(pin_resolved.get("require_transactional")),
                        )
                    # An inline pin must finish first. Keep preemption through compilation, SSE headers
                    # and the last chunk, including the gap before the lazy run() iterator starts.
                    self._hold_interactive()
                    if validator is not None and not active_tools and not use_mcp:
                        constrained_spec = svc.prepare_constrained_grammar(validator, ids=ids, thinking=thinking, cancel=cancel)
                        if constrained_spec is not None:
                            req = {**req, _srv().GRAMMAR_SPEC_KEY: constrained_spec}
                    elif validator is None and active_tools and not use_mcp:
                        tool_spec = svc.prepare_tool_call_grammar(active_tools, ids=ids, thinking=thinking, cancel=cancel, req=req)
                        if tool_spec is not None:
                            tids = svc._tool_call_token_ids()
                            if tids is not None:
                                req = {**req, _srv().GRAMMAR_SPEC_KEY: tool_spec, _srv().GRAMMAR_TOOL_KEY: f"{tids[0]}:{tids[1]}"}
                    run = _srv().run_with_mcp(svc, svc.mcp, messages, active_tools, kw, ids, thinking, max_new, max_req, req, cancel,
                                       {t["name"] for t in extra}) if use_mcp else None
                    raw_progress_hdr = (self.headers.get("X-Strata-Progress") or "").strip().lower()
                    if req.get("stream") and raw_progress_hdr in ("1", "true"):
                        cancel._strata_progress = _srv()._StrataProgressTracker()
                    base_chunks = _srv().openai_chunks(svc, req, ids, thinking, active_tools, max_new, cancel, run=run, force=force,
                                                suppress_tools=no_tools)
                    if pin_info is not None:
                        def with_pin(src):
                            for c in src:
                                if isinstance(c, dict) and c.get("usage") is not None:
                                    c = {**c, "strata_pin": pin_info}
                                yield c
                        base_chunks = with_pin(base_chunks)
                    chunks = base_chunks
                    if validator is not None and (constrained_spec is None or not req.get("stream")):
                        chunks = _srv().structured_chunks(chunks, validator)
                    chunks = self._capture(chunks, "openai")
            if not req.get("stream"):
                result = _srv().openai_collect(chunks)
                decision = getattr(cancel, "_strata_decision", None)
                if decision is not None and decision.needs_second_step():
                    ids2 = decision.begin_second_step(ids)
                    chunks2 = _srv().openai_chunks(svc, req, ids2, thinking, active_tools, max_new, cancel, run=None,
                                            force=force, suppress_tools=no_tools)
                    chunks2 = self._capture(chunks2, "openai")
                    result2 = _srv().openai_collect(chunks2)
                    return self._json(200, decision.response(result, result2))
                return self._json(200, decision.response(result) if decision is not None else result)
            self._sse()
            # OpenAI's streaming contract: with "stream_options": {"include_usage": true} the usage rides in its own
            # last chunk, "choices": []. Clients and gateways read it there (LiteLLM ignores a usage that sits on the
            # finish_reason chunk and recounts the tokens itself, too low). Without the option the chunk is unchanged.
            # A value that is not an object is ignored (the spec allows an object or null): an exception here, after the
            # headers are out, would end the stream with an empty 200.
            stream_options = req.get("stream_options")
            split_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))
            fast_ext = _srv()._fast_stream()
            plain_state: list = []
            if (
                ephemeral_skip_reason is None
                and fast_ext is not None
                and _srv()._fast_sse_batch_enabled()
                and (validator is None or constrained_spec is not None)
                and not use_mcp
                and _srv().top_logprobs(req) is None
            ):
                cancel._strata_sse_fast = {"ext": fast_ext, "opened": False, "prefixes": None, "suffix": None}
            try:
                for c in chunks:
                    if c is None:
                        self._sse_write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    elif isinstance(c, tuple) and len(c) == 2 and c[0] is _srv()._STRATA_PROGRESS_EVENT:
                        self._sse_write(
                            b"event: strata_progress\ndata: "
                            + _SSE_JSON_ENCODE({"strata_progress": c[1]}).encode()
                            + b"\n\n"
                        )
                    elif isinstance(c, tuple) and len(c) == 4 and c[0] is _srv()._RAW_SSE_BATCH:
                        self._sse_write(c[2])
                    elif split_usage and c.get("usage") is not None:
                        head = {k: v for k, v in c.items() if k != "usage"}
                        tail = {"id": c["id"], "object": c["object"], "created": c["created"], "model": c["model"],
                                "choices": [], "usage": c["usage"]}
                        for part in (head, tail):
                            self._sse_write(b"data: " + _SSE_JSON_ENCODE(part).encode() + b"\n\n")
                    else:
                        self._sse_write(_encode_openai_sse_chunk(c, plain_state, fast_ext))
                    self.wfile.flush()
                _stop_watch(self)
                self._sse_write(b"data: [DONE]\n\n")
                self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)           # client went away: stop the engine
                chunks.close()
            except _srv().EngineDied as e:                          # mid-stream: say so, then end the stream properly
                self._chat_failed(_srv().died_note(e))
            except _srv().QueueWaitExpired as e:
                self._chat_failed(str(e), "rate_limit_error", "queue_wait_timeout")
            except _srv().StructuredOutputError as e:
                self._chat_failed(str(e), "structured_output_failed", "structured_output_failed")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                self._chat_failed(str(e))   # headers are sent, so no 400 now
            except (_srv().GpuBusy, _srv().EngineStarting, _srv().EngineStuck, _srv().ModelBusy) as e:
                self._chat_failed(str(e))   # _post's handler would write HTTP into the stream's body
            except _srv().ClientGone:
                self.close_connection = True
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._chat_failed(self._stream_crashed())
            finally:
                cancel._strata_sse_fast = None
                cancel._strata_yield_batches = False
                cancel._strata_progress = None

        def _stream_crashed(self):
            """An unexpected error in a started stream: the traceback for the log, a plain sentence for the client."""
            import traceback
            print("[strata] error in a started stream:\n" + traceback.format_exc(), flush=True)
            return "the server failed while answering; the server's log has the details"

        def _chat_failed(self, message, kind="server_error", code=None):
            """A chat stream that cannot finish: the error object, then [DONE] (#5633).  No chunk with a made-up
            finish_reason: "error" is outside OpenAI's list and strict clients reject the chunk; the OpenAI SDKs raise
            on the error object itself, and the web app reads it."""
            error = {"type": kind, **({"code": code} if code else {}), "message": message}
            self._note(error=error)
            _stop_watch(self)
            try:
                write = self._sse_write if getattr(self, "_sse_chunked", False) else self.wfile.write
                write(b"data: " + json.dumps({"error": error}).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
                if getattr(self, "_sse_chunked", False):
                    self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")

        def _responses_ready(self, req, events):
            """Send a finished Responses result that did not run on the engine."""
            if not req.get("stream"):
                return self._json(200, _srv().responses_api.collect(events))
            self._sse()
            _stop_watch(self)
            resp_state: list = []
            try:
                for e in events:
                    self._sse_write(_encode_responses_sse_event(e, resp_state))
                    self.wfile.flush()
                self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")

        def _responses(self, req):
            """#451: POST /v1/responses - OpenAI's Responses API, stateless (serve/responses.py), on the chat path.
            Errors use the Responses format; once the stream has started they arrive as a response.failed event."""
            try:
                title = (_srv().responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except _srv().ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            try:
                self._hold_interactive()
                prepared = self._responses_prepare(req, cancel)
                if prepared is None:
                    return
                ids, thinking, tools, max_new, asm, validator, req, force = prepared
            except _srv().ClientGone:
                self._note(outcome="disconnected")
                return
            except _srv().ResponsesError as e:
                return self._json(e.status, e.body())
            except _srv().ModelBusy as e:
                return self._json(409, _srv().responses_error_body(str(e), "server_error", code="model_busy"))
            except _srv().QueueWaitExpired as e:
                return self._json(429, _srv().responses_error_body(str(e), "server_error", code="queue_wait_timeout"),
                                  retry_after=1)
            except (_srv().GpuBusy, _srv().EngineStarting, _srv().EngineStuck, _srv().EngineDied) as e:
                ra = getattr(e, "retry_after", None)         # #1997: as chat and messages (only GpuBusy carries one)
                return self._json(503, _srv().responses_error_body(str(e), "server_error", code="server_error"),
                                  headers={"Retry-After": int(ra)} if ra else None)

            def check(text, finish):
                return _srv().validated_json(text, validator, finish)

            def events():
                yield from asm.start()
                done = None
                no_tools = _srv().tool_choice_of(req.get("tool_choice"))[0] == "none"
                extra_run = (True, False, True) if no_tools else ()
                for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force, *extra_run):
                    if kind == "ping":
                        yield None
                    elif kind == "event":
                        yield from asm.feed(x)
                    elif kind == "done":
                        done = x
                        if x.get("timings"):
                            self._note(timings=x["timings"])    # the monitor's speed, as for Anthropic
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    # Assembler normally releases a length-limited answer as incomplete without
                    # checking it. A non-streaming constrained client still needs a valid object.
                    if (validator is not None and _srv().GRAMMAR_SPEC_KEY in req
                            and not req.get("stream") and done["finish"] == "length"):
                        check("".join(asm.json_text), done["finish"])
                    yield from asm.finish(done, check)
                elif cancel.is_set() or (done or {}).get("finish") == "cancel":
                    # no final event exists: collect() must not read the last delta as the answer, a stream must not
                    # end without response.failed.  Cancelled by cancel_owned_requests, or by a client that left
                    if svc.draining:
                        raise _srv().ServerStopping("this instance is draining; retry against the next instance")
                    raise _srv().ClientGone()
            items = self._capture(events(), "responses")
            if not req.get("stream"):
                try:
                    result = _srv().responses_api.collect(items)
                except _srv().StructuredOutputError as e:
                    return self._json(502, _srv().responses_error_body(str(e), "server_error",
                                                                code="structured_output_failed"))
                except _srv().QueueWaitExpired as e:
                    return self._json(429, _srv().responses_error_body(str(e), "server_error",
                                                                code="queue_wait_timeout"), retry_after=1)
                except _srv().ServerStopping as e:                  # as a request refused while draining
                    return self._json(503, _srv().responses_error_body(str(e), "server_error", code="server_draining"),
                                      retry_after=1)
                except _srv().EngineDied as e:
                    return self._json(503, _srv().responses_error_body(_srv().died_note(e), "server_error",
                                                                code="server_error"))
                except _srv().EngineNonFinite as e:                 # #879, twice: not the request's fault
                    return self._json(503, _srv().responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine's ERR line
                    return self._json(500, _srv().responses_error_body(str(e), "server_error", code="server_error"))
                return self._json(200, result)
            self._sse()
            last = _srv().time.monotonic()
            resp_state: list = []

            def send(e):
                self._sse_write(_encode_responses_sse_event(e, resp_state))

            try:
                for e in items:
                    if e is None:
                        # Codex's idle timeout (5 minutes by default) counts events, not SSE comments: while a long
                        # prompt is read, a response.in_progress every 15 s tells it the server is still working
                        if _srv().time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = _srv().time.monotonic()
                        else:
                            self._sse_write(b": keep-alive\n\n")
                    else:
                        if e.get("type") in ("response.completed", "response.incomplete", "response.failed"):
                            _stop_watch(self)
                        send(e)
                        last = _srv().time.monotonic()
                    self.wfile.flush()
                self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)           # client went away: stop the engine
                items.close()
            except _srv().EngineDied as e:                          # mid-stream: response.failed, then the stream ends
                self._responses_failed(asm, _srv().died_note(e), "server_error", send)
            except _srv().ServerStopping as e:                      # server_error: ResponseErrorCode is a closed list
                self._responses_failed(asm, str(e), "server_error", send)
            except _srv().QueueWaitExpired as e:
                self._responses_failed(asm, str(e), "queue_wait_timeout", send)
            except _srv().StructuredOutputError as e:
                self._responses_failed(asm, str(e), "structured_output_failed", send)
            except ValueError as e:                          # the engine's ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)
            except (_srv().GpuBusy, _srv().EngineStarting, _srv().EngineStuck, _srv().ModelBusy) as e:   # _post would write HTTP into the stream's body
                self._responses_failed(asm, str(e), "server_error", send)
            except _srv().ClientGone:
                self.close_connection = True
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._responses_failed(asm, self._stream_crashed(), "server_error", send)

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            self._note(error=e["response"]["error"])
            _stop_watch(self)
            try:
                send(e)
                self.wfile.flush()
                self._sse_end()
            except OSError:
                self.close_connection = True

        def _responses_prepare(self, req, cancel=None):
            _srv().responses_api.check_request(req)
            internal_keys = ("_strata_effort_defaulted", *_srv()._GRAMMAR_KEYS, _srv().THINK_BUDGET_KEY)
            if isinstance(req, dict) and any(k in req for k in internal_keys):
                req = {k: v for k, v in req.items() if k not in internal_keys}
            messages = _srv().responses_api.input_messages(req)
            no_tools = _srv().tool_choice_of(req.get("tool_choice"))[0] == "none"
            prompt_tools, names, skipped = _srv().responses_api.request_tools(req, keep_none=True)
            tools = None if no_tools else prompt_tools
            force = svc.force_text(_srv().forced_call(req.get("tool_choice"), tools))   # "required" / {"type": "function", "name": N}
            kw = _srv().responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()})
            try:
                self._no_local_images(messages)              # as on the chat route: no file read for a foreign page
                prefetched_shm = self._prefetch_vision_shm(messages)
            except ValueError as e:
                raise _srv().ResponsesError(str(e), "input") from None
            if prefetched_shm is None:
                return None
            try:
                messages, validator = _srv().prepare_format(_srv().responses_api.text_format(req), messages, with_tools=bool(prompt_tools))
            except ValueError as e:
                raise _srv().ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            noted = svc.__dict__.setdefault("hosted_tools_noted", set())   # said once per tool, not per request
            if set(skipped) - noted:
                print(f"[strata] /v1/responses: left out the hosted tools {', '.join(sorted(set(skipped) - noted))} "
                      f"(this server cannot run them)", flush=True)
                noted.update(skipped)
            if req.get("max_output_tokens") is None and "max_tokens" in svc.shared:   # the shared settings
                req = {**req, "max_output_tokens": svc.shared["max_tokens"]}
            try:
                svc.reasoning_budget(req)                    # a bad value is a 400 before anything is sent
                _srv().validate_script_filter(req.get("script_filter"))
                _srv().validate_thinking_max_codeblocks(req.get("thinking_max_codeblocks"))
            except ValueError as e:
                raise _srv().ResponsesError(str(e), str(e).partition(":")[0]) from None
            try:
                _srv().stop_strings(req)
            except ValueError as e:
                raise _srv().ResponsesError(str(e), "stop") from None
            try:
                _srv().check_request_sampling(req)                   # the request is also the sampling dict (see below)
            except ValueError as e:                           # its message starts with the field's name: the param
                raise _srv().ResponsesError(str(e), str(e).partition(":")[0]) from None
            svc.load()
            tok_cancel = cancel or self.cancel
            self._begin_tokenizing(tok_cancel)
            # #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt
            # starts as the cached one did; the parser and the response keep the request's own tools
            shown = _srv().responses_api.prompt_tools(req, prompt_tools) if svc.codex_compaction_cache else prompt_tools
            try:
                try:
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, int(req.get("max_output_tokens") or 0), force=force,
                                                          req=req, cancel=tok_cancel, prefetched_images=prefetched_shm)
                except ValueError:
                    if shown is prompt_tools:
                        raise
                    shown = prompt_tools                     # too long with the kept tools: the request as sent
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, int(req.get("max_output_tokens") or 0), force=force,
                                                          req=req, cancel=tok_cancel, prefetched_images=prefetched_shm)
            except _srv().ResponsesError:
                raise
            except ValueError as e:                          # too long for the context, an image without vision
                raise _srv().ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            if svc.codex_compaction_cache:
                _srv().responses_api.prompt_made(req, shown)
            _srv()._debug_req("responses", req, messages, prompt_tools, max_new, thinking, len(ids))
            # #4621 / #1917: what the client's own tool_search returned in THIS request's input is declared in the
            # conversation where the search answered; after the prompt is made (so its start, and the conversation
            # cache, stay as they were) the parser and the response accept exactly those names as declared - never a
            # guessed one.  tool_choice "none" (tools None) hides the found tools too.
            found, found_names = _srv().responses_api.client_found_tools(req)
            if tools is not None and found:
                tools = tools + [t for t in found if t["name"] not in names]
                names = {**found_names, **names}
            constrained_spec = None
            tool_grammar_spec = None
            if validator is not None and not tools:
                constrained_spec = svc.prepare_constrained_grammar(validator, ids=ids, thinking=thinking, cancel=cancel)
            elif validator is None and tools:
                tool_grammar_spec = svc.prepare_tool_call_grammar(tools, ids=ids, thinking=thinking, cancel=cancel, req=req)
            if constrained_spec is not None:
                req = {**req, _srv().GRAMMAR_SPEC_KEY: constrained_spec}
            elif tool_grammar_spec is not None:
                tids = svc._tool_call_token_ids()
                if tids is not None:
                    req = {**req, _srv().GRAMMAR_SPEC_KEY: tool_grammar_spec, _srv().GRAMMAR_TOOL_KEY: f"{tids[0]}:{tids[1]}"}
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = _srv().responses_api.Assembler(req, svc.model_for(req), len(ids), names,
                                          "reasoning.encrypted_content" in include,
                                          validator is not None and (constrained_spec is None or not req.get("stream")))
            # the request is also the sampling dict, as on the chat path (temperature, top_p, top_k, seed, ...)
            return ids, thinking, tools, max_new, asm, validator, req, force

        def _count_tokens(self, req):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run."""
            counter = svc.counter_for(req.get("model"))     # #38: another installed model's, its engine not started
            req = counter.with_shared(req, "anthropic")
            messages, tools, kw = _srv().anthropic_to_messages(req, counter.anthropic_think_unasked)
            _srv().stop_strings(req)                                 # the same 400 as the request itself would get
            _srv().check_request_sampling(req)                       # ... likewise a sampling field of the wrong type
            self._json(200, {"input_tokens": len(counter.encode_prompt(messages, tools, kw, store=False))})

        def _anthropic(self, req):
            svc.load()
            self._begin_tokenizing(self.cancel)
            req = svc.with_shared(req, "anthropic")
            if isinstance(req, dict) and any(k in req for k in (*_srv()._GRAMMAR_KEYS, _srv().THINK_BUDGET_KEY)):
                req = {k: v for k, v in req.items() if k not in (*_srv()._GRAMMAR_KEYS, _srv().THINK_BUDGET_KEY)}
            messages, tools, kw = _srv().anthropic_to_messages(req, svc.anthropic_think_unasked)
            self._no_local_images(messages)
            prefetched_shm = self._prefetch_vision_shm(messages)
            if prefetched_shm is None:
                return
            callable_tools, deferred = _srv().anthropic_tools(req)     # #4663: the deferred tools are callable, unlisted
            no_tools = _srv().tool_choice_of(req.get("tool_choice"))[0] == "none"
            prompt_tools = tools
            if no_tools:
                callable_tools, deferred = None, False
            force = svc.force_text(_srv().forced_call(req.get("tool_choice"), None if no_tools else prompt_tools, callable_tools))   # "any" / {"type": "tool", "name": N}
            max_new = _srv().token_limit(req.get("max_tokens"), "max_tokens") or 0   # 0/-1: the rest of the context
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            _srv().validate_script_filter(req.get("script_filter"))
            _srv().validate_thinking_max_codeblocks(req.get("thinking_max_codeblocks"))
            _srv().stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            _srv().check_request_sampling(req)                       # ... and a sampling field of the wrong type
            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            cache_marks: list[int] = []
            try:
                ids, thinking, max_new = svc.prepare(
                    messages, prompt_tools, kw, max_new, force=force, req=req, cancel=cancel,
                    anthropic_req=req, cache_marks_out=cache_marks, prefetched_images=prefetched_shm,
                )
            except _srv().ContextOverflow as e:
                raise ValueError(e.anthropic_text()) from None       # #4838: Anthropic's own wording first, PolyStrata's sentence after it
            # #6460: Claude Code's auto-compaction summary omits `thinking` and runs near the context limit. Under the
            # default `"anthropic_thinking": "model"`, unasked thinking can burn the little remaining output room and
            # produce an empty summary ("summarization produced empty response"). Disable unasked thinking when the
            # request did not ask for thinking/effort/budget and the prompt is near the context ceiling.
            req_effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
            asked_thinking = (req.get("thinking") is not None or bool(req_effort)
                              or any(req.get(k) is not None for k in _srv()._REASONING_BUDGET_KEYS))
            ctx_limit = int(getattr(svc.engine, "max_context", 0) or 0)
            req_max = _srv().token_limit(req.get("max_tokens"), "max_tokens") or 0
            near_limit = bool(ctx_limit >= 32768 and len(ids) >= int(ctx_limit * 0.85))
            if thinking and not asked_thinking and near_limit and kw.get("enable_thinking") is not False:
                kw_no_think = {**kw, "enable_thinking": False}
                cache_marks.clear()
                try:
                    ids, thinking, max_new = svc.prepare(
                        messages, prompt_tools, kw_no_think, req_max, force=force, req=req, cancel=cancel,
                        anthropic_req=req, cache_marks_out=cache_marks, prefetched_images=prefetched_shm,
                    )
                except _srv().ContextOverflow as e:
                    raise ValueError(e.anthropic_text()) from None
            _srv()._debug_req("anthropic", req, messages, prompt_tools, max_new, thinking, len(ids))
            self._hold_interactive()
            run_req = req
            if callable_tools and not deferred:
                tool_grammar_spec = svc.prepare_tool_call_grammar(
                    callable_tools, ids=ids, thinking=thinking, cancel=cancel, deferred=deferred, req=req,
                )
                if tool_grammar_spec is not None:
                    tids = svc._tool_call_token_ids()
                    if tids is not None:
                        run_req = {**req, _srv().GRAMMAR_SPEC_KEY: tool_grammar_spec, _srv().GRAMMAR_TOOL_KEY: f"{tids[0]}:{tids[1]}"}
            events = _srv().anthropic_events(svc, run_req, ids, thinking, callable_tools, max_new, cancel, force=force,
                                      deferred=deferred, note=self._note, suppress_tools=no_tools,
                                      cache_marks=cache_marks)
            events = self._capture(events, "anthropic")
            if not req.get("stream"):
                return self._json(200, _srv().anthropic_collect(events))
            self._sse()
            anth_state: list = []
            try:
                for item in events:
                    if item is None:
                        self._sse_write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        if name == "message_stop":
                            _stop_watch(self)
                        self._sse_write(_encode_anthropic_sse_event(name, e, anth_state))
                    self.wfile.flush()
                self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)
                events.close()
            except _srv().EngineDied as e:                          # mid-stream: Anthropic's error event
                self._anthropic_failed(_srv().died_note(e), "api_error")
            except _srv().QueueWaitExpired as e:
                self._anthropic_failed(str(e), "rate_limit_error", code="queue_wait_timeout")
            except ValueError as e:                          # the engine's ERR after the stream started
                self._anthropic_failed(str(e), "api_error")
            except (_srv().GpuBusy, _srv().EngineStarting, _srv().EngineStuck, _srv().ModelBusy) as e:   # _post would write HTTP into the stream's body
                self._anthropic_failed(str(e), "overloaded_error" if isinstance(e, _srv().GpuBusy) else "api_error")
            except _srv().ClientGone:
                self.close_connection = True
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._anthropic_failed(self._stream_crashed(), "api_error")

        def _anthropic_failed(self, message, kind, code=None):
            error = {"type": kind, **({"code": code} if code else {}), "message": message}
            err = {"type": "error", "error": error}
            self._note(error=err["error"])
            _stop_watch(self)
            try:
                write = self._sse_write if getattr(self, "_sse_chunked", False) else self.wfile.write
                write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
                self.wfile.flush()
                if getattr(self, "_sse_chunked", False):
                    self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")

    return Handler
