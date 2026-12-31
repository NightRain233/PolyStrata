#!/usr/bin/env python3
"""Minimal polystrata.v1 native client: 0x01/0x02 binary uplink, 0x11 24 kHz WAV downlink, tools & barge-in."""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import pathlib
import struct
import wave

import websockets

BIN_AUDIO_IN, BIN_VIDEO_IN, BIN_AUDIO_OUT = 0x01, 0x02, 0x11
TOOLS = [{
    "type": "function",
    "name": "get_local_time",
    "description": "Return the current local ISO timestamp.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}]


def run_tool(name: str, args: dict) -> dict:
    if name == "get_local_time":
        return {"iso": datetime.datetime.now().astimezone().isoformat()}
    return {"ok": True, "name": name, "arguments": args}


def _build_audio_chunks(pcm: bytes, unit_bytes: int = 32000) -> list[bytes]:
    """Split 16 kHz mono PCM16 into 1 s chunks, zero-padding any partial tail + 1 s trailing silence."""
    chunks: list[bytes] = []
    for off in range(0, len(pcm), unit_bytes):
        chunk = pcm[off : off + unit_bytes]
        if len(chunk) < unit_bytes:
            chunk = chunk + b"\x00" * (unit_bytes - len(chunk))
        chunks.append(chunk)
    chunks.append(b"\x00" * unit_bytes)
    return chunks


async def run(args: argparse.Namespace) -> None:
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    pcm_out = bytearray()
    has_t2w = spoke = saw_eos = pending_tool_reply = False
    final_audio_done = waiting_final_audio = barged = False
    min_done_unit = final_audio_unit = -1
    chunks = 0
    extra_commits = 0
    audio_chunks: list[bytes] = []
    audio_idx = 0
    if args.audio:
        with wave.open(args.audio, "rb") as wf:
            audio_chunks = _build_audio_chunks(wf.readframes(wf.getnframes()))
    prompt_sent = (args.prompt is None) or (not audio_chunks)

    async with websockets.connect(
        args.url, subprotocols=["polystrata.v1"], additional_headers=headers, max_size=8 << 20
    ) as ws:
        await ws.send(json.dumps({
            "type": "session.start",
            "input_mode": "omni" if args.image else ("audio" if args.audio else "text"),
            "system_prompt": args.system,
            "tools": ([] if args.audio and args.prompt is None else TOOLS),
            "async_acoustic": True,
        }))
        async for msg in ws:
            if isinstance(msg, bytes):
                if len(msg) >= 9 and msg[0] == BIN_AUDIO_OUT:
                    _tag, unit_idx, _seq = struct.unpack_from("<BII", msg, 0)
                    pcm_out.extend(msg[9:])
                    chunks += 1
                    if args.barge_in_chunks > 0 and not barged and chunks >= args.barge_in_chunks:
                        barged = True
                        await ws.send(json.dumps({"type": "control.barge_in", "played_ms": int(len(pcm_out) / 48.0)}))
                    elif unit_idx == final_audio_unit and unit_idx > min_done_unit:
                        final_audio_done = True
                        if waiting_final_audio and not pending_tool_reply:
                            await ws.send(json.dumps({"type": "session.close"}))
                            break
                continue

            ev = json.loads(msg)
            t = ev.get("type")
            if t == "session.ready":
                has_t2w = bool(ev.get("has_t2w"))
                if args.image:
                    await ws.send(bytes([BIN_VIDEO_IN]) + pathlib.Path(args.image).read_bytes())
                if audio_chunks:
                    await ws.send(bytes([BIN_AUDIO_IN]) + audio_chunks[0])
                    audio_idx = 1
                else:
                    prompt_text = args.prompt
                    if prompt_text is None:
                        prompt_text = "Describe what you see briefly." if args.image else "What time is it right now?"
                    await ws.send(json.dumps({"type": "input.text", "text": prompt_text}))
                    await ws.send(json.dumps({"type": "unit.commit"}))
            elif t == "text.delta" and ev.get("channel") == "speak":
                spoke = True
                print(ev.get("text", ""), end="", flush=True)
            elif t == "tool.call":
                res = run_tool(ev["name"], ev.get("arguments") or {})
                await ws.send(json.dumps({"type": "input.tool_result", "tool_call_id": ev["tool_call_id"], "content": res}))
                pending_tool_reply = True
                min_done_unit = max(min_done_unit, int(ev.get("unit_index", 0)))
                spoke = saw_eos = final_audio_done = waiting_final_audio = False
                final_audio_unit = -1
            elif t == "tts.audio" and ev.get("eos"):
                u = int(ev.get("unit_index", -1))
                if u > min_done_unit:
                    final_audio_unit = u
            elif t == "turn.eos":
                if int(ev.get("unit_index", 0)) > min_done_unit:
                    saw_eos = True
                    pending_tool_reply = False
            elif t == "barge_in.ack":
                await ws.send(json.dumps({"type": "session.close"}))
                break
            elif t == "unit.state":
                if not saw_eos and audio_idx < len(audio_chunks):
                    await ws.send(bytes([BIN_AUDIO_IN]) + audio_chunks[audio_idx])
                    audio_idx += 1
                elif not saw_eos and not prompt_sent:
                    prompt_sent = True
                    await ws.send(json.dumps({
                        "type": "unit.commit",
                        "text": args.prompt,
                        "force_unit": True,
                        "force_speak": True,
                    }))
                elif not saw_eos and audio_chunks and not spoke and not pending_tool_reply:
                    if extra_commits < 3:
                        extra_commits += 1
                        await ws.send(json.dumps({"type": "unit.commit", "force_unit": True, "force_speak": True}))
                    else:
                        await ws.send(json.dumps({"type": "session.close"}))
                        break
                elif saw_eos and not pending_tool_reply and int(ev.get("unit_index", 0)) > min_done_unit:
                    if not has_t2w or not spoke or final_audio_done or (not ev.get("acoustic_queued") and final_audio_unit < 0):
                        await ws.send(json.dumps({"type": "session.close"}))
                        break
                    waiting_final_audio = True
            elif t == "error":
                raise SystemExit(f"Native error [{ev.get('code')}]: {ev.get('message')}")

    print()
    if pcm_out:
        with wave.open(args.out, "wb") as wf:
            wf.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            wf.writeframes(pcm_out)
        print(f"Saved {len(pcm_out) / 48000:.2f}s (24 kHz PCM16) -> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Minimal polystrata.v1 native WebSocket client")
    ap.add_argument("--url", default="ws://127.0.0.1:8080/v1/realtime")
    ap.add_argument("--api-key", default=os.environ.get("POLYSTRATA_API_KEY") or os.environ.get("STRATA_API_KEY", ""))
    ap.add_argument("--system", default="You are a concise voice assistant. Use get_local_time when asked for the time.")
    ap.add_argument("--image", help="Optional JPEG frame sent via binary tag 0x02")
    ap.add_argument("--audio", help="Optional 16 kHz mono PCM16 WAV sent via binary tag 0x01")
    ap.add_argument("--prompt", default=None, help="Optional text prompt (auto-defaulted only when --audio is omitted)")
    ap.add_argument("--barge-in-chunks", type=int, default=0, help="Send control.barge_in after N 0x11 chunks")
    ap.add_argument("--out", default="reply_native.wav", help="Output 24 kHz WAV path")
    asyncio.run(run(ap.parse_args()))
