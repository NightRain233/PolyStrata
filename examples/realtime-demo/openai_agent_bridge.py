#!/usr/bin/env python3
"""~50-line OpenAI Realtime bridge: screen + voice -> local Agent tool -> spoken reply."""
import argparse, asyncio, base64, json, os, pathlib, subprocess, wave
import websockets

TOOL = {"type": "function", "name": "run_agent_task", "description": "Run a local agent or CLI task.", "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}}


def on_tool_call(name: str, args: dict) -> dict:
    """Replace this hook with your local CLI, MCP proxy, Claude Code, OpenClaw, or Linger HTTP endpoint."""
    task = str(args.get("task", "")).strip()
    if name == "run_agent_task" and task == "git status":
        return {"ok": True, "output": subprocess.check_output(["git", "status", "-sb"], text=True, timeout=10).strip()}
    return {"ok": True, "tool": name, "task": task, "note": "Wire your local agent runtime in on_tool_call()."}


async def run(url: str, api_key: str, image: str | None, audio: str | None, prompt: str, out: str) -> None:
    hdrs = {"OpenAI-Beta": "realtime=v1", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    pcm_out, waiting_tool, audio_pcm, audio_fmt = bytearray(), False, None, "pcm16"
    if audio:
        with wave.open(audio, "rb") as wf:
            audio_pcm, audio_fmt = wf.readframes(wf.getnframes()), ("pcm16_16k" if wf.getframerate() == 16000 else "pcm16")
    async with websockets.connect(url, additional_headers=hdrs, max_size=8 << 20) as ws:
        send = lambda obj: ws.send(json.dumps(obj))
        await ws.recv()  # session.created
        await send({"type": "session.update", "session": {"modalities": ["text", "audio"], "instructions": "You are a concise voice assistant. Use run_agent_task when asked to run a local task.", "input_audio_format": audio_fmt, "tools": [TOOL]}})
        if image: await send({"type": "input_image_buffer.append", "image": base64.b64encode(pathlib.Path(image).read_bytes()).decode()})
        if audio_pcm is not None:
            await send({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio_pcm).decode()})
            await send({"type": "input_audio_buffer.commit"})
        else:
            await send({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt}]}})
        await send({"type": "response.create"})
        async for raw in ws:
            t = (ev := json.loads(raw)).get("type")
            if t in ("response.audio_transcript.delta", "response.text.delta"): print(ev.get("delta", ""), end="", flush=True)
            elif t == "response.audio.delta": pcm_out.extend(base64.b64decode(ev.get("delta", "")))
            elif t == "response.function_call_arguments.done":
                waiting_tool, res = True, on_tool_call(ev["name"], json.loads(ev.get("arguments") or "{}"))
                await send({"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": ev["call_id"], "output": json.dumps(res)}})
                await send({"type": "response.create"})
            elif t == "response.done" and not waiting_tool: break
            elif t == "response.done": waiting_tool = False
            elif t == "error": raise SystemExit(f"Realtime error: {ev.get('error')}")
    print()
    if pcm_out:
        with wave.open(out, "wb") as wf:
            wf.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            wf.writeframes(pcm_out)
        print(f"Saved {len(pcm_out) / 48000:.2f}s spoken reply -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PolyStrata OpenAI Realtime local agent bridge")
    for flag, val in (("--url", "ws://127.0.0.1:8080/v1/realtime?model=MiniCPM-o-5_5"), ("--api-key", os.environ.get("POLYSTRATA_API_KEY") or os.environ.get("STRATA_API_KEY", "")), ("--image", None), ("--audio", None), ("--prompt", "Look at my screen and check git status using run_agent_task."), ("--out", "reply.wav")):
        ap.add_argument(flag, default=val)
    asyncio.run(run(**vars(ap.parse_args())))
