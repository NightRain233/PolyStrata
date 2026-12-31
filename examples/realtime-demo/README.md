# PolyStrata Realtime Demo

Standalone browser studio and minimal Python clients for MiniCPM-o 5.5 full-duplex sessions on `/v1/realtime`. Zero build step, zero npm packages, and completely separate from the PolyStrata Monitor.

## Browser Quickstart (3 steps)

1. Start PolyStrata with a MiniCPM-o 5.5 config (and companion `strata-omni` + `strata-vision` binaries):

   ```bash
   python3 terminal/serve/server.py --engine strata --config path/to/minicpmo55.json --port 8000
   ```

2. Serve this folder on loopback (`http://127.0.0.1:8088` satisfies PolyStrata's CSWSH Origin check without needing an API key):

   ```bash
   python3 -m http.server 8088 --directory examples/realtime-demo
   ```

3. Open **`http://127.0.0.1:8088`**, pick **OpenAI Realtime (compatible)** or **PolyStrata Native (`polystrata.v1`)**, click **Connect**, then toggle **Microphone** and **Share Screen (1 fps)**.

No microphone handy? Type into the quick text box at the bottom of the transcript panel and press **Send**. Click **Interrupt (Barge-In)** at any time to stop playback immediately and interrupt the current turn.

## Wiring Into Your Local Agent Runtime (`window.onToolCall`)

`demo.js` exposes a single async hook at the top of the file:

```js
window.onToolCall = async (name, args, meta) => {
  const res = await fetch("http://127.0.0.1:8787/tool", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, arguments: args, call_id: meta.callId }),
  });
  if (!res.ok) throw new Error(`Bridge HTTP ${res.status}`);
  return await res.json();
};
```

Edit that function in `demo.js` (or reassign `window.onToolCall` live in browser DevTools) to route model tool calls straight into your local MCP proxy, CLI runner, Claude Code, OpenClaw, or Linger endpoint. Whatever JSON-serializable object you return is automatically sent back as `function_call_output` (OpenAI mode) or `input.tool_result` (`polystrata.v1` mode), and the model speaks the result back.

## Python Examples

Install `websockets` (`pip install websockets`), then run:

- **OpenAI Realtime local Agent Runtime bridge (~50 lines):**

  ```bash
  python3 examples/realtime-demo/openai_agent_bridge.py \
    --image screen.jpg \
    --prompt "Look at my screen and check git status using run_agent_task." \
    --out reply.wav
  ```

- **Native `polystrata.v1` binary/JSON client (16 kHz PCM16 + JPEG uplink, 24 kHz WAV downlink):**

  ```bash
  python3 examples/realtime-demo/native_client.py \
    --image screen.jpg \
    --audio question_16k.wav \
    --out reply.wav
  ```

Pass `--api-key <key>` (or set `STRATA_API_KEY`) if the server runs with `--api-key`. See [docs/REALTIME.md](../../docs/REALTIME.md) for the full wire specification.
