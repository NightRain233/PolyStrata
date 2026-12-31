# PolyStrata Realtime Demo

Standalone browser studio and minimal Python clients for MiniCPM-o 5.5 full-duplex sessions on `/v1/realtime`. Zero build step, zero npm packages, and completely separate from the PolyStrata Monitor.

## Browser Quickstart (3 steps)

1. Start PolyStrata with MiniCPM-o 5.5 (default port `8080`; auto-detects companion vision projector, `audio/`, `tts/`, `token2wav-gguf/`, and `strata-omni`):

   ```bash
   # First time (downloads weights and configures strata-poly, strata-vision, and strata-omni):
   polystrata setup --family minicpmo --yes

   # Or serve a local MiniCPM-o 5.5 GGUF or model folder directly:
   polystrata serve /path/to/MiniCPM-o-5_5-Q4_K_M.gguf
   ```

   *Advanced / custom config:* you can also launch `server.py` directly with a hand-written JSON config:

   ```bash
   python3 terminal/serve/server.py --engine strata --config path/to/minicpmo55.json --port 8080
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

## Optional Local Agent Bridge (`agent_bridge.py`)

`agent_bridge.py` is a standalone, optional loopback-only HTTP bridge (pure Python 3.10+ stdlib) that matches the `POST http://127.0.0.1:8787/tool` shape above. PolyStrata does not start it automatically.

```bash
# Safe dry-run backend (no external CLI needed)
python3 examples/realtime-demo/agent_bridge.py --backend echo

# Or delegate to a local agent CLI inside a workspace
python3 examples/realtime-demo/agent_bridge.py --backend codex --cwd /path/to/repo --sandbox workspace-write --token YOUR_TOKEN
python3 examples/realtime-demo/agent_bridge.py --backend claude --cwd /path/to/repo --token YOUR_TOKEN
```

Key flags and endpoints:

- **Backends (`--backend`):** `echo` (default), `codex` (`codex exec --sandbox <mode> -C <cwd> <task>`), or `claude` (`claude -p <task>`). Subprocesses always run with `shell=False` and enforce `--timeout` (default `120` s) and `--max-output-bytes` (default `65536`). Requires Python 3.10+, and `--backend codex` requires `--cwd` to be inside a trusted Git directory (or pass `--skip-git-repo-check` for temporary folders).
- **Async by default:** `run_local_agent_task` spawns a background thread and returns `{"status": "started", "job_id": "...", ...}` immediately so voice playback does not stall. Poll `get_agent_task_status` (or `GET /jobs/<job_id>`) and list recent jobs with `list_agent_tasks` (or `GET /jobs`). Pass `--sync-default` or `"sync": true` to wait for completion inline.
- **Security:** Strictly rejects non-loopback `--host` values outside `127.0.0.1`, `localhost`, and `::1`. CORS echoes only loopback `http`/`https` origins (disallowed origins receive `403`, never `*`). When `--token` is set, `/tool` and `/jobs*` require `X-Bridge-Token: <token>` or `Authorization: Bearer <token>` (`/health` reports `auth_required`).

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

Pass `--api-key <key>` (or set `POLYSTRATA_API_KEY` or `STRATA_API_KEY`) if the server runs with `--api-key`. See [docs/REALTIME.md](../../docs/REALTIME.md) for the full wire specification.
