# Full-Duplex Realtime API (`/v1/realtime`)

Back to [README.md](../README.md)

PolyStrata serves **MiniCPM-o 5.5** over WebSockets at `/v1/realtime` (with `/v1/duplex/ws` as an alias). One endpoint speaks two wire protocols:

- **OpenAI Realtime API (compatible)** — works with browser WebSockets, OpenAI Realtime SDKs, LiveKit Agents, Pipecat, and local agent bridges, plus a vision frame extension (`input_image_buffer.append`).
- **PolyStrata Native (`polystrata.v1`)** — low-overhead binary PCM16 + JPEG framing with direct access to unit timings, thinking tokens, KV compaction events, and TTS tuning knobs.

Both protocols run on the same full-duplex engine pipeline: 1 Hz audio + 1 fps vision input, 24 kHz streaming speech output (Token2Wav), sub-50 ms barge-in interruption, native tool calling, and automatic turn-boundary `SSLIDE` KV compaction.

---

## 1. Quickstart

### Start PolyStrata with MiniCPM-o 5.5

The fastest way to install and start MiniCPM-o 5.5 on the default port (`8080`) is through the PolyStrata CLI:

```bash
# Download MiniCPM-o 5.5 + omni voice weights and start on ws://127.0.0.1:8080/v1/realtime
polystrata setup --family minicpmo --yes

# Or serve an existing local MiniCPM-o 5.5 GGUF file (or model folder) directly
polystrata serve /path/to/MiniCPM-o-5_5-Q4_K_M.gguf
```

PolyStrata auto-discovers the companion binaries and weights beside the engine and model files:

- **`strata-omni`** (or `strata-omni.exe` on Windows): placed next to `strata-poly` or on `PATH`.
- **`strata-vision`**: placed next to `strata-poly`, paired with `MiniCPM-o-5_5-vision-F16.gguf` (beside the main GGUF or under `vision/`) or any `mmproj*.gguf`.
- **Model directory layout** (beside the main MiniCPM-o 5.5 `.gguf` file):
  - `vision/*.gguf` or `MiniCPM-o-5_5-vision-F16.gguf` — vision projector weights
  - `audio/*.gguf` — audio encoder weights
  - `tts/*.gguf` — TTS acoustic LM weights (and optional `*projector*.gguf`)
  - `token2wav-gguf/` — `encoder.gguf`, `flow_matching.gguf`, `flow_extra.gguf`, `causal_hift.gguf`, and `prompt_cache.gguf`

#### Advanced / custom config

If you prefer a manual server config (`minicpmo55.json`) without the CLI wrapper:

```json
{
  "exe": "./build/strata-poly",
  "args": ["--model", "./models/minicpmo55/MiniCPM-o-5_5-Q4_K_M.gguf", "--max-context", "16384"],
  "tokenizer": "./models/minicpmo55/tokenizer",
  "model_name": "MiniCPM-o-5_5",
  "vision": {
    "exe": "./build/strata-vision",
    "mmproj": "./models/minicpmo55/MiniCPM-o-5_5-vision-F16.gguf",
    "model": "./models/minicpmo55/MiniCPM-o-5_5-Q4_K_M.gguf",
    "gpu": true
  }
}
```

Start the server on loopback (`8080`):

```bash
python3 terminal/serve/server.py --engine strata --config minicpmo55.json --port 8080
```

### Try the Standalone Browser Studio

PolyStrata's built-in Monitor has no chat UI. A zero-dependency standalone browser demo lives in [`examples/realtime-demo/`](../examples/realtime-demo/README.md):

```bash
python3 -m http.server 8088 --directory examples/realtime-demo
```

Open **`http://127.0.0.1:8088`**, choose **OpenAI Realtime (compatible)** or **PolyStrata Native (`polystrata.v1`)**, click **Connect**, and enable **Microphone** and **Share Screen (1 fps)**.

Or run the ~50-line Python agent bridge directly:

```bash
pip install websockets
python3 examples/realtime-demo/openai_agent_bridge.py \
  --image screen.jpg \
  --prompt "Look at my screen and check git status using run_agent_task."
```

---

## 2. Protocol Selection & Authentication

### How PolyStrata Picks the Protocol

When a client upgrades `GET /v1/realtime` (or `GET /v1/duplex/ws`), the server selects the wire protocol in this order:

| Signal on HTTP Upgrade | Selected Protocol |
| --- | --- |
| `Sec-WebSocket-Protocol: polystrata.v1` | PolyStrata Native (`polystrata.v1`) |
| `Sec-WebSocket-Protocol: realtime` | OpenAI Realtime compatible |
| `OpenAI-Beta: realtime=v1` header (any value containing `realtime`) | OpenAI Realtime compatible |
| Query parameter `?protocol=openai` or `?model=<name>` | OpenAI Realtime compatible |
| None of the above | **First-message auto-detect**: `session.start` selects `polystrata.v1`; OpenAI client events (`session.update`, `input_audio_buffer.*`, `input_image_buffer.append`, `conversation.item.create`, `response.create`, etc.) select OpenAI Realtime |

### Authentication & CSWSH Protection

- **With `--api-key` (or `POLYSTRATA_API_KEY` with `polystrata`, `STRATA_API_KEY` with `server.py`):** the upgrade must supply the key via one of:
  - `Authorization: Bearer <key>`
  - `x-api-key: <key>`
  - `Sec-WebSocket-Protocol: bearer.<key>` (for browser clients using `polystrata.v1`)
  - `Sec-WebSocket-Protocol: openai-insecure-api-key.<key>` (for browser clients using OpenAI Realtime)
  - Secret subprotocol tokens are **never** echoed back in the `101 Switching Protocols` response.
  - API keys in URL query parameters (such as `?api_key=...`) are **never** accepted.
- **Without `--api-key`:** the server binds to `127.0.0.1` by default and enforces Cross-Site WebSocket Hijacking (CSWSH) `Origin` checks. Allowed origins are loopback (`http(s)://localhost`, `127.0.0.1`, `[::1]`, `*.localhost`), local desktop app schemes (`app://`, `tauri://`, `file://`), and configured trusted/CORS origins. External web origins, `Origin: null`, or multiple `Origin` headers are rejected with HTTP `403`.

> Never expose PolyStrata beyond `127.0.0.1` without `--api-key`.

---

## 3. `polystrata.v1` Native Protocol Reference

### Binary Frames

Native mode uses compact RFC 6455 binary frames for raw PCM16 audio and JPEG video:

| Tag | Direction | Layout | Format |
| --- | --- | --- | --- |
| `0x01` | Client -> Server | `u8(0x01) + pcm_bytes` | Mono signed 16-bit LE PCM at **16 kHz** (`16,000` samples = 1 s default unit) |
| `0x02` | Client -> Server | `u8(0x02) + jpeg_bytes` | Raw JPEG frame (latest-wins slot per 1 s unit; static-frame dedup on by default) |
| `0x11` | Server -> Client | `struct.pack("<BII", 0x11, unit_index, seq) + pcm_bytes` | 9-byte little-endian header + mono signed 16-bit LE PCM at **24 kHz** |

### Client JSON Messages

| Type | Required / Key Fields | Description |
| --- | --- | --- |
| `session.start` | `input_mode` (`"omni"` \| `"audio"` \| `"text"`), optional tuning fields below | Opens the duplex engine session, feeds the system prompt and tool schemas, and starts the 1 Hz TDM worker. Must be sent first. |
| `input.text` | `text` (string) | Queues a user text event into the next TDM unit's `<input_event_slot>`. |
| `input.tool_result` | `tool_call_id` (string), `content` (any JSON value) | Returns tool output into `<input_event_slot>` and wakes the worker immediately. |
| `input.clear` | — | Clears buffered unconsumed uplink audio without closing the session. |
| `unit.commit` | — | Flushes buffered audio/vision/text into an immediate TDM unit instead of waiting for a full 1 s audio chunk. |
| `control.barge_in` | `played_ms` (number, default `0`) | Immediate Thread-1 interrupt: cancels queued/running TTS + Token2Wav (`turn_gen` bump), stops engine generation, restores `pre_speak` KV snapshot, replays only the spoken prefix up to `played_ms`, and emits `barge_in.ack`. |
| `session.close` | — | Gracefully stops the session, runs `SCLOSE`, emits `session.closed`, and closes the WebSocket (`1000`). |

#### Optional `session.start` Fields

| Field | Default | Description |
| --- | ---: | --- |
| `input_mode` | `"omni"` | `"omni"` (audio + vision + text), `"audio"` (audio + text), or `"text"`. |
| `system_prompt` | `""` | System instruction prefixed once at the start of the KV canvas (preserved across `SSLIDE`). |
| `tools` | `[]` | Array of tool JSON schemas (enables `<ai_non_spoken_slot>` tool-call parsing). |
| `enable_thinking` | `false` | Enables `<think>...</think>` emission (`channel: "think"`). |
| `fc_duplex` | `false` | Forces `<ai_non_spoken_slot>` even without `tools` or `enable_thinking`. |
| `async_acoustic` | `true` | Runs `TTS_STEP` + `T2W_STEP` on a dedicated background worker thread off the LLM path. |
| `vision_dedup` | `true` | Skips nearly identical consecutive 1 fps frames to save vision compute and KV rows. |
| `vision_keyframe_interval_s` | `5.0` | Forces a fresh vision frame at least every N seconds even when the screen is static. |
| `vision_min_interval_ms` | `800` | Minimum spacing between accepted vision frames. |
| `vision_diff_threshold` | `0.015` | Mean normalized pixel difference threshold (`0.0`–`1.0`) for frame dedup. |
| `kv_slide_enabled` | `true` | Enables automatic turn-boundary `SSLIDE` KV compaction. |
| `kv_slide_trigger_ratio` | `0.75` | KV occupancy ratio (`0.50`–`0.92`) that triggers `SSLIDE`. |
| `kv_slide_keep_ratio` | `0.40` | Target KV occupancy retained after compaction (`0.15`–`0.65`, at least `0.10` below trigger). |
| `ttfa_first_tokens` | `0` | When `3`–`8`, dispatches an early burst TTS job after the first N spoken text tokens to cut first-audio latency. |
| `ttfa_burst_audio_toks` | `40` | Audio token cap (`8`–`100`) for the early TTFA burst. |
| `tts_first_audio_toks` | `75` | Audio token cap (`8`–`250`) for the first normal TTS chunk in a turn. |
| `tts_max_audio_toks` | `75` | Audio token cap (`8`–`250`) for subsequent mid-turn TTS chunks. |
| `tts_final_audio_toks` | `180` | Audio token cap (`25`–`400`) for turn-EOS TTS drain. |
| `tts_text_eos` | `true` | Sends text-EOS to the acoustic LM at `turn.eos` so final syllables drain cleanly. |
| `max_spoken_tokens_per_unit` | `12` | Maximum spoken tokens generated per 1 s TDM unit (clamped to the engine hidden-ring size, default `64`). |
| `max_non_spoken_tokens_per_unit` | `96` | Maximum non-spoken (think / tool call) tokens per unit (`1`–`256`). |
| `unit_samples` | `16000` | Input PCM16 samples per audio unit (`160`–`64000`; `16000` = 1.0 s at 16 kHz). |
| `unit_interval_ms` | `1000` | Pacing interval (`50`–`10000` ms) while speaking or streaming vision frames. |

### Server JSON Messages

| Type | Key Fields | Description |
| --- | --- | --- |
| `session.ready` | `input_mode`, `has_audio`, `has_tts`, `has_t2w`, `has_vision`, `unit_samples`, `output_sample_rate` | Sent once the engine opens and capabilities are known (`output_sample_rate` is `24000`). |
| `text.delta` | `unit_index`, `channel` (`"speak"` \| `"think"`), `text`, `token_id` | Incremental UTF-8 decoded text token (control tags filtered out). |
| `tool.call` | `unit_index`, `tool_call_id`, `name`, `arguments` | Parsed function call emitted by the model; reply with `input.tool_result`. |
| `tts.codes` | `unit_index`, `codes`, `eos` | Acoustic codec tokens produced by `strata-omni` TTS LM. |
| `tts.audio` | `unit_index`, `seq`, `sample_rate`, `channels`, `samples`, `eos` | Metadata paired with the immediately following binary `0x11` 24 kHz PCM16 frame. |
| `turn.eos` | `unit_index` | End of the assistant's spoken text turn. |
| `unit.state` | `unit_index`, `action` (`"listen"` \| `"speak"`), `acoustic_queued`, `vision_dedup_skipped`, `timings_ms` (`vision`, `audio`, `feed`, `llm`, `tts`, `t2w`, `total`) | Per-unit completion telemetry. |
| `context.slid` | `keep_prefix`, `drop_end`, `dropped`, `pos`, `ms` | Emitted whenever automatic `SSLIDE` compacts older completed units while preserving the system prompt prefix. |
| `barge_in.ack` | `played_ms`, `replayed_tokens`, `restored` | Confirms interruption completed; no stale `tts.codes` or `0x11` frames from the cancelled turn arrive after this event. |
| `session.closed` | `reason` | Sent on graceful `session.close` before socket close. |
| `error` | `code`, `message` | Protocol, busy, or engine error. |

---

## 4. OpenAI Realtime API Compatibility Reference

PolyStrata wraps `DuplexSessionRunner` with an in-process OpenAI Realtime adapter so standard OpenAI Realtime clients work against local MiniCPM-o 5.5 weights.

- **Audio sample rates:** `input_audio_format: "pcm16"` expects standard OpenAI **24 kHz** mono signed 16-bit LE PCM (base64-encoded), which PolyStrata resamples 3:2 to 16 kHz in pure Python without clicks. `"pcm16_16k"` is also accepted if your client already records at 16 kHz. Downlink audio (`response.audio.delta`) is native **24 kHz** mono PCM16 LE.
- **Vision extension:** Stream 1 fps screenshots or camera frames via `input_image_buffer.append` (`image` or `image_url` as raw base64 or `data:image/jpeg;base64,...`, up to 4 MiB), via `input_image` parts in `conversation.item.create`, or via binary `0x02 + JPEG` frames. Remote `http(s)://` URLs are rejected.
- **Session update rules:** Configure `tools` in the initial `session.update` before the first audio, image, or message event; attempting to change `tools` mid-session returns `error` with `code: "tools_update_unsupported"`. Updating `instructions` after session start buffers the new text and applies it on the next user turn without triggering an unsolicited reply. Calling `response.cancel` when no response is active returns `error` with `code: "response_cancel_not_active"`.

### Client Event Mapping

| OpenAI Client Event | PolyStrata Mapping |
| --- | --- |
| `session.update` | Updates `modalities` (`["text", "audio"]`), `instructions`, `input_audio_format` (`"pcm16"` or `"pcm16_16k"`), `output_audio_format` (`"pcm16"`), `turn_detection` (`server_vad` or `null`), `tools` (flat Realtime or nested Chat Completions schema — must be set before the first audio/image/message event; mid-session changes return `tools_update_unsupported`), and `tool_choice`. Post-start `instructions` updates buffer until the next user turn without triggering an unsolicited reply. Emits `session.updated`. |
| `input_audio_buffer.append` | Decodes base64 PCM16 (resamples 24 kHz -> 16 kHz when `pcm16`), runs RMS `server_vad` when enabled, and queues binary `0x01` audio to the TDM runner. |
| `input_audio_buffer.clear` | Resets resampler + VAD state, forwards `input.clear`, and emits `input_audio_buffer.cleared`. |
| `input_audio_buffer.commit` | Flushes resampler tail, emits `input_audio_buffer.committed`, and triggers `unit.commit`. |
| `input_image_buffer.append` | *(PolyStrata vision extension)* Decodes base64 or data-URI JPEG (`<= 4 MiB`) and queues binary `0x02` frame into the latest-wins vision slot. |
| `conversation.item.create` | Supports `type: "message"` (`input_text` and `input_image` parts -> `0x02` vision + `input.text`) and `type: "function_call_output"` (`call_id`, `output` -> `input.tool_result`). Emits `conversation.item.created`. |
| `conversation.item.truncate` | If a response is active, triggers `control.barge_in` with `played_ms = audio_end_ms`; emits `conversation.item.truncated`. |
| `response.create` | Feeds optional `response.instructions` and triggers `unit.commit` to start generation. |
| `response.cancel` | Cancels the active response immediately via `control.barge_in` and emits `response.done` (`status: "cancelled"`). When no response is active, returns `error` (`code: "response_cancel_not_active"`). |

### Server Event Mapping

| OpenAI Server Event | Source in PolyStrata |
| --- | --- |
| `session.created` | Emitted immediately after WebSocket upgrade completes. |
| `session.updated` | Emitted after applying `session.update`. |
| `input_audio_buffer.speech_started` | Emitted by `server_vad` when uplink audio crosses RMS threshold (auto-interrupts active speech when `interrupt_response: true`). |
| `input_audio_buffer.speech_stopped` | Emitted by `server_vad` after `silence_duration_ms` of quiet audio (triggers `unit.commit` when `create_response: true`). |
| `input_audio_buffer.committed` | Emitted in response to `input_audio_buffer.commit`. |
| `input_audio_buffer.cleared` | Emitted in response to `input_audio_buffer.clear`. |
| `conversation.item.created` / `.truncated` | Emitted in response to `conversation.item.create` / `conversation.item.truncate`. |
| `response.created` | Emitted when the model starts a spoken reply or tool call. |
| `response.output_item.added` | Emitted for assistant `message` items and `function_call` items. |
| `response.content_part.added` | Emitted for the assistant `audio` (or `text`) content part. |
| `response.audio_transcript.delta` | Translated from `text.delta` (`channel: "speak"`) when `"audio"` is in `modalities` (`response.text.delta` for text-only). |
| `response.audio.delta` | Base64-encoded 24 kHz PCM16 translated from binary `0x11` frames. |
| `response.function_call_arguments.delta` | Translated from `tool.call` serialized JSON arguments. |
| `response.function_call_arguments.done` | Emitted with `call_id`, `name`, and complete JSON `arguments` string. |
| `response.audio.done` | Emitted when the final `0x11` audio chunk (`tts.audio.eos == true`) completes. |
| `response.audio_transcript.done` | Emitted with the complete spoken transcript on message completion. |
| `response.done` | Emitted after `turn.eos` + final audio drain (or immediately after `function_call` or `response.cancel`), with `status: "completed"` or `"cancelled"`. |
| `error` | Standard `{ "type": "error", "error": { "type", "code", "message" } }` envelope. |

### Quick-Connect Recipes

#### LiveKit Agents (Python)

```python
from livekit.agents import AgentSession
from livekit.plugins import openai

session = AgentSession(
    llm=openai.realtime.RealtimeModel(
        model="MiniCPM-o-5_5",
        base_url="ws://127.0.0.1:8080/v1",  # RealtimeModel appends /realtime?model=... automatically
        api_key="local-unused-unless-server-sets-api-key",
        modalities=["text", "audio"],
    )
)
```

#### Pipecat (Python)

```python
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

llm = OpenAIRealtimeLLMService(
    api_key="local-unused-unless-server-sets-api-key",
    base_url="ws://127.0.0.1:8080/v1/realtime",
    model="MiniCPM-o-5_5",
)
```

#### OpenAI JS / Browser WebSocket

```js
// Pass api key via subprotocol if the server runs with --api-key (never in the URL query).
const ws = new WebSocket("ws://127.0.0.1:8080/v1/realtime?model=MiniCPM-o-5_5", [
  "realtime",
  // "openai-insecure-api-key.YOUR_KEY",
]);
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.type === "session.created") {
    ws.send(JSON.stringify({
      type: "session.update",
      session: { modalities: ["text", "audio"], input_audio_format: "pcm16" },
    }));
  }
};
```

#### OpenAI Python SDK / `websockets` Local Agent Runtime (`on_tool_call`)

See [`examples/realtime-demo/openai_agent_bridge.py`](../examples/realtime-demo/openai_agent_bridge.py) (~50 lines) for a complete screen + voice -> `on_tool_call()` -> spoken reply bridge, and [`examples/realtime-demo/demo.js`](../examples/realtime-demo/demo.js) for the browser `window.onToolCall(name, args, meta)` hook.

#### Optional Local Agent Bridge (`agent_bridge.py`)

For browser tool calls without modifying `server.py`, run the standalone stdlib-only [`examples/realtime-demo/agent_bridge.py`](../examples/realtime-demo/agent_bridge.py) on loopback (`http://127.0.0.1:8787`). It is off by default, accepts only loopback binds and loopback CORS origins, supports optional `--token` auth (`X-Bridge-Token` or `Authorization: Bearer`), and dispatches `run_local_agent_task` (async by default), `get_agent_task_status`, and `list_agent_tasks` to `echo`, `codex`, or `claude` with `shell=False` and per-task timeouts. See [`examples/realtime-demo/README.md`](../examples/realtime-demo/README.md) for flags and endpoints.

---

## 5. Measured Performance & Limits

### Apple Silicon (Metal)

All numbers below were measured directly on Apple Silicon hardware with MiniCPM-o 5.5 (`strata-poly` + `strata-vision` + `strata-omni` Metal):

| Hardware | Quant | Workload | Measured Result |
| --- | --- | --- | --- |
| **Apple M5 Pro (64 GB)** | `Q4_K_M` | 600-unit (10-min) 1 fps omni soak | **P50 = 138.7 ms**, **P95 = 195.2 ms**, **0.0 MiB** swap delta, 15 `SSLIDE` compactions (`15.9–18.3 ms` each) |
| **Apple M5 Pro (64 GB)** | `Q4_K_M` | Token2Wav Metal vocoder | **RTF = 0.0710** (`278.4 ms` to synthesize `3.92 s` of 24 kHz audio) |
| **Apple M5 Pro (64 GB)** | `Q4_K_M` | Async acoustic first-audio latency | **`first_audio_ms` = 840.7 ms** (**776.8 ms** with `ttfa_first_tokens=4`) |
| **Apple M5 (16 GB)** | `mix_q3gud_im` | 60-unit 1 fps omni (clean window) | **P50 = 368.3 ms** (`+136.9 MiB` swap) |
| **Apple M5 (16 GB)** | `mix_q3gud_im` | 20-unit audio-only (clean window) | **P50 = 392.8 ms** |
| **Apple M4 (16 GB)** | `mix_q3gud_im` | 20-unit audio-only (shared host) | **P50 = 490.9 ms** |
| **Apple M4 (16 GB)** | `mix_q3gud_im` | 60-unit 1 fps omni (shared host) | **P50 = 663.0 ms** |

### NVIDIA GPUs (CUDA)

All rows below were measured end-to-end over `/v1/realtime` with MiniCPM-o 5.5 (`strata-poly` + `strata-vision` + `strata-omni` CUDA, `--max-context 16384`), streaming 16 kHz audio + 1 fps JPEG input and 24 kHz PCM16 speech output.
Warm TTFA is the multi-turn median time from `unit.commit` to the first 24 kHz audio chunk; soak `P50`/`P95` values exclude cold unit 0 (warm units 1..N-1). Every GPU tier also passed OpenAI Realtime protocol verification (`completed` status, accurate OCR, and clean speech output with RMS `0.06–0.09`).

| Hardware | Quant & Flags | Workload | Measured Result |
| --- | --- | --- | --- |
| **RTX 4090 D (24 GB, Linux, CUDA)** | `Q4_K_M` (`--vram-reserve-mib 4096`) | Warm TTFA (default / early burst `ttfa_first_tokens=4`, `ttfa_burst_audio_toks=28`) | **`443.1 ms`** (default, uncached vision; `e2e_rtf = 0.68`, `0 ms` underrun) / **`266.0 ms`** (`ttfa_first_tokens=4`, `ttfa_burst_audio_toks=28`, cached vision; `0 ms` underrun) |
| **RTX 4090 D (24 GB, Linux, CUDA)** | `Q4_K_M` (`--vram-reserve-mib 4096`) | 20-unit 1 fps omni (`vision_dedup=true` / uncached standard-res JPEG), 5-unit 1 fps omni (uncached high-res PNG), 20-unit audio-only & barge-in | 20-unit omni **P50 = `82.1 ms`** (`vision_dedup=true`) / **`176.4 ms`** (uncached standard-res JPEG); 5-unit omni **P50 = `240.8 ms`** (uncached high-res PNG); 20-unit audio-only **P50 = `136.9 ms`**; barge-in ack **`23.7 ms`** (`0` stale audio/codes); peak VRAM **`23.0–23.1 GiB`** (`23,533–23,609 MiB`), RSS `6.6–8.3 GiB` |
| **RTX 4060 Ti (16 GB, Windows 11 WDDM, CUDA 13.0, clean desktop: 32 GB RAM, 15.7 GiB free VRAM, 18.7 GiB free RAM; with #1866 + #1869)** | `mix_q3gud_im` (`--kv q8_0 --vram-reserve-mib 3800`, 0-env default) | Warm TTFA (`vision_dedup=true` / uncached), OpenAI `/v1/realtime` & barge-in | Warm TTFA **`391.0 ms`** (`vision_dedup=true`, `first_text = 266 ms`, `first_codes = 343 ms`) / **`422.0 ms`** (uncached, `0 ms` underrun); `strata-omni` Token2Wav 28-code `24.6 ms` (**RTF = `0.0334`**, `30×` real-time); OpenAI `/v1/realtime` `e2e_rtf = 0.56`, `0` errors; barge-in ack **`47.0 ms`** (`restored=true`, `0` stale audio/codes); peak VRAM **`14.5 GiB`** (`14,809 MiB`, `arena=9,152 MiB`, `0` false eviction) |
| **RTX 4060 Ti (16 GB, Windows 11 WDDM, CUDA 13.5, shared desktop: 3,634 MiB used / 12,474 MiB free VRAM, 8.3 GiB free RAM)** | `mix_q3gud_im` (`--kv q8_0 --vram-reserve-mib 8000`) | 20-unit 1 fps omni (`vision_dedup=true` / uncached standard-res JPEG), 20-unit audio-only & Warm TTFA | **`vision_dedup=true` P50 = `453.0 ms`** (P95 `560.1 ms`); audio-only **P50 = `531.0 ms`**; uncached **P50 = `1,453.0 ms`**; Warm TTFA **`1,672 ms`** (`1,422–2,906 ms`, `e2e_rtf = 0.78`); `strata-omni` Token2Wav 28-code `96.8 ms` (**RTF = `0.076`**); barge-in `restored=true` (`0` stale audio/codes); peak VRAM **`14.2–14.3 GiB`** (`14,531–14,647 MiB`; `~10.6–10.8 GiB` above desktop baseline) |
| **RTX 5060 Laptop (8 GB, Windows 11 WDDM, CUDA 13.0, 32 GB RAM; with #1866 + #1869)** | `mix_q3gud_im` (`--kv q8_0 --vram-reserve-mib 3800`, 0-env default) | Warm TTFA (`vision_dedup=true` / uncached), OpenAI `/v1/realtime` & barge-in | Warm TTFA **`592.6 ms`** (`vision_dedup=true`, `first_text = 377 ms`, `first_codes = 515 ms`, `0 ms` underrun) / **`727.4 ms`** (uncached; `origin/main` same-window `840.6 / 895.7 ms`); `strata-omni` Token2Wav 28-code `36.9 ms` (**RTF = `0.0538`**, `18.6×` real-time); `6,687` cold experts pinned (`8.42 GiB`); barge-in ack **`70.6 ms`** (`restored=true`, `0` stale audio/codes); OpenAI `/v1/realtime` `0` errors; peak VRAM **`6.5 GiB`** (`6,654 MiB / 8,151 MiB`, `0` OOM) |

**Host RAM headroom on 8–16 GB GPUs:** When uncached MoE experts fit in free system RAM (such as a dedicated 32 GB RAM host with an RTX 5060 Laptop 8 GB), **prompt/context prefill** stays fast (`~311 ms`). On a shared desktop with `<10 GiB` of free host RAM (the RTX 4060 Ti row above), Windows RAM trimming slows uncached prefill (`~1,086 ms`), even though `strata-omni` itself runs at `~21–25 ms` for audio encoding and `RTF = 0.076` for Token2Wav.

### Current Limits

- **One active duplex session per server process:** A live `/v1/realtime` session claims the engine lease. A second WebSocket connection receives an `error` (`code: "session_busy"`) and closes with `1013`, and concurrent HTTP inference/control routes return HTTP `503` until the duplex session closes.
- **Hardware acceleration:** `strata-omni` (Audio Encoder, TTS LM, and Token2Wav) accelerates on both **Apple Silicon Metal** and **NVIDIA CUDA** (Windows & Linux; see the [NVIDIA GPUs (CUDA)](#nvidia-gpus-cuda) table above), with CPU fallback on other platforms. Performance on AMD (ROCm/HIP) and Intel (SYCL) GPUs has not been measured for `/v1/realtime` yet. Official `v0.2.20-poly.20` NVIDIA CUDA acceptance results (with `#1767` single-process + FP16 KV/Conformer slimming):
  - **RTX 5060 Laptop (8 GB, Windows 11, `mix_q3gud_im` + Vision + `strata-omni.exe` all at once):** `6.29 GiB` peak total VRAM (`1.6 GiB` free), `828 ms` first audio (min `765 ms`), `2.27×` real-time throughput, `63 ms` barge-in, `0 ms` underrun, `0` OOM; standalone `strata-omni` `1,870 MiB` ready / `1,926 MiB` peak, Token2Wav `15.5×` real-time (`RTF 0.0646`; `#1767` `0.0629`).
  - **RTX 4060 Ti (16 GB, Windows 11, `mix_q3gud_im` + Vision + `strata-omni.exe`):** `12.8 GiB` peak total VRAM, `10/10` 1 fps omni + `10/10` audio soak, `0` stale barge-in, Token2Wav `20.7×` real-time (`RTF 0.0482`).
  - **RTX 4090 D (24 GB, Linux, `Q4_K_M` + Elastic Vision + `strata-omni`):** `22.8 GiB` LLM+Vis + `2.34 GiB` omni (`#1767` `2,190 MiB` ready / `2,270 MiB` peak), Token2Wav `28.8×` real-time (`145 ms` / `4.16 s` audio), warm `first_audio_ms` `433.4–443.1 ms` default / `266.0 ms` (`ttfa_first_tokens=4`), `0.0 ms` underrun.
  - **RTX PRO 6000 Blackwell (96 GB, Linux, `Q4_K_M` + Vision F16 + `strata-omni`):** `28.9 GiB` LLM+Vis + `2.49 GiB` omni (`#1767` `2,392 MiB` ready), Token2Wav `33.4×` real-time (`124 ms` / `4.16 s` audio).
- **Loopback default:** Without `--api-key`, the server accepts only local loopback and trusted desktop origins. Always set `--api-key` before binding to a LAN interface.
- **No remote image fetches:** Vision frames on `/v1/realtime` must be inline base64, data URIs, or binary `0x02` JPEGs (`<= 4 MiB`).
