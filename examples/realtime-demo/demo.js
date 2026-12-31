"use strict";

/**
 * Pluggable local tool-call hook for PolyStrata Realtime Studio.
 *
 * Override `window.onToolCall` here (or live in browser DevTools) to connect
 * MiniCPM-o 5.5's voice + screen loop to any local Agent Runtime, MCP proxy,
 * Claude Code, OpenClaw, or Linger HTTP endpoint.
 *
 * @param {string} name - Tool name requested by the model.
 * @param {Record<string, any>} args - Parsed JSON arguments object.
 * @param {{ callId: string, protocol: string }} meta - Wire metadata.
 * @returns {Promise<any>} JSON-serializable tool output sent back to the model.
 */
if (typeof window.onToolCall !== "function") {
  window.onToolCall = async (name, args, meta) => {
    if (name === "get_local_time") {
      const now = new Date();
      return {
        iso: now.toISOString(),
        local: now.toLocaleString(),
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
      };
    }

    if (document.getElementById("useLocalBridge")?.checked) {
      const rawUrl = (document.getElementById("localBridgeUrl")?.value || "").trim();
      const baseUrl = (rawUrl || "http://127.0.0.1:8787").replace(/\/+$/, "");
      const token = (document.getElementById("localBridgeToken")?.value || "").trim();
      const headers = { "Content-Type": "application/json" };
      if (token) {
        headers["X-Bridge-Token"] = token;
      }

      let res;
      try {
        res = await fetch(`${baseUrl}/tool`, {
          method: "POST",
          headers,
          body: JSON.stringify({
            name,
            arguments: args ?? {},
            call_id: meta?.callId,
          }),
        });
      } catch (err) {
        const detail = err && err.message ? err.message : String(err);
        throw new Error(`Local bridge unreachable at ${baseUrl}/tool: ${detail}`);
      }

      if (!res.ok) {
        let errBody = "";
        try {
          errBody = (await res.text()).trim();
        } catch (_err) {
          // ignore body read error
        }
        throw new Error(
          `Local bridge HTTP ${res.status}${errBody ? `: ${errBody.slice(0, 240)}` : ""}`
        );
      }

      try {
        return await res.json();
      } catch (err) {
        const detail = err && err.message ? err.message : String(err);
        throw new Error(`Local bridge returned invalid JSON: ${detail}`);
      }
    }

    if (name === "run_local_agent_task") {
      return {
        ok: true,
        simulated: true,
        task: args && args.task ? String(args.task) : "",
        note: "Simulated in-browser. Uncomment fetch() in demo.js or override window.onToolCall to forward to a local agent bridge.",
      };
    }

    if (name === "get_agent_task_status") {
      return {
        ok: true,
        simulated: true,
        job_id: args && (args.job_id || args.task_id) ? String(args.job_id || args.task_id) : "",
        status: "simulated",
        note: "Simulated in-browser. Check 'Forward tool calls to Local Bridge' or override window.onToolCall to query real tasks.",
      };
    }

    if (name === "list_agent_tasks") {
      return {
        ok: true,
        simulated: true,
        jobs: [],
        note: "Simulated in-browser. Check 'Forward tool calls to Local Bridge' or override window.onToolCall to list real tasks.",
      };
    }

    return { error: `Unknown tool: ${name}` };
  };
}

(() => {
  const BIN_TAG_AUDIO_PCM16 = 0x01;
  const BIN_TAG_VIDEO_JPEG = 0x02;
  const BIN_TAG_AUDIO_OUT = 0x11;
  const AUDIO_OUT_HEADER_BYTES = 9; // <BII: u8 tag + u32 unit_index + u32 seq

  const NATIVE_IN_RATE = 16000;
  const OPENAI_IN_RATE = 24000;
  const OUTPUT_SAMPLE_RATE = 24000;
  const PLAYBACK_PREBUFFER_S = 0.28;

  const SAMPLE_TOOLS = [
    {
      type: "function",
      name: "get_local_time",
      description: "Return the user's current local date, time, and timezone.",
      parameters: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
    },
    {
      type: "function",
      name: "run_local_agent_task",
      description: "Delegate a concrete local coding, file, or CLI task to the user's local agent runtime.",
      parameters: {
        type: "object",
        properties: {
          task: {
            type: "string",
            description: "Short description of the task to run locally.",
          },
        },
        required: ["task"],
        additionalProperties: false,
      },
    },
    {
      type: "function",
      name: "get_agent_task_status",
      description: "Check the status and output of a previously started local agent task.",
      parameters: {
        type: "object",
        properties: {
          job_id: {
            type: "string",
            description: "The job ID returned by run_local_agent_task.",
          },
        },
        required: ["job_id"],
        additionalProperties: false,
      },
    },
    {
      type: "function",
      name: "list_agent_tasks",
      description: "List recent and active local agent tasks.",
      parameters: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
    },
  ];

  const SCREEN_INTERVAL_MS = 1000;
  const SCREEN_KEYFRAME_MS = 25000;
  const SCREEN_DIFF_THRESHOLD = 0.015;
  const SCREEN_MAX_EDGE = 768;
  const DEDUP_SIZE = 32;

  const STORAGE_KEY = "polystrata.realtimeDemo.v1";
  const DEFAULT_BRIDGE_URL = "http://127.0.0.1:8787";
  const BRIDGE_HEALTH_TIMEOUT_MS = 2500;
  const BRIDGE_PROBE_DEBOUNCE_MS = 400;
  const RECONNECT_DELAY_MS = 150;
  const BRIDGE_START_CMD =
    "python3 examples/realtime-demo/agent_bridge.py --backend codex --cwd /path/to/git-repo";

  const $ = (id) => document.getElementById(id);

  const el = {
    wsUrl: $("wsUrl"),
    protocolMode: $("protocolMode"),
    apiKey: $("apiKey"),
    presetVoiceBtn: $("presetVoiceBtn"),
    presetAgentBtn: $("presetAgentBtn"),
    bridgeOfflineHint: $("bridgeOfflineHint"),
    bridgeStartCmd: $("bridgeStartCmd"),
    copyBridgeCmdBtn: $("copyBridgeCmdBtn"),
    retryBridgeBtn: $("retryBridgeBtn"),
    applyReconnectBtn: $("applyReconnectBtn"),
    advancedSettings: $("advancedSettings"),
    vadAutoInterrupt: $("vadAutoInterrupt"),
    vadThreshold: $("vadThreshold"),
    vadThresholdValue: $("vadThresholdValue"),
    connectBtn: $("connectBtn"),
    bargeInBtn: $("bargeInBtn"),
    micBtn: $("micBtn"),
    screenBtn: $("screenBtn"),
    protoBadge: $("protoBadge"),
    toolsPill: $("toolsPill"),
    bridgePill: $("bridgePill"),
    statusPill: $("statusPill"),
    statusText: $("statusText"),
    previewBox: $("previewBox"),
    screenVideo: $("screenVideo"),
    screenResBadge: $("screenResBadge"),
    framesSent: $("framesSent"),
    framesSkipped: $("framesSkipped"),
    framesKey: $("framesKey"),
    systemPrompt: $("systemPrompt"),
    loadSampleToolsBtn: $("loadSampleToolsBtn"),
    toolsJson: $("toolsJson"),
    toolsStatus: $("toolsStatus"),
    useLocalBridge: $("useLocalBridge"),
    localBridgeUrl: $("localBridgeUrl"),
    localBridgeToken: $("localBridgeToken"),
    metricUnits: $("metricUnits"),
    metricAction: $("metricAction"),
    metricLatency: $("metricLatency"),
    metricLatencySub: $("metricLatencySub"),
    metricAudio: $("metricAudio"),
    metricAudioSub: $("metricAudioSub"),
    metricMic: $("metricMic"),
    metricMicSub: $("metricMicSub"),
    transcript: $("transcript"),
    clearTranscriptBtn: $("clearTranscriptBtn"),
    textForm: $("textForm"),
    textInput: $("textInput"),
    sendTextBtn: $("sendTextBtn"),
    eventLog: $("eventLog"),
    verboseLog: $("verboseLog"),
    clearLogBtn: $("clearLogBtn"),
  };

  // ------------------------------------------------------------------ binary & base64 helpers

  function bytesToBase64(bytes) {
    let bin = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
    }
    return btoa(bin);
  }

  function base64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }

  class StreamingResampler {
    constructor(srcRate, dstRate) {
      this.srcRate = srcRate;
      this.dstRate = dstRate;
      this.step = srcRate / dstRate;
      this.phase = 0;
      this.tail = new Float32Array(0);
    }

    reset() {
      this.phase = 0;
      this.tail = new Float32Array(0);
    }

    process(input) {
      if (!input.length) return new Int16Array(0);
      if (this.srcRate === this.dstRate) {
        const out = new Int16Array(input.length);
        for (let i = 0; i < input.length; i++) {
          const s = Math.max(-1, Math.min(1, input[i]));
          out[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
        }
        return out;
      }

      let buf;
      if (this.tail.length) {
        buf = new Float32Array(this.tail.length + input.length);
        buf.set(this.tail, 0);
        buf.set(input, this.tail.length);
      } else {
        buf = input;
      }

      const maxPos = buf.length - 1;
      if (this.phase >= maxPos) {
        this.tail = buf.slice();
        return new Int16Array(0);
      }

      const cap = Math.ceil((maxPos - this.phase) / this.step);
      const out = new Int16Array(cap);
      let outIdx = 0;
      let pos = this.phase;
      while (pos < maxPos && outIdx < cap) {
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const s = Math.max(-1, Math.min(1, buf[idx] + (buf[idx + 1] - buf[idx]) * frac));
        out[outIdx++] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
        pos += this.step;
      }

      const consume = Math.min(buf.length, Math.floor(pos));
      this.tail = consume < buf.length ? buf.slice(consume) : new Float32Array(0);
      this.phase = pos - consume;
      return outIdx === cap ? out : out.subarray(0, outIdx);
    }
  }

  function int16ToLittleEndianBytes(samples) {
    const buf = new ArrayBuffer(samples.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < samples.length; i++) {
      view.setInt16(i * 2, samples[i], true);
    }
    return new Uint8Array(buf);
  }

  // ------------------------------------------------------------------ 24 kHz Web Audio ring player

  class Pcm24kPlayer {
    constructor(sampleRate = OUTPUT_SAMPLE_RATE) {
      this.sampleRate = sampleRate;
      this.ctx = null;
      this.activeSources = new Set();
      this.nextStartTime = 0;
      this.turnStartTime = 0;
      this.chunksRx = 0;
    }

    ensureContext() {
      if (!this.ctx || this.ctx.state === "closed") {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        try {
          this.ctx = new AudioCtx({ sampleRate: this.sampleRate });
        } catch (_err) {
          this.ctx = new AudioCtx();
        }
      }
      if (this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    enqueuePcm16Bytes(pcmBytes) {
      const nSamples = Math.floor(pcmBytes.byteLength / 2);
      if (nSamples <= 0) return;

      const ctx = this.ensureContext();
      const buffer = ctx.createBuffer(1, nSamples, this.sampleRate);
      const ch = buffer.getChannelData(0);
      const view = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, nSamples * 2);
      for (let i = 0; i < nSamples; i++) {
        ch[i] = view.getInt16(i * 2, true) / 32768.0;
      }

      const now = ctx.currentTime;
      const isFreshBurst = this.activeSources.size === 0 || this.nextStartTime < now;
      const startAt = isFreshBurst ? now + PLAYBACK_PREBUFFER_S : this.nextStartTime;
      if (this.activeSources.size === 0 || this.turnStartTime === 0) {
        this.turnStartTime = startAt;
      }

      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(ctx.destination);
      src.onended = () => {
        this.activeSources.delete(src);
        try {
          src.disconnect();
        } catch (_err) {
          // ignore
        }
        if (this.activeSources.size === 0) {
          this.turnStartTime = 0;
        }
      };

      this.activeSources.add(src);
      src.start(startAt);
      this.nextStartTime = startAt + buffer.duration;
      this.chunksRx += 1;
    }

    getBufferedMs() {
      if (!this.ctx || this.ctx.state === "closed" || this.activeSources.size === 0) {
        return 0;
      }
      return Math.max(0, Math.round((this.nextStartTime - this.ctx.currentTime) * 1000));
    }

    getPlayedMs() {
      if (!this.ctx || this.ctx.state === "closed" || this.turnStartTime === 0) {
        return 0;
      }
      return Math.max(0, Math.round((this.ctx.currentTime - this.turnStartTime) * 1000));
    }

    stop() {
      for (const src of Array.from(this.activeSources)) {
        src.onended = null;
        try {
          src.stop();
        } catch (_err) {
          // already ended
        }
        try {
          src.disconnect();
        } catch (_err) {
          // ignore
        }
      }
      this.activeSources.clear();
      this.nextStartTime = 0;
      this.turnStartTime = 0;
    }

    async close() {
      this.stop();
      if (this.ctx && this.ctx.state !== "closed") {
        const ctx = this.ctx;
        this.ctx = null;
        try {
          await ctx.close();
        } catch (_err) {
          // ignore
        }
      }
    }
  }

  // ------------------------------------------------------------------ session state

  const player = new Pcm24kPlayer(OUTPUT_SAMPLE_RATE);

  const state = {
    ws: null,
    mode: "openai", // "openai" | "polystrata"
    connected: false,
    ready: false,
    speaking: false,
    suppressUntilCancelAck: false,

    // Transcript streaming bubbles
    activeAssistantBubble: null,
    activeThinkBubble: null,

    // Telemetry
    unitCount: 0,
    micChunksTx: 0,
    framesSent: 0,
    framesSkipped: 0,
    framesKey: 0,
    responseStartedAt: 0,
    firstAudioMeasured: false,

    // Microphone resources
    micActive: false,
    micStream: null,
    micCtx: null,
    micSource: null,
    micNode: null,
    micSinkGain: null,
    micResampler: null,
    micRawQueue: [],
    micRawSamples: 0,
    micSampleQueue: [],
    micQueuedSamples: 0,

    // Screen share resources
    screenActive: false,
    screenStream: null,
    screenTimer: null,
    screenCaptureCanvas: document.createElement("canvas"),
    screenDedupCanvas: document.createElement("canvas"),
    screenLastLuma: null,
    screenLastKeyframeAt: 0,
    screenEncoding: false,

    // OpenAI streaming call metadata
    openaiItemNames: new Map(),

    // Preset, reconnect dirty tracking, and bridge health probe state
    preset: "voice",
    lastValidToolsJson: "[]",
    appliedToolsJson: null,
    appliedProtocolMode: null,
    reconnecting: false,
    bridgeProbeSeq: 0,
    bridgeProbeAbort: null,
    bridgeProbeDebounceTimer: null,
    copyFeedbackTimer: null,

    // Periodic UI audio queue refresh timer
    uiMeterTimer: null,
  };

  state.screenDedupCanvas.width = DEDUP_SIZE;
  state.screenDedupCanvas.height = DEDUP_SIZE;

  // ------------------------------------------------------------------ UI helpers

  function nowStamp() {
    const d = new Date();
    const pad = (n, w = 2) => String(n).padStart(w, "0");
    return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}`;
  }

  function setStatus(kind, label) {
    el.statusPill.className = "pill" + (kind ? ` ${kind}` : "");
    el.statusText.textContent = label;
  }

  function logEvent(dir, summary, { verbose = false } = {}) {
    if (verbose && !el.verboseLog.checked) return;
    const row = document.createElement("div");
    row.className = "log-row";

    const ts = document.createElement("span");
    ts.className = "ts";
    ts.textContent = nowStamp();

    const dirEl = document.createElement("span");
    dirEl.className = `dir ${dir}`;
    dirEl.textContent = dir.toUpperCase();

    const detail = document.createElement("span");
    detail.className = "detail";
    detail.textContent = summary;

    row.append(ts, dirEl, detail);
    el.eventLog.appendChild(row);
    while (el.eventLog.childElementCount > 250) {
      el.eventLog.removeChild(el.eventLog.firstElementChild);
    }
    el.eventLog.scrollTop = el.eventLog.scrollHeight;
  }

  function appendTranscript(role, text) {
    const box = document.createElement("div");
    box.className = `msg ${role}`;

    const roleEl = document.createElement("div");
    roleEl.className = "role";
    roleEl.textContent = role;

    const body = document.createElement("div");
    body.className = "body";
    body.textContent = text;

    box.append(roleEl, body);
    el.transcript.appendChild(box);
    el.transcript.scrollTop = el.transcript.scrollHeight;
    return body;
  }

  function appendAssistantDelta(delta) {
    if (!delta) return;
    if (!state.activeAssistantBubble) {
      state.activeAssistantBubble = appendTranscript("assistant", "");
    }
    state.activeAssistantBubble.textContent += delta;
    el.transcript.scrollTop = el.transcript.scrollHeight;
  }

  function appendThinkDelta(delta) {
    if (!delta) return;
    if (!state.activeThinkBubble) {
      state.activeThinkBubble = appendTranscript("think", "");
    }
    state.activeThinkBubble.textContent += delta;
    el.transcript.scrollTop = el.transcript.scrollHeight;
  }

  function finishAssistantTurn() {
    state.activeAssistantBubble = null;
    state.activeThinkBubble = null;
    state.speaking = false;
    if (state.connected && state.ready) {
      setStatus("listening", "Listening");
    }
  }

  function getSelectedProtocolMode() {
    return el.protocolMode.value === "polystrata" ? "polystrata" : "openai";
  }

  function isValidHttpUrl(raw) {
    if (typeof raw !== "string") return false;
    const trimmed = raw.trim();
    if (!trimmed) return false;
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        return false;
      }
      if (parsed.username || parsed.password) {
        return false;
      }
      return true;
    } catch (_err) {
      return false;
    }
  }

  function clampVadThreshold(val) {
    if (typeof val !== "number" || !Number.isFinite(val)) return 0.6;
    return Math.min(0.95, Math.max(0.1, val));
  }

  function isValidToolsArrayJson(raw) {
    if (typeof raw !== "string") return false;
    const trimmed = raw.trim();
    if (!trimmed) return false;
    try {
      return Array.isArray(JSON.parse(trimmed));
    } catch (_err) {
      return false;
    }
  }

  // Persist ONLY the 6 non-sensitive UX settings; never store apiKey or localBridgeToken.
  function saveSettings() {
    try {
      if (typeof window.localStorage === "undefined") return;
      const rawTools = el.toolsJson.value;
      const trimmedTools = rawTools.trim();
      if (!trimmedTools) {
        state.lastValidToolsJson = "[]";
      } else if (isValidToolsArrayJson(rawTools)) {
        state.lastValidToolsJson = rawTools;
      }
      const rawThreshold = Number(el.vadThreshold.value);
      const payload = {
        preset: state.preset === "agent" ? "agent" : "voice",
        useLocalBridge: Boolean(el.useLocalBridge.checked),
        localBridgeUrl: isValidHttpUrl(el.localBridgeUrl.value)
          ? el.localBridgeUrl.value.trim()
          : DEFAULT_BRIDGE_URL,
        vadAutoInterrupt: Boolean(el.vadAutoInterrupt.checked),
        vadThreshold: clampVadThreshold(rawThreshold),
        toolsJson: state.lastValidToolsJson,
      };
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch (_err) {
      // Ignore storage failures (private mode / quota exceeded).
    }
  }

  function restoreSettings() {
    try {
      if (typeof window.localStorage === "undefined") return;
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const data = JSON.parse(raw);
      if (!data || typeof data !== "object" || Array.isArray(data)) return;

      state.preset = data.preset === "agent" ? "agent" : "voice";
      el.useLocalBridge.checked = typeof data.useLocalBridge === "boolean" ? data.useLocalBridge : false;
      el.localBridgeUrl.value = isValidHttpUrl(data.localBridgeUrl)
        ? data.localBridgeUrl.trim()
        : DEFAULT_BRIDGE_URL;
      el.vadAutoInterrupt.checked = typeof data.vadAutoInterrupt === "boolean" ? data.vadAutoInterrupt : false;
      el.vadThreshold.value = String(clampVadThreshold(data.vadThreshold));
      el.toolsJson.value = isValidToolsArrayJson(data.toolsJson) ? data.toolsJson : "[]";
      state.lastValidToolsJson = el.toolsJson.value;
    } catch (_err) {
      // Fall back cleanly to HTML defaults when storage is unavailable or corrupt.
    }
  }

  function parseToolsConfig(mode, { updateUi = true } = {}) {
    const raw = el.toolsJson.value.trim();
    if (!raw) {
      if (updateUi) {
        el.toolsJson.classList.remove("invalid");
        el.toolsStatus.textContent = "none";
      }
      return [];
    }
    try {
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) {
        throw new Error("Tools must be a JSON array");
      }
      if (updateUi) {
        el.toolsJson.classList.remove("invalid");
        el.toolsStatus.textContent = `${parsed.length} tool(s)`;
      }
      return parsed.map((tool) => {
        if (tool && tool.type === "function" && tool.function && typeof tool.function === "object") {
          if (mode === "openai") {
            return {
              type: "function",
              name: tool.function.name,
              description: tool.function.description || "",
              parameters: tool.function.parameters || { type: "object", properties: {} },
            };
          }
          return tool;
        }
        return tool;
      });
    } catch (err) {
      if (updateUi) {
        el.toolsJson.classList.add("invalid");
        el.toolsStatus.textContent = err.message;
      }
      return null;
    }
  }

  function computeToolsSnapshot({ updateUi = true } = {}) {
    const selectedMode = getSelectedProtocolMode();
    const parsed = parseToolsConfig(selectedMode, { updateUi });
    let dirty = false;
    if (state.connected && state.appliedToolsJson !== null && parsed !== null) {
      dirty = selectedMode !== state.appliedProtocolMode || JSON.stringify(parsed) !== state.appliedToolsJson;
    }
    return { parsed, dirty };
  }

  function syncPresetUI(parsedTools) {
    const count = Array.isArray(parsedTools) ? parsedTools.length : -1;
    const isVoice = count === 0 && !el.useLocalBridge.checked;
    const isAgent = count > 0 && el.useLocalBridge.checked;
    el.presetVoiceBtn.classList.toggle("active", isVoice);
    el.presetVoiceBtn.setAttribute("aria-pressed", String(isVoice));
    el.presetAgentBtn.classList.toggle("active", isAgent);
    el.presetAgentBtn.setAttribute("aria-pressed", String(isAgent));
  }

  function updateToolsPillAndReconnect(snapshot) {
    const { parsed, dirty } = snapshot || computeToolsSnapshot({ updateUi: false });
    if (parsed === null) {
      el.toolsPill.textContent = "Tools: invalid JSON";
      el.toolsPill.className = "pill err";
    } else if (dirty) {
      el.toolsPill.textContent = `Tools: ${parsed.length} (pending reconnect)`;
      el.toolsPill.className = "pill warn";
    } else if (parsed.length === 0) {
      el.toolsPill.textContent = "Tools: Off";
      el.toolsPill.className = "pill";
    } else {
      el.toolsPill.textContent = `Tools: ${parsed.length} (${el.useLocalBridge.checked ? "Bridge" : "Mock"})`;
      el.toolsPill.className = "pill connected";
    }

    el.applyReconnectBtn.hidden = !(state.connected && dirty);
    el.applyReconnectBtn.disabled = state.reconnecting;
  }

  function refreshToolsState() {
    const snapshot = computeToolsSnapshot({ updateUi: true });
    if (Array.isArray(snapshot.parsed)) {
      if (snapshot.parsed.length === 0 && !el.useLocalBridge.checked) {
        state.preset = "voice";
      } else if (snapshot.parsed.length > 0 && el.useLocalBridge.checked) {
        state.preset = "agent";
      }
    }
    syncPresetUI(snapshot.parsed);
    updateToolsPillAndReconnect(snapshot);
    return snapshot;
  }

  function clearBridgeProbeTimersAndAbort() {
    if (state.bridgeProbeDebounceTimer !== null) {
      window.clearTimeout(state.bridgeProbeDebounceTimer);
      state.bridgeProbeDebounceTimer = null;
    }
    if (state.bridgeProbeAbort) {
      try {
        state.bridgeProbeAbort.abort();
      } catch (_err) {
        // ignore
      }
      state.bridgeProbeAbort = null;
    }
  }

  function setBridgeStatusOff() {
    state.bridgeProbeSeq += 1;
    clearBridgeProbeTimersAndAbort();
    el.bridgePill.textContent = "Bridge: off";
    el.bridgePill.className = "pill";
    el.bridgeOfflineHint.hidden = true;
  }

  function setBridgeStatusOffline() {
    el.bridgePill.textContent = "Bridge: offline";
    el.bridgePill.className = "pill err";
    el.bridgeOfflineHint.hidden = false;
  }

  function scheduleBridgeHealthProbe(delayMs = BRIDGE_PROBE_DEBOUNCE_MS) {
    if (state.bridgeProbeDebounceTimer !== null) {
      window.clearTimeout(state.bridgeProbeDebounceTimer);
      state.bridgeProbeDebounceTimer = null;
    }
    if (!el.useLocalBridge.checked) {
      setBridgeStatusOff();
      return;
    }
    state.bridgeProbeDebounceTimer = window.setTimeout(() => {
      state.bridgeProbeDebounceTimer = null;
      checkBridgeHealth();
    }, delayMs);
  }

  async function checkBridgeHealth() {
    if (state.bridgeProbeDebounceTimer !== null) {
      window.clearTimeout(state.bridgeProbeDebounceTimer);
      state.bridgeProbeDebounceTimer = null;
    }
    if (!el.useLocalBridge.checked) {
      setBridgeStatusOff();
      return;
    }

    const seq = ++state.bridgeProbeSeq;
    if (state.bridgeProbeAbort) {
      try {
        state.bridgeProbeAbort.abort();
      } catch (_err) {
        // ignore
      }
      state.bridgeProbeAbort = null;
    }

    const rawUrl = el.localBridgeUrl.value.trim() || DEFAULT_BRIDGE_URL;
    if (!isValidHttpUrl(rawUrl)) {
      setBridgeStatusOffline();
      return;
    }

    const baseUrl = rawUrl.replace(/\/+$/, "");
    const token = el.localBridgeToken.value.trim();
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    state.bridgeProbeAbort = controller;
    let timeoutId = null;
    if (controller) {
      timeoutId = window.setTimeout(() => controller.abort(), BRIDGE_HEALTH_TIMEOUT_MS);
    }

    // Pass X-Bridge-Token ONLY when non-empty so zero-token default stays a simple preflight-free GET.
    const fetchOpts = { method: "GET", cache: "no-store" };
    if (controller) {
      fetchOpts.signal = controller.signal;
    }
    if (token) {
      fetchOpts.headers = { "X-Bridge-Token": token };
    }

    el.bridgePill.textContent = "Bridge: checking...";
    el.bridgePill.className = "pill";

    try {
      const res = await fetch(`${baseUrl}/health`, fetchOpts);
      if (seq !== state.bridgeProbeSeq || !el.useLocalBridge.checked) return;
      if (!res || !res.ok) {
        setBridgeStatusOffline();
        return;
      }

      let data = null;
      try {
        data = await res.json();
      } catch (_err) {
        data = null;
      }
      if (seq !== state.bridgeProbeSeq || !el.useLocalBridge.checked) return;

      if (data && data.ok === true) {
        const backend = typeof data.backend === "string" && data.backend.trim()
          ? data.backend.trim()
          : "bridge";
        const currentToken = el.localBridgeToken.value.trim();
        if (data.auth_required && !currentToken) {
          el.bridgePill.textContent = `Bridge: ${backend} (token needed)`;
          el.bridgePill.className = "pill warn";
        } else {
          el.bridgePill.textContent = `Bridge: ${backend} ✓`;
          el.bridgePill.className = "pill ok";
        }
        el.bridgeOfflineHint.hidden = true;
      } else {
        setBridgeStatusOffline();
      }
    } catch (_err) {
      if (seq !== state.bridgeProbeSeq || !el.useLocalBridge.checked) return;
      setBridgeStatusOffline();
    } finally {
      if (timeoutId !== null) {
        window.clearTimeout(timeoutId);
      }
      if (state.bridgeProbeAbort === controller) {
        state.bridgeProbeAbort = null;
      }
    }
  }

  function applyPreset(preset) {
    if (preset === "agent") {
      state.preset = "agent";
      el.toolsJson.value = JSON.stringify(SAMPLE_TOOLS, null, 2);
      state.lastValidToolsJson = el.toolsJson.value;
      el.useLocalBridge.checked = true;
      const snapshot = refreshToolsState();
      saveSettings();
      if (state.connected && snapshot.dirty) {
        logEvent("tool", "preset: Voice + Local Agent (click Apply & Reconnect)");
      } else {
        logEvent("tool", "preset: Voice + Local Agent");
      }
      checkBridgeHealth();
    } else {
      state.preset = "voice";
      el.toolsJson.value = "[]";
      state.lastValidToolsJson = "[]";
      el.useLocalBridge.checked = false;
      setBridgeStatusOff();
      const snapshot = refreshToolsState();
      saveSettings();
      if (state.connected && snapshot.dirty) {
        logEvent("tool", "preset: Voice Only (click Apply & Reconnect)");
      } else {
        logEvent("tool", "preset: Voice Only");
      }
    }
  }

  async function copyBridgeCommand() {
    const cmdText = (el.bridgeStartCmd && el.bridgeStartCmd.textContent
      ? el.bridgeStartCmd.textContent.trim()
      : BRIDGE_START_CMD) || BRIDGE_START_CMD;
    let copied = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(cmdText);
        copied = true;
      } catch (_err) {
        copied = false;
      }
    }
    if (!copied) {
      try {
        const ta = document.createElement("textarea");
        ta.value = cmdText;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        copied = typeof document.execCommand === "function" && Boolean(document.execCommand("copy"));
        document.body.removeChild(ta);
      } catch (_err) {
        copied = false;
      }
    }
    if (state.copyFeedbackTimer !== null) {
      window.clearTimeout(state.copyFeedbackTimer);
      state.copyFeedbackTimer = null;
    }
    el.copyBridgeCmdBtn.textContent = copied ? "Copied" : "Copy failed";
    state.copyFeedbackTimer = window.setTimeout(() => {
      state.copyFeedbackTimer = null;
      el.copyBridgeCmdBtn.textContent = "Copy";
    }, 1500);
  }

  function updateControls() {
    const live = state.connected && state.ready;
    el.connectBtn.textContent = state.connected ? "Disconnect" : "Connect";
    el.connectBtn.className = state.connected ? "danger" : "primary";
    el.connectBtn.disabled = state.reconnecting;

    el.wsUrl.disabled = state.connected;
    el.protocolMode.disabled = state.reconnecting;
    el.apiKey.disabled = state.connected;

    el.bargeInBtn.disabled = !live;
    el.micBtn.disabled = !live;
    el.screenBtn.disabled = !live;
    el.textInput.disabled = !live;
    el.sendTextBtn.disabled = !live;

    el.micBtn.textContent = state.micActive ? "Microphone: On" : "Microphone: Off";
    el.micBtn.className = state.micActive ? "active" : "";

    el.screenBtn.textContent = state.screenActive ? "Stop Screen Share" : "Share Screen (1 fps)";
    el.screenBtn.className = state.screenActive ? "active" : "";

    el.framesSent.textContent = String(state.framesSent);
    el.framesSkipped.textContent = String(state.framesSkipped);
    el.framesKey.textContent = String(state.framesKey);
    el.metricUnits.textContent = String(state.unitCount);
    el.metricMic.textContent = state.micActive
      ? (state.mode === "openai" ? "24 kHz" : "16 kHz")
      : "off";
    el.metricMicSub.textContent = `${state.micChunksTx} chunks tx`;
    el.metricAudio.textContent = `${player.getBufferedMs()} ms`;
    el.metricAudioSub.textContent = `${player.chunksRx} chunks rx`;

    updateToolsPillAndReconnect();
  }

  function wsSendJson(obj, { verbose = false } = {}) {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return false;
    state.ws.send(JSON.stringify(obj));
    logEvent("tx", `${obj.type}${obj.event_id ? ` (${obj.event_id})` : ""}`, { verbose });
    return true;
  }

  function wsSendBinary(bytes, label) {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return false;
    state.ws.send(bytes);
    if (label) logEvent("tx", label, { verbose: true });
    return true;
  }

  // ------------------------------------------------------------------ tool invocation bridge

  async function executeToolCall(name, rawArgs, callId, protocol) {
    let args = {};
    if (typeof rawArgs === "string") {
      try {
        args = rawArgs.trim() ? JSON.parse(rawArgs) : {};
      } catch (_err) {
        args = { raw: rawArgs };
      }
    } else if (rawArgs && typeof rawArgs === "object") {
      args = rawArgs;
    }

    const t0 = performance.now();
    logEvent("tool", `call ${name}(${JSON.stringify(args)}) id=${callId}`);
    appendTranscript("tool", `-> ${name}(${JSON.stringify(args)})`);

    let result;
    try {
      result = await window.onToolCall(name, args, { callId, protocol });
    } catch (err) {
      result = { error: err && err.message ? err.message : String(err) };
    }

    const ms = Math.round(performance.now() - t0);
    const serialized = typeof result === "string"
      ? result
      : (JSON.stringify(result ?? null) ?? "{}");
    logEvent("tool", `result ${name} (${ms} ms): ${serialized.slice(0, 180)}`);
    appendTranscript("tool", `<- ${name} (${ms} ms): ${serialized}`);

    if (!state.connected || !state.ws || state.ws.readyState !== WebSocket.OPEN) {
      return;
    }

    if (protocol === "polystrata.v1") {
      wsSendJson({
        type: "input.tool_result",
        tool_call_id: callId,
        content: result ?? null,
      });
    } else {
      wsSendJson({
        type: "conversation.item.create",
        item: {
          type: "function_call_output",
          call_id: callId,
          output: serialized,
        },
      });
      state.responseStartedAt = performance.now();
      state.firstAudioMeasured = false;
      wsSendJson({ type: "response.create" });
    }
  }

  // ------------------------------------------------------------------ protocol handlers

  function buildTurnDetection() {
    const rawThreshold = Number(el.vadThreshold.value);
    const threshold = Number.isFinite(rawThreshold) ? rawThreshold : 0.6;
    return {
      type: "server_vad",
      threshold,
      prefix_padding_ms: 300,
      silence_duration_ms: 500,
      create_response: true,
      interrupt_response: Boolean(el.vadAutoInterrupt.checked),
    };
  }

  function updateVadThresholdReadout() {
    const rawThreshold = Number(el.vadThreshold.value);
    const threshold = Number.isFinite(rawThreshold) ? rawThreshold : 0.6;
    el.vadThresholdValue.textContent = threshold.toFixed(2);
  }

  function sendLiveVadUpdate() {
    if (!state.connected || !state.ready || state.mode !== "openai") return;
    wsSendJson({
      type: "session.update",
      session: { turn_detection: buildTurnDetection() },
    });
  }

  function sendInitialSessionConfig() {
    const instructions = el.systemPrompt.value.trim();
    const tools = parseToolsConfig(state.mode);
    if (tools === null) {
      appendTranscript("error", "Tools JSON is invalid; sending empty tools list.");
    }
    const safeTools = tools || [];
    state.appliedToolsJson = JSON.stringify(safeTools);
    state.appliedProtocolMode = state.mode;

    if (state.mode === "polystrata") {
      const startMsg = {
        type: "session.start",
        input_mode: "omni",
        system_prompt: instructions,
        async_acoustic: true,
        vision_dedup: true,
      };
      if (safeTools.length > 0) {
        startMsg.tools = safeTools;
      }
      wsSendJson(startMsg);
    } else {
      const session = {
        modalities: ["text", "audio"],
        instructions,
        input_audio_format: "pcm16",
        output_audio_format: "pcm16",
        tools: safeTools,
        tool_choice: "auto",
        turn_detection: buildTurnDetection(),
      };
      wsSendJson({ type: "session.update", session });
    }
    updateToolsPillAndReconnect();
  }

  function handleNativeJson(msg) {
    switch (msg.type) {
      case "session.ready":
        state.ready = true;
        setStatus("listening", "Listening");
        appendTranscript(
          "system",
          `session.ready · mode=${msg.input_mode} audio=${msg.has_audio} tts=${msg.has_tts} t2w=${msg.has_t2w} vision=${msg.has_vision} out=${msg.output_sample_rate || 24000}Hz`
        );
        logEvent("rx", "session.ready");
        updateControls();
        break;

      case "text.delta":
        if (state.suppressUntilCancelAck) {
          logEvent("rx", "dropped stale text.delta (barge-in pending)", { verbose: true });
          break;
        }
        if (msg.channel === "think") {
          appendThinkDelta(msg.text || "");
        } else {
          state.speaking = true;
          setStatus("speaking", "Speaking");
          appendAssistantDelta(msg.text || "");
        }
        logEvent("rx", `text.delta[${msg.channel || "speak"}] ${JSON.stringify(msg.text || "")}`, { verbose: true });
        break;

      case "tool.call":
        if (state.suppressUntilCancelAck) break;
        executeToolCall(
          msg.name || "unknown",
          msg.arguments || {},
          msg.tool_call_id || `call_${Date.now()}`,
          "polystrata.v1"
        );
        break;

      case "tts.codes":
        logEvent("rx", `tts.codes unit=${msg.unit_index} n=${(msg.codes || []).length} eos=${Boolean(msg.eos)}`, { verbose: true });
        break;

      case "tts.audio":
        logEvent("rx", `tts.audio unit=${msg.unit_index} seq=${msg.seq} samples=${msg.samples} eos=${Boolean(msg.eos)}`, { verbose: true });
        break;

      case "turn.eos":
        logEvent("rx", `turn.eos unit=${msg.unit_index}`);
        finishAssistantTurn();
        break;

      case "unit.state": {
        state.unitCount += 1;
        const total = msg.timings_ms && typeof msg.timings_ms.total === "number"
          ? `${msg.timings_ms.total.toFixed(1)} ms`
          : "—";
        el.metricAction.textContent = `action: ${msg.action || "idle"}${msg.vision_dedup_skipped ? " (v-skip)" : ""}`;
        el.metricLatency.textContent = total;
        el.metricLatencySub.textContent = msg.timings_ms
          ? `llm ${msg.timings_ms.llm}ms · feed ${msg.timings_ms.feed}ms`
          : "unit.state";
        logEvent("rx", `unit.state #${msg.unit_index} action=${msg.action} total=${total}`, { verbose: true });
        updateControls();
        break;
      }

      case "context.slid":
        appendTranscript("system", `context.slid · dropped=${msg.dropped} pos=${msg.pos} (${msg.ms} ms)`);
        logEvent("rx", `context.slid dropped=${msg.dropped} pos=${msg.pos} ms=${msg.ms}`);
        break;

      case "barge_in.ack":
        state.suppressUntilCancelAck = false;
        player.stop();
        finishAssistantTurn();
        appendTranscript("system", `barge_in.ack · played=${msg.played_ms} ms, replayed=${msg.replayed_tokens} tok`);
        logEvent("rx", `barge_in.ack restored=${msg.restored} replayed=${msg.replayed_tokens}`);
        updateControls();
        break;

      case "session.closed":
        logEvent("rx", `session.closed reason=${msg.reason || ""}`);
        break;

      case "error":
        setStatus("error", `Error: ${msg.code || "error"}`);
        appendTranscript("error", `[${msg.code || "error"}] ${msg.message || JSON.stringify(msg)}`);
        logEvent("err", `${msg.code || "error"}: ${msg.message || ""}`);
        break;

      default:
        logEvent("rx", `native:${msg.type}`, { verbose: true });
        break;
    }
  }

  function handleNativeBinary(arrayBuffer) {
    const bytes = new Uint8Array(arrayBuffer);
    if (bytes.byteLength < AUDIO_OUT_HEADER_BYTES || bytes[0] !== BIN_TAG_AUDIO_OUT) {
      logEvent("rx", `binary tag=0x${bytes[0]?.toString(16) || "??"} len=${bytes.byteLength}`, { verbose: true });
      return;
    }
    if (state.suppressUntilCancelAck) {
      logEvent("rx", "dropped stale 0x11 pcm24k (barge-in pending)", { verbose: true });
      return;
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, AUDIO_OUT_HEADER_BYTES);
    const unitIdx = view.getUint32(1, true);
    const seq = view.getUint32(5, true);
    const pcm = bytes.subarray(AUDIO_OUT_HEADER_BYTES);

    if (state.responseStartedAt > 0 && !state.firstAudioMeasured) {
      const ttfa = Math.round(performance.now() - state.responseStartedAt);
      state.firstAudioMeasured = true;
      el.metricLatency.textContent = `${ttfa} ms`;
      el.metricLatencySub.textContent = "first audio (TTFA)";
    }

    state.speaking = true;
    setStatus("speaking", "Speaking");
    player.enqueuePcm16Bytes(pcm);
    logEvent("rx", `0x11 pcm24k unit=${unitIdx} seq=${seq} bytes=${pcm.byteLength}`, { verbose: true });
    updateControls();
  }

  function handleOpenAiJson(msg) {
    switch (msg.type) {
      case "session.created":
        logEvent("rx", `session.created id=${msg.session?.id || ""}`);
        sendInitialSessionConfig();
        break;

      case "session.updated":
        state.ready = true;
        setStatus("listening", "Listening");
        appendTranscript("system", `session.updated · model=${msg.session?.model || "MiniCPM-o 5.5"} modalities=${(msg.session?.modalities || ["text", "audio"]).join(",")}`);
        logEvent("rx", "session.updated");
        updateControls();
        break;

      case "input_audio_buffer.speech_started":
        if (el.vadAutoInterrupt.checked) {
          player.stop();
        }
        setStatus("listening", "Speech detected");
        logEvent("rx", "input_audio_buffer.speech_started");
        break;

      case "input_audio_buffer.speech_stopped":
      case "input_audio_buffer.committed":
      case "input_audio_buffer.cleared":
        logEvent("rx", msg.type, { verbose: true });
        break;

      case "response.created":
        state.unitCount += 1;
        state.responseStartedAt = performance.now();
        state.firstAudioMeasured = false;
        el.metricAction.textContent = `response: ${msg.response?.id || state.unitCount}`;
        logEvent("rx", `response.created id=${msg.response?.id || ""}`);
        updateControls();
        break;

      case "response.output_item.added":
        if (msg.item && msg.item.id && msg.item.name) {
          state.openaiItemNames.set(msg.item.id, msg.item.name);
        }
        logEvent("rx", `response.output_item.added type=${msg.item?.type || ""}`, { verbose: true });
        break;

      case "response.content_part.added":
        logEvent("rx", `response.content_part.added type=${msg.part?.type || ""}`, { verbose: true });
        break;

      case "response.audio_transcript.delta":
      case "response.text.delta":
        if (state.suppressUntilCancelAck) {
          logEvent("rx", `dropped stale ${msg.type} (cancel pending)`, { verbose: true });
          break;
        }
        state.speaking = true;
        setStatus("speaking", "Speaking");
        appendAssistantDelta(msg.delta || "");
        logEvent("rx", `${msg.type} ${JSON.stringify(msg.delta || "")}`, { verbose: true });
        break;

      case "response.audio.delta":
        if (state.suppressUntilCancelAck) {
          logEvent("rx", "dropped stale response.audio.delta (cancel pending)", { verbose: true });
          break;
        }
        if (msg.delta) {
          if (state.responseStartedAt > 0 && !state.firstAudioMeasured) {
            const ttfa = Math.round(performance.now() - state.responseStartedAt);
            state.firstAudioMeasured = true;
            el.metricLatency.textContent = `${ttfa} ms`;
            el.metricLatencySub.textContent = "first audio (TTFA)";
          }
          state.speaking = true;
          setStatus("speaking", "Speaking");
          player.enqueuePcm16Bytes(base64ToBytes(msg.delta));
          updateControls();
        }
        logEvent("rx", `response.audio.delta len=${msg.delta ? msg.delta.length : 0}`, { verbose: true });
        break;

      case "response.function_call_arguments.delta":
        logEvent("rx", `fn_args.delta ${msg.delta || ""}`, { verbose: true });
        break;

      case "response.function_call_arguments.done": {
        if (state.suppressUntilCancelAck) break;
        const fnName = msg.name || state.openaiItemNames.get(msg.item_id) || "unknown";
        const callId = msg.call_id || msg.item_id || `call_${Date.now()}`;
        executeToolCall(fnName, msg.arguments || "{}", callId, "openai");
        break;
      }

      case "response.audio_transcript.done":
      case "response.audio.done":
        logEvent("rx", msg.type, { verbose: true });
        break;

      case "response.done": {
        const status = msg.response?.status || "completed";
        state.suppressUntilCancelAck = false;
        if (status === "cancelled") {
          player.stop();
        }
        if (state.responseStartedAt > 0 && !state.firstAudioMeasured) {
          const totalMs = Math.round(performance.now() - state.responseStartedAt);
          el.metricLatency.textContent = `${totalMs} ms`;
          el.metricLatencySub.textContent = `response (${status})`;
        }
        el.metricAction.textContent = `status: ${status}`;
        logEvent("rx", `response.done status=${status}`);
        finishAssistantTurn();
        updateControls();
        break;
      }

      case "error": {
        const errObj = msg.error || msg;
        const code = errObj.code || errObj.type || "error";
        const message = errObj.message || JSON.stringify(errObj);
        if (code === "response_cancel_not_active") {
          state.suppressUntilCancelAck = false;
        }
        setStatus("error", `Error: ${code}`);
        appendTranscript("error", `[${code}] ${message}`);
        logEvent("err", `${code}: ${message}`);
        break;
      }

      default:
        logEvent("rx", `openai:${msg.type}`, { verbose: true });
        break;
    }
  }

  // ------------------------------------------------------------------ microphone capture

  function flushMicChunk(targetRate) {
    const chunkSamples = Math.round(targetRate / 10); // 100 ms packets (1600 @ 16k, 2400 @ 24k)
    while (state.micQueuedSamples >= chunkSamples) {
      const out = new Int16Array(chunkSamples);
      let written = 0;
      while (written < chunkSamples && state.micSampleQueue.length > 0) {
        const head = state.micSampleQueue[0];
        const take = Math.min(chunkSamples - written, head.length);
        out.set(head.subarray(0, take), written);
        written += take;
        if (take === head.length) {
          state.micSampleQueue.shift();
        } else {
          state.micSampleQueue[0] = head.subarray(take);
        }
      }
      state.micQueuedSamples -= chunkSamples;

      const pcmBytes = int16ToLittleEndianBytes(out);
      if (state.mode === "polystrata") {
        const framed = new Uint8Array(1 + pcmBytes.byteLength);
        framed[0] = BIN_TAG_AUDIO_PCM16;
        framed.set(pcmBytes, 1);
        wsSendBinary(framed, `0x01 pcm16k (${chunkSamples} samples)`);
      } else {
        wsSendJson(
          { type: "input_audio_buffer.append", audio: bytesToBase64(pcmBytes) },
          { verbose: true }
        );
      }
      state.micChunksTx += 1;
      el.metricMicSub.textContent = `${state.micChunksTx} chunks tx`;
    }
  }

  function onMicFloatSamples(float32Chunk, srcRate) {
    if (!state.micActive || !state.connected || !state.ready || !float32Chunk.length) return;
    const dstRate = state.mode === "openai" ? OPENAI_IN_RATE : NATIVE_IN_RATE;
    if (!state.micResampler || state.micResampler.srcRate !== srcRate || state.micResampler.dstRate !== dstRate) {
      state.micResampler = new StreamingResampler(srcRate, dstRate);
    }

    // Accumulate raw AudioWorklet quanta into ~100 ms blocks before continuous-phase resampling.
    state.micRawQueue.push(float32Chunk);
    state.micRawSamples += float32Chunk.length;
    const rawBlockSamples = Math.max(128, Math.round(srcRate / 10));
    if (state.micRawSamples < rawBlockSamples) return;

    const merged = new Float32Array(state.micRawSamples);
    let offset = 0;
    for (const part of state.micRawQueue) {
      merged.set(part, offset);
      offset += part.length;
    }
    state.micRawQueue = [];
    state.micRawSamples = 0;

    const pcm16 = state.micResampler.process(merged);
    if (!pcm16.length) return;
    state.micSampleQueue.push(pcm16);
    state.micQueuedSamples += pcm16.length;
    flushMicChunk(dstRate);
  }

  async function startMic() {
    if (state.micActive) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const origin = window.location.origin && window.location.origin !== "null"
        ? window.location.origin
        : "http://127.0.0.1:8080";
      appendTranscript("error", `Microphone API unavailable. Open this page via ${origin} (secure loopback context).`);
      return;
    }

    try {
      player.ensureContext();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });
      state.micStream = stream;

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const micCtx = new AudioCtx();
      state.micCtx = micCtx;
      if (micCtx.state === "suspended") {
        await micCtx.resume();
      }
      const source = micCtx.createMediaStreamSource(stream);
      state.micSource = source;
      const sinkGain = micCtx.createGain();
      sinkGain.gain.value = 0;
      sinkGain.connect(micCtx.destination);
      state.micSinkGain = sinkGain;

      const dstRate = state.mode === "openai" ? OPENAI_IN_RATE : NATIVE_IN_RATE;
      state.micResampler = new StreamingResampler(micCtx.sampleRate, dstRate);
      state.micRawQueue = [];
      state.micRawSamples = 0;
      state.micSampleQueue = [];
      state.micQueuedSamples = 0;

      let node = null;
      if (micCtx.audioWorklet && typeof AudioWorkletNode === "function") {
        const workletCode = `
          class MicCaptureProcessor extends AudioWorkletProcessor {
            process(inputs) {
              const ch = inputs[0] && inputs[0][0];
              if (ch && ch.length) {
                this.port.postMessage(new Float32Array(ch));
              }
              return true;
            }
          }
          registerProcessor("mic-capture-processor", MicCaptureProcessor);
        `;
        const blobUrl = URL.createObjectURL(new Blob([workletCode], { type: "application/javascript" }));
        try {
          await micCtx.audioWorklet.addModule(blobUrl);
          const worklet = new AudioWorkletNode(micCtx, "mic-capture-processor");
          worklet.port.onmessage = (ev) => onMicFloatSamples(ev.data, micCtx.sampleRate);
          source.connect(worklet);
          worklet.connect(sinkGain);
          node = worklet;
        } finally {
          URL.revokeObjectURL(blobUrl);
        }
      } else {
        const proc = micCtx.createScriptProcessor(4096, 1, 1);
        proc.onaudioprocess = (ev) => {
          const ch = ev.inputBuffer.getChannelData(0);
          onMicFloatSamples(new Float32Array(ch), micCtx.sampleRate);
        };
        source.connect(proc);
        proc.connect(sinkGain);
        node = proc;
      }

      state.micNode = node;
      state.micActive = true;

      for (const track of stream.getTracks()) {
        track.addEventListener("ended", () => stopMic());
      }

      logEvent("tx", `mic started (${micCtx.sampleRate} Hz -> ${state.mode === "openai" ? "24 kHz" : "16 kHz"} PCM16)`);
      updateControls();
    } catch (err) {
      appendTranscript("error", `Microphone error: ${err.message || err}`);
      await stopMic();
    }
  }

  async function stopMic() {
    state.micActive = false;
    state.micResampler = null;
    state.micRawQueue = [];
    state.micRawSamples = 0;
    state.micSampleQueue = [];
    state.micQueuedSamples = 0;

    if (state.micNode) {
      try {
        if (state.micNode.port) state.micNode.port.onmessage = null;
        state.micNode.onaudioprocess = null;
        state.micNode.disconnect();
      } catch (_err) {
        // ignore
      }
      state.micNode = null;
    }
    if (state.micSource) {
      try {
        state.micSource.disconnect();
      } catch (_err) {
        // ignore
      }
      state.micSource = null;
    }
    if (state.micSinkGain) {
      try {
        state.micSinkGain.disconnect();
      } catch (_err) {
        // ignore
      }
      state.micSinkGain = null;
    }
    if (state.micStream) {
      for (const track of state.micStream.getTracks()) {
        try {
          track.stop();
        } catch (_err) {
          // ignore
        }
      }
      state.micStream = null;
    }
    if (state.micCtx) {
      const ctx = state.micCtx;
      state.micCtx = null;
      if (ctx.state !== "closed") {
        try {
          await ctx.close();
        } catch (_err) {
          // ignore
        }
      }
    }
    updateControls();
  }

  // ------------------------------------------------------------------ 1 fps screen share + luma dedup

  function computeLumaVector(video) {
    const ctx = state.screenDedupCanvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(video, 0, 0, DEDUP_SIZE, DEDUP_SIZE);
    const data = ctx.getImageData(0, 0, DEDUP_SIZE, DEDUP_SIZE).data;
    const luma = new Float32Array(DEDUP_SIZE * DEDUP_SIZE);
    for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
      luma[i] = (0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]) / 255.0;
    }
    return luma;
  }

  function meanAbsDiff(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
      sum += Math.abs(a[i] - b[i]);
    }
    return sum / a.length;
  }

  function captureAndSendScreenFrame() {
    if (!state.screenActive || !state.connected || !state.ready || state.screenEncoding) return;
    const video = el.screenVideo;
    if (!video.videoWidth || !video.videoHeight) return;

    const now = performance.now();
    const luma = computeLumaVector(video);
    const isFirstFrame = !state.screenLastLuma;
    const diff = isFirstFrame ? Infinity : meanAbsDiff(luma, state.screenLastLuma);
    const isChanged = isFirstFrame || diff >= SCREEN_DIFF_THRESHOLD;
    const keepaliveDue = !isFirstFrame && (now - state.screenLastKeyframeAt) >= SCREEN_KEYFRAME_MS;
    const isKeyframe = isFirstFrame || keepaliveDue;
    if (!isChanged) {
      if (!keepaliveDue) {
        state.framesSkipped += 1;
        el.framesSkipped.textContent = String(state.framesSkipped);
        logEvent("tx", `screen dedup skip (diff=${diff.toFixed(4)})`, { verbose: true });
        return;
      }
      if (state.speaking) {
        state.framesSkipped += 1;
        el.framesSkipped.textContent = String(state.framesSkipped);
        logEvent("tx", `screen keepalive deferred while speaking (diff=${diff.toFixed(4)})`, { verbose: true });
        return;
      }
    }

    const scale = Math.min(1, SCREEN_MAX_EDGE / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.max(16, Math.round(video.videoWidth * scale));
    const h = Math.max(16, Math.round(video.videoHeight * scale));
    state.screenCaptureCanvas.width = w;
    state.screenCaptureCanvas.height = h;
    el.screenResBadge.textContent = `${w}x${h} @ 1 fps`;

    const cctx = state.screenCaptureCanvas.getContext("2d");
    cctx.drawImage(video, 0, 0, w, h);

    state.screenEncoding = true;
    state.screenCaptureCanvas.toBlob(async (blob) => {
      try {
        if (!blob || !state.screenActive || !state.connected || !state.ready) return;
        const jpegBytes = new Uint8Array(await blob.arrayBuffer());
        let sent = false;
        if (state.mode === "polystrata") {
          const framed = new Uint8Array(1 + jpegBytes.byteLength);
          framed[0] = BIN_TAG_VIDEO_JPEG;
          framed.set(jpegBytes, 1);
          sent = wsSendBinary(framed, `0x02 jpeg ${w}x${h} (${jpegBytes.byteLength} B${isKeyframe ? ", kf" : ""})`);
        } else {
          sent = wsSendJson(
            { type: "input_image_buffer.append", image: bytesToBase64(jpegBytes) },
            { verbose: true }
          );
        }
        if (sent) {
          state.screenLastLuma = luma;
          state.framesSent += 1;
          if (isKeyframe) {
            state.screenLastKeyframeAt = now;
            state.framesKey += 1;
          }
          updateControls();
        }
      } finally {
        state.screenEncoding = false;
      }
    }, "image/jpeg", 0.78);
  }

  async function startScreen() {
    if (state.screenActive) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      appendTranscript("error", "Screen capture API unavailable in this browser context.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 1, max: 2 } },
        audio: false,
      });

      state.screenStream = stream;
      state.screenActive = true;
      state.screenLastLuma = null;
      state.screenLastKeyframeAt = 0;

      el.screenVideo.srcObject = stream;
      el.previewBox.classList.add("has-stream");
      el.screenResBadge.textContent = "starting...";

      for (const track of stream.getTracks()) {
        track.addEventListener("ended", () => stopScreen());
      }

      // Send the first frame once metadata loads, then every 1 s.
      el.screenVideo.onloadedmetadata = () => {
        el.screenVideo.play().catch(() => {});
        captureAndSendScreenFrame();
      };
      state.screenTimer = window.setInterval(captureAndSendScreenFrame, SCREEN_INTERVAL_MS);

      logEvent("tx", "screen share started (1 fps, luma dedup + 25 s keyframe)");
      updateControls();
    } catch (err) {
      appendTranscript("error", `Screen share error: ${err.message || err}`);
      stopScreen();
    }
  }

  function stopScreen() {
    state.screenActive = false;
    state.screenEncoding = false;
    state.screenLastLuma = null;
    state.screenLastKeyframeAt = 0;

    if (state.screenTimer !== null) {
      window.clearInterval(state.screenTimer);
      state.screenTimer = null;
    }
    if (state.screenStream) {
      for (const track of state.screenStream.getTracks()) {
        try {
          track.stop();
        } catch (_err) {
          // ignore
        }
      }
      state.screenStream = null;
    }
    el.screenVideo.onloadedmetadata = null;
    el.screenVideo.srcObject = null;
    el.previewBox.classList.remove("has-stream");
    el.screenResBadge.textContent = "idle";
    updateControls();
  }

  // ------------------------------------------------------------------ connect / disconnect / interrupt / text

  function connect() {
    if (state.connected) return;
    const url = el.wsUrl.value.trim();
    if (!url) return;

    state.mode = el.protocolMode.value === "polystrata" ? "polystrata" : "openai";
    const apiKey = el.apiKey.value.trim();

    // Never put credentials in URL query parameters; pass via Sec-WebSocket-Protocol.
    const protocols = state.mode === "openai" ? ["realtime"] : ["polystrata.v1"];
    if (apiKey) {
      protocols.push(
        state.mode === "openai"
          ? `openai-insecure-api-key.${apiKey}`
          : `bearer.${apiKey}`
      );
    }

    state.unitCount = 0;
    state.micChunksTx = 0;
    state.framesSent = 0;
    state.framesSkipped = 0;
    state.framesKey = 0;
    state.suppressUntilCancelAck = false;
    state.openaiItemNames.clear();
    player.chunksRx = 0;

    player.ensureContext();
    setStatus("connected", "Connecting...");
    el.protoBadge.textContent = `wire: ${state.mode === "openai" ? "openai" : "polystrata.v1"}`;
    logEvent("tx", `connect ${url} subprotocols=[${protocols.map((p) => (p.includes("key.") || p.startsWith("bearer.") ? "<redacted>" : p)).join(", ")}]`);

    let ws;
    try {
      ws = new WebSocket(url, protocols);
    } catch (err) {
      setStatus("error", "Invalid URL");
      appendTranscript("error", `WebSocket error: ${err.message || err}`);
      return;
    }

    ws.binaryType = "arraybuffer";
    state.ws = ws;
    state.connected = true;
    state.ready = false;
    updateControls();

    ws.onopen = () => {
      if (state.ws !== ws) return;
      el.protoBadge.textContent = `wire: ${ws.protocol || (state.mode === "openai" ? "openai" : "polystrata.v1")}`;
      logEvent("rx", `ws open (negotiated=${ws.protocol || "none"})`);
      if (state.mode === "polystrata") {
        sendInitialSessionConfig();
      }
      if (!state.uiMeterTimer) {
        state.uiMeterTimer = window.setInterval(() => {
          el.metricAudio.textContent = `${player.getBufferedMs()} ms`;
        }, 120);
      }
    };

    ws.onmessage = (ev) => {
      if (state.ws !== ws) return;
      if (typeof ev.data === "string") {
        let msg;
        try {
          msg = JSON.parse(ev.data);
        } catch (_err) {
          logEvent("err", `invalid JSON frame: ${ev.data.slice(0, 120)}`);
          return;
        }
        if (state.mode === "polystrata") {
          handleNativeJson(msg);
        } else {
          handleOpenAiJson(msg);
        }
      } else if (ev.data instanceof ArrayBuffer) {
        handleNativeBinary(ev.data);
      }
    };

    ws.onerror = () => {
      if (state.ws !== ws) return;
      setStatus("error", "Socket error");
      logEvent("err", "WebSocket transport error (check server, Origin, or API key)");
    };

    ws.onclose = (ev) => {
      if (state.ws !== ws) return;
      logEvent("rx", `ws closed code=${ev.code} reason=${ev.reason || "none"}`);
      teardownSession(false);
    };
  }

  async function teardownSession(sendClose) {
    const ws = state.ws;
    state.ws = null;
    state.connected = false;
    state.ready = false;
    state.speaking = false;
    state.suppressUntilCancelAck = false;
    state.appliedToolsJson = null;
    state.appliedProtocolMode = null;
    state.activeAssistantBubble = null;
    state.activeThinkBubble = null;

    if (state.uiMeterTimer !== null) {
      window.clearInterval(state.uiMeterTimer);
      state.uiMeterTimer = null;
    }

    stopScreen();
    await stopMic();
    await player.close();

    if (ws && ws.readyState === WebSocket.OPEN) {
      if (sendClose && state.mode === "polystrata") {
        try {
          ws.send(JSON.stringify({ type: "session.close" }));
        } catch (_err) {
          // ignore
        }
      }
      try {
        ws.close(1000, "client_disconnect");
      } catch (_err) {
        // ignore
      }
    }

    setStatus("", "Disconnected");
    el.metricAction.textContent = "action: idle";
    updateControls();
  }

  async function applyAndReconnect() {
    if (state.reconnecting) return;
    state.reconnecting = true;
    updateControls();
    try {
      if (state.connected) {
        await teardownSession(true);
      }
      await new Promise((resolve) => window.setTimeout(resolve, RECONNECT_DELAY_MS));
      if (!state.connected) {
        connect();
      }
    } finally {
      state.reconnecting = false;
      updateControls();
    }
  }

  function sendBargeIn() {
    if (!state.connected || !state.ready) return;
    const playedMs = player.getPlayedMs();
    player.stop();
    state.suppressUntilCancelAck = true;
    finishAssistantTurn();

    if (state.mode === "polystrata") {
      wsSendJson({ type: "control.barge_in", played_ms: playedMs });
    } else {
      wsSendJson({ type: "response.cancel" });
    }
    appendTranscript("system", `interrupt sent (played ${playedMs} ms)`);
    updateControls();
  }

  function sendQuickText(text) {
    const trimmed = text.trim();
    if (!trimmed || !state.connected || !state.ready) return;
    state.suppressUntilCancelAck = false;
    player.ensureContext();
    appendTranscript("user", trimmed);
    state.responseStartedAt = performance.now();
    state.firstAudioMeasured = false;

    if (state.mode === "polystrata") {
      wsSendJson({ type: "input.text", text: trimmed });
      wsSendJson({ type: "unit.commit" });
    } else {
      wsSendJson({
        type: "conversation.item.create",
        item: {
          type: "message",
          role: "user",
          content: [{ type: "input_text", text: trimmed }],
        },
      });
      wsSendJson({ type: "response.create" });
    }
  }

  // ------------------------------------------------------------------ DOM bindings

  el.connectBtn.addEventListener("click", () => {
    if (state.reconnecting) return;
    if (state.connected) {
      teardownSession(true);
    } else {
      connect();
    }
  });

  el.presetVoiceBtn.addEventListener("click", () => applyPreset("voice"));
  el.presetAgentBtn.addEventListener("click", () => applyPreset("agent"));
  el.applyReconnectBtn.addEventListener("click", () => applyAndReconnect());
  el.copyBridgeCmdBtn.addEventListener("click", () => copyBridgeCommand());
  el.retryBridgeBtn.addEventListener("click", () => checkBridgeHealth());

  el.bargeInBtn.addEventListener("click", () => sendBargeIn());

  el.micBtn.addEventListener("click", () => {
    if (state.micActive) {
      stopMic();
    } else {
      startMic();
    }
  });

  el.screenBtn.addEventListener("click", () => {
    if (state.screenActive) {
      stopScreen();
    } else {
      startScreen();
    }
  });

  el.textForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const val = el.textInput.value;
    if (!val.trim()) return;
    el.textInput.value = "";
    sendQuickText(val);
  });

  el.vadAutoInterrupt.addEventListener("change", () => {
    saveSettings();
    sendLiveVadUpdate();
  });

  el.vadThreshold.addEventListener("input", () => {
    updateVadThresholdReadout();
    saveSettings();
  });

  el.vadThreshold.addEventListener("change", () => {
    updateVadThresholdReadout();
    saveSettings();
    sendLiveVadUpdate();
  });

  el.protocolMode.addEventListener("change", () => {
    refreshToolsState();
  });

  el.useLocalBridge.addEventListener("change", () => {
    refreshToolsState();
    saveSettings();
    if (el.useLocalBridge.checked) {
      checkBridgeHealth();
    } else {
      setBridgeStatusOff();
    }
  });

  el.localBridgeUrl.addEventListener("input", () => {
    saveSettings();
    if (el.useLocalBridge.checked) {
      scheduleBridgeHealthProbe(BRIDGE_PROBE_DEBOUNCE_MS);
    }
  });

  el.localBridgeUrl.addEventListener("change", () => {
    saveSettings();
    if (el.useLocalBridge.checked) {
      checkBridgeHealth();
    }
  });

  el.localBridgeToken.addEventListener("input", () => {
    if (el.useLocalBridge.checked) {
      scheduleBridgeHealthProbe(BRIDGE_PROBE_DEBOUNCE_MS);
    }
  });

  el.localBridgeToken.addEventListener("change", () => {
    if (el.useLocalBridge.checked) {
      checkBridgeHealth();
    }
  });

  el.loadSampleToolsBtn.addEventListener("click", () => {
    el.toolsJson.value = JSON.stringify(SAMPLE_TOOLS, null, 2);
    state.lastValidToolsJson = el.toolsJson.value;
    const snapshot = refreshToolsState();
    saveSettings();
    if (state.connected && snapshot.dirty) {
      logEvent("tool", "loaded sample tools; click Apply & Reconnect to apply to the active session");
      appendTranscript("system", "Sample tools loaded. Click Apply & Reconnect to apply tool changes on a fresh session.");
    } else {
      logEvent("tool", `loaded sample tools (${SAMPLE_TOOLS.length})`);
    }
  });

  el.toolsJson.addEventListener("input", () => {
    refreshToolsState();
    saveSettings();
  });

  el.toolsJson.addEventListener("change", () => {
    refreshToolsState();
    saveSettings();
  });

  el.clearTranscriptBtn.addEventListener("click", () => {
    el.transcript.innerHTML = "";
    state.activeAssistantBubble = null;
    state.activeThinkBubble = null;
  });

  el.clearLogBtn.addEventListener("click", () => {
    el.eventLog.innerHTML = "";
  });

  window.addEventListener("beforeunload", () => {
    clearBridgeProbeTimersAndAbort();
    if (state.copyFeedbackTimer !== null) {
      window.clearTimeout(state.copyFeedbackTimer);
      state.copyFeedbackTimer = null;
    }
    if (state.connected || state.micActive || state.screenActive) {
      teardownSession(true);
    }
  });

  restoreSettings();
  updateVadThresholdReadout();
  refreshToolsState();
  updateControls();
  if (el.useLocalBridge.checked) {
    checkBridgeHealth();
  } else {
    setBridgeStatusOff();
  }
})();
