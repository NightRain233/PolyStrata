<h1 align="center">PolyStrata</h1>

**English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Türkçe](README.tr.md) · [한국어](README.ko.md) · [Magyar](README.hu.md)

<p align="center">A standalone C++/CUDA/HIP/Metal inference engine built from first principles (not a <code>llama.cpp</code> wrapper) for large MoE models and <code>/v1/realtime</code> voice + vision on everyday PCs and Apple Silicon Macs — zero external CUDA install, free, private, and MIT-licensed.</p>

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img height="28" alt="Used by Linger" src="docs/media/used-by-linger.svg"></a></p>

<p align="center"><img src="docs/media/speed.svg" width="820" alt="Qwen4-35B-A3B decode speed on PolyStrata v0.2.20-poly.20 (shared 0–500 tok/s scale): RTX PRO 6000 492, RTX 4090 D 314, RTX 4060 Ti 104, RTX 5060 Laptop 76.7, Apple M5 Ultra 200.7, M5 Pro 106.5, M3 30.4, M5 16 GB 21.1 tok/s"></p>

## Install

> **Let an AI assistant set it up for you:** ask Claude Code, Cursor, Codex, or Copilot to follow [docs/AI_SETUP.md](docs/AI_SETUP.md) — it checks your PC, installs and verifies the right model, and runs `polystrata tune --fast` for you (or connect the optional [MCP server](docs/MCP_SERVER.md)).

### Step 1 — Install `polystrata`

**macOS (Apple Silicon, M1–M5) or Linux (`x86_64` / `aarch64`):**

```bash
# macOS (Homebrew):
brew install simplexai-labs/tap/polystrata

# macOS or Linux (no sudo, SHA-256 verified):
curl -fsSL https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.sh | sh
```

**Windows (`x86_64`, PowerShell 5.1+ / 7+, no admin required):**

```powershell
irm https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.ps1 | iex
```

**AMD Radeon / Strix Halo:** `v0.2.20-poly.20` ships the 4 core bundles above; AMD users follow [docs/AMD_HIP.md](docs/AMD_HIP.md) / [docs/STRIX_HALO.md](docs/STRIX_HALO.md) (one-line installers auto-detect HIP bundles when published).

**Other install options:** Direct downloads (`tar.gz` / `.zip` + SHA-256 checksums) on [GitHub Releases](https://github.com/simplexai-labs/PolyStrata/releases/latest) · Build from source (CMake, `./setup.sh` / `START-HERE.bat`): [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · Desktop app: [Linger](https://github.com/simplexai-labs/linger/releases/latest) · AI-assisted setup: [docs/AI_SETUP.md](docs/AI_SETUP.md) · Full guide: [docs/INSTALL.md](docs/INSTALL.md).

### Step 2 — Start a model (background, same terminal)

```bash
# Download & start Qwen4-35B-A3B in the background (16 GB RAM: --family qwen4-gsq; voice+vision: --family minicpmo)
polystrata setup --family qwen4 --yes -d

# Or install + run the ~1–2 min hardware auto-tune right away (recommended)
polystrata setup --family qwen4 --yes --autotune -d

# Or serve a supported local GGUF (Qwen4, Muse-Glimmer, Qwen3.6, Gemma 4, LFM2.5, GLM 5.3, MiniCPM-o 5.5, ...)
polystrata serve /path/to/model.gguf -d          # extra engine flags go after --, e.g. -- --batch 4

# Or start an already installed model in the background
polystrata serve -d
```

Check or stop anytime with `polystrata status` and `polystrata stop`. API listens on `http://127.0.0.1:8080/v1` (local only by default; pass `--host 0.0.0.0 --api-key <secret>` to share on your LAN). First model load can take 1–3 minutes while weights map into RAM/VRAM.

### Step 3 — Auto-Tune for your PC (recommended, ~1–2 min)

```bash
# Probe your GPU/RAM, test lossless speedups, and save a verified hardware profile
polystrata tune --fast

# Preview which knobs will be tested without loading a model (0 MiB VRAM)
polystrata tune --probe-only --dry-run
```

By default, Auto-Tune saves a **strictly lossless** (`T=0` bit-identical) profile that applies automatically on every future start (`--profile auto`). For maximum speed with quantized KV cache, run `polystrata tune --fast --preset max-speed` and opt in with `--profile max-speed`. Disable profiles anytime with `--profile off` (or `STRATA_PROFILE=off`); full guide in [docs/AUTOTUNE.md](docs/AUTOTUNE.md).

### Step 4 — Connect Coding Agents or Apps (same terminal)

```bash
polystrata claude     # Claude Code (never edits ~/.claude/settings.json)
polystrata codex      # OpenAI Codex CLI (/v1/responses)
polystrata opencode   # OpenCode (ephemeral OPENCODE_CONFIG_CONTENT)
```

Because `-d` keeps the server running in the background, you stay in the same terminal. If a model is installed but not yet running, `polystrata claude | codex | opencode` automatically starts it in the background (pass `--no-auto-start` to disable; stop with `polystrata stop`). Even when `~/.claude/settings.json` has existing cloud-provider `env` entries, `polystrata claude` applies a temporary `0600` `--settings` override for that process only. Any OpenAI- or Anthropic-compatible app works at `http://127.0.0.1:8080/v1` (`/v1/messages`, browser Monitor: `http://127.0.0.1:8080`). Run `polystrata doctor` for diagnostics or `polystrata update --check` for updates (`brew upgrade polystrata` for Homebrew).

<p align="center"><img src="docs/media/claude-code-demo.gif" width="820" alt="Claude Code in a terminal beside PolyStrata's API Monitor"><br>
<sub>Claude Code on Qwen3.6-35B-A3B UD-Q3_K_M, on the laptop with the 8 GB card, in real time: it adds a <code>--json</code> option to a small program, writes a test for it and runs the tests. The server had read Claude Code's system prompt when it started (<code>"warm_start": true</code>).</sub></p>

## How fast is it?

A token is about ¾ of a word. 60 tok/s is faster than you can read.

- **Writes answers:** how fast the reply appears in a chat.
- **Reads prompt:** how fast PolyStrata takes in a document, code, or chat history.

Featured `v0.2.20-poly.20` release measurements (default settings, `--kv q8_0` / `--kv nvfp4` as noted). Full per-size numbers, sampling conditions, and NIAH checks live on each model page.

| Model | Hardware | Size / Format | Writes answers (tok/s) | Reads prompt (tok/s) | Context / Notes | Page |
| --- | --- | --- | ---: | ---: | --- | --- |
| Qwen4-35B-A3B | NVIDIA RTX 5060 Laptop (8 GB, Windows 11) | `UD-IQ2_XS` (`--kv q8_0`, MTP) | `64.1` (4K) / `67.1` (64K) / `76.7` (128K) | `1,110` (4K) / `1,582` (64K) / `969` (128K) | `6.4 GiB` peak VRAM, `0` OOM; `GSQ-RCO-IQ3_S` `100.2` @ 4K in [qwen4.md](docs/models/qwen4.md) | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | NVIDIA RTX 4060 Ti (16 GB, Windows 11) | `UD-Q4_K_XL` / `NVFP4` (`--kv q8_0`) | `91` (4K) / `80` (64K; `+DF2`: `95`) / `121` (128K) | `3,182` (4K) / `5,307` (64K; `+DF2`: `5,351`) / `5,194` (128K) | `NVFP4` 64K: `104` write / `5,638` read; `2×32K` shared `6.79 s` (`NVFP4`) / `7.75 s` (`UD-Q4`) | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | NVIDIA RTX 4090 D (24 GB, Linux) | `GSQ-RCO-IQ3_S` / `UD-Q4_K_XL` (`--kv nvfp4`) | `314` (64K) / `270` (210K) | `13,268` (64K) / `12,866` (210K) | `UD-Q4_K_XL` partial-cache elastic-KV: `13,895` PP @ 64K / `14,238` PP @ 210K (`0` OOM, `0` swap) | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | NVIDIA RTX PRO 6000 Blackwell (96 GB, Linux) | `UD-Q4_K_XL` + DFlash2 / `NVFP4` (`--kv nvfp4`) | `492` (4K) / `399–408` (64K) | `17.5–18.2K` (4K) / `22.8–23.1K` (64K) | `33.4 GiB` VRAM, `11.3 s` boot; `64×256K` (`16.35M` tok, 75% shared): `76.5 tok/s` med/user, `44.6 ms` p95, `51.3 GiB` VRAM, `212.0 s` wall | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | NVIDIA DGX Spark (GB10, 128 GB UMA, Linux aarch64) | `UD-Q4_K_XL` | `111.5–135.8` (128K / 10K coding) | `5,009` (4K) / `5,213` (64K) / `5,000` (128K) | `C=32` batch-MTP: `631.7 tok/s` (`+63.7%`) | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | Apple M5 (16 GB) / M3 (24 GB), macOS Metal | `GSQ-RCO-IQ3_XXS` (`--kv q8_0`) | M5 16 GB: `21.1` (4K) / `14.9` (64K); M3 24 GB (`+DF2`): `30.4` (4K) / `14.2` (64K) | M3 24 GB: `280.8` (4K) / `226.0` (64K) | M5 16 GB `0.00 MiB` swap; M3 24 GB auto `--ple-direct` (`99.8%` VRAM hit); M4 16 GB runs in [qwen4.md](docs/models/qwen4.md) | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | Apple M5 Pro (64 GB, macOS Metal) | `UD-Q4_K_XL` + DFlash2 (`--kv nvfp4`) | `106.5` (4K) | `3,338` (4K) | `0.00 MiB` swap; `4×128K` `73.7 s` wall (`14.4` agg) | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | Apple M5 Ultra (256 GB UMA, macOS Metal 4) | `UD-Q4_K_XL` + DFlash2 (`--kv nvfp4`) | `200.7` (4K) / `182.5` (64K) | `11,175` (4K) / `12,429` (64K) | Default-ON Native Metal 4 on macOS 26+; `64×256K` 75% shared `11,572` PP / `13,283` sum / `15.5 ms` p95; `4×128K` `24.1 s` wall | [Qwen4](docs/models/qwen4.md) |
| Muse-Glimmer-1.5-30B | Apple M5 Pro (64 GB) / RTX 4090 D (24 GB) / DGX Spark | `UD-Q4_K_XL` + DFlash2 (`--kv q8_0`) | M5 Pro 32K: `33.9`; 4090 D (`T=0`): `345` (4K) / `115` (64K); DGX Spark: `62.8` | M5 Pro 32K: `440.6`; DGX Spark: `3,128.4` | M5 Pro `0` swap (`1.90 ms/rd` draft); RTX PRO 6000 `4×4K` `19.6 ms` max latency (`-83.0%` vs `poly.19`) | [Muse-Glimmer](docs/models/muse.md) |

### Full-duplex voice & vision (`/v1/realtime`)

MiniCPM-o 5.5 35B-A3B (`--family minicpmo`) runs `strata-poly` + `strata-vision` + `strata-omni` together for live audio + 1 fps vision over `/v1/realtime`:

| Hardware | First Audio / Latency | Real-time Speech (Token2Wav) | Peak Memory / Swap |
| --- | --- | --- | --- |
| **NVIDIA RTX 5060 Laptop (8 GB, Windows 11, CUDA 13)** (`mix_q3gud_im` + Vision + `strata-omni.exe`) | `828 ms` first audio (`765 ms` min), `63 ms` barge-in, `2.27×` E2E real-time, `0 ms` underrun | `15.5×` real-time (`RTF 0.0646`) | `6.29 GiB` peak VRAM (`1.6 GiB` free), `0` OOM |
| **NVIDIA RTX 4090 D (24 GB) / RTX PRO 6000 (96 GB, Linux CUDA 13)** (`Q4_K_M` + Vision + `strata-omni`) | 4090 D: `433.4–443.1 ms` warm (`266.0 ms` with `ttfa_first_tokens=4`), `0.38 s` vision TTFT | `28.8×` (4090 D) / `33.4×` (PRO 6000) real-time | `2.34` / `2.49 GiB` omni (`22.8` / `28.9 GiB` LLM+Vis); RTX 4060 Ti 16 GB: `20.7×` / `12.8 GiB` |
| **Apple M5 Pro (64 GB) / M5 (16 GB), macOS Metal** (`Q4_K_M` / `mix_q3gud_im` + `strata-omni`) | M5 Pro 64 GB: 10-min 1 fps soak `P50 138.7 ms` / `P95 195.2 ms`, `first_audio_ms 776.8–840.7 ms`; M5 16 GB: `P50 368.3 ms` | `~14×` (M5 Pro, `RTF 0.069–0.073`) / `~8×` (M5 16 GB, `RTF 0.117–0.129`) | M5 Pro: `0.0 MiB` swap (`20.8 + 4.0 GiB`); M5 16 GB: `0` swap on text/vision/T2W (`8.5 + 4.4 GiB`), `+136.9 MiB` on 60-unit 1 fps soak |

**Benchmark your own PC:** run `polystrata benchmark --prompt-tokens 24000 --markdown` (attaches to your running server and prints a shareable Markdown table; methodology & [comparing with llama.cpp](docs/COMMUNITY_BENCHMARKS.md#comparing-with-llamacpp)). Full `/v1/realtime` details: [docs/REALTIME.md](docs/REALTIME.md) · browser studio: [examples/realtime-demo/](examples/realtime-demo/README.md).

<details>
<summary>Other supported models — speeds (14 more models)</summary>

| Model | 8 GB laptop card<br>writes / reads | RTX 4090 D<br>writes / reads | Page |
| --- | ---: | ---: | --- |
| LFM2.5-24B-A2B | 86 / 4,035 | 365 / 16,669 | [LFM2.5](docs/models/lfm25.md) |
| Flint 40B-A2.5B | 64 / 2,643 | 166 / 6,301 | [Flint](docs/models/flint.md) |
| Qwen3.6-35B-A3B | 106 / 2,483 | 374 / 10,672 | [Qwen3.6](docs/models/qwen36.md) |
| Clover-35B-A3B-Preview | 83 / 2,242 | 250 / 9,891 | [Clover](docs/models/clover.md) |
| Ornith 1.5 | 87 / 2,362 | 273 / 10,038 | [Ornith](docs/models/ornith.md) |
| Gemma 4 26B-A4B | 92 / 2,187 | 281 / 7,575 | [Gemma 4](docs/models/gemma4.md) |
| Tiel Coder 35B-A3B | 89 / 2,517 | 311 / 10,774 | [Tiel Coder](docs/models/tiel.md) |
| MiniCPM-V 4.7 35B-A3B | 79 / 2,263 | 263 / 10,121 | [MiniCPM-V](docs/models/minicpmv.md) |
| Kolibri 1 | 66 / 851 | 157 / 3,276 | [Kolibri 1](docs/models/kolibri.md) |
| GLM 5.3 Flash | needs 32 GB card | needs 68 GB RAM | [GLM](docs/models/glm.md) |
| DeepSeek V4 Flash | needs 32 GB card | needs 80 GB RAM | [DeepSeek](docs/models/deepseek.md) |
| Inkling 2 Mini | 53 / 892 | 221 / 3,106 | [Inkling 2 Mini](docs/models/inkling.md) |
| Groot 19B-A3B 261023 | 97 / 2,785 | 330 / 10,919 | [Groot](docs/models/groot.md) |
| Hy4-Flash | needs 64 GB RAM | needs 64 GB RAM | [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) |

Laptop: RTX 4070 Laptop (8 GB), Core i7-14700HX, 32 GB RAM. Workstation: RTX 4090 D (24 GB), Xeon Gold 6330, 62 GB RAM. Flint is UD-Q3_K_XL on the laptop and UD-Q4_K_XL on the workstation; Kolibri 1 is Q2_K on both. Qwen3.8-Flash-Next (RTX 5070 12 GB, 64 GB RAM, IQ2_XS): 79 tok/s write, 2,090 tok/s read at 32K ([Qwen3.8](docs/models/qwen38.md)). Hy4-Flash (RTX 5090): 90–111 tok/s write, 1,694 tok/s read at 128K. More details: [docs/BACKENDS.md#benchmark](docs/BACKENDS.md#benchmark) and [community results](docs/COMMUNITY_BENCHMARKS.md#the-models-polystrata-adds).

</details>

<details>
<summary>How much RAM it keeps (low-RAM & pinning details)</summary>

`strata-poly` does not duplicate weights already loaded in VRAM in system RAM (Qwen3.6-35B-A3B after a 32K prompt holds 13.1 GiB on Windows and 12.6 GiB on Linux, down from 17.9 / 17.8 GiB). When off-card experts do not fit in free RAM, the engine automatically keeps the hottest ones in a budget of free RAM minus 4 GiB and reads the rest from SSD as needed. Override with `"--ram-experts-mib", "6144"` (smaller cap), `"-1"` (map all), or `"--lock-experts"` (pin in RAM) in `strata-<model>.json`. Full measurements: [docs/BACKENDS.md#less-of-the-pcs-ram-and-vram](docs/BACKENDS.md#less-of-the-pcs-ram-and-vram).

</details>

<p align="center"><img src="docs/media/linger-inkling-3d.gif" width="820" alt="Linger on PolyStrata writing a 3D village"><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a> on PolyStrata: Inkling 2 Mini UD-Q3_K_XL on the laptop with the 8 GB card, about 33 tokens/s, writes a low-poly village in one three.js file, and Linger opens it.</sub></p>

## What you need

- **[Qwen4-35B-A3B](docs/models/qwen4.md):** NVIDIA RTX 20–50 (8 GB+), AMD Radeon (HIP), or Apple Silicon (M1–M5 Metal); 16–48 GB RAM (`UD-Q4_K_XL` recommended at 32 GB+; GSQ-RCO builds from 16 GB).
- **[Muse-Glimmer-1.5-30B](docs/models/muse.md):** NVIDIA CUDA (24 GB+ recommended for 4-bit GGUF / NVFP4) or Apple Silicon Metal (`Apple9`/`Apple10`, 32 GB+; calibrated defaults at 64 GB+). Local GGUF or NVFP4 checkpoint launch.
- **[MiniCPM-o 5.5 35B-A3B](docs/REALTIME.md):** Full-duplex voice + vision (`/v1/realtime`); `strata-omni` accelerated on Apple Silicon Metal (M1–M5) and NVIDIA CUDA (Windows/Linux, `~1.9–2.4 GiB` sidecar VRAM for 8 GB+ GPUs), 16–28 GB RAM.
- **[Qwen3.8-Flash-Next](docs/models/qwen38.md) & [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18):** NVIDIA or AMD (12 GB+ for Qwen3.8, 8 GB+ for Hy4-Flash), 32–64 GB+ RAM; runs on the Strata project's engines.
- **Full model list & sizing guide:** [docs/MODELS.md](docs/MODELS.md) · Multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md) · Mac: [docs/MAC.md](docs/MAC.md) · Full PC requirements: [docs/INSTALL.md#what-you-need](docs/INSTALL.md#what-you-need).

<details>
<summary>Full 18-model compatibility table</summary>

| Model | Graphics card | RAM (default size) | Disk | System |
| --- | --- | --- | --- | --- |
| **[Qwen4-35B-A3B](docs/models/qwen4.md)** | NVIDIA RTX 20–50 (8 GB+), AMD Radeon (HIP), Apple Silicon (M1–M5 Metal) | 16–48 GB (`UD-IQ2_XS` / `GSQ-RCO-IQ2_S` from 16 GB; `UD-Q4_K_XL` at 32 GB+) | 24.5–63.4 GB (Unsloth); 13.4–16.6 GB + 21.8 GB PLE (GSQ-RCO); +0.9 GB images | Windows, Linux, Mac |
| **[Muse-Glimmer-1.5-30B](docs/models/muse.md)** | NVIDIA CUDA (24 GB+ recommended) or Apple Silicon Metal (`Apple9`/`Apple10`, 32 GB+) | 30B dense weights kept in VRAM / unified memory | ~17–32 GB | Windows, Linux, Mac |
| **[MiniCPM-o 5.5 35B-A3B](docs/REALTIME.md)** (experimental, full-duplex voice + vision) | Apple Silicon (M1–M5 Metal) & NVIDIA CUDA (Windows/Linux, `8 GB+`; accelerated `strata-omni`, `~1.9–2.4 GiB` sidecar VRAM) | ~16–28 GB (`mix_q3gud_im` from 16 GB; `Q4_K_M` at 32 GB+) | 15.5–36.9 GB LLM + 1.1 GB vision + 2.4 GB audio/TTS/Token2Wav | Mac, Windows, Linux |
| [Qwen3.8-Flash-Next](docs/models/qwen38.md) | NVIDIA RTX 20–50, or AMD RX 6800/6900, 7700–7900, 9060/9070, AI PRO R9700 (12 GB+) | 32 GB+ (64 GB runs every size) | ~80 GB | Windows, Linux |
| [GLM 5.3 Flash](docs/models/glm.md) | NVIDIA RTX 20+ (tested on 32 GB card) | 96 GB beside a 32 GB card | 79–114 GB (SSD) | Linux |
| [DeepSeek V4 Flash](docs/models/deepseek.md) | NVIDIA RTX 20+ (tested on 32 GB card) | 72 GB beside a 32 GB card | 91 GB (SSD) | Linux |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | NVIDIA RTX 20+ (8 GB+) | ~20 GB beside an 8 GB card | 11–25 GB | Windows, Linux, Mac (beta) |
| [Flint 40B-A2.5B](docs/models/flint.md) | NVIDIA RTX 20+ (8 GB+) | ~22 GB beside an 8 GB card | 18–42 GB | Windows, Linux |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | NVIDIA RTX 20+ (8 GB+); AMD beta | ~21 GB beside an 8 GB card | 13–23 GB | Windows, Linux, Mac (beta) |
| [Clover-35B-A3B-Preview](docs/models/clover.md) | NVIDIA RTX 20+ (8 GB+) | ~20 GB beside an 8 GB card | 13–21 GB | Windows, Linux |
| [Ornith 1.5](docs/models/ornith.md) | NVIDIA RTX 20+ (8 GB+); AMD beta | ~22 GB beside an 8 GB card | 14–24 GB | Windows, Linux |
| [Gemma 4 26B-A4B](docs/models/gemma4.md) | NVIDIA RTX 20+ (8 GB+); AMD beta | ~18 GB beside an 8 GB card | 11–17 GB | Windows, Linux |
| [Tiel Coder 35B-A3B](docs/models/tiel.md) | NVIDIA RTX 20+ (8 GB+); AMD beta | ~21 GB beside an 8 GB card | 14–23 GB | Windows, Linux |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | NVIDIA RTX 20+ (8 GB+); AMD beta | ~25 GB beside an 8 GB card | 16–29 GB | Windows, Linux |
| [Kolibri 1](docs/models/kolibri.md) | NVIDIA RTX 20+ (8 GB+) | ~33 GB beside an 8 GB card | 29–48 GB | Windows, Linux |
| [Groot 19B-A3B 261023](docs/models/groot.md) (experimental) | CUDA/HIP; Q4_K_M text run on 8 GB RTX 5060 (7.05 GiB VRAM, 21.8 GiB RAM) | ~17 GB beside an 8 GB card (Q4_K_M) | 12.5–20.2 GB (+0.9 GB images) | Windows, Linux (images, Q6_K, Q8_0 untested) |
| [Inkling 2 Mini](docs/models/inkling.md) (experimental) | NVIDIA 8 GB+ (run on RTX 4090 D & 8 GB RTX 4070 Laptop) | ~21 GB beside an 8 GB card (UD-Q4_K_XL) | 9–18 GB | Windows, Linux, Mac (beta) |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) | NVIDIA V100–RTX 50 (8 GB+); AMD RX 6000–9000 / Strix Halo; Intel Arc | 64 GB+ (SQ-64), 96 GB (SQ-96), 128 GB (SQ-128) | 130–181 GB (SSD) | Windows, Linux, Mac |

RAM values are setup's estimates; a larger card needs less. Two or three cards can share one model ([docs/MULTI_GPU.md](docs/MULTI_GPU.md)).

</details>

## Which model should I pick?

Press Enter during `polystrata setup` (for example, `polystrata setup --family qwen4`) to accept the recommended size for your RAM and GPU, or pick another family with `--family <name>` and size with `--model <size>`.

<details>
<summary>Model sizes and defaults by family (18 models)</summary>

| Model | Installer default | With less RAM | Other sizes (`--model`) |
| --- | --- | --- | --- |
| **[Qwen4-35B-A3B](docs/models/qwen4.md)** | `UD-Q4_K_XL` (32+ GB); GSQ-RCO `IQ3_XXS` (`qwen4-gsq` / `qwen4-gsq-swift`) | `UD-IQ2_XS`, `UD-Q2_K_XL`, `UD-Q3_K_XL`, `IQ2_S`, `Q2_K_XL` | `UD-IQ4_XS`, `UD-Q6_K_XL`, `UD-Q8_K_XL`, `IQ3_S`, local `qwen4-nvfp4` |
| **[Muse-Glimmer-1.5-30B](docs/models/muse.md)** | Local GGUF (`Q4_K_M`, `Q8_0`) or NVFP4 via `muse_nvfp4_gguf.py` | — | See [docs/models/muse.md](docs/models/muse.md) |
| **[MiniCPM-o 5.5 35B-A3B](docs/REALTIME.md)** (`--family minicpmo`) | `Q4_K_M` (21.2 GB) | `mix_q3gud_im` (15.5 GB) | `Q8_0` (36.9 GB) |
| [Qwen3.8-Flash-Next](docs/models/qwen38.md) | 32 GB: Coder; 48–64 GB: IQ2_XS; 96 GB+: IQ3_S | — | Q2_0, IQ3_XXS, Unsloth 4–8 bit |
| [GLM 5.3 Flash](docs/models/glm.md) | 3.0BIT | UD-IQ2_XXS, REAP50-Q3_K_M | — |
| [DeepSeek V4 Flash](docs/models/deepseek.md) | UD-IQ2_XXS | — | — |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | UD-Q4_K_XL | UD-Q3_K_XL | QAD-Q4_0, UD-Q6_K_XL, Q8_0 |
| [Flint 40B-A2.5B](docs/models/flint.md) | UD-Q4_K_XL (~40 GB+) | UD-Q3_K_XL | UD-Q6_K_XL, Q8_0 |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M |
| [Clover-35B-A3B-Preview](docs/models/clover.md) | Q3_K_M | APEX-I-NANOPLUS | Q4_K_M |
| [Ornith 1.5](docs/models/ornith.md) | APEX-I-COMPACT | APEX-I-MINI | APEX-I-QUALITY |
| [Gemma 4 26B-A4B](docs/models/gemma4.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M, QAT-UD-Q4_K_XL |
| [Tiel Coder 35B-A3B](docs/models/tiel.md) | UD-Q3_K_XL | UD-IQ3_XXS | UD-Q4_K_XL |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | Q4_K_M | mix_q3gud_im | Q6_K |
| [Kolibri 1](docs/models/kolibri.md) | Q4_K_M (~48 GB+) | Q2_K | Q3_K_M |
| [Groot 19B-A3B 261023](docs/models/groot.md) | Q4_K_M | — | Q6_K, Q8_0 |
| [Inkling 2 Mini](docs/models/inkling.md) | UD-Q4_K_XL | UD-Q3_K_XL | UD-Q2_K_XL |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) | SQ-64 (64 GB+), SQ-96 (96 GB+), SQ-128 (128 GB+) | — | — |

</details>

## Using it

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="docs/media/linger-desktop.jpg" width="900" alt="Linger on a Mac: a chat room where agents report their work, beside the Chrome windows they work in"></a><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a>: several agents share one computer and the browser you are already signed in to. A picture from the Linger project.</sub></p>

- **Desktop app:** [Linger](https://github.com/simplexai-labs/linger/releases/latest) (macOS Apple Silicon, Windows, Linux) runs local agents directly on PolyStrata.
- **Background server & terminal:** `polystrata serve -d` / `status` / `stop`, `polystrata chat` (or `polystrata --model <name>`), `polystrata --list-models`, and `polystrata benchmark --prompt-tokens 24000 --markdown` ([more](docs/INSTALL.md#the-terminal)).
- **Hardware-adaptive auto-tuner:** `polystrata tune --fast` (or `--autotune` during setup) saves a verified lossless profile that auto-applies via `--profile auto`; opt into `--profile max-speed` or disable with `--profile off` ([docs/AUTOTUNE.md](docs/AUTOTUNE.md)).
- **Browser Monitor:** open `http://127.0.0.1:8080` for live GPU/CPU/RAM stats, **Requests** ([API request monitor](docs/DETAILS.md#api-request-monitor)), **About**, and model switching across installed models.
- **APIs & thinking effort:** OpenAI-compatible at `http://127.0.0.1:8080/v1`, Anthropic Messages at `/v1/messages`, OpenAI Responses at `/v1/responses` ([setup](docs/DETAILS.md#the-responses-api-and-codex-cli)), and OpenAI Realtime WebSocket at **`/v1/realtime`** (plus native `/v1/duplex/ws`) for MiniCPM-o 5.5 full-duplex voice + vision ([docs/REALTIME.md](docs/REALTIME.md), [browser studio](examples/realtime-demo/README.md)). Set reasoning effort to **off**, **low**, **medium**, or **high** in your client.
- **LAN access:** `polystrata serve -d --host 0.0.0.0 --api-key <secret>`. Always set an API key when listening beyond `127.0.0.1`.
- **Advanced tuning & storage:** optional single-card arena flags live in [docs/DETAILS.md#optional-arena-tuning-on-one-card](docs/DETAILS.md#optional-arena-tuning-on-one-card). File paths, Vision, and batching: [where things are stored](docs/INSTALL.md#where-things-are-stored), [docs/DETAILS.md](docs/DETAILS.md#using-it), [docs/BATCHING.md](docs/BATCHING.md).

## Something went wrong?

- **Slow or unresponsive first load.** Normal for 1–3 minutes while weights load into RAM/VRAM. Wait; if still stuck after 10 minutes, close other apps or pick a smaller size.
- **Interrupted download.** Run `polystrata setup` again (or `START-HERE.bat` / `./setup.sh` from source) — it resumes where it left off.
- **Very slow, heavy disk activity, or "engine stopped unexpectedly".** Not enough free RAM. Close browsers/other apps or choose a smaller quantization (`Q2_0` or `IQ2_XS`).
- **Port 8080 already in use.** Check `polystrata status` / `polystrata stop`, or pass `--port 8081`.

More fixes: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) · Report bugs with `strata-<model>.log` ([location](docs/INSTALL.md#where-things-are-stored)): [Issues](https://github.com/simplexai-labs/PolyStrata/issues) · Security reports: [SECURITY.md](SECURITY.md).

## How does it work?

Models like these usually need servers with hundreds of gigabytes of graphics memory, while a normal PC has 8–32 GB. PolyStrata makes them fit by **sharing the work across your whole PC**. Think of a kitchen: the things you use constantly stay on the counter, and the rest waits in the pantry.

**Under the hood:**

- **VRAM-resident hot expert cache + tiered RAM/NVMe streaming:** weights already in VRAM are not duplicated in system RAM, with automatic free-RAM budgeting and dynamic expert adaptation.
- **Native CUDA/HIP/Metal MoE & quantized kernels + speculative decoding:** built-in MTP, DFlash2, and suffix-lookup drafting.
- **Persistent prefix/conversation KV caching & full-duplex multimodal runtime:** `strata-poly`, `strata-vision`, and `strata-omni` for `/v1/realtime`.

Deep dive: [docs/DETAILS.md](docs/DETAILS.md) · [Paper (PDF)](docs/paper/Strata-Paper.pdf) · Model diagrams: [docs/HOW_IT_WORKS_MODELS.md](docs/HOW_IT_WORKS_MODELS.md).

## Built on PolyStrata

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="https://raw.githubusercontent.com/simplexai-labs/linger/main/assets/linger-story.webp" width="820" alt="Linger in 28 seconds: a laptop opens, sets up a local model and connects apps. Mail, chats and meetings become shared memory. One request assembles an agent team; an agent uses the browser and waits for approval before sending an email. A timely reminder leads to a calendar booking, then the laptop closes."></a><br>
<sub>Linger in 28 seconds: it sets up a local model, connects your apps, turns mail and meetings into memory, and asks before it sends an email.</sub></p>

**[Linger](https://github.com/simplexai-labs/linger)** is an open-source personal agent that runs fully on your PC, with its local models on PolyStrata. It finds what you need across your apps, remembers what matters, and gets things done while you are away. [Docs](https://docs.heylinger.com/) · [GitHub](https://github.com/simplexai-labs/linger)

Built something on PolyStrata? Open an [issue](https://github.com/simplexai-labs/PolyStrata/issues) and we will add it here.

## Credits and license

PolyStrata was created by [VecSzn](https://github.com/VecSzn) and is built on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and its contributors, with parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). FAQ: [docs/FAQ.md](docs/FAQ.md).

- Qwen4-35B-A3B by the [Qwen team](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Unsloth, [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [UkisAI](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF); optional DFlash2 drafters by [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) and [nxtlvltech](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B)); Muse-Glimmer-1.5-30B by Meta.
- Qwen3.8-Flash-Next by the [Qwen team](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), UkisAI Swift 1.5, Unsloth); Hy4-Flash by Tencent.
- GLM 5.3 Flash ([neuralll](https://huggingface.co/neuralll/GLM-5.3-Flash-GSQ-RCO-3.0bit-Q4Kattn-GGUF), Unsloth, patrickbdevaney); Qwen3.6-35B-A3B (Qwen team), Gemma 4 (Google), and DeepSeek V4 Flash (DeepSeek) in [Unsloth](https://huggingface.co/unsloth)'s quantization; LFM2.5-24B-A2B ([Liquid AI](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B), Unsloth, QAD-Q4_0); Flint 40B-A2.5B ([Recursive](https://huggingface.co/RecursiveSI/flint), Unsloth); Inkling 2 Mini ([Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Unsloth).
- Groot 19B-A3B 261023 (GrootTeam, [bartowski](https://huggingface.co/bartowski/GrootTeam_Groot-19B-A3B-261023-GGUF)); Kolibri 1 ([Aleph Alpha](https://huggingface.co/Aleph-Alpha/Kolibri-1), [Hob-forge](https://huggingface.co/Hob-forge/Kolibri-1-GGUF)); Clover-35B-A3B-Preview ([DiffuSpace](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview), [maternion](https://huggingface.co/maternion/Clover-35B-A3B-Preview-GGUF), IsValorum's APEX); Ornith 1.5 (ornith-ai, [mudler](https://huggingface.co/mudler/Ornith-1.5-35B-A3B-APEX-MTP-GGUF)); Tiel Coder 35B-A3B ([peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP), found by [u/Sensitive_Song4219](https://www.reddit.com/r/LocalLLM/comments/1x22inc/comment/pf3r111/)); MiniCPM-V 4.7 35B-A3B ([OpenBMB](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf), brought to PolyStrata by [iMilnb](https://github.com/iMilnb)) and MiniCPM-o 5.5 35B-A3B ([OpenBMB](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)).

All credits: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). PolyStrata is open source under the [MIT License](LICENSE). A few parts and every model have their own licenses ([which ones](docs/HOW_IT_WORKS.md#license)).
