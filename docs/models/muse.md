# Muse-Glimmer-1.5-30B

Back to [README.md](../../README.md)

**Muse-Glimmer-1.5-30B** by Meta is a 30B dense multimodal Transformer (`general.architecture`: `muse-glimmer` /
`muse_glimmer`, 52 layers, hybrid Sliding-Window Attention + Global Attention, per-head QK-norm, sigmoid attention
output gate, and dense SwiGLU FFN). Unlike PolyStrata's mixture-of-experts models, every parameter is active on every
token. It reads both text and images, supports structured tool calling and reasoning effort levels, and pairs with an
external DFlash2 block drafter.

> **Status:** The full engine, vision, HTTP server, and one-click installer (`--family muse`) are supported on
> **NVIDIA CUDA** (24 GB+ VRAM; standard GGUFs and lossless NVFP4 dense weights) and **Apple Silicon Metal**
> (`Apple9` / `Apple10`, 32 GB+ unified memory; 64 GB+ recommended for calibrated `Apple10` defaults). Vision runs
> through `strata-vision` on CUDA, Metal, and CPU, and `terminal/serve/` serves OpenAI Chat Completions, OpenAI
> Responses, and Anthropic Messages.

## How fast is it?

All tables below report same-window measurements against strong GPU-native engines on the same hardware (`PP` = prompt
prefill in tokens/s, `TG` = text generation / decode in tokens/s, `agg` / `ss` = aggregate / steady-state concurrent
decode in tokens/s, `TTFT` = time to first token, `ITL p95` = 95th-percentile inter-token latency). Every figure lists
its exact quantization, KV cache format, and drafter settings.

### Apple M5 Pro (20-core GPU, 64 GB UMA, macOS, Metal)

Same-window runs on the exact same `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + DFlash2 (`k=15`, `T=0.6`, `0.00 MiB` swap
across all runs). `Splash 1.9.3` runs with `--activations bf16 --disable-ane --kv-format int8` (true GPU-only lossless;
without `--disable-ane`, Splash offloads part of FFN to Apple's Neural Engine in INT8). `oMLX 0.8.9` (`MLX-4bit` +
DFlash2) is shown as a cross-quant lossless reference from a separate M5 Pro window.

| Workload | PolyStrata (0-env, `--kv q8_0`) | Splash 1.9.3 (bf16, GPU-only) | oMLX 0.8.9 (MLX-4bit, ref) | Notes |
| --- | --- | --- | --- | --- |
| `Solo 600 tok` | `422.9 PP / 176.0 TG` (`ITL p95 71.4 ms`) | `541.2 PP / 222.6 TG` (`ITL p95 62.8 ms`) | — | `0.00 MiB` swap |
| `Solo 4K` | `486.9 PP / 51.1 TG` (`ITL p95 81.8 ms`) | `499.8 PP / 77.8 TG` (`ITL p95 74.6 ms`) | `531.3 PP / 28.6 TG` | PolyStrata `+79%` TG vs oMLX; within `2.6%` of Splash PP |
| `Solo 32K` | `433.4 PP / 48.0 TG` (`ITL p95 84.9 ms`) | `485.2 PP / 62.6 TG` (`ITL p95 80.2 ms`) | `434.8 PP / 30.6 TG` | PolyStrata `+57%` TG vs oMLX |
| `4×32K` shared prefix | `110.5` agg / `116.0` ss (`TTFT p50/p95 935 / 996 ms`, `ITL p95 119.9 ms`) | `133.6` agg / `161.5` ss (`TTFT p50/p95 826 / 826 ms`, `ITL p95 112.1 ms`) | — | `0.00 MiB` swap |
| `8×32K` shared prefix | `144.5` agg / `162.7` ss (`TTFT p50/p95 1,364 / 1,366 ms`, `ITL p95 134.7 ms`) | `171.9` agg / `209.4` ss (`TTFT p50/p95 1,388 / 1,626 ms`, `ITL p95 162.1 ms`) | — | PolyStrata **`-16%` TTFT p95**, **`-17%` ITL p95** |
| `16×32K` shared prefix | `193.4` agg / `193.4` ss (`TTFT p50/p95 1,907 / 1,909 ms`, `ITL p95 86.5 ms`) | `198.8` agg / `234.5` ss (`TTFT p50/p95 1,825 / 3,420 ms`, `ITL p95 300.8 ms`) | — | PolyStrata **`3.5×` tighter ITL p95**, **`-44%` TTFT p95**, `0.00 MiB` swap |

Separate M5 Pro windows: on `128K` context (`--kv nvfp4`, measured in a separate `T=0` window on M5 Pro), PolyStrata
achieves `435.2 PP / 28.5 TG` at `19.6 GiB` memory (vs `oMLX 0.8.9` `385.2 PP / 35.2 TG` at `22.3 GiB`) and passes
`110K` 3-UUID needle recall `3/3`. Opt-in Apple10 Tree16 reached `54.9 TG` on `solo_4k` (`T=0.6`, `0.00 MiB` swap) in a
separate 4-seed window against a `39.7 TG` same-window `0-env` baseline (whereas on the 2-seed window tabulated above,
default `0-env` linear verify was faster at `51.1 TG` vs `48.8 TG` with Tree16, so Tree16 remains opt-in).

Splash 1.9.3 leads solo and aggregate throughput on M5 Pro, while PolyStrata beats `oMLX 0.8.9` by `+57%` to `+79%` in
solo decode and delivers much lower concurrent tail latency under heavy shared-prefix load (`-16%` `TTFT p95` and
`-17%` `ITL p95` at `8×32K`, and **`3.5×` tighter `ITL p95`** (`86.5` vs `300.8 ms`) and **`-44%` `TTFT p95`** (`1,909`
vs `3,420 ms`) at `16×32K`; all 2-seed averages, `0.00 MiB` swap).

### Apple M5 Ultra (64-core GPU, 256 GB UMA, macOS, Metal)

Same-window `0-env` runs on `UD-Q4_K_XL` (`--kv q8_0`, DFlash2 `k=15`, `T=0.6`, `0.00 MiB` swap) vs `Splash 1.9.2`
(`--activations bf16 --disable-ane --kv-format int8`, true GPU-only lossless).

| Workload | PolyStrata (`--kv q8_0`) | Splash 1.9.2 (bf16, GPU-only) | Notes |
| --- | --- | --- | --- |
| `Solo 4K` | `1,415.3 PP / 87.3 TG` (`ITL p95 36.9 ms`, `20.2 GiB` peak Metal) | `158.7 TG` (`ITL p95 27.5 ms`) | `0.00 MiB` swap |
| `Solo 32K` | `1,563.9 PP / 101.2 TG` (`ITL p95 38.6 ms`) | `136.2 TG` (`ITL p95 29.4 ms`) | `74.3%` of Splash decode |
| `4×32K` shared prefix | `210.2` agg (`ss 240.2`, `ITL p95 43.9–50.3 ms`, `21.2 GiB` peak Metal) | `324.7` agg (`ss 383.6`, `ITL p95 38.1 ms`) | `0.00 MiB` swap |
| `8×32K` shared prefix | `337.1` agg (`ss 380.3`, `ITL p95 54.1 ms`, `21.9 GiB` peak Metal) | `473.5` agg (`ss 570.7`, `ITL p95 41.5 ms`) | `0.00 MiB` swap |
| `16×32K` shared prefix | `384.4` agg (`ss 440.8`, `ITL p95 37.7 ms`, `20.7 GiB` peak Metal) | `560.9` agg (`ss 684.5`, `ITL p95 70.5 ms`) | PolyStrata **`1.87×` tighter ITL p95** (`37.7` vs `70.5 ms`) |

Separate M5 Ultra same-window runs:

- **Long-context same-window (`UD-Q4_K_XL`, `--kv q8_0`, `T=0.6`):** `Solo 64K` `1,451.9 PP / 65.3 TG` vs Splash 1.9.2
  `1,660.4 PP / 120.3 TG`; `Solo 128K` `1,256.6 PP / 91.2 TG` vs Splash 1.9.2 `1,484.6 PP / 112.0 TG`.
- **Cold startup (separate M5 Ultra same-window run):** PolyStrata ready in `3.9 s` vs Splash 1.9.2 `22.6 s`
  (**`5.8×` faster**).
- **Quality:** `RULER-KV 64K/128K` `8/8` (`100%` pass; `1,326.3 PP / 136.8 TG`).

Splash 1.9.2 leads raw throughput on M5 Ultra's 64-core GPU, while PolyStrata keeps `16×32K` `ITL p95` **`1.87×`
tighter** (`37.7` vs `70.5 ms`), starts **`5.8×` faster** (`3.9 s` vs `22.6 s`), stays at `0.00 MiB` swap across solo
and concurrent workloads, and passes `RULER-KV 64K/128K` `8/8` (`100%`).

### NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, Linux, CUDA 13)

Same-window runs with DFlash2 speculative decoding (`0-env` default). `PolyStrata` (`NVFP4` and `UD-Q4_K_XL`) and
`Basalt v0.11.0` all pass `RULER-KV 16/16` (`100%`).

#### NVFP4 (`--kv nvfp4`) — PolyStrata vs Basalt v0.11.0

| Workload | PolyStrata (`--kv nvfp4`) | Basalt v0.11.0 | Notes |
| --- | --- | --- | --- |
| `Solo 4K` | `7,581 PP / 236.1 TG` (`38.9–41.3 GB` VRAM) | `12,580 PP / 635.0 TG` | — |
| `Solo 64K` | `9,039 PP / 578.6 TG` | `11,006 PP / 802.0 TG` | — |
| `Solo 128K` | **`7,588 PP / 759.0 TG`** | `8,932 PP / 432.0 TG` | PolyStrata **`+75.7%` decode** |
| `Solo 256K` | `5,626 PP / 313.7 TG` | `6,542 PP / 609.1 TG` | — |
| `Concurrent 4×4K` (agg TG) | **`249.4`** | `47.2` | **`5.3×`** |
| `Concurrent 8×4K` (agg TG) | **`302.2`** | `300.0` | `+0.7%` |
| `Concurrent 4×64K` (agg TG) | **`22.0`** | `21.5` | `+2.3%` |
| `Concurrent 8×32K` (agg TG) | **`49.7`** | `47.5` | `+4.6%` |
| `Concurrent 16×32K` (agg TG) | **`59.4`** | `47.7` | **`+24.5%`** |

#### UD-Q4_K_XL (`--kv q8_0`) — PolyStrata vs [Strata](https://github.com/Niko1221/Strata) v0.1.94

| Workload | PolyStrata (`--kv q8_0`) | [Strata](https://github.com/Niko1221/Strata) v0.1.94 | Notes |
| --- | --- | --- | --- |
| `Solo 4K` | **`8,872 PP / 464.7 TG`** (`52.8–53.5 GB` VRAM) | `11,451 PP / 318.3 TG` | PolyStrata **`+46.0%` decode** |
| `Solo 64K` | **`8,280 PP / 211.4 TG`** | `9,254 PP / 125.2 TG` | PolyStrata **`+68.8%` decode** |
| `Solo 128K` | **`8,003 PP / 488.3 TG`** | `7,192 PP / 127.0 TG` | PolyStrata **`+11.3%` PP**, **`3.84×` decode** |
| `Solo 256K` | `6,085 PP / 464.2 TG` | — | — |
| `Concurrent` (`0-env`, agg TG) | `4×4K 162.6`, `8×4K 202.4`, `4×64K 25.2`, `8×32K 41.2`, `16×32K 53.2` tok/s | — | — |

With `NVFP4`, Basalt v0.11.0 leads `4K`, `64K`, and `256K` solo runs, while PolyStrata leads `128K` solo decode by
`+75.7%` and wins every tested concurrent workload (`5.3×` at `4×4K`, `+24.5%` at `16×32K`); with `UD-Q4_K_XL`,
PolyStrata beats the Strata project (`v0.1.94`) by `+46.0%` to `3.84×` in decode across `4K–128K` and passes
`RULER-KV 16/16` (`100%`).

### NVIDIA DGX Spark (GB10, 128 GB UMA, Linux aarch64, CUDA 13)

Same-window Native `NVFP4` + DFlash2 (`0.00 MiB` swap). `SGLang 1.0.1` solo runs (`*`) and `Basalt 0.11.0` concurrent
runs (`*`) were measured on the same machine in an adjacent window; all other rows (including `SGLang 1.0.1` concurrent
runs) are same-window.

| Workload | PolyStrata (`--kv nvfp4` / `q8_0`) | vLLM 0.36.0 (`fp8` KV) | SGLang 1.0.1 (`bf16` KV) | Basalt 0.11.0 (`int8` KV) |
| --- | --- | --- | --- | --- |
| `Solo 4K` (PP / TG) | `2,086 / 49.2` (`q8_0`: `2,077 / 45.6`) | `1,423 / 45.1` | `1,170 / 37.5*` | `2,728 / 47.0` |
| `Solo 64K` (PP / TG) | `1,823 / 43.9` (`q8_0`: `1,888 / 41.1`) | `1,302 / 34.7` | `1,059 / 36.0*` | `2,698 / 48.3` |
| `Solo 128K` (PP / TG) | `1,461 / 41.3` (`q8_0`: `1,512 / 37.2`) | `1,176 / 32.7` | `977 / 42.7*` | `2,065 / 41.7` |
| `Solo 256K` (PP / TG) | `1,071 / 34.3` (`q8_0`: `1,130 / 39.4`) | `985 / 33.3` | `853 / 38.6*` | `1,525 / 35.1` |
| `Solo Peak Memory / Boot` | `47.2–48.6 GiB` / `20.0 s` (`q8_0`: `47.2–50.0 GiB` / `17.0 s`) | `91.8–92.2 GiB` / `85.1 s` | `82.0–83.3 GiB*` | `43.3–46.0 GiB` / `1.0 s` |
| `4×4K` concurrent (agg TG) | `123.6` (`q8_0`: `113.8`) | `399.8` | `66.5` | `56.1*` |
| `8×4K` concurrent (agg TG) | `297.6` (`q8_0`; `nvfp4`: `182.0`) | `789.7` | `562.1` | `85.9*` |
| `16×4K` concurrent (agg TG) | `346.4` (`q8_0`; `nvfp4`: `228.1`) | `556.8` | `575.2` | `95.0*` |
| `16×32K` concurrent (agg TG) | `356.3` (`q8_0`; `nvfp4`: `337.9`) | `509.0` | `126.5` | `17.6*` |
| `64×4K` concurrent (agg TG) | **`623.4`** (`nvfp4`, `61.7 GiB`) | `603.0` (`91.6 GiB`) | `355.0` (`87.0 GiB`) | `87.3*` (`58.2 GiB`) |

On DGX Spark, PolyStrata beats `vLLM 0.36.0` on all four solo prefills and decodes (`--kv nvfp4`: `+8.7%` to `+46.6%`
prefill and `+2.9%` to `+26.5%` decode; `--kv q8_0`: `+14.7%` to `+46.0%` prefill and `+1.1%` to `+18.4%` decode) using
nearly half the solo memory (`~47–50 GiB` vs `92 GiB`, `47.2–50.0 GiB` vs `91.8–92.2 GiB`) and `4.3×–5.0×` faster solo
startup (`17.0–20.0 s` vs `85.1 s`). Compared with `SGLang 1.0.1`, PolyStrata beats all four solo prefills (`+25.6%` to
`+78.2%`), `4×4K` (`1.86×`), `16×32K` (`2.8×`), and `64×4K` (`1.76×`), and outperforms `Basalt 0.11.0` by
`2.2×–20.3×` across every concurrent workload (`7.1×` at `64×4K`, `20.3×` at `16×32K`). `Basalt 0.11.0` leads solo
prefill and startup time, and `vLLM 0.36.0` and `SGLang 1.0.1` lead `8×4K–16×4K` (with `vLLM` also leading `4×4K` and
`16×32K`), while PolyStrata leads all tested engines at `64×4K` (`623.4` at `61.7 GiB` vs `vLLM 0.36.0` `603.0` at
`91.6 GiB`, `SGLang 1.0.1` `355.0` at `87.0 GiB`, and `Basalt 0.11.0` `87.3*` at `58.2 GiB`).

### NVIDIA RTX 4090 D (24 GB VRAM, Linux, CUDA 13)

Same-window runs on `UD-Q4_K_XL` + DFlash2 (`k=15`, `T=0.6`, `0-env` default) vs
[Strata](https://github.com/Niko1221/Strata) v0.1.94 (`--kv q8_0` + DFlash2 `k=15`, `T=0.6`).

| Workload | PolyStrata (`--kv q8_0`) | PolyStrata (`--kv nvfp4`) | [Strata](https://github.com/Niko1221/Strata) v0.1.94 (`--kv q8_0`) | PolyStrata vs the Strata project |
| --- | --- | --- | --- | --- |
| `Solo 4K` | `4,470 PP / 113.7 TG` (`18.5 GiB`) | `4,363 PP / 123.3 TG` (`18.5 GiB`) | `3,974 PP / 101.8 TG` (`17.7 GiB`) | **`+12.5%` PP**, **`+11.8%` TG** (`+21.2%` w/ `nvfp4`) |
| `Solo 64K` | `3,984 PP / 96.1 TG` (`19.0 GiB`) | `3,606 PP / 106.9 TG` (`18.7 GiB`) | `2,974 PP / 67.7 TG` (`17.7 GiB`) | **`+34.0%` PP**, **`+41.9%` TG** (`+57.8%` w/ `nvfp4`) |
| `Solo 128K` | `3,406 PP / 85.1 TG` (`19.4 GiB`) | — | `2,420 PP / 63.5 TG` (`18.1 GiB`) | **`+40.8%` PP**, **`+34.1%` TG** |
| `Solo 256K` | `2,638 PP / 71.0 TG` (`20.3 GiB`) | `2,026 PP / 81.4 TG` (`19.3 GiB`) | `1,763 PP / 51.2 TG` (`19.0 GiB`) | **`+49.7%` PP**, **`+38.7%` TG** (`+59.1%` w/ `nvfp4`) |
| `Concurrent (0-env)` | `4×4K 266.1` / `4×64K 234.4` / `8×32K 344.1` / `16×4K 635.0` tok/s (`20.8–22.5 GiB` VRAM) | `4×64K 223.9` / `8×32K 312.8` (`20.1–20.2 GiB`) | — | Fits up to `C=16` on a single 24 GB card; `RULER-KV 64K/128K` PASS |

On a single 24 GB RTX 4090 D, PolyStrata beats the Strata project (`v0.1.94`) across every context from `4K` to `256K`
(`+12.5%` to `+49.7%` prefill and `+11.8%` to `+41.9%` decode with `--kv q8_0`, or up to `+59.1%` decode with
`--kv nvfp4`) while fitting up to 16 concurrent streams (`635.0` tok/s at `16×4K`) and passing `RULER-KV 64K/128K`.

## What you need

Because Muse-Glimmer-1.5-30B is a 30B dense model, interactive speeds require fitting the weights and KV cache inside
GPU VRAM or Apple Silicon unified memory.

| | |
| --- | --- |
| **NVIDIA CUDA** | **24 GB VRAM or more** recommended for 4-bit GGUF (`Q4_K_M`) or lossless NVFP4 weights; 48–96 GB VRAM for larger quantizations (`Q8_0`), long contexts, or concurrent batch serving. Supports `fp16`, `--kv q8_0`, and `--kv nvfp4` KV caches, KV Copy-on-Write (`CoW`) shared prefix, and solo/batch DFlash2 speculative decoding. |
| **Apple Silicon (Metal)** | **Apple Silicon Mac (`Apple9` / `Apple10`, e.g., M4 / M5)** with **32 GB+ unified memory** for 4-bit GGUF (`Q4_K_M`); **64 GB+ unified memory** enables calibrated `Apple10` defaults, `Q4_K` planar/wide kernels, KV CoW shared prefix, and solo/batch DFlash2. |
| **Vision (images)** | Supported by `strata-vision` on CUDA, Metal, and CPU (`<\|patch\|>`, `<\|image_start\|>`, `<\|image_end\|>`). |
| **System** | Linux, Windows (CUDA), or macOS 15+ (Apple Silicon Metal). |

Memory sizes above are architectural sizing guides for a 30B dense checkpoint (on Apple M5 Pro 64 GB UMA, `UD-Q4_K_XL`
with `--kv q8_0` ran with `0.00 MiB` swap across solo and `16×32K` concurrent workloads).

## Running Muse-Glimmer-1.5-30B

### One-click setup

Install Muse-Glimmer-1.5-30B with `--family muse` (the interactive `./setup.sh` and `START-HERE.bat` menus also include
**Muse-Glimmer-1.5-30B**):

```bash
# Interactive setup
polystrata setup --family muse
# Or run setup.py directly
python3 terminal/setup.py --family muse

# Non-interactive install (recommended 4-bit size)
polystrata setup --family muse --model UD-Q4_K_XL --yes
```

The installer automatically downloads everything needed from Hugging Face:

- **Main model** — one of four Unsloth Dynamic GGUF sizes from
  [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF):
  - `UD-Q4_K_XL` (recommended, 4-bit)
  - `UD-Q3_K_XL` (least memory, 3-bit)
  - `UD-Q6_K_XL` (near-lossless, 6-bit)
  - `Q8_0` (8-bit)
- **Vision encoder** — the companion `Q8_0` vision projector (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 2.1 GB) for
  image understanding.
- **DFlash2 drafter** — the official SafeTensors drafter
  ([meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant))
  into `drafters/muse-dflash2/` (under the PolyStrata data directory, storing `config.json` and `model.safetensors`)
  for speculative decoding.

For KV cache compression during setup, Linux/Windows CUDA setup (`setup.py` / `polystrata setup`) uses `--kv`
(`--kv fp16` default on CUDA, `--kv q8_0` to cut KV memory roughly in half, or `--kv nvfp4` on NVIDIA CUDA SM80+),
while Apple Silicon macOS setup uses `--poly-kv` (defaults to `q8_0` when omitted; pass `--poly-kv fp16` or
`--poly-kv nvfp4` to override). When launching `strata-poly` directly, use `--kv` on every platform.

### From an existing GGUF

Launch a single `muse-glimmer` GGUF file or a downloaded model folder directly with the packaged CLI (background mode `-d`):

```bash
polystrata serve /path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf -d --kv q8_0
# or pass the downloaded model folder directly:
polystrata serve /path/to/muse-glimmer-dir/ -d --kv q8_0
```

When you pass a folder, `polystrata serve` automatically:

- Selects the main `muse-glimmer` model GGUF and attaches a sibling `mmproj` vision projector (`mmproj*.gguf`) for image
  input (override anytime with `--mmproj /path/to/mmproj.gguf`).
- Skips incompatible GGUF-format DFlash drafters (for example `dflash-*.gguf` with `general.architecture` set to
  `dflash` or `dflash2`) with a non-blocking warning, so they are neither mis-selected as the main model nor passed to
  `strata-poly` to crash startup.

For DFlash2 speculative drafting on CUDA and Metal, `strata-poly` loads Hugging Face `safetensors` weights rather than
GGUF DFlash files (passing a GGUF DFlash file explicitly to `--draft` exits with an error). `--draft` accepts either:

- a Hugging Face DFlash2 folder containing `model.safetensors` and `config.json` with `dflash_config` (for example
  `--draft /path/to/dflash2-hf/`), or
- a DFlash2 `.safetensors` file paired with its sibling `config.json` containing `dflash_config` (for example
  `--draft /path/to/dflash2-hf/model.safetensors`).

A sibling `*dflash*.safetensors` file in the same model folder also auto-attaches when a sibling `config.json`
containing `dflash_config` is present; otherwise standalone `.safetensors` drafters are skipped with a warning.

Once ready, connect Coding Agents directly in the same terminal (`polystrata claude`, `polystrata codex`,
`polystrata opencode`), and check or stop the server anytime with `polystrata status` / `polystrata stop`.

For low-level direct engine invocation (or a `terminal/strata-muse-glimmer.json` run config), run `strata-poly`
directly:

```bash
strata-poly --serve \
  --model /path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --max-context 32768 \
  --kv q8_0
```

Add `--draft-model /path/to/dflash2-hf/` (or `/path/to/dflash2-hf/model.safetensors` with a sibling `config.json`) to
enable solo and concurrent batch DFlash2 drafting on CUDA and Metal — GGUF DFlash files are not supported.

### Converting a ModelOpt NVFP4 checkpoint (NVIDIA CUDA)

If you have a Hugging Face ModelOpt QAT NVFP4 checkpoint and a template `muse-glimmer` GGUF (for metadata and tokenizer
tables), convert it losslessly to a PolyStrata `block_nvfp4` GGUF using `terminal/tools/muse_nvfp4_gguf.py` (standard
library + `numpy`, no PyTorch required, under 2 GiB RAM):

```bash
python3 terminal/tools/muse_nvfp4_gguf.py \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --template-gguf /path/to/Muse-Glimmer-1.5-30B-template.gguf \
  --outfile /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --verify
```

`--verify` checks bit-exact dequantization parity against the source safetensors (`--verify-all` checks every layer and
tensor).

## API, thinking and tool calling

When served through `terminal/serve/server.py`, Muse-Glimmer-1.5-30B works with all three PolyStrata APIs (OpenAI Chat
Completions `/v1/chat/completions`, OpenAI Responses `/v1/responses`, and Anthropic Messages `/v1/messages`) as well as
the one-command Coding Agent launchers (`polystrata claude`, `polystrata codex`, `polystrata opencode`):

- **Tokenizer:** extracts the embedded tokenizer from the GGUF (`llama4` GPT-4o pre-tokenizer pattern, cleanly
  disambiguated even when a GGUF declares `tokenizer.ggml.pre = "inkling2"`).
- **Turn boundaries:** keeps `<|eom|>` internal between reasoning/commentary and final/tool turns; only `<|eot|>` and
  `<|end_of_text|>` stop generation.
- **Reasoning effort:** supports `low`, `medium`, `high`, and `xhigh` (`off` / `none` / `minimal` map to `low`, and
  `max` maps to `xhigh` to satisfy the model's chat template).
- **Tool calling:** parses `<atem:function_calls>` (`<atem:invoke>` / `<atem:parameter>`) into standard streaming and
  non-streaming tool calls and normalizes assistant `tool_calls` arguments to JSON objects for the chat template.
- **KV cache formats:** `fp16` (default on CUDA), `q8_0` (default on Apple Silicon Metal), and `nvfp4` (NVIDIA CUDA
  SM80+ and Apple Silicon Metal). Pass `--kv` to Linux/Windows CUDA setup or directly to `strata-poly`, and
  `--poly-kv` to Apple Silicon macOS setup.

## Engine details

- **Hybrid SWA / Global attention:** rolling ring buffer on SWA layers and growable KV cache on Global layers, with
  shared-prefix KV Copy-on-Write (`CoW`) on supported CUDA (`sm_80+`) and Metal configurations.
- **NVFP4 dense kernels (CUDA):** native NVFP4 dense weight execution and `head_dim = 128` NVFP4 KV attention paths on
  supported NVIDIA GPUs.
- **Apple Silicon Metal (`Apple9` / `Apple10`):** fused `Q4_K` decode/prefill kernels, Q8/NVFP4 MPP attention, and
  solo/batch DFlash2 drafting. See [docs/MAC.md](../MAC.md) and [docs/BACKENDS.md](../BACKENDS.md).
