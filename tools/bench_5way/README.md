# Apple Silicon 5-Way Qwen4-35B-A3B Benchmark Suite

Reproducible, 100% JSON-driven benchmark suite comparing **5 Apple Silicon inference engines** on **Qwen4-35B-A3B** across two hardware tiers:

1. **Apple M5 Ultra (64-core GPU · 256 GB Unified Memory · Q4)** — `4K / 16K / 64K / 256K` single-request (Speculative + Plain) & 4-way concurrency (`4×16K indep`, `4×64K indep`, `4×32K shared prefix`)
2. **Apple M4 MacBook (10-core GPU · 16 GB Unified Memory · Q3 SSD Streaming)** — `1K / 4K / 12K / 24K` single-request & 2-way concurrency (`2×4K indep`, `2×8K shared prefix`) + peak Metal / Swap stability

Engines evaluated:
- **PolyStrata** (M5 Ultra: Round 2 decode-optimized Metal build; M4 16 GB: out-of-the-box LingerOpt & Lossless SSD streaming)
- **Splash 1.8.2** (DFlash2 speculative decoding; M4 16 GB requires manual `--max-memory 10400M` tuning)
- **Upstream Strata 0.1.81** (`Niko1221/Strata`, Metal `q4_lite`; M4 16 GB uses `GSQ-RCO-Q3_K_XXS` SSD streaming)
- **oMLX v0.8.6rc2** (MLX `oQ4e` 4-bit on M5 Ultra; `oQ3e` 3-bit with `aggressive` memory guard + Plain on M4 16 GB)
- **llama.cpp** (`Q4_K_XL` with `-ub 2048` on M5 Ultra; `IQ3_XXS` with `q4_0` KV on M4 16 GB)

---

## Executive Overview / 全景对比图

![Apple Silicon 5-Way Overview](charts/polystrata_5way_m5_and_m4_overview.png)

### Dedicated Platform Charts

| Platform | Chart |
|---|---|
| **Apple M5 Ultra (64-core · 256 GB · Q4)** | ![M5 Ultra Q4 5-Way](charts/polystrata_5way_m5_ultra_q4.png) |
| **Apple M4 (10-core · 16 GB · Q3 Streaming)** | ![M4 16 GB Q3 5-Way](charts/polystrata_5way_m4_16gb_q3.png) |

---

## Key Takeaways / 核心结论

- **Large-RAM M5 Ultra (256 GB, Q4)**:
  - **Splash 1.8.2 (DFlash2)** leads speculative decode (`246.8–319.4 tok/s`) and `4×32K` shared-prefix concurrency (`455.8 tok/s`).
  - **oMLX v0.8.6rc2** leads raw Prefill (`8.6k–9.5k`, dashed A8 cap `9.2k–10.4k`) and `4×64K` independent concurrency (`29.0 tok/s`), though its speculative decode drops to `135.3 tok/s` at 256K.
  - **PolyStrata (Round 2 Opt)** is **#2 in GGUF speculative decode at 64K–256K** (`170.3 / 155.9 tok/s`), outperforms **Upstream Strata 0.1.81** in Prefill (`+31%–59%`), 64K/256K MTP (`+3.7% / +6.6%`), 256K Plain (`120.7` vs `116.8`, smallest 4K→256K decay `-8.1%`), and 4-way concurrency (`3.52×` on `4×32K` shared), while beating `llama.cpp` across every metric.
- **Small-RAM Apple M4 (16 GB Unified, Q3 SSD Streaming)**:
  - **PolyStrata** is **#1 in out-of-the-box 16 GB usability, decode speed, shared concurrency, and memory efficiency**: zero manual tuning, `21.4–25.1` (Lossless) / `28.1–31.4 tok/s` (LingerOpt) decode (**+23%–91% faster than manually tuned Splash** and **2.4×–3.2× faster than Upstream Strata / oMLX / llama.cpp**), `#1` on `2×8K` shared concurrency (`7.98 / 12.12` vs Splash `4.42`), and lowest peak Metal (`7.54–7.62 GiB`) & Swap (`2.44–2.56 GiB`).
  - **Splash 1.8.2** fails default startup on both 3-bit models (`not enough free memory`); with manual `--max-memory 10400M` tuning on uniform `UD-IQ3_XXS`, it leads 4K–24K Prefill (`295–352 tok/s`) and `2×4K` independent concurrency (`5.84 tok/s`) at `9.99 GiB` Metal / `4.30 GiB` Swap (on identical `GSQ-RCO-IQ3_XXS`, tuned single-request reaches `15.5–16.9 tok/s` and 2-way concurrency fails startup).
  - **Upstream Strata 0.1.81** (`GSQ-RCO-Q3_K_XXS` streaming) completes single-request at `7.9–9.0 tok/s` decode (`145–198 tok/s` prefill) but crashes on `2×4K` independent concurrency (`exit 1`, arena shrink).
  - **oMLX** requires `aggressive` guard + disabling MTP to complete `12K / 24K` (MTP aborts at 9.7–9.8 GB > hard watermark).

---

## Verified Summary Tables / 实测汇总表

### 1. Apple M5 Ultra (64-core GPU · 256 GB · Q4)

All single-request runs report internal server speed (`pp_srv` / `tg_srv`, `temp=0`, `max_tokens=256`, 8-bit KV, `cache=0`). Concurrency reports end-to-end aggregate throughput `agg_e2e_tps` (`1,024 tokens / wall_s`).

| Engine | Prefill 4K / 16K / 64K / 256K (tok/s) | Speculative Decode 4K / 16K / 64K / 256K (tok/s) | Plain Decode 4K / 16K / 64K / 256K (tok/s) | 4-Way Conc `4×16K / 4×64K / 4×32K shared` (tok/s) |
|---|---:|---:|---:|---:|
| **PolyStrata (Opt, MTP4, `--lookup 0`)** | 6,262 / 6,695 / 6,716 / 6,111 | 174.8 / 178.1 / 170.3 / 155.9 | 131.3 / 126.5 / 125.5 / 120.7 (`-8.1%`) | 55.1 / 17.1 / 169.3 |
| **Splash 1.8.2 (DFlash2)** | 8,437 / 8,493 / 7,828 / 6,935 | **256.2 / 319.4 / 254.5 / 246.8** | *N/A (DFlash2 always on)* | **89.3** / 27.7 / **455.8** |
| **Upstream Strata 0.1.81 (`--suffix-draft 0`)** | 3,937 / 5,113 / 4,940 / 4,496 | 182.2 / 182.5 / 164.3 / 146.2 | 135.9 / 135.0 / 131.1 / 116.8 (`-14.1%`) | 42.8 / 13.2 / 48.1 |
| **oMLX v0.8.6rc2 (oQ4e, noA8)** | **9,103 / 9,527 / 8,684 / 8,558** | 245.5 / 256.9 / 212.6 / 135.3 | **174.2 / 170.8 / 159.1 / 129.9** (`-25.4%`) | 84.3 / **29.0** / 112.2 |
| **llama.cpp (Q4_K_XL, `-ub 2048`)** | 2,966 / 2,937 / 2,797 / 2,454 | 163.4 / 156.8 / 143.7 / 112.5 | 97.1 / 95.1 / 85.9 / 61.8 (`-36.3%`) | 39.2 / 10.6 / 25.8 |

### 2. Apple M4 (10-core GPU · 16 GB Unified · Q3 SSD Streaming)

All runs use HTTP SSE client timing (`pp_cli` / `tg_cli`, `temp=0`, `max_tokens=128`, 4-bit KV). Concurrency reports `agg_e2e` (`256 tokens / wall_s`).

| Engine | Prefill 1K / 4K / 12K / 24K (tok/s) | Decode 1K / 4K / 12K / 24K (tok/s) | 2-Way Conc `2×4K indep / 2×8K shared` (tok/s) | Peak Metal / Swap (GiB) |
|---|---:|---:|---:|---:|
| **PolyStrata LingerOpt (`--lookup 0`)** | **250** / 290 / 253 / 197 | **28.1 / 30.0 / 28.7 / 31.4** | 4.54 / **12.12** | **7.54** / 2.56 |
| **PolyStrata Lossless (`--lookup 0`)** | 219 / 291 / 254 / 202 | 21.4 / 23.1 / 24.2 / 25.1 | 4.09 / 7.98 | 7.62 / **2.44** |
| **Splash 1.8.2 (Tuned 10.4G, `UD-IQ3_XXS`)** | 205 / **352 / 349 / 295** | 17.5 / 15.7 / 16.7 / 17.5 | **5.84** / 4.42 | 9.99 / 4.30 |
| **Upstream Strata 0.1.81 (`Q3_K_XXS` Stream)** | 175 / 198 / 197 / 171 *(Plain; MTP3 145–170)* | 8.8 / 8.8 / 9.0 / 8.9 *(MTP3; Plain 7.9–8.5)* | **Crash (`exit 1`)** / 1.82 | 7.53 / 3.62 *(fp 9.32G)* |
| **oMLX v0.8.6rc2 (`oQ3e`, agg+Plain)** | 118 / 220 / 225 / 191 | 8.9 / 8.8 / 9.5 / 7.9 *(MTP ≥12K OOM)* | 2.36 / 2.71 | 8.91 / 2.51 |
| **llama.cpp (`IQ3_XXS`, `q4_0` KV)** | 42 / 48 / 48 / 49 | 8.4 / 8.3 / 8.5 / 8.5 | 1.27 / 0.97 | 11.53 / 3.92 |

---

## Methodology / 测试口径

- **Protocol**: OpenAI-compatible HTTP `/v1/chat/completions` SSE streaming (`temperature=0.0`, `stream=true`, `stream_options={"include_usage": true}`).
- **Zero Prefix Leakage (`cache=0`)**: Single-request runs and independent concurrency disable prompt/prefix caching (`--conv-cache-mib 0 --shared-prefix-mib 0 --no-radix-prefix` on PolyStrata, `--prompt-cache 0 --conversation-cache-mib 0` on Upstream Strata, `--max-cache-disk 0` plus unique per-request system prefixes `[Eval ...]` / `[Slot ...]` on Splash).
- **Zero N-gram Lookup Copying**: PolyStrata runs with `--lookup 0`; Upstream Strata runs with `--suffix-draft 0`.
- **KV Quantization**: Unified **8-bit KV** on 256 GB M5 Ultra; unified **4-bit KV** (`nvfp4` / `q4_0` / 4-bit) on 16 GB M4.
- **Memory Accounting**: Sampled via macOS `ioreg -c IOAccelerator` (`In use system memory`), `ps` RSS across descendant PIDs, `footprint -p`, and `sysctl -n vm.swapusage` (M4).

---

## Reproducing Charts & Benchmarks / 复现命令

### 1. Re-render All 3 Charts Directly from Verified JSONs

Requires [`uv`](https://docs.astral.sh/uv/) (or Python 3.10+ with `matplotlib` and `numpy`):

```bash
uv run tools/bench_5way/render_5way_all_platforms.py
```

Custom JSON/output paths are also supported:

```bash
uv run tools/bench_5way/render_5way_all_platforms.py \
  --data-dir tools/bench_5way/results \
  --out-dir tools/bench_5way/charts
```

### 2. Re-run Individual Engine Benchmarks

All runner scripts accept explicit paths via CLI flags (`--help` prints all options):

```bash
# M5 Ultra — PolyStrata (Plain, MTP4, optional DFlash2)
python3 tools/bench_5way/bench_polystrata_m5_q4.py \
  --bin ./engine/build-metal/strata-poly \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --tokenizer /path/to/tokenizer \
  --prompt-dir /path/to/prompts_root \
  --out tools/bench_5way/results/m5_ultra_q4_polystrata_r2.json

# M5 Ultra — Splash 1.8.2 (DFlash2)
python3 tools/bench_5way/bench_splash_m5_q4.py \
  --splash-dir /path/to/splash-1.8.2-arm64-macos26 \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --draft-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --prompt-dir /path/to/prompts_root \
  --out tools/bench_5way/results/m5_ultra_q4_splash.json

# M5 Ultra — Upstream Strata 0.1.81
python3 tools/bench_5way/bench_upstream_strata_m5_q4.py \
  --bin /path/to/strata \
  --strata-terminal /path/to/Strata/terminal \
  --prep-dir /path/to/strata_prep \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --prompt-dir /path/to/prompts_root \
  --out tools/bench_5way/results/m5_ultra_q4_upstream_strata.json

# M4 16 GB — Splash 1.8.2 (--mode gsq | ud-iq3)
python3 tools/bench_5way/bench_splash_m4_q3.py \
  --mode ud-iq3 \
  --splash-dir /path/to/splash-1.8.2-arm64-macos26 \
  --model /path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  --draft-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --prompt-dir /path/to/m4_prompts_dir \
  --out tools/bench_5way/results/m4_16gb_q3_splash.json

# M4 16 GB — Upstream Strata 0.1.81 (GSQ-RCO-Q3_K_XXS SSD streaming)
python3 tools/bench_5way/bench_upstream_strata_m4_q3.py \
  --bin /path/to/strata \
  --strata-terminal /path/to/Strata/terminal \
  --prep-dir /path/to/strata_q3k_prep \
  --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
  --prompt-dir /path/to/m4_prompts_dir \
  --out tools/bench_5way/results/m4_16gb_q3_upstream_strata.json
```

---

## Directory Layout

```text
tools/bench_5way/
├── README.md
├── render_5way_all_platforms.py
├── bench_polystrata_m5_q4.py
├── bench_splash_m5_q4.py
├── bench_upstream_strata_m5_q4.py
├── bench_splash_m4_q3.py
├── bench_upstream_strata_m4_q3.py
├── charts/
│   ├── polystrata_5way_m5_and_m4_overview.png
│   ├── polystrata_5way_m5_ultra_q4.png
│   └── polystrata_5way_m4_16gb_q3.png
└── results/
    ├── m5_ultra_q4_polystrata_r2.json
    ├── m5_ultra_q4_splash.json
    ├── m5_ultra_q4_upstream_strata.json
    ├── m5_ultra_q4_verified.json
    ├── m4_16gb_q3_verified.json
    ├── m4_16gb_q3_splash.json
    ├── m4_16gb_q3_upstream_strata.json
    ├── m4_16gb_q3_omlx_agg.json
    └── m4_16gb_q3_omlx_agg_conc_plain.json
```
