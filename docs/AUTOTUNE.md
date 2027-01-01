# Hardware-Adaptive Auto-Tuner v2

PolyStrata includes a lightweight, zero-dependency autotuner (`polystrata tune` / `tools/autotune.py`)
that automatically measures your hardware, tests high-leverage `strata-poly` speed knobs, saves a verified
profile, and applies it automatically on future server starts.

## Quick start (zero-friction)

```bash
# 1. Zero-arg one-command tune (auto-discovers installed strata-*.json & companion DFlash2/MTP drafters)
python terminal/polystrata.py tune

# 2. Fast tuning pass (~60-120 s)
python terminal/polystrata.py tune --fast

# 3. Preview hardware, Busy-GPU Guard, and planned knobs (0 MiB VRAM touched)
python terminal/polystrata.py tune --probe-only --dry-run

# 4. Run during setup install
python terminal/setup.py --family qwen4 --autotune

# 5. Simulate an 8 GB VRAM / 16 GB RAM PC on larger hardware
python terminal/polystrata.py tune --engine /path/to/strata-poly --model /path/to/model.gguf \
    --max-context 16384 --vram-limit-mb 8192 --ram-limit-mb 16384 --fast
```

## Dual-track presets (`best_lossless` vs `best_max_speed`)

By default (`--preset balanced`), Auto-Tuner v2 searches and records **both** tracks side-by-side without
silently degrading output quality:

1. **`best_lossless` (`quality_tier="lossless"`, active by default)**:
   - Enforces exact `T=0` bit-identical output + valid JSON.
   - Searches companion DFlash2 / MTP drafters (`--dflash2` / `--draft-model`), `--no-draft` (tight VRAM),
     `--window` / `--partial-window` / `--mtp-window`, `--draft-screen`, `--ple-direct`, `--prefill-prefetch`,
     `--vram-pool`, multi-level `--vram-reserve-mib`, `--ram-experts-mib`, POSIX `--pool-uncached`,
     Mac `--swap-adaptive`, `--kv-block-cache` (>8K Qwen4), `--prompt-batch`, `--threads`, `--pin-workers auto`,
     and multi-GPU `--layer-split auto`.
   - On 24 GB Apple Silicon Macs (`mac_24g`), probes the lossless 24 GB closed-loop adaptive memory layer
     (AIMD unified-memory ceiling, direct-mount `.bcs` disk KV, `--ple-direct` with prefetch for PLE models,
     and fast-load) and saves it to the local profile only after passing exact `T=0` parity and memory monitoring checks.
2. **`best_max_speed` (`quality_tier="max_speed"`, explicit quality boundary)**:
   - Jointly searches `--kv q8_0`, `--kv k8v4`, `--kv nvfp4`, `--basinkv --basinkv-hot-quant q8_0`,
     and SM89+ `--hc-fp8` composed with the top lossless drafter/I/O winners (especially impactful on
     8-12 GB cards at 16K-28K context where FP16 KV crowds out routed experts).
   - Every max-speed arm must pass coherence (non-empty, printable, loop-free), valid JSON, and B0 overlap
     checks before verification.
   - Choose `--preset max-speed` during tuning or `--profile max-speed` on `server.py` to activate it explicitly.

## Automatic profile loading on `server.py`

Verified profiles are written atomically to `~/.polystrata/autotune_profiles.json` keyed by a SHA-256
fingerprint of your OS, CPU, effective RAM, VRAM cap, GPU/driver, engine binary, model/draft files, and goal.
Any hardware, driver, engine, or model update automatically invalidates stale entries.

`server.py` defaults to `--profile auto` (precedence: explicit CLI `--profile` > `STRATA_PROFILE` env var > `auto`):
- If a verified matching profile exists, it is applied automatically on startup and on `--switch-on-request` model switches, while preserving explicit flags pinned in `user_args`.
- If no matching profile exists (fresh install or after upgrade), `server.py` starts with 0-diff defaults.
- Override anytime with `--profile lossless`, `--profile max-speed`, `--profile off`, or `STRATA_PROFILE=off` (explicit `--profile off` always overrides `STRATA_PROFILE`).

## Safety guarantees

- **Busy-GPU / Dogfood Guard**: skips GPUs with active compute processes (refuses to start any engine on
  shared multi-GPU servers when all GPUs are occupied).
- **WDDM & CPU headroom**: enforces WDDM VRAM safety margins on 8-12 GB Windows cards and keeps >= 22-25%
  CPU free so desktop apps and Linger stay responsive.
- **Warm-up, Stage 1.5 synergy synthesis, & interleaved Rung 2**: primes page cache before timing `B0`,
  composes top orthogonal winners without grid explosion, and interleaves `B0 -> finalists -> B0` to cancel drift.
- **Ambient monitor & Stage 3 Verification Gate**: watches GPU temperature, active SM clocks, foreign VRAM
  spikes, RAM pressure, and CPU saturation; retries dirty runs once and independently re-verifies winners
  before saving (automatic rollback to `B0` on any failure).

## External workload plugin (`--workload`)

Pass `--workload /path/to/bench.py` with `--config` to run a custom multi-turn or LingerBench suite in Rung 2:

```python
def run_workload(base_url: str, api_key: str, model: str, context: dict) -> dict:
    return {
        "prefill_tok_s": 1800.0,
        "decode_tok_s": 88.5,
        "concurrent_tok_s": 165.0,
        "ttft_ms": 420.0,
        "t0_hash": "...",
        "json_valid": True,
    }
```

## JSON profile schema (`schema_version: 1`)

Run with `--json` or read `~/.polystrata/autotune_profiles.json` for `localmodels` / `Linger` integration.
Each entry remains `schema_version: 1` backward-compatible while adding `preset`, `quality_tier`,
`quality_metrics`, `auto_discovered`, and `tracks` (`best_lossless`, `best_max_speed`).
