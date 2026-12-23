# Engine options (`strata-poly`) and which setting wins

> **How this page was made.** An AI (the Claude language model) wrote it by reading the code. A person did not write it by
> hand, and nothing here comes from a measurement. The sources are: `terminal/serve/server.py` and
> `terminal/serve/server_parts/`, `terminal/strata_control/`, `engine/src/poly/main.cpp` and `engine.cpp`, and the
> `strata-poly --help` text of release poly.16 (Windows, CUDA), which is the block under
> [Engine options](#engine-options-strata-poly). Nothing here was run to check a default or a limit. If this page and the code
> disagree, the code is right: please say so in an issue.
>
> **Written against** PolyStrata 0.2.20, release tag `v0.2.20-poly.16` (commit `bb3381bda`), with strata-poly engine 0.1.66.
> Later releases can differ.

A setting can come from four places. They interact, and this page says how.

| Where | Example | What reads it |
| --- | --- | --- |
| **Server flags** | `server.py --config strata-x.json --port 8080 --parallel 4` | The Python server |
| **Run config keys** | `"parallel": 4` in `strata-<model>.json` | The Python server ([RUN_CONFIG_KEYS.md](RUN_CONFIG_KEYS.md)) |
| **Engine options** | `"args": ["--kv", "q8_0", "--max-context", "262144"]` | The engine (`strata-poly`). The server passes them through. |
| **Environment** | `"env": {"STRATA_KVA": "1"}` or a real environment variable | The engine and the server ([SETTINGS.md](SETTINGS.md)) |

This page covers `strata-poly`, PolyStrata's own engine (the one that runs Qwen4, Qwen3.6, Gemma, LFM and others). The PolyStrata
project's engine (`strata`, for Qwen3.8-Flash-Next) has a different list of options and is not covered here.

**Numbers in `args`:** write plain digits (`"262144"`, never `"262,144"`). The engine reads them with C `atoi` and stops at the
first character that is not a digit, without a message, so `262,144` becomes 262. Details are in
[RUN_CONFIG_KEYS.md](RUN_CONFIG_KEYS.md#writing-the-file-by-hand).

## Who wins

1. **A server flag beats the same config key.** The server writes the flag over the config it read. Exceptions:
   - `--tokenizer`: the config's `"tokenizer"` wins, when it is set.
   - `--lazy`, `--strict-model` and `--switch-on-request`: either the flag or the key turns it on; neither can turn it off.
   - `--mcp-config`: its servers are added to the config's `mcp_servers`. For a name in both, the file wins.
   - `--split-serve`: its two cards are written into the config's `split_serve` object, which keeps its other keys.
   - `--batch-groups`: added to `args`. The start stops if `--batch-groups` is already in `args`.
   - `--parallel`: the start stops if `--batch` or `--slots` is in `args`.
2. **`user_args` beats `args`** for the same flag. A hand edit of `args` is moved to `user_args` at the start
   ([RUN_CONFIG_KEYS.md](RUN_CONFIG_KEYS.md#args-args_written-user_args)).
3. **A config key against an engine option in `args`** depends on the key. For most keys, the option already in `args` wins and
   the key does nothing. Three keys replace the option instead: `shared_prefix_mib`, `shared_prefix_dir` and
   `conversation_cache_dir`. `radix_prefix` also wins over `--radix-prefix` and `--no-radix-prefix`. A cache-bias flag
   on the server command line also removes its twin from `args`. See
   [the second table](#config-keys-that-become-engine-options).
4. **An environment variable against an engine option** is decided option by option; the engine's help says which. Some say
   "a flag overrides the variable" (`--ple-direct`). Others say the variable wins (`STRATA_POOL_UNCACHED`, `STRATA_DEFER_RANK`,
   `STRATA_GPU_SKIP_WEIGHT`, and `STRATA_ROUTE_TAIL_SKIP` in place of `--tail-skip`). Read the option's own line in the
   [engine options](#engine-options-strata-poly).
5. **The config's `"env"` is applied last**, after the server picks which cards the engine sees. It can override that choice.

## Server flags and their config keys

Every flag of `server.py`. "Key" is the run-config key that sets the same thing. A dash means the flag has no key.

| Flag | Key | Notes |
| --- | --- | --- |
| `--engine mock\|strata` | - | Default `mock`, a test engine. Real models need `strata`; the run scripts pass it. |
| `--config FILE` | - | The run config. |
| `--host ADDR` | `host` | Default `127.0.0.1`. |
| `--port N` | **none** | Default `8095`. The server does **not** read a `"port"` key. Setup uses it only to write `--port` in the run script. |
| `--tokenizer DIR` | `tokenizer` | The config's key wins. |
| `--gpu LIST` | `gpu` | `"0,2"` is a layer split. |
| `--parallel N` | `parallel` | Becomes engine `--batch N`. |
| `--max-active-decode V` | `max_active_decode` | Also `STRATA_MAX_ACTIVE_DECODE`. |
| `--decode-quantum V` | `decode_quantum` | `0`, or 8..4096; default 64. Also `STRATA_DECODE_QUANTUM`. |
| `--batch-groups V` | - | `auto` or a positive number. Becomes engine `--batch-groups`. |
| `--max-queue N` | `max_queue` | 0..4096. |
| `--queue-timeout S` | `queue_timeout` | 0.1..600. Needs a max queue. |
| `--batch-telemetry` / `--no-batch-telemetry` | `batch_telemetry` | |
| `--replicas N` | `replicas` | |
| `--split-serve P,D` | `split_serve` | |
| `--api-key K` / `--no-api-key` | `api_key` | `"none"` in the key means no key. Also `STRATA_API_KEY`. |
| `--mcp-config FILE` | `mcp_servers` | |
| `--offline` | - | No remote image URLs, no MCP or tool subprocesses. |
| `--open` | `open_browser` | The key can only turn it off (`false`). |
| `--lazy` | `lazy_load` | |
| `--api-monitor` | `api_monitor` | |
| `--strict-model` | `strict_model` | Also `STRATA_STRICT_MODEL=1`. |
| `--switch-on-request` | `switch_on_request` | |
| `--fit-max-tokens`, `--no-fit-max-tokens` | `fit_max_tokens` | On by default. `--fit-max-tokens` is kept for old scripts. |
| `--idle-unload S` | `idle_unload_s` | |
| `--min-free-vram-mib N` | `min_free_vram_mib` | |
| `--before-load CMD` | `before_load` | |
| `--slot-save-path DIR` | `slot_save_path` | |
| `--pin-dir DIR` | `pin_dir` | `strata-poly`. |
| `--cache-dir DIR` | `cache_dir` | `strata-poly`; pins go in `<dir>/pins`. |
| `--pin-cache-mib N` | `pin_cache_mib` | |
| `--conversation-cache-dir DIR` | `conversation_cache_dir` | |
| `--conversation-cache-disk-dir DIR` | `conversation_cache_disk_dir` | |
| `--conversation-cache-disk-mib N` | `conversation_cache_disk_mib` | |
| `--conversation-cache-disk-queue-mib N` | `conversation_cache_disk_queue_mib` | |
| `--conversation-cache-disk-min-tokens N` | `conversation_cache_disk_min_tokens` | |
| `--conversation-cache-prefault-mib N` | `conversation_cache_prefault_mib` | |
| `--shared-prefix-mib N` | `shared_prefix_mib` | |
| `--shared-prefix-dir DIR` | `shared_prefix_dir` | Needs `--shared-prefix-mib` above 0. |
| `--prefill-cache-bias F` | `prefill_cache_bias` | 0..16. Given on the command line, it also removes the same option from `args`. |
| `--prefill-cache-bias-max N` | `prefill_cache_bias_max` | `0` or 32..1048576. |
| `--prefill-prefetch` | `prefill_prefetch` | |
| `--reasoning-budget-tokens N` | `reasoning_budget_tokens` | |
| `--script-filter MODE` | `script_filter` | `off`, `auto`, `ban-cjk`. |
| `--thinking-max-codeblocks N` | `thinking_max_codeblocks` | |
| `--ready-file FILE` | - | Writes a JSON record when the API is up. |
| `--shutdown-timeout S` | - | 0..300. |
| `--script`, `--script-cycle`, `--script-delay`, `--owner-fd` | - | Test and launcher internals. |

## Config keys that become engine options

At every start the server builds the engine's command line from `args` plus these keys (`engine_args()` in `server.py`). Only
the command line changes, never the file. "Engine knows it?" says whether `strata-poly` parses the flag.

| Config key | Engine option it adds | Engine knows it? | Rule |
| --- | --- | --- | --- |
| `parallel` | `--batch N` | yes | Not added if `--batch` or `--slots` is in `args`. Above 16 is cut to 16. 1 or less adds nothing. |
| several cards in `gpu`, `layer_split` | `--layer-split S` | yes | Not added if already in `args`, or if `--peer-device` is in `args`. |
| `pin_dir`, `cache_dir` | `--pin-dir DIR` | yes | `strata-poly` only. Not added if already in `args`. |
| `pin_cache_mib` | `--pin-cache-mib N` | yes | Only above 0. |
| `shared_prefix_mib`, `shared_prefix_dir` | `--shared-prefix-mib`, `--shared-prefix-dir` | yes | **The key replaces** the same option in `args`. A size of 0 removes the option. |
| `radix_prefix` | `--radix-prefix` | yes | **The key replaces** `--radix-prefix` and `--no-radix-prefix` in `args`. `false` adds `--no-radix-prefix` only when `STRATA_RADIX_PREFIX` is set. |
| `conversation_cache_dir` | `--conversation-cache-dir DIR` | yes | **The key replaces** the option in `args`. Made absolute. |
| `conversation_cache_disk_mib` | `--conversation-cache-disk-mib N` | yes | Added only when `conversation_cache_dir` is set and N is above 0. |
| `conversation_cache_disk_dir`, `..._disk_mib`, `..._disk_queue_mib`, `..._disk_min_tokens`, `..._prefault_mib` | environment `STRATA_POLY_CONV_DISK_DIR`, `..._DISK_MIB`, `..._DISK_QUEUE_MIB`, `..._DISK_MIN_TOKENS`, `STRATA_POLY_CONV_PREFAULT_MIB` | env | Passed as environment variables, not as flags. A bad number stops the start. |
| `conversation_cache_mib` | none | - | Only read to tell whether the RAM cache is on. Put `--conversation-cache-mib` in `args`. |
| `ram_experts_mib` | `--ram-experts-mib N` | yes | N must be -1 or more. Not added if already in `args`. |
| `pool_uncached` | `--pool-uncached` | yes | Not added if `--pool-uncached` or `--no-pool-uncached` is in `args`. |
| `basinkv: true`, plus `basinkv_resident`, `_cap`, `_index`, `_kv_quant`, `_alpha`, `_beta` | `--basinkv`, `--basinkv-resident`, ... | yes | Each only if not already in `args`. `--kv-sparse` counts as `--basinkv`. |
| `prefill_cache_bias`, `prefill_cache_bias_max`, `prefill_prefetch` | `--prefill-cache-bias`, `--prefill-cache-bias-max`, `--prefill-prefetch` | yes | The bias is added when it is above 0 and up to 16. The max is added only with a bias. |
| `drafting`, `mtp` | `--no-draft`, or removes `--draft-model` | yes | See [Guessing ahead](#guessing-ahead---window---mtp-window-drafting---batch). |
| `trace_events` | `--trace-events` | yes | Added when true and the engine file contains the option. |
| `reasoning_effort` | - | - | `--reasoning-effort` in `args` is not an engine option. The server removes it from `args` and uses it as this key. |
| `vision` section | `--vision` | **no** | Added only for the Strata project's engine. `strata-poly` reads a prompt's pictures with no flag. |
| `vram_elastic`, `vram_segment_mib` | `--vram-elastic`, `--vram-segment-mib` | **no** | Not added for `strata-poly`. |
| `split_skip_if_fits` | `--split-skip-if-fits` | **no** | Added on a layer split. See the note below. |
| `pool_cores` | `--pool-cores TEXT` | **no** | See the note below. |
| `expert_profile_save`, `expert_profile_save_every` | `--expert-profile-save`, `--expert-profile-save-every` | **no** | See the note below. |
| `draft_costs` | `--draft-costs FILE` | **no** | Added only when the engine file contains the option, so never for `strata-poly`. |
| `effort_position: "end"` | `--tail-role-token` | **no** | Not added for `strata-poly`, which gets the position from the server another way. |
| `user_args` | merged into `args` | - | Your value wins for the same flag. |
| `threads` | none | - | Does **not** add `--threads`. It sets `OMP_NUM_THREADS` and the picture reader's thread count. Put `"--threads", "N"` in `args` to set the engine's. |

**Note: keys whose option `strata-poly` does not parse.** `strata-poly` stops with `unknown option ...` and exit code 2 for any
option it does not know (the end of the option loop in `main.cpp`). The server has no check for `pool_cores`,
`expert_profile_save` and `split_skip_if_fits` when the engine is `strata-poly`. From the code, setting one of them for
`strata-poly` should stop the engine at start. **This was not run.** Try it on a spare config before relying on it. Where the
engine has its own option, use that: `--pin-workers` places CPU threads, in place of `pool_cores`.

### Options the server adds by itself

These appear in the engine's command line without any key of yours:

- `--conversation-cache-min-tokens 1024`, when `--conversation-cache-mib` is above 0, the option is not already given, and the
  engine file contains the option.
- `--trace-events`, when `STRATA_TRACE_EVENTS` is true (in `"env"` or the environment) and the engine knows it.
- **Windows, Qwen4 (`arch: qwen4exp`, or a name with `qwen4`):** `--vram-reserve-mib` is raised to the card's display-driver
  floor (1280 MiB from 15 GiB, 960 from 9.5, 640 from 5.5) when it is the old value of 512, and added when missing. It is not
  changed if you set it in `user_args`. The engine also gets `STRATA_RAM_KEEP_GIB` (a fifth of the PC's RAM, 5 to 8 GiB)
  unless you give your own RAM option (`--ram-experts-mib`, `--resident-budget-gib`, ...) or set that variable. Turn it off
  with `STRATA_NO_QWEN4_MEMORY_GUARD=1`.
- A card short of VRAM: the server moves work off the GPU, never a smaller context (`vram_fit.py`). Your own values are kept.
- A **saved tuning** (`strata tune`) is laid over the config unless `STRATA_NO_PRESET` is set.

## Guessing ahead: `--window`, `--mtp-window`, `drafting`, `--batch`

These interact the most. This is from the engine's help and the server code:

- `--window N` is the most tokens that go through the model at once: the one that is known, plus guesses after it. `1` means no
  guessing. The engine's default is **8** (the block that guesses adds 3; 4 for GLM 5.3 Flash). Setup does not write
  `--window`, so a config that has one was edited by hand.
- `--mtp-window N` is the draft block's own window, from `1` up to `--window`. Default: 8 on Qwen4 when `--window` is 8 or
  more, else 4.
- `--no-draft` runs no guessing block. The config's `"mtp": false` or `"drafting": "off"` adds it and removes the other draft
  options.
- `"drafting": "mtp"` removes a `--draft-model` that is a DFlash2 `.safetensors` (or, for Qwen4, not a `.gguf`) and any
  `--no-draft`. `"dflash2"` counts as DFlash2 only if `args` has `--draft-model` or `--dflash2`; otherwise it counts as `mtp`.
  `"auto"` or no key: as `args` say.
- `--lookup N` guesses from earlier repeats in the conversation (default 3; `0` = never).
- `--batch N` (key `parallel`) writes N answers together. `--batch-mtp` makes each of them guess ahead. For a run that must
  repeat bit for bit, set `--window 1 --no-draft`.
- Fixed, repeatable runs: the engine's help gives `STRATA_FREEZE_EXPERTS=1` with `--window 1`. The docs
  ([BACKENDS.md](BACKENDS.md), [BATCHING.md](BATCHING.md)) also use `--expert-swaps 0 --cpu-share 0 --tail-skip 0 --window 1`.

## Known gaps

- **Conversation disk cache default.** The engine's help says the disk budget defaults to 16384 MiB for
  `--conversation-cache-disk-dir` and **2048** for `--conversation-cache-dir`. The server's help says "16384 when disk dir is
  set". Which one applies to `conversation_cache_dir` was not checked.
- **`port` in the file** is not read by the server (see above).

## Engine options (`strata-poly`)

This is the output of `strata-poly --help` from release poly.16, on Windows with the CUDA engine (the text comes from `usage()`
in `engine/src/poly/main.cpp`). Run `strata-poly --help` to see the text of the engine you have. Options go in `"args"`, one
entry per option and one per value. A `STRATA_*` name inside an entry is the environment variable that sets the same thing.
Options marked Metal, CUDA or HIP say so in their text.

```text
usage: strata-poly --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])
  --shard PATH           further GGUF file of the model, repeatable: a renamed or
                         metadata-stripped split the loader cannot derive from the
                         split metadata (each named file is opened as a shard)
  --max-context N        tokens the attention caches hold (default 8192)
  --threads N            CPU threads for the experts that are not in VRAM (default: 70% of the usable
                         CPUs; all of them in a container with a CPU quota)
  --vram-reserve-mib N   VRAM left free beside the expert cache, 256 at least (default: a
                         thirty-second of the card, 256 to 768, or a sixteenth, 512 to 1024,
                         when the PC's free RAM is within 4 GiB of the model's files, and then
                         kept whole; else half of it after the first request)
  --max-vram-mib N       opt-in per-model VRAM ceiling in MiB (0 disables; also
                         STRATA_MAX_VRAM_MIB; CLI overrides env)
  --vram-pool            claim the card's VRAM once at load (what is free but for the reserve above,
                         which is then the margin left outside), keep it for the whole run and move
                         it between the expert cache and the attention caches as the context grows
                         and shrinks, in 2 MiB pieces; nothing is given back to the card (needs VMM)
  --vram-physical        opt-in: size the expert cache (and --vram-pool) and the runtime pressure
                         guard from the card's physical free VRAM (NVML on Windows NVIDIA) rather
                         than the Windows DXGI budget, which keeps about 1 GB of an 8 GB card unused
                         (also STRATA_VRAM_PHYSICAL=1; --vram-pool-physical is the same); only for a
                         GPU that drives no display (default off)
  --layer-split S        the model's layers across the CUDA devices this process sees, in their
                         order: S is auto (by each card's free VRAM) or the first layer of each
                         later card, as 20 or 20,30 (default: the first card alone)
  --expert-gpu N         Inkling 2: CUDA device N holds the routed experts the first card has no room
                         for, as many as fit, and computes them for an answer's tokens; the CPU
                         takes the rest (default: none)
  --expert-gpu-reserve-mib N  VRAM that device keeps free beside them (default 512)
  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on
                         exit and by --serve after an answer, every 10 s at most
  --no-gpu-experts       keep every routed expert on the CPU
  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them
                         (default: on the node whose memory holds most of the experts)
  --pin-workers MODE     Linux: keep each CPU thread on one CPU.  auto: one thread a performance
                         core but the first, then the efficiency cores; or a list such as 2,4,6-9
                         (default off: the system places them; also STRATA_POLY_PIN_WORKERS)
  --window N             the most tokens that go through the model at once while an answer is
                         written: the one that is known and guesses at the ones after it, which
                         count when they turn out right (1 = no guesses; default 8, of which
                         the block guesses 3, and 4 for GLM 5.3 Flash)
  --lookup N             guess what followed an earlier repeat of the last N or more tokens
                         (default 3, 0 = never)
  --partial-window N     Metal, when not every expert fits in memory and --window is not given:
                         a window of N (3 to 8) in place of the automatic 2.  The draft block's
                         guesses start at 2 tokens an answer and widen while they are right; a
                         repeat of the conversation may fill all N.  Costs two more snapshots of
                         the recurrent state (Qwen4 35B: +126 MiB, +63 with --snap-dtype fp16)
                         (default 0 = off)
  --no-draft             do not run the block that guesses ahead
  --draft-model PATH     external draft block (.gguf), Gemma 4 assistant (.gguf), or Qwen4 DFlash2
                         drafter (directory with config.json + model.safetensors, or .safetensors)
  --dflash2 PATH         alias for --draft-model PATH (Qwen4 DFlash2 speculative drafter)
  --dmtp DIR             opt-in Qwen4 DMTP cascade drafter directory (config.json + model.safetensors;
                         co-loads with native MTP; also STRATA_POLY_DMTP_DIR; strictly opt-in)
  --dmtp-weights FMT     DMTP projection weight format: auto (default: nvfp4 on sm_120+, q8 on sm_80/89
                         and HIP), nvfp4, q8, or bf16 (also STRATA_POLY_DMTP_WEIGHTS)
  --dmtp-full-window N   DMTP layer-4 full-attention window cap: auto (default), 0 (uncapped), or N >= 1
                         (also STRATA_POLY_DMTP_FULL_WINDOW)
  --dmtp-conf-cut F      DMTP cumulative confidence cutoff base in [0, 1] (default auto = 0.35 with 0.65x
                         adaptive scale; 0 or off = disabled; also STRATA_POLY_DMTP_CONF_CUT)
  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:
                         131072 for Qwen3.6, Ornith and Tiel, all of it for the others; 0 = all)
  --draft-vocab-file PATH  opt-in curated draft vocabulary file of raw int32 token ids (e.g.
                         terminal/data/draft_vocab.bin, 106K EN+CJK; qwen4exp DFlash2/MTP;
                         also STRATA_QWEN4_DRAFT_VOCAB_FILE; target head untouched)
  --draft-head-q4        opt-in 4-bit (Q4_0) draft LM head copy for qwen4exp DFlash2/MTP
                         (CUDA/HIP; also STRATA_QWEN4_DRAFT_HEAD_Q4=1; target head untouched)
  --hc-fp8               opt-in Qwen4 row-scaled FP8 E4M3 Hyper-Connection rows on CUDA SM89+
                         (quantizes eligible HC weights at load before expert cache; also
                         STRATA_POLY_HC_FP8=1; default off)
  --draft-screen         opt-in universal 2-bit shortlist + exact rescoring draft head
                         (CUDA/HIP; DFlash2, DMTP & MTP; also STRATA_POLY_DRAFT_SCREEN=1;
                         full 248K vocab, target head untouched)
  --mtp-window N         MTP draft block window size (1..--window; default: 8 on Qwen4 when --window>=8,
                         else 4; also STRATA_POLY_MTP_WINDOW; 4 = legacy rollback)
  --leviathan            opt-in exact Leviathan lossless rejection sampling for temperature > 0
                         speculative decode (DFlash2, DMTP & MTP; also STRATA_POLY_LEVIATHAN=1)
  --stochastic-mtp       enable stochastic top-16 MTP drafting under --leviathan (implies --leviathan;
                         --no-stochastic-mtp or STRATA_POLY_STOCHASTIC_MTP=0 rolls back to one-hot MTP)
  --draw-temp F          draft draw temperature scale under --leviathan (default 0.4;
                         also STRATA_POLY_DRAW_TEMP; STRATA_POLY_MTP_DRAW_TEMP overrides MTP)
  --batch-mtp-cap N      cap drafted slots per --batch-mtp step (0 = auto row budget; also
                         STRATA_POLY_BATCH_MTP_CAP)
  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once
                         as a CUDA graph and replayed)
  --kv-whole             give the attention caches VRAM for the whole context at load (default: as
                         the conversation grows, the expert cache having the rest until then)
  --kv-resident N        attention-cache cells kept resident in VRAM, streaming the rest from host
                         RAM (default: 0 = all of them in VRAM; with --kv-whole, fully resident)
  --kv-block-cache [N]   Qwen4, --kv fp16, q8_0, q4_0 or nvfp4, CUDA or HIP: keep the attention cache in pinned RAM behind a VRAM cache of
                         N 4-cell blocks a layer (a multiple of 32, default 4096; the ring is 4096 rows). A
                         prompt is read with the whole cache in VRAM and the cache is cut when it ends, so decode
                         leaves VRAM to the experts: the same bits as the same --kv format without it
                         (with the default-on fused kernels rolled back; see docs). Not with --kv-resident or --basinkv
  --kv-block-stage-above N  with --kv-block-cache: cut the cache only when a prompt ends at N tokens or more
                         (default 1024; 0 = never stage: the block cache is used from the start)
  --basinkv              opt-in BasinKV sparse KV offload + lookahead prefetch (qwen35moe / clover_moe / qwen4exp /
                         inkling2, CUDA/HIP/Metal; alias: --kv-sparse). Keeps a fixed FP16 hot slab in VRAM and
                         offloads full history to pinned RAM with GPU block summary index
  --basinkv-resident N   BasinKV hot-slab tokens per layer, multiple of 256 >= 256 (default 2048)
  --basinkv-cap N        BasinKV max cold blocks admitted per KV head per step, 1..64 (default 8)
  --basinkv-index M      BasinKV GPU block index: quest (INT8 shrunk-box, default) or sphere (INT4 WHT)
  --basinkv-kv-quant Q   BasinKV host KV storage format: int8 (default) or wht_int4
  --basinkv-hot-quant Q  opt-in BasinKV GPU hot-slab format: fp16 (default) or q8_0 (~47% less hot VRAM)
  --basinkv-qsa          pick BasinKV's blocks with the model's own QSA indexer instead of the quest /
                         sphere index (qwen4exp; keeps trunk indexers resident; eager decode, no CUDA graph)
  --basinkv-pool-mib X   opt-in, CUDA/Metal: one shared pool of BasinKV cold blocks for all sequences,
                         X MiB, auto, or 0/off (default off: each sequence keeps its own full cold area)
  --basinkv-paged        the same as --basinkv-pool-mib auto
  --basinkv-alpha F      BasinKV Quest shrunk-box radius weight in [0, 1] (default -1 = auto:
                         0.25 for head_dim >= 256, 1.0 below)
  --basinkv-beta F       BasinKV SphereIndex subspace radius weight >= 0 (default 0.10)
  --ple-direct           opt-in: read a qwen4exp PLE n-gram table's rows straight from disk through the
                         Direct n-gram row reader the Flash Next engine uses (unbuffered reads / F_NOCACHE
                         on macOS, a ~100 MB row cache sized by STRATA_PLE_CACHE_ROWS, SSD keep-alive) in
                         place of a host map of its file (also STRATA_PLE_DIRECT=1)
  --ple-mmap             map the qwen4exp PLE table on host (the default, except on SYCL, where
                         --ple-direct is; also STRATA_PLE_DIRECT=0).
                         STRATA_PLE_DIRECT=auto: the direct reader when host RAM is under the
                         table plus 8 GiB, else the map.  A flag overrides the variable
  --ple-gguf PATH        opt-in: take a qwen4exp PLE n-gram table (per_layer_token_embd.weight) from
                         this GGUF instead of the model shards (format and width read from the file)
  --kv fmt               the K and V attention caches' format, opt-in: fp16 (default,
                         unchanged); q8_0 (ggml Q8_0 blocks: half the KV VRAM, slightly
                         different answers; qwen35moe's, kolibri1's, Flint's and Inkling 2's,
                         which takes it on CUDA and HIP, not Metal); q4_0 (ggml Q4_0
                         blocks: 4-bit KV cache, 47% smaller Host/PCIe footprint with --kv-resident);
                         nvfp4 (alias fp4, Qwen4 on CUDA SM80+: native unrotated E2M1 + UE4M3 per
                         16 values, 576 B/cell, ~47% smaller KV VRAM than q8_0);
                         int8 / int8k (Gemma 4's:
                         the same Q8_0 rule with the codes and their deltas in two arrays, so a
                         reader takes four codes to a load; int8k keeps the keys' side
                         quantized and the values' in fp16); fp8 (Inkling 2's: the caches in
                         8 bits, about 0.7 GB less VRAM at a 32K context)
  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way
                         into VRAM, in place of cached ones it uses less (default 64, Inkling 2: 128;
                         up to 256; 0 = the cache stays as it was loaded)
  --swap-adaptive        opt-in: throttle follow() expert swap bursts by available host RAM to avoid
                         unified-memory swap stalls (default off; STRATA_METAL_SWAP_ADAPTIVE=1)
  --ram-experts-mib N    hold N MiB of RAM for the experts outside VRAM, during answers too: the ones
                         used most lately; the rest stay in the file cache for other programs to take,
                         and are read back when a token needs them (default: all of them when they
                         fit in the RAM that is free, else what is free less 4 GiB; -1: all of them)
  --pool-uncached        opt-in: read cold experts outside VRAM into the bounded RAM pool bypassing
                         the OS file cache (F_NOCACHE on macOS, O_DIRECT on Linux). The pool uses
                         the RAM budget left after any cold LUT reservation. Pair with
                         --ram-experts-mib N. --no-pool-uncached turns the opt-in off;
                         STRATA_POOL_UNCACHED overrides both flags
  --lock-experts         keep the experts outside VRAM in RAM, so the system cannot give it to other
                         programs: with --ram-experts-mib N, pins up to N MiB (clamped to safe RAM)
                         into --cold-lut / pool; else pins into pinned memory or locked file pages
  --cold-lut-cache MODE  auto caches beside the GGUF (default), off uses heap, PATH selects a cache file
                         STRATA_COLD_LUT_CACHE sets the default for both cold LUT modes
  --cold-lut             use native-tier T-MAC bit-plane weights for CPU experts
  --cold-q2-lut          use 2-bit T-MAC weights for CPU experts
  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each
  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default
                         128 on an NVIDIA card where a longer read widens it, else 2048; never more
                         than a layer's experts take); with less, more of them are copied after the
                         layer has routed
  --stage-fit            fit cold trunk experts in the Metal balanced staging buffer. A positive
                         --stage-mib overrides this. Use --no-stage-fit to disable it.
  --moe-agg              group prompt batches by expert on Metal. Use --no-moe-agg to disable it.
                         Both default on with Metal optimization and autotuning.
  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,
                         0 = never)
  --stage-ring 0|1       a batch's staged experts go through the staging buffer's two halves in turn,
                         each round copied while the one before it is multiplied. On Metal the CLI
                         overrides STRATA_METAL_STAGE_RING, then STRATA_POLY_STAGE_RING, then
                         --metal-optimize. Other backends require --stage-ahead.
  --stage-next 0|1       with --stage-ring 1, a read of one or two batches widens the staging buffer
                         to two layers' experts, and the next layer's are copied while a layer is
                         multiplied; without it, a read's layer copies the next layer's experts
                         behind its last batch, gathered meanwhile into pinned memory where there is
                         no pinned copy of them (about 2x the staging buffer of RAM) (default 0;
                         also STRATA_POLY_STAGE_NEXT=1)
  --stage-read-mib N     a prompt read of several batches grows the staging buffer to N MiB (at
                         most a layer's experts, two with --stage-next 1) with VRAM the expert cache
                         lends it until the answer starts (default 2048 with the 128 MiB --stage-mib
                         default; 0 = never)
  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the
                         ones the fewest tokens chose (default: as the times say; 0 = none)
  --prompt-cache N       checkpoints kept of a conversation, about 150 MB of RAM each (default 6;
                         0 = a prompt is read from its start unless it goes on from the last token)
  --prompt-cache-every N a checkpoint every N prompt tokens, besides the one at a prompt's end
                         (default 2048, 0 = none)
  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns
                         without being read again (default 0 = off; auto: 40% of the RAM free
                         once loaded, above the floor below, at most 8192)
  --conversation-cache-slots N        parked conversations at most (default 4)
  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)
  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default
                         2560 MiB, or 1/16 of RAM with a 512 MiB minimum on Apple Silicon
                         Macs with less than 32 GiB of unified memory)
  --conversation-cache-disk-dir DIR   opt-in directory for non-blocking async 4096-cell disk-tier
                         conversation parking (default off; also STRATA_POLY_CONV_DISK_DIR)
  --conversation-cache-dir DIR --serve: disk spill directory for evicted parked conversations
                         (default off; writes conversation token IDs and KV/checkpoint state to
                         0600 files in a 0700 single-owner locked directory, cleared by LRU or
                         manual deletion; requires --conversation-cache-mib > 0)
  --conversation-cache-disk-mib N     on-disk conversation cache budget in MiB (also
                         STRATA_POLY_CONV_DISK_MIB; default 16384 for --conversation-cache-disk-dir,
                         2048 for --conversation-cache-dir)
  --conversation-cache-disk-queue-mib N max RAM in MiB held by in-flight async disk writes (default 4096;
                         also STRATA_POLY_CONV_DISK_QUEUE_MIB)
  --conversation-cache-disk-min-tokens N minimum tokens before parking to disk (default 1024;
                         also STRATA_POLY_CONV_DISK_MIN_TOKENS)
  --conversation-cache-prefault-mib N opt-in prefaulted host buffer pool in MiB for async disk parking
                         (default 0 = off; also STRATA_POLY_CONV_PREFAULT_MIB)
  --checkpoint-dtype FMT host checkpoint recurrent-state dtype: f32 (default, byte-identical),
                         bf16 (lossy, 2 bytes per float), or q8_0 (lossy, 32 signed INT8
                         values and a BF16 scale per block). Extra state bytes stay unchanged.
  --park-checkpoints N   non-shared checkpoints kept per parked conversation (default 0 = keep all;
                         valid 0 or 2..64; always preserves tip, last turn, and shared prefixes)
  --pinned-session FILE  --serve: a session file (SAVE) whose conversation stays for the whole run,
                         a system prompt read once: a prompt that starts with it goes on from
                         its end, whatever took the engine since; it is never pushed out
  --pin-dir DIR          --serve: directory for named <name>.bin prefix pins persisted by PIN_CUR
                         and auto-reloaded at startup
  --pin-cache-mib N      RAM limit in MiB for named pinned prefixes (default 0 = unlimited)
  --shared-prefix-mib N  --serve: RAM/spill budget in MiB for automatically captured shared prefixes
                         across single-seq and --batch requests (default 0 = off)
  --shared-prefix-dir DIR --serve: persistent disk cache directory for auto-captured shared prefixes
                         (requires --shared-prefix-mib > 0; lazy reload on restart; default off)
  --radix-prefix         --serve: opt-in dynamic Radix fork-point checkpointing, hot-node shared-prefix
                         promotion, and multi-breakpoint extra_marks honoring (--no-radix-prefix turns
                         it off; default off; STRATA_RADIX_PREFIX=0|1)
  --radix-fork-min N     --serve: minimum additional matched tokens beyond resumed_at to arm a dynamic
                         Radix fork-point checkpoint (>= 1, default 128)
  --batch N              N answers written together, each in a sequence of its own with its own
                         state and attention rows (default 0 = one at a time; at most 16);
                         --slots N is the same
  --batch-mtp [MODE]     with --batch and a draft block: each answer written together guesses its
                         next token and the step checks it, a guess right gives two tokens
                         (MODE: off [default], on [bare --batch-mtp], or auto [hit-rate-gated
                         partial-cache speculation]; STRATA_BATCH_MTP=0|1|on|off|auto)
  --batch-mtp-max-seqs N max active sequences speculating in partial-cache --batch-mtp auto
                         (1..16, default 2; STRATA_BATCH_MTP_MAX_SEQS)
  --batch-mtp-min-hit F  minimum decode VRAM expert hit rate for partial-cache --batch-mtp auto
                         (0..1, default 0.60; STRATA_BATCH_MTP_MIN_HIT)
  --snap-dtype FMT       recurrent rollback snapshot dtype for speculative decoding: f32
                         (default, byte-identical), fp16 (half VRAM, auto-switches to bf16 on
                         overflow), or bf16 (half VRAM, full F32 range; STRATA_SNAP_DTYPE)
  --draft-cache-boost F  VRAM expert cache priority multiplier for the MTP draft layer
                         (1.0..16.0, default 1.0 = off; STRATA_DRAFT_CACHE_BOOST)
  --check-batch K        with --tokens and --batch K or more: K prompts answered on their own and
                         then together, compared token by token (takes --kv-whole and
                         --cpu-share 0 and freezes the experts' split, so the expert cache stays as
                         it is)
  --check-stagger        with --check-batch: prompts of different lengths (the first n >> 3 (K-1-j)
                         tokens), read while the others write, and answers of different lengths
  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)
  --no-grammar           disable XGrammar constrained decoding (also STRATA_POLY_GRAMMAR=0)
  --json-schema S|@FILE  with --tokens: constrain generation to a JSON Schema (inline JSON or @FILE)
  --json-object          with --tokens: constrain generation to any valid JSON object
  --grammar-trigger ID   with --json-schema/--json-object: thinking gate <end_id> or <open_id>:<end_id>
  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)
  --images FILE          with --tokens: the prompt's pictures, as strata-vision writes them
  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row
  --dump-layers          print a checksum of every layer's stages to stderr
  --top-probs N          with --tokens: print the N most likely ids of every step to stderr
  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for
                         --top-probs of the same answer under other settings (--tokens, --follow
                         and --eos-ids also take @FILE: the list in that file)
  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1
                         or later among its experts is left out: faster, and the answers move a
                         little (default 0 = none is; setup gives Qwen3.6 6)
  --defer-rank N         opt-in Expert Deferral: a CPU-missed expert whose min rank in a decode /
                         verify call is >= N overlaps asynchronously with the next layer (-1 = off,
                         byte-identical; >= 0 is approximate overlap: N = 0 defers all CPU misses and at
                         low VRAM may alter strict JSON/tool formatting; STRATA_DEFER_RANK=N overrides)
  --route-top N          a token's experts from place N+1 on are left out, in VRAM or not, where
                         the host routes (default 0 = none is)
  --attn-requant TYPE    Inkling 2: its attention's matrices quantized again to TYPE (q5_k, q6_k,
                         q5_0, q4_0 or iq4_nl) at load: fewer bytes a token, and the answers move
                         a little (default: the file's types; setup gives an 8 GB card q5_k); off
                         or none says the default (the last --attn-requant counts)
  --dense-requant SPEC   Qwen4: opt-in load-time dense weight requantization to SPEC (q4_k, q4_0,
                         q5_0, q5_k or iq4_nl, with optional +head suffix for output.weight): lower
                         per-token memory traffic and more VRAM for routed experts (never upsizes
                         smaller tensors; default: off; off or none disables it)
  --loop-bf16            Inkling 2: its loop controllers' matrices in BF16, not F32;
                         --no-loop-bf16 says the default (F32; the last one counts)
  --loopcd-hidden F      Inkling 2 & Looped Qwen4: optional LoopCD-Hidden extrapolation weight at loop exit
                         (0 to 1, default 0 = off; Inkling 2: STRATA_INK_LOOPCD_HIDDEN=F overrides it)
  --loop-adapter PATH    Qwen4 (opt-in): Looped Qwen4 pure-recurrence sidecar (dir with
                         loop_adapter_mlx.json + loop_adapter_mlx.safetensors, or .safetensors)
  --loop-passes N        Qwen4: override loop pass count T (alias --loop-depth N; 1 = stock T=1 control)
  --loopcd-ref MODE      Qwen4: LoopCD-Hidden reference state ('first' = s_0 or 'prev' = s_{T-2})
  --prompt-int8          Inkling 2, Gemma 4, or Qwen4 on an RTX 20 (Turing): prompt products on the
                         int8 tensor cores as on RTX 30 and newer, not as halves and cuBLAS (default
                         OFF on Turing): faster prompts, activations int8 per 32 values;
                         32 values; --no-prompt-int8 says the default (on an AMD RDNA3 / RDNA4
                         card the int8 kernel is the default and --no-prompt-int8 turns it off);
                         STRATA_PF_I8MMA=0 turns the int8 kernel off on every card; on
                         Turing with it, a prompt batch's experts in VRAM go in one launch a class
                         of rows, the same numbers in fewer launches
                         (STRATA_POLY_EXPERT_TILES=0: a launch a run of slots again)
  --skip-weight F        in place of --tail-skip: an expert outside VRAM that every token of a
                         window weighs under F of its experts' weight is left out (default 0 = off)
  --prefill-skip-weight F opt-in prefill tail-cold pruning threshold in [0, 1) (default -1:
                         inherit --skip-weight only while --prefill-cache-bias is active; 0: off;
                         >0: prune cold rank >= 2 on all batched prefills)
  --gpu-skip-weight F    opt-in GPU-native pruning: drop experts whose normalized routing weight
                         is under F (subject to --gpu-skip-min; range [0, 1), default 0 = off;
                         STRATA_GPU_SKIP_WEIGHT=F overrides)
  --gpu-route-top N      opt-in GPU-native pruning: cap kept experts to top N in GPU routing
                         (0 = off; STRATA_GPU_ROUTE_TOP=N overrides)
  --gpu-skip-min K       minimum experts kept per token when --gpu-skip-weight > 0 (default 2;
                         >= 1; STRATA_GPU_SKIP_MIN=K overrides)
  --tail-renorm          renormalize remaining kept experts' weights after pruning to preserve
                         original routing energy (--no-tail-renorm turns it off; STRATA_TAIL_RENORM=1)
  --cache-bias F         qwen35moe, qwen4exp and Inkling 2: a token's router scores (Inkling 2: its gate
                         plus bias) get F added for each expert in VRAM before it picks, as it
                         comes a few at a time; the weights stay the router's own: fewer
                         experts on the CPU, and the answers move (default 0 = off)
  --prefill-cache-bias F qwen35moe and qwen4exp: opt-in short-increment prefill cache bias in [0, 16]
                         added to VRAM-resident experts when a request's total unread prompt tokens
                         are <= --prefill-cache-bias-max; weights stay unbiased (default 0 = off)
  --prefill-cache-bias-max N  max unread prompt tokens for --prefill-cache-bias, 0 (unlimited) or 32..1048576 (default 256)
  --prefill-prefetch     opt-in async page prefetch advisory (macOS F_RDADVISE / POSIX madvise) for
                         the first upcoming cold-expert staging round in prefill (default off)
  --cache-bias-from-rank K  qwen35moe and qwen4exp: keep the top K expert slots (0..K-1) completely
                         unbiased and apply --cache-bias / --consensus-bias only to tail slots k >= K
                         (recommended: 2; default 0 = legacy flat --cache-bias on all slots)
  --consensus-bias F     qwen35moe and qwen4exp: opt-in two-pass batch-consensus routing in multi-row
                         step() (R >= 2, non-speculative): tail slots k >= K bias VRAM by --cache-bias
                         and cold experts forced by any row's unbiased Top-K (C_forced) by F;
                         requires --cache-bias-from-rank K >= 1 (default 0 = off)
environment: STRATA_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)
environment: STRATA_FREEZE_EXPERTS=1  hold the split of the routed experts between the card
                         and the CPU still, so the same request gives the same greedy answer
                         bit for bit; with guesses on, add --window 1 for a repeat everywhere
```

### Options the engine parses but its help does not list

| Option | What it does (from the parsing code) |
| --- | --- |
| `--control-vector FILE` | Load a llama.cpp control vector (a GGUF with `general.architecture = controlvector`). Repeatable. Qwen4 on CUDA and HIP only. |
| `--control-vector-scaled FILE:SCALE[,FILE:SCALE...]` | The same, with a scale for each file. |
| `--control-vector-layer-range A B` | The layers the vector steers. Layer 0 has none. |
| `--cvec-mode add\|project` | `add`: add the vector. `project`: the engine's other mode, which uses each layer's direction as a unit vector. |
| `--cvec-dir per-layer\|single:L` | Use each layer's own direction, or layer L's for all. |
| `--no-hc-fp8` | Turns `--hc-fp8` off again. |
| `--no-metal-optimize` | Metal builds only. Turns the Metal optimisation off (the help mentions `--metal-optimize` inside other options' text). |
| `--metal-memory legacy\|balanced` | Metal builds only. Default `balanced`. |
| `--trace-events` | Light engine trace lines. The server adds it when `STRATA_TRACE_EVENTS` is on, or `trace_events` is true. |
| `-h`, `--help` | Print the help and exit with code 2. |

The control-vector options are also kept whole by `user_args`, because they need their values to stay together.

## Unverified

- Nothing on this page was run. The tables come from reading the code as it is in this repository.
- The engine's help text is the engine's own statement. This page did not measure the defaults it gives. Some help lines are
  out of date. For example, the `--kv` text lists the architectures that take `q8_0` as qwen35moe, kolibri1, Flint and
  Inkling 2, but `engine.cpp` (`Engine::open()`) also accepts qwen4exp, lfm2moe and laguna.
- Options of the Strata project's engine, and of the other tools in `engine/` (`strata-vision`, `sd-cli`), are not here.
