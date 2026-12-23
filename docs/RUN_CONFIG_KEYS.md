# Run config keys (`strata-<model>.json`)

> **How this page was made.** An AI (the Claude language model) wrote it by reading the code. A person did not write it by
> hand, and nothing here comes from a measurement. The sources are:
> `terminal/serve/server.py`, `terminal/serve/server_parts/`, `terminal/serve/runconfig.py`, `terminal/serve/images.py`,
> `terminal/strata_control/` (for example `user_args.py`, `presets.py`, `replica_profile.py`, `retired.py`),
> `terminal/setup.py`, `engine/src/poly/main.cpp` and `engine.cpp`, and the `strata-poly --help` text of release poly.16
> (Windows, CUDA). The example below is a real run config from a Windows PC, with the paths shortened. Defaults and limits
> were read from the code, not run, except the `atoi` behaviour in [Writing the file by hand](#writing-the-file-by-hand),
> which was run on Windows. [Unverified](#unverified) lists what was not checked. If this page and the code disagree,
> the code is right: please say so in an issue.
>
> **Written against** PolyStrata 0.2.20, release tag `v0.2.20-poly.16` (commit `bb3381bda`), with strata-poly engine 0.1.66.
> Later releases can differ.

Every installed model has one JSON file in the `terminal` folder: `strata-<model>.json`. It says which engine to start, with
which options, and how the server around it behaves. Setup writes it. You can edit it by hand and restart.

This page lists the keys the server reads. Where a key is described at length in another page, this page links there.
The engine's own options are in [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md); the `STRATA_*` environment settings are in
[SETTINGS.md](SETTINGS.md).

## How the file is used

- Start the server with `terminal/serve/server.py --engine strata --config strata-<model>.json`. The `run-<model>.bat` and
  `run-<model>.sh` files that setup writes do exactly this, and add `--port`.
- The server reads the file when it starts, and again at every switch to that model (`switch_on_request`). Edit it, then
  restart (or switch).
- A UTF-8 byte-order mark is accepted (Notepad adds one). A JSON mistake stops the start and names the line and column.
- **Running setup again** rewrites the keys it manages (see [Keys setup writes](#keys-setup-writes)) and keeps all others.
  The earlier file is saved as `strata-<model>.json.bak`.
- **Your own engine options** go in `"user_args"`. Setup and the app rewrite `"args"`, but they cannot undo `"user_args"`.
- A command-line flag of `server.py` wins over the file for the settings they share (for example `--parallel`, `--gpu`,
  `--pin-dir`, `--reasoning-budget-tokens`, `--no-fit-max-tokens`, `--idle-unload`).
- The server ignores a key it does not know, without a message. A typo does nothing. (Some blocks do name an unknown inner key:
  `sampling`, `mcp` and `split_serve`.)

## Writing the file by hand

It is plain JSON. These are the usual mistakes:

- **No commas inside a number.** Write `262144`, not `262,144`. In `"args"` every value is text, so write
  `"--max-context", "262144"`. What a comma does depends on which program reads the number:
  - The *server* also reads `--max-context`, with Python's `int()`, when it starts the engine. `"262,144"` is not a whole
    number there, so the start fails with an error about the number.
  - The *engine* reads every other number in `"args"` with C `atoi` or `strtof`. They stop at the first character that is
    not part of a number and use what came before it, **without a message**. `"262,144"` becomes `262`, `"256K"` becomes
    `256`, and `"1e5"` read as a whole number becomes `1`. A typo can start fine and run with a tiny value.
  - Use plain digits. For sizes, use the unit the option's name gives: `-mib` is MiB, `-gib` is GiB, and `--max-context` is
    tokens.
- **One entry per option and one per value.** Write `"--kv", "q8_0"`, not `"--kv q8_0"`. The server splits an entry that
  holds both and says so, but do not rely on it.
- **Commas between entries, none after the last.**
- **Double the backslashes in Windows paths** (`"D:\\models\\x.gguf"`), or use forward slashes (`"D:/models/x.gguf"`).
- **The server's own keys take JSON numbers** (`"port": 8080`, `"parallel": 4`), not text. `true` and `false` are lower case
  and have no quotes. The text `"true"` is not `true`: keys that test for `true` ignore it.
- **No comments.** JSON has none. Keep notes in a copy. Files such as `strata-<model>.json.before-...` in the `terminal`
  folder are copies like that, and the server ignores them.

A real file, from a Qwen4 UD-Q4_K_XL install on Windows with a DFlash2 drafter (paths shortened):

```json
{
  "exe": "...\\terminal\\engine-poly\\strata-poly.exe",
  "args": ["--model", "...\\qwen4-UD-Q4_K_XL-q8ple\\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "--max-context", "262144",
           "--expert-profile", "...\\expert-profile.txt", "--conversation-cache-mib", "auto", "--kv", "q8_0",
           "--draft-model", "...\\drafters\\qwen4-dflash2\\model.safetensors"],
  "cwd": "...\\terminal",
  "tokenizer": "...\\packs\\qwen4-ud-q4_k_xl\\tokenizer",
  "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
  "display_name": "Qwen4-35B-A3B UD-Q4_K_XL",
  "arch": "qwen4exp",
  "log": "...\\terminal\\strata-qwen4-ud-q4_k_xl.log",
  "lib_dirs": ["...\\.venv\\Lib\\site-packages\\nvidia\\cu13\\bin\\x86_64"],
  "port": 8080,
  "gpu": 0,
  "gpus_asked": true,
  "vision": {"exe": "...\\strata-vision.exe", "mmproj": "...\\mmproj-BF16.gguf", "model": "...\\Qwen4-...-00001-of-00002.gguf",
             "gpu": false, "max_tokens": 1024, "threads": 6},
  "drafting": "dflash2",
  "args_written": ["--model", "...", "--max-context", "131072", "--expert-profile", "...", "--conversation-cache-mib", "auto"]
}
```

Here `args` differs from `args_written`: another model folder, a context of `262144` against `131072`, and the added `--kv`
and `--draft-model`. The server treats each difference as a hand edit. See [`args`, `args_written`,
`user_args`](#args-args_written-user_args).

## Which keys exist

| Group | Keys |
| --- | --- |
| [The engine](#the-engine) | `exe`, `args`, `cwd`, `env`, `lib_dirs`, `log`, `arch`, `backend`, `tokenizer`, `model_name`, `display_name`, `engine_ready_s`, `engine_silence_s`, `trace_events` |
| [Cards](#cards) | `gpu`, `gpu_roles`, `gpu_none`, `gpus_asked`, `gpus_by`, `gpu_order`, `hip_ordinal`, `layer_split`, `split_skip_if_fits`, `replicas`, `replica_load_tokens`, `replica_cpus`, `replica_shared_arena`, `replica_profile`, `split_serve`, `split_fallback`, `split_engine_note`, `four_card_profile`, `hipblaslt_table` |
| [Speed and batching](#speed-and-batching) | `parallel`, `max_active_decode`, `decode_quantum`, `drafting`, `mtp`, `draft_costs`, `threads`, `pool_cores`, `batch_telemetry` |
| [Memory and caches](#memory-and-caches) | `vram_elastic`, `vram_segment_mib`, `ram_experts_mib`, `pool_uncached`, `pin_dir`, `cache_dir`, `pin_cache_mib`, `conversation_cache_mib`, `conversation_cache_*`, `shared_prefix_*`, `radix_prefix`, `prefill_cache_bias*`, `prefill_prefetch`, `expert_profile_save*`, `basinkv*`, `slot_save_path` |
| [Loading and unloading](#loading-and-unloading) | `lazy_load`, `idle_unload_s`, `min_free_vram_mib`, `before_load*` |
| [Sampling and thinking](#sampling-and-thinking) | `sampling`, `reasoning_*`, `answer_room`, `effort_position`, `anthropic_thinking`, `thinking_max_codeblocks`, `script_filter`, `repeat_stop_tokens`, `degenerate_loop_guard`, `preserve_thinking` |
| [Requests and tools](#requests-and-tools) | `fit_max_tokens`, `drop_oldest`, `truncate_middle`, `max_queue`, `queue_timeout`, `tool_call_recovery`, `tool_markup_retry`, `undeclared_tool_calls`, `strict_model`, `aliases`, `warm_start`, `env_to_user`, `return_progress`, `codex_*`, `mcp_servers`, `mcp` |
| [Network and security](#network-and-security) | `host`, `port`, `api_key`, `telemetry_read_key`, `cors_origins`, `trusted_origins`, `allowed_hosts` |
| [Images](#images) | `vision`, `images` |
| [Other](#other) | `open_browser`, `api_monitor`, `prevent_sleep`, `memory_debug`, `switch_on_request` |
| [Terminal only](#terminal-only-keys) | `ui_resource_profile`, `ui_vision_enabled`, `vram_reserve_mib` |

## The engine

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `exe` | text | required | The engine program. A relative path starts at `cwd`. `"component:strata-engine"` means the engine package for this PC (the server fills in the path and the library folders). The file name decides the engine family: `strata-poly` (or `strata-glm`) is PolyStrata's engine; anything else is treated as the Strata project's. |
| `args` | list of text | required | The engine's command-line options, one entry per option and one per value (`"--max-context", "262144"`). A missing comma between entries is the usual mistake. See [below](#args-args_written-user_args). |
| `cwd` | text | `.` | The engine's working directory. Relative `exe`, `slot_save_path`, `images` and `vision` paths start here. |
| `env` | object | none | Environment variables for the engine, for example `{"STRATA_KVA": "1"}`. Values are turned into text. They are applied after the server's own choice of visible cards, so `env` can override that choice. The PolyStrata offline policy (`--offline`) is applied after `env` and cannot be undone by it. The settings are listed in [SETTINGS.md](SETTINGS.md). |
| `lib_dirs` | list of text | none | Folders put first on the library search path (`PATH` on Windows, `LD_LIBRARY_PATH` elsewhere) for the engine: the GPU runtime libraries setup installed. A folder that does not exist is skipped. |
| `log` | text | none | The engine's log file. The picture reader and the image program write their output there too. |
| `arch` | text | none (`qwen4exp` is assumed for naming) | The model family, for the **server's** own choices. It is not the engine's architecture; see [Which values `arch` takes](#which-values-arch-takes). |
| `backend` | text | `cuda` | `cuda`, `hip`, `sycl`, `metal` or `cpu`. It decides how the cards are made visible (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ZE_AFFINITY_MASK`) and which AMD and Intel checks run. Setup writes it. |
| `tokenizer` | text | the server's `--tokenizer` | The folder of the model's tokenizer (`vocab.json`, `tokenizer.json`, `chat_template.jinja`). The server stops with "the model's tokenizer is missing" when `vocab.json` is not there. |
| `model_name` | text | the family's name | The name `/v1/models` reports and the server answers to. It is also used to recognise some models (Qwen4, Inkling) and to name the learned draft-cost table. |
| `display_name` | text | the model file's name, else the model id | The name shown in model lists and on the web page. No length or character limit is checked. The web page escapes it, so `<` or `&` show as written. It must be valid JSON text: a `"` or `\` needs a backslash in front. |
| `engine_ready_s` | seconds, number > 0 | `900` (or `STRATA_ENGINE_READY_S`) | How long the engine may take to print READY. Raise it for a huge model on a slow disk. |
| `engine_silence_s` | seconds, number >= 0 | `300` | The server ends a request when the engine prints nothing for this long. `0` waits for ever. |
| `trace_events` | true/false | off | `true` adds `--trace-events` (light trace lines) when the engine has that option. It wins over `STRATA_TRACE_EVENTS`. Anything but true or false stops the start. |

A config for DeepSeek-V4.1-Flash, which this PolyStrata no longer runs, stops at start with a message (`strata_control/retired.py`).
Its model files are not touched. DeepSeek V4 Flash (`deepseek4` in the engine's list below) is a different model.

### `args`, `args_written`, `user_args`

Three keys keep your hand edits safe (`terminal/strata_control/user_args.py`):

- `args_written`: the whole `args` as setup or the app last wrote it.
- `args`: what the engine starts with. An option here that differs from `args_written` was added or changed by hand.
- `user_args`: your own options, in the same form as `args`. At every start the server moves hand edits of `args` into
  `user_args`, then puts `user_args` on top of the generated options. For the same flag, your value wins.

Options the engine takes more than once (the control-vector flags) are kept whole.

The server also changes `args` at every start, in memory only. The file is not touched:

- `--reasoning-effort` in `args` is not an engine option. The server takes it out and uses it as the `reasoning_effort` key
  (unless that key is set).
- An option written as one entry (`"--kv q8_0"`) is split into two.
- Drafting flags follow `drafting` and `mtp`.
- `--layer-split`, `--vram-elastic`, `--batch`, `--pool-cores`, `--pin-dir` and similar are added from the keys below.
- On a card short of VRAM, work is moved off the GPU, never a smaller context (`strata_control/vram_fit.py`).
- A saved tuning (`strata tune`) is laid over the config unless `STRATA_NO_PRESET` is set (not for Hy4-Flash).

Which config key becomes which engine option, and which wins, is in [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md).

## Cards

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `gpu` | number, list or `"0,2"` | none | The card or cards to use, numbered as `nvidia-smi` numbers them. More than one is a layer split. With replicas it is the list that is cut into groups. |
| `gpu_roles` | object | none | `{"0": "helper", "1": "main", "2": "off"}`. At most one `main`. The engine gets the helpers slowest first and the main card last; `off` cards are left out. A hand-edited `gpu` that disagrees with the roles wins, the roles are ignored, and the log says so. |
| `gpu_none` | true/false | false | With `gpu_roles` that turn no card on: run on the processor only. |
| `gpu_order` | `"as_given"` | none | With several cards and no manual `layer_split`, the server may reorder the cards so the faster one is last (the last stage runs the output head, the draft layer and the check of guesses). Cards within 5% of each other keep your order. `"as_given"` always keeps your order. Not used with `gpu_roles`, or when `--layer-split` or `--peer-device` is in `args`. |
| `gpus_asked` | true/false | false | Setup's own note that it already asked whether to use several cards. When `true` (or `gpu` is a list) setup does not ask again. The server does not read it. |
| `gpus_by` | text | none | Setup's note of who chose the cards (`"person"` when you did). The server does not read it. |
| `hip_ordinal` | number | none | AMD on Windows: the number HIP gives the card, when an integrated Radeon takes number 0. It wins over `gpu` for a one-card config. |
| `layer_split` | `"auto"`, text or list | `"auto"` | With several cards: the first layer of each later card's share, one rising number per card after the first (not layer counts), for example `"24,36,42"` for 4 cards. `"auto"` places layers by free VRAM. A bad value stops the start and shows an example. Not used when `--peer-device` is in `args`. |
| `split_skip_if_fits` | true/false | false | Adds `--split-skip-if-fits`, which `strata-poly` does not parse (from the code, not run). An automatic split then runs on the first card alone when that card holds every profiled expert and the KV cache. |
| `replicas` | number or list | off | Data-parallel copies of the model. `2` cuts the `gpu` list into 2 equal groups. `[{"gpus": [0, 1], "env": {...}, "args": [...]}, ...]` names the groups; an entry's `env` and `args` are added for that replica. A card may be in one group only. Not together with `split_serve`. See [SPLIT_SERVE.md](SPLIT_SERVE.md) for the related split mode. |
| `replica_load_tokens` | whole number | `3000` | What one running request counts as, in prompt tokens, when the replica engine picks the least busy copy. |
| `replica_cpus` | true/false | on (Linux) | `false` stops the server giving each replica its own CPU cores. |
| `replica_shared_arena` | true/false | off | Linux only: one copy of the experts in RAM, shared by all replicas (also `STRATA_REPLICA_SHARED_ARENA=1`). |
| `replica_profile` | true/false | off | Opt-in settings for replica serving of Qwen3.8-Flash-Next at a quant whose expert size is known (`strata_control/replica_profile.py`). An explicit `false` wins over `STRATA_REPLICA_PROFILE`. |
| `split_serve` | object | off | One card reads the prompt and another writes the answer. Keys: `prefill_gpu` and `decode_gpu` (both required, different), `min_prompt_tokens` (default `2048`), `dir`, `shared_arena` (`true`, `false` or a file name), `prefill_args`, `decode_args`. An unknown inner key stops the start. See [SPLIT_SERVE.md](SPLIT_SERVE.md). |
| `split_fallback` | object | none | Written for the all-cards split engine. If that engine does not start, the server starts this normal layer-split config instead (it needs its own `exe`). |
| `split_engine_note` | text | none | Marks a config written for the all-cards split engine. `parallel` then sets its lanes (1 to 8). |
| `four_card_profile` | true/false | on | `false` turns off the serving profile for a box of exactly four AMD Radeon AI PRO R9700 cards (also `STRATA_FOUR_CARD_PROFILE=0`). No other hardware gets the profile. |
| `hipblaslt_table` | true/false | none | AMD (`hip`) only: passed to the engine as `STRATA_HIPBLASLT_TABLE=on` or `off`, unless you already set that variable. |

## Speed and batching

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `parallel` | whole number | `1` | Up to N requests decoded together (`--batch N`). `strata-poly`: at most 16. Other engines: at most 8 on one card (more on a layer split or with `--batch-mtp`); the engine says what it uses. Ignored when `--batch` or `--slots` is already in `args`. A value that is not a whole number is ignored, with a note. See [BATCHING.md](BATCHING.md). |
| `max_active_decode` | `"auto"`, `0` or `"off"`, or `1..1024` | off | The most slots that decode at the same moment, separate from the resident `--batch` slots. Also `STRATA_MAX_ACTIVE_DECODE`. |
| `decode_quantum` | text or number | turn boundary | How long a slot decodes before another gets a turn. Also `STRATA_DECODE_QUANTUM`. |
| `drafting` | `auto`, `mtp`, `dflash2`, `off` | `auto` | Which drafter guesses ahead. One drafter runs at a time. A choice that cannot be applied (no drafter file, or several requests at once) starts the other drafter if it is on the PC, else none, and says why in `/metrics` (`drafting_note`). The start never downloads anything. On `strata-poly`: `off` adds `--no-draft`; `mtp` uses the embedded layer; `dflash2` needs `--draft-model` or `--dflash2` in `args`. |
| `mtp` | true/false | as installed | `false` starts without the draft layer (about 1 GB less graphics memory, fewer words per second), whatever `args` say. |
| `draft_costs` | true/false | `true` on Mac, else `false` | Repeatable output: the engine fixes its draft costs to a table learned once on this PC (`--draft-costs`). Only an engine that has the option gets it. |
| `threads` | whole number | the engine's | The CPU worker limit (same as `--threads` and `--pool-workers`; it also sets `OMP_NUM_THREADS` unless you set that). The picture reader inherits it. |
| `pool_cores` | text or list | the engine's | Experimental. Pins the CPU expert workers to these logical processors: `"0,2,4,6"`, `"2-14:2"` or `[0, 2, 4, 6]`. An unreadable value is ignored, with a note. An engine option in `args` wins. It adds `--pool-cores`, which `strata-poly` does not parse (from the code, not run; see [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md#config-keys-that-become-engine-options)). On `strata-poly`, put `--pin-workers` in `args` instead. |
| `batch_telemetry` | true/false | unset | `true` sets `STRATA_BATCH_TELEMETRY=1` for the engine, and `false` removes it. Anything else stops the start. |

## Memory and caches

Most of these apply to `strata-poly` only. Paths are used as written; a relative path starts at the engine's `cwd`.

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `vram_elastic` | true/false | off | The expert cache in segments, so `POST /v1/vram` can give VRAM back and take it again ([VRAM_ELASTIC.md](VRAM_ELASTIC.md)). For the Strata project's engine only: `strata-poly` has no such option. With a GPU picture reader on one NVIDIA card, no batch slots and no `elastic` key in `vision`, the server turns it on in memory (the file is not changed) unless the key is set. |
| `vram_segment_mib` | whole number | the engine's `512` | Segment size for `vram_elastic`. |
| `ram_experts_mib` | whole number >= -1 | the engine's | `--ram-experts-mib` for `strata-poly`. |
| `pool_uncached` | true/false | off | `--pool-uncached` for `strata-poly`. |
| `pin_dir`, `cache_dir`, `pin_cache_mib` | text, text, whole number | none | The `strata-poly` pinned-expert cache. `cache_dir` uses `<cache_dir>/pins`. If neither folder is set and a `strata-<model>.pins` folder with `.bin` files sits beside the config, that folder is used. |
| `conversation_cache_mib` | whole number or `"auto"` | none | The server only reads this to tell whether the RAM conversation cache is on (a number above 0, or `"auto"`). It does **not** add the engine option: put `--conversation-cache-mib` in `args` for that. |
| `conversation_cache_dir` | text | none | The folder for the parked-conversation disk tier. Becomes `--conversation-cache-dir` (made absolute). |
| `conversation_cache_disk_mib` | whole number >= 0 | `0` (`16384` when a disk folder is set) | The disk budget. Also passed as `STRATA_POLY_CONV_DISK_MIB`. |
| `conversation_cache_disk_dir` | text | none | Becomes `STRATA_POLY_CONV_DISK_DIR`. |
| `conversation_cache_disk_queue_mib` | whole number >= 0 | `4096` | RAM held by writes in flight. |
| `conversation_cache_disk_min_tokens` | whole number >= 0 | `1024` | The fewest tokens before a conversation is parked to disk. |
| `conversation_cache_prefault_mib` | whole number >= 0 | `0` (off) | A prefaulted host buffer pool for parking. |
| `shared_prefix_mib`, `shared_prefix_dir` | whole number >= 0, text | `0` (off) | The shared prompt-prefix cache. The key wins over `--shared-prefix-mib` in `args`. A folder with a size of 0 stops the start. |
| `radix_prefix` | true/false | off | Opt-in Radix prefix reuse: the engine saves checkpoints where prompts that share a start fork, and reuses them (`--radix-prefix`). The key wins over `--radix-prefix` and `--no-radix-prefix` in `args`. `false` removes `--radix-prefix`, and adds `--no-radix-prefix` only when `STRATA_RADIX_PREFIX` is set. Anything but true or false stops the start. |
| `prefill_cache_bias`, `prefill_cache_bias_max` | number 0..16, whole number | the engine's | How prompt reading is chunked against the conversation cache. Mostly set on the command line (`--prefill-cache-bias`). `_max` is `0` (no limit) or 32..1048576. |
| `prefill_prefetch` | true/false | off | The command-line `--prefill-prefetch`, kept in the config. |
| `expert_profile_save`, `expert_profile_save_every` | text, number | off, `10` | Adds `--expert-profile-save` and `--expert-profile-save-every`, which `strata-poly` does not parse (from the code, not run). The Strata project's engine saves here what its adaptive tier learned, on quit and every N minutes (`0` = on quit only). The next start uses it in place of `--expert-profile` when the shape matches. |
| `basinkv` | true/false | off | Opt-in sparse KV cache for `strata-poly`. Then `basinkv_resident`, `basinkv_cap`, `basinkv_index`, `basinkv_kv_quant`, `basinkv_alpha` and `basinkv_beta` become the matching `--basinkv-*` options. See [BASINKV.md](BASINKV.md). |
| `slot_save_path` | text | off | The folder for session files (`/slots` save and restore). It is made private to your user. A relative path starts at `cwd`. |

## Loading and unloading

`lazy_load`, `idle_unload_s`, `min_free_vram_mib`, `before_load`, `before_load_timeout_s`, `before_load_strict` and
`before_load_ignore_failure` are described, with examples, in [DETAILS.md](DETAILS.md) (search for "Lazy start" and
"`--idle-unload`"). `lazy_load` does not work together with a `vision` section (it is for text only).
`before_load_timeout_s` defaults to `120`. A value that is not a number is replaced by the default, with a note.

## Sampling and thinking

`sampling`, `reasoning_effort`, `reasoning_budget_tokens`, `answer_room`, `reasoning_close_retry`, `reasoning_loop_recovery`,
`repeat_stop_tokens`, `degenerate_loop_guard`, `effort_position`, `anthropic_thinking` and `preserve_thinking` are in the table
in [DETAILS.md](DETAILS.md#config-keys-strata-modeljson-outside-args). What that table leaves out:

- `sampling` takes `temperature` (>= 0), `top_p` (0 to 1, not 0), `top_k` (whole number; `0` = off; the engine keeps at most
  64), `min_p` (0 to 1), `presence_penalty`, `repetition_penalty` (also `repeat_penalty`), `frequency_penalty`,
  `penalty_last_n` (also `repeat_last_n`) and `seed`. A bad value stops the start. Setting both spellings of one setting
  stops it too. A request's own field always wins; a field set to `null` falls back to the default.
- `reasoning_loop_recovery` is `false`, `"stop"`, `"recover"` (or `true`), or `"wrap"`.
- `anthropic_thinking` is `"model"` (the default) or `"on_request"`.
- `script_filter` is `"off"` (the default), `"auto"` or `"ban-cjk"`. `thinking_max_codeblocks` is a whole number, and `0` is off.
- `reasoning_close_retry`, `drop_oldest`, `truncate_middle`, `preserve_thinking`, `codex_thread_titles` and
  `codex_compaction_cache` are on only when the value is exactly `true`.
- `fit_max_tokens`, `answer_room` and `tool_call_recovery` are on unless the value is exactly `false`. `tool_call_recovery`
  must be true or false, or the start stops.

## Requests and tools

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `fit_max_tokens`, `drop_oldest`, `truncate_middle` | true/false | on, off, off | How a request that is too long for the context is handled. See [DETAILS.md](DETAILS.md#config-keys-strata-modeljson-outside-args). |
| `max_queue` | whole number 0..4096 | unset | How many requests may wait. Also `--max-queue`. |
| `queue_timeout` | number 0.1..600 | unset | Seconds a queued request waits. It needs `max_queue`. Also `--queue-timeout`. |
| `tool_call_recovery`, `tool_markup_retry`, `undeclared_tool_calls` | | | See [DETAILS.md](DETAILS.md#config-keys-strata-modeljson-outside-args). |
| `strict_model` | true/false | off | Answer an unknown `model` name with an error. Without it, only a name that looks like one of PolyStrata's own model ids but is not the loaded one is refused; placeholders such as `gpt-4` are accepted. With `switch_on_request`, a name that is another installed model loads that model instead. Also `--strict-model` and `STRATA_STRICT_MODEL=1`. |
| `aliases` | list or comma-separated text | none | More names the model answers to. |
| `warm_start` | `true`, `false` or a file path | off | Keeps the first turn of the last request warm, or the first turn of a chat request file ([DETAILS.md](DETAILS.md)). |
| `env_to_user`, `return_progress`, `codex_thread_titles`, `codex_compaction_cache` | true/false | off | See [DETAILS.md](DETAILS.md#config-keys-strata-modeljson-outside-args). |
| `mcp_servers` (or `mcpServers`), `mcp` | object | none | MCP servers, in Claude Desktop's shape; `"disabled": true` leaves one out. `mcp` takes `timeout_s` and `start_timeout_s` (seconds > 0), `max_result_chars`, `max_rounds` (whole number >= 1) and `image_results` (true/false). See [DETAILS.md](DETAILS.md#tools-from-mcp-servers). These keys run programs, so the web page cannot edit them. |

## Network and security

| Key | Default | What it does |
| --- | --- | --- |
| `host` | `127.0.0.1` | The address to listen on. `0.0.0.0` means every device on your network: set `api_key` first. `--host` wins. |
| `port` | none | **The server does not read this key.** The port is `--port` (default `8095`). Setup writes `port` so it can put `--port` in the `run-<model>.bat` or `.sh` file and print the address. Changing the key alone changes neither. The flag-to-key table is in [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md#server-flags-and-their-config-keys). |
| `api_key` | none | A key, or several. Empty text in the file means "no key". `--api-key` and `STRATA_API_KEY` win. An empty key given on purpose stops the start. |
| `telemetry_read_key` | none | A second key that can read telemetry only. It must differ from every API key. `STRATA_TELEMETRY_KEY` wins. |
| `cors_origins`, `trusted_origins`, `allowed_hosts` | local only | See [Network access](DETAILS.md#network-access). The server reads them from the config it **started** with, not at a model switch. |

## Images

`vision` (the picture reader) is described in [DETAILS.md](DETAILS.md#vision-settings-the-vision-section-of-strata-modeljson).
The keys that table leaves out:

| `vision` key | What it does |
| --- | --- |
| `exe`, `cpu_exe` | The reader program, and the one used when the GPU reader does not start. A relative path starts at `cwd`. `"component:..."` references are filled in from the engine package. A reader path that points at an older engine folder is replaced by the one in the engine in use, with a note. |
| `model` | The model file the reader loads together with the mmproj. |
| `gpu` | `true`: GPU reader. Missing or `false`: CPU reader. It also decides the default limit and whether the reader is on demand. |
| `threads` | CPU threads for the reader. When unset, it inherits the config's `threads` (or `--pool-workers`). |
| `max_tokens` | Default `1024` for a GPU reader and `300` for a CPU reader. `0` is no limit. |
| `elastic`, `elastic_idle_s`, `elastic_mib` | On demand. By default it is on for a CPU reader, and the server turns it on for a GPU reader on NVIDIA with one card. `elastic_idle_s` defaults to `120`. |
| `max_size` | Pictures larger than this box are scaled down. |

`images` is the image-generation section written by `setup --images` (Qwen-Image-2.1-Turbo through `sd-cli`). Its keys are
listed at the top of `terminal/serve/images.py`: `exe`, `backend`, `diffusion_model`, `vae`, `llm`, `quant`, `args`,
`gpu_policy` (`auto`, `keep`, `shrink` or `unload`), `reload` (`lazy` or `eager`), `max_n` (4), `max_side` (2048), `timeout_s`
(3600), `steps`, `sigmas`, `lib_dirs`, `env`, `gpu`, `uma`, `need_mib`, `out_dir`, `keep_files` (64), `native`, `noise`
(`sdcpp` or `strata`) and `vae_decoder` (`sdcpp` or `strata`).

## Other

| Key | Default | What it does |
| --- | --- | --- |
| `open_browser` | on | `false` stops `--open` opening the Monitor page. |
| `api_monitor` | off | Keeps the last 100 requests for `/api-monitor`. |
| `prevent_sleep` | off | Windows only. Must be true or false, or the start stops. |
| `memory_debug` | off | `true` (or `STRATA_MEMORY_DEBUG`) turns on memory diagnostics. |
| `switch_on_request` | off | A request that names another installed model loads it. Must be true or false. The server reads it from the config it starts with. |

### Terminal-only keys

`ui_resource_profile` (`"work"` means leave room for other programs; anything else means speed), `ui_vision_enabled` and
`vram_reserve_mib` are read by `terminal/strata_control/presets.py`, which describes the choices behind a setup for the
Terminal. The server does not use them. What they change in the engine was not checked.

## Which values `arch` takes

The server reads three: `qwen4exp`, `qwen35moe` and `hy4flash`. Nothing in the code checks the value against a list. Any
other text is kept and does nothing, and a typo such as `qwen4` silently turns off what `qwen4exp` switches on.

- `qwen4exp` (Qwen3.8-Flash-Next and Qwen4): the model card's sampling defaults, the Windows Qwen4 VRAM and RAM guards, and the
  Qwen4 effort handling.
- `qwen35moe` (Qwen3.6-35B-A3B): its own model-card sampling.
- `hy4flash` (Hy4-Flash): the server sets it itself when `args` point at a Hy4-Flash model file, and uses the Hy4 engine.
- **No `arch` at all** is normal for the other models on `strata-poly` (GLM, Gemma, LFM, Flint, Ornith, and so on). They keep
  their own defaults.

The setup tables that write `arch` are `FAMILIES` and `OWN_PATH_FAMILIES` in `terminal/setup.py`.

**Do not confuse it with the engine's architecture.** `strata-poly` ignores this key. It reads `general.architecture` from the
GGUF file and picks its code from that. `Engine::open()` in `engine/src/poly/engine.cpp` knows these names: `qwen35moe`,
`clover_moe`, `qwen4exp`, `inkling2`, `inkling2_loop`, `kolibri1`, `flint`, `lfm2moe`, `laguna`, `gemma4`, `glm5next` and
`deepseek4`. A file with another name is refused. Which models are available on which backend is in [MODELS.md](MODELS.md)
and [BACKENDS.md](BACKENDS.md). The Strata project's engine lists its own names with `strata --families`.

## Units and limits

Units are in the name: `_s` is seconds, `_mib` is MiB, `_gib` is GiB and `_tokens` is tokens. The ranges below are what the
code checks. "Not checked" means the code accepts any value and the engine or the OS decides.

| Key | Unit | Accepted | Default |
| --- | --- | --- | --- |
| `engine_ready_s` | seconds | more than 0 | 900 |
| `engine_silence_s` | seconds | 0 or more (0 = no limit) | 300 |
| `before_load_timeout_s` | seconds | a number (else the default, with a note) | 120 |
| `idle_unload_s` | seconds | a number; 0 or empty = never; no range check found | off |
| `min_free_vram_mib` | MiB | a whole number | off |
| `queue_timeout` | seconds | 0.1 to 600; needs `max_queue` | off |
| `max_queue` | requests | whole number 0 to 4096 | off |
| `parallel` | requests | whole number; `strata-poly` uses at most 16 and the PolyStrata engine 8 on one card; `--parallel` on the command line: 1 to 1024 | 1 |
| `max_active_decode` | slots | `auto`, `0` or `off`, or 1 to 1024 | off |
| `decode_quantum` | tokens | 0, or 8 to 4096 (from the server's help text) | 64 |
| `repeat_stop_tokens` | tokens | whole number, 0 or more (0 = off) | 256 |
| `reasoning_budget_tokens` | tokens | whole number; 0 or less = no budget | none |
| `thinking_max_codeblocks` | blocks | whole number, 0 or more | 0 |
| `sampling.temperature` | - | 0 or more | model card |
| `sampling.top_p` | - | above 0, up to 1 | model card |
| `sampling.top_k` | - | whole number, 0 or more (the engine keeps at most 64) | model card |
| `sampling.min_p` | - | 0 to 1 | 0 |
| `sampling.presence_penalty` | - | 0 or more | 0 |
| `prefill_cache_bias` | - | 0 to 16 (above 0 turns it on) | 0 |
| `prefill_cache_bias_max` | tokens | 0 (no limit) or 32 to 1048576 | 256 |
| `pin_cache_mib` | MiB | whole number, 0 or more (0 = no limit) | 0 |
| `ram_experts_mib` | MiB | whole number, -1 or more (-1 = all) | the engine's |
| `shared_prefix_mib` | MiB | whole number, 0 or more (0 = off) | 0 |
| `conversation_cache_disk_mib`, `_disk_queue_mib`, `_prefault_mib` | MiB | whole number, 0 or more | see the Memory table |
| `conversation_cache_disk_min_tokens` | tokens | whole number, 0 or more | 1024 |
| `vram_segment_mib` | MiB | whole number above 0 | 512 |
| `replica_load_tokens` | tokens | whole number | 3000 |
| `split_serve.min_prompt_tokens` | tokens | whole number, 0 or more | 2048 |
| `layer_split` | layer number | one rising number per card after the first; the first at 2 or more | `auto` |
| `gpu` | card number | whole numbers 0 or more, as `nvidia-smi` numbers them; no check found for a card number the PC does not have | none |
| `aliases` | names | a list of text, or one comma-separated text; empty entries are dropped; no other check | none |
| `api_key` | - | text or a list; spaces and line ends around a key are removed; a key that is empty after that stops the start | none |
| `mcp.timeout_s`, `mcp.start_timeout_s` | seconds | a number above 0 | the server's |
| `mcp.max_result_chars`, `mcp.max_rounds` | characters, rounds | whole number, 1 or more | the server's |
| `vision.max_tokens` | tokens per picture | whole number; 0 = no limit | 1024 GPU reader, 300 CPU reader |
| `vision.elastic_idle_s` | seconds | a number | 120 |
| `vision.elastic_mib` | MiB | whole number | 2048 or more |
| `images.max_n`, `.max_side`, `.timeout_s`, `.keep_files` | pictures, pixels, seconds, files | whole numbers | 4, 2048, 3600, 64 |
| `model_name` | - | **not checked**. It is used as the model's id. The draft-cost table's file name keeps only `A-Z a-z 0-9 . _ -` of it, 64 characters at most | the family's name |
| `display_name` | - | **not checked** (see its row) | the model's name |
| `--max-context` (in `args`) | tokens | the engine refuses less than **16** | 8192 |

Engine options have their own ranges, in the engine's help text ([ENGINE_OPTIONS.md](ENGINE_OPTIONS.md#engine-options-strata-poly)).
Where the help names a range (`--basinkv-cap` 1 to 64, `--basinkv-resident` a multiple of 256, `--park-checkpoints` 0 or 2 to
64, and so on), the engine stops with a message for a value outside it. A bad *number* is different: see
[Writing the file by hand](#writing-the-file-by-hand).

## Keys setup writes

Setup rewrites these on every run (`SETUP_KEYS` in `terminal/setup.py`): `exe`, `args`, `cwd`, `tokenizer`, `model_name`,
`log`, `lib_dirs`, `port`, `backend`, `env`, `gpu`, `gpus_asked`, `gpus_by`, `layer_split`, `host`, `api_key`, `draft_vocab`,
`vision`, `args_written`, `display_name`, `cuda`, `ui_budget_work_gib`, `shape_title` and `small_card`. Any other key is yours
and is kept. In `env`, only setup's own entries (`SETUP_ENV`) are refreshed; your other entries stay. In `vision`, only `exe`,
`cpu_exe`, `mmproj`, `model`, `gpu`, `max_tokens` and `threads` are setup's.

Setup writes `draft_vocab`, `cuda`, `ui_budget_work_gib`, `shape_title` and `small_card`, but no server code reads them. What
they mean was not checked.

## What the web page can edit

The Model settings card on the About tab (`GET` and `POST /config`, `terminal/serve/runconfig.py`) edits only these:
`sampling.temperature`, `sampling.top_p`, `sampling.top_k`, `sampling.min_p`, `reasoning_budget_tokens`,
`thinking_max_codeblocks`, `script_filter`, `conversation_cache_disk_mib`, `conversation_cache_disk_queue_mib`,
`conversation_cache_disk_min_tokens`, `conversation_cache_prefault_mib`, `fit_max_tokens`, `drop_oldest`, `truncate_middle`,
`preserve_thinking`, `anthropic_thinking`, `effort_position`, `aliases`, `idle_unload_s`, `mtp`, `lazy_load`,
`engine_silence_s`, `api_monitor`, `switch_on_request`, `open_browser`, and `--vram-reserve-mib` in `args`. An empty field
removes the key. Everything else, including the network, key, MCP and program keys, is kept as it is.

## Unverified

- No key on this page was run. Defaults and limits are read from the code as it is in this repository.
- `strata-poly` and the Strata project's engine read different keys in places (marked above). The Hy4-Flash engine ignores the
  tuning keys.
- The keys in [Terminal-only keys](#terminal-only-keys) and the setup-only keys in [Keys setup writes](#keys-setup-writes):
  what they change was not checked.
- Keys read only by the Terminal (`strata launch`, profiles under the state folder) are in
  [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md), not here.
