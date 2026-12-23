# Community benchmark on NVIDIA GeForce GTX 1070

Measured on 2026-12-18 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce GTX 1070, 8 GiB VRAM
- CPU: Intel(R) Core(TM) i7-7700HQ CPU @ 2.80GHz (4 cores, 8 threads); installed RAM: 16.0 GiB; storage: KINGSTON SNV2S4000G SSD/NVMe; HGST HTS721010A9E630 HDD/SATA
- OS: Windows 10 (10.0.19045); GPU driver: 582.53; CUDA (driver supports up to): 13.0
- PolyStrata: project 0.1.66, commit bb3381bd; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=57.65, pcie=gen3 x16, pstate=P2, temp_c=78
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: Inkling-2-Mini-UD-IQ2_XXS
- Context: 20480 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Inkling-2-Mini-UD-IQ2_XXS.gguf --serve --max-context 20480
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 44 (43-50) | 0 | 100 (100-100) | 9 | not measured | 7.4 (7.3-7.5) | 2.17 (2.12-2.43) |
| 4K prompt, fresh | 4075 (4075-4075) | 0 (0-0) | 24 cap | 3 | 165.0 (164.9-165.5) | not measured | 24.73 (24.66-24.73) |
| 16K prompt, fresh | 16128 (16128-16128) | 0 (0-0) | 24 cap | 3 | 163.4 (163.2-164.2) | not measured | 98.72 (98.30-98.86) |
| agent session, follow-up turns | 15822 (15817-15835) at the last turn | see below | up to 64 | 3 | see below | 7.1 (7.0-7.4) | 29.02 (14.95-32.44) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.9 % (68.9-69.0); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14999 (14997-15003) new tokens of the files are read once); first turn (nothing cached) first token: 5.97 s (5.80-6.03). Corpus: `repo_docs` (53651994e553) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 555 | 0 | 555 | 96.6 | 5.799 | 7.7 |
| 1 | 4260 | 575 | 3685 | 113.8 | 32.413 | 7.2 |
| 2 | 6064 | 4323 | 1741 | 114.8 | 15.215 | 7.1 |
| 3 | 9552 | 6127 | 3425 | 108.3 | 31.663 | 7.1 |
| 4 | 12625 | 9615 | 3010 | 107.4 | 28.079 | 7.4 |
| 5 | 15835 | 12688 | 3147 | 111.4 | 28.301 | 7.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 1130 s.
