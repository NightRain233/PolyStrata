# Community benchmark on NVIDIA GeForce GTX 1080

Measured on 2026-12-17 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce GTX 1080, 8 GiB VRAM
- CPU: Intel(R) Core(TM) i7-6700K CPU @ 4.00GHz (4 cores, 8 threads); installed RAM: 62.7 GiB; storage: sda  Samsung SSD 850 EVO M.2 250GB sata; sdb  OCZ-AGILITY3                  sata; sdc  ST2000VN000-1HJ164            sata
- OS: Linux 7.0.0-44-generic; GPU driver: 580.196.07; CUDA (driver supports up to): 13.0
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=83.12, pcie=gen3 x16, pstate=P2, temp_c=69
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 32768 --expert-profile expert-profile.txt --conversation-cache-mib auto
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a PolyStrata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 21.2 (11.9-41.3) | 0.88 (0.75-1.09) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 381.4 (355.4-385.0) | not measured | 10.56 (10.49-11.32) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 416.3 (405.1-416.8) | not measured | 38.71 (38.66-39.67) |
| agent session, follow-up turns | 14971 (14964-14974) at the last turn | see below | up to 64 | 3 | see below | 41.1 (30.3-48.0) | 11.35 (6.08-13.22) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.1-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14139 (14137-14139) new tokens of the files are read once); first turn (nothing cached) first token: 2.41 s (2.39-2.73). Corpus: `repo_docs` (7787e1a9c0f9) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 205.5 | 2.731 | 35.9 |
| 1 | 4068 | 578 | 3490 | 271.0 | 12.895 | 30.3 |
| 2 | 5730 | 4131 | 1599 | 237.0 | 6.779 | 32.7 |
| 3 | 9099 | 5793 | 3306 | 250.7 | 13.218 | 37.1 |
| 4 | 11962 | 9162 | 2800 | 255.0 | 11.018 | 47.2 |
| 5 | 14974 | 12025 | 2949 | 243.5 | 12.144 | 41.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 412 s.
