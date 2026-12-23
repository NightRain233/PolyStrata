# Community benchmark on NVIDIA GeForce RTX 3050 6GB Laptop GPU

Measured on 2026-12-18 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6 GiB VRAM
- CPU: 13th Gen Intel(R) Core(TM) i5-13450HX (10 cores, 16 threads); installed RAM: 15.7 GiB; storage: NVMe BC901 NVMe SK hynix 1024GB SSD/NVMe
- OS: Windows 11 (10.0.28120); GPU driver: 621.47; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- PolyStrata: project 0.1.66, commit bb3381bd; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=44.02, pcie=gen4 x8, pstate=P0, temp_c=74.09
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), IQ2_S; model revision was not recorded
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --max-context 131072 --expert-profile expert-profile.txt --vram-reserve-mib 256 --vram-physical --vram-pool --tail-skip 4 --ple-direct --basinkv --basinkv-resident 2048 --basinkv-cap 8 --basinkv-index sphere --basinkv-kv-quant wht_int4
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 44 (41-49) | 0 | 100 (100-100) | 9 | not measured | 48.4 (34.2-55.2) | 2.04 (1.72-2.34) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 535.3 (407.3-577.3) | not measured | 7.63 (7.07-10.00) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 876.3 (731.6-881.3) | not measured | 18.47 (18.35-22.06) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 797.2 (785.6-800.4) | not measured | 40.36 (40.17-40.93) |
| agent session, follow-up turns | 14977 (14953-14979) at the last turn | see below | up to 64 | 3 | see below | 51.5 (36.2-70.5) | 7.03 (6.42-10.75) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-31) (earlier turns that the cache did not hold; the 14156 (14134-14156) new tokens of the files are read once); first turn (nothing cached) first token: 3.15 s (2.92-4.85). Corpus: `repo_docs` (53651994e553) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 537 | 0 | 537 | 123.4 | 4.846 | 43.6 |
| 1 | 4047 | 536 | 3511 | 331.4 | 10.754 | 36.2 |
| 2 | 5709 | 4110 | 1599 | 186.8 | 8.749 | 38.9 |
| 3 | 9078 | 5772 | 3306 | 313.3 | 10.724 | 49.2 |
| 4 | 11941 | 9141 | 2800 | 278.1 | 10.23 | 52.5 |
| 5 | 14953 | 12004 | 2949 | 299.3 | 9.985 | 50.2 |

Per-request data, including engine timing fields: `results.json`. The server was already running (`started_server: false`), so no startup log excerpt was captured.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 421 s.
