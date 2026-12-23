# Strata standard benchmark: NVIDIA GeForce RTX 4050 Laptop GPU

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261219T131204Z-5a15e227`, started 2026-12-19T13:12:04Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- the Strata commit is unknown (not a git checkout and no COMMIT file)

## Hardware and software

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GiB dedicated)
- CPU: AMD Ryzen 7 7735HS with Radeon Graphics; RAM: 31.3 GiB
- Storage of the model files: ssd KINGSTON SNV3S1000G (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 621.47; runtime: cuda 13.5
- Strata commit: `not measured`; engine 0.1.66; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-ud-iq2_xs; quantization UD-IQ2_XS; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` `cce1a248ac223b74...`; `Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf` `419b93856e79a6f2...`
- Track: **custom** (Diagnostic A/B: thinking disabled; same 20K profile; temporary benchmark runner override.)
- Context 20480 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 3 min 16 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 46.8 (45.6-49.6) n=3 | 1.39 (1.30-3.56) n=3 | 1.39 (1.30-3.56) n=3 | 12.3 (12.0-13.9) n=3 | 2/3 |
| prompt-4k | 1180.3 (1061.5-1186.8) n=3 | 45.3 (44.6-46.7) n=3 | 3.50 (3.48-3.89) n=3 | 3.50 (3.48-3.89) n=3 | 14.9 (14.8-15.0) n=3 | 3/3 |
| prompt-16k | 1351.1 (1350.4-1351.5) n=3 | 43.0 (41.8-44.6) n=3 | 12.20 (12.19-12.20) n=3 | 12.20 (12.19-12.20) n=3 | 23.7 (17.4-24.4) n=3 | 2/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 2 | 7 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **12 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | pass | the expected JSON value |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | pass | the expected JSON value |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
