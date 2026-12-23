# Strata standard benchmark: NVIDIA GeForce RTX 4050 Laptop GPU

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261219T125934Z-0183e4ee`, started 2026-12-19T12:59:34Z. **Status: nonconforming.**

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
- Track: **custom** (no notes given by the operator)
- Context 20480 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 3 min 46 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 46.3 (45.2-48.8) n=3 | 1.70 (1.50-3.80) n=3 | not measured | 13.0 (12.6-14.3) n=3 | 3/3 |
| prompt-4k | 1038.5 (951.7-1040.0) n=3 | 46.9 (45.1-48.6) n=3 | 3.98 (3.98-4.41) n=3 | 11.28 (11.28-11.28) n=1 | 15.3 (14.5-15.3) n=3 | 3/3 |
| prompt-16k | 1279.0 (1273.8-1286.2) n=3 | 45.1 (44.3-45.1) n=3 | 12.91 (12.84-12.92) n=3 | not measured | 24.2 (24.2-24.5) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **10 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
