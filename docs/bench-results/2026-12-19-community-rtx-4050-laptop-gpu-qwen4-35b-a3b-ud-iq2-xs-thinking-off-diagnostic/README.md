# Qwen4-35B-A3B UD-IQ2_XS — Thinking-Off Diagnostic

**Date:** 2026-12-19
**Report type:** Community diagnostic A/B run
**Harness:** Strata `standard-v1` with temporary runner override
**Runtime:** PolyStrata 0.1.66 (custom track)
**Thinking:** Disabled
**Context:** 20,480 tokens
**GPU:** NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM

## Purpose

This run provides a diagnostic comparison against the thinking-enabled Qwen4 benchmark on the same hardware and runtime.

The benchmark runner was temporarily configured with:

`TEMPLATE_KWARGS = {"enable_thinking": False, "preserve_thinking": False}`

The request-level settings in `outputs.jsonl` confirm that both values were false. The original benchmark source was subsequently restored.

This is a diagnostic run, not a protocol-conforming standard-v1 result.

## Hardware and software

| Component | Configuration |
|---|---|
| CPU | AMD Ryzen 7 7735HS, 8 cores / 16 threads |
| RAM | 32 GB installed; 31.3 GiB reported by benchmark |
| GPU | NVIDIA RTX 4050 Laptop GPU, 6 GiB |
| GPU driver | 621.47 |
| CUDA | 13.5 |
| OS | Windows 10.0.26300 |
| Runtime | PolyStrata 0.1.66 |
| Model | Qwen4-35B-A3B-UD-IQ2_XS |
| Quantization | UD-IQ2_XS |
| Context | 20,480 |
| Slots | 1 |

## Benchmark results

| Workload | Prompt processing | Decode speed | TTFT |
|---|---:|---:|---:|
| Short decode | — | 46.8 tok/s | 1.39 s |
| 4K prompt | 1,180.3 tok/s | 45.3 tok/s | 3.50 s |
| 16K prompt | 1,351.1 tok/s | 43.0 tok/s | 12.20 s |

### Execution status

| Phase | Planned | Completed | Truncated |
|---|---:|---:|---:|
| Warmup | 1 | 0 | 1 |
| Performance | 9 | 2 | 7 |
| Sanity | 12 | 12 | 0 |

Only **2 of 9 performance requests completed without truncation**. Seven hit the configured output cap. Interpret the performance measurements cautiously; they do not represent a fully completed performance phase.

Sanity validation: **12/12 passed**. No inference requests failed.

## Diagnostic settings

- Same Qwen4 model and hardware as the thinking-enabled report.
- Context: 20,480 tokens.
- One inference slot.
- Thinking disabled using request-level template settings.
- The original runner source was restored after the diagnostic run.

The original `config.json` and `provenance/chat_template.jinja` do not independently record the temporary override. The request-level settings in `outputs.jsonl` are the evidence for the disabled-thinking configuration.

## Metadata limitations

- The Strata harness commit was not recorded.
- The raw `results.json` protocol metadata identifies a Qwen3.8 protocol/profile despite the actual Qwen4 model and Qwen4 profile.
- The runner-generated README contains inherited reasoning metadata that says thinking was on. That field does not reflect the actual diagnostic request settings. The request-level values in `outputs.jsonl` are authoritative for this diagnostic.
- Raw benchmark artifacts have been preserved unchanged.

## Artifacts

- `results.json` — structured benchmark results.
- `outputs.jsonl` — per-request settings and outputs, including the disabled-thinking override.
- `config.json` — runner configuration.
- `engine.log` — runtime log.
- `RUNNER-README.md` — original runner-generated report.
- `provenance/` — chat template and corpus provenance files.

## Interpretation

This run should be compared with the thinking-enabled report as a diagnostic A/B experiment only. The different truncation rates and incomplete performance phase prevent treating the two sets of performance figures as a clean, controlled throughput comparison.

## Metric sample counts and truncation

The performance summaries contain three samples (`n=3`) per workload, including requests marked as truncated in the execution counts.

A truncated request can still contribute measurable prompt-processing throughput, decode throughput and latency. Therefore, `completed` and summary sample count (`n`) are different measures.

All reported performance figures should be interpreted as measurements under the configured output cap. They do not establish unrestricted generation performance.
