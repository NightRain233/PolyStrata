# Qwen4-35B-A3B UD-IQ2_XS — RTX 4050 Laptop

**Date:** 2026-12-19
**Report type:** Community experimental benchmark
**Harness:** Strata `standard-v1`
**Runtime:** PolyStrata 0.1.66 (custom track)
**Thinking:** Enabled
**Context:** 20,480 tokens
**GPU:** NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM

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
| Model files | Two GGUF shards |
| Context | 20,480 |
| Slots | 1 |

## Benchmark results

Results below are medians from the recorded performance repetitions.

| Workload | Prompt processing | Decode speed | TTFT |
|---|---:|---:|---:|
| Short decode | — | 46.3 tok/s | 1.70 s |
| 4K prompt | 1,038.5 tok/s | 46.9 tok/s | 3.98 s |
| 16K prompt | 1,279.0 tok/s | 45.1 tok/s | 12.91 s |

### Execution status

| Phase | Planned | Completed | Truncated |
|---|---:|---:|---:|
| Warmup | 1 | 0 | 1 |
| Performance | 9 | 0 | 9 |
| Sanity | 12 | 12 | 0 |

All nine performance requests were truncated at the configured output limit. Treat the reported performance figures as measurements from capped requests, not evidence of unrestricted generation throughput.

Sanity validation: **10/12 passed**. Two cases failed strict JSON validation because the model returned Markdown code fences around the JSON. No requests failed at the inference level.

## Configuration and methodology

- Strata `standard-v1` frozen prompt suite.
- One warmup, three repetitions for short, 4K and 16K workloads.
- Twelve sanity checks.
- Thinking enabled and preserved.
- Reasoning effort: `xhigh`.
- Sampling: temperature 1.0, top-p 0.95, top-k 20.
- One inference slot.

This benchmark used the Strata standard-v1 harness against PolyStrata. It is not a native PolyStrata benchmark.

## Important metadata limitations

This run is published as a community experimental result, not a fully conforming protocol-certified result.

- The Strata harness commit was not recorded. The runner marked the run nonconforming because the commit could not be identified.
- The raw `results.json` protocol metadata identifies `strata-qwen38-thinking-v1-draft.1` and profile `qwen3.8-flash-next-thinking`, although the actual model was Qwen4-35B-A3B and the selected profile was `qwen4-iq2-xs-20k`.
- Raw benchmark artifacts have been preserved unchanged. These metadata discrepancies are disclosed rather than silently corrected.

## Artifacts

- `results.json` — structured benchmark results.
- `outputs.jsonl` — per-request inputs, settings and outputs.
- `config.json` — runner configuration.
- `engine.log` — runtime log.
- `RUNNER-README.md` — original runner-generated report.
- `provenance/` — chat template and corpus provenance files.

## Reproducibility

The report records the hardware, runtime, model quantization, context, sampling settings and available corpus provenance. Exact reproduction is limited by the missing Strata harness commit and the protocol metadata mismatch described above.

## Metric sample counts and truncation

The performance summaries contain three samples (`n=3`) per workload. These samples include requests marked as truncated in the execution counts.

A truncated request can still contribute measurable prompt-processing throughput, decode throughput and latency. Therefore, `completed` and summary sample count (`n`) are different measures.

All reported performance figures should be interpreted as measurements under the configured output cap. They do not establish unrestricted generation performance.
