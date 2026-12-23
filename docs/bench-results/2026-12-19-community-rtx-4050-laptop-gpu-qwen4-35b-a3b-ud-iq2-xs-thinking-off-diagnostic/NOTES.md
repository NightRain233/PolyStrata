# Technical Notes

## Run identity

- Run ID: `20261219T131204Z-5a15e227`
- Thinking: disabled
- Profile selected: `qwen4-iq2-xs-20k`
- Context: 20,480
- Runtime: PolyStrata 0.1.66

## Diagnostic override

The temporary runner override was:

`TEMPLATE_KWARGS = {"enable_thinking": False, "preserve_thinking": False}`

The original benchmark source was restored after the run. Request-level `chat_template_kwargs` in `outputs.jsonl` show both values as false.

## Interpretation cautions

1. The harness commit is unknown.
2. The raw protocol identifier and profile refer to Qwen3.8 rather than the actual Qwen4 model/profile.
3. Seven of nine performance requests were truncated; only two completed.
4. All twelve sanity checks passed.
5. The runner-generated README contains inherited thinking metadata inconsistent with the actual request-level settings.
6. The raw results and outputs have not been edited to conceal metadata discrepancies.

## Data integrity

The original runner-generated README is retained as `RUNNER-README.md`. The original JSON, JSONL, log and provenance artifacts are preserved.
