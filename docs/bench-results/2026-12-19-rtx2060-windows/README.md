# [Benchmark] Single vs. dual RTX 2060 on Windows with Swift Qwen4 35B A3B

Removing `--vram-physical` on the headless 6 GiB card raised median decode after a 3,072-token prompt from **7.49 to 36.51 tok/s**. After a 159-token prompt it fell **8.53%**. The single-card memory policy substantially changed how much the second card appeared to help.

## Hardware and method

Measured December 19, 2026 on Windows 11 Pro 22631, driver 621.47, CUDA 13.0, i7-8700K, 48 GiB RAM and two RTX 2060s. Both campaigns used the same production executable, built locally in SM75 Release mode from the unmodified official PolyStrata `v0.2.20-poly.16` tag. The model was Swift Qwen4 35B A3B UD IQ4_XS. All arms used 65,536 context, whole Q8_0 KV, eight CPU workers, MTP window 4, draft-cache boost 4.0, 256 MiB reserve and read-ahead off.

Each fresh session started from the same profile seed and a 48-token warm-up. Greedy requests ran in order with zero prompt KV reuse. Experts could carry over. W1 generated 768 tokens from 159, W2 generated 256 from 3,072 and W3 stopped naturally after four from 40,960. Tables show medians of three runs per arm. Throughput is in tokens/s.

## B1 · Matched hardware comparison

All three arms used physical VRAM budgeting. C split layers 25/15 across the x16 and x4 cards.

| Arm | W1 decode | W2 prefill | W2 decode | W2 total (s) | W3 prefill |
|---|---:|---:|---:|---:|---:|
| A · x16 | 76.61 | 403.9 | 8.19 | 38.891 | 667.1 |
| B · x4 | 56.56 | 106.0 | 31.54 | 37.125 | 179.1 |
| C · dual | 78.66 | 397.4 | 59.54 | 12.281 | 728.9 |

C gained 2.7% over A on W1 decode and 9.3% on W3 prefill. The much larger W2 decode ratio (7.27×) includes A’s slowdown. C initially held 3,055–3,147 experts versus A’s 1,296. W2 decode hit rates were 71.0% and 52.1%, respectively.

B’s W3 prefill split into two groups at **438.818, 178.907 and 179.066** in round order. C’s median was 4.07× B’s median, or 1.66× B’s faster first round. All three observations count.

## B2 · Matched memory policy on the x16 card

| Metric | A · physical | D · default DXGI-aware |
|---|---:|---:|
| W1 decode | 76.88 | 70.32 |
| W2 prefill | 407.99 | 545.65 |
| W2 decode | 7.49 | 36.51 |
| W2 first token (s) | 7.547 | 5.656 |
| W2 total (s) | 41.719 | 12.640 |
| W2 GPU energy (J, estimated) | 2,811 | 1,287 |
| W2 MTP acceptance | 41.53% | 52.39% |
| Experts after warm-up | 1,426 | 943 |
| Cache after warm-up (GiB) | 2.27 | 1.50 |
| W2 peak used / minimum free (MiB) | 5,861 / 95 | 5,063 / 893 |
| W2 decode expert hit rate | 51.71% | 38.61% |

The only intentional change was removing `--vram-physical`. W2 decode improved **4.98×, 4.18× and 4.75×** by pair. The median paired ratio was 4.75×. The ratio of arm medians was **4.87×**. Total latency fell 69.7% despite fewer resident experts and 5.9% more reported host-to-device bytes. W1 exceeded our 5% regression limit, yielding **B2_CONFIGURATION_TRADEOFF**.

## Practical comparison across campaigns

Compared with B2 D, B1 C decoded 11.9% faster on W1 and 63.1% faster on W2. D prefilled W2 37.3% faster relative to C. C therefore finished W2 just **359 ms earlier** and used an estimated **118 J less** GPU energy (1,169 vs. 1,287 J). These sessions came from separate campaigns. Neither configuration was optimized in this study.

## Related work

[Issue #818](https://github.com/simplexai-labs/PolyStrata/issues/818) first reported an SM75 MTP regression addressed in [`26cdc8573`](https://github.com/simplexai-labs/PolyStrata/commit/26cdc8573323de55597a3df707e0a3be8e71836d). In a [Poly.16 retest](https://github.com/simplexai-labs/PolyStrata/issues/818#issuecomment-7829420141) on a modified 22 GB RTX 2080 Ti, the reporter confirmed the MTP fix, separately questioned whether the WDDM cliff guard was too conservative, and proposed `--vram-physical` without testing it. The remaining decode gap was unexplained.

On our 6 GB RTX 2060, bypassing DXGI-aware budgeting hurt W2 decode but helped W1. [Issue #819](https://github.com/simplexai-labs/PolyStrata/issues/819) reports gains with several settings changed together on a hybrid laptop. [Draft PR #880](https://github.com/simplexai-labs/PolyStrata/pull/880) proposes revising the guard. The trade-off appears to depend on hardware and workload. B2 does not establish a shared cause, a guard defect or WDDM eviction.

## Reproduction and limits

See [commands, synthetic prompts, ranges and log excerpts](./REPRODUCE.md) and [all 39 requests](./results.csv). All semantic checks passed and all 15 sessions closed cleanly without CUDA or OOM errors. One W2 response per campaign differed in wording or formatting at the same output length. This custom community report is outside the draft standard suite.

These are descriptive results from one host. GPU 1 drove the desktop (~470 MiB occupied) and showed a 1,200 MHz ceiling of uncertain origin. PCIe width, clocks, startup bandwidth probes, residency and MTP varied. The comparisons cannot isolate PCIe bandwidth or compute scaling. Reduced memory pressure is plausible, but we had no direct eviction or continuous residency measurements. D logged no numeric DXGI budget. B2 did not repeat W3 or dual GPU. Sampled energy covers active GPUs only and excludes the rest of the system.
