# Mistral 5 Nano (NemoChonk)

**Status: experimental.** The `strata-poly` engine reads Mistral 5 Nano (NemoChonk 95B-A7B Preview, GGUF architecture
`nemochonk`) text and pictures. It has been checked on a tiny synthetic fixture and on real 53.4-59.1 GB AtomicChat and
Unsloth files on an RX 9070 XT 16 GB. Keep this page in step with what has actually been run.

## What the model is

NemoChonk is a hybrid model of 40 blocks. Each block starts with one of two mixers:

- **32 GDP layers**: a gated delta-product mixer with 24 heads, 128-value state, 3 Householder updates per token,
  a 4-tap causal convolution and output gating and norm.
- **8 attention layers**: 16 query heads, one key/value head, 256-value keys/values, no RoPE. An indexer scores
  token positions with 4 heads of 128 values and keeps the top 2,048 keys.

Hidden state is three residual streams joined by per-layer read/write/mix weights. Every block has a dense or expert
FFN, or no FFN: 28 MoE blocks, 4 dense blocks and 8 mixer-only blocks. The MoE blocks have 512 experts, top-10 plus
one shared expert, a 768-value latent, 4,096-value expert hidden size and squared-ReLU with a tanh clamp of 16.

Pictures use Mistral's Pixtral (patch-merge) vision encoder in the 3.4 GB BF16 mmproj: 30 blocks, width 2048,
16 heads of 128, patch 14, RMS norms, separate q/k/v/o projections, 2D RoPE (adjacent pairs; the first half of a head
turned by the row with even frequencies, the second by the column with odd frequencies), a SiLU-gated FFN, a final
RMS norm, a 2x2 patch merger (channel-major im2col), and a two-layer tanh-GELU projector to 3072. Each merged row
gets a `[IMG_BREAK]` row after it except the last. A prompt image is one `[IMG]` marker in the model's chat template:
the encoder's rows (merged patches and `[IMG_BREAK]` rows) stand in its place, followed by the text model's
`[IMG_END]` token.

The server handles the model's `[THINK]...[/THINK]` reasoning and `[TOOL_CALLS]name[ARGS]{json}` tool calls. The
`tekken-num3` pre-tokenizer splits numbers into right-aligned groups of three digits. Setup bundles the model's full
chat template because AtomicChat's GGUF carries a shorter template without tools.

## Install

```bash
./setup.sh --family nemochonk
```

`./setup.sh --family nemochonk` offers four pinned sizes:

- `MXFP4_MOE` (the default): AtomicChat's two shards (53.4 GB), MXFP4 routed experts and Q8_0 dense weights.
- `Q4_K_M`: AtomicChat's two shards (59.1 GB), Q4_K and Q6_K routed experts and Q4_K/Q6_K dense weights: larger than
  MXFP4_MOE, for testing and comparing the K-quant kernels.
- `UD-Q4_K_XL`: Unsloth's two shards (53.4 GB), the same MXFP4 experts and Q8_0 dense weights in a different
  repository.
- `UD-Q8_K_XL`: Unsloth's two shards (58.0 GB), the same MXFP4 experts with BF16 dense weights.

Setup writes `strata-nemochonk-<size>.json` and its start script. Other NemoChonk GGUFs can be run with
`--custom-gguf` or `--gguf-dir` when every tensor is a type the engine's kernels read (MXFP4, Q8_0, BF16, F32, F16 and
the K/IQ quantizations the quant layer and `gemm_iq_i8_grouped` cover); an unreadable type is refused at load with the
tensor named.

Images are on by default (`--vision yes`; `--vision no` turns them off): setup also downloads the 3.4 GB
`mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` and writes the picture reader into the config. The Pixtral tower
runs on the GPU with CUDA or HIP builds (`vit_gpu.cu`; ~3.3 GiB of GPU memory at its 300-token limit, about 7 s to
load and warm up) and on the CPU (`vit_cpu.cpp`) otherwise or with `--vision cpu`. Setup picks the GPU reader from
23.5 GB of VRAM (`vision_gpu_min_gb`), so an RX 9070 XT 16 GB gets the CPU reader by default; `--vision gpu` builds and
selects the HIP reader there, and the server needs room for it (on 16 GB, an elastic `vision` section with
`elastic_mib` ~4500 gives it VRAM from the expert cache; see the tested runs below). The CPU reader is elastic and stops
after 120 s without a picture; the server starts the GPU reader on demand when the config is elastic.
Setup offers 8K, 32K, 64K (the default), 128K and 200K contexts; `--max-context` overrides it. 64K takes about 0.8 GB
of attention-cache VRAM in fp16; 200K takes about 2.4 GB. A 256K context (`--max-context 262144`) has also been run on
the 16 GB card below.

On Linux with an AMD card, `strata-poly` is compiled with HIP. The engine's tiny fixture ran on an RX 9070 XT
(`gfx1201`) with ROCm.

## How it runs

- The 32 GDP layers, 8 sparse-attention layers, three-stream hyper-connections and latent shortcut MoE are native
  `strata-poly` code (`engine/src/poly/nemochonk*.{cpp,cu,hpp}`). Attention is sparse: the lightning indexer picks
  the top 2,048 keys per query.
- `STRATA_NEMO_ATTN_WMMA=1` (opt-in, RDNA4 gfx1200/gfx1201 only) runs prompt chunks of 64 rows or more on the
  matrix cores: one block handles one query row with all 16 query heads in a 16x16 WMMA tile, so K/V is read once a
  chunk for all heads instead of once per head. Both fp16 and Q8_0 caches go through it; the default remains the
  scalar warp path with head-major blocks.
- `STRATA_NEMO_IDX_WMMA=1` (opt-in, RDNA4 only) runs the prompt lightning indexer's 4-head, 128-value scoring on
  gfx12 WMMA: one block handles 16 query rows and 4 warps x 4 iterations x 16 = 256 keys. Queries are split into
  FP16 hi+lo pairs in shared memory (about 22 mantissa bits against the scalar FP32 path) and keys stay the fp16
  cache. The scalar path remains the default. `STRATA_NEMO_SCORE_ROWS` sets the rows scored per launch (default 64;
  the score buffer takes `rows * max_context * 4` bytes, 64 MiB at 262,144 context) and `STRATA_NEMO_ROUTE_CHUNK`
  sets the prompt grouped-expert route chunk (default 512; 2,048 measured about 2% faster at 15K, with about 10
  fewer VRAM experts).
- Routed experts live in the shared expert cache. Experts resident in VRAM run through `native_mmvq` /
  `native_mmvq_slots`; uncached experts run on the CPU with PolyStrata's quant kernels (`cpu_experts`) for each layer's
  tensor type. On AVX-512 CPUs, `cpu_mxfp4_avx512.cpp` adds two-weight-row MXFP4 kernels with prepared Q8_0 activations
  for prompt batching. Dense layers use the engine's normal `lin` path for Q8_0, BF16, F32 and the quant types its
  kernels cover.
- During prompt prefill, the hot grouped GPU path calls `gemm_iq_i8_grouped` with each layer's expert type (MXFP4,
  Q4_K, Q6_K, Q8_0 and the other types its int8/WMMA kernel takes). Uncached experts used enough times are streamed
  through a 512 MiB device staging ring and reused across prompt calls, so the prompt path is not limited to
  one-token CPU expert calls. `STRATA_NEMO_STREAM=0` turns streaming off; `STRATA_NEMO_STAGE_MB` changes the ring size
  and `STRATA_NEMO_STREAM_MIN_USES` the reuse threshold; `STRATA_NEMO_PROMPT_GPU=0` keeps prompt experts on the CPU.
- A decode step batches the GDP and attention Q8_0 projections, fuses the GDP convolution, L2 norm, gate norm and
  squared-ReLU quantization, and fuses the MoE weighted sum, routed norm, latent projection and hyper-connection
  write. The shortcut MoE router and latent projection are queued before the mixer so CPU experts overlap with the
  card's mixer and shared expert.
- Decode tracks the recent routed uses of each expert and enables the engine's expert swaps (default 64 at a time,
  `--expert-swaps 0` keeps the split chosen at load). An uncached expert used often is uploaded into the slot of a
  cached expert used less, so the VRAM share rises during an answer instead of staying at the profile's initial
  placement. The prompt path fuses squared-ReLU clamp with its int8 activation quantization, and the GDP recurrence
  computes two value columns a warp with the decay and beta gates computed once a warp.
- Opt-in host expert cache (`STRATA_NEMO_HOST_CACHE_MB`, whose PR #909 name `NC_HOST_CACHE_MIB` is accepted as an
  alias; `0` or unset off, `auto` or a MiB number on): when the GGUF is larger than the page cache can keep, the
  engine selects the cold (outside-VRAM) experts with the highest profile use counts, locks their mapped pages in RAM
  with `mlock` (Linux) or `VirtualLock` (Windows) up to the budget, drops the mapped pages of dense and VRAM-resident
  weights, and prefetches the remaining cold experts and `token_embd.weight` into the page cache. While it is on, the
  engine's background cold mapper and page-cache read-ahead are disabled; expert swaps stay off unless
  `STRATA_NEMO_HOST_CACHE_SWAPS=1`. `auto` leaves 8 GiB of host RAM free above the baseline in use and caps the cache
  at the cold experts' bytes; a number is capped the same way. Supported on Linux (`mlock`, needs a memlock limit that
  allows the chosen size, such as `ulimit memlock=-1`) and Windows (`VirtualLock`, expanding process working-set
  limits when permitted). `STRATA_NEMO_HOST_CACHE_SWAPS=1` (opt-in) keeps the
  source pages of the VRAM-resident experts locked too and leaves expert swaps on, so hot cold experts still move
  into VRAM as an answer is written while their replacements remain fast CPU experts in locked RAM. It needs about
  the VRAM experts' bytes more host RAM (7.1 GiB for 2,283 experts at load on the 16 GB card below); with all
  14,336 experts' pages locked, the process held about 44.6 GiB of RAM.
  Measured on the RX 9070 XT 16 GB, Ryzen 9 9950X3D and 60 GiB RAM with the 53.4 GB `MXFP4_MOE` file: `auto` locked
  33.0 GiB (10,586 experts) and prefetched 6.8 GiB (1,913 experts plus the token table) in 11.5 s. A 10,704-token
  document prompt read in 11.06 s (**967.4 tokens/s** prefill) and a 11,952-token one in 11.08 s (**1,079.1 tokens/s**),
  with 4 tokens generated in 59-69 ms; without the cache the same prompts varied from about 13 to 24 s, and could stall
  to 40-60 s when memory pressure evicted the page cache. Experts outside the locked budget stay in the ordinary page
  cache and can still be evicted if memory is tight.
- MTP drafting (`--window N` with the MTP block, `--mtp-window` for its depth): the block after the model's own
  (`blk.40`) is a full-attention MoE block without hyper-connections. It reads the model's output for the token
  before it and the token's embedding through `nextn.eh_proj`, and its guess goes through the model's own head. A
  window's verify pass batches cached GPU experts through `native_mmvq_slots` with deterministic route-order
  combination while overlapping uncached experts on the CPU, and writes the GDP convolution and delta state after
  each token into the rollback snapshot, so a rejected guess puts the state back and only the accepted tokens are
  replayed. The MTP weights are not in the AtomicChat MXFP4_MOE file: Unsloth ships them as
  `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, which is passed with `--draft-model`.
- BasinKV, multi-sequence batching, SSD snapshots, and multi-GPU `--layer-split`: `--basinkv` (with Quest or Sphere
  index and `int8` / `wht_int4` host compression, plus optional `--basinkv-pool-mib` paged shared cold pool on CUDA)
  replaces flat attention KV caches with a fixed-budget hot VRAM slab and compressed host tier, including per-sequence
  pools for `--batch > 0`, conversation snapshot save/load (`row_format_tag()`), and `--layer-split` across multiple
  GPUs. `--basinkv-hot-quant q8_0` is not implemented on NemoChonk yet.
- Pictures: `tools/vision/own` reads the mmproj geometry (`vit_geometry.cpp`, projector `pixtral`), prepares the
  picture exactly as mtmd's dynamic-size preprocessor (bicubic with padding, 8 to 1,024 merged tokens), and runs the
  tower on the GPU (`vit_gpu.cu`, CUDA and HIP) or on the CPU (`vit_cpu.cpp`). The reader returns merged patch rows and
  `[IMG_BREAK]` rows as one SVE1 record;
  the server replaces each `[IMG]` in the prompt with that many pad rows followed by `[IMG_END]`, and the engine's
  ordinary `Image` row path feeds them to `strata-poly`. NemoChonk has no position table or RoPE on text positions, so
  picture rows are ordinary positions in the sequence.
- `STRATA_POLY_CPU_X2=0`, `STRATA_CPU_PROFILE=1`, `STRATA_NEMO_DECODE_STATS=1` and `STRATA_NEMO_PROFILE=1` (or `2`
  for host timings only) are profiling/debug switches used while tuning this path.

## Limits of this build

- The Pixtral vision tower runs on the GPU on CUDA and HIP builds (`vit_gpu.cu`) and on the CPU otherwise; the Metal
  and SYCL picture readers still use their generic paths and fall back to the CPU for this tower. On a 16 GB card the
  GPU encoder takes about 3.3 GiB of VRAM, so the default setup keeps the CPU reader there and `--vision gpu` (or an
  elastic vision section) is the opt-in. Its GPU output matches the CPU reader closely but is not bit-identical (see
  the tested runs below).
- MTP drafting is opt-in and off by default.
- Quantized tensors must use a type the selected kernels cover. The engine runs the MXFP4_MOE, Q4_K_M, UD-Q4_K_XL and
  UD-Q8_K_XL files, and each layer's expert type is used by `native_mmvq`, `cpu_experts` and (for prompt batches)
  `gemm_iq_i8_grouped`; mixed per-layer types such as Me-Daniel's single-file DMix Q2_K (30.7 GB, IQ2_XS/IQ2_XXS/
  IQ3_XXS experts and Q6_K dense weights) work the same way. Other NemoChonk GGUFs can be run with `--custom-gguf` or
  `--gguf-dir` when every tensor is a type these kernels read; exotic lower-bit files whose expert types are missing
  are refused with the type named.
- `--kv` supports fp16 (the default) and q8_0. q8_0 stores the attention K/V caches as ggml Q8_0 blocks (half the
  K/V bytes); the indexer keys stay fp16, and q4_0, nvfp4, int8 and fp8 are not implemented. The engine's
  conversation cache records the format, so a cache saved with one is not read with the other. Under q8_0 a
  drafted answer is not bit-identical to the same answer without drafting (fp16 is): the cache is lossy, so the
  one-ulp rounding differences between a window's batched rows and one-at-a-time decode become different stored
  blocks. The cache's error itself is small: the first token's distribution matched fp16 closely (below).
- The AVX-512 MXFP4 CPU kernels are selected at runtime when the CPU has AVX-512 F/DQ/BW/VL + VNNI; other CPUs use
  the generic CPU expert path and have not been benchmarked.

## What has been tested

- A tiny synthetic NemoChonk GGUF (4 layers covering GDP dense, GDP MoE, attention MoE and mixer-only blocks, with
  `tekken-num3` metadata) matches a NumPy reference of the model graph to a correlation above 0.999. Prompt and
  one-token-at-a-time decode give the same logits; all experts in VRAM, none in VRAM and a mixed cached/CPU split
  agree bit for bit on the fixture.
- `poly_cpu_x4_test` checks the MXFP4 AVX-512 kernels bit for bit against the one-row kernel: 0 differing values of
  7,296 for odd block counts and precomputed scales, and 0 of 21,760 for both two-row prepared kernels across row
  counts 1..16. It and `poly_cpu_iq8_test` also check the eight-row IQ CPU kernels (Q3_K, Q4_K, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) bit for bit against the one-row kernels: 0 differing values with
  `STRATA_POLY_CPU_IQ8` on or off, and 0 of 4,096 floats in the `cpu_experts(rows=8, m=1..8)` end-to-end check.
- The real 53.4 GB AtomicChat `MXFP4_MOE` file (two shards) ran on Linux on an RX 9070 XT 16 GB, Ryzen 9 9950X3D
  and 60 GiB RAM with ROCm, `--threads 16`, one server slot:
  - 16,530-token prompt: 14,072 ms (**1,174.6 tokens/s** prefill).
  - 94,665-token prompt: 101,822 ms (**929.7 tokens/s** prefill), 365 tokens generated in 6,751 ms (**54.1 tokens/s**
    decode) at 128K context.
  - 116,229-token prompt at 256K context (`--max-context 262144 --kv-whole`): 139,752 ms (**831.7 tokens/s**
    prefill), 327 tokens generated in 6,109 ms (**53.5 tokens/s** decode). The expert cache held 2,273 of 14,336
    routed experts (7.08 GiB) with 251 MiB of VRAM free after the prompt.
- Expert swaps: on the RX 9070 XT 16 GB with the 5.5 GiB expert cache and `--threads 16`, a 160-token answer went
  from 19.5% to 48.8% routed experts served from VRAM (1,947 swaps) and from **49.2** to **56.3 tokens/s**
  (+14%) with the same prompt and options. The prompt path (`4,582` tokens) stayed at about **1,280 tokens/s**
  (old 1,279-1,285, new 1,280-1,287; one outlier 1,158). `--prompt-batch 2048` raised the 4,582-token prompt to
  1,329-1,347 tokens/s but leaves fewer experts in VRAM, so the default stays 1,024.
- With `--expert-swaps 0` and a fixed 1,700-expert cache, greedy tokens match the previous engine binary on
  1,006-token prompts; expert swaps move some experts between the GPU and CPU sums, as in the other `strata-poly`
  engines, so `--expert-swaps 0` keeps the loaded split bit-identical. Short OpenAI chat requests with reasoning,
  streaming, a tool call and a tool-result round trip answered correctly.
- Quantizations (HIP, RX 9070 XT 16 GB, `--threads 16`, greedy): AtomicChat `MXFP4_MOE`, `Q4_K_M` and Unsloth
  `UD-Q4_K_XL`, `UD-Q8_K_XL` all answered a 28-token `What is 2+2? Answer with just the number.` prompt with `4` in a
  24-token cap. On the 2,185-token prompt (above the 2,048-token indexer window), `MXFP4_MOE`, `UD-Q8_K_XL` and
  Me-Daniel's DMix Q2_K also finished with `4`. `Q4_K_M` uses K-quant dense weights and routed experts; `UD-Q4_K_XL`
  uses MXFP4 experts with Q8_0 dense weights; `UD-Q8_K_XL` uses MXFP4 experts with BF16 dense weights; `DMix Q2_K`
  mixes IQ2_XS/IQ2_XXS/IQ3_XXS experts across layers with Q6_K dense weights. DMix answered `4` both with the normal
  HIP cache and grouped prompt path and with `--no-gpu-experts` (all experts on CPU, with `STRATA_POLY_CPU_IQ8` on
  and off).
- `poly_nemochonk_wmma_test` checks the opt-in RDNA4 WMMA prompt attention against the scalar path: dense, sparse and
  mixed rows with fp16 and Q8_0 caches, masked and past-causal selection entries and a top_k that leaves a partial
  32-cell chunk. On the RX 9070 XT the largest output difference to the scalar path was 5.4e-7. A synthetic
  1,024-row, 2,048-key sparse call took 8.63 ms on the scalar path against 1.26 ms on WMMA (fp16) and 11.10 against
  1.60 ms (Q8_0), about 6.9x. The same test now also checks `STRATA_NEMO_IDX_WMMA` against the scalar indexer on
  rows 64, 71, 128 and 33 with query scales 0.01..10: the largest difference was 1.3e-5 on scores of magnitude 23.7.
  A synthetic 2,048-row prompt indexer call took 27.75 ms scalar against 2.96 ms WMMA at 18K context (9.4x), and
  96.43 against 8.77 ms at 65K context (11.0x).
- `poly_idx_select_test` checks `idx_select` against a host reference for `kpool=1` and `kpool=4`, ties, the cut and
  tail rows. On the RX 9070 XT it took 0.104 ms for one row at 45K keys, 0.168 ms at 100K keys and 0.083 ms for 64
  rows at 18K keys; the selection is a three-pass radix cut and a bitonic sort of the chosen pools (was an
  O(n_top^2) rank loop).
- End-to-end prompt A/B on the RX 9070 XT 16 GB, Ryzen 9 9950X3D and 60 GiB RAM with the 53.4 GB `MXFP4_MOE`
  file in the container's production configuration (`--kv q8_0`, MTP `--window 1`, `--prompt-batch 2048`,
  `STRATA_NEMO_ROUTE_GPU=1`, host expert cache `auto`, exclusive card), two unique-prefix prompts per size, median
  token/s from the engine's prompt line:

  | Prompt tokens read | WMMA off | WMMA on | Speedup |
  | ---: | ---: | ---: | ---: |
  | 2,053 | 1,088.6 | 1,124.3 | 1.03x |
  | 4,102 | 1,133.1 | 1,200.2 | 1.06x |
  | 12,294 | 1,255.8 | 1,362.0 | 1.08x |
  | 24,584 | 1,213.2 | 1,313.8 | 1.08x |

  Answers match between the two paths: a 42-token `2 + 2` prompt returned `4` with identical reasoning, and 3,040-
  and 12,044-token marker prompts returned the same final marker text with different reasoning text (not bit-
  identical; the kernel reorders FP32 sums). Each path was deterministic when the same request was repeated.
- `--kv q8_0` (K/V as Q8_0, indexer keys fp16) on the RX 9070 XT 16 GB and the 53.4 GB `MXFP4_MOE` file, all
  experts on CPU so the split could not change the answer: the first generated token's distribution matched fp16
  closely (top-1 **0.999799** against **0.999789**, the same top-4 tokens), and a 64-token greedy answer matched the
  fp16 one for its first 24 tokens before drifting, which is the expected loss of a quantized cache. q8 runs are
  deterministic, and the split-K and plain attention kernels agree bit for bit. With MTP drafting the answer is not
  bit-identical to no-draft under q8 (it is under fp16), as described above.
- Final configuration on the RX 9070 XT 16 GB / Ryzen 9 9950X3D / 60 GiB RAM with the 53.4 GB `MXFP4_MOE` file
  (`--kv q8_0`, `--prompt-batch 2048`, `--threads 16`, `--pin-workers auto`, host expert cache `auto` with
  `STRATA_NEMO_HOST_CACHE_SWAPS=1`, `STRATA_NEMO_ROUTE_GPU=1`, `STRATA_NEMO_ATTN_WMMA=1`,
  `STRATA_NEMO_IDX_WMMA=1`, `STRATA_NEMO_SCORE_ROWS=64`, `STRATA_NEMO_ROUTE_CHUNK=2048`, single request):
  - 15,315-token prompt read in 9.11 s (**1,679.6 tokens/s**); a second 18,375-token request reused 14,336 tokens
    and read 4,039 in 2.61 s (**1,547.5 tokens/s**). Earlier runs of the same prompt varied about 1,670-1,880 tokens/s
    with host load.
  - 61,415-token prompt read in 31.68 s (**1,938.7 tokens/s**); a 69,735-token continuation reused 59,392 tokens and
    read 10,343 in 6.69 s (**1,547.2 tokens/s**).
  - Decode of 200 tokens from a 38-token prompt: **62.3 tokens/s** on the first request after load, **71.4-71.7
    tokens/s** on the next two as expert swaps filled VRAM (the routed-expert VRAM share rose toward 100%); the
    same measurement before the indexer, selection and swap changes was **51-52 tokens/s**. A 45,915-token-context
    request decoded 60 tokens at **51.7 tokens/s** (including the swap warm-up; median 52.7 tokens/s over the run).
  - The host expert cache locked 37.5 GiB (12,053 cold experts) and 7.1 GiB (2,283 VRAM experts' source pages) in
    RAM; load took 15.7 s (most of it reading and locking the model).
- MTP drafting on the RX 9070 XT 16 GB with Unsloth's `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` as
  `--draft-model`: a 64-token greedy answer was token-identical to the same answer without the draft block at
  `--window 4` (19 of 39 guesses accepted, so windows with partial acceptance replayed) and with `--draft-vocab 8`
  (0 of 34 guesses accepted, so every window restored its snapshot). Experts were all on the CPU in both runs so the
  expert split could not change the answer. Decode speed of a 128-token answer at 4K context, same split rules,
  `--expert-swaps 0`: **55.4 tokens/s** without drafting, **54.3** at `--window 2` (21 of 23 guesses right) and
  **48.9** at `--window 4` (33 of 38).
- Vision preprocessing matches llama.cpp's mtmd bit for bit on `tiny_64x48.png` (112x84, 4x3 merged), `odd_333x333.png`
  (336x336, 12x12) and `shapes.png` (644x392, 23x14). The CPU tower's SVE1 output against mtmd's own encoding on the
  CPU: `tiny_64x48.png` (14 rows) global cosine 0.999980, smallest token cosine 0.999900; `odd_333x333.png` (155 rows)
  global cosine 0.997906, mean token cosine 0.997857. Most of the gap is the vision model's sensitivity to BF16
  rounding: llama.cpp computes each matrix product with BF16 activation rounding while this CPU tower uses F32
  activations by default (opt-in `STRATA_VIT_REF_ROUND=1` performs BF16 rounding; with it the global cosine is
  0.998247, token minimum 0.917030).
- An OpenAI chat request with `shapes.png` (640x400) to the live server on the RX 9070 XT with the CPU vision reader
  answered: "A red circle, blue square, and green triangle appear above the black text “STRATA 42” on a white
  background." (314 prompt tokens including the picture rows and `[IMG_END]`). Text requests continue to work after
  the picture.
- Pixtral on the GPU (`vit_gpu.cu`, HIP, RX 9070 XT 16 GB, `gfx1201`, 300-token limit): encoding `shapes.png` (285
  rows) took **60 ms** against 2,282 ms on the CPU tower, and `code4217.png` (287 rows) 65 ms against 2,300 ms;
  outputs had the same shape and token count, global cosine **0.999958** / **0.999963** against the CPU rows, largest
  absolute difference 0.023 / 0.025. The reader loaded in 7.0 s and warmed up at 305 tokens in 0.6 s using 3,311 MiB
  of GPU memory. Through the live server with an elastic `vision` section (`elastic_mib` 4500, shrinking the expert
  cache while the encoder ran), the first `shapes.png` request took 10.8 s including the 8.2 s encoder start and
  answered correctly; a following warm request with `code4217.png` took **1.93 s** (including 299 prompt tokens and
  64 decoded tokens) with 559.8 prompt tokens/s. The CPU reader took 2.28 s for the same encode.
- Server tests cover the template (including the `[IMG]` marker), the parser, the picture-row expansion with
  `[IMG_END]`, and the `tekken-num3` digit groups.
