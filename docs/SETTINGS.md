# Engine settings

<!-- Generated from terminal/data/settings-register.json by tools/settings_register.py --docs. Do not edit by hand; change the register. -->

The engine reads its settings from environment variables whose names start with `STRATA_`. Setup and the engine choose what
your hardware needs, so most people never set one. This page lists the ones meant for people: switches that are off until you
turn them on, and switches that take a newer default back to the earlier behaviour. The other settings are for measuring and
debugging and are kept in `terminal/data/settings-register.json`.

A number or a word is set like any environment variable, for example `STRATA_KVA=1`, or in the `"env"` of the model's run config
(`terminal/strata-<model>.json`), which the server passes to the engine. The Strata project's Terminal writes it there with
`strata launch --set NAME=value`.

## Switches you can turn on (586)

Off unless you set them. The last column says where each one is described.

| Setting | Value | Applies to | Described in |
|---|---|---|---|
| `STRATA_ADAPT_FETCH_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ADAPT_OVERLAP` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_AMD_COMMUNITY_TUNING` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [qwen4.md](models/qwen4.md) |
| `STRATA_ARENA_FALLBACK_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_MMAP` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-03-community-2x-mi50/README.md) |
| `STRATA_ARENA_PIN_GIB` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_RAM_WAIT_S` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_MULTI` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_ROWS_SM70` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_ATTN_PRE75` | on / off | NVIDIA and AMD, Intel Arc | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-04-rdna2-pre75-attention/README.md) |
| `STRATA_ATTN_PRE75_SLOTS` | number | NVIDIA and AMD | - |
| `STRATA_ATTN_RS` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_AUTO_WINDOW` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_AUX_CPUS` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_AUX_STAGER` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_BATCH_DECODE_SHARE` | number | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_MTP` | on / off | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [qwen4.md](models/qwen4.md) |
| `STRATA_BATCH_MTP_ATTN_SLOTS` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_MTP_FUSED` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_MTP_MAX_SEQS` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_BATCH_MTP_MIN_HIT` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_BATCH_QSA_STREAM_OPT` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_SIDE_MIXER` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_YIELD_CHUNKS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_BLOCK_GUESS` | on / off | NVIDIA and AMD | [BACKENDS.md](BACKENDS.md) |
| `STRATA_CACHE_DIR` | on / off | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_CACHE_MESSAGE_BOUNDARY` | number | NVIDIA and AMD, Intel Arc | [MESSAGE_BOUNDARY_CACHE.md](MESSAGE_BOUNDARY_CACHE.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) |
| `STRATA_CKPT_ASYNC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_CKPT_REREAD` | on / off | NVIDIA and AMD, Intel Arc | [KVA.md](KVA.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) |
| `STRATA_CKPT_THREADS` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_CKPT_VRAM_SLOTS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_COALESCE_SHARED_PREFIX` | on / off | NVIDIA and AMD | - |
| `STRATA_COLD_LUT_CACHE` | `auto` / `off` / `PATH` | NVIDIA and AMD, Intel Arc, Mac | [BACKENDS.md](BACKENDS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_COLD_OVERLAP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_COLD_TRACE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_COPY_ENGINE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_COPY_HIP_PRIO` | number | NVIDIA and AMD | - |
| `STRATA_CUDA_BATCH_MTP_K` | text | NVIDIA | - |
| `STRATA_CUDA_BATCH_MTP_MIN_PROB` | text | NVIDIA | - |
| `STRATA_CUDA_BATCH_MTP_WIDE` | on / off | NVIDIA | - |
| `STRATA_CUDA_WIN8G_LOW_RAM` | text | NVIDIA and AMD | - |
| `STRATA_DBG_GDN` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_DECISION_MODE` | on / off | NVIDIA and AMD | - |
| `STRATA_DEFER_INJECT` | on / off | NVIDIA and AMD | - |
| `STRATA_DEFER_RANK` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_DEFER_SCOPE` | on / off | NVIDIA and AMD | - |
| `STRATA_DENSE_F32` | number | NVIDIA | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-12-p40-sm61-kernels/README.md) |
| `STRATA_DENSE_I8_TC` | number | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_MIN_T` | number | NVIDIA and AMD | - |
| `STRATA_DENSE_MMQ` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [prefill-ab.md](bench-results/2026-10-05-community-gfx1151/prefill-ab.md) |
| `STRATA_DEQUANT_SIDE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_DF2_GEMM_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_DFLASH_WMMA` | on / off | AMD, Intel Arc | - |
| `STRATA_DISJOINT_ADAPT` | number | NVIDIA and AMD, Intel Arc | [DISJOINT_EXPERT_CACHE.md](DISJOINT_EXPERT_CACHE.md), [README.md](bench-results/2026-10-09-community-rtx-5080-4060ti-0.1.41/README.md) |
| `STRATA_DMA_BATCH` | number | NVIDIA and AMD | [BATCHED_DMA.md](BATCHED_DMA.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DOWN_WS` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_DRAFT_CACHE_BOOST` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_DS2_SHORTLIST` | on / off | NVIDIA and AMD | [inkling.md](models/inkling.md) |
| `STRATA_DS_CAP` | number | NVIDIA and AMD | - |
| `STRATA_DUMP_FIRST_LOGITS` | on / off | NVIDIA and AMD, Intel Arc | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_DUMP_MOE_INPUT` | text | NVIDIA and AMD | [NVFP4.md](NVFP4.md) |
| `STRATA_EMBED_VRAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_EXCHANGE_ROTATE` | on / off | NVIDIA and AMD, Intel Arc, CPU | [DETAILS.md](DETAILS.md), [EXCHANGE_ROTATION.md](EXCHANGE_ROTATION.md), [README.md](bench-results/2026-10-06-community-2x-rx-7900-gre/README.md) |
| `STRATA_EXPDEC_MINB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_MINBLK` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_RB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPERIMENT_DOWN_MULTIROW` | on / off | NVIDIA and AMD | [M4_QUICK_BENCH.md](M4_QUICK_BENCH.md) |
| `STRATA_EXPERIMENT_IQ3S_ROWS` | on / off | NVIDIA and AMD | - |
| `STRATA_EXPERT_NIBBLE` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_EXPERT_NIBBLE_FMTS` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_RECHECK` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_SKIP` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_V2K` | on / off | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [QWEN36.md](QWEN36.md) |
| `STRATA_EXP_MODE` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-07-v100-decode-kernels/README.md) |
| `STRATA_F16_RANGE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-04-rdna2-fp16-prompt/README.md), [README.md](bench-results/2026-10-09-community-2x-rx-6900xt-0.1.41/README.md) |
| `STRATA_FAST_ATTN` | on / off | NVIDIA and AMD | - |
| `STRATA_FETCH_THREADS` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_FILE_CACHE_OLD_RULE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_FILE_RELEASE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-windows-mapped-release/README.md) |
| `STRATA_FILL_AHEAD` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_FREEZE_EXPERTS` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [BASINKV.md](BASINKV.md), [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md) |
| `STRATA_FS_SLOTS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_GDN_CHUNK` | number | NVIDIA and AMD | [GDN_CONTRACT.md](GDN_CONTRACT.md), [NVIDIA_V100.md](NVIDIA_V100.md), [RESULTS.md](bench-results/2026-10-02-gdn-chunk/RESULTS.md) |
| `STRATA_GDN_PIPELINE` | number | NVIDIA and AMD, Intel Arc | [GDN_CONTRACT.md](GDN_CONTRACT.md) |
| `STRATA_GDN_REC_HEADS` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GFX1030_EXP8` | text | AMD | - |
| `STRATA_GFX11_CHUNK` | on / off | AMD | - |
| `STRATA_GFX11_EXP8` | text | AMD | - |
| `STRATA_GFX11_WMMA_DEFAULTS` | on / off | NVIDIA and AMD | - |
| `STRATA_GFX12_CHUNK` | text | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX12_RING` | on / off | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX906_ATTN_QUERY_SWIZZLE` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-08-gfx906-qsa-query-swizzle/README.md) |
| `STRATA_GFX906_ATTN_REDUCE12` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GPU_ROUTE_TOP` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_GPU_SKIP_MIN` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_GPU_SKIP_WEIGHT` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_GRAPH_PRIO` | number | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_GR_DOWN_TG` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_GR_FUSED` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_Q8_DOWN_MODE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_Q8_UP_COLS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_Q8_UP_MODE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_RDNA` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_SPLIT` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GR_V70` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_HANDOFF_PIPE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_HC_PERSIST` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/README.md), [README.md](bench-results/2026-10-12-hc-persist-gfx1030/README.md) |
| `STRATA_HC_Q8_BF16TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_Q8_TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_REQ8` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HEAD_HOST` | on / off | NVIDIA and AMD | - |
| `STRATA_HIPBLASLT_TUNING` | on / off | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [RADEON_780M.md](RADEON_780M.md) |
| `STRATA_HIPBLASLT_VERBOSE` | text | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [METHOD-AND-DISCLOSURES.md](bench-results/2026-10-03-community-r9700-windows/METHOD-AND-DISCLOSURES.md), [README.md](bench-results/2026-10-03-community-r9700-windows/README.md) |
| `STRATA_HIP_ADAPT_KERNEL_COPY` | on / off | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-07-rdna2-qsa-select-simt/README.md) |
| `STRATA_HIP_DYNAMIC_QUEUES` | on / off | NVIDIA and AMD | - |
| `STRATA_HIP_FAST_DEC` | on / off | NVIDIA and AMD | - |
| `STRATA_HIP_PREFILL_FP32` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-11-15-community-2x-rx5700xt-linux-cyber-tiel-ud-q4-k-xl/README.md), [README.md](bench-results/2026-11-15-community-2x-rx5700xt-linux-cyber-tiel-ud-q4-k-xl/runs/main-kv-whole/README.md) |
| `STRATA_HIP_ROUTER_OLD` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIP_SPLIT_ATTEND` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md), [RADEON_PRO_5500M.md](RADEON_PRO_5500M.md) |
| `STRATA_HIP_UMA_SHARED_EXPERTS` | on / off | NVIDIA and AMD | - |
| `STRATA_HIP_UMA_SHARED_MIB` | number | AMD | - |
| `STRATA_HIP_VALUE_SPLIT` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-24-rx9070-hip-value-split/README.md), [README.md](bench-results/2026-10-27-community-rx5700xt-windows-qwen36-q3/README.md) |
| `STRATA_HIP_WMMA_MIN_Q` | number | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HOST_CORE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_HY4_RAM_GB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_TAIL_SKIP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_VRAM_GB` | number | NVIDIA and AMD | - |
| `STRATA_I8_DBG` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_DEFER` | on / off | NVIDIA and AMD | - |
| `STRATA_I8_GRF` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_MT` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_WG` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_INK_FAST_CTRL` | on / off | NVIDIA and AMD, Intel Arc | - |
| `STRATA_INK_GQA` | number | Mac | - |
| `STRATA_INK_LOOPCD_HIDDEN` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [inkling.md](models/inkling.md) |
| `STRATA_INK_LOOP_BF16` | number | NVIDIA and AMD | - |
| `STRATA_IO_PF_AHEAD` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_IO_PF_GATE_LO` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE_USEFUL` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_STAGE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md) |
| `STRATA_IO_PF_THREADS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PREFETCH` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [RADEON_780M.md](RADEON_780M.md) |
| `STRATA_IO_PREFETCH_DEPTH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_MT1` | on / off | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_WIDE` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IQ512_FUSED_MAX` | number | CPU | - |
| `STRATA_IQ_STAGE_GRID` | on / off | NVIDIA and AMD, Intel Arc | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md), [README.md](bench-results/2026-10-04-community-rx-6800-windows/README.md) |
| `STRATA_IQ_STAGE_TABLES` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_KVA` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [KVA.md](KVA.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_KVA_ANY_MODEL` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE_FP32` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_GDN_NORM` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MIN_PROMPT` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MODE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ONLY` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ORACLE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SKIP` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SUFFIX` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KV_GROW` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_GROW_HOLD` | number | NVIDIA and AMD | - |
| `STRATA_KV_HOST_REGISTER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_INT8` | number | NVIDIA and AMD | [Q8_KV.md](Q8_KV.md), [inkling.md](models/inkling.md) |
| `STRATA_KV_PREFETCH` | number | NVIDIA and AMD, Intel Arc | [KV_PREFETCH.md](KV_PREFETCH.md), [README.md](bench-results/README.md), [README.md](bench-results/2026-10-06-community-rtx4090-opt-ins/README.md) |
| `STRATA_KV_ROT` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_L3_PF` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_L3_PF_TOP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_LEND_MIRROR` | text | Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_LM_HIP` | on / off | AMD | - |
| `STRATA_LOGITS_DUMP` | on / off | NVIDIA and AMD, Intel Arc | [KVA.md](KVA.md) |
| `STRATA_LOGPOS_TOPK` | number | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md), [README.md](bench-results/2026-10-03-v100-prompt-attn/README.md) |
| `STRATA_LOOKUP_MAX_T` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_MAX_VRAM_MIB` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_MEGAKERNEL` | number | NVIDIA and AMD | - |
| `STRATA_MEMORY_LIMIT_MIB` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_METAL_ARENA_GB` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_ATTN128_F16_FAST` | on / off | Mac | - |
| `STRATA_METAL_ATTN128_G3` | on / off | Mac | - |
| `STRATA_METAL_BASINKV_QSA_PREFILL` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_BATCH_KV_GROW` | text | Mac | - |
| `STRATA_METAL_BATCH_MTP_K` | text | Mac | - |
| `STRATA_METAL_BATCH_MTP_MIN_PROB` | text | Mac | - |
| `STRATA_METAL_BELL_CHUNK` | number | Mac | - |
| `STRATA_METAL_BELL_FORCE` | on / off | Mac | [inkling.md](models/inkling.md) |
| `STRATA_METAL_CONTIG` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_DENSE_A10_BF16_ALL` | on / off | Mac | - |
| `STRATA_METAL_DENSE_A10_KQUANT_MIN_ROWS` | number | Mac | - |
| `STRATA_METAL_DENSE_A10_ROW_I8` | on / off | Mac | - |
| `STRATA_METAL_DENSE_I8` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_DENSE_I8_ROW_CHUNK` | on / off | Mac | - |
| `STRATA_METAL_DENSE_I8_WCACHE_MIB` | number | Mac | - |
| `STRATA_METAL_DF2_CAUSAL_TRIM_BLK` | on / off | Mac | - |
| `STRATA_METAL_DF2_COMPACT_HEAD` | on / off | Mac | - |
| `STRATA_METAL_DF2_PLANAR_Q8_K8` | on / off | Mac | - |
| `STRATA_METAL_EXP_CACHE_GB` | number | NVIDIA and AMD | - |
| `STRATA_METAL_FAST_MATH` | text | Mac | - |
| `STRATA_METAL_FLASH_NO_MPP` | on / off | Mac | - |
| `STRATA_METAL_FORCE_M3` | on / off | Mac | - |
| `STRATA_METAL_FP16_SLICE_GEMM` | on / off | Mac | - |
| `STRATA_METAL_GDN_STATE_BF16` | text | Mac | - |
| `STRATA_METAL_GEMM_SMALL_N_SK` | on / off | Mac | - |
| `STRATA_METAL_GPU_EMBED` | on / off | Mac | - |
| `STRATA_METAL_GR_A10` | text | Mac | - |
| `STRATA_METAL_GR_A10_ALLOW_XQ` | text | Mac | - |
| `STRATA_METAL_GR_A10_BF16_UP` | text | Mac | - |
| `STRATA_METAL_GYRO_TILES` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_HEAD_Q6K_N16` | on / off | Mac | - |
| `STRATA_METAL_HK_CLAIM_TX` | on / off | Mac | - |
| `STRATA_METAL_HK_CLAIM_V2` | on / off | Mac | - |
| `STRATA_METAL_HK_MERGE_KEYS` | on / off | Mac | - |
| `STRATA_METAL_HOST_RESERVE_MIB` | number | Mac | - |
| `STRATA_METAL_KEEP_FREE_GB` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KEEP_HOST_WEIGHTS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KPROF` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KV_COW_SFX_GROW` | text | Mac | - |
| `STRATA_METAL_LEAVE_SHARE` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_LIN_MIXED` | on / off | Mac | - |
| `STRATA_METAL_M3_BROAD_OPT` | on / off | Mac | - |
| `STRATA_METAL_M41_FP8` | text | Mac | - |
| `STRATA_METAL_M41_MXFP4` | text | Mac | - |
| `STRATA_METAL_M5_DECODE` | on / off | Mac | - |
| `STRATA_METAL_MAX_WIN_GRAPHS` | number | Mac | - |
| `STRATA_METAL_MM_BACKEND` | on / off | Mac | - |
| `STRATA_METAL_MOE_A10_Q3` | on / off | Mac | - |
| `STRATA_METAL_MOE_DQ_MIN_ROWS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE_I8` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE_I8_MIN_ROWS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE_N16_ADAPTIVE` | on / off | Mac | - |
| `STRATA_METAL_MOE_SLC4_DN_K` | number | Mac | - |
| `STRATA_METAL_MPP_VERIFY` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MTP_CHAIN` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MTP_CHAIN_K` | number | Mac | - |
| `STRATA_METAL_PARALLEL_WAVES` | on / off | Mac | - |
| `STRATA_METAL_POLY_GDN_TB` | number | Mac | - |
| `STRATA_METAL_PREFILL_A10_DENSE` | text | Mac | - |
| `STRATA_METAL_PREFILL_A10_GDN` | text | Mac | - |
| `STRATA_METAL_PREFILL_A10_GR` | text | Mac | - |
| `STRATA_METAL_PREFILL_A10_MOE_Q3` | on / off | Mac | - |
| `STRATA_METAL_PROF` | number | Mac | - |
| `STRATA_METAL_PROF_JSON` | text | Mac | - |
| `STRATA_METAL_PROMPT` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT_CHUNK` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT_EXPERTS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_QSA_A9_COW_FAST` | text | Mac | - |
| `STRATA_METAL_QSA_NVFP4_PFX_F16` | on / off | Mac | - |
| `STRATA_METAL_RELEASE_KV_ON_IDLE` | on / off | Mac | - |
| `STRATA_METAL_ROUTER_A10` | text | Mac | - |
| `STRATA_METAL_SLAB_MIB` | number | Mac | - |
| `STRATA_METAL_SME_LONG` | text | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_STAGERS` | text | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_STAGE_SORT` | text | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_STREAM` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_SWAP_ADAPTIVE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_METAL_TRACE` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_TREE_MAX_N` | number | Mac | - |
| `STRATA_METAL_TREE_VERIFY` | on / off | Mac | - |
| `STRATA_METAL_WHOLE_CHUNK` | number | Mac | - |
| `STRATA_METAL_WIRE_ARENA` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_MIRROR_MIB` | number | Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md), [README.md](bench-results/2026-10-04-community-2x-arc-pro-b60/README.md) |
| `STRATA_MMQ_GROUP_SORT` | text | NVIDIA and AMD | - |
| `STRATA_MMVQ_IL_89` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MMVQ_IL_PF` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_IL_ROWS` | on / off | NVIDIA and AMD | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_WIDE_32` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_MTP_KEEP` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_MTP_Q8_SM60` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MTP_ROOM_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_NATIVE_THINK_BUDGET_TAIL_MAX` | number | NVIDIA and AMD | - |
| `STRATA_NEMO_DEC_GRAPHS` | on / off | NVIDIA and AMD | - |
| `STRATA_NEMO_HOST_CACHE_MB` | on / off | NVIDIA and AMD | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_NEMO_HOST_CACHE_SWAPS` | on / off | NVIDIA and AMD | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_NEMO_IDX_WMMA` | on / off | NVIDIA and AMD | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_NEMO_LANES` | on / off | NVIDIA | - |
| `STRATA_NEON_DOT_ROWS` | text | NVIDIA and AMD | [M4_QUICK_BENCH.md](M4_QUICK_BENCH.md), [MAC.md](MAC.md) |
| `STRATA_NIB_GU_PROTO` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_NO_ARENA_THP` | on / off | NVIDIA and AMD, Intel Arc | [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [README.md](bench-results/2026-10-12-community-gfx1103/README.md) |
| `STRATA_NO_AVXVNNI` | number | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_SPILL` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [GLM.md](GLM.md) |
| `STRATA_NO_TQ_KERNELS` | number | CPU | [GYRO.md](GYRO.md) |
| `STRATA_NUMA_ARENA` | on / off | NVIDIA and AMD, CPU | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_NVFP4_DEC_SM120` | on / off | NVIDIA | - |
| `STRATA_OWNED_PRICE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_ASYNC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_COPY_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_PARK_HOST_MEMCPY` | on / off | NVIDIA and AMD | - |
| `STRATA_PARK_TRACE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_VRAM_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARTIAL_PIN` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PARTIAL_PIN_GIB` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PATTN_SM60` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PA_V2T` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_AUTO_CANON` | on / off | NVIDIA and AMD | - |
| `STRATA_PCIE_FRAC_DEFAULT` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-20-0.2.1-idle-gpu/README.md) |
| `STRATA_PCIE_K_RULE` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_MIN1` | number | NVIDIA and AMD | [README.md](bench-results/2026-10-11-community-rtx3090-5600x-arena-pin-by-need/README.md) |
| `STRATA_PEER_HEAD_SPLIT` | text | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PEER_NO_P2P` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PENALTY_PROMPT` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_BATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_DENSE_FP4` | number | NVIDIA and AMD | - |
| `STRATA_PF_DMA_PAGEABLE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PF_FUSED_F16` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQ2S` | text | NVIDIA and AMD | - |
| `STRATA_PF_FUSED_NATIVE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_NT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_Q2N` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PF_FUSED_SM75` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_WS` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_GROUP_SCRATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_HC_REGION` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_I8` | on / off | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_PF_MXFP8` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MIN_T` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MOE` | number | NVIDIA and AMD | - |
| `STRATA_PF_P1A_FL3` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_P1A_L2` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_P1A_PLAIN` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_PEER_CPU` | number | NVIDIA and AMD | - |
| `STRATA_PF_SWITCH_MIN_T` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md), [README.md](bench-results/2026-10-09-community-4x-rx-7900-xt/README.md) |
| `STRATA_PF_WMMA` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md), [README.md](bench-results/2026-10-07-v100-prompt-experts/README.md) |
| `STRATA_PF_WMMA2` | on / off | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md), [inkling.md](models/inkling.md) |
| `STRATA_PIN_BY_NEED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DOCKER.md](DOCKER.md), [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md) |
| `STRATA_PIN_GUARD` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIN_RESERVE_GIB` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIPED_CONCURRENT` | text | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_CONCURRENT_PRIO` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_DECODE_MAX_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_DECODE_MIN_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_MTP` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PIPED_READ_PIECE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPELINE_AUTO` | text | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PIPELINE_DEBUG` | on / off | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PIPE_ADAPT_EVERY` | text | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PIPE_BYIELD_NODRAIN` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PLE_CACHE_ROWS` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [qwen4.md](models/qwen4.md) |
| `STRATA_PLE_COMPACT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PLE_COPY_STREAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PLE_DIRECT` | text | NVIDIA and AMD, Mac | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [INTEL.md](INTEL.md), [MAC.md](MAC.md) |
| `STRATA_PLE_PROMPT_HOT_MIB` | on / off | NVIDIA and AMD | - |
| `STRATA_PLE_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_POLY_AUTO_PLE_DIRECT` | text | NVIDIA and AMD | - |
| `STRATA_POLY_BATCH_DECODE_CAP_MS` | number | NVIDIA and AMD | - |
| `STRATA_POLY_BATCH_DF2_CONF_CUT` | on / off | Mac | - |
| `STRATA_POLY_BATCH_INTERLEAVE_FAIR` | on / off | NVIDIA and AMD, Intel Arc, Mac | - |
| `STRATA_POLY_BATCH_MINI_TREE_WIDTH` | number | Mac | - |
| `STRATA_POLY_BATCH_MTP_CAP` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_BATCH_PREFILL_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_POLY_BCO_DF2_TAIL` | number | Mac | - |
| `STRATA_POLY_BCO_PREFIX_RESTORE` | on / off | NVIDIA and AMD, Mac | - |
| `STRATA_POLY_BELL_CAP` | number | NVIDIA and AMD | - |
| `STRATA_POLY_BELL_THREAD` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_BG_PREFILL_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_POLY_BUDGET_EMPIRICAL` | text | NVIDIA and AMD | - |
| `STRATA_POLY_BULK_PIN_CAP_MIB` | on / off | NVIDIA | - |
| `STRATA_POLY_CHAIN_THRESH` | number | NVIDIA and AMD | - |
| `STRATA_POLY_COMPACT_IDX_SAVE` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_CONV_DISK_DIR` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [RUN_CONFIG_KEYS.md](RUN_CONFIG_KEYS.md) |
| `STRATA_POLY_CONV_DISK_MIB` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [RUN_CONFIG_KEYS.md](RUN_CONFIG_KEYS.md) |
| `STRATA_POLY_CONV_DISK_MIN_TOKENS` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_CONV_DISK_QUEUE_MIB` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_CONV_PREFAULT_MIB` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_CPU_IQ8_NR` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_CUDA_BATCH_DF2_WIDE` | text | NVIDIA | - |
| `STRATA_POLY_CUDA_BF16_TC_R128` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_FLASH_DEC128_Q8` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_GDN_STATE_BF16` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_GDN_ZERO_COPY_SNAP` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_LOW_CTA_OCC` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_MOE_NVFP4` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_MOE_NVFP4_L2_STREAM` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_MOE_Q3_OPT` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_PREFILL_BF16_ACT` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_PREFILL_FUSE_Q8P` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_Q80_WIDE_TC` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_QSA_TOPK_SPLIT` | on / off | NVIDIA | - |
| `STRATA_POLY_CUDA_STEP_RMAX` | number | NVIDIA | - |
| `STRATA_POLY_CUDA_WIDE_Q6K_R128` | on / off | NVIDIA | - |
| `STRATA_POLY_DCUT_FORCE_MAX` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_DCUT_MIN_SLOPE` | number | NVIDIA and AMD | - |
| `STRATA_POLY_DECODE_SHARE` | number | NVIDIA and AMD | - |
| `STRATA_POLY_DENSE_Q8_REQUANT_MIN_N` | number | NVIDIA and AMD | - |
| `STRATA_POLY_DENSE_TC_KEEP` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_DENSE_TC_MIN_N` | number | NVIDIA and AMD | - |
| `STRATA_POLY_DF2_CONF_CUT` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_DF2_CTX_CUBLAS` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_DF2_HIP_WMMA_MIN_COLS` | number | AMD | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_DMTP_CB_Q4` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_DMTP_CONF_CUT` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_DMTP_DIR` | on / off | NVIDIA and AMD, Mac | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_DMTP_FULL_WINDOW` | on / off | NVIDIA and AMD, Mac | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_DMTP_L4_KV` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_DMTP_VOCAB` | number | NVIDIA and AMD | - |
| `STRATA_POLY_DMTP_WEIGHTS` | on / off | NVIDIA and AMD, Mac | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_DRAW_TEMP` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_EXTRA_VRAM_MIB` | number | NVIDIA and AMD | - |
| `STRATA_POLY_FAIR_NO_PREEMPT_MS` | number | NVIDIA and AMD, Intel Arc, Mac | - |
| `STRATA_POLY_FDEC_SM75` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_GR_DOWN_MMA` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_HC_FP8` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_HIP_NPU` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_HIP_NPU_DIR` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_HIP_NPU_MASK` | number | NVIDIA and AMD | - |
| `STRATA_POLY_HIP_NPU_SYNC` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_HIP_Q8_PLANES` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_HYBRID_DF2` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_INKLING_BELL_MULTI` | on / off | NVIDIA, Mac | [inkling.md](models/inkling.md) |
| `STRATA_POLY_KV_COW_MAX_TAIL` | text | NVIDIA and AMD | - |
| `STRATA_POLY_LAZY_BATCH_KV_COMMIT` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_LEVIATHAN` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_LM_HEAD_SM120` | on / off | NVIDIA and AMD | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_LOOKUP_AIMD` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_MEGA_GRAPH` | on / off | NVIDIA and AMD | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_MIXED_BATCH` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_MTP_DRAW_TEMP` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_MTP_WINDOW` | number | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [MAC.md](MAC.md) |
| `STRATA_POLY_MXFP8_EXPERTS` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_NVFP4_SCATTER_STRIP` | on / off | NVIDIA | - |
| `STRATA_POLY_PASS_GRAPHS` | number | NVIDIA and AMD | - |
| `STRATA_POLY_PHASE_PROF` | on / off | NVIDIA and AMD, Intel Arc, Mac | - |
| `STRATA_POLY_PHASE_PROF_JSON` | text | NVIDIA and AMD, Intel Arc, Mac | - |
| `STRATA_POLY_PIN_WORKERS` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [GLM.md](GLM.md) |
| `STRATA_POLY_PREFILL_DECODE_GAP_MS` | number | NVIDIA and AMD | - |
| `STRATA_POLY_PREFILL_MAX_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_POLY_PREFILL_MIN_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_POLY_PREFILL_SLICE_MS` | number | NVIDIA and AMD | - |
| `STRATA_POLY_PREFILL_UL_MIN_CHUNK` | number | NVIDIA and AMD, Intel Arc, Mac | - |
| `STRATA_POLY_Q8_PREFILL_GRP` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_QWEN4_DF2_GPU_RING` | text | NVIDIA | - |
| `STRATA_POLY_SHARED_HN_SCRATCH` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_SHARED_PREFIX_BIND` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_SME_MIN_ROWS` | text | Mac | - |
| `STRATA_POLY_SME_PREFILL` | text | Mac | [DETAILS.md](DETAILS.md) |
| `STRATA_POLY_SME_SHARE` | text | Mac | [DETAILS.md](DETAILS.md) |
| `STRATA_POLY_SPLIT_BATCH_MTP` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_SPLIT_DFLASH2` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_SPLIT_RO_VERIFY` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_SPLIT_WHOLE_STEP` | on / off | NVIDIA and AMD | - |
| `STRATA_POLY_STAGE_NEXT` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_STAGE_POOL_MIB` | number | NVIDIA and AMD | - |
| `STRATA_POLY_STAGE_RING` | on / off | NVIDIA and AMD, Mac | [DETAILS.md](DETAILS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [MAC.md](MAC.md) |
| `STRATA_POLY_STOCHASTIC_MTP` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_TREE_DECAY` | number | NVIDIA and AMD | - |
| `STRATA_POLY_TREE_TEMP` | number | NVIDIA and AMD | - |
| `STRATA_POLY_TREE_WIDTH` | number | NVIDIA and AMD | - |
| `STRATA_POLY_VMM_BIG_MIB` | text | NVIDIA and AMD | - |
| `STRATA_POLY_WARM_PIN_MIB` | number | NVIDIA | [qwen4.md](models/qwen4.md) |
| `STRATA_POLY_WARM_SWAP_HALF` | number | NVIDIA | [qwen4.md](models/qwen4.md) |
| `STRATA_POLY_WARM_SWAP_TRADES` | number | NVIDIA | [qwen4.md](models/qwen4.md) |
| `STRATA_POLY_WDDM_PREFILL_KICK_MS` | text | NVIDIA | - |
| `STRATA_POLY_WIDE_MMA_FAST_N2` | on / off | NVIDIA | - |
| `STRATA_POOL_CORES` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_POOL_STATIC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_POOL_UNCACHED` | on / off | NVIDIA and AMD | [BACKENDS.md](BACKENDS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_PREFILL_ALWAYS_BORROW` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_AUTO_MAX` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_BORROW` | on / off | NVIDIA, AMD | [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_PREFILL_CPU_SHARE_BATCH` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_CPU_SHARE_MAX` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_NT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_DENSE_I8_TC` | number | NVIDIA and AMD | - |
| `STRATA_PREFILL_EQUAL` | text | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_PREFILL_FIRST` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PREFILL_HELP` | number | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [GYRO.md](GYRO.md), [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_HELP_FRAC` | number | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_HOST_PLAN` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_PREFILL_IQ1S` | on / off | NVIDIA and AMD | [inkling.md](models/inkling.md) |
| `STRATA_PREFILL_ISSUER` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LAYER_MAJOR` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PREFILL_MMQ` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [INTEL.md](INTEL.md), [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_PREFILL_PIPE` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_ROUTED_STREAM` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_ROUTED_STREAM_DEPTH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_STREAM_ALL` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PRIMARY_DEVICE` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PROMPT_ATTN_IMMA` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PROMPT_DIRECT` | on / off | NVIDIA and AMD | [QUANTS.md](QUANTS.md) |
| `STRATA_PW_WITH_BATCH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_Q2_BITPLANE` | on / off | CPU | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-09-community-rtx-5060-ti-e5-2680-v4/README.md) |
| `STRATA_Q36_CKPT_EVERY` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_CKPT_N` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_FIXED_SLOTS` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_MTP_SAMPLED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_FIXED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAPS` | number | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAP_MIB` | number | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAP_QUIET` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_READ_WINDOWS` | number | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_VERIFY` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q6_PLANAR` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_Q8_GATHER_WIDE` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_INPLACE` | on / off | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_INPLACE_MIN_OUT` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_SM60` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_Q8_V70` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_QSA_CLUSTER` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_HIP_FAST` | on / off | AMD | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_QSA_SPLIT_ATTN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_QUANT_IQ4XS_X4_V2` | on / off | NVIDIA and AMD | [TEST_REQUESTS.md](TEST_REQUESTS.md) |
| `STRATA_QWEN4_DRAFT_HEAD2` | on / off | NVIDIA and AMD | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md), [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [README.md](bench-results/2026-12-07-community-qwen4-iq2-s-gfx1102/README.md) |
| `STRATA_QWEN4_DRAFT_HEAD_Q4` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [qwen4.md](models/qwen4.md) |
| `STRATA_QWEN4_DRAFT_VOCAB_FILE` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [qwen4.md](models/qwen4.md) |
| `STRATA_QWEN4_HK_BYPASS` | number | Mac | - |
| `STRATA_QWEN4_HK_PREFILL_ROWS` | number | Mac | - |
| `STRATA_RADIX_PREFIX` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [RUN_CONFIG_KEYS.md](RUN_CONFIG_KEYS.md) |
| `STRATA_RAM_ADAPT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_RAM_KEEP_GIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_RDNA2_SGEMM` | number | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-04-rdna2-fp16-prompt/README.md) |
| `STRATA_RDNA_Q6K` | on / off | NVIDIA and AMD | - |
| `STRATA_RDNA_Q80_WMMA` | on / off | NVIDIA and AMD | - |
| `STRATA_RESIDENT_HEADROOM_GIB` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_ROCBLAS_TUNING` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-05-rdna2-rocblas-table/README.md), [README.md](bench-results/2026-10-06-community-2x-rx-6900xt-0.1.40.1/README.md) |
| `STRATA_ROCBLAS_VERBOSE` | text | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-05-rdna2-rocblas-table/README.md) |
| `STRATA_ROUTE_PER_TOKEN` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ROUTE_PRIOR` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_ROUTE_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_RESIDENT_MTP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_TAIL_RENORM` | text | NVIDIA and AMD | - |
| `STRATA_SCORES_HALVE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SCORES_THREAD_TRACE` | text | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-11-gfx1100-qsa-scores/README.md) |
| `STRATA_SELECT_LONG` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_LONG_AT` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_SIMT` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_TWO_PASS_CHECK` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_TWO_PASS_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SM120_PERF` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_SM121_PERF` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_SM70_TABLE` | number | NVIDIA and AMD | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SM75_PERF` | number | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_SM86_DOWN_WS` | number | NVIDIA and AMD | - |
| `STRATA_SNAP_DTYPE` | on / off | NVIDIA and AMD | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_SPEC_COUPLED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_FIXED` | on / off | NVIDIA and AMD | - |
| `STRATA_SPEC_FIXED_TABLE` | number | NVIDIA and AMD | - |
| `STRATA_SPEC_GUMBEL` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md) |
| `STRATA_SPEC_MIN_TEMP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_PROB` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_SPEC_PROB_GATE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_WATCH` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_SPLIT_HEADROOM` | number | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_SPLIT_HEADROOM_TOL` | number | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_SPLIT_LINK_MIN` | text | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_MTP_BATCH` | text | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_SPLIT_OVERLAP` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-20-0.2.1-idle-gpu/README.md) |
| `STRATA_SPLIT_UNIFORM` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_WAIT_MS` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SSD_GBPS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGER_SLEEP` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md) |
| `STRATA_STAGER_SSD` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGE_PIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STARTUP_PROF` | on / off | NVIDIA and AMD | - |
| `STRATA_STATE_HASH` | on / off | NVIDIA and AMD, Intel Arc | [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_SWAP_HALF` | number | NVIDIA and AMD | - |
| `STRATA_SYCL_BMG_EXPERT_WINDOW` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GEMM_STAGE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_MOE_HALF` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_DEC_TILE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_GDN_CHUNK` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_IDX_XMX` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_PATTN` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_TAIL_RENORM` | on / off | NVIDIA and AMD | [BACKENDS.md](BACKENDS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_TEST_BELL_SLEEP_US` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_TMAC_ISA` | on / off | NVIDIA and AMD | - |
| `STRATA_TMAC_Q2_MODE` | on / off | NVIDIA and AMD | [README.md](bench-results/2026-12-07-community-rtx-5060-laptop-cold-q2-lut/README.md) |
| `STRATA_TOPK_MULTI` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_TOPK_OLD` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_TQ_ISA` | on / off | CPU | [GYRO.md](GYRO.md) |
| `STRATA_TRACE_EVENTS` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [RUN_CONFIG_KEYS.md](RUN_CONFIG_KEYS.md) |
| `STRATA_TRACE_SLOW_STEP_MS` | number | NVIDIA and AMD | - |
| `STRATA_UMA_COHERENT` | number | AMD | - |
| `STRATA_UMA_HEADROOM_GIB` | number | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_UNBUFFERED_LOAD` | on / off | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [README.md](bench-results/2026-10-01-community-rtx-5090-5950x/README.md) |
| `STRATA_VERIFY_ALL_SLOTS` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_VERIFY_DEVICE_HITS` | number | NVIDIA and AMD | - |
| `STRATA_VERIFY_EARLY_PLE_FLAG` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_VERIFY_NO_HOST` | on / off | Intel Arc | [A770_SPEED_SPEC.md](A770_SPEED_SPEC.md), [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_VERIFY_TIMEOUT_S` | number | NVIDIA and AMD | - |
| `STRATA_VHEAD_BITPLANE` | number | NVIDIA and AMD | - |
| `STRATA_VOLTA_FOREVER` | text | NVIDIA and AMD | - |
| `STRATA_VRAM_FREE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_VRAM_PHYSICAL` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_VRAM_POOL_PHYSICAL` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_WATCHDOG_S` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_WDDM_BUDGET` | number | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_WDDM_MARGIN_MIB` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |

## Switches that go back to earlier behaviour (574)

These behaviours are on by default. Setting the switch returns the earlier behaviour; the notes in the register say which
version made it the default.

| Setting | Value | Applies to | Named in the engine since | Described in |
|---|---|---|---|---|
| `STRATA_ADAPT_SIGNAL` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_ATTN_V3` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_GROUPS_AUTO` | number | Intel Arc | v0.2.16 | - |
| `STRATA_BATCH_GROUPS_NV_SERIAL` | text | NVIDIA and AMD | v0.2.16 | [BATCHING.md](BATCHING.md), [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_BATCH_MTP_SERIAL` | on / off | NVIDIA and AMD | v0.2.16 | [BATCHING.md](BATCHING.md) |
| `STRATA_CONVERT_THREADS` | number | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_CPU_IQ3S` | on / off | NVIDIA and AMD | - | - |
| `STRATA_CUDA_AUTOTUNE` | text | NVIDIA and AMD | - | - |
| `STRATA_CUDA_MUSE_BATCH_DF2` | on / off | NVIDIA | - | - |
| `STRATA_CUDA_MUSE_NVFP4_D128` | on / off | NVIDIA | - | - |
| `STRATA_CUDA_MUSE_NVFP4_DENSE` | on / off | NVIDIA | - | - |
| `STRATA_CUDA_MUSE_NVFP4_SM120_PLAN` | on / off | NVIDIA | - | - |
| `STRATA_DCUT` | on / off | NVIDIA and AMD | - | [inkling.md](models/inkling.md) |
| `STRATA_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DEQUANT_WIDE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_DF2_ATTN_TC` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_DF2_CTX_BATCH` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_DS2_QUANT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_DS2_SCREEN` | on / off | NVIDIA and AMD | - | [inkling.md](models/inkling.md) |
| `STRATA_DS_FUSE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_EXPERT_I8` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_FATTN` | number | NVIDIA and AMD | - | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-28-community-rtx4060-laptop-128k/README.md) |
| `STRATA_FDEC` | number | NVIDIA and AMD | - | [AMD_HIP.md](AMD_HIP.md), [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [DETAILS.md](DETAILS.md) |
| `STRATA_FILE_TIER_IDLE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_GDN_MMA` | number | NVIDIA and AMD | - | [BACKENDS.md](BACKENDS.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-24-community-rtx3060-polystrata-poly2-poly3/README.md) |
| `STRATA_GFX1151_CHUNK` | text | AMD | v0.2.16 | [release-notes-0.2.3.md](release-notes-0.2.3.md), [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_GFX1151_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_GFX11_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_GFX12_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX12_EXP8` | text | AMD | v0.2.20 | - |
| `STRATA_GR_V3` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-03-community-rx7900xtx-rocm102-nightly/README.md), [README.md](bench-results/2026-10-04-community-rx7900xtx-hipblaslt-100500/README.md) |
| `STRATA_HC_Q8_ALL_STAGES` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_HIP_EXP8` | text | AMD | v0.2.20 | - |
| `STRATA_HIP_MAPPED_COHERENT` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_HIP_QUEUE_PRIME` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_HIP_UMA_SHARED_COHERENT` | on / off | AMD | - | - |
| `STRATA_I8M_RAW` | on / off | NVIDIA and AMD | - | - |
| `STRATA_I8_SM70` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_IDS_GROUP` | on / off | NVIDIA and AMD, Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_IGPU_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_IGPU_PROMPT_SET` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [RADEON_780M.md](RADEON_780M.md), [release-notes-0.2.1.md](release-notes-0.2.1.md) |
| `STRATA_IL_PAD` | number | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_INK_ATTN_WIN` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_FLASH` | on / off | NVIDIA and AMD, Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_INK_FLASH_TOKENS` | number | NVIDIA and AMD | - | - |
| `STRATA_INK_KERNEL_TABLES` | on / off | NVIDIA | - | [inkling.md](models/inkling.md) |
| `STRATA_INK_MMA75` | on / off | NVIDIA and AMD | - | [inkling.md](models/inkling.md) |
| `STRATA_INK_PROJECT_MIXED` | on / off | NVIDIA | - | - |
| `STRATA_INTEL_GEN` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_IQ3_LANES` | on / off | NVIDIA and AMD | - | - |
| `STRATA_IQ_MT_MIN` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_IQ_SLOT_LANES` | on / off | NVIDIA and AMD | - | - |
| `STRATA_KEEP_MAPPING` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_KV_HOST_DMA` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [README.md](bench-results/2026-12-01-community-rx-7900-xtx-flash-next-ista-mtp/README.md), [README.md](bench-results/2026-12-05-community-rx-7900-xtx-flash-next-coder-uncensored-mtp/README.md) |
| `STRATA_MEM_CREDIT_INACTIVE` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_METAL_A10_SERIAL_FUSE` | text | Mac | - | - |
| `STRATA_METAL_A10_SMALL_N` | on / off | Mac | - | - |
| `STRATA_METAL_AGG_DEFER_GR` | on / off | Mac | - | - |
| `STRATA_METAL_AGG_MPP_TG` | on / off | Mac | - | - |
| `STRATA_METAL_AIMD_UMA` | text | Mac | - | - |
| `STRATA_METAL_ATTN_NVFP4_MPP` | on / off | Mac | - | - |
| `STRATA_METAL_AUTOTUNE` | text | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_BATCH_DF2_MAX_ROWS` | text | Mac | - | - |
| `STRATA_METAL_BATCH_IDX_SEQS` | text | Mac | - | - |
| `STRATA_METAL_BATCH_NVFP4` | on / off | Mac | - | - |
| `STRATA_METAL_BATCH_OVERLAP` | on / off | Mac | - | - |
| `STRATA_METAL_BELL` | on / off | Mac | - | - |
| `STRATA_METAL_BELL_ADAPT` | on / off | Mac | - | - |
| `STRATA_METAL_BELL_CARD_ROWS` | on / off | Mac | - | - |
| `STRATA_METAL_BF16_GEMV_WIDE` | on / off | Mac | - | - |
| `STRATA_METAL_COPY_SEQ_BATCH` | on / off | Mac | - | - |
| `STRATA_METAL_COPY_SEQ_DF2_BATCH` | on / off | Mac | - | - |
| `STRATA_METAL_DEDUP_256` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_DENSE_A10` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_B32` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_B64` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_BF16` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_BF16_K8_R16` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_BF16_K8_R32` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_FAST_MATH` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_NO_SK2` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_PAD_ARRIVE` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_PRO_TAIL` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_Q6K_V2` | number | Mac | - | - |
| `STRATA_METAL_DENSE_A10_SIMT_K8` | text | Mac | - | - |
| `STRATA_METAL_DENSE_A10_TM32_LARGE` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_TN32_HOIST` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_A10_WIDEM` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_GU_SWIGLU` | text | Mac | - | - |
| `STRATA_METAL_DENSE_I8_R256_OPT` | text | Mac | - | - |
| `STRATA_METAL_DENSE_I8_SPLITK_SMALL_N` | text | Mac | - | - |
| `STRATA_METAL_DENSE_I8_WCACHE` | on / off | Mac | - | - |
| `STRATA_METAL_DENSE_I8_XCACHE` | text | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_DF2_A10` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_ATTN_1PASS` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_ATTN_BATCH` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_ATTN_MPP` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_BATCH_A10_MPP` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_BATCH_EARLY_COMMIT` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_CONV_VEC` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_CTX_MPP` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_FUSE_NEXT` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_HEAD_TILE_Q6K_N8` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_LARGE_M` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_LARGE_M_SK` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_MMA` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_Q4_FAST` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_Q8_V2` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_RING_CACHE` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_RING_COW` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_SELECT_FAST` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_TOPK_VEC4` | on / off | Mac | - | - |
| `STRATA_METAL_DISK_KV_DIRECT_MOUNT` | on / off | Mac | - | - |
| `STRATA_METAL_DQ_CACHE` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_DQ_CACHE_I8` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_DQ_STORE_RELEASE` | text | Mac | - | - |
| `STRATA_METAL_END_READ_STAGE_FREE` | text | Mac | - | - |
| `STRATA_METAL_END_READ_SWAP_RECLAIM` | text | Mac | - | - |
| `STRATA_METAL_END_READ_UNCLAMP` | text | Mac | - | - |
| `STRATA_METAL_FAST_CTRL` | on / off | Mac | - | - |
| `STRATA_METAL_FAST_GEMV` | on / off | Mac | - | - |
| `STRATA_METAL_FAST_LOAD` | on / off | Mac | - | - |
| `STRATA_METAL_FLASH256_FAST` | on / off | Mac | - | - |
| `STRATA_METAL_FULL_SNAPS` | on / off | Mac | - | - |
| `STRATA_METAL_FUSED_EPILOGUE` | on / off | Mac | - | - |
| `STRATA_METAL_FUSED_GU_SITU` | on / off | Mac | - | - |
| `STRATA_METAL_FUSED_NORM_Q8` | text | Mac | - | - |
| `STRATA_METAL_FUSED_OUT_HEAD` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_A10` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_A10_NAX_F32` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_A10_PAD_HEAD_DONE` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_A10_SEQS` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_A10_SEQS_ADJOINT` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_A10_TREE_ADJOINT` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_COMMIT_V2` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_MPP` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_RO_SEQS_P8` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_STEP_ADJOINT` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_STRIDED` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_V2_FP16_OUT` | text | Mac | - | - |
| `STRATA_METAL_GDN_WY_BATCH` | text | Mac | - | - |
| `STRATA_METAL_GDN_WY_M3` | on / off | Mac | - | - |
| `STRATA_METAL_GDN_WY_V3` | text | Mac | - | - |
| `STRATA_METAL_GEMM64` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_GEMM_AUTO_TILE` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_GEMM_SPLITK` | on / off | Mac | - | - |
| `STRATA_METAL_GPU_PLE` | on / off | Mac | - | - |
| `STRATA_METAL_GROW_FAST_LOAD` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_B32` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_B32_DEVLO` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_B32_R127` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8` | text | Mac | - | - |
| `STRATA_METAL_GR_A10_PAD_ARRIVE` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_SK2_4SG` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_SK_FUSE` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_V5` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_V5_GZ2` | on / off | Mac | - | - |
| `STRATA_METAL_GR_A10_WIDEM` | on / off | Mac | - | - |
| `STRATA_METAL_GR_FUSED` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_GR_PREFILL_I8` | on / off | Mac | - | - |
| `STRATA_METAL_GR_PREFILL_I8_V2` | on / off | Mac | - | - |
| `STRATA_METAL_GR_V2` | on / off | Mac | - | - |
| `STRATA_METAL_HK_FLAT_PREFILL` | on / off | Mac | - | - |
| `STRATA_METAL_ICB` | on / off | Mac | - | - |
| `STRATA_METAL_IQ3S_K1` | on / off | Mac | - | [M4_QUICK_BENCH.md](M4_QUICK_BENCH.md), [MAC.md](MAC.md) |
| `STRATA_METAL_IQ3_MMA` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_IQ4XS_FAST` | on / off | Mac | - | - |
| `STRATA_METAL_K09` | on / off | Mac | - | - |
| `STRATA_METAL_K1` | text | Mac | - | - |
| `STRATA_METAL_KV_COLD_INTERLEAVE` | text | Mac | - | - |
| `STRATA_METAL_KV_COLD_IO_THREADS` | text | Mac | - | - |
| `STRATA_METAL_KV_COW` | on / off | Mac | - | - |
| `STRATA_METAL_LDB` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_M3_BF16_F16` | on / off | Mac | - | - |
| `STRATA_METAL_M3_OPS_OPT` | text | Mac | - | - |
| `STRATA_METAL_MAX_READ_MIB` | text | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_MMQ_SIZED_ALLOC` | on / off | Mac | - | - |
| `STRATA_METAL_MM_16X32` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE_A10_B64` | on / off | Mac | - | - |
| `STRATA_METAL_MOE_A10_B64_INDIRECT` | on / off | Mac | - | - |
| `STRATA_METAL_MOE_AGG` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE_GU_F16_K256` | on / off | Mac | - | - |
| `STRATA_METAL_MOE_GU_F16_TN16` | on / off | Mac | - | - |
| `STRATA_METAL_MOE_MPP` | text | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE_MPP_COMBINE` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE_MPP_TG` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE_SLC4_ECHUNK` | text | Mac | - | - |
| `STRATA_METAL_MTL4` | on / off | Mac | - | - |
| `STRATA_METAL_MTP_OVERLAP` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_MTP_Q8` | on / off | Mac | v0.2.16 | [MAC.md](MAC.md) |
| `STRATA_METAL_MULR16` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_MUL_AT` | text | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_MUSE_BATCH_DF2` | on / off | Mac | - | - |
| `STRATA_METAL_MUSE_Q4K_W4` | on / off | Mac | - | - |
| `STRATA_METAL_NEMO_DRAFT_SCREEN` | on / off | Mac | - | - |
| `STRATA_METAL_NEMO_MPP_UP` | on / off | Mac | - | - |
| `STRATA_METAL_NEMO_MTP_CHAIN` | on / off | Mac | - | - |
| `STRATA_METAL_NEMO_RO_VERIFY` | on / off | Mac | - | - |
| `STRATA_METAL_NEMO_SPARSE_DOWN` | on / off | Mac | - | - |
| `STRATA_METAL_PACK_HEAD_COW_PAR` | on / off | Mac | - | - |
| `STRATA_METAL_PACK_HEAD_NVFP4` | on / off | Mac | - | - |
| `STRATA_METAL_PARTIAL_AUTO_WINDOW` | text | Mac | - | - |
| `STRATA_METAL_PLANAR_MOE_N16` | on / off | Mac | - | - |
| `STRATA_METAL_PLANAR_Q6K` | on / off | Mac | - | - |
| `STRATA_METAL_PLANAR_Q6K_TM32_FT1` | on / off | Mac | - | - |
| `STRATA_METAL_PLANAR_Q8_K8` | on / off | Mac | - | - |
| `STRATA_METAL_POOL_RESEED_INPLACE` | text | Mac | - | - |
| `STRATA_METAL_PREFILL_A10` | on / off | Mac | - | - |
| `STRATA_METAL_PREFILL_A10_MOE` | on / off | Mac | - | - |
| `STRATA_METAL_PREFILL_FUSE` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_Q4_GR_NO_XN` | text | Mac | - | - |
| `STRATA_METAL_Q568_K1` | on / off | Mac | - | - |
| `STRATA_METAL_Q6N8_WIDE_HEAD` | on / off | Mac | - | - |
| `STRATA_METAL_Q6N8_WIDE_HEAD_R256` | on / off | Mac | - | - |
| `STRATA_METAL_Q8_DECODE_V2` | on / off | Mac | - | - |
| `STRATA_METAL_Q8_KS4` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_QSA_A10_COW` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_A10_FAST` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_A10_FEXP` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_A10_MERGE_V2` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_A10_NVFP4_MPP` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_A10_NVFP4_SEQS` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_A10_Q8_MPP` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_A10_SOLO_COW` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_DECODE_SHARED_PFX` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_DECODE_U16` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_HK_QKV_OVERLAP` | text | Mac | - | - |
| `STRATA_METAL_QSA_IDX_FP16` | text | Mac | - | - |
| `STRATA_METAL_QSA_MERGE_GATE_Q8` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_MPP` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_NVFP4_FAST` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_PREFILL_V3` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_PREFILL_V3_FAST` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_SCORE_M3_U16` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_SCORE_R256` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_SCORE_R256_GROUPED` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_SCORE_SIMT_R` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_SCORE_V3` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_SCORE_V4` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_SEQS_SPLIT_BOOST` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_TOPK_DECODE_PAR` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_TOPK_PART_RELEASE` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_TOPK_SMALL` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_TREE_SHARED_PFX` | on / off | Mac | - | - |
| `STRATA_METAL_QSA_V3_COW` | on / off | Mac | - | - |
| `STRATA_METAL_QUANTIZE_ONCE` | on / off | Mac | - | - |
| `STRATA_METAL_ROUTER_A10_V3` | on / off | Mac | - | - |
| `STRATA_METAL_ROUTER_FLUSH` | on / off | Mac | - | - |
| `STRATA_METAL_ROUTE_DESC_V3` | on / off | Mac | - | - |
| `STRATA_METAL_SCRATCH_SHRINK` | on / off | Mac | - | - |
| `STRATA_METAL_SCRATCH_SIZED_REGROW` | on / off | Mac | - | - |
| `STRATA_METAL_SERVE_WARMUP` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_SHORT_READ_NO_STAGE_MAX` | text | Mac | - | - |
| `STRATA_METAL_SKIP_UNUSED_MMQ` | on / off | Mac | - | - |
| `STRATA_METAL_SMALL_N_MMVQ` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_STAGE_FIT` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_METAL_STAGE_RING` | on / off | Mac | - | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [MAC.md](MAC.md) |
| `STRATA_METAL_STEP_BELL` | on / off | Mac | - | - |
| `STRATA_METAL_STEP_PARALLEL_WAVE` | on / off | Mac | - | - |
| `STRATA_METAL_STEP_R256` | on / off | Mac | - | - |
| `STRATA_METAL_STEP_R64` | on / off | Mac | - | - |
| `STRATA_METAL_STREAM_WARMUP_ROUNDS` | text | Mac | - | - |
| `STRATA_METAL_TREE16_ADAPT` | on / off | Mac | - | - |
| `STRATA_METAL_TREE16_OVERLAP` | on / off | Mac | - | - |
| `STRATA_METAL_UMA_PICKS` | on / off | Mac | - | - |
| `STRATA_METAL_WIDEM_VERIFY` | on / off | Mac | - | - |
| `STRATA_METAL_WRAP_PLE` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_ZERO_COPY_RES` | on / off | Mac | - | [MAC.md](MAC.md) |
| `STRATA_MMVQ_A2` | number | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_MMVQ_IL` | on / off | NVIDIA and AMD | v0.2.16 | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-07-v100-decode-kernels/README.md) |
| `STRATA_MMVQ_IL_SM80` | text | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MTP_BATCH_F16` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_MTP_BATCH_RING` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_NAN_GUARD` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_NEMO_ATTN_SPLIT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_NEMO_ATTN_WMMA` | number | NVIDIA and AMD | - | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_NEMO_GDP_F4` | on / off | NVIDIA and AMD | - | - |
| `STRATA_NEMO_IDX4` | on / off | NVIDIA and AMD | - | - |
| `STRATA_NEMO_MIXED` | on / off | NVIDIA and AMD | - | - |
| `STRATA_NEMO_PROMPT_GPU` | on / off | NVIDIA and AMD | - | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_NEMO_ROUTE_GPU` | on / off | NVIDIA and AMD | - | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_NEMO_RO_VERIFY` | on / off | NVIDIA and AMD | - | - |
| `STRATA_NEMO_STREAM` | on / off | NVIDIA and AMD | - | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_NO_DOT_X4` | on / off | CPU | v0.2.20 | - |
| `STRATA_NO_IQ512` | on / off | CPU | v0.2.16 | - |
| `STRATA_NO_KQ512` | on / off | CPU | v0.2.17 | [DETAILS.md](DETAILS.md) |
| `STRATA_NUMA_CARD` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_NUMA_POOL` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NUMA_SPLIT` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NVFP4_LANES` | on / off | NVIDIA and AMD | - | - |
| `STRATA_NV_CHUNK` | on / off | NVIDIA | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQ2X` | text | AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_KQ` | text | NVIDIA and AMD | v0.2.16 | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [QUANTS.md](QUANTS.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_FUSED_Q50` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_SM75_IQ` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_SM75_KQ` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_PLAIN_FLOOR` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_SHARE_OWN` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_SMALL_FUSED` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_STAGED_FO` | on / off | NVIDIA and AMD | v0.2.16 | [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_W16_CACHE_MIB` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_XMX` | text | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_PINNED_UPLOAD` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_PIPELINE_ADAPT_ASYNC` | number | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PLE_AUTO_MMAP` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_PLE_GLOBAL_PREFETCH` | text | NVIDIA and AMD | - | - |
| `STRATA_POLY_ALIGN_CACHE_EVERY` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_ASYNC_RETURN` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_ASYNC_SWAP` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_AUTO_PROFILE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_BATCH_ADAPT_BUDGET` | text | NVIDIA and AMD | - | - |
| `STRATA_POLY_BATCH_BUDGET_WATERFILL` | text | NVIDIA and AMD | - | - |
| `STRATA_POLY_BATCH_DF2` | on / off | NVIDIA and AMD, Mac | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_BATCH_DF2_ADAPT_ND` | text | NVIDIA and AMD | - | - |
| `STRATA_POLY_BATCH_DF2_IN_PREFILL` | text | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_BATCH_DF2_SINGLE_IN_PREFILL` | text | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_BATCH_FIXED_GRAPH` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_BATCH_HK_SEG` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_BATCH_KV_F16` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_BATCH_MINI_TREE` | on / off | Mac | - | - |
| `STRATA_POLY_BATCH_MINI_TREE_M` | number | Mac | - | - |
| `STRATA_POLY_BCO_COLD_PREFIX_SPLIT` | on / off | NVIDIA, AMD, Intel Arc, Mac | - | - |
| `STRATA_POLY_BCO_DF2_TAPS` | on / off | Mac | - | - |
| `STRATA_POLY_BCO_FUSE_FIRST_STEP` | text | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_BCO_MULTI_WAVE` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_BCO_NO_SPLIT_MARK` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_BCO_WARM_RESUME` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_BELL` | on / off | NVIDIA and AMD, Mac | - | [inkling.md](models/inkling.md) |
| `STRATA_POLY_BELL_MULTI` | on / off | NVIDIA and AMD, Mac | - | [inkling.md](models/inkling.md) |
| `STRATA_POLY_BELL_PREARM` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_BELL_RETAIN` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_BELL_SPIN_BACKOFF` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_BULK_PIN_MIRROR` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CHAIN_CASCADE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CPU_IQ3_FAST_VBMI` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CPU_IQ8` | on / off | NVIDIA and AMD | - | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_POLY_CPU_NEMO_X4` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CPU_NVFP4_AVX512` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CPU_SPARSE_DOWN` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CPU_X2` | on / off | NVIDIA and AMD | - | [NEMOCHONK.md](NEMOCHONK.md) |
| `STRATA_POLY_CUDA_AGG_ASYNC_OVERLAP` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_AGG_ASYNC_RETURN` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_AGG_ASYNC_STAGE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_AGG_BCO` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_AGG_DEFER_SAVE` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_AGG_EMBED_BCAST` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_AGG_RING_STAGE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_AGG_WIN_OUTER` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_BF16_TC_DECODE` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_BF16_WIDE_GEMV` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_CANON_WKEY` | text | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_COPY_SEQ_BATCH` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_DRAFT_GRAPH` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_GDN_RO_WIDE` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_GPU_EMBED` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_GR_PLANES_MMA` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_GR_PREFILL_OPT` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_INDIRECT_GRAPH` | text | NVIDIA | - | - |
| `STRATA_POLY_CUDA_KV_COW` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_MOE_AGG` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_MOE_HYBRID_TC` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_MOE_IQ3S_TC` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_MOE_KQUANT_TC` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_MOE_TILED` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_CUDA_PINNED_PARK` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_PINNED_PARK_MIB` | number | NVIDIA | - | - |
| `STRATA_POLY_CUDA_STEP_R64` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_UMA_DROP` | on / off | NVIDIA | - | - |
| `STRATA_POLY_CUDA_VMM_INPLACE_RESIZE` | on / off | NVIDIA | - | - |
| `STRATA_POLY_DEFER_GR` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_DEMOTE_RECLAIM` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_DENSE_Q8_REQUANT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_DENSE_TC` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_DF2_BATCH_TC` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_POLY_DF2_CB_Q4` | on / off | NVIDIA and AMD, Intel Arc, Mac | - | - |
| `STRATA_POLY_DF2_CHAIN` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_DF2_EARLY_COMMIT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_DF2_FUSED_TOPK` | on / off | NVIDIA and AMD, Intel Arc | - | - |
| `STRATA_POLY_DF2_HEAD_MMA` | on / off | NVIDIA and AMD, Intel Arc | - | - |
| `STRATA_POLY_DF2_KV_BF16` | on / off | NVIDIA and AMD, Intel Arc | - | - |
| `STRATA_POLY_DF2_KV_FP16` | on / off | Mac | - | - |
| `STRATA_POLY_DF2_PDL` | on / off | NVIDIA and AMD, Intel Arc | - | - |
| `STRATA_POLY_DF2_QUANT` | on / off | NVIDIA and AMD, Intel Arc, Mac | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md), [qwen4.md](models/qwen4.md) |
| `STRATA_POLY_DF2_TAP` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md), [qwen4.md](models/qwen4.md) |
| `STRATA_POLY_DMTP_EARLY_COMMIT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_DMTP_GRAPHS` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_DMTP_PDL` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_DRAFT_GRAPH` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_DRAFT_SCREEN` | on / off | NVIDIA and AMD | - | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_EXPERT_TILES` | on / off | NVIDIA and AMD | - | [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md), [inkling.md](models/inkling.md) |
| `STRATA_POLY_FAST_TOPP` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_FDEC_XOR` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_FLASH128_V2` | text | NVIDIA and AMD | - | - |
| `STRATA_POLY_FULL_GRAPH` | on / off | NVIDIA and AMD, Mac | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_FUSE_LAST_TOKEN` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_GDN_PROMPT` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_GDN_RO_VERIFY` | text | NVIDIA and AMD, Mac | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_GPU_RESIDENT_SLOTS` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_GPU_TOPK` | on / off | NVIDIA | - | - |
| `STRATA_POLY_GRAMMAR` | on / off | NVIDIA and AMD | - | [DETAILS.md](DETAILS.md), [ENGINE_OPTIONS.md](ENGINE_OPTIONS.md) |
| `STRATA_POLY_GR_FAST` | on / off | NVIDIA and AMD, Intel Arc | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_GR_MMA` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_GR_NORM_Q8_FUSED` | on / off | NVIDIA | - | - |
| `STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR` | on / off | NVIDIA | - | - |
| `STRATA_POLY_HC_FP8_GR_OPT` | on / off | NVIDIA | - | - |
| `STRATA_POLY_HC_FP8_UP_TC` | on / off | NVIDIA | - | - |
| `STRATA_POLY_HIP_BF16_WMMA` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_HIP_DENSE_WMMA` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_HIP_F16_WMMA` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_HIP_FUSED_QKV` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_HIP_GDN_1LAUNCH` | on / off | AMD | - | - |
| `STRATA_POLY_HIP_GDN_Z_OVERLAP` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_HIP_GROUPED` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_HIP_HC_FUSED` | on / off | AMD | - | - |
| `STRATA_POLY_HIP_I8_K128` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_HIP_Q6K_HEAD` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_HIP_Q8_GEMV` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_HIP_Q8_WMMA_MIN_ROWS` | number | AMD | - | - |
| `STRATA_POLY_HIP_QSA_MQ` | number | AMD | - | - |
| `STRATA_POLY_HIP_QSA_PACKED` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_HIP_QSA_TILED` | on / off | AMD | - | - |
| `STRATA_POLY_HIP_RES16` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_HIP_SHEXP_OVERLAP` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_HIP_UMA_DROP` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_HOST_RAM_GUARD_OPT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_IDX_POOL_FP16` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_IDX_POOL_FP16_TC` | on / off | NVIDIA | - | - |
| `STRATA_POLY_IN_PASS_MARK` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_LAZY_KV_COMPACT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_LEVIATHAN_DCUT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_METAL_AGG_BCO` | on / off | Mac | - | - |
| `STRATA_POLY_MIRROR_LENT` | on / off | NVIDIA | - | [inkling.md](models/inkling.md) |
| `STRATA_POLY_MOE_FUSED` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_MTP_BF16_TO_Q8` | on / off | NVIDIA and AMD, Intel Arc, Mac | - | - |
| `STRATA_POLY_MTP_CUM` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_MULTI_SEG_ATTN` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_POLY_MUSE_KV_COW` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_NV4_TILE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_NVFP4_DOWN_SCATTER` | on / off | NVIDIA | - | - |
| `STRATA_POLY_NVFP4_FAST` | on / off | NVIDIA | - | - |
| `STRATA_POLY_NVFP4_GPU_GROUP` | on / off | NVIDIA | - | - |
| `STRATA_POLY_NVFP4_PREFILL` | on / off | NVIDIA | - | - |
| `STRATA_POLY_NVFP4_SWIGLU_FUSE` | on / off | NVIDIA | - | - |
| `STRATA_POLY_OMNI_TREE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_PACK_HEAD_BATCH` | text | NVIDIA and AMD, Mac | - | - |
| `STRATA_POLY_PACK_QSA_PAR` | on / off | Mac | - | - |
| `STRATA_POLY_PARTIAL_WRITING_CHUNK` | number | NVIDIA and AMD | - | - |
| `STRATA_POLY_PINNED_ROW_RING` | text | NVIDIA | - | - |
| `STRATA_POLY_PLE_WIN_STRIDE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_POST_CACHE_BUDGET` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_PREFIX_ZERO_COPY` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_Q8P_WIDE_TC` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_Q8_PLANES` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_Q8_TC` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_Q8_TMA_BK64` | on / off | NVIDIA | - | - |
| `STRATA_POLY_Q8_TMA_BK64_NARROW` | on / off | NVIDIA | - | - |
| `STRATA_POLY_QSA_GATHER_EPOCH_REUSE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_QSA_PAIR_NVFP4` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_QSA_PAIR_Q8` | on / off | NVIDIA | - | - |
| `STRATA_POLY_QSA_SHARED_PFX` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_QSA_TOPK_V2` | on / off | NVIDIA | - | - |
| `STRATA_POLY_QSA_UNION` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_RADIX_TAIL_MARK` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_SHEXP_FUSED` | number | NVIDIA and AMD | - | - |
| `STRATA_POLY_SME_FMOPA` | text | Mac | - | - |
| `STRATA_POLY_SPLIT_ELASTIC` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_STAGE_FIT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_STAGE_LEND_DECODE` | on / off | NVIDIA | - | - |
| `STRATA_POLY_STAGE_REST_COALESCE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_STAGE_UNCACHED` | on / off | NVIDIA and AMD | - | [MAC.md](MAC.md) |
| `STRATA_POLY_TREE` | text | NVIDIA and AMD | - | - |
| `STRATA_POLY_TRIM_STACK` | on / off | NVIDIA | - | [REPRODUCE.md](bench-results/2026-12-19-rtx2060-windows/REPRODUCE.md) |
| `STRATA_POLY_VMM_BIG_POOL` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_WARMUP` | on / off | AMD | - | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_POLY_WIDE_FAST_N32` | on / off | NVIDIA | - | - |
| `STRATA_POLY_WIDE_FAST_N64` | on / off | NVIDIA | - | - |
| `STRATA_POLY_WIDE_MMA` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_WIDE_MMA_FAST` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_WIN_DIRECT` | on / off | NVIDIA and AMD | - | - |
| `STRATA_POLY_WIN_READ_CACHED_NORMAL` | on / off | NVIDIA and AMD | - | - |
| `STRATA_PREFILL_CPU_SHARE_AUTO` | text | NVIDIA and AMD | v0.2.17 | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LOAN_WALK` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PREFILL_MXFP4` | on / off | NVIDIA and AMD | - | [inkling.md](models/inkling.md) |
| `STRATA_PREFILL_STREAM_MIN` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md), [README.md](bench-results/2026-10-09-community-strix-halo-laptop-70w/README.md) |
| `STRATA_PREFILL_TAIL_LOAN` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PROMPT_ATTN_ESIMD` | number | Intel Arc | v0.2.16 | - |
| `STRATA_PROMPT_ATTN_OLD` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-03-v100-prompt-attn/README.md) |
| `STRATA_Q2_WARP` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_Q36_CHUNK` | number | NVIDIA and AMD | v0.2.16 | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_KEEP_STAGING` | on / off | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_Q6K_RDNA1` | on / off | AMD | - | [RADEON_PRO_5500M.md](RADEON_PRO_5500M.md) |
| `STRATA_QFUSE_HC_LOCAL` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_QSA_EARLY_EXIT` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_QSA_FUSE_NR` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_QSA_HIP_WMMA` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_QSA_SELECT_V2` | number | NVIDIA and AMD | - | - |
| `STRATA_QSA_TILED` | number | NVIDIA and AMD | - | [qwen4.md](models/qwen4.md) |
| `STRATA_QSA_V3` | number | NVIDIA and AMD | - | - |
| `STRATA_QUANT_NVFP4_X4` | on / off | NVIDIA and AMD | - | [inkling.md](models/inkling.md) |
| `STRATA_QUANT_ROWS4` | on / off | NVIDIA and AMD | - | - |
| `STRATA_QWEN4_BELL` | on / off | NVIDIA and AMD | - | - |
| `STRATA_QWEN4_KERNEL_TABLES` | on / off | NVIDIA | - | [qwen4.md](models/qwen4.md) |
| `STRATA_QWEN4_PLE_AHEAD` | on / off | NVIDIA and AMD | - | [qwen4.md](models/qwen4.md) |
| `STRATA_RDNA_KQ_ALL` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_REMOTE_SPIN` | on / off | NVIDIA, AMD, Intel Arc | v0.2.16 | - |
| `STRATA_RESIDENT_PIN` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_RING_BYTES` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-community-rtx-4080s-iq3s/README.md), [README.md](bench-results/2026-10-04-community-rx-6800-windows/README.md) |
| `STRATA_S2_SWIGLU_Q8` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_SCORES_THREAD` | number | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SELECT_OLD` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_SINGLE_SYNC` | on / off | NVIDIA and AMD | - | [inkling.md](models/inkling.md) |
| `STRATA_SLAB_EXPERTS` | on / off | NVIDIA and AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_SM60_TABLE` | number | NVIDIA and AMD | v0.2.16 | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SM70_PERF` | text | NVIDIA and AMD | v0.2.20 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SPLIT_CHUNK16K` | number | NVIDIA and AMD | v0.2.16 | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_OWN` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-02-community-2x5060ti/README.md), [README.md](bench-results/2026-10-06-community-2x-rx-7900-gre/README.md) |
| `STRATA_SWITCH_POINT` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_SYCL_ATTN_DEC` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_ATTN_FUSED` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_ATTN_MKL` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_BF16_DET` | number | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_BMG_ROUTED_EXPERTS` | on / off | Intel Arc | v0.2.20 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_CARD_ROUTE` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_DENSE_DPAS` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_DF2_ATTN_PAIR` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_EXIT_DRAIN` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GDN_CHUNK` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GDN_PREFILL_REG_QK` | on / off | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GEMV_PICK` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GEMV_ROWSP` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GEMV_SG` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GRAPHS` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GRAPH_FLOOR_MIB` | number | Intel Arc | - | - |
| `STRATA_SYCL_IQ4_LOOKUP` | number | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_IQ4_PAIR_REUSE` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_IQ4_Q8_SPLIT` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_MMQ_DENSE` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_MMQ_F16` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_MMQ_PARTS` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_MMQ_PRE` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_MMQ_SWIGLU` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_MMQ_XMX` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_MMQ_XMX_REG` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_MMVQ_SPLIT` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q2_WORD_EXPAND` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_Q4_ATTN_VAHEAD` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_DEFER_GR` | on / off | NVIDIA and AMD | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_GDN_COLS` | number | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_GDN_RS` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_GR_NO_XN` | on / off | NVIDIA and AMD | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_IDX_BATCH` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4_SPLIT_VIEW` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_QSA_CHUNK_DOWN` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_QSA_VALUE8_K8_VEC` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_QUANTIZE_ONCE` | on / off | NVIDIA and AMD | - | [INTEL.md](INTEL.md) |
| `STRATA_TOPK_SAMPLE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_TOPK_SPLIT` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_STREAM` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_TQ_STAGE` | on / off | NVIDIA and AMD | v0.2.16 | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_UMA` | on / off | Intel Arc | v0.2.20 | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_UMA_PIN_CAP` | on / off | AMD | v0.2.16 | [BATCHING.md](BATCHING.md) |
| `STRATA_UMA_RESERVE_GIB` | on / off | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.2.md](release-notes-0.2.2.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_VMM_READDRESS` | on / off | NVIDIA and AMD | - | - |
| `STRATA_WDDM_OTHERS` | number | AMD | - | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_WDDM_SHARED_GUARD` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_WDDM_SHARED_RESERVE_MIB` | number | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_WIN_DIRECT_UPLOAD` | on / off | AMD | - | [AMD_IGPU_QWEN4_OPTIMIZATION.md](AMD_IGPU_QWEN4_OPTIMIZATION.md) |
| `STRATA_XN_F16` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
