// src/poly/cuda_hw_topo.hpp - CUDA physical topology probe, strict hardware-tier whitelist,
// centralized CudaTierDefaults, lock-free active defaults snapshot, and STRATA_CUDA_AUTOTUNE
// escape hatch. Pure C++17 header with zero CUDA or platform headers.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "cuda_tier_query.hpp"

namespace strata::poly::cuda_detail {

struct CudaHwTopo {
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t host_ram_bytes = 0;
    bool is_windows = false;
    bool is_wddm = false;              // on Windows: cudaDevAttrTCCDriver == 0; on Linux: true under WSL2 (/dev/dxg)
    bool is_integrated = false;        // cudaDevAttrIntegrated / prop.integrated != 0 (Linux unified-memory GPU)
    bool cpu_has_avx512_vnni = false;  // runtime x86 CPUID probe; false on non-x86
    int cuda_runtime_ver = 0;
    int cuda_driver_ver = 0;
    std::string device_name;
};

struct CudaTierContext {
    bool all_cached = false;
    bool split = false;  // true for multi-GPU (--layer-split or --expert-gpu >= 0)
    bool dump = false;
    bool kv_nvfp4 = false;
    bool kv_block_cache = false;
    bool hc_fp8 = false;
    bool ple_direct = false;
    bool is_muse_glimmer = false;
    int batch = 0;
    uint64_t free_vram_bytes = 0;
};

/// True when the engine uses more than one GPU (--layer-split or --expert-gpu >= 0),
/// which is excluded from single-GPU hardware-tier autotune.
inline bool is_cuda_multi_gpu(bool split, int expert_gpu) noexcept {
    return split || expert_gpu >= 0;
}

/// Linux CUDA UMA free-memory floor: on unified memory systems, `cudaMemGetInfo()` reports Linux
/// `MemFree` (excluding reclaimable page cache), which can dip artificially low and trigger spurious
/// multi-resident GPU pool evictions. When `uma_guard_on` is true and `host_avail_b` (`MemAvailable`)
/// is positive, floors `cuda_free_b` at `min(*host_avail_b, cuda_total_b)`.
/// Returns `cuda_free_b` unchanged when `!uma_guard_on` (discrete GPUs, Windows, opt-in OFF).
inline size_t cuda_uma_effective_free_bytes(size_t cuda_free_b, size_t cuda_total_b,
                                            std::optional<uint64_t> host_avail_b,
                                            bool uma_guard_on) noexcept {
    if (!uma_guard_on || !host_avail_b || *host_avail_b == 0) return cuda_free_b;
    const uint64_t capped = std::min<uint64_t>(*host_avail_b, static_cast<uint64_t>(cuda_total_b));
    return std::max<size_t>(cuda_free_b, static_cast<size_t>(capped));
}

/// Minimum post-weight/post-drafter free VRAM required before promoting default `prompt_batch`
/// from 1024 to `tier_pb` ahead of `dense_tc_->reserve()` / `alloc()`:
/// - `tier_pb >= 4096` (sm120-96g-linux & sm121-gb10-128g-uma Muse): 8 GiB headroom floor (unchanged).
/// - `tier_pb > 1024` (e.g. 2048 on sm89-24g-linux-resident Muse): 3 GiB pre-alloc headroom so
///   post-`alloc()` free VRAM stays safely > 2 GiB after `buf_rows_=2048` + SWA ring allocation.
/// - `tier_pb <= 1024`: 0 (no promotion).
inline uint64_t muse_prompt_batch_prealloc_min_free_bytes(int tier_pb) noexcept {
    if (tier_pb >= 4096) return uint64_t(8) << 30;
    if (tier_pb > 1024) return uint64_t(3) << 30;
    return 0;
}

/// Centralized SM-count hardware capability predicates for Muse-Glimmer CUDA dispatch
/// (keeps SM thresholds out of kernel/model translation units).
inline constexpr bool cuda_muse_nvfp4_high_sm_device(int sm_count) noexcept {
    return sm_count >= 120;
}

inline constexpr bool cuda_muse_attn_high_sm_device(int sm_count) noexcept {
    return sm_count >= 48;
}

/// Pure tri-state env parser for STRATA_POLY_CUDA_UMA_DROP:
///   0 = OFF (default: nullptr, empty, "0", "off", "false", "no", or unrecognized/out-of-range)
///   1 = ON  ("1", "on", "true", "yes", ASCII case-insensitive): clamp integrated Linux CUDA UMA free memory
///           to MemAvailable, skip eager full-context KV pre-map under --kv-grow, and drop dense page cache
///           (forcing posix_fadvise when MemAvailable < 16 GiB)
///   2 = FORCE ("2"): same as 1 plus always force posix_fadvise eviction for uploaded tensors / cached experts
inline int parse_cuda_uma_drop_mode(const char* v) noexcept {
    if (!v || !*v) return 0;
    auto eq = [&](const char* lit) noexcept {
        for (size_t i = 0;; ++i) {
            unsigned char a = static_cast<unsigned char>(v[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            if (b == 0) return true;
        }
    };
    if (eq("2")) return 2;
    if (eq("1") || eq("on") || eq("true") || eq("yes")) return 1;
    return 0;
}

/// Pure resolver for whether Linux CUDA UMA free-memory clamping is active:
/// - Explicit env (`env_mode >= 0`): `env_mode != 0` wins (explicit `0` always disables clamping).
/// - Unset env (`env_mode < 0`): active iff `force_when_env_unset || tier_default`.
inline constexpr bool resolve_cuda_uma_clamp_active(int env_mode, bool tier_default,
                                                    bool force_when_env_unset = false) noexcept {
    if (env_mode >= 0) return env_mode != 0;
    return force_when_env_unset || tier_default;
}

/// Process-cached STRATA_POLY_CUDA_UMA_DROP mode (0 = off default, 1 = on, 2 = force drop).
/// Always returns 0 on non-Linux or non-CUDA builds.
int cuda_uma_drop_mode() noexcept;

/// Per-device cached check for integrated unified-memory CUDA GPUs (cudaDevAttrIntegrated != 0).
/// Always returns false on non-Linux or non-CUDA builds, and on discrete NVIDIA GPUs.
bool is_cuda_uma(int dev) noexcept;

/// Clamps `free_b` using Linux `MemAvailable` for the active CUDA device when UMA clamping is active
/// (explicit STRATA_POLY_CUDA_UMA_DROP != 0, or unset with `force_when_env_unset || active_cuda_tier_defaults().cuda_uma_drop`),
/// `is_cuda_uma(cur_dev)` is true, and `--vram-physical` is inactive. Strict no-op otherwise (explicit `0` always wins).
size_t cuda_uma_clamp_free_current_device(size_t free_b, size_t total_b,
                                          bool force_when_env_unset = false) noexcept;

// ---- Strict verified hardware-tier whitelist predicates (zero extrapolation to unmeasured tiers) ----

/// Opt-in Windows 11 8 GiB WDDM Blackwell low-RAM tier (sm_120, 7..10 GiB VRAM, >= 12 GiB host RAM, partial cache).
/// Activated only when `low_ram_opt_in` (STRATA_CUDA_WIN8G_LOW_RAM=1) is explicitly set.
inline bool is_cuda_sm120_8g_wddm_16g_tier(const CudaHwTopo& t, const CudaTierContext& ctx,
                                           bool low_ram_opt_in) noexcept {
    return low_ram_opt_in && t.is_windows && t.is_wddm && !ctx.all_cached && !ctx.split &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(7) << 30) &&
           t.total_vram_bytes <= (uint64_t(10) << 30) &&
           t.host_ram_bytes >= (uint64_t(12) << 30);
}

/// Verified Windows 11 8 GiB WDDM Blackwell tier (sm_120, 7..10 GiB VRAM, >= 28 GiB host RAM, partial cache).
inline bool is_cuda_sm120_8g_wddm_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return t.is_windows && t.is_wddm && !ctx.all_cached && !ctx.split &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(7) << 30) &&
           t.total_vram_bytes <= (uint64_t(10) << 30) &&
           t.host_ram_bytes >= (uint64_t(28) << 30);
}

/// Verified Linux 96 GiB Blackwell tier (sm_120, >= 80 GiB VRAM, all_cached, non-split).
inline bool is_cuda_sm120_96g_linux_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return !t.is_windows && !t.is_wddm && ctx.all_cached && !ctx.split &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(80) << 30);
}

/// Verified Linux 128 GiB DGX Spark GB10 UMA hardware predicate (sm_121, >= 100 GiB UMA VRAM & host RAM, non-Windows/WDDM).
inline bool is_cuda_sm121_gb10_128g_uma_hw(const CudaHwTopo& t) noexcept {
    return !t.is_windows && !t.is_wddm &&
           t.sm_major == 12 && t.sm_minor == 1 &&
           t.total_vram_bytes >= (uint64_t(100) << 30) &&
           t.host_ram_bytes >= (uint64_t(100) << 30);
}

/// Verified Linux 128 GiB NVIDIA GB10 UMA tier (sm_121a, all_cached, non-split).
inline bool is_cuda_sm121_gb10_128g_uma_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return is_cuda_sm121_gb10_128g_uma_hw(t) && ctx.all_cached && !ctx.split;
}

/// Early pre-allocation predicate for verified Linux 128 GiB NVIDIA GB10 UMA hardware
/// (non-split, partial_cache_expected == false).
inline bool is_cuda_sm121_gb10_128g_uma_early(const CudaHwTopo& t, bool split,
                                              bool partial_cache_expected,
                                              bool is_muse_glimmer = false) noexcept {
    (void) is_muse_glimmer;
    return is_cuda_sm121_gb10_128g_uma_hw(t) && !split && !partial_cache_expected;
}

/// Verified Linux 24 GiB Ada Lovelace tier hardware predicate (sm_89, >= 100 SMs, 20..28 GiB VRAM, non-Windows/WDDM).
/// Excludes unmeasured 24 GiB Ada workstation/datacenter cards (e.g. L4=58 SMs, RTX 4500 Ada=60 SMs).
inline bool is_cuda_sm89_24g_linux_hw(const CudaHwTopo& t) noexcept {
    return !t.is_windows && !t.is_wddm &&
           t.sm_major == 8 && t.sm_minor == 9 &&
           t.sm_count >= 100 &&
           t.total_vram_bytes >= (uint64_t(20) << 30) &&
           t.total_vram_bytes <= (uint64_t(28) << 30);
}

/// Verified Linux 24 GiB Ada Lovelace resident tier (sm_89, 20..28 GiB VRAM, all_cached, non-split).
inline bool is_cuda_sm89_24g_linux_resident_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return is_cuda_sm89_24g_linux_hw(t) && ctx.all_cached && !ctx.split;
}

/// Verified Linux 24 GiB Ada Lovelace partial-cache tier (sm_89, 20..28 GiB VRAM, !all_cached, non-split).
inline bool is_cuda_sm89_24g_linux_partial_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return is_cuda_sm89_24g_linux_hw(t) && !ctx.all_cached && !ctx.split;
}

/// Early pre-allocation predicate for verified Linux 24 GiB Ada Lovelace hardware (non-split).
inline bool is_cuda_sm89_24g_linux_early(const CudaHwTopo& t, bool split) noexcept {
    return is_cuda_sm89_24g_linux_hw(t) && !split;
}

/// Verified Windows 11 16 GiB WDDM Ada Lovelace hardware predicate (sm_89, 14..18 GiB VRAM, >= 28 GiB host RAM).
inline bool is_cuda_sm89_16g_wddm_hw(const CudaHwTopo& t) noexcept {
    return t.is_windows && t.is_wddm &&
           t.sm_major == 8 && t.sm_minor == 9 &&
           t.total_vram_bytes >= (uint64_t(14) << 30) &&
           t.total_vram_bytes <= (uint64_t(18) << 30) &&
           t.host_ram_bytes >= (uint64_t(28) << 30);
}

/// Verified Windows 11 16 GiB WDDM Ada Lovelace partial-cache tier (sm_89, 14..18 GiB VRAM, >= 28 GiB RAM,
/// !all_cached, non-split).
inline bool is_cuda_sm89_16g_wddm_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return is_cuda_sm89_16g_wddm_hw(t) && !ctx.all_cached && !ctx.split;
}

/// Early pre-allocation predicate for verified Windows 11 16 GiB WDDM Ada Lovelace partial-cache tier
/// (non-split, partial_cache_expected == true).
inline bool is_cuda_sm89_16g_wddm_early(const CudaHwTopo& t, bool split, bool partial_cache_expected) noexcept {
    return is_cuda_sm89_16g_wddm_hw(t) && !split && partial_cache_expected;
}

/// Verified Windows 11 16 GiB WDDM Ada Lovelace all-resident Muse-Glimmer tier
/// (sm_89, 14..18 GiB VRAM, >= 28 GiB RAM, all_cached, non-split, Muse-Glimmer, !dump).
/// Strictly excludes non-Muse all_cached models (e.g. Inkling-2-Mini, MiniCPM-o) to preserve
/// byte-identical baseline behavior (SM89-16G-WDDM-L05).
inline bool is_cuda_sm89_16g_wddm_muse_resident_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return is_cuda_sm89_16g_wddm_hw(t) && ctx.all_cached && !ctx.split && ctx.is_muse_glimmer && !ctx.dump;
}

/// Early pre-allocation predicate for verified Windows 11 16 GiB WDDM Ada all-resident Muse-Glimmer tier.
inline bool is_cuda_sm89_16g_wddm_muse_resident_early(const CudaHwTopo& t, bool split,
                                                      bool partial_cache_expected,
                                                      bool is_muse_glimmer, bool dump) noexcept {
    return is_cuda_sm89_16g_wddm_hw(t) && !split && !partial_cache_expected && is_muse_glimmer && !dump;
}

/// Early pre-allocation predicate for verified Linux 96 GiB Blackwell hardware (non-split, partial_cache_expected == false).
/// Only early-load fields needed before `fill_expert_cache()` / `alloc()` finalize (`vmm_big_pool`, `mtp_bf16_to_q8`,
/// `cuda_kv_cow`, `gr_norm_q8_fused`, `align_cache_every`, and `default_prompt_batch`) are enabled here so partial-cache
/// models never receive 96G resident-only defaults.
inline bool is_cuda_sm120_96g_linux_early(const CudaHwTopo& t, bool split, bool partial_cache_expected) noexcept {
    return !t.is_windows && !t.is_wddm && !split && !partial_cache_expected &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(80) << 30);
}

/// Early pre-allocation predicate for opt-in Windows 11 8 GiB WDDM Blackwell low-RAM tier.
inline bool is_cuda_sm120_8g_wddm_16g_early(const CudaHwTopo& t, bool split, bool partial_cache_expected,
                                            bool low_ram_opt_in) noexcept {
    return low_ram_opt_in && t.is_windows && t.is_wddm && !split && partial_cache_expected &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(7) << 30) &&
           t.total_vram_bytes <= (uint64_t(10) << 30) &&
           t.host_ram_bytes >= (uint64_t(12) << 30);
}

/// Early pre-allocation predicate for flags needed before all_cached() is finalized
/// (VMM_BIG_POOL, IDX_POOL_FP16, IDX_POOL_FP16_TC, draft_cache_boost, MIRROR=0, READ_AHEAD=0,
/// DEMOTE_RECLAIM, STAGE_LEND_DECODE, PLE_GLOBAL_PREFETCH, DENSE_TC_SKIP_OUTPUT_NOTE,
/// GR_NORM_Q8_FUSED, HC_FP8_GR_OPT).
/// Requires `partial_cache_expected == true` (e.g. device weight bytes > estimated usable VRAM budget)
/// so early partial-cache defaults never leak onto small all_cached models loaded on 8 GiB WDDM GPUs.
inline bool is_cuda_sm120_8g_wddm_early(const CudaHwTopo& t, bool split, bool partial_cache_expected) noexcept {
    return t.is_windows && t.is_wddm && !split && partial_cache_expected &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(7) << 30) &&
           t.total_vram_bytes <= (uint64_t(10) << 30) &&
           t.host_ram_bytes >= (uint64_t(28) << 30);
}

/// Centralized, declarative per-tier defaults for CUDA Bucket A features.
/// All fields default-initialize to the exact pre-Phase-4 origin/main baseline.
/// Note: every `bool` field in this struct must have a matching `FLAG(<field>)` entry in
/// `STRATA_CUDA_TIER_FLAG_SLOTS` below. Append new `bool` fields strictly at the tail of
/// that list — bit indices and multi-word storage grow automatically without manual bit numbering.
struct CudaTierDefaults {
    // Win8G merged Bucket A fields (sm120-8g-wddm-32g)
    int win_mirror_default = -1;       // -1 = legacy default; 0 = disable bounce-only win_direct mirror
    int win_read_ahead_default = -1;   // -1 = legacy Auto; 0 = Off (sm120-8g-wddm, sm89-16g-wddm-32g); 1 = ForceOn
    float draft_cache_boost = 0.0f;    // 0.0f = legacy default (1.0f); 2.0f on sm120-8g-wddm
    bool bell_spin_backoff = false;    // STRATA_POLY_BELL_SPIN_BACKOFF
    bool idx_pool_fp16 = false;        // STRATA_POLY_IDX_POOL_FP16 (always coupled with idx_pool_fp16_tc)
    bool idx_pool_fp16_tc = false;     // STRATA_POLY_IDX_POOL_FP16_TC
    bool demote_reclaim = false;       // STRATA_POLY_DEMOTE_RECLAIM
    bool vmm_big_pool = false;         // STRATA_POLY_VMM_BIG_POOL
    bool stage_rest_coalesce = false;  // STRATA_POLY_STAGE_REST_COALESCE
    bool nvfp4_swiglu_fuse = false;    // STRATA_POLY_NVFP4_SWIGLU_FUSE
    bool ple_global_prefetch = false;  // STRATA_PLE_GLOBAL_PREFETCH (only active when ctx.ple_direct)
    bool qsa_pair_nvfp4 = false;       // STRATA_POLY_QSA_PAIR_NVFP4
    bool qsa_pair_q8 = false;          // STRATA_POLY_QSA_PAIR_Q8
    bool stage_lend_decode = false;    // STRATA_POLY_STAGE_LEND_DECODE
    bool q8_tma_bk64 = false;          // STRATA_POLY_Q8_TMA_BK64
    bool nvfp4_fast = true;            // STRATA_POLY_NVFP4_FAST (pre-Phase-4 baseline is ON on origin/main)
    bool fast_topp = false;            // STRATA_POLY_FAST_TOPP

    // 96G Linux & cross-tier Bucket A fields
    int pinned_row_ring_mib = 0;       // STRATA_POLY_PINNED_ROW_RING (64 on sm120-96g-linux)
    bool cuda_gr_planes_mma = false;   // STRATA_POLY_CUDA_GR_PLANES_MMA
    bool q8p_wide_tc = false;          // STRATA_POLY_Q8P_WIDE_TC
    bool cuda_bf16_wide_gemv = false;  // STRATA_POLY_CUDA_BF16_WIDE_GEMV
    bool cuda_moe_tiled = false;       // STRATA_POLY_CUDA_MOE_TILED
    bool cuda_indirect_graph = false;  // STRATA_POLY_CUDA_INDIRECT_GRAPH

    // Phase 4b/4c graduated Bucket A boolean fields (bits 19..44)
    bool lazy_kv_compact = false;           // STRATA_POLY_LAZY_KV_COMPACT
    bool cuda_canon_wkey = false;           // STRATA_POLY_CUDA_CANON_WKEY
    bool wide_fast_n32 = false;             // STRATA_POLY_WIDE_FAST_N32
    bool gpu_topk = false;                  // STRATA_POLY_GPU_TOPK
    bool bco_warm_resume = false;           // STRATA_POLY_BCO_WARM_RESUME
    bool cuda_draft_graph = false;          // STRATA_POLY_CUDA_DRAFT_GRAPH
    bool cuda_step_r64 = false;             // STRATA_POLY_CUDA_STEP_R64
    bool cuda_gpu_embed = false;            // STRATA_POLY_CUDA_GPU_EMBED
    bool cuda_bf16_tc_decode = false;       // STRATA_POLY_CUDA_BF16_TC_DECODE
    bool cuda_moe_agg = false;              // STRATA_POLY_CUDA_MOE_AGG
    bool cuda_agg_embed_bcast = false;      // STRATA_POLY_CUDA_AGG_EMBED_BCAST
    bool cuda_agg_async_return = false;     // STRATA_POLY_CUDA_AGG_ASYNC_RETURN
    bool cuda_agg_defer_save = false;       // STRATA_POLY_CUDA_AGG_DEFER_SAVE
    bool nvfp4_down_scatter = false;        // STRATA_POLY_NVFP4_DOWN_SCATTER
    bool bulk_pin_mirror = false;           // STRATA_POLY_BULK_PIN_MIRROR
    bool bell_prearm = false;               // STRATA_POLY_BELL_PREARM
    bool draft_graph = false;               // STRATA_POLY_DRAFT_GRAPH
    bool dense_q8_requant = false;          // STRATA_POLY_DENSE_Q8_REQUANT
    bool cuda_gr_prefill_opt = false;       // STRATA_POLY_CUDA_GR_PREFILL_OPT
    bool cpu_nvfp4_avx512 = false;          // STRATA_POLY_CPU_NVFP4_AVX512
    bool host_ram_guard_opt = false;        // STRATA_POLY_HOST_RAM_GUARD_OPT
    bool dense_tc_skip_output_note = false; // STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE
    bool gr_q8_down_inject_pair = false;    // STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR
    bool gr_norm_q8_fused = false;          // STRATA_POLY_GR_NORM_Q8_FUSED
    bool hc_fp8_gr_opt = false;             // STRATA_POLY_HC_FP8_GR_OPT
    bool hc_fp8_up_tc = false;              // STRATA_POLY_HC_FP8_UP_TC

    // Phase 4d graduated sm120-96g-linux Bucket A boolean fields (bits 45..51)
    bool cuda_kv_cow = false;               // STRATA_POLY_CUDA_KV_COW
    bool cuda_copy_seq_batch = false;       // STRATA_POLY_CUDA_COPY_SEQ_BATCH
    bool mtp_bf16_to_q8 = false;            // STRATA_POLY_MTP_BF16_TO_Q8
    bool cuda_moe_hybrid_tc = false;        // STRATA_POLY_CUDA_MOE_HYBRID_TC
    bool coalesce_warm_unread = false;      // STRATA_COALESCE_WARM_UNREAD
    bool cuda_fuse_sh_gate_wide = false;    // STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE
    bool wide_fast_n64 = false;             // STRATA_POLY_WIDE_FAST_N64
    bool cuda_moe_iq3s_tc = false;          // STRATA_POLY_CUDA_MOE_IQ3S_TC

    // Graduated sm120-96g-linux lossless Bucket A boolean fields (bits 54..57)
    bool cuda_qsa_topk_v2 = false;          // STRATA_POLY_QSA_TOPK_V2
    bool cuda_qsa_shared_pfx = false;       // STRATA_POLY_QSA_SHARED_PFX
    bool cuda_draft_rows_graph = false;     // STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH
    bool bco_cold_prefix_split = false;     // STRATA_POLY_BCO_COLD_PREFIX_SPLIT

    // Graduated sm120-8g-wddm-32g lossless Bucket A boolean fields (bits 58..60)
    bool cpu_iq3_fast_vbmi = false;         // STRATA_POLY_CPU_IQ3_FAST_VBMI
    bool cuda_agg_async_stage = false;      // STRATA_POLY_CUDA_AGG_ASYNC_STAGE
    bool qsa_gather_epoch_reuse = false;    // STRATA_POLY_QSA_GATHER_EPOCH_REUSE

    // Graduated sm89-24g-linux-resident lossless Bucket A boolean fields (bit 61)
    bool cuda_pinned_park = false;          // STRATA_POLY_CUDA_PINNED_PARK

    // Opt-in sm120-8g-wddm-16g low-RAM Bucket A boolean fields (bit 62)
    bool win_low_ram_policy = false;        // Active sm120-8g-wddm-16g low-RAM reclaim/budget policy

    // Graduated sm120-96g-linux prefill Bucket A boolean fields (bit 63, flags_hi bit 0 / logical bit 64)
    bool align_cache_every = false;         // STRATA_POLY_ALIGN_CACHE_EVERY (bit 63)
    bool nvfp4_gpu_group = false;           // STRATA_POLY_NVFP4_GPU_GROUP (flags_hi bit 0 / logical bit 64)

    // Graduated sm120-8g-wddm-32g K-quant MoE prefill + Cold-R1 + VMM in-place resize Bucket A boolean fields (flags_hi bits 1..4 / logical bits 65..68)
    bool cuda_moe_kquant_tc = false;        // STRATA_POLY_CUDA_MOE_KQUANT_TC (flags_hi bit 1 / logical bit 65)
    bool win_read_cached_normal = false;    // STRATA_POLY_WIN_READ_CACHED_NORMAL (flags_hi bit 2 / logical bit 66)
    bool cuda_agg_async_overlap = false;    // STRATA_POLY_CUDA_AGG_ASYNC_OVERLAP (flags_hi bit 3 / logical bit 67)
    bool cuda_vmm_inplace_resize = false;   // STRATA_POLY_CUDA_VMM_INPLACE_RESIZE (flags_hi bit 4 / logical bit 68)

    // Graduated sm120-96g-linux Blackwell decode Bucket A boolean fields (flags_hi bits 5..6 / logical bits 69..70)
    bool cuda_moe_nvfp4_fused_aux = false;  // STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX (flags_hi bit 5 / logical bit 69)
    bool solo_leviathan_dcut = false;       // STRATA_POLY_LEVIATHAN_DCUT (flags_hi bit 6 / logical bit 70)

    // Graduated sm120-8g-wddm-32g BCO C=2 multi-wave + token-aggregated BCO Bucket A boolean fields (flags_hi bits 7..8 / logical bits 71..72)
    bool cuda_agg_bco = false;              // STRATA_POLY_CUDA_AGG_BCO (flags_hi bit 7 / logical bit 71)
    bool bco_multi_wave = false;            // STRATA_POLY_BCO_MULTI_WAVE (flags_hi bit 8 / logical bit 72)

    // Graduated sm120-8g-wddm-32g partial-cache decode & hot-pin swap Bucket A boolean fields (flags_hi bits 9..10 / logical bits 73..74)
    bool bulk_pin_hot_rank = false;         // Hot-ranked bulk_pin_mirror cold-expert selection (flags_hi bit 9 / logical bit 73)
    bool direct_bulk_swap = false;          // Direct bulk_pin_ H2D swap enqueue + draft-window budget + decay-before-add (flags_hi bit 10 / logical bit 74)

    // Graduated sm120-96g-linux solo decode & side-stream overlap Bucket A boolean fields (flags_hi bits 11..13 / logical bits 75..77)
    bool cuda_window_full_graph = false;    // Single-graph CUDA window(t) + warmed inline PLE (flags_hi bit 11 / logical bit 75)
    bool cuda_shexp_side_overlap = false;   // High-priority side_st_ moe_shared // moe_card overlap (flags_hi bit 12 / logical bit 76)
    bool cuda_gdn_mid_chain = false;        // Persistent 1-kernel GDN mid-chain (flags_hi bit 13 / logical bit 77)

    // Graduated sm120-96g-linux Blackwell Solo Prefill Rocket Bucket A boolean fields (flags_hi bits 14..18 / logical bits 78..82)
    bool prefill_q8_fuse = false;           // STRATA_POLY_CUDA_PREFILL_FUSE_Q8P (flags_hi bit 14 / logical bit 78)
    bool prefill_bf16_act = false;          // STRATA_POLY_CUDA_PREFILL_BF16_ACT (flags_hi bit 15 / logical bit 79)
    bool nvfp4_scatter_strip = false;       // STRATA_POLY_NVFP4_SCATTER_STRIP (flags_hi bit 16 / logical bit 80)
    bool nvfp4_x2_sm120 = false;            // SM120 128x128 planar x2 MoE prefill (flags_hi bit 17 / logical bit 81)
    bool q8_ws_tma_bk128 = false;           // SM120 WS-TMA BK=128 Dense INT8 prefill (flags_hi bit 18 / logical bit 82)

    // Muse-Glimmer-1.5-30B verified CUDA Bucket A boolean fields (flags_hi bits 19..39 / logical bits 83..103)
    bool muse_kv_cow = false;               // Muse 2-seg KV CoW (flags_hi bit 19)
    bool muse_cascade_attn = false;         // Muse Cascade attention (flags_hi bit 20)
    bool muse_pack_prefill = false;         // Muse packed prefill (flags_hi bit 21)
    bool muse_wide_fast = false;            // Muse dense/splitk2/run_many/fuse_norm via wide_mmvq::fast_wide_explicit_enabled() (flags_hi bit 22)
    bool fast_head_norm_rope = false;       // Fast constant-table head_norm_rope (flags_hi bit 23)
    bool df2_b16_fast = false;              // DFlash2 B=16 fast path (flags_hi bit 24)
    bool draft_screen = false;              // STRATA_POLY_DRAFT_SCREEN tier default (flags_hi bit 25)
    bool df2_gpu_embed = false;             // DFlash2 GPU embedding gather (flags_hi bit 26)
    bool muse_nvfp4_d128 = false;           // Muse SM80+ NVFP4-G16 D=128 attention (flags_hi bit 27)
    bool nvfp4_keep_scratch = false;        // Keep NVFP4 prefill scratch resident when > 4 GiB free (flags_hi bit 28)
    bool muse_df2_gpu_ring = false;         // Keep DFlash2 tap ring on GPU when > 4 GiB free (flags_hi bit 29)
    bool df2_ctx_cublas = false;            // STRATA_POLY_DF2_CTX_CUBLAS tier default (flags_hi bit 30)
    bool muse_dcut_low_slope = false;       // MuseGlimmer::default_dcut_min_slope() low slope on sm120-96g (flags_hi bit 31)
    bool muse_q8_decode_v2 = false;         // Muse Q8_0 decode v2 attention (flags_hi bit 32)
    bool nvfp4_no_streamk = false;          // Disable NVFP4 Stream-K on sm121-gb10 (flags_hi bit 33)
    bool wide_fast_n64_gt32 = false;        // 1-pass 64-col K-quant MMA strictly for ncols > 32 on sm121-gb10 (flags_hi bit 34)
    bool cuda_uma_drop = false;             // STRATA_POLY_CUDA_UMA_DROP tier default on sm121-gb10 (flags_hi bit 35)
    bool dense_solo_full_piece = false;     // Solo pure-dense --batch full max_rows prefill piece (flags_hi bit 36)
    bool cuda_muse_batch_df2 = false;       // CUDA batched block_size=16 DFlash2 (flags_hi bit 37)
    bool muse_nvfp4_dense = false;          // Native persistent NVFP4 dense target + wide NVFP4 DFlash2 (flags_hi bit 38)
    bool cuda_muse_batch_df2_nvfp4_only = false;  // Gate tier-default cuda_muse_batch_df2 on nvfp4_dense_on_ (sm120-96g protects Q4_K) (flags_hi bit 39)

    // Graduated sm120-96g-linux C=64 batched decode Bucket A boolean fields (flags_hi bits 40..45 / logical bits 104..109)
    bool cuda_bf16_tc_r128 = false;         // STRATA_POLY_CUDA_BF16_TC_R128 (flags_hi bit 40)
    bool shared_hn_scratch = false;         // STRATA_POLY_SHARED_HN_SCRATCH (flags_hi bit 41)
    bool cuda_q80_wide_tc = false;          // STRATA_POLY_CUDA_Q80_WIDE_TC (flags_hi bit 42)
    bool cuda_gdn_ro_wide = false;          // STRATA_POLY_CUDA_GDN_RO_WIDE (flags_hi bit 43)
    bool cuda_draft_chain_graph = false;    // STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH (flags_hi bit 44)
    bool cuda_batch_mtp_wide = false;       // STRATA_CUDA_BATCH_MTP_WIDE (flags_hi bit 45)

    // Graduated sm89-24g-linux-partial boolean fields (flags_hi bits 46..47 / logical bits 110..111)
    bool batch_partial_gdn_ro = false;      // Restore 29.6 MiB GDN read-only verify under --batch > 0 on partial cache (sm89-24g-linux-partial & sm89-16g-wddm-32g; flags_hi bit 46)
    bool bulk_pin_cuda_agg_loan = false;    // Include cuda_agg_take() temporary VRAM loan in bulk_pin_mirror lent budget (flags_hi bit 47)

    // NVIDIA GB10 / sm_121a kernel & batch-MTP tier hooks (flags_hi bits 48..52, 54 / logical bits 112..116, 118;
    // graduated on sm121-gb10-128g-uma Qwen4, default OFF on all other tiers)
    bool cuda_cpasync_ca = false;           // cp.async.ca + 2-barrier Q8_0/q8_planes (STRATA_POLY_Q8P_WIDE_TC=ca) (flags_hi bit 48)
    bool wide_q6k_cpasync = false;          // 3-stage 224B cp.async.ca Q6_K MMA (STRATA_POLY_WIDE_MMA_FAST=ca) (flags_hi bit 49)
    bool cuda_moe_kquant_nt512 = false;     // K-quant/Q8_0 NT=512 MoE dispatch (STRATA_POLY_CUDA_MOE_TILED=nt512) (flags_hi bit 50)
    bool cuda_bmtp_r64 = false;             // 1-step Batch-MTP R64 row cap (STRATA_POLY_CUDA_STEP_R64=bmtp) (flags_hi bit 51)
    bool cuda_bmtp_gdn_ro = false;          // 1-step Batch-MTP read-only GDN/PLE verify (STRATA_POLY_CUDA_GDN_RO_WIDE=bmtp) (flags_hi bit 52)

    // Graduated Windows 32 GiB persistent host mirror default for full-fit checkpoints
    // (sm120-8g-wddm-32g & sm89-16g-wddm-32g; flags_hi bit 53 / logical bit 117)
    bool win_persistent_mirror = false;     // Auto-promote persistent direct-I/O mirror when outside <= 10 GiB (flags_hi bit 53)

    // Graduated sm121-gb10-128g-uma Qwen4 narrow-M BK=64 TMA hook (flags_hi bit 54 / logical bit 118)
    bool q8_tma_bk64_narrow = false;        // STRATA_POLY_Q8_TMA_BK64_NARROW (flags_hi bit 54)

    // Graduated sm121-gb10-128g-uma Qwen4 high-concurrency HTTP & NVFP4 MoE hooks
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers and on Muse-Glimmer)
    bool cuda_moe_nvfp4 = false;            // STRATA_POLY_CUDA_MOE_NVFP4
    bool pack_head_batch = false;           // STRATA_POLY_PACK_HEAD_BATCH
    bool bco_fuse_first_step = false;       // STRATA_POLY_BCO_FUSE_FIRST_STEP

    // Graduated sm120-8g-wddm-32g vectorized 16B float4 + 1-fence CUDA doorbell fast path and
    // cache-less DirectIO 10 GiB bulk_pin_mirror + on-demand OS Standby policy for oversize (>10 GiB) checkpoints
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers)
    bool cuda_bell_fast = false;            // Vectorized 16B float4 / ld.global.cv.v4.f32 + 1-fence CUDA doorbell
    bool win_tiered_cold_cache = false;     // Win11 8G/32G >10 GiB DirectIO 10 GiB bulk_pin + skip cold mapper
    bool coalesce_shared_prefix_bco_auto = false;  // Auto shared-prefix BCO split coalescing on verified sm89-24g-linux-resident

    // Graduated sm120-96g-linux batch host-KV ephemeral flat NVFP4 prefill
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers and on Muse-Glimmer)
    bool cuda_batch_hk_flat_prefill = false;  // Ephemeral shared flat-KV prefill for --batch > 0 --kv-block-cache NVFP4

    // Graduated QSA prefill defaults on verified sm120-96g-linux, sm120-8g-wddm-32g, sm121-gb10-128g-uma,
    // sm89-24g-linux-resident, sm89-24g-linux-partial, and sm89-16g-wddm-32g
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers and on Muse-Glimmer)
    bool cuda_qsa_decoupled_prefill = false; // Decoupled L2-resident QSA score+topk + 1-launch attend + single-tile M=2048 GR prefill
    bool cuda_qsa_pair_nvfp4_f16pv = false;  // 3-CTA/SM FP16-acc PV paired NVFP4 QSA prompt attention with overflow-safe re-anchoring

    // Graduated sm120-96g-linux batched multi-sequence shared host-KV Bucket A boolean field
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers and on Muse-Glimmer)
    bool cuda_batch_hk_seg = false;         // STRATA_POLY_BATCH_HK_SEG

    // Graduated sm89-16g-wddm-32g (unconditional) and sm120-8g-wddm-32g (>=8 GiB PLE) Windows Qwen4 auto --ple-direct default
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers)
    bool auto_ple_direct = false;           // Auto-enable --ple-direct on qwen4exp (override: --ple-mmap / STRATA_PLE_DIRECT=0 / STRATA_CUDA_AUTOTUNE=0)

    // Graduated wide_mmvq cp.async.cg.L2::128B + coalesced SMEM d_x staging (NTILES=1/2, 0-ULP exact)
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; graduated on sm89-* and sm120-8g-wddm-32g; default OFF on all other tiers)
    bool wide_mmvq_cg_smemx = false;

    // Graduated Ada sm_89, sm120-8g-wddm-32g, and sm121-gb10-128g-uma QSA paired Q8_0 FP16-acc PV Bucket A boolean field
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers, --dump, and Muse-Glimmer)
    bool cuda_qsa_pair_q8_f16pv = false;    // 3-CTA/SM half-HD FP16-acc PV paired Q8_0 QSA prompt attention

    // Graduated sm89-24g-linux-resident / sm89-16g-wddm-muse Muse and sm121-gb10-128g-uma non-Muse DFlash2 prefill
    // batched INT8 TC GEMM (32x64/64x64 BK=128) + 512-row ctx batching
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers and under --dump)
    bool df2_ctx_batch_tc = false;          // DFlash2 cp.async 32x64/64x64 INT8 TC ctx GEMM + 512-row CtxBatch

    // Graduated Ada sm_89 0-ULP LDSM double-buffered per-32 q8_planes prefill GEMM
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm89-24g-linux-resident settled !dump)
    bool cuda_q8_ldsm_pipe = false;

    // Graduated FP16-acc QSA block-score prompt kernel (QT=64, full-rate FP16 MMA, 0 B scratch)
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; graduated on sm89-24g-linux-resident, sm89-24g-linux-partial,
    // sm89-16g-wddm-32g, sm120-96g-linux, sm120-8g-wddm-32g, and sm121-gb10-128g-uma (!is_muse_glimmer && !dump);
    // default OFF on all other tiers, e.g. sm120-8g-wddm-16g)
    bool cuda_qsa_bscores_f16acc = false;   // FP16-acc QSA prompt scorer (rollback: STRATA_QSA_SELECT_V2=2 or STRATA_CUDA_AUTOTUNE=0)

    // Graduated Ada sm_89 GR up-projection dual-mbarrier K-loop x r_bf16 DRAM overlap + SFU sigmoid
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers and on Muse-Glimmer)
    bool cuda_gr_up_mbarrier_overlap = false;

    // Graduated selective startup CUDA_MODULE_LOADING=LAZY cubin preload for active Qwen4 hot TUs
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; graduated on sm89-* and sm120-8g-wddm-32g; default OFF on all other tiers and on Muse-Glimmer)
    bool cuda_qwen4_lazy_preload = false;   // One-shot per-device cudaFuncGetAttributes preload at end of Qwen4::on_loaded()

    // Graduated sm120-8g-wddm-32g per-layer ~34 MiB transient WS-TMA (g=1) weight scratch in win_outer
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers, --dump, and Muse-Glimmer;
    // keeps q8_ws_tma_bk128=false so model load allocates 0 B permanent prefill_grp_slabs_)
    bool q8_ws_tma_layer_scratch = false;

    // Graduated SM80+ cuBLAS TF32 small F32 prefill projection Bucket A boolean field
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default ON on sm120-8g-wddm-32g, sm89-24g-linux-partial,
    // and sm89-16g-wddm-32g when !is_muse_glimmer && !dump; default OFF on all other tiers)
    bool cuda_f32_small_tf32 = false;       // DenseTc::mul_f32_tf32 for small F32 prefill projections (rollback: STRATA_CUDA_AUTOTUNE=0 or STRATA_POLY_DENSE_TC=0)

    // Cross-layer native BF16 residual storage for partial-cache CUDA Window-Outer prefill
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default ON on sm120-8g-wddm-32g, sm89-24g-linux-partial,
    // and sm89-16g-wddm-32g when !is_muse_glimmer && !dump && !hc_fp8)
    bool cuda_agg_bf16_r = false;

    // Graduated Ada sm_89 partial-cache 0-ULP LDSM double-buffered 64x64 per-32 q8_planes prefill GEMM
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm89-24g-linux-partial & sm89-16g-wddm-32g settled !dump && !is_muse_glimmer)
    bool cuda_q8_ldsm_pipe64 = false;

    // Blackwell sm_120a / sm_121a native mxf4nvf4 2-term FP4 QK inside paired NVFP4 FP16-acc PV QSA prompt attention
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm120-96g-linux, sm120-8g-wddm-32g, and
    // sm121-gb10-128g-uma settled !is_muse_glimmer && !dump)
    bool cuda_qsa_pair_nvfp4_mxf4qk = false;

    // Graduated BF16 (uint16_t) QSA score matrix + vectorized uint2 load + packed uint32_t Top-K
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; graduated on sm120-96g-linux, sm120-8g-wddm-32g,
    // sm89-24g-linux-resident, sm89-24g-linux-partial, and sm89-16g-wddm-32g settled !dump && !is_muse_glimmer,
    // fail-closed to FP32 decoupled path for max_blocks > 65536; rollback: STRATA_QSA_SELECT_V2=2 or STRATA_CUDA_AUTOTUNE=0)
    bool cuda_qsa_score_bf16 = false;

    // Graduated sm120-96g-linux host-KV NUMA-interleaved registered pre-warmed slabs + bounded Linux PLE mlock
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; early on sm120-96g-linux !is_muse_glimmer && !dump && batch > 0
    // so Engine::alloc()'s make_cuda_hk_chunk_ops() + startup cover(1) pre-warm registered slabs, and settled strictly
    // when ctx.kv_block_cache && ctx.batch > 0 so non-kvbc batch runs never mlock PLE during on_loaded()).
    bool cuda_hk_regslab_ple_mlock = false;

    // Graduated sm120-8g-wddm-32g extended SM80+ K-quant/IQ4 MoE TC prefill (Q4_K down scatter + IQ4_XS gate/up)
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm120-8g-wddm-32g settled !is_muse_glimmer && !dump;
    // rollback: STRATA_POLY_CUDA_MOE_KQUANT_TC=0 or STRATA_CUDA_AUTOTUNE=0)
    bool cuda_moe_kquant_tc_ext = false;

    // Graduated sm120-8g-wddm-32g SM80+ IQ2_XS/IQ2_S/IQ3_XXS fused MoE prefill Tensor Core kernels
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm120-8g-wddm-32g settled !is_muse_glimmer && !dump;
    // rollback: STRATA_POLY_CUDA_MOE_IQ3S_TC=0 or STRATA_CUDA_AUTOTUNE=0)
    bool cuda_moe_iq2_tc = false;

    // Graduated Ada sm_89 24G partial-cache 128-row K-quant down-scatter 2048-token strip tile ordering
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm89-24g-linux-partial settled !is_muse_glimmer && !dump;
    // zero precision change, rollback: STRATA_CUDA_AUTOTUNE=0)
    bool cuda_moe_kquant_dn_strip = false;

    // Graph-capturable hybrid CPU + GPU-PCIe parallel cold-expert split during partial-VRAM decode & batch
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm89-24g-linux-partial settled !dump;
    // rollback: STRATA_CUDA_AUTOTUNE=0)
    bool cuda_hybrid_cold = false;

    // Graduated sm89-16g-wddm-32g 1-step --batch-mtp auto default for multi-concurrency partial-cache decode
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm89-16g-wddm-32g early & settled when
    // !is_muse_glimmer && !dump && batch >= 2; keeps cuda_batch_mtp_k_mode = 0; rollback: --batch-mtp off,
    // STRATA_BATCH_MTP=0, or STRATA_CUDA_AUTOTUNE=0)
    bool cuda_batch_mtp_auto = false;

    // Auto-enable wave stabilization (extended in-flight tokenization wait and BCOK priority TTL, keeping
    // COALESCE_WAIT_MS=0 so solo TTFT stays unchanged) on verified sm121-gb10-128g-uma Muse-Glimmer (!dump).
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on all other tiers, Qwen4, --dump, and AUTOTUNE=0)
    bool coalesce_wave_stabilize_auto = false;

    // Graduated sm120-96g-linux ultra-long prefill drain/micro-wave & CoW pinned ring
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm120-96g-linux settled !is_muse_glimmer && !dump;
    // rollback: STRATA_CUDA_AUTOTUNE=0, STRATA_POLY_CUDA_COW_PINNED_RING=0, or explicit MIXED_BATCH/GAP_MS/DECODE_CAP_MS)
    bool cuda_ul_prefill_drain_decode = false;
    bool cuda_cow_pinned_ring = false;

    // Graduated sm120-96g-linux causal bit-exact FP32 compact QSA idx_pool serialization (cidx1)
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm120-96g-linux early & settled when
    // !is_muse_glimmer && !dump; Qwen4::compact_idx_slot() automatically excludes idx_pool_fp16 and
    // BasinKV; rollback: STRATA_POLY_COMPACT_IDX_SAVE=0 or STRATA_CUDA_AUTOTUNE=0)
    bool cuda_compact_idx_save = false;

    // Graduated sm121-gb10-128g-uma exact-FP32 multi-wave sk_pfx alignment for shared-prefix
    // cascade attention (pfx_len >= 16384; auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly
    // sm121-gb10-128g-uma Muse-Glimmer !dump && !kv_nvfp4; zero precision change; rollback: STRATA_CUDA_AUTOTUNE=0)
    bool muse_cascade_wave_align = false;

    // sm120-96g-linux Muse-Glimmer NVFP4-G16 D=128 decode wave-aligned Split-K + kKeys=64 (c<=8)
    // and 2 tok/warp kKeys=32 (c=9..16); auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS.
    // Rollback: STRATA_CUDA_AUTOTUNE=0 or STRATA_CUDA_MUSE_NVFP4_D128=0.
    bool muse_fdec_wave_k64 = false;

    // Blackwell sm_120a native mxf4nvf4 2-term FP4 QK + FP16-acc PV prefill for Muse-Glimmer NVFP4-G16 D=128.
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; strictly sm120-96g-linux && is_muse_glimmer && !dump,
    // gated on nv4_eff; rollback via STRATA_CUDA_AUTOTUNE=0 or STRATA_CUDA_MUSE_NVFP4_D128=0.)
    bool muse_fattn_mxf4qk = false;

    // Persistent bounded kFixedGW NVFP4 weight tile cache (0-ULP bit-exact) plus timed cuBLASLt
    // heuristic picks for M=512/1024/2048 prefill chunks on settled sm120-96g-linux Muse-Glimmer (!dump).
    // Rollback via STRATA_CUDA_AUTOTUNE=0 or STRATA_POLY_NVFP4_PREFILL=0.
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; default OFF on early, Qwen4, --dump, and all other tiers)
    bool muse_nvfp4_weight_cache = false;

    // Fair-share water-filling co-read DFlash2 tap allocation inside the existing 256 MiB cap (0 B extra VRAM).
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; bit 157, word 2 bit 29; strictly sm89-24g-linux-resident Muse !dump;
    // rollback: STRATA_CUDA_AUTOTUNE=0)
    bool cuda_muse_co_df2_fair_share = false;

    // Keep cuda_agg_win_outer active during co-read on verified sm89-24g-linux-partial by allowing
    // bounded FP32 pinned-mirror borrowing (<=15% when no other seq is active, <=5% when another seq is active;
    // win_outer <=16384 / <=8192). (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; bit 158, word 2 bit 30;
    // default OFF on all other tiers, Muse-Glimmer, --dump, and STRATA_CUDA_AUTOTUNE=0)
    bool cuda_agg_coread_borrow = false;

    // Host-KV HkSlabPool + pinned async CudaHkTableStage decoupled from CudaHkFlatStore (0 B extra VRAM).
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; bit 159, word 2 bit 31; strictly sm89-24g-linux-resident &
    // sm89-24g-linux-partial when !is_muse_glimmer && !dump && kv_block_cache && batch > 0;
    // rollback: STRATA_POLY_HK_SLAB_POOL=0 or STRATA_CUDA_AUTOTUNE=0)
    bool cuda_batch_hk_slab_pool = false;

    // Optimistic overflow-safe CUDA host-KV prefill row batching (up to 32 rows with AIMD + retry to legacy 4).
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; bit 160, word 2 bit 32; strictly sm89-24g-linux-resident &
    // sm89-24g-linux-partial when !is_muse_glimmer && !dump && kv_block_cache && batch > 0;
    // rollback: STRATA_POLY_HK_OPT_PREFILL=0 or STRATA_CUDA_AUTOTUNE=0)
    bool cuda_hk_opt_prefill = false;

    // Monotonic 2-segment Qwen4 DFlash2 2-bit shortlist slicing (0 B extra VRAM, +0 env switches).
    // (auto-numbered in STRATA_CUDA_TIER_FLAG_SLOTS; bit 161, word 2 bit 33; strictly sm89-24g-linux-resident
    // with sm_count == 114 && !is_muse_glimmer && !dump && batch <= 1; rollback: STRATA_POLY_DRAFT_SCREEN=0
    // or STRATA_CUDA_AUTOTUNE=0)
    bool df2_screen_slice = false;

    // Phase 4b/4c graduated Bucket A integer/scalar fields
    int cuda_agg_win_outer = 0;             // STRATA_POLY_CUDA_AGG_WIN_OUTER (0=off; 32768 with cuda_agg_bf16_r / 18432 FP32 on sm120-8g-wddm-32g, 65536 with cuda_agg_bf16_r / 18432 FP32 on sm89-16g-wddm-32g, 32768 on sm89-24g-linux-partial, 17408 on sm120-8g-wddm-16g)
    int cuda_agg_ring_stage = 0;            // STRATA_POLY_CUDA_AGG_RING_STAGE (0=off; 3 on sm120-8g-wddm-32g, sm89-24g-linux-partial & sm89-16g-wddm-32g)
    int cuda_agg_ring_stage_cap_mib = 0;    // STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB (0=off; 192 on sm120-8g-wddm-32g & sm89-16g-wddm-32g, 128 on sm89-24g-linux-partial)
    int ple_win_stride = 0;                 // STRATA_POLY_PLE_WIN_STRIDE (0=off; -1=auto on sm120-8g-wddm-32g, sm89-24g-linux-partial & sm89-16g-wddm-32g when ple_direct)
    int partial_writing_chunk = 0;          // STRATA_POLY_PARTIAL_WRITING_CHUNK (0=off; 4096 on sm120-8g-wddm-32g, sm89-24g-linux-partial & sm89-16g-wddm-32g when batch>=2 && kv_block_cache)
    int cuda_pinned_park_mib = 0;           // STRATA_POLY_CUDA_PINNED_PARK_MIB (0=legacy default; 1024 on sm89-24g-linux-resident >=32 GiB RAM)
    int win_pvm_stage = 0;                  // STRATA_POLY_WIN_PVM_STAGE (0=off; 1=batched PVM in stage_rest/Engine::stage + plan_ahead sort on sm120-8g-wddm-16g)
    int default_prompt_batch = 0;           // 0 = legacy 1024; 8192 on sm120-96g-linux non-Muse (!dump, VRAM-guarded >=18 GiB, fallback 4096), 4096 on sm120-96g-linux Muse & sm121-gb10-128g-uma
    int default_solo_prompt_batch = 0;      // 0 = off; 16384 on sm120-96g-linux & sm121-gb10-128g-uma, 2048 on sm89-24g-linux-resident when batch==0 and post-weight/post-KV VRAM headroom allows
    int q8_prefill_grp = 0;                 // STRATA_POLY_Q8_PREFILL_GRP (0=default 32, 1=row, 128, 256)
    int mtp_draft_tier0_rows = 0;           // 0 = off; 40960 on sm120-8g-wddm-32g, sm89-24g-linux-partial & sm89-16g-wddm-32g (2-tier curated MTP draft vocab)
    int flash128_v2_mode = 0;               // Muse Flash128V2 attention mode (0=off, 1=safe lossless, 2=fp8)
    int nvfp4_prefill_mode = 0;             // Muse NVFP4 prefill mode (0=off, 1=all nvfp4, 2=hybrid)
    int nvfp4_gu_tile_n = 0;                // Muse NVFP4 gate/up N-tile split (0=off; 4096 on sm121-gb10-128g-uma)
    int nvfp4_min_rows = 0;                 // Muse NVFP4 prefill min_rows (0=default 256; 128 on sm120-96g & sm121-gb10)
    int muse_prompt_batch = 0;              // 0=unchanged (1024); 4096 on sm120-96g & sm121-gb10 Muse (>8 GiB free), 2048 on sm89-24g Muse (batch<=4, >2 GiB free)
    int cuda_muse_batch_df2_max_c = 0;      // 0=legacy (nvfp4_wide ? 32 : 8); 8 on sm120-96g-linux (C>=9 auto-shifts to NVFP4 AR)
    int cuda_muse_batch_df2_max_r = 0;      // 0=legacy (nvfp4_wide ? 256 : 64); 64 on sm120-96g-linux (bounds C=2..8 ITL)
    int cuda_batch_mtp_k_mode = 0;          // STRATA_CUDA_BATCH_MTP_K default mode (0=kOff, 2=kAuto on sm120-96g-linux)
    int cuda_step_rmax = 64;                // STRATA_POLY_CUDA_STEP_RMAX default ceiling (64 baseline, 256 on sm120-96g-linux)
    int vram_reserve_cap_mib = 0;           // 0=legacy default_reserve_mib(); 768 on >=48 GiB Linux sm89-24g-linux-partial
    int cuda_qsa_score_l2_cap_mib = 0;      // 0=default 104 MiB (26 Mi floats on Blackwell); 56 on sm89-24g-linux-resident & sm89-24g-linux-partial (72 MiB L2), 24 on sm89-16g-wddm-32g & sm120-8g-wddm-32g (32 MiB L2) and sm121-gb10-128g-uma (24 MiB L2)
    int cuda_batch_df2_wide_slots = 0;      // STRATA_POLY_CUDA_BATCH_DF2_WIDE default slots (0=legacy 8/31 rows; 16 on sm89-24g-linux-resident, 32 on sm120-96g-linux & sm121-gb10-128g-uma when batch>=4)
    double solo_dcut_min_slope = 0.0;       // 0.0 = legacy 0.16; 0.02 on sm120-96g-linux (override: STRATA_POLY_DCUT_MIN_SLOPE)
    int cuda_agg_async_return_min_tokens = 0; // 0 = unconditional when cuda_agg_async_return; >0 = async return strictly for last_agg_tokens > min_tokens (32768 on sm89-16g-wddm-32g !is_muse_glimmer && !dump)
    int auto_ple_direct_min_mib = 0;        // 0 = unconditional when auto_ple_direct is true (sm89-16g-wddm-32g); 8192 on sm120-8g-wddm-32g so only large >=8 GiB PLE tables auto-enable --ple-direct
    int cuda_ul_prefill_wave_slots = 1;     // Ultra-long prefill micro-wave slot cap (1=off on all tiers; 4 on sm120-96g-linux !is_muse_glimmer && !dump)
};

/// Pure policy resolver for capping default_reserve_mib() on verified high-RAM partial-cache tiers:
/// returns `tier_cap_mib` iff `!explicit_reserve && autotune_on && partial_expected && tier_cap_mib >= 256 &&
/// default_mib > tier_cap_mib`, otherwise returns `default_mib` unchanged.
inline constexpr int resolve_cuda_default_reserve_mib(int default_mib, int tier_cap_mib,
                                                      bool explicit_reserve, bool autotune_on,
                                                      bool partial_expected = true) noexcept {
    if (!explicit_reserve && autotune_on && partial_expected && tier_cap_mib >= 256 &&
        default_mib > tier_cap_mib) {
        return tier_cap_mib;
    }
    return default_mib;
}

/// Pure post-settle rollback resolver for `reserve_mib_` once `fill_expert_cache()` settles `all_cached()` and
/// `final_d` is registered: when an early partial-cache reserve cap (`early_tier_cap_mib >= 256`) was applied
/// (`cur_reserve_mib == early_tier_cap_mib`), `all_cached && !explicit_reserve && final_tier_cap_mib == 0 &&
/// base_default_mib >= 256`, restores `base_default_mib` so resident tiers never retain an early cap and other
/// auto-reserve overrides (e.g. WDDM small-GPU floor) are never clobbered.
inline constexpr int reconcile_cuda_settled_reserve_mib(int cur_reserve_mib, int base_default_mib,
                                                        int early_tier_cap_mib, int final_tier_cap_mib,
                                                        bool all_cached, bool explicit_reserve) noexcept {
    if (all_cached && !explicit_reserve && early_tier_cap_mib >= 256 && final_tier_cap_mib == 0 &&
        base_default_mib >= 256 && cur_reserve_mib == early_tier_cap_mib) {
        return base_default_mib;
    }
    return cur_reserve_mib;
}

/// Pure policy resolver for deferred --batch > 0 GDN read-only verify reserve margin in Qwen4::alloc_ro_verify():
/// - Baseline / all_cached / explicit --vram-reserve-mib / tier-off / AUTOTUNE=0:
///   `max(min_margin, res_bytes) + post_cache` (byte-identical to legacy).
/// - Strictly when `!all_cached && !explicit_reserve && batch_partial_gdn_ro` (verified `sm89-24g-linux-partial` and
///   `sm89-16g-wddm-32g` tiers only):
///   `fill_expert_cache()` has already filled VRAM up to `res_bytes + post_cache`, so allow up to 64 MiB from
///   `res_bytes` headroom while keeping `>= min_margin + post_cache` (e.g. 768 MiB reserve + 144 MiB post-cache ->
///   704 + 144 = 848 MiB floor, admitting 29.6 MiB GDN RO verify with zero expert eviction).
inline constexpr size_t resolve_cuda_batch_ro_verify_reserve_margin(size_t min_margin, size_t res_bytes,
                                                                    size_t post_cache, bool all_cached,
                                                                    bool explicit_reserve,
                                                                    bool batch_partial_gdn_ro) noexcept {
    constexpr size_t kMaxSlop = size_t(64) << 20;
    constexpr size_t kMaxSz = ~size_t(0);
    size_t eff_res = res_bytes;
    if (!all_cached && !explicit_reserve && batch_partial_gdn_ro) {
        eff_res = eff_res > kMaxSlop ? (eff_res - kMaxSlop) : 0u;
    }
    const size_t base = min_margin > eff_res ? min_margin : eff_res;
    return base > kMaxSz - post_cache ? kMaxSz : (base + post_cache);
}

/// Pure policy resolver for CUDA default AngelSpec D-cut min_slope:
/// returns `d.solo_dcut_min_slope` when `autotune_on && d.solo_dcut_min_slope > 0.0`, else legacy `0.16`.
inline constexpr double resolve_cuda_default_dcut_min_slope(const CudaTierDefaults& d,
                                                            bool autotune_on) noexcept {
    return (autotune_on && d.solo_dcut_min_slope > 0.0) ? d.solo_dcut_min_slope : 0.16;
}

/// Pure policy resolver for active external batch drafter exclusion under tier-graduated CUDA
/// `--batch-mtp auto`: returns `true` when a batch-capable external drafter (`--draft-model` without
/// an MTP `dg_` sidecar when batched or hybrid DFlash2 is active) or DMTP (`--dmtp` / `STRATA_POLY_DMTP_DIR`)
/// is configured. Returns `false` when `--dflash2` falls back to embedded MTP under `--batch >= 2`
/// (neither batched DF2 nor hybrid DF2 active) or when `--draft-model` is an MTP GGUF sidecar (`has_mtp_dg`).
inline constexpr bool has_cuda_active_batch_external_drafter(bool has_draft_model, bool has_mtp_dg,
                                                             bool batch_df2_on, bool hybrid_df2_on,
                                                             bool has_dmtp_dir,
                                                             bool has_dmtp_env) noexcept {
    return (has_draft_model && !has_mtp_dg && (batch_df2_on || hybrid_df2_on)) ||
           has_dmtp_dir || has_dmtp_env;
}

/// Pure policy resolver for tier-graduated 1-step `--batch-mtp auto` enablement on CUDA:
/// returns `true` strictly when `--batch-mtp` / `STRATA_BATCH_MTP` was not explicitly configured,
/// the active hardware tier enables `cuda_batch_mtp_auto`, drafting is enabled (`opt_.draft && opt_.window != 1`),
/// multi-sequence batching (`batch >= 2`) is active, and none of the fail-closed exclusions
/// (`split`, `dump`, `basinkv`, active external batch drafter, `loop_adapter`) apply.
inline constexpr bool should_cuda_auto_enable_batch_mtp(bool explicit_mode, bool tier_batch_mtp_auto,
                                                        bool draft_enabled,
                                                        bool has_active_batch_external_drafter,
                                                        bool has_loop_adapter, bool split, bool dump,
                                                        bool basinkv, int batch) noexcept {
    return !explicit_mode && tier_batch_mtp_auto && draft_enabled && batch >= 2 && !split && !dump && !basinkv &&
           !has_active_batch_external_drafter && !has_loop_adapter;
}

/// Pure policy resolver for effective max concurrent speculating sequences under CUDA `--batch-mtp auto`:
/// - Non-graduated tiers (`!tier_batch_mtp_auto`): `max(1, opt_max_seqs)` (byte-identical to baseline).
/// - Graduated tier (`tier_batch_mtp_auto == true`, e.g. sm89-16g-wddm-32g):
///   treats explicit CLI/env (`opt_max_seqs_explicit`) OR any non-default C++ `Options::batch_mtp_max_seqs != 2`
///   as explicit (`max(1, opt_max_seqs)`), otherwise promotes default `2` to `4`.
/// Shared by `Engine::alloc()`, `Engine::far_rows()`, and `resolve_cuda_partial_batch_mtp_gate()`.
inline constexpr int resolve_cuda_batch_mtp_effective_max_seqs(int opt_max_seqs, bool opt_max_seqs_explicit,
                                                               bool tier_batch_mtp_auto) noexcept {
    const int clamped = opt_max_seqs > 1 ? opt_max_seqs : 1;
    if (!tier_batch_mtp_auto) return clamped;
    const bool is_explicit = opt_max_seqs_explicit || (opt_max_seqs != 2);
    return is_explicit ? clamped : 4;
}

/// Pure policy resolver for `step()` row-budget sizing (`most_step`, `wlogits_`, `step_h_`, `far_rows()`)
/// when 1-step Batch-MTP is active:
/// - Legacy / uncapped (`!capped_auto`): `2 * (batch + 1)` (byte-identical to baseline).
/// - Capped graduated auto (`capped_auto == true`): `min(2 * (batch + 1), max(batch + 1, 2 * eff_max_seqs))`
///   so high `--batch` (e.g. `--batch 16` -> `17 < kStageRows=32`) keeps `lends` / `two_scratch_` active and
///   avoids wide-step VRAM blowup while still fitting all active speculating sequences (`2 * eff_max_seqs`)
///   and non-speculating full-batch steps (`batch + 1`).
inline constexpr int resolve_cuda_batch_mtp_step_rows(int batch, int opt_max_seqs, bool opt_max_seqs_explicit,
                                                      bool capped_auto) noexcept {
    const int n_seqs = (batch > 0 ? batch : 0) + 1;
    const int full = 2 * n_seqs;
    if (!capped_auto) return full;
    const int eff = resolve_cuda_batch_mtp_effective_max_seqs(opt_max_seqs, opt_max_seqs_explicit, true);
    const int spec_rows = 2 * eff;
    const int capped = n_seqs > spec_rows ? n_seqs : spec_rows;
    return capped < full ? capped : full;
}

/// Pure policy resolver for per-step 1-step Batch-MTP draft slot budget given `active_seqs` and `step_cap`:
/// - Returns `0` when `active_seqs <= 0` or `step_cap <= active_seqs`.
/// - When `capped_auto` is true and `active_seqs > eff_max`, returns `0` so callers (`main.cpp` / `cli_options.cpp`)
///   never truncate `draft_seqs` to `1..eff_max` and bypass the `active_seqs > eff_max` gate in `should_draft_step()`.
/// - Otherwise returns `step_cap - active_seqs` (byte-identical to baseline).
inline constexpr int resolve_cuda_batch_mtp_draft_budget(int active_seqs, int step_cap,
                                                         int opt_max_seqs, bool opt_max_seqs_explicit,
                                                         bool capped_auto) noexcept {
    if (active_seqs <= 0 || step_cap <= active_seqs) return 0;
    if (capped_auto) {
        const int eff_max = resolve_cuda_batch_mtp_effective_max_seqs(opt_max_seqs, opt_max_seqs_explicit, true);
        if (active_seqs > eff_max) return 0;
    }
    return step_cap - active_seqs;
}

/// Pure policy resolver for partial-cache `--batch-mtp auto` hard preconditions in Engine::should_draft_step():
/// - Legacy / non-graduated tiers (`!tier_batch_mtp_auto`): requires `defer_rank >= 0` and
///   `0 < active_seqs <= max(1, opt_max_seqs)` (byte-identical to pre-graduation baseline).
/// - Graduated tier (`tier_batch_mtp_auto == true`, e.g. sm89-16g-wddm-32g): does not require `defer_rank >= 0`;
///   admits `0 < active_seqs <= resolve_cuda_batch_mtp_effective_max_seqs(...)`.
inline constexpr bool resolve_cuda_partial_batch_mtp_gate(int active_seqs, int defer_rank,
                                                          int opt_max_seqs, bool opt_max_seqs_explicit,
                                                          bool tier_batch_mtp_auto) noexcept {
    const int max_seqs =
        resolve_cuda_batch_mtp_effective_max_seqs(opt_max_seqs, opt_max_seqs_explicit, tier_batch_mtp_auto);
    if (!tier_batch_mtp_auto) {
        return defer_rank >= 0 && active_seqs > 0 && active_seqs <= max_seqs;
    }
    return active_seqs > 0 && active_seqs <= max_seqs;
}

/// Overflow-safe saturating uint64_t arithmetic helpers for early VRAM/KV estimation.
namespace detail {
inline constexpr uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = ~uint64_t(0);
    return a > kMax - b ? kMax : (a + b);
}

inline constexpr uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    constexpr uint64_t kMax = ~uint64_t(0);
    return a > kMax / b ? kMax : (a * b);
}
}  // namespace detail

/// Estimate effective CUDA VRAM reserve in bytes before `reserve_mib_` is finalized.
/// Matches `engine.cpp::default_reserve_mib(total_b, ram_tight)` when `opt_vram_reserve_mib < 0`
/// (CLI default unset), and enforces `engine.cpp`'s 256 MiB floor on explicit `opt_vram_reserve_mib >= 0`.
inline constexpr uint64_t estimate_cuda_early_reserve_bytes(uint64_t total_vram_bytes, int opt_vram_reserve_mib,
                                                            bool ram_tight) noexcept {
    if (opt_vram_reserve_mib >= 0) {
        const uint64_t mib = static_cast<uint64_t>(opt_vram_reserve_mib < 256 ? 256 : opt_vram_reserve_mib);
        return mib << 20;
    }
    if (total_vram_bytes == 0u) {
        return (ram_tight ? uint64_t(512) : uint64_t(256)) << 20;
    }
    if (ram_tight) {
        const uint64_t raw = total_vram_bytes >> 24;
        const uint64_t mib = raw < 512u ? 512u : (raw > 1024u ? 1024u : raw);
        return mib << 20;
    }
    const uint64_t raw = total_vram_bytes >> 25;
    const uint64_t mib = raw < 256u ? 256u : (raw > 768u ? 768u : raw);
    return mib << 20;
}

/// Compute overflow-safe post-weight, post-reserve free VRAM bytes during early load,
/// applying optional `--max-vram-mib` ceiling and deducting both main and loaded draft GGUF weights.
inline constexpr uint64_t compute_cuda_early_post_weight_free_bytes(
    uint64_t early_free_bytes, uint64_t early_total_bytes, uint64_t gpu_weight_bytes,
    uint64_t draft_weight_bytes, int opt_vram_reserve_mib, int opt_max_vram_mib,
    bool ram_tight) noexcept {
    uint64_t avail = early_free_bytes;
    if (opt_max_vram_mib > 0) {
        const uint64_t cap = static_cast<uint64_t>(opt_max_vram_mib) << 20;
        if (cap < avail) avail = cap;
    }
    const uint64_t eff_reserve =
        estimate_cuda_early_reserve_bytes(early_total_bytes, opt_vram_reserve_mib, ram_tight);
    const uint64_t need =
        detail::sat_add_u64(detail::sat_add_u64(gpu_weight_bytes, draft_weight_bytes), eff_reserve);
    return (avail > need) ? (avail - need) : 0u;
}

/// True when an external drafter (e.g. DFlash2 `--draft-model` without `dg_`, or DMTP via `--dmtp` /
/// `STRATA_POLY_DMTP_DIR`) will allocate additional unmodeled VRAM weights/caches after early load.
inline constexpr bool has_cuda_early_external_drafter(
    bool has_draft_model_path, bool has_dg_loaded, bool draft_enabled, int window,
    bool has_dmtp_dir, bool has_dmtp_env) noexcept {
    return (has_draft_model_path && !has_dg_loaded && draft_enabled && window != 1) ||
           has_dmtp_dir || has_dmtp_env;
}

/// Self-contained KV cache format kind for early pre-allocation VRAM estimation.
enum class EarlyKvFmtKind : uint8_t {
    kFp16 = 0,
    kQ8_0 = 1,
    kQ4_0 = 2,
    kNvfp4 = 3,
    kK8V4 = 4,
};

/// Overflow-safe early estimate of VRAM KV cache + optional QSA indexer pool bytes.
/// Fail-safe conservative:
/// - unknown/auto formats default to FP16 footprint;
/// - `kK8V4` matches flat `Q8_0` VRAM storage;
/// - `kNvfp4` uses `18 B / 32-elem` (`36 B / 64-elem`);
/// - `kQ4_0` prices both `Q4_0` (`18 B / 32-elem`) and dequantized flat `Q8_0` shadow planes (`34 B / 32-elem`)
///   allocated together in VRAM by `Qwen4::alloc_caches()` / `Qwen35::alloc_caches()`.
inline constexpr uint64_t estimate_cuda_early_kv_bytes(int n_attn_layers, int n_kv, int k_dim, int v_dim,
                                                       int kv_rows, EarlyKvFmtKind fmt,
                                                       int idx_layers = 0, int idx_dim = 0, int idx_block = 0,
                                                       int idx_context_rows = 0,
                                                       bool idx_pool_fp16 = false) noexcept {
    uint64_t kv_bytes = 0u;
    if (n_attn_layers > 0 && n_kv > 0 && k_dim > 0 && v_dim > 0 && kv_rows > 0) {
        const uint64_t h = static_cast<uint64_t>(n_kv);
        const uint64_t kd = static_cast<uint64_t>(k_dim);
        const uint64_t vd = static_cast<uint64_t>(v_dim);
        uint64_t per_tok = 0u;
        if (fmt == EarlyKvFmtKind::kQ8_0 || fmt == EarlyKvFmtKind::kK8V4) {
            const uint64_t k_nb = (kd + 31u) / 32u;
            const uint64_t v_nb = (vd + 31u) / 32u;
            const uint64_t k_row = detail::sat_add_u64(detail::sat_mul_u64(h, kd),
                                                       detail::sat_mul_u64(detail::sat_mul_u64(h, k_nb), 2u));
            const uint64_t v_row = detail::sat_add_u64(detail::sat_mul_u64(h, vd),
                                                       detail::sat_mul_u64(detail::sat_mul_u64(h, v_nb), 2u));
            per_tok = detail::sat_add_u64(k_row, v_row);
        } else if (fmt == EarlyKvFmtKind::kNvfp4) {
            const uint64_t k_nb = (kd + 31u) / 32u;
            const uint64_t v_nb = (vd + 31u) / 32u;
            const uint64_t k_row = detail::sat_mul_u64(detail::sat_mul_u64(h, k_nb), 18u);
            const uint64_t v_row = detail::sat_mul_u64(detail::sat_mul_u64(h, v_nb), 18u);
            per_tok = detail::sat_add_u64(k_row, v_row);
        } else if (fmt == EarlyKvFmtKind::kQ4_0) {
            const uint64_t k_nb = (kd + 31u) / 32u;
            const uint64_t v_nb = (vd + 31u) / 32u;
            const uint64_t k_q4 = detail::sat_mul_u64(detail::sat_mul_u64(h, k_nb), 18u);
            const uint64_t v_q4 = detail::sat_mul_u64(detail::sat_mul_u64(h, v_nb), 18u);
            const uint64_t k_q8 = detail::sat_add_u64(detail::sat_mul_u64(h, kd),
                                                      detail::sat_mul_u64(detail::sat_mul_u64(h, k_nb), 2u));
            const uint64_t v_q8 = detail::sat_add_u64(detail::sat_mul_u64(h, vd),
                                                      detail::sat_mul_u64(detail::sat_mul_u64(h, v_nb), 2u));
            per_tok = detail::sat_add_u64(detail::sat_add_u64(k_q4, v_q4), detail::sat_add_u64(k_q8, v_q8));
        } else {
            per_tok = detail::sat_mul_u64(
                detail::sat_add_u64(detail::sat_mul_u64(h, kd), detail::sat_mul_u64(h, vd)), 2u);
        }
        kv_bytes = detail::sat_mul_u64(
            detail::sat_mul_u64(static_cast<uint64_t>(n_attn_layers), per_tok),
            static_cast<uint64_t>(kv_rows));
    }

    uint64_t idx_bytes = 0u;
    if (idx_layers > 0 && idx_dim > 0 && idx_block > 0 && idx_context_rows > 0) {
        const uint64_t n_blocks =
            (static_cast<uint64_t>(idx_context_rows) + static_cast<uint64_t>(idx_block) - 1u) /
            static_cast<uint64_t>(idx_block);
        const uint64_t elem_bytes = idx_pool_fp16 ? 2u : 4u;
        idx_bytes = detail::sat_mul_u64(
            detail::sat_mul_u64(static_cast<uint64_t>(idx_layers), n_blocks),
            detail::sat_mul_u64(static_cast<uint64_t>(idx_dim), elem_bytes));
    }
    return detail::sat_add_u64(kv_bytes, idx_bytes);
}

/// Pure policy resolver for CUDA prompt_batch auto-promotion.
/// `post_weight_free_bytes` is the post-weight, post-reserve free VRAM headroom (after NVML/UMA clamping).
/// `est_kv_bytes` is the estimated max_context VRAM KV + QSA indexer pool footprint (0 when unknown).
inline constexpr int resolve_cuda_prompt_batch_value(int prompt_batch, bool prompt_batch_explicit,
                                                     bool dump, int max_context, int auto_pb,
                                                     bool autotune_on,
                                                     int batch = 0, int auto_solo_pb = 0,
                                                     uint64_t post_weight_free_bytes = 0,
                                                     uint64_t est_kv_bytes = 0) noexcept {
    if (dump || prompt_batch_explicit || prompt_batch != 1024 || !autotune_on) {
        return prompt_batch;
    }
    if (batch == 0 && auto_solo_pb > auto_pb) {
        if (auto_solo_pb >= 16384 && max_context >= 16384 && post_weight_free_bytes >= (uint64_t(30) << 30)) {
            return 16384;
        }
        if (auto_solo_pb >= 8192 && max_context >= 8192 && post_weight_free_bytes >= (uint64_t(18) << 30)) {
            return 8192;
        }
        constexpr uint64_t kSoloPb2048MinPostWeight = uint64_t(2560) << 20;  // 2.5 GiB post-weight+reserve floor
        constexpr uint64_t kSoloPb2048MinPostKv = uint64_t(1792) << 20;      // 1.75 GiB after max_context KV (pb=2048 scratch + safety)
        const uint64_t post_kv_free =
            (post_weight_free_bytes > est_kv_bytes) ? (post_weight_free_bytes - est_kv_bytes) : 0u;
        if (auto_solo_pb >= 2048 && auto_pb < 2048 && max_context >= 2048 &&
            post_weight_free_bytes >= kSoloPb2048MinPostWeight &&
            post_kv_free >= kSoloPb2048MinPostKv) {
            return 2048;
        }
    }
    if (auto_pb >= 8192) {
        if (max_context >= 8192 && post_weight_free_bytes >= (uint64_t(18) << 30)) {
            return 8192;
        }
        if (max_context >= 4096 && 4096 > prompt_batch) {
            return 4096;
        }
        return prompt_batch;
    }
    if (auto_pb > prompt_batch && max_context >= auto_pb) {
        return auto_pb;
    }
    return prompt_batch;
}

// ---- Env parsing & rollback API (parse_cuda_autotune_env / cuda_autotune_enabled /
// parse_optional_bool_* / resolve_cuda_muse_nvfp4_d128_enabled / resolve_cuda_batch_hk_seg_enabled
// live in cuda_tier_query.hpp so .cu translation units never depend on CudaTierDefaults). ----

/// Parse STRATA_CUDA_WIN8G_LOW_RAM: trims ASCII whitespace; nullptr/empty -> false;
/// 1/on/true/yes (ASCII case-insensitive) -> true; 0/off/false/no -> false;
/// throws std::runtime_error on invalid input.
bool parse_cuda_win8g_low_ram_env(const char* raw);

/// Opt-in Windows 8 GiB VRAM + 16 GiB RAM tier switch (default OFF until physical 16 GiB hardware sign-off).
bool cuda_win8g_low_ram_enabled() noexcept;

/// Eager startup validation for STRATA_CUDA_AUTOTUNE and STRATA_CUDA_WIN8G_LOW_RAM
/// (throws std::runtime_error on invalid value).
void cuda_autotune_validate_env();

/// Query total physical host RAM in bytes directly from the OS without initializing CUDA runtime.
uint64_t cuda_host_total_ram_bytes() noexcept;

/// Process-cached physical CUDA topology for `device` (honors set_cuda_hw_topo_override_for_test()).
const CudaHwTopo& cuda_hw_topo(int device = 0) noexcept;

/// Resolve full tier defaults for a given hardware topology, settled context, and autotune state.
inline CudaTierDefaults cuda_tier_defaults(const CudaHwTopo& topo, const CudaTierContext& ctx,
                                           bool autotune, bool low_ram_opt_in = false,
                                           int muse_nvfp4_d128_override = -1,
                                           int muse_nvfp4_d128_env = -1) noexcept {
    CudaTierDefaults d{};
    if (!autotune) return d;

    const bool is_win8g_16g = is_cuda_sm120_8g_wddm_16g_tier(topo, ctx, low_ram_opt_in);
    if (is_win8g_16g || is_cuda_sm120_8g_wddm_tier(topo, ctx)) {
        d.win_mirror_default = 0;
        d.win_read_ahead_default = 0;
        d.draft_cache_boost = 2.0f;
        d.bell_spin_backoff = true;
        d.idx_pool_fp16 = true;
        d.idx_pool_fp16_tc = true;
        d.demote_reclaim = true;
        d.vmm_big_pool = true;
        d.stage_rest_coalesce = true;
        d.nvfp4_swiglu_fuse = true;
        d.ple_global_prefetch = ctx.ple_direct;
        d.qsa_pair_nvfp4 = true;
        d.qsa_pair_q8 = true;
        d.stage_lend_decode = true;
        d.q8_tma_bk64 = true;
        d.nvfp4_fast = true;
        d.fast_topp = true;
        d.cuda_moe_agg = true;
        d.cuda_agg_win_outer = 17408;
        d.cuda_agg_ring_stage = 3;
        d.cuda_agg_ring_stage_cap_mib = 192;
        d.cuda_agg_embed_bcast = true;
        d.cuda_agg_defer_save = true;
        d.nvfp4_down_scatter = true;
        d.bell_prearm = true;
        d.draft_graph = true;
        d.dense_q8_requant = true;
        d.cuda_gr_prefill_opt = true;
        d.cpu_nvfp4_avx512 = topo.cpu_has_avx512_vnni;
        d.cpu_iq3_fast_vbmi = topo.cpu_has_avx512_vnni;
        d.cuda_agg_async_stage = true;
        d.qsa_gather_epoch_reuse = true;
        d.host_ram_guard_opt = true;
        d.dense_tc_skip_output_note = true;
        d.gr_q8_down_inject_pair = true;
        d.gr_norm_q8_fused = true;
        d.cuda_moe_iq3s_tc = true;
        d.hc_fp8_gr_opt = ctx.hc_fp8;
        d.hc_fp8_up_tc = ctx.hc_fp8;
        d.ple_win_stride = ctx.ple_direct ? -1 : 0;
        d.partial_writing_chunk = (ctx.batch >= 2 && ctx.kv_block_cache) ? 4096 : 0;
        d.lazy_kv_compact = true;
        d.cuda_canon_wkey = true;
        if (is_win8g_16g) {
            d.cuda_agg_async_return = true;  // Preserved on 16 GiB low-RAM tier; sync return on 32 GiB avoids DDR5 contention & follow() stall.
            d.bulk_pin_mirror = false;  // Strictly OFF on 16 GiB low-RAM tier (zero pinned RAM mirror).
            d.win_pvm_stage = 1;        // Batched PVM (stage_rest + Engine::stage + plan_ahead ascending sort).
            d.win_low_ram_policy = true;
        } else {
            d.bulk_pin_mirror = true;
            d.bulk_pin_hot_rank = true;
            d.direct_bulk_swap = true;
            d.win_persistent_mirror = true;
            d.win_tiered_cold_cache = true;
            d.cuda_gr_planes_mma = true;
            d.wide_fast_n32 = true;
            d.cuda_draft_graph = true;
            d.gpu_topk = true;
            d.cuda_agg_win_outer = 18432;
            d.cuda_moe_kquant_tc = true;
            d.win_read_cached_normal = true;
            d.cuda_agg_async_overlap = true;
            d.cuda_vmm_inplace_resize = true;
            d.bco_cold_prefix_split = true;
            d.cuda_agg_bco = true;
            d.bco_multi_wave = true;
            d.mtp_draft_tier0_rows = 40960;
            d.cuda_bell_fast = true;
            d.auto_ple_direct = ctx.ple_direct;
            d.auto_ple_direct_min_mib = ctx.ple_direct ? 8192 : 0;
            if (!ctx.is_muse_glimmer && !ctx.dump) {
                d.cuda_qsa_pair_nvfp4_f16pv = true;
                d.cuda_qsa_pair_nvfp4_mxf4qk = true;
                d.cuda_qsa_pair_q8_f16pv = true;
                d.cuda_qsa_decoupled_prefill = true;
                d.cuda_qsa_score_l2_cap_mib = 24;
                d.cuda_qsa_bscores_f16acc = true;
                d.cuda_qsa_score_bf16 = true;
                d.cuda_qwen4_lazy_preload = true;
                d.wide_mmvq_cg_smemx = true;
                d.q8_ws_tma_layer_scratch = true;
                d.cuda_f32_small_tf32 = true;
                d.cuda_moe_kquant_tc_ext = true;
                d.cuda_moe_iq2_tc = true;
                if (!ctx.hc_fp8) {
                    d.cuda_agg_win_outer = 32768;
                    d.cuda_agg_bf16_r = true;
                }
            }
        }
        return d;
    }

    if (is_cuda_sm120_96g_linux_tier(topo, ctx)) {
        d.vmm_big_pool = true;
        d.pinned_row_ring_mib = 64;
        d.cuda_gr_planes_mma = true;
        d.q8p_wide_tc = true;
        d.cuda_bf16_wide_gemv = true;
        d.cuda_moe_tiled = true;
        d.cuda_indirect_graph = true;
        d.fast_topp = true;
        d.lazy_kv_compact = true;
        d.cuda_canon_wkey = true;
        d.wide_fast_n32 = true;
        d.gpu_topk = true;
        d.bco_warm_resume = true;
        d.cuda_draft_graph = true;
        d.cuda_step_r64 = !ctx.dump;
        d.cuda_gpu_embed = !ctx.dump && ctx.free_vram_bytes > (uint64_t(512) << 20);
        d.cuda_bf16_tc_decode = true;
        d.cuda_kv_cow = true;
        d.cuda_copy_seq_batch = true;
        d.mtp_bf16_to_q8 = !ctx.dump;
        d.cuda_moe_hybrid_tc = true;
        d.coalesce_warm_unread = true;
        d.cuda_fuse_sh_gate_wide = true;
        d.wide_fast_n64 = true;
        d.cuda_qsa_topk_v2 = true;
        d.cuda_qsa_shared_pfx = true;
        d.cuda_draft_rows_graph = true;
        d.bco_cold_prefix_split = true;
        d.gr_norm_q8_fused = true;
        d.cuda_gr_prefill_opt = true;
        d.qsa_pair_q8 = true;
        d.qsa_pair_nvfp4 = true;
        d.q8_tma_bk64 = true;
        d.align_cache_every = true;
        if (!ctx.dump) {
            d.default_prompt_batch = ctx.is_muse_glimmer ? 4096 : 8192;
        }
        d.nvfp4_swiglu_fuse = true;
        d.nvfp4_down_scatter = true;
        d.nvfp4_gpu_group = true;
        d.cuda_moe_nvfp4_fused_aux = true;
        d.solo_dcut_min_slope = 0.02;
        if (!ctx.is_muse_glimmer) {
            // Disabled by default: eliminates non-F0-measurable TVD distortion on SM120 96G;
            // explicit STRATA_POLY_LEVIATHAN_DCUT=1 opt-in remains supported.
            d.solo_leviathan_dcut = false;
            d.default_solo_prompt_batch = 16384;
            d.cuda_window_full_graph = true;
            d.cuda_shexp_side_overlap = true;
            d.cuda_gdn_mid_chain = true;
            d.prefill_q8_fuse = true;
            d.prefill_bf16_act = true;
            d.nvfp4_scatter_strip = true;
            d.nvfp4_x2_sm120 = true;
            d.q8_ws_tma_bk128 = true;
            d.q8_prefill_grp = 1;
            if (!ctx.dump) {
                d.cuda_bf16_tc_r128 = true;
                d.shared_hn_scratch = true;
                d.cuda_q80_wide_tc = true;
                d.cuda_gdn_ro_wide = true;
                d.cuda_draft_chain_graph = true;
                d.cuda_batch_mtp_wide = true;
                d.cuda_batch_mtp_k_mode = 2;
                d.cuda_step_rmax = 256;
                d.cuda_batch_df2_wide_slots = (ctx.batch >= 4) ? 32 : 0;
                d.idx_pool_fp16_tc = true;  // Activates TC scorer for batch host-KV auto idx_pool_fp16 and explicit STRATA_POLY_IDX_POOL_FP16=1
                d.cuda_batch_hk_flat_prefill = true;
                d.cuda_qsa_decoupled_prefill = true;
                d.cuda_qsa_pair_nvfp4_f16pv = true;
                d.cuda_qsa_pair_nvfp4_mxf4qk = true;
                d.cuda_qsa_bscores_f16acc = true;
                d.cuda_qsa_score_bf16 = true;
                d.cuda_moe_nvfp4 = true;
                d.cuda_moe_kquant_tc = true;
                d.cuda_ul_prefill_drain_decode = true;
                d.cuda_ul_prefill_wave_slots = 4;
                d.cuda_cow_pinned_ring = true;
                d.cuda_compact_idx_save = true;
                if (ctx.kv_block_cache && ctx.batch > 0) {
                    d.cuda_batch_hk_seg = true;
                    d.idx_pool_fp16 = true;
                    d.cuda_hk_regslab_ple_mlock = true;
                }
            }
        }
        if (ctx.is_muse_glimmer && !ctx.dump) {
            d.muse_nvfp4_d128 = true;
            // NVFP4 2-seg CoW/Cascade stay ON iff muse_nvfp4_d128 is effectively ON.
            const bool nv4_eff = !ctx.kv_nvfp4 || resolve_cuda_muse_nvfp4_d128_enabled(
                                                      muse_nvfp4_d128_override,
                                                      muse_nvfp4_d128_env,
                                                      d.muse_nvfp4_d128);
            d.muse_kv_cow = nv4_eff;
            d.muse_cascade_attn = nv4_eff;
            d.muse_fdec_wave_k64 = nv4_eff;
            d.muse_fattn_mxf4qk = nv4_eff;
            d.muse_pack_prefill = true;
            d.muse_wide_fast = true;
            d.fast_head_norm_rope = true;
            d.df2_b16_fast = true;
            d.draft_screen = true;
            d.df2_gpu_embed = ctx.free_vram_bytes > (uint64_t(512) << 20);
            // Global NVFP4 layers dispatch to muse_nvfp4_d128 / q4_attend_nvfp4 and return before
            // flash128_v2, so SWA Q8_0 layers always benefit from v7a_q8 even under --kv nvfp4.
            d.flash128_v2_mode = 1;
            d.nvfp4_prefill_mode = 1;
            d.nvfp4_min_rows = 128;
            d.muse_prompt_batch = ctx.free_vram_bytes > (uint64_t(8) << 30) ? 4096 : 0;
            d.dense_solo_full_piece = true;
            d.nvfp4_keep_scratch = ctx.free_vram_bytes > (uint64_t(4) << 30);
            d.muse_df2_gpu_ring = ctx.free_vram_bytes > (uint64_t(4) << 30);
            d.df2_ctx_cublas = true;
            d.muse_dcut_low_slope = true;
            d.muse_q8_decode_v2 = true;
            // Stage 2 Track P3 C-adaptive gearbox (sm120-96g-linux ONLY):
            // - muse_nvfp4_dense auto-gates via check_nvfp4_dense_eligible() (Q4_K stays 100% byte-identical).
            // - cuda_muse_batch_df2 is gated on nvfp4_dense_on_ (protects Q4_K from SM120-96G-D52) with
            //   bounded C<=8, R<=64 (C=1 solo DF2, C=2..8 BDF2, C>=9 auto-shifts to NVFP4 AR).
            d.muse_nvfp4_dense = true;
            d.cuda_muse_batch_df2 = true;
            d.cuda_muse_batch_df2_nvfp4_only = true;
            d.cuda_muse_batch_df2_max_c = 8;
            d.cuda_muse_batch_df2_max_r = 64;
            d.muse_nvfp4_weight_cache = true;
            // Keep sm121-only switches (nvfp4_no_streamk, nvfp4_gu_tile_n, wide_fast_n64_gt32, cuda_uma_drop)
            // strictly OFF on sm120-96g-linux.
        }
        return d;
    }

    if (is_cuda_sm121_gb10_128g_uma_tier(topo, ctx)) {
        if (ctx.is_muse_glimmer) {
            // Keep GB10 UMA redline/regressive switches strictly OFF (pinned_row_ring_mib,
            // cuda_copy_seq_batch, coalesce_warm_unread, cuda_bf16_tc_decode, cuda_fuse_sh_gate_wide,
            // wide_fast_n64 [SM121-GB10-D11 for ncols <= 32], muse_dcut_low_slope [Gate 0-2A -2.1%]).
            d.fast_topp = true;
            d.lazy_kv_compact = true;
            d.cuda_canon_wkey = true;
            d.wide_fast_n32 = true;
            d.gpu_topk = true;
            d.bco_warm_resume = true;
            d.cuda_draft_graph = true;
            d.cuda_indirect_graph = true;
            d.cuda_gpu_embed = !ctx.dump && ctx.free_vram_bytes > (uint64_t(512) << 20);
            if (!ctx.dump) {
                d.muse_nvfp4_d128 = true;
                const bool nv4_eff = !ctx.kv_nvfp4 || resolve_cuda_muse_nvfp4_d128_enabled(
                                                          muse_nvfp4_d128_override,
                                                          muse_nvfp4_d128_env,
                                                          d.muse_nvfp4_d128);
                d.muse_kv_cow = nv4_eff;
                d.muse_cascade_attn = nv4_eff;
                d.muse_pack_prefill = true;
                d.muse_wide_fast = true;
                d.fast_head_norm_rope = true;
                d.df2_b16_fast = true;
                d.draft_screen = true;
                d.df2_gpu_embed = ctx.free_vram_bytes > (uint64_t(512) << 20);
                // Global NVFP4 layers dispatch to muse_nvfp4_d128 BEFORE flash128_v2, so SWA Q8_0 layers
                // always benefit from v7a_q8 (flash128_v2_mode == 1) even under --kv nvfp4.
                d.flash128_v2_mode = 1;
                d.nvfp4_prefill_mode = 1;
                d.nvfp4_keep_scratch = ctx.free_vram_bytes > (uint64_t(4) << 30);
                d.muse_df2_gpu_ring = ctx.free_vram_bytes > (uint64_t(4) << 30);
                d.df2_ctx_cublas = true;
                d.nvfp4_no_streamk = true;
                d.nvfp4_gu_tile_n = 4096;
                d.nvfp4_min_rows = 128;
                d.muse_prompt_batch = ctx.free_vram_bytes > (uint64_t(8) << 30) ? 4096 : 0;
                d.dense_solo_full_piece = true;
                d.muse_dcut_low_slope = false;
                d.bco_cold_prefix_split = true;
                d.muse_q8_decode_v2 = true;
                d.wide_fast_n64 = false;
                d.wide_fast_n64_gt32 = true;
                d.cuda_uma_drop = true;
                d.cuda_muse_batch_df2 = true;
                d.muse_nvfp4_dense = true;
                d.bco_fuse_first_step = true;
                d.coalesce_wave_stabilize_auto = true;
                d.muse_cascade_wave_align = !ctx.kv_nvfp4;
            }
        } else {
            d.cuda_uma_drop = true;
            d.vmm_big_pool = true;
            d.cuda_gr_planes_mma = true;
            d.q8p_wide_tc = true;
            d.cuda_bf16_wide_gemv = true;
            d.cuda_moe_tiled = true;
            d.cuda_indirect_graph = true;
            d.fast_topp = true;
            d.lazy_kv_compact = true;
            d.cuda_canon_wkey = true;
            d.wide_fast_n32 = true;
            d.wide_fast_n64 = false;            // Explicitly OFF on GB10 (ncols <= 32 regression)
            d.wide_fast_n64_gt32 = true;        // 1-pass 64-col K-quant MMA strictly for ncols > 32
            d.gpu_topk = true;
            d.bco_warm_resume = true;
            d.bco_cold_prefix_split = true;
            d.cuda_draft_graph = true;
            d.cuda_draft_rows_graph = true;
            d.cuda_step_r64 = !ctx.dump;
            d.cuda_gpu_embed = !ctx.dump && ctx.free_vram_bytes > (uint64_t(512) << 20);
            d.cuda_kv_cow = true;
            d.mtp_bf16_to_q8 = !ctx.dump;
            d.cuda_moe_hybrid_tc = true;
            d.cuda_qsa_topk_v2 = true;
            d.cuda_qsa_shared_pfx = true;
            d.draft_screen = !ctx.dump;
            d.align_cache_every = true;
            d.default_prompt_batch = 4096;
            d.default_solo_prompt_batch = 16384;
            d.gr_norm_q8_fused = true;
            d.cuda_gr_prefill_opt = true;
            d.qsa_pair_q8 = true;
            d.qsa_pair_nvfp4 = true;
            d.q8_tma_bk64 = true;
            d.q8_tma_bk64_narrow = true;
            d.prefill_q8_fuse = true;
            d.prefill_bf16_act = true;
            d.nvfp4_swiglu_fuse = true;
            d.nvfp4_down_scatter = true;
            d.nvfp4_scatter_strip = true;
            d.cuda_cpasync_ca = true;
            d.wide_q6k_cpasync = true;
            d.cuda_moe_kquant_nt512 = true;
            d.cuda_bmtp_r64 = !ctx.dump;
            d.cuda_bmtp_gdn_ro = !ctx.dump;
            d.coalesce_warm_unread = true;
            d.pack_head_batch = !ctx.dump;
            d.bco_fuse_first_step = !ctx.dump;
            if (!ctx.dump) {
                d.shared_hn_scratch = true;
                d.cuda_q80_wide_tc = true;
                d.cuda_gdn_ro_wide = true;
                d.cuda_draft_chain_graph = true;
                d.cuda_batch_mtp_wide = true;
                d.cuda_batch_mtp_k_mode = 2;  // kAuto (verified fastest on both UD-Q4_K_XL and RadixArk-NVFP4-Q8D)
                d.cuda_step_rmax = 256;
                d.cuda_batch_df2_wide_slots = (ctx.batch >= 4) ? 32 : 0;
                d.cuda_moe_nvfp4 = true;
                d.cuda_moe_nvfp4_fused_aux = true;
                d.cuda_moe_kquant_tc = true;
                d.nvfp4_x2_sm120 = true;
                d.nvfp4_gpu_group = true;
                d.cuda_qsa_decoupled_prefill = true;
                d.cuda_qsa_score_l2_cap_mib = 24;
                d.cuda_qsa_pair_q8_f16pv = true;
                d.cuda_qsa_pair_nvfp4_f16pv = true;
                d.cuda_qsa_pair_nvfp4_mxf4qk = true;
                d.cuda_qsa_bscores_f16acc = true;
                d.df2_ctx_batch_tc = true;
            }
            // Explicitly OFF on GB10 (measured regressions or neutrals/no-ops on sm_121a 48-SM UMA):
            // pinned_row_ring_mib=0, cuda_copy_seq_batch=false, cuda_bf16_tc_decode=false,
            // cuda_bf16_tc_r128=false, cuda_fuse_sh_gate_wide=false, wide_fast_n64=false,
            // wide_mmvq_cg_smemx=false, cuda_window_full_graph=false, cuda_shexp_side_overlap=false,
            // cuda_gdn_mid_chain=false, cuda_qsa_score_bf16=false, cuda_moe_kquant_tc_ext=false,
            // solo_leviathan_dcut=false, solo_dcut_min_slope=0.0, q8_prefill_grp=0,
            // q8_ws_tma_bk128=false, nvfp4_no_streamk=false, nvfp4_min_rows=0.
        }
        return d;
    }

    if (is_cuda_sm89_24g_linux_resident_tier(topo, ctx)) {
        d.vmm_big_pool = true;
        d.gpu_topk = true;
        d.cuda_gr_planes_mma = true;
        d.bco_warm_resume = true;
        d.lazy_kv_compact = true;
        d.cuda_canon_wkey = true;
        d.fast_topp = true;
        d.cuda_draft_graph = true;
        d.wide_fast_n32 = true;
        d.wide_mmvq_cg_smemx = !ctx.dump;
        d.cuda_q8_ldsm_pipe = !ctx.dump;
        d.cuda_step_r64 = !ctx.dump;
        d.cuda_gr_prefill_opt = true;
        d.dense_tc_skip_output_note = true;
        d.dense_q8_requant = true;
        d.q8p_wide_tc = true;
        d.cuda_bf16_wide_gemv = true;
        d.cuda_kv_cow = true;
        d.cuda_indirect_graph = true;
        d.cuda_copy_seq_batch = true;
        d.cuda_moe_iq3s_tc = true;
        d.coalesce_warm_unread = true;
        d.bco_cold_prefix_split = true;
        if (topo.host_ram_bytes >= (uint64_t(32) << 30)) {
            d.cuda_pinned_park = true;
            d.cuda_pinned_park_mib = 1024;
        }
        if (!ctx.is_muse_glimmer && !ctx.dump) {
            d.nvfp4_gpu_group = true;
            d.nvfp4_down_scatter = true;
            d.nvfp4_swiglu_fuse = true;
            d.cuda_window_full_graph = true;
            d.cuda_shexp_side_overlap = true;
            d.prefill_q8_fuse = true;
            d.prefill_bf16_act = true;
            d.gr_norm_q8_fused = true;
            d.gr_q8_down_inject_pair = true;
            d.default_solo_prompt_batch = 2048;
            d.shared_hn_scratch = true;
            d.coalesce_shared_prefix_bco_auto = true;
            d.qsa_pair_q8 = true;
            d.qsa_pair_nvfp4 = true;
            d.cuda_qsa_topk_v2 = true;
            d.cuda_qsa_decoupled_prefill = true;
            d.cuda_qsa_score_l2_cap_mib = 56;
            d.cuda_batch_df2_wide_slots = (ctx.batch >= 4) ? 16 : 0;
            d.cuda_moe_tiled = (ctx.batch >= 4);
            if (ctx.kv_block_cache && ctx.batch > 0) {
                d.cuda_batch_hk_seg = true;
                d.cuda_batch_hk_slab_pool = true;
                d.cuda_hk_opt_prefill = true;
            }
            d.cuda_qsa_pair_q8_f16pv = true;
            d.cuda_qsa_pair_nvfp4_f16pv = true;
            d.cuda_qsa_bscores_f16acc = true;
            d.cuda_qsa_score_bf16 = true;
            d.cuda_gr_up_mbarrier_overlap = true;
            d.cuda_qwen4_lazy_preload = true;
            d.cuda_moe_kquant_tc = true;
            d.cuda_moe_kquant_tc_ext = true;
            d.cuda_moe_iq2_tc = true;
            d.cuda_step_rmax = (ctx.batch >= 32) ? 256 : 64;
            if (topo.sm_count == 114 && ctx.batch <= 1) {
                d.draft_screen = true;
                d.df2_screen_slice = true;
            }
        }
        if (ctx.is_muse_glimmer && !ctx.dump) {
            d.muse_nvfp4_d128 = true;
            const bool nv4_eff = !ctx.kv_nvfp4 || resolve_cuda_muse_nvfp4_d128_enabled(
                                                      muse_nvfp4_d128_override,
                                                      muse_nvfp4_d128_env,
                                                      d.muse_nvfp4_d128);
            d.muse_kv_cow = nv4_eff;
            d.muse_cascade_attn = nv4_eff;
            d.muse_pack_prefill = true;
            d.muse_wide_fast = true;
            d.fast_head_norm_rope = true;
            d.df2_b16_fast = true;
            d.df2_ctx_batch_tc = true;
            d.draft_screen = true;
            // 24 GiB VRAM guardrail: solo-only and > 3.5 GiB free headroom so 4x64K DF2 saves 721 MiB VRAM.
            d.df2_gpu_embed = (ctx.batch <= 1) && (ctx.free_vram_bytes > (uint64_t(3584) << 20));
            // Global NVFP4 layers dispatch to muse_nvfp4_d128 BEFORE flash128_v2, so SWA Q8_0 layers
            // always benefit from v7a_q8 (flash128_v2_mode == 1) even under --kv nvfp4.
            d.flash128_v2_mode = 1;
            d.muse_q8_decode_v2 = true;
            d.dense_solo_full_piece = true;
            // 24 GiB VRAM guardrails (matching df2_gpu_embed batch <= 1):
            // - cuda_muse_batch_df2 for batch <= 8 only (saves ~1,306 MiB slot rings + graphs at --batch 16).
            // - prompt_batch=2048 for batch <= 4 && > 2 GiB free only (saves ~938 MiB SWA rings + scratch at --batch 8..16).
            d.cuda_muse_batch_df2 = (ctx.batch <= 8);
            d.cuda_muse_co_df2_fair_share = true;
            d.muse_prompt_batch = (ctx.batch <= 4 && ctx.free_vram_bytes > (uint64_t(2) << 30)) ? 2048 : 0;
            d.q8_prefill_grp = 256;
            // Verified killed / zero-extrapolation on sm89-24g (keep strictly OFF/0):
            d.nvfp4_prefill_mode = 0;
            d.nvfp4_keep_scratch = false;
            d.nvfp4_min_rows = 0;
            d.nvfp4_no_streamk = false;
            d.nvfp4_gu_tile_n = 0;
            d.df2_ctx_cublas = false;
            d.muse_df2_gpu_ring = false;
            d.wide_fast_n64 = false;
            d.wide_fast_n64_gt32 = false;
            d.muse_dcut_low_slope = false;
            d.cuda_uma_drop = false;
            d.muse_nvfp4_dense = false;
        }
        return d;
    }

    if (is_cuda_sm89_24g_linux_partial_tier(topo, ctx)) {
        d.vmm_big_pool = true;
        d.bell_spin_backoff = true;
        d.fast_topp = true;
        d.lazy_kv_compact = true;
        d.cuda_canon_wkey = true;
        d.gpu_topk = true;
        d.cuda_gr_planes_mma = true;
        d.cuda_draft_graph = true;
        d.cuda_gr_prefill_opt = true;
        d.q8p_wide_tc = true;
        d.cuda_moe_agg = true;
        d.cuda_moe_kquant_tc = true;
        d.cuda_agg_ring_stage = 3;
        d.cuda_agg_ring_stage_cap_mib = 128;
        d.cuda_agg_win_outer = 32768;
        d.cuda_agg_embed_bcast = true;
        d.cuda_agg_defer_save = true;
        d.bulk_pin_mirror = true;
        d.bulk_pin_hot_rank = true;
        d.direct_bulk_swap = true;
        d.stage_rest_coalesce = true;
        d.partial_writing_chunk = (ctx.batch >= 2 && ctx.kv_block_cache) ? 4096 : 0;
        d.bco_cold_prefix_split = true;
        d.cuda_agg_bco = true;
        d.bco_multi_wave = true;
        d.batch_partial_gdn_ro = true;
        d.bulk_pin_cuda_agg_loan = true;
        d.vram_reserve_cap_mib = (topo.host_ram_bytes >= (uint64_t(48) << 30)) ? 768 : 0;
        if (!ctx.is_muse_glimmer && !ctx.dump) {
            d.nvfp4_gpu_group = true;
            d.nvfp4_down_scatter = true;
            d.nvfp4_swiglu_fuse = true;
            d.cuda_hybrid_cold = true;
            d.cuda_agg_coread_borrow = true;
            d.wide_fast_n32 = (ctx.batch > 0);
            d.cuda_bf16_wide_gemv = (ctx.batch > 0);
            if (ctx.kv_block_cache && ctx.batch > 0) {
                d.cuda_batch_hk_seg = true;
                d.cuda_batch_hk_slab_pool = true;
                d.cuda_hk_opt_prefill = true;
            }
            d.prefill_q8_fuse = true;
            d.prefill_bf16_act = true;
            d.gr_norm_q8_fused = true;
            d.gr_q8_down_inject_pair = true;
            d.draft_graph = true;
            d.dense_q8_requant = true;
            d.dense_tc_skip_output_note = true;
            d.qsa_gather_epoch_reuse = true;
            d.cuda_vmm_inplace_resize = true;
            d.wide_mmvq_cg_smemx = true;
            d.mtp_draft_tier0_rows = 40960;
            d.ple_global_prefetch = ctx.ple_direct;
            d.ple_win_stride = ctx.ple_direct ? -1 : 0;
            d.qsa_pair_q8 = true;
            d.cuda_qsa_pair_q8_f16pv = true;
            d.cuda_qsa_bscores_f16acc = true;
            d.cuda_qsa_score_bf16 = true;
            d.cuda_qsa_decoupled_prefill = true;
            d.cuda_qsa_score_l2_cap_mib = 56;
            d.cuda_qwen4_lazy_preload = true;
            d.cuda_gr_up_mbarrier_overlap = true;
            d.cuda_q8_ldsm_pipe64 = true;
            d.cuda_f32_small_tf32 = true;
            d.cuda_moe_kquant_dn_strip = true;
            d.q8_prefill_grp = 256;
            if (!ctx.hc_fp8) {
                d.cuda_agg_bf16_r = true;
            }
        }
        // Kept strictly OFF on sm89-24g-linux-partial based on hardware measurements:
        // cuda_agg_async_stage / cuda_agg_async_overlap (regresses prefill with pinned bulk mirror),
        // coalesce_warm_unread (regresses multi-turn warm-prefix TTFT), cuda_agg_win_outer=65536
        // (+512 MiB pinned mirror / +1.2 GiB RSS with 0% PP gain vs 32768), and stage_lend_decode /
        // demote_reclaim / idx_pool_fp16 / cuda_gpu_embed / bell_prearm /
        // draft_screen / cuda_qsa_topk_v2 (unverified or regressive on 24 GiB Ada partial-cache;
        // wide_fast_n32 and cuda_bf16_wide_gemv remain OFF for solo ctx.batch==0).
        return d;
    }

    if (is_cuda_sm89_16g_wddm_tier(topo, ctx)) {
        d.win_read_ahead_default = 0;
        d.vmm_big_pool = true;
        d.bell_spin_backoff = true;
        d.fast_topp = true;
        d.lazy_kv_compact = true;
        d.cuda_canon_wkey = true;
        d.gpu_topk = true;
        d.cuda_draft_graph = true;
        d.draft_graph = true;
        d.cuda_gr_planes_mma = true;
        d.q8p_wide_tc = true;
        d.cuda_gr_prefill_opt = true;
        d.dense_q8_requant = true;
        d.dense_tc_skip_output_note = true;
        d.gr_norm_q8_fused = true;
        d.gr_q8_down_inject_pair = true;
        d.qsa_gather_epoch_reuse = true;
        d.stage_rest_coalesce = true;
        d.host_ram_guard_opt = true;
        d.cuda_vmm_inplace_resize = true;
        d.win_read_cached_normal = true;
        d.win_persistent_mirror = true;
        d.cuda_moe_agg = true;
        d.cuda_moe_kquant_tc = true;
        d.cuda_agg_ring_stage = 3;
        d.cuda_agg_ring_stage_cap_mib = 192;
        d.cuda_agg_win_outer = 18432;
        d.cuda_agg_embed_bcast = true;
        d.cuda_agg_defer_save = true;
        d.bco_cold_prefix_split = true;
        d.cuda_agg_bco = true;
        d.bco_multi_wave = true;
        d.partial_writing_chunk = (ctx.batch >= 2 && ctx.kv_block_cache) ? 4096 : 0;
        d.batch_partial_gdn_ro = true;
        d.wide_mmvq_cg_smemx = !ctx.dump;
        d.mtp_draft_tier0_rows = 40960;
        d.auto_ple_direct = ctx.ple_direct;
        d.ple_global_prefetch = ctx.ple_direct;
        d.ple_win_stride = ctx.ple_direct ? -1 : 0;
        d.cpu_nvfp4_avx512 = topo.cpu_has_avx512_vnni;
        d.cuda_bell_fast = true;
        d.bell_prearm = true;
        // Native Ada sm_89 NVFP4 W4A16 Tensor Core prefill, fused Q8/BF16 prefill, QSA FP16-acc PV / decoupled
        // prefill / BF16 score+Top-K, cuBLAS TF32 small F32 prefill, BF16 residual Window-Outer (65536 when
        // !ctx.hc_fp8, 18432 FP32 fallback), gated async return (min_tokens=32768), and selective startup LAZY
        // cubin preload defaults activate strictly when !ctx.is_muse_glimmer && !ctx.dump (Muse-Glimmer stays
        // opt-in-only; --dump stays reference).
        if (!ctx.is_muse_glimmer && !ctx.dump) {
            d.nvfp4_gpu_group = true;
            d.nvfp4_down_scatter = true;
            d.nvfp4_swiglu_fuse = true;
            d.prefill_q8_fuse = true;
            d.prefill_bf16_act = true;
            d.qsa_pair_q8 = true;
            d.qsa_pair_nvfp4 = true;
            d.cuda_qsa_topk_v2 = true;
            d.cuda_qsa_decoupled_prefill = true;
            d.cuda_qsa_score_l2_cap_mib = 24;
            d.cuda_qsa_pair_q8_f16pv = true;
            d.cuda_qsa_pair_nvfp4_f16pv = true;
            d.cuda_qsa_bscores_f16acc = true;
            d.cuda_qsa_score_bf16 = true;
            d.cuda_agg_async_return = true;
            d.cuda_agg_async_return_min_tokens = 32768;
            d.cuda_gr_up_mbarrier_overlap = true;
            d.cuda_qwen4_lazy_preload = true;
            d.cuda_q8_ldsm_pipe64 = true;
            d.cuda_f32_small_tf32 = true;
            if (ctx.batch >= 2) {
                d.cuda_batch_mtp_auto = true;
                // Strictly 1-step Batch-MTP (cuda_batch_mtp_k_mode stays 0 on partial-cache 16G WDDM).
            }
            if (!ctx.hc_fp8) {
                d.cuda_agg_win_outer = 65536;
                d.cuda_agg_bf16_r = true;
            }
        }
        // win_persistent_mirror=true auto-promotes the persistent Direct I/O host mirror when
        // outside_bytes <= 10 GiB within the 12 GiB WDDM ceiling on 32 GiB hosts with zero OOM/RAM trim.
        // Kept strictly OFF/legacy on sm89-16g-wddm-32g based on hardware measurements:
        // win_mirror_default=-1, bulk_pin_mirror=false, bulk_pin_hot_rank=false, and direct_bulk_swap=false
        // (Direct I/O mirror covers all cold experts without triggering Windows 32 GiB host-RAM trim;
        // bulk_pin_mirror regressed cold decode and triggered trim, and direct_bulk_swap gates on bulk_pin_mirror),
        // cuda_window_full_graph and cuda_shexp_side_overlap (resident-only on sm89-24g-linux),
        // cuda_agg_async_stage/overlap, stage_lend_decode, demote_reclaim, wide_fast_n32, idx_pool_fp16/tc,
        // draft_cache_boost, q8_prefill_grp, q8_tma_bk64, vram_reserve_cap_mib.
        return d;
    }

    if (is_cuda_sm89_16g_wddm_muse_resident_tier(topo, ctx)) {
        d.vmm_big_pool = true;
        d.gpu_topk = true;
        d.fast_topp = true;
        d.lazy_kv_compact = true;
        d.cuda_canon_wkey = true;
        d.cuda_draft_graph = true;
        d.cuda_indirect_graph = true;
        d.cuda_copy_seq_batch = true;
        d.dense_tc_skip_output_note = true;
        d.dense_q8_requant = true;
        d.q8_prefill_grp = 256;
        d.q8p_wide_tc = true;
        d.cuda_q8_ldsm_pipe = true;
        d.cuda_bf16_wide_gemv = true;
        d.wide_mmvq_cg_smemx = true;
        d.wide_fast_n32 = true;
        d.muse_wide_fast = true;
        d.muse_nvfp4_d128 = true;
        const bool nv4_eff = !ctx.kv_nvfp4 || resolve_cuda_muse_nvfp4_d128_enabled(
                                                  muse_nvfp4_d128_override,
                                                  muse_nvfp4_d128_env,
                                                  d.muse_nvfp4_d128);
        d.muse_kv_cow = nv4_eff;
        d.muse_cascade_attn = nv4_eff;
        d.muse_pack_prefill = true;
        d.fast_head_norm_rope = true;
        d.df2_b16_fast = true;
        d.df2_ctx_batch_tc = true;
        d.flash128_v2_mode = 1;
        d.muse_q8_decode_v2 = true;
        d.dense_solo_full_piece = true;
        // Strict 16 GiB WDDM VRAM guardrails:
        // 400.8 MiB 2-bit shortlist table requires > 2.5 GiB settled free VRAM here, and stays ON after
        // load via reconcile_cuda_sm89_16g_wddm_muse_draft_screen() whenever early post-weight headroom
        // cleared 4.25 GiB (GSQ-RCO-IQ3_XXS clean & under 1 GiB Pole 4 hog); tighter UD-Q3_K_XL and
        // deeper hogs stay OFF.
        d.draft_screen = (ctx.free_vram_bytes > (uint64_t(2560) << 20));
        d.df2_gpu_embed = false;
        d.cuda_gpu_embed = false;
        d.muse_prompt_batch = 0;
        d.cuda_muse_batch_df2 = false;
        d.vram_reserve_cap_mib = 0;
        d.nvfp4_prefill_mode = 0;
        d.muse_nvfp4_dense = false;
        return d;
    }

    return d;
}

/// Pre-load estimator for whether a model's GPU-resident weights will exceed available VRAM.
/// - On Windows WDDM, early partial-cache defaults (including alloc-latched idx_pool_fp16) activate when
///   this returns true, so avoid stacking redundant DWM headroom on top of `free_vram_bytes` + `vram_reserve_bytes`:
///   subtract only `max(256 MiB, vram_reserve_bytes)` (matching fill_expert_cache()'s hard reserve floor) so small
///   models that fit `all_cached` do not false-positive into partial-cache early defaults.
/// - On Linux (non-WDDM), `partial_cache_expected == true` is the fail-safe direction (withholding resident-only
///   early defaults on 24 GiB SM89), so keep conservative allocator/KV headroom `max(2 GiB, total/6) + reserve`.
inline bool estimate_partial_cache_expected(const CudaHwTopo& topo, uint64_t gpu_weight_bytes,
                                            uint64_t free_vram_bytes, uint64_t vram_reserve_bytes,
                                            int expert_cap = -1, uint64_t total_moe_experts = 0) noexcept {
    if (expert_cap >= 0 && total_moe_experts > 0 && static_cast<uint64_t>(expert_cap) < total_moe_experts) {
        return true;
    }
    if (gpu_weight_bytes == 0 || topo.total_vram_bytes == 0) return false;
    const uint64_t avail =
        (free_vram_bytes > 0 && free_vram_bytes < topo.total_vram_bytes) ? free_vram_bytes : topo.total_vram_bytes;
    const uint64_t max_u64 = ~uint64_t(0);
    uint64_t total_reserve = 0;
    if (topo.is_windows && topo.is_wddm) {
        const uint64_t min_reserve = uint64_t(256) << 20;  // 256 MiB hard floor of fill_expert_cache()
        total_reserve = vram_reserve_bytes > min_reserve ? vram_reserve_bytes : min_reserve;
    } else {
        const uint64_t min_h = uint64_t(2) << 30;          // 2.0 GiB
        const uint64_t frac_h = topo.total_vram_bytes / 6u;
        const uint64_t headroom = frac_h > min_h ? frac_h : min_h;
        total_reserve =
            (vram_reserve_bytes > max_u64 - headroom) ? max_u64 : (headroom + vram_reserve_bytes);
    }
    const uint64_t budget = (avail > total_reserve) ? (avail - total_reserve) : 0;
    return gpu_weight_bytes > budget;
}

/// Resolve early pre-allocation tier defaults before all_cached() is finalized.
/// `allow_early_mtp_q8` gates irreversible load-time MTP BF16->Q8_0 conversion on verified preconditions
/// (e.g. `gpu_experts && !dump && no STRATA_GPU_EXPERTS cap && expert_count present`).
inline CudaTierDefaults cuda_tier_defaults_early(const CudaHwTopo& topo, bool split, bool partial_cache_expected,
                                                 bool autotune, bool allow_early_mtp_q8 = true,
                                                 bool low_ram_opt_in = false,
                                                 bool is_muse_glimmer = false, bool kv_nvfp4 = false,
                                                 bool dump = false, int muse_nvfp4_d128_override = -1,
                                                 int muse_nvfp4_d128_env = -1, int batch = 0,
                                                 bool kv_block_cache = false,
                                                 uint64_t early_post_weight_free_bytes = 0) noexcept {
    CudaTierDefaults d{};
    if (!autotune) return d;

    const bool is_win8g_16g_early = is_cuda_sm120_8g_wddm_16g_early(topo, split, partial_cache_expected, low_ram_opt_in);
    if (is_win8g_16g_early || is_cuda_sm120_8g_wddm_early(topo, split, partial_cache_expected)) {
        d.win_mirror_default = 0;
        d.win_read_ahead_default = 0;
        d.draft_cache_boost = 2.0f;
        d.idx_pool_fp16 = true;
        d.idx_pool_fp16_tc = true;
        d.demote_reclaim = true;
        d.vmm_big_pool = true;
        d.ple_global_prefetch = true;  // Call sites still gate on ple_direct_.
        d.stage_lend_decode = true;
        d.nvfp4_fast = true;
        d.dense_tc_skip_output_note = true;
        d.gr_norm_q8_fused = true;
        d.hc_fp8_gr_opt = true;        // Call site still gates on hc_fp8_active().
        d.win_low_ram_policy = is_win8g_16g_early;
        if (!is_win8g_16g_early) {
            d.auto_ple_direct = true;
            d.auto_ple_direct_min_mib = 8192;
        }
        return d;
    }

    if (is_cuda_sm120_96g_linux_early(topo, split, partial_cache_expected)) {
        d.vmm_big_pool = true;
        d.mtp_bf16_to_q8 = allow_early_mtp_q8;
        d.cuda_kv_cow = true;
        d.gr_norm_q8_fused = true;
        d.align_cache_every = true;
        if (!dump) {
            d.default_prompt_batch = is_muse_glimmer ? 4096 : 8192;
        }
        if (!is_muse_glimmer) {
            d.default_solo_prompt_batch = 16384;
            if (!dump) {
                d.cuda_bf16_tc_r128 = true;
                d.shared_hn_scratch = true;
                d.cuda_batch_mtp_wide = true;
                d.cuda_batch_mtp_k_mode = 2;
                d.cuda_step_rmax = 256;
                d.cuda_batch_df2_wide_slots = (batch >= 4) ? 32 : 0;
                d.idx_pool_fp16_tc = true;  // Activates TC scorer latch for batch host-KV auto idx_pool_fp16 and explicit STRATA_POLY_IDX_POOL_FP16=1
                if (kv_block_cache && batch > 0) {
                    d.idx_pool_fp16 = true;
                }
                d.cuda_batch_hk_flat_prefill = true;
                d.cuda_moe_nvfp4 = true;
                d.cuda_compact_idx_save = true;
                if (batch > 0) {
                    d.cuda_hk_regslab_ple_mlock = true;
                }
            }
        }
        if (is_muse_glimmer && !dump) {
            d.muse_nvfp4_d128 = true;
            const bool nv4_eff = !kv_nvfp4 || resolve_cuda_muse_nvfp4_d128_enabled(
                                                  muse_nvfp4_d128_override,
                                                  muse_nvfp4_d128_env,
                                                  d.muse_nvfp4_d128);
            d.muse_kv_cow = nv4_eff;
            d.nvfp4_prefill_mode = 1;
            d.nvfp4_min_rows = 128;
            d.muse_prompt_batch = 4096;  // Needed before Engine::load() alloc() sizes buf_rows_ (gated on >8 GiB free).
            d.df2_b16_fast = true;
            d.draft_screen = true;
            d.muse_wide_fast = true;
            d.wide_fast_n32 = true;  // Ensures DFlash2::prepare() captures identical wide_mmvq::run() graph (ncols=2..16).
            d.muse_nvfp4_dense = true;
            d.cuda_muse_batch_df2 = true;
            d.cuda_muse_batch_df2_nvfp4_only = true;
            d.cuda_muse_batch_df2_max_c = 8;
            d.cuda_muse_batch_df2_max_r = 64;
        }
        return d;
    }

    if (is_cuda_sm121_gb10_128g_uma_early(topo, split, partial_cache_expected, is_muse_glimmer)) {
        if (is_muse_glimmer) {
            if (!dump) {
                d.muse_nvfp4_d128 = true;
                const bool nv4_eff = !kv_nvfp4 || resolve_cuda_muse_nvfp4_d128_enabled(
                                                      muse_nvfp4_d128_override,
                                                      muse_nvfp4_d128_env,
                                                      d.muse_nvfp4_d128);
                d.muse_kv_cow = nv4_eff;
                d.nvfp4_prefill_mode = 1;
                d.nvfp4_no_streamk = true;
                d.nvfp4_gu_tile_n = 4096;
                d.nvfp4_min_rows = 128;
                d.muse_prompt_batch = 4096;
                d.cuda_uma_drop = true;
                d.cuda_muse_batch_df2 = true;
                d.muse_nvfp4_dense = true;
                d.df2_b16_fast = true;
                d.draft_screen = true;
                d.muse_wide_fast = true;
                d.wide_fast_n32 = true;  // Ensures DFlash2::prepare() captures identical wide_mmvq::run() graph (ncols=2..16).
            }
        } else {
            d.cuda_uma_drop = true;
            d.vmm_big_pool = true;
            d.cuda_kv_cow = true;
            d.draft_screen = !dump;
            d.mtp_bf16_to_q8 = allow_early_mtp_q8;
            d.gr_norm_q8_fused = true;
            d.align_cache_every = true;
            d.default_prompt_batch = 4096;
            d.default_solo_prompt_batch = 16384;
            if (!dump) {
                d.shared_hn_scratch = true;
                d.cuda_batch_mtp_wide = true;
                d.cuda_batch_mtp_k_mode = 2;
                d.cuda_step_rmax = 256;
                d.cuda_batch_df2_wide_slots = (batch >= 4) ? 32 : 0;
                d.cuda_moe_nvfp4 = true;
            }
        }
        return d;
    }

    if (is_cuda_sm89_24g_linux_early(topo, split)) {
        d.vmm_big_pool = true;
        if (!is_muse_glimmer && !dump) {
            d.dense_tc_skip_output_note = true;
            d.prefill_q8_fuse = true;
            d.prefill_bf16_act = true;
            d.gr_norm_q8_fused = true;
            d.gr_q8_down_inject_pair = true;
            if (allow_early_mtp_q8) {
                d.default_solo_prompt_batch = 2048;
            }
            if (partial_cache_expected) {
                d.ple_global_prefetch = true;  // Call sites still gate on ple_direct_.
                if (kv_block_cache && batch > 0) {
                    d.cuda_batch_hk_seg = true;
                    d.cuda_batch_hk_slab_pool = true;
                    d.cuda_hk_opt_prefill = true;
                }
            }
        }
        if (!partial_cache_expected) {
            d.dense_tc_skip_output_note = true;
            d.cuda_kv_cow = true;
            if (!is_muse_glimmer && !dump) {
                d.shared_hn_scratch = true;
                d.cuda_batch_df2_wide_slots = (batch >= 4) ? 16 : 0;
                if (kv_block_cache && batch > 0) {
                    d.cuda_batch_hk_seg = true;
                    d.cuda_batch_hk_slab_pool = true;
                    d.cuda_hk_opt_prefill = true;
                }
                d.cuda_step_rmax = (batch >= 32) ? 256 : 64;
            }
            if (is_muse_glimmer && !dump) {
                d.muse_nvfp4_d128 = true;
                const bool nv4_eff = !kv_nvfp4 || resolve_cuda_muse_nvfp4_d128_enabled(
                                                      muse_nvfp4_d128_override,
                                                      muse_nvfp4_d128_env,
                                                      d.muse_nvfp4_d128);
                d.muse_kv_cow = nv4_eff;
                d.df2_b16_fast = true;
                d.df2_ctx_batch_tc = true;
                d.draft_screen = true;
                d.muse_wide_fast = true;
                d.wide_fast_n32 = true;  // Ensures DFlash2::prepare() captures identical wide_mmvq::run() graph.
                d.wide_mmvq_cg_smemx = true;  // Ensures DFlash2::prepare() captures cg_smemx wide_mmvq graph.
                d.muse_prompt_batch = (batch <= 4) ? 2048 : 0;
                d.cuda_muse_batch_df2 = (batch <= 8);
                d.nvfp4_prefill_mode = 0;
            }
        } else if (topo.host_ram_bytes >= (uint64_t(48) << 30)) {
            d.vram_reserve_cap_mib = 768;
        }
        return d;
    }

    if (is_cuda_sm89_16g_wddm_early(topo, split, partial_cache_expected)) {
        d.win_read_ahead_default = 0;
        d.vmm_big_pool = true;
        d.dense_tc_skip_output_note = true;
        d.gr_norm_q8_fused = true;
        d.auto_ple_direct = true;
        d.ple_global_prefetch = true;  // Call sites still gate on ple_direct_.
        if (!is_muse_glimmer && !dump) {
            d.prefill_q8_fuse = true;
            d.prefill_bf16_act = true;
            if (batch >= 2) {
                d.cuda_batch_mtp_auto = true;
            }
        }
        return d;
    }

    if (is_cuda_sm89_16g_wddm_muse_resident_early(topo, split, partial_cache_expected, is_muse_glimmer, dump)) {
        d.vmm_big_pool = true;
        d.dense_tc_skip_output_note = true;
        d.muse_nvfp4_d128 = true;
        const bool nv4_eff = !kv_nvfp4 || resolve_cuda_muse_nvfp4_d128_enabled(
                                              muse_nvfp4_d128_override,
                                              muse_nvfp4_d128_env,
                                              d.muse_nvfp4_d128);
        d.muse_kv_cow = nv4_eff;
        d.df2_b16_fast = true;
        d.df2_ctx_batch_tc = true;
        d.muse_wide_fast = true;
        d.wide_fast_n32 = true;
        d.wide_mmvq_cg_smemx = true;
        d.nvfp4_prefill_mode = 0;
        // 4.25 GiB post-weight free VRAM floor: on RTX 4060 Ti 16G WDDM, GSQ-RCO-IQ3_XXS has ~5.3 GiB
        // post-weight clean / ~4.3 GiB under a 1 GiB DXGI hog (both active with 0 OOM at 64K ctx),
        // while tighter UD-Q3_K_XL (~1.9 GiB) and deeper hogs stay OFF.
        d.draft_screen = (early_post_weight_free_bytes > (uint64_t(4352) << 20));
        return d;
    }

    return d;
}

/// Human-readable tier profile label: "off", "sm120-8g-wddm-16g", "sm120-8g-wddm-32g", "sm120-96g-linux",
/// "sm121-gb10-128g-uma", "sm89-24g-linux-resident", "sm89-24g-linux-partial", "sm89-16g-wddm-32g",
/// "sm89-16g-wddm-muse", or "baseline".
inline const char* cuda_tier_profile_name(const CudaHwTopo& topo, const CudaTierContext& ctx,
                                          bool autotune, bool low_ram_opt_in = false) noexcept {
    if (!autotune) return "off";
    if (is_cuda_sm120_8g_wddm_16g_tier(topo, ctx, low_ram_opt_in)) return "sm120-8g-wddm-16g";
    if (is_cuda_sm120_8g_wddm_tier(topo, ctx)) return "sm120-8g-wddm-32g";
    if (is_cuda_sm120_96g_linux_tier(topo, ctx)) return "sm120-96g-linux";
    if (is_cuda_sm121_gb10_128g_uma_tier(topo, ctx)) return "sm121-gb10-128g-uma";
    if (is_cuda_sm89_24g_linux_resident_tier(topo, ctx)) return "sm89-24g-linux-resident";
    if (is_cuda_sm89_24g_linux_partial_tier(topo, ctx)) return "sm89-24g-linux-partial";
    if (is_cuda_sm89_16g_wddm_tier(topo, ctx)) return "sm89-16g-wddm-32g";
    if (is_cuda_sm89_16g_wddm_muse_resident_tier(topo, ctx)) return "sm89-16g-wddm-muse";
    return "baseline";
}

// ---- Cross-feature static prerequisite / mutual-exclusion helpers ----
// (cuda_step_r64_excluded_by_companions lives in cuda_tier_query.hpp.)

/// True iff auto idx_pool_fp16 (unset env, tier default ON) is excluded because STRATA_POLY_IDX_POOL_FP16_TC
/// was explicitly disabled via env (preventing a 5x slower SIMT FP16 fallback).
inline bool cuda_idx_pool_fp16_excluded_by_tc(const char* fp16_env, const char* tc_env,
                                              bool tier_default) noexcept {
    if (!tier_default) return false;
    if (fp16_env && *fp16_env) return false;
    return tc_env != nullptr && tc_env[0] != '\0' && !(tc_env[0] == '1' && tc_env[1] == '\0');
}

/// True iff auto idx_pool_fp16 (unset env, tier default ON) is excluded because explicit
/// STRATA_POLY_CUDA_KV_COW=1 was requested. 2-segment KV CoW with FP16 idx_pool is supported
/// opt-in (STRATA_POLY_IDX_POOL_FP16=1 + STRATA_POLY_CUDA_KV_COW=1), but auto-promotion stays
/// conservatively excluded until per-tier default validation completes.
inline bool cuda_idx_pool_fp16_excluded_by_kv_cow(const char* fp16_env, const char* kv_cow_env,
                                                  bool tier_default) noexcept {
    if (!tier_default) return false;
    if (fp16_env && *fp16_env) return false;
    return kv_cow_env != nullptr && kv_cow_env[0] == '1' && kv_cow_env[1] == '\0';
}

/// Pure resolver for STRATA_POLY_IDX_POOL_FP16:
/// - Explicit STRATA_POLY_IDX_POOL_FP16 wins (v[0] == '1' -> true, any other non-empty -> false).
/// - When unset (auto), yields to explicit STRATA_POLY_IDX_POOL_FP16_TC=0 (avoid 5x slower SIMT fallback)
///   and explicit STRATA_POLY_CUDA_KV_COW=1 (2-segment CoW+FP16 is supported opt-in only; auto-promotion
///   stays conservatively excluded until per-tier default validation completes).
inline bool resolve_cuda_idx_pool_fp16_enabled(const char* fp16_env, const char* tc_env,
                                               const char* kv_cow_env, bool tier_default) noexcept {
    if (fp16_env && *fp16_env) return fp16_env[0] == '1';
    if (cuda_idx_pool_fp16_excluded_by_tc(fp16_env, tc_env, tier_default)) return false;
    if (cuda_idx_pool_fp16_excluded_by_kv_cow(fp16_env, kv_cow_env, tier_default)) return false;
    return tier_default;
}

/// Dynamic runtime helper for auto-promoted idx_pool_fp16 (called when STRATA_POLY_IDX_POOL_FP16 is unset).
/// Dynamically reads STRATA_POLY_IDX_POOL_FP16_TC and STRATA_POLY_CUDA_KV_COW (never static-cached) so
/// multi-Engine sessions and ScopedEnv tests observe live overrides without stale poisoning.
inline bool resolve_cuda_idx_pool_fp16_auto_env(bool tier_default) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    static constexpr const char* kTcEnv = "STRATA_POLY_IDX_POOL_FP16_TC";
    static constexpr const char* kKvCowEnv = "STRATA_POLY_CUDA_KV_COW";
    return resolve_cuda_idx_pool_fp16_enabled(nullptr, std::getenv(kTcEnv), std::getenv(kKvCowEnv), tier_default);
#else
    (void) tier_default;
    return false;
#endif
}

/// Pure resolver for STRATA_POLY_IDX_POOL_FP16_TC:
/// - Explicit STRATA_POLY_IDX_POOL_FP16_TC wins ("1" -> true, any other non-empty -> false).
/// - When unset (auto), stays enabled if either `tier_default` OR an alloc-time FP16+TC latch (`latched_tc`)
///   is true so an early=true -> final=baseline transition never drops FP16 QSA to SIMT.
inline bool resolve_cuda_idx_pool_fp16_tc_enabled(const char* tc_env, bool tier_default,
                                                  bool latched_tc = false) noexcept {
    if (tc_env && *tc_env) return tc_env[0] == '1' && tc_env[1] == '\0';
    return tier_default || latched_tc;
}

/// True iff alloc_caches() should latch auto-promoted idx_pool_fp16_tc (only when FP16 pool is latched
/// AND STRATA_POLY_IDX_POOL_FP16_TC is unset AND the active tier auto-promoted TC, so explicit TC=1
/// never leaks into process-global active_cuda_tier_defaults() across engines or autotune=0).
inline bool should_latch_auto_idx_pool_fp16_tc(bool fp16_latched, const char* tc_env,
                                               bool tier_tc_default) noexcept {
    return fp16_latched && !(tc_env && *tc_env) && tier_tc_default;
}

/// Reconcile settled tier defaults with an early alloc_caches() FP16+TC latch so an early=true -> final=baseline
/// transition on 8 GiB WDDM keeps `idx_pool_fp16_tc` enabled (preventing 5x slower SIMT FP16 QSA fallback).
/// Explicit STRATA_POLY_IDX_POOL_FP16_TC=0 still wins at dispatch.
inline void reconcile_latched_idx_pool_fp16_tc(CudaTierDefaults& settled, bool latched_fp16_tc) noexcept {
    if (latched_fp16_tc) settled.idx_pool_fp16_tc = true;
}

/// Symmetrically reconcile settled `draft_screen` on `sm89-16g-wddm-muse` with early pre-load latching:
/// - `true -> true`: preserves `draft_screen` after DFlash2 + KV cache allocation lowers settled
///   `ctx.free_vram_bytes` below 2560 MiB (including under a 1 GiB Pole 4 DXGI hog), keeping settled
///   `active_cuda_tier_defaults().draft_screen` aligned with the allocated 400.8 MiB 2-bit shortlist table.
/// - `false -> false`: if early load withheld `draft_screen` so `DFlash2` skipped the shortlist table,
///   settled defaults must not falsely report `draft_screen` active even if settled free VRAM rises above
///   2560 MiB (e.g. after an external hog exits mid-load).
/// Non-matching tiers and contexts are left untouched.
inline void reconcile_cuda_sm89_16g_wddm_muse_draft_screen(CudaTierDefaults& settled, const CudaHwTopo& topo,
                                                           const CudaTierContext& ctx,
                                                           bool early_draft_screen) noexcept {
    if (is_cuda_sm89_16g_wddm_muse_resident_tier(topo, ctx)) {
        settled.draft_screen = early_draft_screen;
    }
}

/// Disable persistent NVFP4 weight cache whenever an explicit --max-vram-mib cap is active,
/// since physical GPU VRAM and cudaMemGetInfo() do not reflect the soft process cap.
inline void reconcile_muse_nvfp4_weight_cache_cap(CudaTierDefaults& d, uint64_t max_vram_bytes) noexcept {
    if (max_vram_bytes > 0) d.muse_nvfp4_weight_cache = false;
}

/// Pure tri-state resolver for STRATA_POLY_CUDA_DRAFT_GRAPH (matches Qwen4::cuda_draft_graph_enabled()):
/// non-empty env wins (exact "1" -> true, else false); unset/empty falls back to `tier_default`.
constexpr bool resolve_cuda_draft_graph_enabled(const char* raw_env, bool tier_default) noexcept {
    if (raw_env && *raw_env) return raw_env[0] == '1' && raw_env[1] == '\0';
    return tier_default;
}

/// Pure tri-state resolver for STRATA_POLY_QSA_SHARED_PFX:
/// - Explicit non-empty env wins ("1"/"true"/"yes"/"on", ASCII case-insensitive -> true, else false).
/// - When unset/empty, falls back to `tier_default`.
inline bool resolve_cuda_qsa_shared_pfx_enabled(const char* raw_env, bool tier_default) noexcept {
    const int env = parse_optional_bool_str(raw_env);
    if (env >= 0) return env != 0;
    return tier_default;
}

/// Pure tri-state word-bool env parser shared by CUDA tier resolvers:
/// Trims ASCII whitespace; case-insensitive "1"/"true"/"yes"/"on" -> true,
/// "0"/"false"/"no"/"off" -> false; nullptr, empty/whitespace-only, or unrecognized tokens
/// (including "auto") fall back to `default_val`.
inline bool resolve_cuda_word_bool_env(const char* env_raw, bool default_val) noexcept {
    if (!env_raw) return default_val;
    auto is_ws = [](unsigned char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
    };
    const char* p = env_raw;
    while (*p && is_ws(static_cast<unsigned char>(*p))) ++p;
    const char* end = p + std::strlen(p);
    while (end > p && is_ws(static_cast<unsigned char>(end[-1]))) --end;
    const size_t n = static_cast<size_t>(end - p);
    if (n == 0 || n > 5) return default_val;
    char buf[6] = {};
    for (size_t i = 0; i < n; ++i) {
        unsigned char ch = static_cast<unsigned char>(p[i]);
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<unsigned char>(ch - 'A' + 'a');
        buf[i] = static_cast<char>(ch);
    }
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 || std::strcmp(buf, "yes") == 0 ||
        std::strcmp(buf, "on") == 0) {
        return true;
    }
    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "false") == 0 || std::strcmp(buf, "no") == 0 ||
        std::strcmp(buf, "off") == 0) {
        return false;
    }
    return default_val;
}

/// Pure tri-state resolver for STRATA_POLY_BCO_COLD_PREFIX_SPLIT:
/// Trims ASCII whitespace (matching parse_bco_cold_prefix_split_env); explicit ASCII case-insensitive
/// "1"/"true"/"yes"/"on" -> true, "0"/"false"/"no"/"off" -> false; unset, empty/whitespace-only,
/// or unrecognized tokens fall back to `defaults.bco_cold_prefix_split`.
inline bool cuda_bco_cold_prefix_split_enabled_for_env(const char* env_raw,
                                                       const CudaTierDefaults& defaults) noexcept {
    return resolve_cuda_word_bool_env(env_raw, defaults.bco_cold_prefix_split);
}

/// Pure tri-state resolver for STRATA_POLY_CUDA_COW_PINNED_RING:
/// explicit "0"/"false"/"no"/"off" -> false, explicit "1"/"true"/"yes"/"on" -> true,
/// unset/empty/whitespace/"auto"/unrecognized -> `tier_default`.
inline bool resolve_cuda_cow_pinned_ring_enabled(const char* env_val, bool tier_default) noexcept {
    return resolve_cuda_word_bool_env(env_val, tier_default);
}

/// Pure tri-state resolver for STRATA_POLY_COMPACT_IDX_SAVE:
/// Explicit ASCII case-insensitive "1"/"true"/"yes"/"on" -> true, "0"/"false"/"no"/"off" -> false;
/// unset, empty/whitespace-only, "auto", or unrecognized tokens fall back to `tier_default`.
inline bool resolve_cuda_compact_idx_save_enabled(const char* env_val, bool tier_default) noexcept {
    return resolve_cuda_word_bool_env(env_val, tier_default);
}

/// True iff auto cuda_draft_rows_graph (unset env, tier default ON) is excluded because
/// STRATA_POLY_CUDA_INDIRECT_GRAPH was explicitly disabled via env (anything other than exact "1").
inline bool cuda_draft_rows_graph_excluded_by_indirect(const char* draft_rows_env,
                                                       const char* indirect_env,
                                                       bool tier_default) noexcept {
    if (!tier_default) return false;
    if (draft_rows_env && *draft_rows_env) return false;
    return indirect_env != nullptr && indirect_env[0] != '\0' &&
           !(indirect_env[0] == '1' && indirect_env[1] == '\0');
}

/// Pure resolver for the default (non-explicit-MIB) PinnedParkPool host arena cap in MiB:
/// - `default_budget_mib <= 0` always returns 0 (zero-conversation-cache runs allocate 0 B).
/// - Legacy default is `min(default_budget_mib, 4096)`.
/// - When `park_env` is unset/empty (activated via tier autotune) and `tier_mib > 0`, caps to `min(cap, tier_mib)`.
/// - When `park_env` is explicitly set (e.g. STRATA_POLY_CUDA_PINNED_PARK=1), preserves the legacy cap unchanged.
inline int64_t resolve_cuda_pinned_park_default_mib(int64_t default_budget_mib, const char* park_env,
                                                    int tier_mib) noexcept {
    if (default_budget_mib <= 0) return 0;
    int64_t cap = default_budget_mib < 4096 ? default_budget_mib : 4096;
    if ((!park_env || !*park_env) && tier_mib > 0 && tier_mib < cap) {
        cap = tier_mib;
    }
    return cap;
}

/// Runtime env wrappers for static exclusion telemetry (name table avoids duplicate settings-register reads).
inline bool cuda_draft_rows_graph_excluded_by_indirect_env(const CudaTierDefaults& d) noexcept {
    static constexpr const char* kDraftRows = "STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH";
    static constexpr const char* kIndirect = "STRATA_POLY_CUDA_INDIRECT_GRAPH";
    return cuda_draft_rows_graph_excluded_by_indirect(std::getenv(kDraftRows), std::getenv(kIndirect),
                                                      d.cuda_draft_rows_graph);
}
inline bool cuda_step_r64_excluded_by_companions_env(const CudaTierDefaults& d) noexcept {
    static constexpr const char* kStep = "STRATA_POLY_CUDA_STEP_R64";
    static constexpr const char* kGr = "STRATA_POLY_CUDA_GR_PLANES_MMA";
    static constexpr const char* kQ8p = "STRATA_POLY_Q8P_WIDE_TC";
    static constexpr const char* kBf16 = "STRATA_POLY_CUDA_BF16_WIDE_GEMV";
    return cuda_step_r64_excluded_by_companions(std::getenv(kStep), std::getenv(kGr), std::getenv(kQ8p),
                                                std::getenv(kBf16), d.cuda_step_r64);
}

inline bool cuda_idx_pool_fp16_excluded_by_tc_env(const CudaTierDefaults& d) noexcept {
    static constexpr const char* kFp16 = "STRATA_POLY_IDX_POOL_FP16";
    static constexpr const char* kTc = "STRATA_POLY_IDX_POOL_FP16_TC";
    return cuda_idx_pool_fp16_excluded_by_tc(std::getenv(kFp16), std::getenv(kTc), d.idx_pool_fp16);
}

inline bool cuda_idx_pool_fp16_excluded_by_kv_cow_env(const CudaTierDefaults& d) noexcept {
    static constexpr const char* kFp16 = "STRATA_POLY_IDX_POOL_FP16";
    static constexpr const char* kKvCow = "STRATA_POLY_CUDA_KV_COW";
    return cuda_idx_pool_fp16_excluded_by_kv_cow(std::getenv(kFp16), std::getenv(kKvCow), d.idx_pool_fp16);
}

/// Format comma-separated list of newly auto-promoted precision-affecting CUDA switches active in `d`
/// (excluding pre-Phase-4 baseline `nvfp4_fast`, any switch excluded by cross-feature guards, and any
/// switch explicitly rolled back via environment). Returns "" when none are active.
/// Uses a static name table + injectable `env_lookup` so tests are deterministic and settings-register stays 0-diff.
template <class EnvLookup>
inline std::string format_cuda_tier_precision_switches(const CudaTierDefaults& d, EnvLookup&& env_lookup) {
    static constexpr const char* kFp16Env = "STRATA_POLY_IDX_POOL_FP16";
    static constexpr const char* kTcEnv = "STRATA_POLY_IDX_POOL_FP16_TC";
    static constexpr const char* kKvCowEnv = "STRATA_POLY_CUDA_KV_COW";
    static constexpr const char* kDenseQ8RequantEnv = "STRATA_POLY_DENSE_Q8_REQUANT";
    static constexpr const char* kQ8TcEnv = "STRATA_POLY_Q8_TC";
    static constexpr const char* kDenseTcEnv = "STRATA_POLY_DENSE_TC";
    static constexpr const char* kQ8PrefillGrpEnv = "STRATA_POLY_Q8_PREFILL_GRP";
    static constexpr const char* kQ8TmaBk64Env = "STRATA_POLY_Q8_TMA_BK64";
    static constexpr const char* kPrefillFuseQ8pEnv = "STRATA_POLY_CUDA_PREFILL_FUSE_Q8P";
    static constexpr const char* kPrefillBf16ActEnv = "STRATA_POLY_CUDA_PREFILL_BF16_ACT";
    static constexpr const char* kGrNormQ8FusedEnv = "STRATA_POLY_GR_NORM_Q8_FUSED";
    static constexpr const char* kNvfp4PrefillEnv = "STRATA_POLY_NVFP4_PREFILL";
    static constexpr const char* kFlash128V2Env = "STRATA_POLY_FLASH128_V2";
    static constexpr const char* kQsaPairNvfp4Env = "STRATA_POLY_QSA_PAIR_NVFP4";
    static constexpr const char* kQsaPairQ8Env = "STRATA_POLY_QSA_PAIR_Q8";
    static constexpr const char* kQsaV3Env = "STRATA_QSA_V3";

    enum class EnvParserKind : uint8_t {
        kNonZeroFirst,  // v[0] != '0'
        kExactOne,      // std::strcmp(v, "1") == 0
        kOptBool,       // parse_optional_bool_str(v) == 1 ("1"/"true"/"on"/"yes", ASCII CI)
        kOnTrueOne,     // "1"/"true"/"on" (ASCII CI), matching moe_iq3s_tc::parse_env_on
        kTrimmedMtp,    // trims ASCII whitespace, then "1"/"true"/"on"/"yes" (ASCII CI)
    };
    struct PrecisionSpec {
        const char* label;
        const char* env;
        bool CudaTierDefaults::*field;
        EnvParserKind parser;
    };
    static constexpr PrecisionSpec kSpecs[] = {
        {"qsa_pair_nvfp4", "STRATA_POLY_QSA_PAIR_NVFP4", &CudaTierDefaults::qsa_pair_nvfp4,
         EnvParserKind::kNonZeroFirst},
        {"qsa_pair_q8", "STRATA_POLY_QSA_PAIR_Q8", &CudaTierDefaults::qsa_pair_q8,
         EnvParserKind::kNonZeroFirst},
        {"nvfp4_swiglu_fuse", "STRATA_POLY_NVFP4_SWIGLU_FUSE", &CudaTierDefaults::nvfp4_swiglu_fuse,
         EnvParserKind::kOptBool},
        {"nvfp4_down_scatter", "STRATA_POLY_NVFP4_DOWN_SCATTER", &CudaTierDefaults::nvfp4_down_scatter,
         EnvParserKind::kOptBool},
        {"nvfp4_gpu_group", "STRATA_POLY_NVFP4_GPU_GROUP", &CudaTierDefaults::nvfp4_gpu_group,
         EnvParserKind::kOptBool},
        {"q8_tma_bk64", "STRATA_POLY_Q8_TMA_BK64", &CudaTierDefaults::q8_tma_bk64,
         EnvParserKind::kOptBool},
        {"cuda_gr_planes_mma", "STRATA_POLY_CUDA_GR_PLANES_MMA", &CudaTierDefaults::cuda_gr_planes_mma,
         EnvParserKind::kNonZeroFirst},
        {"q8p_wide_tc", "STRATA_POLY_Q8P_WIDE_TC", &CudaTierDefaults::q8p_wide_tc,
         EnvParserKind::kNonZeroFirst},
        {"cuda_bf16_tc_decode", "STRATA_POLY_CUDA_BF16_TC_DECODE", &CudaTierDefaults::cuda_bf16_tc_decode,
         EnvParserKind::kExactOne},
        {"cuda_bf16_tc_r128", "STRATA_POLY_CUDA_BF16_TC_R128", &CudaTierDefaults::cuda_bf16_tc_r128,
         EnvParserKind::kExactOne},
        {"cuda_q80_wide_tc", "STRATA_POLY_CUDA_Q80_WIDE_TC", &CudaTierDefaults::cuda_q80_wide_tc,
         EnvParserKind::kExactOne},
        {"dense_q8_requant", "STRATA_POLY_DENSE_Q8_REQUANT", &CudaTierDefaults::dense_q8_requant,
         EnvParserKind::kExactOne},
        {"gr_norm_q8_fused", "STRATA_POLY_GR_NORM_Q8_FUSED", &CudaTierDefaults::gr_norm_q8_fused,
         EnvParserKind::kOptBool},
        {"gr_q8_down_inject_pair", "STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", &CudaTierDefaults::gr_q8_down_inject_pair,
         EnvParserKind::kOptBool},
        {"cuda_moe_iq3s_tc", "STRATA_POLY_CUDA_MOE_IQ3S_TC", &CudaTierDefaults::cuda_moe_iq3s_tc,
         EnvParserKind::kOnTrueOne},
        {"cuda_moe_kquant_tc", "STRATA_POLY_CUDA_MOE_KQUANT_TC", &CudaTierDefaults::cuda_moe_kquant_tc,
         EnvParserKind::kOnTrueOne},
        {"cuda_moe_iq2_tc", "STRATA_POLY_CUDA_MOE_IQ3S_TC", &CudaTierDefaults::cuda_moe_iq2_tc,
         EnvParserKind::kOnTrueOne},
        {"hc_fp8_gr_opt", "STRATA_POLY_HC_FP8_GR_OPT", &CudaTierDefaults::hc_fp8_gr_opt,
         EnvParserKind::kOptBool},
        {"hc_fp8_up_tc", "STRATA_POLY_HC_FP8_UP_TC", &CudaTierDefaults::hc_fp8_up_tc,
         EnvParserKind::kOptBool},
        {"mtp_bf16_to_q8", "STRATA_POLY_MTP_BF16_TO_Q8", &CudaTierDefaults::mtp_bf16_to_q8,
         EnvParserKind::kTrimmedMtp},
        {"cuda_moe_hybrid_tc", "STRATA_POLY_CUDA_MOE_HYBRID_TC", &CudaTierDefaults::cuda_moe_hybrid_tc,
         EnvParserKind::kExactOne},
        {"cuda_fuse_sh_gate_wide", "STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE", &CudaTierDefaults::cuda_fuse_sh_gate_wide,
         EnvParserKind::kNonZeroFirst},
        {"wide_fast_n64", "STRATA_POLY_WIDE_FAST_N64", &CudaTierDefaults::wide_fast_n64,
         EnvParserKind::kNonZeroFirst},
        {"cuda_moe_nvfp4", "STRATA_POLY_CUDA_MOE_NVFP4", &CudaTierDefaults::cuda_moe_nvfp4,
         EnvParserKind::kOptBool},
    };

    auto on_true_one = [](const char* raw) noexcept -> bool {
        auto eq_ci = [&](const char* lit) noexcept {
            for (size_t i = 0;; ++i) {
                unsigned char a = static_cast<unsigned char>(raw[i]);
                unsigned char b = static_cast<unsigned char>(lit[i]);
                if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
                if (a != b) return false;
                if (b == 0) return true;
            }
        };
        return eq_ci("1") || eq_ci("true") || eq_ci("on");
    };

    auto trimmed_mtp_true = [](const char* raw) noexcept -> bool {
        while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
        size_t len = std::strlen(raw);
        while (len > 0 && (raw[len - 1] == ' ' || raw[len - 1] == '\t' || raw[len - 1] == '\r' || raw[len - 1] == '\n')) {
            --len;
        }
        if (len == 0 || len > 4) return false;
        char buf[5] = {};
        for (size_t i = 0; i < len; ++i) {
            unsigned char c = static_cast<unsigned char>(raw[i]);
            if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
            buf[i] = static_cast<char>(c);
        }
        return std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 || std::strcmp(buf, "on") == 0 ||
               std::strcmp(buf, "yes") == 0;
    };

    std::string out;
    auto append = [&](const char* label) {
        if (!out.empty()) out.push_back(',');
        out += label;
    };

    const char* fp16_env = env_lookup(kFp16Env);
    const char* tc_env = env_lookup(kTcEnv);
    const char* kv_cow_env = env_lookup(kKvCowEnv);
    const bool fp16_active =
        d.idx_pool_fp16 && resolve_cuda_idx_pool_fp16_enabled(fp16_env, tc_env, kv_cow_env, d.idx_pool_fp16);
    if (fp16_active) {
        append("idx_pool_fp16");
        if (d.idx_pool_fp16_tc && resolve_cuda_idx_pool_fp16_tc_enabled(tc_env, d.idx_pool_fp16_tc)) {
            append("idx_pool_fp16_tc");
        }
    }

    for (const PrecisionSpec& spec : kSpecs) {
        if (!(d.*(spec.field))) continue;
        const char* v = env_lookup(spec.env);
        if (v && *v) {
            bool env_on = false;
            switch (spec.parser) {
                case EnvParserKind::kNonZeroFirst:
                    env_on = (v[0] != '0');
                    break;
                case EnvParserKind::kExactOne:
                    env_on = (v[0] == '1' && v[1] == '\0');
                    break;
                case EnvParserKind::kOptBool:
                    env_on = (parse_optional_bool_str(v) == 1);
                    break;
                case EnvParserKind::kOnTrueOne:
                    env_on = on_true_one(v);
                    break;
                case EnvParserKind::kTrimmedMtp:
                    env_on = trimmed_mtp_true(v);
                    break;
            }
            if (!env_on) continue;
        }
        append(spec.label);
    }
    if (d.prefill_bf16_act) {
        const char* fuse_v = env_lookup(kPrefillFuseQ8pEnv);
        const bool fuse_ok = (fuse_v && *fuse_v) ? (parse_optional_bool_str(fuse_v) == 1) : d.prefill_q8_fuse;
        const char* bf16_v = env_lookup(kPrefillBf16ActEnv);
        const bool bf16_ok = !(bf16_v && *bf16_v) || (parse_optional_bool_str(bf16_v) == 1);
        if (fuse_ok && bf16_ok) append("prefill_bf16_act");
    }
    if (d.nvfp4_prefill_mode > 0) {
        const char* nv_env = env_lookup(kNvfp4PrefillEnv);
        if (!(nv_env && *nv_env && parse_optional_bool_str(nv_env) == 0)) {
            append("nvfp4_prefill");
        }
    }
    if (d.flash128_v2_mode == 2) {
        const char* f128_env = env_lookup(kFlash128V2Env);
        if (!(f128_env && *f128_env && std::strcmp(f128_env, "2") != 0)) {
            append("flash128_v2_fp8");
        }
    }
    if (d.q8_prefill_grp == 1 || d.q8_prefill_grp == 128 || d.q8_prefill_grp == 256) {
        const char* dq_env = env_lookup(kDenseQ8RequantEnv);
        const char* q8_tc_env = env_lookup(kQ8TcEnv);
        const char* dense_tc_env = env_lookup(kDenseTcEnv);
        const char* tma_env = env_lookup(kQ8TmaBk64Env);
        const bool tc_ok = !(q8_tc_env && q8_tc_env[0] == '0') && !(dense_tc_env && dense_tc_env[0] == '0');
        const bool dq_active =
            !d.cuda_moe_agg && d.dense_q8_requant &&
            (!(dq_env && *dq_env) || (dq_env[0] == '1' && dq_env[1] == '\0')) && tc_ok;
        const bool ws_active =
            d.q8_ws_tma_bk128 && d.q8_tma_bk64 &&
            (!(tma_env && *tma_env) || (parse_optional_bool_str(tma_env) == 1)) && tc_ok;
        const bool sm89_q8p_active =
            d.cuda_moe_agg && (d.q8_prefill_grp == 256) && tc_ok;
        if (dq_active || ws_active || sm89_q8p_active) {
            const char* v = env_lookup(kQ8PrefillGrpEnv);
            int eff = d.q8_prefill_grp;
            if (v && *v) {
                auto eq_ci = [&](const char* lit) noexcept {
                    for (size_t i = 0;; ++i) {
                        unsigned char a = static_cast<unsigned char>(v[i]);
                        unsigned char b = static_cast<unsigned char>(lit[i]);
                        if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
                        if (a != b) return false;
                        if (b == 0) return true;
                    }
                };
                if (eq_ci("1") || eq_ci("row") || eq_ci("per_row") || eq_ci("per-row")) eff = 1;
                else if (std::strcmp(v, "128") == 0) eff = 128;
                else if (std::strcmp(v, "256") == 0) eff = 256;
                else eff = 32;
            }
            if (ws_active && eff == 1) append("q8_prefill_grp=row");
            else if ((ws_active || dq_active) && eff == 128) append("q8_prefill_grp=128");
            else if ((ws_active || dq_active || sm89_q8p_active) && eff == 256) append("q8_prefill_grp=256");
        }
    }
    if (d.cuda_qsa_pair_nvfp4_f16pv) {
        const char* pair_v = env_lookup(kQsaPairNvfp4Env);
        const bool pair_ok = (pair_v && *pair_v) ? (pair_v[0] != '0') : d.qsa_pair_nvfp4;
        const char* v3_v = env_lookup(kQsaV3Env);
        const bool v3_ok = !(v3_v && *v3_v && v3_v[0] == '0');
        if (pair_ok && v3_ok) {
            append("qsa_pair_nvfp4_f16pv");
            if (d.cuda_qsa_pair_nvfp4_mxf4qk) append("qsa_pair_nvfp4_mxf4qk");
        }
    }
    if (d.cuda_qsa_pair_q8_f16pv) {
        const char* pair_v = env_lookup(kQsaPairQ8Env);
        const bool pair_ok = (pair_v && *pair_v) ? (pair_v[0] != '0') : d.qsa_pair_q8;
        const char* v3_v = env_lookup(kQsaV3Env);
        const bool v3_ok = !(v3_v && *v3_v && v3_v[0] == '0');
        if (pair_ok && v3_ok) append("qsa_pair_q8_f16pv");
    }
    if (d.cuda_qsa_bscores_f16acc) {
        const char* sv2_v = env_lookup("STRATA_QSA_SELECT_V2");
        const bool sv2_ok = !(sv2_v && *sv2_v && (sv2_v[0] == '0' || std::atoi(sv2_v) == 2));
        if (sv2_ok) append("qsa_bscores_f16acc");
    }
    if (d.q8_ws_tma_layer_scratch && !d.q8_ws_tma_bk128) {
        const char* q8_tc_env = env_lookup(kQ8TcEnv);
        const char* dense_tc_env = env_lookup(kDenseTcEnv);
        const char* tma_env = env_lookup(kQ8TmaBk64Env);
        const char* grp_env = env_lookup(kQ8PrefillGrpEnv);
        const bool tc_ok = !(q8_tc_env && q8_tc_env[0] == '0') && !(dense_tc_env && dense_tc_env[0] == '0');
        const bool tma_ok = (tma_env && *tma_env) ? (parse_optional_bool_str(tma_env) == 1) : d.q8_tma_bk64;
        // Any explicit STRATA_POLY_Q8_PREFILL_GRP suppresses transient layer scratch:
        // 0/32/invalid forces block-32 rollback, while 1/row/128/256 activates explicit ws_tma_i8_enabled().
        const bool grp_unset = !(grp_env && *grp_env);
        if (tc_ok && tma_ok && grp_unset) append("q8_ws_tma_layer_scratch");
    }
    if (d.cuda_f32_small_tf32) {
        const char* dense_tc_env = env_lookup(kDenseTcEnv);
        if (!(dense_tc_env && dense_tc_env[0] == '0')) {
            append("cuda_f32_small_tf32");
        }
    }
    if (d.cuda_agg_bf16_r && !d.hc_fp8_gr_opt) {
        const char* bf16_v = env_lookup(kPrefillBf16ActEnv);
        const bool bf16_ok = !(bf16_v && *bf16_v) || (parse_optional_bool_str(bf16_v) == 1);
        const char* gr_v = env_lookup(kGrNormQ8FusedEnv);
        const bool gr_ok = !(gr_v && *gr_v) || (parse_optional_bool_str(gr_v) == 1);
        if (bf16_ok && gr_ok) append("cuda_agg_bf16_r");
    }
    if (d.cuda_qsa_score_bf16) {
        const char* sv2_v = env_lookup("STRATA_QSA_SELECT_V2");
        const bool sv2_ok = !(sv2_v && *sv2_v && (sv2_v[0] == '0' || std::atoi(sv2_v) == 2));
        if (sv2_ok) append("qsa_score_bf16");
    }
    if (d.cuda_moe_kquant_tc_ext) {
        const char* kq_v = env_lookup("STRATA_POLY_CUDA_MOE_KQUANT_TC");
        const bool kq_ok = (kq_v && *kq_v) ? on_true_one(kq_v) : d.cuda_moe_kquant_tc;
        if (kq_ok) append("cuda_moe_kquant_tc_ext");
    }
    return out;
}

inline std::string format_cuda_tier_precision_switches(const CudaTierDefaults& d) {
    return format_cuda_tier_precision_switches(d, [](const char* name) noexcept { return std::getenv(name); });
}

/// Count how many fields in `d` differ from the pre-Phase-4 baseline `CudaTierDefaults{}`.
inline int count_active_cuda_tier_features(const CudaTierDefaults& d) noexcept {
    const CudaTierDefaults base{};
    int n = 0;
    if (d.win_mirror_default != base.win_mirror_default) ++n;
    if (d.win_read_ahead_default != base.win_read_ahead_default) ++n;
    if (d.draft_cache_boost != base.draft_cache_boost) ++n;
    if (d.bell_spin_backoff != base.bell_spin_backoff) ++n;
    if (d.idx_pool_fp16 != base.idx_pool_fp16) ++n;
    if (d.idx_pool_fp16_tc != base.idx_pool_fp16_tc) ++n;
    if (d.demote_reclaim != base.demote_reclaim) ++n;
    if (d.vmm_big_pool != base.vmm_big_pool) ++n;
    if (d.stage_rest_coalesce != base.stage_rest_coalesce) ++n;
    if (d.nvfp4_swiglu_fuse != base.nvfp4_swiglu_fuse) ++n;
    if (d.ple_global_prefetch != base.ple_global_prefetch) ++n;
    if (d.qsa_pair_nvfp4 != base.qsa_pair_nvfp4) ++n;
    if (d.qsa_pair_q8 != base.qsa_pair_q8) ++n;
    if (d.stage_lend_decode != base.stage_lend_decode) ++n;
    if (d.q8_tma_bk64 != base.q8_tma_bk64) ++n;
    if (d.nvfp4_fast != base.nvfp4_fast) ++n;
    if (d.fast_topp != base.fast_topp) ++n;
    if (d.pinned_row_ring_mib != base.pinned_row_ring_mib) ++n;
    if (d.cuda_gr_planes_mma != base.cuda_gr_planes_mma) ++n;
    if (d.q8p_wide_tc != base.q8p_wide_tc) ++n;
    if (d.cuda_bf16_wide_gemv != base.cuda_bf16_wide_gemv) ++n;
    if (d.cuda_moe_tiled != base.cuda_moe_tiled) ++n;
    if (d.cuda_indirect_graph != base.cuda_indirect_graph) ++n;
    if (d.lazy_kv_compact != base.lazy_kv_compact) ++n;
    if (d.cuda_canon_wkey != base.cuda_canon_wkey) ++n;
    if (d.wide_fast_n32 != base.wide_fast_n32) ++n;
    if (d.gpu_topk != base.gpu_topk) ++n;
    if (d.bco_warm_resume != base.bco_warm_resume) ++n;
    if (d.cuda_draft_graph != base.cuda_draft_graph) ++n;
    if (d.cuda_step_r64 != base.cuda_step_r64) ++n;
    if (d.cuda_gpu_embed != base.cuda_gpu_embed) ++n;
    if (d.cuda_bf16_tc_decode != base.cuda_bf16_tc_decode) ++n;
    if (d.cuda_moe_agg != base.cuda_moe_agg) ++n;
    if (d.cuda_agg_embed_bcast != base.cuda_agg_embed_bcast) ++n;
    if (d.cuda_agg_async_return != base.cuda_agg_async_return) ++n;
    if (d.cuda_agg_defer_save != base.cuda_agg_defer_save) ++n;
    if (d.nvfp4_down_scatter != base.nvfp4_down_scatter) ++n;
    if (d.bulk_pin_mirror != base.bulk_pin_mirror) ++n;
    if (d.bell_prearm != base.bell_prearm) ++n;
    if (d.draft_graph != base.draft_graph) ++n;
    if (d.dense_q8_requant != base.dense_q8_requant) ++n;
    if (d.cuda_gr_prefill_opt != base.cuda_gr_prefill_opt) ++n;
    if (d.cpu_nvfp4_avx512 != base.cpu_nvfp4_avx512) ++n;
    if (d.host_ram_guard_opt != base.host_ram_guard_opt) ++n;
    if (d.dense_tc_skip_output_note != base.dense_tc_skip_output_note) ++n;
    if (d.gr_q8_down_inject_pair != base.gr_q8_down_inject_pair) ++n;
    if (d.gr_norm_q8_fused != base.gr_norm_q8_fused) ++n;
    if (d.hc_fp8_gr_opt != base.hc_fp8_gr_opt) ++n;
    if (d.hc_fp8_up_tc != base.hc_fp8_up_tc) ++n;
    if (d.cuda_kv_cow != base.cuda_kv_cow) ++n;
    if (d.cuda_copy_seq_batch != base.cuda_copy_seq_batch) ++n;
    if (d.mtp_bf16_to_q8 != base.mtp_bf16_to_q8) ++n;
    if (d.cuda_moe_hybrid_tc != base.cuda_moe_hybrid_tc) ++n;
    if (d.coalesce_warm_unread != base.coalesce_warm_unread) ++n;
    if (d.cuda_fuse_sh_gate_wide != base.cuda_fuse_sh_gate_wide) ++n;
    if (d.wide_fast_n64 != base.wide_fast_n64) ++n;
    if (d.cuda_moe_iq3s_tc != base.cuda_moe_iq3s_tc) ++n;
    if (d.cuda_qsa_topk_v2 != base.cuda_qsa_topk_v2) ++n;
    if (d.cuda_qsa_shared_pfx != base.cuda_qsa_shared_pfx) ++n;
    if (d.cuda_draft_rows_graph != base.cuda_draft_rows_graph) ++n;
    if (d.bco_cold_prefix_split != base.bco_cold_prefix_split) ++n;
    if (d.cpu_iq3_fast_vbmi != base.cpu_iq3_fast_vbmi) ++n;
    if (d.cuda_agg_async_stage != base.cuda_agg_async_stage) ++n;
    if (d.qsa_gather_epoch_reuse != base.qsa_gather_epoch_reuse) ++n;
    if (d.cuda_pinned_park != base.cuda_pinned_park) ++n;
    if (d.win_low_ram_policy != base.win_low_ram_policy) ++n;
    if (d.align_cache_every != base.align_cache_every) ++n;
    if (d.nvfp4_gpu_group != base.nvfp4_gpu_group) ++n;
    if (d.cuda_moe_kquant_tc != base.cuda_moe_kquant_tc) ++n;
    if (d.win_read_cached_normal != base.win_read_cached_normal) ++n;
    if (d.cuda_agg_async_overlap != base.cuda_agg_async_overlap) ++n;
    if (d.cuda_vmm_inplace_resize != base.cuda_vmm_inplace_resize) ++n;
    if (d.cuda_moe_nvfp4_fused_aux != base.cuda_moe_nvfp4_fused_aux) ++n;
    if (d.solo_leviathan_dcut != base.solo_leviathan_dcut) ++n;
    if (d.cuda_agg_bco != base.cuda_agg_bco) ++n;
    if (d.bco_multi_wave != base.bco_multi_wave) ++n;
    if (d.bulk_pin_hot_rank != base.bulk_pin_hot_rank) ++n;
    if (d.direct_bulk_swap != base.direct_bulk_swap) ++n;
    if (d.cuda_window_full_graph != base.cuda_window_full_graph) ++n;
    if (d.cuda_shexp_side_overlap != base.cuda_shexp_side_overlap) ++n;
    if (d.cuda_gdn_mid_chain != base.cuda_gdn_mid_chain) ++n;
    if (d.prefill_q8_fuse != base.prefill_q8_fuse) ++n;
    if (d.prefill_bf16_act != base.prefill_bf16_act) ++n;
    if (d.nvfp4_scatter_strip != base.nvfp4_scatter_strip) ++n;
    if (d.nvfp4_x2_sm120 != base.nvfp4_x2_sm120) ++n;
    if (d.q8_ws_tma_bk128 != base.q8_ws_tma_bk128) ++n;
    if (d.muse_kv_cow != base.muse_kv_cow) ++n;
    if (d.muse_cascade_attn != base.muse_cascade_attn) ++n;
    if (d.muse_pack_prefill != base.muse_pack_prefill) ++n;
    if (d.muse_wide_fast != base.muse_wide_fast) ++n;
    if (d.fast_head_norm_rope != base.fast_head_norm_rope) ++n;
    if (d.df2_b16_fast != base.df2_b16_fast) ++n;
    if (d.draft_screen != base.draft_screen) ++n;
    if (d.df2_gpu_embed != base.df2_gpu_embed) ++n;
    if (d.muse_nvfp4_d128 != base.muse_nvfp4_d128) ++n;
    if (d.nvfp4_keep_scratch != base.nvfp4_keep_scratch) ++n;
    if (d.muse_df2_gpu_ring != base.muse_df2_gpu_ring) ++n;
    if (d.df2_ctx_cublas != base.df2_ctx_cublas) ++n;
    if (d.muse_dcut_low_slope != base.muse_dcut_low_slope) ++n;
    if (d.muse_q8_decode_v2 != base.muse_q8_decode_v2) ++n;
    if (d.nvfp4_no_streamk != base.nvfp4_no_streamk) ++n;
    if (d.wide_fast_n64_gt32 != base.wide_fast_n64_gt32) ++n;
    if (d.cuda_uma_drop != base.cuda_uma_drop) ++n;
    if (d.dense_solo_full_piece != base.dense_solo_full_piece) ++n;
    if (d.cuda_muse_batch_df2 != base.cuda_muse_batch_df2) ++n;
    if (d.muse_nvfp4_dense != base.muse_nvfp4_dense) ++n;
    if (d.cuda_muse_batch_df2_nvfp4_only != base.cuda_muse_batch_df2_nvfp4_only) ++n;
    if (d.cuda_bf16_tc_r128 != base.cuda_bf16_tc_r128) ++n;
    if (d.shared_hn_scratch != base.shared_hn_scratch) ++n;
    if (d.cuda_q80_wide_tc != base.cuda_q80_wide_tc) ++n;
    if (d.cuda_gdn_ro_wide != base.cuda_gdn_ro_wide) ++n;
    if (d.cuda_draft_chain_graph != base.cuda_draft_chain_graph) ++n;
    if (d.cuda_batch_mtp_wide != base.cuda_batch_mtp_wide) ++n;
    if (d.batch_partial_gdn_ro != base.batch_partial_gdn_ro) ++n;
    if (d.bulk_pin_cuda_agg_loan != base.bulk_pin_cuda_agg_loan) ++n;
    if (d.cuda_cpasync_ca != base.cuda_cpasync_ca) ++n;
    if (d.wide_q6k_cpasync != base.wide_q6k_cpasync) ++n;
    if (d.cuda_moe_kquant_nt512 != base.cuda_moe_kquant_nt512) ++n;
    if (d.cuda_bmtp_r64 != base.cuda_bmtp_r64) ++n;
    if (d.cuda_bmtp_gdn_ro != base.cuda_bmtp_gdn_ro) ++n;
    if (d.win_persistent_mirror != base.win_persistent_mirror) ++n;
    if (d.q8_tma_bk64_narrow != base.q8_tma_bk64_narrow) ++n;
    if (d.cuda_moe_nvfp4 != base.cuda_moe_nvfp4) ++n;
    if (d.pack_head_batch != base.pack_head_batch) ++n;
    if (d.bco_fuse_first_step != base.bco_fuse_first_step) ++n;
    if (d.cuda_bell_fast != base.cuda_bell_fast) ++n;
    if (d.win_tiered_cold_cache != base.win_tiered_cold_cache) ++n;
    if (d.coalesce_shared_prefix_bco_auto != base.coalesce_shared_prefix_bco_auto) ++n;
    if (d.cuda_batch_hk_flat_prefill != base.cuda_batch_hk_flat_prefill) ++n;
    if (d.cuda_qsa_decoupled_prefill != base.cuda_qsa_decoupled_prefill) ++n;
    if (d.cuda_qsa_pair_nvfp4_f16pv != base.cuda_qsa_pair_nvfp4_f16pv) ++n;
    if (d.cuda_batch_hk_seg != base.cuda_batch_hk_seg) ++n;
    if (d.auto_ple_direct != base.auto_ple_direct) ++n;
    if (d.wide_mmvq_cg_smemx != base.wide_mmvq_cg_smemx) ++n;
    if (d.cuda_qsa_pair_q8_f16pv != base.cuda_qsa_pair_q8_f16pv) ++n;
    if (d.df2_ctx_batch_tc != base.df2_ctx_batch_tc) ++n;
    if (d.cuda_q8_ldsm_pipe != base.cuda_q8_ldsm_pipe) ++n;
    if (d.cuda_qsa_bscores_f16acc != base.cuda_qsa_bscores_f16acc) ++n;
    if (d.cuda_gr_up_mbarrier_overlap != base.cuda_gr_up_mbarrier_overlap) ++n;
    if (d.cuda_qwen4_lazy_preload != base.cuda_qwen4_lazy_preload) ++n;
    if (d.q8_ws_tma_layer_scratch != base.q8_ws_tma_layer_scratch) ++n;
    if (d.cuda_f32_small_tf32 != base.cuda_f32_small_tf32) ++n;
    if (d.cuda_agg_bf16_r != base.cuda_agg_bf16_r) ++n;
    if (d.cuda_q8_ldsm_pipe64 != base.cuda_q8_ldsm_pipe64) ++n;
    if (d.cuda_qsa_pair_nvfp4_mxf4qk != base.cuda_qsa_pair_nvfp4_mxf4qk) ++n;
    if (d.cuda_qsa_score_bf16 != base.cuda_qsa_score_bf16) ++n;
    if (d.cuda_hk_regslab_ple_mlock != base.cuda_hk_regslab_ple_mlock) ++n;
    if (d.cuda_moe_kquant_tc_ext != base.cuda_moe_kquant_tc_ext) ++n;
    if (d.cuda_moe_iq2_tc != base.cuda_moe_iq2_tc) ++n;
    if (d.cuda_moe_kquant_dn_strip != base.cuda_moe_kquant_dn_strip) ++n;
    if (d.cuda_hybrid_cold != base.cuda_hybrid_cold) ++n;
    if (d.cuda_batch_mtp_auto != base.cuda_batch_mtp_auto) ++n;
    if (d.coalesce_wave_stabilize_auto != base.coalesce_wave_stabilize_auto) ++n;
    if (d.cuda_ul_prefill_drain_decode != base.cuda_ul_prefill_drain_decode) ++n;
    if (d.cuda_cow_pinned_ring != base.cuda_cow_pinned_ring) ++n;
    if (d.cuda_compact_idx_save != base.cuda_compact_idx_save) ++n;
    if (d.muse_cascade_wave_align != base.muse_cascade_wave_align) ++n;
    if (d.muse_fdec_wave_k64 != base.muse_fdec_wave_k64) ++n;
    if (d.muse_fattn_mxf4qk != base.muse_fattn_mxf4qk) ++n;
    if (d.muse_nvfp4_weight_cache != base.muse_nvfp4_weight_cache) ++n;
    if (d.cuda_muse_co_df2_fair_share != base.cuda_muse_co_df2_fair_share) ++n;
    if (d.cuda_agg_coread_borrow != base.cuda_agg_coread_borrow) ++n;
    if (d.cuda_batch_hk_slab_pool != base.cuda_batch_hk_slab_pool) ++n;
    if (d.cuda_hk_opt_prefill != base.cuda_hk_opt_prefill) ++n;
    if (d.df2_screen_slice != base.df2_screen_slice) ++n;
    if (d.cuda_agg_win_outer != base.cuda_agg_win_outer) ++n;
    if (d.cuda_agg_ring_stage != base.cuda_agg_ring_stage) ++n;
    if (d.cuda_agg_ring_stage_cap_mib != base.cuda_agg_ring_stage_cap_mib) ++n;
    if (d.ple_win_stride != base.ple_win_stride) ++n;
    if (d.partial_writing_chunk != base.partial_writing_chunk) ++n;
    if (d.cuda_pinned_park_mib != base.cuda_pinned_park_mib) ++n;
    if (d.win_pvm_stage != base.win_pvm_stage) ++n;
    if (d.default_prompt_batch != base.default_prompt_batch) ++n;
    if (d.default_solo_prompt_batch != base.default_solo_prompt_batch) ++n;
    if (d.q8_prefill_grp != base.q8_prefill_grp) ++n;
    if (d.mtp_draft_tier0_rows != base.mtp_draft_tier0_rows) ++n;
    if (d.flash128_v2_mode != base.flash128_v2_mode) ++n;
    if (d.nvfp4_prefill_mode != base.nvfp4_prefill_mode) ++n;
    if (d.nvfp4_gu_tile_n != base.nvfp4_gu_tile_n) ++n;
    if (d.nvfp4_min_rows != base.nvfp4_min_rows) ++n;
    if (d.muse_prompt_batch != base.muse_prompt_batch) ++n;
    if (d.cuda_muse_batch_df2_max_c != base.cuda_muse_batch_df2_max_c) ++n;
    if (d.cuda_muse_batch_df2_max_r != base.cuda_muse_batch_df2_max_r) ++n;
    if (d.cuda_batch_mtp_k_mode != base.cuda_batch_mtp_k_mode) ++n;
    if (d.cuda_step_rmax != base.cuda_step_rmax) ++n;
    if (d.vram_reserve_cap_mib != base.vram_reserve_cap_mib) ++n;
    if (d.cuda_qsa_score_l2_cap_mib != base.cuda_qsa_score_l2_cap_mib) ++n;
    if (d.cuda_batch_df2_wide_slots != base.cuda_batch_df2_wide_slots) ++n;
    if (d.solo_dcut_min_slope != base.solo_dcut_min_slope) ++n;
    if (d.cuda_agg_async_return_min_tokens != base.cuda_agg_async_return_min_tokens) ++n;
    if (d.auto_ple_direct_min_mib != base.auto_ple_direct_min_mib) ++n;
    if (d.cuda_ul_prefill_wave_slots != base.cuda_ul_prefill_wave_slots) ++n;
    return n;
}

// ---- Header-inline lock-free active runtime defaults snapshot ----
// Kept header-inline so standalone .cu / .cpp unit tests including headers like bell_obs.hpp or
// vmm_big_pool.hpp never require linking cuda_hw_topo.cpp.

namespace detail {

// Single source of truth for all CUDA tier boolean flag bit positions.
// Append new bool fields strictly at the tail via FLAG(<field>) so bit indices auto-increment
// and multi-word pack/unpack/storage expand automatically with zero manual bit numbers.
// Do not reorder existing entries: slot 13 is a retired historical gap preserved so bits
// 0..63 and 64..118 remain byte-identical with legacy pack_cuda_tier_flags[_hi] layouts.
#define STRATA_CUDA_TIER_FLAG_SLOTS(FLAG, RESERVED) \
    FLAG(bell_spin_backoff)                         \
    FLAG(idx_pool_fp16)                             \
    FLAG(idx_pool_fp16_tc)                          \
    FLAG(demote_reclaim)                            \
    FLAG(vmm_big_pool)                              \
    FLAG(stage_rest_coalesce)                       \
    FLAG(nvfp4_swiglu_fuse)                         \
    FLAG(ple_global_prefetch)                       \
    FLAG(qsa_pair_nvfp4)                            \
    FLAG(stage_lend_decode)                         \
    FLAG(q8_tma_bk64)                               \
    FLAG(nvfp4_fast)                                \
    FLAG(fast_topp)                                 \
    RESERVED(reserved_legacy_13)                    \
    FLAG(cuda_gr_planes_mma)                        \
    FLAG(q8p_wide_tc)                               \
    FLAG(cuda_bf16_wide_gemv)                       \
    FLAG(cuda_moe_tiled)                            \
    FLAG(cuda_indirect_graph)                       \
    FLAG(lazy_kv_compact)                           \
    FLAG(cuda_canon_wkey)                           \
    FLAG(wide_fast_n32)                             \
    FLAG(gpu_topk)                                  \
    FLAG(bco_warm_resume)                           \
    FLAG(cuda_draft_graph)                          \
    FLAG(cuda_step_r64)                             \
    FLAG(cuda_gpu_embed)                            \
    FLAG(cuda_bf16_tc_decode)                       \
    FLAG(cuda_moe_agg)                              \
    FLAG(cuda_agg_embed_bcast)                      \
    FLAG(cuda_agg_async_return)                     \
    FLAG(cuda_agg_defer_save)                       \
    FLAG(nvfp4_down_scatter)                        \
    FLAG(bulk_pin_mirror)                           \
    FLAG(bell_prearm)                               \
    FLAG(draft_graph)                               \
    FLAG(dense_q8_requant)                          \
    FLAG(cuda_gr_prefill_opt)                       \
    FLAG(cpu_nvfp4_avx512)                          \
    FLAG(host_ram_guard_opt)                        \
    FLAG(dense_tc_skip_output_note)                 \
    FLAG(gr_q8_down_inject_pair)                    \
    FLAG(gr_norm_q8_fused)                          \
    FLAG(hc_fp8_gr_opt)                             \
    FLAG(hc_fp8_up_tc)                              \
    FLAG(cuda_kv_cow)                               \
    FLAG(cuda_copy_seq_batch)                       \
    FLAG(mtp_bf16_to_q8)                            \
    FLAG(cuda_moe_hybrid_tc)                        \
    FLAG(coalesce_warm_unread)                      \
    FLAG(cuda_fuse_sh_gate_wide)                    \
    FLAG(wide_fast_n64)                             \
    FLAG(qsa_pair_q8)                               \
    FLAG(cuda_moe_iq3s_tc)                          \
    FLAG(cuda_qsa_topk_v2)                          \
    FLAG(cuda_qsa_shared_pfx)                       \
    FLAG(cuda_draft_rows_graph)                     \
    FLAG(bco_cold_prefix_split)                     \
    FLAG(cpu_iq3_fast_vbmi)                         \
    FLAG(cuda_agg_async_stage)                      \
    FLAG(qsa_gather_epoch_reuse)                    \
    FLAG(cuda_pinned_park)                          \
    FLAG(win_low_ram_policy)                        \
    FLAG(align_cache_every)                         \
    FLAG(nvfp4_gpu_group)                           \
    FLAG(cuda_moe_kquant_tc)                        \
    FLAG(win_read_cached_normal)                    \
    FLAG(cuda_agg_async_overlap)                    \
    FLAG(cuda_vmm_inplace_resize)                   \
    FLAG(cuda_moe_nvfp4_fused_aux)                  \
    FLAG(solo_leviathan_dcut)                       \
    FLAG(cuda_agg_bco)                              \
    FLAG(bco_multi_wave)                            \
    FLAG(bulk_pin_hot_rank)                         \
    FLAG(direct_bulk_swap)                          \
    FLAG(cuda_window_full_graph)                    \
    FLAG(cuda_shexp_side_overlap)                   \
    FLAG(cuda_gdn_mid_chain)                        \
    FLAG(prefill_q8_fuse)                           \
    FLAG(prefill_bf16_act)                          \
    FLAG(nvfp4_scatter_strip)                       \
    FLAG(nvfp4_x2_sm120)                            \
    FLAG(q8_ws_tma_bk128)                           \
    FLAG(muse_kv_cow)                               \
    FLAG(muse_cascade_attn)                         \
    FLAG(muse_pack_prefill)                         \
    FLAG(muse_wide_fast)                            \
    FLAG(fast_head_norm_rope)                       \
    FLAG(df2_b16_fast)                              \
    FLAG(draft_screen)                              \
    FLAG(df2_gpu_embed)                             \
    FLAG(muse_nvfp4_d128)                           \
    FLAG(nvfp4_keep_scratch)                        \
    FLAG(muse_df2_gpu_ring)                         \
    FLAG(df2_ctx_cublas)                            \
    FLAG(muse_dcut_low_slope)                       \
    FLAG(muse_q8_decode_v2)                         \
    FLAG(nvfp4_no_streamk)                          \
    FLAG(wide_fast_n64_gt32)                        \
    FLAG(cuda_uma_drop)                             \
    FLAG(dense_solo_full_piece)                     \
    FLAG(cuda_muse_batch_df2)                       \
    FLAG(muse_nvfp4_dense)                          \
    FLAG(cuda_muse_batch_df2_nvfp4_only)            \
    FLAG(cuda_bf16_tc_r128)                         \
    FLAG(shared_hn_scratch)                         \
    FLAG(cuda_q80_wide_tc)                          \
    FLAG(cuda_gdn_ro_wide)                          \
    FLAG(cuda_draft_chain_graph)                    \
    FLAG(cuda_batch_mtp_wide)                       \
    FLAG(batch_partial_gdn_ro)                      \
    FLAG(bulk_pin_cuda_agg_loan)                    \
    FLAG(cuda_cpasync_ca)                           \
    FLAG(wide_q6k_cpasync)                          \
    FLAG(cuda_moe_kquant_nt512)                     \
    FLAG(cuda_bmtp_r64)                             \
    FLAG(cuda_bmtp_gdn_ro)                          \
    FLAG(win_persistent_mirror)                     \
    FLAG(q8_tma_bk64_narrow)                        \
    FLAG(cuda_moe_nvfp4)                            \
    FLAG(pack_head_batch)                           \
    FLAG(bco_fuse_first_step)                       \
    FLAG(cuda_bell_fast)                            \
    FLAG(win_tiered_cold_cache)                     \
    FLAG(coalesce_shared_prefix_bco_auto)           \
    FLAG(cuda_batch_hk_flat_prefill)                \
    FLAG(cuda_qsa_decoupled_prefill)                \
    FLAG(cuda_qsa_pair_nvfp4_f16pv)                 \
    FLAG(cuda_batch_hk_seg)                         \
    FLAG(auto_ple_direct)                           \
    FLAG(wide_mmvq_cg_smemx)                        \
    FLAG(cuda_qsa_pair_q8_f16pv)                    \
    FLAG(df2_ctx_batch_tc)                         \
    FLAG(cuda_q8_ldsm_pipe)                         \
    FLAG(cuda_qsa_bscores_f16acc)                    \
    FLAG(cuda_gr_up_mbarrier_overlap)               \
    FLAG(cuda_qwen4_lazy_preload)                   \
    FLAG(q8_ws_tma_layer_scratch)                   \
    FLAG(cuda_f32_small_tf32)                       \
    FLAG(cuda_agg_bf16_r)                           \
    FLAG(cuda_q8_ldsm_pipe64)                       \
    FLAG(cuda_qsa_pair_nvfp4_mxf4qk)                \
    FLAG(cuda_qsa_score_bf16)                       \
    FLAG(cuda_hk_regslab_ple_mlock)                 \
    FLAG(cuda_moe_kquant_tc_ext)                    \
    FLAG(cuda_moe_iq2_tc)                           \
    FLAG(cuda_moe_kquant_dn_strip)                  \
    FLAG(cuda_hybrid_cold)                          \
    FLAG(cuda_batch_mtp_auto)                       \
    FLAG(coalesce_wave_stabilize_auto)              \
    FLAG(cuda_ul_prefill_drain_decode)              \
    FLAG(cuda_cow_pinned_ring)                      \
    FLAG(cuda_compact_idx_save)                     \
    FLAG(muse_cascade_wave_align)                   \
    FLAG(muse_fdec_wave_k64)                        \
    FLAG(muse_fattn_mxf4qk)                         \
    FLAG(muse_nvfp4_weight_cache)                   \
    FLAG(cuda_muse_co_df2_fair_share)               \
    FLAG(cuda_agg_coread_borrow)                    \
    FLAG(cuda_batch_hk_slab_pool)                   \
    FLAG(cuda_hk_opt_prefill)                       \
    FLAG(df2_screen_slice)

enum class CudaTierFlagBit : uint32_t {
#define STRATA_CUDA_TIER_FLAG_ENUM_FIELD(name) name,
#define STRATA_CUDA_TIER_FLAG_ENUM_RESERVED(name) name,
    STRATA_CUDA_TIER_FLAG_SLOTS(STRATA_CUDA_TIER_FLAG_ENUM_FIELD, STRATA_CUDA_TIER_FLAG_ENUM_RESERVED)
#undef STRATA_CUDA_TIER_FLAG_ENUM_FIELD
#undef STRATA_CUDA_TIER_FLAG_ENUM_RESERVED
    kCount
};

inline constexpr size_t kCudaTierFlagCount = static_cast<size_t>(CudaTierFlagBit::kCount);
inline constexpr size_t kCudaTierFlagMinWords = 3u;  // 192 bits immediately available; auto-expands past 192.

inline constexpr size_t cuda_tier_flag_word_count(size_t flag_bit_count) noexcept {
    const size_t needed = (flag_bit_count + 63u) / 64u;
    return needed < kCudaTierFlagMinWords ? kCudaTierFlagMinWords : needed;
}

inline constexpr size_t kCudaTierFlagWords = cuda_tier_flag_word_count(kCudaTierFlagCount);
using CudaTierFlagWords = std::array<uint64_t, kCudaTierFlagWords>;

struct CudaTierBoolFlagDesc {
    CudaTierFlagBit bit;
    bool CudaTierDefaults::*member;
    const char* name;
};

inline constexpr CudaTierBoolFlagDesc kCudaTierBoolFlags[] = {
#define STRATA_CUDA_TIER_FLAG_DESC_FIELD(name) {CudaTierFlagBit::name, &CudaTierDefaults::name, #name},
#define STRATA_CUDA_TIER_FLAG_DESC_RESERVED(name)
    STRATA_CUDA_TIER_FLAG_SLOTS(STRATA_CUDA_TIER_FLAG_DESC_FIELD, STRATA_CUDA_TIER_FLAG_DESC_RESERVED)
#undef STRATA_CUDA_TIER_FLAG_DESC_FIELD
#undef STRATA_CUDA_TIER_FLAG_DESC_RESERVED
};

inline constexpr size_t kCudaTierBoolFieldCount =
    sizeof(kCudaTierBoolFlags) / sizeof(kCudaTierBoolFlags[0]);

template <size_t NWords>
inline constexpr void set_cuda_tier_flag_bit(std::array<uint64_t, NWords>& words, size_t bit_idx) noexcept {
    words[bit_idx / 64u] |= (uint64_t(1) << (bit_idx % 64u));
}

template <size_t NWords>
inline constexpr bool test_cuda_tier_flag_bit(const std::array<uint64_t, NWords>& words, size_t bit_idx) noexcept {
    return (words[bit_idx / 64u] & (uint64_t(1) << (bit_idx % 64u))) != 0u;
}

inline constexpr CudaTierFlagWords pack_cuda_tier_flag_words(const CudaTierDefaults& d) noexcept {
    CudaTierFlagWords words{};
#define STRATA_CUDA_TIER_PACK_FIELD(name)                                          \
    if (d.name) {                                                                  \
        set_cuda_tier_flag_bit(words, static_cast<size_t>(CudaTierFlagBit::name)); \
    }
#define STRATA_CUDA_TIER_PACK_RESERVED(name)
    STRATA_CUDA_TIER_FLAG_SLOTS(STRATA_CUDA_TIER_PACK_FIELD, STRATA_CUDA_TIER_PACK_RESERVED)
#undef STRATA_CUDA_TIER_PACK_FIELD
#undef STRATA_CUDA_TIER_PACK_RESERVED
    return words;
}

inline constexpr void unpack_cuda_tier_flag_words(const CudaTierFlagWords& words, CudaTierDefaults& d) noexcept {
#define STRATA_CUDA_TIER_UNPACK_FIELD(name) \
    d.name = test_cuda_tier_flag_bit(words, static_cast<size_t>(CudaTierFlagBit::name));
#define STRATA_CUDA_TIER_UNPACK_RESERVED(name)
    STRATA_CUDA_TIER_FLAG_SLOTS(STRATA_CUDA_TIER_UNPACK_FIELD, STRATA_CUDA_TIER_UNPACK_RESERVED)
#undef STRATA_CUDA_TIER_UNPACK_FIELD
#undef STRATA_CUDA_TIER_UNPACK_RESERVED
}

template <size_t WordIdx>
inline constexpr void unpack_cuda_tier_flag_word(uint64_t f, CudaTierDefaults& d) noexcept {
    static_assert(WordIdx < kCudaTierFlagWords, "CUDA tier flag word index out of range");
#define STRATA_CUDA_TIER_UNPACK_WORD_FIELD(name)                                                  \
    if constexpr (static_cast<size_t>(CudaTierFlagBit::name) / 64u == WordIdx) {                  \
        d.name = (f & (uint64_t(1) << (static_cast<size_t>(CudaTierFlagBit::name) % 64u))) != 0u; \
    }
#define STRATA_CUDA_TIER_UNPACK_WORD_RESERVED(name)
    STRATA_CUDA_TIER_FLAG_SLOTS(STRATA_CUDA_TIER_UNPACK_WORD_FIELD, STRATA_CUDA_TIER_UNPACK_WORD_RESERVED)
#undef STRATA_CUDA_TIER_UNPACK_WORD_FIELD
#undef STRATA_CUDA_TIER_UNPACK_WORD_RESERVED
    (void) f;
    (void) d;
}

#undef STRATA_CUDA_TIER_FLAG_SLOTS

inline constexpr uint64_t pack_cuda_tier_flags(const CudaTierDefaults& d) noexcept {
    return pack_cuda_tier_flag_words(d)[0];
}

inline constexpr uint64_t pack_cuda_tier_flags_hi(const CudaTierDefaults& d) noexcept {
    return pack_cuda_tier_flag_words(d)[1];
}

inline constexpr void unpack_cuda_tier_flags(uint64_t f, CudaTierDefaults& d) noexcept {
    unpack_cuda_tier_flag_word<0>(f, d);
}

inline constexpr void unpack_cuda_tier_flags_hi(uint64_t f, CudaTierDefaults& d) noexcept {
    unpack_cuda_tier_flag_word<1>(f, d);
}

inline constexpr CudaTierFlagWords kDefaultCudaTierFlagWords = pack_cuda_tier_flag_words(CudaTierDefaults{});

constexpr bool validate_cuda_tier_flag_table() noexcept {
    CudaTierDefaults seen{};
    seen.nvfp4_fast = false;
    for (size_t i = 0; i < kCudaTierBoolFieldCount; ++i) {
        const size_t bit_i = static_cast<size_t>(kCudaTierBoolFlags[i].bit);
        const auto member = kCudaTierBoolFlags[i].member;
        if (member == nullptr || bit_i >= kCudaTierFlagCount) return false;
        if (i > 0 && bit_i <= static_cast<size_t>(kCudaTierBoolFlags[i - 1].bit)) return false;
        if (seen.*member) return false;
        seen.*member = true;
    }
    if (kDefaultCudaTierFlagWords[0] != (uint64_t(1) << static_cast<size_t>(CudaTierFlagBit::nvfp4_fast))) {
        return false;
    }
    for (size_t w = 1; w < kCudaTierFlagWords; ++w) {
        if (kDefaultCudaTierFlagWords[w] != 0u) return false;
    }
    const CudaTierDefaults base{};
    CudaTierDefaults unpacked{};
    for (size_t i = 0; i < kCudaTierBoolFieldCount; ++i) {
        unpacked.*(kCudaTierBoolFlags[i].member) = !(base.*(kCudaTierBoolFlags[i].member));
    }
    unpack_cuda_tier_flag_words(kDefaultCudaTierFlagWords, unpacked);
    for (size_t i = 0; i < kCudaTierBoolFieldCount; ++i) {
        if (unpacked.*(kCudaTierBoolFlags[i].member) != base.*(kCudaTierBoolFlags[i].member)) return false;
    }
    return true;
}

static_assert(kCudaTierFlagCount >= 119u,
              "expected at least 119 logical bit slots (baseline 118 live bool fields + 1 retired slot at bit 13)");
static_assert(kCudaTierFlagCount == kCudaTierBoolFieldCount + 1u,
              "kCudaTierFlagCount must equal kCudaTierBoolFieldCount + 1 (sole retired legacy slot at bit 13)");
static_assert(kCudaTierFlagWords >= 3u,
              "CudaTierFlagWords must reserve at least 3 uint64_t words (192 bits)");
static_assert(kCudaTierFlagCount <= kCudaTierFlagWords * 64u,
              "CudaTierFlagWords must cover every CudaTierFlagBit slot");
static_assert(cuda_tier_flag_word_count(192u) == 3u && cuda_tier_flag_word_count(193u) == 4u,
              "cuda_tier_flag_word_count must auto-expand past 192 bits");
static_assert(static_cast<uint32_t>(CudaTierFlagBit::nvfp4_fast) == 11u,
              "nvfp4_fast anchor bit must remain 11");
static_assert(static_cast<uint32_t>(CudaTierFlagBit::reserved_legacy_13) == 13u,
              "retired legacy gap must remain at bit 13");
static_assert(static_cast<uint32_t>(CudaTierFlagBit::align_cache_every) == 63u,
              "align_cache_every anchor bit must remain 63");
static_assert(static_cast<uint32_t>(CudaTierFlagBit::nvfp4_gpu_group) == 64u,
              "nvfp4_gpu_group anchor bit must remain 64 (flags_hi bit 0)");
static_assert(static_cast<uint32_t>(CudaTierFlagBit::win_persistent_mirror) == 117u,
              "win_persistent_mirror anchor bit must remain 117 (flags_hi bit 53)");
static_assert(static_cast<uint32_t>(CudaTierFlagBit::q8_tma_bk64_narrow) == 118u,
              "q8_tma_bk64_narrow anchor bit must remain 118 (flags_hi bit 54)");
static_assert(validate_cuda_tier_flag_table(),
              "CudaTierDefaults flag table invariants or default packing check failed");

inline uint32_t float_to_u32(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline float u32_to_float(uint32_t bits) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline uint64_t double_to_u64(double v) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline double u64_to_double(uint64_t bits) noexcept {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

struct ActiveCudaTierStore {
    std::atomic<uint64_t> seq{0};
    std::array<std::atomic<uint64_t>, kCudaTierFlagWords> flag_words;
    std::atomic<int32_t> win_mirror{-1};
    std::atomic<int32_t> win_read_ahead{-1};
    std::atomic<int32_t> pinned_row_ring_mib{0};
    std::atomic<uint32_t> draft_boost_bits{0};
    std::atomic<int32_t> cuda_agg_win_outer{0};
    std::atomic<int32_t> cuda_agg_ring_stage{0};
    std::atomic<int32_t> cuda_agg_ring_stage_cap_mib{0};
    std::atomic<int32_t> ple_win_stride{0};
    std::atomic<int32_t> partial_writing_chunk{0};
    std::atomic<int32_t> cuda_pinned_park_mib{0};
    std::atomic<int32_t> win_pvm_stage{0};
    std::atomic<int32_t> default_prompt_batch{0};
    std::atomic<int32_t> default_solo_prompt_batch{0};
    std::atomic<int32_t> q8_prefill_grp{0};
    std::atomic<int32_t> mtp_draft_tier0_rows{0};
    std::atomic<int32_t> flash128_v2_mode{0};
    std::atomic<int32_t> nvfp4_prefill_mode{0};
    std::atomic<int32_t> nvfp4_gu_tile_n{0};
    std::atomic<int32_t> nvfp4_min_rows{0};
    std::atomic<int32_t> muse_prompt_batch{0};
    std::atomic<int32_t> cuda_muse_batch_df2_max_c{0};
    std::atomic<int32_t> cuda_muse_batch_df2_max_r{0};
    std::atomic<int32_t> cuda_batch_mtp_k_mode{0};
    std::atomic<int32_t> cuda_step_rmax{64};
    std::atomic<int32_t> vram_reserve_cap_mib{0};
    std::atomic<int32_t> cuda_qsa_score_l2_cap_mib{0};
    std::atomic<int32_t> cuda_batch_df2_wide_slots{0};
    std::atomic<uint64_t> solo_dcut_min_slope_bits{0};
    std::atomic<int32_t> cuda_agg_async_return_min_tokens{0};
    std::atomic<int32_t> auto_ple_direct_min_mib{0};
    std::atomic<int32_t> cuda_ul_prefill_wave_slots{1};

    template <size_t... Is>
    constexpr ActiveCudaTierStore(std::index_sequence<Is...>) noexcept
        : flag_words{{ {kDefaultCudaTierFlagWords[Is]}... }} {}

    constexpr ActiveCudaTierStore() noexcept
        : ActiveCudaTierStore(std::make_index_sequence<kCudaTierFlagWords>{}) {}
};

static_assert(std::tuple_size<decltype(ActiveCudaTierStore::flag_words)>::value == kCudaTierFlagWords,
              "ActiveCudaTierStore::flag_words must have kCudaTierFlagWords words");
static_assert(kCudaTierFlagWords <= kCudaTierRawBoolWords,
              "kCudaTierFlagWords exceeds ActiveCudaTierRawStore::bool_words capacity (bump kCudaTierRawBoolWords)");

struct CudaTierIntFieldDesc {
    int CudaTierDefaults::*member;
    const char* name;
};

inline constexpr CudaTierIntFieldDesc kCudaTierIntFields[] = {
    {&CudaTierDefaults::win_mirror_default, "win_mirror_default"},
    {&CudaTierDefaults::win_read_ahead_default, "win_read_ahead_default"},
    {&CudaTierDefaults::pinned_row_ring_mib, "pinned_row_ring_mib"},
    {&CudaTierDefaults::cuda_agg_win_outer, "cuda_agg_win_outer"},
    {&CudaTierDefaults::cuda_agg_ring_stage, "cuda_agg_ring_stage"},
    {&CudaTierDefaults::cuda_agg_ring_stage_cap_mib, "cuda_agg_ring_stage_cap_mib"},
    {&CudaTierDefaults::ple_win_stride, "ple_win_stride"},
    {&CudaTierDefaults::partial_writing_chunk, "partial_writing_chunk"},
    {&CudaTierDefaults::cuda_pinned_park_mib, "cuda_pinned_park_mib"},
    {&CudaTierDefaults::win_pvm_stage, "win_pvm_stage"},
    {&CudaTierDefaults::default_prompt_batch, "default_prompt_batch"},
    {&CudaTierDefaults::default_solo_prompt_batch, "default_solo_prompt_batch"},
    {&CudaTierDefaults::q8_prefill_grp, "q8_prefill_grp"},
    {&CudaTierDefaults::mtp_draft_tier0_rows, "mtp_draft_tier0_rows"},
    {&CudaTierDefaults::flash128_v2_mode, "flash128_v2_mode"},
    {&CudaTierDefaults::nvfp4_prefill_mode, "nvfp4_prefill_mode"},
    {&CudaTierDefaults::nvfp4_gu_tile_n, "nvfp4_gu_tile_n"},
    {&CudaTierDefaults::nvfp4_min_rows, "nvfp4_min_rows"},
    {&CudaTierDefaults::muse_prompt_batch, "muse_prompt_batch"},
    {&CudaTierDefaults::cuda_muse_batch_df2_max_c, "cuda_muse_batch_df2_max_c"},
    {&CudaTierDefaults::cuda_muse_batch_df2_max_r, "cuda_muse_batch_df2_max_r"},
    {&CudaTierDefaults::cuda_batch_mtp_k_mode, "cuda_batch_mtp_k_mode"},
    {&CudaTierDefaults::cuda_step_rmax, "cuda_step_rmax"},
    {&CudaTierDefaults::vram_reserve_cap_mib, "vram_reserve_cap_mib"},
    {&CudaTierDefaults::cuda_qsa_score_l2_cap_mib, "cuda_qsa_score_l2_cap_mib"},
    {&CudaTierDefaults::cuda_batch_df2_wide_slots, "cuda_batch_df2_wide_slots"},
    {&CudaTierDefaults::cuda_agg_async_return_min_tokens, "cuda_agg_async_return_min_tokens"},
    {&CudaTierDefaults::auto_ple_direct_min_mib, "auto_ple_direct_min_mib"},
    {&CudaTierDefaults::cuda_ul_prefill_wave_slots, "cuda_ul_prefill_wave_slots"},
};

inline constexpr size_t kCudaTierIntFieldCount =
    sizeof(kCudaTierIntFields) / sizeof(kCudaTierIntFields[0]);
static_assert(kCudaTierIntFieldCount <= kCudaTierRawIntSlots,
              "kCudaTierIntFieldCount exceeds ActiveCudaTierRawStore::int_slots capacity (bump kCudaTierRawIntSlots)");

inline int resolve_cuda_tier_bool_slot(const char* name) noexcept {
    if (!name || !*name) return -1;
    for (size_t i = 0; i < kCudaTierBoolFieldCount; ++i) {
        if (std::strcmp(kCudaTierBoolFlags[i].name, name) == 0) {
            return static_cast<int>(kCudaTierBoolFlags[i].bit);
        }
    }
    return -1;
}

inline int resolve_cuda_tier_int_slot(const char* name) noexcept {
    if (!name || !*name) return -1;
    for (size_t i = 0; i < kCudaTierIntFieldCount; ++i) {
        if (std::strcmp(kCudaTierIntFields[i].name, name) == 0) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

inline void sync_cuda_tier_raw_store(const CudaTierDefaults& d, const CudaTierFlagWords& flag_words) noexcept {
    ActiveCudaTierRawStore& raw = active_cuda_tier_raw_store();
    for (size_t w = 0; w < kCudaTierFlagWords; ++w) {
        raw.bool_words[w].store(flag_words[w], std::memory_order_release);
    }
    for (size_t w = kCudaTierFlagWords; w < kCudaTierRawBoolWords; ++w) {
        raw.bool_words[w].store(0u, std::memory_order_release);
    }
    for (size_t i = 0; i < kCudaTierIntFieldCount; ++i) {
        raw.int_slots[i].store(static_cast<int32_t>(d.*(kCudaTierIntFields[i].member)), std::memory_order_release);
    }
    // Publish resolvers AFTER slot arrays so first-time query readers see initialized values.
    raw.bool_slot_resolver.store(&resolve_cuda_tier_bool_slot, std::memory_order_release);
    raw.int_slot_resolver.store(&resolve_cuda_tier_int_slot, std::memory_order_release);
    raw.muse_nvfp4_high_sm_fn.store(&cuda_muse_nvfp4_high_sm_device, std::memory_order_release);
    raw.muse_attn_high_sm_fn.store(&cuda_muse_attn_high_sm_device, std::memory_order_release);
}

inline void sync_cuda_tier_raw_store(const CudaTierDefaults& d) noexcept {
    sync_cuda_tier_raw_store(d, pack_cuda_tier_flag_words(d));
}

inline ActiveCudaTierStore& active_cuda_tier_store() noexcept {
    static ActiveCudaTierStore store{};
    return store;
}

}  // namespace detail

/// Publish the active runtime CUDA tier defaults snapshot (thread-safe, tear-free).
inline void set_active_cuda_tier_defaults(const CudaTierDefaults& d) noexcept {
    const detail::CudaTierFlagWords flag_words = detail::pack_cuda_tier_flag_words(d);
    detail::ActiveCudaTierStore& st = detail::active_cuda_tier_store();
    uint64_t cur = st.seq.load(std::memory_order_relaxed);
    for (;;) {
        if ((cur & 1u) != 0u) {
            cur = st.seq.load(std::memory_order_relaxed);
            continue;
        }
        if (st.seq.compare_exchange_weak(cur, cur + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
            break;
        }
    }
    // Release fence ensures the odd sequence write is ordered before all relaxed payload stores on
    // weakly-ordered architectures (ARM64 / C++17 abstract machine), pairing with the reader's acquire fence.
    std::atomic_thread_fence(std::memory_order_release);
    for (size_t w = 0; w < detail::kCudaTierFlagWords; ++w) {
        st.flag_words[w].store(flag_words[w], std::memory_order_relaxed);
    }
    st.win_mirror.store(static_cast<int32_t>(d.win_mirror_default), std::memory_order_relaxed);
    st.win_read_ahead.store(static_cast<int32_t>(d.win_read_ahead_default), std::memory_order_relaxed);
    st.pinned_row_ring_mib.store(static_cast<int32_t>(d.pinned_row_ring_mib), std::memory_order_relaxed);
    st.draft_boost_bits.store(detail::float_to_u32(d.draft_cache_boost), std::memory_order_relaxed);
    st.cuda_agg_win_outer.store(static_cast<int32_t>(d.cuda_agg_win_outer), std::memory_order_relaxed);
    st.cuda_agg_ring_stage.store(static_cast<int32_t>(d.cuda_agg_ring_stage), std::memory_order_relaxed);
    st.cuda_agg_ring_stage_cap_mib.store(static_cast<int32_t>(d.cuda_agg_ring_stage_cap_mib),
                                         std::memory_order_relaxed);
    st.ple_win_stride.store(static_cast<int32_t>(d.ple_win_stride), std::memory_order_relaxed);
    st.partial_writing_chunk.store(static_cast<int32_t>(d.partial_writing_chunk), std::memory_order_relaxed);
    st.cuda_pinned_park_mib.store(static_cast<int32_t>(d.cuda_pinned_park_mib), std::memory_order_relaxed);
    st.win_pvm_stage.store(static_cast<int32_t>(d.win_pvm_stage), std::memory_order_relaxed);
    st.default_prompt_batch.store(static_cast<int32_t>(d.default_prompt_batch), std::memory_order_relaxed);
    st.default_solo_prompt_batch.store(static_cast<int32_t>(d.default_solo_prompt_batch), std::memory_order_relaxed);
    st.q8_prefill_grp.store(static_cast<int32_t>(d.q8_prefill_grp), std::memory_order_relaxed);
    st.mtp_draft_tier0_rows.store(static_cast<int32_t>(d.mtp_draft_tier0_rows), std::memory_order_relaxed);
    st.flash128_v2_mode.store(static_cast<int32_t>(d.flash128_v2_mode), std::memory_order_relaxed);
    st.nvfp4_prefill_mode.store(static_cast<int32_t>(d.nvfp4_prefill_mode), std::memory_order_relaxed);
    st.nvfp4_gu_tile_n.store(static_cast<int32_t>(d.nvfp4_gu_tile_n), std::memory_order_relaxed);
    st.nvfp4_min_rows.store(static_cast<int32_t>(d.nvfp4_min_rows), std::memory_order_relaxed);
    st.muse_prompt_batch.store(static_cast<int32_t>(d.muse_prompt_batch), std::memory_order_relaxed);
    st.cuda_muse_batch_df2_max_c.store(static_cast<int32_t>(d.cuda_muse_batch_df2_max_c), std::memory_order_relaxed);
    st.cuda_muse_batch_df2_max_r.store(static_cast<int32_t>(d.cuda_muse_batch_df2_max_r), std::memory_order_relaxed);
    st.cuda_batch_mtp_k_mode.store(static_cast<int32_t>(d.cuda_batch_mtp_k_mode), std::memory_order_relaxed);
    st.cuda_step_rmax.store(static_cast<int32_t>(d.cuda_step_rmax), std::memory_order_relaxed);
    st.vram_reserve_cap_mib.store(static_cast<int32_t>(d.vram_reserve_cap_mib), std::memory_order_relaxed);
    st.cuda_qsa_score_l2_cap_mib.store(static_cast<int32_t>(d.cuda_qsa_score_l2_cap_mib), std::memory_order_relaxed);
    st.cuda_batch_df2_wide_slots.store(static_cast<int32_t>(d.cuda_batch_df2_wide_slots), std::memory_order_relaxed);
    st.solo_dcut_min_slope_bits.store(detail::double_to_u64(d.solo_dcut_min_slope), std::memory_order_relaxed);
    st.cuda_agg_async_return_min_tokens.store(static_cast<int32_t>(d.cuda_agg_async_return_min_tokens),
                                              std::memory_order_relaxed);
    st.auto_ple_direct_min_mib.store(static_cast<int32_t>(d.auto_ple_direct_min_mib), std::memory_order_relaxed);
    st.cuda_ul_prefill_wave_slots.store(static_cast<int32_t>(d.cuda_ul_prefill_wave_slots), std::memory_order_relaxed);
    detail::sync_cuda_tier_raw_store(d, flag_words);
    st.seq.store(cur + 2u, std::memory_order_release);
}

/// Read the active runtime CUDA tier defaults snapshot (lock-free, tear-free).
inline CudaTierDefaults active_cuda_tier_defaults() noexcept {
    const detail::ActiveCudaTierStore& st = detail::active_cuda_tier_store();
    for (;;) {
        const uint64_t s1 = st.seq.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u) continue;
        detail::CudaTierFlagWords flag_words{};
        for (size_t w = 0; w < detail::kCudaTierFlagWords; ++w) {
            flag_words[w] = st.flag_words[w].load(std::memory_order_relaxed);
        }
        const int32_t wm = st.win_mirror.load(std::memory_order_relaxed);
        const int32_t wra = st.win_read_ahead.load(std::memory_order_relaxed);
        const int32_t prr = st.pinned_row_ring_mib.load(std::memory_order_relaxed);
        const uint32_t db = st.draft_boost_bits.load(std::memory_order_relaxed);
        const int32_t awo = st.cuda_agg_win_outer.load(std::memory_order_relaxed);
        const int32_t ars = st.cuda_agg_ring_stage.load(std::memory_order_relaxed);
        const int32_t arsc = st.cuda_agg_ring_stage_cap_mib.load(std::memory_order_relaxed);
        const int32_t pws = st.ple_win_stride.load(std::memory_order_relaxed);
        const int32_t pwc = st.partial_writing_chunk.load(std::memory_order_relaxed);
        const int32_t cppm = st.cuda_pinned_park_mib.load(std::memory_order_relaxed);
        const int32_t wps = st.win_pvm_stage.load(std::memory_order_relaxed);
        const int32_t dpb = st.default_prompt_batch.load(std::memory_order_relaxed);
        const int32_t dspb = st.default_solo_prompt_batch.load(std::memory_order_relaxed);
        const int32_t qpg = st.q8_prefill_grp.load(std::memory_order_relaxed);
        const int32_t mdtr = st.mtp_draft_tier0_rows.load(std::memory_order_relaxed);
        const int32_t f128 = st.flash128_v2_mode.load(std::memory_order_relaxed);
        const int32_t nv4pf = st.nvfp4_prefill_mode.load(std::memory_order_relaxed);
        const int32_t gu_tn = st.nvfp4_gu_tile_n.load(std::memory_order_relaxed);
        const int32_t min_r = st.nvfp4_min_rows.load(std::memory_order_relaxed);
        const int32_t m_pb = st.muse_prompt_batch.load(std::memory_order_relaxed);
        const int32_t bdf2_mc = st.cuda_muse_batch_df2_max_c.load(std::memory_order_relaxed);
        const int32_t bdf2_mr = st.cuda_muse_batch_df2_max_r.load(std::memory_order_relaxed);
        const int32_t bmtp_km = st.cuda_batch_mtp_k_mode.load(std::memory_order_relaxed);
        const int32_t s_rmax = st.cuda_step_rmax.load(std::memory_order_relaxed);
        const int32_t vrc = st.vram_reserve_cap_mib.load(std::memory_order_relaxed);
        const int32_t qsl2 = st.cuda_qsa_score_l2_cap_mib.load(std::memory_order_relaxed);
        const int32_t bdf2_ws = st.cuda_batch_df2_wide_slots.load(std::memory_order_relaxed);
        const uint64_t sdms = st.solo_dcut_min_slope_bits.load(std::memory_order_relaxed);
        const int32_t armt = st.cuda_agg_async_return_min_tokens.load(std::memory_order_relaxed);
        const int32_t apdm = st.auto_ple_direct_min_mib.load(std::memory_order_relaxed);
        const int32_t cupws = st.cuda_ul_prefill_wave_slots.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s2 = st.seq.load(std::memory_order_relaxed);
        if (s1 == s2) {
            CudaTierDefaults d{};
            detail::unpack_cuda_tier_flag_words(flag_words, d);
            d.win_mirror_default = static_cast<int>(wm);
            d.win_read_ahead_default = static_cast<int>(wra);
            d.pinned_row_ring_mib = static_cast<int>(prr);
            d.draft_cache_boost = detail::u32_to_float(db);
            d.cuda_agg_win_outer = static_cast<int>(awo);
            d.cuda_agg_ring_stage = static_cast<int>(ars);
            d.cuda_agg_ring_stage_cap_mib = static_cast<int>(arsc);
            d.ple_win_stride = static_cast<int>(pws);
            d.partial_writing_chunk = static_cast<int>(pwc);
            d.cuda_pinned_park_mib = static_cast<int>(cppm);
            d.win_pvm_stage = static_cast<int>(wps);
            d.default_prompt_batch = static_cast<int>(dpb);
            d.default_solo_prompt_batch = static_cast<int>(dspb);
            d.q8_prefill_grp = static_cast<int>(qpg);
            d.mtp_draft_tier0_rows = static_cast<int>(mdtr);
            d.flash128_v2_mode = static_cast<int>(f128);
            d.nvfp4_prefill_mode = static_cast<int>(nv4pf);
            d.nvfp4_gu_tile_n = static_cast<int>(gu_tn);
            d.nvfp4_min_rows = static_cast<int>(min_r);
            d.muse_prompt_batch = static_cast<int>(m_pb);
            d.cuda_muse_batch_df2_max_c = static_cast<int>(bdf2_mc);
            d.cuda_muse_batch_df2_max_r = static_cast<int>(bdf2_mr);
            d.cuda_batch_mtp_k_mode = static_cast<int>(bmtp_km);
            d.cuda_step_rmax = static_cast<int>(s_rmax);
            d.vram_reserve_cap_mib = static_cast<int>(vrc);
            d.cuda_qsa_score_l2_cap_mib = static_cast<int>(qsl2);
            d.cuda_batch_df2_wide_slots = static_cast<int>(bdf2_ws);
            d.solo_dcut_min_slope = detail::u64_to_double(sdms);
            d.cuda_agg_async_return_min_tokens = static_cast<int>(armt);
            d.auto_ple_direct_min_mib = static_cast<int>(apdm);
            d.cuda_ul_prefill_wave_slots = static_cast<int>(cupws);
            return d;
        }
    }
}

/// Cross-backend runtime helper applying the active CUDA tier's vram_reserve_cap_mib to default_reserve_mib().
/// Compiles to an identity no-op on non-CUDA builds (Metal, HIP, SYCL).
inline int resolve_cuda_auto_reserve_mib(int default_mib, bool explicit_reserve,
                                         bool partial_expected = true) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return resolve_cuda_default_reserve_mib(default_mib, active_cuda_tier_defaults().vram_reserve_cap_mib,
                                            explicit_reserve, cuda_autotune_enabled(), partial_expected);
#else
    (void) explicit_reserve;
    (void) partial_expected;
    return default_mib;
#endif
}

/// Cross-backend runtime helper for tier-enabled GDN read-only verify under --batch > 0 on partial cache.
/// Always returns false on non-CUDA builds (Metal, HIP, SYCL).
inline bool cuda_batch_partial_gdn_ro_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return active_cuda_tier_defaults().batch_partial_gdn_ro;
#else
    return false;
#endif
}

namespace detail {
inline std::atomic<int>& cuda_hk_regslab_ple_mlock_override_ref() noexcept {
    static std::atomic<int> ov{-1};  // -1 = tier default, 0 = off, 1 = on
    return ov;
}
}  // namespace detail

/// Test-only runtime override for cuda_hk_regslab_ple_mlock (-1 = tier default, 0 = off, 1 = on).
inline void set_cuda_hk_regslab_ple_mlock_override_for_test(int mode) noexcept {
    detail::cuda_hk_regslab_ple_mlock_override_ref().store(mode, std::memory_order_release);
}

/// Pure resolver: explicit test override wins; otherwise requires both autotune_on and tier_default.
inline constexpr bool resolve_cuda_hk_regslab_ple_mlock_enabled(int test_override, bool autotune_on,
                                                                bool tier_default) noexcept {
    if (test_override >= 0) return test_override != 0;
    return autotune_on && tier_default;
}

/// Cross-backend runtime gate for Linux CUDA NUMA-interleaved registered host-KV slabs and bounded PLE mlock.
/// Strictly false on non-Linux, Metal, SYCL, HIP, non-whitelisted tiers, and STRATA_CUDA_AUTOTUNE=0.
inline bool cuda_hk_regslab_ple_mlock_enabled() noexcept {
#if defined(__linux__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIPCC__)
    const int ov = detail::cuda_hk_regslab_ple_mlock_override_ref().load(std::memory_order_acquire);
    return resolve_cuda_hk_regslab_ple_mlock_enabled(
        ov, cuda_autotune_enabled(), active_cuda_tier_defaults().cuda_hk_regslab_ple_mlock);
#else
    return false;
#endif
}

/// Cross-backend runtime helper for deferred --batch > 0 GDN read-only verify reserve margin.
/// Preserves legacy `max(min_margin, res_bytes) + post_cache` identically on non-CUDA builds, unmeasured tiers,
/// and whenever `--vram-reserve-mib` is explicitly set.
inline size_t cuda_batch_ro_verify_reserve_margin(size_t min_margin, size_t res_bytes,
                                                  size_t post_cache, bool all_cached,
                                                  bool explicit_reserve) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return resolve_cuda_batch_ro_verify_reserve_margin(min_margin, res_bytes, post_cache, all_cached,
                                                       explicit_reserve, cuda_batch_partial_gdn_ro_enabled());
#else
    (void) all_cached;
    (void) explicit_reserve;
    const size_t base = min_margin > res_bytes ? min_margin : res_bytes;
    return base > (~size_t(0)) - post_cache ? (~size_t(0)) : (base + post_cache);
#endif
}

/// Reset the active runtime CUDA tier defaults snapshot to the exact pre-Phase-4 baseline.
inline void reset_active_cuda_tier_defaults() noexcept {
    set_active_cuda_tier_defaults(CudaTierDefaults{});
}

// ---- Multi-engine owner-stack registration for active_cuda_tier_defaults() ----

/// Register or update `owner` on the mutex-protected owner stack (moving an existing entry to the top)
/// and publish the stack top to active_cuda_tier_defaults().
void register_cuda_tier_owner(const void* owner, const CudaTierDefaults& d) noexcept;

/// Remove `owner` from the owner stack and publish the new stack top (or baseline defaults if empty).
void unregister_cuda_tier_owner(const void* owner) noexcept;

/// Lookup `owner`'s currently registered defaults on the owner stack; returns false if not registered.
bool find_cuda_tier_owner(const void* owner, CudaTierDefaults& out) noexcept;

// ---- Test overrides & startup diagnostics ----

/// Test-only runtime topology override (copies *topo; pass nullptr to reset to real hardware).
void set_cuda_hw_topo_override_for_test(const CudaHwTopo* topo);

/// Test-only runtime override for cuda_win8g_low_ram_enabled(): -1 = env, 0 = off, 1 = on.
void set_cuda_win8g_low_ram_override_for_test(int mode);

/// Format active CUDA tier auto-coalesce INFO flags (empty when none are active or STRATA_CUDA_AUTOTUNE=0).
inline std::string format_cuda_info_auto_flags(const CudaTierDefaults& d) {
    std::string out;
    if (d.coalesce_warm_unread) out += " coalesce_warm_unread_auto=1";
    if (d.coalesce_shared_prefix_bco_auto) out += " coalesce_shared_prefix_bco_auto=1";
    if (d.coalesce_wave_stabilize_auto) out += " coalesce_wave_stabilize_auto=1";
    return out;
}

/// Emit active CUDA tier auto-coalesce INFO flags to stdout.
inline void print_cuda_info_auto_flags() noexcept {
    try {
        const std::string flags = format_cuda_info_auto_flags(active_cuda_tier_defaults());
        if (!flags.empty()) std::fputs(flags.c_str(), stdout);
    } catch (...) {
    }
}

/// Print one concise startup CUDA topology summary line to stderr.
void log_cuda_hw_topo(int device, const CudaTierContext& ctx, bool latched_fp16_tc = false,
                      int early_draft_screen = -1);

}  // namespace strata::poly::cuda_detail
