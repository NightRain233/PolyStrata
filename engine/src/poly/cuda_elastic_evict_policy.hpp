// src/poly/cuda_elastic_evict_policy.hpp - Pure C++17 policies for CUDA elastic-KV
// expert eviction retention, call-major/prompt-trim preservation, and Qwen4 dead-VRAM
// scratch trimming. Zero GPU/OS headers; safe on CUDA, HIP, SYCL, Metal, and host tests.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Decisions for Engine::shrink_cache() under transient elastic-KV pressure during read().
struct CudaElasticEvictDecision {
    /// Give draft MoE layer (il == n_layer_, whose experts never run during read())
    /// strictly lowest retention priority so it absorbs eviction before any trunk layer.
    bool draft_evict_first = false;
    /// Defer launching start_swaps() and start_async_ranker() during transient read() elastic-KV
    /// eviction; end_read() refills evicted slots and starts swaps/ranker if !all_cached() persists.
    bool suppress_transient_ranker = false;
};

constexpr CudaElasticEvictDecision cuda_elastic_evict_policy(
    bool is_cuda_native,
    bool started_all_cached,
    bool in_read,
    bool has_draft_moe_layer,
    int cached_experts,
    int total_experts,
    bool trunk_all_cached) noexcept {
    CudaElasticEvictDecision d{};
    if (!is_cuda_native || !started_all_cached || !in_read) {
        return d;
    }
    d.draft_evict_first = has_draft_moe_layer;
    const bool high_residency =
        total_experts > 0 && cached_experts > 0 &&
        static_cast<int64_t>(cached_experts) * 10 >= static_cast<int64_t>(total_experts) * 9;
    d.suppress_transient_ranker = trunk_all_cached || high_residency;
    return d;
}

/// Keep single-sequence read() (n_co == 0) on call-major eval() instead of falling into
/// non-aggregated layer_major_read_ when cuda_agg is inactive and trunk layers remain
/// resident (or resident-started CUDA residency stays >= 90%).
constexpr bool cuda_elastic_stay_call_major(
    bool is_cuda_native,
    bool started_all_cached,
    bool cuda_agg_plan_ok,
    bool trunk_all_cached,
    int cached_experts,
    int total_experts) noexcept {
    if (!is_cuda_native || cuda_agg_plan_ok) {
        return false;
    }
    if (trunk_all_cached) {
        return true;
    }
    return started_all_cached && total_experts > 0 && cached_experts > 0 &&
           static_cast<int64_t>(cached_experts) * 10 >= static_cast<int64_t>(total_experts) * 9;
}

/// Preserve NVFP4 Ada trimmed prompt buffers and zero-sync run() overlap when all trunk
/// MoE layers remain resident after transient draft-layer elastic-KV eviction.
constexpr bool cuda_elastic_keep_prompt_trim(
    bool all_cached,
    bool is_cuda_native,
    bool started_all_cached,
    bool trunk_all_cached) noexcept {
    return all_cached || (is_cuda_native && started_all_cached && trunk_all_cached);
}

/// Inputs for Qwen4::assign_scratch() CUDA dead-scratch omission policy.
struct Qwen4CudaScratchTrimInputs {
    bool is_cuda_native = false;
    bool sm80_plus = false;
    int buf_rows = 0;
    int stage_rows = 0;
    bool dump = false;
    bool gdn_prompt_enabled = false;
    bool all_gdn_blocks_fused = false;
    int s_dim = 0;
    int k_heads = 0;
    int v_heads = 0;
    int batch = 0;
    int window = 0;
    bool two_scratch = false;
    bool gdn_state_bf16 = false;
    bool snap_f32 = false;
    bool multi_seg_attn_enabled = false;
    bool fattn_enabled = false;
    bool kv_ring_active = false;
    bool basinkv_on = false;
    bool nvfp4_kv = false;
    int head_dim = 0;
    int n_head = 0;
    int n_kv = 0;
};

/// Decisions for omitting unreachable CUDA prompt scratch slots in Qwen4::assign_scratch().
struct Qwen4CudaScratchTrimDecision {
    /// Omit recurrent split buffers proj_ and z_ when every CUDA GDN path reads qkv_gate_ directly.
    bool omit_gdn_split_bufs = false;
    /// Omit cuBLAS attend_batch() scratch awork_ when fattn_q8/fattn_f16 cover every >=kStageRows path.
    bool omit_awork = false;
};

constexpr Qwen4CudaScratchTrimDecision qwen4_cuda_scratch_trim_policy(
    const Qwen4CudaScratchTrimInputs& in) noexcept {
    Qwen4CudaScratchTrimDecision d{};
    if (!in.is_cuda_native || in.stage_rows <= 0 || in.buf_rows < in.stage_rows || in.dump) {
        return d;
    }
    const bool solo_window_safe =
        in.window < 16 || (in.two_scratch && in.window < in.stage_rows);
    const bool batch_gdn_safe =
        in.batch == 0 || (in.batch < 64 && in.snap_f32 && in.multi_seg_attn_enabled);
    d.omit_gdn_split_bufs =
        in.sm80_plus && in.gdn_prompt_enabled && in.all_gdn_blocks_fused && !in.gdn_state_bf16 &&
        in.s_dim == 128 && in.k_heads == 16 && (in.v_heads == 32 || in.v_heads == 48) &&
        solo_window_safe && batch_gdn_safe;
    d.omit_awork =
        !in.basinkv_on &&
        (in.nvfp4_kv ||
         (in.fattn_enabled && !in.kv_ring_active &&
          in.head_dim == 256 && in.n_kv > 0 && (in.n_head % in.n_kv) == 0 &&
          ((in.n_head / in.n_kv) == 8 || (in.n_head / in.n_kv) == 16)));
    return d;
}

}  // namespace strata::poly
