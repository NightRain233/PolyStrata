// src/poly/cuda_qsa_prefill_plan.hpp - Pure C++17 planner and policy helpers for
// decoupled L2-resident QSA prefill (score+topk -> single-launch attend).
// Zero CUDA, OS, or heavy headers.
#pragma once

#include "cuda_hw_topo.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Working-set cap for decoupled QSA score buffers (26 Mi floats = 104 MiB), sized to fit
/// inside Blackwell's 128 MiB L2 cache alongside `idx_pool` and `sel_ids` without spilling.
inline constexpr size_t kCudaQsaScoreL2CapFloats = size_t(26) << 20;

/// Converts an optional per-tier L2 score-buffer cap in MiB to floats.
/// Returns `kCudaQsaScoreL2CapFloats` unchanged when `cap_mib <= 0` (Blackwell default).
inline constexpr size_t cuda_qsa_score_l2_cap_floats(int cap_mib) noexcept {
    return (cap_mib > 0) ? ((static_cast<size_t>(cap_mib) << 20) / sizeof(float)) : kCudaQsaScoreL2CapFloats;
}

/// Exact float capacity of Qwen4's dead dense-attention `awork_` scratch slot during QSA prefill
/// (matches `Qwen4::assign_scratch()`).
inline constexpr size_t cuda_qsa_awork_floats(int buf_rows, int n_head, int head_dim, int stage_rows) noexcept {
    if (buf_rows < stage_rows || buf_rows <= 0 || n_head <= 0 || head_dim <= 0) return 0u;
    const size_t n = static_cast<size_t>(buf_rows);
    const size_t heads = n * static_cast<size_t>(n_head) * static_cast<size_t>(head_dim);
    return heads + heads / 2u + 1u + 3u * n * static_cast<size_t>(n_head);
}

struct CudaQsaDecoupledPlan {
    bool active = false;
    float* score_buf = nullptr;
    size_t score_cap = 0;
    int score_chunk = 0;
};

/// Plans decoupled L2-resident QSA score+topk chunking followed by a single full-batch attend launch.
/// Fails closed (`active = false`) whenever disabled, recording, device-indexed (`has_at`),
/// host-KV (`is_hk_rec`), single-chunk already (keeping short/4K regimes byte-identical), or
/// scratch buffers cannot hold at least one query row.
inline CudaQsaDecoupledPlan plan_cuda_qsa_decoupled(
    bool tier_enabled, bool is_recording, bool has_at, bool is_hk_rec,
    int n_qsa, int max_blocks, int buf_rows, int qsa_sel_cap, bool sel_ptrs_ok,
    float* score_ptr, size_t score_floats,
    float* awork_ptr, size_t awork_floats, bool awork_aligned16,
    size_t l2_cap_floats = kCudaQsaScoreL2CapFloats) noexcept {
    CudaQsaDecoupledPlan p{};
    if (!tier_enabled || is_recording || has_at || is_hk_rec ||
        n_qsa <= 16 || n_qsa > buf_rows || max_blocks <= 0 || qsa_sel_cap <= 0 ||
        !sel_ptrs_ok || !score_ptr || score_floats == 0u) {
        return p;
    }
    const size_t mb = static_cast<size_t>(max_blocks);
    const size_t base_fit = score_floats / mb;
    const int base_q_chunk = std::max(1, static_cast<int>(std::min<size_t>(static_cast<size_t>(n_qsa), base_fit)));
    if (n_qsa <= base_q_chunk) {
        return p;
    }
    float* cand_ptr = score_ptr;
    size_t cand_cap = score_floats;
    if (awork_ptr != nullptr && awork_aligned16 && awork_floats > score_floats) {
        cand_ptr = awork_ptr;
        cand_cap = awork_floats;
    }
    size_t eff_cap = std::min(cand_cap, l2_cap_floats);
    if (eff_cap < mb) {
        eff_cap = cand_cap;
        if (eff_cap < mb) return p;
    }
    const size_t fit = eff_cap / mb;
    const int score_chunk = std::max(1, static_cast<int>(std::min<size_t>(static_cast<size_t>(n_qsa), fit)));
    p.active = true;
    p.score_buf = cand_ptr;
    p.score_cap = eff_cap;
    p.score_chunk = score_chunk;
    return p;
}

namespace qsa_prefill_detail {
inline std::atomic<int>& cuda_qsa_decoupled_ov() noexcept {
    static std::atomic<int> ov{-1};  // -1 = defer to tier defaults, 0 = force off, 1 = force on
    return ov;
}
}  // namespace qsa_prefill_detail

/// Test override for decoupled L2-resident QSA prefill: -1 = tier default, 0 = off, 1 = on.
inline void q4_cuda_qsa_decoupled_override(int mode) noexcept {
    qsa_prefill_detail::cuda_qsa_decoupled_ov().store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_release);
}

/// True when decoupled L2-resident QSA prefill is active (verified tier default or test override;
/// STRATA_CUDA_AUTOTUNE=0 rolls back atomically; always false on Metal/SYCL/HIP).
inline bool q4_cuda_qsa_decoupled_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = qsa_prefill_detail::cuda_qsa_decoupled_ov().load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_qsa_decoupled_prefill;
#else
    return false;
#endif
}

/// Active tier's decoupled QSA score-buffer L2 working-set cap in floats
/// (falls back to `kCudaQsaScoreL2CapFloats` when unset or on non-CUDA builds).
inline size_t q4_cuda_qsa_score_l2_cap_floats() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_qsa_score_l2_cap_floats(cuda_detail::active_cuda_tier_defaults().cuda_qsa_score_l2_cap_mib);
#else
    return kCudaQsaScoreL2CapFloats;
#endif
}

}  // namespace strata::poly
