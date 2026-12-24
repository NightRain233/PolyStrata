// src/poly/cuda_step_r64.hpp - Opt-in CUDA high-concurrency decode scaling switches
// (STRATA_POLY_CUDA_STEP_R64=1, STRATA_POLY_CUDA_GPU_EMBED=1; both Default-OFF, always false on HIP/Metal/SYCL).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

inline constexpr int kCudaStepR64MaxRows = 64;

inline bool parse_cuda_flag_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1';
}

namespace detail {
inline std::atomic<int>& cuda_step_r64_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& cuda_gpu_embed_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
}  // namespace detail

/// Test override for STRATA_POLY_CUDA_STEP_R64 (-1 = read env, 0 = force off, 1 = force on on CUDA).
inline void cuda_step_r64_override(int mode) noexcept {
    detail::cuda_step_r64_override_ref().store(mode, std::memory_order_relaxed);
}

/// Test override for STRATA_POLY_CUDA_GPU_EMBED (-1 = read env, 0 = force off, 1 = force on on CUDA).
inline void cuda_gpu_embed_override(int mode) noexcept {
    detail::cuda_gpu_embed_override_ref().store(mode, std::memory_order_relaxed);
}

/// True when STRATA_POLY_CUDA_STEP_R64=1 on CUDA (default OFF; always false on HIP/Metal/SYCL).
inline bool cuda_step_r64_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const int ov = detail::cuda_step_r64_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_CUDA_STEP_R64");
        return parse_cuda_flag_env(v);
    }();
    return env_on;
#else
    return false;
#endif
}

/// True when STRATA_POLY_CUDA_GPU_EMBED=1 on CUDA (default OFF; always false on HIP/Metal/SYCL).
inline bool cuda_gpu_embed_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const int ov = detail::cuda_gpu_embed_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_CUDA_GPU_EMBED");
        return parse_cuda_flag_env(v);
    }();
    return env_on;
#else
    return false;
#endif
}

/// Exact row capacity for CUDA R=32..64 all-cached single-GPU step() decode.
inline int compute_cuda_step_r64_cap(int rows, int buf_rows, int n_used, int card_rows,
                                     int max_group_slots = 512, int wlogits_rows = 0,
                                     int d_picks_rows = 0) noexcept {
    if (rows < 1 || buf_rows < 1) return 0;
    const int by_card = n_used > 0 ? std::max(1, card_rows / n_used) : kCudaStepR64MaxRows;
    const int by_grp = (n_used > 0 && max_group_slots > 0)
                           ? std::max(1, max_group_slots / n_used)
                           : kCudaStepR64MaxRows;
    int cap = std::min({rows, buf_rows, kCudaStepR64MaxRows, by_card, by_grp});
    if (wlogits_rows > 0) cap = std::min(cap, wlogits_rows);
    if (d_picks_rows > 0) cap = std::min(cap, d_picks_rows);
    return std::max(1, cap);
}

/// Pure eligibility predicate for CUDA R=32..64 all-cached single-GPU step() decode.
/// Requires compute_cuda_step_r64_cap(...) >= 32 so step_rows_alone() never regresses below baseline 31.
inline bool compute_cuda_step_r64_active(bool flag_enabled, bool all_cached, bool split, bool has_next,
                                         bool dump, int batch, int rows, int buf_rows,
                                         int n_used, int card_rows, int max_group_slots = 512,
                                         int wlogits_rows = 0, int d_picks_rows = 0) noexcept {
    if (!flag_enabled || !all_cached || split || has_next || dump || batch <= 0 ||
        rows < 32 || buf_rows < 32 || n_used <= 0 ||
        static_cast<int64_t>(n_used) * 32 > static_cast<int64_t>(card_rows)) {
        return false;
    }
    return compute_cuda_step_r64_cap(rows, buf_rows, n_used, card_rows, max_group_slots,
                                     wlogits_rows, d_picks_rows) >= 32;
}

}  // namespace strata::poly
