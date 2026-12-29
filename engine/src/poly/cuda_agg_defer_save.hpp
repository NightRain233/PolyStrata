#pragma once
// src/poly/cuda_agg_defer_save.hpp - Pure C++17 policy and 4-slot (2-slot fallback) snapshot reservation helpers for
// opt-in deferred save_layer() D2H during cuda_agg prefill (STRATA_POLY_CUDA_AGG_DEFER_SAVE=1, CUDA only).
//
// Zero CUDA/HIP/Metal/SYCL/Windows headers so all backends and standalone host unit tests share the exact logic.

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <cstddef>
#include <cstdlib>
#include <limits>

namespace strata::poly {

inline constexpr int kCudaAggSaveSnapSlots = 4;
inline constexpr int kCudaAggSaveSnapFallbackSlots = 2;
inline constexpr size_t kCudaAggSaveSnapSlotBytes = 4u * 1024u * 1024u;
inline constexpr size_t kCudaAggSaveSnapTotalBytes =
    static_cast<size_t>(kCudaAggSaveSnapSlots) * kCudaAggSaveSnapSlotBytes;
inline constexpr size_t kCudaAggSaveSnapFallbackBytes =
    static_cast<size_t>(kCudaAggSaveSnapFallbackSlots) * kCudaAggSaveSnapSlotBytes;
inline constexpr size_t kCudaAggSaveSnapAlign = 16u;

namespace detail {

constexpr char defer_save_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool defer_save_ascii_ieq(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    size_t i = 0;
    while (a[i] != '\0' && b[i] != '\0') {
        if (defer_save_ascii_lower(a[i]) != b[i]) return false;
        ++i;
    }
    return a[i] == '\0' && b[i] == '\0';
}

}  // namespace detail

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_CUDA_AGG_DEFER_SAVE.
/// Returns true ONLY for "1", "true", "on", "yes" (default false).
constexpr bool parse_cuda_agg_defer_save_env(const char* val) noexcept {
    return detail::defer_save_ascii_ieq(val, "1") || detail::defer_save_ascii_ieq(val, "true") ||
           detail::defer_save_ascii_ieq(val, "on") || detail::defer_save_ascii_ieq(val, "yes");
}

/// Process-level switch for deferred save_layer() D2H via D2D snapshot + dedicated save_st_ stream.
/// Compiles to false on Metal, SYCL, and HIP; explicit env overrides CudaTierDefaults on CUDA.
inline bool cuda_agg_defer_save_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_AGG_DEFER_SAVE");
        if (!v) return -1;
        return parse_cuda_agg_defer_save_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_agg_defer_save;
#else
    return false;
#endif
}

struct PendingSaveD2h {
    void* host_dst = nullptr;
    size_t snap_off = 0;
    size_t bytes = 0;
};

/// Reserves a 16-byte aligned slice of `bytes` inside a snapshot slot of capacity `slot_bytes`.
/// Overflow-safe; returns false without mutating `off` or `out_off` if `bytes == 0` or it does not fit.
constexpr bool cuda_agg_defer_save_try_reserve(size_t& off, size_t slot_bytes, size_t bytes,
                                               size_t& out_off) noexcept {
    if (bytes == 0u) return false;
    constexpr size_t kMask = kCudaAggSaveSnapAlign - 1u;
    if (off > std::numeric_limits<size_t>::max() - kMask) return false;
    const size_t aligned = (off + kMask) & ~kMask;
    if (aligned > slot_bytes || bytes > slot_bytes - aligned) return false;
    out_off = aligned;
    off = aligned + bytes;
    return true;
}

}  // namespace strata::poly
