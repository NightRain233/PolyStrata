// src/poly/prefill_q8_fuse_policy.hpp - Pure C++17 host policy for opt-in CUDA prefill
// zero-roundtrip q8_planes fusions (STRATA_POLY_CUDA_PREFILL_FUSE_Q8P=1).
//
// Zero-roundtrip q8_planes sub-fusions (GDN/QSA/SwiGLU/GR-up direct q8p emission, sh_down row_gate
// sigmoid epilogue, and static pre-transposed weight scales) are 0-ULP bit-exact; fused BF16
// router+sh_gate_inp (`mul_bf16_with_shgate`) is numerically equivalent (~1e-6 FP32 reduction order).
//
// Zero CUDA/HIP/OS headers so all backends and standalone host tests share the exact logic.
#pragma once

#include <atomic>
#include <cstdlib>

namespace strata::poly {

namespace detail {

constexpr char prefill_q8_fuse_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool prefill_q8_fuse_ieq(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (prefill_q8_fuse_ascii_lower(*a) != *b) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline std::atomic<int>& prefill_q8_fuse_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

}  // namespace detail

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_CUDA_PREFILL_FUSE_Q8P:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/other -> false.
constexpr bool parse_prefill_q8_fuse_env(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') return false;
    return detail::prefill_q8_fuse_ieq(val, "1") ||
           detail::prefill_q8_fuse_ieq(val, "true") ||
           detail::prefill_q8_fuse_ieq(val, "on") ||
           detail::prefill_q8_fuse_ieq(val, "yes");
}

/// Test override for STRATA_POLY_CUDA_PREFILL_FUSE_Q8P: -1 = follow env, 0 = force OFF, 1 = force ON.
inline void prefill_q8_fuse_override(int mode) noexcept {
    detail::prefill_q8_fuse_override_slot().store(mode, std::memory_order_relaxed);
}

/// Process-level opt-in switch for CUDA prefill zero-roundtrip q8_planes fusions
/// (STRATA_POLY_CUDA_PREFILL_FUSE_Q8P=1, default OFF). Compiles to false on Metal, SYCL, and HIP.
inline bool prefill_q8_fuse_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = detail::prefill_q8_fuse_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() noexcept {
        const char* val = std::getenv("STRATA_POLY_CUDA_PREFILL_FUSE_Q8P");
        return parse_prefill_q8_fuse_env(val);
    }();
    return env_on;
#else
    return false;
#endif
}

}  // namespace strata::poly
