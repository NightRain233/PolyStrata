// Pure-C++17 opt-in policy and eligibility predicates for CUDA fused HC/GR norm -> direct q8_planes
// activation quantization (STRATA_POLY_GR_NORM_Q8_FUSED=1, default OFF).
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstdlib>

namespace strata::poly {

constexpr int kGrNormQ8TypeQ8_0 = 8;
constexpr int kGrNormQ8TypeBF16 = 30;
constexpr int kGrNormQ8TypeQ8Planes = 1002;

namespace detail {

constexpr char gr_norm_q8_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool gr_norm_q8_eq_ascii_ci(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    while (*a != '\0' && *b != '\0') {
        if (gr_norm_q8_ascii_lower(*a) != *b) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

constexpr bool gr_norm_q8_is_supported_type(int ggml_type) noexcept {
    return ggml_type == kGrNormQ8TypeQ8_0 || ggml_type == kGrNormQ8TypeQ8Planes;
}

inline std::atomic<int>& gr_norm_q8_fused_override_slot() noexcept {
    static std::atomic<int> mode{-1};
    return mode;
}

inline std::atomic<int>& gr_norm_q8_fused_env_cache_slot() noexcept {
    static std::atomic<int> cached{-2};  // -2 = uninitialized, -1 = unset/empty, 0 = explicit off, 1 = explicit on
    return cached;
}

}  // namespace detail

/// Test-only override for gr_norm_q8_fused_enabled() / gr_norm_q8_fused_explicit_off():
/// -1 = normal (env -> CudaTierDefaults), 0 = force off, 1 = force on, 2 = bypass cached env (follow CudaTierDefaults).
inline void set_gr_norm_q8_fused_override_for_test(int mode) noexcept {
    detail::gr_norm_q8_fused_override_slot().store(mode, std::memory_order_release);
}

/// Resets cached STRATA_POLY_GR_NORM_Q8_FUSED env state for unit tests mutating process environment variables.
inline void reset_gr_norm_q8_fused_env_cache_for_test() noexcept {
    detail::gr_norm_q8_fused_env_cache_slot().store(-2, std::memory_order_release);
}

/// Strict ASCII case-insensitive env parser: accepts "1", "true", "on", "yes" only; default false.
constexpr bool parse_gr_norm_q8_fused_env(const char* val) noexcept {
    if (!val || *val == '\0') return false;
    return detail::gr_norm_q8_eq_ascii_ci(val, "1") || detail::gr_norm_q8_eq_ascii_ci(val, "true") ||
           detail::gr_norm_q8_eq_ascii_ci(val, "on") || detail::gr_norm_q8_eq_ascii_ci(val, "yes");
}

namespace detail {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
inline int gr_norm_q8_fused_env_state() noexcept {
    int cached = gr_norm_q8_fused_env_cache_slot().load(std::memory_order_acquire);
    if (cached == -2) {
        const char* v = env::env_nonempty_str("STRATA_POLY_GR_NORM_Q8_FUSED");
        cached = !v ? -1 : (parse_gr_norm_q8_fused_env(v) ? 1 : 0);
        gr_norm_q8_fused_env_cache_slot().store(cached, std::memory_order_release);
    }
    return cached;
}
#endif

}  // namespace detail

/// True when STRATA_POLY_GR_NORM_Q8_FUSED was explicitly set to a falsy value (e.g. "0")
/// or forced OFF via set_gr_norm_q8_fused_override_for_test(0).
/// Always false on Metal, SYCL, and HIP (where the feature is unconditionally off).
inline bool gr_norm_q8_fused_explicit_off() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = detail::gr_norm_q8_fused_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return true;
    if (ov == 1 || ov == 2) return false;
    return detail::gr_norm_q8_fused_env_state() == 0;
#else
    return false;
#endif
}

/// True when CUDA fused GR norm -> q8_planes activation quantization is enabled
/// (explicit env overrides CudaTierDefaults; always false on Metal, SYCL, and HIP).
inline bool gr_norm_q8_fused_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = detail::gr_norm_q8_fused_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    if (ov != 2) {
        const int env_st = detail::gr_norm_q8_fused_env_state();
        if (env_st >= 0) return env_st != 0;
    }
    return cuda_detail::active_cuda_tier_defaults().gr_norm_q8_fused;
#else
    return false;
#endif
}

struct GrNormQ8Eligibility {
    bool opt_in = false;
    bool gr_up_fusable = false;
    bool q_first = false;
    int n = 0;
    int n_embd = 0;
    int hc = 0;
    bool merged_down_inject = false;
    int w_first_type = 0;
    float w_first_scale = 0.0f;
    int w_first_n_in = 0;
    int w_first_n_out = 0;
    bool has_inject = false;
    int inject_type = 0;
    float inject_scale = 0.0f;
    int inject_n_in = 0;
    int inject_n_out = 0;
};

/// Pure predicate for whether `w.up` in `Qwen4::gr_up_tc_ready()` can be consumed directly as BF16
/// (native kTypeBF16) or dequantized to BF16 via `prefill_q8::dequant_planes_to_bf16` (kTypeQ8Planes)
/// or `strata::kernels::dequant_bf16`.
constexpr bool gr_up_bf16_dequant_ready(int w_up_type, bool strata_dequant_supported,
                                        int w_up_n_out, int w_up_n_in,
                                        bool w_up_aligned16, bool gr_wup_aligned16) noexcept {
    if (w_up_type == kGrNormQ8TypeBF16) {
        return w_up_n_out > 0 && w_up_n_in > 0 && (w_up_n_in % 32) == 0 && w_up_aligned16;
    }
    if (w_up_type == kGrNormQ8TypeQ8Planes) {
        return w_up_n_out > 0 && w_up_n_in > 0 && (w_up_n_in % 32) == 0 &&
               w_up_aligned16 && gr_wup_aligned16;
    }
    return strata_dequant_supported;
}

/// Pure eligibility predicate for fused GR norm -> direct q8_planes activation quantization + DenseTc::mul_q8_prepared.
constexpr bool gr_norm_q8_fused_eligible(const GrNormQ8Eligibility& e) noexcept {
    if (!e.opt_in || !e.gr_up_fusable || e.q_first) return false;
    if (e.n < 32 || e.n_embd != 2048 || e.hc != 4) return false;
    if (!detail::gr_norm_q8_is_supported_type(e.w_first_type)) return false;
    if (e.w_first_scale != 1.0f || e.w_first_n_in != 8192 || e.w_first_n_out < 32) return false;
    if (!e.merged_down_inject && e.has_inject) {
        if (!detail::gr_norm_q8_is_supported_type(e.inject_type)) return false;
        if (e.inject_scale != 1.0f || e.inject_n_in != 8192 || e.inject_n_out < 1) return false;
        // DenseTc::mul_q8_prepared requires n_out >= 32 for kTypeQ8Planes; narrow inject uses Q8_0.
        if (e.inject_type == kGrNormQ8TypeQ8Planes && e.inject_n_out < 32) return false;
    }
    return true;
}

}  // namespace strata::poly
