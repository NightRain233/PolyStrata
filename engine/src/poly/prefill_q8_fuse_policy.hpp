// src/poly/prefill_q8_fuse_policy.hpp - Pure C++17 host policy for opt-in CUDA prefill
// zero-roundtrip q8_planes fusions (STRATA_POLY_CUDA_PREFILL_FUSE_Q8P=1).
//
// Zero-roundtrip q8_planes sub-fusions (GDN/QSA/SwiGLU/GR-up direct q8p emission, sh_down row_gate
// sigmoid epilogue, and static pre-transposed weight scales) are 0-ULP bit-exact; fused BF16
// router+sh_gate_inp (`mul_bf16_with_shgate`) is numerically equivalent (~1e-6 FP32 reduction order).
//
// Zero CUDA/HIP/OS headers so all backends and standalone host tests share the exact logic.
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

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

inline std::atomic<int>& prefill_bf16_act_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& prefill_bf16_act_env_cache() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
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

/// Process-level switch for CUDA prefill zero-roundtrip q8_planes fusions
/// (STRATA_POLY_CUDA_PREFILL_FUSE_Q8P; explicit env overrides CudaTierDefaults). Compiles to false on Metal, SYCL, and HIP.
inline bool prefill_q8_fuse_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = detail::prefill_q8_fuse_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env_state = []() noexcept {
        const char* val = env::env_nonempty_str("STRATA_POLY_CUDA_PREFILL_FUSE_Q8P");
        if (!val) return -1;
        return parse_prefill_q8_fuse_env(val) ? 1 : 0;
    }();
    if (env_state >= 0) return env_state != 0;
    return cuda_detail::active_cuda_tier_defaults().prefill_q8_fuse;
#else
    return false;
#endif
}

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_CUDA_PREFILL_BF16_ACT:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/other -> false.
constexpr bool parse_prefill_bf16_act_env(const char* val) noexcept {
    return parse_prefill_q8_fuse_env(val);
}

/// Pure resolver combining STRATA_POLY_CUDA_PREFILL_BF16_ACT with STRATA_CUDA_AUTOTUNE atomic rollback.
constexpr bool resolve_prefill_bf16_act_env(const char* val, bool autotune_enabled) noexcept {
    return autotune_enabled && parse_prefill_bf16_act_env(val);
}

/// Test override for STRATA_POLY_CUDA_PREFILL_BF16_ACT: -1 = follow env + autotune, 0 = force OFF, 1 = force ON.
inline void prefill_bf16_act_override(int mode) noexcept {
    detail::prefill_bf16_act_override_slot().store(mode, std::memory_order_relaxed);
}

/// Resets cached STRATA_POLY_CUDA_PREFILL_BF16_ACT env state for unit tests mutating process environment variables.
inline void prefill_bf16_act_reset_env_cache_for_test() noexcept {
    detail::prefill_bf16_act_env_cache().store(-1, std::memory_order_relaxed);
}

namespace detail {
inline int prefill_bf16_act_env_state() noexcept {
    int cached = prefill_bf16_act_env_cache().load(std::memory_order_relaxed);
    if (cached < 0) {
        const char* raw = env::env_nonempty_str("STRATA_POLY_CUDA_PREFILL_BF16_ACT");
        if (!raw) cached = 0;
        else cached = parse_prefill_bf16_act_env(raw) ? 2 : 1;
        prefill_bf16_act_env_cache().store(cached, std::memory_order_relaxed);
    }
    return cached;
}
}  // namespace detail

/// True when native BF16 prefill residual / activations are explicitly rolled back via
/// STRATA_POLY_CUDA_PREFILL_BF16_ACT=0|false|off|no, prefill_bf16_act_override(0), or STRATA_CUDA_AUTOTUNE=0.
/// Compiles to true on Metal, SYCL, and HIP.
inline bool prefill_bf16_act_explicit_off() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = detail::prefill_bf16_act_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 0;
    if (!cuda_detail::cuda_autotune_enabled()) return true;
    return detail::prefill_bf16_act_env_state() == 1;
#else
    return true;
#endif
}

/// Process-level switch for native BF16 prefill residual & activation intermediates
/// (STRATA_POLY_CUDA_PREFILL_BF16_ACT; explicit env overrides CudaTierDefaults; requires prefill_q8_fuse_enabled();
/// forced OFF atomically when STRATA_CUDA_AUTOTUNE=0). Compiles to false on Metal, SYCL, and HIP.
inline bool prefill_bf16_act_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    if (!prefill_q8_fuse_enabled()) return false;
    const int ov = detail::prefill_bf16_act_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    const int cached = detail::prefill_bf16_act_env_state();
    if (cached != 0) return cached == 2;
    return cuda_detail::active_cuda_tier_defaults().prefill_bf16_act;
#else
    return false;
#endif
}

/// Minimum prompt batch size (tokens) for opt-in native BF16 prefill activations.
constexpr int kPrefillBf16ActMinTokens = 128;

/// Pure helper: true when opt-in BF16 prefill activation fusion implies GR-norm q8_planes enablement
/// (requires BF16 prefill enabled and STRATA_POLY_GR_NORM_Q8_FUSED not explicitly disabled).
constexpr bool prefill_bf16_act_implies_gr_norm(bool bf16_act_on, bool gr_norm_explicit_off) noexcept {
    return bf16_act_on && !gr_norm_explicit_off;
}

/// Pure helper: effective GR-norm q8_planes opt-in for a prompt batch of `n` tokens.
/// Prevents BF16-implied GR-norm enablement from spilling into n = 32..127 batches on tiers
/// where STRATA_POLY_GR_NORM_Q8_FUSED defaults OFF.
constexpr bool effective_gr_norm_q8_opt_in(bool gr_norm_on, bool bf16_act_on,
                                           bool gr_norm_explicit_off, int n) noexcept {
    return gr_norm_on ||
           (prefill_bf16_act_implies_gr_norm(bf16_act_on, gr_norm_explicit_off) &&
            n >= kPrefillBf16ActMinTokens);
}

/// Pure host eligibility predicate for native BF16 prefill residual & intermediate activations.
/// Requires both opt-in flags, non-capturing single-GPU non-looped prefill (n >= kPrefillBf16ActMinTokens),
/// and Qwen4 HC-4 (n_embd=2048, hc_lr=256, hc_dim=8192) geometry. Permitted under layer_major_read when
/// !in_co_read (pack exits flush live BF16 residual back to r_ before switching packs).
constexpr bool should_use_prefill_bf16_act(bool bf16_act_env, bool fuse_q8p_env,
                                           bool recording, bool dump, bool split, bool loop_on,
                                           bool has_cvec, bool rows_of, bool halves, bool in_co_read,
                                           bool layer_major_read, bool hc_fp8_active,
                                           int n, int hc, int n_embd, int hc_lr, int hc_dim) noexcept {
    (void) layer_major_read;
    return bf16_act_env && fuse_q8p_env &&
           !recording && !dump && !split && !loop_on &&
           !has_cvec && !rows_of && !halves && !in_co_read &&
           !hc_fp8_active &&
           n >= kPrefillBf16ActMinTokens && hc == 4 && n_embd == 2048 && hc_lr == 256 && hc_dim == 8192;
}

}  // namespace strata::poly
