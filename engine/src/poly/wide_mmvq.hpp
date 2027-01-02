// src/poly/wide_mmvq.hpp - Zero-spill 8-block cp.async.ca Q8_0 MMA (4a0b1317), fast unmasked K-quant MMA
// (ncols=3..8, opt-in NTILES=2/4 via STRATA_POLY_WIDE_FAST_N32=1, opt-in 1-pass NTILES=8 64-col via
// STRATA_POLY_WIDE_FAST_N64=1, opt-in 3-stage cp.async.ca Q6_K via STRATA_POLY_WIDE_MMA_FAST=ca|2), and wide
// (ncols > 8) exact masked-MMA MMVQ kernels for Q8_0, Q6_K, Q5_K, and Q4_K (48ccd3a5).
// Default ON on CUDA SM80+ (set STRATA_POLY_WIDE_MMA=0 to roll back to stock native_mmvq).
//
// Works on CUDA SM80+ (Ada sm_89 and Blackwell sm_120+); cleanly no-ops on < sm_80, HIP, Metal, and SYCL.
// Calls cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...) during warm() BEFORE
// CUDA Graph capture (satisfies Blackwell sm_120 1 KiB reserved SMEM rule).
#pragma once

#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly::wide_mmvq {

/// True unless STRATA_POLY_WIDE_MMA=0 is set in the environment on CUDA (or overridden via set_override for tests).
bool enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON.
void set_override(int mode) noexcept;

/// True when STRATA_POLY_WIDE_FAST_N32=1 is set on CUDA, or auto-promoted by the active CUDA tier default
/// when unset/empty (or overridden via set_fast_wide_override for tests).
/// Enables wide-M fast unmasked tiled K-quant MMA (NTILES=2/4) for ncols > 8.
bool fast_wide_enabled() noexcept;

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
inline bool fast_wide_explicit_enabled() noexcept { return false; }
#else
/// True when STRATA_POLY_WIDE_FAST_N32=1 is explicitly set on CUDA (or overridden via
/// set_fast_wide_override(1) for tests), or when unset and active_cuda_tier_defaults().muse_wide_fast
/// is enabled (verified Muse-Glimmer tiers). Never falls back to active_cuda_tier_defaults().wide_fast_n32,
/// keeping dense-only ncols=2..8 / split_k=2 / run_many / fused FFN down strictly opt-in on non-Muse models/tiers.
bool fast_wide_explicit_enabled() noexcept;
#endif

/// Test override for STRATA_POLY_WIDE_FAST_N32: -1 = read env / active CUDA tier default, 0 = force OFF, 1 = force ON.
void set_fast_wide_override(int mode) noexcept;

/// True when deterministic split_k=2 is allowed for wide K-quant fast MMA (gated by fast_wide_explicit_enabled()).
bool splitk_enabled() noexcept;

/// Test override for wide K-quant split_k=2: -1 = default (ON when fast_wide_explicit_enabled()), 0 = OFF, 1 = ON.
void set_splitk_override(int mode) noexcept;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
inline bool wide_fast_n64_enabled() noexcept { return false; }
inline void wide_fast_n64_override(int) noexcept {}
inline bool wide_fast_n64_gt32_enabled() noexcept { return false; }
inline void wide_fast_n64_gt32_override(int) noexcept {}
inline bool wide_q6k_r128_enabled() noexcept { return false; }
inline void wide_q6k_r128_override(int) noexcept {}
inline bool wide_fast_n2_enabled() noexcept { return false; }
inline void wide_fast_n2_override(int) noexcept {}
inline void wide_fast_n2_reset_env_cache_for_test() noexcept {}
#else
namespace detail {
inline constexpr bool parse_wide_exact_one_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline std::atomic<int>& wide_fast_n64_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& wide_fast_n64_gt32_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& wide_q6k_r128_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& wide_fast_n2_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& wide_fast_n2_env_cache_ref() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
}
}  // namespace detail

/// True when STRATA_POLY_WIDE_FAST_N64 is set to a truthy value (non-empty and not "0") on CUDA,
/// or auto-promoted by the active CUDA tier default when unset/empty (or overridden via
/// wide_fast_n64_override for tests). Enables 1-pass 64-col K-quant MMA (NTILES=8),
/// 1-pass 16-col indexed draft head (NTILES=2), and 64-row MTP d_proj_ in draft_rows_of().
inline bool wide_fast_n64_enabled() noexcept {
    const int ov = detail::wide_fast_n64_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_WIDE_FAST_N64");
    if (v != nullptr) return v[0] != '0';
#if !defined(STRATA_HIP_GFX906)
    return STRATA_CUDA_TIER_BOOL("wide_fast_n64");
#else
    return false;
#endif
}

/// Test override for STRATA_POLY_WIDE_FAST_N64: -1 = read env (default OFF), 0 = force OFF, 1 = force ON.
inline void wide_fast_n64_override(int mode) noexcept {
    detail::wide_fast_n64_override_ref().store(mode, std::memory_order_relaxed);
}

/// True when auto-promoted by active_cuda_tier_defaults().wide_fast_n64_gt32 on CUDA
/// (or overridden via wide_fast_n64_gt32_override for tests). Enables 1-pass 64-col K-quant MMA (NTILES=8)
/// strictly for ncols > 32, leaving ncols <= 32 and indexed draft/MTP paths byte-identical to N32.
inline bool wide_fast_n64_gt32_enabled() noexcept {
    const int ov = detail::wide_fast_n64_gt32_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if !defined(STRATA_HIP_GFX906)
    return STRATA_CUDA_TIER_BOOL("wide_fast_n64_gt32");
#else
    return false;
#endif
}

/// Test override for wide_fast_n64_gt32: -1 = read active CUDA tier default, 0 = force OFF, 1 = force ON.
inline void wide_fast_n64_gt32_override(int mode) noexcept {
    detail::wide_fast_n64_gt32_override_ref().store(mode, std::memory_order_relaxed);
}

/// True on CUDA SM80+ when STRATA_POLY_CUDA_WIDE_Q6K_R128=1 (strictly opt-in, default false).
/// Enables 1-pass C<=64 indexed Q4_K/Q5_K/Q6_K draft head MMA (NTILES=4/8).
inline bool wide_q6k_r128_enabled() noexcept {
    const int ov = detail::wide_q6k_r128_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env = []() noexcept {
        return detail::parse_wide_exact_one_env(strata::poly::env::env_str("STRATA_POLY_CUDA_WIDE_Q6K_R128"));
    }();
    return env;
}

/// Test override for STRATA_POLY_CUDA_WIDE_Q6K_R128: -1 = read env (default OFF), 0 = force OFF, 1 = force ON.
inline void wide_q6k_r128_override(int mode) noexcept {
    detail::wide_q6k_r128_override_ref().store(mode, std::memory_order_relaxed);
}

/// True on CUDA SM80+ when STRATA_POLY_WIDE_MMA_FAST_N2=1 (strictly opt-in, default false;
/// forced OFF atomically when STRATA_CUDA_AUTOTUNE=0 unless overridden via wide_fast_n2_override).
/// Extends fast K-quant MMA (Q4_K/Q5_K/Q6_K) down to ncols == 2.
inline bool wide_fast_n2_enabled() noexcept {
    const int ov = detail::wide_fast_n2_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if !defined(STRATA_HIP_GFX906)
    if (!cuda_detail::cuda_autotune_enabled()) return false;
#endif
    int cached = detail::wide_fast_n2_env_cache_ref().load(std::memory_order_relaxed);
    if (cached < 0) {
        cached = detail::parse_wide_exact_one_env(strata::poly::env::env_str("STRATA_POLY_WIDE_MMA_FAST_N2")) ? 1 : 0;
        detail::wide_fast_n2_env_cache_ref().store(cached, std::memory_order_relaxed);
    }
    return cached != 0;
}

/// Test override for STRATA_POLY_WIDE_MMA_FAST_N2: -1 = read env (default OFF), 0 = force OFF, 1 = force ON.
inline void wide_fast_n2_override(int mode) noexcept {
    detail::wide_fast_n2_override_ref().store(mode, std::memory_order_relaxed);
}

/// Resets cached STRATA_POLY_WIDE_MMA_FAST_N2 env state for unit tests mutating process environment variables.
inline void wide_fast_n2_reset_env_cache_for_test() noexcept {
    detail::wide_fast_n2_env_cache_ref().store(-1, std::memory_order_relaxed);
}
#endif

/// Pure parser for STRATA_POLY_WIDE_MMA_FAST opt-in 3-stage cp.async.ca Q6_K token:
///   nullptr / "" / "1" / other -> -1 (defer to active_cuda_tier_defaults().wide_q6k_cpasync)
///   "ca" / "2" (ASCII case-insensitive) -> 1 (explicit ON; keeps fast_kq ON since v[0] != '0')
///   "0" / "noca" (ASCII case-insensitive) -> 0 (explicit OFF)
inline int parse_wide_q6k_cpasync_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return -1;
    using strata::poly::env::detail::ieq_literal;
    if (ieq_literal(v, "ca") || ieq_literal(v, "2")) return 1;
    if (ieq_literal(v, "0") || ieq_literal(v, "noca")) return 0;
    return -1;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
inline bool q6k_cpasync_enabled() noexcept { return false; }
inline void set_q6k_cpasync_override(int) noexcept {}
inline bool cg_smemx_enabled() noexcept { return false; }
inline void set_cg_smemx_for_test(int) noexcept {}
#else
/// True when STRATA_POLY_WIDE_MMA_FAST=ca|2 on CUDA, or auto-promoted by
/// active_cuda_tier_defaults().wide_q6k_cpasync when unset/"1" (or overridden via set_q6k_cpasync_override).
/// Enables 3-stage aligned 16-byte cp.async.ca SMEM staging in poly_q6k_mma_fast_cpasync_kernel
/// (default OFF on all tiers; always false on HIP/Metal/SYCL).
bool q6k_cpasync_enabled() noexcept;

/// Test override for wide Q6_K cp.async.ca: -1 = read env / active tier default, 0 = force OFF, 1 = force ON.
void set_q6k_cpasync_override(int mode) noexcept;

/// True when active_cuda_tier_defaults().wide_mmvq_cg_smemx is enabled on CUDA SM80+ (with autotune ON),
/// or overridden via set_cg_smemx_for_test(). Enables cp.async.cg.L2::128B weights + coalesced SMEM Q8_1
/// activation staging for 0-ULP bit-exact Q4_K/Q5_K fast MMA (NTILES=1/2, run/run_many/run_fast_wide).
bool cg_smemx_enabled() noexcept;

/// Test override for wide Q4_K/Q5_K cp.async.cg + SMEM d_x staging: -1 = tier default, 0 = force OFF, 1 = force ON.
void set_cg_smemx_for_test(int mode) noexcept;
#endif

/// True iff `ggml_type` is supported by wide_mmvq's wide MMA kernels:
/// Q8_0 (8), Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
/// IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23), and NVFP4 (40).
constexpr bool type_supported(int ggml_type) noexcept {
    return ggml_type == 8 || ggml_type == 10 || ggml_type == 11 || ggml_type == 12 ||
           ggml_type == 13 || ggml_type == 14 || ggml_type == 16 || ggml_type == 17 ||
           ggml_type == 18 || ggml_type == 21 || ggml_type == 22 || ggml_type == 23 ||
           ggml_type == 40;
}

/// Pure eligibility predicate for CUDA SM80+ `ro_step_verify` wide-row (`32 <= n <= 64`) NVFP4 projections
/// routed directly through Q8_1 + `wide_mmvq::run` (bypassing `dense_tc_` and `Mmq::mul` / `Mmq::work` FP16 halves).
constexpr bool nvfp4_ro_step_wide_eligible(int ggml_type, int n_in, int n, bool dump,
                                           bool wide_enabled, bool dev_ok, bool nvfp4_prefill_takes,
                                           bool ptr_aligned4, bool q8_fits) noexcept {
    return !dump && ggml_type == 40 && n >= 32 && n <= 64 &&
           n_in > 0 && (n_in % 256) == 0 &&
           static_cast<int64_t>(n_in) * static_cast<int64_t>(n) <= static_cast<int64_t>(INT32_MAX) &&
           wide_enabled && dev_ok && !nvfp4_prefill_takes && ptr_aligned4 && q8_fits;
}

/// True when the active CUDA GPU is SM80+ and has wide masked-MMA kernels compiled for SM80+.
bool device_supported() noexcept;

/// Pre-initializes capability caches and dynamic SMEM attributes (> 32 KiB) on the active device BEFORE
/// CUDA Graph capture (safe to call repeatedly; no-op on unsupported devices/backends).
void warm() noexcept;

/// Zero-spill 4-stage 8-block cp.async.ca Q8_0 MMA kernel for `1 <= ncols <= 8` (Basalt 4a0b1317).
/// Returns true if launched, false to fall back to native_mmvq.
bool run_q80_8blk(const void* weights, const void* x_q8_1, float* y,
                  int n_in, int n_out, int ncols, void* stream, float scale = 1.0f);

/// Wide SM80+ INT8 Tensor Core MMVQ across Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14) (Basalt 48ccd3a5),
/// single-pass 2-bit / 3-bit / IQ4 superblock formats Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17),
/// IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23) for `ncols >= 2` (via `wide_mmvq_iq`), and
/// lossless per-16 `cg_smemx` NVFP4 (40) for `ncols >= 2`.
/// Also handles `4 <= ncols <= 8` for Q8_0 via `run_q80_8blk` when `allow_narrow_q80` is true.
/// Optional trailing `scale` is fused in the epilogue (byte-identical when `scale == 1.0f`).
/// Returns true if launched, false to fall back to chunked native_mmvq.
bool run(int ggml_type, const void* weights, const void* x_q8_1, float* y,
         int n_in, int n_out, int ncols, void* stream, bool allow_narrow_q80 = true, float scale = 1.0f);

/// Segment descriptor for `run_many()` (up to 4 same-type K-quant, IQ superblock, or NVFP4 matrices sharing one `x_q8_1`).
struct ManySeg {
    const void* w = nullptr;
    float* y = nullptr;
    int n_out = 0;
    float scale = 1.0f;
};

/// Fused multi-matrix fast unmasked m16n8k32 INT8 TC GEMM for 1..4 same-type matrices sharing one `x_q8_1`
/// (active when `fast_wide_explicit_enabled()`): handles Q4_K/Q5_K/Q6_K for `2 <= ncols <= 32`,
/// NVFP4 (40) for `2 <= ncols <= 64`, and Q2_K/Q3_K/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS for arbitrary `ncols >= 2`.
/// Returns false without launching if unsupported.
bool run_many(int ggml_type, const ManySeg* segs, int n_segs, const void* x_q8_1,
              int n_in, int ncols, void* stream);

/// Zero-dynamic-SMEM multi-tile fast MMA MMVQ for `ncols >= 9` on CUDA SM80+:
/// handles Q4_K (12), Q5_K (13), Q6_K (14) (`NTILES=2` for `9..16`, `NTILES=4` for `>16`),
/// NVFP4 (40) (`NTILES=2` for `9..16`, `NTILES=4` for `17..32`, `NTILES=8` for `>32`), and delegates
/// Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23) to `run_iq`.
/// Optional trailing `scale` is fused in the epilogue (byte-identical when `scale == 1.0f`).
/// Returns true if launched, false on HIP, < sm_80, `ncols < 9`, `(n_in % 256) != 0`, or unsupported types.
bool run_fast_wide(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                   int n_in, int n_out, int ncols, void* stream, float scale = 1.0f);

}  // namespace strata::poly::wide_mmvq
