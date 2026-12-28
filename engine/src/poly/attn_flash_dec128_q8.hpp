#pragma once
// src/poly/attn_flash_dec128_q8.hpp - Opt-in (STRATA_POLY_CUDA_FLASH_DEC128_Q8=1) CUDA SM80+
// 2-stage cp.async raw int8+scale Q8_0 Flash-Decode v2 for head_dim == 128 (G in {4, 8, 12, 16}).
//
// Default OFF. Unconditionally disabled (inline false stubs) on Metal, SYCL, and HIP, and
// runtime-gated on CUDA to SM80+ devices with SM80+ PTX/SASS binary attributes.

#include <cstddef>
#include <cstdint>

namespace strata::poly::attn_flash_dec128_q8 {

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)

inline bool enabled() noexcept { return false; }

inline void set_override_for_test(int mode) noexcept { (void) mode; }

inline bool device_supported() noexcept { return false; }

inline void reset_device_cache_for_test() noexcept {}

inline bool try_launch(const float* q, float* score, size_t score_floats, float* out,
                       int rows, int dim, int n_head, int kv_heads, int64_t pos, float scale,
                       int window, int ring, bool whole, const long long* at, int room,
                       const float* sinks, const float* ml_out,
                       const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss,
                       const int8_t* vcodes, const uint16_t* vscales, size_t vrs, size_t vss,
                       void* stream) noexcept {
    (void) q; (void) score; (void) score_floats; (void) out;
    (void) rows; (void) dim; (void) n_head; (void) kv_heads; (void) pos; (void) scale;
    (void) window; (void) ring; (void) whole; (void) at; (void) room;
    (void) sinks; (void) ml_out;
    (void) kcodes; (void) kscales; (void) krs; (void) kss;
    (void) vcodes; (void) vscales; (void) vrs; (void) vss;
    (void) stream;
    return false;
}

#else

/// True when STRATA_POLY_CUDA_FLASH_DEC128_Q8 is enabled (truthy: 1/true/on/yes, case-insensitive;
/// default false when unset) or forced via set_override_for_test(1).
bool enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON.
void set_override_for_test(int mode) noexcept;

/// True when the active CUDA device is SM80+ with valid SM count and all 5 kernel entry points
/// carry SM80+ PTX and SASS binary attributes (cached per device).
bool device_supported() noexcept;

/// Resets per-device capability cache (for unit tests verifying cold-cache stream capture safety).
void reset_device_cache_for_test() noexcept;

/// Attempts to launch 2-stage cp.async Q8_0 Flash-Decode v2 for head_dim == 128 on `stream`.
/// Returns false without launching or mutating `out`/`score` on any disabled/unsupported/misaligned/
/// undersized condition.
bool try_launch(const float* q, float* score, size_t score_floats, float* out,
                int rows, int dim, int n_head, int kv_heads, int64_t pos, float scale,
                int window, int ring, bool whole, const long long* at, int room,
                const float* sinks, const float* ml_out,
                const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss,
                const int8_t* vcodes, const uint16_t* vscales, size_t vrs, size_t vss,
                void* stream) noexcept;

#endif

}  // namespace strata::poly::attn_flash_dec128_q8
