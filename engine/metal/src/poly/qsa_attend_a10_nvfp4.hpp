// metal/src/poly/qsa_attend_a10_nvfp4.hpp - Apple10 Ultra (>=96 GiB), Pro (>=64 GiB), and M5 16 GiB Metal 4 MPP V4
// Warp-Specialized Zero-sS Reg-Softmax NVFP4-G16 QSA Prefill Attention (non-CoW & 2-seg CoW).
// Strictly whitelisted to apple10-ultra-96g+, apple10-64g+ (Pro 16..24c >= 64 GiB), and apple10-m5-16g under Metal4Mpp + optimize() + STRATA_METAL_AUTOTUNE
// (+0 new CLI/env switches; allocates 0 GPU bytes and compiles 0 pipelines on non-whitelisted tiers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#if __has_include("qwen4_kernels.hpp")
#include "qwen4_kernels.hpp"
#else
#include "../../../src/poly/qwen4_kernels.hpp"
#endif

namespace strata::poly::metal_detail {

/// Embedded/read MSL source for qsa_attend_a10_nvfp4.metal (for runtime dispatch and compile-checks).
const std::string& qsa_attend_a10_nvfp4_source();

/// Runs (and caches) the 1-TG Metal 4 cooperative-tensor layout probe shared by V4 prefill and V4 decode.
/// Returns false on non-Apple10, non-Metal4Mpp, FORCE_M3, or any layout mismatch (fail-closed).
bool qsa_attend_a10_nvfp4_layout_probe_ok() noexcept;

/// Lazily compiles the V4 non-CoW or 2-seg CoW NVFP4 QSA prefill pipeline (fast_math = false, max_threads >= 256).
bool qsa_attend_a10_nvfp4_ready(bool has_cow) noexcept;

/// Strict hardware-tier policy predicate: ON by default only on verified apple10-ultra-96g+, apple10-64g+, and apple10-m5-16g under
/// gpu::metal::optimize() + !metal_force_m3_enabled() + mm_backend_is_m4() + metal_autotune_enabled().
/// Honors set_qsa_attend_a10_nvfp4_for_test().
bool qsa_attend_a10_nvfp4_enabled() noexcept;

/// Test-only runtime override: -1 = auto (policy), 0 = force OFF, 1 = force ON if Apple10 + Metal4Mpp + ready.
void set_qsa_attend_a10_nvfp4_for_test(int mode) noexcept;

/// Full eligibility check (policy, geometry, 16-byte pointer alignment, CoW pools, and pipeline readiness).
bool qsa_attend_a10_nvfp4_can_use(const void* qh, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                  const float* out, int dim, int n_head, int n_kv, int ring,
                                  const QsaKv2Seg* pfx) noexcept;

/// Launches q4_qsa_attend_a10_nvfp4_v4[_cow] with fast_math = false, exact Q4Args ABI, and 0 B extra VRAM.
void qsa_attend_a10_nvfp4_dispatch(const void* qh, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                   float* out, int dim, int n_head, int n_kv, int rows,
                                   float scale, void* stream,
                                   const QsaKv2Seg* pfx = nullptr,
                                   const int32_t* merge_keys = nullptr);

/// Pre-compiles the V4 non-CoW or 2-seg CoW pipeline when enabled (no-op / 0 pipelines on non-whitelisted tiers).
void warmup_qsa_attend_a10_nvfp4_pipelines(bool has_cow) noexcept;

}  // namespace strata::poly::metal_detail
