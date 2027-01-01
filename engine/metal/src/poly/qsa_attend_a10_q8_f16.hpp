// metal/src/poly/qsa_attend_a10_q8_f16.hpp - Apple10 Ultra (>=96 GiB), Pro (>=64 GiB), and M5 16 GiB Metal 4 MPP V4
// Warp-Specialized Zero-sS Reg-Softmax Q8_0 (non-CoW & 2-seg CoW) & F16 QSA Prefill Attention.
// Strictly whitelisted to apple10-ultra-96g+, apple10-64g+ (Pro 16..24c >= 64 GiB), and apple10-m5-16g under mm_backend_is_m4() + optimize() + STRATA_METAL_AUTOTUNE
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

enum class QsaAttendA10KvFmt : uint8_t {
    F16 = 0,
    Q8 = 1,
};

/// Embedded/read MSL source for qsa_attend_a10_q8_f16.metal (for runtime dispatch and compile-checks).
const std::string& qsa_attend_a10_q8_f16_source();

/// Lazily compiles the requested V4 Q8_0 (non-CoW or 2-seg CoW) or F16 QSA prefill pipeline
/// (fast_math = false, max_threads >= 256) after verifying the one-time 1-TG cooperative-tensor layout probe.
bool qsa_attend_a10_q8_f16_ready(QsaAttendA10KvFmt fmt, bool has_cow) noexcept;

/// Strict hardware-tier policy predicate: ON by default only on verified apple10-ultra-96g+, apple10-64g+, and apple10-m5-16g under
/// gpu::metal::optimize() + !metal_force_m3_enabled() + mm_backend_is_m4() + metal_autotune_enabled().
/// Honors set_qsa_attend_a10_q8_f16_for_test().
bool qsa_attend_a10_q8_f16_enabled() noexcept;

/// Test-only runtime override: -1 = auto (policy), 0 = force OFF, 1 = force ON if Apple10 + Metal4Mpp + probe OK.
void set_qsa_attend_a10_q8_f16_for_test(int mode) noexcept;

/// Full Q8_0 eligibility check (policy, geometry, 16-byte codes/qh/out & 2-byte scales alignment, 32-byte strides,
/// optional 2-seg CoW prefix pools, and pipeline readiness).
bool qsa_attend_a10_q8_f16_can_use_q8(const void* qh, const Kvq8& kq8, const Kvq8& vq8,
                                      const float* out, int dim, int n_head, int n_kv, int ring,
                                      const QsaKv2Seg* pfx) noexcept;

/// Full F16 eligibility check (policy, geometry, non-CoW only, 16-byte pointer alignment, and pipeline readiness).
bool qsa_attend_a10_q8_f16_can_use_f16(const void* qh, const void* keys, const void* vals,
                                       const float* out, int dim, int n_head, int n_kv, int ring,
                                       const QsaKv2Seg* pfx) noexcept;

/// Launches q4_qsa_attend_a10_q8_v4[_cow] with fast_math = false, exact Q4Args ABI, and 0 B extra VRAM.
void qsa_attend_a10_q8_dispatch(const void* qh, const Kvq8& kq8, const Kvq8& vq8,
                                const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                float* out, int dim, int n_head, int n_kv, int rows,
                                float scale, void* stream,
                                const QsaKv2Seg* pfx = nullptr,
                                const int32_t* merge_keys = nullptr);

/// Launches q4_qsa_attend_a10_f16_v4 with fast_math = false, exact Q4Args ABI, and 0 B extra VRAM.
void qsa_attend_a10_f16_dispatch(const void* qh, const void* keys, const void* vals,
                                 const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                 float* out, int dim, int n_head, int n_kv, int rows,
                                 float scale, void* stream,
                                 const int32_t* merge_keys = nullptr);

/// Pre-compiles V4 Q8 non-CoW + F16 (when !has_cow) or V4 Q8 CoW (when has_cow) when enabled
/// (no-op / 0 pipelines on non-whitelisted tiers).
void warmup_qsa_attend_a10_q8_f16_pipelines(bool has_cow) noexcept;

}  // namespace strata::poly::metal_detail
