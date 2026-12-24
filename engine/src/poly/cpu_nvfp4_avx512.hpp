// src/poly/cpu_nvfp4_avx512.hpp - Opt-in EVEX AVX-512 VNNI multi-token NVFP4 (type 40) CPU expert dot kernel.
//
// Guarded behind STRATA_POLY_CPU_NVFP4_AVX512=1 (default OFF).  Zero startup static constructors in the AVX-512
// translation unit so non-AVX-512 CPUs never fault before main().
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

namespace detail {

constexpr float nvfp4_pow2i(int e) noexcept {
    float r = 1.0f;
    for (; e > 0; --e) r *= 2.0f;
    for (; e < 0; ++e) r *= 0.5f;
    return r;
}

}  // namespace detail

/// Strict ASCII case-insensitive opt-in env parser: accepts only "1", "true", "on", "yes"; default false.
inline bool parse_cpu_nvfp4_avx512_env(const char* val) noexcept {
    if (val == nullptr || *val == '\0') return false;
    auto eq_icase = [](const char* a, const char* b) noexcept -> bool {
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (ca != *b++) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_icase(val, "1") || eq_icase(val, "true") || eq_icase(val, "on") || eq_icase(val, "yes");
}

/// Compile-time exact match of strata::quant::ue4m3_formula(x): UE4M3 scale halved for doubled E2M1 values,
/// with 0x00 and 0x7F decoded as 0.0f.
constexpr float nvfp4_ue4m3_half_constexpr(uint8_t x) noexcept {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw =
        (exp == 0) ? (static_cast<float>(man) * detail::nvfp4_pow2i(-9))
                   : ((1.0f + static_cast<float>(man) / 8.0f) * detail::nvfp4_pow2i(exp - 7));
    return raw * 0.5f;
}

static_assert(nvfp4_ue4m3_half_constexpr(0x00) == 0.0f, "UE4M3(0x00) must be 0.0f");
static_assert(nvfp4_ue4m3_half_constexpr(0x7F) == 0.0f, "UE4M3(0x7F) must be 0.0f");
static_assert(nvfp4_ue4m3_half_constexpr(0x38) == 0.5f, "UE4M3(0x38) must be 0.5f");
static_assert(nvfp4_ue4m3_half_constexpr(0x40) == 1.0f, "UE4M3(0x40) must be 1.0f");
static_assert(nvfp4_ue4m3_half_constexpr(0x01) == 1.0f / 1024.0f, "UE4M3(0x01) must be 1/1024");

/// True when STRATA_POLY_CPU_NVFP4_AVX512 is explicitly enabled (default OFF), or forced via cpu_nvfp4_avx512_override().
bool cpu_nvfp4_avx512_enabled() noexcept;

/// Test / benchmark override: -1 = read STRATA_POLY_CPU_NVFP4_AVX512 (default OFF), 0 = force OFF, 1 = force ON.
void cpu_nvfp4_avx512_override(int mode) noexcept;

/// True when this build compiled the AVX-512 VNNI NVFP4 kernel AND the host CPU/OS supports AVX2 + AVX-512 F/DQ/BW/VL +
/// AVX-512 VNNI (respecting STRATA_FORCE_ISA).
bool cpu_nvfp4_avx512_available() noexcept;

/// Computes out[q * out_row_stride + k] = dot(w + q * row_bytes, act_rows[k]) for 0 <= q < nr, 0 <= k < m,
/// where `w` holds NVFP4 (type 40, QK_NVFP4 == 64) weight rows and `act_rows[k]` holds Q8_0 activation blocks
/// (2 block_q8_0 blocks per 64-value NVFP4 block).
/// Caller guarantees n > 0 && (n % 64) == 0, nr > 0, m > 0, out_row_stride >= m, and cpu_nvfp4_avx512_available().
void cpu_nvfp4_avx512_rows(int n, int nr, int m, float* out, int out_row_stride, const uint8_t* w, size_t row_bytes,
                           const void* const* act_rows) noexcept;

#ifdef STRATA_POLY_HAVE_CPU_NVFP4_AVX512
namespace detail {
void cpu_nvfp4_avx512_rows_impl(int n, int nr, int m, float* out, int out_row_stride, const uint8_t* w,
                                size_t row_bytes, const void* const* act_rows) noexcept;
}  // namespace detail
#endif

}  // namespace strata::poly
