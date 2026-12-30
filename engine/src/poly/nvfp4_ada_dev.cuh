// src/poly/nvfp4_ada_dev.cuh - Shared low-level Ada Lovelace (sm_89) block_nvfp4 device primitives.
// Standard SM80+/SM89 PTX only; guaranteed STACK:0 LOCAL:0 (no libdevice calls).
#pragma once

#include <cuda_fp16.h>
#if CUDART_VERSION >= 11080
#include <cuda_fp8.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::poly::nvfp4_ada_dev {

inline constexpr int kNvfp4Block = 64;
inline constexpr int kNvfp4BlockBytes = 36;
inline constexpr int kWStride40 = 40;               // 36 B block_nvfp4 padded to 40 B (0 SMEM bank conflicts)
inline constexpr int kX16Stride144 = 144;           // 128 B (64 halfs) padded to 144 B (0 SMEM bank conflicts)
inline constexpr float kWeightPreScale = 0.0625f;   // 2^-4 exact prescale
inline constexpr float kWeightInvPreScale = 16.0f;  // exact inverse restoration

struct alignas(4) block_nvfp4_ada {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(block_nvfp4_ada) == 36, "block_nvfp4 must be 36 bytes");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_4(uint32_t dst_smem, const void* src_gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" : : "r"(dst_smem), "l"(src_gmem) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t dst_smem, const void* src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(dst_smem), "l"(src_gmem) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ half2 u32_as_h2(uint32_t u) {
    half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ uint32_t h2_as_u32(half2 h) {
    uint32_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

// IEEE-754 bit-exact power-of-2 row scale: m = frac * 2^e (frac in [0.5, 1.0)), e clamped to [-120, 123]
// so back_out * 16.0f <= 2^127 stays strictly finite (preventing 0 * +Inf = NaN on zero weight rows).
// Pure register arithmetic avoids libdevice calls and guarantees STACK:0.
__device__ __forceinline__ void row_pow2_scale(float m, float& f_out, float& back_out) {
    if (!(m > 0.0f) || !isfinite(m)) {
        f_out = 1.0f;
        back_out = 1.0f;
        return;
    }
    int adj = 0;
    if (m < 1.17549435e-38f) {
        m *= 16777216.0f;
        adj = -24;
    }
    int e = static_cast<int>((__float_as_uint(m) >> 23) & 0xFFu) - 126 + adj;
    e = max(-120, min(123, e));
    f_out = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
    back_out = __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
}

// Inline SFU __expf avoids libdevice call-frame stack spills (< 2e-7 relative error) and guards g < -88.
__device__ __forceinline__ float swiglu_elem_ada(float raw_g, float raw_u, float g_sc, float u_sc, float limit) {
    const float g = fminf(raw_g * g_sc, limit);
    const float u = fminf(fmaxf(raw_u * u_sc, -limit), limit);
    return (g < -88.0f) ? 0.0f : ((g / (1.0f + __expf(-g))) * u);
}

// Decode a sanitized UE4M3 scale byte (0x00..0x7E; >= 0x7F -> 0.0f) to float32.
__device__ __forceinline__ float ue4m3_byte_to_f32(uint8_t b) {
    if (b == 0u || b >= 0x7Fu) return 0.0f;
#if CUDART_VERSION >= 11080 && __CUDA_ARCH__ >= 890
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
#else
    if (b < 8u) return static_cast<float>(b) * (1.0f / 512.0f);
    return __uint_as_float((static_cast<uint32_t>((b >> 3) + 120u) << 23) | (static_cast<uint32_t>(b & 7u) << 20));
#endif
}

// Decode two sanitized UE4M3 bytes and multiply by 2^-4 (prescale) into half2 (exact, zero underflow/overflow).
__device__ __forceinline__ half2 ue4m3x2_to_h2_prescaled(uint8_t b0, uint8_t b1, half2 prescale) {
#if CUDART_VERSION >= 11080 && __CUDA_ARCH__ >= 890
    const uint16_t s0 = (b0 < 0x7Fu) ? static_cast<uint16_t>(b0) : 0u;
    const uint16_t s1 = (b1 < 0x7Fu) ? static_cast<uint16_t>(b1) : 0u;
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(s0 | (s1 << 8)), __NV_E4M3);
    half2 h;
    std::memcpy(&h, &hr, sizeof(h));
    return __hmul2(h, prescale);
#else
    (void) prescale;
    return __floats2half2_rn(ue4m3_byte_to_f32(b0) * kWeightPreScale, ue4m3_byte_to_f32(b1) * kWeightPreScale);
#endif
}

// Unpack 2 split-half E2M1x2 bytes: low nibs -> h_lo = {e0, e1}, high nibs -> h_hi = {e8, e9}. Zero local memory.
__device__ __forceinline__ void e2m1_b2_to_h2x2(uint32_t b2, half2& h_lo, half2& h_hi) {
    const uint32_t b_exp = __byte_perm(b2, 0u, 0x1404u);
    const uint32_t mag_lo = __byte_perm(0x3E3C3800u, 0x46444240u, (b2 & 0x0707u) << 4);
    const uint32_t mag_hi = __byte_perm(0x3E3C3800u, 0x46444240u, b2 & 0x7070u);
    h_lo = u32_as_h2(lop3_or_and(mag_lo, b_exp << 4, 0x80008000u));
    h_hi = u32_as_h2(lop3_or_and(mag_hi, b_exp, 0x80008000u));
}

__device__ __forceinline__ void mma_f16_f16_16x8x16(
    uint32_t d[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ __half finite_scaled_to_half(float v, float f) {
    if (!isfinite(v)) return __float2half_rn(0.0f);
    return __float2half_rn(fminf(fmaxf(v * f, -1.0f), 1.0f));
}

#endif  // __CUDA_ARCH__ >= 800

}  // namespace strata::poly::nvfp4_ada_dev
