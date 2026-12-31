// src/poly/hip_mall_io.cuh - Shared AMD GFX11/RDNA3.5 wave-uniform raw-buffer I/O with MALL/GL2 cache hints.
//
// Centralizes the wave-uniform buffer resource descriptor and raw-buffer loads/stores used across
// grouped MoE, F16/INT8 WMMA GEMMs, LM-head sketch, DFlash2, draft screening, and Qwen4 Wave32
// kernels so zero raw AMDGCN intrinsics are duplicated per translation unit.
//
// Cache policy AUX bits (verified on gfx11xx / RDNA3 & RDNA3.5 Strix Halo):
//   0 = kCached          (GL0/GL1/GL2/MALL temporal)
//   2 = kBypassGl2       (SLC: bypass 4 MiB GL2 while keeping GL0/L1 + hardware s_clause)
//   4 = kBypassMall      (DLC: bypass 32 MiB MALL; retains 4 MiB GL2 coalescing + s_clause)
//   6 = kBypassGl2AndMall (SLC|DLC: stream read-once weights without evicting GL2 or MALL)
#pragma once

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_HIP_HAS_GFX11_BUF_LOAD 1
#else
#define STRATA_HIP_HAS_GFX11_BUF_LOAD 0
#endif

namespace strata::poly::hip_mall {

enum AuxPolicy : int {
    kCached = 0,
    kBypassGl2 = 2,
    kBypassMall = 4,
    kBypassGl2AndMall = 6,
};

#if STRATA_HIP_HAS_GFX11_BUF_LOAD

using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using rsrc_t = __amdgpu_buffer_rsrc_t;

/// Build a wave-uniform GFX11 raw buffer descriptor (stride=0, num_records=0xfffffffe,
/// flags=0x30004000 -> OOB_SELECT=3 raw, DATA_FORMAT=4).
/// Casts __builtin_amdgcn_readfirstlane() to uint32_t before 64-bit shift/OR to avoid s_bfe_i64.
/// CONTRACT: Callers MUST guarantee strictly in-bounds 32-bit offsets (< 0xfffffffe) and MUST NOT
/// rely on GFX11 OOB_SELECT=3 zero-fill semantics, because the non-GFX11 fallback uses raw pointer
/// memcpy without hardware OOB clamping.
__device__ __forceinline__ rsrc_t make_rsrc(const void* wave_uniform_base) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(wave_uniform_base);
    const uint64_t lo = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(p))));
    const uint64_t hi = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(p >> 32))));
    const uint64_t u = lo | (hi << 32);
    return __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void __attribute__((address_space(1)))*>(u),
        0, 0xfffffffeu, 0x30004000u);
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint4 ld_b128(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    const u32x4_t v = __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, AUX);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint2 ld_b64(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    const u32x2_t v = __builtin_amdgcn_raw_buffer_load_b64(r, voff, soff, AUX);
    return make_uint2(v[0], v[1]);
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint32_t ld_b32(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, AUX);
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint16_t ld_b16(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, voff, soff, AUX);
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint8_t ld_b8(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b8(r, voff, soff, AUX);
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ int8_t ld_i8(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return static_cast<int8_t>(__builtin_amdgcn_raw_buffer_load_b8(r, voff, soff, AUX));
}

template <int AUX = kCached>
__device__ __forceinline__ float ld_f32(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, AUX));
}

template <int AUX = kCached>
__device__ __forceinline__ void st_f32(rsrc_t r, uint32_t voff, float x, uint32_t soff = 0u) {
    __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(x), r, voff, soff, AUX);
}

template <int AUX = kCached>
__device__ __forceinline__ float4 ld_f4(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    const u32x4_t v = __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, AUX);
    return make_float4(__uint_as_float(v[0]), __uint_as_float(v[1]),
                       __uint_as_float(v[2]), __uint_as_float(v[3]));
}

template <int AUX = kCached>
__device__ __forceinline__ void st_f4(rsrc_t r, uint32_t voff, float4 x, uint32_t soff = 0u) {
    const u32x4_t v = {__float_as_uint(x.x), __float_as_uint(x.y),
                       __float_as_uint(x.z), __float_as_uint(x.w)};
    __builtin_amdgcn_raw_buffer_store_b128(v, r, voff, soff, AUX);
}

#elif defined(__HIPCC__)

using rsrc_t = const uint8_t*;

__device__ __forceinline__ rsrc_t make_rsrc(const void* wave_uniform_base) {
    return reinterpret_cast<const uint8_t*>(wave_uniform_base);
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint4 ld_b128(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    uint4 v;
    __builtin_memcpy(&v, r + static_cast<size_t>(voff) + static_cast<size_t>(soff), sizeof(v));
    return v;
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint2 ld_b64(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    uint2 v;
    __builtin_memcpy(&v, r + static_cast<size_t>(voff) + static_cast<size_t>(soff), sizeof(v));
    return v;
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint32_t ld_b32(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    uint32_t v;
    __builtin_memcpy(&v, r + static_cast<size_t>(voff) + static_cast<size_t>(soff), sizeof(v));
    return v;
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint16_t ld_b16(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    uint16_t v;
    __builtin_memcpy(&v, r + static_cast<size_t>(voff) + static_cast<size_t>(soff), sizeof(v));
    return v;
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ uint8_t ld_b8(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return *(r + static_cast<size_t>(voff) + static_cast<size_t>(soff));
}

template <int AUX = kBypassGl2AndMall>
__device__ __forceinline__ int8_t ld_i8(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    return static_cast<int8_t>(*(r + static_cast<size_t>(voff) + static_cast<size_t>(soff)));
}

template <int AUX = kCached>
__device__ __forceinline__ float ld_f32(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    float v;
    __builtin_memcpy(&v, r + static_cast<size_t>(voff) + static_cast<size_t>(soff), sizeof(v));
    return v;
}

template <int AUX = kCached>
__device__ __forceinline__ void st_f32(rsrc_t r, uint32_t voff, float x, uint32_t soff = 0u) {
    uint8_t* dst = const_cast<uint8_t*>(r) + static_cast<size_t>(voff) + static_cast<size_t>(soff);
    __builtin_memcpy(dst, &x, sizeof(x));
}

template <int AUX = kCached>
__device__ __forceinline__ float4 ld_f4(rsrc_t r, uint32_t voff, uint32_t soff = 0u) {
    float4 v;
    __builtin_memcpy(&v, r + static_cast<size_t>(voff) + static_cast<size_t>(soff), sizeof(v));
    return v;
}

template <int AUX = kCached>
__device__ __forceinline__ void st_f4(rsrc_t r, uint32_t voff, float4 x, uint32_t soff = 0u) {
    uint8_t* dst = const_cast<uint8_t*>(r) + static_cast<size_t>(voff) + static_cast<size_t>(soff);
    __builtin_memcpy(dst, &x, sizeof(x));
}

#endif

}  // namespace strata::poly::hip_mall
