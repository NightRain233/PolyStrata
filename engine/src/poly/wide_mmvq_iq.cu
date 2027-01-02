// src/poly/wide_mmvq_iq.cu - Single-pass CUDA SM80+ INT8 Tensor Core wide_mmvq kernels for
// 2-bit / 3-bit / IQ4 256-value superblock formats:
//   Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).
//
// Design:
//   - 128 threads (4 warps/CTA), 16 output rows/CTA, NTILES * 8 columns/CTA (NTILES in {1, 2, 4, 8}).
//   - Zero dynamic SMEM (<= 31.3 KiB static SMEM worst-case IQ2_S@NTILES=8; 9-15 KiB at NTILES=2).
//   - 2-stage double-buffered cp.async.cg.L2::128B weight superblock ring with exact OOB-safe boundary fallback
//     for arbitrary 2-byte-aligned buffers + bank-conflict-free 304B-strided SMEM Q8_1 staging.
//   - Cooperative SMEM codebook staging (s_grid) overlapped with prologue weight prefetch.
//   - Exact mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32: 1 full K=32 MMA for per-32 scaled types
//     (IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS) and Q3_K (lossless SWAR scale-fusion when warp scales != -32, exact
//     2-half-K fallback when any warp scale == -32), and 2 half-K MMAs for per-16 scaled types (Q2_K, IQ2_XS, IQ2_S),
//     with exact per-16 quantized activation sums via warp-shuffle dp4a for Q2_K min terms.
//   - Gated under wide_mmvq::enabled() (atomic rollback: STRATA_POLY_WIDE_MMA=0).
//   - Compiles cleanly on sm_75 (no-op via query_caps_iq), sm_80..sm_121, and HIP (no-op stubs).
#include "wide_mmvq_iq.cuh"

#include <climits>
#include <cstddef>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(__HIPCC__)

namespace strata::poly::wide_mmvq {

void warm_iq() noexcept {}

bool run_iq(int, const void*, const void*, float*, int, int, int, void*, float) {
    return false;
}

bool run_many_iq(int, const ManySeg*, int, const void*, int, int, void*, float) {
    return false;
}

}  // namespace strata::poly::wide_mmvq

#else  // CUDA

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly::wide_mmvq {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kIqQK = 256;
constexpr int kIqQ8K = 32;
constexpr int kXRowBytes = 8 * 36;       // 288 B = 18 * 16 B
constexpr int kXRowU32 = kXRowBytes / 4; // 72 uint32_t
constexpr int kXStride = 304;            // 19 * 16 B = 76 u32 (gcd(76, 32) == 4 -> 0 bank conflicts)

struct WideIqQ81Block {
    half2 ds;
    int8_t qs[32];
};

static_assert(sizeof(WideIqQ81Block) == 36 && sizeof(WideIqQ81Block) == sizeof(block_q8_1));
static_assert(alignof(WideIqQ81Block) == 4);
static_assert(sizeof(block_q2_K) == 84);
static_assert(sizeof(block_q3_K) == 110);
static_assert(sizeof(block_iq2_xxs) == 66);
static_assert(sizeof(block_iq2_xs) == 74);
static_assert(sizeof(block_iq3_xxs) == 98);
static_assert(sizeof(block_iq3_s) == 110);
static_assert(sizeof(block_iq2_s) == 82);
static_assert(sizeof(block_iq4_xs) == 136);

template <int TYPE>
struct IqTraits;

template <>
struct IqTraits<10> {  // Q2_K
    static constexpr int kSbBytes = 84;
    static constexpr int kChunks = 7;     // max(14 + 84) = 98 <= 112
    static constexpr int kWStride = 112;  // 7 * 16 B (odd -> 0 bank conflicts)
    static constexpr int kGridU32 = 1;
    static constexpr bool kPer16 = true;
    static constexpr bool kHasMin = true;
};
template <>
struct IqTraits<11> {  // Q3_K
    static constexpr int kSbBytes = 110;
    static constexpr int kChunks = 8;     // max(14 + 110) = 124 <= 128
    static constexpr int kWStride = 144;  // 9 * 16 B (odd -> 0 bank conflicts)
    static constexpr int kGridU32 = 1;
    [[maybe_unused]] static constexpr bool kPer16 = true;
    [[maybe_unused]] static constexpr bool kHasMin = false;
};
template <>
struct IqTraits<16> {  // IQ2_XXS
    static constexpr int kSbBytes = 66;
    static constexpr int kChunks = 5;     // max(14 + 66) = 80 <= 80
    static constexpr int kWStride = 80;   // 5 * 16 B (odd -> 0 bank conflicts)
    static constexpr int kGridU32 = 512;  // 2 KiB
    static constexpr bool kPer16 = false;
    [[maybe_unused]] static constexpr bool kHasMin = false;
};
template <>
struct IqTraits<17> {  // IQ2_XS
    static constexpr int kSbBytes = 74;
    static constexpr int kChunks = 6;     // max(14 + 74) = 88 <= 96
    static constexpr int kWStride = 112;  // 7 * 16 B (odd -> 0 bank conflicts)
    static constexpr int kGridU32 = 1024; // 4 KiB
    static constexpr bool kPer16 = true;
    static constexpr bool kHasMin = false;
};
template <>
struct IqTraits<18> {  // IQ3_XXS
    static constexpr int kSbBytes = 98;
    static constexpr int kChunks = 7;     // max(14 + 98) = 112 <= 112
    static constexpr int kWStride = 112;  // 7 * 16 B (odd -> 0 bank conflicts)
    static constexpr int kGridU32 = 256;  // 1 KiB
    static constexpr bool kPer16 = false;
    [[maybe_unused]] static constexpr bool kHasMin = false;
};
template <>
struct IqTraits<21> {  // IQ3_S
    static constexpr int kSbBytes = 110;
    static constexpr int kChunks = 8;     // max(14 + 110) = 124 <= 128
    static constexpr int kWStride = 144;  // 9 * 16 B (odd -> 0 bank conflicts)
    static constexpr int kGridU32 = 512;  // 2 KiB
    static constexpr bool kPer16 = false;
    [[maybe_unused]] static constexpr bool kHasMin = false;
};
template <>
struct IqTraits<22> {  // IQ2_S
    static constexpr int kSbBytes = 82;
    static constexpr int kChunks = 6;     // max(14 + 82) = 96 <= 96
    static constexpr int kWStride = 112;  // 7 * 16 B (odd -> 0 bank conflicts)
    static constexpr int kGridU32 = 2048; // 8 KiB
    static constexpr bool kPer16 = true;
    static constexpr bool kHasMin = false;
};
template <>
struct IqTraits<23> {  // IQ4_XS
    static constexpr int kSbBytes = 136;
    static constexpr int kChunks = 10;    // max(14 + 136) = 150 <= 160
    static constexpr int kWStride = 176;  // 11 * 16 B (odd -> 0 bank conflicts)
    static constexpr int kGridU32 = 1;
    static constexpr bool kPer16 = false;
    [[maybe_unused]] static constexpr bool kHasMin = false;
};

struct WideIqManyArgs {
    const void* w[4];
    float* y[4];
    int n_out[4];
    int blk0[5];  // cumulative 16-row CTA offsets
    int n_segs;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void iq_mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void iq_cp16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void iq_cp16_cg128(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void iq_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void iq_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Safe 2-byte aligned loads from SMEM (all 8 superblock formats sit at even byte offset w_off in [0..14]).
__device__ __forceinline__ uint16_t ld2_smem(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t ld4_u2_smem(const uint8_t* p) {
    return static_cast<uint32_t>(ld2_smem(p)) | (static_cast<uint32_t>(ld2_smem(p + 2)) << 16);
}

__device__ __forceinline__ float h2f_u16(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// Scalar 6-bit signed Q3_K sub-scale decode (matches dequant_q3_K, 0 local stack).
[[maybe_unused]] __device__ __forceinline__ int q3_k_scale_at(const uint8_t* scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

// Exact SWAR int8 multiplication of 4 packed unsigned 3-bit codes u_i in [0..7] (q_i = u_i - 4 in [-4..3])
// by a signed 6-bit Q3_K sub-scale sc in [-31..31]:
//   max(u_i * |sc|) = 7 * 31 = 217 <= 255 (zero inter-byte carry),
//   q_i * sc in [-124..+124] fits exactly in signed int8_t without saturation.
__device__ __forceinline__ uint32_t q3_k_mul4_exact(uint32_t u4, int sc) {
    const uint32_t asc = static_cast<uint32_t>(sc < 0 ? -sc : sc);
    const uint32_t prod = u4 * asc;
    const uint32_t bias4 = (asc << 2) * 0x01010101u;
    return (sc >= 0) ? __vsub4(prod, bias4) : __vsub4(bias4, prod);
}

// Exact match to ksigns_iq2xs[v7]: 7 stored sign bits + even-parity 8th sign bit (0 memory loads).
__device__ __forceinline__ uint32_t iq_even_signs(uint32_t v7) {
    return v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
}

// Branchless two's-complement negation of 4 packed positive bytes strictly in [1, 127] (0 inter-byte carry).
__device__ __forceinline__ uint32_t iq_swar_neg(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

// Register-immediate kvalues_iq4nl lookup via __byte_perm (0 memory loads, 0 SMEM).
// kvalues_iq4nl = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
__device__ __forceinline__ void iq4_lookup_pair(uint32_t q4, uint32_t& lo_out, uint32_t& hi_out) {
    constexpr uint32_t kT0 = 0xbfad9881u;  // -127, -104, -83, -65
    constexpr uint32_t kT1 = 0xf6eaddcfu;  //  -49,  -35, -22, -10
    constexpr uint32_t kT2 = 0x26190d01u;  //    1,   13,  25,  38
    constexpr uint32_t kT3 = 0x71594535u;  //   53,   69,  89, 113

    const uint32_t s0 = q4 & 0x7777u;
    const uint32_t l0 = __byte_perm(kT0, kT1, s0);
    const uint32_t h0 = __byte_perm(kT2, kT3, s0);
    const uint32_t m0 = 0x3210u | ((q4 & 0x8888u) >> 1);
    const uint32_t tmp0 = __byte_perm(l0, h0, m0);

    const uint32_t q4_hi = q4 >> 16;
    const uint32_t s1 = q4_hi & 0x7777u;
    const uint32_t l1 = __byte_perm(kT0, kT1, s1);
    const uint32_t h1 = __byte_perm(kT2, kT3, s1);
    const uint32_t m1 = 0x3210u | ((q4_hi & 0x8888u) >> 1);
    const uint32_t tmp1 = __byte_perm(l1, h1, m1);

    lo_out = __byte_perm(tmp0, tmp1, 0x6420u);
    hi_out = __byte_perm(tmp0, tmp1, 0x7531u);
}

template <int TYPE>
__device__ __forceinline__ void stage_iq_grid(uint32_t* __restrict__ s_grid, int tid) {
    if constexpr (TYPE == 16) {
        auto* dst64 = reinterpret_cast<uint64_t*>(s_grid);
#pragma unroll
        for (int i = tid; i < 256; i += 128) dst64[i] = iq2xxs_grid[i];
    } else if constexpr (TYPE == 17) {
        auto* dst64 = reinterpret_cast<uint64_t*>(s_grid);
#pragma unroll
        for (int i = tid; i < 512; i += 128) dst64[i] = iq2xs_grid[i];
    } else if constexpr (TYPE == 18) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
    } else if constexpr (TYPE == 21) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
    } else if constexpr (TYPE == 22) {
        auto* dst64 = reinterpret_cast<uint64_t*>(s_grid);
#pragma unroll
        for (int i = tid; i < 1024; i += 128) dst64[i] = iq2s_grid[i];
    } else {
        (void) s_grid;
        (void) tid;
    }
}

template <int TYPE>
__device__ __forceinline__ void decode_iq_row(
    const uint32_t* __restrict__ s_grid,
    const uint8_t* __restrict__ p,
    int ib, int t,
    uint32_t& a_lo, uint32_t& a_hi,
    float& dl_lo, float& dl_hi,
    float& ml_lo, float& ml_hi) {
    if constexpr (TYPE == 10) {
        // Q2_K (84 B): scales[16], qs[64], half d, half dmin.
        const int n = ib >> 2;
        const int shift = (ib & 3) * 2;
        const float d = h2f_u16(ld2_smem(p + 80));
        const float dmin = h2f_u16(ld2_smem(p + 82));
        const uint8_t sc_lo = p[2 * ib + 0];
        const uint8_t sc_hi = p[2 * ib + 1];
        dl_lo = d * static_cast<float>(sc_lo & 0xFu);
        dl_hi = d * static_cast<float>(sc_hi & 0xFu);
        ml_lo = dmin * static_cast<float>(sc_lo >> 4);
        ml_hi = dmin * static_cast<float>(sc_hi >> 4);
        if (!isfinite(dl_lo)) dl_lo = 0.0f;
        if (!isfinite(dl_hi)) dl_hi = 0.0f;
        if (!isfinite(ml_lo)) ml_lo = 0.0f;
        if (!isfinite(ml_hi)) ml_hi = 0.0f;
        const uint32_t q_lo = ld4_u2_smem(p + 16 + 32 * n + 4 * t);
        const uint32_t q_hi = ld4_u2_smem(p + 16 + 32 * n + 16 + 4 * t);
        a_lo = (dl_lo != 0.0f) ? ((q_lo >> shift) & 0x03030303u) : 0u;
        a_hi = (dl_hi != 0.0f) ? ((q_hi >> shift) & 0x03030303u) : 0u;
    } else if constexpr (TYPE == 11) {
        // Q3_K (110 B): hmask[32], qs[64], scales[12], half d.
        const int n = ib >> 2;
        const int shift = (ib & 3) * 2;
        const float d = h2f_u16(ld2_smem(p + 108));
        dl_lo = d * static_cast<float>(q3_k_scale_at(p + 96, 2 * ib + 0));
        dl_hi = d * static_cast<float>(q3_k_scale_at(p + 96, 2 * ib + 1));
        if (!isfinite(dl_lo)) dl_lo = 0.0f;
        if (!isfinite(dl_hi)) dl_hi = 0.0f;
        ml_lo = 0.0f;
        ml_hi = 0.0f;
        const uint32_t ql0 = (ld4_u2_smem(p + 32 + 32 * n + 4 * t) >> shift) & 0x03030303u;
        const uint32_t hm0 = (ld4_u2_smem(p + 4 * t) >> ib) & 0x01010101u;
        a_lo = (dl_lo != 0.0f)
                   ? static_cast<uint32_t>(__vsubss4(static_cast<int>(ql0 | (hm0 << 2)), 0x04040404))
                   : 0u;
        const uint32_t ql1 = (ld4_u2_smem(p + 32 + 32 * n + 16 + 4 * t) >> shift) & 0x03030303u;
        const uint32_t hm1 = (ld4_u2_smem(p + 16 + 4 * t) >> ib) & 0x01010101u;
        a_hi = (dl_hi != 0.0f)
                   ? static_cast<uint32_t>(__vsubss4(static_cast<int>(ql1 | (hm1 << 2)), 0x04040404))
                   : 0u;
    } else if constexpr (TYPE == 16) {
        // IQ2_XXS (66 B): half d, uint16_t qs[32].
        const float d = h2f_u16(ld2_smem(p));
        const uint32_t aux1 = ld4_u2_smem(p + 6 + 8 * ib);
        dl_lo = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        if (!isfinite(dl_lo)) dl_lo = 0.0f;
        dl_hi = dl_lo;
        ml_lo = 0.0f;
        ml_hi = 0.0f;
        if (dl_lo == 0.0f) {
            a_lo = 0u;
            a_hi = 0u;
            return;
        }
        const int l_lo = t >> 1;
        const int l_hi = 2 + l_lo;
        const uint32_t half = static_cast<uint32_t>(t & 1);
        const uint32_t hsh = half << 2;
        const uint32_t idx_lo = p[2 + 8 * ib + l_lo];
        const uint32_t idx_hi = p[2 + 8 * ib + l_hi];
        const uint32_t n_lo = (iq_even_signs((aux1 >> (7 * l_lo)) & 0x7Fu) >> hsh) & 0xFu;
        const uint32_t n_hi = (iq_even_signs((aux1 >> (7 * l_hi)) & 0x7Fu) >> hsh) & 0xFu;
        a_lo = iq_swar_neg(s_grid[(idx_lo << 1) | half], n_lo);
        a_hi = iq_swar_neg(s_grid[(idx_hi << 1) | half], n_hi);
    } else if constexpr (TYPE == 17) {
        // IQ2_XS (74 B): half d, uint16_t qs[32], uint8_t scales[8].
        const float d = h2f_u16(ld2_smem(p));
        const uint8_t sc = p[66 + ib];
        dl_lo = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        dl_hi = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        if (!isfinite(dl_lo)) dl_lo = 0.0f;
        if (!isfinite(dl_hi)) dl_hi = 0.0f;
        ml_lo = 0.0f;
        ml_hi = 0.0f;
        const int l_lo = t >> 1;
        const uint32_t half = static_cast<uint32_t>(t & 1);
        const uint32_t hsh = half << 2;
        const uint32_t q_lo = ld2_smem(p + 2 + 8 * ib + 2 * l_lo);
        const uint32_t q_hi = ld2_smem(p + 2 + 8 * ib + 4 + 2 * l_lo);
        a_lo = (dl_lo != 0.0f)
                   ? iq_swar_neg(s_grid[((q_lo & 511u) << 1) | half], (iq_even_signs(q_lo >> 9) >> hsh) & 0xFu)
                   : 0u;
        a_hi = (dl_hi != 0.0f)
                   ? iq_swar_neg(s_grid[((q_hi & 511u) << 1) | half], (iq_even_signs(q_hi >> 9) >> hsh) & 0xFu)
                   : 0u;
    } else if constexpr (TYPE == 18) {
        // IQ3_XXS (98 B): half d, uint8_t qs[96].
        const float d = h2f_u16(ld2_smem(p));
        const uint32_t aux32 = ld4_u2_smem(p + 66 + 4 * ib);
        dl_lo = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        if (!isfinite(dl_lo)) dl_lo = 0.0f;
        dl_hi = dl_lo;
        ml_lo = 0.0f;
        ml_hi = 0.0f;
        if (dl_lo == 0.0f) {
            a_lo = 0u;
            a_hi = 0u;
            return;
        }
        const int sh_lo = 7 * (t >> 1);
        const int sh_hi = 14 + sh_lo;
        const int hsh = 4 * (t & 1);
        const uint32_t n_lo = (iq_even_signs((aux32 >> sh_lo) & 0x7Fu) >> hsh) & 0xFu;
        const uint32_t n_hi = (iq_even_signs((aux32 >> sh_hi) & 0x7Fu) >> hsh) & 0xFu;
        a_lo = iq_swar_neg(s_grid[p[2 + 8 * ib + t]], n_lo);
        a_hi = iq_swar_neg(s_grid[p[2 + 8 * ib + 4 + t]], n_hi);
    } else if constexpr (TYPE == 21) {
        // IQ3_S (110 B): half d, qs[64], qh[8], signs[32], scales[4].
        const float d = h2f_u16(ld2_smem(p));
        const int ls = (p[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF;
        dl_lo = d * static_cast<float>(1 + 2 * ls);
        if (!isfinite(dl_lo)) dl_lo = 0.0f;
        dl_hi = dl_lo;
        ml_lo = 0.0f;
        ml_hi = 0.0f;
        if (dl_lo == 0.0f) {
            a_lo = 0u;
            a_hi = 0u;
            return;
        }
        const uint32_t qh = p[66 + ib];
        const uint32_t idx_lo = static_cast<uint32_t>(p[2 + 8 * ib + t]) | (((qh >> t) & 1u) << 8);
        const uint32_t idx_hi = static_cast<uint32_t>(p[2 + 8 * ib + 4 + t]) | (((qh >> (4 + t)) & 1u) << 8);
        const int hsh = 4 * (t & 1);
        const uint32_t n_lo = (static_cast<uint32_t>(p[74 + 4 * ib + (t >> 1)]) >> hsh) & 0xFu;
        const uint32_t n_hi = (static_cast<uint32_t>(p[74 + 4 * ib + 2 + (t >> 1)]) >> hsh) & 0xFu;
        a_lo = iq_swar_neg(s_grid[idx_lo], n_lo);
        a_hi = iq_swar_neg(s_grid[idx_hi], n_hi);
    } else if constexpr (TYPE == 22) {
        // IQ2_S (82 B): half d, qs[64] (qs_lo[32] + signs[32]), qh[8], scales[8].
        const float d = h2f_u16(ld2_smem(p));
        const uint8_t sc = p[74 + ib];
        dl_lo = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        dl_hi = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        if (!isfinite(dl_lo)) dl_lo = 0.0f;
        if (!isfinite(dl_hi)) dl_hi = 0.0f;
        ml_lo = 0.0f;
        ml_hi = 0.0f;
        const int l_lo = t >> 1;
        const int l_hi = 2 + l_lo;
        const uint32_t half = static_cast<uint32_t>(t & 1);
        const uint32_t hsh = half << 2;
        const uint32_t qh = p[66 + ib];
        const uint32_t idx_lo = static_cast<uint32_t>(p[2 + 4 * ib + l_lo]) | (((qh >> (2 * l_lo)) & 3u) << 8);
        const uint32_t idx_hi = static_cast<uint32_t>(p[2 + 4 * ib + l_hi]) | (((qh >> (2 * l_hi)) & 3u) << 8);
        const uint32_t n_lo = (static_cast<uint32_t>(p[34 + 4 * ib + l_lo]) >> hsh) & 0xFu;
        const uint32_t n_hi = (static_cast<uint32_t>(p[34 + 4 * ib + l_hi]) >> hsh) & 0xFu;
        a_lo = (dl_lo != 0.0f) ? iq_swar_neg(s_grid[(idx_lo << 1) | half], n_lo) : 0u;
        a_hi = (dl_hi != 0.0f) ? iq_swar_neg(s_grid[(idx_hi << 1) | half], n_hi) : 0u;
    } else if constexpr (TYPE == 23) {
        // IQ4_XS (136 B): half d, uint16_t scales_h, uint8_t scales_l[4], uint8_t qs[128].
        const float d = h2f_u16(ld2_smem(p));
        const uint16_t scales_h = ld2_smem(p + 2);
        const int ls = ((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
        dl_lo = d * static_cast<float>(ls - 32);
        if (!isfinite(dl_lo)) dl_lo = 0.0f;
        dl_hi = dl_lo;
        ml_lo = 0.0f;
        ml_hi = 0.0f;
        if (dl_lo == 0.0f) {
            a_lo = 0u;
            a_hi = 0u;
            return;
        }
        const uint32_t q4 = ld4_u2_smem(p + 8 + 16 * ib + 4 * t);
        iq4_lookup_pair(q4, a_lo, a_hi);
    }
}

#endif  // __CUDA_ARCH__ >= 800

template <int TYPE, int NTILES>
__device__ __forceinline__ void poly_iq_mma_body(
    const uint8_t* __restrict__ w,
    const WideIqQ81Block* x,
    float* y,
    int n_in, int n_out, int ncols, int row0, int c0, float out_scale) {
    static_assert(NTILES == 1 || NTILES == 2 || NTILES == 4 || NTILES == 8, "NTILES must be 1, 2, 4, or 8");
    using T = IqTraits<TYPE>;
    constexpr int kSbBytes = T::kSbBytes;
    constexpr int kChunks = T::kChunks;
    constexpr int kWStride = T::kWStride;
    constexpr int kGridU32 = T::kGridU32;
    constexpr int kXCols = 8 * NTILES;
    static_assert(14 + kSbBytes <= kChunks * 16, "16B cp.async envelope must cover max 2B-aligned offset + block");
    static_assert(kChunks * 16 <= kWStride, "kWStride must fit kChunks * 16 bytes");

    struct SmemLayout {
        alignas(16) uint32_t s_grid[kGridU32];
        alignas(16) uint8_t s_w[2][16][kWStride];
        union {
            alignas(16) uint8_t s_x[kXCols][kXStride];
            alignas(16) float ep[4][16][kXCols + 1];
            uint4 align_dummy;
        } u;
        uint8_t w_off[2][16];
    };
    static_assert(sizeof(SmemLayout) <= 32768u, "static SMEM must stay <= 32 KiB for zero dynamic SMEM");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ SmemLayout sm;

    const int nc = min(kXCols, ncols - c0);
    const int nb = n_in / kIqQK;
    if (nc <= 0 || nb <= 0) {
        pdl_trigger();
        return;
    }

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int x_stride = n_in / kIqQ8K;

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    const std::size_t row_bytes = std::size_t(nb) * std::size_t(kSbBytes);
    const uint8_t* const w_ld_base = w + std::size_t(min(row0 + r_ld, n_out - 1)) * row_bytes;
    const std::uintptr_t w_base_addr = reinterpret_cast<std::uintptr_t>(w);
    const std::uintptr_t w_end_addr = w_base_addr + std::uintptr_t(std::size_t(n_out) * row_bytes);

    auto stage_w = [&](int kbx, int st) {
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(w_ld_base + std::size_t(kbx) * kSbBytes);
        const std::uintptr_t aligned_addr = addr & ~std::uintptr_t(15);
        const uint8_t off = static_cast<uint8_t>(addr & std::uintptr_t(15));
        const bool safe_vec16 =
            (aligned_addr >= w_base_addr) && (w_end_addr - aligned_addr >= std::uintptr_t(kChunks * 16));
        if (safe_vec16) {
            const uint8_t* const aligned_src = reinterpret_cast<const uint8_t*>(aligned_addr);
            if constexpr (kChunks <= 8) {
                if (l8 < kChunks) {
                    iq_cp16_cg128(&sm.s_w[st][r_ld][l8 * 16], aligned_src + l8 * 16);
                }
            } else {
                iq_cp16_cg128(&sm.s_w[st][r_ld][l8 * 16], aligned_src + l8 * 16);
                if (l8 < kChunks - 8) {
                    iq_cp16_cg128(&sm.s_w[st][r_ld][(l8 + 8) * 16], aligned_src + (l8 + 8) * 16);
                }
            }
            if (l8 == 0) sm.w_off[st][r_ld] = off;
        } else {
            constexpr int kU16 = kSbBytes / 2;
            const auto* const src16 = reinterpret_cast<const uint16_t*>(addr);
            auto* const dst16 = reinterpret_cast<uint16_t*>(sm.s_w[st][r_ld]);
#pragma unroll
            for (int i = l8; i < kU16; i += 8) {
                dst16[i] = src16[i];
            }
            if (l8 == 0) sm.w_off[st][r_ld] = 0u;
        }
        iq_cp_commit();
    };

    const bool x_aligned16 = (reinterpret_cast<std::uintptr_t>(x) & std::uintptr_t(15)) == 0u;
    auto stage_x = [&](int kbx) {
        const std::size_t x_sb_off = std::size_t(kbx) * std::size_t(kXRowBytes);
        if constexpr (NTILES == 1) {
            const int lc = tid >> 4;
            const int lane16 = tid & 15;
            if (lc < nc) {
                const uint8_t* const xsrc =
                    reinterpret_cast<const uint8_t*>(x + std::size_t(c0 + lc) * std::size_t(x_stride)) + x_sb_off;
                if (x_aligned16) {
                    iq_cp16_ca(&sm.u.s_x[lc][lane16 * 16], xsrc + lane16 * 16);
                    if (lane16 < 2) {
                        iq_cp16_ca(&sm.u.s_x[lc][(lane16 + 16) * 16], xsrc + (lane16 + 16) * 16);
                    }
                } else {
                    const auto* const src32 = reinterpret_cast<const uint32_t*>(xsrc);
                    auto* const dst32 = reinterpret_cast<uint32_t*>(sm.u.s_x[lc]);
#pragma unroll
                    for (int i = lane16; i < kXRowU32; i += 16) dst32[i] = src32[i];
                }
            }
        } else {
            constexpr int kColPasses = NTILES / 2;
            const int lc0 = tid >> 3;
            const int lane8 = tid & 7;
#pragma unroll
            for (int p = 0; p < kColPasses; ++p) {
                const int lc = lc0 + p * 16;
                if (lc < nc) {
                    const uint8_t* const xsrc =
                        reinterpret_cast<const uint8_t*>(x + std::size_t(c0 + lc) * std::size_t(x_stride)) + x_sb_off;
                    if (x_aligned16) {
                        iq_cp16_ca(&sm.u.s_x[lc][lane8 * 16], xsrc + lane8 * 16);
                        iq_cp16_ca(&sm.u.s_x[lc][(lane8 + 8) * 16], xsrc + (lane8 + 8) * 16);
                        if (lane8 < 2) {
                            iq_cp16_ca(&sm.u.s_x[lc][(lane8 + 16) * 16], xsrc + (lane8 + 16) * 16);
                        }
                    } else {
                        const auto* const src32 = reinterpret_cast<const uint32_t*>(xsrc);
                        auto* const dst32 = reinterpret_cast<uint32_t*>(sm.u.s_x[lc]);
#pragma unroll
                        for (int i = lane8; i < kXRowU32; i += 8) dst32[i] = src32[i];
                    }
                }
            }
        }
        iq_cp_commit();
    };

    // Prologue: launch first superblock weight fetch + stage codebook in SMEM before waiting on upstream PDL.
    stage_w(0, 0);
    stage_iq_grid<TYPE>(sm.s_grid, tid);

    pdl_trigger();
    pdl_wait();

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int kbx = 0; kbx < nb; ++kbx) {
        const int cur = kbx & 1;
        const int nxt = cur ^ 1;
        // Stage x(kbx) before w(kbx+1) so iq_cp_wait<1>() completes both w(kbx) and x(kbx) while w(kbx+1) flies.
        stage_x(kbx);
        if (kbx + 1 < nb) {
            stage_w(kbx + 1, nxt);
            iq_cp_wait<1>();
        } else {
            iq_cp_wait<0>();
        }
        __syncthreads();

        const uint8_t* const pa = sm.s_w[cur][g] + sm.w_off[cur][g];
        const uint8_t* const pb = sm.s_w[cur][g + 8] + sm.w_off[cur][g + 8];

        if constexpr (TYPE == 11) {
            // Q3_K (110 B): 0-ULP lossless full-K SWAR MMA.
            // Hoist d, scales (2 u32 loads/row for warp wp's 4 sub-scales), hmask, and qs (n = wp >> 1) once per SB.
            const float da = h2f_u16(ld2_smem(pa + 108));
            const float db = h2f_u16(ld2_smem(pb + 108));
            const bool a_ok = isfinite(da) && (da != 0.0f);
            const bool b_ok = isfinite(db) && (db != 0.0f);
            const float fda = a_ok ? da : 0.0f;
            const float fdb = b_ok ? db : 0.0f;

            const int sc_lo_off = 96 + ((wp & 1) << 2);
            const int lo_nib_sh = (wp & 2) << 1;
            const int hi_bit_sh = wp << 1;
            const uint32_t us4_a =
                ((ld4_u2_smem(pa + sc_lo_off) >> lo_nib_sh) & 0x0F0F0F0Fu) |
                (((ld4_u2_smem(pa + 104) >> hi_bit_sh) & 0x03030303u) << 4);
            const uint32_t us4_b =
                ((ld4_u2_smem(pb + sc_lo_off) >> lo_nib_sh) & 0x0F0F0F0Fu) |
                (((ld4_u2_smem(pb + 104) >> hi_bit_sh) & 0x03030303u) << 4);

            const int n_half = wp >> 1;
            const uint32_t hm_a0 = ld4_u2_smem(pa + 4 * t);
            const uint32_t hm_a1 = ld4_u2_smem(pa + 16 + 4 * t);
            const uint32_t hm_b0 = ld4_u2_smem(pb + 4 * t);
            const uint32_t hm_b1 = ld4_u2_smem(pb + 16 + 4 * t);
            const uint32_t ql_a0 = ld4_u2_smem(pa + 32 + 32 * n_half + 4 * t);
            const uint32_t ql_a1 = ld4_u2_smem(pa + 32 + 32 * n_half + 16 + 4 * t);
            const uint32_t ql_b0 = ld4_u2_smem(pb + 32 + 32 * n_half + 4 * t);
            const uint32_t ql_b1 = ld4_u2_smem(pb + 32 + 32 * n_half + 16 + 4 * t);

            float blk_acc[NTILES][4];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                blk_acc[nt][0] = 0.0f;
                blk_acc[nt][1] = 0.0f;
                blk_acc[nt][2] = 0.0f;
                blk_acc[nt][3] = 0.0f;
            }

#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                const int ib = wp * 2 + s;
                const int shift = (ib & 3) * 2;
                const int sla = a_ok ? (static_cast<int>((us4_a >> (16 * s)) & 0xFFu) - 32) : 0;
                const int sha = a_ok ? (static_cast<int>((us4_a >> (16 * s + 8)) & 0xFFu) - 32) : 0;
                const int slb = b_ok ? (static_cast<int>((us4_b >> (16 * s)) & 0xFFu) - 32) : 0;
                const int shb = b_ok ? (static_cast<int>((us4_b >> (16 * s + 8)) & 0xFFu) - 32) : 0;

                const uint32_t u_a0 = ((ql_a0 >> shift) & 0x03030303u) | (((hm_a0 >> ib) & 0x01010101u) << 2);
                const uint32_t u_a2 = ((ql_a1 >> shift) & 0x03030303u) | (((hm_a1 >> ib) & 0x01010101u) << 2);
                const uint32_t u_b0 = ((ql_b0 >> shift) & 0x03030303u) | (((hm_b0 >> ib) & 0x01010101u) << 2);
                const uint32_t u_b2 = ((ql_b1 >> shift) & 0x03030303u) | (((hm_b1 >> ib) & 0x01010101u) << 2);

                const bool no_m32 = __all_sync(0xffffffffu, sla != -32 && sha != -32 && slb != -32 && shb != -32);
                if (no_m32) {
                    const uint32_t a0 = q3_k_mul4_exact(u_a0, sla);
                    const uint32_t a2 = q3_k_mul4_exact(u_a2, sha);
                    const uint32_t a1 = q3_k_mul4_exact(u_b0, slb);
                    const uint32_t a3 = q3_k_mul4_exact(u_b2, shb);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int lcb = 8 * nt;
                        if (lcb >= nc) continue;
                        const int lcg = lcb + g;
                        const WideIqQ81Block* const xg =
                            (lcg < nc) ? (reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcg]) + ib) : nullptr;
                        const uint32_t b0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
                        const uint32_t b1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;

                        const int lcc0 = min(lcb + 2 * t, nc - 1);
                        const int lcc1 = min(lcb + 2 * t + 1, nc - 1);
                        const float dx_c0 =
                            __low2float((reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcc0]) + ib)->ds);
                        const float dx_c1 =
                            __low2float((reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcc1]) + ib)->ds);

                        int d[4];
                        iq_mma_s8(d, a0, a1, a2, a3, b0, b1);
                        blk_acc[nt][0] = fmaf(dx_c0, static_cast<float>(d[0]), blk_acc[nt][0]);
                        blk_acc[nt][1] = fmaf(dx_c1, static_cast<float>(d[1]), blk_acc[nt][1]);
                        blk_acc[nt][2] = fmaf(dx_c0, static_cast<float>(d[2]), blk_acc[nt][2]);
                        blk_acc[nt][3] = fmaf(dx_c1, static_cast<float>(d[3]), blk_acc[nt][3]);
                    }
                } else {
                    const uint32_t a0 = a_ok ? static_cast<uint32_t>(__vsubss4(static_cast<int>(u_a0), 0x04040404)) : 0u;
                    const uint32_t a2 = a_ok ? static_cast<uint32_t>(__vsubss4(static_cast<int>(u_a2), 0x04040404)) : 0u;
                    const uint32_t a1 = b_ok ? static_cast<uint32_t>(__vsubss4(static_cast<int>(u_b0), 0x04040404)) : 0u;
                    const uint32_t a3 = b_ok ? static_cast<uint32_t>(__vsubss4(static_cast<int>(u_b2), 0x04040404)) : 0u;
                    const float fsla = static_cast<float>(sla);
                    const float fsha = static_cast<float>(sha);
                    const float fslb = static_cast<float>(slb);
                    const float fshb = static_cast<float>(shb);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int lcb = 8 * nt;
                        if (lcb >= nc) continue;
                        const int lcg = lcb + g;
                        const WideIqQ81Block* const xg =
                            (lcg < nc) ? (reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcg]) + ib) : nullptr;
                        const uint32_t b0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
                        const uint32_t b1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;

                        const int lcc0 = min(lcb + 2 * t, nc - 1);
                        const int lcc1 = min(lcb + 2 * t + 1, nc - 1);
                        const float dx_c0 =
                            __low2float((reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcc0]) + ib)->ds);
                        const float dx_c1 =
                            __low2float((reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcc1]) + ib)->ds);

                        int d[4];
                        iq_mma_s8(d, a0, a1, 0u, 0u, b0, 0u);
                        blk_acc[nt][0] = fmaf(dx_c0, static_cast<float>(d[0]) * fsla, blk_acc[nt][0]);
                        blk_acc[nt][1] = fmaf(dx_c1, static_cast<float>(d[1]) * fsla, blk_acc[nt][1]);
                        blk_acc[nt][2] = fmaf(dx_c0, static_cast<float>(d[2]) * fslb, blk_acc[nt][2]);
                        blk_acc[nt][3] = fmaf(dx_c1, static_cast<float>(d[3]) * fslb, blk_acc[nt][3]);

                        iq_mma_s8(d, a2, a3, 0u, 0u, b1, 0u);
                        blk_acc[nt][0] = fmaf(dx_c0, static_cast<float>(d[0]) * fsha, blk_acc[nt][0]);
                        blk_acc[nt][1] = fmaf(dx_c1, static_cast<float>(d[1]) * fsha, blk_acc[nt][1]);
                        blk_acc[nt][2] = fmaf(dx_c0, static_cast<float>(d[2]) * fshb, blk_acc[nt][2]);
                        blk_acc[nt][3] = fmaf(dx_c1, static_cast<float>(d[3]) * fshb, blk_acc[nt][3]);
                    }
                }
            }

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                acc[nt][0] = fmaf(blk_acc[nt][0], fda, acc[nt][0]);
                acc[nt][1] = fmaf(blk_acc[nt][1], fda, acc[nt][1]);
                acc[nt][2] = fmaf(blk_acc[nt][2], fdb, acc[nt][2]);
                acc[nt][3] = fmaf(blk_acc[nt][3], fdb, acc[nt][3]);
            }
        } else {
#pragma unroll 1
        for (int s = 0; s < 2; ++s) {
            const int ib = wp * 2 + s;
            uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
            float dl_lo_a = 0.0f, dl_hi_a = 0.0f, ml_lo_a = 0.0f, ml_hi_a = 0.0f;
            float dl_lo_b = 0.0f, dl_hi_b = 0.0f, ml_lo_b = 0.0f, ml_hi_b = 0.0f;
            decode_iq_row<TYPE>(sm.s_grid, pa, ib, t, a0, a2, dl_lo_a, dl_hi_a, ml_lo_a, ml_hi_a);
            decode_iq_row<TYPE>(sm.s_grid, pb, ib, t, a1, a3, dl_lo_b, dl_hi_b, ml_lo_b, ml_hi_b);

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int lcb = 8 * nt;
                if (lcb >= nc) continue;
                const int lcg = lcb + g;
                const WideIqQ81Block* const xg =
                    (lcg < nc) ? (reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcg]) + ib) : nullptr;
                const uint32_t b0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
                const uint32_t b1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;

                const int lcc0 = min(lcb + 2 * t, nc - 1);
                const int lcc1 = min(lcb + 2 * t + 1, nc - 1);
                const float dx_c0 =
                    __low2float((reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcc0]) + ib)->ds);
                const float dx_c1 =
                    __low2float((reinterpret_cast<const WideIqQ81Block*>(sm.u.s_x[lcc1]) + ib)->ds);

                if constexpr (!T::kPer16) {
                    int d[4];
                    iq_mma_s8(d, a0, a1, a2, a3, b0, b1);
                    acc[nt][0] = fmaf(dx_c0, static_cast<float>(d[0]) * dl_lo_a, acc[nt][0]);
                    acc[nt][1] = fmaf(dx_c1, static_cast<float>(d[1]) * dl_lo_a, acc[nt][1]);
                    acc[nt][2] = fmaf(dx_c0, static_cast<float>(d[2]) * dl_lo_b, acc[nt][2]);
                    acc[nt][3] = fmaf(dx_c1, static_cast<float>(d[3]) * dl_lo_b, acc[nt][3]);
                } else if constexpr (!T::kHasMin) {
                    int d[4];
                    iq_mma_s8(d, a0, a1, 0u, 0u, b0, 0u);
                    acc[nt][0] = fmaf(dx_c0, static_cast<float>(d[0]) * dl_lo_a, acc[nt][0]);
                    acc[nt][1] = fmaf(dx_c1, static_cast<float>(d[1]) * dl_lo_a, acc[nt][1]);
                    acc[nt][2] = fmaf(dx_c0, static_cast<float>(d[2]) * dl_lo_b, acc[nt][2]);
                    acc[nt][3] = fmaf(dx_c1, static_cast<float>(d[3]) * dl_lo_b, acc[nt][3]);

                    iq_mma_s8(d, a2, a3, 0u, 0u, b1, 0u);
                    acc[nt][0] = fmaf(dx_c0, static_cast<float>(d[0]) * dl_hi_a, acc[nt][0]);
                    acc[nt][1] = fmaf(dx_c1, static_cast<float>(d[1]) * dl_hi_a, acc[nt][1]);
                    acc[nt][2] = fmaf(dx_c0, static_cast<float>(d[2]) * dl_hi_b, acc[nt][2]);
                    acc[nt][3] = fmaf(dx_c1, static_cast<float>(d[3]) * dl_hi_b, acc[nt][3]);
                } else {
                    // Q2_K: exact per-16 quantized activation sums (avoids 32-val ds.y min approximation).
                    int d[4];
                    iq_mma_s8(d, a0, a1, 0u, 0u, b0, 0u);
                    int sx_lo = STRATA_DP4A(0x01010101, static_cast<int>(b0), 0);
                    sx_lo += __shfl_xor_sync(0xffffffffu, sx_lo, 1);
                    sx_lo += __shfl_xor_sync(0xffffffffu, sx_lo, 2);
                    const int sx_lo_c0 = __shfl_sync(0xffffffffu, sx_lo, 4 * (2 * t));
                    const int sx_lo_c1 = __shfl_sync(0xffffffffu, sx_lo, 4 * (2 * t + 1));
                    acc[nt][0] = fmaf(
                        dx_c0, fmaf(static_cast<float>(d[0]), dl_lo_a, -static_cast<float>(sx_lo_c0) * ml_lo_a),
                        acc[nt][0]);
                    acc[nt][1] = fmaf(
                        dx_c1, fmaf(static_cast<float>(d[1]), dl_lo_a, -static_cast<float>(sx_lo_c1) * ml_lo_a),
                        acc[nt][1]);
                    acc[nt][2] = fmaf(
                        dx_c0, fmaf(static_cast<float>(d[2]), dl_lo_b, -static_cast<float>(sx_lo_c0) * ml_lo_b),
                        acc[nt][2]);
                    acc[nt][3] = fmaf(
                        dx_c1, fmaf(static_cast<float>(d[3]), dl_lo_b, -static_cast<float>(sx_lo_c1) * ml_lo_b),
                        acc[nt][3]);

                    iq_mma_s8(d, a2, a3, 0u, 0u, b1, 0u);
                    int sx_hi = STRATA_DP4A(0x01010101, static_cast<int>(b1), 0);
                    sx_hi += __shfl_xor_sync(0xffffffffu, sx_hi, 1);
                    sx_hi += __shfl_xor_sync(0xffffffffu, sx_hi, 2);
                    const int sx_hi_c0 = __shfl_sync(0xffffffffu, sx_hi, 4 * (2 * t));
                    const int sx_hi_c1 = __shfl_sync(0xffffffffu, sx_hi, 4 * (2 * t + 1));
                    acc[nt][0] = fmaf(
                        dx_c0, fmaf(static_cast<float>(d[0]), dl_hi_a, -static_cast<float>(sx_hi_c0) * ml_hi_a),
                        acc[nt][0]);
                    acc[nt][1] = fmaf(
                        dx_c1, fmaf(static_cast<float>(d[1]), dl_hi_a, -static_cast<float>(sx_hi_c1) * ml_hi_a),
                        acc[nt][1]);
                    acc[nt][2] = fmaf(
                        dx_c0, fmaf(static_cast<float>(d[2]), dl_hi_b, -static_cast<float>(sx_hi_c0) * ml_hi_b),
                        acc[nt][2]);
                    acc[nt][3] = fmaf(
                        dx_c1, fmaf(static_cast<float>(d[3]), dl_hi_b, -static_cast<float>(sx_hi_c1) * ml_hi_b),
                        acc[nt][3]);
                }
            }
        }
        }

        if (kbx + 1 < nb) __syncthreads();
    }

    // Reuse u.s_x as 4-warp epilogue reduction buffer.
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int lcol_base = nt * 8;
        if (lcol_base >= nc) continue;
        sm.u.ep[wp][g][lcol_base + 2 * t] = acc[nt][0];
        sm.u.ep[wp][g][lcol_base + 2 * t + 1] = acc[nt][1];
        sm.u.ep[wp][g + 8][lcol_base + 2 * t] = acc[nt][2];
        sm.u.ep[wp][g + 8][lcol_base + 2 * t + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * nc; idx += 128) {
        const int row = idx & 15;
        const int lcol = idx >> 4;
        if (row0 + row < n_out) {
            float val = (sm.u.ep[0][row][lcol] + sm.u.ep[1][row][lcol]) +
                        (sm.u.ep[2][row][lcol] + sm.u.ep[3][row][lcol]);
            if (out_scale != 1.0f) val *= out_scale;
            y[std::size_t(c0 + lcol) * std::size_t(n_out) + std::size_t(row0 + row)] = val;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w;
    (void) x;
    (void) y;
    (void) n_in;
    (void) n_out;
    (void) ncols;
    (void) row0;
    (void) c0;
    (void) out_scale;
#endif
}

template <int TYPE, int NTILES>
__global__ void __launch_bounds__(128, 2)
poly_iq_mma_kernel(const uint8_t* __restrict__ w, const WideIqQ81Block* x, float* y,
                   int n_in, int n_out, int ncols, float out_scale) {
    poly_iq_mma_body<TYPE, NTILES>(w, x, y, n_in, n_out, ncols, int(blockIdx.x) * 16,
                                   int(blockIdx.y) * (8 * NTILES), out_scale);
}

template <int TYPE, int NTILES>
__global__ void __launch_bounds__(128, 2)
poly_iq_mma_many_kernel(const WideIqManyArgs args, const WideIqQ81Block* x, int n_in, int ncols,
                        float out_scale) {
    const int bx = int(blockIdx.x);
    const void* wp = args.w[0];
    float* yp = args.y[0];
    int no = args.n_out[0];
    int b0 = args.blk0[0];
    if (args.n_segs > 3 && bx >= args.blk0[3]) {
        wp = args.w[3];
        yp = args.y[3];
        no = args.n_out[3];
        b0 = args.blk0[3];
    } else if (args.n_segs > 2 && bx >= args.blk0[2]) {
        wp = args.w[2];
        yp = args.y[2];
        no = args.n_out[2];
        b0 = args.blk0[2];
    } else if (args.n_segs > 1 && bx >= args.blk0[1]) {
        wp = args.w[1];
        yp = args.y[1];
        no = args.n_out[1];
        b0 = args.blk0[1];
    }
    poly_iq_mma_body<TYPE, NTILES>(static_cast<const uint8_t*>(wp), x, yp, n_in, no, ncols, (bx - b0) * 16,
                                   int(blockIdx.y) * (8 * NTILES), out_scale);
}

struct DevCapsIq {
    int sms = 0;
    int cap = 0;  // 0 unsupported, 1 SM80+ supported
};

std::mutex& caps_iq_mutex() {
    static std::mutex m;
    return m;
}

template <int TYPE>
bool probe_type_kernels() noexcept {
    cudaFuncAttributes fa[8]{};
    const bool ok =
        cudaFuncGetAttributes(&fa[0], poly_iq_mma_kernel<TYPE, 1>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa[1], poly_iq_mma_kernel<TYPE, 2>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa[2], poly_iq_mma_kernel<TYPE, 4>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa[3], poly_iq_mma_kernel<TYPE, 8>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa[4], poly_iq_mma_many_kernel<TYPE, 1>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa[5], poly_iq_mma_many_kernel<TYPE, 2>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa[6], poly_iq_mma_many_kernel<TYPE, 4>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa[7], poly_iq_mma_many_kernel<TYPE, 8>) == cudaSuccess;
    if (!ok) return false;
    for (int i = 0; i < 8; ++i) {
        if (fa[i].ptxVersion < 80 || fa[i].binaryVersion < 80) return false;
    }
    return true;
}

DevCapsIq query_caps_iq() noexcept {
    static std::atomic<int> state[64];
    static std::atomic<int> sms_cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return {};
    }
    int v = state[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(caps_iq_mutex());
        v = state[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int major = 0, sms = 0;
            const bool ok =
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                major >= 8 && sms > 0 &&
                probe_type_kernels<10>() &&
                probe_type_kernels<11>() &&
                probe_type_kernels<16>() &&
                probe_type_kernels<17>() &&
                probe_type_kernels<18>() &&
                probe_type_kernels<21>() &&
                probe_type_kernels<22>() &&
                probe_type_kernels<23>();
            if (!ok) {
                (void) cudaGetLastError();
                v = -1;
            } else {
                v = 1;
            }
            sms_cache[dev].store(sms, std::memory_order_relaxed);
            state[dev].store(v, std::memory_order_release);
        }
    }
    return DevCapsIq{sms_cache[dev].load(std::memory_order_relaxed), v > 0 ? 1 : 0};
}

void check_launch_iq(const char* what) {
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        throw std::runtime_error(std::string("wide_mmvq_iq ") + what + ": " + cudaGetErrorString(err));
    }
}

bool pick_ntiles_gy(int ncols, unsigned gx, int sms, int& ntiles_out, unsigned& gy_out) noexcept {
    const unsigned gy64 = unsigned((ncols + 63) / 64);
    const unsigned gy32 = unsigned((ncols + 31) / 32);
    const unsigned gy16 = unsigned((ncols + 15) / 16);
    if (ncols <= 8) {
        ntiles_out = 1;
        gy_out = 1u;
        return true;
    }
    if (ncols <= 16) {
        ntiles_out = 2;
        gy_out = 1u;
        return true;
    }
    if (ncols > 32 && gy64 <= 65535u && std::size_t(gx) * gy64 >= std::size_t(sms)) {
        ntiles_out = 8;
        gy_out = gy64;
        return true;
    }
    if (ncols > 16 && gy32 <= 65535u && std::size_t(gx) * gy32 >= std::size_t(sms)) {
        ntiles_out = 4;
        gy_out = gy32;
        return true;
    }
    if (gy16 <= 65535u) {
        ntiles_out = 2;
        gy_out = gy16;
        return true;
    }
    if (gy32 <= 65535u) {
        ntiles_out = 4;
        gy_out = gy32;
        return true;
    }
    if (gy64 <= 65535u) {
        ntiles_out = 8;
        gy_out = gy64;
        return true;
    }
    return false;
}

template <int TYPE>
void launch_iq_single(int ntiles, dim3 grid, cudaStream_t s, const uint8_t* w, const WideIqQ81Block* x,
                      float* y, int n_in, int n_out, int ncols, float out_scale) {
    switch (ntiles) {
        case 1:
            launch_pdl(poly_iq_mma_kernel<TYPE, 1>, grid, dim3(128), 0, s, w, x, y, n_in, n_out, ncols, out_scale);
            check_launch_iq("single<1>");
            return;
        case 2:
            launch_pdl(poly_iq_mma_kernel<TYPE, 2>, grid, dim3(128), 0, s, w, x, y, n_in, n_out, ncols, out_scale);
            check_launch_iq("single<2>");
            return;
        case 4:
            launch_pdl(poly_iq_mma_kernel<TYPE, 4>, grid, dim3(128), 0, s, w, x, y, n_in, n_out, ncols, out_scale);
            check_launch_iq("single<4>");
            return;
        case 8:
            launch_pdl(poly_iq_mma_kernel<TYPE, 8>, grid, dim3(128), 0, s, w, x, y, n_in, n_out, ncols, out_scale);
            check_launch_iq("single<8>");
            return;
        default:
            return;
    }
}

template <int TYPE>
void launch_iq_many(int ntiles, dim3 grid, cudaStream_t s, const WideIqManyArgs& args, const WideIqQ81Block* x,
                    int n_in, int ncols, float out_scale) {
    switch (ntiles) {
        case 1:
            launch_pdl(poly_iq_mma_many_kernel<TYPE, 1>, grid, dim3(128), 0, s, args, x, n_in, ncols, out_scale);
            check_launch_iq("many<1>");
            return;
        case 2:
            launch_pdl(poly_iq_mma_many_kernel<TYPE, 2>, grid, dim3(128), 0, s, args, x, n_in, ncols, out_scale);
            check_launch_iq("many<2>");
            return;
        case 4:
            launch_pdl(poly_iq_mma_many_kernel<TYPE, 4>, grid, dim3(128), 0, s, args, x, n_in, ncols, out_scale);
            check_launch_iq("many<4>");
            return;
        case 8:
            launch_pdl(poly_iq_mma_many_kernel<TYPE, 8>, grid, dim3(128), 0, s, args, x, n_in, ncols, out_scale);
            check_launch_iq("many<8>");
            return;
        default:
            return;
    }
}

}  // namespace

void warm_iq() noexcept {
    (void) query_caps_iq();
}

bool run_iq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
            int n_in, int n_out, int ncols, void* stream, float out_scale) {
    if (!iq_type_supported(ggml_type) || !weights || !x_q8_1 || !y) return false;
    if (ncols < 2 || n_in <= 0 || (n_in % kIqQK) != 0 || n_out <= 0) return false;
    if (static_cast<int64_t>(n_in) * static_cast<int64_t>(ncols) > static_cast<int64_t>(INT_MAX)) return false;
    if ((reinterpret_cast<std::uintptr_t>(weights) & std::uintptr_t(1)) != 0u) return false;
    if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & std::uintptr_t(3)) != 0u) return false;

    const DevCapsIq dc = query_caps_iq();
    if (dc.cap <= 0) return false;

    const unsigned gx = unsigned((n_out + 15) / 16);
    int ntiles = 0;
    unsigned gy = 0u;
    if (gx == 0u || !pick_ntiles_gy(ncols, gx, dc.sms, ntiles, gy)) return false;

    const auto s = static_cast<cudaStream_t>(stream);
    const auto* const w = static_cast<const uint8_t*>(weights);
    const auto* const x = static_cast<const WideIqQ81Block*>(x_q8_1);
    const dim3 grid(gx, gy);

    switch (ggml_type) {
        case 10: launch_iq_single<10>(ntiles, grid, s, w, x, y, n_in, n_out, ncols, out_scale); return true;
        case 11: launch_iq_single<11>(ntiles, grid, s, w, x, y, n_in, n_out, ncols, out_scale); return true;
        case 16: launch_iq_single<16>(ntiles, grid, s, w, x, y, n_in, n_out, ncols, out_scale); return true;
        case 17: launch_iq_single<17>(ntiles, grid, s, w, x, y, n_in, n_out, ncols, out_scale); return true;
        case 18: launch_iq_single<18>(ntiles, grid, s, w, x, y, n_in, n_out, ncols, out_scale); return true;
        case 21: launch_iq_single<21>(ntiles, grid, s, w, x, y, n_in, n_out, ncols, out_scale); return true;
        case 22: launch_iq_single<22>(ntiles, grid, s, w, x, y, n_in, n_out, ncols, out_scale); return true;
        case 23: launch_iq_single<23>(ntiles, grid, s, w, x, y, n_in, n_out, ncols, out_scale); return true;
        default: return false;
    }
}

bool run_many_iq(int ggml_type, const ManySeg* segs, int n_segs, const void* x_q8_1,
                 int n_in, int ncols, void* stream, float out_scale) {
    if (!iq_type_supported(ggml_type) || !segs || n_segs < 1 || n_segs > 4 || !x_q8_1) return false;
    if (ncols < 2 || n_in <= 0 || (n_in % kIqQK) != 0) return false;
    if (static_cast<int64_t>(n_in) * static_cast<int64_t>(ncols) > static_cast<int64_t>(INT_MAX)) return false;
    if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & std::uintptr_t(3)) != 0u) return false;

    const DevCapsIq dc = query_caps_iq();
    if (dc.cap <= 0) return false;

    WideIqManyArgs args{};
    args.n_segs = n_segs;
    args.blk0[0] = 0;
    for (int i = 0; i < n_segs; ++i) {
        if (!segs[i].w || !segs[i].y || segs[i].n_out <= 0) return false;
        if ((reinterpret_cast<std::uintptr_t>(segs[i].w) & std::uintptr_t(1)) != 0u) return false;
        args.w[i] = segs[i].w;
        args.y[i] = segs[i].y;
        args.n_out[i] = segs[i].n_out;
        const int blks = (segs[i].n_out + 15) / 16;
        if (blks <= 0 || args.blk0[i] > INT_MAX - blks) return false;
        args.blk0[i + 1] = args.blk0[i] + blks;
    }
    const unsigned gx = unsigned(args.blk0[n_segs]);
    int ntiles = 0;
    unsigned gy = 0u;
    if (gx == 0u || !pick_ntiles_gy(ncols, gx, dc.sms, ntiles, gy)) return false;

    const auto s = static_cast<cudaStream_t>(stream);
    const auto* const x = static_cast<const WideIqQ81Block*>(x_q8_1);
    const dim3 grid(gx, gy);

    switch (ggml_type) {
        case 10: launch_iq_many<10>(ntiles, grid, s, args, x, n_in, ncols, out_scale); return true;
        case 11: launch_iq_many<11>(ntiles, grid, s, args, x, n_in, ncols, out_scale); return true;
        case 16: launch_iq_many<16>(ntiles, grid, s, args, x, n_in, ncols, out_scale); return true;
        case 17: launch_iq_many<17>(ntiles, grid, s, args, x, n_in, ncols, out_scale); return true;
        case 18: launch_iq_many<18>(ntiles, grid, s, args, x, n_in, ncols, out_scale); return true;
        case 21: launch_iq_many<21>(ntiles, grid, s, args, x, n_in, ncols, out_scale); return true;
        case 22: launch_iq_many<22>(ntiles, grid, s, args, x, n_in, ncols, out_scale); return true;
        case 23: launch_iq_many<23>(ntiles, grid, s, args, x, n_in, ncols, out_scale); return true;
        default: return false;
    }
}

}  // namespace strata::poly::wide_mmvq

#endif  // !HIP
