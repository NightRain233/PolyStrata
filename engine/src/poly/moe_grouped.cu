// src/poly/moe_grouped.cu - Poly-owned 2-launch fused MoE grouped kernels (STRATA_POLY_MOE_FUSED=1).
//
// Fuses gate + up + SwiGLU + clamp + Q8_1 quantization into poly_gu_fused_kernel (eliminating the global gate/up
// buffer round-trip and separate swiglu_clamp_q8_rows launch), followed by Mode-8 LDS-staged poly_down_lds_kernel.
// Ported cleanly from upstream Strata (iq_kernels.cu) into engine/src/poly/ with 0-byte diff to upstream core:
//   - Split-bank u32 LDS grid staging + branchless SWAR sign negation (iq2_swar_neg) for IQ2_XXS/XS/S
//   - Staged grid + sign-mask LDS tables for IQ3_XXS/S and staged grid for IQ1_S/M
//   - Full support for IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 at n >= 1 on ALL cards (CUDA & wave32 HIP)
//   - 16-warp (NT=512) specialization for Qwen4 2048x512 on sm_89 and sm_120
//   - 16-lane sub-warp down path when n_items == 16 (n_ff == 512 on IQ*/Q2_K/Q3_K/IQ4_XS): 100% active lanes, 0-ULP
#define STRATA_Q81_FASTMATH_DIV 1
#include "cuda_hw_topo.hpp"
#include "moe_grouped.hpp"
#include "poly_env.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kLdsRb = 64;  // rows per CTA in poly_down_lds_kernel
#if defined(__HIPCC__)
constexpr int kLdsNt = 8;   // up to 8 concurrent tokens share 1 weight pass in 64 KiB WGP LDS on gfx1151
#else
constexpr int kLdsNt = 4;   // entries staged in LDS per chunk (keeps register count low for full SM occupancy)
#endif
constexpr int kMaxGroupSlots = kPolyMoeMaxGroupSlots;

constexpr int VDR_Q4_K = 2;
constexpr int VDR_Q5_K = 2;
constexpr int VDR_Q6_K = 1;
constexpr int VDR_Q8_0 = 2;

std::atomic<int> g_nt512_override{-1};
std::atomic<int> g_force_group_override{-1};
std::atomic<int> g_tiled_override{-1};
std::atomic<int> g_q3_opt_override{-1};
std::atomic<int> g_kquant_nt512_override{-1};

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// PolyMoeGroups is defined in moe_grouped.hpp so router kernels can populate it directly.

// ---- Low-level device helpers (CUDA + wave32 HIP) ----

__device__ __forceinline__ int get_int_b2(const void* x, int i32) {
#if defined(__HIPCC__)
    // RDNA2/3/3.5/4 natively loads 2-byte-aligned 32-bit words in one global_load_b32 instruction.
    int v;
    __builtin_memcpy(&v, static_cast<const uint16_t*>(x) + 2 * i32, sizeof(v));
    return v;
#else
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    int x32 = static_cast<int>(x16[2 * i32 + 0]);
    x32 |= static_cast<int>(x16[2 * i32 + 1]) << 16;
    return x32;
#endif
}

__device__ __forceinline__ int get_int_b4(const void* x, int i32) {
    return static_cast<const int*>(x)[i32];
}

#if defined(__HIPCC__)
typedef uint4 moe_u128a2 __attribute__((aligned(2)));
__device__ __forceinline__ uint4 moe_ld_g128a2(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return *(const __attribute__((address_space(1))) moe_u128a2*) p;
#else
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#endif
}
__device__ __forceinline__ void k_scale_min_hdr(uint4 hdr, int bq8_offset, half2& dm_out, uint16_t aux[2]) {
    __builtin_memcpy(&dm_out, &hdr.x, sizeof(dm_out));
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = jm ? (hdr.y >> 16) : (hdr.y & 0xFFFFu);
    const uint32_t s2 = jm ? (hdr.z >> 16) : (hdr.z & 0xFFFFu);
    const uint32_t s4 = jm ? (hdr.w >> 16) : (hdr.w & 0xFFFFu);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}
#endif

__device__ __forceinline__ float moe_dpp_xor_f(float v, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    int bits = __float_as_int(v);
    int res;
    if (offset == 1) res = __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    else if (offset == 2) res = __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    else if (offset == 4) res = __builtin_amdgcn_update_dpp(bits, bits, 0x164, 0xF, 0xF, false);
    else if (offset == 8) res = __builtin_amdgcn_update_dpp(bits, bits, 0x168, 0xF, 0xF, false);
    else res = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
    return __int_as_float(res);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    // Materialize `v` before the reduction so LLVM does not contract a preceding single-term multiply into v_fmac_f32
    // across the first DPP shuffle (keeps 0-ULP parity across MAX_CN specializations and with native_mmvq_ids).
    asm("" : "+v"(v));
    v += moe_dpp_xor_f(v, 16);
    v += moe_dpp_xor_f(v, 8);
    v += moe_dpp_xor_f(v, 4);
    v += moe_dpp_xor_f(v, 2);
    v += moe_dpp_xor_f(v, 1);
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ int2 get_int_from_table_16(int q4, const int8_t* table) {
#if defined(__HIPCC__)
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(table);
    const uint32_t q_even = static_cast<uint32_t>(q4);
    const uint32_t q_odd = static_cast<uint32_t>(q4) >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2(
        static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1))),
        static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1))));
#else
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(table);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210u | ((static_cast<uint32_t>(q4) & 0x88888888u) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16u * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], static_cast<uint32_t>(q4) >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], static_cast<uint32_t>(q4) >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x6420u)),
                     static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x7531u)));
#endif
}

__device__ __forceinline__ int iq2_swar_neg(uint32_t g, uint32_t nib) {
    // All iq2*_grid / iq3*_grid bytes are strictly >= 1, so (g ^ m) + b negates 1-bit masked bytes with no carry.
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return static_cast<int>((g ^ m) + b);
}

__device__ __forceinline__ int nib_mask(uint32_t n) {
    const uint32_t b = ((n & 0x0Fu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((b << 8) - b);
}

template <int N>
__device__ __forceinline__ void stage_iq2_split(uint32_t* s_buf, const uint64_t* src, int tid, int nthreads) {
    // Split 64-bit codebook entries into grid_lo[0..N-1] and grid_hi[N..2*N-1] for bank-conflict-free LDS.32 lookups.
    const uint2* src2 = reinterpret_cast<const uint2*>(src);
    for (int i = tid; i < N; i += nthreads) {
        const uint2 v = src2[i];
        s_buf[i] = v.x;
        s_buf[N + i] = v.y;
    }
}

__device__ __forceinline__ void stage_iq3xxs_masks(uint32_t* s_buf, int tid, int nthreads) {
    for (int u = tid; u < 128; u += nthreads) {
        const uint32_t s = static_cast<uint32_t>(u) | ((__popc(static_cast<uint32_t>(u)) & 1u) << 7);
        uint32_t ml = 0, mh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= ((s >> i) & 1u) * (0xffu << (8 * i));
            mh |= ((s >> (4 + i)) & 1u) * (0xffu << (8 * i));
        }
        s_buf[256 + u] = ml;
        s_buf[384 + u] = mh;
    }
}

#if !defined(__HIPCC__)
__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}
#endif

__device__ __forceinline__ int q3_k_scale_at(const uint8_t* __restrict__ scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl(const int* __restrict__ v, const int* __restrict__ u,
                                                        const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                        const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl(const int* __restrict__ vl, const int* __restrict__ vh,
                                                        const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                        const uint8_t* __restrict__ m, const half2& dm5,
                                                        const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i + 0], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 0], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// ---- Format geometry + Split (decode-once, apply-to-NTC) traits ----

template <int TY> struct Fmt;
template <> struct Fmt<8>  { static constexpr int qk = 32,  ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0; };
template <> struct Fmt<10> { static constexpr int qk = 256, ipb = 8,                step = 1; };
template <> struct Fmt<11> { static constexpr int qk = 256, ipb = 8,                step = 1; };
template <> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K; };
template <> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K; };
template <> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K; };
template <> struct Fmt<16> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<17> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<18> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<19> { static constexpr int qk = 256, ipb = 8,                step = 1; };
template <> struct Fmt<21> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<22> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<23> { static constexpr int qk = 256, ipb = 8,                step = 4; };
template <> struct Fmt<29> { static constexpr int qk = 256, ipb = 8,                step = 1; };

template <int TY> struct Split;

struct SplitLs2 {
    struct W { int g[8]; int ls0, ls1; float dw; };
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};

template <> struct Split<16> {  // IQ2_XXS: split-bank u32 LDS + SWAR sign negation
    struct W { int g[8]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq2_xxs* bq2 = static_cast<const block_iq2_xxs*>(vbq) + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&q2);
        const uint32_t aux32 = static_cast<uint32_t>(get_int_b2(bq2->qs, iqs + 1));
        W r;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint32_t idx = aux8[k0 / 2];
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            const uint32_t gx = s_grid[idx];
            const uint32_t gy = s_grid[256 + idx];
            r.g[k0 + 0] = iq2_swar_neg(gx, s);
            r.g[k0 + 1] = iq2_swar_neg(gy, s >> 4);
        }
        r.ls = static_cast<int>((aux32 >> 27) | 1u);
        r.dw = __half2float(bq2->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};

template <> struct Split<17> : SplitLs2 {  // IQ2_XS: split-bank u32 LDS + SWAR sign negation
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq2_xs* bq2 = static_cast<const block_iq2_xs*>(vbq) + kbx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(&q2_packed);
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t idx = q2[l0 / 2] & 0x1FFu;
            const uint32_t v = (q2[l0 / 2] >> 9) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            const uint32_t gx = s_grid[idx];
            const uint32_t gy = s_grid[512 + idx];
            r.g[l0 + 0] = iq2_swar_neg(gx, s);
            r.g[l0 + 1] = iq2_swar_neg(gy, s >> 4);
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};

template <> struct Split<22> : SplitLs2 {  // IQ2_S: split-bank u32 LDS + SWAR sign negation
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq2_s* bq2 = static_cast<const block_iq2_s*>(vbq) + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t idx = static_cast<uint32_t>(qs[l0 / 2] | ((qh << (8 - l0)) & 0x300));
            const uint32_t sb = signs_packed_8[l0 / 2];
            const uint32_t gx = s_grid[idx];
            const uint32_t gy = s_grid[1024 + idx];
            r.g[l0 + 0] = iq2_swar_neg(gx, sb);
            r.g[l0 + 1] = iq2_swar_neg(gy, sb >> 4);
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};

template <> struct Split<18> {  // IQ3_XXS: staged grid + staged sign masks
    struct W { int g[8]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq3_xxs* bq3 = static_cast<const block_iq3_xxs*>(vbq) + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
        const uint32_t aux32 = static_cast<uint32_t>(get_int_b2(bq3->qs, QK_K / 16 + iqs / 2));
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t gx = s_grid[q3[l0 + 0]];
            const uint32_t gy = s_grid[q3[l0 + 1]];
            const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
            const uint32_t ml = s_grid[256 + v];
            const uint32_t mh = s_grid[384 + v];
            r.g[l0 + 0] = static_cast<int>((gx ^ ml) + (ml & 0x01010101u));
            r.g[l0 + 1] = static_cast<int>((gy ^ mh) + (mh & 0x01010101u));
        }
        r.ls = static_cast<int>(aux32 >> 28);
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};

template <> struct Split<21> {  // IQ3_S: staged grid + staged sign masks
    struct W { int g[8]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq3_s* bq3 = static_cast<const block_iq3_s*>(vbq) + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t gx = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t gy = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint32_t ml = s_grid[512 + signs_packed_8[l0 / 2]];
            const uint32_t mh = s_grid[768 + signs_packed_8[l0 / 2]];
            r.g[l0 + 0] = static_cast<int>((gx ^ ml) + (ml & 0x01010101u));
            r.g[l0 + 1] = static_cast<int>((gy ^ mh) + (mh & 0x01010101u));
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi *= r.ls;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};

template <> struct Split<19> {  // IQ1_S: staged 2048-word grid (0-ULP match to vec_dot_iq1_s_q8_1)
    struct W { int g[8]; float d1q; float delta; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq1_s* bq1 = static_cast<const block_iq1_s*>(vbq) + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = bq1->qh[iqs];
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid = s_grid[qs[l0 / 2] | (((qh >> (3 * (l0 / 2))) & 0x07) << 8)];
            r.g[l0 + 0] = static_cast<int>((grid >> 0) & 0x0F0F0F0Fu);
            r.g[l0 + 1] = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
        }
        r.d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        r.delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi = STRATA_DP4A(r.g[l0 + 0], u0, sumi);
            sumi = STRATA_DP4A(r.g[l0 + 1], u1, sumi);
        }
        const float2 ds = __half22float2(bq8_1[iqs].ds);
        return r.d1q * (ds.x * sumi + ds.y * r.delta);
    }
};

template <> struct Split<29> {  // IQ1_M: staged 2048-word grid
    struct W { int g[8]; float delta[4]; int sc0, sc1; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq1_m* bq1 = static_cast<const block_iq1_m*>(vbq) + kbx;
        const int qs_packed = get_int_b4(bq1->qs, iqs);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const uint32_t grid = s_grid[qs[l0 / 2] | ((qhl & 0x07) << 8)];
            r.g[l0 + 0] = static_cast<int>((grid >> 0) & 0x0F0F0F0Fu);
            r.g[l0 + 1] = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(bq1->scales);
        iq1m_scale_t scale;
        scale.u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                                          ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        r.dw = __half2float(scale.f16);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = STRATA_DP4A(r.g[l0 + 0], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = STRATA_DP4A(r.g[l0 + 1], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = STRATA_DP4A(u0, 0x01010101, sumy);
            sumy = STRATA_DP4A(u1, 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * sumy;
        }
        const float d = r.dw * __low2float(bq8_1[iqs].ds);
        return d * ((sumi[0] + sumf[0]) * r.sc0 + (sumi[1] + sumf[1]) * r.sc1);
    }
};

template <> struct Split<23> {  // IQ4_XS
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_xs* bq4 = static_cast<const block_iq4_xs*>(vbq) + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        r.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
            sumi = STRATA_DP4A(r.v[j].x, u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(bq8_1[iqs / 4].ds);
#if defined(__HIPCC__)
        return d * sumi;
#else
        return __fmul_rn(d, static_cast<float>(sumi));
#endif
    }
};

template <> struct Split<8> {  // Q8_0
    struct W { int q[VDR_Q8_0]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q8_0* b = static_cast<const block_q8_0*>(vbq) + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) r.q[i] = get_int_b2(b->qs, iqs + i);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) sumi = STRATA_DP4A(r.q[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        const float d8_1 = __low2float(bq8_1->ds);
        return r.d * d8_1 * static_cast<float>(sumi);
    }
};

template <> struct Split<10> {  // Q2_K
    struct W { int q[8]; int s0, s1, m0, m1; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_K* b = static_cast<const block_q2_K*>(vbq) + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) r.q[k] = (get_int_b2(q, k) >> shift) & 0x03030303;
        const uint8_t sc0 = b->scales[2 * iqs + 0], sc1 = b->scales[2 * iqs + 1];
        r.s0 = static_cast<int>(sc0 & 0x0F);
        r.m0 = static_cast<int>(sc0 >> 4);
        r.s1 = static_cast<int>(sc1 & 0x0F);
        r.m1 = static_cast<int>(sc1 >> 4);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = reinterpret_cast<const int*>(bq8_1[iqs].qs);
        int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = STRATA_DP4A(r.q[k], u[k], sumi0);
            sumu0 = STRATA_DP4A(0x01010101, u[k], sumu0);
            sumi1 = STRATA_DP4A(r.q[k + 4], u[k + 4], sumi1);
            sumu1 = STRATA_DP4A(0x01010101, u[k + 4], sumu1);
        }
        const int sumi = sumi0 * r.s0 + sumi1 * r.s1;
        const int sumu = sumu0 * r.m0 + sumu1 * r.m1;
        const float2 dm = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1[iqs].ds);
        return d8 * (dm.x * static_cast<float>(sumi) - dm.y * static_cast<float>(sumu));
    }
};

template <> struct Split<11> {  // Q3_K
    struct W { int w[8]; int s0, s1; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q3_K* b = static_cast<const block_q3_K*>(vbq) + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = (static_cast<uint32_t>(get_int_b2(q, k)) >> shift) & 0x03030303u;
            const uint32_t hm = (static_cast<uint32_t>(get_int_b2(b->hmask, k)) >> iqs) & 0x01010101u;
            r.w[k] = __vsub4(static_cast<int>(ql | (hm << 2)), 0x04040404);
        }
        r.s0 = q3_k_scale_at(b->scales, 2 * iqs + 0);
        r.s1 = q3_k_scale_at(b->scales, 2 * iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = reinterpret_cast<const int*>(bq8_1[iqs].qs);
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = STRATA_DP4A(r.w[k], u[k], sumi0);
            sumi1 = STRATA_DP4A(r.w[k + 4], u[k + 4], sumi1);
        }
        return r.d * __low2float(bq8_1[iqs].ds) * static_cast<float>(sumi0 * r.s0 + sumi1 * r.s1);
    }
};

template <> struct Split<12> {  // Q4_K
    struct W { int v[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q4_K* b = static_cast<const block_q4_K*>(vbq) + kbx;
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const uint8_t* q4 = b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
#if defined(__HIPCC__)
        static_assert(offsetof(block_q4_K, dm) == 0 && offsetof(block_q4_K, scales) == 4 &&
                      offsetof(block_q4_K, qs) == 16 && sizeof(block_q4_K) == 144, "block_q4_K layout");
        const uint4 hdr = moe_ld_g128a2(b);
        r.v[0] = get_int_b2(q4, 0);
        r.v[1] = get_int_b2(q4, 4);
        k_scale_min_hdr(hdr, bq8_offset, r.dm, r.aux);
#else
        r.v[0] = get_int_b2(q4, 0);
        r.v[1] = get_int_b2(q4, 4);
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
#endif
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
        return vec_dot_q4_K_q8_1_impl(r.v, u, sc, m, r.dm, d8);
    }
};

template <> struct Split<13> {  // Q5_K
    struct W { int vl[2]; int vh[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q5_K* b = static_cast<const block_q5_K*>(vbq) + kbx;
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const uint8_t* ql = b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
        const uint8_t* qh = b->qh + 4 * ((iqs / 2) % 4);
#if defined(__HIPCC__)
        static_assert(offsetof(block_q5_K, dm) == 0 && offsetof(block_q5_K, scales) == 4 &&
                      offsetof(block_q5_K, qh) == 16 && offsetof(block_q5_K, qs) == 48 &&
                      sizeof(block_q5_K) == 176, "block_q5_K layout");
        const uint4 hdr = moe_ld_g128a2(b);
        r.vl[0] = get_int_b2(ql, 0);
        r.vl[1] = get_int_b2(ql, 4);
        r.vh[0] = get_int_b2(qh, 0) >> bq8_offset;
        r.vh[1] = get_int_b2(qh, 4) >> bq8_offset;
        k_scale_min_hdr(hdr, bq8_offset, r.dm, r.aux);
#else
        r.vl[0] = get_int_b2(ql, 0);
        r.vl[1] = get_int_b2(ql, 4);
        r.vh[0] = get_int_b2(qh, 0) >> bq8_offset;
        r.vh[1] = get_int_b2(qh, 4) >> bq8_offset;
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
#endif
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
        return vec_dot_q5_K_q8_1_impl(r.vl, r.vh, u, sc, m, r.dm, d8);
    }
};

template <> struct Split<14> {  // Q6_K
    struct W { int vi[QR6_K]; int sc[QR6_K]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q6_K* bq6_K = static_cast<const block_q6_K*>(vbq) + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = get_int_b2(bq6_K->ql, iqs);
        const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = bq6_K->scales + scale_offset;
        W r;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            r.sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
        }
        r.d = __half2float(bq6_K->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
            const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
            sumf += d8 * (STRATA_DP4A(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};

template <int TY, bool Q3_OPT>
struct SplitOpt : Split<TY> {};

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
template <>
struct SplitOpt<18, true> : Split<18> {
    // IQ3_XXS with branchless SWAR sign negation (halves SMEM 2 KiB -> 1 KiB, eliminates 8 sign-mask LDS lookups).
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq3_xxs* bq3 = static_cast<const block_iq3_xxs*>(vbq) + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
        const uint32_t aux32 = static_cast<uint32_t>(get_int_b2(bq3->qs, QK_K / 16 + iqs / 2));
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t gx = s_grid[q3[l0 + 0]];
            const uint32_t gy = s_grid[q3[l0 + 1]];
            const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            r.g[l0 + 0] = iq2_swar_neg(gx, s);
            r.g[l0 + 1] = iq2_swar_neg(gy, s >> 4);
        }
        r.ls = static_cast<int>(aux32 >> 28);
        r.dw = __half2float(bq3->d);
        return r;
    }
};

template <>
struct SplitOpt<21, true> : Split<21> {
    // IQ3_S with branchless SWAR sign negation (halves SMEM 4 KiB -> 2 KiB, eliminates 8 sign-mask LDS lookups).
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq3_s* bq3 = static_cast<const block_iq3_s*>(vbq) + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t gx = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t gy = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint32_t sb = signs_packed_8[l0 / 2];
            r.g[l0 + 0] = iq2_swar_neg(gx, sb);
            r.g[l0 + 1] = iq2_swar_neg(gy, sb >> 4);
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(bq3->d);
        return r;
    }
};

template <>
struct SplitOpt<11, true> : Split<11> {
    // Q3_K 8-lane warp-cooperative hmask/qs load: 6 ld.global.u16 per lane instead of 32 (0-ULP bit-exact).
    // Safe because n_embd and n_ff are multiples of 256 (n_items multiple of 8), and every 8-lane group shares the
    // same row/block and has iqs == (lane & 7).
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q3_K* b = static_cast<const block_q3_K*>(vbq) + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint32_t group_mask = 0xFFu << (threadIdx.x & 24u);
        const uint32_t h_mine = static_cast<uint32_t>(get_int_b2(b->hmask, iqs));
        const uint32_t q0_mine = static_cast<uint32_t>(get_int_b2(b->qs, iqs));
        const uint32_t q1_mine = static_cast<uint32_t>(get_int_b2(b->qs + 32, iqs));
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t hm_w = __shfl_sync(group_mask, h_mine, k, 8);
            const uint32_t q0_w = __shfl_sync(group_mask, q0_mine, k, 8);
            const uint32_t q1_w = __shfl_sync(group_mask, q1_mine, k, 8);
            const uint32_t q_w = (n == 0) ? q0_w : q1_w;
            const uint32_t ql = (q_w >> shift) & 0x03030303u;
            const uint32_t hm = (hm_w >> iqs) & 0x01010101u;
            r.w[k] = __vsub4(static_cast<int>(ql | (hm << 2)), 0x04040404);
        }
        r.s0 = q3_k_scale_at(b->scales, 2 * iqs + 0);
        r.s1 = q3_k_scale_at(b->scales, 2 * iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }
};
#endif

template <int TY, bool Q3_OPT = false>
__host__ __device__ constexpr int grid_words() {
    if constexpr (TY == 18 && Q3_OPT) return 256;
    if constexpr (TY == 21 && Q3_OPT) return 512;
    return (TY == 22 || TY == 19 || TY == 29) ? 2048 :
           (TY == 17 || TY == 21) ? 1024 :
           (TY == 16 || TY == 18) ? 512 : 1;
}

template <int TY, int NT, bool Q3_OPT = false>
__device__ __forceinline__ void stage_grid(uint32_t* sgrid, int tid) {
    if constexpr (TY == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, NT);
    } else if constexpr (TY == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, NT);
    } else if constexpr (TY == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, NT);
    } else if constexpr (TY == 18) {
        for (int i = tid; i < 256; i += NT) sgrid[i] = iq3xxs_grid[i];
        if constexpr (!Q3_OPT) stage_iq3xxs_masks(sgrid, tid, NT);
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
        if constexpr (!Q3_OPT) {
            for (int i = tid; i < 256; i += NT) {
                sgrid[512 + i] = static_cast<uint32_t>(nib_mask(static_cast<uint32_t>(i)));
                sgrid[768 + i] = static_cast<uint32_t>(nib_mask(static_cast<uint32_t>(i) >> 4));
            }
        }
    } else if constexpr (TY == 19 || TY == 29) {
        for (int i = tid; i < 2048; i += NT) sgrid[i] = iq1s_grid_gpu[i];
    }
}

// ---- Kernel 0: GPU expert deduplication into contiguous group slices (n_tok > 1 && rr <= 512) ----

template <int NT>
__global__ void __launch_bounds__(NT)
poly_moe_group_kernel(const int32_t* ids_, int count, int n_used, PolyMoeGroups* out_) {
    pdl_trigger();
    pdl_wait();
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    PolyMoeGroups* __restrict__ out = out_;
    constexpr int NW = NT / 32;
    __shared__ int32_t se[NT];
    __shared__ uint32_t s_mask[NW];
    __shared__ uint16_t s_grp[NT];
    __shared__ uint16_t s_cnt[NT];
    __shared__ uint16_t s_base[NT];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    se[tid] = tid < count ? ids[tid] : -1;
    __syncthreads();

    int prev = 0, lead = tid, is_lead = 0;
    const int32_t e = se[tid];
    if (tid < count) {
        for (int k = 0; k < tid; ++k) {
            if (se[k] == e) {
                if (prev == 0) lead = k;
                ++prev;
            }
        }
        if (prev == 0) {
            is_lead = 1;
            lead = tid;
        }
    }
    const uint32_t wm = __ballot_sync(0xffffffffu, is_lead != 0);
    if (lane == 0) s_mask[warp] = wm;
    __syncthreads();

    int ng = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) ng += __popc(s_mask[w]);
    if (tid == 0) out->n_groups = ng;
    if (is_lead) {
        int g = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) {
                g += __popc(s_mask[w]);
            } else if (w == warp) {
                const uint32_t below = lane == 0 ? 0u : ((1u << lane) - 1u);
                g += __popc(s_mask[w] & below);
            }
        }
        s_grp[tid] = static_cast<uint16_t>(g);
        int cnt = 1;
        for (int k = tid + 1; k < count; ++k) {
            if (se[k] == e) ++cnt;
        }
        out->grp_expert[g] = e;
        s_cnt[g] = static_cast<uint16_t>(cnt);
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t acc = 0;
        for (int g = 0; g < ng; ++g) {
            out->grp_start[g] = acc;
            s_base[g] = acc;
            acc = static_cast<uint16_t>(acc + s_cnt[g]);
        }
        out->grp_start[ng] = acc;
    }
    __syncthreads();

    if (tid < count) {
        const int g = static_cast<int>(s_grp[lead]);
        const int pos = static_cast<int>(s_base[g]) + prev;
        out->ent_slot[pos] = static_cast<uint16_t>(tid);
        out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
template <int WIDTH = 32>
__device__ __forceinline__ uint32_t warp_scan_inc(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < WIDTH; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}

// Parallel SMEM-histogram + 2-bucket hot-first tiled grouping (CUDA-only, STRATA_POLY_CUDA_MOE_TILED=1).
// Splits hot experts (count >= TILE_CN) into ceil(count / TILE_CN) work tiles emitted before cold experts
// (1 <= count < TILE_CN), eliminating serial tid==0 prefix loops and hot-expert CTA stragglers.
// Falls back cleanly in-kernel to O(count) dedup + TILE_CN tile split if any expert ID is outside [0, 512).
template <int TILE_CN>
__global__ void __launch_bounds__(512)
poly_moe_group_par_tiled_kernel(const int32_t* ids_, int count, int n_used, PolyMoeGroups* out_) {
    pdl_trigger();
    pdl_wait();
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    PolyMoeGroups* __restrict__ out = out_;

    __shared__ uint32_t s_cnt[512];
    __shared__ uint16_t s_base[512];
    __shared__ uint16_t s_w_hot_ent[16];
    __shared__ uint16_t s_w_hot_tile[16];
    __shared__ uint16_t s_w_cold_ent[16];
    __shared__ uint16_t s_w_cold_tile[16];
    __shared__ uint32_t s_oob;
    // OOB (>512-expert) fallback scratch (zero aliasing with fast-path SMEM).
    __shared__ int32_t s_e[512];
    __shared__ int32_t s_lead_expert[512];
    __shared__ uint16_t s_grp[512];
    __shared__ uint32_t s_mask[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_cnt[tid] = 0u;
    if (tid == 0) s_oob = 0u;
    __syncthreads();

    int32_t my_e = -1;
    uint32_t my_off = 0u;
    if (tid < count) {
        my_e = ids[tid];
        if (static_cast<uint32_t>(my_e) < 512u) {
            my_off = atomicAdd(&s_cnt[my_e], 1u);
        } else {
            atomicOr(&s_oob, 1u);
        }
    }
    __syncthreads();

    if (s_oob != 0u) {
        s_e[tid] = (tid < count) ? my_e : -1;
        __syncthreads();

        int prev = 0;
        int lead = tid;
        int is_lead = 0;
        if (tid < count) {
            for (int k = 0; k < tid; ++k) {
                if (s_e[k] == my_e) {
                    if (prev == 0) lead = k;
                    ++prev;
                }
            }
            if (prev == 0) {
                is_lead = 1;
                lead = tid;
            }
        }
        const uint32_t wm = __ballot_sync(0xffffffffu, is_lead != 0);
        if (lane == 0) s_mask[warp] = wm;
        __syncthreads();

        int ng = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) ng += __popc(s_mask[w]);

        if (is_lead) {
            int g = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                if (w < warp) {
                    g += __popc(s_mask[w]);
                } else if (w == warp) {
                    const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                    g += __popc(s_mask[w] & below);
                }
            }
            s_grp[tid] = static_cast<uint16_t>(g);
            int cnt = 1;
            for (int k = tid + 1; k < count; ++k) {
                if (s_e[k] == my_e) ++cnt;
            }
            s_cnt[g] = static_cast<uint32_t>(cnt);
            s_lead_expert[g] = my_e;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t tile = 0u;
            uint32_t acc = 0u;
            for (int g = 0; g < ng; ++g) {
                const uint32_t cg = s_cnt[g];
                if (cg < static_cast<uint32_t>(TILE_CN)) continue;
                s_base[g] = static_cast<uint16_t>(acc);
                const uint32_t nt = (cg + static_cast<uint32_t>(TILE_CN - 1)) / static_cast<uint32_t>(TILE_CN);
                for (uint32_t k = 0u; k < nt; ++k) {
                    out->grp_expert[tile] = s_lead_expert[g];
                    out->grp_start[tile] = static_cast<uint16_t>(acc + k * static_cast<uint32_t>(TILE_CN));
                    ++tile;
                }
                acc += cg;
            }
            for (int g = 0; g < ng; ++g) {
                const uint32_t cg = s_cnt[g];
                if (cg == 0u || cg >= static_cast<uint32_t>(TILE_CN)) continue;
                s_base[g] = static_cast<uint16_t>(acc);
                out->grp_expert[tile] = s_lead_expert[g];
                out->grp_start[tile] = static_cast<uint16_t>(acc);
                ++tile;
                acc += cg;
            }
            out->grp_start[tile] = static_cast<uint16_t>(acc);
            out->n_groups = static_cast<int32_t>(tile);
        }
        __syncthreads();

        if (tid < count) {
            const int g = static_cast<int>(s_grp[lead]);
            const int pos = static_cast<int>(s_base[g]) + prev;
            out->ent_slot[pos] = static_cast<uint16_t>(tid);
            out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
        }
        return;
    }

    const uint32_t c = s_cnt[tid];
    const uint32_t nt = (c + static_cast<uint32_t>(TILE_CN - 1)) / static_cast<uint32_t>(TILE_CN);
    const bool is_hot = (c >= static_cast<uint32_t>(TILE_CN));
    const bool is_cold = (c > 0u && c < static_cast<uint32_t>(TILE_CN));

    const uint32_t c_hot = is_hot ? c : 0u;
    const uint32_t nt_hot = is_hot ? nt : 0u;
    const uint32_t c_cold = is_cold ? c : 0u;
    const uint32_t nt_cold = is_cold ? 1u : 0u;

    const uint32_t inc_hot_ent = warp_scan_inc<32>(c_hot, lane);
    const uint32_t inc_hot_tile = warp_scan_inc<32>(nt_hot, lane);
    const uint32_t inc_cold_ent = warp_scan_inc<32>(c_cold, lane);
    const uint32_t inc_cold_tile = warp_scan_inc<32>(nt_cold, lane);

    if (lane == 31) {
        s_w_hot_ent[warp] = static_cast<uint16_t>(inc_hot_ent);
        s_w_hot_tile[warp] = static_cast<uint16_t>(inc_hot_tile);
        s_w_cold_ent[warp] = static_cast<uint16_t>(inc_cold_ent);
        s_w_cold_tile[warp] = static_cast<uint16_t>(inc_cold_tile);
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t w_he = (lane < 16) ? static_cast<uint32_t>(s_w_hot_ent[lane]) : 0u;
        const uint32_t w_ht = (lane < 16) ? static_cast<uint32_t>(s_w_hot_tile[lane]) : 0u;
        const uint32_t w_ce = (lane < 16) ? static_cast<uint32_t>(s_w_cold_ent[lane]) : 0u;
        const uint32_t w_ct = (lane < 16) ? static_cast<uint32_t>(s_w_cold_tile[lane]) : 0u;

        const uint32_t p_he = warp_scan_inc<16>(w_he, lane);
        const uint32_t p_ht = warp_scan_inc<16>(w_ht, lane);
        const uint32_t p_ce = warp_scan_inc<16>(w_ce, lane);
        const uint32_t p_ct = warp_scan_inc<16>(w_ct, lane);

        if (lane < 16) {
            s_w_hot_ent[lane] = static_cast<uint16_t>(p_he);
            s_w_hot_tile[lane] = static_cast<uint16_t>(p_ht);
            s_w_cold_ent[lane] = static_cast<uint16_t>(p_ce);
            s_w_cold_tile[lane] = static_cast<uint16_t>(p_ct);
        }
    }
    __syncthreads();

    const uint32_t tot_hot_ent = static_cast<uint32_t>(s_w_hot_ent[15]);
    const uint32_t tot_hot_tiles = static_cast<uint32_t>(s_w_hot_tile[15]);

    if (is_hot) {
        const uint32_t w_base_ent = (warp > 0) ? static_cast<uint32_t>(s_w_hot_ent[warp - 1]) : 0u;
        const uint32_t w_base_tile = (warp > 0) ? static_cast<uint32_t>(s_w_hot_tile[warp - 1]) : 0u;
        const uint32_t base_ent_hot = w_base_ent + (inc_hot_ent - c_hot);
        const uint32_t base_tile_hot = w_base_tile + (inc_hot_tile - nt_hot);
        s_base[tid] = static_cast<uint16_t>(base_ent_hot);
        for (uint32_t k = 0u; k < nt; ++k) {
            out->grp_expert[base_tile_hot + k] = static_cast<int32_t>(tid);
            out->grp_start[base_tile_hot + k] = static_cast<uint16_t>(base_ent_hot + k * static_cast<uint32_t>(TILE_CN));
        }
    } else if (is_cold) {
        const uint32_t w_base_ent = (warp > 0) ? static_cast<uint32_t>(s_w_cold_ent[warp - 1]) : 0u;
        const uint32_t w_base_tile = (warp > 0) ? static_cast<uint32_t>(s_w_cold_tile[warp - 1]) : 0u;
        const uint32_t base_ent_cold = w_base_ent + (inc_cold_ent - c_cold);
        const uint32_t base_tile_cold = w_base_tile + (inc_cold_tile - nt_cold);
        const uint32_t ent_pos = tot_hot_ent + base_ent_cold;
        s_base[tid] = static_cast<uint16_t>(ent_pos);
        out->grp_expert[tot_hot_tiles + base_tile_cold] = static_cast<int32_t>(tid);
        out->grp_start[tot_hot_tiles + base_tile_cold] = static_cast<uint16_t>(ent_pos);
    }

    if (tid == 511) {
        const uint32_t tot_tiles = tot_hot_tiles + static_cast<uint32_t>(s_w_cold_tile[15]);
        out->grp_start[tot_tiles] = static_cast<uint16_t>(count);
        out->n_groups = static_cast<int32_t>(tot_tiles);
    }
    __syncthreads();

    if (tid < count) {
        const uint32_t pos = static_cast<uint32_t>(s_base[my_e]) + my_off;
        out->ent_slot[pos] = static_cast<uint16_t>(tid);
        out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
    }
}
#endif

// ---- Kernel 1: Fused Gate + Up + SwiGLU + Clamp + Q8_1 ----
// Grid: (n_ff / 32, n_groups_cap).  Each block handles 32 gate rows and 32 up rows -> 1 Q8_1 block per entry.

template <int TG, int NT = 256, int MAX_CN = kLdsNt, bool Q3_OPT = false>
__global__ void __launch_bounds__(NT)
poly_gu_fused_kernel(const void* const* table_, const int32_t* ids_, const PolyMoeGroups* grp_,
                     size_t up_off, size_t gu_row, const block_q8_1* xq_, block_q8_1* hq_,
                     const float* gate_scale_, const float* up_scale_,
                     float limit, int rr, int n_used, int n_embd, int n_ff) {
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
    block_q8_1* __restrict__ hq = hq_;
    const float* STRATA_PDL_RESTRICT gate_scale = gate_scale_;
    const float* STRATA_PDL_RESTRICT up_scale = up_scale_;

    using F = Fmt<TG>;
    constexpr int kWarps = NT / 32;
    constexpr int kPasses = 32 / kWarps;
    __shared__ uint32_t sgrid[grid_words<TG, Q3_OPT>()];
    __shared__ float res[MAX_CN][64];
    extern __shared__ int sx_raw[];

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if constexpr (MAX_CN == 1) {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    } else if (grp != nullptr) {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    } else {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    stage_grid<TG, NT, Q3_OPT>(sgrid, tid);

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    const float s_gate = gate_scale ? gate_scale[expert] : 1.0f;
    const float s_up = up_scale ? up_scale[expert] : 1.0f;
    const int nb = n_embd / F::qk;
    const int n_items = nb * F::ipb;
    const int xb = n_embd / 32;
    const int hb = n_ff / 32;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? size_t(0) : up_off) + static_cast<size_t>(r0 + (i & 31)) * gu_row;
    };

    for (int c0 = e0; c0 < e1; c0 += MAX_CN) {
        const int cn = (MAX_CN == 1) ? 1 : min(MAX_CN, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int tok = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_tok[c0 + j]) : ((c0 + j) / n_used);
            const int* src = reinterpret_cast<const int*>(xq + static_cast<size_t>(tok) * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(3);
#endif
        for (int p = 0; p < kPasses; ++p) {
#if defined(__HIPCC__)
            // Split gate (waves 0..kWarps/2-1) and up (waves kWarps/2..kWarps-1) concurrently across DRAM banks.
            const int half_w = kWarps >> 1;
            const int is_up = warp >= half_w ? 1 : 0;
            const int lw = warp - is_up * half_w;
            const int i0 = is_up * 32 + p * (2 * half_w) + lw;
            const int i1 = i0 + half_w;
#else
            const int i0 = p * (2 * kWarps) + warp;
            const int i1 = i0 + kWarps;
#endif
            const uint8_t* w0 = wrow(i0);
            const uint8_t* w1 = wrow(i1);
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
#if defined(__HIPCC__)
                int k = lane;
                // 2-step K load-ahead for NTC==1 (C=1 / ungrouped): keeps VGPRs compact at C=2 (vgpr<=80 vs 112).
                if constexpr (NTC == 1 && (TG == 8 || TG == 12 || TG == 13 || TG == 14)) {
                    for (; k + 32 < n_items; k += 64) {
                        const int kbx0 = k / F::ipb, iqs0 = F::step * (k % F::ipb);
                        const int k1 = k + 32;
                        const int kbx1 = k1 / F::ipb, iqs1 = F::step * (k1 % F::ipb);
                        const auto rw0a = Split<TG>::load(w0, kbx0, iqs0, sgrid);
                        const auto rw1a = Split<TG>::load(w1, kbx0, iqs0, sgrid);
                        const auto rw0b = Split<TG>::load(w0, kbx1, iqs1, sgrid);
                        const auto rw1b = Split<TG>::load(w1, kbx1, iqs1, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xka = sx + static_cast<size_t>(j) * xb + kbx0 * (F::qk / 32);
                            const block_q8_1* xkb = sx + static_cast<size_t>(j) * xb + kbx1 * (F::qk / 32);
                            s0[j] += Split<TG>::apply(rw0a, xka, iqs0);
                            s1[j] += Split<TG>::apply(rw1a, xka, iqs0);
                            s0[j] += Split<TG>::apply(rw0b, xkb, iqs1);
                            s1[j] += Split<TG>::apply(rw1b, xkb, iqs1);
                        }
                    }
                }
                for (; k < n_items; k += 32) {
                    const int kbx = k / F::ipb;
                    const int iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TG>::load(w0, kbx, iqs, sgrid);
                    const auto rw1 = Split<TG>::load(w1, kbx, iqs, sgrid);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sx + static_cast<size_t>(j) * xb + kbx * (F::qk / 32);
                        s0[j] += Split<TG>::apply(rw0, xk, iqs);
                        s1[j] += Split<TG>::apply(rw1, xk, iqs);
                    }
                }
#else
                if constexpr (Q3_OPT) {
                    // Sequential rw0/rw1 scopes avoid keeping two decoded weight structs live simultaneously,
                    // eliminating local stack spills at NT=512 while preserving identical per-row k accumulation order.
                    using S = SplitOpt<TG, Q3_OPT>;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        {
                            const auto rw0 = S::load(w0, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + static_cast<size_t>(j) * xb + kbx * (F::qk / 32);
                                s0[j] += S::apply(rw0, xk, iqs);
                            }
                        }
                        {
                            const auto rw1 = S::load(w1, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + static_cast<size_t>(j) * xb + kbx * (F::qk / 32);
                                s1[j] += S::apply(rw1, xk, iqs);
                            }
                        }
                    }
                } else {
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        const auto rw0 = Split<TG>::load(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TG>::load(w1, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + static_cast<size_t>(j) * xb + kbx * (F::qk / 32);
                            s0[j] += Split<TG>::apply(rw0, xk, iqs);
                            s1[j] += Split<TG>::apply(rw1, xk, iqs);
                        }
                    }
                }
#endif
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) {
                        res[j][i0] = a;
                        res[j][i1] = b;
                    }
                }
            };
            if constexpr (MAX_CN == 1) {
                pass(std::integral_constant<int, 1>{});
            } else if constexpr (MAX_CN == 2) {
                if (cn == 1) pass(std::integral_constant<int, 1>{});
                else pass(std::integral_constant<int, 2>{});
            } else {
#if defined(__HIPCC__)
                // Avoid 4-way / 8-way template explosion (136+ VGPRs) on RDNA3/3.5: specialize cn==1 for 2-step
                // K load-ahead, and handle cn=2..MAX_CN in a single runtime loop that reads weights ONCE!
                if (cn == 1) {
                    pass(std::integral_constant<int, 1>{});
                } else {
                    float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        s0[j] = 0.0f;
                        s1[j] = 0.0f;
                    }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        const auto rw0 = Split<TG>::load(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TG>::load(w1, kbx, iqs, sgrid);
#pragma unroll 1
                        for (int j = 0; j < cn; ++j) {
                            const block_q8_1* xk = sx + static_cast<size_t>(j) * xb + kbx * (F::qk / 32);
                            s0[j] += Split<TG>::apply(rw0, xk, iqs);
                            s1[j] += Split<TG>::apply(rw1, xk, iqs);
                        }
                    }
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            res[j][i0] = a;
                            res[j][i1] = b;
                        }
                    }
                }
#else
                if constexpr (MAX_CN == 4) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                } else if constexpr (Q3_OPT) {
                    // Eliminate 8-way switch and NT=512 stack spills via non-overlapping rw0/rw1 scopes while keeping
                    // s0/s1 in scalar registers via compile-time constant j.
                    using S = SplitOpt<TG, Q3_OPT>;
                    if (cn == 1) {
                        pass(std::integral_constant<int, 1>{});
                    } else {
                        float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            s0[j] = 0.0f;
                            s1[j] = 0.0f;
                        }
                        for (int k = lane; k < n_items; k += 32) {
                            const int kbx = k / F::ipb;
                            const int iqs = F::step * (k % F::ipb);
                            {
                                const auto rw0 = S::load(w0, kbx, iqs, sgrid);
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j >= cn) break;
                                    const block_q8_1* xk = sx + static_cast<size_t>(j) * xb + kbx * (F::qk / 32);
                                    s0[j] += S::apply(rw0, xk, iqs);
                                }
                            }
                            {
                                const auto rw1 = S::load(w1, kbx, iqs, sgrid);
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j >= cn) break;
                                    const block_q8_1* xk = sx + static_cast<size_t>(j) * xb + kbx * (F::qk / 32);
                                    s1[j] += S::apply(rw1, xk, iqs);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            if (j >= cn) break;
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) {
                                res[j][i0] = a;
                                res[j][i1] = b;
                            }
                        }
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                }
#endif
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif

        __syncthreads();
        if (warp < cn) {
            const float gg = fminf(res[warp][lane] * s_gate, limit);
            const float uu = fminf(fmaxf(res[warp][32 + lane] * s_up, -limit), limit);
            const float xi = gg / (1.0f + expf(-gg)) * uu;
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, moe_dpp_xor_f(amax, o));
                sum += moe_dpp_xor_f(sum, o);
            }
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + static_cast<size_t>(c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
}

// ---- Kernel 2: Mode-8 LDS Down Projection ----
// Grid: (ceil(n_embd / 64), n_groups_cap).  Stages hq (576 B at n_ff=512, n=1) once per CTA.
// Uses 16-lane sub-warps when n_items == 16 (n_ff == 512 on IQ*/Q2_K/Q3_K/IQ4_XS) for 100% active lanes + 0-ULP parity.

template <int TD, int NT = 256, int MAX_CN = kLdsNt, bool Q3_OPT = false>
__global__ void __launch_bounds__(NT)
poly_down_lds_kernel(const void* const* table_, const int32_t* ids_, const PolyMoeGroups* grp_,
                     size_t down_off, size_t d_row, const block_q8_1* hq_, float* out_,
                     int rr, int n_ff, int n_embd) {
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    using F = Fmt<TD>;
    constexpr int kWarps = NT / 32;
    constexpr int kSub16 = NT / 16;
    __shared__ uint32_t sgrid[grid_words<TD, Q3_OPT>()];
    extern __shared__ int sh_raw[];

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if constexpr (MAX_CN == 1) {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    } else if (grp != nullptr) {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    } else {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    stage_grid<TD, NT, Q3_OPT>(sgrid, tid);

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    const int nb = n_ff / F::qk;
    const int hb = n_ff / 32;
    const int n_items = nb * F::ipb;
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(sh_raw);
    // 16-lane sub-warp when n_items == 16 and n_embd % 32 == 0: 100% lane occupancy and exact 0-ULP match to warp_sum.
    const bool use_sub16 = (n_items == 16) && ((n_embd & 31) == 0);

    for (int c0 = e0; c0 < e1; c0 += MAX_CN) {
        const int cn = (MAX_CN == 1) ? 1 : min(MAX_CN, e1 - c0);
        __syncthreads();
        {
            const int* src = reinterpret_cast<const int*>(hq + static_cast<size_t>(c0) * hb);
            for (int i = tid; i < cn * hb * 9; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();

        if (use_sub16) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(3);
#endif
            const int sub_row = tid >> 4;
            const int t16 = tid & 15;
            const int kbx = t16 / F::ipb;
            const int iqs = F::step * (t16 % F::ipb);
#if defined(__HIPCC__)
            // 2-row load-ahead per 16-lane subwarp with zero accumulator array (reads weights ONCE for cn=1..8!).
            for (int p = 0; p < kLdsRb / (2 * kSub16); ++p) {
                const int r0 = static_cast<int>(blockIdx.x) * kLdsRb + p * (2 * kSub16) + sub_row;
                const int r1 = r0 + kSub16;
                if (r0 >= n_embd) break;
                const bool two = (r1 < n_embd);
                const uint8_t* w0 = blob + down_off + static_cast<size_t>(r0) * d_row;
                const uint8_t* w1 = blob + down_off + static_cast<size_t>(two ? r1 : r0) * d_row;
                const auto rw0 = Split<TD>::load(w0, kbx, iqs, sgrid);
                const auto rw1 = Split<TD>::load(w1, kbx, iqs, sgrid);
                if constexpr (MAX_CN == 1) {
                    const block_q8_1* xk = sh + kbx * (F::qk / 32);
                    float v0 = Split<TD>::apply(rw0, xk, iqs);
                    float v1 = Split<TD>::apply(rw1, xk, iqs);
                    asm("" : "+v"(v0));
                    asm("" : "+v"(v1));
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) {
                        v0 += moe_dpp_xor_f(v0, o);
                        v1 += moe_dpp_xor_f(v1, o);
                    }
                    if (t16 == 0) {
                        out[static_cast<size_t>(c0) * n_embd + r0] = v0;
                        if (two) out[static_cast<size_t>(c0) * n_embd + r1] = v1;
                    }
                } else {
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                        float v0 = Split<TD>::apply(rw0, xk, iqs);
                        float v1 = Split<TD>::apply(rw1, xk, iqs);
                        asm("" : "+v"(v0));
                        asm("" : "+v"(v1));
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) {
                            v0 += moe_dpp_xor_f(v0, o);
                            v1 += moe_dpp_xor_f(v1, o);
                        }
                        if (t16 == 0) {
                            const int dst = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                            out[static_cast<size_t>(dst) * n_embd + r0] = v0;
                            if (two) out[static_cast<size_t>(dst) * n_embd + r1] = v1;
                        }
                    }
                }
            }
#else
            for (int p = 0; p < kLdsRb / kSub16; ++p) {
                const int r = static_cast<int>(blockIdx.x) * kLdsRb + p * kSub16 + sub_row;
                if (r >= n_embd) break;
                const uint8_t* w = blob + down_off + static_cast<size_t>(r) * d_row;
                if constexpr (Q3_OPT) {
                    // Zero-array single runtime loop (no float s[NTC], no 4/8-way switch): eliminates register bloat.
                    using S = SplitOpt<TD, Q3_OPT>;
                    const auto rw = S::load(w, kbx, iqs, sgrid);
                    if constexpr (MAX_CN == 1) {
                        const block_q8_1* xk = sh + kbx * (F::qk / 32);
                        float v = S::apply(rw, xk, iqs);
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) v += moe_dpp_xor_f(v, o);
                        if (t16 == 0) {
                            out[static_cast<size_t>(c0) * n_embd + r] = v;
                        }
                    } else {
#pragma unroll 1
                        for (int j = 0; j < cn; ++j) {
                            const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                            float v = S::apply(rw, xk, iqs);
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) v += moe_dpp_xor_f(v, o);
                            if (t16 == 0) {
                                const int dst = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                                out[static_cast<size_t>(dst) * n_embd + r] = v;
                            }
                        }
                    }
                } else {
                    auto pass16 = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                        const auto rw = Split<TD>::load(w, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                            s[j] = Split<TD>::apply(rw, xk, iqs);
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            float v = s[j];
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) v += moe_dpp_xor_f(v, o);
                            if (t16 == 0) {
                                const int dst = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                                out[static_cast<size_t>(dst) * n_embd + r] = v;
                            }
                        }
                    };
                    if constexpr (MAX_CN == 1) {
                        pass16(std::integral_constant<int, 1>{});
                    } else if constexpr (MAX_CN == 2) {
                        if (cn == 1) pass16(std::integral_constant<int, 1>{});
                        else pass16(std::integral_constant<int, 2>{});
                    } else if constexpr (MAX_CN == 4) {
                        switch (cn) {
                            case 1: pass16(std::integral_constant<int, 1>{}); break;
                            case 2: pass16(std::integral_constant<int, 2>{}); break;
                            case 3: pass16(std::integral_constant<int, 3>{}); break;
                            default: pass16(std::integral_constant<int, 4>{}); break;
                        }
                    } else {
                        switch (cn) {
                            case 1: pass16(std::integral_constant<int, 1>{}); break;
                            case 2: pass16(std::integral_constant<int, 2>{}); break;
                            case 3: pass16(std::integral_constant<int, 3>{}); break;
                            case 4: pass16(std::integral_constant<int, 4>{}); break;
                            case 5: pass16(std::integral_constant<int, 5>{}); break;
                            case 6: pass16(std::integral_constant<int, 6>{}); break;
                            case 7: pass16(std::integral_constant<int, 7>{}); break;
                            default: pass16(std::integral_constant<int, 8>{}); break;
                        }
                    }
                }
            }
#endif
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(0);
#endif
            continue;
        }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(3);
#endif
        for (int p = 0; p < kLdsRb / (2 * kWarps); ++p) {
            const int r0 = static_cast<int>(blockIdx.x) * kLdsRb + p * (2 * kWarps) + warp;
            const int r1 = r0 + kWarps;
            if (r0 >= n_embd) break;
            const bool two = r1 < n_embd;
            const uint8_t* w0 = blob + down_off + static_cast<size_t>(r0) * d_row;
            const uint8_t* w1 = blob + down_off + static_cast<size_t>(two ? r1 : r0) * d_row;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if constexpr (Q3_OPT) {
                // Keep non-sub16 path register-compact (no 4/8-way switch, non-overlapping rw0/rw1) so it does not
                // inflate the shared register count of poly_down_lds_kernel's hot use_sub16 path.
                using S = SplitOpt<TD, Q3_OPT>;
                if constexpr (MAX_CN == 1) {
                    float s0 = 0.0f, s1 = 0.0f;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        const block_q8_1* xk = sh + kbx * (F::qk / 32);
                        const auto rw0 = S::load(w0, kbx, iqs, sgrid);
                        s0 += S::apply(rw0, xk, iqs);
                        const auto rw1 = S::load(w1, kbx, iqs, sgrid);
                        s1 += S::apply(rw1, xk, iqs);
                    }
                    const float a = warp_sum(s0);
                    const float b = warp_sum(s1);
                    if (lane == 0) {
                        out[static_cast<size_t>(c0) * n_embd + r0] = a;
                        if (two) out[static_cast<size_t>(c0) * n_embd + r1] = b;
                    }
                } else {
                    float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        s0[j] = 0.0f;
                        s1[j] = 0.0f;
                    }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        {
                            const auto rw0 = S::load(w0, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j >= cn) break;
                                const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                                s0[j] += S::apply(rw0, xk, iqs);
                            }
                        }
                        {
                            const auto rw1 = S::load(w1, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j >= cn) break;
                                const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                                s1[j] += S::apply(rw1, xk, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        if (j >= cn) break;
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            const int dst = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                            out[static_cast<size_t>(dst) * n_embd + r0] = a;
                            if (two) out[static_cast<size_t>(dst) * n_embd + r1] = b;
                        }
                    }
                }
            } else
#endif
            {
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
#if defined(__HIPCC__)
                int k = lane;
                // 2-step K load-ahead only when NTC<=2 and TD has >32 items at n_ff=512 (Q6_K=128, Q8_0=32/64).
                if constexpr (NTC <= 2 && (TD == 8 || TD == 14)) {
                    for (; k + 32 < n_items; k += 64) {
                        const int kbx0 = k / F::ipb, iqs0 = F::step * (k % F::ipb);
                        const int k1 = k + 32;
                        const int kbx1 = k1 / F::ipb, iqs1 = F::step * (k1 % F::ipb);
                        const auto rw0a = Split<TD>::load(w0, kbx0, iqs0, sgrid);
                        const auto rw1a = Split<TD>::load(w1, kbx0, iqs0, sgrid);
                        const auto rw0b = Split<TD>::load(w0, kbx1, iqs1, sgrid);
                        const auto rw1b = Split<TD>::load(w1, kbx1, iqs1, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xka = sh + static_cast<size_t>(j) * hb + kbx0 * (F::qk / 32);
                            const block_q8_1* xkb = sh + static_cast<size_t>(j) * hb + kbx1 * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0a, xka, iqs0);
                            s1[j] += Split<TD>::apply(rw1a, xka, iqs0);
                            s0[j] += Split<TD>::apply(rw0b, xkb, iqs1);
                            s1[j] += Split<TD>::apply(rw1b, xkb, iqs1);
                        }
                    }
                }
                for (; k < n_items; k += 32) {
                    const int kbx = k / F::ipb;
                    const int iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TD>::load(w0, kbx, iqs, sgrid);
                    const auto rw1 = Split<TD>::load(w1, kbx, iqs, sgrid);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                        s0[j] += Split<TD>::apply(rw0, xk, iqs);
                        s1[j] += Split<TD>::apply(rw1, xk, iqs);
                    }
                }
#else
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb;
                    const int iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TD>::load(w0, kbx, iqs, sgrid);
                    const auto rw1 = Split<TD>::load(w1, kbx, iqs, sgrid);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                        s0[j] += Split<TD>::apply(rw0, xk, iqs);
                        s1[j] += Split<TD>::apply(rw1, xk, iqs);
                    }
                }
#endif
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) {
                        const int dst = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                        out[static_cast<size_t>(dst) * n_embd + r0] = a;
                        if (two) out[static_cast<size_t>(dst) * n_embd + r1] = b;
                    }
                }
            };
            if constexpr (MAX_CN == 1) {
                pass(std::integral_constant<int, 1>{});
            } else if constexpr (MAX_CN == 2) {
                if (cn == 1) pass(std::integral_constant<int, 1>{});
                else pass(std::integral_constant<int, 2>{});
            } else {
#if defined(__HIPCC__)
                if (cn == 1) {
                    pass(std::integral_constant<int, 1>{});
                } else {
                    float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        s0[j] = 0.0f;
                        s1[j] = 0.0f;
                    }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        const auto rw0 = Split<TD>::load(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TD>::load(w1, kbx, iqs, sgrid);
#pragma unroll 1
                        for (int j = 0; j < cn; ++j) {
                            const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                        }
                    }
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            const int dst = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                            out[static_cast<size_t>(dst) * n_embd + r0] = a;
                            if (two) out[static_cast<size_t>(dst) * n_embd + r1] = b;
                        }
                    }
                }
#else
                if constexpr (MAX_CN == 4) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                }
#endif
            }
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif
    }
}

bool fmt_ok(int t) noexcept {
    switch (t) {
        case 8: case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29:
            return true;
        default:
            return false;
    }
}

int fmt_qk(int t) noexcept {
    return t == 8 ? 32 : 256;
}

size_t fmt_row_bytes(int t, int n_in) noexcept {
    switch (t) {
        case 8:  return static_cast<size_t>(n_in / 32)  * sizeof(block_q8_0);
        case 10: return static_cast<size_t>(n_in / 256) * sizeof(block_q2_K);
        case 11: return static_cast<size_t>(n_in / 256) * sizeof(block_q3_K);
        case 12: return static_cast<size_t>(n_in / 256) * sizeof(block_q4_K);
        case 13: return static_cast<size_t>(n_in / 256) * sizeof(block_q5_K);
        case 14: return static_cast<size_t>(n_in / 256) * sizeof(block_q6_K);
        case 16: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_xxs);
        case 17: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_xs);
        case 18: return static_cast<size_t>(n_in / 256) * sizeof(block_iq3_xxs);
        case 19: return static_cast<size_t>(n_in / 256) * sizeof(block_iq1_s);
        case 21: return static_cast<size_t>(n_in / 256) * sizeof(block_iq3_s);
        case 22: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_s);
        case 23: return static_cast<size_t>(n_in / 256) * sizeof(block_iq4_xs);
        case 29: return static_cast<size_t>(n_in / 256) * sizeof(block_iq1_m);
        default: return 0;
    }
}

constexpr bool is_moe_kquant_or_q8(int t) noexcept {
    return t == 8 || t == 12 || t == 13 || t == 14;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// Cached per-device SM tier for NT=512 dispatch: 1 = other, 2 = SM89 (mp >= 64), 3 = SM120 (mp >= 64).
int sm_nt512_tier() noexcept {
    static int per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 1;
    if (per_dev[dev] == 0) {
        int major = 0, minor = 0, mp = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            if (mp >= 64 && major == 8 && minor == 9) per_dev[dev] = 2;
            else if (mp >= 64 && major == 12 && minor == 0) per_dev[dev] = 3;
            else per_dev[dev] = 1;
        } else {
            (void) cudaGetLastError();
            per_dev[dev] = 1;
        }
    }
    return per_dev[dev];
}

constexpr bool is_sm89_nt256_fmt(int t) noexcept {
    // Q3 / IQ3 / IQ4_XS + Q2_K/Q4_K/Q5_K formats where NT=256 beats NT=512 on SM89 (Q6_K and Q8_0 prefer NT=512).
    return t == 10 || t == 11 || t == 12 || t == 13 || t == 18 || t == 21 || t == 23;
}
#endif

bool use_nt512_now(int n_embd, int n_ff) noexcept {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) n_embd; (void) n_ff;
    return false;
#else
    const int ov = g_nt512_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    if (n_embd != 2048 || n_ff != 512) return false;
    return sm_nt512_tier() >= 2;
#endif
}

template <int NT, int MAX_CN = kLdsNt>
void launch_gu(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
               const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
               size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
               const float* gate_scale, const float* up_scale,
               float limit, int rr, int n_used, int n_embd, int n_ff) {
#define POLY_GU_CASE(T)                                                                                               \
    case T:                                                                                                           \
        launch_pdl(poly_gu_fused_kernel<T, NT, MAX_CN>, grid, dim3(NT), sh, s, table, ids, grp, up_off, gu_row, xq,   \
                   hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);                                        \
        break;
    switch (gu_type) {
        POLY_GU_CASE(8)  POLY_GU_CASE(10) POLY_GU_CASE(11) POLY_GU_CASE(12) POLY_GU_CASE(13) POLY_GU_CASE(14)
        POLY_GU_CASE(16) POLY_GU_CASE(17) POLY_GU_CASE(18) POLY_GU_CASE(19) POLY_GU_CASE(21) POLY_GU_CASE(22)
        POLY_GU_CASE(23) POLY_GU_CASE(29)
        default: break;
    }
#undef POLY_GU_CASE
}

template <int NT, int MAX_CN = kLdsNt>
void launch_down(int d_type, dim3 grid, size_t sh, cudaStream_t s,
                 const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                 size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                 int rr, int n_ff, int n_embd) {
#define POLY_DN_CASE(T)                                                                                               \
    case T:                                                                                                           \
        launch_pdl(poly_down_lds_kernel<T, NT, MAX_CN>, grid, dim3(NT), sh, s, table, ids, grp, down_off, d_row, hq,  \
                   out, rr, n_ff, n_embd);                                                                            \
        break;
    switch (d_type) {
        POLY_DN_CASE(8)  POLY_DN_CASE(10) POLY_DN_CASE(11) POLY_DN_CASE(12) POLY_DN_CASE(13) POLY_DN_CASE(14)
        POLY_DN_CASE(16) POLY_DN_CASE(17) POLY_DN_CASE(18) POLY_DN_CASE(19) POLY_DN_CASE(21) POLY_DN_CASE(22)
        POLY_DN_CASE(23) POLY_DN_CASE(29)
        default: break;
    }
#undef POLY_DN_CASE
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// Q3_OPT dispatchers: instantiate extra specializations ONLY for {11, 18, 21, 23}.
template <int NT, int MAX_CN>
void launch_gu_q3(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
                  const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                  size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                  const float* gate_scale, const float* up_scale,
                  float limit, int rr, int n_used, int n_embd, int n_ff) {
#define POLY_GU_Q3_CASE(T)                                                                                            \
    case T:                                                                                                           \
        launch_pdl(poly_gu_fused_kernel<T, NT, MAX_CN, true>, grid, dim3(NT), sh, s, table, ids, grp, up_off, gu_row, \
                   xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);                                    \
        return;
    switch (gu_type) {
        POLY_GU_Q3_CASE(11) POLY_GU_Q3_CASE(18) POLY_GU_Q3_CASE(21) POLY_GU_Q3_CASE(23)
        default: break;
    }
#undef POLY_GU_Q3_CASE
    launch_gu<NT, MAX_CN>(gu_type, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                          gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
}

template <int NT, int MAX_CN>
void launch_down_q3(int d_type, dim3 grid, size_t sh, cudaStream_t s,
                    const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                    size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                    int rr, int n_ff, int n_embd) {
#define POLY_DN_Q3_CASE(T)                                                                                            \
    case T:                                                                                                           \
        launch_pdl(poly_down_lds_kernel<T, NT, MAX_CN, true>, grid, dim3(NT), sh, s, table, ids, grp, down_off,       \
                   d_row, hq, out, rr, n_ff, n_embd);                                                                 \
        return;
    switch (d_type) {
        POLY_DN_Q3_CASE(11) POLY_DN_Q3_CASE(18) POLY_DN_Q3_CASE(21) POLY_DN_Q3_CASE(23)
        default: break;
    }
#undef POLY_DN_Q3_CASE
    launch_down<NT, MAX_CN>(d_type, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
}
#endif

}  // namespace

bool poly_moe_fused_enabled() noexcept {
    static const bool on =
        strata::poly::env::env_flag_default("STRATA_POLY_MOE_FUSED", true, strata::poly::env::BoolParse::NonZeroFirst);
    return on;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
static const char* cuda_moe_tiled_env_raw() noexcept {
    static const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_MOE_TILED");
    return v;
}
#endif

bool poly_moe_fused_tiled_enabled() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = g_tiled_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = parse_cuda_moe_tiled_env(cuda_moe_tiled_env_raw());
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_moe_tiled;
#else
    return false;
#endif
}

bool poly_moe_fused_kquant_nt512_enabled() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = g_kquant_nt512_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = parse_cuda_moe_kquant_nt512_env(cuda_moe_tiled_env_raw());
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_moe_kquant_nt512;
#else
    return false;
#endif
}

bool poly_moe_fused_q3_opt_enabled() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int ov = g_q3_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on =
        strata::poly::env::env_flag_default("STRATA_POLY_CUDA_MOE_Q3_OPT", false, strata::poly::env::BoolParse::ExactOne);
    return on;
#else
    return false;
#endif
}

bool poly_moe_fused_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept {
    if (!fmt_ok(gu_type) || !fmt_ok(d_type)) return false;
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    // In HIP auto-mode (STRATA_POLY_MOE_FUSED unset), restrict to K-quant/Q8 types verified clean on ROCm
    // (explicit STRATA_POLY_MOE_FUSED=1 still allows all formats).
    static const bool explicit_on =
        strata::poly::env::env_flag_default("STRATA_POLY_MOE_FUSED", false, strata::poly::env::BoolParse::OneFirst);
    auto hip_auto_ok = [](int t) { return t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14; };
    if (!explicit_on && (!hip_auto_ok(gu_type) || !hip_auto_ok(d_type))) return false;
#endif
    if (n_embd <= 0 || n_embd > 4096 || (n_embd % 32) != 0 || (n_embd % fmt_qk(gu_type)) != 0) return false;
    if (n_ff <= 0 || n_ff > 4096 || (n_ff % 32) != 0 || (n_ff % fmt_qk(d_type)) != 0) return false;
    return true;
}

void poly_moe_fused_set_nt512(int mode) noexcept {
    g_nt512_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_fused_set_force_group(int mode) noexcept {
    g_force_group_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_fused_set_tiled(int mode) noexcept {
    g_tiled_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_fused_set_q3_opt(int mode) noexcept {
    g_q3_opt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void poly_moe_fused_set_kquant_nt512(int mode) noexcept {
    g_kquant_nt512_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_group_run(const int32_t* ids, int rr, int n_used, void* grp_buf, void* stream) {
    if (!ids || !grp_buf || rr < 1 || rr > kMaxGroupSlots || n_used < 1) return;
    const cudaStream_t s = cs(stream);
    PolyMoeGroups* gbuf = static_cast<PolyMoeGroups*>(grp_buf);
    if (rr <= 64) {
        launch_pdl(poly_moe_group_kernel<64>, dim3(1), dim3(64), 0, s, ids, rr, n_used, gbuf);
    } else if (rr <= 128) {
        launch_pdl(poly_moe_group_kernel<128>, dim3(1), dim3(128), 0, s, ids, rr, n_used, gbuf);
    } else if (rr <= 256) {
        launch_pdl(poly_moe_group_kernel<256>, dim3(1), dim3(256), 0, s, ids, rr, n_used, gbuf);
    } else {
        launch_pdl(poly_moe_group_kernel<512>, dim3(1), dim3(512), 0, s, ids, rr, n_used, gbuf);
    }
    check_launch("poly_moe_group_kernel");
}

bool poly_moe_fused_run(int gu_type, int d_type, const PolyMoeFusedArgs& a, void* stream) {
    if (!poly_moe_fused_supported(gu_type, d_type, a.n_embd, a.n_ff)) return false;
    if (!a.table || !a.ids || !a.xq || !a.hq || !a.out || a.n_tok < 1 || a.n_used < 1) return false;
    const int rr = a.n_tok * a.n_used;
    if (rr < 1 || rr > 65535) return false;

    const cudaStream_t s = cs(stream);
    const int fg = g_force_group_override.load(std::memory_order_relaxed);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (fg != 0 && !a.grp_ready && a.grp_buf != nullptr && a.grp_bytes >= kPolyMoeGroupBytes &&
        a.n_tok > 32 && rr <= kMaxGroupSlots && poly_moe_hybrid_tc_enabled()) {
        if (detail::poly_moe_hybrid_tc_run(gu_type, d_type, a, stream)) return true;
    }
#endif
    const bool use_grp = (a.grp_buf != nullptr && a.grp_bytes >= sizeof(PolyMoeGroups) && rr <= kMaxGroupSlots) &&
                         (fg == 1 || (fg < 0 && a.n_tok > 1));
    const bool tiled = use_grp && poly_moe_fused_tiled_enabled();
    const bool use_tile8 = tiled && a.n_tok > 16 &&
                           (static_cast<size_t>(std::max(a.n_embd, a.n_ff) / 32) * 8u * sizeof(block_q8_1) <= 32768u);
    const PolyMoeGroups* grp = nullptr;
    if (use_grp) {
        PolyMoeGroups* gbuf = static_cast<PolyMoeGroups*>(a.grp_buf);
        if (!a.grp_ready) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if (tiled) {
                if (use_tile8) {
                    launch_pdl(poly_moe_group_par_tiled_kernel<8>, dim3(1), dim3(512), 0, s, a.ids, rr, a.n_used, gbuf);
                    check_launch("poly_moe_group_par_tiled_kernel<8>");
                } else {
                    launch_pdl(poly_moe_group_par_tiled_kernel<4>, dim3(1), dim3(512), 0, s, a.ids, rr, a.n_used, gbuf);
                    check_launch("poly_moe_group_par_tiled_kernel<4>");
                }
            } else
#endif
            {
                if (rr <= 64) {
                    launch_pdl(poly_moe_group_kernel<64>, dim3(1), dim3(64), 0, s, a.ids, rr, a.n_used, gbuf);
                } else if (rr <= 128) {
                    launch_pdl(poly_moe_group_kernel<128>, dim3(1), dim3(128), 0, s, a.ids, rr, a.n_used, gbuf);
                } else if (rr <= 256) {
                    launch_pdl(poly_moe_group_kernel<256>, dim3(1), dim3(256), 0, s, a.ids, rr, a.n_used, gbuf);
                } else {
                    launch_pdl(poly_moe_group_kernel<512>, dim3(1), dim3(512), 0, s, a.ids, rr, a.n_used, gbuf);
                }
                check_launch("poly_moe_group_kernel");
            }
        }
        grp = gbuf;
    }

    const size_t gu_row = fmt_row_bytes(gu_type, a.n_embd);
    const size_t d_row = fmt_row_bytes(d_type, a.n_ff);
    const size_t up_off = a.up_off ? a.up_off : static_cast<size_t>(a.n_ff) * gu_row;
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) tiled;
    (void) use_tile8;
    // On RDNA3/3.5 HIP, runtime cn loops avoid 8-way switch VGPR bloat so MAX_CN=4 (C=3..4) and MAX_CN=8 (C>=5)
    // read shared expert weights ONCE across concurrent users (up to 4x DRAM savings in multi-user AR / DFlash2).
    const int chunk_nt = !use_grp ? 1 : (a.n_tok <= 2 ? 2 : (a.n_tok <= 4 ? 4 : kLdsNt));
#else
    const int chunk_nt = !use_grp ? 1 : (use_tile8 ? 8 : (a.n_tok <= 4 ? 4 : kLdsNt));
#endif
    const size_t sh_gu = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1);
    const size_t sh_dn = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff / 32) * sizeof(block_q8_1);
    const dim3 grid_gu(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(rr));
    const dim3 grid_dn(static_cast<unsigned>((a.n_embd + kLdsRb - 1) / kLdsRb), static_cast<unsigned>(rr));

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    static_assert(kLdsNt == 4, "CUDA kLdsNt expected 4");
    if (poly_moe_fused_q3_opt_enabled()) {
        const int nt512_ov = g_nt512_override.load(std::memory_order_relaxed);
        const int tier = (nt512_ov < 0 && a.n_embd == 2048 && a.n_ff == 512) ? sm_nt512_tier() : 1;
        const bool kq_shape_ok =
            (nt512_ov < 0) && (a.n_embd == 2048 && a.n_ff == 512) && poly_moe_fused_kquant_nt512_enabled();
        auto want_nt512 = [&](int ty, bool is_gu) -> bool {
            if (nt512_ov >= 0) return nt512_ov == 1;
            if (tier == 3) return true;  // SM120 keeps NT=512 across all n_tok >= 1
            if (tier == 2) {
                // SM89: keep NT=512 for Q6_K/Q8_0/IQ1/IQ2 at all n (including M=1), and for untiled n >= 12 on
                // Q4_K/IQ3_XXS/IQ3_S (e.g. DFlash2 verify); use NT=256 otherwise for Q3/K-quant formats.
                if (!is_sm89_nt256_fmt(ty)) return true;
                if (!tiled && a.n_tok >= 12 && (ty == 12 || ty == 18 || ty == 21)) return true;
                return false;
            }
            if (kq_shape_ok && is_moe_kquant_or_q8(ty)) return is_gu ? (a.n_tok < 48 || use_tile8) : (a.n_tok < 48);
            return false;
        };
        const bool nt512_gu = want_nt512(gu_type, true);
        const bool nt512_dn = want_nt512(d_type, false);
        if (use_tile8) {
            if (nt512_gu) {
                launch_gu_q3<512, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                     static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                     a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
                check_launch("poly_gu_fused_kernel<512,8,q3>");
            } else {
                launch_gu_q3<256, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                     static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                     a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
                check_launch("poly_gu_fused_kernel<256,8,q3>");
            }
            if (nt512_dn && a.n_tok < 48) {
                launch_down_q3<512, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                       static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
                check_launch("poly_down_lds_kernel<512,8,q3>");
            } else {
                launch_down_q3<256, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                       static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
                check_launch("poly_down_lds_kernel<256,8,q3>");
            }
            return true;
        }
        if (nt512_gu) {
            launch_gu_q3<512, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                      static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                      a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<512,q3>");
        } else if (chunk_nt == 1) {
            launch_gu_q3<256, 1>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                 static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                 a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,1,q3>");
        } else {
            launch_gu_q3<256, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                      static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                      a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,4,q3>");
        }
        if (nt512_dn) {
            launch_down_q3<512, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                        static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<512,q3>");
        } else if (chunk_nt == 1) {
            launch_down_q3<256, 1>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                   static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,1,q3>");
        } else {
            launch_down_q3<256, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                        static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,4,q3>");
        }
        return true;
    }
#endif

    const int nt512_ov = g_nt512_override.load(std::memory_order_relaxed);
    const bool base_nt512 = use_nt512_now(a.n_embd, a.n_ff);
    const bool kq_shape_ok =
        (nt512_ov < 0) && (a.n_embd == 2048 && a.n_ff == 512) && poly_moe_fused_kquant_nt512_enabled();
    const bool gu_nt512 = base_nt512 || (kq_shape_ok && is_moe_kquant_or_q8(gu_type) && (a.n_tok < 48 || use_tile8));
    const bool dn_nt512 = base_nt512 || (kq_shape_ok && is_moe_kquant_or_q8(d_type) && a.n_tok < 48);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (use_tile8) {
        if (gu_nt512) {
            launch_gu<512, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<512,8>");
        } else {
            launch_gu<256, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,8>");
        }
        if (dn_nt512 && a.n_tok < 48) {
            launch_down<512, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<512,8>");
        } else {
            launch_down<256, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,8>");
        }
        return true;
    }
#else
    (void) gu_nt512;
    (void) dn_nt512;
#endif
    bool gu_launched = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (gu_nt512) {
        launch_gu<512, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                               static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                               a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<512>");
        gu_launched = true;
    }
#endif
    if (!gu_launched) {
        if (chunk_nt == 1) {
            launch_gu<256, 1>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,1>");
        } else if (chunk_nt == 2) {
            launch_gu<256, 2>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,2>");
        } else if (chunk_nt == 4) {
            launch_gu<256, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,4>");
        } else {
            launch_gu<256, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                   static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                   a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,8>");
        }
    }

    bool dn_launched = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (dn_nt512) {
        launch_down<512, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                 static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<512>");
        dn_launched = true;
    }
#endif
    if (!dn_launched) {
        if (chunk_nt == 1) {
            launch_down<256, 1>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,1>");
        } else if (chunk_nt == 2) {
            launch_down<256, 2>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,2>");
        } else if (chunk_nt == 4) {
            launch_down<256, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,4>");
        } else {
            launch_down<256, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                     static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,8>");
        }
    }
    return true;
}

namespace detail {

bool poly_moe_fused_run_cold(int gu_type, int d_type, const PolyMoeFusedArgs& a, int max_cn, int grid_y_cap,
                             void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (!poly_moe_fused_supported(gu_type, d_type, a.n_embd, a.n_ff)) return false;
    if (!a.table || !a.ids || !a.xq || !a.hq || !a.out || !a.grp_buf || a.n_tok < 1 || a.n_used < 1 || grid_y_cap < 1) {
        return false;
    }
    const int rr = a.n_tok * a.n_used;
    const cudaStream_t s = cs(stream);
    const PolyMoeGroups* grp = static_cast<const PolyMoeGroups*>(a.grp_buf);
    const size_t gu_row = fmt_row_bytes(gu_type, a.n_embd);
    const size_t d_row = fmt_row_bytes(d_type, a.n_ff);
    const size_t up_off = a.up_off ? a.up_off : static_cast<size_t>(a.n_ff) * gu_row;

    const bool use_tile8 = (max_cn >= 8) &&
                           (static_cast<size_t>(std::max(a.n_embd, a.n_ff) / 32) * 8u * sizeof(block_q8_1) <= 32768u);
    const int chunk_nt = use_tile8 ? 8 : 4;
    const size_t sh_gu = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1);
    const size_t sh_dn = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff / 32) * sizeof(block_q8_1);
    const dim3 grid_gu(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(grid_y_cap));
    const dim3 grid_dn(static_cast<unsigned>((a.n_embd + kLdsRb - 1) / kLdsRb), static_cast<unsigned>(grid_y_cap));
    const bool nt512 = use_nt512_now(a.n_embd, a.n_ff);

    if (use_tile8) {
        if (nt512) {
            launch_gu<512, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<512,8>(cold)");
        } else {
            launch_gu<256, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,8>(cold)");
        }
        if (nt512 && a.n_tok < 48) {
            launch_down<512, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<512,8>(cold)");
        } else {
            launch_down<256, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,8>(cold)");
        }
    } else if (nt512) {
        launch_gu<512, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                          static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                          a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<512,4>(cold)");
        launch_down<512, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                            static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<512,4>(cold)");
    } else {
        launch_gu<256, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                          static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                          a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<256,4>(cold)");
        launch_down<256, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                            static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<256,4>(cold)");
    }
    return true;
#else
    (void) gu_type; (void) d_type; (void) a; (void) max_cn; (void) grid_y_cap; (void) stream;
    return false;
#endif
}

}  // namespace detail

}  // namespace strata::poly
