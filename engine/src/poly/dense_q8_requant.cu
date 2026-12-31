// src/poly/dense_q8_requant.cu - On-the-fly quantized dense weight -> q8_planes (int8 codes +
// transposed FP16 scales) requantizer for CUDA SM80+ INT8 Tensor Core prefill GEMM.
//
// GGML superblock layouts match ggml/src/ggml-quants.c (MIT) and engine/src/kernels/cuda/dequant_bf16.cu:
//  - Q4_K   (12): 144 B / 256 vals (d f16, dmin f16, scales[12], qs[128])
//  - Q5_K   (13): 176 B / 256 vals (d f16, dmin f16, scales[12], qh[32], qs[128])
//  - Q6_K   (14): 210 B / 256 vals (ql[128], qh[64], scales[16] int8, d f16; 2-byte aligned)
//  - IQ4_XS (23): 136 B / 256 vals (d f16, scales_h u16, scales_l[4], qs[128]; zero-requant exact path)
#include "dense_q8_requant.hpp"
#include "prefill_q8_gemm.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#define STRATA_DENSE_Q8_REQUANT_CUDA 1
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace strata::poly::dense_q8_requant {

bool supported_type(int ggml_type) noexcept {
    return ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 23;
}

size_t row_bytes(int ggml_type, int64_t cols) noexcept {
    if (cols <= 0 || (cols & 255) != 0) return 0;
    const size_t nsb = static_cast<size_t>(cols >> 8);
    switch (ggml_type) {
        case 12: return nsb * 144u;
        case 13: return nsb * 176u;
        case 14: return nsb * 210u;
        case 23: return nsb * 136u;
        default: return 0;
    }
}

#if !defined(STRATA_DENSE_Q8_REQUANT_CUDA)

void dequant_to_q8_planes(int, const void*, int64_t, int64_t, int64_t, int8_t*, uint16_t*, void*) {}
void dequant_to_q8_planes_grp(int, const void*, int64_t, int64_t, int64_t, int, int8_t*, uint16_t*, void*) {}
void preload_cubins_impl() noexcept {}

#else

namespace {

// Exact ggml kvalues_iq4nl: {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
// Register-immediate 64-bit LUT avoids 16-way __constant__ cache serialization on divergent nibble lookups.
constexpr uint64_t kIq4Lo = 0xf6eaddcfbfad9881ull;
constexpr uint64_t kIq4Hi = 0x7159453526190d01ull;

__host__ __device__ __forceinline__ constexpr int8_t iq4_lut(int q) noexcept {
    const uint64_t w = (q & 8) ? kIq4Hi : kIq4Lo;
    return static_cast<int8_t>(static_cast<uint8_t>(w >> ((q & 7) << 3)));
}

static_assert(iq4_lut(0) == -127 && iq4_lut(1) == -104 && iq4_lut(2) == -83 && iq4_lut(3) == -65 &&
                  iq4_lut(4) == -49 && iq4_lut(5) == -35 && iq4_lut(6) == -22 && iq4_lut(7) == -10 &&
                  iq4_lut(8) == 1 && iq4_lut(9) == 13 && iq4_lut(10) == 25 && iq4_lut(11) == 38 &&
                  iq4_lut(12) == 53 && iq4_lut(13) == 69 && iq4_lut(14) == 89 && iq4_lut(15) == 113,
              "kIq4Lo/kIq4Hi must match ggml kvalues_iq4nl");

__device__ __forceinline__ uint16_t ld2(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float h2f_u16(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// 32-bit load: single aligned LDG.E.U32 for 4-byte aligned superblocks (Q4_K 144B, Q5_K 176B, IQ4_XS 136B),
// or 2-byte-safe pair of uint16_t loads for Q6_K (210B, 2-byte aligned) and unaligned pointers.
template <bool ALIGNED4>
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) {
    if constexpr (ALIGNED4) {
        return *reinterpret_cast<const uint32_t*>(p);
    } else {
        const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
    }
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int8_t quant_s8_finite(float v, float id) {
    const float qf = fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(qf));
}

template <int TYPE, bool ALIGNED4>
__device__ __forceinline__ void decode_sub4(const uint8_t* row_blocks, int64_t sb, int sub_g, int sl,
                                            float& v0, float& v1, float& v2, float& v3) {
    const int l0 = sl * 4;
    if constexpr (TYPE == 12) {
        // Q4_K: d dmin scales[12] qs[128]
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 144u;
        const int j64 = sub_g >> 1;
        const int hi = sub_g & 1;
        const uint32_t hdr = ld4<ALIGNED4>(b);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const float dmin = h2f_u16(static_cast<uint16_t>(hdr >> 16));
        int sc = 0, m = 0;
        scale_min_k4(sub_g, b + 4, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        const uint32_t q = ld4<ALIGNED4>(b + 16 + 32 * j64 + l0);
        const int lb0 = static_cast<int>(q & 0xFFu);
        const int lb1 = static_cast<int>((q >> 8) & 0xFFu);
        const int lb2 = static_cast<int>((q >> 16) & 0xFFu);
        const int lb3 = static_cast<int>((q >> 24) & 0xFFu);
        v0 = d1 * static_cast<float>(hi ? (lb0 >> 4) : (lb0 & 0xF)) - m1;
        v1 = d1 * static_cast<float>(hi ? (lb1 >> 4) : (lb1 & 0xF)) - m1;
        v2 = d1 * static_cast<float>(hi ? (lb2 >> 4) : (lb2 & 0xF)) - m1;
        v3 = d1 * static_cast<float>(hi ? (lb3 >> 4) : (lb3 & 0xF)) - m1;
    } else if constexpr (TYPE == 13) {
        // Q5_K: d dmin scales[12] qh[32] qs[128]
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 176u;
        const int j64 = sub_g >> 1;
        const int hi = sub_g & 1;
        const uint32_t hdr = ld4<ALIGNED4>(b);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const float dmin = h2f_u16(static_cast<uint16_t>(hdr >> 16));
        int sc = 0, m = 0;
        scale_min_k4(sub_g, b + 4, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        const uint32_t qh = ld4<ALIGNED4>(b + 16 + l0);
        const uint32_t ql = ld4<ALIGNED4>(b + 48 + 32 * j64 + l0);
        const int ub = sub_g;  // 2 * j64 + hi
        auto dec5 = [&](int shift) -> float {
            const int lb = static_cast<int>((ql >> shift) & 0xFFu);
            const int hb = static_cast<int>((qh >> shift) & 0xFFu);
            const int nib = hi ? (lb >> 4) : (lb & 0xF);
            return d1 * static_cast<float>(nib + (((hb >> ub) & 1) ? 16 : 0)) - m1;
        };
        v0 = dec5(0);
        v1 = dec5(8);
        v2 = dec5(16);
        v3 = dec5(24);
    } else if constexpr (TYPE == 14) {
        // Q6_K: ql[128] qh[64] scales[16] d (210 B: 2-byte aligned, always uses ld4<false>)
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 210u;
        const int n = sub_g >> 2;
        const int qu = sub_g & 3;
        const uint32_t ql = ld4<false>(b + 64 * n + ((qu & 1) ? 32 : 0) + l0);
        const uint32_t qh = ld4<false>(b + 128 + 32 * n + l0);
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f_u16(ld2(b + 208));
        const float ds = d * static_cast<float>(sc[(l0 >> 4) + 2 * qu]);
        const int qh_shift = 2 * qu;
        auto dec6 = [&](int shift) -> float {
            const int lb = static_cast<int>((ql >> shift) & 0xFFu);
            const int hb = static_cast<int>((qh >> shift) & 0xFFu);
            const int q = ((qu >= 2) ? (lb >> 4) : (lb & 0xF)) | (((hb >> qh_shift) & 3) << 4);
            return ds * static_cast<float>(q - 32);
        };
        v0 = dec6(0);
        v1 = dec6(8);
        v2 = dec6(16);
        v3 = dec6(24);
    } else if constexpr (TYPE == 23) {
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 136u;
        const int ib = sub_g;
        const uint32_t hdr = ld4<ALIGNED4>(b);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const uint16_t scales_h = static_cast<uint16_t>(hdr >> 16);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            const uint32_t qs = ld4<ALIGNED4>(b + 8 + 16 * ib + (sl & 3) * 4);
            const bool hi = (sl >= 4);
            const int q0 = hi ? static_cast<int>((qs >> 4) & 0xfu) : static_cast<int>(qs & 0xfu);
            const int q1 = hi ? static_cast<int>((qs >> 12) & 0xfu) : static_cast<int>((qs >> 8) & 0xfu);
            const int q2 = hi ? static_cast<int>((qs >> 20) & 0xfu) : static_cast<int>((qs >> 16) & 0xfu);
            const int q3 = hi ? static_cast<int>((qs >> 28) & 0xfu) : static_cast<int>((qs >> 24) & 0xfu);
            v0 = dl * static_cast<float>(iq4_lut(q0));
            v1 = dl * static_cast<float>(iq4_lut(q1));
            v2 = dl * static_cast<float>(iq4_lut(q2));
            v3 = dl * static_cast<float>(iq4_lut(q3));
        }
    }
    if (!isfinite(v0)) v0 = 0.0f;
    if (!isfinite(v1)) v1 = 0.0f;
    if (!isfinite(v2)) v2 = 0.0f;
    if (!isfinite(v3)) v3 = 0.0f;
}

// 8 lanes = 1 group of 32 values (4 groups/warp, 32 groups per 256-thread block).
// Grid covers `sc_ld * nb` groups so tail rows `[rows, sc_ld)` zero-pad `scales_t_out` in the same launch.
template <int TYPE, bool ALIGNED4>
__global__ void __launch_bounds__(256)
dequant_to_q8_planes_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes_stride, int64_t row0,
                            int64_t rows, int64_t cols, int64_t nb, int nb_shift, int64_t sc_ld,
                            int8_t* __restrict__ codes_out, uint16_t* __restrict__ scales_t_out) {
    const int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    if (g >= sc_ld * nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane >> 3;
    const int sl = lane & 7;
    const int l0 = sl * 4;
    const int64_t r = (nb_shift >= 0) ? (g >> nb_shift) : (g / nb);
    const int64_t gi = (nb_shift >= 0) ? (g & (nb - 1)) : (g - r * nb);
    if (r >= rows) {
        if (sl == 0) scales_t_out[gi * sc_ld + r] = 0u;
        return;
    }

    const uint8_t* row_blocks = blocks + (row0 + r) * row_bytes_stride;
    const int64_t sb = gi >> 3;
    const int sub_g = static_cast<int>(gi & 7);

    if constexpr (TYPE == 23) {
        // IQ4_XS: zero-requant exact path (codebook values already lie in [-127, 113] int8_t).
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 136u;
        const int ib = sub_g;
        const uint32_t hdr = ld4<ALIGNED4>(b);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const uint16_t scales_h = static_cast<uint16_t>(hdr >> 16);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        char4 out_q;
        uint16_t sc_bits;
        if (!isfinite(dl) || dl == 0.0f) {
            out_q = make_char4(0, 0, 0, 0);
            sc_bits = 0u;
        } else {
            const float dl_clamped = fminf(fmaxf(dl, -65504.0f), 65504.0f);
            const __half dh = __float2half_rn(dl_clamped);
            sc_bits = __half_as_ushort(dh);
            const uint32_t qs = ld4<ALIGNED4>(b + 8 + 16 * ib + (sl & 3) * 4);
            const bool hi = (sl >= 4);
            const int q0 = hi ? static_cast<int>((qs >> 4) & 0xfu) : static_cast<int>(qs & 0xfu);
            const int q1 = hi ? static_cast<int>((qs >> 12) & 0xfu) : static_cast<int>((qs >> 8) & 0xfu);
            const int q2 = hi ? static_cast<int>((qs >> 20) & 0xfu) : static_cast<int>((qs >> 16) & 0xfu);
            const int q3 = hi ? static_cast<int>((qs >> 28) & 0xfu) : static_cast<int>((qs >> 24) & 0xfu);
            out_q = make_char4(iq4_lut(q0), iq4_lut(q1), iq4_lut(q2), iq4_lut(q3));
        }
        *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 5) + l0) = out_q;
        if (sl == 0) scales_t_out[gi * sc_ld + r] = sc_bits;
        return;
    }

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    decode_sub4<TYPE, ALIGNED4>(row_blocks, sb, sub_g, sl, v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const unsigned mask = 0xffu << (sub * 8);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));

    const float scale_f = fminf(amax * (1.0f / 127.0f), 65504.0f);
    const __half dh = __float2half_rn(scale_f);
    const float df = __half2float(dh);
    const float id = (df > 0.0f && isfinite(df)) ? (1.0f / df) : 0.0f;

    *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 5) + l0) =
        make_char4(quant_s8_finite(v0, id), quant_s8_finite(v1, id),
                   quant_s8_finite(v2, id), quant_s8_finite(v3, id));
    if (sl == 0) scales_t_out[gi * sc_ld + r] = __half_as_ushort(dh);
}

// 1 warp (32 lanes) = 1 group of GSIZE values (128 -> 4 vals/lane, 256 -> 8 vals/lane; 8 groups/CTA).
// Grid covers `sc_ld * ng` groups so tail rows `[rows, sc_ld)` zero-pad `scales_t_out` in the same launch.
template <int TYPE, int GSIZE, bool ALIGNED4>
__global__ void __launch_bounds__(256)
dequant_to_q8_planes_grp_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes_stride, int64_t row0,
                                int64_t rows, int64_t cols, int64_t ng, int ng_shift, int64_t sc_ld,
                                int8_t* __restrict__ codes_out, uint16_t* __restrict__ scales_t_out) {
    static_assert(GSIZE == 128 || GSIZE == 256, "GSIZE must be 128 or 256");
    const int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= sc_ld * ng) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = (ng_shift >= 0) ? (g >> ng_shift) : (g / ng);
    const int64_t gi = (ng_shift >= 0) ? (g & (ng - 1)) : (g - r * ng);
    if (r >= rows) {
        if (lane == 0) scales_t_out[gi * sc_ld + r] = 0u;
        return;
    }

    const uint8_t* row_blocks = blocks + (row0 + r) * row_bytes_stride;
    const int sub = lane >> 3;
    const int sl = lane & 7;

    if constexpr (GSIZE == 128) {
        const int64_t sb = gi >> 1;
        const int half_idx = static_cast<int>(gi & 1);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        decode_sub4<TYPE, ALIGNED4>(row_blocks, sb, half_idx * 4 + sub, sl, v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale_f = fminf(amax * (1.0f / 127.0f), 65504.0f);
        const __half dh = __float2half_rn(scale_f);
        const float df = __half2float(dh);
        const float id = (df > 0.0f && isfinite(df)) ? (1.0f / df) : 0.0f;
        *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 7) + lane * 4) =
            make_char4(quant_s8_finite(v0, id), quant_s8_finite(v1, id),
                       quant_s8_finite(v2, id), quant_s8_finite(v3, id));
        if (lane == 0) scales_t_out[gi * sc_ld + r] = __half_as_ushort(dh);
    } else {
        const int64_t sb = gi;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        decode_sub4<TYPE, ALIGNED4>(row_blocks, sb, sub, sl, a0, a1, a2, a3);
        decode_sub4<TYPE, ALIGNED4>(row_blocks, sb, 4 + sub, sl, b0, b1, b2, b3);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                           fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale_f = fminf(amax * (1.0f / 127.0f), 65504.0f);
        const __half dh = __float2half_rn(scale_f);
        const float df = __half2float(dh);
        const float id = (df > 0.0f && isfinite(df)) ? (1.0f / df) : 0.0f;
        *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 8) + lane * 4) =
            make_char4(quant_s8_finite(a0, id), quant_s8_finite(a1, id),
                       quant_s8_finite(a2, id), quant_s8_finite(a3, id));
        *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 8) + 128 + lane * 4) =
            make_char4(quant_s8_finite(b0, id), quant_s8_finite(b1, id),
                       quant_s8_finite(b2, id), quant_s8_finite(b3, id));
        if (lane == 0) scales_t_out[gi * sc_ld + r] = __half_as_ushort(dh);
    }
}

template <int GSIZE>
void launch_dequant_grp(int ggml_type, bool aligned4, const uint8_t* bp, int64_t rb, int64_t row0, int64_t rows,
                        int64_t cols, int64_t ng, int ng_shift, int64_t sc_ld, int8_t* codes_out,
                        uint16_t* scales_t_out, cudaStream_t st) {
    const int64_t total_groups = sc_ld * ng;
    const unsigned grid = static_cast<unsigned>((total_groups + 7) / 8);
    switch (ggml_type) {
        case 12:
            if (aligned4) {
                dequant_to_q8_planes_grp_kernel<12, GSIZE, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_grp_kernel<12, GSIZE, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 13:
            if (aligned4) {
                dequant_to_q8_planes_grp_kernel<13, GSIZE, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_grp_kernel<13, GSIZE, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 14:
            dequant_to_q8_planes_grp_kernel<14, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 23:
            if (aligned4) {
                dequant_to_q8_planes_grp_kernel<23, GSIZE, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_grp_kernel<23, GSIZE, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        default:
            throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes_grp: unsupported type");
    }
}

}  // namespace

void dequant_to_q8_planes(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols,
                          int8_t* codes_out, uint16_t* scales_t_out, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (!supported_type(ggml_type) || (cols & 255) != 0 || row0 < 0 || !blocks || !codes_out || !scales_t_out) {
        throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes: invalid type, shape, or pointer");
    }
    if (((reinterpret_cast<uintptr_t>(blocks) & 1u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(codes_out) & 3u) != 0u)) {
        throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes: unaligned buffer");
    }

    const int64_t rb = static_cast<int64_t>(row_bytes(ggml_type, cols));
    const int64_t nb = cols >> 5;
    int nb_shift = -1;
    if ((nb & (nb - 1)) == 0) {
        int s = 0;
        int64_t t = nb;
        while (t > 1) {
            t >>= 1;
            ++s;
        }
        nb_shift = s;
    }
    const int64_t sc_ld = prefill_q8::scale_plane_ld(rows);
    const int64_t total_groups = sc_ld * nb;
    const unsigned grid = static_cast<unsigned>((total_groups + 31) / 32);
    const uint8_t* bp = static_cast<const uint8_t*>(blocks);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned4 = (ggml_type != 14) && ((reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u);

    switch (ggml_type) {
        case 12:
            if (aligned4) {
                dequant_to_q8_planes_kernel<12, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_kernel<12, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 13:
            if (aligned4) {
                dequant_to_q8_planes_kernel<13, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_kernel<13, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 14:
            dequant_to_q8_planes_kernel<14, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 23:
            if (aligned4) {
                dequant_to_q8_planes_kernel<23, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_kernel<23, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        default:
            throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes: unsupported type");
    }

    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string("dense_q8_requant dequant_to_q8_planes: ") + cudaGetErrorString(e));
    }
}

void dequant_to_q8_planes_grp(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols,
                              int gsize, int8_t* codes_out, uint16_t* scales_t_out, void* stream) {
    if (gsize == 32) {
        dequant_to_q8_planes(ggml_type, blocks, row0, rows, cols, codes_out, scales_t_out, stream);
        return;
    }
    if (rows <= 0 || cols <= 0) return;
    if (!supported_type(ggml_type) || (gsize != 128 && gsize != 256) || (cols & 255) != 0 || row0 < 0 ||
        !blocks || !codes_out || !scales_t_out) {
        throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes_grp: invalid type, gsize, shape, or pointer");
    }
    if (((reinterpret_cast<uintptr_t>(blocks) & 1u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(codes_out) & 3u) != 0u)) {
        throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes_grp: unaligned buffer");
    }

    const int64_t rb = static_cast<int64_t>(row_bytes(ggml_type, cols));
    const int64_t ng = (gsize == 128) ? (cols >> 7) : (cols >> 8);
    int ng_shift = -1;
    if ((ng & (ng - 1)) == 0) {
        int s = 0;
        int64_t t = ng;
        while (t > 1) {
            t >>= 1;
            ++s;
        }
        ng_shift = s;
    }
    const int64_t sc_ld = prefill_q8::scale_plane_ld(rows);
    const uint8_t* bp = static_cast<const uint8_t*>(blocks);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned4 = (ggml_type != 14) && ((reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u);

    if (gsize == 128) {
        launch_dequant_grp<128>(ggml_type, aligned4, bp, rb, row0, rows, cols, ng, ng_shift, sc_ld,
                                codes_out, scales_t_out, st);
    } else {
        launch_dequant_grp<256>(ggml_type, aligned4, bp, rb, row0, rows, cols, ng, ng_shift, sc_ld,
                                codes_out, scales_t_out, st);
    }

    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string("dense_q8_requant dequant_to_q8_planes_grp: ") + cudaGetErrorString(e));
    }
}

void preload_cubins_impl() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dequant_to_q8_planes_kernel<12, true>));
}

#endif  // STRATA_DENSE_Q8_REQUANT_CUDA

}  // namespace strata::poly::dense_q8_requant

namespace strata::poly::qwen4_preload_detail {
void preload_dense_q8_requant_cubins() noexcept { dense_q8_requant::preload_cubins_impl(); }
}  // namespace strata::poly::qwen4_preload_detail
