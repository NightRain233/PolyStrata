// src/poly/qwen4_head2.cu - 2-bit screened MTP draft head CUDA/HIP kernels (q4_head2_*).
#include "qwen4_cu_common.cuh"
#include "qwen4_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::poly {
using namespace qwen4_cu_detail;

// ---- The MTP draft head screened by a 2-bit copy of the output matrix (q4_head2_*) ----
//
// A guess only has to be the head's most likely token: the window checks it.  The copy holds each Q6_K row of the
// output matrix as 2-bit levels (l - 1.5) * s with an FP16 scale s a 32 values, 640 bytes a row of 2,048 where the
// row has 1,680: every row is scored from it, the rows near the best are scored again from the Q6_K rows, and the
// best of those is the guess.  Its probability is the softmax's, with the other rows at their copies' scores.

namespace {

constexpr int kH2In = 2048;              // the rows' width (a lane takes 64 values)
constexpr int kH2RowCodes = kH2In / 4;   // bytes of 2-bit codes a row
constexpr int kH2RowScales = kH2In / 32; // FP16 scales a row
constexpr int kH2BlockRows = 256;        // rows a score block takes (8 warps of 32)
constexpr int kH2Keep = 4;               // candidates a score block keeps
constexpr int kH2Cand = 64;              // rows scored exactly at most
constexpr float kH2Delta = 5.0f;         // a row is scored exactly when its copy's score is within this of the best

// value i (0 .. 255) of a Q6_K block (210 bytes: ql[128], qh[64], scales[16], d)
__device__ __forceinline__ float h2_q6k(const uint8_t* __restrict__ b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    const float d = __half2float(__ushort_as_half(*(const unsigned short*) (b + 208)));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

__device__ __forceinline__ int h2_level(float w, float s) { return min(3, max(0, (int) floorf(w / s + 2.0f))); }

// a thread a 32-value group: the Q6_K group to 2-bit codes and a scale of least squared error among a few, then
// stretched so the copy's dot products keep the row's length
__global__ void q4_head2_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, uint8_t* __restrict__ codes,
                                     unsigned short* __restrict__ scales) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * kH2RowScales) return;
    const int64_t row = i / kH2RowScales;
    const int g = (int) (i % kH2RowScales);
    const uint8_t* blk = head + (size_t) row * (kH2In / 256) * 210 + (size_t) (g >> 3) * 210;
    float w[32];
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) {
        w[l] = h2_q6k(blk, (g & 7) * 32 + l);
        amax = fmaxf(amax, fabsf(w[l]));
    }
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float sc = __half2float(__float2half(amax / 1.5f * (1.0f - 0.1f * (float) t)));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) h2_level(w[l], sc) - 1.5f) * sc - w[l];
            e += r * r;
        }
        if (e < best_e) best_e = e, best_s = sc;
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    uint32_t c0 = 0, c1 = 0;
    for (int l = 0; l < 32; ++l) {
        const int lv = h2_level(w[l], sh);
        const float r = ((float) lv - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
        if (l < 16) c0 |= (uint32_t) lv << (2 * l);
        else c1 |= (uint32_t) lv << (2 * (l - 16));
    }
    uint32_t* out = (uint32_t*) (codes + (size_t) row * kH2RowCodes + (size_t) g * 8);
    out[0] = c0;
    out[1] = c1;
    scales[(size_t) row * kH2RowScales + g] = __half_as_ushort(__float2half(wr > 0.0f ? sh * sqrtf(ww / wr) : sh));
}

// sum over the 16 values of a code word: levels times x
__device__ __forceinline__ float h2_word(uint32_t c, const float* x) {
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) a = fmaf((float) ((c >> (2 * k)) & 3u), x[k], a);
    return a;
}

// 8 warps of 32 rows: a row's copy score by the whole warp, lane j keeping row j's; then each block's best kH2Keep
// and its rows' max and sum of exp(score - max).
// On HIP/RDNA3.5, x[2048] is staged in conflict-free transposed LDS sx[64][33] (8.4 KiB) to drop VGPRs from ~102 to ~38.
__global__ void __launch_bounds__(256) q4_head2_score_kernel(const uint4* __restrict__ codes, const uint32_t* __restrict__ sc2,
                                                             const float* __restrict__ x, int64_t n_rows,
                                                             float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                                                             float2* __restrict__ part_ms) {
    __shared__ float wv[8 * 2];
    __shared__ int wi[8 * 2];
    __shared__ float wm[8], ws[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
#if defined(__HIPCC__)
    __shared__ float sx[64][33];
    for (int i = tid; i < kH2In; i += 256) {
        sx[i & 63][i >> 6] = x[i];
    }
    __syncthreads();
    float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        gs0 += sx[k][lane];
        gs1 += sx[32 + k][lane];
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my = -INFINITY;
    constexpr int U = 2;
    for (int j0 = 0; j0 < 32; j0 += U) {
        if (row0 + j0 >= n_rows) break;
        uint4 c[U];
        uint32_t s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t row = min(row0 + j0 + u, n_rows - 1);
            c[u] = codes[(size_t) row * (kH2RowCodes / 16) + lane];
            s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        }
        float a0[U], a1[U];
#pragma unroll
        for (int u = 0; u < U; ++u) a0[u] = 0.0f, a1[u] = 0.0f;
#pragma unroll 2
        for (int k = 0; k < 16; ++k) {
            const float x0 = sx[k][lane];
            const float x1 = sx[16 + k][lane];
            const float x2 = sx[32 + k][lane];
            const float x3 = sx[48 + k][lane];
            const int sh = 2 * k;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                a0[u] = fmaf((float) ((c[u].x >> sh) & 3u), x0, a0[u]);
                a0[u] = fmaf((float) ((c[u].y >> sh) & 3u), x1, a0[u]);
                a1[u] = fmaf((float) ((c[u].z >> sh) & 3u), x2, a1[u]);
                a1[u] = fmaf((float) ((c[u].w >> sh) & 3u), x3, a1[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float s0 = __half2float(__ushort_as_half((unsigned short) (s[u] & 0xFFFFu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short) (s[u] >> 16)));
            float d = s0 * (a0[u] - 1.5f * gs0) + s1 * (a1[u] - 1.5f * gs1);
            d = warp_sum(d);
            if (lane == j0 + u && row0 + j0 + u < n_rows) my = d;
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
#else
    float xr[64];
#pragma unroll
    for (int k = 0; k < 64; ++k) xr[k] = x[64 * lane + k];
    float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) gs0 += xr[k], gs1 += xr[32 + k];
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my = -INFINITY;
    constexpr int U = 4;   // rows whose loads are out at once
    for (int j0 = 0; j0 < 32; j0 += U) {
        if (row0 + j0 >= n_rows) break;
        uint4 c[U];
        uint32_t s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t row = min(row0 + j0 + u, n_rows - 1);   // (a row past the end: scored, not kept)
            c[u] = codes[(size_t) row * (kH2RowCodes / 16) + lane];
            s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float s0 = __half2float(__ushort_as_half((unsigned short) (s[u] & 0xFFFFu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short) (s[u] >> 16)));
            const float a0 = h2_word(c[u].x, xr) + h2_word(c[u].y, xr + 16);
            const float a1 = h2_word(c[u].z, xr + 32) + h2_word(c[u].w, xr + 48);
            float d = s0 * (a0 - 1.5f * gs0) + s1 * (a1 - 1.5f * gs1);
            d = warp_sum(d);
            if (lane == j0 + u && row0 + j0 + u < n_rows) my = d;
        }
    }
#endif
    const int64_t mine = row0 + lane;
    const float m = warp_max(my);
    const float e = my > -INFINITY ? __expf(my - m) : 0.0f;
    const float sum = warp_sum(e);
    // the warp's two best (the lower row of a tie)
    float v = my;
    for (int k = 0; k < 2; ++k) {
        float bv = v;
        int bi = v > -INFINITY ? (int) mine : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = q4_xor_lane_f(bv, o);
            const int oi = q4_xor_lane_i(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
        if (bi == (int) mine) v = -INFINITY;
    }
    if (lane == 0) wm[warp] = m, ws[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float M = -INFINITY;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w]);
        float S = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (wm[w] > -INFINITY) S += ws[w] * __expf(wm[w] - M);
        part_ms[blockIdx.x] = make_float2(M, S);
        for (int k = 0; k < kH2Keep; ++k) {
            int b = -1;
            for (int c = 0; c < 16; ++c)
                if (wi[c] != 0x7fffffff && (b < 0 || wv[c] > wv[b] || (wv[c] == wv[b] && wi[c] < wi[b]))) b = c;
            part_val[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wv[b] : -INFINITY;
            part_idx[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wi[b] : -1;
            if (b >= 0) wi[b] = 0x7fffffff;
        }
    }
}

// Batched 2-bit scorer: reads the 152 MiB 2-bit table ONCE for M (2..8) concurrent queries staged in FP16 LDS.
template <int MAX_B>
__global__ void __launch_bounds__(256) q4_head2_score_batch_kernel(const uint4* __restrict__ codes,
                                                                   const uint32_t* __restrict__ sc2,
                                                                   const float* __restrict__ x, int64_t n_rows,
                                                                   int n_batch, int n_parts,
                                                                   float* __restrict__ part_val,
                                                                   int32_t* __restrict__ part_idx,
                                                                   float2* __restrict__ part_ms) {
    __shared__ __half2 sx[MAX_B][32][33];  // 4.2 KiB per query, 0 LDS bank conflicts across 32 lanes
    __shared__ float wv[8 * 2];
    __shared__ int wi[8 * 2];
    __shared__ float wm[8], ws[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    for (int b = 0; b < n_batch; ++b) {
        const float* xb = x + (size_t) b * kH2In;
        for (int i = tid; i < kH2In / 2; i += 256) {
            const int l = i >> 5;   // 0..31
            const int p = i & 31;   // 0..31 (pair of floats within lane l's 64 values)
            const float x0 = fminf(fmaxf(xb[2 * i], -65504.0f), 65504.0f);
            const float x1 = fminf(fmaxf(xb[2 * i + 1], -65504.0f), 65504.0f);
            sx[b][p][l] = __floats2half2_rn(x0, x1);
        }
    }
    __syncthreads();
    float gs0[MAX_B], gs1[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        float g0 = 0.0f, g1 = 0.0f;
        if (b < n_batch) {
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                const float2 f0 = __half22float2(sx[b][p][lane]);
                const float2 f1 = __half22float2(sx[b][16 + p][lane]);
                g0 += f0.x + f0.y;
                g1 += f1.x + f1.y;
            }
        }
        gs0[b] = g0;
        gs1[b] = g1;
    }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) my[b] = -INFINITY;
    for (int j = 0; j < 32; ++j) {
        if (row0 + j >= n_rows) break;
        const int64_t row = row0 + j;
        const uint4 cv = codes[(size_t) row * (kH2RowCodes / 16) + lane];
        const uint32_t sv = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        const float s0 = __half2float(__ushort_as_half((unsigned short) (sv & 0xFFFFu)));
        const float s1 = __half2float(__ushort_as_half((unsigned short) (sv >> 16)));
        float a0[MAX_B], a1[MAX_B];
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) a0[b] = 0.0f, a1[b] = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = 4 * p;
            const float c0e = (float) ((cv.x >> sh) & 3u), c0o = (float) ((cv.x >> (sh + 2)) & 3u);
            const float c1e = (float) ((cv.y >> sh) & 3u), c1o = (float) ((cv.y >> (sh + 2)) & 3u);
            const float c2e = (float) ((cv.z >> sh) & 3u), c2o = (float) ((cv.z >> (sh + 2)) & 3u);
            const float c3e = (float) ((cv.w >> sh) & 3u), c3o = (float) ((cv.w >> (sh + 2)) & 3u);
#pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < n_batch) {
                    const float2 x0 = __half22float2(sx[b][p][lane]);
                    const float2 x1 = __half22float2(sx[b][8 + p][lane]);
                    const float2 x2 = __half22float2(sx[b][16 + p][lane]);
                    const float2 x3 = __half22float2(sx[b][24 + p][lane]);
                    a0[b] = fmaf(c0e, x0.x, fmaf(c0o, x0.y, a0[b]));
                    a0[b] = fmaf(c1e, x1.x, fmaf(c1o, x1.y, a0[b]));
                    a1[b] = fmaf(c2e, x2.x, fmaf(c2o, x2.y, a1[b]));
                    a1[b] = fmaf(c3e, x3.x, fmaf(c3o, x3.y, a1[b]));
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < n_batch) {
                float d = warp_sum(s0 * (a0[b] - 1.5f * gs0[b]) + s1 * (a1[b] - 1.5f * gs1[b]));
                if (lane == j) my[b] = d;
            }
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
    const int64_t mine = row0 + lane;
    for (int b = 0; b < n_batch; ++b) {
        const float mb = my[b];
        const float m = warp_max(mb);
        const float e = mb > -INFINITY ? __expf(mb - m) : 0.0f;
        const float sum = warp_sum(e);
        float v = mb;
        for (int k = 0; k < 2; ++k) {
            float bv = v;
            int bi = v > -INFINITY ? (int) mine : 0x7fffffff;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = q4_xor_lane_f(bv, o);
                const int oi = q4_xor_lane_i(bi, o);
                if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
            }
            if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
            if (bi == (int) mine) v = -INFINITY;
        }
        if (lane == 0) wm[warp] = m, ws[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float M = -INFINITY;
            for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w]);
            float S = 0.0f;
            for (int w = 0; w < 8; ++w)
                if (wm[w] > -INFINITY) S += ws[w] * __expf(wm[w] - M);
            part_ms[(size_t) b * n_parts + blockIdx.x] = make_float2(M, S);
            float* pv = part_val + (size_t) b * n_parts * kH2Keep + (size_t) blockIdx.x * kH2Keep;
            int32_t* pi = part_idx + (size_t) b * n_parts * kH2Keep + (size_t) blockIdx.x * kH2Keep;
            for (int k = 0; k < kH2Keep; ++k) {
                int best = -1;
                for (int c = 0; c < 16; ++c)
                    if (wi[c] != 0x7fffffff &&
                        (best < 0 || wv[c] > wv[best] || (wv[c] == wv[best] && wi[c] < wi[best])))
                        best = c;
                pv[k] = best >= 0 ? wv[best] : -INFINITY;
                pi[k] = best >= 0 ? wi[best] : -1;
                if (best >= 0) wi[best] = 0x7fffffff;
            }
        }
        __syncthreads();
    }
}

// One block of 256 per batch query (blockIdx.x = query index): candidates within kH2Delta of the best copy score
// (at most kH2Cand), scored exactly from the Q6_K rows (a warp a row), the best the guess with its softmax probability.
__global__ void __launch_bounds__(256) q4_head2_final_kernel(const float* __restrict__ part_val_all,
                                                             const int32_t* __restrict__ part_idx_all,
                                                             const float2* __restrict__ part_ms_all, int n_parts,
                                                             const uint8_t* __restrict__ head,
                                                             const float* __restrict__ x_all,
                                                             Likeliest* __restrict__ out_all) {
    const int q = blockIdx.x;
    const float* part_val = part_val_all + (size_t) q * n_parts * kH2Keep;
    const int32_t* part_idx = part_idx_all + (size_t) q * n_parts * kH2Keep;
    const float2* part_ms = part_ms_all + (size_t) q * n_parts;
    const float* x = x_all + (size_t) q * kH2In;
    Likeliest* out = out_all + q;
    __shared__ float xs[kH2In];
    __shared__ float red[8];
    __shared__ float cv[kH2Cand], ev[kH2Cand];
    __shared__ int ci[kH2Cand];
    __shared__ int n_c;
    __shared__ float thr;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < kH2In; k += 256) xs[k] = x[k];
    // the rows' max and sum
    float M = -INFINITY;
    for (int p = tid; p < n_parts; p += 256) M = fmaxf(M, part_ms[p].x);
    M = warp_max(M);
    if (lane == 0) red[warp] = M;
    __syncthreads();
    M = red[0];
    for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
    __syncthreads();
    float S = 0.0f;
    for (int p = tid; p < n_parts; p += 256)
        if (part_ms[p].x > -INFINITY) S += part_ms[p].y * __expf(part_ms[p].x - M);
    S = warp_sum(S);
    if (lane == 0) red[warp] = S;
    __syncthreads();
    S = 0.0f;
    for (int w = 0; w < 8; ++w) S += red[w];
    // candidates: the copy scores within delta of the best, the delta halved until at most kH2Cand are in it
    const int n_all = n_parts * kH2Keep;
    if (tid == 0) thr = M - kH2Delta;
    __syncthreads();
    for (int tries = 0; tries < 12; ++tries) {
        if (tid == 0) n_c = 0;
        __syncthreads();
        int cnt = 0;
        for (int k = tid; k < n_all; k += 256) cnt += part_idx[k] >= 0 && part_val[k] >= thr;
        atomicAdd(&n_c, cnt);
        __syncthreads();
        const bool ok = n_c <= kH2Cand;
        __syncthreads();
        if (ok) break;
        if (tid == 0) thr = M - (M - thr) * 0.5f;
        __syncthreads();
    }
    if (tid == 0) n_c = 0;
    __syncthreads();
    for (int k = tid; k < n_all; k += 256)
        if (part_idx[k] >= 0 && part_val[k] >= thr) {
            const int at = atomicAdd(&n_c, 1);
            if (at < kH2Cand) ci[at] = part_idx[k], cv[at] = part_val[k];
        }
    __syncthreads();
    const int nc = min(n_c, kH2Cand);
    // exact scores
    for (int c = warp; c < nc; c += 8) {
        const uint8_t* row = head + (size_t) ci[c] * (kH2In / 256) * 210;
        float a = 0.0f;
        for (int i = lane; i < kH2In; i += 32) a = fmaf(h2_q6k(row + (size_t) (i >> 8) * 210, i & 255), xs[i], a);
        a = warp_sum(a);
        if (lane == 0) ev[c] = a;
    }
    __syncthreads();
    if (tid == 0) {
        int b = -1;
        for (int c = 0; c < nc; ++c)
            if (b < 0 || ev[c] > ev[b] || (ev[c] == ev[b] && ci[c] < ci[b])) b = c;
        if (b < 0) {
            out->token = 0;
            out->prob = 0.0f;
        } else {
            const float Mx = fmaxf(M, ev[b]);
            float Z = S * __expf(M - Mx);
            for (int c = 0; c < nc; ++c) Z += __expf(ev[c] - Mx) - __expf(cv[c] - Mx);
            const float top = __expf(ev[b] - Mx);
            out->token = ci[b];
            out->prob = top / fmaxf(Z, top);
        }
    }
}

}  // namespace

size_t q4_head2_bytes(int64_t n_rows) { return (size_t) n_rows * (kH2RowCodes + 2 * kH2RowScales); }

size_t q4_head2_scratch_bytes(int64_t n_rows, int max_rows) {
    const size_t nb = (size_t) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    const size_t mr = (size_t) (max_rows > 0 ? max_rows : 1);
    return mr * (nb * kH2Keep * (sizeof(float) + sizeof(int32_t)) + nb * sizeof(float2)) + 64;
}

void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream) {
    if (n_in != kH2In) throw std::logic_error("q4_head2_pack: rows of 2,048");
    uint8_t* codes = (uint8_t*) copy;
    unsigned short* scales = (unsigned short*) (codes + (size_t) n_rows * kH2RowCodes);  // FP16 bits
    const int64_t n = n_rows * kH2RowScales;
    q4_head2_pack_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cs(stream)>>>((const uint8_t*) head_q6k, n_rows, codes,
                                                                                 scales);
    launched("q4_head2_pack");
}

void q4_head2_pick_batch(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, int n_batch,
                         void* scratch, Likeliest* out, void* stream) {
    if (n_batch <= 0) return;
    const int nb = (int) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    const uint8_t* codes = (const uint8_t*) copy;
    const uint32_t* sc2 = (const uint32_t*) (codes + (size_t) n_rows * kH2RowCodes);
    for (int at = 0; at < n_batch; at += 8) {
        const int m = (n_batch - at) < 8 ? (n_batch - at) : 8;
        float2* part_ms = (float2*) scratch;
        float* part_val = (float*) (part_ms + (size_t) m * nb);
        int32_t* part_idx = (int32_t*) (part_val + (size_t) m * nb * kH2Keep);
        const float* x_at = x + (size_t) at * kH2In;
        if (m == 1) {
            q4_head2_score_kernel<<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows,
                                                              part_val, part_idx, part_ms);
            launched("q4_head2_score");
        } else if (m <= 2) {
            q4_head2_score_batch_kernel<2><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch2");
        } else if (m <= 4) {
            q4_head2_score_batch_kernel<4><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch4");
        } else {
            q4_head2_score_batch_kernel<8><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch8");
        }
        q4_head2_final_kernel<<<m, 256, 0, cs(stream)>>>(part_val, part_idx, part_ms, nb, (const uint8_t*) head_q6k,
                                                         x_at, out + at);
        launched("q4_head2_final");
    }
}

void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   Likeliest* out, void* stream) {
    q4_head2_pick_batch(copy, head_q6k, x, n_rows, 1, scratch, out, stream);
}

}  // namespace strata::poly
