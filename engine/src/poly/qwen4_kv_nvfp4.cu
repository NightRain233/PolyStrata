// src/poly/qwen4_kv_nvfp4.cu - Native unrotated NVFP4-G16 KV cache CUDA/HIP kernels (--kv nvfp4).
#include "qwen4_cu_common.cuh"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::poly {
using namespace qwen4_cu_detail;

// ---- 8. Native Unrotated NVFP4-G16 KV Cache Kernels (--kv nvfp4, SM80+ CUDA) ----

namespace {

__global__ void q4_kv_store_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                         uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                         int n_kv, int head_dim, int64_t pos, const long long* __restrict__ at,
                                         int row_off, int ring, long long prefix_len) {
    const size_t t = (size_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;

    // CTA-uniform guard before warp shuffles so immutable prefix rows are never overwritten.
    const long long base_row = at ? *at : (long long) pos;
    const long long logical = base_row + (long long) row_off + (long long) t;
    if (prefix_len > 0 && logical < prefix_len) return;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(t * (size_t) n_kv + (size_t) h) * (size_t) head_dim + (size_t) tid]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);

    if (tid < head_dim) {
        long long dst_row = prefix_len > 0 ? (logical - prefix_len) : logical;
        if (ring > 0) dst_row %= ring;
        const size_t packed_bytes = (size_t) (head_dim >> 1);
        const size_t head_bytes = packed_bytes + (size_t) (head_dim >> 4);
        uint8_t* dst = (is_v ? v_nvfp4 : k_nvfp4) + ((size_t) dst_row * (size_t) n_kv + (size_t) h) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = (uint8_t) (q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

// Split-K chunked sparse GQA decode kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), block = 256.
template <int G_MAX, bool TWO_SEG = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_nvfp4_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                                 const uint8_t* __restrict__ v_nvfp4, QsaNv4PfxArg pfx,
                                 const int32_t* __restrict__ sel_ids, int sel_cap,
                                 const int32_t* __restrict__ sel_count, float* __restrict__ part_acc,
                                 float* __restrict__ part_m, float* __restrict__ part_l,
                                 int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if constexpr (!TWO_SEG) {
            if (cell >= 0 && ring > 0) cell %= ring;
        }
        scell[tid] = cell;
    }
    __syncthreads();

    for (int c = warp; c < n_here; c += 8) {
        const int cell = scell[c];
        if (cell < 0) {
            if (lane == 0) {
                for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
            }
            continue;
        }
        const size_t row = (size_t) cell;
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8_nvfp4<TWO_SEG>(k_nvfp4, pfx, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here && s0 > -FLT_MAX * 0.5f) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX * 0.5f) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const int cell = scell[c];
            if (cell < 0) continue;
            const float v = load_v1_nvfp4<TWO_SEG>(v_nvfp4, pfx, (size_t) cell, kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

// Single-pass batched sparse GQA fallback kernel over NVFP4-G16 KV: grid = (n_kv, rows), block = 256.
template <int G_MAX, bool G8 = false, bool TWO_SEG = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_nvfp4_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                                 const uint8_t* __restrict__ v_nvfp4, QsaNv4PfxArg pfx,
                                 const int32_t* __restrict__ sel_ids, int sel_cap,
                                 const int32_t* __restrict__ sel_count, float* __restrict__ out,
                                 int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    float qr[8][8];
    if constexpr (G8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if constexpr (!TWO_SEG) {
                if (cell >= 0 && ring > 0) cell %= ring;
            }
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (G8) {
            for (int c = warp; c < n_here; c += 8) {
                const int cell = scell[c];
                if (cell < 0) {
                    if ((lane & 3) == 0) {
                        const int h = ((lane & 4) ? 1 : 0) + ((lane & 8) ? 2 : 0) + ((lane & 16) ? 4 : 0);
                        sp[h][c] = -FLT_MAX;
                    }
                    continue;
                }
                const size_t row = (size_t) cell;
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8_nvfp4<TWO_SEG>(k_nvfp4, pfx, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                const int cell = scell[c];
                if (cell < 0) {
                    if (lane == 0) {
                        for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                    }
                    continue;
                }
                const size_t row = (size_t) cell;
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8_nvfp4<TWO_SEG>(k_nvfp4, pfx, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f && m_new > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here && s0 > -FLT_MAX * 0.5f) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX * 0.5f) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (G8) {
                for (int c = 0; c < n_here; ++c) {
                    const int cell = scell[c];
                    if (cell < 0) continue;
                    const float v = load_v1_nvfp4<TWO_SEG>(v_nvfp4, pfx, (size_t) cell, kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const int cell = scell[c];
                    if (cell < 0) continue;
                    const float v = load_v1_nvfp4<TWO_SEG>(v_nvfp4, pfx, (size_t) cell, kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
__device__ __forceinline__ void q4_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t q4_pack_h2(float lo_k, float hi_k) {
    const __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// SM80+ exact FP16 Tensor Core QSA prompt attention over NVFP4-G16 KV (HD = 256, 1 <= G <= 16).
// Ported from upstream Niko1221/Strata#7983 (KV_MODE == 6): every finite E2M1 * UE4M3 product is exact in IEEE FP16,
// so K and V sub-blocks dequantize straight into shared __half rows (reusing one 16.9 KB kv buffer -> ~35.4 KB total
// smem, fitting 2 blocks/SM on Ampere/Ada/Hopper/Blackwell), with hi+lo FP16 splitting of Q and P (~1e-6 vs FP64).
__global__ void __launch_bounds__(128)
q4_qsa_attend_nvfp4_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                              const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                              int sel_cap, const int32_t* __restrict__ sel_count, float* __restrict__ out,
                              int n_head, int n_kv, float scale_log2, int ring) {
    constexpr int HD = 256;
    constexpr int CH = 32;
    constexpr int THREADS = 128;
    constexpr int QS = HD + 8;
    constexpr int SUBS = HD / kKvNvfp4Group;   // 16
    constexpr int PACKED = HD / 2;             // 128
    constexpr int BYTES = PACKED + SUBS;       // 144

    __shared__ __align__(16) struct {
        __half qh[16][QS];
        __half ql[16][QS];
        __half kv[CH][QS];
        float s[16][CH + 1];
        float qmax[4];
        float alpha[16];
        float lsum[16];
        float mrow[16];
        int row[CH];
    } S;

    const int qi = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int G = n_head / n_kv;
    q += ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) HD;
    out += ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) HD;
    sel_ids += (size_t) qi * (size_t) sel_cap;
    const int n = __ldg(sel_count + qi);

    const int t = (int) threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // Power-of-two Q rescaling + hi/lo FP16 split (exact scaling, lo stays out of FP16 subnormals).
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if (t < CH) {
            int r = -1;
            if (t < nh) {
                int cell = __ldg(sel_ids + c0 + t);
                if (cell >= 0 && ring > 0) cell %= ring;
                r = cell;
            }
            S.row[t] = r;
        }
        __syncthreads();

        // Dequantize K sub-blocks straight into exact __half rows in S.kv.
        for (int i = t; i < CH * SUBS; i += THREADS) {
            const int c = i / SUBS, sb = i % SUBS;
            const int r = S.row[c];
            __half* dst = &S.kv[c][sb * kKvNvfp4Group];
            if (r >= 0) {
                const uint8_t* base = k_nvfp4 + ((size_t) r * (size_t) n_kv + (size_t) kvh) * (size_t) BYTES;
                const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + PACKED + sb));
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
                __half2* dst2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[k] = __floats2half2_rn(v0, v1);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[4 + k] = __floats2half2_rn(v0, v1);
                }
            } else {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Q K^T: warp w owns cells [8*w, 8*w + 8) across all 256 dims (16 k-steps of m16n8k16).
        {
            const int cb = warp * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k0 = 0; k0 < HD; k0 += 16) {
                uint32_t ah[4], al[4], b[2];
                ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig]);
                b[1] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig + 8]);
                q4_mma16816(sc, ah, b);
                q4_mma16816(sc, al, b);
            }
            const int c = cb + 2 * tig;
            const bool v0 = c < nh && S.row[c] >= 0;
            const bool v1 = (c + 1) < nh && S.row[c + 1] >= 0;
            S.s[gid][c]         = v0 ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1]     = v1 ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c]     = v0 ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = v1 ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();

        // Online softmax on S.s (16 rows, 8 threads/row, 4 cells/thread).
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                x[j] = S.s[r][sub * PER + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = (x[j] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }

        // Dequantize V sub-blocks straight into exact __half rows in S.kv (independent of S.s / softmax state).
        for (int i = t; i < CH * SUBS; i += THREADS) {
            const int c = i / SUBS, sb = i % SUBS;
            const int r = S.row[c];
            __half* dst = &S.kv[c][sb * kKvNvfp4Group];
            if (r >= 0) {
                const uint8_t* base = v_nvfp4 + ((size_t) r * (size_t) n_kv + (size_t) kvh) * (size_t) BYTES;
                const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + PACKED + sb));
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
                __half2* dst2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[k] = __floats2half2_rn(v0, v1);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[4 + k] = __floats2half2_rn(v0, v1);
                }
            } else {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // P V: warp w owns output dims [64*w, 64*w + 64), P in [0, 1] scaled by 2^14 for exact hi+lo FP16 MMA.
        {
            constexpr float kPScale = 16384.0f;
            constexpr float kPInv = 1.0f / 16384.0f;
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float p00 = S.s[gid][cA] * kPScale,     p01 = S.s[gid][cA + 1] * kPScale;
                const float p10 = S.s[gid + 8][cA] * kPScale, p11 = S.s[gid + 8][cA + 1] * kPScale;
                const float p02 = S.s[gid][cB] * kPScale,     p03 = S.s[gid][cB + 1] * kPScale;
                const float p12 = S.s[gid + 8][cB] * kPScale, p13 = S.s[gid + 8][cB + 1] * kPScale;
                uint32_t ah[4], al[4];
                ah[0] = q4_pack_h2(p00, p01);
                ah[1] = q4_pack_h2(p10, p11);
                ah[2] = q4_pack_h2(p02, p03);
                ah[3] = q4_pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = q4_pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = q4_pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = q4_pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = q4_pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = warp * 64 + j * 8 + gid;
                    const __half2 h0 = __halves2half2(S.kv[cA][d], S.kv[cA + 1][d]);
                    const __half2 h1 = __halves2half2(S.kv[cB][d], S.kv[cB + 1][d]);
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                    b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    q4_mma16816(tmp[j], ah, b);
                    q4_mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * kPInv);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * kPInv);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * kPInv);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * kPInv);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        if (gid < G)
            *reinterpret_cast<float2*>(out + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(out + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

bool q4_nvfp4_sm80() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
}
#endif

// Split-K dense causal/whole GQA kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), block = 256.
template <int G_MAX, bool TWO_SEG = false>
__global__ void __launch_bounds__(256)
q4_attend_nvfp4_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                             const uint8_t* __restrict__ v_nvfp4, QsaNv4PfxArg pfx, int64_t pos,
                             const long long* __restrict__ at, int rows, bool whole, float* __restrict__ part_acc,
                             float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int keys_per_chunk,
                             int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base_pos = at ? *at : (long long) pos;
    const long long n_valid = whole ? (base_pos + rows) : (base_pos + qi + 1);
    const long long c_start = (long long) chunk * (long long) keys_per_chunk;
    const long long c_end = min(n_valid, c_start + (long long) keys_per_chunk);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (c_start >= c_end) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -INFINITY;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (long long c0 = c_start; c0 < c_end; c0 += kQsaChunk) {
        const int n_here = (int) min((long long) kQsaChunk, c_end - c0);

        for (int c = warp; c < n_here; c += 8) {
            long long cell = c0 + c;
            if constexpr (!TWO_SEG) {
                if (ring > 0) cell %= ring;
            }
            const size_t row = (size_t) cell;
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8_nvfp4<TWO_SEG>(k_nvfp4, pfx, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -INFINITY;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float w0 = (lane < n_here && s0 > -INFINITY) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -INFINITY) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) spt[lane][h] = w0;
            if (lane + 32 < n_here) spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                long long cell = c0 + c;
                if constexpr (!TWO_SEG) {
                    if (ring > 0) cell %= ring;
                }
                const float v = load_v1_nvfp4<TWO_SEG>(v_nvfp4, pfx, (size_t) cell, kvh, n_kv, dim, tid);
                if ((G & 3) == 0) {
                    const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                    for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                        if (g4 * 4 < G) {
                            const float4 w = p4[g4];
                            acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                            acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                            acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                            acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                        }
                    }
                } else {
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < G) {
        part_m[ml_base + (size_t) tid * n_chunks] = s_m[tid];
        part_l[ml_base + (size_t) tid * n_chunks] = s_l[tid];
    }
    if (tid < dim) {
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

__global__ void __launch_bounds__(256)
q4_attend_nvfp4_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                             const float* __restrict__ part_l, float* __restrict__ out, float* __restrict__ ml_out,
                             int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t out_row = (size_t) qi * n_head + h;
    const size_t base = out_row * n_chunks;

    float m_max = -INFINITY;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f && m_max > -INFINITY) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    if (ml_out && d == 0) {
        ml_out[2 * out_row + 0] = m_max;
        ml_out[2 * out_row + 1] = l_sum;
    }
    out[out_row * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched dense causal/whole GQA kernel over NVFP4-G16 KV: grid = (n_kv, rows), block = 256.
template <int G_MAX, bool G8 = false, bool TWO_SEG = false>
__global__ void __launch_bounds__(256)
q4_attend_nvfp4_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                             const uint8_t* __restrict__ v_nvfp4, QsaNv4PfxArg pfx, int64_t pos,
                             const long long* __restrict__ at, int rows, bool whole, float* __restrict__ out,
                             float* __restrict__ ml_out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base_pos = at ? *at : (long long) pos;
    const long long n_valid = whole ? (base_pos + rows) : (base_pos + qi + 1);

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    float qr[8][8];
    if constexpr (G8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (long long c0 = 0; c0 < n_valid; c0 += kQsaChunk) {
        const int n_here = (int) min((long long) kQsaChunk, n_valid - c0);

        if constexpr (G8) {
            for (int c = warp; c < n_here; c += 8) {
                long long cell = c0 + c;
                if constexpr (!TWO_SEG) {
                    if (ring > 0) cell %= ring;
                }
                const size_t row = (size_t) cell;
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8_nvfp4<TWO_SEG>(k_nvfp4, pfx, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                long long cell = c0 + c;
                if constexpr (!TWO_SEG) {
                    if (ring > 0) cell %= ring;
                }
                const size_t row = (size_t) cell;
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8_nvfp4<TWO_SEG>(k_nvfp4, pfx, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -INFINITY;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float w0 = (lane < n_here && s0 > -INFINITY) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -INFINITY) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (G8) {
                for (int c = 0; c < n_here; ++c) {
                    long long cell = c0 + c;
                    if constexpr (!TWO_SEG) {
                        if (ring > 0) cell %= ring;
                    }
                    const float v = load_v1_nvfp4<TWO_SEG>(v_nvfp4, pfx, (size_t) cell, kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    long long cell = c0 + c;
                    if constexpr (!TWO_SEG) {
                        if (ring > 0) cell %= ring;
                    }
                    const float v = load_v1_nvfp4<TWO_SEG>(v_nvfp4, pfx, (size_t) cell, kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (ml_out && tid < G) {
        const size_t out_row = (size_t) qi * n_head + (size_t) kvh * G + tid;
        ml_out[2 * out_row + 0] = s_m[tid];
        ml_out[2 * out_row + 1] = s_l[tid];
    }
    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

bool g_qsa_nvfp4_tc = true;

}  // namespace

void q4_qsa_attend_nvfp4_tc(bool on) { g_qsa_nvfp4_tc = on; }

void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring
#if defined(STRATA_POLY_HAS_KV_COW)
                       , int64_t prefix_len
#endif
                       ) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0)
        throw std::invalid_argument("q4_kv_store_nvfp4: head_dim must be a multiple of 16 up to 1024");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
#if defined(STRATA_POLY_HAS_KV_COW)
    const long long pfx_l = prefix_len > 0 ? (long long) prefix_len : 0LL;
#else
    const long long pfx_l = 0LL;
#endif
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, pos, nullptr,
                                                            row_off, ring, pfx_l);
    launched("q4_kv_store_nvfp4");
}

void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream
#if defined(STRATA_POLY_HAS_KV_COW)
                          , int64_t prefix_len
#endif
                          ) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || !at)
        throw std::invalid_argument("q4_kv_store_nvfp4_at: invalid geometry or null at");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
#if defined(STRATA_POLY_HAS_KV_COW)
    const long long pfx_l = prefix_len > 0 ? (long long) prefix_len : 0LL;
#else
    const long long pfx_l = 0LL;
#endif
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, 0, at,
                                                            row_off, ring, pfx_l);
    launched("q4_kv_store_nvfp4_at");
}

void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream
#if defined(STRATA_POLY_HAS_KV_COW)
                         , const QsaKv2Seg* pfx
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                         , bool sel_sorted
#endif
                         ) {
    if (rows <= 0) return;
    QsaNv4PfxArg pfx_arg{};
    bool has_cow = false;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (pfx && pfx->pfx_len > 0 && pfx->k_nvfp4 && pfx->v_nvfp4) {
        pfx_arg = {pfx->k_nvfp4, pfx->v_nvfp4, pfx->pfx_len};
        has_cow = true;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q4_qsa_v3_enabled() &&
        q4_qsa_attend_v3(q, nullptr, nullptr, Kvq8{}, Kvq8{}, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                         out, part_buf, part_floats, dim, n_head, n_kv, rows, scale, ring, stream,
                         nullptr, nullptr, 0
#if defined(STRATA_POLY_HAS_KV_COW)
                         , has_cow ? pfx : nullptr
#endif
                         , sel_sorted)) {
        return;
    }
#endif
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || n_head % n_kv != 0 ||
        !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_qsa_attend_nvfp4: unsupported head geometry or null NVFP4 pools");

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
    const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && n_chunks > 0 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (has_cow) {
            if (G <= 8)
                q4_qsa_attend_nvfp4_split_kernel<8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_nvfp4_split_kernel<16, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        } else if (G <= 8)
            q4_qsa_attend_nvfp4_split_kernel<8, false><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        else
            q4_qsa_attend_nvfp4_split_kernel<16, false><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        launch_qsa_merge_ungated(part_acc, part_m, part_l, out, n_chunks, dim, n_head, rows, stream);
        launched("q4_qsa_attend_nvfp4_split");
        return;
    }

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (!has_cow && g_qsa_nvfp4_tc && dim == 256 && q4_nvfp4_sm80()) {
        const float scale_log2 = scale * 1.4426950408889634f;
        const dim3 blocks((unsigned) rows, (unsigned) n_kv);
        q4_qsa_attend_nvfp4_tc_kernel<<<blocks, 128, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, n_head, n_kv, scale_log2, ring);
        launched("q4_qsa_attend_nvfp4_tc");
        return;
    }
#endif

    const dim3 blocks(n_kv, rows);
    if (has_cow) {
        if (G == 8 && qsa_g8_enabled())
            q4_qsa_attend_nvfp4_batch_kernel<8, true, true><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
        else if (G <= 8)
            q4_qsa_attend_nvfp4_batch_kernel<8, false, true><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
        else
            q4_qsa_attend_nvfp4_batch_kernel<16, false, true><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    } else if (G == 8 && qsa_g8_enabled())
        q4_qsa_attend_nvfp4_batch_kernel<8, true, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    else if (G <= 8)
        q4_qsa_attend_nvfp4_batch_kernel<8, false, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    else
        q4_qsa_attend_nvfp4_batch_kernel<16, false, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pfx_arg, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    launched("q4_qsa_attend_nvfp4_batch");
}

void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole, const long long* at, int room, int ring, float* ml_out
#if defined(STRATA_POLY_HAS_KV_COW)
                     , const QsaKv2Seg* pfx
#endif
                     ) {
    if (rows <= 0) return;
    QsaNv4PfxArg pfx_arg{};
    bool has_cow = false;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (pfx && pfx->pfx_len > 0 && pfx->k_nvfp4 && pfx->v_nvfp4) {
        pfx_arg = {pfx->k_nvfp4, pfx->v_nvfp4, pfx->pfx_len};
        has_cow = true;
    }
#endif
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || n_head % n_kv != 0 ||
        !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_attend_nvfp4: unsupported head geometry or null NVFP4 pools");
    if (at && room < 1)
        throw std::invalid_argument("q4_attend_nvfp4: device position `at` requires room >= 1");

    const int64_t max_keys = at ? (int64_t) room : (pos + (int64_t) rows);
    int keys_per_chunk = kQsaChunk;
    int n_chunks = 0;
    bool use_split = false;
    if (rows <= 16 && part_buf != nullptr && max_keys > 0) {
        while (keys_per_chunk <= 4096) {
            const int64_t nc = (max_keys + keys_per_chunk - 1) / keys_per_chunk;
            if (nc <= 65535) {
                const size_t need = (size_t) rows * (size_t) n_head * (size_t) nc * (size_t) (dim + 2);
                if (need <= part_floats) {
                    n_chunks = (int) nc;
                    use_split = true;
                    break;
                }
            }
            keys_per_chunk <<= 1;
        }
    }

    if (use_split) {
        const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
        const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (has_cow) {
            if (G <= 8)
                q4_attend_nvfp4_split_kernel<8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, part_acc, part_m, part_l,
                    n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
            else
                q4_attend_nvfp4_split_kernel<16, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, part_acc, part_m, part_l,
                    n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        } else if (G <= 8)
            q4_attend_nvfp4_split_kernel<8, false><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, part_acc, part_m, part_l,
                n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        else
            q4_attend_nvfp4_split_kernel<16, false><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, part_acc, part_m, part_l,
                n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        q4_attend_nvfp4_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, ml_out, n_chunks, dim, n_head);
        launched("q4_attend_nvfp4_split");
        return;
    }

    const dim3 blocks(n_kv, rows);
    if (has_cow) {
        if (G == 8 && qsa_g8_enabled())
            q4_attend_nvfp4_batch_kernel<8, true, true><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
        else if (G <= 8)
            q4_attend_nvfp4_batch_kernel<8, false, true><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
        else
            q4_attend_nvfp4_batch_kernel<16, false, true><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    } else if (G == 8 && qsa_g8_enabled())
        q4_attend_nvfp4_batch_kernel<8, true, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    else if (G <= 8)
        q4_attend_nvfp4_batch_kernel<8, false, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    else
        q4_attend_nvfp4_batch_kernel<16, false, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pfx_arg, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    launched("q4_attend_nvfp4_batch");
}

namespace qwen4_preload_detail {
void preload_qwen4_kv_nvfp4_cubins() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(q4_kv_store_nvfp4_kernel));
#endif
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly
