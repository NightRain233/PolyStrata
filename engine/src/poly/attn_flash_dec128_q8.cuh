#pragma once
// src/poly/attn_flash_dec128_q8.cuh - CUDA SM80+ 2-stage cp.async raw int8+scale Q8_0
// Flash-Decode v2 for head_dim == 128 (G in {4, 8, 12, 16}).
//
// Included ONLY inside src/poly/kernels.cu on CUDA builds so all standalone binaries compiling
// src/poly/kernels.cu directly link cleanly without duplicate symbols or ODR conflicts.
// Static shared memory is 34.0 KiB (fits default 48 KiB without cudaFuncSetAttribute),
// zero stack / zero register spill, 100% CUDA Graph capture safe.

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "attn_flash_dec128_q8.hpp"
#include "poly_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly::attn_flash_dec128_q8 {
namespace detail {

constexpr int kWarp = 32;
constexpr int kWarps = 8;
constexpr int kKeys = 32;
constexpr int kRowPad = 136;
constexpr int kMaxSplits = 256;
constexpr int kMaxDevices = 64;
constexpr float kLog2E = 1.44269504f;

std::atomic<int> g_override{-1};
std::atomic<int> g_dev_state[kMaxDevices];
std::atomic<int> g_dev_sms[kMaxDevices];

inline bool ascii_ieq(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    while (*a && *b) {
        unsigned char ca = static_cast<unsigned char>(*a++);
        const unsigned char cb = static_cast<unsigned char>(*b++);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

inline bool parse_env_bool(const char* raw) noexcept {
    if (!raw || !raw[0]) return false;
    return ascii_ieq(raw, "1") || ascii_ieq(raw, "true") ||
           ascii_ieq(raw, "on") || ascii_ieq(raw, "yes");
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ long long dmax_ll(long long a, long long b) { return a > b ? a : b; }
__device__ __forceinline__ long long dmin_ll(long long a, long long b) { return a < b ? a : b; }

__device__ __forceinline__ uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}

__device__ __forceinline__ __half kv_q8_finite_half(uint16_t h) {
    return __ushort_as_half(kv_q8_finite_hbits(h));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_max(float v, float* sm) {
    v = warp_max(v);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    if (w == 0) {
        const int nw = static_cast<int>(blockDim.x) >> 5;
        float x = (lane < nw) ? sm[lane] : -INFINITY;
        x = warp_max(x);
        if (lane == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    if (w == 0) {
        const int nw = static_cast<int>(blockDim.x) >> 5;
        float x = (lane < nw) ? sm[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const half* p, bool trans) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    if (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(a));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(a));
    }
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void flash_copy_ca16(void* dst, const void* src, bool whole) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                    "l"(src), "r"(whole ? 16 : 0));
}

__device__ __forceinline__ void flash_copy_ca8(void* dst, const void* src, bool whole) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                    "l"(src), "r"(whole ? 8 : 0));
}

__device__ __forceinline__ void flash_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int ahead>
__device__ __forceinline__ void flash_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
}

__device__ __forceinline__ uint4 dequant_i8x8_to_h2x4_fast(uint2 packed, uint16_t scale_bits) {
    const __half2 sc = __half2half2(kv_q8_finite_half(scale_bits));
    const __half2 off = __float2half2_rn(1152.0f);
    auto dec4 = [&](uint32_t v, uint32_t& out0, uint32_t& out1) {
        const uint32_t biased = v ^ 0x80808080u;
        const uint32_t lo = __byte_perm(biased, 0x64646464u, 0x4140);
        const uint32_t hi = __byte_perm(biased, 0x64646464u, 0x4342);
        const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&lo), off), sc);
        const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&hi), off), sc);
        out0 = *reinterpret_cast<const uint32_t*>(&h0);
        out1 = *reinterpret_cast<const uint32_t*>(&h1);
    };
    uint4 r;
    dec4(packed.x, r.x, r.y);
    dec4(packed.y, r.z, r.w);
    return r;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Unified 2-stage cp.async raw int8+scale Q8_0 Flash-Decode v2 kernel:
//   - G in {4, 8, 12, 16}; TPW = 1 for G in {12, 16}, TPW = 2 for G in {4, 8}.
//   - 8 warps (256 threads), 32 keys/tile, 34.0 KiB static SMEM.
//   - When n_splits == 1 writes normalized FP32 outputs directly to `out`;
//     when n_splits > 1 writes disjoint [128 O, m, l] partials into `part` for join_v2.
template <int G, int TPW>
__global__ void __launch_bounds__(kWarps * kWarp)
flash_dec128_q8_kernel(
    const float* __restrict__ q, float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int window, int ring, const long long* __restrict__ at, const float* __restrict__ sinks,
    int n_splits, const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
    size_t krs, size_t kss, const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales,
    size_t vrs, size_t vss) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void) kv_heads;
    static_assert(TPW == 1 || (TPW == 2 && G <= 8), "TPW=2 requires G<=8");
    constexpr int DIM = 128;
    constexpr int KEYS = kKeys;
    constexpr int ROW = kRowPad;
    __shared__ __align__(16) int8_t raw_k[2][KEYS][DIM];
    __shared__ __align__(16) int8_t raw_v[2][KEYS][DIM];
    __shared__ __align__(16) uint16_t raw_ks[2][KEYS][4];
    __shared__ __align__(16) uint16_t raw_vs[2][KEYS][4];
    __shared__ __align__(16) half ks_h[KEYS][ROW];
    __shared__ __align__(16) half vs_h[KEYS][ROW];
    static_assert(sizeof(raw_k) + sizeof(raw_v) + sizeof(raw_ks) + sizeof(raw_vs) +
                      sizeof(ks_h) + sizeof(vs_h) == 34816u,
                  "static SMEM must stay at 34.0 KiB");

    const int split_idx = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int tok_off = static_cast<int>(blockIdx.z) * (kWarps * TPW);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w = static_cast<int>(threadIdx.x) >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int tok[2] = {
        TPW == 2 ? (tok_off + 2 * w) : (tok_off + w),
        TPW == 2 ? (tok_off + 2 * w + 1) : (tok_off + w)
    };
    const int h_loc[2] = {gid, TPW == 2 ? gid : (gid + 8)};
    const int head[2] = {g * G + h_loc[0], g * G + h_loc[1]};
    const bool valid[2] = {
        (tok[0] < rows) && (h_loc[0] < G),
        (tok[1] < rows) && (h_loc[1] < G)
    };
    const bool warp_active = (tok[0] < rows) || (tok[1] < rows);

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long lo = (window > 0) ? dmax_ll(0LL, p0 - window + 1) : 0LL;
    const long long first_blk = lo / KEYS;
    const long long end_blk = (hi + KEYS - 1) / KEYS;
    const long long total_blks = dmax_ll(0LL, end_blk - first_blk);
    const long long blk_lo = first_blk + (total_blks * split_idx) / n_splits;
    const long long blk_hi = first_blk + (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tig == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (valid[i]) {
                    float* pb = part + ((static_cast<size_t>(tok[i]) * n_head + head[i]) *
                                            static_cast<size_t>(n_splits) +
                                        static_cast<size_t>(split_idx)) * 130u;
                    pb[128] = -INFINITY;
                    pb[129] = 0.0f;
                }
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (valid[i]) {
                    x = *reinterpret_cast<const float2*>(
                        q + (static_cast<size_t>(tok[i]) * n_head + head[i]) * DIM + 16 * k + 8 * hi2 + 2 * tig);
                }
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
        }
    }

    float o[16][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = dmin_ll(hi, blk_hi * KEYS);

    const int fetch_r = static_cast<int>(threadIdx.x) >> 3;
    const int fetch_c = (static_cast<int>(threadIdx.x) & 7) << 4;
    const size_t fetch_col = static_cast<size_t>(g) * DIM + static_cast<size_t>(fetch_c);
    const size_t sc_g_off = static_cast<size_t>(g) * 4u;

    const auto fetch_raw = [&](int st, long long k0) {
        const long long key = k0 + fetch_r;
        const bool ok = (key >= lo && key < k_hi);
        const size_t row_idx = ok ? static_cast<size_t>(ring > 0 ? key % ring : key) : 0u;
        flash_copy_ca16(&raw_k[st][fetch_r][fetch_c], kcodes + (ok ? row_idx * krs + fetch_col : 0u), ok);
        flash_copy_ca16(&raw_v[st][fetch_r][fetch_c], vcodes + (ok ? row_idx * vrs + fetch_col : 0u), ok);
        if (static_cast<int>(threadIdx.x) < KEYS) {
            const long long ks_key = k0 + static_cast<int>(threadIdx.x);
            const bool kok = (ks_key >= lo && ks_key < k_hi);
            const size_t krow = kok ? static_cast<size_t>(ring > 0 ? ks_key % ring : ks_key) : 0u;
            flash_copy_ca8(&raw_ks[st][threadIdx.x][0], kscales + (kok ? krow * kss + sc_g_off : 0u), kok);
            flash_copy_ca8(&raw_vs[st][threadIdx.x][0], vscales + (kok ? krow * vss + sc_g_off : 0u), kok);
        }
        flash_commit();
    };

    const auto dequant_stage = [&](int st) {
#pragma unroll
        for (int i = static_cast<int>(threadIdx.x); i < KEYS * (DIM / 8); i += kWarps * kWarp) {
            const int r = i >> 4;
            const int c = (i & 15) << 3;
            const uint2 kp = *reinterpret_cast<const uint2*>(&raw_k[st][r][c]);
            *reinterpret_cast<uint4*>(&ks_h[r][c]) = dequant_i8x8_to_h2x4_fast(kp, raw_ks[st][r][c >> 5]);
            const uint2 vp = *reinterpret_cast<const uint2*>(&raw_v[st][r][c]);
            *reinterpret_cast<uint4*>(&vs_h[r][c]) = dequant_i8x8_to_h2x4_fast(vp, raw_vs[st][r][c >> 5]);
        }
    };

    const auto compute_tile = [&](long long k0) {
        if (!warp_active) return;
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &ks_h[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long long own = p0 + tok[i];
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                    if (key < lo || key >= k_hi || key > own || (window > 0 && key <= own - window)) {
                        s[n][j] = -INFINITY;
                    }
                    mx = fmaxf(mx, s[n][j]);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx);
            const float base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
            }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {
                half2_bits(s[2 * k][0], s[2 * k][1]),
                half2_bits(s[2 * k][2], s[2 * k][3]),
                half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])
            };
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &vs_h[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if (k_lo < k_hi) {
        fetch_raw(0, k_lo);
        if (k_lo + KEYS < k_hi) {
            fetch_raw(1, k_lo + KEYS);
            flash_wait<1>();
        } else {
            flash_wait<0>();
        }
        __syncthreads();
        dequant_stage(0);
        __syncthreads();

        int st = 0;
        for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, st ^= 1) {
            if (k0 + 2 * KEYS < k_hi) fetch_raw(st, k0 + 2 * KEYS);
            compute_tile(k0);
            if (k0 + KEYS < k_hi) {
                if (k0 + 2 * KEYS < k_hi) flash_wait<1>();
                else flash_wait<0>();
                __syncthreads();
                dequant_stage(st ^ 1);
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (!valid[i]) continue;
        if (n_splits == 1) {
            float f = 1.0f;
            if (sinks) {
                const float sink = sinks[head[i]] * kLog2E;
                const float now = fmaxf(m[i], sink);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
                l[i] = l[i] * f + exp2f(sink - base);
            }
            const float inv_l = (l[i] > 0.0f) ? (f / l[i]) : 0.0f;
            float* y = out + (static_cast<size_t>(tok[i]) * n_head + head[i]) * DIM + 2 * tig;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
            }
        } else {
            float* pb = part + ((static_cast<size_t>(tok[i]) * n_head + head[i]) *
                                    static_cast<size_t>(n_splits) +
                                static_cast<size_t>(split_idx)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
                }
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) q; (void) part; (void) out;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2;
    (void) window; (void) ring; (void) at; (void) sinks; (void) n_splits;
    (void) kcodes; (void) kscales; (void) krs; (void) kss;
    (void) vcodes; (void) vscales; (void) vrs; (void) vss;
#endif
}

__global__ void __launch_bounds__(128)
flash_dec128_join_v2_kernel(const float* __restrict__ part, float* __restrict__ out, int n_head, int n_splits,
                            const float* __restrict__ sinks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float sm_red[4];
    __shared__ float sm_w[kMaxSplits];
    const int d = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const float* pb = part + (static_cast<size_t>(t) * n_head + h) * static_cast<size_t>(n_splits) * 130u;

    float ms_local = -INFINITY;
    for (int s = d; s < n_splits; s += 128) {
        ms_local = fmaxf(ms_local, pb[static_cast<size_t>(s) * 130u + 128u]);
    }
    float mx = block_max(ms_local, sm_red);
    if (sinks) mx = fmaxf(mx, sinks[h] * kLog2E);
    const float base = (mx == -INFINITY) ? 0.0f : mx;

    float wl_local = 0.0f;
    for (int s = d; s < n_splits; s += 128) {
        const float ms = pb[static_cast<size_t>(s) * 130u + 128u];
        const float ls = pb[static_cast<size_t>(s) * 130u + 129u];
        const float w = (ms != -INFINITY) ? exp2f(ms - base) : 0.0f;
        sm_w[s] = w;
        wl_local += w * ls;
    }
    float tot_l = block_sum(wl_local, sm_red);
    if (sinks) tot_l += exp2f(sinks[h] * kLog2E - base);

    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ws = sm_w[s];
        if (ws != 0.0f) acc += ws * pb[static_cast<size_t>(s) * 130u + d];
    }
    out[(static_cast<size_t>(t) * n_head + h) * 128u + d] = (tot_l > 0.0f) ? (acc / tot_l) : 0.0f;
#else
    (void) part; (void) out; (void) n_head; (void) n_splits; (void) sinks;
#endif
}

inline bool device_supported_and_sm(cudaStream_t st, int* out_sm_count) noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < kMaxDevices) {
        const int cached = g_dev_state[dev].load(std::memory_order_acquire);
        if (cached != 0) {
            if (cached == 2) {
                if (out_sm_count) *out_sm_count = g_dev_sms[dev].load(std::memory_order_relaxed);
                return true;
            }
            return false;
        }
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        cap_err == cudaErrorStreamCaptureUnsupported ||
        cap_err == cudaErrorStreamCaptureInvalidated) {
        (void) cudaGetLastError();
        return false;  // never lazy-load / query attributes on cold cache inside capture
    }
    if (cap_err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return false;  // never lazy-load / query attributes on cold cache inside capture
    }

    int major = 0;
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (major < 8 || sm_count <= 0) {
        if (dev < kMaxDevices) g_dev_state[dev].store(1, std::memory_order_release);
        return false;
    }

    const void* const fns[5] = {
        reinterpret_cast<const void*>(flash_dec128_q8_kernel<16, 1>),
        reinterpret_cast<const void*>(flash_dec128_q8_kernel<12, 1>),
        reinterpret_cast<const void*>(flash_dec128_q8_kernel<8, 2>),
        reinterpret_cast<const void*>(flash_dec128_q8_kernel<4, 2>),
        reinterpret_cast<const void*>(flash_dec128_join_v2_kernel),
    };
    for (int i = 0; i < 5; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t err = cudaFuncGetAttributes(&fa, fns[i]);
        if (err == cudaErrorStreamCaptureUnsupported ||
            err == cudaErrorStreamCaptureInvalidated ||
            err == cudaErrorStreamCaptureImplicit) {
            (void) cudaGetLastError();
            return false;  // do not poison cache during active stream capture
        }
        if (err != cudaSuccess || fa.ptxVersion < 80 || fa.binaryVersion < 80) {
            (void) cudaGetLastError();
            if (dev < kMaxDevices) g_dev_state[dev].store(1, std::memory_order_release);
            return false;
        }
    }

    if (dev < kMaxDevices) {
        g_dev_sms[dev].store(sm_count, std::memory_order_relaxed);
        g_dev_state[dev].store(2, std::memory_order_release);
    }
    if (out_sm_count) *out_sm_count = sm_count;
    return true;
}

inline int choose_splits(int kv_heads, int row_tiles, int span, int sm_count, int max_splits) noexcept {
    const int64_t by_keys64 = (static_cast<int64_t>(span) + 63) / 64;
    const int by_keys = (by_keys64 > INT_MAX) ? INT_MAX : static_cast<int>(std::max<int64_t>(1, by_keys64));
    const int base_ctas = std::max(1, kv_heads * row_tiles);
    const int w1 = std::max(1, sm_count / base_ctas);
    const int w2 = std::max(1, (2 * sm_count) / base_ctas);
    const int cap = (span >= 32768) ? w2 : w1;
    const int ns = std::clamp(by_keys, 1, std::min(max_splits, cap));
    return std::max(1, ns);
}

}  // namespace detail

bool enabled() noexcept {
    const int ov = detail::g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env = []() noexcept {
        const char* v = strata::poly::env::env_str("STRATA_POLY_CUDA_FLASH_DEC128_Q8");
        return v != nullptr && detail::parse_env_bool(v);
    }();
    return env;
}

void set_override_for_test(int mode) noexcept {
    detail::g_override.store(mode, std::memory_order_relaxed);
}

bool device_supported() noexcept {
    return detail::device_supported_and_sm(nullptr, nullptr);
}

void reset_device_cache_for_test() noexcept {
    for (int i = 0; i < detail::kMaxDevices; ++i) {
        detail::g_dev_state[i].store(0, std::memory_order_release);
        detail::g_dev_sms[i].store(0, std::memory_order_relaxed);
    }
}

bool try_launch(const float* q, float* score, size_t score_floats, float* out,
                int rows, int dim, int n_head, int kv_heads, int64_t pos, float scale,
                int window, int ring, bool whole, const long long* at, int room,
                const float* sinks, const float* ml_out,
                const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss,
                const int8_t* vcodes, const uint16_t* vscales, size_t vrs, size_t vss,
                void* stream) noexcept {
    if (!enabled()) return false;
    if (dim != 128 || rows <= 0 || rows > 65535 || kv_heads <= 0 || kv_heads > 65535 ||
        n_head <= 0 || n_head > 65535 || (n_head % kv_heads) != 0) {
        return false;
    }
    const int per = n_head / kv_heads;
    if (per != 4 && per != 8 && per != 12 && per != 16) return false;
    if (whole || ml_out != nullptr || window < 0 || ring < 0) return false;
    if (!q || !out || !kcodes || !kscales || !vcodes || !vscales) return false;
    if ((at == nullptr && pos < 0) || (at != nullptr && room < 1)) return false;
    if (score == nullptr || score_floats == 0u) return false;

    const size_t min_rs = static_cast<size_t>(kv_heads) * 128u;
    const size_t min_ss = static_cast<size_t>(kv_heads) * 4u;
    const size_t eff_krs = krs ? krs : min_rs;
    const size_t eff_vrs = vrs ? vrs : min_rs;
    if ((kss == 0u && (eff_krs & 31u) != 0u) || (vss == 0u && (eff_vrs & 31u) != 0u)) return false;
    const size_t eff_kss = kss ? kss : (eff_krs >> 5);
    const size_t eff_vss = vss ? vss : (eff_vrs >> 5);
    if (eff_krs < min_rs || eff_vrs < min_rs || eff_kss < min_ss || eff_vss < min_ss) return false;

    if ((reinterpret_cast<uintptr_t>(q) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(score) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(kcodes) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(vcodes) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(kscales) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(vscales) & 7u) != 0u ||
        (eff_krs & 15u) != 0u || (eff_vrs & 15u) != 0u ||
        (eff_kss & 3u) != 0u || (eff_vss & 3u) != 0u) {
        return false;
    }

    const size_t per_split_floats = static_cast<size_t>(rows) * static_cast<size_t>(n_head) * 130u;
    const int max_splits = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(detail::kMaxSplits), score_floats / per_split_floats));
    if (max_splits < 1) return false;

    const int tpw = (per <= 8) ? 2 : 1;
    const int tpc = detail::kWarps * tpw;
    const int row_tiles = (rows + tpc - 1) / tpc;
    if (row_tiles < 1 || row_tiles > 65535) return false;

    if (cudaPeekAtLastError() != cudaSuccess) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    int sm_count = 0;
    if (!detail::device_supported_and_sm(st, &sm_count) || sm_count <= 0) return false;

    int64_t span64 = 1;
    if (at != nullptr) {
        span64 = (window > 0)
            ? std::min<int64_t>(static_cast<int64_t>(window) + static_cast<int64_t>(rows) - 1,
                                static_cast<int64_t>(room))
            : static_cast<int64_t>(room);
    } else {
        const int64_t lo = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
        span64 = (pos + static_cast<int64_t>(rows) - 1) - lo + 1;
    }
    const int span_max = (span64 > INT_MAX) ? INT_MAX : static_cast<int>(std::max<int64_t>(1, span64));
    const int ns = detail::choose_splits(kv_heads, row_tiles, span_max, sm_count, max_splits);
    const float scale_log2 = scale * detail::kLog2E;
    const dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(kv_heads), static_cast<unsigned>(row_tiles));
    const dim3 block(static_cast<unsigned>(detail::kWarps * detail::kWarp));

    if (per == 16) {
        detail::flash_dec128_q8_kernel<16, 1><<<grid, block, 0, st>>>(
            q, score, out, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2,
            window, ring, at, sinks, ns, kcodes, kscales, eff_krs, eff_kss, vcodes, vscales, eff_vrs, eff_vss);
    } else if (per == 12) {
        detail::flash_dec128_q8_kernel<12, 1><<<grid, block, 0, st>>>(
            q, score, out, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2,
            window, ring, at, sinks, ns, kcodes, kscales, eff_krs, eff_kss, vcodes, vscales, eff_vrs, eff_vss);
    } else if (per == 8) {
        detail::flash_dec128_q8_kernel<8, 2><<<grid, block, 0, st>>>(
            q, score, out, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2,
            window, ring, at, sinks, ns, kcodes, kscales, eff_krs, eff_kss, vcodes, vscales, eff_vrs, eff_vss);
    } else {
        detail::flash_dec128_q8_kernel<4, 2><<<grid, block, 0, st>>>(
            q, score, out, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2,
            window, ring, at, sinks, ns, kcodes, kscales, eff_krs, eff_kss, vcodes, vscales, eff_vrs, eff_vss);
    }
    if (ns > 1) {
        detail::flash_dec128_join_v2_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(rows)),
                                              128u, 0, st>>>(score, out, n_head, ns, sinks);
    }
    return true;
}

}  // namespace strata::poly::attn_flash_dec128_q8

#endif
