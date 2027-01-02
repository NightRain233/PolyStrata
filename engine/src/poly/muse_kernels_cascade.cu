// src/poly/muse_kernels_cascade.cu - Dedicated Muse Glimmer 1.5 CUDA 8-warp Shared-Prefix Cascade
// Attention kernels (Global !B.swa, G=16, D=128, FP16 & Q8_0 2-stage cp.async):
//   - Kernel A (`muse_cascade_pfx_g16_kernel`): 8-warp shared prefix over split_k_pfx
//   - Kernel B (`muse_cascade_sfx_g16_kernel`): per-seq dynamic-at private suffix over split_k_sfx
//   - Kernel C (`muse_cascade_join_g16_kernel`): exact LSE join across all splits
//
// Zero raw env reads: reads active_cuda_tier_defaults().muse_cascade_attn + C++ test override.
// Compiles cleanly as an empty TU on non-CUDA backends (stubs provided inline in muse_kernels.hpp).
#include "muse_kernels.hpp"
#include "cuda_tier_query.hpp"

#if STRATA_POLY_MUSE_CUDA_KERNELS

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define STRATA_MUSE_CASCADE_MMA 0
#else
#define STRATA_MUSE_CASCADE_MMA 1
#endif

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int FDEC128_WARPS = 8;
constexpr int FDEC128_KEYS = 32;
constexpr int FDEC128_ROW = 128 + 8;

inline cudaStream_t cs(void* stream) noexcept { return static_cast<cudaStream_t>(stream); }

std::atomic<int> g_muse_cascade_attn_override{-1};
std::atomic<int> g_muse_cascade_wave_align_override{-1};

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, WARP);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max(float x, float* part) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, WARP));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}
__device__ __forceinline__ __half kv_q8_finite_half(uint16_t h) {
    return __ushort_as_half(kv_q8_finite_hbits(h));
}

#if STRATA_MUSE_CASCADE_MMA
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const half* p, bool trans) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void flash_copy_ca16(void* dst, const void* src, bool whole) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = whole ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void flash_copy_ca8(void* dst, const void* src, bool whole) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 8 : 0));
#else
    *reinterpret_cast<uint2*>(dst) = whole ? *reinterpret_cast<const uint2*>(src) : make_uint2(0, 0);
#endif
}

__device__ __forceinline__ void flash_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int ahead> __device__ __forceinline__ void flash_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
#endif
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
#endif  // STRATA_MUSE_CASCADE_MMA

__device__ __forceinline__ void
cascade_join_body(const float* __restrict__ part, float* __restrict__ out, int n_head, int n_splits, int h) {
    __shared__ float sm_red[4];
    __shared__ float sm_w[128];
    const int d = threadIdx.x;
    const float* pb = part + size_t(h) * size_t(n_splits) * 130u;
    const float ms = (d < n_splits) ? pb[size_t(d) * 130u + 128u] : -INFINITY;
    const float ls = (d < n_splits) ? pb[size_t(d) * 130u + 129u] : 0.0f;
    float mx = block_max(ms, sm_red);
    const float base = (mx == -INFINITY) ? 0.0f : mx;
    const float w = (d < n_splits && ms != -INFINITY) ? exp2f(ms - base) : 0.0f;
    sm_w[d] = w;
    float tot_l = block_sum(w * ls, sm_red);
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ws = sm_w[s];
        if (ws != 0.0f) acc += ws * pb[size_t(s) * 130u + d];
    }
    out[size_t(h) * 128u + d] = (tot_l > 0.0f) ? (acc / tot_l) : 0.0f;
}

struct alignas(256) MuseCascadeDevDesc {
    const float* q[MuseCascadeGroup::kMaxRows];
    float* out[MuseCascadeGroup::kMaxRows];
    float* part[MuseCascadeGroup::kMaxRows];
    const void* sfx_kc[MuseCascadeGroup::kMaxRows];
    const uint16_t* sfx_ks[MuseCascadeGroup::kMaxRows];
    const void* sfx_vc[MuseCascadeGroup::kMaxRows];
    const uint16_t* sfx_vs[MuseCascadeGroup::kMaxRows];
    const long long* at[MuseCascadeGroup::kMaxRows];
    int seq_row0[MuseCascadeGroup::kMaxRows];
    int seq_tokens[MuseCascadeGroup::kMaxRows];
};
static_assert((sizeof(MuseCascadeDevDesc) % 256u) == 0u, "MuseCascadeDevDesc must be 256-byte aligned");

struct MuseCascadeDescChunk2K {
    uint64_t words[256];
};

__global__ void __launch_bounds__(256)
muse_cascade_write_desc_chunk_kernel(uint64_t* __restrict__ dst, const MuseCascadeDescChunk2K src, int n_words) {
    const int i = int(threadIdx.x);
    if (i < n_words) dst[i] = src.words[i];
}

struct MuseCascadePfxArgs {
    const MuseCascadeDevDesc* desc;
    const void* pfx_kc;
    const uint16_t* pfx_ks;
    const void* pfx_vc;
    const uint16_t* pfx_vs;
    long long pfx_len;
    size_t rs;
    int n_rows;
    int sk_pfx;
    int sk_sfx;
    int n_row_groups;
};

struct MuseCascadeSfxArgs {
    const MuseCascadeDevDesc* desc;
    long long pfx_len;
    size_t rs;
    int n_seqs;
    int sk_pfx;
    int sk_sfx;
    int max_row_tiles;
};

struct MuseCascadeJoinArgs {
    const MuseCascadeDevDesc* desc;
    int total_splits;
};

static_assert(sizeof(MuseCascadePfxArgs) <= 128u, "MuseCascadePfxArgs must remain compact");
static_assert(sizeof(MuseCascadeSfxArgs) <= 128u, "MuseCascadeSfxArgs must remain compact");
static_assert(sizeof(MuseCascadeJoinArgs) <= 128u, "MuseCascadeJoinArgs must remain compact");

template <bool Q8>
__global__ void __launch_bounds__(FDEC128_WARPS * WARP)
muse_cascade_pfx_g16_kernel(const MuseCascadePfxArgs a, int n_head, int kv_heads, float scale_log2) {
#if STRATA_MUSE_CASCADE_MMA
    constexpr int DIM = 128, KEYS = FDEC128_KEYS, ROW = FDEC128_ROW;
    const int split_idx = int(blockIdx.x) / a.n_row_groups;
    const int grp = int(blockIdx.x) % a.n_row_groups;
    const int g = int(blockIdx.y);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int row = grp * 8 + w;
    const int gid = lane >> 2, tig = lane & 3;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};
    const int total_splits = a.sk_pfx + a.sk_sfx;
    const float* const q_row = (row < a.n_rows) ? a.desc->q[row] : nullptr;
    float* const part_row = (row < a.n_rows) ? a.desc->part[row] : nullptr;

    const long long hi = a.pfx_len;
    const long long total_blks = (hi + KEYS - 1) / KEYS;
    const long long blk_lo = (total_blks * split_idx) / a.sk_pfx;
    const long long blk_hi = (total_blks * (split_idx + 1)) / a.sk_pfx;

    if (blk_lo >= blk_hi) {
        if (row < a.n_rows && tig == 0) {
            for (int i = 0; i < 2; ++i) {
                float* pb = part_row + (size_t(head[i]) * size_t(total_splits) + size_t(split_idx)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
    for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 2; ++i)
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (row < a.n_rows)
                    x = *reinterpret_cast<const float2*>(q_row + size_t(head[i]) * DIM + 16 * k + 8 * hi2 + 2 * tig);
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }

    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = min(hi, blk_hi * KEYS);

    const auto compute_tile = [&](const half (*k_sm)[ROW], const half (*v_sm)[ROW], long long k0) {
        if (row >= a.n_rows) return;
        float s[4][4];
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &k_sm[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
            for (int n = 0; n < 4; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                    if (key >= k_hi) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
            for (int n = 0; n < 4; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &v_sm[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if constexpr (Q8) {
        __shared__ __align__(16) int8_t raw_k[2][KEYS][DIM], raw_v[2][KEYS][DIM];
        __shared__ __align__(16) uint16_t raw_ks[2][KEYS][4], raw_vs[2][KEYS][4];
        __shared__ __align__(16) half ks_h[KEYS][ROW], vs_h[KEYS][ROW];
        const int8_t* kc = static_cast<const int8_t*>(a.pfx_kc);
        const int8_t* vc = static_cast<const int8_t*>(a.pfx_vc);
        const uint16_t* ksc = a.pfx_ks;
        const uint16_t* vsc = a.pfx_vs;
        const size_t krs = a.rs ? a.rs : size_t(kv_heads) * DIM;
        const size_t kss = krs >> 5;

        const auto fetch_raw = [&](int st, long long k0) {
            const int r = int(threadIdx.x) >> 3;
            const int c = (int(threadIdx.x) & 7) << 4;
            const long long key = k0 + r;
            const bool ok = (key < k_hi);
            const size_t col = size_t(g) * DIM + size_t(c);
            flash_copy_ca16(&raw_k[st][r][c], kc + (ok ? size_t(key) * krs + col : 0), ok);
            flash_copy_ca16(&raw_v[st][r][c], vc + (ok ? size_t(key) * krs + col : 0), ok);
            if (int(threadIdx.x) < KEYS) {
                const long long ks_key = k0 + int(threadIdx.x);
                const bool kok = (ks_key < k_hi);
                const size_t soff = kok ? size_t(ks_key) * kss + size_t(g) * 4 : 0;
                flash_copy_ca8(&raw_ks[st][threadIdx.x][0], ksc + soff, kok);
                flash_copy_ca8(&raw_vs[st][threadIdx.x][0], vsc + soff, kok);
            }
            flash_commit();
        };

        fetch_raw(0, k_lo);
        int st = 0;
        for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, st ^= 1) {
            if (k0 + KEYS < k_hi) {
                fetch_raw(st ^ 1, k0 + KEYS);
                flash_wait<1>();
            } else {
                flash_wait<0>();
            }
            __syncthreads();
#pragma unroll
            for (int i = int(threadIdx.x); i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
                const int r = i >> 4, c = (i & 15) << 3;
                const uint2 kp = *reinterpret_cast<const uint2*>(&raw_k[st][r][c]);
                *reinterpret_cast<uint4*>(&ks_h[r][c]) = dequant_i8x8_to_h2x4_fast(kp, raw_ks[st][r][c >> 5]);
                const uint2 vp = *reinterpret_cast<const uint2*>(&raw_v[st][r][c]);
                *reinterpret_cast<uint4*>(&vs_h[r][c]) = dequant_i8x8_to_h2x4_fast(vp, raw_vs[st][r][c >> 5]);
            }
            __syncthreads();
            compute_tile(ks_h, vs_h, k0);
            __syncthreads();
        }
    } else {
        __shared__ __align__(16) half ks[2][KEYS][ROW], vs[2][KEYS][ROW];
        const half* kc = static_cast<const half*>(a.pfx_kc);
        const half* vc = static_cast<const half*>(a.pfx_vc);
        const auto fetch = [&](int buf, long long k0) {
            for (int i = int(threadIdx.x); i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
                const int r = i >> 4, c = (i & 15) << 3;
                const long long key = k0 + r;
                const bool ok = (key < k_hi);
                const size_t at = ok ? (size_t(key) * kv_heads + g) * DIM + c : 0;
                flash_copy_ca16(&ks[buf][r][c], kc + at, ok);
                flash_copy_ca16(&vs[buf][r][c], vc + at, ok);
            }
            flash_commit();
        };
        fetch(0, k_lo);
        int buf = 0;
        for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, buf ^= 1) {
            __syncthreads();
            if (k0 + KEYS < k_hi) {
                fetch(buf ^ 1, k0 + KEYS);
                flash_wait<1>();
            } else {
                flash_wait<0>();
            }
            __syncthreads();
            compute_tile(ks[buf], vs[buf], k0);
        }
    }

    if (row < a.n_rows) {
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            float* pb = part_row + (size_t(head[i]) * size_t(total_splits) + size_t(split_idx)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
                for (int n = 0; n < 16; ++n)
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) a; (void) n_head; (void) kv_heads; (void) scale_log2;
#endif
}

template <bool Q8>
__global__ void __launch_bounds__(FDEC128_WARPS * WARP)
muse_cascade_sfx_g16_kernel(const MuseCascadeSfxArgs a, int n_head, int kv_heads, float scale_log2) {
#if STRATA_MUSE_CASCADE_MMA
    constexpr int DIM = 128, KEYS = FDEC128_KEYS, ROW = FDEC128_ROW;
    const int s_idx = int(blockIdx.z) / a.max_row_tiles;
    const int rt = int(blockIdx.z) % a.max_row_tiles;
    const int tok_off = rt * 8;
    const MuseCascadeDevDesc* const desc = a.desc;
    const int c = desc->seq_tokens[s_idx];
    if (tok_off >= c) return;

    const int split_idx = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = tok_off + w;
    const int row = desc->seq_row0[s_idx] + tok;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};
    const int total_splits = a.sk_pfx + a.sk_sfx;
    const int part_slot = a.sk_pfx + split_idx;
    const float* const q_row = (tok < c) ? desc->q[row] : nullptr;
    float* const part_row = (tok < c) ? desc->part[row] : nullptr;

    const long long p0 = desc->at[s_idx][0];
    const long long pfx_len = a.pfx_len;
    const long long sfx_hi = max(0LL, (p0 + c) - pfx_len);
    const long long total_blks = (sfx_hi + KEYS - 1) / KEYS;
    const long long blk_lo = (total_blks * split_idx) / a.sk_sfx;
    const long long blk_hi = (total_blks * (split_idx + 1)) / a.sk_sfx;

    if (blk_lo >= blk_hi) {
        if (tok < c && tig == 0) {
            for (int i = 0; i < 2; ++i) {
                float* pb = part_row + (size_t(head[i]) * size_t(total_splits) + size_t(part_slot)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
    for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 2; ++i)
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < c)
                    x = *reinterpret_cast<const float2*>(q_row + size_t(head[i]) * DIM + 16 * k + 8 * hi2 + 2 * tig);
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }

    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long s_lo = blk_lo * KEYS;
    const long long s_hi = min(sfx_hi, blk_hi * KEYS);
    const long long sfx_own = (p0 + tok) - pfx_len;

    const auto compute_tile = [&](const half (*k_sm)[ROW], const half (*v_sm)[ROW], long long s0) {
        if (tok >= c) return;
        float s[4][4];
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &k_sm[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
            for (int n = 0; n < 4; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long skey = s0 + 8 * n + 2 * tig + (j & 1);
                    if (skey >= s_hi || skey > sfx_own) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
            for (int n = 0; n < 4; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &v_sm[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if constexpr (Q8) {
        __shared__ __align__(16) int8_t raw_k[2][KEYS][DIM], raw_v[2][KEYS][DIM];
        __shared__ __align__(16) uint16_t raw_ks[2][KEYS][4], raw_vs[2][KEYS][4];
        __shared__ __align__(16) half ks_h[KEYS][ROW], vs_h[KEYS][ROW];
        const int8_t* kc = static_cast<const int8_t*>(desc->sfx_kc[s_idx]);
        const int8_t* vc = static_cast<const int8_t*>(desc->sfx_vc[s_idx]);
        const uint16_t* ksc = desc->sfx_ks[s_idx];
        const uint16_t* vsc = desc->sfx_vs[s_idx];
        const size_t krs = a.rs ? a.rs : size_t(kv_heads) * DIM;
        const size_t kss = krs >> 5;

        const auto fetch_raw = [&](int st, long long s0) {
            const int r = int(threadIdx.x) >> 3;
            const int c_off = (int(threadIdx.x) & 7) << 4;
            const long long skey = s0 + r;
            const bool ok = (skey < s_hi);
            const size_t col = size_t(g) * DIM + size_t(c_off);
            flash_copy_ca16(&raw_k[st][r][c_off], kc + (ok ? size_t(skey) * krs + col : 0), ok);
            flash_copy_ca16(&raw_v[st][r][c_off], vc + (ok ? size_t(skey) * krs + col : 0), ok);
            if (int(threadIdx.x) < KEYS) {
                const long long ks_key = s0 + int(threadIdx.x);
                const bool kok = (ks_key < s_hi);
                const size_t soff = kok ? size_t(ks_key) * kss + size_t(g) * 4 : 0;
                flash_copy_ca8(&raw_ks[st][threadIdx.x][0], ksc + soff, kok);
                flash_copy_ca8(&raw_vs[st][threadIdx.x][0], vsc + soff, kok);
            }
            flash_commit();
        };

        fetch_raw(0, s_lo);
        int st = 0;
        for (long long s0 = s_lo; s0 < s_hi; s0 += KEYS, st ^= 1) {
            if (s0 + KEYS < s_hi) {
                fetch_raw(st ^ 1, s0 + KEYS);
                flash_wait<1>();
            } else {
                flash_wait<0>();
            }
            __syncthreads();
#pragma unroll
            for (int i = int(threadIdx.x); i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
                const int r = i >> 4, c_off = (i & 15) << 3;
                const uint2 kp = *reinterpret_cast<const uint2*>(&raw_k[st][r][c_off]);
                *reinterpret_cast<uint4*>(&ks_h[r][c_off]) = dequant_i8x8_to_h2x4_fast(kp, raw_ks[st][r][c_off >> 5]);
                const uint2 vp = *reinterpret_cast<const uint2*>(&raw_v[st][r][c_off]);
                *reinterpret_cast<uint4*>(&vs_h[r][c_off]) = dequant_i8x8_to_h2x4_fast(vp, raw_vs[st][r][c_off >> 5]);
            }
            __syncthreads();
            compute_tile(ks_h, vs_h, s0);
            __syncthreads();
        }
    } else {
        __shared__ __align__(16) half ks[2][KEYS][ROW], vs[2][KEYS][ROW];
        const half* kc = static_cast<const half*>(desc->sfx_kc[s_idx]);
        const half* vc = static_cast<const half*>(desc->sfx_vc[s_idx]);
        const auto fetch = [&](int buf, long long s0) {
            for (int i = int(threadIdx.x); i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
                const int r = i >> 4, c_off = (i & 15) << 3;
                const long long skey = s0 + r;
                const bool ok = (skey < s_hi);
                const size_t at = ok ? (size_t(skey) * kv_heads + g) * DIM + c_off : 0;
                flash_copy_ca16(&ks[buf][r][c_off], kc + at, ok);
                flash_copy_ca16(&vs[buf][r][c_off], vc + at, ok);
            }
            flash_commit();
        };
        fetch(0, s_lo);
        int buf = 0;
        for (long long s0 = s_lo; s0 < s_hi; s0 += KEYS, buf ^= 1) {
            __syncthreads();
            if (s0 + KEYS < s_hi) {
                fetch(buf ^ 1, s0 + KEYS);
                flash_wait<1>();
            } else {
                flash_wait<0>();
            }
            __syncthreads();
            compute_tile(ks[buf], vs[buf], s0);
        }
    }

    if (tok < c) {
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            float* pb = part_row + (size_t(head[i]) * size_t(total_splits) + size_t(part_slot)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
                for (int n = 0; n < 16; ++n)
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) a; (void) n_head; (void) kv_heads; (void) scale_log2;
#endif
}

__global__ void __launch_bounds__(128)
muse_cascade_join_g16_kernel(const MuseCascadeJoinArgs a, int n_head) {
    const int h = int(blockIdx.x);
    const int r = int(blockIdx.y);
    cascade_join_body(a.desc->part[r], a.desc->out[r], n_head, a.total_splits, h);
}

int cascade_device_sm_count() noexcept {
    static std::atomic<int> sm_cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 64;
    }
    int mp = sm_cache[dev].load(std::memory_order_relaxed);
    if (mp <= 0) {
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && val > 0) {
            mp = val;
            sm_cache[dev].store(mp, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
            mp = 64;
        }
    }
    return mp;
}

struct MuseCascadeDescRing {
    static constexpr int kMaxDevs = 16;
    static constexpr int kSlots = 32;
    struct Slot {
        MuseCascadeDevDesc* host = nullptr;
        cudaEvent_t ev = nullptr;
        bool recorded = false;
    };
    struct DevRing {
        Slot slots[kSlots];
        int cursor = 0;
    };
    std::mutex mu;
    DevRing devs[kMaxDevs];
};

inline void fill_muse_cascade_dev_desc(MuseCascadeDevDesc& d, const MuseCascadeGroup& grp) noexcept {
    for (int r = 0; r < grp.n_rows; ++r) {
        d.q[r] = grp.q[r];
        d.out[r] = grp.out[r];
        d.part[r] = grp.part[r];
    }
    for (int s = 0; s < grp.n_seqs; ++s) {
        d.sfx_kc[s] = grp.sfx_kc[s];
        d.sfx_ks[s] = grp.sfx_ks[s];
        d.sfx_vc[s] = grp.sfx_vc[s];
        d.sfx_vs[s] = grp.sfx_vs[s];
        d.at[s] = grp.at[s];
        d.seq_row0[s] = grp.seq_row0[s];
        d.seq_tokens[s] = grp.seq_tokens[s];
    }
}

inline void upload_muse_cascade_desc_chunks(void* d_desc, const MuseCascadeGroup& grp, cudaStream_t s) {
    MuseCascadeDevDesc host_desc{};
    fill_muse_cascade_dev_desc(host_desc, grp);
    const auto* src_bytes = reinterpret_cast<const uint8_t*>(&host_desc);
    auto* dst_u64 = static_cast<uint64_t*>(d_desc);

    const size_t nr_ptr = size_t(grp.n_rows) * sizeof(void*);
    const size_t ns_ptr = size_t(grp.n_seqs) * sizeof(void*);
    const size_t ns_int = size_t(grp.n_seqs) * sizeof(int);
    struct ByteRange {
        size_t lo;
        size_t hi;
    };
    const ByteRange active[] = {
        {offsetof(MuseCascadeDevDesc, q), offsetof(MuseCascadeDevDesc, q) + nr_ptr},
        {offsetof(MuseCascadeDevDesc, out), offsetof(MuseCascadeDevDesc, out) + nr_ptr},
        {offsetof(MuseCascadeDevDesc, part), offsetof(MuseCascadeDevDesc, part) + nr_ptr},
        {offsetof(MuseCascadeDevDesc, sfx_kc), offsetof(MuseCascadeDevDesc, sfx_kc) + ns_ptr},
        {offsetof(MuseCascadeDevDesc, sfx_ks), offsetof(MuseCascadeDevDesc, sfx_ks) + ns_ptr},
        {offsetof(MuseCascadeDevDesc, sfx_vc), offsetof(MuseCascadeDevDesc, sfx_vc) + ns_ptr},
        {offsetof(MuseCascadeDevDesc, sfx_vs), offsetof(MuseCascadeDevDesc, sfx_vs) + ns_ptr},
        {offsetof(MuseCascadeDevDesc, at), offsetof(MuseCascadeDevDesc, at) + ns_ptr},
        {offsetof(MuseCascadeDevDesc, seq_row0), offsetof(MuseCascadeDevDesc, seq_row0) + ns_int},
        {offsetof(MuseCascadeDevDesc, seq_tokens), offsetof(MuseCascadeDevDesc, seq_tokens) + ns_int},
    };
    constexpr size_t kChunkBytes = sizeof(MuseCascadeDescChunk2K);
    for (size_t off = 0; off < sizeof(MuseCascadeDevDesc); off += kChunkBytes) {
        const size_t len = std::min(kChunkBytes, sizeof(MuseCascadeDevDesc) - off);
        bool needed = false;
        for (const auto& br : active) {
            if (br.lo < off + len && br.hi > off) {
                needed = true;
                break;
            }
        }
        if (!needed) continue;
        MuseCascadeDescChunk2K chunk{};
        std::memcpy(chunk.words, src_bytes + off, len);
        const int n_words = int(len / sizeof(uint64_t));
        muse_cascade_write_desc_chunk_kernel<<<1, 256, 0, s>>>(dst_u64 + (off / sizeof(uint64_t)), chunk, n_words);
    }
}

inline void upload_muse_cascade_desc(void* d_desc, const MuseCascadeGroup& grp, cudaStream_t s) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        upload_muse_cascade_desc_chunks(d_desc, grp, s);
        return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MuseCascadeDescRing::kMaxDevs) {
        (void) cudaGetLastError();
        upload_muse_cascade_desc_chunks(d_desc, grp, s);
        return;
    }
    static auto* ring = new MuseCascadeDescRing();
    std::lock_guard<std::mutex> lk(ring->mu);
    auto& dr = ring->devs[dev];
    auto& slot = dr.slots[dr.cursor];
    dr.cursor = (dr.cursor + 1) & (MuseCascadeDescRing::kSlots - 1);
    if (!slot.host) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, sizeof(MuseCascadeDevDesc), cudaHostAllocDefault) == cudaSuccess) {
            slot.host = static_cast<MuseCascadeDevDesc*>(p);
        } else {
            (void) cudaGetLastError();
            upload_muse_cascade_desc_chunks(d_desc, grp, s);
            return;
        }
    }
    if (!slot.ev) {
        if (cudaEventCreateWithFlags(&slot.ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            upload_muse_cascade_desc_chunks(d_desc, grp, s);
            return;
        }
    }
    if (slot.recorded) {
        (void) cudaEventSynchronize(slot.ev);
    }
    fill_muse_cascade_dev_desc(*slot.host, grp);
    if (cudaMemcpyAsync(d_desc, slot.host, sizeof(MuseCascadeDevDesc), cudaMemcpyHostToDevice, s) == cudaSuccess) {
        if (cudaEventRecord(slot.ev, s) == cudaSuccess) {
            slot.recorded = true;
            return;
        }
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize(s);
        slot.recorded = false;
        return;
    }
    (void) cudaGetLastError();
    upload_muse_cascade_desc_chunks(d_desc, grp, s);
}

}  // namespace

// ---- Public Host API ----

bool muse_cascade_attn_enabled() noexcept {
    const int ov = g_muse_cascade_attn_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!flash_dec_g16_enabled()) return false;
    return STRATA_CUDA_TIER_BOOL("muse_cascade_attn");
}

void set_muse_cascade_attn_for_test(int mode) noexcept {
    g_muse_cascade_attn_override.store(mode, std::memory_order_relaxed);
}

bool muse_cascade_wave_align_enabled() noexcept {
    const int ov = g_muse_cascade_wave_align_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!muse_cascade_attn_enabled()) return false;
    return STRATA_CUDA_TIER_BOOL("muse_cascade_wave_align");
}

void set_muse_cascade_wave_align_for_test(int mode) noexcept {
    g_muse_cascade_wave_align_override.store(mode, std::memory_order_relaxed);
}

bool muse_cascade_group_plan(MuseCascadeGroup& grp, float* score, size_t score_floats, int dim, int n_head,
                             int kv_heads) {
    grp.d_desc = nullptr;
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head) return false;
    if (!muse_sm80_supported()) return false;
    if (grp.n_rows < 2 || grp.n_rows > MuseCascadeGroup::kMaxRows) return false;
    if (grp.n_seqs < 1 || grp.n_seqs > MuseCascadeGroup::kMaxRows) return false;
    if (grp.pfx_len < 256 || !grp.pfx_kc || !grp.pfx_vc || !score) return false;
    if ((uintptr_t(score) & 15u) != 0u || (uintptr_t(grp.pfx_kc) & 15u) != 0u || (uintptr_t(grp.pfx_vc) & 15u) != 0u)
        return false;
    const size_t rs = grp.rs ? grp.rs : size_t(kv_heads) * 128u;
    if (!grp.f16) {
        if (!grp.pfx_ks || !grp.pfx_vs || (uintptr_t(grp.pfx_ks) & 7u) != 0u ||
            (uintptr_t(grp.pfx_vs) & 7u) != 0u || (rs & 127u) != 0u || rs < size_t(kv_heads) * 128u)
            return false;
    } else if (grp.rs && grp.rs != size_t(kv_heads) * 128u) {
        return false;
    }
    for (int r = 0; r < grp.n_rows; ++r) {
        if (!grp.q[r] || !grp.out[r] || (uintptr_t(grp.q[r]) & 15u) != 0u || (uintptr_t(grp.out[r]) & 7u) != 0u)
            return false;
    }
    int max_sfx_sized = 0;
    uint64_t covered[4] = {};
    for (int s = 0; s < grp.n_seqs; ++s) {
        if (grp.seq_tokens[s] < 1 || grp.seq_tokens[s] > 16 || grp.seq_row0[s] < 0 ||
            grp.seq_row0[s] + grp.seq_tokens[s] > grp.n_rows || !grp.at[s] || !grp.sfx_kc[s] || !grp.sfx_vc[s])
            return false;
        if ((uintptr_t(grp.sfx_kc[s]) & 15u) != 0u || (uintptr_t(grp.sfx_vc[s]) & 15u) != 0u) return false;
        if (!grp.f16) {
            if (!grp.sfx_ks[s] || !grp.sfx_vs[s] || (uintptr_t(grp.sfx_ks[s]) & 7u) != 0u ||
                (uintptr_t(grp.sfx_vs[s]) & 7u) != 0u)
                return false;
        }
        for (int t = 0; t < grp.seq_tokens[s]; ++t) {
            const int r = grp.seq_row0[s] + t;
            const uint64_t bit = uint64_t(1) << (r & 63);
            if ((covered[r >> 6] & bit) != 0u) return false;
            covered[r >> 6] |= bit;
        }
        max_sfx_sized = std::max(max_sfx_sized, grp.seq_sfx_sized[s]);
    }
    for (int w = 0; w < 4; ++w) {
        const int rem = grp.n_rows - w * 64;
        const uint64_t expect = (rem <= 0) ? uint64_t(0)
                                           : (rem >= 64 ? ~uint64_t(0) : ((uint64_t(1) << rem) - 1u));
        if (covered[w] != expect) return false;
    }

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(score);
    const uintptr_t aligned_addr = (base_addr + 255u) & ~uintptr_t(255u);
    const size_t pad_bytes = aligned_addr - base_addr;
    const size_t desc_bytes = (sizeof(MuseCascadeDevDesc) + 255u) & ~size_t(255u);
    const size_t header_floats = (pad_bytes + desc_bytes) / sizeof(float);
    if (score_floats <= header_floats) return false;
    const size_t rem_floats = score_floats - header_floats;
    float* const part_base = score + header_floats;

    int sk_sfx = (max_sfx_sized > 2048) ? std::clamp((max_sfx_sized + 1023) / 1024, 1, 16) : 1;
    const size_t per_split_floats = size_t(grp.n_rows) * size_t(n_head) * 130u;
    if (per_split_floats == 0) return false;
    const int max_total_splits = (int) std::min<size_t>(64u, rem_floats / per_split_floats);
    if (max_total_splits < 2) return false;
    if (sk_sfx >= max_total_splits) sk_sfx = std::max(1, max_total_splits - 1);
    const int max_sk_mem = std::max(1, max_total_splits - sk_sfx);

    const int sm_count = cascade_device_sm_count();
    const int n_row_groups = (grp.n_rows + 7) / 8;
    const int base = std::max(1, n_row_groups * kv_heads);
    const int max_by_keys = (grp.pfx_len >= 4096)
                                ? (int) std::max<int64_t>(1, (grp.pfx_len + 511) / 512)
                                : (int) std::max<int64_t>(1, (grp.pfx_len + 255) / 256);
    const int cap_sk = std::min(max_sk_mem, max_by_keys);
    int sk_pfx = std::clamp(sm_count / base, 1, cap_sk);
    if (grp.pfx_len >= 4096 && base * sk_pfx < sm_count && sk_pfx < cap_sk) {
        const int up = std::min(cap_sk, (sm_count + base - 1) / base);
        if (base * up <= sm_count) sk_pfx = up;
    }
    if (grp.pfx_len >= 16384 && sk_pfx < cap_sk && muse_cascade_wave_align_enabled()) {
        const int max_by_2k = (int) std::max<int64_t>(1, (grp.pfx_len + 2047) / 2048);
        const int wcap = std::min(cap_sk, max_by_2k);
        const int64_t init_ctas = int64_t(base) * sk_pfx;
        const int64_t init_waves = (init_ctas + sm_count - 1) / sm_count;
        if (init_ctas < init_waves * sm_count) {
            const int64_t max_waves = std::max<int64_t>(2, std::min<int64_t>(4, init_waves * 2));
            int best_k = sk_pfx;
            int64_t best_ctas = init_ctas;
            int64_t best_waves = init_waves;
            for (int k = sk_pfx + 1; k <= wcap && int64_t(base) * k <= max_waves * int64_t(sm_count); ++k) {
                const int64_t ctas = int64_t(base) * k;
                const int64_t waves = (ctas + sm_count - 1) / sm_count;
                if (ctas * best_waves > best_ctas * waves) {
                    best_k = k;
                    best_ctas = ctas;
                    best_waves = waves;
                }
            }
            const bool best_full = (best_ctas == best_waves * sm_count);
            if (best_k != sk_pfx && (best_full || (10 * best_ctas * init_waves >= 11 * init_ctas * best_waves))) {
                sk_pfx = best_k;
            }
        }
    }

    const int total_splits = sk_pfx + sk_sfx;
    const size_t per_row_floats = ((size_t(n_head) * size_t(total_splits) * 130u + 3u) / 4u) * 4u;
    if (per_row_floats * size_t(grp.n_rows) > rem_floats) return false;

    grp.sk_pfx = sk_pfx;
    grp.sk_sfx = sk_sfx;
    grp.d_desc = reinterpret_cast<void*>(aligned_addr);
    for (int r = 0; r < grp.n_rows; ++r) {
        grp.part[r] = part_base + size_t(r) * per_row_floats;
    }
    return true;
}

void muse_cascade_group_run(const MuseCascadeGroup& grp, int dim, int n_head, int kv_heads, float scale, void* stream) {
    (void) dim;
    if (!grp.d_desc || grp.n_rows < 2 || grp.n_rows > MuseCascadeGroup::kMaxRows || grp.n_seqs < 1 ||
        grp.n_seqs > MuseCascadeGroup::kMaxRows) {
        return;
    }
    const int n_row_groups = (grp.n_rows + 7) / 8;
    const float scale_log2 = scale * 1.44269504f;
    const cudaStream_t s = cs(stream);

    upload_muse_cascade_desc(grp.d_desc, grp, s);
    const auto* const d_desc = static_cast<const MuseCascadeDevDesc*>(grp.d_desc);

    MuseCascadePfxArgs pfx_a{};
    pfx_a.desc = d_desc;
    pfx_a.pfx_kc = grp.pfx_kc;
    pfx_a.pfx_ks = grp.pfx_ks;
    pfx_a.pfx_vc = grp.pfx_vc;
    pfx_a.pfx_vs = grp.pfx_vs;
    pfx_a.pfx_len = (long long) grp.pfx_len;
    pfx_a.rs = grp.rs;
    pfx_a.n_rows = grp.n_rows;
    pfx_a.sk_pfx = grp.sk_pfx;
    pfx_a.sk_sfx = grp.sk_sfx;
    pfx_a.n_row_groups = n_row_groups;

    int max_row_tiles = 1;
    for (int s_idx = 0; s_idx < grp.n_seqs; ++s_idx) {
        max_row_tiles = std::max(max_row_tiles, (grp.seq_tokens[s_idx] + 7) / 8);
    }
    MuseCascadeSfxArgs sfx_a{};
    sfx_a.desc = d_desc;
    sfx_a.pfx_len = (long long) grp.pfx_len;
    sfx_a.rs = grp.rs;
    sfx_a.n_seqs = grp.n_seqs;
    sfx_a.sk_pfx = grp.sk_pfx;
    sfx_a.sk_sfx = grp.sk_sfx;
    sfx_a.max_row_tiles = max_row_tiles;

    MuseCascadeJoinArgs join_a{};
    join_a.desc = d_desc;
    join_a.total_splits = grp.sk_pfx + grp.sk_sfx;

    const dim3 pfx_grid{static_cast<unsigned>(grp.sk_pfx * n_row_groups), static_cast<unsigned>(kv_heads), 1u};
    const dim3 sfx_grid{static_cast<unsigned>(grp.sk_sfx), static_cast<unsigned>(kv_heads),
                        static_cast<unsigned>(grp.n_seqs * max_row_tiles)};
    const dim3 join_grid{static_cast<unsigned>(n_head), static_cast<unsigned>(grp.n_rows), 1u};

    if (grp.f16) {
        muse_cascade_pfx_g16_kernel<false><<<pfx_grid, FDEC128_WARPS * WARP, 0, s>>>(
            pfx_a, n_head, kv_heads, scale_log2);
        muse_cascade_sfx_g16_kernel<false><<<sfx_grid, FDEC128_WARPS * WARP, 0, s>>>(
            sfx_a, n_head, kv_heads, scale_log2);
    } else {
        muse_cascade_pfx_g16_kernel<true><<<pfx_grid, FDEC128_WARPS * WARP, 0, s>>>(
            pfx_a, n_head, kv_heads, scale_log2);
        muse_cascade_sfx_g16_kernel<true><<<sfx_grid, FDEC128_WARPS * WARP, 0, s>>>(
            sfx_a, n_head, kv_heads, scale_log2);
    }
    muse_cascade_join_g16_kernel<<<join_grid, 128, 0, s>>>(join_a, n_head);
}

}  // namespace strata::poly

#endif  // STRATA_POLY_MUSE_CUDA_KERNELS
