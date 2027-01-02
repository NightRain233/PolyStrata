// src/poly/muse_nvfp4_d128_sm120.cu - Blackwell sm_120a native mxf4nvf4 2-term FP4 QK +
// FP16-acc PV prefill kernel for Muse-Glimmer NVFP4-G16 D=128 (G=16, kKeys=64, 8 warps,
// double-buffered raw K/V/scales + vs_h, 51,200 B dynamic SMEM, zero ks_h unpack).
//
// Compiled exclusively on _strata_poly_sm120_archs (120a-real / 121a-real); on non-SM120 or
// CUDA < 12.8 builds, compiles cleanly as zero-overhead stubs returning false.
#if defined(STRATA_NO_GPU) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || \
    defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

#include "muse_nvfp4_d128_sm120.hpp"

#elif defined(STRATA_POLY_NO_MUSE_FATTN_MXF4QK_SM120)

#include "muse_nvfp4_d128_sm120.hpp"

namespace strata::poly::muse_nvfp4_d128_sm120 {

bool fattn_2seg_enabled() noexcept { return false; }

bool try_fattn_2seg(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
                    int64_t, int64_t, int, float*, size_t, float*, int, int, int, float,
                    void*, int* out_sk) {
    if (out_sk) *out_sk = 1;
    return false;
}

}  // namespace strata::poly::muse_nvfp4_d128_sm120

#else  // CUDA target with sm_120a enabled

#include <cuda_runtime.h>

#if !defined(CUDART_VERSION) || CUDART_VERSION < 12080

#include "muse_nvfp4_d128_sm120.hpp"

namespace strata::poly::muse_nvfp4_d128_sm120 {

bool fattn_2seg_enabled() noexcept { return false; }

bool try_fattn_2seg(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
                    int64_t, int64_t, int, float*, size_t, float*, int, int, int, float,
                    void*, int* out_sk) {
    if (out_sk) *out_sk = 1;
    return false;
}

}  // namespace strata::poly::muse_nvfp4_d128_sm120

#else  // CUDA >= 12.8 && !STRATA_POLY_NO_MUSE_FATTN_MXF4QK_SM120

#include "muse_nvfp4_d128_sm120.hpp"
#include "cuda_tier_query.hpp"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace strata::poly::muse_nvfp4_d128_sm120 {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = 256;
constexpr int kDim = 128;
constexpr int kKeys = 64;
constexpr int kRbuf = 2;
constexpr int kVbuf = 2;
constexpr size_t kNv4HeadBytes = 72u;
constexpr float kLog2e = 1.4426950408889634f;

constexpr int kKB = kKeys * 64;                      //  4,096 B
constexpr int kKSB = kKeys * 8;                      //    512 B
constexpr int kVB = kKeys * 256;                     // 16,384 B
constexpr int kRawKOff = 0;                          //      0 B
constexpr int kRawVOff = kRawKOff + kRbuf * kKB;     //  8,192 B
constexpr int kRawKsOff = kRawVOff + kRbuf * kKB;    // 16,384 B
constexpr int kRawVsOff = kRawKsOff + kRbuf * kKSB;  // 17,408 B
constexpr int kVsHOff = kRawVsOff + kRbuf * kKSB;    // 18,432 B
constexpr size_t kSmemBytes = size_t(kVsHOff + kVbuf * kVB);  // 51,200 B

static_assert(kSmemBytes == 51200u, "fattn mxf4qk dynamic SMEM must equal 51,200 B");
static_assert(size_t(kWarps * 2368) <= kSmemBytes, "Q prologue overlay must fit inside dynamic SMEM");

std::atomic<int> g_sm120_ready_state[64];  // 0 = unknown, 1 = ready, -1 = unsupported
std::mutex g_sm120_ready_mu;

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

bool is_capture_error(cudaError_t e) noexcept {
    return e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureInvalidated ||
           e == cudaErrorStreamCaptureImplicit || e == cudaErrorStreamCaptureIsolation;
}

int device_sm_count(int dev) noexcept {
    static std::atomic<int> sm_cache[64];
    if (dev < 0 || dev >= 64) return 64;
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

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_ca_8(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(ok ? 8 : 0)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kAhead>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kAhead) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* ptr, bool trans) {
    const unsigned a = smem_addr(ptr);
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

__device__ __forceinline__ void mma16816_f16_2(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_bits(uint32_t b) {
    const uint32_t sel = ((b & 7u) << 4) | (((b >> 4) & 7u) << 12);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
}

__device__ __forceinline__ uint32_t sanitize_ue4m3x4(uint32_t s) {
    const uint32_t neg = s & 0x80808080u;
    const uint32_t nan7f = ((s & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
    return s & ~(((neg | nan7f) >> 7) * 0xFFu);
}

__device__ __forceinline__ __half2 ue4m3_to_h2(uint8_t sb) {
    const uint32_t clean = (sb < 0x7Fu) ? static_cast<uint32_t>(sb) : 0u;
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(clean), __NV_E4M3);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&hr);
    return __half2half2(__low2half(h2));
}

__device__ __forceinline__ uint4 dequant_nvfp4x8_to_h2x4(uint32_t packed4, uint8_t sb) {
    const __half2 sc = ue4m3_to_h2(sb);
    const uint32_t b0 = e2m1x2_to_f16x2_bits(packed4 & 0xFFu);
    const uint32_t b1 = e2m1x2_to_f16x2_bits((packed4 >> 8) & 0xFFu);
    const uint32_t b2 = e2m1x2_to_f16x2_bits((packed4 >> 16) & 0xFFu);
    const uint32_t b3 = e2m1x2_to_f16x2_bits(packed4 >> 24);
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&b0), sc);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&b1), sc);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&b2), sc);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&b3), sc);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ float e2m1_val(unsigned code) {
    const unsigned m = code & 7u;
    const float mag = (m < 2u) ? (0.5f * static_cast<float>(m))
                               : (static_cast<float>(2u + (m & 1u)) * static_cast<float>(1u << (m >> 1)) * 0.25f);
    return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ float ue4m3_val(uint8_t s) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3)));
}

// Quantize one 16-element group v[0..15] into one NVFP4 term and subtract in place for term 2.
__device__ __forceinline__ void quant_term16_adj(float (&v)[16], float g_r,
                                                 uint32_t& c_lo, uint32_t& c_hi, uint32_t& d_byte) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    uint8_t d = 0u;
    if (g_r > 0.0f) {
        d = static_cast<uint8_t>(__nv_cvt_float_to_fp8(amax / (6.0f * g_r), __NV_SATFINITE, __NV_E4M3));
        if (d >= 0x7Fu) d = 0x7Eu;
    }
    d_byte = static_cast<uint32_t>(d);
    const float step = ue4m3_val(d) * g_r;
    const float inv = (step > 0.0f) ? (1.0f / step) : 0.0f;
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t b0 = 0u, b1 = 0u;
        if (step > 0.0f) {
            b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
                make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest));
            if ((b0 & 0x07u) == 0u) b0 &= 0xF0u;
            if ((b0 & 0x70u) == 0u) b0 &= 0x0Fu;
            b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
                make_float2(v[8 + 2 * j] * inv, v[8 + 2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest));
            if ((b1 & 0x07u) == 0u) b1 &= 0xF0u;
            if ((b1 & 0x70u) == 0u) b1 &= 0x0Fu;
        }
        lo |= static_cast<uint32_t>(b0) << (j * 8);
        hi |= static_cast<uint32_t>(b1) << (j * 8);
        v[2 * j] -= e2m1_val(b0 & 15u) * step;
        v[2 * j + 1] -= e2m1_val(b0 >> 4) * step;
        v[8 + 2 * j] -= e2m1_val(b1 & 15u) * step;
        v[8 + 2 * j + 1] -= e2m1_val(b1 >> 4) * step;
    }
    c_lo = lo;
    c_hi = hi;
}

__device__ __forceinline__ int swz_k64(int row, int c16) {
    return (row << 6) + ((c16 ^ (row & 3)) << 4);
}

#endif  // __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL

__global__ void __launch_bounds__(kThreads, 1)
fattn_nvfp4_d128_2seg_mxf4qk_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ pfx_k, const uint8_t* __restrict__ pfx_v,
    const uint8_t* __restrict__ sfx_k, const uint8_t* __restrict__ sfx_v,
    float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int n_splits, int row_tiles, long long pfx_len) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const int split_idx = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int rt = (row_tiles - 1) - int(blockIdx.z);
    const int tok_off = rt * kWarps;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = tok_off + w;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long hi = pos + min(rows, tok_off + kWarps);
    const long long total_blks = max(0LL, (hi + kKeys - 1) / kKeys);
    const long long blk_lo = (total_blks * split_idx) / n_splits;
    const long long blk_hi = (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tok < rows && tig == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float* pb = part + ((size_t(tok) * size_t(n_head) + size_t(head[i])) * size_t(n_splits) +
                                    size_t(split_idx)) *
                                       130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* raw_k = sm + kRawKOff;
    uint8_t* raw_v = sm + kRawVOff;
    uint8_t* raw_ks = sm + kRawKsOff;
    uint8_t* raw_vs = sm + kRawVsOff;
    uint8_t* vs_h = sm + kVsHOff;

    // Prologue: quantize each warp's Q token (16 heads x 128 dims) into 2-term NVFP4 overlaid on sm[0..18944),
    // then preload into registers before __syncthreads() releases sm[] for double-buffered KV staging.
    uint32_t qa_r[2][2][4];
    uint32_t sfa_r[2][2];
    float qdown0 = 0.0f, qdown1 = 0.0f;
    const int a_mat = lane >> 3;
    const int a_row = (lane & 7) + ((a_mat & 1) << 3);
    const int a_sub = a_mat >> 1;
    const int q_sc_row = gid + ((tig & 1) << 3);
    const int k_ld_row = (lane & 7) + ((a_mat >> 1) << 3);
    const int k_ld_sub = (a_mat & 1);
    {
        const int grp = lane & 7;
        const int sub_r = lane >> 3;
        uint8_t* qc0 = sm + w * 2368;
        uint8_t* qc1 = qc0 + 1024;
        uint32_t* qs_base = reinterpret_cast<uint32_t*>(qc1 + 1024);
        float* qg_base = reinterpret_cast<float*>(qs_base + 64);
#pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 4) {
            const int r = r0 + sub_r;
            float v[16];
            float amax = 0.0f;
            if (tok < rows) {
                const float4* p4 = reinterpret_cast<const float4*>(
                    q + (size_t(tok) * size_t(n_head) + size_t(g * 16 + r)) * kDim + grp * 16);
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const float4 t4 = p4[qi];
                    v[4 * qi + 0] = t4.x;
                    v[4 * qi + 1] = t4.y;
                    v[4 * qi + 2] = t4.z;
                    v[4 * qi + 3] = t4.w;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t4.x), fabsf(t4.y)), fmaxf(fabsf(t4.z), fabsf(t4.w))));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = 0.0f;
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float g_r = (amax < 7.88860905e-31f) ? 0.0f : (amax / (6.0f * 448.0f));
            if (grp == 0) qg_base[r] = g_r * scale_log2;
            const int swz_off = swz_k64(r, grp >> 1) + ((grp & 1) << 3);
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                uint32_t c_lo, c_hi, d_byte;
                quant_term16_adj(v, g_r, c_lo, c_hi, d_byte);
                *reinterpret_cast<uint2*>((tm == 0 ? qc0 : qc1) + swz_off) = make_uint2(c_lo, c_hi);
                const uint32_t s0 = d_byte;
                const uint32_t s1 = __shfl_xor_sync(0xffffffffu, d_byte, 1);
                const uint32_t s2 = __shfl_xor_sync(0xffffffffu, d_byte, 2);
                const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s1, 2);
                if ((grp & 3) == 0) {
                    qs_base[(tm * 2 + (grp >> 2)) * 16 + r] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
            }
        }
        __syncwarp();
        qdown0 = qg_base[gid];
        qdown1 = qg_base[gid + 8];
#pragma unroll
        for (int k64 = 0; k64 < 2; ++k64) {
            ldmatrix_x4(qa_r[0][k64], qc0 + swz_k64(a_row, 2 * k64 + a_sub), false);
            ldmatrix_x4(qa_r[1][k64], qc1 + swz_k64(a_row, 2 * k64 + a_sub), false);
            sfa_r[0][k64] = qs_base[k64 * 16 + q_sc_row];
            sfa_r[1][k64] = qs_base[32 + k64 * 16 + q_sc_row];
        }
    }
    __syncthreads();  // sm[] fully free for KV buffers

    // Persistent FP32 accumulators (per-tile FP16 PV scaled by 2^-2 then *4 avoids overflow & tail drop).
    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        o[n][0] = 0.0f;
        o[n][1] = 0.0f;
        o[n][2] = 0.0f;
        o[n][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const long long k_lo = blk_lo * kKeys;
    const long long k_hi = min(hi, blk_hi * kKeys);
    const long long n_tiles = blk_hi - blk_lo;
    const long long own = pos + tok;
    const long long eff_hi = (tok < rows) ? min(own, k_hi - 1) : -1LL;

    const auto fetch_raw = [&](int rst, long long k0) {
        uint8_t* rk = raw_k + rst * kKB;
        uint8_t* rv = raw_v + rst * kKB;
        uint8_t* rks = raw_ks + rst * kKSB;
        uint8_t* rvs = raw_vs + rst * kKSB;
#pragma unroll 1
        for (int i = tid; i < kKeys * 8; i += kThreads) {
            const int r = i >> 3;
            const size_t off = size_t(i & 7) * 8u;
            const long long key = k0 + r;
            const bool ok = (key >= 0 && key < k_hi);
            const bool in_pfx = ok && (pfx_len > 0) && (key < pfx_len);
            const size_t row_idx = ok ? size_t(in_pfx ? key : (key - pfx_len)) : 0u;
            const size_t ho = ok ? (row_idx * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes : 0u;
            const uint8_t* k_base = in_pfx ? pfx_k : sfx_k;
            const uint8_t* v_base = in_pfx ? pfx_v : sfx_v;
            cp_async_ca_8(rk + swz_k64(r, int(off >> 4)) + (off & 8u), k_base + (ok ? ho + off : 0u), ok);
            cp_async_ca_8(rv + r * 64 + off, v_base + (ok ? ho + off : 0u), ok);
        }
        if (tid < kKeys) {
            const long long skey = k0 + tid;
            const bool kok = (skey >= 0 && skey < k_hi);
            const bool kin_pfx = kok && (pfx_len > 0) && (skey < pfx_len);
            const size_t krow = kok ? size_t(kin_pfx ? skey : (skey - pfx_len)) : 0u;
            const size_t so = kok ? (krow * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes + 64u : 0u;
            const uint8_t* ks_base = kin_pfx ? pfx_k : sfx_k;
            const uint8_t* vs_base = kin_pfx ? pfx_v : sfx_v;
            cp_async_ca_8(rks + tid * 8, ks_base + so, kok);
            cp_async_ca_8(rvs + tid * 8, vs_base + so, kok);
        }
        cp_async_commit();
    };

    const auto unpack_v = [&](int rst, int vst) {
        const uint8_t* rv = raw_v + rst * kKB;
        const uint8_t* rvs = raw_vs + rst * kKSB;
        uint8_t* vh = vs_h + vst * kVB;
#pragma unroll 1
        for (int i = tid; i < kKeys * 16; i += kThreads) {
            const int r = i >> 4, ch16 = i & 15;
            const uint32_t vp = *reinterpret_cast<const uint32_t*>(rv + r * 64 + (ch16 << 2));
            *reinterpret_cast<uint4*>(vh + r * 256 + ((ch16 ^ (r & 7)) << 4)) =
                dequant_nvfp4x8_to_h2x4(vp, rvs[r * 8 + (ch16 >> 1)]);
        }
    };

    if (n_tiles > 0) {
        constexpr int kNp = kKeys / 16;  // 4
        int issued = 0;
        fetch_raw(0, k_lo);
        ++issued;

        for (long long ti = 0; ti < n_tiles; ++ti) {
            const long long k0 = k_lo + ti * kKeys;
            const int st = int(ti & 1);
            if (issued < n_tiles) {
                fetch_raw(st ^ 1, k_lo + static_cast<long long>(issued) * kKeys);
                ++issued;
            }
            const int pending = issued - int(ti) - 1;
            if (pending >= 1) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();
            unpack_v(st, st);
            __syncthreads();

            const uint8_t* rk = raw_k + st * kKB;
            const uint8_t* rks = raw_ks + st * kKSB;
            const uint8_t* vh = vs_h + st * kVB;

            if (tok < rows && k0 <= eff_hi) {
                float s[kNp * 2][4];
#pragma unroll
                for (int n = 0; n < kNp * 2; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
                for (int k64 = 0; k64 < 2; ++k64) {
#pragma unroll
                    for (int np = 0; np < kNp; ++np) {
                        const int kr = np * 16;
                        uint32_t kb[4];
                        ldmatrix_x4(kb, rk + swz_k64(kr + k_ld_row, 2 * k64 + k_ld_sub), false);
                        const uint32_t sfb0 =
                            sanitize_ue4m3x4(*reinterpret_cast<const uint32_t*>(rks + (kr + gid) * 8 + k64 * 4));
                        const uint32_t sfb1 =
                            sanitize_ue4m3x4(*reinterpret_cast<const uint32_t*>(rks + (kr + gid + 8) * 8 + k64 * 4));
                        mma_nvfp4_m16n8k64(s[2 * np + 0], qa_r[0][k64], kb[0], kb[1], sfa_r[0][k64], sfb0);
                        mma_nvfp4_m16n8k64(s[2 * np + 1], qa_r[0][k64], kb[2], kb[3], sfa_r[0][k64], sfb1);
                        mma_nvfp4_m16n8k64(s[2 * np + 0], qa_r[1][k64], kb[0], kb[1], sfa_r[1][k64], sfb0);
                        mma_nvfp4_m16n8k64(s[2 * np + 1], qa_r[1][k64], kb[2], kb[3], sfa_r[1][k64], sfb1);
                    }
                }

                const bool interior = (k0 + kKeys - 1 <= eff_hi);
                const int vhi = interior ? (kKeys - 1) : int(eff_hi - k0);
                float bm0 = -INFINITY, bm1 = -INFINITY;
#pragma unroll
                for (int n = 0; n < kNp * 2; ++n) {
                    if (!interior) {
                        const int c0 = 8 * n + 2 * tig;
                        if (c0 > vhi) {
                            s[n][0] = -INFINITY;
                            s[n][2] = -INFINITY;
                        }
                        if (c0 + 1 > vhi) {
                            s[n][1] = -INFINITY;
                            s[n][3] = -INFINITY;
                        }
                    }
                    bm0 = fmaxf(bm0, fmaxf(s[n][0], s[n][1]));
                    bm1 = fmaxf(bm1, fmaxf(s[n][2], s[n][3]));
                }
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));
                if (bm0 != -INFINITY) bm0 *= qdown0;
                if (bm1 != -INFINITY) bm1 *= qdown1;

                // Rescale persistent FP32 accumulators; compute per-tile FP16 PV shifted by -2.0 (1/4) so even
                // 64 identical max-finite NVFP4 V=+/-2688 keys sum to 43,008 <= 65,504 in FP16.
                const float nm0 = fmaxf(m0, bm0);
                const float nm1 = fmaxf(m1, bm1);
                const float al0 = (m0 == -INFINITY || nm0 == -INFINITY) ? 0.0f : fast_exp2(m0 - nm0);
                const float al1 = (m1 == -INFINITY || nm1 == -INFINITY) ? 0.0f : fast_exp2(m1 - nm1);
                m0 = nm0;
                m1 = nm1;
                if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        o[n][0] *= al0;
                        o[n][1] *= al0;
                        o[n][2] *= al1;
                        o[n][3] *= al1;
                    }
                }
                l0 *= al0;
                l1 *= al1;

                if (nm0 != -INFINITY || nm1 != -INFINITY) {
                    const float shift0 = (nm0 == -INFINITY) ? 0.0f : (nm0 + 2.0f);
                    const float shift1 = (nm1 == -INFINITY) ? 0.0f : (nm1 + 2.0f);
                    uint32_t pa[kNp][4];
                    float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
                    for (int k = 0; k < kNp; ++k) {
                        const float e00 =
                            (s[2 * k][0] == -INFINITY) ? 0.0f : fast_exp2(fmaf(s[2 * k][0], qdown0, -shift0));
                        const float e01 =
                            (s[2 * k][1] == -INFINITY) ? 0.0f : fast_exp2(fmaf(s[2 * k][1], qdown0, -shift0));
                        const float e02 =
                            (s[2 * k][2] == -INFINITY) ? 0.0f : fast_exp2(fmaf(s[2 * k][2], qdown1, -shift1));
                        const float e03 =
                            (s[2 * k][3] == -INFINITY) ? 0.0f : fast_exp2(fmaf(s[2 * k][3], qdown1, -shift1));
                        const float e10 =
                            (s[2 * k + 1][0] == -INFINITY) ? 0.0f : fast_exp2(fmaf(s[2 * k + 1][0], qdown0, -shift0));
                        const float e11 =
                            (s[2 * k + 1][1] == -INFINITY) ? 0.0f : fast_exp2(fmaf(s[2 * k + 1][1], qdown0, -shift0));
                        const float e12 =
                            (s[2 * k + 1][2] == -INFINITY) ? 0.0f : fast_exp2(fmaf(s[2 * k + 1][2], qdown1, -shift1));
                        const float e13 =
                            (s[2 * k + 1][3] == -INFINITY) ? 0.0f : fast_exp2(fmaf(s[2 * k + 1][3], qdown1, -shift1));
                        bl0 += e00 + e01 + e10 + e11;
                        bl1 += e02 + e03 + e12 + e13;
                        pa[k][0] = half2_bits(e00, e01);
                        pa[k][1] = half2_bits(e02, e03);
                        pa[k][2] = half2_bits(e10, e11);
                        pa[k][3] = half2_bits(e12, e13);
                    }
                    l0 = fmaf(4.0f, bl0, l0);
                    l1 = fmaf(4.0f, bl1, l1);

#pragma unroll
                    for (int nb = 0; nb < 16; nb += 2) {
                        uint32_t acc0[2] = {0u, 0u}, acc1[2] = {0u, 0u};
                        const int ch16 = nb + (lane >> 4);
#pragma unroll
                        for (int k = 0; k < kNp; ++k) {
                            const int v_row = 16 * k + (lane & 7) + (((lane >> 3) & 1) << 3);
                            uint32_t b[4];
                            ldmatrix_x4(b, vh + v_row * 256 + ((ch16 ^ (v_row & 7)) << 4), true);
                            mma16816_f16_2(acc0, pa[k], b[0], b[1]);
                            mma16816_f16_2(acc1, pa[k], b[2], b[3]);
                        }
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc0[0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc0[1]));
                        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&acc1[0]));
                        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&acc1[1]));
                        o[nb][0] = fmaf(4.0f, f0.x, o[nb][0]);
                        o[nb][1] = fmaf(4.0f, f0.y, o[nb][1]);
                        o[nb][2] = fmaf(4.0f, f1.x, o[nb][2]);
                        o[nb][3] = fmaf(4.0f, f1.y, o[nb][3]);
                        o[nb + 1][0] = fmaf(4.0f, f2.x, o[nb + 1][0]);
                        o[nb + 1][1] = fmaf(4.0f, f2.y, o[nb + 1][1]);
                        o[nb + 1][2] = fmaf(4.0f, f3.x, o[nb + 1][2]);
                        o[nb + 1][3] = fmaf(4.0f, f3.y, o[nb + 1][3]);
                    }
                }
            }
            // CTA-uniform barrier ensures all warps finish reading raw_k[st]/raw_ks[st] before next fetch reuses st.
            if (ti + 1 < n_tiles) __syncthreads();
        }
    }

    if (tok < rows) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        if (n_splits == 1) {
            const float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            const float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* y0 = out + (size_t(tok) * size_t(n_head) + size_t(head[0])) * kDim + 2 * tig;
            float* y1 = out + (size_t(tok) * size_t(n_head) + size_t(head[1])) * kDim + 2 * tig;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(y0 + 8 * n) = make_float2(o[n][0] * il0, o[n][1] * il0);
                *reinterpret_cast<float2*>(y1 + 8 * n) = make_float2(o[n][2] * il1, o[n][3] * il1);
            }
        } else {
            float* pb0 = part + ((size_t(tok) * size_t(n_head) + size_t(head[0])) * size_t(n_splits) +
                                 size_t(split_idx)) *
                                    130u;
            float* pb1 = part + ((size_t(tok) * size_t(n_head) + size_t(head[1])) * size_t(n_splits) +
                                 size_t(split_idx)) *
                                    130u;
            if (m0 != -INFINITY) {
                float* py0 = pb0 + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(py0 + 8 * n) = make_float2(o[n][0], o[n][1]);
                }
            }
            if (m1 != -INFINITY) {
                float* py1 = pb1 + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(py1 + 8 * n) = make_float2(o[n][2], o[n][3]);
                }
            }
            if (tig == 0) {
                pb0[128] = m0;
                pb0[129] = (m0 == -INFINITY) ? 0.0f : l0;
                pb1[128] = m1;
                pb1[129] = (m1 == -INFINITY) ? 0.0f : l1;
            }
        }
    }
#else
    (void) q; (void) pfx_k; (void) pfx_v; (void) sfx_k; (void) sfx_v; (void) part; (void) out;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2;
    (void) n_splits; (void) row_tiles; (void) pfx_len;
    __trap();
#endif
}

__global__ void muse_nvfp4_d128_sm120_probe_kernel(int* out) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    *out = 1;
#else
    *out = 0;
#endif
}

bool ensure_sm120_ready(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 64) return false;
    const bool pending = (cudaPeekAtLastError() != cudaSuccess);
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != dev) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }

    int cur = g_sm120_ready_state[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;

    if (pending) return false;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }

    std::lock_guard<std::mutex> lk(g_sm120_ready_mu);
    cur = g_sm120_ready_state[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;

    int maj = 0, min = 0;
    const cudaError_t e_maj = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    const cudaError_t e_min =
        (e_maj == cudaSuccess) ? cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) : e_maj;
    if (is_capture_error(e_maj) || is_capture_error(e_min)) {
        (void) cudaGetLastError();
        return false;
    }
    if (e_maj != cudaSuccess || e_min != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (maj != 12 || (min != 0 && min != 1)) {
        g_sm120_ready_state[dev].store(-1, std::memory_order_release);
        return false;
    }

    const void* const kfn = reinterpret_cast<const void*>(fattn_nvfp4_d128_2seg_mxf4qk_kernel);
    const void* const all_fns[2] = {
        kfn,
        reinterpret_cast<const void*>(muse_nvfp4_d128_sm120_probe_kernel),
    };
    for (const void* fn : all_fns) {
        cudaFuncAttributes fa{};
        const cudaError_t ef = cudaFuncGetAttributes(&fa, fn);
        if (is_capture_error(ef)) {
            (void) cudaGetLastError();
            return false;
        }
        if (ef != cudaSuccess || fa.ptxVersion < 120 || fa.binaryVersion < 120) {
            (void) cudaGetLastError();
            g_sm120_ready_state[dev].store(-1, std::memory_order_release);
            return false;
        }
    }

    const cudaError_t es = cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmemBytes));
    if (is_capture_error(es)) {
        (void) cudaGetLastError();
        return false;
    }
    if (es != cudaSuccess) {
        (void) cudaGetLastError();
        g_sm120_ready_state[dev].store(-1, std::memory_order_release);
        return false;
    }

    // Confirm the loaded cubin was compiled with sm_120a/sm_121a arch-accelerated feature macros.
    int* d = nullptr;
    const cudaError_t em = cudaMalloc(&d, sizeof(int));
    if (em != cudaSuccess) {
        (void) cudaGetLastError();
        if (!is_capture_error(em) && em != cudaErrorMemoryAllocation) {
            g_sm120_ready_state[dev].store(-1, std::memory_order_release);
        }
        return false;
    }
    int h = 0;
    muse_nvfp4_d128_sm120_probe_kernel<<<1, 1, 0, st>>>(d);
    cudaError_t probe_err = cudaGetLastError();
    if (probe_err == cudaSuccess) probe_err = cudaMemcpyAsync(&h, d, sizeof(int), cudaMemcpyDeviceToHost, st);
    if (probe_err == cudaSuccess) probe_err = cudaStreamSynchronize(st);
    (void) cudaFree(d);
    (void) cudaGetLastError();

    if (probe_err != cudaSuccess) {
        if (!is_capture_error(probe_err) && probe_err != cudaErrorMemoryAllocation) {
            g_sm120_ready_state[dev].store(-1, std::memory_order_release);
        }
        return false;
    }
    cur = (h == 1) ? 1 : -1;
    g_sm120_ready_state[dev].store(cur, std::memory_order_release);
    return h == 1;
}

}  // namespace

bool fattn_2seg_enabled() noexcept {
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return STRATA_CUDA_TIER_BOOL("muse_fattn_mxf4qk");
}

bool try_fattn_2seg(const float* q, const uint8_t* pfx_k, const uint8_t* pfx_v,
                    const uint8_t* sfx_k, const uint8_t* sfx_v,
                    int64_t pfx_len, int64_t pos, int rows,
                    float* score, size_t score_floats, float* out,
                    int dim, int n_head, int kv_heads, float scale,
                    void* stream, int* out_sk) {
    if (out_sk) *out_sk = 1;
    if (!fattn_2seg_enabled()) return false;

    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head || rows < 1 || pos < 0 || pfx_len < 0) return false;
    if (!q || !out || !sfx_k || !sfx_v) return false;
    if ((uintptr_t(q) & 15u) != 0u || (uintptr_t(out) & 7u) != 0u) return false;
    if (score && (uintptr_t(score) & 15u) != 0u) return false;
    if ((uintptr_t(sfx_k) & 7u) != 0u || (uintptr_t(sfx_v) & 7u) != 0u) return false;
    if (pfx_len > 0) {
        if (!pfx_k || !pfx_v || (uintptr_t(pfx_k) & 7u) != 0u || (uintptr_t(pfx_v) & 7u) != 0u) return false;
    }

    const int row_tiles = (rows + 7) / 8;
    if (kv_heads > 65535 || row_tiles > 65535) return false;

    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t st = cs(stream);
    if (!ensure_sm120_ready(dev, st)) return false;

    const int base_ctas = row_tiles * kv_heads;
    const int sm_count = device_sm_count(dev);
    const int64_t total_keys = pos + rows;
    int sk = 1;
    if (base_ctas < sm_count && total_keys >= 512 && score && (uintptr_t(score) & 15u) == 0u) {
        const size_t per_split_floats = size_t(rows) * size_t(n_head) * 130u;
        const int max_splits_from_score =
            (per_split_floats > 0) ? int(std::min<size_t>(128u, score_floats / per_split_floats)) : 0;
        const int max_by_keys = int(std::max<int64_t>(1, (total_keys + 255) / 256));
        const int cap = std::min(max_splits_from_score, max_by_keys);
        if (cap >= 2) {
            sk = std::clamp((sm_count + base_ctas - 1) / base_ctas, 1, cap);
        }
    }

    const float scale_log2 = scale * kLog2e;
    const dim3 grid{static_cast<unsigned>(sk), static_cast<unsigned>(kv_heads), static_cast<unsigned>(row_tiles)};
    fattn_nvfp4_d128_2seg_mxf4qk_kernel<<<grid, kThreads, kSmemBytes, st>>>(
        q, pfx_k, pfx_v, sfx_k, sfx_v, (sk > 1) ? score : nullptr, out, rows, n_head, kv_heads,
        static_cast<long long>(pos), scale_log2, sk, row_tiles, static_cast<long long>(pfx_len));
    if (cudaGetLastError() != cudaSuccess) return false;
    if (out_sk) *out_sk = sk;
    return true;
}

}  // namespace strata::poly::muse_nvfp4_d128_sm120

#endif  // CUDART_VERSION >= 12080
#endif  // !STRATA_POLY_NO_MUSE_FATTN_MXF4QK_SM120
