// src/poly/df2_sm120_ng.cuh - sm120-96g-linux DFlash2 non-GEMM hot-path kernels.
//
// Targets the four measured non-GEMM bottlenecks on RTX PRO 6000 Blackwell (sm_120a, 188 SMs) strictly when
// `sm120_96g_hw && cuda_detail::cuda_autotune_enabled() && !is_nv4 && st == cs` (+0 new env vars;
// STRATA_CUDA_AUTOTUNE=0 rolls back all four optimizations atomically to baseline):
//   1. attn_part_tc_c32_1iter_k + attn_merge_par8_k (PART_STRIDE=130, zero layout change):
//      chunk_tokens=32 -> 65 chunks x 4 tiles = 260 CTAs (vs 68 CTAs at chunk=128), single-iteration
//      kernel with no online-softmax loop/corr (REG:104 vs 164), 8-way parallel 1-pass merge (REG:39-40).
//      Measured Gate 0 (5L CUDA Graph): 85.07 -> 45.34 us/5L (warm PDL=1), 86.75 -> 44.98 us/5L (cold PDL=1).
//   2. topk_part_u64_b64_k (B=64, NT=128, K_LOC=16) + topk_merge_u64_k (NT=256), unpacked (cval, cidx):
//      ordered uint64 (value, ~idx) keys normalizing -0.0f -> +0.0f (exact better_cand semantics),
//      1 __syncthreads() per kernel (vs 32+33), 1.5+2.0 KiB SMEM (vs 35.9+33.9 KiB).
//      Guarded on __CUDACC_VER_MAJOR__ >= 13 (CUDA 12.8 spilled 16B stack; CUDA 13.0 is STACK:0 LOCAL:0).
//      Measured Gate 0: 26.73 -> 14.45-14.46 us/rd, mm=0 across adversarial ties/-0/+0/-INF/NaN.
//   3. conv_rms_quant_f4_512_k (NT=512, float4 vectorized, 1 float4/thread, REG:34 STACK:0):
//      Measured Gate 0 (10x/rd): 27.56 -> 20.70 us/rd (p0), h=0, xq=0, xn<=4.8e-7.
//   4. norm_rope_qk_save_spec_fused_k (REG:24-25 STACK:0):
//      stashes Block 1's first (B-1) rotated BF16 K and BF16 V rows inline, removing 5 launches/rd.
//      Measured Gate 0 (5x/rd): 8.42 -> 6.26 us/rd (p1) / 10.45 -> 6.27 us/rd (p0), bit-exact 0 diff.
//
// Unmeasured tiers (sm_89, sm_121, Windows WDDM, HIP, SYCL, Metal), NVFP4, B > 8, and non-main streams
// remain byte-identical on the original kernels.
#pragma once

#include "cuda_tier_query.hpp"

#if defined(STRATA_POLY_DF2_SM120_NG_IMPL) && defined(__CUDACC__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
#include "poly_pdl.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly::df2_sm120_ng {

inline constexpr int kHd = 128;
inline constexpr int kAttnChunkNg = 32;
inline constexpr int kMaxAttnChunksNg = 65;  // ceil((2047 + 8) / 32) = 65 -> covers up to 2080 keys
inline constexpr int kPartStride = 130;      // matches baseline part buffer layout (zero stride change)
inline constexpr int kTopK = 16;
inline constexpr int kTopBlocksNg = 64;

struct LaunchCounts {
    uint64_t attn = 0;
    uint64_t topk = 0;
    uint64_t conv_rms = 0;
    uint64_t norm_rope_fused = 0;
};

inline std::atomic<uint64_t>& attn_counter() noexcept { static std::atomic<uint64_t> c{0}; return c; }
inline std::atomic<uint64_t>& topk_counter() noexcept { static std::atomic<uint64_t> c{0}; return c; }
inline std::atomic<uint64_t>& conv_rms_counter() noexcept { static std::atomic<uint64_t> c{0}; return c; }
inline std::atomic<uint64_t>& norm_rope_fused_counter() noexcept { static std::atomic<uint64_t> c{0}; return c; }

inline LaunchCounts launch_counts_for_test() noexcept {
    LaunchCounts out;
    out.attn = attn_counter().load(std::memory_order_relaxed);
    out.topk = topk_counter().load(std::memory_order_relaxed);
    out.conv_rms = conv_rms_counter().load(std::memory_order_relaxed);
    out.norm_rope_fused = norm_rope_fused_counter().load(std::memory_order_relaxed);
    return out;
}

inline void reset_launch_counts_for_test() noexcept {
    attn_counter().store(0, std::memory_order_relaxed);
    topk_counter().store(0, std::memory_order_relaxed);
    conv_rms_counter().store(0, std::memory_order_relaxed);
    norm_rope_fused_counter().store(0, std::memory_order_relaxed);
}

template <typename Topo>
inline constexpr bool eligible_hw_pure(const Topo& topo) noexcept {
    return !topo.is_windows && !topo.is_wddm &&
           topo.sm_major == 12 && topo.sm_minor == 0 &&
           topo.total_vram_bytes >= (uint64_t(80) << 30);
}

inline int attn_n_chunks_for(int win, int ring_slots, int n_blk) noexcept {
    const int max_keys = (win > 0 ? win : ring_slots) + n_blk;
    if (max_keys <= 0) return 0;
    const int nc = (max_keys + kAttnChunkNg - 1) / kAttnChunkNg;
    return nc < 1 ? 1 : nc;
}

inline bool attn_eligible(int n_blk, int n_heads, int n_kv, int win, int ring_slots, size_t part_floats,
                          const void* q, const void* kring, const void* vring, const void* kblk, const void* vblk,
                          const void* ao_out, const void* xq, const void* xd,
                          const void* spec_k, const void* spec_v, int n_spec, int& n_chunks_out) noexcept {
    n_chunks_out = 0;
    if (n_blk < 1 || n_blk > 8 || n_kv <= 0 || n_heads < n_kv || (n_heads % n_kv) != 0) return false;
    const int gqa = n_heads / n_kv;
    if (gqa > 8 || ring_slots <= 0 || n_spec < 0) return false;
    if (n_spec > 0 && (spec_k == nullptr || spec_v == nullptr)) return false;
    const int n_chunks = attn_n_chunks_for(win, ring_slots, n_blk);
    if (n_chunks < 1 || n_chunks > kMaxAttnChunksNg) return false;
    const int q_tiles = (gqa + 3) / 4;
    const int n_tiles = n_kv * q_tiles;
    const size_t need = (size_t) n_chunks * (size_t) n_tiles * 32u * (size_t) kPartStride;
    if (part_floats < need) return false;
    if (!q || !kring || !vring || !kblk || !vblk) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(kblk) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(vblk) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(kring) & 7u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(vring) & 7u) != 0u) return false;
    if (n_spec > 0 && ((reinterpret_cast<uintptr_t>(spec_k) & 7u) != 0u ||
                       (reinterpret_cast<uintptr_t>(spec_v) & 7u) != 0u))
        return false;
    if (ao_out != nullptr && (reinterpret_cast<uintptr_t>(ao_out) & 15u) != 0u) return false;
    if (xq != nullptr && (xd == nullptr || (reinterpret_cast<uintptr_t>(xq) & 3u) != 0u)) return false;
    n_chunks_out = n_chunks;
    return true;
}

inline bool topk_eligible(int ndraft, int n, int n_blocks, const void* logits) noexcept {
    if (ndraft < 1 || ndraft > 8 || n < 1 || n_blocks != kTopBlocksNg || logits == nullptr) return false;
    return (reinterpret_cast<uintptr_t>(logits) & 3u) == 0u;
}

inline bool conv_rms_eligible(int B, int H, int group, int block_len, int dyn_stride,
                              const void* x, const void* dyn, const void* base, const void* h,
                              const void* gamma, const void* xn, const void* xq, const void* xd) noexcept {
    if (B < 1 || B > 8 || H != 2048 || group != 16 || block_len != 0) return false;
    if (dyn_stride < 2 * (H / group) || (dyn_stride & 3) != 0) return false;
    if (!x || !dyn || !base || !h || !gamma) return false;
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(dyn) |
          reinterpret_cast<uintptr_t>(base) | reinterpret_cast<uintptr_t>(h) |
          reinterpret_cast<uintptr_t>(gamma)) & 15u) != 0u)
        return false;
    if (xn != nullptr && (reinterpret_cast<uintptr_t>(xn) & 15u) != 0u) return false;
    if (xq != nullptr && (xd == nullptr || (reinterpret_cast<uintptr_t>(xq) & 3u) != 0u)) return false;
    return true;
}

inline bool norm_rope_fused_eligible(int B, int q_heads, int k_heads, int n_spec_rows,
                                     const void* v_in, const void* spec_k_b, const void* spec_v_b) noexcept {
    return B >= 2 && B <= 8 && q_heads > 0 && k_heads > 0 && n_spec_rows == (B - 1) &&
           v_in != nullptr && spec_k_b != nullptr && spec_v_b != nullptr;
}

#if defined(STRATA_POLY_DF2_SM120_NG_IMPL) && defined(__CUDACC__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)

inline bool eligible_hw(int dev) noexcept {
    if (dev < 0) return false;
    cuda_detail::cuda_tier_query_register_anchor();
    return cuda_detail::cuda_tier_is_sm120_96g_linux_hw(dev);
}

namespace dev {

constexpr int AS16 = 136;
constexpr int VS16 = 36;

__device__ __forceinline__ float wave_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 16);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x;
}

__device__ __forceinline__ float max8(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void quant_block_f4(float4 v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane8 = threadIdx.x & 7;
    const float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const float amax = max8(mx);
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    char4 q4;
    q4.x = static_cast<signed char>(__float2int_rn(v.x * inv));
    q4.y = static_cast<signed char>(__float2int_rn(v.y * inv));
    q4.z = static_cast<signed char>(__float2int_rn(v.z * inv));
    q4.w = static_cast<signed char>(__float2int_rn(v.w * inv));
    *reinterpret_cast<char4*>(xq + static_cast<size_t>(col) * K + blk * 32 + lane8 * 4) = q4;
    if (lane8 == 0) xd[static_cast<size_t>(col) * (K / 32) + blk] = d;
}

__device__ __forceinline__ uint32_t f2bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
#else
    (void) a; (void) b;
    return 0u;
#endif
}

__device__ __forceinline__ uint16_t f2bf16(float a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat16 h = __float2bfloat16_rn(a);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
#else
    (void) a;
    return 0u;
#endif
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// 1-iteration (32 keys/CTA) BF16 TC attention partial kernel (PART_STRIDE=130).
__global__ void __launch_bounds__(128) attn_part_tc_c32_1iter_k(
    const float* __restrict__ q, const uint16_t* __restrict__ kring, const uint16_t* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int n_heads, int n_kv, int q_tiles,
    int n_blk, int is_causal, float* __restrict__ part, const int64_t* __restrict__ tag,
    const int32_t* __restrict__ epoch_ptr, const uint16_t* __restrict__ spec_k, const uint16_t* __restrict__ spec_v,
    int n_spec) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[kHd * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int k0 = chunk * 32;
    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int nkeys = nprev + n_blk;
    if (k0 >= nkeys) return;

    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int64_t ep = tag != nullptr ? (static_cast<int64_t>(*epoch_ptr) << 32) : 0;
    float* const pbase = part + (static_cast<size_t>(chunk) * n_tiles + tile_idx) * 32u * kPartStride;

    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1, wk = warp & 1;
    const int g = lane >> 2, tig = lane & 3;

    uint2 kreg[8], vreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
        uint2 kv = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
        if (k < nctx) {
            const size_t off = (static_cast<size_t>(kvh) * ring_slots + (lo + k) % ring_slots) * kHd + d4 * 4;
            kv = *reinterpret_cast<const uint2*>(kring + off);
            vv = *reinterpret_cast<const uint2*>(vring + off);
        } else if (k < nprev) {
            const size_t soff = (static_cast<size_t>(lo + k - s_real) * n_kv + kvh) * kHd + d4 * 4;
            kv = *reinterpret_cast<const uint2*>(spec_k + soff);
            vv = *reinterpret_cast<const uint2*>(spec_v + soff);
        } else if (k < nkeys) {
            const size_t boff = (static_cast<size_t>(k - nprev) * n_kv + kvh) * kHd + d4 * 4;
            const float4 fk = *reinterpret_cast<const float4*>(kblk + boff);
            const float4 fv = *reinterpret_cast<const float4*>(vblk + boff);
            kv = make_uint2(f2bf16x2(fk.x, fk.y), f2bf16x2(fk.z, fk.w));
            vv = make_uint2(f2bf16x2(fv.x, fv.y), f2bf16x2(fv.z, fv.w));
        }
        kreg[u] = kv;
        vreg[u] = vv;
    }
    const float scale = rsqrtf(static_cast<float>(kHd));
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = qt * 4 + (a & 3);
        float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && gq < gqa) {
            qv = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(row) * n_heads + kvh * gqa + gq) * kHd +
                                                  d4 * 4);
        }
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) =
            make_uint2(f2bf16x2(qv.x * scale, qv.y * scale), f2bf16x2(qv.z * scale, qv.w * scale));
        *reinterpret_cast<uint2*>(&kv_s.K[a * AS16 + d4 * 4]) = kreg[u];
    }
    if (tid < 32) {
        const int k = k0 + tid;
        kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                          ? 1
                          : (tag[(lo + k) % ring_slots] == (ep | static_cast<int64_t>(lo + k)) ? 1 : 0);
    }
    __syncthreads();

    float sc0[4] = {0.f, 0.f, 0.f, 0.f};
    float sc1[4] = {0.f, 0.f, 0.f, 0.f};
    const int q0 = wq * 16, kb0 = wk * 16;
#pragma unroll
    for (int d = 0; d < kHd; d += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
        mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
        const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
        const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
        mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
    }
    auto store_sc = [&](int qi, int t, float val) {
        const int k = k0 + t, row = qi >> 2, gq = qt * 4 + (qi & 3);
        bool ok = (row < n_blk) && (gq < gqa) && (k < nkeys);
        if (ok) {
            if (k < nprev) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
            else if (is_causal) ok = (k - nprev) <= row;
        }
        Sc[qi * 33 + t] = ok ? val : -INFINITY;
    };
    store_sc(q0 + g, kb0 + 2 * tig, sc0[0]);
    store_sc(q0 + g, kb0 + 2 * tig + 1, sc0[1]);
    store_sc(q0 + g + 8, kb0 + 2 * tig, sc0[2]);
    store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
    store_sc(q0 + g, kb0 + 8 + 2 * tig, sc1[0]);
    store_sc(q0 + g, kb0 + 8 + 2 * tig + 1, sc1[1]);
    store_sc(q0 + g + 8, kb0 + 8 + 2 * tig, sc1[2]);
    store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
    __syncthreads();

    {
        const int qi = tid >> 2, sub = tid & 3;
        float v[8], tmax = -INFINITY;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            v[u] = Sc[qi * 33 + sub * 8 + u];
            tmax = fmaxf(tmax, v[u]);
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
        float psum = 0.0f, pf[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - tmax);
            pf[u] = p;
            psum += p;
        }
        uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
        pdst[0] = f2bf16x2(pf[0], pf[1]);
        pdst[1] = f2bf16x2(pf[2], pf[3]);
        pdst[2] = f2bf16x2(pf[4], pf[5]);
        pdst[3] = f2bf16x2(pf[6], pf[7]);
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        psum += __shfl_xor_sync(0xffffffffu, psum, 2);
        if (sub == 0) {
            pbase[qi * kPartStride] = tmax;
            pbase[qi * kPartStride + 1] = psum;
        }
    }
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i >> 5, d4 = i & 31, d0 = d4 * 4;
        const uint32_t p0 = vreg[u].x, p1 = vreg[u].y;
        kv_s.VT[(d0 + 0) * VS16 + t] = static_cast<uint16_t>(p0 & 0xffffu);
        kv_s.VT[(d0 + 1) * VS16 + t] = static_cast<uint16_t>(p0 >> 16);
        kv_s.VT[(d0 + 2) * VS16 + t] = static_cast<uint16_t>(p1 & 0xffffu);
        kv_s.VT[(d0 + 3) * VS16 + t] = static_cast<uint16_t>(p1 >> 16);
    }
    __syncthreads();

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;
    const int d_base = wk * 64;
#pragma unroll
    for (int t = 0; t < 32; t += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int d_row = d_base + nd * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
            mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
        }
    }
    const int d_off_base = 2 + d_base;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = d_off_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + static_cast<size_t>(q0 + g) * kPartStride + d_off) =
            make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + static_cast<size_t>(q0 + g + 8) * kPartStride + d_off) =
            make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) n_heads; (void) n_kv; (void) q_tiles; (void) n_blk;
    (void) is_causal; (void) part; (void) tag; (void) epoch_ptr; (void) spec_k; (void) spec_v; (void) n_spec;
#endif
}

// 8-way parallel 1-pass attention merge (PART_STRIDE=130, float2 loads, 1 __syncthreads()).
__global__ void __launch_bounds__(256) attn_merge_par8_k(
    const float* __restrict__ part, const int32_t* __restrict__ anchor_pos, int window, int n_heads, int n_kv,
    int q_tiles, int n_blk, float* __restrict__ ao_out, int8_t* __restrict__ xq, float* __restrict__ xd,
    int max_chunks) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int a = blockIdx.x;
    const int tile_idx = a >> 5, qi = a & 31, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles, qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv, n_tiles = n_kv * q_tiles;
    const int row = qi >> 2, g = qt * 4 + (qi & 3);
    if (row >= n_blk || g >= gqa) return;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + n_blk;
    int active_chunks = (nkeys + kAttnChunkNg - 1) / kAttnChunkNg;
    if (active_chunks < 1) active_chunks = 1;
    if (active_chunks > max_chunks) active_chunks = max_chunks;

    const int cg = tid >> 5;
    const int lane = tid & 31;
    const size_t step = static_cast<size_t>(n_tiles) * 32u * kPartStride;
    const float* p_row0 = part + (static_cast<size_t>(tile_idx) * 32u + qi) * kPartStride;

    float m = -INFINITY, l = 0.0f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c = cg; c < active_chunks; c += 8) {
        const float* p = p_row0 + static_cast<size_t>(c) * step;
        const float mc = p[0];
        if (mc == -INFINITY) continue;
        const float lc = p[1];
        const float2 a0 = *reinterpret_cast<const float2*>(p + 2 + lane * 4);
        const float2 a1 = *reinterpret_cast<const float2*>(p + 2 + lane * 4 + 2);
        const float mn = fmaxf(m, mc);
        const float corr = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float w = __expf(mc - mn);
        l = l * corr + lc * w;
        o.x = fmaf(a0.x, w, o.x * corr);
        o.y = fmaf(a0.y, w, o.y * corr);
        o.z = fmaf(a1.x, w, o.z * corr);
        o.w = fmaf(a1.y, w, o.w * corr);
        m = mn;
    }

    __shared__ float sm[8], sl[8];
    __shared__ float4 so[8][32];
    if (lane == 0) { sm[cg] = m; sl[cg] = l; }
    so[cg][lane] = o;
    __syncthreads();

    if (cg == 0) {
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) M = fmaxf(M, sm[k]);
        float L = 0.0f;
        float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float mk = sm[k];
            if (mk == -INFINITY) continue;
            const float w = __expf(mk - M);
            L += sl[k] * w;
            const float4 ok = so[k][lane];
            O.x = fmaf(ok.x, w, O.x);
            O.y = fmaf(ok.y, w, O.y);
            O.z = fmaf(ok.z, w, O.z);
            O.w = fmaf(ok.w, w, O.w);
        }
        const float invL = L > 0.0f ? 1.0f / L : 0.0f;
        const float4 val = make_float4(O.x * invL, O.y * invL, O.z * invL, O.w * invL);
        const int qh = kvh * gqa + g;
        if (ao_out != nullptr) {
            *reinterpret_cast<float4*>(ao_out + (static_cast<size_t>(row) * n_heads + qh) * kHd + lane * 4) = val;
        }
        if (xq != nullptr) {
            quant_block_f4(val, qh * (kHd / 32) + (lane >> 3), row, n_heads * kHd, xq, xd);
        }
    }
}

// Vectorized conv_rms_quant for H=2048, group=16, block_len=0 (NT=512, 1 float4/thread, REG:34 STACK:0).
__global__ void __launch_bounds__(512) conv_rms_quant_f4_512_k(
    const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
    const float* __restrict__ base, float* __restrict__ h, const float* __restrict__ gamma,
    float* __restrict__ xn, int H, int group, float eps, int8_t* __restrict__ xq, float* __restrict__ xd) {
    poly_pdl_wait();
    poly_pdl_trigger();
    constexpr int NW = 512 / 32;
    const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int groups = H / group;
    const float* dyn_b = dyn + static_cast<size_t>(b) * dyn_stride;
    const float4* x0_4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * H);
    const float4* x1_4 = (b >= 1) ? reinterpret_cast<const float4*>(x + static_cast<size_t>(b - 1) * H) : nullptr;
    const float4* b0_4 = reinterpret_cast<const float4*>(base);
    const float4* b1_4 = reinterpret_cast<const float4*>(base + H);
    float4* h_4 = reinterpret_cast<float4*>(h + static_cast<size_t>(b) * H);
    const float4* g_4 = reinterpret_cast<const float4*>(gamma);
    float4* xn_4 = xn ? reinterpret_cast<float4*>(xn + static_cast<size_t>(b) * H) : nullptr;

    const int idx4 = tid;
    const int grp = (idx4 * 4) / group;
    const float4 bv0 = __ldg(b0_4 + idx4);
    const float4 xv0 = x0_4[idx4];
    const float d0 = dyn_b[grp];
    float4 acc = make_float4(fmaf(bv0.x + d0, xv0.x, 0.0f), fmaf(bv0.y + d0, xv0.y, 0.0f),
                             fmaf(bv0.z + d0, xv0.z, 0.0f), fmaf(bv0.w + d0, xv0.w, 0.0f));
    if (x1_4 != nullptr) {
        const float4 bv1 = __ldg(b1_4 + idx4);
        const float4 xv1 = x1_4[idx4];
        const float d1 = dyn_b[groups + grp];
        acc.x = fmaf(bv1.x + d1, xv1.x, acc.x);
        acc.y = fmaf(bv1.y + d1, xv1.y, acc.y);
        acc.z = fmaf(bv1.z + d1, xv1.z, acc.z);
        acc.w = fmaf(bv1.w + d1, xv1.w, acc.w);
    }
    const float4 hv = h_4[idx4];
    const float4 v = make_float4(hv.x + acc.x, hv.y + acc.y, hv.z + acc.z, hv.w + acc.w);
    h_4[idx4] = v;
    float ss = fmaf(v.x, v.x, 0.0f);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    ss = fmaf(v.w, v.w, ss);
    ss = wave_sum(ss);
    __shared__ float red[NW];
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) tot += red[w];
    const float scale = rsqrtf(tot / static_cast<float>(H) + eps);
    const float4 gv = __ldg(g_4 + idx4);
    const float4 y = make_float4(v.x * scale * gv.x, v.y * scale * gv.y,
                                 v.z * scale * gv.z, v.w * scale * gv.w);
    if (xn_4) xn_4[idx4] = y;
    if (xq) quant_block_f4(y, idx4 >> 3, b, H, xq, xd);
}

// Fused norm_rope_qk + save_spec_kv_bf16 (eliminates 5 launches/round, bit-exact 0 diff).
// Waits on q/k/v before reading and triggers dependents only after all writes complete.
__global__ void norm_rope_qk_save_spec_fused_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v_in,
    const float* __restrict__ gq, const float* __restrict__ gk, const float* __restrict__ table,
    float* __restrict__ qo, float* __restrict__ ko, uint16_t* __restrict__ sk, uint16_t* __restrict__ sv,
    int q_heads, int k_heads, int n_spec_rows, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float gval = (isq ? gq : gk)[d];
    float* out = isq ? qo : ko;
    poly_pdl_wait();
    __shared__ float red[4];
    __shared__ float y[kHd];
    const size_t idx = (static_cast<size_t>(r) * heads + h) * kHd + d;
    const float x = in[idx];
    float ss = wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / static_cast<float>(kHd) + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const float res = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    out[idx] = res;
    if (!isq && r < n_spec_rows) {
        sk[idx] = f2bf16(res);
        sv[idx] = f2bf16(v_in[idx]);
    }
    poly_pdl_trigger();
#else
    (void) q; (void) k; (void) v_in; (void) gq; (void) gk; (void) table;
    (void) qo; (void) ko; (void) sk; (void) sv;
    (void) q_heads; (void) k_heads; (void) n_spec_rows; (void) eps;
#endif
}

// Exact total-order uint64 key: greater key <=> better_cand(a, b) == true.
// Intentionally normalizes -0.0f -> +0.0f (loses -0.0f sign bit) so -0.0f/+0.0f break ties by smaller index.
__device__ __forceinline__ uint64_t pack_cand(float v, int idx) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(idx));
}

__device__ __forceinline__ float unpack_val(uint64_t k) {
    const uint32_t ord = static_cast<uint32_t>(k >> 32);
    const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
    return __uint_as_float(u);
}

__device__ __forceinline__ int unpack_idx(uint64_t k) {
    return static_cast<int>(~static_cast<uint32_t>(k));
}

__device__ __forceinline__ void warp_max_u64_pair(uint64_t& key, int& lane_who) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, key, off);
        const int ow = __shfl_xor_sync(0xffffffffu, lane_who, off);
        if (ok > key) { key = ok; lane_who = ow; }
    }
}

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
// 1-syncthreads topk_part (B=64, NT=128, K_LOC=16, unpacked cval/cidx, 1.5 KiB SMEM, STACK:0 on CUDA 13.0).
__global__ void __launch_bounds__(128) topk_part_u64_b64_k(
    const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) {
    poly_pdl_wait();
    poly_pdl_trigger();
    constexpr int NT = 128;
    constexpr int NW = NT / 32;
    constexpr int K_LOC = 16;
    __shared__ uint64_t s_w[NW][kTopK];

    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int cs = (n + kTopBlocksNg - 1) / kTopBlocksNg;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);

    const uint64_t kSent = pack_cand(-INFINITY, 0x7fffffff);
    uint64_t lk[K_LOC];
#pragma unroll
    for (int j = 0; j < K_LOC; ++j) lk[j] = kSent;

    const float* lrow = logits + static_cast<size_t>(row) * n;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(lrow) + static_cast<size_t>(c0) * sizeof(float);
    const int pre = (base_addr & 15u) ? static_cast<int>((16u - (base_addr & 15u)) >> 2) : 0;
    const int c_vec0 = min(c0 + pre, c1);
    const int c_vec1 = c_vec0 + ((c1 - c_vec0) & ~3);

    auto insert_cand = [&](float v, int id) {
        if (isnan(v) || v == -INFINITY) return;
        uint64_t key = pack_cand(v, id);
        if (key <= lk[K_LOC - 1]) return;
#pragma unroll
        for (int j = 0; j < K_LOC; ++j) {
            if (key > lk[j]) {
                const uint64_t t = lk[j];
                lk[j] = key;
                key = t;
            }
        }
    };

    for (int i = c0 + tid; i < c_vec0; i += NT) insert_cand(lrow[i], i);
    const int n4 = (c_vec1 - c_vec0) >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(lrow + c_vec0);
    for (int i4 = tid; i4 < n4; i4 += NT) {
        const float4 v = __ldg(l4 + i4);
        const int base_i = c_vec0 + (i4 << 2);
        insert_cand(v.x, base_i + 0);
        insert_cand(v.y, base_i + 1);
        insert_cand(v.z, base_i + 2);
        insert_cand(v.w, base_i + 3);
    }
    for (int i = c_vec1 + tid; i < c1; i += NT) insert_cand(lrow[i], i);

    int head = 0;
    for (int k = 0; k < kTopK; ++k) {
        uint64_t cur = kSent;
#pragma unroll
        for (int j = 0; j < K_LOC; ++j) {
            if (j == head) cur = lk[j];
        }
        int who = lane;
        warp_max_u64_pair(cur, who);
        if (lane == 0) s_w[warp][k] = cur;
        if (lane == who) ++head;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int M_LOC = (NW * kTopK + 31) / 32;  // 2
        uint64_t mk[M_LOC];
#pragma unroll
        for (int j = 0; j < M_LOC; ++j) {
            const int idx = lane + j * 32;
            mk[j] = (idx < NW * kTopK) ? s_w[idx / kTopK][idx % kTopK] : 0ull;
        }
        for (int k = 0; k < kTopK; ++k) {
            uint64_t best = 0ull;
            int bj = 0;
#pragma unroll
            for (int j = 0; j < M_LOC; ++j) {
                if (mk[j] > best) { best = mk[j]; bj = j; }
            }
            int who = lane;
            warp_max_u64_pair(best, who);
            if (lane == who) {
#pragma unroll
                for (int j = 0; j < M_LOC; ++j) {
                    if (j == bj) mk[j] = 0ull;
                }
            }
            if (lane == 0) {
                const size_t o = (static_cast<size_t>(row) * kTopBlocksNg + blk) * kTopK + k;
                const float bv = unpack_val(best);
                const int bi = unpack_idx(best);
                cval[o] = (best > kSent) ? bv : -INFINITY;
                cidx[o] = (best > kSent && bv != -INFINITY) ? bi : -1;
            }
        }
    }
}

// 1-syncthreads topk_merge (NT=256, unpacked cval/cidx, optional idx_map, 2.0 KiB SMEM, STACK:0 on CUDA 13.0).
__global__ void __launch_bounds__(256) topk_merge_u64_k(
    const float* __restrict__ cval, const int32_t* __restrict__ cidx,
    const int32_t* __restrict__ idx_map, int n_blocks, float* __restrict__ val, int32_t* __restrict__ tok) {
    poly_pdl_wait();
    poly_pdl_trigger();
    constexpr int NT = 256;
    constexpr int NW = NT / 32;
    __shared__ uint64_t s_w[NW][kTopK];

    const int nc = n_blocks * kTopK;
    const int row = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;

    uint64_t lk[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) lk[j] = 0ull;

    const size_t base = static_cast<size_t>(row) * nc;
    for (int i = tid; i < nc; i += NT) {
        const int ix = cidx[base + i];
        if (ix < 0) continue;
        const float v = cval[base + i];
        if (isnan(v)) continue;
        uint64_t key = pack_cand(v, ix);
        if (key <= lk[7]) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (key > lk[j]) { const uint64_t t = lk[j]; lk[j] = key; key = t; }
        }
    }

    int head = 0;
    for (int k = 0; k < kTopK; ++k) {
        uint64_t cur = 0ull;
#pragma unroll
        for (int j = 0; j < 8; ++j) { if (j == head) cur = lk[j]; }
        int who = lane;
        warp_max_u64_pair(cur, who);
        if (lane == 0) s_w[warp][k] = cur;
        if (lane == who) ++head;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int M_LOC = (NW * kTopK + 31) / 32;  // 4
        uint64_t mk[M_LOC];
#pragma unroll
        for (int j = 0; j < M_LOC; ++j) {
            const int idx = lane + j * 32;
            mk[j] = (idx < NW * kTopK) ? s_w[idx / kTopK][idx % kTopK] : 0ull;
        }
        for (int k = 0; k < kTopK; ++k) {
            uint64_t best = 0ull;
            int bj = 0;
#pragma unroll
            for (int j = 0; j < M_LOC; ++j) {
                if (mk[j] > best) { best = mk[j]; bj = j; }
            }
            int who = lane;
            warp_max_u64_pair(best, who);
            if (lane == who) {
#pragma unroll
                for (int j = 0; j < M_LOC; ++j) {
                    if (j == bj) mk[j] = 0ull;
                }
            }
            if (lane == 0) {
                if (best > 0ull) {
                    const int ix = unpack_idx(best);
                    val[row * kTopK + k] = unpack_val(best);
                    tok[row * kTopK + k] = idx_map ? idx_map[ix] : ix;
                } else {
                    val[row * kTopK + k] = -INFINITY;
                    tok[row * kTopK + k] = 0;
                }
            }
        }
    }
}
#endif  // __CUDACC_VER_MAJOR__ >= 13

}  // namespace dev

inline bool maybe_launch_attn(bool hw_ok, bool autotune_on, bool is_nv4, bool attn_tc, bool kv_bf16,
                              bool on_main_stream, const float* q, const void* kring, const void* vring,
                              const float* kblk, const float* vblk, const int32_t* pos_dev, int ring_slots,
                              int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
                              float* part_buf, size_t part_floats, const int64_t* tag, const int32_t* epoch_ptr,
                              const uint16_t* spec_k, const uint16_t* spec_v, int n_spec,
                              float* ao_out, int8_t* xq, float* xd, cudaStream_t st) {
    if (!hw_ok || !autotune_on || is_nv4 || !attn_tc || !kv_bf16 || !on_main_stream) return false;
    if (part_buf == nullptr || (reinterpret_cast<uintptr_t>(part_buf) & 7u) != 0u) return false;
    if (tag != nullptr && epoch_ptr == nullptr) return false;
    int n_chunks = 0;
    if (!attn_eligible(n_blk, n_heads, n_kv, window, ring_slots, part_floats, q, kring, vring, kblk, vblk, ao_out, xq,
                       xd, spec_k, spec_v, n_spec, n_chunks)) {
        return false;
    }
    const int gqa = n_heads / n_kv;
    if (q_tiles != (gqa + 3) / 4) return false;
    const int n_tiles = n_kv * q_tiles;
    poly_launch_pdl(dev::attn_part_tc_c32_1iter_k, dim3((unsigned) n_tiles, (unsigned) n_chunks, 1u), dim3(128), 0, st,
                    q, static_cast<const uint16_t*>(kring), static_cast<const uint16_t*>(vring), kblk, vblk, pos_dev,
                    ring_slots, window, n_heads, n_kv, q_tiles, n_blk, is_causal, part_buf, tag, epoch_ptr, spec_k,
                    spec_v, n_spec);
    poly_launch_pdl(dev::attn_merge_par8_k, dim3((unsigned) (n_tiles * 32)), dim3(256), 0, st, part_buf, pos_dev,
                    window, n_heads, n_kv, q_tiles, n_blk, ao_out, xq, xd, n_chunks);
    attn_counter().fetch_add(1, std::memory_order_relaxed);
    return true;
}

inline bool maybe_launch_topk(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                              const float* logits, int ndraft, int n, int n_blocks,
                              float* cval, int32_t* cidx, const int32_t* idx_map,
                              float* topval, int32_t* toptok, cudaStream_t st) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
    if (!hw_ok || !autotune_on || is_nv4 || !on_main_stream) return false;
    if (!topk_eligible(ndraft, n, n_blocks, logits) || !cval || !cidx || !topval || !toptok) return false;
    poly_launch_pdl(dev::topk_part_u64_b64_k, dim3((unsigned) ndraft, (unsigned) kTopBlocksNg), dim3(128), 0, st,
                    logits, n, cval, cidx);
    poly_launch_pdl(dev::topk_merge_u64_k, dim3((unsigned) ndraft), dim3(256), 0, st,
                    cval, cidx, idx_map, kTopBlocksNg, topval, toptok);
    topk_counter().fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    (void) hw_ok; (void) autotune_on; (void) is_nv4; (void) on_main_stream;
    (void) logits; (void) ndraft; (void) n; (void) n_blocks;
    (void) cval; (void) cidx; (void) idx_map; (void) topval; (void) toptok; (void) st;
    return false;
#endif
}

inline bool maybe_launch_conv_rms_quant(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                                        int B, const float* x, const float* dyn, int dyn_stride,
                                        const float* base, float* h, const float* gamma, float* xn,
                                        int H, int group, float eps, int8_t* xq, float* xd, int block_len,
                                        cudaStream_t st) {
    if (!hw_ok || !autotune_on || is_nv4 || !on_main_stream) return false;
    if (!conv_rms_eligible(B, H, group, block_len, dyn_stride, x, dyn, base, h, gamma, xn, xq, xd)) return false;
    poly_launch_pdl(dev::conv_rms_quant_f4_512_k, dim3((unsigned) B), dim3(512), 0, st,
                    x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, xq, xd);
    conv_rms_counter().fetch_add(1, std::memory_order_relaxed);
    return true;
}

inline bool maybe_launch_norm_rope_save_spec(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                                             bool save_spec_kv, bool attn_tc, int B,
                                             const float* q, const float* k, const float* v_in,
                                             const float* gq, const float* gk, const float* table,
                                             float* qo, float* ko, uint16_t* sk, uint16_t* sv,
                                             int q_heads, int k_heads, float eps, cudaStream_t st) {
    if (!hw_ok || !autotune_on || is_nv4 || !on_main_stream || !save_spec_kv || !attn_tc) return false;
    const int n_spec_rows = B - 1;
    if (!norm_rope_fused_eligible(B, q_heads, k_heads, n_spec_rows, v_in, sk, sv)) return false;
    poly_launch_pdl(dev::norm_rope_qk_save_spec_fused_k, dim3((unsigned) B, (unsigned) (q_heads + k_heads)),
                    dim3(kHd), 0, st, q, k, v_in, gq, gk, table, qo, ko, sk, sv, q_heads, k_heads, n_spec_rows, eps);
    norm_rope_fused_counter().fetch_add(1, std::memory_order_relaxed);
    return true;
}

#endif  // STRATA_POLY_DF2_SM120_NG_IMPL && __CUDACC__ && !HIP

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
// Thin wrappers implemented in dflash2_poly.cu for unit tests in dflash2_poly_test.cu.
bool attn_for_test(bool hw_ok, bool autotune_on, bool is_nv4, bool attn_tc, bool kv_bf16, bool on_main_stream,
                   const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk,
                   const int32_t* pos_dev, int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk,
                   int is_causal, float* part_buf, size_t part_floats, const int64_t* tag, const int32_t* epoch_ptr,
                   const uint16_t* spec_k, const uint16_t* spec_v, int n_spec,
                   float* ao_out, int8_t* xq, float* xd, void* stream);
bool topk_for_test(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                   const float* logits, int ndraft, int n, int n_blocks,
                   float* cval, int32_t* cidx, const int32_t* idx_map,
                   float* topval, int32_t* toptok, void* stream);
bool conv_rms_for_test(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                       int B, const float* x, const float* dyn, int dyn_stride,
                       const float* base, float* h, const float* gamma, float* xn,
                       int H, int group, float eps, int8_t* xq, float* xd, int block_len, void* stream);
bool norm_rope_fused_for_test(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                              bool save_spec_kv, bool attn_tc, int B,
                              const float* q, const float* k, const float* v_in,
                              const float* gq, const float* gk, const float* table,
                              float* qo, float* ko, uint16_t* sk, uint16_t* sv,
                              int q_heads, int k_heads, float eps, void* stream);
void attn_base_for_test(const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk,
                        const int32_t* pos_dev, int ring_slots, int window, int n_heads, int n_kv, int q_tiles,
                        int n_blk, int is_causal, float* part_buf, const int64_t* tag, const int32_t* epoch_ptr,
                        const uint16_t* spec_k, const uint16_t* spec_v, int n_spec,
                        float* ao_out, int8_t* xq, float* xd, void* stream);
void topk_base_for_test(const float* logits, int ndraft, int n, int n_blocks,
                        float* cval, int32_t* cidx, const int32_t* idx_map,
                        float* topval, int32_t* toptok, void* stream);
void conv_rms_base_for_test(int B, const float* x, const float* dyn, int dyn_stride,
                            const float* base, float* h, const float* gamma, float* xn,
                            int H, int group, float eps, int8_t* xq, float* xd, void* stream);
void norm_rope_base_for_test(int B, const float* q, const float* k, const float* v_in,
                             const float* gq, const float* gk, const float* table,
                             float* qo, float* ko, uint16_t* sk, uint16_t* sv,
                             int q_heads, int k_heads, float eps, void* stream);
#endif

}  // namespace strata::poly::df2_sm120_ng
