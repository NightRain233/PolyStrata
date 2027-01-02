// src/poly/moe_router_sm120.cuh - Fused 1-kernel BF16 Router + sh_gate + REDUX top-8 softmax + PolyMoeGroups
// for Qwen4 256-expert MoE (n_embd=2048, n_expert=256, n_used=8, 1 <= n_tok <= 8) on eligible CUDA tiers.
//
// Kernel recipe (measured on RTX PRO 6000 Blackwell sm_120a, CUDA 13.0):
//   - 2xTF32_SK16_DET: grid=256, block=256, 48 regs, local=0 B, SMEM=17,476 B; zero float/SMEM atomicAdd.
//   - Lossless BF16 weights (7-bit mantissa -> exact in TF32) x split-TF32 FP32 activations
//     (x_hi = cvt.rna.tf32.f32(x), truncating [0x7f7ff000, 0x7f7fffff] to avoid +-INF overflow,
//      x_lo = cvt.rna.tf32.f32(x - x_hi)).
//   - Each split-K CTA writes its partial FP32 sums to disjoint per-sk slots in per-(device, owner, layer)
//     scratch (y1_acc[n_layers, kSK, kMaxR, kNout1], y2_acc[n_layers, kSK, kMaxR]) via coalesced relaxed GPU
//     stores. After the GPU-scope acq_rel arrival counter (done[n_layers]) selects the last CTA, that CTA
//     reduces the kSK=16 partials in a fixed balanced pairwise tree, self-resets y1_acc/y2_acc/done to 0
//     before exit, and builds PolyMoeGroups without SMEM atomics (strictly ascending ent_slot per expert).
//   - Zero cudaMalloc/cudaMemsetAsync during CUDA Graph capture (prepare() pre-allocates before capture).
//   - Strict whitelist: {sm120-96g-linux, sm121-gb10-128g-uma, sm89-24g-linux-partial, sm89-16g-wddm,
//     sm120-8g-wddm} && cuda_autotune_enabled() && SM80+ compiled device code.
//     All other hardware tiers, HIP, Metal, SYCL, non-matching shapes, or STRATA_CUDA_AUTOTUNE=0 fail closed.
//
// Header safety: pure host/non-CUDA TUs get inline false/no-op stubs with zero <cuda_runtime.h> dependency.
// Define STRATA_POLY_MOE_ROUTER_SM120_IMPL in exactly one CUDA TU (qwen4.cu, plus standalone unit test).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

bool cuda_sm120_moe_router_prepare(const void* owner, int n_layers, int n_embd, int n_expert, int n_used,
                                   bool all_cached, bool split, void* stream) noexcept;
void cuda_sm120_moe_router_release(const void* owner) noexcept;
bool cuda_sm120_moe_router_bf16_shgate_route(const void* owner, int il, int n_layers,
                                             bool all_cached, bool split,
                                             const void* w1, const void* w2, const float* x,
                                             float* rl, float* sg, int32_t* ids, float* wts, void* grp_dst,
                                             int n_embd, int n_expert, int n_used, int rows,
                                             void* stream) noexcept;
uint64_t cuda_sm120_moe_router_launch_count_for_test() noexcept;
void cuda_sm120_moe_router_reset_launch_count_for_test() noexcept;
void cuda_sm120_moe_router_debug_scratch_for_test(const void* owner, const float** y1_acc,
                                                  const float** y2_acc, const uint32_t** done,
                                                  int* n_layers) noexcept;

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
inline bool cuda_sm120_moe_router_prepare(const void*, int, int, int, int, bool, bool, void*) noexcept { return false; }
inline void cuda_sm120_moe_router_release(const void*) noexcept {}
inline bool cuda_sm120_moe_router_bf16_shgate_route(const void*, int, int, bool, bool,
                                                    const void*, const void*, const float*,
                                                    float*, float*, int32_t*, float*, void*, int, int, int, int,
                                                    void*) noexcept {
    return false;
}
inline uint64_t cuda_sm120_moe_router_launch_count_for_test() noexcept { return 0; }
inline void cuda_sm120_moe_router_reset_launch_count_for_test() noexcept {}
inline void cuda_sm120_moe_router_debug_scratch_for_test(const void*, const float**, const float**, const uint32_t**,
                                                         int*) noexcept {}
#endif

}  // namespace strata::poly

#if defined(STRATA_POLY_MOE_ROUTER_SM120_IMPL) && defined(__CUDACC__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)

#include "cuda_tier_query.hpp"
#include "moe_grouped.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <mutex>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

namespace strata::poly::moe_router_sm120_detail {

inline constexpr int kNin = 2048;
inline constexpr int kNout1 = 256;
inline constexpr int kNused = 8;
inline constexpr int kMaxR = 8;
inline constexpr int kSK = 16;
inline constexpr int kKCta = kNin / kSK;   // 128
inline constexpr int kKW = kKCta / 8;      // 16 (2 x m16n8k8 TF32 steps per warp)
inline constexpr int kGrid = (kNout1 / 16) * kSK;  // 16 * 16 = 256 CTAs

static_assert(kNin == 2048 && kKCta == 128 && kGrid == 256, "geometry mismatch");
static_assert(sizeof(PolyMoeGroups) <= kPolyMoeGroupBytes, "PolyMoeGroups overflow");

inline std::atomic<uint64_t>& launch_counter_ref() noexcept {
    static std::atomic<uint64_t> c{0};
    return c;
}

struct ScratchEntry {
    int dev = -1;
    const void* owner = nullptr;
    int n_layers = 0;
    float* y1_acc = nullptr;   // [n_layers, kSK, kMaxR, kNout1]
    float* y2_acc = nullptr;   // [n_layers, kSK, kMaxR]
    uint32_t* done = nullptr;  // [n_layers]
};

inline std::mutex& scratch_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

inline std::vector<ScratchEntry>& scratch_table() noexcept {
    static std::vector<ScratchEntry> tbl;
    return tbl;
}

inline void free_entry(ScratchEntry& e) noexcept {
    if (e.y1_acc) {
        if (cudaFree(e.y1_acc) != cudaSuccess) (void) cudaGetLastError();
        e.y1_acc = nullptr;
    }
    if (e.y2_acc) {
        if (cudaFree(e.y2_acc) != cudaSuccess) (void) cudaGetLastError();
        e.y2_acc = nullptr;
    }
    if (e.done) {
        if (cudaFree(e.done) != cudaSuccess) (void) cudaGetLastError();
        e.done = nullptr;
    }
    e.n_layers = 0;
}

inline bool stream_is_capturing(cudaStream_t st) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 10000
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(st, &status);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed
    }
    return status != cudaStreamCaptureStatusNone;
#else
    (void) st;
    return false;
#endif
}

inline bool ranges_overlap(const void* a, size_t ab, const void* b, size_t bb) noexcept {
    if (!a || !b || ab == 0u || bb == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (a0 > UINTPTR_MAX - ab || b0 > UINTPTR_MAX - bb) return true;
    return a0 < b0 + bb && b0 < a0 + ab;
}

inline bool is_sm89_24g_linux_114sm(int dev, cudaStream_t cs) noexcept {
#if defined(__linux__)
    static std::atomic<int8_t> cache[64] = {};
    if (dev < 0 || dev >= 64) return false;
    const int8_t cur = cache[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    if (::access("/dev/dxg", F_OK) == 0) {
        cache[dev].store(int8_t{-1}, std::memory_order_release);
        return false;
    }
    if (stream_is_capturing(cs)) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;  // do not cache transient query failure
    }
    constexpr size_t k20GiB = static_cast<size_t>(20) << 30;
    constexpr size_t k28GiB = static_cast<size_t>(28) << 30;
    const bool ok = (prop.major == 8 && prop.minor == 9 &&
                     prop.multiProcessorCount == 114 &&
                     prop.totalGlobalMem >= k20GiB && prop.totalGlobalMem <= k28GiB);
    cache[dev].store(ok ? int8_t{1} : int8_t{-1}, std::memory_order_release);
    return ok;
#else
    (void) dev;
    (void) cs;
    return false;
#endif
}

inline bool hw_eligible(int dev, bool all_cached, bool split) noexcept {
    if (split) return false;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    // Resident sm_89 stays on full-graph lin_pair+route (no atomic barrier); partial-VRAM sm_89/sm_120
    // runs outside whole-step graphs so fusing lin_pair+route saves 40 launches/step (+7.7% on 4090 D Q4_K_XL).
    cuda_detail::cuda_tier_query_register_anchor();
    return cuda_detail::cuda_tier_is_moe_router_sm120_hw(dev, all_cached, split);
}

inline bool shape_eligible(int n_embd, int n_expert, int n_used) noexcept {
    return n_embd == kNin && n_expert == kNout1 && n_used == kNused;
}

// Contract: callers use a single CUDA stream per `(dev, owner)` across prepare/launch/growth calls.
inline bool alloc_scratch_locked(int dev, const void* owner, int n_layers, cudaStream_t cs, ScratchEntry& out) noexcept {
    if (stream_is_capturing(cs)) return false;
    auto& tbl = scratch_table();
    for (auto& e : tbl) {
        if (e.dev == dev && e.owner == owner) {
            if (e.n_layers >= n_layers && e.y1_acc && e.y2_acc && e.done) {
                out = e;
                return true;
            }
            if (cudaStreamSynchronize(cs) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            free_entry(e);
            break;
        }
    }
    ScratchEntry ne{};
    ne.dev = dev;
    ne.owner = owner;
    ne.n_layers = n_layers;
    const size_t y1_bytes = static_cast<size_t>(n_layers) * kSK * kMaxR * kNout1 * sizeof(float);
    const size_t y2_bytes = static_cast<size_t>(n_layers) * kSK * kMaxR * sizeof(float);
    const size_t dn_bytes = static_cast<size_t>(n_layers) * sizeof(uint32_t);
    bool ok = (cudaMalloc(&ne.y1_acc, y1_bytes) == cudaSuccess) &&
              (cudaMalloc(&ne.y2_acc, y2_bytes) == cudaSuccess) &&
              (cudaMalloc(&ne.done, dn_bytes) == cudaSuccess) &&
              (cudaMemsetAsync(ne.y1_acc, 0, y1_bytes, cs) == cudaSuccess) &&
              (cudaMemsetAsync(ne.y2_acc, 0, y2_bytes, cs) == cudaSuccess) &&
              (cudaMemsetAsync(ne.done, 0, dn_bytes, cs) == cudaSuccess);
    if (!ok) {
        (void) cudaGetLastError();
        free_entry(ne);
        return false;
    }
    for (auto& e : tbl) {
        if (e.dev == dev && e.owner == owner) {
            e = ne;
            out = ne;
            return true;
        }
    }
    tbl.push_back(ne);
    out = ne;
    return true;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int WIDTH>
__device__ __forceinline__ uint32_t warp_scan_inc(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < WIDTH; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t redux_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

__device__ __forceinline__ uint32_t redux_min_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

__device__ __forceinline__ uint32_t atomic_inc_acq_rel_gpu(uint32_t* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(addr) : "memory");
    return old;
#else
    __threadfence();
    const uint32_t old = atomicAdd(addr, 1u);
    __threadfence();
    return old;
#endif
}

__device__ __forceinline__ float ld_rel_gpu_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float v;
    asm volatile("ld.global.relaxed.gpu.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
#else
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void st_rel_gpu_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.relaxed.gpu.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
#else
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
#endif
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.relaxed.gpu.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ uint4 ld_v4_cs(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint32_t f32_to_tf32(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t bits = __float_as_uint(f);
    const uint32_t mag = bits & 0x7fffffffu;
    if (mag >= 0x7f7ff000u && mag <= 0x7f7fffffu) {
        return bits & 0xffffe000u;  // truncate toward zero to avoid +-INF overflow in cvt.rna.tf32
    }
    uint32_t r;
    asm volatile("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
#else
    return __float_as_uint(f);
#endif
}

__device__ __forceinline__ void split_f32_to_tf32(float f, uint32_t& hi, uint32_t& lo) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t bits = __float_as_uint(f);
    const uint32_t mag = bits & 0x7fffffffu;
    if (mag >= 0x7f7ff000u && mag <= 0x7f7fffffu) {
        // Truncate both hi and lo toward zero so hi + lo stays strictly finite even at +-FLT_MAX.
        hi = bits & 0xffffe000u;
        lo = __float_as_uint(f - __uint_as_float(hi)) & 0xffffe000u;
        return;
    }
    hi = f32_to_tf32(f);
    lo = f32_to_tf32(f - __uint_as_float(hi));
#else
    hi = __float_as_uint(f);
    lo = 0u;
#endif
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) c0; (void) c1; (void) c2; (void) c3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

template <int KParts, bool ZERO_RESET = true>
__device__ __forceinline__ float load_zero_reduce(float* base, size_t stride) {
    if constexpr (KParts == 1) {
        (void) stride;
        const float v = ld_rel_gpu_f32(base);
        if constexpr (ZERO_RESET) st_rel_gpu_f32(base, 0.0f);
        return v;
    } else {
        static_assert(KParts == kSK && kSK == 16, "balanced pairwise tree expects KParts == 16");
        float v[kSK];
#pragma unroll
        for (int sk = 0; sk < kSK; ++sk) {
            v[sk] = ld_rel_gpu_f32(base + static_cast<size_t>(sk) * stride);
        }
        if constexpr (ZERO_RESET) {
#pragma unroll
            for (int sk = 0; sk < kSK; ++sk) {
                st_rel_gpu_f32(base + static_cast<size_t>(sk) * stride, 0.0f);
            }
        }
        const float s0 = (v[0] + v[1]) + (v[2] + v[3]);
        const float s1 = (v[4] + v[5]) + (v[6] + v[7]);
        const float s2 = (v[8] + v[9]) + (v[10] + v[11]);
        const float s3 = (v[12] + v[13]) + (v[14] + v[15]);
        return (s0 + s1) + (s2 + s3);
    }
}

// Last-CTA epilogue: deterministically reduces & self-resets y1_acc/y2_acc across KParts split-K partials,
// writes exact FP32 rl/sg, runs exact REDUX.SYNC.MAX/MIN softmax top-8 routing (matching route_kernel<8>
// including non-finite/-0/+0 guards), and builds deterministic TILE_CN=4 hot-first PolyMoeGroups when
// grp != nullptr (rows >= 2) with zero SMEM atomics (ent_slot strictly ascending per expert).
template <int KParts = kSK, bool ZERO_RESET = true>
__device__ __forceinline__ void dev_redux_route_group_256(
    float* __restrict__ y1_acc, float* __restrict__ y2_acc,
    float* __restrict__ rl, float* __restrict__ sg, int rows,
    int32_t* __restrict__ ids, float* __restrict__ wts, PolyMoeGroups* __restrict__ grp) {
    static_assert(KParts == 1 || KParts == kSK, "KParts must be 1 or kSK");
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint16_t s_base[256];
    __shared__ int32_t s_ids[64];
    __shared__ uint16_t s_w_he[8], s_w_ht[8], s_w_ce[8], s_w_ct[8];

    if constexpr (ZERO_RESET) {
        if (tid < rows) {
            sg[tid] = load_zero_reduce<KParts, true>(y2_acc + tid, static_cast<size_t>(kMaxR));
        }
    }

    if (warp < rows) {
        float p[8];
        bool any_poison = false;
        bool all_neg_inf = true;
        float mx_local = -INFINITY;
        float* rl_row = rl + static_cast<size_t>(warp) * kNout1;

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = lane + k * 32;
            float raw;
            if constexpr (ZERO_RESET) {
                float* acc_row = y1_acc + static_cast<size_t>(warp) * kNout1;
                raw = load_zero_reduce<KParts, true>(acc_row + e, static_cast<size_t>(kMaxR) * kNout1);
                rl_row[e] = raw;
            } else {
                static_assert(KParts == 1, "ZERO_RESET=false requires KParts == 1");
                raw = ld_rel_gpu_f32(rl_row + e);
            }
            p[k] = raw;
            if (isnan(raw) || (isinf(raw) && raw > 0.0f)) {
                any_poison = true;
                all_neg_inf = false;
            } else if (raw != -INFINITY) {
                all_neg_inf = false;
                mx_local = fmaxf(mx_local, raw);
            }
        }

        // In route_kernel<8> (gate==0, norm=true): any NaN/+INF or all -INF turns every p[k] to 0/-FLT_MAX,
        // so selection emits ids [0..7] with weight 0.0f.
        const bool degenerate = __any_sync(0xffffffffu, any_poison) || __all_sync(0xffffffffu, all_neg_inf);
        if (degenerate) {
            if (lane < kNused) {
                const int slot = warp * kNused + lane;
                ids[slot] = lane;
                wts[slot] = 0.0f;
                if (grp != nullptr) s_ids[slot] = lane;
            }
        } else {
            // Compute exact softmax probabilities before ranking so underflowed expf ties (e.g. -100, -200, -INF)
            // match route_kernel<8> lowest-ID tie-breaking bit-for-bit.
            float mx_global = mx_local;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mx_global = fmaxf(mx_global, __shfl_xor_sync(0xffffffffu, mx_global, o));
            }
            float se = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                p[k] = (p[k] == -INFINITY) ? 0.0f : expf(p[k] - mx_global);
                se += p[k];
            }
            const float inv = 1.0f / warp_sum(se);
            uint32_t ok[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                p[k] *= inv;
                ok[k] = float_to_ordered(p[k]);  // p[k] >= +0.0f => ok[k] >= 0x80000000u > 0u popped sentinel
            }
            float top_p = 0.0f;
            int top_id = 0;
#pragma unroll
            for (int j = 0; j < kNused; ++j) {
                uint32_t lmax = ok[0];
                int lid = lane;
#pragma unroll
                for (int k = 1; k < 8; ++k) {
                    if (ok[k] > lmax) { lmax = ok[k]; lid = lane + k * 32; }
                }
                const uint32_t gmax = redux_max_u32(lmax);
                const int at = static_cast<int>(redux_min_u32((lmax == gmax) ? static_cast<uint32_t>(lid) : 256u));
                float win_p = 0.0f;
                if ((at & 31) == lane) {
                    const int kk = at >> 5;
                    if (kk == 0) { win_p = p[0]; ok[0] = 0u; }
                    else if (kk == 1) { win_p = p[1]; ok[1] = 0u; }
                    else if (kk == 2) { win_p = p[2]; ok[2] = 0u; }
                    else if (kk == 3) { win_p = p[3]; ok[3] = 0u; }
                    else if (kk == 4) { win_p = p[4]; ok[4] = 0u; }
                    else if (kk == 5) { win_p = p[5]; ok[5] = 0u; }
                    else if (kk == 6) { win_p = p[6]; ok[6] = 0u; }
                    else { win_p = p[7]; ok[7] = 0u; }
                }
                win_p = __shfl_sync(0xffffffffu, win_p, at & 31);
                if (lane == j) {
                    top_p = win_p;
                    top_id = (at >= 0 && at < kNout1) ? at : 0;
                }
            }
            float sum = top_p;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane < kNused) {
                const int slot = warp * kNused + lane;
                ids[slot] = top_id;
                wts[slot] = isfinite(top_p) ? (top_p / fmaxf(sum, 6.103515625e-5f)) : 0.0f;
                if (grp != nullptr) s_ids[slot] = top_id;
            }
        }
    }

    if (grp == nullptr) return;
    __syncthreads();

    const int count = rows * kNused;
    uint32_t c = 0u;
    for (int i = 0; i < count; ++i) {
        if (s_ids[i] == tid) ++c;
    }
    int32_t my_e = -1;
    uint32_t my_off = 0u;
    if (tid < count) {
        my_e = s_ids[tid];
        for (int i = 0; i < tid; ++i) {
            if (s_ids[i] == my_e) ++my_off;
        }
    }

    const uint32_t nt = (c + 3u) >> 2;
    const bool ih = (c >= 4u);
    const bool ic = (c > 0u && c < 4u);
    const uint32_t ihe = warp_scan_inc<32>(ih ? c : 0u, lane);
    const uint32_t iht = warp_scan_inc<32>(ih ? nt : 0u, lane);
    const uint32_t ice = warp_scan_inc<32>(ic ? c : 0u, lane);
    const uint32_t ict = warp_scan_inc<32>(ic ? 1u : 0u, lane);
    if (lane == 31) {
        s_w_he[warp] = static_cast<uint16_t>(ihe);
        s_w_ht[warp] = static_cast<uint16_t>(iht);
        s_w_ce[warp] = static_cast<uint16_t>(ice);
        s_w_ct[warp] = static_cast<uint16_t>(ict);
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t phe = warp_scan_inc<8>(lane < 8 ? static_cast<uint32_t>(s_w_he[lane]) : 0u, lane);
        const uint32_t pht = warp_scan_inc<8>(lane < 8 ? static_cast<uint32_t>(s_w_ht[lane]) : 0u, lane);
        const uint32_t pce = warp_scan_inc<8>(lane < 8 ? static_cast<uint32_t>(s_w_ce[lane]) : 0u, lane);
        const uint32_t pct = warp_scan_inc<8>(lane < 8 ? static_cast<uint32_t>(s_w_ct[lane]) : 0u, lane);
        if (lane < 8) {
            s_w_he[lane] = static_cast<uint16_t>(phe);
            s_w_ht[lane] = static_cast<uint16_t>(pht);
            s_w_ce[lane] = static_cast<uint16_t>(pce);
            s_w_ct[lane] = static_cast<uint16_t>(pct);
        }
    }
    __syncthreads();

    const uint32_t the = static_cast<uint32_t>(s_w_he[7]);
    const uint32_t tht = static_cast<uint32_t>(s_w_ht[7]);
    if (ih) {
        const uint32_t be = (warp > 0 ? static_cast<uint32_t>(s_w_he[warp - 1]) : 0u) + (ihe - c);
        const uint32_t bt = (warp > 0 ? static_cast<uint32_t>(s_w_ht[warp - 1]) : 0u) + (iht - nt);
        s_base[tid] = static_cast<uint16_t>(be);
        for (uint32_t k = 0u; k < nt; ++k) {
            grp->grp_expert[bt + k] = tid;
            grp->grp_start[bt + k] = static_cast<uint16_t>(be + k * 4u);
        }
    } else if (ic) {
        const uint32_t be = (warp > 0 ? static_cast<uint32_t>(s_w_ce[warp - 1]) : 0u) + (ice - c);
        const uint32_t bt = (warp > 0 ? static_cast<uint32_t>(s_w_ct[warp - 1]) : 0u) + (ict - 1u);
        const uint32_t ep = the + be;
        s_base[tid] = static_cast<uint16_t>(ep);
        grp->grp_expert[tht + bt] = tid;
        grp->grp_start[tht + bt] = static_cast<uint16_t>(ep);
    }
    if (tid == 255) {
        const uint32_t tt = tht + static_cast<uint32_t>(s_w_ct[7]);
        grp->grp_start[tt] = static_cast<uint16_t>(count);
        grp->n_groups = static_cast<int32_t>(tt);
    }
    __syncthreads();

    if (tid < count) {
        const uint32_t pos = static_cast<uint32_t>(s_base[my_e]) + my_off;
        grp->ent_slot[pos] = static_cast<uint16_t>(tid);
        grp->ent_tok[pos] = static_cast<uint16_t>(tid / kNused);
    }
}

__global__ void __launch_bounds__(256)
tf32x2_sk16_moe_router_kernel(const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
                              const float* __restrict__ x,
                              float* __restrict__ y1_acc, float* __restrict__ y2_acc,
                              uint32_t* __restrict__ done,
                              float* __restrict__ rl, float* __restrict__ sg,
                              int32_t* __restrict__ ids, float* __restrict__ wts,
                              PolyMoeGroups* __restrict__ grp, int rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bid = static_cast<int>(blockIdx.x);
    const int rb = bid / kSK;
    const int sk = bid - rb * kSK;
    const int o0 = rb * 16;
    const int k0_cta = sk * kKCta;

    __shared__ uint32_t s_xh[kMaxR][kKCta];
    __shared__ uint32_t s_xl[kMaxR][kKCta];
    __shared__ uint16_t s_wa[16][kKCta];
    __shared__ float s_red[8][16][8];
    __shared__ float s_sh[8][8];

    // 16 rows x 16 threads/row x 8 BF16 (16 B) = 256 threads, exact 16x128 tile.
    const int wr = tid >> 4;
    const int wc = tid & 15;
    const uint4 raw = ld_v4_cs(w1 + static_cast<size_t>(o0 + wr) * kNin + k0_cta + wc * 8);
    uint32_t* sw = reinterpret_cast<uint32_t*>(&s_wa[wr][wc * 8]);
    sw[0] = raw.x;
    sw[1] = raw.y;
    sw[2] = raw.z;
    sw[3] = raw.w;

    for (int idx = tid; idx < rows * kKCta; idx += 256) {
        const int r = idx / kKCta;
        const int c = idx - r * kKCta;
        const float fv = __ldg(x + static_cast<size_t>(r) * kNin + k0_cta + c);
        uint32_t hi, lo;
        split_f32_to_tf32(fv, hi, lo);
        s_xh[r][c] = hi;
        s_xl[r][c] = lo;
    }
    __syncthreads();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int kw_base = warp * kKW;
#pragma unroll
    for (int ks = 0; ks < kKW / 8; ++ks) {
        const int kk = kw_base + ks * 8;
        const uint32_t a0 = static_cast<uint32_t>(s_wa[g][kk + t]) << 16;
        const uint32_t a1 = static_cast<uint32_t>(s_wa[g + 8][kk + t]) << 16;
        const uint32_t a2 = static_cast<uint32_t>(s_wa[g][kk + t + 4]) << 16;
        const uint32_t a3 = static_cast<uint32_t>(s_wa[g + 8][kk + t + 4]) << 16;
        uint32_t b0 = 0u, b1 = 0u, l0 = 0u, l1 = 0u;
        if (g < rows) {
            b0 = s_xh[g][kk + t];
            b1 = s_xh[g][kk + t + 4];
            l0 = s_xl[g][kk + t];
            l1 = s_xl[g][kk + t + 4];
        }
        mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, l0, l1);
    }
    c0 += d0;
    c1 += d1;
    c2 += d2;
    c3 += d3;

    s_red[warp][g][2 * t + 0] = c0;
    s_red[warp][g][2 * t + 1] = c1;
    s_red[warp][g + 8][2 * t + 0] = c2;
    s_red[warp][g + 8][2 * t + 1] = c3;

    const bool do_sh = (rb == 0);
    if (do_sh) {
        const int lc = kw_base + lane;
        const bool ok_c = (lane < kKW);
        const float wv = ok_c ? __uint_as_float(static_cast<uint32_t>(__ldg(w2 + k0_cta + lc)) << 16) : 0.0f;
        for (int r = 0; r < rows; ++r) {
            const float a = warp_sum(ok_c ? (wv * __ldg(x + static_cast<size_t>(r) * kNin + k0_cta + lc)) : 0.0f);
            if (lane == 0) s_sh[warp][r] = a;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * rows; idx += 256) {
        const int tok = idx >> 4;
        const int rr = idx & 15;
        const float s = ((s_red[0][rr][tok] + s_red[1][rr][tok]) + (s_red[2][rr][tok] + s_red[3][rr][tok]))
                      + ((s_red[4][rr][tok] + s_red[5][rr][tok]) + (s_red[6][rr][tok] + s_red[7][rr][tok]));
        st_rel_gpu_f32(y1_acc + (static_cast<size_t>(sk) * kMaxR + tok) * kNout1 + o0 + rr, s);
    }
    if (do_sh && tid < rows) {
        const float s = ((s_sh[0][tid] + s_sh[1][tid]) + (s_sh[2][tid] + s_sh[3][tid]))
                      + ((s_sh[4][tid] + s_sh[5][tid]) + (s_sh[6][tid] + s_sh[7][tid]));
        st_rel_gpu_f32(y2_acc + static_cast<size_t>(sk) * kMaxR + tid, s);
    }

    __shared__ bool s_is_last;
    __syncthreads();
    if (tid == 0) {
        const uint32_t old = atomic_inc_acq_rel_gpu(done);
        s_is_last = (old == gridDim.x - 1u);
        if (s_is_last) st_rel_gpu_u32(done, 0u);
    }
    __syncthreads();
    if (s_is_last) {
        dev_redux_route_group_256<kSK>(y1_acc, y2_acc, rl, sg, rows, ids, wts, grp);
    }
#else
    (void) w1; (void) w2; (void) x; (void) y1_acc; (void) y2_acc; (void) done;
    (void) rl; (void) sg; (void) ids; (void) wts; (void) grp; (void) rows;
    __trap();
#endif
}

template <int RM>
__device__ __forceinline__ void vec4_row_dot(const uint16_t* __restrict__ w_row,
                                             const float* __restrict__ x,
                                             float (&acc)[RM],
                                             int wp_in_row, int lane) {
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.0f;
    // 2048 BF16s = 256 uint4s = 8 warps x 32 uint4s (1 uint4 per lane).
    const int k = wp_in_row * 256 + lane * 8;
    const uint4 raw = ld_v4_cs(w_row + k);
    const float w0 = __uint_as_float(raw.x << 16);
    const float w1 = __uint_as_float(raw.x & 0xffff0000u);
    const float w2 = __uint_as_float(raw.y << 16);
    const float w3 = __uint_as_float(raw.y & 0xffff0000u);
    const float w4 = __uint_as_float(raw.z << 16);
    const float w5 = __uint_as_float(raw.z & 0xffff0000u);
    const float w6 = __uint_as_float(raw.w << 16);
    const float w7 = __uint_as_float(raw.w & 0xffff0000u);
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        const float4 xa = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * kNin + k));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * kNin + k + 4));
        float s = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xa.z, w3 * xa.w)));
        s = fmaf(w4, xb.x, fmaf(w5, xb.y, fmaf(w6, xb.z, fmaf(w7, xb.w, s))));
        acc[r] = warp_sum(s);
    }
}

// Single-wave-friendly exact-FP32 BF16 router for Linux RTX 4090 D (sm_89, 114 SMs, 20..28 GiB):
// grid=256 (1 expert row/CTA), block=256 (8 warps/row = 1 uint4/lane), zero y1_acc/y2_acc scratch.
// Last CTA reads rl/sg via GPU-scope acquire and runs the identical REDUX top-8 + PolyMoeGroups epilogue.
template <int RM>
__global__ void __launch_bounds__(256)
router_vec4_gemv_256_fused_kernel(const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
                                  const float* __restrict__ x, uint32_t* __restrict__ done,
                                  float* __restrict__ rl, float* __restrict__ sg,
                                  int32_t* __restrict__ ids, float* __restrict__ wts,
                                  PolyMoeGroups* __restrict__ grp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);

    __shared__ float s_red[8][RM];
    __shared__ float s_sh[8][RM];
    float acc[RM];
    vec4_row_dot<RM>(w1 + static_cast<size_t>(bid) * kNin, x, acc, warp, lane);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) s_red[warp][r] = acc[r];
    }
    if (bid == 0) {
        vec4_row_dot<RM>(w2, x, acc, warp, lane);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RM; ++r) s_sh[warp][r] = acc[r];
        }
    }
    __syncthreads();
    if (bid == 0 && tid < RM) {
        const float s = ((s_sh[0][tid] + s_sh[1][tid]) + (s_sh[2][tid] + s_sh[3][tid]))
                      + ((s_sh[4][tid] + s_sh[5][tid]) + (s_sh[6][tid] + s_sh[7][tid]));
        st_rel_gpu_f32(sg + tid, s);
    }
    if (tid < RM) {
        const float s = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]))
                      + ((s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid]));
        st_rel_gpu_f32(rl + static_cast<size_t>(tid) * kNout1 + bid, s);
    }

    __shared__ bool s_is_last;
    __syncthreads();
    if (tid == 0) {
        const uint32_t old = atomic_inc_acq_rel_gpu(done);
        s_is_last = (old == gridDim.x - 1u);
        if (s_is_last) st_rel_gpu_u32(done, 0u);
    }
    __syncthreads();
    if (s_is_last) {
        dev_redux_route_group_256<1, false>(nullptr, nullptr, rl, sg, RM, ids, wts, grp);
    }
#else
    (void) w1; (void) w2; (void) x; (void) done;
    (void) rl; (void) sg; (void) ids; (void) wts; (void) grp;
    __trap();
#endif
}

inline void launch_router_vec4_gemv_256_fused(int rows, const uint16_t* w1, const uint16_t* w2,
                                              const float* x, uint32_t* done,
                                              float* rl, float* sg, int32_t* ids, float* wts,
                                              PolyMoeGroups* grp, cudaStream_t cs) noexcept {
    switch (rows) {
    case 1:
        router_vec4_gemv_256_fused_kernel<1><<<kNout1, 256, 0, cs>>>(w1, w2, x, done, rl, sg, ids, wts, grp);
        break;
    case 2:
        router_vec4_gemv_256_fused_kernel<2><<<kNout1, 256, 0, cs>>>(w1, w2, x, done, rl, sg, ids, wts, grp);
        break;
    case 3:
        router_vec4_gemv_256_fused_kernel<3><<<kNout1, 256, 0, cs>>>(w1, w2, x, done, rl, sg, ids, wts, grp);
        break;
    case 4:
        router_vec4_gemv_256_fused_kernel<4><<<kNout1, 256, 0, cs>>>(w1, w2, x, done, rl, sg, ids, wts, grp);
        break;
    case 5:
        router_vec4_gemv_256_fused_kernel<5><<<kNout1, 256, 0, cs>>>(w1, w2, x, done, rl, sg, ids, wts, grp);
        break;
    case 6:
        router_vec4_gemv_256_fused_kernel<6><<<kNout1, 256, 0, cs>>>(w1, w2, x, done, rl, sg, ids, wts, grp);
        break;
    case 7:
        router_vec4_gemv_256_fused_kernel<7><<<kNout1, 256, 0, cs>>>(w1, w2, x, done, rl, sg, ids, wts, grp);
        break;
    default:
        router_vec4_gemv_256_fused_kernel<8><<<kNout1, 256, 0, cs>>>(w1, w2, x, done, rl, sg, ids, wts, grp);
        break;
    }
}

inline bool kernel_has_sm80_code(int dev, cudaStream_t cs) noexcept {
    static std::atomic<int8_t> cache[32] = {};
    if (dev >= 0 && dev < 32) {
        const int8_t v = cache[dev].load(std::memory_order_acquire);
        if (v != 0) return v > 0;
    }
    if (stream_is_capturing(cs)) return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, tf32x2_sk16_moe_router_kernel) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = (fa.ptxVersion >= 80 && fa.binaryVersion >= 80);
    if (dev >= 0 && dev < 32) {
        cache[dev].store(ok ? int8_t{1} : int8_t{-1}, std::memory_order_release);
    }
    return ok;
}

}  // namespace strata::poly::moe_router_sm120_detail

namespace strata::poly {

bool cuda_sm120_moe_router_prepare(const void* owner, int n_layers, int n_embd, int n_expert, int n_used,
                                   bool all_cached, bool split, void* stream) noexcept {
    namespace d = moe_router_sm120_detail;
    if (owner == nullptr || n_layers <= 0 || !d::shape_eligible(n_embd, n_expert, n_used)) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (!d::hw_eligible(dev, all_cached, split)) return false;
    if (!d::kernel_has_sm80_code(dev, cs)) return false;
    (void) d::is_sm89_24g_linux_114sm(dev, cs);
    std::lock_guard<std::mutex> lock(d::scratch_mutex());
    d::ScratchEntry e{};
    return d::alloc_scratch_locked(dev, owner, n_layers, cs, e);
}

void cuda_sm120_moe_router_release(const void* owner) noexcept {
    namespace d = moe_router_sm120_detail;
    if (owner == nullptr) return;
    std::lock_guard<std::mutex> lock(d::scratch_mutex());
    auto& tbl = d::scratch_table();
    for (size_t i = 0; i < tbl.size();) {
        if (tbl[i].owner == owner) {
            int prev_dev = -1;
            const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
            if (!have_prev) (void) cudaGetLastError();
            bool dev_ok = false;
            if (tbl[i].dev >= 0) {
                if (have_prev && prev_dev == tbl[i].dev) {
                    dev_ok = true;
                } else {
                    dev_ok = (cudaSetDevice(tbl[i].dev) == cudaSuccess);
                    if (!dev_ok) (void) cudaGetLastError();
                }
            }
            if (dev_ok) {
                d::free_entry(tbl[i]);
            } else {
                tbl[i].y1_acc = nullptr;
                tbl[i].y2_acc = nullptr;
                tbl[i].done = nullptr;
                tbl[i].n_layers = 0;
            }
            if (have_prev && dev_ok && prev_dev != tbl[i].dev) {
                if (cudaSetDevice(prev_dev) != cudaSuccess) (void) cudaGetLastError();
            }
            tbl.erase(tbl.begin() + static_cast<ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
}

bool cuda_sm120_moe_router_bf16_shgate_route(const void* owner, int il, int n_layers,
                                             bool all_cached, bool split,
                                             const void* w1, const void* w2, const float* x,
                                             float* rl, float* sg, int32_t* ids, float* wts, void* grp_dst,
                                             int n_embd, int n_expert, int n_used, int rows,
                                             void* stream) noexcept {
    namespace d = moe_router_sm120_detail;
    if (owner == nullptr || w1 == nullptr || w2 == nullptr || x == nullptr ||
        rl == nullptr || sg == nullptr || ids == nullptr || wts == nullptr) {
        return false;
    }
    if (il < 0 || n_layers <= 0 || il >= n_layers || rows < 1 || rows > d::kMaxR) return false;
    if (!d::shape_eligible(n_embd, n_expert, n_used)) return false;
    if (((reinterpret_cast<uintptr_t>(w1) | reinterpret_cast<uintptr_t>(w2) |
          reinterpret_cast<uintptr_t>(x)) & 15u) != 0u) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(rl) | reinterpret_cast<uintptr_t>(sg) |
          reinterpret_cast<uintptr_t>(ids) | reinterpret_cast<uintptr_t>(wts)) & 3u) != 0u) {
        return false;
    }
    if (grp_dst != nullptr && (rows < 2 || (reinterpret_cast<uintptr_t>(grp_dst) & 3u) != 0u)) return false;
    {
        const size_t rl_bytes = static_cast<size_t>(rows) * static_cast<size_t>(d::kNout1) * sizeof(float);
        const size_t sg_bytes = static_cast<size_t>(rows) * sizeof(float);
        const size_t x_bytes = static_cast<size_t>(rows) * static_cast<size_t>(d::kNin) * sizeof(float);
        const size_t w1_bytes = static_cast<size_t>(d::kNout1) * static_cast<size_t>(d::kNin) * sizeof(uint16_t);
        const size_t w2_bytes = static_cast<size_t>(d::kNin) * sizeof(uint16_t);
        if (d::ranges_overlap(rl, rl_bytes, sg, sg_bytes) ||
            d::ranges_overlap(rl, rl_bytes, x, x_bytes) ||
            d::ranges_overlap(sg, sg_bytes, x, x_bytes) ||
            d::ranges_overlap(rl, rl_bytes, w1, w1_bytes) ||
            d::ranges_overlap(rl, rl_bytes, w2, w2_bytes) ||
            d::ranges_overlap(sg, sg_bytes, w1, w1_bytes) ||
            d::ranges_overlap(sg, sg_bytes, w2, w2_bytes)) {
            return false;
        }
    }

    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (!d::hw_eligible(dev, all_cached, split)) return false;
    if (!d::kernel_has_sm80_code(dev, cs)) return false;
    d::ScratchEntry e{};
    {
        std::lock_guard<std::mutex> lock(d::scratch_mutex());
        bool found = false;
        for (const auto& cur : d::scratch_table()) {
            if (cur.dev == dev && cur.owner == owner && cur.n_layers >= n_layers &&
                cur.y1_acc && cur.y2_acc && cur.done) {
                e = cur;
                found = true;
                break;
            }
        }
        if (!found) {
            if (!d::alloc_scratch_locked(dev, owner, n_layers, cs, e)) return false;
        }
    }

    float* y1_acc = e.y1_acc + static_cast<size_t>(il) * d::kSK * d::kMaxR * d::kNout1;
    float* y2_acc = e.y2_acc + static_cast<size_t>(il) * d::kSK * d::kMaxR;
    uint32_t* done = e.done + il;
    if (d::is_sm89_24g_linux_114sm(dev, cs)) {
        d::launch_router_vec4_gemv_256_fused(
            rows, static_cast<const uint16_t*>(w1), static_cast<const uint16_t*>(w2), x,
            done, rl, sg, ids, wts, static_cast<PolyMoeGroups*>(grp_dst), cs);
    } else {
        d::tf32x2_sk16_moe_router_kernel<<<d::kGrid, 256, 0, cs>>>(
            static_cast<const uint16_t*>(w1), static_cast<const uint16_t*>(w2), x,
            y1_acc, y2_acc, done, rl, sg, ids, wts,
            static_cast<PolyMoeGroups*>(grp_dst), rows);
    }
    if (cudaPeekAtLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    d::launch_counter_ref().fetch_add(1u, std::memory_order_relaxed);
    return true;
}

uint64_t cuda_sm120_moe_router_launch_count_for_test() noexcept {
    return moe_router_sm120_detail::launch_counter_ref().load(std::memory_order_relaxed);
}

void cuda_sm120_moe_router_reset_launch_count_for_test() noexcept {
    moe_router_sm120_detail::launch_counter_ref().store(0u, std::memory_order_relaxed);
}

void cuda_sm120_moe_router_debug_scratch_for_test(const void* owner, const float** y1_acc,
                                                  const float** y2_acc, const uint32_t** done,
                                                  int* n_layers) noexcept {
    namespace d = moe_router_sm120_detail;
    if (y1_acc) *y1_acc = nullptr;
    if (y2_acc) *y2_acc = nullptr;
    if (done) *done = nullptr;
    if (n_layers) *n_layers = 0;
    if (owner == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    std::lock_guard<std::mutex> lock(d::scratch_mutex());
    for (const auto& cur : d::scratch_table()) {
        if (cur.dev == dev && cur.owner == owner) {
            if (y1_acc) *y1_acc = cur.y1_acc;
            if (y2_acc) *y2_acc = cur.y2_acc;
            if (done) *done = cur.done;
            if (n_layers) *n_layers = cur.n_layers;
            return;
        }
    }
}

}  // namespace strata::poly

#endif
