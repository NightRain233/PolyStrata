// src/poly/moe_nvfp4_sm120.cu - Blackwell sm_120a grouped MoE-NVFP4 decode & batch operators.
//
// Built for arch-specific 12xa targets (engine/cmake/strata_poly.cmake).  On non-12xa targets or toolkits older
// than CUDA 12.8, the kernels compile empty and moe_nvfp4_sm120_built() returns false.
#include "moe_nvfp4_sm120.hpp"

#include "batch_df2_policy.hpp"
#include "cuda_hw_topo.hpp"
#include "nvfp4_x2.hpp"
#include "nvfp4_x2_quant.hpp"
#include "poly_env.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef STRATA_X2_HAS_FP4
#include <cuda/annotated_ptr>
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(STRATA_X2_HAS_FP4) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define STRATA_MOE_NVFP4_SM120_ARCH 1
#endif

namespace strata::poly {
namespace {

using namespace x2;

constexpr int kMaxDevs = 64;
constexpr size_t kMaxStreamStates = 64;
constexpr int kFastHistExperts = 512;

struct WideGroups {
    int32_t n_groups;
    int32_t n_entries;
    int32_t grp_expert[kMoeNvfp4Sm120MaxSlots];
    uint16_t grp_start[kMoeNvfp4Sm120MaxSlots + 1];
    uint16_t ent_slot[kMoeNvfp4Sm120MaxSlots];
    uint16_t ent_tok[kMoeNvfp4Sm120MaxSlots];
    int32_t ent_expert[kMoeNvfp4Sm120MaxSlots];
};

struct StreamScratch {
    cudaStream_t key_stream = nullptr;
    WideGroups* grp = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* hq = nullptr;
    size_t xq_bytes = 0;
    size_t hq_bytes = 0;
    // Retired buffers kept alive until moe_nvfp4_sm120_release() so previously captured graphs never dangle.
    std::vector<void*> retired;
};

struct DeviceScratchTable {
    std::vector<StreamScratch> slots;
};

struct ScratchSnapshot {
    WideGroups* grp = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* hq = nullptr;
    size_t xq_bytes = 0;
    size_t hq_bytes = 0;
};

std::atomic<int> g_override{-1};
std::atomic<int> g_l2_stream_override{-1};
std::atomic<int> g_l2_stream_env_cache{-2};  // -2 = uninit, -1 = unset, 0 = explicit off, 1 = explicit on
std::atomic<int> g_built_known[kMaxDevs];  // 0 = unknown, 1 = no, 2 = yes
std::mutex g_built_mu;
DeviceScratchTable g_dev_tables[kMaxDevs];
std::mutex g_scratch_mu;

inline cudaStream_t to_cuda_stream(void* s) noexcept { return static_cast<cudaStream_t>(s); }

// Tight static upper bound on emitted tiles for fixed-grid CUDA Graph capture:
// sum_{e: c_e >= 1} ceil(c_e / B) <= floor((rr + (B - 1) * min(n_expert + 1, rr)) / B).
// The +1 accounts for the sentinel group (-1) if any out-of-range expert IDs are present.
inline int max_tiles_bound(int rr, int n_expert, int tile_cn) noexcept {
    if (rr <= 0) return 0;
    const int e_cap = (n_expert > 0 && n_expert + 1 < rr) ? (n_expert + 1) : rr;
    const int bound = (rr + (tile_cn - 1) * e_cap) / tile_cn;
    return std::min(rr, std::max(1, bound));
}

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("moe_nvfp4_sm120: ") + what + ": " + cudaGetErrorString(e));
    }
}

#ifdef STRATA_X2_HAS_FP4
__global__ void moe_nvfp4_probe_kernel(int* has) {
#ifdef STRATA_MOE_NVFP4_SM120_ARCH
    *has = 1;
#else
    *has = 0;
#endif
}
#endif

// ---------------- Low-level Blackwell Device Helpers (STACK:0 LOCAL:0) ----------------

#ifdef STRATA_MOE_NVFP4_SM120_ARCH

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t b) {
    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b), __NV_E2M1);
    return __half22float2(__half2(h2));
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t s) { return ue4m3_value(s); }

// Inline SFU __expf avoids libdevice call-frame stack spills in the GEMV path (< 2e-7 relative error).
__device__ __forceinline__ float swiglu_clamp_gemv(float raw_g, float raw_u, float s_gate, float s_up, float limit) {
    const float g = fminf(raw_g * s_gate, limit);
    const float u = fminf(fmaxf(raw_u * s_up, -limit), limit);
    return (g / (1.0f + __expf(-g))) * u;
}

// Exact expf matches strata::poly::nvfp4_x2_swiglu_quantize() bit-for-bit.
__device__ __forceinline__ float swiglu_clamp_exact(float raw_g, float raw_u, float s_gate, float s_up, float limit) {
    const float g = fminf(raw_g * s_gate, limit);
    const float u = fminf(fmaxf(raw_u * s_up, -limit), limit);
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int WIDTH = 32>
__device__ __forceinline__ uint32_t warp_scan_inc_u32(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < WIDTH; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
// Use libcu++ cuda::access_property::streaming (NEVER raw createpolicy.fractional PTX on sm_120a,
// which can make CUDA 13.0 ptxas allocate an odd uniform register desc[UR1] and trap!).
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cuda::access_property ap(cuda::access_property::streaming{});
    return static_cast<uint64_t>(ap);
#else
    return 0ULL;
#endif
}
__device__ __forceinline__ void cp_async16_cg_evict(void* dst, const void* src, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "l"(policy) : "memory");
#else
    (void) policy;
    cp_async16_cg(dst, src);
#endif
}
template <bool STREAM_W>
__device__ __forceinline__ uint32_t ld_w_u32(const uint32_t* p) {
    if constexpr (STREAM_W) return __ldcs(p);
    else return __ldg(p);
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ uint32_t smem_ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float* d, const uint32_t* a, uint32_t b0, uint32_t b1,
                                                   uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ float dot16_raw_fp32(uint32_t u0, uint32_t u1, float d,
                                                float4 a0, float4 a1, float4 a2, float4 a3) {
    const float2 w0 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0));
    const float2 w1 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 8));
    const float2 w2 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 16));
    const float2 w3 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 24));
    float sl = fmaf(w0.x, a0.x, fmaf(w1.x, a0.y, fmaf(w2.x, a0.z, w3.x * a0.w)));
    float sh = fmaf(w0.y, a2.x, fmaf(w1.y, a2.y, fmaf(w2.y, a2.z, w3.y * a2.w)));

    const float2 w4 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1));
    const float2 w5 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 8));
    const float2 w6 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 16));
    const float2 w7 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 24));
    sl = fmaf(w4.x, a1.x, fmaf(w5.x, a1.y, fmaf(w6.x, a1.z, fmaf(w7.x, a1.w, sl))));
    sh = fmaf(w4.y, a3.x, fmaf(w5.y, a3.y, fmaf(w6.y, a3.z, fmaf(w7.y, a3.w, sh))));
    return d * (sl + sh);
}

__device__ __forceinline__ float dot8_decoded_fp32(float2 w0, float2 w1, float2 w2, float2 w3,
                                                   const float4* __restrict__ x4, int half) {
    const float4 a_lo = __ldg(x4 + half);
    const float4 a_hi = __ldg(x4 + 2 + half);
    const float s_lo = fmaf(w0.x, a_lo.x, fmaf(w1.x, a_lo.y, fmaf(w2.x, a_lo.z, w3.x * a_lo.w)));
    const float s_hi = fmaf(w0.y, a_hi.x, fmaf(w1.y, a_hi.y, fmaf(w2.y, a_hi.z, w3.y * a_hi.w)));
    return s_lo + s_hi;
}

#endif  // STRATA_MOE_NVFP4_SM120_ARCH

// ---------------- Kernel 0: Wide GPU SMEM-Histogram Hot-First Tiled Grouper (rr <= 2048) ----------------

template <int TILE_CN>
__global__ void __launch_bounds__(512)
nvfp4_moe_group_wide_kernel(const int32_t* __restrict__ ids, int count, int n_used, int n_expert,
                            WideGroups* __restrict__ out) {
#ifdef STRATA_MOE_NVFP4_SM120_ARCH
    __shared__ uint32_t s_cnt[kFastHistExperts];
    __shared__ uint16_t s_base[kFastHistExperts];
    __shared__ uint16_t s_w_hot_ent[16];
    __shared__ uint16_t s_w_hot_tile[16];
    __shared__ uint16_t s_w_cold_ent[16];
    __shared__ uint16_t s_w_cold_tile[16];
    __shared__ uint32_t s_oob;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t fast_lim =
        static_cast<uint32_t>(n_expert < kFastHistExperts ? (n_expert > 0 ? n_expert : 0) : kFastHistExperts);

    s_cnt[tid] = 0u;
    if (tid == 0) s_oob = 0u;
    __syncthreads();

    int32_t my_e[4];
    uint16_t my_off[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 512;
        if (idx < count) {
            const int32_t e = ids[idx];
            my_e[k] = e;
            if (static_cast<uint32_t>(e) < fast_lim) {
                my_off[k] = static_cast<uint16_t>(atomicAdd(&s_cnt[e], 1u));
            } else {
                atomicOr(&s_oob, 1u);
                my_off[k] = 0u;
            }
        } else {
            my_e[k] = -1;
            my_off[k] = 0u;
        }
    }
    __syncthreads();

    if (s_oob != 0u) {
        if (tid == 0) {
            auto norm_exp = [n_expert](int32_t raw) -> int32_t {
                return (raw >= 0 && raw < n_expert) ? raw : -1;
            };
            int tile = 0;
            int pos = 0;
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < count; ++i) {
                    const int32_t e = norm_exp(ids[i]);
                    bool seen = false;
                    for (int k = 0; k < i; ++k) {
                        if (norm_exp(ids[k]) == e) {
                            seen = true;
                            break;
                        }
                    }
                    if (seen) continue;
                    int c = 0;
                    for (int k = i; k < count; ++k) {
                        if (norm_exp(ids[k]) == e) ++c;
                    }
                    const bool hot = (c >= TILE_CN);
                    if ((pass == 0 && !hot) || (pass == 1 && hot)) continue;
                    const int nt = (c + TILE_CN - 1) / TILE_CN;
                    for (int t = 0; t < nt; ++t) {
                        out->grp_expert[tile] = e;
                        out->grp_start[tile] = static_cast<uint16_t>(pos + t * TILE_CN);
                        ++tile;
                    }
                    // Store a valid in-range expert index in ent_expert so nvfp4_x2_swiglu_quantize() never reads OOB
                    // on per-expert scale tables; grp_expert stays -1 so GU and Down write exact zeros for these rows.
                    const int32_t safe_ent_e = (e >= 0) ? e : 0;
                    for (int k = i; k < count; ++k) {
                        if (norm_exp(ids[k]) == e) {
                            out->ent_slot[pos] = static_cast<uint16_t>(k);
                            out->ent_tok[pos] = static_cast<uint16_t>(k / n_used);
                            out->ent_expert[pos] = safe_ent_e;
                            ++pos;
                        }
                    }
                }
            }
            out->grp_start[tile] = static_cast<uint16_t>(count);
            out->n_groups = tile;
            out->n_entries = count;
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

    const uint32_t inc_hot_ent = warp_scan_inc_u32<32>(c_hot, lane);
    const uint32_t inc_hot_tile = warp_scan_inc_u32<32>(nt_hot, lane);
    const uint32_t inc_cold_ent = warp_scan_inc_u32<32>(c_cold, lane);
    const uint32_t inc_cold_tile = warp_scan_inc_u32<32>(nt_cold, lane);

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

        const uint32_t p_he = warp_scan_inc_u32<16>(w_he, lane);
        const uint32_t p_ht = warp_scan_inc_u32<16>(w_ht, lane);
        const uint32_t p_ce = warp_scan_inc_u32<16>(w_ce, lane);
        const uint32_t p_ct = warp_scan_inc_u32<16>(w_ct, lane);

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
        for (uint32_t t = 0u; t < nt; ++t) {
            out->grp_expert[base_tile_hot + t] = static_cast<int32_t>(tid);
            out->grp_start[base_tile_hot + t] =
                static_cast<uint16_t>(base_ent_hot + t * static_cast<uint32_t>(TILE_CN));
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
        out->n_entries = count;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 512;
        if (idx < count) {
            const int32_t e = my_e[k];
            const uint32_t pos = static_cast<uint32_t>(s_base[e]) + static_cast<uint32_t>(my_off[k]);
            out->ent_slot[pos] = static_cast<uint16_t>(idx);
            out->ent_tok[pos] = static_cast<uint16_t>(idx / n_used);
            out->ent_expert[pos] = e;
        }
    }
#endif
}

// ============================================================================================================
// PATH 1: R = 1..5 (or 1..8 with L2-stream) Fused FP32-Activation NVFP4 GEMV (100% STACK:0 LOCAL:0)
// ============================================================================================================

template <int NT, int MAX_CN, bool STREAM_W = false>
__global__ void __launch_bounds__(NT, 2)
nvfp4_gu_swiglu_gemv_kernel(const void* const* __restrict__ table, const int32_t* __restrict__ ids,
                            const WideGroups* __restrict__ grp, size_t up_off, size_t gu_row,
                            const float* __restrict__ x, float* __restrict__ h,
                            const float* __restrict__ gate_scale, const float* __restrict__ up_scale,
                            float limit, int n_expert, int rr, int n_used, int n_embd, int n_ff) {
#ifdef STRATA_MOE_NVFP4_SM120_ARCH
    constexpr int kWarps = NT / 32;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp;

    const uint8_t* blob = (expert >= 0 && expert < n_expert)
                              ? static_cast<const uint8_t*>(table[expert])
                              : nullptr;
    if (blob == nullptr) {
        if (r < n_ff && lane == 0) {
            for (int idx = e0; idx < e1; ++idx) {
                h[static_cast<size_t>(idx) * n_ff + r] = 0.0f;
            }
        }
        return;
    }

    const int safe_r = (r < n_ff) ? r : (n_ff - 1);
    const uint8_t* gw = blob + static_cast<size_t>(safe_r) * gu_row;
    const uint8_t* uw = blob + up_off + static_cast<size_t>(safe_r) * gu_row;
    const float s_gate = gate_scale ? gate_scale[expert] : 1.0f;
    const float s_up = up_scale ? up_scale[expert] : 1.0f;
    const int n_sb = n_embd >> 4;

    auto run_cn1 = [&](int entry_idx, int tok_idx) {
        const float* xr = x + static_cast<size_t>(tok_idx) * n_embd;
        float ag = 0.0f, au = 0.0f;
        for (int sb = lane; sb < n_sb; sb += 32) {
            const int blk = sb >> 2;
            const int sub = sb & 3;
            const size_t blk_off = static_cast<size_t>(blk) * kBlockBytes;
            const size_t qs_off = blk_off + 4u + static_cast<size_t>(sub) * 8u;

            const uint32_t dpg = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(gw + blk_off));
            const uint32_t u0g = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(gw + qs_off));
            const uint32_t u1g = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(gw + qs_off + 4u));
            const uint32_t dpu = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(uw + blk_off));
            const uint32_t u0u = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(uw + qs_off));
            const uint32_t u1u = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(uw + qs_off + 4u));

            const float4* x4 = reinterpret_cast<const float4*>(xr + sb * 16);
            const float4 a0 = __ldg(x4 + 0);
            const float4 a1 = __ldg(x4 + 1);
            const float4 a2 = __ldg(x4 + 2);
            const float4 a3 = __ldg(x4 + 3);

            const float dg = ue4m3_to_f32(static_cast<uint8_t>((dpg >> (8 * sub)) & 0xFFu));
            const float du = ue4m3_to_f32(static_cast<uint8_t>((dpu >> (8 * sub)) & 0xFFu));
            ag += dot16_raw_fp32(u0g, u1g, dg, a0, a1, a2, a3);
            au += dot16_raw_fp32(u0u, u1u, du, a0, a1, a2, a3);
        }
        const float gv = warp_sum_f32(ag);
        const float uv = warp_sum_f32(au);
        if (lane == 0) h[static_cast<size_t>(entry_idx) * n_ff + r] = swiglu_clamp_gemv(gv, uv, s_gate, s_up, limit);
    };

    if constexpr (MAX_CN == 1) {
        if (r >= n_ff) return;
        run_cn1(e0, e0 / n_used);
    } else {
        __shared__ int s_tok[MAX_CN];
        for (int c0 = e0; c0 < e1; c0 += MAX_CN) {
            const int cn = min(MAX_CN, e1 - c0);
            if (tid < cn) {
                s_tok[tid] = (grp != nullptr) ? static_cast<int>(grp->ent_tok[c0 + tid]) : ((c0 + tid) / n_used);
            }
            __syncthreads();

            if (r < n_ff) {
                if (cn == 1) {
                    run_cn1(c0, s_tok[0]);
                } else {
                    float acc_g[MAX_CN], acc_u[MAX_CN];
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        acc_g[j] = 0.0f;
                        acc_u[j] = 0.0f;
                    }
                    for (int sb = lane; sb < n_sb; sb += 32) {
                        const int blk = sb >> 2;
                        const int sub = sb & 3;
                        const size_t blk_off = static_cast<size_t>(blk) * kBlockBytes;
                        const size_t qs_off = blk_off + 4u + static_cast<size_t>(sub) * 8u;

                        const uint32_t dpg = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(gw + blk_off));
                        const uint32_t u0g = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(gw + qs_off));
                        const uint32_t u1g = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(gw + qs_off + 4u));
                        const uint32_t dpu = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(uw + blk_off));
                        const uint32_t u0u = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(uw + qs_off));
                        const uint32_t u1u = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(uw + qs_off + 4u));

                        const float dg = ue4m3_to_f32(static_cast<uint8_t>((dpg >> (8 * sub)) & 0xFFu));
                        const float du = ue4m3_to_f32(static_cast<uint8_t>((dpu >> (8 * sub)) & 0xFFu));

                        {
                            const float2 w0 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0g));
                            const float2 w1 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0g >> 8));
                            const float2 w2 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0g >> 16));
                            const float2 w3 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0g >> 24));
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j < cn) {
                                    const float4* x4 = reinterpret_cast<const float4*>(
                                        x + static_cast<size_t>(s_tok[j]) * n_embd + sb * 16);
                                    acc_g[j] = fmaf(dg, dot8_decoded_fp32(w0, w1, w2, w3, x4, 0), acc_g[j]);
                                }
                            }
                        }
                        {
                            const float2 w4 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1g));
                            const float2 w5 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1g >> 8));
                            const float2 w6 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1g >> 16));
                            const float2 w7 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1g >> 24));
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j < cn) {
                                    const float4* x4 = reinterpret_cast<const float4*>(
                                        x + static_cast<size_t>(s_tok[j]) * n_embd + sb * 16);
                                    acc_g[j] = fmaf(dg, dot8_decoded_fp32(w4, w5, w6, w7, x4, 1), acc_g[j]);
                                }
                            }
                        }
                        {
                            const float2 w0 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0u));
                            const float2 w1 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0u >> 8));
                            const float2 w2 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0u >> 16));
                            const float2 w3 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0u >> 24));
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j < cn) {
                                    const float4* x4 = reinterpret_cast<const float4*>(
                                        x + static_cast<size_t>(s_tok[j]) * n_embd + sb * 16);
                                    acc_u[j] = fmaf(du, dot8_decoded_fp32(w0, w1, w2, w3, x4, 0), acc_u[j]);
                                }
                            }
                        }
                        {
                            const float2 w4 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1u));
                            const float2 w5 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1u >> 8));
                            const float2 w6 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1u >> 16));
                            const float2 w7 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1u >> 24));
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j < cn) {
                                    const float4* x4 = reinterpret_cast<const float4*>(
                                        x + static_cast<size_t>(s_tok[j]) * n_embd + sb * 16);
                                    acc_u[j] = fmaf(du, dot8_decoded_fp32(w4, w5, w6, w7, x4, 1), acc_u[j]);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        if (j < cn) {
                            const float gv = warp_sum_f32(acc_g[j]);
                            const float uv = warp_sum_f32(acc_u[j]);
                            if (lane == 0) {
                                h[static_cast<size_t>(c0 + j) * n_ff + r] =
                                    swiglu_clamp_gemv(gv, uv, s_gate, s_up, limit);
                            }
                        }
                    }
                }
            }
            if (c0 + MAX_CN < e1) __syncthreads();
        }
    }
#endif
}

template <int NT, int MAX_CN, int RPW, bool STREAM_W = false>
__global__ void __launch_bounds__(NT, (MAX_CN >= 8 && NT >= 256) ? 1 : 2)
nvfp4_down_gemv_kernel(const void* const* __restrict__ table, const int32_t* __restrict__ ids,
                       const WideGroups* __restrict__ grp, size_t down_off, size_t d_row,
                       const float* __restrict__ h, float* __restrict__ out,
                       int n_expert, int rr, int n_ff, int n_embd) {
#ifdef STRATA_MOE_NVFP4_SM120_ARCH
    constexpr int kWarps = NT / 32;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_base = static_cast<int>(blockIdx.x) * (kWarps * RPW) + warp * RPW;

    const uint8_t* blob = (expert >= 0 && expert < n_expert)
                              ? static_cast<const uint8_t*>(table[expert])
                              : nullptr;
    if (blob == nullptr) {
        if (r_base < n_embd && lane == 0) {
            for (int idx = e0; idx < e1; ++idx) {
                const int dst_slot = (MAX_CN == 1 || grp == nullptr) ? idx : static_cast<int>(grp->ent_slot[idx]);
#pragma unroll
                for (int p = 0; p < RPW; ++p) {
                    const int r = r_base + p;
                    if (r < n_embd) out[static_cast<size_t>(dst_slot) * n_embd + r] = 0.0f;
                }
            }
        }
        return;
    }

    const uint8_t* w_base = blob + down_off;
    const int n_sb = n_ff >> 4;

    auto run_cn1 = [&](int entry_idx, int dst_slot) {
        const float* hr = h + static_cast<size_t>(entry_idx) * n_ff;
        float acc[RPW];
#pragma unroll
        for (int p = 0; p < RPW; ++p) acc[p] = 0.0f;

        for (int sb = lane; sb < n_sb; sb += 32) {
            const int blk = sb >> 2;
            const int sub = sb & 3;
            const size_t blk_off = static_cast<size_t>(blk) * kBlockBytes;
            const size_t qs_off = blk_off + 4u + static_cast<size_t>(sub) * 8u;
            const float4* h4 = reinterpret_cast<const float4*>(hr + sb * 16);
            const float4 a0 = __ldg(h4 + 0);
            const float4 a1 = __ldg(h4 + 1);
            const float4 a2 = __ldg(h4 + 2);
            const float4 a3 = __ldg(h4 + 3);

            uint32_t dp_arr[RPW], u0_arr[RPW], u1_arr[RPW];
#pragma unroll
            for (int p = 0; p < RPW; ++p) {
                const int r = r_base + p;
                if (r < n_embd) {
                    const uint8_t* wr = w_base + static_cast<size_t>(r) * d_row;
                    dp_arr[p] = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(wr + blk_off));
                    u0_arr[p] = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(wr + qs_off));
                    u1_arr[p] = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(wr + qs_off + 4u));
                } else {
                    dp_arr[p] = 0u;
                    u0_arr[p] = 0u;
                    u1_arr[p] = 0u;
                }
            }
#pragma unroll
            for (int p = 0; p < RPW; ++p) {
                if (r_base + p < n_embd) {
                    const float dw = ue4m3_to_f32(static_cast<uint8_t>((dp_arr[p] >> (8 * sub)) & 0xFFu));
                    acc[p] += dot16_raw_fp32(u0_arr[p], u1_arr[p], dw, a0, a1, a2, a3);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            const int r = r_base + p;
            if (r < n_embd) {
                const float v = warp_sum_f32(acc[p]);
                if (lane == 0) out[static_cast<size_t>(dst_slot) * n_embd + r] = v;
            }
        }
    };

    if constexpr (MAX_CN == 1) {
        if (r_base >= n_embd) return;
        run_cn1(e0, e0);
    } else {
        __shared__ int s_slot[MAX_CN];
        for (int c0 = e0; c0 < e1; c0 += MAX_CN) {
            const int cn = min(MAX_CN, e1 - c0);
            if (tid < cn) {
                s_slot[tid] = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + tid]) : (c0 + tid);
            }
            __syncthreads();

            if (r_base < n_embd) {
                if (cn == 1) {
                    run_cn1(c0, s_slot[0]);
                } else {
#pragma unroll 1
                    for (int p = 0; p < RPW; ++p) {
                        const int r = r_base + p;
                        if (r >= n_embd) break;
                        const uint8_t* wr = w_base + static_cast<size_t>(r) * d_row;

                        float acc[MAX_CN];
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) acc[j] = 0.0f;

#pragma unroll 1
                        for (int sb = lane; sb < n_sb; sb += 32) {
                            const int blk = sb >> 2;
                            const int sub = sb & 3;
                            const size_t blk_off = static_cast<size_t>(blk) * kBlockBytes;
                            const size_t qs_off = blk_off + 4u + static_cast<size_t>(sub) * 8u;
                            const uint32_t dp = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(wr + blk_off));
                            const uint32_t u0 = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(wr + qs_off));
                            const uint32_t u1 = ld_w_u32<STREAM_W>(reinterpret_cast<const uint32_t*>(wr + qs_off + 4u));
                            const float dw = ue4m3_to_f32(static_cast<uint8_t>((dp >> (8 * sub)) & 0xFFu));
                            {
                                const float2 w0 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0));
                                const float2 w1 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 8));
                                const float2 w2 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 16));
                                const float2 w3 = e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 24));
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j < cn) {
                                        const float4* h4 = reinterpret_cast<const float4*>(
                                            h + static_cast<size_t>(c0 + j) * n_ff + sb * 16);
                                        acc[j] = fmaf(dw, dot8_decoded_fp32(w0, w1, w2, w3, h4, 0), acc[j]);
                                    }
                                }
                            }
                            {
                                const float2 w4 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1));
                                const float2 w5 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 8));
                                const float2 w6 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 16));
                                const float2 w7 = e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 24));
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j < cn) {
                                        const float4* h4 = reinterpret_cast<const float4*>(
                                            h + static_cast<size_t>(c0 + j) * n_ff + sb * 16);
                                        acc[j] = fmaf(dw, dot8_decoded_fp32(w4, w5, w6, w7, h4, 1), acc[j]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            if (j < cn) {
                                const float v = warp_sum_f32(acc[j]);
                                if (lane == 0) out[static_cast<size_t>(s_slot[j]) * n_embd + r] = v;
                            }
                        }
                    }
                }
            }
            if (c0 + MAX_CN < e1) __syncthreads();
        }
    }
#endif
}

// ============================================================================================================
// PATH 2: R = 6..256 Single-Stream Grouped sm_120a m16n8k64 W4A4x2 Tensor Core (100% STACK:0 LOCAL:0)
// ============================================================================================================

__global__ void __launch_bounds__(128)
nvfp4_x2_quant_128t_kernel(const float* __restrict__ x, uint8_t* __restrict__ xq, int cols, int rows) {
#ifdef STRATA_MOE_NVFP4_SM120_ARCH
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* xr = x + static_cast<size_t>(r) * cols;
    float m = 0.0f;
    for (int i = tid; i < cols / 4; i += 128) {
        const float4 v = reinterpret_cast<const float4*>(xr)[i];
        m = max_abs(max_abs(max_abs(max_abs(m, v.x), v.y), v.z), v.w);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < 4) ? s_wmax[lane] : 0.0f;
        wm = max_abs(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
        wm = max_abs(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
        if (lane == 0) {
            const float g = row_scale(wm);
            s_wmax[0] = g;
            reinterpret_cast<float*>(xq + static_cast<size_t>(rows) * row_bytes(cols))[r] = g;
        }
    }
    __syncthreads();
    const float g = s_wmax[0];
    uint8_t* row = xq + static_cast<size_t>(r) * row_bytes(cols);
    const int n_sub = cols >> 4;
    for (int s = tid; s < n_sub; s += 128) {
        float v[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 t = reinterpret_cast<const float4*>(xr + 16 * s)[q];
            v[4 * q + 0] = t.x;
            v[4 * q + 1] = t.y;
            v[4 * q + 2] = t.z;
            v[4 * q + 3] = t.w;
        }
        uint8_t* pair = row + static_cast<size_t>(s >> 2) * kPairBytes;
        const int sub = s & 3;
#pragma unroll
        for (int term = 0; term < 2; ++term) {
            uint8_t d = 0;
            uint32_t q32[2] = {0u, 0u};
            if (g > 0.0f) term16(v, g, d, reinterpret_cast<uint8_t*>(q32));
            uint8_t* blk = pair + term * kBlockBytes;
            blk[sub] = d;
            reinterpret_cast<uint32_t*>(blk + 4 + 8 * sub)[0] = q32[0];
            reinterpret_cast<uint32_t*>(blk + 4 + 8 * sub)[1] = q32[1];
        }
    }
#endif
}

#include "moe_nvfp4_fused_aux.cuh"

template <int MAX_SUB>
__global__ void nvfp4_swiglu_quant_kernel(const float* __restrict__ gu, uint8_t* __restrict__ xq, int n_ff, int rows,
                                          float limit, int n_expert, const int32_t* __restrict__ ex_ids,
                                          const float* __restrict__ g_scales, const float* __restrict__ u_scales) {
#ifdef STRATA_MOE_NVFP4_SM120_ARCH
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (r >= rows) return;

    float g_sc = 1.0f;
    float u_sc = 1.0f;
    if (ex_ids && (g_scales || u_scales)) {
        const int32_t e = ex_ids[r];
        if (e >= 0 && e < n_expert) {
            if (g_scales) g_sc = g_scales[e];
            if (u_scales) u_sc = u_scales[e];
        } else {
            g_sc = 0.0f;
            u_sc = 0.0f;
        }
    }

    const float* gate = gu + static_cast<size_t>(r) * static_cast<size_t>(n_ff) * 2u;
    const float* up_row = gate + n_ff;
    const int n_sub = n_ff >> 4;
    float m = 0.0f;

    float vals[MAX_SUB][16];
#pragma unroll
    for (int k = 0; k < MAX_SUB; ++k) {
        const int s = lane + 32 * k;
        if (s < n_sub) {
            const float* gp = gate + 16 * s;
            const float* up = up_row + 16 * s;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 gv = reinterpret_cast<const float4*>(gp)[q];
                const float4 uv = reinterpret_cast<const float4*>(up)[q];
                const float h0 = swiglu_clamp_exact(gv.x, uv.x, g_sc, u_sc, limit);
                const float h1 = swiglu_clamp_exact(gv.y, uv.y, g_sc, u_sc, limit);
                const float h2 = swiglu_clamp_exact(gv.z, uv.z, g_sc, u_sc, limit);
                const float h3 = swiglu_clamp_exact(gv.w, uv.w, g_sc, u_sc, limit);
                vals[k][4 * q + 0] = h0;
                vals[k][4 * q + 1] = h1;
                vals[k][4 * q + 2] = h2;
                vals[k][4 * q + 3] = h3;
                m = max_abs(max_abs(max_abs(max_abs(m, h0), h1), h2), h3);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float g = row_scale(m);
    uint8_t* row = xq + static_cast<size_t>(r) * row_bytes(n_ff);
#pragma unroll
    for (int k = 0; k < MAX_SUB; ++k) {
        const int s = lane + 32 * k;
        if (s < n_sub) {
            uint8_t* pair = row + static_cast<size_t>(s >> 2) * kPairBytes;
            const int sub = s & 3;
#pragma unroll
            for (int term = 0; term < 2; ++term) {
                uint8_t d = 0;
                uint32_t q32[2] = {0u, 0u};
                if (g > 0.0f) term16(vals[k], g, d, reinterpret_cast<uint8_t*>(q32));
                uint8_t* blk = pair + term * kBlockBytes;
                blk[sub] = d;
                reinterpret_cast<uint32_t*>(blk + 4 + 8 * sub)[0] = q32[0];
                reinterpret_cast<uint32_t*>(blk + 4 + 8 * sub)[1] = q32[1];
            }
        }
    }
    if (lane == 0) reinterpret_cast<float*>(xq + static_cast<size_t>(rows) * row_bytes(n_ff))[r] = g;
#endif
}

template <bool IS_GU, int BM, int BN, int WM, int WN, int KK, bool CG_W, bool EVICT_W = false>
__device__ __forceinline__ void nvfp4_tc_grouped_impl(
    const void* const* __restrict__ table, const WideGroups* __restrict__ grp,
    size_t mat_off, size_t w_row, int n_expert, int w_rows, int k_cols,
    const uint8_t* __restrict__ xq, const float* __restrict__ x_scales, size_t x_row,
    float* __restrict__ dst, int64_t dst_stride) {
#ifdef STRATA_MOE_NVFP4_SM120_ARCH
    static_assert(KK == 128 || KK == 256, "KK must be 128 or 256");
    static_assert((BM % (WM * 16)) == 0 && (BN % (WN * 8)) == 0, "tile must divide warps");
    constexpr int NT_THD = WM * WN * 32;
    constexpr int MT = (BM / WM) / 16;
    constexpr int NT = (BN / WN) / 8;
    constexpr int kBlks = KK / kBlock;                 // 2 (KK=128) or 4 (KK=256)
    constexpr int kWBytesStep = kBlks * kBlockBytes;   // 72 (KK=128) or 144 (KK=256)
    constexpr int kTBytesStep = kBlks * kPairBytes;    // 144 (KK=128) or 288 (KK=256)
    constexpr int kWStride = (KK == 128) ? 80 : 144;
    constexpr int kTStride = (KK == 128) ? 144 : 304;
    constexpr int kWStage = BM * kWStride;
    constexpr int kTStage = BN * kTStride;
    constexpr int kStageBytes = kWStage + kTStage;
    constexpr int kSmemBytes = 2 * kStageBytes;
    constexpr int kOutStride = BM + 4;
    static_assert(BN * kOutStride * static_cast<int>(sizeof(float)) <= kSmemBytes, "output transpose fits SMEM");
    static_assert(kSmemBytes <= 48000, "static SMEM stays <= 48 KiB");

    const int g = static_cast<int>(blockIdx.y);
    if (g >= grp->n_groups) return;
    const int e0 = static_cast<int>(grp->grp_start[g]);
    const int e1 = static_cast<int>(grp->grp_start[g + 1]);
    const int cn = e1 - e0;
    if (cn <= 0 || cn > BN) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) uint8_t sm[kSmemBytes];
    __shared__ int s_idx[BN];

    if (tid < cn) {
        s_idx[tid] = IS_GU ? static_cast<int>(grp->ent_tok[e0 + tid])
                           : static_cast<int>(grp->ent_slot[e0 + tid]);
    }
    const int cn_pad = (cn + 7) & ~7;
    if (cn < cn_pad) {
        const int pad_rows = cn_pad - cn;
        const int vecs_per_row = kTBytesStep / 16;
        const int total_z = 2 * pad_rows * vecs_per_row;
        for (int i = tid; i < total_z; i += NT_THD) {
            const int st = i / (pad_rows * vecs_per_row);
            const int rem = i - st * (pad_rows * vecs_per_row);
            const int pr = rem / vecs_per_row;
            const int vc = rem - pr * vecs_per_row;
            reinterpret_cast<uint4*>(sm + st * kStageBytes + kWStage + (cn + pr) * kTStride)[vc] =
                make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    int r0;
    bool is_up = false;
    if constexpr (IS_GU) {
        const int n_m_tiles = (w_rows + BM - 1) / BM;
        is_up = (static_cast<int>(blockIdx.x) >= n_m_tiles);
        r0 = (static_cast<int>(blockIdx.x) - (is_up ? n_m_tiles : 0)) * BM;
    } else {
        r0 = static_cast<int>(blockIdx.x) * BM;
    }

    const int expert = grp->grp_expert[g];
    const uint8_t* blob = (expert >= 0 && expert < n_expert)
                              ? static_cast<const uint8_t*>(table[expert])
                              : nullptr;
    if (blob == nullptr) {
        const int cols = min(BM, w_rows - r0);
        for (int tok = warp; tok < cn; tok += (NT_THD / 32)) {
            float* d_row_ptr = IS_GU
                ? (dst + static_cast<size_t>(e0 + tok) * static_cast<size_t>(dst_stride) + (is_up ? w_rows : 0) + r0)
                : (dst + static_cast<size_t>(s_idx[tok]) * static_cast<size_t>(dst_stride) + r0);
            for (int c = lane; c < cols; c += 32) d_row_ptr[c] = 0.0f;
        }
        return;
    }

    const uint8_t* w = blob + (IS_GU ? (is_up ? mat_off : size_t(0)) : mat_off);
    const int steps = k_cols / KK;
    const uint64_t w_policy = (KK == 256 && CG_W && EVICT_W) ? l2_evict_first_policy() : 0ULL;

    auto load_stage = [&](int st, int step) {
        uint8_t* sm_w = sm + st * kStageBytes;
        uint8_t* sm_t = sm_w + kWStage;
        const size_t w_step_off = static_cast<size_t>(step) * kWBytesStep;
        if constexpr (KK == 128) {
            constexpr int kWRowP = kWBytesStep / 8;
            constexpr int kWP = BM * kWRowP;
#pragma unroll
            for (int i = tid; i < kWP; i += NT_THD) {
                const int row = i / kWRowP;
                const int byte = 8 * (i - row * kWRowP);
                const int wr = min(r0 + row, w_rows - 1);
                cp_async8(sm_w + row * kWStride + byte, w + static_cast<size_t>(wr) * w_row + w_step_off + byte);
            }
        } else {
            constexpr int kWRowP = kWBytesStep / 16;
            constexpr int kWP = BM * kWRowP;
#pragma unroll
            for (int i = tid; i < kWP; i += NT_THD) {
                const int row = i / kWRowP;
                const int byte = 16 * (i - row * kWRowP);
                const int wr = min(r0 + row, w_rows - 1);
                if constexpr (CG_W) {
                    if constexpr (EVICT_W) {
                        cp_async16_cg_evict(sm_w + row * kWStride + byte,
                                            w + static_cast<size_t>(wr) * w_row + w_step_off + byte, w_policy);
                    } else {
                        cp_async16_cg(sm_w + row * kWStride + byte,
                                      w + static_cast<size_t>(wr) * w_row + w_step_off + byte);
                    }
                } else {
                    cp_async16_ca(sm_w + row * kWStride + byte,
                                  w + static_cast<size_t>(wr) * w_row + w_step_off + byte);
                }
            }
        }
        constexpr int kTRowP = kTBytesStep / 16;
        const int t_pieces = cn * kTRowP;
        const size_t t_step_off = static_cast<size_t>(step) * kTBytesStep;
        for (int i = tid; i < t_pieces; i += NT_THD) {
            const int tok = i / kTRowP;
            const int byte = 16 * (i - tok * kTRowP);
            const int xr = IS_GU ? s_idx[tok] : (e0 + tok);
            if constexpr (CG_W) {
                cp_async16_ca(sm_t + tok * kTStride + byte, xq + static_cast<size_t>(xr) * x_row + t_step_off + byte);
            } else {
                cp_async16_cg(sm_t + tok * kTStride + byte, xq + static_cast<size_t>(xr) * x_row + t_step_off + byte);
            }
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }

    if (steps > 0) {
        load_stage(0, 0);
        cp_commit();
    }

    const int wr0 = (warp % WM) * (BM / WM);
    const int wt0 = (warp / WM) * (BN / WN);
    const int g_lane = lane >> 2;

    for (int step = 0; step < steps; ++step) {
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < steps) {
            load_stage((step + 1) & 1, step + 1);
            cp_commit();
        }

        const int st = step & 1;
        const uint8_t* sm_w = sm + st * kStageBytes;
        const uint8_t* sm_t = sm_w + kWStage;

#pragma unroll
        for (int blk = 0; blk < kBlks; ++blk) {
            uint32_t A[MT][4], sa[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint8_t* p = sm_w + (wr0 + 16 * mt) * kWStride + blk * kBlockBytes;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    A[mt][i] = smem_ld32(p + a_row(lane, i) * kWStride + 4 * a_word(lane, i));
                }
                sa[mt] = smem_ld32(p + a_scale_row(lane) * kWStride);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (wt0 + 8 * nt < cn) {
#pragma unroll
                    for (int term = 0; term < 2; ++term) {
                        const uint8_t* p = sm_t + (wt0 + 8 * nt + g_lane) * kTStride +
                                           blk * kPairBytes + term * kBlockBytes;
                        const uint32_t B0 = smem_ld32(p + 4 * b_word(lane, 0));
                        const uint32_t B1 = smem_ld32(p + 4 * b_word(lane, 1));
                        const uint32_t sb = smem_ld32(p);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            mma_nvfp4_m16n8k64(acc[mt][nt], A[mt], B0, B1, sa[mt], sb);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    float* out = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            if (wt0 + 8 * nt < cn) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out[(wt0 + 8 * nt + c_col(lane, i)) * kOutStride + wr0 + 16 * mt + c_row(lane, i)] =
                        acc[mt][nt][i];
                }
            }
    __syncthreads();

    constexpr int kVec = BM / 4;
    constexpr int kRowsPerIter = NT_THD / kVec;
    const int row_in_iter = tid / kVec;
    const int vec_col = tid - row_in_iter * kVec;
    const bool full_tile = (r0 + BM <= w_rows);

    if (full_tile) {
        for (int tok = row_in_iter; tok < cn; tok += kRowsPerIter) {
            const float g_sc = IS_GU ? x_scales[s_idx[tok]] : x_scales[e0 + tok];
            float* d_row_ptr = IS_GU
                ? (dst + static_cast<size_t>(e0 + tok) * static_cast<size_t>(dst_stride) + (is_up ? w_rows : 0) + r0)
                : (dst + static_cast<size_t>(s_idx[tok]) * static_cast<size_t>(dst_stride) + r0);
            const float4 v = reinterpret_cast<const float4*>(out + tok * kOutStride)[vec_col];
            reinterpret_cast<float4*>(d_row_ptr)[vec_col] =
                make_float4(v.x * g_sc, v.y * g_sc, v.z * g_sc, v.w * g_sc);
        }
    } else {
        const int cols = min(BM, w_rows - r0);
        for (int tok = warp; tok < cn; tok += (NT_THD / 32)) {
            const float g_sc = IS_GU ? x_scales[s_idx[tok]] : x_scales[e0 + tok];
            float* d_row_ptr = IS_GU
                ? (dst + static_cast<size_t>(e0 + tok) * static_cast<size_t>(dst_stride) + (is_up ? w_rows : 0) + r0)
                : (dst + static_cast<size_t>(s_idx[tok]) * static_cast<size_t>(dst_stride) + r0);
            const float* o = out + tok * kOutStride;
            for (int c = lane; c < cols; c += 32) d_row_ptr[c] = o[c] * g_sc;
        }
    }
#endif
}

template <int BM, int BN, int WM, int WN, int KK, bool CG_W, bool EVICT_W = false>
__global__ void __launch_bounds__(WM * WN * 32, (KK == 128 && BM == 64) ? 4 : ((BN == 16 && WM * WN == 4) ? 3 : 2))
nvfp4_tc_gu_kernel(const void* const* __restrict__ table, const WideGroups* __restrict__ grp,
                   size_t up_off, size_t gu_row, int n_expert, int n_ff, int n_embd,
                   const uint8_t* __restrict__ xq, const float* __restrict__ x_scales, size_t x_row,
                   float* __restrict__ gu_out) {
    nvfp4_tc_grouped_impl<true, BM, BN, WM, WN, KK, CG_W, EVICT_W>(
        table, grp, up_off, gu_row, n_expert, n_ff, n_embd, xq, x_scales, x_row, gu_out,
        static_cast<int64_t>(2 * n_ff));
}

template <int BM, int BN, int WM, int WN, int KK, bool CG_W, bool EVICT_W = false>
__global__ void __launch_bounds__(WM * WN * 32, (KK == 128 && BM == 64) ? 4 : ((BN == 16 && WM * WN == 4) ? 3 : 2))
nvfp4_tc_down_kernel(const void* const* __restrict__ table, const WideGroups* __restrict__ grp,
                     size_t down_off, size_t d_row, int n_expert, int n_embd, int n_ff,
                     const uint8_t* __restrict__ hq, const float* __restrict__ h_scales, size_t h_row,
                     float* __restrict__ out) {
    nvfp4_tc_grouped_impl<false, BM, BN, WM, WN, KK, CG_W, EVICT_W>(
        table, grp, down_off, d_row, n_expert, n_embd, n_ff, hq, h_scales, h_row, out,
        static_cast<int64_t>(n_embd));
}

// ---------------- Per-(Device, Stream) Scratch Helpers ----------------

bool try_get_scratch(int dev, cudaStream_t key_stream, bool need_grp, size_t need_xq, size_t need_hq,
                     ScratchSnapshot& out) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    const DeviceScratchTable& tbl = g_dev_tables[dev];
    for (const StreamScratch& st : tbl.slots) {
        if (st.key_stream != key_stream) continue;
        if ((need_grp && !st.grp) || st.xq_bytes < need_xq || st.hq_bytes < need_hq) return false;
        out.grp = st.grp;
        out.xq = st.xq;
        out.hq = st.hq;
        out.xq_bytes = st.xq_bytes;
        out.hq_bytes = st.hq_bytes;
        return true;
    }
    return false;
}

bool ensure_scratch(int dev, cudaStream_t key_stream, bool need_grp, size_t need_xq, size_t need_hq,
                    ScratchSnapshot* out = nullptr) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    DeviceScratchTable& tbl = g_dev_tables[dev];

    StreamScratch* found = nullptr;
    for (StreamScratch& st : tbl.slots) {
        if (st.key_stream == key_stream) {
            found = &st;
            break;
        }
    }
    if (!found && tbl.slots.size() >= kMaxStreamStates) return false;

    const bool alloc_grp = need_grp && (!found || !found->grp);
    const bool alloc_xq = need_xq > (found ? found->xq_bytes : size_t(0));
    const bool alloc_hq = need_hq > (found ? found->hq_bytes : size_t(0));

    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    WideGroups* new_grp = nullptr;
    uint8_t* new_xq = nullptr;
    uint8_t* new_hq = nullptr;
    auto rollback = [&]() noexcept {
        if (new_hq) (void) cudaFree(new_hq);
        if (new_xq) (void) cudaFree(new_xq);
        if (new_grp) (void) cudaFree(new_grp);
        if (!pending) (void) cudaGetLastError();
        return false;
    };

    if (alloc_grp && cudaMalloc(&new_grp, sizeof(WideGroups)) != cudaSuccess) return rollback();
    if (alloc_xq && cudaMalloc(&new_xq, need_xq) != cudaSuccess) return rollback();
    if (alloc_hq && cudaMalloc(&new_hq, need_hq) != cudaSuccess) return rollback();

    try {
        if (!found) {
            StreamScratch fresh{};
            fresh.key_stream = key_stream;
            fresh.grp = new_grp;
            fresh.xq = new_xq;
            fresh.hq = new_hq;
            fresh.xq_bytes = alloc_xq ? need_xq : 0u;
            fresh.hq_bytes = alloc_hq ? need_hq : 0u;
            tbl.slots.push_back(std::move(fresh));
            found = &tbl.slots.back();
        } else {
            const size_t retire_add = (alloc_xq && found->xq ? 1u : 0u) + (alloc_hq && found->hq ? 1u : 0u);
            if (retire_add > 0u) found->retired.reserve(found->retired.size() + retire_add);
            if (alloc_grp) found->grp = new_grp;
            if (alloc_xq) {
                if (found->xq) found->retired.push_back(found->xq);
                found->xq = new_xq;
                found->xq_bytes = need_xq;
            }
            if (alloc_hq) {
                if (found->hq) found->retired.push_back(found->hq);
                found->hq = new_hq;
                found->hq_bytes = need_hq;
            }
        }
    } catch (...) {
        return rollback();
    }

    if (out) {
        out->grp = found->grp;
        out->xq = found->xq;
        out->hq = found->hq;
        out->xq_bytes = found->xq_bytes;
        out->hq_bytes = found->hq_bytes;
    }
    return true;
}

template <bool STREAM_W>
void launch_gemv_path(const MoeNvfp4Sm120Args& args, const ScratchSnapshot& sc, int rr, cudaStream_t cs) {
    const size_t gu_row = static_cast<size_t>(args.n_embd / kBlock) * kBlockBytes;
    const size_t d_row = static_cast<size_t>(args.n_ff / kBlock) * kBlockBytes;
    if (args.n_tok == 1) {
        const unsigned gx_gu = static_cast<unsigned>((args.n_ff + 7) / 8);
        const unsigned gx_dn = static_cast<unsigned>((args.n_embd + 15) / 16);
        nvfp4_gu_swiglu_gemv_kernel<256, 1, STREAM_W><<<dim3(gx_gu, static_cast<unsigned>(rr)), 256, 0, cs>>>(
            args.table, args.ids, nullptr, args.up_off, gu_row, args.x, args.h_buf,
            args.gate_scale, args.up_scale, args.clamp_limit, args.n_expert, rr, args.n_used, args.n_embd, args.n_ff);
        ck_launch("nvfp4_gu_swiglu_gemv_kernel<256,1>");
        nvfp4_down_gemv_kernel<256, 1, 2, STREAM_W><<<dim3(gx_dn, static_cast<unsigned>(rr)), 256, 0, cs>>>(
            args.table, args.ids, nullptr, args.down_off, d_row, args.h_buf, args.out,
            args.n_expert, rr, args.n_ff, args.n_embd);
        ck_launch("nvfp4_down_gemv_kernel<256,1,2>");
        return;
    }
    const unsigned gx_gu = static_cast<unsigned>((args.n_ff + 3) / 4);
    const unsigned gx_dn = static_cast<unsigned>((args.n_embd + 15) / 16);
    nvfp4_moe_group_wide_kernel<8><<<1, 512, 0, cs>>>(args.ids, rr, args.n_used, args.n_expert, sc.grp);
    ck_launch("nvfp4_moe_group_wide_kernel<8>");
    const unsigned gy = static_cast<unsigned>(max_tiles_bound(rr, args.n_expert, 8));
    nvfp4_gu_swiglu_gemv_kernel<128, 8, STREAM_W><<<dim3(gx_gu, gy), 128, 0, cs>>>(
        args.table, args.ids, sc.grp, args.up_off, gu_row, args.x, args.h_buf,
        args.gate_scale, args.up_scale, args.clamp_limit, args.n_expert, rr, args.n_used, args.n_embd, args.n_ff);
    ck_launch("nvfp4_gu_swiglu_gemv_kernel<128,8>");
    nvfp4_down_gemv_kernel<128, 8, 4, STREAM_W><<<dim3(gx_dn, gy), 128, 0, cs>>>(
        args.table, args.ids, sc.grp, args.down_off, d_row, args.h_buf, args.out,
        args.n_expert, rr, args.n_ff, args.n_embd);
    ck_launch("nvfp4_down_gemv_kernel<128,8,4>");
}

template <int BM, int BN, int WM, int WN, bool CG_W, bool EVICT_W = false>
void run_tc_path(const MoeNvfp4Sm120Args& a, const ScratchSnapshot& sc, cudaStream_t cs) {
    const int rr = a.n_tok * a.n_used;
    const size_t gu_row = static_cast<size_t>(a.n_embd / kBlock) * kBlockBytes;
    const size_t d_row = static_cast<size_t>(a.n_ff / kBlock) * kBlockBytes;
    const size_t x_row = row_bytes(a.n_embd);
    const size_t h_row = row_bytes(a.n_ff);
    const float* x_scales = row_scales(sc.xq, a.n_tok, a.n_embd);
    const float* h_scales = row_scales(sc.hq, rr, a.n_ff);

    bool used_fused_aux = false;
    if constexpr (BN == 16) {
        if (a.router_logits != nullptr && a.route_ids != nullptr && a.wts != nullptr) {
            strata::kernels::launch_pdl(
                nvfp4_fused_route_group_x2q_kernel<BN>, dim3(static_cast<unsigned>(1 + a.n_tok)), dim3(512), 0, cs,
                a.router_logits, a.n_expert, a.n_used, a.n_tok,
                a.route_gate, a.route_in_scale, a.route_bias, a.route_escale,
                a.route_norm, a.route_w_scale, a.route_bias_from_rank,
                a.route_ids, a.wts, sc.grp, a.x, sc.xq, a.n_embd);
            ck_launch("nvfp4_fused_route_group_x2q_kernel");
            used_fused_aux = true;
        }
    }
    if (!used_fused_aux) {
        nvfp4_moe_group_wide_kernel<BN><<<1, 512, 0, cs>>>(a.ids, rr, a.n_used, a.n_expert, sc.grp);
        ck_launch("nvfp4_moe_group_wide_kernel");

        nvfp4_x2_quant_128t_kernel<<<static_cast<unsigned>(a.n_tok), 128, 0, cs>>>(a.x, sc.xq, a.n_embd, a.n_tok);
        ck_launch("nvfp4_x2_quant_128t_kernel");
    }

    const unsigned gy = static_cast<unsigned>(max_tiles_bound(rr, a.n_expert, BN));
    const dim3 grid_gu(static_cast<unsigned>(2 * ((a.n_ff + BM - 1) / BM)), gy);
    const bool off_16_aligned = ((a.up_off | a.down_off) & 15u) == 0u;
    const bool gu_k256 = (a.n_embd % 256 == 0) && off_16_aligned;
    const bool dn_k256 = (a.n_ff % 256 == 0) && off_16_aligned;

    if (gu_k256) {
        nvfp4_tc_gu_kernel<BM, BN, WM, WN, 256, CG_W, EVICT_W><<<grid_gu, WM * WN * 32, 0, cs>>>(
            a.table, sc.grp, a.up_off, gu_row, a.n_expert, a.n_ff, a.n_embd, sc.xq, x_scales, x_row, a.g_buf);
    } else {
        nvfp4_tc_gu_kernel<BM, BN, WM, WN, 128, CG_W, false><<<grid_gu, WM * WN * 32, 0, cs>>>(
            a.table, sc.grp, a.up_off, gu_row, a.n_expert, a.n_ff, a.n_embd, sc.xq, x_scales, x_row, a.g_buf);
    }
    ck_launch("nvfp4_tc_gu_kernel");

    if (a.n_ff <= 512) {
        nvfp4_swiglu_quant_kernel<1><<<static_cast<unsigned>((rr + 3) / 4), 128, 0, cs>>>(
            a.g_buf, sc.hq, a.n_ff, rr, a.clamp_limit, a.n_expert, sc.grp->ent_expert, a.gate_scale, a.up_scale);
        ck_launch("nvfp4_swiglu_quant_kernel<1>");
    } else if (a.n_ff <= 1024) {
        nvfp4_swiglu_quant_kernel<2><<<static_cast<unsigned>((rr + 3) / 4), 128, 0, cs>>>(
            a.g_buf, sc.hq, a.n_ff, rr, a.clamp_limit, a.n_expert, sc.grp->ent_expert, a.gate_scale, a.up_scale);
        ck_launch("nvfp4_swiglu_quant_kernel<2>");
    } else {
        nvfp4_x2_swiglu_quantize(a.g_buf, sc.hq, a.n_ff, rr, a.clamp_limit, 1.0f, 1.0f,
                                 (a.gate_scale || a.up_scale) ? sc.grp->ent_expert : nullptr,
                                 a.gate_scale, a.up_scale, cs);
    }

    const dim3 grid_dn(static_cast<unsigned>((a.n_embd + BM - 1) / BM), gy);
    if (dn_k256) {
        nvfp4_tc_down_kernel<BM, BN, WM, WN, 256, CG_W, EVICT_W><<<grid_dn, WM * WN * 32, 0, cs>>>(
            a.table, sc.grp, a.down_off, d_row, a.n_expert, a.n_embd, a.n_ff, sc.hq, h_scales, h_row, a.out);
    } else {
        nvfp4_tc_down_kernel<BM, BN, WM, WN, 128, CG_W, false><<<grid_dn, WM * WN * 32, 0, cs>>>(
            a.table, sc.grp, a.down_off, d_row, a.n_expert, a.n_embd, a.n_ff, sc.hq, h_scales, h_row, a.out);
    }
    ck_launch("nvfp4_tc_down_kernel");
}

}  // namespace

bool moe_nvfp4_sm120_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    static const bool env_on = []() noexcept {
        const char* v = strata::poly::env::env_str("STRATA_POLY_CUDA_MOE_NVFP4");
        return v != nullptr && batch_df2_env_truthy(v);
    }();
    return env_on;
}

void moe_nvfp4_sm120_set_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_relaxed);
}

bool moe_nvfp4_l2_stream_enabled() noexcept {
    const int ov = g_l2_stream_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    int env = g_l2_stream_env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        env = cuda_detail::parse_optional_bool_str(
            strata::poly::env::env_str("STRATA_POLY_CUDA_MOE_NVFP4_L2_STREAM"));
        g_l2_stream_env_cache.store(env, std::memory_order_relaxed);
    }
    return env == 1;
}

void moe_nvfp4_l2_stream_override(int mode) noexcept {
    g_l2_stream_override.store(mode, std::memory_order_relaxed);
}

void moe_nvfp4_l2_stream_reset_env_cache_for_test() noexcept {
    g_l2_stream_env_cache.store(-2, std::memory_order_relaxed);
}

int moe_nvfp4_sm120_tc_min_tokens() noexcept {
    return moe_nvfp4_l2_stream_enabled() ? 9 : 6;
}

bool moe_nvfp4_sm120_built(void* stream) noexcept {
#ifndef STRATA_X2_HAS_FP4
    (void) stream;
    return false;
#else
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    int state = g_built_known[dev].load(std::memory_order_acquire);
    if (state != 0) return state == 2;

    const cudaStream_t cs = to_cuda_stream(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        if (!pending) (void) cudaGetLastError();
        return false;  // Never allocate/probe inside capture; do not permanently cache failure.
    }

    std::lock_guard<std::mutex> lk(g_built_mu);
    state = g_built_known[dev].load(std::memory_order_acquire);
    if (state != 0) return state == 2;

    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    if (major != 12) {
        if (!pending) (void) cudaGetLastError();
        g_built_known[dev].store(1, std::memory_order_release);
        return false;
    }

    cudaFuncAttributes fa{};
    const bool attrs_ok =
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_gu_swiglu_gemv_kernel<256, 1, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_down_gemv_kernel<256, 1, 2, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_gu_swiglu_gemv_kernel<128, 8, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_down_gemv_kernel<128, 8, 4, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_gu_swiglu_gemv_kernel<256, 1, true>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_down_gemv_kernel<256, 1, 2, true>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_gu_swiglu_gemv_kernel<128, 8, true>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_down_gemv_kernel<128, 8, 4, true>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_gu_kernel<64, 16, 4, 1, 256, true, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_gu_kernel<64, 16, 4, 1, 256, true, true>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_gu_kernel<64, 16, 4, 1, 128, true, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_gu_kernel<64, 32, 4, 1, 256, false, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_gu_kernel<64, 32, 4, 1, 128, false, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_down_kernel<64, 16, 4, 1, 256, true, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_down_kernel<64, 16, 4, 1, 256, true, true>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_down_kernel<64, 16, 4, 1, 128, true, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_down_kernel<64, 32, 4, 1, 256, false, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_tc_down_kernel<64, 32, 4, 1, 128, false, false>) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, (const void*) nvfp4_fused_route_group_x2q_kernel<16>) == cudaSuccess;
    if (!attrs_ok) {
        if (!pending) (void) cudaGetLastError();
        g_built_known[dev].store(1, std::memory_order_release);
        return false;
    }

    int* d = nullptr;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) {
        // Transient OOM (or global capture on another stream): do not permanently cache unsupported.
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    int h = 0;
    moe_nvfp4_probe_kernel<<<1, 1, 0, cs>>>(d);
    cudaError_t probe_err = cudaGetLastError();
    if (probe_err == cudaSuccess) probe_err = cudaMemcpyAsync(&h, d, sizeof(int), cudaMemcpyDeviceToHost, cs);
    if (probe_err == cudaSuccess) probe_err = cudaStreamSynchronize(cs);
    (void) cudaFree(d);
    if (!pending) (void) cudaGetLastError();

    if (probe_err != cudaSuccess) {
        if (probe_err == cudaErrorNoKernelImageForDevice || probe_err == cudaErrorInvalidDeviceFunction) {
            g_built_known[dev].store(1, std::memory_order_release);
        }
        return false;
    }
    state = (h == 1) ? 2 : 1;
    g_built_known[dev].store(state, std::memory_order_release);
    return state == 2;
#endif
}

bool moe_nvfp4_sm120_supported(int gu_type, int d_type, int n_embd, int n_ff, int n_tok, int n_used,
                               void* stream) noexcept {
    if (gu_type != 40 || d_type != 40) return false;
    if (n_tok < 1 || n_used < 1) return false;
    if (static_cast<int64_t>(n_tok) * static_cast<int64_t>(n_used) > kMoeNvfp4Sm120MaxSlots) return false;
    if (n_embd < 128 || (n_embd % 128) != 0) return false;
    if (n_ff < 128 || (n_ff % 128) != 0) return false;
    return moe_nvfp4_sm120_built(stream);
}

void moe_nvfp4_sm120_prepare(int max_tok, int max_rr, int n_embd, int n_ff, void* stream) {
    if (!moe_nvfp4_sm120_enabled()) return;
    if (max_tok < 1 || max_rr < 1) return;
    if (n_embd < 128 || (n_embd % 128) != 0 || n_ff < 128 || (n_ff % 128) != 0) return;

    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        if (!pending) (void) cudaGetLastError();
        return;
    }
    const cudaStream_t cs = to_cuda_stream(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        if (!pending) (void) cudaGetLastError();
        return;
    }
    if (!moe_nvfp4_sm120_built(stream)) return;

    const int rr = std::min(max_rr, kMoeNvfp4Sm120MaxSlots);
    const int tok = std::min(max_tok, rr);
    const size_t need_xq = rows_bytes(tok, n_embd);
    const size_t need_hq = rows_bytes(rr, n_ff);
    (void) ensure_scratch(dev, cs, /*need_grp=*/true, need_xq, need_hq);
}

void moe_nvfp4_sm120_release(void* stream) noexcept {
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int orig_dev = -1;
    const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);

    auto free_slot = [](const StreamScratch& s) noexcept {
        for (void* p : s.retired) {
            if (p) (void) cudaFree(p);
        }
        if (s.hq) (void) cudaFree(s.hq);
        if (s.xq) (void) cudaFree(s.xq);
        if (s.grp) (void) cudaFree(s.grp);
    };

    if (stream != nullptr) {
        const cudaStream_t key_stream = to_cuda_stream(stream);
        for (int dev = 0; dev < kMaxDevs; ++dev) {
            StreamScratch removed{};
            bool found = false;
            try {
                std::lock_guard<std::mutex> lk(g_scratch_mu);
                auto& slots = g_dev_tables[dev].slots;
                for (auto it = slots.begin(); it != slots.end(); ++it) {
                    if (it->key_stream == key_stream) {
                        removed = std::move(*it);
                        slots.erase(it);
                        found = true;
                        break;
                    }
                }
            } catch (...) {
                continue;
            }
            if (!found) continue;
            // Synchronize outside g_scratch_mu on this stream only (never stalling unrelated streams).
            if (cudaSetDevice(dev) == cudaSuccess) {
                (void) cudaStreamSynchronize(key_stream);
                free_slot(removed);
            }
        }
    } else {
        for (int dev = 0; dev < kMaxDevs; ++dev) {
            std::vector<StreamScratch> removed;
            try {
                std::lock_guard<std::mutex> lk(g_scratch_mu);
                if (!g_dev_tables[dev].slots.empty()) {
                    removed.swap(g_dev_tables[dev].slots);
                }
            } catch (...) {
                continue;
            }
            if (removed.empty()) continue;
            if (cudaSetDevice(dev) == cudaSuccess) {
                (void) cudaDeviceSynchronize();
                for (const StreamScratch& s : removed) free_slot(s);
            }
        }
    }

    if (have_orig && orig_dev >= 0) (void) cudaSetDevice(orig_dev);
    if (!pending) (void) cudaGetLastError();
}

bool moe_nvfp4_sm120_run(const MoeNvfp4Sm120Args& args, void* stream) {
    if (!args.table || !args.x || !args.out) return false;
    if (args.n_expert <= 0 || args.n_tok < 1 || args.n_used < 1) return false;
    const int64_t rr64 = static_cast<int64_t>(args.n_tok) * static_cast<int64_t>(args.n_used);
    if (rr64 < 1 || rr64 > kMoeNvfp4Sm120MaxSlots) return false;
    if (args.n_embd < 128 || (args.n_embd % 128) != 0) return false;
    if (args.n_ff < 128 || (args.n_ff % 128) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(args.x) | reinterpret_cast<uintptr_t>(args.out)) & 15u) != 0u) return false;
    if (((args.up_off | args.down_off) & 7u) != 0u) return false;

    const bool l2_stream = moe_nvfp4_l2_stream_enabled();
    const int tc_min = l2_stream ? 9 : 6;
    const bool use_tc = (args.n_tok >= tc_min);
    if (args.router_logits != nullptr) {
        if (!use_tc || !args.route_ids || !args.wts ||
            args.n_expert > 256 || args.n_used > 16 || args.n_tok > 32 ||
            (args.n_embd % 16) != 0 || args.n_embd > 4096) {
            return false;
        }
    } else if (!args.ids) {
        return false;
    }
    if (use_tc) {
        if (!args.g_buf || (reinterpret_cast<uintptr_t>(args.g_buf) & 15u) != 0u) return false;
    } else {
        if (!args.h_buf || (reinterpret_cast<uintptr_t>(args.h_buf) & 15u) != 0u) return false;
    }

    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }

    const cudaStream_t cs = to_cuda_stream(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    const bool capturing = (cap_st != cudaStreamCaptureStatusNone);

    if (!moe_nvfp4_sm120_built(stream)) return false;

    const int rr = static_cast<int>(rr64);
    const bool need_grp = (args.n_tok >= 2);
    const size_t need_xq = use_tc ? rows_bytes(args.n_tok, args.n_embd) : 0u;
    const size_t need_hq = use_tc ? rows_bytes(rr, args.n_ff) : 0u;

    ScratchSnapshot sc{};
    if (need_grp || need_xq > 0u || need_hq > 0u) {
        if (!try_get_scratch(dev, cs, need_grp, need_xq, need_hq, sc)) {
            if (capturing) return false;  // Fail-closed: never allocate during CUDA Graph capture.
            if (!ensure_scratch(dev, cs, need_grp, need_xq, need_hq, &sc)) return false;
        }
    }

    if (!use_tc) {
        if (l2_stream) launch_gemv_path<true>(args, sc, rr, cs);
        else launch_gemv_path<false>(args, sc, rr, cs);
        return true;
    }

    if (args.n_tok <= 32) {
        if (l2_stream) run_tc_path<64, 16, 4, 1, true, true>(args, sc, cs);
        else run_tc_path<64, 16, 4, 1, true, false>(args, sc, cs);
    } else {
        run_tc_path<64, 32, 4, 1, false, false>(args, sc, cs);
    }
    return true;
}

bool moe_nvfp4_sm120_run_gemv_nostream_for_test(const MoeNvfp4Sm120Args& args, void* stream) {
    if (!args.table || !args.ids || !args.x || !args.h_buf || !args.out) return false;
    if (args.n_expert <= 0 || args.n_tok < 1 || args.n_tok > 8 || args.n_used < 1) return false;
    const int64_t rr64 = static_cast<int64_t>(args.n_tok) * static_cast<int64_t>(args.n_used);
    if (rr64 < 1 || rr64 > kMoeNvfp4Sm120MaxSlots) return false;
    if (args.n_embd < 128 || (args.n_embd % 128) != 0) return false;
    if (args.n_ff < 128 || (args.n_ff % 128) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(args.x) | reinterpret_cast<uintptr_t>(args.h_buf) |
          reinterpret_cast<uintptr_t>(args.out)) &
         15u) != 0u) {
        return false;
    }
    if (((args.up_off | args.down_off) & 7u) != 0u) return false;

    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t cs = to_cuda_stream(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    if (!moe_nvfp4_sm120_built(stream)) return false;

    const int rr = static_cast<int>(rr64);
    const bool need_grp = (args.n_tok >= 2);
    ScratchSnapshot sc{};
    if (need_grp) {
        if (!try_get_scratch(dev, cs, true, 0u, 0u, sc)) {
            if (cap_st != cudaStreamCaptureStatusNone) return false;
            if (!ensure_scratch(dev, cs, true, 0u, 0u, &sc)) return false;
        }
    }
    launch_gemv_path<false>(args, sc, rr, cs);
    return true;
}

}  // namespace strata::poly
