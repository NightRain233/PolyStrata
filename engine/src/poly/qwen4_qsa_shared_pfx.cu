// src/poly/qwen4_qsa_shared_pfx.cu - Opt-in single-launch grouped shared-prefix QSA indexer scoring for CUDA/HIP.
//
// Activated only when STRATA_POLY_QSA_SHARED_PFX=1 (default OFF). Groups rows sharing the same
// `(pfx_idx_pool, pfx_blocks)` prefix block or `idx_pool` suffix/non-CoW block inside static shared
// memory so each unique pooled key block is read ONCE per warp and reused across all rows in the group
// (0-ULP bit-exact to `q4_qsa_score_seg`). Supports AR/Linear/BMTP, mixed multi-room batches, FP32/FP16
// `idx_pool` (via `void*` slot casts), and CUDA Graph indirect `d_row_map` + `row_off`.
// On CUDA (non-HIP), `max_blocks <= 1024` bypasses to `q4_qsa_score_seg`, and `idx_heads == 4 &&
// idx_dim == 128` dispatches the `sw4_r4_b1` strided sub-warp kernel (0-ULP to CUDA `o = 16,8,4,2,1`).
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "qwen4_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid_div(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
__device__ __forceinline__ int q4_xor_lane_i(int v, int offset) {
    if (offset == 1) return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(v, v, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(v, v, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
}

__device__ __forceinline__ float q4_xor_lane_f(float v, int offset) {
    return __int_as_float(q4_xor_lane_i(__float_as_int(v), offset));
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v += q4_xor_lane_f(v, 1);
    v += q4_xor_lane_f(v, 2);
    v += q4_xor_lane_f(v, 4);
    v += q4_xor_lane_f(v, 8);
    v += q4_xor_lane_f(v, 16);
    return v;
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
#endif
}

// Callers guarantee 8B alignment via kb_aligned<true>(kb); memcpy into __half2 avoids strict-aliasing UB.
__device__ __forceinline__ float4 load_f16_4(const uint16_t* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    __half2 h0, h1;
    memcpy(&h0, &raw.x, sizeof(h0));
    memcpy(&h1, &raw.y, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <bool POOL_F16>
__device__ __forceinline__ const void* advance_pool(const void* base, int lb, int idx_dim) {
    if constexpr (POOL_F16) {
        return static_cast<const uint16_t*>(base) + (size_t) lb * (size_t) idx_dim;
    } else {
        return static_cast<const float*>(base) + (size_t) lb * (size_t) idx_dim;
    }
}

template <bool POOL_F16>
__device__ __forceinline__ bool kb_aligned(const void* kb) {
    return (reinterpret_cast<uintptr_t>(kb) & (POOL_F16 ? 7u : 15u)) == 0u;
}

template <bool POOL_F16>
__device__ __forceinline__ float4 load_k4(const void* kb, int lane) {
    if constexpr (POOL_F16) {
        return load_f16_4(static_cast<const uint16_t*>(kb) + lane * 4);
    } else {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(kb) + lane * 4);
    }
}

template <bool POOL_F16>
__device__ __forceinline__ void load_k_reg(const void* kb, int idx_dim, int lane, float (&k_reg)[8]) {
    int s = 0;
    for (int d_i = lane; d_i < idx_dim; d_i += WARP, ++s) {
        if constexpr (POOL_F16) {
            k_reg[s] = __half2float(__ushort_as_half(static_cast<const uint16_t*>(kb)[d_i]));
        } else {
            k_reg[s] = static_cast<const float*>(kb)[d_i];
        }
    }
}

__device__ __forceinline__ float score_row_vec128(float4 k4, const float* qt, int idx_heads,
                                                  int lane, float inv_sqrt_d) {
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qt + (size_t) h * 128 + lane * 4));
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = warp_sum(d);
        total += (d > 0.0f ? d : 0.0f);
    }
    return total * inv_sqrt_d;
}

template <bool POOL_F16>
__device__ __forceinline__ float score_row_scalar(const void* kb, const float* qt, int idx_heads,
                                                  int idx_dim, int lane, float inv_sqrt_d) {
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = qt + (size_t) h * (size_t) idx_dim;
        float d = 0.0f;
        for (int d_i = lane; d_i < idx_dim; d_i += WARP) {
            float kv;
            if constexpr (POOL_F16) {
                kv = __half2float(__ushort_as_half(static_cast<const uint16_t*>(kb)[d_i]));
            } else {
                kv = static_cast<const float*>(kb)[d_i];
            }
            d = fmaf(kv, qh[d_i], d);
        }
        d = warp_sum(d);
        total += (d > 0.0f ? d : 0.0f);
    }
    return total * inv_sqrt_d;
}

__device__ __forceinline__ float score_row_reg(const float (&k_reg)[8], const float* qt, int idx_heads,
                                               int idx_dim, int lane, float inv_sqrt_d) {
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = qt + (size_t) h * (size_t) idx_dim;
        float d = 0.0f;
        int s = 0;
        for (int d_i = lane; d_i < idx_dim; d_i += WARP, ++s) {
            d = fmaf(k_reg[s], qh[d_i], d);
        }
        d = warp_sum(d);
        total += (d > 0.0f ? d : 0.0f);
    }
    return total * inv_sqrt_d;
}

template <bool POOL_F16, bool DIM128>
__global__ void __launch_bounds__(256)
q4_qsa_score_seg_shared_pfx_kernel(const float* __restrict__ idx_q,
                                   const QsaSegSlot* __restrict__ d_slots,
                                   QsaSegRowMap row_map,
                                   const QsaSegRowMap* __restrict__ d_row_map,
                                   int row_off,
                                   const long long* __restrict__ at,
                                   float* __restrict__ score,
                                   int score_stride,
                                   int max_blocks,
                                   int top_blocks,
                                   int idx_heads,
                                   int idx_dim,
                                   int idx_block,
                                   int rows) {
    __shared__ long long   s_nv[kQsaSegMaxRows];
    __shared__ const void* s_pfx_ptr[kQsaSegMaxRows];
    __shared__ const void* s_sfx_ptr[kQsaSegMaxRows];
    __shared__ int32_t     s_pfx_blk[kQsaSegMaxRows];
    __shared__ uint8_t     s_act_rows[kQsaSegMaxRows];
    __shared__ int         s_n_act;
    __shared__ int         s_uni_mode;  // 0 = general, 1 = uniform pfx, 2 = uniform sfx (pb == 0)
    __shared__ long long   s_min_nv;
    __shared__ long long   s_max_nv;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b0 = (int) blockIdx.x * 8;
    const int b = b0 + warp;

    // Step 1: cooperatively gather per-row geometry and pool pointers (cast via void* for FP32/FP16 ABI independence).
    if (tid < rows) {
        const long long p = at[2 * tid];
        const long long nv = (p + 1) / idx_block;
        s_nv[tid] = nv;
        if (nv > top_blocks && nv > 0) {
            const uint8_t sid = d_row_map ? d_row_map->slot[row_off + tid] : row_map.slot[tid];
            const QsaSegSlot* const sl = &d_slots[sid];
            s_pfx_blk[tid] = sl->pfx_blocks > 0 ? sl->pfx_blocks : 0;
            s_pfx_ptr[tid] = static_cast<const void*>(sl->pfx_idx_pool);
            s_sfx_ptr[tid] = static_cast<const void*>(sl->idx_pool);
        } else {
            s_pfx_blk[tid] = 0;
            s_pfx_ptr[tid] = nullptr;
            s_sfx_ptr[tid] = nullptr;
        }
    }
    __syncthreads();

    // Step 2: filter active rows (nv > top_blocks) and detect CTA-uniform prefix / non-CoW suffix fast paths.
    if (tid == 0) {
        int n_act = 0;
        long long min_nv = 0;
        long long max_nv = 0;
        bool uni_pfx = false;
        bool uni_sfx = false;
        const void* pfx0 = nullptr;
        const void* sfx0 = nullptr;
        int32_t pb0 = 0;
        const int b_end = (max_blocks - b0 > 8) ? (b0 + 8) : max_blocks;

        for (int r = 0; r < rows; ++r) {
            const long long nv = s_nv[r];
            if (nv <= top_blocks) continue;
            s_act_rows[n_act] = static_cast<uint8_t>(r);
            const void* pp = s_pfx_ptr[r];
            const void* sp = s_sfx_ptr[r];
            const int32_t pb = s_pfx_blk[r];
            if (n_act == 0) {
                min_nv = nv;
                max_nv = nv;
                pfx0 = pp;
                sfx0 = sp;
                pb0 = pb;
                uni_pfx = (pp != nullptr && pb > 0 && b_end <= pb);
                uni_sfx = (pb == 0 && sp != nullptr);
            } else {
                if (nv < min_nv) min_nv = nv;
                if (nv > max_nv) max_nv = nv;
                if (uni_pfx && (pp != pfx0 || pb != pb0)) uni_pfx = false;
                if (uni_sfx && (pb != 0 || sp != sfx0)) uni_sfx = false;
            }
            ++n_act;
        }
        s_n_act = n_act;
        s_min_nv = min_nv;
        s_max_nv = max_nv;
        if (n_act >= 1 && uni_pfx) {
            s_uni_mode = 1;
        } else if (n_act >= 2 && uni_sfx) {
            s_uni_mode = 2;
        } else {
            s_uni_mode = 0;
        }
    }
    __syncthreads();

    // Step 3: exit after both barriers so no warp stalls at __syncthreads().
    const int n_act = s_n_act;
    if (n_act == 0 || b >= max_blocks) return;

    if (b >= s_max_nv) {
        if (lane == 0) {
            for (int i = 0; i < n_act; ++i) {
                const int t = s_act_rows[i];
                score[(size_t) t * (size_t) score_stride + (size_t) b] = -INFINITY;
            }
        }
        return;
    }

    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    const int uni_mode = s_uni_mode;

    // Step 4a: uniform fast path (all active rows read the exact same block b from one pool).
    if (uni_mode != 0) {
        const uint8_t t_first = s_act_rows[0];
        const void* ptr = (uni_mode == 1) ? s_pfx_ptr[t_first] : s_sfx_ptr[t_first];
        const void* kb = advance_pool<POOL_F16>(ptr, b, idx_dim);
        const bool no_mask = (b < s_min_nv);

        if constexpr (DIM128) {
            const bool kb_ok = kb_aligned<POOL_F16>(kb);
            const float4 k4 = kb_ok ? load_k4<POOL_F16>(kb, lane) : make_float4(0.f, 0.f, 0.f, 0.f);
            if (no_mask) {
                for (int i = 0; i < n_act; ++i) {
                    const int t = s_act_rows[i];
                    const float* qt = idx_q + (size_t) t * (size_t) idx_heads * 128;
                    const bool qt_ok = (reinterpret_cast<uintptr_t>(qt) & 15u) == 0u;
                    const float sc = (kb_ok && qt_ok)
                        ? score_row_vec128(k4, qt, idx_heads, lane, inv_sqrt_d)
                        : score_row_scalar<POOL_F16>(kb, qt, idx_heads, 128, lane, inv_sqrt_d);
                    if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = sc;
                }
            } else {
                for (int i = 0; i < n_act; ++i) {
                    const int t = s_act_rows[i];
                    if (b >= s_nv[t]) {
                        if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = -INFINITY;
                        continue;
                    }
                    const float* qt = idx_q + (size_t) t * (size_t) idx_heads * 128;
                    const bool qt_ok = (reinterpret_cast<uintptr_t>(qt) & 15u) == 0u;
                    const float sc = (kb_ok && qt_ok)
                        ? score_row_vec128(k4, qt, idx_heads, lane, inv_sqrt_d)
                        : score_row_scalar<POOL_F16>(kb, qt, idx_heads, 128, lane, inv_sqrt_d);
                    if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = sc;
                }
            }
        } else {
            float k_reg[8];
            load_k_reg<POOL_F16>(kb, idx_dim, lane, k_reg);
            for (int i = 0; i < n_act; ++i) {
                const int t = s_act_rows[i];
                if (!no_mask && b >= s_nv[t]) {
                    if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = -INFINITY;
                    continue;
                }
                const float* qt = idx_q + (size_t) t * (size_t) idx_heads * (size_t) idx_dim;
                const float sc = score_row_reg(k_reg, qt, idx_heads, idx_dim, lane, inv_sqrt_d);
                if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = sc;
            }
        }
        return;
    }

    // Step 4b: general multi-group path using a 64-bit completion mask (n_act <= kQsaSegMaxRows == 64).
    static_assert(kQsaSegMaxRows <= 64, "64-bit done mask requires kQsaSegMaxRows <= 64");
    uint64_t done = 0ULL;
    for (int i = 0; i < n_act; ++i) {
        if ((done >> i) & 1ULL) continue;
        const int t0 = s_act_rows[i];
        if (b >= s_nv[t0]) {
            if (lane == 0) score[(size_t) t0 * (size_t) score_stride + (size_t) b] = -INFINITY;
            done |= (1ULL << i);
            continue;
        }
        const int32_t pb0 = s_pfx_blk[t0];
        const bool in_pfx0 = (pb0 > 0 && b < pb0);
        const void* ptr0 = in_pfx0 ? s_pfx_ptr[t0] : s_sfx_ptr[t0];
        const int lb0 = in_pfx0 ? b : (b - pb0);
        const void* kb0 = advance_pool<POOL_F16>(ptr0, lb0, idx_dim);

        if constexpr (DIM128) {
            const bool kb0_ok = kb_aligned<POOL_F16>(kb0);
            const float4 k4 = kb0_ok ? load_k4<POOL_F16>(kb0, lane) : make_float4(0.f, 0.f, 0.f, 0.f);
            for (int j = i; j < n_act; ++j) {
                if ((done >> j) & 1ULL) continue;
                const int tj = s_act_rows[j];
                if (b >= s_nv[tj]) {
                    if (lane == 0) score[(size_t) tj * (size_t) score_stride + (size_t) b] = -INFINITY;
                    done |= (1ULL << j);
                    continue;
                }
                const int32_t pbj = s_pfx_blk[tj];
                const bool in_pfxj = (pbj > 0 && b < pbj);
                const void* ptrj = in_pfxj ? s_pfx_ptr[tj] : s_sfx_ptr[tj];
                const int lbj = in_pfxj ? b : (b - pbj);
                if (ptrj == ptr0 && lbj == lb0) {
                    const float* qtj = idx_q + (size_t) tj * (size_t) idx_heads * 128;
                    const bool qt_ok = (reinterpret_cast<uintptr_t>(qtj) & 15u) == 0u;
                    const float sc = (kb0_ok && qt_ok)
                        ? score_row_vec128(k4, qtj, idx_heads, lane, inv_sqrt_d)
                        : score_row_scalar<POOL_F16>(kb0, qtj, idx_heads, 128, lane, inv_sqrt_d);
                    if (lane == 0) score[(size_t) tj * (size_t) score_stride + (size_t) b] = sc;
                    done |= (1ULL << j);
                }
            }
        } else {
            float k_reg[8];
            load_k_reg<POOL_F16>(kb0, idx_dim, lane, k_reg);
            for (int j = i; j < n_act; ++j) {
                if ((done >> j) & 1ULL) continue;
                const int tj = s_act_rows[j];
                if (b >= s_nv[tj]) {
                    if (lane == 0) score[(size_t) tj * (size_t) score_stride + (size_t) b] = -INFINITY;
                    done |= (1ULL << j);
                    continue;
                }
                const int32_t pbj = s_pfx_blk[tj];
                const bool in_pfxj = (pbj > 0 && b < pbj);
                const void* ptrj = in_pfxj ? s_pfx_ptr[tj] : s_sfx_ptr[tj];
                const int lbj = in_pfxj ? b : (b - pbj);
                if (ptrj == ptr0 && lbj == lb0) {
                    const float* qtj = idx_q + (size_t) tj * (size_t) idx_heads * (size_t) idx_dim;
                    const float sc = score_row_reg(k_reg, qtj, idx_heads, idx_dim, lane, inv_sqrt_d);
                    if (lane == 0) score[(size_t) tj * (size_t) score_stride + (size_t) b] = sc;
                    done |= (1ULL << j);
                }
            }
        }
    }
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
// CUDA sw4_r4_b1 sub-warp v2 (SW=4, R_TILE=4, strided ownership matching CUDA warp_sum o=16,8,4,2,1,
// Q cached in shared memory). AMD HIP keeps the legacy kernel untouched because RDNA uses o=1,2,4,8,16.
constexpr int kSw4SubWarp = 4;
constexpr int kSw4RTile = 4;
constexpr int kSw4BPerWarp = WARP / kSw4SubWarp;
constexpr int kSw4BPerCta = 8 * kSw4BPerWarp;
constexpr int kSw4KeysPerLane = WARP / kSw4SubWarp;
constexpr int kSw4MaxGrp = 2 * kSw4RTile;
constexpr int kSw4HtSize = 64;
constexpr int kSw4BypassMaxBlocks = 1024;

template <int W>
struct Sw4VecF {
    float v[W];
    __device__ __forceinline__ Sw4VecF<W> operator+(const Sw4VecF<W>& o) const {
        Sw4VecF<W> r;
#pragma unroll
        for (int i = 0; i < W; ++i) r.v[i] = v[i] + o.v[i];
        return r;
    }
};

__device__ __forceinline__ float dot4_exact(float4 k4, float4 q4) {
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
}

__device__ __forceinline__ float finish_4heads(float d0, float d1, float d2, float d3, float inv_sqrt_d) {
    float total = 0.0f;
    total += (d0 > 0.0f ? d0 : 0.0f);
    total += (d1 > 0.0f ? d1 : 0.0f);
    total += (d2 > 0.0f ? d2 : 0.0f);
    total += (d3 > 0.0f ? d3 : 0.0f);
    return total * inv_sqrt_d;
}

// Post-order binary tree matching CUDA warp_sum (o = 16, 8, 4); compile-time OFF avoids local spills.
template <int N, int STRIDE, int OFF, typename Fn>
__device__ __forceinline__ Sw4VecF<Fn::kW> sw4_eval_tree_strided(const Fn& fn) {
    if constexpr (N == 1) {
        return fn.template eval<OFF>();
    } else {
        return sw4_eval_tree_strided<N / 2, STRIDE * 2, OFF>(fn) +
               sw4_eval_tree_strided<N / 2, STRIDE * 2, OFF + STRIDE>(fn);
    }
}

template <int W>
__device__ __forceinline__ void sw4_shfl_sum(Sw4VecF<W>& x) {
#pragma unroll
    for (int o = kSw4SubWarp / 2; o > 0; o >>= 1) {
#pragma unroll
        for (int i = 0; i < W; ++i) x.v[i] += __shfl_xor_sync(0xffffffffu, x.v[i], o, kSw4SubWarp);
    }
}

template <bool POOL_F16, int I = 0>
__device__ __forceinline__ void sw4_load_k_all(float4 (&k)[kSw4KeysPerLane], const void* kb, int t, bool active) {
    if constexpr (I < kSw4KeysPerLane) {
        const int m = t + I * kSw4SubWarp;
        k[I] = active ? load_k4<POOL_F16>(kb, m) : make_float4(0.f, 0.f, 0.f, 0.f);
        sw4_load_k_all<POOL_F16, I + 1>(k, kb, t, active);
    }
}

template <int W>
struct Sw4EvalPreloadedK {
    static constexpr int kW = W;
    const float4 (&k)[kSw4KeysPerLane];
    const float4 (&s_q)[kSw4RTile][4][WARP];
    int i0, i1, t;

    template <int OFF>
    __device__ __forceinline__ Sw4VecF<W> eval() const {
        constexpr int ki = OFF / kSw4SubWarp;
        const float4 kv = k[ki];
        const int qi = t + OFF;
        Sw4VecF<W> r;
        r.v[0] = dot4_exact(kv, s_q[i0][0][qi]);
        r.v[1] = dot4_exact(kv, s_q[i0][1][qi]);
        r.v[2] = dot4_exact(kv, s_q[i0][2][qi]);
        r.v[3] = dot4_exact(kv, s_q[i0][3][qi]);
        if constexpr (W == 8) {
            r.v[4] = dot4_exact(kv, s_q[i1][0][qi]);
            r.v[5] = dot4_exact(kv, s_q[i1][1][qi]);
            r.v[6] = dot4_exact(kv, s_q[i1][2][qi]);
            r.v[7] = dot4_exact(kv, s_q[i1][3][qi]);
        }
        return r;
    }
};

__device__ __forceinline__ uint32_t sw4_grp_hash(const void* ptr, int32_t pb_key, uint32_t mask) {
    uint64_t x = uint64_t(reinterpret_cast<uintptr_t>(ptr)) ^
                 (uint64_t(uint32_t(pb_key)) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    return uint32_t(x) & mask;
}

__device__ __forceinline__ int sw4_build_groups(
    int n_act, int b0, int b_end, const uint8_t (&s_act_r)[kSw4RTile],
    const long long (&s_nv)[kSw4RTile], const int32_t (&s_pfx_blk)[kSw4RTile],
    const void* (&s_pfx_ptr)[kSw4RTile], const void* (&s_sfx_ptr)[kSw4RTile],
    int32_t (&s_pfx_end)[kSw4RTile], uint8_t (&s_ht)[kSw4HtSize],
    const void* (&s_grp_ptr)[kSw4MaxGrp], int32_t (&s_grp_pb)[kSw4MaxGrp],
    int32_t (&s_grp_lo)[kSw4MaxGrp], int32_t (&s_grp_hi)[kSw4MaxGrp],
    uint32_t (&s_grp_mask)[kSw4MaxGrp]) {
    // At most 2 insertions per active row (<= 2 * kSw4RTile == 8 == kSw4MaxGrp << kSw4HtSize == 64),
    // so linear probing always finds an empty 0xFF slot.
    int n_grp = 0;
    auto ins = [&](const void* ptr, int32_t key, int32_t lo, int32_t hi, int ai) {
        if (lo >= hi || !ptr) return;
        uint32_t slot = sw4_grp_hash(ptr, key, kSw4HtSize - 1u);
        for (;;) {
            const uint8_t idx = s_ht[slot];
            if (idx == 0xFFu) {
                const int g = n_grp++;
                s_ht[slot] = uint8_t(g);
                s_grp_ptr[g] = ptr;
                s_grp_pb[g] = key;
                s_grp_lo[g] = lo;
                s_grp_hi[g] = hi;
                s_grp_mask[g] = (1u << ai);
                return;
            }
            if (s_grp_ptr[idx] == ptr && s_grp_pb[idx] == key) {
                if (lo < s_grp_lo[idx]) s_grp_lo[idx] = lo;
                if (hi > s_grp_hi[idx]) s_grp_hi[idx] = hi;
                s_grp_mask[idx] |= (1u << ai);
                return;
            }
            slot = (slot + 1u) & (kSw4HtSize - 1u);
        }
    };
    for (int i = 0; i < n_act; ++i) {
        const int r = s_act_r[i];
        const int32_t pb = s_pfx_blk[r];
        const int32_t nvc = (s_nv[r] >= b_end) ? b_end : (int32_t) s_nv[r];
        const int32_t pe = (pb < nvc) ? pb : nvc;
        s_pfx_end[i] = pe;
        if (pb > 0 && b0 < pe) ins(s_pfx_ptr[r], -1, b0, pe, i);
        const int32_t ss = (b0 > pb) ? b0 : pb;
        if (ss < nvc) ins(s_sfx_ptr[r], pb, ss, nvc, i);
    }
    return n_grp;
}

template <bool POOL_F16>
__device__ __forceinline__ void sw4_score_body(
    const float* __restrict__ idx_q, const QsaSegSlot* __restrict__ d_slots,
    long long my_nv, uint8_t my_sid, float* __restrict__ score,
    int score_stride, int max_blocks, int top_blocks, int idx_heads, int idx_dim,
    int r_base, int r_cnt) {
    __shared__ float4      s_q[kSw4RTile][4][WARP];
    __shared__ long long   s_nv[kSw4RTile];
    __shared__ long long   s_min_nv;
    __shared__ long long   s_max_nv;
    __shared__ const void* s_pfx_ptr[kSw4RTile];
    __shared__ const void* s_sfx_ptr[kSw4RTile];
    __shared__ const void* s_grp_ptr[kSw4MaxGrp];
    __shared__ int32_t     s_pfx_blk[kSw4RTile];
    __shared__ int32_t     s_pfx_end[kSw4RTile];
    __shared__ int32_t     s_grp_pb[kSw4MaxGrp];
    __shared__ int32_t     s_grp_lo[kSw4MaxGrp];
    __shared__ int32_t     s_grp_hi[kSw4MaxGrp];
    __shared__ uint32_t    s_grp_mask[kSw4MaxGrp];
    __shared__ uint8_t     s_act_r[kSw4RTile];
    __shared__ uint8_t     s_ht[kSw4HtSize];
    __shared__ int         s_n_act;
    __shared__ int         s_n_grp;
    __shared__ int         s_uni_mode;
    __shared__ int         s_all_qt_ok;
    __shared__ int32_t     s_uni_pb;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_id = lane / kSw4SubWarp;
    const int sub_t = lane & (kSw4SubWarp - 1);
    const int b0 = (int) blockIdx.x * kSw4BPerCta;
    const int b_end = (max_blocks - b0 > kSw4BPerCta) ? (b0 + kSw4BPerCta) : max_blocks;

    if (tid < kSw4HtSize) s_ht[tid] = 0xFFu;
    if (tid < r_cnt) {
        s_nv[tid] = my_nv;
        if (my_nv > top_blocks && my_nv > 0) {
            const QsaSegSlot* const sl = &d_slots[my_sid];
            s_pfx_blk[tid] = sl->pfx_blocks > 0 ? sl->pfx_blocks : 0;
            s_pfx_ptr[tid] = static_cast<const void*>(sl->pfx_idx_pool);
            s_sfx_ptr[tid] = static_cast<const void*>(sl->idx_pool);
        } else {
            s_pfx_blk[tid] = 0;
            s_pfx_ptr[tid] = nullptr;
            s_sfx_ptr[tid] = nullptr;
        }
    }
    __syncthreads();  // Barrier 1

    if (tid == 0) {
        int n_act = 0;
        int32_t pb0 = 0;
        long long min_nv = 0;
        long long max_nv = 0;
        bool u_p = false;
        bool u_s0 = false;
        bool u_se = false;
        bool qt_ok = (idx_dim == 128 && idx_heads == 4);
        const void* p0 = nullptr;
        const void* s0 = nullptr;
        for (int r = 0; r < r_cnt; ++r) {
            const long long nv = s_nv[r];
            if (nv <= top_blocks) continue;
            s_act_r[n_act] = static_cast<uint8_t>(r);
            const void* pp = s_pfx_ptr[r];
            const void* sp = s_sfx_ptr[r];
            const int32_t pb = s_pfx_blk[r];
            if (qt_ok && (reinterpret_cast<uintptr_t>(idx_q + (size_t) (r_base + r) * 512u) & 15u)) {
                qt_ok = false;
            }
            if (n_act == 0) {
                min_nv = max_nv = nv;
                p0 = pp;
                s0 = sp;
                pb0 = pb;
                u_p = (pp != nullptr && pb > 0 && b_end <= pb);
                u_s0 = (pb == 0 && sp != nullptr);
                u_se = (pb > 0 && b0 >= pb && sp != nullptr);
            } else {
                if (nv < min_nv) min_nv = nv;
                if (nv > max_nv) max_nv = nv;
                if (u_p && (pp != p0 || pb <= 0 || b_end > pb)) u_p = false;
                if (u_s0 && (pb != 0 || sp != s0)) u_s0 = false;
                if (u_se && (pb != pb0 || sp != s0)) u_se = false;
            }
            ++n_act;
        }
        s_n_act = n_act;
        s_min_nv = min_nv;
        s_max_nv = max_nv;
        s_all_qt_ok = qt_ok ? 1 : 0;
        const int um = (n_act >= 1 && u_p) ? 1 : ((n_act >= 1 && u_s0) ? 2 : ((n_act >= 1 && u_se) ? 3 : 0));
        if (um == 3) s_uni_pb = pb0;
        s_uni_mode = um;
        s_n_grp = (n_act > 0 && max_nv > b0 && um == 0 && qt_ok)
            ? sw4_build_groups(n_act, b0, b_end, s_act_r, s_nv, s_pfx_blk, s_pfx_ptr, s_sfx_ptr,
                               s_pfx_end, s_ht, s_grp_ptr, s_grp_pb, s_grp_lo, s_grp_hi, s_grp_mask)
            : 0;
    }
    __syncthreads();  // Barrier 2

    const int n_act = s_n_act;
    if (n_act == 0) return;  // CTA-uniform exit before Barrier 3
    if (s_max_nv <= b0) {
        const int b_all = b0 + warp * kSw4BPerWarp + sub_id;
        if (b_all < b_end && sub_t == 0) {
            for (int i = 0; i < n_act; ++i) {
                score[(size_t) (r_base + s_act_r[i]) * (size_t) score_stride + (size_t) b_all] = -INFINITY;
            }
        }
        return;  // CTA-uniform exit before Barrier 3
    }

    if (s_all_qt_ok) {
        const int total_q4 = n_act * 128;
        for (int idx = tid; idx < total_q4; idx += 256) {
            const int i = idx >> 7;
            const int hl = idx & 127;
            const int h = hl >> 5;
            const int m = hl & 31;
            const int t = r_base + s_act_r[i];
            s_q[i][h][m] = __ldg(reinterpret_cast<const float4*>(idx_q + (size_t) t * 512u) + hl);
        }
    }
    __syncthreads();  // Barrier 3 (CTA-uniform)

    const int b_w0 = b0 + warp * kSw4BPerWarp;
    if (b_w0 >= b_end) return;  // warp-uniform exit after all barriers
    const int w_hi = (b_end < b_w0 + kSw4BPerWarp) ? b_end : (b_w0 + kSw4BPerWarp);
    const int b = b_w0 + sub_id;
    const bool in_range = (b < b_end);
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    if (!s_all_qt_ok) {
        for (int bb = b_w0; bb < w_hi; ++bb) {
            for (int i = 0; i < n_act; ++i) {
                const int r = s_act_r[i];
                const int t = r_base + r;
                if (bb >= s_nv[r]) {
                    if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) bb] = -INFINITY;
                    continue;
                }
                const int32_t pb = s_pfx_blk[r];
                const bool ip = (pb > 0 && bb < pb);
                const void* kb_s = advance_pool<POOL_F16>(ip ? s_pfx_ptr[r] : s_sfx_ptr[r],
                                                          ip ? bb : (bb - pb), idx_dim);
                const float sc = score_row_scalar<POOL_F16>(
                    kb_s, idx_q + (size_t) t * (size_t) idx_heads * (size_t) idx_dim,
                    idx_heads, idx_dim, lane, inv_sqrt_d);
                if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) bb] = sc;
            }
        }
        return;
    }

    // Write -INFINITY for masked tail blocks in [s_min_nv, b_end) for active rows.
    if (w_hi > s_min_nv && in_range && sub_t == 0) {
        for (int i = 0; i < n_act; ++i) {
            const int r = s_act_r[i];
            if (b >= s_nv[r]) {
                score[(size_t) (r_base + r) * (size_t) score_stride + (size_t) b] = -INFINITY;
            }
        }
    }
    if (b_w0 >= s_max_nv) return;  // warp-uniform

    auto scalar_fallback = [&](const void* ptr, int32_t pb_grp, uint32_t mask, bool is_uni) {
        const int32_t pb_off = (pb_grp < 0) ? 0 : pb_grp;
        for (int bb = b_w0; bb < w_hi; ++bb) {
            for (uint32_t m = mask; m; m &= m - 1u) {
                const int i = __ffs(m) - 1;
                const int r = s_act_r[i];
                const int t = r_base + r;
                if (bb >= s_nv[r]) {
                    if (is_uni && lane == 0) {
                        score[(size_t) t * (size_t) score_stride + (size_t) bb] = -INFINITY;
                    }
                    continue;
                }
                const int32_t r_lo = is_uni ? b_w0 : ((pb_grp < 0) ? b0 : ((b0 > pb_grp) ? b0 : pb_grp));
                const int32_t r_hi = is_uni
                    ? w_hi
                    : ((pb_grp < 0) ? s_pfx_end[i] : ((s_nv[r] >= b_end) ? b_end : (int32_t) s_nv[r]));
                if (bb < r_lo || bb >= r_hi) continue;
                const void* kb_s = advance_pool<POOL_F16>(ptr, bb - pb_off, idx_dim);
                const float sc = score_row_scalar<POOL_F16>(
                    kb_s, idx_q + (size_t) t * (size_t) idx_heads * (size_t) idx_dim,
                    idx_heads, idx_dim, lane, inv_sqrt_d);
                if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) bb] = sc;
            }
        }
    };

    auto score_grp = [&](const void* ptr, int32_t pb_grp, int g_lo, int g_hi, uint32_t mask, bool is_uni) {
        if (!kb_aligned<POOL_F16>(ptr)) {
            scalar_fallback(ptr, pb_grp, mask, is_uni);
            return;
        }
        const int32_t pb_off = (pb_grp < 0) ? 0 : pb_grp;
        const bool active_blk = in_range && (b >= g_lo && b < g_hi && b < s_max_nv);
        const void* kb = active_blk ? advance_pool<POOL_F16>(ptr, b - pb_off, 128) : nullptr;
        auto row_ok = [&](int i) -> bool {
            if (!active_blk) return false;
            const int r = s_act_r[i];
            if (is_uni) return b < s_nv[r];
            const int32_t r_lo = (pb_grp < 0) ? b0 : ((b0 > pb_grp) ? b0 : pb_grp);
            const int32_t r_hi = (pb_grp < 0)
                ? s_pfx_end[i]
                : ((s_nv[r] >= b_end) ? b_end : (int32_t) s_nv[r]);
            return (b >= r_lo && b < r_hi);
        };

        float4 k[kSw4KeysPerLane];
        sw4_load_k_all<POOL_F16>(k, kb, sub_t, active_blk);
        uint32_t m = mask;
        while (m) {
            const int i0 = __ffs(m) - 1;
            m &= m - 1u;
            const bool ok0 = row_ok(i0);
            if (m) {
                const int i1 = __ffs(m) - 1;
                m &= m - 1u;
                const bool ok1 = row_ok(i1);
                Sw4EvalPreloadedK<8> fn{k, s_q, i0, i1, sub_t};
                Sw4VecF<8> d = sw4_eval_tree_strided<kSw4KeysPerLane, kSw4SubWarp, 0>(fn);
                sw4_shfl_sum(d);
                if (sub_t == 0 && ok0) {
                    score[(size_t) (r_base + s_act_r[i0]) * (size_t) score_stride + (size_t) b] =
                        finish_4heads(d.v[0], d.v[1], d.v[2], d.v[3], inv_sqrt_d);
                }
                if (sub_t == 0 && ok1) {
                    score[(size_t) (r_base + s_act_r[i1]) * (size_t) score_stride + (size_t) b] =
                        finish_4heads(d.v[4], d.v[5], d.v[6], d.v[7], inv_sqrt_d);
                }
            } else {
                Sw4EvalPreloadedK<4> fn{k, s_q, i0, i0, sub_t};
                Sw4VecF<4> d = sw4_eval_tree_strided<kSw4KeysPerLane, kSw4SubWarp, 0>(fn);
                sw4_shfl_sum(d);
                if (sub_t == 0 && ok0) {
                    score[(size_t) (r_base + s_act_r[i0]) * (size_t) score_stride + (size_t) b] =
                        finish_4heads(d.v[0], d.v[1], d.v[2], d.v[3], inv_sqrt_d);
                }
            }
        }
    };

    if (s_uni_mode != 0) {
        const int32_t pb_grp = (s_uni_mode == 3) ? s_uni_pb : 0;
        const int eff_hi = (s_max_nv < w_hi) ? (int) s_max_nv : w_hi;
        score_grp(s_uni_mode == 1 ? s_pfx_ptr[s_act_r[0]] : s_sfx_ptr[s_act_r[0]],
                  pb_grp, b_w0, eff_hi, (1u << n_act) - 1u, true);
        return;
    }
    for (int g = 0; g < s_n_grp; ++g) {
        const int32_t g_lo = s_grp_lo[g];
        const int32_t g_hi = s_grp_hi[g];
        if (w_hi <= g_lo || b_w0 >= g_hi) continue;
        score_grp(s_grp_ptr[g], s_grp_pb[g], g_lo, g_hi, s_grp_mask[g], false);
    }
}

template <bool POOL_F16>
__global__ void __launch_bounds__(256)
q4_qsa_score_seg_shared_pfx_sw4_dmap_kernel(const float* __restrict__ idx_q,
                                            const QsaSegSlot* __restrict__ d_slots,
                                            const QsaSegRowMap* __restrict__ d_row_map,
                                            int row_off,
                                            const long long* __restrict__ at,
                                            float* __restrict__ score,
                                            int score_stride,
                                            int max_blocks,
                                            int top_blocks,
                                            int idx_heads,
                                            int idx_dim,
                                            int idx_block,
                                            int rows) {
    const int tid = (int) threadIdx.x;
    const int r_base = (int) blockIdx.y * kSw4RTile;
    const int r_cnt = (rows - r_base > kSw4RTile) ? kSw4RTile : (rows - r_base);
    long long nv = 0;
    uint8_t sid = 0;
    if (tid < r_cnt) {
        const int t = r_base + tid;
        nv = (at[2 * t] + 1) / idx_block;
        if (nv > top_blocks && nv > 0) sid = d_row_map->slot[row_off + t];
    }
    sw4_score_body<POOL_F16>(idx_q, d_slots, nv, sid, score, score_stride, max_blocks,
                             top_blocks, idx_heads, idx_dim, r_base, r_cnt);
}

template <bool POOL_F16>
__global__ void __launch_bounds__(256)
q4_qsa_score_seg_shared_pfx_sw4_rm_kernel(const float* __restrict__ idx_q,
                                          const QsaSegSlot* __restrict__ d_slots,
                                          QsaSegRowMap row_map,
                                          const long long* __restrict__ at,
                                          float* __restrict__ score,
                                          int score_stride,
                                          int max_blocks,
                                          int top_blocks,
                                          int idx_heads,
                                          int idx_dim,
                                          int idx_block,
                                          int rows) {
    const int tid = (int) threadIdx.x;
    const int r_base = (int) blockIdx.y * kSw4RTile;
    const int r_cnt = (rows - r_base > kSw4RTile) ? kSw4RTile : (rows - r_base);
    long long nv = 0;
    uint8_t sid = 0;
    if (tid < r_cnt) {
        const int t = r_base + tid;
        nv = (at[2 * t] + 1) / idx_block;
        if (nv > top_blocks && nv > 0) sid = row_map.at(t);
    }
    sw4_score_body<POOL_F16>(idx_q, d_slots, nv, sid, score, score_stride, max_blocks,
                             top_blocks, idx_heads, idx_dim, r_base, r_cnt);
}
#endif  // !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)

}  // namespace

bool q4_qsa_score_seg_shared_pfx(const float* idx_q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                                 const long long* at, float* score, int score_stride, int max_blocks,
                                 int top_blocks, int idx_heads, int idx_dim, int idx_block, int rows,
                                 void* stream, const QsaSegRowMap* d_row_map, int row_off,
                                 bool pool_f16) {
    if (rows < 2 || rows > kQsaSegMaxRows || max_blocks <= 0 ||
        idx_heads <= 0 || idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0 ||
        idx_block <= 0 || score_stride < max_blocks ||
        !idx_q || !d_slots || !at || !score ||
        (d_row_map && (row_off < 0 || row_off > kQsaSegMaxRows - rows))) {
        return false;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    // Small max_blocks is faster on q4_qsa_score_seg (e.g., 5.13-5.34 vs 56-58 us/L at c16_2K on sm_120).
    if (max_blocks <= kSw4BypassMaxBlocks) return false;
    if (idx_heads == 4 && idx_dim == 128) {
        const dim3 blocks(grid_div((size_t) max_blocks, kSw4BPerCta), grid_div((size_t) rows, kSw4RTile));
        if (d_row_map) {
            if (pool_f16) {
                q4_qsa_score_seg_shared_pfx_sw4_dmap_kernel<true><<<blocks, 256, 0, cs(stream)>>>(
                    idx_q, d_slots, d_row_map, row_off, at, score, score_stride, max_blocks,
                    top_blocks, idx_heads, idx_dim, idx_block, rows);
            } else {
                q4_qsa_score_seg_shared_pfx_sw4_dmap_kernel<false><<<blocks, 256, 0, cs(stream)>>>(
                    idx_q, d_slots, d_row_map, row_off, at, score, score_stride, max_blocks,
                    top_blocks, idx_heads, idx_dim, idx_block, rows);
            }
        } else {
            if (pool_f16) {
                q4_qsa_score_seg_shared_pfx_sw4_rm_kernel<true><<<blocks, 256, 0, cs(stream)>>>(
                    idx_q, d_slots, row_map, at, score, score_stride, max_blocks,
                    top_blocks, idx_heads, idx_dim, idx_block, rows);
            } else {
                q4_qsa_score_seg_shared_pfx_sw4_rm_kernel<false><<<blocks, 256, 0, cs(stream)>>>(
                    idx_q, d_slots, row_map, at, score, score_stride, max_blocks,
                    top_blocks, idx_heads, idx_dim, idx_block, rows);
            }
        }
        launched("q4_qsa_score_seg_shared_pfx");
        return true;
    }
#endif
    const dim3 blocks(grid_div((size_t) max_blocks, 8), 1);
    if (pool_f16) {
        if (idx_dim == 128) {
            q4_qsa_score_seg_shared_pfx_kernel<true, true><<<blocks, 256, 0, cs(stream)>>>(
                idx_q, d_slots, row_map, d_row_map, row_off, at, score, score_stride, max_blocks,
                top_blocks, idx_heads, idx_dim, idx_block, rows);
        } else {
            q4_qsa_score_seg_shared_pfx_kernel<true, false><<<blocks, 256, 0, cs(stream)>>>(
                idx_q, d_slots, row_map, d_row_map, row_off, at, score, score_stride, max_blocks,
                top_blocks, idx_heads, idx_dim, idx_block, rows);
        }
    } else {
        if (idx_dim == 128) {
            q4_qsa_score_seg_shared_pfx_kernel<false, true><<<blocks, 256, 0, cs(stream)>>>(
                idx_q, d_slots, row_map, d_row_map, row_off, at, score, score_stride, max_blocks,
                top_blocks, idx_heads, idx_dim, idx_block, rows);
        } else {
            q4_qsa_score_seg_shared_pfx_kernel<false, false><<<blocks, 256, 0, cs(stream)>>>(
                idx_q, d_slots, row_map, d_row_map, row_off, at, score, score_stride, max_blocks,
                top_blocks, idx_heads, idx_dim, idx_block, rows);
        }
    }
    launched("q4_qsa_score_seg_shared_pfx");
    return true;
}

}  // namespace strata::poly

#endif  // !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
