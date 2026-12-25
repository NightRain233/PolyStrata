// src/poly/qwen4_qsa_shared_pfx.cu - Opt-in single-launch grouped shared-prefix QSA indexer scoring for CUDA/HIP.
//
// Activated only when STRATA_POLY_QSA_SHARED_PFX=1 (default OFF). Groups rows sharing the same
// `(pfx_idx_pool, pfx_blocks)` prefix block or `idx_pool` suffix/non-CoW block inside static shared
// memory so each unique pooled key block is read ONCE per warp and reused across all rows in the group
// (0-ULP bit-exact to `q4_qsa_score_seg`). Supports AR/Linear/BMTP, mixed multi-room batches, FP32/FP16
// `idx_pool` (via `void*` slot casts), and CUDA Graph indirect `d_row_map` + `row_off`.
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
