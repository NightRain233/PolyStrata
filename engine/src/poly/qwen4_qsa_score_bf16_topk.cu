// src/poly/qwen4_qsa_score_bf16_topk.cu - SM80+ CUDA BF16 QSA score matrix + vectorized uint32_t/uint64_t Top-K
// (QT=64 FP16-acc MMA scorer -> 4B-aligned bf16x2 uint16_t score buffer -> uint2 vectorized BF16 load +
// packed uint32_t keys/cand for max_blocks <= 65536 and uint64_t keys/cand for 65536 < max_blocks <= 1048576;
// +0 B extra VRAM via caller scratch; 100% CUDA Graph safe).
#include "qwen4_qsa_score_bf16_topk.hpp"

#if !defined(STRATA_NO_GPU) && !defined(STRATA_POLY_NO_SM80_CUDA) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#include "cuda_tier_query.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace strata::poly {
namespace {

constexpr int IDX_DIM = 128;
constexpr int IDX_HEADS = 4;
constexpr int ADA_QT = 64;
constexpr int ADA_NB = 64;
constexpr int ADA_THREADS = 512;
constexpr int ADA_SMEM = 2 * ADA_NB * IDX_DIM * static_cast<int>(sizeof(uint16_t));  // 32,768 B

constexpr int PT = 256;
constexpr int PART = kQsaScoreBf16Part;       // 4096
constexpr int PITEMS = PART / PT;             // 16
constexpr int KMAX = kQsaScoreBf16TopkBlocks; // 512
constexpr int FAN = 16;
constexpr int kItemsFew = (7 * KMAX + PT - 1) / PT;    // 14
constexpr int kItemsFan = (FAN * KMAX + PT - 1) / PT;  // 32

// FAN_U64 = 8 keeps Items = 16 uint64_t/thread (32 32-bit regs, matching u32 kItemsFan) with
// 0-spill codegen and only 2 merge passes up to 64 partitions (1M context).
constexpr int FAN_U64 = 8;
constexpr int kItemsFanU64 = (FAN_U64 * KMAX + PT - 1) / PT;  // 16

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

// -1 = auto (tier whitelist + STRATA_CUDA_AUTOTUNE), 0 = force off, 1 = force on.
std::atomic<int> g_bf16_topk_override{-1};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ float sel_neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ int swz_off(int row, int col) {
    return row * IDX_DIM + (((col >> 3) ^ (row & 7)) << 3) + (col & 7);
}

__device__ __forceinline__ uint32_t f16x2_cvt(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint32_t bf16x2_cvt(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                      const void* smem) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(sa));
}

__device__ __forceinline__ void mma_f16_acc_sel(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float clamp_f16(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t hmax2_zero(uint32_t x) {
    uint32_t r;
    const uint32_t z = 0u;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(z));
    return r;
}

__device__ __forceinline__ uint32_t block_key_bf16_u32(uint32_t raw, int b) {
    return q4_qsa_block_key_bf16_u32(raw, b);
}

__device__ __forceinline__ uint64_t block_key_bf16_u64(uint32_t raw, int b) {
    return q4_qsa_block_key_bf16_u64(raw, b);
}

__device__ __forceinline__ unsigned score_of(uint32_t k) {
    return k >> 16;
}

__device__ __forceinline__ unsigned score_of(uint64_t k) {
    return static_cast<unsigned>(k >> 32);
}

__device__ __forceinline__ int key_id(uint32_t k) {
    return static_cast<int>(0xFFFFu - (k & 0xFFFFu));
}

__device__ __forceinline__ int key_id(uint64_t k) {
    return static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(k & 0xFFFFFFFFull));
}

// Warp-shuffle exclusive scan over 256 threads (8 warps); zero CUB dependency.
__device__ __forceinline__ int block_excl_scan_256(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    // Prevent nvcc 13.0 (sm_120) from CSE-hoisting (tid>>5)*4 as (tid>>3) from a lane==0 branch into lane==31.
    asm("" : "+r"(warp));
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = (lane < 8) ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < 8) s_warp[lane] = z - w;
        if (lane == 7) s_warp[8] = z;
    }
    __syncthreads();
    total = s_warp[8];
    const int res = s_warp[warp] + x - v;
    __syncthreads();
    return res;
}

template <typename KeyT>
struct PartStorageT {
    using AnchorT = std::conditional_t<sizeof(KeyT) == 8, unsigned long long, unsigned int>;
    union {
        int histogram[4][256];
        KeyT differences[8];
        unsigned highest[8];
        KeyT ties[512];
        uint32_t sort_ids[KMAX];
    } temp;
    KeyT prefix, mask;
    AnchorT anchor;
    int shift, remaining, selected_count;
    int scan[16];  // separate from temp union (avoids CUDA 13 sm_120 CSE of (tid>>5)*4)
};

template <typename KeyT>
struct PartSelectionT {
    PartStorageT<KeyT> s;
    KeyT sel[KMAX];
};

template <typename KeyT, int Items, class Store>
__device__ void select_topk_exact_t(KeyT (&keys)[Items], int count, int K, PartStorageT<KeyT>& s, Store store) {
    constexpr int Bits = 8, Bins = 256, Copies = 4;
    constexpr int KeyBits = static_cast<int>(sizeof(KeyT) * 8);
    using AnchorT = typename PartStorageT<KeyT>::AnchorT;
    const int tid = threadIdx.x;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) kept += (keys[j] != KeyT(0));
        int total;
        int rank = block_excl_scan_256(kept, s.scan, total);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (keys[j]) store(rank++, keys[j]);
        return;
    }
    if (tid == 0) {
        KeyT a = KeyT(0);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (!a) a = keys[j];
        s.anchor = static_cast<AnchorT>(a);
    }
    __syncthreads();
    if (s.anchor == AnchorT(0)) {
        __syncthreads();
        KeyT mine = KeyT(0);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (!mine && keys[j]) mine = keys[j];
        if (mine) atomicMax(&s.anchor, static_cast<AnchorT>(mine));
        __syncthreads();
    }
    const KeyT anchor = static_cast<KeyT>(s.anchor);
    KeyT difference = KeyT(0);
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) difference |= keys[j] ^ anchor;

    if constexpr (sizeof(KeyT) == 8) {
        const unsigned diff_lo = __reduce_or_sync(0xffffffffu, static_cast<unsigned>(difference));
        const unsigned diff_hi = __reduce_or_sync(0xffffffffu, static_cast<unsigned>(difference >> 32));
        __syncthreads();
        if ((tid & 31) == 0) {
            s.temp.differences[tid >> 5] =
                (static_cast<uint64_t>(diff_hi) << 32) | static_cast<uint64_t>(diff_lo);
        }
        __syncthreads();
        if (tid < 32) {
            const uint64_t w = (tid < 8) ? s.temp.differences[tid] : 0ull;
            const unsigned all_lo = __reduce_or_sync(0xffffffffu, static_cast<unsigned>(w));
            const unsigned all_hi = __reduce_or_sync(0xffffffffu, static_cast<unsigned>(w >> 32));
            if (tid == 0) {
                const uint64_t d_all =
                    (static_cast<uint64_t>(all_hi) << 32) | static_cast<uint64_t>(all_lo);
                const int top_bit = d_all ? (63 - __clzll(static_cast<long long>(d_all))) : 0;
                s.shift = (top_bit / Bits) * Bits;
                s.mask = (s.shift >= KeyBits - Bits) ? KeyT(0) : (~KeyT(0) << (s.shift + Bits));
                s.prefix = anchor & s.mask;
                s.remaining = K;
                s.selected_count = -1;
            }
        }
    } else {
        const unsigned diff_w = __reduce_or_sync(0xffffffffu, difference);
        __syncthreads();
        if ((tid & 31) == 0) s.temp.differences[tid >> 5] = diff_w;
        __syncthreads();
        if (tid < 32) {
            const unsigned d_all = __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[tid] : 0u);
            if (tid == 0) {
                const int top_bit = d_all ? (31 - __clz(d_all)) : 0;
                s.shift = (top_bit / Bits) * Bits;
                s.mask = (s.shift >= KeyBits - Bits) ? KeyT(0) : (~KeyT(0) << (s.shift + Bits));
                s.prefix = anchor & s.mask;
                s.remaining = K;
                s.selected_count = -1;
            }
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= Bits) {
        for (int i = tid; i < Copies * Bins; i += PT) (&s.temp.histogram[0][0])[i] = 0;
        __syncthreads();
        const KeyT mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const KeyT key = keys[j];
            if (key && (key & mask) == prefix) {
                atomicAdd(&s.temp.histogram[(tid >> 5) % Copies][static_cast<unsigned>((key >> shift) & (Bins - 1))],
                          1);
            }
        }
        __syncthreads();
        int histogram = 0;
#pragma unroll
        for (int c = 0; c < Copies; ++c) histogram += s.temp.histogram[c][tid];
        __syncthreads();
        int total;
        const int below = block_excl_scan_256(histogram, s.scan, total);
        const int above = total - below - histogram;
        const int remaining = s.remaining;
        __syncthreads();
        if (above < remaining && above + histogram >= remaining) {
            s.prefix |= static_cast<KeyT>(tid) << shift;
            s.mask |= static_cast<KeyT>(Bins - 1) << shift;
            s.remaining = remaining - above;
            s.selected_count = histogram;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const KeyT threshold = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += (keys[j] >= threshold && keys[j] != KeyT(0));
    int total;
    int rank = block_excl_scan_256(kept, s.scan, total);
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] && keys[j] >= threshold) store(rank++, keys[j]);
}

template <typename KeyT, int Items, class Store>
__device__ void select_topk_fast_t(KeyT (&keys)[Items], int count, int K, PartStorageT<KeyT>& s, Store store) {
    static_assert(Items <= 32);
    using AnchorT = typename PartStorageT<KeyT>::AnchorT;
    if (count <= K) {
        select_topk_exact_t<KeyT>(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31;
    unsigned highest = 0u;
#pragma unroll
    for (int j = 0; j < Items; ++j) highest = max(highest, score_of(keys[j]));
    highest = __reduce_max_sync(0xffffffffu, highest);
    if (lane == 0) s.temp.highest[tid >> 5] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = __reduce_max_sync(0xffffffffu, tid < 8 ? s.temp.highest[tid] : 0u);
        if (tid == 0) s.anchor = static_cast<AnchorT>((highest > (4u << 7)) ? (highest - (4u << 7)) : 0u);
    }
    __syncthreads();
    const unsigned base = static_cast<unsigned>(s.anchor);
    auto bin_for = [&](KeyT key) -> unsigned {
        const unsigned sc = score_of(key);
        return min(255u, (max(base, sc) - base) >> 1);
    };
    for (int i = tid; i < 4 * 256; i += PT) s.temp.histogram[i >> 8][i & 255] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid >> 5) & 3][bin_for(keys[j])], 1);
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) n += s.temp.histogram[i][tid];
    __syncthreads();
    int total;
    const int below = block_excl_scan_256(n, s.scan, total);
    const int above = count - below - n;
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const unsigned cutoff = static_cast<unsigned>(s.shift);
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        select_topk_exact_t<KeyT>(keys, count, K, s, store);
        return;
    }
    uint32_t in_m = 0u, eq_m = 0u;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (!keys[j]) continue;
        const unsigned bin = bin_for(keys[j]);
        if (bin > cutoff || (keep == boundary && bin == cutoff)) in_m |= (1u << j);
        else if (bin == cutoff) eq_m |= (1u << j);
    }
    const int packed_rank = block_excl_scan_256((__popc(in_m) << 16) + __popc(eq_m), s.scan, total);
    KeyT* ties = s.temp.ties;
    int i_pos = packed_rank >> 16;
    int t_pos = packed_rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in_m & (1u << j)) store(i_pos++, keys[j]);
        if (eq_m & (1u << j)) ties[t_pos++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const KeyT key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (ties[p] > key);
        if (better < keep) store(K - keep + better, key);
    }
}

template <typename KeyT>
__device__ void emit_poly_cells_t(const KeyT* sel, int nv, int top_blocks, int idx_block, int n_tail,
                                  PartStorageT<KeyT>& s, int32_t* out, int32_t* sel_count_ptr) {
    static_assert(KMAX == 512 && PT == 256 && sizeof(PartStorageT<KeyT>::temp) >= KMAX * sizeof(uint32_t));
    const int tid = threadIdx.x;
    uint32_t* sort_ids = s.temp.sort_ids;
    __syncthreads();
    for (int i = tid; i < KMAX; i += PT) {
        sort_ids[i] = (i < top_blocks) ? static_cast<uint32_t>(key_id(sel[i])) : 0xFFFFFFFFu;
    }
    __syncthreads();
#pragma unroll 1
    for (int k = 2; k <= KMAX; k <<= 1) {
#pragma unroll 1
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int partner = ixj | j;
            const uint32_t a = sort_ids[ixj];
            const uint32_t b = sort_ids[partner];
            const bool dir = ((ixj & k) == 0);
            if ((a > b) == dir) {
                sort_ids[ixj] = b;
                sort_ids[partner] = a;
            }
            __syncthreads();
        }
    }
    if (idx_block == 4 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        int4* out4 = reinterpret_cast<int4*>(out);
        for (int i = tid; i < top_blocks; i += PT) {
            const int base = static_cast<int>(sort_ids[i]) * 4;
            out4[i] = make_int4(base, base + 1, base + 2, base + 3);
        }
    } else {
        for (int i = tid; i < top_blocks; i += PT) {
            const int b = static_cast<int>(sort_ids[i]);
            const int base = i * idx_block;
            for (int k = 0; k < idx_block; ++k) out[base + k] = b * idx_block + k;
        }
    }
    const int head = top_blocks * idx_block;
    for (int k = tid; k < n_tail; k += PT) out[head + k] = nv * idx_block + k;
    if (tid == 0) *sel_count_ptr = head + n_tail;
}
#endif

// SM80+ FP16-acc QSA prompt scorer emitting 4B-aligned bf16x2 (uint16_t) scores.
// Requires score_stride = ((max_blocks + 3) & ~3) so every even b < max_blocks has b+1 < score_stride.
template <bool TWO_SEG, bool POOL_F16>
__global__ void __launch_bounds__(ADA_THREADS, 1)
block_scores_f16acc_bf16out_kernel(const float* __restrict__ idx_q,
                                   const void* __restrict__ idx_pool_void,
                                   const void* __restrict__ pfx_idx_pool_void,
                                   int pfx_blocks,
                                   uint16_t* __restrict__ score_bf16,
                                   int score_stride,
                                   int max_blocks,
                                   int idx_block,
                                   long long pos,
                                   int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (!TWO_SEG) {
        (void) pfx_idx_pool_void;
        (void) pfx_blocks;
    }
    extern __shared__ __align__(16) uint16_t ksm[];
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int q0 = static_cast<int>(blockIdx.x) * ADA_QT;
    if (q0 >= rows) return;
    const int q_end = (q0 + ADA_QT < rows) ? (q0 + ADA_QT) : rows;
    const long long hi_num = pos + static_cast<long long>(q_end);
    const int64_t hi_clamped = hi_num > 0LL ? static_cast<int64_t>(hi_num / static_cast<long long>(idx_block))
                                            : static_cast<int64_t>(0);
    const int64_t hi = (hi_clamped < static_cast<int64_t>(max_blocks))
                           ? hi_clamped
                           : static_cast<int64_t>(max_blocks);
    const int64_t first = static_cast<int64_t>(blockIdx.y) * ADA_NB;
    const int64_t stride = static_cast<int64_t>(gridDim.y) * ADA_NB;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(IDX_DIM));
    const float NEG = sel_neg_inf();
    const uint16_t NEG_BF16 = 0xFF80u;
    const bool odd_h = (gid & 1) != 0;

    int64_t b0 = first;
    if (b0 < hi) {
        uint32_t qa[IDX_DIM / 16][4];
        int64_t nbid[2];
        int qrow[2];
        float inv_scale[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = warp * 16 + gid + half * 8;
            qrow[half] = q0 + (r >> 2);
            const long long pv = pos + static_cast<long long>(qrow[half]) + 1LL;
            const int64_t raw_nb = (qrow[half] < rows && pv > 0LL)
                                       ? static_cast<int64_t>(pv / static_cast<long long>(idx_block))
                                       : static_cast<int64_t>(0);
            nbid[half] = (raw_nb < static_cast<int64_t>(max_blocks)) ? raw_nb : static_cast<int64_t>(max_blocks);
            const float* const qp =
                idx_q + static_cast<size_t>(qrow[half] < rows ? qrow[half] : 0) * IDX_HEADS * IDX_DIM +
                static_cast<size_t>(r & 3) * IDX_DIM;
            float2 vals[IDX_DIM / 16][2];
            float amax = 0.0f;
#pragma unroll
            for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
                for (int col = 0; col < 2; ++col) {
                    float2 v = make_float2(0.f, 0.f);
                    if (qrow[half] < rows) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                    vals[k][col] = v;
                    amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float q_scale = (amax > 1e-30f) ? (0.5f / amax) : 0.0f;
            inv_scale[half] = (amax > 1e-30f) ? (amax * (2.0f * inv_sqrt_d)) : 0.0f;
#pragma unroll
            for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
                for (int col = 0; col < 2; ++col) {
                    qa[k][half + 2 * col] = f16x2_cvt(vals[k][col].x * q_scale, vals[k][col].y * q_scale);
                }
            }
        }

        constexpr int PF_F32 = (ADA_NB * IDX_DIM / 4) / ADA_THREADS;  // 4 float4s/thread
        constexpr int PF_F16 = (ADA_NB * IDX_DIM / 8) / ADA_THREADS;  // 2 uint4s/thread
        float4 pf32[POOL_F16 ? 1 : PF_F32];
        uint4 pf16[POOL_F16 ? PF_F16 : 1];

        const float* const idx_pool_f32 = static_cast<const float*>(idx_pool_void);
        const float* const pfx_pool_f32 = static_cast<const float*>(pfx_idx_pool_void);
        const uint16_t* const idx_pool_f16 = static_cast<const uint16_t*>(idx_pool_void);
        const uint16_t* const pfx_pool_f16 = static_cast<const uint16_t*>(pfx_idx_pool_void);

        auto load = [&](int64_t stage_b0) {
            if constexpr (POOL_F16) {
#pragma unroll
                for (int i = 0; i < PF_F16; ++i) {
                    const int e = i * ADA_THREADS + t;
                    const int row = e >> 4;
                    const int c = (e & 15) << 3;
                    const int64_t idx_b = stage_b0 + row;
                    if (idx_b < hi) {
                        if constexpr (TWO_SEG) {
                            const uint16_t* const rp =
                                (idx_b < static_cast<int64_t>(pfx_blocks))
                                    ? (pfx_pool_f16 + static_cast<size_t>(idx_b) * IDX_DIM)
                                    : (idx_pool_f16 + static_cast<size_t>(idx_b - pfx_blocks) * IDX_DIM);
                            pf16[i] = __ldg(reinterpret_cast<const uint4*>(rp + c));
                        } else {
                            pf16[i] = __ldg(reinterpret_cast<const uint4*>(
                                idx_pool_f16 + static_cast<size_t>(idx_b) * IDX_DIM + c));
                        }
                    } else {
                        pf16[i] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < PF_F32; ++i) {
                    const int e = i * ADA_THREADS + t;
                    const int row = e / (IDX_DIM / 4);
                    const int c = (e % (IDX_DIM / 4)) * 4;
                    const int64_t idx_b = stage_b0 + row;
                    if (idx_b < hi) {
                        if constexpr (TWO_SEG) {
                            const float* const rp =
                                (idx_b < static_cast<int64_t>(pfx_blocks))
                                    ? (pfx_pool_f32 + static_cast<size_t>(idx_b) * IDX_DIM)
                                    : (idx_pool_f32 + static_cast<size_t>(idx_b - pfx_blocks) * IDX_DIM);
                            pf32[i] = __ldg(reinterpret_cast<const float4*>(rp + c));
                        } else {
                            pf32[i] = __ldg(reinterpret_cast<const float4*>(
                                idx_pool_f32 + static_cast<size_t>(idx_b) * IDX_DIM + c));
                        }
                    } else {
                        pf32[i] = make_float4(0.f, 0.f, 0.f, 0.f);
                    }
                }
            }
        };

        auto store = [&](int buf_idx) {
            uint16_t* const dst = ksm + buf_idx * (ADA_NB * IDX_DIM);
            if constexpr (POOL_F16) {
#pragma unroll
                for (int i = 0; i < PF_F16; ++i) {
                    const int e = i * ADA_THREADS + t;
                    const int row = e >> 4;
                    const int c = (e & 15) << 3;
                    *reinterpret_cast<uint4*>(dst + swz_off(row, c)) = pf16[i];
                }
            } else {
#pragma unroll
                for (int i = 0; i < PF_F32; ++i) {
                    const int e = i * ADA_THREADS + t;
                    const int row = e / (IDX_DIM / 4);
                    const int c = (e % (IDX_DIM / 4)) * 4;
                    *reinterpret_cast<uint2*>(dst + swz_off(row, c)) = make_uint2(
                        f16x2_cvt(clamp_f16(pf32[i].x), clamp_f16(pf32[i].y)),
                        f16x2_cvt(clamp_f16(pf32[i].z), clamp_f16(pf32[i].w)));
                }
            }
        };

        load(b0);
        store(0);
        __syncthreads();

        const int ld_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
        const int ld_col_off = ((lane >> 3) & 1) * 8;

        int buf = 0;
        for (; b0 < hi; b0 += stride) {
            const bool more = (b0 + stride < hi);
            if (more) load(b0 + stride);
            const uint16_t* const keys = ksm + buf * (ADA_NB * IDX_DIM);
            uint32_t acc[ADA_NB / 8][2];
#pragma unroll
            for (int n = 0; n < ADA_NB / 8; ++n) acc[n][0] = acc[n][1] = 0u;

#pragma unroll
            for (int k = 0; k < IDX_DIM / 16; ++k) {
                const int kc = k * 16 + ld_col_off;
#pragma unroll
                for (int n = 0; n < ADA_NB / 8; n += 2) {
                    uint32_t b00, b01, b10, b11;
                    ldsm4(b00, b01, b10, b11, keys + swz_off(n * 8 + ld_row_off, kc));
                    mma_f16_acc_sel(acc[n], qa[k], b00, b01);
                    mma_f16_acc_sel(acc[n + 1], qa[k], b10, b11);
                }
            }

            // Branch-free BF16x2 epilogue: score_stride = ((max_blocks + 3) & ~3) guarantees every
            // even b < max_blocks has b+1 < score_stride and 4B alignment, with 0 B spills.
#pragma unroll
            for (int n = 0; n < ADA_NB / 8; ++n) {
                const int64_t b = b0 + static_cast<int64_t>(n) * 8 + static_cast<int64_t>(lid) * 2 + (gid & 1);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t hr = hmax2_zero(acc[n][half]);
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                    const float v0 = f2.x * inv_scale[half];
                    const float v1 = f2.y * inv_scale[half];
                    float s = (odd_h ? v1 : v0) + __shfl_xor_sync(0xffffffffu, odd_h ? v0 : v1, 4);
                    s += __shfl_xor_sync(0xffffffffu, s, 8);
                    const float sval = (b < nbid[half]) ? s : NEG;
                    const float s_odd = __shfl_xor_sync(0xffffffffu, sval, 4);
                    if ((gid & 3) == 0 && qrow[half] < rows && b < static_cast<int64_t>(max_blocks)) {
                        *reinterpret_cast<uint32_t*>(
                            score_bf16 + static_cast<size_t>(qrow[half]) * static_cast<size_t>(score_stride) +
                            static_cast<size_t>(b)) = bf16x2_cvt(sval, s_odd);
                    }
                }
            }

            if (more) {
                store(1 - buf);
                __syncthreads();
                buf = 1 - buf;
            }
        }
    }

    // Post-loop masked tail [b0, max_blocks) -> -INF (exact contract with block_scores_f16acc_ada_kernel).
    for (; b0 < static_cast<int64_t>(max_blocks); b0 += stride) {
        const int64_t rem = static_cast<int64_t>(max_blocks) - b0;
        const int nb_here =
            static_cast<int>(rem < static_cast<int64_t>(ADA_NB) ? rem : static_cast<int64_t>(ADA_NB));
        const int q_cnt = q_end - q0;
        for (int e = t; e < q_cnt * nb_here; e += ADA_THREADS) {
            const int qr = e / nb_here;
            const int bc = e - qr * nb_here;
            score_bf16[static_cast<size_t>(q0 + qr) * static_cast<size_t>(score_stride) +
                       static_cast<size_t>(b0 + bc)] = NEG_BF16;
        }
    }
#else
    (void) idx_q;
    (void) idx_pool_void;
    (void) pfx_idx_pool_void;
    (void) pfx_blocks;
    (void) score_bf16;
    (void) score_stride;
    (void) max_blocks;
    (void) idx_block;
    (void) pos;
    (void) rows;
    __trap();
#endif
}

__global__ void __launch_bounds__(PT)
q4_topk_part_bf16_u32_kernel(const uint16_t* __restrict__ score_bf16, int score_stride,
                             int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                             int top_blocks, int idx_block, long long pos,
                             int parts, uint32_t* __restrict__ cand) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ PartSelectionT<uint32_t> m;
    const int qi = static_cast<int>(blockIdx.x / static_cast<unsigned>(parts));
    const int part = static_cast<int>(blockIdx.x % static_cast<unsigned>(parts));
    const long long p = pos + qi;
    const int n_kv = static_cast<int>(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    const int tid = threadIdx.x;

    if (nv <= top_blocks) {
        if (part == 0) {
            int32_t* out = sel_ids + static_cast<size_t>(qi) * sel_cap;
            if (tid == 0) sel_count[qi] = n_kv;
            for (int j = tid; j < n_kv; j += PT) out[j] = j;
        }
        return;
    }
    const int first = part * PART;
    if (first >= nv) return;
    const int count = min(PART, nv - first);
    const uint16_t* sc = score_bf16 + static_cast<size_t>(qi) * score_stride + first;
    uint32_t keys[PITEMS];

    if (count == PART && ((reinterpret_cast<uintptr_t>(sc) & 7u) == 0u)) {
        const uint2* sc4 = reinterpret_cast<const uint2*>(sc);
#pragma unroll
        for (int g = 0; g < PITEMS / 4; ++g) {
            const int v_idx = g * PT + tid;
            const uint2 v = __ldg(sc4 + v_idx);
            const int b0 = first + v_idx * 4;
            keys[g * 4 + 0] = block_key_bf16_u32(v.x & 0xFFFFu, b0 + 0);
            keys[g * 4 + 1] = block_key_bf16_u32(v.x >> 16, b0 + 1);
            keys[g * 4 + 2] = block_key_bf16_u32(v.y & 0xFFFFu, b0 + 2);
            keys[g * 4 + 3] = block_key_bf16_u32(v.y >> 16, b0 + 3);
        }
    } else if ((reinterpret_cast<uintptr_t>(sc) & 7u) == 0u) {
        const uint2* sc4 = reinterpret_cast<const uint2*>(sc);
#pragma unroll
        for (int g = 0; g < PITEMS / 4; ++g) {
            const int v_idx = g * PT + tid;
            const int i0 = v_idx * 4;
            if (i0 + 3 < count) {
                const uint2 v = __ldg(sc4 + v_idx);
                const int b0 = first + i0;
                keys[g * 4 + 0] = block_key_bf16_u32(v.x & 0xFFFFu, b0 + 0);
                keys[g * 4 + 1] = block_key_bf16_u32(v.x >> 16, b0 + 1);
                keys[g * 4 + 2] = block_key_bf16_u32(v.y & 0xFFFFu, b0 + 2);
                keys[g * 4 + 3] = block_key_bf16_u32(v.y >> 16, b0 + 3);
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = i0 + k;
                    keys[g * 4 + k] = (i < count) ? block_key_bf16_u32(__ldg(sc + i), first + i) : 0u;
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < PITEMS; ++j) {
            const int i = j * PT + tid;
            keys[j] = (i < count) ? block_key_bf16_u32(__ldg(sc + i), first + i) : 0u;
        }
    }

    if (nv <= PART) {
        select_topk_fast_t<uint32_t>(keys, count, top_blocks, m.s, [&](int r, uint32_t k) { m.sel[r] = k; });
        emit_poly_cells_t<uint32_t>(m.sel, nv, top_blocks, idx_block, n_tail, m.s,
                                    sel_ids + static_cast<size_t>(qi) * sel_cap, sel_count + qi);
    } else {
        uint32_t* dst = cand + (static_cast<size_t>(qi) * parts + part) * KMAX;
        select_topk_fast_t<uint32_t>(keys, count, top_blocks, m.s, [&](int r, uint32_t k) { dst[r] = k; });
    }
#else
    (void) score_bf16;
    (void) score_stride;
    (void) sel_ids;
    (void) sel_cap;
    (void) sel_count;
    (void) top_blocks;
    (void) idx_block;
    (void) pos;
    (void) parts;
    (void) cand;
    __trap();
#endif
}

template <int Items, bool Last>
__global__ void __launch_bounds__(PT)
q4_topk_part_merge_u32_kernel(int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                              int top_blocks, int idx_block, long long pos,
                              int parts, int stride, int groups, uint32_t* __restrict__ cand) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ PartSelectionT<uint32_t> m;
    const int qi = static_cast<int>(blockIdx.x / static_cast<unsigned>(groups));
    const int group = static_cast<int>(blockIdx.x % static_cast<unsigned>(groups));
    const long long p = pos + qi;
    const int n_kv = static_cast<int>(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    if (nv <= top_blocks || nv <= PART) return;

    const int64_t span = static_cast<int64_t>(stride) * PART;
    const int qlists = static_cast<int>((nv + span - 1) / span);
    const int lists = min(FAN, qlists - group * FAN);
    if (lists < (Last ? 1 : 2)) return;

    const int last_n = (group * FAN + lists == qlists)
                           ? static_cast<int>(min(static_cast<int64_t>(top_blocks),
                                                  static_cast<int64_t>(nv) - static_cast<int64_t>(qlists - 1) * span))
                           : top_blocks;
    const int count = (lists - 1) * top_blocks + last_n;
    uint32_t* src = cand + (static_cast<size_t>(qi) * parts + static_cast<size_t>(group) * FAN * stride) * KMAX;
    const int tid = threadIdx.x;
    uint32_t keys[Items];

    if (top_blocks == KMAX) {
        // Vectorized uint2 loads: 1 LDG.E.64 per list (256 threads x 2 u32 = 512 = KMAX).
#pragma unroll
        for (int g = 0; g < Items / 2; ++g) {
            if (g < lists - 1) {
                const uint2 v = __ldg(reinterpret_cast<const uint2*>(src + static_cast<size_t>(g) * stride * KMAX) + tid);
                keys[g * 2 + 0] = v.x;
                keys[g * 2 + 1] = v.y;
            } else if (g == lists - 1) {
                const int r0 = tid * 2;
                if (r0 + 1 < last_n) {
                    const uint2 v = __ldg(reinterpret_cast<const uint2*>(src + static_cast<size_t>(g) * stride * KMAX) + tid);
                    keys[g * 2 + 0] = v.x;
                    keys[g * 2 + 1] = v.y;
                } else {
                    const uint32_t* row = src + static_cast<size_t>(g) * stride * KMAX;
                    keys[g * 2 + 0] = (r0 < last_n) ? __ldg(row + r0) : 0u;
                    keys[g * 2 + 1] = (r0 + 1 < last_n) ? __ldg(row + r0 + 1) : 0u;
                }
            } else {
                keys[g * 2 + 0] = 0u;
                keys[g * 2 + 1] = 0u;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int i = j * PT + tid;
            const int p_i = i / top_blocks;
            const int r_i = i - p_i * top_blocks;
            keys[j] = (i < count) ? src[static_cast<size_t>(p_i) * stride * KMAX + r_i] : 0u;
        }
    }

    if constexpr (Last) {
        select_topk_fast_t<uint32_t>(keys, count, top_blocks, m.s, [&](int r, uint32_t k) { m.sel[r] = k; });
        emit_poly_cells_t<uint32_t>(m.sel, nv, top_blocks, idx_block, n_tail, m.s,
                                    sel_ids + static_cast<size_t>(qi) * sel_cap, sel_count + qi);
    } else {
        select_topk_fast_t<uint32_t>(keys, count, top_blocks, m.s, [&](int r, uint32_t k) { src[r] = k; });
    }
#else
    (void) sel_ids;
    (void) sel_cap;
    (void) sel_count;
    (void) top_blocks;
    (void) idx_block;
    (void) pos;
    (void) parts;
    (void) stride;
    (void) groups;
    (void) cand;
    __trap();
#endif
}

__global__ void __launch_bounds__(PT)
q4_topk_part_bf16_u64_kernel(const uint16_t* __restrict__ score_bf16, int score_stride,
                             int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                             int top_blocks, int idx_block, long long pos,
                             int parts, uint64_t* __restrict__ cand) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ PartSelectionT<uint64_t> m;
    const int qi = static_cast<int>(blockIdx.x / static_cast<unsigned>(parts));
    const int part = static_cast<int>(blockIdx.x % static_cast<unsigned>(parts));
    const long long p = pos + qi;
    const int n_kv = static_cast<int>(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    const int tid = threadIdx.x;

    if (nv <= top_blocks) {
        if (part == 0) {
            int32_t* out = sel_ids + static_cast<size_t>(qi) * sel_cap;
            if (tid == 0) sel_count[qi] = n_kv;
            for (int j = tid; j < n_kv; j += PT) out[j] = j;
        }
        return;
    }
    const int first = part * PART;
    if (first >= nv) return;
    const int count = min(PART, nv - first);
    const uint16_t* sc = score_bf16 + static_cast<size_t>(qi) * score_stride + first;
    uint64_t keys[PITEMS];

    if (count == PART && ((reinterpret_cast<uintptr_t>(sc) & 7u) == 0u)) {
        const uint2* sc4 = reinterpret_cast<const uint2*>(sc);
#pragma unroll
        for (int g = 0; g < PITEMS / 4; ++g) {
            const int v_idx = g * PT + tid;
            const uint2 v = __ldg(sc4 + v_idx);
            const int b0 = first + v_idx * 4;
            keys[g * 4 + 0] = block_key_bf16_u64(v.x & 0xFFFFu, b0 + 0);
            keys[g * 4 + 1] = block_key_bf16_u64(v.x >> 16, b0 + 1);
            keys[g * 4 + 2] = block_key_bf16_u64(v.y & 0xFFFFu, b0 + 2);
            keys[g * 4 + 3] = block_key_bf16_u64(v.y >> 16, b0 + 3);
        }
    } else if ((reinterpret_cast<uintptr_t>(sc) & 7u) == 0u) {
        const uint2* sc4 = reinterpret_cast<const uint2*>(sc);
#pragma unroll
        for (int g = 0; g < PITEMS / 4; ++g) {
            const int v_idx = g * PT + tid;
            const int i0 = v_idx * 4;
            if (i0 + 3 < count) {
                const uint2 v = __ldg(sc4 + v_idx);
                const int b0 = first + i0;
                keys[g * 4 + 0] = block_key_bf16_u64(v.x & 0xFFFFu, b0 + 0);
                keys[g * 4 + 1] = block_key_bf16_u64(v.x >> 16, b0 + 1);
                keys[g * 4 + 2] = block_key_bf16_u64(v.y & 0xFFFFu, b0 + 2);
                keys[g * 4 + 3] = block_key_bf16_u64(v.y >> 16, b0 + 3);
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = i0 + k;
                    keys[g * 4 + k] = (i < count) ? block_key_bf16_u64(__ldg(sc + i), first + i) : 0ull;
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < PITEMS; ++j) {
            const int i = j * PT + tid;
            keys[j] = (i < count) ? block_key_bf16_u64(__ldg(sc + i), first + i) : 0ull;
        }
    }

    if (nv <= PART) {
        select_topk_fast_t<uint64_t>(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        emit_poly_cells_t<uint64_t>(m.sel, nv, top_blocks, idx_block, n_tail, m.s,
                                    sel_ids + static_cast<size_t>(qi) * sel_cap, sel_count + qi);
    } else {
        uint64_t* dst = cand + (static_cast<size_t>(qi) * parts + part) * KMAX;
        select_topk_fast_t<uint64_t>(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { dst[r] = k; });
    }
#else
    (void) score_bf16;
    (void) score_stride;
    (void) sel_ids;
    (void) sel_cap;
    (void) sel_count;
    (void) top_blocks;
    (void) idx_block;
    (void) pos;
    (void) parts;
    (void) cand;
    __trap();
#endif
}

template <int Items, bool Last>
__global__ void __launch_bounds__(PT)
q4_topk_part_merge_u64_kernel(int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                              int top_blocks, int idx_block, long long pos,
                              int parts, int stride, int groups, uint64_t* __restrict__ cand) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ PartSelectionT<uint64_t> m;
    const int qi = static_cast<int>(blockIdx.x / static_cast<unsigned>(groups));
    const int group = static_cast<int>(blockIdx.x % static_cast<unsigned>(groups));
    const long long p = pos + qi;
    const int n_kv = static_cast<int>(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    if (nv <= top_blocks || nv <= PART) return;

    const int64_t span = static_cast<int64_t>(stride) * PART;
    const int qlists = static_cast<int>((nv + span - 1) / span);
    const int lists = min(FAN_U64, qlists - group * FAN_U64);
    if (lists < (Last ? 1 : 2)) return;

    const int last_n = (group * FAN_U64 + lists == qlists)
                           ? static_cast<int>(min(static_cast<int64_t>(top_blocks),
                                                  static_cast<int64_t>(nv) - static_cast<int64_t>(qlists - 1) * span))
                           : top_blocks;
    const int count = (lists - 1) * top_blocks + last_n;
    uint64_t* src = cand + (static_cast<size_t>(qi) * parts + static_cast<size_t>(group) * FAN_U64 * stride) * KMAX;
    const int tid = threadIdx.x;
    uint64_t keys[Items];

    if (top_blocks == KMAX) {
        // Vectorized ulonglong2 loads: 1 LDG.E.128 per list (256 threads x 2 u64 = 512 = KMAX).
#pragma unroll
        for (int g = 0; g < Items / 2; ++g) {
            if (g < lists - 1) {
                const ulonglong2 v = __ldg(
                    reinterpret_cast<const ulonglong2*>(src + static_cast<size_t>(g) * stride * KMAX) + tid);
                keys[g * 2 + 0] = static_cast<uint64_t>(v.x);
                keys[g * 2 + 1] = static_cast<uint64_t>(v.y);
            } else if (g == lists - 1) {
                const int r0 = tid * 2;
                if (r0 + 1 < last_n) {
                    const ulonglong2 v = __ldg(
                        reinterpret_cast<const ulonglong2*>(src + static_cast<size_t>(g) * stride * KMAX) + tid);
                    keys[g * 2 + 0] = static_cast<uint64_t>(v.x);
                    keys[g * 2 + 1] = static_cast<uint64_t>(v.y);
                } else {
                    const unsigned long long* row =
                        reinterpret_cast<const unsigned long long*>(src + static_cast<size_t>(g) * stride * KMAX);
                    keys[g * 2 + 0] = (r0 < last_n) ? static_cast<uint64_t>(__ldg(row + r0)) : 0ull;
                    keys[g * 2 + 1] = (r0 + 1 < last_n) ? static_cast<uint64_t>(__ldg(row + r0 + 1)) : 0ull;
                }
            } else {
                keys[g * 2 + 0] = 0ull;
                keys[g * 2 + 1] = 0ull;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int i = j * PT + tid;
            const int p_i = i / top_blocks;
            const int r_i = i - p_i * top_blocks;
            keys[j] = (i < count) ? src[static_cast<size_t>(p_i) * stride * KMAX + r_i] : 0ull;
        }
    }

    if constexpr (Last) {
        select_topk_fast_t<uint64_t>(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        emit_poly_cells_t<uint64_t>(m.sel, nv, top_blocks, idx_block, n_tail, m.s,
                                    sel_ids + static_cast<size_t>(qi) * sel_cap, sel_count + qi);
    } else {
        select_topk_fast_t<uint64_t>(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
        const int qi_out = static_cast<int>(blockIdx.x / static_cast<unsigned>(groups));
        const int grp_out = static_cast<int>(blockIdx.x % static_cast<unsigned>(groups));
        uint64_t* dst =
            cand + (static_cast<size_t>(qi_out) * parts + static_cast<size_t>(grp_out) * FAN_U64 * stride) * KMAX;
        if (top_blocks == KMAX) {
            reinterpret_cast<ulonglong2*>(dst)[tid] = make_ulonglong2(
                static_cast<unsigned long long>(m.sel[tid * 2 + 0]),
                static_cast<unsigned long long>(m.sel[tid * 2 + 1]));
        } else {
            for (int i = tid; i < top_blocks; i += PT) dst[i] = m.sel[i];
        }
    }
#else
    (void) sel_ids;
    (void) sel_cap;
    (void) sel_count;
    (void) top_blocks;
    (void) idx_block;
    (void) pos;
    (void) parts;
    (void) stride;
    (void) groups;
    (void) cand;
    __trap();
#endif
}

bool is_capture_error(cudaError_t e) noexcept {
    return e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureInvalidated ||
           e == cudaErrorStreamCaptureImplicit || e == cudaErrorStreamCaptureIsolation;
}

template <class KernelFn>
bool check_sm80_kernel_attrs(KernelFn fn, bool& capture_err) noexcept {
    cudaFuncAttributes fa{};
    const cudaError_t e = cudaFuncGetAttributes(&fa, fn);
    if (is_capture_error(e)) {
        cudaGetLastError();
        capture_err = true;
        return false;
    }
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return fa.ptxVersion >= 80 && fa.binaryVersion >= 80;
}

bool bf16_topk_device_ready(cudaStream_t st, int& dev_out, int& sms_out) noexcept {
    // Never clobber a pre-existing sticky CUDA error.
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    dev_out = dev;
    static std::atomic<int> state[64];  // 0 = unknown, 1 = ready, -1 = unsupported
    static std::atomic<int> sm_count[64];
    int cur = state[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        static std::mutex init_mu;
        std::lock_guard<std::mutex> lk(init_mu);
        cur = state[dev].load(std::memory_order_acquire);
        if (cur == 0) {
            if (cudaPeekAtLastError() != cudaSuccess) return false;
            // Never query driver attributes during stream capture: fail closed without poisoning state[dev].
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
                (void) cudaGetLastError();
                return false;
            }
            int maj = 0;
            int sms = 0;
            const cudaError_t e_maj = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            if (is_capture_error(e_maj)) {
                (void) cudaGetLastError();
                return false;
            }
            bool ok = (e_maj == cudaSuccess) && maj >= 8;
            bool cap_err = false;
            if (ok) ok = check_sm80_kernel_attrs(block_scores_f16acc_bf16out_kernel<false, false>, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(block_scores_f16acc_bf16out_kernel<true, false>, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(block_scores_f16acc_bf16out_kernel<false, true>, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(block_scores_f16acc_bf16out_kernel<true, true>, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(q4_topk_part_bf16_u32_kernel, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(q4_topk_part_merge_u32_kernel<kItemsFew, true>, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(q4_topk_part_merge_u32_kernel<kItemsFan, true>, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(q4_topk_part_merge_u32_kernel<kItemsFan, false>, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(q4_topk_part_bf16_u64_kernel, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(q4_topk_part_merge_u64_kernel<kItemsFanU64, true>, cap_err);
            if (ok) ok = check_sm80_kernel_attrs(q4_topk_part_merge_u64_kernel<kItemsFanU64, false>, cap_err);
            if (cap_err) return false;
            if (ok) {
                const cudaError_t e_sms = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
                if (is_capture_error(e_sms)) {
                    (void) cudaGetLastError();
                    return false;
                }
                if (e_sms != cudaSuccess || sms <= 0) {
                    (void) cudaGetLastError();
                    sms = 64;
                }
                sm_count[dev].store(sms, std::memory_order_relaxed);
            }
            (void) cudaGetLastError();
            cur = ok ? 1 : -1;
            state[dev].store(cur, std::memory_order_release);
        }
    }
    if (cur <= 0) return false;
    sms_out = sm_count[dev].load(std::memory_order_relaxed);
    return sms_out > 0;
}

bool validate_pool_ptrs(const void* idx_pool, const void* pfx_pool, int pfx_blocks, int conv_blocks,
                        const void*& norm_pfx, int& norm_pfx_blocks) noexcept {
    if (conv_blocks < 0 || pfx_blocks < 0) return false;
    if (pfx_blocks > 0 && !pfx_pool) return false;
    const bool two_seg = (pfx_pool != nullptr && pfx_blocks > 0);
    if (two_seg && (reinterpret_cast<uintptr_t>(pfx_pool) & 15u) != 0u) return false;
    if (conv_blocks > 0 && !idx_pool && (!two_seg || conv_blocks > pfx_blocks)) return false;
    if (idx_pool && (reinterpret_cast<uintptr_t>(idx_pool) & 15u) != 0u) return false;
    norm_pfx = two_seg ? pfx_pool : nullptr;
    norm_pfx_blocks = two_seg ? pfx_blocks : 0;
    return true;
}

// 1-wave exact-fit stripes chooser for 1-CTA/SM (512-thread) scorer kernels.
int pick_stripes_w1_fit(int tiles, int stages, int sms) noexcept {
    const int s_lo = std::max(1, sms / tiles);
    const int s_hi = s_lo + 1;
    const int w_lo = (s_lo * tiles + sms - 1) / sms;
    const int w_hi = (s_hi * tiles + sms - 1) / sms;
    const int64_t lhs = static_cast<int64_t>(s_hi) * static_cast<int64_t>(tiles) * static_cast<int64_t>(w_lo);
    const int64_t rhs = static_cast<int64_t>(s_lo) * static_cast<int64_t>(tiles) * static_cast<int64_t>(w_hi);
    int stripes = (lhs > rhs) ? s_hi : s_lo;
    const int max_s = std::max(1, stages / 8);
    if (stripes > max_s) stripes = max_s;
    if (stripes < 1) stripes = 1;
    return stripes;
}

}  // namespace

bool q4_qsa_score_bf16_topk_enabled() noexcept {
    const int ov = g_bf16_topk_override.load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov > 0) return true;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return STRATA_CUDA_TIER_BOOL("cuda_qsa_score_bf16");
}

bool q4_qsa_score_bf16_topk_ready(void* stream) noexcept {
    if (!q4_qsa_score_bf16_topk_enabled()) return false;
    int dev = -1;
    int sms = 0;
    return bf16_topk_device_ready(cs(stream), dev, sms);
}

void q4_qsa_score_bf16_topk_set_override(int mode) noexcept {
    g_bf16_topk_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_release);
}

void q4_qsa_score_bf16_topk_preload(void* stream) noexcept {
    int dev = -1;
    int sms = 0;
    (void) bf16_topk_device_ready(cs(stream), dev, sms);
}

bool q4_qsa_score_bf16_topk_run(const float* idx_q, const void* idx_pool,
                                const void* pfx_pool, int pfx_blocks,
                                void* scratch_buf, size_t scratch_bytes, size_t l2_score_cap_bytes,
                                int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                                int max_blocks, int top_blocks, int idx_heads, int idx_dim, int idx_block,
                                int64_t pos, int rows, void* stream, bool pool_f16) noexcept {
    if (!q4_qsa_score_bf16_topk_enabled()) return false;
    // Never clobber a pre-existing sticky CUDA error or launch on a failed stream.
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    if (rows <= 0 || max_blocks <= 0 || max_blocks > kQsaScoreBf16TopkMaxBlocks) return false;
    if (top_blocks != kQsaScoreBf16TopkBlocks || idx_heads != IDX_HEADS || idx_dim != IDX_DIM || idx_block <= 0) {
        return false;
    }
    if (pos < 0 || pos > static_cast<int64_t>(INT32_MAX) - static_cast<int64_t>(rows) - 1) return false;
    if (!idx_q || !sel_ids || !sel_count || !scratch_buf || scratch_bytes == 0u) return false;
    if ((reinterpret_cast<uintptr_t>(idx_q) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(scratch_buf) & 15u) != 0u) return false;
    const int64_t min_sel_cap =
        static_cast<int64_t>(top_blocks) * static_cast<int64_t>(idx_block) + static_cast<int64_t>(idx_block - 1);
    if (static_cast<int64_t>(sel_cap) < min_sel_cap) return false;

    const int64_t hi_num = pos + static_cast<int64_t>(rows);
    const int64_t hi_nv = hi_num > 0 ? (hi_num / static_cast<int64_t>(idx_block)) : int64_t(0);
    if (hi_nv > static_cast<int64_t>(max_blocks)) return false;
    const int conv_blocks = static_cast<int>(hi_nv);

    const void* norm_pfx = nullptr;
    int norm_pfx_blocks = 0;
    if (!validate_pool_ptrs(idx_pool, pfx_pool, pfx_blocks, conv_blocks, norm_pfx, norm_pfx_blocks)) return false;

    const QsaScoreBf16ChunkPlan plan =
        plan_q4_qsa_score_bf16_chunk(rows, max_blocks, scratch_bytes, l2_score_cap_bytes);
    if (!plan.valid) return false;

    const cudaStream_t st = cs(stream);
    int dev = -1;
    int sms = 0;
    if (!bf16_topk_device_ready(st, dev, sms)) return false;

    uint16_t* const score_bf16 = static_cast<uint16_t*>(scratch_buf);
    void* const cand_raw =
        (plan.parts > 1) ? static_cast<void*>(static_cast<uint8_t*>(scratch_buf) + plan.cand_offset) : nullptr;
    uint32_t* const cand_u32 = (!plan.use_u64_keys) ? static_cast<uint32_t*>(cand_raw) : nullptr;
    uint64_t* const cand_u64 = plan.use_u64_keys ? static_cast<uint64_t*>(cand_raw) : nullptr;
    const bool two_seg = (norm_pfx != nullptr);
    const int stages = (max_blocks + ADA_NB - 1) / ADA_NB;

    for (int off = 0; off < rows;) {
        const int cm = std::min(plan.chunk_rows, rows - off);
        const int64_t cpos = pos + static_cast<int64_t>(off);
        const int64_t c_nv_max = (cpos + static_cast<int64_t>(cm)) / static_cast<int64_t>(idx_block);
        const int c_parts = std::max(1, static_cast<int>((c_nv_max + PART - 1) / PART));

        const float* const q_ptr = idx_q + static_cast<size_t>(off) * IDX_HEADS * IDX_DIM;
        int32_t* const ids_ptr = sel_ids + static_cast<size_t>(off) * static_cast<size_t>(sel_cap);
        int32_t* const cnt_ptr = sel_count + off;

        if (c_nv_max > static_cast<int64_t>(top_blocks)) {
            const int tiles = (cm + ADA_QT - 1) / ADA_QT;
            const int stripes = pick_stripes_w1_fit(tiles, stages, sms);
            // Tile-first grid: concurrent query tiles share each key stripe in L2 (0-ULP identical).
            const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(stripes));
            if (pool_f16) {
                if (two_seg) {
                    block_scores_f16acc_bf16out_kernel<true, true><<<grid, ADA_THREADS, ADA_SMEM, st>>>(
                        q_ptr, idx_pool, norm_pfx, norm_pfx_blocks, score_bf16, plan.score_stride,
                        max_blocks, idx_block, static_cast<long long>(cpos), cm);
                } else {
                    block_scores_f16acc_bf16out_kernel<false, true><<<grid, ADA_THREADS, ADA_SMEM, st>>>(
                        q_ptr, idx_pool, nullptr, 0, score_bf16, plan.score_stride,
                        max_blocks, idx_block, static_cast<long long>(cpos), cm);
                }
            } else {
                if (two_seg) {
                    block_scores_f16acc_bf16out_kernel<true, false><<<grid, ADA_THREADS, ADA_SMEM, st>>>(
                        q_ptr, idx_pool, norm_pfx, norm_pfx_blocks, score_bf16, plan.score_stride,
                        max_blocks, idx_block, static_cast<long long>(cpos), cm);
                } else {
                    block_scores_f16acc_bf16out_kernel<false, false><<<grid, ADA_THREADS, ADA_SMEM, st>>>(
                        q_ptr, idx_pool, nullptr, 0, score_bf16, plan.score_stride,
                        max_blocks, idx_block, static_cast<long long>(cpos), cm);
                }
            }
            // Stop immediately on launch error without clearing CUDA runtime error or falling back to FP32.
            if (cudaPeekAtLastError() != cudaSuccess) return true;
        }

        if (!plan.use_u64_keys) {
            q4_topk_part_bf16_u32_kernel<<<static_cast<unsigned>(cm * c_parts), PT, 0, st>>>(
                score_bf16, plan.score_stride, ids_ptr, sel_cap, cnt_ptr, top_blocks, idx_block,
                static_cast<long long>(cpos), c_parts, cand_u32);
            if (cudaPeekAtLastError() != cudaSuccess) return true;

            if (c_parts > 1) {
                int stride = 1;
                for (; c_parts > stride * FAN; stride *= FAN) {
                    const int groups = (c_parts + stride * FAN - 1) / (stride * FAN);
                    q4_topk_part_merge_u32_kernel<kItemsFan, false>
                        <<<static_cast<unsigned>(cm * groups), PT, 0, st>>>(
                            nullptr, sel_cap, nullptr, top_blocks, idx_block, static_cast<long long>(cpos),
                            c_parts, stride, groups, cand_u32);
                    if (cudaPeekAtLastError() != cudaSuccess) return true;
                }
                if ((c_parts + stride - 1) / stride <= 7) {
                    q4_topk_part_merge_u32_kernel<kItemsFew, true><<<static_cast<unsigned>(cm), PT, 0, st>>>(
                        ids_ptr, sel_cap, cnt_ptr, top_blocks, idx_block, static_cast<long long>(cpos),
                        c_parts, stride, 1, cand_u32);
                } else {
                    q4_topk_part_merge_u32_kernel<kItemsFan, true><<<static_cast<unsigned>(cm), PT, 0, st>>>(
                        ids_ptr, sel_cap, cnt_ptr, top_blocks, idx_block, static_cast<long long>(cpos),
                        c_parts, stride, 1, cand_u32);
                }
                if (cudaPeekAtLastError() != cudaSuccess) return true;
            }
        } else {
            q4_topk_part_bf16_u64_kernel<<<static_cast<unsigned>(cm * c_parts), PT, 0, st>>>(
                score_bf16, plan.score_stride, ids_ptr, sel_cap, cnt_ptr, top_blocks, idx_block,
                static_cast<long long>(cpos), c_parts, cand_u64);
            if (cudaPeekAtLastError() != cudaSuccess) return true;

            if (c_parts > 1) {
                int stride = 1;
                for (; c_parts > stride * FAN_U64; stride *= FAN_U64) {
                    const int groups = (c_parts + stride * FAN_U64 - 1) / (stride * FAN_U64);
                    q4_topk_part_merge_u64_kernel<kItemsFanU64, false>
                        <<<static_cast<unsigned>(cm * groups), PT, 0, st>>>(
                            nullptr, sel_cap, nullptr, top_blocks, idx_block, static_cast<long long>(cpos),
                            c_parts, stride, groups, cand_u64);
                    if (cudaPeekAtLastError() != cudaSuccess) return true;
                }
                q4_topk_part_merge_u64_kernel<kItemsFanU64, true><<<static_cast<unsigned>(cm), PT, 0, st>>>(
                    ids_ptr, sel_cap, cnt_ptr, top_blocks, idx_block, static_cast<long long>(cpos),
                    c_parts, stride, 1, cand_u64);
                if (cudaPeekAtLastError() != cudaSuccess) return true;
            }
        }
        off += cm;
    }
    return true;
}

}  // namespace strata::poly

#endif
