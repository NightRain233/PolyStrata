// src/poly/gpu_topk.cu - Opt-in CUDA 2-stage exact pigeonhole top-64 logits selection kernel
// (STRATA_POLY_GPU_TOPK=1, default OFF).
//
// Stage 1 partitions [0, n_vocab) into 32 contiguous 128B-aligned slices per row (256 threads/block):
//   - Pass 1 computes per-thread finite maximum and flags NaN / +Inf (kTopKNonFinite; -INFINITY is legal).
//   - A 256-element descending bitonic sort over per-thread maxima yields threshold tau = s_max[63].
//     By the pigeonhole principle, >= 64 distinct threads own >= 1 finite element >= tau, so no finite
//     element < tau can belong to the top-64. (If tau == -INFINITY, all finite elements are collected.)
//   - Pass 2 collects finite elements >= tau into a 512-entry SMEM buffer (overflow sets kTopKOverflow),
//     bitonic-sorts 512 pairs by exact (val desc, id asc), and writes the slice's top-64 to scratch.
// Stage 2 merges the 32 partial TopKRow structs (<= 2,048 entries) per row using the same register-cached
// pigeonhole filter + 512-entry exact bitonic sort to emit the exact global top-64 into `out[row]`.
#include "gpu_topk.hpp"

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
namespace strata::poly {

bool gpu_topk_enabled() noexcept { return false; }
void gpu_topk_set_override(int) noexcept {}
size_t gpu_topk_part_bytes(int) noexcept { return 0; }
bool gpu_topk_rows(const float*, int, int, void*, TopKRow*, void*) { return false; }

namespace qwen4_preload_detail {
void preload_gpu_topk_cubins() noexcept {}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly
#elif !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {
namespace {

constexpr int kTopKCap      = TopKRow::kCap;   // 64
constexpr int kBlocksPerRow = 32;
constexpr int kThreads      = 256;
constexpr int kBufCap       = 512;

struct TopKPair {
    float val;
    int32_t id;
};

__device__ __forceinline__ bool topk_is_finite_bits(uint32_t bits) {
    return (bits & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool topk_is_neg_inf_bits(uint32_t bits) {
    return bits == 0xFF800000u;
}

__device__ __forceinline__ bool topk_better(const TopKPair& a, const TopKPair& b) {
    return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
}

__device__ __forceinline__ void bitonic_sort_256_desc(float* s, int tid) {
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 128) {
                const int lo_mask = j - 1;
                const int i = ((tid & ~lo_mask) << 1) | (tid & lo_mask);
                const int ixj = i | j;
                const bool desc = ((i & k) == 0);
                const float a = s[i];
                const float b = s[ixj];
                if (desc ? (b > a) : (a > b)) {
                    s[i] = b;
                    s[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void bitonic_sort_512_desc(TopKPair* s, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int lo_mask = j - 1;
            const int i = ((tid & ~lo_mask) << 1) | (tid & lo_mask);
            const int ixj = i | j;
            const bool desc = ((i & k) == 0);
            const TopKPair a = s[i];
            const TopKPair b = s[ixj];
            if (desc ? topk_better(b, a) : topk_better(a, b)) {
                s[i] = b;
                s[ixj] = a;
            }
            __syncthreads();
        }
    }
}

__global__ void gpu_topk_stage1_kernel(const float* __restrict__ logits, int n_vocab,
                                       TopKRow* __restrict__ part) {
    const int row = (int) blockIdx.y;
    const int blk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    TopKRow* const part_out = part + (size_t) row * (size_t) kBlocksPerRow + (size_t) blk;

    // 128-byte aligned (32-float) contiguous slice boundaries covering [0, n_vocab) completely.
    const int64_t chunk = (((int64_t) n_vocab + kBlocksPerRow - 1) / kBlocksPerRow + 31) & ~int64_t(31);
    const int64_t s0_64 = (int64_t) blk * chunk;
    const int slice_base = (s0_64 < (int64_t) n_vocab) ? (int) s0_64 : n_vocab;
    const int64_t s1_64 = s0_64 + chunk;
    const int slice_end = (s1_64 < (int64_t) n_vocab) ? (int) s1_64 : n_vocab;

    if (slice_base >= slice_end) {
        if (tid == 0) {
            part_out->count = 0;
            part_out->flags = 0u;
            part_out->total_exp_sum = 0.0f;
            part_out->pad = 0u;
        }
        return;
    }

    const float* const row_logits = logits + (size_t) row * (size_t) n_vocab;

    __shared__ uint32_t s_flags;
    __shared__ unsigned int s_cnt;
    __shared__ float s_max[kThreads];
    __shared__ TopKPair s_buf[kBufCap];

    if (tid == 0) {
        s_flags = 0u;
        s_cnt = 0u;
    }
    __syncthreads();

    // Pass 1: per-thread finite maximum and NaN/+Inf detection.
    bool saw_nonfinite = false;
    float local_max = -INFINITY;
    for (int idx = slice_base + tid; idx < slice_end; idx += kThreads) {
        const float v = row_logits[idx];
        const uint32_t bits = __float_as_uint(v);
        if (topk_is_finite_bits(bits)) {
            if (v > local_max) local_max = v;
        } else if (!topk_is_neg_inf_bits(bits)) {
            saw_nonfinite = true;
        }
    }

    if (saw_nonfinite) atomicOr(&s_flags, kTopKNonFinite);
    __syncthreads();

    if ((s_flags & kTopKNonFinite) != 0u) {
        if (tid == 0) {
            part_out->count = 0;
            part_out->flags = s_flags;
            part_out->total_exp_sum = 0.0f;
            part_out->pad = 0u;
        }
        return;
    }

    s_max[tid] = local_max;
    __syncthreads();
    bitonic_sort_256_desc(s_max, tid);

    const float block_max = s_max[0];
    const float tau = s_max[kTopKCap - 1];
    const bool collect_all_finite = (tau == -INFINITY);

    // Pass 2: collect every finite element >= tau (or all finite if < 64 threads had finite values),
    // and accumulate exact expf(v - block_max) over all finite logits in the slice with 0 extra HBM reads.
    float local_sum = 0.0f;
    for (int idx = slice_base + tid; idx < slice_end; idx += kThreads) {
        const float v = row_logits[idx];
        const uint32_t bits = __float_as_uint(v);
        if (topk_is_finite_bits(bits)) {
            local_sum += expf(v - block_max);
            if (collect_all_finite || v >= tau) {
                const unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (pos < (unsigned int) kBufCap) {
                    s_buf[pos] = {v, idx};
                }
            }
        }
    }
    __syncthreads();

    const unsigned int cnt = s_cnt;
    if (cnt > (unsigned int) kBufCap) {
        if (tid == 0) {
            part_out->count = 0;
            part_out->flags = kTopKOverflow;
            part_out->total_exp_sum = 0.0f;
            part_out->pad = 0u;
        }
        return;
    }
    if (cnt == 0u) {
        if (tid == 0) {
            part_out->count = 0;
            part_out->flags = 0u;
            part_out->total_exp_sum = 0.0f;
            part_out->pad = 0u;
        }
        return;
    }

    // Reduce block exp sum across all 256 threads reusing s_max (no longer read after Pass-2 barrier).
    s_max[tid] = local_sum;
    __syncthreads();
    for (int stride = kThreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_max[tid] += s_max[tid + stride];
        __syncthreads();
    }
    const float block_exp_sum = s_max[0];

    if ((unsigned int) tid >= cnt) s_buf[tid] = {-INFINITY, INT32_MAX};
    if ((unsigned int) (tid + kThreads) >= cnt) s_buf[tid + kThreads] = {-INFINITY, INT32_MAX};
    __syncthreads();

    bitonic_sort_512_desc(s_buf, tid);

    const int out_cnt = (cnt < (unsigned int) kTopKCap) ? (int) cnt : kTopKCap;
    if (tid < kTopKCap) {
        if (tid < out_cnt) {
            part_out->ids[tid] = s_buf[tid].id;
            part_out->vals[tid] = s_buf[tid].val;
        } else {
            part_out->ids[tid] = -1;
            part_out->vals[tid] = -INFINITY;
        }
    }
    if (tid == 0) {
        const bool has_exp = topk_is_finite_bits(__float_as_uint(block_exp_sum)) && (block_exp_sum > 0.0f);
        part_out->count = out_cnt;
        part_out->total_exp_sum = has_exp ? block_exp_sum : 0.0f;
        part_out->flags = has_exp ? kTopKHasExpSum : 0u;
        part_out->pad = 0u;
    }
}

__global__ void gpu_topk_stage2_kernel(const TopKRow* __restrict__ part, TopKRow* __restrict__ out) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    const TopKRow* const row_part = part + (size_t) row * (size_t) kBlocksPerRow;
    TopKRow* const row_out = out + row;

    __shared__ uint32_t s_flags;
    __shared__ uint32_t s_exp_bad;
    __shared__ unsigned int s_cnt;
    __shared__ int32_t s_part_cnt[kBlocksPerRow];
    __shared__ float s_part_sum[kBlocksPerRow];
    __shared__ float s_part_max[kBlocksPerRow];
    __shared__ float s_max[kThreads];
    __shared__ TopKPair s_buf[kBufCap];

    if (tid == 0) {
        s_flags = 0u;
        s_exp_bad = 0u;
        s_cnt = 0u;
    }
    __syncthreads();

    if (tid < kBlocksPerRow) {
        const uint32_t f = row_part[tid].flags;
        const uint32_t err_f = f & (kTopKOverflow | kTopKNonFinite);
        if (err_f != 0u) atomicOr(&s_flags, err_f);
        int32_t c = row_part[tid].count;
        if (c < 0) c = 0;
        if (c > kTopKCap) c = kTopKCap;
        s_part_cnt[tid] = c;
        if (c > 0) {
            const float ps = row_part[tid].total_exp_sum;
            const float pm = row_part[tid].vals[0];
            const bool ok = ((f & kTopKHasExpSum) != 0u) &&
                            topk_is_finite_bits(__float_as_uint(ps)) && (ps > 0.0f) &&
                            topk_is_finite_bits(__float_as_uint(pm));
            s_part_sum[tid] = ok ? ps : 0.0f;
            s_part_max[tid] = ok ? pm : -INFINITY;
            if (!ok) atomicOr(&s_exp_bad, 1u);
        } else {
            s_part_sum[tid] = 0.0f;
            s_part_max[tid] = -INFINITY;
        }
    }
    __syncthreads();

    if ((s_flags & (kTopKOverflow | kTopKNonFinite)) != 0u) {
        if (tid == 0) {
            row_out->count = 0;
            row_out->flags = s_flags;
            row_out->total_exp_sum = 0.0f;
            row_out->pad = 0u;
        }
        return;
    }

    // Pass 1: cache up to 8 partial entries per thread in registers and compute local finite maximum.
    float r_val[8];
    int32_t r_id[8];
    float local_max = -INFINITY;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int slot = tid + u * kThreads;   // 0 .. 2047
        const int b = slot >> 6;               // 0 .. 31
        const int j = slot & 63;               // 0 .. 63
        if (j < s_part_cnt[b]) {
            const float v = row_part[b].vals[j];
            const int32_t id = row_part[b].ids[j];
            r_val[u] = v;
            r_id[u] = id;
            if (v > local_max) local_max = v;
        } else {
            r_val[u] = -INFINITY;
            r_id[u] = -1;
        }
    }

    s_max[tid] = local_max;
    __syncthreads();
    bitonic_sort_256_desc(s_max, tid);

    const float tau = s_max[kTopKCap - 1];
    const bool collect_all_finite = (tau == -INFINITY);

    // Pass 2: collect all register-cached entries >= tau (or all valid entries when < 64 threads had data).
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (r_id[u] >= 0 && (collect_all_finite || r_val[u] >= tau)) {
            const unsigned int pos = atomicAdd(&s_cnt, 1u);
            if (pos < (unsigned int) kBufCap) {
                s_buf[pos] = {r_val[u], r_id[u]};
            }
        }
    }
    __syncthreads();

    const unsigned int cnt = s_cnt;
    if (cnt == 0u || cnt > (unsigned int) kBufCap) {
        if (tid == 0) {
            row_out->count = 0;
            row_out->flags = s_flags | kTopKOverflow;
            row_out->total_exp_sum = 0.0f;
            row_out->pad = 0u;
        }
        return;
    }

    if ((unsigned int) tid >= cnt) s_buf[tid] = {-INFINITY, INT32_MAX};
    if ((unsigned int) (tid + kThreads) >= cnt) s_buf[tid + kThreads] = {-INFINITY, INT32_MAX};
    __syncthreads();

    bitonic_sort_512_desc(s_buf, tid);

    const int out_cnt = (cnt < (unsigned int) kTopKCap) ? (int) cnt : kTopKCap;
    if (tid < kTopKCap) {
        if (tid < out_cnt) {
            row_out->ids[tid] = s_buf[tid].id;
            row_out->vals[tid] = s_buf[tid].val;
        } else {
            row_out->ids[tid] = -1;
            row_out->vals[tid] = -INFINITY;
        }
    }

    const float row_max = s_buf[0].val;
    const uint32_t exp_bad = s_exp_bad;
    if (tid < kBlocksPerRow) {
        s_part_sum[tid] = (exp_bad == 0u && s_part_cnt[tid] > 0)
                              ? (s_part_sum[tid] * expf(s_part_max[tid] - row_max))
                              : 0.0f;
    }
    __syncthreads();
    for (int stride = kBlocksPerRow >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_part_sum[tid] += s_part_sum[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        const float total_sum = s_part_sum[0];
        const bool has_exp = (exp_bad == 0u) &&
                             topk_is_finite_bits(__float_as_uint(total_sum)) && (total_sum > 0.0f);
        row_out->count = out_cnt;
        row_out->total_exp_sum = has_exp ? total_sum : 0.0f;
        row_out->flags = has_exp ? kTopKHasExpSum : 0u;
        row_out->pad = 0u;
    }
}

std::atomic<int> g_gpu_topk_override{-1};

}  // namespace

bool gpu_topk_enabled() noexcept {
    const int ov = g_gpu_topk_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_GPU_TOPK");
        if (!v) return -1;
        return cuda_detail::resolve_cuda_gpu_topk_enabled(v, false) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL("gpu_topk");
#else
    return false;
#endif
}

void gpu_topk_set_override(int mode) noexcept {
    g_gpu_topk_override.store(mode, std::memory_order_relaxed);
}

size_t gpu_topk_part_bytes(int max_rows) noexcept {
    if (max_rows <= 0) return 0;
    return static_cast<size_t>(max_rows) * static_cast<size_t>(kBlocksPerRow) * sizeof(TopKRow);
}

bool gpu_topk_rows(const float* logits, int n_vocab, int rows,
                   void* part_scratch, TopKRow* out, void* stream) {
    if (!logits || !part_scratch || !out || n_vocab <= 0 || rows <= 0 || rows > 65535) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    TopKRow* part = static_cast<TopKRow*>(part_scratch);
    gpu_topk_stage1_kernel<<<dim3((unsigned int) kBlocksPerRow, (unsigned int) rows), kThreads, 0, st>>>(
        logits, n_vocab, part);
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    gpu_topk_stage2_kernel<<<dim3((unsigned int) rows), kThreads, 0, st>>>(part, out);
    return cudaPeekAtLastError() == cudaSuccess;
}

namespace qwen4_preload_detail {
void preload_gpu_topk_cubins() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gpu_topk_stage1_kernel));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gpu_topk_stage2_kernel));
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly
#endif
