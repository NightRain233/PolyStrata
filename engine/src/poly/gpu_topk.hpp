// src/poly/gpu_topk.hpp - GPU exact top-64 logits selection fast path
// (STRATA_POLY_GPU_TOPK: override > explicit env > hardware-tier default).
//
// Replaces full-vocab FP32 D2H transfers and CPU full-vocab scans with a 2-stage
// graph-capturable pigeonhole top-64 kernel + compact D2H + O(64) CPU sampling
// with an exact boundary certificate and transparent single-row fallback.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

struct TopKRow {
    static constexpr int kCap = 64;
    int32_t ids[kCap];
    float vals[kCap];
    int32_t count;        ///< number of valid finite entries in [0, kCap]
    uint32_t flags;       ///< bit 0 = kTopKOverflow, bit 1 = kTopKNonFinite, bit 2 = kTopKHasExpSum
    float total_exp_sum;  ///< sum of exp(logit_j - vals[0]) over all finite logits in row (valid iff kTopKHasExpSum)
    uint32_t pad;         ///< 16-byte alignment padding
};
static_assert(sizeof(TopKRow) == 528, "TopKRow must be 528 bytes (16-byte aligned)");

constexpr uint32_t kTopKOverflow  = 1u << 0;
constexpr uint32_t kTopKNonFinite = 1u << 1;
constexpr uint32_t kTopKHasExpSum = 1u << 2;

#if defined(STRATA_GPU_SYCL)
inline bool gpu_topk_enabled() noexcept { return false; }
inline void gpu_topk_set_override(int) noexcept {}
inline size_t gpu_topk_part_bytes(int) noexcept { return 0; }
inline bool gpu_topk_rows(const float*, int, int, void*, TopKRow*, void*) { return false; }
#else
/// True when STRATA_POLY_GPU_TOPK is enabled (override > explicit env > hardware-tier default).
bool gpu_topk_enabled() noexcept;
/// Test override: -1 = follow env/tier default, 0 = force off, 1 = force on.
void gpu_topk_set_override(int mode) noexcept;
/// Device scratch bytes required for stage-1 partial top-64 buffers across `max_rows`.
size_t gpu_topk_part_bytes(int max_rows) noexcept;
/// Compute exact top-64 finite (id, logit) pairs per row (lowest id breaks ties), graph-capturable.
bool gpu_topk_rows(const float* logits, int n_vocab, int rows,
                   void* part_scratch, TopKRow* out, void* stream);
#endif

}  // namespace strata::poly
