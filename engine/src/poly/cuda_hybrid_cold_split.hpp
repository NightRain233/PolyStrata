// src/poly/cuda_hybrid_cold_split.hpp - CUDA launcher declarations for graph-capturable
// hybrid CPU + GPU-PCIe parallel cold-expert split.
#pragma once

#include "cuda_hybrid_cold_policy.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

struct ExpertBell;

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

/// Plan cold misses across GPU-PCIe (`d_tab`/`d_fetch`/`d_nfetch`) and CPU doorbell (`bell`),
/// copying `x -> hx` and ringing `bell` iff `cpu_jobs > 0`. Fully CUDA-Graph capturable.
void hybrid_bell_plan_and_ring(const void* const* slots, const void* const* far_gu, const void* const* far_d,
                               const void* zero_slot, const int32_t* ids, float* w, int n_expert, int n_used,
                               int skip_from, int layer, const float* x, float* hx, int n_embd, int rows,
                               uint8_t* stage, size_t stage_stride, int max_gpu_stage, void** d_tab,
                               HybridColdFetch* d_fetch, int* d_nfetch, ExpertBell* bell, uint32_t* seq,
                               HybridColdCostModel cost, void* stream, bool tail_renorm = false,
                               const float* escale = nullptr);

/// Unified dual-bell planner for wide decode / batch verification (`rows * n_used <= 2 * kBellJobs`).
/// Runs one global makespan-optimal GPU-PCIe vs CPU partition across all `rows` tokens.
/// When remaining CPU picks fit in `kBellJobs`, emits a single unified `bell1` job (`bell1->rows = rows`,
/// `seq1[2] = 1`, `seq2[1] = 0`) so CPU reads shared experts once; otherwise splits cleanly at `split_row`
/// across `bell1` (`[0, split_row)`) and `bell2` (`[split_row, rows)`). Fully CUDA-Graph capturable.
void hybrid_bell_plan_and_ring_dual(const void* const* slots, const void* const* far_gu, const void* const* far_d,
                                    const void* zero_slot, const int32_t* ids, float* w, int n_expert, int n_used,
                                    int skip_from, int layer, const float* x, float* hx, int n_embd, int rows,
                                    int split_row, uint8_t* stage, size_t stage_stride, int max_gpu_stage,
                                    void** d_tab, HybridColdFetch* d_fetch, int* d_nfetch, ExpertBell* bell1,
                                    uint32_t* seq1, ExpertBell* bell2, uint32_t* seq2, HybridColdCostModel cost,
                                    void* stream, bool tail_renorm = false, const float* escale = nullptr);

/// Graph-capturable companion to `hybrid_bell_plan_and_ring_dual`: waits for any active ring on
/// `bell1` / `bell2`, adds the corresponding CPU output slices from `hy` into `acc`, and clears `seq1[1..2]`/`seq2[1]`.
void hybrid_bell_add_dual(const ExpertBell* bell1, uint32_t* seq1, const ExpertBell* bell2, uint32_t* seq2,
                          const float* hy, float* acc, int split_floats, int total_floats, void* stream);

/// Stream `count` cold experts (`[0, gu2_bytes)` from `gu_src` and `[gu2_bytes, gu2_bytes + d_bytes)`
/// from `d_src`) over PCIe into VRAM `stage_` slots using L1-bypassing streaming loads (`ld.global.cv`).
/// Safe for arbitrary byte sizes and alignments (16B fast path + 4B/1B tail).
void hybrid_far_pull(const HybridColdFetch* fetch, const int* count, int max_gpu_stage,
                     size_t gu2_bytes, size_t d_bytes, void* stream);

#endif

}  // namespace strata::poly
