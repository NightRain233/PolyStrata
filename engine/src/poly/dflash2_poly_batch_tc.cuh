// src/poly/dflash2_poly_batch_tc.cuh - Internal CUDA/HIP seam between dflash2_poly.cu and dflash2_poly_batch_tc.cu.
//
// Isolates sm_80+ cp.async pipelined multi-warp INT8 Tensor Core batched GEMMs (32x64 and 64x64,
// BK=128, 2-stage) for DFlash2 prefill context projections (Q4_0 & Q8_0) in a dedicated translation
// unit so dflash2_poly.cu stays free of extra kernel bloat and keeps its .cu.o .text well below 8 MiB.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::df2_batch_tc_detail {

struct Df2BatchTcSeg {
    const void* q = nullptr;
    const void* d = nullptr;  // device const __half*
    float* y = nullptr;
    int n_out = 0;
    int row0 = 0;
};

struct Df2BatchTcSegs {
    Df2BatchTcSeg s[3];
    int n = 0;
    int total_rows = 0;
};

/// Dispatches sm_80+ pipelined multi-warp INT8 Tensor Core batched GEMM (Q4_0 or Q8_0) when
/// df2_ctx_batch_tc_enabled() and all alignment/shape preconditions hold.
/// Returns false cleanly (fail-closed) if not dispatched so caller falls back to legacy gemm_batch_tc_kernel.
/// Strictly static SMEM (<= 48 KiB), zero allocations, zero host syncs -> 100% CUDA Graph capture safe.
bool launch_df2_gemm_batch_tc(bool is_q4, bool sm80, const Df2BatchTcSegs& segs, const int8_t* xq,
                              const float* xd, int n_in, int ncols, void* stream,
                              const char*& kernel_tag_out);

/// Preloads the 4 compiled cubins on the active CUDA device once per device so CUDA_MODULE_LOADING=LAZY
/// never stalls the first prefill context projection. Safe no-op on non-CUDA backends.
void preload_df2_gemm_batch_tc() noexcept;

}  // namespace strata::poly::df2_batch_tc_detail
