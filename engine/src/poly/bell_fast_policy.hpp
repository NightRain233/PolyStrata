// src/poly/bell_fast_policy.hpp - Pure C++17 dispatch policy and launcher declarations for
// vectorized 16-byte float4 / ld.global.cv.v4.f32 + 1-fence CUDA doorbell kernels.
// Zero CUDA or OS headers; gated strictly on verified CUDA hardware tiers via CudaTierDefaults.
#pragma once

#include "cuda_hw_topo.hpp"

#include <atomic>
#include <cstdint>

namespace strata::poly {

struct ExpertBell;

namespace detail {

inline std::atomic<int>& cuda_bell_fast_override_ref() noexcept {
    static std::atomic<int> ov{-1};  // -1 = tier policy default, 0 = force off, 1 = force on
    return ov;
}

}  // namespace detail

/// Test/parity override for CUDA fast doorbell dispatch: -1 = default (tier policy), 0 = force off, 1 = force on.
inline void cuda_bell_fast_override(int mode) noexcept {
    detail::cuda_bell_fast_override_ref().store(mode, std::memory_order_release);
}

/// True iff vectorized 16-byte float4 + 1-fence CUDA doorbell kernels should be used.
/// Unconditionally false on Metal, SYCL, and HIP; on CUDA obeys test override, then
/// STRATA_CUDA_AUTOTUNE (atomic rollback), then active_cuda_tier_defaults().cuda_bell_fast.
inline bool cuda_bell_fast_enabled() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return false;
#else
    const int ov = detail::cuda_bell_fast_override_ref().load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return cuda_detail::active_cuda_tier_defaults().cuda_bell_fast;
#endif
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

void bell_ring_fast(const void* const* slots, const int32_t* ids, float* w, int n_expert, int n_used, int skip_from,
                    int layer, const float* x, float* hx, int n, ExpertBell* bell, uint32_t* seq, void* stream,
                    int rows = 1, bool tail_renorm = false, const float* escale = nullptr);

void bell_add_fast(const ExpertBell* bell, const uint32_t* seq, const float* hy, float* acc, int n, void* stream);

void bell_ring_defer_fast(const void* const* slots, const int32_t* ids, float* w, int n_expert, int n_used,
                          int skip_from, int defer_from, int layer, const float* x, float* hx0, float* hx1, int n,
                          ExpertBell* bell, uint32_t* seq, void* stream, int rows = 1, bool tail_renorm = false,
                          const float* escale = nullptr);

void bell_ring_defer_rows_fast(const void* const* slots, const int32_t* ids, float* w, int n_expert, int n_used,
                               int skip_from, int defer_from, int layer, const float* x, float* hx0, float* hx1,
                               int n, ExpertBell* bell, uint32_t* seq, void* stream, int rows = 1,
                               bool tail_renorm = false, const float* escale = nullptr);

void bell_add_defer_fast(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* imm_acc,
                         const float* hy_def0, const float* hy_def1, float* def_acc, int n, void* stream);

void bell_add_q4_defer_fast(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                            const float* hy_def0, const float* hy_def1, float* r, const float* prev_inj,
                            int n_embd, int hc, int rows, void* stream);

#endif

}  // namespace strata::poly
