// src/poly/qsa_topk_split_cuda.hpp - Opt-in multi-CTA split-radix QSA TopK (STRATA_POLY_CUDA_QSA_TOPK_SPLIT=1).
//
// 4-kernel PDL chain (p1_hist -> p2_thr -> p3_collect -> p4_finish) spreading 100K+ block QSA TopK scans across
// S = (rows <= 8 ? 16 : 8) CTAs per row on CUDA SM70+ while staying 100% bit-exact (0 diffs) to q4_qsa_topk_seg_v2.
// Pre-allocates ~1.4 MiB per-(device, stream) scratch outside capture via q4_qsa_topk_split_prepare(); 0 B VRAM when
// default OFF. Unconditionally inline false/no-op stubs on Metal, HIP, and SYCL.
#pragma once

#include <cstdint>

namespace strata::poly {

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool q4_qsa_topk_split_prepare(void* stream = nullptr) noexcept {
    (void) stream;
    return false;
}

inline void q4_qsa_topk_split_release(void* stream = nullptr) noexcept {
    (void) stream;
}

inline bool q4_qsa_topk_seg_split(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                                  int32_t* sel_count, int top_blocks, int idx_block, const long long* at,
                                  int rows, void* stream) {
    (void) score;
    (void) score_stride;
    (void) sel_ids;
    (void) sel_cap;
    (void) sel_count;
    (void) top_blocks;
    (void) idx_block;
    (void) at;
    (void) rows;
    (void) stream;
    return false;
}

#else

/// Pre-checks SM70+ kernel readiness and pre-allocates per-(device, stream) scratch outside CUDA Graph capture.
/// No-op returning false when STRATA_POLY_CUDA_QSA_TOPK_SPLIT is disabled or when called during capture.
bool q4_qsa_topk_split_prepare(void* stream = nullptr) noexcept;

/// Releases per-(device, stream) scratch (`stream == nullptr` releases all devices/streams).
void q4_qsa_topk_split_release(void* stream = nullptr) noexcept;

/// Opt-in 4-kernel PDL multi-CTA split-radix QSA TopK (rows in [1, 32], top_blocks in [64, 1024], idx_block == 4).
/// Returns true if launched, false to fall back cleanly to q4_qsa_topk_seg_v2 / legacy kernel.
bool q4_qsa_topk_seg_split(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                           int32_t* sel_count, int top_blocks, int idx_block, const long long* at,
                           int rows, void* stream);

#endif

}  // namespace strata::poly
