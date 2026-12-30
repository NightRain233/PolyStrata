// src/poly/prefill_i8_ws_tma_sm120.hpp - Blackwell sm_120 (SM90+ TMA) warp-specialized
// 128x128 BK=128 Dense INT8 prefill GEMM (Per-Row / G128 / G256 INT32-accumulated IMMA)
// and weight/activation conversion helpers.
//
// Pure C++17 header (zero CUDA/OS/heavy headers). Compiles to inline no-op/false stubs on
// Metal, SYCL, and HIP builds.
#pragma once

#include "prefill_q8_gemm.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::prefill_q8 {

/// Weight segment for warp-specialized TMA Dense INT8 GEMM (`ws_tma_i8_gemm_segmented`).
struct WsTmaSegment {
    const int8_t* w = nullptr;        ///< int8 codes [rows][k_cols], 16-byte aligned
    int64_t rows = 0;                 ///< output rows (n_out)
    const void* w_scales = nullptr;   ///< gsize==1: float[scale_plane_ld(rows)]; gsize==128/256: uint16_t[k_cols/gsize][scale_plane_ld(rows)]
    float* dst = nullptr;             ///< FP32 output (or BF16 when Epilogue::StoreBF16)
    int64_t ld_dst = 0;               ///< output row stride in elements
    float out_scale = 1.0f;           ///< optional scalar output multiplier
    const float* row_gate = nullptr;  ///< optional per-token sigmoid multiplier: 1/(1+expf(-row_gate[tk]))
    int epi_override = -1;            ///< optional per-segment Epilogue override (-1 = use launch epi)
};

/// Bytes of grouped/per-row activation buffer (`gsize` in {1, 128, 256}; `cols` a positive multiple of 128,
/// and of `gsize` when `gsize > 1`): int8 codes [rows][cols] (16-byte padded) + zero-padded FP32 scales.
inline size_t act_bytes_ws_grp(int64_t rows, int64_t cols, int gsize) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 128) != 0) return 0;
    const size_t codes = (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
    if (gsize == 1) {
        return codes + static_cast<size_t>(act_scale_ld(rows)) * sizeof(float);
    }
    if ((gsize == 128 || gsize == 256) && (cols % gsize) == 0) {
        return codes + static_cast<size_t>(cols / gsize) * static_cast<size_t>(act_scale_ld(rows)) * sizeof(float);
    }
    return 0;
}

/// Bytes of weight scales buffer for `repack_q8_planes_to_grp` (`gsize` in {1, 128, 256}).
inline size_t weight_scales_bytes_ws_grp(int64_t n_out, int64_t n_in, int gsize) noexcept {
    if (n_out <= 0 || n_in <= 0 || (n_in % 128) != 0) return 0;
    if (gsize == 1) {
        return static_cast<size_t>(scale_plane_ld(n_out)) * sizeof(float);
    }
    if ((gsize == 128 || gsize == 256) && (n_in % gsize) == 0) {
        return static_cast<size_t>(n_in / gsize) * static_cast<size_t>(scale_plane_ld(n_out)) * sizeof(uint16_t);
    }
    return 0;
}

/// Pure grid-eligibility predicate for SM90+/SM120 WS-TMA 128x128 BK=128 Dense INT8 prefill.
/// Callers check this before converting activations so tail chunks never pay conversion overhead.
inline constexpr bool ws_tma_i8_grid_eligible(int64_t ntok, int total_tiles_128) noexcept {
    if (ntok < 256 || total_tiles_128 < 2) return false;
    const int64_t tok_tiles = (ntok + 127) / 128;
    return tok_tiles * static_cast<int64_t>(total_tiles_128) >= 32;
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(GGML_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || \
    defined(__HIP_PLATFORM_AMD__) || defined(STRATA_POLY_NO_WS_TMA_I8)
inline bool ws_tma_i8_device_supported() noexcept { return false; }
inline bool ws_tma_i8_enabled() noexcept { return false; }
inline void repack_q8_planes_to_grp(const void*, int64_t, int64_t, int, int8_t*, void*, void*) {}
inline void quantize_f32_ws_grp(const float*, int64_t, int64_t, int64_t, int, void*, void*) {}
inline void repack_act_b32_to_grp(const void*, int64_t, int64_t, int, void*, void*) {}
inline bool ws_tma_i8_gemm_segmented(const WsTmaSegment*, int, int64_t, const void*, int64_t, int, Epilogue, void*) {
    return false;
}
#else
/// True when the active GPU is CUDA SM90+ with TMA driver entry point, SM90+ compiled binary image,
/// and >= 99 KiB opt-in SMEM. Always false on SM89 and older GPUs.
bool ws_tma_i8_device_supported() noexcept;

/// True when SM90+/SM120 warp-specialized BK=128 TMA Dense INT8 prefill is enabled:
/// requires ws_tma_i8_device_supported(), q8_tc_enabled(), q8_tma_bk64_enabled(), q8_prefill_grp() in {1, 128, 256},
/// and either active_cuda_tier_defaults().q8_ws_tma_bk128 or explicit STRATA_POLY_Q8_PREFILL_GRP in {1, 128, 256}.
bool ws_tma_i8_enabled() noexcept;

/// Converts a read-only `q8_planes` matrix [n_out][n_in] into prefill-only grouped/per-row INT8 codes +
/// zero-padded scales (`gsize` in {1, 128, 256}; `n_in % 128 == 0`, and `n_in % 256 == 0` for `gsize == 256`).
void repack_q8_planes_to_grp(const void* q8_planes, int64_t n_out, int64_t n_in, int gsize,
                             int8_t* dst_codes, void* dst_scales, void* stream);

/// Quantizes FP32 activations [rows][cols] (`ld` floats apart) directly into grouped/per-row INT8 codes +
/// zero-padded FP32 scales (`gsize` in {1, 128, 256}).
void quantize_f32_ws_grp(const float* x, int64_t rows, int64_t cols, int64_t ld, int gsize,
                         void* act_out, void* stream);

/// Repacks an existing block-32 `q8_act_` buffer into grouped/per-row INT8 codes + zero-padded FP32 scales
/// (`gsize` in {1, 128, 256}) so zero-roundtrip fused producers feed WS-TMA without FP32 roundtrips.
void repack_act_b32_to_grp(const void* act_b32, int64_t rows, int64_t cols, int gsize,
                           void* act_grp_out, void* stream);

/// Runs 1..3 grouped/per-row INT8 weight segments against one activation buffer via warp-specialized
/// 128x128 BK=128 TMA INT32-accumulated IMMA. Returns false when preconditions/thresholds are not met.
bool ws_tma_i8_gemm_segmented(const WsTmaSegment* segs, int nseg, int64_t k_cols, const void* act_grp,
                              int64_t ntok, int gsize, Epilogue epi, void* stream);
#endif

}  // namespace strata::poly::prefill_q8
