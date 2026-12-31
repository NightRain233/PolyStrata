// src/poly/prefill_q8_pipe_ada.hpp - 0-ULP LDSM double-buffered per-32 q8_planes prefill GEMM
// companion for Ada sm_89 (64x128 BK=64 ST=2 2-CTA/SM + 128x128 BK=128 ST=2 1-CTA/SM, 0 spills, 0 B extra VRAM).
#pragma once

#include "prefill_q8_gemm.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::prefill_q8 {

enum class PipeAdaVariant : int {
    None = 0,
    Pipe64x128Bk64 = 1,
    Pipe128x128Bk128 = 2,
};

// Shared-memory footprints for the two LDSM-pipelined q8_planes prefill GEMM kernels:
//   - Pipe64x128Bk64:   ST=2, BT=64,  BR=128, BK=64  -> 26,624 B (<= 32 KiB static SMEM, 0 opt-in, 2 CTAs/SM).
//   - Pipe128x128Bk128: ST=2, BT=128, BR=128, BK=128 -> 71,680 B (dynamic opt-in SMEM, 1 CTA/SM).
inline constexpr int kPipe64x128Bk64SmemBytes =
    2 * 64 * 64 + 2 * 128 * 64 + 2 * 2 * 64 * 4 + 2 * 2 * 128 * 2;
inline constexpr int kPipe128x128Bk128SmemBytes =
    2 * 128 * 128 + 2 * 128 * 128 + 2 * 4 * 128 * 4 + 2 * 4 * 128 * 2;

static_assert(kPipe64x128Bk64SmemBytes == 26624 && kPipe64x128Bk64SmemBytes <= 32768,
              "Pipe64x128Bk64 must fit <= 32 KiB static SMEM for 2 CTAs/SM with zero opt-in");
static_assert(kPipe128x128Bk128SmemBytes == 71680,
              "Pipe128x128Bk128 SMEM footprint must stay at 71,680 B");

/// Pure tile/variant selector for the 0-ULP LDSM-pipelined q8_planes prefill GEMM kernels.
/// Returns PipeAdaVariant::None whenever preconditions are not met so caller falls back cleanly
/// to gemm_cpasync_kernel (respects TileHint::Tile64 and TileHint::Tile128).
inline constexpr PipeAdaVariant pick_pipe_ada_variant(int64_t rows, int tiles_128, int64_t w_cols,
                                                      int max_smem_optin, TileHint hint) noexcept {
    if (rows < 1536 || tiles_128 <= 0 || w_cols <= 0 || (w_cols & 63) != 0) {
        return PipeAdaVariant::None;
    }
    if (hint == TileHint::Tile64) {
        return PipeAdaVariant::None;
    }
    if (hint == TileHint::Tile128) {
        if ((w_cols & 127) == 0 && max_smem_optin >= kPipe128x128Bk128SmemBytes) {
            return PipeAdaVariant::Pipe128x128Bk128;
        }
        return PipeAdaVariant::None;
    }
    // Auto policy (verified on RTX 4090 D sm_89, 114 SMs):
    //   - tiles_128 >= 16 (N >= 2048): 64x128 BK=64 ST=2 2-CTA/SM (+4.9%..+11.2% on PB=2048/3072 wqkv & o_proj)
    //   - 8 <= tiles_128 < 16, rows >= 3072, K % 128 == 0: 128x128 BK=128 ST=2 (+12.9% on PB=3072 shexp_gu;
    //     kept OFF at rows=2048 where 16*8=128 CTAs causes a 14-CTA straggler wave on 114 SMs)
    if (tiles_128 >= 16) {
        return PipeAdaVariant::Pipe64x128Bk64;
    }
    if (tiles_128 >= 8 && rows >= 3072 && (w_cols & 127) == 0 &&
        max_smem_optin >= kPipe128x128Bk128SmemBytes) {
        return PipeAdaVariant::Pipe128x128Bk128;
    }
    return PipeAdaVariant::None;
}

#if defined(STRATA_NO_GPU) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool prefill_q8_pipe_ada_enabled() noexcept { return false; }
inline void prefill_q8_pipe_ada_override(int) noexcept {}
inline void prefill_q8_pipe_ada_preload(int = -1) noexcept {}
inline bool prefill_q8_pipe_ada_try(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) {
    return false;
}

#else

/// True when the 0-ULP LDSM-pipelined q8_planes prefill GEMM path is active
/// (governed by active_cuda_tier_defaults().cuda_q8_ldsm_pipe or test override).
bool prefill_q8_pipe_ada_enabled() noexcept;

/// Test override: -1 = follow active_cuda_tier_defaults().cuda_q8_ldsm_pipe, 0 = force OFF, 1 = force ON.
void prefill_q8_pipe_ada_override(int mode) noexcept;

/// Pre-warms cubin module loading (under CUDA_MODULE_LOADING=LAZY) and opt-in dynamic SMEM attributes
/// for Pipe128x128Bk128 on `device` (`device < 0` uses active CUDA device). Safe to call at startup
/// before CUDA Graph capture; never leaks a sticky CUDA error.
void prefill_q8_pipe_ada_preload(int device = -1) noexcept;

/// Attempts to dispatch 1..kMaxSegments pre-unpacked q8_planes weight segments via the 0-ULP
/// LDSM-pipelined kernel. Returns true when dispatched, or false (no launch) to fall back to
/// gemm_cpasync_kernel.
bool prefill_q8_pipe_ada_try(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows,
                             Epilogue epi, void* stream);

#endif

}  // namespace strata::poly::prefill_q8
