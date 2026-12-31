// src/poly/prefill_q8_pipe_ada64.hpp - 0-ULP LDSM double-buffered 64x64 per-32 q8_planes prefill GEMM
// companion for Ada sm_89 16G WDDM (64x64 BK=64 ST=2 4-CTA/SM + 64x64 BK=128 ST=2 2-CTA/SM,
// cp.async.cg on act & weight, cp.async.ca on scales, <= 48 KiB static SMEM, 0 spills, 0 B extra VRAM).
#pragma once

#include "prefill_q8_gemm.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::prefill_q8 {

enum class PipeAda64Variant : int {
    None = 0,
    Pipe64x64Bk64 = 1,
    Pipe64x64Bk128 = 2,
};

// Static shared-memory footprints for the two 0-ULP LDSM double-buffered 64x64 q8_planes prefill GEMM kernels:
//   - Pipe64x64Bk64:  ST=2, BT=64, BR=64, BK=64  -> 17,920 B (<= 48 KiB static SMEM, 0 opt-in, 4 CTAs/SM).
//   - Pipe64x64Bk128: ST=2, BT=64, BR=64, BK=128 -> 35,840 B (<= 48 KiB static SMEM, 0 opt-in, 2 CTAs/SM).
inline constexpr int kPipe64x64Bk64SmemBytes =
    2 * 64 * 64 + 2 * 64 * 64 + 2 * 2 * 64 * 4 + 2 * 2 * 64 * 2;
inline constexpr int kPipe64x64Bk128SmemBytes =
    2 * 64 * 128 + 2 * 64 * 128 + 2 * 4 * 64 * 4 + 2 * 4 * 64 * 2;

static_assert(kPipe64x64Bk64SmemBytes == 17920 && kPipe64x64Bk64SmemBytes <= 49152,
              "Pipe64x64Bk64 must stay at 17,920 B static SMEM (<= 48 KiB, 0 dynamic opt-in)");
static_assert(kPipe64x64Bk128SmemBytes == 35840 && kPipe64x64Bk128SmemBytes <= 49152,
              "Pipe64x64Bk128 must stay at 35,840 B static SMEM (<= 48 KiB, 0 dynamic opt-in)");

/// Pure tile/variant selector for the 0-ULP LDSM-pipelined 64x64 q8_planes prefill GEMM kernels.
/// Returns PipeAda64Variant::None whenever preconditions are not met so caller falls back cleanly
/// to gemm_cpasync_kernel (respects TileHint::Tile128).
inline constexpr PipeAda64Variant pick_pipe_ada64_variant(int64_t rows, int tiles_64, int64_t w_cols,
                                                          TileHint hint) noexcept {
    if (rows < 256 || tiles_64 <= 0 || w_cols <= 0 || (w_cols & 63) != 0 || hint == TileHint::Tile128) {
        return PipeAda64Variant::None;
    }
    if (w_cols > 4096) {
        return ((w_cols & 127) == 0) ? PipeAda64Variant::Pipe64x64Bk128 : PipeAda64Variant::None;
    }
    return PipeAda64Variant::Pipe64x64Bk64;
}

#if defined(STRATA_NO_GPU) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool prefill_q8_pipe_ada64_enabled() noexcept { return false; }
inline void prefill_q8_pipe_ada64_override(int) noexcept {}
inline void prefill_q8_pipe_ada64_preload(int = -1) noexcept {}
inline bool prefill_q8_pipe_ada64_try(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) {
    return false;
}

#else

/// True when the 0-ULP LDSM-pipelined 64x64 q8_planes prefill GEMM path is active
/// (governed by active_cuda_tier_defaults().cuda_q8_ldsm_pipe64 or test override).
bool prefill_q8_pipe_ada64_enabled() noexcept;

/// Test override: -1 = follow active_cuda_tier_defaults().cuda_q8_ldsm_pipe64, 0 = force OFF, 1 = force ON.
void prefill_q8_pipe_ada64_override(int mode) noexcept;

/// Pre-warms cubin module loading (under CUDA_MODULE_LOADING=LAZY) and preferred SMEM carveout
/// for both Pipe64x64Bk64 and Pipe64x64Bk128 on `device` (`device < 0` uses active CUDA device).
/// Safe to call at startup before CUDA Graph capture; never leaks a sticky CUDA error.
void prefill_q8_pipe_ada64_preload(int device = -1) noexcept;

/// Attempts to dispatch 1..kMaxSegments pre-unpacked q8_planes weight segments via the 0-ULP
/// LDSM-pipelined 64x64 kernel. Returns true when dispatched, or false (no launch) to fall back to
/// gemm_cpasync_kernel.
bool prefill_q8_pipe_ada64_try(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows,
                               Epilogue epi, void* stream);

#endif

}  // namespace strata::poly::prefill_q8
