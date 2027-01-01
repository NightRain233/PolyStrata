// src/poly/wide_mmvq_iq.cuh - Internal header for single-pass SM80+ INT8 Tensor Core wide_mmvq
// kernels covering 2-bit / 3-bit / IQ4 256-value superblock formats:
//   Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).
//
// Gated under wide_mmvq::enabled() (atomic rollback: STRATA_POLY_WIDE_MMA=0).
// Compiles cleanly on CUDA SM80+ (sm_80..sm_121) and as no-op stubs on < sm_80 and HIP.
#pragma once

#include "wide_mmvq.hpp"

namespace strata::poly::wide_mmvq {

/// True iff `ggml_type` is one of the 8 256-value superblock formats handled by wide_mmvq_iq:
/// Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).
constexpr bool iq_type_supported(int ggml_type) noexcept {
    return ggml_type == 10 || ggml_type == 11 || ggml_type == 16 || ggml_type == 17 ||
           ggml_type == 18 || ggml_type == 21 || ggml_type == 22 || ggml_type == 23;
}

/// Pre-initializes SM80+ capability cache and preloads kernel cubins before CUDA Graph capture.
void warm_iq() noexcept;

/// Single-pass INT8 TC wide MMVQ for `ncols >= 2` across all 8 256-value superblock formats.
/// Returns true if launched, false to fall back to native_mmvq.
bool run_iq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
            int n_in, int n_out, int ncols, void* stream, float out_scale = 1.0f);

/// Fused multi-matrix single-pass INT8 TC wide MMVQ for 1..4 same-type matrices sharing `x_q8_1`.
/// Returns true if launched, false without launching if unsupported.
bool run_many_iq(int ggml_type, const ManySeg* segs, int n_segs, const void* x_q8_1,
                 int n_in, int ncols, void* stream, float out_scale = 1.0f);

}  // namespace strata::poly::wide_mmvq
