// metal/src/poly/moe_mpp.hpp - Apple10 Metal 4 MPP COOP_K4 runtime probe, direct-dequant GEMM (verify/batch &
// short-prompt), and zero-sync GPU-planned MoE dispatch hooks for strata-poly.
#pragma once

#include "quantized.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::poly::metal_detail {

/// Runtime probe verifying Apple10 Metal 4 MPP single-simdgroup right-input cooperative tensor layout (COOP_K4)
/// across all instantiated TN in {16, 32, 64} with TM=16, TK=32. Honors COOP_K4=0/1 override; cached once.
bool coop_k4();

/// Env-gated opt-in switches (default false / 0; explicit =0 rollback, =1 enable on COOP_K4 hardware).
bool moe_mpp_enabled();
bool mpp_verify_enabled();
/// 64-core prompt GEMM tiling (quantized.cpp mm_gemm_ex): STRATA_METAL_GEMM64=1 turns it on alone, =0 turns it off even
/// under STRATA_METAL_MOE_MPP=1 / STRATA_METAL_MPP_VERIFY=1 (which turned it on before it had its own switch); unset
/// keeps that old coupling. Same sums as the 128x64 tile (bit-identical outputs); only the tile shape changes.
bool gemm64_enabled();
/// Coalesced YE + poly_moe_combine (STRATA_METAL_MOE_MPP_COMBINE, default 1 when STRATA_METAL_MOE_MPP=1; =0 keeps
/// scattered dx_ + moe_sum for clean A/B).
bool moe_mpp_combine_enabled();

/// Whether ggml_type has a W8<F> direct-dequant COOP_K4 decoder in moe_mpp.metal.
bool mpp_k4_type_supported(int ggml_type) noexcept;

/// Direct-dequant COOP_K4 dense MPP over FP16 activations for Mmq::mul() (fixes short-prompt n < 128 and >64 MiB heads).
bool mpp_dense_mul_f16(const void* w, int type, int64_t nr, int64_t nc, const void* x_f16,
                       const int32_t* ids, int64_t total, float* y, int64_t ld, void* stream);

/// Pre-warm COOP_K4 probe and opt-in MoE MPP pipelines during Mmq::Mmq() when any Stage A flag is enabled.
/// Zero-cost immediate return when all Stage A flags are off/unset.
void warm_moe_mpp_pipelines();

/// Test-only runtime overrides (ignored unless called from parity tests; pass -1 to restore env default).
void set_mpp_overrides_for_test(int moe_mpp, int mpp_verify, int moe_min_rows = -1,
                                int gemm64 = -1, int moe_combine = -1);

}  // namespace strata::poly::metal_detail
