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
bool qsa_mpp_enabled();
bool mpp_verify_enabled();

/// Whether ggml_type has a W8<F> direct-dequant COOP_K4 decoder in moe_mpp.metal.
bool mpp_k4_type_supported(int ggml_type) noexcept;

/// Verify/batch dense MPP (rows = 4..16) directly over Q8_1 activations (single matrix or indexed row_ids).
/// Returns true if dispatched; false to fall back to existing mulr_run/poly_mul paths.
bool mpp_verify_mmvq(int type, const QArgs& a, void* stream, size_t w_bytes);

/// Verify/batch fused multi-matrix MPP (kind == 9, rows = 4..16) over Q8_1 activations.
bool mpp_verify_mmvq_many(int type, const kernels::NativeMmvqMany& m, int ni, int rows, void* stream);

/// Whether Engine::lin_raw() may chunk native_mmvq() by 16 rows instead of 8 (requires mpp_verify_enabled() + coop_k4()).
bool mpp_verify_can_chunk16(int type, int ni, int no, int rows) noexcept;

/// Direct-dequant COOP_K4 dense MPP over FP16 activations for Mmq::mul() (fixes short-prompt n < 128 and >64 MiB heads).
bool mpp_dense_mul_f16(const void* w, int type, int64_t nr, int64_t nc, const void* x_f16,
                       const int32_t* ids, int64_t total, float* y, int64_t ld, void* stream);

/// Test-only runtime overrides (ignored unless called from parity tests; pass -1 to restore env default).
void set_mpp_overrides_for_test(int moe_mpp, int qsa_mpp, int mpp_verify, int moe_min_rows = -1);

}  // namespace strata::poly::metal_detail
