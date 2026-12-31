// metal/src/poly/draft_head_screen.hpp - Apple10 Metal 4 register-direct `rw` 2-bit shortlist
// + exact Q6_K rescoring draft head (STRATA_POLY_DRAFT_SCREEN; default ON on apple10-64g+ non-Muse under autotune).
#pragma once

#include "../../../src/poly/draft_head_screen.hpp"

#include <cstdint>
#include <string>

namespace strata::poly {

/// Returns true ONLY when Apple10 Metal 4 MPP is active (`gpu::metal::optimize()`,
/// `hw_topo().is_apple10`, `mm_backend() == MmBackend::Metal4Mpp`, and `!metal_force_m3_enabled()`),
/// `n_in > 0 && (n_in % 256) == 0 && draft_head_screen_width_supported(n_in)`,
/// `src_type == 14u` (Q6_K), AND `head_src` is raw Q6_K (`None`), `Q6_K_N8`, or `Q6_K_N16`.
/// Performs zero draft_head_screen shader compilation and zero device allocation.
bool metal_draft_head_screen_available(uint32_t src_type, int n_in, const void* head_src) noexcept;

namespace metal_detail {

/// Embedded/read MSL source for draft_head_screen.metal (lazy Metal 4 library).
const std::string& draft_head_screen_source();

/// Compile-only verification of all Metal 4 draft_head_screen pipelines (for unit tests).
bool verify_draft_head_screen_pipelines_compile(std::string* err_out = nullptr);

}  // namespace metal_detail
}  // namespace strata::poly
