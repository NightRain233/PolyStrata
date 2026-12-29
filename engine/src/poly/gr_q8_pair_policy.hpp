// src/poly/gr_q8_pair_policy.hpp - Host-only opt-in policy for fused 2-segment Q8_0 prefill GEMM
// on unmerged gated-residual down + inject projections (STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR=1).
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <cstdlib>

namespace strata::poly {

/// Parses STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR: strict ASCII case-insensitive "1", "true", "on", "yes".
/// Unset, empty, "0", whitespace-padded, or any other value returns false (default OFF).
inline bool parse_gr_q8_down_inject_pair_env(const char* val) noexcept {
    if (!val || !*val) return false;
    auto eq_ci = [val](const char* lit) noexcept {
        const char* a = val;
        const char* b = lit;
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (ca != *b++) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci("1") || eq_ci("true") || eq_ci("on") || eq_ci("yes");
}

/// Process-level toggle for fused Q8_0 gated-residual down + inject prefill GEMM
/// (explicit env overrides CudaTierDefaults).
inline bool gr_q8_down_inject_pair_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR");
        if (!v) return -1;
        return parse_gr_q8_down_inject_pair_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().gr_q8_down_inject_pair;
#else
    return false;
#endif
}

/// Eligibility check for fusing unmerged Q8_0 gated-residual `w.down` + `w.inject` into a single
/// 2-segment INT8 Tensor Core prefill GEMM (`DenseTc::mul_q8_0_pair`).
inline bool gr_q8_down_inject_pair_eligible(bool enabled, bool recording, bool has_dense_tc,
                                            int n, int stage_rows,
                                            int down_type, int down_in, int down_out,
                                            int inj_type, int inj_in, int inj_out,
                                            bool has_out_inj) noexcept {
    return enabled && !recording && has_dense_tc && has_out_inj &&
           n >= stage_rows && n >= 32 &&
           down_type == 8 && inj_type == 8 &&
           down_in == inj_in && down_in >= 64 && (down_in % 32) == 0 &&
           down_out >= 1 && inj_out >= 1;
}

}  // namespace strata::poly
