// src/poly/qwen4_win_outer_ws_tma.cpp - Per-layer transient <=48 MiB WS-TMA (g=1 for q8_planes,
// g=256 for K-quant dense projections) weight scratch hook for Qwen4 CUDA win_outer prefill
// (0 B permanent Decode VRAM; sm120-8g-wddm-32g default).
#include "qwen4.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include "cuda_hw_topo.hpp"
#include "dense_q8_requant.hpp"
#include "dense_tc.hpp"
#include "prefill_i8_ws_tma_sm120.hpp"
#include "prefill_q8_gemm.hpp"
#endif

#include <cstdint>

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

void Qwen4::prepare_cuda_agg_layer_ws_tma(int il) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (opt_.dump || !dense_tc_ || il < 0 || il >= n_layer_ ||
        il >= static_cast<int>(blocks_.size()) || il >= static_cast<int>(layers_.size())) {
        return;
    }
    if (!cuda_detail::active_cuda_tier_defaults().q8_ws_tma_layer_scratch) return;
    if (!prefill_q8::ws_tma_i8_device_supported() || prefill_q8::ws_tma_i8_enabled()) return;
    if (!prefill_q8::q8_tc_enabled() || !prefill_q8::q8_tma_bk64_enabled()) return;
    if (prefill_q8::q8_prefill_grp_explicit_mode() == 32) return;

    const Block& B = blocks_[static_cast<size_t>(il)];
    const Layer& L = layers_[static_cast<size_t>(il)];
    DenseTc::PrefillGrpSpec specs[10]{};
    int count = 0;

    auto is_q8p_wide_eligible = [&](const Dev& d) -> bool {
        return d.p != nullptr && d.type == prefill_q8::kTypeQ8Planes && d.scale == 1.0f &&
               d.n_in >= 1024 && (d.n_in % 128) == 0 && d.n_out >= 512 &&
               ((reinterpret_cast<uintptr_t>(d.p) & 15u) == 0u);
    };
    auto is_q8p_narrow_companion_eligible = [&](const Dev& d) -> bool {
        return d.p != nullptr && d.type == prefill_q8::kTypeQ8Planes && d.scale == 1.0f &&
               d.n_in >= 1024 && (d.n_in % 128) == 0 && d.n_out >= 32 &&
               ((reinterpret_cast<uintptr_t>(d.p) & 15u) == 0u);
    };
    auto is_kquant_wide_eligible = [&](const Dev& d) -> bool {
        return d.p != nullptr && dense_q8_requant::supported_type(static_cast<int>(d.type)) &&
               DenseTc::q8_requant_enabled() && d.scale == 1.0f &&
               d.n_in >= 1024 && (d.n_in % 256) == 0 && d.n_out >= 512 &&
               ((reinterpret_cast<uintptr_t>(d.p) & 1u) == 0u);
    };
    auto is_kquant_narrow_companion_eligible = [&](const Dev& d) -> bool {
        return d.p != nullptr && dense_q8_requant::supported_type(static_cast<int>(d.type)) &&
               DenseTc::q8_requant_enabled() && d.scale == 1.0f &&
               d.n_in >= 1024 && (d.n_in % 256) == 0 && d.n_out >= 32 &&
               ((reinterpret_cast<uintptr_t>(d.p) & 1u) == 0u);
    };
    auto add_spec = [&](const Dev& d, bool allow_narrow_seg, int gsize) {
        if (count < 10) {
            specs[count++] = {d.p, d.n_out, d.n_in, allow_narrow_seg, static_cast<int>(d.type), gsize};
        }
    };
    auto add_wide_single = [&](const Dev& d) {
        if (is_q8p_wide_eligible(d)) {
            add_spec(d, /*allow_narrow_seg=*/false, /*gsize=*/1);
        } else if (is_kquant_wide_eligible(d)) {
            add_spec(d, /*allow_narrow_seg=*/false, /*gsize=*/256);
        }
    };
    auto add_wide_pair = [&](const Dev& d1, const Dev& d2) {
        if (is_q8p_wide_eligible(d1) && is_q8p_wide_eligible(d2)) {
            add_spec(d1, /*allow_narrow_seg=*/false, /*gsize=*/1);
            add_spec(d2, /*allow_narrow_seg=*/false, /*gsize=*/1);
        } else if ((is_q8p_wide_eligible(d1) || is_kquant_wide_eligible(d1)) &&
                   (is_q8p_wide_eligible(d2) || is_kquant_wide_eligible(d2)) &&
                   d1.n_in == d2.n_in && (d1.n_in % 256) == 0) {
            add_spec(d1, /*allow_narrow_seg=*/false, /*gsize=*/256);
            add_spec(d2, /*allow_narrow_seg=*/false, /*gsize=*/256);
        } else {
            add_wide_single(d1);
            add_wide_single(d2);
        }
    };

    if (B.gdn) {
        if (B.wqkv_gate.p) {
            if (is_q8p_wide_eligible(B.wqkv_gate)) {
                if (is_kquant_narrow_companion_eligible(B.beta_alpha) &&
                    B.beta_alpha.n_in == B.wqkv_gate.n_in && (B.wqkv_gate.n_in % 256) == 0) {
                    add_spec(B.wqkv_gate, /*allow_narrow_seg=*/false, /*gsize=*/256);
                    add_spec(B.beta_alpha, /*allow_narrow_seg=*/true, /*gsize=*/256);
                } else {
                    // Byte-identical g=1 path for all-q8_planes layers (UD-Q3_K_XL / UD-Q4_K_XL).
                    add_spec(B.wqkv_gate, /*allow_narrow_seg=*/false, /*gsize=*/1);
                    if (is_q8p_narrow_companion_eligible(B.beta_alpha)) {
                        add_spec(B.beta_alpha, /*allow_narrow_seg=*/true, /*gsize=*/1);
                    }
                }
            } else if (is_kquant_wide_eligible(B.wqkv_gate)) {
                // Promote companion beta_alpha (q8_planes or K-quant) to g=256 so {wqkv_gate, beta_alpha}
                // share g0==256 and fire as a single 2-segment ws_tma_i8 launch.
                add_spec(B.wqkv_gate, /*allow_narrow_seg=*/false, /*gsize=*/256);
                if ((is_q8p_narrow_companion_eligible(B.beta_alpha) ||
                     is_kquant_narrow_companion_eligible(B.beta_alpha)) &&
                    B.beta_alpha.n_in == B.wqkv_gate.n_in) {
                    add_spec(B.beta_alpha, /*allow_narrow_seg=*/true, /*gsize=*/256);
                }
            }
        } else {
            add_wide_pair(B.wqkv, B.wz);
        }
    } else {
        // QSA layers dispatch {B.wq, B.wk, B.wv} together as a 3-segment fused launch requiring all_hit
        // and matching gsize across all 3 segments.
        if (is_q8p_wide_eligible(B.wq) && is_q8p_narrow_companion_eligible(B.wk) &&
            is_q8p_narrow_companion_eligible(B.wv) && B.wk.n_in == B.wq.n_in && B.wv.n_in == B.wq.n_in) {
            add_spec(B.wq, /*allow_narrow_seg=*/false, /*gsize=*/1);
            add_spec(B.wk, /*allow_narrow_seg=*/true, /*gsize=*/1);
            add_spec(B.wv, /*allow_narrow_seg=*/true, /*gsize=*/1);
        } else if ((is_q8p_wide_eligible(B.wq) || is_kquant_wide_eligible(B.wq)) &&
                   (is_q8p_narrow_companion_eligible(B.wk) || is_kquant_narrow_companion_eligible(B.wk)) &&
                   (is_q8p_narrow_companion_eligible(B.wv) || is_kquant_narrow_companion_eligible(B.wv)) &&
                   B.wk.n_in == B.wq.n_in && B.wv.n_in == B.wq.n_in && (B.wq.n_in % 256) == 0) {
            add_spec(B.wq, /*allow_narrow_seg=*/false, /*gsize=*/256);
            add_spec(B.wk, /*allow_narrow_seg=*/true, /*gsize=*/256);
            add_spec(B.wv, /*allow_narrow_seg=*/true, /*gsize=*/256);
        }
    }
    add_wide_single(B.wo);
    if (L.moe) {
        add_wide_pair(L.sh_gate, L.sh_up);
    }
    if (count > 0) {
        (void) dense_tc_->prepare_transient_layer_ws_tma(specs, count, /*gsize=*/1, st_);
    }
#else
    (void) il;
#endif
}

void Qwen4::clear_cuda_agg_layer_ws_tma(bool free_buf) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (dense_tc_) {
        dense_tc_->clear_transient_layer_ws_tma(free_buf);
    }
#else
    (void) free_buf;
#endif
}

#endif  // !STRATA_GPU_METAL && !STRATA_GPU_SYCL

}  // namespace strata::poly
