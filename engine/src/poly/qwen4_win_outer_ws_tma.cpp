// src/poly/qwen4_win_outer_ws_tma.cpp - Per-layer transient ~34 MiB WS-TMA (g=1) weight scratch
// hook for Qwen4 CUDA win_outer prefill (0 B permanent Decode VRAM; sm120-8g-wddm-32g default).
#include "qwen4.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include "cuda_hw_topo.hpp"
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

    auto is_wide_eligible = [&](const Dev& d) -> bool {
        return d.p != nullptr && d.type == prefill_q8::kTypeQ8Planes && d.scale == 1.0f &&
               d.n_in >= 1024 && (d.n_in % 128) == 0 && d.n_out >= 512 &&
               ((reinterpret_cast<uintptr_t>(d.p) & 15u) == 0u);
    };
    auto is_narrow_companion_eligible = [&](const Dev& d) -> bool {
        return d.p != nullptr && d.type == prefill_q8::kTypeQ8Planes && d.scale == 1.0f &&
               d.n_in >= 1024 && (d.n_in % 128) == 0 && d.n_out >= 32 &&
               ((reinterpret_cast<uintptr_t>(d.p) & 15u) == 0u);
    };
    auto add_wide = [&](const Dev& d) -> bool {
        if (!is_wide_eligible(d)) return false;
        if (count < 10) specs[count++] = {d.p, d.n_out, d.n_in, /*allow_narrow_seg=*/false};
        return true;
    };
    auto add_narrow_companion = [&](const Dev& d) {
        if (!is_narrow_companion_eligible(d)) return;
        if (count < 10) specs[count++] = {d.p, d.n_out, d.n_in, /*allow_narrow_seg=*/true};
    };

    if (B.gdn) {
        if (B.wqkv_gate.p) {
            if (add_wide(B.wqkv_gate)) {
                // Qwen4::gdn() dispatches wqkv_gate (12288) + beta_alpha (64, ~128 KiB) as a 2-segment
                // mul_q8_planes_multi call when both are q8_planes; include beta_alpha so all_hit holds.
                add_narrow_companion(B.beta_alpha);
            }
        } else {
            add_wide(B.wqkv);
            add_wide(B.wz);
        }
    } else {
        // QSA layers dispatch {B.wq, B.wk, B.wv} together as a 3-segment mul_q8_planes_multi*
        // requiring all_hit. Only add B.wq when B.wk and B.wv are also eligible q8_planes
        // (allowing narrow KV projections n_out >= 32 via add_narrow_companion) so a variant with
        // n_kv * head_dim < 512 never wastes 16 MiB repacking B.wq only to miss all_hit.
        if (is_wide_eligible(B.wq) && is_narrow_companion_eligible(B.wk) &&
            is_narrow_companion_eligible(B.wv) && B.wk.n_in == B.wq.n_in && B.wv.n_in == B.wq.n_in) {
            add_wide(B.wq);
            add_narrow_companion(B.wk);
            add_narrow_companion(B.wv);
        }
    }
    add_wide(B.wo);
    if (L.moe) {
        add_wide(L.sh_gate);
        add_wide(L.sh_up);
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
