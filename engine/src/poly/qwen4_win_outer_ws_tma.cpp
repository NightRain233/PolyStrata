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

#if !defined(STRATA_USE_HIP)

bool Qwen4::try_cuda_lin_mixed_transient_ws_tma(const Dev* const* ws, float* const* ys, int count, int n, int n_in) {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool skip_dense_tc =
        recording_ || draft_graph_rec_ || (in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap());
    if (n >= 256 && count <= prefill_q8::kMaxSegments && dense_tc_ && !skip_dense_tc) {
        bool all_transient = true;
        const void* wp[prefill_q8::kMaxSegments];
        float sc[prefill_q8::kMaxSegments];
        int no[prefill_q8::kMaxSegments];
        for (int i = 0; i < count; ++i) {
            if (!ws[i] || !ws[i]->p || ws[i]->n_in != n_in || !dense_tc_->has_transient_ws_tma(ws[i]->p)) {
                all_transient = false;
                break;
            }
            wp[i] = ws[i]->p;
            sc[i] = ws[i]->scale;
            no[i] = ws[i]->n_out;
        }
        if (all_transient) {
            if (cuda_xn_q8p_matches(xn_, n, n_in) &&
                dense_tc_->try_mul_transient_ws_tma_multi(wp, sc, no, ys, count, n_in, nullptr, n, st_,
                                                          nullptr, /*prepared_b32_act=*/true)) {
                return true;
            }
            flush_bf16_xn();
            if (dense_tc_->try_mul_transient_ws_tma_multi(wp, sc, no, ys, count, n_in, xn_, n, st_)) {
                return true;
            }
        }
    }
    return false;
#else
    (void) ws;
    (void) ys;
    (void) count;
    (void) n;
    (void) n_in;
    return false;
#endif
}

bool Qwen4::can_cuda_gdn_transient_ws_tma(const Block& B, int n) const noexcept {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return dense_tc_ != nullptr && n >= 256 && dense_tc_->has_transient_ws_tma(B.wqkv_gate.p);
#else
    (void) B;
    (void) n;
    return false;
#endif
}

bool Qwen4::try_cuda_gdn_transient_ws_tma_bf16(const Block& B, int n, const void* fb_xq) {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!dense_tc_ || n < 256) return false;
    const void* wp[2] = {B.wqkv_gate.p, B.beta_alpha.p};
    const float sc[2] = {B.wqkv_gate.scale, B.beta_alpha.scale};
    const int no[2] = {B.wqkv_gate.n_out, B.beta_alpha.n_out};
    float* ys[2] = {qkv_gate_, beta_alpha_};
    const bool seg_bf16[2] = {true, false};
    bool gdn_qkv_bf16 = false;
    if (dense_tc_->has_transient_ws_tma(B.beta_alpha.p)) {
        if (cuda_xn_q8p_matches(xn_, n, n_embd_)) {
            gdn_qkv_bf16 = dense_tc_->try_mul_transient_ws_tma_multi(
                wp, sc, no, ys, 2, n_embd_, nullptr, n, st_, seg_bf16, /*prepared_b32_act=*/true);
        }
        if (!gdn_qkv_bf16) {
            flush_bf16_xn();
            gdn_qkv_bf16 = dense_tc_->try_mul_transient_ws_tma_multi(
                wp, sc, no, ys, 2, n_embd_, xn_, n, st_, seg_bf16);
        }
    } else {
        const bool seg1_bf16[1] = {true};
        if (cuda_xn_q8p_matches(xn_, n, n_embd_)) {
            gdn_qkv_bf16 = dense_tc_->try_mul_transient_ws_tma_multi(
                &wp[0], &sc[0], &no[0], &ys[0], 1, n_embd_, nullptr, n, st_, seg1_bf16,
                /*prepared_b32_act=*/true);
        }
        if (!gdn_qkv_bf16) {
            flush_bf16_xn();
            gdn_qkv_bf16 = dense_tc_->try_mul_transient_ws_tma_multi(
                &wp[0], &sc[0], &no[0], &ys[0], 1, n_embd_, xn_, n, st_, seg1_bf16);
        }
        if (gdn_qkv_bf16) {
            const bool ba_done =
                (B.beta_alpha.type == 8u && cuda_xn_q8p_matches(xn_, n, n_embd_) &&
                 dense_tc_->mul_q8_prepared(8, B.beta_alpha.p, B.beta_alpha.scale, n_embd_,
                                            B.beta_alpha.n_out, beta_alpha_, n, st_));
            if (!ba_done) {
                flush_bf16_xn();
                lin(B.beta_alpha, xn_, beta_alpha_, n, fb_xq);
            }
        }
    }
    return gdn_qkv_bf16;
#else
    (void) B;
    (void) n;
    (void) fb_xq;
    return false;
#endif
}

bool Qwen4::can_cuda_qsa_qkv_transient_ws_tma(const Block& B, int n) const noexcept {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return dense_tc_ != nullptr && n >= 256 &&
           dense_tc_->has_transient_ws_tma(B.wq.p) &&
           dense_tc_->has_transient_ws_tma(B.wk.p) &&
           dense_tc_->has_transient_ws_tma(B.wv.p);
#else
    (void) B;
    (void) n;
    return false;
#endif
}

bool Qwen4::try_cuda_qsa_qkv_transient_ws_tma_bf16(const Block& B, int n) {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!dense_tc_ || n < 256) return false;
    const void* wp[3] = {B.wq.p, B.wk.p, B.wv.p};
    const float sc[3] = {B.wq.scale, B.wk.scale, B.wv.scale};
    const int no[3] = {B.wq.n_out, B.wk.n_out, B.wv.n_out};
    float* ys[3] = {qg_, kraw_, v_};
    const bool seg_bf16[3] = {true, true, false};
    bool qsa_qk_bf16 = false;
    if (cuda_xn_q8p_matches(xn_, n, n_embd_)) {
        qsa_qk_bf16 = dense_tc_->try_mul_transient_ws_tma_multi(
            wp, sc, no, ys, 3, n_embd_, nullptr, n, st_, seg_bf16, /*prepared_b32_act=*/true);
    }
    if (!qsa_qk_bf16) {
        flush_bf16_xn();
        qsa_qk_bf16 = dense_tc_->try_mul_transient_ws_tma_multi(
            wp, sc, no, ys, 3, n_embd_, xn_, n, st_, seg_bf16);
    }
    return qsa_qk_bf16;
#else
    (void) B;
    (void) n;
    return false;
#endif
}

#endif  // !STRATA_USE_HIP

#endif  // !STRATA_GPU_METAL && !STRATA_GPU_SYCL

}  // namespace strata::poly
