// src/poly/qwen4_agg_bf16_r.cpp - Qwen4 cross-layer native BF16 residual storage helpers
// for partial-cache CUDA Window-Outer prefill and CUDA prefill BF16/q8p eligibility helpers.
#include "qwen4.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "cuda_hw_topo.hpp"
#include "dense_tc.hpp"
#include "gr_norm_q8_policy.hpp"
#include "hc_fp8.hpp"
#include "mmq.hpp"
#include "prefill_q8_fuse_policy.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)

bool Qwen4::can_use_prefill_bf16_act(int il, int n) const noexcept {
    if (il >= 0 && (static_cast<size_t>(il) >= layers_.size() || !layers_[static_cast<size_t>(il)].moe)) {
        return false;
    }
    const bool has_cvec =
        (il >= 0) ? strata::kernels::cvec().covers(il) : strata::kernels::cvec().loaded();
    return should_use_prefill_bf16_act(
               prefill_bf16_act_enabled(),
               prefill_q8_fuse_enabled(),
               recording_ || draft_graph_rec_,
               opt_.dump,
               split_,
               loop_on(),
               has_cvec,
               rows_of_ != nullptr,
               halves_,
               in_co_read_,
               layer_major_read_,
               hc_fp8_active(),
               n, hc_, n_embd_, hc_lr_, hc_dim_) &&
           !in_step_ &&
           !gr_norm_q8_fused_explicit_off() &&
           gr_up_scratch_latched_ == 1 &&
           dense_tc_ != nullptr &&
           n <= buf_rows_;
}

bool Qwen4::cuda_xn_q8p_matches(const float* x, int n, int n_in) const noexcept {
    return (prefill_q8_fuse_enabled() || cuda_agg_r_is_bf16_) && dense_tc_ != nullptr &&
           cuda_xn_q8p_epoch_ != 0 &&
           dense_tc_->q8_act_epoch() == cuda_xn_q8p_epoch_ &&
           cuda_xn_q8p_rows_ == n &&
           cuda_xn_q8p_ptr_ == x &&
           x != nullptr && n_in == n_embd_;
}

bool Qwen4::can_skip_attn_mixed_xn(const Block& B, int il, int n) const noexcept {
    if (!prefill_q8_fuse_enabled() || !dense_tc_ || recording_ || draft_graph_rec_ || opt_.dump ||
        rows_of_ || in_step_ || in_co_read_ || halves_ || n < 128) {
        return false;
    }
    if (strata::kernels::cvec().covers(il)) return false;
    if (df2_ && df2_tap_block_input_ && il >= 0 && il < (int) df2_tap_slot_.size() &&
        df2_tap_slot_[(size_t) il] >= 0) {
        return false;
    }
    if (dmtp_ && il >= 0 && il < (int) dmtp_next_tap_slot_.size() &&
        dmtp_next_tap_slot_[(size_t) il] >= 0) {
        return false;
    }
    auto q8p_ok = [&](const Dev& d) noexcept {
        return d.p != nullptr && d.type == prefill_q8::kTypeQ8Planes &&
               d.n_in == n_embd_ && d.n_out >= 32 &&
               ((reinterpret_cast<uintptr_t>(d.p) & 15u) == 0u) &&
               dense_tc_->has_pretransposed_scale(d.p);
    };
    if (B.gdn) {
        const bool qkv_ok = B.wqkv_gate.p ? q8p_ok(B.wqkv_gate) : (q8p_ok(B.wqkv) && q8p_ok(B.wz));
        const bool ba_ok = B.beta_alpha.p ? q8p_ok(B.beta_alpha) : (q8p_ok(B.alpha) && q8p_ok(B.beta));
        return qkv_ok && ba_ok;
    }
    if (!q8p_ok(B.wq) || !q8p_ok(B.wk) || !q8p_ok(B.wv)) return false;
    if (B.idx_block > 0 && (!q8p_ok(B.idx_q_proj) || !q8p_ok(B.idx_k_proj))) return false;
    return true;
}

bool Qwen4::cuda_agg_bf16_r_supported(bool for_piece_plan) const noexcept {
    if (!cuda_detail::active_cuda_tier_defaults().cuda_agg_bf16_r) return false;
    if (prefill_bf16_act_explicit_off()) return false;
    if (opt_.dump || split_ || next_ != nullptr || Engine::pass_ != nullptr || loop_on() || snap_bits_) return false;
    if (recording_ || draft_graph_rec_ || halves_ || rows_of_ != nullptr) return false;
    if (hc_ != 4 || n_embd_ != 2048 || hc_lr_ != 256 || hc_dim_ != 8192) return false;
    if (n_layer_ < 2 || !images_.empty() || hc_fp8_active()) return false;
    if (gr_norm_q8_fused_explicit_off() || gr_up_scratch_latched_ != 1) return false;
    if (!dense_tc_ || !DenseTc::enabled() || !prefill_q8::q8_tc_enabled()) return false;
    if (custom_moe_in_head() || strata::kernels::cvec().loaded()) return false;
    if (rows_ <= 0 || n_used_ <= 0 || n_ff_exp_ <= 0) return false;
    if (for_piece_plan) {
        const size_t gu_floats = (size_t) rows_ * (size_t) n_used_ * 2u * (size_t) n_ff_exp_;
        return gu_floats >= (size_t) rows_ * (size_t) hc_dim_;
    }
    if (!gr_gate_ || !gr_inv_ || !gr_lob_ || !gr_wup_ || !gr_lo_) return false;
    if (!gu_ || prompt_lent_ || work_lent_) return false;
    const size_t gu_cap_rows = prompt_lends_ ? (size_t) std::max(0, prompt_cap_rows_) : (size_t) std::max(0, rows_);
    const size_t need_rows = (size_t) std::max({0, rows_, buf_rows_});
    if (gu_cap_rows == 0 || need_rows == 0) return false;
    const size_t gu_floats = gu_cap_rows * (size_t) n_used_ * 2u * (size_t) n_ff_exp_;
    if (gu_floats < need_rows * (size_t) hc_dim_) return false;
    if ((reinterpret_cast<uintptr_t>(gu_) & 15u) != 0u) return false;
    return true;
}

void Qwen4::agg_bf16_pack_from_f32(const float* f32_src, float* bf16_slot, int rows) {
    if (rows <= 0) return;
    q4_f32_to_bf16(f32_src, reinterpret_cast<uint16_t*>(bf16_slot), (size_t) rows * (size_t) hc_dim_, st_);
}

void Qwen4::agg_bf16_unpack_to_f32(const float* bf16_slot, float* f32_dst, int rows) {
    if (rows <= 0) return;
    q4_bf16_to_f32(bf16_slot, f32_dst, (size_t) rows * (size_t) hc_dim_, st_);
}

bool Qwen4::agg_bf16_layer_head_eligible(const Layer& L, const Block& B, int n, bool deferred, bool deferred_mc,
                                         const float* deferred_inj) const noexcept {
    if (deferred_mc || n < 128 || n > buf_rows_ || !L.moe || !batched(L, n)) return false;
    if (recording_ || draft_graph_rec_ || opt_.dump || split_ || loop_on() || hc_fp8_active()) return false;
    if (!q4_cuda_gr_prefill_opt_enabled() || mmq_ == nullptr || n < moe_stage_min_rows()) return false;
    if (!dense_tc_ || !DenseTc::enabled() || !prefill_q8::q8_tc_enabled()) return false;
    if (hc_ != 4 || n_embd_ != 2048 || hc_lr_ != 256 || hc_dim_ != 8192) return false;
    const auto a16 = [](const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    const auto a8 = [](const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; };
    if (!r_ || !a16(r_) || !xn_ || !a8(xn_) || !ao_ || !a16(ao_)) return false;
    if (!gr_inv_ || !a16(gr_inv_) || !gr_lob_ || !a16(gr_lob_) || !gr_wup_ || !a16(gr_wup_) || !gr_lo_) return false;
    if (!gr_inj_attn_ || !gr_inj_ffn_) return false;
    if (deferred && (!fo_ || !a16(fo_) || !deferred_inj)) return false;

    auto gr_ok = [&](const GrWeights& w, const float* out_inj) noexcept -> bool {
        if (!w.norm.p || !a16(w.norm.p) || w.up.type == hc_fp8::kTypeHcFp8) return false;
        if (!gr_up_tc_ready(w, n)) return false;
        const bool has_merged = (w.down_inject.p != nullptr);
        const Dev& w_first = has_merged ? w.down_inject : w.down;
        if (!w_first.p) return false;
        const bool has_inj = (!has_merged && w.inject.p != nullptr && out_inj != nullptr);
        if (has_merged) {
            if (!gr_lo_inj_ || w.down_inject.n_out != hc_lr_ + hc_) return false;
        } else {
            if (w.down.n_out != hc_lr_) return false;
            if (has_inj && w.inject.n_out != hc_) return false;
        }
        const bool q_first = (mat_uses_q8_1(w_first, n) || gr_planes_mma_active_for(w, n)) && (n_embd_ % 32 == 0);
        const GrNormQ8Eligibility elig{
            /*opt_in=*/true,
            /*gr_up_fusable=*/true,
            /*q_first=*/q_first,
            /*n=*/n,
            /*n_embd=*/n_embd_,
            /*hc=*/hc_,
            /*merged_down_inject=*/has_merged,
            /*w_first_type=*/(int) w_first.type,
            /*w_first_scale=*/w_first.scale,
            /*w_first_n_in=*/w_first.n_in,
            /*w_first_n_out=*/w_first.n_out,
            /*has_inject=*/has_inj,
            /*inject_type=*/has_inj ? (int) w.inject.type : 0,
            /*inject_scale=*/has_inj ? w.inject.scale : 0.0f,
            /*inject_n_in=*/has_inj ? w.inject.n_in : 0,
            /*inject_n_out=*/has_inj ? w.inject.n_out : 0,
        };
        if (!gr_norm_q8_fused_eligible(elig)) return false;
        if (w_first.type == prefill_q8::kTypeQ8Planes && !a16(w_first.p)) return false;
        if (has_inj && w.inject.type == prefill_q8::kTypeQ8Planes && !a16(w.inject.p)) return false;
        return true;
    };
    return gr_ok(B.hc_attn, gr_inj_attn_) && gr_ok(B.hc_ffn, gr_inj_ffn_);
}

void Qwen4::agg_bf16_ple(Block& B, int n) {
    float* const saved_r = r_;
    agg_bf16_unpack_to_f32(saved_r, gu_, n);
    r_ = gu_;
    cuda_agg_r_is_bf16_ = false;
    struct PleRestore {
        Qwen4& q;
        float* saved;
        ~PleRestore() noexcept {
            q.r_ = saved;
            q.cuda_agg_r_is_bf16_ = true;
        }
    } restore{*this, saved_r};
    ple(B, n);
    agg_bf16_pack_from_f32(gu_, saved_r, n);
}

void Qwen4::agg_bf16_fallback_gr_read(const GrWeights& w, const float* r_in, float* out_mixed, void* out_xq,
                                      float* out_inj, int n, bool emit_xn_q8p, bool skip_mixed, bool emit_xn_bf16) {
    flush_cuda_r_bf16();
    flush_cuda_ao_bf16();
    agg_bf16_unpack_to_f32(r_in, gu_, n);
    float* const saved_r = r_;
    if (r_ == r_in) r_ = gu_;
    cuda_agg_r_is_bf16_ = false;
    struct Guard {
        Qwen4& q;
        float* sr;
        ~Guard() noexcept {
            q.r_ = sr;
            q.cuda_agg_r_is_bf16_ = true;
        }
    } g{*this, saved_r};
    gr_read(w, gu_, out_mixed, out_xq, out_inj, n, nullptr, false, emit_xn_q8p, skip_mixed, emit_xn_bf16);
    flush_cuda_r_bf16();
}

void Qwen4::agg_bf16_fallback_gr_read_after_write(const GrWeights& w, float* r_io, const float* block_out,
                                                  const float* prev_inj, float* out_mixed, void* out_xq,
                                                  float* out_inj, int n, bool emit_xn_q8p, bool skip_mixed,
                                                  bool emit_xn_bf16) {
    flush_cuda_r_bf16();
    flush_cuda_ao_bf16();
    agg_bf16_unpack_to_f32(r_io, gu_, n);
    float* const saved_r = r_;
    if (r_ == r_io) r_ = gu_;
    cuda_agg_r_is_bf16_ = false;
    struct Guard {
        Qwen4& q;
        float* sr;
        ~Guard() noexcept {
            q.r_ = sr;
            q.cuda_agg_r_is_bf16_ = true;
        }
    } g{*this, saved_r};
    gr_read_after_write(w, gu_, block_out, prev_inj, out_mixed, out_xq, out_inj, n, nullptr, nullptr,
                        emit_xn_q8p, skip_mixed, emit_xn_bf16);
    flush_cuda_r_bf16();
    agg_bf16_pack_from_f32(gu_, r_io, n);
}

size_t Qwen4::cuda_agg_wup_cache_need_bytes() const noexcept {
    return CudaAggWupCache::planned_bytes(prefill_bf16_act_enabled(), gr_up_scratch_latched_ == 1, opt_.dump, hc_,
                                          hc_dim_, hc_lr_, hc_fp8_active());
}

bool Qwen4::cuda_agg_bf16_xn_ready(const Layer& L) const noexcept {
    return cuda_agg_direct_quant_active_ && !recording_ && !draft_graph_rec_ && !opt_.dump &&
           Mmq::supports_quantize_bf16_slice((int) L.gu_type, n_embd_);
}

bool Qwen4::cuda_ffn_can_emit_xn_bf16(const Layer& L, const Block& B, int il, int n) const noexcept {
    return can_use_prefill_bf16_act(il, n) && L.moe && batched(L, n) &&
           (!agg_layer_head_ || cuda_agg_bf16_xn_ready(L)) &&
           L.gate_inp.p && L.gate_inp.type == kTypeBF16 && L.gate_inp.scale == 1.0f &&
           L.gate_inp.n_in == n_embd_ && (L.gate_inp.n_in % 8) == 0 &&
           B.sh_gate_inp.p && B.sh_gate_inp.type == kTypeBF16 && B.sh_gate_inp.scale == 1.0f &&
           B.sh_gate_inp.n_in == n_embd_ && B.sh_gate_inp.n_out == 1 &&
           ((reinterpret_cast<uintptr_t>(xn_) & 15u) == 0u);
}

void Qwen4::finish_layer_head_cuda_bf16(const Layer& L) {
    if (!L.moe) {
        if (cuda_r_bf16_live_ || cuda_ao_bf16_live_ || cuda_xn_bf16_live_) flush_cuda_bf16_all();
        return;
    }
    if (agg_layer_head_) {
        if (cuda_agg_bf16_xn_ready(L)) {
            if (cuda_r_bf16_live_) flush_cuda_r_bf16();
            if (cuda_ao_bf16_live_) flush_cuda_ao_bf16();
        } else if (cuda_r_bf16_live_ || cuda_ao_bf16_live_ || cuda_xn_bf16_live_) {
            flush_cuda_bf16_all();
        }
    }
}

uint16_t* Qwen4::resolve_gr_wup_bf16(const Dev& w_up) {
    if (w_up.type == kTypeBF16) {
        return (w_up.p != nullptr && (reinterpret_cast<uintptr_t>(w_up.p) & 15u) == 0u)
                   ? reinterpret_cast<uint16_t*>(const_cast<void*>(w_up.p))
                   : nullptr;
    }
    auto dequant_into = [&](uint16_t* dst) -> bool {
        if (w_up.type == prefill_q8::kTypeQ8Planes) {
            return prefill_q8::dequant_planes_to_bf16(w_up.p, hc_dim_, hc_lr_, dst, st_);
        }
        strata::kernels::dequant_bf16((int) w_up.type, w_up.p, 0, hc_dim_, hc_lr_, dst, st_);
        return true;
    };
    const size_t slot_b = CudaAggWupCache::slot_stride_bytes(hc_dim_, hc_lr_);
    if (prefill_bf16_act_enabled() && !recording_ && !draft_graph_rec_ && !opt_.dump &&
        w_up.type != hc_fp8::kTypeHcFp8 &&
        cuda_agg_wup_cache_.bind(cuda_agg_wup_cache_ptr(), cuda_agg_wup_cache_bytes(), slot_b)) {
        if (uint16_t* hit = cuda_agg_wup_cache_.find(w_up.p, (uint32_t) w_up.type, hc_dim_, hc_lr_)) {
            return hit;
        }
        if (uint16_t* const dst = cuda_agg_wup_cache_.prepare_miss()) {
            if (!dequant_into(dst)) return nullptr;
            return cuda_agg_wup_cache_.commit_miss(w_up.p, (uint32_t) w_up.type, hc_dim_, hc_lr_);
        }
    }
    if (!gr_wup_) return nullptr;
    return dequant_into(gr_wup_) ? gr_wup_ : nullptr;
}

#endif

}  // namespace strata::poly
