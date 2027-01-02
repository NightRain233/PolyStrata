// src/poly/qwen4_solo_tree16_presubmit.cpp - Qwen4 orchestration for Track 1 Stage 1 (T1) and
// Stage 2 (T2): bidirectional pure public Metal 4 cross-queue pre-submit for solo Tree16
// (Greedy T<=0 and Residual Leviathan T>0).
#include "qwen4.hpp"
#include "phase_prof.hpp"
#include "runtime.hpp"
#include "solo_tree16_leviathan.hpp"

#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "../../metal/src/poly/solo_tree16_presubmit.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {

#if defined(STRATA_GPU_METAL)

void Qwen4::clear_fused_draft() {
    fused_draft_ready_ = false;
    discard_solo_tree16_presubmit();
}

void Qwen4::sync_solo_tree16_keep_if_inflight() noexcept {
    for (int s = 0; s < 2; ++s) {
        if (solo_t16_ps_.slot_inflight[s] && solo_t16_ps_.ev_keep_done[s]) {
            (void) cudaEventSynchronize((cudaEvent_t) solo_t16_ps_.ev_keep_done[s]);
            solo_t16_ps_.slot_inflight[s] = false;
        }
    }
}

void Qwen4::clear_armed_solo_tree16_presubmit() noexcept {
    solo_t16_ps_.armed = false;
}

void Qwen4::discard_solo_tree16_presubmit() noexcept {
    solo_t16_ps_.armed = false;
    solo_t16_ps_.launched = false;
    solo_t16_ps_.draft_launched = false;
    solo_t16_ps_.draft_ready = false;
    sync_solo_tree16_keep_if_inflight();
    if (df2_) df2_->discard_solo_presubmit();
}

bool Qwen4::ensure_solo_tree16_presubmit_resources() {
    for (int s = 0; s < 2; ++s) {
        if (!solo_t16_ps_.d_req[s]) {
            solo_t16_ps_.d_req[s] = dmalloc(sizeof(SoloTree16VerifyReq), "solo tree16 presubmit req");
        }
        if (!solo_t16_ps_.d_out[s]) {
            solo_t16_ps_.d_out[s] = dmalloc(sizeof(SoloTree16GpuVerOut), "solo tree16 presubmit out");
        }
        if (!solo_t16_ps_.d_stage_req[s]) {
            solo_t16_ps_.d_stage_req[s] = dmalloc(sizeof(SoloTree16StageReq), "solo tree16 stage req");
        }
        if (!solo_t16_ps_.d_stage_out[s]) {
            solo_t16_ps_.d_stage_out[s] = dmalloc(sizeof(SoloTree16StageOut), "solo tree16 stage out");
        }
        auto mk_ev = [](void*& slot_ev) -> bool {
            if (slot_ev) return true;
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return false;
            slot_ev = ev;
            return true;
        };
        if (!mk_ev(solo_t16_ps_.ev_keep_done[s]) ||
            !mk_ev(solo_t16_ps_.ev_vd[s]) ||
            !mk_ev(solo_t16_ps_.ev_dv[s])) {
            return false;
        }
    }
    return true;
}

void Qwen4::enqueue_solo_tree16_keep_commits(int slot, const void* d_plan_raw) {
    const auto* d_plan = static_cast<const SoloTree16CommitPlan*>(d_plan_raw);
    refresh_gdn_ro_ptrs();
    if (d_kv_compact_ && kv_compact_count_ > 0) refresh_kv_compact_table();
    poly_a10_solo_t16_gdn_commit_all_layers(d_gdn_ro_, gdn_ro_count_, s_dim_, v_heads_, k_heads_, d_plan, st_,
                                            gdn_state_bf16_);
    if (has_ple_ && runs(ple_layer_) && ple_ro_in_) {
        poly_a10_solo_t16_ple_hist_commit(ple_ro_in_, blocks_[(size_t) ple_layer_].ple_hist, hc_dim_, ple_conv_k_,
                                          ple_dil_, d_plan, st_);
    }
    if (d_kv_compact_ && kv_compact_count_ > 0) {
        const int kv_mode = nvfp4_kv()
                                ? 2
                                : (opt_.kv_format == KvFmt::kQ4_0
                                       ? 3
                                       : ((opt_.kv_format == KvFmt::kQ8_0 || k8v4_kv()) ? 1 : 0));
        poly_a10_solo_t16_kv_compact_all_layers(d_kv_compact_, kv_compact_count_, kv_mode, n_kv_, head_dim_, kv_rs_,
                                                pos_, d_plan, st_, seq_kv_cow_pfx_len(0));
    }
    if (qsa_ro_kraw_ && qsa_ro_count_ > 0) {
        const int64_t turn0 = turn(pos_);
        const int32_t pfx_b = (int32_t) seq_kv_cow_pfx_blocks(0);
        for (CacheSlot& S : slots_) {
            if (S.qsa_ro_idx < 0 || !runs(S.il) || S.il >= n_layer_) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (B.idx_block <= 0) continue;
            float* kraw_src = qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_;
            poly_a10_solo_t16_idx_commit(kraw_src, static_cast<const float*>(B.idx_k_norm.p), S.idx_raw_ring,
                                         idx_pool_ptr(S), idx_pool_fp16(), idx_dim_, B.idx_block, n_rot_, theta_scale_,
                                         rms_eps_, pos_, turn0, d_plan, st_, pfx_b);
        }
    }
    ck(cudaEventRecord((cudaEvent_t) solo_t16_ps_.ev_keep_done[slot], cs(st_)), "solo t16 ev_keep_done");
    ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "solo t16 submit cb2");
}

void Qwen4::free_solo_tree16_presubmit_resources() noexcept {
    discard_solo_tree16_presubmit();
    for (int s = 0; s < 2; ++s) {
        auto destroy_ev = [](void*& slot_ev) noexcept {
            if (slot_ev) {
                (void) cudaEventDestroy((cudaEvent_t) slot_ev);
                slot_ev = nullptr;
            }
        };
        destroy_ev(solo_t16_ps_.ev_keep_done[s]);
        destroy_ev(solo_t16_ps_.ev_vd[s]);
        destroy_ev(solo_t16_ps_.ev_dv[s]);
        auto free_buf = [&](void*& buf) noexcept {
            if (buf) {
                dfree_tracked(buf);
                buf = nullptr;
            }
        };
        free_buf(solo_t16_ps_.d_req[s]);
        free_buf(solo_t16_ps_.d_out[s]);
        free_buf(solo_t16_ps_.d_stage_req[s]);
        free_buf(solo_t16_ps_.d_stage_out[s]);
    }
}

bool Qwen4::can_arm_solo_tree16_presubmit() const {
    return metal_solo_tree16_presubmit_enabled() && bound_ == 0 && df2_ != nullptr && !in_read_;
}

bool Qwen4::has_armed_solo_tree16_presubmit() const {
    return solo_t16_ps_.armed;
}

bool Qwen4::has_solo_tree16_presubmit_draft(int32_t anchor) const {
    return solo_t16_ps_.draft_ready && bound_ == 0 && df2_ != nullptr && !in_read_ && tree16_request_allowed_ &&
           pos_ == solo_t16_ps_.draft_pos0 + solo_t16_ps_.draft_kept_n && anchor == solo_t16_ps_.draft_anchor;
}

bool Qwen4::arm_solo_tree16_presubmit(const SoloTree16PresubmitInput& in) {
    solo_t16_ps_.armed = false;
    if (!metal_solo_tree16_presubmit_enabled()) return false;
    if (bound_ != 0 || next_ || pass_ || split_ || opt_.dump || !opt_.graphs || !opt_.metal_optimize) return false;
    if (!all_cached() || basinkv_on() || kv_ring() != 0 || hostkv_on() || kv_cold_fd_ >= 0 || in_read_ ||
        df2_ring_dirty_) {
        return false;
    }
    if (!df2_ || dmtp_ || draft_ || df2_multi_on_ || !df2_->loaded() || !df2_->bound() ||
        !df2_->has_device_embed() || !df2_->landing() || !ev_df2_tap_) {
        return false;
    }
    if (in.t < 2 || in.t > PolyTreeSpec16::kMaxN || (in.mode != 0 && in.mode != 1) || in.max_emit < 1 ||
        in.n_stops < 0 || in.n_stops > 32) {
        return false;
    }
    if (!d_gdn_ro_ || gdn_ro_count_ <= 0 || s_dim_ != 128 || v_heads_ <= 0 || k_heads_ <= 0) return false;
    if (in.mode == 0) {
        if (!d_picks_ || !gpu::host_view(d_picks_)) return false;
    } else {
        if (!d_topk_ || !d_topk_part_ || in.t > d_topk_rows_ || !gpu::host_view(d_topk_) ||
            in.top_k <= 0 || in.top_k > TopKRow::kCap) {
            return false;
        }
    }
    if (has_ple_ && runs(ple_layer_)) {
        const int ple_hlen = (ple_conv_k_ - 1) * ple_dil_;
        if (!ple_ro_in_ || !blocks_[(size_t) ple_layer_].ple_hist || ple_hlen < 1 || ple_hlen > 16) return false;
    }
    if (qsa_ro_kraw_ && qsa_ro_count_ > 0) {
        if (idx_dim_ <= 0 || idx_dim_ > 256 || (idx_dim_ & 31) != 0) return false;
        for (const CacheSlot& S : slots_) {
            if (S.qsa_ro_idx < 0 || !runs(S.il) || S.il >= n_layer_) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (B.idx_block <= 0) continue;
            if (in.t > 32 - B.idx_block || !S.idx_raw_ring || !idx_pool_ptr(S) || !B.idx_k_norm.p) return false;
        }
    }
    if (df2_early_n_ != 0) return false;
    if (metal_win_batch_df2_active()) {
        ensure_df2_seqs();
        if (df2_seqs_.empty() || df2_seqs_[0].synced_pos != pos_ || df2_seqs_[0].pending_n != 0) return false;
    } else {
        if (df2_owner_seq_ != 0 || df2_synced_pos_ != pos_ || df2_pending_n_ != 0) return false;
    }
    if (!df2_->config().use_sliding_window && pos_ + in.t > DFlash2Drafter::kRing) return false;

    DFlash2Drafter::SoloMetaLayout ml{};
    if (!df2_->solo_meta_layout(ml) || !df2_->device_meta() || ml.meta_half < 1 || ml.meta_half > 16 ||
        ml.total_ints < ml.tok_off + ml.meta_half || ml.total_ints > 64) {
        return false;
    }
    const int n_ctx = std::min(in.t, ml.meta_half);
    if (n_ctx < 1 || n_ctx > ml.meta_half) return false;

    // Configure DFlash2 selector mode to match what next step's guess_block() expects.
    const bool want_tree16_next = (in.mode == 0) && tree16_request_allowed_ && tree16_verify_active(tree16_max_nodes_);
    const int max_win = std::max(opt_.window, want_tree16_next ? tree16_max_nodes_ : 0);
    const int room_next = (int) std::min<int64_t>(max_win - 1, opt_.max_context - (pos_ + in.t) - 1);
    const int nd_next = std::min(room_next, df2_->block_size() - 1);
    if (nd_next < 2) return false;
    if (df2_->tree_mode()) df2_->set_tree_mode(false);
    if (want_tree16_next != df2_->tree16_mode()) {
        df2_->set_tree16_mode(want_tree16_next, tree16_max_nodes_, tree16_temp_, tree16_decay_, tree16_width_,
                              tree16_width_d0_, tree16_width_d1_, tree16_width_d2_, tree16_off_spine_permille_);
    }
    if (nd_next != df2_->max_drafts()) df2_->set_max_drafts(nd_next);

    if (!solo_tree16_presubmit_ready(gdn_state_bf16_)) return false;

    std::string err;
    if (!df2_->prepare_solo_presubmit_graph(df2_->landing(), n_ctx, err)) return false;
    if (!ensure_solo_tree16_presubmit_resources()) return false;

    const int slot = static_cast<int>(solo_t16_ps_.gen & 1u);
    if (solo_t16_ps_.slot_inflight[slot]) {
        ck(cudaEventSynchronize((cudaEvent_t) solo_t16_ps_.ev_keep_done[slot]), "solo t16 slot keep sync");
        solo_t16_ps_.slot_inflight[slot] = false;
    }

    auto* req_hv = static_cast<SoloTree16VerifyReq*>(gpu::host_view(solo_t16_ps_.d_req[slot]));
    auto* out_hv = static_cast<SoloTree16GpuVerOut*>(gpu::host_view(solo_t16_ps_.d_out[slot]));
    if (!req_hv || !out_hv) return false;

    out_hv->plan.kept_n = 0;
    out_hv->plan.flags = 0u;
    req_hv->pos0 = pos_;
    req_hv->t = in.t;
    req_hv->mode = in.mode;
    req_hv->n_vocab = n_vocab_;
    req_hv->top_k = in.top_k;
    req_hv->temperature = in.temperature;
    req_hv->top_p = in.top_p;
    req_hv->min_p = in.min_p;
    req_hv->max_emit = in.max_emit;
    req_hv->epoch = ml.epoch;
    req_hv->mask_tok = ml.mask_tok;
    req_hv->meta_half = ml.meta_half;
    req_hv->meta_blk_off = ml.blk_off;
    req_hv->meta_anc_off = ml.anc_off;
    req_hv->meta_tok_off = ml.tok_off;
    req_hv->meta_total_ints = ml.total_ints;
    req_hv->n_stops = in.n_stops;
    for (int i = 0; i < in.n_stops; ++i) req_hv->stop_toks[i] = in.stop_toks[i];
    for (int i = 0; i < in.t; ++i) {
        req_hv->win_tok[i] = in.win_tok[i];
        req_hv->parent[i] = in.parent[i];
    }
    if (in.mode == 1) {
        for (int i = 0; i < in.t; ++i) {
            const int qn = std::clamp(in.q_n[i], 0, 16);
            req_hv->q_n[i] = qn;
            for (int k = 0; k < qn; ++k) {
                req_hv->q_ids[i][k] = in.q_ids[i][k];
                req_hv->q_p[i][k] = in.q_p[i][k];
            }
        }
        const int n_draws = std::min(32, in.t + 2);
        std::memcpy(req_hv->u_hi, in.u_hi, (size_t) n_draws * sizeof(float));
        std::memcpy(req_hv->u_lo, in.u_lo, (size_t) n_draws * sizeof(float));
    }

    solo_t16_ps_.armed = true;
    solo_t16_ps_.armed_slot = slot;
    solo_t16_ps_.armed_t = in.t;
    solo_t16_ps_.armed_n_ctx = n_ctx;
    solo_t16_ps_.armed_mode = in.mode;
    solo_t16_ps_.armed_pos0 = pos_;
    return true;
}

bool Qwen4::launch_armed_solo_tree16_presubmit(const int32_t* tokens, int t, bool picks, bool use_topk) {
    (void) tokens;
    if (!solo_t16_ps_.armed) return false;
    solo_t16_ps_.armed = false;
    if (bound_ != 0 || t != solo_t16_ps_.armed_t || pos_ != solo_t16_ps_.armed_pos0) return false;
    const int mode = solo_t16_ps_.armed_mode;
    if ((mode == 0 && !picks) || (mode == 1 && !use_topk)) return false;

    const int slot = solo_t16_ps_.armed_slot;
    const int n_ctx = solo_t16_ps_.armed_n_ctx;
    auto* d_req = static_cast<const SoloTree16VerifyReq*>(solo_t16_ps_.d_req[slot]);
    auto* d_out = static_cast<SoloTree16GpuVerOut*>(solo_t16_ps_.d_out[slot]);
    const auto* d_plan = &d_out->plan;

    DFlash2Drafter::SoloMetaLayout ml{};
    if (!df2_ || !df2_->solo_meta_layout(ml) || !df2_->device_meta()) return false;

    // 1. GPU verify + d_meta staging on st_ (fast_math=false).
    poly_a10_solo_tree16_verify_and_stage(d_req, mode == 0 ? d_picks_ : nullptr, mode == 1 ? d_topk_ : nullptr,
                                          d_out, df2_->device_meta(), ml.total_ints, t, st_);

    // 2. Device-indirect df2_->landing() tap compaction on st_ (early-returns on fallback or identity path).
    poly_a10_solo_t16_compact_rows_f32(df2_->landing(), (size_t) df2_->n_taps() * (size_t) n_embd_, d_plan, st_);

    // 3. Record ev_vd[slot] on st_ and immediately submit CB #1 to Metal 4 command queue.
    ck(cudaEventRecord((cudaEvent_t) solo_t16_ps_.ev_vd[slot], cs(st_)), "solo t16 ev_vd");
    ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "solo t16 submit cb1");

    // 4. Pure public Metal 4 cross-queue handoff: q_cs waits ev_vd[slot], launches fused_exec[n_ctx], and submits.
    std::string derr;
    const bool draft_ok =
        df2_->launch_solo_presubmit_after_event(solo_t16_ps_.ev_vd[slot], df2_->landing(), n_ctx, pos_, derr);

    // 5. Enqueue the 4 remaining device-indirect solo commit kernels on st_ (CB #2), overlapped with q_cs!
    enqueue_solo_tree16_keep_commits(slot, d_plan);

    // 6. Wait ONLY ev_vd[slot] (CB #1). CB #2 (4 commit kernels on st_) and DFlash2 draft on q_cs continue in parallel.
    ck(cudaEventSynchronize((cudaEvent_t) solo_t16_ps_.ev_vd[slot]), "solo t16 ev_vd sync");

    solo_t16_ps_.slot_inflight[slot] = true;
    solo_t16_ps_.launched = true;
    solo_t16_ps_.launched_slot = slot;
    solo_t16_ps_.launched_t = t;
    solo_t16_ps_.launched_mode = mode;
    solo_t16_ps_.launched_pos0 = pos_;
    solo_t16_ps_.draft_launched = draft_ok;
    ++solo_t16_ps_.gen;
    return true;
}

bool Qwen4::consume_solo_tree16_presubmit(SoloTree16PresubmitResult& out) {
    if (!solo_t16_ps_.launched) return false;
    const int slot = solo_t16_ps_.launched_slot;
    const int t = solo_t16_ps_.launched_t;
    const int mode = solo_t16_ps_.launched_mode;
    const auto* gout = static_cast<const SoloTree16GpuVerOut*>(gpu::host_view(solo_t16_ps_.d_out[slot]));
    const bool cert = (gout != nullptr && gout->plan.kept_n >= 1 && gout->plan.kept_n <= t &&
                       (gout->plan.flags & 1u) != 0u);
    if (!cert) {
        if (solo_t16_ps_.slot_inflight[slot] && solo_t16_ps_.ev_keep_done[slot]) {
            ck(cudaEventSynchronize((cudaEvent_t) solo_t16_ps_.ev_keep_done[slot]), "solo t16 fallback keep sync");
            solo_t16_ps_.slot_inflight[slot] = false;
        }
        if (solo_t16_ps_.draft_launched && df2_) df2_->discard_solo_presubmit();
        solo_t16_ps_.launched = false;
        solo_t16_ps_.draft_launched = false;
        solo_t16_ps_.draft_ready = false;
        if (mode == 0 && d_picks_) {
            if (const void* hv = gpu::host_view(d_picks_)) {
                std::memcpy(h_picks_, hv, (size_t) t * sizeof(Likeliest));
            }
        } else if (mode == 1 && d_topk_) {
            if (const void* hv = gpu::host_view(d_topk_)) {
                std::memcpy(h_topk_, hv, (size_t) t * sizeof(TopKRow));
            }
        }
        return false;
    }

    out = SoloTree16PresubmitResult{};
    out.kept_n = gout->plan.kept_n;
    out.next_token = gout->next_token;
    out.right = gout->right;
    out.rng_draws = gout->rng_draws;
    for (int i = 0; i < out.kept_n; ++i) {
        out.cpath.idx[i] = gout->cpath_idx[i];
        out.acc_toks[i] = gout->acc_toks[i];
    }
    solo_t16_ps_.draft_ready = solo_t16_ps_.draft_launched;
    solo_t16_ps_.draft_pos0 = solo_t16_ps_.launched_pos0;
    solo_t16_ps_.draft_kept_n = out.kept_n;
    solo_t16_ps_.draft_anchor = out.next_token;
    return true;
}

void Qwen4::finalize_solo_tree16_presubmit_keep(int kept_n, const PolyCommitPath& path, bool ending_request) {
    if (!solo_t16_ps_.launched) return;
    const int slot = solo_t16_ps_.launched_slot;
    const bool draft_launched = solo_t16_ps_.draft_launched;
    const int64_t pos0 = solo_t16_ps_.launched_pos0;
    solo_t16_ps_.launched = false;
    solo_t16_ps_.draft_launched = false;

    if (has_ple_ && runs(ple_layer_) && ple_ro_in_) {
        auto& rg = ple_ring_[(size_t) bound_];
        for (int step = 0; step < kept_n; ++step) {
            rg[(size_t) ((pos_ + step) & (kPleRing - 1))] = win_tok_[(int) path.idx[step]];
        }
    }

    const int prev_win = win_;
    win_tree_verify_ = false;
    win_tree16_verify_ = false;
    win_ro_verify_ = false;
    if (kept_n < prev_win) on_keep_truncate(pos_ + kept_n, kept_n, prev_win);

    last_kept_tokens_ = kept_n;
    async_rank_last_written_ = kept_n;

    if (df2_) {
        if (ending_request) {
            solo_t16_ps_.draft_ready = false;
            if (draft_launched) {
                df2_->mark_solo_presubmit_committed(pos0, kept_n);
                std::string err;
                if (df2_->finish_solo_presubmit(pos0, kept_n, nullptr, nullptr, err)) {
                    if (metal_win_batch_df2_active()) {
                        ensure_df2_seqs();
                        clear_df2_seq_pending(df2_seqs_[0]);
                        df2_seqs_[0].synced_pos = pos0 + kept_n;
                        df2_seqs_[0].warm_tokens += kept_n;
                    } else {
                        df2_pending_n_ = 0;
                        df2_early_n_ = 0;
                        df2_synced_pos_ = pos0 + kept_n;
                        df2_warm_tokens_ += kept_n;
                    }
                } else {
                    df2_->discard_solo_presubmit();
                    df2_->reset_slot(0);
                    df2_->reset_slice_tier(0);
                    if (metal_win_batch_df2_active()) {
                        ensure_df2_seqs();
                        df2_seqs_[0] = Df2SeqState{};
                    } else {
                        df2_synced_pos_ = -1;
                        df2_warm_tokens_ = 0;
                    }
                }
            } else {
                if (metal_win_batch_df2_active()) {
                    ensure_df2_seqs();
                    Df2SeqState& st = df2_seqs_[0];
                    clear_df2_seq_pending(st);
                    st.pending_pos0 = pos0;
                    st.pending_n = kept_n;
                    st.synced_pos = pos0 + kept_n;
                    st.warm_tokens += kept_n;
                } else {
                    df2_pending_pos0_ = pos0;
                    df2_pending_n_ = kept_n;
                    df2_synced_pos_ = pos0 + kept_n;
                    df2_warm_tokens_ += kept_n;
                }
            }
        } else if (draft_launched) {
            df2_->mark_solo_presubmit_committed(pos0, kept_n);
            if (metal_win_batch_df2_active()) {
                ensure_df2_seqs();
                clear_df2_seq_pending(df2_seqs_[0]);
                df2_seqs_[0].synced_pos = pos0 + kept_n;
                df2_seqs_[0].warm_tokens += kept_n;
            } else {
                df2_pending_n_ = 0;
                df2_early_n_ = 0;
                df2_synced_pos_ = pos0 + kept_n;
                df2_warm_tokens_ += kept_n;
            }
        } else {
            if (metal_win_batch_df2_active()) {
                ensure_df2_seqs();
                Df2SeqState& st = df2_seqs_[0];
                clear_df2_seq_pending(st);
                st.pending_pos0 = pos0;
                st.pending_n = kept_n;
                st.synced_pos = pos0 + kept_n;
                st.warm_tokens += kept_n;
            } else {
                df2_pending_pos0_ = pos0;
                df2_pending_n_ = kept_n;
                df2_synced_pos_ = pos0 + kept_n;
                df2_warm_tokens_ += kept_n;
            }
        }
    }

    if (ending_request && solo_t16_ps_.slot_inflight[slot] && solo_t16_ps_.ev_keep_done[slot]) {
        ck(cudaEventSynchronize((cudaEvent_t) solo_t16_ps_.ev_keep_done[slot]), "solo t16 end keep sync");
        solo_t16_ps_.slot_inflight[slot] = false;
    }

    pos_ += kept_n;
    if (!draft_) draft_pos_ = pos_;
    stats_.tokens += kept_n;
    win_ = 0;
    full_graph_synced_ = !ending_request;
}

bool Qwen4::finish_solo_tree16_presubmit_draft() {
    if (!has_solo_tree16_presubmit_draft(solo_t16_ps_.draft_anchor)) {
        discard_solo_tree16_presubmit();
        return false;
    }
    solo_t16_ps_.draft_ready = false;
    int32_t toks[PolyTreeSpec16::kMaxN] = {};
    float probs[PolyTreeSpec16::kMaxN] = {};
    std::string err;
    if (!df2_->finish_solo_presubmit(solo_t16_ps_.draft_pos0, solo_t16_ps_.draft_kept_n, toks, probs, err)) {
        sync_solo_tree16_keep_if_inflight();
        block_n_ = 0;
        throw std::runtime_error("DFlash2 solo Tree16 pre-submit draft finish failed: " + err);
    }
    sync_solo_tree16_keep_if_inflight();
    const bool eff_tree16 = df2_->tree16_mode();
    const int max_win = std::max(opt_.window, eff_tree16 ? tree16_max_nodes_ : 0);
    const int room = (int) std::min<int64_t>(max_win - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    const PolyTreeSpec16* ts16 = eff_tree16 ? df2_->last_tree16() : nullptr;
    const int out_n = ts16 ? std::clamp((int) ts16->n - 1, 0, max_win - 1) : std::min(room, nd);
    // P2-1: observe anchor strictly once upon real non-empty consumption (avoid double-count if out_n == 0 falls back).
    if (out_n > 0) df2_->observe_anchor_token(0, solo_t16_ps_.draft_anchor);
    for (int i = 0; i < out_n; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = out_n;
    return out_n > 0;
}

SoloTree16T2Status Qwen4::try_solo_tree16_t2_presubmit_step(const SoloTree16T2Input& in, int32_t* out_w,
                                                            float* out_probs, PolyTreeSpec16* out_tree,
                                                            SoloResidualTree16Result* out_res_tree) {
    if (!metal_solo_tree16_presubmit_enabled()) return SoloTree16T2Status::kNotEligible;
    if (!has_solo_tree16_presubmit_draft(in.anchor) || solo_t16_ps_.launched || solo_t16_ps_.armed) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (bound_ != 0 || next_ || pass_ || block_pass_ || split_ || opt_.dump || !opt_.graphs || !opt_.metal_optimize ||
        !step_seqs_.empty() || lazy_gdn_commit_.has_pending()) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (!full_graph_enabled() || !all_cached() || prompt_scratch_ || basinkv_on() || kv_ring() != 0 || hostkv_on() ||
        kv_cold_fd_ >= 0 || in_read_ || df2_ring_dirty_) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (!can_record(in.t) || bell_on(in.t) || !window_full_graph_ready() || rec_off_ > 0 || rec_short_) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (in.t < 2 || in.t > PolyTreeSpec16::kMaxN || (in.mode != 0 && in.mode != 1) || in.max_emit < 1 ||
        in.n_stops < 0 || in.n_stops > 32 || in.anchor < 0 || in.anchor >= n_vocab_) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (!out_w || !out_probs || !out_tree) return SoloTree16T2Status::kNotEligible;
    if (!tree16_verify_active(in.t) || pos_ + in.t > kv_rows_ || pos_ + in.t > opt_.max_context) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (!df2_ || dmtp_ || draft_ || df2_multi_on_ || !df2_->loaded() || !df2_->bound() ||
        !df2_->has_device_embed() || !df2_->landing()) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (!d_tree16_ || !gpu::host_view(d_tree16_) || !d_tok_embd_ || !d_tok_ids_ || !gpu::host_view(d_tok_ids_) ||
        !at_ || !gpu::host_view(at_)) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (!d_gdn_ro_ || gdn_ro_count_ <= 0 || s_dim_ != 128 || v_heads_ <= 0 || k_heads_ <= 0) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (in.mode == 0) {
        if (!in.picks || in.keep_logits || in.use_topk || !d_picks_ || !gpu::host_view(d_picks_)) {
            return SoloTree16T2Status::kNotEligible;
        }
    } else {
        if (in.picks || in.keep_logits || !in.use_topk || !tree16_residual_en_ || !d_topk_ || !d_topk_part_ ||
            in.t > d_topk_rows_ || !gpu::host_view(d_topk_) || in.top_k <= 0 || in.top_k > TopKRow::kCap ||
            !(in.temperature > 0.0f) || !std::isfinite(in.temperature) ||
            !std::isfinite(in.top_p) || !(in.top_p > 0.0f) || in.top_p > 1.0f ||
            !std::isfinite(in.min_p) || in.min_p < 0.0f || in.min_p > 1.0f ||
            !(in.res_draw_temp > 0.0f) || !std::isfinite(in.res_draw_temp)) {
            return SoloTree16T2Status::kNotEligible;
        }
    }

    const bool use_ple = has_ple_ && runs(ple_layer_);
    if (use_ple) {
        if ((ple_reader_ && ple_reader_->is_open()) || ple_inflight_) return SoloTree16T2Status::kNotEligible;
        const int ple_hlen = (ple_conv_k_ - 1) * ple_dil_;
        if (!ple_ro_in_ || !blocks_[(size_t) ple_layer_].ple_hist || ple_hlen < 1 || ple_hlen > 16 ||
            !d_ple_table_ || !d_ple_ctx_ || !gpu::host_view(d_ple_ctx_) || ple_ngram_ < 1 || ple_ngram_ > 16) {
            return SoloTree16T2Status::kNotEligible;
        }
    }
    if (qsa_ro_kraw_ && qsa_ro_count_ > 0) {
        if (idx_dim_ <= 0 || idx_dim_ > 256 || (idx_dim_ & 31) != 0) return SoloTree16T2Status::kNotEligible;
        for (const CacheSlot& S : slots_) {
            if (S.qsa_ro_idx < 0 || !runs(S.il) || S.il >= n_layer_) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (B.idx_block <= 0) continue;
            if (in.t > 32 - B.idx_block || !S.idx_raw_ring || !idx_pool_ptr(S) || !B.idx_k_norm.p) {
                return SoloTree16T2Status::kNotEligible;
            }
        }
    }
    if (df2_early_n_ != 0) return SoloTree16T2Status::kNotEligible;
    if (metal_win_batch_df2_active()) {
        ensure_df2_seqs();
        if (df2_seqs_.empty() || df2_seqs_[0].synced_pos != pos_ || df2_seqs_[0].pending_n != 0) {
            return SoloTree16T2Status::kNotEligible;
        }
    } else {
        if (df2_owner_seq_ != 0 || df2_synced_pos_ != pos_ || df2_pending_n_ != 0) {
            return SoloTree16T2Status::kNotEligible;
        }
    }
    if (!df2_->config().use_sliding_window && pos_ + in.t > DFlash2Drafter::kRing) {
        return SoloTree16T2Status::kNotEligible;
    }

    DFlash2Drafter::SoloMetaLayout ml{};
    if (!df2_->solo_meta_layout(ml) || !df2_->device_meta() || ml.meta_half < 1 || ml.meta_half > 16 ||
        ml.total_ints < ml.tok_off + ml.meta_half || ml.total_ints > 64) {
        return SoloTree16T2Status::kNotEligible;
    }
    const int n_ctx = std::min(in.t, ml.meta_half);
    if (n_ctx < 1 || n_ctx > ml.meta_half) return SoloTree16T2Status::kNotEligible;

    const bool want_tree16_next = (in.mode == 0) && tree16_request_allowed_ && tree16_verify_active(tree16_max_nodes_);
    const int max_win = std::max(opt_.window, want_tree16_next ? tree16_max_nodes_ : 0);
    const int room_next = (int) std::min<int64_t>(max_win - 1, opt_.max_context - (pos_ + in.t) - 1);
    const int nd_next = std::min(room_next, df2_->block_size() - 1);
    if (nd_next < 2) return SoloTree16T2Status::kNotEligible;
    if (df2_->tree_mode() || df2_->tree16_mode() != want_tree16_next || df2_->max_drafts() != nd_next) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (!df2_->solo_presubmit_t2_graph_ready(df2_->landing(), n_ctx, in.anchor)) {
        return SoloTree16T2Status::kNotEligible;
    }

    DFlash2Drafter::SoloPresubmitDeviceRefs drefs{};
    if (!df2_->solo_presubmit_device_refs(drefs)) return SoloTree16T2Status::kNotEligible;
    if (in.mode == 0) {
        if (!drefs.d_tree16 || !drefs.out_tok || !drefs.out_prob) return SoloTree16T2Status::kNotEligible;
    } else {
        if (!drefs.hsel || !drefs.topval || !drefs.toptok || !drefs.pred_cb || !drefs.succ_cb ||
            drefs.rank != 256 || drefs.ndraft < 2 || drefs.ndraft > 15 ||
            drefs.vocab_size <= 0 || drefs.vocab_size > n_vocab_ || in.anchor >= drefs.vocab_size) {
            return SoloTree16T2Status::kNotEligible;
        }
    }

    void* g_verify = find_cached_solo_tree16_window_graph(in.t, in.picks, in.use_topk);
    if (!g_verify) return SoloTree16T2Status::kNotEligible;
    if (!solo_tree16_presubmit_ready(gdn_state_bf16_)) return SoloTree16T2Status::kNotEligible;
    if (!ensure_solo_tree16_presubmit_resources()) return SoloTree16T2Status::kNotEligible;

    const int slot_next = static_cast<int>(solo_t16_ps_.gen & 1u);
    const int slot_prev = slot_next ^ 1;
    // Only sync slot_next (Step k-1's Keep, already finished); NEVER sync slot_prev (Step k's Keep on st_).
    if (solo_t16_ps_.slot_inflight[slot_next]) {
        ck(cudaEventSynchronize((cudaEvent_t) solo_t16_ps_.ev_keep_done[slot_next]), "solo t16 t2 prev slot sync");
        solo_t16_ps_.slot_inflight[slot_next] = false;
    }

    auto* d_req = static_cast<SoloTree16VerifyReq*>(solo_t16_ps_.d_req[slot_next]);
    auto* d_out = static_cast<SoloTree16GpuVerOut*>(solo_t16_ps_.d_out[slot_next]);
    auto* d_stage_req = static_cast<SoloTree16StageReq*>(solo_t16_ps_.d_stage_req[slot_next]);
    auto* d_stage_out = static_cast<SoloTree16StageOut*>(solo_t16_ps_.d_stage_out[slot_next]);
    auto* req_hv = static_cast<SoloTree16VerifyReq*>(gpu::host_view(d_req));
    auto* out_hv = static_cast<SoloTree16GpuVerOut*>(gpu::host_view(d_out));
    auto* sreq_hv = static_cast<SoloTree16StageReq*>(gpu::host_view(d_stage_req));
    auto* sout_hv = static_cast<SoloTree16StageOut*>(gpu::host_view(d_stage_out));
    if (!req_hv || !out_hv || !sreq_hv || !sout_hv) return SoloTree16T2Status::kNotEligible;

    sout_hv->valid = 0;
    sout_hv->t_built = 0;
    out_hv->plan.kept_n = 0;
    out_hv->plan.flags = 0u;

    sreq_hv->pos0 = pos_;
    sreq_hv->turn0 = turn(pos_);
    sreq_hv->seed = in.res_draw_seed;
    sreq_hv->counter = in.res_draw_counter;
    sreq_hv->anchor = in.anchor;
    sreq_hv->t_expected = in.t;
    sreq_hv->n_vocab = (in.mode == 1) ? static_cast<int32_t>(drefs.vocab_size) : n_vocab_;
    sreq_hv->df2_rank = drefs.rank;
    sreq_hv->df2_ndraft = drefs.ndraft;
    sreq_hv->max_width = tree16_width_;
    sreq_hv->ple_ngram = use_ple ? ple_ngram_ : 0;
    sreq_hv->ple_eos = use_ple ? ple_eos_ : 0;
    sreq_hv->depth_decay = tree16_decay_;
    sreq_hv->draw_temp = in.res_draw_temp;
    sreq_hv->df2_out_mult = drefs.out_mult;
    sreq_hv->df2_softcap = drefs.softcap;
    if (use_ple) {
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int k = 0; k < 16; ++k) {
            const int64_t pp = pos_ - 1 - k;
            sreq_hv->ple_hist_tail[k] = (pp < 0) ? -1 : rg[(size_t) (pp & (kPleRing - 1))];
        }
    } else {
        for (int k = 0; k < 16; ++k) sreq_hv->ple_hist_tail[k] = -1;
    }

    req_hv->pos0 = pos_;
    req_hv->t = in.t;
    req_hv->mode = in.mode;
    req_hv->n_vocab = n_vocab_;
    req_hv->top_k = in.top_k;
    req_hv->temperature = in.temperature;
    req_hv->top_p = in.top_p;
    req_hv->min_p = in.min_p;
    req_hv->max_emit = in.max_emit;
    req_hv->epoch = ml.epoch;
    req_hv->mask_tok = ml.mask_tok;
    req_hv->meta_half = ml.meta_half;
    req_hv->meta_blk_off = ml.blk_off;
    req_hv->meta_anc_off = ml.anc_off;
    req_hv->meta_tok_off = ml.tok_off;
    req_hv->meta_total_ints = ml.total_ints;
    req_hv->n_stops = in.n_stops;
    for (int i = 0; i < in.n_stops; ++i) req_hv->stop_toks[i] = in.stop_toks[i];
    if (in.mode == 1) {
        const int n_draws = std::min(32, in.t + 2);
        std::memcpy(req_hv->u_hi, in.u_hi, (size_t) n_draws * sizeof(float));
        std::memcpy(req_hv->u_lo, in.u_lo, (size_t) n_draws * sizeof(float));
    }

    void* q_cs = df2_->stream();
    const int64_t prev_draft_pos0 = solo_t16_ps_.draft_pos0;
    const int prev_draft_kept_n = solo_t16_ps_.draft_kept_n;
    solo_t16_ps_.draft_ready = false;

    ForegroundDecodeGuard fg_dec(*this);
    PhaseProfScope prof_scope(ProfPhase::DecodeVerify, ProfQueue::Main, in.t, !recording_);
    invalidate_last_hidden();
    st_host_srcs_idle_ = false;
    eval_picks_ = false;
    eval_picks_keep_logits_ = false;
    eval_topk_ = false;
    eval_topk_active_ = false;
    fuse_draft_ = false;
    fused_draft_ready_ = false;
    topk_active_ = false;
    if (use_ple) ple_prepared_rows_ = in.t;

    bool launch_done = false;
    struct T2AbortGuard {
        bool& done;
        void* q_cs;
        void* st;
        Qwen4* self;
        ~T2AbortGuard() noexcept {
            if (!done) {
                if (q_cs) (void) cudaStreamSynchronize(static_cast<cudaStream_t>(q_cs));
                if (st) (void) cudaStreamSynchronize(static_cast<cudaStream_t>(st));
                self->solo_t16_ps_.slot_inflight[0] = false;
                self->solo_t16_ps_.slot_inflight[1] = false;
                self->solo_t16_ps_.launched = false;
                self->solo_t16_ps_.draft_launched = false;
                self->solo_t16_ps_.draft_ready = false;
                if (self->df2_) self->df2_->discard_solo_presubmit();
                self->ple_prepared_rows_ = 0;
                self->win_ = 0;
                self->full_graph_synced_ = false;
            }
        }
    } abort_guard{launch_done, q_cs, st_, this};

    // 1. Enqueue Stage(k) directly behind in-flight Draft(k) on q_cs, record ev_dv[slot_next], and submit q_cs.
    if (in.mode == 0) {
        poly_a10_solo_t16_stage_next_greedy(
            d_stage_req, drefs.d_tree16, drefs.out_tok, drefs.out_prob,
            d_tree16_, d_tok_ids_, at_, use_ple ? d_ple_ctx_ : nullptr,
            d_req, d_stage_out, in.t, use_ple ? ple_ngram_ : 0, q_cs);
    } else {
        poly_a10_solo_t16_stage_next_residual(
            d_stage_req, drefs.hsel, drefs.topval, drefs.toptok, drefs.pred_cb, drefs.succ_cb,
            drefs.cb_q4, drefs.vocab_size, drefs.rank, drefs.ndraft,
            d_tree16_, d_tok_ids_, at_, use_ple ? d_ple_ctx_ : nullptr,
            d_req, d_stage_out, in.t, use_ple ? ple_ngram_ : 0, q_cs);
    }
    ck(cudaEventRecord((cudaEvent_t) solo_t16_ps_.ev_dv[slot_next], static_cast<cudaStream_t>(q_cs)),
       "solo t16 t2 ev_dv");
    ck(gpu::metal::submit(static_cast<gpu::Stream>(q_cs)), "solo t16 t2 submit stage");

    // 2. Async DFlash2 handoff (no host sync on q_cs; commits slot 0 CoW high_pos for Draft(k) immediately).
    if (!df2_->complete_solo_presubmit_async_handoff(prev_draft_pos0, prev_draft_kept_n)) {
        throw std::runtime_error("DFlash2 solo Tree16 T2 async handoff failed");
    }

    // 3. On st_: wait ev_dv[slot_next] -> Verify(k+1) graph -> verify_and_stage(k+1) -> compact_rows -> ev_vd -> submit.
    lock_idle_.store(false, std::memory_order_relaxed);
    kv_reach_ = std::max(kv_reach_, pos_ + in.t);
    on_seq_write(bound_, pos_ + in.t);
    qsa_solo_decode_live_ = false;
    stream_synced_for_qsa_ = false;
    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) solo_t16_ps_.ev_dv[slot_next], 0), "solo t16 t2 wait ev_dv");
    on_whole_window_graph_launch();
    launch_graph(g_verify, "solo t16 t2 full window graph");
    poly_a10_solo_tree16_verify_and_stage(
        d_req, in.mode == 0 ? d_picks_ : nullptr, in.mode == 1 ? d_topk_ : nullptr,
        d_out, df2_->device_meta(), ml.total_ints, in.t, st_);
    poly_a10_solo_t16_compact_rows_f32(
        df2_->landing(), (size_t) df2_->n_taps() * (size_t) n_embd_, &d_out->plan, st_);
    ck(cudaEventRecord((cudaEvent_t) solo_t16_ps_.ev_vd[slot_next], cs(st_)), "solo t16 t2 ev_vd");
    ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "solo t16 t2 submit cb1");

    // 4. On q_cs: enqueue Draft(k+1) waiting ev_vd[slot_next] and submit q_cs.
    std::string derr;
    const bool draft_ok =
        df2_->launch_solo_presubmit_after_event(solo_t16_ps_.ev_vd[slot_next], df2_->landing(), n_ctx, pos_, derr);

    // 5. On st_: enqueue Keep(k+1) (4 device-indirect commit kernels) + ev_keep_done[slot_next] + submit st_.
    enqueue_solo_tree16_keep_commits(slot_next, &d_out->plan);

    // 6. CPU waits ONLY ev_vd[slot_next] (skips CPU wait on Draft(k) and Stage(k) completely!).
    ck(cudaEventSynchronize((cudaEvent_t) solo_t16_ps_.ev_vd[slot_next]), "solo t16 t2 ev_vd sync");
    launch_done = true;

    // Verify(k+1) finished on st_, so Keep(k) enqueued ahead of it on st_ is guaranteed complete.
    solo_t16_ps_.slot_inflight[slot_prev] = false;
    solo_t16_ps_.slot_inflight[slot_next] = true;
    ++solo_t16_ps_.gen;

    // Rare degenerate tree from Stage(k): verify_and_stage failed closed (t=0 -> kept_n=0, 0 state mutation).
    if (sout_hv->valid == 0 || sout_hv->t_built != in.t) {
        ck(cudaEventSynchronize((cudaEvent_t) solo_t16_ps_.ev_keep_done[slot_next]), "solo t16 t2 degen keep sync");
        solo_t16_ps_.slot_inflight[slot_next] = false;
        if (draft_ok) df2_->discard_solo_presubmit();
        win_ = 0;
        full_graph_synced_ = false;
        return SoloTree16T2Status::kStageFallbackRetry;
    }

    // P2-1: observe anchor strictly once now that Draft(k) was genuinely staged and verified.
    df2_->observe_anchor_token(0, in.anchor);

    const auto* tree_hv = static_cast<const PolyTreeSpec16*>(gpu::host_view(d_tree16_));
    cur_tree16_ = *tree_hv;
    *out_tree = *tree_hv;
    for (int i = 0; i < in.t; ++i) {
        win_tok_[i] = req_hv->win_tok[i];
        out_w[i] = req_hv->win_tok[i];
        out_probs[i] = sout_hv->probs[i];
    }

    const bool cert = (out_hv->plan.kept_n >= 1 && out_hv->plan.kept_n <= in.t && (out_hv->plan.flags & 1u) != 0u);
    if (!cert && in.mode == 1 && out_res_tree != nullptr) {
        *out_res_tree = SoloResidualTree16Result{};
        out_res_tree->valid = true;
        out_res_tree->tree = *tree_hv;
        for (int b = 0; b < in.t; ++b) {
            out_res_tree->tokens[b] = req_hv->win_tok[b];
            out_res_tree->probs[b] = sout_hv->probs[b];
            const int qn = std::clamp(req_hv->q_n[b], 0, 16);
            out_res_tree->prop[b].q_n = qn;
            for (int k = 0; k < qn; ++k) {
                out_res_tree->prop[b].q_ids[k] = req_hv->q_ids[b][k];
                out_res_tree->prop[b].q_p[k] = req_hv->q_p[b][k];
            }
        }
    }

    win_ro_verify_ = true;
    win_tree_verify_ = true;
    win_tree16_verify_ = true;
    picks_ = in.picks;
    picks_has_logits_ = false;
    topk_active_ = in.use_topk;
    for (int il = lo_; il < hi_; il = next_layer(il))
        stats_.gpu_experts += layers_[(size_t) il].moe ? in.t * n_used_ : 0;
    win_ = in.t;
    full_graph_synced_ = true;

    solo_t16_ps_.launched = true;
    solo_t16_ps_.launched_slot = slot_next;
    solo_t16_ps_.launched_t = in.t;
    solo_t16_ps_.launched_mode = in.mode;
    solo_t16_ps_.launched_pos0 = pos_;
    solo_t16_ps_.draft_launched = draft_ok;
    return SoloTree16T2Status::kVerified;
}

#else

bool Qwen4::can_arm_solo_tree16_presubmit() const { return false; }
bool Qwen4::arm_solo_tree16_presubmit(const SoloTree16PresubmitInput&) { return false; }
bool Qwen4::consume_solo_tree16_presubmit(SoloTree16PresubmitResult&) { return false; }
void Qwen4::finalize_solo_tree16_presubmit_keep(int, const PolyCommitPath&, bool) {}
bool Qwen4::finish_solo_tree16_presubmit_draft() { return false; }
bool Qwen4::has_solo_tree16_presubmit_draft(int32_t) const { return false; }
SoloTree16T2Status Qwen4::try_solo_tree16_t2_presubmit_step(const SoloTree16T2Input&, int32_t*, float*,
                                                            PolyTreeSpec16*, SoloResidualTree16Result*) {
    return SoloTree16T2Status::kNotEligible;
}
void Qwen4::discard_solo_tree16_presubmit() noexcept {}
bool Qwen4::has_armed_solo_tree16_presubmit() const { return false; }
bool Qwen4::launch_armed_solo_tree16_presubmit(const int32_t*, int, bool, bool) { return false; }
void Qwen4::clear_armed_solo_tree16_presubmit() noexcept {}
void Qwen4::sync_solo_tree16_keep_if_inflight() noexcept {}

#endif  // STRATA_GPU_METAL

}  // namespace strata::poly
