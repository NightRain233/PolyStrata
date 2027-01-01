// src/poly/qwen4_solo_tree16_presubmit.cpp - Qwen4 orchestration for Track 1 Stage 1 (T1):
// solo Tree16 pure public Metal 4 cross-queue pre-submit (Greedy T<=0 and Residual Leviathan T>0).
#include "qwen4.hpp"
#include "runtime.hpp"
#include "solo_tree16_leviathan.hpp"

#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "../../metal/src/poly/solo_tree16_presubmit.hpp"
#endif

#include <algorithm>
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

void Qwen4::free_solo_tree16_presubmit_resources() noexcept {
    discard_solo_tree16_presubmit();
    for (int s = 0; s < 2; ++s) {
        if (solo_t16_ps_.ev_keep_done[s]) {
            (void) cudaEventDestroy((cudaEvent_t) solo_t16_ps_.ev_keep_done[s]);
            solo_t16_ps_.ev_keep_done[s] = nullptr;
        }
        if (solo_t16_ps_.d_req[s]) {
            dfree_tracked(solo_t16_ps_.d_req[s]);
            solo_t16_ps_.d_req[s] = nullptr;
        }
        if (solo_t16_ps_.d_out[s]) {
            dfree_tracked(solo_t16_ps_.d_out[s]);
            solo_t16_ps_.d_out[s] = nullptr;
        }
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

    for (int s = 0; s < 2; ++s) {
        if (!solo_t16_ps_.d_req[s]) {
            solo_t16_ps_.d_req[s] = dmalloc(sizeof(SoloTree16VerifyReq), "solo tree16 presubmit req");
        }
        if (!solo_t16_ps_.d_out[s]) {
            solo_t16_ps_.d_out[s] = dmalloc(sizeof(SoloTree16GpuVerOut), "solo tree16 presubmit out");
        }
        if (!solo_t16_ps_.ev_keep_done[s]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return false;
            solo_t16_ps_.ev_keep_done[s] = ev;
        }
    }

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

    // 3. Record ev_df2_tap_ on st_ and immediately submit CB #1 to Metal 4 command queue.
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "solo t16 ev_df2_tap");
    ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "solo t16 submit cb1");

    // 4. Pure public Metal 4 cross-queue handoff: q_cs waits ev_df2_tap_, launches fused_exec[n_ctx], and submits.
    std::string derr;
    const bool draft_ok =
        df2_->launch_solo_presubmit_after_event(ev_df2_tap_, df2_->landing(), n_ctx, pos_, derr);

    // 5. Refresh GDN/KV pointer tables AFTER cover(pos_ + t) has finalized KV allocations,
    //    then enqueue the 4 remaining device-indirect solo commit kernels on st_ (CB #2), overlapped with q_cs!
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

    // 6. Wait ONLY ev_df2_tap_ (CB #1). CB #2 (4 commit kernels on st_) and DFlash2 draft on q_cs continue in parallel.
    ck(cudaEventSynchronize((cudaEvent_t) ev_df2_tap_), "solo t16 ev_df2_tap sync");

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
    if (df2_) df2_->observe_anchor_token(0, out.next_token);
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
    for (int i = 0; i < out_n; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = out_n;
    return out_n > 0;
}

#else

bool Qwen4::can_arm_solo_tree16_presubmit() const { return false; }
bool Qwen4::arm_solo_tree16_presubmit(const SoloTree16PresubmitInput&) { return false; }
bool Qwen4::consume_solo_tree16_presubmit(SoloTree16PresubmitResult&) { return false; }
void Qwen4::finalize_solo_tree16_presubmit_keep(int, const PolyCommitPath&, bool) {}
bool Qwen4::finish_solo_tree16_presubmit_draft() { return false; }
bool Qwen4::has_solo_tree16_presubmit_draft(int32_t) const { return false; }
void Qwen4::discard_solo_tree16_presubmit() noexcept {}
bool Qwen4::has_armed_solo_tree16_presubmit() const { return false; }
bool Qwen4::launch_armed_solo_tree16_presubmit(const int32_t*, int, bool, bool) { return false; }
void Qwen4::clear_armed_solo_tree16_presubmit() noexcept {}
void Qwen4::sync_solo_tree16_keep_if_inflight() noexcept {}

#endif  // STRATA_GPU_METAL

}  // namespace strata::poly
