// src/poly/muse_batch_df2_metal.hpp - Opt-in Metal batched block_size=16 DFlash-2 multi-slot lifecycle
// for MuseGlimmer (delegates STRATA_METAL_MUSE_BATCH_DF2 to df2_batch_a10.hpp::metal_muse_batch_df2_enabled()).
//
// Included ONLY from engine/src/poly/muse_glimmer.cpp under `#if defined(STRATA_GPU_METAL)` so shared
// muse_glimmer.cpp stays minimal and CUDA/HIP/SYCL builds are completely untouched.
#pragma once

#if defined(STRATA_GPU_METAL)

#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/df2_batch_a10.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "batch_df2_policy.hpp"
#include "batch_leviathan_ctx.hpp"
#include "muse_glimmer.hpp"
#include "muse_state_fingerprint.hpp"
#include "phase_prof.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {
namespace muse_batch_df2_detail {

inline std::atomic<int>& metal_muse_batch_df2_max_c_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& metal_muse_batch_df2_max_r_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& metal_muse_batch_df2_max_w_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline bool muse_batch_df2_flag_on() noexcept {
    return poly::metal_muse_batch_df2_enabled();
}

inline int muse_batch_df2_max_c() noexcept {
    const int ov = metal_muse_batch_df2_max_c_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return (ov == 0) ? 0 : std::clamp(ov, 1, DFlash2Drafter::kMaxBatchSlots);
    const int env_c = poly::metal_muse_batch_df2_env_max_c();
    if (env_c > 0) return std::clamp(env_c, 1, DFlash2Drafter::kMaxBatchSlots);
    return 8;
}

inline int muse_batch_df2_max_r() noexcept {
    const int ov = metal_muse_batch_df2_max_r_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return std::clamp(ov, 16, 64);
    const int env_r = poly::metal_muse_batch_df2_env_max_r();
    if (env_r > 0) return std::clamp(env_r, 16, 64);
    return 64;
}

inline int muse_batch_df2_max_w() noexcept {
    const int ov = metal_muse_batch_df2_max_w_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return (ov == 0) ? 0 : std::clamp(ov, 1, 7);
    return 0;
}

/// Auto per-slot draft depth W(C) policy for MuseGlimmer (block_size=16) bounded by step_windows' 1..8 per-slot cap:
///   - C <= 4:    W <= 7 on non-Ultra Apple10 with Q4K wide + max_r >= 32 (R <= 32 for adaptive budget), else W <= 5
///   - C in 5..8: W <= 3  (C=8 -> R <= 32)
///   - C >= 9:    W <= min(3, max(1, max_r / C - 1))  (C=16, max_r=64 -> W=3, R=64; max_r=48 -> W=2, R=48)
inline int muse_batch_df2_auto_w(int n_active, int max_r) noexcept {
    return muse_batch_df2_auto_w_policy(
        n_active, max_r, muse_batch_df2_max_w(),
        metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo()),
        poly::metal_dense_a10_q4k_wide_enabled());
}

inline constexpr size_t kMetalCoDf2SoftKeepBytes = 0;  // 0 B persistent VRAM invariant
inline constexpr size_t kMetalCoDf2MinCapBytes = size_t(256) << 20;
inline constexpr size_t kMetalCoDf2MaxCapBytes = size_t(512) << 20;

inline std::atomic<size_t>& metal_muse_co_df2_max_bytes_override_slot() noexcept {
    static std::atomic<size_t> ov{0};
    return ov;
}

inline std::atomic<size_t>& metal_muse_co_df2_soft_keep_bytes_override_slot() noexcept {
    static std::atomic<size_t> ov{0};
    return ov;
}

inline size_t metal_muse_co_df2_soft_keep_bytes() noexcept {
    const size_t ov = metal_muse_co_df2_soft_keep_bytes_override_slot().load(std::memory_order_relaxed);
    return ov > 0 ? ov : kMetalCoDf2SoftKeepBytes;
}

inline bool metal_muse_co_df2_enabled() noexcept {
    return !metal_detail::metal_force_m3_enabled() &&
           metal_detail::metal_tier_defaults_now().muse_co_df2;
}

}  // namespace muse_batch_df2_detail

void MuseGlimmer::set_metal_batch_df2_caps_for_test(int max_c, int max_r, int max_w) noexcept {
    muse_batch_df2_detail::metal_muse_batch_df2_max_c_override_slot().store(max_c, std::memory_order_relaxed);
    muse_batch_df2_detail::metal_muse_batch_df2_max_r_override_slot().store(max_r, std::memory_order_relaxed);
    muse_batch_df2_detail::metal_muse_batch_df2_max_w_override_slot().store(max_w, std::memory_order_relaxed);
}

void MuseGlimmer::set_co_df2_max_bytes_for_test(size_t bytes) noexcept {
    muse_batch_df2_detail::metal_muse_co_df2_max_bytes_override_slot().store(bytes, std::memory_order_relaxed);
}

void MuseGlimmer::set_co_df2_soft_keep_bytes_for_test(size_t bytes) noexcept {
    muse_batch_df2_detail::metal_muse_co_df2_soft_keep_bytes_override_slot().store(
        bytes, std::memory_order_relaxed);
}

bool MuseGlimmer::supports_batch_df2() const {
    return muse_batch_df2_detail::muse_batch_df2_flag_on() &&
           muse_batch_df2_detail::muse_batch_df2_max_c() > 0 &&
           df2_ != nullptr &&
           opt_.metal_optimize &&
           !next_ && !split_ && !pass_ && !opt_.dump &&
           opt_.batch > 0 &&
           (opt_.batch + 1) <= DFlash2Drafter::kMaxBatchSlots &&
           df2_->config().block_size == 16 &&
           head_dim_ == 128;
}

bool MuseGlimmer::ro_step_verify_supported() const {
    return supports_batch_df2();
}

int MuseGlimmer::batch_window_rows_cap() const {
    return supports_batch_df2() ? muse_batch_df2_detail::muse_batch_df2_max_r() : 0;
}

int MuseGlimmer::batch_df2_max_active_seqs() const {
    return supports_batch_df2() ? muse_batch_df2_detail::muse_batch_df2_max_c() : 0;
}

void MuseGlimmer::ensure_df2_seqs() {
    const int nseq = sequences();
    if (nseq > 0 && (int) df2_seqs_.size() != nseq) {
        df2_seqs_.assign((size_t) nseq, MuseDf2SeqState{});
    }
}

void MuseGlimmer::ensure_ro_step_verify() {
    if (!ro_step_verify_supported() || !df2_) return;
    ensure_df2_seqs();
    if (!df2_batch_landing_ || df2_batch_landing_cap_ < df2_->batch_landing_rows()) {
        std::string err;
        df2_batch_landing_ = df2_->batch_landing(err);
        if (!df2_batch_landing_) {
            throw std::runtime_error("MuseGlimmer::ensure_ro_step_verify: " + err);
        }
        df2_batch_landing_cap_ = df2_->batch_landing_rows();
    }
}

void MuseGlimmer::commit_ro_step_verify(const int*, const int32_t*, const int*, const int*,
                                        const int64_t*, const int*, int, const PolyCommitPath*) {
    // MuseGlimmer is purely non-recurrent (SWA + Global KV); KV rows past pos0 + kept are naturally overwritten.
}

void MuseGlimmer::ensure_win_df2_slot_for_pos(int s, int64_t pos0) {
    if (!df2_) return;
    ensure_df2_seqs();
    if (s < 0 || s >= (int) df2_seqs_.size()) return;
    MuseDf2SeqState& st = df2_seqs_[(size_t) s];
    if (st.synced_pos == pos0) return;
    if (s == 0) {
        df2_fused_n_ = 0;
        clear_fused_draft();
    }
    st.pending_n = 0;
    st.pending_row_off = 0;
    st.pending_from_batch = false;
    df2_->reset_slot(s);
    st.synced_pos = pos0;
    st.warm_tokens = 0;
}

void MuseGlimmer::invalidate_df2_slot(int s, bool reset_to_zero) {
    if (!df2_) return;
    if (co_df2_deferred_upload_) {
        for (const auto& e : co_df2_seqs_) {
            if (e.seq == s) {
                flush_co_read_deferred();
                break;
            }
        }
    }
    ensure_df2_seqs();
    if (s < 0 || s >= (int) df2_seqs_.size()) return;
    if (s == 0) {
        df2_fused_pos0_ = 0;
        df2_fused_n_ = 0;
        clear_fused_draft();
    }
    if (df2_ring_dirty_ && df2_ring_owner_seq_ == s) {
        df2_ring_dirty_ = false;
        df2_ring_start_ = -1;
        df2_ring_end_ = 0;
        df2_ring_owner_seq_ = -1;
    }
    df2_->reset_slot(s);
    MuseDf2SeqState& st = df2_seqs_[(size_t) s];
    st = MuseDf2SeqState{};
    if (reset_to_zero) {
        st.synced_pos = 0;
    }
}

void MuseGlimmer::flush_df2_seq_pending(int s) {
    if (!df2_) return;
    ensure_df2_seqs();
    if (s < 0 || s >= (int) df2_seqs_.size()) return;
    MuseDf2SeqState& st = df2_seqs_[(size_t) s];
    if (st.pending_n <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 wait tap");
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const float* src = st.pending_from_batch
                           ? (df2_batch_landing_ + (size_t) st.pending_row_off * tap_floats)
                           : df2_->landing();
    std::string err;
    if (!df2_->context_slot(s, src, st.pending_n, st.pending_pos0, err)) {
        throw std::runtime_error("MuseGlimmer DFlash2 slot context flush failed: " + err);
    }
    st.pending_n = 0;
    st.pending_row_off = 0;
    st.pending_from_batch = false;
}

void MuseGlimmer::flush_df2_all_pending(bool only_solo, bool only_batch) {
    if (!df2_) return;
    ensure_df2_seqs();
    for (int s = 0; s < (int) df2_seqs_.size(); ++s) {
        const MuseDf2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n <= 0) continue;
        if (only_solo && st.pending_from_batch) continue;
        if (only_batch && !st.pending_from_batch) continue;
        flush_df2_seq_pending(s);
    }
}

void MuseGlimmer::upload_df2_ring_slot(int s, int64_t pos0, int64_t n) {
    if (!df2_ || n <= 0) return;
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : kDf2Ring;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
    if (d_df2_ring_) {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer df2 ring slot tap event");
        ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 ring slot wait tap");
        while (cur < end) {
            const int rslot = (int) (cur % kDf2Ring);
            const int m = (int) std::min<int64_t>(end - cur, (int64_t) (kDf2Ring - rslot));
            if (!df2_->context_slot(s, d_df2_ring_ + (size_t) rslot * tap_floats, m, cur, err)) {
                throw std::runtime_error("MuseGlimmer DFlash2 prefill slot context failed: " + err);
            }
            cur += m;
        }
        df2_ring_dirty_ = false;
        df2_ring_start_ = -1;
        df2_ring_end_ = 0;
        df2_ring_owner_seq_ = -1;
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "muse_glimmer df2 ring sync");
    while (cur < end) {
        const int rslot = (int) (cur % kDf2Ring);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (kDf2Ring - rslot)});
        ck(cudaMemcpy(d_df2_stage_, h_df2_ring_ + (size_t) rslot * tap_floats,
                      (size_t) m * tap_floats * sizeof(float), cudaMemcpyHostToDevice),
           "muse_glimmer df2 stage h2d");
        if (!df2_->context_slot(s, d_df2_stage_, m, cur, err)) {
            throw std::runtime_error("MuseGlimmer DFlash2 prefill slot context failed: " + err);
        }
        cur += m;
    }
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    df2_ring_owner_seq_ = -1;
}

void MuseGlimmer::flush_df2_ring_slot() {
    if (!df2_ || !df2_ring_dirty_) return;
    ensure_df2_seqs();
    const int owner = (df2_ring_owner_seq_ >= 0 && df2_ring_owner_seq_ < (int) df2_seqs_.size())
                          ? df2_ring_owner_seq_
                          : bound_;
    if (owner >= 0 && owner < (int) df2_seqs_.size() &&
        df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
        flush_df2_seq_pending(owner);
        upload_df2_ring_slot(owner, df2_ring_start_, df2_ring_end_ - df2_ring_start_);
    } else {
        df2_ring_dirty_ = false;
        df2_ring_start_ = -1;
        df2_ring_end_ = 0;
        df2_ring_owner_seq_ = -1;
    }
}

bool MuseGlimmer::batch_df2_slot_ready(int seq) const {
    if (!supports_batch_df2() || seq < 0 || seq >= (int) df2_seqs_.size()) return false;
    const int64_t s_pos = seq_pos(seq);
    if (co_df2_deferred_upload_) {
        for (const auto& e : co_df2_seqs_) {
            if (e.seq == seq) {
                return e.end_pos == s_pos && e.keep_n > 0;
            }
        }
    }
    return df2_seqs_[(size_t) seq].synced_pos == s_pos && df2_seqs_[(size_t) seq].warm_tokens > 0;
}

void MuseGlimmer::on_before_step_windows(const int*, int) {
#if defined(STRATA_POLY_MUSE_CO_DF2)
    df2_step_capture_ = false;
#endif
    if (!df2_ || !supports_batch_df2()) return;
    flush_co_read_deferred();
    df2_fused_n_ = 0;
    clear_fused_draft();
    if (df2_ring_dirty_) flush_df2_ring_slot();
    flush_df2_all_pending(/*only_solo=*/false, /*only_batch=*/false);
}

void MuseGlimmer::on_keep_step(const int* seqs, const int64_t* pos0, const int* tok_off,
                               const int* kept, int n, const PolyCommitPath*) {
    if (n <= 0 || !seqs || !pos0 || !tok_off || !kept) return;
    if (n_swa_ > 0) {
        for (int i = 0; i < n; ++i) {
            swa_wm_.note_write(seqs[i], pos0[i] + kept[i], ring_);
        }
    }
    if (!df2_ || !supports_batch_df2()) return;
    ensure_df2_seqs();
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer ev_df2_tap");
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= (int) df2_seqs_.size()) continue;
        MuseDf2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n > 0) {
            df2_->reset_slot(s);
            st.synced_pos = -1;
            st.warm_tokens = 0;
            st.pending_n = 0;
            st.pending_row_off = 0;
            st.pending_from_batch = false;
        }
        ensure_win_df2_slot_for_pos(s, pos0[i]);
        st.pending_pos0 = pos0[i];
        st.pending_n = kept[i];
        st.pending_row_off = tok_off[i];
        st.pending_from_batch = true;
        st.synced_pos = pos0[i] + kept[i];
        st.warm_tokens += kept[i];
    }
}

void MuseGlimmer::on_abandon_step() {
#if defined(STRATA_POLY_MUSE_CO_DF2)
    df2_step_capture_ = false;
#endif
    if (!df2_ || !supports_batch_df2()) return;
    df2_fused_pos0_ = 0;
    df2_fused_n_ = 0;
    clear_fused_draft();
    ensure_df2_seqs();
    for (int s = 0; s < (int) df2_seqs_.size(); ++s) {
        MuseDf2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n > 0 && st.pending_from_batch) {
            df2_->reset_slot(s);
            st.synced_pos = -1;
            st.warm_tokens = 0;
            st.pending_n = 0;
            st.pending_row_off = 0;
            st.pending_from_batch = false;
        }
    }
}

bool MuseGlimmer::draft_batch_blocks(const int* seqs, const int32_t* anchors, int n,
                                     int32_t* drafts_out, float* probs_out, int stride,
                                     int* counts_out, int max_drafts_cap) {
    auto& bctx = batch_dflash2_draw_context();
    bool chunks_done = false;
    struct ChunkOffGuard {
        BatchDFlash2DrawContext& ctx;
        bool& done;
        ~ChunkOffGuard() noexcept {
            if (ctx.chunk_off != 0) ctx.chunk_off = 0;
            if (ctx.active && !done) {
                ctx.valid = false;
                ctx.unary_valid = false;
                if (ctx.capture_unary) ctx.unary_failed = true;
            }
        }
    } chunk_off_guard{bctx, chunks_done};
    if (bctx.active && (n <= 0 || n > BatchDFlash2DrawContext::kMaxReqs || bctx.n_reqs != n)) {
        bctx.active = false;
        bctx.valid = false;
        bctx.unary_valid = false;
        if (bctx.capture_unary) bctx.unary_failed = true;
    }

    if (!supports_batch_df2() || !df2_ || !seqs || !anchors || n <= 0 || stride < 1) return false;
    if (STRATA_DENSE_VMM_UNLIKELY(dense_restore_pending_)) ensure_dense_resident_or_throw();
    PhaseProfScope prof_scope(ProfPhase::Draft, ProfQueue::Main, n, !recording_);
    flush_co_read_deferred();
    ensure_ro_step_verify();
    if (df2_ring_dirty_) flush_df2_ring_slot();

    const int max_r = muse_batch_df2_detail::muse_batch_df2_max_r();
    int nd = std::min({stride, df2_->block_size() - 1, DFlash2Drafter::kMaxBlockDrafts,
                       muse_batch_df2_detail::muse_batch_df2_auto_w(n, max_r)});
    if (max_drafts_cap > 0) nd = std::min(nd, max_drafts_cap);
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= (int) df2_seqs_.size()) return false;
        const int64_t rem = opt_.max_context - seq_pos(s) - 1;
        if (rem < (int64_t) nd) nd = (int) std::max<int64_t>(0, rem);
    }
    if (nd < 1) return false;

    bool need_ev_wait = false;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        const int64_t cur_pos = seq_pos(s);
        ensure_win_df2_slot_for_pos(s, cur_pos);
        MuseDf2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n > 0) {
            if (st.pending_pos0 + st.pending_n != cur_pos) {
                st.pending_n = 0;
                st.pending_row_off = 0;
                st.pending_from_batch = false;
            } else if (!st.pending_from_batch || st.pending_n > DFlash2Drafter::kMaxBlockRows) {
                flush_df2_seq_pending(s);
            } else {
                need_ev_wait = true;
            }
        }
    }
    if (need_ev_wait) {
        ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 batch wait tap");
    }

    const int max_chunk = poly::metal_step_r256_enabled() ? 32 : 16;
    std::string err;
    for (int off = 0; off < n; off += max_chunk) {
        const int chunk = std::min(max_chunk, n - off);
        DFlash2Drafter::BatchSlotReq reqs[DFlash2Drafter::kMaxBatchReqs]{};
        for (int i = 0; i < chunk; ++i) {
            const int s = seqs[off + i];
            const int64_t cur_pos = seq_pos(s);
            MuseDf2SeqState& st = df2_seqs_[(size_t) s];
            reqs[i].slot = s;
            reqs[i].anchor = anchors[off + i];
            if (st.pending_n > 0 && st.pending_from_batch && st.pending_pos0 + st.pending_n == cur_pos) {
                reqs[i].n_new = st.pending_n;
                reqs[i].row_off = st.pending_row_off;
                reqs[i].pos0 = st.pending_pos0;
                st.pending_n = 0;
                st.pending_row_off = 0;
                st.pending_from_batch = false;
            } else {
                reqs[i].n_new = 0;
                reqs[i].row_off = 0;
                reqs[i].pos0 = cur_pos;
            }
        }
        if (bctx.active) bctx.chunk_off = off;
        // Always pass nd via max_drafts_override so solo guess_block()'s df2_->max_drafts() is untouched.
        if (!df2_->draft_batch(df2_batch_landing_, reqs, chunk,
                               drafts_out ? (drafts_out + off * stride) : nullptr,
                               probs_out ? (probs_out + off * stride) : nullptr, stride, err, nd)) {
            if (bctx.active) {
                bctx.valid = false;
                bctx.unary_valid = false;
                if (bctx.capture_unary) bctx.unary_failed = true;
            }
            throw std::runtime_error("MuseGlimmer DFlash2 draft_batch failed: " + err);
        }
        if (counts_out) {
            for (int i = 0; i < chunk; ++i) counts_out[off + i] = nd;
        }
    }
    chunks_done = true;
    return true;
}

void MuseGlimmer::batch_df2_copy_seq(int from, int to) {
    if (!df2_ || !supports_batch_df2() || from == to) return;
    flush_co_read_deferred();
    ensure_df2_seqs();
    if (from < 0 || from >= (int) df2_seqs_.size() || to < 0 || to >= (int) df2_seqs_.size()) return;
    if (df2_ring_dirty_ && df2_ring_owner_seq_ == from) {
        flush_df2_ring_slot();
    } else if (df2_ring_dirty_ && df2_ring_owner_seq_ == to) {
        df2_ring_dirty_ = false;
        df2_ring_start_ = -1;
        df2_ring_end_ = 0;
        df2_ring_owner_seq_ = -1;
    }
    flush_df2_seq_pending(from);
    if (to == 0) {
        df2_fused_n_ = 0;
        clear_fused_draft();
    }
    const MuseDf2SeqState src_st = df2_seqs_[(size_t) from];
    if (src_st.synced_pos >= 0 && src_st.warm_tokens > 0) {
        std::string err;
        if (df2_->copy_slot(from, to, err)) {
            df2_seqs_[(size_t) to] = src_st;
            df2_seqs_[(size_t) to].pending_n = 0;
            df2_seqs_[(size_t) to].pending_row_off = 0;
            df2_seqs_[(size_t) to].pending_from_batch = false;
        } else {
            std::fprintf(stderr, "strata-poly: MuseGlimmer DFlash2 copy_slot(%d -> %d) skipped (%s)\n",
                         from, to, err.c_str());
            df2_->reset_slot(to);
            df2_seqs_[(size_t) to] = MuseDf2SeqState{};
        }
    } else {
        df2_->reset_slot(to);
        df2_seqs_[(size_t) to] = MuseDf2SeqState{};
        if (src_st.synced_pos == 0) df2_seqs_[(size_t) to].synced_pos = 0;
    }
}

void MuseGlimmer::batch_df2_guess_solo(int32_t token) {
    flush_co_read_deferred();
    ensure_df2_seqs();
    if (df2_ring_dirty_) flush_df2_ring_slot();
    ensure_win_df2_slot_for_pos(bound_, pos_);
    const bool want_greedy_tree16 = tree16_request_allowed_ && tree16_verify_active(tree16_max_nodes_) &&
                                    dflash2_draw_context().temperature <= 0.0f;
    const bool want_res_tree16 = tree16_request_allowed_ && tree16_residual_en_ &&
                                 tree16_verify_active(tree16_max_nodes_) &&
                                 dflash2_draw_context().temperature > 0.0f;
    const int max_win = std::max(opt_.window, (want_greedy_tree16 || want_res_tree16) ? tree16_max_nodes_ : 0);
    const int room = (int) std::min<int64_t>(max_win - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
    const bool eff_tree16 = want_greedy_tree16 && nd >= 2;
    if (eff_tree16 != df2_->tree16_mode()) {
        df2_->set_tree16_mode(eff_tree16, tree16_max_nodes_, tree16_temp_, tree16_decay_, tree16_width_);
    }
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    MuseDf2SeqState& st = df2_seqs_[(size_t) bound_];
    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (st.pending_n > 0) {
        if (st.pending_pos0 + st.pending_n == pos_) {
            if (st.pending_n > DFlash2Drafter::kMaxBlockRows || (bound_ == 0 && st.pending_from_batch)) {
                flush_df2_seq_pending(bound_);
            } else {
                ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 wait tap");
                const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
                n_new = st.pending_n;
                pos0 = st.pending_pos0;
                taps = st.pending_from_batch
                           ? (df2_batch_landing_ + (size_t) st.pending_row_off * tap_floats)
                           : df2_->landing();
                st.pending_n = 0;
                st.pending_row_off = 0;
                st.pending_from_batch = false;
            }
        } else {
            st.pending_n = 0;
            st.pending_row_off = 0;
            st.pending_from_batch = false;
        }
    }

    int32_t toks[PolyTreeSpec16::kMaxN] = {};
    float probs[PolyTreeSpec16::kMaxN] = {};
    std::string err;
    if (!df2_->draft_slot(bound_, taps, n_new, pos0, token, toks, probs, err)) {
        throw std::runtime_error("MuseGlimmer DFlash2 slot draft failed: " + err);
    }
    const PolyTreeSpec16* ts16 = eff_tree16 ? df2_->last_tree16() : nullptr;
    const int out_n = ts16 ? std::clamp((int) ts16->n - 1, 0, max_win - 1) : std::min(room, nd);
    for (int i = 0; i < out_n; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = out_n;
}

void MuseGlimmer::batch_df2_on_read_done(int64_t pos0, int n) {
    flush_co_read_deferred();
    ensure_win_df2_slot_for_pos(bound_, pos0);
    flush_df2_seq_pending(bound_);
    const bool defer_df2 = df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (!defer_df2 && df2_ring_dirty_) {
        const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
        const int64_t pe = df2_ring_end_ > p0 ? df2_ring_end_ : (pos0 + n);
        upload_df2_ring_slot(bound_, p0, pe - p0);
    }
    df2_seqs_[(size_t) bound_].synced_pos = pos0 + n;
    df2_seqs_[(size_t) bound_].warm_tokens += n;
}

void MuseGlimmer::batch_df2_on_eval_done(int64_t pos0, int n) {
    flush_co_read_deferred();
    ensure_win_df2_slot_for_pos(bound_, pos0);
    const bool defer_df2 =
        in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (defer_df2) {
        flush_df2_seq_pending(bound_);
    } else if (df2_ring_dirty_) {
        flush_df2_seq_pending(bound_);
        const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
        const int64_t pe = df2_ring_end_ > p0 ? std::min(df2_ring_end_, pos0 + n) : (pos0 + n);
        if (pe > p0) {
            upload_df2_ring_slot(bound_, p0, pe - p0);
        } else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
            df2_ring_owner_seq_ = -1;
        }
    } else if (!in_read_ && n <= DFlash2Drafter::kLandingRows) {
        flush_df2_seq_pending(bound_);
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer ev_df2_tap");
        MuseDf2SeqState& st = df2_seqs_[(size_t) bound_];
        st.pending_pos0 = pos0;
        st.pending_n = n;
        st.pending_row_off = 0;
        st.pending_from_batch = false;
    }
    df2_seqs_[(size_t) bound_].synced_pos = pos0 + n;
    df2_seqs_[(size_t) bound_].warm_tokens += n;
}

void MuseGlimmer::batch_df2_on_keep(int64_t pos0, int n) {
    flush_co_read_deferred();
    ensure_df2_seqs();
    if (df2_fused_n_ > 0) {
        const bool exact = (bound_ == 0 && df2_fused_pos0_ == pos0 && n == df2_fused_n_);
        df2_fused_n_ = 0;
        if (exact && !df2_seqs_.empty()) {
            MuseDf2SeqState& s0 = df2_seqs_[0];
            s0.pending_n = 0;
            s0.pending_row_off = 0;
            s0.pending_from_batch = false;
            s0.synced_pos = pos0 + n;
            s0.warm_tokens += n;
            return;
        }
        invalidate_df2_slot(bound_, /*reset_to_zero=*/false);
        return;
    }
    ensure_win_df2_slot_for_pos(bound_, pos0);
    flush_df2_seq_pending(bound_);
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer ev_df2_tap");
    MuseDf2SeqState& st = df2_seqs_[(size_t) bound_];
    st.pending_pos0 = pos0;
    st.pending_n = n;
    st.pending_row_off = 0;
    st.pending_from_batch = false;
    st.synced_pos = pos0 + n;
    st.warm_tokens += n;
}

bool MuseGlimmer::wants_mid_read_state_saved() const noexcept {
    return supports_batch_df2() && metal_detail::metal_df2_ring_cache_enabled();
}

void MuseGlimmer::on_state_saved(const uint8_t* state, size_t bytes, int64_t pos) {
    if (!supports_batch_df2() || !metal_detail::metal_df2_ring_cache_enabled()) return;
    if (!df2_ || !state || bytes == 0 || pos < 32) return;
    flush_co_read_deferred();
    ensure_df2_seqs();
    if (bound_ < 0 || bound_ >= (int) df2_seqs_.size() || bound_ >= DFlash2Drafter::kMaxBatchSlots) return;
    const size_t rbytes = df2_->slot_ring_bytes();
    if (rbytes == 0) return;

    const int64_t synced = df2_seqs_[(size_t) bound_].synced_pos;
    const int64_t warm = df2_seqs_[(size_t) bound_].warm_tokens;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : DFlash2Drafter::kRing;
    const int64_t delta = synced - pos;
    const int64_t max_warm_at_pos =
        (delta == 0) ? std::min<int64_t>(pos, std::min<int64_t>(warm, keep))
                     : std::min<int64_t>(pos, std::min<int64_t>(warm, keep) - delta);
    if (delta < 0 || delta >= keep || max_warm_at_pos < 32) return;

    const uint64_t key = muse_df2_state_fingerprint(state, bytes, pos, keep_, n_kv_, head_dim_, swa_q8());
    MuseDf2RingSnap* existing = nullptr;
    for (auto& e : df2_ring_cache_) {
        if (e.key == key && e.pos == pos && e.buf.size() == rbytes) {
            existing = &e;
            break;
        }
    }
    if (existing && existing->warm_tokens >= max_warm_at_pos) {
        existing->stamp = ++df2_ring_cache_clock_;
        return;
    }

    if (bound_ == 0) {
        df2_fused_n_ = 0;
        clear_fused_draft();
    }
    flush_df2_seq_pending(bound_);
    if (df2_ring_dirty_ && df2_ring_owner_seq_ == bound_) {
        if (df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
            upload_df2_ring_slot(bound_, df2_ring_start_, df2_ring_end_ - df2_ring_start_);
        } else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
            df2_ring_owner_seq_ = -1;
        }
    }

    if (df2_ring_save_tmp_.size() != rbytes) df2_ring_save_tmp_.resize(rbytes);
    int32_t epoch = 1;
    std::string err;
    if (!df2_->save_slot_ring_host(bound_, df2_ring_save_tmp_.data(), epoch, err)) return;

    const size_t tag_bytes = size_t(DFlash2Drafter::kRing) * sizeof(int64_t);
    if (rbytes < tag_bytes) return;
    auto* tag_host = reinterpret_cast<int64_t*>(df2_ring_save_tmp_.data() + (rbytes - tag_bytes));
    const int64_t actual_warm = sanitize_df2_ring_tags_at_pos(tag_host, pos, synced, keep, epoch);
    if (actual_warm < 32) return;

    if (existing && existing->warm_tokens >= actual_warm) {
        existing->stamp = ++df2_ring_cache_clock_;
        return;
    }

    MuseDf2RingSnap* target = existing;
    if (!target) {
        if (df2_ring_cache_.size() < kMuseDf2RingCacheMax) {
            df2_ring_cache_.emplace_back();
            target = &df2_ring_cache_.back();
        } else {
            target = &df2_ring_cache_[0];
            for (auto& e : df2_ring_cache_) {
                if (e.stamp < target->stamp) target = &e;
            }
        }
    }
    std::swap(target->buf, df2_ring_save_tmp_);
    target->key = key;
    target->pos = pos;
    target->warm_tokens = actual_warm;
    target->epoch = epoch;
    target->stamp = ++df2_ring_cache_clock_;
}

void MuseGlimmer::on_state_loaded(const uint8_t* state, size_t bytes, int64_t pos) {
    if (!supports_batch_df2() || !metal_detail::metal_df2_ring_cache_enabled()) return;
    if (!df2_ || !state || bytes == 0 || pos < 32) return;
    flush_co_read_deferred();
    if (df2_ring_dirty_ && df2_ring_owner_seq_ == bound_) {
        df2_ring_dirty_ = false;
        df2_ring_start_ = -1;
        df2_ring_end_ = 0;
        df2_ring_owner_seq_ = -1;
    }
    if (df2_ring_cache_.empty()) return;
    const size_t rbytes = df2_->slot_ring_bytes();
    if (rbytes == 0) return;
    if (bound_ < 0 || bound_ >= DFlash2Drafter::kMaxBatchSlots) return;

    const uint64_t key = muse_df2_state_fingerprint(state, bytes, pos, keep_, n_kv_, head_dim_, swa_q8());
    MuseDf2RingSnap* hit = nullptr;
    for (auto& e : df2_ring_cache_) {
        if (e.key == key && e.pos == pos && e.buf.size() == rbytes) {
            hit = &e;
            break;
        }
    }
    if (!hit) return;

    std::string err;
    if (!df2_->load_slot_ring_host(bound_, hit->buf.data(), hit->epoch, err)) return;
    hit->stamp = ++df2_ring_cache_clock_;
    ensure_df2_seqs();
    if (bound_ < (int) df2_seqs_.size()) {
        df2_seqs_[(size_t) bound_] = MuseDf2SeqState{};
        df2_seqs_[(size_t) bound_].synced_pos = pos;
        df2_seqs_[(size_t) bound_].warm_tokens = hit->warm_tokens;
    }
    if (bound_ == 0) {
        df2_fused_n_ = 0;
        clear_fused_draft();
    }
}

bool MuseGlimmer::try_rewind_df2_slot_metal(int64_t pos) {
    if (!df2_ || !supports_batch_df2()) return false;
    flush_co_read_deferred();
    ensure_df2_seqs();
    if (bound_ < 0 || bound_ >= (int) df2_seqs_.size() || bound_ >= DFlash2Drafter::kMaxBatchSlots) {
        return false;
    }

    MuseDf2SeqState& st = df2_seqs_[(size_t) bound_];
    const int64_t synced = st.synced_pos;
    const int64_t warm = st.warm_tokens;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window
                                                           : DFlash2Drafter::kRing;
    const int64_t delta = synced - pos;
    if (pos < 32 || delta < 0 || delta >= keep || warm < 32) {
        return false;
    }

    if (bound_ == 0) {
        df2_fused_pos0_ = 0;
        df2_fused_n_ = 0;
        clear_fused_draft();
    }
    if (st.pending_n > 0) {
        if (st.pending_pos0 >= pos) {
            // All pending taps lie at or beyond the rewind target: drop without materializing a CoW ring.
            st.pending_n = 0;
            st.pending_row_off = 0;
            st.pending_from_batch = false;
        } else {
            if (st.pending_pos0 + st.pending_n > pos) {
                st.pending_n = (int) (pos - st.pending_pos0);
            }
            flush_df2_seq_pending(bound_);
        }
    }
    if (df2_ring_dirty_ && df2_ring_owner_seq_ == bound_) {
        const int64_t up_end = std::min(df2_ring_end_, pos);
        if (df2_ring_start_ >= 0 && up_end > df2_ring_start_) {
            upload_df2_ring_slot(bound_, df2_ring_start_, up_end - df2_ring_start_);
        } else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
            df2_ring_owner_seq_ = -1;
        }
    }

    int64_t actual_warm = 0;
    std::string err;
    if (!df2_->rewind_slot(bound_, pos, synced, keep, actual_warm, err) || actual_warm < 32) {
        return false;
    }

    st = MuseDf2SeqState{};
    st.synced_pos = pos;
    st.warm_tokens = actual_warm;
    return true;
}

void MuseGlimmer::on_copy_seq_many(int from, const std::vector<int>& dsts) {
    if (dsts.empty()) return;
    for (int to : dsts) {
        if (to != from) swa_wm_.copy(to, from);
    }
    if (!df2_ || !supports_batch_df2()) {
        if (df2_) {
            for (int to : dsts) {
                if (to != from && (df2_owner_seq_ == to || df2_owner_seq_ == from)) {
                    invalidate_df2(/*reset_to_zero=*/false);
                    break;
                }
            }
        }
        return;
    }

    ensure_df2_seqs();
    flush_co_read_deferred();
    const int df2_limit = (df2_->n_slot_rings() > 1) ? df2_->n_slot_rings() : DFlash2Drafter::kMaxBatchSlots;
    std::vector<int> valid_dsts;
    valid_dsts.reserve(dsts.size());
    bool any_to_zero = false;
    for (int to : dsts) {
        if (to < 0 || to >= (int) df2_seqs_.size() || to == from) continue;
        if (df2_ring_dirty_ && df2_ring_owner_seq_ == to) {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
            df2_ring_owner_seq_ = -1;
        }
        if (to >= df2_limit) {
            df2_seqs_[(size_t) to] = MuseDf2SeqState{};
            continue;
        }
        valid_dsts.push_back(to);
        if (to == 0) any_to_zero = true;
    }
    if (valid_dsts.empty()) return;
    if (any_to_zero) {
        df2_fused_n_ = 0;
        clear_fused_draft();
    }
    if (from < 0 || from >= (int) df2_seqs_.size() || from >= df2_limit) {
        for (int to : valid_dsts) {
            df2_->reset_slot(to);
            df2_seqs_[(size_t) to] = MuseDf2SeqState{};
        }
        return;
    }

    if (df2_ring_dirty_ && df2_ring_owner_seq_ == from) {
        flush_df2_ring_slot();
    }
    flush_df2_seq_pending(from);

    const MuseDf2SeqState src_st = df2_seqs_[(size_t) from];
    const bool src_empty = (src_st.synced_pos < 0 || src_st.warm_tokens <= 0);
    std::string err;
    if (df2_->copy_slot_many(from, valid_dsts, src_empty, err)) {
        for (int to : valid_dsts) {
            if (!src_empty) {
                df2_seqs_[(size_t) to] = src_st;
                df2_seqs_[(size_t) to].pending_n = 0;
                df2_seqs_[(size_t) to].pending_row_off = 0;
                df2_seqs_[(size_t) to].pending_from_batch = false;
            } else {
                df2_seqs_[(size_t) to] = MuseDf2SeqState{};
                if (src_st.synced_pos == 0) df2_seqs_[(size_t) to].synced_pos = 0;
            }
        }
    } else {
        std::string rerr;
        if (!df2_->copy_slot_many(from, valid_dsts, /*src_empty=*/true, rerr)) {
            for (int to : valid_dsts) df2_->reset_slot(to);
        }
        for (int to : valid_dsts) df2_seqs_[(size_t) to] = MuseDf2SeqState{};
    }
}

void MuseGlimmer::free_co_df2_dev_buf() noexcept {
    if (co_df2_dev_buf_) {
        if (st_) {
            (void) cudaSetDevice(device_);
            (void) cudaStreamSynchronize(cs(st_));
        }
        if (df2_ && df2_->stream()) {
            (void) cudaSetDevice(device_);
            (void) cudaStreamSynchronize(cs(df2_->stream()));
        }
        (void) cudaSetDevice(device_);
        (void) cudaFree(co_df2_dev_buf_);
        co_df2_dev_buf_ = nullptr;
    }
    co_df2_dev_cap_rows_ = 0;
}

void MuseGlimmer::record_co_read_df2_tap(int seq, int64_t call_pos, int call_n, int slot, const float* src_r) {
    if (!co_df2_active_ || !df2_ || !co_df2_dev_buf_ || !src_r || call_n <= 0 || slot < 0) return;
    const CoDf2Entry* entry = nullptr;
    for (const auto& e : co_df2_seqs_) {
        if (e.seq == seq) {
            entry = &e;
            break;
        }
    }
    if (!entry || entry->keep_n <= 0) return;
    const int64_t ov0 = std::max(call_pos, entry->keep_start);
    const int64_t ov1 = std::min(call_pos + (int64_t) call_n, entry->end_pos);
    if (ov0 >= ov1) return;
    const int ov_n = (int) (ov1 - ov0);
    const size_t src_off = (size_t) (ov0 - call_pos);
    const size_t dst_row = entry->row_base + (size_t) (ov0 - entry->keep_start);
    const int nt = df2_->n_taps();
    const size_t tap_floats = (size_t) nt * (size_t) n_embd_;
    float* dst = co_df2_dev_buf_ + dst_row * tap_floats + (size_t) slot * (size_t) n_embd_;
    DFlash2Drafter::tap_copy_rows(src_r + src_off * (size_t) n_embd_, n_embd_, dst, (int64_t) tap_floats, n_embd_,
                                  ov_n, st_);
}

void MuseGlimmer::on_co_read_begin(int lead, int64_t lead_pos0, int lead_n, const CoRead* co, int n_co) {
    co_df2_active_ = false;
    if (!df2_ || !supports_batch_df2() || !muse_batch_df2_detail::metal_muse_co_df2_enabled()) {
        co_df2_deferred_upload_ = false;
        co_df2_seqs_.clear();
        return;
    }
    if (co_df2_deferred_upload_) flush_co_read_deferred();
    if (df2_ring_dirty_) flush_df2_ring_slot();
    {
        std::string werr;
        if (!df2_->context_wait(werr)) {
            throw std::runtime_error("MuseGlimmer DFlash2 co-read prior context_wait failed: " + werr);
        }
    }
    co_df2_seqs_.clear();

    const int max_c = batch_df2_max_active_seqs();
    const int total_seqs = (lead_n > 0 ? 1 : 0) + std::max(0, n_co);
    if (n_co <= 0 || total_seqs <= 0 || (max_c > 0 && total_seqs > max_c)) {
        return;
    }

    ensure_df2_seqs();
    const int64_t keep = df2_->config().use_sliding_window
                             ? std::min<int64_t>(df2_->config().sliding_window, kDf2Ring)
                             : kDf2Ring;
    const int df2_limit = std::min<int>(
        (int) df2_seqs_.size(),
        (df2_->n_slot_rings() > 1) ? df2_->n_slot_rings() : DFlash2Drafter::kMaxBatchSlots);
    auto plan_seq = [&](int seq, int64_t start_pos, int len) {
        if (seq < 0 || seq >= df2_limit || len <= 0) return;
        const int64_t end_pos = start_pos + (int64_t) len;
        const int64_t keep_start = std::max(start_pos, end_pos - keep);
        const int64_t keep_n = end_pos - keep_start;
        if (keep_n <= 0) return;
        CoDf2Entry e{};
        e.seq = seq;
        e.start_pos = start_pos;
        e.end_pos = end_pos;
        e.keep_start = keep_start;
        e.keep_n = keep_n;
        co_df2_seqs_.push_back(e);
    };
    if (lead_n > 0) plan_seq(lead, lead_pos0, lead_n);
    for (int j = 0; j < n_co; ++j) plan_seq(co[j].seq, co[j].start_pos, co[j].n);
    if (co_df2_seqs_.empty()) return;

    const int nt = df2_->n_taps();
    if (nt <= 0 || n_embd_ <= 0) {
        co_df2_seqs_.clear();
        return;
    }
    const size_t tap_bytes = (size_t) nt * (size_t) n_embd_ * sizeof(float);
    const size_t test_override =
        muse_batch_df2_detail::metal_muse_co_df2_max_bytes_override_slot().load(std::memory_order_relaxed);
    size_t co_df2_max_bytes = muse_batch_df2_detail::kMetalCoDf2MinCapBytes;
    if (test_override > 0) {
        co_df2_max_bytes = test_override;
    } else {
        const uint64_t host_ram = metal_detail::hw_topo().host_ram_bytes;
        if (host_ram > 0) {
            co_df2_max_bytes = std::clamp<size_t>(
                static_cast<size_t>(host_ram / 32u),
                muse_batch_df2_detail::kMetalCoDf2MinCapBytes,
                muse_batch_df2_detail::kMetalCoDf2MaxCapBytes);
        }
    }

    const size_t orig_size = co_df2_seqs_.size();
    const size_t max_rows = co_df2_max_bytes / tap_bytes;
    size_t total_rows = 0;
    size_t kept_count = 0;
    for (size_t i = 0; i < orig_size; ++i) {
        auto& e = co_df2_seqs_[i];
        if (total_rows >= max_rows || (size_t) e.keep_n > max_rows - total_rows) {
            break;
        }
        e.row_base = total_rows;
        total_rows += (size_t) e.keep_n;
        ++kept_count;
    }
    if (kept_count < orig_size) {
        static bool logged_cap = false;
        if (test_override == 0 && !logged_cap) {
            logged_cap = true;
            std::fprintf(stderr,
                         "strata-poly: MuseGlimmer: co-read DFlash2 tap buffer kept %zu/%zu seqs "
                         "within %.0f MiB cap; remaining slots fall back to cold\n",
                         kept_count, orig_size, (double) co_df2_max_bytes / 1048576.0);
        }
        for (size_t i = kept_count; i < orig_size; ++i) {
            invalidate_df2_slot(co_df2_seqs_[i].seq, /*reset_to_zero=*/false);
        }
        co_df2_seqs_.resize(kept_count);
    }
    if (co_df2_seqs_.empty() || total_rows == 0) {
        co_df2_seqs_.clear();
        return;
    }
    const size_t need_bytes = total_rows * tap_bytes;
    if (total_rows > co_df2_dev_cap_rows_) {
        if (co_df2_dev_buf_) free_co_df2_dev_buf();
        void* dev_ptr = nullptr;
        const cudaError_t err_alloc =
            (cudaSetDevice(device_) == cudaSuccess) ? cudaMalloc(&dev_ptr, need_bytes) : cudaGetLastError();
        if (err_alloc != cudaSuccess || !dev_ptr) {
            (void) cudaGetLastError();
            static bool logged_oom = false;
            if (!logged_oom) {
                logged_oom = true;
                std::fprintf(stderr,
                             "strata-poly: MuseGlimmer: co-read DFlash2 tap buffer alloc failed (%.1f MiB); "
                             "falling back to cold slots\n",
                             (double) need_bytes / 1048576.0);
            }
            for (const auto& e : co_df2_seqs_) {
                invalidate_df2_slot(e.seq, /*reset_to_zero=*/false);
            }
            co_df2_seqs_.clear();
            return;
        }
        co_df2_dev_buf_ = static_cast<float*>(dev_ptr);
        co_df2_dev_cap_rows_ = total_rows;
    }

    for (const auto& e : co_df2_seqs_) {
        ensure_win_df2_slot_for_pos(e.seq, e.keep_start);
        flush_df2_seq_pending(e.seq);
    }
    co_df2_active_ = true;
}

void MuseGlimmer::on_co_read_done() {
    if (!co_df2_active_ || !df2_ || !co_df2_dev_buf_ || co_df2_seqs_.empty()) {
        co_df2_active_ = false;
        co_df2_deferred_upload_ = false;
        co_df2_seqs_.clear();
        if (co_df2_dev_buf_ != nullptr) {
            const size_t tap_bytes = (df2_ && supports_batch_df2() && df2_->n_taps() > 0 && n_embd_ > 0)
                                         ? ((size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float))
                                         : 0u;
            if (tap_bytes == 0u ||
                co_df2_dev_cap_rows_ * tap_bytes > muse_batch_df2_detail::metal_muse_co_df2_soft_keep_bytes()) {
                free_co_df2_dev_buf();
            }
        }
        return;
    }
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer co_df2 tap event");
    co_df2_active_ = false;
    co_df2_deferred_upload_ = true;
}

void MuseGlimmer::flush_co_read_deferred() {
    if (!co_df2_deferred_upload_) return;
    co_df2_deferred_upload_ = false;
    std::vector<CoDf2Entry> pending;
    pending.swap(co_df2_seqs_);

    const size_t tap_floats = (df2_ && df2_->n_taps() > 0 && n_embd_ > 0)
                                  ? ((size_t) df2_->n_taps() * (size_t) n_embd_)
                                  : 0u;
    const size_t tap_bytes = tap_floats * sizeof(float);
    auto trim_oversized_buf = [&]() noexcept {
        if (co_df2_dev_buf_ != nullptr &&
            (tap_bytes == 0u || !df2_ || !supports_batch_df2() ||
             co_df2_dev_cap_rows_ * tap_bytes > muse_batch_df2_detail::metal_muse_co_df2_soft_keep_bytes())) {
            if (ev_df2_tap_) {
                (void) cudaSetDevice(device_);
                (void) cudaEventSynchronize((cudaEvent_t) ev_df2_tap_);
            }
            free_co_df2_dev_buf();
        }
    };
    struct CoDf2TrimGuard {
        decltype(trim_oversized_buf)& fn;
        ~CoDf2TrimGuard() { fn(); }
    } trim_guard{trim_oversized_buf};

    if (!df2_ || !supports_batch_df2() || !co_df2_dev_buf_ || pending.empty() || tap_floats == 0u) {
        return;
    }
    ensure_df2_seqs();
    auto reset_pending_from = [&](size_t start_idx) noexcept {
        for (size_t j = start_idx; j < pending.size(); ++j) {
            const int rs = pending[j].seq;
            if (rs >= 0 && rs < (int) df2_seqs_.size()) {
                df2_->reset_slot(rs);
                df2_seqs_[(size_t) rs] = MuseDf2SeqState{};
            }
        }
    };
    const cudaError_t wait_err =
        cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0);
    if (wait_err != cudaSuccess) {
        reset_pending_from(0);
        throw std::runtime_error(std::string("muse_glimmer co_df2 wait tap: ") +
                                 cudaGetErrorString(wait_err));
    }
    std::string err;
    for (size_t i = 0; i < pending.size(); ++i) {
        const CoDf2Entry& e = pending[i];
        if (e.keep_n <= 0 || e.seq < 0 || e.seq >= (int) df2_seqs_.size()) continue;
        const float* src = co_df2_dev_buf_ + e.row_base * tap_floats;
        if (!df2_->context_slot(e.seq, src, e.keep_n, e.keep_start, err)) {
            reset_pending_from(i);
            throw std::runtime_error("MuseGlimmer DFlash2 co-read slot context failed: " + err);
        }
        if (e.seq == 0) {
            df2_fused_n_ = 0;
            clear_fused_draft();
        }
        MuseDf2SeqState& st = df2_seqs_[(size_t) e.seq];
        st.warm_tokens = (e.keep_start > e.start_pos || st.synced_pos != e.keep_start)
                             ? e.keep_n
                             : (st.warm_tokens + e.keep_n);
        st.synced_pos = e.end_pos;
        st.pending_n = 0;
        st.pending_row_off = 0;
        st.pending_from_batch = false;
    }
}

void MuseGlimmer::on_co_read_abort() {
    co_df2_active_ = false;
    co_df2_deferred_upload_ = false;
    std::vector<CoDf2Entry> aborted;
    aborted.swap(co_df2_seqs_);
    if (df2_ && supports_batch_df2()) {
        ensure_df2_seqs();
        for (const auto& e : aborted) {
            if (e.seq >= 0 && e.seq < (int) df2_seqs_.size()) {
                invalidate_df2_slot(e.seq, /*reset_to_zero=*/false);
            }
        }
    }
    if (co_df2_dev_buf_ != nullptr) {
        const size_t tap_bytes = (df2_ && supports_batch_df2() && df2_->n_taps() > 0 && n_embd_ > 0)
                                     ? ((size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float))
                                     : 0u;
        if (tap_bytes == 0u ||
            co_df2_dev_cap_rows_ * tap_bytes > muse_batch_df2_detail::metal_muse_co_df2_soft_keep_bytes()) {
            free_co_df2_dev_buf();
        }
    }
}

}  // namespace strata::poly

#endif  // defined(STRATA_GPU_METAL)
