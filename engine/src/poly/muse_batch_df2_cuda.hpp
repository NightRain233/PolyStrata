// src/poly/muse_batch_df2_cuda.hpp - CUDA batched block_size=16 DFlash-2 multi-slot lifecycle
// for MuseGlimmer (STRATA_CUDA_MUSE_BATCH_DF2; default ON on sm121-gb10-128g-uma and
// sm89-24g-linux-resident Muse under STRATA_CUDA_AUTOTUNE).
//
// Included ONLY from engine/src/poly/muse_glimmer.cpp under CUDA builds so shared muse_glimmer.cpp stays
// minimal and Metal/HIP/SYCL builds are completely untouched.
#pragma once

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#if !defined(STRATA_MUSE_BATCH_DF2_PLAN_ONLY)
#include "batch_leviathan_ctx.hpp"
#include "cuda_hw_topo.hpp"
#include "muse_glimmer.hpp"
#include "muse_state_fingerprint.hpp"
#include "poly_env.hpp"
#include "runtime.hpp"
#include "vram_physical.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {
namespace muse_batch_df2_cuda_detail {

struct CoDf2PlanResult {
    size_t kept_count = 0;
    size_t total_rows = 0;
    size_t min_keep_rows = 0;
    size_t max_keep_rows = 0;
    bool fair_shared = false;
};

/// Plan co-read DFlash2 tap buffer slices inside `max_rows`.
/// - When sum(keep_n) <= max_rows: keeps every sequence in full (byte-identical to greedy).
/// - When sum(keep_n) > max_rows and !fair_share: legacy greedy first-fit; dropped entries remain at
///   indices [kept_count, entries.size()) so callers invalidate them before resizing.
/// - When sum(keep_n) > max_rows and fair_share: water-filling fair share keeping the trailing rows
///   of each sequence (keep_start = end_pos - alloc); if 0 < max_rows < entries.size(), keeps 1 tail
///   row for the first max_rows sequences and leaves the tail to be invalidated.
template <typename Entry>
inline CoDf2PlanResult plan_co_df2_entries(std::vector<Entry>& entries, size_t max_rows, bool fair_share) {
    CoDf2PlanResult res{};
    const size_t n = entries.size();
    if (n == 0) return res;

    size_t sum_keep = 0;
    bool exceeds = false;
    for (const auto& e : entries) {
        if (e.keep_n <= 0) continue;
        const size_t kn = static_cast<size_t>(e.keep_n);
        if (kn > max_rows - sum_keep) {
            exceeds = true;
            break;
        }
        sum_keep += kn;
    }

    if (!exceeds) {
        size_t total_rows = 0;
        for (size_t i = 0; i < n; ++i) {
            auto& e = entries[i];
            e.row_base = total_rows;
            const size_t kn = (e.keep_n > 0) ? static_cast<size_t>(e.keep_n) : 0u;
            total_rows += kn;
            if (i == 0 || kn < res.min_keep_rows) res.min_keep_rows = kn;
            if (kn > res.max_keep_rows) res.max_keep_rows = kn;
        }
        res.kept_count = n;
        res.total_rows = total_rows;
        return res;
    }

    if (!fair_share) {
        size_t total_rows = 0;
        size_t kept_count = 0;
        for (size_t i = 0; i < n; ++i) {
            auto& e = entries[i];
            const size_t kn = (e.keep_n > 0) ? static_cast<size_t>(e.keep_n) : 0u;
            if (total_rows >= max_rows || kn > max_rows - total_rows) {
                break;
            }
            e.row_base = total_rows;
            total_rows += kn;
            if (kept_count == 0 || kn < res.min_keep_rows) res.min_keep_rows = kn;
            if (kn > res.max_keep_rows) res.max_keep_rows = kn;
            ++kept_count;
        }
        res.kept_count = kept_count;
        res.total_rows = total_rows;
        return res;
    }

    if (max_rows == 0) {
        return res;
    }

    if (max_rows < n) {
        auto pos_end = std::stable_partition(entries.begin(), entries.end(),
                                             [](const Entry& e) { return e.keep_n > 0; });
        const size_t pos_count = static_cast<size_t>(pos_end - entries.begin());
        const size_t keep = std::min(max_rows, pos_count);
        for (size_t i = 0; i < keep; ++i) {
            auto& e = entries[i];
            if (e.keep_n > 1) {
                e.keep_n = 1;
                e.keep_start = e.end_pos - 1;
            }
            e.row_base = i;
        }
        res.kept_count = keep;
        res.total_rows = keep;
        if (keep > 0) {
            res.min_keep_rows = 1u;
            res.max_keep_rows = 1u;
        }
        res.fair_shared = (keep > 0);
        return res;
    }

    std::vector<size_t> alloc(n, 0);
    std::vector<uint8_t> done(n, 0);
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return entries[a].keep_n < entries[b].keep_n;
    });

    size_t rem_rows = max_rows;
    size_t rem_cnt = n;
    for (size_t idx = 0; idx < n; ++idx) {
        const size_t i = order[idx];
        const size_t want = (entries[i].keep_n > 0) ? static_cast<size_t>(entries[i].keep_n) : 0u;
        const size_t share = rem_rows / rem_cnt;
        if (want <= share) {
            alloc[i] = want;
            done[i] = 1u;
            rem_rows -= want;
            --rem_cnt;
        } else {
            const size_t extra = rem_rows % rem_cnt;
            size_t given = 0;
            for (size_t j = 0; j < n; ++j) {
                if (done[j]) continue;
                const size_t give = share + (given < extra ? 1u : 0u);
                alloc[j] = std::min(static_cast<size_t>(entries[j].keep_n), give);
                done[j] = 1u;
                ++given;
            }
            break;
        }
    }

    size_t total_rows = 0;
    for (size_t i = 0; i < n; ++i) {
        auto& e = entries[i];
        const int64_t a = static_cast<int64_t>(alloc[i]);
        if (a < e.keep_n) {
            e.keep_start = e.end_pos - a;
            e.keep_n = a;
        }
        e.row_base = total_rows;
        total_rows += alloc[i];
        if (i == 0 || alloc[i] < res.min_keep_rows) res.min_keep_rows = alloc[i];
        if (alloc[i] > res.max_keep_rows) res.max_keep_rows = alloc[i];
    }
    res.kept_count = n;
    res.total_rows = total_rows;
    res.fair_shared = true;
    return res;
}

#if defined(STRATA_MUSE_BATCH_DF2_PLAN_ONLY)
}  // namespace muse_batch_df2_cuda_detail
}  // namespace strata::poly
#else

inline std::atomic<int>& cuda_muse_batch_df2_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& cuda_muse_batch_df2_max_c_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& cuda_muse_batch_df2_max_r_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& cuda_muse_batch_df2_max_w_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& cuda_df2_ring_cache_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline constexpr size_t kCoDf2SoftKeepBytes = size_t(256) << 20;
inline constexpr size_t kCoDf2HardMaxBytes = size_t(1024) << 20;

inline std::atomic<size_t>& cuda_muse_co_df2_max_bytes_override_slot() noexcept {
    static std::atomic<size_t> ov{0};
    return ov;
}

inline std::atomic<size_t>& cuda_muse_co_df2_soft_keep_bytes_override_slot() noexcept {
    static std::atomic<size_t> ov{0};
    return ov;
}

inline size_t cuda_muse_co_df2_soft_keep_bytes() noexcept {
    const size_t ov = cuda_muse_co_df2_soft_keep_bytes_override_slot().load(std::memory_order_relaxed);
    return ov > 0 ? ov : kCoDf2SoftKeepBytes;
}

inline bool cuda_muse_batch_df2_flag_on(bool nvfp4_dense_on = false) noexcept {
    const int ov = cuda_muse_batch_df2_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = strata::poly::env::env_tri("STRATA_CUDA_MUSE_BATCH_DF2");
    if (env >= 0) return env != 0;
    const auto td = cuda_detail::active_cuda_tier_defaults();
    if (!td.cuda_muse_batch_df2) return false;
    if (td.cuda_muse_batch_df2_nvfp4_only && !nvfp4_dense_on) return false;
    return true;
}

inline int cuda_muse_batch_df2_max_c(bool nvfp4_wide = false) noexcept {
    const int ov = cuda_muse_batch_df2_max_c_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return (ov == 0) ? 0 : std::clamp(ov, 1, DFlash2Drafter::kMaxBatchSlots);
    const int tier_c = cuda_detail::active_cuda_tier_defaults().cuda_muse_batch_df2_max_c;
    if (tier_c > 0) return std::clamp(tier_c, 1, DFlash2Drafter::kMaxBatchSlots);
    return nvfp4_wide ? 32 : 8;
}

inline int cuda_muse_batch_df2_max_r(bool nvfp4_wide = false) noexcept {
    const int ov = cuda_muse_batch_df2_max_r_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return std::clamp(ov, 16, 256);
    const int tier_r = cuda_detail::active_cuda_tier_defaults().cuda_muse_batch_df2_max_r;
    if (tier_r > 0) return std::clamp(tier_r, 16, 256);
    return nvfp4_wide ? 256 : 64;
}

inline int cuda_muse_batch_df2_max_w() noexcept {
    const int ov = cuda_muse_batch_df2_max_w_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return (ov == 0) ? 0 : std::clamp(ov, 1, DFlash2Drafter::kMaxBlockDrafts);
    return 0;
}

inline bool cuda_df2_ring_cache_enabled(bool nvfp4_dense_on = false) noexcept {
    const int ov = cuda_df2_ring_cache_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return cuda_muse_batch_df2_flag_on(nvfp4_dense_on);
}

/// Auto per-slot draft depth W(C) policy for CUDA MuseGlimmer (block_size=16):
/// preserves Q4_K default W <= 7 when MAX_W is unset and max_r <= 64, while unlocking W <= 15 when
/// explicit MAX_W is set or max_r > 64.
inline int cuda_muse_batch_df2_auto_w(int n_active, int max_r) noexcept {
    const int explicit_w = cuda_muse_batch_df2_max_w();
    if (explicit_w > 0) return explicit_w;
    const int per_slot = (n_active > 0) ? (max_r / n_active - 1) : 1;
    const int hi = (max_r > 64) ? DFlash2Drafter::kMaxBlockDrafts : 7;
    return std::clamp(per_slot, 1, hi);
}

}  // namespace muse_batch_df2_cuda_detail

void MuseGlimmer::set_cuda_df2_ring_cache_for_test(int mode) noexcept {
    muse_batch_df2_cuda_detail::cuda_df2_ring_cache_override_slot().store(mode, std::memory_order_relaxed);
}

void MuseGlimmer::set_co_df2_max_bytes_for_test(size_t bytes) noexcept {
    muse_batch_df2_cuda_detail::cuda_muse_co_df2_max_bytes_override_slot().store(bytes, std::memory_order_relaxed);
}

void MuseGlimmer::set_co_df2_soft_keep_bytes_for_test(size_t bytes) noexcept {
    muse_batch_df2_cuda_detail::cuda_muse_co_df2_soft_keep_bytes_override_slot().store(
        bytes, std::memory_order_relaxed);
}

bool MuseGlimmer::supports_batch_df2() const {
    return muse_batch_df2_cuda_detail::cuda_muse_batch_df2_flag_on(nvfp4_dense_on_) &&
           muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_c(nvfp4_wide_batch_df2_active()) > 0 &&
           df2_ != nullptr &&
           !next_ && !split_ && !pass_ && !opt_.dump &&
           opt_.batch > 0 &&
           (opt_.batch + 1) <= DFlash2Drafter::kMaxSlotRings &&
           df2_->config().block_size == 16 &&
           head_dim_ == 128;
}

bool MuseGlimmer::ro_step_verify_supported() const {
    return supports_batch_df2();
}

int MuseGlimmer::batch_window_rows_cap() const {
    return supports_batch_df2() ? muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_r(nvfp4_wide_batch_df2_active()) : 0;
}

int MuseGlimmer::batch_df2_max_active_seqs() const {
    return supports_batch_df2() ? muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_c(nvfp4_wide_batch_df2_active()) : 0;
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
    if (!d_df2_ring_ && !h_df2_ring_) init_df2_tap_ring();
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window
                             ? std::min<int64_t>(df2_->config().sliding_window, df2_ring_cap_)
                             : df2_ring_cap_;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
    if (d_df2_ring_) {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer df2 ring slot tap event");
        ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0),
           "muse_glimmer df2 ring slot wait tap");
        while (cur < end) {
            const int rslot = (int) (cur % df2_ring_cap_);
            const int m = (int) std::min<int64_t>(end - cur, (int64_t) (df2_ring_cap_ - rslot));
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
        const int rslot = (int) (cur % df2_ring_cap_);
        const int m =
            (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (df2_ring_cap_ - rslot)});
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
#if defined(STRATA_POLY_MUSE_CUDA_CO_DF2)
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
#if defined(STRATA_POLY_MUSE_CUDA_CO_DF2)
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
    if (!supports_batch_df2() || !df2_ || !seqs || !anchors || n <= 0 || stride < 1) return false;
    if (STRATA_DENSE_VMM_UNLIKELY(dense_restore_pending_)) ensure_dense_resident_or_throw();
    flush_co_read_deferred();
    ensure_ro_step_verify();
    if (df2_ring_dirty_) flush_df2_ring_slot();

    const int max_r = muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_r(nvfp4_wide_batch_df2_active());
    int nd = std::min({stride, df2_->block_size() - 1, DFlash2Drafter::kMaxBlockDrafts,
                       muse_batch_df2_cuda_detail::cuda_muse_batch_df2_auto_w(n, max_r)});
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

    auto& bctx = batch_dflash2_draw_context();
    if (bctx.active && (n > BatchDFlash2DrawContext::kMaxReqs || bctx.n_reqs != n)) {
        bctx.active = false;
        bctx.valid = false;
    }
    struct ChunkOffGuard {
        BatchDFlash2DrawContext& ctx;
        ~ChunkOffGuard() noexcept {
            if (ctx.chunk_off != 0) ctx.chunk_off = 0;
        }
    } chunk_off_guard{bctx};

    const int max_chunk = std::max(1, std::min(DFlash2Drafter::kMaxBatchReqs, df2_->max_batch_slots()));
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
            if (bctx.active) bctx.valid = false;
            throw std::runtime_error("MuseGlimmer DFlash2 draft_batch failed: " + err);
        }
        if (counts_out) {
            for (int i = 0; i < chunk; ++i) counts_out[off + i] = nd;
        }
    }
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
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    MuseDf2SeqState& st = df2_seqs_[(size_t) bound_];
    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (st.pending_n > 0) {
        if (st.pending_pos0 + st.pending_n == pos_) {
            // Flush batch-landing taps through context_slot so solo draft()'s graph_taps stays bound to df2_->landing().
            if (st.pending_n > DFlash2Drafter::kMaxBlockRows || st.pending_from_batch) {
                flush_df2_seq_pending(bound_);
            } else {
                ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0),
                   "muse_glimmer df2 wait tap");
                n_new = st.pending_n;
                pos0 = st.pending_pos0;
                taps = df2_->landing();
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

    int32_t toks[DFlash2Drafter::kMaxBlockDrafts] = {};
    float probs[DFlash2Drafter::kMaxBlockDrafts] = {};
    std::string err;
    if (!df2_->draft_slot(bound_, taps, n_new, pos0, token, toks, probs, err)) {
        throw std::runtime_error("MuseGlimmer DFlash2 slot draft failed: " + err);
    }
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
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
    return supports_batch_df2() && muse_batch_df2_cuda_detail::cuda_df2_ring_cache_enabled(nvfp4_dense_on_);
}

void MuseGlimmer::on_state_saved(const uint8_t* state, size_t bytes, int64_t pos) {
    if (!supports_batch_df2() || !muse_batch_df2_cuda_detail::cuda_df2_ring_cache_enabled(nvfp4_dense_on_)) return;
    if (!df2_ || !state || bytes == 0 || pos < 32) return;
    flush_co_read_deferred();
    ensure_df2_seqs();
    if (bound_ < 0 || bound_ >= (int) df2_seqs_.size() || bound_ >= DFlash2Drafter::kMaxSlotRings) return;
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
    if (df2_ring_dirty_ && df2_ring_owner_seq_ == bound_ &&
        df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
        upload_df2_ring_slot(bound_, df2_ring_start_, df2_ring_end_ - df2_ring_start_);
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
    if (!supports_batch_df2() || !muse_batch_df2_cuda_detail::cuda_df2_ring_cache_enabled(nvfp4_dense_on_)) return;
    if (!df2_ || !state || bytes == 0 || pos < 32 || df2_ring_cache_.empty()) return;
    const size_t rbytes = df2_->slot_ring_bytes();
    if (rbytes == 0) return;
    if (bound_ < 0 || bound_ >= DFlash2Drafter::kMaxSlotRings) return;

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
    const int df2_limit = DFlash2Drafter::kMaxSlotRings;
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
        try { untrack_dev_alloc(co_df2_dev_buf_); } catch (...) {}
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
    if (!df2_ || !supports_batch_df2()) {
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

    const int total_seqs = (lead_n > 0 ? 1 : 0) + std::max(0, n_co);
    if (n_co <= 0 || total_seqs <= 0 || total_seqs > batch_df2_max_active_seqs()) {
        return;
    }

    ensure_df2_seqs();
    const int64_t keep = df2_->config().use_sliding_window
                             ? std::min<int64_t>(df2_->config().sliding_window, kDf2Ring)
                             : kDf2Ring;
    const int df2_limit = std::min<int>((int) df2_seqs_.size(), DFlash2Drafter::kMaxSlotRings);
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
        muse_batch_df2_cuda_detail::cuda_muse_co_df2_max_bytes_override_slot().load(std::memory_order_relaxed);
    size_t co_df2_max_bytes = muse_batch_df2_cuda_detail::kCoDf2SoftKeepBytes;
    if (test_override > 0) {
        co_df2_max_bytes = test_override;
    } else {
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(device_) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t eff_free = vram_cap_free_bytes(sizing_free_bytes(free_b), device_);
            size_t soft_floor = muse_batch_df2_cuda_detail::kCoDf2SoftKeepBytes;
            if (opt_.max_vram_mib > 0) soft_floor = std::min(soft_floor, eff_free / 8);
            co_df2_max_bytes = std::max(soft_floor,
                                        std::min(muse_batch_df2_cuda_detail::kCoDf2HardMaxBytes, eff_free / 8));
        } else {
            (void) cudaGetLastError();
        }
    }

    const size_t orig_size = co_df2_seqs_.size();
    const size_t max_rows = co_df2_max_bytes / tap_bytes;
    const bool fair_share = (test_override == 0) &&
                            cuda_detail::cuda_autotune_enabled() &&
                            cuda_detail::active_cuda_tier_defaults().cuda_muse_co_df2_fair_share;
    const auto plan = muse_batch_df2_cuda_detail::plan_co_df2_entries(co_df2_seqs_, max_rows, fair_share);
    const size_t total_rows = plan.total_rows;
    const size_t kept_count = plan.kept_count;
    if (kept_count < orig_size || plan.fair_shared) {
        static bool logged_fair = false;
        static bool logged_drop = false;
        if (test_override == 0) {
            if (plan.fair_shared && kept_count < orig_size) {
                if (!logged_drop) {
                    logged_drop = true;
                    std::fprintf(stderr,
                                 "strata-poly: MuseGlimmer: co-read DFlash2 tap buffer fair-shared %zu/%zu seqs "
                                 "(%zu..%zu tail rows) within %.0f MiB cap; remaining slots fall back to cold\n",
                                 kept_count, orig_size, plan.min_keep_rows, plan.max_keep_rows,
                                 (double) co_df2_max_bytes / 1048576.0);
                }
            } else if (plan.fair_shared) {
                if (!logged_fair) {
                    logged_fair = true;
                    std::fprintf(stderr,
                                 "strata-poly: MuseGlimmer: co-read DFlash2 tap buffer fair-shared %zu/%zu seqs "
                                 "(%zu..%zu tail rows) within %.0f MiB cap\n",
                                 kept_count, orig_size, plan.min_keep_rows, plan.max_keep_rows,
                                 (double) co_df2_max_bytes / 1048576.0);
                }
            } else if (!logged_drop) {
                logged_drop = true;
                std::fprintf(stderr,
                             "strata-poly: MuseGlimmer: co-read DFlash2 tap buffer kept %zu/%zu seqs "
                             "within %.0f MiB cap; remaining slots fall back to cold\n",
                             kept_count, orig_size, (double) co_df2_max_bytes / 1048576.0);
            }
        }
        if (kept_count < orig_size) {
            for (size_t i = kept_count; i < orig_size; ++i) {
                invalidate_df2_slot(co_df2_seqs_[i].seq, /*reset_to_zero=*/false);
            }
            co_df2_seqs_.resize(kept_count);
        }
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
        track_dev_alloc(dev_ptr, need_bytes);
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
             co_df2_dev_cap_rows_ * tap_bytes > muse_batch_df2_cuda_detail::cuda_muse_co_df2_soft_keep_bytes())) {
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
            co_df2_dev_cap_rows_ * tap_bytes > muse_batch_df2_cuda_detail::cuda_muse_co_df2_soft_keep_bytes()) {
            free_co_df2_dev_buf();
        }
    }
}

}  // namespace strata::poly

#endif  // !defined(STRATA_MUSE_BATCH_DF2_PLAN_ONLY)

#endif
