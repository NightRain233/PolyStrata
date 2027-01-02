// src/poly/qwen4_cuda_bmtp_ro.cpp - Qwen4 multi-slot read-only GDN/PLE verify stash management,
// commit helper, and opt-in CUDA 1-step Batch-MTP read-only GDN/PLE verify admission.
#include "qwen4.hpp"
#include "cuda_cpasync_ca.hpp"
#include "cuda_step_r64.hpp"
#include "gdn_ro_wide_cuda.cuh"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "vram_physical.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

bool Qwen4::bmtp_gdn_ro_layout_ok() const noexcept {
    if (!steps_guesses() || split_ || next_ != nullptr || Engine::pass_ != nullptr || loop_on() || opt_.batch <= 0 ||
        s_dim_ != 128 || n_gdn_slots_ <= 0 || state_ == nullptr) {
        return false;
    }
    int gdn_count = 0;
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il)) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn) {
            if (!B.wqkv_gate.p || !B.beta_alpha.p || S.past == nullptr || S.s == nullptr) return false;
            ++gdn_count;
        }
    }
    if (gdn_count <= 0) return false;
    if (has_ple_ && runs(ple_layer_)) {
        const int hlen = (ple_conv_k_ - 1) * ple_dil_;
        const Block& PB = blocks_[(size_t) ple_layer_];
        if (hlen < 1 || hlen > 16 || !PB.ple_conv1d.p || PB.ple_hist == nullptr) return false;
    }
    return true;
}

bool Qwen4::alloc_batch_gdn_ple_ro_stash(int max_rows, bool check_vram_headroom, size_t* out_bytes) {
    if (max_rows <= 0) return false;
    if (d_batch_gdn_ro_ != nullptr && batch_ro_alloc_rows_ >= max_rows) return false;

    int count = 0;
    for (const CacheSlot& S : slots_) {
        if (runs(S.il) && blocks_[(size_t) S.il].gdn) ++count;
    }
    if (count <= 0) return false;

    const auto lay = compute_gdn_ro_pingpong_layout(max_rows, conv_dim_, v_heads_, count);
    if (lay.stride_f == 0) return false;
    const size_t total_bytes = lay.one_slot_bytes;
    const size_t table_bytes = (size_t) count * sizeof(Q4BatchGdnRoLayer);
    const size_t ple_bytes =
        (has_ple_ && runs(ple_layer_)) ? ((size_t) max_rows * (size_t) hc_dim_ * sizeof(float)) : 0u;

    if (check_vram_headroom) {
        if (!all_cached()) {
            std::fprintf(stderr, "strata-poly: qwen4: batch-MTP GDN RO verify skipped (partial expert cache)\n");
            return false;
        }
        const size_t need_bytes = total_bytes + table_bytes + ple_bytes;
        const size_t min_margin = (size_t(256) << 20);
        const size_t res_bytes = reserve_mib_ > 0 ? (size_t(reserve_mib_) << 20) : 0u;
        const size_t post_cache = post_cache_vram_breakdown().total();
        const size_t reserve_margin = std::max(min_margin, res_bytes) + post_cache;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata-poly: qwen4: batch-MTP GDN RO verify skipped (cudaMemGetInfo failed)\n");
            return false;
        }
        free_b = wddm_clamp_free_bytes(free_b);
        if (vram_physical_) free_b = sizing_free_bytes(free_b);
        free_b = cuda_uma_clamp_free(free_b, total_b);
        free_b = hip_uma_guard_free_bytes(free_b, false);
        free_b = vram_cap_free_bytes(free_b, device_);
        if (free_b <= reserve_margin || (free_b - reserve_margin) < need_bytes) {
            std::fprintf(stderr,
                         "strata-poly: qwen4: batch-MTP GDN RO verify skipped "
                         "(need %.1f MiB + %.0f MiB reserve, %.1f MiB free)\n",
                         (double) need_bytes / 1048576.0, (double) reserve_margin / 1048576.0,
                         (double) free_b / 1048576.0);
            return false;
        }
    }

#if !defined(STRATA_USE_HIP)
    const bool upgrading = (d_batch_gdn_ro_ != nullptr || d_batch_gdn_ro_slot1_ != nullptr ||
                            batch_gdn_ro_buf_ != nullptr || batch_ple_ro_in_ != nullptr);
    if (upgrading) {
        flush_pending_lazy_gdn_commit();
        lazy_gdn_commit_.clear();
    }
#else
    const bool upgrading = (d_batch_gdn_ro_ != nullptr || batch_gdn_ro_buf_ != nullptr || batch_ple_ro_in_ != nullptr);
#endif

    void* new_buf = nullptr;
    void* new_table = nullptr;
    void* new_ple = nullptr;
    struct Rollback {
        Qwen4* self;
        void*& buf;
        void*& table;
        void*& ple;
        bool armed = true;
        ~Rollback() {
            if (!armed) return;
            try {
                self->dfree_tracked(ple);
                self->dfree_tracked(table);
                self->dfree_tracked(buf);
            } catch (...) {
            }
        }
    } rollback{this, new_buf, new_table, new_ple};

    new_buf = dmalloc(total_bytes, "batch GDN RO verify stash");
    new_table = dmalloc(table_bytes, "batch GDN RO layer table");
    if (ple_bytes > 0) {
        new_ple = dmalloc(ple_bytes, "batch PLE RO verify stash");
    }

    std::vector<Q4BatchGdnRoLayer> new_h_rows;
    new_h_rows.reserve((size_t) count);
    float* cur = (float*) new_buf;
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il) || !blocks_[(size_t) S.il].gdn) continue;
        Q4BatchGdnRoLayer rl{};
        rl.past_off = (size_t) (S.past - state_);
        rl.state_off = (size_t) (S.s - state_);
        rl.raw_qkv = cur;
        rl.qkv = cur + lay.raw_f;
        rl.alpha = cur + lay.raw_f + lay.qkv_f;
        rl.beta = cur + lay.raw_f + lay.qkv_f + lay.ab_f;
        cur += lay.per_layer_f;
        new_h_rows.push_back(rl);
    }
    h2d(new_table, new_h_rows.data(), table_bytes);

    if (upgrading) sync_st("upgrade batch GDN RO stash");

    void* old_buf = batch_gdn_ro_buf_;
    void* old_table = d_batch_gdn_ro_;
    void* old_ple = batch_ple_ro_in_;
#if !defined(STRATA_USE_HIP)
    void* old_slot1 = d_batch_gdn_ro_slot1_;
    d_batch_gdn_ro_slot1_ = nullptr;
    batch_gdn_ro_slot_stride_f_ = 0;
    last_ro_verify_slot_ = 0;
#endif

    int ro_idx = 0;
    for (CacheSlot& S : slots_) {
        if (!runs(S.il) || !blocks_[(size_t) S.il].gdn) continue;
        S.gdn_ro_idx = ro_idx++;
    }
    batch_gdn_ro_buf_ = (float*) new_buf;
    d_batch_gdn_ro_ = (Q4BatchGdnRoLayer*) new_table;
    batch_ple_ro_in_ = (float*) new_ple;
    h_batch_gdn_ro_ = std::move(new_h_rows);
    batch_gdn_ro_count_ = count;
    batch_ro_alloc_rows_ = max_rows;
    rollback.armed = false;

    dfree_tracked(old_ple);
#if !defined(STRATA_USE_HIP)
    dfree_tracked(old_slot1);
#endif
    dfree_tracked(old_table);
    dfree_tracked(old_buf);

    if (out_bytes) *out_bytes = total_bytes + ple_bytes;
    return true;
}

#endif

int Qwen4::step_bmtp_gdn_ro_max_rows() const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!d_batch_gdn_ro_ || batch_gdn_ro_count_ <= 0 || batch_ro_alloc_rows_ <= 0) return 0;
    if (!bmtp_gdn_ro_layout_ok()) return 0;
    if (has_ple_ && runs(ple_layer_) && batch_ple_ro_in_ == nullptr) return 0;
    return batch_ro_alloc_rows_;
#else
    return 0;
#endif
}

void Qwen4::maybe_alloc_bmtp_gdn_ro_post_cache() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!prefill_q8::q8p_wide_tc_enabled() && poly::cuda_cpasync_ca_enabled()) {
        prefill_q8::warm_mmvq();
    }
    if (poly::cuda_bmtp_gdn_ro_enabled() && bmtp_gdn_ro_layout_ok() &&
        batch_ro_alloc_rows_ < poly::kCudaStepR64MaxRows) {
        size_t ro_bytes = 0;
        if (alloc_batch_gdn_ple_ro_stash(poly::kCudaStepR64MaxRows, /*check_vram_headroom=*/true, &ro_bytes)) {
            upgrade_step_ro_verify_pingpong();
            sync_st("bmtp_gdn_ro post-cache");
            std::fprintf(stderr,
                         "strata-poly: qwen4: batch-MTP GDN RO verify active (%d layers, max_rows=%d, %.1f MiB RO stash)\n",
                         batch_gdn_ro_count_, batch_ro_alloc_rows_, (double) ro_bytes / 1048576.0);
        }
    }
#endif
}

bool Qwen4::step_ro_verify_supported() const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#if defined(STRATA_USE_HIP)
    if (!supports_batch_df2()) return false;
#else
    if (!supports_batch_df2() && !cuda_chain_mtp_ro_needed()) return false;
#endif
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il)) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn && (!B.wqkv_gate.p || !B.beta_alpha.p)) return false;
    }
    return true;
#else
    return false;
#endif
}

void Qwen4::alloc_step_ro_verify() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!step_ro_verify_supported() || d_batch_gdn_ro_ != nullptr) return;
    const bool for_df2 = supports_batch_df2();
#if defined(STRATA_USE_HIP)
    if (!for_df2) return;
#else
    if (!for_df2 && !cuda_chain_mtp_ro_needed()) return;
#endif
    if (for_df2) {
        std::string err;
        if (!df2_->ensure_slot_rings(sequences(), err)) {
            std::fprintf(stderr, "strata-poly: qwen4: batch DFlash2 disabled (%s)\n", err.c_str());
            batch_df2_on_ = false;
            return;
        }
        df2_slot_synced_pos_.assign((size_t) sequences(), 0);
        df2_slot_warm_tokens_.assign((size_t) sequences(), 0);
    }

    const int tap_rows = batch_ro_max_rows();
    int ro_max = tap_rows;
#if !defined(STRATA_USE_HIP)
    if (poly::cuda_bmtp_gdn_ro_enabled() && bmtp_gdn_ro_layout_ok()) {
        ro_max = std::max(ro_max, poly::kCudaStepR64MaxRows);
    }
#endif
    size_t ro_bytes = 0;
    if (!alloc_batch_gdn_ple_ro_stash(ro_max, /*check_vram_headroom=*/false, &ro_bytes)) return;

    size_t tap_bytes = 0;
    if (for_df2) {
        tap_bytes = (size_t) tap_rows * (size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float);
        d_batch_df2_step_taps_ = (float*) dmalloc(tap_bytes, "batch DFlash2 step taps");
        batch_df2_tap_rows_ = tap_rows;
    }
#if !defined(STRATA_USE_HIP)
    upgrade_step_ro_verify_pingpong();
#endif

    if (for_df2) {
        std::fprintf(stderr,
                     "strata-poly: qwen4: native batch DFlash2 active (%d slot rings, max_rows=%d, %.1f MiB RO stash)\n",
                     df2_->num_slot_rings(), tap_rows, (double) (ro_bytes + tap_bytes) / 1048576.0);
#if !defined(STRATA_USE_HIP)
        if (poly::cuda_bmtp_gdn_ro_enabled() && bmtp_gdn_ro_layout_ok()) {
            std::fprintf(stderr,
                         "strata-poly: qwen4: batch-MTP GDN RO verify active (%d layers, max_rows=%d, %.1f MiB RO stash)\n",
                         batch_gdn_ro_count_, batch_ro_alloc_rows_, (double) ro_bytes / 1048576.0);
        }
#endif
    } else {
        const char* mode_str =
            (cuda_batch_mtp_cfg_.mode == poly::CudaBatchMtpMode::kAuto)
                ? "auto"
                : (cuda_batch_mtp_cfg_.fixed_k == 3 ? "k=3" : "k=2");
        std::fprintf(stderr,
                     "strata-poly: qwen4: CUDA chained batch MTP RO-GDN/PLE verify active (mode=%s, max_rows=%d, %.1f MiB RO stash)\n",
                     mode_str, ro_max, (double) ro_bytes / 1048576.0);
    }
#endif
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
bool Qwen4::step_ro_lazy_pingpong_ready() const noexcept {
    return d_batch_gdn_ro_ && d_batch_gdn_ro_slot1_ && batch_gdn_ro_slot_stride_f_ > 0u &&
           ((batch_gdn_ro_slot_stride_f_ & 3u) == 0u) && !gdn_state_bf16_ && s_dim_ == 128 &&
           !opt_.dump && poly::cuda_gdn_ro_wide_enabled();
}

void Qwen4::upgrade_step_ro_verify_pingpong() {
    if (!d_batch_gdn_ro_ || !batch_gdn_ro_buf_ || batch_gdn_ro_slot_stride_f_ > 0 || batch_gdn_ro_count_ <= 0 ||
        batch_ro_alloc_rows_ <= 0 || gdn_state_bf16_ || s_dim_ != 128 || opt_.dump || !poly::cuda_gdn_ro_wide_enabled())
        return;
    const auto lay = compute_gdn_ro_pingpong_layout(batch_ro_alloc_rows_, conv_dim_, v_heads_, batch_gdn_ro_count_);
    size_t free_b = 0, total_b = 0;
    if (lay.stride_f == 0 || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    free_b = cuda_uma_clamp_free(free_b, total_b);
    free_b = vram_cap_free_bytes(free_b, device_);
    if (free_b < 2 * lay.one_slot_bytes + (size_t(4) << 30)) return;
    for (const Q4BatchGdnRoLayer& rl : h_batch_gdn_ro_) if ((rl.state_off & 3u) != 0u) return;
    float* new_buf = (float*) dmalloc(2 * lay.one_slot_bytes, "batch GDN RO verify ping-pong stash");
    auto* slot1_tbl =
        (Q4BatchGdnRoLayer*) dmalloc(h_batch_gdn_ro_.size() * sizeof(Q4BatchGdnRoLayer), "batch GDN RO slot1 table");
    std::vector<Q4BatchGdnRoLayer> h_slot0, h_slot1;
    build_gdn_ro_pingpong_tables(h_batch_gdn_ro_, new_buf, lay, h_slot0, h_slot1);
    h2d(d_batch_gdn_ro_, h_slot0.data(), h_slot0.size() * sizeof(Q4BatchGdnRoLayer));
    h2d(slot1_tbl, h_slot1.data(), h_slot1.size() * sizeof(Q4BatchGdnRoLayer));
    h_batch_gdn_ro_ = std::move(h_slot0);
    void* old_buf = batch_gdn_ro_buf_;
    batch_gdn_ro_buf_ = new_buf;
    d_batch_gdn_ro_slot1_ = slot1_tbl;
    batch_gdn_ro_slot_stride_f_ = lay.stride_f;
    dfree_tracked(old_buf);
}

void Qwen4::flush_lazy_gdn_entries(const std::vector<GdnLazyCommitState::PendingSeq>& entries, int slot) {
    if (entries.empty() || !d_batch_gdn_ro_ || batch_gdn_ro_count_ <= 0) return;
    const Q4BatchGdnRoLayer* d_ro = (slot && d_batch_gdn_ro_slot1_) ? d_batch_gdn_ro_slot1_ : d_batch_gdn_ro_;
    for (size_t base = 0; base < entries.size(); base += (size_t) Q4BatchCommitSegs::kMax) {
        Q4BatchCommitSegs segs{};
        pack_gdn_lazy_commit_chunk(entries, base, (size_t) Q4BatchCommitSegs::kMax, segs);
        q4_gdn_commit_segs_all_layers(d_ro, batch_gdn_ro_count_, segs, s_dim_, v_heads_, k_heads_, st_,
                                      /*state_bf16=*/false, /*do_state=*/true, /*do_conv=*/false);
    }
}

void Qwen4::flush_pending_lazy_gdn_commit() {
    last_ro_verify_slot_ = 0;
    if (!lazy_gdn_commit_.has_pending()) return;
    std::vector<GdnLazyCommitState::PendingSeq> pending;
    int slot = 0;
    if (lazy_gdn_commit_.take_all_pending(pending, slot)) flush_lazy_gdn_entries(pending, slot);
}
#endif

void Qwen4::commit_step_ro_verify(const int* seqs, const int* first, const int* kept, const int32_t* tokens,
                                  const int64_t* pos0, int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (n <= 0 || !d_batch_gdn_ro_ || batch_gdn_ro_count_ <= 0) return;
#if !defined(STRATA_USE_HIP)
    const uint8_t cur_slot = last_ro_verify_slot_;
    if (lazy_gdn_commit_.has_pending()) flush_pending_lazy_gdn_commit();
    const Q4BatchGdnRoLayer* d_ro = (cur_slot && d_batch_gdn_ro_slot1_) ? d_batch_gdn_ro_slot1_ : d_batch_gdn_ro_;
    float* state_bases[GdnLazyCommitState::kMaxSeqs] = {};
    const bool can_lazy = step_ro_lazy_pingpong_ready() && n <= GdnLazyCommitState::kMaxSeqs && [&]() {
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            state_bases[i] = (s == bound_) ? state_ : ((s >= 0 && s < (int) seqs_.size()) ? seqs_[(size_t) s].state : nullptr);
        }
        return GdnLazyCommitState::can_arm(seqs, first, kept, state_bases, n);
    }();
#else
    const Q4BatchGdnRoLayer* d_ro = d_batch_gdn_ro_;
    constexpr bool can_lazy = false;
#endif
    bool any_keep_all = false;
    for (int base = 0; base < n; base += Q4BatchCommitSegs::kMax) {
        Q4BatchCommitSegs segs{};
        bool any_keep = false;
        const int end = std::min(n, base + Q4BatchCommitSegs::kMax);
        for (int i = base; i < end; ++i) {
            const int s = seqs[i];
            const int k = kept[i];
            if (k > 0) any_keep = true;
            const int idx = segs.n_segs++;
            segs.first[idx] = first[i];
            segs.keep[idx] = k;
            segs.state_base[idx] = (s == bound_) ? state_ : seqs_[(size_t) s].state;
        }
        if (!any_keep) continue;
        any_keep_all = true;
        q4_gdn_commit_segs_all_layers(d_ro, batch_gdn_ro_count_, segs, s_dim_, v_heads_, k_heads_, st_,
                                      gdn_state_bf16_, /*do_state=*/!can_lazy, /*do_conv=*/true);
        if (has_ple_ && runs(ple_layer_) && batch_ple_ro_in_) {
            const size_t ple_off = (size_t) (blocks_[(size_t) ple_layer_].ple_hist - state_);
            q4_ple_hist_commit_segs(batch_ple_ro_in_, ple_off, segs, hc_dim_, ple_conv_k_, ple_dil_, st_);
        }
    }
#if !defined(STRATA_USE_HIP)
    if (can_lazy) (void) lazy_gdn_commit_.arm(cur_slot, seqs, first, kept, state_bases, n);
#endif
    if (any_keep_all && has_ple_ && runs(ple_layer_) && batch_ple_ro_in_ && tokens != nullptr && pos0 != nullptr) {
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const int k = kept[i];
            if (k <= 0 || s < 0 || (size_t) s >= ple_ring_.size()) continue;
            auto& rg = ple_ring_[(size_t) s];
            for (int j = 0; j < k; ++j) {
                rg[(size_t) ((pos0[i] + j) & (kPleRing - 1))] = tokens[first[i] + j];
            }
        }
    }
#else
    (void) seqs;
    (void) first;
    (void) kept;
    (void) tokens;
    (void) pos0;
    (void) n;
#endif
}

}  // namespace strata::poly
