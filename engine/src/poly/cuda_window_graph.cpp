// src/poly/cuda_window_graph.cpp - Pillar D1: CUDA single-graph window(t) capture & replay
// (`Engine::try_cuda_window_full_graph`).
#include "engine_internal.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include "cuda_sm120_solo_decode_policy.hpp"
#include "gpu_topk.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"
#endif

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

bool Engine::try_cuda_window_full_graph(const int32_t* tokens, int t, bool picks, bool want_fuse,
                                        const PolyTreeSpec* tree, bool keep_logits, const PolyTreeSpec16* tree16,
                                        bool topk) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    (void) tokens;
    (void) t;
    (void) picks;
    (void) want_fuse;
    (void) tree;
    (void) keep_logits;
    (void) tree16;
    (void) topk;
    return false;
#else
    const bool was_synced = std::exchange(full_graph_synced_, false);
    if (!poly::cuda_window_full_graph_enabled() || !full_graph_enabled() || next_ || pass_ || block_pass_ ||
        !opt_.graphs || !can_record(t) || opt_.dump || prompt_scratch_ || !all_cached() || bell_on(t) ||
        !window_full_graph_ready() || is_dmtp_active()) {
        return false;
    }
    // Linear solo verify window only (tree / tree16 / out-of-range fall back cleanly to Engine::window()).
    if ((tree != nullptr && !tree->is_linear) || (tree16 != nullptr && !tree16->is_linear) ||
        t < 1 || t > opt_.window || t >= kStageRows) {
        return false;
    }
    for (int i = 0; i < t; ++i) {
        if (image_at(pos_ + i)) return false;
        if (tokens[i] < 0 || tokens[i] >= n_vocab_)
            throw std::runtime_error("a token id is outside the vocabulary");
    }
    if (pos_ + t > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");

    const bool eff_want_fuse = want_fuse;
    lock_idle_.store(false, std::memory_order_relaxed);
    mind_card_vram(/*allow_grow=*/false, /*mid_gen=*/true);
    cover(eff_want_fuse && block_guess_ ? std::min<int64_t>(opt_.max_context, pos_ + t + draft_block_cap())
                                        : (pos_ + t));
    graph_room();
    if (!all_cached() || rec_off_ > 0 || rec_short_) return false;
    if (!was_synced) sync_st("window");

    moe_left_ = false;
    moe_left_scale_ = nullptr;
    reset_call_state();
    lock_settle();
    if (!custom_moe_in_head() && !card_moe(t)) return false;

    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.fixed) return false;
        if (!L.moe) continue;
        if (L.card == -1 && card_route_supported() &&
            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
            kernels::native_mmvq_ids_supported((int) L.u_type) &&
            kernels::native_mmvq_ids_supported((int) L.d_type)) {
            L.card = 1;
        }
        if (L.card != 1) return false;
    }

    const bool use_ro = (!next_ && !pass_ && !halves_ && t >= 2 && ro_verify_active(t));
    struct WinFlags {
        bool& win;
        bool& ro;
        bool& tr;
        bool& tr16;
        unsigned& bits;
        ~WinFlags() {
            win = false;
            ro = false;
            tr = false;
            tr16 = false;
            bits = 0;
        }
    } win_flags{windowed_, ro_verify_, tree_verify_, tree16_verify_, snap_bits_};
    windowed_ = true;
    ro_verify_ = use_ro;
    tree_verify_ = false;
    tree16_verify_ = false;
    snap_bits_ = use_ro ? 0u : snap_tokens(t);
    snap_at_ = use_ro ? nullptr : snap_;

    const void* h_extra = nullptr;
    void* d_extra = nullptr;
    int extra_words = 0;
    if (!prepare_step_host_only(tokens, t, &h_extra, &d_extra, &extra_words)) return false;

    on_seq_write(bound_, pos_ + t);
    tok_ = tokens;
    const size_t r_words = (size_t) t * (size_t) streams() * (size_t) n_embd_;
    const int at_words = t * 2 * (int) (sizeof(long long) / 4);
    const bool use_gpu_emb = d_tok_embd_ != nullptr && d_tok_ids_ != nullptr && h_tok_ids_ != nullptr &&
                             t <= tok_ids_cap_ && q4_embed_gather_supported(tok_type_, n_embd_);
    const bool use_topk = !picks && topk && n_vocab_ > 0 && t > 0 && t <= d_topk_rows_ && t <= 65535 &&
                          d_topk_ != nullptr && d_topk_part_ != nullptr;
    const bool direct_wlogits = !picks && !use_topk && wlogits_host_ != nullptr && wlogits_host_ != h_wlogits_;

    for (int i = 0; i < t; ++i) {
        h_at_[2 * i] = pos_ + i;
        h_at_[2 * i + 1] = turn(pos_ + i);
    }
    if (use_gpu_emb) {
        std::memcpy(h_tok_ids_, tokens, (size_t) t * sizeof(int32_t));
    } else {
        embed_rows(tokens, pos_, t, h_r_);
    }

    const bool has_extra = h_extra != nullptr && d_extra != nullptr && extra_words > 0;
    const bool raw_h = draft_ && draft_h_from_residual();
    float* const hn_tail = draft_ ? hn_write_tail(t) : nullptr;
    const bool bitplane_ready = picks && !keep_logits && bitplane_picks_ready();

    // Include bound_ so per-sequence S.past/S.s/hn_ pointers can never alias across contexts, plus active
    // policy bits so toggling mid-chain / side-overlap in tests never replays a stale graph topology.
    std::vector<int> key{bound_,
                         t,
                         picks ? (keep_logits ? 3 : 1) : (use_topk ? 2 : 0),
                         draft_ ? 1 : 0,
                         own_blocks() ? 1 : 0,
                         use_gpu_emb ? 1 : 0,
                         has_extra ? 1 : 0,
                         (int) snap_bits_,
                         (int) snap_dtype_,
                         use_ro ? 1 : 0,
                         direct_wlogits ? 1 : 0,
                         raw_h ? 1 : 0,
                         bitplane_ready ? 1 : 0,
                         poly::cuda_gdn_mid_chain_enabled() ? 1 : 0,
                         poly::cuda_shexp_side_overlap_enabled() ? 1 : 0};
    for (int il = lo_; il < hi_; ++il) key.push_back(head_key(il, t));

    auto it = full_window_passes_.find(key);
    void* g = it != full_window_passes_.end() ? it->second : nullptr;
    if (!g) {
        auto work = [&] {
            struct Whole {
                bool& on;
                bool pdl;
                ~Whole() {
                    on = false;
                    kernels::pdl_scope() = pdl;
                }
            } whole_rec{whole_rec_, kernels::pdl_scope()};
            whole_rec_ = true;
            kernels::pdl_scope() = whole_pdl();

            if (use_gpu_emb) {
                if (has_extra) {
                    copy3(h_at_, at_, at_words, h_tok_ids_, d_tok_ids_, t, h_extra, d_extra, extra_words, st_);
                } else {
                    copy2(h_at_, at_, at_words, h_tok_ids_, d_tok_ids_, t, st_);
                }
                q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, r_, n_embd_,
                                streams(), t, embed_scale(), st_);
            } else {
                if (has_extra) {
                    copy3(h_r_, r_, (int) r_words, h_at_, at_, at_words, h_extra, d_extra, extra_words, st_);
                } else {
                    copy2(h_r_, r_, (int) r_words, h_at_, at_, at_words, st_);
                }
            }

            for (int il = lo_; il < hi_; il = next_layer(il)) {
                Layer& L = layers_[(size_t) il];
                layer_head(L, il, t);
                if (!L.moe) continue;
                moe_shared(L, il, t);
                moe_card(L, il, t);
                layer_tail(L, il, t);
            }

            if (raw_h) {
                const size_t dh = (size_t) draft_h_floats();
                copy2(r_, hn_tail, t * (int) dh, nullptr, nullptr, 0, st_);
            }
            float* h = draft_ && !raw_h ? hn_tail : xn_;
            hip_xn_f16_rows_ = 0;
            output_rows(0, t, h);
            if (picks && !keep_logits && try_bitplane_picks(h, t, d_picks_)) {
                ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) t * sizeof(Likeliest), cudaMemcpyDeviceToHost,
                                   cs(st_)),
                   "logits");
            } else {
                lin(output_, h, wlogits_, t);
                finish_logits(wlogits_, t);
                if (picks) {
                    likeliest_rows(wlogits_, n_vocab_, t, d_picks_, st_);
                    ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) t * sizeof(Likeliest), cudaMemcpyDeviceToHost,
                                       cs(st_)),
                       "logits");
                } else if (use_topk) {
                    if (!gpu_topk_rows(wlogits_, n_vocab_, t, d_topk_part_, d_topk_, st_)) {
                        ck(cudaGetLastError(), "gpu_topk_rows");
                        throw std::runtime_error("gpu_topk_rows failed");
                    }
                    ck(cudaMemcpyAsync(h_topk_, d_topk_, (size_t) t * sizeof(TopKRow), cudaMemcpyDeviceToHost,
                                       cs(st_)),
                       "topk");
                } else if (!direct_wlogits) {
                    ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) t * n_vocab_ * sizeof(float),
                                       cudaMemcpyDeviceToHost, cs(st_)),
                       "logits");
                }
            }
        };
        g = record_fn(work);
        if (g) full_window_passes_[key] = g;
    }
    if (g) {
        on_whole_window_graph_launch();
        launch_graph(g, "full window graph");
    }

    std::copy(tokens, tokens + t, win_tok_);
    win_ro_verify_ = use_ro;
    win_tree_verify_ = false;
    win_tree16_verify_ = false;
    on_trunk_done(pos_, t);
    picks_ = picks;
    picks_has_logits_ = picks && keep_logits;
    if (picks && eff_want_fuse) fused_draft_ready_ = fuse_draft_after_window(tokens, t);
    const bool folded_use = queue_fold_use();
    sync_st("window");
    topk_active_ = use_topk;
    finish_fold_use(folded_use);
    async_rank_last_written_ = t;
    kick_async_rank(t);
    if (fused_draft_ready_) on_fused_draft_synced();
    for (int il = lo_; il < hi_; il = next_layer(il))
        stats_.gpu_experts += layers_[(size_t) il].moe ? t * n_used_ : 0;
    win_ = t;
    full_graph_synced_ = true;
    return true;
#endif
}

}  // namespace strata::poly
