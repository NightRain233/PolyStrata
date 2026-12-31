// src/poly/qwen4_hip_mtp_graph.cpp - Single-token built-in MTP (blk.40) HIP graph capture/replay
// for Qwen4 (`Qwen4::hip_try_mtp_chain_draft`), extracted from qwen4.cpp to keep qwen4.cpp modular.
#include "qwen4.hpp"
#include "dflash2_poly.hpp"
#include "engine_internal.hpp"
#include "runtime.hpp"
#if defined(STRATA_USE_HIP)
#include "qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::poly {

#if defined(STRATA_USE_HIP)
namespace {
inline const float* fp(const void* p) noexcept { return static_cast<const float*>(p); }
}  // namespace
#endif

bool Qwen4::hip_try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok) {
#if !defined(STRATA_USE_HIP)
    (void) token;
    (void) i;
    (void) prob;
    (void) out_tok;
    return false;
#else
    // Single-token Built-in MTP blk.40 HIP graph capture (2 cached graphs per sequence/room: i==0 reading hn_ and
    // i>0 reading own=hn_+hc_dim_), fusing embed+at upload, blk.40 attention, side_st_ SharedExpert overlap,
    // q4_moe_combine_gr_write, and pick_guess into one graph launch per draft step.
    if (!full_graph_enabled() || !opt_.graphs || !draft_ || block_guess_ || !all_cached() || bell_ || opt_.dump ||
        prompt_scratch_ || basinkv_on() || kv_ring() > 0 || dmtp_ || (prompt_lent_ || work_lent_) || !images_.empty() ||
        dflash2_draw_context().temperature > 0.0f || hc_ > std::min(rows_, buf_rows_) ||
        !((mtp_screen_active_ && shared_screen_table_) || head2_)) {
        return false;
    }
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    if (!L.moe || !card_moe(1) || L.card == 0 ||
        !std::all_of(L.slot.begin(), L.slot.end(), [](void* p) { return p != nullptr; }) ||
        !kernels::native_mmvq_ids_supported((int) L.gu_type) ||
        !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type)) {
        return false;
    }
    if (L.card == -1 && card_route_supported()) L.card = 1;
    if (L.card != 1) return false;

    const bool was_synced = std::exchange(full_graph_synced_, false);
    const int64_t kv_before = kv_rows_;
    cover(pos_ + i + 1);
    if (!was_synced || kv_rows_ != kv_before) sync_st("draft graph embed");

    mtp_draw_slot_ = i;
    ple_read_ahead(token, pos_ + i);

    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else if (was_synced) {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "draft graph embed");
    }
    input(token, pos_ + i, h_r_);
    h_at_[0] = pos_ + i;
    h_at_[1] = turn(pos_ + i);

    const int64_t saved_pos = pos_;
    struct PosRestore {
        int64_t& p;
        int64_t saved;
        ~PosRestore() { p = saved; }
    } pos_restore{pos_, saved_pos};
    pos_ = saved_pos + i;

    const int head_mode = (mtp_screen_active_ && shared_screen_table_) ? 1 : 2;
    const std::vector<int> gkey{bound_, i == 0 ? 0 : 1, head_key(n_layer_, 1), head_mode};
    auto it_g = hip_draft_graphs_.find(gkey);
    void* g = (it_g != hip_draft_graphs_.end()) ? it_g->second : nullptr;
    if (!g) {
        float* const own = hn_ + hc_dim_;
        float* const h_src = (i == 0) ? hn_ : own;
        const int at_words = 2 * (int) (sizeof(long long) / 4);
        auto work = [&] {
            struct Whole {
                bool& on;
                bool& chunk_end;
                ~Whole() {
                    on = false;
                    chunk_end = false;
                }
            } whole_rec{whole_rec_, whole_chunk_end_};
            whole_rec_ = true;
            whole_chunk_end_ = true;

            copy2(h_r_, cur_, n_embd_, h_at_, at_, at_words, st_);
            q4_mtp_eh_concat(cur_, h_src, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, 1, rms_eps_, st_);
            lin(d_proj_, gr_xn_, r_, hc_);
            gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, 1);
            block_attend(pos_, 1);
            gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, 1);
            moe_router(L, 1);
            moe_shared(L, n_layer_, 1);
            tok_ = nullptr;
            moe_card(L, n_layer_, 1);
            if (std::exchange(moe_left_, false)) {
                q4_moe_combine_gr_write(r_, fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, gr_inj_ffn_,
                                        nullptr, 0, n_embd_, n_used_, hc_, 1, st_);
                moe_left_scale_ = nullptr;
            } else {
                q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, 1, st_);
            }
            copy2(r_, own, hc_dim_, nullptr, nullptr, 0, st_);
            gr_read(d_hc_head_, r_, xn_, xq_, nullptr, 1);
            (void) pick_guess(h_guess_);
        };
        if (rec_off_ == 0 && !rec_short_) {
            sync_st("draft graph capture");
            hip_xn_f16_rows_ = 0;
            on_before_capture();
            if (cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                recording_ = recorded_ = true;
                try {
                    work();
                } catch (...) {
                    recording_ = false;
                    hip_xn_f16_rows_ = 0;
                    try {
                        on_end_capture();
                    } catch (...) {
                    }
                    cudaGraph_t bad = nullptr;
                    if (cudaStreamEndCapture(cs(st_), &bad) == cudaSuccess && bad) cudaGraphDestroy(bad);
                    (void) cudaGetLastError();
                    pos_ = saved_pos;
                    throw;
                }
                on_end_capture();
                recording_ = false;
                hip_xn_f16_rows_ = 0;
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(cs(st_), &graph);
                if (ce == cudaSuccess && graph) {
                    g = instantiate(graph);
                    cudaGraphDestroy(graph);
                    if (g) {
                        graphs_.push_back(g);
                        rec_made_[g] = rec_call_;
                        hip_draft_graphs_[gkey] = g;
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    (void) cudaGetLastError();
                }
            } else {
                on_end_capture();
                (void) cudaGetLastError();
            }
        }
        if (!g) {
            work();
        }
    }
    if (g) {
        on_graph_launch();
        launch_graph(g, "hip mtp draft graph");
    }
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "draft graph embed");
    pos_ = saved_pos;

    const bool draft_moe = draft_has_moe();
    const int pred_written = std::max(1, std::min(i + 2, std::max(1, opt_.window)));
    const bool folded_use = draft_moe ? queue_fold_use() : false;
    if (draft_moe && !folded_use) kick_async_rank(pred_written);
    sync_st("draft");
    if (folded_use) {
        finish_fold_use(true);
        kick_async_rank(pred_written);
    }
    on_draft_picked(i);
    if (i == 0) {
        ahead_pos_ = saved_pos;
        ahead_tok_ = token;
    }
    *prob = h_guess_->prob;
    *out_tok = h_guess_->token;
    return true;
#endif
}

}  // namespace strata::poly
