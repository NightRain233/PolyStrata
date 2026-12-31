// src/poly/engine_hip_graph.cpp - Modular AMD HIP whole-step split-graph scheduler,
// sibling-aware LRU eviction, PLE phase handoff, and full-window HIP graph capture/replay.
//
// Consolidates the duplicated HIP split-graph / eviction / PLE overlap blocks from
// step_windows(), step_impl(), and step_batch() plus try_window_full_graph() into one
// maintainable translation unit, keeping engine.cpp well below monolith caps.
#include "engine_internal.hpp"
#include "phase_prof.hpp"
#include "runtime.hpp"

#if defined(STRATA_USE_HIP)
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

#if defined(STRATA_USE_HIP)

namespace {
inline bool& whole_pdl_scope() { return kernels::pdl_scope(); }
}  // namespace

void Engine::hip_destroy_step_graph(void* g, const char* what) {
    if (!g) return;
    graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), g), graphs_.end());
    step_used_.erase(g);
    rec_made_.erase(g);
    phase_prof_unregister_graph_work(g);
    sync_st(what);
    ck(cudaGraphExecDestroy((cudaGraphExec_t) g), what);
}

std::vector<void*> Engine::hip_collect_split_step_siblings(const std::vector<void*>& gone_list, bool all) const {
    std::set<void*> gone(gone_list.begin(), gone_list.end());
    std::vector<std::vector<int>> sib_keys;
    for (const auto& [k, g] : step_passes_) {
        if (!g || !gone.count(g) || k.empty()) continue;
        if (k.back() == INT_MIN || k.back() == INT_MIN + 1) {
            std::vector<int> sib = k;
            sib.back() = (k.back() == INT_MIN) ? (INT_MIN + 1) : INT_MIN;
            sib_keys.push_back(std::move(sib));
        }
    }
    std::vector<void*> extra;
    for (const auto& sk : sib_keys) {
        auto it = step_passes_.find(sk);
        if (it == step_passes_.end() || !it->second || gone.count(it->second)) continue;
        const auto u = step_used_.find(it->second);
        if (u != step_used_.end() && !all && u->second == step_no_) continue;
        gone.insert(it->second);
        extra.push_back(it->second);
    }
    return extra;
}

void Engine::hip_begin_step_with_ple(const int32_t* tokens, int R, bool defer_ple) {
    struct PhaseReset {
        int& phase;
        ~PhaseReset() { phase = 0; }
    } reset{hip_ple_phase_};
    hip_ple_phase_ = defer_ple ? 1 : 0;
    begin_step(tokens, R);
}

void Engine::hip_finish_ple_if_pending(bool& pending, const Row* rows, const int32_t* tokens, int R) {
    if (!pending) return;
    pending = false;
    struct Restore {
        const Row*& rows_ref;
        int& n_ref;
        int& phase_ref;
        const Row* prev_rows;
        int prev_n;
        ~Restore() {
            phase_ref = 0;
            rows_ref = prev_rows;
            n_ref = prev_n;
        }
    } restore{rows_of_, n_rows_of_, hip_ple_phase_, rows_of_, n_rows_of_};
    rows_of_ = rows;
    n_rows_of_ = R;
    hip_ple_phase_ = 2;
    begin_step(tokens, R);
}

void Engine::hip_emit_fused_h2d(int R, size_t r_row, const void* h_extra, void* d_extra, int extra_words) {
    const int at_words = R * 2 * (int) (sizeof(long long) / 4);
    if (h_extra && d_extra && extra_words > 0) {
        copy3(h_r_, r_, R * (int) r_row, h_at_, at_, at_words, h_extra, d_extra, extra_words, st_);
    } else {
        copy2(h_r_, r_, R * (int) r_row, h_at_, at_, at_words, st_);
    }
}

void Engine::hip_exec_step_graph(
    const std::vector<int>& wkey, size_t base_max_graphs, bool evict_only_negative_key, int hip_split,
    bool use_step_replay, bool record_timing, bool set_bell_pending, const char* label,
    const Row* rows, int R, bool set_whole_rec, bool track_prev, bool check_not_next,
    const std::function<void()>& whole_work,
    const std::function<void()>& do_logits_fn,
    const std::function<void()>& finish_ple) {
    const auto make_range_work = [&](int start_il, int max_layers, bool do_logits) -> std::function<void()> {
        return [this, rows, R, set_whole_rec, track_prev, check_not_next, do_logits_fn, start_il, max_layers,
                do_logits] {
            struct Guard {
                const Row*& p;
                bool& on;
                bool& chunk_end;
                bool pdl;
                bool restore_whole;
                ~Guard() {
                    p = nullptr;
                    chunk_end = false;
                    if (restore_whole) {
                        on = false;
                        whole_pdl_scope() = pdl;
                    }
                }
            } guard{rows_of_, whole_rec_, whole_chunk_end_, whole_pdl_scope(), set_whole_rec};
            if (set_whole_rec) {
                whole_rec_ = whole_step_rec();
                whole_pdl_scope() = whole_pdl();
            }
            whole_chunk_end_ = false;
            int prev_il = -1, prev_pass = 0;
            int il = start_il;
            for (int done = 0; il < hi_ && done < max_layers; ++done, il = next_layer(il)) {
                whole_chunk_end_ = (max_layers < INT_MAX && done + 1 == max_layers);
                Layer& L = layers_[(size_t) il];
                rows_of_ = rows;
                n_rows_of_ = R;
                layer_head(L, il, R);
                if (!tail_by_rows() || !L.moe) rows_of_ = nullptr;
                if (!L.moe) continue;
                moe_shared(L, il, R);
                if (track_prev) {
                    moe_card(L, il, R, false, prev_il, prev_pass, false, false);
                    prev_il = il;
                    prev_pass = current_pass();
                } else {
                    moe_card(L, il, R);
                }
                layer_tail(L, il, R);
                rows_of_ = nullptr;
            }
            if (do_logits && (!check_not_next || !next_)) do_logits_fn();
        };
    };
    const size_t max_split_graphs = 2 * base_max_graphs;
    const auto evict_one = [&](const std::vector<int>* skip_a, const std::vector<int>* skip_b) -> bool {
        auto victim_it = step_passes_.end();
        uint64_t oldest = UINT64_MAX;
        for (auto it = step_passes_.begin(); it != step_passes_.end(); ++it) {
            if (evict_only_negative_key && (it->first.empty() || it->first[0] >= 0)) continue;
            if (skip_a && it->first == *skip_a) continue;
            if (skip_b && it->first == *skip_b) continue;
            const auto u = step_used_.find(it->second);
            const uint64_t seen = u != step_used_.end() ? u->second : 0;
            if (seen < oldest) {
                oldest = seen;
                victim_it = it;
            }
        }
        if (victim_it == step_passes_.end()) return false;
        std::vector<int> sib = victim_it->first;
        bool has_sib = false;
        if (!sib.empty() && sib.back() == INT_MIN) {
            sib.back() = INT_MIN + 1;
            has_sib = true;
        } else if (!sib.empty() && sib.back() == INT_MIN + 1) {
            sib.back() = INT_MIN;
            has_sib = true;
        }
        void* g1 = victim_it->second;
        step_wkey_hits_.erase(victim_it->first);
        step_passes_.erase(victim_it);
        hip_destroy_step_graph(g1, label);
        ++step_dropped_;
        if (has_sib) {
            if (auto sit = step_passes_.find(sib); sit != step_passes_.end()) {
                void* g2 = sit->second;
                step_wkey_hits_.erase(sit->first);
                step_passes_.erase(sit);
                hip_destroy_step_graph(g2, label);
                ++step_dropped_;
            }
        }
        return true;
    };

    if (hip_split > 0) {
        int post_start_il = lo_;
        for (int d = 0; d < hip_split && post_start_il < hi_; ++d) post_start_il = next_layer(post_start_il);
        std::vector<int> wkey_pre = wkey;
        wkey_pre.push_back(INT_MIN + 1);
        std::vector<int> wkey_post = wkey;
        wkey_post.push_back(INT_MIN);

        auto it_pre = step_passes_.find(wkey_pre);
        auto it_post = step_passes_.find(wkey_post);
        const bool hit = it_pre != step_passes_.end() && it_pre->second != nullptr &&
                         it_post != step_passes_.end() && it_post->second != nullptr;
        while (!hit && step_passes_.size() + 2 > max_split_graphs) {
            if (!evict_one(&wkey_pre, &wkey_post)) break;
        }

        void* pre = (it_pre != step_passes_.end()) ? it_pre->second : nullptr;
        void* post = (it_post != step_passes_.end()) ? it_post->second : nullptr;
        std::function<void()> post_work;
        bool own_orphan_pre = false;
        bool own_orphan_post = false;
        if (!pre || !post) {
            if (it_pre != step_passes_.end()) {
                step_wkey_hits_.erase(wkey_pre);
                step_passes_.erase(it_pre);
            }
            if (it_post != step_passes_.end()) {
                step_wkey_hits_.erase(wkey_post);
                step_passes_.erase(it_post);
            }
            hip_destroy_step_graph(pre, label);
            pre = nullptr;
            hip_destroy_step_graph(post, label);
            post = nullptr;
            pre = record_fn(make_range_work(lo_, hip_split, false));
            const double pre_rec_ms = last_record_call_ms_;
            post_work = make_range_work(post_start_il, INT_MAX, true);
            post = record_fn(post_work, false);
            if (record_timing && (pre || post)) {
                last_step_recorded_ = true;
                last_step_record_ms_ = pre_rec_ms + last_record_call_ms_;
            }
            if (pre && post) {
                step_passes_[wkey_pre] = pre;
                step_passes_[wkey_post] = post;
            } else {
                // Never persist a half-captured pair or null map entry; run this step cleanly and drop the orphan.
                own_orphan_pre = (pre != nullptr);
                own_orphan_post = (post != nullptr);
            }
        }
        if (pre) {
            if (!own_orphan_pre) step_used_[pre] = step_no_;
            on_graph_launch();
            launch_graph(pre, label);
        }
        finish_ple();
        if (post) {
            if (!own_orphan_post) step_used_[post] = step_no_;
            on_graph_launch();
            launch_graph(post, label);
        } else if (post_work) {
            run_direct_fn(post_work);
        }
        if (own_orphan_pre) hip_destroy_step_graph(pre, label);
        if (own_orphan_post) hip_destroy_step_graph(post, label);
        return;
    }

    finish_ple();
    const auto existing_it = step_passes_.find(wkey);
    const bool was_cached = (existing_it != step_passes_.end() && existing_it->second != nullptr);
    if (!was_cached && step_passes_.size() >= max_split_graphs) {
        (void) evict_one(nullptr, nullptr);
    }
    if (use_step_replay) {
        const bool ok = step_replay(step_passes_, wkey, whole_work);
        if (record_timing && ok && !was_cached) {
            last_step_recorded_ = true;
            last_step_record_ms_ = last_record_call_ms_;
        }
        if (set_bell_pending && ok && bell_) bell_pending_ = true;
    } else {
        auto it = step_passes_.find(wkey);
        void* pass = (it != step_passes_.end()) ? it->second : nullptr;
        if (!pass) {
            pass = record_fn(whole_work);
            if (pass) {
                step_passes_[wkey] = pass;
                if (record_timing) {
                    last_step_recorded_ = true;
                    last_step_record_ms_ = last_record_call_ms_;
                }
            }
        }
        if (pass) {
            step_used_[pass] = step_no_;
            on_graph_launch();
            launch_graph(pass, label);
            if (set_bell_pending && bell_) bell_pending_ = true;
        }
    }
}

#endif  // STRATA_USE_HIP

bool Engine::try_hip_window_full_graph(const int32_t* tokens, int t, bool picks, bool want_fuse,
                                       const PolyTreeSpec* tree, bool keep_logits, const PolyTreeSpec16* tree16,
                                       bool topk) {
#if !defined(STRATA_USE_HIP)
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
    if (topk || !full_graph_enabled() || next_ || pass_ || block_pass_ || halves_ || !opt_.graphs ||
        t < 1 || t > opt_.window || t >= moe_stage_min_rows() || t >= kStageRows ||
        !can_record(t) || opt_.dump || prompt_scratch_ || !all_cached() || bell_on(t) ||
        !window_full_graph_ready() || is_dmtp_active() || hip_ple_direct_) {
        return false;
    }
    if (tree16 != nullptr && !tree16->is_linear && t >= 2 && t <= 16 && tree16_verify_active(t)) {
        return false;
    }
    if (tree != nullptr && !tree->is_linear && t >= 2 && t <= 8 && tree_verify_active(t)) {
        return false;
    }
    for (int i = 0; i < t; ++i) {
        if (image_at(pos_ + i)) return false;
        if (tokens[i] < 0 || tokens[i] >= n_vocab_)
            throw std::runtime_error("a token id is outside the vocabulary");
    }
    if (pos_ + t > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    lock_idle_.store(false, std::memory_order_relaxed);
    mind_card_vram(/*allow_grow=*/false, /*mid_gen=*/true);
    cover(want_fuse && block_guess_ ? std::min<int64_t>(opt_.max_context, pos_ + t + draft_block_cap()) : (pos_ + t));
    graph_room();
    if (!all_cached() || rec_off_ > 0 || rec_short_) return false;
    if (!was_synced) sync_st("window");
    moe_left_ = false;
    moe_left_scale_ = nullptr;
    reset_call_state();
    lock_settle();
    if (!card_moe(t)) return false;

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

    const bool use_ro = !next_ && !pass_ && !halves_ && t >= 2 && ro_verify_active(t);
    {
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
        embed_rows(tokens, pos_, t, h_r_);
        for (int i = 0; i < t; ++i) {
            h_at_[2 * i] = pos_ + i;
            h_at_[2 * i + 1] = turn(pos_ + i);
        }

        const bool has_extra = h_extra && d_extra && extra_words > 0;
        const bool raw_h = draft_ && draft_h_from_residual();
        const bool copy_h_wlogits = !picks && (!wlogits_host_ || wlogits_host_ == h_wlogits_);
        // For DFlash2 (block_guess_ && picks), split into [trunk graph -> on_trunk_done(ev_df2_tap_ + commit_after)
        // -> tail LM-head graph] so df2_->commit_after() overlaps 100% with target LM head while still launching all
        // post-trunk LM-head/pick kernels in 1 HIP graph instead of 12+ eager launches. Single-MTP stays 1 graph.
        const bool split_for_df2 = block_guess_ && picks;
        std::vector<int> key{t,
                             picks ? (keep_logits ? 2 : 1) : 0,
                             draft_ ? 1 : 0,
                             raw_h ? 1 : 0,
                             own_blocks() ? 1 : 0,
                             has_extra ? 1 : 0,
                             use_ro ? 1 : 0,
                             (int) snap_bits_,
                             (int) snap_dtype_,
                             copy_h_wlogits ? 1 : 0};
        for (int il = lo_; il < hi_; ++il) key.push_back(head_key(il, t));

        auto run_trunk_body = [&] {
            if (has_extra) {
                copy3(h_r_, r_, (int) r_words, h_at_, at_, at_words, h_extra, d_extra, extra_words, st_);
            } else {
                copy2(h_r_, r_, (int) r_words, h_at_, at_, at_words, st_);
            }
            for (int il = lo_; il < hi_; il = next_layer(il)) {
                Layer& L = layers_[(size_t) il];
                layer_head(L, il, t);
                if (!L.moe) continue;
                moe_shared(L, il, t);
                moe_card(L, il, t);
                layer_tail(L, il, t);
            }
        };
        auto run_tail_body = [&] {
            if (raw_h) {
                const size_t dh = (size_t) draft_h_floats();
                copy2(r_, hn_ + dh, t * (int) dh, nullptr, nullptr, 0, st_);
            }
            float* h = draft_ && !raw_h ? hn_ + n_embd_ : xn_;
            hip_xn_f16_rows_ = 0;
            output_rows(0, t, h);
            if (picks && !keep_logits && try_bitplane_picks(h, t, d_picks_)) {
                ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) t * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)),
                   "logits");
            } else {
                lin(output_, h, wlogits_, t);
                finish_logits(wlogits_, t);
                if (picks) {
                    likeliest_rows(wlogits_, n_vocab_, t, d_picks_, st_);
                    ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) t * sizeof(Likeliest), cudaMemcpyDeviceToHost,
                                       cs(st_)),
                       "logits");
                } else if (copy_h_wlogits) {
                    ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) t * n_vocab_ * sizeof(float),
                                       cudaMemcpyDeviceToHost, cs(st_)),
                       "logits");
                }
            }
        };

        if (split_for_df2) {
            std::vector<int> key_trunk = key;
            key_trunk.push_back(INT_MIN + 1);
            std::vector<int> key_tail = key;
            key_tail.push_back(INT_MIN);
            auto it_trunk = full_window_passes_.find(key_trunk);
            auto it_tail = full_window_passes_.find(key_tail);
            void* g_trunk = it_trunk != full_window_passes_.end() ? it_trunk->second : nullptr;
            void* g_tail = it_tail != full_window_passes_.end() ? it_tail->second : nullptr;
            auto trunk_work = [&] {
                struct Whole {
                    bool& on;
                    bool& chunk_end;
                    bool pdl;
                    ~Whole() {
                        on = false;
                        chunk_end = false;
                        whole_pdl_scope() = pdl;
                    }
                } whole_rec{whole_rec_, whole_chunk_end_, whole_pdl_scope()};
                whole_rec_ = true;
                whole_chunk_end_ = false;
                whole_pdl_scope() = whole_pdl();
                run_trunk_body();
            };
            auto tail_work = [&] {
                struct Whole {
                    bool& on;
                    bool& chunk_end;
                    bool pdl;
                    ~Whole() {
                        on = false;
                        chunk_end = false;
                        whole_pdl_scope() = pdl;
                    }
                } whole_rec{whole_rec_, whole_chunk_end_, whole_pdl_scope()};
                whole_rec_ = true;
                whole_chunk_end_ = false;
                whole_pdl_scope() = whole_pdl();
                run_tail_body();
            };
            if (!g_trunk || !g_tail) {
                const auto forget_win = [&](void*& g) {
                    if (!g) return;
                    graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), g), graphs_.end());
                    rec_made_.erase(g);
                    phase_prof_unregister_graph_work(g);
                    sync_st("full window graph");
                    ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "full window graph");
                    g = nullptr;
                };
                forget_win(g_trunk);
                forget_win(g_tail);
                full_window_passes_.erase(key_trunk);
                full_window_passes_.erase(key_tail);
                g_trunk = record_fn(trunk_work);
                g_tail = record_fn(tail_work, false);
                if (g_trunk) full_window_passes_[key_trunk] = g_trunk;
                if (g_tail) full_window_passes_[key_tail] = g_tail;
            }
            if (g_trunk) {
                on_whole_window_graph_launch();
                launch_graph(g_trunk, "full window trunk graph");
            }
            windowed_ = false;
            ro_verify_ = false;
            tree_verify_ = false;
            tree16_verify_ = false;
            snap_bits_ = 0;
            std::copy(tokens, tokens + t, win_tok_);
            win_ro_verify_ = use_ro;
            win_tree_verify_ = false;
            win_tree16_verify_ = false;
            on_trunk_done(pos_, t);
            if (g_tail) {
                on_graph_launch();
                launch_graph(g_tail, "full window tail graph");
            } else {
                run_direct_fn(tail_work);
            }
        } else {
            auto it = full_window_passes_.find(key);
            void* g = it != full_window_passes_.end() ? it->second : nullptr;
            if (!g) {
                auto work = [&] {
                    struct Whole {
                        bool& on;
                        bool& chunk_end;
                        bool pdl;
                        ~Whole() {
                            on = false;
                            chunk_end = false;
                            whole_pdl_scope() = pdl;
                        }
                    } whole_rec{whole_rec_, whole_chunk_end_, whole_pdl_scope()};
                    whole_rec_ = true;
                    whole_chunk_end_ = false;
                    whole_pdl_scope() = whole_pdl();
                    run_trunk_body();
                    run_tail_body();
                };
                g = record_fn(work);
                if (g) full_window_passes_[key] = g;
            }
            if (g) {
                on_whole_window_graph_launch();
                launch_graph(g, "full window graph");
            }
            windowed_ = false;
            ro_verify_ = false;
            tree_verify_ = false;
            tree16_verify_ = false;
            snap_bits_ = 0;
            std::copy(tokens, tokens + t, win_tok_);
            win_ro_verify_ = use_ro;
            win_tree_verify_ = false;
            win_tree16_verify_ = false;
            on_trunk_done(pos_, t);
        }
    }
    picks_ = picks;
    picks_has_logits_ = picks && keep_logits;
    if (picks && want_fuse) fused_draft_ready_ = fuse_draft_after_window(tokens, t);
    const bool folded_use = queue_fold_use();
    sync_st("window");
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
