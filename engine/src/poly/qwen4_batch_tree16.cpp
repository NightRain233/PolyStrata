// src/poly/qwen4_batch_tree16.cpp - Qwen4 multi-sequence mini-tree (B<=8) and adaptive
// PolyTreeSpec16 residual Tree-Leviathan (C=4, n<=16, R<=64) setup, staging, and dispatch.
#include "qwen4.hpp"
#include "poly_env.hpp"
#include "qsa_tree_shared_pfx.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "tree_leviathan.hpp"

#if defined(STRATA_GPU_METAL)
#include "gdn_step_adjoint.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "../../metal/src/poly/batch_tree16_a10.hpp"
#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/gdn_a10.hpp"
#include "../../metal/src/poly/gdn_a10_fused.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/qsa_a10.hpp"
#include "../../metal/src/poly/qsa_a10_dense_nvfp4.hpp"
#include "../../metal/src/poly/qsa_a10_nvfp4_mpp.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::poly {

#if defined(STRATA_GPU_METAL)

bool Qwen4::batch_mini_tree_enabled() noexcept {
    return metal_batch_mini_tree_greedy_enabled();
}

int Qwen4::batch_mini_tree_m_env() noexcept {
    static const int env_val = []() noexcept {
        if (const char* v = env::env_str("STRATA_POLY_BATCH_MINI_TREE_M"); v && *v) {
            return std::clamp((int) std::strtol(v, nullptr, 10), 4, 6);
        }
        return -1;
    }();
    if (env_val >= 0) return env_val;
    return metal_detail::metal_tier_defaults_now().batch_mini_tree_m;
}

int Qwen4::batch_tree16_m_env() noexcept {
    return metal_batch_tree16_m();
}

int Qwen4::batch_mini_tree_width_env() noexcept {
    static const int val = []() noexcept {
        if (const char* v = env::env_str("STRATA_POLY_BATCH_MINI_TREE_WIDTH"); v && *v) {
            return std::clamp((int) std::strtol(v, nullptr, 10), 1, 2);
        }
        return 2;
    }();
    return val;
}

#endif  // STRATA_GPU_METAL

int Qwen4::batch_mini_tree_mode() const {
#if defined(STRATA_GPU_METAL)
    return metal_batch_mini_tree_mode();
#else
    return 0;
#endif
}

bool Qwen4::supports_batch_mini_tree() const {
#if defined(STRATA_GPU_METAL)
    if (!batch_mini_tree_enabled() || !metal_win_batch_df2_active() || !df2_) return false;
    if (basinkv_on() || kv_ring() != 0 || nvfp4_kv() || opt_.dump || !opt_.metal_optimize) return false;
    if (df2_->config().selector_rank != 256 || head_dim_ != 256 || s_dim_ != 128 || n_gdn_slots_ <= 0) return false;
    if (v_heads_ <= 0 || v_heads_ > 64 || k_heads_ <= 0 || (v_heads_ % k_heads_) != 0) return false;
    if (idx_dim_ <= 0 || idx_dim_ > 256 || (idx_dim_ % 32) != 0) return false;
    if (opt_.kv_format != KvFmt::kFp16 && opt_.kv_format != KvFmt::kQ8_0) return false;
    if (!qsa_sel_ids_ || !qsa_sel_count_ || qsa_sel_cap_ <= 0) return false;
    if (has_ple_) {
        const int ple_hlen = (ple_conv_k_ - 1) * ple_dil_;
        if (!runs(ple_layer_) || ple_hlen < 1 || ple_hlen > 16) return false;
    }
    int attn_n = 0;
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il) || S.il >= n_layer_) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn) {
            if (!B.wqkv_gate.p || !B.beta_alpha.p) return false;
            continue;
        }
        ++attn_n;
        if (B.idx_block > 0 && (B.idx_block > 24 || !S.idx_raw_ring)) return false;
    }
    return attn_n > 0;
#else
    return false;
#endif
}

bool Qwen4::supports_batch_tree16() const {
#if defined(STRATA_GPU_METAL)
    if (batch_mini_tree_mode() != 2 || !metal_win_batch_df2_active() || !df2_) return false;
    if (basinkv_on() || kv_ring() != 0 || opt_.dump || !opt_.metal_optimize) return false;
    if (df2_->config().selector_rank != 256 || head_dim_ != 256 || s_dim_ != 128 || n_gdn_slots_ <= 0) return false;
    if (v_heads_ <= 0 || v_heads_ > 64 || k_heads_ <= 0 || (v_heads_ % k_heads_) != 0) return false;
    if (idx_dim_ <= 0 || idx_dim_ > 256 || (idx_dim_ % 32) != 0) return false;
    if (opt_.kv_format != KvFmt::kFp16 && opt_.kv_format != KvFmt::kQ8_0 && opt_.kv_format != KvFmt::kNvfp4)
        return false;
    if (nvfp4_kv() && !q4_metal_batch_nvfp4_enabled()) return false;
    if (!qsa_sel_ids_ || !qsa_sel_count_ || qsa_sel_cap_ <= 0) return false;
    if (has_ple_) {
        const int ple_hlen = (ple_conv_k_ - 1) * ple_dil_;
        if (!runs(ple_layer_) || ple_hlen < 1 || ple_hlen > 16) return false;
    }
    int attn_n = 0;
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il) || S.il >= n_layer_) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn) {
            if (!B.wqkv_gate.p || !B.beta_alpha.p) return false;
            continue;
        }
        ++attn_n;
        if (B.idx_block > 0 && (B.idx_block > 24 || !S.idx_raw_ring)) return false;
    }
    return attn_n > 0;
#else
    return false;
#endif
}

int Qwen4::batch_mini_tree_m() const {
#if defined(STRATA_GPU_METAL)
    return batch_mini_tree_m_env();
#else
    return 0;
#endif
}

int Qwen4::batch_tree16_m() const {
#if defined(STRATA_GPU_METAL)
    return batch_tree16_m_env();
#else
    return 0;
#endif
}

int Qwen4::batch_tree16_max_n_act() const {
#if defined(STRATA_GPU_METAL)
    return metal_batch_tree16_max_n_act();
#else
    return 6;
#endif
}

int Qwen4::batch_tree16_xlane_max_m() const {
#if defined(STRATA_GPU_METAL)
    return metal_batch_tree16_xlane_max_m();
#else
    return 0;
#endif
}

int Qwen4::batch_mini_tree_width() const {
#if defined(STRATA_GPU_METAL)
    return batch_mini_tree_width_env();
#else
    return 0;
#endif
}

bool Qwen4::last_batch_df2_selector_view(Df2BatchSelectorView& out) const {
    out = Df2BatchSelectorView{};
#if defined(STRATA_GPU_METAL)
    if (!df2_) return false;
    return df2_->last_batch_selector_view(out);
#else
    return false;
#endif
}

void Qwen4::ensure_ro_step_mini_tree() {
#if defined(STRATA_GPU_METAL)
    if (!supports_batch_mini_tree()) return;
    ensure_ro_step_verify();
    const size_t n_slots = (size_t) opt_.batch + 1u;
    if (!d_batch_trees_) {
        d_batch_trees_ = (PolyTreeSpec*) dmalloc(n_slots * sizeof(PolyTreeSpec), "batch mini-tree PolyTreeSpec table");
    }
    if (batch_tree_hosts_.size() < n_slots) {
        batch_tree_hosts_.resize(n_slots);
        for (size_t i = 0; i < n_slots; ++i) fill_linear_poly_tree(batch_tree_hosts_[i], 1);
    }
    const bool need_grow_kv_at = (d_kv_at_ != nullptr && d_kv_at_cap_ < 32);
    const bool need_grow_qsa_ro =
        (qsa_ro_kraw_ != nullptr || qsa_tree_spec_pool_ != nullptr) && qsa_ro_max_rows_ < 32;
    if (need_grow_kv_at || need_grow_qsa_ro) {
        // Solo Tree16 pre-allocates 16-row QSA stash buffers during load() before supports_batch_mini_tree()
        // becomes true; sync and invalidate recorded solo Tree16 ICBs before freeing so no graph retains
        // stale pointers or the old 16-row stride.
        sync_st("ensure_ro_step_mini_tree grow qsa_ro");
        metal_invalidate_graphs();
        if (need_grow_kv_at) {
            void* old_kv = d_kv_at_;
            dfree_tracked(old_kv);
            d_kv_at_ = nullptr;
            d_kv_at_cap_ = 0;
        }
        if (need_grow_qsa_ro) {
            if (qsa_ro_kraw_) {
                void* old_kraw = qsa_ro_kraw_;
                dfree_tracked(old_kraw);
                qsa_ro_kraw_ = nullptr;
            }
            if (qsa_tree_spec_pool_) {
                void* old_pool = qsa_tree_spec_pool_;
                dfree_tracked(old_pool);
                qsa_tree_spec_pool_ = nullptr;
            }
            qsa_ro_max_rows_ = 0;
        }
    }
    if (!d_kv_at_) {
        d_kv_at_ = (long long*) dmalloc(32u * 2u * sizeof(long long), "batch mini-tree linear KV slot table");
        d_kv_at_cap_ = 32;
    }
    if (!qsa_ro_kraw_ || !qsa_tree_spec_pool_) {
        qsa_ro_max_rows_ = std::max(qsa_ro_max_rows_, 32);
        int qsa_idx = 0;
        qsa_max_idx_block_ = 0;
        for (CacheSlot& S : slots_) {
            if (!runs(S.il) || S.il >= n_layer_) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (B.gdn || B.idx_block <= 0) continue;
            S.qsa_ro_idx = qsa_idx++;
            qsa_max_idx_block_ = std::max(qsa_max_idx_block_, B.idx_block);
        }
        qsa_ro_count_ = qsa_idx;
        if (qsa_ro_count_ > 0 && idx_dim_ > 0) {
            if (!qsa_ro_kraw_) {
                qsa_ro_kraw_ = (float*) dmalloc(
                    (size_t) qsa_ro_count_ * (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_ * sizeof(float),
                    "QSA batch mini-tree idx_kraw stash");
            }
            if (!qsa_tree_spec_pool_) {
                qsa_tree_spec_pool_ = (float*) dmalloc(
                    (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_ * sizeof(float),
                    "QSA batch mini-tree spec pool");
            }
        }
        std::fprintf(stderr,
                     "strata-poly: qwen4: batch mini-tree verify active (M=%d, width=%d, %d QSA layers)\n",
                     batch_mini_tree_m(), batch_mini_tree_width(), qsa_ro_count_);
    }
#endif
}

void Qwen4::ensure_ro_step_batch_tree16() {
#if defined(STRATA_GPU_METAL)
    if (!supports_batch_tree16()) return;
    ensure_ro_step_verify();
    const size_t n_slots = (size_t) opt_.batch + 1u;
    bool grew = false;
    if (!d_batch_trees16_) {
        d_batch_trees16_ =
            (PolyTreeSpec16*) dmalloc(n_slots * sizeof(PolyTreeSpec16), "batch tree16 PolyTreeSpec16 table");
    }
    if (batch_tree16_hosts_.size() < n_slots) {
        batch_tree16_hosts_.resize(n_slots);
        for (size_t i = 0; i < n_slots; ++i) fill_linear_poly_tree16(&batch_tree16_hosts_[i], 1);
    }
    if (!d_batch_trees_) {
        d_batch_trees_ = (PolyTreeSpec*) dmalloc(n_slots * sizeof(PolyTreeSpec), "batch tree16 PolyTreeSpec table");
    }
    if (batch_tree_hosts_.size() < n_slots) {
        batch_tree_hosts_.resize(n_slots);
        for (size_t i = 0; i < n_slots; ++i) fill_linear_poly_tree(batch_tree_hosts_[i], 1);
    }
    if (d_kv_at_ != nullptr && d_kv_at_cap_ < 64) {
        sync_st("ensure_ro_step_batch_tree16 grow d_kv_at");
        void* old_kv = d_kv_at_;
        dfree_tracked(old_kv);
        d_kv_at_ = nullptr;
        d_kv_at_cap_ = 0;
        grew = true;
    }
    if (!d_kv_at_) {
        d_kv_at_ = (long long*) dmalloc(64u * 2u * sizeof(long long), "batch tree16 linear KV slot table");
        d_kv_at_cap_ = 64;
    }
    if ((qsa_ro_kraw_ != nullptr || qsa_tree_spec_pool_ != nullptr) && qsa_ro_max_rows_ < 64) {
        sync_st("ensure_ro_step_batch_tree16 grow qsa_ro");
        if (qsa_ro_kraw_) {
            void* old_kraw = qsa_ro_kraw_;
            dfree_tracked(old_kraw);
            qsa_ro_kraw_ = nullptr;
        }
        if (qsa_tree_spec_pool_) {
            void* old_pool = qsa_tree_spec_pool_;
            dfree_tracked(old_pool);
            qsa_tree_spec_pool_ = nullptr;
        }
        grew = true;
    }
    if (!qsa_ro_kraw_ || !qsa_tree_spec_pool_) {
        qsa_ro_max_rows_ = 64;
        int qsa_idx = 0;
        qsa_max_idx_block_ = 0;
        for (CacheSlot& S : slots_) {
            if (!runs(S.il) || S.il >= n_layer_) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (B.gdn || B.idx_block <= 0) continue;
            S.qsa_ro_idx = qsa_idx++;
            qsa_max_idx_block_ = std::max(qsa_max_idx_block_, B.idx_block);
        }
        qsa_ro_count_ = qsa_idx;
        if (qsa_ro_count_ > 0 && idx_dim_ > 0) {
            qsa_ro_kraw_ = (float*) dmalloc(
                (size_t) qsa_ro_count_ * (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_ * sizeof(float),
                "QSA batch tree16 idx_kraw stash");
            qsa_tree_spec_pool_ = (float*) dmalloc(
                (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_ * sizeof(float),
                "QSA batch tree16 spec pool");
        }
        if (!batch_tree16_logged_) {
            batch_tree16_logged_ = true;
            std::fprintf(stderr,
                         "strata-poly: qwen4: batch tree16 residual Tree-Leviathan active (max_rows=64, %d QSA layers)\n",
                         qsa_ro_count_);
        }
    }
    if (d_inner_ > 0) {
        warm_batch_tree16_scratch(64u * (size_t) d_inner_ * sizeof(uint16_t), st_);
    }
    if (nvfp4_kv() && n_qsa_slots_ > 0) {
        q4_qsa_a10_nvfp4_mpp_warm_stream(st_, 64, n_kv_);
    }
    if (gdn_step_adjoint_enabled()) {
        poly::warm_gdn_a10_seqs_tree_pipelines(gdn_state_bf16_);
        poly::warm_batch_tree16_adjoint_pipelines(gdn_state_bf16_);
    }
    if (grew) {
        metal_invalidate_graphs();
    }
#endif
}

void Qwen4::prepare_batch_mini_trees(const int* seqs, const PolyTreeSpec* trees, int n) {
#if defined(STRATA_GPU_METAL)
    if (!d_batch_trees_ || !seqs || !trees || n <= 0)
        throw std::logic_error("Qwen4::prepare_batch_mini_trees: buffers not initialized");
    auto* hv = static_cast<PolyTreeSpec*>(gpu::host_view(d_batch_trees_));
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || (size_t) s >= batch_tree_hosts_.size())
            throw std::logic_error("Qwen4::prepare_batch_mini_trees: seq out of range");
        batch_tree_hosts_[(size_t) s] = trees[i];
        if (hv) {
            std::memcpy(hv + s, &trees[i], sizeof(PolyTreeSpec));
        } else {
            h2d(d_batch_trees_ + s, &trees[i], sizeof(PolyTreeSpec));
        }
    }
#else
    (void) seqs; (void) trees; (void) n;
#endif
}

void Qwen4::prepare_batch_tree16(const int* seqs, const PolyTreeSpec16* trees, int n) {
#if defined(STRATA_GPU_METAL)
    if (!d_batch_trees16_ || !seqs || !trees || n <= 0)
        throw std::logic_error("Qwen4::prepare_batch_tree16: buffers not initialized");
    auto* hv = static_cast<PolyTreeSpec16*>(gpu::host_view(d_batch_trees16_));
    auto* hv8 = d_batch_trees_ ? static_cast<PolyTreeSpec*>(gpu::host_view(d_batch_trees_)) : nullptr;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || (size_t) s >= batch_tree16_hosts_.size())
            throw std::logic_error("Qwen4::prepare_batch_tree16: seq out of range");
        batch_tree16_hosts_[(size_t) s] = trees[i];
        if (hv) {
            std::memcpy(hv + s, &trees[i], sizeof(PolyTreeSpec16));
        } else {
            h2d(d_batch_trees16_ + s, &trees[i], sizeof(PolyTreeSpec16));
        }
        if (d_batch_trees_ && trees[i].n <= 8 && (size_t) s < batch_tree_hosts_.size()) {
            PolyTreeSpec ts8{};
            ts8.n = static_cast<int8_t>(trees[i].n);
            ts8.is_linear = static_cast<int8_t>(trees[i].is_linear);
            for (int k = 0; k < 6; ++k) ts8._pad[k] = 0;
            for (int b = 0; b < 8; ++b) {
                ts8.parent[b] = trees[i].parent[b];
                ts8.depth[b] = static_cast<int8_t>(trees[i].depth[b]);
                ts8.branch_slot[b] = trees[i].branch_slot[b];
                ts8.mask[b] = trees[i].mask[b];
                for (int d = 0; d < 8; ++d) ts8.anc[b][d] = static_cast<int8_t>(trees[i].anc[b][d]);
                for (int k = 0; k < 3; ++k) {
                    ts8.gdn_anc[b][k] = trees[i].gdn_anc[b][k];
                    ts8.ple_anc[b][k] = trees[i].ple_anc[b][k];
                }
            }
            batch_tree_hosts_[(size_t) s] = ts8;
            if (hv8) {
                std::memcpy(hv8 + s, &ts8, sizeof(PolyTreeSpec));
            } else {
                h2d(d_batch_trees_ + s, &ts8, sizeof(PolyTreeSpec));
            }
        }
    }
#else
    (void) seqs; (void) trees; (void) n;
#endif
}

void Qwen4::fill_batch_kv_at(const long long* kv_at_host, int total_rows) {
#if defined(STRATA_GPU_METAL)
    if (!d_kv_at_ || !kv_at_host || total_rows <= 0 || total_rows > d_kv_at_cap_ || total_rows > 64)
        throw std::logic_error("Qwen4::fill_batch_kv_at: invalid buffer or row count");
    if (auto* hv = static_cast<long long*>(gpu::host_view(d_kv_at_))) {
        for (int r = 0; r < total_rows; ++r) {
            hv[2 * r] = kv_at_host[r];
            hv[2 * r + 1] = 0;
        }
    } else {
        long long tmp[128]{};
        for (int r = 0; r < total_rows; ++r) tmp[2 * r] = kv_at_host[r];
        h2d(d_kv_at_, tmp, (size_t) total_rows * 2u * sizeof(long long));
    }
#else
    (void) kv_at_host; (void) total_rows;
#endif
}

void Qwen4::clear_metal_tree16_indirect_step() noexcept {
#if defined(STRATA_GPU_METAL)
    metal_tree16_indirect_step_active_ = false;
    metal_tree16_indirect_n_groups_cap_ = 0;
#endif
}

bool Qwen4::try_prepare_metal_tree16_indirect_step(const int* seqs, const int64_t* pos0, const int* counts,
                                                   const PolyTreeSpec16* trees16, int n, int R,
                                                   bool step_gpu_embed, std::vector<int>& out_wkey) {
#if defined(STRATA_GPU_METAL)
    metal_tree16_indirect_step_active_ = false;
    metal_tree16_indirect_n_groups_cap_ = 0;

    if (!poly::metal_tree16_indirect_step_enabled()) return false;
    if (!seqs || !pos0 || !counts || !trees16) return false;
    if (!ro_step_verify_tree16_ || !nvfp4_kv() || !q4_metal_batch_nvfp4_enabled()) return false;
    if (!metal_qsa_a10_nvfp4_mpp_enabled() || !metal_qsa_decode_shared_pfx_enabled() ||
        !qsa_tree_shared_pfx_enabled() || !metal_detail::qsa_a10_shared_pfx_ready()) {
        return false;
    }
    if (!gdn_step_adjoint_enabled() ||
        !poly::metal_gdn_a10_seqs_adjoint_enabled(gdn_state_bf16_) ||
        !poly::metal_gdn_a10_fused_enabled(gdn_state_bf16_)) {
        return false;
    }
    if (!step_gpu_embed || Engine::pass_ != nullptr || pass_ != 0 ||
        basinkv_on() || kv_ring() != 0 || loop_on() || opt_.dump || !opt_.metal_optimize) {
        return false;
    }
    if (head_dim_ != 256 || idx_dim_ != 128 || idx_heads_ < 1 || idx_heads_ > 16 || s_dim_ != 128) return false;
    if (n_kv_ <= 0 || n_head_ <= 0 || (n_head_ % n_kv_) != 0 || (n_head_ / n_kv_) > 8) return false;
    if (v_heads_ <= 0 || v_heads_ > 64 || k_heads_ <= 0 || (v_heads_ % k_heads_) != 0) return false;
    if (n < 2 || n > 16 || R < 4 || R > 32 || R > Q4MetalKvSeqs::kMax) return false;
    if (R > gdn_ro_max_rows_ || R > qsa_ro_max_rows_ || R > d_kv_at_cap_) return false;
    if (!d_batch_trees16_ || !d_kv_at_ || !at_ || !gdn_ro_buf_ || !qsa_ro_kraw_ || !qsa_tree_spec_pool_) return false;
    if (((uintptr_t(d_kv_at_) | uintptr_t(at_)) & 7u) != 0u) return false;
    if (has_ple_ && runs(ple_layer_) && !ple_ro_in_) return false;
    if (!q_ || !qg_ || !att_ || !score_ || !idx_q_ || !qsa_sel_ids_ || !qsa_sel_count_ || qsa_sel_cap_ <= 0) {
        return false;
    }
    if (!qkv_gate_ || !beta_alpha_ || !gated_) return false;
    if (((uintptr_t(q_) | uintptr_t(qg_) | uintptr_t(att_) | uintptr_t(score_) | uintptr_t(idx_q_) |
          uintptr_t(qkv_gate_) | uintptr_t(gated_)) & 15u) != 0u) {
        return false;
    }
    if (((uintptr_t(qsa_sel_ids_) | uintptr_t(qsa_sel_count_)) & 3u) != 0u) return false;
    if (qsa_ro_count_ <= 0) return false;

    int sum_rows = 0;
    int max_rk = 0;
    int max_room = 1;
    const int64_t keep_pos = pos_;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        const int c = counts[i];
        if (s < 0 || (size_t) s >= batch_tree16_hosts_.size() || c < 1 || c > 8) {
            pos_ = keep_pos;
            return false;
        }
        if (trees16[i].n != c || trees16[i].depth[0] != 0) {
            pos_ = keep_pos;
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (seqs[j] == s) {
                pos_ = keep_pos;
                return false;
            }
        }
        pos_ = pos0[i];
        const int rk = room_key(c);
        const int rm = room(c);
        if (i == 0 || rk > max_rk) max_rk = rk;
        if (rm > max_room) max_room = rm;
        sum_rows += c;
    }
    pos_ = keep_pos;
    if (sum_rows != R) return false;

    const int n_groups_cap = (R + n) / 2;
    if (n_groups_cap < 1 || n_groups_cap > kMetalTree16MaxIndirectGroups) return false;

    const int gpu_cores = std::max(1, metal_detail::hw_topo().gpu_cores);
    const int v4_splits = metal_detail::qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(
        R, n_groups_cap, n_kv_, qsa_sel_cap_, gpu_cores);
    const int qdev_splits = metal_detail::qsa_a10_nvfp4_mpp_pick_splits_for_test(
        n_groups_cap, n_kv_, qsa_sel_cap_, gpu_cores, metal_qsa_a10_nvfp4_pfx_f16_enabled());
    const int max_mpp_splits = std::max(v4_splits, qdev_splits);
    const size_t need_mpp_part =
        size_t(R) * size_t(n_head_) * size_t(max_mpp_splits) * size_t(head_dim_ + 2);
    if (score_floats_ < need_mpp_part) return false;

    std::vector<int> qsa_pfx_mode((size_t) qsa_ro_count_, -1);
    std::vector<int> qsa_kv_pfx_key((size_t) qsa_ro_count_, 0);
    int max_homog_kv_pfx_len = 0;

    for (const CacheSlot& S : slots_) {
        if (!runs(S.il) || S.il >= n_layer_) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn) {
            if (S.gdn_ro_idx < 0 || (size_t) S.gdn_ro_idx >= h_gdn_ro_.size()) return false;
            if (!B.wqkv_gate.p || !B.beta_alpha.p) return false;
            const bool q_wo = mat_uses_q8_1(B.wo, R) && (d_inner_ % 32 == 0);
            if (q_wo) return false;
            if (!wo_accepts_a10_half(B.wo, R) || B.wo.n_in != d_inner_ || B.wo.n_out != n_embd_) return false;
            const Q4GdnRoLayer& rl = h_gdn_ro_[(size_t) S.gdn_ro_idx];
            const float* conv_w = fp(B.conv);
            const float* dt_w = fp(B.dt);
            const float* a_w = fp(B.a);
            const float* o_norm_w = fp(B.o_norm);
            if (!rl.raw_qkv || !rl.qkv || !rl.alpha || !rl.beta ||
                !conv_w || !dt_w || !a_w || !o_norm_w) {
                return false;
            }
            if (((uintptr_t(rl.raw_qkv) | uintptr_t(rl.qkv) | uintptr_t(conv_w) | uintptr_t(o_norm_w)) & 15u) != 0u) {
                return false;
            }
            for (int i = 0; i < n; ++i) {
                const float* past = seq_state(seqs[i], S.past);
                const float* state = seq_state(seqs[i], S.s);
                if (!past || !state || (uintptr_t(past) & 15u) != 0u) return false;
                if (gdn_state_bf16_ ? ((uintptr_t(state) & 7u) != 0u) : ((uintptr_t(state) & 15u) != 0u)) {
                    return false;
                }
            }
            continue;
        }
        if (B.idx_block <= 0 || B.idx_block > 24 || !S.idx_raw_ring) return false;
        if (S.qsa_ro_idx < 0 || S.qsa_ro_idx >= qsa_ro_count_) return false;
        if (max_room <= idx_top_k_) return false;
        const int max_blocks_all = std::max(1, max_room / B.idx_block);
        const int aligned_stride = (max_blocks_all + 3) & ~3;
        if (score_floats_ < (size_t) R * (size_t) aligned_stride) return false;
        const bool q_wo = mat_uses_q8_1(B.wo, R) && ((n_head_ * head_dim_) % 32 == 0);
        if (q_wo && (!q8_ || (uintptr_t(q8_) & 3u) != 0u)) return false;

        const void* shared_pfx_idx = nullptr;
        int32_t shared_pfx_blocks = 0;
        bool all_zero_pfx = true;
        bool homog_cow_pfx = true;
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const void* sfx_pool = nullptr;
            const void* pfx_pool = nullptr;
            int32_t pfx_blks = 0;
            if (S.idx_pool_buf_idx != SIZE_MAX) {
                const auto iv = kv_cow_buf_view(s, S.idx_pool_buf_idx);
                sfx_pool = iv.sfx;
                pfx_pool = iv.pfx;
                pfx_blks = iv.pfx_blocks;
            } else {
                sfx_pool = seq_buf(s, idx_pool_ptr(S));
            }
            if (pfx_blks < 0) return false;
            if (pfx_blks > 0) all_zero_pfx = false;
            if (i == 0) {
                shared_pfx_idx = pfx_pool;
                shared_pfx_blocks = pfx_blks;
            } else if (pfx_pool != shared_pfx_idx || pfx_blks != shared_pfx_blocks) {
                homog_cow_pfx = false;
            }
            if (pfx_blks == 0) {
                if (!sfx_pool || (uintptr_t(sfx_pool) & 15u) != 0u) return false;
            } else if (max_blocks_all > pfx_blks) {
                if (!sfx_pool || (uintptr_t(sfx_pool) & 15u) != 0u) return false;
            }
        }
        if (all_zero_pfx) {
            qsa_pfx_mode[(size_t) S.qsa_ro_idx] = 0;
        } else if (homog_cow_pfx && shared_pfx_idx != nullptr &&
                   shared_pfx_blocks > 0 && (uintptr_t(shared_pfx_idx) & 15u) == 0u) {
            qsa_pfx_mode[(size_t) S.qsa_ro_idx] = 1 + shared_pfx_blocks;
        } else {
            return false;
        }

        const void* kv_pfx_k0 = nullptr;
        const void* kv_pfx_v0 = nullptr;
        int32_t kv_pfx_len0 = 0;
        bool any_kv_pfx = false;
        bool homog_kv_pfx = true;
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const void* k_sfx = nullptr;
            const void* v_sfx = nullptr;
            const void* k_pfx = nullptr;
            const void* v_pfx = nullptr;
            int32_t pfx_len = 0;
            if (S.knv4_buf_idx != SIZE_MAX) {
                const auto knv = kv_cow_buf_view(s, S.knv4_buf_idx);
                const auto vnv = kv_cow_buf_view(s, S.vnv4_buf_idx);
                k_sfx = knv.sfx;
                v_sfx = vnv.sfx;
                k_pfx = knv.pfx;
                v_pfx = vnv.pfx;
                pfx_len = knv.pfx_len;
            } else {
                k_sfx = seq_buf(s, S.k_nvfp4);
                v_sfx = seq_buf(s, S.v_nvfp4);
            }
            if (pfx_len < 0) return false;
            if (pfx_len == 0) {
                if (!k_sfx || !v_sfx || ((uintptr_t(k_sfx) | uintptr_t(v_sfx)) & 3u) != 0u) return false;
            } else {
                any_kv_pfx = true;
                if (!k_pfx || !v_pfx || ((uintptr_t(k_pfx) | uintptr_t(v_pfx)) & 3u) != 0u) return false;
                if ((k_sfx == nullptr) != (v_sfx == nullptr)) return false;
                if (k_sfx && ((uintptr_t(k_sfx) | uintptr_t(v_sfx)) & 3u) != 0u) return false;
            }
            if (i == 0) {
                kv_pfx_k0 = k_pfx;
                kv_pfx_v0 = v_pfx;
                kv_pfx_len0 = pfx_len;
            } else if (k_pfx != kv_pfx_k0 || v_pfx != kv_pfx_v0 || pfx_len != kv_pfx_len0) {
                homog_kv_pfx = false;
            }
        }
        if (!any_kv_pfx) {
            qsa_kv_pfx_key[(size_t) S.qsa_ro_idx] = 0;
        } else if (homog_kv_pfx && kv_pfx_len0 > 0) {
            qsa_kv_pfx_key[(size_t) S.qsa_ro_idx] = kv_pfx_len0;
            if (n_groups_cap >= metal_detail::kQsaNvfp4PfxF16MinGroups &&
                kv_pfx_len0 <= metal_detail::kQsaNvfp4PfxF16MaxLen &&
                kv_pfx_len0 > max_homog_kv_pfx_len) {
                max_homog_kv_pfx_len = kv_pfx_len0;
            }
        } else {
            return false;
        }
    }
    for (int q = 0; q < qsa_ro_count_; ++q) {
        if (qsa_pfx_mode[(size_t) q] < 0) return false;
    }

    const size_t gdn_xh_bytes = 2ULL * size_t(R) * size_t(v_heads_) * size_t(s_dim_);
    if (!poly::batch_tree16_indirect_ready(gdn_xh_bytes, gdn_state_bf16_, st_)) return false;

    q4_qsa_a10_nvfp4_mpp_warm_stream(st_, std::max(R, 64), n_kv_, max_homog_kv_pfx_len);
    if (!q4_qsa_a10_nvfp4_mpp_stream_ready(st_, R, n_kv_)) return false;

    if (poly::metal_a10_serial_fuse_qsa_for_rows(R)) {
        (void) poly::metal_a10_serial_wo_xh_buf(n_head_ * head_dim_, R, st_);
    }

    if (!d_metal_tree16_seg_meta_) {
        d_metal_tree16_seg_meta_ = (MetalStepTree16SegMeta*) dmalloc(
            sizeof(MetalStepTree16SegMeta), "batch tree16 indirect step seg meta");
    }
    if (!d_metal_tree16_qsa_groups_ || metal_tree16_qsa_groups_layers_ < qsa_ro_count_) {
        const bool had_old = (d_metal_tree16_qsa_groups_ != nullptr);
        if (had_old) {
            sync_st("try_prepare_metal_tree16_indirect_step grow qsa_groups");
            void* old_p = d_metal_tree16_qsa_groups_;
            dfree_tracked(old_p);
            d_metal_tree16_qsa_groups_ = nullptr;
            metal_tree16_qsa_groups_layers_ = 0;
            metal_invalidate_graphs();
        }
        d_metal_tree16_qsa_groups_ = (metal_detail::QsaA10SeqsGroupDesc*) dmalloc(
            (size_t) qsa_ro_count_ * (size_t) kMetalTree16MaxIndirectGroups *
                sizeof(metal_detail::QsaA10SeqsGroupDesc),
            "batch tree16 indirect QSA group descs");
        metal_tree16_qsa_groups_layers_ = qsa_ro_count_;
        if (had_old) return false;
    }

    if (!d_metal_tree16_seg_meta_ || (uintptr_t(d_metal_tree16_seg_meta_) & 15u) != 0u) return false;
    if (!d_metal_tree16_qsa_groups_ || (uintptr_t(d_metal_tree16_qsa_groups_) & 7u) != 0u) return false;

    auto* seg_hv = static_cast<MetalStepTree16SegMeta*>(gpu::host_view(d_metal_tree16_seg_meta_));
    auto* grp_hv = static_cast<metal_detail::QsaA10SeqsGroupDesc*>(gpu::host_view(d_metal_tree16_qsa_groups_));
    if (!seg_hv || !grp_hv) return false;

    auto map_dev = [](const void* ptr) -> const void* {
        if (!ptr) return nullptr;
        if (void* mp = gpu::metal_host_ptr(const_cast<void*>(ptr), 1)) return mp;
        return ptr;
    };
    if ((uintptr_t(map_dev(d_metal_tree16_seg_meta_)) & 15u) != 0u) return false;
    if ((uintptr_t(map_dev(d_metal_tree16_qsa_groups_)) & 7u) != 0u) return false;
    if (((uintptr_t(map_dev(d_kv_at_)) | uintptr_t(map_dev(at_))) & 7u) != 0u) return false;

    MetalStepTree16SegMeta h_meta{};
    h_meta.n_seqs = n;
    h_meta.total_rows = R;
    int row_cursor = 0;
    for (int si = 0; si < n; ++si) {
        const int c = counts[si];
        h_meta.first[si] = row_cursor;
        h_meta.rows[si] = c;
        h_meta.tree_idx[si] = seqs[si];
        h_meta.seg_pos[si] = pos0[si];
        for (int off = 0; off < c; ++off) {
            h_meta.row_seg[row_cursor + off] = si;
            h_meta.row_off[row_cursor + off] = off;
        }
        row_cursor += c;
    }
    std::memcpy(seg_hv, &h_meta, sizeof(h_meta));
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il) || S.il >= n_layer_) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn) continue;
        metal_detail::QsaA10SeqsGroupDesc h_grps[kMetalTree16MaxIndirectGroups]{};
        int ng = 0;
        int r_cur = 0;
        for (int si = 0; si < n; ++si) {
            const int s = seqs[si];
            const int c = counts[si];
            const void* k_sfx = nullptr;
            const void* v_sfx = nullptr;
            const void* k_pfx = nullptr;
            const void* v_pfx = nullptr;
            int32_t pfx_len = 0;
            if (S.knv4_buf_idx != SIZE_MAX) {
                const auto knv = kv_cow_buf_view(s, S.knv4_buf_idx);
                const auto vnv = kv_cow_buf_view(s, S.vnv4_buf_idx);
                k_sfx = knv.sfx;
                v_sfx = vnv.sfx;
                k_pfx = knv.pfx;
                v_pfx = vnv.pfx;
                pfx_len = knv.pfx_len;
            } else {
                k_sfx = seq_buf(s, S.k_nvfp4);
                v_sfx = seq_buf(s, S.v_nvfp4);
            }
            const void* mk_sfx = map_dev(k_sfx);
            const void* mv_sfx = map_dev(v_sfx);
            const void* mk_pfx = (pfx_len > 0) ? map_dev(k_pfx) : nullptr;
            const void* mv_pfx = (pfx_len > 0) ? map_dev(v_pfx) : nullptr;
            for (int off = 0; off < c; off += 2) {
                const int qt = std::min(2, c - off);
                if (ng >= n_groups_cap) return false;
                auto& g = h_grps[ng++];
                g.k_data = mk_sfx;
                g.v_data = mv_sfx;
                g.pfx_k_data = mk_pfx;
                g.pfx_v_data = mv_pfx;
                g.pfx_len = pfx_len;
                g.row0 = r_cur + off;
                g.qt = qt;
                g.pad = 0;
            }
            r_cur += c;
        }
        for (int gi = ng; gi < n_groups_cap; ++gi) {
            auto& g = h_grps[gi];
            g.k_data = nullptr;
            g.v_data = nullptr;
            g.pfx_k_data = nullptr;
            g.pfx_v_data = nullptr;
            g.pfx_len = 0;
            g.row0 = -1;
            g.qt = 0;
            g.pad = 0;
        }
        std::memcpy(grp_hv + (size_t) S.qsa_ro_idx * (size_t) kMetalTree16MaxIndirectGroups,
                    h_grps, (size_t) n_groups_cap * sizeof(metal_detail::QsaA10SeqsGroupDesc));
    }

    out_wkey.push_back(df2_step_capture_ ? 1 : 0);
    out_wkey.push_back(max_rk);
    out_wkey.push_back(n);
    for (int i = 0; i < n; ++i) out_wkey.push_back(seqs[i]);
    for (int q = 0; q < qsa_ro_count_; ++q) {
        out_wkey.push_back(qsa_pfx_mode[(size_t) q]);
        out_wkey.push_back(qsa_kv_pfx_key[(size_t) q]);
    }

    metal_tree16_indirect_step_active_ = true;
    metal_tree16_indirect_n_groups_cap_ = n_groups_cap;
    return true;
#else
    (void) seqs; (void) pos0; (void) counts; (void) trees16; (void) n; (void) R; (void) step_gpu_embed; (void) out_wkey;
    return false;
#endif
}

#if defined(STRATA_GPU_METAL)

void Qwen4::dispatch_ple_ro_seqs_tree16(const Block& B, int n) {
    if (!ple_ro_in_ || !d_batch_trees16_ || n < 1 || n > gdn_ro_max_rows_ || n > 64)
        throw std::runtime_error("Qwen4::ple tree16: missing tree16 buffers or row limit exceeded");
    Q4PleRoSeqsTree16 segs{};
    segs.d_trees = d_batch_trees16_;
    for (int i = 0, m; i < n; i += m) {
        if (segs.base.n >= Q4PleRoSeqs::kMaxSeqs)
            throw std::logic_error("Qwen4::ple ro_step_verify_tree16: too many segments");
        const int s = rows_of_[i].seq;
        m = 1;
        while (i + m < n && rows_of_[i + m].seq == s) ++m;
        const int si = segs.base.n++;
        segs.base.first[si] = i;
        segs.base.rows[si] = m;
        segs.base.hist[si] = seq_state(s, B.ple_hist);
        segs.tree_idx[si] = s;
    }
    q4_ple_ro_seqs_tree16(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), segs, ple_ro_in_, r_,
                          hc_dim_, ple_conv_k_, ple_dil_, n, st_,
                          metal_tree16_indirect_step_active_ ? d_metal_tree16_seg_meta_ : nullptr);
}

void Qwen4::dispatch_gdn_ro_seqs_tree16(const Block& B, const CacheSlot& S, const Q4GdnRoSeqs& segs,
                                        int n, bool q_wo) {
    if (!d_batch_trees16_ || n < 1 || n > 64)
        throw std::runtime_error("Qwen4::gdn tree16: missing d_batch_trees16_ or row limit exceeded");
    const Q4GdnRoLayer& rl = h_gdn_ro_[(size_t) S.gdn_ro_idx];
    int tree_ids[Q4GdnRoSeqs::kMaxSeqs]{};
    bool seqs_valid = true;
    bool branch_ok_1disp = true;
    bool all_le8 = (d_batch_trees_ != nullptr && n < kStageRows);
    for (int si = 0; si < segs.n; ++si) {
        const int s = rows_of_[segs.first[si]].seq;
        tree_ids[si] = s;
        if (s < 0 || (size_t) s >= batch_tree16_hosts_.size()) {
            seqs_valid = false;
            branch_ok_1disp = false;
            all_le8 = false;
            continue;
        }
        if (batch_tree16_hosts_[(size_t) s].max_branch_slot > 2) {
            branch_ok_1disp = false;
        }
        if (segs.rows[si] < 1 || segs.rows[si] > 8 || batch_tree16_hosts_[(size_t) s].n > 8) {
            all_le8 = false;
        }
    }
    if (metal_tree16_indirect_step_active_ && d_metal_tree16_seg_meta_ != nullptr) {
        drop_held_x();
        if (void* wo_xh = poly::metal_batch_tree16_gdn_adjoint_ro_seqs(
                qkv_gate_, beta_alpha_, fp(B.conv), segs,
                rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                fp(B.dt), fp(B.a), fp(B.o_norm), gated_,
                d_batch_trees16_, tree_ids,
                s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, gdn_state_bf16_,
                /*p_tiles=*/0, d_metal_tree16_seg_meta_)) {
            lin_half(B.wo, gated_, ao_, n, wo_xh);
            return;
        }
        throw std::logic_error(
            "Qwen4::dispatch_gdn_ro_seqs_tree16: indirect GDN adjoint declined while indirect Tree16 step is active");
    }
    if (!branch_ok_1disp) all_le8 = false;
    if (all_le8 && gdn_step_adjoint_enabled()) {
        const bool wo_dense_fits =
            poly::metal_dense_a10_fits((int) B.wo.type, d_inner_, n_embd_, n) ||
            poly::metal_dense_simt_k8_fits((int) B.wo.type, B.wo.p, d_inner_, n_embd_, n);
        if (gdn_step_adjoint_wo_eligible(
                opt_.metal_optimize, n < kStageRows, q_wo, opt_.dump, B.wo.p != nullptr, B.wo.scale,
                B.wo.n_in, B.wo.n_out, d_inner_, n_embd_, wo_dense_fits,
                poly::metal_gdn_a10_seqs_adjoint_enabled(gdn_state_bf16_))) {
            drop_held_x();
            if (void* wo_xh = poly::metal_gdn_a10_decode_ro_seqs_adjoint(
                    qkv_gate_, beta_alpha_, fp(B.conv), segs,
                    rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                    fp(B.dt), fp(B.a), fp(B.o_norm), gated_,
                    d_batch_trees_, tree_ids,
                    s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, gdn_state_bf16_)) {
                lin_half(B.wo, gated_, ao_, n, wo_xh);
                return;
            }
        }
    }
    if (seqs_valid && !q_wo && gdn_step_adjoint_enabled() && wo_accepts_a10_half(B.wo, n) &&
        B.wo.n_in == d_inner_ && B.wo.n_out == n_embd_ &&
        poly::metal_gdn_a10_seqs_adjoint_enabled(gdn_state_bf16_)) {
        drop_held_x();
        if (void* wo_xh = poly::metal_batch_tree16_gdn_adjoint_ro_seqs(
                qkv_gate_, beta_alpha_, fp(B.conv), segs,
                rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                fp(B.dt), fp(B.a), fp(B.o_norm), gated_,
                d_batch_trees16_, tree_ids,
                s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, gdn_state_bf16_)) {
            lin_half(B.wo, gated_, ao_, n, wo_xh);
            return;
        }
    }
    if (branch_ok_1disp && !q_wo && wo_accepts_a10_half(B.wo, n) &&
        B.wo.n_in == d_inner_ && B.wo.n_out == n_embd_) {
        drop_held_x();
        if (void* wo_xh = poly::metal_batch_tree16_gdn_fused_ro_seqs(
                qkv_gate_, beta_alpha_, fp(B.conv), segs,
                rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                fp(B.dt), fp(B.a), fp(B.o_norm), gated_,
                d_batch_trees16_, tree_ids,
                s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, gdn_state_bf16_)) {
            lin_half(B.wo, gated_, ao_, n, wo_xh);
            return;
        }
    }
    Q4GdnRoSeqsTree16 tsegs{};
    tsegs.base = segs;
    tsegs.d_trees = d_batch_trees16_;
    for (int si = 0; si < segs.n; ++si) tsegs.tree_idx[si] = tree_ids[si];
    q4_gdn_decode_fused_ro_seqs_tree16(qkv_gate_, beta_alpha_, fp(B.conv), tsegs,
                                       rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                                       fp(B.dt), fp(B.a), fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                       s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, gdn_state_bf16_);
    lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
}

void Qwen4::dispatch_qsa_idx_stash_pool_tree16(const Block& B, const CacheSlot& S, bool use_qsa_sel,
                                               const long long* at, int n) {
    if (!qsa_ro_kraw_ || S.qsa_ro_idx < 0 || !d_batch_trees16_ || n > qsa_ro_max_rows_ || n > 64)
        throw std::runtime_error("Qwen4::attn_rows tree16: QSA stash buffers unavailable");
    Q4Tree16SeqsDesc tdesc{};
    tdesc.d_trees = d_batch_trees16_;
    tdesc.at = at;
    tdesc.d_segs = metal_tree16_indirect_step_active_ ? d_metal_tree16_seg_meta_ : nullptr;
    const float* raw_rings[Q4Tree16SeqsDesc::kMaxSeqs]{};
    for (int i = 0, len; i < n; i += len) {
        if (tdesc.n_seqs >= Q4Tree16SeqsDesc::kMaxSeqs)
            throw std::logic_error("Qwen4::attn_rows tree16: too many QSA segments");
        const int seq = rows_of_[i].seq;
        len = 1;
        while (i + len < n && rows_of_[i + len].seq == seq) ++len;
        const int si = tdesc.n_seqs++;
        tdesc.first[si] = i;
        tdesc.rows[si] = len;
        tdesc.tree_idx[si] = seq;
        raw_rings[si] = (const float*) seq_buf(seq, S.idx_raw_ring);
    }
    float* dst_kraw = qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_;
    q4_tree16_idx_stash_pool_seqs(idx_kraw_, fp(B.idx_k_norm), raw_rings, dst_kraw,
                                  use_qsa_sel ? nullptr : qsa_tree_spec_pool_, tdesc,
                                  idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, n, rms_eps_, st_);
}

bool Qwen4::dispatch_qsa_dense_tree16_metal(const CacheSlot& S, int64_t pos, int n,
                                            const long long* at, const QsaKv2Seg* tree_pfx_p,
                                            const float* gate, int64_t gate_col_off,
                                            int64_t gate_stride_elems, void* out_xh,
                                            bool* out_xh_ready) {
    if (out_xh_ready) *out_xh_ready = false;
    if (!tree16_verify_ || !d_tree16_) return false;
    if (nvfp4_kv() &&
        q4_qsa_a10_dense_nvfp4_tree16_try(q_, S.k_nvfp4, S.v_nvfp4, pos, n, att_, score_, score_floats_,
                                          head_dim_, n_head_, n_kv_, attn_scale_, st_,
                                          at, at ? room(n) : 0, 0, tree_pfx_p, d_tree16_->mask,
                                          gate, gate_col_off, gate_stride_elems, out_xh, out_xh_ready)) {
        return true;
    }
    if (out_xh_ready) *out_xh_ready = false;
    const int tree_cap = std::min(qsa_sel_cap_, at ? room(n) : (int) (pos + n));
    q4_tree16_build_dense_sel(d_tree16_, qsa_sel_ids_, tree_cap, qsa_sel_count_, pos, n, st_, at);
    if (nvfp4_kv()) {
        q4_qsa_attend_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, tree_cap, qsa_sel_count_,
                            att_, score_, score_floats_, head_dim_, n_head_, n_kv_, n, attn_scale_, 0, st_,
                            tree_pfx_p);
    } else {
        const bool q8 = codes_read();
        const Kvq8 kq8 = q8 ? Kvq8{S.k_codes, S.k_scales, kv_rs_} : Kvq8{};
        const Kvq8 vq8 = q8 ? Kvq8{S.v_codes, S.v_scales, kv_rs_} : Kvq8{};
        const uint16_t* kc = q8 ? nullptr : S.keys;
        const uint16_t* vc = q8 ? nullptr : S.vals;
        q4_qsa_attend(q_, kc, vc, kq8, vq8, qsa_sel_ids_, tree_cap, qsa_sel_count_,
                      att_, score_, score_floats_, head_dim_, n_head_, n_kv_, n, attn_scale_, 0, st_,
                      tree_pfx_p);
    }
    return true;
}

void Qwen4::dispatch_qsa_dense_sel_tree16(int blk_off, int n_blk, const long long* at) {
    if (!d_batch_trees16_ || !qsa_sel_ids_ || !qsa_sel_count_ || qsa_sel_cap_ <= 0)
        throw std::runtime_error("Qwen4::attn_rows tree16 dense: missing tree16 or selection buffers");
    Q4Tree16SeqsDesc tdesc{};
    tdesc.d_trees = d_batch_trees16_;
    tdesc.at = at + 2 * blk_off;
    tdesc.d_segs = (metal_tree16_indirect_step_active_ && d_metal_tree16_seg_meta_ != nullptr &&
                    blk_off == 0 && n_blk == n_rows_of_)
                       ? d_metal_tree16_seg_meta_
                       : nullptr;
    for (int i = 0, len; i < n_blk; i += len) {
        if (tdesc.n_seqs >= Q4Tree16SeqsDesc::kMaxSeqs)
            throw std::logic_error("Qwen4::attn_rows tree16 dense: too many segments");
        const int seq = rows_of_[blk_off + i].seq;
        len = 1;
        while (i + len < n_blk && rows_of_[blk_off + i + len].seq == seq) ++len;
        if (rows_of_[blk_off + i].pos + len > qsa_sel_cap_)
            throw std::runtime_error("Qwen4::attn_rows tree16 dense: context exceeds qsa_sel_cap_");
        const int si = tdesc.n_seqs++;
        tdesc.first[si] = i;
        tdesc.rows[si] = len;
        tdesc.tree_idx[si] = seq;
    }
    q4_tree16_build_dense_sel_seqs(tdesc, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, n_blk, st_);
}

void Qwen4::dispatch_qsa_sparse_score_tree16(const Block& B, int blk_off, int off, int end, bool any_pfx,
                                             int max_blocks_all, int score_stride, size_t iq,
                                             const void* const* pools_raw, const void* const* pfx_pools_raw,
                                             const int32_t* pfx_blocks_row, const int32_t* kv_pfx_len,
                                             const long long* at) {
    if (!d_batch_trees16_ || !qsa_tree_spec_pool_)
        throw std::runtime_error("Qwen4::attn_rows tree16 sparse: missing tree16 or spec pool buffers");
    const int m = end - off;
    const int g_off = blk_off + off;
    const bool use_indirect = metal_tree16_indirect_step_active_ && d_metal_tree16_seg_meta_ != nullptr &&
                              g_off == 0 && m == n_rows_of_;
    Q4Tree16SeqsDesc sub_tdesc{};
    sub_tdesc.d_trees = d_batch_trees16_;
    sub_tdesc.at = at + 2 * g_off;
    sub_tdesc.d_segs = use_indirect ? d_metal_tree16_seg_meta_ : nullptr;
    for (int i = off, len; i < end; i += len) {
        if (sub_tdesc.n_seqs >= Q4Tree16SeqsDesc::kMaxSeqs)
            throw std::logic_error("Qwen4::attn_rows tree16 sparse: too many segments");
        const int seq = rows_of_[blk_off + i].seq;
        len = 1;
        while (i + len < end && rows_of_[blk_off + i + len].seq == seq) ++len;
        const int si = sub_tdesc.n_seqs++;
        sub_tdesc.first[si] = i - off;
        sub_tdesc.rows[si] = len;
        sub_tdesc.tree_idx[si] = seq;
    }
    bool shared_pfx_done = false;
    if (use_indirect) {
        QsaA10SharedPfxScoreDesc t_desc{};
        bool desc_ok = false;
        if (any_pfx) {
            desc_ok = build_qsa_tree_shared_pfx_desc(
                m, off, g_off, any_pfx, max_blocks_all, sub_tdesc,
                pools_raw, pfx_pools_raw, pfx_blocks_row,
                [&](int row_idx) noexcept { return rows_of_[row_idx].pos; },
                at, t_desc);
        } else if (m >= 2 && m <= QsaA10SharedPfxScoreDesc::kMaxRows &&
                   sub_tdesc.n_seqs >= 2 && sub_tdesc.n_seqs <= QsaA10SharedPfxScoreDesc::kMaxSegs &&
                   pools_raw != nullptr) {
            t_desc.pfx_idx_pool = nullptr;
            t_desc.pfx_blocks = 0;
            t_desc.total_rows = m;
            t_desc.uniform_committed = 1;
            t_desc.n_segs = sub_tdesc.n_seqs;
            desc_ok = true;
            for (int si = 0; si < sub_tdesc.n_seqs; ++si) {
                const int loc = sub_tdesc.first[si];
                t_desc.seg_first[si] = loc;
                t_desc.seg_rows[si] = sub_tdesc.rows[si];
                t_desc.seg_at[si] = at ? (at + static_cast<ptrdiff_t>(2) * (g_off + loc)) : nullptr;
                t_desc.seg_pos[si] = rows_of_[g_off + loc].pos;
                t_desc.sfx_idx_pool[si] = pools_raw[off + loc];
                if (!t_desc.sfx_idx_pool[si]) {
                    desc_ok = false;
                    break;
                }
            }
        }
        if (desc_ok) {
            shared_pfx_done = q4_qsa_a10_score_shared_pfx(
                idx_q_ + (size_t) g_off * iq, t_desc, score_, score_stride,
                max_blocks_all, idx_heads_, idx_dim_, B.idx_block,
                idx_pool_fp16(), st_, d_metal_tree16_seg_meta_, at + 2 * g_off);
        }
        if (!shared_pfx_done) {
            throw std::logic_error(
                "Qwen4::dispatch_qsa_sparse_score_tree16: indirect shared-pfx score declined while indirect Tree16 step is active");
        }
    } else if (qsa_tree_shared_pfx_enabled() && metal_qsa_decode_shared_pfx_enabled()) {
        QsaA10SharedPfxScoreDesc t_desc{};
        if (build_qsa_tree_shared_pfx_desc(
                m, off, g_off, any_pfx, max_blocks_all, sub_tdesc,
                pools_raw, pfx_pools_raw, pfx_blocks_row,
                [&](int row_idx) noexcept { return rows_of_[row_idx].pos; },
                at, t_desc)) {
            shared_pfx_done = q4_qsa_a10_score_shared_pfx(
                idx_q_ + (size_t) g_off * iq, t_desc, score_, score_stride,
                max_blocks_all, idx_heads_, idx_dim_, B.idx_block,
                idx_pool_fp16(), st_);
        }
    }
    if (!shared_pfx_done) {
        MetalParallelScope par(*this, sub_tdesc.n_seqs > 1);
        for (int si = 0; si < sub_tdesc.n_seqs; ++si) {
            const int loc = sub_tdesc.first[si];
            const int g0 = g_off + loc;
            if (!pools_raw[off + loc] && !pfx_pools_raw[off + loc])
                throw std::runtime_error("Qwen4::attn_rows tree16 sparse: missing idx_pool");
            QsaKv2Seg g_pfx{};
            g_pfx.idx_pool = pfx_pools_raw[off + loc];
            g_pfx.pfx_len = kv_pfx_len[off + loc];
            g_pfx.pfx_blocks = pfx_blocks_row[off + loc];
            qsa_score_pool(idx_q_ + (size_t) g0 * iq, pools_raw[off + loc],
                           score_ + (size_t) loc * (size_t) score_stride,
                           score_stride, max_blocks_all, B.idx_block,
                           rows_of_[g0].pos, sub_tdesc.rows[si], at + 2 * g0,
                           kv2seg_ptr(g_pfx), /*uniform_committed=*/true);
        }
    }
    q4_tree16_qsa_score_spec_seqs(idx_q_ + (size_t) g_off * iq,
                                  qsa_tree_spec_pool_ + (size_t) g_off * (size_t) idx_dim_,
                                  score_, sub_tdesc, score_stride, max_blocks_all,
                                  idx_heads_, idx_dim_, B.idx_block, m, st_);
}

void Qwen4::dispatch_qsa_remap_sel_ids_tree16(int sel_off, int blk_off, int off, int end, const long long* at) {
    const int m = end - off;
    const int g_off = blk_off + off;
    Q4Tree16SeqsDesc sub_tdesc{};
    sub_tdesc.d_trees = d_batch_trees16_;
    sub_tdesc.at = at + 2 * g_off;
    sub_tdesc.d_segs = (metal_tree16_indirect_step_active_ && d_metal_tree16_seg_meta_ != nullptr &&
                        g_off == 0 && m == n_rows_of_)
                           ? d_metal_tree16_seg_meta_
                           : nullptr;
    for (int i = off, len; i < end; i += len) {
        if (sub_tdesc.n_seqs >= Q4Tree16SeqsDesc::kMaxSeqs)
            throw std::logic_error("Qwen4::attn_rows tree16 remap: too many segments");
        const int seq = rows_of_[blk_off + i].seq;
        len = 1;
        while (i + len < end && rows_of_[blk_off + i + len].seq == seq) ++len;
        const int si = sub_tdesc.n_seqs++;
        sub_tdesc.first[si] = i - off;
        sub_tdesc.rows[si] = len;
        sub_tdesc.tree_idx[si] = seq;
    }
    q4_tree16_remap_sel_ids_seqs(qsa_sel_ids_ + (size_t) sel_off * (size_t) qsa_sel_cap_,
                                 qsa_sel_count_ + sel_off, sub_tdesc, qsa_sel_cap_, m, st_);
}

bool Qwen4::df2_batch_tree_early_matches(const int* seqs, const int64_t* pos0, const int* tok_off,
                                         const int* kept, int n, const PolyCommitPath* paths) const noexcept {
    if (!df2_batch_early_.active || !df2_batch_early_.is_tree || !paths || !seqs || !pos0 || !tok_off || !kept)
        return false;
    if (df2_batch_early_.n != n || n <= 0 || df2_batch_early_.total_rows < 1 || df2_batch_early_.total_rows > 64)
        return false;
    int expect_off = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        const int c = df2_batch_early_.counts[i];
        if (s != df2_batch_early_.seqs[i] || pos0[i] != df2_batch_early_.pos0[i] ||
            tok_off[i] != expect_off || kept[i] < 1 || kept[i] > DFlash2Drafter::kMaxRows || kept[i] > c ||
            s < 0 || s >= (int) df2_seqs_.size()) {
            return false;
        }
        const Df2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n != 0 || st.synced_pos != pos0[i]) return false;
        for (int k = 0; k < kept[i]; ++k) {
            const int idx = (int) paths[i].idx[k];
            if (idx < 0 || idx >= c || tok_off[i] + idx >= df2_batch_early_.total_rows) return false;
        }
        expect_off += c;
    }
    return expect_off == df2_batch_early_.total_rows;
}

bool Qwen4::try_launch_df2_batch_tree_early_commit(const int* seqs, const int64_t* pos0, const int* counts, int n) {
    if (!df2_batch_early_commit_enabled() || !df2_ || !metal_win_batch_df2_active() || !df2_batch_landing_ || !ev_df2_tap_)
        return false;
    const int max_chunk = poly::metal_step_r256_enabled() ? 64 : (poly::metal_step_r64_enabled() ? 16 : 8);
    if (df2_in_replay_ || df2_ring_dirty_ || !seqs || !pos0 || !counts || n <= 0 || n > max_chunk)
        return false;
    const int nt = df2_->n_taps();
    bool has_last_tap = false;
    if (nt > 0) {
        const int lim = std::min<int>({hi_, (int) df2_tap_slot_.size(), (int) layers_.size()});
        for (int il = lo_; il < lim; ++il) {
            if (df2_tap_slot_[(size_t) il] == nt - 1 && (df2_tap_block_input_ || layers_[(size_t) il].moe)) {
                has_last_tap = true;
                break;
            }
        }
    }
    if (!has_last_tap) return false;
    ensure_df2_seqs();
    const auto& cfg = df2_->config();
    if (cfg.use_sliding_window && (DFlash2Drafter::kRing - cfg.sliding_window) < DFlash2Drafter::kMaxRows)
        return false;
    const int max_ctx = std::min(df2_->batch_landing_rows(), 64);
    int total_ctx = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        const int c = counts[i];
        if (s < 0 || s >= (int) df2_seqs_.size() || c < 1 || c > PolyTreeSpec16::kMaxN || pos0[i] < 0)
            return false;
        for (int j = 0; j < i; ++j) {
            if (seqs[j] == s) return false;
        }
        const Df2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n != 0 || st.synced_pos != pos0[i]) return false;
        if (!cfg.use_sliding_window && pos0[i] + std::min(c, DFlash2Drafter::kMaxRows) > DFlash2Drafter::kRing)
            return false;
        total_ctx += c;
    }
    if (total_ctx < 1 || total_ctx > max_ctx) return false;

    ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "step_windows tree early commit submit");
    std::string err;
    if (!df2_->commit_batch_tree_step_a1_after(ev_df2_tap_, df2_batch_landing_, total_ctx, err)) return false;
    df2_batch_early_.active = true;
    df2_batch_early_.is_tree = true;
    df2_batch_early_.n = n;
    df2_batch_early_.total_rows = total_ctx;
    df2_batch_early_.tree_gen = ++df2_tree_early_gen_;
    for (int i = 0; i < n; ++i) {
        df2_batch_early_.seqs[i] = seqs[i];
        df2_batch_early_.pos0[i] = pos0[i];
        df2_batch_early_.counts[i] = counts[i];
    }
    return true;
}

bool Qwen4::try_consume_df2_batch_tree_early_keep(const int* seqs, const int64_t* pos0, const int* tok_off,
                                                  const int* kept, int n, const PolyCommitPath* paths) {
    if (!df2_batch_tree_early_matches(seqs, pos0, tok_off, kept, n, paths)) return false;
    const uint64_t gen = df2_batch_early_.tree_gen;
    df2_batch_early_.active = false;
    df2_batch_early_.is_tree = false;
    df2_batch_early_.n = 0;
    df2_batch_early_.total_rows = 0;
    for (int i = 0; i < n; ++i) {
        Df2SeqState& st = df2_seqs_[(size_t) seqs[i]];
        st.pending_pos0 = pos0[i];
        st.pending_n = kept[i];
        st.pending_row_off = tok_off[i];
        st.pending_from_batch = true;
        st.pending_from_tree_early = true;
        st.pending_tree_gen = gen;
        for (int k = 0; k < kept[i]; ++k) st.pending_tree_idx[k] = paths[i].idx[k];
        st.synced_pos = pos0[i] + kept[i];
        st.warm_tokens += kept[i];
    }
    return true;
}

bool Qwen4::prepare_df2_batch_block_pending(const int* seqs, int n, int max_chunk,
                                            bool& use_tree_early_out, bool& need_ev_wait_out) {
    use_tree_early_out = false;
    need_ev_wait_out = false;
    bool any_tree_early = false;
    bool all_pending_tree_early = (n <= max_chunk);
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= (int) df2_seqs_.size()) return false;
        const int64_t cur_pos = seq_pos(s);
        ensure_win_df2_slot_for_pos(s, cur_pos);
        Df2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n <= 0) continue;
        if (st.pending_pos0 + st.pending_n != cur_pos) {
            if (st.pending_from_tree_early) {
                df2_->reset_slot(s);
                st.synced_pos = -1;
                st.warm_tokens = 0;
            }
            clear_df2_seq_pending(st);
            continue;
        }
        if (st.pending_from_batch && st.pending_from_tree_early &&
            st.pending_tree_gen == df2_tree_early_gen_ &&
            st.pending_n <= DFlash2Drafter::kMaxRows) {
            any_tree_early = true;
        } else {
            all_pending_tree_early = false;
        }
    }
    // Check after ensure_win_df2_slot_for_pos(), which may reset_slot() a newly joined sequence and clear Step-A1.
    use_tree_early_out = any_tree_early && all_pending_tree_early &&
                         df2_->has_tree_step_a1_ready(df2_batch_landing_);
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        Df2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n <= 0) continue;
        if (st.pending_from_tree_early && !use_tree_early_out) {
            df2_->reset_slot(s);
            st.synced_pos = -1;
            st.warm_tokens = 0;
            clear_df2_seq_pending(st);
        } else if (!st.pending_from_batch || st.pending_n > DFlash2Drafter::kMaxRows) {
            flush_df2_seq_pending(s);
        } else if (!use_tree_early_out) {
            need_ev_wait_out = true;
        }
    }
    return true;
}

#endif  // STRATA_GPU_METAL

int Qwen4::batch_window_rows_cap() const {
#if defined(STRATA_GPU_METAL)
    if (opt_.batch > 0 && df2_ != nullptr && batch_df2_enabled() && !split_ && !next_ && !pass_ &&
        !loop_on() && !basinkv_on() && kv_ring() == 0 && s_dim_ == 128 &&
        (opt_.batch + 1) <= DFlash2Drafter::kMaxBatchSlots && opt_.gpu_experts && !metal_predict_partial_cache()) {
        const bool tree16_on = (batch_mini_tree_mode() == 2);
        const int max_cap =
            poly::metal_step_r256_enabled()
                ? 256
                : ((poly::metal_step_r64_enabled() || tree16_on) ? 64 : (kStageRows - 1));
        const int per_slot = tree16_on ? PolyTreeSpec16::kMaxN : DFlash2Drafter::kMaxRows;
        return std::min(max_cap, opt_.batch * per_slot);
    }
#endif
    return 0;
}

bool Qwen4::ro_step_verify_supported() const {
#if defined(STRATA_GPU_METAL)
    if (!batch_df2_enabled() || !df2_ || df2_multi_on_ || opt_.batch <= 0 || !all_cached()) return false;
    if (split_ || next_ || pass_ || loop_on() || basinkv_on() || kv_ring() != 0) return false;
    if (s_dim_ != 128 || n_gdn_slots_ <= 0 || (opt_.batch + 1) > DFlash2Drafter::kMaxBatchSlots) return false;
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

void Qwen4::ensure_ro_step_verify() {
#if defined(STRATA_GPU_METAL)
    if (!ro_step_verify_supported()) return;
    ensure_df2_seqs();
    const int kBatchRoMaxRows =
        poly::metal_step_r256_enabled()
            ? 256
            : ((poly::metal_step_r64_enabled() || batch_mini_tree_mode() == 2) ? 64 : 32);
    const int prev_max_rows = gdn_ro_max_rows_;
    if (df2_ && (!df2_batch_landing_ || df2_batch_landing_cap_ < df2_->batch_landing_rows() ||
                 prev_max_rows < kBatchRoMaxRows)) {
        std::string err;
        df2_batch_landing_ = df2_->batch_landing(err);
        if (!df2_batch_landing_)
            throw std::runtime_error("Qwen4::ensure_ro_step_verify: " + err);
        df2_batch_landing_cap_ = df2_->batch_landing_rows();
    }
    if (gdn_ro_buf_ != nullptr && prev_max_rows >= kBatchRoMaxRows) {
        if (!batch_ro_step_logged_) {
            batch_ro_step_logged_ = true;
            std::fprintf(stderr,
                         "strata-poly: qwen4: batch RO-GDN/PLE verify active (%d layers, max_rows=%d, unified stash)\n",
                         gdn_ro_count_, gdn_ro_max_rows_);
        }
        return;
    }

    int count = 0;
    for (const CacheSlot& S : slots_) {
        if (runs(S.il) && blocks_[(size_t) S.il].gdn) ++count;
    }
    if (count <= 0) return;

    if (prev_max_rows < kBatchRoMaxRows && (gdn_ro_buf_ != nullptr || ple_ro_in_ != nullptr)) {
        flush_metal_pending_lazy_gdn_commit();
        clear_metal_lazy_in_flight_done();
        metal_last_ro_slot_ = 0;
        metal_gdn_ro_slot1_oom_ = false;
        sync_st("ensure_ro_step_verify grow");
        if (gdn_ro_buf_slot1_) {
            void* old_slot1 = gdn_ro_buf_slot1_;
            dfree_tracked(old_slot1);
            gdn_ro_buf_slot1_ = nullptr;
        }
        h_gdn_ro_slot1_.clear();
        if (gdn_ro_buf_) {
            void* old_gdn = gdn_ro_buf_;
            dfree_tracked(old_gdn);
            gdn_ro_buf_ = nullptr;
        }
    }

    gdn_ro_max_rows_ = kBatchRoMaxRows;
    gdn_ro_count_ = count;
    h_gdn_ro_.clear();
    h_gdn_ro_.reserve((size_t) count);
    h_gdn_ro_seq_.clear();
    h_gdn_ro_seq_.reserve((size_t) count);

    auto up64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t raw_f = up64((size_t) gdn_ro_max_rows_ * (size_t) conv_dim_);
    const size_t qkv_f = up64((size_t) gdn_ro_max_rows_ * (size_t) conv_dim_);
    const size_t ab_f = up64((size_t) gdn_ro_max_rows_ * (size_t) v_heads_);
    const size_t per_layer_f = raw_f + qkv_f + 2 * ab_f;
    const size_t total_bytes = (size_t) count * per_layer_f * sizeof(float);
    gdn_ro_buf_ = (float*) dmalloc(total_bytes, "batch GDN read-only verify stash");

    float* cur = gdn_ro_buf_;
    for (CacheSlot& S : slots_) {
        if (!runs(S.il) || !blocks_[(size_t) S.il].gdn) continue;
        S.gdn_ro_idx = (int) h_gdn_ro_.size();
        Q4GdnRoLayer rl{};
        rl.past = S.past;
        rl.state = S.s;
        rl.raw_qkv = cur;
        rl.qkv = cur + raw_f;
        rl.alpha = cur + raw_f + qkv_f;
        rl.beta = cur + raw_f + qkv_f + ab_f;
        cur += per_layer_f;
        h_gdn_ro_.push_back(rl);
        Q4GdnRoSeqLayer sl{};
        sl.past_off = (uint64_t) (S.past - state_);
        sl.state_off = (uint64_t) (S.s - state_);
        sl.raw_qkv = rl.raw_qkv;
        sl.qkv = rl.qkv;
        sl.alpha = rl.alpha;
        sl.beta = rl.beta;
        h_gdn_ro_seq_.push_back(sl);
    }
    const int n_seq = sequences();
    if (n_seq <= 0 || bound_ < 0 || bound_ >= n_seq) {
        throw std::logic_error("ensure_ro_step_verify: invalid bound sequence");
    }
    std::vector<Q4GdnRoLayer> all_ro;
    all_ro.reserve((size_t) n_seq * (size_t) gdn_ro_count_);
    for (int s = 0; s < n_seq; ++s) {
        for (const Q4GdnRoLayer& base : h_gdn_ro_) {
            Q4GdnRoLayer rl = base;
            rl.past = seq_state(s, base.past);
            rl.state = seq_state(s, base.state);
            all_ro.push_back(rl);
        }
    }
    if (!d_gdn_ro_) {
        d_gdn_ro_ = (Q4GdnRoLayer*) dmalloc(all_ro.size() * sizeof(Q4GdnRoLayer), "GDN read-only layer table");
    }
    h2d(d_gdn_ro_, all_ro.data(), all_ro.size() * sizeof(Q4GdnRoLayer));

    size_t ple_bytes = 0;
    if (has_ple_ && runs(ple_layer_) && (!ple_ro_in_ || prev_max_rows < kBatchRoMaxRows)) {
        if (ple_ro_in_) {
            void* old_ple = ple_ro_in_;
            dfree_tracked(old_ple);
            ple_ro_in_ = nullptr;
        }
        ple_bytes = (size_t) gdn_ro_max_rows_ * (size_t) hc_dim_ * sizeof(float);
        ple_ro_in_ = (float*) dmalloc(ple_bytes, "batch PLE read-only verify stash");
    }
    metal_invalidate_graphs();
    last_step_recorded_ = true;
    batch_ro_step_logged_ = true;
    std::fprintf(stderr,
                 "strata-poly: qwen4: batch RO-GDN/PLE verify active (%d layers, max_rows=%d, %.1f MiB stash)\n",
                 gdn_ro_count_, gdn_ro_max_rows_, (double) (total_bytes + ple_bytes) / 1048576.0);
#endif
}

void Qwen4::commit_ro_step_verify(const int* seqs, const int32_t* tokens, const int* tok_off, const int* counts,
                                  const int64_t* pos0, const int* kept, int n, const PolyCommitPath* paths) {
#if defined(STRATA_GPU_METAL)
    const uint8_t cur_slot = metal_last_ro_slot_;
    metal_last_ro_slot_ = 0;
    if (n <= 0 || !gdn_ro_buf_ || gdn_ro_count_ <= 0) {
        if (lazy_gdn_commit_.has_pending()) flush_metal_pending_lazy_gdn_commit();
        return;
    }
    if (lazy_gdn_commit_.has_pending()) flush_metal_pending_lazy_gdn_commit();
    const auto& ro_tbl = h_gdn_ro_for_slot((int) cur_slot);
    const bool batch_overlap = metal_batch_overlap_enabled();
    if (paths != nullptr) {
        auto pack_path8 = [](const PolyCommitPath& p, int n_keep) -> uint64_t {
            uint64_t v = 0;
            for (int j = 0; j < n_keep && j < 8; ++j) {
                v |= (uint64_t(uint8_t(p.idx[j])) << (8 * j));
            }
            return v;
        };
        std::vector<uint64_t> packed_paths((size_t) n, 0);
        std::vector<uint8_t> need_compact((size_t) n, 0);
        bool any_compact = false;
        for (int i = 0; i < n; ++i) {
            packed_paths[(size_t) i] = pack_path8(paths[i], kept[i]);
            for (int j = 0; j < kept[i]; ++j) {
                if ((int) paths[i].idx[j] != j) {
                    need_compact[(size_t) i] = 1u;
                    any_compact = true;
                    break;
                }
            }
        }
        const bool tree_early_hit = df2_batch_tree_early_matches(seqs, pos0, tok_off, kept, n, paths);
        if (!tree_early_hit && df2_batch_early_.active && df2_batch_early_.is_tree) {
            invalidate_df2_batch_early();
        }
        bool enqueued_commit = false;
        if (!tree_early_hit && any_compact && df2_ && metal_win_batch_df2_active() && df2_batch_landing_) {
            const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
            std::vector<Q4RowCompactSeqItem> tap_items;
            tap_items.reserve((size_t) n);
            for (int i = 0; i < n; ++i) {
                if (!need_compact[(size_t) i]) continue;
                tap_items.push_back(Q4RowCompactSeqItem{
                    df2_batch_landing_ + (size_t) tok_off[i] * tap_floats,
                    packed_paths[(size_t) i],
                    kept[i],
                    0,
                });
            }
            if (!tap_items.empty()) {
                q4_compact_rows_seqs_f32(tap_items.data(), (int) tap_items.size(), tap_floats, st_);
                enqueued_commit = true;
            }
        }
        if (batch_overlap && df2_ && metal_win_batch_df2_active() && !df2_batch_early_.active) {
            ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap pre-commit");
            df2_tap_ev_pre_recorded_ = true;
        }
        std::vector<Q4GdnRoCommitPathItem> gdn_items;
        gdn_items.reserve((size_t) gdn_ro_count_ * (size_t) n);
        for (const CacheSlot& S : slots_) {
            if (!runs(S.il) || !blocks_[(size_t) S.il].gdn || S.gdn_ro_idx < 0) continue;
            const Q4GdnRoLayer& rl = ro_tbl[(size_t) S.gdn_ro_idx];
            for (int i = 0; i < n; ++i) {
                const int s = seqs[i];
                const int off = tok_off[i];
                gdn_items.push_back(Q4GdnRoCommitPathItem{
                    seq_state(s, S.past),
                    seq_state(s, S.s),
                    rl.raw_qkv + (size_t) off * (size_t) conv_dim_,
                    rl.qkv + (size_t) off * (size_t) conv_dim_,
                    rl.alpha + (size_t) off * (size_t) v_heads_,
                    rl.beta + (size_t) off * (size_t) v_heads_,
                    packed_paths[(size_t) i],
                    kept[i],
                    0,
                });
            }
        }
        if (!gdn_items.empty()) {
            q4_gdn_commit_all_layers_seqs_path(gdn_items.data(), (int) gdn_items.size(), s_dim_, v_heads_, k_heads_,
                                               st_, gdn_state_bf16_);
            enqueued_commit = true;
        }
        if (has_ple_ && runs(ple_layer_) && ple_ro_in_) {
            std::vector<Q4PleCommitPathItem> ple_items;
            ple_items.reserve((size_t) n);
            float* ple_hist_base = blocks_[(size_t) ple_layer_].ple_hist;
            for (int i = 0; i < n; ++i) {
                const int s = seqs[i];
                const int off = tok_off[i];
                const int k = kept[i];
                ple_items.push_back(Q4PleCommitPathItem{
                    seq_state(s, ple_hist_base),
                    ple_ro_in_ + (size_t) off * (size_t) hc_dim_,
                    packed_paths[(size_t) i],
                    k,
                    0,
                });
                auto& rg = ple_ring_[(size_t) s];
                for (int j = 0; j < k; ++j) {
                    rg[(size_t) ((pos0[i] + j) & (kPleRing - 1))] = tokens[off + (int) paths[i].idx[j]];
                }
            }
            q4_ple_hist_commit_seqs_path(ple_items.data(), (int) ple_items.size(), hc_dim_, ple_conv_k_, ple_dil_, st_);
            enqueued_commit = true;
        }
        if (any_compact) {
            const int kv_mode = nvfp4_kv() ? 2
                                           : ((opt_.kv_format == KvFmt::kQ4_0) ? 3
                                                                               : ((opt_.kv_format == KvFmt::kQ8_0 || k8v4_kv()) ? 1 : 0));
            std::vector<Q4KvCompactSeqItem> kv_items;
            for (const CacheSlot& S : slots_) {
                if (!runs(S.il) || S.il >= n_layer_ || blocks_[(size_t) S.il].gdn) continue;
                for (int i = 0; i < n; ++i) {
                    if (!need_compact[(size_t) i]) continue;
                    const int s = seqs[i];
                    Q4KvCompactSeqItem it{};
                    it.pos0 = pos0[i];
                    it.path_packed = packed_paths[(size_t) i];
                    it.n_keep = kept[i];
                    if (nvfp4_kv()) {
                        if (S.knv4_buf_idx != SIZE_MAX) {
                            const auto knv = kv_cow_buf_view(s, S.knv4_buf_idx);
                            const auto vnv = kv_cow_buf_view(s, S.vnv4_buf_idx);
                            it.k_primary = knv.sfx;
                            it.v_primary = vnv.sfx;
                            it.pfx_len = knv.pfx_len;
                        } else {
                            it.k_primary = seq_buf(s, S.k_nvfp4);
                            it.v_primary = seq_buf(s, S.v_nvfp4);
                        }
                    } else if (opt_.kv_format == KvFmt::kQ4_0) {
                        it.k_primary = seq_buf(s, S.k_codes);
                        it.v_primary = seq_buf(s, S.v_codes);
                        it.k_aux = seq_buf(s, S.k_scales);
                        it.v_aux = seq_buf(s, S.v_scales);
                        it.k_q4 = seq_buf(s, S.k_q4);
                        it.v_q4 = seq_buf(s, S.v_q4);
                    } else if (opt_.kv_format == KvFmt::kQ8_0 || k8v4_kv()) {
#if defined(STRATA_POLY_HAS_KV_COW)
                        if (kv_rs_ > 0 && kv_codes_slab_buf_idx_ != SIZE_MAX && kv_scales_slab_buf_idx_ != SIZE_MAX) {
                            const auto cs = kv_cow_buf_view(s, kv_codes_slab_buf_idx_);
                            const auto ss = kv_cow_buf_view(s, kv_scales_slab_buf_idx_);
                            const size_t width = (size_t) n_kv_ * head_dim_;
                            if (cs.sfx && ss.sfx) {
                                it.k_primary = (uint8_t*) cs.sfx + S.slab_codes_off;
                                it.v_primary = (uint8_t*) cs.sfx + S.slab_codes_off + width;
                                it.k_aux = (uint16_t*) ss.sfx + S.slab_scales_off;
                                it.v_aux = (uint16_t*) ss.sfx + S.slab_scales_off + width / 32;
                            }
                            it.pfx_len = cs.pfx_len;
                        } else if (S.kc_buf_idx != SIZE_MAX) {
                            const auto kc = kv_cow_buf_view(s, S.kc_buf_idx);
                            const auto ks = kv_cow_buf_view(s, S.ks_buf_idx);
                            const auto vc = kv_cow_buf_view(s, S.vc_buf_idx);
                            const auto vs = kv_cow_buf_view(s, S.vs_buf_idx);
                            it.k_primary = kc.sfx;
                            it.v_primary = vc.sfx;
                            it.k_aux = ks.sfx;
                            it.v_aux = vs.sfx;
                            it.pfx_len = kc.pfx_len;
                        } else
#endif
                        {
                            it.k_primary = seq_buf(s, S.k_codes);
                            it.v_primary = seq_buf(s, S.v_codes);
                            it.k_aux = seq_buf(s, S.k_scales);
                            it.v_aux = seq_buf(s, S.v_scales);
                        }
                    } else {
                        it.k_primary = seq_buf(s, S.keys);
                        it.v_primary = seq_buf(s, S.vals);
                    }
                    kv_items.push_back(it);
                }
            }
            if (!kv_items.empty()) {
                q4_kv_compact_seqs_path(kv_items.data(), (int) kv_items.size(), kv_mode, n_kv_, head_dim_, kv_rs_, st_);
                enqueued_commit = true;
            }
        }
        if (qsa_ro_kraw_ && qsa_ro_count_ > 0) {
            std::vector<int64_t> turn0_vals((size_t) n, 0);
            const int prev_b = bound_;
            struct RestoreB {
                Qwen4& q;
                int b;
                ~RestoreB() {
                    if (q.bound_ != b) {
                        try { q.hold(b); } catch (...) {}
                    }
                }
            } rb{*this, prev_b};
            for (int i = 0; i < n; ++i) {
                hold(seqs[i]);
                turn0_vals[(size_t) i] = turn(pos0[i]);
            }
            hold(prev_b);
            std::vector<Q4QsaCommitSeqPathItem> qsa_items;
            qsa_items.reserve((size_t) qsa_ro_count_ * (size_t) n);
            for (const CacheSlot& S : slots_) {
                if (S.qsa_ro_idx < 0 || !runs(S.il) || S.il >= n_layer_) continue;
                const Block& B = blocks_[(size_t) S.il];
                if (B.idx_block <= 0) continue;
                for (int i = 0; i < n; ++i) {
                    const int s = seqs[i];
                    const int off = tok_off[i];
                    void* pool_sfx = nullptr;
                    int32_t pfx_blocks = 0;
                    if (S.idx_pool_buf_idx != SIZE_MAX) {
                        const auto iv = kv_cow_buf_view(s, S.idx_pool_buf_idx);
                        pool_sfx = iv.sfx;
                        pfx_blocks = iv.pfx_blocks;
                    } else {
                        pool_sfx = seq_buf(s, idx_pool_ptr(S));
                    }
                    qsa_items.push_back(Q4QsaCommitSeqPathItem{
                        qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_ +
                            (size_t) off * (size_t) idx_dim_,
                        fp(B.idx_k_norm),
                        (float*) seq_buf(s, S.idx_raw_ring),
                        pool_sfx,
                        pos0[i],
                        turn0_vals[(size_t) i],
                        packed_paths[(size_t) i],
                        B.idx_block,
                        pfx_blocks,
                        kept[i],
                        0,
                    });
                }
            }
            if (!qsa_items.empty()) {
                q4_qsa_idx_commit_seqs_path(qsa_items.data(), (int) qsa_items.size(),
                                            idx_dim_, n_rot_, theta_scale_, sections_, rms_eps_, st_,
                                            idx_pool_fp16());
                enqueued_commit = true;
            }
        }
        if (batch_overlap && enqueued_commit) {
            ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "keep_step commit submit");
        }
        return;
    }
    if (batch_overlap && df2_ && metal_win_batch_df2_active() && !df2_batch_early_.active) {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap pre-commit");
        df2_tap_ev_pre_recorded_ = true;
    }
    int total_rows = 0;
    if (counts != nullptr) {
        for (int i = 0; i < n; ++i) total_rows += counts[i];
    }
    float* state_bases[Q4GdnRoSeqs::kMaxSeqs]{};
    bool can_lazy =
        poly::metal_gdn_lazy_commit_enabled() && !gdn_state_bf16_ &&
        s_dim_ == 128 && k_heads_ > 0 && (v_heads_ % k_heads_) == 0 && state_ != nullptr &&
        !opt_.dump && total_rows > 64 &&
        n >= kMetalGdnLazyMinSeqs && n <= Q4GdnRoSeqs::kMaxSeqs &&
        poly::metal_detail::gdn_ro_seqs_p8_lazy_ready();
    if (can_lazy) {
        for (const CacheSlot& S : slots_) {
            if (!runs(S.il) || !blocks_[(size_t) S.il].gdn || S.gdn_ro_idx < 0) continue;
            if (S.s == nullptr || ((S.s - state_) & 3) != 0) {
                can_lazy = false;
                break;
            }
        }
    }
    if (can_lazy) {
        const int n_seq_total = sequences();
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            if (s < 0 || s >= n_seq_total || kept[i] < 0 || kept[i] > 255 ||
                tok_off[i] < 0 || int64_t(tok_off[i]) + int64_t(kept[i]) > int64_t(gdn_ro_max_rows_)) {
                can_lazy = false;
                break;
            }
            state_bases[i] = (s == bound_) ? state_ : seqs_[(size_t) s].state;
        }
        if (can_lazy) {
            can_lazy = GdnLazyCommitState::can_arm(seqs, tok_off, kept, state_bases, n);
        }
        if (can_lazy) {
            ensure_metal_gdn_ro_slot1();
            can_lazy = (gdn_ro_buf_slot1_ != nullptr && h_gdn_ro_slot1_.size() == h_gdn_ro_.size());
        }
    }
    bool enqueued_commit = false;
    std::vector<Q4GdnRoCommitItem> gdn_items;
    gdn_items.reserve((size_t) gdn_ro_count_ * (size_t) n);
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il) || !blocks_[(size_t) S.il].gdn || S.gdn_ro_idx < 0) continue;
        const Q4GdnRoLayer& rl = ro_tbl[(size_t) S.gdn_ro_idx];
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const int off = tok_off[i];
            const int k = kept[i];
            gdn_items.push_back(Q4GdnRoCommitItem{
                seq_state(s, S.past),
                seq_state(s, S.s),
                rl.raw_qkv + (size_t) off * (size_t) conv_dim_,
                rl.qkv + (size_t) off * (size_t) conv_dim_,
                rl.alpha + (size_t) off * (size_t) v_heads_,
                rl.beta + (size_t) off * (size_t) v_heads_,
                k,
                0,
            });
        }
    }
    if (!gdn_items.empty()) {
        q4_gdn_commit_all_layers_seqs(gdn_items.data(), (int) gdn_items.size(), s_dim_, v_heads_, k_heads_,
                                      st_, gdn_state_bf16_, /*do_state=*/!can_lazy, /*do_conv=*/true);
        enqueued_commit = true;
    }
    if (can_lazy && !gdn_items.empty()) {
        clear_metal_lazy_in_flight_done();
        if (!lazy_gdn_commit_.arm((int) cur_slot, seqs, tok_off, kept, state_bases, n)) {
            throw std::logic_error(
                "Qwen4::commit_ro_step_verify: metal lazy GDN arm failed after skipping state commit");
        }
    }
    if (has_ple_ && runs(ple_layer_) && ple_ro_in_) {
        std::vector<Q4PleCommitItem> ple_items;
        ple_items.reserve((size_t) n);
        float* ple_hist_base = blocks_[(size_t) ple_layer_].ple_hist;
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const int off = tok_off[i];
            const int k = kept[i];
            ple_items.push_back(Q4PleCommitItem{
                seq_state(s, ple_hist_base),
                ple_ro_in_ + (size_t) off * (size_t) hc_dim_,
                k,
                0,
            });
            auto& rg = ple_ring_[(size_t) s];
            for (int j = 0; j < k; ++j) {
                rg[(size_t) ((pos0[i] + j) & (kPleRing - 1))] = tokens[off + j];
            }
        }
        q4_ple_hist_commit_seqs(ple_items.data(), (int) ple_items.size(), hc_dim_, ple_conv_k_, ple_dil_, st_);
        enqueued_commit = true;
    }
    if (batch_overlap && enqueued_commit) {
        ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "keep_step commit submit");
    }
#else
    (void) seqs; (void) tokens; (void) tok_off; (void) counts; (void) pos0; (void) kept; (void) n; (void) paths;
#endif
}

bool Qwen4::ro_step_verify_defers_arch_flush() const noexcept {
#if defined(STRATA_GPU_METAL)
    return lazy_gdn_commit_.has_pending() && !metal_lazy_in_flight_any_done_ &&
           !ro_step_verify_tree_ && !ro_step_verify_tree16_ &&
           !gdn_state_bf16_ && !opt_.dump && poly::metal_gdn_lazy_commit_enabled() &&
           gdn_ro_buf_slot1_ != nullptr;
#else
    return false;
#endif
}

#if defined(STRATA_GPU_METAL)
void Qwen4::ensure_metal_gdn_ro_slot1() {
    if (metal_gdn_ro_slot1_oom_ || !poly::metal_gdn_lazy_commit_enabled() || gdn_state_bf16_ ||
        s_dim_ != 128 || opt_.dump || gdn_ro_buf_ == nullptr || gdn_ro_count_ <= 0 ||
        gdn_ro_max_rows_ <= 64 || sequences() < kMetalGdnLazyMinSeqs ||
        gdn_ro_buf_slot1_ != nullptr || (int) h_gdn_ro_.size() != gdn_ro_count_) {
        return;
    }
    auto up64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t qkv_f = up64((size_t) gdn_ro_max_rows_ * (size_t) conv_dim_);
    const size_t ab_f = up64((size_t) gdn_ro_max_rows_ * (size_t) v_heads_);
    const size_t per_layer_f = qkv_f + 2 * ab_f;
    const size_t slot1_bytes = (size_t) gdn_ro_count_ * per_layer_f * sizeof(float);
    try {
        gdn_ro_buf_slot1_ = (float*) dmalloc(slot1_bytes, "batch GDN RO lazy commit slot1 stash");
        h_gdn_ro_slot1_ = h_gdn_ro_;
        float* cur1 = gdn_ro_buf_slot1_;
        for (Q4GdnRoLayer& rl1 : h_gdn_ro_slot1_) {
            rl1.qkv = cur1;
            rl1.alpha = cur1 + qkv_f;
            rl1.beta = cur1 + qkv_f + ab_f;
            cur1 += per_layer_f;
        }
    } catch (...) {
        if (gdn_ro_buf_slot1_) {
            try {
                void* p = gdn_ro_buf_slot1_;
                dfree_tracked(p);
            } catch (...) {}
            gdn_ro_buf_slot1_ = nullptr;
        }
        h_gdn_ro_slot1_.clear();
        metal_gdn_ro_slot1_oom_ = true;
        return;
    }
    std::fprintf(stderr,
                 "strata-poly: qwen4: Metal wide-batch lazy GDN commit slot1 ready (%d layers, max_rows=%d, +%.1f MiB)\n",
                 gdn_ro_count_, gdn_ro_max_rows_, (double) slot1_bytes / 1048576.0);
}

void Qwen4::flush_metal_lazy_gdn_entries(const std::vector<GdnLazyCommitState::PendingSeq>& entries, int slot,
                                         const std::vector<uint8_t>* skip_layers) {
    if (entries.empty() || !gdn_ro_buf_ || gdn_ro_count_ <= 0 || state_ == nullptr) return;
    const auto& ro_tbl = h_gdn_ro_for_slot(slot);
    std::vector<Q4GdnRoCommitItem> gdn_items;
    gdn_items.reserve((size_t) gdn_ro_count_ * entries.size());
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il) || !blocks_[(size_t) S.il].gdn || S.gdn_ro_idx < 0 ||
            (size_t) S.gdn_ro_idx >= ro_tbl.size()) {
            continue;
        }
        if (skip_layers && (size_t) S.gdn_ro_idx < skip_layers->size() &&
            (*skip_layers)[(size_t) S.gdn_ro_idx] != 0u) {
            continue;
        }
        const Q4GdnRoLayer& rl = ro_tbl[(size_t) S.gdn_ro_idx];
        const ptrdiff_t state_off = S.s - state_;
        for (const auto& entry : entries) {
            if (entry.keep == 0 || entry.state_base == nullptr) continue;
            const size_t off = (size_t) entry.first;
            gdn_items.push_back(Q4GdnRoCommitItem{
                nullptr,
                entry.state_base + state_off,
                nullptr,
                rl.qkv + off * (size_t) conv_dim_,
                rl.alpha + off * (size_t) v_heads_,
                rl.beta + off * (size_t) v_heads_,
                (int32_t) entry.keep,
                0,
            });
        }
    }
    if (!gdn_items.empty()) {
        q4_gdn_commit_all_layers_seqs(gdn_items.data(), (int) gdn_items.size(), s_dim_, v_heads_, k_heads_,
                                      st_, /*state_bf16=*/false, /*do_state=*/true, /*do_conv=*/false);
    }
}

void Qwen4::flush_metal_pending_lazy_gdn_commit() {
    if (lazy_gdn_commit_.has_pending()) {
        std::vector<GdnLazyCommitState::PendingSeq> pending;
        int slot = 0;
        if (lazy_gdn_commit_.take_all_pending(pending, slot)) {
            flush_metal_lazy_gdn_entries(pending, slot,
                                         metal_lazy_in_flight_any_done_ ? &metal_lazy_in_flight_done_ : nullptr);
        }
    }
    clear_metal_lazy_in_flight_done();
}
#endif

void Qwen4::on_step_windows_ready(const int* seqs, const int* counts, int n, int total_rows, bool will_capture) {
#if defined(STRATA_GPU_METAL)
    if (metal_lazy_in_flight_any_done_) {
        flush_metal_pending_lazy_gdn_commit();
    }
    metal_lazy_step_active_ = false;
    metal_lazy_any_prev_ = false;
    metal_lazy_layers_applied_ = 0;
    metal_lazy_n_segs_ = 0;
    metal_lazy_cur_slot_ = 0;
    metal_lazy_prev_slot_ = 0;

    bool eligible =
        n >= kMetalGdnLazyMinSeqs && n <= Q4GdnRoSeqs::kMaxSeqs &&
        total_rows > 64 && total_rows <= gdn_ro_max_rows_ &&
        poly::metal_gdn_lazy_commit_enabled() &&
        !will_capture && !ro_step_verify_tree_ && !ro_step_verify_tree16_ &&
        !gdn_state_bf16_ && !opt_.dump && !step_ro_verify_ &&
        s_dim_ == 128 && k_heads_ > 0 && (v_heads_ % k_heads_) == 0 && state_ != nullptr &&
        gdn_ro_count_ > 0 && gdn_ro_buf_ != nullptr && gdn_ro_buf_slot1_ != nullptr &&
        h_gdn_ro_slot1_.size() == h_gdn_ro_.size() && (int) h_gdn_ro_.size() == gdn_ro_count_ &&
        seqs != nullptr && counts != nullptr &&
        poly::metal_detail::gdn_ro_seqs_p8_lazy_ready();

    if (eligible) {
        for (const CacheSlot& S : slots_) {
            if (!runs(S.il) || !blocks_[(size_t) S.il].gdn) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (!B.wqkv_gate.p || !B.beta_alpha.p || S.gdn_ro_idx < 0 ||
                (size_t) S.gdn_ro_idx >= h_gdn_ro_.size() ||
                S.s == nullptr || ((S.s - state_) & 3) != 0) {
                eligible = false;
                break;
            }
        }
    }

    if (!eligible) {
        flush_metal_pending_lazy_gdn_commit();
        return;
    }

    float* step_state_bases[Q4GdnRoSeqs::kMaxSeqs]{};
    const int n_seq_total = sequences();
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= n_seq_total) {
            flush_metal_pending_lazy_gdn_commit();
            return;
        }
        step_state_bases[i] = (s == bound_) ? state_ : seqs_[(size_t) s].state;
    }

    std::vector<GdnLazyCommitState::PendingSeq> unconsumed;
    int unconsumed_slot = 0;
    const bool any_prev = lazy_gdn_commit_.consume_for_step(
        seqs, step_state_bases, n,
        metal_lazy_prev_first_, metal_lazy_prev_keep_,
        metal_lazy_cur_slot_, metal_lazy_prev_slot_,
        unconsumed, unconsumed_slot);
    if (!unconsumed.empty()) {
        flush_metal_lazy_gdn_entries(unconsumed, unconsumed_slot);
    }
    metal_lazy_any_prev_ = any_prev;
    metal_lazy_n_segs_ = n;
    metal_lazy_layers_applied_ = 0;
    metal_lazy_in_flight_done_.assign((size_t) gdn_ro_count_, uint8_t(0));
    metal_lazy_in_flight_any_done_ = false;
    metal_lazy_step_active_ = true;
#else
    (void) seqs;
    (void) counts;
    (void) n;
    (void) total_rows;
    (void) will_capture;
#endif
}

void Qwen4::on_step_windows_launched(const int* seqs, const int64_t* pos0, const int* counts, int n) {
#if defined(STRATA_GPU_METAL)
    if (metal_lazy_step_active_) {
        const bool any_prev = metal_lazy_any_prev_;
        const int applied = metal_lazy_layers_applied_;
        const uint8_t cur_slot = metal_lazy_cur_slot_;
        metal_lazy_step_active_ = false;
        metal_lazy_any_prev_ = false;
        metal_lazy_layers_applied_ = 0;
        metal_lazy_n_segs_ = 0;
        if (any_prev && applied != gdn_ro_count_) {
            throw std::logic_error("Qwen4::on_step_windows_launched: metal lazy GDN layer count mismatch");
        }
        lazy_gdn_commit_.commit_consumed();
        clear_metal_lazy_in_flight_done();
        metal_last_ro_slot_ = cur_slot;
    } else {
        metal_last_ro_slot_ = 0;
    }
    df2_batch_early_.active = false;
    df2_batch_early_.is_tree = false;
    df2_batch_early_.n = 0;
    df2_batch_early_.total_rows = 0;
    if (ro_step_verify_tree_ || step_win_ro_verify_tree_) return;
    if (ro_step_verify_tree16_ || step_win_ro_verify_tree16_) {
        (void) try_launch_df2_batch_tree_early_commit(seqs, pos0, counts, n);
        return;
    }
    if (!df2_batch_early_commit_enabled() || !df2_ || !metal_win_batch_df2_active() || !df2_batch_landing_ || !ev_df2_tap_)
        return;
    const int max_chunk = poly::metal_step_r256_enabled() ? 64 : (poly::metal_step_r64_enabled() ? 16 : 8);
    if (df2_in_replay_ || df2_ring_dirty_ || !seqs || !pos0 || !counts ||
        n <= 0 || n > max_chunk)
        return;
    const int nt = df2_->n_taps();
    bool has_last_tap = false;
    if (nt > 0) {
        const int lim = std::min<int>({hi_, (int) df2_tap_slot_.size(), (int) layers_.size()});
        for (int il = lo_; il < lim; ++il) {
            if (df2_tap_slot_[(size_t) il] == nt - 1 && (df2_tap_block_input_ || layers_[(size_t) il].moe)) {
                has_last_tap = true;
                break;
            }
        }
    }
    if (!has_last_tap) return;
    ensure_df2_seqs();
    const auto& cfg = df2_->config();
    if (cfg.use_sliding_window && (DFlash2Drafter::kRing - cfg.sliding_window) < DFlash2Drafter::kMaxRows)
        return;
    const int max_ctx = std::min(
        df2_->batch_landing_rows(),
        poly::metal_step_r256_enabled() ? 256 : (poly::metal_step_r64_enabled() ? 64 : 32));
    DFlash2Drafter::BatchSlotReq reqs[DFlash2Drafter::kMaxBatchReqs]{};
    int total_ctx = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        const int c = counts[i];
        if (s < 0 || s >= (int) df2_seqs_.size() || c < 1 || c > DFlash2Drafter::kMaxRows || pos0[i] < 0)
            return;
        for (int j = 0; j < i; ++j) {
            if (seqs[j] == s) return;
        }
        const Df2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n != 0 || st.synced_pos != pos0[i]) return;
        if (!cfg.use_sliding_window && pos0[i] + c > DFlash2Drafter::kRing) return;
        reqs[i].slot = s;
        reqs[i].anchor = 0;
        reqs[i].n_new = c;
        reqs[i].row_off = total_ctx;
        reqs[i].pos0 = pos0[i];
        total_ctx += c;
    }
    if (total_ctx < 1 || total_ctx > max_ctx) return;

    ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "step_windows early commit submit");
    std::string err;
    if (!df2_->commit_batch_after(ev_df2_tap_, df2_batch_landing_, reqs, n, err)) return;
    df2_batch_early_.active = true;
    df2_batch_early_.is_tree = false;
    df2_batch_early_.n = n;
    df2_batch_early_.total_rows = total_ctx;
    for (int i = 0; i < n; ++i) {
        df2_batch_early_.seqs[i] = seqs[i];
        df2_batch_early_.pos0[i] = pos0[i];
        df2_batch_early_.counts[i] = counts[i];
    }
#else
    (void) seqs; (void) pos0; (void) counts; (void) n;
#endif
}

#if defined(STRATA_GPU_METAL)
void Qwen4::free_metal_tree16_indirect_resources() noexcept {
    if (d_metal_tree16_seg_meta_) {
        try {
            void* p = d_metal_tree16_seg_meta_;
            dfree_tracked(p);
        } catch (...) {}
        d_metal_tree16_seg_meta_ = nullptr;
    }
    if (d_metal_tree16_qsa_groups_) {
        try {
            void* p = d_metal_tree16_qsa_groups_;
            dfree_tracked(p);
        } catch (...) {}
        d_metal_tree16_qsa_groups_ = nullptr;
        metal_tree16_qsa_groups_layers_ = 0;
    }
}

void Qwen4::store_metal_tree16_indirect_kv_seqs(const Q4MetalKvSeqs& kv_seqs, const long long* at_ptr,
                                                int blk_off, int n_blk, size_t kv) {
    Q4MetalKvSeqs seg_kv_seqs{};
    seg_kv_seqs.n_rows = n_blk;
    seg_kv_seqs.is_q8 = kv_seqs.is_q8;
    seg_kv_seqs.is_nvfp4 = kv_seqs.is_nvfp4;
    int n_segs = 0;
    for (int r = 0, len; r < n_blk; r += len) {
        const int seq = rows_of_[blk_off + r].seq;
        len = 1;
        while (r + len < n_blk && rows_of_[blk_off + r + len].seq == seq) ++len;
        seg_kv_seqs.k_data[n_segs] = kv_seqs.k_data[r];
        seg_kv_seqs.k_scales[n_segs] = kv_seqs.k_scales[r];
        seg_kv_seqs.v_data[n_segs] = kv_seqs.v_data[r];
        seg_kv_seqs.v_scales[n_segs] = kv_seqs.v_scales[r];
        seg_kv_seqs.pfx_len[n_segs] = kv_seqs.pfx_len[r];
        ++n_segs;
    }
    q4_kv_store_seqs_metal(k_ + (size_t) blk_off * kv, v_ + (size_t) blk_off * kv, seg_kv_seqs,
                           at_ptr + 2 * blk_off, (int) kv, st_, head_dim_,
                           d_metal_tree16_seg_meta_, n_segs);
}

const metal_detail::QsaA10SeqsGroupDesc* Qwen4::metal_tree16_indirect_qsa_groups(
    const CacheSlot& S, int* out_n_groups) const noexcept {
    if (out_n_groups) *out_n_groups = 0;
    if (metal_tree16_indirect_step_active_ && d_metal_tree16_qsa_groups_ &&
        S.qsa_ro_idx >= 0 && S.qsa_ro_idx < metal_tree16_qsa_groups_layers_ &&
        metal_tree16_indirect_n_groups_cap_ > 0) {
        if (out_n_groups) *out_n_groups = metal_tree16_indirect_n_groups_cap_;
        return d_metal_tree16_qsa_groups_ +
               (size_t) S.qsa_ro_idx * (size_t) kMetalTree16MaxIndirectGroups;
    }
    return nullptr;
}

void Qwen4::stash_tree16_idx_kraw(const Block& B, const CacheSlot& S, bool use_qsa, int64_t pos, int64_t first,
                                  int n, const long long* at) {
    float* dst = qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_;
    q4_tree16_idx_stash_pool(idx_kraw_, fp(B.idx_k_norm), S.idx_raw_ring, dst,
                             use_qsa ? qsa_tree_spec_pool_ : nullptr, d_tree16_,
                             use_qsa ? d_tree_at_ : nullptr, idx_dim_, B.idx_block, n_rot_,
                             theta_scale_, pos, first, n, rms_eps_, st_, at);
}

bool Qwen4::tree16_verify_supported() const {
    return tree16_en_ && tree16_layers_ok_ && opt_.window >= 2 && ro_verify_en_ &&
           opt_.metal_optimize && metal_detail::hw_topo().is_apple10 &&
           ro_verify_supported() && !loop_on() && !basinkv_on() && kv_ring() == 0 && !opt_.dump &&
           d_gdn_ro_ != nullptr && d_tree16_ != nullptr && d_tree_at_ != nullptr &&
           df2_ != nullptr && df2_->block_size() >= 3 && df2_->config().selector_rank == 256;
}

int Qwen4::tree16_window_cap() const {
    return (tree16_en_ && ro_verify_en_ && opt_.window >= 2 && !basinkv_on() && kv_ring() == 0 &&
            !loop_on() && !opt_.dump && rows_ >= tree16_max_nodes_)
               ? tree16_max_nodes_
               : 0;
}

bool Qwen4::tree16_verify_active(int t) const {
    if (!tree16_request_allowed_ || opt_.dump || seq_kv_cow_pfx_len(bound_) > 0) return false;
    if (!tree16_verify_supported() || t < 2 || t > tree16_max_nodes_ || t > gdn_ro_max_rows_ ||
        t > rows_ || t > buf_rows_ || t > std::min(wlogits_rows_, d_picks_rows_) ||
        rows_of_ || in_read_ || in_keep_replay_ || !images_.empty())
        return false;
    if (dflash2_draw_context().temperature > 0.0f && !tree16_residual_en_) return false;
    if (qsa_sel_cap_ <= 0) return false;
    if (tree16_has_dense_only_attn_ && pos_ + t > qsa_sel_cap_) return false;
    return pos_ + t <= opt_.max_context;
}

const PolyTreeSpec16* Qwen4::block_tree16() const {
    if (!tree16_request_allowed_ || dflash2_draw_context().temperature > 0.0f) return nullptr;
    if (!df2_ || !df2_->tree16_mode()) return nullptr;
    const PolyTreeSpec16* ts = df2_->last_tree16();
    if (!ts || ts->is_linear || !tree16_verify_active((int) ts->n)) return nullptr;
    return ts;
}

void Qwen4::prepare_tree16_verify(const PolyTreeSpec16& tree) {
    if (!d_tree16_ || !h_tree16_pin_) return;
    *h_tree16_pin_ = tree;
    if (auto* hv = static_cast<PolyTreeSpec16*>(gpu::host_view(d_tree16_))) {
        std::memcpy(hv, &tree, sizeof(PolyTreeSpec16));
    } else {
        ck(cudaMemcpyAsync(d_tree16_, h_tree16_pin_, sizeof(PolyTreeSpec16), cudaMemcpyHostToDevice, cs(st_)),
           "tree16 spec h2d");
    }
}
#endif

}  // namespace strata::poly
