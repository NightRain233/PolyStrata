// src/poly/qwen4.hpp - Qwen4 MoE (llama.cpp architecture "qwen4exp").
//
// Hyper-connections (hc parallel residual streams, default 4) with gated residual read/write around every token mixer
// and MoE FFN, and a final output_hc_* mixer in place of output_norm.  Hybrid layers: 3/4 Gated Delta Net (sigmoid
// output gate) + 1/4 Query-Sparse Attention (QSA, block-4 mean-pooled indexer selecting top-512 blocks + tail).
// Optional Per-Layer Embedding (PLE) n-gram engram on blk.1 (table stays mmap'd on host; lookup + H2D prefetched in
// begin_step() before blk.0).  Optional 1-layer 4-stream MTP draft block (blk.40) reading raw trunk residual.
#pragma once

#include "basinkv.hpp"
#include "dflash2_poly.hpp"
#include "engine.hpp"
#include "gdn_mma_control.hpp"
#include "qwen4_kernels.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::poly {

class Qwen4 final : public Engine {
public:
    ~Qwen4() override;
    size_t card_row_bytes() const override;
    std::string row_format_tag() const override;
    bool supports_cow_prefix() const override;
    uint64_t capture_cow_prefix(int64_t prefix_len) override;
    bool mount_cow_prefix(uint64_t snapshot_id, int64_t target_len) override;
    bool has_cow_prefix(uint64_t snapshot_id) const override;
    size_t cow_prefix_bytes(uint64_t snapshot_id) const override;
    void release_cow_prefix(uint64_t snapshot_id) override;
    void ensure_step_headroom(const int* seqs, int n_seqs, int tokens_per_seq = 1) override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return true; }
    int mtp_curated_vocab_rows() const { return mtp_dvocab_ ? mtp_head_rows_ : 0; }

protected:
    using Engine::draft_rows;

    void load_geometry() override;
    void load_layer(int il) override;
    Want shexp_want() const override { return dense_type_ ? kGuessMat : kAnyMat; }
    Want head_want() const override { return (dense_type_ && dense_requant_head_) ? kGuessMat : kAnyMat; }
    void begin_pass() override;
    void check_draft_block() override;
    void load_drafter() override;
    void load_block_drafter() override;
    bool own_blocks() const override { return df2_ != nullptr; }
    bool df2_needs_seed() const override;
    int draft_block_cap() const override { return df2_ ? std::min(opt_.window, df2_->block_size()) : opt_.window; }
    bool can_fuse_draft() const override;
    bool fuse_draft_after_window(const int32_t* w, int t) override;
    void on_fused_draft_synced() override;
    void guess_block(int32_t token) override;
    void on_trunk_done(int64_t pos0, int n) override;
    void on_eval_done(int64_t pos0, int n) override;
    void on_read_done(int64_t pos0, int n) override;
    void on_keep(int64_t pos0, int n) override;
    void on_keep_replay(bool active) override;
    void on_reset() override;
    void on_before_step(const int* seqs, int n) override;
    void on_drop_recordings() override;
    void on_keep_truncate(int64_t new_pos, int kept, int win) override;
    void on_after_keep(int64_t new_pos) override;
    bool can_record(int n) const override;
    bool can_direct_bell(int n = 1) const override;
    void on_before_direct_bell(const int* seqs, int n, int tokens_per_seq = 2) override;
    void on_before_capture() override;
    void on_end_capture() override;
    void on_graph_launch() override;
    void on_loaded() override;
    bool has_output_norm() const override { return false; }
    int draft_h_floats() const override { return hc_dim_; }
    bool draft_h_from_residual() const override { return true; }
    bool supports_batch_mtp() const override { return true; }
    bool supports_snap16() const override { return true; }
    bool supports_moe_agg() const override { return true; }
    int agg_tail_state_floats() const override { return hc_; }
    float* agg_tail_state_ptr() override { return gr_inj_ffn_; }
    bool can_defer_agg_tail_write(int il, int next_il) const override {
        return q4_prefill_f16_ && il >= 0 && next_il == il + 1 && next_il < hi_ &&
               next_il < (int) blocks_.size() && !blocks_[(size_t) next_il].has_ple && !df2_ && !opt_.dump;
    }
    void set_agg_deferred_write(bool on) override {
        gr_deferred_write_ = on;
        gr_deferred_moe_combine_ = false;
    }
    void set_agg_ffn_xh_dst(void* dst) override {
        agg_ffn_xh_dst_ = dst;
        if (dst != nullptr) agg_ffn_xh_written_ = false;
    }
    bool agg_ffn_xh_written() const override { return agg_ffn_xh_written_; }
    void draft_rows(const int32_t* tokens, int first, int n) override;
    void draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) override;
    void draft_step(int32_t token, int i) override;
    bool try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok) override;
    bool pick_guess(Likeliest* out) override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return !full_snaps_; }
    bool whole_pdl() const override { return true; }
    bool card_route_supported() const override { return true; }
    bool router_rows_to_host(int) const override {
#if defined(STRATA_GPU_METAL)
        if (q4_metal_fused_epilogue_enabled() && whole_rec_ && !bell_ && all_cached()) return false;
#endif
        return !((full_graph_enabled() || mtp_chain_rec_) && whole_rec_ && !bell_);
    }
    bool prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                int* extra_words) override;
    bool window_full_graph_ready() const override {
        return df2_row_off_ == 0 && (!df2_ || !df2_ring_dirty_);
    }
    bool router_bf16() const override { return true; }
    bool plain_router() const override { return ahead_slots_ > 0; }
    void router_scores(const Layer& L, int n, const void* x_half = nullptr) override;
    int guess_vocab() const override { return 131072; }
    size_t extra_bytes() const override;
    size_t host_extra_bytes() const override;
    void prepare_read_ple(int il, const int32_t* tokens, int64_t pos, int n) override;
    void set_read_next_ple(const int32_t* tokens, int64_t pos, int n) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void alloc_caches() override;
    void assign_scratch() override;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    bool scratch_layouts() const override { return true; }
#endif
    int widest() const override;
    int streams() const override { return hc_; }
    void reset_call() override;
    void begin_step(const int32_t* tokens, int n) override;
    void on_copy_seq(int from, int to) override;
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void prefetch_layer(int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void slots_moved() override;
    bool card_cache_bias() const override { return true; }
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    bool moe_sum_later(int n) const override {
#if defined(STRATA_GPU_METAL)
        return q4_metal_fused_epilogue_enabled() && opt_.metal_optimize && all_layers_moe_combine_ok_ &&
               whole_rec_ && !bell_ && all_cached() && !rows_of_ && !in_step_ && !opt_.dump && !basinkv_on() &&
               snap_bits_ == 0 && !gelu_ && !(situ_beta_ > 0.f) && sh_fo_ != nullptr && sg_ != nullptr &&
               n >= 1 && n <= 8;
#else
        return whole_rec_ && !bell_ && !rows_of_ && !opt_.dump && n >= 1 && n <= 8;
#endif
    }
#if defined(STRATA_GPU_METAL)
    bool bells() const override { return true; }
    bool allow_planar_q8_tensor(const std::string& name) const override;
    bool moe_parallel_wave(Layer& L, int il, int n) override;
#endif
    void moe_shared(const Layer& L, int il, int n) override;
    void moe_shared_half(const Layer& L, int il, int n, const void* x_half) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    void block_rows_of(int n);
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    bool rows_snaps() const override { return true; }
    int64_t turn(int64_t row) const override;
    void shift_rows(ptrdiff_t by) override;

private:
    static constexpr int kPleRing = 32;
    static constexpr int kMaxPlePrefetch = 16;
    static constexpr int kIdxRawRing = 32;
    static constexpr int kKvStageRows = 8192;
    static constexpr int kDf2Ring = DFlash2Drafter::kRing;
    static constexpr int kDf2StageRows = 64;

    struct GrWeights {
        Dev norm;
        Dev down_inject;   ///< merged [hc_dim, hc_lr + hc] when present
        Dev down;          ///< split [hc_dim, hc_lr]
        Dev up;            ///< [hc_lr, hc_dim]
        Dev inject;        ///< split [hc_dim, hc] (null on output_hc / nextn.hc_head)
    };

    struct Block {
        bool gdn = false;
        bool has_ple = false;
        int idx_block = 0;         ///< compress ratio (4) for QSA layers, 0 for dense/GDN
        size_t extra_off = 0;      ///< byte offset in extra_bytes() for incomplete raw indexer tail

        GrWeights hc_attn, hc_ffn;
        Dev wo;
        Dev sh_gate_inp;

        // Gated Delta Net
        Dev wqkv_gate;             ///< merged [n_embd, conv_dim + d_inner] when present
        Dev wqkv, wz;              ///< split fallback
        Dev beta_alpha;            ///< merged [n_embd, 2 * v_heads] (beta FIRST, alpha SECOND)
        Dev alpha, beta;           ///< split fallback
        Dev conv, dt, a, o_norm;
        float* past = nullptr;     ///< 3 * conv_dim in state_
        float* s = nullptr;        ///< v_heads * s_dim * s_dim in state_

        // PLE (blk.1)
        Dev ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
        float* ple_hist = nullptr; ///< ple_hist_len * hc_dim in state_

        // QSA / full attention
        Dev wq, wk, wv, q_norm, k_norm;
        Dev idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
        float* idx_raw_ring = nullptr;   ///< seq_alloc: 32 * idx_dim floats
        float* idx_pool = nullptr;       ///< kv_alloc: idx_dim floats per idx_block rows
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t*   k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t*   v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        block_q4_0* k_q4 = nullptr;
        block_q4_0* v_q4 = nullptr;

        // --kv-resident pinned host copies
        uint16_t*   h_keys = nullptr;
        uint16_t*   h_vals = nullptr;
        int8_t*     h_k_codes = nullptr;
        uint16_t*   h_k_scales = nullptr;
        int8_t*     h_v_codes = nullptr;
        uint16_t*   h_v_scales = nullptr;
        block_q4_0* h_k_q4 = nullptr;
        block_q4_0* h_v_q4 = nullptr;
        int next_attn = -1;
        int basin_layer = -1;
    };

    struct KvStage {
        uint16_t*   keys = nullptr;
        uint16_t*   vals = nullptr;
        int8_t*     k_codes = nullptr;
        uint16_t*   k_scales = nullptr;
        int8_t*     v_codes = nullptr;
        uint16_t*   v_scales = nullptr;
        block_q4_0* k_q4 = nullptr;
        block_q4_0* v_q4 = nullptr;
    };

    bool basinkv_on() const { return opt_.basinkv; }
    /// --basinkv-qsa: BasinKV selects trunk blocks with the model's own QSA indexer instead of Quest/Sphere.
    bool basinkv_qsa_on() const { return opt_.basinkv && opt_.basinkv_qsa; }
    /// True when layer `il` uses Qwen4's own QSA indexer under BasinKV (excludes the MTP draft block `blk.40`).
    bool layer_uses_basinkv_qsa(int il) const {
        return basinkv_qsa_on() && il >= 0 && il < n_layer_ && il < (int) blocks_.size() &&
               blocks_[(size_t) il].idx_block > 0;
    }
    int kv_ring() const { return opt_.kv_resident > 0 && opt_.kv_resident < opt_.max_context ? opt_.kv_resident : 0; }
    int kv_stage_rows() const {
        const int r = kv_ring();
        return r > 0 ? (r < kKvStageRows ? r : kKvStageRows) : 0;
    }
    bool codes_read() const { return opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kQ4_0; }
    int qsa_top_blocks(int idx_block) const { return idx_block > 0 ? idx_top_k_ / idx_block : 0; }
    int qsa_dense_limit(int idx_block) const { return idx_block > 0 ? (qsa_top_blocks(idx_block) + 1) * idx_block - 1 : 0; }

    GrWeights load_gr(int il, const char* prefix, bool need_inject);
    Dev load_hc_norm(const TensorInfo* t, const std::string& name);
    const void* q8_xq() const { return gr_xq_stale_ ? nullptr : xq_; }
    bool gr_can_f16(const GrWeights& w, const float* out_inj, int n) const;
    bool gr_read(const GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n,
                 void* out_xh = nullptr);
    bool gr_read_after_write(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                             float* out_mixed, void* out_xq, float* out_inj, int n,
                             const Q4GrMoeCombine* moe_combine = nullptr, void* out_xh = nullptr);
    bool try_gr_fused(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                      float* out_mixed, void* out_xq, float* out_inj, int n,
                      const Q4GrMoeCombine* moe_combine = nullptr);
#if defined(STRATA_GPU_METAL)
    bool can_sh_gu_swiglu_q8(const Layer& L, int il, int n) const;
    bool can_sh_lin_pair_wave(const Layer& L, int il, int n) const;
    bool can_moe_parallel_wave(const Layer& L, int il, int n) const;
    bool launch_sh_gu_swiglu_q8(const Layer& L, int il, int n);
#endif
    void gr_finish(const GrWeights& w, bool q_first, float* out_mixed, void* out_xq, float* out_inj, int n,
                   bool xn_is_half = false, void* out_xh = nullptr);

    struct PlePrefetchSlot {
        bool active = false;
        strata::ngram::PleReader::Ticket ticket{};
        std::vector<uint32_t> rows;
        std::vector<uint8_t> raw;
    };

    void prepare_ple(const int32_t* tokens, int n, bool async_stream, bool direct_metal = false,
                     bool upload_gpu = true);
    void dequant_ple_raw_from(const uint8_t* raw_base, float* emb_dst, int n) const;
    void dequant_ple_raw(float* emb_dst, int n) const;
    void finish_ple_direct();
    void drain_ple_pending();
    void release_read_ple_buffers();
    void drain_ple_prefetches();
    void prefetch_ple_draft(int32_t token, int step_idx);
    void ple(Block& B, int n);
    void gdn(Block& B, int n);
    void attn(Block& B, int il, int64_t pos, int n);
    void attn_rows(Block& B, int il, int n);
    void attn_store(Block& B, int64_t pos, int n, bool kv_proj_done = false, bool k_rope_done = false);
    void idx_store_pool(Block& B, int64_t pos, int n);
    bool lin_mixed(const Dev* const* ws, float* const* ys, int count, int n);
    void start_ple_warmer();
    void stop_ple_warmer();
    void store_ring(Block& B, int64_t pos, int n, const float* ks, const float* vs);
    void attn_run_stream(Block& B, int il, int64_t pos, int n);
    void attn_stream_dense(Block& B, int il, int64_t pos, int n, const float* q, float* out);
    void attn_stream_qsa(Block& B, int il, int64_t pos, int n, const float* q, float* out,
                         const float* idx_q = nullptr, const float* idx_pool = nullptr);
    void attn_basinkv(Block& B, int il, int64_t pos, int n);
    void attn_basinkv_exact(Block& B, int64_t pos, int n, const float* q, float* out);
    void basin_qsa_select(Block& B, int64_t pos, int n, const int32_t* axes, int cap = -1,
                          bool last_row_at_zero = false);
    void basin_qsa_select_seq(Block& B, int seq, int64_t pos, int m, int row_off, const long long* at_last,
                              int cap = -1);
    void prune_qsa_cow_orphans();
    void attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                    bool whole, float* out, float* ml_out, bool fd);
    void start_kv_stage_dma(const Block& B, int buf, int64_t row0, int m, bool wait_store = false);
    void sync_hot_ring(int64_t pos);
    void turn_of(int64_t row, int32_t* thw) const;
    const int32_t* turns(int64_t pos, int n, int64_t* first);
    const int32_t* block_turns(int64_t pos, int n, int idx_block);
    void draft_input_q4(const int32_t* tokens, int64_t row, const float* h, int n, bool synced_metal = false);
    void validate_draft_head_options();
    void flush_df2_pending();
    void upload_df2_ring(int64_t pos0, int64_t n);
    void ensure_df2_owner_for_pos(int64_t pos0);
    bool fuse_sh_gate(const Layer& L, int il, int n) const;
#if defined(STRATA_GPU_METAL)
    static bool metal_gpu_ple_enabled() noexcept;
    static bool metal_mtp_chain_enabled() noexcept;
    static int metal_mtp_chain_k() noexcept;
    static bool metal_df2_fuse_next_enabled() noexcept;
    void drop_qwen4_metal_graphs();
#endif

    std::vector<Block> blocks_;
    std::vector<bool> rec_layers_;
    std::vector<int> compress_ratios_;
    GrWeights out_hc_;
    GrWeights d_hc_head_;

    // Hyper-connection geometry
    int hc_ = 4, hc_lr_ = 256, hc_dim_ = 0;

    // Attention & QSA indexer geometry
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float theta_scale_ = 0.f, attn_scale_ = 0.f;
    int sections_ = 1;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    int qsa_sel_cap_ = 0;

    // GDN geometry
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int n_gdn_ = 0, n_attn_ = 0, n_qsa_ = 0;
    size_t kv_rs_ = 0;
    size_t extra_bytes_ = 0;
    size_t ple_extra_off_ = 0;
    GdnMmaControl gdn_mma_;
    int chunk_ = 1;

    // PLE geometry & host mmap table
    bool has_ple_ = false;
    int ple_layer_ = -1;
    int ple_ngram_ = 3, ple_per_gram_ = 8, ple_n_heads_ = 0, ple_head_dim_ = 0, ple_dim_ = 0;
    int ple_conv_k_ = 4, ple_dil_ = 3, ple_hist_len_ = 9;
    int32_t ple_eos_ = 0, ple_img_ = 0;
    std::vector<uint64_t> ple_mult_, ple_offsets_, ple_vocab_sizes_;
    const uint8_t* ple_table_ = nullptr;
    std::string ple_path_;
    uint64_t ple_file_offset_ = 0;
    uint32_t ple_type_ = 0;
    size_t ple_row_bytes_ = 0;
    uint64_t ple_table_rows_ = 0;
    std::vector<std::array<int32_t, kPleRing>> ple_ring_;
    std::vector<int64_t> ple_idx_;
    std::unique_ptr<strata::ngram::PleReader> ple_reader_;
    std::vector<uint32_t> ple_row_ids_;
    std::vector<uint8_t> ple_raw_buf_;
    strata::ngram::PleReader::Ticket ple_ticket_{};
    bool ple_ticket_pending_ = false;
    int ple_ticket_rows_ = 0;
    std::array<PlePrefetchSlot, kMaxPlePrefetch> ple_prefetch_;
    int ple_prefetch_n_ = 0;
    std::array<int32_t, kMaxPlePrefetch> ple_draft_tok_{};
    int ple_draft_n_ = 0;
    int64_t ple_draft_pos_ = -1;
    int ple_draft_bound_ = -1;
    std::vector<uint32_t> ple_miss_ids_;
    std::vector<uint8_t> ple_miss_raw_;
    float* h_ple_emb_ = nullptr;   ///< pinned [rows_, ple_dim_]
    void* ple_stream_ = nullptr;
    void* ev_ple_ = nullptr;
    int ple_prepared_rows_ = 0;
    struct ReadNextPle {
        const int32_t* tokens = nullptr;
        int64_t pos = 0;
        int n = 0;
    };
    ReadNextPle read_next_ple_{};
    static constexpr int kMaxReadPleTokens = 16384;
    struct ReadPleBatch {
        bool active = false;
        bool collected = false;
        int seq = -1;
        int64_t pos0 = 0;
        int total = 0;
        int consumed = 0;
        strata::ngram::PleReader::Ticket ticket{};
        std::vector<int32_t> tokens;
        std::vector<uint32_t> row_ids;
        std::vector<uint8_t> raw;
    };
    ReadPleBatch read_ple_{};
    bool ple_inflight_ = false;
    bool ple_wait_needed_ = false;
    bool gr_deferred_write_ = false;
    bool gr_deferred_moe_combine_ = false;
    bool gr_xq_stale_ = false;
    const void* gr_attn_xh_ = nullptr;
    void* agg_ffn_xh_dst_ = nullptr;
    bool agg_ffn_xh_written_ = false;
    int sh_gu_mode_ = 0;               // 0=none, 1=sh_q8_ ready (fused ids_gu_swiglu), 2=g_/u_ ready (lin_pair)
    bool all_layers_moe_combine_ok_ = false;
    std::atomic<bool> ple_warm_stop_{false};
    std::thread ple_warmer_;
    int prev_b6_rows_ = -1;

    // Image rotary axes
    int32_t* axes_ = nullptr;
    int32_t* blk_axes_ = nullptr;
    std::vector<int32_t> h_axes_, h_blk_axes_;
    int64_t axes_pos_ = -1;
    int axes_n_ = 0;
    uint64_t axes_set_ = 0;

    // Device scratch
    float *gr_xn_ = nullptr, *gr_lo_inj_ = nullptr, *gr_lo_ = nullptr, *gr_gate_ = nullptr;
    float *gr_inj_attn_ = nullptr, *gr_inj_ffn_ = nullptr;
    unsigned* gr_q8_cnt_ = nullptr;
    void* gr_lo_q8_ = nullptr;
    float *gr_fused_part_ = nullptr, *gr_fused_ssg_ = nullptr;
    void* sh_q8_ = nullptr;
    float* sh_fo_ = nullptr;
    const void** d_sh_tables_ = nullptr;
    int32_t* d_sh_zero_ids_ = nullptr;
    float *ple_emb_ = nullptr, *ple_k_ = nullptr, *ple_v_ = nullptr, *ple_gated_ = nullptr, *ple_conv_in_ = nullptr;
    float *qkv_gate_ = nullptr, *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr;
    float *beta_alpha_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr;
    float *idx_qraw_ = nullptr, *idx_q_ = nullptr, *idx_kraw_ = nullptr;
    int32_t *qsa_sel_ids_ = nullptr, *qsa_sel_count_ = nullptr;
    float *score_ = nullptr, *awork_ = nullptr, *q8w_ = nullptr, *sg_ = nullptr;
    float* cache_b_ = nullptr;   ///< --cache-bias: each layer's pick bias for the card (slots_moved())
    float* prefill_cache_b_ = nullptr;   ///< --prefill-cache-bias: each layer's pick bias for short prefill (slots_moved())
    size_t score_floats_ = 0, work_halves_ = 0;
    bool fattn_ = false, fdec_ = false;
    int64_t fdec_from_ = 0;

    // --kv-resident streaming state
    KvStage kv_stage_[2];
    void* kv_stream_ = nullptr;
    void* kv_ev_[2] = {nullptr, nullptr};
    void* kv_use_ev_[2] = {nullptr, nullptr};
    void* kv_store_ev_ = nullptr;
    int prefetched_il_ = -1;
    int prefetched_m_ = 0;
    float* part_out_ = nullptr;
    float* part_ml_ = nullptr;
    block_q4_0* q4_stage_k_ = nullptr;
    block_q4_0* q4_stage_v_ = nullptr;
    int q4_stage_srows_ = 0;
    int32_t* h_sel_ids_ = nullptr;
    int32_t* h_sel_count_ = nullptr;
    void* h_qsa_k_ = nullptr;
    void* h_qsa_v_ = nullptr;
    void* h_qsa_ks_ = nullptr;
    void* h_qsa_vs_ = nullptr;

    // Opt-in BasinKV sparse KV-cache offload & lookahead prefetch (--basinkv)
    std::unique_ptr<BasinKvPool> basinkv_;
    uint16_t* basin_stage_k_ = nullptr;
    uint16_t* basin_stage_v_ = nullptr;
    int basin_stage_rows_ = 0;
    bool in_keep_replay_ = false;
    // --basinkv-qsa: block selection from the model's own QSA indexer (trunk layers only; per-layer reduced score
    // planes live inside BasinKvPool so background selection across layers never aliases)
    float* basin_qsa_buf_ = nullptr;   ///< [max_context / min_idx_block] one QSA score per index block, device (st_ only)
    int basin_bscore_blocks_ = 0;

    // --basinkv-paged + --basinkv-qsa: host sidecar of trunk QSA pooled block keys per CoW prefix snapshot ID
    struct QsaCowLayer {
        int il = -1;
        int idx_block = 0;
        std::vector<float> pool;
    };
    struct QsaCowSnapshot {
        int64_t prefix_len = 0;
        std::vector<QsaCowLayer> layers;
        size_t bytes = 0;
    };
    std::unordered_map<uint64_t, QsaCowSnapshot> qsa_cow_snaps_;

    // Optional external DFlash2 speculative block drafter (--draft-model / --dflash2)
    std::unique_ptr<DFlash2Drafter> df2_;
    std::vector<int> df2_tap_slot_;
    float* h_df2_ring_ = nullptr;
    float* d_df2_ring_ = nullptr;   ///< Metal UMA device pointer aliasing h_df2_ring_ (0 extra RAM)
    float* d_df2_stage_ = nullptr;
    float* d_df2_backup_ = nullptr;
    void* ev_df2_tap_ = nullptr;
    int64_t df2_pending_pos0_ = 0;
    int df2_pending_n_ = 0;
    int64_t df2_early_pos0_ = 0;
    int df2_early_n_ = 0;
    int64_t df2_fused_pos0_ = 0;
    int df2_fused_n_ = 0;
    int df2_row_off_ = 0;
    bool df2_early_commit_ = false;
    bool df2_in_replay_ = false;
    bool df2_ring_dirty_ = false;
    int df2_owner_seq_ = -1;        ///< Hybrid DFlash2: seq owning df2_'s KV ring (-1 = unowned)
    int64_t df2_synced_pos_ = -1;   ///< Hybrid DFlash2: pos through which owner seq's taps are synced (-1 = stale)
    int64_t df2_warm_tokens_ = 0;   ///< Hybrid DFlash2: contiguous warm context tokens in df2_'s ring
    bool full_snaps_ = false;

#if defined(STRATA_GPU_METAL)
    // Zero-copy GPU PLE (STRATA_METAL_GPU_PLE=1, >=32 GiB unified memory)
    const void* d_ple_table_ = nullptr;
    uint64_t* d_ple_mult_ = nullptr;
    uint64_t* d_ple_offsets_ = nullptr;
    uint64_t* d_ple_vocab_sizes_ = nullptr;
    int32_t* d_ple_ctx_ = nullptr;
    int32_t* h_ple_ctx_ = nullptr;

    // GPU-chained MTP (STRATA_METAL_MTP_CHAIN=1) + graph-captured draft_rows_of()
    int32_t* d_mtp_tok_ = nullptr;
    Likeliest* d_mtp_block_ = nullptr;
    long long* d_mtp_at_ = nullptr;
    std::map<std::vector<int>, void*> mtp_chain_graphs_;
    std::map<std::vector<int>, void*> draft_rows_graphs_;
    int mtp_chain_n_ = 0;
    int64_t mtp_chain_pos_ = -1;
    int mtp_chain_bound_ = -1;
#endif
    bool mtp_chain_rec_ = false;

    // Opt-in load-time dense weight requantization (--dense-requant)
    uint32_t dense_type_ = 0;
    bool dense_requant_head_ = false;

    // Opt-in curated draft vocabulary (--draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE)
    std::string draft_vocab_file_;
    std::vector<int32_t> draft_vocab_ids_;
    int32_t* mtp_dvocab_ = nullptr;
    int mtp_head_rows_ = 0;
};

}  // namespace strata::poly
