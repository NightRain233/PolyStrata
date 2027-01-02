// src/poly/muse_glimmer.hpp - Meta Muse Glimmer 1.5 dense hybrid SWA/Global Transformer
// (llama.cpp architecture "muse-glimmer" / "muse_glimmer").
//
// Dense text Transformer:
//   * Weightless embedding RMSNorm at layer 0 (eps = rms_eps_).
//   * Pre-attention RMSNorm -> fused attn_qkv (or split attn_q/attn_k/attn_v) + attn_gate [n_embd, q_dim].
//   * Per-head QK-norm (eps = rms_eps_); adjacent-pair NORM RoPE (negative n_rot) on SWA layers, NoPE (rot = 0)
//     on Global layers.
//   * GQA attention (e.g., 32 Q heads / 2 KV heads = 16:1, head_dim = 128, q_dim != n_embd): compact rolling ring
//     on SWA layers and full growable KV cache on Global layers, supporting FP16, --kv q8_0, and --kv nvfp4.
//   * Elementwise sigmoid attention output gate (att *= sigmoid(gate)) -> attn_output -> post-attention RMSNorm
//     (eps = post_norm_eps_ = 1e-8f) + residual.
//   * Pre-FFN RMSNorm (eps = rms_eps_) -> dense SwiGLU FFN -> post-FFN RMSNorm (eps = post_norm_eps_ = 1e-8f) + residual.
//   * Output RMSNorm (eps = rms_eps_) -> output.weight -> logit_scale -> optional final tanh softcap.
//   * Optional external DFlash2 speculative block drafter (--draft-model / --dflash2).
#pragma once

#include "dense_vmm_elastic.hpp"
#include "dflash2_poly.hpp"
#include "engine.hpp"
#include "muse_kernels.hpp"
#include "muse_nvfp4_dense.hpp"
#include "solo_tree16_leviathan.hpp"
#include "strata/poly/kernels.hpp"
#include "swa_ring_watermark.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(STRATA_GPU_METAL) || (!defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__))
#define STRATA_POLY_MUSE_BATCH_DF2_BACKEND 1
#define STRATA_POLY_MUSE_CO_DF2 1
#endif
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND) && !defined(STRATA_GPU_METAL)
#define STRATA_POLY_MUSE_CUDA_CO_DF2 1
#endif

namespace strata::poly {

class MuseGlimmer final : public Engine {
public:
    ~MuseGlimmer() override;

    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    int64_t live_trim_floor() const override;
#if defined(STRATA_POLY_HAS_KV_COW)
    bool supports_kv_cow_prefix() const override;
    bool supports_kv_cow_promote() const noexcept override { return supports_kv_cow_prefix(); }
    int64_t kv_cow_idx_block() const override;
    int64_t kv_cow_min_len() const override;
#endif
    static void set_kv_cow_for_test(int mode) noexcept;
    static void set_pack_prefill_for_test(int mode) noexcept;
    static void set_df2_gpu_ring_for_test(int mode) noexcept;
    static void set_df2_gpu_embed_for_test(int mode) noexcept;
    static void set_fuse_norm_for_test(int mode) noexcept;
    static void set_cuda_batch_df2_for_test(int mode) noexcept;
    static void set_cuda_batch_df2_caps_for_test(int max_c, int max_r, int max_w) noexcept;
    static void set_cuda_df2_ring_cache_for_test(int mode) noexcept;
    static void set_metal_batch_df2_caps_for_test(int max_c, int max_r, int max_w) noexcept;
    static void set_metal_tree16_for_test(int mode, int max_nodes = 0, int max_width = 0,
                                          float decay = 0.0f) noexcept;
#if defined(STRATA_POLY_MUSE_CO_DF2)
    static void set_co_df2_max_bytes_for_test(size_t bytes) noexcept;
    static void set_co_df2_soft_keep_bytes_for_test(size_t bytes) noexcept;
#endif
    static int cuda_batch_df2_max_c_for_test(bool nvfp4_wide = false) noexcept;
    static int cuda_batch_df2_max_r_for_test(bool nvfp4_wide = false) noexcept;
    static int cuda_batch_df2_auto_w_for_test(int n_active, int max_r) noexcept;
    static bool df2_gpu_ring_enabled() noexcept;
    bool nvfp4_dense_active() const noexcept { return nvfp4_dense_on_; }
    bool nvfp4_ada_dense_active() const noexcept { return nvfp4_ada_on_; }
    bool nvfp4_sm120_plan_active() const noexcept { return nvfp4_dense_on_ && nvfp4_ctx_.sm120_plan_active(); }
    bool nvfp4_sm121_prefill_active() const noexcept { return nvfp4_dense_on_ && nv4_sm121_pf_ready_; }
    bool nvfp4_wide_batch_df2_active() const noexcept {
        return nvfp4_dense_on_ && df2_ != nullptr &&
               df2_->weight_quant() == DFlash2Drafter::WeightQuant::kNVFP4;
    }

    DFlash2Drafter* dflash2_drafter() noexcept { return df2_.get(); }
    const DFlash2Drafter* dflash2_drafter() const noexcept { return df2_.get(); }
    bool has_cuda_gpu_embed() const noexcept { return cuda_gpu_embed_ && cuda_tok_embd_ != nullptr; }
    bool has_engine_gpu_embed() const noexcept {
        return d_tok_embd_ != nullptr && d_tok_ids_ != nullptr && h_tok_ids_ != nullptr;
    }
    bool has_df2_gpu_ring() const noexcept { return d_df2_ring_ != nullptr; }
    int df2_ring_cap() const noexcept { return df2_ring_cap_; }
#if defined(STRATA_GPU_SYCL)
    bool can_burst_window() const override { return false; }
#else
    bool can_burst_window() const override { return !df2_ && Engine::can_burst_window(); }
#endif
    bool df2_needs_seed() const override;
    bool can_fuse_draft() const override;
    int draft_block_cap() const override { return df2_ ? std::min(opt_.window, df2_->block_size()) : opt_.window; }
    int batch_df2_draft_stride() const noexcept override { return DFlash2Drafter::kMaxBlockDrafts; }
    double default_dcut_min_slope() const noexcept override;
    bool default_solo_leviathan_dcut() const noexcept override;
    bool default_full_draft_window() const noexcept override;
    bool step_wkey_uses_max_room(int R) const override;
    bool use_cuda_solo_gpu_embed() const noexcept override { return true; }
    void set_prompt_end_hint(int64_t end_pos) override {
        prompt_end_hint_ = end_pos;
        if (next_) next_->set_prompt_end_hint(end_pos);
    }
    bool sees() const override { return true; }
#if defined(STRATA_GPU_METAL)
    bool tree16_verify_supported() const override;
    bool tree16_residual_enabled() const override { return tree16_residual_en_ && tree16_verify_supported(); }
    int tree16_window_cap() const override;
    const PolyTreeSpec16* block_tree16() const override;
    bool build_solo_residual_tree16(int32_t anchor, int max_nodes, float draw_temp, uint64_t seed,
                                    uint64_t counter, SoloResidualTree16Result& out) const override;
#endif
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    bool supports_batch_df2() const override;
    bool ro_step_verify_supported() const override;
    int batch_window_rows_cap() const override;
    int batch_df2_max_active_seqs() const override;
    bool batch_df2_slot_ready(int seq) const override;
    bool draft_batch_blocks(const int* seqs, const int32_t* anchors, int n,
                            int32_t* drafts_out, float* probs_out, int stride, int* counts_out,
                            int max_drafts_cap = 0) override;
#endif

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void on_loaded() override;
    void begin_pass() override;
    bool load_output_custom(const TensorInfo* head, bool pass1) override;
    bool try_lin_custom(const Dev& w, const float* x, float* y, int n) override;
    float embed_scale() const override { return tok_embd_scale_; }
    bool norm_proj_in_q4k_eligible() const noexcept override;
    void load_block_drafter() override;
    bool own_blocks() const override { return df2_ != nullptr; }
    void guess_block(int32_t token) override;
    bool fuse_draft_after_window(const int32_t* w, int t) override;
    void on_fused_draft_synced() override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void begin_step(const int32_t* tokens, int n) override;
    bool prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                int* extra_words) override;
    void read_begins(const int32_t* tokens, int n) override;
    void layer_head(Layer& L, int il, int n) override;
    bool layer_head_pack(Layer& L, int il, const Pack& pk, float* pack_r) override;
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int first, int rows, float* h) override;
    void finish_logits(float* logits, int rows) override;
    void on_eval_done(int64_t pos0, int n) override;
    void on_read_done(int64_t pos0, int n) override;
    void on_end_read() override;
    void on_keep(int64_t pos0, int n) override;
    void on_keep_replay(bool active) override;
    void on_eval_abort() override;
    using Engine::on_before_step;
    void on_before_step(const int* seqs, int n, bool with_guesses) override;
    void on_after_step(const int* seqs, const int64_t* pos0, int n) override;
    void on_step_abort() override;
    bool step_captures_taps() const override;
#if defined(STRATA_GPU_METAL)
    bool allow_planar_q4k_n16_tensor(const std::string& name) const override;
    bool ro_verify_supported() const override { return tree16_verify_eligible(); }
    bool tree16_verify_active(int t) const override;
    void prepare_tree16_verify(const PolyTreeSpec16& tree) override;
    void commit_ro_verify_tree(int n, const PolyCommitPath& path) override;
#endif
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    void ensure_ro_step_verify() override;
    void commit_ro_step_verify(const int* seqs, const int32_t* tokens, const int* tok_off, const int* counts,
                               const int64_t* pos0, const int* kept, int n,
                               const PolyCommitPath* paths = nullptr) override;
    void on_before_step_windows(const int* seqs, int n) override;
    void on_keep_step(const int* seqs, const int64_t* pos0, const int* tok_off, const int* kept, int n,
                      const PolyCommitPath* paths = nullptr) override;
    void on_abandon_step() override;
    bool wants_mid_read_state_saved() const noexcept override;
    void on_state_saved(const uint8_t* state, size_t bytes, int64_t pos) override;
    void on_state_loaded(const uint8_t* state, size_t bytes, int64_t pos) override;
    void on_copy_seq_many(int from, const std::vector<int>& dsts) override;
#if defined(STRATA_POLY_MUSE_CO_DF2)
    void on_co_read_begin(int lead, int64_t lead_pos0, int lead_n, const CoRead* co, int n_co) override;
    void on_co_read_done() override;
    void flush_co_read_deferred() override;
    void on_co_read_abort() override;
#endif
#endif
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void save_extra_only(uint8_t* dst) override;
    bool burst_needs_extra(int t) const override;
    void restore_extra_only(const uint8_t* src, int64_t pos) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void on_burst_rollback() override;
    void on_reset() override;
    void on_copy_seq(int from, int to) override;
    void on_seq_write(int seq, int64_t end_pos) override;
    void on_keep_truncate(int64_t new_pos, int kept, int win) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    bool can_record(int n) const override;
    void on_before_capture() override;
    bool can_gpu_embed_rows(const int32_t* tokens, int64_t pos, int n) const override;
    bool try_gpu_embed_rows(const int32_t* tokens, int64_t pos, int n, float* dst_dev) override;
    uint64_t subsystem_vram_bytes() const override;
    bool arch_dense_vram_elastic() const noexcept override;
    size_t arch_dense_shed_bytes() const noexcept override;
    bool arch_dense_needs_restore() const noexcept override;
    void sync_arch_streams() override;
    size_t arch_dense_tier1b_avail_bytes() const noexcept override;
    size_t arch_dense_tier2_avail_bytes() const noexcept override;
    size_t shed_arch_dense_tier1b(void* stream) override;
    size_t shed_arch_dense_tier2(size_t target_bytes, void* stream,
                                 const std::function<void()>& before_unmap_cb) override;
    bool restore_arch_dense_vram(void* stream, std::string* err_out) override;

private:
    friend struct SaveExtraOnlyTestAccess;

    static constexpr size_t kScoreFloats = size_t(16) << 20;
    static constexpr size_t kQ8WorkRows = 2048;

    struct Block {
        bool swa = false;   ///< true: SWA ring + NORM RoPE; false: Global full KV + NoPE
        Dev wqkv, wq, wk, wv, wgate, wo;
        Dev q_norm, k_norm, post_attn, post_ffn;
        Dev rope_freqs;
        Dev ffn_gate, ffn_up, ffn_down;

        // Native persistent ModelOpt NVFP4 projections (active iff nvfp4_dense_on_).
        muse_nvfp4_dense::Nvfp4Matrix nv4_qkv_gate;  ///< fused [q_dim + 2*kv_dim + q_dim, n_embd]
        muse_nvfp4_dense::Nvfp4Matrix nv4_qkv;       ///< fused [q_dim + 2*kv_dim, n_embd] (if attn_qkv.weight)
        muse_nvfp4_dense::Nvfp4Matrix nv4_q, nv4_k, nv4_v, nv4_gate;
        muse_nvfp4_dense::Nvfp4Matrix nv4_wo;
        muse_nvfp4_dense::Nvfp4Matrix nv4_gate_up;   ///< fused [2*n_ff, n_embd]
        muse_nvfp4_dense::Nvfp4Matrix nv4_ffn_gate, nv4_ffn_up;
        muse_nvfp4_dense::Nvfp4Matrix nv4_ffn_down;

        uint16_t* keys = nullptr;       ///< FP16 KV: max_context rows (Global) or ring_ rows (SWA)
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;      ///< --kv q8_0 (or SWA under --kv nvfp4): n_kv * head_dim int8 codes per row
        uint16_t* k_scales = nullptr;   ///< --kv q8_0 (or SWA under --kv nvfp4): n_kv * (head_dim / 32) fp16 scales per row
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        uint8_t* k_nvfp4 = nullptr;     ///< --kv nvfp4 (Global only): n_kv * (head_dim/2 + head_dim/16) bytes per row
        uint8_t* v_nvfp4 = nullptr;
#if defined(STRATA_POLY_HAS_KV_COW)
        size_t k_buf_idx = SIZE_MAX;
        size_t v_buf_idx = SIZE_MAX;
        size_t ks_buf_idx = SIZE_MAX;
        size_t vs_buf_idx = SIZE_MAX;
#endif
    };

    struct MuseKv2Seg {
        const void* pfx_k = nullptr;
        const void* pfx_v = nullptr;
        const uint16_t* pfx_ks = nullptr;
        const uint16_t* pfx_vs = nullptr;
        void* sfx_k = nullptr;
        void* sfx_v = nullptr;
        uint16_t* sfx_ks = nullptr;
        uint16_t* sfx_vs = nullptr;
        int64_t pfx_len = 0;
    };

    bool q8() const { return opt_.kv_format == KvFmt::kQ8_0; }
    bool nvfp4_kv() const { return opt_.kv_format == KvFmt::kNvfp4; }
    bool swa_q8() const { return q8() || nvfp4_kv(); }
    static bool kv_cow_on() noexcept;
    static bool pack_prefill_enabled() noexcept;
    static bool co_df2_enabled() noexcept;
    static bool fuse_norm_enabled() noexcept;
    bool kv_cow_eligible_at_alloc() const noexcept;
    MuseKv2Seg kv2seg_of(int seq, const Block& B) const noexcept;
    bool can_defer_post_ffn(int il, int n) const noexcept;
    bool direct_df2_tap_target(int il, int n, float*& dst, int64_t& stride) const noexcept;
    int attn_q8_req_grp(const Block& B, int n) const noexcept;
    bool attn_kv_matches_q8_req_grp(const Block& B, int n, int q8_g) const noexcept;
    int ffn_q8_req_grp(const Block& B, int n) const noexcept;
    static bool metal_df2_fuse_next_enabled() noexcept;
    void project_qkv_gate(const Block& B, int n, const float*& q_in, const float*& k_in, const float*& v_out,
                          const void* xq_in, bool xq_is_half, int q8_req_gsize = 0);
    void project_wo(const Block& B, int n);
    void project_ffn(const Block& B, int n, const void* ffn_xq, bool ffn_half, int ffn_q8_g);
    bool check_nvfp4_dense_eligible() const noexcept;
    bool can_use_nvfp4_ada_scratch(int n, int cols) const noexcept;
    bool pick_nvfp4_ada_scratch(const float* x, const float* y, int n, int n_in, int n_out,
                                void*& out_ptr, size_t& out_bytes) const noexcept;
    void store(const float* x, const Block& B, int64_t pos, int n, bool value);
    void store_kv_pair(const float* k_ptr, const float* v_ptr, const Block& B, int64_t pos, int n);
    void run_single_attn(const Block& B, const float* q_ptr, float* att_ptr, int64_t pos, int n);
    void attn(Block& B, int64_t pos, int n, const void* xq_in, bool xq_is_half, int q8_req_gsize = 0);
    void attn_rows(Block& B, int n, const void* xq_in, bool xq_is_half, int q8_req_gsize = 0);
    void save_ring(int il, int64_t pos, uint8_t* rings);
    template <class F>
    void window_runs(int64_t pos, F&& f) const;

    static constexpr int kDf2Ring = DFlash2Drafter::kRing;
    static constexpr int kDf2StageRows = 256;
    void init_df2_tap_ring();
    void record_df2_tap(int slot, int n);
    void flush_df2_pending();
    void flush_df2_ring();
    void upload_df2_ring(int64_t pos0, int64_t n);
    void ensure_df2_owner_for_pos(int64_t pos0);
    void invalidate_df2(bool reset_to_zero);
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    struct MuseDf2SeqState {
        int64_t synced_pos = -1;
        int64_t warm_tokens = 0;
        int64_t pending_pos0 = 0;
        int pending_n = 0;
        int pending_row_off = 0;
        bool pending_from_batch = false;
    };
    void ensure_df2_seqs();
    void ensure_win_df2_slot_for_pos(int s, int64_t pos0);
    void invalidate_df2_slot(int s, bool reset_to_zero);
    void flush_df2_seq_pending(int s);
    void flush_df2_all_pending(bool only_solo, bool only_batch);
    void upload_df2_ring_slot(int s, int64_t pos0, int64_t n);
    void flush_df2_ring_slot();
    void batch_df2_copy_seq(int from, int to);
    void batch_df2_guess_solo(int32_t token);
    void batch_df2_on_read_done(int64_t pos0, int n);
    void batch_df2_on_eval_done(int64_t pos0, int n);
    void batch_df2_on_keep(int64_t pos0, int n);
#if defined(STRATA_POLY_MUSE_CO_DF2)
    struct CoDf2Entry {
        int seq = -1;
        int64_t start_pos = 0;
        int64_t end_pos = 0;
        int64_t keep_start = 0;
        int64_t keep_n = 0;
        size_t row_base = 0;
    };
    void free_co_df2_dev_buf() noexcept;
    void record_co_read_df2_tap(int seq, int64_t call_pos, int call_n, int slot, const float* src_r);
#endif
#endif
#if defined(STRATA_GPU_METAL)
    bool tree16_verify_eligible() const;
    bool try_rewind_df2_slot_metal(int64_t pos);
#endif

    std::vector<Block> blocks_;
    std::vector<uint8_t> swa_;
    Dev rope_freqs_;             ///< optional global rope_freqs.weight
    bool rope_freqs_loaded_ = false;
    bool has_fused_qkv_ = false;
    bool has_q4k_proj_ = false;
    bool has_nvfp4_ada_dense_ = false;
    bool all_blocks_nvfp4_ = false;
    bool nvfp4_ada_on_ = false;
    float tok_embd_scale_ = 1.0f;

    // Persistent native ModelOpt NVFP4 dense engine (0 duplicate dense_ bytes when active).
    bool nvfp4_dense_on_ = false;
    bool nv4_sm121_pf_ready_ = false;
    int nvfp4_pass_ = 0;
    muse_nvfp4_dense::Nvfp4LinearCtx nvfp4_ctx_;
    muse_nvfp4_dense::Nvfp4Matrix nvfp4_head_;
    float* nv4_gu_buf_ = nullptr;    ///< [buf_rows, 2*n_ff] (aliases g_ when g_/u_ contiguous)
    float* nv4_qkvg_buf_ = nullptr;  ///< [buf_rows, 2*q_dim+2*kv_dim] (aliases nv4_gu_buf_ when fits)

    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float theta_scale_ = 1.f;
    float attn_scale_ = 0.f;
    float post_norm_eps_ = 1e-8f;
    float logit_scale_ = 1.f;
    float softcap_ = 0.f;
    int window_ = 0;             ///< sliding window length (tokens attended including self)
    int ring_ = 0;               ///< SWA ring capacity: min(max_context, window_ + rows_)
    int keep_ = 0;               ///< SWA rows persisted in snapshots: min(window_, ring_)
    int n_full_ = 0;             ///< Global attention layers run by this card
    int n_swa_ = 0;              ///< SWA layers run by this card
    SwaRingWatermark swa_wm_;    ///< per-sequence earliest intact row in SWA rings
    int chunk_ = 1;
    bool caches_shared_init_ = false;
    int kv_cow_alloc_latched_ = -1;

    // Device scratch
    float* qkv_ = nullptr;       ///< allocated only when fused attn_qkv.weight is present
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *gate_ = nullptr,
          *att_ = nullptr, *score_ = nullptr;
    size_t score_n_ = 0;
    float* awork_ = nullptr;
    float* q8w_ = nullptr;
    size_t work_halves_ = 0;

    // Optional external DFlash2 speculative block drafter (--draft-model / --dflash2)
    std::unique_ptr<DFlash2Drafter> df2_;
    std::vector<int> df2_tap_slot_;
    float* h_df2_ring_ = nullptr;
    float* d_df2_ring_ = nullptr;     ///< Metal UMA device pointer aliasing h_df2_ring_ or CUDA-owned GPU tap ring
    float* d_df2_stage_ = nullptr;
    int df2_ring_cap_ = kDf2Ring;
    bool df2_ring_dev_owned_ = false;
    void* ev_df2_tap_ = nullptr;
    void* cuda_tok_embd_ = nullptr;   ///< optional GPU token_embd copy for CUDA DFlash2 / prefill embed_gather
    DenseVmmBacking cuda_tok_embd_vmm_;
    bool df2_graphs_suspended_ = false;
    int32_t* cuda_d_tok_ids_ = nullptr;
    int32_t* cuda_h_tok_ids_ = nullptr;
    int cuda_tok_ids_cap_ = 0;
    void* ev_cuda_tok_ids_ = nullptr;
    bool cuda_tok_ids_pending_ = false;
    bool cuda_gpu_embed_ = false;
    int64_t df2_pending_pos0_ = 0;
    int df2_pending_n_ = 0;
    int64_t df2_fused_pos0_ = 0;
    int df2_fused_n_ = 0;
    bool df2_in_replay_ = false;
    bool df2_ring_dirty_ = false;
    int64_t prompt_end_hint_ = -1;
    int64_t df2_ring_start_ = -1;
    int64_t df2_ring_end_ = 0;
    int df2_owner_seq_ = -1;
    int64_t df2_synced_pos_ = -1;
    int64_t df2_warm_tokens_ = 0;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    struct MuseDf2RingSnap {
        uint64_t key = 0;
        int64_t pos = -1;
        int64_t warm_tokens = 0;
        int32_t epoch = 1;
        uint64_t stamp = 0;
        std::vector<uint8_t> buf;
    };
    static constexpr size_t kMuseDf2RingCacheMax = 8;
    std::vector<MuseDf2SeqState> df2_seqs_;
    float* df2_batch_landing_ = nullptr;
    int df2_batch_landing_cap_ = 0;
    int df2_ring_owner_seq_ = -1;
    std::vector<MuseDf2RingSnap> df2_ring_cache_;
    std::vector<uint8_t> df2_ring_save_tmp_;
    uint64_t df2_ring_cache_clock_ = 0;
#if defined(STRATA_POLY_MUSE_CO_DF2)
    std::vector<CoDf2Entry> co_df2_seqs_;
    float* co_df2_dev_buf_ = nullptr;
    size_t co_df2_dev_cap_rows_ = 0;
    bool co_df2_active_ = false;
    bool co_df2_deferred_upload_ = false;
    bool df2_step_capture_ = false;
#endif
#endif
#if defined(STRATA_GPU_METAL)
    bool tree16_en_ = false;
    bool tree16_residual_en_ = false;
    bool any_swa_rope_freqs_ = false;
    int tree16_max_nodes_ = 16;
    int tree16_width_ = 3;
    float tree16_temp_ = 1.0f;
    float tree16_decay_ = 0.90f;
    PolyTreeSpec16* d_tree16_ = nullptr;
    PolyTreeSpec16* h_tree16_pin_ = nullptr;
#endif
};

/// Compute the next chunk end `c1` in `(c0, n]` of size `<= max_chunk` for `MuseGlimmer::attn_rows()`.
/// Keeps contiguous runs of the same `(seq, pos + k)` intact whenever a run fits within `max_chunk`;
/// only splits a run if a single run itself exceeds `max_chunk` (in which case it emits a full `max_chunk`
/// slice of that run, preserving causal store-before-attend ordering across chunks).
template <typename RowT>
inline int next_attn_rows_chunk_end(const RowT* rows, int n, int c0, int max_chunk) noexcept {
    if (!rows || c0 >= n || max_chunk <= 0) return c0;
    const int limit = std::min(n, c0 + max_chunk);
    if (limit == n) return n;
    int cur = c0;
    while (cur < limit) {
        int m = 1;
        while (cur + m < n && rows[cur + m].seq == rows[cur].seq && rows[cur + m].pos == rows[cur].pos + m) {
            ++m;
        }
        if (cur + m <= limit) {
            cur += m;
        } else {
            return (cur > c0) ? cur : limit;
        }
    }
    return cur;
}

}  // namespace strata::poly
