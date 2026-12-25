// metal/src/poly/nemochonk_metal.hpp - Native Metal 4 kernel launchers for Mistral 5 Nano (NemoChonk).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::nemochonk_metal {

constexpr int kNemoMaxExperts = 512;
constexpr int kNemoMaxRoutes  = 49152;
constexpr int kNemoHeadScreenMaxBatch = 4;

struct NemoMoeGroup {
    int32_t n_groups;
    int32_t total_routes;
    int32_t expert_id[kNemoMaxExperts];
    int32_t start[kNemoMaxExperts + 1];
    int32_t member[kNemoMaxRoutes];
    int32_t tok_of[kNemoMaxRoutes];
};

struct NemoGdpCommitLayer {
    float* conv_state;
    float* gdp_state;
    const float* ro_buf;
};

/// Returns true iff Apple10 Metal 4 MPP pipelines compiled cleanly.
bool mpp_ready() noexcept;

/// Warm all pure-MSL (and Apple10 MPP when available) NemoChonk pipelines before ICB capture.
void warm_pipelines();

/// Fused optional prior-layer HC3 write + pre-mixer read + RMSNorm (+ optional MoE shortcut read + RMSNorm)
/// emitting F32, optional FP16, optional Q8_1.
void hc3_pre_norm(float* r, const float* wa, const float* na,
                  const float* wm, const float* nm,
                  float* xn, void* xn_h, void* xq,
                  float* shortcut, void* short_h, void* xq_short,
                  int n_embd, int rows, float eps, void* stream,
                  const float* prev_mix = nullptr, const float* prev_ww = nullptr,
                  const float* prev_upd = nullptr, const float* prev_extra = nullptr);

/// Fused HC3 write (mix * r + w_write * update) + FFN read + RMSNorm emitting F32, optional FP16, optional Q8_1.
void hc3_write_ffn_norm(float* r, const float* mix, const float* w_write, const float* update,
                        const float* wf, const float* nf,
                        float* xn, void* xn_h, void* xq,
                        int n_embd, int rows, float eps, void* stream);

/// HC3 write with optional fused extra residual (`update + extra`).
void hc3_write(float* r, const float* mix, const float* w_write, const float* update, const float* extra,
               int n_embd, int rows, void* stream);

/// HC3 output head read + RMSNorm emitting F32, optional FP16, optional Q8_1.
void hc3_head_norm(const float* r, const float* hc_head_read, const float* out_norm,
                   float* h, void* h_h, void* h_q8,
                   int n_embd, int rows, float eps, void* stream);

/// Fused residual add (x += add_a + add_b) + RMSNorm emitting F32, optional FP16, optional Q8_1.
void add2_rms_norm(float* x, const float* add_a, const float* add_b, const float* norm_w,
                   float* out_f32, void* out_h, void* out_q8,
                   int n_embd, int rows, float eps, void* stream);

/// Fused MTP embed + hidden RMSNorm concatenation -> [rows, 2 * n_embd] (F32 + optional FP16 + optional Q8_1).
void mtp_eh_concat(const float* emb, const float* hid, const float* d_enorm, const float* d_hnorm,
                   float* out_f32, void* out_h, void* out_q8,
                   int n_embd, int rows, float eps, void* stream);

/// Single-read dual RMSNorm from x -> (out_a, out_ah, out_aq) AND (out_b, out_bh, out_bq).
void dual_rms_norm(const float* x, const float* nw_a, const float* nw_b,
                   float* out_a, void* out_ah, void* out_aq,
                   float* out_b, void* out_bh, void* out_bq,
                   int n_embd, int rows, float eps, void* stream);

/// Squared-ReLU with tanh clamp + optional FP16 / Q8_1 output (y may alias x).
void sqrelu_clamp(const float* x, float* y, void* y_h, void* y_q8,
                  int n_total, float limit, void* stream);

/// Single-dispatch fused GDP: conv4+SiLU(Q,K,V) + L2-norm(Q,K) + 3-step Householder recurrence +
/// optional rollback snapshots or read-only verify stash + coherent last-TG conv writeback +
/// per-head SiLU-gate RMSNorm -> F32/FP16/Q8_1.
void gdp_fused(const float* q_in, const float* k_in, const float* v_in, const float* gate_in,
               const float* alpha_in, const float* beta_in,
               const float* conv_w, const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
               float* conv_state, float* gdp_state, float* gdp_o,
               float* out_f32, void* out_h, void* out_q8,
               float* snap_conv, float* snap_state, uint32_t* head_done, size_t snap_stride,
               float* ro_buf, size_t ro_row_stride,
               int rows, int heads, int dim, int v_dim, int r, float eps, uint32_t snaps, void* stream);

/// Minimum floats required in `pre_buf` for 3-stage zero-barrier prefill GDP (dim=128, v_dim=64, r=3).
inline size_t gdp_prefill_buf_floats(int rows, int heads, int dim, int v_dim, int r) noexcept {
    const size_t q_ch = size_t(heads) * size_t(dim);
    const size_t k_ch = size_t(r) * q_ch;
    const size_t v_ch = size_t(r) * size_t(heads) * size_t(v_dim);
    return size_t(rows) * (q_ch + k_ch + v_ch + size_t(1 + r) * size_t(heads));
}

/// 3-stage zero-barrier prefill GDP (dim=128, v_dim=64, r=3, rows>=3):
///   1) 64-core parallel conv4+SiLU+L2-norm(Q,K,V)+g0+beta into `pre_buf` (read-only conv_state)
///   2) Zero-barrier 1-wave P_SPLIT=4 recurrence on `gdp_state` -> `gdp_o`
///   3) 64-core parallel SiLU-gate RMSNorm + final `conv_state` writeback.
void gdp_prefill_d128_v64(const float* q_in, const float* k_in, const float* v_in, const float* gate_in,
                          const float* alpha_in, const float* beta_in,
                          const float* conv_w, const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
                          float* conv_state, float* gdp_state, float* gdp_o, float* pre_buf,
                          float* out_f32, void* out_h, void* out_q8,
                          int rows, int heads, float eps, void* stream);

/// Single-dispatch all-layers commit for read-only GDP verification (0 barriers, 0 atomics).
void gdp_commit_all(const NemoGdpCommitLayer* layers_dev, void* state_base, const void* ro_base,
                    size_t ro_row_stride, int n_layers, int n_keep, int heads, int dim, int v_dim, int r,
                    void* stream);

/// Single-dispatch attention prep: store K/V (FP16 or Q8_0) + LayerNorm(idx_k) -> FP16 idx_keys +
/// optional LayerNorm(xn) -> idx_q_ln (F32/FP16/Q8_1), reading pos from `at` when non-null.
void attn_prep_at(const float* k_in, const float* v_in,
                  const float* idx_k_raw, const float* idx_k_nw, const float* idx_k_nb,
                  void* k_cache, void* k_scales, void* v_cache, void* v_scales, void* idx_keys,
                  const float* xn, const float* idx_q_nw, const float* idx_q_nb,
                  float* idx_q_ln, void* idx_q_ln_h, void* idx_q_ln_q8,
                  const long long* at, int64_t pos, int kv_dim, int idx_dim, int n_embd,
                  int rows, bool kv_q8, bool do_q_ln, float idx_eps, void* stream);

/// Indexer 4-head (or generic) scoring reading pos from `at` when non-null (uses NAX MPP when rows >= 16 and at == nullptr).
void idx_score_at(const float* q, const float* w, const void* keys, float* score,
                  const long long* at, int64_t pos, int score_stride, int rows, int row_off,
                  int room_keys, int idx_heads, float wscale, void* stream);

/// O(N) GPU Radix Top-K selector reading pos from `at` when non-null.
void idx_select_at(const float* score, int32_t* sel, const long long* at, int64_t pos,
                   int score_stride, int sel_stride, int rows, int row_off, int top_k, void* stream);

/// 16-Q-head shared-KV MQA Attention (Split-K TGSM for decode/verify, Apple10 NAX FlashAttention for prefill).
void attend_mqa_at(const float* q, const void* k_cache, const void* k_scales,
                   const void* v_cache, const void* v_scales,
                   const int32_t* sel, float* out, void* out_h, float* part_buf,
                   const long long* at, int64_t pos, int rows, int n_head, int head_dim,
                   int sel_stride, int top_k, int dense_rows, bool kv_q8, float scale, void* stream);

/// GPU sigmoid+bias top-k routing + optional NemoMoeGroup builder (1-barrier fast decode for rows==1,
/// 64-core parallel multi-TG routing for rows > 16).
void route_group(const float* logits, const float* bias, int32_t* ids, float* weights,
                 NemoMoeGroup* grp, int rows, int n_expert, int n_used,
                 bool w_norm, float min_sum, float w_scale, void* stream);

/// Repack MXFP4 up weight [no, ni] -> 16-row 128-bit aligned uint4 tiles (272 B/tile, 0 extra bytes).
void repack_mxfp4_up_tile16(const void* src, void* dst, int no, int ni, void* stream);

/// Batched indirect repack of `count` MXFP4 up experts in-place via contiguous bounce buffer.
void repack_mxfp4_up_tile16_batch(const void* const* table, void* bounce, uint64_t w_off, uint64_t exp_bytes,
                                  int start_e, int count, int no, int ni, void* stream);

/// Repack MXFP4 down weight [no, ni] -> 32x32 transposed-nibble tiles (544 B/tile, 0 extra bytes).
void repack_mxfp4_down_tile32(const void* src, void* dst, int no, int ni, void* stream);

/// Batched indirect repack of `count` MXFP4 down experts into 32x32 tiles via contiguous bounce buffer.
void repack_mxfp4_down_tile32_batch(const void* const* table, void* bounce, uint64_t w_off, uint64_t exp_bytes,
                                    int start_e, int count, int no, int ni, void* stream);

/// Repack MXFP4 down weight [no, ni] -> 256-row 128-byte Apple-L2 cacheline-exact sparse tiles (4352 B/tile, 0 extra bytes).
void repack_mxfp4_down_tile256(const void* src, void* dst, int no, int ni, void* stream);

/// Batched indirect repack of `count` MXFP4 down experts into 256-row sparse tiles via contiguous bounce buffer.
void repack_mxfp4_down_tile256_batch(const void* const* table, void* bounce, uint64_t w_off, uint64_t exp_bytes,
                                     int start_e, int count, int no, int ni, void* stream);

/// Grouped MXFP4 MoE up + squared-ReLU + nz_mask emission (raw GGUF or Tile16 128-bit aligned).
void moe_up_sqrelu_mxfp4(const void* const* table, const NemoMoeGroup* grp,
                         const float* x_in, float* mid_f32, uint32_t* nz_mask,
                         uint64_t w_off, int ni, int no, int n_groups_cap,
                         float clamp_limit, bool use_mpp, void* stream, bool up_tile16 = false);

/// Exact zero-skipping MXFP4 MoE down projection (Tile32 or Tile256 128B Apple-L2 cacheline-exact).
void moe_down_mxfp4_sparse(const void* const* table, const NemoMoeGroup* grp,
                           const float* mid_f32, const uint32_t* nz_mask, float* y_out,
                           uint64_t w_off, int ni, int no, int n_groups_cap, bool use_mpp, void* stream,
                           bool down_tile256 = false);

/// Deterministic route-order weighted combine + optional CPU latent add + routed RMSNorm -> F32/FP16/Q8_1.
void moe_combine_norm(const float* exp_out, const float* weights, const float* cpu_lat,
                      const float* norm_w, float* out_f32, void* out_h, void* out_q8,
                      int latent, int n_used, int rows, float eps, void* stream);

/// Byte sizes for 2-bit shortlist LM head table and batched scratch buffers.
inline size_t head_screen_bytes(int n_in, int n_out) noexcept {
    if (n_in <= 0 || n_out <= 0) return 0;
    return size_t(n_out) * size_t(n_in / 64) * 20u;
}
inline size_t head_screen_cand_bytes(int n_out, int max_batch = kNemoHeadScreenMaxBatch) noexcept {
    return size_t(max_batch) * size_t((n_out + 63) / 64) * 4u * 8u;
}
inline size_t head_screen_part_bytes(int n_out, int max_batch = kNemoHeadScreenMaxBatch) noexcept {
    return size_t(max_batch) * size_t((n_out + 63) / 64) * 8u;
}

/// Pack Q8_0 (is_k8==false) or TileQ8_0_K8 (is_k8==true) target LM head into 2-bit shortlist table.
void pack_head_2bit_q8(const void* head_src, void* screen_dst, int n_in, int n_out, bool is_k8, void* stream);

/// 2-bit full-vocab shortlist + exact top-64 rescore against untouched TileQ8_0_K8 / Q8_0 head -> {tok_next_out, block_out}
/// for `rows >= 1` (single-row fast path or batched <=4-row single-pass shortlist scan!).
void head_screen_top1(const void* head_src, const void* screen, const float* x_f32,
                      void* cand_buf, void* part_buf, int32_t* tok_next_out, void* block_out,
                      int n_in, int n_out, bool is_k8, float head_scale, void* stream, int rows = 1);

}  // namespace strata::poly::nemochonk_metal
