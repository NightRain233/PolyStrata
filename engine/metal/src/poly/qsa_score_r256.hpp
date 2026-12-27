// metal/src/poly/qsa_score_r256.hpp - Apple10 R <= 256 single-dispatch QSA non-attend
// batch pipeline (shared-prefix + suffix MPP score, general score, radix top-K, KV store,
// and indexer pool store) using a per-slot gpu::Event device descriptor ring.
// Default ON on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE; OFF (0) on all other tiers.
// Allocates 0 GPU bytes and compiles 0 pipelines on non-Apple10 or when disabled.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

inline constexpr int kQsaScoreR256MaxRows = 256;

/// Apple10 R <= 256 single-dispatch QSA non-attend batch pipeline toggle
/// (STRATA_METAL_QSA_SCORE_R256): default ON on apple10-ultra-96g+ when STRATA_METAL_AUTOTUNE=1;
/// OFF on all other tiers and under STRATA_METAL_AUTOTUNE=0; explicit =0/1 always wins; fail-closed on non-Apple10.
bool metal_qsa_score_r256_enabled() noexcept;
void metal_qsa_score_r256_set_override(int v) noexcept;

/// Apple10 non-contiguous multi-room grouping for R <= 256 QSA indexer block scoring
/// (STRATA_METAL_QSA_SCORE_R256_GROUPED): default ON on apple10-ultra-96g+ when STRATA_METAL_AUTOTUNE=1;
/// OFF on all other tiers and under STRATA_METAL_AUTOTUNE=0; explicit =0/1 always wins;
/// requires metal_qsa_score_r256_enabled().
bool metal_qsa_score_r256_grouped_enabled() noexcept;
void metal_qsa_score_r256_grouped_set_override(int v) noexcept;

/// Warm all R <= 256 pipelines at startup (no-op / 0 pipelines / 0 B when disabled or non-Apple10).
void q4_qsa_score_r256_warm_pipelines();

/// Per-row descriptor for single-dispatch R <= 256 multi-sequence KV store (NVFP4-G16, Q8_0, or FP16).
struct QsaKvStoreR256Desc {
    int n_rows = 0;
    int is_q8 = 0;
    int is_nvfp4 = 0;
    void* k_data[kQsaScoreR256MaxRows]{};
    void* k_scales[kQsaScoreR256MaxRows]{};
    void* v_data[kQsaScoreR256MaxRows]{};
    void* v_scales[kQsaScoreR256MaxRows]{};
    int32_t pfx_len[kQsaScoreR256MaxRows]{};
};

/// Opt-in gated single-dispatch R <= 256 multi-sequence K+V scatter store (NVFP4-G16, Q8_0, or FP16).
/// Returns true iff launched; false to fall back safely to chunk-32 q4_kv_store_seqs_metal.
bool q4_kv_store_seqs_r256(const float* k, const float* v, const QsaKvStoreR256Desc& seqs,
                           const long long* at, int kv_elems, void* stream, int head_dim = 0);

/// Opt-in gated single-dispatch R <= 256 multi-sequence QSA indexer block scoring
/// (shared-prefix MPP + suffix MPP in ParallelScope, or general SIMT R <= 256 fallback).
/// Returns true iff launched; false to fall back safely to chunk-32 scoring.
bool q4_qsa_score_seqs_r256(const float* idx_q, const void* const* pools,
                            const void* const* pfx_pools, const int32_t* pfx_blocks,
                            const int32_t* max_blocks_row, float* score, int score_stride,
                            int max_blocks, int idx_heads, int idx_dim, int idx_block,
                            const long long* at, int rows, bool f16_idx, void* stream);

/// Opt-in gated single-dispatch R <= 256 multi-sequence QSA indexer block scoring with
/// non-contiguous multi-room grouping (requires metal_qsa_score_r256_grouped_enabled()).
/// Returns true iff launched; false to fall back safely to chunk-32 scoring.
bool q4_qsa_score_seqs_r256_grouped(const float* idx_q, const void* const* pools,
                                    const void* const* pfx_pools, const int32_t* pfx_blocks,
                                    const int32_t* max_blocks_row, float* score, int score_stride,
                                    int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                    const long long* at, int rows, bool f16_idx, void* stream);

/// Opt-in gated single-dispatch R <= 256 exact radix top-K selection.
/// Returns true iff launched; false to fall back safely to q4_qsa_topk_seqs_metal.
bool q4_qsa_topk_seqs_r256(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                           int32_t* sel_count, int top_blocks, int idx_block,
                           const long long* at, int rows, void* stream);

/// Opt-in gated single-dispatch R <= 256 QSA indexer raw store + block pool (FP16 or FP32 idx_pool).
/// Returns true iff launched; false to fall back safely to chunk-64 q4_idx_store_pool_seqs[_f16].
bool q4_idx_store_pool_seqs_r256(const float* idx_kraw, const float* w_k_norm,
                                 float* const* raw_rings, void* const* pools,
                                 const int32_t* pfx_blocks, bool pool_f16,
                                 const long long* at, int idx_dim, int idx_block,
                                 int n_rot, float theta_scale, int sections,
                                 int rows, float eps, void* stream);

namespace metal_detail {

/// Flag helper for STRATA_METAL_QSA_SCORE_R256 (override > explicit env > metal_tier_defaults_now().qsa_score_r256):
/// default ON on apple10-ultra-96g+ when STRATA_METAL_AUTOTUNE=1; OFF on all other tiers and under
/// STRATA_METAL_AUTOTUNE=0; explicit STRATA_METAL_QSA_SCORE_R256=0/1 always wins.
bool qsa_score_r256_flag_on() noexcept;

/// Flag helper for STRATA_METAL_QSA_SCORE_R256_GROUPED
/// (override > explicit env > metal_tier_defaults_now().qsa_score_r256_grouped):
/// default ON on apple10-ultra-96g+ when STRATA_METAL_AUTOTUNE=1; OFF on all other tiers and under
/// STRATA_METAL_AUTOTUNE=0; explicit STRATA_METAL_QSA_SCORE_R256_GROUPED=0/1 always wins.
bool qsa_score_r256_grouped_flag_on() noexcept;

const std::string& qsa_score_r256_source();
const std::string& qsa_score_r256_mpp_source();
bool qsa_score_r256_base_ready() noexcept;
bool qsa_score_r256_mpp_ready() noexcept;
bool qsa_score_r256_ready() noexcept;
size_t qsa_score_r256_ring_bytes() noexcept;

/// Raw launchers for unit parity (bypass Apple10/env gates while enforcing all safety/capture/alignment guards).
bool qsa_kv_store_seqs_r256_raw(const float* k, const float* v, const QsaKvStoreR256Desc& seqs,
                                const long long* at, int kv_elems, void* stream, int head_dim = 0);

bool qsa_score_seqs_r256_raw(const float* idx_q, const void* const* pools,
                             const void* const* pfx_pools, const int32_t* pfx_blocks,
                             const int32_t* max_blocks_row, float* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block,
                             const long long* at, int rows, bool f16_idx, void* stream,
                             bool allow_mpp = true, bool dev_k = true, bool skip_pfx_simt = false);

bool qsa_score_seqs_r256_grouped_raw(const float* idx_q, const void* const* pools,
                                     const void* const* pfx_pools, const int32_t* pfx_blocks,
                                     const int32_t* max_blocks_row, float* score, int score_stride,
                                     int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                     const long long* at, int rows, bool f16_idx, void* stream,
                                     bool allow_mpp = true, bool dev_k = true, bool skip_pfx_simt = false);

bool qsa_topk_seqs_r256_raw(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                            int32_t* sel_count, int top_blocks, int idx_block,
                            const long long* at, int rows, void* stream);

bool qsa_idx_store_pool_seqs_r256_raw(const float* idx_kraw, const float* w_k_norm,
                                      float* const* raw_rings, void* const* pools,
                                      const int32_t* pfx_blocks, bool pool_f16,
                                      const long long* at, int idx_dim, int idx_block,
                                      int n_rot, float theta_scale, int sections,
                                      int rows, float eps, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
