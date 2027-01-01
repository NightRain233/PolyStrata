// metal/src/poly/batch_tree16_a10.hpp - Metal multi-sequence PolyTreeSpec16 verify kernels
// (1-dispatch fused GDN -> FP16 out_xh, generic fallback GDN, PLE, and 4 QSA kernels).
#pragma once

#include "qwen4_kernels.hpp"

#include <cstdint>

namespace strata::poly {

struct PolyTreeSpec16;

/// Single centralized Metal resolver for STRATA_POLY_BATCH_MINI_TREE (0 = off, 1 = B<=8 mini-tree,
/// 2 = residual PolyTreeSpec16 Tree-Leviathan). Respects STRATA_METAL_AUTOTUNE=0 rollback.
int metal_batch_mini_tree_mode() noexcept;

/// Single centralized Metal resolver for greedy (T == 0) B<=8 batch mini-tree enablement:
/// true when mode == 1 OR when tier default promoted mode to 2 (not explicit =2) while tier
/// mini-tree is also enabled (preserving greedy mini-tree on default Ultra).
bool metal_batch_mini_tree_greedy_enabled() noexcept;

/// Test override for STRATA_POLY_BATCH_MINI_TREE: -1 = env/tier default, >= 0 = force mode.
void metal_batch_mini_tree_set_override(int mode) noexcept;

/// Single centralized Metal resolver for STRATA_POLY_BATCH_MINI_TREE_M (mode == 2 per-slot budget;
/// 0 = auto clamp(16 / n_act, 4, 8)). Respects STRATA_METAL_FORCE_M3=1 and STRATA_METAL_AUTOTUNE=0.
int metal_batch_tree16_m() noexcept;

/// Test override for STRATA_POLY_BATCH_MINI_TREE_M (mode == 2): -1 = env/tier default, >= 0 = force value.
void metal_batch_tree16_m_set_override(int m) noexcept;

/// Single centralized Metal resolver for residual Tree16 max concurrent sequences `n_act`:
/// explicit STRATA_POLY_BATCH_MINI_TREE=2 returns 6 (preserving legacy opt-in); otherwise
/// !STRATA_METAL_FORCE_M3 follows `metal_tier_defaults_now().batch_tree16_max_n_act` (4 on Ultra, 6 elsewhere).
int metal_batch_tree16_max_n_act() noexcept;

/// Single centralized Metal resolver for residual Tree16 fixed-R cross-lane max nodes/slot:
/// disabled (0) when STRATA_POLY_BATCH_MINI_TREE_M is explicitly set or STRATA_METAL_FORCE_M3 is on;
/// otherwise follows `metal_tier_defaults_now().batch_tree16_xlane_max_m` (5 on Ultra, 0 elsewhere).
int metal_batch_tree16_xlane_max_m() noexcept;

/// Apple10 Ultra Metal 4 zero-rebuild indirect segment metadata policy for multi-sequence Tree16
/// step_windows(). Strict whitelist: apple10-ultra-96g+ && autotune && !force_m3 && mtl4_active().
/// +0 new STRATA_* switches; atomic rollback via STRATA_METAL_AUTOTUNE=0, STRATA_METAL_FORCE_M3=1,
/// or STRATA_METAL_MTL4=0.
bool metal_tree16_indirect_step_enabled() noexcept;

/// Test-only runtime override for metal_tree16_indirect_step_enabled():
/// -1 = default policy, 0 = force OFF, 1 = force ON.
void metal_tree16_indirect_step_set_override_for_test(int v) noexcept;

/// Tree16-aware multi-sequence read-only GDN verify descriptor (srows <= 16, total_rows <= 64, n_seqs <= 64).
struct Q4GdnRoSeqsTree16 {
    Q4GdnRoSeqs base{};
    const PolyTreeSpec16* d_trees = nullptr;
    int tree_idx[Q4GdnRoSeqs::kMaxSeqs]{};
};

/// Tree16-aware multi-sequence read-only PLE verify descriptor (srows <= 16, total_rows <= 64, n_seqs <= 64).
struct Q4PleRoSeqsTree16 {
    Q4PleRoSeqs base{};
    const PolyTreeSpec16* d_trees = nullptr;
    int tree_idx[Q4PleRoSeqs::kMaxSeqs]{};
};

/// Tree16-aware multi-sequence QSA descriptor (srows <= 16, total_rows <= 64, n_seqs <= 64).
/// Field names match Q4TreeSeqsDesc so build_qsa_tree_shared_pfx_desc() works directly.
struct Q4Tree16SeqsDesc {
    static constexpr int kMaxSeqs = 64;
    int n_seqs = 0;
    int first[kMaxSeqs]{};
    int rows[kMaxSeqs]{};
    int tree_idx[kMaxSeqs]{};
    const long long* at = nullptr;
    const PolyTreeSpec16* d_trees = nullptr;
    const MetalStepTree16SegMeta* d_segs = nullptr;
};

/// Pre-allocate process-lifetime scratch (head_done + out_xh) for 1-dispatch fused RO GDN Tree16
/// outside Metal graph capture so whole-step ICB graphs capture the 1-dispatch path on step 1.
void warm_batch_tree16_scratch(size_t max_xh_bytes, void* stream) noexcept;

/// Pre-compile the 2-stage Adjoint RO GDN Tree16 pipelines (Stage 1 TGSM + Stage 2 P=1/P=8/P=16)
/// and ensure head_done scratch outside Metal graph capture when seqs adjoint is enabled.
void warm_batch_tree16_adjoint_pipelines(bool state_bf16 = false) noexcept;

/// Warm (when not capturing) and verify process-lifetime scratch (`out_xh >= max_xh_bytes`,
/// `head_done`) plus 2-stage adjoint & 1-dispatch fused GDN pipelines before graph capture.
/// Returns true iff all scratch buffers and pipelines are ready so capture-time dispatch cannot decline.
bool batch_tree16_indirect_ready(size_t max_xh_bytes, bool state_bf16, void* stream) noexcept;

/// 2-stage Adjoint multi-seq RO GDN Tree16 -> direct 16B-aligned FP16 out_xh for B.wo.
/// Supports arbitrary PolyTreeSpec16 topologies (max_branch_slot <= 7, srows in [1..16],
/// total_rows in [1..64], n_seqs in [1..64], s_dim == 128) and FP32/BF16 state.
/// When p_tiles == 0 (auto), selects zero-seq_cst P=1 on apple10-ultra-96g+ (autotune=1) for
/// segs.n * v_heads >= 256 and P=8/16 otherwise.
/// Returns device half* out_xh on success, or nullptr to fall back cleanly.
void* metal_batch_tree16_gdn_adjoint_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                             const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                             float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                             const float* o_norm, float* gated_io,
                                             const PolyTreeSpec16* d_trees, const int* tree_idx,
                                             int s_dim, int v_heads, int k_heads, int total_rows,
                                             float eps, void* stream, bool state_bf16 = false, int p_tiles = 0,
                                             const MetalStepTree16SegMeta* d_segs = nullptr);

/// 1-dispatch fused multi-seq RO GDN Tree16 -> direct 16B-aligned FP16 out_xh for B.wo.
/// Precondition: every sequence's tree has max_branch_slot <= 2, s_dim == 128, srows in [1..16],
/// total_rows in [1..64]. Returns device half* out_xh on success, or nullptr to fall back cleanly
/// to q4_gdn_decode_fused_ro_seqs_tree16().
void* metal_batch_tree16_gdn_fused_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                           const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                           float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                           const float* o_norm, float* gated_io,
                                           const PolyTreeSpec16* d_trees, const int* tree_idx,
                                           int s_dim, int v_heads, int k_heads, int total_rows,
                                           float eps, void* stream, bool state_bf16 = false, int p_tiles = 0);

/// Generic fallback multi-seq RO GDN Tree16 (supports max_branch_slot <= 7, optional Q8_1 out_xq,
/// srows in [1..16], total_rows in [1..64]).
void q4_gdn_decode_fused_ro_seqs_tree16(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                        const Q4GdnRoSeqsTree16& segs, float* ro_raw_qkv, float* ro_qkv,
                                        float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                        const float* o_norm, float* out, void* out_xq,
                                        int s_dim, int v_heads, int k_heads, int total_rows,
                                        float eps, void* stream, bool state_bf16 = false);

/// Multi-seq RO PLE Tree16 kernel (srows in [1..16], total_rows in [1..64]).
void q4_ple_ro_seqs_tree16(const float* conv_in, const float* gated, const float* w_conv,
                           const Q4PleRoSeqsTree16& segs, float* ro_in, float* hidden,
                           int channels, int conv_k, int dil, int total_rows, void* stream,
                           const MetalStepTree16SegMeta* d_segs = nullptr);

/// Multi-seq QSA dense ancestor sel_ids / sel_count builder for Tree16 (srows <= 16, total_rows <= 64).
void q4_tree16_build_dense_sel_seqs(const Q4Tree16SeqsDesc& desc, int32_t* sel_ids, int sel_cap,
                                    int32_t* sel_count, int total_rows, void* stream);

/// Multi-seq QSA read-only indexer stash + speculative block pooling for Tree16.
void q4_tree16_idx_stash_pool_seqs(const float* idx_kraw, const float* w_k_norm, const float* const* idx_raw_rings,
                                   float* ro_kraw_dst, float* spec_pool_dst, const Q4Tree16SeqsDesc& desc,
                                   int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                                   int total_rows, float eps, void* stream);

/// Multi-seq QSA speculative block scoring overlay for Tree16.
void q4_tree16_qsa_score_spec_seqs(const float* idx_q, const float* spec_pool, float* score,
                                   const Q4Tree16SeqsDesc& desc, int score_stride, int max_blocks,
                                   int idx_heads, int idx_dim, int idx_block, int total_rows, void* stream);

/// Multi-seq QSA logical-to-physical ancestor remap on sel_ids / sel_count for Tree16.
void q4_tree16_remap_sel_ids_seqs(int32_t* sel_ids, int32_t* sel_count, const Q4Tree16SeqsDesc& desc,
                                  int sel_cap, int total_rows, void* stream);

namespace metal_detail {

/// Direct raw launcher for 1-dispatch fused RO GDN Tree16 into caller-supplied out_xh & head_done
/// (used by L1 Metal parity tests). p_tiles must be 8 or 16.
bool batch_tree16_gdn_fused_ro_seqs_raw(int p_tiles, bool state_bf16,
                                        const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                        const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                        float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                        const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                        const PolyTreeSpec16* d_trees, const int* tree_idx,
                                        int s_dim, int v_heads, int k_heads, int total_rows,
                                        float eps, void* stream);

/// Direct raw launcher for 2-stage Adjoint RO GDN Tree16 into caller-supplied out_xh & head_done
/// (used by L1 Metal parity tests). p_tiles must be 1, 8, or 16 (p_tiles == 1 ignores gated_io & head_done).
bool batch_tree16_gdn_adjoint_ro_seqs_raw(int p_tiles, bool state_bf16,
                                          const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                          const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                          float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                          const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                          const PolyTreeSpec16* d_trees, const int* tree_idx,
                                          int s_dim, int v_heads, int k_heads, int total_rows,
                                          float eps, void* stream,
                                          const MetalStepTree16SegMeta* d_segs = nullptr);

}  // namespace metal_detail

}  // namespace strata::poly
