// metal/src/poly/solo_tree16_presubmit.hpp - Pure public Metal 4 cross-queue pre-submit
// kernels for solo Tree16 decode (Greedy T<=0 and Residual Leviathan T>0; zero spin shaders,
// zero new STRATA_* switches).
#pragma once

#include "gpu_topk.hpp"
#include "qwen4_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Central hardware-tier gate for solo Tree16 cross-queue pre-submit:
/// returns test override if set (>= 0), else
/// is_apple10_ultra_96g_tier(hw_topo()) && metal_autotune_enabled() &&
/// !metal_force_m3_enabled() && gpu::metal::mtl4_active().
bool metal_solo_tree16_presubmit_enabled() noexcept;

/// Test-only override: -1 = follow tier/runtime policy, 0 = force off, 1 = force on.
void metal_solo_tree16_presubmit_set_override_for_test(int v) noexcept;

/// Pre-compile and validate all solo Tree16 pre-submit Metal pipelines outside graph capture.
bool solo_tree16_presubmit_ready(bool state_bf16) noexcept;

/// 16-byte device-resident commit plan written by `poly_a10_solo_tree16_verify_and_stage`
/// and read directly by all 5 device-indirect solo commit kernels.
/// On fallback (`kept_n == 0`), all 5 commit kernels early-return with zero memory mutations.
struct alignas(16) SoloTree16CommitPlan {
    int32_t kept_n = 0;    ///< 1..16 on certified hit; 0 on fallback (no-op)
    uint32_t flags = 0;    ///< bit 0 = certified, bit 1 = need_compact (any cpath_idx[i] != i)
    uint32_t path_lo = 0;  ///< packed 4-bit indices idx[0..7]
    uint32_t path_hi = 0;  ///< packed 4-bit indices idx[8..15]
};
static_assert(sizeof(SoloTree16CommitPlan) == 16);
static_assert(offsetof(SoloTree16CommitPlan, kept_n) == 0);
static_assert(offsetof(SoloTree16CommitPlan, flags) == 4);
static_assert(offsetof(SoloTree16CommitPlan, path_lo) == 8);
static_assert(offsetof(SoloTree16CommitPlan, path_hi) == 12);

/// Full GPU verify output written by `poly_a10_solo_tree16_verify_and_stage`.
/// `plan` sits at offset 0 so `&out->plan` is a valid `const SoloTree16CommitPlan*`.
struct alignas(16) SoloTree16GpuVerOut {
    SoloTree16CommitPlan plan{};   ///< offset 0 (16 B)
    int32_t next_token = 0;        ///< offset 16
    int32_t right = 0;             ///< offset 20
    int32_t rng_draws = 0;         ///< offset 24: exact count of generate_canonical<double, 53> draws consumed
    int32_t fallback_reason = 0;   ///< offset 28: 0=certified, 1=topk, 2=minp/topp, 3=acc, 4=res, 5=degen, 6=stop, 7=budget, 8=invalid
    int8_t cpath_idx[16] = {};     ///< offset 32 (16 B)
    int32_t acc_toks[16] = {};     ///< offset 48 (64 B)
};
static_assert(sizeof(SoloTree16GpuVerOut) == 112);
static_assert(offsetof(SoloTree16GpuVerOut, plan) == 0);
static_assert(offsetof(SoloTree16GpuVerOut, next_token) == 16);
static_assert(offsetof(SoloTree16GpuVerOut, right) == 20);
static_assert(offsetof(SoloTree16GpuVerOut, rng_draws) == 24);
static_assert(offsetof(SoloTree16GpuVerOut, fallback_reason) == 28);
static_assert(offsetof(SoloTree16GpuVerOut, cpath_idx) == 32);
static_assert(offsetof(SoloTree16GpuVerOut, acc_toks) == 48);

/// Device UMA request payload populated by host before launching Verify + pre-submit.
struct alignas(16) SoloTree16VerifyReq {
    int64_t pos0 = 0;              ///< offset 0
    int32_t t = 0;                 ///< offset 8: tree node count (2..16)
    int32_t mode = 0;              ///< offset 12: 0=Greedy (d_picks), 1=Residual Leviathan (d_topk)
    int32_t n_vocab = 0;           ///< offset 16
    int32_t top_k = 0;             ///< offset 20 (1..64 for mode=1)
    float temperature = 0.0f;      ///< offset 24
    float top_p = 1.0f;            ///< offset 28
    float min_p = 0.0f;            ///< offset 32
    int32_t max_emit = 0;          ///< offset 36: max kept_n allowed (remaining token budget)
    int32_t epoch = 0;             ///< offset 40: DFlash2 KV ring epoch
    int32_t mask_tok = 0;          ///< offset 44: DFlash2 mask token id
    int32_t meta_half = 0;         ///< offset 48: 8 or 16
    int32_t meta_blk_off = 0;      ///< offset 52
    int32_t meta_anc_off = 0;      ///< offset 56
    int32_t meta_tok_off = 0;      ///< offset 60
    int32_t meta_total_ints = 0;   ///< offset 64
    int32_t n_stops = 0;           ///< offset 68 (0..32)
    int32_t stop_toks[32] = {};    ///< offset 72 (128 B)
    int32_t win_tok[16] = {};      ///< offset 200 (64 B)
    int8_t parent[16] = {};        ///< offset 264 (16 B)
    int32_t q_n[16] = {};          ///< offset 280 (64 B)
    int32_t q_ids[16][16] = {};    ///< offset 344 (1024 B)
    float q_p[16][16] = {};        ///< offset 1368 (1024 B)
    float u_hi[32] = {};           ///< offset 2392 (128 B)
    float u_lo[32] = {};           ///< offset 2520 (128 B)
    int32_t _pad[2] = {};          ///< offset 2648 (8 B)
};
static_assert(sizeof(SoloTree16VerifyReq) == 2656);
static_assert(offsetof(SoloTree16VerifyReq, pos0) == 0);
static_assert(offsetof(SoloTree16VerifyReq, t) == 8);
static_assert(offsetof(SoloTree16VerifyReq, mode) == 12);
static_assert(offsetof(SoloTree16VerifyReq, n_vocab) == 16);
static_assert(offsetof(SoloTree16VerifyReq, top_k) == 20);
static_assert(offsetof(SoloTree16VerifyReq, temperature) == 24);
static_assert(offsetof(SoloTree16VerifyReq, top_p) == 28);
static_assert(offsetof(SoloTree16VerifyReq, min_p) == 32);
static_assert(offsetof(SoloTree16VerifyReq, max_emit) == 36);
static_assert(offsetof(SoloTree16VerifyReq, epoch) == 40);
static_assert(offsetof(SoloTree16VerifyReq, mask_tok) == 44);
static_assert(offsetof(SoloTree16VerifyReq, meta_half) == 48);
static_assert(offsetof(SoloTree16VerifyReq, meta_blk_off) == 52);
static_assert(offsetof(SoloTree16VerifyReq, meta_anc_off) == 56);
static_assert(offsetof(SoloTree16VerifyReq, meta_tok_off) == 60);
static_assert(offsetof(SoloTree16VerifyReq, meta_total_ints) == 64);
static_assert(offsetof(SoloTree16VerifyReq, n_stops) == 68);
static_assert(offsetof(SoloTree16VerifyReq, stop_toks) == 72);
static_assert(offsetof(SoloTree16VerifyReq, win_tok) == 200);
static_assert(offsetof(SoloTree16VerifyReq, parent) == 264);
static_assert(offsetof(SoloTree16VerifyReq, q_n) == 280);
static_assert(offsetof(SoloTree16VerifyReq, q_ids) == 344);
static_assert(offsetof(SoloTree16VerifyReq, q_p) == 1368);
static_assert(offsetof(SoloTree16VerifyReq, u_hi) == 2392);
static_assert(offsetof(SoloTree16VerifyReq, u_lo) == 2520);

/// Kernel 1: GPU-side Tree16 verification + DFlash2 `d_meta` staging (`fast_math=false`).
void poly_a10_solo_tree16_verify_and_stage(const SoloTree16VerifyReq* d_req, const Likeliest* d_picks,
                                           const TopKRow* d_topk, SoloTree16GpuVerOut* d_out, int32_t* d_meta,
                                           int meta_total_ints, int t, void* stream);

/// Kernel 2: Device-indirect row compaction on `buf` (`df2_->landing()`), no-op if `plan->kept_n <= 1` or identity.
void poly_a10_solo_t16_compact_rows_f32(float* buf, size_t row_floats, const SoloTree16CommitPlan* d_plan,
                                        void* stream);

/// Kernel 3: Device-indirect GDN state + conv-past commit across all layers, no-op if `plan->kept_n <= 0`.
void poly_a10_solo_t16_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers, int s_dim, int v_heads,
                                             int k_heads, const SoloTree16CommitPlan* d_plan, void* stream,
                                             bool state_bf16 = false);

/// Kernel 4: Device-indirect PLE conv history commit, no-op if `plan->kept_n <= 0`.
void poly_a10_solo_t16_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                                       const SoloTree16CommitPlan* d_plan, void* stream);

/// Kernel 5: Device-indirect KV cache compaction across all layers, no-op if `plan->kept_n <= 1` or identity.
void poly_a10_solo_t16_kv_compact_all_layers(const Q4KvCompactLayer* d_layers, int n_layers, int kv_mode,
                                             int n_kv, int head_dim, size_t q8_rs, int64_t pos0,
                                             const SoloTree16CommitPlan* d_plan, void* stream,
                                             int64_t pfx_len = 0);

/// Kernel 6: Device-indirect QSA indexer ring + block pool commit, no-op if `plan->kept_n <= 0`.
void poly_a10_solo_t16_idx_commit(const float* ro_kraw_src, const float* w_k_norm, float* idx_raw_ring,
                                  void* idx_pool, bool pool_f16, int idx_dim, int idx_block, int n_rot,
                                  float theta_scale, float eps, int64_t pos0, int64_t turn0,
                                  const SoloTree16CommitPlan* d_plan, void* stream, int32_t pfx_blocks = 0);

}  // namespace strata::poly
