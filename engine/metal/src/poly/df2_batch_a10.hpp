// metal/src/poly/df2_batch_a10.hpp - Apple10 Metal 4 batched DFlash2 shared-KV MPP attention
// (up to 64 reqs), adaptive 1-pass / 4-chunk MPP attention (STRATA_METAL_DF2_ATTN_1PASS,
// default ON on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE, OFF elsewhere),
// 2-segment CoW shared-prefix DF2 KV ring (STRATA_METAL_DF2_RING_COW,
// default ON on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE, OFF elsewhere),
// zero-atomic M=17..32 Q8_0 GEMM (STRATA_METAL_DF2_BATCH_A10_MPP),
// and Large-M (>=64) cached INT8 MPP GEMM (STRATA_METAL_DF2_LARGE_M).
#pragma once

#include "strata/gpu/metal.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Binary-compatible argument layout matching Df2AttnBatchArgs in dflash2.metal / dflash2_poly.cpp.
struct Df2BatchAttnMppArgs {
    const void* q = nullptr;
    const void* kblk = nullptr;
    const void* vblk = nullptr;
    const void* meta = nullptr;
    void* part = nullptr;
    const void* spec_k = nullptr;
    const void* spec_v = nullptr;
    const void* kring[64]{};
    const void* vring[64]{};
    const void* tag[64]{};
    int32_t ring_slots = 0;
    int32_t window = 0;
    int32_t n_heads = 0;
    int32_t n_kv = 0;
    int32_t q_tiles = 0;
    int32_t n_blk = 0;
    int32_t is_causal = 0;
    int32_t n_spec = 0;
    int32_t n_reqs = 0;
    int32_t meta_stride = 0;
    int32_t s_off = 0;
    int32_t ep_off = 0;
};
static_assert(sizeof(Df2BatchAttnMppArgs) == 1640, "Df2BatchAttnMppArgs must match 1640-byte Df2AttnBatchArgs ABI");

/// Test override for STRATA_METAL_DF2_BATCH_A10_MPP: -1 = env (default OFF), 0 = force off, 1 = force on.
void metal_df2_batch_a10_mpp_set_override(int mode) noexcept;

/// True when opt-in Apple10 Metal 4 batched DFlash2 MPP attention is enabled and its pipeline compiled.
bool metal_df2_batch_a10_mpp_enabled() noexcept;

/// Test/ablation override for zero-atomic M=17..32 sk=1 Q8_0 GEMM (total_rows >= 2048):
/// -1 = follow metal_df2_batch_a10_mpp_enabled(), 0 = force off, 1 = force on (still requires Apple10 + Metal 4).
void metal_df2_batch_m32_nosk_set_override(int mode) noexcept;

/// True when zero-atomic M=17..32 sk=1 Q8_0 GEMM is enabled on Apple10 Metal 4.
bool metal_df2_batch_m32_nosk_enabled() noexcept;

/// True when the dedicated Metal 4 library "poly_dflash2_batch_attn_mpp" compiled on Apple10 Metal 4.
bool metal_df2_batch_attn_mpp_ready() noexcept;

/// Attempt to dispatch df2_attn_part_batch_f16_mpp (32-Q shared-KV MPP attention for n_reqs <= 64, n_blk in {8, 16}, gqa % 4 == 0).
/// Returns false cleanly (without dispatching) when disabled or any shape/pointer guard fails.
bool metal_df2_batch_attn_mpp_try(const Df2BatchAttnMppArgs& args, void* stream, gpu::metal::Resources res);

// ---- Adaptive 1-Pass / 4-Chunk Attention (STRATA_METAL_DF2_ATTN_1PASS)
//      and 2-Segment Shared-Prefix CoW DF2 KV Ring (STRATA_METAL_DF2_RING_COW) ----

/// Argument block for adaptive N-chunk / 1-pass direct-out + optional 2-segment CoW batched MPP attention.
/// Fits within Metal's 4096-byte setBytes / ICB argument limit.
struct Df2BatchAttnAdaptArgs {
    const void* q = nullptr;
    const void* kblk = nullptr;
    const void* vblk = nullptr;
    const void* meta = nullptr;
    void* part = nullptr;          ///< unused (may be nullptr) when effective n_chunks == 1
    const void* spec_k = nullptr;
    const void* spec_v = nullptr;
    void* ao_out = nullptr;        ///< optional FP32 output [n_reqs * n_blk, n_heads * 128]
    void* xq_out = nullptr;        ///< optional Q8_0 output [n_reqs * n_blk, n_heads * 128]
    void* xd_out = nullptr;        ///< optional Q8_0 scales [n_reqs * n_blk, n_heads * 4]
    void* xh_out = nullptr;        ///< optional FP16 output [n_reqs * n_blk, n_heads * 128]
    const void* kring[64]{};       ///< per-req private K ring (may be nullptr when pure CoW with no suffix yet)
    const void* vring[64]{};       ///< per-req private V ring (may be nullptr when pure CoW with no suffix yet)
    const void* tag[64]{};         ///< per-req private ring tags (may be nullptr)
    const void* pfx_kring[64]{};   ///< per-req immutable shared-prefix K ring (UseCow only, may be nullptr)
    const void* pfx_vring[64]{};   ///< per-req immutable shared-prefix V ring (UseCow only, may be nullptr)
    const void* pfx_tag[64]{};     ///< per-req immutable shared-prefix ring tags (UseCow only, may be nullptr)
    int32_t pfx_s[64]{};           ///< per-req prefix split position fallback when pfx_s_off < 0
    int32_t pfx_epoch[64]{};       ///< per-req immutable prefix tag epoch
    int32_t ring_slots = 0;
    int32_t window = 0;
    int32_t n_heads = 0;
    int32_t n_kv = 0;
    int32_t q_tiles = 0;
    int32_t n_blk = 0;
    int32_t is_causal = 0;
    int32_t n_spec = 0;
    int32_t n_reqs = 0;
    int32_t meta_stride = 0;
    int32_t s_off = 0;
    int32_t ep_off = 0;
    int32_t pfx_s_off = -1;        ///< >= 0: read dynamic pfx_s from meta[req * meta_stride + pfx_s_off]
    int32_t n_chunks = 0;          ///< 0 = auto by n_reqs (1 for >=32, 4 for 12..31, 33 for <12), or explicit 1..33
};
static_assert(sizeof(Df2BatchAttnAdaptArgs) == 3728, "Df2BatchAttnAdaptArgs size mismatch");
static_assert(sizeof(Df2BatchAttnAdaptArgs) <= 4096, "Df2BatchAttnAdaptArgs must fit Metal 4 KiB setBytes/ICB limit");

/// Test override for STRATA_METAL_DF2_ATTN_1PASS: -1 = env/tier default, 0 = force off, 1 = force on.
void metal_df2_attn_1pass_set_override(int mode) noexcept;

/// True when adaptive 1-pass / 4-chunk DF2 batch attention is enabled on Apple10 Metal 4
/// (default ON on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE; OFF on all other tiers; explicit =0/1 wins).
bool metal_df2_attn_1pass_enabled() noexcept;

/// Test override for STRATA_METAL_DF2_RING_COW: -1 = env/tier default, 0 = force off, 1 = force on.
void metal_df2_ring_cow_set_override(int mode) noexcept;

/// True when 2-segment Shared-Prefix CoW DF2 KV ring is enabled on Apple10 Metal 4
/// (default ON on apple10-64g+ Muse and apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE; OFF on all other tiers; explicit =0/1 wins).
bool metal_df2_ring_cow_enabled() noexcept;

/// Parsed STRATA_METAL_MUSE_BATCH_DF2 specification:
///   unset/empty          -> {enabled=-1, max_c=0, max_r=0} (tier default, default max_c=8, max_r=64)
///   "0"/"off"/"false"/"no" -> {enabled=0, max_c=0, max_r=0}
///   "1"/"on"/"true"/"yes"  -> {enabled=1, max_c=0, max_r=0} (default max_c=8, max_r=64)
///   "<C>" (C >= 2)         -> {enabled=1, max_c=clamp(C, 1, 65), max_r=0}
///   "<C>:<R>" (C>=1, R>=1) -> {enabled=1, max_c=clamp(C, 1, 65), max_r=clamp(R, 16, 64)}
///   invalid                -> {enabled=0, max_c=0, max_r=0} (fail closed)
struct MuseBatchDf2EnvSpec {
    int enabled = -1;
    int max_c = 0;
    int max_r = 0;
};

/// Resolved Metal Muse batched DFlash-2 concurrency / verify-row caps.
struct MuseBatchDf2Caps {
    int max_c = 8;
    int max_r = 64;
};

/// Pure parser for STRATA_METAL_MUSE_BATCH_DF2 supporting bool words, `<C>`, and `<C>:<R>`.
MuseBatchDf2EnvSpec parse_metal_muse_batch_df2_env(const char* raw) noexcept;

/// Pure cap resolver for Metal Muse batched DFlash-2 (zero env reads / zero GPU calls):
///   - `override_mode == 0` -> {0, 0} (test-forced OFF)
///   - explicit env `STRATA_METAL_MUSE_BATCH_DF2`:
///       * `spec.enabled == 0` (falsy/invalid, when override_mode < 0) -> {0, 0}
///       * `spec.enabled > 0` (explicit `"1"`, `"16"`, `"16:32"`, `"16:48"`, etc.):
///           max_c = spec.max_c > 0 ? clamp(spec.max_c, 1, 65) : 8
///           max_r = spec.max_r > 0 ? clamp(spec.max_r, 16, 64) : 64
///         (preserves legacy `"1"` -> 8/64 and `"16"` -> 16/64 contracts & gives explicit rollback to 8:64)
///   - unset env (`spec.enabled < 0`):
///       * if `!force_m3 && (tier_batch_df2 || override_mode > 0)`:
///           max_c = tier_max_c > 0 ? clamp(tier_max_c, 1, 65) : 8
///           max_r = tier_max_r > 0 ? clamp(tier_max_r, 16, 64) : 64
///       * else: {8, 64}
MuseBatchDf2Caps resolve_metal_muse_batch_df2_caps(int override_mode,
                                                   const MuseBatchDf2EnvSpec& spec,
                                                   bool tier_batch_df2,
                                                   int tier_max_c,
                                                   int tier_max_r,
                                                   bool force_m3) noexcept;

/// True when Metal Muse batched DFlash-2 is enabled (override > STRATA_METAL_MUSE_BATCH_DF2 > tier default).
bool metal_muse_batch_df2_enabled() noexcept;

/// Resolved max_c for Metal Muse batched DFlash-2 (override > explicit env > tier default).
int metal_muse_batch_df2_resolved_max_c() noexcept;

/// Resolved max_r for Metal Muse batched DFlash-2 (override > explicit env > tier default).
int metal_muse_batch_df2_resolved_max_r() noexcept;

/// Explicit max_c from STRATA_METAL_MUSE_BATCH_DF2 (`<C>` / `<C>:<R>`), or 0 when unset/default.
int metal_muse_batch_df2_env_max_c() noexcept;

/// Explicit max_r from STRATA_METAL_MUSE_BATCH_DF2 (`<C>:<R>`), or 0 when unset/default.
int metal_muse_batch_df2_env_max_r() noexcept;

/// Test override for STRATA_METAL_MUSE_BATCH_DF2: -1 = env/tier default, 0 = force off, 1 = force on.
void set_metal_muse_batch_df2_for_test(int mode) noexcept;

/// Test override for df2_b16_adapt: -1 = tier default, 0 = force off, 1 = force on.
void metal_df2_b16_adapt_set_override(int mode) noexcept;

/// True when block_size=16 adaptive 1-pass / N-chunk DF2 batch attention is enabled on Apple10 Metal 4
/// (reads metal_tier_defaults_now().df2_b16_adapt + C++ override).
bool metal_df2_b16_adapt_enabled() noexcept;

/// Test override for df2_batch_b_eff: -1 = tier default, 0 = force off, 1 = force on.
void metal_df2_batch_b_eff_set_override(int mode) noexcept;

/// True when lossless adaptive batch block truncation (B_eff = clamp(nd + 1, 4, 16) for block_size=16)
/// is enabled on Apple10 Metal 4 (requires metal_df2_b16_adapt_enabled(); reads metal_tier_defaults_now().df2_batch_b_eff).
bool metal_df2_batch_b_eff_enabled() noexcept;

/// True when the dedicated Metal 4 library "poly_dflash2_batch_attn_adapt_mpp" compiled on Apple10 Metal 4.
bool metal_df2_batch_attn_adapt_ready() noexcept;

/// Adaptive chunk count selector: n_reqs >= 32 -> 1 (direct out), n_reqs in [12, 31] -> 4, n_reqs < 12 -> 33.
int metal_df2_attn_adapt_chunks(int n_reqs) noexcept;

/// Block-size-aware adaptive chunk count selector: when `!b16_family && n_blk <= 8`, delegates
/// byte-identically to metal_df2_attn_adapt_chunks(n_reqs); otherwise picks 1-pass or {2, 4, 8}-chunk
/// occupancy-scaled split by GPU core count smoothly across n_blk in [2, 16].
int metal_df2_attn_adapt_chunks_for_blk(int n_reqs, int n_kv, int n_blk, bool b16_family = false) noexcept;

/// Attempt to run adaptive 1-pass / N-chunk (and optional 2-segment CoW) batched MPP attention
/// plus its matching N-chunk merge when effective n_chunks > 1. When effective n_chunks == 1,
/// writes normalized outputs directly to ao_out/xh_out/xq_out+xd_out with 0 part traffic and 0 merge dispatch.
/// Returns false cleanly (without dispatching) when disabled or any shape/pointer guard fails.
bool metal_df2_batch_attn_adapt_try(const Df2BatchAttnAdaptArgs& args, size_t meta_bytes,
                                    bool use_cow, void* stream);

/// Race-free 2-segment CoW ring materialization for one layer: preserves valid private entries
/// (pos >= pfx_s with priv_epoch) and copies valid prefix entries (pos < pfx_s with pfx_epoch)
/// re-stamped with priv_epoch. Pass write_tag=true ONLY on the final layer.
bool metal_df2_cow_materialize_f16(const void* pfx_kring, const void* pfx_vring, const void* pfx_tag,
                                   void* priv_kring, void* priv_vring, void* priv_tag,
                                   int ring_slots, int n_kv, int pfx_s,
                                   int pfx_epoch, int priv_epoch, bool write_tag, void* stream);

// ---- Opt-in Large-M (ncols >= 64) cached per-row INT8 MPP DF2 GEMM (STRATA_METAL_DF2_LARGE_M, default OFF) ----

/// Test override for STRATA_METAL_DF2_LARGE_M: -1 = env (default OFF), 0 = force off, 1 = force on.
void metal_df2_large_m_set_override(int mode) noexcept;

/// True when opt-in Large-M INT8 MPP DF2 GEMM is enabled on Apple10 Metal 4 with >= 96 GiB host RAM.
bool metal_df2_large_m_enabled() noexcept;

/// True when the dedicated Metal 4 library "poly_dflash2_large_m_a10" compiled on Apple10 Metal 4 (>= 96 GiB RAM).
bool metal_df2_large_m_ready() noexcept;

/// Test/bench tile override for Large-M DF2 INT8 GEMM:
/// 0 = auto, 1 = 64x32_4, 2 = 64x64_4, 3 = 128x64_4,
/// 4 = ksg4_32_32 (In-TG Split-K, requires SK enabled), 5 = ksg2_64_32 (In-TG Split-K, requires SK enabled).
void metal_df2_large_m_tile_set_override(int tile_id) noexcept;

/// Test override for STRATA_METAL_DF2_LARGE_M_SK: -1 = env (default OFF), 0 = force off, 1 = force on.
void metal_df2_large_m_sk_set_override(int mode) noexcept;

/// True when the two In-TG Split-K pipelines in "poly_dflash2_large_m_a10" compiled on Apple10 Metal 4 (>= 96 GiB).
bool metal_df2_large_m_sk_ready() noexcept;

/// True when opt-in In-TG Split-K Large-M INT8 MPP DF2 GEMM is enabled (requires metal_df2_large_m_enabled()
/// and successful compilation of the two Split-K Metal 4 pipelines).
bool metal_df2_large_m_sk_enabled() noexcept;

/// Convert one split-planar Q8_0 DF2 weight matrix [n_out, n_in] -> per-row INT8 [n_out, n_in] + FP32 scale [n_out].
bool metal_df2_q8_to_i8_row(const void* w_q, const void* w_d, void* w_i8_out, float* w_s_out,
                            int n_out, int n_in, void* stream);

/// Quantize FP16 activations [ncols, n_in] -> per-row INT8 [ncols, n_in] + FP32 scale [ncols].
bool metal_df2_large_m_half_to_i8(const void* x_h, void* x_i8_out, float* x_s_out,
                                  int ncols, int n_in, void* stream);

/// Dispatch Large-M INT8 MPP GEMM (quantizes x_h -> x_i8/x_s then runs single INT8 MPP GEMM for n_mats in [1,3];
/// ncols >= 64; caller supplies reusable device scratch x_i8 [>= ncols * n_in bytes] and x_s [>= ncols floats]).
/// Precondition: emits two dependent dispatches (half_to_i8 -> gemm_i8) and MUST NOT be called inside
/// gpu::metal::ParallelScope (which disables inter-dispatch barriers).
bool metal_df2_large_m_gemm_i8(const void* const* w_i8, const void* const* w_s,
                               const void* x_h, void* x_i8_scratch, float* x_s_scratch,
                               float* const* ys, const int* n_outs, int n_mats,
                               int n_in, int ncols, void* stream);

namespace metal_detail {

/// Flag helper for STRATA_METAL_DF2_ATTN_1PASS (override > explicit env > metal_tier_defaults_now().df2_attn_1pass):
/// default ON on apple10-ultra-96g+ when STRATA_METAL_AUTOTUNE=1; OFF on all other tiers and under
/// STRATA_METAL_AUTOTUNE=0; explicit STRATA_METAL_DF2_ATTN_1PASS=0/1 always wins.
bool df2_attn_1pass_flag_on() noexcept;

/// Flag helper for STRATA_METAL_DF2_RING_COW (override > explicit env > metal_tier_defaults_now().df2_ring_cow):
/// default ON on apple10-64g+ Muse and apple10-ultra-96g+ when STRATA_METAL_AUTOTUNE=1; OFF on all other tiers and under
/// STRATA_METAL_AUTOTUNE=0; explicit STRATA_METAL_DF2_RING_COW=0/1 always wins.
bool df2_ring_cow_flag_on() noexcept;

/// Flag helper for df2_b16_adapt (C++ override > metal_tier_defaults_now().df2_b16_adapt).
bool df2_b16_adapt_flag_on() noexcept;

/// Flag helper for df2_batch_b_eff (C++ override > metal_tier_defaults_now().df2_batch_b_eff).
bool df2_batch_b_eff_flag_on() noexcept;

/// Flag helper for STRATA_METAL_DF2_LARGE_M_SK (override > explicit env > metal_tier_defaults_now().df2_large_m_sk):
/// default ON on apple10-ultra-96g+ when STRATA_METAL_AUTOTUNE=1; OFF on all other tiers and under
/// STRATA_METAL_AUTOTUNE=0; explicit STRATA_METAL_DF2_LARGE_M_SK=0/1 always wins.
bool df2_large_m_sk_flag_on() noexcept;

}  // namespace metal_detail

}  // namespace strata::poly
