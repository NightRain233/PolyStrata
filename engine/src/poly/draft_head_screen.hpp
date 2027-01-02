// src/poly/draft_head_screen.hpp - Universal Multi-Column m16n8k32 INT8 TC 2-Bit Shortlist + Exact Rescoring Draft Head.
//
// Packs ANY native target LM head (NVFP4, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, BF16, F16, F32) into 2-bit bit-plane codes + per-32 FP16
// scales (~151.6 MiB total for 248,320 x 2048: 121.3 MiB codes + 30.3 MiB scales).
// Scores up to 32 columns (4 groups x 8) in ONE pass over the 2-bit table using `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`
// on sm_80-sm_120 (with bit-exact DP4A fallback on sm_75 and AMD HIP), then rescores top kTopCand=128 candidates/col
// within kTopWide=12.0f EXACTLY against the native target `output.weight` buffer (zero quality loss, full 248K vocab).
//
// Exposes both multi-column top-K (`draft_head_screen_topk`, for DFlash2 & DMTP) and single-column argmax+prob
// (`draft_head_screen_top1`, ready for MTP & DMTP).
// Env/tier-gated via STRATA_POLY_DRAFT_SCREEN (rollback STRATA_POLY_DRAFT_SCREEN=0 is 100% byte-identical).
#pragma once

#include "poly_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include "cuda_tier_query.hpp"
#endif

namespace strata::poly {

struct Likeliest;

/// Maximum columns scored in one pass of `draft_head_screen_topk` (4 groups x 8 cols).
constexpr int kScreenTopCols = 32;
/// Candidates kept per 32-row tile per column during multi-column 2-bit screening.
constexpr int kScreenTopPer = 8;
/// Maximum candidates rescored exactly per column.
constexpr int kScreenTopCand = 128;
/// Logit window below column approximate max that triggers exact rescoring.
constexpr float kScreenTopWide = 12.0f;

/// Candidates kept per 32-row tile during single-column top-1 screening.
constexpr int kScreenTop1Per = 4;
/// Maximum candidates rescored exactly in single-column top-1 screening.
constexpr int kScreenTop1Cand = 64;
/// Logit window below approximate max in single-column top-1 screening.
constexpr float kScreenTop1Delta = 5.0f;

/// Returns true when `gguf_type` is supported for 2-bit packing & exact rescoring:
/// F32 (0), F16 (1), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), BF16 (30)
/// (plus IQ4_XS (23) and NVFP4 (40) on CUDA and AMD HIP).
inline bool draft_head_screen_type_supported(uint32_t gguf_type) noexcept {
    switch (gguf_type) {
    case 0u:   // F32
    case 1u:   // F16
    case 8u:   // Q8_0
    case 12u:  // Q4_K
    case 13u:  // Q5_K
    case 14u:  // Q6_K
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    case 23u:  // IQ4_XS
#endif
    case 30u:  // BF16
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    case 40u:  // NVFP4
#endif
        return true;
    default:
        return false;
    }
}

/// Supported hidden widths (`n_in` must be a multiple of 256, 256 <= n_in <= 16384 on CUDA/HIP/SYCL;
/// Metal stays on {512, 1024, 2048, 3072}).
/// On AMD HIP where `draft_head_screen_enabled()` defaults ON, keep unset-env behavior byte-identical to the legacy
/// {512, 1024, 2048, 3072} set; widths outside that set require explicit STRATA_POLY_DRAFT_SCREEN=1.
inline bool draft_head_screen_width_supported(int n_in) noexcept {
#if defined(STRATA_GPU_METAL)
    return n_in == 512 || n_in == 1024 || n_in == 2048 || n_in == 3072;
#else
    if (n_in < 256 || n_in > 16384 || (n_in % 256) != 0) return false;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (n_in != 512 && n_in != 1024 && n_in != 2048 && n_in != 3072) {
        const char* e = strata::poly::env::env_nonempty_str("STRATA_POLY_DRAFT_SCREEN");
        return e != nullptr && e[0] == '1';
    }
#endif
    return true;
#endif
}

/// Combined support check for type and width.
inline bool draft_head_screen_supported(uint32_t gguf_type, int n_in) noexcept {
    return draft_head_screen_type_supported(gguf_type) && draft_head_screen_width_supported(n_in);
}

inline std::atomic<int>& draft_head_screen_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

/// Test override for STRATA_POLY_DRAFT_SCREEN: -1 = env/tier default, 0 = force OFF, 1 = force ON.
inline void set_draft_head_screen_for_test(int mode) noexcept {
    draft_head_screen_override_slot().store(mode, std::memory_order_relaxed);
}

#if defined(STRATA_GPU_METAL)
namespace metal_detail {
bool metal_draft_screen_tier_default() noexcept;
}  // namespace metal_detail
#endif

/// Runtime env gate: on AMD HIP defaults ON (80 MiB 131K 2-bit shortlist head, rollback =0);
/// on CUDA honors explicit STRATA_POLY_DRAFT_SCREEN=0|1 (cached, aligned with engine.cpp 1/t/T/y/Y),
/// falling back to active CUDA tier defaults; on Metal honors explicit STRATA_POLY_DRAFT_SCREEN=0|1,
/// falling back to Metal tier defaults (apple10-64g+ non-Muse under autotune && !force_m3).
inline bool draft_head_screen_enabled() noexcept {
    const int ov = draft_head_screen_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env_v = []() noexcept {
        const char* e = strata::poly::env::env_nonempty_str("STRATA_POLY_DRAFT_SCREEN");
        if (!e) return -1;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
        return (e[0] == '0') ? 0 : 1;
#else
        return (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y') ? 1 : 0;
#endif
    }();
#if defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    return env_v != 0;
#elif defined(STRATA_GPU_METAL)
    if (env_v >= 0) return env_v != 0;
    return metal_detail::metal_draft_screen_tier_default();
#elif !defined(STRATA_GPU_SYCL)
    if (env_v >= 0) return env_v != 0;
    return STRATA_CUDA_TIER_BOOL("draft_screen");
#else
    return env_v == 1;
#endif
}

/// Device bytes required for the packed 2-bit codes + per-32 FP16 scales table.
inline size_t draft_head_screen_bytes(int n_in, int64_t n_rows) noexcept {
    if (n_in <= 0 || n_rows <= 0) return 0;
    const int64_t tiles = (n_rows + 31) / 32;
    const int nw4 = n_in / 64;
    return (size_t) tiles * (size_t) nw4 * 32u * (16u + 4u);
}

/// Scratch bytes required for `draft_head_screen_topk` with up to `max_cols` columns.
/// Includes ~1.1 KiB/col of 16B-aligned auxiliary scratch for the CUDA multi-CTA k=1 fast rescore path.
/// On Metal, `draft_head_screen_topk` chunks in passes of up to 16 columns and stages FP16 activations
/// (`x_h`), 64-row Top-4 candidates, shortlisted indices, and rescored logits inside `scratch`.
inline size_t draft_head_screen_topk_scratch_bytes(int64_t n_rows, int max_cols) noexcept {
    if (n_rows <= 0 || max_cols <= 0) return 0;
#if defined(STRATA_GPU_METAL)
    const size_t eff_cols = (size_t) (max_cols < 16 ? max_cols : 16);
    const int64_t n_tg64 = (n_rows + 63) / 64;
    const size_t xh_bytes = ((eff_cols * 3072u * 2u) + 15u) & ~size_t(15u);
    const size_t cand_bytes = ((eff_cols * (size_t) n_tg64 * 4u * 8u) + 15u) & ~size_t(15u);
    const size_t idx_bytes = ((eff_cols * (size_t) kScreenTopCand * 4u) + 15u) & ~size_t(15u);
    const size_t res_bytes = ((eff_cols * (size_t) kScreenTopCand * 4u) + 15u) & ~size_t(15u);
    return xh_bytes + cand_bytes + idx_bytes + res_bytes + 64u;
#else
    const int64_t tiles = (n_rows + 31) / 32;
    const size_t cand_bytes = (size_t) tiles * (size_t) kScreenTopPer * (size_t) max_cols * 8u;  // sizeof(float2) == 8
    const size_t cand_aligned = (cand_bytes + 15u) & ~size_t(15u);
    const size_t aux_bytes =
        (size_t) max_cols * (8u * 4u + 8u * 4u + (size_t) kScreenTopCand * 4u + (size_t) kScreenTopCand * 4u + 4u) +
        64u;
    return cand_aligned + aux_bytes;
#endif
}

/// Scratch bytes required for `draft_head_screen_top1`.
inline size_t draft_head_screen_top1_scratch_bytes(int64_t n_rows) noexcept {
    if (n_rows <= 0) return 0;
#if defined(STRATA_GPU_METAL)
    const int64_t n_tg64 = (n_rows + 63) / 64;
    const size_t xh_bytes = ((3072u * 2u) + 15u) & ~size_t(15u);
    const size_t cand_bytes = (((size_t) n_tg64 * 4u * 8u) + 15u) & ~size_t(15u);
    const size_t part_bytes = (((size_t) n_tg64 * 8u) + 15u) & ~size_t(15u);
    const size_t idx_bytes = (((size_t) kScreenTopCand * 4u) + 15u) & ~size_t(15u);
    const size_t res_bytes = (((size_t) kScreenTopCand * 4u) + 15u) & ~size_t(15u);
    const size_t approx_bytes = (((size_t) kScreenTopCand * 4u) + 15u) & ~size_t(15u);
    return xh_bytes + cand_bytes + part_bytes + idx_bytes + res_bytes + approx_bytes + 64u;
#else
    const int64_t tiles = (n_rows + 31) / 32;
    return (size_t) tiles * (size_t) (kScreenTop1Per + 1) * 8u;  // cand + part float2
#endif
}

/// Packs `out_rows` rows from native device head `head_src` (`src_type`, `[src_rows, n_in]`) into the 2-bit screen
/// table `screen_dst` (sized by `draft_head_screen_bytes(n_in, out_rows)`).
/// When `vocab_dev != nullptr`, row `r` packs `head_src[vocab_dev[r]]`; otherwise row `r` packs `head_src[r]`.
void draft_head_screen_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                            const int32_t* vocab_dev, int64_t out_rows, void* screen_dst, void* stream);

/// Multi-column 2-bit shortlist + exact rescoring top-K (for DFlash2 / DMTP).
///   - `screen`: packed 2-bit table from `draft_head_screen_pack` (`n_rows` rows of width `n_in`).
///   - `head_src` / `src_type`: original native target LM head (`output_.p`), untouched.
///   - `x_q8_1`: Q8_1 quantized inputs `[ncols][n_in/32]` (from `native_quantize_q8_1`) for 2-bit screening
///               (unused / may be nullptr on Metal, which converts `x_f32` to FP16 internally inside `scratch`).
///   - `x_f32`: FP32 inputs `[ncols][n_in]` for exact FP32 rescoring against `head_src`.
///   - `ncols`: number of columns (`>= 1`; chunks in passes of up to 32 columns on CUDA/HIP/SYCL, 16 on Metal).
///   - `k`: number of top exact candidates per column (`1 <= k <= kScreenTopCand`).
///   - `head_scale`: optional scalar logit multiplier (normally 1.0f).
///   - `vocab_dev`: optional `[n_rows]` token ID map (nullptr for identity `0..n_rows-1`).
///   - `scratch`: device scratch sized by `draft_head_screen_topk_scratch_bytes(n_rows, ncols)`.
///   - `out_val`: device `[ncols][k]` exact top-K logits (descending).
///   - `out_tok`: device `[ncols][k]` remapped token IDs (`-1` if padded).
void draft_head_screen_topk(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, int ncols, int k, float head_scale,
                            const int32_t* vocab_dev, void* scratch, float* out_val, int32_t* out_tok, void* stream);

#if defined(STRATA_GPU_METAL)
/// Metal-only 2-segment sliced variant of `draft_head_screen_topk`: restricts Stage 1 2-bit screening
/// to `[0, slice_head_rows) U [slice_tail_start, n_rows)` via 64-row TG remapping (+0 B VRAM, zero repack).
/// Fails closed to full `draft_head_screen_topk` if `vocab_dev != nullptr`, alignment/bounds are invalid,
/// or the resulting candidate count is smaller than `kScreenTopCand`.
void draft_head_screen_topk_sliced(const void* screen, const void* head_src, uint32_t src_type,
                                   const void* x_q8_1, const float* x_f32, int n_in, int64_t n_rows,
                                   int ncols, int k, float head_scale, const int32_t* vocab_dev,
                                   void* scratch, float* out_val, int32_t* out_tok, void* stream,
                                   int32_t slice_head_rows, int32_t slice_tail_start);
#elif !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
      !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
/// CUDA-only 2-segment sliced variant of `draft_head_screen_topk`: restricts Stage 1 2-bit screening
/// to tiles `[0, n0_tiles) U [tail_tile_start, tail_tile_start + n1_tiles)` with 0 B extra VRAM and
/// zero repack, rescoring shortlisted global row IDs exactly against the native target LM head.
/// Throws `std::invalid_argument` unless `vocab_dev == nullptr`, `n_in == 2048`, `n_rows == 248320`,
/// `k in [1, kScreenTopCand]`, and tile bounds are valid and non-overlapping.
void draft_head_screen_topk_sliced(const void* screen, const void* head_src, uint32_t src_type,
                                   const void* x_q8_1, const float* x_f32, int n_in, int64_t n_rows,
                                   int ncols, int k, float head_scale, const int32_t* vocab_dev,
                                   int64_t n0_tiles, int64_t tail_tile_start, int64_t n1_tiles,
                                   void* scratch, float* out_val, int32_t* out_tok, void* stream);
#endif

/// Single-column 2-bit shortlist + exact rescoring top-1 + softmax probability (ready for MTP & DMTP).
/// Writes exact argmax token ID (remapped via `vocab_dev` if non-null) to `*out_id`, optional exact logit to
/// `*out_logit`, and optional softmax probability over all `n_rows` rows to `*out_prob`.
void draft_head_screen_top1(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, float head_scale, const int32_t* vocab_dev,
                            void* scratch, int32_t* out_id, float* out_logit, float* out_prob, void* stream);

#if !defined(STRATA_GPU_METAL)

/// Samples one token from exact top-K (`1 <= k <= 16`) logits + token IDs using Philox4x32 (`"MTPQ"` tag).
/// When `draw_temp > 0.0f`, computes softmax(val / draw_temp), samples one token into `*out_id` / `*out_prob`,
/// and writes the exact 16-entry proposal distribution to `out_q_ids[0..15]` and `out_q_p[0..15]` (padded with -1 / 0).
/// When `draw_temp <= 0.0f`, writes greedy argmax into `*out_id` and its top-K softmax probability into `*out_prob`.
/// Output pointers may be mapped pinned host memory.
void draft_head_screen_sample_topk16(const float* top_val, const int32_t* top_tok, int k, float draw_temp,
                                     uint64_t seed, uint64_t counter, int32_t* out_id, float* out_prob,
                                     int32_t* out_q_ids, float* out_q_p, void* stream);

#endif  // !STRATA_GPU_METAL

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

/// Packs `ncols` top-1 token IDs from `draft_head_screen_topk(..., k=1)` into `Likeliest{tok, 1.0f}` entries
/// (1-CTA PDL-enabled kernel; graph-capture safe; `out` may be device or mapped pinned host memory).
void draft_head_screen_pack_likeliest(const int32_t* top_tok, int ncols, Likeliest* out, void* stream);

#else

inline void draft_head_screen_pack_likeliest(const int32_t*, int, Likeliest*, void*) {}

#endif  // !STRATA_GPU_METAL && !STRATA_GPU_SYCL

}  // namespace strata::poly
