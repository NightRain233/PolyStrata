// metal/src/poly/qsa_cow_score_a10.hpp - Apple10 Metal 4 MPP V4 U16 QSA indexer score for 2-segment CoW
// (aligned 16 KiB TGSM DevK + unaligned split: 16 KiB TGSM non-boundary DevK + 32 KiB TGSM 1-column boundary-splice)
// and Metal U16 score planning helpers.
// Gated behind existing STRATA_METAL_QSA_SCORE_V3 + Apple10 + Metal 4 MPP (+0 new switches).
// Allocates 0 GPU bytes and compiles 0 pipelines on non-Apple10 or when disabled.
#pragma once

#include "qwen4_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

struct MetalScoreU16Plan {
    uint16_t* sc_u16 = nullptr;
    int sc_stride = 0;
    void* idx_qh_scratch = nullptr;
    size_t idx_qh_bytes = 0;
    int score_sub_chunk = 0;
    bool use_v3 = false;
    bool use_m3 = false;
    bool use_cow = false;
    bool active() const noexcept { return use_v3 || use_m3 || use_cow; }
};

/// Compute the score+topk sub-chunk step size for `rows` query rows given a planned `MetalScoreU16Plan`.
/// Returns `rows` when unchunked (`score_sub_chunk <= 0 || score_sub_chunk >= rows`), else `score_sub_chunk`.
inline int q4_metal_score_u16_sub_step(const MetalScoreU16Plan& plan, int rows) noexcept {
    if (rows <= 0) return 0;
    return (plan.score_sub_chunk > 0 && plan.score_sub_chunk < rows) ? plan.score_sub_chunk : rows;
}

/// True iff Apple10 Metal 4 MPP V4 U16 CoW score pipelines (aligned + non-boundary + boundary),
/// planar idx_q packer, and U16 top-K pipelines are ready. Always false on non-Apple10, force_m3, or !optimize.
bool q4_qsa_score_v3_u16_cow_ready() noexcept;

/// Metal 4 MPP V4 64x64 monotonic-uint16 QSA indexer score for 2-segment CoW FP16 idx_pool.
/// Dispatches 16 KiB TGSM aligned DevK when (pfx->pfx_blocks & 63) == 0, else splits into
/// 16 KiB TGSM non-boundary DevK + 32 KiB TGSM 1-column boundary-splice (skipping either dispatch
/// when its tile set is empty, e.g., single-column grid_x == 1 or b_bnd >= grid_x).
/// Reuses the shared planar idx_q -> idx_qh packer (and caller-provided idx_qh_scratch).
/// Returns false (fail-closed) if pfx is null, pfx->pfx_blocks <= 0, pfx->idx_pool is null,
/// pointers are unaligned, or pipelines are unavailable.
bool q4_qsa_score_v3_u16_cow(const float* idx_q, const uint16_t* sfx_idx_pool_f16, const QsaKv2Seg* pfx,
                             uint16_t* score_u16, int score_stride, int max_blocks, int idx_heads,
                             int idx_dim, int idx_block, int64_t pos, int rows, void* stream,
                             const long long* at = nullptr, bool uniform_committed = false,
                             void* idx_qh_scratch = nullptr, size_t idx_qh_scratch_bytes = 0);

/// Plans Metal U16 QSA score workspace (`awork_` aliasing, `idx_qraw_` scratch reuse, `q_chunk` sizing,
/// and Apple10 Ultra decoupled `score_sub_chunk` planning) for both non-CoW (`pfx == nullptr || pfx->pfx_blocks == 0`)
/// and 2-segment CoW (`pfx->pfx_blocks > 0`).
MetalScoreU16Plan q4_plan_metal_score_u16(
    const float* iq_base, const void* pool_base, bool pool_f16,
    int n_rows, int max_chunk_rows, int idx_heads, int idx_dim, int idx_block,
    int top_blocks, int max_blocks, bool stream_mode,
    float* score_buf, size_t score_floats, void* awork_buf, size_t awork_floats,
    void* idx_qraw_buf, int buf_rows,
    const int32_t* qsa_sel_ids, const int32_t* qsa_sel_count, int qsa_sel_cap,
    int& q_chunk, const QsaKv2Seg* pfx = nullptr);

/// Executes Metal U16 QSA score + top-K for `rows` query rows starting at `iq_row` / `pos`,
/// sub-chunking into `plan.score_sub_chunk` slices when decoupled from attend so `plan.sc_u16`
/// stays within workspace capacity while populating all `rows` entries of `qsa_sel_ids` / `qsa_sel_count`.
/// Returns rows completed (`rows` on full success; `< rows` on sub-chunk failure so the caller
/// can run FP32 fallback from the returned offset onward).
int q4_run_metal_score_u16_chunks(const MetalScoreU16Plan& plan, const float* iq_row,
                                  const void* pool_base, bool pool_f16,
                                  int max_blocks, int top_blocks,
                                  int idx_heads, int idx_dim, int idx_block,
                                  int64_t pos, int rows,
                                  int32_t* qsa_sel_ids, int qsa_sel_cap, int32_t* qsa_sel_count,
                                  void* stream, const QsaKv2Seg* pfx = nullptr);

namespace metal_detail {

struct MetalHwTopo;

/// True iff decoupled QSA score+topk sub-chunking -> full-n_qsa attend is enabled for `topo`.
/// Strictly whitelisted to hardware-validated Apple10 Ultra (>=96 GiB) under Metal 4 MPP autotune.
bool q4_metal_qsa_decoupled_attend_enabled_for(const MetalHwTopo& topo,
                                               bool autotune,
                                               bool force_m3) noexcept;

using QsaPackedQChunkFn = void (*)(void* ctx, int row_off, int m, void* qh, size_t qh_bytes);

bool q4_qsa_pack_idx_q_ready() noexcept;
bool q4_qsa_topk_v3_u16_ready_metal() noexcept;
bool q4_qsa_for_each_packed_idx_q_chunk(const float* idx_q, int idx_heads, int rows, void* stream,
                                        void* idx_qh_scratch, size_t idx_qh_scratch_bytes,
                                        QsaPackedQChunkFn fn, void* ctx);

const std::string& qsa_cow_score_a10_source();
bool qsa_cow_score_a10_pipelines_ready() noexcept;

/// Raw CoW launcher for unit parity (bypasses is_apple10/env gate while enforcing all safety/alignment/force_m3 guards).
/// force_variant: 0 = auto ((pfx_blocks & 63) == 0 -> aligned else split non-boundary + boundary),
///                1 = force aligned (requires (pfx_blocks & 63) == 0),
///                2 = force unaligned split path.
bool q4_qsa_score_v3_u16_cow_raw(const float* idx_q, const uint16_t* sfx_idx_pool_f16,
                                 const uint16_t* pfx_idx_pool_f16, int32_t pfx_blocks,
                                 uint16_t* score_u16, int score_stride, int max_blocks,
                                 int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream,
                                 const long long* at = nullptr, bool uniform_committed = false,
                                 void* idx_qh_scratch = nullptr, size_t idx_qh_scratch_bytes = 0,
                                 int force_variant = 0);

}  // namespace metal_detail
}  // namespace strata::poly
