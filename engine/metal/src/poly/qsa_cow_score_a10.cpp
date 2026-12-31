// metal/src/poly/qsa_cow_score_a10.cpp - Apple10 Metal 4 MPP V4 U16 QSA indexer score host launchers
// and Metal U16 score workspace planning for 2-segment CoW FP16 idx_pool.
#include "qsa_cow_score_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_qsa_cow_score_a10";
constexpr const char* kKernelAligned     = "q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_aligned";
constexpr const char* kKernelNonBoundary = "q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_nonboundary";
constexpr const char* kKernelBoundary    = "q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_boundary";

struct Q4Args {
    const void* p[15]{};
    const void* pfx_p[4]{};
    int64_t pos = 0;
    int64_t turn0 = 0;
    uint64_t stride = 0;
    uint64_t kv_rs = 0;
    uint64_t v_rs = 0;
    int n[12]{};
    uint32_t snaps = 0;
    float f[4]{};
    int32_t pfx_len = 0;
    int32_t pfx_blocks = 0;
    int32_t pad = 0;
};
static_assert(sizeof(Q4Args) == 272);

inline uint32_t grid_div(size_t n, size_t d) noexcept {
    return uint32_t((n + d - 1) / d);
}

}  // namespace

namespace metal_detail {

bool q4_metal_qsa_decoupled_attend_enabled_for(const MetalHwTopo& topo,
                                               bool autotune,
                                               bool force_m3) noexcept {
    return autotune && !force_m3 && is_apple10_ultra_96g_tier(topo);
}

const std::string& qsa_cow_score_a10_source() {
    static const std::string src = read_source(STRATA_POLY_QSA_COW_SCORE_A10_SOURCE);
    return src;
}

bool qsa_cow_score_a10_pipelines_ready() noexcept {
    if (metal_force_m3_enabled()) return false;
    static const bool ok = [] {
        try {
            const std::string& src = qsa_cow_score_a10_source();
            if (src.empty()) return false;
            std::string err;
            auto* p0 = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kKernelAligned, err);
            auto* p1 = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kKernelNonBoundary, err);
            auto* p2 = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kKernelBoundary, err);
            return p0 != nullptr && p1 != nullptr && p2 != nullptr &&
                   gpu::metal::max_threads(p0) >= 128u &&
                   gpu::metal::max_threads(p1) >= 128u &&
                   gpu::metal::max_threads(p2) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool q4_qsa_score_v3_u16_cow_raw(const float* idx_q, const uint16_t* sfx_idx_pool_f16,
                                 const uint16_t* pfx_idx_pool_f16, int32_t pfx_blocks,
                                 uint16_t* score_u16, int score_stride, int max_blocks,
                                 int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream,
                                 const long long* at, bool uniform_committed,
                                 void* idx_qh_scratch, size_t idx_qh_scratch_bytes,
                                 int force_variant) {
    if (rows <= 0 || max_blocks <= 0) return true;
    if (!idx_q || !pfx_idx_pool_f16 || !score_u16 || pfx_blocks <= 0 ||
        idx_dim != 128 || idx_heads < 1 || idx_heads > 16 ||
        idx_block <= 0 || score_stride < max_blocks) {
        return false;
    }
    if (max_blocks > pfx_blocks && !sfx_idx_pool_f16) return false;
    const uintptr_t align_mask = uintptr_t(idx_q) | uintptr_t(pfx_idx_pool_f16) |
                                 uintptr_t(sfx_idx_pool_f16);
    if ((align_mask & 15u) != 0u) return false;

    const bool pfx_aligned64 = ((pfx_blocks & 63) == 0);
    bool use_aligned = pfx_aligned64;
    if (force_variant == 1) {
        if (!pfx_aligned64) return false;
        use_aligned = true;
    } else if (force_variant == 2) {
        use_aligned = false;
    } else if (force_variant != 0) {
        return false;
    }
    if (!qsa_cow_score_a10_pipelines_ready()) return false;

    struct Ctx {
        const uint16_t* sfx_pool;
        const uint16_t* pfx_pool;
        uint16_t* score_u16;
        const long long* at;
        void* stream;
        int64_t pos;
        int32_t pfx_blocks;
        int score_stride;
        int max_blocks;
        int idx_heads;
        int idx_dim;
        int idx_block;
        bool uniform_committed;
        bool use_aligned;
    } ctx{
        sfx_idx_pool_f16, pfx_idx_pool_f16, score_u16, at, stream,
        pos, pfx_blocks, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
        uniform_committed, use_aligned
    };

    auto launch_chunk = [](void* vctx, int row_off, int m, void* qh, size_t qh_b) {
        auto& c = *static_cast<Ctx*>(vctx);
        uint16_t* score_sub = c.score_u16 + size_t(row_off) * size_t(c.score_stride);
        const size_t sc_sub_b = 2ULL * size_t(m) * size_t(c.score_stride);

        Q4Args as;
        as.p[1] = c.sfx_pool;
        as.p[2] = score_sub;
        as.p[3] = c.at;
        as.p[4] = qh;
        as.pfx_p[0] = c.pfx_pool;
        as.pfx_blocks = c.pfx_blocks;
        as.pos = (c.at || c.uniform_committed) ? c.pos : (c.pos + int64_t(row_off));
        as.n[0] = c.score_stride;
        as.n[1] = c.max_blocks;
        as.n[2] = c.idx_heads;
        as.n[3] = c.idx_dim;
        as.n[4] = c.idx_block;
        as.n[5] = m;
        as.n[6] = c.at ? row_off : 0;
        as.n[7] = c.uniform_committed ? 1 : 0;

        const void* rs[5]{};
        gpu::metal::Access ms[5]{};
        size_t ss[5]{};
        size_t nrs = 0;
        rs[nrs] = qh;         ms[nrs] = gpu::metal::Access::R; ss[nrs++] = qh_b;
        rs[nrs] = c.pfx_pool; ms[nrs] = gpu::metal::Access::R; ss[nrs++] = 0ULL;
        if (c.sfx_pool) {
            rs[nrs] = c.sfx_pool; ms[nrs] = gpu::metal::Access::R; ss[nrs++] = 0ULL;
        }
        rs[nrs] = score_sub;  ms[nrs] = gpu::metal::Access::W; ss[nrs++] = sc_sub_b;
        if (c.at) {
            rs[nrs] = c.at; ms[nrs] = gpu::metal::Access::R; ss[nrs++] = 8ULL;
        }

        const uint32_t grid_x = grid_div(size_t(c.max_blocks), 64);
        const uint32_t grid_y = grid_div(size_t(m), 64);

        if (c.use_aligned) {
            if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
                const uint64_t k_b = 2ULL * uint64_t(c.max_blocks) * 128ULL;
                const uint64_t fl = 2ULL * uint64_t(m) * uint64_t(c.max_blocks) * uint64_t(c.idx_heads) * 128ULL;
                strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, qh_b + k_b + sc_sub_b, fl);
            }
            dispatch(kLibName, qsa_cow_score_a10_source(), kKernelAligned, as, c.stream,
                     {grid_x, grid_y, 1u}, 128u, {rs, nrs, true, nullptr, ms, ss});
            return;
        }

        const uint32_t b_bnd = uint32_t(c.pfx_blocks >> 6);
        const bool has_bnd = (b_bnd < grid_x);
        const bool has_nonbnd = !has_bnd || (grid_x > 1u);

        const uint64_t bnd_blocks = has_bnd
            ? uint64_t(std::min<int>(64, c.max_blocks - int(b_bnd) * 64))
            : 0ULL;
        const uint64_t nonbnd_blocks = uint64_t(c.max_blocks) - bnd_blocks;
        const uint64_t bnd_stride_cols = has_bnd
            ? uint64_t(std::min<int>(64, c.score_stride - int(b_bnd) * 64))
            : 0ULL;

        // Non-boundary (16 KiB TGSM, 2 TGs/core) and boundary (32 KiB TGSM, 1 column) write
        // 100% disjoint columns of score_u16 and share only read-only inputs.
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(c.stream), has_nonbnd && has_bnd);

        if (has_nonbnd) {
            if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
                const uint64_t k_b = 2ULL * nonbnd_blocks * 128ULL;
                const uint64_t sc_nb_b = has_bnd
                    ? (2ULL * uint64_t(m) * (uint64_t(c.score_stride) - bnd_stride_cols))
                    : sc_sub_b;
                const uint64_t fl = 2ULL * uint64_t(m) * nonbnd_blocks * uint64_t(c.idx_heads) * 128ULL;
                strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, qh_b + k_b + sc_nb_b, fl);
            }
            dispatch(kLibName, qsa_cow_score_a10_source(), kKernelNonBoundary, as, c.stream,
                     {grid_x, grid_y, 1u}, 128u, {rs, nrs, true, nullptr, ms, ss});
        }

        if (has_bnd) {
            if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
                const uint64_t k_b = 2ULL * bnd_blocks * 128ULL;
                const uint64_t sc_b_b = has_nonbnd
                    ? (2ULL * uint64_t(m) * bnd_stride_cols)
                    : sc_sub_b;
                const uint64_t fl = 2ULL * uint64_t(m) * bnd_blocks * uint64_t(c.idx_heads) * 128ULL;
                strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                              (has_nonbnd ? 0ULL : qh_b) + k_b + sc_b_b, fl);
            }
            dispatch(kLibName, qsa_cow_score_a10_source(), kKernelBoundary, as, c.stream,
                     {1u, grid_y, 1u}, 128u, {rs, nrs, true, nullptr, ms, ss});
        }
    };

    return q4_qsa_for_each_packed_idx_q_chunk(
        idx_q, idx_heads, rows, stream, idx_qh_scratch, idx_qh_scratch_bytes, launch_chunk, &ctx);
}

}  // namespace metal_detail

bool q4_qsa_score_v3_u16_cow_ready() noexcept {
    return gpu::metal::optimize() &&
           metal_detail::hw_topo().is_apple10 &&
           !metal_detail::metal_force_m3_enabled() &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
           metal_detail::q4_qsa_pack_idx_q_ready() &&
           metal_detail::q4_qsa_topk_v3_u16_ready_metal() &&
           metal_detail::qsa_cow_score_a10_pipelines_ready();
}

bool q4_qsa_score_v3_u16_cow(const float* idx_q, const uint16_t* sfx_idx_pool_f16, const QsaKv2Seg* pfx,
                             uint16_t* score_u16, int score_stride, int max_blocks, int idx_heads,
                             int idx_dim, int idx_block, int64_t pos, int rows, void* stream,
                             const long long* at, bool uniform_committed,
                             void* idx_qh_scratch, size_t idx_qh_scratch_bytes) {
    if (!pfx || pfx->pfx_blocks <= 0 || !pfx->idx_pool) return false;
    if (!q4_qsa_score_v3_u16_cow_ready()) return false;
    return metal_detail::q4_qsa_score_v3_u16_cow_raw(
        idx_q, sfx_idx_pool_f16, static_cast<const uint16_t*>(pfx->idx_pool), pfx->pfx_blocks,
        score_u16, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, stream,
        at, uniform_committed, idx_qh_scratch, idx_qh_scratch_bytes, /*force_variant=*/0);
}

MetalScoreU16Plan q4_plan_metal_score_u16(
    const float* iq_base, const void* pool_base, bool pool_f16,
    int n_rows, int max_chunk_rows, int idx_heads, int idx_dim, int idx_block,
    int top_blocks, int max_blocks, bool stream_mode,
    float* score_buf, size_t score_floats, void* awork_buf, size_t awork_floats,
    void* idx_qraw_buf, int buf_rows,
    const int32_t* qsa_sel_ids, const int32_t* qsa_sel_count, int qsa_sel_cap,
    int& q_chunk, const QsaKv2Seg* pfx) {
    MetalScoreU16Plan plan{};
    if (pfx != nullptr && pfx->pfx_blocks < 0) return plan;
    const bool has_pfx = (pfx != nullptr && pfx->pfx_blocks > 0);
    const bool pools_ok =
        iq_base != nullptr && pool_base != nullptr && max_blocks > 0 &&
        ((uintptr_t(iq_base) | uintptr_t(pool_base)) & 15u) == 0u;
    const bool shape_ok =
        n_rows > 16 && idx_dim == 128 && idx_heads >= 1 && idx_heads <= 16 && idx_block > 0 &&
        top_blocks > 0 && qsa_sel_ids != nullptr && qsa_sel_count != nullptr && qsa_sel_cap >= 0 &&
        pools_ok;
    if (!shape_ok) return plan;

    bool want_v3 = false;
    bool want_m3 = false;
    bool want_cow = false;
    if (has_pfx) {
        if (stream_mode || !pool_f16 || pfx->idx_pool == nullptr ||
            (uintptr_t(pfx->idx_pool) & 15u) != 0u) {
            return plan;
        }
        want_cow = q4_metal_qsa_score_v3_enabled() && q4_qsa_score_v3_u16_cow_ready();
        if (!want_cow) return plan;
    } else {
        int v3_rdy = -1;
        auto is_v3_ready = [&]() {
            if (v3_rdy < 0) v3_rdy = q4_qsa_score_v3_u16_ready(pool_f16) ? 1 : 0;
            return v3_rdy != 0;
        };
        const bool v3_en = q4_metal_qsa_score_v3_enabled();
        want_v3 = (stream_mode ? q4_metal_qsa_score_v3_stream_enabled() : v3_en) && is_v3_ready();
        want_m3 = !want_v3 && q4_metal_qsa_score_m3_u16_enabled() &&
                  !(v3_en && is_v3_ready()) && q4_qsa_score_m3_u16_ready(pool_f16);
        if (!want_v3 && !want_m3) return plan;
    }

    uint16_t* sc_u16 = reinterpret_cast<uint16_t*>(score_buf);
    size_t sc_u16_cap = score_floats * 2u;
    if (awork_buf != nullptr && ((uintptr_t(awork_buf) & 15u) == 0u) && awork_floats > score_floats) {
        sc_u16 = reinterpret_cast<uint16_t*>(awork_buf);
        sc_u16_cap = awork_floats * 2u;
    }
    const int sc_stride = (max_blocks + 7) & ~7;
    if (sc_u16 == nullptr || sc_u16_cap < (size_t) sc_stride) return plan;
    plan.sc_u16 = sc_u16;
    plan.sc_stride = sc_stride;
    plan.use_v3 = want_v3;
    plan.use_m3 = want_m3;
    plan.use_cow = want_cow;
    const int sc_cap_rows =
        (int) std::min<size_t>(size_t(INT_MAX), std::max<size_t>(1u, sc_u16_cap / (size_t) sc_stride));
    const int coupled_q_chunk = std::max(1, std::min(max_chunk_rows, sc_cap_rows));
    const bool want_decouple =
        !stream_mode &&
        buf_rows > 0 &&
        (plan.use_v3 || plan.use_cow) &&
        metal_detail::q4_metal_qsa_decoupled_attend_enabled_for(
            metal_detail::hw_topo(),
            metal_detail::metal_autotune_enabled(),
            metal_detail::metal_force_m3_enabled());
    if (want_decouple) {
        const int decoupled_q_chunk = std::max(1, std::min(max_chunk_rows, buf_rows));
        q_chunk = decoupled_q_chunk;
        plan.score_sub_chunk = (decoupled_q_chunk > sc_cap_rows) ? sc_cap_rows : 0;
    } else {
        q_chunk = coupled_q_chunk;
        plan.score_sub_chunk = 0;
    }
    if ((plan.use_v3 || plan.use_cow) && idx_qraw_buf != nullptr && buf_rows > 0 &&
        ((uintptr_t(idx_qraw_buf) & 15u) == 0u)) {
        const size_t iq_row_bytes = (size_t) idx_heads * (size_t) idx_dim * sizeof(float);
        const size_t iq_bytes = (size_t) n_rows * iq_row_bytes;
        const size_t qh_bytes = (size_t) buf_rows * iq_row_bytes;
        const uintptr_t iq_lo = uintptr_t(iq_base);
        const uintptr_t iq_hi = iq_lo + iq_bytes;
        const uintptr_t qr_lo = uintptr_t(idx_qraw_buf);
        const uintptr_t qr_hi = qr_lo + qh_bytes;
        if (iq_hi >= iq_lo && qr_hi >= qr_lo && (iq_hi <= qr_lo || qr_hi <= iq_lo)) {
            plan.idx_qh_scratch = idx_qraw_buf;
            plan.idx_qh_bytes = qh_bytes;
        }
    }
    return plan;
}

int q4_run_metal_score_u16_chunks(const MetalScoreU16Plan& plan, const float* iq_row,
                                  const void* pool_base, bool pool_f16,
                                  int max_blocks, int top_blocks,
                                  int idx_heads, int idx_dim, int idx_block,
                                  int64_t pos, int rows,
                                  int32_t* qsa_sel_ids, int qsa_sel_cap, int32_t* qsa_sel_count,
                                  void* stream, const QsaKv2Seg* pfx) {
    if (rows <= 0) return 0;
    if (!plan.active() || !iq_row || !pool_base || !qsa_sel_ids || !qsa_sel_count ||
        qsa_sel_cap < 0 || idx_heads <= 0 || idx_dim <= 0 ||
        max_blocks <= 0 || top_blocks <= 0 || idx_block <= 0) {
        return 0;
    }
    const size_t iq = size_t(idx_heads) * size_t(idx_dim);
    const int sc_step = q4_metal_score_u16_sub_step(plan, rows);
    int done = 0;
    while (done < rows) {
        const int sm = std::min(sc_step, rows - done);
        const float* iq_sub = iq_row + size_t(done) * iq;
        const bool score_ok =
            plan.use_cow
                ? q4_qsa_score_v3_u16_cow(iq_sub, static_cast<const uint16_t*>(pool_base), pfx,
                                          plan.sc_u16, plan.sc_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                          pos + done, sm, stream, nullptr, false,
                                          plan.idx_qh_scratch, plan.idx_qh_bytes)
                : (plan.use_v3
                       ? q4_qsa_score_v3_u16(iq_sub, pool_base, pool_f16, plan.sc_u16, plan.sc_stride, max_blocks,
                                             idx_heads, idx_dim, idx_block, pos + done, sm, stream, nullptr, false,
                                             plan.idx_qh_scratch, plan.idx_qh_bytes)
                       : q4_qsa_score_m3_u16(iq_sub, pool_base, pool_f16, plan.sc_u16, plan.sc_stride, max_blocks,
                                             idx_heads, idx_dim, idx_block, pos + done, sm, stream, nullptr, false));
        if (!(score_ok && q4_qsa_topk_v3_u16(plan.sc_u16, plan.sc_stride,
                                             qsa_sel_ids + size_t(done) * size_t(qsa_sel_cap),
                                             qsa_sel_cap, qsa_sel_count + done,
                                             top_blocks, idx_block, pos + done, sm, stream, nullptr, false))) {
            break;
        }
        done += sm;
    }
    return done;
}

}  // namespace strata::poly
