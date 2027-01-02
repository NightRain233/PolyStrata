// metal/src/poly/draft_head_screen.cpp - Apple10 Metal 4 register-direct `rw` 2-bit shortlist
// + exact Q6_K rescoring draft head launcher (STRATA_POLY_DRAFT_SCREEN; default ON on apple10-64g+ non-Muse under autotune).
//
// Zero dynamic mallocs and zero stream synchronizations inside draft_head_screen_topk() / top1()
// so Metal ICB decode-graph capture & replay work cleanly with complete resource tracking.
#include "draft_head_screen.hpp"

#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "repack.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_draft_head_screen";
constexpr uint32_t kTypeQ6K = 14u;
constexpr int kMaxChunkCols = 16;

struct ScreenPackArgs {
    const void* p[3]{};
    int32_t ni = 0;
    int32_t src_rows = 0;
    int32_t out_rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(ScreenPackArgs) == 40, "ScreenPackArgs size mismatch");

struct ScreenConvArgs {
    const void* p[2]{};
    uint64_t total = 0;
};
static_assert(sizeof(ScreenConvArgs) == 24, "ScreenConvArgs size mismatch");

struct ScreenScoreArgs {
    const void* p[4]{};
    int32_t ni = 0;
    int32_t n_rows = 0;
    int32_t ncols = 0;
    int32_t n_cands = 0;
    float head_scale = 1.0f;
    int32_t head_tgs = 0;
    int32_t tail_tg0 = 0;
    int32_t pad0 = 0;
};
static_assert(sizeof(ScreenScoreArgs) == 64, "ScreenScoreArgs size mismatch");

struct ScreenSelectArgs {
    const void* p[3]{};
    int32_t n_cands = 0;
    int32_t k_cand = kScreenTopCand;
    int32_t ncols = 0;
    int32_t write_approx = 0;
};
static_assert(sizeof(ScreenSelectArgs) == 40, "ScreenSelectArgs size mismatch");

struct ScreenRescoreArgs {
    const void* p[5]{};
    int32_t ni = 0;
    int32_t n_rows = 0;
    int32_t head_no_full = 0;
    int32_t k_cand = kScreenTopCand;
    float head_scale = 1.0f;
    int32_t pad = 0;
};
static_assert(sizeof(ScreenRescoreArgs) == 64, "ScreenRescoreArgs size mismatch");

struct ScreenFinalizeTopkArgs {
    const void* p[5]{};
    int32_t k_cand = kScreenTopCand;
    int32_t out_k = 16;
    int32_t n_rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(ScreenFinalizeTopkArgs) == 56, "ScreenFinalizeTopkArgs size mismatch");

struct ScreenFinalizeTop1Args {
    const void* p[8]{};
    int32_t k_cand = kScreenTopCand;
    int32_t n_tg64 = 0;
    int32_t n_rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(ScreenFinalizeTop1Args) == 80, "ScreenFinalizeTop1Args size mismatch");

inline size_t align16(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}

inline PlanarPackFormat query_head_format(const void* head_src, int64_t fallback_rows,
                                          int64_t& head_no_full_out) noexcept {
    int64_t n_out_reg = 0;
    PlanarPackFormat fmt = PlanarPackFormat::None;
    if (head_src && metal_planar_pack_registry_active()) {
        fmt = metal_planar_pack_query_entry(head_src, nullptr, &n_out_reg);
    }
    head_no_full_out = (fmt != PlanarPackFormat::None && n_out_reg > 0) ? n_out_reg : fallback_rows;
    return fmt;
}

inline bool format_supported_for_q6k_screen(PlanarPackFormat fmt) noexcept {
    return fmt == PlanarPackFormat::None ||
           fmt == PlanarPackFormat::Q6_K_N8 ||
           fmt == PlanarPackFormat::Q6_K_N16;
}

inline const char* pack_kernel_name(PlanarPackFormat fmt) {
    switch (fmt) {
    case PlanarPackFormat::None:     return "poly_screen_pack_q2_g32_raw";
    case PlanarPackFormat::Q6_K_N8:  return "poly_screen_pack_q2_g32_n8";
    case PlanarPackFormat::Q6_K_N16: return "poly_screen_pack_q2_g32_n16";
    default:
        throw std::invalid_argument("draft_head_screen_pack: unsupported planar head format");
    }
}

inline const char* rescore_kernel_name(PlanarPackFormat fmt) {
    switch (fmt) {
    case PlanarPackFormat::None:     return "poly_screen_rescore_q6k_raw";
    case PlanarPackFormat::Q6_K_N8:  return "poly_screen_rescore_q6k_n8";
    case PlanarPackFormat::Q6_K_N16: return "poly_screen_rescore_q6k_n16";
    default:
        throw std::invalid_argument("draft_head_screen: unsupported planar head format");
    }
}

inline bool metal_screen_hw_ok() noexcept {
    try {
        return gpu::metal::optimize() &&
               metal_detail::hw_topo().is_apple10 &&
               !metal_detail::metal_force_m3_enabled() &&
               metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp;
    } catch (...) {
        return false;
    }
}

inline void dispatch_f32_to_half(const float* x_f32, void* x_h, size_t elems, void* stream) {
    ScreenConvArgs a{};
    a.p[0] = x_f32;
    a.p[1] = x_h;
    a.total = uint64_t(elems);
    const size_t src_b = elems * sizeof(float);
    const size_t dst_b = elems * sizeof(uint16_t);
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::NormElem, uint64_t(src_b + dst_b), 0ULL);
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {src_b, dst_b};
    const uint64_t items = ((a.total & 3ULL) == 0ULL) ? (a.total >> 2) : a.total;
    metal_detail::dispatch(kLibName, metal_detail::draft_head_screen_source(), "poly_screen_f32_to_half",
                           a, stream, {uint32_t((items + 255ULL) / 256ULL), 1u, 1u}, 256u,
                           {a.p, 2u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
}

}  // namespace

namespace metal_detail {

const std::string& draft_head_screen_source() {
    static const std::string src = read_source(STRATA_POLY_DRAFT_HEAD_SCREEN_SOURCE);
    return src;
}

bool verify_draft_head_screen_pipelines_compile(std::string* err_out) {
    static constexpr const char* kFns[] = {
        "poly_screen_pack_q2_g32_raw",
        "poly_screen_pack_q2_g32_n8",
        "poly_screen_pack_q2_g32_n16",
        "poly_screen_f32_to_half",
        "poly_screen_rw_nax_g32_m8",
        "poly_screen_rw_nax_g32_m16",
        "poly_screen_rw_nax_g32_top1",
        "poly_screen_select_topk_cand",
        "poly_screen_rescore_q6k_raw",
        "poly_screen_rescore_q6k_n8",
        "poly_screen_rescore_q6k_n16",
        "poly_screen_finalize_topk",
        "poly_screen_finalize_top1",
    };
    try {
        const auto& src = draft_head_screen_source();
        for (const char* fn : kFns) {
            std::string err;
            if (!pipeline(kLibName, src.c_str(), fn, err, /*fast_math=*/false)) {
                if (err_out) *err_out = std::string(fn) + ": " + err;
                return false;
            }
        }
        for (const char* fn : {"poly_screen_rw_nax_g32_m8", "poly_screen_rw_nax_g32_m16"}) {
            std::string err;
            if (!pipeline(kLibName, src.c_str(), fn, err, /*fast_math=*/true)) {
                if (err_out) *err_out = std::string(fn) + " (fm=1): " + err;
                return false;
            }
        }
        return true;
    } catch (const std::exception& e) {
        if (err_out) *err_out = e.what();
        return false;
    }
}

}  // namespace metal_detail

bool metal_draft_head_screen_available(uint32_t src_type, int n_in, const void* head_src) noexcept {
    if (src_type != kTypeQ6K) return false;
    if (n_in <= 0 || (n_in % 256) != 0 || !draft_head_screen_width_supported(n_in)) return false;
    if (!metal_screen_hw_ok()) return false;
    int64_t n_out_reg = 0;
    const PlanarPackFormat fmt = query_head_format(head_src, 0, n_out_reg);
    if (!format_supported_for_q6k_screen(fmt)) return false;
    if (fmt == PlanarPackFormat::Q6_K_N16 && (n_out_reg <= 0 || (n_out_reg & 15LL) != 0LL)) return false;
    return true;
}

void draft_head_screen_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                            const int32_t* vocab_dev, int64_t out_rows, void* screen_dst, void* stream) {
    if (src_type != kTypeQ6K || n_in <= 0 || (n_in % 256) != 0 || n_in > 3072) {
        throw std::invalid_argument("draft_head_screen_pack(metal): unsupported type or n_in");
    }
    if (!head_src || !screen_dst || src_rows <= 0 || out_rows <= 0 ||
        src_rows > std::numeric_limits<int32_t>::max() || out_rows > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("draft_head_screen_pack(metal): invalid pointers or row counts");
    }
    if (!metal_screen_hw_ok()) {
        throw std::runtime_error("draft_head_screen_pack(metal): requires Apple10 Metal 4 MPP");
    }

    int64_t head_no_full = src_rows;
    const PlanarPackFormat fmt = query_head_format(head_src, src_rows, head_no_full);
    if (!format_supported_for_q6k_screen(fmt)) {
        throw std::invalid_argument("draft_head_screen_pack(metal): unsupported planar head format");
    }
    if (fmt == PlanarPackFormat::Q6_K_N16 && (head_no_full <= 0 || (head_no_full & 15LL) != 0LL)) {
        throw std::invalid_argument("draft_head_screen_pack(metal): Q6_K_N16 requires head_no_full % 16 == 0");
    }

    const uint32_t n_t16 = uint32_t((out_rows + 15) / 16);
    const uint32_t n_k64 = uint32_t(n_in / 64);
    const size_t table_bytes = size_t(n_t16) * size_t(n_k64) * 320u;
    const size_t reserved_bytes = draft_head_screen_bytes(n_in, out_rows);
    if (table_bytes > reserved_bytes) {
        throw std::runtime_error("draft_head_screen_pack(metal): TileQ2G32 table exceeds draft_head_screen_bytes");
    }

    ScreenPackArgs a{};
    a.p[0] = head_src;
    a.p[1] = screen_dst;
    a.p[2] = vocab_dev;
    a.ni = n_in;
    a.src_rows = int32_t(head_no_full);
    a.out_rows = int32_t(out_rows);

    const size_t head_bytes = size_t(head_no_full) * size_t(n_in / 256) * 210u;
    const size_t vocab_bytes = vocab_dev ? size_t(out_rows) * sizeof(int32_t) : 0u;
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[3] = {head_bytes, table_bytes, vocab_bytes};
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::NormElem, uint64_t(head_bytes + table_bytes), 0ULL);
    }
    metal_detail::dispatch(kLibName, metal_detail::draft_head_screen_source(), pack_kernel_name(fmt),
                           a, stream, {n_t16, n_k64, 1u}, 32u,
                           {a.p, vocab_dev ? 3u : 2u, true, nullptr, modes, sizes},
                           0u, /*fast_math=*/false);
}

namespace {

void draft_head_screen_topk_impl(const void* screen, const void* head_src, uint32_t src_type, const void* /*x_q8_1*/,
                                 const float* x_f32, int n_in, int64_t n_rows, int ncols, int k, float head_scale,
                                 const int32_t* vocab_dev, void* scratch, float* out_val, int32_t* out_tok,
                                 void* stream, int32_t slice_head_rows, int32_t slice_tail_start) {
    if (ncols <= 0) return;
    if (src_type != kTypeQ6K || n_in <= 0 || (n_in % 256) != 0 || n_in > 3072) {
        throw std::invalid_argument("draft_head_screen_topk(metal): unsupported type or n_in");
    }
    if (!screen || !head_src || !x_f32 || !scratch || !out_val || !out_tok ||
        n_rows <= 0 || n_rows > std::numeric_limits<int32_t>::max() ||
        k < 1 || k > kScreenTopCand) {
        throw std::invalid_argument("draft_head_screen_topk(metal): invalid arguments");
    }
    if (!metal_screen_hw_ok()) {
        throw std::runtime_error("draft_head_screen_topk(metal): requires Apple10 Metal 4 MPP");
    }

    int64_t head_no_full = n_rows;
    const PlanarPackFormat fmt = query_head_format(head_src, n_rows, head_no_full);
    if (!format_supported_for_q6k_screen(fmt)) {
        throw std::invalid_argument("draft_head_screen_topk(metal): unsupported planar head format");
    }
    if (fmt == PlanarPackFormat::Q6_K_N16 && (head_no_full <= 0 || (head_no_full & 15LL) != 0LL)) {
        throw std::invalid_argument("draft_head_screen_topk(metal): Q6_K_N16 requires head_no_full % 16 == 0");
    }

    const int chunk_cap = std::min(ncols, kMaxChunkCols);
    const uint32_t n_tg64 = uint32_t((n_rows + 63) / 64);
    uint32_t head_tgs = 0u;
    uint32_t tail_tg0 = 0u;
    uint32_t active_tgs = n_tg64;
    if (slice_head_rows > 0 &&
        vocab_dev == nullptr &&
        (slice_head_rows % 64) == 0 &&
        (slice_tail_start % 64) == 0 &&
        slice_head_rows < slice_tail_start &&
        int64_t(slice_tail_start) < n_rows) {
        const uint32_t cand_head_tgs = uint32_t(slice_head_rows / 64);
        const uint32_t cand_tail_tg0 = uint32_t(slice_tail_start / 64);
        if (cand_tail_tg0 < n_tg64) {
            const uint32_t cand_tail_tgs = n_tg64 - cand_tail_tg0;
            const uint32_t cand_active_tgs = cand_head_tgs + cand_tail_tgs;
            const int64_t cand_n_cands = int64_t(cand_active_tgs) * 4LL;
            if (cand_active_tgs < n_tg64 && cand_n_cands >= kScreenTopCand) {
                head_tgs = cand_head_tgs;
                tail_tg0 = cand_tail_tg0;
                active_tgs = cand_active_tgs;
            }
        }
    }
    const int32_t n_cands = int32_t(active_tgs * 4u);
    const size_t n_t16 = size_t((n_rows + 15) / 16);
    const size_t table_bytes = n_t16 * size_t(n_in / 64) * 320u;
    const size_t active_t16 =
        (head_tgs > 0u) ? (size_t(head_tgs) * 4u + (n_t16 - size_t(tail_tg0) * 4u)) : n_t16;
    const int64_t active_rows =
        (head_tgs > 0u) ? (int64_t(head_tgs) * 64LL + (n_rows - int64_t(tail_tg0) * 64LL)) : n_rows;
    const size_t active_table_bytes = active_t16 * size_t(n_in / 64) * 320u;

    // Partition caller-provided `scratch` with explicit bounds check against draft_head_screen_topk_scratch_bytes().
    const size_t xh_bytes = align16(size_t(chunk_cap) * size_t(n_in) * sizeof(uint16_t));
    const size_t cand_bytes = align16(size_t(chunk_cap) * size_t(n_cands) * 8u);
    const size_t idx_bytes = align16(size_t(chunk_cap) * size_t(kScreenTopCand) * sizeof(int32_t));
    const size_t res_bytes = align16(size_t(chunk_cap) * size_t(kScreenTopCand) * sizeof(float));
    const size_t needed_scratch = xh_bytes + cand_bytes + idx_bytes + res_bytes;
    const size_t reserved_scratch = draft_head_screen_topk_scratch_bytes(n_rows, ncols);
    if (needed_scratch > reserved_scratch) {
        throw std::runtime_error("draft_head_screen_topk(metal): scratch layout exceeds reserved bytes");
    }

    uint8_t* const base = static_cast<uint8_t*>(scratch);
    void* const x_h = base;
    void* const cand_buf = base + xh_bytes;
    void* const cand_idx_buf = base + xh_bytes + cand_bytes;
    void* const res_logits_buf = base + xh_bytes + cand_bytes + idx_bytes;

    const auto& src = metal_detail::draft_head_screen_source();
    const char* rescore_fn = rescore_kernel_name(fmt);
    const size_t head_res_bytes = (vocab_dev != nullptr && fmt == PlanarPackFormat::None)
                                      ? 0u
                                      : (size_t(head_no_full) * size_t(n_in / 256) * 210u);
    const size_t vocab_bytes = vocab_dev ? size_t(n_rows) * sizeof(int32_t) : 0u;

    for (int c0 = 0; c0 < ncols; c0 += kMaxChunkCols) {
        const int nc = std::min(kMaxChunkCols, ncols - c0);
        const float* const x_chunk = x_f32 + size_t(c0) * size_t(n_in);
        float* const out_val_chunk = out_val + size_t(c0) * size_t(k);
        int32_t* const out_tok_chunk = out_tok + size_t(c0) * size_t(k);

        const size_t nc_xh_b = size_t(nc) * size_t(n_in) * sizeof(uint16_t);
        const size_t nc_xf_b = size_t(nc) * size_t(n_in) * sizeof(float);
        const size_t nc_cand_b = size_t(nc) * size_t(n_cands) * 8u;
        const size_t nc_idx_b = size_t(nc) * size_t(kScreenTopCand) * sizeof(int32_t);
        const size_t nc_res_b = size_t(nc) * size_t(kScreenTopCand) * sizeof(float);
        const size_t nc_out_b = size_t(nc) * size_t(k) * sizeof(float);

        // Stage 0: x_f32[nc, n_in] -> x_h[nc, n_in]
        dispatch_f32_to_half(x_chunk, x_h, size_t(nc) * size_t(n_in), stream);

        // Stage 1: Register-direct `rw` 2-bit Metal 4 NAX coarse screen -> Top-4 / 64 rows
        {
            ScreenScoreArgs a{};
            a.p[0] = screen;
            a.p[1] = x_h;
            a.p[2] = cand_buf;
            a.p[3] = nullptr;
            a.ni = n_in;
            a.n_rows = int32_t(n_rows);
            a.ncols = nc;
            a.n_cands = n_cands;
            a.head_scale = head_scale;
            a.head_tgs = int32_t(head_tgs);
            a.tail_tg0 = int32_t(tail_tg0);

            if (__builtin_expect(metal_prof_any_active(), 0)) {
                metal_prof_hint(gpu::metal::ProfCat::DraftDs,
                                uint64_t(active_table_bytes + nc_xh_b + nc_cand_b),
                                2ULL * uint64_t(active_rows) * uint64_t(n_in) * uint64_t(nc));
            }
            // Keep full TileQ2G32 buffer size in Resources so Metal 4 residency/hazard tracking
            // covers both [0, head_tgs) and [tail_tg0, n_tg64).
            const gpu::metal::Access modes[3] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sizes[3] = {table_bytes, nc_xh_b, nc_cand_b};
            const char* score_fn = (nc <= 8) ? "poly_screen_rw_nax_g32_m8" : "poly_screen_rw_nax_g32_m16";
            metal_detail::dispatch(kLibName, src, score_fn, a, stream,
                                   {active_tgs, 1u, 1u}, 128u,
                                   {a.p, 3u, true, nullptr, modes, sizes},
                                   0u, metal_fast_math_enabled());
        }

        // Stage 1.5: 1-TG 4-pass radix histogram Top-128 shortlist selection
        {
            ScreenSelectArgs a{};
            a.p[0] = cand_buf;
            a.p[1] = cand_idx_buf;
            a.p[2] = nullptr;
            a.n_cands = n_cands;
            a.k_cand = kScreenTopCand;
            a.ncols = nc;
            a.write_approx = 0;

            if (__builtin_expect(metal_prof_any_active(), 0)) {
                metal_prof_hint(gpu::metal::ProfCat::NormElem, uint64_t(nc_cand_b + nc_idx_b), 0ULL);
            }
            const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sizes[2] = {nc_cand_b, nc_idx_b};
            metal_detail::dispatch(kLibName, src, "poly_screen_select_topk_cand", a, stream,
                                   {uint32_t(nc), 1u, 1u}, 256u,
                                   {a.p, 2u, true, nullptr, modes, sizes},
                                   0u, /*fast_math=*/false);
        }

        // Stage 2: Exact FP32 Q6_K rescore of shortlisted candidates against untouched native head
        {
            ScreenRescoreArgs a{};
            a.p[0] = head_src;
            a.p[1] = x_chunk;
            a.p[2] = cand_idx_buf;
            a.p[3] = res_logits_buf;
            a.p[4] = vocab_dev;
            a.ni = n_in;
            a.n_rows = int32_t(n_rows);
            a.head_no_full = int32_t(head_no_full);
            a.k_cand = kScreenTopCand;
            a.head_scale = head_scale;

            if (__builtin_expect(metal_prof_any_active(), 0)) {
                const uint64_t r_bytes = uint64_t(nc) * uint64_t(kScreenTopCand) * uint64_t(n_in / 256) * 210ULL;
                metal_prof_hint(gpu::metal::ProfCat::DraftDs,
                                r_bytes + uint64_t(nc_xf_b + nc_idx_b + nc_res_b),
                                2ULL * uint64_t(nc) * uint64_t(kScreenTopCand) * uint64_t(n_in));
            }
            const gpu::metal::Access modes[5] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::R};
            const size_t sizes[5] = {head_res_bytes, nc_xf_b, nc_idx_b, nc_res_b, vocab_bytes};
            metal_detail::dispatch(kLibName, src, rescore_fn, a, stream,
                                   {uint32_t(kScreenTopCand), uint32_t(nc), 1u}, 64u,
                                   {a.p, vocab_dev ? 5u : 4u, true, nullptr, modes, sizes},
                                   0u, /*fast_math=*/false);
        }

        // Stage 3: Exact descending top-k rank selection + vocab remap
        {
            ScreenFinalizeTopkArgs a{};
            a.p[0] = cand_idx_buf;
            a.p[1] = res_logits_buf;
            a.p[2] = out_val_chunk;
            a.p[3] = out_tok_chunk;
            a.p[4] = vocab_dev;
            a.k_cand = kScreenTopCand;
            a.out_k = k;
            a.n_rows = int32_t(n_rows);

            if (__builtin_expect(metal_prof_any_active(), 0)) {
                metal_prof_hint(gpu::metal::ProfCat::NormElem,
                                uint64_t(nc_idx_b + nc_res_b + 2u * nc_out_b), 0ULL);
            }
            const gpu::metal::Access modes[5] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                gpu::metal::Access::W, gpu::metal::Access::R};
            const size_t sizes[5] = {nc_idx_b, nc_res_b, nc_out_b, nc_out_b, vocab_bytes};
            metal_detail::dispatch(kLibName, src, "poly_screen_finalize_topk", a, stream,
                                   {uint32_t(nc), 1u, 1u}, 128u,
                                   {a.p, vocab_dev ? 5u : 4u, true, nullptr, modes, sizes},
                                   0u, /*fast_math=*/false);
        }
    }
}

}  // namespace

void draft_head_screen_topk(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, int ncols, int k, float head_scale,
                            const int32_t* vocab_dev, void* scratch, float* out_val, int32_t* out_tok, void* stream) {
    draft_head_screen_topk_impl(screen, head_src, src_type, x_q8_1, x_f32, n_in, n_rows, ncols, k, head_scale,
                                vocab_dev, scratch, out_val, out_tok, stream, 0, 0);
}

void draft_head_screen_topk_sliced(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                                   const float* x_f32, int n_in, int64_t n_rows, int ncols, int k, float head_scale,
                                   const int32_t* vocab_dev, void* scratch, float* out_val, int32_t* out_tok,
                                   void* stream, int32_t slice_head_rows, int32_t slice_tail_start) {
    draft_head_screen_topk_impl(screen, head_src, src_type, x_q8_1, x_f32, n_in, n_rows, ncols, k, head_scale,
                                vocab_dev, scratch, out_val, out_tok, stream, slice_head_rows, slice_tail_start);
}

void draft_head_screen_top1(const void* screen, const void* head_src, uint32_t src_type, const void* /*x_q8_1*/,
                            const float* x_f32, int n_in, int64_t n_rows, float head_scale, const int32_t* vocab_dev,
                            void* scratch, int32_t* out_id, float* out_logit, float* out_prob, void* stream) {
    if (src_type != kTypeQ6K || n_in <= 0 || (n_in % 256) != 0 || n_in > 3072) {
        throw std::invalid_argument("draft_head_screen_top1(metal): unsupported type or n_in");
    }
    if (!screen || !head_src || !x_f32 || !scratch ||
        n_rows <= 0 || n_rows > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("draft_head_screen_top1(metal): invalid arguments");
    }
    if (!metal_screen_hw_ok()) {
        throw std::runtime_error("draft_head_screen_top1(metal): requires Apple10 Metal 4 MPP");
    }

    int64_t head_no_full = n_rows;
    const PlanarPackFormat fmt = query_head_format(head_src, n_rows, head_no_full);
    if (!format_supported_for_q6k_screen(fmt)) {
        throw std::invalid_argument("draft_head_screen_top1(metal): unsupported planar head format");
    }
    if (fmt == PlanarPackFormat::Q6_K_N16 && (head_no_full <= 0 || (head_no_full & 15LL) != 0LL)) {
        throw std::invalid_argument("draft_head_screen_top1(metal): Q6_K_N16 requires head_no_full % 16 == 0");
    }

    const uint32_t n_tg64 = uint32_t((n_rows + 63) / 64);
    const int32_t n_cands = int32_t(n_tg64 * 4u);
    const size_t n_t16 = size_t((n_rows + 15) / 16);
    const size_t table_bytes = n_t16 * size_t(n_in / 64) * 320u;

    const size_t xh_bytes = align16(size_t(n_in) * sizeof(uint16_t));
    const size_t cand_bytes = align16(size_t(n_cands) * 8u);
    const size_t part_bytes = align16(size_t(n_tg64) * 8u);
    const size_t idx_bytes = align16(size_t(kScreenTopCand) * sizeof(int32_t));
    const size_t res_bytes = align16(size_t(kScreenTopCand) * sizeof(float));
    const size_t approx_bytes = align16(size_t(kScreenTopCand) * sizeof(float));
    const size_t needed_scratch = xh_bytes + cand_bytes + part_bytes + idx_bytes + res_bytes + approx_bytes;
    const size_t reserved_scratch = draft_head_screen_top1_scratch_bytes(n_rows);
    if (needed_scratch > reserved_scratch) {
        throw std::runtime_error("draft_head_screen_top1(metal): scratch layout exceeds reserved bytes");
    }

    uint8_t* const base = static_cast<uint8_t*>(scratch);
    void* const x_h = base;
    void* const cand_buf = base + xh_bytes;
    void* const part_buf = base + xh_bytes + cand_bytes;
    void* const cand_idx_buf = base + xh_bytes + cand_bytes + part_bytes;
    void* const res_logits_buf = base + xh_bytes + cand_bytes + part_bytes + idx_bytes;
    void* const cand_approx_buf = base + xh_bytes + cand_bytes + part_bytes + idx_bytes + res_bytes;

    const auto& src = metal_detail::draft_head_screen_source();
    const char* rescore_fn = rescore_kernel_name(fmt);
    const size_t head_res_bytes = (vocab_dev != nullptr && fmt == PlanarPackFormat::None)
                                      ? 0u
                                      : (size_t(head_no_full) * size_t(n_in / 256) * 210u);
    const size_t vocab_bytes = vocab_dev ? size_t(n_rows) * sizeof(int32_t) : 0u;
    const size_t xf_bytes = size_t(n_in) * sizeof(float);

    // Stage 0: x_f32 -> x_h
    dispatch_f32_to_half(x_f32, x_h, size_t(n_in), stream);

    // Stage 1: 2-bit screen + per-64-row softmax partition stats
    {
        ScreenScoreArgs a{};
        a.p[0] = screen;
        a.p[1] = x_h;
        a.p[2] = cand_buf;
        a.p[3] = part_buf;
        a.ni = n_in;
        a.n_rows = int32_t(n_rows);
        a.ncols = 1;
        a.n_cands = n_cands;
        a.head_scale = head_scale;

        if (__builtin_expect(metal_prof_any_active(), 0)) {
            metal_prof_hint(gpu::metal::ProfCat::DraftDs,
                            uint64_t(table_bytes + xh_bytes + cand_bytes + part_bytes),
                            2ULL * uint64_t(n_rows) * uint64_t(n_in));
        }
        const gpu::metal::Access modes[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[4] = {table_bytes, xh_bytes, cand_bytes, part_bytes};
        metal_detail::dispatch(kLibName, src, "poly_screen_rw_nax_g32_top1", a, stream,
                               {n_tg64, 1u, 1u}, 128u,
                               {a.p, 4u, true, nullptr, modes, sizes},
                               0u, /*fast_math=*/false);
    }

    // Stage 1.5: Top-128 shortlist + save approximate logits for softmax partition correction
    {
        ScreenSelectArgs a{};
        a.p[0] = cand_buf;
        a.p[1] = cand_idx_buf;
        a.p[2] = cand_approx_buf;
        a.n_cands = n_cands;
        a.k_cand = kScreenTopCand;
        a.ncols = 1;
        a.write_approx = 1;

        if (__builtin_expect(metal_prof_any_active(), 0)) {
            metal_prof_hint(gpu::metal::ProfCat::NormElem,
                            uint64_t(cand_bytes + idx_bytes + approx_bytes), 0ULL);
        }
        const gpu::metal::Access modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[3] = {cand_bytes, idx_bytes, approx_bytes};
        metal_detail::dispatch(kLibName, src, "poly_screen_select_topk_cand", a, stream,
                               {1u, 1u, 1u}, 256u,
                               {a.p, 3u, true, nullptr, modes, sizes},
                               0u, /*fast_math=*/false);
    }

    // Stage 2: Exact FP32 Q6_K rescore
    {
        ScreenRescoreArgs a{};
        a.p[0] = head_src;
        a.p[1] = x_f32;
        a.p[2] = cand_idx_buf;
        a.p[3] = res_logits_buf;
        a.p[4] = vocab_dev;
        a.ni = n_in;
        a.n_rows = int32_t(n_rows);
        a.head_no_full = int32_t(head_no_full);
        a.k_cand = kScreenTopCand;
        a.head_scale = head_scale;

        if (__builtin_expect(metal_prof_any_active(), 0)) {
            const uint64_t r_bytes = uint64_t(kScreenTopCand) * uint64_t(n_in / 256) * 210ULL;
            metal_prof_hint(gpu::metal::ProfCat::DraftDs,
                            r_bytes + uint64_t(xf_bytes + idx_bytes + res_bytes),
                            2ULL * uint64_t(kScreenTopCand) * uint64_t(n_in));
        }
        const gpu::metal::Access modes[5] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes[5] = {head_res_bytes, xf_bytes, idx_bytes, res_bytes, vocab_bytes};
        metal_detail::dispatch(kLibName, src, rescore_fn, a, stream,
                               {uint32_t(kScreenTopCand), 1u, 1u}, 64u,
                               {a.p, vocab_dev ? 5u : 4u, true, nullptr, modes, sizes},
                               0u, /*fast_math=*/false);
    }

    // Stage 3: Finalize exact top-1 + full-vocab softmax probability
    {
        ScreenFinalizeTop1Args a{};
        a.p[0] = cand_idx_buf;
        a.p[1] = res_logits_buf;
        a.p[2] = cand_approx_buf;
        a.p[3] = part_buf;
        a.p[4] = out_id;
        a.p[5] = out_logit;
        a.p[6] = out_prob;
        a.p[7] = vocab_dev;
        a.k_cand = kScreenTopCand;
        a.n_tg64 = int32_t(n_tg64);
        a.n_rows = int32_t(n_rows);

        if (__builtin_expect(metal_prof_any_active(), 0)) {
            metal_prof_hint(gpu::metal::ProfCat::NormElem,
                            uint64_t(idx_bytes + res_bytes + approx_bytes + part_bytes), 0ULL);
        }
        const gpu::metal::Access modes[8] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes[8] = {
            idx_bytes, res_bytes, approx_bytes, part_bytes,
            out_id ? sizeof(int32_t) : 0u,
            out_logit ? sizeof(float) : 0u,
            out_prob ? sizeof(float) : 0u,
            vocab_bytes};
        metal_detail::dispatch(kLibName, src, "poly_screen_finalize_top1", a, stream,
                               {1u, 1u, 1u}, 256u,
                               {a.p, 8u, true, nullptr, modes, sizes},
                               0u, /*fast_math=*/false);
    }
}

}  // namespace strata::poly
