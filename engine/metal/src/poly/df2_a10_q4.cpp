// metal/src/poly/df2_a10_q4.cpp - Apple10 Metal 4 Planar Q4_0 DFlash2 GEMM pipelines & dispatchers.
// Compiled lazily ONLY when df2_a10_q4 is enabled (via hardware tier defaults or test override)
// on Apple10 + optimize, so Q8_0 drafters and non-Apple10 GPUs pay zero extra JIT cost.
#include "df2_a10_q4.hpp"
#include "df2_a10_q4_msl.hpp"
#include "df2_batch_a10.hpp"
#include "dflash2_a10_test.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_mpp.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::poly::metal_detail {
namespace {

constexpr const char* kDf2A10Q4LibName = "poly_dflash2_a10_q4";
constexpr const char* kDf2A10Q4Pipelines[] = {
    "df2_a10_q4_32_k4",
    "df2_a10_q4_16_k4",
    "df2_a10_q4_16_k8",
    "df2_a10_q4_16_k2",
    "df2_a10_q4_16_k2_sk",
    "df2_a10_q4_16_k4_sk",
    "df2_a10_q4_16_k8_sk",
    "df2_a10_q4_ctx_32_32_k4",
};
constexpr const char* kDf2A10Q4Tm64Pipeline = "df2_a10_q4_ctx_64_32_k4";

std::atomic<int> g_override_df2_a10_q4{-1};
std::atomic<int> g_override_df2_q4_occ_route{-1};
std::atomic<bool> g_df2_a10_q4_tm64_probed{false};

struct Df2A10Q4Args {
    const void* x_h = nullptr;    // half[ncols, ni]
    const void* w_q[3]{};         // uint8_t[no[j], ni >> 1]
    const void* w_d[3]{};         // half[no[j], ni >> 5]
    void* y[3]{};                 // float[ncols, no[j]]
    void* part_sk = nullptr;      // coherent(device) float[kDf2A10MaxSkTiles, sk, 16 * 16]
    void* tile_arrive = nullptr;  // atomic_uint[kDf2A10MaxSkTiles]
    uint32_t no[4]{};
    uint32_t tile_off[4]{};       // prefix sum of ceil(no[j] / TN); tile_off[n_mats] == grid.x
    int32_t ni = 0;
    int32_t ncols = 0;
    int32_t n_mats = 1;
    int32_t sk = 1;
};
static_assert(sizeof(Df2A10Q4Args) == 144);

struct Df2A10Q4Cfg {
    int tn = 16;
    int k_sg = 2;
    int sk = 1;
};

bool df2_a10_q4_flag_on() noexcept {
    const int ov = g_override_df2_a10_q4.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    if (metal_force_m3_enabled()) return false;
    return metal_tier_defaults_now().df2_a10_q4;
}

bool df2_a10_q4_tm64_flag_on_impl() noexcept {
    return strata::poly::metal_muse_batch_df2_enabled();
}

const std::string& df2_a10_q4_source_impl() {
    static const std::string src(kDf2A10Q4MslSource);
    return src;
}

bool df2_a10_q4_tm64_pipeline_ready() noexcept {
    if (metal_force_m3_enabled() || !hw_topo().is_apple10) return false;
    static const bool ok = [] {
        g_df2_a10_q4_tm64_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const auto& src = df2_a10_q4_source_impl();
            return pipeline(kDf2A10Q4LibName, src.c_str(), kDf2A10Q4Tm64Pipeline, err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool df2_a10_q4_pipelines_ready() noexcept {
    if (metal_force_m3_enabled() || !hw_topo().is_apple10) return false;
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = df2_a10_q4_source_impl();
            for (const char* k : kDf2A10Q4Pipelines) {
                if (!pipeline(kDf2A10Q4LibName, src.c_str(), k, err)) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

Df2A10Q4Cfg select_df2_a10_q4_cfg(int n_in, int total_rows, uint32_t total_tiles_16) noexcept {
    if (total_rows >= 10240 && (n_in % (32 * 4)) == 0) return {32, 4, 1};
    if (total_rows >= 4096 && (n_in % (32 * 4)) == 0) return {16, 4, 1};
    if (total_tiles_16 <= kDf2A10MaxSkTiles) {
        if (total_rows <= 2048 && n_in >= 8192 && 4u <= kDf2A10MaxSk && (n_in % (32 * 4 * 4)) == 0) {
            return {16, 4, 4};
        }
        if (total_rows <= 2048 && n_in >= 2048 && 2u <= kDf2A10MaxSk && (n_in % (32 * 8 * 2)) == 0) {
            return {16, 8, 2};
        }
    }
    if (total_rows <= 3072 && (n_in % (32 * 8)) == 0) return {16, 8, 1};
    if ((n_in % (32 * 4)) == 0) return {16, 4, 1};
    return {16, 2, 1};
}

bool valid_df2_a10_q4_cfg(int tn, int k_sg, int sk) noexcept {
    if (sk < 1 || sk > int(kDf2A10MaxSk)) return false;
    if (sk == 1) {
        return (tn == 32 && k_sg == 4) || (tn == 16 && (k_sg == 2 || k_sg == 4 || k_sg == 8));
    }
    return tn == 16 && (k_sg == 2 || k_sg == 4 || k_sg == 8);
}

bool dispatch_df2_a10_q4_cfg(const void* const* w_q, const void* const* w_d, const void* x_h,
                             float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                             int tn, int k_sg, int sk, void* stream) {
    if (!df2_a10_q4_enabled_impl()) return false;
    if (!w_q || !w_d || !x_h || !ys || !n_outs) return false;
    if (n_mats < 1 || n_mats > 3 || ncols < 4 || ncols > 16 || n_in <= 0) return false;
    if (!valid_df2_a10_q4_cfg(tn, k_sg, sk)) return false;
    if ((n_in % (32 * k_sg * sk)) != 0) return false;

    const int nb = n_in >> 5;
    Df2A10Q4Args a{};
    a.x_h = x_h;
    a.ni = n_in;
    a.ncols = ncols;
    a.n_mats = n_mats;
    a.sk = sk;
    a.tile_off[0] = 0u;

    const void* ptrs[12]{};
    gpu::metal::Access modes[12]{};
    size_t sizes[12]{};
    size_t nres = 0;

    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(n_in) * 2u;

    uint64_t total_w_bytes = 0;
    uint64_t total_rows = 0;
    for (int j = 0; j < n_mats; ++j) {
        if (!w_q[j] || !w_d[j] || !ys[j] || n_outs[j] <= 0) return false;
        a.w_q[j] = w_q[j];
        a.w_d[j] = w_d[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tn - 1) / tn);

        const size_t q_b = size_t(n_outs[j]) * size_t(n_in >> 1);
        const size_t d_b = size_t(n_outs[j]) * size_t(nb) * 2u;
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * 4u;
        ptrs[nres] = w_q[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = q_b;
        ptrs[nres] = w_d[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = d_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_w_bytes += q_b + d_b;
        total_rows += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    if (sk > 1) {
        if (total_tiles > kDf2A10MaxSkTiles) return false;
        void* ps = nullptr;
        void* ar = nullptr;
        if (!df2_a10_ensure_sk_scratch(stream, &ps, &ar) || !ps || !ar) return false;
        a.part_sk = ps;
        a.tile_arrive = ar;
        ptrs[nres] = ps;
        modes[nres] = gpu::metal::Access::RW;
        sizes[nres++] = kDf2A10PartSkBytes;
        ptrs[nres] = ar;
        modes[nres] = gpu::metal::Access::RW;
        sizes[nres++] = kDf2A10ArriveBytes;
    }

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                      2ULL * uint64_t(ncols) * total_rows * uint64_t(n_in));
    }

    char kname[48];
    std::snprintf(kname, sizeof kname, "df2_a10_q4_%d_k%d%s", tn, k_sg, (sk > 1) ? "_sk" : "");
    dispatch(kDf2A10Q4LibName, df2_a10_q4_source_impl(), kname, a, stream,
             {total_tiles, uint32_t(sk), 1u}, uint32_t(k_sg * 32),
             {ptrs, nres, true, nullptr, modes, sizes});
    return true;
}

}  // namespace

bool df2_a10_q4_enabled_impl() noexcept {
    if (!df2_a10_q4_flag_on()) return false;
    if (!hw_topo().is_apple10 || !gpu::metal::optimize() ||
        !df2_a10_flag_is_on() || !coop_k4()) {
        return false;
    }
    return df2_a10_q4_pipelines_ready();
}

int df2_q4_occ_route_mode_impl() noexcept {
    const int ov = g_override_df2_q4_occ_route.load(std::memory_order_relaxed);
    if (ov >= 0) return (ov == 1 || ov == 2) ? ov : 0;
    if (metal_force_m3_enabled()) return 0;
    const int def = metal_tier_defaults_now().df2_q4_occ_route;
    return (def == 1 || def == 2) ? def : 0;
}

bool dispatch_df2_a10_q4(const void* const* w_q, const void* const* w_d, const void* x_h,
                         float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                         void* stream) {
    if (!n_outs || n_mats < 1 || n_mats > 3 || ncols < 4 || ncols > 16) return false;
    int total_rows = 0;
    uint32_t total_tiles_16 = 0u;
    for (int j = 0; j < n_mats; ++j) {
        if (n_outs[j] <= 0) return false;
        total_rows += n_outs[j];
        total_tiles_16 += uint32_t((n_outs[j] + 15) / 16);
    }
    const Df2A10Q4Cfg cfg = select_df2_a10_q4_cfg(n_in, total_rows, total_tiles_16);
    return dispatch_df2_a10_q4_cfg(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols,
                                   cfg.tn, cfg.k_sg, cfg.sk, stream);
}

bool dispatch_df2_a10_q4_ctx(const void* const* w_q, const void* const* w_d, const void* x_h,
                             float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                             void* stream, int tm_override) {
    if (!df2_a10_q4_enabled_impl()) return false;
    if (!w_q || !w_d || !x_h || !ys || !n_outs) return false;
    if (n_mats < 1 || n_mats > 3 || ncols < 17 || n_in < 128 || (n_in % 128) != 0) return false;
    if (tm_override != 0 && tm_override != 32 && tm_override != 64) return false;

    const int nb = n_in >> 5;
    Df2A10Q4Args a{};
    a.x_h = x_h;
    a.ni = n_in;
    a.ncols = ncols;
    a.n_mats = n_mats;
    a.sk = 1;
    a.tile_off[0] = 0u;

    const void* ptrs[10]{};
    gpu::metal::Access modes[10]{};
    size_t sizes[10]{};
    size_t nres = 0;

    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(n_in) * 2u;

    uint64_t total_w_bytes = 0;
    uint64_t total_rows = 0;
    for (int j = 0; j < n_mats; ++j) {
        if (!w_q[j] || !w_d[j] || !ys[j] || n_outs[j] <= 0) return false;
        a.w_q[j] = w_q[j];
        a.w_d[j] = w_d[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + 31) / 32);

        const size_t q_b = size_t(n_outs[j]) * size_t(n_in >> 1);
        const size_t d_b = size_t(n_outs[j]) * size_t(nb) * 2u;
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * 4u;
        ptrs[nres] = w_q[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = q_b;
        ptrs[nres] = w_d[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = d_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_w_bytes += q_b + d_b;
        total_rows += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                      2ULL * uint64_t(ncols) * total_rows * uint64_t(n_in));
    }

    bool all_wq_aligned16 = true;
    for (int j = 0; j < n_mats; ++j) {
        if ((reinterpret_cast<uintptr_t>(w_q[j]) & 15ULL) != 0ULL) all_wq_aligned16 = false;
    }
    bool want_tm64 =
        (tm_override == 64) ||
        (tm_override == 0 && ncols >= 49 && df2_a10_q4_tm64_flag_on_impl());
    if (tm_override == 0 && want_tm64) {
        const int occ_mode = df2_q4_occ_route_mode_impl();
        if (occ_mode > 0) {
            const uint64_t cores = uint64_t(std::max(hw_topo().gpu_cores, 1));
            const uint64_t min_tgs = cores * uint64_t(occ_mode == 2 ? 4u : 2u);
            const uint64_t tgs_tm64 = uint64_t(total_tiles) * uint64_t((ncols + 63) / 64);
            if (tgs_tm64 < min_tgs) want_tm64 = false;
        }
    }
    const bool use_tm64 = all_wq_aligned16 && want_tm64 && df2_a10_q4_tm64_pipeline_ready();
    const char* kname = use_tm64 ? kDf2A10Q4Tm64Pipeline : "df2_a10_q4_ctx_32_32_k4";
    const uint32_t grid_y = use_tm64 ? uint32_t((ncols + 63) / 64) : uint32_t((ncols + 31) / 32);
    dispatch(kDf2A10Q4LibName, df2_a10_q4_source_impl(), kname, a, stream,
             {total_tiles, grid_y, 1u}, 128u,
             {ptrs, nres, true, nullptr, modes, sizes});
    return true;
}

// ============================================================================
// Public test hooks declared in dflash2_a10_test.hpp
// ============================================================================

const std::string& df2_a10_q4_source() {
    return df2_a10_q4_source_impl();
}

bool df2_a10_q4_enabled() noexcept {
    return df2_a10_q4_enabled_impl();
}

void df2_a10_q4_set_override(int v) noexcept {
    g_override_df2_a10_q4.store(v, std::memory_order_relaxed);
}

bool df2_a10_q4_compile_all_pipelines() noexcept {
    return df2_a10_q4_pipelines_ready();
}

bool df2_a10_q4_tm64_flag_on() noexcept {
    return df2_a10_q4_tm64_flag_on_impl();
}

bool df2_a10_q4_tm64_pipeline_probed() noexcept {
    return g_df2_a10_q4_tm64_probed.load(std::memory_order_acquire);
}

int df2_q4_occ_route_mode() noexcept {
    return df2_q4_occ_route_mode_impl();
}

void df2_q4_occ_route_set_override(int v) noexcept {
    g_override_df2_q4_occ_route.store(v, std::memory_order_relaxed);
}

bool df2_a10_gemm_q4(const void* const* w_q, const void* const* w_d, const void* x_h,
                     float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                     void* stream) {
    return dispatch_df2_a10_q4(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols, stream);
}

bool df2_a10_gemm_q4_ctx(const void* const* w_q, const void* const* w_d, const void* x_h,
                         float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                         int tm_override, void* stream) {
    return dispatch_df2_a10_q4_ctx(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols, stream, tm_override);
}

}  // namespace strata::poly::metal_detail
