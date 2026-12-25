// metal/src/poly/gemm_swizzle.cpp - Opt-in Apple10 Metal 4 MPP 2D Swizzle-M (GROUP_M=8)
// dense GEMM dispatch and tile selection (STRATA_METAL_GEMM_SWIZZLE=1, default OFF).
#include "gemm_swizzle.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_mpp.hpp"
#include "quantized.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly::metal_detail {
namespace {

constexpr const char* kLibName = "poly_gemm_swiz";
constexpr int kGroupM = 8;

struct GemmSwizArgs {
    const void* p[3]{};
    int m = 0;
    int n = 0;
    int k = 0;
    int group_m = kGroupM;
};
static_assert(sizeof(GemmSwizArgs) == 40);

struct GemmI8SwizArgs {
    const void* p[5]{};
    int m = 0;
    int n = 0;
    int k = 0;
    int group_m = kGroupM;
};
static_assert(sizeof(GemmI8SwizArgs) == 56);

std::atomic<int> g_override_mode{-1};
std::atomic<bool> g_override_force{false};
std::atomic<int> g_tile_override{int(GemmSwizzleTile::Auto)};

bool gemm_swizzle_env_on() noexcept {
    static const int env = parse_optional_bool_env("STRATA_METAL_GEMM_SWIZZLE");
    return env > 0;
}

bool gemm_swizzle_ready() noexcept {
    if (metal_force_m3_enabled()) return false;
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = gemm_swizzle_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), name, err);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_gemm_swiz_half_half_64_64_2", 64u) &&
                   ok_p("poly_gemm_swiz_half_half_128_64_4", 128u) &&
                   ok_p("poly_gemm_swiz_half_bfloat_64_64_2", 64u) &&
                   ok_p("poly_gemm_swiz_half_bfloat_128_64_4", 128u) &&
                   ok_p("poly_gemm_swiz_bfloat_bfloat_64_64_2", 64u) &&
                   ok_p("poly_gemm_swiz_bfloat_bfloat_128_64_4", 128u) &&
                   ok_p("poly_gemm_i8_row_swiz_64_64_2", 64u) &&
                   ok_p("poly_gemm_i8_row_swiz_128_64_4", 128u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

const char* gemm_swizzle_kernel_name(GemmSwizzlePrec prec, const GemmSwizzleChoice& ch) noexcept {
    const bool is_128 = (ch.tm == 128 && ch.tn == 64 && ch.sg == 4);
    const bool is_64 = (ch.tm == 64 && ch.tn == 64 && ch.sg == 2);
    if (!is_128 && !is_64) return nullptr;
    switch (prec) {
    case GemmSwizzlePrec::F16:
        return is_128 ? "poly_gemm_swiz_half_half_128_64_4" : "poly_gemm_swiz_half_half_64_64_2";
    case GemmSwizzlePrec::F16_BF16:
        return is_128 ? "poly_gemm_swiz_half_bfloat_128_64_4" : "poly_gemm_swiz_half_bfloat_64_64_2";
    case GemmSwizzlePrec::BF16:
        return is_128 ? "poly_gemm_swiz_bfloat_bfloat_128_64_4" : "poly_gemm_swiz_bfloat_bfloat_64_64_2";
    }
    return nullptr;
}

const char* gemm_i8_row_swizzle_kernel_name(const GemmSwizzleChoice& ch) noexcept {
    if (ch.tm == 128 && ch.tn == 64 && ch.sg == 4) return "poly_gemm_i8_row_swiz_128_64_4";
    if (ch.tm == 64 && ch.tn == 64 && ch.sg == 2) return "poly_gemm_i8_row_swiz_64_64_2";
    return nullptr;
}

}  // namespace

const std::string& gemm_swizzle_source() {
    static const std::string src = read_source(STRATA_POLY_GEMM_SWIZZLE_SOURCE);
    return src;
}

bool metal_gemm_swizzle_flag_on() noexcept {
    const int ov = g_override_mode.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return gemm_swizzle_env_on();
}

bool metal_gemm_swizzle_enabled() noexcept {
    if (!metal_gemm_swizzle_flag_on()) return false;
    const int ov = g_override_mode.load(std::memory_order_acquire);
    const bool force = (ov > 0) && g_override_force.load(std::memory_order_acquire);
    if (!is_apple10() && !force) return false;
    if (!gpu::metal::optimize()) return false;
    if (!coop_k4()) return false;
    return gemm_swizzle_ready();
}

void metal_gemm_swizzle_set_override(int mode, bool force_non_a10) noexcept {
    g_override_force.store(force_non_a10, std::memory_order_release);
    g_override_mode.store(mode, std::memory_order_release);
}

void metal_gemm_swizzle_set_tile_override(GemmSwizzleTile tile) noexcept {
    g_tile_override.store(int(tile), std::memory_order_release);
}

GemmSwizzleChoice pick_gemm_swizzle_tile(int m, int n, int k, int gpu_cores, bool is_i8) noexcept {
    const auto ov = static_cast<GemmSwizzleTile>(g_tile_override.load(std::memory_order_acquire));
    if (ov == GemmSwizzleTile::Tile64x64Sg2) return {64, 64, 2, kGroupM};
    if (ov == GemmSwizzleTile::Tile128x64Sg4) return {128, 64, 4, kGroupM};
    const uint64_t min_tgs = topo_gemm_min_tgs(gpu_cores);
    const uint64_t um = m > 0 ? uint64_t(m) : 0ULL;
    const uint64_t un = n > 0 ? uint64_t(n) : 0ULL;
    const uint64_t tgs_128_64 = ((um + 127ULL) / 128ULL) * ((un + 63ULL) / 64ULL);
    if (tgs_128_64 >= min_tgs && (is_i8 || k > 4096 || (gpu_cores >= 20 && m >= 2048 && n >= 2048))) {
        return {128, 64, 4, kGroupM};
    }
    return {64, 64, 2, kGroupM};
}

bool try_dispatch_gemm_swizzle(const void* a, const void* b, float* y,
                               int m, int n, int k, GemmSwizzlePrec prec,
                               void* stream,
                               const gpu::metal::Access modes[3],
                               const size_t sizes[3]) {
    if (m < 128 || n < 128 || k <= 0 || !metal_gemm_swizzle_enabled()) return false;
    const auto tile_ov = static_cast<GemmSwizzleTile>(g_tile_override.load(std::memory_order_acquire));
    const int gpu_cores = hw_topo().gpu_cores;
    if (tile_ov == GemmSwizzleTile::Auto) {
        if (n <= 128) return false;
        const uint64_t tgs_64_64 = ((uint64_t(m) + 63ULL) / 64ULL) * ((uint64_t(n) + 63ULL) / 64ULL);
        if (tgs_64_64 < topo_gemm_min_tgs(gpu_cores)) return false;
    }
    const GemmSwizzleChoice ch = pick_gemm_swizzle_tile(m, n, k, gpu_cores, /*is_i8=*/false);
    const char* kname = gemm_swizzle_kernel_name(prec, ch);
    if (!kname) return false;
    GemmSwizArgs args{};
    args.p[0] = a;
    args.p[1] = b;
    args.p[2] = y;
    args.m = m;
    args.n = n;
    args.k = k;
    args.group_m = ch.group_m;
    const uint32_t gx = uint32_t((uint64_t(n) + uint64_t(ch.tn) - 1ULL) / uint64_t(ch.tn));
    const uint32_t gy = uint32_t((uint64_t(m) + uint64_t(ch.tm) - 1ULL) / uint64_t(ch.tm));
    dispatch(kLibName, gemm_swizzle_source(), kname, args, stream, {gx, gy, 1u}, uint32_t(ch.sg * 32),
             {args.p, 3, true, nullptr, modes, sizes});
    return true;
}

bool try_dispatch_gemm_i8_row_swizzle(const void* x_i8, const void* w_i8,
                                      const void* xs, const void* ws, float* y,
                                      int m, int n, int k, void* stream,
                                      const gpu::metal::Access modes[5],
                                      const size_t sizes[5]) {
    if (m < 128 || n < 128 || k <= 0 || !metal_gemm_swizzle_enabled()) return false;
    const auto tile_ov = static_cast<GemmSwizzleTile>(g_tile_override.load(std::memory_order_acquire));
    const int gpu_cores = hw_topo().gpu_cores;
    if (tile_ov == GemmSwizzleTile::Auto) {
        const uint64_t tgs_64_64 = ((uint64_t(m) + 63ULL) / 64ULL) * ((uint64_t(n) + 63ULL) / 64ULL);
        if (tgs_64_64 < topo_gemm_min_tgs(gpu_cores)) return false;
    }
    const GemmSwizzleChoice ch = pick_gemm_swizzle_tile(m, n, k, gpu_cores, /*is_i8=*/true);
    const char* kname = gemm_i8_row_swizzle_kernel_name(ch);
    if (!kname) return false;
    GemmI8SwizArgs args{};
    args.p[0] = x_i8;
    args.p[1] = w_i8;
    args.p[2] = xs;
    args.p[3] = ws;
    args.p[4] = y;
    args.m = m;
    args.n = n;
    args.k = k;
    args.group_m = ch.group_m;
    const uint32_t gx = uint32_t((uint64_t(n) + uint64_t(ch.tn) - 1ULL) / uint64_t(ch.tn));
    const uint32_t gy = uint32_t((uint64_t(m) + uint64_t(ch.tm) - 1ULL) / uint64_t(ch.tm));
    dispatch(kLibName, gemm_swizzle_source(), kname, args, stream, {gx, gy, 1u}, uint32_t(ch.sg * 32),
             {args.p, 5, true, nullptr, modes, sizes});
    return true;
}

}  // namespace strata::poly::metal_detail
