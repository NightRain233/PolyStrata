// metal/poly_tests/gemm_swizzle_parity.cpp - Policy, compile-check, GPU numerical parity,
// Mmq::mul end-to-end, Metal ICB Graph capture/replay, and A-B-A benchmark for opt-in
// Apple10 Metal 4 MPP 2D Swizzle-M (GROUP_M=8) dense GEMM acceleration
// (STRATA_METAL_GEMM_SWIZZLE=1, strictly Default-OFF).
#include "test_utils.hpp"
#include "../src/poly/gemm_swizzle.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/quantized.hpp"
#include "mmq.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;

namespace {

constexpr const char* kAllSwizzlePipelines[] = {
    "poly_gemm_swiz_half_half_64_64_2",
    "poly_gemm_swiz_half_half_128_64_4",
    "poly_gemm_swiz_half_bfloat_64_64_2",
    "poly_gemm_swiz_half_bfloat_128_64_4",
    "poly_gemm_swiz_bfloat_bfloat_64_64_2",
    "poly_gemm_swiz_bfloat_bfloat_128_64_4",
    "poly_gemm_i8_row_swiz_64_64_2",
    "poly_gemm_i8_row_swiz_128_64_4",
};

constexpr uint32_t kAllSwizzleMinThreads[] = {
    64u, 128u, 64u, 128u, 64u, 128u, 64u, 128u,
};
static_assert(std::size(kAllSwizzlePipelines) == std::size(kAllSwizzleMinThreads));

struct GemmBaselineArgs {
    const void* p[3]{};
    int m = 0;
    int n = 0;
    int k = 0;
    int pad = 0;
};
static_assert(sizeof(GemmBaselineArgs) == 40);

struct GemmI8BaselineArgs {
    const void* p[5]{};
    int m = 0;
    int n = 0;
    int k = 0;
    int pad = 0;
};
static_assert(sizeof(GemmI8BaselineArgs) == 56);

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint16_t float_to_f16(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

uint16_t float_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return uint16_t((u + rounding_bias) >> 16);
}

std::vector<float> rand_values(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

std::vector<uint16_t> make_half_vec(size_t n, float scale, uint64_t seed, bool bf16) {
    std::vector<uint16_t> out(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float v = scale * (u0 + u1 - 1.0f);
        out[i] = bf16 ? float_to_bf16(v) : float_to_f16(v);
    }
    return out;
}

std::vector<int8_t> make_i8_vec(size_t n, uint64_t seed) {
    std::vector<int8_t> out(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const int v = int(splitmix64(st) % 255ULL) - 127;
        out[i] = static_cast<int8_t>(v);
    }
    return out;
}

std::vector<float> make_scale_vec(size_t n, uint64_t seed) {
    std::vector<float> out(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        out[i] = 0.002f + 0.015f * u;
    }
    return out;
}

void fill_device_half_chunked(Buffer& dst, size_t n_elems, float scale, uint64_t seed, bool bf16) {
    constexpr size_t kChunkElems = 2ULL << 20;  // 4 MiB host staging
    std::vector<uint16_t> chunk(std::min(n_elems, kChunkElems));
    uint64_t st = seed;
    size_t done = 0;
    while (done < n_elems) {
        const size_t cnt = std::min(chunk.size(), n_elems - done);
        for (size_t i = 0; i < cnt; ++i) {
            const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
            const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
            const float v = scale * (u0 + u1 - 1.0f);
            chunk[i] = bf16 ? float_to_bf16(v) : float_to_f16(v);
        }
        ck(g::memcpy_sync(static_cast<uint8_t*>(dst.ptr) + done * sizeof(uint16_t),
                          chunk.data(), cnt * sizeof(uint16_t), g::kHostToDevice));
        done += cnt;
    }
}

void fill_device_i8_chunked(Buffer& dst, size_t n_elems, uint64_t seed) {
    constexpr size_t kChunkElems = 4ULL << 20;  // 4 MiB host staging
    std::vector<int8_t> chunk(std::min(n_elems, kChunkElems));
    uint64_t st = seed;
    size_t done = 0;
    while (done < n_elems) {
        const size_t cnt = std::min(chunk.size(), n_elems - done);
        for (size_t i = 0; i < cnt; ++i) {
            chunk[i] = static_cast<int8_t>(int(splitmix64(st) % 255ULL) - 127);
        }
        ck(g::memcpy_sync(static_cast<uint8_t*>(dst.ptr) + done, chunk.data(), cnt, g::kHostToDevice));
        done += cnt;
    }
}

size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
    }
    return diffs;
}

int check_max_abs(const std::vector<float>& got, const std::vector<float>& ref,
                  const char* label, float tol, bool require_bit_exact = false) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t non_finite = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++non_finite;
            continue;
        }
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
    }
    const size_t bit_diffs = count_bit_diffs(got, ref);
    const bool ok = (non_finite == 0) && (max_abs <= tol) && (!require_bit_exact || bit_diffs == 0);
    std::printf("%s %s: non_finite=%zu max_abs=%.3e (tol=%.1e) bit_diffs=%zu\n",
                ok ? "PASS" : "FAIL", label, non_finite, max_abs, tol, bit_diffs);
    return ok ? 0 : 1;
}

int check_dense_accuracy(const std::vector<float>& got, const std::vector<float>& ref, const char* label,
                         double min_cos = 0.998, double max_rel_l2 = 0.025) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t non_finite = 0;
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++non_finite;
            continue;
        }
        const double gv = double(got[i]);
        const double rv = double(ref[i]);
        const double d = gv - rv;
        dot += gv * rv;
        ng += gv * gv;
        nr += rv * rv;
        nd += d * d;
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    const double rel_l2 = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    const bool ok = (non_finite == 0) && (cos_sim > min_cos) && (rel_l2 < max_rel_l2);
    std::printf("%s %s: non_finite=%zu cos=%.6f rel_l2=%.3f%% max_abs=%.4g\n",
                ok ? "PASS" : "FAIL", label, non_finite, cos_sim, rel_l2 * 100.0, max_abs);
    return ok ? 0 : 1;
}

void dispatch_baseline_gemm_128_64_4(const void* a, const void* b, float* y,
                                     int m, int n, int k, md::GemmSwizzlePrec prec, void* s) {
    const char* kname = (prec == md::GemmSwizzlePrec::F16)
        ? "poly_gemm_half_half_128_64_4"
        : (prec == md::GemmSwizzlePrec::F16_BF16 ? "poly_gemm_half_bfloat_128_64_4"
                                                 : "poly_gemm_bfloat_bfloat_128_64_4");
    GemmBaselineArgs g{};
    g.p[0] = a;
    g.p[1] = b;
    g.p[2] = y;
    g.m = m;
    g.n = n;
    g.k = k;
    g.pad = 0;
    const g::metal::Access modes[3] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
    const size_t sizes[3] = {2ULL * size_t(m) * size_t(k), 2ULL * size_t(k) * size_t(n), 4ULL * size_t(m) * size_t(n)};
    md::dispatch("poly_mm", md::mm_source(), kname, g, s,
                 {uint32_t((n + 63) / 64), uint32_t((m + 127) / 128), 1u}, 128u,
                 {g.p, 3, true, nullptr, modes, sizes});
}

void dispatch_baseline_i8_row_128_64_4(const void* x_i8, const void* w_i8,
                                       const void* xs, const void* ws, float* y,
                                       int m, int n, int k, void* s) {
    GemmI8BaselineArgs g{};
    g.p[0] = x_i8;
    g.p[1] = w_i8;
    g.p[2] = xs;
    g.p[3] = ws;
    g.p[4] = y;
    g.m = m;
    g.n = n;
    g.k = k;
    g.pad = 0;
    const g::metal::Access modes[5] = {
        g::metal::Access::R, g::metal::Access::R,
        g::metal::Access::R, g::metal::Access::R,
        g::metal::Access::W
    };
    const size_t sizes[5] = {
        size_t(m) * size_t(k), size_t(n) * size_t(k),
        sizeof(float) * size_t(m), sizeof(float) * size_t(n),
        sizeof(float) * size_t(m) * size_t(n)
    };
    md::dispatch("poly_mm", md::mm_source(), "poly_gemm_i8_row_128_64_4", g, s,
                 {uint32_t((n + 63) / 64), uint32_t((m + 127) / 128), 1u}, 128u,
                 {g.p, 5, true, nullptr, modes, sizes});
}

// 1) Policy & tile-selector unit checks (runs on Apple9 and Apple10 before any compile/dispatch).
int test_policy_and_tile_selector(bool is_a10, g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    const int env_swiz = md::parse_optional_bool_env("STRATA_METAL_GEMM_SWIZZLE");
    const size_t alloc_before = g::metal::current_allocated_bytes();

    // Default-OFF check (when env is unset or 0)
    if (env_swiz <= 0) {
        expect(!md::metal_gemm_swizzle_flag_on(), "default flag_on() must be false");
        expect(!md::metal_gemm_swizzle_enabled(), "default enabled() must be false");
        const g::metal::Access m3[3] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
        const size_t s3[3] = {0, 0, 0};
        const g::metal::Access m5[5] = {
            g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W
        };
        const size_t s5[5] = {0, 0, 0, 0, 0};
        expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 256, 256, 256, md::GemmSwizzlePrec::F16, s, m3, s3),
               "try_dispatch_gemm_swizzle must return false when default OFF");
        expect(!md::try_dispatch_gemm_i8_row_swizzle(nullptr, nullptr, nullptr, nullptr, nullptr, 256, 256, 256, s, m5, s5),
               "try_dispatch_gemm_i8_row_swizzle must return false when default OFF");
        expect(g::metal::current_allocated_bytes() == alloc_before,
               "default OFF must allocate 0 extra device bytes");
    }

    // override(0) -> always OFF
    md::metal_gemm_swizzle_set_override(0);
    expect(!md::metal_gemm_swizzle_flag_on(), "override(0) flag_on() must be false");
    expect(!md::metal_gemm_swizzle_enabled(), "override(0) enabled() must be false");

    // override(1) -> enabled on Apple10, fail-closed on non-Apple10
    md::metal_gemm_swizzle_set_override(1, /*force_non_a10=*/false);
    expect(md::metal_gemm_swizzle_flag_on(), "override(1) flag_on() must be true");
    if (is_a10) {
        expect(md::metal_gemm_swizzle_enabled(), "override(1) on Apple10 with optimize=true must be enabled");
        // Simulate non-Apple10 topology -> must fail closed
        md::MetalHwTopo fake_a9 = md::hw_topo();
        fake_a9.is_apple10 = false;
        fake_a9.gpu_gen = 16;
        md::set_hw_topo_override_for_test(&fake_a9);
        expect(!md::metal_gemm_swizzle_enabled(), "override(1) with non-Apple10 topo must fail closed");
        md::set_hw_topo_override_for_test(nullptr);
    } else {
        expect(!md::metal_gemm_swizzle_enabled(), "override(1) on non-Apple10 must fail closed");
        const g::metal::Access m3[3] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
        const size_t s3[3] = {0, 0, 0};
        const g::metal::Access m5[5] = {
            g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W
        };
        const size_t s5[5] = {0, 0, 0, 0, 0};
        expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 256, 256, 256, md::GemmSwizzlePrec::F16, s, m3, s3),
               "non-Apple10 try_dispatch_gemm_swizzle must fail closed");
        expect(!md::try_dispatch_gemm_i8_row_swizzle(nullptr, nullptr, nullptr, nullptr, nullptr, 256, 256, 256, s, m5, s5),
               "non-Apple10 try_dispatch_gemm_i8_row_swizzle must fail closed");
        expect(g::metal::current_allocated_bytes() == alloc_before,
               "non-Apple10 fail-closed must allocate 0 extra device bytes");
    }

    // gpu::metal::set_optimize(false) -> fail closed even with override(1)
    g::metal::set_optimize(false);
    expect(!md::metal_gemm_swizzle_enabled(), "set_optimize(false) must fail closed");
    g::metal::set_optimize(true);

    // Small-shape guards (m < 128, n < 128, k <= 0) and Auto saturation fallback must return false without touching pointers
    {
        md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
        const g::metal::Access m3[3] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
        const size_t s3[3] = {0, 0, 0};
        const g::metal::Access m5[5] = {
            g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W
        };
        const size_t s5[5] = {0, 0, 0, 0, 0};
        expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 64, 256, 256, md::GemmSwizzlePrec::F16, s, m3, s3),
               "m < 128 must return false");
        expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 256, 64, 256, md::GemmSwizzlePrec::F16, s, m3, s3),
               "n < 128 must return false");
        expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 256, 256, 0, md::GemmSwizzlePrec::F16, s, m3, s3),
               "k <= 0 must return false");
        expect(!md::try_dispatch_gemm_i8_row_swizzle(nullptr, nullptr, nullptr, nullptr, nullptr, 64, 256, 256, s, m5, s5),
               "i8 m < 128 must return false");
        expect(!md::try_dispatch_gemm_i8_row_swizzle(nullptr, nullptr, nullptr, nullptr, nullptr, 256, 64, 256, s, m5, s5),
               "i8 n < 128 must return false");
        expect(!md::try_dispatch_gemm_i8_row_swizzle(nullptr, nullptr, nullptr, nullptr, nullptr, 256, 256, 0, s, m5, s5),
               "i8 k <= 0 must return false");

        // Auto saturation fallback: small/under-saturated shapes must fall back to baseline
        expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 128, 128, 256, md::GemmSwizzlePrec::F16, s, m3, s3),
               "Auto (128,128,256) fp must fall back (return false)");
        expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 128, 256, 256, md::GemmSwizzlePrec::F16, s, m3, s3),
               "Auto (128,256,256) fp under-saturated must fall back (return false)");
        expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 1024, 128, 256, md::GemmSwizzlePrec::F16, s, m3, s3),
               "Auto (1024,128,256) fp n<=128 must fall back (return false)");
        expect(!md::try_dispatch_gemm_i8_row_swizzle(nullptr, nullptr, nullptr, nullptr, nullptr, 128, 128, 256, s, m5, s5),
               "Auto (128,128,256) i8 under-saturated must fall back (return false)");
        expect(!md::try_dispatch_gemm_i8_row_swizzle(nullptr, nullptr, nullptr, nullptr, nullptr, 128, 256, 256, s, m5, s5),
               "Auto (128,256,256) i8 under-saturated must fall back (return false)");

        if (is_a10) {
            md::MetalHwTopo fake_64c = md::hw_topo();
            fake_64c.gpu_cores = 64;
            md::set_hw_topo_override_for_test(&fake_64c);
            expect(!md::try_dispatch_gemm_swizzle(nullptr, nullptr, nullptr, 256, 512, 512, md::GemmSwizzlePrec::F16, s, m3, s3),
                   "Auto (256,512,512) fp on 64c (tgs=32 < min_tgs=128) must fall back");
            expect(!md::try_dispatch_gemm_i8_row_swizzle(nullptr, nullptr, nullptr, nullptr, nullptr, 256, 512, 512, s, m5, s5),
                   "Auto (256,512,512) i8 on 64c (tgs=32 < min_tgs=128) must fall back");
            md::set_hw_topo_override_for_test(nullptr);
        }
    }

    md::metal_gemm_swizzle_set_override(-1);

    // Pure unit checks on pick_gemm_swizzle_tile() across gpu_cores = 12, 20, 64 (FP and I8_row)
    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
    auto check_pick = [&](int m, int n, int k, int cores, bool is_i8,
                          int want_tm, int want_tn, int want_sg, const char* tag) {
        const auto ch = md::pick_gemm_swizzle_tile(m, n, k, cores, is_i8);
        if (ch.tm != want_tm || ch.tn != want_tn || ch.sg != want_sg || ch.group_m != 8) {
            std::printf("FAIL pick_tile %s (m=%d n=%d k=%d cores=%d i8=%d): got (%d,%d,%d,G=%d), want (%d,%d,%d,G=8)\n",
                        tag, m, n, k, cores, int(is_i8), ch.tm, ch.tn, ch.sg, ch.group_m, want_tm, want_tn, want_sg);
            ++bad;
        }
    };
    for (int cores : {12, 20, 64}) {
        check_pick(128, 128, 256, cores, false, 64, 64, 2, "fp_small_128x128x256");
        check_pick(1024, 8192, 2048, cores, false, 64, 64, 2, "fp_q4_1024_gate");
        check_pick(2048, 2048, 8192, cores, false, 128, 64, 4, "fp_q4_2048_out");

        // I8_row picks 128x64_sg4 whenever tgs_128_64 >= min_tgs, else 64x64_sg2
        check_pick(128, 128, 256, cores, true, 64, 64, 2, "i8_small_128x128x256");
        check_pick(1024, 8192, 2048, cores, true, 128, 64, 4, "i8_q4_1024_gate");
        check_pick(2048, 2048, 2048, cores, true, 128, 64, 4, "i8_q4_2048_sq");
        check_pick(2048, 2048, 8192, cores, true, 128, 64, 4, "i8_q4_2048_out");
        check_pick(4096, 4096, 4096, cores, true, 128, 64, 4, "i8_q4_4096_sq");
    }
    check_pick(4096, 4096, 4096, 12, false, 64, 64, 2, "fp_q4_4096_sq_12c");
    check_pick(4096, 4096, 4096, 20, false, 128, 64, 4, "fp_q4_4096_sq_20c");
    check_pick(4096, 4096, 4096, 64, false, 128, 64, 4, "fp_q4_4096_sq_64c");
    check_pick(2048, 2048, 2048, 12, false, 64, 64, 2, "fp_q4_2048_sq_12c");
    check_pick(2048, 2048, 2048, 20, false, 128, 64, 4, "fp_q4_2048_sq_20c");
    check_pick(2048, 2048, 2048, 64, false, 128, 64, 4, "fp_q4_2048_sq_64c");
    check_pick(512, 512, 8192, 12, false, 128, 64, 4, "fp_tgs32_k8192_12c");
    check_pick(512, 512, 8192, 20, false, 64, 64, 2, "fp_tgs32_k8192_20c");
    check_pick(512, 512, 8192, 64, false, 64, 64, 2, "fp_tgs32_k8192_64c");
    check_pick(512, 512, 2048, 12, true, 128, 64, 4, "i8_tgs32_k2048_12c");
    check_pick(512, 512, 2048, 20, true, 64, 64, 2, "i8_tgs32_k2048_20c");
    check_pick(512, 512, 2048, 64, true, 64, 64, 2, "i8_tgs32_k2048_64c");

    // Tile override checks
    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Tile64x64Sg2);
    check_pick(4096, 4096, 8192, 64, false, 64, 64, 2, "override_fp_64x64_sg2");
    check_pick(4096, 4096, 4096, 64, true, 64, 64, 2, "override_i8_64x64_sg2");
    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Tile128x64Sg4);
    check_pick(128, 128, 256, 12, false, 128, 64, 4, "override_fp_128x64_sg4");
    check_pick(128, 128, 256, 12, true, 128, 64, 4, "override_i8_128x64_sg4");
    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);

    if (bad == 0) {
        std::printf("PASS policy & tile selector checks (is_a10=%d, env=%d)\n", is_a10 ? 1 : 0, env_swiz);
    }
    return bad;
}

// 2) Compile check for all 8 pipelines in poly_gemm_swiz.
int test_compile_all_pipelines() {
    int bad = 0;
    const auto& src = md::gemm_swizzle_source();
    for (size_t i = 0; i < std::size(kAllSwizzlePipelines); ++i) {
        std::string err;
        auto* pso = g::metal::pipeline("poly_gemm_swiz", src.c_str(), kAllSwizzlePipelines[i], err);
        if (!pso) {
            std::printf("FAIL compile %s: %s\n", kAllSwizzlePipelines[i], err.c_str());
            ++bad;
            continue;
        }
        const uint32_t max_th = g::metal::max_threads(pso);
        if (max_th < kAllSwizzleMinThreads[i]) {
            std::printf("FAIL occupancy %s: max_threads=%u < %u\n",
                        kAllSwizzlePipelines[i], max_th, kAllSwizzleMinThreads[i]);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu poly_gemm_swiz pipelines compiled\n",
                    std::size(kAllSwizzlePipelines), std::size(kAllSwizzlePipelines));
    }
    return bad;
}

// 3a) GPU numerical parity for poly_gemm_swiz (F16, F16_BF16, BF16) on both tiles.
int test_gemm_swizzle_fp_parity(g::Stream s) {
    int bad = 0;
    struct Shape { int m, n, k; const char* tag; };
    const Shape shapes[] = {
        {128, 128, 256, "128x128x256"},
        {131, 197, 256, "131x197x256(odd)"},
        {513, 771, 512, "513x771x512(odd)"},
        {576, 640, 512, "576x640x512(gm9)"},
        {1024, 1024, 1024, "1024x1024x1024"},
    };
    struct PrecCase {
        md::GemmPrec gp;
        md::GemmSwizzlePrec sp;
        bool a_bf16;
        bool b_bf16;
        const char* name;
    };
    const PrecCase precs[] = {
        {md::GemmPrec::F16,      md::GemmSwizzlePrec::F16,      false, false, "F16"},
        {md::GemmPrec::F16_BF16, md::GemmSwizzlePrec::F16_BF16, false, true,  "F16_BF16"},
        {md::GemmPrec::BF16,     md::GemmSwizzlePrec::BF16,     true,  true,  "BF16"},
    };

    for (const auto& sh : shapes) {
        const size_t y_elems = size_t(sh.m) * size_t(sh.n);
        const size_t y_bytes = y_elems * sizeof(float);
        const size_t a_bytes = size_t(sh.m) * size_t(sh.k) * sizeof(uint16_t);
        const size_t b_bytes = size_t(sh.n) * size_t(sh.k) * sizeof(uint16_t);
        const g::metal::Access modes[3] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
        const size_t sizes[3] = {a_bytes, b_bytes, y_bytes};

        Buffer dA(a_bytes), dB(b_bytes), dY(y_bytes);
        for (const auto& pc : precs) {
            const uint64_t seed_base = 0x5100ULL + uint64_t(sh.m) * 131ULL + uint64_t(sh.n) * 17ULL + uint64_t(pc.sp) * 7ULL;
            auto hA = make_half_vec(size_t(sh.m) * size_t(sh.k), 0.25f, seed_base, pc.a_bf16);
            auto hB = make_half_vec(size_t(sh.n) * size_t(sh.k), 0.25f, seed_base + 1ULL, pc.b_bf16);
            dA.put(hA.data(), a_bytes);
            dB.put(hB.data(), b_bytes);

            // Baseline via mm_gemm_ex (swizzle OFF)
            md::metal_gemm_swizzle_set_override(0);
            ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
            if (!md::mm_gemm_ex(dA.ptr, dB.ptr, dY.as(), sh.m, sh.n, sh.k, pc.gp, s)) {
                std::printf("FAIL fp_parity %s %s: baseline mm_gemm_ex returned false\n", pc.name, sh.tag);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto base_mm = dY.read(y_elems);

            // Direct baseline poly_gemm_<TA>_<TB>_128_64_4 for bit-exactness check on identical tile
            ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
            dispatch_baseline_gemm_128_64_4(dA.ptr, dB.ptr, dY.as(), sh.m, sh.n, sh.k, pc.sp, s);
            ck(g::stream_synchronize(s));
            auto base_128 = dY.read(y_elems);

            // Swizzle ON: verify Auto saturation fallback vs saturated Auto dispatch, and both explicit tiles
            md::metal_gemm_swizzle_set_override(1);
            if (sh.m == 128 && sh.n == 128) {
                md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
                if (md::try_dispatch_gemm_swizzle(dA.ptr, dB.ptr, dY.as(), sh.m, sh.n, sh.k, pc.sp, s, modes, sizes)) {
                    std::printf("FAIL fp_parity %s %s: Auto should fall back (return false)\n", pc.name, sh.tag);
                    ++bad;
                }
            } else if (sh.m == 1024 && sh.n == 1024) {
                md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
                ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
                if (!md::try_dispatch_gemm_swizzle(dA.ptr, dB.ptr, dY.as(), sh.m, sh.n, sh.k, pc.sp, s, modes, sizes)) {
                    std::printf("FAIL fp_parity %s %s: Auto saturated dispatch returned false\n", pc.name, sh.tag);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto got_auto = dY.read(y_elems);
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "fp_swiz %s %s auto vs mm_base", pc.name, sh.tag);
                    bad += check_max_abs(got_auto, base_mm, lbl, 1e-3f, /*require_bit_exact=*/false);
                }
            }
            for (auto tile : {md::GemmSwizzleTile::Tile64x64Sg2, md::GemmSwizzleTile::Tile128x64Sg4}) {
                const char* tname = (tile == md::GemmSwizzleTile::Tile64x64Sg2) ? "64x64_sg2" : "128x64_sg4";
                md::metal_gemm_swizzle_set_tile_override(tile);

                ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
                if (!md::mm_gemm_ex(dA.ptr, dB.ptr, dY.as(), sh.m, sh.n, sh.k, pc.gp, s)) {
                    std::printf("FAIL fp_parity %s %s %s: swizzle mm_gemm_ex returned false\n", pc.name, sh.tag, tname);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got_mm = dY.read(y_elems);

                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "fp_swiz %s %s %s vs mm_base", pc.name, sh.tag, tname);
                bad += check_max_abs(got_mm, base_mm, lbl, 1e-3f, /*require_bit_exact=*/false);

                if (tile == md::GemmSwizzleTile::Tile128x64Sg4) {
                    std::snprintf(lbl, sizeof(lbl), "fp_swiz %s %s 128x64_sg4 bit-exact vs poly_gemm_128_64_4", pc.name, sh.tag);
                    bad += check_max_abs(got_mm, base_128, lbl, 0.0f, /*require_bit_exact=*/true);
                }

                // Direct try_dispatch_gemm_swizzle must match mm_gemm_ex hook bit-exact
                ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
                if (!md::try_dispatch_gemm_swizzle(dA.ptr, dB.ptr, dY.as(), sh.m, sh.n, sh.k, pc.sp, s, modes, sizes)) {
                    std::printf("FAIL fp_parity %s %s %s: direct try_dispatch returned false\n", pc.name, sh.tag, tname);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got_dir = dY.read(y_elems);
                std::snprintf(lbl, sizeof(lbl), "fp_swiz %s %s %s hook==direct", pc.name, sh.tag, tname);
                bad += check_max_abs(got_mm, got_dir, lbl, 0.0f, /*require_bit_exact=*/true);
            }
        }
    }

    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
    md::metal_gemm_swizzle_set_override(-1);
    return bad;
}

// 3b) GPU numerical parity for poly_gemm_i8_row_swiz on both tiles vs CPU exact ref and baseline 128x64_sg4.
int test_gemm_swizzle_i8_parity(g::Stream s) {
    int bad = 0;
    struct Shape { int m, n, k; const char* tag; };
    const Shape shapes[] = {
        {128, 128, 256, "128x128x256"},
        {131, 197, 256, "131x197x256(odd)"},
        {513, 771, 512, "513x771x512(odd)"},
        {576, 640, 512, "576x640x512(gm9)"},
        {1024, 1024, 1024, "1024x1024x1024"},
    };

    for (const auto& sh : shapes) {
        const size_t a_bytes = size_t(sh.m) * size_t(sh.k);
        const size_t b_bytes = size_t(sh.n) * size_t(sh.k);
        const size_t as_bytes = size_t(sh.m) * sizeof(float);
        const size_t bs_bytes = size_t(sh.n) * sizeof(float);
        const size_t y_elems = size_t(sh.m) * size_t(sh.n);
        const size_t y_bytes = y_elems * sizeof(float);

        const uint64_t seed = 0x6200ULL + uint64_t(sh.m) * 97ULL + uint64_t(sh.n) * 31ULL;
        auto hA = make_i8_vec(a_bytes, seed);
        auto hB = make_i8_vec(b_bytes, seed + 1ULL);
        auto hAs = make_scale_vec(size_t(sh.m), seed + 2ULL);
        auto hBs = make_scale_vec(size_t(sh.n), seed + 3ULL);

        Buffer dA(a_bytes), dB(b_bytes), dAs(as_bytes), dBs(bs_bytes), dY(y_bytes);
        dA.put(hA.data(), a_bytes);
        dB.put(hB.data(), b_bytes);
        dAs.put(hAs.data(), as_bytes);
        dBs.put(hBs.data(), bs_bytes);

        const g::metal::Access modes[5] = {
            g::metal::Access::R, g::metal::Access::R,
            g::metal::Access::R, g::metal::Access::R,
            g::metal::Access::W
        };
        const size_t sizes[5] = {a_bytes, b_bytes, as_bytes, bs_bytes, y_bytes};

        // Baseline poly_gemm_i8_row_128_64_4
        ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
        dispatch_baseline_i8_row_128_64_4(dA.ptr, dB.ptr, dAs.ptr, dBs.ptr, dY.as(), sh.m, sh.n, sh.k, s);
        ck(g::stream_synchronize(s));
        auto base_128 = dY.read(y_elems);

        // CPU exact int32 reference (full for <= 576x640, sampled 32 rows for 1024x1024)
        const int row_step = (sh.m > 600) ? 32 : 1;
        std::vector<int> check_rows;
        for (int r = 0; r < sh.m; r += row_step) check_rows.push_back(r);
        if (check_rows.back() != sh.m - 1) check_rows.push_back(sh.m - 1);
        std::vector<float> cpu_ref_rows(check_rows.size() * size_t(sh.n));
        for (size_t ri = 0; ri < check_rows.size(); ++ri) {
            const int r = check_rows[ri];
            const int8_t* ar = hA.data() + size_t(r) * size_t(sh.k);
            const float sr = hAs[size_t(r)];
            for (int f = 0; f < sh.n; ++f) {
                const int8_t* bf = hB.data() + size_t(f) * size_t(sh.k);
                int32_t acc = 0;
                for (int kk = 0; kk < sh.k; ++kk) acc += int32_t(ar[kk]) * int32_t(bf[kk]);
                cpu_ref_rows[ri * size_t(sh.n) + size_t(f)] = float(acc) * (sr * hBs[size_t(f)]);
            }
        }

        md::metal_gemm_swizzle_set_override(1);
        if (sh.m == 128 && sh.n == 128) {
            md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
            if (md::try_dispatch_gemm_i8_row_swizzle(dA.ptr, dB.ptr, dAs.ptr, dBs.ptr, dY.as(),
                                                     sh.m, sh.n, sh.k, s, modes, sizes)) {
                std::printf("FAIL i8_parity %s: Auto should fall back (return false)\n", sh.tag);
                ++bad;
            }
        } else if (sh.m == 1024 && sh.n == 1024) {
            md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
            ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
            if (!md::try_dispatch_gemm_i8_row_swizzle(dA.ptr, dB.ptr, dAs.ptr, dBs.ptr, dY.as(),
                                                      sh.m, sh.n, sh.k, s, modes, sizes)) {
                std::printf("FAIL i8_parity %s: Auto saturated dispatch returned false\n", sh.tag);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                auto got_auto = dY.read(y_elems);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "i8_swiz %s auto vs base_128_64_4", sh.tag);
                bad += check_max_abs(got_auto, base_128, lbl, 0.0f, /*require_bit_exact=*/true);
            }
        }
        for (auto tile : {md::GemmSwizzleTile::Tile64x64Sg2, md::GemmSwizzleTile::Tile128x64Sg4}) {
            const char* tname = (tile == md::GemmSwizzleTile::Tile64x64Sg2) ? "64x64_sg2" : "128x64_sg4";
            md::metal_gemm_swizzle_set_tile_override(tile);

            ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
            if (!md::try_dispatch_gemm_i8_row_swizzle(dA.ptr, dB.ptr, dAs.ptr, dBs.ptr, dY.as(),
                                                      sh.m, sh.n, sh.k, s, modes, sizes)) {
                std::printf("FAIL i8_parity %s %s: try_dispatch returned false\n", sh.tag, tname);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = dY.read(y_elems);

            // Check against CPU exact int32 reference
            std::vector<float> got_rows(check_rows.size() * size_t(sh.n));
            for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                const int r = check_rows[ri];
                std::memcpy(got_rows.data() + ri * size_t(sh.n),
                            got.data() + size_t(r) * size_t(sh.n),
                            size_t(sh.n) * sizeof(float));
            }
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "i8_swiz %s %s vs cpu_ref", sh.tag, tname);
            bad += check_max_abs(got_rows, cpu_ref_rows, lbl, 1e-4f, /*require_bit_exact=*/false);

            // Bit-exact vs baseline 128x64_sg4
            std::snprintf(lbl, sizeof(lbl), "i8_swiz %s %s vs base_128_64_4", sh.tag, tname);
            const bool exact = (tile == md::GemmSwizzleTile::Tile128x64Sg4);
            bad += check_max_abs(got, base_128, lbl, exact ? 0.0f : 1e-4f, exact);
        }
    }

    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
    md::metal_gemm_swizzle_set_override(-1);
    return bad;
}

struct QuantMatrix {
    int type = 0;
    int nr = 0;
    int nc = 0;
    std::vector<uint8_t> packed;
    std::vector<float> dwf;
};

QuantMatrix make_quant_matrix(int type, int nr, int nc, uint64_t seed) {
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f, seed);
    const size_t wb = k::native_mmvq_weight_bytes(type, nc, nr);
    std::vector<uint8_t> packed(wb);
    std::vector<float> imp(size_t(nc), 1.0f);
    ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, nr, nc, imp.data());
    std::vector<float> dwf(wf.size());
    ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), int64_t(dwf.size()));
    return {type, nr, nc, std::move(packed), std::move(dwf)};
}

std::vector<float> cpu_ref_quant(const std::vector<float>& dwf, const std::vector<float>& x, int m, int n, int kk) {
    std::vector<float> xh(x.size());
    for (size_t i = 0; i < x.size(); ++i) xh[i] = float(_Float16(x[i]));
    std::vector<float> ref(size_t(m) * size_t(n));
    for (int r = 0; r < m; ++r) {
        const float* xr = xh.data() + size_t(r) * size_t(kk);
        for (int o = 0; o < n; ++o) {
            const float* wo = dwf.data() + size_t(o) * size_t(kk);
            double sum = 0.0;
            for (int i = 0; i < kk; ++i) sum += double(wo[i]) * double(xr[i]);
            ref[size_t(r) * size_t(n) + size_t(o)] = float(sum);
        }
    }
    return ref;
}

// 3c) End-to-end Mmq::mul hook parity with STRATA_METAL_DENSE_I8=2 (row mode) and FP16 path.
int test_mmq_mul_e2e_parity(g::Stream s) {
    int bad = 0;
    p::Mmq mmq;
    struct Case { int type; int m, n, k; const char* tag; };
    const Case cases[] = {
        {8,  512, 1024, 512, "Q8_0_512x1024x512"},     // tgs_64_64 = 128 >= min_tgs on 12/20/64c (Auto active)
        {12, 512, 1024, 512, "Q4_K_512x1024x512"},     // tgs_64_64 = 128 >= min_tgs on 12/20/64c (Auto active)
        {8,  193, 384,  512, "Q8_0_193x384x512(odd)"}, // explicit tile override exercises odd swizzle bounds
        {12, 193, 384,  512, "Q4_K_193x384x512(odd)"},
    };

    for (const auto& c : cases) {
        const uint64_t seed = 0x7300ULL + uint64_t(c.type) * 19ULL + uint64_t(c.m) * 37ULL;
        const auto x = rand_values(size_t(c.m) * size_t(c.k), 0.6f, seed);
        auto qm = make_quant_matrix(c.type, c.n, c.k, seed + 1ULL);
        auto ref = cpu_ref_quant(qm.dwf, x, c.m, c.n, c.k);

        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(c.m, c.k));
        Buffer dy(size_t(c.m) * size_t(c.n) * sizeof(float));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, c.type, c.k, c.k, c.m, s);
        ck(g::stream_synchronize(s));

        // Dense INT8 row mode (mode = 2)
        md::set_dense_i8_mode(2, /*force_non_a10=*/false, /*min_n=*/1, /*min_k=*/512, /*max_k=*/0);
        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);

        // Swizzle OFF baseline
        md::metal_gemm_swizzle_set_override(0);
        ck(g::memset_async(dy.ptr, 0xFF, size_t(c.m) * size_t(c.n) * sizeof(float), s));
        mmq.mul(dw.ptr, c.type, c.n, c.k, 0, 1, qx.ptr, nullptr, nullptr, c.m, c.m, dy.as(), c.n, s);
        ck(g::stream_synchronize(s));
        auto base_i8 = dy.read(size_t(c.m) * size_t(c.n));

        // Swizzle ON (Auto, Tile64x64Sg2, Tile128x64Sg4)
        md::metal_gemm_swizzle_set_override(1);
        for (auto tile : {md::GemmSwizzleTile::Auto, md::GemmSwizzleTile::Tile64x64Sg2, md::GemmSwizzleTile::Tile128x64Sg4}) {
            const char* tname = (tile == md::GemmSwizzleTile::Auto) ? "auto"
                              : (tile == md::GemmSwizzleTile::Tile64x64Sg2 ? "64x64_sg2" : "128x64_sg4");
            md::metal_gemm_swizzle_set_tile_override(tile);
            ck(g::memset_async(dy.ptr, 0xFF, size_t(c.m) * size_t(c.n) * sizeof(float), s));
            mmq.mul(dw.ptr, c.type, c.n, c.k, 0, 1, qx.ptr, nullptr, nullptr, c.m, c.m, dy.as(), c.n, s);
            ck(g::stream_synchronize(s));
            auto got_i8 = dy.read(size_t(c.m) * size_t(c.n));

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "Mmq::mul_i8_row %s %s bit-exact vs swiz=0", c.tag, tname);
            bad += check_max_abs(got_i8, base_i8, lbl, 0.0f, /*require_bit_exact=*/true);
            if (tile == md::GemmSwizzleTile::Auto) {
                std::snprintf(lbl, sizeof(lbl), "Mmq::mul_i8_row %s auto vs cpu_ref", c.tag);
                bad += check_dense_accuracy(got_i8, ref, lbl);
            }
        }

        // Verify explicit DenseI8RowTile override is not bypassed
        md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::T64x64);
        ck(g::memset_async(dy.ptr, 0xFF, size_t(c.m) * size_t(c.n) * sizeof(float), s));
        mmq.mul(dw.ptr, c.type, c.n, c.k, 0, 1, qx.ptr, nullptr, nullptr, c.m, c.m, dy.as(), c.n, s);
        ck(g::stream_synchronize(s));
        auto got_explicit_tile = dy.read(size_t(c.m) * size_t(c.n));
        {
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "Mmq::mul_i8_row %s explicit_tile_override", c.tag);
            bad += check_max_abs(got_explicit_tile, base_i8, lbl, 0.0f, /*require_bit_exact=*/true);
        }
        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);

        // Also exercise FP16 Mmq::mul -> mm_gemm -> mm_gemm_ex -> swizzle hook on saturated shape (Auto + explicit tile)
        if (c.type == 8 && c.m == 512) {
            md::set_dense_i8_mode(0);
            md::metal_gemm_swizzle_set_override(0);
            ck(g::memset_async(dy.ptr, 0xFF, size_t(c.m) * size_t(c.n) * sizeof(float), s));
            mmq.mul(dw.ptr, c.type, c.n, c.k, 0, 1, qx.ptr, nullptr, nullptr, c.m, c.m, dy.as(), c.n, s);
            ck(g::stream_synchronize(s));
            auto base_fp16 = dy.read(size_t(c.m) * size_t(c.n));

            md::metal_gemm_swizzle_set_override(1);
            for (auto tile : {md::GemmSwizzleTile::Auto, md::GemmSwizzleTile::Tile64x64Sg2}) {
                const char* tname = (tile == md::GemmSwizzleTile::Auto) ? "auto" : "64x64_sg2";
                md::metal_gemm_swizzle_set_tile_override(tile);
                ck(g::memset_async(dy.ptr, 0xFF, size_t(c.m) * size_t(c.n) * sizeof(float), s));
                mmq.mul(dw.ptr, c.type, c.n, c.k, 0, 1, qx.ptr, nullptr, nullptr, c.m, c.m, dy.as(), c.n, s);
                ck(g::stream_synchronize(s));
                auto got_fp16 = dy.read(size_t(c.m) * size_t(c.n));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "Mmq::mul_fp16 %s %s vs swiz0", c.tag, tname);
                bad += check_max_abs(got_fp16, base_fp16, lbl, 1e-3f);
            }
        }
    }

    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::set_dense_i8_mode(-1);
    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
    md::metal_gemm_swizzle_set_override(-1);
    return bad;
}

// 4) Metal ICB Graph capture & 3x bitwise-identical replay for both poly_gemm_swiz and poly_gemm_i8_row_swiz.
int test_icb_graph_replay(g::Stream s) {
    int bad = 0;
    const int M = 576, N = 640, K = 512;  // gm = 9 (non-multiple of GROUP_M=8)
    const size_t y_elems = size_t(M) * size_t(N);
    const size_t y_bytes = y_elems * sizeof(float);

    md::metal_gemm_swizzle_set_override(1);

    // 4a) poly_gemm_swiz via mm_gemm_ex (F16 and BF16, both tiles)
    {
        const size_t a_bytes = size_t(M) * size_t(K) * sizeof(uint16_t);
        const size_t b_bytes = size_t(N) * size_t(K) * sizeof(uint16_t);
        Buffer dA(a_bytes), dB(b_bytes), dY(y_bytes);

        for (auto gp : {md::GemmPrec::F16, md::GemmPrec::BF16}) {
            const bool bf = (gp == md::GemmPrec::BF16);
            auto hA = make_half_vec(size_t(M) * size_t(K), 0.25f, bf ? 0x8100ULL : 0x8000ULL, bf);
            auto hB = make_half_vec(size_t(N) * size_t(K), 0.25f, bf ? 0x8101ULL : 0x8001ULL, bf);
            dA.put(hA.data(), a_bytes);
            dB.put(hB.data(), b_bytes);

            for (auto tile : {md::GemmSwizzleTile::Tile64x64Sg2, md::GemmSwizzleTile::Tile128x64Sg4}) {
                const char* tname = (tile == md::GemmSwizzleTile::Tile64x64Sg2) ? "64x64_sg2" : "128x64_sg4";
                md::metal_gemm_swizzle_set_tile_override(tile);

                ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
                if (!md::mm_gemm_ex(dA.ptr, dB.ptr, dY.as(), M, N, K, gp, s)) {
                    std::printf("FAIL ICB fp %s %s: eager failed\n", bf ? "BF16" : "F16", tname);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto eager = dY.read(y_elems);

                ck(g::begin_capture(s));
                const bool cap_ok = md::mm_gemm_ex(dA.ptr, dB.ptr, dY.as(), M, N, K, gp, s);
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                if (!cap_ok) {
                    g::graph_destroy(gr);
                    std::printf("FAIL ICB fp %s %s: capture failed\n", bf ? "BF16" : "F16", tname);
                    ++bad;
                    continue;
                }
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto got = dY.read(y_elems);
                    if (std::memcmp(got.data(), eager.data(), y_bytes) != 0) {
                        std::printf("FAIL ICB fp %s %s rep=%d: not bitwise identical to eager\n",
                                    bf ? "BF16" : "F16", tname, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    // 4b) poly_gemm_i8_row_swiz via try_dispatch_gemm_i8_row_swizzle (both tiles)
    {
        const size_t a_bytes = size_t(M) * size_t(K);
        const size_t b_bytes = size_t(N) * size_t(K);
        const size_t as_bytes = size_t(M) * sizeof(float);
        const size_t bs_bytes = size_t(N) * sizeof(float);
        auto hA = make_i8_vec(a_bytes, 0x8200ULL);
        auto hB = make_i8_vec(b_bytes, 0x8201ULL);
        auto hAs = make_scale_vec(size_t(M), 0x8202ULL);
        auto hBs = make_scale_vec(size_t(N), 0x8203ULL);
        Buffer dA(a_bytes), dB(b_bytes), dAs(as_bytes), dBs(bs_bytes), dY(y_bytes);
        dA.put(hA.data(), a_bytes);
        dB.put(hB.data(), b_bytes);
        dAs.put(hAs.data(), as_bytes);
        dBs.put(hBs.data(), bs_bytes);

        const g::metal::Access modes[5] = {
            g::metal::Access::R, g::metal::Access::R,
            g::metal::Access::R, g::metal::Access::R,
            g::metal::Access::W
        };
        const size_t sizes[5] = {a_bytes, b_bytes, as_bytes, bs_bytes, y_bytes};

        for (auto tile : {md::GemmSwizzleTile::Tile64x64Sg2, md::GemmSwizzleTile::Tile128x64Sg4}) {
            const char* tname = (tile == md::GemmSwizzleTile::Tile64x64Sg2) ? "64x64_sg2" : "128x64_sg4";
            md::metal_gemm_swizzle_set_tile_override(tile);

            ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
            if (!md::try_dispatch_gemm_i8_row_swizzle(dA.ptr, dB.ptr, dAs.ptr, dBs.ptr, dY.as(),
                                                      M, N, K, s, modes, sizes)) {
                std::printf("FAIL ICB i8 %s: eager failed\n", tname);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto eager = dY.read(y_elems);

            ck(g::begin_capture(s));
            const bool cap_ok = md::try_dispatch_gemm_i8_row_swizzle(
                dA.ptr, dB.ptr, dAs.ptr, dBs.ptr, dY.as(), M, N, K, s, modes, sizes);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL ICB i8 %s: capture failed\n", tname);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                ck(g::memset_async(dY.ptr, 0xFF, y_bytes, s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                auto got = dY.read(y_elems);
                if (std::memcmp(got.data(), eager.data(), y_bytes) != 0) {
                    std::printf("FAIL ICB i8 %s rep=%d: not bitwise identical to eager\n", tname, rep);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
    md::metal_gemm_swizzle_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Metal ICB Graph capture & 3x bitwise-identical replay (F16, BF16, I8_row; 64x64_sg2 & 128x64_sg4)\n");
    }
    return bad;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return (v.size() & 1u) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

double peak_rss_mib() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return double(ru.ru_maxrss) / (1024.0 * 1024.0);
}

// 5) Optional --bench: 5-round forward/backward interleaved A-B-A (peak RSS < 350 MiB).
void run_bench(g::Stream s) {
    struct BenchShape { const char* name; int m, n, k; int iters; };
    const BenchShape shapes[] = {
        {"q4_1024_gate", 1024, 8192, 2048, 8},
        {"q4_2048_sq",   2048, 2048, 2048, 12},
        {"q4_2048_out",  2048, 2048, 8192, 6},
        {"q4_4096_sq",   4096, 4096, 4096, 4},
    };
    constexpr int kRounds = 5;
    constexpr int kVariants = 4;  // 0=base, 1=swiz_auto, 2=swiz_64, 3=swiz_128

    std::printf("\n=== Swizzle-M GEMM A-B-A Benchmark (5 rounds fwd+bwd interleaved, gpu_cores=%d) ===\n",
                md::hw_topo().gpu_cores);
    std::printf("%-13s %-6s | %8s %8s %8s %8s | %7s %7s %7s | auto_tile\n",
                "shape", "prec", "base_TF", "auto_TF", "t64_TF", "t128_TF", "auto/b", "t64/b", "t128/b");

    // FP16 and BF16 via mm_gemm_ex
    for (auto gp : {md::GemmPrec::F16, md::GemmPrec::BF16}) {
        const bool bf = (gp == md::GemmPrec::BF16);
        const char* pname = bf ? "BF16" : "FP16";
        for (const auto& sh : shapes) {
            const size_t a_elems = size_t(sh.m) * size_t(sh.k);
            const size_t b_elems = size_t(sh.n) * size_t(sh.k);
            const size_t y_bytes = size_t(sh.m) * size_t(sh.n) * sizeof(float);
            Buffer dA(a_elems * sizeof(uint16_t));
            Buffer dB(b_elems * sizeof(uint16_t));
            Buffer dY(y_bytes);
            fill_device_half_chunked(dA, a_elems, 0.25f, 0x9000ULL + uint64_t(sh.m), bf);
            fill_device_half_chunked(dB, b_elems, 0.25f, 0x9001ULL + uint64_t(sh.n), bf);

            auto run_variant = [&](int v, int iters) -> double {
                if (v == 0) {
                    md::metal_gemm_swizzle_set_override(0);
                    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
                } else {
                    md::metal_gemm_swizzle_set_override(1);
                    md::metal_gemm_swizzle_set_tile_override(
                        v == 1 ? md::GemmSwizzleTile::Auto
                               : (v == 2 ? md::GemmSwizzleTile::Tile64x64Sg2
                                         : md::GemmSwizzleTile::Tile128x64Sg4));
                }
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    md::mm_gemm_ex(dA.ptr, dB.ptr, dY.as(), sh.m, sh.n, sh.k, gp, s);
                }
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
            };

            // Warmup all variants
            for (int v = 0; v < kVariants; ++v) run_variant(v, 2);

            std::vector<double> samples[kVariants];
            for (int r = 0; r < kRounds; ++r) {
                for (int v = 0; v < kVariants; ++v) samples[v].push_back(run_variant(v, sh.iters));
                for (int v = kVariants - 1; v >= 0; --v) samples[v].push_back(run_variant(v, sh.iters));
            }
            const double flops = 2.0 * double(sh.m) * double(sh.n) * double(sh.k);
            double tf[kVariants]{};
            for (int v = 0; v < kVariants; ++v) {
                const double med_ms = median_of(samples[v]);
                tf[v] = (med_ms > 0.0) ? ((flops / (med_ms * 1e-3)) / 1e12) : 0.0;
            }
            md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
            const auto ch = md::pick_gemm_swizzle_tile(sh.m, sh.n, sh.k, md::hw_topo().gpu_cores, /*is_i8=*/false);
            std::printf("%-13s %-6s | %8.2f %8.2f %8.2f %8.2f | %6.2fx %6.2fx %6.2fx | %dx%d_sg%d\n",
                        sh.name, pname, tf[0], tf[1], tf[2], tf[3],
                        tf[1] / tf[0], tf[2] / tf[0], tf[3] / tf[0], ch.tm, ch.tn, ch.sg);
        }
    }

    // I8_row: baseline poly_gemm_i8_row_128_64_4 vs try_dispatch_gemm_i8_row_swizzle
    for (const auto& sh : shapes) {
        const size_t a_bytes = size_t(sh.m) * size_t(sh.k);
        const size_t b_bytes = size_t(sh.n) * size_t(sh.k);
        const size_t as_bytes = size_t(sh.m) * sizeof(float);
        const size_t bs_bytes = size_t(sh.n) * sizeof(float);
        const size_t y_bytes = size_t(sh.m) * size_t(sh.n) * sizeof(float);
        Buffer dA(a_bytes), dB(b_bytes), dAs(as_bytes), dBs(bs_bytes), dY(y_bytes);
        fill_device_i8_chunked(dA, a_bytes, 0x9100ULL + uint64_t(sh.m));
        fill_device_i8_chunked(dB, b_bytes, 0x9101ULL + uint64_t(sh.n));
        auto hAs = make_scale_vec(size_t(sh.m), 0x9102ULL);
        auto hBs = make_scale_vec(size_t(sh.n), 0x9103ULL);
        dAs.put(hAs.data(), as_bytes);
        dBs.put(hBs.data(), bs_bytes);

        const g::metal::Access modes[5] = {
            g::metal::Access::R, g::metal::Access::R,
            g::metal::Access::R, g::metal::Access::R,
            g::metal::Access::W
        };
        const size_t sizes[5] = {a_bytes, b_bytes, as_bytes, bs_bytes, y_bytes};

        auto run_variant = [&](int v, int iters) -> double {
            if (v == 0) {
                md::metal_gemm_swizzle_set_override(0);
                md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
            } else {
                md::metal_gemm_swizzle_set_override(1);
                md::metal_gemm_swizzle_set_tile_override(
                    v == 1 ? md::GemmSwizzleTile::Auto
                           : (v == 2 ? md::GemmSwizzleTile::Tile64x64Sg2
                                     : md::GemmSwizzleTile::Tile128x64Sg4));
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                if (v == 0) {
                    dispatch_baseline_i8_row_128_64_4(dA.ptr, dB.ptr, dAs.ptr, dBs.ptr, dY.as(), sh.m, sh.n, sh.k, s);
                } else {
                    md::try_dispatch_gemm_i8_row_swizzle(dA.ptr, dB.ptr, dAs.ptr, dBs.ptr, dY.as(),
                                                         sh.m, sh.n, sh.k, s, modes, sizes);
                }
            }
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
        };

        for (int v = 0; v < kVariants; ++v) run_variant(v, 2);

        std::vector<double> samples[kVariants];
        for (int r = 0; r < kRounds; ++r) {
            for (int v = 0; v < kVariants; ++v) samples[v].push_back(run_variant(v, sh.iters));
            for (int v = kVariants - 1; v >= 0; --v) samples[v].push_back(run_variant(v, sh.iters));
        }
        const double flops = 2.0 * double(sh.m) * double(sh.n) * double(sh.k);
        double tf[kVariants]{};
        for (int v = 0; v < kVariants; ++v) {
            const double med_ms = median_of(samples[v]);
            tf[v] = (med_ms > 0.0) ? ((flops / (med_ms * 1e-3)) / 1e12) : 0.0;
        }
        md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
        const auto ch = md::pick_gemm_swizzle_tile(sh.m, sh.n, sh.k, md::hw_topo().gpu_cores, /*is_i8=*/true);
        std::printf("%-13s %-6s | %8.2f %8.2f %8.2f %8.2f | %6.2fx %6.2fx %6.2fx | %dx%d_sg%d\n",
                    sh.name, "I8_row", tf[0], tf[1], tf[2], tf[3],
                    tf[1] / tf[0], tf[2] / tf[0], tf[3] / tf[0], ch.tm, ch.tn, ch.sg);
    }

    md::metal_gemm_swizzle_set_tile_override(md::GemmSwizzleTile::Auto);
    md::metal_gemm_swizzle_set_override(-1);
    std::printf("Peak RSS: %.1f MiB\n", peak_rss_mib());
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);

    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    const bool is_a10 = md::is_apple10();
    std::printf("poly_gemm_swizzle_parity: device=%s arch=%s is_apple10=%d gpu_cores=%d mm_backend=%s\n",
                prop.name, prop.gcnArchName, is_a10 ? 1 : 0, md::hw_topo().gpu_cores, md::mm_backend_name());

    int bad = 0;
    bad += test_policy_and_tile_selector(is_a10, s);

    if (!is_a10) {
        if (md::mm_backend() == md::MmBackend::Metal4Mpp) {
            bad += test_compile_all_pipelines();
        }
        std::printf("SKIP Apple10 GPU parity & ICB tests on non-Apple10 device (policy verified)\n");
    } else {
        bad += test_compile_all_pipelines();
        if (bad == 0) {
            bad += test_gemm_swizzle_fp_parity(s);
            bad += test_gemm_swizzle_i8_parity(s);
            bad += test_mmq_mul_e2e_parity(s);
            bad += test_icb_graph_replay(s);
            if (do_bench && bad == 0) {
                run_bench(s);
            }
        }
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    std::printf("poly_gemm_swizzle_parity: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
