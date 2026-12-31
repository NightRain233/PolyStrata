// metal/poly_tests/df2_a10_q4_planar_parity.cpp - Unit, CPU repack, GPU parity (all 9 kernels),
// outlier/canary/determinism, Metal ICB replay, fail-closed rollback, and synthetic E2E tests for
// Apple10 Zero-VRAM TileQ4_0_N16_K128 Planar TK=64 0x6400 DFlash-2 GEMM & Fused Gate+Up+SwiGLU.
#include "test_utils.hpp"
#include "df2_a10_q4.hpp"
#include "df2_a10_q4_planar.hpp"
#include "dflash2_a10_test.hpp"
#include "dflash2_poly.hpp"
#include "hw_topo.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace q = strata::quant;

namespace {

static_assert(sizeof(md::TileQ4_0_N16_K128) == 1152u, "TileQ4_0_N16_K128 must be 1,152 B");
static_assert(sizeof(md::TileQ4_0_N16_K128) == 16ULL * 4ULL * 18ULL,
              "TileQ4_0_N16_K128 must add strictly 0 B extra persistent VRAM vs Q4_0");
static_assert(md::df2_q4_planar_mat_bytes(6656, 6656) == 6656ULL * (6656ULL / 32ULL) * 18ULL,
              "Muse hidden matrix must be 0 B overhead");
static_assert(md::df2_q4_planar_mat_bytes(19968, 6656) == 19968ULL * (6656ULL / 32ULL) * 18ULL,
              "Muse FFN matrix must be 0 B overhead");

constexpr uint32_t kF32CanaryBits = 0xA5A55A5Au;
constexpr uint16_t kF16CanaryBits = 0xBEEFu;
constexpr int kCanaryRows = 4;

struct ResetOverrides {
    ~ResetOverrides() {
        md::set_metal_df2_a10_q4_planar_for_test(-1);
        md::df2_a10_q4_set_override(-1);
        md::df2_a10_set_override(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }
};

md::MetalHwTopo make_topo(bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_gib) {
    md::MetalHwTopo t{};
    t.is_apple10 = is_a10;
    t.is_apple11 = is_a11;
    t.gpu_gen = gen;
    t.gpu_cores = cores;
    t.host_ram_bytes = ram_gib << 30;
    return t;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64u);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = uint32_t(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Reference implementation matching df2_bf16_to_q4_row in dflash2.metal verbatim.
void ref_bf16_to_q4_row(const uint16_t* bf16, int64_t rows, int64_t cols,
                        std::vector<uint8_t>& w_q, std::vector<uint16_t>& w_d) {
    const size_t n_blk_total = static_cast<size_t>((rows * cols) / 32);
    w_q.assign(n_blk_total * 16ULL, 0u);
    w_d.assign(n_blk_total, 0u);
    for (size_t b = 0; b < n_blk_total; ++b) {
        const uint16_t* s = bf16 + b * 32ULL;
        float v[32];
        float amax = 0.0f;
        float mx = 0.0f;
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16_to_f32(s[i]);
            const float av = std::fabs(v[i]);
            if (av > amax) {
                amax = av;
                mx = v[i];
            }
        }
        const float d = mx / -8.0f;
        w_d[b] = q::fp32_to_fp16(d);
        const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* qs = w_q.data() + b * 16ULL;
        for (int i = 0; i < 16; ++i) {
            const float f0 = v[i] * inv + 8.5f;
            const float f1 = v[i + 16] * inv + 8.5f;
            const int q0 = std::isnan(f0) ? 0 : static_cast<int>(std::clamp(f0, 0.0f, 15.0f));
            const int q1 = std::isnan(f1) ? 0 : static_cast<int>(std::clamp(f1, 0.0f, 15.0f));
            qs[i] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

// Scalar inverse decoder for TileQ4_0_N16_K128 returning both raw nibble and FP16-rounded weight.
void decode_tile_q4_n16_elem(const md::TileQ4_0_N16_K128* tiles, int ni, int row, int k,
                             uint16_t& d_bits_out, int& nib_out, float& f16w_out) noexcept {
    const size_t n_t = static_cast<size_t>(ni / 128);
    const size_t g_idx = static_cast<size_t>(row / 16);
    const size_t r_in = static_cast<size_t>(row & 15);
    const size_t t = static_cast<size_t>(k / 128);
    const size_t k_in = static_cast<size_t>(k & 127);

    const md::TileQ4_0_N16_K128& tile = tiles[g_idx * n_t + t];
    const size_t np = r_in & 7u;
    const size_t side = r_in >> 3u;
    const size_t blk = k_in >> 5u;
    const size_t j32 = k_in & 31u;
    const size_t hi = j32 >> 4u;
    const size_t j16 = j32 & 15u;
    const size_t q_idx = j16 >> 2u;
    const size_t b_in4 = j16 & 3u;
    const size_t slot = q_idx * 8u + np;

    const uint32_t s_word = tile.scales[np][side * 2u + (blk >> 1u)];
    d_bits_out = static_cast<uint16_t>((blk & 1u) ? (s_word >> 16u) : (s_word & 0xFFFFu));

    const uint32_t (&chunk)[32][4] = (blk < 2u) ? tile.qs_c0 : tile.qs_c1;
    const uint32_t word = chunk[slot][side * 2u + (blk & 1u)];
    static constexpr uint32_t kByteShift[4] = {0u, 16u, 8u, 24u};
    const uint32_t byte_val = (word >> kByteShift[b_in4]) & 0xFFu;
    nib_out = hi ? int(byte_val >> 4u) : int(byte_val & 0xFu);

    const float d = q::fp16_to_fp32(d_bits_out);
    f16w_out = q::fp16_to_fp32(q::fp32_to_fp16(float(nib_out - 8) * d));
}

struct ErrStats {
    double cos = 1.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t nan_inf = 0;
};

ErrStats compute_stats(const float* got, const double* ref, size_t n) {
    ErrStats st;
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.nan_inf;
            continue;
        }
        const double gv = double(got[i]);
        const double rv = ref[i];
        const double d = gv - rv;
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        dot += gv * rv;
        ng += gv * gv;
        nr += rv * rv;
        diff2 += d * d;
    }
    const double den = std::sqrt(ng) * std::sqrt(nr);
    st.cos = (den > 0.0) ? (dot / den) : ((diff2 == 0.0) ? 1.0 : 0.0);
    st.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    return st;
}

std::vector<float> make_unit_rms_x(int rows, int ni, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(rows) * static_cast<size_t>(ni));
    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int c = 0; c < ni; ++c) {
            const float v = std::clamp(dist(rng), -3.0f, 3.0f);
            x[static_cast<size_t>(r) * static_cast<size_t>(ni) + static_cast<size_t>(c)] = v;
            sq += double(v) * double(v);
        }
        const float inv = float(1.0 / std::sqrt(sq / double(ni) + 1e-12));
        for (int c = 0; c < ni; ++c) {
            x[static_cast<size_t>(r) * static_cast<size_t>(ni) + static_cast<size_t>(c)] *= inv;
        }
    }
    return x;
}

std::vector<float> make_outlier_x(int rows, int ni, std::mt19937& rng) {
    std::uniform_real_distribution<float> tiny(-1e-3f, 1e-3f);
    std::vector<float> x(static_cast<size_t>(rows) * static_cast<size_t>(ni));
    for (size_t i = 0; i < x.size(); ++i) x[i] = tiny(rng);
    for (int r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(ni);
        x[base + static_cast<size_t>((r * 37 + 3) % ni)] = (r & 1) ? -1000.0f : 1000.0f;
        x[base + static_cast<size_t>((r * 131 + 17) % ni)] = (r & 2) ? 1000.0f : -1000.0f;
    }
    return x;
}

std::vector<uint16_t> to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = q::fp32_to_fp16(std::clamp(src[i], -65504.0f, 65504.0f));
    }
    return dst;
}

std::vector<float> from_f16_vec(const std::vector<uint16_t>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = q::fp16_to_fp32(src[i]);
    return dst;
}

// =================================================================================================
// Test 1: Pure Host Picker & Policy Matrix (Zero GPU / Pipeline Side Effects)
// =================================================================================================
int test_host_policy_and_pickers() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL host_policy_pickers: %s\n", msg);
            ++bad;
        }
    };

    const auto pro_64g    = make_topo(true,  false, 17, 20,  64);
    const auto ultra_256g = make_topo(true,  false, 17, 64, 256);
    const auto m5_16g     = make_topo(true,  false, 17,  8,  16);
    const auto max_40c    = make_topo(true,  false, 17, 40, 128);
    const auto m3_24g     = make_topo(false, false, 15, 10,  24);
    const auto m4_16g     = make_topo(false, false, 16, 10,  16);
    const auto apple11    = make_topo(true,  true,  18, 64, 256);

    // Policy matrix across tiers, AUTOTUNE=0, FORCE_M3=1, and q4_flag_on=false
    expect(md::df2_a10_q4_planar_policy_enabled(pro_64g, true, false, true), "Pro + auto + q4 -> ON");
    expect(md::df2_a10_q4_planar_policy_enabled(ultra_256g, true, false, true), "Ultra + auto + q4 -> ON");
    expect(!md::df2_a10_q4_planar_policy_enabled(pro_64g, false, false, true), "Pro + AUTOTUNE=0 -> OFF");
    expect(!md::df2_a10_q4_planar_policy_enabled(ultra_256g, false, false, true), "Ultra + AUTOTUNE=0 -> OFF");
    expect(!md::df2_a10_q4_planar_policy_enabled(pro_64g, true, true, true), "Pro + FORCE_M3=1 -> OFF");
    expect(!md::df2_a10_q4_planar_policy_enabled(ultra_256g, true, true, true), "Ultra + FORCE_M3=1 -> OFF");
    expect(!md::df2_a10_q4_planar_policy_enabled(pro_64g, true, false, false), "Pro + q4=OFF -> OFF");
    expect(!md::df2_a10_q4_planar_policy_enabled(ultra_256g, true, false, false), "Ultra + q4=OFF -> OFF");
    for (const auto& t : {m5_16g, max_40c, m3_24g, m4_16g, apple11}) {
        expect(!md::df2_a10_q4_planar_policy_enabled(t, true, false, true),
               "Unmeasured/non-Apple10 tier must stay OFF");
        expect(md::plan_df2_a10_q4_planar_gemm(t, true, 6656, 6656, 16).kernel ==
                   md::Df2A10Q4PlanarGemmKernel::kNone,
               "Unmeasured/non-Apple10 tier GEMM plan must be kNone");
        expect(md::plan_df2_a10_q4_planar_gu(t, true, 19968, 6656, 16).kernel ==
                   md::Df2A10Q4PlanarGuKernel::kNone,
               "Unmeasured/non-Apple10 tier GU plan must be kNone");
    }

    // Invalid shape guards
    expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, true, 24, 6656, 16).kernel == md::Df2A10Q4PlanarGemmKernel::kNone,
           "no % 16 != 0 -> kNone");
    expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, true, 64, 192, 16).kernel == md::Df2A10Q4PlanarGemmKernel::kNone,
           "ni % 128 != 0 -> kNone");
    expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, true, 64, 128, 0).kernel == md::Df2A10Q4PlanarGemmKernel::kNone,
           "ncols == 0 -> kNone");
    expect(md::plan_df2_a10_q4_planar_gu(pro_64g, true, 24, 6656, 16).kernel == md::Df2A10Q4PlanarGuKernel::kNone,
           "GU n_ff % 16 != 0 -> kNone");
    expect(md::plan_df2_a10_q4_planar_gu(pro_64g, true, 64, 192, 16).kernel == md::Df2A10Q4PlanarGuKernel::kNone,
           "GU ni % 128 != 0 -> kNone");

    // Apple10 Pro GEMM schedule
    for (int m : {1, 4, 16}) {
        expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, true, 1664, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGemmKernel::k16x16_K64_K4,
               "Pro GEMM M<=16 narrow -> 16x16_k4");
        expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, true, 6656, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGemmKernel::k16x16_K64_K4,
               "Pro GEMM M<=16 wide -> 16x16_k4");
    }
    for (int m : {17, 24, 26}) {
        expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, true, 6656, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGemmKernel::k32x16_K64_K4,
               "Pro GEMM M=17..26 -> 32x16_k4");
    }
    for (int m : {27, 32}) {
        expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, true, 6656, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGemmKernel::k32x16_K64_K2,
               "Pro GEMM M=27..32 -> 32x16_k2");
    }
    for (int m : {33, 48, 64, 256}) {
        expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, true, 6656, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGemmKernel::k64x16_K64_K2,
               "Pro GEMM M>=33 has_tm64=true -> 64x16_k2");
        expect(md::plan_df2_a10_q4_planar_gemm(pro_64g, false, 6656, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGemmKernel::k32x16_K64_K2,
               "Pro GEMM M>=33 has_tm64=false -> 32x16_k2 fallback");
    }

    // Apple10 Pro Fused GU schedule
    for (int m : {1, 8, 16}) {
        expect(md::plan_df2_a10_q4_planar_gu(pro_64g, true, 19968, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGuKernel::k16x16_Kh2,
               "Pro GU M<=16 -> gu_16x16_kh2");
    }
    for (int m : {17, 24, 26}) {
        expect(md::plan_df2_a10_q4_planar_gu(pro_64g, true, 19968, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGuKernel::k32x16_Kh2,
               "Pro GU M=17..26 -> gu_32x16_kh2");
    }
    for (int m : {27, 32}) {
        expect(md::plan_df2_a10_q4_planar_gu(pro_64g, true, 19968, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGuKernel::k32x16_Kh4,
               "Pro GU M=27..32 -> gu_32x16_kh4");
    }
    for (int m : {33, 48, 65}) {
        expect(md::plan_df2_a10_q4_planar_gu(pro_64g, true, 19968, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGuKernel::k64x16_Kh2,
               "Pro GU M>=33 has_tm64=true -> gu_64x16_kh2");
        expect(md::plan_df2_a10_q4_planar_gu(pro_64g, false, 19968, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGuKernel::k32x16_Kh2,
               "Pro GU M>=33 has_tm64=false -> gu_32x16_kh2 fallback");
    }

    // Apple10 Ultra GEMM schedule
    expect(md::plan_df2_a10_q4_planar_gemm(ultra_256g, true, 1664, 6656, 16).kernel ==
               md::Df2A10Q4PlanarGemmKernel::k16x16_K64_K8,
           "Ultra GEMM M<=16 narrow (<=2048, ni%256==0) -> 16x16_k8");
    expect(md::plan_df2_a10_q4_planar_gemm(ultra_256g, true, 2048, 6656, 16).kernel ==
               md::Df2A10Q4PlanarGemmKernel::k16x16_K64_K8,
           "Ultra GEMM M<=16 boundary total_no=2048 -> 16x16_k8");
    expect(md::plan_df2_a10_q4_planar_gemm(ultra_256g, true, 1664, 384, 16).kernel ==
               md::Df2A10Q4PlanarGemmKernel::k16x16_K64_K4,
           "Ultra GEMM M<=16 narrow ni%256!=0 -> 16x16_k4");
    expect(md::plan_df2_a10_q4_planar_gemm(ultra_256g, true, 6144, 6656, 16).kernel ==
               md::Df2A10Q4PlanarGemmKernel::k16x16_K64_K4,
           "Ultra GEMM M<=16 wide -> 16x16_k4");
    expect(md::plan_df2_a10_q4_planar_gemm(ultra_256g, true, 6656, 6656, 24).kernel ==
               md::Df2A10Q4PlanarGemmKernel::k32x16_K64_K4,
           "Ultra GEMM M=24 -> 32x16_k4");
    expect(md::plan_df2_a10_q4_planar_gemm(ultra_256g, true, 6656, 6656, 32).kernel ==
               md::Df2A10Q4PlanarGemmKernel::k32x16_K64_K2,
           "Ultra GEMM M=32 -> 32x16_k2");
    expect(md::plan_df2_a10_q4_planar_gemm(ultra_256g, true, 6656, 6656, 48).kernel ==
               md::Df2A10Q4PlanarGemmKernel::k64x16_K64_K2,
           "Ultra GEMM M=48 has_tm64=true -> 64x16_k2");
    expect(md::plan_df2_a10_q4_planar_gemm(ultra_256g, false, 6656, 6656, 48).kernel ==
               md::Df2A10Q4PlanarGemmKernel::k32x16_K64_K2,
           "Ultra GEMM M=48 has_tm64=false -> 32x16_k2");

    // Apple10 Ultra Fused GU schedule (fused gu_32x16_kh4 ONLY at M=17..26; split elsewhere)
    for (int m : {1, 8, 16, 27, 32, 33, 48, 64}) {
        expect(md::plan_df2_a10_q4_planar_gu(ultra_256g, true, 19968, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGuKernel::kNone,
               "Ultra GU outside M=17..26 -> kNone (split GEMM + swiglu_quant)");
    }
    for (int m : {17, 24, 26}) {
        expect(md::plan_df2_a10_q4_planar_gu(ultra_256g, true, 19968, 6656, m).kernel ==
                   md::Df2A10Q4PlanarGuKernel::k32x16_Kh4,
               "Ultra GU M=17..26 -> gu_32x16_kh4");
    }

    std::printf("host_policy_and_pickers: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// =================================================================================================
// Test 2: Fail-Closed Rollback & Zero-Probe Verification (MUST run BEFORE GPU pipeline init!)
// =================================================================================================
int test_fail_closed_zero_probe() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL fail_closed_zero_probe: %s\n", msg);
            ++bad;
        }
    };
    ResetOverrides guard;

    expect(!md::df2_a10_q4_planar_pipelines_probed(), "pipelines must NOT be probed before opt-in");

    // AUTOTUNE=0 rollback
    md::set_metal_df2_a10_q4_planar_for_test(-1);
    md::set_metal_autotune_override_for_test(0);
    md::set_metal_force_m3_override_for_test(0);
    md::set_metal_muse_glimmer_override_for_test(1);
    expect(!md::df2_a10_q4_planar_enabled(), "AUTOTUNE=0 must disable df2_a10_q4_planar");
    expect(!md::df2_a10_q4_planar_pipelines_probed(), "AUTOTUNE=0 must compile 0 planar Q4 pipelines");

    // FORCE_M3=1 rollback (both default and forced override=1)
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(1);
    expect(!md::df2_a10_q4_planar_enabled(), "FORCE_M3=1 must disable df2_a10_q4_planar (default)");
    md::set_metal_df2_a10_q4_planar_for_test(1);
    expect(!md::df2_a10_q4_planar_enabled(), "FORCE_M3=1 must disable df2_a10_q4_planar even with override=1");
    expect(!md::df2_a10_q4_planar_pipelines_probed(), "FORCE_M3=1 must compile 0 planar Q4 pipelines");
    md::set_metal_force_m3_override_for_test(0);
    md::set_metal_df2_a10_q4_planar_for_test(-1);

    // Unmeasured / non-Apple10 topologies must fail closed with 0 pipeline probes
    const auto m5_16g  = make_topo(true,  false, 17,  8,  16);
    const auto max_40c = make_topo(true,  false, 17, 40, 128);
    const auto m3_24g  = make_topo(false, false, 15, 10,  24);
    const auto m4_16g  = make_topo(false, false, 16, 10,  16);
    const auto apple11 = make_topo(true,  true,  18, 64, 256);
    for (const auto& t : {m5_16g, max_40c, m3_24g, m4_16g, apple11}) {
        md::set_hw_topo_override_for_test(&t);
        expect(!md::df2_a10_q4_planar_enabled(), "non-Pro/non-Ultra tier must disable df2_a10_q4_planar");
    }
    for (const auto& t : {m3_24g, m4_16g}) {
        md::set_hw_topo_override_for_test(&t);
        md::set_metal_df2_a10_q4_planar_for_test(1);
        expect(!md::df2_a10_q4_planar_enabled(), "non-Apple10 must stay OFF even with override=1");
    }
    md::set_hw_topo_override_for_test(nullptr);
    md::set_metal_df2_a10_q4_planar_for_test(0);
    expect(!md::df2_a10_q4_planar_enabled(), "override=0 must disable df2_a10_q4_planar");
    expect(!md::df2_a10_q4_planar_pipelines_probed(), "all fail-closed checks must keep probed==false");

    std::printf("fail_closed_zero_probe: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// =================================================================================================
// Test 3: CPU BF16 -> TileQ4_0_N16_K128 Bit-Exactness vs df2_bf16_to_q4_row Formula
// =================================================================================================
int test_cpu_bf16_to_tile_q4_exact(std::mt19937& rng) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL cpu_bf16_to_tile_q4: %s\n", msg);
            ++bad;
        }
    };

    // 1. Targeted block patterns exercising all 16 nibbles (0..15), positive/negative/zero/denormal scales
    {
        const int rows = 32;
        const int cols = 256;
        std::vector<uint16_t> bf16(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0u);
        std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
        for (size_t i = 0; i < bf16.size(); ++i) bf16[i] = f32_to_bf16(dist(rng));

        // Row 0, block 0 (k=0..31): exact ramp covering all 16 nibbles with positive max (+8.0f -> d=-1.0f)
        for (int j = 0; j < 32; ++j) {
            const float val = float((j % 16) - 8);
            bf16[size_t(j)] = f32_to_bf16(val);
        }
        // Row 0, block 1 (k=32..63): negative max (-8.0f -> d=+1.0f) covering all 16 nibbles
        for (int j = 0; j < 32; ++j) {
            const float val = float(7 - (j % 16));
            bf16[32u + size_t(j)] = f32_to_bf16(val);
        }
        // Row 0, block 2 (k=64..95): all zeros
        for (int j = 0; j < 32; ++j) bf16[64u + size_t(j)] = 0u;
        // Row 0, block 3 (k=96..127): tiny FP16 subnormal scale (mx = 2^-18 -> d = -2^-21, fp16 denormal!)
        for (int j = 0; j < 32; ++j) {
            bf16[96u + size_t(j)] = f32_to_bf16(std::ldexp(float((j % 16) - 8), -21));
        }
        // Row 8, block 0: ultra-tiny BF16 subnormal (underflows FP16 to 0)
        for (int j = 0; j < 32; ++j) {
            bf16[8u * size_t(cols) + size_t(j)] = (j == 0) ? uint16_t(0x0001u) : uint16_t(0u);
        }
        // Row 15, block 0: large scale (~500.0f)
        for (int j = 0; j < 32; ++j) {
            bf16[15u * size_t(cols) + size_t(j)] = f32_to_bf16(float((j % 16) - 8) * 60.0f);
        }

        std::vector<uint8_t> ref_q;
        std::vector<uint16_t> ref_d;
        ref_bf16_to_q4_row(bf16.data(), rows, cols, ref_q, ref_d);

        const size_t mat_b = md::df2_q4_planar_mat_bytes(rows, cols);
        std::vector<uint8_t> tile_bytes(mat_b, 0xCCu);
        md::df2_bf16_to_tile_q4_n16_cpu(bf16.data(), tile_bytes.data(), rows, cols);

        const auto* tiles = reinterpret_cast<const md::TileQ4_0_N16_K128*>(tile_bytes.data());
        uint32_t seen_nibs = 0u;
        const size_t n_blk_row = static_cast<size_t>(cols / 32);
        const size_t q_row = static_cast<size_t>(cols / 2);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < cols; ++k) {
                uint16_t got_d = 0u;
                int got_nib = -1;
                float got_w = 0.0f;
                decode_tile_q4_n16_elem(tiles, cols, r, k, got_d, got_nib, got_w);

                const size_t b_idx = static_cast<size_t>(r) * n_blk_row + static_cast<size_t>(k / 32);
                const uint16_t exp_d = ref_d[b_idx];
                const int j = k & 31;
                const uint8_t qb = ref_q[static_cast<size_t>(r) * q_row + static_cast<size_t>(k / 32) * 16ULL +
                                         static_cast<size_t>(j & 15)];
                const int exp_nib = (j >= 16) ? int(qb >> 4u) : int(qb & 0xFu);
                seen_nibs |= (1u << uint32_t(got_nib));

                if (got_d != exp_d || got_nib != exp_nib) {
                    std::printf("FAIL cpu_bf16_to_tile_q4 r=%d k=%d: d=0x%04x(exp 0x%04x) nib=%d(exp %d)\n",
                                r, k, got_d, exp_d, got_nib, exp_nib);
                    ++bad;
                    break;
                }
            }
            if (bad) break;
        }
        expect(seen_nibs == 0xFFFFu, "all 16 nibble values (0..15) must be exercised and matched");
    }

    // 2. Multi-threaded path (rows * cols >= 1M) bit-exactness check
    {
        const int rows = 512;
        const int cols = 2048;  // 1,048,576 elems -> triggers MT path
        std::vector<uint16_t> bf16(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (size_t i = 0; i < bf16.size(); ++i) {
            const float v = std::sin(float(i) * 0.137f) * 1.7f;
            bf16[i] = f32_to_bf16(v);
        }
        std::vector<uint8_t> ref_q;
        std::vector<uint16_t> ref_d;
        ref_bf16_to_q4_row(bf16.data(), rows, cols, ref_q, ref_d);

        std::vector<uint8_t> tile_bytes(md::df2_q4_planar_mat_bytes(rows, cols), 0x55u);
        md::df2_bf16_to_tile_q4_n16_cpu(bf16.data(), tile_bytes.data(), rows, cols);

        const auto* tiles = reinterpret_cast<const md::TileQ4_0_N16_K128*>(tile_bytes.data());
        const size_t n_blk_row = static_cast<size_t>(cols / 32);
        const size_t q_row = static_cast<size_t>(cols / 2);
        for (int r = 0; r < rows && !bad; r += 7) {
            for (int k = 0; k < cols; k += 13) {
                uint16_t got_d = 0u;
                int got_nib = -1;
                float got_w = 0.0f;
                decode_tile_q4_n16_elem(tiles, cols, r, k, got_d, got_nib, got_w);
                const uint16_t exp_d = ref_d[static_cast<size_t>(r) * n_blk_row + static_cast<size_t>(k / 32)];
                const int j = k & 31;
                const uint8_t qb = ref_q[static_cast<size_t>(r) * q_row + static_cast<size_t>(k / 32) * 16ULL +
                                         static_cast<size_t>(j & 15)];
                const int exp_nib = (j >= 16) ? int(qb >> 4u) : int(qb & 0xFu);
                if (got_d != exp_d || got_nib != exp_nib) {
                    std::printf("FAIL cpu_bf16_to_tile_q4 MT mismatch r=%d k=%d\n", r, k);
                    ++bad;
                    break;
                }
            }
        }
    }

    // 3. Invalid-argument guards
    uint16_t dummy_src[16 * 128]{};
    uint8_t dummy_dst[1152]{};
    auto expect_throw = [&](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, msg);
    };
    expect_throw([&] { md::df2_bf16_to_tile_q4_n16_cpu(nullptr, dummy_dst, 16, 128); }, "null src throws");
    expect_throw([&] { md::df2_bf16_to_tile_q4_n16_cpu(dummy_src, nullptr, 16, 128); }, "null dst throws");
    expect_throw([&] { md::df2_bf16_to_tile_q4_n16_cpu(dummy_src, dummy_dst, 8, 128); }, "rows<16 throws");
    expect_throw([&] { md::df2_bf16_to_tile_q4_n16_cpu(dummy_src, dummy_dst, 24, 128); }, "rows%16!=0 throws");
    expect_throw([&] { md::df2_bf16_to_tile_q4_n16_cpu(dummy_src, dummy_dst, 16, 64); }, "cols<128 throws");
    expect_throw([&] { md::df2_bf16_to_tile_q4_n16_cpu(dummy_src, dummy_dst, 16, 192); }, "cols%128!=0 throws");

    std::printf("cpu_bf16_to_tile_q4_exact: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// =================================================================================================
// Helper: Synthetic Quantized TileQ4_0_N16_K128 Matrix + Exact FP64 Reference
// =================================================================================================
struct PlanarQ4TestMat {
    int no = 0;
    int ni = 0;
    std::vector<float> deq_f16w;  // [no, ni] matching exact GPU (half(q) - 8.0h) * d
    std::unique_ptr<Buffer> d_w;

    void init(int n_out, int n_in, std::mt19937& rng, float w_lim = 0.08f) {
        no = n_out;
        ni = n_in;
        std::uniform_real_distribution<float> dist(-w_lim, w_lim);
        std::vector<uint16_t> bf16(static_cast<size_t>(no) * static_cast<size_t>(ni));
        for (size_t i = 0; i < bf16.size(); ++i) bf16[i] = f32_to_bf16(dist(rng));

        const size_t bytes = md::df2_q4_planar_mat_bytes(no, ni);
        std::vector<uint8_t> packed(bytes);
        md::df2_bf16_to_tile_q4_n16_cpu(bf16.data(), packed.data(), no, ni);

        const auto* tiles = reinterpret_cast<const md::TileQ4_0_N16_K128*>(packed.data());
        deq_f16w.resize(static_cast<size_t>(no) * static_cast<size_t>(ni));
        for (int r = 0; r < no; ++r) {
            for (int k = 0; k < ni; ++k) {
                uint16_t db = 0;
                int nib = 0;
                float w = 0.0f;
                decode_tile_q4_n16_elem(tiles, ni, r, k, db, nib, w);
                deq_f16w[static_cast<size_t>(r) * static_cast<size_t>(ni) + static_cast<size_t>(k)] = w;
            }
        }
        d_w = std::make_unique<Buffer>(bytes);
        d_w->put(packed.data(), bytes);
    }

    std::vector<double> ref_gemm(const std::vector<float>& x_f16_rt, int rows) const {
        std::vector<double> out(static_cast<size_t>(rows) * static_cast<size_t>(no), 0.0);
        for (int r = 0; r < rows; ++r) {
            const float* xr = x_f16_rt.data() + static_cast<size_t>(r) * static_cast<size_t>(ni);
            double* yr = out.data() + static_cast<size_t>(r) * static_cast<size_t>(no);
            for (int o = 0; o < no; ++o) {
                const float* wo = deq_f16w.data() + static_cast<size_t>(o) * static_cast<size_t>(ni);
                double acc = 0.0;
                for (int k = 0; k < ni; ++k) acc += double(wo[k]) * double(xr[k]);
                yr[o] = acc;
            }
        }
        return out;
    }
};

std::vector<double> ref_swiglu_f16_f64(const std::vector<double>& rg, const std::vector<double>& ru) {
    std::vector<double> out(rg.size());
    for (size_t i = 0; i < rg.size(); ++i) {
        const double g_val = rg[i];
        const double sig = (g_val > -80.0) ? (g_val / (1.0 + std::exp(-g_val))) : 0.0;
        const double v = std::clamp(sig * ru[i], -65504.0, 65504.0);
        out[i] = double(q::fp16_to_fp32(q::fp32_to_fp16(float(v))));
    }
    return out;
}

// =================================================================================================
// Test 4: GPU Parity for All 9 Kernels, ncols=1..65, n_mats=1..3, Odd-Tile no=48, Outliers,
//         OOB Canaries, 3x Bitwise Determinism, and Metal ICB Capture + 3x Mutated-Input Replay
// =================================================================================================
int test_gpu_all9_parity_and_icb(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    md::set_metal_df2_a10_q4_planar_for_test(1);

    if (!md::df2_a10_q4_planar_enabled()) {
        std::printf("FAIL gpu_all9_parity: df2_a10_q4_planar_enabled() returned false on Apple10\n");
        return 1;
    }
    const bool has_tm64 = md::df2_a10_q4_planar_has_tm64();

    const int ni = 512;
    const int nos[3] = {48, 64, 80};  // odd-tile no=48 (3x16) + 64 (4x16) + 80 (5x16)
    PlanarQ4TestMat mats[3];
    for (int j = 0; j < 3; ++j) mats[j].init(nos[j], ni, rng);

    const int n_ff = 48;  // odd-tile n_ff = 48 (3x16)
    PlanarQ4TestMat mat_gate, mat_up;
    mat_gate.init(n_ff, ni, rng);
    mat_up.init(n_ff, ni, rng);

    constexpr int kMaxRows = 65;
    auto h_x_norm = make_unit_rms_x(kMaxRows, ni, rng);
    auto h_x_out  = make_outlier_x(kMaxRows, ni, rng);
    auto h_xh_norm = to_f16_vec(h_x_norm);
    auto h_xh_out  = to_f16_vec(h_x_out);
    auto h_x_norm_rt = from_f16_vec(h_xh_norm);
    auto h_x_out_rt  = from_f16_vec(h_xh_out);

    Buffer d_xh_norm(h_xh_norm.size() * sizeof(uint16_t));
    d_xh_norm.put(h_xh_norm.data(), h_xh_norm.size() * sizeof(uint16_t));
    Buffer d_xh_out(h_xh_out.size() * sizeof(uint16_t));
    d_xh_out.put(h_xh_out.data(), h_xh_out.size() * sizeof(uint16_t));

    // Precompute full 65-row references for both normal and outlier inputs
    std::vector<double> ref_norm[3], ref_out[3];
    for (int j = 0; j < 3; ++j) {
        ref_norm[j] = mats[j].ref_gemm(h_x_norm_rt, kMaxRows);
        ref_out[j]  = mats[j].ref_gemm(h_x_out_rt, kMaxRows);
    }
    const auto ref_gu_norm = ref_swiglu_f16_f64(mat_gate.ref_gemm(h_x_norm_rt, kMaxRows),
                                                mat_up.ref_gemm(h_x_norm_rt, kMaxRows));
    const auto ref_gu_out  = ref_swiglu_f16_f64(mat_gate.ref_gemm(h_x_out_rt, kMaxRows),
                                                mat_up.ref_gemm(h_x_out_rt, kMaxRows));

    // Allocate output buffers with trailing OOB canary rows
    std::unique_ptr<Buffer> d_y[3];
    for (int j = 0; j < 3; ++j) {
        d_y[j] = std::make_unique<Buffer>(static_cast<size_t>(kMaxRows + kCanaryRows) *
                                          static_cast<size_t>(nos[j]) * sizeof(float));
    }
    Buffer d_gu_out(static_cast<size_t>(kMaxRows + kCanaryRows) * static_cast<size_t>(n_ff) * sizeof(uint16_t));

    const int ncols_list[] = {1, 2, 3, 4, 8, 12, 16, 17, 24, 32, 33, 48, 64, 65};

    // 1. All 5 GEMM kernels across ncols in {1..65}, n_mats in {1, 2, 3}, normal + outlier + canary + 3x determinism
    const md::Df2A10Q4PlanarGemmKernel gemm_kernels[] = {
        md::Df2A10Q4PlanarGemmKernel::k16x16_K64_K4,
        md::Df2A10Q4PlanarGemmKernel::k16x16_K64_K8,
        md::Df2A10Q4PlanarGemmKernel::k32x16_K64_K2,
        md::Df2A10Q4PlanarGemmKernel::k32x16_K64_K4,
        md::Df2A10Q4PlanarGemmKernel::k64x16_K64_K2,
    };

    const void* ws_all[3] = {mats[0].d_w->ptr, mats[1].d_w->ptr, mats[2].d_w->ptr};
    float* ys_all[3] = {d_y[0]->as<float>(), d_y[1]->as<float>(), d_y[2]->as<float>()};

    for (auto kern : gemm_kernels) {
        if (kern == md::Df2A10Q4PlanarGemmKernel::k64x16_K64_K2 && !has_tm64) continue;
        for (int n_mats : {1, 2, 3}) {
            for (int ncols : ncols_list) {
                for (int is_out = 0; is_out < 2; ++is_out) {
                    const void* xh_ptr = is_out ? d_xh_out.ptr : d_xh_norm.ptr;
                    std::vector<uint32_t> first_bits[3];
                    const int n_reps = (ncols == 16 || ncols == 48) ? 3 : 1;
                    for (int rep = 0; rep < n_reps; ++rep) {
                        for (int j = 0; j < n_mats; ++j) {
                            const size_t tot_el = static_cast<size_t>(ncols + kCanaryRows) * static_cast<size_t>(nos[j]);
                            std::vector<uint32_t> fill(tot_el, kF32CanaryBits);
                            d_y[j]->put(fill.data(), tot_el * sizeof(uint32_t));
                        }
                        if (!md::dispatch_df2_a10_q4_planar_explicit(kern, ws_all, xh_ptr, ys_all, nos, n_mats, ni,
                                                                     ncols, s)) {
                            std::printf("FAIL gemm explicit dispatch k=%d nm=%d M=%d\n", int(kern), n_mats, ncols);
                            ++bad;
                            break;
                        }
                        ck(g::stream_synchronize(s));
                        for (int j = 0; j < n_mats; ++j) {
                            const size_t valid_el = static_cast<size_t>(ncols) * static_cast<size_t>(nos[j]);
                            const size_t tot_el = static_cast<size_t>(ncols + kCanaryRows) * static_cast<size_t>(nos[j]);
                            auto got_bits = d_y[j]->read<uint32_t>(tot_el);
                            size_t clob = 0;
                            for (size_t i = valid_el; i < tot_el; ++i) {
                                if (got_bits[i] != kF32CanaryBits) ++clob;
                            }
                            if (clob > 0) {
                                std::printf("FAIL gemm canary clobbered=%zu k=%d nm=%d M=%d j=%d\n",
                                            clob, int(kern), n_mats, ncols, j);
                                ++bad;
                            }
                            std::vector<float> got_f(valid_el);
                            std::memcpy(got_f.data(), got_bits.data(), valid_el * sizeof(float));
                            const auto& ref = is_out ? ref_out[j] : ref_norm[j];
                            const ErrStats st = compute_stats(got_f.data(), ref.data(), valid_el);
                            if (st.nan_inf > 0 || st.cos < 0.999999 || st.rel_l2 > 1e-4) {
                                std::printf("FAIL gemm parity k=%d nm=%d M=%d out=%d j=%d: nan=%zu cos=%.7f rel=%.2e\n",
                                            int(kern), n_mats, ncols, is_out, j, st.nan_inf, st.cos, st.rel_l2);
                                ++bad;
                            }
                            if (rep == 0) {
                                first_bits[j].assign(got_bits.begin(), got_bits.begin() + std::ptrdiff_t(valid_el));
                            } else if (std::memcmp(first_bits[j].data(), got_bits.data(),
                                                   valid_el * sizeof(uint32_t)) != 0) {
                                std::printf("FAIL gemm determinism k=%d nm=%d M=%d j=%d rep=%d\n",
                                            int(kern), n_mats, ncols, j, rep);
                                ++bad;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. All 4 fused Gate+Up+SwiGLU kernels across ncols in {1..65}, normal + outlier + canary + 3x determinism
    const md::Df2A10Q4PlanarGuKernel gu_kernels[] = {
        md::Df2A10Q4PlanarGuKernel::k16x16_Kh2,
        md::Df2A10Q4PlanarGuKernel::k32x16_Kh2,
        md::Df2A10Q4PlanarGuKernel::k32x16_Kh4,
        md::Df2A10Q4PlanarGuKernel::k64x16_Kh2,
    };

    for (auto kern : gu_kernels) {
        if (kern == md::Df2A10Q4PlanarGuKernel::k64x16_Kh2 && !has_tm64) continue;
        for (int ncols : ncols_list) {
            for (int is_out = 0; is_out < 2; ++is_out) {
                const void* xh_ptr = is_out ? d_xh_out.ptr : d_xh_norm.ptr;
                const size_t valid_el = static_cast<size_t>(ncols) * static_cast<size_t>(n_ff);
                const size_t tot_el = static_cast<size_t>(ncols + kCanaryRows) * static_cast<size_t>(n_ff);
                std::vector<uint16_t> first_bits;
                const int n_reps = (ncols == 16 || ncols == 48) ? 3 : 1;
                for (int rep = 0; rep < n_reps; ++rep) {
                    std::vector<uint16_t> fill(tot_el, kF16CanaryBits);
                    d_gu_out.put(fill.data(), tot_el * sizeof(uint16_t));
                    if (!md::dispatch_df2_a10_q4_planar_gu_explicit(kern, mat_gate.d_w->ptr, mat_up.d_w->ptr,
                                                                    xh_ptr, d_gu_out.ptr, ni, n_ff, ncols, s)) {
                        std::printf("FAIL gu explicit dispatch k=%d M=%d\n", int(kern), ncols);
                        ++bad;
                        break;
                    }
                    ck(g::stream_synchronize(s));
                    auto got_h = d_gu_out.read<uint16_t>(tot_el);
                    size_t clob = 0;
                    for (size_t i = valid_el; i < tot_el; ++i) {
                        if (got_h[i] != kF16CanaryBits) ++clob;
                    }
                    if (clob > 0) {
                        std::printf("FAIL gu canary clobbered=%zu k=%d M=%d\n", clob, int(kern), ncols);
                        ++bad;
                    }
                    std::vector<uint16_t> valid_h(got_h.begin(), got_h.begin() + std::ptrdiff_t(valid_el));
                    auto got_f = from_f16_vec(valid_h);
                    const auto& ref = is_out ? ref_gu_out : ref_gu_norm;
                    const ErrStats st = compute_stats(got_f.data(), ref.data(), valid_el);
                    if (st.nan_inf > 0 || st.cos < 0.999999 || st.rel_l2 > 2e-4) {
                        std::printf("FAIL gu parity k=%d M=%d out=%d: nan=%zu cos=%.7f rel=%.2e\n",
                                    int(kern), ncols, is_out, st.nan_inf, st.cos, st.rel_l2);
                        ++bad;
                    }
                    if (rep == 0) {
                        first_bits = std::move(valid_h);
                    } else if (std::memcmp(first_bits.data(), valid_h.data(),
                                           valid_el * sizeof(uint16_t)) != 0) {
                        std::printf("FAIL gu determinism k=%d M=%d rep=%d\n", int(kern), ncols, rep);
                        ++bad;
                    }
                }
            }
        }
    }

    // 3. Auto-dispatcher + Metal ICB capture + 3x mutated-input replay at ncols in {16, 24, 32, 48}
    Buffer d_x_icb(static_cast<size_t>(48) * static_cast<size_t>(ni) * sizeof(uint16_t));
    for (int ncols : {16, 24, 32, 48}) {
        // 3a) GEMM (n_mats=3) ICB capture + 3x mutated-input replay
        g::Graph gr = nullptr;
        g::GraphExec ex = nullptr;
        ck(g::begin_capture(s));
        const bool ok_cap = md::dispatch_df2_a10_q4_planar(ws_all, d_x_icb.ptr, ys_all, nos, 3, ni, ncols, s);
        ck(g::end_capture(s, &gr));
        if (!ok_cap) {
            std::printf("FAIL gemm ICB capture M=%d\n", ncols);
            ++bad;
            if (gr) (void) g::graph_destroy(gr);
            continue;
        }
        ck(g::graph_instantiate(&ex, gr));
        ck(g::graph_destroy(gr));

        for (int rep = 0; rep < 3; ++rep) {
            auto hx = make_unit_rms_x(ncols, ni, rng);
            auto hxh = to_f16_vec(hx);
            auto hx_rt = from_f16_vec(hxh);
            d_x_icb.put(hxh.data(), hxh.size() * sizeof(uint16_t));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            for (int j = 0; j < 3; ++j) {
                const size_t n_el = static_cast<size_t>(ncols) * static_cast<size_t>(nos[j]);
                auto got = d_y[j]->read<float>(n_el);
                auto ref = mats[j].ref_gemm(hx_rt, ncols);
                const ErrStats st = compute_stats(got.data(), ref.data(), n_el);
                if (st.nan_inf > 0 || st.cos < 0.999999 || st.rel_l2 > 1e-4) {
                    std::printf("FAIL gemm ICB replay M=%d rep=%d j=%d: nan=%zu cos=%.7f rel=%.2e\n",
                                ncols, rep, j, st.nan_inf, st.cos, st.rel_l2);
                    ++bad;
                }
            }
        }
        ck(g::graph_exec_destroy(ex));

        // 3b) Fused GU ICB capture + 3x mutated-input replay (explicit kernel matching M band)
        const auto gu_k = (ncols <= 16) ? md::Df2A10Q4PlanarGuKernel::k16x16_Kh2
                        : (ncols <= 26) ? md::Df2A10Q4PlanarGuKernel::k32x16_Kh2
                        : (ncols <= 32) ? md::Df2A10Q4PlanarGuKernel::k32x16_Kh4
                                        : (has_tm64 ? md::Df2A10Q4PlanarGuKernel::k64x16_Kh2
                                                    : md::Df2A10Q4PlanarGuKernel::k32x16_Kh2);
        g::Graph gr_gu = nullptr;
        g::GraphExec ex_gu = nullptr;
        ck(g::begin_capture(s));
        const bool ok_gu = md::dispatch_df2_a10_q4_planar_gu_explicit(
            gu_k, mat_gate.d_w->ptr, mat_up.d_w->ptr, d_x_icb.ptr, d_gu_out.ptr, ni, n_ff, ncols, s);
        ck(g::end_capture(s, &gr_gu));
        if (!ok_gu) {
            std::printf("FAIL gu ICB capture M=%d\n", ncols);
            ++bad;
            if (gr_gu) (void) g::graph_destroy(gr_gu);
            continue;
        }
        ck(g::graph_instantiate(&ex_gu, gr_gu));
        ck(g::graph_destroy(gr_gu));

        for (int rep = 0; rep < 3; ++rep) {
            auto hx = make_unit_rms_x(ncols, ni, rng);
            auto hxh = to_f16_vec(hx);
            auto hx_rt = from_f16_vec(hxh);
            d_x_icb.put(hxh.data(), hxh.size() * sizeof(uint16_t));
            ck(g::graph_launch(ex_gu, s));
            ck(g::stream_synchronize(s));
            const size_t n_el = static_cast<size_t>(ncols) * static_cast<size_t>(n_ff);
            auto got_f = from_f16_vec(d_gu_out.read<uint16_t>(n_el));
            auto ref = ref_swiglu_f16_f64(mat_gate.ref_gemm(hx_rt, ncols), mat_up.ref_gemm(hx_rt, ncols));
            const ErrStats st = compute_stats(got_f.data(), ref.data(), n_el);
            if (st.nan_inf > 0 || st.cos < 0.999999 || st.rel_l2 > 2e-4) {
                std::printf("FAIL gu ICB replay M=%d rep=%d: nan=%zu cos=%.7f rel=%.2e\n",
                            ncols, rep, st.nan_inf, st.cos, st.rel_l2);
                ++bad;
            }
        }
        ck(g::graph_exec_destroy(ex_gu));
    }

    // 4. Negative guard: in-place aliasing x_h == out_f16 must fail closed
    if (md::dispatch_df2_a10_q4_planar_gu_explicit(md::Df2A10Q4PlanarGuKernel::k16x16_Kh2,
                                                   mat_gate.d_w->ptr, mat_up.d_w->ptr,
                                                   d_x_icb.ptr, d_x_icb.ptr, ni, n_ff, 16, s)) {
        std::printf("FAIL gu aliasing guard: x_h == out_f16 must return false\n");
        ++bad;
    }

    std::printf("gpu_all9_parity_and_icb (has_tm64=%d): %s\n", has_tm64 ? 1 : 0, bad ? "FAIL" : "OK");
    return bad;
}

// =================================================================================================
// Test 5: Synthetic DFlash2Drafter E2E Parity (planar_q4_n16 ON vs OFF, B=16, M=16/32/48, 0 B VRAM)
// =================================================================================================
struct SynthQ4Fixture {
    std::filesystem::path dir;
    int N = 512, L = 2, NH = 8, NKV = 2, HD = 128, I = 512, V = 64, B = 16;
    int win = 2048, ks = 2, grp = 16, rank = 256, mask_id = 63;
    std::vector<float> embed;
    std::vector<float> head;

    explicit SynthQ4Fixture(std::mt19937& rng) {
        dir = std::filesystem::temp_directory_path() / "poly_df2_a10_q4_planar_parity_synth";
        std::filesystem::create_directories(dir);

        struct StTensor { std::string name; std::vector<int64_t> shape; std::vector<uint16_t> bf16; };
        std::vector<StTensor> tensors;
        auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            StTensor t{name, shape, std::vector<uint16_t>(static_cast<size_t>(n))};
            std::uniform_real_distribution<float> dist(-scale, scale);
            for (int64_t i = 0; i < n; ++i) t.bf16[static_cast<size_t>(i)] = f32_to_bf16(bias + dist(rng));
            tensors.push_back(std::move(t));
        };

        const int HQ = NH * HD, KV = NKV * HD, TAP_N = 2 * N, DYN_R = 2 * ks * (N / grp);
        add_t("fc.weight", {N, TAP_N}, 0.05f);
        add_t("hidden_norm.weight", {N}, 0.1f, 1.0f);
        add_t("norm.weight", {N}, 0.1f, 1.0f);
        add_t("candidate_selector.hidden_projection.weight", {rank, N}, 0.05f);
        add_t("candidate_selector.predecessor_codebook", {V, rank}, 0.1f);
        add_t("candidate_selector.successor_codebook", {V, rank}, 0.1f);
        for (int l = 0; l < L; ++l) {
            const std::string pr = "layers." + std::to_string(l) + ".";
            add_t(pr + "input_layernorm.weight", {N}, 0.1f, 1.0f);
            add_t(pr + "post_attention_layernorm.weight", {N}, 0.1f, 1.0f);
            add_t(pr + "self_attn.q_norm.weight", {HD}, 0.1f, 1.0f);
            add_t(pr + "self_attn.k_norm.weight", {HD}, 0.1f, 1.0f);
            add_t(pr + "attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
            add_t(pr + "mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
            add_t(pr + "attention_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
            add_t(pr + "mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
            add_t(pr + "self_attn.q_proj.weight", {HQ, N}, 0.05f);
            add_t(pr + "self_attn.k_proj.weight", {KV, N}, 0.05f);
            add_t(pr + "self_attn.v_proj.weight", {KV, N}, 0.05f);
            add_t(pr + "self_attn.o_proj.weight", {N, HQ}, 0.05f);
            add_t(pr + "mlp.gate_proj.weight", {I, N}, 0.05f);
            add_t(pr + "mlp.up_proj.weight", {I, N}, 0.05f);
            add_t(pr + "mlp.down_proj.weight", {N, I}, 0.05f);
        }

        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const uint64_t bytes = uint64_t(t.bf16.size()) * 2u;
            if (i) hdr << ",";
            hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
            hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
            off += bytes;
        }
        hdr << "}";
        std::string hs = hdr.str();
        while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
        const uint64_t hlen = uint64_t(hs.size());
        {
            std::ofstream sf(dir / "model.safetensors", std::ios::binary);
            sf.write(reinterpret_cast<const char*>(&hlen), 8);
            sf.write(hs.data(), std::streamsize(hs.size()));
            for (const auto& t : tensors) {
                sf.write(reinterpret_cast<const char*>(t.bf16.data()), std::streamsize(t.bf16.size() * 2u));
            }
        }
        {
            std::ofstream cf(dir / "config.json");
            cf << "{\n"
               << "  \"hidden_size\": " << N << ",\n"
               << "  \"vocab_size\": " << V << ",\n"
               << "  \"draft_vocab_size\": " << V << ",\n"
               << "  \"num_hidden_layers\": " << L << ",\n"
               << "  \"intermediate_size\": " << I << ",\n"
               << "  \"rms_norm_eps\": 1e-6,\n"
               << "  \"num_attention_heads\": " << NH << ",\n"
               << "  \"num_key_value_heads\": " << NKV << ",\n"
               << "  \"head_dim\": " << HD << ",\n"
               << "  \"is_causal\": true,\n"
               << "  \"sliding_window\": " << win << ",\n"
               << "  \"use_sliding_window\": true,\n"
               << "  \"rope_theta\": 10000000.0,\n"
               << "  \"block_size\": " << B << ",\n"
               << "  \"dflash_config\": {\n"
               << "    \"block_size\": " << B << ",\n"
               << "    \"target_layer_ids\": [1, 3],\n"
               << "    \"mask_token_id\": " << mask_id << ",\n"
               << "    \"conv_kernel_size\": " << ks << ",\n"
               << "    \"conv_group_size\": " << grp << ",\n"
               << "    \"selector_rank\": " << rank << ",\n"
               << "    \"selector_top_k\": 16,\n"
               << "    \"output_multiplier\": 1.0,\n"
               << "    \"final_logit_softcapping\": null\n"
               << "  }\n"
               << "}\n";
        }
        std::uniform_real_distribution<float> edist(-0.5f, 0.5f);
        embed.resize(static_cast<size_t>(V) * static_cast<size_t>(N));
        head.resize(static_cast<size_t>(V) * static_cast<size_t>(N));
        for (float& v : embed) v = edist(rng);
        for (float& v : head) v = edist(rng) * 0.5f;
    }

    ~SynthQ4Fixture() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// =================================================================================================
// Test 2b: End-to-End DFlash2Drafter::load(kQ4_0) Rollback Check (AUTOTUNE=0 & FORCE_M3=1 -> 0 probe)
// =================================================================================================
int test_drafter_load_rollback_zero_probe(std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    SynthQ4Fixture fx(rng);

    auto run_load = [&](int autotune, int force_m3, const char* tag) {
        md::set_metal_df2_a10_q4_planar_for_test(-1);
        md::df2_a10_q4_set_override(-1);
        md::set_metal_autotune_override_for_test(autotune);
        md::set_metal_force_m3_override_for_test(force_m3);

        p::DFlash2Drafter d;
        p::DFlash2Drafter::LoadOptions opt;
        opt.quant = p::DFlash2Drafter::WeightQuant::kQ4_0;
        opt.target_n_layer = 8;
        std::string err;
        if (!d.load(fx.dir.string(), 0, err, opt)) {
            std::printf("FAIL load_rollback %s: %s\n", tag, err.c_str());
            ++bad;
            return;
        }
        if (md::df2_a10_q4_planar_pipelines_probed()) {
            std::printf("FAIL load_rollback %s: planar Q4 pipelines were probed under rollback\n", tag);
            ++bad;
        }
    };

    run_load(/*autotune=*/0, /*force_m3=*/0, "AUTOTUNE=0");
    run_load(/*autotune=*/1, /*force_m3=*/1, "FORCE_M3=1");

    std::printf("drafter_load_rollback_zero_probe: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_synthetic_drafter_q4_planar_e2e(std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    SynthQ4Fixture fx(rng);
    const int TAP_N = 2 * fx.N;
    const int n_ctx = 40;
    const int n_new = 4;

    auto rand_f = [&](size_t n, float lim) {
        std::uniform_real_distribution<float> d(-lim, lim);
        std::vector<float> v(n);
        for (float& x : v) x = d(rng);
        return v;
    };
    const auto h_taps_ctx  = rand_f(static_cast<size_t>(n_ctx) * static_cast<size_t>(TAP_N), 0.5f);
    const auto h_taps_step = rand_f(static_cast<size_t>(n_new) * static_cast<size_t>(TAP_N), 0.5f);
    Buffer d_taps_ctx(h_taps_ctx), d_taps_step(h_taps_step);
    Buffer d_embed(fx.embed), d_head(fx.head);

    struct E2eOut {
        uint64_t vram_loaded = 0;
        std::vector<float> fn_solo;
        std::vector<int32_t> tok_solo;
        std::vector<float> prob_solo;
        std::vector<int32_t> tok_batch;
        std::vector<float> prob_batch;
    };

    auto run_mode = [&](bool planar_on, E2eOut& out, const char* tag) -> bool {
        md::df2_a10_set_override(1);
        md::df2_a10_q4_set_override(1);
        md::set_metal_df2_a10_q4_planar_for_test(planar_on ? 1 : 0);

        p::DFlash2Drafter d;
        p::DFlash2Drafter::LoadOptions opt;
        opt.quant = p::DFlash2Drafter::WeightQuant::kQ4_0;
        opt.target_n_layer = 8;
        std::string err;
        if (!d.load(fx.dir.string(), 0, err, opt) ||
            !d.bind_device_embed(d_embed.ptr, 0u, fx.V, err) ||
            !d.bind_head(d_head.ptr, 0u, fx.V, {}, err)) {
            std::printf("FAIL e2e %s load/bind: %s\n", tag, err.c_str());
            return false;
        }
        out.vram_loaded = d.vram_bytes();
        if (!d.context(d_taps_ctx.as<float>(), n_ctx, 0, err)) {
            std::printf("FAIL e2e %s context: %s\n", tag, err.c_str());
            return false;
        }
        const int nd = fx.B - 1;
        out.tok_solo.resize(static_cast<size_t>(nd));
        out.prob_solo.resize(static_cast<size_t>(nd));
        // Run twice: capture + Metal ICB replay
        if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, out.tok_solo.data(), out.prob_solo.data(), err) ||
            !d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, out.tok_solo.data(), out.prob_solo.data(), err)) {
            std::printf("FAIL e2e %s solo draft: %s\n", tag, err.c_str());
            return false;
        }
        if (!d.debug_final_hidden(out.fn_solo, err)) {
            std::printf("FAIL e2e %s debug_final_hidden: %s\n", tag, err.c_str());
            return false;
        }
        // Batched 2-slot (M=32) and 3-slot (M=48) forward (exercises M=32 & M=48 GEMM + fused GU + ICB replay!)
        for (int sl = 1; sl < 3; ++sl) {
            if (!d.copy_slot(0, sl, err)) {
                std::printf("FAIL e2e %s copy_slot(%d): %s\n", tag, sl, err.c_str());
                return false;
            }
        }
        p::DFlash2Drafter::BatchSlotReq breqs2[2]{};
        for (int i = 0; i < 2; ++i) {
            breqs2[i].slot = i;
            breqs2[i].row_off = 0;
            breqs2[i].n_new = 0;
            breqs2[i].pos0 = n_ctx + n_new;
            breqs2[i].anchor = 7 + i;
        }
        std::vector<int32_t> tok_b2(static_cast<size_t>(2 * nd));
        std::vector<float> prob_b2(static_cast<size_t>(2 * nd));
        if (!d.draft_batch(nullptr, breqs2, 2,
                           tok_b2.data(), prob_b2.data(), nd, err) ||
            !d.draft_batch(nullptr, breqs2, 2,
                           tok_b2.data(), prob_b2.data(), nd, err)) {
            std::printf("FAIL e2e %s draft_batch(M=32): %s\n", tag, err.c_str());
            return false;
        }

        p::DFlash2Drafter::BatchSlotReq breqs[3]{};
        for (int i = 0; i < 3; ++i) {
            breqs[i].slot = i;
            breqs[i].row_off = 0;
            breqs[i].n_new = (i == 0) ? 2 : 0;
            breqs[i].pos0 = n_ctx + n_new;
            breqs[i].anchor = 11 + i;
        }
        out.tok_batch.resize(static_cast<size_t>(3 * nd));
        out.prob_batch.resize(static_cast<size_t>(3 * nd));
        if (!d.draft_batch(d_taps_step.as<float>(), breqs, 3,
                           out.tok_batch.data(), out.prob_batch.data(), nd, err) ||
            !d.draft_batch(d_taps_step.as<float>(), breqs, 3,
                           out.tok_batch.data(), out.prob_batch.data(), nd, err)) {
            std::printf("FAIL e2e %s draft_batch(M=48): %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    E2eOut base{}, planar{};
    if (!run_mode(false, base, "base_q4") || !run_mode(true, planar, "planar_q4_n16")) {
        return 1;
    }
    if (planar.vram_loaded > base.vram_loaded) {
        std::printf("FAIL e2e zero-VRAM: planar=%llu > base=%llu\n",
                    static_cast<unsigned long long>(planar.vram_loaded),
                    static_cast<unsigned long long>(base.vram_loaded));
        ++bad;
    }
    std::vector<double> ref_fn(base.fn_solo.begin(), base.fn_solo.end());
    const ErrStats fn_st = compute_stats(planar.fn_solo.data(), ref_fn.data(), ref_fn.size());
    if (fn_st.nan_inf > 0 || fn_st.cos < 0.99999 || fn_st.rel_l2 > 2e-3) {
        std::printf("FAIL e2e solo fn parity: nan=%zu cos=%.7f rel=%.2e max=%.2e\n",
                    fn_st.nan_inf, fn_st.cos, fn_st.rel_l2, fn_st.max_abs);
        ++bad;
    }
    std::vector<double> ref_pb(base.prob_batch.begin(), base.prob_batch.end());
    const ErrStats pb_st = compute_stats(planar.prob_batch.data(), ref_pb.data(), ref_pb.size());
    if (pb_st.nan_inf > 0 || pb_st.cos < 0.9999 || pb_st.rel_l2 > 5e-3) {
        std::printf("FAIL e2e batch(M=48) prob parity: nan=%zu cos=%.7f rel=%.2e\n",
                    pb_st.nan_inf, pb_st.cos, pb_st.rel_l2);
        ++bad;
    }
    if (planar.tok_solo != base.tok_solo || planar.tok_batch != base.tok_batch) {
        std::printf("FAIL e2e greedy draft token mismatch between planar_q4_n16 and baseline df2_a10_q4\n");
        ++bad;
    }

    std::printf("synthetic_drafter_q4_planar_e2e (vram %llu vs %llu, fn cos=%.7f): %s\n",
                static_cast<unsigned long long>(planar.vram_loaded),
                static_cast<unsigned long long>(base.vram_loaded),
                fn_st.cos, bad ? "FAIL" : "OK");
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    std::mt19937 rng(20261231u);

    // 1. Pure host policy & picker checks + fail-closed zero-probe checks MUST run first!
    bad += test_host_policy_and_pickers();
    bad += test_fail_closed_zero_probe();
    bad += test_cpu_bf16_to_tile_q4_exact(rng);

    const bool is_a10 = md::hw_topo().is_apple10 && g::metal::optimize();
    if (!is_a10) {
        std::printf("df2_a10_q4_planar_parity (non-Apple10 host: CPU + fail-closed only): %s\n",
                    bad ? "FAIL" : "OK");
        return bad ? 1 : 0;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    struct StreamGuard {
        g::Stream st = nullptr;
        ~StreamGuard() { if (st) (void) g::stream_destroy(st); }
    } sg{s};

    // 2. End-to-end load rollback under AUTOTUNE=0 & FORCE_M3=1 (MUST run before GPU probing!)
    bad += test_drafter_load_rollback_zero_probe(rng);

    bad += test_gpu_all9_parity_and_icb(s, rng);
    bad += test_synthetic_drafter_q4_planar_e2e(rng);

    std::printf("df2_a10_q4_planar_parity: %s\n", bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}
