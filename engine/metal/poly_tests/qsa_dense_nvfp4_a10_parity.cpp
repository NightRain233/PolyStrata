// metal/poly_tests/qsa_dense_nvfp4_a10_parity.cpp - Unit parity, synthetic topology policy,
// edge-case coverage, and 3x Metal ICB Graph replay for Apple10 dense causal NVFP4-G16 attention
// (qsa_a10_dense_nvfp4.*).
//
// Runs live GPU parity on BOTH non-Apple10 (e.g. M4) and Apple10 via override / metal_detail raw
// launchers while verifying strict Apple9 / AUTOTUNE=0 / FORCE_M3 fallback with 0 extra scratch.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "../src/poly/qsa_a10_dense_nvfp4.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kDim = 256;
constexpr int kNKv = 2;

constexpr const char* kAllPipelines[] = {
    "q4_a10_dense_nvfp4_split",
    "q4_a10_dense_nvfp4_split_fexp",
    "q4_a10_dense_nvfp4_split_ring",
    "q4_a10_dense_nvfp4_split_ring_fexp",
    "q4_a10_dense_nvfp4_split_cow",
    "q4_a10_dense_nvfp4_split_cow_fexp",
    "q4_a10_dense_nvfp4_split_tree16",
    "q4_a10_dense_nvfp4_split_tree16_fexp",
    "q4_a10_dense_nvfp4_split_tree16_cow",
    "q4_a10_dense_nvfp4_split_tree16_cow_fexp",
    "q4_a10_dense_nvfp4_split_tree16_slut",
    "q4_a10_dense_nvfp4_split_tree16_slut_fexp",
    "q4_a10_dense_nvfp4_split_tree16_cow_slut",
    "q4_a10_dense_nvfp4_split_tree16_cow_slut_fexp",
    "q4_a10_dense_nvfp4_merge",
    "q4_a10_dense_nvfp4_merge_gate_half",
};

struct MetricResult {
    float max_abs = 0.0f;
    double cos_sim = 1.0;
    int nonfin = 0;
    bool ok = true;
};

MetricResult compare_metrics(const std::vector<float>& got, const std::vector<float>& ref,
                             float max_abs_tol, double min_cos) {
    MetricResult r{};
    if (got.size() != ref.size()) {
        r.ok = false;
        return r;
    }
    double dot = 0.0;
    double ng = 0.0;
    double nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++r.nonfin;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > r.max_abs) r.max_abs = d;
        dot += double(got[i]) * double(ref[i]);
        ng += double(got[i]) * double(got[i]);
        nr += double(ref[i]) * double(ref[i]);
    }
    if (ng == 0.0 && nr == 0.0) {
        r.cos_sim = (r.max_abs == 0.0f) ? 1.0 : 0.0;
    } else if (ng == 0.0 || nr == 0.0) {
        r.cos_sim = 0.0;
    } else {
        r.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    }
    r.ok = (r.nonfin == 0) && (r.max_abs <= max_abs_tol) && (r.cos_sim >= min_cos);
    return r;
}

int check_parity(const std::vector<float>& got, const std::vector<float>& ref,
                 const char* label, float max_abs_tol = 1e-3f, double min_cos = 0.999999) {
    const MetricResult r = compare_metrics(got, ref, max_abs_tol, min_cos);
    if (!r.ok) {
        std::printf("FAIL %-56s max_abs=%.3e cos=%.9f nonfin=%d (tol=%.1e cos>=%.6f)\n",
                    label, r.max_abs, r.cos_sim, r.nonfin, max_abs_tol, min_cos);
        return 1;
    }
    return 0;
}

int check_bit_exact(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        std::printf("FAIL %-56s bit-exact mismatch\n", label);
        return 1;
    }
    return 0;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct Nvfp4Pool {
    int n_cells = 0;
    size_t row_bytes = 0;
    std::vector<uint8_t> h_k;
    std::vector<uint8_t> h_v;
    Buffer d_k;
    Buffer d_v;

    Nvfp4Pool(int cells, std::mt19937& rng, float val_scale = 0.8f)
        : n_cells(cells),
          row_bytes(p::kv_nvfp4_bytes_per_row(kNKv, kDim)),
          h_k(size_t(cells) * row_bytes, uint8_t(0)),
          h_v(size_t(cells) * row_bytes, uint8_t(0)),
          d_k(std::max<size_t>(64, h_k.size())),
          d_v(std::max<size_t>(64, h_v.size())) {
        const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
        std::uniform_real_distribution<float> dist(-val_scale, val_scale);
        std::vector<float> tmp(kDim);
        for (int r = 0; r < cells; ++r) {
            for (int h = 0; h < kNKv; ++h) {
                for (int d = 0; d < kDim; ++d) tmp[size_t(d)] = dist(rng);
                p::kv_nvfp4_quantize_head_host(
                    tmp.data(), kDim, h_k.data() + size_t(r) * row_bytes + size_t(h) * hb);
                for (int d = 0; d < kDim; ++d) tmp[size_t(d)] = dist(rng);
                p::kv_nvfp4_quantize_head_host(
                    tmp.data(), kDim, h_v.data() + size_t(r) * row_bytes + size_t(h) * hb);
            }
        }
        // Inject edge-case UE4M3 scale bytes into cell 0 (zero, subnormals, min normal, NaN, negative).
        if (cells > 0) {
            const uint8_t edge_sc[6] = {0x00u, 0x01u, 0x07u, 0x08u, 0x7Fu, 0x80u};
            for (int h = 0; h < kNKv; ++h) {
                uint8_t* kp = h_k.data() + size_t(h) * hb;
                uint8_t* vp = h_v.data() + size_t(h) * hb;
                for (int g = 0; g < 6; ++g) {
                    kp[128u + size_t(g)] = edge_sc[g];
                    vp[128u + size_t(g)] = edge_sc[5 - g];
                }
            }
        }
        d_k.put(h_k.data(), h_k.size());
        d_v.put(h_v.data(), h_v.size());
    }
};

struct PolicyRestoreGuard {
    ~PolicyRestoreGuard() {
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_qsa_decode_v4_override_for_test(-1);
        p::metal_qsa_a10_fast_set_override(-1);
        p::metal_qsa_a10_fexp_set_override(-1);
        p::metal_qsa_a10_dense_nvfp4_set_override(-1);
        p::metal_qsa_a10_dense_nvfp4_merge_gate_half_set_override(-1);
    }
};

float half_bits_to_float(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) {
            f = s;
        } else {
            uint32_t mm = m;
            int exp = -14;
            while ((mm & 0x0400u) == 0u) {
                mm <<= 1;
                --exp;
            }
            mm &= 0x03FFu;
            f = s | (uint32_t(exp + 127) << 23) | (mm << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

struct HalfCompareResult {
    float max_abs = 0.0f;
    uint32_t max_ulp = 0u;
    size_t n_diff_bits = 0u;
    int nonfin = 0;
    bool ok = true;
};

HalfCompareResult compare_half_bits(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                                    uint32_t max_ulp_tol = 1u) {
    HalfCompareResult r{};
    if (got.size() != ref.size()) {
        r.ok = false;
        return r;
    }
    auto ordered_key = [](uint16_t h) -> int32_t {
        return (h & 0x8000u) ? -int32_t(h & 0x7FFFu) : int32_t(h);
    };
    for (size_t i = 0; i < ref.size(); ++i) {
        const uint16_t g = got[i];
        const uint16_t t = ref[i];
        if (g != t) ++r.n_diff_bits;
        const float fg = half_bits_to_float(g);
        const float ft = half_bits_to_float(t);
        if (!std::isfinite(fg) || !std::isfinite(ft)) {
            ++r.nonfin;
            continue;
        }
        const float d = std::fabs(fg - ft);
        if (d > r.max_abs) r.max_abs = d;
        if (g != t) {
            const int32_t diff = ordered_key(g) - ordered_key(t);
            const uint32_t ulp = uint32_t(diff < 0 ? -diff : diff);
            if (ulp > r.max_ulp) r.max_ulp = ulp;
        }
    }
    r.ok = (r.nonfin == 0) && (r.max_ulp <= max_ulp_tol);
    return r;
}

int check_compile_all_pipelines() {
    const auto& src = md::qsa_a10_dense_nvfp4_source();
    int bad = 0;
    for (const char* fn : kAllPipelines) {
        std::string err;
        auto* pso = g::metal::pipeline("poly_qsa_a10_dense_nvfp4", src.c_str(), fn, err, /*fast_math=*/false);
        if (!pso) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    std::printf("[%s] compile-check: %zu/%zu qsa_a10_dense_nvfp4.metal pipelines (fast_math=false)\n",
                bad ? "FAIL" : "PASS", std::size(kAllPipelines) - size_t(bad), std::size(kAllPipelines));
    return bad;
}

int test_synthetic_policy_and_guards(g::Stream s) {
    PolicyRestoreGuard restore;
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    const bool opt = g::metal::optimize();
    const bool env_qsa_fast_set = (std::getenv("STRATA_METAL_QSA_A10_FAST") != nullptr);

    // 1. Synthetic Apple9 M4 16 GiB: must stay OFF regardless of autotune or qsa_a10_fast override.
    md::MetalHwTopo a9_m4{};
    a9_m4.is_apple10 = false;
    a9_m4.is_apple11 = false;
    a9_m4.gpu_gen = 16;
    a9_m4.gpu_cores = 10;
    a9_m4.host_ram_bytes = uint64_t(16) << 30;
    md::set_hw_topo_override_for_test(&a9_m4);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    p::metal_qsa_a10_dense_nvfp4_set_override(-1);
    p::metal_qsa_a10_fast_set_override(-1);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(), "Apple9 M4 default must be OFF");
    p::metal_qsa_a10_fast_set_override(1);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(), "Apple9 M4 must stay OFF even if qsa_a10_fast=1");
    p::q4_qsa_a10_dense_nvfp4_warm_pipelines();  // no-op on non-Apple10

    // 2. Synthetic Apple9 M3 24 GiB: must stay OFF.
    md::MetalHwTopo a9_m3{};
    a9_m3.is_apple10 = false;
    a9_m3.is_apple11 = false;
    a9_m3.gpu_gen = 15;
    a9_m3.gpu_cores = 10;
    a9_m3.host_ram_bytes = uint64_t(24) << 30;
    md::set_hw_topo_override_for_test(&a9_m3);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(), "Apple9 M3 24G must stay OFF");

    // 2b. Excluded/unmeasured Apple10 SKUs (apple10-m5-16g 8c/16G, apple10-stream-base 10c/16G,
    //     and unmeasured apple10-base-64g+ 32c/64G): must stay OFF even with autotune=1 & qsa_a10_fast=1.
    md::MetalHwTopo a10_m5_8c_16g{};
    a10_m5_8c_16g.is_apple10 = true;
    a10_m5_8c_16g.is_apple11 = false;
    a10_m5_8c_16g.gpu_gen = 17;
    a10_m5_8c_16g.gpu_cores = 8;
    a10_m5_8c_16g.host_ram_bytes = uint64_t(16) << 30;
    md::set_hw_topo_override_for_test(&a10_m5_8c_16g);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    p::metal_qsa_a10_dense_nvfp4_set_override(-1);
    p::metal_qsa_a10_fast_set_override(1);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-m5-16g (8c, 16 GiB) must stay OFF even with autotune=1 & qsa_a10_fast=1");
    p::q4_qsa_a10_dense_nvfp4_warm_pipelines();

    md::MetalHwTopo a10_10c_16g{};
    a10_10c_16g.is_apple10 = true;
    a10_10c_16g.is_apple11 = false;
    a10_10c_16g.gpu_gen = 17;
    a10_10c_16g.gpu_cores = 10;
    a10_10c_16g.host_ram_bytes = uint64_t(16) << 30;
    md::set_hw_topo_override_for_test(&a10_10c_16g);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-stream-base (10c, 16 GiB) must stay OFF even with autotune=1 & qsa_a10_fast=1");
    p::q4_qsa_a10_dense_nvfp4_warm_pipelines();

    md::MetalHwTopo a10_base_32c_64g{};
    a10_base_32c_64g.is_apple10 = true;
    a10_base_32c_64g.is_apple11 = false;
    a10_base_32c_64g.gpu_gen = 17;
    a10_base_32c_64g.gpu_cores = 32;
    a10_base_32c_64g.host_ram_bytes = uint64_t(64) << 30;
    md::set_hw_topo_override_for_test(&a10_base_32c_64g);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-base-64g+ (32c, 64 GiB) must stay OFF even with autotune=1 & qsa_a10_fast=1");
    p::q4_qsa_a10_dense_nvfp4_warm_pipelines();

    // 2c. Verified Apple10 Pro 20c / 64 GiB (apple10-64g+): turns ON matching optimize() under autotune=1 & force_m3=0,
    //     and respects AUTOTUNE=0, FORCE_M3=1, QSA_A10_FAST=0, and override(0) rollback.
    md::MetalHwTopo a10_pro_64g{};
    a10_pro_64g.is_apple10 = true;
    a10_pro_64g.is_apple11 = false;
    a10_pro_64g.gpu_gen = 17;
    a10_pro_64g.gpu_cores = 20;
    a10_pro_64g.host_ram_bytes = uint64_t(64) << 30;
    md::set_hw_topo_override_for_test(&a10_pro_64g);
    p::metal_qsa_a10_dense_nvfp4_set_override(-1);
    p::metal_qsa_a10_fast_set_override(-1);

    md::set_metal_autotune_override_for_test(0);
    md::set_metal_force_m3_override_for_test(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-64g+ (20c, 64 GiB) with AUTOTUNE=0 must be OFF");
    p::metal_qsa_a10_fast_set_override(1);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-64g+ (20c, 64 GiB) with AUTOTUNE=0 must stay OFF even if QSA_A10_FAST=1");

    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    p::metal_qsa_a10_fast_set_override(-1);
    if (!env_qsa_fast_set) {
        expect(p::metal_qsa_a10_dense_nvfp4_enabled() == opt,
               "apple10-64g+ (20c, 64 GiB) 0-env default (autotune=1, force_m3=0) must match optimize()");
    }

    md::set_metal_force_m3_override_for_test(1);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-64g+ (20c, 64 GiB) with FORCE_M3=1 must be OFF");

    md::set_metal_force_m3_override_for_test(0);
    p::metal_qsa_a10_fast_set_override(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-64g+ (20c, 64 GiB) with QSA_A10_FAST=0 must be OFF");

    p::metal_qsa_a10_fast_set_override(1);
    expect(p::metal_qsa_a10_dense_nvfp4_enabled() == opt,
           "apple10-64g+ (20c, 64 GiB) with QSA_A10_FAST=1 must match optimize()");

    p::metal_qsa_a10_dense_nvfp4_set_override(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-64g+ (20c, 64 GiB) with override(0) must force OFF");
    p::metal_qsa_a10_dense_nvfp4_set_override(-1);

    // 3. Synthetic Apple10 Ultra 128 GiB & 256 GiB: turns ON, and respects AUTOTUNE=0, FORCE_M3=1, QSA_A10_FAST=0, and override.
    md::MetalHwTopo a10_ultra{};
    a10_ultra.is_apple10 = true;
    a10_ultra.is_apple11 = false;
    a10_ultra.gpu_gen = 17;
    a10_ultra.gpu_cores = 64;
    a10_ultra.host_ram_bytes = uint64_t(128) << 30;
    md::set_hw_topo_override_for_test(&a10_ultra);
    p::metal_qsa_a10_fast_set_override(-1);

    md::set_metal_autotune_override_for_test(0);
    if (!env_qsa_fast_set) {
        expect(!p::metal_qsa_a10_dense_nvfp4_enabled(), "Apple10 Ultra with AUTOTUNE=0 must be OFF");
    }

    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_dense_nvfp4_set_override(-1);
    if (!env_qsa_fast_set) {
        expect(p::metal_qsa_a10_dense_nvfp4_enabled() == opt,
               "Apple10 Ultra 0-env default (autotune=1, force_m3=0) must match optimize()");
    }

    md::set_metal_force_m3_override_for_test(1);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(), "Apple10 Ultra with FORCE_M3=1 must be OFF");

    md::set_metal_force_m3_override_for_test(0);
    p::metal_qsa_a10_fast_set_override(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(), "Apple10 Ultra with QSA_A10_FAST=0 must be OFF");

    p::metal_qsa_a10_fast_set_override(1);
    expect(p::metal_qsa_a10_dense_nvfp4_enabled() == opt, "Apple10 Ultra 128G with QSA_A10_FAST=1 must match optimize()");

    a10_ultra.host_ram_bytes = uint64_t(256) << 30;
    md::set_hw_topo_override_for_test(&a10_ultra);
    expect(p::metal_qsa_a10_dense_nvfp4_enabled() == opt, "Apple10 Ultra 256G with QSA_A10_FAST=1 must match optimize()");

    p::metal_qsa_a10_dense_nvfp4_set_override(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(), "override(0) must force OFF");

    // 4. Synthetic Apple11 (gen 18): must stay OFF even when qsa_a10_fast=1.
    md::MetalHwTopo a11{};
    a11.is_apple10 = true;
    a11.is_apple11 = true;
    a11.gpu_gen = 18;
    a11.gpu_cores = 64;
    a11.host_ram_bytes = uint64_t(128) << 30;
    md::set_hw_topo_override_for_test(&a11);
    p::metal_qsa_a10_dense_nvfp4_set_override(-1);
    p::metal_qsa_a10_fast_set_override(1);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(), "Apple11 must stay OFF even with qsa_a10_fast=1");

    // 5. Split-K closed-form saturation checks.
    const size_t part_ok = size_t(16) * 16u * 32u * size_t(kDim + 2);
    expect(md::qsa_a10_dense_nvfp4_pick_splits(4, 16, 2, 256, 680, part_ok, 20) == 5,
           "solo_600 rows=4 20c Pro should pick 5 splits (target_tgs=40, base_tgs=8)");
    expect(md::qsa_a10_dense_nvfp4_pick_splits(4, 16, 2, 256, 680, part_ok, 64) == 16,
           "solo_600 rows=4 64c should pick 16 splits (128 TGs)");
    expect(md::qsa_a10_dense_nvfp4_pick_splits(8, 16, 2, 256, 680, part_ok, 64) == 8,
           "solo_600 rows=8 64c should pick 8 splits (128 TGs)");
    expect(md::qsa_a10_dense_nvfp4_pick_splits(4, 16, 2, 256, 1, part_ok, 64) == 1,
           "max_keys=1 should clamp to 1 split");
    expect(md::qsa_a10_dense_nvfp4_pick_splits(4, 16, 2, 256, 680, size_t(4) * 16u * size_t(kDim + 2) - 1u, 64) == 0,
           "insufficient part_floats must return 0");
    expect(md::qsa_a10_dense_nvfp4_pick_splits(4, 32, 2, 256, 680, part_ok, 64) == 0,
           "G=16 must be ineligible");
    expect(md::qsa_a10_dense_nvfp4_pick_splits(4, 16, 2, 128, 680, part_ok, 64) == 0,
           "dim!=256 must be ineligible");

    // 6. Eligibility guard fallbacks (whole, ml_out, null/small part_buf, rows>16, G>8, dim!=256).
    Buffer dQ(4u * 16u * kDim * 4u), dK(64u * p::kv_nvfp4_bytes_per_row(kNKv, kDim)),
           dV(64u * p::kv_nvfp4_bytes_per_row(kNKv, kDim)), dOut(4u * 16u * kDim * 4u),
           dPart(part_ok * 4u), dMl(4u * 16u * 2u * 4u);
    p::metal_qsa_a10_dense_nvfp4_set_override(1);
    expect(!p::q4_qsa_a10_dense_nvfp4_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                          dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                          /*whole=*/true, nullptr, 0, 0, nullptr, nullptr),
           "whole=true must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                          dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                          false, nullptr, 0, 0, dMl.as(), nullptr),
           "ml_out!=nullptr must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                          nullptr, 0, 256, 16, 2, 0.0625f, s,
                                          false, nullptr, 0, 0, nullptr, nullptr),
           "part_buf==nullptr must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                          dPart.as(), 100, 256, 16, 2, 0.0625f, s,
                                          false, nullptr, 0, 0, nullptr, nullptr),
           "part_floats too small must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 17, dOut.as(),
                                          dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                          false, nullptr, 0, 0, nullptr, nullptr),
           "rows>16 must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                          dPart.as(), part_ok, 256, 32, 2, 0.0625f, s,
                                          false, nullptr, 0, 0, nullptr, nullptr),
           "G>8 must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                          dPart.as(), part_ok, 128, 16, 2, 0.0625f, s,
                                          false, nullptr, 0, 0, nullptr, nullptr),
           "dim!=256 must return false");

    // 7. Tree16 eligibility guards (null mask, misaligned mask, ring != 0, rows out of range, override=0).
    Buffer dTree(sizeof(p::PolyTreeSpec16));
    p::PolyTreeSpec16 hTree{};
    p::fill_linear_poly_tree16(&hTree, 4);
    dTree.put(&hTree, sizeof(hTree));
    const uint16_t* dMask = dTree.as<p::PolyTreeSpec16>()->mask;
    const auto* misMask = reinterpret_cast<const uint16_t*>(reinterpret_cast<uintptr_t>(dMask) + 1u);
    expect(!p::q4_qsa_a10_dense_nvfp4_tree16_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                                 dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                                 nullptr, 0, 0, nullptr, nullptr),
           "tree16: null tree_masks must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_tree16_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                                 dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                                 nullptr, 0, 0, nullptr, misMask),
           "tree16: misaligned tree_masks must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_tree16_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                                 dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                                 nullptr, 0, 64, nullptr, dMask),
           "tree16: ring!=0 must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_tree16_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 17, dOut.as(),
                                                 dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                                 nullptr, 0, 0, nullptr, dMask),
           "tree16: rows>16 must return false");
    expect(!p::q4_qsa_a10_dense_nvfp4_tree16_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), -1, 4, dOut.as(),
                                                 dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                                 nullptr, 0, 0, nullptr, dMask),
           "tree16: negative host pos must return false");
    p::metal_qsa_a10_dense_nvfp4_set_override(0);
    expect(!p::q4_qsa_a10_dense_nvfp4_tree16_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                                 dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                                 nullptr, 0, 0, nullptr, dMask),
           "tree16: override=0 must return false");

    // 8. Synthetic MetalHwTopo policy matrix for merge_gate_half (strictly Ultra >= 96 GiB + autotune + !force_m3 + v4 + dense_nvfp4).
    p::metal_qsa_a10_dense_nvfp4_merge_gate_half_set_override(-1);
    p::metal_qsa_a10_dense_nvfp4_set_override(-1);
    p::metal_qsa_a10_fast_set_override(-1);
    md::set_metal_qsa_decode_v4_override_for_test(1);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);

    md::set_hw_topo_override_for_test(&a9_m4);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: apple9-m4-16g must be OFF");
    md::set_hw_topo_override_for_test(&a10_m5_8c_16g);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: apple10-m5-16g must be OFF");
    md::set_hw_topo_override_for_test(&a10_base_32c_64g);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: apple10-base-64g+ must be OFF");
    md::set_hw_topo_override_for_test(&a10_pro_64g);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: apple10-64g+ (Pro 20c/64G) must be OFF");
    md::set_hw_topo_override_for_test(&a11);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: apple11 must be OFF");

    a10_ultra.host_ram_bytes = uint64_t(128) << 30;
    md::set_hw_topo_override_for_test(&a10_ultra);
    if (!env_qsa_fast_set) {
        expect(p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled() == opt,
               "mgh: apple10-ultra-96g+ 128G must match optimize()");
    }
    a10_ultra.host_ram_bytes = uint64_t(256) << 30;
    md::set_hw_topo_override_for_test(&a10_ultra);
    if (!env_qsa_fast_set) {
        expect(p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled() == opt,
               "mgh: apple10-ultra-96g+ 256G must match optimize()");
    }

    // Rollback switches on Ultra must all force OFF.
    md::set_metal_autotune_override_for_test(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: AUTOTUNE=0 must force OFF");
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(1);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: FORCE_M3=1 must force OFF");
    md::set_metal_force_m3_override_for_test(0);
    p::metal_qsa_a10_fast_set_override(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: QSA_A10_FAST=0 must force OFF");
    p::metal_qsa_a10_fast_set_override(1);
    md::set_metal_qsa_decode_v4_override_for_test(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: QSA_DECODE_V4=0 must force OFF");
    md::set_metal_qsa_decode_v4_override_for_test(1);
    p::metal_qsa_a10_dense_nvfp4_merge_gate_half_set_override(0);
    expect(!p::metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled(),
           "mgh: override(0) must force OFF");

    // 9. Alignment & null fail-closed guards for merge_gate_half: must leave *out_xh_ready == false and still write exact dOut.
    {
        const size_t n_rows = 4u, n_head = 16u;
        Buffer dGate(n_rows * n_head * 512u * sizeof(float));
        Buffer dXh(n_rows * n_head * 256u * sizeof(uint16_t) + 16u);
        Buffer dRef(n_rows * n_head * 256u * sizeof(float));
        const auto* misGate = reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(dGate.as<float>()) + 4u);
        void* misXh = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(dXh.as<uint8_t>()) + 2u);
        bool ready = true;

        p::metal_qsa_a10_dense_nvfp4_set_override(1);
        p::metal_qsa_a10_dense_nvfp4_merge_gate_half_set_override(1);

        // Baseline ungated merge output.
        dRef.put(std::vector<float>(n_rows * n_head * 256u, 0.0f).data(), n_rows * n_head * 256u * sizeof(float));
        expect(md::qsa_a10_dense_nvfp4_raw(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dRef.as(),
                                           dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                           false, nullptr, 0, 0, nullptr, nullptr, false, 8),
               "mgh guard ref launch");
        ck(g::stream_synchronize(s));
        auto ref_out = dRef.read<float>(n_rows * n_head * 256u);

        auto check_fail_closed = [&](const float* g, int64_t g_off, int64_t g_str, void* xh, const char* msg) {
            ready = true;
            expect(p::q4_qsa_a10_dense_nvfp4_try(dQ.as(), dK.as<uint8_t>(), dV.as<uint8_t>(), 10, 4, dOut.as(),
                                                 dPart.as(), part_ok, 256, 16, 2, 0.0625f, s,
                                                 false, nullptr, 0, 0, nullptr, nullptr,
                                                 g, g_off, g_str, xh, &ready),
                   msg);
            expect(!ready, msg);
            ck(g::stream_synchronize(s));
            bad += check_parity(dOut.read<float>(n_rows * n_head * 256u), ref_out, msg, 1e-5f, 0.9999999);
        };
        check_fail_closed(nullptr, 256, 512, dXh.as<void>(), "mgh null gate must fail closed");
        check_fail_closed(dGate.as<float>(), 256, 512, nullptr, "mgh null out_xh must fail closed");
        check_fail_closed(misGate, 256, 512, dXh.as<void>(), "mgh unaligned gate ptr must fail closed");
        check_fail_closed(dGate.as<float>(), 257, 512, dXh.as<void>(), "mgh unaligned gate_col_off must fail closed");
        check_fail_closed(dGate.as<float>(), 256, 510, dXh.as<void>(), "mgh unaligned gate_stride must fail closed");
        check_fail_closed(dGate.as<float>(), 256, 252, dXh.as<void>(), "mgh gate_stride < 256 must fail closed");
        check_fail_closed(dGate.as<float>(), 260, 512, dXh.as<void>(), "mgh gate_col_off+256 > stride must fail closed");
        check_fail_closed(dGate.as<float>(), -4, 512, dXh.as<void>(), "mgh negative gate_col_off must fail closed");
        check_fail_closed(dGate.as<float>(), 256, 512, misXh, "mgh unaligned out_xh must fail closed");
        void* overlapXh = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(dGate.as<uint8_t>()) + 16u);
        check_fail_closed(dGate.as<float>(), 256, 512, overlapXh, "mgh out_xh overlapping gate must fail closed");
    }

    std::printf("[%s] synthetic MetalHwTopo policy + eligibility guards\n", bad ? "FAIL" : "PASS");
    return bad;
}

int test_parity_matrix(g::Stream s, std::mt19937& rng) {
    PolicyRestoreGuard restore;
    int bad = 0;
    int n_cases = 0;

    constexpr int kMaxCells = 2048;
    constexpr int kRing = 512;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t part_floats = size_t(16) * size_t(16) * size_t(64) * size_t(kDim + 2);

    Nvfp4Pool main_pool(kMaxCells, rng, 0.75f);
    Nvfp4Pool pfx_pool(1024, rng, 0.65f);
    Nvfp4Pool ring_pool(kRing, rng, 0.70f);
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_at(sizeof(long long));

    auto run_compare = [&](const char* label, const Buffer& d_q,
                           const uint8_t* k_ptr, const uint8_t* v_ptr,
                           int64_t pos, int rows, int n_head,
                           const long long* at_ptr, int room, int ring,
                           const p::QsaKv2Seg* pfx, bool fexp, int force_splits = 0) {
        const size_t n_out = size_t(rows) * size_t(n_head) * size_t(kDim);
        Buffer d_ref(n_out * sizeof(float));
        Buffer d_got(n_out * sizeof(float));
        std::vector<float> poison(n_out, std::numeric_limits<float>::quiet_NaN());
        d_ref.put(poison.data(), n_out * sizeof(float));
        d_got.put(poison.data(), n_out * sizeof(float));

        // Baseline: q4_attend_nvfp4 with fast path forced OFF.
        p::metal_qsa_a10_dense_nvfp4_set_override(0);
        p::q4_attend_nvfp4(d_q.as<float>(), k_ptr, v_ptr, pos, rows, d_ref.as<float>(),
                           d_part.as<float>(), part_floats, kDim, n_head, kNKv, scale, s,
                           false, at_ptr, room, ring, nullptr, pfx);

        // Candidate: either raw (for explicit fexp/force_splits) or through q4_attend_nvfp4 with override ON.
        if (force_splits > 0) {
            const bool ok = md::qsa_a10_dense_nvfp4_raw(
                d_q.as<float>(), k_ptr, v_ptr, pos, rows, d_got.as<float>(),
                d_part.as<float>(), part_floats, kDim, n_head, kNKv, scale, s,
                false, at_ptr, room, ring, nullptr, pfx, fexp, force_splits);
            if (!ok) {
                std::printf("FAIL %-56s raw launcher returned false\n", label);
                ++bad;
                return;
            }
        } else {
            // Exercise the full q4_attend_nvfp4() hook with synthetic Apple10 topo so fexp policy routes naturally.
            md::MetalHwTopo a10{};
            a10.is_apple10 = true;
            a10.is_apple11 = false;
            a10.gpu_gen = 17;
            a10.gpu_cores = 64;
            a10.host_ram_bytes = uint64_t(128) << 30;
            md::set_hw_topo_override_for_test(&a10);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_fexp_set_override(fexp ? 1 : 0);
            p::metal_qsa_a10_dense_nvfp4_set_override(1);
            p::q4_attend_nvfp4(d_q.as<float>(), k_ptr, v_ptr, pos, rows, d_got.as<float>(),
                               d_part.as<float>(), part_floats, kDim, n_head, kNKv, scale, s,
                               false, at_ptr, room, ring, nullptr, pfx);
            md::set_hw_topo_override_for_test(nullptr);
        }

        ck(g::stream_synchronize(s));
        auto ref = d_ref.read<float>(n_out);
        auto got = d_got.read<float>(n_out);
        bad += check_parity(got, ref, label, 1e-3f, 0.999999);
        ++n_cases;
    };

    // Pre-generate Q buffers for max rows=16 and G in {4, 8}.
    const std::vector<float> h_q16_g8 = rand_vec(16u * 16u * kDim, rng, -0.6f, 0.6f);
    const std::vector<float> h_q16_g4 = rand_vec(16u * 8u * kDim, rng, -0.6f, 0.6f);
    Buffer d_q_g8(h_q16_g8);
    Buffer d_q_g4(h_q16_g4);

    // 1. Core matrix: rows x ctx x G x fexp (at == nullptr, ring == 0, has_cow == false).
    const int rows_list[] = {1, 4, 8, 12, 16};
    const int ctx_list[] = {1, 15, 16, 63, 64, 65, 680, 1024, 2047};
    for (int G : {4, 8}) {
        const int n_head = G * kNKv;
        const Buffer& d_q = (G == 8) ? d_q_g8 : d_q_g4;
        for (int rows : rows_list) {
            for (int ctx : ctx_list) {
                const int64_t pos = int64_t(ctx) - int64_t(rows);
                for (bool fexp : {false, true}) {
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "dense G=%d r=%d ctx=%d pos=%lld fexp=%d",
                                  G, rows, ctx, (long long) pos, int(fexp));
                    run_compare(lbl, d_q, main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                                pos, rows, n_head, nullptr, 0, 0, nullptr, fexp);
                }
            }
        }
    }

    // 2. Device position `at != nullptr` with room > live *at (including mixed n_valid<=0).
    for (int rows : {1, 4, 8, 16}) {
        for (int64_t live_pos : {int64_t(-2), int64_t(0), int64_t(15), int64_t(676), int64_t(2031)}) {
            const long long pval = (long long) live_pos;
            d_at.put(&pval, sizeof(pval));
            for (bool fexp : {false, true}) {
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "at!=null G=8 r=%d *at=%lld room=2048 fexp=%d",
                              rows, (long long) live_pos, int(fexp));
                // Pass deliberately stale host pos=123 to prove kernel reads live *at.
                run_compare(lbl, d_q_g8, main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                            123, rows, 16, d_at.as<long long>(), 2048, 0, nullptr, fexp);
            }
        }
    }

    // 3. Ring buffer wrap (ring == 512) for wrapped and unwrapped contexts, G in {4, 8}, fexp in {false, true}.
    for (int G : {4, 8}) {
        const int n_head = G * kNKv;
        const Buffer& d_q = (G == 8) ? d_q_g8 : d_q_g4;
        for (int rows : {1, 4, 8, 16}) {
            for (int ctx : {65, 512, 680, 1024, 2047}) {
                const int64_t pos = int64_t(ctx) - int64_t(rows);
                for (bool fexp : {false, true}) {
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "ring=512 G=%d r=%d ctx=%d fexp=%d", G, rows, ctx, int(fexp));
                    run_compare(lbl, d_q, ring_pool.d_k.as<uint8_t>(), ring_pool.d_v.as<uint8_t>(),
                                pos, rows, n_head, nullptr, 0, kRing, nullptr, fexp);
                }
            }
        }
    }

    // 4. 2-segment KV CoW (has_cow == true) with unaligned pfx_len in {37, 513, 680}.
    for (int pfx_len : {37, 513, 680}) {
        p::QsaKv2Seg pfx{};
        pfx.k_nvfp4 = pfx_pool.d_k.as<uint8_t>();
        pfx.v_nvfp4 = pfx_pool.d_v.as<uint8_t>();
        pfx.pfx_len = pfx_len;
        for (int G : {4, 8}) {
            const int n_head = G * kNKv;
            const Buffer& d_q = (G == 8) ? d_q_g8 : d_q_g4;
            for (int rows : {1, 4, 8, 16}) {
                for (int ctx : {15, 65, 680, 1024, 2047}) {
                    const int64_t pos = int64_t(ctx) - int64_t(rows);
                    for (bool fexp : {false, true}) {
                        char lbl[96];
                        std::snprintf(lbl, sizeof lbl, "cow pfx=%d G=%d r=%d ctx=%d fexp=%d",
                                      pfx_len, G, rows, ctx, int(fexp));
                        run_compare(lbl, d_q, main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                                    pos, rows, n_head, nullptr, 0, 0, &pfx, fexp);
                    }
                }
            }
        }
    }

    // 5. CoW edge cases: (a) prefix-only with null suffix pools, (b) CoW + suffix ring wrap.
    {
        p::QsaKv2Seg pfx{};
        pfx.k_nvfp4 = pfx_pool.d_k.as<uint8_t>();
        pfx.v_nvfp4 = pfx_pool.d_v.as<uint8_t>();
        pfx.pfx_len = 680;
        for (bool fexp : {false, true}) {
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "cow null-suffix pfx=680 ctx=500 fexp=%d", int(fexp));
            run_compare(lbl, d_q_g8, nullptr, nullptr, 496, 4, 16, nullptr, 0, 0, &pfx, fexp);
        }

        pfx.pfx_len = 37;
        for (bool fexp : {false, true}) {
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "cow+ring=512 pfx=37 ctx=1024 fexp=%d", int(fexp));
            run_compare(lbl, d_q_g8, ring_pool.d_k.as<uint8_t>(), ring_pool.d_v.as<uint8_t>(),
                        1020, 4, 16, nullptr, 0, kRing, &pfx, fexp);
        }
    }

    // 6. High split count (n_splits = 48 > 32) to exercise second half of merge warp (lane + 32).
    for (bool fexp : {false, true}) {
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "high-splits=48 G=8 r=4 ctx=680 fexp=%d", int(fexp));
        run_compare(lbl, d_q_g8, main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                    676, 4, 16, nullptr, 0, 0, nullptr, fexp, /*force_splits=*/48);
    }

    std::printf("[%s] parity matrix (%d cases: rows/ctx/G/at/ring/cow/fexp/high-splits)\n",
                bad ? "FAIL" : "PASS", n_cases);
    return bad;
}

int test_icb_graph_replay(g::Stream s, std::mt19937& rng) {
    PolicyRestoreGuard restore;
    int bad = 0;

    constexpr int kRows = 4;
    constexpr int kNHead = 16;
    constexpr int kRoom = 2048;
    constexpr int kRing = 512;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t n_out = size_t(kRows) * size_t(kNHead) * size_t(kDim);
    const size_t part_floats = size_t(16) * size_t(kNHead) * size_t(32) * size_t(kDim + 2);

    Nvfp4Pool main_pool(kRoom, rng, 0.75f);
    Nvfp4Pool pfx_pool(512, rng, 0.65f);
    Nvfp4Pool ring_pool(kRing, rng, 0.70f);
    const std::vector<float> h_q = rand_vec(n_out, rng, -0.6f, 0.6f);
    Buffer d_q(h_q);
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_out(n_out * sizeof(float));
    Buffer d_ref(n_out * sizeof(float));
    Buffer d_at(sizeof(long long));
    const std::vector<float> poison(n_out, std::numeric_limits<float>::quiet_NaN());
    const std::vector<float> part_poison(part_floats, std::numeric_limits<float>::quiet_NaN());

    auto run_icb_scenario = [&](const char* tag, const uint8_t* k_ptr, const uint8_t* v_ptr,
                                int ring, const p::QsaKv2Seg* pfx, bool fexp,
                                const long long (&live_positions)[4]) {
        // Seed initial *at before capture; replay will mutate *at across 3 distinct values.
        const long long init_at = live_positions[0];
        d_at.put(&init_at, sizeof(init_at));

        md::MetalHwTopo a10{};
        a10.is_apple10 = true;
        a10.is_apple11 = false;
        a10.gpu_gen = 17;
        a10.gpu_cores = 64;
        a10.host_ram_bytes = uint64_t(128) << 30;
        md::set_hw_topo_override_for_test(&a10);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_fexp_set_override(fexp ? 1 : 0);
        p::metal_qsa_a10_dense_nvfp4_set_override(1);

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        // Deliberately pass stale host pos=777 to prove captured ICB reads live GPU *at.
        p::q4_attend_nvfp4(d_q.as<float>(), k_ptr, v_ptr, 777, kRows, d_out.as<float>(),
                           d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s,
                           false, d_at.as<long long>(), kRoom, ring, nullptr, pfx);
        ck(g::end_capture(s, &graph));
        md::set_hw_topo_override_for_test(nullptr);

        if (!graph) {
            std::printf("FAIL icb %s: capture returned null graph\n", tag);
            ++bad;
            return;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        for (int pi = 0; pi < 4; ++pi) {
            const long long cur_at = live_positions[pi];
            d_at.put(&cur_at, sizeof(cur_at));

            // Baseline reference at current live *at.
            p::metal_qsa_a10_dense_nvfp4_set_override(0);
            d_ref.put(poison.data(), n_out * sizeof(float));
            p::q4_attend_nvfp4(d_q.as<float>(), k_ptr, v_ptr, 777, kRows, d_ref.as<float>(),
                               d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s,
                               false, d_at.as<long long>(), kRoom, ring, nullptr, pfx);
            ck(g::stream_synchronize(s));
            auto ref = d_ref.read<float>(n_out);

            // 3x ICB replay at this updated *at: verify bit-exactness across replays + parity vs baseline.
            std::vector<float> first_replay;
            for (int rep = 0; rep < 3; ++rep) {
                d_part.put(part_poison.data(), part_floats * sizeof(float));
                d_out.put(poison.data(), n_out * sizeof(float));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                auto got = d_out.read<float>(n_out);
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "icb %s *at=%lld rep=%d", tag, cur_at, rep);
                if (rep == 0) {
                    bad += check_parity(got, ref, lbl, 1e-3f, 0.999999);
                    first_replay = std::move(got);
                } else {
                    bad += check_bit_exact(got, first_replay, lbl);
                }
            }
        }
        ck(g::graph_exec_destroy(exec));
    };

    // Include *at = 3 (n_valid = 4..7 < n_splits = 16) with NaN-poisoned d_part to prove empty-split NaN immunity.
    const long long pos_std[4] = {3, 15, 676, 1500};
    run_icb_scenario("std_exact", main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(), 0, nullptr, false, pos_std);
    run_icb_scenario("std_fexp",  main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(), 0, nullptr, true,  pos_std);

    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = pfx_pool.d_k.as<uint8_t>();
    pfx.v_nvfp4 = pfx_pool.d_v.as<uint8_t>();
    pfx.pfx_len = 37;
    const long long pos_cow[4] = {3, 20, 676, 1020};
    run_icb_scenario("cow_pfx37_fexp", main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(), 0, &pfx, true, pos_cow);

    const long long pos_ring[4] = {3, 100, 676, 1500};
    run_icb_scenario("ring512_exact", ring_pool.d_k.as<uint8_t>(), ring_pool.d_v.as<uint8_t>(), kRing, nullptr, false, pos_ring);

    std::printf("[%s] 3x Metal ICB Graph replay with live *at mutation (std/fexp/cow/ring)\n",
                bad ? "FAIL" : "PASS");
    return bad;
}

int test_tree16_parity_and_icb(g::Stream s, std::mt19937& rng) {
    PolicyRestoreGuard restore;
    int bad = 0;
    int n_cases = 0;

    constexpr int kMaxCells = 2048;
    constexpr int kSelCap = 2048;
    constexpr int kNHead = 16;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t part_floats = size_t(16) * size_t(kNHead) * size_t(64) * size_t(kDim + 2);

    Nvfp4Pool main_pool(kMaxCells, rng, 0.75f);
    Nvfp4Pool pfx_pool(1024, rng, 0.65f);
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_sel_ids(size_t(16) * size_t(kSelCap) * sizeof(int32_t));
    Buffer d_sel_cnt(size_t(16) * sizeof(int32_t));
    Buffer d_tree(sizeof(p::PolyTreeSpec16));
    Buffer d_at(sizeof(long long));

    const std::vector<float> h_q16_g8 = rand_vec(16u * 16u * kDim, rng, -0.6f, 0.6f);
    const std::vector<float> h_q16_g4 = rand_vec(16u * 8u * kDim, rng, -0.6f, 0.6f);
    Buffer d_q_g8(h_q16_g8);
    Buffer d_q_g4(h_q16_g4);

    // Build 4 canonical PolyTreeSpec16 topologies covering n in {4, 8, 12, 16} and max_branch_slot in {0, 2, 5, 7}.
    struct TreeCase {
        const char* name;
        int n;
        int expect_bs;
        p::PolyTreeSpec16 spec;
    };
    TreeCase trees[4]{};
    trees[0].name = "lin4_bs0";
    trees[0].n = 4;
    trees[0].expect_bs = 0;
    p::fill_linear_poly_tree16(&trees[0].spec, 4);

    {
        const int8_t par8[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
        trees[1].name = "br8_bs2";
        trees[1].n = 8;
        trees[1].expect_bs = 2;
        p::rebuild_poly_tree16_dfs(par8, 8, &trees[1].spec);
    }
    {
        const int8_t par12[12] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
        trees[2].name = "br12_bs5";
        trees[2].n = 12;
        trees[2].expect_bs = 5;
        p::rebuild_poly_tree16_dfs(par12, 12, &trees[2].spec);
    }
    {
        const int8_t par16[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
        trees[3].name = "br16_bs7";
        trees[3].n = 16;
        trees[3].expect_bs = 7;
        p::rebuild_poly_tree16_dfs(par16, 16, &trees[3].spec);
    }
    for (const auto& tc : trees) {
        if (int(tc.spec.n) != tc.n || int(tc.spec.max_branch_slot) != tc.expect_bs) {
            std::printf("FAIL tree16 setup %s: n=%d (expect %d) bs=%d (expect %d)\n",
                        tc.name, int(tc.spec.n), tc.n, int(tc.spec.max_branch_slot), tc.expect_bs);
            ++bad;
        }
    }

    auto run_tree_compare = [&](const char* label, const p::PolyTreeSpec16& ts,
                                const Buffer& d_q, const uint8_t* k_ptr, const uint8_t* v_ptr,
                                int64_t pos, int n_head, const p::QsaKv2Seg* pfx,
                                bool fexp, int force_splits = 0) {
        const int rows = int(ts.n);
        const int tree_cap = std::min(kSelCap, int(pos) + rows);
        const size_t n_out = size_t(rows) * size_t(n_head) * size_t(kDim);
        Buffer d_ref(n_out * sizeof(float));
        Buffer d_got(n_out * sizeof(float));
        std::vector<float> poison(n_out, std::numeric_limits<float>::quiet_NaN());
        d_ref.put(poison.data(), n_out * sizeof(float));
        d_got.put(poison.data(), n_out * sizeof(float));
        d_tree.put(&ts, sizeof(ts));

        // Reference: q4_tree16_build_dense_sel + q4_qsa_attend_nvfp4.
        p::q4_tree16_build_dense_sel(d_tree.as<p::PolyTreeSpec16>(), d_sel_ids.as<int32_t>(),
                                     tree_cap, d_sel_cnt.as<int32_t>(), pos, rows, s, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as<float>(), k_ptr, v_ptr,
                               d_sel_ids.as<int32_t>(), tree_cap, d_sel_cnt.as<int32_t>(),
                               d_ref.as<float>(), d_part.as<float>(), part_floats,
                               kDim, n_head, kNKv, rows, scale, 0, s, pfx);

        const uint16_t* d_mask = d_tree.as<p::PolyTreeSpec16>()->mask;
        bool ok = false;
        if (force_splits > 0) {
            ok = md::qsa_a10_dense_nvfp4_raw(
                d_q.as<float>(), k_ptr, v_ptr, pos, rows, d_got.as<float>(),
                d_part.as<float>(), part_floats, kDim, n_head, kNKv, scale, s,
                /*whole=*/false, nullptr, 0, 0, nullptr, pfx, fexp, force_splits, d_mask);
        } else {
            md::MetalHwTopo a10{};
            a10.is_apple10 = true;
            a10.is_apple11 = false;
            a10.gpu_gen = 17;
            a10.gpu_cores = 64;
            a10.host_ram_bytes = uint64_t(128) << 30;
            md::set_hw_topo_override_for_test(&a10);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_fexp_set_override(fexp ? 1 : 0);
            p::metal_qsa_a10_dense_nvfp4_set_override(1);
            ok = p::q4_qsa_a10_dense_nvfp4_tree16_try(
                d_q.as<float>(), k_ptr, v_ptr, pos, rows, d_got.as<float>(),
                d_part.as<float>(), part_floats, kDim, n_head, kNKv, scale, s,
                nullptr, 0, 0, pfx, d_mask);
            md::set_hw_topo_override_for_test(nullptr);
        }
        if (!ok) {
            std::printf("FAIL %-56s tree16 launcher returned false\n", label);
            ++bad;
            return;
        }
        ck(g::stream_synchronize(s));
        bad += check_parity(d_got.read<float>(n_out), d_ref.read<float>(n_out), label, 1e-3f, 0.999999);
        ++n_cases;
    };

    // 1. Non-CoW & 2-seg CoW parity across topologies x pos x fexp.
    const int64_t pos_list[] = {0, 17, 512, 680, 1900};
    for (const auto& tc : trees) {
        for (int64_t pos : pos_list) {
            for (bool fexp : {false, true}) {
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "tree16 %s G=8 pos=%lld fexp=%d",
                              tc.name, (long long) pos, int(fexp));
                run_tree_compare(lbl, tc.spec, d_q_g8, main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                                 pos, 16, nullptr, fexp);
            }
        }
    }

    // G=4 spot-check + high-splits (n_splits=48 > 32) across branching Tree16.
    for (bool fexp : {false, true}) {
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "tree16 br16_bs7 G=4 pos=680 fexp=%d", int(fexp));
        run_tree_compare(lbl, trees[3].spec, d_q_g4, main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                         680, 8, nullptr, fexp);
        std::snprintf(lbl, sizeof lbl, "tree16 br12_bs5 high-splits=48 pos=680 fexp=%d", int(fexp));
        run_tree_compare(lbl, trees[2].spec, d_q_g8, main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                         680, 16, nullptr, fexp, /*force_splits=*/48);
    }

    // 2-seg CoW (pfx_len in {37, 513}) + prefix-only null-suffix CoW (pfx_len=680, pos=500).
    for (int pfx_len : {37, 513}) {
        p::QsaKv2Seg pfx{};
        pfx.k_nvfp4 = pfx_pool.d_k.as<uint8_t>();
        pfx.v_nvfp4 = pfx_pool.d_v.as<uint8_t>();
        pfx.pfx_len = pfx_len;
        for (const auto& tc : trees) {
            for (int64_t pos : {int64_t(0), int64_t(17), int64_t(512), int64_t(680), int64_t(1900)}) {
                for (bool fexp : {false, true}) {
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "tree16 cow pfx=%d %s pos=%lld fexp=%d",
                                  pfx_len, tc.name, (long long) pos, int(fexp));
                    run_tree_compare(lbl, tc.spec, d_q_g8, main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                                     pos, 16, &pfx, fexp);
                }
            }
        }
    }
    {
        p::QsaKv2Seg pfx{};
        pfx.k_nvfp4 = pfx_pool.d_k.as<uint8_t>();
        pfx.v_nvfp4 = pfx_pool.d_v.as<uint8_t>();
        pfx.pfx_len = 680;
        for (bool fexp : {false, true}) {
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "tree16 cow null-suffix pfx=680 br16_bs7 pos=500 fexp=%d", int(fexp));
            run_tree_compare(lbl, trees[3].spec, d_q_g8, nullptr, nullptr, 500, 16, &pfx, fexp);
        }
    }

    // 2. Metal ICB capture & 3x replay with LIVE mutated d_tree16_->mask (and *at) between replays!
    {
        constexpr int kRows = 16;
        constexpr int kRoom = 2048;
        const size_t n_out = size_t(kRows) * size_t(kNHead) * size_t(kDim);
        Buffer d_out(n_out * sizeof(float));
        Buffer d_ref(n_out * sizeof(float));
        const std::vector<float> poison(n_out, std::numeric_limits<float>::quiet_NaN());
        const std::vector<float> part_poison(part_floats, std::numeric_limits<float>::quiet_NaN());

        p::PolyTreeSpec16 mut_trees[3]{};
        p::fill_linear_poly_tree16(&mut_trees[0], 16);
        {
            const int8_t par_alt[16] = {-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 9, 2, 11, 5, 13, 0};
            p::rebuild_poly_tree16_dfs(par_alt, 16, &mut_trees[1]);
        }
        mut_trees[2] = trees[3].spec;
        const long long live_pos[3] = {17, 680, 1900};

        auto run_tree_icb = [&](const char* tag, const p::QsaKv2Seg* pfx) {
            d_tree.put(&mut_trees[0], sizeof(p::PolyTreeSpec16));
            d_at.put(&live_pos[0], sizeof(long long));

            md::MetalHwTopo a10{};
            a10.is_apple10 = true;
            a10.is_apple11 = false;
            a10.gpu_gen = 17;
            a10.gpu_cores = 64;
            a10.host_ram_bytes = uint64_t(128) << 30;
            md::set_hw_topo_override_for_test(&a10);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_fexp_set_override(1);
            p::metal_qsa_a10_dense_nvfp4_set_override(1);

            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            const bool cap_ok = p::q4_qsa_a10_dense_nvfp4_tree16_try(
                d_q_g8.as<float>(), main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                /*pos=*/777, kRows, d_out.as<float>(), d_part.as<float>(), part_floats,
                kDim, kNHead, kNKv, scale, s, d_at.as<long long>(), kRoom, 0, pfx,
                d_tree.as<p::PolyTreeSpec16>()->mask);
            ck(g::end_capture(s, &graph));
            md::set_hw_topo_override_for_test(nullptr);

            if (!cap_ok || !graph) {
                std::printf("FAIL tree16 icb %s: cap_ok=%d graph=%p\n", tag, int(cap_ok), (void*) graph);
                ++bad;
                if (graph) (void) g::graph_destroy(graph);
                return;
            }
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));

            std::vector<float> prev_out;
            for (int mi = 0; mi < 3; ++mi) {
                d_tree.put(&mut_trees[mi], sizeof(p::PolyTreeSpec16));
                // Keep *at identical for mi=0 vs mi=1 on a dedicated mask-only mutation check, then vary *at too.
                const long long cur_at = (mi == 1) ? live_pos[0] : live_pos[mi];
                d_at.put(&cur_at, sizeof(cur_at));

                const int tree_cap = std::min(kSelCap, int(cur_at) + kRows);
                d_ref.put(poison.data(), n_out * sizeof(float));
                p::q4_tree16_build_dense_sel(d_tree.as<p::PolyTreeSpec16>(), d_sel_ids.as<int32_t>(),
                                             tree_cap, d_sel_cnt.as<int32_t>(), 777, kRows, s,
                                             d_at.as<long long>());
                p::q4_qsa_attend_nvfp4(d_q_g8.as<float>(), main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                                       d_sel_ids.as<int32_t>(), tree_cap, d_sel_cnt.as<int32_t>(),
                                       d_ref.as<float>(), d_part.as<float>(), part_floats,
                                       kDim, kNHead, kNKv, kRows, scale, 0, s, pfx);
                ck(g::stream_synchronize(s));
                auto ref = d_ref.read<float>(n_out);

                std::vector<float> first_rep;
                for (int rep = 0; rep < 3; ++rep) {
                    d_part.put(part_poison.data(), part_floats * sizeof(float));
                    d_out.put(poison.data(), n_out * sizeof(float));
                    ck(g::graph_launch(exec, s));
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read<float>(n_out);
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "tree16 icb %s mut=%d *at=%lld rep=%d", tag, mi, cur_at, rep);
                    if (rep == 0) {
                        bad += check_parity(got, ref, lbl, 1e-3f, 0.999999);
                        first_rep = std::move(got);
                    } else {
                        bad += check_bit_exact(got, first_rep, lbl);
                    }
                }
                if (mi == 1 && !prev_out.empty() &&
                    std::memcmp(prev_out.data(), first_rep.data(), n_out * sizeof(float)) == 0) {
                    std::printf("FAIL tree16 icb %s: mutating d_tree16_->mask at same *at produced identical output\n",
                                tag);
                    ++bad;
                }
                prev_out = std::move(first_rep);
            }
            ck(g::graph_exec_destroy(exec));
        };

        run_tree_icb("std_fexp", nullptr);
        p::QsaKv2Seg pfx{};
        pfx.k_nvfp4 = pfx_pool.d_k.as<uint8_t>();
        pfx.v_nvfp4 = pfx_pool.d_v.as<uint8_t>();
        pfx.pfx_len = 513;
        run_tree_icb("cow_pfx513_fexp", &pfx);
    }

    std::printf("[%s] tree16 dense NVFP4 parity (%d cases) + 3x ICB live mask mutation\n",
                bad ? "FAIL" : "PASS", n_cases);
    return bad;
}

int test_merge_gate_half_parity_and_icb(g::Stream s, std::mt19937& rng) {
    PolicyRestoreGuard restore;
    int bad = 0;
    int n_cases = 0;
    int n_bit_exact_cases = 0;
    float worst_abs = 0.0f;
    uint32_t worst_ulp = 0u;

    constexpr int kMaxCells = 2048;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t part_floats = size_t(16) * size_t(16) * size_t(64) * size_t(kDim + 2);

    Nvfp4Pool main_pool(kMaxCells, rng, 0.75f);
    Nvfp4Pool pfx_pool(512, rng, 0.65f);
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_at(sizeof(long long));
    Buffer d_tree(sizeof(p::PolyTreeSpec16));

    const std::vector<float> h_q16_g8 = rand_vec(16u * 16u * kDim, rng, -0.6f, 0.6f);
    const std::vector<float> h_q16_g4 = rand_vec(16u * 8u * kDim, rng, -0.6f, 0.6f);
    Buffer d_q_g8(h_q16_g8);
    Buffer d_q_g4(h_q16_g4);

    // Pre-build QG buffer [rows=16, n_head=16, 2*dim=512] with mixed normal + extreme gate values.
    std::vector<float> h_qg(16u * 16u * 512u, 0.0f);
    std::uniform_real_distribution<float> gdist(-6.0f, 6.0f);
    for (size_t i = 0; i < 16u * 16u; ++i) {
        float* g = h_qg.data() + i * 512u + 256u;
        for (int d = 0; d < 256; ++d) {
            if (d == 0) g[d] = -50.0f;
            else if (d == 1) g[d] = 50.0f;
            else if (d == 2) g[d] = 0.0f;
            else if (d == 3) g[d] = -100.0f;
            else if (d == 4) g[d] = 100.0f;
            else g[d] = gdist(rng);
        }
    }
    Buffer d_qg(h_qg);
    const std::vector<float> part_poison(part_floats, std::numeric_limits<float>::quiet_NaN());

    auto run_mgh_case = [&](const char* label, const Buffer& d_q, int64_t pos, int rows, int n_head,
                            const long long* at_ptr, int room, const p::QsaKv2Seg* pfx,
                            bool fexp, int force_splits, const uint16_t* tree_masks) {
        const size_t n_elems = size_t(rows) * size_t(n_head) * size_t(kDim);
        Buffer d_ref_f32(n_elems * sizeof(float));
        Buffer d_ref_xh(n_elems * sizeof(uint16_t));
        Buffer d_got_f32(n_elems * sizeof(float));
        Buffer d_got_xh(n_elems * sizeof(uint16_t));
        const std::vector<float> f32_poison(n_elems, std::numeric_limits<float>::quiet_NaN());
        const std::vector<uint16_t> f16_poison(n_elems, uint16_t(0x7E00u));
        d_ref_f32.put(f32_poison.data(), n_elems * sizeof(float));
        d_ref_xh.put(f16_poison.data(), n_elems * sizeof(uint16_t));
        d_got_f32.put(f32_poison.data(), n_elems * sizeof(float));
        d_got_xh.put(f16_poison.data(), n_elems * sizeof(uint16_t));
        d_part.put(part_poison.data(), part_floats * sizeof(float));

        // Reference pipeline: q4_a10_dense_nvfp4_merge -> mul_sigmoid -> poly_a10_f32_to_half.
        const bool ok_ref = md::qsa_a10_dense_nvfp4_raw(
            d_q.as<float>(), main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
            pos, rows, d_ref_f32.as<float>(), d_part.as<float>(), part_floats,
            kDim, n_head, kNKv, scale, s, false, at_ptr, room, 0, nullptr, pfx,
            fexp, force_splits, tree_masks, /*use_slut=*/(tree_masks != nullptr));
        if (!ok_ref) {
            std::printf("FAIL %-58s ref launch failed\n", label);
            ++bad;
            return;
        }
        p::mul_sigmoid(d_ref_f32.as<float>(), d_qg.as<float>() + kDim,
                       kDim, rows * n_head, 2 * kDim, false, s);
        md::dense_a10_f32_to_half_raw(d_ref_f32.as<float>(), d_ref_xh.as<void>(), int(n_elems), s);

        // Candidate fused pipeline: q4_a10_dense_nvfp4_merge_gate_half.
        d_part.put(part_poison.data(), part_floats * sizeof(float));
        bool xh_ready = false;
        const bool ok_got = md::qsa_a10_dense_nvfp4_raw(
            d_q.as<float>(), main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
            pos, rows, d_got_f32.as<float>(), d_part.as<float>(), part_floats,
            kDim, n_head, kNKv, scale, s, false, at_ptr, room, 0, nullptr, pfx,
            fexp, force_splits, tree_masks, /*use_slut=*/(tree_masks != nullptr),
            d_qg.as<float>(), kDim, 2 * kDim, d_got_xh.as<void>(), &xh_ready);
        ck(g::stream_synchronize(s));
        if (!ok_got || !xh_ready) {
            std::printf("FAIL %-58s fused launch ok=%d ready=%d\n", label, int(ok_got), int(xh_ready));
            ++bad;
            return;
        }

        const auto ref_xh = d_ref_xh.read<uint16_t>(n_elems);
        const auto got_xh = d_got_xh.read<uint16_t>(n_elems);
        const HalfCompareResult r = compare_half_bits(got_xh, ref_xh, /*max_ulp_tol=*/1u);
        if (r.max_abs > worst_abs) worst_abs = r.max_abs;
        if (r.max_ulp > worst_ulp) worst_ulp = r.max_ulp;
        if (r.n_diff_bits == 0u) ++n_bit_exact_cases;
        if (!r.ok) {
            std::printf("FAIL %-58s max_abs=%.3e max_ulp=%u diff=%zu nonfin=%d\n",
                        label, r.max_abs, r.max_ulp, r.n_diff_bits, r.nonfin);
            ++bad;
        }
        ++n_cases;
    };

    // 1. Core matrix: rows in {1, 4, 8, 16} x n_splits in {1, 8, 32, 48} x G in {4, 8} x fexp in {false, true}.
    for (int G : {4, 8}) {
        const int n_head = G * kNKv;
        const Buffer& d_q = (G == 8) ? d_q_g8 : d_q_g4;
        for (int rows : {1, 4, 8, 16}) {
            for (int splits : {1, 8, 32}) {
                const int64_t pos = 676;
                for (bool fexp : {false, true}) {
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "mgh G=%d r=%d splits=%d pos=%lld fexp=%d",
                                  G, rows, splits, (long long) pos, int(fexp));
                    run_mgh_case(lbl, d_q, pos, rows, n_head, nullptr, 0, nullptr, fexp, splits, nullptr);
                }
            }
        }
    }
    run_mgh_case("mgh G=8 r=4 splits=48 pos=676 fexp=1", d_q_g8, 676, 4, 16, nullptr, 0, nullptr, true, 48, nullptr);
    run_mgh_case("mgh G=8 r=4 splits=64 pos=676 fexp=1", d_q_g8, 676, 4, 16, nullptr, 0, nullptr, true, 64, nullptr);

    // 1b. Packed gate (gate_col_off=0, gate_stride_elems=256) and 8B-only aligned (non-16B) out_xh.
    {
        constexpr int kRows = 4, kNHead = 16;
        const size_t n_elems = size_t(kRows) * size_t(kNHead) * size_t(kDim);
        std::vector<float> h_gate_packed(n_elems, 0.0f);
        for (int rh = 0; rh < kRows * kNHead; ++rh) {
            std::memcpy(h_gate_packed.data() + size_t(rh) * kDim,
                        h_qg.data() + size_t(rh) * 512u + 256u,
                        size_t(kDim) * sizeof(float));
        }
        Buffer d_gate_packed(h_gate_packed);
        Buffer d_ref_f32(n_elems * sizeof(float));
        Buffer d_ref_xh(n_elems * sizeof(uint16_t));
        Buffer d_got_f32(n_elems * sizeof(float));
        Buffer d_got_xh_pad(n_elems * sizeof(uint16_t) + 16u);
        void* const xh_8b = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(d_got_xh_pad.as<uint8_t>()) + 8u);
        if ((reinterpret_cast<uintptr_t>(xh_8b) & 15u) != 8u) {
            std::printf("FAIL mgh setup: xh_8b is not strictly 8B-aligned\n");
            ++bad;
        }
        const std::vector<uint16_t> f16_poison(n_elems + 8u, uint16_t(0x7E00u));
        d_part.put(part_poison.data(), part_floats * sizeof(float));
        const bool ok_ref = md::qsa_a10_dense_nvfp4_raw(
            d_q_g8.as<float>(), main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
            676, kRows, d_ref_f32.as<float>(), d_part.as<float>(), part_floats,
            kDim, kNHead, kNKv, scale, s, false, nullptr, 0, 0, nullptr, nullptr,
            true, 64, nullptr, false);
        p::mul_sigmoid(d_ref_f32.as<float>(), d_gate_packed.as<float>(), kDim, kRows * kNHead, kDim, false, s);
        md::dense_a10_f32_to_half_raw(d_ref_f32.as<float>(), d_ref_xh.as<void>(), int(n_elems), s);

        d_part.put(part_poison.data(), part_floats * sizeof(float));
        d_got_xh_pad.put(f16_poison.data(), f16_poison.size() * sizeof(uint16_t));
        bool xh_ready = false;
        const bool ok_got = md::qsa_a10_dense_nvfp4_raw(
            d_q_g8.as<float>(), main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
            676, kRows, d_got_f32.as<float>(), d_part.as<float>(), part_floats,
            kDim, kNHead, kNKv, scale, s, false, nullptr, 0, 0, nullptr, nullptr,
            true, 64, nullptr, false, d_gate_packed.as<float>(), 0, kDim, xh_8b, &xh_ready);
        ck(g::stream_synchronize(s));
        if (!ok_ref || !ok_got || !xh_ready) {
            std::printf("FAIL mgh packed+8B-align launch ok_ref=%d ok_got=%d ready=%d\n",
                        int(ok_ref), int(ok_got), int(xh_ready));
            ++bad;
        } else {
            std::vector<uint16_t> got_xh(n_elems);
            ck(g::memcpy_sync(got_xh.data(), xh_8b, n_elems * sizeof(uint16_t), g::kDeviceToHost));
            const auto ref_xh = d_ref_xh.read<uint16_t>(n_elems);
            const HalfCompareResult r = compare_half_bits(got_xh, ref_xh, 1u);
            if (r.max_abs > worst_abs) worst_abs = r.max_abs;
            if (r.max_ulp > worst_ulp) worst_ulp = r.max_ulp;
            if (r.n_diff_bits == 0u) ++n_bit_exact_cases;
            if (!r.ok) {
                std::printf("FAIL mgh packed+8B-align max_abs=%.3e max_ulp=%u diff=%zu nonfin=%d\n",
                            r.max_abs, r.max_ulp, r.n_diff_bits, r.nonfin);
                ++bad;
            }
            ++n_cases;
        }
    }

    // 2. Empty / all-masked splits (live *at = -2 and *at = 2 with splits = 32) -> must output exact 0.0h, no NaN/Inf.
    for (long long live_pos : {-2LL, 0LL, 2LL}) {
        d_at.put(&live_pos, sizeof(live_pos));
        for (int rows : {1, 4, 16}) {
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "mgh empty/sparse *at=%lld r=%d splits=32", live_pos, rows);
            run_mgh_case(lbl, d_q_g8, 123, rows, 16, d_at.as<long long>(), 2048, nullptr, true, 32, nullptr);
        }
    }

    // 3. Tree16 (non-CoW & CoW pfx_len=37) + extreme gates + all-zero tree mask.
    {
        p::PolyTreeSpec16 ts{};
        const int8_t par16[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
        p::rebuild_poly_tree16_dfs(par16, 16, &ts);
        d_tree.put(&ts, sizeof(ts));
        const uint16_t* d_mask = d_tree.as<p::PolyTreeSpec16>()->mask;
        p::QsaKv2Seg pfx{};
        pfx.k_nvfp4 = pfx_pool.d_k.as<uint8_t>();
        pfx.v_nvfp4 = pfx_pool.d_v.as<uint8_t>();
        pfx.pfx_len = 37;
        for (int splits : {1, 8, 32}) {
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "mgh tree16 br16 splits=%d pos=680 fexp=1", splits);
            run_mgh_case(lbl, d_q_g8, 680, 16, 16, nullptr, 0, nullptr, true, splits, d_mask);
            std::snprintf(lbl, sizeof lbl, "mgh tree16 cow=37 br16 splits=%d pos=680 fexp=1", splits);
            run_mgh_case(lbl, d_q_g8, 680, 16, 16, nullptr, 0, &pfx, true, splits, d_mask);
        }
        // All-zero mask (every query sees 0 tree tokens at pos=0 -> exact 0.0h, no NaN/Inf).
        p::PolyTreeSpec16 zero_ts{};
        zero_ts.n = 4;
        d_tree.put(&zero_ts, sizeof(zero_ts));
        run_mgh_case("mgh tree16 all-zero-mask pos=0 r=4 splits=8", d_q_g8, 0, 4, 16,
                     nullptr, 0, nullptr, true, 8, d_mask);
    }

    // 4. Metal ICB capture & 3x replay via public q4_qsa_a10_dense_nvfp4_tree16_try with live gate, *at, & tree_masks mutations.
    {
        constexpr int kRows = 8;
        constexpr int kNHead = 16;
        constexpr int kRoom = 2048;
        const size_t n_elems = size_t(kRows) * size_t(kNHead) * size_t(kDim);
        Buffer d_out(n_elems * sizeof(float));
        Buffer d_ref_f32(n_elems * sizeof(float));
        Buffer d_ref_xh(n_elems * sizeof(uint16_t));
        Buffer d_got_xh(n_elems * sizeof(uint16_t));
        Buffer d_gate_mut(size_t(kRows) * size_t(kNHead) * 512u * sizeof(float));
        const std::vector<uint16_t> f16_poison(n_elems, uint16_t(0x7E00u));

        p::PolyTreeSpec16 mut_trees[3]{};
        p::fill_linear_poly_tree16(&mut_trees[0], kRows);
        {
            const int8_t par_alt[8] = {-1, 0, 1, 0, 3, 1, 5, 0};
            p::rebuild_poly_tree16_dfs(par_alt, kRows, &mut_trees[1]);
        }
        {
            const int8_t par_br[8] = {-1, 0, 0, 1, 1, 2, 2, 3};
            p::rebuild_poly_tree16_dfs(par_br, kRows, &mut_trees[2]);
        }
        const long long live_pos[3] = {2LL, 680LL, 1500LL};

        d_tree.put(&mut_trees[0], sizeof(p::PolyTreeSpec16));
        d_at.put(&live_pos[0], sizeof(long long));
        d_gate_mut.put(h_qg.data(), size_t(kRows) * size_t(kNHead) * 512u * sizeof(float));

        md::MetalHwTopo a10{};
        a10.is_apple10 = true;
        a10.is_apple11 = false;
        a10.gpu_gen = 17;
        a10.gpu_cores = 64;
        a10.host_ram_bytes = uint64_t(128) << 30;
        md::set_hw_topo_override_for_test(&a10);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_qsa_decode_v4_override_for_test(1);
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_fexp_set_override(1);
        p::metal_qsa_a10_dense_nvfp4_set_override(1);
        p::metal_qsa_a10_dense_nvfp4_merge_gate_half_set_override(1);

        bool cap_ready = false;
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool cap_ok = p::q4_qsa_a10_dense_nvfp4_tree16_try(
            d_q_g8.as<float>(), main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
            777, kRows, d_out.as<float>(), d_part.as<float>(), part_floats,
            kDim, kNHead, kNKv, scale, s, d_at.as<long long>(), kRoom, 0, nullptr,
            d_tree.as<p::PolyTreeSpec16>()->mask,
            d_gate_mut.as<float>(), kDim, 2 * kDim, d_got_xh.as<void>(), &cap_ready);
        ck(g::end_capture(s, &graph));
        md::set_hw_topo_override_for_test(nullptr);

        if (!cap_ok || !cap_ready || !graph) {
            std::printf("FAIL mgh icb capture: ok=%d ready=%d graph=%p\n",
                        int(cap_ok), int(cap_ready), (void*) graph);
            ++bad;
            if (graph) (void) g::graph_destroy(graph);
        } else {
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));

            std::vector<uint16_t> prev_out;
            for (int mi = 0; mi < 3; ++mi) {
                d_tree.put(&mut_trees[mi], sizeof(p::PolyTreeSpec16));
                const long long cur_at = live_pos[mi];
                d_at.put(&cur_at, sizeof(cur_at));
                std::vector<float> cur_qg(h_qg.begin(),
                                          h_qg.begin() + ptrdiff_t(size_t(kRows) * size_t(kNHead) * 512u));
                if (mi == 2) {
                    for (float& v : cur_qg) v = -v;
                }
                d_gate_mut.put(cur_qg.data(), cur_qg.size() * sizeof(float));

                // Baseline reference for mutated (tree, *at, gate).
                p::metal_qsa_a10_dense_nvfp4_merge_gate_half_set_override(0);
                d_part.put(part_poison.data(), part_floats * sizeof(float));
                (void) p::q4_qsa_a10_dense_nvfp4_tree16_try(
                    d_q_g8.as<float>(), main_pool.d_k.as<uint8_t>(), main_pool.d_v.as<uint8_t>(),
                    777, kRows, d_ref_f32.as<float>(), d_part.as<float>(), part_floats,
                    kDim, kNHead, kNKv, scale, s, d_at.as<long long>(), kRoom, 0, nullptr,
                    d_tree.as<p::PolyTreeSpec16>()->mask);
                p::mul_sigmoid(d_ref_f32.as<float>(), d_gate_mut.as<float>() + kDim,
                               kDim, kRows * kNHead, 2 * kDim, false, s);
                md::dense_a10_f32_to_half_raw(d_ref_f32.as<float>(), d_ref_xh.as<void>(), int(n_elems), s);
                ck(g::stream_synchronize(s));
                const auto ref_xh = d_ref_xh.read<uint16_t>(n_elems);

                std::vector<uint16_t> first_rep;
                for (int rep = 0; rep < 3; ++rep) {
                    d_part.put(part_poison.data(), part_floats * sizeof(float));
                    d_got_xh.put(f16_poison.data(), n_elems * sizeof(uint16_t));
                    ck(g::graph_launch(exec, s));
                    ck(g::stream_synchronize(s));
                    auto got_xh = d_got_xh.read<uint16_t>(n_elems);
                    if (rep == 0) {
                        const HalfCompareResult r = compare_half_bits(got_xh, ref_xh, 1u);
                        if (r.max_abs > worst_abs) worst_abs = r.max_abs;
                        if (r.max_ulp > worst_ulp) worst_ulp = r.max_ulp;
                        if (r.n_diff_bits == 0u) ++n_bit_exact_cases;
                        if (!r.ok) {
                            std::printf("FAIL mgh icb mut=%d *at=%lld max_abs=%.3e max_ulp=%u nonfin=%d\n",
                                        mi, cur_at, r.max_abs, r.max_ulp, r.nonfin);
                            ++bad;
                        }
                        ++n_cases;
                        first_rep = std::move(got_xh);
                    } else if (std::memcmp(got_xh.data(), first_rep.data(), n_elems * sizeof(uint16_t)) != 0) {
                        std::printf("FAIL mgh icb mut=%d rep=%d not bit-exact with rep=0\n", mi, rep);
                        ++bad;
                    }
                }
                if (mi > 0 && !prev_out.empty() &&
                    std::memcmp(prev_out.data(), first_rep.data(), n_elems * sizeof(uint16_t)) == 0) {
                    std::printf("FAIL mgh icb mut=%d produced identical output to mut=%d\n", mi, mi - 1);
                    ++bad;
                }
                prev_out = std::move(first_rep);
            }
            ck(g::graph_exec_destroy(exec));
        }
    }

    std::printf("[%s] merge_gate_half parity (%d cases, %d bit-exact, max_abs=%.3e, max_ulp=%u) + 3x ICB\n",
                bad ? "FAIL" : "PASS", n_cases, n_bit_exact_cases, worst_abs, worst_ulp);
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    std::mt19937 rng(20261229);

    int bad = 0;
    bad += check_compile_all_pipelines();
    bad += test_synthetic_policy_and_guards(s);
    bad += test_parity_matrix(s, rng);
    bad += test_icb_graph_replay(s, rng);
    bad += test_tree16_parity_and_icb(s, rng);
    bad += test_merge_gate_half_parity_and_icb(s, rng);

    ck(g::stream_destroy(s));
    if (bad != 0) {
        std::printf("FAILED: %d failure(s)\n", bad);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
