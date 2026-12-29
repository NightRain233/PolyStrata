// metal/poly_tests/qsa_dense_nvfp4_a10_parity.cpp - Unit parity, synthetic topology policy,
// edge-case coverage, and 3x Metal ICB Graph replay for Apple10 dense causal NVFP4-G16 attention
// (qsa_a10_dense_nvfp4.*).
//
// Runs live GPU parity on BOTH non-Apple10 (e.g. M4) and Apple10 via override / metal_detail raw
// launchers while verifying strict Apple9 / AUTOTUNE=0 / FORCE_M3 fallback with 0 extra scratch.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "../src/poly/qsa_a10_dense_nvfp4.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"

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
    "q4_a10_dense_nvfp4_merge",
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
        p::metal_qsa_a10_fast_set_override(-1);
        p::metal_qsa_a10_fexp_set_override(-1);
        p::metal_qsa_a10_dense_nvfp4_set_override(-1);
    }
};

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

    // 2b. Unmeasured Apple10 SKUs (apple10-m5-16g 10c/16G and apple10-64g+ 20c/64G):
    // must stay OFF even when autotune=1 and qsa_a10_fast=1 (strict hardware-tier whitelist).
    md::MetalHwTopo a10_m5_16g{};
    a10_m5_16g.is_apple10 = true;
    a10_m5_16g.is_apple11 = false;
    a10_m5_16g.gpu_gen = 17;
    a10_m5_16g.gpu_cores = 10;
    a10_m5_16g.host_ram_bytes = uint64_t(16) << 30;
    md::set_hw_topo_override_for_test(&a10_m5_16g);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    p::metal_qsa_a10_dense_nvfp4_set_override(-1);
    p::metal_qsa_a10_fast_set_override(1);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-m5-16g (10c, 16 GiB) must stay OFF even with autotune=1 & qsa_a10_fast=1");
    p::q4_qsa_a10_dense_nvfp4_warm_pipelines();

    md::MetalHwTopo a10_pro_64g{};
    a10_pro_64g.is_apple10 = true;
    a10_pro_64g.is_apple11 = false;
    a10_pro_64g.gpu_gen = 17;
    a10_pro_64g.gpu_cores = 20;
    a10_pro_64g.host_ram_bytes = uint64_t(64) << 30;
    md::set_hw_topo_override_for_test(&a10_pro_64g);
    expect(!p::metal_qsa_a10_dense_nvfp4_enabled(),
           "apple10-64g+ (20c, 64 GiB) must stay OFF even with autotune=1 & qsa_a10_fast=1");
    p::q4_qsa_a10_dense_nvfp4_warm_pipelines();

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

    ck(g::stream_destroy(s));
    if (bad != 0) {
        std::printf("FAILED: %d failure(s)\n", bad);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
