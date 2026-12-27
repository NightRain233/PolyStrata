// metal/poly_tests/gdn_ro_seqs_p8_parity.cpp - Unit parity, policy/fail-closed gates,
// fallback guards, and Metal ICB Graph replay tests for opt-in Apple10 vectorized P=8 float4 strict
// (fast_math=false) multi-sequence read-only GDN state kernel (STRATA_METAL_GDN_RO_SEQS_P8).
#include "test_utils.hpp"
#include "../src/poly/gdn_a10.hpp"
#include "../src/poly/gr_a10_b32.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kDim = 128;
constexpr float kEps = 1e-6f;
constexpr float kMaxAbsTol = 1e-5f;

struct PolicyStateGuard {
    bool prev_opt;
    PolicyStateGuard() : prev_opt(g::metal::optimize()) {}
    ~PolicyStateGuard() {
        p::metal_gdn_ro_seqs_p8_set_override(-1);
        p::metal_gdn_a10_set_override(-1);
        p::metal_a10_serial_fuse_set_override(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_mm_backend_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
        g::metal::set_optimize(prev_opt);
    }
    PolicyStateGuard(const PolicyStateGuard&) = delete;
    PolicyStateGuard& operator=(const PolicyStateGuard&) = delete;
};

struct FakeApple10Guard {
    bool prev_opt;
    explicit FakeApple10Guard() : prev_opt(g::metal::optimize()) {
        md::MetalHwTopo topo = md::hw_topo();
        topo.is_apple10 = true;
        if (topo.gpu_gen < 17) topo.gpu_gen = 17;
        md::set_hw_topo_override_for_test(&topo);
        g::metal::set_optimize(true);
    }
    ~FakeApple10Guard() {
        p::metal_gdn_ro_seqs_p8_set_override(-1);
        md::set_hw_topo_override_for_test(nullptr);
        g::metal::set_optimize(prev_opt);
    }
    FakeApple10Guard(const FakeApple10Guard&) = delete;
    FakeApple10Guard& operator=(const FakeApple10Guard&) = delete;
};

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

size_t q8_1_bytes(int cols, int rows) {
    return size_t(cols >> 5) * 36ULL * size_t(rows);
}

int check_f32_max_abs(const std::vector<float>& got, const std::vector<float>& ref,
                      float tol, const char* label, float& out_max_abs) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    float max_abs = 0.0f;
    size_t bad_count = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i]) || d > tol) {
            if (bad_count == 0) first_bad = i;
            ++bad_count;
        }
        if (std::isfinite(d)) max_abs = std::max(max_abs, d);
    }
    out_max_abs = std::max(out_max_abs, max_abs);
    if (bad_count != 0) {
        std::printf("FAIL %s: bad=%zu first=%zu got=%g ref=%g max_abs=%g (tol=%g)\n",
                    label, bad_count, first_bad, got[first_bad], ref[first_bad], max_abs, tol);
        return 1;
    }
    return 0;
}

int check_exact_bytes(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: byte size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    if (std::memcmp(got.data(), ref.data(), ref.size()) != 0) {
        for (size_t i = 0; i < ref.size(); ++i) {
            if (got[i] != ref[i]) {
                std::printf("FAIL %s: byte diff at offset %zu (got=0x%02x ref=0x%02x)\n",
                            label, i, unsigned(got[i]), unsigned(ref[i]));
                break;
            }
        }
        return 1;
    }
    return 0;
}

int check_q8_1_parity(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, const char* label) {
    if (got.size() != ref.size() || (ref.size() % 36ULL) != 0ULL) {
        std::printf("FAIL %s: invalid Q8_1 size got=%zu ref=%zu\n", label, got.size(), ref.size());
        return 1;
    }
    const size_t n_blocks = ref.size() / 36ULL;
    size_t bad = 0;
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* gb = got.data() + b * 36ULL;
        const uint8_t* rb = ref.data() + b * 36ULL;
        uint16_t gd_u = 0, gs_u = 0, rd_u = 0, rs_u = 0;
        std::memcpy(&gd_u, gb + 0, 2);
        std::memcpy(&gs_u, gb + 2, 2);
        std::memcpy(&rd_u, rb + 0, 2);
        std::memcpy(&rs_u, rb + 2, 2);
        const float gd = ggml_fp16_to_fp32(gd_u);
        const float gs = ggml_fp16_to_fp32(gs_u);
        const float rd = ggml_fp16_to_fp32(rd_u);
        const float rs = ggml_fp16_to_fp32(rs_u);
        if (!std::isfinite(gd) || !std::isfinite(gs) || !std::isfinite(rd) || !std::isfinite(rs) ||
            std::fabs(gd - rd) > 1e-3f * (1.0f + std::fabs(rd)) ||
            std::fabs(gs - rs) > 2e-2f * (1.0f + std::fabs(rs))) {
            if (bad == 0) {
                std::printf("FAIL %s: block=%zu header mismatch gd=%g rd=%g gs=%g rs=%g\n",
                            label, b, gd, rd, gs, rs);
            }
            ++bad;
            continue;
        }
        const float step_tol = 1.05f * std::max(std::fabs(gd), std::fabs(rd)) + 1e-4f;
        for (int i = 0; i < 32; ++i) {
            const int gq = int(static_cast<int8_t>(gb[4 + i]));
            const int rq = int(static_cast<int8_t>(rb[4 + i]));
            const float gv = gd * float(gq);
            const float rv = rd * float(rq);
            const float diff = std::fabs(gv - rv);
            if (std::abs(gq - rq) > 1 || diff > step_tol) {
                if (bad == 0) {
                    std::printf("FAIL %s: block=%zu elem=%d gq=%d rq=%d gv=%g rv=%g diff=%g tol=%g\n",
                                label, b, i, gq, rq, gv, rv, diff, step_tol);
                }
                ++bad;
            }
        }
    }
    return bad == 0 ? 0 : 1;
}

int test_policy_and_compile() {
    PolicyStateGuard guard;
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool is_a10) {
        md::MetalHwTopo t{};
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        t.gpu_gen = gen;
        t.is_apple10 = is_a10;
        return t;
    };
    const md::MetalHwTopo a10_ultra_256g = make_topo(64, 256, 17, true);
    const md::MetalHwTopo a10_pro_64g    = make_topo(20,  64, 17, true);
    const md::MetalHwTopo a10_40c_64g    = make_topo(40,  64, 17, true);
    const md::MetalHwTopo a11_64c_256g   = make_topo(64, 256, 18, true);
    const md::MetalHwTopo a9_m4_16g      = make_topo(10,  16, 16, false);

    // 1) Tier-default matrix when STRATA_METAL_GDN_RO_SEQS_P8 env var is unset or empty.
    const char* env_raw = std::getenv("STRATA_METAL_GDN_RO_SEQS_P8");
    if (!env_raw || !*env_raw) {
        p::metal_gdn_ro_seqs_p8_set_override(-1);
        g::metal::set_optimize(true);

        // Verified apple10-ultra-96g+ + autotune=1 + optimize=true -> default ON.
        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::is_apple10_ultra_96g_tier(a10_ultra_256g), "test fixture a10_ultra_256g must match ultra tier");
        expect(md::gdn_ro_seqs_p8_flag_on(),
               "apple10-ultra-96g+ + autotune=1 must enable gdn_ro_seqs_p8_flag_on()");
        expect(p::metal_gdn_ro_seqs_p8_enabled(),
               "apple10-ultra-96g+ + autotune=1 + optimize=true must enable metal_gdn_ro_seqs_p8_enabled()");

        // apple10-ultra-96g+ + autotune=0 -> rolls back to OFF.
        md::set_metal_autotune_override_for_test(0);
        expect(!md::gdn_ro_seqs_p8_flag_on(),
               "apple10-ultra-96g+ + autotune=0 must roll back gdn_ro_seqs_p8_flag_on() to false");
        expect(!p::metal_gdn_ro_seqs_p8_enabled(),
               "apple10-ultra-96g+ + autotune=0 must roll back metal_gdn_ro_seqs_p8_enabled() to false");

        // apple10-ultra-96g+ + autotune=1 + optimize=false -> fail closed.
        md::set_metal_autotune_override_for_test(1);
        g::metal::set_optimize(false);
        expect(!p::metal_gdn_ro_seqs_p8_enabled(),
               "apple10-ultra-96g+ + autotune=1 + optimize=false must fail closed");
        g::metal::set_optimize(true);

        // Verified apple10-64g+ (20c, 64 GiB) + autotune=1 -> strictly OFF.
        md::set_hw_topo_override_for_test(&a10_pro_64g);
        expect(md::is_apple10_pro_64g_tier(a10_pro_64g), "test fixture a10_pro_64g must match apple10-64g+ tier");
        expect(!md::gdn_ro_seqs_p8_flag_on(),
               "apple10-64g+ + autotune=1 must keep gdn_ro_seqs_p8_flag_on() false");
        expect(!p::metal_gdn_ro_seqs_p8_enabled(),
               "apple10-64g+ + autotune=1 must keep metal_gdn_ro_seqs_p8_enabled() false");

        // Layer 1 apple10-base-64g+ (40c, 64 GiB) + autotune=1 -> strictly OFF.
        md::set_hw_topo_override_for_test(&a10_40c_64g);
        expect(!md::gdn_ro_seqs_p8_flag_on(),
               "apple10-base-64g+ (40c 64 GiB) + autotune=1 must keep gdn_ro_seqs_p8_flag_on() false");
        expect(!p::metal_gdn_ro_seqs_p8_enabled(),
               "apple10-base-64g+ (40c 64 GiB) + autotune=1 must keep metal_gdn_ro_seqs_p8_enabled() false");

        // Future Apple11 (gen=18, 64c, 256 GiB) + autotune=1 -> strictly OFF.
        md::set_hw_topo_override_for_test(&a11_64c_256g);
        expect(!md::gdn_ro_seqs_p8_flag_on(),
               "Apple11 (64c 256 GiB) + autotune=1 must keep gdn_ro_seqs_p8_flag_on() false");
        expect(!p::metal_gdn_ro_seqs_p8_enabled(),
               "Apple11 (64c 256 GiB) + autotune=1 must keep metal_gdn_ro_seqs_p8_enabled() false");

        // apple9-m4-16g (10c, 16 GiB) + autotune=1 -> strictly OFF.
        md::set_hw_topo_override_for_test(&a9_m4_16g);
        expect(!md::gdn_ro_seqs_p8_flag_on(),
               "apple9-m4-16g + autotune=1 must keep gdn_ro_seqs_p8_flag_on() false");
        expect(!p::metal_gdn_ro_seqs_p8_enabled(),
               "apple9-m4-16g + autotune=1 must keep metal_gdn_ro_seqs_p8_enabled() false");
    }

    // 2) Explicit override(0) wins even on apple10-ultra-96g+ + autotune=1 + optimize=true.
    md::set_hw_topo_override_for_test(&a10_ultra_256g);
    md::set_metal_autotune_override_for_test(1);
    g::metal::set_optimize(true);
    p::metal_gdn_ro_seqs_p8_set_override(0);
    expect(!md::gdn_ro_seqs_p8_flag_on(), "override(0) on apple10-ultra-96g+ must disable flag");
    expect(!p::metal_gdn_ro_seqs_p8_enabled(), "override(0) on apple10-ultra-96g+ must disable metal_gdn_ro_seqs_p8_enabled()");

    // 3) Fail-closed on non-Apple10 even when override(1) and optimize(true).
    md::set_hw_topo_override_for_test(&a9_m4_16g);
    g::metal::set_optimize(true);
    p::metal_gdn_ro_seqs_p8_set_override(1);
    expect(md::gdn_ro_seqs_p8_flag_on(), "override(1) must set flag_on");
    expect(!p::metal_gdn_ro_seqs_p8_enabled(), "non-Apple10 must fail closed even with override(1)");

    // 4) Fail-closed when gpu::metal::optimize() is false even on Apple10.
    md::set_hw_topo_override_for_test(&a10_pro_64g);
    g::metal::set_optimize(false);
    expect(!p::metal_gdn_ro_seqs_p8_enabled(), "optimize=false must fail closed even on Apple10");

    // 5) Active on Apple10 + optimize=true + override=1, and warm_gdn_a10_pipelines allocates 0 scratch bytes for p8.
    g::metal::set_optimize(true);
    const size_t scratch_before = md::gdn_a10_scratch_allocated_bytes();
    expect(p::metal_gdn_ro_seqs_p8_enabled(), "Apple10 + optimize + override(1) must enable metal_gdn_ro_seqs_p8");
    p::metal_gdn_a10_set_override(0);
    p::metal_a10_serial_fuse_set_override(0);
    p::warm_gdn_a10_pipelines();
    expect(md::gdn_a10_scratch_allocated_bytes() == scratch_before,
           "warm_gdn_a10_pipelines with only ro_seqs_p8 enabled must allocate 0 extra scratch bytes");
    expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
           "gdn_serial_xh_scratch_allocated_bytes() must be 0 when STRATA_METAL_A10_SERIAL_FUSE is disabled");
    expect(p::metal_a10_serial_wo_xh_buf(4096, 64, nullptr) == nullptr,
           "metal_a10_serial_wo_xh_buf must return nullptr when disabled");
    expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
           "disabled metal_a10_serial_wo_xh_buf must allocate 0 bytes");
    p::metal_a10_serial_fuse_set_override(-1);

    // 5b) Range-gated A10_SERIAL_FUSE tier matrix when STRATA_METAL_A10_SERIAL_FUSE env is unset:
    //     Ultra + autotune=1 sets mask=3, min_rows=64 (rows=63 stays OFF with 0 B scratch);
    //     Ultra + autotune=0 and all non-Ultra tiers stay OFF with 0 B scratch after warm.
    const char* sf_env_raw = std::getenv("STRATA_METAL_A10_SERIAL_FUSE");
    if (!sf_env_raw || !*sf_env_raw) {
        const md::MetalHwTopo a10_m5_16g = make_topo( 8, 16, 17, true);
        const md::MetalHwTopo a9_m3_24g  = make_topo(10, 24, 15, false);

        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::a10_serial_fuse_flag_mask() == 3, "Ultra autotune=1 serial fuse flag_mask == 3");
        expect(md::a10_serial_fuse_flag_min_rows() == 64, "Ultra autotune=1 serial fuse flag_min_rows == 64");
        expect(!p::metal_a10_serial_fuse_qsa_for_rows(63), "Ultra autotune=1 qsa_for_rows(63) == false");
        expect(!p::metal_a10_serial_fuse_gdn_for_rows(63), "Ultra autotune=1 gdn_for_rows(63) == false");
        expect(!p::metal_a10_serial_fuse_gr_enabled(), "Ultra autotune=1 gr_enabled == false");
        expect(p::metal_a10_serial_wo_xh_buf(4096, 63, nullptr) == nullptr,
               "Ultra autotune=1 serial_wo_xh_buf(rows=63) must stay nullptr");
        expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
               "rows=63 rejection must allocate 0 serial_xh scratch bytes");

        md::set_metal_autotune_override_for_test(0);
        p::warm_gdn_a10_pipelines();
        expect(!p::metal_a10_serial_fuse_enabled(), "Ultra autotune=0 serial fuse must roll back to OFF");
        expect(p::metal_a10_serial_wo_xh_buf(4096, 64, nullptr) == nullptr,
               "Ultra autotune=0 serial_wo_xh_buf(rows=64) must be nullptr");
        expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
               "Ultra autotune=0 warm must allocate 0 serial_xh scratch bytes");

        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {a10_pro_64g, a10_40c_64g, a10_m5_16g, a9_m4_16g, a9_m3_24g, a11_64c_256g}) {
            md::set_hw_topo_override_for_test(&t);
            p::warm_gdn_a10_pipelines();
            expect(!p::metal_a10_serial_fuse_enabled(), "non-Ultra tier must keep serial fuse OFF");
            expect(p::metal_a10_serial_wo_xh_buf(4096, 64, nullptr) == nullptr,
                   "non-Ultra tier serial_wo_xh_buf(rows=64) must be nullptr");
            expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
                   "non-Ultra tier warm must allocate 0 serial_xh scratch bytes");
        }
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }
    p::metal_gdn_a10_set_override(-1);

    // 6) Explicit strict (fast_math=false) pipeline compile checks.
    std::string err;
    auto* pso = g::metal::pipeline("poly_gdn_ro_seqs_p8", md::gdn_ro_seqs_p8_source().c_str(),
                                   "q4_gdn_state_reg_ro_128_seqs_p8_f4", err, /*fast_math=*/false);
    if (!pso) {
        std::printf("FAIL compile poly_gdn_ro_seqs_p8 (fast_math=false): %s\n", err.c_str());
        ++bad;
    } else if (g::metal::max_threads(pso) < 128u) {
        std::printf("FAIL max_threads poly_gdn_ro_seqs_p8: %u < 128\n", g::metal::max_threads(pso));
        ++bad;
    }
    for (const char* kn : {"q4_gdn_conv_l2_gates_ro_seqs_s1", "q4_gdn_out_sigmoid_half_s3"}) {
        std::string herr;
        auto* hpso = g::metal::pipeline("poly_gdn_ro_seqs_half", md::gdn_ro_seqs_half_source().c_str(),
                                        kn, herr, /*fast_math=*/false);
        if (!hpso) {
            std::printf("FAIL compile poly_gdn_ro_seqs_half::%s (fast_math=false): %s\n", kn, herr.c_str());
            ++bad;
        } else if (g::metal::max_threads(hpso) < 128u) {
            std::printf("FAIL max_threads poly_gdn_ro_seqs_half::%s: %u < 128\n", kn, g::metal::max_threads(hpso));
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS policy & compile: apple10-ultra-96g+ default-ON, autotune=0/non-ultra/override(0) OFF, "
                    "non-Apple10/optimize=false fail-closed, 0B scratch, strict (fast_math=false) max_threads>=128\n");
    }
    return bad;
}

struct BatchFixture {
    int n_seqs = 0;
    int v_heads = 0;
    int k_heads = 0;
    int conv_dim = 0;
    int d_inner = 0;
    int total_rows = 0;
    std::vector<int> first;
    std::vector<int> rows;

    std::vector<float> h_qg;
    std::vector<float> h_ba;
    std::vector<float> h_cw;
    std::vector<float> h_dt;
    std::vector<float> h_a;
    std::vector<float> h_on;
    std::vector<float> h_past_all;
    std::vector<float> h_state_all;

    size_t past_elems = 0;
    size_t state_elems = 0;

    BatchFixture(int ns, int vh, int kh, const std::vector<int>& m_vec, bool reverse_order, uint32_t seed)
        : n_seqs(ns), v_heads(vh), k_heads(kh),
          conv_dim((2 * kh + vh) * kDim), d_inner(vh * kDim),
          first(size_t(ns), 0), rows(m_vec) {
        std::mt19937 rng(seed);
        total_rows = 0;
        if (!reverse_order) {
            for (int si = 0; si < n_seqs; ++si) {
                first[size_t(si)] = total_rows;
                total_rows += rows[size_t(si)];
            }
        } else {
            for (int si = n_seqs - 1; si >= 0; --si) {
                first[size_t(si)] = total_rows;
                total_rows += rows[size_t(si)];
            }
        }
        past_elems = size_t(conv_dim) * 3ULL;
        state_elems = size_t(v_heads) * size_t(kDim) * size_t(kDim);

        h_qg = rand_vec(size_t(total_rows) * size_t(conv_dim + d_inner), rng, -1.5f, 1.5f);
        h_ba = rand_vec(size_t(total_rows) * size_t(2 * v_heads), rng, -2.5f, 2.5f);
        // Exercise both softplus branches (g > 20 and g <= 20).
        if (total_rows >= 1 && v_heads >= 2) {
            h_ba[size_t(v_heads + 0)] = 22.5f;
            h_ba[size_t(v_heads + 1)] = -8.0f;
        }
        h_cw = rand_vec(size_t(conv_dim) * 4ULL, rng, -0.6f, 0.6f);
        h_dt = rand_vec(size_t(v_heads), rng, -1.0f, 1.0f);
        h_a = rand_vec(size_t(v_heads), rng, -1.5f, -0.05f);
        h_on = rand_vec(size_t(kDim), rng, 0.5f, 1.8f);
        h_past_all = rand_vec(size_t(n_seqs) * past_elems, rng, -1.2f, 1.2f);
        h_state_all = rand_vec(size_t(n_seqs) * state_elems, rng, -0.5f, 0.5f);
    }
};

std::vector<int> make_het_rows(int n_seqs, int single_m) {
    static constexpr int kHet[] = {1, 2, 3, 4, 8};
    std::vector<int> m(static_cast<size_t>(n_seqs), 0);
    if (n_seqs == 1) {
        m[0] = single_m;
        return m;
    }
    for (int i = 0; i < n_seqs; ++i) {
        m[size_t(i)] = kHet[size_t(i) % std::size(kHet)];
    }
    return m;
}

int run_one_ro_seqs_case(g::Stream s, int n_seqs, int vh, int kh, const std::vector<int>& m_vec,
                         bool with_xq, bool reverse_order, uint32_t seed, float& worst_abs) {
    BatchFixture fx(n_seqs, vh, kh, m_vec, reverse_order, seed);
    const size_t qkv_n = size_t(fx.total_rows) * size_t(fx.conv_dim);
    const size_t ab_n = size_t(fx.total_rows) * size_t(fx.v_heads);
    const size_t out_n = size_t(fx.total_rows) * size_t(fx.d_inner);
    const size_t xq_b = with_xq ? q8_1_bytes(fx.d_inner, fx.total_rows) : 0ULL;

    Buffer d_qg(fx.h_qg);
    Buffer d_ba(fx.h_ba);
    Buffer d_cw(fx.h_cw);
    Buffer d_dt(fx.h_dt);
    Buffer d_a(fx.h_a);
    Buffer d_on(fx.h_on);
    Buffer d_past(fx.h_past_all);
    Buffer d_state(fx.h_state_all);

    Buffer d_raw_ref(qkv_n * 4ULL), d_qkv_ref(qkv_n * 4ULL), d_al_ref(ab_n * 4ULL), d_be_ref(ab_n * 4ULL);
    Buffer d_raw_got(qkv_n * 4ULL), d_qkv_got(qkv_n * 4ULL), d_al_got(ab_n * 4ULL), d_be_got(ab_n * 4ULL);
    const std::vector<float> nan_out(out_n, std::numeric_limits<float>::quiet_NaN());
    Buffer d_out_ref(nan_out), d_out_got(nan_out);
    Buffer d_xq_ref(std::max<size_t>(xq_b, 64ULL)), d_xq_got(std::max<size_t>(xq_b, 64ULL));
    if (with_xq) {
        ck(g::memset_device(d_xq_ref.ptr, 0xA5, xq_b));
        ck(g::memset_device(d_xq_got.ptr, 0xA5, xq_b));
    }

    p::Q4GdnRoSeqs segs{};
    segs.n = n_seqs;
    for (int si = 0; si < n_seqs; ++si) {
        segs.first[si] = fx.first[size_t(si)];
        segs.rows[si] = fx.rows[size_t(si)];
        segs.past[si] = d_past.as() + size_t(si) * fx.past_elems;
        segs.state[si] = d_state.as() + size_t(si) * fx.state_elems;
    }

    char lbl[160];
    std::snprintf(lbl, sizeof(lbl), "ro_seqs n=%d vh=%d kh=%d rows=%d xq=%d rev=%d",
                  n_seqs, vh, kh, fx.total_rows, with_xq ? 1 : 0, reverse_order ? 1 : 0);

    int bad = 0;
    const uint64_t cnt0 = md::gdn_ro_seqs_p8_dispatch_count_for_test();
    p::metal_gdn_ro_seqs_p8_set_override(0);
    p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                   d_raw_ref.as(), d_qkv_ref.as(), d_al_ref.as(), d_be_ref.as(),
                                   d_dt.as(), d_a.as(), d_on.as(), d_out_ref.as(),
                                   with_xq ? d_xq_ref.ptr : nullptr,
                                   kDim, vh, kh, fx.total_rows, kEps, s, /*state_bf16=*/false);
    ck(g::stream_synchronize(s));
    const uint64_t cnt1 = md::gdn_ro_seqs_p8_dispatch_count_for_test();
    if (cnt1 != cnt0) {
        std::printf("FAIL %s: flag=0 incremented p8 dispatch count %llu -> %llu\n",
                    lbl, (unsigned long long) cnt0, (unsigned long long) cnt1);
        ++bad;
    }

    p::metal_gdn_ro_seqs_p8_set_override(1);
    p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                   d_raw_got.as(), d_qkv_got.as(), d_al_got.as(), d_be_got.as(),
                                   d_dt.as(), d_a.as(), d_on.as(), d_out_got.as(),
                                   with_xq ? d_xq_got.ptr : nullptr,
                                   kDim, vh, kh, fx.total_rows, kEps, s, /*state_bf16=*/false);
    ck(g::stream_synchronize(s));
    const uint64_t cnt2 = md::gdn_ro_seqs_p8_dispatch_count_for_test();
    if (cnt2 != cnt1 + 1ULL) {
        std::printf("FAIL %s: flag=1 expected p8 dispatch count +1, got %llu -> %llu\n",
                    lbl, (unsigned long long) cnt1, (unsigned long long) cnt2);
        ++bad;
    }

    bad += check_f32_max_abs(d_out_got.read(out_n), d_out_ref.read(out_n), kMaxAbsTol, lbl, worst_abs);
    bad += check_exact_bytes(d_raw_got.read<uint8_t>(qkv_n * 4ULL), d_raw_ref.read<uint8_t>(qkv_n * 4ULL), "ro_raw_qkv");
    bad += check_exact_bytes(d_qkv_got.read<uint8_t>(qkv_n * 4ULL), d_qkv_ref.read<uint8_t>(qkv_n * 4ULL), "ro_qkv");
    bad += check_exact_bytes(d_al_got.read<uint8_t>(ab_n * 4ULL), d_al_ref.read<uint8_t>(ab_n * 4ULL), "ro_alpha");
    bad += check_exact_bytes(d_be_got.read<uint8_t>(ab_n * 4ULL), d_be_ref.read<uint8_t>(ab_n * 4ULL), "ro_beta");
    if (with_xq) {
        bad += check_q8_1_parity(d_xq_got.read<uint8_t>(xq_b), d_xq_ref.read<uint8_t>(xq_b), lbl);
    }

    // Verify RO invariant: past and state buffers must be completely untouched.
    const auto past_after = d_past.read<uint8_t>(fx.h_past_all.size() * 4ULL);
    const auto state_after = d_state.read<uint8_t>(fx.h_state_all.size() * 4ULL);
    if (std::memcmp(past_after.data(), fx.h_past_all.data(), past_after.size()) != 0) {
        std::printf("FAIL %s: past mutated by read-only kernel\n", lbl);
        ++bad;
    }
    if (std::memcmp(state_after.data(), fx.h_state_all.data(), state_after.size()) != 0) {
        std::printf("FAIL %s: state mutated by read-only kernel\n", lbl);
        ++bad;
    }
    return bad;
}

int run_one_seqs_ro_case(g::Stream s, int n_seqs, int vh, int kh, const std::vector<int>& m_vec,
                         bool with_xq, bool reverse_order, uint32_t seed, float& worst_abs) {
    BatchFixture fx(n_seqs, vh, kh, m_vec, reverse_order, seed);
    const size_t qkv_n = size_t(fx.total_rows) * size_t(fx.conv_dim);
    const size_t ab_n = size_t(fx.total_rows) * size_t(fx.v_heads);
    const size_t out_n = size_t(fx.total_rows) * size_t(fx.d_inner);
    const size_t xq_b = with_xq ? q8_1_bytes(fx.d_inner, fx.total_rows) : 0ULL;

    Buffer d_qg(fx.h_qg);
    Buffer d_ba(fx.h_ba);
    Buffer d_cw(fx.h_cw);
    Buffer d_dt(fx.h_dt);
    Buffer d_a(fx.h_a);
    Buffer d_on(fx.h_on);
    Buffer d_past(fx.h_past_all);
    Buffer d_state(fx.h_state_all);

    Buffer d_raw_ref(qkv_n * 4ULL), d_qkv_ref(qkv_n * 4ULL), d_al_ref(ab_n * 4ULL), d_be_ref(ab_n * 4ULL);
    Buffer d_raw_got(qkv_n * 4ULL), d_qkv_got(qkv_n * 4ULL), d_al_got(ab_n * 4ULL), d_be_got(ab_n * 4ULL);
    const std::vector<float> nan_out(out_n, std::numeric_limits<float>::quiet_NaN());
    Buffer d_out_ref(nan_out), d_out_got(nan_out);
    Buffer d_xq_ref(std::max<size_t>(xq_b, 64ULL)), d_xq_got(std::max<size_t>(xq_b, 64ULL));
    if (with_xq) {
        ck(g::memset_device(d_xq_ref.ptr, 0xA5, xq_b));
        ck(g::memset_device(d_xq_got.ptr, 0xA5, xq_b));
    }

    p::SeqStates conv{}, delta{};
    conv.n = delta.n = n_seqs;
    for (int si = 0; si < n_seqs; ++si) {
        conv.first[si] = delta.first[si] = fx.first[size_t(si)];
        conv.rows[si] = delta.rows[si] = fx.rows[size_t(si)];
        conv.state[si] = d_past.as() + size_t(si) * fx.past_elems;
        delta.state[si] = d_state.as() + size_t(si) * fx.state_elems;
    }

    char lbl[160];
    std::snprintf(lbl, sizeof(lbl), "seqs_ro n=%d vh=%d kh=%d rows=%d xq=%d rev=%d",
                  n_seqs, vh, kh, fx.total_rows, with_xq ? 1 : 0, reverse_order ? 1 : 0);

    int bad = 0;
    const uint64_t cnt0 = md::gdn_ro_seqs_p8_dispatch_count_for_test();
    p::metal_gdn_ro_seqs_p8_set_override(0);
    p::q4_gdn_decode_fused_seqs_ro(d_qg.as(), d_ba.as(), d_cw.as(), conv,
                                   d_raw_ref.as(), d_qkv_ref.as(), d_al_ref.as(), d_be_ref.as(),
                                   d_dt.as(), d_a.as(), delta, d_on.as(), d_out_ref.as(),
                                   with_xq ? d_xq_ref.ptr : nullptr,
                                   kDim, vh, kh, fx.total_rows, kEps, s, /*state_bf16=*/false);
    ck(g::stream_synchronize(s));
    const uint64_t cnt1 = md::gdn_ro_seqs_p8_dispatch_count_for_test();
    if (cnt1 != cnt0) {
        std::printf("FAIL %s: flag=0 incremented p8 dispatch count %llu -> %llu\n",
                    lbl, (unsigned long long) cnt0, (unsigned long long) cnt1);
        ++bad;
    }

    p::metal_gdn_ro_seqs_p8_set_override(1);
    p::q4_gdn_decode_fused_seqs_ro(d_qg.as(), d_ba.as(), d_cw.as(), conv,
                                   d_raw_got.as(), d_qkv_got.as(), d_al_got.as(), d_be_got.as(),
                                   d_dt.as(), d_a.as(), delta, d_on.as(), d_out_got.as(),
                                   with_xq ? d_xq_got.ptr : nullptr,
                                   kDim, vh, kh, fx.total_rows, kEps, s, /*state_bf16=*/false);
    ck(g::stream_synchronize(s));
    const uint64_t cnt2 = md::gdn_ro_seqs_p8_dispatch_count_for_test();
    if (cnt2 != cnt1 + 1ULL) {
        std::printf("FAIL %s: flag=1 expected p8 dispatch count +1, got %llu -> %llu\n",
                    lbl, (unsigned long long) cnt1, (unsigned long long) cnt2);
        ++bad;
    }

    bad += check_f32_max_abs(d_out_got.read(out_n), d_out_ref.read(out_n), kMaxAbsTol, lbl, worst_abs);
    bad += check_exact_bytes(d_raw_got.read<uint8_t>(qkv_n * 4ULL), d_raw_ref.read<uint8_t>(qkv_n * 4ULL), "ro_raw_qkv");
    bad += check_exact_bytes(d_qkv_got.read<uint8_t>(qkv_n * 4ULL), d_qkv_ref.read<uint8_t>(qkv_n * 4ULL), "ro_qkv");
    bad += check_exact_bytes(d_al_got.read<uint8_t>(ab_n * 4ULL), d_al_ref.read<uint8_t>(ab_n * 4ULL), "ro_alpha");
    bad += check_exact_bytes(d_be_got.read<uint8_t>(ab_n * 4ULL), d_be_ref.read<uint8_t>(ab_n * 4ULL), "ro_beta");
    if (with_xq) {
        bad += check_q8_1_parity(d_xq_got.read<uint8_t>(xq_b), d_xq_ref.read<uint8_t>(xq_b), lbl);
    }

    const auto past_after = d_past.read<uint8_t>(fx.h_past_all.size() * 4ULL);
    const auto state_after = d_state.read<uint8_t>(fx.h_state_all.size() * 4ULL);
    if (std::memcmp(past_after.data(), fx.h_past_all.data(), past_after.size()) != 0) {
        std::printf("FAIL %s: past mutated by read-only kernel\n", lbl);
        ++bad;
    }
    if (std::memcmp(state_after.data(), fx.h_state_all.data(), state_after.size()) != 0) {
        std::printf("FAIL %s: state mutated by read-only kernel\n", lbl);
        ++bad;
    }
    return bad;
}

int test_wrappers_parity(g::Stream s) {
    FakeApple10Guard a10_guard;
    int bad = 0;
    int ro_cases = 0;
    int seqs_cases = 0;
    float worst_ro = 0.0f;
    float worst_seqs = 0.0f;

    struct HeadCfg { int vh; int kh; };
    const HeadCfg head_cfgs[] = {
        {4, 4},     // k_heads == v_heads
        {32, 16},   // Qwen4 GQA k_heads < v_heads
    };
    const int ro_n_list[] = {1, 4, 16, 32, 64};
    const int seqs_n_list[] = {1, 4, 16};

    uint32_t seed = 1001u;
    for (const auto& hc : head_cfgs) {
        for (int ns : ro_n_list) {
            const std::vector<int> m_vec = make_het_rows(ns, /*single_m=*/(hc.vh == 4 ? 1 : 8));
            for (bool with_xq : {false, true}) {
                bad += run_one_ro_seqs_case(s, ns, hc.vh, hc.kh, m_vec, with_xq, /*reverse_order=*/false, seed++, worst_ro);
                ++ro_cases;
            }
        }
        // Extra n_seqs=1 opposite single_m + non-monotonic reversed first[si] span check.
        bad += run_one_ro_seqs_case(s, 1, hc.vh, hc.kh, make_het_rows(1, hc.vh == 4 ? 8 : 3), true, false, seed++, worst_ro);
        ++ro_cases;
        bad += run_one_ro_seqs_case(s, 16, hc.vh, hc.kh, make_het_rows(16, 4), true, /*reverse_order=*/true, seed++, worst_ro);
        ++ro_cases;

        for (int ns : seqs_n_list) {
            const std::vector<int> m_vec = make_het_rows(ns, /*single_m=*/(hc.vh == 4 ? 1 : 8));
            for (bool with_xq : {false, true}) {
                bad += run_one_seqs_ro_case(s, ns, hc.vh, hc.kh, m_vec, with_xq, /*reverse_order=*/false, seed++, worst_seqs);
                ++seqs_cases;
            }
        }
        bad += run_one_seqs_ro_case(s, 1, hc.vh, hc.kh, make_het_rows(1, hc.vh == 4 ? 8 : 3), true, false, seed++, worst_seqs);
        ++seqs_cases;
        bad += run_one_seqs_ro_case(s, 16, hc.vh, hc.kh, make_het_rows(16, 4), false, /*reverse_order=*/true, seed++, worst_seqs);
        ++seqs_cases;
    }

    if (bad == 0) {
        std::printf("PASS wrappers parity: q4_gdn_decode_fused_ro_seqs (%d cases, n=1..64, max_abs=%g < %g) & "
                    "q4_gdn_decode_fused_seqs_ro (%d cases, n=1..16, max_abs=%g < %g)\n",
                    ro_cases, worst_ro, kMaxAbsTol, seqs_cases, worst_seqs, kMaxAbsTol);
    }
    return bad;
}

int test_fallbacks_and_icb(g::Stream s) {
    const md::MetalHwTopo real_topo = md::hw_topo();
    FakeApple10Guard a10_guard;
    int bad = 0;

    // 1) Misaligned state[si] (+4 bytes) must fall back to scalar without dispatching p8_f4.
    {
        BatchFixture fx(4, 8, 4, {1, 2, 3, 4}, false, 7771u);
        const size_t qkv_n = size_t(fx.total_rows) * size_t(fx.conv_dim);
        const size_t ab_n = size_t(fx.total_rows) * size_t(fx.v_heads);
        const size_t out_n = size_t(fx.total_rows) * size_t(fx.d_inner);

        Buffer d_qg(fx.h_qg), d_ba(fx.h_ba), d_cw(fx.h_cw), d_dt(fx.h_dt), d_a(fx.h_a), d_on(fx.h_on);
        Buffer d_past(fx.h_past_all);
        // Oversized by 4 floats; shift seq 1 by +1 float (+4B, misaligned for float4).
        std::vector<float> padded_st(fx.h_state_all.size() + 4ULL, 0.0f);
        std::copy(fx.h_state_all.begin(), fx.h_state_all.end(), padded_st.begin() + 1);
        Buffer d_state_mis(padded_st);

        Buffer d_raw(qkv_n * 4ULL), d_qkv(qkv_n * 4ULL), d_al(ab_n * 4ULL), d_be(ab_n * 4ULL);
        Buffer d_out_ref(out_n * 4ULL), d_out_got(out_n * 4ULL);

        p::Q4GdnRoSeqs segs{};
        segs.n = fx.n_seqs;
        for (int si = 0; si < fx.n_seqs; ++si) {
            segs.first[si] = fx.first[size_t(si)];
            segs.rows[si] = fx.rows[size_t(si)];
            segs.past[si] = d_past.as() + size_t(si) * fx.past_elems;
            segs.state[si] = d_state_mis.as() + 1ULL + size_t(si) * fx.state_elems;
        }

        p::metal_gdn_ro_seqs_p8_set_override(0);
        p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_on.as(), d_out_ref.as(), nullptr,
                                       kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, false);
        ck(g::stream_synchronize(s));

        const uint64_t cnt_before = md::gdn_ro_seqs_p8_dispatch_count_for_test();
        p::metal_gdn_ro_seqs_p8_set_override(1);
        p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_on.as(), d_out_got.as(), nullptr,
                                       kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, false);
        ck(g::stream_synchronize(s));
        const uint64_t cnt_after = md::gdn_ro_seqs_p8_dispatch_count_for_test();
        if (cnt_after != cnt_before) {
            std::printf("FAIL misaligned fallback: p8 dispatched despite +4B misaligned state (%llu -> %llu)\n",
                        (unsigned long long) cnt_before, (unsigned long long) cnt_after);
            ++bad;
        }
        bad += check_exact_bytes(d_out_got.read<uint8_t>(out_n * 4ULL),
                                 d_out_ref.read<uint8_t>(out_n * 4ULL), "misaligned_fallback_out");
    }

    // 2) state_bf16=true must bypass FP32 p8_f4 cleanly (both wrappers).
    if (p::metal_gdn_state_bf16_hw_supported(real_topo)) {
        BatchFixture fx(4, 8, 4, {1, 2, 3, 4}, false, 7772u);
        const size_t qkv_n = size_t(fx.total_rows) * size_t(fx.conv_dim);
        const size_t ab_n = size_t(fx.total_rows) * size_t(fx.v_heads);
        const size_t out_n = size_t(fx.total_rows) * size_t(fx.d_inner);

        std::vector<uint16_t> bf16_st(fx.h_state_all.size());
        for (size_t i = 0; i < fx.h_state_all.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &fx.h_state_all[i], 4);
            bf16_st[i] = uint16_t(u >> 16);
        }
        Buffer d_qg(fx.h_qg), d_ba(fx.h_ba), d_cw(fx.h_cw), d_dt(fx.h_dt), d_a(fx.h_a), d_on(fx.h_on);
        Buffer d_past(fx.h_past_all);
        Buffer d_st_bf16(bf16_st.size() * 2ULL);
        d_st_bf16.put(bf16_st.data(), bf16_st.size() * 2ULL);

        Buffer d_raw(qkv_n * 4ULL), d_qkv(qkv_n * 4ULL), d_al(ab_n * 4ULL), d_be(ab_n * 4ULL);
        Buffer d_out_ref(out_n * 4ULL), d_out_got(out_n * 4ULL);

        p::Q4GdnRoSeqs segs{};
        p::SeqStates conv{}, delta{};
        segs.n = conv.n = delta.n = fx.n_seqs;
        for (int si = 0; si < fx.n_seqs; ++si) {
            segs.first[si] = conv.first[si] = delta.first[si] = fx.first[size_t(si)];
            segs.rows[si] = conv.rows[si] = delta.rows[si] = fx.rows[size_t(si)];
            segs.past[si] = conv.state[si] = d_past.as() + size_t(si) * fx.past_elems;
            auto* st_p = reinterpret_cast<float*>(d_st_bf16.as<uint16_t>() + size_t(si) * fx.state_elems);
            segs.state[si] = delta.state[si] = st_p;
        }

        const uint64_t cnt_before = md::gdn_ro_seqs_p8_dispatch_count_for_test();
        p::metal_gdn_ro_seqs_p8_set_override(0);
        p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_on.as(), d_out_ref.as(), nullptr,
                                       kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, /*state_bf16=*/true);
        ck(g::stream_synchronize(s));

        p::metal_gdn_ro_seqs_p8_set_override(1);
        p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_on.as(), d_out_got.as(), nullptr,
                                       kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, /*state_bf16=*/true);
        ck(g::stream_synchronize(s));
        bad += check_exact_bytes(d_out_got.read<uint8_t>(out_n * 4ULL),
                                 d_out_ref.read<uint8_t>(out_n * 4ULL), "bf16_ro_seqs_bypass");

        p::q4_gdn_decode_fused_seqs_ro(d_qg.as(), d_ba.as(), d_cw.as(), conv,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), delta, d_on.as(), d_out_got.as(), nullptr,
                                       kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, /*state_bf16=*/true);
        ck(g::stream_synchronize(s));
        bad += check_exact_bytes(d_out_got.read<uint8_t>(out_n * 4ULL),
                                 d_out_ref.read<uint8_t>(out_n * 4ULL), "bf16_seqs_ro_bypass");

        const uint64_t cnt_after = md::gdn_ro_seqs_p8_dispatch_count_for_test();
        if (cnt_after != cnt_before) {
            std::printf("FAIL bf16 bypass: p8 dispatched on state_bf16=true (%llu -> %llu)\n",
                        (unsigned long long) cnt_before, (unsigned long long) cnt_after);
            ++bad;
        }
    }

    // 3) 3x Metal ICB Graph replay parity for q4_gdn_decode_fused_ro_seqs (p8 ON).
    {
        BatchFixture fx(8, 32, 16, {1, 2, 3, 4, 8, 2, 4, 1}, false, 7773u);
        const size_t qkv_n = size_t(fx.total_rows) * size_t(fx.conv_dim);
        const size_t ab_n = size_t(fx.total_rows) * size_t(fx.v_heads);
        const size_t out_n = size_t(fx.total_rows) * size_t(fx.d_inner);
        const size_t xq_b = q8_1_bytes(fx.d_inner, fx.total_rows);

        Buffer d_qg(fx.h_qg), d_ba(fx.h_ba), d_cw(fx.h_cw), d_dt(fx.h_dt), d_a(fx.h_a), d_on(fx.h_on);
        Buffer d_past(fx.h_past_all), d_state(fx.h_state_all);
        Buffer d_raw(qkv_n * 4ULL), d_qkv(qkv_n * 4ULL), d_al(ab_n * 4ULL), d_be(ab_n * 4ULL);
        Buffer d_out(out_n * 4ULL), d_xq(xq_b);
        const std::vector<float> nan_out(out_n, std::numeric_limits<float>::quiet_NaN());

        p::Q4GdnRoSeqs segs{};
        segs.n = fx.n_seqs;
        for (int si = 0; si < fx.n_seqs; ++si) {
            segs.first[si] = fx.first[size_t(si)];
            segs.rows[si] = fx.rows[size_t(si)];
            segs.past[si] = d_past.as() + size_t(si) * fx.past_elems;
            segs.state[si] = d_state.as() + size_t(si) * fx.state_elems;
        }

        // Eager reference (flag OFF)
        p::metal_gdn_ro_seqs_p8_set_override(0);
        d_out.put(nan_out.data(), out_n * 4ULL);
        p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_on.as(), d_out.as(), d_xq.ptr,
                                       kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, false);
        ck(g::stream_synchronize(s));
        const auto scalar_out = d_out.read(out_n);

        // Eager p8 (flag ON)
        p::metal_gdn_ro_seqs_p8_set_override(1);
        d_out.put(nan_out.data(), out_n * 4ULL);
        p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_on.as(), d_out.as(), d_xq.ptr,
                                       kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, false);
        ck(g::stream_synchronize(s));
        const auto eager_out_bytes = d_out.read<uint8_t>(out_n * 4ULL);
        const auto eager_xq_bytes = d_xq.read<uint8_t>(xq_b);

        // Capture in Metal ICB Graph
        const uint64_t cnt_before = md::gdn_ro_seqs_p8_dispatch_count_for_test();
        ck(g::begin_capture(s));
        p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_on.as(), d_out.as(), d_xq.ptr,
                                       kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, false);
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        const uint64_t cnt_after = md::gdn_ro_seqs_p8_dispatch_count_for_test();
        if (cnt_after != cnt_before + 1ULL) {
            std::printf("FAIL icb capture: expected p8 dispatch count +1, got %llu -> %llu\n",
                        (unsigned long long) cnt_before, (unsigned long long) cnt_after);
            ++bad;
        }
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));

        float icb_worst = 0.0f;
        for (int rep = 0; rep < 3; ++rep) {
            d_out.put(nan_out.data(), out_n * 4ULL);
            ck(g::memset_device(d_xq.ptr, 0xA5, xq_b));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            bad += check_exact_bytes(d_out.read<uint8_t>(out_n * 4ULL), eager_out_bytes, "icb_out_vs_eager");
            bad += check_exact_bytes(d_xq.read<uint8_t>(xq_b), eager_xq_bytes, "icb_xq_vs_eager");
            bad += check_f32_max_abs(d_out.read(out_n), scalar_out, kMaxAbsTol, "icb_out_vs_scalar", icb_worst);
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    if (bad == 0) {
        std::printf("PASS fallbacks & ICB: misaligned +4B fallback, state_bf16 bypass, 3x ICB replay bit-exact\n");
    }
    return bad;
}

int check_f16_vs_f32_ref(const std::vector<uint16_t>& got_u16, const std::vector<float>& ref_f32,
                         const char* label, float& out_max_abs) {
    if (got_u16.size() != ref_f32.size()) {
        std::printf("FAIL %s: f16 size mismatch %zu vs %zu\n", label, got_u16.size(), ref_f32.size());
        return 1;
    }
    auto half_ord = [](uint16_t h) -> int32_t {
        return (h & 0x8000u) ? -int32_t(h & 0x7FFFu) : int32_t(h & 0x7FFFu);
    };
    float max_abs = 0.0f;
    size_t bad_count = 0;
    size_t first_bad = 0;
    uint16_t first_got = 0, first_exp = 0;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        const uint16_t g_u16 = got_u16[i];
        const float clamped = std::clamp(ref_f32[i], -65504.0f, 65504.0f);
        const uint16_t e_u16 = ggml_fp32_to_fp16(clamped);
        const bool g_inf_nan = (g_u16 & 0x7C00u) == 0x7C00u;
        const float g_f = ggml_fp16_to_fp32(g_u16);
        const float e_f = ggml_fp16_to_fp32(e_u16);
        const float diff = std::fabs(g_f - e_f);
        const int32_t ulp = std::abs(half_ord(g_u16) - half_ord(e_u16));
        if (g_inf_nan || !std::isfinite(g_f) || !std::isfinite(e_f) || ulp > 1 || diff >= 2e-3f) {
            if (bad_count == 0) {
                first_bad = i;
                first_got = g_u16;
                first_exp = e_u16;
            }
            ++bad_count;
        }
        if (std::isfinite(diff)) max_abs = std::max(max_abs, diff);
    }
    out_max_abs = std::max(out_max_abs, max_abs);
    if (bad_count != 0) {
        std::printf("FAIL %s: f16 bad=%zu first=%zu got=0x%04x(%g) exp=0x%04x(%g) max_abs=%g\n",
                    label, bad_count, first_bad, first_got, ggml_fp16_to_fp32(first_got),
                    first_exp, ggml_fp16_to_fp32(first_exp), max_abs);
        return 1;
    }
    return 0;
}

int test_ro_seqs_to_half_parity(g::Stream s) {
    PolicyStateGuard policy_guard;
    int bad = 0;
    const bool real_a10 = md::hw_topo().is_apple10;
    const bool real_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    g::metal::set_optimize(true);

    // 1) Guard rejection tests on gdn_ro_seqs_to_half_raw (zero dispatches on invalid inputs).
    {
        BatchFixture fx(4, 32, 16, {8, 8, 8, 8}, false, 8801u);
        const size_t qkv_n = size_t(fx.total_rows) * size_t(fx.conv_dim);
        const size_t ab_n = size_t(fx.total_rows) * size_t(fx.v_heads);
        const size_t out_n = size_t(fx.total_rows) * size_t(fx.d_inner);
        Buffer d_qg(fx.h_qg), d_ba(fx.h_ba), d_cw(fx.h_cw), d_dt(fx.h_dt), d_a(fx.h_a), d_on(fx.h_on);
        Buffer d_past(fx.h_past_all), d_state(fx.h_state_all);
        Buffer d_raw(qkv_n * 4ULL), d_qkv(qkv_n * 4ULL + 16ULL), d_al(ab_n * 4ULL), d_be(ab_n * 4ULL);
        Buffer d_gated(out_n * 4ULL), d_xh(out_n * 2ULL + 16ULL);

        p::Q4GdnRoSeqs segs{};
        segs.n = fx.n_seqs;
        for (int si = 0; si < fx.n_seqs; ++si) {
            segs.first[si] = fx.first[size_t(si)];
            segs.rows[si] = fx.rows[size_t(si)];
            segs.past[si] = d_past.as() + size_t(si) * fx.past_elems;
            segs.state[si] = d_state.as() + size_t(si) * fx.state_elems;
        }

        const uint64_t c0 = md::gdn_ro_seqs_to_half_dispatch_count_for_test();
        auto check_rej = [&](const char* lbl, const p::Q4GdnRoSeqs& sg, float* rq, float* gs, void* xh, int sd) {
            if (md::gdn_ro_seqs_to_half_raw(d_qg.as(), d_ba.as(), d_cw.as(), sg,
                                            d_raw.as(), rq, d_al.as(), d_be.as(),
                                            d_dt.as(), d_a.as(), d_on.as(), gs, xh,
                                            sd, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s)) {
                std::printf("FAIL to_half guard(%s): expected false\n", lbl);
                ++bad;
            }
        };
        check_rej("bad_s_dim", segs, d_qkv.as(), d_gated.as(), d_xh.ptr, 64);
        check_rej("null_out_xh", segs, d_qkv.as(), d_gated.as(), nullptr, kDim);
        check_rej("alias_gated_xh", segs, d_qkv.as(), d_gated.as(), d_gated.ptr, kDim);
        check_rej("misaligned_xh", segs, d_qkv.as(), d_gated.as(), static_cast<uint8_t*>(d_xh.ptr) + 2, kDim);
        check_rej("misaligned_ro_qkv", segs, d_qkv.as() + 1, d_gated.as(), d_xh.ptr, kDim);
        {
            p::Q4GdnRoSeqs bad_ov = segs;
            bad_ov.first[1] = bad_ov.first[0] + 2;  // overlap with seq 0
            check_rej("overlap_segs", bad_ov, d_qkv.as(), d_gated.as(), d_xh.ptr, kDim);
        }
        {
            p::Q4GdnRoSeqs bad_st = segs;
            bad_st.state[0] = d_state.as() + 1;  // +4B misaligned state
            check_rej("misaligned_state", bad_st, d_qkv.as(), d_gated.as(), d_xh.ptr, kDim);
        }
        if (md::gdn_ro_seqs_to_half_dispatch_count_for_test() != c0) {
            std::printf("FAIL to_half guards: rejected calls incremented dispatch counter\n");
            ++bad;
        }

        // Disabled wrapper must return nullptr and allocate 0 bytes in GdnSerialXhScratch.
        p::metal_a10_serial_fuse_set_override(0);
        p::metal_gdn_ro_seqs_p8_set_override(1);
        void* p_off = p::metal_gdn_a10_decode_ro_seqs_to_half(
            d_qg.as(), d_ba.as(), d_cw.as(), segs,
            d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_a.as(), d_on.as(), d_gated.as(),
            kDim, fx.v_heads, fx.k_heads, fx.total_rows, kEps, s, false);
        if (p_off != nullptr || md::gdn_serial_xh_scratch_allocated_bytes() != 0) {
            std::printf("FAIL to_half disabled: ptr=%p scratch=%zu\n",
                        p_off, md::gdn_serial_xh_scratch_allocated_bytes());
            ++bad;
        }
    }

    // 2) Raw GPU parity across R=32 (4x8), R=64 (16x4), R=256 (64x4), plus reversed spans.
    struct HalfCase { int n_seqs; int m_each; int vh; int kh; bool rev; const char* tag; };
    const HalfCase cases[] = {
        {4,  8, 32, 16, false, "R32_4x8"},
        {16, 4, 32, 16, false, "R64_16x4"},
        {64, 4, 32, 16, false, "R256_64x4"},
        {16, 4, 32, 16, true,  "R64_16x4_rev"},
    };
    float worst_raw_f16 = 0.0f;
    float worst_wrap_f16 = 0.0f;
    int raw_checks = 0;
    int wrap_checks = 0;

    if (real_a10 && real_m4) {
        p::metal_a10_serial_fuse_set_override(2);
        p::metal_gdn_ro_seqs_p8_set_override(1);
        p::warm_gdn_a10_pipelines();
        if (md::gdn_serial_xh_scratch_allocated_bytes() != 2097152ULL) {
            std::printf("FAIL GdnSerialXhScratch warmed bytes: got %zu expected 2097152\n",
                        md::gdn_serial_xh_scratch_allocated_bytes());
            ++bad;
        }
    }

    uint32_t seed = 9101u;
    for (const auto& tc : cases) {
        std::vector<int> m_vec(size_t(tc.n_seqs), tc.m_each);
        BatchFixture fx(tc.n_seqs, tc.vh, tc.kh, m_vec, tc.rev, seed++);
        const size_t qkv_n = size_t(fx.total_rows) * size_t(fx.conv_dim);
        const size_t ab_n = size_t(fx.total_rows) * size_t(fx.v_heads);
        const size_t out_n = size_t(fx.total_rows) * size_t(fx.d_inner);

        Buffer d_qg(fx.h_qg), d_ba(fx.h_ba), d_cw(fx.h_cw), d_dt(fx.h_dt), d_a(fx.h_a), d_on(fx.h_on);
        Buffer d_past(fx.h_past_all), d_state(fx.h_state_all);
        Buffer d_raw_ref(qkv_n * 4ULL), d_qkv_ref(qkv_n * 4ULL), d_al_ref(ab_n * 4ULL), d_be_ref(ab_n * 4ULL);
        Buffer d_raw_got(qkv_n * 4ULL), d_qkv_got(qkv_n * 4ULL), d_al_got(ab_n * 4ULL), d_be_got(ab_n * 4ULL);
        const std::vector<float> nan_out(out_n, std::numeric_limits<float>::quiet_NaN());
        Buffer d_out_ref(nan_out), d_gated_got(nan_out);
        Buffer d_xh_got(out_n * 2ULL);
        ck(g::memset_device(d_xh_got.ptr, 0xFF, out_n * 2ULL));

        p::Q4GdnRoSeqs segs{};
        segs.n = fx.n_seqs;
        for (int si = 0; si < fx.n_seqs; ++si) {
            segs.first[si] = fx.first[size_t(si)];
            segs.rows[si] = fx.rows[size_t(si)];
            segs.past[si] = d_past.as() + size_t(si) * fx.past_elems;
            segs.state[si] = d_state.as() + size_t(si) * fx.state_elems;
        }

        // Reference via q4_gdn_decode_fused_ro_seqs (with P=8 strict scan)
        {
            FakeApple10Guard a10_ref;
            p::metal_gdn_ro_seqs_p8_set_override(1);
            p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                           d_raw_ref.as(), d_qkv_ref.as(), d_al_ref.as(), d_be_ref.as(),
                                           d_dt.as(), d_a.as(), d_on.as(), d_out_ref.as(), nullptr,
                                           kDim, tc.vh, tc.kh, fx.total_rows, kEps, s, false);
            ck(g::stream_synchronize(s));
        }
        const auto ref_out = d_out_ref.read(out_n);
        const auto ref_raw = d_raw_ref.read<uint8_t>(qkv_n * 4ULL);
        const auto ref_qkv = d_qkv_ref.read<uint8_t>(qkv_n * 4ULL);
        const auto ref_al = d_al_ref.read<uint8_t>(ab_n * 4ULL);
        const auto ref_be = d_be_ref.read<uint8_t>(ab_n * 4ULL);

        // Raw fused-to-half launcher
        const uint64_t h0 = md::gdn_ro_seqs_to_half_dispatch_count_for_test();
        const bool ok_raw = md::gdn_ro_seqs_to_half_raw(
            d_qg.as(), d_ba.as(), d_cw.as(), segs,
            d_raw_got.as(), d_qkv_got.as(), d_al_got.as(), d_be_got.as(),
            d_dt.as(), d_a.as(), d_on.as(), d_gated_got.as(), d_xh_got.ptr,
            kDim, tc.vh, tc.kh, fx.total_rows, kEps, s);
        ck(g::stream_synchronize(s));
        const uint64_t h1 = md::gdn_ro_seqs_to_half_dispatch_count_for_test();
        if (!ok_raw || h1 != h0 + 1ULL) {
            std::printf("FAIL to_half_raw(%s): ok=%d cnt %llu->%llu\n",
                        tc.tag, int(ok_raw), (unsigned long long) h0, (unsigned long long) h1);
            ++bad;
            continue;
        }
        bad += check_exact_bytes(d_raw_got.read<uint8_t>(qkv_n * 4ULL), ref_raw, "to_half_raw.ro_raw_qkv");
        bad += check_exact_bytes(d_qkv_got.read<uint8_t>(qkv_n * 4ULL), ref_qkv, "to_half_raw.ro_qkv");
        bad += check_exact_bytes(d_al_got.read<uint8_t>(ab_n * 4ULL), ref_al, "to_half_raw.ro_alpha");
        bad += check_exact_bytes(d_be_got.read<uint8_t>(ab_n * 4ULL), ref_be, "to_half_raw.ro_beta");
        bad += check_f16_vs_f32_ref(d_xh_got.read<uint16_t>(out_n), ref_out, tc.tag, worst_raw_f16);
        ++raw_checks;

        // Public wrapper on real Apple10 + Metal4Mpp (uses GdnSerialXhScratch / DenseA10Scratch)
        if (real_a10 && real_m4 && !tc.rev) {
            p::metal_a10_serial_fuse_set_override(2);
            p::metal_gdn_ro_seqs_p8_set_override(1);
            const uint64_t w0 = md::gdn_ro_seqs_to_half_dispatch_count_for_test();
            void* xh_w = p::metal_gdn_a10_decode_ro_seqs_to_half(
                d_qg.as(), d_ba.as(), d_cw.as(), segs,
                d_raw_got.as(), d_qkv_got.as(), d_al_got.as(), d_be_got.as(),
                d_dt.as(), d_a.as(), d_on.as(), d_gated_got.as(),
                kDim, tc.vh, tc.kh, fx.total_rows, kEps, s, false);
            ck(g::stream_synchronize(s));
            const uint64_t w1 = md::gdn_ro_seqs_to_half_dispatch_count_for_test();
            if (!xh_w || w1 != w0 + 1ULL) {
                std::printf("FAIL to_half_wrap(%s): ptr=%p cnt %llu->%llu\n",
                            tc.tag, xh_w, (unsigned long long) w0, (unsigned long long) w1);
                ++bad;
            } else {
                std::vector<uint16_t> got_w(out_n);
                ck(g::memcpy_sync(got_w.data(), xh_w, out_n * sizeof(uint16_t), g::kDeviceToHost));
                bad += check_f16_vs_f32_ref(got_w, ref_out, tc.tag, worst_wrap_f16);
                ++wrap_checks;
            }
        }

        // Verify RO invariant on past & state
        const auto past_after = d_past.read<uint8_t>(fx.h_past_all.size() * 4ULL);
        const auto state_after = d_state.read<uint8_t>(fx.h_state_all.size() * 4ULL);
        if (std::memcmp(past_after.data(), fx.h_past_all.data(), past_after.size()) != 0 ||
            std::memcmp(state_after.data(), fx.h_state_all.data(), state_after.size()) != 0) {
            std::printf("FAIL to_half(%s): past or state mutated\n", tc.tag);
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS ro_seqs_to_half parity: raw(%d cases, R=32/64/256, 0-ULP stage1, <=1hULP max_abs=%g) "
                    "wrapper(%d cases, max_abs=%g) + guards + 0B-when-disabled\n",
                    raw_checks, worst_raw_f16, wrap_checks, worst_wrap_f16);
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    bad += test_policy_and_compile();
    bad += test_wrappers_parity(s);
    bad += test_fallbacks_and_icb(s);
    bad += test_ro_seqs_to_half_parity(s);

    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL PASS poly_gdn_ro_seqs_p8_parity\n");
        return 0;
    }
    std::printf("FAIL poly_gdn_ro_seqs_p8_parity: %d failure(s)\n", bad);
    return 1;
}
