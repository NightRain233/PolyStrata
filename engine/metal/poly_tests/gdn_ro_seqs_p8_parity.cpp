// metal/poly_tests/gdn_ro_seqs_p8_parity.cpp - Unit parity, policy/fail-closed gates,
// fallback guards, and Metal ICB Graph replay tests for opt-in Apple10 vectorized P=8 float4 strict
// (fast_math=false) multi-sequence read-only GDN state kernel (STRATA_METAL_GDN_RO_SEQS_P8).
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/gdn_a10.hpp"
#include "../src/poly/gr_a10_b32.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "gdn_lazy_commit.hpp"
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
        p::metal_gdn_lazy_commit_set_override(-1);
        p::metal_gdn_ro_seqs_p8_set_override(-1);
        p::metal_gdn_a10_set_override(-1);
        p::metal_a10_serial_fuse_set_override(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_mtl4_override_for_test(-1);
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
    //     Ultra + autotune=1 sets mask=3, min_rows=32 (GDN), qsa_min_rows=16 (QSA; rows=15 stays OFF with 0 B scratch);
    //     MTL4=0 rolls QSA min_rows back to 32; Ultra + autotune=0 and all non-Ultra tiers stay OFF with 0 B scratch.
    const char* sf_env_raw = std::getenv("STRATA_METAL_A10_SERIAL_FUSE");
    if (!sf_env_raw || !*sf_env_raw) {
        const md::MetalHwTopo a10_m5_16g = make_topo( 8, 16, 17, true);
        const md::MetalHwTopo a9_m3_24g  = make_topo(10, 24, 15, false);

        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_mtl4_override_for_test(1);
        const bool sf_hw_ok = (md::mm_backend() == md::MmBackend::Metal4Mpp) &&
                              g::metal::optimize() && !md::metal_force_m3_enabled();
        expect(md::a10_serial_fuse_flag_mask() == 3, "Ultra autotune=1 serial fuse flag_mask == 3");
        expect(md::a10_serial_fuse_flag_min_rows() == 32, "Ultra autotune=1 serial fuse flag_min_rows == 32");
        expect(md::a10_serial_fuse_flag_qsa_min_rows() == 16, "Ultra autotune=1 serial fuse flag_qsa_min_rows == 16");
        expect(!p::metal_a10_serial_fuse_qsa_for_rows(15), "Ultra autotune=1 qsa_for_rows(15) == false");
        expect(p::metal_a10_serial_fuse_qsa_for_rows(16) == sf_hw_ok, "Ultra autotune=1 qsa_for_rows(16) == hw_ok");
        expect(p::metal_a10_serial_fuse_qsa_for_rows(31) == sf_hw_ok, "Ultra autotune=1 qsa_for_rows(31) == hw_ok");
        expect(!p::metal_a10_serial_fuse_gdn_for_rows(31), "Ultra autotune=1 gdn_for_rows(31) == false");
        expect(p::metal_a10_serial_fuse_gdn_for_rows(32) == sf_hw_ok, "Ultra autotune=1 gdn_for_rows(32) == hw_ok");
        expect(!p::metal_a10_serial_fuse_gr_enabled(), "Ultra autotune=1 gr_enabled == false");
        expect(p::metal_a10_serial_wo_xh_buf(4096, 15, nullptr) == nullptr,
               "Ultra autotune=1 serial_wo_xh_buf(rows=15) must stay nullptr");
        expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
               "rows=15 rejection must allocate 0 serial_xh scratch bytes");
        if (sf_hw_ok && p::metal_dense_a10_enabled()) {
            expect(p::metal_a10_serial_wo_xh_buf(4096, 16, nullptr) != nullptr,
                   "Ultra autotune=1 serial_wo_xh_buf(rows=16) must return non-null");
            expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
                   "rows=16 must reuse dense_a10_scratch with 0 gdn_serial_xh_scratch bytes");
        }

        // STRATA_METAL_MTL4=0 rolls QSA min_rows back to 32 (byte-identical to baseline).
        md::set_metal_mtl4_override_for_test(0);
        expect(md::a10_serial_fuse_flag_qsa_min_rows() == 32,
               "Ultra autotune=1 MTL4=0 serial fuse flag_qsa_min_rows == 32");
        expect(!p::metal_a10_serial_fuse_qsa_for_rows(16), "Ultra MTL4=0 qsa_for_rows(16) == false");
        expect(!p::metal_a10_serial_fuse_qsa_for_rows(31), "Ultra MTL4=0 qsa_for_rows(31) == false");
        expect(p::metal_a10_serial_wo_xh_buf(4096, 31, nullptr) == nullptr,
               "Ultra MTL4=0 serial_wo_xh_buf(rows=31) must stay nullptr");
        expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
               "Ultra MTL4=0 rows=31 rejection must allocate 0 serial_xh scratch bytes");
        md::set_metal_mtl4_override_for_test(-1);

        md::set_metal_autotune_override_for_test(0);
        p::warm_gdn_a10_pipelines();
        expect(!p::metal_a10_serial_fuse_enabled(), "Ultra autotune=0 serial fuse must roll back to OFF");
        expect(md::a10_serial_fuse_flag_qsa_min_rows() == 0, "Ultra autotune=0 flag_qsa_min_rows == 0");
        expect(!p::metal_a10_serial_fuse_qsa_for_rows(16), "Ultra autotune=0 qsa_for_rows(16) == false");
        expect(!p::metal_a10_serial_fuse_gdn_for_rows(32), "Ultra autotune=0 gdn_for_rows(32) == false");
        expect(p::metal_a10_serial_wo_xh_buf(4096, 64, nullptr) == nullptr,
               "Ultra autotune=0 serial_wo_xh_buf(rows=64) must be nullptr");
        expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
               "Ultra autotune=0 warm must allocate 0 serial_xh scratch bytes");

        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {a10_pro_64g, a10_40c_64g, a10_m5_16g, a9_m4_16g, a9_m3_24g, a11_64c_256g}) {
            md::set_hw_topo_override_for_test(&t);
            p::warm_gdn_a10_pipelines();
            expect(!p::metal_a10_serial_fuse_enabled(), "non-Ultra tier must keep serial fuse OFF");
            expect(md::a10_serial_fuse_flag_qsa_min_rows() == 0, "non-Ultra tier flag_qsa_min_rows == 0");
            expect(!p::metal_a10_serial_fuse_qsa_for_rows(16), "non-Ultra tier qsa_for_rows(16) == false");
            expect(!p::metal_a10_serial_fuse_gdn_for_rows(32), "non-Ultra tier gdn_for_rows(32) == false");
            expect(p::metal_a10_serial_wo_xh_buf(4096, 64, nullptr) == nullptr,
                   "non-Ultra tier serial_wo_xh_buf(rows=64) must be nullptr");
            expect(md::gdn_serial_xh_scratch_allocated_bytes() == 0,
                   "non-Ultra tier warm must allocate 0 serial_xh scratch bytes");
        }
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }
    p::metal_gdn_a10_set_override(-1);

    // 6) Explicit strict (fast_math=false) pipeline compile checks.
    for (const char* kn : {"q4_gdn_state_reg_ro_128_seqs_p8_f4", "q4_gdn_state_reg_ro_128_seqs_p8_f4_lazy"}) {
        std::string err;
        auto* pso = g::metal::pipeline("poly_gdn_ro_seqs_p8", md::gdn_ro_seqs_p8_source().c_str(),
                                       kn, err, /*fast_math=*/false);
        if (!pso) {
            std::printf("FAIL compile poly_gdn_ro_seqs_p8::%s (fast_math=false): %s\n", kn, err.c_str());
            ++bad;
        } else if (g::metal::max_threads(pso) < 128u) {
            std::printf("FAIL max_threads poly_gdn_ro_seqs_p8::%s: %u < 128\n", kn, g::metal::max_threads(pso));
            ++bad;
        }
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

int test_gdn_lazy_commit_parity(g::Stream s) {
    PolicyStateGuard policy_guard;
    int bad = 0;

    auto make_segs = [](const BatchFixture& fx, float* past_base, float* state_base) {
        p::Q4GdnRoSeqs segs{};
        segs.n = fx.n_seqs;
        for (int si = 0; si < fx.n_seqs; ++si) {
            segs.first[si] = fx.first[size_t(si)];
            segs.rows[si] = fx.rows[size_t(si)];
            segs.past[si] = past_base + size_t(si) * fx.past_elems;
            segs.state[si] = state_base + size_t(si) * fx.state_elems;
        }
        return segs;
    };

    // 1) Split q4_gdn_commit_all_layers_seqs:
    //    - (do_state=false, do_conv=false): strict no-op on past and state.
    //    - (do_state=false, do_conv=true): conv-only matches full past bit-exact and does not mutate state.
    //    - (do_state=true,  do_conv=false): state-only (past=nullptr, raw_qkv=nullptr) matches full state bit-exact.
    constexpr int kVh = 32;
    constexpr int kKh = 16;
    {
        const int n_seqs = 16;
        const std::vector<int> step1_rows(size_t(n_seqs), 4);
        BatchFixture fx1(n_seqs, kVh, kKh, step1_rows, /*reverse_order=*/false, 12001u);
        const size_t qkv_n = size_t(fx1.total_rows) * size_t(fx1.conv_dim);
        const size_t ab_n = size_t(fx1.total_rows) * size_t(fx1.v_heads);
        const size_t out_n = size_t(fx1.total_rows) * size_t(fx1.d_inner);

        Buffer d_qg(fx1.h_qg), d_ba(fx1.h_ba), d_cw(fx1.h_cw), d_dt(fx1.h_dt), d_a(fx1.h_a), d_on(fx1.h_on);
        Buffer d_past_init(fx1.h_past_all), d_state_init(fx1.h_state_all);
        Buffer d_raw(qkv_n * 4ULL), d_qkv(qkv_n * 4ULL), d_al(ab_n * 4ULL), d_be(ab_n * 4ULL), d_out(out_n * 4ULL);

        const p::Q4GdnRoSeqs segs1 = make_segs(fx1, d_past_init.as(), d_state_init.as());
        p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs1,
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_on.as(), d_out.as(), nullptr,
                                       kDim, kVh, kKh, fx1.total_rows, kEps, s, false);
        ck(g::stream_synchronize(s));

        const std::vector<uint8_t> init_past_b = d_past_init.read<uint8_t>(fx1.h_past_all.size() * 4ULL);
        const std::vector<uint8_t> init_state_b = d_state_init.read<uint8_t>(fx1.h_state_all.size() * 4ULL);

        Buffer d_past_full(fx1.h_past_all), d_state_full(fx1.h_state_all);
        Buffer d_past_noop(fx1.h_past_all), d_state_noop(fx1.h_state_all);
        Buffer d_past_split(fx1.h_past_all), d_state_split(fx1.h_state_all);

        std::vector<p::Q4GdnRoCommitItem> items_full, items_noop, items_conv, items_state;
        items_full.reserve(size_t(n_seqs));
        items_noop.reserve(size_t(n_seqs));
        items_conv.reserve(size_t(n_seqs));
        items_state.reserve(size_t(n_seqs));
        static constexpr int kKeepPat[5] = {0, 1, 2, 3, 4};
        for (int si = 0; si < n_seqs; ++si) {
            const size_t off = size_t(fx1.first[size_t(si)]);
            const int keep = kKeepPat[si % 5];
            const float* raw_p = d_raw.as() + off * size_t(fx1.conv_dim);
            const float* qkv_p = d_qkv.as() + off * size_t(fx1.conv_dim);
            const float* al_p = d_al.as() + off * size_t(fx1.v_heads);
            const float* be_p = d_be.as() + off * size_t(fx1.v_heads);
            items_full.push_back({d_past_full.as() + size_t(si) * fx1.past_elems,
                                  d_state_full.as() + size_t(si) * fx1.state_elems,
                                  raw_p, qkv_p, al_p, be_p, keep, 0});
            items_noop.push_back({d_past_noop.as() + size_t(si) * fx1.past_elems,
                                  d_state_noop.as() + size_t(si) * fx1.state_elems,
                                  raw_p, qkv_p, al_p, be_p, keep, 0});
            items_conv.push_back({d_past_split.as() + size_t(si) * fx1.past_elems,
                                  d_state_split.as() + size_t(si) * fx1.state_elems,
                                  raw_p, qkv_p, al_p, be_p, keep, 0});
            items_state.push_back({nullptr,
                                   d_state_split.as() + size_t(si) * fx1.state_elems,
                                   nullptr, qkv_p, al_p, be_p, keep, 0});
        }

        // (false, false) -> no-op
        p::q4_gdn_commit_all_layers_seqs(items_noop.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/false, /*do_conv=*/false);
        // (true, true) -> full reference
        p::q4_gdn_commit_all_layers_seqs(items_full.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/true, /*do_conv=*/true);
        // (false, true) -> conv-only
        p::q4_gdn_commit_all_layers_seqs(items_conv.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/false, /*do_conv=*/true);
        ck(g::stream_synchronize(s));

        const auto full_past_b = d_past_full.read<uint8_t>(fx1.h_past_all.size() * 4ULL);
        const auto full_state_b = d_state_full.read<uint8_t>(fx1.h_state_all.size() * 4ULL);
        bad += check_exact_bytes(d_past_noop.read<uint8_t>(fx1.h_past_all.size() * 4ULL), init_past_b,
                                 "split_commit.noop_past");
        bad += check_exact_bytes(d_state_noop.read<uint8_t>(fx1.h_state_all.size() * 4ULL), init_state_b,
                                 "split_commit.noop_state");
        bad += check_exact_bytes(d_past_split.read<uint8_t>(fx1.h_past_all.size() * 4ULL), full_past_b,
                                 "split_commit.conv_only_past");
        bad += check_exact_bytes(d_state_split.read<uint8_t>(fx1.h_state_all.size() * 4ULL), init_state_b,
                                 "split_commit.conv_only_state_unchanged");

        // (true, false) -> state-only flush
        p::q4_gdn_commit_all_layers_seqs(items_state.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/true, /*do_conv=*/false);
        ck(g::stream_synchronize(s));
        bad += check_exact_bytes(d_past_split.read<uint8_t>(fx1.h_past_all.size() * 4ULL), full_past_b,
                                 "split_commit.state_only_past_preserved");
        bad += check_exact_bytes(d_state_split.read<uint8_t>(fx1.h_state_all.size() * 4ULL), full_state_b,
                                 "split_commit.state_only_state");

        // 2) Direct gdn_ro_seqs_p8_lazy_dispatch vs eager commit + gdn_ro_seqs_p8_dispatch
        //    (n_seqs=16, mixed prev_keep in {0,1,2,3,4}, uneven cur_rows in {1..4}, 0xFF output poison).
        std::vector<int> cur_rows_16(size_t(n_seqs), 0);
        for (int si = 0; si < n_seqs; ++si) cur_rows_16[size_t(si)] = 1 + (si % 4);
        BatchFixture fx2(n_seqs, kVh, kKh, cur_rows_16, /*reverse_order=*/false, 12002u);
        const size_t qkv2_n = size_t(fx2.total_rows) * size_t(fx2.conv_dim);
        const size_t ab2_n = size_t(fx2.total_rows) * size_t(fx2.v_heads);
        const size_t out2_n = size_t(fx2.total_rows) * size_t(fx2.d_inner);

        Buffer d_qg2(fx2.h_qg), d_ba2(fx2.h_ba), d_cw2(fx2.h_cw), d_dt2(fx2.h_dt), d_a2(fx2.h_a), d_on2(fx2.h_on);
        Buffer d_raw2(qkv2_n * 4ULL), d_qkv2(qkv2_n * 4ULL + 16ULL), d_al2(ab2_n * 4ULL), d_be2(ab2_n * 4ULL);
        Buffer d_tmp_out2(out2_n * 4ULL);
        const p::Q4GdnRoSeqs segs2_prep = make_segs(fx2, d_past_full.as(), d_state_full.as());
        p::q4_gdn_decode_fused_ro_seqs(d_qg2.as(), d_ba2.as(), d_cw2.as(), segs2_prep,
                                       d_raw2.as(), d_qkv2.as(), d_al2.as(), d_be2.as(),
                                       d_dt2.as(), d_a2.as(), d_on2.as(), d_tmp_out2.as(), nullptr,
                                       kDim, kVh, kKh, fx2.total_rows, kEps, s, false);
        ck(g::stream_synchronize(s));

        Buffer d_state_ref(fx1.h_state_all), d_state_got(fx1.h_state_all);
        Buffer d_out_ref(out2_n * 4ULL), d_out_got(out2_n * 4ULL);
        ck(g::memset_device(d_out_ref.ptr, 0xFF, out2_n * 4ULL));
        ck(g::memset_device(d_out_got.ptr, 0xFF, out2_n * 4ULL));

        // Eager state-only commit on d_state_ref + direct gdn_ro_seqs_p8_dispatch
        std::vector<p::Q4GdnRoCommitItem> ref_commit;
        ref_commit.reserve(size_t(n_seqs));
        p::Q4GdnLazyPrev lp{};
        lp.qkv = d_qkv.as();
        lp.alpha = d_al.as();
        lp.beta = d_be.as();
        lp.any_prev = true;
        float* states_got_ptrs[p::Q4GdnRoSeqs::kMaxSeqs]{};
        const void* dev_states_ref[p::Q4GdnRoSeqs::kMaxSeqs]{};
        int first2[p::Q4GdnRoSeqs::kMaxSeqs]{};
        int rows2[p::Q4GdnRoSeqs::kMaxSeqs]{};
        for (int si = 0; si < n_seqs; ++si) {
            const size_t off1 = size_t(fx1.first[size_t(si)]);
            const int keep = kKeepPat[si % 5];
            lp.first[si] = int32_t(off1);
            lp.keep[si] = int32_t(keep);
            first2[si] = fx2.first[size_t(si)];
            rows2[si] = fx2.rows[size_t(si)];
            states_got_ptrs[si] = d_state_got.as() + size_t(si) * fx1.state_elems;
            float* ref_sp = d_state_ref.as() + size_t(si) * fx1.state_elems;
            void* ds_ref = nullptr;
            ck(g::host_device_pointer_raw(&ds_ref, ref_sp));
            dev_states_ref[si] = ds_ref;
            ref_commit.push_back({nullptr, ref_sp, nullptr,
                                  d_qkv.as() + off1 * size_t(fx1.conv_dim),
                                  d_al.as() + off1 * size_t(fx1.v_heads),
                                  d_be.as() + off1 * size_t(fx1.v_heads),
                                  keep, 0});
        }
        p::q4_gdn_commit_all_layers_seqs(ref_commit.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/true, /*do_conv=*/false);
        {
            const void* r2[4 + p::Q4GdnRoSeqs::kMaxSeqs]{};
            g::metal::Access m2[4 + p::Q4GdnRoSeqs::kMaxSeqs]{};
            size_t s2[4 + p::Q4GdnRoSeqs::kMaxSeqs]{};
            size_t nr = 0;
            const size_t st_b = fx1.state_elems * 4ULL;
            r2[nr] = d_qkv2.as();    m2[nr] = g::metal::Access::R; s2[nr++] = qkv2_n * 4ULL;
            r2[nr] = d_al2.as();     m2[nr] = g::metal::Access::R; s2[nr++] = ab2_n * 4ULL;
            r2[nr] = d_be2.as();     m2[nr] = g::metal::Access::R; s2[nr++] = ab2_n * 4ULL;
            r2[nr] = d_out_ref.as(); m2[nr] = g::metal::Access::W; s2[nr++] = out2_n * 4ULL;
            for (int si = 0; si < n_seqs; ++si) {
                r2[nr] = d_state_ref.as() + size_t(si) * fx1.state_elems;
                m2[nr] = g::metal::Access::R;
                s2[nr++] = st_b;
            }
            if (!md::gdn_ro_seqs_p8_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), dev_states_ref,
                                             first2, rows2, d_out_ref.as(),
                                             kDim, kVh, kKh, n_seqs, s, {r2, nr, true, nullptr, m2, s2})) {
                std::printf("FAIL lazy_p8_direct: reference gdn_ro_seqs_p8_dispatch returned false\n");
                ++bad;
            }
        }
        if (!md::gdn_ro_seqs_p8_lazy_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), lp,
                                              states_got_ptrs, first2, rows2, d_out_got.as(),
                                              kDim, kVh, kKh, n_seqs, fx2.total_rows, s)) {
            std::printf("FAIL lazy_p8_direct: gdn_ro_seqs_p8_lazy_dispatch returned false\n");
            ++bad;
        }
        ck(g::stream_synchronize(s));

        float worst_st = 0.0f;
        float worst_out = 0.0f;
        const auto got_st_all = d_state_got.read(fx1.h_state_all.size());
        const auto ref_st_all = d_state_ref.read(fx1.h_state_all.size());
        bad += check_f32_max_abs(got_st_all, ref_st_all, kMaxAbsTol, "lazy_p8_direct.state", worst_st);
        bad += check_f32_max_abs(d_out_got.read(out2_n), d_out_ref.read(out2_n), kMaxAbsTol,
                                 "lazy_p8_direct.out", worst_out);
        for (int si = 0; si < n_seqs; ++si) {
            if (lp.keep[si] != 0) continue;
            const size_t off_b = size_t(si) * fx1.state_elems * 4ULL;
            const size_t sz_b = fx1.state_elems * 4ULL;
            if (std::memcmp(reinterpret_cast<const uint8_t*>(got_st_all.data()) + off_b,
                            init_state_b.data() + off_b, sz_b) != 0) {
                std::printf("FAIL lazy_p8_direct: prev_keep==0 seq %d state mutated\n", si);
                ++bad;
            }
        }

        // 4) Negative validation guards on gdn_ro_seqs_p8_lazy_dispatch (0 GPU dispatches on rejection).
        const uint64_t dc0 = md::gdn_ro_seqs_p8_dispatch_count_for_test();
        {
            // Duplicate / aliased state pointer when prev_keep > 0
            float* dup_states[p::Q4GdnRoSeqs::kMaxSeqs]{};
            for (int si = 0; si < n_seqs; ++si) dup_states[si] = states_got_ptrs[si];
            dup_states[2] = dup_states[1];  // both have prev_keep > 0
            if (md::gdn_ro_seqs_p8_lazy_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), lp,
                                                 dup_states, first2, rows2, d_out_got.as(),
                                                 kDim, kVh, kKh, n_seqs, fx2.total_rows, s)) {
                std::printf("FAIL lazy_p8_guard: duplicate state pointer was not rejected\n");
                ++bad;
            }
            // Alias prev.qkv == ro_qkv
            p::Q4GdnLazyPrev bad_alias_qkv = lp;
            bad_alias_qkv.qkv = d_qkv2.as();
            if (md::gdn_ro_seqs_p8_lazy_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), bad_alias_qkv,
                                                 states_got_ptrs, first2, rows2, d_out_got.as(),
                                                 kDim, kVh, kKh, n_seqs, fx2.total_rows, s)) {
                std::printf("FAIL lazy_p8_guard: prev.qkv == ro_qkv alias was not rejected\n");
                ++bad;
            }
            // Alias prev.alpha == ro_alpha
            p::Q4GdnLazyPrev bad_alias_al = lp;
            bad_alias_al.alpha = d_al2.as();
            if (md::gdn_ro_seqs_p8_lazy_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), bad_alias_al,
                                                 states_got_ptrs, first2, rows2, d_out_got.as(),
                                                 kDim, kVh, kKh, n_seqs, fx2.total_rows, s)) {
                std::printf("FAIL lazy_p8_guard: prev.alpha == ro_alpha alias was not rejected\n");
                ++bad;
            }
            // Negative prev_keep
            p::Q4GdnLazyPrev bad_neg_keep = lp;
            bad_neg_keep.keep[3] = -1;
            if (md::gdn_ro_seqs_p8_lazy_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), bad_neg_keep,
                                                 states_got_ptrs, first2, rows2, d_out_got.as(),
                                                 kDim, kVh, kKh, n_seqs, fx2.total_rows, s)) {
                std::printf("FAIL lazy_p8_guard: negative prev_keep was not rejected\n");
                ++bad;
            }
            // Negative prev_first
            p::Q4GdnLazyPrev bad_neg_first = lp;
            bad_neg_first.first[1] = -2;
            if (md::gdn_ro_seqs_p8_lazy_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), bad_neg_first,
                                                 states_got_ptrs, first2, rows2, d_out_got.as(),
                                                 kDim, kVh, kKh, n_seqs, fx2.total_rows, s)) {
                std::printf("FAIL lazy_p8_guard: negative prev_first was not rejected\n");
                ++bad;
            }
            // Null prev.qkv when any_keep > 0
            p::Q4GdnLazyPrev bad_null_prev = lp;
            bad_null_prev.qkv = nullptr;
            if (md::gdn_ro_seqs_p8_lazy_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), bad_null_prev,
                                                 states_got_ptrs, first2, rows2, d_out_got.as(),
                                                 kDim, kVh, kKh, n_seqs, fx2.total_rows, s)) {
                std::printf("FAIL lazy_p8_guard: null prev.qkv was not rejected\n");
                ++bad;
            }
            // Misaligned +4B prev.qkv
            p::Q4GdnLazyPrev bad_align_prev = lp;
            bad_align_prev.qkv = d_qkv2.as() + 1;
            if (md::gdn_ro_seqs_p8_lazy_dispatch(d_qkv2.as(), d_al2.as(), d_be2.as(), bad_align_prev,
                                                 states_got_ptrs, first2, rows2, d_out_got.as(),
                                                 kDim, kVh, kKh, n_seqs, fx2.total_rows, s)) {
                std::printf("FAIL lazy_p8_guard: misaligned prev.qkv was not rejected\n");
                ++bad;
            }
        }
        if (md::gdn_ro_seqs_p8_dispatch_count_for_test() != dc0) {
            std::printf("FAIL lazy_p8_guard: rejected calls incremented dispatch counter\n");
            ++bad;
        }
        if (bad == 0) {
            std::printf("PASS lazy split-commit + p8_f4_lazy direct + guards: "
                        "state max_abs=%g out max_abs=%g\n", worst_st, worst_out);
        }
    }

    // 3) High-level end-to-end wide-batch (R > 64) parity:
    //    q4_gdn_decode_fused_ro_seqs(..., &lp), gdn_ro_seqs_to_half_raw(..., &lp),
    //    and public metal_gdn_a10_decode_ro_seqs_to_half(..., &lp) vs eager commit + non-lazy paths.
    {
        const int n_seqs = 20;
        const std::vector<int> step1_rows(size_t(n_seqs), 4);
        std::vector<int> step2_rows(size_t(n_seqs), 0);
        static constexpr int kCurPat[5] = {1, 2, 3, 4, 8};  // 4 * 18 = 72 rows (> 64 wide-batch regime)
        static constexpr int kKeepPat[5] = {0, 1, 2, 3, 4};
        for (int si = 0; si < n_seqs; ++si) step2_rows[size_t(si)] = kCurPat[si % 5];

        BatchFixture fx1(n_seqs, kVh, kKh, step1_rows, /*reverse_order=*/false, 12101u);
        BatchFixture fx2(n_seqs, kVh, kKh, step2_rows, /*reverse_order=*/false, 12102u);
        const size_t qkv1_n = size_t(fx1.total_rows) * size_t(fx1.conv_dim);
        const size_t ab1_n = size_t(fx1.total_rows) * size_t(fx1.v_heads);
        const size_t out1_n = size_t(fx1.total_rows) * size_t(fx1.d_inner);
        const size_t qkv2_n = size_t(fx2.total_rows) * size_t(fx2.conv_dim);
        const size_t ab2_n = size_t(fx2.total_rows) * size_t(fx2.v_heads);
        const size_t out2_n = size_t(fx2.total_rows) * size_t(fx2.d_inner);
        const size_t xq2_b = q8_1_bytes(fx2.d_inner, fx2.total_rows);

        Buffer d_qg1(fx1.h_qg), d_ba1(fx1.h_ba), d_cw1(fx1.h_cw), d_dt1(fx1.h_dt), d_a1(fx1.h_a), d_on1(fx1.h_on);
        Buffer d_qg2(fx2.h_qg), d_ba2(fx2.h_ba), d_cw2(fx2.h_cw), d_dt2(fx2.h_dt), d_a2(fx2.h_a), d_on2(fx2.h_on);

        Buffer d_past_ref(fx1.h_past_all), d_state_ref(fx1.h_state_all);
        Buffer d_past_lazy(fx1.h_past_all);
        Buffer d_state_lazy_fused(fx1.h_state_all);
        Buffer d_state_lazy_raw(fx1.h_state_all);
        Buffer d_state_lazy_wrap(fx1.h_state_all);
        const auto init_state_b = d_state_ref.read<uint8_t>(fx1.h_state_all.size() * 4ULL);

        Buffer d_raw1(qkv1_n * 4ULL), d_qkv1(qkv1_n * 4ULL), d_al1(ab1_n * 4ULL), d_be1(ab1_n * 4ULL),
               d_out1(out1_n * 4ULL);

        // Step 1 RO verify produces slot-0 stash (d_raw1, d_qkv1, d_al1, d_be1).
        const p::Q4GdnRoSeqs segs1 = make_segs(fx1, d_past_ref.as(), d_state_ref.as());
        p::q4_gdn_decode_fused_ro_seqs(d_qg1.as(), d_ba1.as(), d_cw1.as(), segs1,
                                       d_raw1.as(), d_qkv1.as(), d_al1.as(), d_be1.as(),
                                       d_dt1.as(), d_a1.as(), d_on1.as(), d_out1.as(), nullptr,
                                       kDim, kVh, kKh, fx1.total_rows, kEps, s, false);

        // Eager full commit for ref; conv-only commit for lazy paths.
        std::vector<p::Q4GdnRoCommitItem> full_items, conv_items;
        full_items.reserve(size_t(n_seqs));
        conv_items.reserve(size_t(n_seqs));
        p::Q4GdnLazyPrev lp{};
        lp.qkv = d_qkv1.as();
        lp.alpha = d_al1.as();
        lp.beta = d_be1.as();
        lp.any_prev = true;
        for (int si = 0; si < n_seqs; ++si) {
            const size_t off1 = size_t(fx1.first[size_t(si)]);
            const int keep = kKeepPat[si % 5];
            lp.first[si] = int32_t(off1);
            lp.keep[si] = int32_t(keep);
            const float* raw_p = d_raw1.as() + off1 * size_t(fx1.conv_dim);
            const float* qkv_p = d_qkv1.as() + off1 * size_t(fx1.conv_dim);
            const float* al_p = d_al1.as() + off1 * size_t(fx1.v_heads);
            const float* be_p = d_be1.as() + off1 * size_t(fx1.v_heads);
            full_items.push_back({d_past_ref.as() + size_t(si) * fx1.past_elems,
                                  d_state_ref.as() + size_t(si) * fx1.state_elems,
                                  raw_p, qkv_p, al_p, be_p, keep, 0});
            conv_items.push_back({d_past_lazy.as() + size_t(si) * fx1.past_elems,
                                  d_state_lazy_fused.as() + size_t(si) * fx1.state_elems,
                                  raw_p, qkv_p, al_p, be_p, keep, 0});
        }
        p::q4_gdn_commit_all_layers_seqs(full_items.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/true, /*do_conv=*/true);
        p::q4_gdn_commit_all_layers_seqs(conv_items.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/false, /*do_conv=*/true);
        ck(g::stream_synchronize(s));
        const auto ref_state_f = d_state_ref.read(fx1.h_state_all.size());

        // Step 2 Reference: non-lazy q4_gdn_decode_fused_ro_seqs (p8 enabled) into slot-1 stash.
        Buffer d_raw_ref(qkv2_n * 4ULL), d_qkv_ref(qkv2_n * 4ULL), d_al_ref(ab2_n * 4ULL), d_be_ref(ab2_n * 4ULL);
        Buffer d_out_ref(out2_n * 4ULL), d_xq_ref(xq2_b);
        ck(g::memset_device(d_out_ref.ptr, 0xFF, out2_n * 4ULL));
        ck(g::memset_device(d_xq_ref.ptr, 0xA5, xq2_b));
        {
            FakeApple10Guard a10_guard;
            p::metal_gdn_ro_seqs_p8_set_override(1);
            const p::Q4GdnRoSeqs segs2_ref = make_segs(fx2, d_past_ref.as(), d_state_ref.as());
            p::q4_gdn_decode_fused_ro_seqs(d_qg2.as(), d_ba2.as(), d_cw2.as(), segs2_ref,
                                           d_raw_ref.as(), d_qkv_ref.as(), d_al_ref.as(), d_be_ref.as(),
                                           d_dt2.as(), d_a2.as(), d_on2.as(), d_out_ref.as(), d_xq_ref.ptr,
                                           kDim, kVh, kKh, fx2.total_rows, kEps, s, false, nullptr);
            ck(g::stream_synchronize(s));
        }
        const auto ref_out_f = d_out_ref.read(out2_n);
        const auto ref_xq_b = d_xq_ref.read<uint8_t>(xq2_b);
        const auto ref_raw_b = d_raw_ref.read<uint8_t>(qkv2_n * 4ULL);
        const auto ref_qkv_b = d_qkv_ref.read<uint8_t>(qkv2_n * 4ULL);
        const auto ref_al_b = d_al_ref.read<uint8_t>(ab2_n * 4ULL);
        const auto ref_be_b = d_be_ref.read<uint8_t>(ab2_n * 4ULL);

        auto check_zero_keep_unchanged = [&](const std::vector<float>& st_f, const char* tag) {
            for (int si = 0; si < n_seqs; ++si) {
                if (lp.keep[si] != 0) continue;
                const size_t off_b = size_t(si) * fx1.state_elems * 4ULL;
                const size_t sz_b = fx1.state_elems * 4ULL;
                if (std::memcmp(reinterpret_cast<const uint8_t*>(st_f.data()) + off_b,
                                init_state_b.data() + off_b, sz_b) != 0) {
                    std::printf("FAIL %s: prev_keep==0 seq %d state mutated\n", tag, si);
                    ++bad;
                }
            }
        };

        float worst_fused_st = 0.0f, worst_fused_out = 0.0f;
        float worst_raw_st = 0.0f, worst_raw_f16 = 0.0f;
        float worst_wrap_st = 0.0f, worst_wrap_f16 = 0.0f;

        // 3a) High-level q4_gdn_decode_fused_ro_seqs(..., &lp)
        {
            Buffer d_raw_g(qkv2_n * 4ULL), d_qkv_g(qkv2_n * 4ULL), d_al_g(ab2_n * 4ULL), d_be_g(ab2_n * 4ULL);
            Buffer d_out_g(out2_n * 4ULL), d_xq_g(xq2_b);
            ck(g::memset_device(d_out_g.ptr, 0xFF, out2_n * 4ULL));
            ck(g::memset_device(d_xq_g.ptr, 0xA5, xq2_b));
            const p::Q4GdnRoSeqs segs2_lazy = make_segs(fx2, d_past_lazy.as(), d_state_lazy_fused.as());
            p::q4_gdn_decode_fused_ro_seqs(d_qg2.as(), d_ba2.as(), d_cw2.as(), segs2_lazy,
                                           d_raw_g.as(), d_qkv_g.as(), d_al_g.as(), d_be_g.as(),
                                           d_dt2.as(), d_a2.as(), d_on2.as(), d_out_g.as(), d_xq_g.ptr,
                                           kDim, kVh, kKh, fx2.total_rows, kEps, s, false, &lp);
            ck(g::stream_synchronize(s));
            const auto st_g = d_state_lazy_fused.read(fx1.h_state_all.size());
            bad += check_f32_max_abs(st_g, ref_state_f, kMaxAbsTol, "lazy_fused.state", worst_fused_st);
            check_zero_keep_unchanged(st_g, "lazy_fused");
            bad += check_f32_max_abs(d_out_g.read(out2_n), ref_out_f, kMaxAbsTol, "lazy_fused.out", worst_fused_out);
            bad += check_q8_1_parity(d_xq_g.read<uint8_t>(xq2_b), ref_xq_b, "lazy_fused.xq");
            bad += check_exact_bytes(d_raw_g.read<uint8_t>(qkv2_n * 4ULL), ref_raw_b, "lazy_fused.ro_raw_qkv");
            bad += check_exact_bytes(d_qkv_g.read<uint8_t>(qkv2_n * 4ULL), ref_qkv_b, "lazy_fused.ro_qkv");
            bad += check_exact_bytes(d_al_g.read<uint8_t>(ab2_n * 4ULL), ref_al_b, "lazy_fused.ro_alpha");
            bad += check_exact_bytes(d_be_g.read<uint8_t>(ab2_n * 4ULL), ref_be_b, "lazy_fused.ro_beta");
        }

        // 3b) Direct gdn_ro_seqs_to_half_raw(..., &lp)
        {
            Buffer d_raw_g(qkv2_n * 4ULL), d_qkv_g(qkv2_n * 4ULL), d_al_g(ab2_n * 4ULL), d_be_g(ab2_n * 4ULL);
            Buffer d_gated_g(out2_n * 4ULL), d_xh_g(out2_n * 2ULL);
            ck(g::memset_device(d_gated_g.ptr, 0xFF, out2_n * 4ULL));
            ck(g::memset_device(d_xh_g.ptr, 0xFF, out2_n * 2ULL));
            const p::Q4GdnRoSeqs segs2_lazy = make_segs(fx2, d_past_lazy.as(), d_state_lazy_raw.as());
            if (!md::gdn_ro_seqs_to_half_raw(d_qg2.as(), d_ba2.as(), d_cw2.as(), segs2_lazy,
                                             d_raw_g.as(), d_qkv_g.as(), d_al_g.as(), d_be_g.as(),
                                             d_dt2.as(), d_a2.as(), d_on2.as(), d_gated_g.as(), d_xh_g.ptr,
                                             kDim, kVh, kKh, fx2.total_rows, kEps, s, &lp)) {
                std::printf("FAIL lazy_to_half_raw: returned false\n");
                ++bad;
            }
            ck(g::stream_synchronize(s));
            const auto st_g = d_state_lazy_raw.read(fx1.h_state_all.size());
            bad += check_f32_max_abs(st_g, ref_state_f, kMaxAbsTol, "lazy_to_half_raw.state", worst_raw_st);
            check_zero_keep_unchanged(st_g, "lazy_to_half_raw");
            bad += check_f16_vs_f32_ref(d_xh_g.read<uint16_t>(out2_n), ref_out_f,
                                        "lazy_to_half_raw.out_xh", worst_raw_f16);
            bad += check_exact_bytes(d_raw_g.read<uint8_t>(qkv2_n * 4ULL), ref_raw_b, "lazy_to_half_raw.ro_raw_qkv");
            bad += check_exact_bytes(d_qkv_g.read<uint8_t>(qkv2_n * 4ULL), ref_qkv_b, "lazy_to_half_raw.ro_qkv");
            bad += check_exact_bytes(d_al_g.read<uint8_t>(ab2_n * 4ULL), ref_al_b, "lazy_to_half_raw.ro_alpha");
            bad += check_exact_bytes(d_be_g.read<uint8_t>(ab2_n * 4ULL), ref_be_b, "lazy_to_half_raw.ro_beta");
        }

        // 3c) Public wrapper metal_gdn_a10_decode_ro_seqs_to_half(..., &lp)
        {
            FakeApple10Guard a10_guard;
            md::set_metal_force_m3_override_for_test(0);
            md::set_mm_backend_for_test(static_cast<int>(md::MmBackend::Metal4Mpp));
            p::metal_a10_serial_fuse_set_override(2);
            p::metal_gdn_ro_seqs_p8_set_override(1);

            Buffer d_raw_g(qkv2_n * 4ULL), d_qkv_g(qkv2_n * 4ULL), d_al_g(ab2_n * 4ULL), d_be_g(ab2_n * 4ULL);
            Buffer d_gated_g(out2_n * 4ULL);
            ck(g::memset_device(d_gated_g.ptr, 0xFF, out2_n * 4ULL));
            const p::Q4GdnRoSeqs segs2_lazy = make_segs(fx2, d_past_lazy.as(), d_state_lazy_wrap.as());
            void* xh_w = p::metal_gdn_a10_decode_ro_seqs_to_half(
                d_qg2.as(), d_ba2.as(), d_cw2.as(), segs2_lazy,
                d_raw_g.as(), d_qkv_g.as(), d_al_g.as(), d_be_g.as(),
                d_dt2.as(), d_a2.as(), d_on2.as(), d_gated_g.as(),
                kDim, kVh, kKh, fx2.total_rows, kEps, s, false, &lp);
            ck(g::stream_synchronize(s));
            if (!xh_w) {
                std::printf("FAIL lazy_to_half_wrap: returned nullptr\n");
                ++bad;
            } else {
                std::vector<uint16_t> got_w(out2_n);
                ck(g::memcpy_sync(got_w.data(), xh_w, out2_n * sizeof(uint16_t), g::kDeviceToHost));
                const auto st_g = d_state_lazy_wrap.read(fx1.h_state_all.size());
                bad += check_f32_max_abs(st_g, ref_state_f, kMaxAbsTol, "lazy_to_half_wrap.state", worst_wrap_st);
                check_zero_keep_unchanged(st_g, "lazy_to_half_wrap");
                bad += check_f16_vs_f32_ref(got_w, ref_out_f, "lazy_to_half_wrap.out_xh", worst_wrap_f16);
                bad += check_exact_bytes(d_raw_g.read<uint8_t>(qkv2_n * 4ULL), ref_raw_b, "lazy_to_half_wrap.ro_raw_qkv");
                bad += check_exact_bytes(d_qkv_g.read<uint8_t>(qkv2_n * 4ULL), ref_qkv_b, "lazy_to_half_wrap.ro_qkv");
                bad += check_exact_bytes(d_al_g.read<uint8_t>(ab2_n * 4ULL), ref_al_b, "lazy_to_half_wrap.ro_alpha");
                bad += check_exact_bytes(d_be_g.read<uint8_t>(ab2_n * 4ULL), ref_be_b, "lazy_to_half_wrap.ro_beta");
            }
            p::metal_a10_serial_fuse_set_override(-1);
            md::set_mm_backend_for_test(-1);
        }

        if (bad == 0) {
            std::printf("PASS lazy wide-batch E2E (R=%d, n=%d): fused(st=%g out=%g) "
                        "to_half_raw(st=%g f16=%g) to_half_wrap(st=%g f16=%g)\n",
                        fx2.total_rows, n_seqs, worst_fused_st, worst_fused_out,
                        worst_raw_st, worst_raw_f16, worst_wrap_st, worst_wrap_f16);
        }
    }

    // 5) Full n_seqs = 64 (Q4GdnRoSeqs::kMaxSeqs, R = 256, 4 rows/seq) split-commit + p8_f4_lazy parity:
    //    exercises all 64 slots of GdnRoSeqsP8LazyArgs with mixed prev_keep in {0,1,2,3,4}.
    {
        const int n_seqs = p::Q4GdnRoSeqs::kMaxSeqs;  // 64
        const std::vector<int> rows64(size_t(n_seqs), 4);
        static constexpr int kKeepPat[5] = {0, 1, 2, 3, 4};

        BatchFixture fx1(n_seqs, kVh, kKh, rows64, /*reverse_order=*/false, 12201u);
        BatchFixture fx2(n_seqs, kVh, kKh, rows64, /*reverse_order=*/false, 12202u);
        const size_t qkv_n = size_t(fx1.total_rows) * size_t(fx1.conv_dim);
        const size_t ab_n = size_t(fx1.total_rows) * size_t(fx1.v_heads);
        const size_t out_n = size_t(fx1.total_rows) * size_t(fx1.d_inner);

        Buffer d_qg1(fx1.h_qg), d_ba1(fx1.h_ba), d_cw1(fx1.h_cw), d_dt1(fx1.h_dt), d_a1(fx1.h_a), d_on1(fx1.h_on);
        Buffer d_qg2(fx2.h_qg), d_ba2(fx2.h_ba), d_cw2(fx2.h_cw), d_dt2(fx2.h_dt), d_a2(fx2.h_a), d_on2(fx2.h_on);
        Buffer d_past_ref(fx1.h_past_all), d_state_ref(fx1.h_state_all);
        Buffer d_past_lazy(fx1.h_past_all), d_state_lazy(fx1.h_state_all);
        const auto init_state_b = d_state_ref.read<uint8_t>(fx1.h_state_all.size() * 4ULL);

        Buffer d_raw1(qkv_n * 4ULL), d_qkv1(qkv_n * 4ULL), d_al1(ab_n * 4ULL), d_be1(ab_n * 4ULL),
               d_out1(out_n * 4ULL);
        const p::Q4GdnRoSeqs segs1 = make_segs(fx1, d_past_ref.as(), d_state_ref.as());
        p::q4_gdn_decode_fused_ro_seqs(d_qg1.as(), d_ba1.as(), d_cw1.as(), segs1,
                                       d_raw1.as(), d_qkv1.as(), d_al1.as(), d_be1.as(),
                                       d_dt1.as(), d_a1.as(), d_on1.as(), d_out1.as(), nullptr,
                                       kDim, kVh, kKh, fx1.total_rows, kEps, s, false);

        std::vector<p::Q4GdnRoCommitItem> full_items, conv_items;
        full_items.reserve(size_t(n_seqs));
        conv_items.reserve(size_t(n_seqs));
        p::Q4GdnLazyPrev lp{};
        lp.qkv = d_qkv1.as();
        lp.alpha = d_al1.as();
        lp.beta = d_be1.as();
        lp.any_prev = true;
        for (int si = 0; si < n_seqs; ++si) {
            const size_t off1 = size_t(fx1.first[size_t(si)]);
            const int keep = kKeepPat[si % 5];
            lp.first[si] = int32_t(off1);
            lp.keep[si] = int32_t(keep);
            const float* raw_p = d_raw1.as() + off1 * size_t(fx1.conv_dim);
            const float* qkv_p = d_qkv1.as() + off1 * size_t(fx1.conv_dim);
            const float* al_p = d_al1.as() + off1 * size_t(fx1.v_heads);
            const float* be_p = d_be1.as() + off1 * size_t(fx1.v_heads);
            full_items.push_back({d_past_ref.as() + size_t(si) * fx1.past_elems,
                                  d_state_ref.as() + size_t(si) * fx1.state_elems,
                                  raw_p, qkv_p, al_p, be_p, keep, 0});
            conv_items.push_back({d_past_lazy.as() + size_t(si) * fx1.past_elems,
                                  d_state_lazy.as() + size_t(si) * fx1.state_elems,
                                  raw_p, qkv_p, al_p, be_p, keep, 0});
        }
        p::q4_gdn_commit_all_layers_seqs(full_items.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/true, /*do_conv=*/true);
        p::q4_gdn_commit_all_layers_seqs(conv_items.data(), n_seqs, kDim, kVh, kKh, s,
                                         /*state_bf16=*/false, /*do_state=*/false, /*do_conv=*/true);

        Buffer d_raw2_ref(qkv_n * 4ULL), d_qkv2_ref(qkv_n * 4ULL), d_al2_ref(ab_n * 4ULL), d_be2_ref(ab_n * 4ULL);
        Buffer d_raw2_got(qkv_n * 4ULL), d_qkv2_got(qkv_n * 4ULL), d_al2_got(ab_n * 4ULL), d_be2_got(ab_n * 4ULL);
        Buffer d_out2_ref(out_n * 4ULL), d_out2_got(out_n * 4ULL);
        ck(g::memset_device(d_out2_ref.ptr, 0xFF, out_n * 4ULL));
        ck(g::memset_device(d_out2_got.ptr, 0xFF, out_n * 4ULL));
        {
            FakeApple10Guard a10_guard;
            p::metal_gdn_ro_seqs_p8_set_override(1);
            const p::Q4GdnRoSeqs segs2_ref = make_segs(fx2, d_past_ref.as(), d_state_ref.as());
            p::q4_gdn_decode_fused_ro_seqs(d_qg2.as(), d_ba2.as(), d_cw2.as(), segs2_ref,
                                           d_raw2_ref.as(), d_qkv2_ref.as(), d_al2_ref.as(), d_be2_ref.as(),
                                           d_dt2.as(), d_a2.as(), d_on2.as(), d_out2_ref.as(), nullptr,
                                           kDim, kVh, kKh, fx2.total_rows, kEps, s, false, nullptr);
            const p::Q4GdnRoSeqs segs2_lazy = make_segs(fx2, d_past_lazy.as(), d_state_lazy.as());
            p::q4_gdn_decode_fused_ro_seqs(d_qg2.as(), d_ba2.as(), d_cw2.as(), segs2_lazy,
                                           d_raw2_got.as(), d_qkv2_got.as(), d_al2_got.as(), d_be2_got.as(),
                                           d_dt2.as(), d_a2.as(), d_on2.as(), d_out2_got.as(), nullptr,
                                           kDim, kVh, kKh, fx2.total_rows, kEps, s, false, &lp);
            ck(g::stream_synchronize(s));
        }

        float worst_64_st = 0.0f, worst_64_out = 0.0f;
        const auto st64_got = d_state_lazy.read(fx1.h_state_all.size());
        const auto st64_ref = d_state_ref.read(fx1.h_state_all.size());
        bad += check_exact_bytes(d_past_lazy.read<uint8_t>(fx1.h_past_all.size() * 4ULL),
                                 d_past_ref.read<uint8_t>(fx1.h_past_all.size() * 4ULL), "lazy_64x4.past");
        bad += check_f32_max_abs(st64_got, st64_ref, kMaxAbsTol, "lazy_64x4.state", worst_64_st);
        bad += check_f32_max_abs(d_out2_got.read(out_n), d_out2_ref.read(out_n), kMaxAbsTol,
                                 "lazy_64x4.out", worst_64_out);
        for (int si = 0; si < n_seqs; ++si) {
            if (lp.keep[si] != 0) continue;
            const size_t off_b = size_t(si) * fx1.state_elems * 4ULL;
            const size_t sz_b = fx1.state_elems * 4ULL;
            if (std::memcmp(reinterpret_cast<const uint8_t*>(st64_got.data()) + off_b,
                            init_state_b.data() + off_b, sz_b) != 0) {
                std::printf("FAIL lazy_64x4: prev_keep==0 seq %d state mutated\n", si);
                ++bad;
            }
        }
        if (bad == 0) {
            std::printf("PASS lazy full-64x4 (n=%d, R=%d): state max_abs=%g out max_abs=%g\n",
                        n_seqs, fx2.total_rows, worst_64_st, worst_64_out);
        }
    }

    // 6) Multi-step ping-pong rotation (slot0 -> slot1 -> slot0) driven by GdnLazyCommitState:
    //    covers partial sequence exit -> unconsumed state-only flush, new sequence join (prev_keep==0),
    //    slot alternation across 2 consecutive lazy steps, and final take_all_pending() flush.
    {
        constexpr int kPool = 20;
        constexpr int kStepSeqs = 16;
        const std::vector<int> step_rows(size_t(kStepSeqs), 4);
        const int conv_dim = (2 * kKh + kVh) * kDim;
        const size_t past_elems = size_t(conv_dim) * 3ULL;
        const size_t state_elems = size_t(kVh) * size_t(kDim) * size_t(kDim);

        std::mt19937 rng_pool(12300u);
        const auto h_past_pool = rand_vec(size_t(kPool) * past_elems, rng_pool, -1.2f, 1.2f);
        const auto h_state_pool = rand_vec(size_t(kPool) * state_elems, rng_pool, -0.5f, 0.5f);
        Buffer d_past_ref(h_past_pool), d_state_ref(h_state_pool);
        Buffer d_past_lazy(h_past_pool), d_state_lazy(h_state_pool);

        BatchFixture fx_s[3] = {
            BatchFixture(kStepSeqs, kVh, kKh, step_rows, false, 12301u),
            BatchFixture(kStepSeqs, kVh, kKh, step_rows, false, 12302u),
            BatchFixture(kStepSeqs, kVh, kKh, step_rows, false, 12303u),
        };
        const size_t qkv_n = size_t(fx_s[0].total_rows) * size_t(conv_dim);
        const size_t ab_n = size_t(fx_s[0].total_rows) * size_t(kVh);
        const size_t out_n = size_t(fx_s[0].total_rows) * size_t(fx_s[0].d_inner);

        // Ping-pong RO stash slots: shared raw_qkv (conv commits eagerly) + 2 slots of (qkv, alpha, beta).
        Buffer d_raw_ref(qkv_n * 4ULL), d_qkv_ref(qkv_n * 4ULL), d_al_ref(ab_n * 4ULL), d_be_ref(ab_n * 4ULL);
        Buffer d_raw_lazy(qkv_n * 4ULL);
        Buffer d_qkv_slot0(qkv_n * 4ULL), d_al_slot0(ab_n * 4ULL), d_be_slot0(ab_n * 4ULL);
        Buffer d_qkv_slot1(qkv_n * 4ULL), d_al_slot1(ab_n * 4ULL), d_be_slot1(ab_n * 4ULL);
        Buffer d_out_ref(out_n * 4ULL), d_out_lazy(out_n * 4ULL);

        float* slot_qkv[2] = {d_qkv_slot0.as(), d_qkv_slot1.as()};
        float* slot_al[2] = {d_al_slot0.as(), d_al_slot1.as()};
        float* slot_be[2] = {d_be_slot0.as(), d_be_slot1.as()};

        // Step 0: seqs 0..15; Step 1: seqs 4..19 (0..3 exit, 16..19 join); Step 2: seqs 0..15 (16..19 exit, 0..3 rejoin).
        int step_seqs[3][kStepSeqs]{};
        int step_kept[3][kStepSeqs]{};
        static constexpr int kKeepPats[3][5] = {
            {0, 1, 2, 3, 4},  // seq 0 keep=0, seqs 1..3 keep>0 -> exactly 3 unconsumed on step 1
            {2, 0, 3, 1, 4},  // seqs 16..19 have >=3 keep>0 -> unconsumed non-empty on step 2
            {1, 3, 0, 4, 2},
        };
        for (int i = 0; i < kStepSeqs; ++i) {
            step_seqs[0][i] = i;
            step_seqs[1][i] = 4 + i;
            step_seqs[2][i] = i;
            for (int st = 0; st < 3; ++st) step_kept[st][i] = kKeepPats[st][i % 5];
        }

        p::GdnLazyCommitState lstate;
        float worst_pp_out = 0.0f;
        float worst_pp_st = 0.0f;
        {
            FakeApple10Guard a10_guard;
            p::metal_gdn_ro_seqs_p8_set_override(1);

            for (int st = 0; st < 3; ++st) {
                const BatchFixture& fx = fx_s[st];
                Buffer d_qg(fx.h_qg), d_ba(fx.h_ba), d_cw(fx.h_cw), d_dt(fx.h_dt), d_a(fx.h_a), d_on(fx.h_on);

                p::Q4GdnRoSeqs segs_ref{};
                p::Q4GdnRoSeqs segs_lazy{};
                segs_ref.n = kStepSeqs;
                segs_lazy.n = kStepSeqs;
                float* step_bases[kStepSeqs]{};
                for (int i = 0; i < kStepSeqs; ++i) {
                    const int sid = step_seqs[st][i];
                    segs_ref.first[i] = fx.first[size_t(i)];
                    segs_ref.rows[i] = fx.rows[size_t(i)];
                    segs_ref.past[i] = d_past_ref.as() + size_t(sid) * past_elems;
                    segs_ref.state[i] = d_state_ref.as() + size_t(sid) * state_elems;

                    segs_lazy.first[i] = fx.first[size_t(i)];
                    segs_lazy.rows[i] = fx.rows[size_t(i)];
                    segs_lazy.past[i] = d_past_lazy.as() + size_t(sid) * past_elems;
                    segs_lazy.state[i] = d_state_lazy.as() + size_t(sid) * state_elems;
                    step_bases[i] = segs_lazy.state[i];
                }

                // Consume previous lazy commits and flush unconsumed exits before current step.
                uint16_t prev_first[kStepSeqs]{};
                uint8_t prev_keep[kStepSeqs]{};
                uint8_t cur_slot = 0, prev_slot = 0;
                std::vector<p::GdnLazyCommitState::PendingSeq> unconsumed;
                int unconsumed_slot = 0;
                const bool any_prev = lstate.consume_for_step(
                    step_seqs[st], step_bases, kStepSeqs,
                    prev_first, prev_keep, cur_slot, prev_slot, unconsumed, unconsumed_slot);

                if (st == 0) {
                    if (any_prev || cur_slot != 0 || !unconsumed.empty()) {
                        std::printf("FAIL pingpong step0: unexpected consume state\n");
                        ++bad;
                    }
                } else if (st == 1) {
                    if (!any_prev || prev_slot != 0 || cur_slot != 1 || unconsumed_slot != 0 ||
                        unconsumed.size() != 3u) {
                        std::printf("FAIL pingpong step1: prev=%u cur=%u unc_slot=%d unc=%zu\n",
                                    unsigned(prev_slot), unsigned(cur_slot), unconsumed_slot, unconsumed.size());
                        ++bad;
                    }
                    // New joins (i = 12..15 -> seqs 16..19) must have prev_keep == 0.
                    for (int i = 12; i < kStepSeqs; ++i) {
                        if (prev_keep[i] != 0u) {
                            std::printf("FAIL pingpong step1: newly joined seq %d had prev_keep=%u\n",
                                        step_seqs[st][i], unsigned(prev_keep[i]));
                            ++bad;
                        }
                    }
                } else {
                    if (!any_prev || prev_slot != 1 || cur_slot != 0 || unconsumed_slot != 1 ||
                        unconsumed.empty()) {
                        std::printf("FAIL pingpong step2: prev=%u cur=%u unc_slot=%d unc=%zu\n",
                                    unsigned(prev_slot), unsigned(cur_slot), unconsumed_slot, unconsumed.size());
                        ++bad;
                    }
                    // Re-joined seqs 0..3 (i = 0..3) must have prev_keep == 0.
                    for (int i = 0; i < 4; ++i) {
                        if (prev_keep[i] != 0u) {
                            std::printf("FAIL pingpong step2: rejoined seq %d had prev_keep=%u\n",
                                        step_seqs[st][i], unsigned(prev_keep[i]));
                            ++bad;
                        }
                    }
                }

                if (!unconsumed.empty()) {
                    std::vector<p::Q4GdnRoCommitItem> unc_items;
                    unc_items.reserve(unconsumed.size());
                    for (const auto& u : unconsumed) {
                        const size_t off = size_t(u.first);
                        unc_items.push_back({nullptr, u.state_base, nullptr,
                                             slot_qkv[unconsumed_slot & 1] + off * size_t(conv_dim),
                                             slot_al[unconsumed_slot & 1] + off * size_t(kVh),
                                             slot_be[unconsumed_slot & 1] + off * size_t(kVh),
                                             int32_t(u.keep), 0});
                    }
                    p::q4_gdn_commit_all_layers_seqs(unc_items.data(), int(unc_items.size()),
                                                     kDim, kVh, kKh, s, false,
                                                     /*do_state=*/true, /*do_conv=*/false);
                }

                p::Q4GdnLazyPrev lp{};
                const p::Q4GdnLazyPrev* lp_ptr = nullptr;
                if (any_prev) {
                    lp.qkv = slot_qkv[prev_slot & 1];
                    lp.alpha = slot_al[prev_slot & 1];
                    lp.beta = slot_be[prev_slot & 1];
                    for (int i = 0; i < kStepSeqs; ++i) {
                        lp.first[i] = int32_t(prev_first[i]);
                        lp.keep[i] = int32_t(prev_keep[i]);
                    }
                    lp.any_prev = true;
                    lp_ptr = &lp;
                }

                ck(g::memset_device(d_out_ref.ptr, 0xFF, out_n * 4ULL));
                ck(g::memset_device(d_out_lazy.ptr, 0xFF, out_n * 4ULL));
                p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs_ref,
                                               d_raw_ref.as(), d_qkv_ref.as(), d_al_ref.as(), d_be_ref.as(),
                                               d_dt.as(), d_a.as(), d_on.as(), d_out_ref.as(), nullptr,
                                               kDim, kVh, kKh, fx.total_rows, kEps, s, false, nullptr);
                p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs_lazy,
                                               d_raw_lazy.as(), slot_qkv[cur_slot & 1],
                                               slot_al[cur_slot & 1], slot_be[cur_slot & 1],
                                               d_dt.as(), d_a.as(), d_on.as(), d_out_lazy.as(), nullptr,
                                               kDim, kVh, kKh, fx.total_rows, kEps, s, false, lp_ptr);
                lstate.commit_consumed();

                std::vector<p::Q4GdnRoCommitItem> ref_commit, conv_commit;
                ref_commit.reserve(kStepSeqs);
                conv_commit.reserve(kStepSeqs);
                for (int i = 0; i < kStepSeqs; ++i) {
                    const size_t off = size_t(fx.first[size_t(i)]);
                    const int k = step_kept[st][i];
                    ref_commit.push_back({segs_ref.past[i], segs_ref.state[i],
                                          d_raw_ref.as() + off * size_t(conv_dim),
                                          d_qkv_ref.as() + off * size_t(conv_dim),
                                          d_al_ref.as() + off * size_t(kVh),
                                          d_be_ref.as() + off * size_t(kVh), k, 0});
                    conv_commit.push_back({segs_lazy.past[i], segs_lazy.state[i],
                                           d_raw_lazy.as() + off * size_t(conv_dim),
                                           slot_qkv[cur_slot & 1] + off * size_t(conv_dim),
                                           slot_al[cur_slot & 1] + off * size_t(kVh),
                                           slot_be[cur_slot & 1] + off * size_t(kVh), k, 0});
                }
                p::q4_gdn_commit_all_layers_seqs(ref_commit.data(), kStepSeqs, kDim, kVh, kKh, s, false,
                                                 /*do_state=*/true, /*do_conv=*/true);
                p::q4_gdn_commit_all_layers_seqs(conv_commit.data(), kStepSeqs, kDim, kVh, kKh, s, false,
                                                 /*do_state=*/false, /*do_conv=*/true);
                if (!lstate.arm(int(cur_slot), step_seqs[st], fx.first.data(), step_kept[st], step_bases, kStepSeqs)) {
                    std::printf("FAIL pingpong step%d: arm() returned false\n", st);
                    ++bad;
                }
                ck(g::stream_synchronize(s));
                char step_lbl[64];
                std::snprintf(step_lbl, sizeof(step_lbl), "pingpong.step%d.out", st);
                bad += check_f32_max_abs(d_out_lazy.read(out_n), d_out_ref.read(out_n), kMaxAbsTol,
                                         step_lbl, worst_pp_out);
            }

            // Final flush via take_all_pending() on slot 0.
            std::vector<p::GdnLazyCommitState::PendingSeq> tail;
            int tail_slot = -1;
            if (!lstate.take_all_pending(tail, tail_slot) || tail_slot != 0 || tail.empty()) {
                std::printf("FAIL pingpong final flush: tail_slot=%d tail=%zu\n", tail_slot, tail.size());
                ++bad;
            } else {
                std::vector<p::Q4GdnRoCommitItem> tail_items;
                tail_items.reserve(tail.size());
                for (const auto& u : tail) {
                    const size_t off = size_t(u.first);
                    tail_items.push_back({nullptr, u.state_base, nullptr,
                                          slot_qkv[tail_slot & 1] + off * size_t(conv_dim),
                                          slot_al[tail_slot & 1] + off * size_t(kVh),
                                          slot_be[tail_slot & 1] + off * size_t(kVh),
                                          int32_t(u.keep), 0});
                }
                p::q4_gdn_commit_all_layers_seqs(tail_items.data(), int(tail_items.size()),
                                                 kDim, kVh, kKh, s, false,
                                                 /*do_state=*/true, /*do_conv=*/false);
                ck(g::stream_synchronize(s));
            }
        }

        bad += check_exact_bytes(d_past_lazy.read<uint8_t>(h_past_pool.size() * 4ULL),
                                 d_past_ref.read<uint8_t>(h_past_pool.size() * 4ULL), "pingpong.final_past");
        bad += check_f32_max_abs(d_state_lazy.read(h_state_pool.size()), d_state_ref.read(h_state_pool.size()),
                                 kMaxAbsTol, "pingpong.final_state", worst_pp_st);
        if (bad == 0) {
            std::printf("PASS lazy ping-pong (slot0->slot1->slot0 + unconsumed flush + rejoin): "
                        "out max_abs=%g final_state max_abs=%g\n", worst_pp_out, worst_pp_st);
        }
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
    bad += test_gdn_lazy_commit_parity(s);

    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL PASS poly_gdn_ro_seqs_p8_parity\n");
        return 0;
    }
    std::printf("FAIL poly_gdn_ro_seqs_p8_parity: %d failure(s)\n", bad);
    return 1;
}
