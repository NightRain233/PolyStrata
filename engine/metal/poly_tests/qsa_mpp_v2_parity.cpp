// metal/poly_tests/qsa_mpp_v2_parity.cpp - Comprehensive numerical parity & regression suite for Metal 4 QSA MPP v2
// (Part 3A: Direct device FP16 matmul2d QSA indexer: q4_qsa_pack_f32_h128, q4_qsa_pack_idx_q_gen,
//  q4_qsa_score_mpp_h4, q4_qsa_score_mpp_gen).
#include "qsa_mpp_v2.hpp"
#include "hw_topo.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace p = strata::poly;

namespace {

std::vector<float> make_rand_vec(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

void ref_qsa_score_row(const std::vector<float>& iq, const std::vector<float>& pool,
                       int t, int max_blocks, int idx_heads, int idx_dim, int idx_block, int64_t pos,
                       std::vector<float>& out_row) {
    out_row.resize(static_cast<size_t>(max_blocks));
    const int64_t nv = (pos + int64_t(t) + 1) / int64_t(idx_block);
    const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
    for (int b = 0; b < max_blocks; ++b) {
        if (int64_t(b) >= nv) {
            out_row[size_t(b)] = -INFINITY;
            continue;
        }
        double tot = 0.0;
        for (int h = 0; h < idx_heads; ++h) {
            double dot = 0.0;
            const size_t qoff = (size_t(t) * size_t(idx_heads) + size_t(h)) * size_t(idx_dim);
            const size_t koff = size_t(b) * size_t(idx_dim);
            for (int d = 0; d < idx_dim; ++d) {
                dot += double(iq[qoff + size_t(d)]) * double(pool[koff + size_t(d)]);
            }
            if (dot > 0.0) tot += dot;
        }
        out_row[size_t(b)] = float(tot) * inv_sqrt_d;
    }
}

int test_modes_and_bypass(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();

    // Verify mode setter & getter semantics + STRATA_METAL_AUTOTUNE=0 rollback
    p::set_qsa_score_mpp_mode(0, true);
    if (p::qsa_score_mpp_active_mode() != 0) ++bad;
    p::set_qsa_score_mpp_mode(1, true);
    if (p::qsa_score_mpp_active_mode() != 1) ++bad;
    if (p::metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_MPP") < 0) {
        p::metal_detail::set_metal_autotune_override_for_test(0);
        p::set_qsa_score_mpp_mode(-1, false);
        if (p::qsa_score_mpp_active_mode() != 0) ++bad;
        p::metal_detail::set_metal_autotune_override_for_test(-1);
    }

    // Verify mode=0 determinism AND optimize=false bypasses Part 3A MPP even when override is ON
    const int rows = 36, max_blocks = 128, idx_heads = 4, idx_dim = 128, idx_block = 4;
    auto iq = make_rand_vec(size_t(rows) * idx_heads * idx_dim, 301u, 0.5f);
    auto pool = make_rand_vec(size_t(max_blocks) * idx_dim, 302u, 0.5f);
    Buffer diq(iq), dpool(pool), d0(size_t(rows) * max_blocks * 4), d1(size_t(rows) * max_blocks * 4);

    for (bool opt_mode : {false, true}) {
        g::metal::set_optimize(opt_mode);
        p::set_qsa_score_mpp_mode(0, false);
        p::q4_qsa_score(diq.as(), dpool.as(), d0.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, 256, rows, s);
        p::q4_qsa_score(diq.as(), dpool.as(), d1.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, 256, rows, s);
        ck(g::stream_synchronize(s));
        if (d0.read<uint32_t>(size_t(rows) * max_blocks) != d1.read<uint32_t>(size_t(rows) * max_blocks)) {
            std::printf("FAIL: mode=0 not deterministic/bit-identical (opt=%d)\n", int(opt_mode));
            ++bad;
        }
    }

    g::metal::set_optimize(false);
    p::set_qsa_score_mpp_mode(0, false);
    p::q4_qsa_score(diq.as(), dpool.as(), d0.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, 256, rows, s);
    p::set_qsa_score_mpp_mode(1, true);
    p::q4_qsa_score(diq.as(), dpool.as(), d1.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, 256, rows, s);
    ck(g::stream_synchronize(s));
    if (d0.read<uint32_t>(size_t(rows) * max_blocks) != d1.read<uint32_t>(size_t(rows) * max_blocks)) {
        std::printf("FAIL: optimize=false did not bypass Part 3A MPP\n");
        ++bad;
    }

    p::set_qsa_score_mpp_mode(-1, false);
    g::metal::set_optimize(prev_opt);
    std::printf("[modes/bypass] checks: %d failures\n", bad);
    return bad;
}

int test_part3a_score(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    constexpr int idx_dim = 128;

    struct ScoreCase {
        const char* name;
        int rows;
        int max_blocks;
        int score_stride;
        int idx_heads;
        int idx_block;
        int64_t pos;
        bool full_cpu_ref;
    };

    const ScoreCase cases[] = {
        {"h4_valid0_all_neginf",    16,   64,   64,  4, 64,     0, true},  // valid_blocks == 0, all NaN/Inf pool!
        {"h2_valid0_all_neginf",    17,   37,   41,  2, 64,     0, true},  // general path valid_blocks == 0
        {"h4_r17_b17_p0",           17,   17,   23,  4,  4,     0, true},  // non-multiple rows & blocks
        {"h4_r31_b65_p12",          31,   65,   71,  4,  4,    12, true},
        {"h4_r65_b193_p0",          65,  193,  200,  4,  4,     0, true},
        {"h4_r129_b1024_p15360",   129, 1024, 1040,  4,  4, 15360, true},
        {"h4_r1024_b4096_p15360", 1024, 4096, 4096,  4,  4, 15360, false},
        {"h4_r2100_b1024_p2048",  2100, 1024, 1030,  4,  4,  2048, false}, // multi-strip rows > 2048!
        {"h2_r2100_b512_p1024",   2100,  512,  520,  2,  4,  1024, false}, // multi-strip general path!
        {"h1_r17_b128_p256",        17,  128,  131,  1,  4,   256, true},
        {"h2_r65_b193_p0",          65,  193,  193,  2,  4,     0, true},
        {"h8_r31_b65_p0",           31,   65,   70,  8,  4,     0, true},
        {"h8_r129_b1024_p15360",   129, 1024, 1024,  8,  4, 15360, true},
        {"h16_r65_b128_p512",       65,  128,  128, 16,  4,   512, true},
    };

    uint32_t seed = 1000u;
    for (const auto& tc : cases) {
        auto iq = make_rand_vec(size_t(tc.rows) * tc.idx_heads * idx_dim, seed++, 0.5f);
        auto pool = make_rand_vec(size_t(tc.max_blocks) * idx_dim, seed++, 0.5f);

        // Poison ALL future causal blocks (b >= valid_blocks) with alternating NaN, +Inf, -Inf
        // to prove pack & score NEVER read or leak any future pool slot.
        const int64_t nv_end = (tc.pos + int64_t(tc.rows)) / int64_t(tc.idx_block);
        const int valid_blocks = int(std::clamp<int64_t>(nv_end, 0LL, int64_t(tc.max_blocks)));
        for (int b = valid_blocks; b < tc.max_blocks; ++b) {
            const float poison_val = (b % 3 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                   : ((b % 3 == 1) ? INFINITY : -INFINITY);
            for (int d = 0; d < idx_dim; ++d) {
                pool[size_t(b) * idx_dim + size_t(d)] = poison_val;
            }
        }

        Buffer diq(iq), dpool(pool);
        const size_t sc_n = size_t(tc.rows) * size_t(tc.score_stride);
        Buffer dsc_ref(sc_n * 4), dsc_mpp(sc_n * 4);
        std::vector<float> poison(sc_n, 1234.5f);
        dsc_ref.put(poison.data(), sc_n * 4);
        dsc_mpp.put(poison.data(), sc_n * 4);

        // Exact FP32 scalar reference
        p::set_qsa_score_mpp_mode(0, false);
        g::metal::set_optimize(false);
        p::q4_qsa_score(diq.as(), dpool.as(), dsc_ref.as(), tc.score_stride, tc.max_blocks,
                        tc.idx_heads, idx_dim, tc.idx_block, tc.pos, tc.rows, s, nullptr);

        // Part 3A direct device FP16 MPP v2
        g::metal::set_optimize(true);
        p::set_qsa_score_mpp_mode(1, true);
        p::q4_qsa_score(diq.as(), dpool.as(), dsc_mpp.as(), tc.score_stride, tc.max_blocks,
                        tc.idx_heads, idx_dim, tc.idx_block, tc.pos, tc.rows, s, nullptr);
        ck(g::stream_synchronize(s));

        auto got_ref = dsc_ref.read(sc_n);
        auto got_mpp = dsc_mpp.read(sc_n);

        int case_bad = 0;
        float max_abs_err = 0.0f;
        const float tol = 5e-3f;

        for (int t = 0; t < tc.rows; ++t) {
            const int64_t nv = (tc.pos + int64_t(t) + 1) / int64_t(tc.idx_block);
            const size_t row_off = size_t(t) * size_t(tc.score_stride);
            for (int b = 0; b < tc.max_blocks; ++b) {
                const float gv = got_mpp[row_off + size_t(b)];
                const float rv = got_ref[row_off + size_t(b)];
                if (int64_t(b) >= nv) {
                    if (!(std::isinf(gv) && gv < 0.0f)) ++case_bad;
                } else {
                    const float err = std::abs(gv - rv);
                    max_abs_err = std::max(max_abs_err, err);
                    if (!std::isfinite(gv) || err > tol * (1.0f + std::abs(rv))) ++case_bad;
                }
            }
            for (int b = tc.max_blocks; b < tc.score_stride; ++b) {
                if (got_mpp[row_off + size_t(b)] != 1234.5f) ++case_bad;
            }
        }

        std::vector<int> cpu_rows;
        if (tc.full_cpu_ref) {
            cpu_rows.resize(static_cast<size_t>(tc.rows));
            std::iota(cpu_rows.begin(), cpu_rows.end(), 0);
        } else {
            for (int r : {0, 1, 15, 16, 17, 63, 64, 511, 2046, 2047, 2048, 2049, tc.rows - 2, tc.rows - 1}) {
                if (r >= 0 && r < tc.rows) cpu_rows.push_back(r);
            }
            std::sort(cpu_rows.begin(), cpu_rows.end());
            cpu_rows.erase(std::unique(cpu_rows.begin(), cpu_rows.end()), cpu_rows.end());
        }
        std::vector<float> ref_row;
        float max_cpu_err = 0.0f;
        for (int t : cpu_rows) {
            ref_qsa_score_row(iq, pool, t, tc.max_blocks, tc.idx_heads, idx_dim, tc.idx_block, tc.pos, ref_row);
            const size_t row_off = size_t(t) * size_t(tc.score_stride);
            for (int b = 0; b < tc.max_blocks; ++b) {
                const float gv = got_mpp[row_off + size_t(b)];
                const float rv = ref_row[size_t(b)];
                if (std::isinf(rv) && rv < 0.0f) {
                    if (!(std::isinf(gv) && gv < 0.0f)) ++case_bad;
                } else {
                    const float err = std::abs(gv - rv);
                    max_cpu_err = std::max(max_cpu_err, err);
                    if (!std::isfinite(gv) || err > tol * (1.0f + std::abs(rv))) ++case_bad;
                }
            }
        }

        std::printf("[3A score] %-24s: %d mismatches (max_f32=%g max_fp64=%g)\n",
                    tc.name, case_bad, max_abs_err, max_cpu_err);
        bad += case_bad;
    }

    // Graph capture + replay parity for Part 3A (h4 & gen)
    for (int ih : {4, 2}) {
        const int rows = 67, max_blocks = 259, idx_block = 4;
        const int64_t pos = 1024;
        auto iq = make_rand_vec(size_t(rows) * ih * idx_dim, seed++, 0.5f);
        auto pool = make_rand_vec(size_t(max_blocks) * idx_dim, seed++, 0.5f);
        Buffer diq(iq), dpool(pool), d_dir(size_t(rows) * max_blocks * 4), d_grp(size_t(rows) * max_blocks * 4);
        g::metal::set_optimize(true);
        p::set_qsa_score_mpp_mode(1, true);
        p::q4_qsa_score(diq.as(), dpool.as(), d_dir.as(), max_blocks, max_blocks, ih, idx_dim, idx_block, pos, rows, s);
        ck(g::stream_synchronize(s));

        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_score(diq.as(), dpool.as(), d_grp.as(), max_blocks, max_blocks, ih, idx_dim, idx_block, pos, rows, s);
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));
        ck(g::graph_launch(gx, s));
        ck(g::stream_synchronize(s));
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));

        const int gbad = (d_dir.read<uint32_t>(size_t(rows) * max_blocks) ==
                          d_grp.read<uint32_t>(size_t(rows) * max_blocks)) ? 0 : 1;
        std::printf("[3A graph] idx_heads=%d: %d mismatches\n", ih, gbad);
        bad += gbad;
    }

    // Multi-stream per-stream scratch isolation test (2 concurrent streams running Part 3A without sync)
    {
        g::Stream s2 = nullptr;
        ck(g::stream_create(&s2));
        const int rows = 128, max_blocks = 512, idx_heads = 4, idx_block = 4;
        const int64_t pos = 2048;
        auto iq1 = make_rand_vec(size_t(rows) * idx_heads * idx_dim, seed++, 0.5f);
        auto iq2 = make_rand_vec(size_t(rows) * idx_heads * idx_dim, seed++, 0.5f);
        auto pool1 = make_rand_vec(size_t(max_blocks) * idx_dim, seed++, 0.5f);
        auto pool2 = make_rand_vec(size_t(max_blocks) * idx_dim, seed++, 0.5f);
        Buffer diq1(iq1), diq2(iq2), dp1(pool1), dp2(pool2);
        const size_t sc_n = size_t(rows) * max_blocks;
        Buffer o1_ref(sc_n * 4), o2_ref(sc_n * 4), o1_par(sc_n * 4), o2_par(sc_n * 4);

        g::metal::set_optimize(true);
        p::set_qsa_score_mpp_mode(1, true);
        p::q4_qsa_score(diq1.as(), dp1.as(), o1_ref.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        ck(g::stream_synchronize(s));
        p::q4_qsa_score(diq2.as(), dp2.as(), o2_ref.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s2);
        ck(g::stream_synchronize(s2));

        // Concurrent back-to-back submission across s and s2
        p::q4_qsa_score(diq1.as(), dp1.as(), o1_par.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        p::q4_qsa_score(diq2.as(), dp2.as(), o2_par.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s2);
        ck(g::stream_synchronize(s));
        ck(g::stream_synchronize(s2));
        ck(g::stream_destroy(s2));

        const int sbad = (o1_ref.read<uint32_t>(sc_n) == o1_par.read<uint32_t>(sc_n) &&
                          o2_ref.read<uint32_t>(sc_n) == o2_par.read<uint32_t>(sc_n)) ? 0 : 1;
        std::printf("[3A multi-stream] concurrent s1/s2 bit-exact: %d mismatches\n", sbad);
        bad += sbad;
    }

    // Warm kernel micro-timing at 16K and 64K shapes (baseline_mma vs direct FP16 mpp_v2_h4)
    for (auto [rows, max_blocks, pos] : std::vector<std::tuple<int, int, int64_t>>{
             {512, 4096, 15360}, {1024, 16384, 64512}}) {
        const int idx_heads = 4, idx_block = 4;
        auto iq = make_rand_vec(size_t(rows) * idx_heads * idx_dim, 9991u, 0.5f);
        auto pool = make_rand_vec(size_t(max_blocks) * idx_dim, 9992u, 0.5f);
        Buffer diq(iq), dpool(pool), dsc(size_t(rows) * max_blocks * 4);

        auto bench_one = [&](const char* label, int mpp_mode) {
            g::metal::set_optimize(true);
            p::set_qsa_score_mpp_mode(mpp_mode, true);
            for (int it = 0; it < 3; ++it)
                p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks,
                                idx_heads, idx_dim, idx_block, pos, rows, s);
            ck(g::stream_synchronize(s));
            const int iters = 10;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it)
                p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks,
                                idx_heads, idx_dim, idx_block, pos, rows, s);
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            const double flops = 2.0 * double(rows) * double(max_blocks) * double(idx_heads) * double(idx_dim);
            std::printf("  [3A bench] %-16s r=%-4d b=%-5d: %.3f ms (%.2f TFLOP/s)\n",
                        label, rows, max_blocks, ms, (flops / (ms * 1e-3)) / 1e12);
        };
        bench_one("baseline_mma", 0);
        bench_one("mpp_v2_direct", 1);
    }

    p::set_qsa_score_mpp_mode(-1, false);
    g::metal::set_optimize(prev_opt);
    return bad;
}

int test_prof_attribution(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    const auto before = g::metal::prof_counts();

    g::metal::set_optimize(true);
    p::set_qsa_score_mpp_mode(1, true);

    const int rows = 32, max_blocks = 128, idx_heads = 4, idx_dim = 128, idx_block = 4;
    auto iq = make_rand_vec(size_t(rows) * idx_heads * idx_dim, 7701u, 0.5f);
    auto pool = make_rand_vec(size_t(max_blocks) * idx_dim, 7702u, 0.5f);
    Buffer diq(iq), dpool(pool), dsc(size_t(rows) * max_blocks * 4);
    p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks, idx_heads, idx_dim, idx_block, 256, rows, s);
    ck(g::stream_synchronize(s));

    const auto after = g::metal::prof_counts();
    if (g::metal::prof_level() > 0 && after.dispatches <= before.dispatches) {
        std::printf("FAIL: prof_counts().dispatches did not advance under STRATA_METAL_PROF=%d\n", g::metal::prof_level());
        ++bad;
    }
    std::printf("[prof] level=%d dispatches +%llu (barriers +%llu): %d failures\n",
                g::metal::prof_level(),
                static_cast<unsigned long long>(after.dispatches - before.dispatches),
                static_cast<unsigned long long>(after.barriers - before.barriers), bad);

    p::set_qsa_score_mpp_mode(-1, false);
    g::metal::set_optimize(prev_opt);
    return bad;
}

}  // namespace

int main() {
    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    std::printf("Device: %s (arch=%s)\n", prop.name, prop.gcnArchName);

    // Check default env mode before any test overrides or scratch allocations.
    p::set_qsa_score_mpp_mode(-1, false);
    std::printf("[default] active mode: score=%d\n", p::qsa_score_mpp_active_mode());

    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    bad += test_modes_and_bypass(s);
    bad += test_part3a_score(s);
    bad += test_prof_attribution(s);

    // Inspect all 4 compiled Part 3A Metal 4 pipelines (maxTotalThreadsPerThreadgroup + static TGSM).
    struct PipeInfo {
        const char* name;
        uint32_t req_threads;
        size_t tgsm_bytes;
    };
    const PipeInfo pipes[] = {
        {"q4_qsa_pack_f32_h128",  256u,     0u},
        {"q4_qsa_pack_idx_q_gen", 256u,     0u},
        {"q4_qsa_score_mpp_h4",   128u, 16384u},
        {"q4_qsa_score_mpp_gen",  128u, 16384u},
    };
    for (const auto& pi : pipes) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_qsa_mpp_v2", "", pi.name, err);
        const uint32_t mt = g::metal::max_threads(pipe);
        std::printf("[pipeline] %-24s max_threads=%u (req=%u) tgsm=%zu B\n",
                    pi.name, mt, pi.req_threads, pi.tgsm_bytes);
        if (!pipe || mt < pi.req_threads) ++bad;
    }

    ck(g::stream_destroy(s));
    std::printf("TOTAL: %d mismatches\n", bad);
    return bad ? 1 : 0;
}
