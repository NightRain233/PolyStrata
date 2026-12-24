// metal/poly_tests/bf16_gemv_wide_parity.cpp - Parity & 60-layer pre-faulted bench for
// opt-in STRATA_METAL_BF16_GEMV_WIDE (poly_gemv_v4_mr4 / poly_gemv_v4_mr8 vs default poly_gemv_v4).
#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace p = strata::poly;

namespace strata::poly::metal_detail {
void metal_bf16_gemv_wide_set_override(int v) noexcept;
}
namespace md = strata::poly::metal_detail;

namespace {

struct WideOverrideGuard {
    explicit WideOverrideGuard(int mode) { md::metal_bf16_gemv_wide_set_override(mode); }
    ~WideOverrideGuard() { md::metal_bf16_gemv_wide_set_override(-1); }
    WideOverrideGuard(const WideOverrideGuard&) = delete;
    WideOverrideGuard& operator=(const WideOverrideGuard&) = delete;
};

struct Shape {
    int ni;
    int no;
};

std::vector<uint16_t> to_bf16_bits(const std::vector<float>& w) {
    std::vector<uint16_t> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &w[i], sizeof(bits));
        out[i] = uint16_t(bits >> 16);
    }
    return out;
}

std::vector<float> make_x(size_t n, int seed) {
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = std::sin(float(i) * 0.13f + float(seed) * 0.71f) * 0.75f;
    }
    return x;
}

std::vector<float> make_w(size_t n, int seed) {
    std::vector<float> w(n);
    for (size_t i = 0; i < n; ++i) {
        w[i] = std::cos(float(i) * 0.07f + float(seed) * 1.13f) * 0.25f;
    }
    return w;
}

int check_max_abs(const std::vector<float>& got, const std::vector<float>& ref, float tol, const char* label,
                  float& global_max) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    float max_abs = 0.0f;
    size_t bad_count = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::abs(got[i] - ref[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i]) || d > tol) {
            if (!bad_count) first_bad = i;
            ++bad_count;
        }
        if (std::isfinite(d)) max_abs = std::max(max_abs, d);
    }
    global_max = std::max(global_max, max_abs);
    if (bad_count) {
        std::printf("FAIL %s: bad=%zu first=%zu got=%g ref=%g max_abs=%g (tol=%g)\n",
                    label, bad_count, first_bad, got[first_bad], ref[first_bad], max_abs, tol);
        return 1;
    }
    return 0;
}

int run_parity(g::Stream s) {
    const Shape shapes[] = {
        {2048, 64},
        {2048, 128},
        {2048, 129},
        {2048, 256},
        {2048, 512},
        {2048, 63},
        {256, 65},
    };
    const int row_cases[] = {16, 17, 31, 32, 48, 63, 64, 128, 192, 256};

    int bad = 0;
    float max_f32 = 0.0f;
    float max_bf16 = 0.0f;

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const int ni = shapes[si].ni;
        const int no = shapes[si].no;
        const auto h_wf = make_w(size_t(ni) * size_t(no), int(si) + 1);
        const auto h_wb = to_bf16_bits(h_wf);
        Buffer d_wf(h_wf);
        Buffer d_wb(h_wb.size() * sizeof(uint16_t));
        d_wb.put(h_wb.data(), h_wb.size() * sizeof(uint16_t));

        for (int rows : row_cases) {
            const auto h_x = make_x(size_t(rows) * size_t(ni), rows + int(si) * 19);
            const size_t out_n = size_t(rows) * size_t(no);
            const std::vector<float> nan_y(out_n, std::numeric_limits<float>::quiet_NaN());
            Buffer d_x(h_x);
            Buffer d_ref(out_n * sizeof(float));
            Buffer d_got(out_n * sizeof(float));

            for (int bf = 0; bf < 2; ++bf) {
                d_ref.put(nan_y.data(), out_n * sizeof(float));
                md::metal_bf16_gemv_wide_set_override(0);
                if (bf) p::gemv_bf16(d_wb.as<uint16_t>(), d_x.as(), d_ref.as(), ni, no, no, rows, s);
                else p::gemv_f32(d_wf.as(), d_x.as(), d_ref.as(), ni, no, no, rows, s);
                ck(g::stream_synchronize(s));
                const auto ref = d_ref.read(out_n);

                for (int mode : {4, 8, 1}) {
                    d_got.put(nan_y.data(), out_n * sizeof(float));
                    md::metal_bf16_gemv_wide_set_override(mode);
                    if (bf) p::gemv_bf16(d_wb.as<uint16_t>(), d_x.as(), d_got.as(), ni, no, no, rows, s);
                    else p::gemv_f32(d_wf.as(), d_x.as(), d_got.as(), ni, no, no, rows, s);
                    ck(g::stream_synchronize(s));
                    char label[96];
                    const char* mtag = mode == 1 ? "auto" : (mode == 4 ? "mr4" : "mr8");
                    std::snprintf(label, sizeof(label), "%s[%d,%d] rows=%d %s",
                                  bf ? "BF16" : "F32", ni, no, rows, mtag);
                    bad += check_max_abs(d_got.read(out_n), ref, bf ? 1e-4f : 1e-5f, label,
                                         bf ? max_bf16 : max_f32);
                }
            }
        }
    }

    // Verify guard fallbacks: rows < 16 and group != no stay identical to mr=1 baseline.
    {
        const int ni = 256, no = 64;
        const auto h_wf = make_w(size_t(ni) * size_t(no), 77);
        const auto h_wb = to_bf16_bits(h_wf);
        Buffer d_wf(h_wf);
        Buffer d_wb(h_wb.size() * sizeof(uint16_t));
        d_wb.put(h_wb.data(), h_wb.size() * sizeof(uint16_t));

        struct GuardCase {
            int group;
            int rows;
            const char* name;
        };
        const GuardCase guards[] = {
            {64, 15, "guard_rows15"},
            {16, 16, "guard_grouped"},
        };
        for (const auto& gc : guards) {
            const size_t x_n = size_t(gc.rows) * size_t(no / gc.group) * size_t(ni);
            const size_t y_n = size_t(gc.rows) * size_t(no);
            const auto h_x = make_x(x_n, gc.rows + gc.group);
            const std::vector<float> nan_y(y_n, std::numeric_limits<float>::quiet_NaN());
            Buffer d_x(h_x);
            Buffer d_ref(y_n * sizeof(float));
            Buffer d_got(y_n * sizeof(float));
            for (int bf = 0; bf < 2; ++bf) {
                d_ref.put(nan_y.data(), y_n * sizeof(float));
                d_got.put(nan_y.data(), y_n * sizeof(float));
                md::metal_bf16_gemv_wide_set_override(0);
                if (bf) p::gemv_bf16(d_wb.as<uint16_t>(), d_x.as(), d_ref.as(), ni, no, gc.group, gc.rows, s);
                else p::gemv_f32(d_wf.as(), d_x.as(), d_ref.as(), ni, no, gc.group, gc.rows, s);
                md::metal_bf16_gemv_wide_set_override(1);
                if (bf) p::gemv_bf16(d_wb.as<uint16_t>(), d_x.as(), d_got.as(), ni, no, gc.group, gc.rows, s);
                else p::gemv_f32(d_wf.as(), d_x.as(), d_got.as(), ni, no, gc.group, gc.rows, s);
                ck(g::stream_synchronize(s));
                char label[96];
                std::snprintf(label, sizeof(label), "%s_%s", gc.name, bf ? "BF16" : "F32");
                bad += check_max_abs(d_got.read(y_n), d_ref.read(y_n), bf ? 1e-4f : 1e-5f, label,
                                     bf ? max_bf16 : max_f32);
            }
        }
    }

    // Verify narrow-no fallback (ni=2048, no=64, rows=64): no < 128 stays on poly_gemv_v4 under
    // STRATA_METAL_BF16_GEMV_WIDE=1 and must produce exact (0.0f diff) parity with baseline.
    {
        const int ni = 2048, no = 64, rows = 64;
        const size_t y_n = size_t(rows) * size_t(no);
        const auto h_wf = make_w(size_t(ni) * size_t(no), 83);
        const auto h_wb = to_bf16_bits(h_wf);
        const auto h_x = make_x(size_t(rows) * size_t(ni), 84);
        const std::vector<float> nan_y(y_n, std::numeric_limits<float>::quiet_NaN());
        Buffer d_wf(h_wf);
        Buffer d_wb(h_wb.size() * sizeof(uint16_t));
        d_wb.put(h_wb.data(), h_wb.size() * sizeof(uint16_t));
        Buffer d_x(h_x);
        Buffer d_ref(y_n * sizeof(float));
        Buffer d_got(y_n * sizeof(float));

        for (int bf = 0; bf < 2; ++bf) {
            d_ref.put(nan_y.data(), y_n * sizeof(float));
            d_got.put(nan_y.data(), y_n * sizeof(float));
            md::metal_bf16_gemv_wide_set_override(0);
            if (bf) p::gemv_bf16(d_wb.as<uint16_t>(), d_x.as(), d_ref.as(), ni, no, no, rows, s);
            else p::gemv_f32(d_wf.as(), d_x.as(), d_ref.as(), ni, no, no, rows, s);
            md::metal_bf16_gemv_wide_set_override(1);
            if (bf) p::gemv_bf16(d_wb.as<uint16_t>(), d_x.as(), d_got.as(), ni, no, no, rows, s);
            else p::gemv_f32(d_wf.as(), d_x.as(), d_got.as(), ni, no, no, rows, s);
            ck(g::stream_synchronize(s));
            char label[96];
            std::snprintf(label, sizeof(label), "guard_narrow_no64_r64_%s", bf ? "BF16" : "F32");
            bad += check_max_abs(d_got.read(y_n), d_ref.read(y_n), 0.0f, label,
                                 bf ? max_bf16 : max_f32);
        }
    }

    // Verify Metal graph capture/replay on a tail shape ([2048,131], rows=17) for both mr4 (auto) and mr8.
    {
        const int ni = 2048, no = 131, rows = 17;
        const size_t y_n = size_t(rows) * size_t(no);
        const auto h_wb = to_bf16_bits(make_w(size_t(ni) * size_t(no), 91));
        const auto h_x = make_x(size_t(rows) * size_t(ni), 92);
        const std::vector<float> nan_y(y_n, std::numeric_limits<float>::quiet_NaN());
        Buffer d_wb(h_wb.size() * sizeof(uint16_t));
        d_wb.put(h_wb.data(), h_wb.size() * sizeof(uint16_t));
        Buffer d_x(h_x);
        Buffer d_ref(y_n * sizeof(float));
        Buffer d_got(y_n * sizeof(float));
        d_ref.put(nan_y.data(), y_n * sizeof(float));
        md::metal_bf16_gemv_wide_set_override(0);
        p::gemv_bf16(d_wb.as<uint16_t>(), d_x.as(), d_ref.as(), ni, no, no, rows, s);
        ck(g::stream_synchronize(s));
        const auto ref = d_ref.read(y_n);

        for (int mode : {1, 8}) {
            md::metal_bf16_gemv_wide_set_override(mode);
            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            p::gemv_bf16(d_wb.as<uint16_t>(), d_x.as(), d_got.as(), ni, no, no, rows, s);
            ck(g::end_capture(s, &graph));
            ck(g::graph_instantiate(&exec, graph));
            for (int run = 0; run < 2; ++run) {
                d_got.put(nan_y.data(), y_n * sizeof(float));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                char label[96];
                std::snprintf(label, sizeof(label), "graph_BF16[2048,131]_r17_%s",
                              mode == 1 ? "auto_mr4" : "mr8");
                bad += check_max_abs(d_got.read(y_n), ref, 1e-4f, label, max_bf16);
            }
            g::graph_exec_destroy(exec);
            g::graph_destroy(graph);
        }
    }

    md::metal_bf16_gemv_wide_set_override(-1);
    std::printf("bf16_gemv_wide_parity: %s (max_abs F32=%g, BF16=%g)\n",
                bad ? "FAIL" : "OK", max_f32, max_bf16);
    return bad;
}

double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void run_bench(g::Stream s) {
    struct BenchCase {
        int ni;
        int no;
        bool bf16;
    };
    const BenchCase cases[] = {
        {2048, 64, true},
        {2048, 256, true},
        {2048, 512, true},
        {2048, 64, false},
    };
    const int row_cases[] = {64, 192};
    constexpr int kLayers = 60;
    constexpr int kWarmup = 5;
    constexpr int kTrials = 5;
    constexpr int kIters = 4;

    std::printf("\nbf16_gemv_wide bench (%d distinct layers, pre-faulted, %d warmup, %d trials x %d iters):\n",
                kLayers, kWarmup, kTrials, kIters);
    for (const auto& c : cases) {
        const size_t elem_bytes = c.bf16 ? 2u : 4u;
        const size_t w_elems = size_t(c.ni) * size_t(c.no);
        const size_t w_bytes = w_elems * elem_bytes;
        std::vector<std::unique_ptr<Buffer>> weights;
        weights.reserve(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            const auto h_wf = make_w(w_elems, l + 1);
            auto buf = std::make_unique<Buffer>(w_bytes);
            if (c.bf16) {
                const auto h_wb = to_bf16_bits(h_wf);
                buf->put(h_wb.data(), w_bytes);
            } else {
                buf->put(h_wf.data(), w_bytes);
            }
            weights.push_back(std::move(buf));
        }

        for (int rows : row_cases) {
            const auto h_x = make_x(size_t(rows) * size_t(c.ni), rows + c.no);
            Buffer d_x(h_x);
            Buffer d_y(size_t(rows) * size_t(c.no) * sizeof(float));

            auto run_mode = [&](int mode, int iters) {
                md::metal_bf16_gemv_wide_set_override(mode);
                for (int it = 0; it < iters; ++it) {
                    for (int l = 0; l < kLayers; ++l) {
                        if (c.bf16) {
                            p::gemv_bf16(weights[size_t(l)]->as<uint16_t>(), d_x.as(), d_y.as(),
                                         c.ni, c.no, c.no, rows, s);
                        } else {
                            p::gemv_f32(weights[size_t(l)]->as(), d_x.as(), d_y.as(),
                                        c.ni, c.no, c.no, rows, s);
                        }
                    }
                }
                ck(g::stream_synchronize(s));
            };

            // Pre-fault all three paths before timing.
            run_mode(0, kWarmup);
            run_mode(4, kWarmup);
            run_mode(8, kWarmup);

            std::vector<double> t0, t4, t8;
            t0.reserve(kTrials);
            t4.reserve(kTrials);
            t8.reserve(kTrials);
            for (int tr = 0; tr < kTrials; ++tr) {
                auto a0 = std::chrono::steady_clock::now();
                run_mode(0, kIters);
                auto a1 = std::chrono::steady_clock::now();
                t0.push_back(std::chrono::duration<double, std::milli>(a1 - a0).count() / double(kIters));

                auto b0 = std::chrono::steady_clock::now();
                run_mode(4, kIters);
                auto b1 = std::chrono::steady_clock::now();
                t4.push_back(std::chrono::duration<double, std::milli>(b1 - b0).count() / double(kIters));

                auto c0 = std::chrono::steady_clock::now();
                run_mode(8, kIters);
                auto c1 = std::chrono::steady_clock::now();
                t8.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count() / double(kIters));
            }
            const double ms0 = median_ms(t0);
            const double ms4 = median_ms(t4);
            const double ms8 = median_ms(t8);
            const double total_w = double(kLayers) * double(w_bytes);
            const double gbs0_w = total_w / (ms0 * 1e6);
            const double gbs4_w = total_w / (ms4 * 1e6);
            const double gbs8_w = total_w / (ms8 * 1e6);
            const uint64_t tgs_mr8 = uint64_t((c.no + 3) / 4) * uint64_t((rows + 7) / 8);
            const char* auto_pick = c.no < 128 ? "mr1" : (tgs_mr8 >= 256ULL ? "mr8" : "mr4");
            std::printf("  %-4s [%4d,%3d] rows=%3d | mr1: %6.3f ms (%5.1f GB/s W) | "
                        "mr4: %6.3f ms (%5.1f GB/s W, %.2fx) | "
                        "mr8: %6.3f ms (%5.1f GB/s W, %.2fx) | auto=%s (tgs8=%llu)\n",
                        c.bf16 ? "BF16" : "F32", c.ni, c.no, rows,
                        ms0, gbs0_w,
                        ms4, gbs4_w, ms0 / ms4,
                        ms8, gbs8_w, ms0 / ms8,
                        auto_pick, (unsigned long long)tgs_mr8);
        }
    }
    md::metal_bf16_gemv_wide_set_override(-1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    int bad = 0;
    {
        WideOverrideGuard guard(0);
        bad = run_parity(s);
        if (!bad && do_bench) run_bench(s);
    }
    ck(g::stream_destroy(s));
    return bad ? 1 : 0;
}
