// engine/sycl/poly_tests/gemv_rows_test.cpp - a window's gemv_bf16() and gemv_f32() (2 to 8 tokens) with 2 outputs a
// work-group (gemv_rowsp(), STRATA_SYCL_GEMV_ROWSP, the default) against what ran before it (gemv_rows() below 2048
// outputs, gemv_sg_rows() from 2048): the same bits for every output, on Qwen4's decode shapes (2048 inputs: router
// 256, indexer 512, shared gate 1, 64, 128, 1024, PLE projection 10240) and other thread counts, with one input a token
// and with several (rows_per_x < n_out, odd too).  Then times both.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
namespace strata::poly { void gemv_rowsp_force(int v); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int reps = std::getenv("STRATA_GEMV_ROWS_REPS") ? std::atoi(std::getenv("STRATA_GEMV_ROWS_REPS")) : 300;
    struct Shape { int n_in, n_out, per; bool bf16; };
    const Shape shapes[] = {{2048, 256, 256, false}, {2048, 256, 256, true}, {2048, 512, 512, true}, {2048, 1, 1, true},
                            {2048, 64, 64, true},    {2048, 128, 128, true}, {2048, 1024, 1024, true},
                            {2048, 512, 128, true},  {700, 96, 96, true},    {100, 40, 40, false}, {4096, 300, 300, true},
                            {2048, 10240, 10240, true}, {2048, 2048, 2048, true}, {2048, 2048, 1024, true}, {2048, 2050, 1025, true}};
    int bad = 0;
    for (const Shape& sh : shapes)
        for (int rows : {2, 3, 4, 5, 6, 7, 8}) {
            const size_t nw = size_t(sh.n_in) * sh.n_out, nx = size_t(rows) * (sh.n_out / sh.per) * sh.n_in;
            std::vector<float> wf(nw), x(nx);
            std::vector<uint16_t> wb(nw);
            for (size_t i = 0; i < nw; ++i) {
                const float f = nd(rng) * 0.05f;
                uint32_t u;
                std::memcpy(&u, &f, 4);
                wb[i] = uint16_t(u >> 16), wf[i] = f;
            }
            for (auto& v : x) v = nd(rng);
            float* dwf = sycl::malloc_device<float>(nw, q);
            uint16_t* dwb = sycl::malloc_device<uint16_t>(nw, q);
            float* dx = sycl::malloc_device<float>(nx, q);
            float* dy = sycl::malloc_device<float>(size_t(rows) * sh.n_out, q);
            q.memcpy(dwf, wf.data(), nw * 4).wait();
            q.memcpy(dwb, wb.data(), nw * 2).wait();
            q.memcpy(dx, x.data(), nx * 4).wait();
            std::vector<float> y[2];
            double us[2] = {0, 0};
            for (int v : {0, 1}) {
                strata::poly::gemv_rowsp_force(v);
                auto run = [&] {
                    if (sh.bf16) strata::poly::gemv_bf16(dwb, dx, dy, sh.n_in, sh.n_out, sh.per, rows, nullptr);
                    else strata::poly::gemv_f32(dwf, dx, dy, sh.n_in, sh.n_out, sh.per, rows, nullptr);
                };
                q.memset(dy, 0xff, size_t(rows) * sh.n_out * 4).wait();
                run();
                q.wait();
                y[v].resize(size_t(rows) * sh.n_out);
                q.memcpy(y[v].data(), dy, y[v].size() * 4).wait();
                for (int i = 0; i < 10; ++i) run();
                q.wait();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) run();
                q.wait();
                us[v] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            }
            strata::poly::gemv_rowsp_force(-1);
            size_t diff = 0;
            for (size_t i = 0; i < y[0].size(); ++i) diff += std::memcmp(&y[0][i], &y[1][i], 4) != 0;
            std::printf("gemv_rows %s %4d x %4d (per %4d) rows %d: %zu of %zu differ %s; %.1f -> %.1f us\n",
                        sh.bf16 ? "bf16" : "f32 ", sh.n_in, sh.n_out, sh.per, rows, diff, y[0].size(),
                        diff ? "FAIL" : "ok", us[0], us[1]);
            bad += diff != 0;
            sycl::free(dwf, q), sycl::free(dwb, q), sycl::free(dx, q), sycl::free(dy, q);
        }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
