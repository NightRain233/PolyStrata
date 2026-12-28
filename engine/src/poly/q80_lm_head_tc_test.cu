// src/poly/q80_lm_head_tc_test.cu - Unit, FP64/native_mmvq parity, guard, autotune rollback, and
// CUDA Graph capture/replay tests for raw Q8_0 x Q8_1 unmasked INT8 TC GEMM (q80_lm_head_tc.{hpp,cu}).
#include "q80_lm_head_tc.hpp"
#include "cuda_hw_topo.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct __align__(2) Q80Host {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80Host) == 34, "Q80Host must be 34 bytes");

struct __align__(4) Q81Host {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Host) == 36, "Q81Host must be 36 bytes");

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "q80_lm_head_tc_test:%d: FAILED: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void test_policy_and_fit() {
    using namespace strata::poly;

    CHECK(!parse_cuda_q80_wide_tc_env(nullptr));
    CHECK(!parse_cuda_q80_wide_tc_env(""));
    CHECK(!parse_cuda_q80_wide_tc_env("0"));
    CHECK(parse_cuda_q80_wide_tc_env("1"));
    CHECK(!parse_cuda_q80_wide_tc_env("2"));
    CHECK(!parse_cuda_q80_wide_tc_env("10"));
    CHECK(!parse_cuda_q80_wide_tc_env("1 "));
    CHECK(!parse_cuda_q80_wide_tc_env(" 1"));
    CHECK(!parse_cuda_q80_wide_tc_env("true"));

    // Atomic STRATA_CUDA_AUTOTUNE=0 rollback.
    CHECK(!resolve_cuda_q80_wide_tc_env("1", false));
    CHECK(resolve_cuda_q80_wide_tc_env("1", true));
    CHECK(!resolve_cuda_q80_wide_tc_env("0", true));
    CHECK(!resolve_cuda_q80_wide_tc_env(nullptr, true));

    // Fit guards.
    alignas(16) uint8_t w_buf[64]{};
    alignas(16) uint8_t x_buf[64]{};
    alignas(16) float y_buf[16]{};

    CHECK(!cuda_q80_wide_tc_fit(nullptr, x_buf, y_buf, 2048, 248320, 64));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, nullptr, y_buf, 2048, 248320, 64));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, nullptr, 2048, 248320, 64));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 2048, 248320, 15));
    CHECK(cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 2048, 248320, 16));
    CHECK(cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 2048, 1, 16));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 2048, 0, 16));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 96, 2048, 16));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 160, 2048, 16));
    CHECK(cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 128, 65, 48));
    CHECK(cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 4096, 248320, 256));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 2048, 65536 * 64, 16));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 2048, 1024, 65536 * 64));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 2048, INT_MAX, 16));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf, y_buf, 2048, 1024, INT_MAX));
    CHECK(!cuda_q80_wide_tc_fit(w_buf + 1, x_buf, y_buf, 2048, 1024, 16));
    CHECK(cuda_q80_wide_tc_fit(w_buf + 2, x_buf, y_buf, 2048, 1024, 16));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf + 1, y_buf, 2048, 1024, 16));
    CHECK(!cuda_q80_wide_tc_fit(w_buf, x_buf + 2, y_buf, 2048, 1024, 16));
    CHECK(cuda_q80_wide_tc_fit(w_buf, x_buf + 4, y_buf, 2048, 1024, 16));
}

void run_parity_case(int n_in, int n_out, int ncols, std::mt19937& rng, cudaStream_t st, bool check_graph) {
    const int nb = n_in / 32;
    std::uniform_real_distribution<float> scale_dist(0.002f, 0.03f);
    std::uniform_int_distribution<int> q_dist(-127, 127);

    std::vector<Q80Host> hw(static_cast<size_t>(n_out) * static_cast<size_t>(nb));
    for (auto& blk : hw) {
        blk.d = __float2half(scale_dist(rng));
        for (int i = 0; i < 32; ++i) blk.qs[i] = static_cast<int8_t>(q_dist(rng));
    }

    std::vector<float> hx(static_cast<size_t>(ncols) * static_cast<size_t>(n_in));
    std::uniform_real_distribution<float> x_dist(-1.5f, 1.5f);
    for (float& v : hx) v = x_dist(rng);

    const size_t y_elems = static_cast<size_t>(ncols) * static_cast<size_t>(n_out);
    constexpr size_t kCanary = 64;
    constexpr float kCanaryVal = -98765.25f;

    Q80Host* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_y_ref = nullptr;
    void* d_xq = nullptr;
    const size_t xq_bytes = static_cast<size_t>(ncols) * strata::kernels::native_q8_1_bytes(n_in);
    ck(cudaMalloc(&d_w, hw.size() * sizeof(Q80Host)), "d_w");
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "d_xq");
    ck(cudaMalloc(&d_y, (y_elems + kCanary) * sizeof(float)), "d_y");
    ck(cudaMalloc(&d_y_ref, y_elems * sizeof(float)), "d_y_ref");

    ck(cudaMemcpyAsync(d_w, hw.data(), hw.size() * sizeof(Q80Host), cudaMemcpyHostToDevice, st), "h2d w");
    ck(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);

    std::vector<float> y_init(y_elems + kCanary, kCanaryVal);
    ck(cudaMemcpyAsync(d_y, y_init.data(), y_init.size() * sizeof(float), cudaMemcpyHostToDevice, st), "init y");
    ck(cudaMemsetAsync(d_y_ref, 0, y_elems * sizeof(float), st), "zero y_ref");

    // Reference: stock native_mmvq in chunks of 8 columns.
    const size_t xq_tok = strata::kernels::native_q8_1_bytes(n_in);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        strata::kernels::native_mmvq(8, d_w, static_cast<const uint8_t*>(d_xq) + static_cast<size_t>(c0) * xq_tok,
                                     d_y_ref + static_cast<size_t>(c0) * static_cast<size_t>(n_out),
                                     n_in, n_out, std::min(8, ncols - c0), st);
    }

    const bool launched = strata::poly::try_cuda_q80_wide_tc(d_w, d_xq, d_y, n_in, n_out, ncols, st);
    CHECK(launched);

    std::vector<float> hy(y_elems + kCanary), hy_ref(y_elems);
    ck(cudaMemcpyAsync(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h y");
    ck(cudaMemcpyAsync(hy_ref.data(), d_y_ref, y_elems * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h y_ref");
    ck(cudaStreamSynchronize(st), "sync parity");

    bool canary_ok = true;
    for (size_t i = 0; i < kCanary; ++i) {
        if (hy[y_elems + i] != kCanaryVal) canary_ok = false;
    }
    CHECK(canary_ok);

    // Also compute exact FP64 reference on a slice of output elements (first 4 cols x min(n_out, 512) rows).
    std::vector<Q81Host> hxq(static_cast<size_t>(ncols) * static_cast<size_t>(nb));
    ck(cudaMemcpy(hxq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "d2h xq");

    double max_abs_mmvq = 0.0;
    double max_rel_mmvq = 0.0;
    for (size_t i = 0; i < y_elems; ++i) {
        const double diff = std::fabs(static_cast<double>(hy[i]) - static_cast<double>(hy_ref[i]));
        max_abs_mmvq = std::max(max_abs_mmvq, diff);
        const double denom = std::max(1.0, std::fabs(static_cast<double>(hy_ref[i])));
        max_rel_mmvq = std::max(max_rel_mmvq, diff / denom);
    }

    double max_abs_f64 = 0.0;
    const int check_cols = std::min(ncols, 4);
    const int check_rows = std::min(n_out, 256);
    for (int c = 0; c < check_cols; ++c) {
        for (int r = 0; r < check_rows; ++r) {
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const Q80Host& wb = hw[static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                const Q81Host& xb = hxq[static_cast<size_t>(c) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                int s = 0;
                for (int k = 0; k < 32; ++k) s += static_cast<int>(wb.qs[k]) * static_cast<int>(xb.qs[k]);
                acc += static_cast<double>(__half2float(wb.d)) * static_cast<double>(__low2float(xb.ds)) *
                       static_cast<double>(s);
            }
            const double got = static_cast<double>(hy[static_cast<size_t>(c) * static_cast<size_t>(n_out) +
                                                      static_cast<size_t>(r)]);
            max_abs_f64 = std::max(max_abs_f64, std::fabs(got - acc));
        }
    }

    std::printf("[q80_wide_tc] K=%4d N=%6d R=%3d: max_abs_mmvq=%.2e max_rel=%.2e max_abs_f64=%.2e\n",
                n_in, n_out, ncols, max_abs_mmvq, max_rel_mmvq, max_abs_f64);
    CHECK(max_abs_mmvq < 1e-3 && max_rel_mmvq < 1e-4 && max_abs_f64 < 1e-3);

    if (check_graph) {
        ck(cudaMemsetAsync(d_y, 0, y_elems * sizeof(float), st), "zero y graph");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
        const bool ok_cap = strata::poly::try_cuda_q80_wide_tc(d_w, d_xq, d_y, n_in, n_out, ncols, st);
        ck(cudaStreamEndCapture(st, &graph), "end capture");
        CHECK(ok_cap && graph != nullptr);
        ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        ck(cudaGraphLaunch(exec, st), "graph launch");
        std::vector<float> hy_g(y_elems);
        ck(cudaMemcpyAsync(hy_g.data(), d_y, y_elems * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h graph");
        ck(cudaStreamSynchronize(st), "sync graph");
        CHECK(std::memcmp(hy_g.data(), hy.data(), y_elems * sizeof(float)) == 0);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y);
    cudaFree(d_y_ref);
}

}  // namespace

int main() {
    test_policy_and_fit();

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("poly_q80_lm_head_tc_test: no CUDA device (host checks %d/%d PASS, GPU skipped)\n",
                    g_checks - g_failed, g_checks);
        return g_failed ? 1 : 77;
    }

    int major = 0;
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "cc major");
    if (major < 8) {
        std::printf("poly_q80_lm_head_tc_test: SM%d < SM80 (host checks PASS, GPU skipped)\n", major * 10);
        return g_failed ? 1 : 77;
    }

    // Default OFF & STRATA_CUDA_AUTOTUNE=0 runtime rollback checks.
    if (std::getenv("STRATA_POLY_CUDA_Q80_WIDE_TC") == nullptr) {
        CHECK(!strata::poly::cuda_q80_wide_tc_enabled());
    }
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(0);
    strata::poly::cuda_q80_wide_tc_override(-1);
    CHECK(!strata::poly::cuda_q80_wide_tc_enabled());
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(-1);

    strata::poly::cuda_q80_wide_tc_override(1);
    CHECK(strata::poly::cuda_q80_wide_tc_enabled());
    strata::poly::cuda_q80_wide_tc_warm();

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "create stream");
    std::mt19937 rng(20261228u);

    // Cover all 4 template specializations (<=16, <=32, <=48, >48) + odd rows/cols + LM/draft shapes.
    run_parity_case(128, 65, 16, rng, st, true);
    run_parity_case(256, 130, 17, rng, st, false);
    run_parity_case(2048, 1000, 32, rng, st, true);
    run_parity_case(2048, 1001, 33, rng, st, false);
    run_parity_case(2048, 4096, 48, rng, st, true);
    run_parity_case(2048, 4097, 49, rng, st, false);
    run_parity_case(2048, 8192, 64, rng, st, true);
    run_parity_case(2048, 8195, 128, rng, st, false);
    run_parity_case(2048, 16384, 192, rng, st, true);
    run_parity_case(2048, 16384, 256, rng, st, true);
    run_parity_case(4096, 2048, 256, rng, st, false);  // d_proj shape at m=64 -> total_s=256

    // Unaligned device pointer rejection without launching.
    uint8_t* d_tmp = nullptr;
    float* d_y = nullptr;
    ck(cudaMalloc(&d_tmp, 4096), "tmp");
    ck(cudaMalloc(&d_y, 4096 * sizeof(float)), "tmp y");
    CHECK(!strata::poly::try_cuda_q80_wide_tc(d_tmp + 1, d_tmp, d_y, 128, 64, 16, st));
    CHECK(!strata::poly::try_cuda_q80_wide_tc(d_tmp, d_tmp + 2, d_y, 128, 64, 16, st));
    CHECK(!strata::poly::try_cuda_q80_wide_tc(d_tmp, d_tmp, d_y, 128, 64, 15, st));
    cudaFree(d_tmp);
    cudaFree(d_y);

    strata::poly::cuda_q80_wide_tc_override(0);
    CHECK(!strata::poly::cuda_q80_wide_tc_enabled());
    strata::poly::cuda_q80_wide_tc_override(-1);

    cudaStreamDestroy(st);

    if (g_failed != 0) {
        std::fprintf(stderr, "poly_q80_lm_head_tc_test: %d/%d FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_q80_lm_head_tc_test: %d/%d PASS\n", g_checks, g_checks);
    return 0;
}
