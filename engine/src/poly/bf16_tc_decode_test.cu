// src/poly/bf16_tc_decode_test.cu - CUDA GPU parity, CUDA Graph capture/replay, and optional cold-L2
// microbenchmark suite for opt-in SM80+ BF16 Tensor Core decode (bf16_tc_decode.cu).
//
// Usage:
//   bf16_tc_decode_test           # full parity + boundary + CUDA Graph replay suite (exit 77 if < SM80)
//   bf16_tc_decode_test --bench   # also runs cold-L2 bandwidth & speedup microbenchmark vs gemv_bf16/gemv_pair
#include "bf16_tc_decode.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x00007fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct ParityStats {
    double max_abs_bf16 = 0.0;
    double rel_l2_bf16 = 0.0;
    double max_abs_f32 = 0.0;
    double rel_l2_f32 = 0.0;
};

ParityStats compute_ref_and_compare(const uint16_t* hw, const float* hx, const float* hy,
                                    int n_in, int n_out, int rows) {
    std::vector<float> wf(static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = bf16_to_f32(hw[i]);

    std::vector<float> xb(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = bf16_to_f32(f32_to_bf16_rne(hx[i]));

    ParityStats st{};
    double d2_bf16 = 0.0, r2_bf16 = 0.0;
    double d2_f32 = 0.0, r2_f32 = 0.0;
    for (int c = 0; c < rows; ++c) {
        const float* xr_b = xb.data() + static_cast<size_t>(c) * static_cast<size_t>(n_in);
        const float* xr_f = hx + static_cast<size_t>(c) * static_cast<size_t>(n_in);
        for (int o = 0; o < n_out; ++o) {
            const float* wr = wf.data() + static_cast<size_t>(o) * static_cast<size_t>(n_in);
            double acc_b = 0.0;
            double acc_f = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double wv = static_cast<double>(wr[k]);
                acc_b += wv * static_cast<double>(xr_b[k]);
                acc_f += wv * static_cast<double>(xr_f[k]);
            }
            const double got = static_cast<double>(hy[static_cast<size_t>(c) * static_cast<size_t>(n_out) + o]);
            const double db = std::fabs(got - acc_b);
            const double df = std::fabs(got - acc_f);
            if (db > st.max_abs_bf16) st.max_abs_bf16 = db;
            if (df > st.max_abs_f32) st.max_abs_f32 = df;
            d2_bf16 += db * db;
            r2_bf16 += acc_b * acc_b;
            d2_f32 += df * df;
            r2_f32 += acc_f * acc_f;
        }
    }
    st.rel_l2_bf16 = (r2_bf16 > 0.0) ? std::sqrt(d2_bf16 / r2_bf16) : std::sqrt(d2_bf16);
    st.rel_l2_f32 = (r2_f32 > 0.0) ? std::sqrt(d2_f32 / r2_f32) : std::sqrt(d2_f32);
    return st;
}

void run_parity_case(int n_in, int n_out1, int n_out2, int rows, cudaStream_t st, bool check_graph = false) {
    constexpr size_t kCanary = 64;
    constexpr float kCanaryVal = -98765.25f;

    std::mt19937 rng(4242u + static_cast<unsigned>(n_in) * 7u + static_cast<unsigned>(n_out1) * 13u +
                     static_cast<unsigned>(n_out2) * 29u + static_cast<unsigned>(rows) * 97u);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<uint16_t> hw1(static_cast<size_t>(n_out1) * static_cast<size_t>(n_in));
    std::vector<uint16_t> hw2(static_cast<size_t>(n_out2) * static_cast<size_t>(n_in));
    std::vector<float> hx(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
    for (uint16_t& v : hw1) v = f32_to_bf16_rne(dist(rng));
    for (uint16_t& v : hw2) v = f32_to_bf16_rne(dist(rng));
    for (float& v : hx) v = dist(rng);

    const size_t y1_n = static_cast<size_t>(rows) * static_cast<size_t>(n_out1);
    const size_t y2_n = static_cast<size_t>(rows) * static_cast<size_t>(n_out2);

    uint16_t *d_w1 = nullptr, *d_w2 = nullptr;
    float *d_x = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    if (n_out1 > 0) {
        ck(cudaMalloc(&d_w1, hw1.size() * sizeof(uint16_t)), "d_w1");
        ck(cudaMemcpy(d_w1, hw1.data(), hw1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d w1");
        ck(cudaMalloc(&d_y1, (y1_n + kCanary) * sizeof(float)), "d_y1");
        std::vector<float> init1(y1_n + kCanary, kCanaryVal);
        ck(cudaMemcpy(d_y1, init1.data(), init1.size() * sizeof(float), cudaMemcpyHostToDevice), "init y1");
    }
    if (n_out2 > 0) {
        ck(cudaMalloc(&d_w2, hw2.size() * sizeof(uint16_t)), "d_w2");
        ck(cudaMemcpy(d_w2, hw2.data(), hw2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d w2");
        ck(cudaMalloc(&d_y2, (y2_n + kCanary) * sizeof(float)), "d_y2");
        std::vector<float> init2(y2_n + kCanary, kCanaryVal);
        ck(cudaMemcpy(d_y2, init2.data(), init2.size() * sizeof(float), cudaMemcpyHostToDevice), "init y2");
    }
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "d_x");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

    const bool ok = strata::poly::try_cuda_bf16_tc_decode(d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
    ck(cudaStreamSynchronize(st), "sync parity");
    expect(ok, "try_cuda_bf16_tc_decode launched");

    std::vector<float> hy1, hy2;
    if (n_out1 > 0) {
        hy1.resize(y1_n + kCanary);
        ck(cudaMemcpy(hy1.data(), d_y1, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y1");
        bool canary_ok = true;
        for (size_t i = 0; i < kCanary; ++i) {
            if (hy1[y1_n + i] != kCanaryVal) canary_ok = false;
        }
        expect(canary_ok, "y1 trailing canary untouched (zero OOB writes)");
        const ParityStats p = compute_ref_and_compare(hw1.data(), hx.data(), hy1.data(), n_in, n_out1, rows);
        std::printf("[bf16_tc] %4dx%-5d (+%5d) rows=%2d [y1]: bf16_max=%.3e bf16_rel=%.3e f32_rel=%.3e\n",
                    n_in, n_out1, n_out2, rows, p.max_abs_bf16, p.rel_l2_bf16, p.rel_l2_f32);
        expect(p.max_abs_bf16 < 1e-4 && p.rel_l2_bf16 < 1e-5, "y1 matches BF16-input FP32-accum reference");
        expect(p.rel_l2_f32 < 5e-3, "y1 within BF16 rounding tolerance of FP32-input reference");
    }
    if (n_out2 > 0) {
        hy2.resize(y2_n + kCanary);
        ck(cudaMemcpy(hy2.data(), d_y2, hy2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y2");
        bool canary_ok = true;
        for (size_t i = 0; i < kCanary; ++i) {
            if (hy2[y2_n + i] != kCanaryVal) canary_ok = false;
        }
        expect(canary_ok, "y2 trailing canary untouched (zero OOB writes)");
        const ParityStats p = compute_ref_and_compare(hw2.data(), hx.data(), hy2.data(), n_in, n_out2, rows);
        std::printf("[bf16_tc] %4dx%-5d (+%5d) rows=%2d [y2]: bf16_max=%.3e bf16_rel=%.3e f32_rel=%.3e\n",
                    n_in, n_out1, n_out2, rows, p.max_abs_bf16, p.rel_l2_bf16, p.rel_l2_f32);
        expect(p.max_abs_bf16 < 1e-4 && p.rel_l2_bf16 < 1e-5, "y2 matches BF16-input FP32-accum reference");
        expect(p.rel_l2_f32 < 5e-3, "y2 within BF16 rounding tolerance of FP32-input reference");
    }

    if (check_graph) {
        if (n_out1 > 0) ck(cudaMemsetAsync(d_y1, 0, y1_n * sizeof(float), st), "zero y1");
        if (n_out2 > 0) ck(cudaMemsetAsync(d_y2, 0, y2_n * sizeof(float), st), "zero y2");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
        const bool g_ok =
            strata::poly::try_cuda_bf16_tc_decode(d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
        ck(cudaStreamEndCapture(st, &graph), "end capture");
        expect(g_ok, "try_cuda_bf16_tc_decode captured in CUDA Graph");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
        ck(cudaGraphLaunch(exec, st), "launch graph");
        ck(cudaStreamSynchronize(st), "sync graph");
        bool exact = true;
        if (n_out1 > 0) {
            std::vector<float> gy1(y1_n);
            ck(cudaMemcpy(gy1.data(), d_y1, y1_n * sizeof(float), cudaMemcpyDeviceToHost), "d2h gy1");
            if (std::memcmp(gy1.data(), hy1.data(), y1_n * sizeof(float)) != 0) exact = false;
        }
        if (n_out2 > 0) {
            std::vector<float> gy2(y2_n);
            ck(cudaMemcpy(gy2.data(), d_y2, y2_n * sizeof(float), cudaMemcpyDeviceToHost), "d2h gy2");
            if (std::memcmp(gy2.data(), hy2.data(), y2_n * sizeof(float)) != 0) exact = false;
        }
        std::printf("[bf16_tc] %4dx%-5d (+%5d) rows=%2d CUDA Graph replay: %s\n",
                    n_in, n_out1, n_out2, rows, exact ? "BIT-EXACT" : "DIFF");
        expect(exact, "CUDA Graph replay matches eager bit-for-bit");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    if (d_w1) cudaFree(d_w1);
    if (d_w2) cudaFree(d_w2);
    if (d_y1) cudaFree(d_y1);
    if (d_y2) cudaFree(d_y2);
    cudaFree(d_x);
}

void run_r128_parity_case(int n_in, int n_out1, int n_out2, int rows, cudaStream_t st,
                          float* d_scratch, size_t scratch_floats, bool check_graph = false,
                          int max_rows = strata::poly::kBf16TcR128MaxRows,
                          int narrow_min_rows = strata::poly::kBf16TcR128NarrowMinRows) {
    constexpr size_t kCanary = 64;
    constexpr float kCanaryVal = -98765.25f;

    std::mt19937 rng(8888u + static_cast<unsigned>(n_in) * 11u + static_cast<unsigned>(n_out1) * 17u +
                     static_cast<unsigned>(n_out2) * 31u + static_cast<unsigned>(rows) * 101u);
    std::normal_distribution<float> w_dist(0.0f, 0.25f);
    std::normal_distribution<float> x_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(n_in)));

    std::vector<uint16_t> hw1(static_cast<size_t>(n_out1) * static_cast<size_t>(n_in));
    std::vector<uint16_t> hw2(static_cast<size_t>(n_out2) * static_cast<size_t>(n_in));
    std::vector<float> hx(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
    for (uint16_t& v : hw1) v = f32_to_bf16_rne(w_dist(rng));
    for (uint16_t& v : hw2) v = f32_to_bf16_rne(w_dist(rng));
    for (float& v : hx) v = x_dist(rng);

    const size_t y1_n = static_cast<size_t>(rows) * static_cast<size_t>(n_out1);
    const size_t y2_n = static_cast<size_t>(rows) * static_cast<size_t>(n_out2);

    uint16_t *d_w1 = nullptr, *d_w2 = nullptr;
    float *d_x = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    if (n_out1 > 0) {
        ck(cudaMalloc(&d_w1, hw1.size() * sizeof(uint16_t)), "r128 d_w1");
        ck(cudaMemcpy(d_w1, hw1.data(), hw1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "r128 h2d w1");
        ck(cudaMalloc(&d_y1, (y1_n + kCanary) * sizeof(float)), "r128 d_y1");
        std::vector<float> init1(y1_n + kCanary, kCanaryVal);
        ck(cudaMemcpy(d_y1, init1.data(), init1.size() * sizeof(float), cudaMemcpyHostToDevice), "r128 init y1");
    }
    if (n_out2 > 0) {
        ck(cudaMalloc(&d_w2, hw2.size() * sizeof(uint16_t)), "r128 d_w2");
        ck(cudaMemcpy(d_w2, hw2.data(), hw2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "r128 h2d w2");
        ck(cudaMalloc(&d_y2, (y2_n + kCanary) * sizeof(float)), "r128 d_y2");
        std::vector<float> init2(y2_n + kCanary, kCanaryVal);
        ck(cudaMemcpy(d_y2, init2.data(), init2.size() * sizeof(float), cudaMemcpyHostToDevice), "r128 init y2");
    }
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "r128 d_x");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "r128 h2d x");

    const bool ok1 = strata::poly::try_cuda_bf16_tc_decode_r128(
        d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st, d_scratch, scratch_floats,
        max_rows, narrow_min_rows);
    ck(cudaStreamSynchronize(st), "r128 sync 1");
    expect(ok1, "try_cuda_bf16_tc_decode_r128 launched (run 1)");

    std::vector<float> hy1, hy2;
    if (n_out1 > 0) {
        hy1.resize(y1_n + kCanary);
        ck(cudaMemcpy(hy1.data(), d_y1, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost), "r128 d2h y1");
        bool canary_ok = true;
        for (size_t i = 0; i < kCanary; ++i) {
            if (hy1[y1_n + i] != kCanaryVal) canary_ok = false;
        }
        expect(canary_ok, "r128 y1 trailing canary untouched (zero OOB writes)");
        const ParityStats p = compute_ref_and_compare(hw1.data(), hx.data(), hy1.data(), n_in, n_out1, rows);
        std::printf("[bf16_tc_r128] %4dx%-5d (+%5d) rows=%3d [y1]: bf16_max=%.3e f32_max=%.3e f32_rel=%.3e\n",
                    n_in, n_out1, n_out2, rows, p.max_abs_bf16, p.max_abs_f32, p.rel_l2_f32);
        expect(p.max_abs_bf16 < 1e-4 && p.rel_l2_bf16 < 1e-5, "r128 y1 matches BF16-input FP32-accum ref");
        expect(p.max_abs_f32 <= 5e-3 && p.rel_l2_f32 < 5e-3, "r128 y1 within <= 5e-3 of FP32 reference");
    }
    if (n_out2 > 0) {
        hy2.resize(y2_n + kCanary);
        ck(cudaMemcpy(hy2.data(), d_y2, hy2.size() * sizeof(float), cudaMemcpyDeviceToHost), "r128 d2h y2");
        bool canary_ok = true;
        for (size_t i = 0; i < kCanary; ++i) {
            if (hy2[y2_n + i] != kCanaryVal) canary_ok = false;
        }
        expect(canary_ok, "r128 y2 trailing canary untouched (zero OOB writes)");
        const ParityStats p = compute_ref_and_compare(hw2.data(), hx.data(), hy2.data(), n_in, n_out2, rows);
        std::printf("[bf16_tc_r128] %4dx%-5d (+%5d) rows=%3d [y2]: bf16_max=%.3e f32_max=%.3e f32_rel=%.3e\n",
                    n_in, n_out1, n_out2, rows, p.max_abs_bf16, p.max_abs_f32, p.rel_l2_f32);
        expect(p.max_abs_bf16 < 1e-4 && p.rel_l2_bf16 < 1e-5, "r128 y2 matches BF16-input FP32-accum ref");
        expect(p.max_abs_f32 <= 5e-3 && p.rel_l2_f32 < 5e-3, "r128 y2 within <= 5e-3 of FP32 reference");
    }

    // Deterministic repeatability: second launch must be bitwise identical (zero atomicAdd).
    if (n_out1 > 0) ck(cudaMemsetAsync(d_y1, 0, y1_n * sizeof(float), st), "r128 zero y1");
    if (n_out2 > 0) ck(cudaMemsetAsync(d_y2, 0, y2_n * sizeof(float), st), "r128 zero y2");
    const bool ok2 = strata::poly::try_cuda_bf16_tc_decode_r128(
        d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st, d_scratch, scratch_floats,
        max_rows, narrow_min_rows);
    ck(cudaStreamSynchronize(st), "r128 sync 2");
    expect(ok2, "try_cuda_bf16_tc_decode_r128 launched (run 2)");
    bool det_exact = true;
    if (n_out1 > 0) {
        std::vector<float> r2(y1_n);
        ck(cudaMemcpy(r2.data(), d_y1, y1_n * sizeof(float), cudaMemcpyDeviceToHost), "r128 d2h r2 y1");
        if (std::memcmp(r2.data(), hy1.data(), y1_n * sizeof(float)) != 0) det_exact = false;
    }
    if (n_out2 > 0) {
        std::vector<float> r2(y2_n);
        ck(cudaMemcpy(r2.data(), d_y2, y2_n * sizeof(float), cudaMemcpyDeviceToHost), "r128 d2h r2 y2");
        if (std::memcmp(r2.data(), hy2.data(), y2_n * sizeof(float)) != 0) det_exact = false;
    }
    expect(det_exact, "r128 repeated calls are bitwise identical (100% deterministic)");

    if (check_graph) {
        if (n_out1 > 0) ck(cudaMemsetAsync(d_y1, 0, y1_n * sizeof(float), st), "r128 graph zero y1");
        if (n_out2 > 0) ck(cudaMemsetAsync(d_y2, 0, y2_n * sizeof(float), st), "r128 graph zero y2");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "r128 begin capture");
        const bool g_ok = strata::poly::try_cuda_bf16_tc_decode_r128(
            d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st, d_scratch, scratch_floats,
            max_rows, narrow_min_rows);
        ck(cudaStreamEndCapture(st, &graph), "r128 end capture");
        expect(g_ok, "try_cuda_bf16_tc_decode_r128 captured in CUDA Graph");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "r128 instantiate graph");
        ck(cudaGraphLaunch(exec, st), "r128 launch graph");
        ck(cudaStreamSynchronize(st), "r128 sync graph");
        bool exact = true;
        if (n_out1 > 0) {
            std::vector<float> gy1(y1_n);
            ck(cudaMemcpy(gy1.data(), d_y1, y1_n * sizeof(float), cudaMemcpyDeviceToHost), "r128 d2h gy1");
            if (std::memcmp(gy1.data(), hy1.data(), y1_n * sizeof(float)) != 0) exact = false;
        }
        if (n_out2 > 0) {
            std::vector<float> gy2(y2_n);
            ck(cudaMemcpy(gy2.data(), d_y2, y2_n * sizeof(float), cudaMemcpyDeviceToHost), "r128 d2h gy2");
            if (std::memcmp(gy2.data(), hy2.data(), y2_n * sizeof(float)) != 0) exact = false;
        }
        std::printf("[bf16_tc_r128] %4dx%-5d (+%5d) rows=%3d CUDA Graph replay: %s\n",
                    n_in, n_out1, n_out2, rows, exact ? "BIT-EXACT" : "DIFF");
        expect(exact, "r128 CUDA Graph replay matches eager bit-for-bit");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    if (d_w1) cudaFree(d_w1);
    if (d_w2) cudaFree(d_w2);
    if (d_y1) cudaFree(d_y1);
    if (d_y2) cudaFree(d_y2);
    cudaFree(d_x);
}

void run_cold_capture_test(cudaStream_t st) {
    // Capture a specialization (<64, 2>, rows=64) strictly BEFORE any eager launch of it, under
    // cudaStreamCaptureModeThreadLocal, verifying cuda_bf16_tc_decode_warm() pre-warmed all 4 kernels.
    const int n_in = 512;
    const int n_out = 1024;
    const int rows = 64;
    std::mt19937 rng(9001u);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<uint16_t> hw(static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    std::vector<float> hx(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
    for (uint16_t& v : hw) v = f32_to_bf16_rne(dist(rng));
    for (float& v : hx) v = dist(rng);

    const size_t y_n = static_cast<size_t>(rows) * static_cast<size_t>(n_out);
    uint16_t* d_w = nullptr;
    float *d_x = nullptr, *d_y_graph = nullptr, *d_y_eager = nullptr;
    ck(cudaMalloc(&d_w, hw.size() * sizeof(uint16_t)), "cold w");
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "cold x");
    ck(cudaMalloc(&d_y_graph, y_n * sizeof(float)), "cold y_graph");
    ck(cudaMalloc(&d_y_eager, y_n * sizeof(float)), "cold y_eager");
    ck(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cold h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "cold h2d x");
    ck(cudaMemset(d_y_graph, 0, y_n * sizeof(float)), "cold zero y_graph");
    ck(cudaMemset(d_y_eager, 0, y_n * sizeof(float)), "cold zero y_eager");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cold begin capture");
    const bool g_ok =
        strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y_graph, nullptr, n_in, n_out, 0, rows, st);
    ck(cudaStreamEndCapture(st, &graph), "cold end capture");
    expect(g_ok, "cold-capture try_cuda_bf16_tc_decode captured under ThreadLocal");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "cold instantiate");
    ck(cudaGraphLaunch(exec, st), "cold launch");
    ck(cudaStreamSynchronize(st), "cold sync graph");

    const bool e_ok =
        strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y_eager, nullptr, n_in, n_out, 0, rows, st);
    ck(cudaStreamSynchronize(st), "cold sync eager");
    expect(e_ok, "cold-capture eager launch");

    std::vector<float> hy_graph(y_n), hy_eager(y_n);
    ck(cudaMemcpy(hy_graph.data(), d_y_graph, y_n * sizeof(float), cudaMemcpyDeviceToHost), "cold d2h graph");
    ck(cudaMemcpy(hy_eager.data(), d_y_eager, y_n * sizeof(float), cudaMemcpyDeviceToHost), "cold d2h eager");
    const bool exact = (std::memcmp(hy_graph.data(), hy_eager.data(), y_n * sizeof(float)) == 0);
    std::printf("[bf16_tc] cold-capture <64,2> ThreadLocal replay: %s\n", exact ? "BIT-EXACT" : "DIFF");
    expect(exact, "cold-capture ThreadLocal replay matches eager bit-for-bit");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y_graph);
    cudaFree(d_y_eager);
}

void run_reject_checks(cudaStream_t st) {
    uint16_t* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    ck(cudaMalloc(&d_w, static_cast<size_t>(2048) * 2048u * sizeof(uint16_t)), "rej w");
    ck(cudaMalloc(&d_x, static_cast<size_t>(65) * 2048u * sizeof(float)), "rej x");
    ck(cudaMalloc(&d_y, static_cast<size_t>(65) * 2048u * sizeof(float)), "rej y");

    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y, nullptr, 2048, 2048, 0, 7, st),
           "reject rows=7");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y, nullptr, 2048, 2048, 0, 65, st),
           "reject rows=65");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y, nullptr, 2048, 128, 0, 16, st),
           "reject narrow n_out=128");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y, nullptr, 2048, 257, 0, 16, st),
           "reject narrow n_out=257");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y, nullptr, 2048, 1023, 0, 16, st),
           "reject n_out=1023");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y, nullptr, 448, 2048, 0, 16, st),
           "reject n_in=448");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, d_y, nullptr, 520, 2048, 0, 16, st),
           "reject non-64-aligned n_in=520");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w + 1, nullptr, d_x, d_y, nullptr, 2048, 2048, 0, 16, st),
           "reject misaligned w1");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x + 1, d_y, nullptr, 2048, 2048, 0, 16, st),
           "reject misaligned x");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, nullptr, d_x, nullptr, nullptr, 2048, 2048, 0, 16, st),
           "reject null y1");
    expect(!strata::poly::try_cuda_bf16_tc_decode(d_w, d_w, d_x, d_y, nullptr, 2048, 1024, 1024, 16, st),
           "reject null y2");

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
}

void run_cold_l2_bench(int n_in, int n_out1, int n_out2, int rows, cudaStream_t st) {
    // Rotate across >= 256 MiB of weight slots so even 128 MiB L2 caches stay cold across timed launches.
    const size_t w1_elems = static_cast<size_t>(n_out1) * static_cast<size_t>(n_in);
    const size_t w2_elems = static_cast<size_t>(n_out2) * static_cast<size_t>(n_in);
    const size_t slot_bytes = (w1_elems + w2_elems) * sizeof(uint16_t);
    constexpr size_t kMinSlabBytes = size_t(256) << 20;
    const int n_slots = std::max(4, static_cast<int>((kMinSlabBytes + slot_bytes - 1u) / slot_bytes));
    const size_t x_bytes = static_cast<size_t>(rows) * static_cast<size_t>(n_in) * sizeof(float);
    const size_t y1_bytes = static_cast<size_t>(rows) * static_cast<size_t>(n_out1) * sizeof(float);
    const size_t y2_bytes = static_cast<size_t>(rows) * static_cast<size_t>(n_out2) * sizeof(float);

    uint16_t* d_slab = nullptr;
    float *d_x = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    ck(cudaMalloc(&d_slab, static_cast<size_t>(n_slots) * slot_bytes), "bench slab");
    ck(cudaMemset(d_slab, 0x3c, static_cast<size_t>(n_slots) * slot_bytes), "bench slab init");
    ck(cudaMalloc(&d_x, x_bytes), "bench x");
    ck(cudaMemset(d_x, 0x3c, x_bytes), "bench x init");
    ck(cudaMalloc(&d_y1, y1_bytes), "bench y1");
    if (n_out2 > 0) ck(cudaMalloc(&d_y2, y2_bytes), "bench y2");

    auto slot_w1 = [&](int s) -> const uint16_t* {
        return d_slab + static_cast<size_t>(s) * (w1_elems + w2_elems);
    };
    auto slot_w2 = [&](int s) -> const uint16_t* {
        return n_out2 > 0 ? (slot_w1(s) + w1_elems) : nullptr;
    };

    constexpr int kWarm = 8;
    constexpr int kIters = 64;
    cudaEvent_t t0 = nullptr, t1 = nullptr;
    ck(cudaEventCreate(&t0), "ev t0");
    ck(cudaEventCreate(&t1), "ev t1");

    for (int i = 0; i < kWarm; ++i) {
        const int s = i % n_slots;
        if (n_out2 > 0) {
            strata::poly::gemv_pair(1, slot_w1(s), slot_w2(s), d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
        } else {
            strata::poly::gemv_bf16(slot_w1(s), d_x, d_y1, n_in, n_out1, n_out1, rows, st);
        }
    }
    ck(cudaStreamSynchronize(st), "bench base warm");
    ck(cudaEventRecord(t0, st), "base t0");
    for (int i = 0; i < kIters; ++i) {
        const int s = i % n_slots;
        if (n_out2 > 0) {
            strata::poly::gemv_pair(1, slot_w1(s), slot_w2(s), d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
        } else {
            strata::poly::gemv_bf16(slot_w1(s), d_x, d_y1, n_in, n_out1, n_out1, rows, st);
        }
    }
    ck(cudaEventRecord(t1, st), "base t1");
    ck(cudaEventSynchronize(t1), "base sync");
    float base_ms = 0.0f;
    ck(cudaEventElapsedTime(&base_ms, t0, t1), "base elapsed");

    for (int i = 0; i < kWarm; ++i) {
        const int s = i % n_slots;
        strata::poly::try_cuda_bf16_tc_decode(slot_w1(s), slot_w2(s), d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
    }
    ck(cudaStreamSynchronize(st), "bench tc warm");
    ck(cudaEventRecord(t0, st), "tc t0");
    for (int i = 0; i < kIters; ++i) {
        const int s = i % n_slots;
        strata::poly::try_cuda_bf16_tc_decode(slot_w1(s), slot_w2(s), d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
    }
    ck(cudaEventRecord(t1, st), "tc t1");
    ck(cudaEventSynchronize(t1), "tc sync");
    float tc_ms = 0.0f;
    ck(cudaEventElapsedTime(&tc_ms, t0, t1), "tc elapsed");

    const double base_us = (static_cast<double>(base_ms) * 1e3) / kIters;
    const double tc_us = (static_cast<double>(tc_ms) * 1e3) / kIters;
    const double total_bytes = static_cast<double>(slot_bytes + x_bytes + y1_bytes + y2_bytes);
    const double tc_gbs = (total_bytes / (tc_us * 1e-6)) / 1e9;
    std::printf("[bench] %4dx%-5d (+%5d) rows=%2d (slots=%2d): base=%7.2f us  tc=%6.2f us  (%4.2fx, %7.1f GB/s)\n",
                n_in, n_out1, n_out2, rows, n_slots, base_us, tc_us, base_us / tc_us, tc_gbs);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(d_slab);
    cudaFree(d_x);
    cudaFree(d_y1);
    if (d_y2) cudaFree(d_y2);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("bf16_tc_decode_test: no CUDA device, skipping\n");
        return 77;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess || major < 8) {
        std::printf("bf16_tc_decode_test: compute capability %d < 8, skipping\n", major);
        return 77;
    }
    ck(cudaSetDevice(0), "setDevice");

    // Verify compiled binary SM80+ readiness (skips cleanly if built without SM80+ PTX/SASS).
    strata::poly::cuda_bf16_tc_decode_override(1);
    if (!strata::poly::cuda_bf16_tc_decode_enabled()) {
        strata::poly::cuda_bf16_tc_decode_override(-1);
        std::printf("bf16_tc_decode_test: binary lacks SM80+ bf16_tc_decode kernel, skipping\n");
        return 77;
    }
    strata::poly::cuda_bf16_tc_decode_warm();

    // Verify override & env gating on SM80+.
    constexpr const char* kEnvName = "STRATA_POLY_CUDA_BF16_TC_DECODE";
    const char* raw_env = std::getenv(kEnvName);
    const bool env_expected = strata::poly::parse_cuda_bf16_tc_decode_env(raw_env);
    strata::poly::cuda_bf16_tc_decode_override(-1);
    expect(strata::poly::cuda_bf16_tc_decode_enabled() == env_expected, "default enabled matches env");
    strata::poly::cuda_bf16_tc_decode_override(1);
    expect(strata::poly::cuda_bf16_tc_decode_enabled(), "override(1) enables on SM80+");
    strata::poly::cuda_bf16_tc_decode_override(0);
    expect(!strata::poly::cuda_bf16_tc_decode_enabled(), "override(0) disables");
    strata::poly::cuda_bf16_tc_decode_override(-1);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "create stream");

    run_cold_capture_test(st);
    run_reject_checks(st);

    // All 4 tile regimes: rows = 8, 9, 15, 16, 17, 31, 32, 33, 63, 64.
    const int all_rows[] = {8, 9, 15, 16, 17, 31, 32, 33, 63, 64};
    for (int r : all_rows) {
        const bool graph = (r == 8 || r == 16 || r == 32 || r == 64);
        run_parity_case(512, 1024, 0, r, st, graph);
    }

    // Wide dense shapes (n_in = 2048, 4096).
    for (int r : {8, 16, 32, 64}) {
        run_parity_case(2048, 2048, 0, r, st, false);
        run_parity_case(4096, 2048, 0, r, st, r == 16);
    }
    run_parity_case(2048, 10240, 0, 16, st, false);
    run_parity_case(2048, 10240, 0, 32, st, false);

    // Non-multiple-of-16 n_out tails + asymmetric warp-split-K (n_in = 576 = 9 * 64).
    for (int r : {9, 17, 33, 63}) {
        run_parity_case(512, 1025, 0, r, st, false);
        run_parity_case(2048, 2051, 0, r, st, false);
    }
    run_parity_case(576, 1025, 0, 16, st, true);
    run_parity_case(576, 1025, 0, 64, st, true);

    // Paired matrices (exact 1024 threshold, wide 2048+2048, non-multiple-of-16 1025+2051) + reverse single.
    for (int r : {8, 15, 31, 63}) {
        run_parity_case(512, 512, 512, r, st, false);
    }
    for (int r : {8, 16, 32, 64}) {
        run_parity_case(2048, 2048, 2048, r, st, r == 16 || r == 64);
    }
    for (int r : {9, 16, 33, 64}) {
        run_parity_case(2048, 1025, 2051, r, st, r == 33);
    }
    run_parity_case(2048, 0, 1024, 16, st, true);

    // Part 1: Deterministic Split-K & R<=128 BF16 TC Decode (STRATA_POLY_CUDA_BF16_TC_R128=1)
    {
        constexpr const char* kR128Env = "STRATA_POLY_CUDA_BF16_TC_R128";
        const char* r128_raw = std::getenv(kR128Env);
        const bool r128_expected = strata::poly::parse_cuda_bf16_tc_r128_env(r128_raw);
        strata::poly::cuda_bf16_tc_r128_override(-1);
        expect(strata::poly::cuda_bf16_tc_r128_enabled() == r128_expected, "r128 default enabled matches env");
        strata::poly::cuda_bf16_tc_r128_override(1);
        expect(strata::poly::cuda_bf16_tc_r128_enabled(), "r128 override(1) enables on SM80+");
        strata::poly::cuda_bf16_tc_r128_warm();

        float* d_r128_scratch = nullptr;
        const size_t r128_scratch_floats = strata::poly::kBf16TcR128ScratchFloats;
        ck(cudaMalloc(&d_r128_scratch, r128_scratch_floats * sizeof(float)), "r128 caller scratch");

        // Narrow shapes must decline below kBf16TcR128NarrowMinRows (32) so low-R narrow stays on fast GEMV.
        {
            uint16_t* d_nw = nullptr;
            float *d_nx = nullptr, *d_ny = nullptr;
            ck(cudaMalloc(&d_nw, static_cast<size_t>(256) * 2048u * sizeof(uint16_t)), "r128 narrow rej w");
            ck(cudaMalloc(&d_nx, static_cast<size_t>(32) * 2048u * sizeof(float)), "r128 narrow rej x");
            ck(cudaMalloc(&d_ny, static_cast<size_t>(32) * 256u * sizeof(float)), "r128 narrow rej y");
            for (int r : {15, 16, 24, 31}) {
                expect(!strata::poly::try_cuda_bf16_tc_decode_r128(
                           d_nw, nullptr, d_nx, d_ny, nullptr, 2048, 32, 0, r, st,
                           d_r128_scratch, r128_scratch_floats),
                       "r128 rejects narrow n_out=32 for rows < 32");
                expect(!strata::poly::try_cuda_bf16_tc_decode_r128(
                           d_nw, d_nw, d_nx, d_ny, d_ny, 2048, 256, 1, r, st,
                           d_r128_scratch, r128_scratch_floats),
                       "r128 rejects narrow paired 256+1 for rows < 32");
            }
            cudaFree(d_nw);
            cudaFree(d_nx);
            cudaFree(d_ny);
        }

        // Narrow single & paired shapes (qsa_idx=16, gdn_alpha/beta=32, moe_router=256, 512) at rows = 32, 64, 94, 104, 128.
        for (int r : {32, 64, 94, 104, 128}) {
            run_r128_parity_case(2048, 16, 0, r, st, d_r128_scratch, r128_scratch_floats, r == 32 || r == 104);
            run_r128_parity_case(2048, 32, 0, r, st, d_r128_scratch, r128_scratch_floats, r == 128);
            run_r128_parity_case(2048, 256, 0, r, st, d_r128_scratch, r128_scratch_floats, r == 104);
            run_r128_parity_case(2048, 512, 0, r, st, d_r128_scratch, r128_scratch_floats, r == 64 || r == 128);
            run_r128_parity_case(2048, 32, 32, r, st, d_r128_scratch, r128_scratch_floats, r == 104 || r == 128);
            run_r128_parity_case(2048, 256, 1, r, st, d_r128_scratch, r128_scratch_floats, r == 104);
            run_r128_parity_case(2048, 256, 256, r, st, d_r128_scratch, r128_scratch_floats, r == 64 || r == 128);
        }
        // Wide single & paired shapes (2048, 2048+2048) remain active from rows = 8..128.
        for (int r : {8, 16, 32, 64, 94, 104, 128}) {
            run_r128_parity_case(2048, 2048, 0, r, st, d_r128_scratch, r128_scratch_floats, r == 16 || r == 94 || r == 128);
            run_r128_parity_case(2048, 2048, 2048, r, st, d_r128_scratch, r128_scratch_floats, r == 16 || r == 104 || r == 128);
        }
        // SPLIT_K=4 path (n_in=512, divisible by 512 but not 1024) + SPLIT_K=1 short-K path (n_in=128, 576) + tails.
        run_r128_parity_case(512, 32, 32, 104, st, d_r128_scratch, r128_scratch_floats, true);
        run_r128_parity_case(512, 256, 0, 128, st, d_r128_scratch, r128_scratch_floats, true);
        run_r128_parity_case(128, 32, 0, 64, st, d_r128_scratch, r128_scratch_floats, false);
        run_r128_parity_case(576, 33, 17, 94, st, d_r128_scratch, r128_scratch_floats, true);
        // Nullptr / undersized scratch fallback -> SPLIT_K=1 deterministic path (zero shared global scratch).
        run_r128_parity_case(2048, 32, 32, 104, st, nullptr, 0, true);
        run_r128_parity_case(2048, 256, 0, 128, st, d_r128_scratch, 1024, true);

        // Wide Batch-MTP R<=256 extension (0 B extra scratch) + narrow_min_rows=32 guard.
        expect(!strata::poly::cuda_bf16_tc_r128_fit(d_r128_scratch, nullptr, d_r128_scratch, 2048, 256, 0, 24, 256, 32),
               "narrow_min_rows=32 rejects narrow R=24");
        expect(strata::poly::cuda_bf16_tc_r128_fit(d_r128_scratch, nullptr, d_r128_scratch, 2048, 2048, 0, 24, 256, 32),
               "narrow_min_rows=32 allows wide R=24");
        expect(!strata::poly::cuda_bf16_tc_r128_fit(d_r128_scratch, nullptr, d_r128_scratch, 2048, 2048, 0, 257, 512, 32),
               "max_rows clamps at 256");
        for (int r : {192, 256}) {
            run_r128_parity_case(2048, 256, 1, r, st, d_r128_scratch, r128_scratch_floats, true, 256, 32);
            run_r128_parity_case(2048, 32, 32, r, st, d_r128_scratch, r128_scratch_floats, r == 256, 256, 32);
            run_r128_parity_case(2048, 2048, 2048, r, st, d_r128_scratch, r128_scratch_floats, r == 256, 256, 32);
        }
        // R=192..256 Split-K=8 narrow projections (total_b=16 -> 64, total_b=22 -> 88, total_b=40 @ R=192 -> 120 < 128).
        run_r128_parity_case(2048, 256, 0, 256, st, d_r128_scratch, r128_scratch_floats, true, 256, 32);
        run_r128_parity_case(2048, 352, 0, 256, st, d_r128_scratch, r128_scratch_floats, true, 256, 32);
        run_r128_parity_case(2048, 640, 0, 192, st, d_r128_scratch, r128_scratch_floats, true, 256, 32);

        cudaFree(d_r128_scratch);

        strata::poly::cuda_bf16_tc_r128_override(0);
        expect(!strata::poly::cuda_bf16_tc_r128_enabled(), "r128 override(0) disables");
        strata::poly::cuda_bf16_tc_r128_override(-1);
    }

    if (do_bench) {
        std::printf("\n--- Cold-L2 Microbenchmark ---\n");
        for (int r : {8, 16, 32, 64}) {
            run_cold_l2_bench(4096, 2048, 0, r, st);
            run_cold_l2_bench(2048, 10240, 0, r, st);
            run_cold_l2_bench(2048, 8192, 0, r, st);
            run_cold_l2_bench(2048, 2048, 2048, r, st);
        }
    }

    cudaStreamDestroy(st);

    if (g_failed != 0) {
        std::fprintf(stderr, "bf16_tc_decode_test: %d/%d FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("bf16_tc_decode_test: %d/%d PASS\n", g_checks, g_checks);
    return 0;
}
