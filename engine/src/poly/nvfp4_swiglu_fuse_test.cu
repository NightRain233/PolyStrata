// src/poly/nvfp4_swiglu_fuse_test.cu - Bit-exact GPU parity test and microbenchmark for
// STRATA_POLY_NVFP4_SWIGLU_FUSE=1 (fused SwiGLU + clamp -> NVFP4-x2 activation quantization on Blackwell sm_120).
//
// Compares nvfp4_x2_swiglu_quantize() and Mmq::swiglu_nvfp4() bit-for-bit (0-ULP xq bytes + gs floats) against
// swiglu_clamp_rows() + nvfp4_x2_quantize() across n_ff = {256, 512, 1024, 2048}, rows = {1, 33, 257},
// limit = {inf, 7.0f}, uniform scales, per-expert ExpertScales (full & partial), and edge-case rows.
//
// usage: poly_nvfp4_swiglu_fuse_test [--bench]   (exit 0: PASS; 77: no sm_120 NVFP4 x2 support)
#include "mmq.hpp"
#include "nvfp4_x2.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace strata::poly;

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    if (!ck(cudaMalloc(&d, v.size() * sizeof(T)), "cudaMalloc")) return nullptr;
    if (!ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D")) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

enum class ScaleMode {
    UniformUnit,
    UniformCustom,
    PerExpertBoth,
    PerExpertGateOnly,
    PerExpertUpOnly,
};

const char* scale_mode_name(ScaleMode m) {
    switch (m) {
        case ScaleMode::UniformUnit: return "uniform(1,1)";
        case ScaleMode::UniformCustom: return "uniform(0.75,1.35)";
        case ScaleMode::PerExpertBoth: return "expert(g+u)";
        case ScaleMode::PerExpertGateOnly: return "expert(g)";
        case ScaleMode::PerExpertUpOnly: return "expert(u)";
    }
    return "?";
}

bool compare_xq(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got, int n_ff, int64_t rows,
                const char* label) {
    const size_t data_bytes = (size_t) rows * x2::row_bytes(n_ff);
    if (ref.size() != got.size() || ref.size() != x2::rows_bytes(rows, n_ff)) {
        std::fprintf(stderr, "FAIL [%s]: buffer size mismatch\n", label);
        return false;
    }
    if (std::memcmp(ref.data(), got.data(), data_bytes) != 0) {
        for (size_t i = 0; i < data_bytes; ++i) {
            if (ref[i] != got[i]) {
                const int64_t r = (int64_t) (i / x2::row_bytes(n_ff));
                const size_t off = i % x2::row_bytes(n_ff);
                std::fprintf(stderr, "FAIL [%s]: xq byte diff at row=%lld off=%zu ref=0x%02x got=0x%02x\n",
                             label, (long long) r, off, ref[i], got[i]);
                return false;
            }
        }
    }
    const float* ref_gs = reinterpret_cast<const float*>(ref.data() + data_bytes);
    const float* got_gs = reinterpret_cast<const float*>(got.data() + data_bytes);
    for (int64_t r = 0; r < rows; ++r) {
        if (std::isnan(ref_gs[r]) && std::isnan(got_gs[r])) continue;
        uint32_t rb = 0, gb = 0;
        std::memcpy(&rb, &ref_gs[r], sizeof(rb));
        std::memcpy(&gb, &got_gs[r], sizeof(gb));
        if (rb != gb) {
            std::fprintf(stderr, "FAIL [%s]: gs[%lld] bits diff ref=%.9g (0x%08x) got=%.9g (0x%08x)\n",
                         label, (long long) r, ref_gs[r], rb, got_gs[r], gb);
            return false;
        }
    }
    return true;
}

bool check_case(int n_ff, int64_t rows, float limit, ScaleMode mode, std::mt19937& rng) {
    constexpr int kExperts = 16;
    std::normal_distribution<float> normal(0.0f, 3.0f);
    std::uniform_real_distribution<float> sc_dist(0.15f, 2.5f);

    std::vector<float> h_gu((size_t) rows * (size_t) (2 * n_ff));
    for (int64_t r = 0; r < rows; ++r) {
        const float row_mag = (r % 11 == 0) ? 0.05f : (r % 7 == 0 ? 12.0f : 1.0f);
        float* g = h_gu.data() + (size_t) r * (size_t) (2 * n_ff);
        float* u = g + n_ff;
        for (int c = 0; c < n_ff; ++c) {
            const float outlier = (c % 97 == 0) ? 15.0f : 1.0f;
            g[c] = normal(rng) * row_mag * outlier;
            u[c] = normal(rng) * row_mag * outlier;
        }
    }

    std::vector<int32_t> h_ex((size_t) rows, 0);
    std::vector<float> h_gs(kExperts), h_us(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        h_gs[e] = sc_dist(rng);
        h_us[e] = sc_dist(rng);
    }
    if (mode == ScaleMode::UniformCustom) {
        std::fill(h_gs.begin(), h_gs.end(), 0.75f);
        std::fill(h_us.begin(), h_us.end(), 1.35f);
    }
    for (int64_t r = 0; r < rows; ++r) h_ex[(size_t) r] = (int32_t) ((r * 5 + 3) % kExperts);

    float* d_gu = upload(h_gu);
    int32_t* d_ex = upload(h_ex);
    float* d_gs = upload(h_gs);
    float* d_us = upload(h_us);
    float* d_hx = nullptr;
    uint8_t* d_xq_ref = nullptr;
    uint8_t* d_xq_got = nullptr;
    const size_t xq_bytes = x2::rows_bytes(rows, n_ff);

    bool ok = d_gu && d_ex && d_gs && d_us &&
              ck(cudaMalloc(&d_hx, (size_t) rows * (size_t) n_ff * sizeof(float)), "malloc hx") &&
              ck(cudaMalloc(&d_xq_ref, xq_bytes), "malloc xq_ref") &&
              ck(cudaMalloc(&d_xq_got, xq_bytes), "malloc xq_got");

    if (ok) {
        // Pre-poison output buffers so any uninitialized byte triggers a diff.
        cudaMemset(d_xq_ref, 0xA5, xq_bytes);
        cudaMemset(d_xq_got, 0x5A, xq_bytes);

        ExpertScales es{};
        float g_scale = 1.0f, u_scale = 1.0f;
        const int32_t* fuse_ids = nullptr;
        const float* fuse_gs = nullptr;
        const float* fuse_us = nullptr;
        switch (mode) {
            case ScaleMode::UniformUnit:
                break;
            case ScaleMode::UniformCustom:
                es.gate = d_gs;
                es.up = d_us;
                es.ids = d_ex;
                g_scale = 0.75f;
                u_scale = 1.35f;
                break;
            case ScaleMode::PerExpertBoth:
                es.gate = d_gs;
                es.up = d_us;
                es.ids = d_ex;
                fuse_ids = d_ex;
                fuse_gs = d_gs;
                fuse_us = d_us;
                break;
            case ScaleMode::PerExpertGateOnly:
                es.gate = d_gs;
                es.ids = d_ex;
                fuse_ids = d_ex;
                fuse_gs = d_gs;
                break;
            case ScaleMode::PerExpertUpOnly:
                es.up = d_us;
                es.ids = d_ex;
                fuse_ids = d_ex;
                fuse_us = d_us;
                break;
        }

        const ExpertScales* es_ptr = (es.gate || es.up) ? &es : nullptr;
        swiglu_clamp_rows(d_gu, d_hx, n_ff, (int) rows, limit, nullptr, es_ptr);
        nvfp4_x2_quantize(d_hx, nullptr, d_xq_ref, n_ff, n_ff, rows, nullptr);
        nvfp4_x2_swiglu_quantize(d_gu, d_xq_got, n_ff, rows, limit, g_scale, u_scale, fuse_ids, fuse_gs, fuse_us,
                                 nullptr);
        ok = ck(cudaDeviceSynchronize(), "sync");

        std::vector<uint8_t> h_ref(xq_bytes), h_got(xq_bytes);
        ok = ok && ck(cudaMemcpy(h_ref.data(), d_xq_ref, xq_bytes, cudaMemcpyDeviceToHost), "D2H ref") &&
             ck(cudaMemcpy(h_got.data(), d_xq_got, xq_bytes, cudaMemcpyDeviceToHost), "D2H got");

        char label[128];
        std::snprintf(label, sizeof(label), "n_ff=%d rows=%lld limit=%s %s", n_ff, (long long) rows,
                      std::isinf(limit) ? "inf" : "7.0", scale_mode_name(mode));
        if (ok) ok = compare_xq(h_ref, h_got, n_ff, rows, label);

        // Verify non-trivial output (row scales are not all zero).
        if (ok) {
            const float* gs = reinterpret_cast<const float*>(h_got.data() + (size_t) rows * x2::row_bytes(n_ff));
            double sum_gs = 0.0;
            for (int64_t r = 0; r < rows; ++r) sum_gs += std::fabs(gs[r]);
            if (!(sum_gs > 0.0)) {
                std::fprintf(stderr, "FAIL [%s]: all row scales are zero\n", label);
                ok = false;
            }
        }

        // Also check Mmq::swiglu_nvfp4 wrapper on representative cases.
        if (ok && rows == 33 && (mode == ScaleMode::UniformUnit || mode == ScaleMode::PerExpertBoth)) {
            cudaMemset(d_xq_got, 0x3C, xq_bytes);
            const bool expect_mmq = Mmq::nvfp4(40 /* NVFP4 */, n_ff);
            const bool launched = Mmq::swiglu_nvfp4(d_gu, d_xq_got, 40 /* NVFP4 */, n_ff, rows, limit, g_scale,
                                                    u_scale, fuse_ids, fuse_gs, fuse_us, nullptr);
            if (launched != expect_mmq) {
                std::fprintf(stderr, "FAIL [%s]: Mmq::swiglu_nvfp4 returned %d expected %d\n", label, (int) launched,
                             (int) expect_mmq);
                ok = false;
            } else if (launched) {
                ok = ck(cudaDeviceSynchronize(), "sync mmq") &&
                     ck(cudaMemcpy(h_got.data(), d_xq_got, xq_bytes, cudaMemcpyDeviceToHost), "D2H mmq") &&
                     compare_xq(h_ref, h_got, n_ff, rows, "Mmq::swiglu_nvfp4");
            }
        }
    }

    for (void* p : {(void*) d_gu, (void*) d_ex, (void*) d_gs, (void*) d_us, (void*) d_hx, (void*) d_xq_ref,
                    (void*) d_xq_got}) {
        if (p) cudaFree(p);
    }
    return ok;
}

bool check_edge_cases(int n_ff) {
    constexpr int64_t kRows = 5;
    std::vector<float> h_gu((size_t) kRows * (size_t) (2 * n_ff), 0.0f);
    // Row 0: all zeros
    // Row 1: tiny sub-kTinyRow values
    for (int c = 0; c < n_ff; ++c) {
        h_gu[(size_t) (1 * 2 * n_ff + c)] = 1e-20f;
        h_gu[(size_t) (1 * 2 * n_ff + n_ff + c)] = 1e-20f;
    }
    // Row 2: large negative gate (-120 -> expf(120)=inf -> 0) and clamped positive extremes
    for (int c = 0; c < n_ff; ++c) {
        h_gu[(size_t) (2 * 2 * n_ff + c)] = (c % 2 == 0) ? -120.0f : 50.0f;
        h_gu[(size_t) (2 * 2 * n_ff + n_ff + c)] = (c % 3 == 0) ? -40.0f : 40.0f;
    }
    // Row 3: NaN in one channel
    h_gu[(size_t) (3 * 2 * n_ff + n_ff - 1)] = std::numeric_limits<float>::quiet_NaN();
    h_gu[(size_t) (3 * 2 * n_ff + n_ff + n_ff - 1)] = 1.0f;
    // Row 4: +Inf in one channel
    h_gu[(size_t) (4 * 2 * n_ff + 17)] = std::numeric_limits<float>::infinity();
    h_gu[(size_t) (4 * 2 * n_ff + n_ff + 17)] = 2.0f;

    float* d_gu = upload(h_gu);
    float* d_hx = nullptr;
    uint8_t* d_xq_ref = nullptr;
    uint8_t* d_xq_got = nullptr;
    const size_t xq_bytes = x2::rows_bytes(kRows, n_ff);
    bool ok = d_gu &&
              ck(cudaMalloc(&d_hx, (size_t) kRows * (size_t) n_ff * sizeof(float)), "malloc hx") &&
              ck(cudaMalloc(&d_xq_ref, xq_bytes), "malloc xq_ref") &&
              ck(cudaMalloc(&d_xq_got, xq_bytes), "malloc xq_got");

    if (ok) {
        for (float limit : {std::numeric_limits<float>::infinity(), 7.0f}) {
            cudaMemset(d_xq_ref, 0xCC, xq_bytes);
            cudaMemset(d_xq_got, 0x33, xq_bytes);
            swiglu_clamp_rows(d_gu, d_hx, n_ff, (int) kRows, limit, nullptr, nullptr);
            nvfp4_x2_quantize(d_hx, nullptr, d_xq_ref, n_ff, n_ff, kRows, nullptr);
            nvfp4_x2_swiglu_quantize(d_gu, d_xq_got, n_ff, kRows, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr,
                                     nullptr);
            ok = ck(cudaDeviceSynchronize(), "edge sync");
            std::vector<uint8_t> h_ref(xq_bytes), h_got(xq_bytes);
            ok = ok && ck(cudaMemcpy(h_ref.data(), d_xq_ref, xq_bytes, cudaMemcpyDeviceToHost), "edge D2H ref") &&
                 ck(cudaMemcpy(h_got.data(), d_xq_got, xq_bytes, cudaMemcpyDeviceToHost), "edge D2H got");
            char label[96];
            std::snprintf(label, sizeof(label), "edge n_ff=%d limit=%s", n_ff, std::isinf(limit) ? "inf" : "7.0");
            if (ok) ok = compare_xq(h_ref, h_got, n_ff, kRows, label);
            if (!ok) break;
        }
    }

    for (void* p : {(void*) d_gu, (void*) d_hx, (void*) d_xq_ref, (void*) d_xq_got}) {
        if (p) cudaFree(p);
    }
    return ok;
}

bool check_mmq_guardrails() {
    float* d_gu = nullptr;
    uint8_t* d_xq = nullptr;
    float* d_sc = nullptr;
    bool ok = ck(cudaMalloc(&d_gu, 512 * 2 * sizeof(float)), "malloc guard gu") &&
              ck(cudaMalloc(&d_xq, x2::rows_bytes(1, 512)), "malloc guard xq") &&
              ck(cudaMalloc(&d_sc, sizeof(float)), "malloc guard sc");
    if (ok) {
        // Non-NVFP4 type (Q8_0 = 8) must return false
        if (Mmq::swiglu_nvfp4(d_gu, d_xq, 8, 512, 1, 7.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr)) {
            std::fprintf(stderr, "FAIL: Mmq::swiglu_nvfp4 accepted Q8_0\n");
            ok = false;
        }
        // Invalid n_ff (not multiple of 128) must return false
        if (Mmq::swiglu_nvfp4(d_gu, d_xq, 40, 192, 1, 7.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr)) {
            std::fprintf(stderr, "FAIL: Mmq::swiglu_nvfp4 accepted n_ff=192\n");
            ok = false;
        }
        // rows <= 0 must return false
        if (Mmq::swiglu_nvfp4(d_gu, d_xq, 40, 512, 0, 7.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr)) {
            std::fprintf(stderr, "FAIL: Mmq::swiglu_nvfp4 accepted rows=0\n");
            ok = false;
        }
        // Per-expert scale pointer without ex_ids must return false
        if (Mmq::swiglu_nvfp4(d_gu, d_xq, 40, 512, 1, 7.0f, 1.0f, 1.0f, nullptr, d_sc, nullptr, nullptr)) {
            std::fprintf(stderr, "FAIL: Mmq::swiglu_nvfp4 accepted g_scales without ex_ids\n");
            ok = false;
        }
    }
    if (d_gu) cudaFree(d_gu);
    if (d_xq) cudaFree(d_xq);
    if (d_sc) cudaFree(d_sc);
    return ok;
}

void run_bench(std::mt19937& rng) {
    for (const auto [n_ff, rows] : std::vector<std::pair<int, int64_t>>{{512, 16384}, {1024, 8192}, {2048, 4096}}) {
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<float> h_gu((size_t) rows * (size_t) (2 * n_ff));
        for (float& v : h_gu) v = normal(rng);

        float* d_gu = upload(h_gu);
        float* d_hx = nullptr;
        uint8_t* d_xq = nullptr;
        cudaMalloc(&d_hx, (size_t) rows * (size_t) n_ff * sizeof(float));
        cudaMalloc(&d_xq, x2::rows_bytes(rows, n_ff));

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        constexpr int kWarm = 10, kIters = 50;
        const float inf = std::numeric_limits<float>::infinity();

        for (int i = 0; i < kWarm; ++i) {
            swiglu_clamp_rows(d_gu, d_hx, n_ff, (int) rows, inf, nullptr, nullptr);
            nvfp4_x2_quantize(d_hx, nullptr, d_xq, n_ff, n_ff, rows, nullptr);
        }
        cudaEventRecord(ev0);
        for (int i = 0; i < kIters; ++i) {
            swiglu_clamp_rows(d_gu, d_hx, n_ff, (int) rows, inf, nullptr, nullptr);
            nvfp4_x2_quantize(d_hx, nullptr, d_xq, n_ff, n_ff, rows, nullptr);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_unfused = 0.0f;
        cudaEventElapsedTime(&ms_unfused, ev0, ev1);
        ms_unfused /= kIters;

        for (int i = 0; i < kWarm; ++i) {
            nvfp4_x2_swiglu_quantize(d_gu, d_xq, n_ff, rows, inf, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr);
        }
        cudaEventRecord(ev0);
        for (int i = 0; i < kIters; ++i) {
            nvfp4_x2_swiglu_quantize(d_gu, d_xq, n_ff, rows, inf, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_fused = 0.0f;
        cudaEventElapsedTime(&ms_fused, ev0, ev1);
        ms_fused /= kIters;

        const double bytes_fused = (double) rows * (double) (2 * n_ff) * sizeof(float) + (double) x2::rows_bytes(rows, n_ff);
        std::printf("BENCH n_ff=%4d rows=%5lld: unfused=%.4f ms | fused=%.4f ms (%.2fx, %.1f GB/s)\n",
                    n_ff, (long long) rows, ms_unfused, ms_fused, ms_unfused / ms_fused,
                    bytes_fused / (ms_fused * 1e6));

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_gu);
        cudaFree(d_hx);
        cudaFree(d_xq);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0 || !nvfp4_x2_built()) {
        std::puts("poly_nvfp4_swiglu_fuse_test: no Blackwell sm_120 NVFP4 x2 support, skipped");
        return 77;
    }

    std::mt19937 rng(20261224);
    bool all_ok = true;
    const int n_ffs[] = {256, 512, 1024, 2048};
    const int64_t row_counts[] = {1, 33, 257};
    const float limits[] = {std::numeric_limits<float>::infinity(), 7.0f};
    const ScaleMode modes[] = {
        ScaleMode::UniformUnit,
        ScaleMode::UniformCustom,
        ScaleMode::PerExpertBoth,
        ScaleMode::PerExpertGateOnly,
        ScaleMode::PerExpertUpOnly,
    };

    int total_cases = 0;
    for (int n_ff : n_ffs) {
        for (int64_t rows : row_counts) {
            for (float limit : limits) {
                for (ScaleMode mode : modes) {
                    ++total_cases;
                    if (!check_case(n_ff, rows, limit, mode, rng)) all_ok = false;
                }
            }
        }
        if (!check_edge_cases(n_ff)) all_ok = false;
    }
    if (!check_mmq_guardrails()) all_ok = false;

    std::printf("poly_nvfp4_swiglu_fuse_test: %d matrix cases + 4 edge suites + guardrails: %s\n",
                total_cases, all_ok ? "PASS" : "FAIL");
    if (do_bench && all_ok) run_bench(rng);
    return all_ok ? 0 : 1;
}
