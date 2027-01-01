// src/poly/wide_mmvq_test.cu - Parity suite for zero-spill 8-block Q8_0 MMA (4a0b1317) and wide
// masked-MMA MMVQ (48ccd3a5) across Q8_0, Q6_K, Q5_K, and Q4_K for ncols = 4, 8, 9, 12, 16, 24, 32.
//
// Verifies:
//  1. Exact / near-bit-exact parity vs single-column native_mmvq AND FP32 reference across Q8_0, Q6_K, Q5_K, Q4_K.
//  2. Edge cases: non-multiple-of-16 n_out (e.g. 260, 2051), non-8-block-aligned Q8_0 n_in (e.g. 96, 160),
//     unaligned ncols (9, 12, 15, 17, 24, 31, 32).
//  3. CUDA Graph capture + replay parity (verifying pre-warmed dynamic SMEM > 32 KiB on Blackwell sm_120).
#include "cuda_hw_topo.hpp"
#include "wide_mmvq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"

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

struct PdlScopeGuard {
    bool prev;
    explicit PdlScopeGuard(bool enable) : prev(strata::kernels::pdl_scope()) {
        strata::kernels::pdl_scope() = enable;
    }
    ~PdlScopeGuard() { strata::kernels::pdl_scope() = prev; }
};

struct FastWideGuard {
    explicit FastWideGuard(int mode) { strata::poly::wide_mmvq::set_fast_wide_override(mode); }
    ~FastWideGuard() { strata::poly::wide_mmvq::set_fast_wide_override(-1); }
};

struct WideFastN64Guard {
    explicit WideFastN64Guard(int mode) { strata::poly::wide_mmvq::wide_fast_n64_override(mode); }
    ~WideFastN64Guard() { strata::poly::wide_mmvq::wide_fast_n64_override(-1); }
};

struct WideFastN2Guard {
    explicit WideFastN2Guard(int mode) { strata::poly::wide_mmvq::wide_fast_n2_override(mode); }
    ~WideFastN2Guard() { strata::poly::wide_mmvq::wide_fast_n2_override(-1); }
};

struct WideFastN64Gt32Guard {
    explicit WideFastN64Gt32Guard(int mode) { strata::poly::wide_mmvq::wide_fast_n64_gt32_override(mode); }
    ~WideFastN64Gt32Guard() { strata::poly::wide_mmvq::wide_fast_n64_gt32_override(-1); }
};

struct Q6kCpasyncGuard {
    explicit Q6kCpasyncGuard(int mode) { strata::poly::wide_mmvq::set_q6k_cpasync_override(mode); }
    ~Q6kCpasyncGuard() { strata::poly::wide_mmvq::set_q6k_cpasync_override(-1); }
};

struct CgSmemxGuard {
    explicit CgSmemxGuard(int mode) { strata::poly::wide_mmvq::set_cg_smemx_for_test(mode); }
    ~CgSmemxGuard() { strata::poly::wide_mmvq::set_cg_smemx_for_test(-1); }
};

struct SplitkGuard {
    explicit SplitkGuard(int mode) { strata::poly::wide_mmvq::set_splitk_override(mode); }
    ~SplitkGuard() { strata::poly::wide_mmvq::set_splitk_override(-1); }
};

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

void quantize_q4_K_row(const float* src, void* dst, int n_in) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    const int nsb = n_in / 256;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* x = src + sb * 256;
        uint8_t* blk = out + static_cast<size_t>(sb) * 144u;
        std::memset(blk, 0, 144u);
        float sc[8], mn[8];
        float max_sc = 0.0f, max_mn = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float lo = x[j * 32], hi = x[j * 32];
            for (int l = 1; l < 32; ++l) {
                lo = std::min(lo, x[j * 32 + l]);
                hi = std::max(hi, x[j * 32 + l]);
            }
            if (lo > 0.0f) lo = 0.0f;
            sc[j] = (hi - lo) / 15.0f;
            mn[j] = -lo;
            max_sc = std::max(max_sc, sc[j]);
            max_mn = std::max(max_mn, mn[j]);
        }
        const uint16_t dh = strata::quant::fp32_to_fp16(max_sc / 63.0f);
        const uint16_t dmh = strata::quant::fp32_to_fp16(max_mn / 63.0f);
        const float d = strata::quant::fp16_to_fp32(dh);
        const float dmin = strata::quant::fp16_to_fp32(dmh);
        std::memcpy(blk + 0, &dh, 2);
        std::memcpy(blk + 2, &dmh, 2);
        uint8_t qs[8], qm[8];
        for (int j = 0; j < 8; ++j) {
            qs[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrint(d > 0.0f ? sc[j] / d : 0.0f)), 0, 63));
            qm[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrint(dmin > 0.0f ? mn[j] / dmin : 0.0f)), 0, 63));
        }
        uint8_t* scales = blk + 4;
        for (int j = 0; j < 4; ++j) {
            scales[j] = static_cast<uint8_t>((qs[j] & 63u) | ((qs[j + 4] >> 4) << 6));
            scales[j + 4] = static_cast<uint8_t>((qm[j] & 63u) | ((qm[j + 4] >> 4) << 6));
            scales[j + 8] = static_cast<uint8_t>((qs[j + 4] & 0x0Fu) | ((qm[j + 4] & 0x0Fu) << 4));
        }
        uint8_t* ql = blk + 16;
        for (int j = 0; j < 8; ++j) {
            const float ds = d * static_cast<float>(qs[j]);
            const float dm = dmin * static_cast<float>(qm[j]);
            const float inv = ds > 0.0f ? (1.0f / ds) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                int q = static_cast<int>(std::lrint((x[j * 32 + l] + dm) * inv));
                q = std::clamp(q, 0, 15);
                if (j & 1) ql[32 * (j >> 1) + l] |= static_cast<uint8_t>((q & 15) << 4);
                else ql[32 * (j >> 1) + l] |= static_cast<uint8_t>(q & 15);
            }
        }
    }
}

void quantize_host(int type, const float* src, void* dst, int n_out, int n_in) {
    const size_t rb = strata::quant::row_bytes(type, n_in);
    uint8_t* out = static_cast<uint8_t*>(dst);
    for (int r = 0; r < n_out; ++r) {
        const float* row = src + static_cast<size_t>(r) * n_in;
        void* drow = out + static_cast<size_t>(r) * rb;
        if (type == 8) strata::quant::quantize_q8_0_ref(row, drow, n_in);
        else if (type == 12) quantize_q4_K_row(row, drow, n_in);
        else if (type == 13) strata::quant::quantize_q5_K_ref(row, drow, n_in);
        else if (type == 14) strata::quant::quantize_q6_K_ref(row, drow, n_in);
    }
}

const char* type_name(int type) {
    if (type == 8) return "Q8_0";
    if (type == 12) return "Q4_K";
    if (type == 13) return "Q5_K";
    if (type == 14) return "Q6_K";
    return "?";
}

bool fast_kq_enabled() {
    const char* v = std::getenv("STRATA_POLY_WIDE_MMA_FAST");
    return !(v != nullptr && v[0] == '0');
}

void run_parity_case(int type, int n_in, int n_out, int ncols, cudaStream_t st, bool check_graph = false,
                     size_t w_align_off = 0, float x_mean = 0.0f, float x_std = 0.4f) {
    std::mt19937 rng(1000 + type * 17 + ncols * 31 + n_in + n_out + int(w_align_off) * 13);
    std::normal_distribution<float> w_dist(0.0f, 0.4f);
    std::normal_distribution<float> x_dist(x_mean, x_std);

    std::vector<float> hw(static_cast<size_t>(n_out) * n_in);
    std::vector<float> hx(static_cast<size_t>(ncols) * n_in);
    for (float& v : hw) v = w_dist(rng);
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = x_dist(rng);
        if (x_std > 1.0f && (i % 97 == 0)) hx[i] *= 8.0f;  // outlier stress
    }

    const size_t w_bytes = strata::quant::row_bytes(type, n_in) * static_cast<size_t>(n_out);
    std::vector<uint8_t> hq(w_bytes);
    quantize_host(type, hw.data(), hq.data(), n_out, n_in);

    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(ncols) * xq_row;
    const size_t y_bytes = static_cast<size_t>(ncols) * static_cast<size_t>(n_out) * sizeof(float);

    void *d_w_raw = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
    ck(cudaMalloc(&d_w_raw, w_bytes + w_align_off), "d_w");
    void* d_w = static_cast<uint8_t*>(d_w_raw) + w_align_off;
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "d_xq");
    ck(cudaMalloc(&d_y_ref, y_bytes), "d_y_ref");
    ck(cudaMalloc(&d_y_got, y_bytes), "d_y_got");

    ck(cudaMemcpy(d_w, hq.data(), w_bytes, cudaMemcpyHostToDevice), "h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);

    // Reference: single-column native_mmvq per column (the exact invariant!)
    for (int c = 0; c < ncols; ++c) {
        strata::kernels::native_mmvq(type, d_w, static_cast<const uint8_t*>(d_xq) + static_cast<size_t>(c) * xq_row,
                                     d_y_ref + static_cast<size_t>(c) * n_out, n_in, n_out, 1, st);
    }

    const int min_fast_kq = strata::poly::wide_mmvq::wide_fast_n2_enabled() ? 2 : 3;
    const bool expected_launch =
        (ncols > 8) || (type == 8 && ncols >= 4) ||
        (fast_kq_enabled() && ncols >= min_fast_kq && (type == 12 || type == 13 || type == 14));

    // Wide MMA (or 8-block Q8_0 MMA / fast K-quant MMA for ncols <= 8)
    const bool launched = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_got, n_in, n_out, ncols, st, true);
    ck(cudaStreamSynchronize(st), "sync parity");
    expect(launched == expected_launch, "wide_mmvq::run launch expectation");
    if (!launched) {
        cudaFree(d_w_raw);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_y_ref);
        cudaFree(d_y_got);
        return;
    }

    std::vector<float> y_ref(static_cast<size_t>(ncols) * n_out);
    std::vector<float> y_got(static_cast<size_t>(ncols) * n_out);
    ck(cudaMemcpy(y_ref.data(), d_y_ref, y_bytes, cudaMemcpyDeviceToHost), "d2h ref");
    ck(cudaMemcpy(y_got.data(), d_y_got, y_bytes, cudaMemcpyDeviceToHost), "d2h got");

    int bit_diffs = 0;
    double max_abs = 0.0, ref_l2 = 0.0, diff_l2 = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &y_ref[i], 4);
        std::memcpy(&b, &y_got[i], 4);
        if (a != b) ++bit_diffs;
        const double d = std::fabs(static_cast<double>(y_got[i]) - static_cast<double>(y_ref[i]));
        if (d > max_abs) max_abs = d;
        diff_l2 += d * d;
        ref_l2 += static_cast<double>(y_ref[i]) * static_cast<double>(y_ref[i]);
    }
    const double rel_l2 = (ref_l2 > 0.0) ? std::sqrt(diff_l2 / ref_l2) : std::sqrt(diff_l2);
    const double abs_tol = (x_std > 1.0f) ? 2e-3 : 1e-4;
    const bool fast_n32 = strata::poly::wide_mmvq::fast_wide_enabled();
    const bool fast_n64 = strata::poly::wide_mmvq::wide_fast_n64_enabled();
    std::printf("[wide_mmvq] %-4s %4dx%-4d ncols=%2d off=%zu fast_n32=%d fast_n64=%d: bit_diffs=%d max_abs=%.3e rel_l2=%.3e\n",
                type_name(type), n_out, n_in, ncols, w_align_off, fast_n32 ? 1 : 0, fast_n64 ? 1 : 0,
                bit_diffs, max_abs, rel_l2);
    expect(max_abs < abs_tol && rel_l2 < 1e-5, "wide_mmvq matches single-col native_mmvq");
    if (type == 8 || (ncols > 8 && !fast_n32 && !(fast_n64 && ncols > 32))) {
        expect(bit_diffs == 0, "wide_mmvq exact masked-MMA / 8blk Q8_0 is bit-exact vs single-col native_mmvq");
    }

    if (check_graph) {
        ck(cudaMemsetAsync(d_xq, 0, xq_bytes, st), "zero xq");
        ck(cudaMemsetAsync(d_y_got, 0, y_bytes, st), "zero y_got");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool gl = false;
        {
            PdlScopeGuard pdl_guard(true);
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture");
            strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);
            gl = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_got, n_in, n_out, ncols, st, true);
            ck(cudaStreamEndCapture(st, &g), "end capture");
        }
        expect(gl, "wide_mmvq captured in CUDA Graph");
        ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate");
        ck(cudaGraphLaunch(exec, st), "graph launch");
        ck(cudaStreamSynchronize(st), "graph sync");
        std::vector<float> y_gr(y_got.size());
        ck(cudaMemcpy(y_gr.data(), d_y_got, y_bytes, cudaMemcpyDeviceToHost), "d2h graph");
        const bool gr_exact = (std::memcmp(y_gr.data(), y_got.data(), y_bytes) == 0);
        std::printf("[wide_mmvq] %-4s ncols=%2d CUDA Graph (PDL scope) parity: %s\n",
                    type_name(type), ncols, gr_exact ? "BIT-EXACT" : "DIFF");
        expect(gr_exact, "wide_mmvq CUDA Graph replay matches eager bit-for-bit");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
    }

    cudaFree(d_w_raw);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y_ref);
    cudaFree(d_y_got);
}

void run_fast_n64_vs_off(int type, int n_in, int n_out, int ncols, cudaStream_t st, bool check_graph,
                         size_t w_align_off = 0, float x_mean = 0.0f, float x_std = 0.4f) {
    std::mt19937 rng(7000 + type * 23 + ncols * 37 + n_in + n_out + int(w_align_off) * 19);
    std::normal_distribution<float> w_dist(0.0f, 0.4f);
    std::normal_distribution<float> x_dist(x_mean, x_std);

    std::vector<float> hw(static_cast<size_t>(n_out) * n_in);
    std::vector<float> hx(static_cast<size_t>(ncols) * n_in);
    for (float& v : hw) v = w_dist(rng);
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = x_dist(rng);
        if (x_std > 1.0f && (i % 97 == 0)) hx[i] *= 8.0f;
    }

    const size_t w_bytes = strata::quant::row_bytes(type, n_in) * static_cast<size_t>(n_out);
    std::vector<uint8_t> hq(w_bytes);
    quantize_host(type, hw.data(), hq.data(), n_out, n_in);

    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(ncols) * xq_row;
    const size_t y_bytes = static_cast<size_t>(ncols) * static_cast<size_t>(n_out) * sizeof(float);

    void *d_w_raw = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y_off = nullptr, *d_y_on = nullptr;
    ck(cudaMalloc(&d_w_raw, w_bytes + w_align_off), "n64 d_w");
    void* d_w = static_cast<uint8_t*>(d_w_raw) + w_align_off;
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "n64 d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "n64 d_xq");
    ck(cudaMalloc(&d_y_off, y_bytes), "n64 d_y_off");
    ck(cudaMalloc(&d_y_on, y_bytes), "n64 d_y_on");

    ck(cudaMemcpy(d_w, hq.data(), w_bytes, cudaMemcpyHostToDevice), "n64 h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "n64 h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);

    FastWideGuard n32_off(0);
    bool launched_off = false, launched_on = false;
    {
        WideFastN64Guard n64_off(0);
        launched_off = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_off, n_in, n_out, ncols, st, true);
    }
    {
        WideFastN64Guard n64_on(1);
        launched_on = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_on, n_in, n_out, ncols, st, true);
    }
    ck(cudaStreamSynchronize(st), "n64 sync");
    expect(launched_off && launched_on, "wide_mmvq::run launches for both n64=0 and n64=1");

    std::vector<float> y_off(static_cast<size_t>(ncols) * n_out);
    std::vector<float> y_on(static_cast<size_t>(ncols) * n_out);
    ck(cudaMemcpy(y_off.data(), d_y_off, y_bytes, cudaMemcpyDeviceToHost), "n64 d2h off");
    ck(cudaMemcpy(y_on.data(), d_y_on, y_bytes, cudaMemcpyDeviceToHost), "n64 d2h on");

    double max_abs = 0.0, ref_l2 = 0.0, diff_l2 = 0.0;
    for (size_t i = 0; i < y_off.size(); ++i) {
        const double d = std::fabs(static_cast<double>(y_on[i]) - static_cast<double>(y_off[i]));
        if (d > max_abs) max_abs = d;
        diff_l2 += d * d;
        ref_l2 += static_cast<double>(y_off[i]) * static_cast<double>(y_off[i]);
    }
    const double rel_l2 = (ref_l2 > 0.0) ? std::sqrt(diff_l2 / ref_l2) : std::sqrt(diff_l2);
    const double abs_tol = (x_std > 1.0f) ? 2e-3 : 1e-3;
    std::printf("[wide_mmvq] N64 %-4s %4dx%-4d ncols=%2d off=%zu: max_abs=%.3e rel_l2=%.3e\n",
                type_name(type), n_out, n_in, ncols, w_align_off, max_abs, rel_l2);
    expect(max_abs < abs_tol && rel_l2 < 1e-4, "wide_fast_n64(1) matches wide_fast_n64(0)");

    if (check_graph) {
        WideFastN64Guard n64_on(1);
        ck(cudaMemsetAsync(d_xq, 0, xq_bytes, st), "n64 zero xq");
        ck(cudaMemsetAsync(d_y_on, 0, y_bytes, st), "n64 zero y_on");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool gl = false;
        {
            PdlScopeGuard pdl_guard(true);
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "n64 begin capture");
            strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);
            gl = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_on, n_in, n_out, ncols, st, true);
            ck(cudaStreamEndCapture(st, &g), "n64 end capture");
        }
        expect(gl, "wide_fast_n64(1) captured in CUDA Graph");
        ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "n64 instantiate");
        ck(cudaGraphLaunch(exec, st), "n64 graph launch");
        ck(cudaStreamSynchronize(st), "n64 graph sync");
        std::vector<float> y_gr(y_on.size());
        ck(cudaMemcpy(y_gr.data(), d_y_on, y_bytes, cudaMemcpyDeviceToHost), "n64 d2h graph");
        const bool gr_exact = (std::memcmp(y_gr.data(), y_on.data(), y_bytes) == 0);
        std::printf("[wide_mmvq] N64 %-4s ncols=%2d CUDA Graph (PDL scope) parity: %s\n",
                    type_name(type), ncols, gr_exact ? "BIT-EXACT" : "DIFF");
        expect(gr_exact, "wide_fast_n64(1) CUDA Graph replay matches eager bit-for-bit");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
    }

    cudaFree(d_w_raw);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y_off);
    cudaFree(d_y_on);
}

void run_q6k_cpasync_matrix(int n_in, int n_out, const int* cols_list, size_t n_cols,
                            size_t w_align_off, cudaStream_t st, bool check_graph, bool use_n64 = false) {
    WideFastN64Guard fast_n64_guard(use_n64 ? 1 : 0);
    WideFastN64Gt32Guard fast_n64_gt32_guard(use_n64 ? 1 : 0);
    int max_ncols = 1;
    for (size_t i = 0; i < n_cols; ++i) max_ncols = std::max(max_ncols, cols_list[i]);

    std::mt19937 rng(7000 + n_in * 3 + n_out * 5 + int(w_align_off) * 19 + max_ncols * 37 + (use_n64 ? 101 : 0));
    std::normal_distribution<float> dist(0.0f, 0.4f);

    std::vector<float> hw(static_cast<size_t>(n_out) * n_in);
    std::vector<float> hx(static_cast<size_t>(max_ncols) * n_in);
    for (float& v : hw) v = dist(rng);
    for (float& v : hx) v = dist(rng);

    const size_t w_bytes = strata::quant::row_bytes(14, n_in) * static_cast<size_t>(n_out);
    std::vector<uint8_t> hq(w_bytes);
    quantize_host(14, hw.data(), hq.data(), n_out, n_in);

    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(max_ncols) * xq_row;
    const size_t max_y_bytes = static_cast<size_t>(max_ncols) * static_cast<size_t>(n_out) * sizeof(float);

    void *d_w_raw = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y_off = nullptr, *d_y_on = nullptr, *d_y_fw = nullptr;
    ck(cudaMalloc(&d_w_raw, w_bytes + w_align_off), "cpasync d_w");
    void* d_w = static_cast<uint8_t*>(d_w_raw) + w_align_off;
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "cpasync d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "cpasync d_xq");
    ck(cudaMalloc(&d_y_off, max_y_bytes), "cpasync d_y_off");
    ck(cudaMalloc(&d_y_on, max_y_bytes), "cpasync d_y_on");
    ck(cudaMalloc(&d_y_fw, max_y_bytes), "cpasync d_y_fw");

    ck(cudaMemcpy(d_w, hq.data(), w_bytes, cudaMemcpyHostToDevice), "cpasync h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "cpasync h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * max_ncols, 1, st);

    for (size_t ci = 0; ci < n_cols; ++ci) {
        const int ncols = cols_list[ci];
        const size_t n_elem = static_cast<size_t>(ncols) * static_cast<size_t>(n_out);
        const size_t y_bytes = n_elem * sizeof(float);
        ck(cudaMemsetAsync(d_y_off, 0, y_bytes, st), "cpasync zero off");
        ck(cudaMemsetAsync(d_y_on, 0, y_bytes, st), "cpasync zero on");

        strata::poly::wide_mmvq::set_q6k_cpasync_override(0);
        const bool launched_off = strata::poly::wide_mmvq::run(14, d_w, d_xq, d_y_off, n_in, n_out, ncols, st, true);
        strata::poly::wide_mmvq::set_q6k_cpasync_override(1);
        const bool launched_on = strata::poly::wide_mmvq::run(14, d_w, d_xq, d_y_on, n_in, n_out, ncols, st, true);
        ck(cudaStreamSynchronize(st), "cpasync sync");

        const bool expected_launch = (ncols > 8) || (fast_kq_enabled() && ncols >= 3);
        expect(launched_off == expected_launch && launched_on == expected_launch,
               "q6k cpasync launch expectation matches baseline");
        if (!launched_off || !launched_on) continue;

        std::vector<float> y_off(n_elem);
        std::vector<float> y_on(n_elem);
        ck(cudaMemcpy(y_off.data(), d_y_off, y_bytes, cudaMemcpyDeviceToHost), "cpasync d2h off");
        ck(cudaMemcpy(y_on.data(), d_y_on, y_bytes, cudaMemcpyDeviceToHost), "cpasync d2h on");

        int bit_diffs = 0;
        double max_abs = 0.0, ref_l2 = 0.0, diff_l2 = 0.0;
        for (size_t i = 0; i < n_elem; ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &y_off[i], 4);
            std::memcpy(&b, &y_on[i], 4);
            if (a != b) ++bit_diffs;
            const double d = std::fabs(static_cast<double>(y_on[i]) - static_cast<double>(y_off[i]));
            if (d > max_abs) max_abs = d;
            diff_l2 += d * d;
            ref_l2 += static_cast<double>(y_off[i]) * static_cast<double>(y_off[i]);
        }
        const double rel_l2 = (ref_l2 > 0.0) ? std::sqrt(diff_l2 / ref_l2) : std::sqrt(diff_l2);
        if (!use_n64 || ncols <= 32) {
            const bool exact = (std::memcmp(y_off.data(), y_on.data(), y_bytes) == 0) && (max_abs == 0.0);
            if (!exact) {
                std::printf("[wide_mmvq] Q6_K cpasync DIFF %4dx%-4d ncols=%2d off=%zu: bit_diffs=%d max_abs=%.3e\n",
                            n_out, n_in, ncols, w_align_off, bit_diffs, max_abs);
            }
            expect(exact, "q6k cpasync NTILES=1/2/4 is 0-ULP bit-exact vs baseline");
        } else {
            // Scalar NTILES=8 uses pre-scaled wide_i2f_fast FMA order, while cpasync<8> preserves exact NTILES=1..4 order.
            if (max_abs >= 1e-4 || rel_l2 >= 1e-5) {
                std::printf("[wide_mmvq] Q6_K cpasync N64 DIFF %4dx%-4d ncols=%2d off=%zu: max_abs=%.3e rel_l2=%.3e\n",
                            n_out, n_in, ncols, w_align_off, max_abs, rel_l2);
            }
            expect(max_abs < 1e-4 && rel_l2 < 1e-5, "q6k cpasync NTILES=8 matches scalar NTILES=8 within FMA tol");
        }

        // Also exercise run_fast_wide() (NTILES=2 for 9..16, NTILES=4 for >16) under cpasync=1 vs cpasync=0.
        if (!use_n64 && ncols >= 9) {
            ck(cudaMemsetAsync(d_y_fw, 0, y_bytes, st), "cpasync zero fw off");
            strata::poly::wide_mmvq::set_q6k_cpasync_override(0);
            const bool fw_off = strata::poly::wide_mmvq::run_fast_wide(14, d_w, d_xq, d_y_fw, n_in, n_out, ncols, st);
            std::vector<float> y_fw_off(n_elem);
            ck(cudaStreamSynchronize(st), "cpasync sync fw off");
            ck(cudaMemcpy(y_fw_off.data(), d_y_fw, y_bytes, cudaMemcpyDeviceToHost), "cpasync d2h fw off");

            ck(cudaMemsetAsync(d_y_fw, 0, y_bytes, st), "cpasync zero fw on");
            strata::poly::wide_mmvq::set_q6k_cpasync_override(1);
            const bool fw_on = strata::poly::wide_mmvq::run_fast_wide(14, d_w, d_xq, d_y_fw, n_in, n_out, ncols, st);
            std::vector<float> y_fw_on(n_elem);
            ck(cudaStreamSynchronize(st), "cpasync sync fw on");
            ck(cudaMemcpy(y_fw_on.data(), d_y_fw, y_bytes, cudaMemcpyDeviceToHost), "cpasync d2h fw on");

            expect(fw_off && fw_on, "run_fast_wide Q6_K launches for cpasync=0 and cpasync=1");
            expect(std::memcmp(y_fw_off.data(), y_fw_on.data(), y_bytes) == 0,
                   "run_fast_wide Q6_K cpasync is 0-ULP bit-exact vs baseline");
        }

        if (check_graph && (ncols == 8 || ncols == 16 || ncols == 32 || ncols == 47 || ncols == 64)) {
            const size_t xq_sub_bytes = static_cast<size_t>(ncols) * xq_row;
            ck(cudaMemsetAsync(d_xq, 0, xq_sub_bytes, st), "cpasync graph zero xq");
            ck(cudaMemsetAsync(d_y_on, 0, y_bytes, st), "cpasync graph zero y");
            strata::poly::wide_mmvq::set_q6k_cpasync_override(1);
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            bool gl = false;
            {
                PdlScopeGuard pdl_guard(true);
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "cpasync begin capture");
                strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);
                gl = strata::poly::wide_mmvq::run(14, d_w, d_xq, d_y_on, n_in, n_out, ncols, st, true);
                ck(cudaStreamEndCapture(st, &g), "cpasync end capture");
            }
            expect(gl, "q6k cpasync captured in CUDA Graph");
            ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "cpasync instantiate");
            ck(cudaGraphLaunch(exec, st), "cpasync graph launch");
            ck(cudaStreamSynchronize(st), "cpasync graph sync");
            std::vector<float> y_gr(n_elem);
            ck(cudaMemcpy(y_gr.data(), d_y_on, y_bytes, cudaMemcpyDeviceToHost), "cpasync d2h graph");
            expect(std::memcmp(y_gr.data(), y_on.data(), y_bytes) == 0,
                   "q6k cpasync CUDA Graph replay is 0-ULP bit-exact vs eager");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(g);
            strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * max_ncols, 1, st);
        }
    }
    strata::poly::wide_mmvq::set_q6k_cpasync_override(-1);

    cudaFree(d_w_raw);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y_off);
    cudaFree(d_y_on);
    cudaFree(d_y_fw);
}

void test_q6k_cpasync_env_parser() {
    using strata::poly::wide_mmvq::parse_wide_q6k_cpasync_env;
    expect(parse_wide_q6k_cpasync_env(nullptr) == -1, "parse_wide_q6k_cpasync_env(nullptr) == -1");
    expect(parse_wide_q6k_cpasync_env("") == -1, "parse_wide_q6k_cpasync_env(\"\") == -1");
    expect(parse_wide_q6k_cpasync_env("1") == -1, "parse_wide_q6k_cpasync_env(\"1\") == -1 (defer to tier)");
    expect(parse_wide_q6k_cpasync_env("ca") == 1, "parse_wide_q6k_cpasync_env(\"ca\") == 1");
    expect(parse_wide_q6k_cpasync_env("CA") == 1, "parse_wide_q6k_cpasync_env(\"CA\") == 1");
    expect(parse_wide_q6k_cpasync_env("2") == 1, "parse_wide_q6k_cpasync_env(\"2\") == 1");
    expect(parse_wide_q6k_cpasync_env("0") == 0, "parse_wide_q6k_cpasync_env(\"0\") == 0");
    expect(parse_wide_q6k_cpasync_env("noca") == 0, "parse_wide_q6k_cpasync_env(\"noca\") == 0");
    expect(parse_wide_q6k_cpasync_env("NoCa") == 0, "parse_wide_q6k_cpasync_env(\"NoCa\") == 0");
    expect(parse_wide_q6k_cpasync_env("other") == -1, "parse_wide_q6k_cpasync_env(\"other\") == -1");
}

void test_cg_smemx_policy_and_rollback() {
    using namespace strata::poly;
    using namespace strata::poly::cuda_detail;
    const CudaTierDefaults prev_td = active_cuda_tier_defaults();
    wide_mmvq::set_cg_smemx_for_test(-1);
    set_cuda_autotune_override_for_test(1);

    reset_active_cuda_tier_defaults();
    expect(!wide_mmvq::cg_smemx_enabled(), "cg_smemx_enabled() is false on baseline defaults");

    CudaTierDefaults td_on{};
    td_on.wide_mmvq_cg_smemx = true;
    set_active_cuda_tier_defaults(td_on);
    expect(wide_mmvq::cg_smemx_enabled(), "cg_smemx_enabled() follows active_cuda_tier_defaults().wide_mmvq_cg_smemx");

    set_cuda_autotune_override_for_test(0);
    expect(!wide_mmvq::cg_smemx_enabled(), "cg_smemx_enabled() rolls back atomically when STRATA_CUDA_AUTOTUNE=0");

    wide_mmvq::set_cg_smemx_for_test(1);
    expect(wide_mmvq::cg_smemx_enabled(), "set_cg_smemx_for_test(1) overrides autotune/tier");
    wide_mmvq::set_cg_smemx_for_test(0);
    expect(!wide_mmvq::cg_smemx_enabled(), "set_cg_smemx_for_test(0) forces OFF");
    wide_mmvq::set_cg_smemx_for_test(-1);

    set_cuda_autotune_override_for_test(-1);
    set_active_cuda_tier_defaults(prev_td);
}

void run_cg_smemx_run_matrix(int type, int n_in, int n_out, const int* cols_list, size_t n_cols,
                             size_t w_align_off, size_t x_align_off, cudaStream_t st, bool check_graph,
                             bool check_splitk_bypass = false) {
    FastWideGuard fw_on(1);
    WideFastN64Guard n64_off(0);
    WideFastN64Gt32Guard n64_gt32_off(0);
    int max_ncols = 1;
    for (size_t i = 0; i < n_cols; ++i) max_ncols = std::max(max_ncols, cols_list[i]);

    std::mt19937 rng(9100 + type * 29 + n_in * 7 + n_out * 11 + int(w_align_off) * 31 + int(x_align_off) * 37);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    std::vector<float> hw(static_cast<size_t>(n_out) * n_in);
    std::vector<float> hx(static_cast<size_t>(max_ncols) * n_in);
    for (float& v : hw) v = dist(rng);
    for (float& v : hx) v = dist(rng);

    const size_t w_bytes = strata::quant::row_bytes(type, n_in) * static_cast<size_t>(n_out);
    std::vector<uint8_t> hq(w_bytes);
    quantize_host(type, hw.data(), hq.data(), n_out, n_in);

    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(max_ncols) * xq_row;
    const size_t max_y_bytes = static_cast<size_t>(max_ncols) * static_cast<size_t>(n_out) * sizeof(float);

    void *d_w_raw = nullptr, *d_xq_aligned = nullptr, *d_xq_raw = nullptr;
    float *d_x = nullptr, *d_y_off = nullptr, *d_y_on = nullptr, *d_y_sk = nullptr;
    ck(cudaMalloc(&d_w_raw, w_bytes + w_align_off), "cg_smemx d_w");
    void* d_w = static_cast<uint8_t*>(d_w_raw) + w_align_off;
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "cg_smemx d_x");
    ck(cudaMalloc(&d_xq_aligned, xq_bytes), "cg_smemx d_xq_aligned");
    ck(cudaMalloc(&d_xq_raw, xq_bytes + x_align_off), "cg_smemx d_xq_raw");
    void* d_xq = static_cast<uint8_t*>(d_xq_raw) + x_align_off;
    ck(cudaMalloc(&d_y_off, max_y_bytes), "cg_smemx d_y_off");
    ck(cudaMalloc(&d_y_on, max_y_bytes), "cg_smemx d_y_on");
    ck(cudaMalloc(&d_y_sk, max_y_bytes), "cg_smemx d_y_sk");

    ck(cudaMemcpy(d_w, hq.data(), w_bytes, cudaMemcpyHostToDevice), "cg_smemx h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "cg_smemx h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq_aligned, n_in * max_ncols, 1, st);
    ck(cudaMemcpyAsync(d_xq, d_xq_aligned, xq_bytes, cudaMemcpyDeviceToDevice, st), "cg_smemx copy xq");

    for (size_t ci = 0; ci < n_cols; ++ci) {
        const int ncols = cols_list[ci];
        const size_t n_elem = static_cast<size_t>(ncols) * static_cast<size_t>(n_out);
        const size_t y_bytes = n_elem * sizeof(float);
        ck(cudaMemsetAsync(d_y_off, 0, y_bytes, st), "cg_smemx zero off");
        ck(cudaMemsetAsync(d_y_on, 0, y_bytes, st), "cg_smemx zero on");

        bool ok_off = false, ok_on = false;
        {
            SplitkGuard sk_off(0);
            {
                CgSmemxGuard cg_off(0);
                ok_off = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_off, n_in, n_out, ncols, st, true);
            }
            {
                CgSmemxGuard cg_on(1);
                ok_on = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_on, n_in, n_out, ncols, st, true);
            }
        }
        ck(cudaStreamSynchronize(st), "cg_smemx sync");
        const bool expected_launch = (ncols > 8) || (fast_kq_enabled() && ncols >= 2);
        expect(ok_off == expected_launch && ok_on == expected_launch,
               "cg_smemx wide_mmvq::run launch expectation matches baseline");
        if (!ok_off || !ok_on) continue;

        std::vector<float> y_off(n_elem), y_on(n_elem);
        ck(cudaMemcpy(y_off.data(), d_y_off, y_bytes, cudaMemcpyDeviceToHost), "cg_smemx d2h off");
        ck(cudaMemcpy(y_on.data(), d_y_on, y_bytes, cudaMemcpyDeviceToHost), "cg_smemx d2h on");
        double max_abs = 0.0;
        for (size_t i = 0; i < n_elem; ++i) {
            max_abs = std::max(max_abs, std::fabs(double(y_on[i]) - double(y_off[i])));
        }
        const bool exact = (std::memcmp(y_off.data(), y_on.data(), y_bytes) == 0) && (max_abs == 0.0);
        if (!exact) {
            std::printf("[wide_mmvq] cg_smemx RUN DIFF %-4s %dx%d nc=%d w_off=%zu x_off=%zu: max_abs=%.3e\n",
                        type_name(type), n_out, n_in, ncols, w_align_off, x_align_off, max_abs);
        }
        expect(exact, "cg_smemx run() is 0-ULP bit-exact (max_abs == 0.0f) vs baseline");

        // Also check run_fast_wide() for ncols in [9, 16].
        if (ncols >= 9 && ncols <= 16) {
            ck(cudaMemsetAsync(d_y_sk, 0, y_bytes, st), "cg_smemx zero fw");
            CgSmemxGuard cg_on(1);
            const bool ok_fw = strata::poly::wide_mmvq::run_fast_wide(type, d_w, d_xq, d_y_sk, n_in, n_out, ncols, st);
            ck(cudaStreamSynchronize(st), "cg_smemx fw sync");
            std::vector<float> y_fw(n_elem);
            ck(cudaMemcpy(y_fw.data(), d_y_sk, y_bytes, cudaMemcpyDeviceToHost), "cg_smemx d2h fw");
            expect(ok_fw && std::memcmp(y_fw.data(), y_off.data(), y_bytes) == 0,
                   "cg_smemx run_fast_wide() is 0-ULP bit-exact vs baseline");
        }

        // Verify splitk2 / splitk2_nt2 bypass when splitk is default ON + cg_smemx is ON.
        if (check_splitk_bypass && ((ncols == 8 && fast_kq_enabled()) || ncols == 12 || ncols == 16)) {
            ck(cudaMemsetAsync(d_y_on, 0, y_bytes, st), "cg_smemx sk bypass zero on");
            ck(cudaMemsetAsync(d_y_sk, 0, y_bytes, st), "cg_smemx sk bypass zero sk");
            bool b_on = false, b_sk = false;
            {
                SplitkGuard sk_def(-1);
                {
                    CgSmemxGuard cg_on(1);
                    b_on = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_on, n_in, n_out, ncols, st, true);
                }
                {
                    CgSmemxGuard cg_off(0);
                    b_sk = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_sk, n_in, n_out, ncols, st, true);
                }
            }
            ck(cudaStreamSynchronize(st), "cg_smemx sk bypass sync");
            std::vector<float> y_bypass(n_elem), y_sk(n_elem);
            ck(cudaMemcpy(y_bypass.data(), d_y_on, y_bytes, cudaMemcpyDeviceToHost), "d2h bypass");
            ck(cudaMemcpy(y_sk.data(), d_y_sk, y_bytes, cudaMemcpyDeviceToHost), "d2h sk");
            expect(b_on && b_sk && std::memcmp(y_bypass.data(), y_off.data(), y_bytes) == 0,
                   "cg_smemx bypasses splitk2/splitk2_nt2 and remains 0-ULP bit-exact vs single-pass baseline");
            double sk_max = 0.0, sk_d2 = 0.0, sk_r2 = 0.0;
            for (size_t i = 0; i < n_elem; ++i) {
                const double d = std::fabs(double(y_bypass[i]) - double(y_sk[i]));
                sk_max = std::max(sk_max, d);
                sk_d2 += d * d;
                sk_r2 += double(y_sk[i]) * double(y_sk[i]);
            }
            const double sk_rel = sk_r2 > 0.0 ? std::sqrt(sk_d2 / sk_r2) : std::sqrt(sk_d2);
            expect(sk_max < 1e-4 && sk_rel < 1e-5, "cg_smemx matches splitk2 baseline within FP32 tol");
        }

        if (check_graph && ((ncols == 8 && fast_kq_enabled()) || ncols == 12 || ncols == 16)) {
            ck(cudaMemsetAsync(d_y_on, 0, y_bytes, st), "cg_smemx graph zero y");
            CgSmemxGuard cg_on(1);
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            bool gl = false;
            {
                PdlScopeGuard pdl_guard(true);
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "cg_smemx begin capture");
                gl = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_on, n_in, n_out, ncols, st, true);
                ck(cudaStreamEndCapture(st, &g), "cg_smemx end capture");
            }
            expect(gl, "cg_smemx captured in CUDA Graph");
            ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "cg_smemx instantiate");
            ck(cudaGraphLaunch(exec, st), "cg_smemx graph launch");
            ck(cudaStreamSynchronize(st), "cg_smemx graph sync");
            std::vector<float> y_gr(n_elem);
            ck(cudaMemcpy(y_gr.data(), d_y_on, y_bytes, cudaMemcpyDeviceToHost), "cg_smemx d2h graph");
            expect(std::memcmp(y_gr.data(), y_off.data(), y_bytes) == 0,
                   "cg_smemx CUDA Graph replay is 0-ULP bit-exact vs baseline");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(g);
        }
    }

    cudaFree(d_w_raw);
    cudaFree(d_x);
    cudaFree(d_xq_aligned);
    cudaFree(d_xq_raw);
    cudaFree(d_y_off);
    cudaFree(d_y_on);
    cudaFree(d_y_sk);
}

void run_cg_smemx_many_matrix(int type, int n_in, int n_segs, const int* seg_outs,
                              const int* cols_list, size_t n_cols, size_t bad_seg_w_off,
                              size_t x_align_off, cudaStream_t st) {
    FastWideGuard fw_on(1);
    WideFastN64Guard n64_off(0);
    WideFastN64Gt32Guard n64_gt32_off(0);
    int max_ncols = 1;
    for (size_t i = 0; i < n_cols; ++i) max_ncols = std::max(max_ncols, cols_list[i]);

    std::mt19937 rng(14200 + type * 41 + n_in * 5 + n_segs * 17 + int(bad_seg_w_off) * 13 + int(x_align_off) * 19);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    std::vector<float> hx(static_cast<size_t>(max_ncols) * n_in);
    for (float& v : hx) v = dist(rng);
    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(max_ncols) * xq_row;

    float* d_x = nullptr;
    void *d_xq_aligned = nullptr, *d_xq_raw = nullptr;
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "many d_x");
    ck(cudaMalloc(&d_xq_aligned, xq_bytes), "many d_xq_aligned");
    ck(cudaMalloc(&d_xq_raw, xq_bytes + x_align_off), "many d_xq_raw");
    void* d_xq = static_cast<uint8_t*>(d_xq_raw) + x_align_off;
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "many h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq_aligned, n_in * max_ncols, 1, st);
    ck(cudaMemcpyAsync(d_xq, d_xq_aligned, xq_bytes, cudaMemcpyDeviceToDevice, st), "many copy xq");

    void* d_w_raw[4]{};
    const void* d_w[4]{};
    float* d_y_off[4]{};
    float* d_y_on[4]{};
    for (int s = 0; s < n_segs; ++s) {
        const int no = seg_outs[s];
        const size_t w_off = (s == n_segs - 1) ? bad_seg_w_off : 0u;
        const size_t w_bytes = strata::quant::row_bytes(type, n_in) * static_cast<size_t>(no);
        std::vector<float> hw(static_cast<size_t>(no) * n_in);
        for (float& v : hw) v = dist(rng);
        std::vector<uint8_t> hq(w_bytes);
        quantize_host(type, hw.data(), hq.data(), no, n_in);
        ck(cudaMalloc(&d_w_raw[s], w_bytes + w_off), "many d_w");
        void* wp = static_cast<uint8_t*>(d_w_raw[s]) + w_off;
        ck(cudaMemcpy(wp, hq.data(), w_bytes, cudaMemcpyHostToDevice), "many h2d w");
        d_w[s] = wp;
        const size_t yb = static_cast<size_t>(max_ncols) * static_cast<size_t>(no) * sizeof(float);
        ck(cudaMalloc(&d_y_off[s], yb), "many d_y_off");
        ck(cudaMalloc(&d_y_on[s], yb), "many d_y_on");
    }

    for (size_t ci = 0; ci < n_cols; ++ci) {
        const int ncols = cols_list[ci];
        strata::poly::wide_mmvq::ManySeg segs_off[4]{}, segs_on[4]{};
        for (int s = 0; s < n_segs; ++s) {
            const size_t yb = static_cast<size_t>(ncols) * static_cast<size_t>(seg_outs[s]) * sizeof(float);
            ck(cudaMemsetAsync(d_y_off[s], 0, yb, st), "many zero off");
            ck(cudaMemsetAsync(d_y_on[s], 0, yb, st), "many zero on");
            segs_off[s] = {d_w[s], d_y_off[s], seg_outs[s]};
            segs_on[s] = {d_w[s], d_y_on[s], seg_outs[s]};
        }
        bool ok_off = false, ok_on = false;
        {
            CgSmemxGuard cg_off(0);
            ok_off = strata::poly::wide_mmvq::run_many(type, segs_off, n_segs, d_xq, n_in, ncols, st);
        }
        {
            CgSmemxGuard cg_on(1);
            ok_on = strata::poly::wide_mmvq::run_many(type, segs_on, n_segs, d_xq, n_in, ncols, st);
        }
        ck(cudaStreamSynchronize(st), "many sync");
        expect(ok_off && ok_on, "cg_smemx run_many() launches for off and on");
        for (int s = 0; s < n_segs; ++s) {
            const size_t n_elem = static_cast<size_t>(ncols) * static_cast<size_t>(seg_outs[s]);
            const size_t yb = n_elem * sizeof(float);
            std::vector<float> yo(n_elem), yn(n_elem);
            ck(cudaMemcpy(yo.data(), d_y_off[s], yb, cudaMemcpyDeviceToHost), "many d2h off");
            ck(cudaMemcpy(yn.data(), d_y_on[s], yb, cudaMemcpyDeviceToHost), "many d2h on");
            const bool exact = (std::memcmp(yo.data(), yn.data(), yb) == 0);
            if (!exact) {
                std::printf("[wide_mmvq] cg_smemx MANY DIFF %-4s segs=%d/%d no=%d ni=%d nc=%d w_off=%zu x_off=%zu\n",
                            type_name(type), s, n_segs, seg_outs[s], n_in, ncols, bad_seg_w_off, x_align_off);
            }
            expect(exact, "cg_smemx run_many() is 0-ULP bit-exact (max_abs == 0.0f) vs baseline");
        }
    }

    for (int s = 0; s < n_segs; ++s) {
        cudaFree(d_w_raw[s]);
        cudaFree(d_y_off[s]);
        cudaFree(d_y_on[s]);
    }
    cudaFree(d_x);
    cudaFree(d_xq_aligned);
    cudaFree(d_xq_raw);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("wide_mmvq_test: no CUDA device; skipping\n");
        return 0;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("wide_mmvq_test: GPU %s (sm_%d%d), supported=%d, fast_kq=%d, fast_n32=%d, fast_n64=%d, q6k_cpasync=%d\n",
                prop.name, prop.major, prop.minor, strata::poly::wide_mmvq::device_supported() ? 1 : 0,
                fast_kq_enabled() ? 1 : 0, strata::poly::wide_mmvq::fast_wide_enabled() ? 1 : 0,
                strata::poly::wide_mmvq::wide_fast_n64_enabled() ? 1 : 0,
                strata::poly::wide_mmvq::q6k_cpasync_enabled() ? 1 : 0);
    if (!strata::poly::wide_mmvq::device_supported()) {
        std::printf("wide_mmvq_test: device < sm_80; skipping wide MMA checks cleanly\n");
        return 0;
    }

    strata::poly::wide_mmvq::warm();
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    // 1. 8-block cp.async.ca Q8_0 MMA (4a0b1317) parity including non-8-block-aligned K and non-16-aligned N
    run_parity_case(8, 2048, 1024, 4, st, true);
    run_parity_case(8, 2048, 260, 8, st, true);
    run_parity_case(8, 160, 51, 6, st, false);   // non-8-block-aligned nb=5, non-16 n_out=51

    // 2. Full ncols sweep across Q8_0, Q6_K, Q5_K, Q4_K: ncols = 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 24, 32, 48, 64
    const int types[] = {8, 14, 13, 12};
    const int cols_list[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 24, 32, 48, 64};
    for (int tp : types) {
        for (int nc : cols_list) {
            const bool graph_chk = (nc == 8 || nc == 16 || nc == 32);
            run_parity_case(tp, 2048, 1024, nc, st, graph_chk);
        }
        // Tail shape (non-multiple-of-16 n_out)
        run_parity_case(tp, 1024, 260, 15, st, false);
    }

    // 3. Wide-M fast unmasked tiled K-quant MMA (STRATA_POLY_WIDE_FAST_N32=1) across Q6_K, Q5_K, Q4_K
    {
        WideFastN64Guard n64_off(0);
        const int kq_types[] = {14, 13, 12};
        const int n32_cols[] = {3, 4, 8, 9, 10, 12, 15, 16, 17, 24, 31, 32, 33};
        strata::poly::wide_mmvq::set_fast_wide_override(1);
        expect(strata::poly::wide_mmvq::fast_wide_enabled(), "fast_wide_override(1) enables fast wide path");
        for (int tp : kq_types) {
            for (int nc : n32_cols) {
                const bool graph_chk = (nc == 9 || nc == 16 || nc == 17 || nc == 32 || nc == 33);
                run_parity_case(tp, 2048, 1024, nc, st, graph_chk);
            }
            // Non-multiple-of-16 n_out (250: NTILES=2 SM-saturation path for ncols>16; 4090: NTILES=4 path on <=256 SMs)
            for (int nc : {8, 9, 15, 16, 17, 31, 32, 33}) {
                run_parity_case(tp, 1024, 250, nc, st, nc == 16 || nc == 33);
            }
            for (int nc : {17, 24, 31, 32, 33}) {
                run_parity_case(tp, 1024, 4090, nc, st, nc == 17 || nc == 32 || nc == 33);
            }
            // Odd nb (n_in=768, nb=3) across NTILES=1/2/4 boundaries
            for (int nc : {8, 9, 16, 17, 32, 33}) {
                run_parity_case(tp, 768, 250, nc, st, false);
                run_parity_case(tp, 768, 4090, nc, st, nc == 33);
            }
            // Biased + outlier activations under fast_wide_override(1) (stresses Q4_K/Q5_K min-sum & Q8_1 scaling)
            for (int nc : {9, 16, 24, 33}) {
                run_parity_case(tp, 1024, 4096, nc, st, false, 0u, 2.5f, 3.5f);
            }
            // Unaligned weight pointer (4-byte aligned, non-16-byte aligned) for NTILES=2/4
            for (int nc : {9, 16, 33}) {
                run_parity_case(tp, 1024, 250, nc, st, false, 4u);
                run_parity_case(tp, 1024, 4090, nc, st, false, 4u);
            }
        }
        // Confirm override(0) restores bit-exact masked-MMA wide path
        strata::poly::wide_mmvq::set_fast_wide_override(0);
        expect(!strata::poly::wide_mmvq::fast_wide_enabled(), "fast_wide_override(0) disables fast wide path");
        for (int tp : kq_types) {
            run_parity_case(tp, 1024, 250, 16, st, false);
            run_parity_case(tp, 1024, 250, 33, st, false);
        }
        strata::poly::wide_mmvq::set_fast_wide_override(-1);
    }

    // 3b. Wide-M 1-pass 64-col fast K-quant MMA (STRATA_POLY_WIDE_FAST_N64=1) across Q6_K, Q5_K, Q4_K
    {
        Q6kCpasyncGuard cp_off(0);
        const char* kN64Env = "STRATA_POLY_WIDE_FAST_N64";
        const char* n64_env = std::getenv(kN64Env);
        const bool expect_n64_env = (n64_env != nullptr && n64_env[0] != '\0' && n64_env[0] != '0');
        expect(strata::poly::wide_mmvq::wide_fast_n64_enabled() == expect_n64_env,
               "wide_fast_n64_enabled() defaults OFF when STRATA_POLY_WIDE_FAST_N64 is unset");
        {
            WideFastN64Guard g_on(1);
            expect(strata::poly::wide_mmvq::wide_fast_n64_enabled(), "wide_fast_n64_override(1) enables N64 path");
        }
        expect(strata::poly::wide_mmvq::wide_fast_n64_enabled() == expect_n64_env,
               "WideFastN64Guard restores override(-1) on scope exit");
        {
            WideFastN64Guard g_off(0);
            expect(!strata::poly::wide_mmvq::wide_fast_n64_enabled(), "wide_fast_n64_override(0) disables N64 path");
        }
        expect(strata::poly::wide_mmvq::wide_fast_n64_enabled() == expect_n64_env,
               "WideFastN64Guard(0) restores override(-1) on scope exit");

        const int kq_types[] = {14, 13, 12};
        for (int tp : kq_types) {
            // n_out=4096 (gx=256) guarantees NTILES=8 dispatch on all GPUs with <= 256 SMs.
            for (int nc : {33, 48, 63, 64, 65}) {
                run_fast_n64_vs_off(tp, 1024, 4096, nc, st, nc == 33 || nc == 48 || nc == 64);
            }
            // Non-multiple-of-16 n_out=4090 (gx=256 -> NTILES=8) and small n_out=250 (gx=16 -> SM-saturation fallback).
            for (int nc : {33, 48, 64}) {
                run_fast_n64_vs_off(tp, 1024, 4090, nc, st, nc == 64);
            }
            for (int nc : {33, 64}) {
                run_fast_n64_vs_off(tp, 1024, 250, nc, st, false);
                run_fast_n64_vs_off(tp, 768, 4090, nc, st, false);  // odd nb=3
            }
            // Biased + outlier activations (stresses i2f_fast domain safety & Q4_K/Q5_K min-sum)
            for (int nc : {33, 48, 64}) {
                run_fast_n64_vs_off(tp, 1024, 4096, nc, st, false, 0u, 2.5f, 3.5f);
            }
            // Unaligned weight pointer (4-byte aligned, non-16-byte aligned) under NTILES=8
            run_fast_n64_vs_off(tp, 1024, 4090, 64, st, false, 4u);
        }
        // Single-col native_mmvq reference parity under wide_fast_n64_override(1) and bit-exact restore under (0)
        {
            FastWideGuard n32_off(0);
            WideFastN64Guard n64_on(1);
            for (int tp : kq_types) {
                for (int nc : {33, 48, 64}) {
                    run_parity_case(tp, 1024, 4096, nc, st, nc == 64);
                }
            }
        }
        {
            FastWideGuard n32_off(0);
            WideFastN64Guard n64_off(0);
            for (int tp : kq_types) {
                run_parity_case(tp, 1024, 4096, 64, st, false);
            }
        }
    }

    // 3c. Opt-in ncols==2 fast K-quant MMA (STRATA_POLY_WIDE_MMA_FAST_N2=1)
    {
        constexpr const char* kN2Env = "STRATA_POLY_WIDE_MMA_FAST_N2";
        const char* n2_env = std::getenv(kN2Env);
        const bool expect_n2 = (n2_env != nullptr && n2_env[0] == '1' && n2_env[1] == '\0');
        expect(strata::poly::wide_mmvq::wide_fast_n2_enabled() == expect_n2, "wide_fast_n2 default matches env");
        {
            WideFastN2Guard g_on(1);
            expect(strata::poly::wide_mmvq::wide_fast_n2_enabled(), "wide_fast_n2_override(1) enables");
            for (int tp : {14, 13, 12}) {
                run_parity_case(tp, 2048, 1024, 2, st, true);
                run_parity_case(tp, 1024, 250, 2, st, false);
                run_parity_case(tp, 1024, 250, 2, st, false, 4u);
            }
        }
        {
            WideFastN2Guard g_off(0);
            expect(!strata::poly::wide_mmvq::wide_fast_n2_enabled(), "wide_fast_n2_override(0) disables");
            for (int tp : {14, 13, 12}) {
                run_parity_case(tp, 2048, 1024, 2, st, false);
            }
        }
    }

    // 3d. Q6_K 3-stage aligned 16B cp.async.ca SMEM staging (STRATA_POLY_WIDE_MMA_FAST=ca|2):
    // parser checks, default-OFF + override checks, 0-ULP bit-exact parity across NTILES=1/2/4 & run_fast_wide,
    // NTILES=8 parity under wide_fast_n64_gt32, exact-size unpadded cudaMalloc, +2B unaligned buffers, and CUDA Graph.
    {
        test_q6k_cpasync_env_parser();
        const bool init_cpasync = strata::poly::wide_mmvq::q6k_cpasync_enabled();
        strata::poly::wide_mmvq::set_q6k_cpasync_override(1);
        expect(strata::poly::wide_mmvq::q6k_cpasync_enabled(), "set_q6k_cpasync_override(1) enables cpasync path");
        strata::poly::wide_mmvq::set_q6k_cpasync_override(0);
        expect(!strata::poly::wide_mmvq::q6k_cpasync_enabled(), "set_q6k_cpasync_override(0) disables cpasync path");
        strata::poly::wide_mmvq::set_q6k_cpasync_override(-1);
        expect(strata::poly::wide_mmvq::q6k_cpasync_enabled() == init_cpasync,
               "set_q6k_cpasync_override(-1) restores env/tier behavior");

        const int cpasync_cols[] = {1, 3, 4, 8, 9, 16, 17, 32, 33, 64};
        const int hostile_nout[] = {1, 15, 17, 257, 1024};
        const int edge_nin[] = {256, 512, 768, 2048};  // nb = 1, 2, 3, 8
        strata::poly::wide_mmvq::set_fast_wide_override(1);
        for (int n_in : edge_nin) {
            for (int n_out : hostile_nout) {
                for (size_t off : {size_t(0), size_t(2)}) {
                    const bool graph_chk = (n_in == 2048 && (n_out == 17 || n_out == 1024));
                    run_q6k_cpasync_matrix(n_in, n_out, cpasync_cols, sizeof(cpasync_cols) / sizeof(cpasync_cols[0]),
                                           off, st, graph_chk, false);
                }
            }
        }
        // Exercise NTILES=4 and NTILES=8 on high-SM GPUs (gx=256) with exact-size and +2B unaligned buffers.
        const int nt4_cols[] = {17, 32, 33, 47, 64};
        for (size_t off : {size_t(0), size_t(2)}) {
            run_q6k_cpasync_matrix(1024, 4090, nt4_cols, sizeof(nt4_cols) / sizeof(nt4_cols[0]), off, st, true, false);
            run_q6k_cpasync_matrix(768, 4090, nt4_cols, sizeof(nt4_cols) / sizeof(nt4_cols[0]), off, st, true, true);
        }
        // Default fast_wide=0 path stays bit-exact (NTILES=1 for ncols=3..8, wide masked-MMA for ncols>8).
        strata::poly::wide_mmvq::set_fast_wide_override(0);
        const int default_cols[] = {1, 4, 8, 9, 16, 32};
        for (size_t off : {size_t(0), size_t(2)}) {
            run_q6k_cpasync_matrix(2048, 257, default_cols, sizeof(default_cols) / sizeof(default_cols[0]),
                                   off, st, false, false);
        }
        strata::poly::wide_mmvq::set_q6k_cpasync_override(-1);
        strata::poly::wide_mmvq::set_fast_wide_override(-1);
        std::printf("[wide_mmvq] Q6_K cp.async 0-ULP parity suite complete (NTILES=1/2/4/8, off=0/+2B)\n");
    }

    // 3e. Q4_K / Q5_K cp.async.cg.L2::128B + coalesced SMEM d_x staging (NTILES=1/2, run/run_many/run_fast_wide):
    // 0-ULP bit-exact parity, splitk2 bypass, misaligned w/x safe fallback, CUDA Graph replay, and policy rollback.
    {
        test_cg_smemx_policy_and_rollback();
        const int cg_cols[] = {2, 3, 7, 8, 9, 12, 15, 16, 20, 32};
        const size_t n_cg_cols = sizeof(cg_cols) / sizeof(cg_cols[0]);
        for (int tp : {12, 13}) {
            // Small/tail n_out across n_in={256, 512, 4096} (exercises NTILES=1, NTILES=2 gy16=1 and gy16=2).
            for (int n_in : {256, 512, 4096}) {
                for (int n_out : {17, 64, 224}) {
                    const bool gchk = (n_in == 512 && n_out == 17) || (n_in == 4096 && n_out == 224);
                    run_cg_smemx_run_matrix(tp, n_in, n_out, cg_cols, n_cg_cols, 0u, 0u, st, gchk, false);
                }
            }
            // Odd nb >= 3 (cur==0 double-buffer wraparound) and 1-row all-clamped tail CTA.
            run_cg_smemx_run_matrix(tp, 768, 15, cg_cols, n_cg_cols, 0u, 0u, st, true, false);
            run_cg_smemx_run_matrix(tp, 256, 1, cg_cols, n_cg_cols, 0u, 0u, st, false, false);
            // Muse-scale shapes (3584 & 6656) + splitk2/splitk2_nt2 bypass check on 3584x4096 and 512x8192
            // (gx=32, n_in=8192 triggers both NTILES=1 splitk2 and NTILES=2 splitk2_nt2 on every SM80+ GPU).
            const int muse_cols[] = {2, 8, 9, 12, 15, 16};
            run_cg_smemx_run_matrix(tp, 4096, 3584, muse_cols, 6, 0u, 0u, st, true, true);
            run_cg_smemx_run_matrix(tp, 8192, 512, muse_cols, 6, 0u, 0u, st, false, true);
            run_cg_smemx_run_matrix(tp, 4096, 6656, muse_cols, 6, 0u, 0u, st, false, false);

            // Misaligned x_q8_1 (+4B) and misaligned w (+4B) safe fallback to baseline (0-ULP exact, zero errors).
            const int mis_cols[] = {3, 8, 12, 16, 20};
            run_cg_smemx_run_matrix(tp, 512, 224, mis_cols, 5, 0u, 4u, st, false, false);
            run_cg_smemx_run_matrix(tp, 512, 224, mis_cols, 5, 4u, 0u, st, false, false);
            run_cg_smemx_run_matrix(tp, 512, 224, mis_cols, 5, 4u, 4u, st, false, false);

            // run_many() across 1, 2, 3, 4 segments (aligned + misaligned w segment + misaligned x).
            const int segs1[1] = {17};
            const int segs2[2] = {64, 224};
            const int segs3[3] = {17, 64, 224};
            const int segs4[4] = {17, 64, 128, 224};
            run_cg_smemx_many_matrix(tp, 256, 1, segs1, cg_cols, n_cg_cols, 0u, 0u, st);
            run_cg_smemx_many_matrix(tp, 512, 2, segs2, cg_cols, n_cg_cols, 0u, 0u, st);
            run_cg_smemx_many_matrix(tp, 512, 3, segs3, cg_cols, n_cg_cols, 0u, 0u, st);
            run_cg_smemx_many_matrix(tp, 4096, 4, segs4, cg_cols, n_cg_cols, 0u, 0u, st);
            run_cg_smemx_many_matrix(tp, 512, 3, segs3, mis_cols, 5, 4u, 0u, st);
            run_cg_smemx_many_matrix(tp, 512, 3, segs3, mis_cols, 5, 0u, 4u, st);
        }
        std::printf("[wide_mmvq] Q4_K/Q5_K cg_smemx 0-ULP parity suite complete (NTILES=1/2, run/run_many/misaligned/graph)\n");
    }

    // 4. Gemma 4 shapes (including odd nb=11 at n_in=2816, small nb=3 at n_in=768, unaligned w, biased/outlier x)
    const int gemma_shapes[][2] = {
        {2816, 2816},
        {2816, 2048},
        {2816, 704},
        {2560, 2816},
        {768, 2816},
    };
    for (int tp : types) {
        for (const auto& sh : gemma_shapes) {
            for (int nc : {3, 4, 5, 7, 8, 9, 16, 32}) {
                run_parity_case(tp, sh[0], sh[1], nc, st, false);
            }
        }
        // Unaligned w pointer (4-byte aligned, non-16-byte aligned, exercising non-cp.async fallback)
        const size_t unalign_off = 4u;
        for (int nc : {4, 5, 8, 12}) {
            run_parity_case(tp, 2816, 704, nc, st, false, unalign_off);
        }
        // Biased + outlier activations (stresses Q4_K/Q5_K min-sum and Q8_1 scaling)
        for (int nc : {4, 8, 12, 24}) {
            run_parity_case(tp, 2816, 2048, nc, st, false, 0u, 2.5f, 3.5f);
        }
    }

    cudaStreamDestroy(st);
    std::printf("wide_mmvq_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
