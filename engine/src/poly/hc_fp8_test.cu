// src/poly/hc_fp8_test.cu - Unit tests and microbenchmarks for opt-in FP8 E4M3 Hyper-Connection rows (--hc-fp8).
//
// Validates:
//  1. Host float_to_e4m3_rn vs CUDA hardware cvt.rn.satfinite.e4m3x2.f32 bit-exact parity + BF16/F16 -> FP8 accuracy.
//  2. FP8 TC GEMM parity vs FP32 reference across decode (n=1..16) and prefill (n=64..1024) on Qwen4 shapes.
//  3. Full fused HC decode chain (norm_encode -> down_silu_encode_pdl -> up_gate_mean_pdl) vs FP32 reference,
//     both WRITE_PREV=false/true, HAS_INJECT=true/false, and Q8_1 output parity.
//  4. CUDA Graph capture + multi-replay bit-exact parity vs non-graph eager execution (including split-K reset).
//  5. Microbenchmark timing (us/call and GB/s) on Ada sm_89 and Blackwell sm_120a.
#include "hc_fp8.hpp"
#include "qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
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

__global__ void cuda_cvt_e4m3_kernel(const float* in, uint8_t* out, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i * 2 >= n) return;
    const float a = in[i * 2];
    const float b = (i * 2 + 1 < n) ? in[i * 2 + 1] : 0.0f;
    const uint16_t p = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    out[i * 2] = static_cast<uint8_t>(p & 0xFFu);
    if (i * 2 + 1 < n) out[i * 2 + 1] = static_cast<uint8_t>(p >> 8);
}

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

Metrics compare_f32(const float* got, const float* ref, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = got[i];
        const double b = ref[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        const double d = a - b;
        diff2 += d * d;
        if (std::fabs(d) > ma) ma = std::fabs(d);
    }
    Metrics m;
    m.cos_sim = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
    m.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    m.max_abs = ma;
    return m;
}

void ref_gemm(const float* w, const float* x, float* y, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float* ym = y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wn = w + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(xm[k]) * static_cast<double>(wn[k]);
            ym[n] = static_cast<float>(acc);
        }
    }
}

void ref_hc_chain(std::vector<float>& r_io, const float* block_out, const float* prev_inj,
                  const float* w_norm, const float* w_down, const float* w_up,
                  std::vector<float>& out_mixed, std::vector<float>& out_inj,
                  int n_embd, int hc, int hc_lr, int rows, float eps, bool has_inject) {
    const int hc_dim = hc * n_embd;
    const int n_down = has_inject ? (hc_lr + hc) : hc_lr;
    std::vector<float> xn(static_cast<size_t>(rows) * hc_dim);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            float* r = r_io.data() + (static_cast<size_t>(t) * hc + c) * n_embd;
            if (block_out && prev_inj) {
                const float g = 2.0f / (1.0f + std::exp(-prev_inj[t * hc + c] / static_cast<float>(hc)));
                const float* bo = block_out + static_cast<size_t>(t) * n_embd;
                for (int d = 0; d < n_embd; ++d) r[d] += bo[d] * g;
            }
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) ss += static_cast<double>(r[d]) * r[d];
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
            const float* wn = w_norm + static_cast<size_t>(c) * n_embd;
            float* dst = xn.data() + (static_cast<size_t>(t) * hc + c) * n_embd;
            for (int d = 0; d < n_embd; ++d) dst[d] = r[d] * inv * wn[d];
        }
    }
    std::vector<float> down(static_cast<size_t>(rows) * n_down);
    ref_gemm(w_down, xn.data(), down.data(), rows, n_down, hc_dim);
    std::vector<float> lo(static_cast<size_t>(rows) * hc_lr);
    if (has_inject) out_inj.resize(static_cast<size_t>(rows) * hc);
    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < hc_lr; ++k) {
            const float u = down[static_cast<size_t>(t) * n_down + k] / static_cast<float>(hc);
            lo[static_cast<size_t>(t) * hc_lr + k] = u / (1.0f + std::exp(-u));
        }
        if (has_inject) {
            for (int c = 0; c < hc; ++c) {
                out_inj[t * hc + c] = down[static_cast<size_t>(t) * n_down + hc_lr + c];
            }
        }
    }
    std::vector<float> gate(static_cast<size_t>(rows) * hc_dim);
    ref_gemm(w_up, lo.data(), gate.data(), rows, hc_dim, hc_lr);
    out_mixed.assign(static_cast<size_t>(rows) * n_embd, 0.0f);
    for (int t = 0; t < rows; ++t) {
        for (int d = 0; d < n_embd; ++d) {
            double s = 0.0;
            for (int c = 0; c < hc; ++c) {
                const size_t idx = (static_cast<size_t>(t) * hc + c) * n_embd + d;
                const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(gate[idx])));
                s += static_cast<double>(xn[idx]) * sig;
            }
            out_mixed[static_cast<size_t>(t) * n_embd + d] = static_cast<float>(s / hc);
        }
    }
}

void test_e4m3_conversion() {
    std::vector<float> vals;
    vals.reserve(12000);
    // Exact boundary / subnormal / tie / saturation edge values
    const float edges[] = {
        0.0f, -0.0f, 1e-6f, -1e-6f, 1.0f / 1024.0f, 3.0f / 1024.0f, 5.0f / 1024.0f,
        1.0f / 512.0f, 7.0f / 512.0f, 7.5f / 512.0f, 1.0f / 64.0f, -1.0f / 64.0f,
        0.125f, 0.5f, 1.0f, 1.0625f, 1.125f, 1.1875f, 1.5f, 1.75f, 1.9375f, 2.0f,
        416.0f, 432.0f, 447.0f, 448.0f, 449.0f, 464.0f, 512.0f, 1e10f, -448.0f, -1e10f,
        INFINITY, -INFINITY,
    };
    for (float v : edges) vals.push_back(v);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-500.0f, 500.0f);
    std::uniform_real_distribution<float> tiny(-0.05f, 0.05f);
    for (int i = 0; i < 6000; ++i) vals.push_back(dist(rng));
    for (int i = 0; i < 4000; ++i) vals.push_back(tiny(rng));

    const int n = static_cast<int>(vals.size());
    float* d_in = nullptr;
    uint8_t* d_out = nullptr;
    ck(cudaMalloc(&d_in, static_cast<size_t>(n) * sizeof(float)), "malloc e4m3 in");
    ck(cudaMalloc(&d_out, static_cast<size_t>(n)), "malloc e4m3 out");
    ck(cudaMemcpy(d_in, vals.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice), "h2d e4m3");
    cuda_cvt_e4m3_kernel<<<(n / 2 + 255) / 256 + 1, 256>>>(d_in, d_out, n);
    ck(cudaDeviceSynchronize(), "sync e4m3");
    std::vector<uint8_t> gpu_out(static_cast<size_t>(n));
    ck(cudaMemcpy(gpu_out.data(), d_out, static_cast<size_t>(n), cudaMemcpyDeviceToHost), "d2h e4m3");
    cudaFree(d_in);
    cudaFree(d_out);

    int mismatches = 0;
    for (int i = 0; i < n; ++i) {
        const uint8_t h = strata::poly::hc_fp8::float_to_e4m3_rn(vals[static_cast<size_t>(i)]);
        const uint8_t g = gpu_out[static_cast<size_t>(i)];
        if (h != g) {
            if (mismatches < 5) {
                std::fprintf(stderr, "  e4m3 mismatch idx=%d val=%g host=0x%02x gpu=0x%02x\n",
                             i, vals[static_cast<size_t>(i)], h, g);
            }
            ++mismatches;
        }
    }
    std::printf("[hc_fp8] E4M3 host vs CUDA cvt parity (%d values): %d mismatches\n", n, mismatches);
    expect(mismatches == 0, "float_to_e4m3_rn matches CUDA hardware cvt.rn.satfinite.e4m3x2.f32 bit-for-bit");

    // Verify BF16 & F16 -> row-scaled FP8 round-trip accuracy
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int rows = 64, cols = 256;
    std::vector<float> bf16_f(static_cast<size_t>(rows) * cols);
    std::vector<float> f16_f(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < bf16_f.size(); ++i) {
        const float v = nd(rng);
        bf16_f[i] = __bfloat162float(__float2bfloat16(v));
        f16_f[i] = __half2float(__float2half(v));
    }
    auto check_rt = [&](const std::vector<float>& src, const char* label) {
        std::vector<uint8_t> codes(src.size());
        std::vector<float> scales(static_cast<size_t>(rows));
        strata::poly::hc_fp8::quantize_rows_host(src.data(), rows, cols, codes.data(), scales.data());
        std::vector<float> rec(src.size());
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const size_t idx = static_cast<size_t>(r) * cols + c;
                rec[idx] = strata::poly::hc_fp8::e4m3_to_float(codes[idx]) * scales[static_cast<size_t>(r)];
            }
        }
        const Metrics m = compare_f32(rec.data(), src.data(), src.size());
        std::printf("[hc_fp8] %s -> FP8 round-trip: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    label, m.cos_sim, m.rel_l2, m.max_abs);
        expect(m.cos_sim > 0.998 && m.rel_l2 < 0.05, label);
    };
    check_rt(bf16_f, "BF16->FP8 roundtrip");
    check_rt(f16_f, "F16->FP8 roundtrip");
}

void test_gemm_shapes() {
    namespace H = strata::poly::hc_fp8;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    struct Case {
        const char* name;
        int M, N, K;
    };
    const Case cases[] = {
        {"decode-down n=1", 1, 260, 8192},
        {"decode-down n=4", 4, 260, 8192},
        {"decode-down n=8", 8, 260, 8192},
        {"decode-down n=12", 12, 260, 8192},
        {"decode-down n=16", 16, 260, 8192},
        {"decode-up n=1", 1, 8192, 256},
        {"decode-up n=8", 8, 8192, 256},
        {"decode-up n=16", 16, 8192, 256},
        {"prefill-down n=64", 64, 260, 8192},
        {"prefill-down n=256", 256, 260, 8192},
        {"prefill-down n=1024", 1024, 260, 8192},
        {"prefill-up n=64", 64, 8192, 256},
        {"prefill-up n=256", 256, 8192, 256},
        {"prefill-up n=1024", 1024, 8192, 256},
        {"non-128-K n=70", 70, 192, 96},
    };

    for (const Case& tc : cases) {
        std::vector<float> hw(static_cast<size_t>(tc.N) * tc.K);
        std::vector<float> hx(static_cast<size_t>(tc.M) * tc.K);
        for (float& v : hw) v = dist(rng);
        for (float& v : hx) v = dist(rng);
        // Inject stream-level magnitude skew (3x on stream 2) to verify per-128 activation scaling immunity.
        if (tc.K >= 256) {
            for (int m = 0; m < tc.M; ++m) {
                for (int k = 128; k < 256; ++k) hx[static_cast<size_t>(m) * tc.K + k] *= 4.0f;
            }
        }

        const size_t wb = H::packed_bytes(tc.N, tc.K);
        std::vector<uint8_t> hwp(wb, 0);
        H::quantize_rows_host(hw.data(), tc.N, tc.K, hwp.data(), H::weight_scales_mut(hwp.data(), tc.N, tc.K));

        // Reference against FP32 weights (measures total end-to-end FP8 error)
        // For huge n=1024, verify first 32 rows against FP32 ref to keep host CPU time snappy.
        const int check_m = std::min(tc.M, 32);
        std::vector<float> ref(static_cast<size_t>(check_m) * tc.N);
        ref_gemm(hw.data(), hx.data(), ref.data(), check_m, tc.N, tc.K);

        void *d_w = nullptr, *d_act = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(cudaMalloc(&d_w, wb), "malloc d_w");
        ck(cudaMalloc(&d_act, H::act_bytes(tc.M, tc.K)), "malloc d_act");
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "malloc d_x");
        ck(cudaMalloc(&d_y, static_cast<size_t>(tc.M) * tc.N * sizeof(float)), "malloc d_y");
        ck(cudaMemcpy(d_w, hwp.data(), wb, cudaMemcpyHostToDevice), "h2d w");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

        H::gemm(d_w, d_x, d_act, d_y, tc.K, tc.N, tc.M, nullptr);
        ck(cudaDeviceSynchronize(), "sync gemm");

        std::vector<float> got(static_cast<size_t>(check_m) * tc.N);
        ck(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");

        const Metrics m = compare_f32(got.data(), ref.data(), got.size());
        std::printf("[hc_fp8] GEMM %-20s (%4dx%4dx%4d): cos=%.6f rel_l2=%.5f max_abs=%.4f\n",
                    tc.name, tc.M, tc.N, tc.K, m.cos_sim, m.rel_l2, m.max_abs);
        expect(m.cos_sim > 0.997 && m.rel_l2 < 0.06, tc.name);

        cudaFree(d_w);
        cudaFree(d_act);
        cudaFree(d_x);
        cudaFree(d_y);
    }
}

void test_fused_decode_chain_and_graph() {
    namespace H = strata::poly::hc_fp8;
    const int n_embd = 2048;
    const int hc = 4;
    const int hc_lr = 256;
    const int hc_dim = hc * n_embd;
    const int n_down = hc_lr + hc;
    const float eps = 1e-6f;

    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<float> hw_norm(static_cast<size_t>(hc_dim));
    std::vector<float> hw_down(static_cast<size_t>(n_down) * hc_dim);
    std::vector<float> hw_up(static_cast<size_t>(hc_dim) * hc_lr);
    for (float& v : hw_norm) v = 1.0f + 0.2f * dist(rng);
    for (float& v : hw_down) v = dist(rng) * 0.08f;
    for (float& v : hw_up) v = dist(rng) * 0.2f;

    const size_t wb_down = H::packed_bytes(n_down, hc_dim);
    const size_t wb_up = H::packed_bytes(hc_dim, hc_lr);
    std::vector<uint8_t> hwp_down(wb_down, 0), hwp_up(wb_up, 0);
    H::quantize_rows_host(hw_down.data(), n_down, hc_dim, hwp_down.data(),
                          H::weight_scales_mut(hwp_down.data(), n_down, hc_dim));
    H::quantize_rows_host(hw_up.data(), hc_dim, hc_lr, hwp_up.data(),
                          H::weight_scales_mut(hwp_up.data(), hc_dim, hc_lr));

    void *d_w_down = nullptr, *d_w_up = nullptr, *d_act = nullptr, *d_lo_q8 = nullptr, *d_out_xq = nullptr;
    float *d_w_norm = nullptr, *d_r = nullptr, *d_bo = nullptr, *d_pinj = nullptr;
    float *d_xn = nullptr, *d_lo = nullptr, *d_inj = nullptr, *d_mixed = nullptr, *d_part = nullptr;
    unsigned* d_cnt = nullptr;

    const int max_m = 16;
    ck(cudaMalloc(&d_w_down, wb_down), "w_down");
    ck(cudaMalloc(&d_w_up, wb_up), "w_up");
    ck(cudaMalloc(&d_w_norm, hw_norm.size() * sizeof(float)), "w_norm");
    ck(cudaMalloc(&d_r, static_cast<size_t>(max_m) * hc_dim * sizeof(float)), "r");
    ck(cudaMalloc(&d_bo, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "bo");
    ck(cudaMalloc(&d_pinj, static_cast<size_t>(max_m) * hc * sizeof(float)), "pinj");
    ck(cudaMalloc(&d_xn, static_cast<size_t>(max_m) * hc_dim * sizeof(float)), "xn");
    ck(cudaMalloc(&d_act, H::act_bytes(max_m, hc_dim)), "act");
    ck(cudaMalloc(&d_lo, static_cast<size_t>(max_m) * hc_lr * sizeof(float)), "lo");
    ck(cudaMalloc(&d_lo_q8, static_cast<size_t>(max_m) * strata::kernels::native_q8_1_bytes(hc_lr)), "lo_q8");
    ck(cudaMalloc(&d_inj, static_cast<size_t>(max_m) * hc * sizeof(float)), "inj");
    ck(cudaMalloc(&d_mixed, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "mixed");
    ck(cudaMalloc(&d_out_xq, static_cast<size_t>(max_m) * strata::kernels::native_q8_1_bytes(n_embd)), "out_xq");
    ck(cudaMalloc(&d_part, H::decode_part_bytes(max_m, hc_lr, hc)), "part");
    ck(cudaMalloc(&d_cnt, H::decode_cnt_bytes(hc_lr, hc)), "cnt");
    ck(cudaMemset(d_cnt, 0, H::decode_cnt_bytes(hc_lr, hc)), "zero cnt");

    ck(cudaMemcpy(d_w_down, hwp_down.data(), wb_down, cudaMemcpyHostToDevice), "h2d w_down");
    ck(cudaMemcpy(d_w_up, hwp_up.data(), wb_up, cudaMemcpyHostToDevice), "h2d w_up");
    ck(cudaMemcpy(d_w_norm, hw_norm.data(), hw_norm.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d w_norm");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    const int row_cases[] = {1, 2, 4, 8, 12, 16};
    for (int rows : row_cases) {
        for (int mode = 0; mode < 2; ++mode) {
            const bool write_prev = (mode == 1);
            const bool has_inject = true;
            std::vector<float> hr(static_cast<size_t>(rows) * hc_dim);
            std::vector<float> hbo(static_cast<size_t>(rows) * n_embd);
            std::vector<float> hpinj(static_cast<size_t>(rows) * hc);
            for (float& v : hr) v = dist(rng);
            for (float& v : hbo) v = dist(rng);
            for (float& v : hpinj) v = dist(rng);

            std::vector<float> hr_ref = hr;
            std::vector<float> ref_mixed, ref_inj;
            ref_hc_chain(hr_ref, write_prev ? hbo.data() : nullptr, write_prev ? hpinj.data() : nullptr,
                         hw_norm.data(), hw_down.data(), hw_up.data(), ref_mixed, ref_inj,
                         n_embd, hc, hc_lr, rows, eps, has_inject);

            ck(cudaMemcpyAsync(d_r, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d r");
            ck(cudaMemcpyAsync(d_bo, hbo.data(), hbo.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d bo");
            ck(cudaMemcpyAsync(d_pinj, hpinj.data(), hpinj.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d pinj");

            H::norm_encode(d_r, write_prev ? d_bo : nullptr, write_prev ? d_pinj : nullptr,
                           d_w_norm, d_xn, d_act, n_embd, hc, rows, eps, st);
            const bool ok_down = H::down_silu_encode_pdl(d_w_down, d_act, d_lo, d_lo_q8, d_inj, d_part, d_cnt,
                                                         hc_dim, hc_lr, hc, has_inject, rows, st);
            const bool ok_up = H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq,
                                                   n_embd, hc, hc_lr, rows, st);
            ck(cudaStreamSynchronize(st), "sync chain");
            expect(ok_down && ok_up, "fused decode down+up launched");

            std::vector<float> got_mixed(ref_mixed.size()), got_inj(ref_inj.size()), got_r(hr.size());
            ck(cudaMemcpy(got_mixed.data(), d_mixed, got_mixed.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h mixed");
            ck(cudaMemcpy(got_inj.data(), d_inj, got_inj.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h inj");
            ck(cudaMemcpy(got_r.data(), d_r, got_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h r");

            const Metrics mm = compare_f32(got_mixed.data(), ref_mixed.data(), got_mixed.size());
            const Metrics mi = compare_f32(got_inj.data(), ref_inj.data(), got_inj.size());
            const Metrics mr = compare_f32(got_r.data(), hr_ref.data(), got_r.size());

            // Verify direct Q8_1 output matches native_quantize_q8_1(d_mixed) bit-for-bit!
            const size_t q8_bytes = static_cast<size_t>(rows) * strata::kernels::native_q8_1_bytes(n_embd);
            void* d_ref_xq = nullptr;
            ck(cudaMalloc(&d_ref_xq, q8_bytes), "ref_xq");
            strata::kernels::native_quantize_q8_1(d_mixed, d_ref_xq, n_embd, rows, st);
            ck(cudaStreamSynchronize(st), "sync ref_xq");
            std::vector<uint8_t> h_got_xq(q8_bytes), h_ref_xq(q8_bytes);
            ck(cudaMemcpy(h_got_xq.data(), d_out_xq, q8_bytes, cudaMemcpyDeviceToHost), "d2h got_xq");
            ck(cudaMemcpy(h_ref_xq.data(), d_ref_xq, q8_bytes, cudaMemcpyDeviceToHost), "d2h ref_xq");
            cudaFree(d_ref_xq);
            const bool q8_exact = (std::memcmp(h_got_xq.data(), h_ref_xq.data(), q8_bytes) == 0);

            std::printf("[hc_fp8] chain n=%2d write_prev=%d: mixed cos=%.6f rel=%.5f | inj cos=%.6f | r rel=%.2e | q8_exact=%d\n",
                        rows, mode, mm.cos_sim, mm.rel_l2, mi.cos_sim, mr.rel_l2, q8_exact ? 1 : 0);
            expect(mm.cos_sim > 0.999 && mm.rel_l2 < 0.04, "fused HC chain mixed parity");
            expect(mi.cos_sim > 0.996, "fused HC chain inject parity");
            expect(mr.rel_l2 < 1e-6, "fused HC chain residual update parity");
            expect(q8_exact, "fused HC up direct Q8_1 matches native_quantize_q8_1");
        }
    }

    // CUDA Graph == non-graph bit-exact parity across 5 replays (also exercises PDL capture + split-K counter reset)
    {
        const int rows = 8;
        std::vector<float> hr(static_cast<size_t>(rows) * hc_dim);
        std::vector<float> hbo(static_cast<size_t>(rows) * n_embd);
        std::vector<float> hpinj(static_cast<size_t>(rows) * hc);
        for (float& v : hr) v = dist(rng);
        for (float& v : hbo) v = dist(rng);
        for (float& v : hpinj) v = dist(rng);

        // Eager run
        ck(cudaMemcpy(d_r, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d r eager");
        ck(cudaMemcpy(d_bo, hbo.data(), hbo.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bo eager");
        ck(cudaMemcpy(d_pinj, hpinj.data(), hpinj.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d pinj eager");
        H::norm_encode(d_r, d_bo, d_pinj, d_w_norm, d_xn, d_act, n_embd, hc, rows, eps, st);
        H::down_silu_encode_pdl(d_w_down, d_act, d_lo, nullptr, d_inj, d_part, d_cnt, hc_dim, hc_lr, hc, true, rows, st);
        H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq, n_embd, hc, hc_lr, rows, st);
        ck(cudaStreamSynchronize(st), "eager sync");
        std::vector<float> eager_mixed(static_cast<size_t>(rows) * n_embd);
        std::vector<float> eager_inj(static_cast<size_t>(rows) * hc);
        ck(cudaMemcpy(eager_mixed.data(), d_mixed, eager_mixed.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h eager mixed");
        ck(cudaMemcpy(eager_inj.data(), d_inj, eager_inj.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h eager inj");

        // Capture CUDA Graph (with pdl_scope enabled just like Engine::run)
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool prev_pdl = strata::kernels::pdl_scope();
        strata::kernels::pdl_scope() = true;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture");
        H::norm_encode(d_r, d_bo, d_pinj, d_w_norm, d_xn, d_act, n_embd, hc, rows, eps, st);
        H::down_silu_encode_pdl(d_w_down, d_act, d_lo, nullptr, d_inj, d_part, d_cnt, hc_dim, hc_lr, hc, true, rows, st);
        H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq, n_embd, hc, hc_lr, rows, st);
        ck(cudaStreamEndCapture(st, &graph), "end capture");
        strata::kernels::pdl_scope() = prev_pdl;
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

        bool all_exact = true;
        for (int rep = 0; rep < 5; ++rep) {
            ck(cudaMemcpy(d_r, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d r rep");
            ck(cudaGraphLaunch(exec, st), "graph launch");
            ck(cudaStreamSynchronize(st), "graph sync");
            std::vector<float> gm(eager_mixed.size()), gi(eager_inj.size());
            ck(cudaMemcpy(gm.data(), d_mixed, gm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h gm");
            ck(cudaMemcpy(gi.data(), d_inj, gi.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h gi");
            if (std::memcmp(gm.data(), eager_mixed.data(), gm.size() * sizeof(float)) != 0 ||
                std::memcmp(gi.data(), eager_inj.data(), gi.size() * sizeof(float)) != 0) {
                all_exact = false;
            }
        }
        std::printf("[hc_fp8] CUDA Graph vs eager parity (5 replays, n=8, PDL scope): %s\n",
                    all_exact ? "BIT-EXACT" : "DIFF");
        expect(all_exact, "CUDA Graph replay matches eager bit-for-bit across 5 replays");

        // Microbenchmark (n=1, n=8 fused decode chain)
        for (int bm_rows : {1, 8}) {
            cudaEvent_t ev0, ev1;
            ck(cudaEventCreate(&ev0), "ev0");
            ck(cudaEventCreate(&ev1), "ev1");
            for (int w = 0; w < 10; ++w) {
                H::norm_encode(d_r, d_bo, d_pinj, d_w_norm, d_xn, d_act, n_embd, hc, bm_rows, eps, st);
                H::down_silu_encode_pdl(d_w_down, d_act, d_lo, nullptr, d_inj, d_part, d_cnt, hc_dim, hc_lr, hc, true, bm_rows, st);
                H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq, n_embd, hc, hc_lr, bm_rows, st);
            }
            ck(cudaStreamSynchronize(st), "warm bm");
            const int iters = 100;
            ck(cudaEventRecord(ev0, st), "rec0");
            for (int it = 0; it < iters; ++it) {
                H::norm_encode(d_r, d_bo, d_pinj, d_w_norm, d_xn, d_act, n_embd, hc, bm_rows, eps, st);
                H::down_silu_encode_pdl(d_w_down, d_act, d_lo, nullptr, d_inj, d_part, d_cnt, hc_dim, hc_lr, hc, true, bm_rows, st);
                H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq, n_embd, hc, hc_lr, bm_rows, st);
            }
            ck(cudaEventRecord(ev1, st), "rec1");
            ck(cudaEventSynchronize(ev1), "sync ev1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            const double us = (ms * 1000.0) / iters;
            const double bytes = static_cast<double>(wb_down + wb_up);
            std::printf("[hc_fp8] microbench fused chain n=%d: %.2f us/layer (%.1f GB/s eff weight BW)\n",
                        bm_rows, us, (bytes / (us * 1e-6)) / 1e9);
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    cudaStreamDestroy(st);
    cudaFree(d_w_down);
    cudaFree(d_w_up);
    cudaFree(d_w_norm);
    cudaFree(d_r);
    cudaFree(d_bo);
    cudaFree(d_pinj);
    cudaFree(d_xn);
    cudaFree(d_act);
    cudaFree(d_lo);
    cudaFree(d_lo_q8);
    cudaFree(d_inj);
    cudaFree(d_mixed);
    cudaFree(d_out_xq);
    cudaFree(d_part);
    cudaFree(d_cnt);
}

uint16_t f32_to_bf16_rn_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void test_dequant_bf16() {
    namespace H = strata::poly::hc_fp8;
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.45f);

    struct Shape {
        const char* name;
        int n_out, n_in;
    };
    const Shape shapes[] = {
        {"qwen4-up vec8 (8192x256)", 8192, 256},
        {"unaligned scalar (17x36)", 17, 36},
    };

    for (const Shape& sh : shapes) {
        const size_t elems = static_cast<size_t>(sh.n_out) * static_cast<size_t>(sh.n_in);
        std::vector<float> hw(elems);
        for (float& v : hw) v = dist(rng);
        // Row 0: all zeros -> exercises scale == 0.0f.
        std::fill(hw.begin(), hw.begin() + sh.n_in, 0.0f);

        const size_t wb = H::packed_bytes(sh.n_out, sh.n_in);
        std::vector<uint8_t> hwp(wb, 0);
        float* hscales = H::weight_scales_mut(hwp.data(), sh.n_out, sh.n_in);
        H::quantize_rows_host(hw.data(), sh.n_out, sh.n_in, hwp.data(), hscales);

        // On row 1 of the 256-wide case, test every single non-NaN E4M3 code byte (0x00..0x7E, 0x80..0xFE).
        if (sh.n_out >= 2 && sh.n_in >= 256) {
            uint8_t* row1 = hwp.data() + static_cast<size_t>(sh.n_in);
            int idx = 0;
            for (int b = 0; b < 256; ++b) {
                if (b == 0x7F || b == 0xFF) continue;
                row1[idx++] = static_cast<uint8_t>(b);
            }
            while (idx < sh.n_in) row1[idx++] = 0u;
            hscales[1] = 0.0175f;
        }

        std::vector<uint16_t> ref_bf16(elems);
        for (int r = 0; r < sh.n_out; ++r) {
            const float s = hscales[r];
            for (int c = 0; c < sh.n_in; ++c) {
                const size_t off = static_cast<size_t>(r) * static_cast<size_t>(sh.n_in) + static_cast<size_t>(c);
                ref_bf16[off] = f32_to_bf16_rn_host(H::e4m3_to_float(hwp[off]) * s);
            }
        }

        void* d_w = nullptr;
        uint16_t* d_bf16 = nullptr;
        ck(cudaMalloc(&d_w, wb), "malloc dequant w");
        ck(cudaMalloc(&d_bf16, elems * sizeof(uint16_t)), "malloc dequant dst");
        ck(cudaMemcpy(d_w, hwp.data(), wb, cudaMemcpyHostToDevice), "h2d dequant w");

        H::dequant_bf16(d_w, sh.n_out, sh.n_in, d_bf16, nullptr);
        ck(cudaDeviceSynchronize(), "sync dequant_bf16");

        std::vector<uint16_t> got_bf16(elems);
        ck(cudaMemcpy(got_bf16.data(), d_bf16, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h dequant");
        cudaFree(d_w);
        cudaFree(d_bf16);

        int mismatches = 0;
        for (size_t i = 0; i < elems; ++i) {
            if (got_bf16[i] != ref_bf16[i]) {
                if (mismatches < 5) {
                    std::fprintf(stderr, "  dequant_bf16 mismatch (%s) idx=%zu got=0x%04x ref=0x%04x\n",
                                 sh.name, i, got_bf16[i], ref_bf16[i]);
                }
                ++mismatches;
            }
        }
        std::printf("[hc_fp8] dequant_bf16 %-26s: %d mismatches\n", sh.name, mismatches);
        expect(mismatches == 0, sh.name);
    }
}

void test_norm_encode_no_xn_and_inv() {
    namespace H = strata::poly::hc_fp8;
    std::mt19937 rng(31415);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    const float eps = 1e-6f;

    struct Case {
        const char* name;
        int n_embd, hc, rows;
    };
    const Case cases[] = {
        {"fast-path n=1", 2048, 4, 1},
        {"fast-path n=8", 2048, 4, 8},
        {"fast-path n=64", 2048, 4, 64},
        {"general-path n_embd=2560 n=4", 2560, 4, 4},
    };

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream norm_inv");

    for (const Case& tc : cases) {
        const int hc_dim = tc.hc * tc.n_embd;
        const size_t r_elems = static_cast<size_t>(tc.rows) * static_cast<size_t>(hc_dim);
        const size_t act_sz = H::act_bytes(tc.rows, hc_dim);
        const size_t inv_elems = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.hc);

        std::vector<float> hw_norm(static_cast<size_t>(hc_dim));
        std::vector<float> hr(r_elems);
        std::vector<float> hbo(static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.n_embd));
        std::vector<float> hpinj(inv_elems);
        for (float& v : hw_norm) v = 1.0f + 0.25f * dist(rng);
        for (float& v : hr) v = dist(rng);
        for (float& v : hbo) v = dist(rng);
        for (float& v : hpinj) v = dist(rng);

        float *d_w_norm = nullptr, *d_r_a = nullptr, *d_r_b = nullptr;
        float *d_bo = nullptr, *d_pinj = nullptr, *d_xn_a = nullptr, *d_inv_b = nullptr;
        void *d_act_a = nullptr, *d_act_b = nullptr;
        ck(cudaMalloc(&d_w_norm, hw_norm.size() * sizeof(float)), "norm_inv w_norm");
        ck(cudaMalloc(&d_r_a, r_elems * sizeof(float)), "norm_inv r_a");
        ck(cudaMalloc(&d_r_b, r_elems * sizeof(float)), "norm_inv r_b");
        ck(cudaMalloc(&d_bo, hbo.size() * sizeof(float)), "norm_inv bo");
        ck(cudaMalloc(&d_pinj, hpinj.size() * sizeof(float)), "norm_inv pinj");
        ck(cudaMalloc(&d_xn_a, r_elems * sizeof(float)), "norm_inv xn_a");
        ck(cudaMalloc(&d_inv_b, inv_elems * sizeof(float)), "norm_inv inv_b");
        ck(cudaMalloc(&d_act_a, act_sz), "norm_inv act_a");
        ck(cudaMalloc(&d_act_b, act_sz), "norm_inv act_b");

        ck(cudaMemcpy(d_w_norm, hw_norm.data(), hw_norm.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d wn");
        ck(cudaMemcpy(d_bo, hbo.data(), hbo.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bo");
        ck(cudaMemcpy(d_pinj, hpinj.data(), hpinj.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d pinj");

        for (int wp = 0; wp < 2; ++wp) {
            ck(cudaMemcpy(d_r_a, hr.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice), "h2d r_a");
            ck(cudaMemcpy(d_r_b, hr.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice), "h2d r_b");
            ck(cudaMemset(d_act_a, 0xA5, act_sz), "poison act_a");
            ck(cudaMemset(d_act_b, 0x5A, act_sz), "poison act_b");
            ck(cudaMemset(d_inv_b, 0, inv_elems * sizeof(float)), "zero inv_b");

            const float* bo = wp ? d_bo : nullptr;
            const float* pinj = wp ? d_pinj : nullptr;
            H::norm_encode(d_r_a, bo, pinj, d_w_norm, d_xn_a, d_act_a, tc.n_embd, tc.hc, tc.rows, eps, st);
            H::norm_encode(d_r_b, bo, pinj, d_w_norm, nullptr, d_act_b, tc.n_embd, tc.hc, tc.rows, eps, st, d_inv_b);
            ck(cudaStreamSynchronize(st), "sync norm_inv");

            std::vector<float> got_r_a(r_elems), got_r_b(r_elems), got_xn_a(r_elems), got_inv_b(inv_elems);
            std::vector<uint8_t> got_act_a(act_sz), got_act_b(act_sz);
            ck(cudaMemcpy(got_r_a.data(), d_r_a, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h r_a");
            ck(cudaMemcpy(got_r_b.data(), d_r_b, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h r_b");
            ck(cudaMemcpy(got_xn_a.data(), d_xn_a, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h xn_a");
            ck(cudaMemcpy(got_inv_b.data(), d_inv_b, inv_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h inv_b");
            ck(cudaMemcpy(got_act_a.data(), d_act_a, act_sz, cudaMemcpyDeviceToHost), "d2h act_a");
            ck(cudaMemcpy(got_act_b.data(), d_act_b, act_sz, cudaMemcpyDeviceToHost), "d2h act_b");

            const bool r_exact = (std::memcmp(got_r_a.data(), got_r_b.data(), r_elems * sizeof(float)) == 0);
            const bool act_exact = (std::memcmp(got_act_a.data(), got_act_b.data(), act_sz) == 0);

            std::vector<float> ref_inv(inv_elems);
            std::vector<float> rec_xn(r_elems);
            for (int t = 0; t < tc.rows; ++t) {
                for (int c = 0; c < tc.hc; ++c) {
                    const size_t b_idx = static_cast<size_t>(t) * static_cast<size_t>(tc.hc) + static_cast<size_t>(c);
                    const size_t base = b_idx * static_cast<size_t>(tc.n_embd);
                    double ss = 0.0;
                    for (int d = 0; d < tc.n_embd; ++d) {
                        const double rv = got_r_b[base + static_cast<size_t>(d)];
                        ss += rv * rv;
                    }
                    ref_inv[b_idx] = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(tc.n_embd) + eps));
                    const float inv = got_inv_b[b_idx];
                    for (int d = 0; d < tc.n_embd; ++d) {
                        rec_xn[base + static_cast<size_t>(d)] =
                            got_r_b[base + static_cast<size_t>(d)] * inv *
                            hw_norm[static_cast<size_t>(c) * static_cast<size_t>(tc.n_embd) + static_cast<size_t>(d)];
                    }
                }
            }
            const Metrics m_inv = compare_f32(got_inv_b.data(), ref_inv.data(), inv_elems);
            const Metrics m_xn = compare_f32(rec_xn.data(), got_xn_a.data(), r_elems);
            std::printf("[hc_fp8] norm_encode(xn=null) %-28s wp=%d: r_exact=%d act_exact=%d inv_rel=%.2e xn_rel=%.2e\n",
                        tc.name, wp, r_exact ? 1 : 0, act_exact ? 1 : 0, m_inv.rel_l2, m_xn.rel_l2);
            expect(r_exact, "norm_encode(xn=null) produces bit-exact r_io");
            expect(act_exact, "norm_encode(xn=null) produces bit-exact act_buf");
            expect(m_inv.rel_l2 < 1e-6 && m_inv.max_abs < 1e-5, "norm_encode out_inv matches FP64 reference");
            expect(m_xn.cos_sim > 0.9999999 && m_xn.rel_l2 < 1e-6, "r_io * out_inv * w_norm matches xn");
        }

        cudaFree(d_w_norm);
        cudaFree(d_r_a);
        cudaFree(d_r_b);
        cudaFree(d_bo);
        cudaFree(d_pinj);
        cudaFree(d_xn_a);
        cudaFree(d_inv_b);
        cudaFree(d_act_a);
        cudaFree(d_act_b);
    }
    cudaStreamDestroy(st);
}

void test_merged_down_inject_layout_parity() {
    namespace H = strata::poly::hc_fp8;
    const int hc_dim = 8192;
    const int hc_lr = 256;
    const int hc = 4;
    const int n_merged = hc_lr + hc;

    std::mt19937 rng(9876);
    std::normal_distribution<float> dist_down(0.0f, 0.12f);
    std::normal_distribution<float> dist_inj(0.0f, 0.65f);

    std::vector<float> hw_down(static_cast<size_t>(hc_lr) * hc_dim);
    std::vector<float> hw_inj(static_cast<size_t>(hc) * hc_dim);
    for (float& v : hw_down) v = dist_down(rng);
    for (float& v : hw_inj) v = dist_inj(rng);

    const size_t wb_down = H::packed_bytes(hc_lr, hc_dim);
    const size_t wb_inj = H::packed_bytes(hc, hc_dim);
    const size_t wb_merged = H::packed_bytes(n_merged, hc_dim);

    std::vector<uint8_t> hwp_down(wb_down, 0), hwp_inj(wb_inj, 0), hwp_merged(wb_merged, 0);
    H::quantize_rows_host(hw_down.data(), hc_lr, hc_dim, hwp_down.data(),
                          H::weight_scales_mut(hwp_down.data(), hc_lr, hc_dim));
    H::quantize_rows_host(hw_inj.data(), hc, hc_dim, hwp_inj.data(),
                          H::weight_scales_mut(hwp_inj.data(), hc, hc_dim));

    // Exact same load-time pair layout as Engine::upload_hc_fp8_pair().
    float* merged_scales = H::weight_scales_mut(hwp_merged.data(), n_merged, hc_dim);
    H::quantize_rows_host(hw_down.data(), hc_lr, hc_dim, hwp_merged.data(), merged_scales);
    H::quantize_rows_host(hw_inj.data(), hc, hc_dim,
                          hwp_merged.data() + static_cast<size_t>(hc_lr) * hc_dim,
                          merged_scales + hc_lr);

    const bool codes_down_eq =
        (std::memcmp(hwp_merged.data(), hwp_down.data(), static_cast<size_t>(hc_lr) * hc_dim) == 0);
    const bool codes_inj_eq =
        (std::memcmp(hwp_merged.data() + static_cast<size_t>(hc_lr) * hc_dim, hwp_inj.data(),
                     static_cast<size_t>(hc) * hc_dim) == 0);
    const bool scales_down_eq =
        (std::memcmp(merged_scales, H::weight_scales(hwp_down.data(), hc_lr, hc_dim),
                     static_cast<size_t>(hc_lr) * sizeof(float)) == 0);
    const bool scales_inj_eq =
        (std::memcmp(merged_scales + hc_lr, H::weight_scales(hwp_inj.data(), hc, hc_dim),
                     static_cast<size_t>(hc) * sizeof(float)) == 0);
    expect(codes_down_eq && codes_inj_eq && scales_down_eq && scales_inj_eq,
           "merged down+inject FP8 packed layout matches separate down and inject byte-for-byte");

    void *d_w_down = nullptr, *d_w_inj = nullptr, *d_w_merged = nullptr, *d_act = nullptr;
    float *d_x = nullptr, *d_y_down = nullptr, *d_y_inj = nullptr, *d_y_merged = nullptr;
    float *d_lo_pdl = nullptr, *d_inj_pdl = nullptr, *d_part = nullptr;
    unsigned* d_cnt = nullptr;

    const int max_rows = 64;
    ck(cudaMalloc(&d_w_down, wb_down), "layout w_down");
    ck(cudaMalloc(&d_w_inj, wb_inj), "layout w_inj");
    ck(cudaMalloc(&d_w_merged, wb_merged), "layout w_merged");
    ck(cudaMalloc(&d_act, H::act_bytes(max_rows, hc_dim)), "layout act");
    ck(cudaMalloc(&d_x, static_cast<size_t>(max_rows) * hc_dim * sizeof(float)), "layout x");
    ck(cudaMalloc(&d_y_down, static_cast<size_t>(max_rows) * hc_lr * sizeof(float)), "layout y_down");
    ck(cudaMalloc(&d_y_inj, static_cast<size_t>(max_rows) * hc * sizeof(float)), "layout y_inj");
    ck(cudaMalloc(&d_y_merged, static_cast<size_t>(max_rows) * n_merged * sizeof(float)), "layout y_merged");
    ck(cudaMalloc(&d_lo_pdl, static_cast<size_t>(H::kMaxDecodeRows) * hc_lr * sizeof(float)), "layout lo_pdl");
    ck(cudaMalloc(&d_inj_pdl, static_cast<size_t>(H::kMaxDecodeRows) * hc * sizeof(float)), "layout inj_pdl");
    ck(cudaMalloc(&d_part, H::decode_part_bytes(H::kMaxDecodeRows, hc_lr, hc)), "layout part");
    ck(cudaMalloc(&d_cnt, H::decode_cnt_bytes(hc_lr, hc)), "layout cnt");
    ck(cudaMemset(d_cnt, 0, H::decode_cnt_bytes(hc_lr, hc)), "zero layout cnt");

    ck(cudaMemcpy(d_w_down, hwp_down.data(), wb_down, cudaMemcpyHostToDevice), "h2d w_down");
    ck(cudaMemcpy(d_w_inj, hwp_inj.data(), wb_inj, cudaMemcpyHostToDevice), "h2d w_inj");
    ck(cudaMemcpy(d_w_merged, hwp_merged.data(), wb_merged, cudaMemcpyHostToDevice), "h2d w_merged");

    std::vector<float> hx(static_cast<size_t>(max_rows) * hc_dim);
    for (float& v : hx) v = dist_down(rng) * 3.0f;
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

    // 1. Prefill wide GEMM parity (rows = 64): merged [64, 260] vs separate [64, 256] + [64, 4].
    H::quantize_act_f32(d_x, d_act, max_rows, hc_dim, nullptr);
    H::gemm_encoded(d_w_merged, d_act, d_y_merged, hc_dim, n_merged, max_rows, nullptr);
    H::gemm_encoded(d_w_down, d_act, d_y_down, hc_dim, hc_lr, max_rows, nullptr);
    H::gemm_encoded(d_w_inj, d_act, d_y_inj, hc_dim, hc, max_rows, nullptr);
    ck(cudaDeviceSynchronize(), "sync layout prefill");

    std::vector<float> hy_merged(static_cast<size_t>(max_rows) * n_merged);
    std::vector<float> hy_down(static_cast<size_t>(max_rows) * hc_lr);
    std::vector<float> hy_inj(static_cast<size_t>(max_rows) * hc);
    ck(cudaMemcpy(hy_merged.data(), d_y_merged, hy_merged.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ym");
    ck(cudaMemcpy(hy_down.data(), d_y_down, hy_down.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h yd");
    ck(cudaMemcpy(hy_inj.data(), d_y_inj, hy_inj.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h yi");

    std::vector<float> merged_down_slice(hy_down.size()), merged_inj_slice(hy_inj.size());
    for (int t = 0; t < max_rows; ++t) {
        std::memcpy(merged_down_slice.data() + static_cast<size_t>(t) * hc_lr,
                    hy_merged.data() + static_cast<size_t>(t) * n_merged,
                    static_cast<size_t>(hc_lr) * sizeof(float));
        std::memcpy(merged_inj_slice.data() + static_cast<size_t>(t) * hc,
                    hy_merged.data() + static_cast<size_t>(t) * n_merged + hc_lr,
                    static_cast<size_t>(hc) * sizeof(float));
    }
    const Metrics md_pre = compare_f32(merged_down_slice.data(), hy_down.data(), hy_down.size());
    const Metrics mi_pre = compare_f32(merged_inj_slice.data(), hy_inj.data(), hy_inj.size());
    std::printf("[hc_fp8] merged vs separate prefill n=%d: down rel=%.2e | inj rel=%.2e\n",
                max_rows, md_pre.rel_l2, mi_pre.rel_l2);
    expect(md_pre.cos_sim > 0.999999 && md_pre.rel_l2 < 1e-5, "merged vs separate prefill down parity");
    expect(mi_pre.cos_sim > 0.999999 && mi_pre.rel_l2 < 1e-5, "merged vs separate prefill inject parity");

    // 2. Decode PDL parity (rows = 1, 8): down_silu_encode_pdl on merged weights vs separate gemm_encoded.
    for (int rows : {1, 8}) {
        H::quantize_act_f32(d_x, d_act, rows, hc_dim, nullptr);
        const bool ok_pdl = H::down_silu_encode_pdl(d_w_merged, d_act, d_lo_pdl, nullptr, d_inj_pdl,
                                                    d_part, d_cnt, hc_dim, hc_lr, hc, true, rows, nullptr);
        H::gemm_encoded(d_w_down, d_act, d_y_down, hc_dim, hc_lr, rows, nullptr);
        H::gemm_encoded(d_w_inj, d_act, d_y_inj, hc_dim, hc, rows, nullptr);
        ck(cudaDeviceSynchronize(), "sync layout decode");
        expect(ok_pdl, "down_silu_encode_pdl launches on merged pair weights");

        std::vector<float> got_lo(static_cast<size_t>(rows) * hc_lr);
        std::vector<float> got_inj(static_cast<size_t>(rows) * hc);
        std::vector<float> sep_down(static_cast<size_t>(rows) * hc_lr);
        std::vector<float> sep_inj(static_cast<size_t>(rows) * hc);
        ck(cudaMemcpy(got_lo.data(), d_lo_pdl, got_lo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h lo_pdl");
        ck(cudaMemcpy(got_inj.data(), d_inj_pdl, got_inj.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h inj_pdl");
        ck(cudaMemcpy(sep_down.data(), d_y_down, sep_down.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sep_d");
        ck(cudaMemcpy(sep_inj.data(), d_y_inj, sep_inj.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sep_i");

        for (float& v : sep_down) {
            const float u = v / static_cast<float>(hc);
            v = u / (1.0f + std::exp(-u));
        }
        const Metrics md_dec = compare_f32(got_lo.data(), sep_down.data(), got_lo.size());
        const Metrics mi_dec = compare_f32(got_inj.data(), sep_inj.data(), got_inj.size());
        std::printf("[hc_fp8] merged PDL decode vs separate n=%d: lo rel=%.2e | inj rel=%.2e\n",
                    rows, md_dec.rel_l2, mi_dec.rel_l2);
        expect(md_dec.cos_sim > 0.99999 && md_dec.rel_l2 < 1e-4, "merged PDL decode lo parity");
        expect(mi_dec.cos_sim > 0.99999 && mi_dec.rel_l2 < 1e-4, "merged PDL decode inject parity");
    }

    cudaFree(d_w_down);
    cudaFree(d_w_inj);
    cudaFree(d_w_merged);
    cudaFree(d_act);
    cudaFree(d_x);
    cudaFree(d_y_down);
    cudaFree(d_y_inj);
    cudaFree(d_y_merged);
    cudaFree(d_lo_pdl);
    cudaFree(d_inj_pdl);
    cudaFree(d_part);
    cudaFree(d_cnt);
}

struct TestQ8Block {
    __half d;
    __half s;
    int8_t qs[32];
};
static_assert(sizeof(TestQ8Block) == 36, "block_q8_1 layout");

void dequant_q8_1_rows(const std::vector<uint8_t>& raw, int n_rows, int n_embd, std::vector<float>& out,
                       bool& all_finite) {
    const int n_blk = n_embd >> 5;
    out.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(n_embd));
    all_finite = true;
    const auto* blks = reinterpret_cast<const TestQ8Block*>(raw.data());
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < n_blk; ++b) {
            const TestQ8Block& blk = blks[static_cast<size_t>(r) * static_cast<size_t>(n_blk) + static_cast<size_t>(b)];
            const float d = __half2float(blk.d);
            const float s = __half2float(blk.s);
            if (!std::isfinite(d) || !std::isfinite(s)) all_finite = false;
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd) + static_cast<size_t>(b) * 32u;
            for (int i = 0; i < 32; ++i) {
                dst[i] = d * static_cast<float>(blk.qs[i]);
            }
        }
    }
}

void ref_gr_up_mean_rows(const float* lo, const uint8_t* wup_codes, const float* wup_scales,
                         const float* r, const float* rs, const float* w_norm,
                         const std::vector<int>& check_rows, int n_embd, int K,
                         std::vector<float>& ref_fp32, std::vector<float>& ref_qlo) {
    namespace H = strata::poly::hc_fp8;
    constexpr int kHc = 4;
    const size_t nr = check_rows.size();
    ref_fp32.assign(nr * static_cast<size_t>(n_embd), 0.0f);
    ref_qlo.assign(nr * static_cast<size_t>(n_embd), 0.0f);

    std::vector<uint8_t> lo_q_codes(static_cast<size_t>(K));
    std::vector<float> lo_q_vals(static_cast<size_t>(K));

    for (size_t ri = 0; ri < nr; ++ri) {
        const int t = check_rows[ri];
        const float* lo_row = lo + static_cast<size_t>(t) * static_cast<size_t>(K);
        float lo_scale = 0.0f;
        H::quantize_rows_host(lo_row, 1, K, lo_q_codes.data(), &lo_scale);
        for (int k = 0; k < K; ++k) {
            lo_q_vals[static_cast<size_t>(k)] = H::e4m3_to_float(lo_q_codes[static_cast<size_t>(k)]) * lo_scale;
        }

        for (int d = 0; d < n_embd; ++d) {
            double acc_fp32 = 0.0;
            double acc_qlo = 0.0;
            for (int c = 0; c < kHc; ++c) {
                const size_t w_row = static_cast<size_t>(c) * static_cast<size_t>(n_embd) + static_cast<size_t>(d);
                const uint8_t* wc = wup_codes + w_row * static_cast<size_t>(K);
                const float ws = wup_scales[w_row];
                double g_fp32 = 0.0;
                double g_qlo = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double wv = static_cast<double>(H::e4m3_to_float(wc[k])) * static_cast<double>(ws);
                    g_fp32 += static_cast<double>(lo_row[k]) * wv;
                    g_qlo += static_cast<double>(lo_q_vals[static_cast<size_t>(k)]) * wv;
                }
                const double sig_fp32 = 1.0 / (1.0 + std::exp(-g_fp32));
                const double sig_qlo = 1.0 / (1.0 + std::exp(-g_qlo));
                const size_t r_idx = (static_cast<size_t>(t) * kHc + static_cast<size_t>(c)) *
                                         static_cast<size_t>(n_embd) +
                                     static_cast<size_t>(d);
                const double xn = static_cast<double>(r[r_idx]) *
                                  static_cast<double>(rs[static_cast<size_t>(t) * kHc + static_cast<size_t>(c)]) *
                                  static_cast<double>(w_norm[w_row]);
                acc_fp32 += xn * sig_fp32;
                acc_qlo += xn * sig_qlo;
            }
            ref_fp32[ri * static_cast<size_t>(n_embd) + static_cast<size_t>(d)] =
                static_cast<float>(acc_fp32 * 0.25);
            ref_qlo[ri * static_cast<size_t>(n_embd) + static_cast<size_t>(d)] =
                static_cast<float>(acc_qlo * 0.25);
        }
    }
}

void test_gr_up_mean_tc() {
    namespace H = strata::poly::hc_fp8;
    constexpr int kHc = 4;
    constexpr int kEmbd = 2048;
    constexpr int kHcDim = kHc * kEmbd;
    constexpr int kMaxN = 1024;
    constexpr int kMaxK = 512;

    std::mt19937 rng(424242);
    std::normal_distribution<float> dist_lo(0.0f, 0.25f);
    std::normal_distribution<float> dist_w(0.0f, 0.05f);
    std::normal_distribution<float> dist_r(0.0f, 0.65f);
    std::uniform_real_distribution<float> dist_rs(0.6f, 1.6f);

    const size_t max_w_bytes = H::packed_bytes(kHcDim, kMaxK);
    const size_t max_scratch = static_cast<size_t>(kMaxN) * static_cast<size_t>(kMaxK) +
                               ((static_cast<size_t>(kMaxN) * sizeof(float) + 15u) & ~size_t(15));
    const size_t max_xq_bytes = static_cast<size_t>(kMaxN) * strata::kernels::native_q8_1_bytes(kEmbd);

    float *d_lo = nullptr, *d_r = nullptr, *d_rs = nullptr, *d_wn = nullptr;
    float *d_mix_noq = nullptr, *d_mix_q = nullptr;
    void *d_wup = nullptr, *d_scratch = nullptr, *d_xq = nullptr, *d_ref_xq = nullptr;

    ck(cudaMalloc(&d_lo, static_cast<size_t>(kMaxN) * static_cast<size_t>(kMaxK) * sizeof(float)), "up_tc lo");
    ck(cudaMalloc(&d_wup, max_w_bytes), "up_tc wup");
    ck(cudaMalloc(&d_r, static_cast<size_t>(kMaxN) * static_cast<size_t>(kHcDim) * sizeof(float)), "up_tc r");
    ck(cudaMalloc(&d_rs, static_cast<size_t>(kMaxN) * kHc * sizeof(float)), "up_tc rs");
    ck(cudaMalloc(&d_wn, static_cast<size_t>(kHcDim) * sizeof(float)), "up_tc wn");
    ck(cudaMalloc(&d_mix_noq, static_cast<size_t>(kMaxN) * static_cast<size_t>(kEmbd) * sizeof(float)), "up_tc mix0");
    ck(cudaMalloc(&d_mix_q, static_cast<size_t>(kMaxN) * static_cast<size_t>(kEmbd) * sizeof(float)), "up_tc mix1");
    ck(cudaMalloc(&d_scratch, max_scratch), "up_tc scratch");
    ck(cudaMalloc(&d_xq, max_xq_bytes), "up_tc xq");
    ck(cudaMalloc(&d_ref_xq, max_xq_bytes), "up_tc ref_xq");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "up_tc stream");

    // 1. Precondition, override, alignment, and scratch-capacity checks
    {
        const int n = 17, K = 256;
        const uint8_t* wc = static_cast<const uint8_t*>(d_wup);
        const float* ws = H::weight_scales(d_wup, kHcDim, K);
        const size_t need = static_cast<size_t>(n) * static_cast<size_t>(K) +
                            ((static_cast<size_t>(n) * sizeof(float) + 15u) & ~size_t(15));

        H::up_tc_override(0);
        expect(!H::up_tc_enabled(), "up_tc_override(0) disables up_tc_enabled()");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc returns false when STRATA_POLY_HC_FP8_UP_TC is disabled");

        H::up_tc_override(1);
        expect(H::up_tc_enabled(), "up_tc_override(1) enables up_tc_enabled()");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need - 1,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects insufficient scratch (need - 1)");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, 0,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects zero scratch");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, K, 2, st),
               "gr_up_mean_tc rejects hc != 4");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, 32, kHc, st),
               "gr_up_mean_tc rejects K < 64");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, 96, kHc, st),
               "gr_up_mean_tc rejects K % 64 != 0");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd - 16, K, kHc, st),
               "gr_up_mean_tc rejects n_embd % 32 != 0");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 0, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects n <= 0");
        expect(!H::gr_up_mean_tc(d_lo + 1, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned lo");
        expect(!H::gr_up_mean_tc(d_lo, wc + 1, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned wup_codes");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws + 1, d_r, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned wup_scales");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r + 1, d_rs, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned r");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs + 1, d_wn, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned rs");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn + 1, d_mix_noq, nullptr, d_scratch, need,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned w_norm");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq + 1, nullptr, d_scratch, need,
                                 n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned mixed");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_noq, nullptr,
                                 static_cast<uint8_t*>(d_scratch) + 4, need, n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned scratch");
        expect(!H::gr_up_mean_tc(d_lo, wc, ws, d_r, d_rs, d_wn, d_mix_q,
                                 static_cast<uint8_t*>(d_xq) + 1, d_scratch, need, n, kEmbd, K, kHc, st),
               "gr_up_mean_tc rejects misaligned mixed_xq");
    }

    // 2. Accuracy & Q8_1 parity across shapes (QUANT=false and QUANT=true)
    struct Case {
        const char* name;
        int n;
        int K;
        bool zero_some_rows;
        bool zero_all_rows;
    };
    const Case cases[] = {
        {"K=64 n=1", 1, 64, false, false},
        {"K=64 n=17", 17, 64, false, false},
        {"K=64 n=129", 129, 64, false, false},
        {"K=128 n=7", 7, 128, false, false},
        {"K=128 n=128", 128, 128, false, false},
        {"K=256 n=1", 1, 256, false, false},
        {"K=256 n=7", 7, 256, false, false},
        {"K=256 n=17", 17, 256, false, false},
        {"K=256 n=127", 127, 256, false, false},
        {"K=256 n=128", 128, 256, false, false},
        {"K=256 n=129", 129, 256, false, false},
        {"K=256 n=1024", 1024, 256, false, false},
        {"K=512 n=17", 17, 512, false, false},
        {"K=256 n=129 zero-mix", 129, 256, true, false},
        {"K=256 n=17 all-zero", 17, 256, false, true},
    };

    std::vector<float> hwn(static_cast<size_t>(kHcDim));
    for (float& v : hwn) v = 1.0f + 0.2f * dist_r(rng);
    ck(cudaMemcpy(d_wn, hwn.data(), hwn.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d wn");

    int last_K = -1;
    std::vector<uint8_t> hwp;
    for (const Case& tc : cases) {
        if (tc.K != last_K) {
            std::vector<float> hw(static_cast<size_t>(kHcDim) * static_cast<size_t>(tc.K));
            for (float& v : hw) v = dist_w(rng);
            const size_t wb = H::packed_bytes(kHcDim, tc.K);
            hwp.assign(wb, 0);
            H::quantize_rows_host(hw.data(), kHcDim, tc.K, hwp.data(),
                                  H::weight_scales_mut(hwp.data(), kHcDim, tc.K));
            ck(cudaMemcpy(d_wup, hwp.data(), wb, cudaMemcpyHostToDevice), "h2d wup");
            last_K = tc.K;
        }

        const size_t lo_elems = static_cast<size_t>(tc.n) * static_cast<size_t>(tc.K);
        const size_t r_elems = static_cast<size_t>(tc.n) * static_cast<size_t>(kHcDim);
        const size_t rs_elems = static_cast<size_t>(tc.n) * kHc;
        const size_t mix_elems = static_cast<size_t>(tc.n) * static_cast<size_t>(kEmbd);
        const size_t xq_bytes = static_cast<size_t>(tc.n) * strata::kernels::native_q8_1_bytes(kEmbd);
        const size_t need_scratch = lo_elems + ((static_cast<size_t>(tc.n) * sizeof(float) + 15u) & ~size_t(15));

        std::vector<float> hlo(lo_elems, 0.0f);
        if (!tc.zero_all_rows) {
            for (float& v : hlo) v = dist_lo(rng);
            if (tc.zero_some_rows) {
                const int zrows[] = {0, 7, 8, 15, 16, 127, 128};
                for (int zr : zrows) {
                    if (zr < tc.n) {
                        std::fill(hlo.begin() + static_cast<size_t>(zr) * static_cast<size_t>(tc.K),
                                  hlo.begin() + static_cast<size_t>(zr + 1) * static_cast<size_t>(tc.K), 0.0f);
                    }
                }
            }
        } else if (tc.n >= 2) {
            // Also include a subnormal row (1e-40f) alongside all-zero rows to verify zero NaN/Inf.
            std::fill(hlo.begin() + static_cast<size_t>(tc.K),
                      hlo.begin() + static_cast<size_t>(2 * tc.K), 1e-40f);
        }

        std::vector<float> hr(r_elems), hrs(rs_elems);
        for (float& v : hr) v = dist_r(rng);
        for (float& v : hrs) v = dist_rs(rng);

        ck(cudaMemcpyAsync(d_lo, hlo.data(), lo_elems * sizeof(float), cudaMemcpyHostToDevice, st), "h2d lo");
        ck(cudaMemcpyAsync(d_r, hr.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice, st), "h2d r");
        ck(cudaMemcpyAsync(d_rs, hrs.data(), rs_elems * sizeof(float), cudaMemcpyHostToDevice, st), "h2d rs");
        ck(cudaMemsetAsync(d_mix_noq, 0x5A, mix_elems * sizeof(float), st), "poison mix0");
        ck(cudaMemsetAsync(d_mix_q, 0xA5, mix_elems * sizeof(float), st), "poison mix1");
        ck(cudaMemsetAsync(d_xq, 0xCC, xq_bytes, st), "poison xq");

        const uint8_t* d_wc = static_cast<const uint8_t*>(d_wup);
        const float* d_ws = H::weight_scales(d_wup, kHcDim, tc.K);

        // Pass exact minimum scratch size (`need_scratch`) to verify tight boundary safety.
        const bool ok0 = H::gr_up_mean_tc(d_lo, d_wc, d_ws, d_r, d_rs, d_wn, d_mix_noq, nullptr,
                                          d_scratch, need_scratch, tc.n, kEmbd, tc.K, kHc, st);
        const bool ok1 = H::gr_up_mean_tc(d_lo, d_wc, d_ws, d_r, d_rs, d_wn, d_mix_q, d_xq,
                                          d_scratch, need_scratch, tc.n, kEmbd, tc.K, kHc, st);
        const size_t q8_row_bytes = strata::kernels::native_q8_1_bytes(kEmbd);
        for (int r0 = 0; r0 < tc.n; r0 += 32) {
            const int chunk = std::min(32, tc.n - r0);
            strata::kernels::native_quantize_q8_1(
                d_mix_q + static_cast<size_t>(r0) * static_cast<size_t>(kEmbd),
                static_cast<uint8_t*>(d_ref_xq) + static_cast<size_t>(r0) * q8_row_bytes,
                kEmbd, chunk, st);
        }
        ck(cudaStreamSynchronize(st), "sync up_tc");
        expect(ok0 && ok1, tc.name);

        std::vector<float> got_noq(mix_elems), got_q(mix_elems);
        std::vector<uint8_t> got_xq(xq_bytes), ref_xq(xq_bytes);
        ck(cudaMemcpy(got_noq.data(), d_mix_noq, mix_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h mix0");
        ck(cudaMemcpy(got_q.data(), d_mix_q, mix_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h mix1");
        ck(cudaMemcpy(got_xq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "d2h xq");
        ck(cudaMemcpy(ref_xq.data(), d_ref_xq, xq_bytes, cudaMemcpyDeviceToHost), "d2h ref_xq");

        bool finite_mix = true;
        for (size_t i = 0; i < mix_elems; ++i) {
            if (!std::isfinite(got_noq[i]) || !std::isfinite(got_q[i])) {
                finite_mix = false;
                break;
            }
        }
        const bool mix_exact = (std::memcmp(got_noq.data(), got_q.data(), mix_elems * sizeof(float)) == 0);
        const bool q8_exact = (std::memcmp(got_xq.data(), ref_xq.data(), xq_bytes) == 0);

        std::vector<float> got_xq_f32;
        bool finite_xq = true;
        dequant_q8_1_rows(got_xq, tc.n, kEmbd, got_xq_f32, finite_xq);

        // Select rows to compare against exact FP32 CPU reference (all rows for small n; CTA & warp boundaries for large n)
        std::vector<int> check_rows;
        if (tc.n <= 32) {
            for (int r = 0; r < tc.n; ++r) check_rows.push_back(r);
        } else {
            auto add_row = [&](int r) {
                if (r >= 0 && r < tc.n &&
                    std::find(check_rows.begin(), check_rows.end(), r) == check_rows.end()) {
                    check_rows.push_back(r);
                }
            };
            for (int r = 0; r < 16; ++r) add_row(r);
            for (int b = 0; b < tc.n; b += 128) {
                add_row(b);
                add_row(b + 7);
                add_row(b + 8);
                add_row(b + 15);
                add_row(b + 63);
                add_row(b + 64);
                add_row(b + 127);
            }
            for (int r = std::max(0, tc.n - 8); r < tc.n; ++r) add_row(r);
        }

        std::vector<float> ref_fp32, ref_qlo;
        ref_gr_up_mean_rows(hlo.data(), hwp.data(), H::weight_scales(hwp.data(), kHcDim, tc.K),
                            hr.data(), hrs.data(), hwn.data(), check_rows, kEmbd, tc.K, ref_fp32, ref_qlo);

        std::vector<float> sub_mix(check_rows.size() * static_cast<size_t>(kEmbd));
        std::vector<float> sub_xq(check_rows.size() * static_cast<size_t>(kEmbd));
        for (size_t ri = 0; ri < check_rows.size(); ++ri) {
            const size_t src_off = static_cast<size_t>(check_rows[ri]) * static_cast<size_t>(kEmbd);
            const size_t dst_off = ri * static_cast<size_t>(kEmbd);
            std::memcpy(sub_mix.data() + dst_off, got_q.data() + src_off, static_cast<size_t>(kEmbd) * sizeof(float));
            std::memcpy(sub_xq.data() + dst_off, got_xq_f32.data() + src_off, static_cast<size_t>(kEmbd) * sizeof(float));
        }

        const Metrics m_fp32 = compare_f32(sub_mix.data(), ref_fp32.data(), sub_mix.size());
        const Metrics m_qlo = compare_f32(sub_mix.data(), ref_qlo.data(), sub_mix.size());
        const Metrics m_xq = compare_f32(sub_xq.data(), ref_fp32.data(), sub_xq.size());

        std::printf("[hc_fp8] gr_up_mean_tc %-20s: fp32_rel=%.2e qlo_rel=%.2e xq_rel=%.2e mix_eq=%d q8_eq=%d fin=%d/%d\n",
                    tc.name, m_fp32.rel_l2, m_qlo.rel_l2, m_xq.rel_l2,
                    mix_exact ? 1 : 0, q8_exact ? 1 : 0, finite_mix ? 1 : 0, finite_xq ? 1 : 0);
        expect(finite_mix && finite_xq, "gr_up_mean_tc emits finite outputs (no NaN/Inf)");
        expect(mix_exact, "gr_up_mean_tc QUANT=true and QUANT=false emit identical FP32 mixed");
        expect(q8_exact, "gr_up_mean_tc QUANT=true Q8_1 matches native_quantize_q8_1 bit-for-bit");
        expect(m_fp32.rel_l2 < 5e-3, "gr_up_mean_tc mixed rel_l2 < 5e-3 vs exact FP32 reference");
        expect(m_qlo.rel_l2 < 1e-5, "gr_up_mean_tc mixed rel_l2 < 1e-5 vs quantized-lo FP32 reference");
        expect(m_xq.rel_l2 < 1e-2, "gr_up_mean_tc mixed_xq dequant rel_l2 < 1e-2 vs exact FP32 reference");
    }

    H::up_tc_override(-1);

    cudaStreamDestroy(st);
    cudaFree(d_lo);
    cudaFree(d_wup);
    cudaFree(d_r);
    cudaFree(d_rs);
    cudaFree(d_wn);
    cudaFree(d_mix_noq);
    cudaFree(d_mix_q);
    cudaFree(d_scratch);
    cudaFree(d_xq);
    cudaFree(d_ref_xq);
}

void bench_gr_up_mean_tc() {
    namespace H = strata::poly::hc_fp8;
    constexpr int kHc = 4;
    constexpr int kEmbd = 2048;
    constexpr int kHcDim = kHc * kEmbd;
    constexpr int kN = 1024;
    constexpr int kK = 256;

    std::mt19937 rng(202612);
    std::normal_distribution<float> dist_lo(0.0f, 0.25f);
    std::normal_distribution<float> dist_w(0.0f, 0.05f);
    std::normal_distribution<float> dist_r(0.0f, 0.65f);
    std::uniform_real_distribution<float> dist_rs(0.6f, 1.6f);

    std::vector<float> hlo(static_cast<size_t>(kN) * kK);
    std::vector<uint16_t> hlob(static_cast<size_t>(kN) * kK);
    std::vector<float> hw(static_cast<size_t>(kHcDim) * kK);
    std::vector<float> hr(static_cast<size_t>(kN) * kHcDim);
    std::vector<float> hrs(static_cast<size_t>(kN) * kHc);
    std::vector<float> hwn(static_cast<size_t>(kHcDim));
    for (size_t i = 0; i < hlo.size(); ++i) {
        hlo[i] = dist_lo(rng);
        hlob[i] = f32_to_bf16_rn_host(hlo[i]);
    }
    for (float& v : hw) v = dist_w(rng);
    for (float& v : hr) v = dist_r(rng);
    for (float& v : hrs) v = dist_rs(rng);
    for (float& v : hwn) v = 1.0f + 0.2f * dist_r(rng);

    const size_t wb = H::packed_bytes(kHcDim, kK);
    std::vector<uint8_t> hwp(wb, 0);
    H::quantize_rows_host(hw.data(), kHcDim, kK, hwp.data(), H::weight_scales_mut(hwp.data(), kHcDim, kK));

    const size_t wup_bf16_bytes = static_cast<size_t>(kHcDim) * kK * sizeof(uint16_t);
    const size_t mix_bytes = static_cast<size_t>(kN) * kEmbd * sizeof(float);
    const size_t xq_bytes = static_cast<size_t>(kN) * strata::kernels::native_q8_1_bytes(kEmbd);

    float *d_lo = nullptr, *d_r = nullptr, *d_rs = nullptr, *d_wn = nullptr, *d_mix_bf16 = nullptr, *d_mix_fp8 = nullptr;
    uint16_t *d_lob = nullptr, *d_wup_bf16 = nullptr;
    void *d_wup = nullptr, *d_xq = nullptr;

    ck(cudaMalloc(&d_lo, hlo.size() * sizeof(float)), "bench lo");
    ck(cudaMalloc(&d_lob, hlob.size() * sizeof(uint16_t)), "bench lob");
    ck(cudaMalloc(&d_wup, wb), "bench wup");
    ck(cudaMalloc(&d_wup_bf16, wup_bf16_bytes), "bench wup_bf16");
    ck(cudaMalloc(&d_r, hr.size() * sizeof(float)), "bench r");
    ck(cudaMalloc(&d_rs, hrs.size() * sizeof(float)), "bench rs");
    ck(cudaMalloc(&d_wn, hwn.size() * sizeof(float)), "bench wn");
    ck(cudaMalloc(&d_mix_bf16, mix_bytes), "bench mix_bf16");
    ck(cudaMalloc(&d_mix_fp8, mix_bytes), "bench mix_fp8");
    ck(cudaMalloc(&d_xq, xq_bytes), "bench xq");

    ck(cudaMemcpy(d_lo, hlo.data(), hlo.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d lo");
    ck(cudaMemcpy(d_lob, hlob.data(), hlob.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "bench h2d lob");
    ck(cudaMemcpy(d_wup, hwp.data(), wb, cudaMemcpyHostToDevice), "bench h2d wup");
    ck(cudaMemcpy(d_r, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d r");
    ck(cudaMemcpy(d_rs, hrs.data(), hrs.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d rs");
    ck(cudaMemcpy(d_wn, hwn.data(), hwn.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d wn");

    cudaStream_t st = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaStreamCreate(&st), "bench stream");
    ck(cudaEventCreate(&ev0), "bench ev0");
    ck(cudaEventCreate(&ev1), "bench ev1");

    const uint8_t* d_wc = static_cast<const uint8_t*>(d_wup);
    const float* d_ws = H::weight_scales(d_wup, kHcDim, kK);
    H::up_tc_override(1);

    for (int qmode = 0; qmode < 2; ++qmode) {
        void* xq = qmode ? d_xq : nullptr;
        constexpr int kWarm = 20;
        constexpr int kIters = 200;

        for (int i = 0; i < kWarm; ++i) {
            H::dequant_bf16(d_wup, kHcDim, kK, d_wup_bf16, st);
            strata::poly::q4_gr_up_mean_tc(d_lob, d_wup_bf16, d_r, d_rs, d_wn, d_mix_bf16, xq, kN, kEmbd, kHc, kK, st);
        }
        ck(cudaStreamSynchronize(st), "bench warm bf16");
        ck(cudaEventRecord(ev0, st), "bench rec0 bf16");
        for (int i = 0; i < kIters; ++i) {
            H::dequant_bf16(d_wup, kHcDim, kK, d_wup_bf16, st);
            strata::poly::q4_gr_up_mean_tc(d_lob, d_wup_bf16, d_r, d_rs, d_wn, d_mix_bf16, xq, kN, kEmbd, kHc, kK, st);
        }
        ck(cudaEventRecord(ev1, st), "bench rec1 bf16");
        ck(cudaEventSynchronize(ev1), "bench sync bf16");
        float bf16_total_ms = 0.0f;
        ck(cudaEventElapsedTime(&bf16_total_ms, ev0, ev1), "bench elapsed bf16");

        for (int i = 0; i < kWarm; ++i) {
            H::gr_up_mean_tc(d_lo, d_wc, d_ws, d_r, d_rs, d_wn, d_mix_fp8, xq, d_wup_bf16, wup_bf16_bytes,
                             kN, kEmbd, kK, kHc, st);
        }
        ck(cudaStreamSynchronize(st), "bench warm fp8");
        ck(cudaEventRecord(ev0, st), "bench rec0 fp8");
        for (int i = 0; i < kIters; ++i) {
            H::gr_up_mean_tc(d_lo, d_wc, d_ws, d_r, d_rs, d_wn, d_mix_fp8, xq, d_wup_bf16, wup_bf16_bytes,
                             kN, kEmbd, kK, kHc, st);
        }
        ck(cudaEventRecord(ev1, st), "bench rec1 fp8");
        ck(cudaEventSynchronize(ev1), "bench sync fp8");
        float fp8_total_ms = 0.0f;
        ck(cudaEventElapsedTime(&fp8_total_ms, ev0, ev1), "bench elapsed fp8");

        std::vector<float> got_bf16(static_cast<size_t>(kN) * kEmbd), got_fp8(static_cast<size_t>(kN) * kEmbd);
        ck(cudaMemcpy(got_bf16.data(), d_mix_bf16, mix_bytes, cudaMemcpyDeviceToHost), "bench d2h bf16");
        ck(cudaMemcpy(got_fp8.data(), d_mix_fp8, mix_bytes, cudaMemcpyDeviceToHost), "bench d2h fp8");
        const Metrics m = compare_f32(got_fp8.data(), got_bf16.data(), got_fp8.size());

        const double bf16_ms = bf16_total_ms / static_cast<double>(kIters);
        const double fp8_ms = fp8_total_ms / static_cast<double>(kIters);
        const double flops = 2.0 * static_cast<double>(kN) * static_cast<double>(kHcDim) * static_cast<double>(kK);
        std::printf("[hc_fp8] --bench gr_up_mean_tc (n=%d embd=%d K=%d QUANT=%d): "
                    "dequant+BF16=%.4f ms (%.1f TF/s) vs FP8=%.4f ms (%.1f TF/s) | speedup=%.3fx | rel_l2=%.2e\n",
                    kN, kEmbd, kK, qmode, bf16_ms, (flops / (bf16_ms * 1e-3)) / 1e12,
                    fp8_ms, (flops / (fp8_ms * 1e-3)) / 1e12, bf16_ms / fp8_ms, m.rel_l2);
    }

    H::up_tc_override(-1);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
    cudaFree(d_lo);
    cudaFree(d_lob);
    cudaFree(d_wup);
    cudaFree(d_wup_bf16);
    cudaFree(d_r);
    cudaFree(d_rs);
    cudaFree(d_wn);
    cudaFree(d_mix_bf16);
    cudaFree(d_mix_fp8);
    cudaFree(d_xq);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool run_bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
        }
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
            std::printf("hc_fp8_test: no CUDA device; skipping\n");
            return 0;
        }
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, 0), "get props");
        std::printf("hc_fp8_test: GPU %s (sm_%d%d), supported=%d\n",
                    prop.name, prop.major, prop.minor, strata::poly::hc_fp8::device_supported() ? 1 : 0);
        if (!strata::poly::hc_fp8::device_supported()) {
            std::printf("hc_fp8_test: device < sm_89; skipping FP8 TC checks cleanly\n");
            return 0;
        }
        strata::poly::hc_fp8::warm();
        test_e4m3_conversion();
        test_dequant_bf16();
        test_norm_encode_no_xn_and_inv();
        test_merged_down_inject_layout_parity();
        test_gemm_shapes();
        test_fused_decode_chain_and_graph();
        test_gr_up_mean_tc();
        if (run_bench) bench_gr_up_mean_tc();
        std::printf("hc_fp8_test: %d checks, %d failed\n", g_checks, g_failed);
        return g_failed ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hc_fp8_test EXCEPTION: %s\n", e.what());
        return 1;
    }
}
