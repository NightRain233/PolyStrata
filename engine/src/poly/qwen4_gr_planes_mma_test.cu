// src/poly/qwen4_gr_planes_mma_test.cu - Parity, default-OFF, CUDA-graph, vec4 gr_norm, and
// cuda_cpasync_ca (STRATA_POLY_Q8P_WIDE_TC=ca) 0-ULP bit-exact parity tests for qwen4_gr_planes_mma.cu.
#include "cuda_cpasync_ca.hpp"
#include "cuda_sm120_decode_opt_policy.hpp"
#include "cuda_tier_query.hpp"
#include "prefill_q8_gemm.hpp"
#include "cuda_batch_mtp_policy.hpp"
#include "qwen4_gr_planes_mma.hpp"
#include "qwen4_kernels.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

using namespace strata::poly;

namespace {

struct alignas(2) Q80Host {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80Host) == 34, "Q80Host");

struct alignas(4) Q81Host {
    __half d;
    __half s;
    int8_t qs[32];
};
static_assert(sizeof(Q81Host) == 36, "Q81Host");

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<Q80Host> make_q8_0(int n_in, int n_out, std::mt19937& rng, float max_scale) {
    const size_t nb = static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 32);
    std::vector<Q80Host> out(nb);
    std::uniform_int_distribution<int> qd(-120, 120);
    std::uniform_real_distribution<float> sd(-max_scale, max_scale);
    for (size_t b = 0; b < nb; ++b) {
        out[b].d = __float2half(sd(rng));
        for (int i = 0; i < 32; ++i) out[b].qs[i] = static_cast<int8_t>(qd(rng));
    }
    return out;
}

void* upload_repacked_q8_planes(const std::vector<Q80Host>& h_q80, int n_out, int n_in, cudaStream_t st) {
    const size_t bytes = prefill_q8::q8_planes_bytes(n_out, n_in);
    if (bytes != h_q80.size() * sizeof(Q80Host)) {
        std::fprintf(stderr, "FAIL: q8_planes_bytes mismatch\n");
        std::exit(1);
    }
    void* d_buf = nullptr;
    void* d_tmp = nullptr;
    ck(cudaMalloc(&d_buf, bytes), "malloc planes");
    ck(cudaMalloc(&d_tmp, bytes), "malloc tmp");
    ck(cudaMemcpyAsync(d_buf, h_q80.data(), bytes, cudaMemcpyHostToDevice, st), "h2d q80");
    if (!prefill_q8::repack_q8_0_to_planes_inplace(d_buf, n_out, n_in, d_tmp, bytes, st)) {
        std::fprintf(stderr, "FAIL: repack_q8_0_to_planes_inplace returned false\n");
        std::exit(1);
    }
    ck(cudaStreamSynchronize(st), "repack sync");
    ck(cudaFree(d_tmp), "free tmp");
    return d_buf;
}

void ref_down_silu(const std::vector<Q80Host>& w, const std::vector<Q81Host>& xq,
                   int hc_dim, int hc_lr, int hc, bool has_inject, int rows,
                   std::vector<float>& lo_ref, std::vector<float>& inj_ref) {
    const int nb = hc_dim / 32;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    lo_ref.assign(static_cast<size_t>(rows) * static_cast<size_t>(hc_lr), 0.0f);
    inj_ref.assign(has_inject ? static_cast<size_t>(rows) * static_cast<size_t>(hc) : 0u, 0.0f);
    for (int t = 0; t < rows; ++t) {
        const Q81Host* xr = xq.data() + static_cast<size_t>(t) * static_cast<size_t>(nb);
        for (int r = 0; r < n_out; ++r) {
            const Q80Host* wr = w.data() + static_cast<size_t>(r) * static_cast<size_t>(nb);
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                int s = 0;
                for (int k = 0; k < 32; ++k) s += static_cast<int>(wr[b].qs[k]) * static_cast<int>(xr[b].qs[k]);
                const double dw = static_cast<double>(__half2float(wr[b].d));
                const double dx = static_cast<double>(__half2float(xr[b].d));
                acc += dw * dx * static_cast<double>(s);
            }
            if (r < hc_lr) {
                const double v = acc / static_cast<double>(hc);
                lo_ref[static_cast<size_t>(t) * static_cast<size_t>(hc_lr) + static_cast<size_t>(r)] =
                    static_cast<float>(v * sig64(v));
            } else {
                inj_ref[static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(r - hc_lr)] =
                    static_cast<float>(acc);
            }
        }
    }
}

void ref_up_gate_mean(const std::vector<Q80Host>& w_up, const std::vector<Q81Host>& lo_xq,
                      const std::vector<float>& xn, int n_embd, int hc, int hc_lr, int rows,
                      std::vector<float>& mix_ref) {
    const int nb = hc_lr / 32;
    mix_ref.assign(static_cast<size_t>(rows) * static_cast<size_t>(n_embd), 0.0f);
    for (int t = 0; t < rows; ++t) {
        const Q81Host* lr = lo_xq.data() + static_cast<size_t>(t) * static_cast<size_t>(nb);
        for (int d = 0; d < n_embd; ++d) {
            double ms = 0.0;
            for (int c = 0; c < hc; ++c) {
                const size_t wrow = static_cast<size_t>(c) * static_cast<size_t>(n_embd) + static_cast<size_t>(d);
                const Q80Host* wr = w_up.data() + wrow * static_cast<size_t>(nb);
                double g = 0.0;
                for (int b = 0; b < nb; ++b) {
                    int s = 0;
                    for (int k = 0; k < 32; ++k) s += static_cast<int>(wr[b].qs[k]) * static_cast<int>(lr[b].qs[k]);
                    const double dw = static_cast<double>(__half2float(wr[b].d));
                    const double dl = static_cast<double>(__half2float(lr[b].d));
                    g += dw * dl * static_cast<double>(s);
                }
                const double xv = static_cast<double>(
                    xn[(static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)) *
                           static_cast<size_t>(n_embd) +
                       static_cast<size_t>(d)]);
                ms += xv * sig64(g);
            }
            mix_ref[static_cast<size_t>(t) * static_cast<size_t>(n_embd) + static_cast<size_t>(d)] =
                static_cast<float>(ms / static_cast<double>(hc));
        }
    }
}

void verify_q8_1_dequant(const std::vector<Q81Host>& q8, const std::vector<float>& fp32,
                         int width, int rows, const char* label) {
    const int nb = width / 32;
    for (int t = 0; t < rows; ++t) {
        for (int b = 0; b < nb; ++b) {
            const Q81Host& blk = q8[static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
            const float d = __half2float(blk.d);
            const float s_got = __half2float(blk.s);
            float s_ref = 0.0f;
            float amax = 0.0f;
            const float* src = fp32.data() + static_cast<size_t>(t) * static_cast<size_t>(width) + static_cast<size_t>(b * 32);
            for (int k = 0; k < 32; ++k) {
                s_ref += src[k];
                amax = std::max(amax, std::fabs(src[k]));
                const float deq = d * static_cast<float>(blk.qs[k]);
                const float err = std::fabs(deq - src[k]);
                const float tol = std::max(1e-5f, 0.55f * d + 2e-3f * amax);
                if (err > tol) {
                    std::fprintf(stderr, "FAIL %s Q8_1 dequant (t=%d b=%d k=%d): got=%.6f ref=%.6f d=%.6f err=%.2e\n",
                                 label, t, b, k, deq, src[k], d, err);
                    std::exit(1);
                }
            }
            const float sum_tol = std::max(1e-3f, 2e-3f * std::fabs(s_ref) + 1e-4f * amax);
            if (std::fabs(s_got - s_ref) > sum_tol) {
                std::fprintf(stderr, "FAIL %s Q8_1 sum (t=%d b=%d): got=%.6f ref=%.6f diff=%.2e\n",
                             label, t, b, s_got, s_ref, std::fabs(s_got - s_ref));
                std::exit(1);
            }
        }
    }
}

void test_default_off() {
    static_assert(!q4_gr_planes_mma_use_for_rows(0, 64, false, false), "n=0 -> false");
    static_assert(!q4_gr_planes_mma_use_for_rows(-1, 64, true, false), "n<0 -> false");
    static_assert(!q4_gr_planes_mma_use_for_rows(1, 0, true, false), "cap=0 -> false");
    static_assert(!q4_gr_planes_mma_use_for_rows(1, -8, false, true), "cap<0 -> false");
    static_assert(q4_gr_planes_mma_use_for_rows(1, 64, false, true), "n=1 <= cap -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(8, 64, false, true), "n=8 <= cap -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(16, 64, true, true), "n=16 <= cap -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(32, 64, false, false), "n=32 <= cap -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(64, 64, false, true), "n=64 == cap -> true");
    static_assert(!q4_gr_planes_mma_use_for_rows(65, 64, false, true), "n=65 eager dense_tc -> false");
    static_assert(!q4_gr_planes_mma_use_for_rows(128, 64, false, true), "n=128 eager dense_tc -> false");
    static_assert(!q4_gr_planes_mma_use_for_rows(1024, 64, false, true), "n=1024 eager dense_tc -> false");
    static_assert(q4_gr_planes_mma_use_for_rows(65, 64, true, true), "n=65 recording -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(128, 64, true, true), "n=128 recording -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(1024, 64, true, true), "n=1024 recording -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(65, 64, false, false), "n=65 !dense_tc -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(128, 64, false, false), "n=128 !dense_tc -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(1024, 64, false, false), "n=1024 !dense_tc -> true");
    static_assert(q4_gr_planes_mma_use_for_rows(1024, 64, true, false), "n=1024 recording !dense_tc -> true");

    auto check_use = [](int n, int cap, bool recording, bool dense_tc_ok, bool expected) {
        if (q4_gr_planes_mma_use_for_rows(n, cap, recording, dense_tc_ok) != expected) {
            std::fprintf(stderr, "FAIL: q4_gr_planes_mma_use_for_rows(n=%d, cap=%d, rec=%d, dtc=%d) != %d\n",
                         n, cap, (int) recording, (int) dense_tc_ok, (int) expected);
            std::exit(1);
        }
    };
    for (int rec = 0; rec < 2; ++rec) {
        for (int dtc = 0; dtc < 2; ++dtc) {
            for (int n : {-1, 0}) check_use(n, 64, rec != 0, dtc != 0, false);
            for (int cap : {-1, 0}) check_use(1, cap, rec != 0, dtc != 0, false);
            for (int n : {1, 8, 16, 32, 64}) check_use(n, 64, rec != 0, dtc != 0, true);
        }
    }
    for (int n : {65, 128, 1024}) {
        check_use(n, 64, false, true, false);
        check_use(n, 64, true, true, true);
        check_use(n, 64, false, false, true);
        check_use(n, 64, true, false, true);
    }

    if (std::getenv("STRATA_POLY_CUDA_GR_PLANES_MMA") == nullptr) {
        if (q4_gr_planes_mma_enabled()) {
            std::fprintf(stderr, "FAIL: q4_gr_planes_mma_enabled() must be false when env is unset\n");
            std::exit(1);
        }
    }
    q4_gr_planes_mma_override(1);
    if (!q4_gr_planes_mma_enabled()) {
        std::fprintf(stderr, "FAIL: q4_gr_planes_mma_override(1) did not enable\n");
        std::exit(1);
    }
    q4_gr_planes_mma_override(0);
    if (q4_gr_planes_mma_enabled()) {
        std::fprintf(stderr, "FAIL: q4_gr_planes_mma_override(0) did not disable\n");
        std::exit(1);
    }
    q4_gr_planes_mma_override(-1);
    if (std::getenv("STRATA_POLY_CUDA_GR_PLANES_MMA") == nullptr && q4_gr_planes_mma_enabled()) {
        std::fprintf(stderr, "FAIL: q4_gr_planes_mma_override(-1) did not restore default OFF\n");
        std::exit(1);
    }
}

void test_gr_planes_down_up(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;  // 8192
    constexpr int max_rows = 256;

    auto w_dn_260 = make_q8_0(hc_dim, hc_lr + hc, rng, 0.0005f);
    auto w_dn_256 = make_q8_0(hc_dim, hc_lr, rng, 0.0005f);
    auto w_up = make_q8_0(hc_lr, hc_dim, rng, 0.002f);

    void* d_w_dn_260 = upload_repacked_q8_planes(w_dn_260, hc_lr + hc, hc_dim, st);
    void* d_w_dn_256 = upload_repacked_q8_planes(w_dn_256, hc_lr, hc_dim, st);
    void* d_w_up = upload_repacked_q8_planes(w_up, hc_dim, hc_lr, st);

    auto h_xn = rand_vec(static_cast<size_t>(max_rows) * hc_dim, rng, 0.5f);
    const size_t xn_q8_bytes = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(hc_dim);
    const size_t lo_q8_bytes = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(hc_lr);
    const size_t mix_q8_bytes = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(n_embd);
    const size_t scratch_floats = static_cast<size_t>(max_rows) * static_cast<size_t>(hc_dim);

    float *d_xn = nullptr, *d_lo = nullptr, *d_inj = nullptr, *d_mix = nullptr, *d_scratch = nullptr;
    void *d_xn_xq = nullptr, *d_lo_xq = nullptr, *d_lo_xq_ref = nullptr, *d_mix_xq = nullptr, *d_mix_xq_ref = nullptr;
    ck(cudaMalloc(&d_xn, h_xn.size() * sizeof(float)), "m xn");
    ck(cudaMalloc(&d_lo, static_cast<size_t>(max_rows) * hc_lr * sizeof(float)), "m lo");
    ck(cudaMalloc(&d_inj, static_cast<size_t>(max_rows) * hc * sizeof(float)), "m inj");
    ck(cudaMalloc(&d_mix, static_cast<size_t>(max_rows) * n_embd * sizeof(float)), "m mix");
    ck(cudaMalloc(&d_scratch, scratch_floats * sizeof(float)), "m scratch");
    ck(cudaMalloc(&d_xn_xq, xn_q8_bytes), "m xn_xq");
    ck(cudaMalloc(&d_lo_xq, lo_q8_bytes), "m lo_xq");
    ck(cudaMalloc(&d_lo_xq_ref, lo_q8_bytes), "m lo_xq_ref");
    ck(cudaMalloc(&d_mix_xq, mix_q8_bytes), "m mix_xq");
    ck(cudaMalloc(&d_mix_xq_ref, mix_q8_bytes), "m mix_xq_ref");

    ck(cudaMemcpyAsync(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d xn");
    strata::kernels::native_quantize_q8_1(d_xn, d_xn_xq, hc_dim * max_rows, 1, st);
    std::vector<Q81Host> h_xn_xq(static_cast<size_t>(max_rows) * static_cast<size_t>(hc_dim / 32));
    ck(cudaMemcpyAsync(h_xn_xq.data(), d_xn_xq, xn_q8_bytes, cudaMemcpyDeviceToHost, st), "d2h xn_xq");
    ck(cudaStreamSynchronize(st), "prep sync");

    const int row_cases[] = {1, 7, 8, 16, 31, 32, 64, 129};
    for (int R : row_cases) {
        for (int mode = 0; mode < 2; ++mode) {
            const bool has_inject = (mode == 0);
            const bool want_mixed_xq = (mode == 0);
            const void* d_wd = has_inject ? d_w_dn_260 : d_w_dn_256;
            const auto& h_wd = has_inject ? w_dn_260 : w_dn_256;

            ck(cudaMemsetAsync(d_lo, 0, static_cast<size_t>(R) * hc_lr * sizeof(float), st), "z lo");
            ck(cudaMemsetAsync(d_inj, 0, static_cast<size_t>(R) * hc * sizeof(float), st), "z inj");
            ck(cudaMemsetAsync(d_mix, 0, static_cast<size_t>(R) * n_embd * sizeof(float), st), "z mix");
            ck(cudaMemsetAsync(d_lo_xq, 0, static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(hc_lr), st), "z lo_xq");
            ck(cudaMemsetAsync(d_mix_xq, 0, static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(n_embd), st), "z mix_xq");

            if (!q4_gr_planes_down_silu_q8(d_wd, d_xn_xq, d_lo, d_lo_xq,
                                           has_inject ? d_inj : nullptr,
                                           d_scratch, scratch_floats,
                                           hc_dim, hc_lr, hc, has_inject, R, st)) {
                std::fprintf(stderr, "FAIL: q4_gr_planes_down_silu_q8 returned false (R=%d inj=%d)\n", R, (int) has_inject);
                std::exit(1);
            }
            strata::kernels::native_quantize_q8_1(d_lo, d_lo_xq_ref, hc_lr * R, 1, st);

            if (!q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix,
                                              want_mixed_xq ? d_mix_xq : nullptr,
                                              n_embd, hc, hc_lr, R, st)) {
                std::fprintf(stderr, "FAIL: q4_gr_planes_up_gate_mean_q8 returned false (R=%d inj=%d)\n", R, (int) has_inject);
                std::exit(1);
            }
            if (want_mixed_xq) {
                strata::kernels::native_quantize_q8_1(d_mix, d_mix_xq_ref, n_embd * R, 1, st);
            }

            std::vector<float> h_lo(static_cast<size_t>(R) * hc_lr);
            std::vector<float> h_inj(has_inject ? static_cast<size_t>(R) * hc : 0u);
            std::vector<float> h_mix(static_cast<size_t>(R) * n_embd);
            const size_t r_lo_q8_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(hc_lr);
            const size_t r_mix_q8_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(n_embd);
            std::vector<Q81Host> h_lo_xq(static_cast<size_t>(R) * static_cast<size_t>(hc_lr / 32));
            std::vector<uint8_t> h_lo_xq_raw(r_lo_q8_b), h_lo_xq_ref_raw(r_lo_q8_b);
            std::vector<Q81Host> h_mix_xq(want_mixed_xq ? static_cast<size_t>(R) * static_cast<size_t>(n_embd / 32) : 0u);
            std::vector<uint8_t> h_mix_xq_raw(want_mixed_xq ? r_mix_q8_b : 0u);
            std::vector<uint8_t> h_mix_xq_ref_raw(want_mixed_xq ? r_mix_q8_b : 0u);

            ck(cudaMemcpyAsync(h_lo.data(), d_lo, h_lo.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h lo");
            if (has_inject)
                ck(cudaMemcpyAsync(h_inj.data(), d_inj, h_inj.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h inj");
            ck(cudaMemcpyAsync(h_mix.data(), d_mix, h_mix.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h mix");
            ck(cudaMemcpyAsync(h_lo_xq.data(), d_lo_xq, r_lo_q8_b, cudaMemcpyDeviceToHost, st), "d2h lo_xq");
            ck(cudaMemcpyAsync(h_lo_xq_raw.data(), d_lo_xq, r_lo_q8_b, cudaMemcpyDeviceToHost, st), "d2h lo_xq raw");
            ck(cudaMemcpyAsync(h_lo_xq_ref_raw.data(), d_lo_xq_ref, r_lo_q8_b, cudaMemcpyDeviceToHost, st), "d2h lo_xq ref");
            if (want_mixed_xq) {
                ck(cudaMemcpyAsync(h_mix_xq.data(), d_mix_xq, r_mix_q8_b, cudaMemcpyDeviceToHost, st), "d2h mix_xq");
                ck(cudaMemcpyAsync(h_mix_xq_raw.data(), d_mix_xq, r_mix_q8_b, cudaMemcpyDeviceToHost, st), "d2h mix_xq raw");
                ck(cudaMemcpyAsync(h_mix_xq_ref_raw.data(), d_mix_xq_ref, r_mix_q8_b, cudaMemcpyDeviceToHost, st), "d2h mix_xq ref");
            }
            ck(cudaStreamSynchronize(st), "sync case");

            std::vector<float> lo_ref, inj_ref, mix_ref;
            ref_down_silu(h_wd, h_xn_xq, hc_dim, hc_lr, hc, has_inject, R, lo_ref, inj_ref);
            ref_up_gate_mean(w_up, h_lo_xq, h_xn, n_embd, hc, hc_lr, R, mix_ref);

            const float err_lo = max_abs_diff(h_lo, lo_ref);
            const float err_inj = has_inject ? max_abs_diff(h_inj, inj_ref) : 0.0f;
            const float err_mix = max_abs_diff(h_mix, mix_ref);
            if (err_lo >= 1e-4f || err_inj >= 1e-4f || err_mix >= 1e-4f) {
                std::fprintf(stderr, "FAIL parity R=%d has_inject=%d: lo=%.2e inj=%.2e mix=%.2e\n",
                             R, (int) has_inject, err_lo, err_inj, err_mix);
                std::exit(1);
            }
            if (h_lo_xq_raw != h_lo_xq_ref_raw) {
                std::fprintf(stderr, "FAIL lo_xq mismatch vs native_quantize_q8_1 (R=%d has_inject=%d)\n", R, (int) has_inject);
                std::exit(1);
            }
            if (want_mixed_xq) {
                if (h_mix_xq_raw != h_mix_xq_ref_raw) {
                    std::fprintf(stderr, "FAIL mixed_xq mismatch vs native_quantize_q8_1 (R=%d)\n", R);
                    std::exit(1);
                }
                verify_q8_1_dequant(h_mix_xq, h_mix, n_embd, R, "mixed_xq");
            }
        }
    }

    // Extra edge cases: lo_xq == nullptr, reduced scratch split_k fallback, and CUDA Graph capture/replay
    for (int R : {7, 16, 64}) {
        const size_t small_scratch = (R == 16) ? static_cast<size_t>(16 * 4 * (hc_lr + hc)) : scratch_floats;
        ck(cudaMemsetAsync(d_lo, 0, static_cast<size_t>(R) * hc_lr * sizeof(float), st), "z lo2");
        ck(cudaMemsetAsync(d_inj, 0, static_cast<size_t>(R) * hc * sizeof(float), st), "z inj2");
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, nullptr, d_inj,
                                       d_scratch, small_scratch, hc_dim, hc_lr, hc, true, R, st)) {
            std::fprintf(stderr, "FAIL: down with lo_xq=nullptr returned false (R=%d)\n", R);
            std::exit(1);
        }
        std::vector<float> h_lo(static_cast<size_t>(R) * hc_lr), h_inj(static_cast<size_t>(R) * hc);
        ck(cudaMemcpyAsync(h_lo.data(), d_lo, h_lo.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaMemcpyAsync(h_inj.data(), d_inj, h_inj.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> lo_ref, inj_ref;
        ref_down_silu(w_dn_260, h_xn_xq, hc_dim, hc_lr, hc, true, R, lo_ref, inj_ref);
        if (max_abs_diff(h_lo, lo_ref) >= 1e-4f || max_abs_diff(h_inj, inj_ref) >= 1e-4f) {
            std::fprintf(stderr, "FAIL: lo_xq=nullptr / split_k fallback parity (R=%d)\n", R);
            std::exit(1);
        }
    }

    // Wide Batch-MTP single-pass col-chunk x-major path (rows in 65..256, STRATA_CUDA_BATCH_MTP_WIDE=1)
    strata::poly::cuda_batch_mtp_wide_override(1);
    for (int R : {96, 129, 192, 256}) {
        for (int mode = 0; mode < 2; ++mode) {
            const bool has_inject = (mode == 0);
            const void* d_wd = has_inject ? d_w_dn_260 : d_w_dn_256;
            const auto& h_wd = has_inject ? w_dn_260 : w_dn_256;
            ck(cudaMemsetAsync(d_lo, 0, static_cast<size_t>(R) * hc_lr * sizeof(float), st), "z lo wide");
            ck(cudaMemsetAsync(d_inj, 0, static_cast<size_t>(R) * hc * sizeof(float), st), "z inj wide");
            ck(cudaMemsetAsync(d_mix, 0, static_cast<size_t>(R) * n_embd * sizeof(float), st), "z mix wide");
            if (!q4_gr_planes_down_silu_q8(d_wd, d_xn_xq, d_lo, d_lo_xq,
                                           has_inject ? d_inj : nullptr,
                                           d_scratch, scratch_floats,
                                           hc_dim, hc_lr, hc, has_inject, R, st) ||
                !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix, d_mix_xq,
                                              n_embd, hc, hc_lr, R, st)) {
                std::fprintf(stderr, "FAIL: wide GR MMA returned false (R=%d inj=%d)\n", R, (int) has_inject);
                std::exit(1);
            }
            std::vector<float> h_lo(static_cast<size_t>(R) * hc_lr);
            std::vector<float> h_inj(has_inject ? static_cast<size_t>(R) * hc : 0u);
            std::vector<float> h_mix(static_cast<size_t>(R) * n_embd);
            std::vector<Q81Host> h_lo_xq(static_cast<size_t>(R) * static_cast<size_t>(hc_lr / 32));
            ck(cudaMemcpyAsync(h_lo.data(), d_lo, h_lo.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h lo wide");
            if (has_inject)
                ck(cudaMemcpyAsync(h_inj.data(), d_inj, h_inj.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h inj wide");
            ck(cudaMemcpyAsync(h_mix.data(), d_mix, h_mix.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h mix wide");
            ck(cudaMemcpyAsync(h_lo_xq.data(), d_lo_xq, static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(hc_lr),
                               cudaMemcpyDeviceToHost, st), "d2h lo_xq wide");
            ck(cudaStreamSynchronize(st), "sync wide");

            std::vector<float> lo_ref, inj_ref, mix_ref;
            ref_down_silu(h_wd, h_xn_xq, hc_dim, hc_lr, hc, has_inject, R, lo_ref, inj_ref);
            ref_up_gate_mean(w_up, h_lo_xq, h_xn, n_embd, hc, hc_lr, R, mix_ref);
            const float err_lo = max_abs_diff(h_lo, lo_ref);
            const float err_inj = has_inject ? max_abs_diff(h_inj, inj_ref) : 0.0f;
            const float err_mix = max_abs_diff(h_mix, mix_ref);
            if (err_lo >= 1e-4f || err_inj >= 1e-4f || err_mix >= 1e-4f) {
                std::fprintf(stderr, "FAIL wide parity R=%d inj=%d: lo=%.2e inj=%.2e mix=%.2e\n",
                             R, (int) has_inject, err_lo, err_inj, err_mix);
                std::exit(1);
            }
        }
    }
    // Tight scratch fallback (< rows * n_out) falls back cleanly to chunked 64-row loop.
    {
        constexpr int R = 192;
        const size_t tiny_scratch = static_cast<size_t>(64) * static_cast<size_t>(hc_lr + hc);
        ck(cudaMemsetAsync(d_lo, 0, static_cast<size_t>(R) * hc_lr * sizeof(float), st), "z lo fb");
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, nullptr, d_inj,
                                       d_scratch, tiny_scratch, hc_dim, hc_lr, hc, true, R, st)) {
            std::fprintf(stderr, "FAIL: wide GR tiny-scratch fallback returned false\n");
            std::exit(1);
        }
        std::vector<float> h_lo(static_cast<size_t>(R) * hc_lr);
        ck(cudaMemcpyAsync(h_lo.data(), d_lo, h_lo.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h fb");
        ck(cudaStreamSynchronize(st), "sync fb");
        std::vector<float> lo_ref, inj_ref;
        ref_down_silu(w_dn_260, h_xn_xq, hc_dim, hc_lr, hc, true, R, lo_ref, inj_ref);
        if (max_abs_diff(h_lo, lo_ref) >= 1e-4f) {
            std::fprintf(stderr, "FAIL: wide GR tiny-scratch fallback parity\n");
            std::exit(1);
        }
    }
    // Wide single-pass COL_X_MAJOR CUDA Graph capture & replay bit-identity check at R=192 and R=256.
    for (int R : {192, 256}) {
        const size_t lo_b = static_cast<size_t>(R) * hc_lr * sizeof(float);
        const size_t inj_b = static_cast<size_t>(R) * hc * sizeof(float);
        const size_t mix_b = static_cast<size_t>(R) * n_embd * sizeof(float);
        const size_t q_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(n_embd);
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, d_lo_xq, d_inj,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, R, st) ||
            !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix, d_mix_xq, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: wide eager run before graph capture (R=%d)\n", R);
            std::exit(1);
        }
        std::vector<float> e_lo(static_cast<size_t>(R) * hc_lr);
        std::vector<float> e_inj(static_cast<size_t>(R) * hc);
        std::vector<float> e_mix(static_cast<size_t>(R) * n_embd);
        std::vector<uint8_t> e_q(q_b);
        ck(cudaMemcpyAsync(e_lo.data(), d_lo, lo_b, cudaMemcpyDeviceToHost, st), "d2h wide e_lo");
        ck(cudaMemcpyAsync(e_inj.data(), d_inj, inj_b, cudaMemcpyDeviceToHost, st), "d2h wide e_inj");
        ck(cudaMemcpyAsync(e_mix.data(), d_mix, mix_b, cudaMemcpyDeviceToHost, st), "d2h wide e_mix");
        ck(cudaMemcpyAsync(e_q.data(), d_mix_xq, q_b, cudaMemcpyDeviceToHost, st), "d2h wide e_q");
        ck(cudaStreamSynchronize(st), "sync wide eager");

        ck(cudaMemsetAsync(d_lo, 0, lo_b, st), "z wide lo");
        ck(cudaMemsetAsync(d_inj, 0, inj_b, st), "z wide inj");
        ck(cudaMemsetAsync(d_mix, 0, mix_b, st), "z wide mix");
        ck(cudaMemsetAsync(d_mix_xq, 0, q_b, st), "z wide q");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "wide begin cap");
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, d_lo_xq, d_inj,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, R, st) ||
            !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix, d_mix_xq, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: wide graph capture launch (R=%d)\n", R);
            std::exit(1);
        }
        ck(cudaStreamEndCapture(st, &g), "wide end cap");
        ck(cudaGraphInstantiateWithFlags(&ge, g, 0), "wide inst");
        ck(cudaGraphDestroy(g), "wide destroy g");
        ck(cudaGraphLaunch(ge, st), "wide launch g");
        std::vector<float> g_lo(static_cast<size_t>(R) * hc_lr);
        std::vector<float> g_inj(static_cast<size_t>(R) * hc);
        std::vector<float> g_mix(static_cast<size_t>(R) * n_embd);
        std::vector<uint8_t> g_q(q_b);
        ck(cudaMemcpyAsync(g_lo.data(), d_lo, lo_b, cudaMemcpyDeviceToHost, st), "d2h wide g_lo");
        ck(cudaMemcpyAsync(g_inj.data(), d_inj, inj_b, cudaMemcpyDeviceToHost, st), "d2h wide g_inj");
        ck(cudaMemcpyAsync(g_mix.data(), d_mix, mix_b, cudaMemcpyDeviceToHost, st), "d2h wide g_mix");
        ck(cudaMemcpyAsync(g_q.data(), d_mix_xq, q_b, cudaMemcpyDeviceToHost, st), "d2h wide g_q");
        ck(cudaStreamSynchronize(st), "sync wide graph");
        ck(cudaGraphExecDestroy(ge), "wide destroy ge");
        if (g_lo != e_lo || g_inj != e_inj || g_mix != e_mix || g_q != e_q) {
            std::fprintf(stderr, "FAIL: wide COL_X_MAJOR CUDA Graph replay mismatch (R=%d)\n", R);
            std::exit(1);
        }
    }
    strata::poly::cuda_batch_mtp_wide_override(-1);

    // CUDA Graph capture & replay bit-identity check at R=16 and R=32
    for (int R : {16, 32}) {
        const size_t mix_b = static_cast<size_t>(R) * n_embd * sizeof(float);
        const size_t q_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(n_embd);
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, d_lo_xq, d_inj,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, R, st) ||
            !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix, d_mix_xq, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: eager run before graph capture (R=%d)\n", R);
            std::exit(1);
        }
        std::vector<float> e_mix(static_cast<size_t>(R) * n_embd);
        std::vector<uint8_t> e_q(q_b);
        ck(cudaMemcpyAsync(e_mix.data(), d_mix, mix_b, cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaMemcpyAsync(e_q.data(), d_mix_xq, q_b, cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaStreamSynchronize(st), "sync");

        ck(cudaMemsetAsync(d_mix, 0, mix_b, st), "z");
        ck(cudaMemsetAsync(d_mix_xq, 0, q_b, st), "z");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin cap");
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, d_lo_xq, d_inj,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, R, st) ||
            !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix, d_mix_xq, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: graph capture launch (R=%d)\n", R);
            std::exit(1);
        }
        ck(cudaStreamEndCapture(st, &g), "end cap");
        ck(cudaGraphInstantiateWithFlags(&ge, g, 0), "inst");
        ck(cudaGraphDestroy(g), "destroy g");
        ck(cudaGraphLaunch(ge, st), "launch g");
        std::vector<float> g_mix(static_cast<size_t>(R) * n_embd);
        std::vector<uint8_t> g_q(q_b);
        ck(cudaMemcpyAsync(g_mix.data(), d_mix, mix_b, cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaMemcpyAsync(g_q.data(), d_mix_xq, q_b, cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaGraphExecDestroy(ge), "destroy ge");
        if (g_mix != e_mix || g_q != e_q) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay mismatch (R=%d)\n", R);
            std::exit(1);
        }
    }

    ck(cudaFree(d_w_dn_260), "f");
    ck(cudaFree(d_w_dn_256), "f");
    ck(cudaFree(d_w_up), "f");
    ck(cudaFree(d_xn), "f");
    ck(cudaFree(d_lo), "f");
    ck(cudaFree(d_inj), "f");
    ck(cudaFree(d_mix), "f");
    ck(cudaFree(d_scratch), "f");
    ck(cudaFree(d_xn_xq), "f");
    ck(cudaFree(d_lo_xq), "f");
    ck(cudaFree(d_lo_xq_ref), "f");
    ck(cudaFree(d_mix_xq), "f");
    ck(cudaFree(d_mix_xq_ref), "f");
}

void test_gr_norm_vec4_vs_scalar(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_dim = hc * n_embd;
    constexpr float eps = 1e-6f;
    constexpr int max_rows = 32;

    auto r0 = rand_vec(static_cast<size_t>(max_rows) * hc_dim, rng, 1.0f);
    auto bo = rand_vec(static_cast<size_t>(max_rows) * n_embd, rng, 0.8f);
    auto pinj = rand_vec(static_cast<size_t>(max_rows) * hc, rng, 1.5f);
    auto wn = rand_vec(static_cast<size_t>(hc_dim), rng, 1.0f);

    const size_t r_b = r0.size() * sizeof(float);
    const size_t xq_b = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(hc_dim);

    float *d_r_s = nullptr, *d_r_v = nullptr, *d_bo = nullptr, *d_pinj = nullptr, *d_wn = nullptr;
    float *d_xn_s = nullptr, *d_xn_v = nullptr, *d_rs_s = nullptr, *d_rs_v = nullptr;
    void *d_xq_s = nullptr, *d_xq_v = nullptr, *d_xq_ref = nullptr;
    ck(cudaMalloc(&d_r_s, r_b), "m");
    ck(cudaMalloc(&d_r_v, r_b), "m");
    ck(cudaMalloc(&d_bo, bo.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_pinj, pinj.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_wn, wn.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_xn_s, r_b), "m");
    ck(cudaMalloc(&d_xn_v, r_b), "m");
    ck(cudaMalloc(&d_rs_s, static_cast<size_t>(max_rows) * hc * sizeof(float)), "m");
    ck(cudaMalloc(&d_rs_v, static_cast<size_t>(max_rows) * hc * sizeof(float)), "m");
    ck(cudaMalloc(&d_xq_s, xq_b), "m");
    ck(cudaMalloc(&d_xq_v, xq_b), "m");
    ck(cudaMalloc(&d_xq_ref, xq_b), "m");

    ck(cudaMemcpyAsync(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice, st), "c");
    ck(cudaMemcpyAsync(d_pinj, pinj.data(), pinj.size() * sizeof(float), cudaMemcpyHostToDevice, st), "c");
    ck(cudaMemcpyAsync(d_wn, wn.data(), wn.size() * sizeof(float), cudaMemcpyHostToDevice, st), "c");

    for (int R : {1, 7, 16, 32}) {
        const size_t cur_r_n = static_cast<size_t>(R) * hc_dim;
        const size_t cur_r_b = cur_r_n * sizeof(float);
        const size_t cur_xq_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(hc_dim);

        for (int wp = 0; wp < 2; ++wp) {
            for (int qt = 0; qt < 2; ++qt) {
                const bool write_prev = (wp == 1);
                const bool quant = (qt == 1);

                ck(cudaMemcpyAsync(d_r_s, r0.data(), cur_r_b, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_r_v, r0.data(), cur_r_b, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemsetAsync(d_xn_s, 0, cur_r_b, st), "z");
                ck(cudaMemsetAsync(d_xn_v, 0, cur_r_b, st), "z");
                ck(cudaMemsetAsync(d_xq_s, 0, cur_xq_b, st), "z");
                ck(cudaMemsetAsync(d_xq_v, 0, cur_xq_b, st), "z");

                // Scalar reference (override = 0)
                q4_gr_planes_mma_override(0);
                if (write_prev) {
                    q4_gr_write_norm_quant(d_r_s, d_bo, d_pinj, d_wn, d_xn_s, quant ? d_xq_s : nullptr,
                                           n_embd, hc, R, eps, st);
                } else {
                    q4_gr_norm_quant(d_r_s, d_wn, d_xn_s, quant ? d_xq_s : nullptr, n_embd, hc, R, eps, st);
                }

                // CUDA vec4 fast path (override = 1)
                q4_gr_planes_mma_override(1);
                if (write_prev) {
                    q4_gr_write_norm_quant(d_r_v, d_bo, d_pinj, d_wn, d_xn_v, quant ? d_xq_v : nullptr,
                                           n_embd, hc, R, eps, st);
                } else {
                    q4_gr_norm_quant(d_r_v, d_wn, d_xn_v, quant ? d_xq_v : nullptr, n_embd, hc, R, eps, st);
                }
                if (quant) {
                    strata::kernels::native_quantize_q8_1(d_xn_v, d_xq_ref, hc_dim * R, 1, st);
                }

                std::vector<float> hr_s(cur_r_n), hr_v(cur_r_n), hxn_s(cur_r_n), hxn_v(cur_r_n);
                ck(cudaMemcpyAsync(hr_s.data(), d_r_s, cur_r_b, cudaMemcpyDeviceToHost, st), "d2h");
                ck(cudaMemcpyAsync(hr_v.data(), d_r_v, cur_r_b, cudaMemcpyDeviceToHost, st), "d2h");
                ck(cudaMemcpyAsync(hxn_s.data(), d_xn_s, cur_r_b, cudaMemcpyDeviceToHost, st), "d2h");
                ck(cudaMemcpyAsync(hxn_v.data(), d_xn_v, cur_r_b, cudaMemcpyDeviceToHost, st), "d2h");

                std::vector<uint8_t> hxq_v_raw(quant ? cur_xq_b : 0u), hxq_ref_raw(quant ? cur_xq_b : 0u);
                std::vector<Q81Host> hxq_s(quant ? cur_r_n / 32 : 0u), hxq_v(quant ? cur_r_n / 32 : 0u);
                if (quant) {
                    ck(cudaMemcpyAsync(hxq_v_raw.data(), d_xq_v, cur_xq_b, cudaMemcpyDeviceToHost, st), "d2h");
                    ck(cudaMemcpyAsync(hxq_ref_raw.data(), d_xq_ref, cur_xq_b, cudaMemcpyDeviceToHost, st), "d2h");
                    ck(cudaMemcpyAsync(hxq_s.data(), d_xq_s, cur_xq_b, cudaMemcpyDeviceToHost, st), "d2h");
                    ck(cudaMemcpyAsync(hxq_v.data(), d_xq_v, cur_xq_b, cudaMemcpyDeviceToHost, st), "d2h");
                }
                ck(cudaStreamSynchronize(st), "sync norm");

                const float dr = max_abs_diff(hr_s, hr_v);
                const float dxn = max_abs_diff(hxn_s, hxn_v);
                if (dr != 0.0f || dxn > 1e-6f) {
                    std::fprintf(stderr, "FAIL gr_norm vec4 vs scalar (R=%d wp=%d q=%d): dr=%.2e dxn=%.2e\n",
                                 R, wp, qt, dr, dxn);
                    std::exit(1);
                }
                if (quant) {
                    if (hxq_v_raw != hxq_ref_raw) {
                        std::fprintf(stderr, "FAIL gr_norm vec4 Q8_1 mismatch vs native_quantize_q8_1 (R=%d wp=%d)\n",
                                     R, wp);
                        std::exit(1);
                    }
                    verify_q8_1_dequant(hxq_v, hxn_v, hc_dim, R, "gr_norm_vec4");
                    // Also check block-by-block parity between vec4 Q8_1 and scalar Q8_1
                    int code_diffs = 0;
                    for (size_t b = 0; b < hxq_s.size(); ++b) {
                        const float ds = __half2float(hxq_s[b].d);
                        const float dv = __half2float(hxq_v[b].d);
                        const float dtol = std::max(1e-5f, 2e-3f * std::fabs(ds));
                        if (std::fabs(ds - dv) > dtol) {
                            std::fprintf(stderr, "FAIL gr_norm Q8_1 scale diff (R=%d wp=%d b=%zu): %.6f vs %.6f\n",
                                         R, wp, b, ds, dv);
                            std::exit(1);
                        }
                        for (int k = 0; k < 32; ++k) {
                            const int dq = std::abs(static_cast<int>(hxq_s[b].qs[k]) - static_cast<int>(hxq_v[b].qs[k]));
                            if (dq > 1) {
                                std::fprintf(stderr, "FAIL gr_norm Q8_1 code diff > 1 (R=%d wp=%d b=%zu k=%d): %d vs %d\n",
                                             R, wp, b, k, (int) hxq_s[b].qs[k], (int) hxq_v[b].qs[k]);
                                std::exit(1);
                            }
                            if (dq == 1) ++code_diffs;
                        }
                    }
                    if (code_diffs > static_cast<int>(cur_r_n / 1000) + 4) {
                        std::fprintf(stderr, "FAIL gr_norm Q8_1 too many 1-LSB diffs (%d / %zu, R=%d wp=%d)\n",
                                     code_diffs, cur_r_n, R, wp);
                        std::exit(1);
                    }
                }
            }
        }

        // Also test q4_gr_norm_rs_quant (both with and without block_out)
        for (int wp = 0; wp < 2; ++wp) {
            ck(cudaMemcpyAsync(d_r_s, r0.data(), cur_r_b, cudaMemcpyHostToDevice, st), "c");
            ck(cudaMemcpyAsync(d_r_v, r0.data(), cur_r_b, cudaMemcpyHostToDevice, st), "c");
            q4_gr_planes_mma_override(0);
            q4_gr_norm_rs_quant(d_r_s, wp ? d_bo : nullptr, wp ? d_pinj : nullptr, d_wn, d_rs_s, d_xn_s, d_xq_s,
                                n_embd, hc, R, eps, st);
            q4_gr_planes_mma_override(1);
            q4_gr_norm_rs_quant(d_r_v, wp ? d_bo : nullptr, wp ? d_pinj : nullptr, d_wn, d_rs_v, d_xn_v, d_xq_v,
                                n_embd, hc, R, eps, st);
            std::vector<float> hrs_s(static_cast<size_t>(R) * hc), hrs_v(static_cast<size_t>(R) * hc);
            std::vector<float> hxn_s(cur_r_n), hxn_v(cur_r_n);
            ck(cudaMemcpyAsync(hrs_s.data(), d_rs_s, hrs_s.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
            ck(cudaMemcpyAsync(hrs_v.data(), d_rs_v, hrs_v.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
            ck(cudaMemcpyAsync(hxn_s.data(), d_xn_s, cur_r_b, cudaMemcpyDeviceToHost, st), "d2h");
            ck(cudaMemcpyAsync(hxn_v.data(), d_xn_v, cur_r_b, cudaMemcpyDeviceToHost, st), "d2h");
            ck(cudaStreamSynchronize(st), "sync rs");
            if (max_abs_diff(hrs_s, hrs_v) > 1e-6f || max_abs_diff(hxn_s, hxn_v) > 1e-6f) {
                std::fprintf(stderr, "FAIL q4_gr_norm_rs_quant vec4 vs scalar (R=%d wp=%d)\n", R, wp);
                std::exit(1);
            }
        }
    }

    q4_gr_planes_mma_override(-1);

    ck(cudaFree(d_r_s), "f");
    ck(cudaFree(d_r_v), "f");
    ck(cudaFree(d_bo), "f");
    ck(cudaFree(d_pinj), "f");
    ck(cudaFree(d_wn), "f");
    ck(cudaFree(d_xn_s), "f");
    ck(cudaFree(d_xn_v), "f");
    ck(cudaFree(d_rs_s), "f");
    ck(cudaFree(d_rs_v), "f");
    ck(cudaFree(d_xq_s), "f");
    ck(cudaFree(d_xq_v), "f");
    ck(cudaFree(d_xq_ref), "f");
}

uint16_t host_f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__half host_ushort_to_half(uint16_t bits) {
    __half h{};
    std::memcpy(&h, &bits, sizeof(bits));
    return h;
}

void test_dequant_planes_to_bf16(std::mt19937& rng, cudaStream_t st) {
    struct Shape {
        int n_out;
        int n_in;
    };
    const Shape shapes[] = {
        {8192, 256},
        {64, 32},
        {256, 512},
        {1, 32},
        {37, 96},
    };
    const uint16_t edge_scales[] = {
        0x0000u,  // +0.0
        0x8000u,  // -0.0
        0x0001u,  // +min subnormal
        0x8001u,  // -min subnormal
        0x3c00u,  // +1.0
        0xbc00u,  // -1.0
        0x3c04u,  // +1.0 + 2^-8 (exact BF16 round-to-nearest-even tie -> round down)
        0x3c0cu,  // +1.0 + 3*2^-8 (exact BF16 round-to-nearest-even tie -> round up)
        0x7bffu,  // +65504.0 (max finite half)
        0xfbffu,  // -65504.0
        0x7c00u,  // +inf
        0xfc00u,  // -inf
        0x7e00u,  // +qNaN
        0xfe01u,  // -qNaN
    };
    const int8_t edge_codes[32] = {
        -128, -127, -126, -65, -64, -33, -32, -17,
        -16,  -8,   -4,   -2,  -1,   0,   1,   2,
         3,    4,    7,    8,  15,  16,  31,  32,
        63,   64,   95,   96, 124, 125, 126, 127,
    };

    for (const Shape& sh : shapes) {
        const size_t total = static_cast<size_t>(sh.n_out) * static_cast<size_t>(sh.n_in);
        const size_t bytes = prefill_q8::q8_planes_bytes(sh.n_out, sh.n_in);
        std::vector<Q80Host> h_q80 = make_q8_0(sh.n_in, sh.n_out, rng, 0.75f);
        const size_t n_edge = std::min(h_q80.size(), sizeof(edge_scales) / sizeof(edge_scales[0]));
        for (size_t b = 0; b < n_edge; ++b) {
            h_q80[b].d = host_ushort_to_half(edge_scales[b]);
            for (int j = 0; j < 32; ++j) h_q80[b].qs[j] = edge_codes[j];
        }

        void* d_q80 = nullptr;
        void* d_planes = nullptr;
        uint16_t* d_ref = nullptr;
        uint16_t* d_got = nullptr;
        ck(cudaMalloc(&d_q80, bytes), "dq malloc q80");
        ck(cudaMalloc(&d_planes, bytes), "dq malloc planes");
        ck(cudaMalloc(&d_ref, total * sizeof(uint16_t)), "dq malloc ref");
        ck(cudaMalloc(&d_got, total * sizeof(uint16_t)), "dq malloc got");
        ck(cudaMemcpyAsync(d_q80, h_q80.data(), bytes, cudaMemcpyHostToDevice, st), "dq h2d q80");
        prefill_q8::repack_q8_0_to_planes(d_q80, sh.n_out, sh.n_in, d_planes, st);

        strata::kernels::dequant_bf16(8, d_q80, 0, sh.n_out, sh.n_in, d_ref, st);
        if (!prefill_q8::dequant_planes_to_bf16(d_planes, sh.n_out, sh.n_in, d_got, st)) {
            std::fprintf(stderr, "FAIL: dequant_planes_to_bf16 returned false for (%d, %d)\n", sh.n_out, sh.n_in);
            std::exit(1);
        }

        std::vector<uint16_t> h_ref(total), h_got(total);
        ck(cudaMemcpyAsync(h_ref.data(), d_ref, total * sizeof(uint16_t), cudaMemcpyDeviceToHost, st), "dq d2h ref");
        ck(cudaMemcpyAsync(h_got.data(), d_got, total * sizeof(uint16_t), cudaMemcpyDeviceToHost, st), "dq d2h got");
        ck(cudaStreamSynchronize(st), "dq sync");

        for (size_t i = 0; i < total; ++i) {
            if (h_got[i] != h_ref[i]) {
                std::fprintf(stderr,
                             "FAIL: dequant_planes_to_bf16 GPU parity mismatch (%d x %d) idx=%zu got=0x%04x ref=0x%04x\n",
                             sh.n_out, sh.n_in, i, h_got[i], h_ref[i]);
                std::exit(1);
            }
            const size_t blk = i >> 5;
            const int j = static_cast<int>(i & 31u);
            const float v = static_cast<float>(h_q80[blk].qs[j]) * __half2float(h_q80[blk].d);
            if (!std::isnan(v)) {
                const uint16_t cpu_bf16 = host_f32_to_bf16_rn(v);
                if (h_got[i] != cpu_bf16) {
                    std::fprintf(stderr,
                                 "FAIL: dequant_planes_to_bf16 CPU parity mismatch (%d x %d) idx=%zu got=0x%04x cpu=0x%04x\n",
                                 sh.n_out, sh.n_in, i, h_got[i], cpu_bf16);
                    std::exit(1);
                }
            }
        }

        // Verify CUDA Graph capture & replay safety on the production Qwen4 w.up shape.
        if (sh.n_out == 8192 && sh.n_in == 256) {
            ck(cudaMemsetAsync(d_got, 0, total * sizeof(uint16_t), st), "dq graph zero");
            ck(cudaStreamSynchronize(st), "dq graph pre-sync");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "dq begin capture");
            if (!prefill_q8::dequant_planes_to_bf16(d_planes, sh.n_out, sh.n_in, d_got, st)) {
                std::fprintf(stderr, "FAIL: dequant_planes_to_bf16 returned false during graph capture\n");
                std::exit(1);
            }
            ck(cudaStreamEndCapture(st, &graph), "dq end capture");
            ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "dq instantiate");
            ck(cudaGraphDestroy(graph), "dq destroy graph");
            ck(cudaGraphLaunch(exec, st), "dq launch graph");
            ck(cudaMemcpyAsync(h_got.data(), d_got, total * sizeof(uint16_t), cudaMemcpyDeviceToHost, st),
               "dq d2h graph");
            ck(cudaStreamSynchronize(st), "dq sync graph");
            ck(cudaGraphExecDestroy(exec), "dq destroy exec");
            if (h_got != h_ref) {
                std::fprintf(stderr, "FAIL: dequant_planes_to_bf16 graph replay mismatch\n");
                std::exit(1);
            }
        }

        // Verify 2B-aligned scalar fallback path and fail-closed invalid arguments on (64, 32).
        if (sh.n_out == 64 && sh.n_in == 32) {
            uint8_t* d_planes_pad = nullptr;
            uint8_t* d_got_pad = nullptr;
            ck(cudaMalloc(&d_planes_pad, bytes + 16), "dq malloc planes_pad");
            ck(cudaMalloc(&d_got_pad, total * sizeof(uint16_t) + 16), "dq malloc got_pad");
            ck(cudaMemcpyAsync(d_planes_pad + 2, d_planes, bytes, cudaMemcpyDeviceToDevice, st), "dq d2d +2");
            ck(cudaMemsetAsync(d_got_pad, 0x5A, total * sizeof(uint16_t) + 16, st), "dq canary");
            if (!prefill_q8::dequant_planes_to_bf16(d_planes_pad + 2, sh.n_out, sh.n_in, d_got_pad + 2, st)) {
                std::fprintf(stderr, "FAIL: dequant_planes_to_bf16 2B-aligned fallback returned false\n");
                std::exit(1);
            }
            ck(cudaMemcpyAsync(h_got.data(), d_got_pad + 2, total * sizeof(uint16_t), cudaMemcpyDeviceToHost, st),
               "dq d2h +2");
            ck(cudaStreamSynchronize(st), "dq sync +2");
            if (h_got != h_ref) {
                std::fprintf(stderr, "FAIL: dequant_planes_to_bf16 2B-aligned fallback mismatch\n");
                std::exit(1);
            }

            // Fail-closed checks: every invalid call must return false without clobbering canary or raising CUDA error.
            ck(cudaMemsetAsync(d_got_pad, 0xA5, total * sizeof(uint16_t) + 16, st), "dq fail-closed canary");
            ck(cudaStreamSynchronize(st), "dq fail-closed pre-sync");
            const bool any_accepted =
                prefill_q8::dequant_planes_to_bf16(nullptr, sh.n_out, sh.n_in, d_got_pad, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes, sh.n_out, sh.n_in, nullptr, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes, 0, sh.n_in, d_got_pad, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes, -1, sh.n_in, d_got_pad, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes, sh.n_out, 0, d_got_pad, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes, sh.n_out, -32, d_got_pad, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes, sh.n_out, 16, d_got_pad, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes, sh.n_out, 48, d_got_pad, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes_pad + 1, sh.n_out, sh.n_in, d_got_pad, st) ||
                prefill_q8::dequant_planes_to_bf16(d_planes, sh.n_out, sh.n_in, d_got_pad + 1, st);
            if (any_accepted) {
                std::fprintf(stderr, "FAIL: dequant_planes_to_bf16 accepted invalid argument\n");
                std::exit(1);
            }
            ck(cudaGetLastError(), "dq fail-closed no sticky error");
            std::vector<uint8_t> h_canary(total * sizeof(uint16_t) + 16);
            ck(cudaMemcpyAsync(h_canary.data(), d_got_pad, h_canary.size(), cudaMemcpyDeviceToHost, st),
               "dq d2h canary");
            ck(cudaStreamSynchronize(st), "dq sync canary");
            for (uint8_t b : h_canary) {
                if (b != 0xA5u) {
                    std::fprintf(stderr, "FAIL: dequant_planes_to_bf16 modified dst on invalid call\n");
                    std::exit(1);
                }
            }
            ck(cudaFree(d_planes_pad), "dq free planes_pad");
            ck(cudaFree(d_got_pad), "dq free got_pad");
        }

        ck(cudaFree(d_q80), "dq free q80");
        ck(cudaFree(d_planes), "dq free planes");
        ck(cudaFree(d_ref), "dq free ref");
        ck(cudaFree(d_got), "dq free got");
    }
}

void test_low_cta_occ_up_parity(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int max_rows = 16;

    auto w_up = make_q8_0(hc_lr, hc_dim, rng, 0.002f);
    void* d_w_up = upload_repacked_q8_planes(w_up, hc_dim, hc_lr, st);
    auto h_xn = rand_vec(static_cast<size_t>(max_rows) * hc_dim, rng, 0.5f);
    auto h_lo = rand_vec(static_cast<size_t>(max_rows) * hc_lr, rng, 0.5f);

    const size_t lo_q8_b = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(hc_lr);
    const size_t mix_q8_b = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(n_embd);

    float *d_xn = nullptr, *d_lo = nullptr, *d_mix0 = nullptr, *d_mix1 = nullptr;
    void *d_lo_xq = nullptr, *d_xq0 = nullptr, *d_xq1 = nullptr;
    ck(cudaMalloc(&d_xn, h_xn.size() * sizeof(float)), "occ m xn");
    ck(cudaMalloc(&d_lo, h_lo.size() * sizeof(float)), "occ m lo");
    ck(cudaMalloc(&d_lo_xq, lo_q8_b), "occ m lo_xq");
    ck(cudaMalloc(&d_mix0, static_cast<size_t>(max_rows) * n_embd * sizeof(float)), "occ m mix0");
    ck(cudaMalloc(&d_mix1, static_cast<size_t>(max_rows) * n_embd * sizeof(float)), "occ m mix1");
    ck(cudaMalloc(&d_xq0, mix_q8_b), "occ m xq0");
    ck(cudaMalloc(&d_xq1, mix_q8_b), "occ m xq1");

    ck(cudaMemcpyAsync(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice, st), "occ h2d xn");
    ck(cudaMemcpyAsync(d_lo, h_lo.data(), h_lo.size() * sizeof(float), cudaMemcpyHostToDevice, st), "occ h2d lo");
    strata::kernels::native_quantize_q8_1(d_lo, d_lo_xq, hc_lr * max_rows, 1, st);
    ck(cudaStreamSynchronize(st), "occ prep");

    for (int R : {9, 12, 16}) {
        const size_t mix_bytes = static_cast<size_t>(R) * n_embd * sizeof(float);
        const size_t xq_bytes = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(n_embd);
        ck(cudaMemsetAsync(d_mix0, 0, mix_bytes, st), "z0");
        ck(cudaMemsetAsync(d_mix1, 0, mix_bytes, st), "z1");
        ck(cudaMemsetAsync(d_xq0, 0, xq_bytes, st), "zq0");
        ck(cudaMemsetAsync(d_xq1, 0, xq_bytes, st), "zq1");

        cuda_low_cta_occ_override(0);
        if (!q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix0, d_xq0, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: LOW_CTA_OCC=0 up failed (R=%d)\n", R);
            std::exit(1);
        }

        cuda_low_cta_occ_override(1);
        if (!q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix1, d_xq1, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: LOW_CTA_OCC=1 up failed (R=%d)\n", R);
            std::exit(1);
        }

        std::vector<uint8_t> m0(mix_bytes), m1(mix_bytes), q0(xq_bytes), q1(xq_bytes);
        ck(cudaMemcpyAsync(m0.data(), d_mix0, mix_bytes, cudaMemcpyDeviceToHost, st), "d2h m0");
        ck(cudaMemcpyAsync(m1.data(), d_mix1, mix_bytes, cudaMemcpyDeviceToHost, st), "d2h m1");
        ck(cudaMemcpyAsync(q0.data(), d_xq0, xq_bytes, cudaMemcpyDeviceToHost, st), "d2h q0");
        ck(cudaMemcpyAsync(q1.data(), d_xq1, xq_bytes, cudaMemcpyDeviceToHost, st), "d2h q1");
        ck(cudaStreamSynchronize(st), "sync occ");

        size_t bit_diffs = 0;
        for (size_t i = 0; i < mix_bytes; ++i) bit_diffs += (m0[i] != m1[i]);
        for (size_t i = 0; i < xq_bytes; ++i) bit_diffs += (q0[i] != q1[i]);
        if (bit_diffs != 0) {
            std::fprintf(stderr, "FAIL: Track 5b LOW_CTA_OCC up parity R=%d bit_diffs=%zu (expected 0)\n", R, bit_diffs);
            std::exit(1);
        }

        // Verify CUDA Graph capture & replay under LOW_CTA_OCC=1.
        ck(cudaMemsetAsync(d_mix1, 0, mix_bytes, st), "zg");
        ck(cudaMemsetAsync(d_xq1, 0, xq_bytes, st), "zqg");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "occ begin cap");
        if (!q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq, d_xn, d_mix1, d_xq1, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: LOW_CTA_OCC=1 graph capture failed (R=%d)\n", R);
            std::exit(1);
        }
        ck(cudaStreamEndCapture(st, &g), "occ end cap");
        ck(cudaGraphInstantiateWithFlags(&ge, g, 0), "occ inst");
        ck(cudaGraphDestroy(g), "occ destroy g");
        ck(cudaGraphLaunch(ge, st), "occ launch");
        std::vector<uint8_t> mg(mix_bytes), qg(xq_bytes);
        ck(cudaMemcpyAsync(mg.data(), d_mix1, mix_bytes, cudaMemcpyDeviceToHost, st), "d2h mg");
        ck(cudaMemcpyAsync(qg.data(), d_xq1, xq_bytes, cudaMemcpyDeviceToHost, st), "d2h qg");
        ck(cudaStreamSynchronize(st), "sync occ g");
        ck(cudaGraphExecDestroy(ge), "occ destroy ge");
        if (mg != m0 || qg != q0) {
            std::fprintf(stderr, "FAIL: Track 5b LOW_CTA_OCC graph replay mismatch (R=%d)\n", R);
            std::exit(1);
        }
    }
    cuda_low_cta_occ_override(-1);

    ck(cudaFree(d_w_up), "f");
    ck(cudaFree(d_xn), "f");
    ck(cudaFree(d_lo), "f");
    ck(cudaFree(d_lo_xq), "f");
    ck(cudaFree(d_mix0), "f");
    ck(cudaFree(d_mix1), "f");
    ck(cudaFree(d_xq0), "f");
    ck(cudaFree(d_xq1), "f");
}

void check_bit_exact_f32_gr(const std::vector<float>& got, const std::vector<float>& ref, const char* label, int R) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL %s (R=%d): size mismatch\n", label, R);
        std::exit(1);
    }
    const float md = max_abs_diff(got, ref);
    const bool eq = got.empty() || std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
    if (md != 0.0f || !eq) {
        std::fprintf(stderr, "FAIL bit-exact %s (R=%d): max_abs=%.3e memcmp_eq=%d\n", label, R, md, (int) eq);
        std::exit(1);
    }
}

void check_bit_exact_bytes_gr(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, const char* label,
                              int R) {
    if (got.size() != ref.size() ||
        (!got.empty() && std::memcmp(got.data(), ref.data(), got.size()) != 0)) {
        std::fprintf(stderr, "FAIL bit-exact bytes %s (R=%d)\n", label, R);
        std::exit(1);
    }
}

void test_gr_planes_cpasync_ca_parity(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;  // 8192
    constexpr int max_rows = 129;

    cuda_low_cta_occ_override(0);
    cuda_cpasync_ca_override(1);
    if (!q4_gr_planes_mma_warmup(0)) {
        std::fprintf(stderr, "FAIL: q4_gr_planes_mma_warmup(0) returned false under cpasync_ca=1\n");
        std::exit(1);
    }
    cuda_cpasync_ca_override(0);

    auto w_dn_260 = make_q8_0(hc_dim, hc_lr + hc, rng, 0.0005f);
    auto w_dn_256 = make_q8_0(hc_dim, hc_lr, rng, 0.0005f);
    auto w_up = make_q8_0(hc_lr, hc_dim, rng, 0.002f);

    void* d_w_dn_260 = upload_repacked_q8_planes(w_dn_260, hc_lr + hc, hc_dim, st);
    void* d_w_dn_256 = upload_repacked_q8_planes(w_dn_256, hc_lr, hc_dim, st);
    void* d_w_up = upload_repacked_q8_planes(w_up, hc_dim, hc_lr, st);

    auto h_xn = rand_vec(static_cast<size_t>(max_rows) * hc_dim, rng, 0.5f);
    const size_t xn_q8_bytes = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(hc_dim);
    const size_t lo_q8_bytes = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(hc_lr);
    const size_t mix_q8_bytes = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(n_embd);
    const size_t scratch_floats = static_cast<size_t>(max_rows) * static_cast<size_t>(hc_dim);

    float *d_xn = nullptr, *d_lo_cg = nullptr, *d_lo_ca = nullptr;
    float *d_inj_cg = nullptr, *d_inj_ca = nullptr, *d_mix_cg = nullptr, *d_mix_ca = nullptr, *d_scratch = nullptr;
    void *d_xn_xq = nullptr, *d_lo_xq_cg = nullptr, *d_lo_xq_ca = nullptr;
    void *d_mix_xq_cg = nullptr, *d_mix_xq_ca = nullptr;
    ck(cudaMalloc(&d_xn, h_xn.size() * sizeof(float)), "ca m xn");
    ck(cudaMalloc(&d_lo_cg, static_cast<size_t>(max_rows) * hc_lr * sizeof(float)), "ca m lo_cg");
    ck(cudaMalloc(&d_lo_ca, static_cast<size_t>(max_rows) * hc_lr * sizeof(float)), "ca m lo_ca");
    ck(cudaMalloc(&d_inj_cg, static_cast<size_t>(max_rows) * hc * sizeof(float)), "ca m inj_cg");
    ck(cudaMalloc(&d_inj_ca, static_cast<size_t>(max_rows) * hc * sizeof(float)), "ca m inj_ca");
    ck(cudaMalloc(&d_mix_cg, static_cast<size_t>(max_rows) * n_embd * sizeof(float)), "ca m mix_cg");
    ck(cudaMalloc(&d_mix_ca, static_cast<size_t>(max_rows) * n_embd * sizeof(float)), "ca m mix_ca");
    ck(cudaMalloc(&d_scratch, scratch_floats * sizeof(float)), "ca m scratch");
    ck(cudaMalloc(&d_xn_xq, xn_q8_bytes), "ca m xn_xq");
    ck(cudaMalloc(&d_lo_xq_cg, lo_q8_bytes), "ca m lo_xq_cg");
    ck(cudaMalloc(&d_lo_xq_ca, lo_q8_bytes), "ca m lo_xq_ca");
    ck(cudaMalloc(&d_mix_xq_cg, mix_q8_bytes), "ca m mix_xq_cg");
    ck(cudaMalloc(&d_mix_xq_ca, mix_q8_bytes), "ca m mix_xq_ca");

    ck(cudaMemcpyAsync(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice, st), "ca h2d xn");
    strata::kernels::native_quantize_q8_1(d_xn, d_xn_xq, hc_dim * max_rows, 1, st);
    ck(cudaStreamSynchronize(st), "ca prep sync");

    const int row_cases[] = {1, 7, 8, 16, 31, 32, 64, 129};
    for (int R : row_cases) {
        const size_t lo_n = static_cast<size_t>(R) * hc_lr;
        const size_t inj_n = static_cast<size_t>(R) * hc;
        const size_t mix_n = static_cast<size_t>(R) * n_embd;
        const size_t r_lo_q8_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(hc_lr);
        const size_t r_mix_q8_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(n_embd);

        for (int mode = 0; mode < 2; ++mode) {
            const bool has_inject = (mode == 0);
            const bool want_mixed_xq = (mode == 0);
            const void* d_wd = has_inject ? d_w_dn_260 : d_w_dn_256;

            ck(cudaMemsetAsync(d_lo_cg, 0, lo_n * sizeof(float), st), "z lo_cg");
            ck(cudaMemsetAsync(d_lo_ca, 0, lo_n * sizeof(float), st), "z lo_ca");
            ck(cudaMemsetAsync(d_inj_cg, 0, inj_n * sizeof(float), st), "z inj_cg");
            ck(cudaMemsetAsync(d_inj_ca, 0, inj_n * sizeof(float), st), "z inj_ca");
            ck(cudaMemsetAsync(d_mix_cg, 0, mix_n * sizeof(float), st), "z mix_cg");
            ck(cudaMemsetAsync(d_mix_ca, 0, mix_n * sizeof(float), st), "z mix_ca");
            ck(cudaMemsetAsync(d_lo_xq_cg, 0, r_lo_q8_b, st), "z lo_xq_cg");
            ck(cudaMemsetAsync(d_lo_xq_ca, 0, r_lo_q8_b, st), "z lo_xq_ca");
            ck(cudaMemsetAsync(d_mix_xq_cg, 0, r_mix_q8_b, st), "z mix_xq_cg");
            ck(cudaMemsetAsync(d_mix_xq_ca, 0, r_mix_q8_b, st), "z mix_xq_ca");

            cuda_cpasync_ca_override(0);
            if (!q4_gr_planes_down_silu_q8(d_wd, d_xn_xq, d_lo_cg, d_lo_xq_cg,
                                           has_inject ? d_inj_cg : nullptr,
                                           d_scratch, scratch_floats,
                                           hc_dim, hc_lr, hc, has_inject, R, st) ||
                !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq_cg, d_xn, d_mix_cg,
                                              want_mixed_xq ? d_mix_xq_cg : nullptr,
                                              n_embd, hc, hc_lr, R, st)) {
                std::fprintf(stderr, "FAIL: cpasync_ca=0 gr down/up returned false (R=%d inj=%d)\n", R, (int) has_inject);
                std::exit(1);
            }

            cuda_cpasync_ca_override(1);
            if (!q4_gr_planes_down_silu_q8(d_wd, d_xn_xq, d_lo_ca, d_lo_xq_ca,
                                           has_inject ? d_inj_ca : nullptr,
                                           d_scratch, scratch_floats,
                                           hc_dim, hc_lr, hc, has_inject, R, st) ||
                !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq_ca, d_xn, d_mix_ca,
                                              want_mixed_xq ? d_mix_xq_ca : nullptr,
                                              n_embd, hc, hc_lr, R, st)) {
                std::fprintf(stderr, "FAIL: cpasync_ca=1 gr down/up returned false (R=%d inj=%d)\n", R, (int) has_inject);
                std::exit(1);
            }

            std::vector<float> h_lo_cg(lo_n), h_lo_ca(lo_n);
            std::vector<float> h_inj_cg(has_inject ? inj_n : 0u), h_inj_ca(has_inject ? inj_n : 0u);
            std::vector<float> h_mix_cg(mix_n), h_mix_ca(mix_n);
            std::vector<uint8_t> h_lo_xq_cg(r_lo_q8_b), h_lo_xq_ca(r_lo_q8_b);
            std::vector<uint8_t> h_mix_xq_cg(want_mixed_xq ? r_mix_q8_b : 0u);
            std::vector<uint8_t> h_mix_xq_ca(want_mixed_xq ? r_mix_q8_b : 0u);

            ck(cudaMemcpyAsync(h_lo_cg.data(), d_lo_cg, lo_n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
            ck(cudaMemcpyAsync(h_lo_ca.data(), d_lo_ca, lo_n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
            if (has_inject) {
                ck(cudaMemcpyAsync(h_inj_cg.data(), d_inj_cg, inj_n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
                ck(cudaMemcpyAsync(h_inj_ca.data(), d_inj_ca, inj_n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
            }
            ck(cudaMemcpyAsync(h_mix_cg.data(), d_mix_cg, mix_n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
            ck(cudaMemcpyAsync(h_mix_ca.data(), d_mix_ca, mix_n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
            ck(cudaMemcpyAsync(h_lo_xq_cg.data(), d_lo_xq_cg, r_lo_q8_b, cudaMemcpyDeviceToHost, st), "d2h");
            ck(cudaMemcpyAsync(h_lo_xq_ca.data(), d_lo_xq_ca, r_lo_q8_b, cudaMemcpyDeviceToHost, st), "d2h");
            if (want_mixed_xq) {
                ck(cudaMemcpyAsync(h_mix_xq_cg.data(), d_mix_xq_cg, r_mix_q8_b, cudaMemcpyDeviceToHost, st), "d2h");
                ck(cudaMemcpyAsync(h_mix_xq_ca.data(), d_mix_xq_ca, r_mix_q8_b, cudaMemcpyDeviceToHost, st), "d2h");
            }
            ck(cudaStreamSynchronize(st), "ca parity sync");

            check_bit_exact_f32_gr(h_lo_ca, h_lo_cg, "q4_gr_down_q8p lo", R);
            if (has_inject) check_bit_exact_f32_gr(h_inj_ca, h_inj_cg, "q4_gr_down_q8p inject", R);
            check_bit_exact_bytes_gr(h_lo_xq_ca, h_lo_xq_cg, "q4_gr_down_q8p lo_xq", R);
            check_bit_exact_f32_gr(h_mix_ca, h_mix_cg, "q4_gr_up_q8p mixed", R);
            if (want_mixed_xq) check_bit_exact_bytes_gr(h_mix_xq_ca, h_mix_xq_cg, "q4_gr_up_q8p mixed_xq", R);
        }
    }

    // CUDA Graph capture & replay bit-identity under cpasync_ca=1 across R=8/16/32/64
    cuda_cpasync_ca_override(1);
    for (int R : {8, 16, 32, 64}) {
        const size_t mix_b = static_cast<size_t>(R) * n_embd * sizeof(float);
        const size_t q_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(n_embd);
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo_ca, d_lo_xq_ca, d_inj_ca,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, R, st) ||
            !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq_ca, d_xn, d_mix_ca, d_mix_xq_ca, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: cpasync_ca=1 eager before graph capture (R=%d)\n", R);
            std::exit(1);
        }
        std::vector<float> e_mix(static_cast<size_t>(R) * n_embd);
        std::vector<uint8_t> e_q(q_b);
        ck(cudaMemcpyAsync(e_mix.data(), d_mix_ca, mix_b, cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaMemcpyAsync(e_q.data(), d_mix_xq_ca, q_b, cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaStreamSynchronize(st), "sync");

        ck(cudaMemsetAsync(d_mix_ca, 0, mix_b, st), "z");
        ck(cudaMemsetAsync(d_mix_xq_ca, 0, q_b, st), "z");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "ca begin cap");
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo_ca, d_lo_xq_ca, d_inj_ca,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, R, st) ||
            !q4_gr_planes_up_gate_mean_q8(d_w_up, d_lo_xq_ca, d_xn, d_mix_ca, d_mix_xq_ca, n_embd, hc, hc_lr, R, st)) {
            std::fprintf(stderr, "FAIL: cpasync_ca=1 graph capture launch (R=%d)\n", R);
            std::exit(1);
        }
        ck(cudaStreamEndCapture(st, &g), "ca end cap");
        ck(cudaGraphInstantiateWithFlags(&ge, g, 0), "ca inst");
        ck(cudaGraphDestroy(g), "ca destroy g");
        ck(cudaGraphLaunch(ge, st), "ca launch g");
        std::vector<float> g_mix(static_cast<size_t>(R) * n_embd);
        std::vector<uint8_t> g_q(q_b);
        ck(cudaMemcpyAsync(g_mix.data(), d_mix_ca, mix_b, cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaMemcpyAsync(g_q.data(), d_mix_xq_ca, q_b, cudaMemcpyDeviceToHost, st), "d2h");
        ck(cudaStreamSynchronize(st), "ca sync");
        ck(cudaGraphExecDestroy(ge), "ca destroy ge");
        check_bit_exact_f32_gr(g_mix, e_mix, "cpasync_ca=1 graph mixed", R);
        check_bit_exact_bytes_gr(g_q, e_q, "cpasync_ca=1 graph mixed_xq", R);
    }

    cuda_cpasync_ca_override(-1);
    cuda_low_cta_occ_override(-1);

    ck(cudaFree(d_w_dn_260), "f");
    ck(cudaFree(d_w_dn_256), "f");
    ck(cudaFree(d_w_up), "f");
    ck(cudaFree(d_xn), "f");
    ck(cudaFree(d_lo_cg), "f");
    ck(cudaFree(d_lo_ca), "f");
    ck(cudaFree(d_inj_cg), "f");
    ck(cudaFree(d_inj_ca), "f");
    ck(cudaFree(d_mix_cg), "f");
    ck(cudaFree(d_mix_ca), "f");
    ck(cudaFree(d_scratch), "f");
    ck(cudaFree(d_xn_xq), "f");
    ck(cudaFree(d_lo_xq_cg), "f");
    ck(cudaFree(d_lo_xq_ca), "f");
    ck(cudaFree(d_mix_xq_cg), "f");
    ck(cudaFree(d_mix_xq_ca), "f");
}

void test_gr_down_2row_130cta(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;  // 8192
    constexpr int max_rows = 8;

    bool is_4090d_linux = false;
#if defined(__linux__)
    if (::access("/dev/dxg", F_OK) != 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            constexpr size_t k20GiB = static_cast<size_t>(20) << 30;
            constexpr size_t k28GiB = static_cast<size_t>(28) << 30;
            is_4090d_linux = (prop.major == 8 && prop.minor == 9 &&
                              prop.multiProcessorCount == 114 &&
                              prop.totalGlobalMem >= k20GiB && prop.totalGlobalMem <= k28GiB);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif

    if (q4_gr_down_2row_max_local_bytes_for_test() != 0u) {
        std::fprintf(stderr, "FAIL: gr_down_2row_130cta_q8_kernel localSizeBytes != 0\n");
        std::exit(1);
    }

    auto w_dn_260 = make_q8_0(hc_dim, hc_lr + hc, rng, 0.0005f);
    void* d_w_dn_260 = upload_repacked_q8_planes(w_dn_260, hc_lr + hc, hc_dim, st);

    auto h_xn = rand_vec(static_cast<size_t>(max_rows) * hc_dim, rng, 0.5f);
    const size_t xn_q8_bytes = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(hc_dim);
    const size_t lo_q8_bytes = static_cast<size_t>(max_rows) * strata::kernels::native_q8_1_bytes(hc_lr);
    const size_t scratch_floats = static_cast<size_t>(max_rows) * static_cast<size_t>(hc_dim);

    float *d_xn = nullptr, *d_lo = nullptr, *d_inj = nullptr, *d_scratch = nullptr;
    void *d_xn_xq = nullptr, *d_lo_xq = nullptr, *d_lo_xq_ref = nullptr;
    ck(cudaMalloc(&d_xn, h_xn.size() * sizeof(float)), "2r m xn");
    ck(cudaMalloc(&d_lo, static_cast<size_t>(max_rows) * hc_lr * sizeof(float)), "2r m lo");
    ck(cudaMalloc(&d_inj, static_cast<size_t>(max_rows) * hc * sizeof(float)), "2r m inj");
    ck(cudaMalloc(&d_scratch, scratch_floats * sizeof(float)), "2r m scratch");
    ck(cudaMalloc(&d_xn_xq, xn_q8_bytes), "2r m xn_xq");
    ck(cudaMalloc(&d_lo_xq, lo_q8_bytes), "2r m lo_xq");
    ck(cudaMalloc(&d_lo_xq_ref, lo_q8_bytes), "2r m lo_xq_ref");

    ck(cudaMemcpyAsync(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice, st), "2r h2d xn");
    strata::kernels::native_quantize_q8_1(d_xn, d_xn_xq, hc_dim * max_rows, 1, st);
    std::vector<Q81Host> h_xn_xq(static_cast<size_t>(max_rows) * static_cast<size_t>(hc_dim / 32));
    ck(cudaMemcpyAsync(h_xn_xq.data(), d_xn_xq, xn_q8_bytes, cudaMemcpyDeviceToHost, st), "2r d2h xn_xq");
    ck(cudaStreamSynchronize(st), "2r prep sync");

    auto ds_match = [](const Q81Host& a, const Q81Host& b) {
        const float ad = __half2float(a.d), bd = __half2float(b.d);
        const float as = __half2float(a.s), bs = __half2float(b.s);
        const bool d_ok = (std::isnan(ad) && std::isnan(bd)) ||
                          (std::memcmp(&a.d, &b.d, sizeof(__half)) == 0);
        const bool s_ok = (std::isnan(as) && std::isnan(bs)) ||
                          (std::memcmp(&a.s, &b.s, sizeof(__half)) == 0);
        return d_ok && s_ok;
    };

    auto check_case = [&](int R, bool has_lo_xq, bool pass_inj_ptr, uint64_t expect_delta, const char* tag) {
        ck(cudaMemsetAsync(d_lo, 0, static_cast<size_t>(R) * hc_lr * sizeof(float), st), "2r z lo");
        ck(cudaMemsetAsync(d_inj, 0, static_cast<size_t>(R) * hc * sizeof(float), st), "2r z inj");
        ck(cudaMemsetAsync(d_lo_xq, 0, static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(hc_lr), st), "2r z xq");
        const uint64_t c0 = q4_gr_down_2row_launch_count_for_test();
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, has_lo_xq ? d_lo_xq : nullptr,
                                       pass_inj_ptr ? d_inj : nullptr, d_scratch, scratch_floats,
                                       hc_dim, hc_lr, hc, true, R, st)) {
            std::fprintf(stderr, "FAIL: %s returned false (R=%d)\n", tag, R);
            std::exit(1);
        }
        const uint64_t c1 = q4_gr_down_2row_launch_count_for_test();
        if (c1 - c0 != expect_delta) {
            std::fprintf(stderr, "FAIL: %s launch_count delta=%llu expected=%llu (R=%d)\n",
                         tag, (unsigned long long)(c1 - c0), (unsigned long long) expect_delta, R);
            std::exit(1);
        }
        if (has_lo_xq) strata::kernels::native_quantize_q8_1(d_lo, d_lo_xq_ref, hc_lr * R, 1, st);

        std::vector<float> h_lo(static_cast<size_t>(R) * hc_lr);
        std::vector<float> h_inj(pass_inj_ptr ? static_cast<size_t>(R) * hc : 0u);
        const size_t n_q = static_cast<size_t>(R) * static_cast<size_t>(hc_lr / 32);
        std::vector<Q81Host> h_q(has_lo_xq ? n_q : 0u), h_qr(has_lo_xq ? n_q : 0u);
        ck(cudaMemcpyAsync(h_lo.data(), d_lo, h_lo.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "2r d2h lo");
        if (pass_inj_ptr) {
            ck(cudaMemcpyAsync(h_inj.data(), d_inj, h_inj.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "2r d2h inj");
        }
        if (has_lo_xq) {
            ck(cudaMemcpyAsync(h_q.data(), d_lo_xq, n_q * sizeof(Q81Host), cudaMemcpyDeviceToHost, st), "2r d2h xq");
            ck(cudaMemcpyAsync(h_qr.data(), d_lo_xq_ref, n_q * sizeof(Q81Host), cudaMemcpyDeviceToHost, st), "2r d2h xqr");
        }
        ck(cudaStreamSynchronize(st), "2r sync");

        std::vector<float> lo_ref, inj_ref;
        ref_down_silu(w_dn_260, h_xn_xq, hc_dim, hc_lr, hc, pass_inj_ptr, R, lo_ref, inj_ref);
        const float err_lo = max_abs_diff(h_lo, lo_ref);
        const float err_inj = pass_inj_ptr ? max_abs_diff(h_inj, inj_ref) : 0.0f;
        if (err_lo >= 1e-4f || err_inj >= 1e-4f) {
            std::fprintf(stderr, "FAIL %s parity (R=%d): lo=%.2e inj=%.2e\n", tag, R, err_lo, err_inj);
            std::exit(1);
        }
        if (has_lo_xq) {
            verify_q8_1_dequant(h_q, h_lo, hc_lr, R, tag);
            for (size_t b = 0; b < n_q; ++b) {
                if (!ds_match(h_q[b], h_qr[b])) {
                    std::fprintf(stderr, "FAIL %s lo_xq ds mismatch (R=%d b=%zu)\n", tag, R, b);
                    std::exit(1);
                }
                for (int j = 0; j < 32; ++j) {
                    if (std::abs(int(h_q[b].qs[j]) - int(h_qr[b].qs[j])) > 1) {
                        std::fprintf(stderr, "FAIL %s lo_xq byte-diff > 1 (R=%d b=%zu j=%d): %d vs %d\n",
                                     tag, R, b, j, int(h_q[b].qs[j]), int(h_qr[b].qs[j]));
                        std::exit(1);
                    }
                }
            }
        }
    };

    // Enable both GR planes MMA and CUDA autotune (triggers gr_down_2row_130cta_q8_kernel on 4090 D 114 SM for R<=4).
    q4_gr_planes_mma_override(1);
    cuda_detail::set_cuda_autotune_override_for_test(1);
    for (int R : {1, 2, 3, 4}) check_case(R, true, true, is_4090d_linux ? 1u : 0u, "gr_down_2row_on");
    check_case(8, true, true, 0u, "gr_down_2row_r8_fb");
    check_case(3, false, true, 0u, "gr_down_2row_no_lo_xq_fb");
    check_case(3, true, false, 0u, "gr_down_2row_no_inj_fb");

    // Alias overlap (inject = lo + 1) and misaligned pointer fallback checks must NOT hit 2row_130cta.
    {
        const uint64_t c0 = q4_gr_down_2row_launch_count_for_test();
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, d_lo_xq, d_lo + 1,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, 3, st)) {
            std::fprintf(stderr, "FAIL: alias overlap fallback returned false\n");
            std::exit(1);
        }
        ck(cudaStreamSynchronize(st), "2r alias sync");
        const uint64_t c1 = q4_gr_down_2row_launch_count_for_test();
        if (c1 != c0) {
            std::fprintf(stderr, "FAIL: inject=lo+1 alias hit 2row_130cta\n");
            std::exit(1);
        }

        const bool mis_w = q4_gr_planes_down_silu_q8(
            static_cast<const uint8_t*>(d_w_dn_260) + 1, d_xn_xq, d_lo, d_lo_xq, d_inj,
            d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, 3, st);
        const bool mis_x = q4_gr_planes_down_silu_q8(
            d_w_dn_260, static_cast<const uint8_t*>(d_xn_xq) + 1, d_lo, d_lo_xq, d_inj,
            d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, 3, st);
        ck(cudaStreamSynchronize(st), "2r mis sync");
        if (mis_w || mis_x || q4_gr_down_2row_launch_count_for_test() != c1) {
            std::fprintf(stderr, "FAIL: misaligned guard/fallback failed\n");
            std::exit(1);
        }
    }

    // lo_xq edge cases: amax==0, |y|>65504, NaN, +Inf, -0.0f (comparing h_q[b].ds directly vs native_quantize_q8_1).
    {
        auto w_edge = make_q8_0(hc_dim, hc_lr + hc, rng, 0.0005f);
        const int nb = hc_dim / 32;
        auto set_row_single = [&](int r, int8_t qv, uint16_t d_bits) {
            for (int b = 0; b < nb; ++b) {
                w_edge[size_t(r) * nb + b].d = host_ushort_to_half(0x0000u);
                std::memset(w_edge[size_t(r) * nb + b].qs, 0, 32);
            }
            w_edge[size_t(r) * nb].d = host_ushort_to_half(d_bits);
            w_edge[size_t(r) * nb].qs[0] = qv;
        };
        for (int r = 0; r < 32; ++r) set_row_single(r, 0, 0x0000u);          // block 0: amax == 0
        for (int r = 32; r < 64; ++r) set_row_single(r, 127, 0x5c00u);       // block 1: |y| > 65504 (d=256)
        for (int r = 64; r < 96; ++r) set_row_single(r, 0, 0x0000u);
        set_row_single(64, 1, 0x7e00u);                                      // block 2: NaN
        for (int r = 96; r < 128; ++r) set_row_single(r, 0, 0x0000u);
        set_row_single(96, 1, 0x7c00u);                                      // block 3: +Inf
        w_edge[size_t(96) * nb].qs[16] = 1;  // lane=1 reads qoff=16; keep (+Inf * dx) * d0 finite-nonzero -> +Inf
        for (int r = 128; r < 160; ++r) set_row_single(r, 0, 0x8000u);       // block 4: -0.0f

        std::vector<float> h_xn_e(static_cast<size_t>(hc_dim), 0.0f);
        h_xn_e[0] = 100.0f;
        h_xn_e[16] = 100.0f;  // match qoff=16 half of block 0 so lane=1 computes d0=127 (not 0) for +Inf row 96
        ck(cudaMemcpyAsync(d_xn, h_xn_e.data(), h_xn_e.size() * sizeof(float), cudaMemcpyHostToDevice, st), "2r e xn");
        strata::kernels::native_quantize_q8_1(d_xn, d_xn_xq, hc_dim, 1, st);
        void* d_w_edge = upload_repacked_q8_planes(w_edge, hc_lr + hc, hc_dim, st);
        ck(cudaMemsetAsync(d_lo, 0, hc_lr * sizeof(float), st), "2r e z lo");
        ck(cudaMemsetAsync(d_inj, 0, hc * sizeof(float), st), "2r e z inj");
        ck(cudaMemsetAsync(d_lo_xq, 0, strata::kernels::native_q8_1_bytes(hc_lr), st), "2r e z xq");

        const uint64_t c0 = q4_gr_down_2row_launch_count_for_test();
        if (!q4_gr_planes_down_silu_q8(d_w_edge, d_xn_xq, d_lo, d_lo_xq, d_inj,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, 1, st)) {
            std::fprintf(stderr, "FAIL: lo_xq edge case returned false\n");
            std::exit(1);
        }
        if (q4_gr_down_2row_launch_count_for_test() - c0 != (is_4090d_linux ? 1u : 0u)) {
            std::fprintf(stderr, "FAIL: lo_xq edge case dispatch count mismatch\n");
            std::exit(1);
        }
        strata::kernels::native_quantize_q8_1(d_lo, d_lo_xq_ref, hc_lr, 1, st);
        std::vector<Q81Host> h_q(hc_lr / 32), h_qr(hc_lr / 32);
        std::vector<float> h_lo(hc_lr);
        ck(cudaMemcpyAsync(h_lo.data(), d_lo, hc_lr * sizeof(float), cudaMemcpyDeviceToHost, st), "2r e d2h lo");
        ck(cudaMemcpyAsync(h_q.data(), d_lo_xq, h_q.size() * sizeof(Q81Host), cudaMemcpyDeviceToHost, st), "2r e d2h q");
        ck(cudaMemcpyAsync(h_qr.data(), d_lo_xq_ref, h_qr.size() * sizeof(Q81Host), cudaMemcpyDeviceToHost, st), "2r e d2h qr");
        ck(cudaStreamSynchronize(st), "2r e sync");

        if (h_lo[0] != 0.0f || !(std::fabs(h_lo[32]) > 65504.0f) || !std::isnan(h_lo[64]) ||
            !(std::isinf(h_lo[96]) && h_lo[96] > 0.0f)) {
            std::fprintf(stderr, "FAIL: lo_xq edge lo values unexpected: lo0=%f lo32=%f lo64=%f lo96=%f\n",
                         h_lo[0], h_lo[32], h_lo[64], h_lo[96]);
            std::exit(1);
        }
        for (int b = 0; b < hc_lr / 32; ++b) {
            if (!ds_match(h_q[b], h_qr[b])) {
                std::fprintf(stderr, "FAIL: lo_xq edge ds mismatch b=%d: got=(%f,%f) ref=(%f,%f)\n",
                             b, __half2float(h_q[b].d), __half2float(h_q[b].s),
                             __half2float(h_qr[b].d), __half2float(h_qr[b].s));
                std::exit(1);
            }
            if (b != 2) {  // skip NaN qs comparison
                for (int j = 0; j < 32; ++j) {
                    if (std::abs(int(h_q[b].qs[j]) - int(h_qr[b].qs[j])) > 1) {
                        std::fprintf(stderr, "FAIL: lo_xq edge qs mismatch b=%d j=%d: %d vs %d\n",
                                     b, j, int(h_q[b].qs[j]), int(h_qr[b].qs[j]));
                        std::exit(1);
                    }
                }
            }
        }
        ck(cudaFree(d_w_edge), "2r e free");
    }

    // 2x CUDA Graph replay at R=1,2,3,4 with 0xff output poison and mutated xn_xq between replays.
    for (int R : {1, 2, 3, 4}) {
        const size_t lo_b = static_cast<size_t>(R) * hc_lr * sizeof(float);
        const size_t inj_b = static_cast<size_t>(R) * hc * sizeof(float);
        const size_t q_b = static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(hc_lr);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "2r cap begin");
        if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_xn_xq, d_lo, d_lo_xq, d_inj,
                                       d_scratch, scratch_floats, hc_dim, hc_lr, hc, true, R, st)) {
            std::fprintf(stderr, "FAIL: gr_down_2row graph capture returned false (R=%d)\n", R);
            std::exit(1);
        }
        ck(cudaStreamEndCapture(st, &g), "2r cap end");
        ck(cudaGraphInstantiateWithFlags(&ge, g, 0), "2r inst");
        ck(cudaGraphDestroy(g), "2r destroy g");

        for (int rep = 0; rep < 2; ++rep) {
            auto h_xn_rep = rand_vec(static_cast<size_t>(R) * hc_dim, rng, 0.5f);
            ck(cudaMemcpyAsync(d_xn, h_xn_rep.data(), h_xn_rep.size() * sizeof(float), cudaMemcpyHostToDevice, st),
               "2r rep xn");
            strata::kernels::native_quantize_q8_1(d_xn, d_xn_xq, hc_dim * R, 1, st);
            std::vector<Q81Host> h_xqr(static_cast<size_t>(R) * static_cast<size_t>(hc_dim / 32));
            ck(cudaMemcpyAsync(h_xqr.data(), d_xn_xq, static_cast<size_t>(R) * strata::kernels::native_q8_1_bytes(hc_dim),
                               cudaMemcpyDeviceToHost, st), "2r rep xqr");
            ck(cudaMemsetAsync(d_lo, 0xff, lo_b, st), "2r rep poison lo");
            ck(cudaMemsetAsync(d_inj, 0xff, inj_b, st), "2r rep poison inj");
            ck(cudaMemsetAsync(d_lo_xq, 0xff, q_b, st), "2r rep poison q");
            ck(cudaGraphLaunch(ge, st), "2r graph launch");
            std::vector<float> h_lo(static_cast<size_t>(R) * hc_lr), h_inj(static_cast<size_t>(R) * hc);
            std::vector<Q81Host> h_q(static_cast<size_t>(R) * static_cast<size_t>(hc_lr / 32));
            ck(cudaMemcpyAsync(h_lo.data(), d_lo, lo_b, cudaMemcpyDeviceToHost, st), "2r rep d2h lo");
            ck(cudaMemcpyAsync(h_inj.data(), d_inj, inj_b, cudaMemcpyDeviceToHost, st), "2r rep d2h inj");
            ck(cudaMemcpyAsync(h_q.data(), d_lo_xq, q_b, cudaMemcpyDeviceToHost, st), "2r rep d2h q");
            ck(cudaStreamSynchronize(st), "2r rep sync");
            std::vector<float> lo_ref, inj_ref;
            ref_down_silu(w_dn_260, h_xqr, hc_dim, hc_lr, hc, true, R, lo_ref, inj_ref);
            if (max_abs_diff(h_lo, lo_ref) >= 1e-4f || max_abs_diff(h_inj, inj_ref) >= 1e-4f) {
                std::fprintf(stderr, "FAIL: gr_down_2row 2x graph replay mismatch (R=%d rep=%d)\n", R, rep);
                std::exit(1);
            }
            verify_q8_1_dequant(h_q, h_lo, hc_lr, R, "gr_down_2row_graph");
        }
        ck(cudaGraphExecDestroy(ge), "2r destroy ge");
    }

    // Dual non-blocking stream (S1, S2) concurrent stress test: 100 rounds overlapping on GPU.
    {
        cudaStream_t s1 = nullptr, s2 = nullptr;
        ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "2r s1");
        ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "2r s2");
        float *d_xn1 = nullptr, *d_xn2 = nullptr, *d_lo1 = nullptr, *d_lo2 = nullptr;
        float *d_inj1 = nullptr, *d_inj2 = nullptr, *d_sc1 = nullptr, *d_sc2 = nullptr;
        void *d_x1 = nullptr, *d_x2 = nullptr, *d_q1 = nullptr, *d_q2 = nullptr;
        ck(cudaMalloc(&d_xn1, 4u * hc_dim * sizeof(float)), "2r ms xn1");
        ck(cudaMalloc(&d_xn2, 4u * hc_dim * sizeof(float)), "2r ms xn2");
        ck(cudaMalloc(&d_x1, 4u * strata::kernels::native_q8_1_bytes(hc_dim)), "2r ms x1");
        ck(cudaMalloc(&d_x2, 4u * strata::kernels::native_q8_1_bytes(hc_dim)), "2r ms x2");
        ck(cudaMalloc(&d_lo1, 4u * hc_lr * sizeof(float)), "2r ms lo1");
        ck(cudaMalloc(&d_lo2, 4u * hc_lr * sizeof(float)), "2r ms lo2");
        ck(cudaMalloc(&d_inj1, 4u * hc * sizeof(float)), "2r ms inj1");
        ck(cudaMalloc(&d_inj2, 4u * hc * sizeof(float)), "2r ms inj2");
        ck(cudaMalloc(&d_q1, 4u * strata::kernels::native_q8_1_bytes(hc_lr)), "2r ms q1");
        ck(cudaMalloc(&d_q2, 4u * strata::kernels::native_q8_1_bytes(hc_lr)), "2r ms q2");
        ck(cudaMalloc(&d_sc1, scratch_floats * sizeof(float)), "2r ms sc1");
        ck(cudaMalloc(&d_sc2, scratch_floats * sizeof(float)), "2r ms sc2");

        const uint64_t ms_c0 = q4_gr_down_2row_launch_count_for_test();
        for (int round = 0; round < 100; ++round) {
            const int r1 = (round % 4) + 1;
            const int r2 = ((round + 2) % 4) + 1;
            auto h_xn1 = rand_vec(static_cast<size_t>(r1) * hc_dim, rng, 0.5f);
            auto h_xn2 = rand_vec(static_cast<size_t>(r2) * hc_dim, rng, 0.5f);
            ck(cudaMemcpyAsync(d_xn1, h_xn1.data(), h_xn1.size() * sizeof(float), cudaMemcpyHostToDevice, s1), "2r ms h1");
            ck(cudaMemcpyAsync(d_xn2, h_xn2.data(), h_xn2.size() * sizeof(float), cudaMemcpyHostToDevice, s2), "2r ms h2");
            strata::kernels::native_quantize_q8_1(d_xn1, d_x1, hc_dim * r1, 1, s1);
            strata::kernels::native_quantize_q8_1(d_xn2, d_x2, hc_dim * r2, 1, s2);
            ck(cudaMemsetAsync(d_lo1, 0xff, static_cast<size_t>(r1) * hc_lr * sizeof(float), s1), "2r ms p1");
            ck(cudaMemsetAsync(d_lo2, 0xff, static_cast<size_t>(r2) * hc_lr * sizeof(float), s2), "2r ms p2");
            ck(cudaMemsetAsync(d_q1, 0xff, static_cast<size_t>(r1) * strata::kernels::native_q8_1_bytes(hc_lr), s1), "2r ms pq1");
            ck(cudaMemsetAsync(d_q2, 0xff, static_cast<size_t>(r2) * strata::kernels::native_q8_1_bytes(hc_lr), s2), "2r ms pq2");

            // Issue both streams back-to-back before syncing either stream so kernels overlap on GPU.
            if (!q4_gr_planes_down_silu_q8(d_w_dn_260, d_x1, d_lo1, d_q1, d_inj1, d_sc1, scratch_floats,
                                           hc_dim, hc_lr, hc, true, r1, s1) ||
                !q4_gr_planes_down_silu_q8(d_w_dn_260, d_x2, d_lo2, d_q2, d_inj2, d_sc2, scratch_floats,
                                           hc_dim, hc_lr, hc, true, r2, s2)) {
                std::fprintf(stderr, "FAIL: dual-stream launch returned false (round=%d)\n", round);
                std::exit(1);
            }

            std::vector<Q81Host> hx1(size_t(r1) * (hc_dim / 32)), hx2(size_t(r2) * (hc_dim / 32));
            std::vector<float> hl1(size_t(r1) * hc_lr), hl2(size_t(r2) * hc_lr);
            std::vector<float> hi1(size_t(r1) * hc), hi2(size_t(r2) * hc);
            std::vector<Q81Host> hq1(size_t(r1) * (hc_lr / 32)), hq2(size_t(r2) * (hc_lr / 32));
            ck(cudaMemcpyAsync(hx1.data(), d_x1, hx1.size() * sizeof(Q81Host), cudaMemcpyDeviceToHost, s1), "ms dx1");
            ck(cudaMemcpyAsync(hl1.data(), d_lo1, hl1.size() * sizeof(float), cudaMemcpyDeviceToHost, s1), "ms dl1");
            ck(cudaMemcpyAsync(hi1.data(), d_inj1, hi1.size() * sizeof(float), cudaMemcpyDeviceToHost, s1), "ms di1");
            ck(cudaMemcpyAsync(hq1.data(), d_q1, hq1.size() * sizeof(Q81Host), cudaMemcpyDeviceToHost, s1), "ms dq1");
            ck(cudaMemcpyAsync(hx2.data(), d_x2, hx2.size() * sizeof(Q81Host), cudaMemcpyDeviceToHost, s2), "ms dx2");
            ck(cudaMemcpyAsync(hl2.data(), d_lo2, hl2.size() * sizeof(float), cudaMemcpyDeviceToHost, s2), "ms dl2");
            ck(cudaMemcpyAsync(hi2.data(), d_inj2, hi2.size() * sizeof(float), cudaMemcpyDeviceToHost, s2), "ms di2");
            ck(cudaMemcpyAsync(hq2.data(), d_q2, hq2.size() * sizeof(Q81Host), cudaMemcpyDeviceToHost, s2), "ms dq2");
            ck(cudaStreamSynchronize(s1), "ms sync1");
            ck(cudaStreamSynchronize(s2), "ms sync2");

            std::vector<float> lo1_r, inj1_r, lo2_r, inj2_r;
            ref_down_silu(w_dn_260, hx1, hc_dim, hc_lr, hc, true, r1, lo1_r, inj1_r);
            ref_down_silu(w_dn_260, hx2, hc_dim, hc_lr, hc, true, r2, lo2_r, inj2_r);
            if (max_abs_diff(hl1, lo1_r) >= 1e-4f || max_abs_diff(hi1, inj1_r) >= 1e-4f ||
                max_abs_diff(hl2, lo2_r) >= 1e-4f || max_abs_diff(hi2, inj2_r) >= 1e-4f) {
                std::fprintf(stderr, "FAIL: dual-stream concurrent parity mismatch (round=%d r1=%d r2=%d)\n",
                             round, r1, r2);
                std::exit(1);
            }
            verify_q8_1_dequant(hq1, hl1, hc_lr, r1, "dual_s1");
            verify_q8_1_dequant(hq2, hl2, hc_lr, r2, "dual_s2");
        }
        const uint64_t ms_delta = q4_gr_down_2row_launch_count_for_test() - ms_c0;
        if (ms_delta != (is_4090d_linux ? 200u : 0u)) {
            std::fprintf(stderr, "FAIL: dual-stream launch_count delta=%llu\n", (unsigned long long) ms_delta);
            std::exit(1);
        }
        ck(cudaFree(d_xn1), "ms f"); ck(cudaFree(d_xn2), "ms f");
        ck(cudaFree(d_x1), "ms f"); ck(cudaFree(d_x2), "ms f");
        ck(cudaFree(d_lo1), "ms f"); ck(cudaFree(d_lo2), "ms f");
        ck(cudaFree(d_inj1), "ms f"); ck(cudaFree(d_inj2), "ms f");
        ck(cudaFree(d_q1), "ms f"); ck(cudaFree(d_q2), "ms f");
        ck(cudaFree(d_sc1), "ms f"); ck(cudaFree(d_sc2), "ms f");
        ck(cudaStreamDestroy(s1), "ms ds1");
        ck(cudaStreamDestroy(s2), "ms ds2");
    }

    // AUTOTUNE=0 and GR_PLANES_MMA=0 rollback checks (fall back cleanly to splitk with full parity & 0 delta).
    ck(cudaMemcpyAsync(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice, st), "2r restore xn");
    strata::kernels::native_quantize_q8_1(d_xn, d_xn_xq, hc_dim * max_rows, 1, st);
    ck(cudaStreamSynchronize(st), "2r restore sync");
    cuda_detail::set_cuda_autotune_override_for_test(0);
    for (int R : {1, 3, 4}) check_case(R, true, true, 0u, "gr_down_autotune0_fb");
    cuda_detail::set_cuda_autotune_override_for_test(1);
    q4_gr_planes_mma_override(0);
    for (int R : {1, 3, 4}) check_case(R, true, true, 0u, "gr_down_mma0_fb");

    cuda_detail::set_cuda_autotune_override_for_test(-1);
    q4_gr_planes_mma_override(-1);

    ck(cudaFree(d_w_dn_260), "2r f");
    ck(cudaFree(d_xn), "2r f");
    ck(cudaFree(d_lo), "2r f");
    ck(cudaFree(d_inj), "2r f");
    ck(cudaFree(d_scratch), "2r f");
    ck(cudaFree(d_xn_xq), "2r f");
    ck(cudaFree(d_lo_xq), "2r f");
    ck(cudaFree(d_lo_xq_ref), "2r f");
}

}  // namespace

int main() {
    test_default_off();

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (!q4_gr_planes_mma_supported(0)) {
        std::printf("SKIP: CUDA device 0 does not support SM80+ q8_planes GR MMA\n");
        return 77;
    }
    if (!q4_gr_planes_mma_warmup(0)) {
        std::fprintf(stderr, "FAIL: q4_gr_planes_mma_warmup(0) returned false\n");
        return 1;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261224u);

    test_gr_planes_down_up(rng, st);
    test_low_cta_occ_up_parity(rng, st);
    test_gr_norm_vec4_vs_scalar(rng, st);
    test_dequant_planes_to_bf16(rng, st);
    test_gr_planes_cpasync_ca_parity(rng, st);
    test_gr_down_2row_130cta(rng, st);

    ck(cudaStreamDestroy(st), "destroy stream");
    std::printf(
        "PASS qwen4_gr_planes_mma_test (default-OFF, R=1..129 down+up+Q8_1 parity, cpasync_ca 0-ULP parity, "
        "graph replay, vec4 gr_norm, dequant_planes_to_bf16)\n");
    return 0;
}
