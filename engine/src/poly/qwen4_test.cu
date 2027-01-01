// src/poly/qwen4_test.cu - unit tests for Qwen4 kernels (qwen4.cu) and GDN sigmoid gate vs FP64 host references.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include "bell_fast_policy.hpp"
#endif
#include "cuda_sm120_decode_opt_policy.hpp"
#include "draft_head_q4.hpp"
#include "gdn_state_bf16.hpp"
#include "hk_chunked_mirror.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_loop.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using namespace strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void test_gr_kernels(std::mt19937& rng, cudaStream_t st) {
    // Test both hc_lr=256 and hc_lr=320 to confirm no hardcoded 320 assumptions.
    for (int hc_lr : {256, 320}) {
        const int n_embd = 256, hc = 4, rows = 5;
        const float eps = 1e-6f;
        auto r0 = rand_vec((size_t) rows * hc * n_embd, rng, 1.5f);
        auto bo = rand_vec((size_t) rows * n_embd, rng, 1.0f);
        auto pinj = rand_vec((size_t) rows * hc, rng, 2.0f);
        auto wnorm = rand_vec((size_t) hc * n_embd, rng, 1.2f);
        auto lo_inj = rand_vec((size_t) rows * (hc_lr + hc), rng, 2.0f);
        auto gate = rand_vec((size_t) rows * hc * n_embd, rng, 2.0f);

        // FP64 reference for write_norm + split_silu + gate_mean
        std::vector<float> r_ref = r0, xn_ref((size_t) rows * hc * n_embd);
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                double gw = 2.0 * sig64((double) pinj[t * hc + c] / hc);
                double ss = 0.0;
                for (int d = 0; d < n_embd; ++d) {
                    double v = (double) r_ref[(t * hc + c) * n_embd + d] + (double) bo[t * n_embd + d] * gw;
                    r_ref[(t * hc + c) * n_embd + d] = (float) v;
                    ss += v * v;
                }
                double inv = 1.0 / std::sqrt(ss / n_embd + eps);
                for (int d = 0; d < n_embd; ++d)
                    xn_ref[(t * hc + c) * n_embd + d] = (float) ((double) r_ref[(t * hc + c) * n_embd + d] * inv * wnorm[c * n_embd + d]);
            }
        }
        std::vector<float> lo_ref((size_t) rows * hc_lr), inj_ref((size_t) rows * hc);
        for (int t = 0; t < rows; ++t) {
            for (int k = 0; k < hc_lr; ++k) {
                double x = (double) lo_inj[t * (hc_lr + hc) + k] / hc;
                lo_ref[t * hc_lr + k] = (float) (x * sig64(x));
            }
            for (int c = 0; c < hc; ++c) inj_ref[t * hc + c] = lo_inj[t * (hc_lr + hc) + hc_lr + c];
        }
        std::vector<float> mixed_ref((size_t) rows * n_embd);
        for (int t = 0; t < rows; ++t) {
            for (int d = 0; d < n_embd; ++d) {
                double s = 0.0;
                for (int c = 0; c < hc; ++c)
                    s += (double) xn_ref[(t * hc + c) * n_embd + d] * sig64((double) gate[(t * hc + c) * n_embd + d]);
                mixed_ref[t * n_embd + d] = (float) (s / hc);
            }
        }

        float *d_r, *d_bo, *d_pinj, *d_wn, *d_xn, *d_li, *d_lo, *d_inj, *d_g, *d_mix;
        void *d_xq_fused, *d_xq_ref;
        const size_t xq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc * n_embd);
        const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);
        ck(cudaMalloc(&d_r, r0.size() * 4), "m");
        ck(cudaMalloc(&d_bo, bo.size() * 4), "m");
        ck(cudaMalloc(&d_pinj, pinj.size() * 4), "m");
        ck(cudaMalloc(&d_wn, wnorm.size() * 4), "m");
        ck(cudaMalloc(&d_xn, xn_ref.size() * 4), "m");
        ck(cudaMalloc(&d_li, lo_inj.size() * 4), "m");
        ck(cudaMalloc(&d_lo, lo_ref.size() * 4), "m");
        ck(cudaMalloc(&d_inj, inj_ref.size() * 4), "m");
        ck(cudaMalloc(&d_g, gate.size() * 4), "m");
        ck(cudaMalloc(&d_mix, mixed_ref.size() * 4), "m");
        ck(cudaMalloc(&d_xq_fused, std::max(xq_b, mxq_b)), "m");
        ck(cudaMalloc(&d_xq_ref, std::max(xq_b, mxq_b)), "m");

        ck(cudaMemcpy(d_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pinj, pinj.data(), pinj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wn, wnorm.data(), wnorm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_li, lo_inj.data(), lo_inj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_g, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "c");

        q4_gr_write_norm_quant(d_r, d_bo, d_pinj, d_wn, d_xn, d_xq_fused, n_embd, hc, rows, eps, st);
        strata::kernels::native_quantize_q8_1(d_xn, d_xq_ref, hc * n_embd * rows, 1, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> qf(xq_b), qr(xq_b);
        std::vector<float> r_out(r0.size()), xn_out(xn_ref.size());
        ck(cudaMemcpy(r_out.data(), d_r, r0.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(xn_out.data(), d_xn, xn_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qf.data(), d_xq_fused, xq_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qr.data(), d_xq_ref, xq_b, cudaMemcpyDeviceToHost), "c");

        if (max_diff(r_out, r_ref) > 1e-5f || max_diff(xn_out, xn_ref) > 2e-5f || qf != qr) {
            std::fprintf(stderr, "FAIL gr_write_norm_quant (hc_lr=%d): r=%.2e xn=%.2e q8_eq=%d\n",
                         hc_lr, max_diff(r_out, r_ref), max_diff(xn_out, xn_ref), (int) (qf == qr));
            std::exit(1);
        }

        q4_gr_split_silu_quant(d_li, d_lo, d_xq_fused, d_inj, hc_lr, hc, rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> lo_out(lo_ref.size()), inj_out(inj_ref.size());
        ck(cudaMemcpy(lo_out.data(), d_lo, lo_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(inj_out.data(), d_inj, inj_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        if (max_diff(lo_out, lo_ref) > 1e-5f || max_diff(inj_out, inj_ref) > 1e-6f) {
            std::fprintf(stderr, "FAIL gr_split_silu_quant (hc_lr=%d)\n", hc_lr);
            std::exit(1);
        }

        q4_gr_gate_mean_quant(d_xn, d_g, d_mix, d_xq_fused, n_embd, hc, rows, st);
        strata::kernels::native_quantize_q8_1(d_mix, d_xq_ref, n_embd * rows, 1, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> mix_out(mixed_ref.size());
        std::vector<uint8_t> mqf(mxq_b), mqr(mxq_b);
        ck(cudaMemcpy(mix_out.data(), d_mix, mixed_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(mqf.data(), d_xq_fused, mxq_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(mqr.data(), d_xq_ref, mxq_b, cudaMemcpyDeviceToHost), "c");
        if (max_diff(mix_out, mixed_ref) > 1e-5f || mqf != mqr) {
            std::fprintf(stderr, "FAIL gr_gate_mean_quant (hc_lr=%d): mix=%.2e q8_eq=%d\n",
                         hc_lr, max_diff(mix_out, mixed_ref), (int) (mqf == mqr));
            std::exit(1);
        }

        cudaFree(d_r); cudaFree(d_bo); cudaFree(d_pinj); cudaFree(d_wn); cudaFree(d_xn);
        cudaFree(d_li); cudaFree(d_lo); cudaFree(d_inj); cudaFree(d_g); cudaFree(d_mix);
        cudaFree(d_xq_fused); cudaFree(d_xq_ref);
    }
    std::printf("PASS gr_kernels (hc_lr=256, 320 + Q8_1 bitwise parity)\n");
}

uint16_t bf16_rne_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_float(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Fused HC up-projection kernels (used by STRATA_POLY_GR_NORM_Q8_FUSED / STRATA_POLY_HC_FP8_GR_OPT):
// q4_gr_norm_rs_quant (the norm kernels' bits, plus each row's inverse RMS), the silu kernels' BF16 copy of lo, and
// q4_gr_up_mean_tc (up projection + gate mean, BF16 tensor cores) vs FP64, with its Q8_1 bytes, repeat, graph,
// token-tail and refusal checks.  Off sm_80+ CUDA the fused kernel must refuse.
void test_gr_up_mean_tc(std::mt19937& rng, cudaStream_t st) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    const bool tc = false;
#else
    int dev = 0, major = 0;
    ck(cudaGetDevice(&dev), "dev");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    const bool tc = major >= 8;
#endif
    struct Case { int n_embd, hc_lr, rows; };
    const Case cases[] = {{256, 256, 1}, {256, 320, 130}, {2048, 256, 129}, {512, 256, 300}};
    const int hc = 4;
    const float eps = 1e-6f;
    float worst = 0.0f;
    for (const Case& cs : cases) {
        const int n_embd = cs.n_embd, hc_lr = cs.hc_lr, rows = cs.rows, hc_dim = hc * n_embd;
        auto r0 = rand_vec((size_t) rows * hc_dim, rng, 1.5f);
        auto bo = rand_vec((size_t) rows * n_embd, rng, 1.0f);
        auto pinj = rand_vec((size_t) rows * hc, rng, 2.0f);
        auto wnorm = rand_vec((size_t) hc_dim, rng, 1.2f);
        auto lo_inj = rand_vec((size_t) rows * (hc_lr + hc), rng, 2.0f);
        auto wup_f = rand_vec((size_t) hc_dim * hc_lr, rng, 0.08f);
        std::vector<uint16_t> wup((size_t) hc_dim * hc_lr);
        for (size_t i = 0; i < wup.size(); ++i) wup[i] = bf16_rne_host(wup_f[i]);

        const size_t xq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
        const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);
        float *d_r, *d_r2, *d_bo, *d_pinj, *d_wn, *d_xn, *d_xn2, *d_rs, *d_li, *d_lo, *d_lo2, *d_inj, *d_mix, *d_mix2;
        void *d_xq, *d_xq2, *d_mxq, *d_mxq2;
        uint16_t *d_lob, *d_wup;
        ck(cudaMalloc(&d_r, r0.size() * 4), "m");
        ck(cudaMalloc(&d_r2, r0.size() * 4), "m");
        ck(cudaMalloc(&d_bo, bo.size() * 4), "m");
        ck(cudaMalloc(&d_pinj, pinj.size() * 4), "m");
        ck(cudaMalloc(&d_wn, wnorm.size() * 4), "m");
        ck(cudaMalloc(&d_xn, r0.size() * 4), "m");
        ck(cudaMalloc(&d_xn2, r0.size() * 4), "m");
        ck(cudaMalloc(&d_rs, (size_t) rows * hc * 4), "m");
        ck(cudaMalloc(&d_li, lo_inj.size() * 4), "m");
        ck(cudaMalloc(&d_lo, (size_t) rows * hc_lr * 4), "m");
        ck(cudaMalloc(&d_lo2, (size_t) rows * hc_lr * 4), "m");
        ck(cudaMalloc(&d_inj, (size_t) rows * hc * 4), "m");
        ck(cudaMalloc(&d_mix, (size_t) rows * n_embd * 4), "m");
        ck(cudaMalloc(&d_mix2, (size_t) rows * n_embd * 4), "m");
        ck(cudaMalloc(&d_xq, xq_b), "m");
        ck(cudaMalloc(&d_xq2, xq_b), "m");
        ck(cudaMalloc(&d_mxq, mxq_b), "m");
        ck(cudaMalloc(&d_mxq2, mxq_b), "m");
        ck(cudaMalloc(&d_lob, (size_t) rows * hc_lr * 2 + 16), "m");
        ck(cudaMalloc(&d_wup, wup.size() * 2), "m");
        ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pinj, pinj.data(), pinj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wn, wnorm.data(), wnorm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_li, lo_inj.data(), lo_inj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wup, wup.data(), wup.size() * 2, cudaMemcpyHostToDevice), "c");

        auto get = [&](const void* d, size_t bytes) {
            std::vector<uint8_t> h(bytes);
            ck(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost), "c");
            return h;
        };
        auto getf = [&](const float* d, size_t count) {
            std::vector<float> h(count);
            ck(cudaMemcpy(h.data(), d, count * 4, cudaMemcpyDeviceToHost), "c");
            return h;
        };

        // 1. q4_gr_norm_rs_quant: the bits of q4_gr_norm_quant / q4_gr_write_norm_quant, and the inverse RMS
        for (int write = 0; write < 2; ++write) {
            ck(cudaMemcpy(d_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_r2, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
            if (write) q4_gr_write_norm_quant(d_r2, d_bo, d_pinj, d_wn, d_xn2, d_xq2, n_embd, hc, rows, eps, st);
            else q4_gr_norm_quant(d_r2, d_wn, d_xn2, d_xq2, n_embd, hc, rows, eps, st);
            q4_gr_norm_rs_quant(d_r, write ? d_bo : nullptr, write ? d_pinj : nullptr, d_wn, d_rs, d_xn, d_xq, n_embd, hc,
                                rows, eps, st);
            ck(cudaStreamSynchronize(st), "sync");
            const auto r_out = getf(d_r, r0.size());
            const auto rs_out = getf(d_rs, (size_t) rows * hc);
            double rs_err = 0.0;
            for (int t = 0; t < rows * hc; ++t) {
                double ss = 0.0;
                for (int d = 0; d < n_embd; ++d) ss += (double) r_out[(size_t) t * n_embd + d] * r_out[(size_t) t * n_embd + d];
                const double inv = 1.0 / std::sqrt(ss / n_embd + eps);
                rs_err = std::max(rs_err, std::fabs(rs_out[t] - inv) / inv);
            }
            if (get(d_r, r0.size() * 4) != get(d_r2, r0.size() * 4) || get(d_xn, r0.size() * 4) != get(d_xn2, r0.size() * 4) ||
                get(d_xq, xq_b) != get(d_xq2, xq_b) || rs_err > 1e-5) {
                std::fprintf(stderr, "FAIL gr_norm_rs_quant (write=%d n_embd=%d rows=%d): rs_rel=%.2e\n", write, n_embd,
                             rows, rs_err);
                std::exit(1);
            }
        }

        // 2. the silu kernels' lo_bf16: lo unchanged, and the copy is lo rounded to nearest even
        for (int split = 0; split < 2; ++split) {
            if (split) {
                q4_gr_split_silu_quant(d_li, d_lo2, nullptr, d_inj, hc_lr, hc, rows, st);
                q4_gr_split_silu_quant(d_li, d_lo, nullptr, d_inj, hc_lr, hc, rows, st, d_lob);
            } else {
                std::vector<float> pre((size_t) rows * hc_lr);
                for (int t = 0; t < rows; ++t)
                    for (int k = 0; k < hc_lr; ++k) pre[(size_t) t * hc_lr + k] = lo_inj[(size_t) t * (hc_lr + hc) + k];
                ck(cudaMemcpy(d_lo, pre.data(), (size_t) rows * hc_lr * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(d_lo2, pre.data(), (size_t) rows * hc_lr * 4, cudaMemcpyHostToDevice), "c");
                q4_gr_silu_quant(d_lo2, nullptr, hc_lr, hc, rows, st);
                q4_gr_silu_quant(d_lo, nullptr, hc_lr, hc, rows, st, d_lob);
            }
            ck(cudaStreamSynchronize(st), "sync");
            const auto lo_out = getf(d_lo, (size_t) rows * hc_lr);
            std::vector<uint16_t> lob((size_t) rows * hc_lr);
            ck(cudaMemcpy(lob.data(), d_lob, lob.size() * 2, cudaMemcpyDeviceToHost), "c");
            bool eq = get(d_lo, lo_out.size() * 4) == get(d_lo2, lo_out.size() * 4);
            for (size_t i = 0; i < lob.size() && eq; ++i) eq = lob[i] == bf16_rne_host(lo_out[i]);
            if (!eq) {
                std::fprintf(stderr, "FAIL gr_silu lo_bf16 (split=%d hc_lr=%d rows=%d)\n", split, hc_lr, rows);
                std::exit(1);
            }
        }

        // 3. q4_gr_up_mean_tc vs FP64 over the BF16 inputs and the norm's r and inverse RMS
        const auto r_h = getf(d_r, r0.size());
        const auto rs_h = getf(d_rs, (size_t) rows * hc);
        std::vector<uint16_t> lob((size_t) rows * hc_lr);
        ck(cudaMemcpy(lob.data(), d_lob, lob.size() * 2, cudaMemcpyDeviceToHost), "c");
        std::vector<float> mix_ref((size_t) rows * n_embd);
        std::vector<double> lo64(hc_lr);
        for (int t = 0; t < rows; ++t) {
            for (int k = 0; k < hc_lr; ++k) lo64[k] = bf16_to_float(lob[(size_t) t * hc_lr + k]);
            for (int d = 0; d < n_embd; ++d) {
                double s = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const uint16_t* w = wup.data() + ((size_t) c * n_embd + d) * hc_lr;
                    double g = 0.0;
                    for (int k = 0; k < hc_lr; ++k) g += (double) bf16_to_float(w[k]) * lo64[k];
                    const double xn = (double) r_h[((size_t) t * hc + c) * n_embd + d] * rs_h[t * hc + c] * wnorm[c * n_embd + d];
                    s += xn * sig64(g);
                }
                mix_ref[(size_t) t * n_embd + d] = (float) (s / hc);
            }
        }
        const bool ok = q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix, d_mxq, rows, n_embd, hc, hc_lr, st);
        if (ok != tc) {
            std::fprintf(stderr, "FAIL gr_up_mean_tc returned %d, expected %d\n", (int) ok, (int) tc);
            std::exit(1);
        }
        auto free_all = [&] {
            for (void* p : {(void*) d_r, (void*) d_r2, (void*) d_bo, (void*) d_pinj, (void*) d_wn, (void*) d_xn, (void*) d_xn2,
                            (void*) d_rs, (void*) d_li, (void*) d_lo, (void*) d_lo2, (void*) d_inj, (void*) d_mix,
                            (void*) d_mix2, d_xq, d_xq2, d_mxq, d_mxq2, (void*) d_lob, (void*) d_wup})
                (void) cudaFree(p);
        };
        if (!ok) {
            free_all();
            continue;
        }
        strata::kernels::native_quantize_q8_1(d_mix, d_mxq2, n_embd * rows, 1, st);
        ck(cudaStreamSynchronize(st), "sync");
        const auto mix_out = getf(d_mix, mix_ref.size());
        const auto mix_bits = get(d_mix, mix_ref.size() * 4);
        const float md = max_diff(mix_out, mix_ref);
        worst = std::max(worst, md);
        if (md > 2e-6f || get(d_mxq, mxq_b) != get(d_mxq2, mxq_b)) {
            std::fprintf(stderr, "FAIL gr_up_mean_tc (n_embd=%d hc_lr=%d rows=%d): mix=%.2e q8_eq=%d\n", n_embd, hc_lr, rows,
                         md, (int) (get(d_mxq, mxq_b) == get(d_mxq2, mxq_b)));
            std::exit(1);
        }

        // the same bits without the Q8_1 output, on a repeat, and from a CUDA graph
        ck(cudaMemset(d_mix, 0, mix_ref.size() * 4), "z");
        if (!q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix, nullptr, rows, n_embd, hc, hc_lr, st)) std::exit(1);
        ck(cudaStreamSynchronize(st), "sync");
        const bool same_noq = get(d_mix, mix_ref.size() * 4) == mix_bits;
        ck(cudaMemset(d_mix, 0, mix_ref.size() * 4), "z");
        ck(cudaMemset(d_mxq, 0, mxq_b), "z");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cap");
        q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix, d_mxq, rows, n_embd, hc, hc_lr, st);
        ck(cudaStreamEndCapture(st, &g), "cap_end");
        ck(cudaGraphInstantiateWithFlags(&ex, g, 0), "inst");
        ck(cudaGraphLaunch(ex, st), "launch");
        ck(cudaStreamSynchronize(st), "sync");
        const bool same_graph = get(d_mix, mix_ref.size() * 4) == mix_bits && get(d_mxq, mxq_b) == get(d_mxq2, mxq_b);
        (void) cudaGraphExecDestroy(ex);
        (void) cudaGraphDestroy(g);
        if (!same_noq || !same_graph) {
            std::fprintf(stderr, "FAIL gr_up_mean_tc bits (n_embd=%d rows=%d): no_q8=%d graph=%d\n", n_embd, rows,
                         (int) same_noq, (int) same_graph);
            std::exit(1);
        }

        // refusals launch nothing: hc != 4, hc_lr % 32 != 0, a misaligned lo
        ck(cudaMemset(d_mix2, 0, mix_ref.size() * 4), "z");
        const auto zero = get(d_mix2, mix_ref.size() * 4);
        const bool refused = !q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix2, nullptr, rows, n_embd, 3, hc_lr, st) &&
                             !q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix2, nullptr, rows, n_embd, hc, hc_lr - 16, st) &&
                             !q4_gr_up_mean_tc(d_lob + 1, d_wup, d_r, d_rs, d_wn, d_mix2, nullptr, rows, n_embd, hc, hc_lr, st);
        ck(cudaStreamSynchronize(st), "sync");
        if (!refused || get(d_mix2, mix_ref.size() * 4) != zero) {
            std::fprintf(stderr, "FAIL gr_up_mean_tc refusals (n_embd=%d)\n", n_embd);
            std::exit(1);
        }

        free_all();
    }
    if (tc)
        std::printf("PASS gr_up_mean_tc (norm_rs + silu lo_bf16 bits; fused vs FP64 max %.2e, Q8_1/no-Q8_1/graph bits, "
                    "token tails, refusals)\n", worst);
    else
        std::printf("PASS gr_up_mean_tc (norm_rs + silu lo_bf16 bits; the fused kernel refuses off sm_80+ CUDA)\n");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Opt-in CUDA GR prefill fast path (STRATA_POLY_CUDA_GR_PREFILL_OPT=1):
// verifies 2-float4 q4_gr_norm_kernel (override 1 vs 0) across q4_gr_norm_quant, q4_gr_write_norm_quant,
// and q4_gr_norm_rs_quant (with/without block_out, xq, xn) for n_embd=2048, hc=4, rows={1,16,128,1024},
// plus q4_gr_gate_mean_quant QUANT=false (float4) vs QUANT=true (scalar) FP32 parity.
void test_cuda_gr_prefill_opt(std::mt19937& rng, cudaStream_t st) {
    struct OverrideGuard {
        ~OverrideGuard() { q4_cuda_gr_prefill_opt_override(-1); }
    } guard;

    q4_cuda_gr_prefill_opt_override(0);
    if (q4_cuda_gr_prefill_opt_enabled()) {
        std::fprintf(stderr, "FAIL cuda_gr_prefill_opt: override(0) returned enabled\n");
        std::exit(1);
    }
    q4_cuda_gr_prefill_opt_override(1);
    if (!q4_cuda_gr_prefill_opt_enabled()) {
        std::fprintf(stderr, "FAIL cuda_gr_prefill_opt: override(1) returned disabled\n");
        std::exit(1);
    }

    auto all_finite = [](const std::vector<float>& v) {
        for (float x : v) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };
    auto check_q8_parity = [](const std::vector<uint8_t>& got, const std::vector<uint8_t>& base,
                              size_t n_blocks, float& worst_d, float& worst_deq) -> bool {
        if (got.size() != n_blocks * 36u || base.size() != n_blocks * 36u) return false;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* bg = got.data() + b * 36u;
            const uint8_t* br = base.data() + b * 36u;
            __half_raw hdg{}, hsg{}, hdr{}, hsr{};
            std::memcpy(&hdg.x, bg + 0, 2);
            std::memcpy(&hsg.x, bg + 2, 2);
            std::memcpy(&hdr.x, br + 0, 2);
            std::memcpy(&hsr.x, br + 2, 2);
            const float dg = __half2float(__half(hdg));
            const float sg = __half2float(__half(hsg));
            const float dr = __half2float(__half(hdr));
            const float sr = __half2float(__half(hsr));
            if (!std::isfinite(dg) || !std::isfinite(sg) || !std::isfinite(dr) || !std::isfinite(sr)) return false;
            worst_d = std::max(worst_d, std::fabs(dg - dr));
            if (std::fabs(dg - dr) > 1e-3f || std::fabs(sg - sr) > 1e-2f) return false;
            for (int j = 0; j < 32; ++j) {
                const int8_t qg = static_cast<int8_t>(bg[4 + j]);
                const int8_t qr = static_cast<int8_t>(br[4 + j]);
                const float vg = dg * static_cast<float>(qg);
                const float vr = dr * static_cast<float>(qr);
                worst_deq = std::max(worst_deq, std::fabs(vg - vr));
                if (std::abs((int) qg - (int) qr) > 1) return false;
            }
        }
        return true;
    };

    const int hc = 4;
    const float eps = 1e-6f;
    float worst_r = 0.0f, worst_xn = 0.0f, worst_rs = 0.0f, worst_q8_d = 0.0f, worst_q8_deq = 0.0f;
    float worst_gm = 0.0f;

    for (int rows : {1, 16, 128, 1024}) {
        const int n_embd = 2048;
        const int hc_dim = hc * n_embd;
        const size_t r_elems = (size_t) rows * hc_dim;
        const size_t bo_elems = (size_t) rows * n_embd;
        const size_t inj_elems = (size_t) rows * hc;
        const size_t xq_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
        const size_t mxq_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);
        const size_t xq_blocks = (size_t) rows * hc * (size_t) (n_embd / 32);

        auto r0 = rand_vec(r_elems, rng, 1.5f);
        auto bo = rand_vec(bo_elems, rng, 1.0f);
        auto pinj = rand_vec(inj_elems, rng, 2.0f);
        auto wnorm = rand_vec((size_t) hc_dim, rng, 1.2f);
        auto gate = rand_vec(r_elems, rng, 2.0f);

        float *d_r_base = nullptr, *d_r_opt = nullptr, *d_bo = nullptr, *d_pinj = nullptr, *d_wn = nullptr;
        float *d_xn_base = nullptr, *d_xn_opt = nullptr, *d_rs_base = nullptr, *d_rs_opt = nullptr;
        float *d_gate = nullptr, *d_mix_base = nullptr, *d_mix_opt = nullptr;
        void *d_xq_base = nullptr, *d_xq_opt = nullptr, *d_xq_nat = nullptr, *d_mxq = nullptr;

        ck(cudaMalloc(&d_r_base, r_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_r_opt, r_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_bo, bo_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_pinj, inj_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_wn, (size_t) hc_dim * sizeof(float)), "m");
        ck(cudaMalloc(&d_xn_base, r_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_xn_opt, r_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_rs_base, inj_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_rs_opt, inj_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_gate, r_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_mix_base, bo_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_mix_opt, bo_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_xq_base, xq_bytes), "m");
        ck(cudaMalloc(&d_xq_opt, xq_bytes), "m");
        ck(cudaMalloc(&d_xq_nat, xq_bytes), "m");
        ck(cudaMalloc(&d_mxq, mxq_bytes), "m");

        ck(cudaMemcpy(d_bo, bo.data(), bo_elems * sizeof(float), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pinj, pinj.data(), inj_elems * sizeof(float), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wn, wnorm.data(), (size_t) hc_dim * sizeof(float), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gate, gate.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice), "c");

        std::vector<float> h_r_base(r_elems), h_r_opt(r_elems);
        std::vector<float> h_xn_base(r_elems), h_xn_opt(r_elems);
        std::vector<float> h_rs_base(inj_elems), h_rs_opt(inj_elems);
        std::vector<uint8_t> h_xq_base(xq_bytes), h_xq_opt(xq_bytes), h_xq_nat(xq_bytes);

        // Modes: 0=q4_gr_norm_quant, 1=q4_gr_write_norm_quant, 2=q4_gr_norm_rs_quant(no write),
        //        3=q4_gr_norm_rs_quant(write), 4=q4_gr_norm_rs_quant(write, xn=nullptr)
        for (int mode = 0; mode < 5; ++mode) {
            const bool write = (mode == 1 || mode == 3 || mode == 4);
            const bool has_rs = (mode >= 2);
            const bool write_xn = (mode != 4);
            for (int quant = 0; quant < 2; ++quant) {
                ck(cudaMemcpy(d_r_base, r0.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(d_r_opt, r0.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice), "c");
                ck(cudaMemset(d_xn_base, 0, r_elems * sizeof(float)), "z");
                ck(cudaMemset(d_xn_opt, 0, r_elems * sizeof(float)), "z");
                ck(cudaMemset(d_rs_base, 0, inj_elems * sizeof(float)), "z");
                ck(cudaMemset(d_rs_opt, 0, inj_elems * sizeof(float)), "z");
                if (quant) {
                    ck(cudaMemset(d_xq_base, 0, xq_bytes), "z");
                    ck(cudaMemset(d_xq_opt, 0, xq_bytes), "z");
                    ck(cudaMemset(d_xq_nat, 0, xq_bytes), "z");
                }

                auto run_mode = [&](int ov, float* dr, float* dxn, float* drs, void* dxq) {
                    q4_cuda_gr_prefill_opt_override(ov);
                    if (mode == 0) {
                        q4_gr_norm_quant(dr, d_wn, dxn, dxq, n_embd, hc, rows, eps, st);
                    } else if (mode == 1) {
                        q4_gr_write_norm_quant(dr, d_bo, d_pinj, d_wn, dxn, dxq, n_embd, hc, rows, eps, st);
                    } else {
                        q4_gr_norm_rs_quant(dr, write ? d_bo : nullptr, write ? d_pinj : nullptr, d_wn,
                                            drs, write_xn ? dxn : nullptr, dxq, n_embd, hc, rows, eps, st);
                    }
                };

                run_mode(0, d_r_base, d_xn_base, d_rs_base, quant ? d_xq_base : nullptr);
                run_mode(1, d_r_opt, d_xn_opt, d_rs_opt, quant ? d_xq_opt : nullptr);
                if (quant && write_xn) {
                    strata::kernels::native_quantize_q8_1(d_xn_opt, d_xq_nat, hc_dim * rows, 1, st);
                }
                ck(cudaStreamSynchronize(st), "sync");

                if (write) {
                    ck(cudaMemcpy(h_r_base.data(), d_r_base, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(h_r_opt.data(), d_r_opt, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
                    const float dr = max_diff(h_r_opt, h_r_base);
                    worst_r = std::max(worst_r, dr);
                    if (!all_finite(h_r_opt) || dr > 1e-5f) {
                        std::fprintf(stderr, "FAIL cuda_gr_prefill_opt r_io (rows=%d mode=%d quant=%d): max=%.2e\n",
                                     rows, mode, quant, dr);
                        std::exit(1);
                    }
                }
                if (write_xn) {
                    ck(cudaMemcpy(h_xn_base.data(), d_xn_base, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(h_xn_opt.data(), d_xn_opt, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
                    const float dxn = max_diff(h_xn_opt, h_xn_base);
                    worst_xn = std::max(worst_xn, dxn);
                    if (!all_finite(h_xn_opt) || dxn > 1e-5f) {
                        std::fprintf(stderr, "FAIL cuda_gr_prefill_opt xn (rows=%d mode=%d quant=%d): max=%.2e\n",
                                     rows, mode, quant, dxn);
                        std::exit(1);
                    }
                }
                if (has_rs) {
                    ck(cudaMemcpy(h_rs_base.data(), d_rs_base, inj_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(h_rs_opt.data(), d_rs_opt, inj_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
                    const float drs = max_diff(h_rs_opt, h_rs_base);
                    worst_rs = std::max(worst_rs, drs);
                    if (!all_finite(h_rs_opt) || drs > 1e-5f) {
                        std::fprintf(stderr, "FAIL cuda_gr_prefill_opt rs (rows=%d mode=%d quant=%d): max=%.2e\n",
                                     rows, mode, quant, drs);
                        std::exit(1);
                    }
                }
                if (quant) {
                    ck(cudaMemcpy(h_xq_base.data(), d_xq_base, xq_bytes, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(h_xq_opt.data(), d_xq_opt, xq_bytes, cudaMemcpyDeviceToHost), "c");
                    if (write_xn) {
                        ck(cudaMemcpy(h_xq_nat.data(), d_xq_nat, xq_bytes, cudaMemcpyDeviceToHost), "c");
                        if (h_xq_opt != h_xq_nat) {
                            std::fprintf(stderr, "FAIL cuda_gr_prefill_opt q8_1 vs native_quantize_q8_1 "
                                                 "(rows=%d mode=%d)\n", rows, mode);
                            std::exit(1);
                        }
                    }
                    if (!check_q8_parity(h_xq_opt, h_xq_base, xq_blocks, worst_q8_d, worst_q8_deq)) {
                        std::fprintf(stderr, "FAIL cuda_gr_prefill_opt q8_1 parity (rows=%d mode=%d): d=%.2e deq=%.2e\n",
                                     rows, mode, worst_q8_d, worst_q8_deq);
                        std::exit(1);
                    }
                }
            }
        }

        // Verify q4_gr_gate_mean_quant QUANT=false (float4 path) vs QUANT=true (scalar path) FP32 parity
        // on non-zero normalized activations.
        q4_cuda_gr_prefill_opt_override(1);
        ck(cudaMemcpy(d_r_opt, r0.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice), "c");
        q4_gr_norm_quant(d_r_opt, d_wn, d_xn_opt, nullptr, n_embd, hc, rows, eps, st);
        q4_gr_gate_mean_quant(d_xn_opt, d_gate, d_mix_base, d_mxq, n_embd, hc, rows, st);
        q4_gr_gate_mean_quant(d_xn_opt, d_gate, d_mix_opt, nullptr, n_embd, hc, rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> h_mix_base(bo_elems), h_mix_opt(bo_elems);
        ck(cudaMemcpy(h_mix_base.data(), d_mix_base, bo_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(h_mix_opt.data(), d_mix_opt, bo_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
        const float dgm = max_diff(h_mix_opt, h_mix_base);
        worst_gm = std::max(worst_gm, dgm);
        if (!all_finite(h_mix_opt) || dgm > 1e-6f) {
            std::fprintf(stderr, "FAIL cuda_gr_prefill_opt gate_mean float4 vs scalar (rows=%d): max=%.2e\n",
                         rows, dgm);
            std::exit(1);
        }

        cudaFree(d_r_base); cudaFree(d_r_opt); cudaFree(d_bo); cudaFree(d_pinj); cudaFree(d_wn);
        cudaFree(d_xn_base); cudaFree(d_xn_opt); cudaFree(d_rs_base); cudaFree(d_rs_opt);
        cudaFree(d_gate); cudaFree(d_mix_base); cudaFree(d_mix_opt);
        cudaFree(d_xq_base); cudaFree(d_xq_opt); cudaFree(d_xq_nat); cudaFree(d_mxq);
    }

    // Also verify non-2048 fallback remains bitwise identical when override(1) is active.
    {
        const int n_embd = 256, rows = 16, hc_dim = hc * n_embd;
        const size_t r_elems = (size_t) rows * hc_dim;
        auto r0 = rand_vec(r_elems, rng, 1.5f);
        auto wnorm = rand_vec((size_t) hc_dim, rng, 1.2f);
        float *d_r = nullptr, *d_wn = nullptr, *d_xn0 = nullptr, *d_xn1 = nullptr;
        ck(cudaMalloc(&d_r, r_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_wn, (size_t) hc_dim * sizeof(float)), "m");
        ck(cudaMalloc(&d_xn0, r_elems * sizeof(float)), "m");
        ck(cudaMalloc(&d_xn1, r_elems * sizeof(float)), "m");
        ck(cudaMemcpy(d_r, r0.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wn, wnorm.data(), (size_t) hc_dim * sizeof(float), cudaMemcpyHostToDevice), "c");
        q4_cuda_gr_prefill_opt_override(0);
        q4_gr_norm_quant(d_r, d_wn, d_xn0, nullptr, n_embd, hc, rows, eps, st);
        q4_cuda_gr_prefill_opt_override(1);
        q4_gr_norm_quant(d_r, d_wn, d_xn1, nullptr, n_embd, hc, rows, eps, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> h0(r_elems), h1(r_elems);
        ck(cudaMemcpy(h0.data(), d_xn0, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(h1.data(), d_xn1, r_elems * sizeof(float), cudaMemcpyDeviceToHost), "c");
        cudaFree(d_r); cudaFree(d_wn); cudaFree(d_xn0); cudaFree(d_xn1);
        if (h0 != h1) {
            std::fprintf(stderr, "FAIL cuda_gr_prefill_opt non-2048 fallback mismatch\n");
            std::exit(1);
        }
    }

    std::printf("PASS cuda_gr_prefill_opt (n_embd=2048 rows=1/16/128/1024 norm/write_norm/norm_rs + gate_mean float4: "
                "r=%.2e xn=%.2e rs=%.2e q8_d=%.2e q8_deq=%.2e gm=%.2e)\n",
                worst_r, worst_xn, worst_rs, worst_q8_d, worst_q8_deq, worst_gm);
}
#endif

void test_ple_kernels(std::mt19937& rng) {
    const int n_embd = 128, hc = 4, D = n_embd * hc, conv_k = 4, dil = 3, hist_len = (conv_k - 1) * dil;
    const int rows = 11;
    const float eps = 1e-6f;
    auto pk = rand_vec((size_t) rows * D, rng, 1.0f);
    auto pv = rand_vec((size_t) rows * n_embd, rng, 1.0f);
    auto hid0 = rand_vec((size_t) rows * D, rng, 1.0f);
    auto wnk = rand_vec(D, rng, 1.0f), wnq = rand_vec(D, rng, 1.0f), wnc = rand_vec(D, rng, 1.0f);
    auto wconv = rand_vec((size_t) D * conv_k, rng, 0.5f);
    auto hist0 = rand_vec((size_t) D * hist_len, rng, 0.5f);

    // FP64 reference
    std::vector<float> gated_ref((size_t) rows * D), cin_ref((size_t) rows * D);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            double ssk = 0, ssq = 0;
            for (int d = 0; d < n_embd; ++d) {
                double kv = pk[(t * hc + c) * n_embd + d], qv = hid0[(t * hc + c) * n_embd + d];
                ssk += kv * kv; ssq += qv * qv;
            }
            double ik = 1.0 / std::sqrt(ssk / n_embd + eps), iq = 1.0 / std::sqrt(ssq / n_embd + eps);
            double dot = 0;
            for (int d = 0; d < n_embd; ++d) {
                double k = pk[(t * hc + c) * n_embd + d] * ik * wnk[c * n_embd + d];
                double q = hid0[(t * hc + c) * n_embd + d] * iq * wnq[c * n_embd + d];
                dot += k * q;
            }
            double s = dot / std::sqrt((double) n_embd);
            double sgn = s > 0.0 ? 1.0 : (s < 0.0 ? -1.0 : 0.0);
            double g = sig64(sgn * std::sqrt(std::max(std::fabs(s), 1e-6)));
            double ssg = 0;
            for (int d = 0; d < n_embd; ++d) {
                double gv = (double) pv[t * n_embd + d] * g;
                gated_ref[(t * hc + c) * n_embd + d] = (float) gv;
                ssg += gv * gv;
            }
            double ig = 1.0 / std::sqrt(ssg / n_embd + eps);
            for (int d = 0; d < n_embd; ++d)
                cin_ref[(t * hc + c) * n_embd + d] = (float) ((double) gated_ref[(t * hc + c) * n_embd + d] * ig * wnc[c * n_embd + d]);
        }
    }
    std::vector<float> hid_ref = hid0, hist_ref = hist0;
    for (int c = 0; c < D; ++c) {
        std::vector<double> ring(hist_len);
        for (int h = 0; h < hist_len; ++h) ring[h] = hist_ref[c * hist_len + h];
        for (int t = 0; t < rows; ++t) {
            double x_cur = cin_ref[t * D + c];
            double acc = wconv[c * conv_k + (conv_k - 1)] * x_cur;
            for (int k = 0; k < conv_k - 1; ++k) acc += wconv[c * conv_k + k] * ring[k * dil];
            double co = acc * sig64(acc);
            hid_ref[t * D + c] = (float) ((double) hid_ref[t * D + c] + (double) gated_ref[t * D + c] + co);
            for (int h = 0; h < hist_len - 1; ++h) ring[h] = ring[h + 1];
            ring[hist_len - 1] = x_cur;
        }
        for (int h = 0; h < hist_len; ++h) hist_ref[c * hist_len + h] = (float) ring[h];
    }

    float *d_pk, *d_pv, *d_hid, *d_wnk, *d_wnq, *d_wnc, *d_g, *d_cin, *d_wc, *d_hist;
    ck(cudaMalloc(&d_pk, pk.size() * 4), "m"); ck(cudaMalloc(&d_pv, pv.size() * 4), "m");
    ck(cudaMalloc(&d_hid, hid0.size() * 4), "m"); ck(cudaMalloc(&d_wnk, wnk.size() * 4), "m");
    ck(cudaMalloc(&d_wnq, wnq.size() * 4), "m"); ck(cudaMalloc(&d_wnc, wnc.size() * 4), "m");
    ck(cudaMalloc(&d_g, gated_ref.size() * 4), "m"); ck(cudaMalloc(&d_cin, cin_ref.size() * 4), "m");
    ck(cudaMalloc(&d_wc, wconv.size() * 4), "m"); ck(cudaMalloc(&d_hist, hist0.size() * 4), "m");
    ck(cudaMemcpy(d_pk, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_pv, pv.data(), pv.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_hid, hid0.data(), hid0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnk, wnk.data(), wnk.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnq, wnq.data(), wnq.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnc, wnc.data(), wnc.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wc, wconv.data(), wconv.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_hist, hist0.data(), hist0.size() * 4, cudaMemcpyHostToDevice), "c");

    q4_ple_gate_norm(d_pk, d_pv, d_hid, d_wnk, d_wnq, d_wnc, d_g, d_cin, n_embd, hc, rows, eps, nullptr);
    // Verify in-place aliasing (ple_k == gated) matches out-of-place bit-for-bit (0-ULP).
    std::vector<float> g_oop(gated_ref.size()), cin_oop(cin_ref.size());
    std::vector<float> g_ip(gated_ref.size()), cin_ip(cin_ref.size());
    ck(cudaMemcpy(g_oop.data(), d_g, g_oop.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(cin_oop.data(), d_cin, cin_oop.size() * 4, cudaMemcpyDeviceToHost), "c");
    q4_ple_gate_norm(d_pk, d_pv, d_hid, d_wnk, d_wnq, d_wnc, d_pk, d_cin, n_embd, hc, rows, eps, nullptr);
    ck(cudaMemcpy(g_ip.data(), d_pk, g_ip.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(cin_ip.data(), d_cin, cin_ip.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (max_diff(g_ip, g_oop) != 0.0f || max_diff(cin_ip, cin_oop) != 0.0f) {
        std::fprintf(stderr, "FAIL ple_kernels in-place: gated=%.2e conv_in=%.2e\n",
                     max_diff(g_ip, g_oop), max_diff(cin_ip, cin_oop));
        std::exit(1);
    }
    q4_ple_conv_res(d_cin, d_pk, d_wc, d_hist, d_hid, D, conv_k, dil, rows, nullptr);
    std::vector<float> hid_out(hid0.size()), hist_out(hist0.size());
    ck(cudaMemcpy(hid_out.data(), d_hid, hid0.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(hist_out.data(), d_hist, hist0.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (max_diff(hid_out, hid_ref) > 2e-5f || max_diff(hist_out, hist_ref) > 2e-5f) {
        std::fprintf(stderr, "FAIL ple_kernels: hid=%.2e hist=%.2e\n", max_diff(hid_out, hid_ref), max_diff(hist_out, hist_ref));
        std::exit(1);
    }
    cudaFree(d_pk); cudaFree(d_pv); cudaFree(d_hid); cudaFree(d_wnk); cudaFree(d_wnq);
    cudaFree(d_wnc); cudaFree(d_g); cudaFree(d_cin); cudaFree(d_wc); cudaFree(d_hist);
    std::printf("PASS ple_kernels (gate_norm + dilated conv1d dil=3, hist=9)\n");
}

void test_qsa_kernels(std::mt19937& rng) {
    // Test QSA pool (with >16 rows to stress race-free path), score, top-k, and sparse GQA decode + batch vs FP64!
    const int idx_dim = 128, idx_heads = 4, idx_block = 4, top_blocks = 16;
    const int n_kv_total = 131; // 32 complete blocks + 3 tail cells -> top_blocks=16 < 32 triggers sparse!
    const int n_head = 16, n_kv = 2, head_dim = 256, n_rot = 64, sections = 32;
    const float theta_scale = std::pow(10000000.0f, -2.0f / n_rot);
    const float scale = 1.0f / std::sqrt((float) head_dim);
    const float eps = 1e-6f;
    const int sel_cap = top_blocks * idx_block + idx_block - 1;

    auto kraw_all = rand_vec((size_t) n_kv_total * idx_dim, rng, 1.0f);
    auto wkn = rand_vec(idx_dim, rng, 1.0f);
    auto idx_q = rand_vec((size_t) 2 * idx_heads * idx_dim, rng, 1.0f);
    auto q_attn = rand_vec((size_t) 2 * n_head * head_dim, rng, 0.5f);
    auto k_f32 = rand_vec((size_t) n_kv_total * n_kv * head_dim, rng, 0.5f);
    auto v_f32 = rand_vec((size_t) n_kv_total * n_kv * head_dim, rng, 0.5f);
    std::vector<uint16_t> k_f16(k_f32.size()), v_f16(v_f32.size());
    for (size_t i = 0; i < k_f32.size(); ++i) {
        __half kh = __float2half(k_f32[i]), vh = __float2half(v_f32[i]);
        std::memcpy(&k_f16[i], &kh, 2); std::memcpy(&v_f16[i], &vh, 2);
        k_f32[i] = __half2float(kh); v_f32[i] = __half2float(vh);
    }

    // Feed kraw in two chunks (101 rows > 16, then 30 rows) to verify cross-batch ring continuity and race-freedom!
    float *d_kraw, *d_wkn, *d_ring, *d_pool, *d_iq, *d_sc, *d_q, *d_out, *d_part;
    uint16_t *d_kf16, *d_vf16;
    int32_t *d_sel, *d_cnt;
    const int max_b = n_kv_total / idx_block;
    const size_t part_floats = 16ull * n_head * 8 * (head_dim + 2);
    ck(cudaMalloc(&d_kraw, kraw_all.size() * 4), "m");
    ck(cudaMalloc(&d_wkn, idx_dim * 4), "m");
    ck(cudaMalloc(&d_ring, 32 * idx_dim * 4), "m");
    ck(cudaMalloc(&d_pool, max_b * idx_dim * 4), "m");
    ck(cudaMalloc(&d_iq, idx_q.size() * 4), "m");
    ck(cudaMalloc(&d_sc, 2 * max_b * 4), "m");
    ck(cudaMalloc(&d_sel, 2 * sel_cap * 4), "m");
    ck(cudaMalloc(&d_cnt, 2 * 4), "m");
    ck(cudaMalloc(&d_q, q_attn.size() * 4), "m");
    ck(cudaMalloc(&d_kf16, k_f16.size() * 2), "m");
    ck(cudaMalloc(&d_vf16, v_f16.size() * 2), "m");
    ck(cudaMalloc(&d_out, q_attn.size() * 4), "m");
    ck(cudaMalloc(&d_part, part_floats * 4), "m");
    ck(cudaMemset(d_ring, 0, 32 * idx_dim * 4), "z");
    ck(cudaMemcpy(d_kraw, kraw_all.data(), kraw_all.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wkn, wkn.data(), idx_dim * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_iq, idx_q.data(), idx_q.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_q, q_attn.data(), q_attn.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_kf16, k_f16.data(), k_f16.size() * 2, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_vf16, v_f16.data(), v_f16.size() * 2, cudaMemcpyHostToDevice), "c");

    // Feed kraw in three chunks: 101 rows (>28 large path), 20 rows (<=28 small path), 10 rows (<=28 small path)
    q4_idx_store_pool(d_kraw, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 101, eps, nullptr);
    q4_idx_store_pool(d_kraw + 101 * idx_dim, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 101, 101, 20, eps, nullptr);
    q4_idx_store_pool(d_kraw + 121 * idx_dim, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 121, 121, 10, eps, nullptr);
    q4_qsa_score(d_iq, d_pool, d_sc, max_b, max_b, idx_heads, idx_dim, idx_block, n_kv_total - 2, 2, nullptr);
    q4_qsa_topk(d_sc, max_b, d_sel, sel_cap, d_cnt, top_blocks, idx_block, n_kv_total - 2, 2, nullptr);
    q4_qsa_attend(d_q, d_kf16, d_vf16, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_out, d_part, part_floats,
                  head_dim, n_head, n_kv, 2, scale, 0, nullptr);

    std::vector<float> pool_out(max_b * idx_dim), out_gpu(q_attn.size());
    std::vector<int32_t> sel_out(2 * sel_cap), cnt_out(2);
    ck(cudaMemcpy(pool_out.data(), d_pool, pool_out.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sel_out.data(), d_sel, sel_out.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(cnt_out.data(), d_cnt, 8, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * 4, cudaMemcpyDeviceToHost), "c");

    // FP64 reference for pool + score + topk + sparse GQA
    std::vector<float> pool_ref(max_b * idx_dim);
    for (int b = 0; b < max_b; ++b) {
        std::vector<double> m(idx_dim, 0.0);
        for (int k = 0; k < idx_block; ++k)
            for (int d = 0; d < idx_dim; ++d) m[d] += kraw_all[(b * idx_block + k) * idx_dim + d];
        double ss = 0.0;
        for (int d = 0; d < idx_dim; ++d) { m[d] /= idx_block; ss += m[d] * m[d]; }
        double inv = 1.0 / std::sqrt(ss / idx_dim + eps);
        for (int d = 0; d < idx_dim; ++d) m[d] = m[d] * inv * wkn[d];
        for (int d = 0; d < n_rot / 2; ++d) {
            double th = (double) (b * idx_block) * std::pow((double) theta_scale, (double) d);
            double c = std::cos(th), s = std::sin(th);
            double x0 = m[d], x1 = m[d + n_rot / 2];
            pool_ref[b * idx_dim + d] = (float) (x0 * c - x1 * s);
            pool_ref[b * idx_dim + d + n_rot / 2] = (float) (x0 * s + x1 * c);
        }
        for (int d = n_rot; d < idx_dim; ++d) pool_ref[b * idx_dim + d] = (float) m[d];
    }
    if (max_diff(pool_out, pool_ref) > 2e-5f) {
        std::fprintf(stderr, "FAIL qsa_pool: diff=%.2e\n", max_diff(pool_out, pool_ref));
        std::exit(1);
    }

    std::vector<float> out_ref(q_attn.size(), 0.f);
    for (int qi = 0; qi < 2; ++qi) {
        const int p = n_kv_total - 2 + qi;
        const int nv = (p + 1) / idx_block;
        const int n_tail = (p + 1) - nv * idx_block;
        std::vector<std::pair<double, int>> bs;
        for (int b = 0; b < nv; ++b) {
            double tot = 0.0;
            for (int h = 0; h < idx_heads; ++h) {
                double d = 0.0;
                for (int i = 0; i < idx_dim; ++i)
                    d += (double) idx_q[(qi * idx_heads + h) * idx_dim + i] * pool_ref[b * idx_dim + i];
                if (d > 0.0) tot += d;
            }
            bs.push_back({tot / std::sqrt((double) idx_dim), b});
        }
        std::stable_sort(bs.begin(), bs.end(), [](auto& a, auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<int> picked;
        for (int i = 0; i < top_blocks; ++i) picked.push_back(bs[i].second);
        std::sort(picked.begin(), picked.end());
        std::vector<int> cells;
        for (int b : picked) for (int c = 0; c < idx_block; ++c) cells.push_back(b * idx_block + c);
        for (int t = 0; t < n_tail; ++t) cells.push_back(nv * idx_block + t);
        if (cnt_out[qi] != (int) cells.size()) {
            std::fprintf(stderr, "FAIL qsa_topk count: got %d want %zu\n", cnt_out[qi], cells.size());
            std::exit(1);
        }
        for (size_t j = 0; j < cells.size(); ++j) {
            if (sel_out[qi * sel_cap + j] != cells[j]) {
                std::fprintf(stderr, "FAIL qsa_topk cell %zu: got %d want %d\n", j, sel_out[qi * sel_cap + j], cells[j]);
                std::exit(1);
            }
        }
        const int G = n_head / n_kv;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            double mx = -1e30;
            std::vector<double> logits(cells.size());
            for (size_t j = 0; j < cells.size(); ++j) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d)
                    dot += (double) q_attn[(qi * n_head + h) * head_dim + d] *
                           k_f32[(cells[j] * n_kv + kvh) * head_dim + d];
                logits[j] = dot * scale;
                mx = std::max(mx, logits[j]);
            }
            double l = 0.0;
            for (double& x : logits) { x = std::exp(x - mx); l += x; }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < cells.size(); ++j)
                    acc += logits[j] * v_f32[(cells[j] * n_kv + kvh) * head_dim + d];
                out_ref[(qi * n_head + h) * head_dim + d] = (float) (acc / l);
            }
        }
    }
    if (max_diff(out_gpu, out_ref) > 5e-5f) {
        std::fprintf(stderr, "FAIL qsa_attend_split: diff=%.2e\n", max_diff(out_gpu, out_ref));
        std::exit(1);
    }
    // Also verify batch kernel (part_buf=nullptr) matches split kernel!
    q4_qsa_attend(d_q, d_kf16, d_vf16, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_out, nullptr, 0,
                  head_dim, n_head, n_kv, 2, scale, 0, nullptr);
    ck(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (max_diff(out_gpu, out_ref) > 5e-5f) {
        std::fprintf(stderr, "FAIL qsa_attend_batch: diff=%.2e\n", max_diff(out_gpu, out_ref));
        std::exit(1);
    }

    cudaFree(d_kraw); cudaFree(d_wkn); cudaFree(d_ring); cudaFree(d_pool); cudaFree(d_iq);
    cudaFree(d_sc); cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_q); cudaFree(d_kf16);
    cudaFree(d_vf16); cudaFree(d_out); cudaFree(d_part);
    std::printf("PASS qsa_kernels (cross-batch pool>16, score, radix top-k, split+batch sparse GQA)\n");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// The prompt read's gather (q4_qsa_gather) against the bytes each selected cell holds, for each row layout the engine
// uses: Q8_0 codes and scales, Q4_0 rows in RAM written as Q8_0 (against dequant_q4_to_q8() on the same rows), and K and V
// alone (FP16, NVFP4).  Every selected cell lands in the row of its own number, from the ring where the ring still holds
// it and from pinned RAM (through its device mapping) where not, once for all the tokens that select it; no other row
// is written.
void test_qsa_gather(std::mt19937& rng) {
    const int N = 4096, R = 512, CAP = 32, MAXT = 4, CALLS = 100, HOT = 20, n = 128;
    const int q4row = n / 32 * 18;
    struct Layout { const char* name; KvRowSize sz; };
    const Layout layouts[] = {{"Q8_0", {{n, n / 32 * 2, n, n / 32 * 2}, 0, 3}},
                              {"Q4_0 RAM rows", {{n, n / 32 * 2, n, n / 32 * 2}, q4row, 3}},
                              {"K8V4 RAM rows", {{n, n / 32 * 2, n, n / 32 * 2}, q4row, 2}},
                              {"K and V alone", {{2 * n, 0, 2 * n, 0}, 0, 3}}};
    std::uniform_int_distribution<int> byte(0, 255);
    for (const Layout& L : layouts) {
        const KvRowSize& sz = L.sz;
        std::vector<uint8_t> exp[4];   // the bytes each cell holds, by plane
        KvRows host, dev, big;
        std::vector<void*> to_free_host, to_free_dev;
        auto dalloc = [&](size_t bytes) { void* p = nullptr; ck(cudaMalloc(&p, std::max<size_t>(bytes, 1)), "m"); to_free_dev.push_back(p); return (uint8_t*) p; };
        auto halloc = [&](size_t bytes, const uint8_t** devp) {
            void* p = nullptr;
            ck(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "host alloc");
            to_free_host.push_back(p);
            void* d = nullptr;
            ck(cudaHostGetDevicePointer(&d, p, 0), "host map");
            *devp = (const uint8_t*) d;
            return (uint8_t*) p;
        };
        if (sz.q4 > 0) {
            for (int h = 0; h < 4; h += 2) {
                if ((sz.q4_mask & (1u << (h >> 1))) != 0u) {
                    uint8_t* q = halloc((size_t) N * sz.q4, &host.p[h]);
                    for (size_t i = 0; i < (size_t) N * sz.q4; ++i) q[i] = (uint8_t) byte(rng);
                    uint8_t* d_q4 = dalloc((size_t) N * sz.q4);
                    uint8_t* d_c = dalloc((size_t) N * sz.rb[h]);
                    uint8_t* d_s = dalloc((size_t) N * sz.rb[h + 1]);
                    ck(cudaMemcpy(d_q4, q, (size_t) N * sz.q4, cudaMemcpyHostToDevice), "c");
                    dequant_q4_to_q8((const block_q4_0*) d_q4, (int8_t*) d_c, (uint16_t*) d_s, n, N, nullptr);
                    ck(cudaDeviceSynchronize(), "dequant");
                    exp[h].resize((size_t) N * sz.rb[h]);
                    exp[h + 1].resize((size_t) N * sz.rb[h + 1]);
                    ck(cudaMemcpy(exp[h].data(), d_c, exp[h].size(), cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(exp[h + 1].data(), d_s, exp[h + 1].size(), cudaMemcpyDeviceToHost), "c");
                } else {
                    for (int p = h; p < h + 2; ++p) {
                        if (sz.rb[p] == 0) continue;
                        exp[p].resize((size_t) N * sz.rb[p]);
                        for (uint8_t& b : exp[p]) b = (uint8_t) byte(rng);
                        uint8_t* hp = halloc(exp[p].size(), &host.p[p]);
                        std::memcpy(hp, exp[p].data(), exp[p].size());
                    }
                }
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                if (sz.rb[i] == 0) continue;
                exp[i].resize((size_t) N * sz.rb[i]);
                for (uint8_t& b : exp[i]) b = (uint8_t) byte(rng);
                uint8_t* h = halloc(exp[i].size(), &host.p[i]);
                std::memcpy(h, exp[i].data(), exp[i].size());
            }
        }
        for (int i = 0; i < 4; ++i)
            if (sz.rb[i] != 0) dev.p[i] = dalloc((size_t) R * sz.rb[i]);
        int32_t* d_ids = (int32_t*) dalloc((size_t) MAXT * CAP * 4);
        int32_t* d_cnt = (int32_t*) dalloc(MAXT * 4);
        uint32_t* d_stamp = (uint32_t*) dalloc((size_t) N * 4);
        ck(cudaMemset(d_stamp, 0, (size_t) N * 4), "z");
        std::vector<int> hot(HOT);
        for (int& c : hot) c = (int) (rng() % 1500);
        long long ring_lo = 2000, checked = 0, from_ring = 0, from_ram = 0;
        uint32_t epoch = 0;
        for (int call = 0; call < CALLS; ++call) {
            ring_lo = std::min<long long>(ring_lo + (long long) (rng() % 4), N - R);
            for (int i = 0; i < 4; ++i) {   // the ring: cell c at row c % R for the cells from ring_lo on
                if (sz.rb[i] == 0) continue;
                const long long first = ring_lo % R, n1 = R - first;
                ck(cudaMemcpy((uint8_t*) dev.p[i] + first * sz.rb[i], exp[i].data() + ring_lo * sz.rb[i],
                              (size_t) n1 * sz.rb[i], cudaMemcpyHostToDevice), "ring");
                if (first > 0)
                    ck(cudaMemcpy((uint8_t*) dev.p[i], exp[i].data() + (ring_lo + n1) * sz.rb[i], (size_t) first * sz.rb[i],
                                  cudaMemcpyHostToDevice), "ring");
                big.p[i] = big.p[i] ? big.p[i] : dalloc((size_t) N * sz.rb[i]);
                ck(cudaMemset((void*) big.p[i], 0xa5, (size_t) N * sz.rb[i]), "z");
            }
            const int g = 1 + (int) (rng() % MAXT);
            std::vector<int32_t> ids((size_t) MAXT * CAP, 0), cnt(MAXT, 0);
            std::vector<char> picked((size_t) N, 0);
            for (int t = 0; t < g; ++t) {   // overlapping tokens: some of each from a shared set, some from the ring
                std::vector<int32_t> sel;
                const int want = 1 + (int) (rng() % CAP);
                while ((int) sel.size() < want) {
                    const int r = (int) (rng() % 100);
                    const int c = r < 50 ? hot[rng() % HOT] : r < 80 ? (int) (rng() % ring_lo) : (int) (ring_lo + rng() % R);
                    if (std::find(sel.begin(), sel.end(), c) == sel.end()) sel.push_back(c);
                }
                cnt[(size_t) t] = want;
                for (int j = 0; j < want; ++j) picked[(size_t) (ids[(size_t) t * CAP + j] = sel[(size_t) j])] = 1;
            }
            ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_qsa_gather(d_ids, CAP, d_cnt, g, d_stamp, ++epoch, ring_lo, R, dev, host, big, sz, nullptr);
            ck(cudaDeviceSynchronize(), "q4_qsa_gather");
            std::vector<uint8_t> got[4];
            for (int i = 0; i < 4; ++i) {
                if (sz.rb[i] == 0) continue;
                got[i].resize((size_t) N * sz.rb[i]);
                ck(cudaMemcpy(got[i].data(), big.p[i], got[i].size(), cudaMemcpyDeviceToHost), "fetch");
            }
            for (int c = 0; c < N; ++c)
                for (int i = 0; i < 4; ++i) {
                    if (sz.rb[i] == 0) continue;
                    const uint8_t* gp = got[i].data() + (size_t) c * sz.rb[i];
                    if (picked[(size_t) c]) {
                        if (std::memcmp(gp, exp[i].data() + (size_t) c * sz.rb[i], sz.rb[i]) != 0) {
                            std::fprintf(stderr, "FAIL qsa_gather (%s): row %d plane %d is not that cell's bytes\n", L.name, c, i);
                            std::exit(1);
                        }
                    } else {
                        for (int b = 0; b < sz.rb[i]; ++b)
                            if (gp[b] != 0xa5) {
                                std::fprintf(stderr, "FAIL qsa_gather (%s): row %d was written but not selected\n", L.name, c);
                                std::exit(1);
                            }
                    }
                }
            for (int c = 0; c < N; ++c)
                if (picked[(size_t) c]) ++checked, (c >= ring_lo ? from_ring : from_ram)++;
        }
        if (from_ring == 0 || from_ram == 0) {
            std::fprintf(stderr, "FAIL qsa_gather (%s): a source was not exercised (ring %lld, RAM %lld)\n", L.name, from_ring, from_ram);
            std::exit(1);
        }
        std::printf("PASS qsa_gather (%s: %lld cells the bytes they hold: %lld from the ring, %lld from pinned RAM)\n", L.name,
                    checked, from_ring, from_ram);
        for (void* p : to_free_dev) ck(cudaFree(p), "free");
        for (void* p : to_free_host) ck(cudaFreeHost(p), "free host");
    }
}
#endif

// The tiled prompt scoring kernel against the warp-per-block one, bit for bit: idx_dim 128, 1 to 4 heads, 16 to 300
// rows, block counts that are not a multiple of the tile, rows whose visible blocks end inside a tile (-INFINITY).
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// The streamed-QSA gathers (q4_qsa_gather_slots, q4_qsa_gather) against the bytes each selected cell holds, for each
// row layout the engine uses: Q8_0 codes and scales, Q4_0 rows in RAM written as Q8_0 (against dequant_q4_to_q8() on the
// same rows), and K and V alone (FP16, NVFP4).  The cache of older cells has 8 rows for a hot set of 20 cells, so slots
// are taken over again and again, and some calls read more new cells than it holds (the per-call cap); after each call
// every gathered row, and every row the cache says it holds, must be that cell's bytes.
void test_qsa_gather_cache(std::mt19937& rng) {
    const int N = 4096, R = 512, CAP = 32, MAXT = 4, CR = 8, CALLS = 300, HOT = 20, n = 128;
    const int q4row = n / 32 * 18;
    struct Layout { const char* name; KvRowSize sz; };
    const Layout layouts[] = {{"Q8_0", {{n, n / 32 * 2, n, n / 32 * 2}, 0, 3}},
                              {"Q4_0 RAM rows", {{n, n / 32 * 2, n, n / 32 * 2}, q4row, 3}},
                              {"K8V4 RAM rows", {{n, n / 32 * 2, n, n / 32 * 2}, q4row, 2}},
                              {"K and V alone", {{2 * n, 0, 2 * n, 0}, 0, 3}}};
    std::uniform_int_distribution<int> byte(0, 255);
    for (const Layout& L : layouts) {
        const KvRowSize& sz = L.sz;
        // the bytes each cell holds, by plane (exp), and pinned RAM as the gather reads it (host)
        std::vector<uint8_t> exp[4];
        KvRows host, dev, dst, cbuf;
        std::vector<void*> to_free_host, to_free_dev;
        auto dalloc = [&](size_t bytes) { void* p = nullptr; ck(cudaMalloc(&p, std::max<size_t>(bytes, 1)), "m"); to_free_dev.push_back(p); return (uint8_t*) p; };
        auto halloc = [&](size_t bytes, const uint8_t** devp) {
            void* p = nullptr;
            ck(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "host alloc");
            to_free_host.push_back(p);
            void* d = nullptr;
            ck(cudaHostGetDevicePointer(&d, p, 0), "host map");
            *devp = (const uint8_t*) d;
            return (uint8_t*) p;
        };
        if (sz.q4 > 0) {
            for (int h = 0; h < 4; h += 2) {
                if ((sz.q4_mask & (1u << (h >> 1))) != 0u) {
                    uint8_t* q = halloc((size_t) N * sz.q4, &host.p[h]);
                    for (size_t i = 0; i < (size_t) N * sz.q4; ++i) q[i] = (uint8_t) byte(rng);
                    // the Q8_0 rows dequant_q4_to_q8() makes of them: what the ring holds and the gather must write
                    uint8_t* d_q4 = dalloc((size_t) N * sz.q4);
                    uint8_t* d_c = dalloc((size_t) N * sz.rb[h]);
                    uint8_t* d_s = dalloc((size_t) N * sz.rb[h + 1]);
                    ck(cudaMemcpy(d_q4, q, (size_t) N * sz.q4, cudaMemcpyHostToDevice), "c");
                    dequant_q4_to_q8((const block_q4_0*) d_q4, (int8_t*) d_c, (uint16_t*) d_s, n, N, nullptr);
                    ck(cudaDeviceSynchronize(), "dequant");
                    exp[h].resize((size_t) N * sz.rb[h]);
                    exp[h + 1].resize((size_t) N * sz.rb[h + 1]);
                    ck(cudaMemcpy(exp[h].data(), d_c, exp[h].size(), cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(exp[h + 1].data(), d_s, exp[h + 1].size(), cudaMemcpyDeviceToHost), "c");
                } else {
                    for (int p = h; p < h + 2; ++p) {
                        if (sz.rb[p] == 0) continue;
                        exp[p].resize((size_t) N * sz.rb[p]);
                        for (uint8_t& b : exp[p]) b = (uint8_t) byte(rng);
                        uint8_t* hp = halloc(exp[p].size(), &host.p[p]);
                        std::memcpy(hp, exp[p].data(), exp[p].size());
                    }
                }
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                if (sz.rb[i] == 0) continue;
                exp[i].resize((size_t) N * sz.rb[i]);
                for (uint8_t& b : exp[i]) b = (uint8_t) byte(rng);
                uint8_t* h = halloc(exp[i].size(), &host.p[i]);
                std::memcpy(h, exp[i].data(), exp[i].size());
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (sz.rb[i] == 0) continue;
            dev.p[i] = dalloc((size_t) R * sz.rb[i]);
            dst.p[i] = dalloc((size_t) MAXT * CAP * sz.rb[i]);
            cbuf.p[i] = dalloc((size_t) CR * sz.rb[i]);
        }
        int32_t* d_ids = (int32_t*) dalloc((size_t) MAXT * CAP * 4);
        int32_t* d_cnt = (int32_t*) dalloc(MAXT * 4);
        int32_t* d_slots = (int32_t*) dalloc((size_t) MAXT * CAP * 4);
        int32_t* d_cell_slot = (int32_t*) dalloc((size_t) N * 4);
        int32_t* d_slot_cell = (int32_t*) dalloc(CR * 4);
        uint32_t* d_ctr = (uint32_t*) dalloc(2 * 4);
        uint32_t* d_stamp = (uint32_t*) dalloc((size_t) N * 4);
        ck(cudaMemset(d_cell_slot, 0xff, (size_t) N * 4), "z");
        ck(cudaMemset(d_slot_cell, 0xff, CR * 4), "z");
        ck(cudaMemset(d_ctr, 0, 2 * 4), "z");
        ck(cudaMemset(d_stamp, 0, (size_t) N * 4), "z");
        QsaMissCache mc;
        mc.buf = cbuf;
        mc.cell_slot = d_cell_slot;
        mc.slot_cell = d_slot_cell;
        mc.clock = d_ctr;
        mc.added = d_ctr + 1;
        mc.rows = CR;
        std::vector<int> hot(HOT);
        for (int& c : hot) c = (int) (rng() % 1500);
        // `rows` rows of each plane of `d` on the host, and a check that row `got_row` of them is cell c's bytes
        auto fetch = [&](const KvRows& d, long long rows, std::vector<uint8_t> (&out)[4]) {
            for (int i = 0; i < 4; ++i) {
                out[i].resize(sz.rb[i] > 0 ? (size_t) rows * sz.rb[i] : 0);
                if (sz.rb[i] > 0) ck(cudaMemcpy(out[i].data(), d.p[i], out[i].size(), cudaMemcpyDeviceToHost), "fetch");
            }
        };
        auto row_ok = [&](const std::vector<uint8_t> (&got)[4], long long got_row, int c, const char* what) {
            for (int i = 0; i < 4; ++i) {
                if (sz.rb[i] == 0) continue;
                if (std::memcmp(got[i].data() + got_row * sz.rb[i], exp[i].data() + (size_t) c * sz.rb[i], sz.rb[i]) != 0) {
                    std::fprintf(stderr, "FAIL qsa_gather_cache (%s): %s row %lld plane %d is not cell %d's\n", L.name,
                                 what, got_row, i, c);
                    std::exit(1);
                }
            }
        };
        long long ring_lo = 2000;
        uint32_t epoch = 0;
        long long checked = 0, hits = 0, evicted = 0;
        int capped = 0;
        std::vector<int32_t> slot_cell(CR, -1), prev(CR, -1), cell_slot(N);
        for (int call = 0; call < CALLS; ++call) {
            ring_lo = std::min<long long>(ring_lo + (long long) (rng() % 4), N - R);
            for (int i = 0; i < 4; ++i) {   // the ring: cell c at row c % R for the cells from ring_lo on
                if (sz.rb[i] == 0) continue;
                const long long first = ring_lo % R, n1 = R - first;   // [ring_lo, +n1) at the end, the rest from row 0
                ck(cudaMemcpy((uint8_t*) dev.p[i] + first * sz.rb[i], exp[i].data() + ring_lo * sz.rb[i],
                              (size_t) n1 * sz.rb[i], cudaMemcpyHostToDevice), "ring");
                if (first > 0)
                    ck(cudaMemcpy((uint8_t*) dev.p[i], exp[i].data() + (ring_lo + n1) * sz.rb[i], (size_t) first * sz.rb[i],
                                  cudaMemcpyHostToDevice), "ring");
            }
            const bool burst = call % 50 == 49;   // more new cells than the cache holds in one call
            const int g = burst ? MAXT : 1 + (int) (rng() % MAXT);
            std::vector<int32_t> ids((size_t) MAXT * CAP, 0), cnt(MAXT, 0);
            for (int t = 0; t < g; ++t) {
                std::vector<int32_t> sel;
                const int want = burst ? CAP : 1 + (int) (rng() % CAP);
                while ((int) sel.size() < want) {
                    const int r = (int) (rng() % 100);
                    int c = burst ? (int) (rng() % ring_lo)
                          : r < 60 ? hot[rng() % HOT]
                          : r < 85 ? (int) (rng() % ring_lo) : (int) (ring_lo + rng() % R);
                    if (std::find(sel.begin(), sel.end(), c) == sel.end()) sel.push_back(c);
                }
                cnt[(size_t) t] = want;
                std::copy(sel.begin(), sel.end(), ids.begin() + (size_t) t * CAP);
                for (int c : sel)
                    if (c < ring_lo && std::find(slot_cell.begin(), slot_cell.end(), c) != slot_cell.end()) ++hits;
            }
            ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemset(d_slots, 0xff, (size_t) MAXT * CAP * 4), "z");
            q4_qsa_gather_slots(d_ids, CAP, d_cnt, g, ring_lo, R, dev, host, dst, d_slots, sz, nullptr, &mc, d_stamp,
                                ++epoch);
            ck(cudaDeviceSynchronize(), "q4_qsa_gather_slots");
            std::vector<int32_t> slots((size_t) MAXT * CAP);
            ck(cudaMemcpy(slots.data(), d_slots, slots.size() * 4, cudaMemcpyDeviceToHost), "c");
            std::vector<uint8_t> got_dst[4], got_cache[4];
            fetch(dst, (long long) MAXT * CAP, got_dst);
            fetch(cbuf, CR, got_cache);
            for (int t = 0; t < g; ++t)
                for (int j = 0; j < cnt[(size_t) t]; ++j, ++checked) {
                    const long long k = (long long) t * CAP + j;
                    if (slots[(size_t) k] != (int32_t) k) {
                        std::fprintf(stderr, "FAIL qsa_gather_cache (%s): slot id %lld is %d\n", L.name, k, slots[(size_t) k]);
                        std::exit(1);
                    }
                    row_ok(got_dst, k, ids[(size_t) k], "gathered");
                }
            prev = slot_cell;
            ck(cudaMemcpy(slot_cell.data(), d_slot_cell, CR * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(cell_slot.data(), d_cell_slot, (size_t) N * 4, cudaMemcpyDeviceToHost), "c");
            int added = 0;
            for (int s = 0; s < CR; ++s) {
                const int c = slot_cell[(size_t) s];
                if (c != prev[(size_t) s]) {
                    ++added;
                    evicted += prev[(size_t) s] >= 0;
                }
                if (c < 0) continue;
                if (c >= ring_lo || cell_slot[(size_t) c] != s) {
                    std::fprintf(stderr, "FAIL qsa_gather_cache (%s): slot %d holds cell %d (ring from %lld, its slot %d)\n",
                                 L.name, s, c, ring_lo, cell_slot[(size_t) c]);
                    std::exit(1);
                }
                for (int s2 = 0; s2 < s; ++s2)
                    if (slot_cell[(size_t) s2] == c) {
                        std::fprintf(stderr, "FAIL qsa_gather_cache (%s): cell %d in slots %d and %d\n", L.name, c, s2, s);
                        std::exit(1);
                    }
                row_ok(got_cache, s, c, "cached");
            }
            capped += burst && added == CR;
        }
        if (hits == 0 || evicted == 0 || capped == 0) {
            std::fprintf(stderr, "FAIL qsa_gather_cache (%s): the cache was not exercised (hits %lld, slots taken over %lld, "
                                 "full calls %d)\n", L.name, hits, evicted, capped);
            std::exit(1);
        }
        // the prompt gather: each selected cell into row `cell` of arrays a row a cell, once; other rows untouched
        {
            KvRows big;
            for (int i = 0; i < 4; ++i)
                if (sz.rb[i] > 0) {
                    big.p[i] = dalloc((size_t) N * sz.rb[i]);
                    ck(cudaMemset((void*) big.p[i], 0xa5, (size_t) N * sz.rb[i]), "z");
                }
            std::vector<int32_t> ids((size_t) MAXT * CAP), cnt(MAXT, CAP);
            std::vector<char> picked(N, 0);
            for (int t = 0; t < MAXT; ++t) {   // overlapping tokens: half of each from a shared set
                std::vector<int32_t> sel;
                while ((int) sel.size() < CAP) {
                    const int c = rng() % 2 ? hot[rng() % HOT] : (int) (rng() % (ring_lo + R));
                    if (std::find(sel.begin(), sel.end(), c) == sel.end()) sel.push_back(c);
                }
                for (int j = 0; j < CAP; ++j) picked[(size_t) (ids[(size_t) t * CAP + j] = sel[(size_t) j])] = 1;
            }
            ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_qsa_gather(d_ids, CAP, d_cnt, MAXT, d_stamp, ++epoch, ring_lo, R, dev, host, big, sz, nullptr);
            ck(cudaDeviceSynchronize(), "q4_qsa_gather");
            std::vector<uint8_t> got_big[4];
            fetch(big, N, got_big);
            for (int c = 0; c < N; ++c) {
                if (picked[(size_t) c]) {
                    row_ok(got_big, c, c, "prompt-gathered");
                    ++checked;
                    continue;
                }
                for (int i = 0; i < 4; ++i) {
                    if (sz.rb[i] == 0) continue;
                    for (size_t b = 0; b < (size_t) sz.rb[i]; ++b)
                        if (got_big[i][(size_t) c * sz.rb[i] + b] != 0xa5) {
                            std::fprintf(stderr, "FAIL qsa_gather_cache (%s): prompt gather wrote row %d, not selected\n",
                                         L.name, c);
                            std::exit(1);
                        }
                }
            }
        }
        std::printf("PASS qsa_gather_cache (%s: %lld rows the cells' bytes; %lld cache hits, %lld slots taken over, %d calls "
                    "filling the cache)\n", L.name, checked, hits, evicted, capped);
        for (void* p : to_free_dev) ck(cudaFree(p), "free");
        for (void* p : to_free_host) ck(cudaFreeHost(p), "free host");
    }
}
#endif

void test_qsa_score_bits(std::mt19937& rng) {
    const int idx_dim = 128, idx_block = 4;
    int checked = 0, differ = 0;
    struct Case { int heads, rows, max_b; long long pos; };
    const Case cases[] = {{4, 16, 64, 252}, {4, 40, 1037, 4000}, {4, 300, 777, 2900}, {1, 33, 130, 400}, {3, 97, 2051, 8100}};
    for (const Case& cs_ : cases) {
        const int stride = cs_.max_b + 3;
        auto q = rand_vec((size_t) cs_.rows * cs_.heads * idx_dim, rng, 1.0f);
        auto pool = rand_vec((size_t) cs_.max_b * idx_dim, rng, 1.0f);
        float *d_q, *d_pool, *d_sc;
        ck(cudaMalloc(&d_q, q.size() * 4), "m");
        ck(cudaMalloc(&d_pool, pool.size() * 4), "m");
        ck(cudaMalloc(&d_sc, (size_t) cs_.rows * stride * 4), "m");
        ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pool, pool.data(), pool.size() * 4, cudaMemcpyHostToDevice), "c");
        std::vector<float> a((size_t) cs_.rows * stride), b(a.size());
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        q4_qsa_hip_wmma_override(0);
#endif
        for (const bool tiled : {true, false}) {
            q4_qsa_score_tiled(tiled);
            ck(cudaMemset(d_sc, 0x7f, a.size() * 4), "z");
            q4_qsa_score(d_q, d_pool, d_sc, stride, cs_.max_b, cs_.heads, idx_dim, idx_block, cs_.pos, cs_.rows,
                         nullptr, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_score");
            ck(cudaMemcpy((tiled ? a : b).data(), d_sc, a.size() * 4, cudaMemcpyDeviceToHost), "c");
        }
        q4_qsa_score_tiled(true);
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        q4_qsa_hip_wmma_override(-1);
#endif
        for (int t = 0; t < cs_.rows; ++t)
            for (int k = 0; k < cs_.max_b; ++k, ++checked)
            {
                const bool d = std::memcmp(&a[(size_t) t * stride + k], &b[(size_t) t * stride + k], 4) != 0;
                if (d && differ < 6) std::fprintf(stderr, "  case h%d r%d: t %d b %d tiled %.9g old %.9g\n", cs_.heads, cs_.rows, t, k, a[(size_t) t * stride + k], b[(size_t) t * stride + k]);
                differ += d;
            }
        cudaFree(d_q); cudaFree(d_pool); cudaFree(d_sc);
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_score_bits: %d of %d scores differ from the warp-per-block kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_score_bits (tiled prompt scoring: %d scores, the warp-per-block kernel's bits)\n", checked);
}

// The coalesced top-k against the per-thread-range one, bit for bit: counts and selected cells, with scores of few
// distinct values (ties at the threshold), -INFINITY, NaN, rows that see fewer blocks than the selection keeps.
void test_qsa_topk_bits(std::mt19937& rng) {
    const int idx_block = 4, top_blocks = 512, rows = 48;
    int checked = 0, differ = 0;
    for (const int max_b : {600, 2051, 9001}) {
        const int sel_cap = top_blocks * idx_block + idx_block;
        const long long pos = (long long) max_b * idx_block - rows - 3;
        std::vector<float> sc((size_t) rows * max_b);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < max_b; ++b) {
                float v;
                const int mode = r % 4;
                if (mode == 0) v = std::normal_distribution<float>(0.f, 1.f)(rng);
                else if (mode == 1) v = (float) (rng() % 7) * 0.25f;
                else if (mode == 2) v = (float) (rng() % 3);
                else v = (rng() % 50 == 0) ? -INFINITY : (rng() % 97 == 0 ? NAN : (float) (rng() % 40));
                sc[(size_t) r * max_b + b] = v;
            }
        float* d_sc;
        int32_t *d_sel, *d_cnt;
        ck(cudaMalloc(&d_sc, sc.size() * 4), "m");
        ck(cudaMalloc(&d_sel, (size_t) rows * sel_cap * 4), "m");
        ck(cudaMalloc(&d_cnt, rows * 4), "m");
        ck(cudaMemcpy(d_sc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "c");
        std::vector<int32_t> sa((size_t) rows * sel_cap), sb(sa.size()), ca(rows), cb(rows);
        for (const bool coal : {true, false}) {
            q4_qsa_score_tiled(coal);
            ck(cudaMemset(d_sel, 0xff, sa.size() * 4), "z");
            q4_qsa_topk(d_sc, max_b, d_sel, sel_cap, d_cnt, top_blocks, idx_block, pos, rows, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_topk");
            ck(cudaMemcpy((coal ? sa : sb).data(), d_sel, sa.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy((coal ? ca : cb).data(), d_cnt, rows * 4, cudaMemcpyDeviceToHost), "c");
        }
        q4_qsa_score_tiled(true);
        for (int r = 0; r < rows; ++r) {
            ++checked;
            bool d = ca[r] != cb[r];
            for (int j = 0; !d && j < ca[r] && j < sel_cap; ++j) d = sa[(size_t) r * sel_cap + j] != sb[(size_t) r * sel_cap + j];
            if (d && differ < 4) std::fprintf(stderr, "  topk max_b %d row %d differs (count %d / %d)\n", max_b, r, ca[r], cb[r]);
            differ += d;
        }
        cudaFree(d_sc); cudaFree(d_sel); cudaFree(d_cnt);
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_topk_bits: %d of %d rows differ from the per-thread-range kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_topk_bits (coalesced top-k: %d rows, the per-thread-range kernel's selection)\n", checked);
}

// The eight-heads-a-KV-head batch instance (q4_qsa_attend_batch_kernel<.., 8, true>) against the general one it stands
// in for (q4_qsa_attend_g8(false)), bit for bit: FP16 and Q8_0 caches, head dims 128 and 256, 40 rows (the batch path),
// selections of 1, 63, 64, 65, 2,051 cells and random counts, cells repeated and out of order.
void test_qsa_g8_bits(std::mt19937& rng) {
    const int n_head = 16, n_kv = 2, rows = 40, n_cells = 3000, sel_cap = 2051;
    int checked = 0, differ = 0;
    for (const int dim : {128, 256}) {
        for (const bool q8 : {false, true}) {
            const size_t row_vals = (size_t) n_kv * dim;
            auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
            std::vector<uint16_t> kf16(n_cells * row_vals), vf16(n_cells * row_vals);
            for (size_t i = 0; i < kf16.size(); ++i) {
                const __half k = __float2half(std::normal_distribution<float>(0.f, 0.5f)(rng));
                const __half v = __float2half(std::normal_distribution<float>(0.f, 0.5f)(rng));
                std::memcpy(&kf16[i], &k, 2); std::memcpy(&vf16[i], &v, 2);
            }
            std::vector<int8_t> kc(n_cells * row_vals), vc(n_cells * row_vals);
            std::vector<uint16_t> ks(n_cells * row_vals / 32), vs(n_cells * row_vals / 32);
            for (auto& c : kc) c = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& c : vc) c = (int8_t) ((int) (rng() % 255) - 127);
            for (auto* sc : {&ks, &vs})
                for (auto& x : *sc) { const __half h = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f); std::memcpy(&x, &h, 2); }
            std::vector<int32_t> sel((size_t) rows * sel_cap), cnt(rows);
            const int fixed[] = {1, 63, 64, 65, sel_cap};
            for (int r = 0; r < rows; ++r) {
                cnt[r] = r < 5 ? fixed[r] : 1 + (int) (rng() % sel_cap);
                for (int j = 0; j < sel_cap; ++j) sel[(size_t) r * sel_cap + j] = (int) (rng() % n_cells);
            }
            float *d_q, *d_out;
            uint16_t *d_kf, *d_vf, *d_ks, *d_vs;
            int8_t *d_kc, *d_vc;
            int32_t *d_sel, *d_cnt;
            ck(cudaMalloc(&d_q, q.size() * 4), "m");
            ck(cudaMalloc(&d_out, q.size() * 4), "m");
            ck(cudaMalloc(&d_kf, kf16.size() * 2), "m");
            ck(cudaMalloc(&d_vf, vf16.size() * 2), "m");
            ck(cudaMalloc(&d_kc, kc.size()), "m");
            ck(cudaMalloc(&d_vc, vc.size()), "m");
            ck(cudaMalloc(&d_ks, ks.size() * 2), "m");
            ck(cudaMalloc(&d_vs, vs.size() * 2), "m");
            ck(cudaMalloc(&d_sel, sel.size() * 4), "m");
            ck(cudaMalloc(&d_cnt, cnt.size() * 4), "m");
            ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_kf, kf16.data(), kf16.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vf, vf16.data(), vf16.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_kc, kc.data(), kc.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vc, vc.data(), vc.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            Kvq8 kq, vq;
            if (q8) { kq.codes = d_kc; kq.scales = d_ks; vq.codes = d_vc; vq.scales = d_vs; }
            const float scale = 1.0f / std::sqrt((float) dim);
            std::vector<float> out8(q.size()), outg(q.size());
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(0);
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
            q4_qsa_hip_wmma_override(0);
#endif
            for (const bool g8 : {true, false}) {
                q4_qsa_attend_g8(g8);
                ck(cudaMemset(d_out, 0xff, q.size() * 4), "z");
                q4_qsa_attend(d_q, q8 ? nullptr : d_kf, q8 ? nullptr : d_vf, kq, vq, d_sel, sel_cap, d_cnt, d_out,
                              nullptr, 0, dim, n_head, n_kv, rows, scale, 0, nullptr);
                ck(cudaDeviceSynchronize(), "qsa_g8");
                ck(cudaMemcpy((g8 ? out8 : outg).data(), d_out, q.size() * 4, cudaMemcpyDeviceToHost), "c");
            }
            q4_qsa_attend_g8(true);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(-1);
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
            q4_qsa_hip_wmma_override(-1);
#endif
            for (size_t i = 0; i < q.size(); ++i, ++checked) differ += std::memcmp(&out8[i], &outg[i], 4) != 0;
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_kf); cudaFree(d_vf); cudaFree(d_kc); cudaFree(d_vc);
            cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_sel); cudaFree(d_cnt);
        }
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_g8_bits: %d of %d outputs differ from the general kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_g8_bits (eight heads a KV head: %d outputs, the general kernel's bits)\n", checked);
}

// --kv-block-cache (qwen4_hostkv.cu): QSA decode through the VRAM block cache gives the bits of a full VRAM cache, for each KV
// layout: 0 = Q8_0 (four planes: K codes, V codes, K scales, V scales), 1 = FP16 (K, V), 2 = NVFP4 (K, V), 3 = Q4_0 (the ring is
// Q8_0 as in layout 0, the pinned rows Q4_0 and converted by the fill).
void test_hk_translate_bits_fmt(std::mt19937& rng, int fmt, int rows) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2056, steps = 16;
    const int n_cells = 20001, ring = 4096;   // an odd end: the newest block is partial
    const size_t kvw = (size_t) n_kv * dim;
    std::vector<size_t> rb;   // row bytes of each plane
    if (fmt == 0 || fmt == 3 || fmt == 4) rb = {kvw, kvw, (size_t) n_kv * (dim / 32) * 2, (size_t) n_kv * (dim / 32) * 2};
    else if (fmt == 1) rb = {kvw * 2, kvw * 2};
    else rb = {kv_nvfp4_bytes_per_row(n_kv, dim), kv_nvfp4_bytes_per_row(n_kv, dim)};
    const int np = (int) rb.size();
    const char* fmt_name = fmt == 0 ? "q8_0" : fmt == 1 ? "fp16" : fmt == 2 ? "nvfp4" : fmt == 3 ? "q4_0" : "k8v4";
    const size_t q4row = (size_t) n_kv * (dim / 32) * sizeof(block_q4_0);
    // the whole cache, as the pinned mirror (and, for the reference, on the card)
    std::vector<uint8_t*> host(np), ref(np);
    for (int p = 0; p < np; ++p) {
        if (fmt == 3) {
            if (p < 2) ck(cudaHostAlloc(&host[p], (size_t) n_cells * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "hk host");
            else host[p] = host[p - 2];
        } else if (fmt == 4) {
            if (p == 0 || p == 2)
                ck(cudaHostAlloc(&host[p], (size_t) n_cells * rb[p], cudaHostAllocPortable | cudaHostAllocMapped), "hk host");
            else if (p == 1)
                ck(cudaHostAlloc(&host[p], (size_t) n_cells * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "hk host");
            else
                host[p] = host[1];
        } else {
            ck(cudaHostAlloc(&host[p], (size_t) n_cells * rb[p], cudaHostAllocPortable | cudaHostAllocMapped), "hk host");
        }
        ck(cudaMalloc(&ref[p], (size_t) n_cells * rb[p]), "hk ref");
    }
    if (fmt == 3) {   // Q4_0 rows: random scales and nibbles; the reference's Q8_0 rows are what dequant_q4_to_q8 makes of them
        for (int p = 0; p < 2; ++p) {
            for (size_t i = 0; i < (size_t) n_cells * q4row / sizeof(block_q4_0); ++i) {
                block_q4_0 b;
                const __half d = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
                std::memcpy(&b.d, &d, 2);
                for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (rng() & 0xff);
                std::memcpy(host[p] + i * sizeof(block_q4_0), &b, sizeof(block_q4_0));
            }
            block_q4_0* d_q4;
            ck(cudaMalloc(&d_q4, (size_t) n_cells * q4row), "hk q4");
            ck(cudaMemcpy(d_q4, host[p], (size_t) n_cells * q4row, cudaMemcpyHostToDevice), "c");
            dequant_q4_to_q8(d_q4, (int8_t*) ref[p], (uint16_t*) ref[p + 2], (int) kvw, n_cells, nullptr);
            ck(cudaDeviceSynchronize(), "dq");
            cudaFree(d_q4);
        }
    } else if (fmt == 4) {   // K8V4: K Q8_0 (planes 0, 2) + V Q4_0 in pinned host (plane 1 -> unpacked into ref[1], ref[3])
        for (size_t i = 0; i < (size_t) n_cells * rb[0]; ++i) host[0][i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        for (size_t i = 0; i < (size_t) n_cells * rb[2] / 2; ++i) {
            const __half a = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
            std::memcpy(host[2] + 2 * i, &a, 2);
        }
        ck(cudaMemcpy(ref[0], host[0], (size_t) n_cells * rb[0], cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(ref[2], host[2], (size_t) n_cells * rb[2], cudaMemcpyHostToDevice), "c");
        for (size_t i = 0; i < (size_t) n_cells * q4row / sizeof(block_q4_0); ++i) {
            block_q4_0 b;
            const __half d = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
            std::memcpy(&b.d, &d, 2);
            for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (rng() & 0xff);
            std::memcpy(host[1] + i * sizeof(block_q4_0), &b, sizeof(block_q4_0));
        }
        block_q4_0* d_q4;
        ck(cudaMalloc(&d_q4, (size_t) n_cells * q4row), "hk k8v4 v_q4");
        ck(cudaMemcpy(d_q4, host[1], (size_t) n_cells * q4row, cudaMemcpyHostToDevice), "c");
        dequant_q4_to_q8(d_q4, (int8_t*) ref[1], (uint16_t*) ref[3], (int) kvw, n_cells, nullptr);
        ck(cudaDeviceSynchronize(), "dq");
        cudaFree(d_q4);
    } else if (fmt == 0) {
        for (int p = 0; p < 2; ++p)
            for (size_t i = 0; i < (size_t) n_cells * rb[p]; ++i) host[p][i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        for (int p = 2; p < 4; ++p)
            for (size_t i = 0; i < (size_t) n_cells * rb[p] / 2; ++i) {
                const __half a = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
                std::memcpy(host[p] + 2 * i, &a, 2);
            }
    } else {   // valid rows from random floats: finite halves, and NVFP4 as the engine's quantizer writes them
        const size_t n = (size_t) n_cells * kvw;
        for (int p = 0; p < 2; ++p) {
            auto x = rand_vec(n, rng, 0.5f);
            if (fmt == 1) {
                for (size_t i = 0; i < n; ++i) {
                    const __half h = __float2half(x[i]);
                    std::memcpy(host[p] + 2 * i, &h, 2);
                }
            } else {
                const size_t hb = kv_nvfp4_bytes_per_head(dim);
                for (int c = 0; c < n_cells; ++c)
                    for (int h = 0; h < n_kv; ++h)
                        kv_nvfp4_quantize_head_host(x.data() + (size_t) c * kvw + (size_t) h * dim, dim,
                                                    host[p] + (size_t) c * rb[p] + (size_t) h * hb);
            }
        }
    }
    if (fmt != 3 && fmt != 4)
        for (int p = 0; p < np; ++p) ck(cudaMemcpy(ref[p], host[p], (size_t) n_cells * rb[p], cudaMemcpyHostToDevice), "c");
    // the engine's decode attends with a scratch (split-K): so does this test
    const size_t part_floats = (size_t) 8 << 20;
    float* d_part;
    ck(cudaMalloc(&d_part, part_floats * 4), "hk part");
    // attend over a set of planes (the cache's or the reference's)
    auto attend = [&](const float* q, const std::vector<uint8_t*>& pl, const int32_t* ids, const int32_t* cnt, float* out, float scale,
                      void* stream) {
        if (fmt == 0 || fmt == 3 || fmt == 4)
            q4_qsa_attend(q, nullptr, nullptr, Kvq8{(int8_t*) pl[0], (uint16_t*) pl[2]}, Kvq8{(int8_t*) pl[1], (uint16_t*) pl[3]}, ids,
                          sel_cap, cnt, out, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, stream);
        else if (fmt == 1)
            q4_qsa_attend(q, (uint16_t*) pl[0], (uint16_t*) pl[1], Kvq8{}, Kvq8{}, ids, sel_cap, cnt, out, d_part, part_floats, dim, n_head,
                          n_kv, rows, scale, 0, stream);
        else
            q4_qsa_attend_nvfp4(q, pl[0], pl[1], ids, sel_cap, cnt, out, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, stream);
    };
    int checked = 0, differ = 0, misses = 0, bypassed = 0;
    for (const auto cfg : {std::pair<int, int>{4096, 512}, std::pair<int, int>{1024, 2048}}) {
        const int slots = cfg.first, bypass = cfg.second;
        const size_t vrows = (size_t) ring + 4 * (size_t) (slots + bypass);
        std::vector<uint8_t*> cache(np);
        uint64_t* ent;
        for (int p = 0; p < np; ++p) ck(cudaMalloc(&cache[p], vrows * rb[p]), "hk cache");
        ck(cudaMalloc(&ent, (size_t) slots * 8), "hk cache");
        ck(cudaMemset(ent, 0, (size_t) slots * 8), "z");
        // the ring holds the last `ring` cells at cell % ring
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            for (int p = 0; p < np; ++p)
                ck(cudaMemcpy(cache[p] + r * rb[p], ref[p] + (size_t) c * rb[p], rb[p], cudaMemcpyDeviceToDevice), "ring");
        }
        Q4HkScratch S;
        const int miss_cap = rows * (sel_cap / 4 + 2);
        ck(cudaMalloc(&S.mark, (size_t) (n_cells / 4 + 8) * 4), "hk s"); ck(cudaMemset(S.mark, 0, (size_t) (n_cells / 4 + 8) * 4), "z");
        ck(cudaMalloc(&S.miss_blk, miss_cap * 4), "hk s"); ck(cudaMalloc(&S.miss_slot, miss_cap * 4), "hk s");
        ck(cudaMalloc(&S.counters, 64), "hk s"); ck(cudaMemset(S.counters, 0, 64), "z"); S.miss_cap = miss_cap;
        q4_hk_reset_counters(S, nullptr);
        unsigned long long seen_miss = 0, seen_bypass = 0;
        cudaStream_t gst; ck(cudaStreamCreateWithFlags(&gst, cudaStreamNonBlocking), "hk stream");
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr; bool captured = false;
        long long* d_at; ck(cudaMalloc(&d_at, 8), "hk at"); { const long long edge_pos = n_cells - 1; ck(cudaMemcpy(d_at, &edge_pos, 8, cudaMemcpyHostToDevice), "hk at"); }
        float *d_q, *d_out_ref, *d_out; int32_t *d_sel, *d_cnt, *d_tr;
        ck(cudaMalloc(&d_q, (size_t) rows * n_head * dim * 4), "m"); ck(cudaMalloc(&d_out_ref, (size_t) rows * n_head * dim * 4), "m");
        ck(cudaMalloc(&d_out, (size_t) rows * n_head * dim * 4), "m");
        ck(cudaMalloc(&d_sel, (size_t) rows * sel_cap * 4), "m"); ck(cudaMalloc(&d_cnt, rows * 4), "m"); ck(cudaMalloc(&d_tr, (size_t) rows * sel_cap * 4), "m");
        // selections drift: each step keeps 70% of the blocks of the one before
        std::vector<std::vector<int>> blocks(rows, std::vector<int>(512));
        for (auto& row : blocks) for (auto& b : row) b = (int) (rng() % ((n_cells - ring) / 4));
        const float scale = 1.0f / std::sqrt((float) dim);
        Q4HkLayer L;
        L.ent = ent;
        L.n_planes = np;
        for (int p = 0; p < np; ++p) {
            L.plane[p].dev = cache[p]; L.plane[p].host = host[p]; L.plane[p].row_bytes = (int) rb[p];
            if (fmt == 3) { L.plane[p].conv = p < 2 ? 1 : 2; L.plane[p].host_row_bytes = (int) q4row; }
            else if (fmt == 4) {
                L.plane[p].conv = (p == 1) ? 1 : ((p == 3) ? 2 : 0);
                if (p == 1 || p == 3) L.plane[p].host_row_bytes = (int) q4row;
            }
        }
        for (int step = 0; step < steps; ++step) {
            for (auto& row : blocks) for (auto& b : row) if (rng() % 10 < 3) b = (int) (rng() % ((n_cells - ring) / 4));
            std::vector<int32_t> sel((size_t) rows * sel_cap), cnt(rows);
            for (int r = 0; r < rows; ++r) {
                int k = 0;
                for (int b : blocks[r]) for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
                // the newest cells: in the ring
                for (int j = 0; j < 3; ++j) sel[(size_t) r * sel_cap + k++] = n_cells - 1 - j;
                // cells on both sides of the ring's edge, one block of them in two halves
                for (int j = -2; j < 2; ++j) sel[(size_t) r * sel_cap + k++] = n_cells - ring + j;
                cnt[r] = k;
                for (; k < sel_cap; ++k) sel[(size_t) r * sel_cap + k] = -1;
            }
            auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
            ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            if (step % 2 == 0) {   // the host's ring edge, the default stream
                q4_hk_translate(d_sel, sel_cap, d_cnt, rows, d_tr, n_cells - ring, nullptr, 0, 0, ring, slots, bypass, L, S, nullptr);
                attend(d_q, cache, d_tr, d_cnt, d_out, scale, nullptr);
            } else {   // as a recorded step: the position and the clock on the card, one graph launched every time (inputs change in place)
                if (!captured) {
                    ck(cudaStreamBeginCapture(gst, cudaStreamCaptureModeThreadLocal), "capture");
                    q4_hk_translate(d_sel, sel_cap, d_cnt, rows, d_tr, 0, d_at, 1, 0, ring, slots, bypass, L, S, gst);
                    attend(d_q, cache, d_tr, d_cnt, d_out, scale, gst);
                    ck(cudaStreamEndCapture(gst, &gr), "capture");
                    ck(cudaGraphInstantiateWithFlags(&ge, gr, 0), "instantiate");
                    captured = true;
                }
                ck(cudaGraphLaunch(ge, gst), "launch");
                ck(cudaStreamSynchronize(gst), "graph");
            }
            attend(d_q, ref, d_sel, d_cnt, d_out_ref, scale, nullptr);
            ck(cudaDeviceSynchronize(), "hk");
            { unsigned long long m = 0, b = 0, cl = 0; q4_hk_totals(S, &m, &b, &cl); misses += (int) (m - seen_miss); bypassed += (int) (b - seen_bypass); seen_miss = m; seen_bypass = b; }
            std::vector<float> a(q.size()), b(q.size());
            ck(cudaMemcpy(a.data(), d_out, a.size() * 4, cudaMemcpyDeviceToHost), "c"); ck(cudaMemcpy(b.data(), d_out_ref, b.size() * 4, cudaMemcpyDeviceToHost), "c");
            for (size_t i = 0; i < a.size(); ++i, ++checked) {
                differ += std::memcmp(&a[i], &b[i], 4) != 0;
                if (fmt == 2 && !std::isfinite(a[i])) { std::fprintf(stderr, "FAIL hk_translate_bits (%s): non-finite output (the rows are not valid)\n", fmt_name); std::exit(1); }
            }
        }
        for (int p = 0; p < np; ++p) cudaFree(cache[p]);
        cudaFree(ent); cudaFree(S.mark); cudaFree(S.miss_blk);
        cudaFree(S.miss_slot); cudaFree(S.counters); cudaFree(d_at); if (ge) cudaGraphExecDestroy(ge); if (gr) cudaGraphDestroy(gr); cudaStreamDestroy(gst); cudaFree(d_q); cudaFree(d_out_ref); cudaFree(d_out);
        cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_tr);
    }
    for (int p = 0; p < np; ++p) {
        cudaFree(ref[p]);
        if (fmt == 3) { if (p < 2) cudaFreeHost(host[p]); }
        else if (fmt == 4) { if (p != 3) cudaFreeHost(host[p]); }
        else cudaFreeHost(host[p]);
    }
    cudaFree(d_part);
    if (differ != 0) {
        std::fprintf(stderr, "FAIL hk_translate_bits (%s, %d rows): %d of %d outputs differ from a full VRAM cache\n", fmt_name, rows, differ, checked);
        std::exit(1);
    }
    std::printf("PASS hk_translate_bits (%s, %d rows: %d outputs, a full VRAM cache's bits; %d blocks missed, %d through the bypass)\n", fmt_name, rows, checked, misses, bypassed);
#else
    (void) rng; (void) fmt;
#endif
}

void test_hk_translate_bits(std::mt19937& rng) {
    // with the fused v3 attention kernels on (the default) and off: the cache feeds either the bits of a full cache
    for (const int v3 : {-1, 0}) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        q4_qsa_v3_override(v3);
#endif
        std::printf("  (STRATA_QSA_V3 %s)\n", v3 == 0 ? "off" : "default");
        for (int fmt = 0; fmt < 5; ++fmt)
            for (const int rows : {1, 4}) test_hk_translate_bits_fmt(rng, fmt, rows);   // a decode step is one row
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    q4_qsa_v3_override(-1);
#endif
}

// A recorded Q4_0 step (q4_hk_q4_store): the pinned Q4_0 rows are the stage's bytes at the cells, and the ring's Q8_0 rows what
// dequant_q4_to_q8 makes of them, at cell % ring (a wrapping step included), the position read from the card.
void test_hk_q4_store(std::mt19937& rng) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int n_kv = 2, dim = 256, ring = 128, rows = 7;
    const int kvw = n_kv * dim, nb = kvw / 32;
    const size_t q4row = (size_t) nb * sizeof(block_q4_0);
    int bad = 0, checked = 0;
    for (const long long cell0 : {0LL, 5LL, 122LL, 1000LL}) {   // 122: the step wraps the ring
        std::vector<uint8_t> st[2];
        block_q4_0* d_st[2];
        for (int w = 0; w < 2; ++w) {
            st[w].resize(rows * q4row);
            for (size_t i = 0; i < (size_t) rows * nb; ++i) {
                block_q4_0 b;
                const __half d = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
                std::memcpy(&b.d, &d, 2);
                for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (rng() & 0xff);
                std::memcpy(st[w].data() + i * sizeof(block_q4_0), &b, sizeof(block_q4_0));
            }
            ck(cudaMalloc(&d_st[w], rows * q4row), "m"); ck(cudaMemcpy(d_st[w], st[w].data(), rows * q4row, cudaMemcpyHostToDevice), "c");
        }
        int8_t *kc, *vc; uint16_t *ks, *vs; uint8_t *hk, *hv; long long* d_at;
        ck(cudaMalloc(&kc, (size_t) ring * kvw), "m"); ck(cudaMalloc(&vc, (size_t) ring * kvw), "m");
        ck(cudaMalloc(&ks, (size_t) ring * nb * 2), "m"); ck(cudaMalloc(&vs, (size_t) ring * nb * 2), "m");
        const size_t host_rows = (size_t) cell0 + rows;
        ck(cudaHostAlloc(&hk, host_rows * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "m"); ck(cudaHostAlloc(&hv, host_rows * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "m");
        ck(cudaMalloc(&d_at, 8), "m"); ck(cudaMemcpy(d_at, &cell0, 8, cudaMemcpyHostToDevice), "c");
        q4_hk_q4_store(d_st[0], d_st[1], d_at, 0, rows, ring, kvw, kc, ks, vc, vs, hk, hv, nullptr);
        ck(cudaDeviceSynchronize(), "hk_q4_store");
        // reference: dequant_q4_to_q8 of the stage rows
        int8_t *rk, *rv; uint16_t *rks, *rvs;
        ck(cudaMalloc(&rk, (size_t) rows * kvw), "m"); ck(cudaMalloc(&rv, (size_t) rows * kvw), "m");
        ck(cudaMalloc(&rks, (size_t) rows * nb * 2), "m"); ck(cudaMalloc(&rvs, (size_t) rows * nb * 2), "m");
        dequant_q4_to_q8(d_st[0], rk, rks, kvw, rows, nullptr); dequant_q4_to_q8(d_st[1], rv, rvs, kvw, rows, nullptr);
        ck(cudaDeviceSynchronize(), "dq");
        std::vector<int8_t> hc(kvw); std::vector<uint16_t> hs(nb), rs(nb); std::vector<int8_t> rc(kvw);
        for (int i = 0; i < rows; ++i) {
            const size_t r = (size_t) ((cell0 + i) % ring);
            for (int w = 0; w < 2; ++w) {
                ck(cudaMemcpy(hc.data(), (w ? vc : kc) + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(hs.data(), (w ? vs : ks) + r * nb, nb * 2, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(rc.data(), (w ? rv : rk) + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(rs.data(), (w ? rvs : rks) + (size_t) i * nb, nb * 2, cudaMemcpyDeviceToHost), "c");
                bad += std::memcmp(hc.data(), rc.data(), kvw) != 0;
                bad += std::memcmp(hs.data(), rs.data(), nb * 2) != 0;
                bad += std::memcmp((w ? hv : hk) + (size_t) (cell0 + i) * q4row, st[w].data() + (size_t) i * q4row, q4row) != 0;
                checked += 3;
            }
        }
        for (int w = 0; w < 2; ++w) cudaFree(d_st[w]);
        cudaFree(kc); cudaFree(vc); cudaFree(ks); cudaFree(vs); cudaFree(rk); cudaFree(rv); cudaFree(rks); cudaFree(rvs); cudaFree(d_at);
        cudaFreeHost(hk); cudaFreeHost(hv);
    }
    if (bad != 0) { std::fprintf(stderr, "FAIL hk_q4_store: %d of %d row checks differ\n", bad, checked); std::exit(1); }
    std::printf("PASS hk_q4_store (%d row checks: the pinned Q4_0 rows and the ring's Q8_0 rows equal dequant_q4_to_q8 of the stage, a wrapping step included)\n", checked);
#else
    (void) rng;
#endif
}

// Direct Q4_0 -> flat Q8_0 store, lossless Q8_0 -> Q4_0 repack, and FP64 attention parity for --kv k8v4.
void test_k8v4_store_repack(std::mt19937& rng) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    int bad = 0, checked = 0;
    for (const int n : {256, 512, 1024}) {
        const int nb = n / 32;
        const int rows = 13, cap = 64, ring = 16;
        const size_t q4row = (size_t) nb * sizeof(block_q4_0);
        auto x = rand_vec((size_t) rows * n, rng, 1.5f);
        // Inject exact edge cases: all zeros, ties (+a/-a), negative-dominant block, large values.
        for (int j = 0; j < 32; ++j) x[j] = 0.0f;
        for (int j = 0; j < 32; ++j) x[32 + j] = (j == 3) ? -2.0f : (j == 19 ? 2.0f : (float) (j - 16) * 0.05f);
        for (int j = 0; j < 32; ++j) x[64 + j] = (j == 7) ? -7.5f : (float) j * 0.1f;

        float* d_x = nullptr;
        block_q4_0 *d_q4_ref = nullptr, *d_q4_rep = nullptr;
        int8_t *d_c_ref = nullptr, *d_c_got = nullptr;
        uint16_t *d_s_ref = nullptr, *d_s_got = nullptr;
        long long* d_at = nullptr;
        ck(cudaMalloc(&d_x, x.size() * 4), "m");
        ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMalloc(&d_q4_ref, (size_t) cap * q4row), "m");
        ck(cudaMalloc(&d_q4_rep, (size_t) rows * q4row), "m");
        ck(cudaMalloc(&d_c_ref, (size_t) cap * n), "m");
        ck(cudaMalloc(&d_c_got, (size_t) cap * n), "m");
        ck(cudaMalloc(&d_s_ref, (size_t) cap * nb * 2), "m");
        ck(cudaMalloc(&d_s_got, (size_t) cap * nb * 2), "m");
        ck(cudaMalloc(&d_at, 8), "m");

        // 1) Positional store (pos = 7) vs store_q4 + dequant_q4_to_q8, plus lossless repack == store_q4.
        const int64_t pos = 7;
        ck(cudaMemset(d_c_ref, 0x5a, (size_t) cap * n), "z");
        ck(cudaMemset(d_c_got, 0x5a, (size_t) cap * n), "z");
        ck(cudaMemset(d_s_ref, 0x5a, (size_t) cap * nb * 2), "z");
        ck(cudaMemset(d_s_got, 0x5a, (size_t) cap * nb * 2), "z");
        store_q4(d_x, d_q4_ref, n, pos, rows, nullptr);
        dequant_q4_to_q8(d_q4_ref + (size_t) pos * nb, d_c_ref + (size_t) pos * n, d_s_ref + (size_t) pos * nb,
                         n, rows, nullptr);
        q4_store_q4_to_q8(d_x, d_c_got, d_s_got, n, pos, rows, nullptr);
        q4_repack_q8_to_q4(d_c_got + (size_t) pos * n, d_s_got + (size_t) pos * nb, d_q4_rep, n, rows, nullptr);
        ck(cudaDeviceSynchronize(), "k8v4 store_repack pos");

        std::vector<int8_t> cr((size_t) cap * n), cg((size_t) cap * n);
        std::vector<uint16_t> sr((size_t) cap * nb), sg((size_t) cap * nb);
        std::vector<uint8_t> qr((size_t) rows * q4row), qp((size_t) rows * q4row);
        ck(cudaMemcpy(cr.data(), d_c_ref, cr.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(cg.data(), d_c_got, cg.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(sr.data(), d_s_ref, sr.size() * 2, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(sg.data(), d_s_got, sg.size() * 2, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qr.data(), d_q4_ref + (size_t) pos * nb, qr.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qp.data(), d_q4_rep, qp.size(), cudaMemcpyDeviceToHost), "c");
        bad += std::memcmp(cr.data(), cg.data(), cr.size()) != 0;
        bad += std::memcmp(sr.data(), sg.data(), sr.size() * 2) != 0;
        bad += std::memcmp(qr.data(), qp.data(), qr.size()) != 0;
        checked += 3;

        // 2) Device-indirect store with ring wrap (at = 11, ring = 16 -> writes slots 11..15 and 0..7).
        const long long at_val = 11;
        ck(cudaMemcpy(d_at, &at_val, 8, cudaMemcpyHostToDevice), "c");
        ck(cudaMemset(d_c_ref, 0x3c, (size_t) ring * n), "z");
        ck(cudaMemset(d_c_got, 0x3c, (size_t) ring * n), "z");
        ck(cudaMemset(d_s_ref, 0x3c, (size_t) ring * nb * 2), "z");
        ck(cudaMemset(d_s_got, 0x3c, (size_t) ring * nb * 2), "z");
        store_q4_at(d_x, d_q4_ref, n, d_at, rows, ring, nullptr);
        for (int r = 0; r < rows; ++r) {
            const size_t slot = (size_t) ((at_val + r) % ring);
            dequant_q4_to_q8(d_q4_ref + slot * nb, d_c_ref + slot * n, d_s_ref + slot * nb, n, 1, nullptr);
        }
        q4_store_q4_to_q8_at(d_x, d_c_got, d_s_got, n, d_at, rows, ring, nullptr);
        ck(cudaDeviceSynchronize(), "k8v4 store_at ring");
        cr.resize((size_t) ring * n); cg.resize((size_t) ring * n);
        sr.resize((size_t) ring * nb); sg.resize((size_t) ring * nb);
        ck(cudaMemcpy(cr.data(), d_c_ref, cr.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(cg.data(), d_c_got, cg.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(sr.data(), d_s_ref, sr.size() * 2, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(sg.data(), d_s_got, sg.size() * 2, cudaMemcpyDeviceToHost), "c");
        bad += std::memcmp(cr.data(), cg.data(), cr.size()) != 0;
        bad += std::memcmp(sr.data(), sg.data(), sr.size() * 2) != 0;
        checked += 2;

        // 2b) Device-indirect store without ring wrap (at = 19, ring = 0 -> writes slots 19..31).
        {
            const long long at_lin = 19;
            ck(cudaMemcpy(d_at, &at_lin, 8, cudaMemcpyHostToDevice), "c");
            ck(cudaMemset(d_c_ref, 0x6d, (size_t) cap * n), "z");
            ck(cudaMemset(d_c_got, 0x6d, (size_t) cap * n), "z");
            ck(cudaMemset(d_s_ref, 0x6d, (size_t) cap * nb * 2), "z");
            ck(cudaMemset(d_s_got, 0x6d, (size_t) cap * nb * 2), "z");
            store_q4_at(d_x, d_q4_ref, n, d_at, rows, 0, nullptr);
            dequant_q4_to_q8(d_q4_ref + (size_t) at_lin * nb, d_c_ref + (size_t) at_lin * n,
                             d_s_ref + (size_t) at_lin * nb, n, rows, nullptr);
            q4_store_q4_to_q8_at(d_x, d_c_got, d_s_got, n, d_at, rows, 0, nullptr);
            ck(cudaDeviceSynchronize(), "k8v4 store_at ring=0");
            cr.resize((size_t) cap * n); cg.resize((size_t) cap * n);
            sr.resize((size_t) cap * nb); sg.resize((size_t) cap * nb);
            ck(cudaMemcpy(cr.data(), d_c_ref, cr.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(cg.data(), d_c_got, cg.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(sr.data(), d_s_ref, sr.size() * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(sg.data(), d_s_got, sg.size() * 2, cudaMemcpyDeviceToHost), "c");
            bad += std::memcmp(cr.data(), cg.data(), cr.size()) != 0;
            bad += std::memcmp(sr.data(), sg.data(), sr.size() * 2) != 0;
            checked += 2;
        }

        cudaFree(d_x); cudaFree(d_q4_ref); cudaFree(d_q4_rep);
        cudaFree(d_c_ref); cudaFree(d_c_got); cudaFree(d_s_ref); cudaFree(d_s_got); cudaFree(d_at);
    }

    // 2c) Verify q4_repack_q8_to_q4 clamps out-of-range int8_t codes (e.g. -128, -127, -9, +8, +127) cleanly into [0, 15].
    {
        const int n = 64, nb = n / 32;
        std::vector<int8_t> h_codes(n, 0);
        const int8_t probe[16] = {-128, -127, -10, -9, -8, -7, -1, 0, 1, 6, 7, 8, 9, 64, 126, 127};
        for (int i = 0; i < n; ++i) h_codes[(size_t) i] = probe[(i * 5 + i / 16) % 16];
        const std::vector<uint16_t> h_scales = {0x3c00u, 0xbc00u};   // +1.0f, -1.0f
        std::vector<uint8_t> exp_q4((size_t) nb * sizeof(block_q4_0), 0);
        for (int b = 0; b < nb; ++b) {
            uint8_t* dst = exp_q4.data() + (size_t) b * sizeof(block_q4_0);
            std::memcpy(dst, &h_scales[(size_t) b], 2);
            for (int j = 0; j < 16; ++j) {
                const int c0 = std::clamp((int) h_codes[(size_t) b * 32 + j] + 8, 0, 15);
                const int c1 = std::clamp((int) h_codes[(size_t) b * 32 + j + 16] + 8, 0, 15);
                dst[2 + j] = (uint8_t) (c0 | (c1 << 4));
            }
        }
        int8_t* d_c = nullptr;
        uint16_t* d_s = nullptr;
        block_q4_0* d_q4 = nullptr;
        ck(cudaMalloc(&d_c, h_codes.size()), "m");
        ck(cudaMalloc(&d_s, h_scales.size() * 2), "m");
        ck(cudaMalloc(&d_q4, exp_q4.size()), "m");
        ck(cudaMemcpy(d_c, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_s, h_scales.data(), h_scales.size() * 2, cudaMemcpyHostToDevice), "c");
        q4_repack_q8_to_q4(d_c, d_s, d_q4, n, 1, nullptr);
        ck(cudaDeviceSynchronize(), "k8v4 repack clamp");
        std::vector<uint8_t> got_q4(exp_q4.size(), 0);
        ck(cudaMemcpy(got_q4.data(), d_q4, got_q4.size(), cudaMemcpyDeviceToHost), "c");
        bad += std::memcmp(got_q4.data(), exp_q4.data(), exp_q4.size()) != 0;
        ++checked;
        cudaFree(d_c); cudaFree(d_s); cudaFree(d_q4);
    }

    // 3) FP64 attention reference parity on k8v4 (K from store_q8, V from q4_store_q4_to_q8) via q4_qsa_attend.
    {
        const int n_head = 16, n_kv = 2, dim = 256, n_cells = 192, rows = 3, sel_cap = 64;
        const int kvw = n_kv * dim, nb = kvw / 32, g = n_head / n_kv;
        const float scale = 1.0f / std::sqrt((float) dim);
        auto kf = rand_vec((size_t) n_cells * kvw, rng, 0.7f);
        auto vf = rand_vec((size_t) n_cells * kvw, rng, 0.7f);
        auto qf = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
        std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt(rows, sel_cap);
        for (int r = 0; r < rows; ++r) {
            cnt[r] = 40 + r * 8;
            for (int j = 0; j < cnt[r]; ++j) sel[(size_t) r * sel_cap + j] = (j * 3 + r * 5) % n_cells;
        }
        float *d_kf, *d_vf, *d_qf, *d_out, *d_part;
        int8_t *d_kc, *d_vc;
        uint16_t *d_ks, *d_vs;
        int32_t *d_sel, *d_cnt;
        const size_t part_floats = 1u << 20;
        ck(cudaMalloc(&d_kf, kf.size() * 4), "m"); ck(cudaMemcpy(d_kf, kf.data(), kf.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMalloc(&d_vf, vf.size() * 4), "m"); ck(cudaMemcpy(d_vf, vf.data(), vf.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMalloc(&d_qf, qf.size() * 4), "m"); ck(cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMalloc(&d_kc, (size_t) n_cells * kvw), "m"); ck(cudaMalloc(&d_vc, (size_t) n_cells * kvw), "m");
        ck(cudaMalloc(&d_ks, (size_t) n_cells * nb * 2), "m"); ck(cudaMalloc(&d_vs, (size_t) n_cells * nb * 2), "m");
        ck(cudaMalloc(&d_sel, sel.size() * 4), "m"); ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMalloc(&d_cnt, cnt.size() * 4), "m"); ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMalloc(&d_out, qf.size() * 4), "m"); ck(cudaMalloc(&d_part, part_floats * 4), "m");

        store_q8(d_kf, d_kc, d_ks, kvw, 0, n_cells, nullptr);
        q4_store_q4_to_q8(d_vf, d_vc, d_vs, kvw, 0, n_cells, nullptr);
        q4_qsa_attend(d_qf, nullptr, nullptr, Kvq8{d_kc, d_ks}, Kvq8{d_vc, d_vs}, d_sel, sel_cap, d_cnt,
                      d_out, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(cudaDeviceSynchronize(), "k8v4 attend");

        std::vector<int8_t> hkc((size_t) n_cells * kvw), hvc((size_t) n_cells * kvw);
        std::vector<uint16_t> hks((size_t) n_cells * nb), hvs((size_t) n_cells * nb);
        std::vector<float> got(qf.size());
        ck(cudaMemcpy(hkc.data(), d_kc, hkc.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(hvc.data(), d_vc, hvc.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(hks.data(), d_ks, hks.size() * 2, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(hvs.data(), d_vs, hvs.size() * 2, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "c");

        auto f16_to_f64 = [](uint16_t bits) -> double {
            __half h;
            std::memcpy(&h, &bits, 2);
            return (double) __half2float(h);
        };
        double max_err_exact = 0.0;
        double max_err_fp32 = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / g;
                const int m = cnt[r];
                std::vector<double> scores_q(m), scores_f(m);
                double mx_q = -1e300, mx_f = -1e300;
                for (int j = 0; j < m; ++j) {
                    const int c = sel[(size_t) r * sel_cap + j];
                    double sq = 0.0, sf = 0.0;
                    for (int d = 0; d < dim; ++d) {
                        const double qv = (double) qf[((size_t) r * n_head + h) * dim + d];
                        const int off = kvh * dim + d;
                        const double kq = (double) hkc[(size_t) c * kvw + off] * f16_to_f64(hks[(size_t) c * nb + (off >> 5)]);
                        sq += qv * kq;
                        sf += qv * (double) kf[(size_t) c * kvw + off];
                    }
                    scores_q[j] = sq * scale;
                    scores_f[j] = sf * scale;
                    mx_q = std::max(mx_q, scores_q[j]);
                    mx_f = std::max(mx_f, scores_f[j]);
                }
                double sum_q = 0.0, sum_f = 0.0;
                for (int j = 0; j < m; ++j) {
                    scores_q[j] = std::exp(scores_q[j] - mx_q); sum_q += scores_q[j];
                    scores_f[j] = std::exp(scores_f[j] - mx_f); sum_f += scores_f[j];
                }
                for (int d = 0; d < dim; ++d) {
                    const int off = kvh * dim + d;
                    double oq = 0.0, of = 0.0;
                    for (int j = 0; j < m; ++j) {
                        const int c = sel[(size_t) r * sel_cap + j];
                        const double vq = (double) hvc[(size_t) c * kvw + off] * f16_to_f64(hvs[(size_t) c * nb + (off >> 5)]);
                        oq += (scores_q[j] / sum_q) * vq;
                        of += (scores_f[j] / sum_f) * (double) vf[(size_t) c * kvw + off];
                    }
                    const float gv = got[((size_t) r * n_head + h) * dim + d];
                    if (!std::isfinite(gv)) ++bad;
                    max_err_exact = std::max(max_err_exact, std::fabs((double) gv - oq));
                    max_err_fp32 = std::max(max_err_fp32, std::fabs((double) gv - of));
                }
            }
        }
        cudaFree(d_kf); cudaFree(d_vf); cudaFree(d_qf); cudaFree(d_kc); cudaFree(d_vc);
        cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_out); cudaFree(d_part);
        if (max_err_exact >= 1e-4 || max_err_fp32 >= 0.05) {
            std::fprintf(stderr, "FAIL k8v4_store_repack attend: max_err_exact=%.3e max_err_fp32=%.3e\n",
                         max_err_exact, max_err_fp32);
            std::exit(1);
        }
        ++checked;
        std::printf("PASS k8v4_store_repack (%d checks 0-bit exact; attend vs quantized FP64 max_err=%.3e, vs FP32 FP64=%.3e)\n",
                    checked, max_err_exact, max_err_fp32);
    }
    if (bad != 0) { std::fprintf(stderr, "FAIL k8v4_store_repack: %d mismatches\n", bad); std::exit(1); }
#else
    (void) rng;
#endif
}

// Fused single-launch k8v4 host-KV stores: q4_hk_k8v4_store (wrapping ring, at != null and at == null,
// multiple widths including strided 2*nb > 128, null host pointers, and adversarial float inputs)
// and q4_hk_k8v4_store_chunked (wrapping ring + crossing 8192-row chunk boundary, ring_base > 0).
void test_hk_k8v4_store(std::mt19937& rng) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int ring = 128, rows = 7;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    int bad = 0, checked = 0;

    auto inject_adversarial = [&](std::vector<float>& kf, std::vector<float>& vf) {
        // Row 0 covers adversarial blocks:
        //   blk 0: all-zero; blk 1: +a/-a tie; blk 2: K scale clamp (> 515.5*127) & V large finite;
        //   blk 3: partial NaN in K & negative-dominant V; blk 4: all-NaN in K & partial NaN in V.
        for (int j = 0; j < 32; ++j) { kf[j] = 0.0f; vf[j] = 0.0f; }
        for (int j = 0; j < 32; ++j) {
            const float tv = (j == 3) ? -2.0f : (j == 19 ? 2.0f : (float) (j - 16) * 0.05f);
            kf[32 + j] = tv;
            vf[32 + j] = tv;
        }
        for (int j = 0; j < 32; ++j) {
            kf[64 + j] = (j == 0) ? 1e5f : (j == 16 ? -1e5f : (float) (j - 16) * 100.0f);
            vf[64 + j] = (j == 4) ? -32.0f : (j == 20 ? 24.0f : (float) (j - 16) * 0.25f);
        }
        for (int j = 0; j < 32; ++j) {
            kf[96 + j] = (j == 5 || j == 21) ? qnan : (float) (j - 16) * 0.15f;
            vf[96 + j] = (j == 7) ? -7.5f : (float) j * 0.1f;
        }
        for (int j = 0; j < 32; ++j) {
            kf[128 + j] = qnan;
            vf[128 + j] = (j == 9) ? qnan : (float) (j - 16) * 0.1f;
        }
    };

    // 1) Non-chunked q4_hk_k8v4_store across widths 512 (threads=32), 1024 (threads=64), 2560 (threads=128, strided)
    //    plus null host pointer coverage.
    for (const int kvw : {512, 1024, 2560}) {
        const int nb = kvw / 32;
        const size_t srow = (size_t) nb * sizeof(uint16_t);
        const size_t q4row = (size_t) nb * sizeof(block_q4_0);
        const std::vector<long long> cells = (kvw == 512) ? std::vector<long long>{0LL, 5LL, 122LL, 1000LL}
                                                          : std::vector<long long>{0LL, 122LL};
        for (const bool use_at : {false, true}) {
            for (const long long cell0 : cells) {
                auto kf = rand_vec((size_t) rows * kvw, rng, 1.2f);
                auto vf = rand_vec((size_t) rows * kvw, rng, 1.2f);
                inject_adversarial(kf, vf);
                float *d_kf, *d_vf;
                int8_t *kc, *vc, *rkc, *rvc;
                uint16_t *ks, *vs, *rks, *rvs;
                block_q4_0* rvq4;
                uint8_t *hkc, *hks, *hvq4;
                long long* d_at = nullptr;
                ck(cudaMalloc(&d_kf, kf.size() * 4), "m"); ck(cudaMemcpy(d_kf, kf.data(), kf.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMalloc(&d_vf, vf.size() * 4), "m"); ck(cudaMemcpy(d_vf, vf.data(), vf.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMalloc(&kc, (size_t) ring * kvw), "m"); ck(cudaMalloc(&vc, (size_t) ring * kvw), "m");
                ck(cudaMalloc(&ks, (size_t) ring * srow), "m"); ck(cudaMalloc(&vs, (size_t) ring * srow), "m");
                ck(cudaMalloc(&rkc, (size_t) rows * kvw), "m"); ck(cudaMalloc(&rvc, (size_t) rows * kvw), "m");
                ck(cudaMalloc(&rks, (size_t) rows * srow), "m"); ck(cudaMalloc(&rvs, (size_t) rows * srow), "m");
                ck(cudaMalloc(&rvq4, (size_t) rows * q4row), "m");
                const size_t host_rows = (size_t) cell0 + rows;
                ck(cudaHostAlloc(&hkc, host_rows * kvw, cudaHostAllocPortable | cudaHostAllocMapped), "m");
                ck(cudaHostAlloc(&hks, host_rows * srow, cudaHostAllocPortable | cudaHostAllocMapped), "m");
                ck(cudaHostAlloc(&hvq4, host_rows * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "m");
                if (use_at) {
                    ck(cudaMalloc(&d_at, 8), "m");
                    ck(cudaMemcpy(d_at, &cell0, 8, cudaMemcpyHostToDevice), "c");
                }

                q4_hk_k8v4_store(d_kf, d_vf, use_at ? d_at : nullptr, use_at ? 0LL : cell0, rows, ring, kvw,
                                 kc, ks, vc, vs, hkc, hks, hvq4, nullptr);
                store_q8(d_kf, rkc, rks, kvw, 0, rows, nullptr);
                store_q4(d_vf, rvq4, kvw, 0, rows, nullptr);
                dequant_q4_to_q8(rvq4, rvc, rvs, kvw, rows, nullptr);
                ck(cudaDeviceSynchronize(), "hk_k8v4_store");

                std::vector<int8_t> gkc(kvw), gvc(kvw), ekc(kvw), evc(kvw);
                std::vector<uint16_t> gks(nb), gvs(nb), eks(nb), evs(nb);
                std::vector<uint8_t> evq4((size_t) rows * q4row);
                ck(cudaMemcpy(evq4.data(), rvq4, evq4.size(), cudaMemcpyDeviceToHost), "c");
                for (int i = 0; i < rows; ++i) {
                    const size_t r = (size_t) ((cell0 + i) % ring);
                    ck(cudaMemcpy(gkc.data(), kc + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(gks.data(), ks + r * nb, srow, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(gvc.data(), vc + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(gvs.data(), vs + r * nb, srow, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(ekc.data(), rkc + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(eks.data(), rks + (size_t) i * nb, srow, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(evc.data(), rvc + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(evs.data(), rvs + (size_t) i * nb, srow, cudaMemcpyDeviceToHost), "c");
                    bad += std::memcmp(gkc.data(), ekc.data(), kvw) != 0;
                    bad += std::memcmp(gks.data(), eks.data(), srow) != 0;
                    bad += std::memcmp(gvc.data(), evc.data(), kvw) != 0;
                    bad += std::memcmp(gvs.data(), evs.data(), srow) != 0;
                    bad += std::memcmp(hkc + (size_t) (cell0 + i) * kvw, ekc.data(), kvw) != 0;
                    bad += std::memcmp(hks + (size_t) (cell0 + i) * srow, eks.data(), srow) != 0;
                    bad += std::memcmp(hvq4 + (size_t) (cell0 + i) * q4row, evq4.data() + (size_t) i * q4row, q4row) != 0;
                    checked += 7;
                    if (i == 0) {
                        // Explicit finite-scale and NaN-lane assertions on row 0 adversarial blocks.
                        bad += ((gks[2] & 0x7c00u) == 0x7c00u);   // clamped scale must stay finite
                        bad += ((gks[3] & 0x7c00u) == 0x7c00u);   // partial-NaN K scale must stay finite
                        bad += (gkc[96 + 5] != 0 || gkc[96 + 21] != 0);
                        bad += (gks[4] != 0u);                     // all-NaN K scale must be 0
                        for (int j = 0; j < 32; ++j) bad += (gkc[128 + j] != 0);
                        checked += 5;
                    }
                }

                // Null host pointers must safely skip host writes while keeping ring output 0-bit exact.
                if (use_at && cell0 == 122LL) {
                    ck(cudaMemset(kc, 0x11, (size_t) ring * kvw), "z");
                    ck(cudaMemset(ks, 0x11, (size_t) ring * srow), "z");
                    ck(cudaMemset(vc, 0x11, (size_t) ring * kvw), "z");
                    ck(cudaMemset(vs, 0x11, (size_t) ring * srow), "z");
                    q4_hk_k8v4_store(d_kf, d_vf, d_at, 0LL, rows, ring, kvw,
                                     kc, ks, vc, vs, nullptr, nullptr, nullptr, nullptr);
                    ck(cudaDeviceSynchronize(), "hk_k8v4_store null host");
                    for (int i = 0; i < rows; ++i) {
                        const size_t r = (size_t) ((cell0 + i) % ring);
                        ck(cudaMemcpy(gkc.data(), kc + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(gks.data(), ks + r * nb, srow, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(gvc.data(), vc + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(gvs.data(), vs + r * nb, srow, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(ekc.data(), rkc + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(eks.data(), rks + (size_t) i * nb, srow, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(evc.data(), rvc + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(evs.data(), rvs + (size_t) i * nb, srow, cudaMemcpyDeviceToHost), "c");
                        bad += std::memcmp(gkc.data(), ekc.data(), kvw) != 0;
                        bad += std::memcmp(gks.data(), eks.data(), srow) != 0;
                        bad += std::memcmp(gvc.data(), evc.data(), kvw) != 0;
                        bad += std::memcmp(gvs.data(), evs.data(), srow) != 0;
                        checked += 4;
                    }
                }

                cudaFree(d_kf); cudaFree(d_vf); cudaFree(kc); cudaFree(vc); cudaFree(ks); cudaFree(vs);
                cudaFree(rkc); cudaFree(rvc); cudaFree(rks); cudaFree(rvs); cudaFree(rvq4);
                if (d_at) cudaFree(d_at);
                cudaFreeHost(hkc); cudaFreeHost(hks); cudaFreeHost(hvq4);
            }
        }
    }

    // 2) Chunked q4_hk_k8v4_store_chunked crossing the 8192-row chunk boundary with non-zero ring_base,
    //    across widths 512 / 1024 / 2560 and null host chunk tables.
    for (const int kvw : {512, 1024, 2560}) {
        const int nb = kvw / 32;
        const size_t srow = (size_t) nb * sizeof(uint16_t);
        const size_t q4row = (size_t) nb * sizeof(block_q4_0);
        for (const bool use_at : {false, true}) {
            const int ring_base = 2 * ring;
            const int total_ring = 3 * ring;
            const long long cell0 = (long long) kHkChunkRows - 3;   // 8189..8195: crosses chunk 0 -> chunk 1 AND wraps ring
            auto kf = rand_vec((size_t) rows * kvw, rng, 1.2f);
            auto vf = rand_vec((size_t) rows * kvw, rng, 1.2f);
            inject_adversarial(kf, vf);
            float *d_kf, *d_vf;
            int8_t *kc, *vc, *rkc, *rvc;
            uint16_t *ks, *vs, *rks, *rvs;
            block_q4_0* rvq4;
            long long* d_at = nullptr;
            ck(cudaMalloc(&d_kf, kf.size() * 4), "m"); ck(cudaMemcpy(d_kf, kf.data(), kf.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMalloc(&d_vf, vf.size() * 4), "m"); ck(cudaMemcpy(d_vf, vf.data(), vf.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMalloc(&kc, (size_t) total_ring * kvw), "m"); ck(cudaMalloc(&vc, (size_t) total_ring * kvw), "m");
            ck(cudaMalloc(&ks, (size_t) total_ring * srow), "m"); ck(cudaMalloc(&vs, (size_t) total_ring * srow), "m");
            ck(cudaMalloc(&rkc, (size_t) rows * kvw), "m"); ck(cudaMalloc(&rvc, (size_t) rows * kvw), "m");
            ck(cudaMalloc(&rks, (size_t) rows * srow), "m"); ck(cudaMalloc(&rvs, (size_t) rows * srow), "m");
            ck(cudaMalloc(&rvq4, (size_t) rows * q4row), "m");
            if (use_at) {
                ck(cudaMalloc(&d_at, 8), "m");
                ck(cudaMemcpy(d_at, &cell0, 8, cudaMemcpyHostToDevice), "c");
            }
            uint8_t *h_kc_ch[2], *h_ks_ch[2], *h_vq_ch[2];
            uint8_t *d_kc_ch_p[2], *d_ks_ch_p[2], *d_vq_ch_p[2];
            for (int c = 0; c < 2; ++c) {
                ck(cudaHostAlloc(&h_kc_ch[c], (size_t) kHkChunkRows * kvw, cudaHostAllocPortable | cudaHostAllocMapped), "m");
                ck(cudaHostAlloc(&h_ks_ch[c], (size_t) kHkChunkRows * srow, cudaHostAllocPortable | cudaHostAllocMapped), "m");
                ck(cudaHostAlloc(&h_vq_ch[c], (size_t) kHkChunkRows * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "m");
                void *dp0 = nullptr, *dp1 = nullptr, *dp2 = nullptr;
                ck(cudaHostGetDevicePointer(&dp0, h_kc_ch[c], 0), "dp");
                ck(cudaHostGetDevicePointer(&dp1, h_ks_ch[c], 0), "dp");
                ck(cudaHostGetDevicePointer(&dp2, h_vq_ch[c], 0), "dp");
                d_kc_ch_p[c] = (uint8_t*) dp0;
                d_ks_ch_p[c] = (uint8_t*) dp1;
                d_vq_ch_p[c] = (uint8_t*) dp2;
            }
            uint8_t **tbl_kc, **tbl_ks, **tbl_vq;
            ck(cudaMalloc(&tbl_kc, 2 * sizeof(uint8_t*)), "m"); ck(cudaMemcpy(tbl_kc, d_kc_ch_p, 2 * sizeof(uint8_t*), cudaMemcpyHostToDevice), "c");
            ck(cudaMalloc(&tbl_ks, 2 * sizeof(uint8_t*)), "m"); ck(cudaMemcpy(tbl_ks, d_ks_ch_p, 2 * sizeof(uint8_t*), cudaMemcpyHostToDevice), "c");
            ck(cudaMalloc(&tbl_vq, 2 * sizeof(uint8_t*)), "m"); ck(cudaMemcpy(tbl_vq, d_vq_ch_p, 2 * sizeof(uint8_t*), cudaMemcpyHostToDevice), "c");

            q4_hk_k8v4_store_chunked(d_kf, d_vf, use_at ? d_at : nullptr, use_at ? 0LL : cell0, rows, ring, ring_base, kvw,
                                     kc, ks, vc, vs, tbl_kc, tbl_ks, tbl_vq, nullptr);
            store_q8(d_kf, rkc, rks, kvw, 0, rows, nullptr);
            store_q4(d_vf, rvq4, kvw, 0, rows, nullptr);
            dequant_q4_to_q8(rvq4, rvc, rvs, kvw, rows, nullptr);
            ck(cudaDeviceSynchronize(), "hk_k8v4_store_chunked");

            std::vector<int8_t> gkc(kvw), gvc(kvw), ekc(kvw), evc(kvw);
            std::vector<uint16_t> gks(nb), gvs(nb), eks(nb), evs(nb);
            std::vector<uint8_t> evq4((size_t) rows * q4row);
            ck(cudaMemcpy(evq4.data(), rvq4, evq4.size(), cudaMemcpyDeviceToHost), "c");
            for (int i = 0; i < rows; ++i) {
                const long long cell = cell0 + i;
                const size_t r = (size_t) ring_base + (size_t) (cell % ring);
                const size_t ch = (size_t) (cell >> kHkChunkShift);
                const size_t off = (size_t) (cell & (kHkChunkRows - 1));
                ck(cudaMemcpy(gkc.data(), kc + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(gks.data(), ks + r * nb, srow, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(gvc.data(), vc + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(gvs.data(), vs + r * nb, srow, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ekc.data(), rkc + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(eks.data(), rks + (size_t) i * nb, srow, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(evc.data(), rvc + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(evs.data(), rvs + (size_t) i * nb, srow, cudaMemcpyDeviceToHost), "c");
                bad += std::memcmp(gkc.data(), ekc.data(), kvw) != 0;
                bad += std::memcmp(gks.data(), eks.data(), srow) != 0;
                bad += std::memcmp(gvc.data(), evc.data(), kvw) != 0;
                bad += std::memcmp(gvs.data(), evs.data(), srow) != 0;
                bad += std::memcmp(h_kc_ch[ch] + off * kvw, ekc.data(), kvw) != 0;
                bad += std::memcmp(h_ks_ch[ch] + off * srow, eks.data(), srow) != 0;
                bad += std::memcmp(h_vq_ch[ch] + off * q4row, evq4.data() + (size_t) i * q4row, q4row) != 0;
                checked += 7;
            }
            if (use_at) {
                ck(cudaMemset(kc, 0x22, (size_t) total_ring * kvw), "z");
                ck(cudaMemset(ks, 0x22, (size_t) total_ring * srow), "z");
                ck(cudaMemset(vc, 0x22, (size_t) total_ring * kvw), "z");
                ck(cudaMemset(vs, 0x22, (size_t) total_ring * srow), "z");
                q4_hk_k8v4_store_chunked(d_kf, d_vf, d_at, 0LL, rows, ring, ring_base, kvw,
                                         kc, ks, vc, vs, nullptr, nullptr, nullptr, nullptr);
                ck(cudaDeviceSynchronize(), "hk_k8v4_store_chunked null host");
                for (int i = 0; i < rows; ++i) {
                    const long long cell = cell0 + i;
                    const size_t r = (size_t) ring_base + (size_t) (cell % ring);
                    ck(cudaMemcpy(gkc.data(), kc + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(gks.data(), ks + r * nb, srow, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(gvc.data(), vc + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(gvs.data(), vs + r * nb, srow, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(ekc.data(), rkc + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(eks.data(), rks + (size_t) i * nb, srow, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(evc.data(), rvc + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(evs.data(), rvs + (size_t) i * nb, srow, cudaMemcpyDeviceToHost), "c");
                    bad += std::memcmp(gkc.data(), ekc.data(), kvw) != 0;
                    bad += std::memcmp(gks.data(), eks.data(), srow) != 0;
                    bad += std::memcmp(gvc.data(), evc.data(), kvw) != 0;
                    bad += std::memcmp(gvs.data(), evs.data(), srow) != 0;
                    checked += 4;
                }
            }
            cudaFree(d_kf); cudaFree(d_vf); cudaFree(kc); cudaFree(vc); cudaFree(ks); cudaFree(vs);
            cudaFree(rkc); cudaFree(rvc); cudaFree(rks); cudaFree(rvs); cudaFree(rvq4);
            if (d_at) cudaFree(d_at);
            cudaFree(tbl_kc); cudaFree(tbl_ks); cudaFree(tbl_vq);
            for (int c = 0; c < 2; ++c) { cudaFreeHost(h_kc_ch[c]); cudaFreeHost(h_ks_ch[c]); cudaFreeHost(h_vq_ch[c]); }
        }
    }
    if (bad != 0) { std::fprintf(stderr, "FAIL hk_k8v4_store: %d of %d checks differ\n", bad, checked); std::exit(1); }
    std::printf("PASS hk_k8v4_store (%d checks 0-bit exact: kvw 512/1024/2560, null host, adversarial, chunk wrap)\n", checked);
#else
    (void) rng;
#endif
}

// Multi-segment batch KV scatter store (q4_kv_store_seg with kQsaSegK8V4) + q4_seg_attend(..., kQsaSegQ8_0, ...).
void test_k8v4_seg_store(std::mt19937& rng) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int n_seq = 3, n_head = 16, n_kv = 2, dim = 256, max_ctx = 64, R = 6;
    const int kvw = n_kv * dim, nb = kvw / 32;
    const float scale = 1.0f / std::sqrt((float) dim);

    // Pre-populate history [0..32) across 3 slots, then scatter R=6 rows across slots [0, 0, 1, 2, 2, 1].
    // Slot 1 has pfx_len = 8: row 2 targets pos=5 (< pfx_len, must skip), row 5 targets pos=12 (lpos=4).
    const int hist_len = 32;
    auto init_k = rand_vec((size_t) n_seq * hist_len * kvw, rng, 0.8f);
    auto init_v = rand_vec((size_t) n_seq * hist_len * kvw, rng, 0.8f);
    auto step_k = rand_vec((size_t) R * kvw, rng, 1.1f);
    auto step_v = rand_vec((size_t) R * kvw, rng, 1.1f);

    float *d_init_k, *d_init_v, *d_step_k, *d_step_v;
    ck(cudaMalloc(&d_init_k, init_k.size() * 4), "m"); ck(cudaMemcpy(d_init_k, init_k.data(), init_k.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMalloc(&d_init_v, init_v.size() * 4), "m"); ck(cudaMemcpy(d_init_v, init_v.data(), init_v.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMalloc(&d_step_k, step_k.size() * 4), "m"); ck(cudaMemcpy(d_step_k, step_k.data(), step_k.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMalloc(&d_step_v, step_v.size() * 4), "m"); ck(cudaMemcpy(d_step_v, step_v.data(), step_v.size() * 4, cudaMemcpyHostToDevice), "c");

    QsaSegRowMap rm{};
    const uint8_t sids[R] = {0, 0, 1, 2, 2, 1};
    const long long pos_v[R] = {32, 33, 5, 32, 33, 12};
    std::vector<long long> h_at(2 * R);
    for (int r = 0; r < R; ++r) {
        rm.slot[r] = sids[r];
        h_at[2 * r] = pos_v[r];
        h_at[2 * r + 1] = pos_v[r];
    }
    long long* d_at;
    ck(cudaMalloc(&d_at, h_at.size() * sizeof(long long)), "m");
    ck(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(long long), cudaMemcpyHostToDevice), "c");
    QsaSegRowMap* d_rm;
    ck(cudaMalloc(&d_rm, sizeof(QsaSegRowMap)), "m");
    ck(cudaMemcpy(d_rm, &rm, sizeof(QsaSegRowMap), cudaMemcpyHostToDevice), "c");

    int bad = 0;
    for (const bool indirect : {false, true}) {
        int8_t *kc_seg[n_seq], *vc_seg[n_seq], *kc_ref[n_seq], *vc_ref[n_seq];
        uint16_t *ks_seg[n_seq], *vs_seg[n_seq], *ks_ref[n_seq], *vs_ref[n_seq];
        QsaSegSlot h_slots[n_seq]{};
        for (int s = 0; s < n_seq; ++s) {
            ck(cudaMalloc(&kc_seg[s], (size_t) max_ctx * kvw), "m"); ck(cudaMemset(kc_seg[s], 0x22, (size_t) max_ctx * kvw), "z");
            ck(cudaMalloc(&vc_seg[s], (size_t) max_ctx * kvw), "m"); ck(cudaMemset(vc_seg[s], 0x22, (size_t) max_ctx * kvw), "z");
            ck(cudaMalloc(&ks_seg[s], (size_t) max_ctx * nb * 2), "m"); ck(cudaMemset(ks_seg[s], 0x22, (size_t) max_ctx * nb * 2), "z");
            ck(cudaMalloc(&vs_seg[s], (size_t) max_ctx * nb * 2), "m"); ck(cudaMemset(vs_seg[s], 0x22, (size_t) max_ctx * nb * 2), "z");
            ck(cudaMalloc(&kc_ref[s], (size_t) max_ctx * kvw), "m"); ck(cudaMemset(kc_ref[s], 0x22, (size_t) max_ctx * kvw), "z");
            ck(cudaMalloc(&vc_ref[s], (size_t) max_ctx * kvw), "m"); ck(cudaMemset(vc_ref[s], 0x22, (size_t) max_ctx * kvw), "z");
            ck(cudaMalloc(&ks_ref[s], (size_t) max_ctx * nb * 2), "m"); ck(cudaMemset(ks_ref[s], 0x22, (size_t) max_ctx * nb * 2), "z");
            ck(cudaMalloc(&vs_ref[s], (size_t) max_ctx * nb * 2), "m"); ck(cudaMemset(vs_ref[s], 0x22, (size_t) max_ctx * nb * 2), "z");

            store_q8(d_init_k + (size_t) s * hist_len * kvw, kc_seg[s], ks_seg[s], kvw, 0, hist_len, nullptr);
            q4_store_q4_to_q8(d_init_v + (size_t) s * hist_len * kvw, vc_seg[s], vs_seg[s], kvw, 0, hist_len, nullptr);
            ck(cudaMemcpy(kc_ref[s], kc_seg[s], (size_t) max_ctx * kvw, cudaMemcpyDeviceToDevice), "c");
            ck(cudaMemcpy(vc_ref[s], vc_seg[s], (size_t) max_ctx * kvw, cudaMemcpyDeviceToDevice), "c");
            ck(cudaMemcpy(ks_ref[s], ks_seg[s], (size_t) max_ctx * nb * 2, cudaMemcpyDeviceToDevice), "c");
            ck(cudaMemcpy(vs_ref[s], vs_seg[s], (size_t) max_ctx * nb * 2, cudaMemcpyDeviceToDevice), "c");

            h_slots[s].k_primary = kc_seg[s];
            h_slots[s].v_primary = vc_seg[s];
            h_slots[s].k_aux = ks_seg[s];
            h_slots[s].v_aux = vs_seg[s];
            h_slots[s].pfx_len = (s == 1) ? 8 : 0;
        }
        QsaSegSlot* d_slots;
        ck(cudaMalloc(&d_slots, sizeof(h_slots)), "m");
        ck(cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice), "c");

        const QsaSegRowMap zero_rm{};
        q4_kv_store_seg(d_step_k, d_step_v, d_slots, indirect ? zero_rm : rm, d_at, kQsaSegK8V4, n_kv, dim, 0, R,
                        nullptr, indirect ? d_rm : nullptr);

        // Reference per-row store using store_q8_at + q4_store_q4_to_q8_at (skipping pos < pfx_len).
        long long* d_pos_tmp;
        ck(cudaMalloc(&d_pos_tmp, 8), "m");
        for (int r = 0; r < R; ++r) {
            const int s = sids[r];
            const long long pfx = (s == 1) ? 8 : 0;
            if (pos_v[r] < pfx) continue;
            const long long lpos = pos_v[r] - pfx;
            ck(cudaMemcpy(d_pos_tmp, &lpos, 8, cudaMemcpyHostToDevice), "c");
            store_q8_at(d_step_k + (size_t) r * kvw, kc_ref[s], ks_ref[s], kvw, d_pos_tmp, 1, 0, nullptr);
            q4_store_q4_to_q8_at(d_step_v + (size_t) r * kvw, vc_ref[s], vs_ref[s], kvw, d_pos_tmp, 1, 0, nullptr);
        }
        ck(cudaDeviceSynchronize(), "k8v4 seg store");

        std::vector<uint8_t> a_c((size_t) max_ctx * kvw), b_c((size_t) max_ctx * kvw);
        std::vector<uint8_t> a_s((size_t) max_ctx * nb * 2), b_s((size_t) max_ctx * nb * 2);
        for (int s = 0; s < n_seq; ++s) {
            ck(cudaMemcpy(a_c.data(), kc_seg[s], a_c.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(b_c.data(), kc_ref[s], b_c.size(), cudaMemcpyDeviceToHost), "c");
            bad += std::memcmp(a_c.data(), b_c.data(), a_c.size()) != 0;
            ck(cudaMemcpy(a_c.data(), vc_seg[s], a_c.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(b_c.data(), vc_ref[s], b_c.size(), cudaMemcpyDeviceToHost), "c");
            bad += std::memcmp(a_c.data(), b_c.data(), a_c.size()) != 0;
            ck(cudaMemcpy(a_s.data(), ks_seg[s], a_s.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(b_s.data(), ks_ref[s], b_s.size(), cudaMemcpyDeviceToHost), "c");
            bad += std::memcmp(a_s.data(), b_s.data(), a_s.size()) != 0;
            ck(cudaMemcpy(a_s.data(), vs_seg[s], a_s.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(b_s.data(), vs_ref[s], b_s.size(), cudaMemcpyDeviceToHost), "c");
            bad += std::memcmp(a_s.data(), b_s.data(), a_s.size()) != 0;
        }

        // Verify q4_seg_attend(..., kQsaSegQ8_0, ...) on non-prefix slots [0, 0, 2, 2] matches per-slot attend!
        const int R_att = 4;
        QsaSegRowMap rm_att{};
        const uint8_t att_sids[R_att] = {0, 0, 2, 2};
        const long long att_pos[R_att] = {32, 33, 32, 33};
        std::vector<long long> h_at_att(2 * R_att);
        for (int r = 0; r < R_att; ++r) {
            rm_att.slot[r] = att_sids[r];
            h_at_att[2 * r] = att_pos[r];
            h_at_att[2 * r + 1] = att_pos[r];
        }
        auto q_att = rand_vec((size_t) R_att * n_head * dim, rng, 0.5f);
        float *d_q, *d_out_seg, *d_out_ref, *d_part;
        long long* d_at_att;
        QsaSegRowMap* d_rm_att;
        const size_t part_floats = 1u << 20;
        ck(cudaMalloc(&d_q, q_att.size() * 4), "m"); ck(cudaMemcpy(d_q, q_att.data(), q_att.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMalloc(&d_out_seg, q_att.size() * 4), "m"); ck(cudaMalloc(&d_out_ref, q_att.size() * 4), "m");
        ck(cudaMalloc(&d_part, part_floats * 4), "m");
        ck(cudaMalloc(&d_at_att, h_at_att.size() * sizeof(long long)), "m");
        ck(cudaMemcpy(d_at_att, h_at_att.data(), h_at_att.size() * sizeof(long long), cudaMemcpyHostToDevice), "c");
        ck(cudaMalloc(&d_rm_att, sizeof(QsaSegRowMap)), "m");
        ck(cudaMemcpy(d_rm_att, &rm_att, sizeof(QsaSegRowMap), cudaMemcpyHostToDevice), "c");

        const bool ok_seg = q4_seg_attend(d_q, d_slots, indirect ? zero_rm : rm_att, d_at_att,
                                          nullptr, 0, nullptr, d_out_seg, d_part, part_floats, kQsaSegQ8_0,
                                          /*sparse=*/false, 34, dim, n_head, n_kv, 0, R_att, scale, nullptr,
                                          nullptr, nullptr, indirect ? d_rm_att : nullptr);
        if (!ok_seg) {
            std::fprintf(stderr, "FAIL k8v4_seg_store: q4_seg_attend returned false (indirect=%d)\n", int(indirect));
            std::exit(1);
        }
        const size_t hq = (size_t) n_head * dim;
        for (int r = 0; r < R_att; ++r) {
            const int s = att_sids[r];
            attend(d_q + (size_t) r * hq, nullptr, nullptr, att_pos[r], 1, d_part, 1, d_out_ref + (size_t) r * hq,
                   dim, n_head, n_kv, scale, nullptr, 0, 0, false, nullptr, 0, part_floats,
                   Kvq8{kc_ref[s], ks_ref[s]}, Kvq8{vc_ref[s], vs_ref[s]});
        }
        ck(cudaDeviceSynchronize(), "k8v4 seg attend");
        std::vector<float> o_seg(q_att.size()), o_ref(q_att.size());
        ck(cudaMemcpy(o_seg.data(), d_out_seg, o_seg.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        const float md = max_diff(o_seg, o_ref);
        if (md >= 1e-4f) {
            std::fprintf(stderr, "FAIL k8v4_seg_store attend (indirect=%d): max_diff=%.3e\n", int(indirect), md);
            std::exit(1);
        }

        // Also verify sparse QSA path: q4_seg_attend(..., kQsaSegQ8_0, sparse=true, ...) vs per-slot q4_qsa_attend.
        {
            const int sel_cap = 24;
            const std::vector<int32_t> h_cnt = {12, 16, 10, 18};
            std::vector<int32_t> h_sel((size_t) R_att * sel_cap, -1);
            for (int r = 0; r < R_att; ++r) {
                const int m = h_cnt[(size_t) r];
                for (int j = 0; j < m - 1; ++j) h_sel[(size_t) r * sel_cap + j] = j * 2;
                h_sel[(size_t) r * sel_cap + (m - 1)] = (int32_t) att_pos[r];   // includes newly scattered k8v4 row
            }
            int32_t *d_sel = nullptr, *d_cnt = nullptr;
            ck(cudaMalloc(&d_sel, h_sel.size() * 4), "m");
            ck(cudaMalloc(&d_cnt, h_cnt.size() * 4), "m");
            ck(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * 4, cudaMemcpyHostToDevice), "c");

            const bool ok_seg_sp = q4_seg_attend(d_q, d_slots, indirect ? zero_rm : rm_att, d_at_att,
                                                 d_sel, sel_cap, d_cnt, d_out_seg, d_part, part_floats, kQsaSegQ8_0,
                                                 /*sparse=*/true, sel_cap, dim, n_head, n_kv, 0, R_att, scale, nullptr,
                                                 nullptr, nullptr, indirect ? d_rm_att : nullptr);
            if (!ok_seg_sp) {
                std::fprintf(stderr, "FAIL k8v4_seg_store: sparse q4_seg_attend returned false (indirect=%d)\n",
                             int(indirect));
                std::exit(1);
            }
            for (int r = 0; r < R_att; ++r) {
                const int s = att_sids[r];
                q4_qsa_attend(d_q + (size_t) r * hq, nullptr, nullptr, Kvq8{kc_ref[s], ks_ref[s]},
                              Kvq8{vc_ref[s], vs_ref[s]}, d_sel + (size_t) r * sel_cap, sel_cap, d_cnt + r,
                              d_out_ref + (size_t) r * hq, d_part, part_floats, dim, n_head, n_kv, 1, scale, 0,
                              nullptr);
            }
            ck(cudaDeviceSynchronize(), "k8v4 seg attend sparse");
            ck(cudaMemcpy(o_seg.data(), d_out_seg, o_seg.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
            const float md_sp = max_diff(o_seg, o_ref);
            if (md_sp >= 1e-4f) {
                std::fprintf(stderr, "FAIL k8v4_seg_store sparse attend (indirect=%d): max_diff=%.3e\n",
                             int(indirect), md_sp);
                std::exit(1);
            }
            cudaFree(d_sel); cudaFree(d_cnt);
        }

        cudaFree(d_q); cudaFree(d_out_seg); cudaFree(d_out_ref); cudaFree(d_part);
        cudaFree(d_at_att); cudaFree(d_rm_att); cudaFree(d_pos_tmp); cudaFree(d_slots);
        for (int s = 0; s < n_seq; ++s) {
            cudaFree(kc_seg[s]); cudaFree(vc_seg[s]); cudaFree(ks_seg[s]); cudaFree(vs_seg[s]);
            cudaFree(kc_ref[s]); cudaFree(vc_ref[s]); cudaFree(ks_ref[s]); cudaFree(vs_ref[s]);
        }
    }
    cudaFree(d_init_k); cudaFree(d_init_v); cudaFree(d_step_k); cudaFree(d_step_v);
    cudaFree(d_at); cudaFree(d_rm);
    if (bad != 0) { std::fprintf(stderr, "FAIL k8v4_seg_store: %d buffer mismatches\n", bad); std::exit(1); }
    std::printf("PASS k8v4_seg_store (direct + indirect row_map, pfx_len skip, 0-bit KV exact, dense+sparse q4_seg_attend parity)\n");
#else
    (void) rng;
#endif
}

// The fused v3 kernel's gate epilogue against the same attention followed by a separate sigmoid gate, on a plain cache (no block
// cache involved).  Whether they are the same bits is a property of that default-on switch, which is why the engine-level parity
// checks roll it back; the cache's kernels (hk_translate_bits) match a full cache's bits with the switch either way.
void test_qsa_v3_gate_epilogue(std::mt19937& rng) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2056, rows = 1, n_cells = 12000;
    const size_t kvw = (size_t) n_kv * dim, hq = (size_t) n_head * dim;
    for (int fmt = 1; fmt < 3; ++fmt) {   // fp16, nvfp4
        std::vector<uint8_t> hk(fmt == 1 ? n_cells * kvw * 2 : n_cells * kv_nvfp4_bytes_per_row(n_kv, dim)), hv(hk.size());
        for (int p = 0; p < 2; ++p) {
            auto x = rand_vec((size_t) n_cells * kvw, rng, 0.5f);
            std::vector<uint8_t>& dst = p == 0 ? hk : hv;
            if (fmt == 1) {
                for (size_t i = 0; i < x.size(); ++i) { const __half h = __float2half(x[i]); std::memcpy(dst.data() + 2 * i, &h, 2); }
            } else {
                const size_t rb = kv_nvfp4_bytes_per_row(n_kv, dim), hb = kv_nvfp4_bytes_per_head(dim);
                for (int c = 0; c < n_cells; ++c)
                    for (int h = 0; h < n_kv; ++h)
                        kv_nvfp4_quantize_head_host(x.data() + (size_t) c * kvw + (size_t) h * dim, dim, dst.data() + (size_t) c * rb + (size_t) h * hb);
            }
        }
        uint8_t *dk, *dv; float *dq, *dqg, *d_fused, *d_plain, *d_part; int32_t *d_sel, *d_cnt;
        ck(cudaMalloc(&dk, hk.size()), "m"); ck(cudaMalloc(&dv, hv.size()), "m");
        ck(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "c"); ck(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "c");
        const size_t part_floats = (size_t) 8 << 20;
        ck(cudaMalloc(&dq, rows * hq * 4), "m"); ck(cudaMalloc(&dqg, rows * 2 * hq * 4), "m");
        ck(cudaMalloc(&d_fused, rows * hq * 4), "m"); ck(cudaMalloc(&d_plain, rows * hq * 4), "m"); ck(cudaMalloc(&d_part, part_floats * 4), "m");
        ck(cudaMalloc(&d_sel, (size_t) rows * sel_cap * 4), "m"); ck(cudaMalloc(&d_cnt, rows * 4), "m");
        int checked = 0, differ = 0; double maxrel = 0;
        for (int step = 0; step < 24; ++step) {
            auto q = rand_vec(rows * hq, rng, 0.5f);
            auto qg = rand_vec(rows * 2 * hq, rng, 1.0f);
            std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt(rows, 0);
            for (int j = 0; j < 2048; ++j) sel[j] = (int32_t) (rng() % n_cells);
            cnt[0] = 2048;
            ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c"); ck(cudaMemcpy(dqg, qg.data(), qg.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "c"); ck(cudaMemcpy(d_cnt, cnt.data(), 4, cudaMemcpyHostToDevice), "c");
            const float scale = 1.0f / std::sqrt((float) dim);
            const uint16_t* kf = fmt == 1 ? (const uint16_t*) dk : nullptr;
            const uint16_t* vf = fmt == 1 ? (const uint16_t*) dv : nullptr;
            const bool ok = q4_qsa_attend_v3(dq, kf, vf, Kvq8{}, Kvq8{}, fmt == 2 ? dk : nullptr, fmt == 2 ? dv : nullptr, d_sel, sel_cap, d_cnt,
                                             d_fused, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, dqg, nullptr);
            if (!ok) { std::printf("SKIP qsa_v3_gate_epilogue (v3 not available on this device)\n"); return; }
            if (fmt == 1)
                q4_qsa_attend(dq, kf, vf, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_plain, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
            else
                q4_qsa_attend_nvfp4(dq, dk, dv, d_sel, sel_cap, d_cnt, d_plain, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
            mul_sigmoid(d_plain, dqg + dim, dim, rows * n_head, 2 * dim, false, nullptr);
            ck(cudaDeviceSynchronize(), "gate epilogue");
            std::vector<float> a(rows * hq), b(rows * hq);
            ck(cudaMemcpy(a.data(), d_fused, a.size() * 4, cudaMemcpyDeviceToHost), "c"); ck(cudaMemcpy(b.data(), d_plain, b.size() * 4, cudaMemcpyDeviceToHost), "c");
            for (size_t i = 0; i < a.size(); ++i, ++checked) {
                differ += std::memcmp(&a[i], &b[i], 4) != 0;
                maxrel = std::max(maxrel, (double) std::fabs(a[i] - b[i]) / (std::fabs((double) b[i]) + 1e-6));
            }
        }
        cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dqg); cudaFree(d_fused); cudaFree(d_plain); cudaFree(d_part); cudaFree(d_sel); cudaFree(d_cnt);
        std::printf("INFO qsa_v3_gate_epilogue (%s): fused gate vs separate gate: %d of %d outputs differ in the last bits (max relative %.2g)\n",
                    fmt == 1 ? "fp16" : "nvfp4", differ, checked, maxrel);
        if (maxrel > 1e-3) { std::fprintf(stderr, "FAIL qsa_v3_gate_epilogue: the fused and separate gates differ by more than rounding\n"); std::exit(1); }
    }
#else
    (void) rng;
#endif
}

void test_gdn_sigmoid(std::mt19937& rng) {
    // Verify gdn_step_sigmoid uses sigmoid(z) rather than silu(z) by comparing against gdn_step * 1/z!
    const int dim = 128, n_head = 4, k_heads = 2, rows = 3;
    const size_t row_n = (size_t) (2 * k_heads + n_head) * dim;
    auto qkv0 = rand_vec(rows * row_n, rng, 0.5f);
    auto alpha0 = rand_vec(rows * n_head, rng, 0.5f);
    auto beta0 = rand_vec(rows * n_head, rng, 0.5f);
    auto dt = rand_vec(n_head, rng, 0.2f);
    auto a = rand_vec(n_head, rng, 0.2f);
    for (float& x : a) x = -std::fabs(x) - 0.1f;
    auto z = rand_vec(rows * n_head * dim, rng, 1.5f);
    for (float& x : z) if (std::fabs(x) < 0.25f) x = 0.5f;
    auto onorm = rand_vec(dim, rng, 1.0f);

    float *dq, *da, *db, *ddt, *da_p, *ds, *dz, *dn, *do1, *do2;
    ck(cudaMalloc(&dq, qkv0.size() * 4), "m"); ck(cudaMalloc(&da, alpha0.size() * 4), "m");
    ck(cudaMalloc(&db, beta0.size() * 4), "m"); ck(cudaMalloc(&ddt, dt.size() * 4), "m");
    ck(cudaMalloc(&da_p, a.size() * 4), "m"); ck(cudaMalloc(&ds, n_head * dim * dim * 4), "m");
    ck(cudaMalloc(&dz, z.size() * 4), "m"); ck(cudaMalloc(&dn, onorm.size() * 4), "m");
    ck(cudaMalloc(&do1, z.size() * 4), "m"); ck(cudaMalloc(&do2, z.size() * 4), "m");
    ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da_p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dn, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "c");

    // Run silu (stock gdn_step)
    ck(cudaMemcpy(dq, qkv0.data(), qkv0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da, alpha0.data(), alpha0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(db, beta0.data(), beta0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(ds, 0, n_head * dim * dim * 4), "z");
    gdn_step(dq, da, db, ddt, da_p, ds, dz, dn, do1, dim, n_head, k_heads, rows, 1e-6f, nullptr);

    // Run sigmoid (gdn_step_sigmoid)
    ck(cudaMemcpy(dq, qkv0.data(), qkv0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da, alpha0.data(), alpha0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(db, beta0.data(), beta0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(ds, 0, n_head * dim * dim * 4), "z");
    gdn_step_sigmoid(dq, da, db, ddt, da_p, ds, dz, dn, do2, dim, n_head, k_heads, rows, 1e-6f, nullptr);

    std::vector<float> o_silu(z.size()), o_sig(z.size());
    ck(cudaMemcpy(o_silu.data(), do1, z.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_sig.data(), do2, z.size() * 4, cudaMemcpyDeviceToHost), "c");
    float md = 0.f;
    for (size_t i = 0; i < z.size(); ++i) md = std::max(md, std::fabs(o_sig[i] * z[i] - o_silu[i]));
    if (md > 1e-5f) {
        std::fprintf(stderr, "FAIL gdn_step_sigmoid: diff=%.2e\n", md);
        std::exit(1);
    }
    cudaFree(dq); cudaFree(da); cudaFree(db); cudaFree(ddt); cudaFree(da_p);
    cudaFree(ds); cudaFree(dz); cudaFree(dn); cudaFree(do1); cudaFree(do2);
    std::printf("PASS gdn_step_sigmoid (exact sigmoid(z) vs silu(z)/z)\n");
}

void test_gdn_decode_fused(std::mt19937& rng, cudaStream_t st) {
    // Verify q4_gdn_decode_fused matches unfused q4_split_2d + conv4_silu + gdn_step_sigmoid + Q8_1 quant
    // across outputs, updated conv history, updated recurrent state, window snapshots, and Q8_1 bytes.
    const int s_dim = 128, v_heads = 4, k_heads = 2, rows = 4;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_stride = conv_dim + d_inner;
    const size_t past_n = (size_t) conv_dim * 3;
    const size_t state_n = (size_t) v_heads * s_dim * s_dim;
    const size_t rec_stride = past_n + state_n;
    const unsigned snaps = (1u << 0) | (1u << 2);   // 2 snapshots: after row 0 and row 2
    const float eps = 1e-6f;

    auto qg0 = rand_vec((size_t) rows * qg_stride, rng, 0.5f);
    auto ba0 = rand_vec((size_t) rows * 2 * v_heads, rng, 0.5f);
    auto conv_w = rand_vec((size_t) conv_dim * 4, rng, 0.4f);
    auto past0 = rand_vec(past_n, rng, 0.3f);
    auto state0 = rand_vec(state_n, rng, 0.2f);
    auto dt = rand_vec(v_heads, rng, 0.2f);
    auto a = rand_vec(v_heads, rng, 0.2f);
    for (float& x : a) x = -std::fabs(x) - 0.1f;
    auto onorm = rand_vec(s_dim, rng, 1.0f);

    const size_t q8_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(d_inner);
    float *dqg, *dba, *dcw, *ddt, *da_p, *don;
    float *dp_ref, *ds_ref, *dproj, *dz, *dqkv_ref, *da_ref, *db_ref, *do_ref, *dsnap_ref;
    float *dp_fus, *ds_fus, *dqkv_fus, *da_fus, *db_fus, *do_fus, *dsnap_fus;
    uint8_t *dq8_ref, *dq8_fus;
    ck(cudaMalloc(&dqg, qg0.size() * 4), "m"); ck(cudaMalloc(&dba, ba0.size() * 4), "m");
    ck(cudaMalloc(&dcw, conv_w.size() * 4), "m"); ck(cudaMalloc(&ddt, dt.size() * 4), "m");
    ck(cudaMalloc(&da_p, a.size() * 4), "m"); ck(cudaMalloc(&don, onorm.size() * 4), "m");
    ck(cudaMalloc(&dp_ref, past_n * 4), "m"); ck(cudaMalloc(&ds_ref, state_n * 4), "m");
    ck(cudaMalloc(&dproj, (size_t) rows * conv_dim * 4), "m"); ck(cudaMalloc(&dz, (size_t) rows * d_inner * 4), "m");
    ck(cudaMalloc(&dqkv_ref, (size_t) rows * conv_dim * 4), "m");
    ck(cudaMalloc(&da_ref, (size_t) rows * v_heads * 4), "m"); ck(cudaMalloc(&db_ref, (size_t) rows * v_heads * 4), "m");
    ck(cudaMalloc(&do_ref, (size_t) rows * d_inner * 4), "m"); ck(cudaMalloc(&dsnap_ref, 2 * rec_stride * 4), "m");
    ck(cudaMalloc(&dp_fus, past_n * 4), "m"); ck(cudaMalloc(&ds_fus, state_n * 4), "m");
    ck(cudaMalloc(&dqkv_fus, (size_t) rows * conv_dim * 4), "m");
    ck(cudaMalloc(&da_fus, (size_t) rows * v_heads * 4), "m"); ck(cudaMalloc(&db_fus, (size_t) rows * v_heads * 4), "m");
    ck(cudaMalloc(&do_fus, (size_t) rows * d_inner * 4), "m"); ck(cudaMalloc(&dsnap_fus, 2 * rec_stride * 4), "m");
    ck(cudaMalloc(&dq8_ref, q8_bytes), "m"); ck(cudaMalloc(&dq8_fus, q8_bytes), "m");

    ck(cudaMemcpy(dqg, qg0.data(), qg0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dba, ba0.data(), ba0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dcw, conv_w.data(), conv_w.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da_p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(don, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dp_ref, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ds_ref, state0.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dp_fus, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ds_fus, state0.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(dsnap_ref, 0, 2 * rec_stride * 4), "z");
    ck(cudaMemset(dsnap_fus, 0, 2 * rec_stride * 4), "z");

    // Unfused reference
    q4_split_2d(dqg, dproj, dz, conv_dim, d_inner, rows, st);
    q4_split_2d(dba, db_ref, da_ref, v_heads, v_heads, rows, st);
    conv4_silu(dproj, dp_ref, dcw, dqkv_ref, conv_dim, rows, st, dsnap_ref, rec_stride, snaps);
    gdn_step_sigmoid(dqkv_ref, da_ref, db_ref, ddt, da_p, ds_ref, dz, don, do_ref,
                     s_dim, v_heads, k_heads, rows, eps, st, dsnap_ref + past_n, rec_stride, snaps);
    strata::kernels::native_quantize_q8_1(do_ref, dq8_ref, d_inner, rows, st);

    // Fused decode path
    q4_gdn_decode_fused(dqg, dba, dcw, dp_fus, dqkv_fus, da_fus, db_fus, ddt, da_p, ds_fus, don,
                        do_fus, dq8_fus, s_dim, v_heads, k_heads, rows, eps, st,
                        dsnap_fus, dsnap_fus + past_n, rec_stride, snaps);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> o_ref((size_t) rows * d_inner), o_fus((size_t) rows * d_inner);
    std::vector<float> p_ref(past_n), p_fus(past_n), s_ref(state_n), s_fus(state_n);
    std::vector<float> sn_ref(2 * rec_stride), sn_fus(2 * rec_stride);
    std::vector<uint8_t> q8_ref(q8_bytes), q8_fus(q8_bytes);
    ck(cudaMemcpy(o_ref.data(), do_ref, o_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_fus.data(), do_fus, o_fus.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(p_ref.data(), dp_ref, past_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(p_fus.data(), dp_fus, past_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_ref.data(), ds_ref, state_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_fus.data(), ds_fus, state_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sn_ref.data(), dsnap_ref, sn_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sn_fus.data(), dsnap_fus, sn_fus.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(q8_ref.data(), dq8_ref, q8_bytes, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(q8_fus.data(), dq8_fus, q8_bytes, cudaMemcpyDeviceToHost), "c");

    if (max_diff(o_ref, o_fus) > 1e-5f || max_diff(p_ref, p_fus) > 0.f ||
        max_diff(s_ref, s_fus) > 1e-5f || max_diff(sn_ref, sn_fus) > 1e-5f) {
        std::fprintf(stderr, "FAIL gdn_decode_fused: out=%.2e past=%.2e state=%.2e snap=%.2e\n",
                     max_diff(o_ref, o_fus), max_diff(p_ref, p_fus), max_diff(s_ref, s_fus), max_diff(sn_ref, sn_fus));
        std::exit(1);
    }
    if (q8_ref != q8_fus) {
        // Allow at most +/-1 LSB code drift if float rounding differed by 1 ULP; verify closely.
        std::vector<uint8_t> q8_ref_from_fus(q8_bytes);
        strata::kernels::native_quantize_q8_1(do_fus, dq8_ref, d_inner, rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaMemcpy(q8_ref_from_fus.data(), dq8_ref, q8_bytes, cudaMemcpyDeviceToHost), "c");
        if (q8_ref_from_fus != q8_fus) {
            std::fprintf(stderr, "FAIL gdn_decode_fused: fused Q8_1 bytes != native_quantize_q8_1(out)\n");
            std::exit(1);
        }
    }

    cudaFree(dqg); cudaFree(dba); cudaFree(dcw); cudaFree(ddt); cudaFree(da_p); cudaFree(don);
    cudaFree(dp_ref); cudaFree(ds_ref); cudaFree(dproj); cudaFree(dz); cudaFree(dqkv_ref);
    cudaFree(da_ref); cudaFree(db_ref); cudaFree(do_ref); cudaFree(dsnap_ref);
    cudaFree(dp_fus); cudaFree(ds_fus); cudaFree(dqkv_fus); cudaFree(da_fus);
    cudaFree(db_fus); cudaFree(do_fus); cudaFree(dsnap_fus); cudaFree(dq8_ref); cudaFree(dq8_fus);
    std::printf("PASS gdn_decode_fused (conv+L2+gates+state+sigmoid+Q8_1+snaps parity)\n");
}

#if !defined(STRATA_GPU_METAL)
void test_gr_fused_gemv_and_swiglu(std::mt19937& rng, cudaStream_t st) {
    // 1. SwiGLU clamp + Q8_1 fusion (shared expert & routed experts)
    {
        const int n = 512, rows = 8;
        const float limit = 7.0f;
        auto g = rand_vec((size_t) rows * n, rng, 3.0f);
        auto u = rand_vec((size_t) rows * n, rng, 3.0f);
        std::vector<float> gu((size_t) rows * 2 * n);
        for (int r = 0; r < rows; ++r) {
            std::copy_n(g.data() + r * n, n, gu.data() + r * 2 * n);
            std::copy_n(u.data() + r * n, n, gu.data() + r * 2 * n + n);
        }
        const size_t qb = (size_t) rows * strata::kernels::native_q8_1_bytes(n);
        float *dg, *du, *dgu, *dh;
        void *dq_ref, *dq_sh, *dq_ro;
        ck(cudaMalloc(&dg, g.size() * 4), "m"); ck(cudaMalloc(&du, u.size() * 4), "m");
        ck(cudaMalloc(&dgu, gu.size() * 4), "m"); ck(cudaMalloc(&dh, g.size() * 4), "m");
        ck(cudaMalloc(&dq_ref, qb), "m"); ck(cudaMalloc(&dq_sh, qb), "m"); ck(cudaMalloc(&dq_ro, qb), "m");
        ck(cudaMemcpy(dg, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dgu, gu.data(), gu.size() * 4, cudaMemcpyHostToDevice), "c");
        swiglu_clamp(dg, du, dh, rows * n, limit, st);
        strata::kernels::native_quantize_q8_1(dh, dq_ref, rows * n, 1, st);
        q4_swiglu_clamp_q8_1(dg, du, dq_sh, n, rows, limit, st);
        swiglu_clamp_q8_rows(dgu, dq_ro, n, rows, limit, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> r0(qb), r1(qb), r2(qb);
        ck(cudaMemcpy(r0.data(), dq_ref, qb, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(r1.data(), dq_sh, qb, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(r2.data(), dq_ro, qb, cudaMemcpyDeviceToHost), "c");
        if (r0 != r1 || r0 != r2) {
            std::fprintf(stderr, "FAIL swiglu_clamp_q8: sh_eq=%d ro_eq=%d\n", (int)(r0 == r1), (int)(r0 == r2));
            std::exit(1);
        }
        cudaFree(dg); cudaFree(du); cudaFree(dgu); cudaFree(dh);
        cudaFree(dq_ref); cudaFree(dq_sh); cudaFree(dq_ro);
    }

    // Synthetic quantized weight builders (valid Q8_0, Q6_K, BF16 blocks)
    auto make_q8_0 = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 32);
        std::vector<uint8_t> buf(nb * 34);
        std::uniform_int_distribution<int> qd(-120, 120);
        std::uniform_real_distribution<float> sd(0.01f, 0.05f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 34;
            __half h = __float2half(sd(rng));
            std::memcpy(p, &h, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) qd(rng);
        }
        return buf;
    };
    auto make_q6_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 210);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_int_distribution<int> scd(-20, 20);
        std::uniform_real_distribution<float> sd(0.005f, 0.02f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 210;
            for (int i = 0; i < 192; ++i) p[i] = (uint8_t) bd(rng);
            for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) (int8_t) scd(rng);
            __half h = __float2half(sd(rng));
            std::memcpy(p + 208, &h, 2);
        }
        return buf;
    };
    auto make_bf16 = [&](int n_in, int n_out) {
        auto f = rand_vec((size_t) n_in * (size_t) n_out, rng, 0.25f);
        std::vector<uint16_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &f[i], 4);
            out[i] = (uint16_t) (u >> 16);
        }
        return out;
    };

    // 2. Fused GR down(+inject) + SiLU + Q8_1 & Fused GR up + gate_mean + Q8_1 across hc_lr=256/320 & rows=1,3,8
    const int n_embd = 256, hc = 4, hc_dim = hc * n_embd;
    unsigned* d_cnt = nullptr;
    ck(cudaMalloc(&d_cnt, 64 * sizeof(unsigned)), "m");
    ck(cudaMemset(d_cnt, 0, 64 * sizeof(unsigned)), "z");

    for (int hc_lr : {256, 320}) {
        for (int rows : {1, 3, 8}) {
            auto xn = rand_vec((size_t) rows * hc_dim, rng, 0.8f);
            float *d_xn, *d_li, *d_lo_ref, *d_lo_fus, *d_inj_ref, *d_inj_fus;
            float *d_gate, *d_mix_ref, *d_mix_fus;
            void *d_xnq, *d_loq_ref, *d_loq_fus, *d_mixq_ref, *d_mixq_fus;
            const size_t xnq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
            const size_t loq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_lr);
            const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);

            ck(cudaMalloc(&d_xn, xn.size() * 4), "m");
            ck(cudaMalloc(&d_li, (size_t) rows * (hc_lr + hc) * 4), "m");
            ck(cudaMalloc(&d_lo_ref, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_lo_fus, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_inj_ref, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_inj_fus, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_gate, (size_t) rows * hc_dim * 4), "m");
            ck(cudaMalloc(&d_mix_ref, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_mix_fus, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_xnq, xnq_b), "m");
            ck(cudaMalloc(&d_loq_ref, loq_b), "m");
            ck(cudaMalloc(&d_loq_fus, loq_b), "m");
            ck(cudaMalloc(&d_mixq_ref, mxq_b), "m");
            ck(cudaMalloc(&d_mixq_fus, mxq_b), "m");
            ck(cudaMemcpy(d_xn, xn.data(), xn.size() * 4, cudaMemcpyHostToDevice), "c");
            strata::kernels::native_quantize_q8_1(d_xn, d_xnq, hc_dim, rows, st);

            // Test down_inject: Q8_0 (8), Q6_K (14), BF16 (30)
            for (int wt : {8, 14, 30}) {
                const int n_out = hc_lr + hc;
                void* dw = nullptr;
                if (wt == 8) {
                    auto b = make_q8_0(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 14) {
                    auto b = make_q6_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else {
                    auto b = make_bf16(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size() * 2), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_xn, d_li, hc_dim, n_out, n_out, rows, st);
                }
                q4_gr_split_silu_quant(d_li, d_lo_ref, d_loq_ref, d_inj_ref, hc_lr, hc, rows, st);

                const bool ok = q4_gr_down_silu_quant(wt, dw, d_xnq, d_xn, d_lo_fus, d_loq_fus, d_inj_fus, d_cnt,
                                                      hc_dim, hc_lr, hc, true, rows, st);
                if (!ok) {
                    std::fprintf(stderr, "FAIL q4_gr_down_silu_quant returned false (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> lr((size_t) rows * hc_lr), lf((size_t) rows * hc_lr);
                std::vector<float> ir((size_t) rows * hc), ifu((size_t) rows * hc);
                std::vector<uint8_t> qr(loq_b), qf(loq_b);
                ck(cudaMemcpy(lr.data(), d_lo_ref, lr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(lf.data(), d_lo_fus, lf.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ir.data(), d_inj_ref, ir.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ifu.data(), d_inj_fus, ifu.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qr.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qf.data(), d_loq_fus, loq_b, cudaMemcpyDeviceToHost), "c");
                if (max_diff(lr, lf) > 2e-5f || max_diff(ir, ifu) > 2e-5f) {
                    std::fprintf(stderr, "FAIL gr_down (wt=%d hc_lr=%d rows=%d): lo=%.2e inj=%.2e\n",
                                 wt, hc_lr, rows, max_diff(lr, lf), max_diff(ir, ifu));
                    std::exit(1);
                }
                // Check fused Q8_1 matches native_quantize_q8_1(d_lo_fus) bitwise!
                strata::kernels::native_quantize_q8_1(d_lo_fus, d_loq_ref, hc_lr, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(qr.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                if (qr != qf) {
                    std::fprintf(stderr, "FAIL gr_down Q8_1 mismatch (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                cudaFree(dw);
            }

            // Test up + gate_mean + Q8_1: Q6_K (14, hc_lr=256 only), Q8_0 (8), BF16 (30)
            for (int wt : {14, 8, 30}) {
                if (wt == 14 && (hc_lr % 256) != 0) continue;
                void* dw = nullptr;
                if (wt == 14) {
                    auto b = make_q6_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_loq_fus, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 8) {
                    auto b = make_q8_0(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_loq_fus, d_gate, hc_lr, hc_dim, rows, st);
                } else {
                    auto b = make_bf16(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size() * 2), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_lo_fus, d_gate, hc_lr, hc_dim, hc_dim, rows, st);
                }
                q4_gr_gate_mean_quant(d_xn, d_gate, d_mix_ref, d_mixq_ref, n_embd, hc, rows, st);
                const bool ok = q4_gr_up_gate_mean_quant(wt, dw, d_loq_fus, d_lo_fus, d_xn, d_mix_fus, d_mixq_fus, d_cnt,
                                                         n_embd, hc, hc_lr, rows, st);
                if (!ok) {
                    std::fprintf(stderr, "FAIL q4_gr_up_gate_mean_quant returned false (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> mr((size_t) rows * n_embd), mf((size_t) rows * n_embd);
                std::vector<uint8_t> qr(mxq_b), qf(mxq_b);
                ck(cudaMemcpy(mr.data(), d_mix_ref, mr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(mf.data(), d_mix_fus, mf.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qf.data(), d_mixq_fus, mxq_b, cudaMemcpyDeviceToHost), "c");
                if (max_diff(mr, mf) > 2e-5f) {
                    std::fprintf(stderr, "FAIL gr_up (wt=%d hc_lr=%d rows=%d): mix=%.2e\n", wt, hc_lr, rows, max_diff(mr, mf));
                    std::exit(1);
                }
                strata::kernels::native_quantize_q8_1(d_mix_fus, d_mixq_ref, n_embd, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(qr.data(), d_mixq_ref, mxq_b, cudaMemcpyDeviceToHost), "c");
                if (qr != qf) {
                    std::fprintf(stderr, "FAIL gr_up Q8_1 mismatch (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                cudaFree(dw);
            }

            cudaFree(d_xn); cudaFree(d_li); cudaFree(d_lo_ref); cudaFree(d_lo_fus);
            cudaFree(d_inj_ref); cudaFree(d_inj_fus); cudaFree(d_gate);
            cudaFree(d_mix_ref); cudaFree(d_mix_fus); cudaFree(d_xnq);
            cudaFree(d_loq_ref); cudaFree(d_loq_fus); cudaFree(d_mixq_ref); cudaFree(d_mixq_fus);
        }
    }
    cudaFree(d_cnt);
    std::printf("PASS gr_fused_gemv_and_swiglu (Q8_0/Q6_K/BF16, hc_lr=256/320, rows=1/3/8 + bitwise Q8_1)\n");
}

void test_moe_combine_gr_write(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, hc = 4, n_used = 8, n_exp = 32, n_taps = 5;
    for (int rows : {1, 3, 8}) {
        for (bool use_scale : {false, true}) {
            for (bool use_tap : {false, true}) {
                const auto r0 = rand_vec((size_t) rows * hc * n_embd, rng, 0.5f);
                const auto fo0 = rand_vec((size_t) rows * n_embd, rng, 0.5f);
                const auto sg0 = rand_vec((size_t) rows, rng, 1.0f);
                const auto d0 = rand_vec((size_t) rows * n_used * n_embd, rng, 0.5f);
                const auto w0 = rand_vec((size_t) rows * n_used, rng, 0.5f);
                const auto sc0 = rand_vec((size_t) n_exp, rng, 1.0f);
                const auto inj0 = rand_vec((size_t) rows * hc, rng, 1.0f);
                std::vector<int32_t> ids0((size_t) rows * n_used);
                std::uniform_int_distribution<int32_t> id_dist(0, n_exp - 1);
                for (auto& id : ids0) id = id_dist(rng);

                float *dr_ref = nullptr, *dr_fus = nullptr, *dfo_ref = nullptr, *dfo_fus = nullptr;
                float *dsg = nullptr, *dd = nullptr, *dw_ref = nullptr, *dw_fus = nullptr;
                float *dsc = nullptr, *dinj = nullptr, *dtap_ref = nullptr, *dtap_fus = nullptr;
                int32_t* dids = nullptr;
                const size_t tap_stride = (size_t) n_taps * n_embd;
                ck(cudaMalloc(&dr_ref, r0.size() * 4), "m");
                ck(cudaMalloc(&dr_fus, r0.size() * 4), "m");
                ck(cudaMalloc(&dfo_ref, fo0.size() * 4), "m");
                ck(cudaMalloc(&dfo_fus, fo0.size() * 4), "m");
                ck(cudaMalloc(&dsg, sg0.size() * 4), "m");
                ck(cudaMalloc(&dd, d0.size() * 4), "m");
                ck(cudaMalloc(&dw_ref, w0.size() * 4), "m");
                ck(cudaMalloc(&dw_fus, w0.size() * 4), "m");
                ck(cudaMalloc(&dsc, sc0.size() * 4), "m");
                ck(cudaMalloc(&dinj, inj0.size() * 4), "m");
                ck(cudaMalloc(&dids, ids0.size() * 4), "m");
                ck(cudaMalloc(&dtap_ref, (size_t) rows * tap_stride * 4), "m");
                ck(cudaMalloc(&dtap_fus, (size_t) rows * tap_stride * 4), "m");
                ck(cudaMemset(dtap_ref, 0, (size_t) rows * tap_stride * 4), "z");
                ck(cudaMemset(dtap_fus, 0, (size_t) rows * tap_stride * 4), "z");

                ck(cudaMemcpy(dr_ref, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dr_fus, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dfo_ref, fo0.data(), fo0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dfo_fus, fo0.data(), fo0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dsg, sg0.data(), sg0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dd, d0.data(), d0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dw_ref, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dw_fus, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dsc, sc0.data(), sc0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dinj, inj0.data(), inj0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dids, ids0.data(), ids0.size() * 4, cudaMemcpyHostToDevice), "c");

                // Reference sequence: mul_sigmoid + expert_weights + moe_sum + q4_gr_write (+ CPU tap check)
                mul_sigmoid(dfo_ref, dsg, n_embd, rows, 1, true, st);
                if (use_scale) expert_weights(dw_ref, dsc, dids, rows * n_used, st);
                moe_sum(dd, dw_ref, dfo_ref, n_embd, n_used, rows, st);
                q4_gr_write(dr_ref, dfo_ref, dinj, n_embd, hc, rows, st);

                // Fused single kernel
                const int slot = 2;
                float* tap_ptr = use_tap ? (dtap_fus + (size_t) slot * n_embd) : nullptr;
                q4_moe_combine_gr_write(dr_fus, dfo_fus, dsg, dd, dw_fus, use_scale ? dsc : nullptr, dids, dinj,
                                        tap_ptr, use_tap ? (int64_t) tap_stride : 0, n_embd, n_used, hc, rows, st);
                ck(cudaStreamSynchronize(st), "sync");

                std::vector<float> rr(r0.size()), rf(r0.size());
                ck(cudaMemcpy(rr.data(), dr_ref, rr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(rf.data(), dr_fus, rf.size() * 4, cudaMemcpyDeviceToHost), "c");
                if (rr != rf) {
                    std::fprintf(stderr, "FAIL q4_moe_combine_gr_write r mismatch (rows=%d sc=%d tap=%d): diff=%.2e\n",
                                 rows, (int) use_scale, (int) use_tap, max_diff(rr, rf));
                    std::exit(1);
                }
                if (use_tap) {
                    std::vector<float> tf((size_t) rows * tap_stride);
                    ck(cudaMemcpy(tf.data(), dtap_fus, tf.size() * 4, cudaMemcpyDeviceToHost), "c");
                    for (int t = 0; t < rows; ++t) {
                        for (int i = 0; i < n_embd; ++i) {
                            float s = 0.0f;
                            for (int c = 0; c < hc; ++c) s += rr[((size_t) t * hc + c) * n_embd + i];
                            const float exp_v = s / float(hc);
                            const float got_v = tf[(size_t) t * tap_stride + (size_t) slot * n_embd + i];
                            if (got_v != exp_v) {
                                std::fprintf(stderr, "FAIL q4_moe_combine_gr_write tap mismatch (rows=%d sc=%d): %.6g vs %.6g\n",
                                             rows, (int) use_scale, got_v, exp_v);
                                std::exit(1);
                            }
                        }
                    }
                }
                cudaFree(dr_ref); cudaFree(dr_fus); cudaFree(dfo_ref); cudaFree(dfo_fus);
                cudaFree(dsg); cudaFree(dd); cudaFree(dw_ref); cudaFree(dw_fus);
                cudaFree(dsc); cudaFree(dinj); cudaFree(dids); cudaFree(dtap_ref); cudaFree(dtap_fus);
            }
        }
    }
    std::printf("PASS moe_combine_gr_write (bitwise exact, rows=1/3/8, scale=0/1, tap=0/1)\n");
}

void test_gr_fast_and_combine_vec4(std::mt19937& rng, cudaStream_t st) {
    // 1. Vectorized float4 MoE combine + GR write (STRATA_POLY_GR_FAST=1) vs scalar (STRATA_POLY_GR_FAST=0): 0-ULP!
    {
        const int n_embd = 2048, hc = 4, n_used = 8, n_exp = 32, n_taps = 5;
        for (int rows : {1, 3, 8}) {
            for (bool use_scale : {false, true}) {
                for (bool use_tap : {false, true}) {
                    const auto r0 = rand_vec((size_t) rows * hc * n_embd, rng, 0.5f);
                    const auto fo0 = rand_vec((size_t) rows * n_embd, rng, 0.5f);
                    const auto sg0 = rand_vec((size_t) rows, rng, 1.0f);
                    const auto d0 = rand_vec((size_t) rows * n_used * n_embd, rng, 0.5f);
                    const auto w0 = rand_vec((size_t) rows * n_used, rng, 0.5f);
                    const auto sc0 = rand_vec((size_t) n_exp, rng, 1.0f);
                    const auto inj0 = rand_vec((size_t) rows * hc, rng, 1.0f);
                    std::vector<int32_t> ids0((size_t) rows * n_used);
                    std::uniform_int_distribution<int32_t> id_dist(0, n_exp - 1);
                    for (auto& id : ids0) id = id_dist(rng);

                    const size_t tap_stride = (size_t) n_taps * n_embd;
                    float *dr0 = nullptr, *dr1 = nullptr, *dfo = nullptr, *dsg = nullptr, *dd = nullptr;
                    float *dw = nullptr, *dsc = nullptr, *dinj = nullptr, *dtap0 = nullptr, *dtap1 = nullptr;
                    int32_t* dids = nullptr;
                    ck(cudaMalloc(&dr0, r0.size() * 4), "m"); ck(cudaMalloc(&dr1, r0.size() * 4), "m");
                    ck(cudaMalloc(&dfo, fo0.size() * 4), "m"); ck(cudaMalloc(&dsg, sg0.size() * 4), "m");
                    ck(cudaMalloc(&dd, d0.size() * 4), "m"); ck(cudaMalloc(&dw, w0.size() * 4), "m");
                    ck(cudaMalloc(&dsc, sc0.size() * 4), "m"); ck(cudaMalloc(&dinj, inj0.size() * 4), "m");
                    ck(cudaMalloc(&dids, ids0.size() * 4), "m");
                    ck(cudaMalloc(&dtap0, (size_t) rows * tap_stride * 4), "m");
                    ck(cudaMalloc(&dtap1, (size_t) rows * tap_stride * 4), "m");
                    ck(cudaMemset(dtap0, 0, (size_t) rows * tap_stride * 4), "z");
                    ck(cudaMemset(dtap1, 0, (size_t) rows * tap_stride * 4), "z");
                    ck(cudaMemcpy(dr0, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dr1, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dfo, fo0.data(), fo0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dsg, sg0.data(), sg0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dd, d0.data(), d0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dw, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dsc, sc0.data(), sc0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dinj, inj0.data(), inj0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dids, ids0.data(), ids0.size() * 4, cudaMemcpyHostToDevice), "c");

                    const int slot = 2;
                    q4_gr_fast_override(0);
                    q4_moe_combine_gr_write(dr0, dfo, dsg, dd, dw, use_scale ? dsc : nullptr, dids, dinj,
                                            use_tap ? (dtap0 + (size_t) slot * n_embd) : nullptr,
                                            use_tap ? (int64_t) tap_stride : 0, n_embd, n_used, hc, rows, st);
                    q4_gr_fast_override(1);
                    q4_moe_combine_gr_write(dr1, dfo, dsg, dd, dw, use_scale ? dsc : nullptr, dids, dinj,
                                            use_tap ? (dtap1 + (size_t) slot * n_embd) : nullptr,
                                            use_tap ? (int64_t) tap_stride : 0, n_embd, n_used, hc, rows, st);
                    q4_gr_fast_override(-1);
                    ck(cudaStreamSynchronize(st), "sync");

                    std::vector<float> hr0(r0.size()), hr1(r0.size());
                    ck(cudaMemcpy(hr0.data(), dr0, hr0.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(hr1.data(), dr1, hr1.size() * 4, cudaMemcpyDeviceToHost), "c");
                    if (hr0 != hr1) {
                        std::fprintf(stderr, "FAIL combine_vec4 vs scalar (rows=%d sc=%d tap=%d): diff=%.2e\n",
                                     rows, (int) use_scale, (int) use_tap, max_diff(hr0, hr1));
                        std::exit(1);
                    }
                    if (use_tap) {
                        std::vector<float> ht0((size_t) rows * tap_stride), ht1((size_t) rows * tap_stride);
                        ck(cudaMemcpy(ht0.data(), dtap0, ht0.size() * 4, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(ht1.data(), dtap1, ht1.size() * 4, cudaMemcpyDeviceToHost), "c");
                        if (ht0 != ht1) {
                            std::fprintf(stderr, "FAIL combine_vec4 tap vs scalar (rows=%d sc=%d): diff=%.2e\n",
                                         rows, (int) use_scale, max_diff(ht0, ht1));
                            std::exit(1);
                        }
                    }
                    cudaFree(dr0); cudaFree(dr1); cudaFree(dfo); cudaFree(dsg); cudaFree(dd);
                    cudaFree(dw); cudaFree(dsc); cudaFree(dinj); cudaFree(dids); cudaFree(dtap0); cudaFree(dtap1);
                }
            }
        }
    }

    // 2. Fence-free GR down & up (q8_cnt = nullptr) across Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), BF16 (30)
    auto make_q8_0 = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 32);
        std::vector<uint8_t> buf(nb * 34);
        std::uniform_int_distribution<int> qd(-120, 120);
        std::uniform_real_distribution<float> sd(0.01f, 0.05f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 34;
            __half h = __float2half(sd(rng));
            std::memcpy(p, &h, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) qd(rng);
        }
        return buf;
    };
    auto make_q4_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 144);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_real_distribution<float> sd(0.002f, 0.01f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 144;
            for (int i = 0; i < 144; ++i) p[i] = (uint8_t) bd(rng);
            __half d = __float2half(sd(rng)), m = __float2half(sd(rng));
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &m, 2);
        }
        return buf;
    };
    auto make_q5_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 176);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_real_distribution<float> sd(0.002f, 0.01f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 176;
            for (int i = 0; i < 176; ++i) p[i] = (uint8_t) bd(rng);
            __half d = __float2half(sd(rng)), m = __float2half(sd(rng));
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &m, 2);
        }
        return buf;
    };
    auto make_q6_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 210);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_int_distribution<int> scd(-20, 20);
        std::uniform_real_distribution<float> sd(0.005f, 0.02f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 210;
            for (int i = 0; i < 192; ++i) p[i] = (uint8_t) bd(rng);
            for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) (int8_t) scd(rng);
            __half h = __float2half(sd(rng));
            std::memcpy(p + 208, &h, 2);
        }
        return buf;
    };
    auto make_bf16 = [&](int n_in, int n_out) {
        auto f = rand_vec((size_t) n_in * (size_t) n_out, rng, 0.25f);
        std::vector<uint16_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &f[i], 4);
            out[i] = (uint16_t) (u >> 16);
        }
        return out;
    };

    const int n_embd = 2048, hc = 4, hc_dim = hc * n_embd;
    unsigned* d_cnt = nullptr;
    ck(cudaMalloc(&d_cnt, 128 * sizeof(unsigned)), "m");
    ck(cudaMemset(d_cnt, 0, 128 * sizeof(unsigned)), "z");

    for (int hc_lr : {256, 320, 512}) {
        for (int rows : {1, 2, 3, 4, 5, 7, 8}) {
            auto xn = rand_vec((size_t) rows * hc_dim, rng, 0.6f);
            float *d_xn, *d_li, *d_lo_ref, *d_lo_old, *d_lo_fast, *d_inj_ref, *d_inj_old, *d_inj_fast;
            float *d_gate, *d_mix_ref, *d_mix_old, *d_mix_fast;
            void *d_xnq, *d_loq_ref, *d_loq_old, *d_loq_fast, *d_mixq_ref, *d_mixq_old, *d_mixq_fast;
            const size_t xnq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
            const size_t loq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_lr);
            const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);

            ck(cudaMalloc(&d_xn, xn.size() * 4), "m");
            ck(cudaMalloc(&d_li, (size_t) rows * (hc_lr + hc) * 4), "m");
            ck(cudaMalloc(&d_lo_ref, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_lo_old, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_lo_fast, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_inj_ref, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_inj_old, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_inj_fast, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_gate, (size_t) rows * hc_dim * 4), "m");
            ck(cudaMalloc(&d_mix_ref, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_mix_old, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_mix_fast, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_xnq, xnq_b), "m");
            ck(cudaMalloc(&d_loq_ref, loq_b), "m");
            ck(cudaMalloc(&d_loq_old, loq_b), "m");
            ck(cudaMalloc(&d_loq_fast, loq_b), "m");
            ck(cudaMalloc(&d_mixq_ref, mxq_b), "m");
            ck(cudaMalloc(&d_mixq_old, mxq_b), "m");
            ck(cudaMalloc(&d_mixq_fast, mxq_b), "m");
            ck(cudaMemcpy(d_xn, xn.data(), xn.size() * 4, cudaMemcpyHostToDevice), "c");
            strata::kernels::native_quantize_q8_1(d_xn, d_xnq, hc_dim, rows, st);

            // GR down: Q8_0, Q4_K, Q5_K, Q6_K, BF16
            for (int wt : {8, 12, 13, 14, 30}) {
                const int n_out = hc_lr + hc;
                void* dw = nullptr;
                if (wt == 8) {
                    auto b = make_q8_0(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 12) {
                    auto b = make_q4_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(12, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 13) {
                    auto b = make_q5_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(13, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 14) {
                    auto b = make_q6_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else {
                    auto b = make_bf16(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size() * 2), "m"); ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_xn, d_li, hc_dim, n_out, n_out, rows, st);
                }
                q4_gr_split_silu_quant(d_li, d_lo_ref, d_loq_ref, d_inj_ref, hc_lr, hc, rows, st);

                const bool has_old = (wt == 8 || wt == 14 || wt == 30);
                if (has_old) {
                    q4_gr_fast_override(0);
                    if (!q4_gr_down_silu_quant(wt, dw, d_xnq, d_xn, d_lo_old, d_loq_old, d_inj_old, d_cnt,
                                               hc_dim, hc_lr, hc, true, rows, st)) {
                        std::fprintf(stderr, "FAIL gr_down old returned false (wt=%d)\n", wt);
                        std::exit(1);
                    }
                }
                q4_gr_fast_override(1);
                // Pass q8_cnt = nullptr to confirm fence-free / counter-free execution.
                if (!q4_gr_down_silu_quant(wt, dw, d_xnq, d_xn, d_lo_fast, d_loq_fast, d_inj_fast, nullptr,
                                           hc_dim, hc_lr, hc, true, rows, st)) {
                    std::fprintf(stderr, "FAIL gr_down fast returned false (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                q4_gr_fast_override(-1);
                ck(cudaStreamSynchronize(st), "sync");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                if (wt == 8 && rows >= 1 && rows <= 16) {
                    float* d_sk = nullptr;
                    float* d_lo_mma = nullptr;
                    float* d_inj_mma = nullptr;
                    void* d_loq_mma = nullptr;
                    const size_t sk_f = (size_t) rows * (size_t) hc_dim;
                    ck(cudaMalloc(&d_sk, sk_f * 4), "m");
                    ck(cudaMalloc(&d_lo_mma, (size_t) rows * hc_lr * 4), "m");
                    ck(cudaMalloc(&d_inj_mma, (size_t) rows * hc * 4), "m");
                    ck(cudaMalloc(&d_loq_mma, loq_b), "m");
                    if (!q4_gr_down_q8_mma(dw, d_xnq, d_lo_mma, d_loq_mma, d_inj_mma, d_sk, sk_f,
                                           hc_dim, hc_lr, hc, true, rows, st)) {
                        std::fprintf(stderr, "FAIL q4_gr_down_q8_mma returned false (hc_lr=%d rows=%d)\n", hc_lr, rows);
                        std::exit(1);
                    }
                    ck(cudaStreamSynchronize(st), "sync");
                    std::vector<float> lm((size_t) rows * hc_lr), im((size_t) rows * hc);
                    std::vector<float> lr0((size_t) rows * hc_lr), ir0((size_t) rows * hc);
                    ck(cudaMemcpy(lm.data(), d_lo_mma, lm.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(im.data(), d_inj_mma, im.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(lr0.data(), d_lo_ref, lr0.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(ir0.data(), d_inj_ref, ir0.size() * 4, cudaMemcpyDeviceToHost), "c");
                    const float dl = max_diff(lr0, lm);
                    const float di = max_diff(ir0, im);
                    if (dl > 5e-4f || di > 5e-4f) {
                        std::fprintf(stderr, "FAIL q4_gr_down_q8_mma (hc_lr=%d rows=%d): lo=%.3e inj=%.3e\n",
                                     hc_lr, rows, dl, di);
                        for (int k = 0; k < std::min<int>(8, (int) lm.size()); ++k)
                            std::fprintf(stderr, "  lo[%d]: ref=%.6f mma=%.6f\n", k, lr0[k], lm[k]);
                        for (int k = 0; k < std::min<int>(8, (int) im.size()); ++k)
                            std::fprintf(stderr, "  inj[%d]: ref=%.6f mma=%.6f\n", k, ir0[k], im[k]);
                        std::exit(1);
                    }
                    std::vector<uint8_t> qm(loq_b), qr0(loq_b);
                    ck(cudaMemcpy(qm.data(), d_loq_mma, loq_b, cudaMemcpyDeviceToHost), "c");
                    strata::kernels::native_quantize_q8_1(d_lo_mma, d_loq_ref, hc_lr, rows, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    ck(cudaMemcpy(qr0.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                    if (qm != qr0) {
                        std::fprintf(stderr, "FAIL q4_gr_down_q8_mma Q8_1 mismatch (hc_lr=%d rows=%d)\n", hc_lr, rows);
                        std::exit(1);
                    }
                    cudaFree(d_sk); cudaFree(d_lo_mma); cudaFree(d_inj_mma); cudaFree(d_loq_mma);
                }
#endif

                std::vector<float> lr((size_t) rows * hc_lr), lf((size_t) rows * hc_lr);
                std::vector<float> ir((size_t) rows * hc), ifa((size_t) rows * hc);
                std::vector<uint8_t> qf(loq_b), qchk(loq_b);
                ck(cudaMemcpy(lr.data(), d_lo_ref, lr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(lf.data(), d_lo_fast, lf.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ir.data(), d_inj_ref, ir.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ifa.data(), d_inj_fast, ifa.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qf.data(), d_loq_fast, loq_b, cudaMemcpyDeviceToHost), "c");
                if (max_diff(lr, lf) > 5e-5f || max_diff(ir, ifa) > 5e-5f) {
                    std::fprintf(stderr, "FAIL gr_down_fast vs ref (wt=%d hc_lr=%d rows=%d): lo=%.2e inj=%.2e\n",
                                 wt, hc_lr, rows, max_diff(lr, lf), max_diff(ir, ifa));
                    std::exit(1);
                }
                if (has_old) {
                    std::vector<float> lo_old((size_t) rows * hc_lr), inj_old((size_t) rows * hc);
                    std::vector<uint8_t> qo(loq_b);
                    ck(cudaMemcpy(lo_old.data(), d_lo_old, lo_old.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(inj_old.data(), d_inj_old, inj_old.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(qo.data(), d_loq_old, loq_b, cudaMemcpyDeviceToHost), "c");
                    if (lo_old != lf || inj_old != ifa || qo != qf) {
                        std::fprintf(stderr, "FAIL gr_down_fast vs old bitwise (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                        std::exit(1);
                    }
                }
                strata::kernels::native_quantize_q8_1(d_lo_fast, d_loq_ref, hc_lr, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(qchk.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                if (qchk != qf) {
                    std::fprintf(stderr, "FAIL gr_down_fast Q8_1 bitwise (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                cudaFree(dw);
            }

            // GR up: Q8_0, Q4_K, Q5_K, Q6_K, BF16 (256-block K-quants when hc_lr % 256 == 0)
            for (int wt : {8, 12, 13, 14, 30}) {
                if ((wt == 12 || wt == 13 || wt == 14) && (hc_lr % 256) != 0) continue;
                void* dw = nullptr;
                if (wt == 8) {
                    auto b = make_q8_0(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_loq_fast, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 12) {
                    auto b = make_q4_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(12, dw, d_loq_fast, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 13) {
                    auto b = make_q5_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(13, dw, d_loq_fast, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 14) {
                    auto b = make_q6_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_loq_fast, d_gate, hc_lr, hc_dim, rows, st);
                } else {
                    auto b = make_bf16(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size() * 2), "m"); ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_lo_fast, d_gate, hc_lr, hc_dim, hc_dim, rows, st);
                }
                q4_gr_gate_mean_quant(d_xn, d_gate, d_mix_ref, d_mixq_ref, n_embd, hc, rows, st);

                const bool has_old = (wt == 8 || wt == 14 || wt == 30);
                if (has_old) {
                    q4_gr_fast_override(0);
                    if (!q4_gr_up_gate_mean_quant(wt, dw, d_loq_fast, d_lo_fast, d_xn, d_mix_old, d_mixq_old, d_cnt,
                                                  n_embd, hc, hc_lr, rows, st)) {
                        std::fprintf(stderr, "FAIL gr_up old returned false (wt=%d)\n", wt);
                        std::exit(1);
                    }
                }
                for (int fmode : {1, 2, 3}) {
                    if (fmode == 2 && (wt == 12 || wt == 13)) continue;
                    if (fmode == 3 && (wt != 14 || rows < 3)) continue;
                    q4_gr_fast_override(fmode);
                    if (!q4_gr_up_gate_mean_quant(wt, dw, d_loq_fast, d_lo_fast, d_xn, d_mix_fast, d_mixq_fast, nullptr,
                                                  n_embd, hc, hc_lr, rows, st)) {
                        std::fprintf(stderr, "FAIL gr_up fast(mode=%d) returned false (wt=%d hc_lr=%d rows=%d)\n", fmode, wt, hc_lr, rows);
                        std::exit(1);
                    }
                    q4_gr_fast_override(-1);
                    ck(cudaStreamSynchronize(st), "sync");

                    std::vector<float> mr((size_t) rows * n_embd), mf((size_t) rows * n_embd);
                    std::vector<uint8_t> qf(mxq_b), qchk(mxq_b);
                    ck(cudaMemcpy(mr.data(), d_mix_ref, mr.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(mf.data(), d_mix_fast, mf.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(qf.data(), d_mixq_fast, mxq_b, cudaMemcpyDeviceToHost), "c");
                    if (max_diff(mr, mf) > 5e-5f) {
                        std::fprintf(stderr, "FAIL gr_up_fast(mode=%d) vs ref (wt=%d hc_lr=%d rows=%d): mix=%.2e\n",
                                     fmode, wt, hc_lr, rows, max_diff(mr, mf));
                        std::exit(1);
                    }
                    if (has_old && fmode != 3) {
                        std::vector<float> mo((size_t) rows * n_embd);
                        std::vector<uint8_t> qo(mxq_b);
                        ck(cudaMemcpy(mo.data(), d_mix_old, mo.size() * 4, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(qo.data(), d_mixq_old, mxq_b, cudaMemcpyDeviceToHost), "c");
                        if (mo != mf || qo != qf) {
                            std::fprintf(stderr, "FAIL gr_up_fast(mode=%d) vs old bitwise (wt=%d hc_lr=%d rows=%d)\n", fmode, wt, hc_lr, rows);
                            std::exit(1);
                        }
                    }
                    strata::kernels::native_quantize_q8_1(d_mix_fast, d_mixq_ref, n_embd, rows, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    ck(cudaMemcpy(qchk.data(), d_mixq_ref, mxq_b, cudaMemcpyDeviceToHost), "c");
                    if (qchk != qf) {
                        std::fprintf(stderr, "FAIL gr_up_fast(mode=%d) Q8_1 bitwise (wt=%d hc_lr=%d rows=%d)\n", fmode, wt, hc_lr, rows);
                        std::exit(1);
                    }
                }
                cudaFree(dw);
            }

            cudaFree(d_xn); cudaFree(d_li); cudaFree(d_lo_ref); cudaFree(d_lo_old); cudaFree(d_lo_fast);
            cudaFree(d_inj_ref); cudaFree(d_inj_old); cudaFree(d_inj_fast);
            cudaFree(d_gate); cudaFree(d_mix_ref); cudaFree(d_mix_old); cudaFree(d_mix_fast);
            cudaFree(d_xnq); cudaFree(d_loq_ref); cudaFree(d_loq_old); cudaFree(d_loq_fast);
            cudaFree(d_mixq_ref); cudaFree(d_mixq_old); cudaFree(d_mixq_fast);
        }
    }
    cudaFree(d_cnt);
    std::printf("PASS gr_fast_and_combine_vec4 (0-ULP vec4 combine + fence-free GR Q8_0/Q4_K/Q5_K/Q6_K/BF16, hc_lr=256/320/512, rows=1/2/4/8)\n");
}

void test_mul_sigmoid_q8_1(std::mt19937& rng, cudaStream_t st) {
    const int head_dim = 256, n_head = 16, d_inner = n_head * head_dim;
    for (int rows : {1, 3, 8}) {
        const auto att0 = rand_vec((size_t) rows * d_inner, rng, 2.0f);
        const auto qg0 = rand_vec((size_t) rows * n_head * 2 * head_dim, rng, 2.0f);
        const size_t q8_b = strata::kernels::native_q8_1_bytes(d_inner, rows);
        float *d_att = nullptr, *d_qg = nullptr;
        void *d_qref = nullptr, *d_qfus = nullptr;
        ck(cudaMalloc(&d_att, att0.size() * 4), "m");
        ck(cudaMalloc(&d_qg, qg0.size() * 4), "m");
        ck(cudaMalloc(&d_qref, q8_b), "m");
        ck(cudaMalloc(&d_qfus, q8_b), "m");
        ck(cudaMemcpy(d_att, att0.data(), att0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_qg, qg0.data(), qg0.size() * 4, cudaMemcpyHostToDevice), "c");

        q4_mul_sigmoid_q8_1(d_att, d_qg, d_qfus, head_dim, n_head, rows, st);
        mul_sigmoid(d_att, d_qg + head_dim, head_dim, rows * n_head, 2 * head_dim, false, st);
        strata::kernels::native_quantize_q8_1(d_att, d_qref, d_inner, rows, st);
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<uint8_t> qr(q8_b), qf(q8_b);
        ck(cudaMemcpy(qr.data(), d_qref, q8_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qf.data(), d_qfus, q8_b, cudaMemcpyDeviceToHost), "c");
        if (qr != qf) {
            std::fprintf(stderr, "FAIL q4_mul_sigmoid_q8_1 mismatch (rows=%d)\n", rows);
            std::exit(1);
        }
        cudaFree(d_att); cudaFree(d_qg); cudaFree(d_qref); cudaFree(d_qfus);
    }
    std::printf("PASS mul_sigmoid_q8_1 (bitwise Q8_1 exact, rows=1/3/8)\n");
}

void test_loop_kernels(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 256, hc = 4, hc_dim = hc * n_embd;
    const float eps = 1e-6f;
    for (int rows : {1, 5}) {
        const auto anc = rand_vec((size_t) rows * hc_dim, rng, 2.0f);
        const auto sprev = rand_vec((size_t) rows * hc_dim, rng, 2.0f);
        const auto delta = rand_vec((size_t) rows * hc_dim, rng, 0.1f);
        auto ws = rand_vec(hc_dim, rng, 0.2f);
        auto wa = rand_vec(hc_dim, rng, 0.2f);
        for (float& x : ws) x += 1.0f;
        for (float& x : wa) x += 1.0f;
        const auto gs = rand_vec(hc_dim, rng, 0.05f);
        const auto gm = rand_vec(hc_dim, rng, 0.05f);
        const auto opdk = [&] {
            auto v = rand_vec(hc_dim, rng, 0.05f);
            for (float& x : v) x += 1.0f;
            return v;
        }();
        const auto gam = rand_vec(hc_dim, rng, 0.05f);

        float *d_anc = nullptr, *d_sp = nullptr, *d_del = nullptr, *d_ws = nullptr, *d_wa = nullptr;
        float *d_gs = nullptr, *d_gm = nullptr, *d_opdk = nullptr, *d_gam = nullptr;
        float *d_cat = nullptr, *d_stats = nullptr, *d_out = nullptr, *d_x = nullptr;
        ck(cudaMalloc(&d_anc, anc.size() * 4), "m");
        ck(cudaMalloc(&d_sp, sprev.size() * 4), "m");
        ck(cudaMalloc(&d_del, delta.size() * 4), "m");
        ck(cudaMalloc(&d_ws, ws.size() * 4), "m");
        ck(cudaMalloc(&d_wa, wa.size() * 4), "m");
        ck(cudaMalloc(&d_gs, gs.size() * 4), "m");
        ck(cudaMalloc(&d_gm, gm.size() * 4), "m");
        ck(cudaMalloc(&d_opdk, opdk.size() * 4), "m");
        ck(cudaMalloc(&d_gam, gam.size() * 4), "m");
        ck(cudaMalloc(&d_cat, (size_t) rows * 2 * hc_dim * 4), "m");
        ck(cudaMalloc(&d_stats, (size_t) rows * hc * 2 * 4), "m");
        ck(cudaMalloc(&d_out, anc.size() * 4), "m");
        ck(cudaMalloc(&d_x, anc.size() * 4), "m");

        ck(cudaMemcpy(d_anc, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_sp, sprev.data(), sprev.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_del, delta.data(), delta.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ws, ws.data(), ws.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wa, wa.data(), wa.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gm, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_opdk, opdk.data(), opdk.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gam, gam.data(), gam.size() * 4, cudaMemcpyHostToDevice), "c");

        for (bool mul_ref : {false, true}) {
            for (bool drms : {false, true}) {
                // FP64 reference for HCWorkspaceEntry prep + combine
                std::vector<float> cat_ref((size_t) rows * 2 * hc_dim), out_ref(anc.size());
                for (int t = 0; t < rows; ++t) {
                    for (int c = 0; c < hc; ++c) {
                        double ss_s = 0, ss_a = 0, ss_d = 0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            ss_s += (double) sprev[i] * sprev[i];
                            ss_a += (double) anc[i] * anc[i];
                            ss_d += (double) delta[i] * delta[i];
                        }
                        const double rms_s = std::sqrt(ss_s / n_embd + eps);
                        const double rms_a = std::sqrt(ss_a / n_embd + eps);
                        const double rms_d = std::sqrt(ss_d / n_embd + eps);
                        double ss_ns = 0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            const size_t wi = (size_t) c * n_embd + d;
                            const double ns = (double) sprev[i] / rms_s * ws[wi];
                            const double na = (double) anc[i] / rms_a * wa[wi];
                            cat_ref[(size_t) t * 2 * hc_dim + wi] = (float) ns;
                            cat_ref[(size_t) t * 2 * hc_dim + hc_dim + wi] = (float) na;
                            ss_ns += ns * ns;
                        }
                        const double rms_ns = std::sqrt(ss_ns / n_embd + eps);
                        const double s_scale = mul_ref ? rms_a : (rms_a / rms_ns);
                        const double d_scale = drms ? (rms_a / rms_d) : 1.0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            const size_t wi = (size_t) c * n_embd + d;
                            const double ns = cat_ref[(size_t) t * 2 * hc_dim + wi];
                            const double s_hat = ns * s_scale;
                            out_ref[i] = (float) ((double) anc[i] + gs[wi] * (s_hat - anc[i]) + gm[wi] * (delta[i] * d_scale));
                        }
                    }
                }
                q4_loop_entry_prep(d_anc, d_sp, d_ws, d_wa, d_cat, d_stats, n_embd, hc, rows, eps, mul_ref, st);
                q4_loop_entry_combine(d_anc, d_cat, d_del, d_stats, d_gs, d_gm, d_out, n_embd, hc, rows, eps, drms, st);
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> cat_got(cat_ref.size()), out_got(out_ref.size());
                ck(cudaMemcpy(cat_got.data(), d_cat, cat_got.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(out_got.data(), d_out, out_got.size() * 4, cudaMemcpyDeviceToHost), "c");
                if (max_diff(cat_got, cat_ref) > 1e-5f || max_diff(out_got, out_ref) > 1e-5f) {
                    std::fprintf(stderr, "FAIL q4_loop_entry (rows=%d mul_ref=%d drms=%d): cat=%.2e out=%.2e\n",
                                 rows, (int) mul_ref, (int) drms, max_diff(cat_got, cat_ref), max_diff(out_got, out_ref));
                    std::exit(1);
                }
            }
        }

        for (bool drms : {false, true}) {
            std::vector<float> x_ref = anc;
            for (int t = 0; t < rows; ++t) {
                for (int c = 0; c < hc; ++c) {
                    double ss_x = 0, ss_d = 0;
                    for (int d = 0; d < n_embd; ++d) {
                        const size_t i = (size_t) (t * hc + c) * n_embd + d;
                        ss_x += (double) x_ref[i] * x_ref[i];
                        ss_d += (double) delta[i] * delta[i];
                    }
                    const double d_scale = drms ? (std::sqrt(ss_x / n_embd + eps) / std::sqrt(ss_d / n_embd + eps)) : 1.0;
                    for (int d = 0; d < n_embd; ++d) {
                        const size_t i = (size_t) (t * hc + c) * n_embd + d;
                        const size_t wi = (size_t) c * n_embd + d;
                        x_ref[i] = (float) ((double) opdk[wi] * x_ref[i] + gam[wi] * (delta[i] * d_scale));
                    }
                }
            }
            ck(cudaMemcpy(d_x, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_mixer_combine(d_x, d_del, d_opdk, d_gam, n_embd, hc, rows, eps, drms, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> x_got(x_ref.size());
            ck(cudaMemcpy(x_got.data(), d_x, x_got.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (max_diff(x_got, x_ref) > 1e-5f) {
                std::fprintf(stderr, "FAIL q4_loop_mixer_combine (rows=%d drms=%d): diff=%.2e\n",
                             rows, (int) drms, max_diff(x_got, x_ref));
                std::exit(1);
            }
        }

        for (bool per_stream : {true, false}) {
            const float omega = 0.15f;
            std::vector<float> cd_ref = anc;
            const int groups = per_stream ? (rows * hc) : rows;
            const int gw = per_stream ? n_embd : hc_dim;
            for (int g = 0; g < groups; ++g) {
                double ss0 = 0, sse = 0;
                for (int i = 0; i < gw; ++i) {
                    const size_t idx = (size_t) g * gw + i;
                    const double m = cd_ref[idx];
                    const double e = m + (double) omega * (m - (double) sprev[idx]);
                    ss0 += m * m;
                    sse += e * e;
                }
                const double sc = std::sqrt(ss0 / gw + eps) / std::sqrt(sse / gw + eps);
                for (int i = 0; i < gw; ++i) {
                    const size_t idx = (size_t) g * gw + i;
                    const double m = cd_ref[idx];
                    cd_ref[idx] = (float) ((m + (double) omega * (m - (double) sprev[idx])) * sc);
                }
            }
            ck(cudaMemcpy(d_x, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_cd_hidden(d_x, d_sp, omega, n_embd, hc, rows, per_stream, eps, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> cd_got(cd_ref.size());
            ck(cudaMemcpy(cd_got.data(), d_x, cd_got.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (max_diff(cd_got, cd_ref) > 1e-5f) {
                std::fprintf(stderr, "FAIL q4_loop_cd_hidden (rows=%d per_stream=%d): diff=%.2e\n",
                             rows, (int) per_stream, max_diff(cd_got, cd_ref));
                std::exit(1);
            }
        }

        cudaFree(d_anc); cudaFree(d_sp); cudaFree(d_del); cudaFree(d_ws); cudaFree(d_wa);
        cudaFree(d_gs); cudaFree(d_gm); cudaFree(d_opdk); cudaFree(d_gam);
        cudaFree(d_cat); cudaFree(d_stats); cudaFree(d_out); cudaFree(d_x);
    }
    std::printf("PASS loop_kernels (entry_prep, entry_combine, mixer_combine, loop_cd_hidden; v3+v4, rows=1/5)\n");
}

void test_loop_adapter_loader(std::mt19937& rng, cudaStream_t st, const char* loop_adapter_dir = nullptr) {
    namespace fs = std::filesystem;
    const int hc = 4, D = 64, S = hc * D, R = 16;
    const auto tmp_root = fs::temp_directory_path() / "poly_qwen4_loop_test";
    fs::create_directories(tmp_root / "mlx");
    fs::create_directories(tmp_root / "sushi");
    fs::create_directories(tmp_root / "lora_bad");

    struct RawT {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    auto to_f32_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto to_bf16_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t bf = qwen4_loop_detail::f32_to_bf16_rne(v[i]);
            std::memcpy(b.data() + i * 2, &bf, 2);
        }
        return b;
    };
    auto write_st = [](const fs::path& p, const std::vector<RawT>& ts) {
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            if (i) hdr << ",";
            const uint64_t end = off + ts[i].bytes.size();
            hdr << "\"" << ts[i].name << "\":{\"dtype\":\"" << ts[i].dtype << "\",\"shape\":[";
            for (size_t j = 0; j < ts[i].shape.size(); ++j) {
                if (j) hdr << ",";
                hdr << ts[i].shape[j];
            }
            hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
            off = end;
        }
        hdr << "}";
        const std::string hs = hdr.str();
        const uint64_t hl = hs.size();
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hl), 8);
        f.write(hs.data(), (std::streamsize) hl);
        for (const auto& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), (std::streamsize) t.bytes.size());
    };
    auto write_json = [&](const fs::path& p, bool sushi_compat) {
        std::ofstream f(p, std::ios::binary);
        f << "{\n"
          << "  \"format\": \"mlx_serve_looped_qwen4_exp_v1\",\n"
          << "  \"num_passes\": 3,\n"
          << "  \"core_start\": 12,\n"
          << "  \"core_end\": 28,\n"
          << "  \"hc_count\": " << hc << ",\n"
          << "  \"hidden_size\": " << D << ",\n"
          << "  \"mixer_layers\": [15, 27],\n"
          << "  \"mixer_source\": \"core_exit\",\n"
          << "  \"s_hat_mode\": \"rms_match\",\n"
          << "  \"delta_rms_match\": true,\n"
          << "  \"sushi_compat\": " << (sushi_compat ? "true" : "false") << ",\n"
          << "  \"coda_lora_layers\": 0,\n"
          << "  \"loop_cd_omega\": 0.0,\n"
          << "  \"loop_cd_ref\": \"first\",\n"
          << "  \"loop_cd_rms_mode\": \"per_stream\"\n"
          << "}\n";
    };

    const auto ns_w = rand_vec(S, rng, 0.1f);
    const auto na_w = rand_vec(S, rng, 0.1f);
    const auto ea_t = rand_vec((size_t) 2 * S * R, rng, 0.05f);
    const auto eb_t = rand_vec((size_t) R * S, rng, 0.05f);
    const auto m15_n = rand_vec(S, rng, 0.1f), m27_n = rand_vec(S, rng, 0.1f);
    const auto m15_a = rand_vec((size_t) S * R, rng, 0.05f), m15_b = rand_vec((size_t) R * S, rng, 0.05f);
    const auto m27_a = rand_vec((size_t) S * R, rng, 0.05f), m27_b = rand_vec((size_t) R * S, rng, 0.05f);

    std::vector<RawT> mlx_ts = {
        {"workspace_entry.norm_s.weight", "F32", {hc, D}, to_f32_bytes(ns_w)},
        {"workspace_entry.norm_a.weight", "F32", {hc, D}, to_f32_bytes(na_w)},
        {"workspace_entry.entry_a_t", "BF16", {2 * S, R}, to_bf16_bytes(ea_t)},
        {"workspace_entry.entry_b_t", "BF16", {R, S}, to_bf16_bytes(eb_t)},
        {"mixer.15.norm.weight", "F32", {hc, D}, to_f32_bytes(m15_n)},
        {"mixer.15.mix_a_t", "BF16", {S, R}, to_bf16_bytes(m15_a)},
        {"mixer.15.mix_b_t", "BF16", {R, S}, to_bf16_bytes(m15_b)},
        {"mixer.27.norm.weight", "F32", {hc, D}, to_f32_bytes(m27_n)},
        {"mixer.27.mix_a_t", "BF16", {S, R}, to_bf16_bytes(m27_a)},
        {"mixer.27.mix_b_t", "BF16", {R, S}, to_bf16_bytes(m27_b)},
    };
    std::vector<RawT> sushi_ts = mlx_ts;

    for (int p : {1, 2}) {
        const std::string pp = "pass." + std::to_string(p) + ".";
        const auto gs = rand_vec(S, rng, 0.05f);
        const auto gm_raw = rand_vec(S, rng, 0.05f);
        std::vector<float> gm_tanh(S);
        for (int i = 0; i < S; ++i) gm_tanh[i] = std::tanh(gm_raw[i]);
        mlx_ts.push_back({pp + "workspace_entry.gs_tanh", "F32", {hc, D}, to_f32_bytes(gs)});
        mlx_ts.push_back({pp + "workspace_entry.gm", "F32", {hc, D}, to_f32_bytes(gm_raw)});
        mlx_ts.push_back({pp + "workspace_entry.gm_tanh", "F32", {hc, D}, to_f32_bytes(gm_tanh)});
        sushi_ts.push_back({pp + "workspace_entry.gs_tanh", "F32", {hc, D}, to_f32_bytes(gs)});
        sushi_ts.push_back({pp + "workspace_entry.gm", "F32", {hc, D}, to_f32_bytes(gm_tanh)});

        for (int lid : {15, 27}) {
            const std::string mp = pp + "mixer." + std::to_string(lid) + ".";
            const auto g_raw = rand_vec(S, rng, 0.05f);
            const auto dk_raw = rand_vec(S, rng, 0.05f);
            std::vector<float> g_tanh(S), opdk_raw(S), opdk_tanh(S);
            for (int i = 0; i < S; ++i) {
                g_tanh[i] = std::tanh(g_raw[i]);
                opdk_raw[i] = 1.0f + dk_raw[i];
                opdk_tanh[i] = 1.0f + std::tanh(dk_raw[i]);
            }
            mlx_ts.push_back({mp + "gamma", "F32", {hc, D}, to_f32_bytes(g_raw)});
            mlx_ts.push_back({mp + "gamma_tanh", "F32", {hc, D}, to_f32_bytes(g_tanh)});
            mlx_ts.push_back({mp + "one_plus_dkappa", "F32", {hc, D}, to_f32_bytes(opdk_raw)});
            mlx_ts.push_back({mp + "one_plus_dkappa_tanh", "F32", {hc, D}, to_f32_bytes(opdk_tanh)});
            sushi_ts.push_back({mp + "gamma", "F32", {hc, D}, to_f32_bytes(g_tanh)});
            sushi_ts.push_back({mp + "one_plus_dkappa", "F32", {hc, D}, to_f32_bytes(opdk_tanh)});
        }
    }

    write_st(tmp_root / "mlx" / "loop_adapter_mlx.safetensors", mlx_ts);
    write_json(tmp_root / "mlx" / "loop_adapter_mlx.json", false);
    write_st(tmp_root / "sushi" / "loop_adapter_mlx.safetensors", sushi_ts);
    write_json(tmp_root / "sushi" / "loop_adapter_mlx.json", true);

    const auto wm = load_qwen4_loop_adapter((tmp_root / "mlx").string());
    const auto ws = load_qwen4_loop_adapter((tmp_root / "sushi").string());
    if (wm.entry_norm_s != ws.entry_norm_s || wm.entry_a_bf16 != ws.entry_a_bf16 ||
        wm.passes.size() != 2 || ws.passes.size() != 2 ||
        wm.passes[0].gm_eff != ws.passes[0].gm_eff ||
        wm.passes[1].mixer_gates[0].gamma_eff != ws.passes[1].mixer_gates[0].gamma_eff ||
        wm.passes[1].mixer_gates[1].one_plus_dkappa_eff != ws.passes[1].mixer_gates[1].one_plus_dkappa_eff) {
        std::fprintf(stderr, "FAIL loop_adapter_loader: mlx vs sushi_compat mismatch\n");
        std::exit(1);
    }

    // Verify LoRA-containing sidecar is cleanly rejected.
    auto bad_ts = sushi_ts;
    bad_ts.push_back({"coda.layers.28.self_attn.q_proj.a_t", "BF16", {D, 4}, to_bf16_bytes(rand_vec(D * 4, rng, 0.01f))});
    write_st(tmp_root / "lora_bad" / "loop_adapter_mlx.safetensors", bad_ts);
    write_json(tmp_root / "lora_bad" / "loop_adapter_mlx.json", true);
    bool threw = false;
    try {
        (void) load_qwen4_loop_adapter((tmp_root / "lora_bad").string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL loop_adapter_loader: expected rejection of LoRA-containing sidecar\n");
        std::exit(1);
    }

    // Security regressions for untrusted safetensors / JSON sidecars (negative offset wraparound,
    // negative/overflow shape dims, and deeply nested JSON > 64).
    auto write_raw_st = [&](const fs::path& dir, const std::string& cfg_json,
                            const std::string& hdr_json, const std::string& payload) {
        fs::create_directories(dir);
        std::ofstream(dir / "loop_adapter_mlx.json") << cfg_json;
        std::ofstream sf(dir / "loop_adapter_mlx.safetensors", std::ios::binary);
        const uint64_t hl = hdr_json.size();
        sf.write(reinterpret_cast<const char*>(&hl), 8);
        sf.write(hdr_json.data(), (std::streamsize) hdr_json.size());
        sf.write(payload.data(), (std::streamsize) payload.size());
    };
    const std::string minimal_cfg =
        "{\"format\":\"looped_qwen_v4_mlx_prefolded\",\"num_passes\":2,\"core_start\":12,\"core_end\":28,"
        "\"hc_count\":4,\"hidden_size\":16,\"mixer_layers\":[15],\"mixer_source\":\"core_exit\","
        "\"s_hat_mode\":\"rms_match\",\"delta_rms_match\":true}";
    // (a) Negative data_offsets wraparound (poc_oob4)
    {
        const fs::path bad_dir = tmp_root / "bad_neg_off";
        std::string pad(128, 'A');
        std::string hdr = "{\"__metadata__\":{\"pad\":\"" + pad + "\"},"
                          "\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[64],"
                          "\"data_offsets\":[-257,-1]}}";
        write_raw_st(bad_dir, minimal_cfg, hdr, std::string(16, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted negative safetensors data_offsets\n");
            std::exit(1);
        }
    }
    // (b) Negative shape dims ([-1, -64])
    {
        const fs::path bad_dir = tmp_root / "bad_neg_shape";
        std::string hdr = "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[-1,-64],"
                          "\"data_offsets\":[0,256]}}";
        write_raw_st(bad_dir, minimal_cfg, hdr, std::string(256, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted negative shape dimension\n");
            std::exit(1);
        }
    }
    // (c) Deeply nested JSON (> 64 levels)
    {
        const fs::path bad_dir = tmp_root / "bad_deep_json";
        std::string deep = "{\"a\":" + std::string(80, '[') + "0" + std::string(80, ']') + "}";
        write_raw_st(bad_dir, minimal_cfg, deep, std::string(16, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted deeply nested JSON\n");
            std::exit(1);
        }
    }

    // End-to-end GPU WorkspaceEntry + Mixer forward pass using loaded BF16 transposed weights vs FP64 reference.
    const int rows = 3;
    const auto anc = rand_vec((size_t) rows * S, rng, 1.5f);
    const auto sprev = rand_vec((size_t) rows * S, rng, 1.5f);
    float *d_anc = nullptr, *d_sp = nullptr, *d_ns = nullptr, *d_na = nullptr;
    float *d_gs = nullptr, *d_gm = nullptr, *d_cat = nullptr, *d_stats = nullptr, *d_lo = nullptr, *d_del = nullptr, *d_out = nullptr;
    uint16_t *d_ea = nullptr, *d_eb = nullptr;
    ck(cudaMalloc(&d_anc, anc.size() * 4), "m");
    ck(cudaMalloc(&d_sp, sprev.size() * 4), "m");
    ck(cudaMalloc(&d_ns, S * 4), "m");
    ck(cudaMalloc(&d_na, S * 4), "m");
    ck(cudaMalloc(&d_gs, S * 4), "m");
    ck(cudaMalloc(&d_gm, S * 4), "m");
    ck(cudaMalloc(&d_cat, (size_t) rows * 2 * S * 4), "m");
    ck(cudaMalloc(&d_stats, (size_t) rows * hc * 2 * 4), "m");
    ck(cudaMalloc(&d_lo, (size_t) rows * R * 4), "m");
    ck(cudaMalloc(&d_del, (size_t) rows * S * 4), "m");
    ck(cudaMalloc(&d_out, (size_t) rows * S * 4), "m");
    ck(cudaMalloc(&d_ea, wm.entry_a_bf16.size() * 2), "m");
    ck(cudaMalloc(&d_eb, wm.entry_b_bf16.size() * 2), "m");
    ck(cudaMemcpy(d_anc, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_sp, sprev.data(), sprev.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_ns, wm.entry_norm_s.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_na, wm.entry_norm_a.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_gs, wm.passes[0].gs_tanh.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_gm, wm.passes[0].gm_eff.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_ea, wm.entry_a_bf16.data(), wm.entry_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_eb, wm.entry_b_bf16.data(), wm.entry_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");

    q4_loop_entry_prep(d_anc, d_sp, d_ns, d_na, d_cat, d_stats, D, hc, rows, 1e-6f, false, st);
    gemv_bf16(d_ea, d_cat, d_lo, 2 * S, R, R, rows, st);
    gemv_bf16(d_eb, d_lo, d_del, R, S, S, rows, st);
    q4_loop_entry_combine(d_anc, d_cat, d_del, d_stats, d_gs, d_gm, d_out, D, hc, rows, 1e-6f, true, st);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> out_got(anc.size());
    ck(cudaMemcpy(out_got.data(), d_out, out_got.size() * 4, cudaMemcpyDeviceToHost), "c");

    // FP64 reference using exact BF16-rounded weight values
    std::vector<float> out_ref(anc.size());
    for (int t = 0; t < rows; ++t) {
        std::vector<double> cat((size_t) 2 * S);
        std::vector<double> rms_a_v(hc), s_scale_v(hc);
        for (int c = 0; c < hc; ++c) {
            double ss_s = 0, ss_a = 0;
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                ss_s += (double) sprev[i] * sprev[i];
                ss_a += (double) anc[i] * anc[i];
            }
            const double rms_s = std::sqrt(ss_s / D + 1e-6);
            const double rms_a = std::sqrt(ss_a / D + 1e-6);
            rms_a_v[c] = rms_a;
            double ss_ns = 0;
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                const size_t wi = (size_t) c * D + d;
                const double ns = (double) sprev[i] / rms_s * (1.0 + ns_w[wi]);
                const double na = (double) anc[i] / rms_a * (1.0 + na_w[wi]);
                cat[wi] = ns;
                cat[S + wi] = na;
                ss_ns += ns * ns;
            }
            s_scale_v[c] = rms_a / std::sqrt(ss_ns / D + 1e-6);
        }
        std::vector<double> lo(R, 0.0);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < 2 * S; ++k) {
                const double wv = qwen4_loop_detail::bf16_to_f32_scalar(wm.entry_a_bf16[(size_t) r * (2 * S) + k]);
                lo[r] += cat[k] * wv;
            }
        }
        std::vector<double> del(S, 0.0);
        for (int o = 0; o < S; ++o) {
            for (int r = 0; r < R; ++r) {
                const double wv = qwen4_loop_detail::bf16_to_f32_scalar(wm.entry_b_bf16[(size_t) o * R + r]);
                del[o] += lo[r] * wv;
            }
        }
        for (int c = 0; c < hc; ++c) {
            double ss_d = 0;
            for (int d = 0; d < D; ++d) ss_d += del[(size_t) c * D + d] * del[(size_t) c * D + d];
            const double d_sc = rms_a_v[c] / std::sqrt(ss_d / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                const size_t wi = (size_t) c * D + d;
                const double s_hat = cat[wi] * s_scale_v[c];
                out_ref[i] = (float) ((double) anc[i] + wm.passes[0].gs_tanh[wi] * (s_hat - anc[i]) +
                                      wm.passes[0].gm_eff[wi] * (del[wi] * d_sc));
            }
        }
    }
    const float md = max_diff(out_got, out_ref);
    if (md > 5e-5f) {
        std::fprintf(stderr, "FAIL loop_adapter_loader end-to-end GPU entry: max_diff=%.2e\n", md);
        std::exit(1);
    }

    cudaFree(d_anc); cudaFree(d_sp); cudaFree(d_ns); cudaFree(d_na);
    cudaFree(d_gs); cudaFree(d_gm); cudaFree(d_cat); cudaFree(d_stats);
    cudaFree(d_lo); cudaFree(d_del); cudaFree(d_out); cudaFree(d_ea); cudaFree(d_eb);
    std::error_code ec;
    fs::remove_all(tmp_root, ec);

    // Optional verification against a real downloaded sidecar directory if provided (--loop-adapter-dir).
    if (const char* real_dir = loop_adapter_dir; real_dir && *real_dir) {
        const auto real_w = load_qwen4_loop_adapter(real_dir);
        const int rhc = real_w.cfg.hc_count;
        const int rD = real_w.cfg.hidden_size;
        const int rS = rhc * rD;
        const int rRe = real_w.cfg.entry_rank;
        const int rRm = real_w.cfg.mixer_rank;
        const int rrows = 2;
        const auto ranc = rand_vec((size_t) rrows * rS, rng, 1.5f);
        const auto rsp = rand_vec((size_t) rrows * rS, rng, 1.5f);
        float *da = nullptr, *ds = nullptr, *dns = nullptr, *dna = nullptr, *dgs = nullptr, *dgm = nullptr;
        float *dcat = nullptr, *dstat = nullptr, *dlo = nullptr, *ddel = nullptr, *dout = nullptr;
        uint16_t *dea = nullptr, *deb = nullptr;
        ck(cudaMalloc(&da, ranc.size() * 4), "m");
        ck(cudaMalloc(&ds, rsp.size() * 4), "m");
        ck(cudaMalloc(&dns, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dna, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dgs, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dgm, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dcat, (size_t) rrows * 2 * rS * 4), "m");
        ck(cudaMalloc(&dstat, (size_t) rrows * rhc * 2 * 4), "m");
        ck(cudaMalloc(&dlo, (size_t) rrows * std::max(rRe, rRm) * 4), "m");
        ck(cudaMalloc(&ddel, (size_t) rrows * rS * 4), "m");
        ck(cudaMalloc(&dout, (size_t) rrows * rS * 4), "m");
        ck(cudaMalloc(&dea, real_w.entry_a_bf16.size() * 2), "m");
        ck(cudaMalloc(&deb, real_w.entry_b_bf16.size() * 2), "m");
        ck(cudaMemcpy(da, ranc.data(), ranc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(ds, rsp.data(), rsp.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dns, real_w.entry_norm_s.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dna, real_w.entry_norm_a.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dea, real_w.entry_a_bf16.data(), real_w.entry_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(deb, real_w.entry_b_bf16.data(), real_w.entry_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");

        float worst_entry = 0.0f, worst_mixer = 0.0f;
        for (size_t pi = 0; pi < real_w.passes.size(); ++pi) {
            ck(cudaMemcpy(dns, real_w.entry_norm_s.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dgs, real_w.passes[pi].gs_tanh.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dgm, real_w.passes[pi].gm_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_entry_prep(da, ds, dns, dna, dcat, dstat, rD, rhc, rrows, 1e-6f, real_w.cfg.s_hat_mul_ref_rms, st);
            gemv_bf16(dea, dcat, dlo, 2 * rS, rRe, rRe, rrows, st);
            gemv_bf16(deb, dlo, ddel, rRe, rS, rS, rrows, st);
            q4_loop_entry_combine(da, dcat, ddel, dstat, dgs, dgm, dout, rD, rhc, rrows, 1e-6f, real_w.cfg.delta_rms_match, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> got(ranc.size()), del_h(ranc.size());
            ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(del_h.data(), ddel, del_h.size() * 4, cudaMemcpyDeviceToHost), "c");
            // Verify entry combine + rms_match on real weights vs FP64 host reference
            std::vector<float> ref(ranc.size());
            for (int t = 0; t < rrows; ++t) {
                for (int c = 0; c < rhc; ++c) {
                    double ss_s = 0, ss_a = 0, ss_d = 0;
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        ss_s += (double) rsp[i] * rsp[i];
                        ss_a += (double) ranc[i] * ranc[i];
                        ss_d += (double) del_h[i] * del_h[i];
                    }
                    const double rms_s = std::sqrt(ss_s / rD + 1e-6);
                    const double rms_a = std::sqrt(ss_a / rD + 1e-6);
                    const double rms_d = std::sqrt(ss_d / rD + 1e-6);
                    double ss_ns = 0;
                    std::vector<double> ns_v(rD);
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        const size_t wi = (size_t) c * rD + d;
                        ns_v[d] = (double) rsp[i] / rms_s * real_w.entry_norm_s[wi];
                        ss_ns += ns_v[d] * ns_v[d];
                    }
                    const double s_sc = real_w.cfg.s_hat_mul_ref_rms ? rms_a : (rms_a / std::sqrt(ss_ns / rD + 1e-6));
                    const double d_sc = real_w.cfg.delta_rms_match ? (rms_a / rms_d) : 1.0;
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        const size_t wi = (size_t) c * rD + d;
                        ref[i] = (float) ((double) ranc[i] + real_w.passes[pi].gs_tanh[wi] * (ns_v[d] * s_sc - ranc[i]) +
                                          real_w.passes[pi].gm_eff[wi] * (del_h[i] * d_sc));
                    }
                }
            }
            worst_entry = std::max(worst_entry, max_diff(got, ref));

            // Test every mixer layer on real weights
            for (size_t mi = 0; mi < real_w.mixers.size(); ++mi) {
                uint16_t *dma = nullptr, *dmb = nullptr;
                ck(cudaMalloc(&dma, real_w.mixers[mi].mix_a_bf16.size() * 2), "m");
                ck(cudaMalloc(&dmb, real_w.mixers[mi].mix_b_bf16.size() * 2), "m");
                ck(cudaMemcpy(dma, real_w.mixers[mi].mix_a_bf16.data(), real_w.mixers[mi].mix_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dmb, real_w.mixers[mi].mix_b_bf16.data(), real_w.mixers[mi].mix_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dns, real_w.mixers[mi].norm.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dgs, real_w.passes[pi].mixer_gates[mi].one_plus_dkappa_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dgm, real_w.passes[pi].mixer_gates[mi].gamma_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dout, ranc.data(), ranc.size() * 4, cudaMemcpyHostToDevice), "c");
                q4_gr_norm_quant(ds, dns, dcat, nullptr, rD, rhc, rrows, 1e-6f, st);
                gemv_bf16(dma, dcat, dlo, rS, rRm, rRm, rrows, st);
                gemv_bf16(dmb, dlo, ddel, rRm, rS, rS, rrows, st);
                q4_loop_mixer_combine(dout, ddel, dgs, dgm, rD, rhc, rrows, 1e-6f, real_w.cfg.delta_rms_match, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(del_h.data(), ddel, del_h.size() * 4, cudaMemcpyDeviceToHost), "c");
                for (int t = 0; t < rrows; ++t) {
                    for (int c = 0; c < rhc; ++c) {
                        double ss_x = 0, ss_d = 0;
                        for (int d = 0; d < rD; ++d) {
                            const size_t i = (size_t) (t * rhc + c) * rD + d;
                            ss_x += (double) ranc[i] * ranc[i];
                            ss_d += (double) del_h[i] * del_h[i];
                        }
                        const double d_sc = real_w.cfg.delta_rms_match
                                                ? (std::sqrt(ss_x / rD + 1e-6) / std::sqrt(ss_d / rD + 1e-6))
                                                : 1.0;
                        for (int d = 0; d < rD; ++d) {
                            const size_t i = (size_t) (t * rhc + c) * rD + d;
                            const size_t wi = (size_t) c * rD + d;
                            ref[i] = (float) ((double) real_w.passes[pi].mixer_gates[mi].one_plus_dkappa_eff[wi] * ranc[i] +
                                              real_w.passes[pi].mixer_gates[mi].gamma_eff[wi] * (del_h[i] * d_sc));
                        }
                    }
                }
                worst_mixer = std::max(worst_mixer, max_diff(got, ref));
                cudaFree(dma); cudaFree(dmb);
            }
        }
        cudaFree(da); cudaFree(ds); cudaFree(dns); cudaFree(dna); cudaFree(dgs); cudaFree(dgm);
        cudaFree(dcat); cudaFree(dstat); cudaFree(dlo); cudaFree(ddel); cudaFree(dout); cudaFree(dea); cudaFree(deb);
        if (worst_entry > 1e-5f || worst_mixer > 1e-5f) {
            std::fprintf(stderr, "FAIL real loop adapter GPU parity: entry=%.2e mixer=%.2e\n", worst_entry, worst_mixer);
            std::exit(1);
        }
        std::printf("PASS real loop adapter GPU parity (%s): core=L%d..L%d, T=%d, hc=%d, D=%d, R=%d, "
                    "mixers=%zu, entry_diff=%.2e, mixer_diff=%.2e\n",
                    real_dir, real_w.cfg.core_start, real_w.cfg.core_end - 1, real_w.cfg.num_passes,
                    rhc, rD, rRe, real_w.mixers.size(), worst_entry, worst_mixer);
    }

    std::printf("PASS loop_adapter_loader (mlx==sushi_compat exact, LoRA guard, GPU entry max_diff=%.2e)\n", md);
}
#endif

void test_route_rows_nan_safety(cudaStream_t st) {
    // Regression test for #444: route_rows must NEVER emit out-of-bounds expert IDs (at == n_expert)
    // when router logits contain NaN or +/-INFINITY, and must remain exact on finite logits.
    constexpr int n_expert = 256;
    constexpr int n_used = 8;
    constexpr int rows = 5;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();

    std::vector<float> h_logits((size_t) rows * n_expert, 0.0f);
    // Row 0: all NaN
    for (int e = 0; e < n_expert; ++e) h_logits[0 * n_expert + e] = qnan;
    // Row 1: all -INFINITY
    for (int e = 0; e < n_expert; ++e) h_logits[1 * n_expert + e] = ninf;
    // Row 2: 3 finite entries, rest NaN
    for (int e = 0; e < n_expert; ++e) h_logits[2 * n_expert + e] = qnan;
    h_logits[2 * n_expert + 7] = 2.0f;
    h_logits[2 * n_expert + 42] = 5.0f;
    h_logits[2 * n_expert + 200] = 3.0f;
    // Row 3: +INFINITY + finite
    for (int e = 0; e < n_expert; ++e) h_logits[3 * n_expert + e] = float(e) * 0.01f;
    h_logits[3 * n_expert + 13] = pinf;
    // Row 4: all finite (strictly increasing -> top-8 must be 255..248)
    for (int e = 0; e < n_expert; ++e) h_logits[4 * n_expert + e] = float(e) * 0.05f;

    float *d_logits = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "route d_logits");
    ck(cudaMalloc(&d_ids, (size_t) rows * n_used * sizeof(int32_t)), "route d_ids");
    ck(cudaMalloc(&d_w, (size_t) rows * n_used * sizeof(float)), "route d_w");
    ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "route h2d");

    for (int gate : {0, 1, 2, 3}) {
        route_rows(d_logits, n_expert, n_used, rows, gate, 1.0f, nullptr, nullptr, true, 0.0f, d_ids, d_w, st);
        ck(cudaStreamSynchronize(st), "route sync");
        std::vector<int32_t> h_ids((size_t) rows * n_used);
        std::vector<float> h_w((size_t) rows * n_used);
        ck(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "route ids d2h");
        ck(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "route w d2h");
        for (int r = 0; r < rows; ++r) {
            std::vector<uint8_t> seen(n_expert, 0);
            for (int k = 0; k < n_used; ++k) {
                const int32_t id = h_ids[(size_t) r * n_used + k];
                const float wt = h_w[(size_t) r * n_used + k];
                if (id < 0 || id >= n_expert || seen[(size_t) id] || !std::isfinite(wt)) {
                    std::fprintf(stderr, "FAIL route_rows_nan_safety (gate=%d row=%d k=%d): id=%d w=%.6g\n",
                                 gate, r, k, id, wt);
                    std::exit(1);
                }
                seen[(size_t) id] = 1;
            }
        }
        // Row 4 finite check: top-8 experts must be 255, 254, ..., 248 in order
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[(size_t) 4 * n_used + k] != n_expert - 1 - k) {
                std::fprintf(stderr, "FAIL route_rows_nan_safety finite order (gate=%d k=%d): got %d want %d\n",
                             gate, k, h_ids[(size_t) 4 * n_used + k], n_expert - 1 - k);
                std::exit(1);
            }
        }
    }
    cudaFree(d_w);
    cudaFree(d_ids);
    cudaFree(d_logits);
    std::printf("PASS route_rows_nan_safety (gates=0/1/2/3, NaN/-inf/+inf/finite)\n");
}

// q4_head2_pack + q4_head2_pick against the exact Q6_K product on the host: the pick is the best row of the exact
// scores (a near tie may go to the other row), and its probability is the softmax's (the model's own output matrix
// gave 0.009 off on average)
float h2_q6k_host(const uint8_t* b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    __half_raw hr;
    std::memcpy(&hr.x, b + 208, 2);
    const float d = __half2float(__half(hr));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

void test_head2_pick(cudaStream_t st) {
    std::mt19937 rng(4242);   // its own: the other tests' draws do not change its inputs
    const int n_in = 2048, nb = n_in / 256;
    const int64_t n_rows = 5000;   // not a whole number of score blocks
    std::vector<uint8_t> head((size_t) n_rows * nb * 210);
    std::uniform_int_distribution<int> byte(0, 255), scale(-64, 64);
    for (int64_t r = 0; r < n_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * nb + b) * 210;
            for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) byte(rng);
            for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) scale(rng);
            const __half d = __float2half(0.0005f);
            std::memcpy(blk + 208, &d, 2);
        }
    void *d_head = nullptr, *d_copy = nullptr, *d_scr = nullptr;
    float* d_x = nullptr;
    Likeliest* d_out = nullptr;
    ck(cudaMalloc(&d_head, head.size()), "m");
    ck(cudaMalloc(&d_copy, q4_head2_bytes(n_rows)), "m");
    ck(cudaMalloc(&d_scr, q4_head2_scratch_bytes(n_rows)), "m");
    ck(cudaMalloc(&d_x, n_in * sizeof(float)), "m");
    ck(cudaMalloc(&d_out, sizeof(Likeliest)), "m");
    ck(cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice), "c");
    q4_head2_pack(d_head, n_in, n_rows, d_copy, st);
    // half the trials: x leans towards one row, as a model's output does towards its likely token (a clear best, the
    // probability checked to 0.05); the other half: x at random, uniform rows' worst case for the copy (the best
    // checked, the probability only to 0.25: rows near the best that the copy scores low count at the copy's score)
    int exact = 0;
    const int trials = 20;
    for (int t = 0; t < trials; ++t) {
        const bool lean = t % 2 == 0;
        auto x = rand_vec(n_in, rng, 1.0f);
        const int64_t planted = (int64_t) (rng() % (uint32_t) n_rows);
        if (lean) {
            double nn = 0.0;
            std::vector<float> w((size_t) n_in);
            for (int i = 0; i < n_in; ++i) {
                w[(size_t) i] = h2_q6k_host(head.data() + ((size_t) planted * nb + i / 256) * 210, i % 256);
                nn += (double) w[(size_t) i] * w[(size_t) i];
            }
            for (int i = 0; i < n_in; ++i) x[(size_t) i] = 0.3f * x[(size_t) i] + (float) (40.0 * w[(size_t) i] / nn);
        }
        ck(cudaMemcpyAsync(d_x, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice, st), "c");
        q4_head2_pick(d_copy, d_head, d_x, n_rows, d_scr, d_out, st);
        Likeliest got{};
        ck(cudaMemcpyAsync(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost, st), "c");
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<double> lg((size_t) n_rows);
        int64_t best = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            double a = 0.0;
            for (int i = 0; i < n_in; ++i)
                a += (double) h2_q6k_host(head.data() + ((size_t) r * nb + i / 256) * 210, i % 256) * x[(size_t) i];
            lg[(size_t) r] = a;
            if (a > lg[(size_t) best]) best = r;
        }
        double z = 0.0;
        for (double v : lg) z += std::exp(v - lg[(size_t) best]);
        const double p_ref = 1.0 / z, p_tol = lean ? 0.05 : 0.25;
        // leaning: the planted row, exactly; random: any row (a miss of the exact best counts below, 2 allowed)
        if (got.token < 0 || got.token >= n_rows || std::fabs(got.prob - p_ref) > p_tol ||
            (lean && (got.token != planted || lg[(size_t) best] - lg[(size_t) got.token] > 1e-3))) {
            std::fprintf(stderr, "FAIL q4_head2_pick trial %d (%s): token %d (%.5f) prob %.4f, best %lld (%.5f) prob %.4f\n",
                         t, lean ? "leaning" : "random", got.token,
                         got.token >= 0 && got.token < n_rows ? lg[(size_t) got.token] : 0.0, got.prob, (long long) best,
                         lg[(size_t) best], p_ref);
            std::exit(1);
        }
        exact += got.token == best;
    }
    if (exact < trials - 2) {
        std::fprintf(stderr, "FAIL q4_head2_pick: the exact best in %d of %d trials\n", exact, trials);
        std::exit(1);
    }
    cudaFree(d_head); cudaFree(d_copy); cudaFree(d_scr); cudaFree(d_x); cudaFree(d_out);
    std::printf("PASS head2_pick (%d of %d the exact best; probabilities within 0.05 leaning, 0.25 random)\n", exact,
                trials);
}

#if !defined(STRATA_GPU_METAL)
uint8_t ref_f32_to_ue4m3_fp64(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    int best = 0;
    double best_d = std::fabs((double) x);
    for (int c = 1; c < 0x7F; ++c) {
        const double v = (double) kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        const double d = std::fabs((double) x - v);
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best_d = d;
            best = c;
        }
    }
    return (uint8_t) best;
}

void test_kv_nvfp4(std::mt19937& rng, cudaStream_t st) {
    // [1/6] Exhaustive CPU codec + IEEE FP16 exactness vs FP64
    for (int c = 0; c < 0x7F; ++c) {
        const float v = kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        if (kv_nvfp4_f32_to_ue4m3(v) != (uint8_t) c) {
            std::fprintf(stderr, "FAIL kv_nvfp4: UE4M3 round-trip mismatch at %d\n", c);
            std::exit(1);
        }
        if (c + 1 < 0x7F) {
            const float v1 = kv_nvfp4_ue4m3_to_f32((uint8_t) (c + 1));
            const float mid = 0.5f * (v + v1);
            const float tests[3] = {mid, std::nextafterf(mid, 0.0f), std::nextafterf(mid, 1000.0f)};
            for (float tv : tests) {
                if (kv_nvfp4_f32_to_ue4m3(tv) != ref_f32_to_ue4m3_fp64(tv)) {
                    std::fprintf(stderr, "FAIL kv_nvfp4: UE4M3 midpoint mismatch at c=%d tv=%g\n", c, tv);
                    std::exit(1);
                }
            }
        }
        for (int q = 0; q < 16; ++q) {
            const double p64 = (double) kv_nvfp4_e2m1_to_f32((uint8_t) q) * (double) v;
            const __half h = __float2half((float) p64);
            const double p16 = (double) __half2float(h);
            if (p64 != p16) {
                std::fprintf(stderr, "FAIL kv_nvfp4: E2M1*UE4M3 not exact in FP16 at c=%d q=%d (%.10g vs %.10g)\n",
                             c, q, p64, p16);
                std::exit(1);
            }
        }
    }
    struct E2Case { float x; uint8_t want; };
    const E2Case e2_cases[] = {
        {0.0f, 0}, {0.25f, 0}, {0.26f, 1}, {0.74f, 1}, {0.75f, 2}, {1.25f, 2}, {1.26f, 3},
        {1.74f, 3}, {1.75f, 4}, {2.50f, 4}, {2.51f, 5}, {3.49f, 5}, {3.50f, 6}, {5.00f, 6}, {5.01f, 7},
        {-0.25f, 8}, {-0.75f, 10}, {-1.75f, 12}, {-3.50f, 14}, {-6.0f, 15},
        {std::numeric_limits<float>::quiet_NaN(), 0},
    };
    for (const auto& tc : e2_cases) {
        if (kv_nvfp4_f32_to_e2m1(tc.x) != tc.want) {
            std::fprintf(stderr, "FAIL kv_nvfp4: E2M1(%g)=%u want %u\n", tc.x, kv_nvfp4_f32_to_e2m1(tc.x), tc.want);
            std::exit(1);
        }
    }
    if (kv_nvfp4_bytes_per_head(256) != 144 || kv_nvfp4_bytes_per_row(2, 256) * 2 != 576) {
        std::fprintf(stderr, "FAIL kv_nvfp4: unexpected layout byte sizes\n");
        std::exit(1);
    }

    // [2/6] GPU store (direct + _at + non-16-multiple chunks + ring wrap) bitwise exact vs CPU reference
    const int n_kv = 2, head_dim = 256;
    const size_t head_b = kv_nvfp4_bytes_per_head(head_dim);
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    const int T = 131;  // non-16-multiple, crosses 64-key and 32-key block boundaries
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_K((size_t) T * n_kv * head_dim), h_V((size_t) T * n_kv * head_dim);
    for (float& x : h_K) x = nd(rng);
    for (float& x : h_V) x = nd(rng);
    // Inject all-zero and large-outlier sub-blocks
    for (int i = 0; i < 16; ++i) h_K[i] = 0.0f;
    h_K[16] = 35.0f;
    h_V[32] = -28.0f;
    h_K[(size_t) (T - 1) * n_kv * head_dim + 240] = 2600.0f;  // saturates UE4M3 scale clamp

    std::vector<uint8_t> ref_k((size_t) T * row_b, 0), ref_v((size_t) T * row_b, 0);
    std::vector<float> deq_k(h_K.size()), deq_v(h_V.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_kv; ++h) {
            const size_t foff = ((size_t) t * n_kv + h) * head_dim;
            const size_t boff = ((size_t) t * n_kv + h) * head_b;
            kv_nvfp4_quantize_head_host(h_K.data() + foff, head_dim, ref_k.data() + boff);
            kv_nvfp4_quantize_head_host(h_V.data() + foff, head_dim, ref_v.data() + boff);
            kv_nvfp4_dequantize_head_host(ref_k.data() + boff, head_dim, deq_k.data() + foff);
            kv_nvfp4_dequantize_head_host(ref_v.data() + boff, head_dim, deq_v.data() + foff);
        }
    }

    float *d_K = nullptr, *d_V = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    long long* d_at = nullptr;
    ck(cudaMalloc(&d_K, h_K.size() * 4), "m");
    ck(cudaMalloc(&d_V, h_V.size() * 4), "m");
    ck(cudaMalloc(&d_knv, ref_k.size()), "m");
    ck(cudaMalloc(&d_vnv, ref_v.size()), "m");
    ck(cudaMalloc(&d_at, sizeof(long long)), "m");
    ck(cudaMemset(d_knv, 0, ref_k.size()), "z");
    ck(cudaMemset(d_vnv, 0, ref_v.size()), "z");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "c");

    // Multi-turn non-16-multiple append: 19 (direct) + 13 (_at) + 7 (direct) + 37 (_at) + 55 (direct) = 131
    const int chunks[5] = {19, 13, 7, 37, 55};
    int cur = 0;
    for (int ci = 0; ci < 5; ++ci) {
        const int m = chunks[ci];
        const float* kc = d_K + (size_t) cur * n_kv * head_dim;
        const float* vc = d_V + (size_t) cur * n_kv * head_dim;
        if ((ci & 1) == 0) {
            q4_kv_store_nvfp4(kc, vc, d_knv, d_vnv, n_kv, head_dim, cur, m, st);
        } else {
            const long long p = cur;
            ck(cudaMemcpyAsync(d_at, &p, sizeof(p), cudaMemcpyHostToDevice, st), "c");
            q4_kv_store_nvfp4_at(kc, vc, d_knv, d_vnv, n_kv, head_dim, d_at, m, 0, st);
        }
        cur += m;
    }
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint8_t> got_k(ref_k.size()), got_v(ref_v.size());
    ck(cudaMemcpy(got_k.data(), d_knv, ref_k.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_v.data(), d_vnv, ref_v.size(), cudaMemcpyDeviceToHost), "c");
    if (got_k != ref_k || got_v != ref_v) {
        std::fprintf(stderr, "FAIL kv_nvfp4: GPU store mismatch vs CPU host reference\n");
        std::exit(1);
    }

    // Ring-wrap store check (ring = 37, storing 55 rows from pos 19)
    const int ring = 37;
    uint8_t *d_rk = nullptr, *d_rv = nullptr;
    ck(cudaMalloc(&d_rk, (size_t) ring * row_b), "m");
    ck(cudaMalloc(&d_rv, (size_t) ring * row_b), "m");
    ck(cudaMemset(d_rk, 0, (size_t) ring * row_b), "z");
    ck(cudaMemset(d_rv, 0, (size_t) ring * row_b), "z");
    const long long ring_pos = 19;
    ck(cudaMemcpyAsync(d_at, &ring_pos, sizeof(ring_pos), cudaMemcpyHostToDevice, st), "c");
    q4_kv_store_nvfp4_at(d_K + (size_t) 19 * n_kv * head_dim, d_V + (size_t) 19 * n_kv * head_dim,
                         d_rk, d_rv, n_kv, head_dim, d_at, 55, ring, st);
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint8_t> got_rk((size_t) ring * row_b), got_rv((size_t) ring * row_b);
    ck(cudaMemcpy(got_rk.data(), d_rk, got_rk.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_rv.data(), d_rv, got_rv.size(), cudaMemcpyDeviceToHost), "c");
    for (int t = 19 + 55 - ring; t < 19 + 55; ++t) {
        const size_t slot = (size_t) (t % ring);
        if (std::memcmp(got_rk.data() + slot * row_b, ref_k.data() + (size_t) t * row_b, row_b) != 0 ||
            std::memcmp(got_rv.data() + slot * row_b, ref_v.data() + (size_t) t * row_b, row_b) != 0) {
            std::fprintf(stderr, "FAIL kv_nvfp4: ring-wrap store mismatch at t=%d\n", t);
            std::exit(1);
        }
    }
    cudaFree(d_rk);
    cudaFree(d_rv);

    // Non-32-multiple head_dim (48 = 3*16): exercises warp-rounded blockDim (64) without partial-warp shfl UB
    {
        const int hd48 = 48, nkv48 = 2, rows48 = 5;
        const size_t hb48 = kv_nvfp4_bytes_per_head(hd48);
        const size_t rb48 = kv_nvfp4_bytes_per_row(nkv48, hd48);
        std::vector<float> hk48((size_t) rows48 * nkv48 * hd48), hv48((size_t) rows48 * nkv48 * hd48);
        for (float& x : hk48) x = nd(rng);
        for (float& x : hv48) x = nd(rng);
        std::vector<uint8_t> rk48((size_t) rows48 * rb48, 0), rv48((size_t) rows48 * rb48, 0);
        for (int t = 0; t < rows48; ++t) {
            for (int h = 0; h < nkv48; ++h) {
                const size_t fo = ((size_t) t * nkv48 + h) * hd48;
                const size_t bo = ((size_t) t * nkv48 + h) * hb48;
                kv_nvfp4_quantize_head_host(hk48.data() + fo, hd48, rk48.data() + bo);
                kv_nvfp4_quantize_head_host(hv48.data() + fo, hd48, rv48.data() + bo);
            }
        }
        float *dk48 = nullptr, *dv48 = nullptr;
        uint8_t *dqk48 = nullptr, *dqv48 = nullptr;
        ck(cudaMalloc(&dk48, hk48.size() * 4), "m");
        ck(cudaMalloc(&dv48, hv48.size() * 4), "m");
        ck(cudaMalloc(&dqk48, rk48.size()), "m");
        ck(cudaMalloc(&dqv48, rv48.size()), "m");
        ck(cudaMemcpy(dk48, hk48.data(), hk48.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dv48, hv48.data(), hv48.size() * 4, cudaMemcpyHostToDevice), "c");
        q4_kv_store_nvfp4(dk48, dv48, dqk48, dqv48, nkv48, hd48, 0, 2, st);
        const long long p48 = 2;
        ck(cudaMemcpyAsync(d_at, &p48, sizeof(p48), cudaMemcpyHostToDevice, st), "c");
        q4_kv_store_nvfp4_at(dk48 + (size_t) 2 * nkv48 * hd48, dv48 + (size_t) 2 * nkv48 * hd48,
                             dqk48, dqv48, nkv48, hd48, d_at, rows48 - 2, 0, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> gk48(rk48.size()), gv48(rv48.size());
        ck(cudaMemcpy(gk48.data(), dqk48, rk48.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(gv48.data(), dqv48, rv48.size(), cudaMemcpyDeviceToHost), "c");
        cudaFree(dk48); cudaFree(dv48); cudaFree(dqk48); cudaFree(dqv48);
        if (gk48 != rk48 || gv48 != rv48) {
            std::fprintf(stderr, "FAIL kv_nvfp4: head_dim=48 GPU store mismatch vs CPU host reference\n");
            std::exit(1);
        }
    }

    // Helper: FP64 reference attention over dequantized NVFP4 KV
    auto ref_qsa_fp64 = [&](const std::vector<float>& Q, int n_head, const std::vector<int32_t>& ids,
                            const std::vector<int32_t>& cnts, int sel_cap, int rows, float scale) {
        const int G = n_head / n_kv;
        std::vector<float> out((size_t) rows * n_head * head_dim, 0.0f);
        for (int qi = 0; qi < rows; ++qi) {
            const int w = cnts[(size_t) qi];
            if (w <= 0) continue;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / G;
                std::vector<double> sc((size_t) w);
                double mx = -1e300;
                for (int i = 0; i < w; ++i) {
                    const int cell = ids[(size_t) qi * sel_cap + i];
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d)
                        dot += (double) Q[((size_t) qi * n_head + h) * head_dim + d] *
                               (double) deq_k[((size_t) cell * n_kv + kvh) * head_dim + d];
                    sc[(size_t) i] = dot * (double) scale;
                    if (sc[(size_t) i] > mx) mx = sc[(size_t) i];
                }
                double ls = 0.0;
                for (int i = 0; i < w; ++i) { sc[(size_t) i] = std::exp(sc[(size_t) i] - mx); ls += sc[(size_t) i]; }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < w; ++i) {
                        const int cell = ids[(size_t) qi * sel_cap + i];
                        acc += sc[(size_t) i] * (double) deq_v[((size_t) cell * n_kv + kvh) * head_dim + d];
                    }
                    out[((size_t) qi * n_head + h) * head_dim + d] = (float) (acc / ls);
                }
            }
        }
        return out;
    };

    const float scale = 1.0f / std::sqrt((float) head_dim);

    // [3/6 & 4/6] QSA NVFP4 decode (split-K) + prefill (SM80+ FP16 Tensor Core AND SIMT fallback) for G=8 and G=16
    for (int n_head : {16, 32}) {
        const int sel_cap = T;
        const int nq_dec = 13;  // non-16-multiple <= 16 -> split-K decode
        const int nq_pf = 23;   // non-16-multiple > 16 -> SM80+ TC prefill
        const int dec_lens[13] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 131};
        const int pf_lens[23]  = {0, 1, 3, 7, 15, 16, 17, 29, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 95, 97, 113, 127, 131};

        auto run_qsa_case = [&](int rows, const int* lens, bool force_simt, const char* label, float tol) {
            std::vector<float> h_Q((size_t) rows * n_head * head_dim);
            for (float& x : h_Q) x = nd(rng) * 0.5f;
            std::vector<int32_t> h_ids((size_t) rows * sel_cap, -1);
            std::vector<int32_t> h_cnt((size_t) rows);
            for (int qi = 0; qi < rows; ++qi) {
                h_cnt[(size_t) qi] = lens[qi];
                for (int i = 0; i < lens[qi]; ++i) h_ids[(size_t) qi * sel_cap + i] = (i * 11 + qi * 5) % T;
            }
            auto ref = ref_qsa_fp64(h_Q, n_head, h_ids, h_cnt, sel_cap, rows, scale);

            float *d_q = nullptr, *d_out = nullptr, *d_part = nullptr;
            int32_t *d_ids = nullptr, *d_cnt = nullptr;
            const size_t part_f = (size_t) 16 * n_head * 4 * (head_dim + 2);
            ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
            ck(cudaMalloc(&d_out, ref.size() * 4), "m");
            ck(cudaMalloc(&d_part, part_f * 4), "m");
            ck(cudaMalloc(&d_ids, h_ids.size() * 4), "m");
            ck(cudaMalloc(&d_cnt, h_cnt.size() * 4), "m");
            ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemset(d_out, 0, ref.size() * 4), "z");

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(0);
#endif
            q4_qsa_attend_nvfp4_tc(!force_simt);
            q4_qsa_attend_nvfp4(d_q, d_knv, d_vnv, d_ids, sel_cap, d_cnt, d_out, d_part, part_f,
                                head_dim, n_head, n_kv, rows, scale, 0, st);
            q4_qsa_attend_nvfp4_tc(true);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(-1);
#endif
            ck(cudaStreamSynchronize(st), "sync");

            std::vector<float> got(ref.size());
            ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            const float md = max_diff(got, ref);
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_part); cudaFree(d_ids); cudaFree(d_cnt);
            if (md > tol || !std::isfinite(md)) {
                std::fprintf(stderr, "FAIL kv_nvfp4 %s (n_head=%d): max_diff=%.3e (> %.3e)\n", label, n_head, md, tol);
                std::exit(1);
            }
        };

        run_qsa_case(nq_dec, dec_lens, false, "qsa_decode_split", 1e-4f);
        run_qsa_case(nq_pf, pf_lens, false, "qsa_prefill_tc", 5e-4f);
        run_qsa_case(nq_pf, pf_lens, true, "qsa_prefill_simt", 1e-4f);
    }

    // [5/6 & 6/6] Dense NVFP4 decode (direct pos, device at+room, whole+ml_out split-piece merge, multi-turn) & prefill
    {
        const int n_head = 16;
        const int G = n_head / n_kv;
        auto ref_dense_fp64 = [&](const std::vector<float>& Q, int pos, int rows, bool whole,
                                  std::vector<float>* ref_ml = nullptr) {
            std::vector<float> out((size_t) rows * n_head * head_dim, 0.0f);
            if (ref_ml) ref_ml->assign((size_t) rows * n_head * 2, 0.0f);
            for (int qi = 0; qi < rows; ++qi) {
                const int nv = whole ? (pos + rows) : (pos + qi + 1);
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / G;
                    std::vector<double> sc((size_t) nv);
                    double mx = -1e300;
                    for (int c = 0; c < nv; ++c) {
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d)
                            dot += (double) Q[((size_t) qi * n_head + h) * head_dim + d] *
                                   (double) deq_k[((size_t) c * n_kv + kvh) * head_dim + d];
                        sc[(size_t) c] = dot * (double) scale;
                        if (sc[(size_t) c] > mx) mx = sc[(size_t) c];
                    }
                    double ls = 0.0;
                    for (int c = 0; c < nv; ++c) { sc[(size_t) c] = std::exp(sc[(size_t) c] - mx); ls += sc[(size_t) c]; }
                    if (ref_ml) {
                        const size_t r = (size_t) qi * n_head + h;
                        (*ref_ml)[2 * r + 0] = (float) mx;
                        (*ref_ml)[2 * r + 1] = (float) ls;
                    }
                    for (int d = 0; d < head_dim; ++d) {
                        double acc = 0.0;
                        for (int c = 0; c < nv; ++c)
                            acc += sc[(size_t) c] * (double) deq_v[((size_t) c * n_kv + kvh) * head_dim + d];
                        out[((size_t) qi * n_head + h) * head_dim + d] = (float) (acc / ls);
                    }
                }
            }
            return out;
        };

        const size_t part_f = (size_t) 16 * n_head * 8 * (head_dim + 2);
        float *d_part = nullptr;
        ck(cudaMalloc(&d_part, part_f * 4), "m");

        // Multi-turn dense sequence: turn 1 prefill (pos=0, rows=29), turn 2 decode (pos=29, rows=4 via at+room=128),
        // turn 3 continuation (pos=65, rows=1 via at+room=131), turn 4 full tail (pos=102, rows=29)
        struct DenseCase { int pos; int rows; bool use_at; int room; bool whole; };
        const DenseCase cases[] = {
            {0, 29, false, 0, false},
            {29, 4, true, 128, false},
            {65, 1, true, 131, false},
            {95, 7, false, 0, true},
            {102, 29, false, 0, false},
        };
        for (const auto& dc : cases) {
            std::vector<float> h_Q((size_t) dc.rows * n_head * head_dim);
            for (float& x : h_Q) x = nd(rng) * 0.5f;
            std::vector<float> ref_ml;
            auto ref = ref_dense_fp64(h_Q, dc.pos, dc.rows, dc.whole, &ref_ml);

            float *d_q = nullptr, *d_out = nullptr, *d_ml = nullptr;
            ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
            ck(cudaMalloc(&d_out, ref.size() * 4), "m");
            ck(cudaMalloc(&d_ml, ref_ml.size() * 4), "m");
            ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
            if (dc.use_at) {
                const long long p = dc.pos;
                ck(cudaMemcpyAsync(d_at, &p, sizeof(p), cudaMemcpyHostToDevice, st), "c");
            }
            q4_attend_nvfp4(d_q, d_knv, d_vnv, dc.pos, dc.rows, d_out, d_part, part_f,
                            head_dim, n_head, n_kv, scale, st, dc.whole, dc.use_at ? d_at : nullptr, dc.room, 0, d_ml);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> got(ref.size()), got_ml(ref_ml.size());
            ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_ml.data(), d_ml, got_ml.size() * 4, cudaMemcpyDeviceToHost), "c");
            const float md = max_diff(got, ref);
            const float md_ml = max_diff(got_ml, ref_ml);
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_ml);
            if (md > 1e-4f || md_ml > 5e-4f) {
                std::fprintf(stderr, "FAIL kv_nvfp4 dense (pos=%d rows=%d at=%d whole=%d): out=%.3e ml=%.3e\n",
                             dc.pos, dc.rows, (int) dc.use_at, (int) dc.whole, md, md_ml);
                std::exit(1);
            }
        }

        // Verify two-piece merge_attn_piece() matches full dense attention across a non-16-multiple split (73 + 58 = 131)
        const int split = 73;
        const int rows_m = 5;
        std::vector<float> h_Q((size_t) rows_m * n_head * head_dim);
        for (float& x : h_Q) x = nd(rng) * 0.5f;
        auto ref_full = ref_dense_fp64(h_Q, T - rows_m, rows_m, false);
        float *d_q = nullptr, *d_out1 = nullptr, *d_out2 = nullptr, *d_ml1 = nullptr, *d_ml2 = nullptr;
        ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
        ck(cudaMalloc(&d_out1, ref_full.size() * 4), "m");
        ck(cudaMalloc(&d_out2, ref_full.size() * 4), "m");
        ck(cudaMalloc(&d_ml1, (size_t) rows_m * n_head * 2 * 4), "m");
        ck(cudaMalloc(&d_ml2, (size_t) rows_m * n_head * 2 * 4), "m");
        ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
        // Piece 1: keys [0..split-1], all rows see all `split` keys (whole=true, pos=split-rows_m)
        q4_attend_nvfp4(d_q, d_knv, d_vnv, split - rows_m, rows_m, d_out1, d_part, part_f,
                        head_dim, n_head, n_kv, scale, st, true, nullptr, 0, 0, d_ml1);
        // Piece 2: keys [split..T-1], causal starting at (T - rows_m) - split
        q4_attend_nvfp4(d_q, d_knv + (size_t) split * row_b, d_vnv + (size_t) split * row_b,
                        (T - rows_m) - split, rows_m, d_out2, d_part, part_f,
                        head_dim, n_head, n_kv, scale, st, false, nullptr, 0, 0, d_ml2);
        merge_attn_piece(d_out1, d_ml1, d_out2, d_ml2, rows_m, n_head, head_dim, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> got_merged(ref_full.size());
        ck(cudaMemcpy(got_merged.data(), d_out1, got_merged.size() * 4, cudaMemcpyDeviceToHost), "c");
        const float md_merge = max_diff(got_merged, ref_full);
        cudaFree(d_q); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_ml1); cudaFree(d_ml2); cudaFree(d_part);
        if (md_merge > 1e-4f) {
            std::fprintf(stderr, "FAIL kv_nvfp4 two-piece merge: max_diff=%.3e\n", md_merge);
            std::exit(1);
        }
    }

    cudaFree(d_K); cudaFree(d_V); cudaFree(d_knv); cudaFree(d_vnv); cudaFree(d_at);
    std::printf("PASS kv_nvfp4 (codec/FP16-exact, store+ring, QSA split-K/TC/SIMT G=8&16, dense+at+merge)\n");
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// ---- Opt-in 4-bit (Q4_0) draft LM head & 106K curated vocab remapping unit tests ----

void quant_q4_0_host_blk(const float* v, uint8_t* dst18) {
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        if (a > amax) { amax = a; mx = v[i]; }
    }
    const float d = mx / -8.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const __half dh = __float2half(d);
    std::memcpy(dst18, &dh, 2);
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) (v[i] * inv + 8.5f);
        int q1 = (int) (v[i + 16] * inv + 8.5f);
        q0 = std::max(0, std::min(15, q0));
        q1 = std::max(0, std::min(15, q1));
        dst18[2 + i] = (uint8_t) (q0 | (q1 << 4));
    }
}

void quant_q8_0_host_blk(const float* v, uint8_t* dst34) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const __half dh = __float2half(d);
    std::memcpy(dst34, &dh, 2);
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::nearbyint(v[i] * inv);
        q = std::max(-127, std::min(127, q));
        dst34[2 + i] = (uint8_t) (int8_t) q;
    }
}

void quant_act_host(const float* x, int n_in, std::vector<int8_t>& xq, std::vector<double>& xd) {
    const int nb = n_in / 32;
    xq.resize((size_t) n_in);
    xd.resize((size_t) nb);
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xd[(size_t) b] = (double) d;
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::nearbyint(x[b * 32 + i] * inv);
            q = std::max(-127, std::min(127, q));
            xq[(size_t) b * 32 + i] = (int8_t) q;
        }
    }
}

double q4_0_dot_q8_fp64(const uint8_t* w_q4_row, const int8_t* xq, const double* xd, int n_in) {
    const int nb = n_in / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_q4_row + (size_t) b * 18u;
        __half_raw hr;
        std::memcpy(&hr.x, blk, 2);
        const double dw = (double) __half2float(__half(hr));
        int64_t isum = 0;
        for (int i = 0; i < 16; ++i) {
            const int q0 = (blk[2 + i] & 15) - 8;
            const int q1 = (blk[2 + i] >> 4) - 8;
            isum += (int64_t) q0 * xq[(size_t) b * 32 + i];
            isum += (int64_t) q1 * xq[(size_t) b * 32 + 16 + i];
        }
        acc += dw * xd[(size_t) b] * (double) isum;
    }
    return acc;
}

void test_draft_head_q4_and_vocab(cudaStream_t st) {
    namespace fs = std::filesystem;
    std::mt19937 rng(20261206);
    std::normal_distribution<float> nd(0.0f, 0.12f);

    // 1. Exact Q4_0 x Q8_0 FP64 parity + unquantized FP64 cosine/argmax accuracy across source types & shapes:
    //    - n_in = 2048 (fast c=1 register path AND multi-col c=3,7 smem path), unaligned tail n_rows = 4103
    //    - n_in = 2560 (multi-K-tile nb=80 > 64), n_rows = 517, c=1,2,7, non-unit scale = 0.75f
    //    - source formats: F32 (0), BF16 (30), Q8_0 (8), Q6_K (14), lossless Q4_0 (2)
    struct ShapeCase { int n_in; int64_t n_rows; uint32_t src_type; float scale; std::vector<int> cols; const char* tag; };
    const ShapeCase cases[] = {
        {2048, 4103, 0u,  1.0f,  {1, 3, 7}, "F32_N2048_R4103"},
        {2048, 1031, 30u, 1.0f,  {1, 7},    "BF16_N2048_R1031"},
        {2048, 1031, 8u,  1.0f,  {1, 7},    "Q8_0_N2048_R1031"},
        {2048, 1031, 14u, 1.0f,  {1, 7},    "Q6_K_N2048_R1031"},
        {2048, 1031, 2u,  1.0f,  {1, 7},    "Q4_0_N2048_R1031"},
        {2560, 517,  0u,  0.75f, {1, 2, 7}, "F32_N2560_R517_scale075"},
    };
    for (const ShapeCase& cs : cases) {
        const int n_in = cs.n_in, nb = n_in / 32;
        const int64_t n_rows = cs.n_rows;
        std::vector<float> w_f32((size_t) n_rows * n_in);
        std::vector<uint8_t> src_raw;
        if (cs.src_type == 14u) {
            // Synthetic Q6_K rows
            const int nsb = n_in / 256;
            src_raw.resize((size_t) n_rows * nsb * 210u);
            std::uniform_int_distribution<int> ub(0, 255), sc(-64, 64);
            for (int64_t r = 0; r < n_rows; ++r) {
                for (int b = 0; b < nsb; ++b) {
                    uint8_t* blk = src_raw.data() + ((size_t) r * nsb + b) * 210u;
                    for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) ub(rng);
                    for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) sc(rng);
                    const __half d = __float2half(0.0005f);
                    std::memcpy(blk + 208, &d, 2);
                }
                for (int i = 0; i < n_in; ++i)
                    w_f32[(size_t) r * n_in + i] =
                        h2_q6k_host(src_raw.data() + ((size_t) r * nsb + i / 256) * 210u, i % 256);
            }
        } else {
            for (float& v : w_f32) v = nd(rng);
            if (cs.src_type == 0u) {
                src_raw.resize(w_f32.size() * 4u);
                std::memcpy(src_raw.data(), w_f32.data(), src_raw.size());
            } else if (cs.src_type == 30u) {
                src_raw.resize(w_f32.size() * 2u);
                for (size_t i = 0; i < w_f32.size(); ++i) {
                    const uint16_t bf = qwen4_loop_detail::f32_to_bf16_rne(w_f32[i]);
                    std::memcpy(src_raw.data() + i * 2u, &bf, 2);
                    w_f32[i] = qwen4_loop_detail::bf16_to_f32_scalar(bf);
                }
            } else if (cs.src_type == 8u) {
                src_raw.resize((size_t) n_rows * nb * 34u);
                for (int64_t r = 0; r < n_rows; ++r)
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* blk = src_raw.data() + ((size_t) r * nb + b) * 34u;
                        quant_q8_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], blk);
                        __half_raw hr;
                        std::memcpy(&hr.x, blk, 2);
                        const float d = __half2float(__half(hr));
                        for (int i = 0; i < 32; ++i) w_f32[(size_t) r * n_in + b * 32 + i] = d * (float) (int8_t) blk[2 + i];
                    }
            } else if (cs.src_type == 2u) {
                src_raw.resize((size_t) n_rows * nb * 18u);
                for (int64_t r = 0; r < n_rows; ++r)
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* blk = src_raw.data() + ((size_t) r * nb + b) * 18u;
                        quant_q4_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], blk);
                        __half_raw hr;
                        std::memcpy(&hr.x, blk, 2);
                        const float d = __half2float(__half(hr));
                        for (int i = 0; i < 16; ++i) {
                            w_f32[(size_t) r * n_in + b * 32 + i] = d * (float) ((blk[2 + i] & 15) - 8);
                            w_f32[(size_t) r * n_in + b * 32 + 16 + i] = d * (float) ((blk[2 + i] >> 4) - 8);
                        }
                    }
            }
        }

        // Host Q4_0 reference blocks quantized from exact dequantized w_f32
        std::vector<uint8_t> ref_q4((size_t) n_rows * nb * 18u);
        if (cs.src_type == 2u) {
            ref_q4 = src_raw;
        } else {
            for (int64_t r = 0; r < n_rows; ++r)
                for (int b = 0; b < nb; ++b)
                    quant_q4_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], ref_q4.data() + ((size_t) r * nb + b) * 18u);
        }

        void *d_src = nullptr, *d_q4 = nullptr, *d_act = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(cudaMalloc(&d_src, src_raw.size()), "dhq4 d_src");
        ck(cudaMalloc(&d_q4, q4_draft_head_bytes(n_in, n_rows)), "dhq4 d_q4");
        ck(cudaMalloc(&d_act, q4_draft_head_act_bytes(n_in, 8)), "dhq4 d_act");
        ck(cudaMalloc(&d_x, (size_t) 8 * n_in * sizeof(float)), "dhq4 d_x");
        ck(cudaMalloc(&d_y, (size_t) 8 * n_rows * sizeof(float)), "dhq4 d_y");
        ck(cudaMemcpy(d_src, src_raw.data(), src_raw.size(), cudaMemcpyHostToDevice), "dhq4 h2d src");

        q4_draft_head_pack(d_src, cs.src_type, n_in, n_rows, nullptr, n_rows, d_q4, st);
        ck(cudaStreamSynchronize(st), "dhq4 pack sync");

        // Read back GPU-packed planar Q4_0 so we verify BOTH:
        //   (a) exact dp4a GEMV parity against GPU-packed blocks (rel_err <= 5e-6), and
        //   (b) GPU packer parity against host Q4_0 reference (rel_err <= 5e-4; accounts for single-ULP FMA tie-breaks)
        const size_t q4_tot = q4_draft_head_bytes(n_in, n_rows);
        const size_t codes_off = ((size_t) n_rows * (size_t) (n_in / 2) + 255u) & ~size_t(255u);
        std::vector<uint8_t> gpu_q4_planar(q4_tot);
        ck(cudaMemcpy(gpu_q4_planar.data(), d_q4, q4_tot, cudaMemcpyDeviceToHost), "dhq4 d2h q4");
        std::vector<uint8_t> gpu_q4_blocks((size_t) n_rows * nb * 18u);
        const uint8_t* g_codes = gpu_q4_planar.data();
        const uint16_t* g_scales = reinterpret_cast<const uint16_t*>(gpu_q4_planar.data() + codes_off);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                const size_t bi = (size_t) r * nb + b;
                uint8_t* dst18 = gpu_q4_blocks.data() + bi * 18u;
                std::memcpy(dst18, &g_scales[bi], 2);
                std::memcpy(dst18 + 2, g_codes + bi * 16u, 16);
            }
        }
        // For Q4_0 source, GPU repack must be 100% bit-exact with source blocks!
        if (cs.src_type == 2u && gpu_q4_blocks != ref_q4) {
            std::fprintf(stderr, "FAIL dhq4 lossless Q4_0 repack (%s) differs from source\n", cs.tag);
            std::exit(1);
        }
        // For all source types, verify every FP16 scale is bit-exact and every nibble is within <= 1 LSB
        // (1-LSB differences only occur at exact half-integer boundaries due to GPU FMA vs host mul+add).
        for (size_t bi = 0; bi < (size_t) n_rows * nb; ++bi) {
            const uint8_t* gb = gpu_q4_blocks.data() + bi * 18u;
            const uint8_t* rb = ref_q4.data() + bi * 18u;
            if (gb[0] != rb[0] || gb[1] != rb[1]) {
                std::fprintf(stderr, "FAIL dhq4 pack scale mismatch (%s blk=%zu)\n", cs.tag, bi);
                std::exit(1);
            }
            for (int j = 0; j < 16; ++j) {
                const int dg0 = std::abs((gb[2 + j] & 15) - (rb[2 + j] & 15));
                const int dg1 = std::abs((gb[2 + j] >> 4) - (rb[2 + j] >> 4));
                if (dg0 > 1 || dg1 > 1) {
                    std::fprintf(stderr, "FAIL dhq4 pack nibble diff>1 (%s blk=%zu j=%d dg=%d,%d)\n",
                                 cs.tag, bi, j, dg0, dg1);
                    std::exit(1);
                }
            }
        }

        for (int nc : cs.cols) {
            std::vector<float> x((size_t) nc * n_in);
            std::vector<int64_t> planted((size_t) nc);
            for (int c = 0; c < nc; ++c) {
                planted[(size_t) c] = (int64_t) ((c * 137 + 29) % n_rows);
                for (int i = 0; i < n_in; ++i)
                    x[(size_t) c * n_in + i] = nd(rng) * 3.0f + 4.0f * w_f32[(size_t) planted[(size_t) c] * n_in + i];
            }
            ck(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "dhq4 h2d x");
            q4_draft_head_gemv(d_q4, d_x, d_act, d_y, n_in, n_rows, nc, cs.scale, st);
            std::vector<float> y((size_t) nc * n_rows);
            ck(cudaMemcpyAsync(y.data(), d_y, y.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "dhq4 d2h y");
            ck(cudaStreamSynchronize(st), "dhq4 gemv sync");

            double max_gemv_err = 0.0, max_host_err = 0.0, max_q_mag = 0.0;
            double dot_fp64 = 0.0, na_fp64 = 0.0, nb_fp64 = 0.0;
            for (int c = 0; c < nc; ++c) {
                std::vector<int8_t> xq;
                std::vector<double> xd;
                quant_act_host(&x[(size_t) c * n_in], n_in, xq, xd);
                int64_t best_gpu = 0, best_ref = 0;
                double best_ref_val = -1e30;
                for (int64_t r = 0; r < n_rows; ++r) {
                    const double got = (double) y[(size_t) c * n_rows + r];
                    const double ref_gpu_q =
                        q4_0_dot_q8_fp64(gpu_q4_blocks.data() + (size_t) r * nb * 18u, xq.data(), xd.data(), n_in) *
                        (double) cs.scale;
                    const double ref_host_q =
                        q4_0_dot_q8_fp64(ref_q4.data() + (size_t) r * nb * 18u, xq.data(), xd.data(), n_in) *
                        (double) cs.scale;
                    max_gemv_err = std::max(max_gemv_err, std::fabs(got - ref_gpu_q));
                    max_host_err = std::max(max_host_err, std::fabs(got - ref_host_q));
                    max_q_mag = std::max(max_q_mag, std::fabs(ref_gpu_q));

                    double exact_f64 = 0.0;
                    for (int i = 0; i < n_in; ++i)
                        exact_f64 += (double) w_f32[(size_t) r * n_in + i] * (double) x[(size_t) c * n_in + i];
                    exact_f64 *= (double) cs.scale;
                    dot_fp64 += got * exact_f64;
                    na_fp64 += got * got;
                    nb_fp64 += exact_f64 * exact_f64;
                    if (got > y[(size_t) c * n_rows + best_gpu]) best_gpu = r;
                    if (exact_f64 > best_ref_val) { best_ref_val = exact_f64; best_ref = r; }
                }
                if (best_gpu != best_ref || best_gpu != planted[(size_t) c]) {
                    std::fprintf(stderr, "FAIL dhq4 argmax (%s nc=%d col=%d): gpu=%lld ref=%lld planted=%lld\n",
                                 cs.tag, nc, c, (long long) best_gpu, (long long) best_ref, (long long) planted[(size_t) c]);
                    std::exit(1);
                }
            }
            const double rel_gemv = max_gemv_err / std::max(max_q_mag, 1e-9);
            const double rel_host = max_host_err / std::max(max_q_mag, 1e-9);
            const double cos_f64 = dot_fp64 / (std::sqrt(na_fp64 * nb_fp64) + 1e-12);
            if (rel_gemv > 5e-6 || rel_host > 2e-3 || cos_f64 < 0.99) {
                std::fprintf(stderr, "FAIL dhq4 parity (%s nc=%d): rel_gemv=%.3e rel_host=%.3e cos_fp64=%.6f\n",
                             cs.tag, nc, rel_gemv, rel_host, cos_f64);
                std::exit(1);
            }
        }
        cudaFree(d_src); cudaFree(d_q4); cudaFree(d_act); cudaFree(d_x); cudaFree(d_y);
        std::printf("PASS draft_head_q4_%s (GEMV rel_err<=5e-6, exact scales, nibble<=1 LSB, FP64 cos>=0.99, 100%% top-1)\n",
                    cs.tag);
    }

    // 2. Curated 106K vocab file loader validation + CJK high-ID (99K-151K & >151K) remapping + gather parity
    const fs::path tmp_dir = fs::temp_directory_path() / "poly_q4_draft_vocab_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    auto write_bin = [&](const fs::path& p, const void* data, size_t bytes) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(data), (std::streamsize) bytes);
    };

    // Negative validation checks
    {
        std::vector<int32_t> out;
        std::string err;
        if (load_draft_vocab_file((tmp_dir / "missing.bin").string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: missing vocab file accepted\n"); std::exit(1);
        }
        const fs::path empty_p = tmp_dir / "empty.bin";
        write_bin(empty_p, "", 0);
        if (load_draft_vocab_file(empty_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: empty vocab file accepted\n"); std::exit(1);
        }
        const fs::path mis_p = tmp_dir / "misaligned.bin";
        const uint8_t bad7[7] = {1, 0, 0, 0, 2, 0, 0};
        write_bin(mis_p, bad7, 7);
        if (load_draft_vocab_file(mis_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: misaligned vocab file accepted\n"); std::exit(1);
        }
        const fs::path neg_p = tmp_dir / "neg.bin";
        const int32_t neg_ids[2] = {10, -1};
        write_bin(neg_p, neg_ids, sizeof(neg_ids));
        if (load_draft_vocab_file(neg_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: negative vocab id accepted\n"); std::exit(1);
        }
        const fs::path oob_p = tmp_dir / "oob.bin";
        const int32_t oob_ids[2] = {10, 248320};
        write_bin(oob_p, oob_ids, sizeof(oob_ids));
        if (load_draft_vocab_file(oob_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: out-of-range vocab id accepted\n"); std::exit(1);
        }
        const fs::path dup_p = tmp_dir / "dup.bin";
        const int32_t dup_ids[3] = {10, 120005, 10};
        write_bin(dup_p, dup_ids, sizeof(dup_ids));
        if (load_draft_vocab_file(dup_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: duplicate vocab id accepted\n"); std::exit(1);
        }
        std::printf("PASS draft_vocab_file_validation (missing/empty/misaligned/neg/oob/dup rejected)\n");
    }

    // Real terminal/data/draft_vocab.bin check (if present in repo checkout or POLY_TEST_DRAFT_VOCAB)
    {
        std::vector<fs::path> candidates;
        if (const char* e = std::getenv("POLY_TEST_DRAFT_VOCAB"); e && *e) candidates.emplace_back(e);
        candidates.emplace_back("terminal/data/draft_vocab.bin");
        candidates.emplace_back("../terminal/data/draft_vocab.bin");
        candidates.emplace_back("../../terminal/data/draft_vocab.bin");
        for (const fs::path& p : candidates) {
            if (!fs::exists(p, ec)) continue;
            std::vector<int32_t> real_ids;
            std::string err;
            if (!load_draft_vocab_file(p.string(), 248320, real_ids, err)) {
                std::fprintf(stderr, "FAIL: real draft_vocab.bin failed load: %s\n", err.c_str());
                std::exit(1);
            }
            int cjk_99_151 = 0;
            bool has_eos = false, has_im_end = false, has_think = false, has_unthink = false;
            for (int32_t id : real_ids) {
                if (id >= 99000 && id <= 151936) ++cjk_99_151;
                if (id == 248044) has_eos = true;
                if (id == 248046) has_im_end = true;
                if (id == 248068) has_think = true;
                if (id == 248069) has_unthink = true;
            }
            if (real_ids.size() != 106299 || cjk_99_151 < 49000 || !has_eos || !has_im_end || !has_think || !has_unthink) {
                std::fprintf(stderr, "FAIL: real draft_vocab.bin stats unexpected (n=%zu cjk_99_151=%d)\n",
                             real_ids.size(), cjk_99_151);
                std::exit(1);
            }
            std::printf("PASS real_draft_vocab_bin (%zu ids, %d in 99K-151K CJK, Qwen4 specials preserved)\n",
                        real_ids.size(), cjk_99_151);
            break;
        }
    }

    // End-to-end GPU curated vocab gather + Q4_0 pack + GEMV + likeliest remap over 248,320 full vocab IDs
    // with planted high-ID CJK tokens (99,001 / 120,005 / 140,009 / 151,500 / 248,046)
    {
        constexpr int64_t kFullVocab = 248320;
        const std::vector<int32_t> cjk_targets = {99001, 120005, 140009, 151500, 248046};
        // Build a curated vocab of 106,299 distinct IDs spanning [0..37999], [99000..151935], and [232000..248319]
        std::vector<int32_t> curated;
        curated.reserve(106299);
        for (int32_t id = 0; id < 38000; ++id) curated.push_back(id);
        for (int32_t id = 99000; id < 151936; ++id) curated.push_back(id);
        for (int32_t id = 232000; id < 248320 && curated.size() < 106299; ++id) curated.push_back(id);
        if (curated.size() != 106299) {
            std::fprintf(stderr, "FAIL: synthetic 106K curated vocab size=%zu\n", curated.size());
            std::exit(1);
        }
        // Ensure 248046 is in curated (it is in [233000..248319], make sure!)
        if (std::find(curated.begin(), curated.end(), 248046) == curated.end()) curated.back() = 248046;

        const fs::path cur_p = tmp_dir / "curated_106k.bin";
        write_bin(cur_p, curated.data(), curated.size() * sizeof(int32_t));
        std::vector<int32_t> loaded;
        std::string err;
        if (!load_draft_vocab_file(cur_p.string(), kFullVocab, loaded, err) || loaded != curated) {
            std::fprintf(stderr, "FAIL: load_draft_vocab_file roundtrip failed: %s\n", err.c_str());
            std::exit(1);
        }

        // Allocate a compact Q8_0 full-vocab head on device (248,320 * 2176 B = 515 MiB -> fits easily on 24 GB GPU;
        // use smaller N=256 so this test stays < 70 MiB VRAM even under compute-sanitizer!)
        constexpr int kInSub = 256;
        constexpr int kNbSub = kInSub / 32;
        constexpr size_t kRowQ8 = (size_t) kNbSub * 34u;
        std::vector<uint8_t> full_q8((size_t) kFullVocab * kRowQ8, 0u);
        std::vector<std::vector<float>> target_vecs(cjk_targets.size(), std::vector<float>(kInSub));
        // Fill a few background rows + plant strong orthogonal vectors at the 5 CJK/special high IDs
        for (size_t ti = 0; ti < cjk_targets.size(); ++ti) {
            for (int i = 0; i < kInSub; ++i)
                target_vecs[ti][(size_t) i] = ((i % (int) cjk_targets.size()) == (int) ti) ? 1.5f : -0.15f;
            const int32_t tid = cjk_targets[ti];
            for (int b = 0; b < kNbSub; ++b)
                quant_q8_0_host_blk(&target_vecs[ti][(size_t) b * 32],
                                    full_q8.data() + (size_t) tid * kRowQ8 + (size_t) b * 34u);
        }
        // Also plant a decoy low-ID token (id=5) with weaker magnitude
        std::vector<float> decoy(kInSub, 0.2f);
        for (int b = 0; b < kNbSub; ++b)
            quant_q8_0_host_blk(&decoy[(size_t) b * 32], full_q8.data() + (size_t) 5 * kRowQ8 + (size_t) b * 34u);

        void *d_full = nullptr, *d_q4 = nullptr, *d_act = nullptr, *d_sub = nullptr;
        int32_t* d_vocab = nullptr;
        float *d_x = nullptr, *d_logits = nullptr;
        Likeliest* d_pick = nullptr;
        ck(cudaMalloc(&d_full, full_q8.size()), "cjk d_full");
        ck(cudaMalloc(&d_vocab, loaded.size() * sizeof(int32_t)), "cjk d_vocab");
        ck(cudaMalloc(&d_q4, q4_draft_head_bytes(kInSub, (int64_t) loaded.size())), "cjk d_q4");
        ck(cudaMalloc(&d_act, q4_draft_head_act_bytes(kInSub, 1)), "cjk d_act");
        ck(cudaMalloc(&d_sub, loaded.size() * kRowQ8), "cjk d_sub");
        ck(cudaMalloc(&d_x, kInSub * sizeof(float)), "cjk d_x");
        ck(cudaMalloc(&d_logits, loaded.size() * sizeof(float)), "cjk d_logits");
        ck(cudaMalloc(&d_pick, sizeof(Likeliest)), "cjk d_pick");

        ck(cudaMemcpy(d_full, full_q8.data(), full_q8.size(), cudaMemcpyHostToDevice), "cjk h2d full");
        ck(cudaMemcpy(d_vocab, loaded.data(), loaded.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cjk h2d vocab");

        // Pack 106,299 rows into Q4_0 directly from full_q8 via d_vocab AND test raw gather_rows
        q4_draft_head_pack(d_full, 8u, kInSub, kFullVocab, d_vocab, (int64_t) loaded.size(), d_q4, st);
        q4_draft_head_gather_rows(d_full, (int64_t) kRowQ8, d_vocab, (int64_t) loaded.size(), d_sub, st);
        ck(cudaStreamSynchronize(st), "cjk pack/gather sync");

        // Verify raw gathered bytes of CJK target rows match full_q8 bit-for-bit
        std::vector<uint8_t> got_row(kRowQ8);
        for (int32_t tid : cjk_targets) {
            const size_t pos = (size_t) (std::find(loaded.begin(), loaded.end(), tid) - loaded.begin());
            ck(cudaMemcpy(got_row.data(), static_cast<const uint8_t*>(d_sub) + pos * kRowQ8, kRowQ8,
                          cudaMemcpyDeviceToHost), "cjk d2h row");
            if (std::memcmp(got_row.data(), full_q8.data() + (size_t) tid * kRowQ8, kRowQ8) != 0) {
                std::fprintf(stderr, "FAIL: gather_rows byte mismatch for CJK token %d\n", tid);
                std::exit(1);
            }
        }

        // Score each CJK/special high-ID target through Q4_0 draft head + q4_likeliest_remap
        std::vector<float> h_lg(loaded.size());
        for (size_t ti = 0; ti < cjk_targets.size(); ++ti) {
            ck(cudaMemcpyAsync(d_x, target_vecs[ti].data(), kInSub * sizeof(float), cudaMemcpyHostToDevice, st), "cjk x");
            q4_draft_head_gemv(d_q4, d_x, d_act, d_logits, kInSub, (int64_t) loaded.size(), 1, 1.0f, st);
            q4_likeliest_remap(d_logits, (int) loaded.size(), d_vocab, d_pick, st);
            Likeliest pick{};
            ck(cudaMemcpyAsync(&pick, d_pick, sizeof(pick), cudaMemcpyDeviceToHost, st), "cjk pick");
            ck(cudaMemcpyAsync(h_lg.data(), d_logits, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "cjk lg");
            ck(cudaStreamSynchronize(st), "cjk sync");

            double mx = -1e30;
            for (float v : h_lg) mx = std::max(mx, (double) v);
            double z = 0.0;
            for (float v : h_lg) if ((double) v > mx - 20.0) z += std::exp((double) v - mx);
            const double p_ref = 1.0 / z;
            if (pick.token != cjk_targets[ti] || std::fabs((double) pick.prob - p_ref) > 1e-4) {
                std::fprintf(stderr, "FAIL: 106K remap for CJK token %d: got tok=%d prob=%.6f ref_prob=%.6f\n",
                             cjk_targets[ti], pick.token, pick.prob, p_ref);
                std::exit(1);
            }
        }
        cudaFree(d_full); cudaFree(d_vocab); cudaFree(d_q4); cudaFree(d_act);
        cudaFree(d_sub); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_pick);
        std::printf("PASS draft_vocab_106k_cjk_remap (106,299 rows, CJK 99K-151K + special 248046 preserved & exact prob)\n");
    }

    fs::remove_all(tmp_dir, ec);
}
#endif

#if !defined(STRATA_GPU_METAL)
void test_batch_kv_f16(std::mt19937& rng, cudaStream_t st) {
    std::normal_distribution<float> nd(0.0f, 3.5f);
    const int n_kv = 2, head_dim = 256;
    const int kv_stride = n_kv * head_dim;

    // 1. Contiguous multi-token append (pos, at == nullptr) vs store_f16
    {
        const int cap = 64, pos = 13, rows = 9;
        std::vector<float> hk((size_t) rows * kv_stride), hv((size_t) rows * kv_stride);
        for (float& v : hk) v = nd(rng);
        for (float& v : hv) v = nd(rng);

        float *dk = nullptr, *dv = nullptr;
        uint16_t *k_ref = nullptr, *v_ref = nullptr, *k_bat = nullptr, *v_bat = nullptr;
        const size_t pool_bytes = (size_t) cap * kv_stride * sizeof(uint16_t);
        ck(cudaMalloc(&dk, hk.size() * sizeof(float)), "bkv dk");
        ck(cudaMalloc(&dv, hv.size() * sizeof(float)), "bkv dv");
        ck(cudaMalloc(&k_ref, pool_bytes), "bkv k_ref");
        ck(cudaMalloc(&v_ref, pool_bytes), "bkv v_ref");
        ck(cudaMalloc(&k_bat, pool_bytes), "bkv k_bat");
        ck(cudaMalloc(&v_bat, pool_bytes), "bkv v_bat");
        ck(cudaMemset(k_ref, 0x5A, pool_bytes), "bkv zero");
        ck(cudaMemset(v_ref, 0x5A, pool_bytes), "bkv zero");
        ck(cudaMemset(k_bat, 0x5A, pool_bytes), "bkv zero");
        ck(cudaMemset(v_bat, 0x5A, pool_bytes), "bkv zero");
        ck(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice), "bkv h2d k");
        ck(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice), "bkv h2d v");

        store_f16(dk, k_ref, kv_stride, pos, rows, st);
        store_f16(dv, v_ref, kv_stride, pos, rows, st);
        q4_kv_append_f16_steps(k_bat, v_bat, dk, dv, kv_stride, pos, rows, 0, st);

        std::vector<uint16_t> rk((size_t) cap * kv_stride), rv((size_t) cap * kv_stride);
        std::vector<uint16_t> bk((size_t) cap * kv_stride), bv((size_t) cap * kv_stride);
        ck(cudaMemcpyAsync(rk.data(), k_ref, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rk");
        ck(cudaMemcpyAsync(rv.data(), v_ref, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rv");
        ck(cudaMemcpyAsync(bk.data(), k_bat, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bk");
        ck(cudaMemcpyAsync(bv.data(), v_bat, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bv");
        ck(cudaStreamSynchronize(st), "bkv sync 1");
        if (rk != bk || rv != bv) {
            std::fprintf(stderr, "FAIL: q4_kv_append_f16_steps contiguous mismatch vs store_f16\n");
            std::exit(1);
        }

        // 2. Device `at` pointer (CUDA Graph capturable) vs store_f16_at
        long long* d_at = nullptr;
        const long long h_at[2] = {29, 29};
        ck(cudaMalloc(&d_at, sizeof(h_at)), "bkv d_at");
        ck(cudaMemcpy(d_at, h_at, sizeof(h_at), cudaMemcpyHostToDevice), "bkv h2d at");
        store_f16_at(dk, k_ref, kv_stride, d_at, rows, 0, st);
        store_f16_at(dv, v_ref, kv_stride, d_at, rows, 0, st);
        q4_kv_append_f16_steps(k_bat, v_bat, dk, dv, kv_stride, 0, rows, 0, st, d_at);
        ck(cudaMemcpyAsync(rk.data(), k_ref, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rk2");
        ck(cudaMemcpyAsync(rv.data(), v_ref, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rv2");
        ck(cudaMemcpyAsync(bk.data(), k_bat, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bk2");
        ck(cudaMemcpyAsync(bv.data(), v_bat, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bv2");
        ck(cudaStreamSynchronize(st), "bkv sync 2");
        if (rk != bk || rv != bv) {
            std::fprintf(stderr, "FAIL: q4_kv_append_f16_steps device-at mismatch vs store_f16_at\n");
            std::exit(1);
        }

        // 3. Ring wrap (+ UVA pinned host pool on CUDA) vs split store_f16 + D2H copy
        const int ring = 16, r_pos = 27, r_rows = 9;   // wraps 27%16=11 .. 15 then 0 .. 3
        const int h_cap = 64;
        const size_t ring_bytes = (size_t) ring * kv_stride * sizeof(uint16_t);
        const size_t h_bytes = (size_t) h_cap * kv_stride * sizeof(uint16_t);
        ck(cudaMemset(k_ref, 0x3C, ring_bytes), "bkv ring zero");
        ck(cudaMemset(v_ref, 0x3C, ring_bytes), "bkv ring zero");
        ck(cudaMemset(k_bat, 0x3C, ring_bytes), "bkv ring zero");
        ck(cudaMemset(v_bat, 0x3C, ring_bytes), "bkv ring zero");

        uint16_t *hk_ref = nullptr, *hv_ref = nullptr, *hk_bat = nullptr, *hv_bat = nullptr;
        ck(cudaMallocHost(&hk_ref, h_bytes), "bkv hk_ref");
        ck(cudaMallocHost(&hv_ref, h_bytes), "bkv hv_ref");
        ck(cudaMallocHost(&hk_bat, h_bytes), "bkv hk_bat");
        ck(cudaMallocHost(&hv_bat, h_bytes), "bkv hv_bat");
        std::memset(hk_ref, 0x7E, h_bytes);
        std::memset(hv_ref, 0x7E, h_bytes);
        std::memset(hk_bat, 0x7E, h_bytes);
        std::memset(hv_bat, 0x7E, h_bytes);

        const int p0 = r_pos % ring;
        const int n1 = ring - p0, n2 = r_rows - n1;
        const size_t row_b = (size_t) kv_stride * sizeof(uint16_t);
        store_f16(dk, k_ref, kv_stride, p0, n1, st);
        store_f16(dv, v_ref, kv_stride, p0, n1, st);
        store_f16(dk + (size_t) n1 * kv_stride, k_ref, kv_stride, 0, n2, st);
        store_f16(dv + (size_t) n1 * kv_stride, v_ref, kv_stride, 0, n2, st);
        ck(cudaMemcpyAsync((uint8_t*) hk_ref + (size_t) r_pos * row_b, (const uint8_t*) k_ref + (size_t) p0 * row_b,
                           (size_t) n1 * row_b, cudaMemcpyDeviceToHost, st), "bkv d2h r1");
        ck(cudaMemcpyAsync((uint8_t*) hk_ref + (size_t) (r_pos + n1) * row_b, (const uint8_t*) k_ref,
                           (size_t) n2 * row_b, cudaMemcpyDeviceToHost, st), "bkv d2h r2");
        ck(cudaMemcpyAsync((uint8_t*) hv_ref + (size_t) r_pos * row_b, (const uint8_t*) v_ref + (size_t) p0 * row_b,
                           (size_t) n1 * row_b, cudaMemcpyDeviceToHost, st), "bkv d2h v1");
        ck(cudaMemcpyAsync((uint8_t*) hv_ref + (size_t) (r_pos + n1) * row_b, (const uint8_t*) v_ref,
                           (size_t) n2 * row_b, cudaMemcpyDeviceToHost, st), "bkv d2h v2");

#if !defined(STRATA_USE_HIP)
        q4_kv_append_f16_steps(k_bat, v_bat, dk, dv, kv_stride, r_pos, r_rows, ring, st, nullptr, hk_bat, hv_bat);
#else
        q4_kv_append_f16_steps(k_bat, v_bat, dk, dv, kv_stride, r_pos, r_rows, ring, st);
#endif
        std::vector<uint16_t> rk_r((size_t) ring * kv_stride), rv_r((size_t) ring * kv_stride);
        std::vector<uint16_t> bk_r((size_t) ring * kv_stride), bv_r((size_t) ring * kv_stride);
        ck(cudaMemcpyAsync(rk_r.data(), k_ref, ring_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rk_r");
        ck(cudaMemcpyAsync(rv_r.data(), v_ref, ring_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rv_r");
        ck(cudaMemcpyAsync(bk_r.data(), k_bat, ring_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bk_r");
        ck(cudaMemcpyAsync(bv_r.data(), v_bat, ring_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bv_r");
        ck(cudaStreamSynchronize(st), "bkv sync 3");
        if (rk_r != bk_r || rv_r != bv_r) {
            std::fprintf(stderr, "FAIL: q4_kv_append_f16_steps ring VRAM mismatch\n");
            std::exit(1);
        }
#if !defined(STRATA_USE_HIP)
        if (std::memcmp(hk_ref, hk_bat, h_bytes) != 0 || std::memcmp(hv_ref, hv_bat, h_bytes) != 0) {
            std::fprintf(stderr, "FAIL: q4_kv_append_f16_steps pinned host mirror mismatch\n");
            std::exit(1);
        }
#endif
        cudaFreeHost(hk_ref); cudaFreeHost(hv_ref); cudaFreeHost(hk_bat); cudaFreeHost(hv_bat);
        cudaFree(d_at); cudaFree(dk); cudaFree(dv);
        cudaFree(k_ref); cudaFree(v_ref); cudaFree(k_bat); cudaFree(v_bat);
    }

    // 4. Multi-sequence --batch append (q4_kv_append_f16_seqs) vs per-sequence store_f16_at
    {
        const int n_seqs = 5, n_rows = 8, seq_cap = 32;
        const int row_seq[8] = {0, 0, 1, 2, 2, 3, 4, 4};
        const long long row_pos[8] = {5, 6, 11, 2, 3, 19, 24, 25};
        long long h_at[16] = {};
        for (int i = 0; i < n_rows; ++i) {
            h_at[2 * i] = row_pos[i];
            h_at[2 * i + 1] = row_pos[i];
        }
        std::vector<float> hk((size_t) n_rows * kv_stride), hv((size_t) n_rows * kv_stride);
        for (float& v : hk) v = nd(rng);
        for (float& v : hv) v = nd(rng);

        float *dk = nullptr, *dv = nullptr;
        long long* d_at = nullptr;
        ck(cudaMalloc(&dk, hk.size() * sizeof(float)), "bkv seq dk");
        ck(cudaMalloc(&dv, hv.size() * sizeof(float)), "bkv seq dv");
        ck(cudaMalloc(&d_at, sizeof(h_at)), "bkv seq at");
        ck(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice), "bkv seq h2d k");
        ck(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice), "bkv seq h2d v");
        ck(cudaMemcpy(d_at, h_at, sizeof(h_at), cudaMemcpyHostToDevice), "bkv seq h2d at");

        const size_t sb = (size_t) seq_cap * kv_stride * sizeof(uint16_t);
        uint16_t *k_ref[5] = {}, *v_ref[5] = {}, *k_bat[5] = {}, *v_bat[5] = {};
        for (int s = 0; s < n_seqs; ++s) {
            ck(cudaMalloc(&k_ref[s], sb), "bkv kr"); ck(cudaMalloc(&v_ref[s], sb), "bkv vr");
            ck(cudaMalloc(&k_bat[s], sb), "bkv kb"); ck(cudaMalloc(&v_bat[s], sb), "bkv vb");
            ck(cudaMemset(k_ref[s], 0x22, sb), "bkv zero"); ck(cudaMemset(v_ref[s], 0x22, sb), "bkv zero");
            ck(cudaMemset(k_bat[s], 0x22, sb), "bkv zero"); ck(cudaMemset(v_bat[s], 0x22, sb), "bkv zero");
        }
        for (int i = 0, m; i < n_rows; i += m) {
            m = (i + 1 < n_rows && row_seq[i + 1] == row_seq[i]) ? 2 : 1;
            const int s = row_seq[i];
            store_f16_at(dk + (size_t) i * kv_stride, k_ref[s], kv_stride, d_at + 2 * i, m, 0, st);
            store_f16_at(dv + (size_t) i * kv_stride, v_ref[s], kv_stride, d_at + 2 * i, m, 0, st);
        }
        Q4KvF16Seqs seqs{};
        for (int i = 0; i < n_rows; ++i) {
            seqs.keys[i] = k_bat[row_seq[i]];
            seqs.vals[i] = v_bat[row_seq[i]];
        }
        q4_kv_append_f16_seqs(dk, dv, seqs, d_at, kv_stride, n_rows, st);

        std::vector<uint16_t> rk((size_t) seq_cap * kv_stride), rv((size_t) seq_cap * kv_stride);
        std::vector<uint16_t> bk((size_t) seq_cap * kv_stride), bv((size_t) seq_cap * kv_stride);
        for (int s = 0; s < n_seqs; ++s) {
            ck(cudaMemcpyAsync(rk.data(), k_ref[s], sb, cudaMemcpyDeviceToHost, st), "bkv seq d2h");
            ck(cudaMemcpyAsync(rv.data(), v_ref[s], sb, cudaMemcpyDeviceToHost, st), "bkv seq d2h");
            ck(cudaMemcpyAsync(bk.data(), k_bat[s], sb, cudaMemcpyDeviceToHost, st), "bkv seq d2h");
            ck(cudaMemcpyAsync(bv.data(), v_bat[s], sb, cudaMemcpyDeviceToHost, st), "bkv seq d2h");
            ck(cudaStreamSynchronize(st), "bkv seq sync");
            if (rk != bk || rv != bv) {
                std::fprintf(stderr, "FAIL: q4_kv_append_f16_seqs mismatch on seq %d\n", s);
                std::exit(1);
            }
            cudaFree(k_ref[s]); cudaFree(v_ref[s]); cudaFree(k_bat[s]); cudaFree(v_bat[s]);
        }
        cudaFree(dk); cudaFree(dv); cudaFree(d_at);
    }
    std::printf("PASS batch_kv_f16 (contiguous, device-at, ring+host mirror, multi-seq --batch: bitwise exact)\n");
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
void test_bell_add_q4_defer(std::mt19937& rng, cudaStream_t st) {
    auto alloc_pinned = [](size_t bytes) -> void* {
        void* p = nullptr;
#if defined(STRATA_USE_HIP)
        if (hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) return nullptr;
#else
        if (cudaMallocHost(&p, bytes) != cudaSuccess) return nullptr;
#endif
        std::memset(p, 0, bytes);
        return p;
    };
    const int n_embd = 256, hc = 4;
    for (int rows : {1, 3}) {
        const size_t n_fo = (size_t) rows * n_embd;
        const size_t n_r = (size_t) rows * hc * n_embd;
        const auto r0 = rand_vec(n_r, rng, 0.5f);
        const auto fo0 = rand_vec(n_fo, rng, 0.5f);
        const auto imm0 = rand_vec(n_fo, rng, 0.5f);
        const auto def0 = rand_vec(n_fo, rng, 0.5f);
        const auto def1 = rand_vec(n_fo, rng, 0.5f);
        const auto prev_inj = rand_vec((size_t) rows * hc, rng, 2.0f);

        auto* bell = (ExpertBell*) alloc_pinned(sizeof(ExpertBell));
        auto* hy_imm = (float*) alloc_pinned(n_fo * sizeof(float));
        auto* hy_def0 = (float*) alloc_pinned(n_fo * sizeof(float));
        auto* hy_def1 = (float*) alloc_pinned(n_fo * sizeof(float));
        if (!bell || !hy_imm || !hy_def0 || !hy_def1) {
            std::fprintf(stderr, "FAIL test_bell_add_q4_defer pinned alloc\n");
            std::exit(1);
        }
        std::memcpy(hy_imm, imm0.data(), n_fo * sizeof(float));
        std::memcpy(hy_def0, def0.data(), n_fo * sizeof(float));
        std::memcpy(hy_def1, def1.data(), n_fo * sizeof(float));

        uint32_t* d_seq = nullptr;
        float *d_r = nullptr, *d_fo = nullptr, *d_prev_inj = nullptr;
        ck(cudaMalloc(&d_seq, 4 * sizeof(uint32_t)), "m");
        ck(cudaMalloc(&d_r, n_r * sizeof(float)), "m");
        ck(cudaMalloc(&d_fo, n_fo * sizeof(float)), "m");
        ck(cudaMalloc(&d_prev_inj, (size_t) rows * hc * sizeof(float)), "m");
        ck(cudaMemcpy(d_prev_inj, prev_inj.data(), (size_t) rows * hc * sizeof(float), cudaMemcpyHostToDevice), "c");

        auto check_case = [&](uint32_t s_imm, uint32_t s_def, uint32_t s_next) {
            bell->abort = 0;
            bell->ack = s_imm;
            bell->ack_def = s_def;
            const uint32_t seq_in[4] = {std::max(s_imm, s_def), s_imm, s_def, s_next};
            ck(cudaMemcpy(d_seq, seq_in, sizeof(seq_in), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_r, r0.data(), n_r * sizeof(float), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_fo, fo0.data(), n_fo * sizeof(float), cudaMemcpyHostToDevice), "c");

            bell_add_q4_defer(bell, d_seq, hy_imm, d_fo, hy_def0, hy_def1, d_r, d_prev_inj, n_embd, hc, rows, st);
            ck(cudaStreamSynchronize(st), "sync");

            std::vector<float> r_got(n_r), fo_got(n_fo);
            uint32_t seq_got[4] = {};
            ck(cudaMemcpy(r_got.data(), d_r, n_r * sizeof(float), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(fo_got.data(), d_fo, n_fo * sizeof(float), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(seq_got, d_seq, sizeof(seq_got), cudaMemcpyDeviceToHost), "c");

            std::vector<float> fo_ref = fo0;
            if (s_imm != 0) {
                for (size_t i = 0; i < n_fo; ++i) fo_ref[i] += imm0[i];
            }
            std::vector<float> r_ref = r0;
            if (s_def != 0) {
                const auto& src = (s_def & 1u) ? def1 : def0;
                for (int t = 0; t < rows; ++t) {
                    for (int c = 0; c < hc; ++c) {
                        const float gw = 2.0f * (float) sig64((double) prev_inj[(size_t) t * hc + c] / hc);
                        for (int i = 0; i < n_embd; ++i) {
                            r_ref[((size_t) t * hc + c) * n_embd + i] += src[(size_t) t * n_embd + i] * gw;
                        }
                    }
                }
            }
            if (max_diff(fo_ref, fo_got) > 1e-5f || max_diff(r_ref, r_got) > 1e-5f ||
                seq_got[1] != 0 || seq_got[2] != s_next || seq_got[3] != 0) {
                std::fprintf(stderr,
                             "FAIL bell_add_q4_defer (rows=%d s_imm=%u s_def=%u) fo=%.2e r=%.2e seq=[%u,%u,%u,%u]\n",
                             rows, s_imm, s_def, max_diff(fo_ref, fo_got), max_diff(r_ref, r_got), seq_got[0],
                             seq_got[1], seq_got[2], seq_got[3]);
                std::exit(1);
            }
        };

        check_case(7u, 2u, 4u);  // even ping-pong slot -> hy_def0 + immediate hy_imm -> fo_
        check_case(0u, 5u, 0u);  // odd ping-pong slot -> hy_def1, immediate skipped -> fo_ untouched

#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        // Verify qwen4.cu bell_add_q4_defer dispatch (cuda_bell_fast_override 0 vs 1) is 0-ULP bit-exact.
        {
            struct ScopedBellFastOverride {
                explicit ScopedBellFastOverride(int m) { cuda_bell_fast_override(m); }
                ~ScopedBellFastOverride() { cuda_bell_fast_override(-1); }
            };
            auto check_fast_parity = [&](uint32_t s_imm, uint32_t s_def, uint32_t s_next) {
                std::vector<float> r_res[2], fo_res[2];
                uint32_t seq_res[2][4] = {};
                for (int mode = 0; mode < 2; ++mode) {
                    ScopedBellFastOverride ov(mode);
                    bell->abort = 0;
                    bell->ack = s_imm;
                    bell->ack_def = s_def;
                    const uint32_t seq_in[4] = {std::max(s_imm, s_def), s_imm, s_def, s_next};
                    ck(cudaMemcpy(d_seq, seq_in, sizeof(seq_in), cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(d_r, r0.data(), n_r * sizeof(float), cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(d_fo, fo0.data(), n_fo * sizeof(float), cudaMemcpyHostToDevice), "c");
                    bell_add_q4_defer(bell, d_seq, hy_imm, d_fo, hy_def0, hy_def1, d_r, d_prev_inj, n_embd, hc, rows,
                                      st);
                    ck(cudaStreamSynchronize(st), "sync");
                    r_res[mode].resize(n_r);
                    fo_res[mode].resize(n_fo);
                    ck(cudaMemcpy(r_res[mode].data(), d_r, n_r * sizeof(float), cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(fo_res[mode].data(), d_fo, n_fo * sizeof(float), cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(seq_res[mode], d_seq, sizeof(seq_res[mode]), cudaMemcpyDeviceToHost), "c");
                }
                if (std::memcmp(fo_res[0].data(), fo_res[1].data(), n_fo * sizeof(float)) != 0 ||
                    std::memcmp(r_res[0].data(), r_res[1].data(), n_r * sizeof(float)) != 0 ||
                    std::memcmp(seq_res[0], seq_res[1], sizeof(seq_res[0])) != 0) {
                    std::fprintf(stderr, "FAIL bell_add_q4_defer fast-path 0-ULP parity (rows=%d s_imm=%u s_def=%u)\n",
                                 rows, s_imm, s_def);
                    std::exit(1);
                }
            };
            check_fast_parity(7u, 2u, 4u);
            check_fast_parity(0u, 5u, 0u);
        }
#endif

        cudaFree(d_seq);
        cudaFree(d_r);
        cudaFree(d_fo);
        cudaFree(d_prev_inj);
        cudaFreeHost(bell);
        cudaFreeHost(hy_imm);
        cudaFreeHost(hy_def0);
        cudaFreeHost(hy_def1);
    }
    std::printf("PASS bell_add_q4_defer (imm -> fo_, prev_inj ping-pong def -> r_, rows=1/3)\n");
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
void test_step_indirect_meta_graph_replay(std::mt19937& rng, cudaStream_t st) {
    struct ReplayCase {
        const char* name;
        int n_segs;
        int seqs[4];
        int rows[4];
        int snap_slot[4];
        int64_t pos0[4];
    };
    const ReplayCase cases[3] = {
        {"capture_{0,2,5}_2+1+1_snap0",   3, {0, 2, 5, 0}, {2, 1, 1, 0}, {0, -1, -1, -1}, {30, 11, 35, 0}},
        {"replay_{3,1}_1+3_snap1",        2, {3, 1, 0, 0}, {1, 3, 0, 0}, {-1, 1, -1, -1}, {27, 29, 0, 0}},
        {"replay_{4,5,6,7}_1+1+1+1_snap", 4, {4, 5, 6, 7}, {1, 1, 1, 1}, {2, -1, 3, -1},  {31, 10, 39, 15}},
    };

    auto ck_bits_eq = [](const void* a, const void* b, size_t bytes, const char* tag, const char* cname) {
        if (std::memcmp(a, b, bytes) != 0) {
            const auto* pa = static_cast<const uint8_t*>(a);
            const auto* pb = static_cast<const uint8_t*>(b);
            size_t first_bad = 0;
            while (first_bad < bytes && pa[first_bad] == pb[first_bad]) ++first_bad;
            std::fprintf(stderr, "FAIL indirect_graph_replay [%s] %s: byte diff at offset %zu / %zu\n",
                         cname, tag, first_bad, bytes);
            std::exit(1);
        }
    };

    // ---- Part 1: Indirect GDN (mutable + RO) + Indirect PLE conv1d (mutable + RO) + Indirect hn_ scatter ----
    {
        constexpr int R = 4;
        constexpr int n_seqs = 8;
        constexpr int n_snaps = 4;
        constexpr int s_dim = 128;
        constexpr int k_heads = 2;
        constexpr int v_heads = 4;
        constexpr int conv_heads = 2 * k_heads + v_heads;
        constexpr int conv_dim = conv_heads * s_dim;
        constexpr int d_inner = v_heads * s_dim;
        constexpr int ple_ch = 256;
        constexpr int conv_k = 4;
        constexpr int dil = 3;
        constexpr int hlen = (conv_k - 1) * dil;
        constexpr size_t dh = 512;
        constexpr int hn_slots = 5;
        constexpr float eps = 1e-6f;

        const size_t past_n = (size_t) conv_dim * 3u;
        const size_t state_n = (size_t) v_heads * s_dim * s_dim;
        const size_t hist_n = (size_t) ple_ch * hlen;
        const size_t hn_n = (size_t) hn_slots * dh;
        const ptrdiff_t past_off = 0;
        const ptrdiff_t state_off = (ptrdiff_t) past_n;
        const ptrdiff_t hist_off = (ptrdiff_t) (past_n + state_n);
        const ptrdiff_t hn_off = (ptrdiff_t) (past_n + state_n + hist_n);
        const size_t seq_stride = past_n + state_n + hist_n + hn_n;
        const size_t snap_stride = past_n + state_n + hist_n;
        const size_t xq_bytes = (size_t) R * strata::kernels::native_q8_1_bytes(d_inner);

        const auto h_qg = rand_vec((size_t) R * (conv_dim + d_inner), rng, 0.8f);
        const auto h_ba = rand_vec((size_t) R * 2 * v_heads, rng, 0.6f);
        const auto h_cw = rand_vec((size_t) conv_dim * 4, rng, 0.4f);
        const auto h_dt = rand_vec((size_t) v_heads, rng, 0.3f);
        std::vector<float> h_a(v_heads);
        for (int i = 0; i < v_heads; ++i) h_a[i] = -0.25f - 0.1f * i;
        const auto h_on = rand_vec((size_t) s_dim, rng, 1.0f);
        const auto h_ple_in = rand_vec((size_t) R * ple_ch, rng, 0.7f);
        const auto h_ple_g = rand_vec((size_t) R * ple_ch, rng, 0.7f);
        const auto h_ple_w = rand_vec((size_t) ple_ch * conv_k, rng, 0.4f);
        const auto h_ple_hid0 = rand_vec((size_t) R * ple_ch, rng, 0.5f);
        const auto h_src_h = rand_vec((size_t) R * dh, rng, 1.0f);
        const auto h_seq_init = rand_vec((size_t) n_seqs * seq_stride, rng, 0.25f);
        const auto h_snap_init = rand_vec((size_t) n_snaps * snap_stride, rng, 0.25f);

        float *d_qg = nullptr, *d_ba = nullptr, *d_cw = nullptr, *d_dt = nullptr, *d_a = nullptr, *d_on = nullptr;
        float *d_ple_in = nullptr, *d_ple_g = nullptr, *d_ple_w = nullptr, *d_src_h = nullptr;
        float *d_seq_ind = nullptr, *d_seq_ref = nullptr, *d_snap_ind = nullptr, *d_snap_ref = nullptr;
        float *d_qkv_ind = nullptr, *d_a_ind = nullptr, *d_b_ind = nullptr;
        float *d_qkv_ref = nullptr, *d_a_ref = nullptr, *d_b_ref = nullptr;
        float *d_ro_raw_ind = nullptr, *d_ro_qkv_ind = nullptr, *d_ro_a_ind = nullptr, *d_ro_b_ind = nullptr;
        float *d_ro_raw_ref = nullptr, *d_ro_qkv_ref = nullptr, *d_ro_a_ref = nullptr, *d_ro_b_ref = nullptr;
        float *d_out_mut_ind = nullptr, *d_out_mut_ref = nullptr, *d_out_ro_ind = nullptr, *d_out_ro_ref = nullptr;
        void *d_xq_mut_ind = nullptr, *d_xq_mut_ref = nullptr, *d_xq_ro_ind = nullptr, *d_xq_ro_ref = nullptr;
        float *d_ple_ro_ind = nullptr, *d_ple_ro_ref = nullptr;
        float *d_ple_hid_ro_ind = nullptr, *d_ple_hid_ro_ref = nullptr;
        float *d_ple_hid_mut_ind = nullptr, *d_ple_hid_mut_ref = nullptr;
        Q4StepIndirectMeta* d_meta = nullptr;

        ck(cudaMalloc(&d_qg, h_qg.size() * 4), "m");
        ck(cudaMalloc(&d_ba, h_ba.size() * 4), "m");
        ck(cudaMalloc(&d_cw, h_cw.size() * 4), "m");
        ck(cudaMalloc(&d_dt, h_dt.size() * 4), "m");
        ck(cudaMalloc(&d_a, h_a.size() * 4), "m");
        ck(cudaMalloc(&d_on, h_on.size() * 4), "m");
        ck(cudaMalloc(&d_ple_in, h_ple_in.size() * 4), "m");
        ck(cudaMalloc(&d_ple_g, h_ple_g.size() * 4), "m");
        ck(cudaMalloc(&d_ple_w, h_ple_w.size() * 4), "m");
        ck(cudaMalloc(&d_src_h, h_src_h.size() * 4), "m");
        ck(cudaMalloc(&d_seq_ind, h_seq_init.size() * 4), "m");
        ck(cudaMalloc(&d_seq_ref, h_seq_init.size() * 4), "m");
        ck(cudaMalloc(&d_snap_ind, h_snap_init.size() * 4), "m");
        ck(cudaMalloc(&d_snap_ref, h_snap_init.size() * 4), "m");
        ck(cudaMalloc(&d_qkv_ind, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_a_ind, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_b_ind, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_qkv_ref, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_a_ref, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_b_ref, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_raw_ind, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_qkv_ind, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_a_ind, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_b_ind, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_raw_ref, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_qkv_ref, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_a_ref, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_b_ref, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_out_mut_ind, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_out_mut_ref, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_out_ro_ind, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_out_ro_ref, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_xq_mut_ind, xq_bytes), "m");
        ck(cudaMalloc(&d_xq_mut_ref, xq_bytes), "m");
        ck(cudaMalloc(&d_xq_ro_ind, xq_bytes), "m");
        ck(cudaMalloc(&d_xq_ro_ref, xq_bytes), "m");
        ck(cudaMalloc(&d_ple_ro_ind, (size_t) R * ple_ch * 4), "m");
        ck(cudaMalloc(&d_ple_ro_ref, (size_t) R * ple_ch * 4), "m");
        ck(cudaMalloc(&d_ple_hid_ro_ind, h_ple_hid0.size() * 4), "m");
        ck(cudaMalloc(&d_ple_hid_ro_ref, h_ple_hid0.size() * 4), "m");
        ck(cudaMalloc(&d_ple_hid_mut_ind, h_ple_hid0.size() * 4), "m");
        ck(cudaMalloc(&d_ple_hid_mut_ref, h_ple_hid0.size() * 4), "m");
        ck(cudaMalloc(&d_meta, sizeof(Q4StepIndirectMeta)), "m");

        ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ba, h_ba.data(), h_ba.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_on, h_on.data(), h_on.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ple_in, h_ple_in.data(), h_ple_in.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ple_g, h_ple_g.data(), h_ple_g.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ple_w, h_ple_w.data(), h_ple_w.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_src_h, h_src_h.data(), h_src_h.size() * 4, cudaMemcpyHostToDevice), "c");

        auto fill_meta = [&](const ReplayCase& rc) {
            Q4StepIndirectMeta m{};
            m.n_gdn_segs = rc.n_segs;
            int r_cur = 0;
            for (int sg = 0; sg < rc.n_segs; ++sg) {
                m.gdn_first[sg] = (uint8_t) r_cur;
                m.gdn_rows[sg] = (uint8_t) rc.rows[sg];
                m.gdn_state_base[sg] = d_seq_ind + (size_t) rc.seqs[sg] * seq_stride;
                m.gdn_snap_base[sg] = (rc.snap_slot[sg] >= 0) ? (d_snap_ind + (size_t) rc.snap_slot[sg] * snap_stride)
                                                               : nullptr;
                for (int j = 0; j < rc.rows[sg]; ++j) m.row_map.slot[r_cur + j] = (uint8_t) rc.seqs[sg];
                r_cur += rc.rows[sg];
            }
            return m;
        };

        // Capture & replay ONE CUDA Graph per (low_cta_occ, PDL) mode:
        // - low_cta_occ=0: baseline strided RO-indirect kernel (0-ULP bit-exact vs non-indirect reference).
        // - low_cta_occ=1: Track 3 float4 __ldcs RO-indirect kernel (0-ULP graph vs eager, <= 1e-5 FP32 associative parity).
        const Q4StepIndirectMeta cap_meta = fill_meta(cases[0]);
        float *d_out_ro_eager = nullptr;
        void *d_xq_ro_eager = nullptr;
        ck(cudaMalloc(&d_out_ro_eager, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_xq_ro_eager, xq_bytes), "m");

        struct LowCtaOccResetGuard {
            ~LowCtaOccResetGuard() { cuda_low_cta_occ_override(-1); }
        } low_cta_occ_reset_guard;

        for (const int low_cta_occ : {0, 1}) {
            cuda_low_cta_occ_override(low_cta_occ);
            for (const bool use_pdl : {false, true}) {
            ck(cudaMemcpyAsync(d_meta, &cap_meta, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "cap meta");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            {
                struct PdlScopeGuard {
                    bool prev;
                    explicit PdlScopeGuard(bool on) : prev(strata::kernels::pdl_scope()) {
                        strata::kernels::pdl_scope() = on;
                    }
                    ~PdlScopeGuard() { strata::kernels::pdl_scope() = prev; }
                } pdl_guard(use_pdl);
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin cap");
                q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_meta, past_off, state_off,
                                                     d_ro_raw_ind, d_ro_qkv_ind, d_ro_a_ind, d_ro_b_ind,
                                                     d_dt, d_a, d_on, d_out_ro_ind, d_xq_ro_ind,
                                                     s_dim, v_heads, k_heads, R, eps, st,
                                                     /*state_bf16=*/false, /*max_segs=*/4);
                q4_ple_conv_res_segs_ro_indirect(d_ple_in, d_ple_g, d_ple_w, d_meta, hist_off,
                                                 d_ple_ro_ind, d_ple_hid_ro_ind, ple_ch, conv_k, dil, R, st);
                q4_gdn_decode_fused_seqs_indirect(d_qg, d_ba, d_cw, d_meta, past_off, state_off,
                                                  d_qkv_ind, d_a_ind, d_b_ind,
                                                  d_dt, d_a, d_on, d_out_mut_ind, d_xq_mut_ind,
                                                  s_dim, v_heads, k_heads, R, eps, st);
                q4_ple_conv_res_seqs_indirect(d_ple_in, d_ple_g, d_ple_w, d_meta, hist_off,
                                              d_ple_hid_mut_ind, ple_ch, conv_k, dil, R, st);
                q4_scatter_draft_h_indirect(d_src_h, d_meta, hn_off, dh, R, st);
                ck(cudaStreamEndCapture(st, &graph), "end cap");
            }
            ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            ck(cudaGraphDestroy(graph), "destroy graph");

            // Replay the EXACT SAME cudaGraphExec_t across all 3 cases via ONLY cudaMemcpyAsync(d_meta, ...).
            for (const ReplayCase& rc : cases) {
                ck(cudaMemcpyAsync(d_seq_ind, h_seq_init.data(), h_seq_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_seq_ref, h_seq_init.data(), h_seq_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_snap_ind, h_snap_init.data(), h_snap_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_snap_ref, h_snap_init.data(), h_snap_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_ple_hid_ro_ind, h_ple_hid0.data(), h_ple_hid0.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_ple_hid_ro_ref, h_ple_hid0.data(), h_ple_hid0.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_ple_hid_mut_ind, h_ple_hid0.data(), h_ple_hid0.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_ple_hid_mut_ref, h_ple_hid0.data(), h_ple_hid0.size() * 4, cudaMemcpyHostToDevice, st), "c");

                const Q4StepIndirectMeta h_meta = fill_meta(rc);
                ck(cudaMemcpyAsync(d_meta, &h_meta, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "meta h2d");
                ck(cudaGraphLaunch(exec, st), "graph launch");

                // Eager ro_indirect with exact max_segs = rc.n_segs (must be 0-ULP identical to graph replay with max_segs=4).
                ck(cudaMemcpyAsync(d_seq_ref, h_seq_init.data(), h_seq_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                Q4StepIndirectMeta h_meta_eager = h_meta;
                for (int sg = 0; sg < rc.n_segs; ++sg) {
                    h_meta_eager.gdn_state_base[sg] = d_seq_ref + (size_t) rc.seqs[sg] * seq_stride;
                }
                ck(cudaMemcpyAsync(d_meta, &h_meta_eager, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "meta eager");
                q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_meta, past_off, state_off,
                                                     d_ro_raw_ref, d_ro_qkv_ref, d_ro_a_ref, d_ro_b_ref,
                                                     d_dt, d_a, d_on, d_out_ro_eager, d_xq_ro_eager,
                                                     s_dim, v_heads, k_heads, R, eps, st,
                                                     /*state_bf16=*/false, /*max_segs=*/rc.n_segs);

                // Direct non-indirect reference calls for this exact case (pdl_scope off outside graph).
                Q4GdnSegs segs_ref{};
                SeqStates ple_ref{};
            ple_ref.snap_fmt = 0;
            ple_ref.snap_ovf = nullptr;
            int r_cur = 0;
            for (int sg = 0; sg < rc.n_segs; ++sg) {
                float* base = d_seq_ref + (size_t) rc.seqs[sg] * seq_stride;
                float* sn = (rc.snap_slot[sg] >= 0) ? (d_snap_ref + (size_t) rc.snap_slot[sg] * snap_stride) : nullptr;
                segs_ref.first[sg] = r_cur;
                segs_ref.rows[sg] = rc.rows[sg];
                segs_ref.past[sg] = base + past_off;
                segs_ref.state[sg] = base + state_off;
                segs_ref.snap_past[sg] = sn ? (sn + past_off) : nullptr;
                segs_ref.snap_state[sg] = sn ? (sn + state_off) : nullptr;
                ple_ref.first[sg] = r_cur;
                ple_ref.rows[sg] = rc.rows[sg];
                ple_ref.state[sg] = base + hist_off;
                ple_ref.snap[sg] = sn ? static_cast<void*>(sn + hist_off) : nullptr;
                r_cur += rc.rows[sg];
            }
            segs_ref.n_segs = rc.n_segs;
            ple_ref.n = rc.n_segs;

            q4_gdn_decode_fused_seqs_ro(d_qg, d_ba, d_cw, segs_ref,
                                        d_ro_raw_ref, d_ro_qkv_ref, d_ro_a_ref, d_ro_b_ref,
                                        d_dt, d_a, d_on, d_out_ro_ref, d_xq_ro_ref,
                                        s_dim, v_heads, k_heads, R, eps, st);
            q4_ple_conv_res_segs_ro(d_ple_in, d_ple_g, d_ple_w, ple_ref,
                                    d_ple_ro_ref, d_ple_hid_ro_ref, ple_ch, conv_k, dil, st);
            q4_gdn_decode_fused_seqs(d_qg, d_ba, d_cw, segs_ref,
                                     d_qkv_ref, d_a_ref, d_b_ref,
                                     d_dt, d_a, d_on, d_out_mut_ref, d_xq_mut_ref,
                                     s_dim, v_heads, k_heads, R, eps, st);
            q4_ple_conv_res_seqs(d_ple_in, d_ple_g, d_ple_w, ple_ref, d_ple_hid_mut_ref, ple_ch, conv_k, dil, st);
            for (int sg = 0, off = 0; sg < rc.n_segs; ++sg) {
                float* hn_dst = d_seq_ref + (size_t) rc.seqs[sg] * seq_stride + hn_off;
                for (int j = 0; j < rc.rows[sg]; ++j) {
                    ck(cudaMemcpyAsync(hn_dst + (size_t) (1 + j) * dh, d_src_h + (size_t) (off + j) * dh,
                                       dh * sizeof(float), cudaMemcpyDeviceToDevice, st),
                       "ref hn");
                }
                off += rc.rows[sg];
            }
            ck(cudaStreamSynchronize(st), "sync");

            auto check_dev_eq = [&](const void* p_ind, const void* p_ref, size_t bytes, const char* tag) {
                std::vector<uint8_t> a(bytes), b(bytes);
                ck(cudaMemcpy(a.data(), p_ind, bytes, cudaMemcpyDeviceToHost), "d2h a");
                ck(cudaMemcpy(b.data(), p_ref, bytes, cudaMemcpyDeviceToHost), "d2h b");
                ck_bits_eq(a.data(), b.data(), bytes, tag, rc.name);
            };
            // Graph replay (max_segs=4) vs eager ro_indirect (max_segs=rc.n_segs): 0-ULP bit-exact!
            check_dev_eq(d_out_ro_ind, d_out_ro_eager, (size_t) R * d_inner * 4, "gdn_ro_ind_graph_vs_eager");
            check_dev_eq(d_xq_ro_ind, d_xq_ro_eager, xq_bytes, "gdn_ro_ind_xq_graph_vs_eager");
            if (!low_cta_occ) {
                // Default-OFF baseline kernel: 0-ULP bit-exact vs non-indirect reference!
                check_dev_eq(d_out_ro_ind, d_out_ro_ref, (size_t) R * d_inner * 4, "gdn_ro_out_baseline_0ulp");
                check_dev_eq(d_xq_ro_ind, d_xq_ro_ref, xq_bytes, "gdn_ro_xq_baseline_0ulp");
            } else {
                // Track 3 float4 contiguous-lane reduction vs strided ro reference: exact FP32 associative parity (<= 1e-5).
                const size_t n_out = (size_t) R * (size_t) d_inner;
                std::vector<float> a(n_out), b(n_out);
                ck(cudaMemcpy(a.data(), d_out_ro_ind, n_out * 4, cudaMemcpyDeviceToHost), "d2h ro out a");
                ck(cudaMemcpy(b.data(), d_out_ro_ref, n_out * 4, cudaMemcpyDeviceToHost), "d2h ro out b");
                float max_d = 0.0f;
                for (size_t i = 0; i < n_out; ++i) {
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                        std::fprintf(stderr, "FAIL gdn_ro_out non-finite (%s) idx=%zu\n", rc.name, i);
                        std::exit(1);
                    }
                    max_d = std::max(max_d, std::fabs(a[i] - b[i]));
                }
                if (max_d > 1e-5f) {
                    std::fprintf(stderr, "FAIL gdn_ro_out (%s): max_abs_diff=%.3e > 1e-5\n", rc.name, max_d);
                    std::exit(1);
                }
                std::vector<uint8_t> qa(xq_bytes), qb(xq_bytes);
                ck(cudaMemcpy(qa.data(), d_xq_ro_ind, xq_bytes, cudaMemcpyDeviceToHost), "d2h ro xq a");
                ck(cudaMemcpy(qb.data(), d_xq_ro_ref, xq_bytes, cudaMemcpyDeviceToHost), "d2h ro xq b");
                const size_t nb = xq_bytes / 36u;
                for (size_t blk = 0; blk < nb; ++blk) {
                    __half2 dsa, dsb;
                    std::memcpy(&dsa, qa.data() + blk * 36u, 4);
                    std::memcpy(&dsb, qb.data() + blk * 36u, 4);
                    const float da = __low2float(dsa), db = __low2float(dsb);
                    if (std::fabs(da - db) > 1e-5f) {
                        std::fprintf(stderr, "FAIL gdn_ro_xq scale (%s) blk=%zu: da=%.6g db=%.6g\n",
                                     rc.name, blk, da, db);
                        std::exit(1);
                    }
                    for (int k = 0; k < 32; ++k) {
                        const int va = (int) (int8_t) qa[blk * 36u + 4u + k];
                        const int vb = (int) (int8_t) qb[blk * 36u + 4u + k];
                        if (std::abs(va - vb) > 1) {
                            std::fprintf(stderr, "FAIL gdn_ro_xq code (%s) blk=%zu k=%d: va=%d vb=%d\n",
                                         rc.name, blk, k, va, vb);
                            std::exit(1);
                        }
                    }
                }
            }
            check_dev_eq(d_ro_raw_ind, d_ro_raw_ref, (size_t) R * conv_dim * 4, "gdn_ro_raw_qkv");
            check_dev_eq(d_ro_qkv_ind, d_ro_qkv_ref, (size_t) R * conv_dim * 4, "gdn_ro_qkv");
            check_dev_eq(d_ro_a_ind, d_ro_a_ref, (size_t) R * v_heads * 4, "gdn_ro_alpha");
            check_dev_eq(d_ro_b_ind, d_ro_b_ref, (size_t) R * v_heads * 4, "gdn_ro_beta");
            check_dev_eq(d_ple_ro_ind, d_ple_ro_ref, (size_t) R * ple_ch * 4, "ple_ro_in");
            check_dev_eq(d_ple_hid_ro_ind, d_ple_hid_ro_ref, h_ple_hid0.size() * 4, "ple_hid_ro");
            check_dev_eq(d_out_mut_ind, d_out_mut_ref, (size_t) R * d_inner * 4, "gdn_mut_out");
            check_dev_eq(d_xq_mut_ind, d_xq_mut_ref, xq_bytes, "gdn_mut_xq");
            check_dev_eq(d_ple_hid_mut_ind, d_ple_hid_mut_ref, h_ple_hid0.size() * 4, "ple_hid_mut");
            check_dev_eq(d_seq_ind, d_seq_ref, h_seq_init.size() * 4, "all_8_seq_states_and_hn");
            check_dev_eq(d_snap_ind, d_snap_ref, h_snap_init.size() * 4, "all_4_snaps");
            }

            ck(cudaGraphExecDestroy(exec), "destroy exec");
            }
        }
        cudaFree(d_out_ro_eager); cudaFree(d_xq_ro_eager);
        cudaFree(d_qg); cudaFree(d_ba); cudaFree(d_cw); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_on);
        cudaFree(d_ple_in); cudaFree(d_ple_g); cudaFree(d_ple_w); cudaFree(d_src_h);
        cudaFree(d_seq_ind); cudaFree(d_seq_ref); cudaFree(d_snap_ind); cudaFree(d_snap_ref);
        cudaFree(d_qkv_ind); cudaFree(d_a_ind); cudaFree(d_b_ind);
        cudaFree(d_qkv_ref); cudaFree(d_a_ref); cudaFree(d_b_ref);
        cudaFree(d_ro_raw_ind); cudaFree(d_ro_qkv_ind); cudaFree(d_ro_a_ind); cudaFree(d_ro_b_ind);
        cudaFree(d_ro_raw_ref); cudaFree(d_ro_qkv_ref); cudaFree(d_ro_a_ref); cudaFree(d_ro_b_ref);
        cudaFree(d_out_mut_ind); cudaFree(d_out_mut_ref); cudaFree(d_out_ro_ind); cudaFree(d_out_ro_ref);
        cudaFree(d_xq_mut_ind); cudaFree(d_xq_mut_ref); cudaFree(d_xq_ro_ind); cudaFree(d_xq_ro_ref);
        cudaFree(d_ple_ro_ind); cudaFree(d_ple_ro_ref);
        cudaFree(d_ple_hid_ro_ind); cudaFree(d_ple_hid_ro_ref);
        cudaFree(d_ple_hid_mut_ind); cudaFree(d_ple_hid_mut_ref);
        cudaFree(d_meta);
    }

    // ---- Part 1b: Indirect GDN with BF16 compacted state (state_bf16=true, W8-1 + W8-4 composition) ----
    {
        constexpr int R = 4;
        constexpr int s_dim = 128;
        constexpr int k_heads = 2;
        constexpr int v_heads = 4;
        constexpr int conv_heads = 2 * k_heads + v_heads;
        constexpr int conv_dim = conv_heads * s_dim;
        constexpr int d_inner = v_heads * s_dim;
        constexpr float eps = 1e-6f;
        constexpr int n_seqs = 8;
        constexpr int n_snaps = 4;
        constexpr size_t past_floats = (size_t) 3 * conv_dim;
        constexpr size_t state_elems = (size_t) v_heads * s_dim * s_dim;
        constexpr size_t state_bf16_floats = state_elems / 2u;
        constexpr size_t canary_floats = 64u;
        constexpr ptrdiff_t past_off = 0;
        constexpr ptrdiff_t state_off = (ptrdiff_t) past_floats;
        constexpr size_t seq_stride = past_floats + state_bf16_floats + canary_floats;
        constexpr size_t snap_stride = seq_stride;
        constexpr uint32_t kSeqCanary = 0x5A3C1E7Fu;
        constexpr uint32_t kSnapCanary = 0xA5C3E180u;
        const size_t xq_bytes = (size_t) R * strata::kernels::native_q8_1_bytes(d_inner);

        auto host_f32_to_bf16_rne = [](float v) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
                return (uint16_t) ((u >> 16) | 0x0040u);
            return (uint16_t) ((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
        };
        auto host_bf16_to_f32 = [](uint16_t b) -> float {
            const uint32_t u = (uint32_t) b << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        auto host_warp_sum = [](float vals[32]) -> float {
            float cur[32];
            for (int i = 0; i < 32; ++i) cur[i] = vals[i];
            for (int o = 16; o > 0; o >>= 1) {
                float nxt[32];
                for (int i = 0; i < 32; ++i) nxt[i] = cur[i] + cur[i ^ o];
                for (int i = 0; i < 32; ++i) cur[i] = nxt[i];
            }
            return cur[0];
        };

        const auto h_qg = rand_vec((size_t) R * (conv_dim + d_inner), rng, 0.8f);
        const auto h_ba = rand_vec((size_t) R * 2 * v_heads, rng, 0.6f);
        const auto h_cw = rand_vec((size_t) conv_dim * 4, rng, 0.4f);
        const auto h_dt = rand_vec((size_t) v_heads, rng, 0.3f);
        std::vector<float> h_a(v_heads);
        for (int i = 0; i < v_heads; ++i) h_a[i] = -0.25f - 0.1f * i;
        const auto h_on = rand_vec((size_t) s_dim, rng, 1.0f);

        std::vector<float> h_seq_init((size_t) n_seqs * seq_stride, 0.0f);
        std::vector<float> h_snap_init((size_t) n_snaps * snap_stride, 0.0f);
        std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
        auto fill_slots = [&](std::vector<float>& buf, int count, uint32_t canary) {
            for (int s = 0; s < count; ++s) {
                float* slot = buf.data() + (size_t) s * seq_stride;
                for (size_t i = 0; i < past_floats; ++i) slot[i] = ud(rng);
                auto* sb = reinterpret_cast<uint16_t*>(slot + state_off);
                for (size_t i = 0; i < state_elems; ++i) sb[i] = host_f32_to_bf16_rne(ud(rng));
                auto* can = reinterpret_cast<uint32_t*>(slot + past_floats + state_bf16_floats);
                for (size_t i = 0; i < canary_floats; ++i) can[i] = canary ^ (uint32_t) (s * 257u + i);
            }
        };
        fill_slots(h_seq_init, n_seqs, kSeqCanary);
        fill_slots(h_snap_init, n_snaps, kSnapCanary);

        float *d_qg = nullptr, *d_ba = nullptr, *d_cw = nullptr, *d_dt = nullptr, *d_a = nullptr, *d_on = nullptr;
        float *d_seq_ind = nullptr, *d_seq_ref = nullptr, *d_snap_ind = nullptr, *d_snap_ref = nullptr;
        float *d_qkv_ind = nullptr, *d_a_ind = nullptr, *d_b_ind = nullptr;
        float *d_qkv_ref = nullptr, *d_a_ref = nullptr, *d_b_ref = nullptr;
        float *d_ro_raw_ind = nullptr, *d_ro_qkv_ind = nullptr, *d_ro_a_ind = nullptr, *d_ro_b_ind = nullptr;
        float *d_ro_raw_ref = nullptr, *d_ro_qkv_ref = nullptr, *d_ro_a_ref = nullptr, *d_ro_b_ref = nullptr;
        float *d_out_ro_ind = nullptr, *d_out_ro_ref = nullptr, *d_out_mut_ind = nullptr, *d_out_mut_ref = nullptr;
        void *d_xq_ro_ind = nullptr, *d_xq_ro_ref = nullptr, *d_xq_mut_ind = nullptr, *d_xq_mut_ref = nullptr;
        Q4StepIndirectMeta *d_meta = nullptr, *d_meta_ref = nullptr;

        ck(cudaMalloc(&d_qg, h_qg.size() * 4), "m");
        ck(cudaMalloc(&d_ba, h_ba.size() * 4), "m");
        ck(cudaMalloc(&d_cw, h_cw.size() * 4), "m");
        ck(cudaMalloc(&d_dt, h_dt.size() * 4), "m");
        ck(cudaMalloc(&d_a, h_a.size() * 4), "m");
        ck(cudaMalloc(&d_on, h_on.size() * 4), "m");
        ck(cudaMalloc(&d_seq_ind, h_seq_init.size() * 4), "m");
        ck(cudaMalloc(&d_seq_ref, h_seq_init.size() * 4), "m");
        ck(cudaMalloc(&d_snap_ind, h_snap_init.size() * 4), "m");
        ck(cudaMalloc(&d_snap_ref, h_snap_init.size() * 4), "m");
        ck(cudaMalloc(&d_qkv_ind, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_a_ind, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_b_ind, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_qkv_ref, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_a_ref, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_b_ref, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_raw_ind, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_qkv_ind, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_a_ind, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_b_ind, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_raw_ref, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_qkv_ref, (size_t) R * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_a_ref, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_b_ref, (size_t) R * v_heads * 4), "m");
        ck(cudaMalloc(&d_out_ro_ind, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_out_ro_ref, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_out_mut_ind, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_out_mut_ref, (size_t) R * d_inner * 4), "m");
        ck(cudaMalloc(&d_xq_ro_ind, xq_bytes), "m");
        ck(cudaMalloc(&d_xq_ro_ref, xq_bytes), "m");
        ck(cudaMalloc(&d_xq_mut_ind, xq_bytes), "m");
        ck(cudaMalloc(&d_xq_mut_ref, xq_bytes), "m");
        ck(cudaMalloc(&d_meta, sizeof(Q4StepIndirectMeta)), "m");
        ck(cudaMalloc(&d_meta_ref, sizeof(Q4StepIndirectMeta)), "m");

        ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ba, h_ba.data(), h_ba.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_on, h_on.data(), h_on.size() * 4, cudaMemcpyHostToDevice), "c");

        auto fill_bf16_meta = [&](const ReplayCase& rc, float* seq_base, float* snap_base) {
            Q4StepIndirectMeta m{};
            m.n_gdn_segs = rc.n_segs;
            int r_cur = 0;
            for (int sg = 0; sg < rc.n_segs; ++sg) {
                m.gdn_first[sg] = (uint8_t) r_cur;
                m.gdn_rows[sg] = (uint8_t) rc.rows[sg];
                m.gdn_state_base[sg] = seq_base + (size_t) rc.seqs[sg] * seq_stride;
                m.gdn_snap_base[sg] =
                    (rc.snap_slot[sg] >= 0) ? (snap_base + (size_t) rc.snap_slot[sg] * snap_stride) : nullptr;
                for (int j = 0; j < rc.rows[sg]; ++j) m.row_map.slot[r_cur + j] = (uint8_t) rc.seqs[sg];
                r_cur += rc.rows[sg];
            }
            return m;
        };

        const Q4StepIndirectMeta cap_meta = fill_bf16_meta(cases[0], d_seq_ind, d_snap_ind);
        for (const bool use_pdl : {false, true}) {
            ck(cudaMemcpyAsync(d_meta, &cap_meta, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "bf16 cap");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            {
                struct PdlScopeGuard {
                    bool prev;
                    explicit PdlScopeGuard(bool on) : prev(strata::kernels::pdl_scope()) {
                        strata::kernels::pdl_scope() = on;
                    }
                    ~PdlScopeGuard() { strata::kernels::pdl_scope() = prev; }
                } pdl_guard(use_pdl);
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "bf16 begin cap");
                q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_meta, past_off, state_off,
                                                     d_ro_raw_ind, d_ro_qkv_ind, d_ro_a_ind, d_ro_b_ind,
                                                     d_dt, d_a, d_on, d_out_ro_ind, d_xq_ro_ind,
                                                     s_dim, v_heads, k_heads, R, eps, st, /*state_bf16=*/true);
                q4_gdn_decode_fused_seqs_indirect(d_qg, d_ba, d_cw, d_meta, past_off, state_off,
                                                  d_qkv_ind, d_a_ind, d_b_ind,
                                                  d_dt, d_a, d_on, d_out_mut_ind, d_xq_mut_ind,
                                                  s_dim, v_heads, k_heads, R, eps, st, /*state_bf16=*/true);
                ck(cudaStreamEndCapture(st, &graph), "bf16 end cap");
            }
            ck(cudaGraphInstantiate(&exec, graph, 0), "bf16 instantiate");
            ck(cudaGraphDestroy(graph), "bf16 destroy graph");

            for (const ReplayCase& rc : cases) {
                ck(cudaMemcpyAsync(d_seq_ind, h_seq_init.data(), h_seq_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_seq_ref, h_seq_init.data(), h_seq_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_snap_ind, h_snap_init.data(), h_snap_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_snap_ref, h_snap_init.data(), h_snap_init.size() * 4, cudaMemcpyHostToDevice, st), "c");

                const Q4StepIndirectMeta h_meta = fill_bf16_meta(rc, d_seq_ind, d_snap_ind);
                ck(cudaMemcpyAsync(d_meta, &h_meta, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "bf16 h2d");
                ck(cudaGraphLaunch(exec, st), "bf16 graph launch");

                const Q4StepIndirectMeta h_meta_ref = fill_bf16_meta(rc, d_seq_ref, d_snap_ref);
                ck(cudaMemcpyAsync(d_meta_ref, &h_meta_ref, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "bf16 ref h2d");
                q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_meta_ref, past_off, state_off,
                                                     d_ro_raw_ref, d_ro_qkv_ref, d_ro_a_ref, d_ro_b_ref,
                                                     d_dt, d_a, d_on, d_out_ro_ref, d_xq_ro_ref,
                                                     s_dim, v_heads, k_heads, R, eps, st, /*state_bf16=*/true);
                q4_gdn_decode_fused_seqs_indirect(d_qg, d_ba, d_cw, d_meta_ref, past_off, state_off,
                                                  d_qkv_ref, d_a_ref, d_b_ref,
                                                  d_dt, d_a, d_on, d_out_mut_ref, d_xq_mut_ref,
                                                  s_dim, v_heads, k_heads, R, eps, st, /*state_bf16=*/true);
                ck(cudaStreamSynchronize(st), "bf16 sync");

                auto check_dev_eq = [&](const void* p_ind, const void* p_ref, size_t bytes, const char* tag) {
                    std::vector<uint8_t> a(bytes), b(bytes);
                    ck(cudaMemcpy(a.data(), p_ind, bytes, cudaMemcpyDeviceToHost), "d2h a");
                    ck(cudaMemcpy(b.data(), p_ref, bytes, cudaMemcpyDeviceToHost), "d2h b");
                    ck_bits_eq(a.data(), b.data(), bytes, tag, rc.name);
                };
                // 1) Graph replay vs eager GPU reference (0-ULP bit-exact across RO, mut, Q8_1, states, snaps, canaries).
                check_dev_eq(d_out_ro_ind, d_out_ro_ref, (size_t) R * d_inner * 4, "bf16_gdn_ro_out");
                check_dev_eq(d_xq_ro_ind, d_xq_ro_ref, xq_bytes, "bf16_gdn_ro_xq");
                check_dev_eq(d_out_mut_ind, d_out_mut_ref, (size_t) R * d_inner * 4, "bf16_gdn_mut_out");
                check_dev_eq(d_xq_mut_ind, d_xq_mut_ref, xq_bytes, "bf16_gdn_mut_xq");
                check_dev_eq(d_out_ro_ind, d_out_mut_ind, (size_t) R * d_inner * 4, "bf16_ro_eq_mut_out");
                check_dev_eq(d_seq_ind, d_seq_ref, h_seq_init.size() * 4, "bf16_all_8_seq_states_and_canaries");
                check_dev_eq(d_snap_ind, d_snap_ref, h_snap_init.size() * 4, "bf16_all_4_snaps_and_canaries");

                // 2) Independent CPU FP32->BF16 state + snap oracle + explicit canary verification.
                std::vector<float> h_ro_qkv((size_t) R * conv_dim), h_ro_a((size_t) R * v_heads),
                    h_ro_b((size_t) R * v_heads);
                std::vector<float> h_seq_got(h_seq_init.size()), h_snap_got(h_snap_init.size());
                std::vector<float> h_out_got((size_t) R * d_inner);
                ck(cudaMemcpy(h_ro_qkv.data(), d_ro_qkv_ind, h_ro_qkv.size() * 4, cudaMemcpyDeviceToHost), "d2h qkv");
                ck(cudaMemcpy(h_ro_a.data(), d_ro_a_ind, h_ro_a.size() * 4, cudaMemcpyDeviceToHost), "d2h a");
                ck(cudaMemcpy(h_ro_b.data(), d_ro_b_ind, h_ro_b.size() * 4, cudaMemcpyDeviceToHost), "d2h b");
                ck(cudaMemcpy(h_seq_got.data(), d_seq_ind, h_seq_got.size() * 4, cudaMemcpyDeviceToHost), "d2h seq");
                ck(cudaMemcpy(h_snap_got.data(), d_snap_ind, h_snap_got.size() * 4, cudaMemcpyDeviceToHost), "d2h snap");
                ck(cudaMemcpy(h_out_got.data(), d_out_mut_ind, h_out_got.size() * 4, cudaMemcpyDeviceToHost), "d2h out");

                std::vector<float> h_seq_cpu = h_seq_init;
                std::vector<float> h_snap_cpu = h_snap_init;
                std::vector<float> h_raw_o_cpu((size_t) R * d_inner, 0.0f);
                const size_t keys = (size_t) s_dim * k_heads;
                const size_t row_n = 2 * keys + d_inner;
                int r_cur = 0;
                for (int sg = 0; sg < rc.n_segs; ++sg) {
                    const int s_id = rc.seqs[sg];
                    const int m = rc.rows[sg];
                    const int sn_id = rc.snap_slot[sg];
                    auto* seq_b = reinterpret_cast<uint16_t*>(h_seq_cpu.data() + (size_t) s_id * seq_stride + state_off);
                    auto* snap_b = (sn_id >= 0)
                                       ? reinterpret_cast<uint16_t*>(h_snap_cpu.data() + (size_t) sn_id * snap_stride + state_off)
                                       : nullptr;
                    for (int h = 0; h < v_heads; ++h) {
                        const int hk = h % k_heads;
                        for (int j = 0; j < s_dim; ++j) {
                            const size_t mine = ((size_t) h * s_dim + (size_t) j) * s_dim;
                            float c[32][4];
                            for (int lane = 0; lane < 32; ++lane)
                                for (int k = 0; k < 4; ++k) c[lane][k] = host_bf16_to_f32(seq_b[mine + lane * 4 + k]);
                            for (int lt = 0; lt < m; ++lt) {
                                const int row = r_cur + lt;
                                const float* x = h_ro_qkv.data() + (size_t) row * row_n;
                                const float v = x[2 * keys + (size_t) h * s_dim + j];
                                const float da = h_ro_a[(size_t) row * v_heads + h];
                                const float sa = h_ro_b[(size_t) row * v_heads + h];
                                float sk_lane[32];
                                for (int lane = 0; lane < 32; ++lane) {
                                    float acc = 0.0f;
                                    for (int k = 0; k < 4; ++k) {
                                        const float kk = x[keys + (size_t) hk * s_dim + lane * 4 + k];
                                        acc = std::fmaf(da * c[lane][k], kk, acc);
                                    }
                                    sk_lane[lane] = acc;
                                }
                                const float sk = host_warp_sum(sk_lane);
                                const float delta = (v - sk) * sa;
                                float o_lane[32];
                                for (int lane = 0; lane < 32; ++lane) {
                                    float oacc = 0.0f;
                                    for (int k = 0; k < 4; ++k) {
                                        const float qq = x[(size_t) hk * s_dim + lane * 4 + k];
                                        const float kk = x[keys + (size_t) hk * s_dim + lane * 4 + k];
                                        const float nv = std::fmaf(da, c[lane][k], kk * delta);
                                        c[lane][k] = nv;
                                        oacc = std::fmaf(nv, qq, oacc);
                                    }
                                    o_lane[lane] = oacc;
                                    if (lt == 0 && snap_b) {
                                        for (int k = 0; k < 4; ++k)
                                            snap_b[mine + lane * 4 + k] = host_f32_to_bf16_rne(c[lane][k]);
                                    }
                                }
                                h_raw_o_cpu[(size_t) row * d_inner + (size_t) h * s_dim + j] = host_warp_sum(o_lane);
                            }
                            for (int lane = 0; lane < 32; ++lane)
                                for (int k = 0; k < 4; ++k)
                                    seq_b[mine + lane * 4 + k] = host_f32_to_bf16_rne(c[lane][k]);
                        }
                    }
                    r_cur += m;
                }
                // Check BF16 state + snap bits + post-state canaries across ALL 8 seqs and ALL 4 snaps.
                for (int s = 0; s < n_seqs; ++s) {
                    const float* got_s = h_seq_got.data() + (size_t) s * seq_stride;
                    const float* cpu_s = h_seq_cpu.data() + (size_t) s * seq_stride;
                    ck_bits_eq(got_s + state_off, cpu_s + state_off, state_bf16_floats * 4, "bf16_seq_state_vs_cpu", rc.name);
                    ck_bits_eq(got_s + past_floats + state_bf16_floats, cpu_s + past_floats + state_bf16_floats,
                               canary_floats * 4, "bf16_seq_post_state_canary", rc.name);
                }
                for (int sn = 0; sn < n_snaps; ++sn) {
                    const float* got_sn = h_snap_got.data() + (size_t) sn * snap_stride;
                    const float* cpu_sn = h_snap_cpu.data() + (size_t) sn * snap_stride;
                    ck_bits_eq(got_sn + state_off, cpu_sn + state_off, state_bf16_floats * 4, "bf16_snap_state_vs_cpu", rc.name);
                    ck_bits_eq(got_sn + past_floats + state_bf16_floats, cpu_sn + past_floats + state_bf16_floats,
                               canary_floats * 4, "bf16_snap_post_state_canary", rc.name);
                }
                // Verify fused RMSNorm + sigmoid(z) output vs CPU oracle.
                const size_t qg_stride = (size_t) (conv_dim + d_inner);
                float max_o_err = 0.0f;
                for (int t = 0; t < R; ++t) {
                    for (int h = 0; h < v_heads; ++h) {
                        double ss = 0.0;
                        for (int d = 0; d < s_dim; ++d) {
                            const double ov = h_raw_o_cpu[(size_t) t * d_inner + (size_t) h * s_dim + d];
                            ss += ov * ov;
                        }
                        const double inv = 1.0 / std::sqrt(ss / (double) s_dim + (double) eps);
                        for (int d = 0; d < s_dim; ++d) {
                            const size_t idx = (size_t) t * d_inner + (size_t) h * s_dim + d;
                            const double z = h_qg[(size_t) t * qg_stride + conv_dim + (size_t) h * s_dim + d];
                            const double want = h_raw_o_cpu[idx] * inv * (double) h_on[d] * sig64(z);
                            max_o_err = std::max(max_o_err, (float) std::fabs((double) h_out_got[idx] - want));
                        }
                    }
                }
                if (max_o_err > 1e-5f) {
                    std::fprintf(stderr, "FAIL bf16_gdn_out_vs_cpu [%s]: max_err=%.3e\n", rc.name, max_o_err);
                    std::exit(1);
                }
            }
            ck(cudaGraphExecDestroy(exec), "bf16 destroy exec");
        }

        cudaFree(d_qg); cudaFree(d_ba); cudaFree(d_cw); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_on);
        cudaFree(d_seq_ind); cudaFree(d_seq_ref); cudaFree(d_snap_ind); cudaFree(d_snap_ref);
        cudaFree(d_qkv_ind); cudaFree(d_a_ind); cudaFree(d_b_ind);
        cudaFree(d_qkv_ref); cudaFree(d_a_ref); cudaFree(d_b_ref);
        cudaFree(d_ro_raw_ind); cudaFree(d_ro_qkv_ind); cudaFree(d_ro_a_ind); cudaFree(d_ro_b_ind);
        cudaFree(d_ro_raw_ref); cudaFree(d_ro_qkv_ref); cudaFree(d_ro_a_ref); cudaFree(d_ro_b_ref);
        cudaFree(d_out_ro_ind); cudaFree(d_out_ro_ref); cudaFree(d_out_mut_ind); cudaFree(d_out_mut_ref);
        cudaFree(d_xq_ro_ind); cudaFree(d_xq_ro_ref); cudaFree(d_xq_mut_ind); cudaFree(d_xq_mut_ref);
        cudaFree(d_meta); cudaFree(d_meta_ref);
    }

    // ---- Part 2: Indirect QSA multi-seg (idx_store_pool, kv_store / attn_prep_f16, chunked score, topk, TC + generic attend) ----
    {
        int dev = 0;
        ck(cudaGetDevice(&dev), "get dev");
        q4_seg_attn_warmup(dev);

        constexpr int R = 4;
        constexpr int n_seqs = 8;
        constexpr int n_head = 16;
        constexpr int n_kv = 2;
        constexpr int hd = 256;
        constexpr int kv_dim = n_kv * hd;
        constexpr int hq = n_head * hd;
        constexpr int idx_heads = 4;
        constexpr int idx_dim = 128;
        constexpr int idx_block = 4;
        constexpr int top_blocks = 4;
        constexpr int max_ctx = 64;
        constexpr int max_blocks = max_ctx / idx_block;   // 16
        constexpr int sel_cap = (top_blocks + 1) * idx_block;  // 20
        constexpr int raw_ring = 32;
        constexpr int n_rot = 64;
        constexpr float theta_scale = 0.99f;
        constexpr float eps = 1e-6f;
        const float attn_scale = 1.0f / std::sqrt((float) hd);
        const size_t xq_bytes = (size_t) R * strata::kernels::native_q8_1_bytes(hq);
        const size_t part_floats = 1u << 20;

        const auto h_q = rand_vec((size_t) R * hq, rng, 0.5f);
        const auto h_qg = rand_vec((size_t) R * 2 * hq, rng, 0.5f);
        const auto h_k = rand_vec((size_t) R * kv_dim, rng, 0.5f);
        const auto h_v = rand_vec((size_t) R * kv_dim, rng, 0.5f);
        const auto h_qnorm = rand_vec((size_t) hd, rng, 1.0f);
        const auto h_knorm = rand_vec((size_t) hd, rng, 1.0f);
        const auto h_ikraw = rand_vec((size_t) R * idx_dim, rng, 0.5f);
        const auto h_iqraw = rand_vec((size_t) R * idx_heads * idx_dim, rng, 0.5f);
        const auto h_iknorm = rand_vec((size_t) idx_dim, rng, 1.0f);
        const auto h_iqnorm = rand_vec((size_t) idx_dim, rng, 1.0f);

        float *d_q = nullptr, *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr;
        float *d_qnorm = nullptr, *d_knorm = nullptr, *d_ikraw = nullptr, *d_iqraw = nullptr;
        float *d_iknorm = nullptr, *d_iqnorm = nullptr;
        float *d_q_prep_ind = nullptr, *d_q_prep_ref = nullptr, *d_iq_ind = nullptr, *d_iq_ref = nullptr;
        float *d_score_ind = nullptr, *d_score_ref = nullptr, *d_part_ind = nullptr, *d_part_ref = nullptr;
        int32_t *d_sel_ind = nullptr, *d_sel_ref = nullptr, *d_cnt_ind = nullptr, *d_cnt_ref = nullptr;
        float *d_out_ind = nullptr, *d_out_ref = nullptr, *d_out_gen_ind = nullptr, *d_out_gen_ref = nullptr;
        void *d_q8_ind = nullptr, *d_q8_ref = nullptr;
        long long* d_at = nullptr;
        Q4StepIndirectMeta* d_meta = nullptr;

        ck(cudaMalloc(&d_q, h_q.size() * 4), "m");
        ck(cudaMalloc(&d_qg, h_qg.size() * 4), "m");
        ck(cudaMalloc(&d_k, h_k.size() * 4), "m");
        ck(cudaMalloc(&d_v, h_v.size() * 4), "m");
        ck(cudaMalloc(&d_qnorm, h_qnorm.size() * 4), "m");
        ck(cudaMalloc(&d_knorm, h_knorm.size() * 4), "m");
        ck(cudaMalloc(&d_ikraw, h_ikraw.size() * 4), "m");
        ck(cudaMalloc(&d_iqraw, h_iqraw.size() * 4), "m");
        ck(cudaMalloc(&d_iknorm, h_iknorm.size() * 4), "m");
        ck(cudaMalloc(&d_iqnorm, h_iqnorm.size() * 4), "m");
        ck(cudaMalloc(&d_q_prep_ind, h_q.size() * 4), "m");
        ck(cudaMalloc(&d_q_prep_ref, h_q.size() * 4), "m");
        ck(cudaMalloc(&d_iq_ind, h_iqraw.size() * 4), "m");
        ck(cudaMalloc(&d_iq_ref, h_iqraw.size() * 4), "m");
        ck(cudaMalloc(&d_score_ind, (size_t) R * max_blocks * 4), "m");
        ck(cudaMalloc(&d_score_ref, (size_t) R * max_blocks * 4), "m");
        ck(cudaMalloc(&d_part_ind, part_floats * 4), "m");
        ck(cudaMalloc(&d_part_ref, part_floats * 4), "m");
        ck(cudaMalloc(&d_sel_ind, (size_t) R * sel_cap * 4), "m");
        ck(cudaMalloc(&d_sel_ref, (size_t) R * sel_cap * 4), "m");
        ck(cudaMalloc(&d_cnt_ind, (size_t) R * 4), "m");
        ck(cudaMalloc(&d_cnt_ref, (size_t) R * 4), "m");
        ck(cudaMalloc(&d_out_ind, (size_t) R * hq * 4), "m");
        ck(cudaMalloc(&d_out_ref, (size_t) R * hq * 4), "m");
        ck(cudaMalloc(&d_out_gen_ind, (size_t) R * hq * 4), "m");
        ck(cudaMalloc(&d_out_gen_ref, (size_t) R * hq * 4), "m");
        ck(cudaMalloc(&d_q8_ind, xq_bytes), "m");
        ck(cudaMalloc(&d_q8_ref, xq_bytes), "m");
        ck(cudaMalloc(&d_at, (size_t) R * 2 * sizeof(long long)), "m");
        ck(cudaMalloc(&d_meta, sizeof(Q4StepIndirectMeta)), "m");

        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_qnorm, h_qnorm.data(), h_qnorm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_knorm, h_knorm.data(), h_knorm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ikraw, h_ikraw.data(), h_ikraw.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_iqraw, h_iqraw.data(), h_iqraw.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_iknorm, h_iknorm.data(), h_iknorm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_iqnorm, h_iqnorm.data(), h_iqnorm.size() * 4, cudaMemcpyHostToDevice), "c");

        const int kv_modes[3] = {kQsaSegQ8_0, kQsaSegNvfp4, kQsaSegFp16};
        for (int kv_mode : kv_modes) {
            const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, hd);
            const size_t k_slot_b = (kv_mode == kQsaSegFp16)   ? ((size_t) max_ctx * kv_dim * sizeof(uint16_t))
                                    : (kv_mode == kQsaSegQ8_0) ? ((size_t) max_ctx * kv_dim * sizeof(int8_t))
                                                               : ((size_t) max_ctx * nv4_row_b);
            const size_t aux_slot_b = (kv_mode == kQsaSegQ8_0) ? ((size_t) max_ctx * (kv_dim >> 5) * sizeof(uint16_t)) : 0u;
            const size_t pool_slot_b = (size_t) max_blocks * idx_dim * sizeof(float);
            const size_t ring_slot_b = (size_t) raw_ring * idx_dim * sizeof(float);

            std::vector<uint8_t> h_k_init((size_t) n_seqs * k_slot_b);
            std::vector<uint8_t> h_v_init((size_t) n_seqs * k_slot_b);
            std::vector<uint8_t> h_ka_init((size_t) n_seqs * aux_slot_b);
            std::vector<uint8_t> h_va_init((size_t) n_seqs * aux_slot_b);
            auto fill_rand_bytes = [&](std::vector<uint8_t>& buf, bool fp16_safe) {
                if (fp16_safe) {
                    std::uniform_real_distribution<float> d(-0.5f, 0.5f);
                    auto* p = reinterpret_cast<uint16_t*>(buf.data());
                    for (size_t i = 0; i < buf.size() / 2; ++i) {
                        const __half h = __float2half(d(rng));
                        std::memcpy(&p[i], &h, 2);
                    }
                } else {
                    std::uniform_int_distribution<int> d(0, 255);
                    for (uint8_t& b : buf) b = (uint8_t) d(rng);
                }
            };
            if (kv_mode == kQsaSegFp16) {
                fill_rand_bytes(h_k_init, true);
                fill_rand_bytes(h_v_init, true);
            } else if (kv_mode == kQsaSegQ8_0) {
                fill_rand_bytes(h_k_init, false);
                fill_rand_bytes(h_v_init, false);
                fill_rand_bytes(h_ka_init, true);
                fill_rand_bytes(h_va_init, true);
            } else {
                // NVFP4: fill random packed nibbles + valid small UE4M3 scales (0x38 = 1.0f).
                fill_rand_bytes(h_k_init, false);
                fill_rand_bytes(h_v_init, false);
                const size_t head_b = (size_t) (hd >> 1) + (size_t) (hd >> 4);
                for (int s = 0; s < n_seqs; ++s) {
                    for (int pos = 0; pos < max_ctx; ++pos) {
                        for (int h = 0; h < n_kv; ++h) {
                            const size_t base = (size_t) s * k_slot_b + ((size_t) pos * n_kv + h) * head_b;
                            for (int g = 0; g < (hd >> 4); ++g) {
                                h_k_init[base + (hd >> 1) + g] = 0x38;
                                h_v_init[base + (hd >> 1) + g] = 0x38;
                            }
                        }
                    }
                }
            }
            const auto h_pool_init = rand_vec((size_t) n_seqs * max_blocks * idx_dim, rng, 0.5f);
            const auto h_ring_init = rand_vec((size_t) n_seqs * raw_ring * idx_dim, rng, 0.5f);

            uint8_t *d_k_ind = nullptr, *d_v_ind = nullptr, *d_ka_ind = nullptr, *d_va_ind = nullptr;
            uint8_t *d_k_ref = nullptr, *d_v_ref = nullptr, *d_ka_ref = nullptr, *d_va_ref = nullptr;
            float *d_pool_ind = nullptr, *d_ring_ind = nullptr, *d_pool_ref = nullptr, *d_ring_ref = nullptr;
            QsaSegSlot *d_slots_ind = nullptr, *d_slots_ref = nullptr;

            ck(cudaMalloc(&d_k_ind, h_k_init.size()), "m");
            ck(cudaMalloc(&d_v_ind, h_v_init.size()), "m");
            ck(cudaMalloc(&d_k_ref, h_k_init.size()), "m");
            ck(cudaMalloc(&d_v_ref, h_v_init.size()), "m");
            if (aux_slot_b > 0) {
                ck(cudaMalloc(&d_ka_ind, h_ka_init.size()), "m");
                ck(cudaMalloc(&d_va_ind, h_va_init.size()), "m");
                ck(cudaMalloc(&d_ka_ref, h_ka_init.size()), "m");
                ck(cudaMalloc(&d_va_ref, h_va_init.size()), "m");
            }
            ck(cudaMalloc(&d_pool_ind, h_pool_init.size() * 4), "m");
            ck(cudaMalloc(&d_ring_ind, h_ring_init.size() * 4), "m");
            ck(cudaMalloc(&d_pool_ref, h_pool_init.size() * 4), "m");
            ck(cudaMalloc(&d_ring_ref, h_ring_init.size() * 4), "m");
            ck(cudaMalloc(&d_slots_ind, (size_t) n_seqs * sizeof(QsaSegSlot)), "m");
            ck(cudaMalloc(&d_slots_ref, (size_t) n_seqs * sizeof(QsaSegSlot)), "m");

            std::vector<QsaSegSlot> hs_ind(n_seqs), hs_ref(n_seqs);
            for (int s = 0; s < n_seqs; ++s) {
                hs_ind[s].k_primary = d_k_ind + (size_t) s * k_slot_b;
                hs_ind[s].v_primary = d_v_ind + (size_t) s * k_slot_b;
                hs_ind[s].k_aux = aux_slot_b ? (d_ka_ind + (size_t) s * aux_slot_b) : nullptr;
                hs_ind[s].v_aux = aux_slot_b ? (d_va_ind + (size_t) s * aux_slot_b) : nullptr;
                hs_ind[s].idx_pool = d_pool_ind + (size_t) s * max_blocks * idx_dim;
                hs_ind[s].idx_raw_ring = d_ring_ind + (size_t) s * raw_ring * idx_dim;

                hs_ref[s].k_primary = d_k_ref + (size_t) s * k_slot_b;
                hs_ref[s].v_primary = d_v_ref + (size_t) s * k_slot_b;
                hs_ref[s].k_aux = aux_slot_b ? (d_ka_ref + (size_t) s * aux_slot_b) : nullptr;
                hs_ref[s].v_aux = aux_slot_b ? (d_va_ref + (size_t) s * aux_slot_b) : nullptr;
                hs_ref[s].idx_pool = d_pool_ref + (size_t) s * max_blocks * idx_dim;
                hs_ref[s].idx_raw_ring = d_ring_ref + (size_t) s * raw_ring * idx_dim;
            }
            ck(cudaMemcpy(d_slots_ind, hs_ind.data(), (size_t) n_seqs * sizeof(QsaSegSlot), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_slots_ref, hs_ref.data(), (size_t) n_seqs * sizeof(QsaSegSlot), cudaMemcpyHostToDevice), "c");

            auto make_meta_and_at = [&](const ReplayCase& rc, Q4StepIndirectMeta& hm, std::vector<long long>& hat) {
                hm = Q4StepIndirectMeta{};
                hat.assign((size_t) R * 2u, 0);
                int r_cur = 0;
                for (int sg = 0; sg < rc.n_segs; ++sg) {
                    for (int j = 0; j < rc.rows[sg]; ++j) {
                        hm.row_map.slot[r_cur + j] = (uint8_t) rc.seqs[sg];
                        hat[2 * (r_cur + j)] = (long long) (rc.pos0[sg] + j);
                        hat[2 * (r_cur + j) + 1] = (long long) (rc.pos0[sg] + j);
                    }
                    r_cur += rc.rows[sg];
                }
            };

            Q4StepIndirectMeta cap_hm{};
            std::vector<long long> cap_at;
            make_meta_and_at(cases[0], cap_hm, cap_at);
            ck(cudaMemcpyAsync(d_meta, &cap_hm, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "c");
            ck(cudaMemcpyAsync(d_at, cap_at.data(), cap_at.size() * sizeof(long long), cudaMemcpyHostToDevice, st), "c");
            const QsaSegRowMap zero_rm{};
            const QsaSegRowMap* const d_rm = &d_meta->row_map;
            const bool sparse = (kv_mode != kQsaSegNvfp4);   // test both sparse=true (q8_0, fp16) and sparse=false (nvfp4)
            const int max_kv_cells = sparse ? sel_cap : max_ctx;

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin qsa cap");
            q4_idx_store_pool_seg(d_ikraw, d_iknorm, d_slots_ind, zero_rm, d_at,
                                  idx_dim, idx_block, n_rot, theta_scale, 1, R, eps, st, d_rm);
            if (kv_mode == kQsaSegFp16) {
                q4_attn_prep_f16_seg(d_qg, d_k, d_v, d_qnorm, d_knorm,
                                     d_q_prep_ind, d_slots_ind, zero_rm, d_at,
                                     d_iqraw, d_iqnorm, d_iq_ind,
                                     hd, n_head, n_kv, idx_heads, idx_dim,
                                     n_rot, theta_scale, R, eps, st, d_rm);
            } else {
                q4_kv_store_seg(d_k, d_v, d_slots_ind, zero_rm, d_at, kv_mode, n_kv, hd, 0, R, st, d_rm);
            }
            // Exercise chunked q4_qsa_score_seg with row_off=0 and row_off=2!
            const float* iq_in_ind = (kv_mode == kQsaSegFp16) ? d_iq_ind : d_iqraw;
            q4_qsa_score_seg(iq_in_ind, d_slots_ind, zero_rm, d_at,
                             d_score_ind, max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, 2, st,
                             d_rm, 0);
            q4_qsa_score_seg(iq_in_ind + (size_t) 2 * idx_heads * idx_dim, d_slots_ind, zero_rm, d_at + 4,
                             d_score_ind + (size_t) 2 * max_blocks, max_blocks, max_blocks, top_blocks, idx_heads,
                             idx_dim, idx_block, 2, st, d_rm, 2);
            q4_qsa_topk_seg(d_score_ind, max_blocks, d_sel_ind, sel_cap, d_cnt_ind, top_blocks, idx_block, d_at, R, st);
            const float* q_in_ind = (kv_mode == kQsaSegFp16) ? d_q_prep_ind : d_q;
            if (!q4_seg_attend(q_in_ind, d_slots_ind, zero_rm, d_at,
                               sparse ? d_sel_ind : nullptr, sel_cap, sparse ? d_cnt_ind : nullptr,
                               d_out_ind, d_part_ind, part_floats, kv_mode, sparse, max_kv_cells,
                               hd, n_head, n_kv, 0, R, attn_scale, st, d_qg, d_q8_ind, d_rm)) {
                std::fprintf(stderr, "FAIL indirect q4_seg_attend returned false (kv_mode=%d)\n", kv_mode);
                std::exit(1);
            }
            if (!q4_seg_attend_generic(q_in_ind, d_slots_ind, zero_rm, d_at,
                                       sparse ? d_sel_ind : nullptr, sel_cap, sparse ? d_cnt_ind : nullptr,
                                       d_out_gen_ind, kv_mode, sparse, hd, n_head, n_kv, 0, R, attn_scale, st,
                                       d_qg, nullptr, d_rm)) {
                std::fprintf(stderr, "FAIL indirect q4_seg_attend_generic returned false (kv_mode=%d)\n", kv_mode);
                std::exit(1);
            }
            ck(cudaStreamEndCapture(st, &graph), "end qsa cap");
            ck(cudaGraphInstantiate(&exec, graph, 0), "inst qsa");
            ck(cudaGraphDestroy(graph), "destroy qsa graph");

            for (const ReplayCase& rc : cases) {
                ck(cudaMemcpyAsync(d_k_ind, h_k_init.data(), h_k_init.size(), cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_v_ind, h_v_init.data(), h_v_init.size(), cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_k_ref, h_k_init.data(), h_k_init.size(), cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_v_ref, h_v_init.data(), h_v_init.size(), cudaMemcpyHostToDevice, st), "c");
                if (aux_slot_b > 0) {
                    ck(cudaMemcpyAsync(d_ka_ind, h_ka_init.data(), h_ka_init.size(), cudaMemcpyHostToDevice, st), "c");
                    ck(cudaMemcpyAsync(d_va_ind, h_va_init.data(), h_va_init.size(), cudaMemcpyHostToDevice, st), "c");
                    ck(cudaMemcpyAsync(d_ka_ref, h_ka_init.data(), h_ka_init.size(), cudaMemcpyHostToDevice, st), "c");
                    ck(cudaMemcpyAsync(d_va_ref, h_va_init.data(), h_va_init.size(), cudaMemcpyHostToDevice, st), "c");
                }
                ck(cudaMemcpyAsync(d_pool_ind, h_pool_init.data(), h_pool_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_ring_ind, h_ring_init.data(), h_ring_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_pool_ref, h_pool_init.data(), h_pool_init.size() * 4, cudaMemcpyHostToDevice, st), "c");
                ck(cudaMemcpyAsync(d_ring_ref, h_ring_init.data(), h_ring_init.size() * 4, cudaMemcpyHostToDevice, st), "c");

                Q4StepIndirectMeta hm{};
                std::vector<long long> hat;
                make_meta_and_at(rc, hm, hat);
                ck(cudaMemcpyAsync(d_meta, &hm, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "meta h2d");
                ck(cudaMemcpyAsync(d_at, hat.data(), hat.size() * sizeof(long long), cudaMemcpyHostToDevice, st), "at h2d");
                ck(cudaGraphLaunch(exec, st), "qsa graph launch");

                // Direct non-indirect reference calls with by-value row_map.
                const QsaSegRowMap rm_ref = hm.row_map;
                QsaSegRowMap sub0{}, sub2{};
                sub0.slot[0] = rm_ref.slot[0]; sub0.slot[1] = rm_ref.slot[1];
                sub2.slot[0] = rm_ref.slot[2]; sub2.slot[1] = rm_ref.slot[3];

                q4_idx_store_pool_seg(d_ikraw, d_iknorm, d_slots_ref, rm_ref, d_at,
                                      idx_dim, idx_block, n_rot, theta_scale, 1, R, eps, st);
                if (kv_mode == kQsaSegFp16) {
                    q4_attn_prep_f16_seg(d_qg, d_k, d_v, d_qnorm, d_knorm,
                                         d_q_prep_ref, d_slots_ref, rm_ref, d_at,
                                         d_iqraw, d_iqnorm, d_iq_ref,
                                         hd, n_head, n_kv, idx_heads, idx_dim,
                                         n_rot, theta_scale, R, eps, st);
                } else {
                    q4_kv_store_seg(d_k, d_v, d_slots_ref, rm_ref, d_at, kv_mode, n_kv, hd, 0, R, st);
                }
                const float* iq_in_ref = (kv_mode == kQsaSegFp16) ? d_iq_ref : d_iqraw;
                q4_qsa_score_seg(iq_in_ref, d_slots_ref, sub0, d_at,
                                 d_score_ref, max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, 2, st);
                q4_qsa_score_seg(iq_in_ref + (size_t) 2 * idx_heads * idx_dim, d_slots_ref, sub2, d_at + 4,
                                 d_score_ref + (size_t) 2 * max_blocks, max_blocks, max_blocks, top_blocks, idx_heads,
                                 idx_dim, idx_block, 2, st);
                q4_qsa_topk_seg(d_score_ref, max_blocks, d_sel_ref, sel_cap, d_cnt_ref, top_blocks, idx_block, d_at, R, st);
                const float* q_in_ref = (kv_mode == kQsaSegFp16) ? d_q_prep_ref : d_q;
                if (!q4_seg_attend(q_in_ref, d_slots_ref, rm_ref, d_at,
                                   sparse ? d_sel_ref : nullptr, sel_cap, sparse ? d_cnt_ref : nullptr,
                                   d_out_ref, d_part_ref, part_floats, kv_mode, sparse, max_kv_cells,
                                   hd, n_head, n_kv, 0, R, attn_scale, st, d_qg, d_q8_ref)) {
                    std::fprintf(stderr, "FAIL ref q4_seg_attend returned false (kv_mode=%d)\n", kv_mode);
                    std::exit(1);
                }
                if (!q4_seg_attend_generic(q_in_ref, d_slots_ref, rm_ref, d_at,
                                           sparse ? d_sel_ref : nullptr, sel_cap, sparse ? d_cnt_ref : nullptr,
                                           d_out_gen_ref, kv_mode, sparse, hd, n_head, n_kv, 0, R, attn_scale, st,
                                           d_qg, nullptr)) {
                    std::fprintf(stderr, "FAIL ref q4_seg_attend_generic returned false (kv_mode=%d)\n", kv_mode);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(st), "sync qsa");

                auto check_dev_eq = [&](const void* p_ind, const void* p_ref, size_t bytes, const char* tag) {
                    std::vector<uint8_t> a(bytes), b(bytes);
                    ck(cudaMemcpy(a.data(), p_ind, bytes, cudaMemcpyDeviceToHost), "d2h a");
                    ck(cudaMemcpy(b.data(), p_ref, bytes, cudaMemcpyDeviceToHost), "d2h b");
                    ck_bits_eq(a.data(), b.data(), bytes, tag, rc.name);
                };
                check_dev_eq(d_out_ind, d_out_ref, (size_t) R * hq * 4, "seg_attend_out");
                check_dev_eq(d_q8_ind, d_q8_ref, xq_bytes, "seg_attend_q8_out");
                check_dev_eq(d_out_gen_ind, d_out_gen_ref, (size_t) R * hq * 4, "seg_attend_generic_out");
                check_dev_eq(d_k_ind, d_k_ref, h_k_init.size(), "all_8_slots_k");
                check_dev_eq(d_v_ind, d_v_ref, h_v_init.size(), "all_8_slots_v");
                if (aux_slot_b > 0) {
                    check_dev_eq(d_ka_ind, d_ka_ref, h_ka_init.size(), "all_8_slots_k_aux");
                    check_dev_eq(d_va_ind, d_va_ref, h_va_init.size(), "all_8_slots_v_aux");
                }
                check_dev_eq(d_pool_ind, d_pool_ref, h_pool_init.size() * 4, "all_8_slots_idx_pool");
                check_dev_eq(d_ring_ind, d_ring_ref, h_ring_init.size() * 4, "all_8_slots_idx_ring");
                (void) pool_slot_b;
                (void) ring_slot_b;
            }

            ck(cudaGraphExecDestroy(exec), "destroy qsa exec");
            cudaFree(d_k_ind); cudaFree(d_v_ind); cudaFree(d_k_ref); cudaFree(d_v_ref);
            if (d_ka_ind) { cudaFree(d_ka_ind); cudaFree(d_va_ind); cudaFree(d_ka_ref); cudaFree(d_va_ref); }
            cudaFree(d_pool_ind); cudaFree(d_ring_ind); cudaFree(d_pool_ref); cudaFree(d_ring_ref);
            cudaFree(d_slots_ind); cudaFree(d_slots_ref);
        }

        cudaFree(d_q); cudaFree(d_qg); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_qnorm); cudaFree(d_knorm); cudaFree(d_ikraw); cudaFree(d_iqraw);
        cudaFree(d_iknorm); cudaFree(d_iqnorm);
        cudaFree(d_q_prep_ind); cudaFree(d_q_prep_ref); cudaFree(d_iq_ind); cudaFree(d_iq_ref);
        cudaFree(d_score_ind); cudaFree(d_score_ref); cudaFree(d_part_ind); cudaFree(d_part_ref);
        cudaFree(d_sel_ind); cudaFree(d_sel_ref); cudaFree(d_cnt_ind); cudaFree(d_cnt_ref);
        cudaFree(d_out_ind); cudaFree(d_out_ref); cudaFree(d_out_gen_ind); cudaFree(d_out_gen_ref);
        cudaFree(d_q8_ind); cudaFree(d_q8_ref); cudaFree(d_at); cudaFree(d_meta);
    }

    std::printf("PASS step_indirect_meta_graph_replay (0-ULP bit-exact across 3 seq/grouping/snap replays, pdl=0/1 supported=%d: GDN+GDN_RO[f32+bf16]+PLE+PLE_RO+hn_scatter + QSA/Q8_0/NVFP4/FP16 TC+generic)\n",
                strata::kernels::pdl_supported() ? 1 : 0);
}
#endif

static_assert(sizeof(QsaSegRowMap) == kQsaSegMaxRows, "QsaSegRowMap size must remain 64 bytes");
static_assert(std::is_trivially_copyable_v<QsaSegRowMap>, "QsaSegRowMap must remain trivially copyable");
static_assert(std::is_standard_layout_v<QsaSegRowMap>, "QsaSegRowMap must remain standard layout");
static_assert(offsetof(QsaSegRowMap, slot) == 0, "QsaSegRowMap::slot must remain at offset 0");

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
__global__ void test_qsa_row_map_at_kernel(QsaSegRowMap row_map, const int* __restrict__ idx_order,
                                           uint8_t* __restrict__ out) {
    const int tid = (int) threadIdx.x;
    if (tid < kQsaSegMaxRows) {
        const int idx = idx_order ? idx_order[tid] : tid;
        out[tid] = row_map.at(idx);
    }
}

void test_qsa_row_map_at_and_score_seg(std::mt19937& rng, cudaStream_t st) {
    // 1. Exhaustive QsaSegRowMap::at(0..63) verification across distinct non-trivial byte patterns
    //    (both sequential and runtime-permuted index order).
    std::vector<QsaSegRowMap> patterns(4);
    const uint8_t edge_bytes[8] = {0x00u, 0x01u, 0x7Fu, 0x80u, 0x81u, 0xAAu, 0xFEu, 0xFFu};
    for (int i = 0; i < kQsaSegMaxRows; ++i) {
        patterns[0].slot[i] = (uint8_t) ((i * 37 + 19) & 0xFF);
        patterns[1].slot[i] = (uint8_t) (((63 - i) * 41 + 0x83) & 0xFF);
        patterns[2].slot[i] = edge_bytes[((i >> 3) + (i & 7)) & 7];
        patterns[3].slot[i] = (uint8_t) (rng() & 0xFFu);
    }

    std::vector<int> h_perm(kQsaSegMaxRows);
    std::iota(h_perm.begin(), h_perm.end(), 0);
    std::shuffle(h_perm.begin(), h_perm.end(), rng);

    int* d_perm = nullptr;
    uint8_t* d_out = nullptr;
    ck(cudaMalloc(&d_perm, (size_t) kQsaSegMaxRows * sizeof(int)), "rm_at d_perm");
    ck(cudaMalloc(&d_out, (size_t) kQsaSegMaxRows * sizeof(uint8_t)), "rm_at d_out");
    ck(cudaMemcpy(d_perm, h_perm.data(), (size_t) kQsaSegMaxRows * sizeof(int), cudaMemcpyHostToDevice), "rm_at perm");

    std::vector<uint8_t> h_out(kQsaSegMaxRows);
    for (size_t p = 0; p < patterns.size(); ++p) {
        for (int use_perm = 0; use_perm < 2; ++use_perm) {
            ck(cudaMemsetAsync(d_out, 0x55, (size_t) kQsaSegMaxRows, st), "rm_at memset");
            test_qsa_row_map_at_kernel<<<1, kQsaSegMaxRows, 0, st>>>(
                patterns[p], use_perm ? d_perm : nullptr, d_out);
            ck(cudaGetLastError(), "rm_at launch");
            ck(cudaStreamSynchronize(st), "rm_at sync");
            ck(cudaMemcpy(h_out.data(), d_out, (size_t) kQsaSegMaxRows, cudaMemcpyDeviceToHost), "rm_at d2h");
            for (int i = 0; i < kQsaSegMaxRows; ++i) {
                const int idx = use_perm ? h_perm[i] : i;
                if (h_out[i] != patterns[p].slot[idx]) {
                    std::fprintf(stderr,
                                 "FAIL QsaSegRowMap::at pattern=%zu perm=%d tid=%d idx=%d: got=0x%02x want=0x%02x\n",
                                 p, use_perm, i, idx, (unsigned) h_out[i], (unsigned) patterns[p].slot[idx]);
                    std::exit(1);
                }
            }
        }
    }
    cudaFree(d_perm);
    cudaFree(d_out);

    // 2. Full-64-row q4_qsa_score_seg parity: host by-value row_map (d_row_map == nullptr) vs
    //    device indirect (d_row_map != nullptr, both full and chunked row_off) vs FP64 host reference.
    const int rows = kQsaSegMaxRows;
    const int n_slots = 16;
    const int idx_heads = 4;
    const int idx_block = 4;
    const int max_blocks = 12;
    const int score_stride = 16;
    const int top_blocks = 4;
    const float sentinel = 1234.5f;

    QsaSegRowMap rm{};
    std::vector<long long> h_at((size_t) rows * 2u, 0);
    for (int t = 0; t < rows; ++t) {
        rm.slot[t] = (uint8_t) ((t * 7 + 3) % n_slots);
        long long pos = 0;
        if (t == 0) {
            pos = 0;  // nv == 0 <= top_blocks (short row early exit)
        } else if ((t % 9) == 0) {
            const int nv = 1 + (t % top_blocks);  // 1..top_blocks (short row early exit)
            pos = (long long) nv * idx_block - 1;
        } else {
            const int nv = top_blocks + 1 + (t % (max_blocks - top_blocks));  // top_blocks+1..max_blocks
            pos = (long long) nv * idx_block + (t % idx_block) - 1;
        }
        h_at[2 * t] = pos;
        h_at[2 * t + 1] = pos;
    }

    QsaSegRowMap* d_rm = nullptr;
    long long* d_at = nullptr;
    QsaSegSlot* d_slots = nullptr;
    ck(cudaMalloc(&d_rm, sizeof(QsaSegRowMap)), "score_seg d_rm");
    ck(cudaMalloc(&d_at, h_at.size() * sizeof(long long)), "score_seg d_at");
    ck(cudaMalloc(&d_slots, (size_t) n_slots * sizeof(QsaSegSlot)), "score_seg d_slots");
    ck(cudaMemcpy(d_rm, &rm, sizeof(QsaSegRowMap), cudaMemcpyHostToDevice), "score_seg rm h2d");
    ck(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(long long), cudaMemcpyHostToDevice), "score_seg at h2d");

    double worst_err = 0.0;
    for (const int idx_dim : {128, 64}) {
        const auto h_pools = rand_vec((size_t) n_slots * (size_t) max_blocks * (size_t) idx_dim, rng, 1.0f);
        const auto h_idx_q = rand_vec((size_t) rows * (size_t) idx_heads * (size_t) idx_dim, rng, 1.0f);
        const std::vector<float> h_init((size_t) rows * (size_t) score_stride, sentinel);

        float *d_pools = nullptr, *d_idx_q = nullptr;
        float *d_score_val = nullptr, *d_score_ind = nullptr, *d_score_chunk = nullptr;
        const size_t score_bytes = h_init.size() * sizeof(float);
        ck(cudaMalloc(&d_pools, h_pools.size() * sizeof(float)), "score_seg pools");
        ck(cudaMalloc(&d_idx_q, h_idx_q.size() * sizeof(float)), "score_seg idx_q");
        ck(cudaMalloc(&d_score_val, score_bytes), "score_seg val");
        ck(cudaMalloc(&d_score_ind, score_bytes), "score_seg ind");
        ck(cudaMalloc(&d_score_chunk, score_bytes), "score_seg chunk");
        ck(cudaMemcpy(d_pools, h_pools.data(), h_pools.size() * sizeof(float), cudaMemcpyHostToDevice), "pools h2d");
        ck(cudaMemcpy(d_idx_q, h_idx_q.data(), h_idx_q.size() * sizeof(float), cudaMemcpyHostToDevice), "idx_q h2d");
        ck(cudaMemcpy(d_score_val, h_init.data(), score_bytes, cudaMemcpyHostToDevice), "val init");
        ck(cudaMemcpy(d_score_ind, h_init.data(), score_bytes, cudaMemcpyHostToDevice), "ind init");
        ck(cudaMemcpy(d_score_chunk, h_init.data(), score_bytes, cudaMemcpyHostToDevice), "chunk init");

        std::vector<QsaSegSlot> h_slots((size_t) n_slots);
        for (int s = 0; s < n_slots; ++s) {
            h_slots[(size_t) s].idx_pool = d_pools + (size_t) s * (size_t) max_blocks * (size_t) idx_dim;
        }
        ck(cudaMemcpy(d_slots, h_slots.data(), (size_t) n_slots * sizeof(QsaSegSlot), cudaMemcpyHostToDevice),
           "slots h2d");

        // By-value row_map (d_row_map == nullptr)
        q4_qsa_score_seg(d_idx_q, d_slots, rm, d_at, d_score_val, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0);

        // Device indirect d_row_map != nullptr with zeroed by-value row_map
        const QsaSegRowMap zero_rm{};
        q4_qsa_score_seg(d_idx_q, d_slots, zero_rm, d_at, d_score_ind, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, rows, st, d_rm, 0);

        // Chunked device indirect with non-zero row_off
        const int split = 25;
        q4_qsa_score_seg(d_idx_q, d_slots, zero_rm, d_at, d_score_chunk, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, split, st, d_rm, 0);
        q4_qsa_score_seg(d_idx_q + (size_t) split * (size_t) idx_heads * (size_t) idx_dim, d_slots, zero_rm,
                         d_at + 2 * split, d_score_chunk + (size_t) split * (size_t) score_stride, score_stride,
                         max_blocks, top_blocks, idx_heads, idx_dim, idx_block, rows - split, st, d_rm, split);

        ck(cudaStreamSynchronize(st), "score_seg sync");

        std::vector<float> h_val(h_init.size()), h_ind(h_init.size()), h_chunk(h_init.size());
        ck(cudaMemcpy(h_val.data(), d_score_val, score_bytes, cudaMemcpyDeviceToHost), "val d2h");
        ck(cudaMemcpy(h_ind.data(), d_score_ind, score_bytes, cudaMemcpyDeviceToHost), "ind d2h");
        ck(cudaMemcpy(h_chunk.data(), d_score_chunk, score_bytes, cudaMemcpyDeviceToHost), "chunk d2h");

        if (std::memcmp(h_val.data(), h_ind.data(), score_bytes) != 0) {
            std::fprintf(stderr, "FAIL q4_qsa_score_seg by-value vs device-indirect mismatch (idx_dim=%d)\n", idx_dim);
            std::exit(1);
        }
        if (std::memcmp(h_val.data(), h_chunk.data(), score_bytes) != 0) {
            std::fprintf(stderr, "FAIL q4_qsa_score_seg by-value vs chunked row_off mismatch (idx_dim=%d)\n", idx_dim);
            std::exit(1);
        }

        const double inv_sqrt_d = 1.0 / std::sqrt((double) idx_dim);
        for (int t = 0; t < rows; ++t) {
            const long long nv = (h_at[2 * t] + 1) / idx_block;
            const int sid = (int) rm.slot[t];
            for (int b = 0; b < score_stride; ++b) {
                const float got = h_val[(size_t) t * (size_t) score_stride + (size_t) b];
                if (b >= max_blocks || nv <= top_blocks) {
                    if (got != sentinel) {
                        std::fprintf(stderr,
                                     "FAIL q4_qsa_score_seg sentinel overwritten (idx_dim=%d t=%d b=%d nv=%lld): got=%g\n",
                                     idx_dim, t, b, nv, (double) got);
                        std::exit(1);
                    }
                } else if (b >= nv) {
                    if (!(std::isinf(got) && got < 0.0f)) {
                        std::fprintf(stderr,
                                     "FAIL q4_qsa_score_seg tail not -inf (idx_dim=%d t=%d b=%d nv=%lld): got=%g\n",
                                     idx_dim, t, b, nv, (double) got);
                        std::exit(1);
                    }
                } else {
                    double total = 0.0;
                    const size_t k_off = ((size_t) sid * (size_t) max_blocks + (size_t) b) * (size_t) idx_dim;
                    for (int h = 0; h < idx_heads; ++h) {
                        const size_t q_off = ((size_t) t * (size_t) idx_heads + (size_t) h) * (size_t) idx_dim;
                        double dot = 0.0;
                        for (int d = 0; d < idx_dim; ++d) {
                            dot += (double) h_pools[k_off + (size_t) d] * (double) h_idx_q[q_off + (size_t) d];
                        }
                        if (dot > 0.0) total += dot;
                    }
                    const double ref = total * inv_sqrt_d;
                    const double err = std::fabs((double) got - ref);
                    worst_err = std::max(worst_err, err);
                    if (err > 1e-4) {
                        std::fprintf(stderr,
                                     "FAIL q4_qsa_score_seg ref mismatch (idx_dim=%d t=%d b=%d sid=%d): got=%.6f ref=%.6f err=%.3e\n",
                                     idx_dim, t, b, sid, (double) got, ref, err);
                        std::exit(1);
                    }
                }
            }
        }

        cudaFree(d_pools);
        cudaFree(d_idx_q);
        cudaFree(d_score_val);
        cudaFree(d_score_ind);
        cudaFree(d_score_chunk);
    }

    cudaFree(d_rm);
    cudaFree(d_at);
    cudaFree(d_slots);
    std::printf("PASS qsa_row_map_at_and_score_seg (4 patterns x seq/perm idx=0..63 + 64-row score_seg by-value/indirect/chunked 0-ULP, idx_dim=128/64, max_fp64_err=%.2e)\n",
                worst_err);
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
static double rel_l2_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

static std::vector<uint16_t> pack_f32_to_bf16_host(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = gdn_f32_to_bf16_rtne(v[i]);
    return out;
}

static std::vector<float> unpack_bf16_to_f32_host(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        const uint32_t u = gdn_bf16_to_f32_bits(v[i]);
        std::memcpy(&out[i], &u, sizeof(float));
    }
    return out;
}

void test_gdn_bf16_convert_roundtrip(std::mt19937& rng, cudaStream_t st) {
    // 1. Special edge values + RTNE tie-breaking + subnormal/exp range preservation (1e-30 stays finite in BF16!)
    auto bits_f = [](uint32_t u) {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    const std::vector<float> special = {
        0.0f, -0.0f, 1.0f, -1.0f, 3.14159265f, -2.71828183f,
        1e-30f, -1e-30f, 1e-37f, -1e-37f, 1e-40f, 65504.0f, 1e20f, -1e20f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        bits_f(0x3F808000u),  // tie to even -> 0x3F80
        bits_f(0x3F818000u),  // tie to even -> 0x3F82
        bits_f(0x3F808001u),  // above half -> 0x3F81
        bits_f(0xBF808000u),  // negative tie to even -> 0xBF80
        bits_f(0xBF818000u),  // negative tie to even -> 0xBF82
    };
    for (const size_t n : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(5), size_t(17),
                           size_t(256), size_t(4096), size_t(524288)}) {
        std::vector<float> src = rand_vec(n, rng, 5.0f);
        for (size_t i = 0; i < std::min(n, special.size()); ++i) src[i] = special[i];

        // Allocate with +4 element padding so we can test both aligned (vec4) and unaligned (+1 scalar) paths.
        float *d_in = nullptr, *d_out = nullptr;
        uint16_t *d_b1 = nullptr, *d_b2 = nullptr;
        ck(cudaMalloc(&d_in, (n + 4) * sizeof(float)), "bf16rt d_in");
        ck(cudaMalloc(&d_out, (n + 4) * sizeof(float)), "bf16rt d_out");
        ck(cudaMalloc(&d_b1, (n + 4) * sizeof(uint16_t)), "bf16rt d_b1");
        ck(cudaMalloc(&d_b2, (n + 4) * sizeof(uint16_t)), "bf16rt d_b2");

        for (size_t off : {size_t(0), size_t(1)}) {
            if (off > 0 && n > 4096) continue;
            ck(cudaMemcpy(d_in + off, src.data(), n * sizeof(float), cudaMemcpyHostToDevice), "bf16rt h2d");
            q4_f32_to_bf16(d_in + off, d_b1 + off, n, st);
            q4_bf16_to_f32(d_b1 + off, d_out + off, n, st);
            q4_f32_to_bf16(d_out + off, d_b2 + off, n, st);
            ck(cudaStreamSynchronize(st), "bf16rt sync");

            std::vector<uint16_t> b1(n), b2(n);
            std::vector<float> f_out(n);
            ck(cudaMemcpy(b1.data(), d_b1 + off, n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "bf16rt d2h b1");
            ck(cudaMemcpy(b2.data(), d_b2 + off, n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "bf16rt d2h b2");
            ck(cudaMemcpy(f_out.data(), d_out + off, n * sizeof(float), cudaMemcpyDeviceToHost), "bf16rt d2h out");

            for (size_t i = 0; i < n; ++i) {
                if (std::isnan(src[i])) {
                    if (!std::isnan(f_out[i]) || (b1[i] & 0x7F80u) != 0x7F80u || (b1[i] & 0x007Fu) == 0u) {
                        std::fprintf(stderr, "FAIL gdn_bf16_convert NaN n=%zu off=%zu i=%zu b1=0x%04x\n",
                                     n, off, i, (unsigned) b1[i]);
                        std::exit(1);
                    }
                    continue;
                }
                const uint16_t exp_b = gdn_f32_to_bf16_rtne(src[i]);
                const uint32_t exp_u = gdn_bf16_to_f32_bits(exp_b);
                uint32_t got_u = 0;
                std::memcpy(&got_u, &f_out[i], sizeof(got_u));
                if (b1[i] != exp_b || b2[i] != exp_b || got_u != exp_u) {
                    std::fprintf(stderr,
                                 "FAIL gdn_bf16_convert n=%zu off=%zu i=%zu in=%.8g exp_b=0x%04x got_b1=0x%04x "
                                 "got_b2=0x%04x exp_u=0x%08x got_u=0x%08x\n",
                                 n, off, i, src[i], (unsigned) exp_b, (unsigned) b1[i], (unsigned) b2[i], exp_u, got_u);
                    std::exit(1);
                }
            }
        }
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_b1); cudaFree(d_b2);
    }
    std::printf("PASS gdn_bf16_convert_roundtrip (vec4 + scalar tails + unaligned + RTNE ties + 1e-37/NaN/Inf)\n");
}

void test_gdn_bf16_host_pack_unpack(std::mt19937& rng) {
    auto ref_f32_to_bf16 = [](uint32_t u) -> uint16_t {
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
        u += 0x7FFFu + ((u >> 16u) & 1u);
        return static_cast<uint16_t>(u >> 16u);
    };
    const std::vector<uint32_t> special_u = {
        0x00000000u, 0x80000000u,   // +0, -0
        0x7F800000u, 0xFF800000u,   // +Inf, -Inf
        0x7FC00000u, 0xFFC00001u, 0x7F800001u, 0xFF800001u, 0xFFFFFFFFu,   // qNaN/sNaN -> 0x7FC0
        0x7F7FFFFFu, 0xFF7FFFFFu,   // +-max finite (rounds to +-Inf)
        0x00000001u, 0x80000001u, 0x007FFFFFu, 0x00800000u,                // subnormals & min normal
        0x3F808000u, 0x3F818000u, 0x3F808001u,                             // +RTNE ties & above-half
        0xBF808000u, 0xBF818000u, 0xBF808001u,                             // -RTNE ties & above-half
    };
    const size_t sizes[] = {0, 1, 2, 3, 4, 255, 256, 257, 511, 512, 513, 4096, 524288};
    for (const size_t n : sizes) {
        std::vector<uint32_t> src_u(n);
        for (size_t i = 0; i < n; ++i) src_u[i] = rng();
        for (size_t i = 0; i < std::min(n, special_u.size()); ++i) src_u[i] = special_u[i];

        std::vector<uint16_t> ref_b(n);
        std::vector<uint32_t> ref_u(n);
        for (size_t i = 0; i < n; ++i) {
            ref_b[i] = ref_f32_to_bf16(src_u[i]);
            ref_u[i] = static_cast<uint32_t>(ref_b[i]) << 16u;
        }

        const size_t pad = 16;
        for (const size_t off : {size_t(0), size_t(1), size_t(2)}) {
            if (off > 0 && n > 4096) continue;
            // 1. pack_gdn_s_f32_to_bf16 out-of-place
            std::vector<uint8_t> src_buf(n * 4 + pad * 2, 0xA5u);
            std::vector<uint8_t> dst_b(n * 2 + pad * 2, 0x5Au);
            if (n > 0) std::memcpy(src_buf.data() + off, src_u.data(), n * 4);
            pack_gdn_s_f32_to_bf16(src_buf.data() + off, dst_b.data() + off, n);
            for (size_t i = 0; i < off; ++i) {
                if (dst_b[i] != 0x5Au) { std::fprintf(stderr, "FAIL host pack_oop pre-canary\n"); std::exit(1); }
            }
            for (size_t i = off + n * 2; i < dst_b.size(); ++i) {
                if (dst_b[i] != 0x5Au) { std::fprintf(stderr, "FAIL host pack_oop post-canary\n"); std::exit(1); }
            }
            if (n > 0 && std::memcmp(dst_b.data() + off, ref_b.data(), n * 2) != 0) {
                std::fprintf(stderr, "FAIL host pack_gdn_s_f32_to_bf16 oop n=%zu off=%zu\n", n, off);
                std::exit(1);
            }

            // 2. pack_gdn_s_f32_to_bf16 in-place (dst == src)
            std::vector<uint8_t> inp_b = src_buf;
            pack_gdn_s_f32_to_bf16(inp_b.data() + off, inp_b.data() + off, n);
            if (n > 0 && std::memcmp(inp_b.data() + off, ref_b.data(), n * 2) != 0) {
                std::fprintf(stderr, "FAIL host pack_gdn_s_f32_to_bf16 inplace n=%zu off=%zu\n", n, off);
                std::exit(1);
            }

            // 3. unpack_gdn_s_bf16_to_f32 out-of-place
            std::vector<uint8_t> dst_u(n * 4 + pad * 2, 0x3Cu);
            unpack_gdn_s_bf16_to_f32(dst_b.data() + off, dst_u.data() + off, n);
            for (size_t i = 0; i < off; ++i) {
                if (dst_u[i] != 0x3Cu) { std::fprintf(stderr, "FAIL host unpack_oop pre-canary\n"); std::exit(1); }
            }
            for (size_t i = off + n * 4; i < dst_u.size(); ++i) {
                if (dst_u[i] != 0x3Cu) { std::fprintf(stderr, "FAIL host unpack_oop post-canary\n"); std::exit(1); }
            }
            if (n > 0 && std::memcmp(dst_u.data() + off, ref_u.data(), n * 4) != 0) {
                std::fprintf(stderr, "FAIL host unpack_gdn_s_bf16_to_f32 oop n=%zu off=%zu\n", n, off);
                std::exit(1);
            }

            // 4. unpack_gdn_s_bf16_to_f32_inplace backward-chunked
            std::vector<uint8_t> inp_u(n * 4 + pad * 2, 0xC3u);
            if (n > 0) std::memcpy(inp_u.data() + off, ref_b.data(), n * 2);
            unpack_gdn_s_bf16_to_f32_inplace(inp_u.data() + off, n);
            for (size_t i = 0; i < off; ++i) {
                if (inp_u[i] != 0xC3u) { std::fprintf(stderr, "FAIL host unpack_inp pre-canary\n"); std::exit(1); }
            }
            for (size_t i = off + n * 4; i < inp_u.size(); ++i) {
                if (inp_u[i] != 0xC3u) { std::fprintf(stderr, "FAIL host unpack_inp post-canary\n"); std::exit(1); }
            }
            if (n > 0 && std::memcmp(inp_u.data() + off, ref_u.data(), n * 4) != 0) {
                std::fprintf(stderr, "FAIL host unpack_gdn_s_bf16_to_f32_inplace n=%zu off=%zu\n", n, off);
                std::exit(1);
            }
        }
    }

    // 5. Verify 30-slot mock checkpoint pack/unpack (non-overlapping, 2-step in-place raw_src==dev_dst, and serial ref)
    //    Tests both PLE before slot 0 (ple_at=0) and PLE interleaved after slot 2 (ple_at=2).
    for (const int ple_at : {0, 2}) {
        const int n_gdn = 30;
        const size_t ple_n = 64, past_n = 96, s_n = 520, draft_n = 128, extra_b = 47;   // s_n=520 tests 2x256 + 8 tail
        struct SlotMeta { size_t past_dev, past_log, s_dev, s_log; };
        std::vector<SlotMeta> meta;
        size_t ple_dev = 0, ple_log = 0;
        size_t dev_cur = 0, log_cur = 0;
        for (int i = 0; i < n_gdn; ++i) {
            if (i == ple_at) {
                ple_dev = dev_cur; dev_cur += ple_n;
                ple_log = log_cur; log_cur += ple_n;
            }
            SlotMeta m{};
            m.past_dev = dev_cur; dev_cur += past_n;
            m.past_log = log_cur; log_cur += past_n;
            m.s_dev = dev_cur; dev_cur += s_n / 2u;
            m.s_log = log_cur; log_cur += s_n;
            meta.push_back(m);
        }
        const size_t rec_dev_n = dev_cur, rec_n = log_cur;
        const size_t state_dev_n = rec_dev_n + draft_n, state_n = rec_n + draft_n;
        const size_t raw_bytes = state_n * 4 + extra_b;
        const size_t dev_bytes = state_dev_n * 4;

        std::vector<uint8_t> raw_in(raw_bytes);
        for (size_t i = 0; i < raw_bytes; ++i) raw_in[i] = static_cast<uint8_t>(rng() & 0xFFu);

        // Reference serial pack
        std::vector<uint8_t> dev_ref(dev_bytes, 0xEEu);
        for (int i = 0; i < n_gdn; ++i) {
            if (i == ple_at) std::memmove(dev_ref.data() + ple_dev * 4, raw_in.data() + ple_log * 4, ple_n * 4);
            std::memmove(dev_ref.data() + meta[i].past_dev * 4, raw_in.data() + meta[i].past_log * 4, past_n * 4);
            pack_gdn_s_f32_to_bf16(raw_in.data() + meta[i].s_log * 4, dev_ref.data() + meta[i].s_dev * 4, s_n);
        }
        std::memmove(dev_ref.data() + rec_dev_n * 4, raw_in.data() + rec_n * 4, draft_n * 4);

        // Case A: Non-overlapping out-of-place pack
        std::vector<uint8_t> dev_oop(dev_bytes, 0xDDu);
        for (int i = 0; i < n_gdn; ++i) {
            std::memcpy(dev_oop.data() + meta[i].past_dev * 4, raw_in.data() + meta[i].past_log * 4, past_n * 4);
            pack_gdn_s_f32_to_bf16(raw_in.data() + meta[i].s_log * 4, dev_oop.data() + meta[i].s_dev * 4, s_n);
        }
        std::memcpy(dev_oop.data() + ple_dev * 4, raw_in.data() + ple_log * 4, ple_n * 4);
        std::memcpy(dev_oop.data() + rec_dev_n * 4, raw_in.data() + rec_n * 4, draft_n * 4);

        // Case B: 2-step exact in-place compaction (raw_src == dev_dst)
        std::vector<uint8_t> dev_inp = raw_in;
        for (int i = 0; i < n_gdn; ++i) {
            uint8_t* sp = dev_inp.data() + meta[i].s_log * 4;
            pack_gdn_s_f32_to_bf16(sp, sp, s_n);
        }
        for (int i = 0; i < n_gdn; ++i) {
            if (i == ple_at) std::memmove(dev_inp.data() + ple_dev * 4, dev_inp.data() + ple_log * 4, ple_n * 4);
            std::memmove(dev_inp.data() + meta[i].past_dev * 4, dev_inp.data() + meta[i].past_log * 4, past_n * 4);
            std::memmove(dev_inp.data() + meta[i].s_dev * 4, dev_inp.data() + meta[i].s_log * 4, s_n * 2);
        }
        std::memmove(dev_inp.data() + rec_dev_n * 4, dev_inp.data() + rec_n * 4, draft_n * 4);
        dev_inp.resize(dev_bytes);

        if (dev_oop != dev_ref || dev_inp != dev_ref) {
            std::fprintf(stderr, "FAIL host 30-slot pack parity (ple_at=%d): oop_eq=%d inp_eq=%d\n",
                         ple_at, (int) (dev_oop == dev_ref), (int) (dev_inp == dev_ref));
            std::exit(1);
        }

        // Mock GPU-staged save buffer (logical offsets, BF16 in lower half of each S.s, 0xCC poison in upper half)
        std::vector<uint8_t> stage(raw_bytes, 0xCCu);
        std::memcpy(stage.data() + ple_log * 4, dev_ref.data() + ple_dev * 4, ple_n * 4);
        for (int i = 0; i < n_gdn; ++i) {
            std::memcpy(stage.data() + meta[i].past_log * 4, dev_ref.data() + meta[i].past_dev * 4, past_n * 4);
            std::memcpy(stage.data() + meta[i].s_log * 4, dev_ref.data() + meta[i].s_dev * 4, s_n * 2);
        }
        std::memcpy(stage.data() + rec_n * 4, raw_in.data() + rec_n * 4, raw_bytes - rec_n * 4);

        // Reference in-place unpack
        std::vector<uint8_t> raw_ref = stage;
        for (int i = 0; i < n_gdn; ++i) {
            unpack_gdn_s_bf16_to_f32_inplace(raw_ref.data() + meta[i].s_log * 4, s_n);
        }
        // Single-pass out-of-place unpack_saved_state_to
        std::vector<uint8_t> raw_oop(raw_bytes, 0x77u);
        for (int i = 0; i < n_gdn; ++i) {
            std::memcpy(raw_oop.data() + meta[i].past_log * 4, stage.data() + meta[i].past_log * 4, past_n * 4);
            unpack_gdn_s_bf16_to_f32(stage.data() + meta[i].s_log * 4, raw_oop.data() + meta[i].s_log * 4, s_n);
        }
        std::memcpy(raw_oop.data() + ple_log * 4, stage.data() + ple_log * 4, ple_n * 4);
        std::memcpy(raw_oop.data() + rec_n * 4, stage.data() + rec_n * 4, raw_bytes - rec_n * 4);

        if (raw_oop != raw_ref) {
            std::fprintf(stderr, "FAIL host 30-slot unpack_saved_state_to parity (ple_at=%d)\n", ple_at);
            std::exit(1);
        }
    }
    std::printf("PASS gdn_bf16_host_pack_unpack (sizes 0..524288, unaligned +0/+1/+2, NaN/Inf/subnorm/RTNE, 30-slot oop+inplace)\n");
}

// Measures the maximum pre-rounding FP32 error implied by a stored BF16 state vs an FP32 reference state.
// If two kernels agree in FP32 to within eps (e.g. 1e-7 from 4*lane+k vs lane+k*32 warp reduction order),
// a value right at a BF16 half-ULP tie can flip by 1 BF16 ULP; its distance to the chosen BF16 bin's
// RTNE interval is still <= eps (< 1e-5), whereas any non-tie or >=2-ULP discrepancy fails immediately.
static float bf16_state_excess_err(const std::vector<uint16_t>& got_b, const std::vector<float>& ref_f32,
                                   size_t* out_flips = nullptr, int* out_max_ulp = nullptr) {
    float max_excess = 0.0f;
    size_t flips = 0;
    int max_ulp = 0;
    for (size_t i = 0; i < got_b.size(); ++i) {
        const uint16_t gb = got_b[i];
        const float r = ref_f32[i];
        const uint16_t rb = gdn_f32_to_bf16_rtne(r);
        if (gb == rb) continue;
        ++flips;
        // Ordered BF16 distance (sign-magnitude -> monotonic int)
        auto ord = [](uint16_t b) -> int {
            return (b & 0x8000u) ? -(int) (b & 0x7fffu) : (int) (b & 0x7fffu);
        };
        const int ulp_d = std::abs(ord(gb) - ord(rb));
        if (ulp_d > max_ulp) max_ulp = ulp_d;

        const uint32_t u = (uint32_t) gb << 16;
        float g = 0.0f;
        std::memcpy(&g, &u, sizeof(g));
        const uint32_t exp_bits = u & 0x7f800000u;
        float ulp = 0.0f;
        if (exp_bits == 0u) {
            ulp = std::ldexp(1.0f, -133);
        } else {
            float e_f = 0.0f;
            std::memcpy(&e_f, &exp_bits, sizeof(e_f));
            ulp = e_f * (1.0f / 128.0f);
        }
        const bool is_pow2 = ((u & 0x007f0000u) == 0u) && (exp_bits > 0x00800000u);
        const float half_hi = 0.5f * ulp;
        const float half_lo = is_pow2 ? (0.25f * ulp) : (0.5f * ulp);
        const float lo = (g >= 0.0f) ? (g - half_lo) : (g - half_hi);
        const float hi = (g >= 0.0f) ? (g + half_hi) : (g + half_lo);
        float excess = 0.0f;
        if (r < lo) excess = lo - r;
        else if (r > hi) excess = r - hi;
        if (excess > max_excess) max_excess = excess;
    }
    if (out_flips) *out_flips = flips;
    if (out_max_ulp) *out_max_ulp = max_ulp;
    return max_excess;
}

void test_gdn_bf16_seqs_and_snap(std::mt19937& rng, cudaStream_t st) {
    const int s_dim = 128, v_heads = 4, k_heads = 2;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_stride = conv_dim + d_inner;
    const size_t past_n = (size_t) conv_dim * 3;
    const size_t state_n = (size_t) v_heads * s_dim * s_dim;
    const size_t state_bf16_floats = state_n / 2u;
    const size_t canary_floats = 64u;
    const float eps = 1e-6f;

    auto conv_w = rand_vec((size_t) conv_dim * 4, rng, 0.35f);
    auto dt = rand_vec(v_heads, rng, 0.2f);
    auto a = rand_vec(v_heads, rng, 0.2f);
    for (float& x : a) x = -std::fabs(x) - 0.1f;
    auto onorm = rand_vec(s_dim, rng, 1.0f);

    float *dcw = nullptr, *ddt = nullptr, *da_p = nullptr, *don = nullptr;
    ck(cudaMalloc(&dcw, conv_w.size() * 4), "m");
    ck(cudaMalloc(&ddt, dt.size() * 4), "m");
    ck(cudaMalloc(&da_p, a.size() * 4), "m");
    ck(cudaMalloc(&don, onorm.size() * 4), "m");
    ck(cudaMemcpy(dcw, conv_w.data(), conv_w.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da_p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(don, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "c");

    // Sweep C in {1, 8, 32, 64} and m in {1, 2, 4} with & without snap rollback (chunking C=64 by Q4GdnSegs::kMax).
    struct Cfg { int C; int m; bool snap; };
    const Cfg cfgs[] = {
        {1, 1, false}, {1, 2, true}, {1, 4, true},
        {8, 1, false}, {8, 2, true}, {8, 4, true},
        {32, 2, true}, {64, 1, false}, {64, 2, true}, {64, 4, false},
    };
    double worst_rel_f32 = 0.0;
    float worst_abs_qref = 0.0f;
    for (const Cfg& cfg : cfgs) {
        const int C = cfg.C;
        const int m = cfg.m;
        const int total_rows = C * m;
        auto qg = rand_vec((size_t) total_rows * qg_stride, rng, 0.45f);
        auto ba = rand_vec((size_t) total_rows * 2 * v_heads, rng, 0.45f);
        auto past0 = rand_vec((size_t) C * past_n, rng, 0.3f);
        auto state0_f32 = rand_vec((size_t) C * state_n, rng, 0.4f);
        auto state0_b16 = pack_f32_to_bf16_host(state0_f32);
        auto state0_qref = unpack_bf16_to_f32_host(state0_b16);

        const size_t slot_bf16_f = state_bf16_floats + canary_floats;
        float *dqg = nullptr, *dba = nullptr, *dqkv = nullptr, *dalp = nullptr, *dbet = nullptr;
        float *dp_f32 = nullptr, *dp_qref = nullptr, *dp_bf16 = nullptr, *dp_1row = nullptr;
        float *ds_f32 = nullptr, *ds_qref = nullptr, *ds_bf16 = nullptr, *ds_1row = nullptr;
        float *dsnap_p = nullptr, *dsnap_s = nullptr;
        float *do_f32 = nullptr, *do_qref = nullptr, *do_bf16 = nullptr, *do_1row = nullptr;
        ck(cudaMalloc(&dqg, qg.size() * 4), "m");
        ck(cudaMalloc(&dba, ba.size() * 4), "m");
        ck(cudaMalloc(&dqkv, (size_t) total_rows * conv_dim * 4), "m");
        ck(cudaMalloc(&dalp, (size_t) total_rows * v_heads * 4), "m");
        ck(cudaMalloc(&dbet, (size_t) total_rows * v_heads * 4), "m");
        ck(cudaMalloc(&dp_f32, (size_t) C * past_n * 4), "m");
        ck(cudaMalloc(&dp_qref, (size_t) C * past_n * 4), "m");
        ck(cudaMalloc(&dp_bf16, (size_t) C * past_n * 4), "m");
        ck(cudaMalloc(&dp_1row, (size_t) C * past_n * 4), "m");
        ck(cudaMalloc(&ds_f32, (size_t) C * state_n * 4), "m");
        ck(cudaMalloc(&ds_qref, (size_t) C * state_n * 4), "m");
        ck(cudaMalloc(&ds_bf16, (size_t) C * slot_bf16_f * 4), "m");
        ck(cudaMalloc(&ds_1row, (size_t) C * slot_bf16_f * 4), "m");
        ck(cudaMalloc(&dsnap_p, (size_t) C * past_n * 4), "m");
        ck(cudaMalloc(&dsnap_s, (size_t) C * slot_bf16_f * 4), "m");
        ck(cudaMalloc(&do_f32, (size_t) total_rows * d_inner * 4), "m");
        ck(cudaMalloc(&do_qref, (size_t) total_rows * d_inner * 4), "m");
        ck(cudaMalloc(&do_bf16, (size_t) total_rows * d_inner * 4), "m");
        ck(cudaMalloc(&do_1row, (size_t) total_rows * d_inner * 4), "m");

        ck(cudaMemcpy(dqg, qg.data(), qg.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dba, ba.data(), ba.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dp_f32, past0.data(), past0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dp_qref, past0.data(), past0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dp_bf16, past0.data(), past0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dp_1row, past0.data(), past0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(ds_f32, state0_f32.data(), state0_f32.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(ds_qref, state0_qref.data(), state0_qref.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemset(ds_bf16, 0xA5, (size_t) C * slot_bf16_f * 4), "canary");
        ck(cudaMemset(ds_1row, 0xA5, (size_t) C * slot_bf16_f * 4), "canary");
        ck(cudaMemset(dsnap_s, 0xA5, (size_t) C * slot_bf16_f * 4), "canary");
        for (int s = 0; s < C; ++s) {
            ck(cudaMemcpy(ds_bf16 + (size_t) s * slot_bf16_f, state0_b16.data() + (size_t) s * state_n,
                          state_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(ds_1row + (size_t) s * slot_bf16_f, state0_b16.data() + (size_t) s * state_n,
                          state_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "c");
        }

        auto run_chunked = [&](float* dp, float* ds, size_t s_stride, float* d_out, bool bf16, bool use_snap,
                               int rows_per_seq) {
            for (int c0 = 0; c0 < C; c0 += Q4GdnSegs::kMax) {
                const int cn = std::min(Q4GdnSegs::kMax, C - c0);
                Q4GdnSegs segs{};
                segs.n_segs = cn;
                for (int k = 0; k < cn; ++k) {
                    const int s = c0 + k;
                    segs.first[k] = k * m;
                    segs.rows[k] = rows_per_seq;
                    segs.past[k] = dp + (size_t) s * past_n;
                    segs.state[k] = ds + (size_t) s * s_stride;
                    segs.snap_past[k] = use_snap ? (dsnap_p + (size_t) s * past_n) : nullptr;
                    segs.snap_state[k] = use_snap ? (dsnap_s + (size_t) s * s_stride) : nullptr;
                }
                const size_t row_off = (size_t) c0 * (size_t) m;
                q4_gdn_decode_fused_seqs(
                    dqg + row_off * qg_stride, dba + row_off * (size_t) (2 * v_heads), dcw, segs,
                    dqkv + row_off * conv_dim, dalp + row_off * v_heads, dbet + row_off * v_heads,
                    ddt, da_p, don, d_out + row_off * d_inner, nullptr,
                    s_dim, v_heads, k_heads, cn * m, eps, st, bf16);
            }
        };

        run_chunked(dp_f32, ds_f32, state_n, do_f32, false, false, m);
        run_chunked(dp_qref, ds_qref, state_n, do_qref, false, false, m);
        run_chunked(dp_bf16, ds_bf16, slot_bf16_f, do_bf16, true, cfg.snap, m);
        if (cfg.snap) {
            run_chunked(dp_1row, ds_1row, slot_bf16_f, do_1row, true, false, 1);
        }
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<float> o_f32((size_t) total_rows * d_inner), o_qref((size_t) total_rows * d_inner),
            o_bf16((size_t) total_rows * d_inner);
        ck(cudaMemcpy(o_f32.data(), do_f32, o_f32.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(o_qref.data(), do_qref, o_qref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(o_bf16.data(), do_bf16, o_bf16.size() * 4, cudaMemcpyDeviceToHost), "c");

        const double rl2 = rel_l2_diff(o_bf16, o_f32);
        const float md_out = max_diff(o_bf16, o_qref);
        worst_rel_f32 = std::max(worst_rel_f32, rl2);
        worst_abs_qref = std::max(worst_abs_qref, md_out);
        if (rl2 >= 5e-3 || md_out >= 1e-5f) {
            std::fprintf(stderr, "FAIL gdn_bf16_seqs (C=%d m=%d snap=%d): rel_L2=%.3e max_abs_qref=%.3e\n",
                         C, m, (int) cfg.snap, rl2, md_out);
            std::exit(1);
        }

        // Verify final BF16 state matches rounded FP32 reference AND canary bytes after S.s were never overwritten!
        std::vector<float> s_qref((size_t) C * state_n);
        std::vector<uint8_t> s_bf16_raw((size_t) C * slot_bf16_f * 4);
        ck(cudaMemcpy(s_qref.data(), ds_qref, s_qref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(s_bf16_raw.data(), ds_bf16, s_bf16_raw.size(), cudaMemcpyDeviceToHost), "c");
        for (int s = 0; s < C; ++s) {
            const uint8_t* slot_ptr = s_bf16_raw.data() + (size_t) s * slot_bf16_f * 4;
            for (size_t b = state_bf16_floats * 4; b < slot_bf16_f * 4; ++b) {
                if (slot_ptr[b] != 0xA5u) {
                    std::fprintf(stderr, "FAIL gdn_bf16_seqs canary overwritten (C=%d m=%d seq=%d byte=%zu)\n",
                                 C, m, s, b);
                    std::exit(1);
                }
            }
            std::vector<uint16_t> got_b(state_n);
            std::memcpy(got_b.data(), slot_ptr, state_n * sizeof(uint16_t));
            std::vector<float> ref_slice(s_qref.begin() + (size_t) s * state_n,
                                         s_qref.begin() + (size_t) (s + 1) * state_n);
            size_t flips = 0;
            int max_ulp = 0;
            const float excess = bf16_state_excess_err(got_b, ref_slice, &flips, &max_ulp);
            worst_abs_qref = std::max(worst_abs_qref, excess);
            if (excess >= 1e-5f || flips * 200u > state_n) {
                std::fprintf(stderr,
                             "FAIL gdn_bf16_seqs state mismatch (C=%d m=%d seq=%d): excess=%.3e max_ulp=%d flips=%zu/%zu\n",
                             C, m, s, excess, max_ulp, flips, state_n);
                std::exit(1);
            }
        }

        // Verify snapshot written at lt==0 matches 1-row BF16 run bit-for-bit, canary intact, and rollback replay exact!
        if (cfg.snap) {
            std::vector<uint8_t> sn_raw((size_t) C * slot_bf16_f * 4), s1_raw((size_t) C * slot_bf16_f * 4);
            std::vector<float> p_sn((size_t) C * past_n), p_1r((size_t) C * past_n);
            ck(cudaMemcpy(sn_raw.data(), dsnap_s, sn_raw.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(s1_raw.data(), ds_1row, s1_raw.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(p_sn.data(), dsnap_p, p_sn.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(p_1r.data(), dp_1row, p_1r.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (sn_raw != s1_raw || p_sn != p_1r) {
                std::fprintf(stderr, "FAIL gdn_bf16_seqs snap != 1-row BF16 state (C=%d m=%d)\n", C, m);
                std::exit(1);
            }
            // Simulate rollback: restore ds_bf16/dp_bf16 from dsnap_s/dsnap_p and run row 1..m-1 on both!
            ck(cudaMemcpyAsync(ds_bf16, dsnap_s, (size_t) C * slot_bf16_f * 4, cudaMemcpyDeviceToDevice, st), "rb");
            ck(cudaMemcpyAsync(dp_bf16, dsnap_p, (size_t) C * past_n * 4, cudaMemcpyDeviceToDevice, st), "rb");
            for (int c0 = 0; c0 < C; c0 += Q4GdnSegs::kMax) {
                const int cn = std::min(Q4GdnSegs::kMax, C - c0);
                Q4GdnSegs segs_rb{}, segs_ref{};
                segs_rb.n_segs = segs_ref.n_segs = cn;
                for (int k = 0; k < cn; ++k) {
                    const int s = c0 + k;
                    segs_rb.first[k] = segs_ref.first[k] = k * m + 1;
                    segs_rb.rows[k] = segs_ref.rows[k] = m - 1;
                    segs_rb.past[k] = dp_bf16 + (size_t) s * past_n;
                    segs_rb.state[k] = ds_bf16 + (size_t) s * slot_bf16_f;
                    segs_ref.past[k] = dp_1row + (size_t) s * past_n;
                    segs_ref.state[k] = ds_1row + (size_t) s * slot_bf16_f;
                }
                const size_t row_off = (size_t) c0 * (size_t) m;
                q4_gdn_decode_fused_seqs(
                    dqg + row_off * qg_stride, dba + row_off * (size_t) (2 * v_heads), dcw, segs_rb,
                    dqkv + row_off * conv_dim, dalp + row_off * v_heads, dbet + row_off * v_heads,
                    ddt, da_p, don, do_bf16 + row_off * d_inner, nullptr,
                    s_dim, v_heads, k_heads, cn * m, eps, st, true);
                q4_gdn_decode_fused_seqs(
                    dqg + row_off * qg_stride, dba + row_off * (size_t) (2 * v_heads), dcw, segs_ref,
                    dqkv + row_off * conv_dim, dalp + row_off * v_heads, dbet + row_off * v_heads,
                    ddt, da_p, don, do_1row + row_off * d_inner, nullptr,
                    s_dim, v_heads, k_heads, cn * m, eps, st, true);
            }
            ck(cudaStreamSynchronize(st), "rb sync");
            std::vector<uint8_t> rb_s((size_t) C * slot_bf16_f * 4), r1_s((size_t) C * slot_bf16_f * 4);
            ck(cudaMemcpy(rb_s.data(), ds_bf16, rb_s.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(r1_s.data(), ds_1row, r1_s.size(), cudaMemcpyDeviceToHost), "c");
            if (rb_s != r1_s) {
                std::fprintf(stderr, "FAIL gdn_bf16_seqs rollback replay mismatch (C=%d m=%d)\n", C, m);
                std::exit(1);
            }
        }

        cudaFree(dqg); cudaFree(dba); cudaFree(dqkv); cudaFree(dalp); cudaFree(dbet);
        cudaFree(dp_f32); cudaFree(dp_qref); cudaFree(dp_bf16); cudaFree(dp_1row);
        cudaFree(ds_f32); cudaFree(ds_qref); cudaFree(ds_bf16); cudaFree(ds_1row);
        cudaFree(dsnap_p); cudaFree(dsnap_s);
        cudaFree(do_f32); cudaFree(do_qref); cudaFree(do_bf16); cudaFree(do_1row);
    }
    cudaFree(dcw); cudaFree(ddt); cudaFree(da_p); cudaFree(don);
    std::printf("PASS gdn_bf16_seqs_and_snap (C=1..64, m=1..4, snap+rollback+canary: rel_L2=%.2e, vs_qref=%.2e)\n",
                worst_rel_f32, worst_abs_qref);
}

void test_gdn_bf16_ro_and_commit_segs(std::mt19937& rng, cudaStream_t st) {
    const int n_layers = 3, C = 6;
    const int seq_rows[C] = {1, 2, 4, 2, 3, 4};
    const int seq_keep[C] = {0, 1, 2, 0, 3, 2};
    int total_rows = 0;
    int seq_first[C] = {};
    for (int s = 0; s < C; ++s) {
        seq_first[s] = total_rows;
        total_rows += seq_rows[s];
    }
    const int s_dim = 128, v_heads = 4, k_heads = 2;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_stride = conv_dim + d_inner;
    const size_t past_n = (size_t) conv_dim * 3;
    const size_t state_n = (size_t) v_heads * s_dim * s_dim;
    const size_t state_bf16_f = state_n / 2u;
    const size_t canary_f = 32u;
    const size_t per_layer_bf16_f = past_n + state_bf16_f + canary_f;
    const size_t per_seq_bf16_f = (size_t) n_layers * per_layer_bf16_f;
    const size_t per_layer_f32_f = past_n + state_n;
    const size_t per_seq_f32_f = (size_t) n_layers * per_layer_f32_f;
    const float eps = 1e-6f;

    float *d_states_ro_b16 = nullptr, *d_states_ref_b16 = nullptr, *d_states_ro_f32 = nullptr;
    ck(cudaMalloc(&d_states_ro_b16, (size_t) C * per_seq_bf16_f * 4), "m");
    ck(cudaMalloc(&d_states_ref_b16, (size_t) C * per_seq_bf16_f * 4), "m");
    ck(cudaMalloc(&d_states_ro_f32, (size_t) C * per_seq_f32_f * 4), "m");
    ck(cudaMemset(d_states_ro_b16, 0xA5, (size_t) C * per_seq_bf16_f * 4), "z");
    ck(cudaMemset(d_states_ref_b16, 0xA5, (size_t) C * per_seq_bf16_f * 4), "z");

    std::vector<std::vector<float>> qg_l(n_layers), ba_l(n_layers), cw_l(n_layers), dt_l(n_layers), a_l(n_layers),
        on_l(n_layers);
    std::vector<float*> d_qg(n_layers), d_ba(n_layers), d_cw(n_layers), d_dt(n_layers), d_a(n_layers), d_on(n_layers);
    std::vector<float*> d_ro_raw(n_layers), d_ro_qkv(n_layers), d_ro_alp(n_layers), d_ro_bet(n_layers);
    std::vector<float*> d_ro_raw_f32(n_layers), d_ro_qkv_f32(n_layers), d_ro_alp_f32(n_layers), d_ro_bet_f32(n_layers);
    std::vector<Q4BatchGdnRoLayer> h_layers_b16(n_layers), h_layers_f32(n_layers);

    for (int l = 0; l < n_layers; ++l) {
        qg_l[l] = rand_vec((size_t) total_rows * qg_stride, rng, 0.45f);
        ba_l[l] = rand_vec((size_t) total_rows * 2 * v_heads, rng, 0.45f);
        cw_l[l] = rand_vec((size_t) conv_dim * 4, rng, 0.35f);
        dt_l[l] = rand_vec(v_heads, rng, 0.2f);
        a_l[l] = rand_vec(v_heads, rng, 0.2f);
        for (float& x : a_l[l]) x = -std::fabs(x) - 0.1f;
        on_l[l] = rand_vec(s_dim, rng, 1.0f);

        ck(cudaMalloc(&d_qg[l], qg_l[l].size() * 4), "m");
        ck(cudaMalloc(&d_ba[l], ba_l[l].size() * 4), "m");
        ck(cudaMalloc(&d_cw[l], cw_l[l].size() * 4), "m");
        ck(cudaMalloc(&d_dt[l], dt_l[l].size() * 4), "m");
        ck(cudaMalloc(&d_a[l], a_l[l].size() * 4), "m");
        ck(cudaMalloc(&d_on[l], on_l[l].size() * 4), "m");
        ck(cudaMemcpy(d_qg[l], qg_l[l].data(), qg_l[l].size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ba[l], ba_l[l].data(), ba_l[l].size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_cw[l], cw_l[l].data(), cw_l[l].size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_dt[l], dt_l[l].data(), dt_l[l].size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_a[l], a_l[l].data(), a_l[l].size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_on[l], on_l[l].data(), on_l[l].size() * 4, cudaMemcpyHostToDevice), "c");

        ck(cudaMalloc(&d_ro_raw[l], (size_t) total_rows * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_qkv[l], (size_t) total_rows * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_alp[l], (size_t) total_rows * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_bet[l], (size_t) total_rows * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_raw_f32[l], (size_t) total_rows * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_qkv_f32[l], (size_t) total_rows * conv_dim * 4), "m");
        ck(cudaMalloc(&d_ro_alp_f32[l], (size_t) total_rows * v_heads * 4), "m");
        ck(cudaMalloc(&d_ro_bet_f32[l], (size_t) total_rows * v_heads * 4), "m");

        h_layers_b16[l] = Q4BatchGdnRoLayer{
            (size_t) l * per_layer_bf16_f,
            (size_t) l * per_layer_bf16_f + past_n,
            d_ro_raw[l], d_ro_qkv[l], d_ro_alp[l], d_ro_bet[l]
        };
        h_layers_f32[l] = Q4BatchGdnRoLayer{
            (size_t) l * per_layer_f32_f,
            (size_t) l * per_layer_f32_f + past_n,
            d_ro_raw_f32[l], d_ro_qkv_f32[l], d_ro_alp_f32[l], d_ro_bet_f32[l]
        };

        for (int s = 0; s < C; ++s) {
            auto p0 = rand_vec(past_n, rng, 0.3f);
            auto s0_f = rand_vec(state_n, rng, 0.35f);
            auto s0_b = pack_f32_to_bf16_host(s0_f);
            auto s0_q = unpack_bf16_to_f32_host(s0_b);
            float* b_base = d_states_ro_b16 + (size_t) s * per_seq_bf16_f + (size_t) l * per_layer_bf16_f;
            float* r_base = d_states_ref_b16 + (size_t) s * per_seq_bf16_f + (size_t) l * per_layer_bf16_f;
            float* f_base = d_states_ro_f32 + (size_t) s * per_seq_f32_f + (size_t) l * per_layer_f32_f;
            ck(cudaMemcpy(b_base, p0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(r_base, p0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(f_base, p0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(b_base + past_n, s0_b.data(), state_n * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(r_base + past_n, s0_b.data(), state_n * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(f_base + past_n, s0_q.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
        }
    }

    std::vector<uint8_t> init_b16_snapshot((size_t) C * per_seq_bf16_f * 4);
    ck(cudaMemcpy(init_b16_snapshot.data(), d_states_ro_b16, init_b16_snapshot.size(), cudaMemcpyDeviceToHost), "c");

    float *d_out_ro = nullptr, *d_out_ref = nullptr, *d_out_f32 = nullptr;
    float *dqkv_tmp = nullptr, *dalp_tmp = nullptr, *dbet_tmp = nullptr;
    ck(cudaMalloc(&d_out_ro, (size_t) total_rows * d_inner * 4), "m");
    ck(cudaMalloc(&d_out_ref, (size_t) total_rows * d_inner * 4), "m");
    ck(cudaMalloc(&d_out_f32, (size_t) total_rows * d_inner * 4), "m");
    ck(cudaMalloc(&dqkv_tmp, (size_t) total_rows * conv_dim * 4), "m");
    ck(cudaMalloc(&dalp_tmp, (size_t) total_rows * v_heads * 4), "m");
    ck(cudaMalloc(&dbet_tmp, (size_t) total_rows * v_heads * 4), "m");

    // 1. Run RO verify on all layers (both state_bf16=true and state_bf16=false) and verify S.s/S.past untouched!
    for (int l = 0; l < n_layers; ++l) {
        Q4GdnSegs segs_b16{}, segs_f32{};
        segs_b16.n_segs = segs_f32.n_segs = C;
        for (int s = 0; s < C; ++s) {
            segs_b16.first[s] = segs_f32.first[s] = seq_first[s];
            segs_b16.rows[s] = segs_f32.rows[s] = seq_rows[s];
            segs_b16.past[s] = d_states_ro_b16 + (size_t) s * per_seq_bf16_f + h_layers_b16[l].past_off;
            segs_b16.state[s] = d_states_ro_b16 + (size_t) s * per_seq_bf16_f + h_layers_b16[l].state_off;
            segs_f32.past[s] = d_states_ro_f32 + (size_t) s * per_seq_f32_f + h_layers_f32[l].past_off;
            segs_f32.state[s] = d_states_ro_f32 + (size_t) s * per_seq_f32_f + h_layers_f32[l].state_off;
        }
        q4_gdn_decode_fused_seqs_ro(d_qg[l], d_ba[l], d_cw[l], segs_b16,
                                    d_ro_raw[l], d_ro_qkv[l], d_ro_alp[l], d_ro_bet[l],
                                    d_dt[l], d_a[l], d_on[l], d_out_ro, nullptr,
                                    s_dim, v_heads, k_heads, total_rows, eps, st, /*state_bf16=*/true);
        q4_gdn_decode_fused_seqs_ro(d_qg[l], d_ba[l], d_cw[l], segs_f32,
                                    d_ro_raw_f32[l], d_ro_qkv_f32[l], d_ro_alp_f32[l], d_ro_bet_f32[l],
                                    d_dt[l], d_a[l], d_on[l], d_out_f32, nullptr,
                                    s_dim, v_heads, k_heads, total_rows, eps, st, /*state_bf16=*/false);
        ck(cudaStreamSynchronize(st), "ro sync");
        std::vector<float> o_ro((size_t) total_rows * d_inner), o_f32((size_t) total_rows * d_inner);
        ck(cudaMemcpy(o_ro.data(), d_out_ro, o_ro.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(o_f32.data(), d_out_f32, o_f32.size() * 4, cudaMemcpyDeviceToHost), "c");
        if (max_diff(o_ro, o_f32) >= 1e-5f) {
            std::fprintf(stderr, "FAIL gdn_bf16_ro output mismatch layer=%d: %.3e\n", l, max_diff(o_ro, o_f32));
            std::exit(1);
        }
    }
    std::vector<uint8_t> after_ro_b16((size_t) C * per_seq_bf16_f * 4);
    ck(cudaMemcpy(after_ro_b16.data(), d_states_ro_b16, after_ro_b16.size(), cudaMemcpyDeviceToHost), "c");
    if (after_ro_b16 != init_b16_snapshot) {
        std::fprintf(stderr, "FAIL gdn_bf16_ro mutated live S.s or S.past!\n");
        std::exit(1);
    }

    // 2. Commit all layers with keep={0,1,2,0,3,2} and compare against sequential q4_gdn_decode_fused_seqs(keep[s])!
    Q4BatchGdnRoLayer *d_layers_b16 = nullptr, *d_layers_f32 = nullptr;
    ck(cudaMalloc(&d_layers_b16, (size_t) n_layers * sizeof(Q4BatchGdnRoLayer)), "m");
    ck(cudaMalloc(&d_layers_f32, (size_t) n_layers * sizeof(Q4BatchGdnRoLayer)), "m");
    ck(cudaMemcpy(d_layers_b16, h_layers_b16.data(), (size_t) n_layers * sizeof(Q4BatchGdnRoLayer),
                  cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_layers_f32, h_layers_f32.data(), (size_t) n_layers * sizeof(Q4BatchGdnRoLayer),
                  cudaMemcpyHostToDevice), "c");

    Q4BatchCommitSegs csegs_b16{}, csegs_f32{};
    csegs_b16.n_segs = csegs_f32.n_segs = C;
    for (int s = 0; s < C; ++s) {
        csegs_b16.first[s] = csegs_f32.first[s] = seq_first[s];
        csegs_b16.keep[s] = csegs_f32.keep[s] = seq_keep[s];
        csegs_b16.state_base[s] = d_states_ro_b16 + (size_t) s * per_seq_bf16_f;
        csegs_f32.state_base[s] = d_states_ro_f32 + (size_t) s * per_seq_f32_f;
    }
    q4_gdn_commit_segs_all_layers(d_layers_b16, n_layers, csegs_b16, s_dim, v_heads, k_heads, st, /*state_bf16=*/true);
    q4_gdn_commit_segs_all_layers(d_layers_f32, n_layers, csegs_f32, s_dim, v_heads, k_heads, st, /*state_bf16=*/false);

    // Reference: sequential q4_gdn_decode_fused_seqs on keep[s] rows (state_bf16=true)
    for (int l = 0; l < n_layers; ++l) {
        Q4GdnSegs ksegs{};
        for (int s = 0; s < C; ++s) {
            if (seq_keep[s] <= 0) continue;
            const int k = ksegs.n_segs++;
            ksegs.first[k] = seq_first[s];
            ksegs.rows[k] = seq_keep[s];
            ksegs.past[k] = d_states_ref_b16 + (size_t) s * per_seq_bf16_f + h_layers_b16[l].past_off;
            ksegs.state[k] = d_states_ref_b16 + (size_t) s * per_seq_bf16_f + h_layers_b16[l].state_off;
        }
        q4_gdn_decode_fused_seqs(d_qg[l], d_ba[l], d_cw[l], ksegs, dqkv_tmp, dalp_tmp, dbet_tmp,
                                 d_dt[l], d_a[l], d_on[l], d_out_ref, nullptr,
                                 s_dim, v_heads, k_heads, total_rows, eps, st, /*state_bf16=*/true);
    }
    ck(cudaStreamSynchronize(st), "commit sync");

    std::vector<uint8_t> got_b16((size_t) C * per_seq_bf16_f * 4), ref_b16((size_t) C * per_seq_bf16_f * 4);
    std::vector<float> got_f32((size_t) C * per_seq_f32_f);
    ck(cudaMemcpy(got_b16.data(), d_states_ro_b16, got_b16.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(ref_b16.data(), d_states_ref_b16, ref_b16.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_f32.data(), d_states_ro_f32, got_f32.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (got_b16 != ref_b16) {
        std::fprintf(stderr, "FAIL gdn_bf16_commit_segs != sequential q4_gdn_decode_fused_seqs (state_bf16=true)\n");
        std::exit(1);
    }
    // Verify BF16 commit matches FP32 commit rounded to BF16 (< 1e-5) and canaries intact!
    float worst_commit_err = 0.0f;
    for (int s = 0; s < C; ++s) {
        for (int l = 0; l < n_layers; ++l) {
            const size_t b_off = ((size_t) s * per_seq_bf16_f + h_layers_b16[l].state_off) * 4;
            for (size_t b = state_bf16_f * 4; b < (state_bf16_f + canary_f) * 4; ++b) {
                if (got_b16[b_off + b] != 0xA5u) {
                    std::fprintf(stderr, "FAIL gdn_bf16_commit_segs canary overwritten s=%d l=%d\n", s, l);
                    std::exit(1);
                }
            }
            std::vector<uint16_t> b16(state_n);
            std::memcpy(b16.data(), got_b16.data() + b_off, state_n * 2);
            const size_t f_off = (size_t) s * per_seq_f32_f + h_layers_f32[l].state_off;
            std::vector<float> rf(got_f32.begin() + f_off, got_f32.begin() + f_off + state_n);
            size_t flips = 0;
            int max_ulp = 0;
            const float excess = bf16_state_excess_err(b16, rf, &flips, &max_ulp);
            worst_commit_err = std::max(worst_commit_err, excess);
            if (flips * 200u > state_n) {
                std::fprintf(stderr, "FAIL gdn_bf16_commit_segs flips s=%d l=%d ulp=%d flips=%zu\n",
                             s, l, max_ulp, flips);
                std::exit(1);
            }
        }
    }
    if (worst_commit_err >= 1e-5f) {
        std::fprintf(stderr, "FAIL gdn_bf16_commit_segs vs FP32 commit: %.3e\n", worst_commit_err);
        std::exit(1);
    }

    for (int l = 0; l < n_layers; ++l) {
        cudaFree(d_qg[l]); cudaFree(d_ba[l]); cudaFree(d_cw[l]); cudaFree(d_dt[l]); cudaFree(d_a[l]); cudaFree(d_on[l]);
        cudaFree(d_ro_raw[l]); cudaFree(d_ro_qkv[l]); cudaFree(d_ro_alp[l]); cudaFree(d_ro_bet[l]);
        cudaFree(d_ro_raw_f32[l]); cudaFree(d_ro_qkv_f32[l]); cudaFree(d_ro_alp_f32[l]); cudaFree(d_ro_bet_f32[l]);
    }
    cudaFree(d_states_ro_b16); cudaFree(d_states_ref_b16); cudaFree(d_states_ro_f32);
    cudaFree(d_layers_b16); cudaFree(d_layers_f32);
    cudaFree(d_out_ro); cudaFree(d_out_ref); cudaFree(d_out_f32);
    cudaFree(dqkv_tmp); cudaFree(dalp_tmp); cudaFree(dbet_tmp);
    std::printf("PASS gdn_bf16_ro_and_commit_segs (3L x C=6, keep={0,1,2,0,3,2}, 0-ULP RO+commit, vs_f32=%.2e)\n",
                worst_commit_err);
}

void test_gdn_bf16_solo_fallback_and_graph(std::mt19937& rng, cudaStream_t st) {
    const int s_dim = 128, v_heads = 4, k_heads = 2, rows = 4;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_stride = conv_dim + d_inner;
    const size_t past_n = (size_t) conv_dim * 3;
    const size_t state_n = (size_t) v_heads * s_dim * s_dim;
    const size_t state_b16_f = state_n / 2u;
    const size_t rec_b16_stride = past_n + state_b16_f;
    const unsigned snaps = (1u << 0) | (1u << 2);
    const float eps = 1e-6f;

    auto qg0 = rand_vec((size_t) rows * qg_stride, rng, 0.45f);
    auto ba0 = rand_vec((size_t) rows * 2 * v_heads, rng, 0.45f);
    auto conv_w = rand_vec((size_t) conv_dim * 4, rng, 0.35f);
    auto past0 = rand_vec(past_n, rng, 0.3f);
    auto state0_f32 = rand_vec(state_n, rng, 0.35f);
    auto state0_b16 = pack_f32_to_bf16_host(state0_f32);
    auto state0_qref = unpack_bf16_to_f32_host(state0_b16);
    auto dt = rand_vec(v_heads, rng, 0.2f);
    auto a = rand_vec(v_heads, rng, 0.2f);
    for (float& x : a) x = -std::fabs(x) - 0.1f;
    auto onorm = rand_vec(s_dim, rng, 1.0f);

    const size_t q8_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(d_inner);
    float *dqg = nullptr, *dba = nullptr, *dcw = nullptr, *ddt = nullptr, *da_p = nullptr, *don = nullptr;
    float *dproj = nullptr, *dz = nullptr, *dqkv = nullptr, *dalp = nullptr, *dbet = nullptr;
    float *dp_f32 = nullptr, *ds_f32 = nullptr, *do_f32 = nullptr;
    float *dp_b16 = nullptr, *ds_b16 = nullptr, *do_b16 = nullptr, *dsnap_b16 = nullptr;
    float *dp_fb = nullptr, *ds_fb = nullptr, *do_fb = nullptr, *dsnap_fb = nullptr;
    float *dp_ro = nullptr, *ds_ro = nullptr, *do_ro = nullptr, *dr_raw = nullptr, *dr_qkv = nullptr,
          *dr_alp = nullptr, *dr_bet = nullptr;
    float *dp_gr = nullptr, *ds_gr = nullptr, *do_gr = nullptr;
    uint8_t *dq8_b16 = nullptr, *dq8_gr = nullptr;
    Q4GdnRoLayer* d_ro_layer = nullptr;
    PolyTreeSpec* d_tree = nullptr;

    ck(cudaMalloc(&dqg, qg0.size() * 4), "m"); ck(cudaMalloc(&dba, ba0.size() * 4), "m");
    ck(cudaMalloc(&dcw, conv_w.size() * 4), "m"); ck(cudaMalloc(&ddt, dt.size() * 4), "m");
    ck(cudaMalloc(&da_p, a.size() * 4), "m"); ck(cudaMalloc(&don, onorm.size() * 4), "m");
    ck(cudaMalloc(&dproj, (size_t) rows * conv_dim * 4), "m"); ck(cudaMalloc(&dz, (size_t) rows * d_inner * 4), "m");
    ck(cudaMalloc(&dqkv, (size_t) rows * conv_dim * 4), "m");
    ck(cudaMalloc(&dalp, (size_t) rows * v_heads * 4), "m"); ck(cudaMalloc(&dbet, (size_t) rows * v_heads * 4), "m");
    ck(cudaMalloc(&dp_f32, past_n * 4), "m"); ck(cudaMalloc(&ds_f32, state_n * 4), "m");
    ck(cudaMalloc(&do_f32, (size_t) rows * d_inner * 4), "m");
    ck(cudaMalloc(&dp_b16, past_n * 4), "m"); ck(cudaMalloc(&ds_b16, (state_b16_f + 32) * 4), "m");
    ck(cudaMalloc(&do_b16, (size_t) rows * d_inner * 4), "m"); ck(cudaMalloc(&dsnap_b16, (2 * rec_b16_stride + 32) * 4), "m");
    ck(cudaMalloc(&dp_fb, past_n * 4), "m"); ck(cudaMalloc(&ds_fb, (state_b16_f + 32) * 4), "m");
    ck(cudaMalloc(&do_fb, (size_t) rows * d_inner * 4), "m"); ck(cudaMalloc(&dsnap_fb, (2 * rec_b16_stride + 32) * 4), "m");
    ck(cudaMalloc(&dp_ro, past_n * 4), "m"); ck(cudaMalloc(&ds_ro, (state_b16_f + 32) * 4), "m");
    ck(cudaMalloc(&do_ro, (size_t) rows * d_inner * 4), "m");
    ck(cudaMalloc(&dr_raw, (size_t) rows * conv_dim * 4), "m"); ck(cudaMalloc(&dr_qkv, (size_t) rows * conv_dim * 4), "m");
    ck(cudaMalloc(&dr_alp, (size_t) rows * v_heads * 4), "m"); ck(cudaMalloc(&dr_bet, (size_t) rows * v_heads * 4), "m");
    ck(cudaMalloc(&dp_gr, past_n * 4), "m"); ck(cudaMalloc(&ds_gr, (state_b16_f + 32) * 4), "m");
    ck(cudaMalloc(&do_gr, (size_t) rows * d_inner * 4), "m");
    ck(cudaMalloc(&dq8_b16, q8_bytes), "m"); ck(cudaMalloc(&dq8_gr, q8_bytes), "m");
    ck(cudaMalloc(&d_ro_layer, sizeof(Q4GdnRoLayer)), "m");
    ck(cudaMalloc(&d_tree, sizeof(PolyTreeSpec)), "m");

    ck(cudaMemcpy(dqg, qg0.data(), qg0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dba, ba0.data(), ba0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dcw, conv_w.data(), conv_w.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da_p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(don, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "c");

    auto reset_b16 = [&](float* dp, float* ds) {
        ck(cudaMemcpy(dp, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemset(ds, 0xA5, (state_b16_f + 32) * 4), "c");
        ck(cudaMemcpy(ds, state0_b16.data(), state_n * 2, cudaMemcpyHostToDevice), "c");
    };
    ck(cudaMemcpy(dp_f32, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ds_f32, state0_qref.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
    reset_b16(dp_b16, ds_b16);
    reset_b16(dp_fb, ds_fb);
    reset_b16(dp_ro, ds_ro);
    reset_b16(dp_gr, ds_gr);
    ck(cudaMemset(dsnap_b16, 0xA5, (2 * rec_b16_stride + 32) * 4), "c");
    ck(cudaMemset(dsnap_fb, 0xA5, (2 * rec_b16_stride + 32) * 4), "c");

    // 1. FP32 reference on BF16-rounded initial state
    q4_gdn_decode_fused(dqg, dba, dcw, dp_f32, dqkv, dalp, dbet, ddt, da_p, ds_f32, don,
                        do_f32, nullptr, s_dim, v_heads, k_heads, rows, eps, st,
                        nullptr, nullptr, 0, 0, 0, nullptr, /*state_bf16=*/false);

    // 2. Solo q4_gdn_decode_fused (state_bf16=true) with snaps + Q8_1
    q4_gdn_decode_fused(dqg, dba, dcw, dp_b16, dqkv, dalp, dbet, ddt, da_p, ds_b16, don,
                        do_b16, dq8_b16, s_dim, v_heads, k_heads, rows, eps, st,
                        dsnap_b16, dsnap_b16 + past_n, rec_b16_stride, snaps, 0, nullptr, /*state_bf16=*/true);

    // 3. Fallback cuda_gdn_step_sigmoid_bf16 with snaps
    q4_split_2d(dqg, dproj, dz, conv_dim, d_inner, rows, st);
    q4_split_2d(dba, dbet, dalp, v_heads, v_heads, rows, st);
    conv4_silu(dproj, dp_fb, dcw, dqkv, conv_dim, rows, st, dsnap_fb, rec_b16_stride, snaps);
    cuda_gdn_step_sigmoid_bf16(dqkv, dalp, dbet, ddt, da_p, ds_fb, dz, don, do_fb,
                               s_dim, v_heads, k_heads, rows, eps, st,
                               dsnap_fb + past_n, rec_b16_stride, snaps);

    // 4. Solo RO + commit (linear + tree)
    q4_gdn_decode_fused_ro(dqg, dba, dcw, dp_ro, dr_raw, dr_qkv, dr_alp, dr_bet,
                           ddt, da_p, ds_ro, don, do_ro, nullptr, s_dim, v_heads, k_heads, rows, eps, st, true);
    ck(cudaStreamSynchronize(st), "solo sync");

    std::vector<float> o_f32((size_t) rows * d_inner), o_b16((size_t) rows * d_inner),
        o_fb((size_t) rows * d_inner), o_ro((size_t) rows * d_inner);
    ck(cudaMemcpy(o_f32.data(), do_f32, o_f32.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_b16.data(), do_b16, o_b16.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_fb.data(), do_fb, o_fb.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_ro.data(), do_ro, o_ro.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (max_diff(o_b16, o_f32) >= 1e-5f || max_diff(o_fb, o_b16) >= 1e-5f || o_ro != o_b16) {
        std::fprintf(stderr, "FAIL solo gdn_bf16: vs_f32=%.3e fb=%.3e ro_eq=%d\n",
                     max_diff(o_b16, o_f32), max_diff(o_fb, o_b16), (int) (o_ro == o_b16));
        std::exit(1);
    }
    // Verify RO did not modify ds_ro, then commit all 4 rows and compare against ds_b16!
    std::vector<uint16_t> s_ro_pre(state_n), s_b16_got(state_n), s_fb_got(state_n), s_ro_post(state_n);
    ck(cudaMemcpy(s_ro_pre.data(), ds_ro, state_n * 2, cudaMemcpyDeviceToHost), "c");
    if (s_ro_pre != state0_b16) {
        std::fprintf(stderr, "FAIL solo gdn_bf16_ro modified state\n");
        std::exit(1);
    }
    const Q4GdnRoLayer h_rl{dp_ro, ds_ro, dr_raw, dr_qkv, dr_alp, dr_bet};
    ck(cudaMemcpy(d_ro_layer, &h_rl, sizeof(h_rl), cudaMemcpyHostToDevice), "c");
    q4_gdn_commit_all_layers(d_ro_layer, 1, s_dim, v_heads, k_heads, rows, nullptr, st, /*state_bf16=*/true);
    ck(cudaStreamSynchronize(st), "solo commit sync");
    std::vector<float> s_f32_got(state_n);
    ck(cudaMemcpy(s_f32_got.data(), ds_f32, state_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_b16_got.data(), ds_b16, state_n * 2, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_fb_got.data(), ds_fb, state_n * 2, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_ro_post.data(), ds_ro, state_n * 2, cudaMemcpyDeviceToHost), "c");
    size_t fl_b16 = 0, fl_fb = 0;
    int ulp_b16 = 0, ulp_fb = 0;
    const float ex_b16 = bf16_state_excess_err(s_b16_got, s_f32_got, &fl_b16, &ulp_b16);
    const float ex_fb = bf16_state_excess_err(s_fb_got, s_f32_got, &fl_fb, &ulp_fb);
    if (s_ro_post != s_b16_got || ex_b16 >= 1e-5f || ex_fb >= 1e-5f || fl_b16 * 200u > state_n || fl_fb * 200u > state_n) {
        std::fprintf(stderr, "FAIL solo gdn_bf16 commit/fallback state mismatch: ro_eq=%d ex_b16=%.3e(%zu) ex_fb=%.3e(%zu)\n",
                     (int) (s_ro_post == s_b16_got), ex_b16, fl_b16, ex_fb, fl_fb);
        std::exit(1);
    }
    auto check_canary = [&](const float* d_ptr, size_t payload_f, size_t canary_f, const char* tag) {
        std::vector<uint8_t> tail(canary_f * 4);
        ck(cudaMemcpy(tail.data(), d_ptr + payload_f, tail.size(), cudaMemcpyDeviceToHost), "canary d2h");
        for (size_t i = 0; i < tail.size(); ++i) {
            if (tail[i] != 0xA5u) {
                std::fprintf(stderr, "FAIL solo gdn_bf16 canary overwritten (%s byte=%zu got=0x%02x)\n",
                             tag, i, (unsigned) tail[i]);
                std::exit(1);
            }
        }
    };

    // 3b. Verify dsnap_b16 and dsnap_fb (slots 0 and 1 -> post-row-0 and post-row-2) + ALL +32-float tail canaries!
    check_canary(ds_b16, state_b16_f, 32, "ds_b16");
    check_canary(ds_fb, state_b16_f, 32, "ds_fb");
    check_canary(ds_ro, state_b16_f, 32, "ds_ro");
    check_canary(dsnap_b16, 2 * rec_b16_stride, 32, "dsnap_b16");
    check_canary(dsnap_fb, 2 * rec_b16_stride, 32, "dsnap_fb");
    {
        float *dp_r = nullptr, *ds_rb = nullptr, *ds_rf = nullptr, *do_r = nullptr;
        ck(cudaMalloc(&dp_r, past_n * 4), "m");
        ck(cudaMalloc(&ds_rb, (state_b16_f + 32) * 4), "m");
        ck(cudaMalloc(&ds_rf, state_n * 4), "m");
        ck(cudaMalloc(&do_r, (size_t) rows * d_inner * 4), "m");
        const int snap_rows[2] = {1, 3};   // snaps = (1u<<0) | (1u<<2) -> slot 0 after row 0 (1 row), slot 1 after row 2 (3 rows)
        for (int sl = 0; sl < 2; ++sl) {
            const int sr = snap_rows[sl];
            reset_b16(dp_r, ds_rb);
            q4_gdn_decode_fused(dqg, dba, dcw, dp_r, dqkv, dalp, dbet, ddt, da_p, ds_rb, don,
                                do_r, nullptr, s_dim, v_heads, k_heads, sr, eps, st,
                                nullptr, nullptr, 0, 0, 0, nullptr, /*state_bf16=*/true);
            std::vector<float> ref_p(past_n), got_p_b16(past_n), got_p_fb(past_n);
            std::vector<uint16_t> ref_sb(state_n), got_sb_b16(state_n), got_sb_fb(state_n);
            ck(cudaStreamSynchronize(st), "snap ref b16 sync");
            ck(cudaMemcpy(ref_p.data(), dp_r, past_n * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(ref_sb.data(), ds_rb, state_n * 2, cudaMemcpyDeviceToHost), "c");

            // Also compute exact FP32 reference state for slot sr to check fallback BF16 snapshot via excess error
            ck(cudaMemcpy(dp_r, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(ds_rf, state0_qref.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
            q4_gdn_decode_fused(dqg, dba, dcw, dp_r, dqkv, dalp, dbet, ddt, da_p, ds_rf, don,
                                do_r, nullptr, s_dim, v_heads, k_heads, sr, eps, st,
                                nullptr, nullptr, 0, 0, 0, nullptr, /*state_bf16=*/false);
            ck(cudaStreamSynchronize(st), "snap ref f32 sync");
            std::vector<float> ref_sf(state_n);
            ck(cudaMemcpy(ref_sf.data(), ds_rf, state_n * 4, cudaMemcpyDeviceToHost), "c");

            const size_t sl_off = (size_t) sl * rec_b16_stride;
            ck(cudaMemcpy(got_p_b16.data(), dsnap_b16 + sl_off, past_n * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_sb_b16.data(), dsnap_b16 + sl_off + past_n, state_n * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_p_fb.data(), dsnap_fb + sl_off, past_n * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_sb_fb.data(), dsnap_fb + sl_off + past_n, state_n * 2, cudaMemcpyDeviceToHost), "c");

            size_t fl_sfb = 0;
            const float ex_sfb = bf16_state_excess_err(got_sb_fb, ref_sf, &fl_sfb);
            if (got_p_b16 != ref_p || got_sb_b16 != ref_sb ||
                max_diff(got_p_fb, ref_p) >= 1e-5f || ex_sfb >= 1e-5f || fl_sfb * 200u > state_n) {
                std::fprintf(stderr, "FAIL solo gdn_bf16 snap slot=%d: b16_p_eq=%d b16_s_eq=%d fb_p=%.3e fb_ex=%.3e(%zu)\n",
                             sl, (int) (got_p_b16 == ref_p), (int) (got_sb_b16 == ref_sb),
                             max_diff(got_p_fb, ref_p), ex_sfb, fl_sfb);
                std::exit(1);
            }
        }
        cudaFree(dp_r); cudaFree(ds_rb); cudaFree(ds_rf); cudaFree(do_r);
    }

    // Verify solo tree RO (linear + real branching tree exercising s_branch_c) + commit with non-contiguous path (n_keep=10 -> step>=8 hi word)
    reset_b16(dp_ro, ds_ro);
    PolyTreeSpec h_tree{};
    fill_linear_poly_tree(h_tree, rows);
    ck(cudaMemcpy(d_tree, &h_tree, sizeof(h_tree), cudaMemcpyHostToDevice), "c");
    q4_gdn_decode_fused_ro_tree(dqg, dba, dcw, dp_ro, dr_raw, dr_qkv, dr_alp, dr_bet,
                                ddt, da_p, ds_ro, don, do_ro, nullptr, d_tree,
                                s_dim, v_heads, k_heads, rows, eps, st, /*state_bf16=*/true);
    Q4CommitPath path{};
    for (int i = 0; i < rows; ++i) path.idx[i] = (int8_t) i;
    q4_gdn_commit_all_layers(d_ro_layer, 1, s_dim, v_heads, k_heads, rows, &path, st, /*state_bf16=*/true);
    ck(cudaStreamSynchronize(st), "tree sync");
    ck(cudaMemcpy(o_ro.data(), do_ro, o_ro.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_ro_post.data(), ds_ro, state_n * 2, cudaMemcpyDeviceToHost), "c");
    if (o_ro != o_b16 || s_ro_post != s_b16_got) {
        std::fprintf(stderr, "FAIL solo gdn_bf16 ro_tree/commit_path mismatch\n");
        std::exit(1);
    }
    check_canary(ds_ro, state_b16_f, 32, "ds_ro_linear");

    // 4b. Real branching tree (7 nodes, 2 branch points -> s_branch_c[0] and s_branch_c[1], is_linear == 0)
    {
        const int n_tree = 7;
        const int8_t raw_par[n_tree] = {-1, 0, 1, 2, 1, 0, 5};
        const int32_t raw_tok[n_tree] = {0, 1, 2, 3, 4, 5, 6};
        PolyTreeSpec btree{};
        rebuild_poly_tree_dfs(n_tree, raw_par, raw_tok, nullptr, btree, nullptr, nullptr);
        if (btree.is_linear != 0 || btree.branch_slot[0] < 0 || btree.branch_slot[1] < 0) {
            std::fprintf(stderr, "FAIL test setup: expected branching tree with >=2 branch slots\n");
            std::exit(1);
        }
        auto qg_t = rand_vec((size_t) n_tree * qg_stride, rng, 0.45f);
        auto ba_t = rand_vec((size_t) n_tree * 2 * v_heads, rng, 0.45f);
        float *dqg_t = nullptr, *dba_t = nullptr, *do_t = nullptr, *do_seq = nullptr;
        float *dr_raw_t = nullptr, *dr_qkv_t = nullptr, *dr_alp_t = nullptr, *dr_bet_t = nullptr;
        float *dp_seq = nullptr, *ds_seq = nullptr, *dqg_seq = nullptr, *dba_seq = nullptr;
        ck(cudaMalloc(&dqg_t, qg_t.size() * 4), "m"); ck(cudaMalloc(&dba_t, ba_t.size() * 4), "m");
        ck(cudaMalloc(&do_t, (size_t) n_tree * d_inner * 4), "m");
        ck(cudaMalloc(&do_seq, (size_t) n_tree * d_inner * 4), "m");
        ck(cudaMalloc(&dr_raw_t, (size_t) n_tree * conv_dim * 4), "m");
        ck(cudaMalloc(&dr_qkv_t, (size_t) n_tree * conv_dim * 4), "m");
        ck(cudaMalloc(&dr_alp_t, (size_t) n_tree * v_heads * 4), "m");
        ck(cudaMalloc(&dr_bet_t, (size_t) n_tree * v_heads * 4), "m");
        ck(cudaMalloc(&dp_seq, past_n * 4), "m"); ck(cudaMalloc(&ds_seq, (state_b16_f + 32) * 4), "m");
        ck(cudaMalloc(&dqg_seq, (size_t) n_tree * qg_stride * 4), "m");
        ck(cudaMalloc(&dba_seq, (size_t) n_tree * 2 * v_heads * 4), "m");
        ck(cudaMemcpy(dqg_t, qg_t.data(), qg_t.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dba_t, ba_t.data(), ba_t.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_tree, &btree, sizeof(btree), cudaMemcpyHostToDevice), "c");
        reset_b16(dp_ro, ds_ro);
        q4_gdn_decode_fused_ro_tree(dqg_t, dba_t, dcw, dp_ro, dr_raw_t, dr_qkv_t, dr_alp_t, dr_bet_t,
                                    ddt, da_p, ds_ro, don, do_t, nullptr, d_tree,
                                    s_dim, v_heads, k_heads, n_tree, eps, st, /*state_bf16=*/true);
        ck(cudaStreamSynchronize(st), "btree sync");
        // Verify RO tree did not modify live state or canary
        ck(cudaMemcpy(s_ro_pre.data(), ds_ro, state_n * 2, cudaMemcpyDeviceToHost), "c");
        if (s_ro_pre != state0_b16) {
            std::fprintf(stderr, "FAIL branching ro_tree modified live BF16 state\n");
            std::exit(1);
        }
        check_canary(ds_ro, state_b16_f, 32, "ds_ro_btree");
        std::vector<float> o_tree((size_t) n_tree * d_inner);
        ck(cudaMemcpy(o_tree.data(), do_t, o_tree.size() * 4, cudaMemcpyDeviceToHost), "c");
        // Verify EVERY tree node's output matches sequential q4_gdn_decode_fused(..., state_bf16=true) on its ancestor path!
        for (int b = 0; b < n_tree; ++b) {
            const int plen = (int) btree.depth[b] + 1;
            std::vector<float> pqg((size_t) plen * qg_stride), pba((size_t) plen * 2 * v_heads);
            for (int d = 0; d < plen; ++d) {
                const int node = (int) btree.anc[b][d];
                std::memcpy(pqg.data() + (size_t) d * qg_stride, qg_t.data() + (size_t) node * qg_stride, qg_stride * 4);
                std::memcpy(pba.data() + (size_t) d * 2 * v_heads, ba_t.data() + (size_t) node * 2 * v_heads,
                            2 * v_heads * 4);
            }
            ck(cudaMemcpy(dqg_seq, pqg.data(), pqg.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dba_seq, pba.data(), pba.size() * 4, cudaMemcpyHostToDevice), "c");
            reset_b16(dp_seq, ds_seq);
            q4_gdn_decode_fused(dqg_seq, dba_seq, dcw, dp_seq, dr_qkv_t, dr_alp_t, dr_bet_t, ddt, da_p, ds_seq, don,
                                do_seq, nullptr, s_dim, v_heads, k_heads, plen, eps, st,
                                nullptr, nullptr, 0, 0, 0, nullptr, /*state_bf16=*/true);
            ck(cudaStreamSynchronize(st), "btree ref sync");
            std::vector<float> o_seq((size_t) plen * d_inner);
            ck(cudaMemcpy(o_seq.data(), do_seq, o_seq.size() * 4, cudaMemcpyDeviceToHost), "c");
            std::vector<float> got_row(o_tree.begin() + (size_t) b * d_inner,
                                       o_tree.begin() + (size_t) (b + 1) * d_inner);
            std::vector<float> ref_row(o_seq.begin() + (size_t) (plen - 1) * d_inner,
                                       o_seq.begin() + (size_t) plen * d_inner);
            if (got_row != ref_row) {
                std::fprintf(stderr, "FAIL branching ro_tree BF16 node=%d mismatch: max_diff=%.3e\n",
                             b, max_diff(got_row, ref_row));
                std::exit(1);
            }
        }
        cudaFree(dqg_t); cudaFree(dba_t); cudaFree(do_t); cudaFree(do_seq);
        cudaFree(dr_raw_t); cudaFree(dr_qkv_t); cudaFree(dr_alp_t); cudaFree(dr_bet_t);
        cudaFree(dp_seq); cudaFree(ds_seq); cudaFree(dqg_seq); cudaFree(dba_seq);
    }

    // 4c. Non-contiguous Q4CommitPath of length n_keep=10 (exercises q4_commit_path_at step>=8 hi 64-bit word!)
    {
        const int n_long = 14, n_keep = 10;
        Q4CommitPath long_path{};
        const int8_t sel[n_keep] = {0, 1, 3, 4, 6, 7, 8, 9, 11, 13};
        for (int i = 0; i < n_keep; ++i) long_path.idx[i] = sel[i];
        auto qg_l = rand_vec((size_t) n_long * qg_stride, rng, 0.45f);
        auto ba_l = rand_vec((size_t) n_long * 2 * v_heads, rng, 0.45f);
        float *dqg_l = nullptr, *dba_l = nullptr, *do_l = nullptr;
        float *dr_raw_l = nullptr, *dr_qkv_l = nullptr, *dr_alp_l = nullptr, *dr_bet_l = nullptr;
        float *pk_raw = nullptr, *pk_qkv = nullptr, *pk_alp = nullptr, *pk_bet = nullptr;
        float *dp_p = nullptr, *ds_p = nullptr, *dp_d = nullptr, *ds_d = nullptr;
        Q4GdnRoLayer *d_rl_p = nullptr, *d_rl_d = nullptr;
        ck(cudaMalloc(&dqg_l, qg_l.size() * 4), "m"); ck(cudaMalloc(&dba_l, ba_l.size() * 4), "m");
        ck(cudaMalloc(&do_l, (size_t) n_long * d_inner * 4), "m");
        ck(cudaMalloc(&dr_raw_l, (size_t) n_long * conv_dim * 4), "m");
        ck(cudaMalloc(&dr_qkv_l, (size_t) n_long * conv_dim * 4), "m");
        ck(cudaMalloc(&dr_alp_l, (size_t) n_long * v_heads * 4), "m");
        ck(cudaMalloc(&dr_bet_l, (size_t) n_long * v_heads * 4), "m");
        ck(cudaMalloc(&pk_raw, (size_t) n_keep * conv_dim * 4), "m");
        ck(cudaMalloc(&pk_qkv, (size_t) n_keep * conv_dim * 4), "m");
        ck(cudaMalloc(&pk_alp, (size_t) n_keep * v_heads * 4), "m");
        ck(cudaMalloc(&pk_bet, (size_t) n_keep * v_heads * 4), "m");
        ck(cudaMalloc(&dp_p, past_n * 4), "m"); ck(cudaMalloc(&ds_p, (state_b16_f + 32) * 4), "m");
        ck(cudaMalloc(&dp_d, past_n * 4), "m"); ck(cudaMalloc(&ds_d, (state_b16_f + 32) * 4), "m");
        ck(cudaMalloc(&d_rl_p, sizeof(Q4GdnRoLayer)), "m");
        ck(cudaMalloc(&d_rl_d, sizeof(Q4GdnRoLayer)), "m");

        ck(cudaMemcpy(dqg_l, qg_l.data(), qg_l.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dba_l, ba_l.data(), ba_l.size() * 4, cudaMemcpyHostToDevice), "c");
        reset_b16(dp_p, ds_p);
        reset_b16(dp_d, ds_d);
        q4_gdn_decode_fused_ro(dqg_l, dba_l, dcw, dp_p, dr_raw_l, dr_qkv_l, dr_alp_l, dr_bet_l,
                               ddt, da_p, ds_p, don, do_l, nullptr, s_dim, v_heads, k_heads, n_long, eps, st, true);
        // Pack selected 10 rows densely into pk_* so use_path=false commits the exact same rows!
        for (int i = 0; i < n_keep; ++i) {
            const int r = (int) sel[i];
            ck(cudaMemcpyAsync(pk_raw + (size_t) i * conv_dim, dr_raw_l + (size_t) r * conv_dim, conv_dim * 4,
                               cudaMemcpyDeviceToDevice, st), "pk");
            ck(cudaMemcpyAsync(pk_qkv + (size_t) i * conv_dim, dr_qkv_l + (size_t) r * conv_dim, conv_dim * 4,
                               cudaMemcpyDeviceToDevice, st), "pk");
            ck(cudaMemcpyAsync(pk_alp + (size_t) i * v_heads, dr_alp_l + (size_t) r * v_heads, v_heads * 4,
                               cudaMemcpyDeviceToDevice, st), "pk");
            ck(cudaMemcpyAsync(pk_bet + (size_t) i * v_heads, dr_bet_l + (size_t) r * v_heads, v_heads * 4,
                               cudaMemcpyDeviceToDevice, st), "pk");
        }
        const Q4GdnRoLayer h_p{dp_p, ds_p, dr_raw_l, dr_qkv_l, dr_alp_l, dr_bet_l};
        const Q4GdnRoLayer h_d{dp_d, ds_d, pk_raw, pk_qkv, pk_alp, pk_bet};
        ck(cudaMemcpy(d_rl_p, &h_p, sizeof(h_p), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_rl_d, &h_d, sizeof(h_d), cudaMemcpyHostToDevice), "c");
        q4_gdn_commit_all_layers(d_rl_p, 1, s_dim, v_heads, k_heads, n_keep, &long_path, st, /*state_bf16=*/true);
        q4_gdn_commit_all_layers(d_rl_d, 1, s_dim, v_heads, k_heads, n_keep, nullptr, st, /*state_bf16=*/true);
        ck(cudaStreamSynchronize(st), "long path sync");
        std::vector<float> p_p(past_n), p_d(past_n);
        std::vector<uint16_t> s_p(state_n), s_d(state_n);
        ck(cudaMemcpy(p_p.data(), dp_p, past_n * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(p_d.data(), dp_d, past_n * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(s_p.data(), ds_p, state_n * 2, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(s_d.data(), ds_d, state_n * 2, cudaMemcpyDeviceToHost), "c");
        if (p_p != p_d || s_p != s_d) {
            std::fprintf(stderr, "FAIL solo gdn_bf16 non-contiguous commit path (n_keep=10) mismatch: p_eq=%d s_eq=%d\n",
                         (int) (p_p == p_d), (int) (s_p == s_d));
            std::exit(1);
        }
        check_canary(ds_p, state_b16_f, 32, "ds_p_longpath");
        cudaFree(dqg_l); cudaFree(dba_l); cudaFree(do_l);
        cudaFree(dr_raw_l); cudaFree(dr_qkv_l); cudaFree(dr_alp_l); cudaFree(dr_bet_l);
        cudaFree(pk_raw); cudaFree(pk_qkv); cudaFree(pk_alp); cudaFree(pk_bet);
        cudaFree(dp_p); cudaFree(ds_p); cudaFree(dp_d); cudaFree(ds_d);
        cudaFree(d_rl_p); cudaFree(d_rl_d);
    }

    // 5. Fallback cuda_gdn_step_seqs_sigmoid_bf16 (2 sequences) vs q4_gdn_decode_fused_seqs(SeqStates, state_bf16=true)
    //    Verifies out, final BF16 state, SeqStates::snap, tail canaries, and snap_fmt != 0 invalid_argument guards!
    {
        float *dp_s0 = nullptr, *dp_s1 = nullptr, *ds_s0 = nullptr, *ds_s1 = nullptr;
        float *dp_f0 = nullptr, *dp_f1 = nullptr, *ds_f0 = nullptr, *ds_f1 = nullptr;
        float *dp_sn_s0 = nullptr, *dp_sn_s1 = nullptr, *ds_sn_s0 = nullptr, *ds_sn_s1 = nullptr;
        float *dp_sn_f0 = nullptr, *dp_sn_f1 = nullptr, *ds_sn_f0 = nullptr, *ds_sn_f1 = nullptr;
        float *dp_r0 = nullptr, *dp_r1 = nullptr, *ds_r0 = nullptr, *ds_r1 = nullptr, *ds_r1row0 = nullptr, *ds_r1row1 = nullptr;
        ck(cudaMalloc(&dp_s0, past_n * 4), "m"); ck(cudaMalloc(&dp_s1, past_n * 4), "m");
        ck(cudaMalloc(&ds_s0, (state_b16_f + 32) * 4), "m"); ck(cudaMalloc(&ds_s1, (state_b16_f + 32) * 4), "m");
        ck(cudaMalloc(&dp_f0, past_n * 4), "m"); ck(cudaMalloc(&dp_f1, past_n * 4), "m");
        ck(cudaMalloc(&ds_f0, (state_b16_f + 32) * 4), "m"); ck(cudaMalloc(&ds_f1, (state_b16_f + 32) * 4), "m");
        ck(cudaMalloc(&dp_sn_s0, past_n * 4), "m"); ck(cudaMalloc(&dp_sn_s1, past_n * 4), "m");
        ck(cudaMalloc(&ds_sn_s0, (state_b16_f + 32) * 4), "m"); ck(cudaMalloc(&ds_sn_s1, (state_b16_f + 32) * 4), "m");
        ck(cudaMalloc(&dp_sn_f0, past_n * 4), "m"); ck(cudaMalloc(&dp_sn_f1, past_n * 4), "m");
        ck(cudaMalloc(&ds_sn_f0, (state_b16_f + 32) * 4), "m"); ck(cudaMalloc(&ds_sn_f1, (state_b16_f + 32) * 4), "m");
        ck(cudaMalloc(&dp_r0, past_n * 4), "m"); ck(cudaMalloc(&dp_r1, past_n * 4), "m");
        ck(cudaMalloc(&ds_r0, state_n * 4), "m"); ck(cudaMalloc(&ds_r1, state_n * 4), "m");
        ck(cudaMalloc(&ds_r1row0, state_n * 4), "m"); ck(cudaMalloc(&ds_r1row1, state_n * 4), "m");

        reset_b16(dp_s0, ds_s0); reset_b16(dp_s1, ds_s1);
        reset_b16(dp_f0, ds_f0); reset_b16(dp_f1, ds_f1);
        ck(cudaMemset(ds_sn_s0, 0xA5, (state_b16_f + 32) * 4), "c");
        ck(cudaMemset(ds_sn_s1, 0xA5, (state_b16_f + 32) * 4), "c");
        ck(cudaMemset(ds_sn_f0, 0xA5, (state_b16_f + 32) * 4), "c");
        ck(cudaMemset(ds_sn_f1, 0xA5, (state_b16_f + 32) * 4), "c");
        ck(cudaMemcpy(dp_r0, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dp_r1, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(ds_r0, state0_qref.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(ds_r1, state0_qref.data(), state_n * 4, cudaMemcpyHostToDevice), "c");

        SeqStates sc_f{}, sd_f{}, sc_fb{}, sd_fb{}, sc_r{}, sd_r{};
        sc_f.n = sd_f.n = sc_fb.n = sd_fb.n = sc_r.n = sd_r.n = 2;
        sc_f.first[0] = sd_f.first[0] = sc_fb.first[0] = sd_fb.first[0] = sc_r.first[0] = sd_r.first[0] = 0;
        sc_f.rows[0] = sd_f.rows[0] = sc_fb.rows[0] = sd_fb.rows[0] = sc_r.rows[0] = sd_r.rows[0] = 2;
        sc_f.first[1] = sd_f.first[1] = sc_fb.first[1] = sd_fb.first[1] = sc_r.first[1] = sd_r.first[1] = 2;
        sc_f.rows[1] = sd_f.rows[1] = sc_fb.rows[1] = sd_fb.rows[1] = sc_r.rows[1] = sd_r.rows[1] = 2;
        sc_f.state[0] = dp_s0; sc_f.state[1] = dp_s1;
        sc_f.snap[0] = dp_sn_s0; sc_f.snap[1] = dp_sn_s1;
        sd_f.state[0] = ds_s0; sd_f.state[1] = ds_s1;
        sd_f.snap[0] = ds_sn_s0; sd_f.snap[1] = ds_sn_s1;
        sc_fb.state[0] = dp_f0; sc_fb.state[1] = dp_f1;
        sc_fb.snap[0] = dp_sn_f0; sc_fb.snap[1] = dp_sn_f1;
        sd_fb.state[0] = ds_f0; sd_fb.state[1] = ds_f1;
        sd_fb.snap[0] = ds_sn_f0; sd_fb.snap[1] = ds_sn_f1;
        sc_r.state[0] = dp_r0; sc_r.state[1] = dp_r1;
        sd_r.state[0] = ds_r0; sd_r.state[1] = ds_r1;
        sd_r.snap[0] = ds_r1row0; sd_r.snap[1] = ds_r1row1;

        q4_gdn_decode_fused_seqs(dqg, dba, dcw, sc_r, dqkv, dalp, dbet, ddt, da_p, sd_r, don,
                                 do_f32, nullptr, s_dim, v_heads, k_heads, rows, eps, st, /*state_bf16=*/false);
        q4_gdn_decode_fused_seqs(dqg, dba, dcw, sc_f, dqkv, dalp, dbet, ddt, da_p, sd_f, don,
                                 do_ro, nullptr, s_dim, v_heads, k_heads, rows, eps, st, /*state_bf16=*/true);
        q4_split_2d(dqg, dproj, dz, conv_dim, d_inner, rows, st);
        q4_split_2d(dba, dbet, dalp, v_heads, v_heads, rows, st);
        conv4_silu_seqs(dproj, sc_fb, dcw, dqkv, conv_dim, st);
        cuda_gdn_step_seqs_sigmoid_bf16(dqkv, dalp, dbet, ddt, da_p, sd_fb, dz, don, do_fb,
                                        s_dim, v_heads, k_heads, rows, eps, st);
        ck(cudaStreamSynchronize(st), "seqs fb sync");
        ck(cudaMemcpy(o_ro.data(), do_ro, o_ro.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(o_fb.data(), do_fb, o_fb.size() * 4, cudaMemcpyDeviceToHost), "c");
        if (max_diff(o_ro, o_fb) >= 1e-5f) {
            std::fprintf(stderr, "FAIL cuda_gdn_step_seqs_sigmoid_bf16 mismatch: %.3e\n", max_diff(o_ro, o_fb));
            std::exit(1);
        }
        // Verify final BF16 state + SeqStates::snap + tail canaries for both sequences (fused + fallback)
        const float* d_st_f[2] = {ds_s0, ds_s1};
        const float* d_st_fb[2] = {ds_f0, ds_f1};
        const float* d_sn_f[2] = {ds_sn_s0, ds_sn_s1};
        const float* d_sn_fb[2] = {ds_sn_f0, ds_sn_f1};
        const float* d_st_ref[2] = {ds_r0, ds_r1};
        const float* d_sn_ref[2] = {ds_r1row0, ds_r1row1};
        for (int k = 0; k < 2; ++k) {
            check_canary(d_st_f[k], state_b16_f, 32, "seqs_st_fused");
            check_canary(d_st_fb[k], state_b16_f, 32, "seqs_st_fb");
            check_canary(d_sn_f[k], state_b16_f, 32, "seqs_snap_fused");
            check_canary(d_sn_fb[k], state_b16_f, 32, "seqs_snap_fb");
            std::vector<uint16_t> st_f(state_n), st_fb(state_n), sn_f(state_n), sn_fb(state_n);
            std::vector<float> st_r(state_n), sn_r(state_n);
            ck(cudaMemcpy(st_f.data(), d_st_f[k], state_n * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(st_fb.data(), d_st_fb[k], state_n * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(sn_f.data(), d_sn_f[k], state_n * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(sn_fb.data(), d_sn_fb[k], state_n * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(st_r.data(), d_st_ref[k], state_n * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(sn_r.data(), d_sn_ref[k], state_n * 4, cudaMemcpyDeviceToHost), "c");
            size_t fl0 = 0, fl1 = 0, fl2 = 0, fl3 = 0;
            const float e0 = bf16_state_excess_err(st_f, st_r, &fl0);
            const float e1 = bf16_state_excess_err(st_fb, st_r, &fl1);
            const float e2 = bf16_state_excess_err(sn_f, sn_r, &fl2);
            const float e3 = bf16_state_excess_err(sn_fb, sn_r, &fl3);
            if (e0 >= 1e-5f || e1 >= 1e-5f || e2 >= 1e-5f || e3 >= 1e-5f ||
                fl0 * 200u > state_n || fl1 * 200u > state_n || fl2 * 200u > state_n || fl3 * 200u > state_n) {
                std::fprintf(stderr, "FAIL seqs BF16 state/snap seq=%d: st_f=%.3e st_fb=%.3e sn_f=%.3e sn_fb=%.3e\n",
                             k, e0, e1, e2, e3);
                std::exit(1);
            }
        }
        // Verify snap_fmt != 0 throws std::invalid_argument on all state_bf16 snapshot APIs!
        auto expect_bad_snap_fmt = [&](auto&& fn, const char* name) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                std::fprintf(stderr, "FAIL %s did not throw std::invalid_argument for snap_fmt != 0\n", name);
                std::exit(1);
            }
        };
        for (int bad_fmt : {1, 2}) {
            expect_bad_snap_fmt([&] {
                q4_gdn_decode_fused(dqg, dba, dcw, dp_b16, dqkv, dalp, dbet, ddt, da_p, ds_b16, don,
                                    do_b16, nullptr, s_dim, v_heads, k_heads, rows, eps, st,
                                    dsnap_b16, dsnap_b16 + past_n, rec_b16_stride, snaps, bad_fmt, nullptr, true);
            }, "q4_gdn_decode_fused");
            expect_bad_snap_fmt([&] {
                cuda_gdn_step_sigmoid_bf16(dqkv, dalp, dbet, ddt, da_p, ds_fb, dz, don, do_fb,
                                           s_dim, v_heads, k_heads, rows, eps, st,
                                           dsnap_fb + past_n, rec_b16_stride, snaps, bad_fmt, nullptr);
            }, "cuda_gdn_step_sigmoid_bf16");
            SeqStates bad_sd_f = sd_f;
            bad_sd_f.snap_fmt = bad_fmt;
            expect_bad_snap_fmt([&] {
                q4_gdn_decode_fused_seqs(dqg, dba, dcw, sc_f, dqkv, dalp, dbet, ddt, da_p, bad_sd_f, don,
                                         do_ro, nullptr, s_dim, v_heads, k_heads, rows, eps, st, true);
            }, "q4_gdn_decode_fused_seqs");
            SeqStates bad_sd_fb = sd_fb;
            bad_sd_fb.snap_fmt = bad_fmt;
            expect_bad_snap_fmt([&] {
                cuda_gdn_step_seqs_sigmoid_bf16(dqkv, dalp, dbet, ddt, da_p, bad_sd_fb, dz, don, do_fb,
                                                s_dim, v_heads, k_heads, rows, eps, st);
            }, "cuda_gdn_step_seqs_sigmoid_bf16");
        }
        cudaFree(dp_s0); cudaFree(dp_s1); cudaFree(ds_s0); cudaFree(ds_s1);
        cudaFree(dp_f0); cudaFree(dp_f1); cudaFree(ds_f0); cudaFree(ds_f1);
        cudaFree(dp_sn_s0); cudaFree(dp_sn_s1); cudaFree(ds_sn_s0); cudaFree(ds_sn_s1);
        cudaFree(dp_sn_f0); cudaFree(dp_sn_f1); cudaFree(ds_sn_f0); cudaFree(ds_sn_f1);
        cudaFree(dp_r0); cudaFree(dp_r1); cudaFree(ds_r0); cudaFree(ds_r1);
        cudaFree(ds_r1row0); cudaFree(ds_r1row1);
    }

    // 6. CUDA Graph capture & replay (2x) for solo q4_gdn_decode_fused(state_bf16=true)
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "gdn bf16 cap begin");
        q4_gdn_decode_fused(dqg, dba, dcw, dp_gr, dqkv, dalp, dbet, ddt, da_p, ds_gr, don,
                            do_gr, dq8_gr, s_dim, v_heads, k_heads, rows, eps, st,
                            nullptr, nullptr, 0, 0, 0, nullptr, /*state_bf16=*/true);
        ck(cudaStreamEndCapture(st, &graph), "gdn bf16 cap end");
        ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "gdn bf16 graph inst");
        for (int rep = 0; rep < 2; ++rep) {
            reset_b16(dp_gr, ds_gr);
            ck(cudaMemset(do_gr, 0, (size_t) rows * d_inner * 4), "z");
            ck(cudaMemset(dq8_gr, 0, q8_bytes), "z");
            ck(cudaGraphLaunch(exec, st), "gdn bf16 graph launch");
            ck(cudaStreamSynchronize(st), "gdn bf16 graph sync");
            std::vector<float> o_gr((size_t) rows * d_inner);
            std::vector<uint16_t> s_gr(state_n);
            std::vector<uint8_t> q8_a(q8_bytes), q8_b(q8_bytes);
            ck(cudaMemcpy(o_gr.data(), do_gr, o_gr.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(s_gr.data(), ds_gr, state_n * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(q8_a.data(), dq8_b16, q8_bytes, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(q8_b.data(), dq8_gr, q8_bytes, cudaMemcpyDeviceToHost), "c");
            if (o_gr != o_b16 || s_gr != s_b16_got || q8_a != q8_b) {
                std::fprintf(stderr, "FAIL solo gdn_bf16 CUDA Graph replay mismatch rep=%d\n", rep);
                std::exit(1);
            }
            check_canary(ds_gr, state_b16_f, 32, "ds_gr");
        }
        ck(cudaGraphExecDestroy(exec), "graph exec destroy");
        ck(cudaGraphDestroy(graph), "graph destroy");
    }

    cudaFree(dqg); cudaFree(dba); cudaFree(dcw); cudaFree(ddt); cudaFree(da_p); cudaFree(don);
    cudaFree(dproj); cudaFree(dz); cudaFree(dqkv); cudaFree(dalp); cudaFree(dbet);
    cudaFree(dp_f32); cudaFree(ds_f32); cudaFree(do_f32);
    cudaFree(dp_b16); cudaFree(ds_b16); cudaFree(do_b16); cudaFree(dsnap_b16);
    cudaFree(dp_fb); cudaFree(ds_fb); cudaFree(do_fb); cudaFree(dsnap_fb);
    cudaFree(dp_ro); cudaFree(ds_ro); cudaFree(do_ro);
    cudaFree(dr_raw); cudaFree(dr_qkv); cudaFree(dr_alp); cudaFree(dr_bet);
    cudaFree(dp_gr); cudaFree(ds_gr); cudaFree(do_gr);
    cudaFree(dq8_b16); cudaFree(dq8_gr); cudaFree(d_ro_layer); cudaFree(d_tree);
    std::printf("PASS gdn_bf16_solo_fallback_and_graph (snaps+canaries + branching tree + n_keep=10 path + SeqStates snaps + snap_fmt guard + CUDA Graph 2x)\n");
}

void bench_gdn_bf16_c64(cudaStream_t st) {
    // Full Qwen4-35B-A3B cold-L2 30-layer GDN decode microbenchmark: C=64 m=1 (AR, 64 rows) and C=32 m=2 (BMTP, 64 rows).
    const int n_layers = 30, s_dim = 128, v_heads = 32, k_heads = 16;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_stride = conv_dim + d_inner;
    const size_t past_n = (size_t) conv_dim * 3;
    const size_t state_n = (size_t) v_heads * s_dim * s_dim;       // 524,288 elems = 2.0 MiB FP32 / 1.0 MiB BF16
    const size_t state_b16_f = state_n / 2u;

    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "meminfo");
    const size_t need_f32 = (size_t) n_layers * 64u * state_n * sizeof(float);       // 3,840 MiB
    const size_t need_b16 = (size_t) n_layers * 64u * state_b16_f * sizeof(float);   // 1,920 MiB
    if (free_b < need_f32 + need_b16 + (size_t(512) << 20)) {
        std::printf("SKIP BENCH_GDN_BF16 (need %.1f GiB free VRAM, have %.1f GiB)\n",
                    double(need_f32 + need_b16) / (1024.0 * 1024.0 * 1024.0),
                    double(free_b) / (1024.0 * 1024.0 * 1024.0));
        return;
    }

    const int max_rows = 64;
    float *dqg = nullptr, *dba = nullptr, *dcw = nullptr, *ddt = nullptr, *da = nullptr, *don = nullptr;
    float *dqkv = nullptr, *dalp = nullptr, *dbet = nullptr, *dout = nullptr;
    float *dpast = nullptr, *ds_f32 = nullptr, *ds_b16 = nullptr;
    ck(cudaMalloc(&dqg, (size_t) max_rows * qg_stride * 4), "bm");
    ck(cudaMalloc(&dba, (size_t) max_rows * 2 * v_heads * 4), "bm");
    ck(cudaMalloc(&dcw, (size_t) conv_dim * 4 * 4), "bm");
    ck(cudaMalloc(&ddt, (size_t) v_heads * 4), "bm");
    ck(cudaMalloc(&da, (size_t) v_heads * 4), "bm");
    ck(cudaMalloc(&don, (size_t) s_dim * 4), "bm");
    ck(cudaMalloc(&dqkv, (size_t) max_rows * conv_dim * 4), "bm");
    ck(cudaMalloc(&dalp, (size_t) max_rows * v_heads * 4), "bm");
    ck(cudaMalloc(&dbet, (size_t) max_rows * v_heads * 4), "bm");
    ck(cudaMalloc(&dout, (size_t) max_rows * d_inner * 4), "bm");
    ck(cudaMalloc(&dpast, (size_t) n_layers * 64u * past_n * 4), "bm");
    ck(cudaMalloc(&ds_f32, need_f32), "bm");
    ck(cudaMalloc(&ds_b16, need_b16), "bm");
    ck(cudaMemset(dqg, 0, (size_t) max_rows * qg_stride * 4), "bz");
    ck(cudaMemset(dba, 0, (size_t) max_rows * 2 * v_heads * 4), "bz");
    ck(cudaMemset(dcw, 0, (size_t) conv_dim * 4 * 4), "bz");
    ck(cudaMemset(ddt, 0, (size_t) v_heads * 4), "bz");
    ck(cudaMemset(da, 0, (size_t) v_heads * 4), "bz");
    ck(cudaMemset(don, 0, (size_t) s_dim * 4), "bz");
    ck(cudaMemset(dpast, 0, (size_t) n_layers * 64u * past_n * 4), "bz");
    ck(cudaMemset(ds_f32, 0, need_f32), "bz");
    ck(cudaMemset(ds_b16, 0, need_b16), "bz");

    auto run_30L = [&](int C, int m, bool bf16) {
        float* ds_base = bf16 ? ds_b16 : ds_f32;
        const size_t s_stride = bf16 ? state_b16_f : state_n;
        for (int l = 0; l < n_layers; ++l) {
            for (int c0 = 0; c0 < C; c0 += Q4GdnSegs::kMax) {
                const int cn = std::min(Q4GdnSegs::kMax, C - c0);
                Q4GdnSegs segs{};
                segs.n_segs = cn;
                for (int k = 0; k < cn; ++k) {
                    const size_t idx = (size_t) l * 64u + (size_t) (c0 + k);
                    segs.first[k] = k * m;
                    segs.rows[k] = m;
                    segs.past[k] = dpast + idx * past_n;
                    segs.state[k] = ds_base + idx * s_stride;
                }
                const size_t row_off = (size_t) c0 * (size_t) m;
                q4_gdn_decode_fused_seqs(
                    dqg + row_off * qg_stride, dba + row_off * (size_t) (2 * v_heads), dcw, segs,
                    dqkv + row_off * conv_dim, dalp + row_off * v_heads, dbet + row_off * v_heads,
                    ddt, da, don, dout + row_off * d_inner, nullptr,
                    s_dim, v_heads, k_heads, cn * m, 1e-6f, st, bf16);
            }
        }
    };

    auto time_ms = [&](auto&& fn) {
        for (int i = 0; i < 3; ++i) fn();
        ck(cudaStreamSynchronize(st), "warm");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
        const int iters = 15;
        ck(cudaEventRecord(e0, st), "rec");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(e1, st), "rec");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "el");
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return (double) ms / (double) iters;
    };

    for (auto [C, m] : std::vector<std::pair<int, int>>{{64, 1}, {32, 2}, {16, 2}}) {
        const double ms_f32 = time_ms([&] { run_30L(C, m, false); });
        const double ms_b16 = time_ms([&] { run_30L(C, m, true); });
        // State read + write bytes across 30 layers x C sequences (FP32: 2 * 60 MiB/seq; BF16: 2 * 30 MiB/seq)
        const double gb_f32 = 2.0 * (double) n_layers * (double) C * (double) state_n * 4.0 / 1e9;
        const double gb_b16 = 2.0 * (double) n_layers * (double) C * (double) state_n * 2.0 / 1e9;
        std::printf("BENCH_GDN_BF16 30L C=%2d m=%d (R=%2d) | FP32: %6.3f ms/rd (%6.1f GB/s) | BF16: %6.3f ms/rd (%6.1f GB/s) | speedup=%.2fx | VRAM: %.0f -> %.0f MiB (-%.0f MiB)\n",
                    C, m, C * m, ms_f32, gb_f32 / (ms_f32 * 1e-3), ms_b16, gb_b16 / (ms_b16 * 1e-3),
                    ms_f32 / ms_b16,
                    (double) n_layers * (double) C * (double) state_n * 4.0 / 1048576.0,
                    (double) n_layers * (double) C * (double) state_n * 2.0 / 1048576.0,
                    (double) n_layers * (double) C * (double) state_n * 2.0 / 1048576.0);
    }

    cudaFree(dqg); cudaFree(dba); cudaFree(dcw); cudaFree(ddt); cudaFree(da); cudaFree(don);
    cudaFree(dqkv); cudaFree(dalp); cudaFree(dbet); cudaFree(dout);
    cudaFree(dpast); cudaFree(ds_f32); cudaFree(ds_b16);
}
#endif
}  // namespace

int main(int argc, char** argv) {
    bool bench_gr = false;
    bool bench_gdn = false;
    const char* only_filter = nullptr;
    const char* loop_adapter_dir = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-gr") == 0) {
            bench_gr = true;
        } else if (std::strcmp(argv[i], "--bench") == 0 || std::strcmp(argv[i], "--bench-gdn") == 0) {
            bench_gdn = true;
        } else if (std::strcmp(argv[i], "--only") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                std::fprintf(stderr, "Usage: %s [--only <substr>] [--loop-adapter-dir <dir>] [--bench-gr] [--bench-gdn]\n", argv[0]);
                return 1;
            }
            only_filter = argv[++i];
        } else if (std::strncmp(argv[i], "--only=", 7) == 0 && argv[i][7]) {
            only_filter = argv[i] + 7;
        } else if (std::strcmp(argv[i], "--loop-adapter-dir") == 0) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                std::fprintf(stderr, "Usage: %s [--only <substr>] [--loop-adapter-dir <dir>] [--bench-gr] [--bench-gdn]\n", argv[0]);
                return 1;
            }
            loop_adapter_dir = argv[++i];
        } else if (std::strncmp(argv[i], "--loop-adapter-dir=", 19) == 0) {
            if (!argv[i][19]) {
                std::fprintf(stderr, "Usage: %s [--only <substr>] [--loop-adapter-dir <dir>] [--bench-gr] [--bench-gdn]\n", argv[0]);
                return 1;
            }
            loop_adapter_dir = argv[i] + 19;
        }
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    std::mt19937 rng(42);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    if (bench_gr) {
#if !defined(STRATA_GPU_METAL)
        const int n_embd = 2048, hc = 4, hc_dim = hc * n_embd, hc_lr = 256, n_used = 8;
        auto time_us = [&](auto&& fn) {
            for (int i = 0; i < 20; ++i) fn();
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
            ck(cudaEventRecord(e0, st), "rec");
            for (int i = 0; i < 200; ++i) fn();
            ck(cudaEventRecord(e1, st), "rec");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "el");
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return (double) ms * 1000.0 / 200.0;
        };
        float *d_r, *d_fo, *d_sg, *d_d, *d_w, *d_inj, *d_xn, *d_lo, *d_mix;
        int32_t* d_ids;
        unsigned* d_cnt;
        void *d_xnq, *d_loq, *d_mixq, *d_wd8, *d_wu6, *d_wu8;
        ck(cudaMalloc(&d_r, 8 * hc_dim * 4), "m"); ck(cudaMemset(d_r, 0, 8 * hc_dim * 4), "z");
        ck(cudaMalloc(&d_fo, 8 * n_embd * 4), "m"); ck(cudaMemset(d_fo, 0, 8 * n_embd * 4), "z");
        ck(cudaMalloc(&d_sg, 8 * 4), "m"); ck(cudaMemset(d_sg, 0, 8 * 4), "z");
        ck(cudaMalloc(&d_d, 8 * n_used * n_embd * 4), "m"); ck(cudaMemset(d_d, 0, 8 * n_used * n_embd * 4), "z");
        ck(cudaMalloc(&d_w, 8 * n_used * 4), "m"); ck(cudaMemset(d_w, 0, 8 * n_used * 4), "z");
        ck(cudaMalloc(&d_inj, 8 * hc * 4), "m"); ck(cudaMemset(d_inj, 0, 8 * hc * 4), "z");
        ck(cudaMalloc(&d_ids, 8 * n_used * 4), "m"); ck(cudaMemset(d_ids, 0, 8 * n_used * 4), "z");
        ck(cudaMalloc(&d_xn, 8 * hc_dim * 4), "m"); ck(cudaMemset(d_xn, 0, 8 * hc_dim * 4), "z");
        ck(cudaMalloc(&d_lo, 8 * hc_lr * 4), "m");
        ck(cudaMalloc(&d_mix, 8 * n_embd * 4), "m");
        ck(cudaMalloc(&d_cnt, 128 * 4), "m"); ck(cudaMemset(d_cnt, 0, 128 * 4), "z");
        ck(cudaMalloc(&d_xnq, 8 * strata::kernels::native_q8_1_bytes(hc_dim)), "m");
        ck(cudaMalloc(&d_loq, 8 * strata::kernels::native_q8_1_bytes(hc_lr)), "m");
        ck(cudaMalloc(&d_mixq, 8 * strata::kernels::native_q8_1_bytes(n_embd)), "m");
        ck(cudaMalloc(&d_wd8, (size_t) (hc_lr + hc) * (hc_dim / 32) * 34), "m");
        ck(cudaMalloc(&d_wu6, (size_t) hc_dim * (hc_lr / 256) * 210), "m");
        ck(cudaMalloc(&d_wu8, (size_t) hc_dim * (hc_lr / 32) * 34), "m");
        for (int rows : {1, 4, 8}) {
            q4_gr_fast_override(0);
            const double c0 = time_us([&] { q4_moe_combine_gr_write(d_r, d_fo, d_sg, d_d, d_w, nullptr, d_ids, d_inj, nullptr, 0, n_embd, n_used, hc, rows, st); });
            const double dn0 = time_us([&] { q4_gr_down_silu_quant(8, d_wd8, d_xnq, nullptr, d_lo, d_loq, d_inj, d_cnt, hc_dim, hc_lr, hc, true, rows, st); });
            const double u60 = time_us([&] { q4_gr_up_gate_mean_quant(14, d_wu6, d_loq, nullptr, d_xn, d_mix, d_mixq, d_cnt, n_embd, hc, hc_lr, rows, st); });
            const double u80 = time_us([&] { q4_gr_up_gate_mean_quant(8, d_wu8, d_loq, nullptr, d_xn, d_mix, d_mixq, d_cnt, n_embd, hc, hc_lr, rows, st); });
            q4_gr_fast_override(1);
            const double c1 = time_us([&] { q4_moe_combine_gr_write(d_r, d_fo, d_sg, d_d, d_w, nullptr, d_ids, d_inj, nullptr, 0, n_embd, n_used, hc, rows, st); });
            const double dn1 = time_us([&] { q4_gr_down_silu_quant(8, d_wd8, d_xnq, nullptr, d_lo, d_loq, d_inj, nullptr, hc_dim, hc_lr, hc, true, rows, st); });
            const double u61 = time_us([&] { q4_gr_up_gate_mean_quant(14, d_wu6, d_loq, nullptr, d_xn, d_mix, d_mixq, nullptr, n_embd, hc, hc_lr, rows, st); });
            const double u81 = time_us([&] { q4_gr_up_gate_mean_quant(8, d_wu8, d_loq, nullptr, d_xn, d_mix, d_mixq, nullptr, n_embd, hc, hc_lr, rows, st); });
            q4_gr_fast_override(2);
            const double u62 = time_us([&] { q4_gr_up_gate_mean_quant(14, d_wu6, d_loq, nullptr, d_xn, d_mix, d_mixq, nullptr, n_embd, hc, hc_lr, rows, st); });
            const double u82 = time_us([&] { q4_gr_up_gate_mean_quant(8, d_wu8, d_loq, nullptr, d_xn, d_mix, d_mixq, nullptr, n_embd, hc, hc_lr, rows, st); });
            q4_gr_fast_override(-1);
            std::printf("BENCH_GR rows=%d | combine: base=%5.2f vec4=%5.2f (%.2fx) | down_q8: base=%5.2f fast=%5.2f (%.2fx) | up_q6k: base=%5.2f wide=%5.2f col32=%5.2f | up_q8: base=%5.2f wide=%5.2f col32=%5.2f\n",
                        rows, c0, c1, c0 / c1, dn0, dn1, dn0 / dn1, u60, u61, u62, u80, u81, u82);
        }
        cudaFree(d_r); cudaFree(d_fo); cudaFree(d_sg); cudaFree(d_d); cudaFree(d_w); cudaFree(d_inj); cudaFree(d_ids);
        cudaFree(d_xn); cudaFree(d_lo); cudaFree(d_mix); cudaFree(d_cnt); cudaFree(d_xnq); cudaFree(d_loq); cudaFree(d_mixq);
        cudaFree(d_wd8); cudaFree(d_wu6); cudaFree(d_wu8);
#endif
        ck(cudaStreamDestroy(st), "destroy");
        return 0;
    }
    if (bench_gdn) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        bench_gdn_bf16_c64(st);
#endif
        ck(cudaStreamDestroy(st), "destroy");
        return 0;
    }
    int matched = 0;
    auto want = [&](const char* name) {
        if (!only_filter || std::strstr(name, only_filter) != nullptr) {
            ++matched;
            return true;
        }
        return false;
    };
    if (want("test_gr_kernels")) test_gr_kernels(rng, st);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (want("test_gr_up_mean_tc")) test_gr_up_mean_tc(rng, st);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (want("test_cuda_gr_prefill_opt")) test_cuda_gr_prefill_opt(rng, st);
#endif
#endif
    if (want("test_ple_kernels")) test_ple_kernels(rng);
    if (want("test_qsa_kernels")) test_qsa_kernels(rng);
    if (want("test_qsa_g8_bits")) test_qsa_g8_bits(rng);
    if (want("test_hk_translate_bits")) test_hk_translate_bits(rng);
    if (want("test_hk_q4_store")) test_hk_q4_store(rng);
    if (want("test_k8v4_store_repack")) test_k8v4_store_repack(rng);
    if (want("test_hk_k8v4_store")) test_hk_k8v4_store(rng);
    if (want("test_k8v4_seg_store")) test_k8v4_seg_store(rng);
    if (want("test_qsa_v3_gate_epilogue")) test_qsa_v3_gate_epilogue(rng);
    if (want("test_qsa_score_bits")) test_qsa_score_bits(rng);
    if (want("test_qsa_topk_bits")) test_qsa_topk_bits(rng);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (want("test_qsa_gather")) test_qsa_gather(rng);
#if !defined(STRATA_USE_HIP)
    if (want("test_qsa_gather_cache")) test_qsa_gather_cache(rng);
#endif
#endif
    if (want("test_gdn_sigmoid")) test_gdn_sigmoid(rng);
    if (want("test_gdn_decode_fused")) test_gdn_decode_fused(rng, st);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (want("test_gdn_bf16_convert_roundtrip")) test_gdn_bf16_convert_roundtrip(rng, st);
    if (want("test_gdn_bf16_host_pack_unpack")) test_gdn_bf16_host_pack_unpack(rng);
    if (want("test_gdn_bf16_seqs_and_snap")) test_gdn_bf16_seqs_and_snap(rng, st);
    if (want("test_gdn_bf16_ro_and_commit_segs")) test_gdn_bf16_ro_and_commit_segs(rng, st);
    if (want("test_gdn_bf16_solo_fallback_and_graph")) test_gdn_bf16_solo_fallback_and_graph(rng, st);
#endif
#if !defined(STRATA_GPU_METAL)
    if (want("test_gr_fused_gemv_and_swiglu")) test_gr_fused_gemv_and_swiglu(rng, st);
    if (want("test_moe_combine_gr_write")) test_moe_combine_gr_write(rng, st);
    if (want("test_gr_fast_and_combine_vec4")) test_gr_fast_and_combine_vec4(rng, st);
    if (want("test_mul_sigmoid_q8_1")) test_mul_sigmoid_q8_1(rng, st);
    if (want("test_loop_kernels")) test_loop_kernels(rng, st);
    if (want("test_loop_adapter_loader")) test_loop_adapter_loader(rng, st, loop_adapter_dir);
    if (want("test_head2_pick")) test_head2_pick(st);
#if !defined(STRATA_GPU_SYCL)   // the NVFP4 cache, the batched FP16 append and the 4-bit draft head have no SYCL code
    if (want("test_kv_nvfp4")) test_kv_nvfp4(rng, st);
    if (want("test_batch_kv_f16")) test_batch_kv_f16(rng, st);
    if (want("test_draft_head_q4_and_vocab")) test_draft_head_q4_and_vocab(st);
    if (want("test_bell_add_q4_defer")) test_bell_add_q4_defer(rng, st);
#if defined(__CUDACC__) || defined(__HIPCC__)
    if (want("test_qsa_row_map_at_and_score_seg")) test_qsa_row_map_at_and_score_seg(rng, st);
#endif
#if !defined(STRATA_USE_HIP)
    if (want("test_step_indirect_meta_graph_replay")) test_step_indirect_meta_graph_replay(rng, st);
#endif
#endif
#endif
    if (want("test_route_rows_nan_safety")) test_route_rows_nan_safety(st);
    ck(cudaStreamDestroy(st), "destroy");
    if (only_filter && matched == 0) {
        std::fprintf(stderr, "FAIL: --only '%s' matched 0 tests\n", only_filter);
        return 1;
    }
    std::printf("ALL poly_qwen4_test checks PASSED (%d test%s)\n", matched, matched == 1 ? "" : "s");
    return 0;
}
