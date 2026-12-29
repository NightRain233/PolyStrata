// src/poly/muse_glimmer_cuda_w1_test.cpp - CUDA Wave 1/2 Muse-Glimmer verification:
//   - wide_mmvq::run_many (4-seg & 2-seg) and split_k=2 parity
//   - muse_post_add_pre_rms_norm_q8_1 & prefill fused norm parity
//   - df2_b16_fast (H=3584, B=16, Q8_0 & Q4_0) and STRATA_POLY_DF2_CTX_CUBLAS parity
//   - draft_head_screen (pack + topk ncols=15 + top1) at H=3584 and H=6656
//   - E2E MuseGlimmer(H=3584) + DFlash2(B=16) with fast_wide + df2_b16_fast + draft_screen + GPU embed
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "cuda_hw_topo.hpp"
#include "draft_head_screen.hpp"
#include "muse_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "wide_mmvq.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::poly;
using namespace strata::poly::muse_test;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
namespace kernels = strata::kernels;
#endif

void test_cuda_w1([[maybe_unused]] const std::string& tmp) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    std::printf("[CUDA W1/W2] MuseGlimmer wide_mmvq, fused norm, DF2 B=16 fast, CTX_CUBLAS, draft_head_screen...\n");
    WideB16Fixture fx(tmp, /*build_gguf=*/true);
    constexpr int H = WideB16Fixture::H;
    constexpr int B = WideB16Fixture::B;
    constexpr int I = WideB16Fixture::I;
    constexpr int NH = WideB16Fixture::NH;
    constexpr int NKV = WideB16Fixture::NKV;
    constexpr int GRP = WideB16Fixture::GRP;
    constexpr int V = WideB16Fixture::V;
    const auto& taps = fx.taps;
    const std::string& df2_dir = fx.df2_dir;
    const int n_ctx = WideB16Fixture::n_ctx;
    const auto& ctx_taps = fx.ctx_taps;
    const auto& emb_table = fx.emb_table;
    float* d_head = fx.d_head;
    const int32_t anchor_tok = WideB16Fixture::anchor_tok;
    const std::string& gguf = fx.gguf;
    const auto& prompt = fx.prompt;

    // 7D. CUDA Tracks W1-3 + W1-4 verification:
    //  (a) wide_mmvq::run_many (Q4_K / Q5_K / Q6_K, 4-seg & 2-seg, ncols=2,8,15,16,24) vs wide_mmvq::run
    //  (b) STRATA_POLY_DF2_B16_FAST=1 vs =0 at H=3584, B=16 (Q8_0 & Q4_0)
    //  (c) draft_head_screen (pack + topk ncols=15 + top1) at H=3584 and H=6656 (F32, Q4_K, Q6_K)
    //  (d) E2E MuseGlimmer(H=3584) + DFlash2(B=16) with fast_wide=1, df2_b16_fast=1, DRAFT_SCREEN=1, GPU token_embd
    {
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "create CUDA 7D/7E test stream");
        struct CudaOptGuard {
            cudaStream_t s;
            ~CudaOptGuard() {
                if (s) {
                    (void) cudaStreamSynchronize(s);
                    (void) cudaStreamDestroy(s);
                }
                wide_mmvq::set_fast_wide_override(-1);
                wide_mmvq::set_splitk_override(-1);
                set_df2_b16_fast_for_test(-1);
                set_df2_ctx_cublas_for_test(-1);
                set_fast_head_norm_rope_for_test(-1);
                MuseGlimmer::set_df2_gpu_ring_for_test(-1);
                MuseGlimmer::set_df2_gpu_embed_for_test(-1);
            }
        } cuda_guard{st};

        // (a) wide_mmvq::run_many parity (Q4_K / Q5_K / Q6_K, 4 segments & 2 segments, ncols=2,8,15,16,24)
        if (wide_mmvq::enabled()) {
            constexpr int kNIn = 512;
            constexpr int kMaxCols = 24;
            const int seg_rows[4] = {128, 128, 64, 64};
            const auto x_h = make_weights((size_t) kMaxCols * kNIn, 7701u, 0.5f);
            float* d_x = nullptr;
            void* d_xq = nullptr;
            CHECK(cudaMalloc((void**) &d_x, x_h.size() * sizeof(float)) == cudaSuccess, "alloc wmany x");
            CHECK(cudaMalloc(&d_xq, (size_t) kMaxCols * kernels::native_q8_1_bytes(kNIn, 1)) == cudaSuccess,
                  "alloc wmany xq");
            CHECK(cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "copy wmany x");
            kernels::native_quantize_q8_1(d_x, d_xq, kNIn * kMaxCols, 1, st);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync wmany quant");

            for (int qtype : {12, 13, 14}) {
                void* d_w[4] = {};
                float* d_ym[4] = {};
                float* d_yr[4] = {};
                for (int s = 0; s < 4; ++s) {
                    const auto wb = make_kquant_bytes(qtype, seg_rows[s], kNIn, 7800u + (uint32_t) (qtype * 16 + s));
                    CHECK(cudaMalloc(&d_w[s], wb.size()) == cudaSuccess, "alloc wmany w");
                    CHECK(cudaMemcpy(d_w[s], wb.data(), wb.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                          "copy wmany w");
                    CHECK(cudaMalloc((void**) &d_ym[s], (size_t) kMaxCols * (size_t) seg_rows[s] * sizeof(float)) ==
                              cudaSuccess,
                          "alloc wmany ym");
                    CHECK(cudaMalloc((void**) &d_yr[s], (size_t) kMaxCols * (size_t) seg_rows[s] * sizeof(float)) ==
                              cudaSuccess,
                          "alloc wmany yr");
                }
                wide_mmvq::ManySeg segs4[4];
                for (int s = 0; s < 4; ++s) segs4[s] = {d_w[s], d_ym[s], seg_rows[s]};

                float worst_diff = 0.f;
                for (int n_segs : {4, 2}) {
                    for (int nc : {2, 8, 15, 16, 24}) {
                        wide_mmvq::set_fast_wide_override(1);
                        CHECK(wide_mmvq::run_many(qtype, segs4, n_segs, d_xq, kNIn, nc, st),
                              "wide_mmvq::run_many unexpectedly returned false");
                        wide_mmvq::set_fast_wide_override(0);
                        const size_t xq_row = kernels::native_q8_1_bytes(kNIn, 1);
                        for (int s = 0; s < n_segs; ++s) {
                            if (!wide_mmvq::run(qtype, d_w[s], d_xq, d_yr[s], kNIn, seg_rows[s], nc, st)) {
                                for (int c0 = 0; c0 < nc; c0 += 8) {
                                    const int sub = std::min(8, nc - c0);
                                    kernels::native_mmvq(qtype, d_w[s],
                                                         static_cast<const uint8_t*>(d_xq) + (size_t) c0 * xq_row,
                                                         d_yr[s] + (size_t) c0 * (size_t) seg_rows[s],
                                                         kNIn, seg_rows[s], sub, st);
                                }
                            }
                        }
                        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync wmany cmp");
                        for (int s = 0; s < n_segs; ++s) {
                            const size_t cnt = (size_t) nc * (size_t) seg_rows[s];
                            std::vector<float> hm(cnt), hr(cnt);
                            CHECK(cudaMemcpy(hm.data(), d_ym[s], cnt * sizeof(float), cudaMemcpyDeviceToHost) ==
                                      cudaSuccess,
                                  "copy ym");
                            CHECK(cudaMemcpy(hr.data(), d_yr[s], cnt * sizeof(float), cudaMemcpyDeviceToHost) ==
                                      cudaSuccess,
                                  "copy yr");
                            worst_diff = std::max(worst_diff, max_abs_diff_f32(hm, hr));
                        }
                    }
                }
                for (int s = 0; s < 4; ++s) {
                    cudaFree(d_w[s]);
                    cudaFree(d_ym[s]);
                    cudaFree(d_yr[s]);
                }
                std::printf("  [CUDA W1-3 wide_mmvq::run_many type=%d (4-seg & 2-seg, nc=2..24)] max_abs=%.6f PASS\n",
                            qtype, worst_diff);
                CHECK(worst_diff < 5e-4f, "wide_mmvq::run_many diverged from wide_mmvq::run");
            }
            cudaFree(d_x);
            cudaFree(d_xq);
            wide_mmvq::set_fast_wide_override(-1);
        }

        // (a2) CUDA W2-2: wide_mmvq deterministic split_k=2 parity + bit-exact determinism (n_in=8192 & 19968, Q4_K & Q5_K, NT=1 & NT=2)
        if (wide_mmvq::enabled()) {
            constexpr int kOut = 512;
            constexpr int kMaxCols = 16;
            for (int sk_nin : {8192, 19968}) {
                const auto x_h = make_weights((size_t) kMaxCols * (size_t) sk_nin, 7901u + (uint32_t) sk_nin, 0.35f);
                float* d_x = nullptr;
                void* d_xq = nullptr;
                float* d_y1 = nullptr;
                float* d_y2 = nullptr;
                float* d_yref = nullptr;
                const size_t y_bytes = (size_t) kMaxCols * (size_t) kOut * sizeof(float);
                CHECK(cudaMalloc((void**) &d_x, x_h.size() * sizeof(float)) == cudaSuccess, "alloc sk x");
                CHECK(cudaMalloc(&d_xq, (size_t) kMaxCols * kernels::native_q8_1_bytes(sk_nin, 1)) == cudaSuccess,
                      "alloc sk xq");
                CHECK(cudaMalloc((void**) &d_y1, y_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_y2, y_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_yref, y_bytes) == cudaSuccess,
                      "alloc sk y");
                CHECK(cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "copy sk x");
                kernels::native_quantize_q8_1(d_x, d_xq, sk_nin * kMaxCols, 1, st);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync sk quant");

                for (int qtype : {12, 13}) {
                    const auto wb = make_kquant_bytes(qtype, kOut, sk_nin, 7950u + (uint32_t) (sk_nin + qtype));
                    void* d_w = nullptr;
                    CHECK(cudaMalloc(&d_w, wb.size()) == cudaSuccess, "alloc sk w");
                    CHECK(cudaMemcpy(d_w, wb.data(), wb.size(), cudaMemcpyHostToDevice) == cudaSuccess, "copy sk w");

                    float worst_diff = 0.f;
                    for (int nc : {2, 4, 8, 9, 12, 16}) {
                        const size_t cnt = (size_t) nc * (size_t) kOut;
                        // Pre-poison outputs with distinct patterns to prove split_k=2 memset clears cleanly.
                        CHECK(cudaMemsetAsync(d_y1, 0x5A, cnt * sizeof(float), st) == cudaSuccess, "poison y1");
                        CHECK(cudaMemsetAsync(d_y2, 0xA5, cnt * sizeof(float), st) == cudaSuccess, "poison y2");

                        wide_mmvq::set_fast_wide_override(1);
                        wide_mmvq::set_splitk_override(1);
                        CHECK(wide_mmvq::run(qtype, d_w, d_xq, d_y1, sk_nin, kOut, nc, st), "splitk2 run1 failed");
                        CHECK(wide_mmvq::run(qtype, d_w, d_xq, d_y2, sk_nin, kOut, nc, st), "splitk2 run2 failed");

                        wide_mmvq::set_splitk_override(0);
                        CHECK(wide_mmvq::run(qtype, d_w, d_xq, d_yref, sk_nin, kOut, nc, st), "splitk1 ref failed");
                        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync sk cmp");

                        std::vector<float> h1(cnt), h2(cnt), href(cnt);
                        CHECK(cudaMemcpy(h1.data(), d_y1, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(h2.data(), d_y2, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(href.data(), d_yref, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                              "copy sk out");
                        CHECK(std::memcmp(h1.data(), h2.data(), cnt * sizeof(float)) == 0,
                              "wide_mmvq split_k=2 was not bit-for-bit deterministic across repeated runs");
                        worst_diff = std::max(worst_diff, max_abs_diff_f32(h1, href));
                    }
                    cudaFree(d_w);
                    std::printf("  [CUDA W2-2 wide_mmvq split_k=2 n_in=%d type=%d nc=2,4,8,9,12,16] max_abs=%.6f bit-exact-det PASS\n",
                                sk_nin, qtype, worst_diff);
                    CHECK(worst_diff < 5e-4f, "wide_mmvq split_k=2 diverged from split_k=1 reference");
                }
                cudaFree(d_x);
                cudaFree(d_xq);
                cudaFree(d_y1);
                cudaFree(d_y2);
                cudaFree(d_yref);
            }
            wide_mmvq::set_splitk_override(-1);
            wide_mmvq::set_fast_wide_override(-1);
        }

        // (a3) CUDA W2-2: single-launch fused muse_post_add_pre_rms_norm_q8_1 parity (n_embd=6656 & 256, rows=1,5,8)
        {
            for (int ne : {6656, 256}) {
                constexpr int kMaxR = 8;
                constexpr float kPostEps = 1e-8f;
                constexpr float kPreEps = 1e-5f;
                const auto y_h = make_weights((size_t) kMaxR * (size_t) ne, 8601u + (uint32_t) ne, 1.5f);
                const auto r0_h = make_weights((size_t) kMaxR * (size_t) ne, 8602u + (uint32_t) ne, 1.2f);
                const auto wp_h = make_weights((size_t) ne, 8603u + (uint32_t) ne, 0.8f);
                const auto wr_h = make_weights((size_t) ne, 8604u + (uint32_t) ne, 0.8f);

                const size_t mat_bytes = (size_t) kMaxR * (size_t) ne * sizeof(float);
                const size_t q8_bytes = (size_t) kMaxR * kernels::native_q8_1_bytes(ne, 1);
                float *d_y = nullptr, *d_wp = nullptr, *d_wr = nullptr, *d_cur = nullptr;
                float *d_r_ref = nullptr, *d_r_got = nullptr, *d_xn_ref = nullptr, *d_xn_got = nullptr;
                void *d_xq_ref = nullptr, *d_xq_got = nullptr;
                CHECK(cudaMalloc((void**) &d_y, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_wp, (size_t) ne * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_wr, (size_t) ne * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_cur, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_r_ref, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_r_got, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_xn_ref, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_xn_got, mat_bytes) == cudaSuccess &&
                          cudaMalloc(&d_xq_ref, q8_bytes) == cudaSuccess &&
                          cudaMalloc(&d_xq_got, q8_bytes) == cudaSuccess,
                      "alloc fused norm test");
                CHECK(cudaMemcpy(d_y, y_h.data(), mat_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_wp, wp_h.data(), (size_t) ne * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_wr, wr_h.data(), (size_t) ne * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "copy fused norm weights");

                float worst_r = 0.f, worst_xn = 0.f, worst_d = 0.f, worst_s = 0.f;
                int worst_q = 0;
                for (int rows : {1, 5, 8}) {
                    const size_t cnt = (size_t) rows * (size_t) ne;
                    const size_t qb = (size_t) rows * kernels::native_q8_1_bytes(ne, 1);
                    CHECK(cudaMemcpy(d_r_ref, r0_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(d_r_got, r0_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                          "init fused norm r");

                    rms_norm(d_y, d_wp, d_cur, ne, rows, kPostEps, st);
                    kernels::native_add_rms_norm_q8_1(d_r_ref, d_cur, d_wr, d_xn_ref, d_xq_ref, ne, rows, kPreEps, 1024, st);
                    muse_post_add_pre_rms_norm_q8_1(d_y, d_wp, kPostEps, d_r_got, d_wr, kPreEps, d_xn_got, d_xq_got, ne,
                                                    rows, st);
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync fused norm");

                    std::vector<float> hr_ref(cnt), hr_got(cnt), hxn_ref(cnt), hxn_got(cnt);
                    std::vector<uint8_t> hq_ref(qb), hq_got(qb);
                    CHECK(cudaMemcpy(hr_ref.data(), d_r_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(hr_got.data(), d_r_got, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(hxn_ref.data(), d_xn_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(hxn_got.data(), d_xn_got, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(hq_ref.data(), d_xq_ref, qb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(hq_got.data(), d_xq_got, qb, cudaMemcpyDeviceToHost) == cudaSuccess,
                          "read fused norm");
                    worst_r = std::max(worst_r, max_abs_diff_f32(hr_got, hr_ref));
                    worst_xn = std::max(worst_xn, max_abs_diff_f32(hxn_got, hxn_ref));

                    const size_t nblk = (size_t) rows * (size_t) (ne / 32);
                    for (size_t b = 0; b < nblk; ++b) {
                        const uint8_t* pr = hq_ref.data() + b * 36u;
                        const uint8_t* pg = hq_got.data() + b * 36u;
                        uint16_t dr_h = 0, sr_h = 0, dg_h = 0, sg_h = 0;
                        std::memcpy(&dr_h, pr, 2);
                        std::memcpy(&sr_h, pr + 2, 2);
                        std::memcpy(&dg_h, pg, 2);
                        std::memcpy(&sg_h, pg + 2, 2);
                        worst_d = std::max(worst_d, std::fabs(f16_to_f32_cpu(dg_h) - f16_to_f32_cpu(dr_h)));
                        worst_s = std::max(worst_s, std::fabs(f16_to_f32_cpu(sg_h) - f16_to_f32_cpu(sr_h)));
                        for (int j = 0; j < 32; ++j) {
                            const int qr = (int) (int8_t) pr[4 + j];
                            const int qg = (int) (int8_t) pg[4 + j];
                            worst_q = std::max(worst_q, std::abs(qg - qr));
                        }
                    }
                }
                std::printf("  [CUDA W2-2 muse_post_add_pre_rms_norm_q8_1 H=%d rows=1,5,8] "
                            "r=%.2e xn=%.2e q8_d=%.2e q8_s=%.2e max_qdiff=%d PASS\n",
                            ne, worst_r, worst_xn, worst_d, worst_s, worst_q);
                CHECK(worst_r < 1e-5f && worst_xn < 1e-5f,
                      "muse_post_add_pre_rms_norm_q8_1 r/xn diverged > 1e-5f");
                CHECK(worst_q <= 1 && worst_d < 1e-4f && worst_s < 5e-3f,
                      "muse_post_add_pre_rms_norm_q8_1 Q8_1 output diverged > 1 LSB");

                cudaFree(d_y);
                cudaFree(d_wp);
                cudaFree(d_wr);
                cudaFree(d_cur);
                cudaFree(d_r_ref);
                cudaFree(d_r_got);
                cudaFree(d_xn_ref);
                cudaFree(d_xn_got);
                cudaFree(d_xq_ref);
                cudaFree(d_xq_got);
            }
        }

        // (a4) CUDA W2-3: prefill fused muse_post_add_pre_rms_norm_f32 & add_rms_norm_f32 parity
        //      (H=6656 & 256 at rows=256,300; plus H=8448 general >8192 fallback & null add/w paths)
        {
            constexpr float kPostEps = 1e-8f;
            constexpr float kPreEps  = 1e-5f;
            for (int ne : {6656, 256}) {
                constexpr int kMaxR = 300;
                const auto y_h  = make_weights((size_t) kMaxR * (size_t) ne, 8701u + (uint32_t) ne, 1.5f);
                const auto r0_h = make_weights((size_t) kMaxR * (size_t) ne, 8702u + (uint32_t) ne, 1.2f);
                const auto wp_h = make_weights((size_t) ne, 8703u + (uint32_t) ne, 0.8f);
                const auto wr_h = make_weights((size_t) ne, 8704u + (uint32_t) ne, 0.8f);

                const size_t mat_bytes = (size_t) kMaxR * (size_t) ne * sizeof(float);
                float *d_y = nullptr, *d_wp = nullptr, *d_wr = nullptr, *d_cur = nullptr;
                float *d_r_ref = nullptr, *d_r_got = nullptr, *d_xn_ref = nullptr, *d_xn_got = nullptr;
                CHECK(cudaMalloc((void**) &d_y, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_wp, (size_t) ne * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_wr, (size_t) ne * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_cur, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_r_ref, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_r_got, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_xn_ref, mat_bytes) == cudaSuccess &&
                          cudaMalloc((void**) &d_xn_got, mat_bytes) == cudaSuccess,
                      "alloc prefill fused norm test");
                CHECK(cudaMemcpy(d_y, y_h.data(), mat_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_wp, wp_h.data(), (size_t) ne * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_wr, wr_h.data(), (size_t) ne * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "copy prefill fused norm weights");

                float worst_pp_r = 0.f, worst_pp_xn = 0.f;
                float worst_ar_r = 0.f, worst_ar_xn = 0.f;
                for (int rows : {256, 300}) {
                    const size_t cnt = (size_t) rows * (size_t) ne;
                    std::vector<float> hr_ref(cnt), hr_got(cnt), hxn_ref(cnt), hxn_got(cnt);

                    // 1) muse_post_add_pre_rms_norm_f32 vs rms_norm + axpy + rms_norm
                    CHECK(cudaMemcpy(d_r_ref, r0_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(d_r_got, r0_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                          "init pf post_add_pre r");
                    rms_norm(d_y, d_wp, d_cur, ne, rows, kPostEps, st);
                    axpy(d_cur, 1.f, d_r_ref, (int) cnt, true, st);
                    rms_norm(d_r_ref, d_wr, d_xn_ref, ne, rows, kPreEps, st);
                    muse_post_add_pre_rms_norm_f32(d_y, d_wp, kPostEps, d_r_got, d_wr, kPreEps, d_xn_got, ne, rows, st);
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync pf post_add_pre");
                    CHECK(cudaMemcpy(hr_ref.data(), d_r_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(hr_got.data(), d_r_got, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(hxn_ref.data(), d_xn_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(hxn_got.data(), d_xn_got, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                          "read pf post_add_pre");
                    worst_pp_r  = std::max(worst_pp_r,  max_abs_diff_f32(hr_got, hr_ref));
                    worst_pp_xn = std::max(worst_pp_xn, max_abs_diff_f32(hxn_got, hxn_ref));

                    // 2) add_rms_norm_f32 (with add != nullptr, add == nullptr, and w == nullptr)
                    for (int variant = 0; variant < 3; ++variant) {
                        const float* add_p = (variant == 1) ? nullptr : d_y;
                        const float* w_p   = (variant == 2) ? nullptr : d_wr;
                        CHECK(cudaMemcpy(d_r_ref, r0_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                                  cudaMemcpy(d_r_got, r0_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                              "init pf add_rms_norm r");
                        if (add_p != nullptr) axpy(add_p, 1.f, d_r_ref, (int) cnt, true, st);
                        rms_norm(d_r_ref, w_p, d_xn_ref, ne, rows, kPreEps, st);
                        add_rms_norm_f32(d_r_got, add_p, w_p, d_xn_got, ne, rows, kPreEps, st);
                        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync pf add_rms_norm");
                        CHECK(cudaMemcpy(hr_ref.data(), d_r_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(hr_got.data(), d_r_got, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(hxn_ref.data(), d_xn_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(hxn_got.data(), d_xn_got, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                              "read pf add_rms_norm");
                        worst_ar_r  = std::max(worst_ar_r,  max_abs_diff_f32(hr_got, hr_ref));
                        worst_ar_xn = std::max(worst_ar_xn, max_abs_diff_f32(hxn_got, hxn_ref));
                    }
                }
                std::printf("  [CUDA W2-3 prefill fused norm H=%d rows=256,300] "
                            "post_pre(r=%.2e xn=%.2e) add_rms(r=%.2e xn=%.2e) PASS\n",
                            ne, worst_pp_r, worst_pp_xn, worst_ar_r, worst_ar_xn);
                CHECK(worst_pp_r <= 1e-5f && worst_pp_xn <= 1e-5f,
                      "muse_post_add_pre_rms_norm_f32 diverged > 1e-5f");
                CHECK(worst_ar_r <= 1e-5f && worst_ar_xn <= 1e-5f,
                      "add_rms_norm_f32 diverged > 1e-5f");

                cudaFree(d_y);
                cudaFree(d_wp);
                cudaFree(d_wr);
                cudaFree(d_cur);
                cudaFree(d_r_ref);
                cudaFree(d_r_got);
                cudaFree(d_xn_ref);
                cudaFree(d_xn_got);
            }

            // General >8192 fallback check for add_rms_norm_f32 (H=8448, rows=4)
            {
                constexpr int kBigH = 8448;
                constexpr int kRows = 4;
                const size_t cnt = (size_t) kRows * (size_t) kBigH;
                const auto a_h  = make_weights(cnt, 8751u, 1.2f);
                const auto r0_h = make_weights(cnt, 8752u, 1.1f);
                const auto w_h  = make_weights(kBigH, 8753u, 0.8f);
                float *d_a = nullptr, *d_w = nullptr, *d_rr = nullptr, *d_rg = nullptr, *d_xr = nullptr, *d_xg = nullptr;
                CHECK(cudaMalloc((void**) &d_a, cnt * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_w, kBigH * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_rr, cnt * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_rg, cnt * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_xr, cnt * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &d_xg, cnt * sizeof(float)) == cudaSuccess,
                      "alloc bigH add_rms_norm");
                CHECK(cudaMemcpy(d_a, a_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_w, w_h.data(), kBigH * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_rr, r0_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_rg, r0_h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "copy bigH add_rms_norm");
                axpy(d_a, 1.f, d_rr, (int) cnt, true, st);
                rms_norm(d_rr, d_w, d_xr, kBigH, kRows, kPreEps, st);
                add_rms_norm_f32(d_rg, d_a, d_w, d_xg, kBigH, kRows, kPreEps, st);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync bigH add_rms_norm");
                std::vector<float> hrr(cnt), hrg(cnt), hxr(cnt), hxg(cnt);
                CHECK(cudaMemcpy(hrr.data(), d_rr, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(hrg.data(), d_rg, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(hxr.data(), d_xr, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(hxg.data(), d_xg, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "read bigH add_rms_norm");
                CHECK(max_abs_diff_f32(hrg, hrr) <= 1e-5f && max_abs_diff_f32(hxg, hxr) <= 1e-5f,
                      "add_rms_norm_f32 H=8448 fallback diverged > 1e-5f");
                cudaFree(d_a);
                cudaFree(d_w);
                cudaFree(d_rr);
                cudaFree(d_rg);
                cudaFree(d_xr);
                cudaFree(d_xg);
            }
        }

        // (b) STRATA_POLY_DF2_B16_FAST=1 vs =0 at H=3584, B=16 (Q8_0 & Q4_0)
        {
            ScopedEnvVar env_kv("STRATA_POLY_DF2_KV_BF16", "1");
            ScopedEnvVar env_tc("STRATA_POLY_DF2_ATTN_TC", "1");
            float* d_emb = nullptr;
            CHECK(cudaMalloc((void**) &d_emb, emb_table.size() * sizeof(float)) == cudaSuccess, "alloc d_emb cuda");
            CHECK(h2d_sync(d_emb, emb_table.data(), emb_table.size() * sizeof(float)), "copy d_emb cuda");

            for (const auto& [wq, qname] : std::vector<std::pair<DFlash2Drafter::WeightQuant, const char*>>{
                     {DFlash2Drafter::WeightQuant::kQ8_0, "Q8_0"},
                     {DFlash2Drafter::WeightQuant::kQ4_0, "Q4_0"}}) {
                auto run_b16_fast = [&](int fast_ov, std::vector<float>& out_fn, int32_t out_tok[15]) {
                    set_df2_b16_fast_for_test(fast_ov);
                    DFlash2Drafter df;
                    DFlash2Drafter::LoadOptions lopt;
                    lopt.quant = wq;
                    lopt.target_n_layer = 2;
                    lopt.target_n_embd = H;
                    lopt.target_n_vocab = V;
                    std::string err;
                    CHECK(df.load(df2_dir, 0, err, lopt), ("df2 b16_fast load failed: " + err).c_str());
                    CHECK(df.bind_device_embed(d_emb, 0u, V, err),
                          ("df2 b16_fast bind_device_embed failed: " + err).c_str());
                    CHECK(df.uses_device_embed(), "df2 uses_device_embed() should be true");
                    CHECK(df.bind_head(d_head, 0u, V, {}, err, 1.0f), ("df2 b16_fast bind_head failed: " + err).c_str());
                    CHECK(df.prepare(df.landing(), err), ("df2 b16_fast prepare failed: " + err).c_str());
                    CHECK(h2d_sync(df.landing(), ctx_taps.data(), ctx_taps.size() * sizeof(float)),
                          "copy landing b16_fast");
                    float p15[15] = {};
                    CHECK(df.draft(df.landing(), n_ctx, 0, anchor_tok, out_tok, p15, err),
                          ("df2 b16_fast draft failed: " + err).c_str());
                    CHECK(df.debug_final_hidden(out_fn, err), ("df2 b16_fast final_hidden failed: " + err).c_str());
                };
                std::vector<float> fn_base, fn_fast;
                int32_t tok_base[15] = {}, tok_fast[15] = {};
                run_b16_fast(0, fn_base, tok_base);
                run_b16_fast(1, fn_fast, tok_fast);
                const float diff = max_abs_diff_f32(fn_fast, fn_base);
                std::printf("  [CUDA W1-4 DF2_B16_FAST H=3584 B=16 %-4s] max_abs=%.6e PASS\n", qname, diff);
                CHECK(diff < 1e-4f, "STRATA_POLY_DF2_B16_FAST=1 diverged from baseline");
                for (int i = 0; i < 15; ++i) {
                    CHECK(tok_fast[i] == tok_base[i], "STRATA_POLY_DF2_B16_FAST=1 draft token diverged");
                }
            }
            cudaFree(d_emb);
            set_df2_b16_fast_for_test(-1);
        }

        // (b2) STRATA_POLY_DF2_CTX_CUBLAS=1 vs =0 on synthetic Q4_0, Q8_0, BF16 drafter weights
        //      for n = 32 (< 64 stays on existing CtxBatch path, bit-exact), n = 64, 128, 300 (multi-tile fc_w),
        //      and Q4_0 multi-iteration + ring-wrap case (n = 1100 > kMaxM=1024 at pos0 = 118946).
        {
            int cc_major = 0;
            if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                cc_major >= 8) {
                ScopedEnvVar env_kv("STRATA_POLY_DF2_KV_BF16", "1");
                ScopedEnvVar env_tc("STRATA_POLY_DF2_ATTN_TC", "1");
                constexpr int kCtxH = 2560;  // > 2048 so fc_w exercises full 2048-row tile + 512-row tail
                constexpr int kCtxWin = 2048;
                constexpr int kCtxMaxN = 1100;
                const std::string df2_ctx_dir = join_path(tmp, "muse_df2_ctx_cublas");
                build_synthetic_df2_dir(df2_ctx_dir, kCtxH, V, B, taps, 9311u, nullptr, NH, NKV, I, GRP, kCtxWin);
                const int ctx_tap_n = (int) taps.size() * kCtxH;
                const auto big_taps = make_weights((size_t) kCtxMaxN * (size_t) ctx_tap_n, 9312u, 0.25f);
                float* d_big_taps = nullptr;
                CHECK(cudaMalloc((void**) &d_big_taps, big_taps.size() * sizeof(float)) == cudaSuccess,
                      "alloc d_big_taps ctx_cublas");
                CHECK(cudaMemcpy(d_big_taps, big_taps.data(), big_taps.size() * sizeof(float),
                                 cudaMemcpyHostToDevice) == cudaSuccess,
                      "copy d_big_taps ctx_cublas");

                auto cos_sim_vec = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        const double xa = (double) a[i];
                        const double xb = (double) b[i];
                        dot += xa * xb;
                        na += xa * xa;
                        nb += xb * xb;
                    }
                    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
                };

                for (const auto& [wq, qname] : std::vector<std::pair<DFlash2Drafter::WeightQuant, const char*>>{
                         {DFlash2Drafter::WeightQuant::kQ4_0, "Q4_0"},
                         {DFlash2Drafter::WeightQuant::kQ8_0, "Q8_0"},
                         {DFlash2Drafter::WeightQuant::kBF16, "BF16"}}) {
                    DFlash2Drafter df_ref, df_got;
                    DFlash2Drafter::LoadOptions lopt;
                    lopt.quant = wq;
                    lopt.target_n_layer = 2;
                    lopt.target_n_embd = kCtxH;
                    lopt.target_n_vocab = V;
                    std::string err;

                    set_df2_ctx_cublas_for_test(0);
                    CHECK(df_ref.load(df2_ctx_dir, 0, err, lopt),
                          ("df2 ctx_cublas ref load failed: " + err).c_str());
                    set_df2_ctx_cublas_for_test(1);
                    CHECK(df_got.load(df2_ctx_dir, 0, err, lopt),
                          ("df2 ctx_cublas got load failed: " + err).c_str());
                    df_got.warm_ctx_cublas();

                    const size_t ring_bytes = df_ref.slot_ring_bytes();
                    CHECK(ring_bytes > 0 && df_got.slot_ring_bytes() == ring_bytes,
                          "df2 ctx_cublas slot_ring_bytes mismatch");
                    const size_t ring_elems = (size_t) DFlash2Drafter::kRing * (size_t) NKV * 128u;
                    const size_t kv_bytes = (ring_bytes - (size_t) DFlash2Drafter::kRing * sizeof(int64_t)) /
                                            ((size_t) df_ref.config().num_layers * 2u);
                    const bool ring_is_bf16 = (kv_bytes == ring_elems * sizeof(uint16_t));
                    CHECK(ring_is_bf16 || kv_bytes == ring_elems * sizeof(float),
                          "df2 ctx_cublas unexpected KV ring element width");

                    auto decode_elem = [&](const uint8_t* base, size_t idx) -> float {
                        if (ring_is_bf16) {
                            uint16_t h16 = 0;
                            std::memcpy(&h16, base + idx * sizeof(uint16_t), sizeof(uint16_t));
                            uint32_t u32 = (uint32_t) h16 << 16;
                            float f = 0.0f;
                            std::memcpy(&f, &u32, sizeof(float));
                            return f;
                        }
                        float f = 0.0f;
                        std::memcpy(&f, base + idx * sizeof(float), sizeof(float));
                        return f;
                    };

                    double min_cos = 1.0;
                    auto check_ctx_case = [&](DFlash2Drafter& ref, DFlash2Drafter& target, int n_rows, int64_t pos0) {
                        ref.reset();
                        target.reset();
                        set_df2_ctx_cublas_for_test(0);
                        CHECK(ref.context(d_big_taps, n_rows, pos0, err),
                              ("df2 ctx_cublas ref context failed: " + err).c_str());
                        set_df2_ctx_cublas_for_test(1);
                        CHECK(target.context(d_big_taps, n_rows, pos0, err),
                              ("df2 ctx_cublas got context failed: " + err).c_str());

                        std::vector<uint8_t> buf_ref(ring_bytes), buf_got(ring_bytes);
                        int32_t ep_ref = 0, ep_got = 0;
                        CHECK(ref.save_slot_ring_host(0, buf_ref.data(), ep_ref, err) &&
                                  target.save_slot_ring_host(0, buf_got.data(), ep_got, err),
                              "df2 ctx_cublas save_slot_ring_host failed");
                        CHECK(ep_ref == ep_got, "df2 ctx_cublas ring epoch mismatch");

                        const size_t tag_off = ring_bytes - (size_t) DFlash2Drafter::kRing * sizeof(int64_t);
                        CHECK(std::memcmp(buf_ref.data() + tag_off, buf_got.data() + tag_off,
                                          (size_t) DFlash2Drafter::kRing * sizeof(int64_t)) == 0,
                              "df2 ctx_cublas ring tags diverged");

                        if (n_rows < 64) {
                            CHECK(buf_got == buf_ref,
                                  "df2 ctx_cublas n < 64 must stay bit-exact on existing CtxBatch path");
                            return;
                        }

                        std::vector<float> kv_ref, kv_got;
                        const size_t active_cnt =
                            (size_t) df_ref.config().num_layers * 2u * (size_t) NKV * (size_t) n_rows * 128u;
                        kv_ref.reserve(active_cnt);
                        kv_got.reserve(active_cnt);

                        for (int l = 0; l < df_ref.config().num_layers; ++l) {
                            for (int is_v = 0; is_v < 2; ++is_v) {
                                const size_t plane_off = ((size_t) l * 2u + (size_t) is_v) * kv_bytes;
                                const uint8_t* pr = buf_ref.data() + plane_off;
                                const uint8_t* pg = buf_got.data() + plane_off;
                                for (int h = 0; h < NKV; ++h) {
                                    for (int r = 0; r < n_rows; ++r) {
                                        const size_t slot =
                                            (size_t) ((pos0 + (int64_t) r) % (int64_t) DFlash2Drafter::kRing);
                                        const size_t row_base =
                                            ((size_t) h * (size_t) DFlash2Drafter::kRing + slot) * 128u;
                                        for (int d = 0; d < 128; ++d) {
                                            const float vr = decode_elem(pr, row_base + (size_t) d);
                                            const float vg = decode_elem(pg, row_base + (size_t) d);
                                            CHECK(std::isfinite(vr) && std::isfinite(vg),
                                                  "df2 ctx_cublas produced non-finite KV ring value");
                                            kv_ref.push_back(vr);
                                            kv_got.push_back(vg);
                                        }
                                    }
                                }
                            }
                        }
                        const double cs = cos_sim_vec(kv_got, kv_ref);
                        min_cos = std::min(min_cos, cs);
                        CHECK(cs >= 0.9995, "df2 ctx_cublas KV ring cos_sim below 0.9995");
                    };

                    for (int n_rows : {32, 64, 128, 300}) {
                        check_ctx_case(df_ref, df_got, n_rows, 0);
                    }
                    if (wq == DFlash2Drafter::WeightQuant::kQ4_0) {
                        // Multi-iteration (1024 + 76) + % kRing wraparound across slot 0 (118946 % 2064 = 1298 -> 333)
                        check_ctx_case(df_ref, df_got, 1100, 118946);
                        // Also verify transient scratch path (no warm_ctx_cublas() call -> allocates/frees per call)
                        DFlash2Drafter df_ref_trans, df_trans;
                        set_df2_ctx_cublas_for_test(0);
                        CHECK(df_ref_trans.load(df2_ctx_dir, 0, err, lopt),
                              ("df2 ctx_cublas transient ref load failed: " + err).c_str());
                        set_df2_ctx_cublas_for_test(1);
                        CHECK(df_trans.load(df2_ctx_dir, 0, err, lopt),
                              ("df2 ctx_cublas transient load failed: " + err).c_str());
                        check_ctx_case(df_ref_trans, df_trans, 128, 0);
                    }
                    std::printf("  [CUDA DF2_CTX_CUBLAS H=%d %-4s n=32(exact),64,128,300%s] min_cos=%.6f PASS\n",
                                kCtxH, qname,
                                (wq == DFlash2Drafter::WeightQuant::kQ4_0) ? ",1100@118946(wrap)+transient" : "",
                                min_cos);
                }
                cudaFree(d_big_taps);
                set_df2_ctx_cublas_for_test(-1);
            }
        }

        // (c) draft_head_screen wide parity at H=3584 and H=6656 (F32, Q4_K, Q6_K, ncols=15)
        for (int s_nin : {3584, 6656}) {
            constexpr int kSRows = 256;
            constexpr int kSCols = 15;
            constexpr int kSK = 16;
            const auto x_h = make_weights((size_t) kSCols * (size_t) s_nin, 8100u + (uint32_t) s_nin, 1.0f);
            float* d_x = nullptr;
            void* d_xq = nullptr;
            float* d_out_val = nullptr;
            int32_t* d_out_tok = nullptr;
            void* d_scr_topk = nullptr;
            void* d_scr_top1 = nullptr;
            int32_t* d_id1 = nullptr;
            float* d_lg1 = nullptr;
            float* d_pr1 = nullptr;
            CHECK(cudaMalloc((void**) &d_x, x_h.size() * sizeof(float)) == cudaSuccess, "alloc scr x");
            CHECK(cudaMalloc(&d_xq, (size_t) kSCols * kernels::native_q8_1_bytes(s_nin, 1)) == cudaSuccess,
                  "alloc scr xq");
            CHECK(cudaMalloc((void**) &d_out_val, (size_t) kSCols * kSK * sizeof(float)) == cudaSuccess,
                  "alloc scr out_val");
            CHECK(cudaMalloc((void**) &d_out_tok, (size_t) kSCols * kSK * sizeof(int32_t)) == cudaSuccess,
                  "alloc scr out_tok");
            CHECK(cudaMalloc(&d_scr_topk, draft_head_screen_topk_scratch_bytes(kSRows, kSCols)) == cudaSuccess,
                  "alloc scr topk");
            CHECK(cudaMalloc(&d_scr_top1, draft_head_screen_top1_scratch_bytes(kSRows)) == cudaSuccess,
                  "alloc scr top1");
            CHECK(cudaMalloc((void**) &d_id1, sizeof(int32_t)) == cudaSuccess, "alloc scr id1");
            CHECK(cudaMalloc((void**) &d_lg1, sizeof(float)) == cudaSuccess, "alloc scr lg1");
            CHECK(cudaMalloc((void**) &d_pr1, sizeof(float)) == cudaSuccess, "alloc scr pr1");
            CHECK(cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "copy scr x");
            kernels::native_quantize_q8_1(d_x, d_xq, s_nin * kSCols, 1, st);

            for (uint32_t stype : {0u, 12u, 14u}) {
                CHECK(draft_head_screen_supported(stype, s_nin), "draft_head_screen_supported must be true");
                std::vector<uint8_t> w_bytes;
                if (stype == 0u) {
                    const auto wf = make_weights((size_t) kSRows * (size_t) s_nin, 8200u + (uint32_t) s_nin, 0.06f);
                    w_bytes.resize(wf.size() * sizeof(float));
                    std::memcpy(w_bytes.data(), wf.data(), w_bytes.size());
                } else {
                    w_bytes = make_kquant_bytes((int) stype, kSRows, s_nin, 8300u + (uint32_t) s_nin + stype);
                }

                // Exact CPU FP32 reference logits [kSCols][kSRows]
                std::vector<float> ref_logits((size_t) kSCols * kSRows, 0.f);
                std::vector<float> row_f32;
                for (int r = 0; r < kSRows; ++r) {
                    dequant_row_cpu((int) stype, w_bytes.data(), r, s_nin, row_f32);
                    for (int c = 0; c < kSCols; ++c) {
                        const float* xc = x_h.data() + (size_t) c * (size_t) s_nin;
                        double acc = 0.0;
                        for (int k = 0; k < s_nin; ++k) acc += (double) row_f32[(size_t) k] * (double) xc[(size_t) k];
                        ref_logits[(size_t) c * kSRows + (size_t) r] = (float) acc;
                    }
                }

                void* d_w = nullptr;
                void* d_tbl = nullptr;
                CHECK(cudaMalloc(&d_w, w_bytes.size()) == cudaSuccess, "alloc scr w");
                CHECK(cudaMalloc(&d_tbl, draft_head_screen_bytes(s_nin, kSRows)) == cudaSuccess, "alloc scr tbl");
                CHECK(cudaMemcpy(d_w, w_bytes.data(), w_bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "copy scr w");

                draft_head_screen_pack(d_w, stype, s_nin, kSRows, nullptr, kSRows, d_tbl, st);
                draft_head_screen_topk(d_tbl, d_w, stype, d_xq, d_x, s_nin, kSRows, kSCols, kSK, 1.0f, nullptr,
                                       d_scr_topk, d_out_val, d_out_tok, st);
                draft_head_screen_top1(d_tbl, d_w, stype, d_xq, d_x, s_nin, kSRows, 1.0f, nullptr, d_scr_top1, d_id1,
                                       d_lg1, d_pr1, st);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync scr");

                std::vector<float> got_v((size_t) kSCols * kSK);
                std::vector<int32_t> got_t((size_t) kSCols * kSK);
                int32_t id1 = -1;
                float lg1 = 0.f, pr1 = 0.f;
                CHECK(cudaMemcpy(got_v.data(), d_out_val, got_v.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "copy out_val");
                CHECK(cudaMemcpy(got_t.data(), d_out_tok, got_t.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "copy out_tok");
                CHECK(cudaMemcpy(&id1, d_id1, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "copy id1");
                CHECK(cudaMemcpy(&lg1, d_lg1, sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "copy lg1");
                CHECK(cudaMemcpy(&pr1, d_pr1, sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "copy pr1");

                float worst_rescore = 0.f;
                for (int c = 0; c < kSCols; ++c) {
                    int ref_best = 0;
                    float ref_best_v = ref_logits[(size_t) c * kSRows];
                    for (int r = 1; r < kSRows; ++r) {
                        const float rv = ref_logits[(size_t) c * kSRows + (size_t) r];
                        if (rv > ref_best_v) {
                            ref_best_v = rv;
                            ref_best = r;
                        }
                    }
                    CHECK(got_t[(size_t) c * kSK] == ref_best,
                          "draft_head_screen_topk wide top-1 token mismatched CPU reference");
                    for (int j = 0; j < kSK; ++j) {
                        const int tok = got_t[(size_t) c * kSK + (size_t) j];
                        CHECK(tok >= 0 && tok < kSRows, "draft_head_screen_topk wide token out of range");
                        const float rv = ref_logits[(size_t) c * kSRows + (size_t) tok];
                        worst_rescore = std::max(worst_rescore, std::fabs(got_v[(size_t) c * kSK + (size_t) j] - rv));
                    }
                    if (c == 0) {
                        CHECK(id1 == ref_best && std::fabs(lg1 - ref_best_v) < 2e-3f &&
                                  std::isfinite(pr1) && pr1 > 0.f && pr1 <= 1.0001f,
                              "draft_head_screen_top1 wide mismatched CPU reference");
                    }
                }
                std::printf("  [CUDA W1-4 draft_head_screen H=%d type=%u ncols=15] top1=15/15 rescore_max=%.6f PASS\n",
                            s_nin, stype, worst_rescore);
                CHECK(worst_rescore < 2e-3f, "draft_head_screen wide exact rescore diverged from CPU reference");
                cudaFree(d_w);
                cudaFree(d_tbl);
            }
            cudaFree(d_x);
            cudaFree(d_xq);
            cudaFree(d_out_val);
            cudaFree(d_out_tok);
            cudaFree(d_scr_topk);
            cudaFree(d_scr_top1);
            cudaFree(d_id1);
            cudaFree(d_lg1);
            cudaFree(d_pr1);
        }

        // (d) E2E MuseGlimmer(H=3584) + DFlash2(B=16) with W1-3 + W1-4 ALL ON (fast_wide + df2_b16_fast + draft_screen + GPU embed)
        {
            ScopedEnvVar env_scr("STRATA_POLY_DRAFT_SCREEN", "1");
            struct ScreenReset {
                ~ScreenReset() { set_draft_head_screen_for_test(-1); }
            } scr_reset;
            set_draft_head_screen_for_test(1);
            wide_mmvq::set_fast_wide_override(1);
            set_df2_b16_fast_for_test(1);

            constexpr int kGenOpt = 20;
            Options o_base;
            o_base.model = gguf;
            o_base.max_context = 96;
            o_base.prompt_batch = 32;
            o_base.kv_format = KvFmt::kFp16;
            o_base.draft = false;
            o_base.window = 1;
            auto base = Engine::open(o_base);
            read_chunked(*base, prompt.data(), (int) prompt.size() - 1);
            base->end_read();
            base->eval(&prompt.back(), 1, true);
            std::vector<int32_t> ref_toks;
            int32_t nt = argmax_of(read_logits(*base));
            ref_toks.push_back(nt);
            for (int i = 1; i < kGenOpt; ++i) {
                base->eval(&nt, 1, true);
                nt = argmax_of(read_logits(*base));
                ref_toks.push_back(nt);
            }

            Options o_spec = o_base;
            o_spec.draft = true;
            o_spec.window = 0;  // auto -> 16
            o_spec.draft_model = df2_dir;
            {
                // Default-OFF check: df2_gpu_embed / df2_gpu_ring unset overrides must stay OFF
                // when CUDA autotune is disabled (baseline/unmeasured tier).
                ScopedCudaAutotuneOverride autotune_off(0);
                MuseGlimmer::set_df2_gpu_embed_for_test(-1);
                MuseGlimmer::set_df2_gpu_ring_for_test(-1);
                auto spec_def = Engine::open(o_spec);
                auto* mg_def = dynamic_cast<MuseGlimmer*>(spec_def.get());
                CHECK(mg_def != nullptr && mg_def->dflash2_drafter() != nullptr, "CUDA default-embed open failed");
                CHECK(!mg_def->dflash2_drafter()->uses_device_embed(),
                      "df2_gpu_embed default must keep GPU token_embd OFF when autotune=0");
                CHECK(!mg_def->has_df2_gpu_ring(),
                      "df2_gpu_ring default must keep GPU tap ring OFF when autotune=0");
            }
            struct Df2GpuFlagsGuard {
                ~Df2GpuFlagsGuard() {
                    MuseGlimmer::set_df2_gpu_embed_for_test(-1);
                    MuseGlimmer::set_df2_gpu_ring_for_test(-1);
                }
            } df2_gpu_flags_guard;
            MuseGlimmer::set_df2_gpu_embed_for_test(1);
            MuseGlimmer::set_df2_gpu_ring_for_test(1);
            auto spec = Engine::open(o_spec);
            auto* mg = dynamic_cast<MuseGlimmer*>(spec.get());
            CHECK(mg != nullptr && mg->dflash2_drafter() != nullptr, "CUDA W1-3/W1-4 E2E open failed");
            CHECK(mg->dflash2_drafter()->head_screen(), "STRATA_POLY_DRAFT_SCREEN=1 must activate on H=3584");
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (size_t(512) << 20)) {
                CHECK(mg->dflash2_drafter()->uses_device_embed(),
                      "MuseGlimmer::on_loaded() should bind GPU token_embd when STRATA_POLY_DF2_GPU_EMBED=1");
            }
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (size_t(5) << 30)) {
                CHECK(mg->has_df2_gpu_ring(),
                      "MuseGlimmer::on_loaded() should allocate GPU tap ring when STRATA_POLY_MUSE_DF2_GPU_RING=1");
                CHECK(mg->df2_ring_cap() ==
                          std::min(mg->dflash2_drafter()->config().sliding_window, DFlash2Drafter::kRing),
                      "MuseGlimmer GPU tap ring cap should clamp to sliding_window");
            }

            read_chunked(*spec, prompt.data(), (int) prompt.size() - 1);
            spec->end_read();
            spec->eval(&prompt.back(), 1, true);
            std::vector<int32_t> got_toks;
            int32_t cur = argmax_of(read_logits(*spec));
            got_toks.push_back(cur);
            int rounds = 0;
            while ((int) got_toks.size() < kGenOpt) {
                float p0 = 0.f;
                const int32_t d0 = spec->draft(cur, 0, &p0);
                const int nd = spec->block_drafts();
                CHECK(nd == 15, "expected 15 drafts in CUDA W1-3/W1-4 E2E");
                int32_t win[16] = {};
                win[0] = cur;
                win[1] = d0;
                for (int i = 1; i < nd; ++i) win[1 + i] = spec->block_token(i);
                const int m = 1 + nd;
                spec->eval_picks(/*keep_logits=*/false);
                spec->window(win, m);
                int kept = 0;
                for (int i = 0; i < m; ++i) {
                    const int32_t pred = spec->picked(i);
                    ++kept;
                    if (i < nd && pred == win[1 + i]) {
                        got_toks.push_back(pred);
                        if ((int) got_toks.size() >= kGenOpt) break;
                    } else {
                        got_toks.push_back(pred);
                        break;
                    }
                }
                spec->keep(kept);
                cur = got_toks.back();
                ++rounds;
            }
            got_toks.resize(ref_toks.size());
            CHECK(got_toks == ref_toks, "CUDA W1-3+W1-4 E2E decode diverged from baseline");
            std::printf("  [CUDA W1-3+W1-4 E2E H=3584 B=16 screen=%d gpu_emb=%d] %d/%d lossless parity PASS (%d rounds)\n",
                        mg->dflash2_drafter()->head_screen() ? 1 : 0,
                        mg->dflash2_drafter()->uses_device_embed() ? 1 : 0, kGenOpt, kGenOpt, rounds);
            wide_mmvq::set_fast_wide_override(-1);
            set_df2_b16_fast_for_test(-1);
        }
    }
#else
    std::printf("[CUDA W1/W2] SKIP (non-CUDA build)\n");
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_cuda_w1_test", test_cuda_w1);
}
