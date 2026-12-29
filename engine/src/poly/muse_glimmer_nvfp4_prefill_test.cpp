// src/poly/muse_glimmer_nvfp4_prefill_test.cpp - CUDA Blackwell dynamic NVFP4 prefill & fused Muse prefill kernels:
//   - nvfp4_prefill::run (Q4_K, Q5_K, Q6_K, Q8_0, rows=256/300, SameX reuse)
//   - nvfp4_prefill::run_swiglu_down & run_ffn_swiglu & release_scratch()
//   - Fused muse_post_add_pre_rms_norm_nvfp4 & add_rms_norm_nvfp4 bit-exact parity
//   - nvfp4_prefill::preallocate() exact per-projection sizing, guards, keep_scratch rollback
//   - fast_head_norm_rope parity & cuda_embed_gather + E2E GPU embed_gather
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "cuda_hw_topo.hpp"
#include "muse_kernels.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "vram_physical.hpp"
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

void test_cuda_nvfp4_prefill([[maybe_unused]] const std::string& tmp) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    std::printf("[CUDA 7E/7H] Dynamic NVFP4 prefill, fused norm->NVFP4, preallocate, fast head_norm_rope, embed_gather...\n");
    constexpr int H = WideB16Fixture::H;
    constexpr int V = WideB16Fixture::V;
    MuseSpec sp;
    sp.n_layer = 2;
    sp.n_embd = H;
    sp.n_ff = WideB16Fixture::I;
    sp.n_head = 16;
    sp.n_kv = 2;
    sp.head_dim = 128;
    sp.n_rot = 128;
    sp.n_vocab = V;
    sp.window = 8;
    sp.swa_pattern = {1, 0};
    sp.q8_weights = true;
    const std::string gguf = join_path(tmp, "muse_nvfp4_prefill_h3584.gguf");
    write_muse_gguf(gguf, generate_muse_weights(sp, 9201u));

    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "create CUDA 7E/7H test stream");
    struct StreamGuard {
        cudaStream_t s;
        ~StreamGuard() {
            if (s) {
                (void) cudaStreamSynchronize(s);
                (void) cudaStreamDestroy(s);
            }
            set_fast_head_norm_rope_for_test(-1);
        }
    } st_guard{st};

    // 7E/7H.2/7H.2b/7H.3/7H.4
    {
        if (!nvfp4_prefill::device_supported()) {
            std::printf("  [CUDA 7E nvfp4_prefill] SKIP (non-Blackwell GPU or cuBLASLt < 12.8)\n");
        } else {
            struct Nvfp4Guard {
                cudaStream_t s;
                ~Nvfp4Guard() {
                    if (s) (void) cudaStreamSynchronize(s);
                    nvfp4_prefill::set_keep_scratch_override(-1);
                    nvfp4_prefill::set_fuse_norm_override(-1);
                    nvfp4_prefill::set_nvfp4_override(-1);
                    nvfp4_prefill::release_all();
                }
            } nvfp4_guard{st};

            nvfp4_prefill::set_nvfp4_override(0);
            CHECK(!nvfp4_prefill::enabled() && !nvfp4_prefill::takes(12, 512, 256, 256),
                  "nvfp4_prefill override=0 must disable takes()");
            nvfp4_prefill::set_nvfp4_override(1);
            CHECK(nvfp4_prefill::enabled() && nvfp4_prefill::nvfp4_mode() == 1,
                  "nvfp4_prefill override=1 must enable on sm_120+");
            nvfp4_prefill::warm(st);
            nvfp4_prefill::warm(st);  // idempotent second warm must be a fast no-op
            CHECK(cudaGetLastError() == cudaSuccess, "nvfp4_prefill::warm error");
            CHECK(!nvfp4_prefill::takes(12, 512, 256, 128), "nvfp4_prefill must reject rows < 256 at default min_rows");
            CHECK(!nvfp4_prefill::takes(12, 384, 256, 256), "nvfp4_prefill must reject n_in % 256 != 0");
            CHECK(!nvfp4_prefill::takes(12, 512, 192, 256), "nvfp4_prefill must reject n_out % 128 != 0");

            auto cos_sim_f32 = [](const std::vector<float>& got, const std::vector<float>& ref) -> double {
                double dot = 0.0, ng = 0.0, nr = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double g = (double) got[i], r = (double) ref[i];
                    if (!std::isfinite(g)) return 0.0;
                    dot += g * r;
                    ng += g * g;
                    nr += r * r;
                }
                return (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
            };

            constexpr int kK = 512;
            constexpr int kN = 256;
            constexpr int kMaxRows = 300;
            constexpr int kGuardElems = 32;
            constexpr float kSentinel = 12345.25f;

            const auto x_h = make_weights((size_t) kMaxRows * kK, 9101u, 1.0f);
            const auto g_h = make_weights((size_t) kMaxRows * kK, 9102u, 1.2f);
            const auto u_h = make_weights((size_t) kMaxRows * kK, 9103u, 1.2f);
            float *d_x = nullptr, *d_g = nullptr, *d_u = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
            const size_t y_alloc_elems = (size_t) kMaxRows * kN + kGuardElems;
            CHECK(cudaMalloc((void**) &d_x, x_h.size() * sizeof(float)) == cudaSuccess, "alloc mx x");
            CHECK(cudaMalloc((void**) &d_g, g_h.size() * sizeof(float)) == cudaSuccess, "alloc mx g");
            CHECK(cudaMalloc((void**) &d_u, u_h.size() * sizeof(float)) == cudaSuccess, "alloc mx u");
            CHECK(cudaMalloc((void**) &d_y1, y_alloc_elems * sizeof(float)) == cudaSuccess, "alloc mx y1");
            CHECK(cudaMalloc((void**) &d_y2, y_alloc_elems * sizeof(float)) == cudaSuccess, "alloc mx y2");
            CHECK(cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cp mx x");
            CHECK(cudaMemcpy(d_g, g_h.data(), g_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cp mx g");
            CHECK(cudaMemcpy(d_u, u_h.data(), u_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cp mx u");

            const std::vector<float> sentinel_init(y_alloc_elems, kSentinel);
            uint64_t next_ep = 100u;

            {
                constexpr int nv_mode = 1;
                    // (5a) Q4_K, Q5_K, Q6_K, Q8_0 via run() + SameX + odd-row zero-tail path
                    for (int qtype : {12, 13, 14, 8}) {
                        const auto w1_b = make_kquant_bytes(qtype, kN, kK, 9500u + (uint32_t) (nv_mode * 32 + qtype));
                        const auto w2_b = make_kquant_bytes(qtype, kN, kK, 9600u + (uint32_t) (nv_mode * 32 + qtype));
                        void *d_w1 = nullptr, *d_w2 = nullptr;
                        CHECK(cudaMalloc(&d_w1, w1_b.size()) == cudaSuccess &&
                                  cudaMalloc(&d_w2, w2_b.size()) == cudaSuccess,
                              "alloc nv4 w");
                        CHECK(cudaMemcpy(d_w1, w1_b.data(), w1_b.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                                  cudaMemcpy(d_w2, w2_b.data(), w2_b.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                              "cp nv4 w");

                        std::vector<float> w1_f32((size_t) kN * kK), w2_f32((size_t) kN * kK), rtmp;
                        for (int n = 0; n < kN; ++n) {
                            dequant_row_cpu(qtype, w1_b.data(), n, kK, rtmp);
                            std::memcpy(w1_f32.data() + (size_t) n * kK, rtmp.data(), kK * sizeof(float));
                            dequant_row_cpu(qtype, w2_b.data(), n, kK, rtmp);
                            std::memcpy(w2_f32.data() + (size_t) n * kK, rtmp.data(), kK * sizeof(float));
                        }

                        double worst_cos = 1.0;
                        for (int rows : {256, 300}) {
                            CHECK(cudaMemcpy(d_y1, sentinel_init.data(), y_alloc_elems * sizeof(float),
                                             cudaMemcpyHostToDevice) == cudaSuccess, "init nv4 y1");
                            CHECK(cudaMemcpy(d_y2, sentinel_init.data(), y_alloc_elems * sizeof(float),
                                             cudaMemcpyHostToDevice) == cudaSuccess, "init nv4 y2");

                            const uint64_t ep = next_ep++;
                            CHECK(nvfp4_prefill::run(qtype, d_w1, d_x, d_y1, kK, kN, rows, st, ep, 1.0f),
                                  "nvfp4 run(W1) failed");
                            CHECK(nvfp4_prefill::run(qtype, d_w2, d_x, d_y2, kK, kN, rows, st, ep, 0.75f),
                                  "nvfp4 run(W2 SameX hit) failed");
                            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync nv4 run");

                            const size_t cnt = (size_t) rows * kN;
                            std::vector<float> hy1(cnt + kGuardElems), hy2(cnt + kGuardElems);
                            CHECK(cudaMemcpy(hy1.data(), d_y1, (cnt + kGuardElems) * sizeof(float),
                                             cudaMemcpyDeviceToHost) == cudaSuccess &&
                                      cudaMemcpy(hy2.data(), d_y2, (cnt + kGuardElems) * sizeof(float),
                                                 cudaMemcpyDeviceToHost) == cudaSuccess,
                                  "read nv4 y");
                            for (int g = 0; g < kGuardElems; ++g) {
                                CHECK(hy1[cnt + (size_t) g] == kSentinel && hy2[cnt + (size_t) g] == kSentinel,
                                      "nvfp4 run wrote past rows*n_out boundary!");
                            }
                            hy1.resize(cnt);
                            hy2.resize(cnt);

                            std::vector<float> ref1(cnt), ref2(cnt);
                            for (int m = 0; m < rows; ++m) {
                                const float* xm = x_h.data() + (size_t) m * kK;
                                for (int n = 0; n < kN; ++n) {
                                    const float* wn1 = w1_f32.data() + (size_t) n * kK;
                                    const float* wn2 = w2_f32.data() + (size_t) n * kK;
                                    double a1 = 0.0, a2 = 0.0;
                                    for (int k = 0; k < kK; ++k) {
                                        a1 += (double) xm[k] * (double) wn1[k];
                                        a2 += (double) xm[k] * (double) wn2[k];
                                    }
                                    ref1[(size_t) m * kN + (size_t) n] = (float) a1;
                                    ref2[(size_t) m * kN + (size_t) n] = (float) (a2 * 0.75);
                                }
                            }
                            const double c1 = cos_sim_f32(hy1, ref1);
                            const double c2 = cos_sim_f32(hy2, ref2);
                            worst_cos = std::min({worst_cos, c1, c2});
                            CHECK(c1 >= 0.985 && c2 >= 0.985, "nvfp4 run cos_sim below 0.985");
                        }
                        std::printf("  [CUDA 7E nvfp4(mode=%d)::run type=%2d rows=256,300 SameX] min_cos=%.6f PASS\n",
                                    nv_mode, qtype, worst_cos);

                        // (5b) run_swiglu_down on Q4_K and Q6_K (mode 1 = NVFP4)
                        if (qtype == 12 || qtype == 14) {
                            double sw_worst = 1.0;
                            for (int rows : {256, 300}) {
                                CHECK(cudaMemcpy(d_y1, sentinel_init.data(), y_alloc_elems * sizeof(float),
                                                 cudaMemcpyHostToDevice) == cudaSuccess, "init nv4 sw");
                                CHECK(nvfp4_prefill::run_swiglu_down(qtype, d_w1, d_g, d_u, d_y1, kK, kN, rows, st, 1.25f),
                                      "nvfp4 run_swiglu_down failed");
                                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync nv4 sw");

                                const size_t cnt = (size_t) rows * kN;
                                std::vector<float> hy(cnt + kGuardElems);
                                CHECK(cudaMemcpy(hy.data(), d_y1, (cnt + kGuardElems) * sizeof(float),
                                                 cudaMemcpyDeviceToHost) == cudaSuccess, "read nv4 sw");
                                for (int g = 0; g < kGuardElems; ++g) {
                                    CHECK(hy[cnt + (size_t) g] == kSentinel,
                                          "nvfp4 run_swiglu_down wrote past rows*n_out boundary!");
                                }
                                hy.resize(cnt);

                                std::vector<float> ref_sw(cnt), h_row(kK);
                                for (int m = 0; m < rows; ++m) {
                                    const float* gm = g_h.data() + (size_t) m * kK;
                                    const float* um = u_h.data() + (size_t) m * kK;
                                    for (int k = 0; k < kK; ++k) {
                                        const float gv = gm[k];
                                        h_row[(size_t) k] = (gv / (1.0f + std::exp(-gv))) * um[k];
                                    }
                                    for (int n = 0; n < kN; ++n) {
                                        const float* wn = w1_f32.data() + (size_t) n * kK;
                                        double acc = 0.0;
                                        for (int k = 0; k < kK; ++k) acc += (double) h_row[(size_t) k] * (double) wn[k];
                                        ref_sw[(size_t) m * kN + (size_t) n] = (float) (acc * 1.25);
                                    }
                                }
                                const double cs = cos_sim_f32(hy, ref_sw);
                                sw_worst = std::min(sw_worst, cs);
                                CHECK(cs >= 0.985, "nvfp4 run_swiglu_down cos_sim below 0.985");
                            }
                            std::printf("  [CUDA 7E nvfp4(mode=%d)::run_swiglu_down type=%2d rows=256,300] min_cos=%.6f PASS\n",
                                        nv_mode, qtype, sw_worst);
                        }

                        // (5c) release_scratch() + post-release run() on Q4_K
                        if (qtype == 12) {
                            nvfp4_prefill::release_scratch();
                            const uint64_t post_ep = next_ep++;
                            CHECK(nvfp4_prefill::run(qtype, d_w1, d_x, d_y1, kK, kN, 256, st, post_ep, 1.0f),
                                  "nvfp4 run post-release failed");
                            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync nv4 post-release");

                            const size_t cnt = (size_t) 256 * kN;
                            std::vector<float> hy_nv(cnt), ref(cnt);
                            CHECK(cudaMemcpy(hy_nv.data(), d_y1, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                                  "read nv4 post-release");
                            for (int m = 0; m < 256; ++m) {
                                const float* xm = x_h.data() + (size_t) m * kK;
                                for (int n = 0; n < kN; ++n) {
                                    const float* wn = w1_f32.data() + (size_t) n * kK;
                                    double acc = 0.0;
                                    for (int k = 0; k < kK; ++k) acc += (double) xm[k] * (double) wn[k];
                                    ref[(size_t) m * kN + (size_t) n] = (float) acc;
                                }
                            }
                            const double c_nv = cos_sim_f32(hy_nv, ref);
                            CHECK(c_nv >= 0.985, "nvfp4 post-release run accuracy below 0.985");
                            std::printf("  [CUDA 7E nvfp4::release+post_run] nv4_cos=%.6f PASS\n", c_nv);
                        }

                        cudaFree(d_w1);
                        cudaFree(d_w2);
                    }

                    // (5d) Fused run_ffn_swiglu on Q4_K at rows=256 and rows=300
                    {
                        constexpr int kFfnIn  = 512;
                        constexpr int kFfnMid = 512;
                        constexpr int kFfnOut = 256;
                        const float g_sc = 0.85f, u_sc = 1.15f, d_sc = 0.90f;
                        const auto wg_b = make_kquant_bytes(12, kFfnMid, kFfnIn,  9701u + (uint32_t) nv_mode);
                        const auto wu_b = make_kquant_bytes(12, kFfnMid, kFfnIn,  9702u + (uint32_t) nv_mode);
                        const auto wd_b = make_kquant_bytes(12, kFfnOut, kFfnMid, 9703u + (uint32_t) nv_mode);

                        std::vector<float> wg_f((size_t) kFfnMid * kFfnIn), wu_f((size_t) kFfnMid * kFfnIn),
                                           wd_f((size_t) kFfnOut * kFfnMid), rtmp;
                        for (int r = 0; r < kFfnMid; ++r) {
                            dequant_row_cpu(12, wg_b.data(), r, kFfnIn, rtmp);
                            std::memcpy(wg_f.data() + (size_t) r * kFfnIn, rtmp.data(), kFfnIn * sizeof(float));
                            dequant_row_cpu(12, wu_b.data(), r, kFfnIn, rtmp);
                            std::memcpy(wu_f.data() + (size_t) r * kFfnIn, rtmp.data(), kFfnIn * sizeof(float));
                        }
                        for (int r = 0; r < kFfnOut; ++r) {
                            dequant_row_cpu(12, wd_b.data(), r, kFfnMid, rtmp);
                            std::memcpy(wd_f.data() + (size_t) r * kFfnMid, rtmp.data(), kFfnMid * sizeof(float));
                        }

                        void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
                        void *d_gs = nullptr, *d_us = nullptr;
                        const size_t gu_scratch_bytes = (size_t) kMaxRows * kFfnMid * sizeof(float);
                        CHECK(cudaMalloc(&d_wg, wg_b.size()) == cudaSuccess &&
                                  cudaMalloc(&d_wu, wu_b.size()) == cudaSuccess &&
                                  cudaMalloc(&d_wd, wd_b.size()) == cudaSuccess &&
                                  cudaMalloc(&d_gs, gu_scratch_bytes) == cudaSuccess &&
                                  cudaMalloc(&d_us, gu_scratch_bytes) == cudaSuccess,
                              "alloc nv4 ffn");
                        CHECK(cudaMemcpy(d_wg, wg_b.data(), wg_b.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                                  cudaMemcpy(d_wu, wu_b.data(), wu_b.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                                  cudaMemcpy(d_wd, wd_b.data(), wd_b.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                              "cp nv4 ffn");

                        double ffn_worst = 1.0;
                        for (int rows : {256, 300}) {
                            CHECK(cudaMemcpy(d_y1, sentinel_init.data(), y_alloc_elems * sizeof(float),
                                             cudaMemcpyHostToDevice) == cudaSuccess, "init nv4 ffn y");
                            const uint64_t ep = next_ep++;
                            CHECK(nvfp4_prefill::run_ffn_swiglu(
                                      12, d_wg, g_sc, 12, d_wu, u_sc, 12, d_wd, d_sc,
                                      d_x, d_gs, gu_scratch_bytes, d_us, gu_scratch_bytes, d_y1,
                                      kFfnIn, kFfnMid, kFfnOut, rows, st, ep),
                                  "nvfp4 run_ffn_swiglu failed");
                            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync nv4 ffn");

                            const size_t cnt = (size_t) rows * kFfnOut;
                            std::vector<float> hy(cnt + kGuardElems);
                            CHECK(cudaMemcpy(hy.data(), d_y1, (cnt + kGuardElems) * sizeof(float),
                                             cudaMemcpyDeviceToHost) == cudaSuccess, "read nv4 ffn y");
                            for (int g = 0; g < kGuardElems; ++g) {
                                CHECK(hy[cnt + (size_t) g] == kSentinel,
                                      "nvfp4 run_ffn_swiglu wrote past rows*n_out boundary!");
                            }
                            hy.resize(cnt);

                            std::vector<float> ref_ffn(cnt), h_row(kFfnMid);
                            for (int m = 0; m < rows; ++m) {
                                const float* xm = x_h.data() + (size_t) m * kFfnIn;
                                for (int j = 0; j < kFfnMid; ++j) {
                                    const float* wgj = wg_f.data() + (size_t) j * kFfnIn;
                                    const float* wuj = wu_f.data() + (size_t) j * kFfnIn;
                                    double ag = 0.0, au = 0.0;
                                    for (int k = 0; k < kFfnIn; ++k) {
                                        ag += (double) xm[k] * (double) wgj[k];
                                        au += (double) xm[k] * (double) wuj[k];
                                    }
                                    const float gv = (float) (ag * g_sc);
                                    const float uv = (float) (au * u_sc);
                                    h_row[(size_t) j] = (gv / (1.0f + std::exp(-gv))) * uv;
                                }
                                for (int n = 0; n < kFfnOut; ++n) {
                                    const float* wdn = wd_f.data() + (size_t) n * kFfnMid;
                                    double acc = 0.0;
                                    for (int j = 0; j < kFfnMid; ++j) acc += (double) h_row[(size_t) j] * (double) wdn[j];
                                    ref_ffn[(size_t) m * kFfnOut + (size_t) n] = (float) (acc * d_sc);
                                }
                            }
                            const double cs = cos_sim_f32(hy, ref_ffn);
                            ffn_worst = std::min(ffn_worst, cs);
                            constexpr double min_ffn_cos = 0.960;
                            if (cs < min_ffn_cos) {
                                std::fprintf(stderr,
                                             "nvfp4(mode=%d)::run_ffn_swiglu rows=%d cos=%.6f < %.3f\n",
                                             nv_mode, rows, cs, min_ffn_cos);
                            }
                            CHECK(cs >= min_ffn_cos, "nvfp4 run_ffn_swiglu cos_sim below threshold");
                        }
                        std::printf("  [CUDA 7E nvfp4(mode=%d)::run_ffn_swiglu Q4_K rows=256,300] min_cos=%.6f PASS\n",
                                    nv_mode, ffn_worst);
                        cudaFree(d_wg);
                        cudaFree(d_wu);
                        cudaFree(d_wd);
                        cudaFree(d_gs);
                        cudaFree(d_us);
                    }
            }

            // 7H.2: Fused muse_post_add_pre_rms_norm_nvfp4 & add_rms_norm_nvfp4 bit-exact parity (H=6656, rows=256,300)
            {
                int dev = 0;
                CHECK(cudaGetDevice(&dev) == cudaSuccess, "7H.2 cudaGetDevice");
                                nvfp4_prefill::set_nvfp4_override(1);
                
                constexpr int kH = 6656;
                constexpr int kOutN = 256;
                constexpr int kMaxR = 300;
                CHECK(nvfp4_prefill::can_fuse_norm_nvfp4(12u, 256, kH, kOutN),
                      "7H.2 can_fuse_norm_nvfp4 must accept Q4_K H=6656");
                CHECK(!nvfp4_prefill::can_fuse_norm_nvfp4(1u, 256, kH, kOutN),
                      "7H.2 can_fuse_norm_nvfp4 must reject F16");

                std::vector<float> h_yin((size_t) kMaxR * kH), h_r0((size_t) kMaxR * kH);
                std::vector<float> h_wp(kH), h_wr(kH);
                std::vector<float> h_poison((size_t) kMaxR * kH, std::numeric_limits<float>::quiet_NaN());
                uint32_t rng_n = 0x71A2B3C4u;
                auto rnd_n = [&]() -> float {
                    rng_n = rng_n * 1664525u + 1013904223u;
                    return ((float) (rng_n >> 8) / 16777216.0f - 0.5f) * 2.4f;
                };
                for (float& v : h_yin) v = rnd_n();
                for (float& v : h_r0)  v = rnd_n();
                for (float& v : h_wp)  v = 0.7f + 0.6f * std::fabs(rnd_n());
                for (float& v : h_wr)  v = 0.7f + 0.6f * std::fabs(rnd_n());

                const auto w_b = make_kquant_bytes(12, kOutN, kH, 9855u);
                float *d_yin = nullptr, *d_wp = nullptr, *d_wr = nullptr;
                float *d_r_ref = nullptr, *d_r_fus = nullptr, *d_xn_ref = nullptr, *d_x_poison = nullptr;
                float *d_out_ref = nullptr, *d_out_fus = nullptr;
                void* d_w = nullptr;
                const size_t rh_bytes = (size_t) kMaxR * kH * sizeof(float);
                const size_t out_bytes = (size_t) kMaxR * kOutN * sizeof(float);
                CHECK(cudaMalloc(&d_yin, rh_bytes) == cudaSuccess &&
                          cudaMalloc(&d_wp, kH * sizeof(float)) == cudaSuccess &&
                          cudaMalloc(&d_wr, kH * sizeof(float)) == cudaSuccess &&
                          cudaMalloc(&d_r_ref, rh_bytes) == cudaSuccess &&
                          cudaMalloc(&d_r_fus, rh_bytes) == cudaSuccess &&
                          cudaMalloc(&d_xn_ref, rh_bytes) == cudaSuccess &&
                          cudaMalloc(&d_x_poison, rh_bytes) == cudaSuccess &&
                          cudaMalloc(&d_out_ref, out_bytes) == cudaSuccess &&
                          cudaMalloc(&d_out_fus, out_bytes) == cudaSuccess &&
                          cudaMalloc(&d_w, w_b.size()) == cudaSuccess,
                      "7H.2 alloc");
                CHECK(cudaMemcpy(d_yin, h_yin.data(), rh_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_wp, h_wp.data(), kH * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_wr, h_wr.data(), kH * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_x_poison, h_poison.data(), rh_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_w, w_b.data(), w_b.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "7H.2 h2d");

                for (int rows : {256, 300}) {
                    const int rows_pad16 = (rows + 15) & ~15;
                    const int rows_pad128 = (rows + 127) & ~127;
                    const size_t fp4_bytes = (size_t) rows_pad16 * (size_t) (kH / 2);
                    const size_t r_cnt = (size_t) rows * kH;
                    const size_t o_cnt = (size_t) rows * kOutN;

                    // (a) muse_post_add_pre_rms_norm_nvfp4_launch vs muse_post_add_pre_rms_norm_f32 + quant_f32_to_nvfp4
                    CHECK(cudaMemcpy(d_r_ref, h_r0.data(), r_cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(d_r_fus, h_r0.data(), r_cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                          "7H.2 init r post+pre");
                    muse_post_add_pre_rms_norm_f32(d_yin, d_wp, 1e-8f, d_r_ref, d_wr, 1e-5f, d_xn_ref, kH, rows, st);
                    CHECK(nvfp4_prefill::run(12, d_w, d_xn_ref, d_out_ref, kH, kOutN, rows, st, next_ep++, 1.0f),
                          "7H.2 ref gemm failed");
                    uint8_t *p_fp4 = nullptr, *p_sf = nullptr;
                    int k_sc_pad = 0;
                    CHECK(nvfp4_prefill::prepare_external_x_nvfp4(dev, rows, kH, 256.0f, &p_fp4, &p_sf, &k_sc_pad, st),
                          "7H.2 prepare_external_x ref");
                    const size_t sf_bytes = (size_t) rows_pad128 * (size_t) k_sc_pad;
                    std::vector<uint8_t> ref_fp4(fp4_bytes), ref_sf(sf_bytes), fus_fp4(fp4_bytes), fus_sf(sf_bytes);
                    std::vector<float> r_ref(r_cnt), r_fus(r_cnt), out_ref(o_cnt), out_fus(o_cnt);
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                              cudaMemcpy(ref_fp4.data(), p_fp4, fp4_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(ref_sf.data(), p_sf, sf_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(r_ref.data(), d_r_ref, r_cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(out_ref.data(), d_out_ref, o_cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                          "7H.2 read ref");

                    const uint64_t ep_fus = next_ep++;
                    CHECK(nvfp4_prefill::muse_post_add_pre_rms_norm_nvfp4_launch(
                              dev, d_yin, d_wp, 1e-8f, d_r_fus, d_wr, 1e-5f, d_x_poison, kH, rows, 256.0f, ep_fus, st),
                          "7H.2 muse_post_add_pre_rms_norm_nvfp4_launch failed");
                    // Pass NaN-poisoned d_x_poison to prove SameX hits fused NVFP4 scratch without reading FP32 xn!
                    CHECK(nvfp4_prefill::run(12, d_w, d_x_poison, d_out_fus, kH, kOutN, rows, st, ep_fus, 1.0f),
                          "7H.2 fused gemm failed");
                    CHECK(nvfp4_prefill::prepare_external_x_nvfp4(dev, rows, kH, 256.0f, &p_fp4, &p_sf, &k_sc_pad, st),
                          "7H.2 prepare_external_x fus");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                              cudaMemcpy(fus_fp4.data(), p_fp4, fp4_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(fus_sf.data(), p_sf, sf_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(r_fus.data(), d_r_fus, r_cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(out_fus.data(), d_out_fus, o_cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                          "7H.2 read fus");

                    const float r_diff = max_abs_diff_f32(r_fus, r_ref);
                    const float o_diff = max_abs_diff_f32(out_fus, out_ref);
                    CHECK(r_diff <= 1e-6f, "7H.2 fused norm->nvfp4 r_ max_abs exceeded 1e-6");
                    CHECK(std::memcmp(fus_fp4.data(), ref_fp4.data(), fp4_bytes) == 0,
                          "7H.2 fused norm->nvfp4 x_fp4 not 100% byte-identical");
                    CHECK(std::memcmp(fus_sf.data(), ref_sf.data(), sf_bytes) == 0,
                          "7H.2 fused norm->nvfp4 x_sf not 100% byte-identical");
                    CHECK(o_diff == 0.0f, "7H.2 fused norm->nvfp4 SameX GEMM not 0-ULP identical");

                    // (b) add_rms_norm_nvfp4_launch (with add != nullptr and add == nullptr)
                    for (bool with_add : {false, true}) {
                        CHECK(cudaMemcpy(d_r_ref, h_r0.data(), r_cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                                  cudaMemcpy(d_r_fus, h_r0.data(), r_cnt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                              "7H.2 init r add_norm");
                        add_rms_norm_f32(d_r_ref, with_add ? d_yin : nullptr, d_wr, d_xn_ref, kH, rows, 1e-5f, st);
                        CHECK(nvfp4_prefill::run(12, d_w, d_xn_ref, d_out_ref, kH, kOutN, rows, st, next_ep++, 1.0f),
                              "7H.2 add_norm ref gemm");
                        CHECK(nvfp4_prefill::prepare_external_x_nvfp4(dev, rows, kH, 256.0f, &p_fp4, &p_sf, &k_sc_pad, st),
                              "7H.2 add_norm prep ref");
                        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                                  cudaMemcpy(ref_fp4.data(), p_fp4, fp4_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(ref_sf.data(), p_sf, sf_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(r_ref.data(), d_r_ref, r_cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(out_ref.data(), d_out_ref, o_cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                              "7H.2 add_norm read ref");

                        const uint64_t ep_an = next_ep++;
                        CHECK(nvfp4_prefill::add_rms_norm_nvfp4_launch(
                                  dev, d_r_fus, with_add ? d_yin : nullptr, d_wr, 1e-5f, d_x_poison, kH, rows, 256.0f, ep_an, st),
                              "7H.2 add_rms_norm_nvfp4_launch failed");
                        CHECK(nvfp4_prefill::run(12, d_w, d_x_poison, d_out_fus, kH, kOutN, rows, st, ep_an, 1.0f),
                              "7H.2 add_norm fus gemm");
                        CHECK(nvfp4_prefill::prepare_external_x_nvfp4(dev, rows, kH, 256.0f, &p_fp4, &p_sf, &k_sc_pad, st),
                              "7H.2 add_norm prep fus");
                        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                                  cudaMemcpy(fus_fp4.data(), p_fp4, fp4_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(fus_sf.data(), p_sf, sf_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(r_fus.data(), d_r_fus, r_cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(out_fus.data(), d_out_fus, o_cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                              "7H.2 add_norm read fus");

                        CHECK(max_abs_diff_f32(r_fus, r_ref) <= 1e-6f &&
                                  std::memcmp(fus_fp4.data(), ref_fp4.data(), fp4_bytes) == 0 &&
                                  std::memcmp(fus_sf.data(), ref_sf.data(), sf_bytes) == 0 &&
                                  max_abs_diff_f32(out_fus, out_ref) == 0.0f,
                              "7H.2 add_rms_norm_nvfp4_launch not bit-exact");
                    }
                    std::printf("  [CUDA 7H.2 fused norm->nvfp4 H=%d rows=%d] r_diff=%.2e fp4=0B sf=0B gemm_diff=%.2e PASS\n",
                                kH, rows, r_diff, o_diff);
                }

                cudaFree(d_yin);
                cudaFree(d_wp);
                cudaFree(d_wr);
                cudaFree(d_r_ref);
                cudaFree(d_r_fus);
                cudaFree(d_xn_ref);
                cudaFree(d_x_poison);
                cudaFree(d_out_ref);
                cudaFree(d_out_fus);
                cudaFree(d_w);
                            }

            // 7H.2b: nvfp4_prefill::preallocate() exact per-projection sizing, invalid/overflow guards,
            //        idempotency, keep_scratch_enabled() tier default & AUTOTUNE=0 rollback
            {
                int dev = 0;
                CHECK(cudaGetDevice(&dev) == cudaSuccess, "7H.2b get device");
                nvfp4_prefill::release_all(dev);
                CHECK(nvfp4_prefill::scratch_bytes(dev) == 0, "7H.2b initial scratch_bytes must be 0");

                                nvfp4_prefill::set_nvfp4_override(1);
                nvfp4_prefill::set_keep_scratch_override(-1);

                // Invalid / overflow dimensions must fail cleanly with zero allocations
                const nvfp4_prefill::PreallocProj valid_proj{1024, 1024, true};
                const nvfp4_prefill::PreallocProj bad_in{(1 << 20) + 1, 1024, true};
                const nvfp4_prefill::PreallocProj bad_out{1024, (1 << 20) + 1, true};
                CHECK(!nvfp4_prefill::preallocate(512, nullptr, 1, st), "7H.2b null projs must fail");
                CHECK(!nvfp4_prefill::preallocate(512, &valid_proj, 0, st), "7H.2b zero projs must fail");
                CHECK(!nvfp4_prefill::preallocate(0, 1024, 1024, st), "7H.2b zero rows must fail");
                CHECK(!nvfp4_prefill::preallocate(-1, 1024, 1024, st), "7H.2b negative rows must fail");
                CHECK(!nvfp4_prefill::preallocate((1 << 20) + 1, 1024, 1024, st), "7H.2b huge rows must fail");
                CHECK(!nvfp4_prefill::preallocate(512, &bad_in, 1, st), "7H.2b huge n_in must fail");
                CHECK(!nvfp4_prefill::preallocate(512, &bad_out, 1, st), "7H.2b huge n_out must fail");
                CHECK(nvfp4_prefill::scratch_bytes(dev) == 0,
                      "7H.2b failed preallocate calls must leave scratch_bytes == 0");

                // Exact per-projection sizing avoids the naive (max_ff, max_ff) cross-product 2x over-allocation
                const nvfp4_prefill::PreallocProj muse_projs[] = {
                    {6656, 10240, true},   // QKV
                    {8192, 6656,  true},   // O
                    {6656, 19968, false},  // FFN gate/up (uses caller g_/u_, no y_bf16)
                    {19968, 6656, true},   // FFN down
                };
                CHECK(nvfp4_prefill::preallocate(1024, muse_projs, 4, st),
                      "7H.2b exact per-projection preallocate failed");
                const size_t sb_exact = nvfp4_prefill::scratch_bytes(dev);
                nvfp4_prefill::release_all(dev);
                CHECK(nvfp4_prefill::preallocate(1024, 19968, 19968, st),
                      "7H.2b cross-product preallocate failed");
                const size_t sb_cross = nvfp4_prefill::scratch_bytes(dev);
                CHECK(sb_exact > 0 && sb_cross > 0 && sb_exact * 2 < sb_cross,
                      "7H.2b exact per-projection sizing must avoid 2x cross-product over-allocation");
                nvfp4_prefill::release_all(dev);

                CHECK(nvfp4_prefill::preallocate(512, 1024, 1024, st), "7H.2b preallocate(512,1024,1024) failed");
                const size_t sb1 = nvfp4_prefill::scratch_bytes(dev);
                CHECK(sb1 > 0, "7H.2b scratch_bytes after preallocate must be > 0");
                // Idempotent repeat + smaller shape must not reallocate or shrink
                CHECK(nvfp4_prefill::preallocate(512, 1024, 1024, st), "7H.2b idempotent preallocate failed");
                CHECK(nvfp4_prefill::scratch_bytes(dev) == sb1, "7H.2b idempotent preallocate changed scratch_bytes");
                CHECK(nvfp4_prefill::preallocate(256, 512, 512, st), "7H.2b smaller preallocate failed");
                CHECK(nvfp4_prefill::scratch_bytes(dev) == sb1, "7H.2b smaller preallocate must keep high-water scratch");

                const auto prev_defaults = cuda_detail::active_cuda_tier_defaults();
                cuda_detail::CudaTierDefaults d_keep{};
                d_keep.nvfp4_keep_scratch = true;
                cuda_detail::set_active_cuda_tier_defaults(d_keep);
                CHECK(nvfp4_prefill::keep_scratch_enabled(),
                      "7H.2b keep_scratch_enabled() must reflect active tier default when env unset");
                size_t free_b = 0, total_b = 0;
                const bool has_4g_free =
                    (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                     sizing_free_bytes(free_b) >= (size_t(4) << 30));
                nvfp4_prefill::release_scratch();
                if (has_4g_free) {
                    CHECK(nvfp4_prefill::scratch_bytes(dev) == sb1,
                          "7H.2b release_scratch() must retain scratch when auto-promoted with >= 4 GiB free");
                } else {
                    CHECK(nvfp4_prefill::scratch_bytes(dev) == 0,
                          "7H.2b release_scratch() must release scratch when auto-promoted with < 4 GiB free");
                }

                // Explicit override=1 retains unconditionally
                nvfp4_prefill::set_keep_scratch_override(1);
                CHECK(nvfp4_prefill::preallocate(512, 1024, 1024, st), "7H.2b explicit preallocate failed");
                nvfp4_prefill::release_scratch();
                CHECK(nvfp4_prefill::scratch_bytes(dev) == sb1,
                      "7H.2b release_scratch() must retain unconditionally when explicitly forced ON");
                nvfp4_prefill::set_keep_scratch_override(-1);

                {
                    nvfp4_prefill::set_keep_scratch_override(0);
                    CHECK(!nvfp4_prefill::keep_scratch_enabled(),
                          "7H.2b explicit keep_scratch override=0 must override tier default");
                    nvfp4_prefill::set_keep_scratch_override(-1);
                }

                // AUTOTUNE=0 rollback (baseline defaults have nvfp4_keep_scratch=false) releases scratch cleanly
                cuda_detail::reset_active_cuda_tier_defaults();
                CHECK(!nvfp4_prefill::keep_scratch_enabled(),
                      "7H.2b AUTOTUNE=0 baseline must roll back keep_scratch_enabled() to false");
                nvfp4_prefill::release_scratch();
                CHECK(nvfp4_prefill::scratch_bytes(dev) == 0,
                      "7H.2b release_scratch() under rollback must free all scratch");

                cuda_detail::set_active_cuda_tier_defaults(prev_defaults);
                nvfp4_prefill::release_all(dev);
                std::printf("  [CUDA 7H.2b nvfp4_prefill::preallocate] exact=%.1f MiB vs cross=%.1f MiB "
                            "idempotent+guards+rollback PASS\n",
                            (double) sb_exact / 1048576.0, (double) sb_cross / 1048576.0);
            }

            nvfp4_prefill::set_nvfp4_override(-1);
            
            cudaFree(d_x);
            cudaFree(d_g);
            cudaFree(d_u);
            cudaFree(d_y1);
            cudaFree(d_y2);
        }
        // 7H.3: Fast head_norm_rope parity (STRATA_POLY_FAST_HEAD_NORM_ROPE=1 vs 0)
        //       head_dim=128, n_head=32, rows=256: SWA rot=-128 (freq=null & non-null), Global NoPE rot=0, NEOX rot=128
        {
            constexpr int kDim = 128;
            constexpr int kHeads = 32;
            constexpr int kRows = 256;
            const size_t total = (size_t) kRows * kHeads * kDim;

            std::vector<float> hx(total), hw(kDim), hfreq(kDim / 2);
            std::vector<long long> hturns((size_t) kRows * 2);
            uint32_t rng_r = 0x55AA1234u;
            auto rnd_r = [&]() -> float {
                rng_r = rng_r * 1664525u + 1013904223u;
                return ((float) (rng_r >> 8) / 16777216.0f - 0.5f) * 2.0f;
            };
            for (float& v : hx) v = rnd_r();
            for (float& v : hw) v = 0.8f + 0.4f * std::fabs(rnd_r());
            for (int j = 0; j < kDim / 2; ++j) hfreq[(size_t) j] = 1.0f + 0.05f * (float) (j % 7);
            for (int r = 0; r < kRows; ++r) {
                hturns[(size_t) r * 2] = (long long) (r + 5);
                hturns[(size_t) r * 2 + 1] = 0LL;
            }

            float *dx = nullptr, *dw = nullptr, *dfreq = nullptr, *dy_ref = nullptr, *dy_fast = nullptr;
            long long* dturns = nullptr;
            CHECK(cudaMalloc(&dx, total * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dw, kDim * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dfreq, (kDim / 2) * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dy_ref, total * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dy_fast, total * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dturns, hturns.size() * sizeof(long long)) == cudaSuccess,
                  "7H.3 alloc");
            CHECK(cudaMemcpy(dx, hx.data(), total * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dw, hw.data(), kDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dfreq, hfreq.data(), (kDim / 2) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dturns, hturns.data(), hturns.size() * sizeof(long long), cudaMemcpyHostToDevice) == cudaSuccess,
                  "7H.3 h2d");

            struct HnrCase {
                const char* name;
                int rot;
                float theta_scale;
                bool use_freq;
                bool use_rows;
            };
            const float ts_10k = (float) std::pow(10000.0, -2.0 / (double) kDim);
            const float ts_1m  = (float) std::pow(1000000.0, -2.0 / (double) kDim);
            const HnrCase cases[] = {
                {"SWA rot=-128 freq=null",  -128, ts_10k, false, false},
                {"SWA rot=-128 freq!=null", -128, ts_1m,  true,  false},
                {"Global NoPE rot=0",          0, 1.0f,   false, false},
                {"NEOX rot=128",             128, ts_10k, false, false},
                {"SWA rows rot=-128",       -128, ts_10k, false, true},
            };
            std::vector<float> hy_ref(total), hy_fast(total);
            std::vector<double> ref_f32th(total), ref_pure64(total);
            for (const HnrCase& c : cases) {
                const float* fq = c.use_freq ? dfreq : nullptr;
                set_fast_head_norm_rope_for_test(0);
                if (c.use_rows) {
                    head_norm_rope_rows(dx, kDim, dw, dy_ref, kDim, kHeads, c.rot, c.theta_scale, kRows, 1e-5f, st, 1, dturns);
                } else {
                    head_norm_rope(dx, kDim, dw, dy_ref, kDim, kHeads, c.rot, c.theta_scale, 7, kRows, 1e-5f, st, fq);
                }
                set_fast_head_norm_rope_for_test(1);
                if (c.use_rows) {
                    head_norm_rope_rows(dx, kDim, dw, dy_fast, kDim, kHeads, c.rot, c.theta_scale, kRows, 1e-5f, st, 1, dturns);
                } else {
                    head_norm_rope(dx, kDim, dw, dy_fast, kDim, kHeads, c.rot, c.theta_scale, 7, kRows, 1e-5f, st, fq);
                }
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(hy_ref.data(), dy_ref, total * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(hy_fast.data(), dy_fast, total * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "7H.3 readback");

                // Exact FP64 CPU reference for both FP32-quantized theta (exact kernel math/indexing/trig check)
                // and pure FP64 theta (compares fast FP64-table inv_f vs legacy device powf).
                const bool norm_pair = (c.rot < 0);
                const int rot = norm_pair ? -c.rot : c.rot;
                const int half = rot / 2;
                for (int r = 0; r < kRows; ++r) {
                    const double p_d = c.use_rows ? (double) hturns[(size_t) r * 2] : (double) (7 + r);
                    const float p_f = (float) p_d;
                    for (int h = 0; h < kHeads; ++h) {
                        const size_t base_off = ((size_t) r * kHeads + (size_t) h) * kDim;
                        double ss = 0.0;
                        for (int d = 0; d < kDim; ++d) {
                            const double v = (double) hx[base_off + (size_t) d];
                            ss += v * v;
                        }
                        const double sc = 1.0 / std::sqrt(ss / (double) kDim + 1e-5);
                        if (half == 0) {
                            for (int d = 0; d < kDim; ++d) {
                                const double yv = (double) hx[base_off + (size_t) d] * sc * (double) hw[(size_t) d];
                                ref_f32th[base_off + (size_t) d] = yv;
                                ref_pure64[base_off + (size_t) d] = yv;
                            }
                            continue;
                        }
                        for (int j = 0; j < half; ++j) {
                            const int i0 = norm_pair ? (2 * j) : j;
                            const int i1 = norm_pair ? (2 * j + 1) : (j + half);
                            const double x0 = (double) hx[base_off + (size_t) i0] * sc * (double) hw[(size_t) i0];
                            const double x1 = (double) hx[base_off + (size_t) i1] * sc * (double) hw[(size_t) i1];
                            const double inv_f64 = std::pow((double) c.theta_scale, (double) j);
                            const float inv_f32 = (float) inv_f64;
                            const float turn_f = p_f * inv_f32;
                            const float th_f = c.use_freq ? (turn_f / hfreq[(size_t) j]) : turn_f;
                            const double cf = std::cos((double) th_f), sf = std::sin((double) th_f);
                            ref_f32th[base_off + (size_t) i0] = x0 * cf - x1 * sf;
                            ref_f32th[base_off + (size_t) i1] = x0 * sf + x1 * cf;

                            const double th_d = c.use_freq ? ((p_d * inv_f64) / (double) hfreq[(size_t) j]) : (p_d * inv_f64);
                            const double cd = std::cos(th_d), sd = std::sin(th_d);
                            ref_pure64[base_off + (size_t) i0] = x0 * cd - x1 * sd;
                            ref_pure64[base_off + (size_t) i1] = x0 * sd + x1 * cd;
                        }
                    }
                }

                const float fast_vs_fp64 = max_abs_diff(hy_fast, ref_f32th);
                const float fast_vs_pure = max_abs_diff(hy_fast, ref_pure64);
                const float base_vs_pure = max_abs_diff(hy_ref, ref_pure64);
                const float fast_vs_base = max_abs_diff_f32(hy_fast, hy_ref);
                if (fast_vs_fp64 >= 2e-6f || fast_vs_base >= 5e-5f || fast_vs_pure >= 5e-5f) {
                    std::fprintf(stderr,
                                 "7H.3 head_norm_rope(%s) fast_vs_fp64=%.3e fast_vs_base=%.3e "
                                 "fast_vs_pure64=%.3e base_vs_pure64=%.3e\n",
                                 c.name, fast_vs_fp64, fast_vs_base, fast_vs_pure, base_vs_pure);
                }
                CHECK(fast_vs_fp64 < 2e-6f, "7H.3 fast head_norm_rope vs FP64 ref exceeded 2e-6");
                CHECK(fast_vs_base < 5e-5f, "7H.3 fast head_norm_rope vs legacy powf exceeded 5e-5");
                CHECK(fast_vs_pure < 5e-5f, "7H.3 fast head_norm_rope vs pure FP64 exceeded 5e-5");
                std::printf("  [CUDA 7H.3 fast head_norm_rope %s] vs_fp64=%.3e vs_base=%.3e "
                            "(pure64: fast=%.3e base=%.3e) PASS\n",
                            c.name, fast_vs_fp64, fast_vs_base, fast_vs_pure, base_vs_pure);
            }
            set_fast_head_norm_rope_for_test(-1);
            cudaFree(dx);
            cudaFree(dw);
            cudaFree(dfreq);
            cudaFree(dy_ref);
            cudaFree(dy_fast);
            cudaFree(dturns);
        }

        // 7H.4: CUDA Prefill GPU embed_gather parity (Q4_K / Q8_0 / F16 / F32) & E2E MuseGlimmer + images() fallback
        {
            constexpr int kEmbDim = 512;
            constexpr int kEmbVoc = 128;
            constexpr int kEmbRows = 256;
            constexpr float kEmbScale = 1.25f;

            std::vector<int32_t> h_toks(kEmbRows);
            for (int r = 0; r < kEmbRows; ++r) h_toks[(size_t) r] = (r * 37 + 11) % kEmbVoc;

            int32_t* d_toks = nullptr;
            float* d_out = nullptr;
            CHECK(cudaMalloc(&d_toks, (size_t) kEmbRows * sizeof(int32_t)) == cudaSuccess &&
                      cudaMalloc(&d_out, (size_t) kEmbRows * kEmbDim * sizeof(float)) == cudaSuccess &&
                      cudaMemcpy(d_toks, h_toks.data(), (size_t) kEmbRows * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                  "7H.4 alloc toks/out");

            const uint32_t emb_types[4] = {12u, 8u, 1u, 0u};
            const char* emb_names[4] = {"Q4_K", "Q8_0", "F16", "F32"};
            for (int ti = 0; ti < 4; ++ti) {
                const uint32_t tt = emb_types[ti];
                std::vector<uint8_t> table_bytes;
                size_t row_bytes = 0;
                std::vector<float> ref((size_t) kEmbRows * kEmbDim, 0.0f);

                if (tt == 12u || tt == 8u) {
                    table_bytes = make_kquant_bytes((int) tt, kEmbVoc, kEmbDim, 9910u + tt);
                    row_bytes = table_bytes.size() / (size_t) kEmbVoc;
                    std::vector<float> tmp_row;
                    for (int r = 0; r < kEmbRows; ++r) {
                        dequant_row_cpu((int) tt, table_bytes.data(), h_toks[(size_t) r], kEmbDim, tmp_row);
                        for (int c = 0; c < kEmbDim; ++c) ref[(size_t) r * kEmbDim + c] = tmp_row[(size_t) c] * kEmbScale;
                    }
                } else if (tt == 1u) {
                    // Generate valid normal FP16 values cleanly in pure C++
                    row_bytes = (size_t) kEmbDim * sizeof(uint16_t);
                    table_bytes.resize((size_t) kEmbVoc * row_bytes);
                    uint16_t* hp = reinterpret_cast<uint16_t*>(table_bytes.data());
                    uint32_t s = 0x13579BDFu;
                    for (size_t i = 0; i < (size_t) kEmbVoc * kEmbDim; ++i) {
                        s = s * 1664525u + 1013904223u;
                        const uint16_t sign = (uint16_t) ((s >> 31) << 15);
                        const uint16_t exp = (uint16_t) ((10u + ((s >> 26) & 7u)) << 10);
                        const uint16_t mant = (uint16_t) ((s >> 16) & 0x3FFu);
                        hp[i] = (uint16_t) (sign | exp | mant);
                    }
                    for (int r = 0; r < kEmbRows; ++r) {
                        const uint16_t* src = hp + (size_t) h_toks[(size_t) r] * kEmbDim;
                        for (int c = 0; c < kEmbDim; ++c) {
                            ref[(size_t) r * kEmbDim + c] = f16_to_f32_cpu(src[c]) * kEmbScale;
                        }
                    }
                } else {
                    row_bytes = (size_t) kEmbDim * sizeof(float);
                    table_bytes.resize((size_t) kEmbVoc * row_bytes);
                    float* fp = reinterpret_cast<float*>(table_bytes.data());
                    uint32_t s = 0x2468ACE0u;
                    for (size_t i = 0; i < (size_t) kEmbVoc * kEmbDim; ++i) {
                        s = s * 1664525u + 1013904223u;
                        fp[i] = ((float) (s >> 8) / 16777216.0f - 0.5f) * 3.0f;
                    }
                    for (int r = 0; r < kEmbRows; ++r) {
                        const float* src = fp + (size_t) h_toks[(size_t) r] * kEmbDim;
                        for (int c = 0; c < kEmbDim; ++c) ref[(size_t) r * kEmbDim + c] = src[c] * kEmbScale;
                    }
                }

                void* d_tbl = nullptr;
                CHECK(cudaMalloc(&d_tbl, table_bytes.size()) == cudaSuccess &&
                          cudaMemcpy(d_tbl, table_bytes.data(), table_bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "7H.4 alloc/cp tbl");
                cuda_embed_gather(d_tbl, tt, row_bytes, (uint64_t) kEmbVoc, d_toks, d_out, kEmbDim, 1, kEmbRows,
                                  kEmbScale, st);
                std::vector<float> got((size_t) kEmbRows * kEmbDim);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "7H.4 readback");
                const float diff = max_abs_diff_f32(got, ref);
                CHECK(diff < 1e-6f, "7H.4 cuda_embed_gather max_abs exceeded 1e-6");
                std::printf("  [CUDA 7H.4 cuda_embed_gather %s] max_abs=%.3e PASS\n", emb_names[ti], diff);
                cudaFree(d_tbl);
            }
            cudaFree(d_toks);
            cudaFree(d_out);

            // E2E MuseGlimmer (H=3584, V=256) STRATA_POLY_CUDA_GPU_EMBED=1 vs 0 at n=256 + images() overlap fallback
            Options o_emb;
            o_emb.model = gguf;
            o_emb.max_context = 320;
            o_emb.prompt_batch = 256;
            o_emb.kv_format = KvFmt::kFp16;
            o_emb.draft = false;
            o_emb.window = 1;

            std::vector<int32_t> p256(256);
            for (int i = 0; i < 256; ++i) p256[(size_t) i] = (i * 19 + 3) % V;

            std::vector<float> ref_logits, gpu_logits, img_ref_logits, img_gpu_logits;
            std::vector<float> img_rows((size_t) 4 * (size_t) H, 0.25f);
            for (size_t i = 0; i < img_rows.size(); ++i) img_rows[i] = 0.25f * (float) ((int) (i % 13) - 6);
            Image im{};
            im.at = 252;
            im.n = 4;
            im.nx = 2;
            im.rows = img_rows.data();

            {
                // Pin CUDA autotune OFF across baseline vs explicit STRATA_POLY_CUDA_GPU_EMBED=1 so
                // unset-env default-OFF and tight 1e-5f host-vs-GPU embed parity stay deterministic on sm120-96g.
                ScopedCudaAutotuneOverride autotune_off(0);
                {
                    ScopedEnvVar env_off("STRATA_POLY_CUDA_GPU_EMBED", nullptr);
                    auto e_ref = Engine::open(o_emb);
                    auto* mg_ref = dynamic_cast<MuseGlimmer*>(e_ref.get());
                    CHECK(mg_ref != nullptr && !mg_ref->has_cuda_gpu_embed(),
                          "7H.4 STRATA_POLY_CUDA_GPU_EMBED unset must leave GPU embed OFF");
                    e_ref->eval(p256.data(), 256, true);
                    ref_logits = read_logits(*e_ref);

                    e_ref->reset();
                    e_ref->images(&im, 1);
                    e_ref->eval(p256.data(), 256, true);
                    img_ref_logits = read_logits(*e_ref);
                }
                {
                    ScopedEnvVar env_on("STRATA_POLY_CUDA_GPU_EMBED", "1");
                    auto e_gpu = Engine::open(o_emb);
                    auto* mg_gpu = dynamic_cast<MuseGlimmer*>(e_gpu.get());
                    CHECK(mg_gpu != nullptr, "7H.4 GPU embed open failed");
                    size_t free_b = 0, total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (size_t(512) << 20)) {
                        CHECK(mg_gpu->has_cuda_gpu_embed(),
                              "7H.4 STRATA_POLY_CUDA_GPU_EMBED=1 must bind GPU token_embd");
                    }
                    e_gpu->eval(p256.data(), 256, true);
                    gpu_logits = read_logits(*e_gpu);

                    e_gpu->reset();
                    e_gpu->images(&im, 1);
                    e_gpu->eval(p256.data(), 256, true);
                    img_gpu_logits = read_logits(*e_gpu);
                }
            }
            const float diff_tok = max_abs_diff_f32(gpu_logits, ref_logits);
            const float diff_img = max_abs_diff_f32(img_gpu_logits, img_ref_logits);
            const float img_delta = max_abs_diff_f32(img_gpu_logits, gpu_logits);
            CHECK(diff_tok < 1e-5f, "7H.4 E2E CUDA GPU embed_gather logits diverged from host embed_rows");
            CHECK(diff_img < 1e-5f, "7H.4 E2E CUDA GPU embed_gather images() fallback diverged");
            CHECK(img_delta > 1e-4f, "7H.4 images() overlap did not affect output logits (fallback not proven)");
            std::printf("  [CUDA 7H.4 E2E MuseGlimmer GPU embed_gather n=256 + images() fallback] "
                        "tok_diff=%.3e img_diff=%.3e img_delta=%.3e PASS\n",
                        diff_tok, diff_img, img_delta);
        }
    }
#else
    std::printf("[CUDA 7E/7H] SKIP (non-CUDA build)\n");
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_nvfp4_prefill_test", test_cuda_nvfp4_prefill);
}
