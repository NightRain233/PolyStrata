// src/poly/muse_glimmer_nvfp4_kv_test.cpp - Muse-Glimmer NVFP4 KV cache & D=128 attention tests:
//   - M1C CUDA SM80+ Tensor-Core NVFP4-G16 D=128 G=16 fattn_2seg, fdec_2seg, store_rows_pfx, Cascade, E2E
//   - Cross-backend (CUDA + Metal) --kv nvfp4 prefill/decode/batch/snapshot/Metal MPP parity
//   - BCO bco_allow_cold_fallback, KeepScratchHeadroomThrottle, dirty-flag lifecycle, GPU embed, dcut & Q8v2
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#include "strata/quant/fp16.hpp"
#include "bco_cold_split.hpp"
#include "muse_nvfp4_d128.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/attn_q8_mpp.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "attn_flash128_v2.hpp"
#include "cuda_hw_topo.hpp"
#include "muse_kernels.hpp"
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
void test_cuda_nvfp4_d128_parity(const std::string& tmp) {
    std::printf("[M1C] CUDA SM80+ NVFP4-G16 D=128 G=16 kernels, 2-seg KV CoW, Cascade & MuseGlimmer E2E parity...\n");
    if (!p15_cuda_sm80_ok()) {
        std::printf("  [M1C] SKIP (< sm_80)\n");
        return;
    }
    MuseP15OverrideGuard guard;

    struct CudaStreamGuard {
        cudaStream_t st = nullptr;
        CudaStreamGuard() { CHECK(cudaStreamCreate(&st) == cudaSuccess, "M1C cudaStreamCreate failed"); }
        ~CudaStreamGuard() {
            if (st) (void) cudaStreamDestroy(st);
        }
    } sg;
    cudaStream_t st = sg.st;

    auto d_alloc = [](size_t bytes) -> void* {
        void* p = nullptr;
        CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 256u)) == cudaSuccess, "M1C cudaMalloc failed");
        return p;
    };
    struct DevPtr {
        void* p = nullptr;
        DevPtr() = default;
        explicit DevPtr(void* ptr) : p(ptr) {}
        ~DevPtr() {
            if (p) (void) cudaFree(p);
        }
        DevPtr(const DevPtr&) = delete;
        DevPtr& operator=(const DevPtr&) = delete;
        DevPtr(DevPtr&& o) noexcept : p(o.p) { o.p = nullptr; }
        DevPtr& operator=(DevPtr&& o) noexcept {
            if (this != &o) {
                if (p) (void) cudaFree(p);
                p = o.p;
                o.p = nullptr;
            }
            return *this;
        }
    };

    constexpr int kD = 128;
    constexpr int kNH = 32;
    constexpr int kNKV = 2;
    constexpr int kMaxRows = 456;
    constexpr int kMaxKeys = 4096 + kMaxRows;  // 4552 (covers 4096-context prefill + Split-K empty-split rows=456)
    constexpr size_t kRowBytes = kv_nvfp4_bytes_per_row(kNKV, kD);  // 144 B
    constexpr size_t kScoreFloats = size_t(4) << 20;                // 16 MiB
    const float kScale = 1.0f / std::sqrt(float(kD));

    uint32_t rng = 0x1C202601u;
    auto rf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (float(rng >> 8) * (1.0f / 8388608.0f) - 1.0f) * 0.6f;
    };

    auto quantize_rows = [&](int n_rows, std::vector<uint8_t>& knv, std::vector<uint8_t>& vnv) {
        knv.resize(size_t(n_rows) * kRowBytes);
        vnv.resize(size_t(n_rows) * kRowBytes);
        std::vector<float> tmp_h(kD);
        for (int r = 0; r < n_rows; ++r) {
            for (int h = 0; h < kNKV; ++h) {
                const size_t off = (size_t(r) * kNKV + size_t(h)) * kv_nvfp4_bytes_per_head(kD);
                for (int d = 0; d < kD; ++d) tmp_h[(size_t) d] = rf();
                kv_nvfp4_quantize_head_host(tmp_h.data(), kD, knv.data() + off);
                for (int d = 0; d < kD; ++d) tmp_h[(size_t) d] = rf();
                kv_nvfp4_quantize_head_host(tmp_h.data(), kD, vnv.data() + off);
            }
        }
    };

    std::vector<uint8_t> h_knv, h_vnv;
    quantize_rows(kMaxKeys, h_knv, h_vnv);
    std::vector<float> h_q(size_t(kMaxRows) * kNH * kD);
    for (float& x : h_q) x = rf();

    DevPtr d_q(d_alloc(h_q.size() * sizeof(float)));
    DevPtr d_k_full(d_alloc(h_knv.size()));
    DevPtr d_v_full(d_alloc(h_vnv.size()));
    DevPtr d_pfx_k(d_alloc(h_knv.size()));
    DevPtr d_pfx_v(d_alloc(h_vnv.size()));
    DevPtr d_sfx_k(d_alloc(h_knv.size()));
    DevPtr d_sfx_v(d_alloc(h_vnv.size()));
    DevPtr d_out_ref(d_alloc(h_q.size() * sizeof(float)));
    DevPtr d_out_got(d_alloc(h_q.size() * sizeof(float)));
    DevPtr d_score(d_alloc(kScoreFloats * sizeof(float)));
    DevPtr d_at(d_alloc(64 * sizeof(long long)));

    CHECK(cudaMemcpy(d_q.p, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "M1C h2d q");
    CHECK(cudaMemcpy(d_k_full.p, h_knv.data(), h_knv.size(), cudaMemcpyHostToDevice) == cudaSuccess, "M1C h2d k");
    CHECK(cudaMemcpy(d_v_full.p, h_vnv.data(), h_vnv.size(), cudaMemcpyHostToDevice) == cudaSuccess, "M1C h2d v");

    auto prepare_2seg = [&](int64_t pfx_len) {
        if (pfx_len <= 0) return;
        const size_t pfx_b = size_t(pfx_len) * kRowBytes;
        const size_t sfx_b = h_knv.size() - pfx_b;
        CHECK(cudaMemcpy(d_pfx_k.p, h_knv.data(), pfx_b, cudaMemcpyHostToDevice) == cudaSuccess, "M1C h2d pfx_k");
        CHECK(cudaMemcpy(d_pfx_v.p, h_vnv.data(), pfx_b, cudaMemcpyHostToDevice) == cudaSuccess, "M1C h2d pfx_v");
        CHECK(cudaMemcpy(d_sfx_k.p, h_knv.data() + pfx_b, sfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
              "M1C h2d sfx_k");
        CHECK(cudaMemcpy(d_sfx_v.p, h_vnv.data() + pfx_b, sfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
              "M1C h2d sfx_v");
    };

    // ---- 1. fattn_2seg direct parity (1-seg & 2-seg CoW incl. non-64-aligned pfx=137, sk=1 & Split-K sk>1) ----
    float worst_fattn = 0.0f;
    {
        const int fattn_rows[] = {1, 7, 16, 17, 64, 129, 192};
        const int64_t fattn_pos[] = {0, 37, 63, 64, 256, 513, 4096};
        const int64_t pfx_lens[] = {0, 37, 128, 137};
        for (int64_t pfx_len : pfx_lens) {
            prepare_2seg(pfx_len);
            const uint8_t* pk = pfx_len > 0 ? static_cast<const uint8_t*>(d_pfx_k.p) : nullptr;
            const uint8_t* pv = pfx_len > 0 ? static_cast<const uint8_t*>(d_pfx_v.p) : nullptr;
            const uint8_t* sk = static_cast<const uint8_t*>(pfx_len > 0 ? d_sfx_k.p : d_k_full.p);
            const uint8_t* sv = static_cast<const uint8_t*>(pfx_len > 0 ? d_sfx_v.p : d_v_full.p);
            for (int64_t pos : fattn_pos) {
                for (int rows : fattn_rows) {
                    const size_t n_floats = size_t(rows) * kNH * kD;
                    q4_attend_nvfp4(static_cast<const float*>(d_q.p), static_cast<const uint8_t*>(d_k_full.p),
                                    static_cast<const uint8_t*>(d_v_full.p), pos, rows,
                                    static_cast<float*>(d_out_ref.p), static_cast<float*>(d_score.p), kScoreFloats,
                                    kD, kNH, kNKV, kScale, st, false, nullptr, 0, 0, nullptr);
                    std::vector<float> h_ref(n_floats), h_got(n_floats);
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C fattn ref sync");
                    CHECK(cudaMemcpy(h_ref.data(), d_out_ref.p, n_floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "M1C fattn d2h ref");

                    for (bool use_scratch : {true, false}) {
                        CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, n_floats * sizeof(float), st) == cudaSuccess,
                              "M1C fattn memset");
                        CHECK(muse_nvfp4_d128::fattn_2seg(
                                  static_cast<const float*>(d_q.p), pk, pv, sk, sv, pfx_len, pos, rows,
                                  use_scratch ? static_cast<float*>(d_score.p) : nullptr,
                                  use_scratch ? kScoreFloats : 0u, static_cast<float*>(d_out_got.p), kD, kNH, kNKV,
                                  kScale, st),
                              "M1C fattn_2seg unexpectedly declined");
                        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C fattn sync");
                        CHECK(cudaGetLastError() == cudaSuccess, "M1C fattn cuda error");
                        CHECK(cudaMemcpy(h_got.data(), d_out_got.p, n_floats * sizeof(float),
                                         cudaMemcpyDeviceToHost) == cudaSuccess,
                              "M1C fattn d2h got");
                        bool all_finite = true;
                        for (float v : h_got) {
                            if (!std::isfinite(v)) {
                                all_finite = false;
                                break;
                            }
                        }
                        CHECK(all_finite, "M1C fattn_2seg produced NaN/Inf");
                        const float diff = max_abs_diff_f32(h_got, h_ref);
                        worst_fattn = std::max(worst_fattn, diff);
                        if (!(diff <= 2e-3f)) {
                            std::fprintf(stderr,
                                         "DIAG M1C fattn pfx=%lld pos=%lld rows=%d scratch=%d diff=%.6e\n",
                                         (long long) pfx_len, (long long) pos, rows, (int) use_scratch, diff);
                        }
                        CHECK(diff <= 2e-3f, "M1C fattn_2seg FP32 parity exceeded 2e-3");
                    }
                }
            }
        }
        std::printf("  [M1C-1] fattn_2seg (1-seg + 2-seg pfx=37,128,137; pos<=4096; sk=1 & Split-K) max_abs=%.3e PASS\n",
                    worst_fattn);

        // ---- 1b. High-risk Split-K boundary branches (within kScoreFloats=4M, base_ctas=114 < sm_count):
        //   pos=56, rows=456 -> total_keys=512, sk=2, rt=0 hi=64 -> total_blks=1 < sk (empty split early return)
        //   pos=58, rows=456 -> total_keys=514, sk=2, rt=0 hi=66 -> total_blks=2, split=1 k_lo=64, w=0..5 own<64
        //                       (n_splits > 1 with m[i] == -INFINITY epilogue path)
        float worst_splitk_edge = 0.0f;
        const int64_t edge_pos_list[] = {56, 58};
        const int64_t edge_pfx_list[] = {0, 137};
        constexpr int kEdgeRows = 456;
        for (int64_t pfx_len : edge_pfx_list) {
            prepare_2seg(pfx_len);
            const uint8_t* pk = pfx_len > 0 ? static_cast<const uint8_t*>(d_pfx_k.p) : nullptr;
            const uint8_t* pv = pfx_len > 0 ? static_cast<const uint8_t*>(d_pfx_v.p) : nullptr;
            const uint8_t* sk = static_cast<const uint8_t*>(pfx_len > 0 ? d_sfx_k.p : d_k_full.p);
            const uint8_t* sv = static_cast<const uint8_t*>(pfx_len > 0 ? d_sfx_v.p : d_v_full.p);
            for (int64_t pos : edge_pos_list) {
                const size_t n_floats = size_t(kEdgeRows) * kNH * kD;
                q4_attend_nvfp4(static_cast<const float*>(d_q.p), static_cast<const uint8_t*>(d_k_full.p),
                                static_cast<const uint8_t*>(d_v_full.p), pos, kEdgeRows,
                                static_cast<float*>(d_out_ref.p), static_cast<float*>(d_score.p), kScoreFloats, kD,
                                kNH, kNKV, kScale, st, false, nullptr, 0, 0, nullptr);
                std::vector<float> h_ref(n_floats), h_got(n_floats);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-1b ref sync");
                CHECK(cudaMemcpy(h_ref.data(), d_out_ref.p, n_floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "M1C-1b d2h ref");

                for (bool use_scratch : {true, false}) {
                    CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, n_floats * sizeof(float), st) == cudaSuccess,
                          "M1C-1b memset");
                    CHECK(muse_nvfp4_d128::fattn_2seg(
                              static_cast<const float*>(d_q.p), pk, pv, sk, sv, pfx_len, pos, kEdgeRows,
                              use_scratch ? static_cast<float*>(d_score.p) : nullptr,
                              use_scratch ? kScoreFloats : 0u, static_cast<float*>(d_out_got.p), kD, kNH, kNKV, kScale,
                              st),
                          "M1C-1b fattn_2seg unexpectedly declined");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-1b sync");
                    CHECK(cudaGetLastError() == cudaSuccess, "M1C-1b cuda error");
                    CHECK(cudaMemcpy(h_got.data(), d_out_got.p, n_floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "M1C-1b d2h got");
                    bool all_finite = true;
                    for (float v : h_got) {
                        if (!std::isfinite(v)) {
                            all_finite = false;
                            break;
                        }
                    }
                    CHECK(all_finite, "M1C-1b fattn_2seg Split-K edge produced NaN/Inf");
                    const float diff = max_abs_diff_f32(h_got, h_ref);
                    worst_splitk_edge = std::max(worst_splitk_edge, diff);
                    if (!(diff <= 2e-3f)) {
                        std::fprintf(stderr, "DIAG M1C-1b pfx=%lld pos=%lld rows=%d scratch=%d diff=%.6e\n",
                                     (long long) pfx_len, (long long) pos, kEdgeRows, (int) use_scratch, diff);
                    }
                    CHECK(diff <= 2e-3f, "M1C-1b fattn_2seg Split-K edge parity exceeded 2e-3");
                }
            }
        }
        std::printf("  [M1C-1b] fattn_2seg Split-K empty-split (pos=56) & -INF epilogue (pos=58), rows=456, pfx=0/137 max_abs=%.3e PASS\n",
                    worst_splitk_edge);

        // ---- 1c. Robustness & numerical edge cases: Outlier1000, SinkThenNormal, Q=0, corrupted UE4M3 (0x7F/0xFF) ----
        {
            constexpr int kRobRows = 129;
            constexpr int64_t kRobPos = 513;
            constexpr int64_t kRobPfx = 137;
            constexpr int kRobKeys = int(kRobPos) + kRobRows;  // 642
            const size_t n_floats = size_t(kRobRows) * kNH * kD;

            auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += double(a[i]) * double(b[i]);
                    na += double(a[i]) * double(a[i]);
                    nb += double(b[i]) * double(b[i]);
                }
                return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
            };

            auto run_robust_case = [&](const char* tag, const std::vector<float>& q_case,
                                       const std::vector<uint8_t>& k_case, const std::vector<uint8_t>& v_case,
                                       float max_abs_tol, double min_cos, float min_peak_mag) {
                DevPtr dq_c(d_alloc(q_case.size() * sizeof(float)));
                DevPtr dk_c(d_alloc(k_case.size()));
                DevPtr dv_c(d_alloc(v_case.size()));
                const size_t pfx_b = size_t(kRobPfx) * kRowBytes;
                const size_t sfx_b = k_case.size() - pfx_b;
                DevPtr dpk_c(d_alloc(pfx_b)), dpv_c(d_alloc(pfx_b));
                DevPtr dsk_c(d_alloc(sfx_b)), dsv_c(d_alloc(sfx_b));

                CHECK(cudaMemcpy(dq_c.p, q_case.data(), q_case.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                      "M1C-1c h2d q");
                CHECK(cudaMemcpy(dk_c.p, k_case.data(), k_case.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1c h2d k");
                CHECK(cudaMemcpy(dv_c.p, v_case.data(), v_case.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1c h2d v");
                CHECK(cudaMemcpy(dpk_c.p, k_case.data(), pfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1c h2d pfx_k");
                CHECK(cudaMemcpy(dpv_c.p, v_case.data(), pfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1c h2d pfx_v");
                CHECK(cudaMemcpy(dsk_c.p, k_case.data() + pfx_b, sfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1c h2d sfx_k");
                CHECK(cudaMemcpy(dsv_c.p, v_case.data() + pfx_b, sfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1c h2d sfx_v");

                q4_attend_nvfp4(static_cast<const float*>(dq_c.p), static_cast<const uint8_t*>(dk_c.p),
                                static_cast<const uint8_t*>(dv_c.p), kRobPos, kRobRows,
                                static_cast<float*>(d_out_ref.p), static_cast<float*>(d_score.p), kScoreFloats, kD,
                                kNH, kNKV, kScale, st, false, nullptr, 0, 0, nullptr);
                std::vector<float> h_ref(n_floats), h_got(n_floats);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-1c ref sync");
                CHECK(cudaMemcpy(h_ref.data(), d_out_ref.p, n_floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "M1C-1c d2h ref");

                float worst_d = 0.0f;
                double worst_c = 1.0;
                for (bool use_scratch : {true, false}) {
                    CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, n_floats * sizeof(float), st) == cudaSuccess,
                          "M1C-1c memset");
                    CHECK(muse_nvfp4_d128::fattn_2seg(
                              static_cast<const float*>(dq_c.p), static_cast<const uint8_t*>(dpk_c.p),
                              static_cast<const uint8_t*>(dpv_c.p), static_cast<const uint8_t*>(dsk_c.p),
                              static_cast<const uint8_t*>(dsv_c.p), kRobPfx, kRobPos, kRobRows,
                              use_scratch ? static_cast<float*>(d_score.p) : nullptr,
                              use_scratch ? kScoreFloats : 0u, static_cast<float*>(d_out_got.p), kD, kNH, kNKV, kScale,
                              st),
                          "M1C-1c fattn_2seg unexpectedly declined");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-1c sync");
                    CHECK(cudaGetLastError() == cudaSuccess, "M1C-1c cuda error");
                    CHECK(cudaMemcpy(h_got.data(), d_out_got.p, n_floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "M1C-1c d2h got");

                    bool all_finite = true;
                    float peak_mag = 0.0f;
                    for (float v : h_got) {
                        if (!std::isfinite(v)) {
                            all_finite = false;
                            break;
                        }
                        peak_mag = std::max(peak_mag, std::fabs(v));
                    }
                    CHECK(all_finite, "M1C-1c produced NaN/Inf");
                    if (min_peak_mag > 0.0f) {
                        CHECK(peak_mag >= min_peak_mag, "M1C-1c Outlier1000 peak magnitude clipped");
                    }
                    const float diff = max_abs_diff_f32(h_got, h_ref);
                    const double cs = cos_sim(h_got, h_ref);
                    worst_d = std::max(worst_d, diff);
                    worst_c = std::min(worst_c, cs);
                    if (!(diff <= max_abs_tol) || !(cs >= min_cos)) {
                        std::fprintf(stderr, "DIAG M1C-1c %s scratch=%d diff=%.6e cos=%.8f peak=%.3f\n", tag,
                                     (int) use_scratch, diff, cs, peak_mag);
                    }
                    CHECK(diff <= max_abs_tol, "M1C-1c max_abs exceeded tolerance");
                    CHECK(cs >= min_cos, "M1C-1c cosine similarity below threshold");
                }
                std::printf("  [M1C-1c %s] max_abs=%.3e cos=%.8f PASS\n", tag, worst_d, worst_c);
            };

            auto encode_kv_f32 = [&](const std::vector<float>& kf, const std::vector<float>& vf,
                                     std::vector<uint8_t>& kn, std::vector<uint8_t>& vn) {
                kn.resize(size_t(kRobKeys) * kRowBytes);
                vn.resize(size_t(kRobKeys) * kRowBytes);
                for (int r = 0; r < kRobKeys; ++r) {
                    for (int h = 0; h < kNKV; ++h) {
                        const size_t f_off = (size_t(r) * kNKV + size_t(h)) * kD;
                        const size_t b_off = (size_t(r) * kNKV + size_t(h)) * kv_nvfp4_bytes_per_head(kD);
                        kv_nvfp4_quantize_head_host(kf.data() + f_off, kD, kn.data() + b_off);
                        kv_nvfp4_quantize_head_host(vf.data() + f_off, kD, vn.data() + b_off);
                    }
                }
            };

            // (i) Outlier1000: sparse +-1000 K/V outliers across pfx & sfx tiles (no FP16-acc overflow / clipping)
            {
                std::vector<float> q_o(h_q.begin(), h_q.begin() + ptrdiff_t(n_floats));
                std::vector<float> kf(size_t(kRobKeys) * kNKV * kD), vf(size_t(kRobKeys) * kNKV * kD);
                for (float& x : kf) x = rf();
                for (float& x : vf) x = rf();
                for (int r : {0, 1, 128, 129, 200}) {
                    for (int g = 0; g < kNKV; ++g) {
                        const size_t base = (size_t(r) * kNKV + size_t(g)) * kD;
                        const float sgn = (r & 1) ? -1.0f : 1.0f;
                        kf[base + 0] = sgn * (r >= 128 ? 950.0f : 600.0f);
                        kf[base + 7] = -sgn * (r >= 128 ? 900.0f : 550.0f);
                        vf[base + 3] = sgn * (r >= 128 ? 1000.0f : 600.0f);
                        vf[base + 19] = -sgn * (r >= 128 ? 980.0f : 550.0f);
                    }
                }
                for (int r = 0; r < kRobRows; ++r) {
                    for (int h = 0; h < kNH; ++h) {
                        const size_t base = (size_t(r) * kNH + size_t(h)) * kD;
                        q_o[base + 0] = 0.25f;
                        q_o[base + 7] = -0.25f;
                    }
                }
                std::vector<uint8_t> kn, vn;
                encode_kv_f32(kf, vf, kn, vn);
                run_robust_case("Outlier1000", q_o, kn, vn, /*max_abs_tol=*/1.0f, /*min_cos=*/0.9999,
                                /*min_peak_mag=*/400.0f);
            }

            // (ii) SinkThenNormal: early tile |V|~1000 followed by +12.7-nat boosted normal |V|<=0.5 keys
            {
                std::vector<float> q_s(h_q.begin(), h_q.begin() + ptrdiff_t(n_floats));
                std::vector<float> kf(size_t(kRobKeys) * kNKV * kD), vf(size_t(kRobKeys) * kNKV * kD);
                for (float& x : kf) x = rf();
                for (float& x : vf) x = rf() * 0.4f;
                for (int r = 0; r < kRobKeys; ++r) {
                    for (int g = 0; g < kNKV; ++g) {
                        const size_t base = (size_t(r) * kNKV + size_t(g)) * kD;
                        if (r < 64) {
                            kf[base + 0] = 0.0f;
                            if (r < 8) {
                                const float sgn = (r & 1) ? -1.0f : 1.0f;
                                vf[base + 3] = sgn * 1000.0f;
                                vf[base + 19] = -sgn * 960.0f;
                            }
                        } else {
                            kf[base + 0] = 36.0f;
                        }
                    }
                }
                for (int r = 0; r < kRobRows; ++r) {
                    for (int h = 0; h < kNH; ++h) {
                        q_s[(size_t(r) * kNH + size_t(h)) * kD + 0] = 4.0f;
                    }
                }
                std::vector<uint8_t> kn, vn;
                encode_kv_f32(kf, vf, kn, vn);
                run_robust_case("SinkThenNormal", q_s, kn, vn, /*max_abs_tol=*/2e-3f, /*min_cos=*/0.9999, 0.0f);
            }

            // (iii) Q = 0: uniform softmax over all causal keys (checks zero-input stability & exact V mean)
            {
                std::vector<float> q_zero(n_floats, 0.0f);
                std::vector<uint8_t> kn(h_knv.begin(), h_knv.begin() + ptrdiff_t(size_t(kRobKeys) * kRowBytes));
                std::vector<uint8_t> vn(h_vnv.begin(), h_vnv.begin() + ptrdiff_t(size_t(kRobKeys) * kRowBytes));
                run_robust_case("Q_zero", q_zero, kn, vn, /*max_abs_tol=*/2e-3f, /*min_cos=*/0.9999, 0.0f);
            }

            // (iv) Corrupted / non-finite UE4M3 scales (0x7F E4M3 NaN & 0xFF sign-set NaN) in both pfx & sfx
            {
                std::vector<float> q_c(h_q.begin(), h_q.begin() + ptrdiff_t(n_floats));
                std::vector<uint8_t> kn(h_knv.begin(), h_knv.begin() + ptrdiff_t(size_t(kRobKeys) * kRowBytes));
                std::vector<uint8_t> vn(h_vnv.begin(), h_vnv.begin() + ptrdiff_t(size_t(kRobKeys) * kRowBytes));
                const size_t hb = kv_nvfp4_bytes_per_head(kD);  // 72 B
                for (int r : {0, 7, 63, 64, 136, 137, 255, 512, 640}) {
                    for (int g = 0; g < kNKV; ++g) {
                        const size_t off = (size_t(r) * kNKV + size_t(g)) * hb + 64u;
                        if (r == 64 || r == 137) {
                            // Entire head's scale bytes corrupted with alternating 0x7F / 0xFF
                            for (size_t s = 0; s < 8; ++s) {
                                kn[off + s] = (s & 1u) ? 0xFFu : 0x7Fu;
                                vn[off + s] = (s & 1u) ? 0x7Fu : 0xFFu;
                            }
                        } else {
                            kn[off + (size_t(r) & 7u)] = 0x7Fu;
                            kn[off + ((size_t(r) + 3u) & 7u)] = 0xFFu;
                            vn[off + ((size_t(r) + 1u) & 7u)] = 0xFFu;
                            vn[off + ((size_t(r) + 5u) & 7u)] = 0x7Fu;
                        }
                    }
                }
                run_robust_case("NonFiniteUE4M3_7F_FF", q_c, kn, vn, /*max_abs_tol=*/2e-3f, /*min_cos=*/0.9999, 0.0f);
            }
        }

        // ---- 1d. SM120 mxf4qk stress parity: 0x7F/0xFF/0x80 UE4M3 scales, 64x V=+2688 + +25 logit shift, Q=0 64K ----
        {
            struct ScopedMxf4Guard {
                cuda_detail::CudaTierDefaults prev_d = cuda_detail::active_cuda_tier_defaults();
                int prev_ov = muse_nvfp4_d128::override_for_test();
                ScopedMxf4Guard() {
                    auto d = prev_d;
                    d.muse_fattn_mxf4qk = true;
                    cuda_detail::set_active_cuda_tier_defaults(d);
                    cuda_detail::set_cuda_autotune_override_for_test(1);
                }
                ~ScopedMxf4Guard() {
                    muse_nvfp4_d128::set_enabled_for_test(prev_ov);
                    cuda_detail::set_cuda_autotune_override_for_test(-1);
                    cuda_detail::set_active_cuda_tier_defaults(prev_d);
                }
            };
            auto set_mxf4_flag = [](bool on) {
                auto d = cuda_detail::active_cuda_tier_defaults();
                d.muse_fattn_mxf4qk = on;
                cuda_detail::set_active_cuda_tier_defaults(d);
            };
            auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += double(a[i]) * double(b[i]);
                    na += double(a[i]) * double(a[i]);
                    nb += double(b[i]) * double(b[i]);
                }
                return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
            };
            auto compare_mxf4_vs_legacy = [&](const char* tag, const float* dq_p, const uint8_t* pk_p,
                                              const uint8_t* pv_p, const uint8_t* sk_p, const uint8_t* sv_p,
                                              int64_t pfx_len, int64_t pos_v, int rows_v, int n_h, int n_kv,
                                              float max_abs_tol, double min_cos, bool check_const_v = false,
                                              float const_v = 0.0f) {
                const size_t n_f = size_t(rows_v) * size_t(n_h) * size_t(kD);
                std::vector<float> h_leg(n_f), h_sm(n_f);
                float worst_d = 0.0f;
                double worst_c = 1.0;
                for (bool use_sc : {true, false}) {
                    float* sc_p = use_sc ? static_cast<float*>(d_score.p) : nullptr;
                    size_t sc_n = use_sc ? kScoreFloats : 0u;
                    set_mxf4_flag(false);
                    CHECK(cudaMemsetAsync(d_out_ref.p, 0x7F, n_f * sizeof(float), st) == cudaSuccess,
                          "M1C-1d memset ref");
                    CHECK(muse_nvfp4_d128::fattn_2seg(dq_p, pk_p, pv_p, sk_p, sv_p, pfx_len, pos_v, rows_v, sc_p,
                                                      sc_n, static_cast<float*>(d_out_ref.p), kD, n_h, n_kv, kScale,
                                                      st),
                          "M1C-1d legacy fattn_2seg declined");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-1d ref sync");
                    CHECK(cudaMemcpy(h_leg.data(), d_out_ref.p, n_f * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "M1C-1d d2h ref");

                    set_mxf4_flag(true);
                    CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, n_f * sizeof(float), st) == cudaSuccess,
                          "M1C-1d memset got");
                    CHECK(muse_nvfp4_d128::fattn_2seg(dq_p, pk_p, pv_p, sk_p, sv_p, pfx_len, pos_v, rows_v, sc_p,
                                                      sc_n, static_cast<float*>(d_out_got.p), kD, n_h, n_kv, kScale,
                                                      st),
                          "M1C-1d mxf4 fattn_2seg declined");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-1d got sync");
                    CHECK(cudaGetLastError() == cudaSuccess, "M1C-1d cuda error");
                    CHECK(cudaMemcpy(h_sm.data(), d_out_got.p, n_f * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "M1C-1d d2h got");

                    bool all_fin = true;
                    for (float v : h_sm) {
                        if (!std::isfinite(v)) {
                            all_fin = false;
                            break;
                        }
                    }
                    CHECK(all_fin, "M1C-1d mxf4 produced NaN/Inf");
                    if (check_const_v) {
                        float ce = 0.0f;
                        for (float v : h_sm) ce = std::max(ce, std::fabs(v - const_v));
                        worst_d = std::max(worst_d, ce);
                        CHECK(ce <= max_abs_tol, "M1C-1d const V mismatch");
                    }
                    bool leg_fin = true;
                    for (float v : h_leg) {
                        if (!std::isfinite(v)) { leg_fin = false; break; }
                    }
                    if (!check_const_v || leg_fin) {
                        const float diff = max_abs_diff_f32(h_sm, h_leg);
                        const double cs = cos_sim(h_sm, h_leg);
                        worst_d = std::max(worst_d, diff);
                        worst_c = std::min(worst_c, cs);
                        if (!(diff <= max_abs_tol) || !(cs >= min_cos)) {
                            std::fprintf(stderr, "DIAG M1C-1d %s use_sc=%d diff=%.6e cos=%.8f\n", tag, (int) use_sc,
                                         diff, cs);
                        }
                        CHECK(diff <= max_abs_tol, "M1C-1d max_abs exceeded tolerance");
                        CHECK(cs >= min_cos, "M1C-1d cosine similarity below threshold");
                    }
                }
                std::printf("  [M1C-1d %s] max_abs=%.3e cos=%.8f PASS\n", tag, worst_d, worst_c);
            };

            ScopedMxf4Guard mxf4_guard;
            const size_t hb = kv_nvfp4_bytes_per_head(kD);  // 72 B

            // (i) NonFiniteUE4M3_7F_FF_80_sm120: K/V scale bytes 0x7F/0xFF/0x80 across pfx & sfx
            {
                constexpr int kRows = 129;
                constexpr int64_t kPos = 513, kPfx = 137;
                constexpr int kKeys = int(kPos) + kRows;
                const size_t pfx_b = size_t(kPfx) * kRowBytes;
                const size_t tot_b = size_t(kKeys) * kRowBytes;
                const size_t sfx_b = tot_b - pfx_b;
                std::vector<uint8_t> kn(h_knv.begin(), h_knv.begin() + ptrdiff_t(tot_b));
                std::vector<uint8_t> vn(h_vnv.begin(), h_vnv.begin() + ptrdiff_t(tot_b));
                for (int r : {0, 7, 63, 64, 136, 137, 255, 512, 640}) {
                    for (int g = 0; g < kNKV; ++g) {
                        const size_t off = (size_t(r) * kNKV + size_t(g)) * hb + 64u;
                        if (r == 64 || r == 137) {
                            static constexpr uint8_t kBad[3] = {0x7Fu, 0xFFu, 0x80u};
                            for (size_t s = 0; s < 8; ++s) {
                                kn[off + s] = kBad[s % 3u];
                                vn[off + s] = kBad[(s + 1u) % 3u];
                            }
                        } else {
                            kn[off + (size_t(r) & 7u)] = 0x7Fu;
                            kn[off + ((size_t(r) + 2u) & 7u)] = 0x80u;
                            kn[off + ((size_t(r) + 4u) & 7u)] = 0xFFu;
                            vn[off + ((size_t(r) + 1u) & 7u)] = 0xFFu;
                            vn[off + ((size_t(r) + 3u) & 7u)] = 0x80u;
                            vn[off + ((size_t(r) + 5u) & 7u)] = 0x7Fu;
                        }
                    }
                }
                DevPtr dpk(d_alloc(pfx_b)), dpv(d_alloc(pfx_b)), dsk(d_alloc(sfx_b)), dsv(d_alloc(sfx_b));
                CHECK(cudaMemcpy(dpk.p, kn.data(), pfx_b, cudaMemcpyHostToDevice) == cudaSuccess, "M1C-1d h2d pk");
                CHECK(cudaMemcpy(dpv.p, vn.data(), pfx_b, cudaMemcpyHostToDevice) == cudaSuccess, "M1C-1d h2d pv");
                CHECK(cudaMemcpy(dsk.p, kn.data() + pfx_b, sfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1d h2d sk");
                CHECK(cudaMemcpy(dsv.p, vn.data() + pfx_b, sfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1d h2d sv");
                compare_mxf4_vs_legacy("NonFiniteUE4M3_7F_FF_80_sm120", static_cast<const float*>(d_q.p),
                                       static_cast<const uint8_t*>(dpk.p), static_cast<const uint8_t*>(dpv.p),
                                       static_cast<const uint8_t*>(dsk.p), static_cast<const uint8_t*>(dsv.p), kPfx,
                                       kPos, kRows, kNH, kNKV, /*max_abs_tol=*/2e-3f, /*min_cos=*/0.9999);
            }

            // (ii) MaxFiniteV2688_Shift25_sm120: full 64-key tile of V=+2688 followed by +25 log2 logit shift
            {
                constexpr int kTotalKeys = 144;
                constexpr int64_t kPfx = 64;
                std::vector<float> q_s(size_t(16) * kNH * kD, 0.0f);
                for (int r = 0; r < 16; ++r) {
                    for (int h = 0; h < kNH; ++h) {
                        q_s[(size_t(r) * kNH + size_t(h)) * kD + 0] = 4.2f;
                    }
                }
                std::vector<uint8_t> kn(size_t(kTotalKeys) * kRowBytes, 0u);
                std::vector<uint8_t> vn(size_t(kTotalKeys) * kRowBytes, 0u);
                std::vector<float> k_hi(kD, 0.0f), v_hi(kD, 0.75f);
                k_hi[0] = 48.0f;  // 4.2 * 48 / sqrt(128) * log2(e) ~= +25.7 log2 shift
                for (int r = 0; r < kTotalKeys; ++r) {
                    for (int g = 0; g < kNKV; ++g) {
                        const size_t off = (size_t(r) * kNKV + size_t(g)) * hb;
                        if (r < 64) {
                            // Exact raw NVFP4 max-finite +2688.0 (E2M1 +6.0 = 0x77, UE4M3 448.0 = 0x7E), K=0
                            std::memset(vn.data() + off, 0x77, 64u);
                            std::memset(vn.data() + off + 64u, 0x7E, 8u);
                        } else {
                            kv_nvfp4_quantize_head_host(k_hi.data(), kD, kn.data() + off);
                            kv_nvfp4_quantize_head_host(v_hi.data(), kD, vn.data() + off);
                        }
                    }
                }
                const size_t pfx_b = size_t(kPfx) * kRowBytes;
                const size_t sfx_b = kn.size() - pfx_b;
                DevPtr dq_s(d_alloc(q_s.size() * sizeof(float)));
                DevPtr dpk(d_alloc(pfx_b)), dpv(d_alloc(pfx_b)), dsk(d_alloc(sfx_b)), dsv(d_alloc(sfx_b));
                CHECK(cudaMemcpy(dq_s.p, q_s.data(), q_s.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                      "M1C-1d v2688 h2d q");
                CHECK(cudaMemcpy(dpk.p, kn.data(), pfx_b, cudaMemcpyHostToDevice) == cudaSuccess, "M1C-1d v2688 pk");
                CHECK(cudaMemcpy(dpv.p, vn.data(), pfx_b, cudaMemcpyHostToDevice) == cudaSuccess, "M1C-1d v2688 pv");
                CHECK(cudaMemcpy(dsk.p, kn.data() + pfx_b, sfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1d v2688 sk");
                CHECK(cudaMemcpy(dsv.p, vn.data() + pfx_b, sfx_b, cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1d v2688 sv");
                // Pure 64x V=+2688 tile (pos=64, rows=8; all keys <= 63 only visible? pos=56+8: row 7 sees all 64)
                compare_mxf4_vs_legacy("MaxFiniteV2688_Tile0_sm120", static_cast<const float*>(dq_s.p), nullptr,
                                       nullptr, static_cast<const uint8_t*>(dpk.p),
                                       static_cast<const uint8_t*>(dpv.p), 0, 56, 8, kNH, kNKV, /*max_abs_tol=*/1.0f,
                                       /*min_cos=*/0.9999, /*check_const_v=*/true, 2688.0f);
                // Full 64-key V=+2688 tile in pfx followed by full 64-key +25.7 log2 shifted tile in sfx (exact ~0.75f)
                compare_mxf4_vs_legacy("MaxFiniteV2688_Shift25_sm120", static_cast<const float*>(dq_s.p),
                                       static_cast<const uint8_t*>(dpk.p), static_cast<const uint8_t*>(dpv.p),
                                       static_cast<const uint8_t*>(dsk.p), static_cast<const uint8_t*>(dsv.p), kPfx,
                                       128, 16, kNH, kNKV, /*max_abs_tol=*/2e-3f, /*min_cos=*/0.9999,
                                       /*check_const_v=*/true, 0.75f);
            }

            // (iii) DiffuseQZero_64K_sm120: Q=0 over 65,536 keys (n_kv=1, n_head=16 -> ~9.4 MiB KV)
            {
                constexpr int kNKV1 = 1, kNH1 = 16;
                constexpr int64_t kPos64k = 65536;
                constexpr int kRows64k = 16;
                constexpr int kKeys64k = int(kPos64k) + kRows64k;
                const size_t rb1 = kv_nvfp4_bytes_per_row(kNKV1, kD);  // 72 B
                std::vector<float> q_z(size_t(kRows64k) * kNH1 * kD, 0.0f);
                std::vector<uint8_t> kn1(size_t(kKeys64k) * rb1);
                std::vector<uint8_t> vn1(size_t(kKeys64k) * rb1);
                std::vector<float> tmp_v(kD);
                for (int r = 0; r < kKeys64k; ++r) {
                    const size_t off = size_t(r) * rb1;
                    // Copy base pattern into K; keep distinct early/late values in V to catch tail drops
                    std::memcpy(kn1.data() + off, h_knv.data() + size_t(r % kMaxKeys) * kRowBytes, rb1);
                    for (int d = 0; d < kD; ++d) {
                        tmp_v[size_t(d)] = (r < 4096) ? 0.5f : ((r >= kKeys64k - 4096) ? -0.5f : rf());
                    }
                    kv_nvfp4_quantize_head_host(tmp_v.data(), kD, vn1.data() + off);
                }
                DevPtr dq_z(d_alloc(q_z.size() * sizeof(float)));
                DevPtr dk1(d_alloc(kn1.size())), dv1(d_alloc(vn1.size()));
                CHECK(cudaMemcpy(dq_z.p, q_z.data(), q_z.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                      "M1C-1d 64k h2d q");
                CHECK(cudaMemcpy(dk1.p, kn1.data(), kn1.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1d 64k h2d k");
                CHECK(cudaMemcpy(dv1.p, vn1.data(), vn1.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-1d 64k h2d v");
                compare_mxf4_vs_legacy("DiffuseQZero_64K_sm120", static_cast<const float*>(dq_z.p), nullptr, nullptr,
                                       static_cast<const uint8_t*>(dk1.p), static_cast<const uint8_t*>(dv1.p), 0,
                                       kPos64k, kRows64k, kNH1, kNKV1, /*max_abs_tol=*/1e-3f, /*min_cos=*/0.9999);
            }

            // (iv) muse_nvfp4_d128 override=0 rollback gate still executes cleanly via legacy path
            {
                muse_nvfp4_d128::set_enabled_for_test(0);
                set_mxf4_flag(true);
                CHECK(muse_nvfp4_d128::fattn_2seg(static_cast<const float*>(d_q.p), nullptr, nullptr,
                                                  static_cast<const uint8_t*>(d_k_full.p),
                                                  static_cast<const uint8_t*>(d_v_full.p), 0, 513, 16,
                                                  static_cast<float*>(d_score.p), kScoreFloats,
                                                  static_cast<float*>(d_out_got.p), kD, kNH, kNKV, kScale, st),
                      "M1C-1d override=0 fallback declined");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-1d override=0 sync");
            }
        }
    }

    // ---- 2. fdec_2seg direct parity (static pos, dynamic at, Split-K, CUDA Graph capture/replay) ----
    float worst_fdec = 0.0f;
    float worst_graph = 0.0f;
    {
        const int fdec_rows[] = {1, 4, 8, 16};
        const int64_t fdec_pos[] = {0, 37, 256, 512};
        const int64_t pfx_lens[] = {0, 37, 128};
        for (int64_t pfx_len : pfx_lens) {
            prepare_2seg(pfx_len);
            const uint8_t* pk = pfx_len > 0 ? static_cast<const uint8_t*>(d_pfx_k.p) : nullptr;
            const uint8_t* pv = pfx_len > 0 ? static_cast<const uint8_t*>(d_pfx_v.p) : nullptr;
            const uint8_t* sk = static_cast<const uint8_t*>(pfx_len > 0 ? d_sfx_k.p : d_k_full.p);
            const uint8_t* sv = static_cast<const uint8_t*>(pfx_len > 0 ? d_sfx_v.p : d_v_full.p);
            for (int64_t pos : fdec_pos) {
                for (int rows : fdec_rows) {
                    const size_t n_floats = size_t(rows) * kNH * kD;
                    q4_attend_nvfp4(static_cast<const float*>(d_q.p), static_cast<const uint8_t*>(d_k_full.p),
                                    static_cast<const uint8_t*>(d_v_full.p), pos, rows,
                                    static_cast<float*>(d_out_ref.p), static_cast<float*>(d_score.p), kScoreFloats,
                                    kD, kNH, kNKV, kScale, st, false, nullptr, 0, 0, nullptr);
                    std::vector<float> h_ref(n_floats), h_got(n_floats);
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C fdec ref sync");
                    CHECK(cudaMemcpy(h_ref.data(), d_out_ref.p, n_floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "M1C fdec d2h ref");

                    const long long h_at_pair[2] = {(long long) pos, (long long) pos};
                    CHECK(cudaMemcpy(d_at.p, h_at_pair, sizeof(h_at_pair), cudaMemcpyHostToDevice) == cudaSuccess,
                          "M1C fdec h2d at");
                    for (int mode = 0; mode < 3; ++mode) {
                        // mode 0: static pos + Split-K; mode 1: static pos + single-split; mode 2: dynamic at + Split-K
                        const bool use_at = (mode == 2);
                        const bool use_sc = (mode != 1);
                        CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, n_floats * sizeof(float), st) == cudaSuccess,
                              "M1C fdec memset");
                        CHECK(muse_nvfp4_d128::fdec_2seg(
                                  static_cast<const float*>(d_q.p), pk, pv, sk, sv, pfx_len, use_at ? 0 : pos, rows,
                                  use_sc ? static_cast<float*>(d_score.p) : nullptr, use_sc ? kScoreFloats : 0u,
                                  static_cast<float*>(d_out_got.p), kD, kNH, kNKV, kScale,
                                  use_at ? static_cast<const long long*>(d_at.p) : nullptr, use_at ? 640 : 0, st),
                              "M1C fdec_2seg unexpectedly declined");
                        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C fdec sync");
                        CHECK(cudaGetLastError() == cudaSuccess, "M1C fdec cuda error");
                        CHECK(cudaMemcpy(h_got.data(), d_out_got.p, n_floats * sizeof(float),
                                         cudaMemcpyDeviceToHost) == cudaSuccess,
                              "M1C fdec d2h got");
                        const float diff = max_abs_diff_f32(h_got, h_ref);
                        worst_fdec = std::max(worst_fdec, diff);
                        if (!(diff < 2e-2f)) {
                            std::fprintf(stderr,
                                         "DIAG M1C fdec pfx=%lld pos=%lld rows=%d mode=%d diff=%.6e\n",
                                         (long long) pfx_len, (long long) pos, rows, mode, diff);
                        }
                        CHECK(diff < 2e-2f, "M1C fdec_2seg FP32 parity exceeded 2e-2");
                    }
                }
            }
        }

        // CUDA Graph capture & replay with dynamic device `at` across 3 positions (including 0-suffix boundary)
        prepare_2seg(128);
        constexpr int kGRows = 4;
        constexpr size_t kGFloats = size_t(kGRows) * kNH * kD;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "M1C graph begin capture");
        CHECK(muse_nvfp4_d128::fdec_2seg(
                  static_cast<const float*>(d_q.p), static_cast<const uint8_t*>(d_pfx_k.p),
                  static_cast<const uint8_t*>(d_pfx_v.p), static_cast<const uint8_t*>(d_sfx_k.p),
                  static_cast<const uint8_t*>(d_sfx_v.p), 128, 0, kGRows, static_cast<float*>(d_score.p), kScoreFloats,
                  static_cast<float*>(d_out_got.p), kD, kNH, kNKV, kScale,
                  static_cast<const long long*>(d_at.p), 640, st),
              "M1C fdec_2seg graph capture launch failed");
        CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess && graph != nullptr, "M1C graph end capture");
        CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr, "M1C graph inst");
        for (int64_t rpos : {int64_t(128), int64_t(165), int64_t(512)}) {
            const long long h_at_pair[2] = {(long long) rpos, (long long) rpos};
            CHECK(cudaMemcpyAsync(d_at.p, h_at_pair, sizeof(h_at_pair), cudaMemcpyHostToDevice, st) == cudaSuccess,
                  "M1C graph h2d at");
            CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, kGFloats * sizeof(float), st) == cudaSuccess, "M1C graph memset");
            CHECK(cudaGraphLaunch(exec, st) == cudaSuccess, "M1C graph launch");
            q4_attend_nvfp4(static_cast<const float*>(d_q.p), static_cast<const uint8_t*>(d_k_full.p),
                            static_cast<const uint8_t*>(d_v_full.p), rpos, kGRows, static_cast<float*>(d_out_ref.p),
                            static_cast<float*>(d_score.p), kScoreFloats, kD, kNH, kNKV, kScale, st, false, nullptr, 0,
                            0, nullptr);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C graph sync");
            std::vector<float> h_ref(kGFloats), h_got(kGFloats);
            CHECK(cudaMemcpy(h_ref.data(), d_out_ref.p, kGFloats * sizeof(float), cudaMemcpyDeviceToHost) ==
                      cudaSuccess,
                  "M1C graph d2h ref");
            CHECK(cudaMemcpy(h_got.data(), d_out_got.p, kGFloats * sizeof(float), cudaMemcpyDeviceToHost) ==
                      cudaSuccess,
                  "M1C graph d2h got");
            const float diff = max_abs_diff_f32(h_got, h_ref);
            worst_graph = std::max(worst_graph, diff);
            CHECK(diff < 2e-2f, "M1C fdec_2seg CUDA Graph replay parity exceeded 2e-2");
        }
        (void) cudaGraphExecDestroy(exec);
        (void) cudaGraphDestroy(graph);
        std::printf("  [M1C-2] fdec_2seg (static/at/Split-K/Graph) max_abs=%.3e graph_max=%.3e PASS\n", worst_fdec,
                    worst_graph);

        // ---- 2b. fdec_2seg wave-aligned k64 (c<=8) / 2 tok/warp k32 (c=9..16) parity vs legacy ----
        {
            struct WaveTierGuard {
                cuda_detail::CudaTierDefaults prev_def = cuda_detail::active_cuda_tier_defaults();
                int prev_nv4_ov = muse_nvfp4_d128::override_for_test();
                int prev_auto_ov = cuda_detail::detail::cuda_autotune_override_ref().load(std::memory_order_acquire);
                WaveTierGuard() {
                    muse_nvfp4_d128::set_enabled_for_test(1);
                    cuda_detail::set_cuda_autotune_override_for_test(1);
                }
                ~WaveTierGuard() {
                    cuda_detail::set_active_cuda_tier_defaults(prev_def);
                    muse_nvfp4_d128::set_enabled_for_test(prev_nv4_ov);
                    cuda_detail::set_cuda_autotune_override_for_test(prev_auto_ov);
                }
            } wguard;

            auto all_finite = [](const std::vector<float>& v) -> bool {
                for (float x : v) {
                    if (!std::isfinite(x)) return false;
                }
                return true;
            };

            cuda_detail::CudaTierDefaults d_leg{};
            d_leg.muse_nvfp4_d128 = true;
            d_leg.muse_fdec_wave_k64 = false;
            cuda_detail::CudaTierDefaults d_wave = d_leg;
            d_wave.muse_fdec_wave_k64 = true;

            // Cold CUDA Graph capture pre-warm regression check (runs BEFORE any eager wave fdec_2seg
            // call while ensure_wave_k64_smem_attr() state[dev] is still 0).
            {
                prepare_2seg(128);
                constexpr int64_t kColdPos = 256;
                constexpr size_t kC1Floats = size_t(kNH) * kD;
                const long long h_at_g[2] = {(long long) kColdPos, (long long) kColdPos};
                CHECK(cudaMemcpy(d_at.p, h_at_g, sizeof(h_at_g), cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C-2b cold h2d at");

                // 1. Legacy reference (c=1, dynamic at).
                cuda_detail::set_active_cuda_tier_defaults(d_leg);
                CHECK(cudaMemsetAsync(d_out_ref.p, 0x7F, kC1Floats * sizeof(float), st) == cudaSuccess,
                      "M1C-2b cold leg memset");
                CHECK(muse_nvfp4_d128::fdec_2seg(
                          static_cast<const float*>(d_q.p), static_cast<const uint8_t*>(d_pfx_k.p),
                          static_cast<const uint8_t*>(d_pfx_v.p), static_cast<const uint8_t*>(d_sfx_k.p),
                          static_cast<const uint8_t*>(d_sfx_v.p), 128, 0, 1, static_cast<float*>(d_score.p),
                          kScoreFloats, static_cast<float*>(d_out_ref.p), kD, kNH, kNKV, kScale,
                          static_cast<const long long*>(d_at.p), 640, st),
                      "M1C-2b cold leg fdec_2seg declined");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-2b cold leg sync");
                std::vector<float> h_leg_g(kC1Floats);
                CHECK(cudaMemcpy(h_leg_g.data(), d_out_ref.p, kC1Floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "M1C-2b cold leg d2h");

                // 2. Enable muse_fdec_wave_k64 and probe cold capture: must refuse cudaFuncSetAttribute
                //    inside capture without invalidating capture.
                cuda_detail::set_active_cuda_tier_defaults(d_wave);
                cudaGraph_t cold_g = nullptr;
                CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                      "M1C-2b cold capture begin");
                CHECK(!muse_nvfp4_d128::prewarm_fdec_wave(st),
                      "M1C-2b cold prewarm_fdec_wave must return false inside capture before prewarm");
                CHECK(cudaStreamEndCapture(st, &cold_g) == cudaSuccess && cold_g != nullptr,
                      "M1C-2b cold capture end");
                (void) cudaGraphDestroy(cold_g);

                // 3. Pre-warm outside capture: must succeed when device supports >= 51200 B opt-in SMEM.
                int dev_g = 0;
                int max_optin = 0;
                CHECK(cudaGetDevice(&dev_g) == cudaSuccess, "M1C-2b cold cudaGetDevice");
                const bool optin_ok =
                    cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_g) == cudaSuccess &&
                    max_optin >= 51200;
                const bool warmed = muse_nvfp4_d128::prewarm_fdec_wave(st);
                if (optin_ok) {
                    CHECK(warmed, "M1C-2b prewarm_fdec_wave outside capture failed with max_optin >= 51200");
                }

                // 4. Capture CUDA Graph with pre-warmed wave k64, instantiate, launch, and verify parity.
                cudaGraph_t wave_g = nullptr;
                cudaGraphExec_t wave_exec = nullptr;
                CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                      "M1C-2b wave capture begin");
                if (optin_ok) {
                    CHECK(muse_nvfp4_d128::prewarm_fdec_wave(st),
                          "M1C-2b prewarm_fdec_wave must return true inside capture once pre-warmed");
                }
                CHECK(muse_nvfp4_d128::fdec_2seg(
                          static_cast<const float*>(d_q.p), static_cast<const uint8_t*>(d_pfx_k.p),
                          static_cast<const uint8_t*>(d_pfx_v.p), static_cast<const uint8_t*>(d_sfx_k.p),
                          static_cast<const uint8_t*>(d_sfx_v.p), 128, 0, 1, static_cast<float*>(d_score.p),
                          kScoreFloats, static_cast<float*>(d_out_got.p), kD, kNH, kNKV, kScale,
                          static_cast<const long long*>(d_at.p), 640, st),
                      "M1C-2b wave graph capture fdec_2seg declined");
                CHECK(cudaStreamEndCapture(st, &wave_g) == cudaSuccess && wave_g != nullptr,
                      "M1C-2b wave capture end");
                CHECK(cudaGraphInstantiateWithFlags(&wave_exec, wave_g, 0) == cudaSuccess && wave_exec != nullptr,
                      "M1C-2b wave graph inst");
                CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, kC1Floats * sizeof(float), st) == cudaSuccess,
                      "M1C-2b wave graph memset");
                CHECK(cudaGraphLaunch(wave_exec, st) == cudaSuccess, "M1C-2b wave graph launch");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C-2b wave graph sync");
                CHECK(cudaGetLastError() == cudaSuccess, "M1C-2b wave graph cuda error");
                std::vector<float> h_wave_g(kC1Floats);
                CHECK(cudaMemcpy(h_wave_g.data(), d_out_got.p, kC1Floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "M1C-2b wave graph d2h");
                CHECK(all_finite(h_leg_g) && all_finite(h_wave_g), "M1C-2b wave graph non-finite output");
                const float diff_g = max_abs_diff_f32(h_wave_g, h_leg_g);
                if (!(diff_g <= 1e-3f)) {
                    std::fprintf(stderr, "DIAG M1C-2b wave graph diff=%.6e\n", diff_g);
                }
                CHECK(diff_g <= 1e-3f, "M1C-2b wave graph parity vs legacy exceeded 1e-3");
                (void) cudaGraphExecDestroy(wave_exec);
                (void) cudaGraphDestroy(wave_g);
            }

            float worst_wave = 0.0f;
            const int wave_rows[] = {1, 8, 9, 13, 15, 17, 25};
            for (int64_t pfx_len : {int64_t(0), int64_t(128)}) {
                prepare_2seg(pfx_len);
                const uint8_t* pk = pfx_len > 0 ? static_cast<const uint8_t*>(d_pfx_k.p) : nullptr;
                const uint8_t* pv = pfx_len > 0 ? static_cast<const uint8_t*>(d_pfx_v.p) : nullptr;
                const uint8_t* sk = static_cast<const uint8_t*>(pfx_len > 0 ? d_sfx_k.p : d_k_full.p);
                const uint8_t* sv = static_cast<const uint8_t*>(pfx_len > 0 ? d_sfx_v.p : d_v_full.p);
                const int64_t pos = 256;
                const long long h_at_pair[2] = {(long long) pos, (long long) pos};
                CHECK(cudaMemcpy(d_at.p, h_at_pair, sizeof(h_at_pair), cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C wave h2d at");
                for (int rows : wave_rows) {
                    const size_t n_floats = size_t(rows) * kNH * kD;
                    std::vector<float> h_leg(n_floats), h_wave(n_floats);
                    const int n_modes = (rows <= 16) ? 2 : 1;  // mode 0: static pos, mode 1: dynamic at
                    for (int mode = 0; mode < n_modes; ++mode) {
                        const bool use_at = (mode == 1);
                        cuda_detail::set_active_cuda_tier_defaults(d_leg);
                        CHECK(cudaMemsetAsync(d_out_ref.p, 0x7F, n_floats * sizeof(float), st) == cudaSuccess,
                              "M1C wave leg memset");
                        CHECK(muse_nvfp4_d128::fdec_2seg(
                                  static_cast<const float*>(d_q.p), pk, pv, sk, sv, pfx_len, use_at ? 0 : pos, rows,
                                  static_cast<float*>(d_score.p), kScoreFloats, static_cast<float*>(d_out_ref.p), kD,
                                  kNH, kNKV, kScale, use_at ? static_cast<const long long*>(d_at.p) : nullptr,
                                  use_at ? 640 : 0, st),
                              "M1C wave leg fdec_2seg declined");

                        cuda_detail::set_active_cuda_tier_defaults(d_wave);
                        CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, n_floats * sizeof(float), st) == cudaSuccess,
                              "M1C wave on memset");
                        CHECK(muse_nvfp4_d128::fdec_2seg(
                                  static_cast<const float*>(d_q.p), pk, pv, sk, sv, pfx_len, use_at ? 0 : pos, rows,
                                  static_cast<float*>(d_score.p), kScoreFloats, static_cast<float*>(d_out_got.p), kD,
                                  kNH, kNKV, kScale, use_at ? static_cast<const long long*>(d_at.p) : nullptr,
                                  use_at ? 640 : 0, st),
                              "M1C wave on fdec_2seg declined");

                        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C wave sync");
                        CHECK(cudaGetLastError() == cudaSuccess, "M1C wave cuda error");
                        CHECK(cudaMemcpy(h_leg.data(), d_out_ref.p, n_floats * sizeof(float),
                                         cudaMemcpyDeviceToHost) == cudaSuccess,
                              "M1C wave d2h leg");
                        CHECK(cudaMemcpy(h_wave.data(), d_out_got.p, n_floats * sizeof(float),
                                         cudaMemcpyDeviceToHost) == cudaSuccess,
                              "M1C wave d2h wave");
                        CHECK(all_finite(h_leg) && all_finite(h_wave), "M1C wave non-finite output");
                        const float diff = max_abs_diff_f32(h_wave, h_leg);
                        worst_wave = std::max(worst_wave, diff);
                        if (!(diff <= 1e-3f)) {
                            std::fprintf(stderr, "DIAG M1C wave pfx=%lld rows=%d mode=%d diff=%.6e\n",
                                         (long long) pfx_len, rows, mode, diff);
                        }
                        CHECK(diff <= 1e-3f, "M1C wave vs legacy parity exceeded 1e-3");
                    }
                }
            }

            // Tiled join_nvfp4_d128_body (n_splits > 128) using kv_heads=1 when GPU has > 128 SMs.
            int dev = 0;
            int sm_count = 0;
            float worst_tjoin = 0.0f;
            bool ran_tjoin = false;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                sm_count > 128) {
                ran_tjoin = true;
                constexpr int kNH1 = 16;
                constexpr int kNKV1 = 1;
                constexpr size_t kRB1 = kv_nvfp4_bytes_per_row(kNKV1, kD);  // 72 B
                const int target_splits = std::min(sm_count, 256);
                const int64_t pos_big = int64_t(target_splits) * 64 + 13;
                const int keys_big = int(pos_big) + 1;
                std::vector<uint8_t> h_k1(size_t(keys_big) * kRB1), h_v1(size_t(keys_big) * kRB1);
                std::vector<float> tmp_h(kD);
                for (int r = 0; r < keys_big; ++r) {
                    for (int d = 0; d < kD; ++d) tmp_h[(size_t) d] = rf();
                    kv_nvfp4_quantize_head_host(tmp_h.data(), kD, h_k1.data() + size_t(r) * kRB1);
                    for (int d = 0; d < kD; ++d) tmp_h[(size_t) d] = rf();
                    kv_nvfp4_quantize_head_host(tmp_h.data(), kD, h_v1.data() + size_t(r) * kRB1);
                }
                DevPtr d_k1(d_alloc(h_k1.size()));
                DevPtr d_v1(d_alloc(h_v1.size()));
                CHECK(cudaMemcpy(d_k1.p, h_k1.data(), h_k1.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C tjoin h2d k1");
                CHECK(cudaMemcpy(d_v1.p, h_v1.data(), h_v1.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "M1C tjoin h2d v1");
                constexpr int64_t kPfxBig = 137;
                const size_t pfx_b1 = size_t(kPfxBig) * kRB1;
                for (int64_t pfx_len : {int64_t(0), kPfxBig}) {
                    const uint8_t* pk = pfx_len > 0 ? static_cast<const uint8_t*>(d_k1.p) : nullptr;
                    const uint8_t* pv = pfx_len > 0 ? static_cast<const uint8_t*>(d_v1.p) : nullptr;
                    const uint8_t* sk = static_cast<const uint8_t*>(d_k1.p) + (pfx_len > 0 ? pfx_b1 : 0u);
                    const uint8_t* sv = static_cast<const uint8_t*>(d_v1.p) + (pfx_len > 0 ? pfx_b1 : 0u);
                    constexpr size_t kN1 = size_t(kNH1) * kD;
                    std::vector<float> h_leg(kN1), h_wave(kN1);
                    cuda_detail::set_active_cuda_tier_defaults(d_leg);
                    CHECK(cudaMemsetAsync(d_out_ref.p, 0x7F, kN1 * sizeof(float), st) == cudaSuccess,
                          "M1C tjoin leg memset");
                    CHECK(muse_nvfp4_d128::fdec_2seg(
                              static_cast<const float*>(d_q.p), pk, pv, sk, sv, pfx_len, pos_big, 1,
                              static_cast<float*>(d_score.p), kScoreFloats, static_cast<float*>(d_out_ref.p), kD,
                              kNH1, kNKV1, kScale, nullptr, 0, st),
                          "M1C tjoin leg declined");
                    cuda_detail::set_active_cuda_tier_defaults(d_wave);
                    CHECK(cudaMemsetAsync(d_out_got.p, 0x7F, kN1 * sizeof(float), st) == cudaSuccess,
                          "M1C tjoin wave memset");
                    CHECK(muse_nvfp4_d128::fdec_2seg(
                              static_cast<const float*>(d_q.p), pk, pv, sk, sv, pfx_len, pos_big, 1,
                              static_cast<float*>(d_score.p), kScoreFloats, static_cast<float*>(d_out_got.p), kD,
                              kNH1, kNKV1, kScale, nullptr, 0, st),
                          "M1C tjoin wave declined");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C tjoin sync");
                    CHECK(cudaGetLastError() == cudaSuccess, "M1C tjoin cuda error");
                    CHECK(cudaMemcpy(h_leg.data(), d_out_ref.p, kN1 * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "M1C tjoin d2h leg");
                    CHECK(cudaMemcpy(h_wave.data(), d_out_got.p, kN1 * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "M1C tjoin d2h wave");
                    CHECK(all_finite(h_leg) && all_finite(h_wave), "M1C tjoin non-finite output");
                    const float diff = max_abs_diff_f32(h_wave, h_leg);
                    worst_tjoin = std::max(worst_tjoin, diff);
                    CHECK(diff <= 1e-3f, "M1C tjoin wave vs legacy parity exceeded 1e-3");
                }
            } else {
                (void) cudaGetLastError();
                std::printf("  [M1C-2b] tiled join (n_splits>128) SKIP (sm_count=%d <= 128)\n", sm_count);
            }
            std::printf("  [M1C-2b] fdec_2seg wave vs legacy (odd c/rows>16/2-seg/tjoin=%s) max_abs=%.3e tjoin=%.3e PASS\n",
                        ran_tjoin ? "on" : "skip", worst_wave, worst_tjoin);
        }
    }

    // ---- 3. store_rows_pfx bit-exactness vs q4_kv_store_nvfp4 + immutable prefix skip ----
    {
        constexpr int kSRows = 8;
        constexpr int kCapRows = 200;
        const long long pfx_l[kSRows] = {0, 0, 32, 32, 64, 64, 128, 128};
        const long long log_pos[kSRows] = {0, 5, 10 /*skip*/, 32, 63 /*skip*/, 70, 128, 140};

        std::vector<float> h_kin(size_t(kSRows) * kNKV * kD), h_vin(size_t(kSRows) * kNKV * kD);
        for (float& x : h_kin) x = rf();
        for (float& x : h_vin) x = rf();
        long long h_at8[kSRows * 2];
        for (int r = 0; r < kSRows; ++r) {
            h_at8[2 * r] = log_pos[r];
            h_at8[2 * r + 1] = log_pos[r];
        }

        DevPtr d_kin(d_alloc(h_kin.size() * sizeof(float)));
        DevPtr d_vin(d_alloc(h_vin.size() * sizeof(float)));
        DevPtr d_kref(d_alloc(size_t(kSRows) * kRowBytes));
        DevPtr d_vref(d_alloc(size_t(kSRows) * kRowBytes));
        CHECK(cudaMemcpy(d_kin.p, h_kin.data(), h_kin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "M1C store h2d k");
        CHECK(cudaMemcpy(d_vin.p, h_vin.data(), h_vin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "M1C store h2d v");
        CHECK(cudaMemcpy(d_at.p, h_at8, sizeof(h_at8), cudaMemcpyHostToDevice) == cudaSuccess, "M1C store h2d at");

        q4_kv_store_nvfp4(static_cast<const float*>(d_kin.p), static_cast<const float*>(d_vin.p),
                          static_cast<uint8_t*>(d_kref.p), static_cast<uint8_t*>(d_vref.p), kNKV, kD, 0, kSRows, st,
                          0);

        std::vector<DevPtr> d_sk, d_sv;
        muse_nvfp4_d128::RowsPfx rows_pfx;
        for (int r = 0; r < kSRows; ++r) {
            d_sk.emplace_back(d_alloc(size_t(kCapRows) * kRowBytes));
            d_sv.emplace_back(d_alloc(size_t(kCapRows) * kRowBytes));
            CHECK(cudaMemset(d_sk.back().p, 0xA5, size_t(kCapRows) * kRowBytes) == cudaSuccess, "M1C store memset k");
            CHECK(cudaMemset(d_sv.back().p, 0xA5, size_t(kCapRows) * kRowBytes) == cudaSuccess, "M1C store memset v");
            rows_pfx.k[r] = static_cast<uint8_t*>(d_sk.back().p);
            rows_pfx.v[r] = static_cast<uint8_t*>(d_sv.back().p);
            rows_pfx.pfx_len[r] = pfx_l[r];
        }
        muse_nvfp4_d128::store_rows_pfx(static_cast<const float*>(d_kin.p), static_cast<const float*>(d_vin.p),
                                        rows_pfx, kNKV, kD, static_cast<const long long*>(d_at.p), kSRows, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C store sync");
        CHECK(cudaGetLastError() == cudaSuccess, "M1C store cuda error");

        std::vector<uint8_t> h_kref(size_t(kSRows) * kRowBytes), h_vref(size_t(kSRows) * kRowBytes);
        CHECK(cudaMemcpy(h_kref.data(), d_kref.p, h_kref.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
              "M1C store d2h kref");
        CHECK(cudaMemcpy(h_vref.data(), d_vref.p, h_vref.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
              "M1C store d2h vref");

        std::vector<uint8_t> h_buf_k(size_t(kCapRows) * kRowBytes), h_buf_v(size_t(kCapRows) * kRowBytes);
        const std::vector<uint8_t> sentinel_row(kRowBytes, 0xA5);
        for (int r = 0; r < kSRows; ++r) {
            CHECK(cudaMemcpy(h_buf_k.data(), d_sk[(size_t) r].p, h_buf_k.size(), cudaMemcpyDeviceToHost) ==
                      cudaSuccess,
                  "M1C store d2h sk");
            CHECK(cudaMemcpy(h_buf_v.data(), d_sv[(size_t) r].p, h_buf_v.size(), cudaMemcpyDeviceToHost) ==
                      cudaSuccess,
                  "M1C store d2h sv");
            const bool should_skip = (pfx_l[r] > 0 && log_pos[r] < pfx_l[r]);
            const int dst_row = should_skip ? -1 : int(pfx_l[r] > 0 ? (log_pos[r] - pfx_l[r]) : log_pos[r]);
            for (int row = 0; row < kCapRows; ++row) {
                const uint8_t* kp = h_buf_k.data() + size_t(row) * kRowBytes;
                const uint8_t* vp = h_buf_v.data() + size_t(row) * kRowBytes;
                if (row == dst_row) {
                    CHECK(std::memcmp(kp, h_kref.data() + size_t(r) * kRowBytes, kRowBytes) == 0,
                          "M1C store_rows_pfx K not bit-exact vs q4_kv_store_nvfp4");
                    CHECK(std::memcmp(vp, h_vref.data() + size_t(r) * kRowBytes, kRowBytes) == 0,
                          "M1C store_rows_pfx V not bit-exact vs q4_kv_store_nvfp4");
                } else {
                    CHECK(std::memcmp(kp, sentinel_row.data(), kRowBytes) == 0,
                          "M1C store_rows_pfx corrupted untouched K row");
                    CHECK(std::memcmp(vp, sentinel_row.data(), kRowBytes) == 0,
                          "M1C store_rows_pfx corrupted untouched V row");
                }
            }
        }
        std::printf("  [M1C-3] store_rows_pfx (bit-exact + immutable prefix skip) PASS\n");
    }

    // ---- 4. attend_seqs_2seg & cascade_group_run multi-seq parity (10 seqs, pfx_len=300, mixed m=1..4) ----
    float worst_seqs = 0.0f;
    float worst_casc = 0.0f;
    {
        constexpr int kNSeqs = 10;
        constexpr int64_t kPfxLen = 300;  // >= 256, non-multiple of 32 (tile-straddling!)
        const int seq_toks[kNSeqs] = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2};
        const int sfx_prev[kNSeqs] = {0, 1, 5, 13, 17, 29, 32, 37, 41, 45};
        int total_rows = 0;
        for (int s = 0; s < kNSeqs; ++s) total_rows += seq_toks[s];  // 23 <= 32

        std::vector<uint8_t> hp_k, hp_v;
        quantize_rows((int) kPfxLen, hp_k, hp_v);
        DevPtr dp_k(d_alloc(hp_k.size())), dp_v(d_alloc(hp_v.size()));
        CHECK(cudaMemcpy(dp_k.p, hp_k.data(), hp_k.size(), cudaMemcpyHostToDevice) == cudaSuccess, "M1C mseq pfx k");
        CHECK(cudaMemcpy(dp_v.p, hp_v.data(), hp_v.size(), cudaMemcpyHostToDevice) == cudaSuccess, "M1C mseq pfx v");

        std::vector<float> hq_all(size_t(total_rows) * kNH * kD);
        for (float& x : hq_all) x = rf();
        DevPtr dq_all(d_alloc(hq_all.size() * sizeof(float)));
        CHECK(cudaMemcpy(dq_all.p, hq_all.data(), hq_all.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                  cudaSuccess,
              "M1C mseq q");

        DevPtr dout_seqs(d_alloc(hq_all.size() * sizeof(float)));
        DevPtr dout_casc(d_alloc(hq_all.size() * sizeof(float)));
        std::vector<float> href_all(hq_all.size());
        std::vector<DevPtr> ds_k, ds_v;
        std::vector<long long> hat_all(size_t(total_rows) * 2);

        muse_nvfp4_d128::Seqs2Seg seqs_desc{};
        seqs_desc.n = kNSeqs;
        muse_nvfp4_d128::CascadeGroup casc_grp{};
        casc_grp.pfx_k = static_cast<const uint8_t*>(dp_k.p);
        casc_grp.pfx_v = static_cast<const uint8_t*>(dp_v.p);
        casc_grp.pfx_len = kPfxLen;
        casc_grp.n_rows = total_rows;
        casc_grp.n_seqs = kNSeqs;

        int row0 = 0;
        for (int s = 0; s < kNSeqs; ++s) {
            const int c = seq_toks[s];
            const int sfx_total = sfx_prev[s] + c;
            std::vector<uint8_t> hs_k, hs_v;
            quantize_rows(sfx_total, hs_k, hs_v);
            ds_k.emplace_back(d_alloc(hs_k.size()));
            ds_v.emplace_back(d_alloc(hs_v.size()));
            CHECK(cudaMemcpy(ds_k.back().p, hs_k.data(), hs_k.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "M1C mseq sfx k");
            CHECK(cudaMemcpy(ds_v.back().p, hs_v.data(), hs_v.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "M1C mseq sfx v");

            // Reference on concatenated [pfx || sfx]
            std::vector<uint8_t> hfull_k(hp_k.size() + hs_k.size()), hfull_v(hp_v.size() + hs_v.size());
            std::memcpy(hfull_k.data(), hp_k.data(), hp_k.size());
            std::memcpy(hfull_k.data() + hp_k.size(), hs_k.data(), hs_k.size());
            std::memcpy(hfull_v.data(), hp_v.data(), hp_v.size());
            std::memcpy(hfull_v.data() + hp_v.size(), hs_v.data(), hs_v.size());
            DevPtr dfull_k(d_alloc(hfull_k.size())), dfull_v(d_alloc(hfull_v.size()));
            CHECK(cudaMemcpy(dfull_k.p, hfull_k.data(), hfull_k.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "M1C mseq full k");
            CHECK(cudaMemcpy(dfull_v.p, hfull_v.data(), hfull_v.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "M1C mseq full v");

            const size_t q_off = size_t(row0) * kNH * kD;
            const size_t c_floats = size_t(c) * kNH * kD;
            q4_attend_nvfp4(static_cast<const float*>(dq_all.p) + q_off, static_cast<const uint8_t*>(dfull_k.p),
                            static_cast<const uint8_t*>(dfull_v.p), kPfxLen + sfx_prev[s], c,
                            static_cast<float*>(d_out_ref.p), static_cast<float*>(d_score.p), kScoreFloats, kD, kNH,
                            kNKV, kScale, st, false, nullptr, 0, 0, nullptr);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C mseq ref sync");
            CHECK(cudaMemcpy(href_all.data() + q_off, d_out_ref.p, c_floats * sizeof(float), cudaMemcpyDeviceToHost) ==
                      cudaSuccess,
                  "M1C mseq ref d2h");

            for (int t = 0; t < c; ++t) {
                hat_all[size_t(2 * (row0 + t))] = (long long) (kPfxLen + sfx_prev[s] + t);
                hat_all[size_t(2 * (row0 + t) + 1)] = (long long) (kPfxLen + sfx_prev[s] + t);
            }

            seqs_desc.q[s] = static_cast<const float*>(dq_all.p) + q_off;
            seqs_desc.out[s] = static_cast<float*>(dout_seqs.p) + q_off;
            seqs_desc.sfx_k[s] = static_cast<const uint8_t*>(ds_k.back().p);
            seqs_desc.sfx_v[s] = static_cast<const uint8_t*>(ds_v.back().p);
            seqs_desc.pfx_k[s] = static_cast<const uint8_t*>(dp_k.p);
            seqs_desc.pfx_v[s] = static_cast<const uint8_t*>(dp_v.p);
            seqs_desc.pfx_len[s] = (long long) kPfxLen;
            seqs_desc.keys[s] = (int) (kPfxLen + sfx_total);
            seqs_desc.tokens[s] = c;

            casc_grp.sfx_k[s] = static_cast<const uint8_t*>(ds_k.back().p);
            casc_grp.sfx_v[s] = static_cast<const uint8_t*>(ds_v.back().p);
            casc_grp.seq_row0[s] = row0;
            casc_grp.seq_tokens[s] = c;
            casc_grp.seq_sfx_sized[s] = sfx_total;
            for (int t = 0; t < c; ++t) {
                const int rr = row0 + t;
                casc_grp.q[rr] = static_cast<const float*>(dq_all.p) + size_t(rr) * kNH * kD;
                casc_grp.out[rr] = static_cast<float*>(dout_casc.p) + size_t(rr) * kNH * kD;
            }
            row0 += c;
        }
        CHECK(cudaMemcpy(d_at.p, hat_all.data(), hat_all.size() * sizeof(long long), cudaMemcpyHostToDevice) ==
                  cudaSuccess,
              "M1C mseq h2d at");
        for (int s = 0; s < kNSeqs; ++s) {
            const long long* at_s = static_cast<const long long*>(d_at.p) + 2 * casc_grp.seq_row0[s];
            seqs_desc.at[s] = at_s;
            casc_grp.at[s] = at_s;
        }

        CHECK(cudaMemsetAsync(dout_seqs.p, 0x7F, hq_all.size() * sizeof(float), st) == cudaSuccess, "M1C seqs memset");
        CHECK(muse_nvfp4_d128::attend_seqs_2seg_plan(seqs_desc, static_cast<float*>(d_score.p), kScoreFloats, kD, kNH,
                                                     kNKV),
              "M1C attend_seqs_2seg_plan failed");
        muse_nvfp4_d128::attend_seqs_2seg(seqs_desc, kD, kNH, kNKV, kScale, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C seqs sync");
        CHECK(cudaGetLastError() == cudaSuccess, "M1C seqs cuda error");
        std::vector<float> hgot_seqs(hq_all.size());
        CHECK(cudaMemcpy(hgot_seqs.data(), dout_seqs.p, hq_all.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                  cudaSuccess,
              "M1C seqs d2h");
        worst_seqs = max_abs_diff_f32(hgot_seqs, href_all);
        if (!(worst_seqs < 2e-2f)) std::fprintf(stderr, "DIAG M1C seqs max_abs=%.6e\n", worst_seqs);
        CHECK(worst_seqs < 2e-2f, "M1C attend_seqs_2seg FP32 parity exceeded 2e-2");

        CHECK(cudaMemsetAsync(dout_casc.p, 0x7F, hq_all.size() * sizeof(float), st) == cudaSuccess, "M1C casc memset");
        CHECK(muse_nvfp4_d128::cascade_group_plan(casc_grp, static_cast<float*>(d_score.p), kScoreFloats, kD, kNH,
                                                  kNKV),
              "M1C cascade_group_plan failed");
        muse_nvfp4_d128::cascade_group_run(casc_grp, kD, kNH, kNKV, kScale, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "M1C casc sync");
        CHECK(cudaGetLastError() == cudaSuccess, "M1C casc cuda error");
        std::vector<float> hgot_casc(hq_all.size());
        CHECK(cudaMemcpy(hgot_casc.data(), dout_casc.p, hq_all.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                  cudaSuccess,
              "M1C casc d2h");
        worst_casc = max_abs_diff_f32(hgot_casc, href_all);
        if (!(worst_casc < 2e-2f)) std::fprintf(stderr, "DIAG M1C casc max_abs=%.6e\n", worst_casc);
        CHECK(worst_casc < 2e-2f, "M1C cascade_group_run FP32 parity exceeded 2e-2");
        std::printf("  [M1C-4] 10-seq (pfx=300, m=1..4) seqs_max=%.3e cascade_max=%.3e PASS\n", worst_seqs,
                    worst_casc);
    }

    // ---- 5. Negative & alignment guard checks (must decline cleanly without launching) ----
    {
        const float* q_ok = static_cast<const float*>(d_q.p);
        float* out_ok = static_cast<float*>(d_out_got.p);
        float* sc_ok = static_cast<float*>(d_score.p);
        const uint8_t* k_ok = static_cast<const uint8_t*>(d_k_full.p);
        const uint8_t* v_ok = static_cast<const uint8_t*>(d_v_full.p);
        const long long* at_ok = static_cast<const long long*>(d_at.p);

        CHECK(!muse_nvfp4_d128::fattn_2seg(q_ok, nullptr, nullptr, k_ok, v_ok, 0, 0, 16, sc_ok, kScoreFloats, out_ok,
                                           64, kNH, kNKV, kScale, st),
              "M1C guard dim=64 fattn must decline");
        CHECK(!muse_nvfp4_d128::fattn_2seg(q_ok, nullptr, nullptr, k_ok, v_ok, 0, 0, 16, sc_ok, kScoreFloats, out_ok,
                                           256, kNH, kNKV, kScale, st),
              "M1C guard dim=256 fattn must decline");
        CHECK(!muse_nvfp4_d128::fattn_2seg(q_ok, nullptr, nullptr, k_ok, v_ok, 0, 0, 16, sc_ok, kScoreFloats, out_ok,
                                           kD, 16, 2, kScale, st),
              "M1C guard G=8 fattn must decline");
        CHECK(!muse_nvfp4_d128::fattn_2seg(q_ok, nullptr, nullptr, k_ok + 1, v_ok, 0, 0, 16, sc_ok, kScoreFloats,
                                           out_ok, kD, kNH, kNKV, kScale, st),
              "M1C guard unaligned k_nvfp4+1 fattn must decline");
        CHECK(!muse_nvfp4_d128::fattn_2seg(q_ok + 1, nullptr, nullptr, k_ok, v_ok, 0, 0, 16, sc_ok, kScoreFloats,
                                           out_ok, kD, kNH, kNKV, kScale, st),
              "M1C guard unaligned q+1 fattn must decline");
        CHECK(!muse_nvfp4_d128::fattn_2seg(q_ok, nullptr, nullptr, k_ok, v_ok, 64, 64, 16, sc_ok, kScoreFloats, out_ok,
                                           kD, kNH, kNKV, kScale, st),
              "M1C guard null pfx with pfx_len>0 fattn must decline");

        CHECK(!muse_nvfp4_d128::fdec_2seg(q_ok, nullptr, nullptr, k_ok, v_ok, 0, 0, 17, sc_ok, kScoreFloats, out_ok,
                                          kD, kNH, kNKV, kScale, at_ok, 64, st),
              "M1C guard at!=null && rows>16 fdec must decline");
        CHECK(!muse_nvfp4_d128::fdec_2seg(q_ok, nullptr, nullptr, k_ok + 4, v_ok, 0, 0, 4, sc_ok, kScoreFloats, out_ok,
                                          kD, kNH, kNKV, kScale, nullptr, 0, st),
              "M1C guard unaligned k_nvfp4+4 fdec must decline");
        CHECK(!muse_nvfp4_d128::fdec_2seg(q_ok, nullptr, nullptr, k_ok, v_ok, 0, 0, 4, sc_ok + 1, kScoreFloats,
                                          out_ok, kD, kNH, kNKV, kScale, nullptr, 0, st),
              "M1C guard unaligned score+1 fdec must decline");

        muse_nvfp4_d128::Seqs2Seg bad_s{};
        bad_s.n = 1;
        bad_s.q[0] = q_ok;
        bad_s.out[0] = out_ok;
        bad_s.sfx_k[0] = k_ok + 1;
        bad_s.sfx_v[0] = v_ok;
        bad_s.at[0] = at_ok;
        bad_s.keys[0] = 64;
        bad_s.tokens[0] = 1;
        CHECK(!muse_nvfp4_d128::attend_seqs_2seg_plan(bad_s, sc_ok, kScoreFloats, kD, kNH, kNKV),
              "M1C guard unaligned seqs must decline");

        muse_nvfp4_d128::CascadeGroup bad_c{};
        bad_c.pfx_k = k_ok;
        bad_c.pfx_v = v_ok;
        bad_c.pfx_len = 255;  // < 256
        bad_c.n_rows = 2;
        bad_c.n_seqs = 2;
        for (int i = 0; i < 2; ++i) {
            bad_c.q[i] = q_ok;
            bad_c.out[i] = out_ok;
            bad_c.sfx_k[i] = k_ok;
            bad_c.sfx_v[i] = v_ok;
            bad_c.at[i] = at_ok;
            bad_c.seq_row0[i] = i;
            bad_c.seq_tokens[i] = 1;
            bad_c.seq_sfx_sized[i] = 16;
        }
        CHECK(!muse_nvfp4_d128::cascade_group_plan(bad_c, sc_ok, kScoreFloats, kD, kNH, kNKV),
              "M1C guard cascade pfx_len<256 must decline");
        bad_c.pfx_len = 256;
        bad_c.n_rows = 1;
        bad_c.n_seqs = 1;
        CHECK(!muse_nvfp4_d128::cascade_group_plan(bad_c, sc_ok, kScoreFloats, kD, kNH, kNKV),
              "M1C guard cascade n_rows<2 must decline");

        // Partition guards: gapped [0,1) + [2,3) over n_rows=3, and overlapping [0,2) + [1,2) / [1,3)
        muse_nvfp4_d128::CascadeGroup part_c{};
        part_c.pfx_k = k_ok;
        part_c.pfx_v = v_ok;
        part_c.pfx_len = 256;
        part_c.n_rows = 3;
        part_c.n_seqs = 2;
        for (int r = 0; r < 3; ++r) {
            part_c.q[r] = q_ok;
            part_c.out[r] = out_ok;
        }
        for (int s = 0; s < 2; ++s) {
            part_c.sfx_k[s] = k_ok;
            part_c.sfx_v[s] = v_ok;
            part_c.at[s] = at_ok;
            part_c.seq_sfx_sized[s] = 16;
        }
        part_c.seq_row0[0] = 0;
        part_c.seq_tokens[0] = 1;
        part_c.seq_row0[1] = 2;
        part_c.seq_tokens[1] = 1;
        CHECK(!muse_nvfp4_d128::cascade_group_plan(part_c, sc_ok, kScoreFloats, kD, kNH, kNKV),
              "M1C guard cascade gapped row partition must decline");
        part_c.seq_row0[0] = 0;
        part_c.seq_tokens[0] = 2;
        part_c.seq_row0[1] = 1;
        part_c.seq_tokens[1] = 2;
        CHECK(!muse_nvfp4_d128::cascade_group_plan(part_c, sc_ok, kScoreFloats, kD, kNH, kNKV),
              "M1C guard cascade overlapping row partition must decline");
        part_c.n_rows = 2;
        part_c.seq_row0[0] = 0;
        part_c.seq_tokens[0] = 2;
        part_c.seq_row0[1] = 1;
        part_c.seq_tokens[1] = 1;
        CHECK(!muse_nvfp4_d128::cascade_group_plan(part_c, sc_ok, kScoreFloats, kD, kNH, kNKV),
              "M1C guard cascade nested overlapping row partition must decline");
        CHECK(cudaGetLastError() == cudaSuccess, "M1C guard checks triggered unexpected CUDA error");
        std::printf("  [M1C-5] Negative & alignment guards PASS\n");
    }

    // ---- 6. Full synthetic MuseGlimmer E2E parity (--kv nvfp4 + NVFP4_D128 + KV_COW + CASCADE + PACK_PREFILL) ----
    {
        const MuseSpec sp = make_p15_muse_spec();
        const MuseWeights w = generate_muse_weights(sp, 9101u);
        const std::string gguf = join_path(tmp, "muse_m1c_nvfp4_e2e.gguf");
        write_muse_gguf(gguf, w);

        std::vector<int32_t> pfx(320), sfx0(32), sfx1(24), sfx2(40);
        for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = (int32_t) ((i * 7 + 3) % (sp.n_vocab - 2) + 1);
        for (size_t i = 0; i < sfx0.size(); ++i) sfx0[i] = (int32_t) ((i * 11 + 5) % (sp.n_vocab - 2) + 1);
        for (size_t i = 0; i < sfx1.size(); ++i) sfx1[i] = (int32_t) ((i * 13 + 7) % (sp.n_vocab - 2) + 1);
        for (size_t i = 0; i < sfx2.size(); ++i) sfx2[i] = (int32_t) ((i * 17 + 9) % (sp.n_vocab - 2) + 1);

        Options opt;
        opt.model = gguf;
        opt.max_context = 1024;
        opt.prompt_batch = 512;
        opt.batch = 8;
        opt.kv_format = KvFmt::kNvfp4;
        opt.kv_grow = true;
        opt.graphs = true;

        std::vector<float> ref_pre320;
        std::vector<float> ref_pack[3];
        std::vector<float> ref_solo[4];
        std::vector<float> ref_step[4][6];
        std::vector<float> ref_save_probe, ref_trunc_probe;
        std::vector<float> ref_toggle_solo;
        std::vector<float> ref_toggle_step[3];
        const int seqs6[6] = {0, 1, 2, 3, 4, 5};
        const int seqs3_tog[3] = {1, 2, 3};
        const int32_t t_tog_solo = 43;
        const int32_t toks3_tog[3] = {44, 45, 46};

        // (a) Run baseline engine (Default-OFF: NVFP4_D128=0, KV_COW=0, CASCADE=0, PACK_PREFILL=0)
        {
            muse_nvfp4_d128::set_enabled_for_test(0);
            MuseGlimmer::set_kv_cow_for_test(0);
            set_muse_cascade_attn_for_test(0);
            MuseGlimmer::set_pack_prefill_for_test(0);
            attn_flash128_v2::set_mode_for_test(0);

            auto base = Engine::open(opt);
            CHECK(!base->supports_kv_cow_prefix(), "M1C-6 baseline must have KV CoW OFF");

            base->bind(0);
            base->eval(pfx.data(), 256, false);
            base->eval(pfx.data() + 256, 64, true);
            ref_pre320 = read_logits(*base);

            base->copy_seq_many(0, {1, 2, 3, 4, 5});
            base->bind(6);
            base->eval(pfx.data(), 256, false);
            {
                const int32_t t_tr = 19;
                base->eval(&t_tr, 1, true);
                ref_trunc_probe = read_logits(*base);
            }

            const Engine::CoRead co_list[2] = {
                {1, sfx1.data(), (int) sfx1.size(), (int64_t) pfx.size()},
                {2, sfx2.data(), (int) sfx2.size(), (int64_t) pfx.size()},
            };
            base->bind(0);
            CHECK(base->read(sfx0.data(), (int) sfx0.size(), nullptr, 0, nullptr, co_list, 2), "M1C-6 base read");
            base->end_read();
            for (int s = 0; s < 3; ++s) {
                const int32_t p = (int32_t) (10 + s);
                base->bind(s);
                base->eval(&p, 1, true);
                ref_pack[s] = read_logits(*base);
            }

            base->bind(0);
            for (int stp = 0; stp < 4; ++stp) {
                const int32_t t = (int32_t) (20 + stp);
                base->eval(&t, 1, true);
                ref_solo[stp] = read_logits(*base);
            }

            for (int stp = 0; stp < 4; ++stp) {
                int32_t toks6[6];
                for (int i = 0; i < 6; ++i) toks6[i] = (int32_t) ((stp * 11 + i * 5 + 3) % (sp.n_vocab - 2) + 1);
                base->step(seqs6, toks6, 6);
                for (int i = 0; i < 6; ++i) ref_step[stp][i] = read_logits_of(*base, i);
            }

            base->bind(0);
            const int32_t p_end = 41;
            base->eval(&p_end, 1, true);
            ref_save_probe = read_logits(*base);

            // Reference outputs for live-CoW runtime toggle-OFF safety check (solo eval + batched step)
            base->bind(1);
            base->eval(&t_tog_solo, 1, true);
            ref_toggle_solo = read_logits(*base);
            base->step(seqs3_tog, toks3_tog, 3);
            for (int i = 0; i < 3; ++i) ref_toggle_step[i] = read_logits_of(*base, i);
        }

        // (b) Run opt-in NVFP4 D=128 + KV_COW + CASCADE + PACK_PREFILL engine
        {
            muse_nvfp4_d128::set_enabled_for_test(1);
            MuseGlimmer::set_kv_cow_for_test(1);
            set_muse_cascade_attn_for_test(1);
            MuseGlimmer::set_pack_prefill_for_test(1);
            attn_flash128_v2::set_mode_for_test(0);

            auto opt_e = Engine::open(opt);
            CHECK(opt_e->supports_kv_cow_prefix(), "M1C-6 opt_e must support KV CoW prefix");
            CHECK(opt_e->kv_cow_idx_block() == 64, "M1C-6 opt_e kv_cow_idx_block must be 64");

            const size_t sb = opt_e->state_bytes();
            const size_t rb = opt_e->row_bytes();
            std::vector<uint8_t> st_256(sb), st_320(sb);

            auto check_lg = [&](const std::vector<float>& got, const std::vector<float>& ref, const char* tag,
                                float& worst) {
                const float d = max_abs_diff_f32(got, ref);
                worst = std::max(worst, d);
                if (!(d < 3e-2f) || argmax_of(got) != argmax_of(ref)) {
                    std::fprintf(stderr, "DIAG M1C-6 %s diff=%.6e argmax=%d vs %d\n", tag, d, argmax_of(got),
                                 argmax_of(ref));
                }
                CHECK(d < 3e-2f, tag);
                CHECK(argmax_of(got) == argmax_of(ref), tag);
            };

            float worst_e2e = 0.0f;

            // Prefill 320 (256 + 64 -> exercises fattn_2seg) & capture KV CoW prefix
            opt_e->bind(0);
            opt_e->eval(pfx.data(), 256, false);
            opt_e->save_state(st_256.data());
            opt_e->eval(pfx.data() + 256, 64, true);
            opt_e->save_state(st_320.data());
            check_lg(read_logits(*opt_e), ref_pre320, "M1C-6 prefill320", worst_e2e);

            const uint64_t slab_id = opt_e->capture_kv_cow_prefix(320, 320, nullptr);
            CHECK(slab_id > 0 && opt_e->kv_cow_bound_len() == 320, "M1C-6 capture_kv_cow_prefix failed");

            opt_e->copy_seq_many(0, {1, 2, 3, 4, 5});
            for (int s : {1, 2, 3, 4, 5}) {
                opt_e->bind(s);
                CHECK(opt_e->kv_cow_bound_len() == 320, "M1C-6 copy_seq_many did not share slab");
            }

            // Truncated sub-prefix mount (256) on seq 6
            opt_e->bind(6);
            CHECK(opt_e->mount_kv_cow_prefix(slab_id, 256), "M1C-6 mount truncated 256 failed");
            opt_e->load_state(st_256.data(), 256);
            CHECK(opt_e->kv_cow_bound_len() == 256, "M1C-6 seq 6 pfx_len != 256");
            {
                const int32_t t_tr = 19;
                opt_e->eval(&t_tr, 1, true);
                check_lg(read_logits(*opt_e), ref_trunc_probe, "M1C-6 trunc256", worst_e2e);
            }

            // Batched co-read prefill (layer_head_pack + 2-seg NVFP4)
            const Engine::CoRead co_list[2] = {
                {1, sfx1.data(), (int) sfx1.size(), (int64_t) pfx.size()},
                {2, sfx2.data(), (int) sfx2.size(), (int64_t) pfx.size()},
            };
            opt_e->bind(0);
            CHECK(opt_e->read(sfx0.data(), (int) sfx0.size(), nullptr, 0, nullptr, co_list, 2), "M1C-6 pack read");
            opt_e->end_read();
            for (int s = 0; s < 3; ++s) {
                const int32_t p = (int32_t) (10 + s);
                opt_e->bind(s);
                opt_e->eval(&p, 1, true);
                check_lg(read_logits(*opt_e), ref_pack[s], "M1C-6 pack_probe", worst_e2e);
            }

            // Solo incremental decode + CUDA Graph replay on seq 0 (4 steps)
            opt_e->bind(0);
            for (int stp = 0; stp < 4; ++stp) {
                const int32_t t = (int32_t) (20 + stp);
                opt_e->eval(&t, 1, true);
                check_lg(read_logits(*opt_e), ref_solo[stp], "M1C-6 solo_graph", worst_e2e);
            }

            // Multi-seq step() across seqs 0..5 (store_rows_pfx + Cascade + CUDA Graph replay, 4 steps)
            for (int stp = 0; stp < 4; ++stp) {
                int32_t toks6[6];
                for (int i = 0; i < 6; ++i) toks6[i] = (int32_t) ((stp * 11 + i * 5 + 3) % (sp.n_vocab - 2) + 1);
                opt_e->step(seqs6, toks6, 6);
                for (int i = 0; i < 6; ++i) {
                    check_lg(read_logits_of(*opt_e, i), ref_step[stp][i], "M1C-6 cascade_step", worst_e2e);
                }
            }

            // save_rows / load_rows + save_state / load_state round-trip across prefix + suffix boundary
            opt_e->bind(0);
            const int64_t pos0 = opt_e->pos();
            CHECK(pos0 > 320, "M1C-6 expected pos0 > 320");
            std::vector<uint8_t> saved_rows((size_t) pos0 * rb);
            std::vector<uint8_t> saved_st(sb);
            opt_e->save_rows(0, pos0, saved_rows.data());
            opt_e->save_state(saved_st.data());

            // (i) Load full [0, pos0) onto fresh non-CoW seq 7
            opt_e->bind(7);
            opt_e->load_rows(saved_rows.data(), 0, pos0, 0, pos0);
            opt_e->load_state(saved_st.data(), pos0);
            const int32_t p_end = 41;
            opt_e->eval(&p_end, 1, true);
            check_lg(read_logits(*opt_e), ref_save_probe, "M1C-6 save_load_full", worst_e2e);

            // (ii) Remount CoW 320 on seq 6 + load suffix [320, pos0) keeping CoW intact
            opt_e->bind(6);
            opt_e->reset();
            CHECK(opt_e->mount_kv_cow_prefix(slab_id, 320), "M1C-6 remount 320 on seq 6 failed");
            opt_e->load_rows(saved_rows.data(), 0, pos0, 320, pos0 - 320);
            opt_e->load_state(saved_st.data(), pos0);
            CHECK(opt_e->kv_cow_bound_len() == 320, "M1C-6 suffix load_rows detached CoW");
            opt_e->eval(&p_end, 1, true);
            check_lg(read_logits(*opt_e), ref_save_probe, "M1C-6 save_load_cow_sfx", worst_e2e);

            // (iii) Live-CoW state safety when muse_nvfp4_d128::enabled() is toggled OFF after Engine::open()
            muse_nvfp4_d128::set_enabled_for_test(0);
            CHECK(!muse_nvfp4_d128::enabled(), "M1C-6 toggle OFF failed");
            opt_e->bind(1);
            CHECK(opt_e->kv_cow_bound_len() == 320, "M1C-6 seq 1 lost CoW before toggle-OFF solo eval");
            opt_e->eval(&t_tog_solo, 1, true);
            check_lg(read_logits(*opt_e), ref_toggle_solo, "M1C-6 toggle_off_live_cow_solo", worst_e2e);
            opt_e->step(seqs3_tog, toks3_tog, 3);
            for (int i = 0; i < 3; ++i) {
                check_lg(read_logits_of(*opt_e, i), ref_toggle_step[i], "M1C-6 toggle_off_live_cow_step", worst_e2e);
            }
            muse_nvfp4_d128::set_enabled_for_test(1);

            for (int s = 0; s < 8; ++s) {
                opt_e->bind(s);
                opt_e->reset();
            }
            opt_e->release_kv_cow_prefix(slab_id);
            CHECK(opt_e->kv_cow_total_prefix_bytes() == 0, "M1C-6 prefix slab leaked");
            std::printf("  [M1C-6] MuseGlimmer E2E (--kv nvfp4 + CoW + Cascade + Pack + Save/Load) max_abs=%.3e PASS\n",
                        worst_e2e);
        }
    }
}
#endif

#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
void test_nvfp4_kv_parity(const std::string& tmp) {
    std::printf("[8] MuseGlimmer --kv nvfp4 hybrid Global-NVFP4 / SWA-Q8_0 parity, batch, snapshots, and Metal MPP...\n");
#if !defined(STRATA_GPU_METAL)
    {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 8) {
            std::printf("  [nvfp4] CUDA SM < 80; skipping NVFP4 parity\n");
            return;
        }
    }
#endif

    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        CHECK(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            CHECK(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite logit in cosine_sim");
            dot += (double) a[i] * (double) b[i];
            na += (double) a[i] * (double) a[i];
            nb += (double) b[i] * (double) b[i];
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };
    auto top1_margin = [](const std::vector<float>& v) -> float {
        float m1 = -std::numeric_limits<float>::infinity();
        float m2 = -std::numeric_limits<float>::infinity();
        for (float x : v) {
            if (x > m1) {
                m2 = m1;
                m1 = x;
            } else if (x > m2) {
                m2 = x;
            }
        }
        return m1 - m2;
    };

    // 8A. Geometry guard: G = n_head / n_kv = 32 > 16 must fail cleanly under --kv nvfp4.
    {
        MuseSpec sp_bad;
        sp_bad.n_layer = 2;
        sp_bad.n_embd = 128;
        sp_bad.n_ff = 256;
        sp_bad.n_head = 32;
        sp_bad.n_kv = 1;  // G = 32 > 16
        sp_bad.head_dim = 64;
        sp_bad.n_rot = 64;
        sp_bad.window = 8;
        sp_bad.swa_pattern = {1, 0};
        const auto w_bad = generate_muse_weights(sp_bad, 8801u);
        const std::string p_bad = join_path(tmp, "muse_nvfp4_bad_g32.gguf");
        write_muse_gguf(p_bad, w_bad);
        bool threw = false;
        try {
            Options o;
            o.model = p_bad;
            o.max_context = 32;
            o.prompt_batch = 8;
            o.kv_format = KvFmt::kNvfp4;
            auto e = Engine::open(o);
            (void) e;
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "MuseGlimmer --kv nvfp4 must reject G = 32 > 16");
    }

    // Exact 32Q / 2KV / D=128 (16:1 GQA), 1 SWA (Q8_0) + 1 Global (NVFP4-G16) layer.
    MuseSpec sp;
    sp.n_layer = 2;
    sp.n_embd = 256;
    sp.n_ff = 512;
    sp.n_head = 32;
    sp.n_kv = 2;
    sp.head_dim = 128;
    sp.n_rot = 128;
    sp.n_vocab = 64;
    sp.window = 8;
    sp.swa_pattern = {1, 0};
    sp.logit_scale = 0.2f;
    sp.softcap = 20.0f;
    const auto w = generate_muse_weights(sp, 8810u);
    const std::string gguf = join_path(tmp, "muse_nvfp4_32q_2kv_d128.gguf");
    write_muse_gguf(gguf, w);

    // 8B. Prefill (n = 36 >= kStageRows=32) + incremental decode past SWA window (8) and ring wrap (ring=44):
    // compare --kv nvfp4 against --kv fp16.
    {
        constexpr int kPre = 36;
        constexpr int kDec = 16;  // total = 52 > ring = 8 + 36 = 44 (guarantees SWA ring wrap!)
        std::vector<int32_t> tokens((size_t) (kPre + kDec));
        for (int i = 0; i < kPre + kDec; ++i) tokens[(size_t) i] = (i * 13 + 7) % sp.n_vocab;

        auto run_prefill_dec = [&](KvFmt fmt) -> std::vector<std::vector<float>> {
            Options o;
            o.model = gguf;
            o.max_context = 96;
            o.prompt_batch = kPre;  // ring_ = min(96, 8 + 36) = 44
            o.kv_format = fmt;
            o.graphs = true;
            auto e = Engine::open(o);
            auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
            CHECK(mg != nullptr && SaveExtraOnlyTestAccess::ring(*mg) == 44, "expected SWA ring == 44");
            std::vector<std::vector<float>> out;
            out.reserve((size_t) (1 + kDec));
            e->eval(tokens.data(), kPre, true);
            out.push_back(read_logits(*e));
            for (int t = kPre; t < kPre + kDec; ++t) {
                e->eval(&tokens[(size_t) t], 1, true);
                out.push_back(read_logits(*e));
            }
            return out;
        };

        const auto ref_fp16 = run_prefill_dec(KvFmt::kFp16);
        const auto got_nv4 = run_prefill_dec(KvFmt::kNvfp4);
        CHECK(ref_fp16.size() == got_nv4.size(), "nvfp4 vs fp16 step count mismatch");

        double worst_cos = 1.0;
        float worst_abs = 0.0f;
        int checked_argmax = 0;
        for (size_t i = 0; i < ref_fp16.size(); ++i) {
            const double c = cosine_sim(got_nv4[i], ref_fp16[i]);
            const float ma = max_abs_diff_f32(got_nv4[i], ref_fp16[i]);
            worst_cos = std::min(worst_cos, c);
            worst_abs = std::max(worst_abs, ma);
            if (top1_margin(ref_fp16[i]) > 0.15f) {
                CHECK(argmax_of(got_nv4[i]) == argmax_of(ref_fp16[i]),
                      "nvfp4 top-1 argmax diverged on well-separated logits");
                ++checked_argmax;
            }
        }
        std::printf("  [8B prefill(36)+decode(16, ring wrap) nvfp4 vs fp16] min_cos=%.6f max_abs=%.5f top1_checks=%d\n",
                    worst_cos, worst_abs, checked_argmax);
        CHECK(worst_cos >= 0.995, "nvfp4 vs fp16 cosine fell below 0.995");
        CHECK(worst_abs < 0.25f, "nvfp4 vs fp16 max_abs exceeded 0.25");
        CHECK(checked_argmax >= 1, "expected at least one well-separated top-1 argmax check");

        // Also check --kv nvfp4 batched prefill(36) vs pure token-by-token step decode (ring=16 wrap!).
        Options o_step;
        o_step.model = gguf;
        o_step.max_context = 96;
        o_step.prompt_batch = 8;  // ring_ = 16 -> multiple SWA ring wraps across 52 tokens
        o_step.kv_format = KvFmt::kNvfp4;
        o_step.graphs = true;
        auto e_step = Engine::open(o_step);
        float pre_vs_step = 0.0f;
        for (int t = 0; t < kPre + kDec; ++t) {
            e_step->eval(&tokens[(size_t) t], 1, t >= kPre - 1);
            if (t >= kPre - 1) {
                pre_vs_step = std::max(pre_vs_step, max_abs_diff_f32(read_logits(*e_step), got_nv4[(size_t) (t - (kPre - 1))]));
            }
        }
        std::printf("  [8B nvfp4 prefill(36) vs step-by-step(ring=16 wrap)] max_abs=%.6f\n", pre_vs_step);
        CHECK(pre_vs_step < 2e-2f, "nvfp4 batched prefill vs step-by-step decode diverged");
    }

    // 8C. --batch 2 multi-sequence step() parity with --kv nvfp4 vs independent solo decode.
    {
        const std::vector<int32_t> s0_toks = {1, 9, 14, 22, 31, 4, 18, 50, 7, 13, 29, 60, 2, 41, 17, 25, 33, 47};
        const std::vector<int32_t> s1_toks = {5, 19, 3, 27, 44, 11, 8, 35, 16, 49, 21, 6, 38, 12, 24, 52, 9, 15,
                                              40, 28, 36, 54, 10, 46, 20, 30};
        constexpr int kPre0 = 10;  // > window(8)
        constexpr int kPre1 = 18;  // > ring(16) -> already wrapped!
        constexpr int kSteps = 8;

        Options o_solo;
        o_solo.model = gguf;
        o_solo.max_context = 64;
        o_solo.prompt_batch = 8;  // ring_ = 16
        o_solo.kv_format = KvFmt::kNvfp4;
        o_solo.graphs = true;
        auto solo0 = Engine::open(o_solo);
        auto solo1 = Engine::open(o_solo);
        read_chunked(*solo0, s0_toks.data(), kPre0);
        read_chunked(*solo1, s1_toks.data(), kPre1);

        Options o_bat = o_solo;
        o_bat.batch = 2;
        auto bat = Engine::open(o_bat);
        bat->bind(1);
        read_chunked(*bat, s0_toks.data(), kPre0);
        bat->bind(2);
        read_chunked(*bat, s1_toks.data(), kPre1);

        float worst0 = 0.0f, worst1 = 0.0f;
        for (int step_i = 0; step_i < kSteps; ++step_i) {
            const int32_t t0 = s0_toks[(size_t) (kPre0 + step_i)];
            const int32_t t1 = s1_toks[(size_t) (kPre1 + step_i)];
            solo0->eval(&t0, 1, true);
            solo1->eval(&t1, 1, true);
            const auto ref0 = read_logits(*solo0);
            const auto ref1 = read_logits(*solo1);

            const int seqs[2] = {1, 2};
            const int32_t toks[2] = {t0, t1};
            bat->step(seqs, toks, 2);
            worst0 = std::max(worst0, max_abs_diff_f32(read_logits_of(*bat, 0), ref0));
            worst1 = std::max(worst1, max_abs_diff_f32(read_logits_of(*bat, 1), ref1));
        }
        std::printf("  [8C --batch 2 nvfp4 step() vs solo] seq0 max_abs=%.6f, seq1 max_abs=%.6f\n", worst0, worst1);
        CHECK(worst0 < 1e-3f && worst1 < 1e-3f, "nvfp4 --batch 2 step() diverged from solo decode");

        // Also verify copy_seq(1, 2) under --kv nvfp4 reproduces solo0 logits on sequence 2.
        bat->copy_seq(1, 2);
        const int32_t t_copy = 19;
        solo0->eval(&t_copy, 1, true);
        const auto ref_copy = read_logits(*solo0);
        const int seqs_copy[2] = {1, 2};
        const int32_t toks_copy[2] = {t_copy, t_copy};
        bat->step(seqs_copy, toks_copy, 2);
        const float copy_err0 = max_abs_diff_f32(read_logits_of(*bat, 0), ref_copy);
        const float copy_err1 = max_abs_diff_f32(read_logits_of(*bat, 1), ref_copy);
        std::printf("  [8C --batch 2 nvfp4 copy_seq(1->2)] seq1=%.6f seq2=%.6f PASS\n", copy_err0, copy_err1);
        CHECK(copy_err0 < 1e-3f && copy_err1 < 1e-3f, "nvfp4 copy_seq(1, 2) diverged from solo0");
    }

    // 8D. save_card_rows/load_card_rows + save_state/load_state + save_extra_only/restore_extra_only under --kv nvfp4.
    {
        const std::vector<int32_t> prefix = {2, 11, 25, 39, 7, 18, 44, 53, 9, 30, 15, 48};  // 12 > window(8)
        const std::vector<int32_t> branch_a = {6, 21, 34, 49, 13, 28};                      // crosses ring(16) wrap
        const std::vector<int32_t> branch_b = {61, 55, 40, 29, 17, 3, 24, 51};

        Options o;
        o.model = gguf;
        o.max_context = 64;
        o.prompt_batch = 8;  // ring_ = 16, keep_ = 8
        o.kv_format = KvFmt::kNvfp4;
        auto e = Engine::open(o);
        auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
        CHECK(mg != nullptr, "expected MuseGlimmer");
        const int n_full = SaveExtraOnlyTestAccess::n_full(*mg);
        const int n_swa = SaveExtraOnlyTestAccess::n_swa(*mg);
        const int keep = SaveExtraOnlyTestAccess::keep(*mg);
        CHECK(n_full == 1 && n_swa == 1 && keep == 8, "expected 1 Global + 1 SWA layer, keep=8");

        const size_t expect_row_b = (size_t) n_full * 2 * kv_nvfp4_bytes_per_row(sp.n_kv, sp.head_dim);
        const size_t expect_q8_row_b = (size_t) sp.n_kv * (size_t) sp.head_dim +
                                       (size_t) sp.n_kv * (size_t) (sp.head_dim / 32) * sizeof(uint16_t);
        const size_t expect_extra_b = (size_t) n_swa * 2 * (size_t) keep * expect_q8_row_b;
        CHECK(e->row_bytes() == expect_row_b, "nvfp4 card_row_bytes() mismatch");
        CHECK(e->state_bytes() == expect_extra_b && SaveExtraOnlyTestAccess::extra_bytes(*mg) == expect_extra_b,
              "nvfp4 SWA Q8_0 extra_bytes() mismatch");

        read_chunked(*e, prefix.data(), (int) prefix.size());
        const int64_t snap_pos = e->pos();
        std::vector<uint8_t> saved_rows((size_t) snap_pos * expect_row_b);
        std::vector<uint8_t> saved_state(expect_extra_b);
        std::vector<uint8_t> saved_extra(expect_extra_b);
        e->save_rows(0, snap_pos, saved_rows.data());
        e->save_state(saved_state.data());
        SaveExtraOnlyTestAccess::save_extra_only(*mg, saved_extra.data());
        CHECK(saved_state == saved_extra, "nvfp4 save_state and save_extra_only must match identically");

        std::vector<std::vector<float>> ref_a;
        for (int32_t tok : branch_a) {
            e->eval(&tok, 1, true);
            ref_a.push_back(read_logits(*e));
        }

        // Pollute both Global NVFP4 and SWA Q8_0 ring, then restore via split load_rows (exercises first > from) + load_state.
        read_chunked(*e, branch_b.data(), (int) branch_b.size());
        e->reset();
        e->load_rows(saved_rows.data(), 0, snap_pos, 0, 5);
        e->load_rows(saved_rows.data(), 0, snap_pos, 5, snap_pos - 5);
        e->load_state(saved_state.data(), snap_pos);
        CHECK(e->pos() == snap_pos, "nvfp4 restore did not set pos");
        for (size_t i = 0; i < branch_a.size(); ++i) {
            e->eval(&branch_a[i], 1, true);
            const float err = max_abs_diff_f32(read_logits(*e), ref_a[i]);
            CHECK(err == 0.0f, "nvfp4 snapshot restore must reproduce bit-exact logits");
        }

        // Direct save_extra_only / restore_extra_only round-trip check (without load_state masking restore_extra_only).
        read_chunked(*e, branch_b.data(), (int) branch_b.size());
        e->reset();
        e->load_rows(saved_rows.data(), 0, snap_pos, 0, snap_pos);
        e->load_state(saved_state.data(), snap_pos);  // establish pos_ == snap_pos
        const std::vector<uint8_t> garbage_extra(expect_extra_b, 0xA5u);
        SaveExtraOnlyTestAccess::restore_extra_only(*mg, garbage_extra.data(), snap_pos);
        SaveExtraOnlyTestAccess::restore_extra_only(*mg, saved_extra.data(), snap_pos);
        std::vector<uint8_t> check_extra(expect_extra_b);
        SaveExtraOnlyTestAccess::save_extra_only(*mg, check_extra.data());
        CHECK(check_extra == saved_extra, "nvfp4 restore_extra_only round-trip mismatch");
        e->eval(&branch_a[0], 1, true);
        const float extra_logit_err = max_abs_diff_f32(read_logits(*e), ref_a[0]);
        CHECK(extra_logit_err == 0.0f, "nvfp4 restore_extra_only must reproduce bit-exact next-token logits");
        std::printf("  [8D nvfp4 snapshot/restore] row_bytes=%zu extra_bytes=%zu exact round-trip PASS\n",
                    expect_row_b, expect_extra_b);
    }

#if defined(STRATA_GPU_METAL)
    // 8E. Direct Metal unit parity: try_attend_batch_128_nvfp4 & try_attend_128_nvfp4_mpp vs q4_attend_nvfp4.
    {
        namespace md = strata::poly::metal_detail;
        struct Nvfp4MppGuard {
            ~Nvfp4MppGuard() { metal_attn_nvfp4_mpp_set_override(-1); }
        } guard;

        metal_attn_nvfp4_mpp_set_override(0);
        CHECK(!metal_attn_nvfp4_mpp_enabled(), "metal_attn_nvfp4_mpp override=0 must disable");

        const bool expect_a10_mpp = md::hw_topo().is_apple10 && !md::metal_force_m3_enabled();
        metal_attn_nvfp4_mpp_set_override(1);
        if (expect_a10_mpp) {
            CHECK(metal_attn_nvfp4_mpp_enabled(), "Apple10: metal_attn_nvfp4_mpp_enabled() must be true when override=1");
        } else {
            CHECK(!metal_attn_nvfp4_mpp_enabled(), "non-Apple10 / force-M3: metal_attn_nvfp4_mpp_enabled() must fail closed");
        }

        constexpr int kKv = 2;
        constexpr int kHeads = 32;
        constexpr int kDim = 128;
        constexpr int kMaxKv = 3200;
        constexpr int kMaxQRows = 40;
        const float kScale = 1.0f / std::sqrt((float) kDim);
        const size_t nv4_row_b = kv_nvfp4_bytes_per_row(kKv, kDim);
        const size_t kv_floats = (size_t) kMaxKv * kKv * kDim;
        const size_t q_floats = (size_t) kMaxQRows * kHeads * kDim;
        const size_t part_floats = size_t(2) << 20;  // 8 MiB

        auto h_k = make_weights(kv_floats, 9101u, 0.8f);
        auto h_v = make_weights(kv_floats, 9102u, 0.8f);
        const auto h_q = make_weights(q_floats, 9103u, 0.8f);

        // Scale a few K/V rows down to ~0.03 so amax / 6.0f (~0.005) exercises subnormal UE4M3 codes 0x01..0x07
        // across short/mid/long decode and prefill windows without subnormal flush.
        int subnormal_groups = 0;
        for (int r0 : {0, 64, 508, 3068}) {
            for (int r = r0; r < r0 + 8 && r < kMaxKv; ++r) {
                for (int kh = 0; kh < kKv; ++kh) {
                    const size_t base = ((size_t) r * kKv + (size_t) kh) * kDim;
                    for (int d = 0; d < kDim; ++d) {
                        h_k[base + (size_t) d] *= 0.04f;
                        h_v[base + (size_t) d] *= 0.04f;
                    }
                    for (int g = 0; g < kDim / kKvNvfp4Group; ++g) {
                        float amax = 0.0f;
                        for (int j = 0; j < kKvNvfp4Group; ++j) {
                            amax = std::max(amax, std::fabs(h_k[base + (size_t) (g * kKvNvfp4Group + j)]));
                        }
                        const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
                        if (sc >= 1u && sc <= 7u) ++subnormal_groups;
                    }
                }
            }
        }
        CHECK(subnormal_groups > 0, "8E expected subnormal UE4M3 scale codes (0x01..0x07)");

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out_mpp = nullptr, *d_out_ref = nullptr,
              *d_part = nullptr;
        uint8_t *d_knv = nullptr, *d_vnv = nullptr;
        long long* d_at = nullptr;
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "8E cudaStreamCreate");
        CHECK(cudaMalloc((void**) &d_k, kv_floats * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &d_v, kv_floats * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &d_knv, (size_t) kMaxKv * nv4_row_b) == cudaSuccess &&
                  cudaMalloc((void**) &d_vnv, (size_t) kMaxKv * nv4_row_b) == cudaSuccess &&
                  cudaMalloc((void**) &d_q, q_floats * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &d_out_mpp, q_floats * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &d_out_ref, q_floats * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &d_part, part_floats * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &d_at, 2 * sizeof(long long)) == cudaSuccess,
              "8E cudaMalloc");
        struct BufGuard {
            float *k, *v, *q, *om, *or_, *part;
            uint8_t *knv, *vnv;
            long long* at;
            cudaStream_t s;
            ~BufGuard() {
                if (s) cudaStreamDestroy(s);
                cudaFree(at);
                cudaFree(part);
                cudaFree(or_);
                cudaFree(om);
                cudaFree(q);
                cudaFree(vnv);
                cudaFree(knv);
                cudaFree(v);
                cudaFree(k);
            }
        } bg{d_k, d_v, d_q, d_out_mpp, d_out_ref, d_part, d_knv, d_vnv, d_at, st};

        CHECK(cudaMemcpy(d_k, h_k.data(), kv_floats * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_v, h_v.data(), kv_floats * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_q, h_q.data(), q_floats * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "8E h2d");
        q4_kv_store_nvfp4(d_k, d_v, d_knv, d_vnv, kKv, kDim, 0, kMaxKv, st, 0);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "8E store sync");

        // 8E-1. try_attend_batch_128_nvfp4 parity vs q4_attend_nvfp4 (Metal 3/4 Flash-Prefill).
        for (auto [bpos, brows] : std::vector<std::pair<int64_t, int>>{{0, 36}, {64, 40}}) {
            const size_t n_out = (size_t) brows * kHeads * kDim;
            CHECK(cudaMemsetAsync(d_out_mpp, 0, n_out * sizeof(float), st) == cudaSuccess &&
                      cudaMemsetAsync(d_out_ref, 0, n_out * sizeof(float), st) == cudaSuccess,
                  "8E-1 memset");
            const bool ran_batch = try_attend_batch_128_nvfp4(d_q, d_knv, d_vnv, bpos, brows, d_part, part_floats,
                                                              nullptr, d_out_mpp, kDim, kHeads, kKv, kScale, st);
            CHECK(ran_batch, "8E-1 try_attend_batch_128_nvfp4 must succeed on Metal");
            q4_attend_nvfp4(d_q, d_knv, d_vnv, bpos, brows, d_out_ref, d_part, part_floats, kDim, kHeads, kKv, kScale,
                            st, false, nullptr, 0, 0, nullptr);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "8E-1 sync");
            std::vector<float> got(n_out), ref(n_out);
            CHECK(cudaMemcpy(got.data(), d_out_mpp, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(ref.data(), d_out_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "8E-1 d2h");
            const float ma = max_abs_diff_f32(got, ref);
            std::printf("  [8E-1 Metal try_attend_batch_128_nvfp4 pos=%lld rows=%d] max_abs=%.6f PASS\n",
                        (long long) bpos, brows, ma);
            CHECK(ma < 2e-2f, "8E-1 try_attend_batch_128_nvfp4 parity exceeded 2e-2f");
        }

        // 8E-2. try_attend_128_nvfp4_mpp (override=1) vs q4_attend_nvfp4 (override=0).
        // Covers rows in {1, 2, 5, 16} (q16_k32, q32_k32, q64_k32_devq 1/2/4 Q-tiles),
        // n_splits == 1 (pos=24), n_splits > 1 (pos=3072), and graph at != nullptr (including empty splits!).
        struct DecodeCase {
            const char* label;
            int64_t pos;
            bool use_at;
            int room;
        };
        const DecodeCase cases[] = {
            {"eager_short_sp1", 24, false, 0},
            {"eager_mid_spN", 512, false, 0},
            {"eager_long_spN", 3072, false, 0},
            {"graph_at_empty_splits", 24, true, 5000},
            {"graph_at_long", 3072, true, 5000},
        };
        for (int rows : {1, 2, 5, 16}) {
            const size_t n_out = (size_t) rows * kHeads * kDim;
            for (const DecodeCase& dc : cases) {
                const long long* at_ptr = nullptr;
                int room = 0;
                if (dc.use_at) {
                    const long long h_at[2] = {dc.pos, dc.pos};
                    CHECK(cudaMemcpy(d_at, h_at, sizeof(h_at), cudaMemcpyHostToDevice) == cudaSuccess, "8E-2 at h2d");
                    at_ptr = d_at;
                    room = dc.room;
                }

                // Reference scalar q4_attend_nvfp4 with MPP override=0.
                metal_attn_nvfp4_mpp_set_override(0);
                CHECK(cudaMemsetAsync(d_out_ref, 0, n_out * sizeof(float), st) == cudaSuccess, "8E-2 ref memset");
                q4_attend_nvfp4(d_q, d_knv, d_vnv, dc.use_at ? 0 : dc.pos, rows, d_out_ref, d_part, part_floats, kDim,
                                kHeads, kKv, kScale, st, false, at_ptr, room, 0, nullptr);

                // Candidate try_attend_128_nvfp4_mpp with MPP override=1.
                metal_attn_nvfp4_mpp_set_override(1);
                CHECK(cudaMemsetAsync(d_out_mpp, 0, n_out * sizeof(float), st) == cudaSuccess, "8E-2 mpp memset");
                const bool ran = try_attend_128_nvfp4_mpp(d_q, dc.use_at ? 0 : dc.pos, rows, d_out_mpp, kDim, kHeads,
                                                          kKv, kScale, st, at_ptr, room, d_knv, d_vnv);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "8E-2 sync");

                if (expect_a10_mpp) {
                    CHECK(ran, "8E-2 Apple10: try_attend_128_nvfp4_mpp must return true");
                    std::vector<float> got(n_out), ref(n_out);
                    CHECK(cudaMemcpy(got.data(), d_out_mpp, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(ref.data(), d_out_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                          "8E-2 d2h");
                    const float ma = max_abs_diff_f32(got, ref);
                    std::printf("  [8E-2 Apple10 MPP rows=%2d %-21s] max_abs=%.6f PASS\n", rows, dc.label, ma);
                    CHECK(ma < 2e-2f, "8E-2 Apple10 try_attend_128_nvfp4_mpp parity exceeded 2e-2f");
                } else {
                    CHECK(!ran, "8E-2 non-Apple10: try_attend_128_nvfp4_mpp must fail closed");
                }
            }
        }
        // Negative shape / alignment guards must decline cleanly.
        metal_attn_nvfp4_mpp_set_override(1);
        CHECK(!try_attend_128_nvfp4_mpp(d_q, 24, 1, d_out_mpp, 64, kHeads, kKv, kScale, st, nullptr, 0, d_knv, d_vnv),
              "8E-2 dim!=128 must decline");
        CHECK(!try_attend_128_nvfp4_mpp(d_q, 24, 17, d_out_mpp, kDim, kHeads, kKv, kScale, st, nullptr, 0, d_knv, d_vnv),
              "8E-2 rows>16 must decline");
        CHECK(!try_attend_128_nvfp4_mpp(d_q, 24, 1, d_out_mpp, kDim, kHeads, kKv, kScale, st, d_at, 0, d_knv, d_vnv),
              "8E-2 at!=null with room<1 must decline");
        CHECK(!try_attend_128_nvfp4_mpp(d_q, 24, 1, d_out_mpp, kDim, kHeads, kKv, kScale, st, nullptr, 0, d_knv + 1,
                                        d_vnv),
              "8E-2 unaligned k_nvfp4 must decline");
        CHECK(!try_attend_128_nvfp4_mpp(d_q + 1, 24, 1, d_out_mpp, kDim, kHeads, kKv, kScale, st, nullptr, 0, d_knv,
                                        d_vnv),
              "8E-2 unaligned q must decline");
        CHECK(!try_attend_128_nvfp4_mpp(d_q, 24, 1, d_out_mpp + 1, kDim, kHeads, kKv, kScale, st, nullptr, 0, d_knv,
                                        d_vnv),
              "8E-2 unaligned out must decline");
        const auto* bad_at = reinterpret_cast<const long long*>(reinterpret_cast<const uint8_t*>(d_at) + 4);
        CHECK(!try_attend_128_nvfp4_mpp(d_q, 24, 1, d_out_mpp, kDim, kHeads, kKv, kScale, st, bad_at, 64, d_knv, d_vnv),
              "8E-2 unaligned at must decline");
        if (!expect_a10_mpp) {
            std::printf("  [8E-2 non-Apple10 / force-M3] try_attend_128_nvfp4_mpp fail-closed PASS\n");
        }
    }
#endif
}
#endif

void test_p15_bco_allow_cold_fallback() {
    std::printf("[P1.5-4] BCO bco_allow_cold_fallback pure unit test...\n");
    CHECK(!bco_allow_cold_fallback(4150, 4096), "fork_pos=4150, lcp=4096 must return false");
    CHECK(bco_allow_cold_fallback(4150, 128), "fork_pos=4150, lcp=128 must return true");
    CHECK(bco_allow_cold_fallback(0, 4096), "fork_pos=0, lcp=4096 must return true");
    CHECK(!bco_allow_cold_fallback(256, 256), "fork_pos=256, lcp=256 must return false");
    CHECK(bco_allow_cold_fallback(256, 255), "fork_pos=256, lcp=255 must return true");
    CHECK(bco_allow_cold_fallback(0, 0), "fork_pos=0, lcp=0 must return true");
    std::printf("  [P1.5-4] BCO bco_allow_cold_fallback PASS\n");
}

void test_prefill_scratch_dirty_and_throttle(const std::string& tmp) {
    std::printf("[9] Prefill scratch dirty-flag, 5s headroom throttle, and CUDA d_tok_embd wiring...\n");

    // 9A. Pure monotonic throttle state machine for nvfp4_prefill::release_scratch()
    {
        using Throttle = nvfp4_prefill::KeepScratchHeadroomThrottle;
        constexpr int64_t kSec = 1000LL * 1000LL * 1000LL;
        Throttle th;
        CHECK(!th.has_healthy_check, "fresh throttle must start unseeded");
        CHECK(!th.can_skip_check(0), "fresh throttle must not skip at t=0");
        CHECK(!th.can_skip_check(10 * kSec), "fresh throttle must not skip at t=10s");

        const int64_t t0 = 100 * kSec;
        th.record_check(t0, /*healthy=*/true);
        CHECK(th.has_healthy_check, "healthy check must arm throttle");
        CHECK(th.can_skip_check(t0), "must skip immediately after healthy check");
        CHECK(th.can_skip_check(t0 + Throttle::kIntervalNs - 1), "must skip just before 5s boundary");
        CHECK(!th.can_skip_check(t0 + Throttle::kIntervalNs), "must re-check at exact 5s boundary");
        CHECK(!th.can_skip_check(t0 + Throttle::kIntervalNs + kSec), "must re-check after 5s boundary");
        CHECK(!th.can_skip_check(t0 - 1), "backward clock jump must force re-check");

        const int64_t t1 = t0 + Throttle::kIntervalNs;
        th.record_check(t1, /*healthy=*/true);
        CHECK(th.can_skip_check(t1 + 4 * kSec), "re-armed throttle must skip within next 5s window");
        CHECK(!th.can_skip_check(t1 + Throttle::kIntervalNs), "re-armed throttle must expire after 5s");

        th.record_check(t1 + Throttle::kIntervalNs, /*healthy=*/false);
        CHECK(!th.has_healthy_check, "unhealthy check must clear throttle");
        CHECK(!th.can_skip_check(t1 + Throttle::kIntervalNs), "unhealthy check must not skip");

        th.record_check(t1 + 10 * kSec, /*healthy=*/true);
        CHECK(th.can_skip_check(t1 + 11 * kSec), "re-healthy check must arm throttle");
        th.reset();
        CHECK(!th.has_healthy_check, "explicit reset must clear throttle");
        CHECK(!th.can_skip_check(t1 + 11 * kSec), "reset throttle must force re-check");
        std::printf("  [9A] KeepScratchHeadroomThrottle 5s state machine PASS\n");
    }

    // 9B. Engine nvfp4_prefill_dirty_ & flash128_v2_dirty_ lifecycle across eval/window/read/end_read
    MuseSpec sp;
    sp.n_layer = 2;
    sp.n_embd = 256;
    sp.n_ff = 512;
    sp.n_head = 4;
    sp.n_kv = 2;
    sp.head_dim = 64;
    sp.n_rot = 64;
    sp.n_vocab = 64;
    sp.window = 8;
    sp.swa_pattern = {1, 0};
    const auto w = generate_muse_weights(sp, 9101u);
    const std::string gguf = join_path(tmp, "muse_stage1_dirty_embd.gguf");
    write_muse_gguf(gguf, w);

    {
        Options o;
        o.model = gguf;
        o.max_context = 128;
        o.prompt_batch = 64;
        o.window = 8;
        o.graphs = true;
        auto e = Engine::open(o);
        auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
        CHECK(mg != nullptr, "9B expected MuseGlimmer");

        CHECK(!SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg), "9B fresh engine nvfp4_prefill_dirty must be false");
        CHECK(!SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg), "9B fresh engine flash128_v2_dirty must be false");

        // Single-token decode eval(n=1) must leave both dirty flags false.
        const int32_t tok0 = 3;
        e->eval(&tok0, 1, true);
        CHECK(!SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg), "9B eval(n=1) must not dirty nvfp4_prefill");
        CHECK(!SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg), "9B eval(n=1) must not dirty flash128_v2");

        // Decode window(t=4) calls end_read() internally and must keep both dirty flags false.
        const int32_t win4[4] = {5, 7, 11, 13};
        e->window(win4, 4);
        e->keep(2);
        CHECK(!SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg), "9B window(t=4) must not dirty nvfp4_prefill");
        CHECK(!SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg), "9B window(t=4) must not dirty flash128_v2");

        // Multi-row eval(n=36 >= kStageRows=32) must set both dirty flags; end_read() must clear both.
        std::vector<int32_t> pf(36);
        for (int i = 0; i < 36; ++i) pf[(size_t) i] = (i * 5 + 1) % sp.n_vocab;
        e->eval(pf.data(), (int) pf.size(), false);
        CHECK(SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg), "9B eval(n>=kStageRows) must dirty nvfp4_prefill");
        CHECK(SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg), "9B eval(n>=kStageRows) must dirty flash128_v2");
        e->end_read();
        CHECK(!SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg), "9B end_read() must clear nvfp4_prefill_dirty");
        CHECK(!SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg), "9B end_read() must clear flash128_v2_dirty");

        // Follow-up decode rounds after end_read() remain clean.
        e->window(win4, 4);
        e->keep(1);
        CHECK(!SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg), "9B post-end_read window must stay clean");
        CHECK(!SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg), "9B post-end_read window must stay clean");

        // Engine::read() must set both dirty flags; end_read() must clear both.
        e->reset();
        const bool read_ok = e->read(pf.data(), 16, nullptr, 0);
        CHECK(read_ok, "9B read(16) failed");
        CHECK(SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg), "9B read() must dirty nvfp4_prefill");
        CHECK(SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg), "9B read() must dirty flash128_v2");
        e->end_read();
        CHECK(!SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg), "9B end_read() after read() must clear nvfp4_prefill");
        CHECK(!SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg), "9B end_read() after read() must clear flash128");

        // burst_window(t >= kStageRows) runs through Engine::run() and must mark both dirty flags.
        if (e->can_burst_window() && e->max_burst_window() >= 32) {
            e->burst_window(pf.data(), 32, /*picks=*/false, [](int, int) { return false; });
            CHECK(SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg),
                  "9B burst_window(t>=kStageRows) must dirty nvfp4_prefill");
            CHECK(SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg),
                  "9B burst_window(t>=kStageRows) must dirty flash128_v2");
            e->burst_keep(1);
            e->end_read();
            CHECK(!SaveExtraOnlyTestAccess::nvfp4_prefill_dirty(*mg),
                  "9B end_read() after burst_window must clear nvfp4_prefill");
            CHECK(!SaveExtraOnlyTestAccess::flash128_v2_dirty(*mg),
                  "9B end_read() after burst_window must clear flash128");
        }
        std::printf("  [9B] Engine dirty-flag lifecycle across eval/window/burst_window/read/end_read PASS\n");
    }

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    // 9C. CUDA Rank 3B: MuseGlimmer cuda_tok_embd_ -> Engine::d_tok_embd_ wiring, rollback, and bit-exact parity
    {
        auto run_embed_arm = [&](const char* env_val, bool expect_wired, bool use_graphs) {
            ScopedEnvVar env_emb("STRATA_POLY_CUDA_GPU_EMBED", env_val);
            struct Df2EmbOffGuard {
                Df2EmbOffGuard() { MuseGlimmer::set_df2_gpu_embed_for_test(0); }
                ~Df2EmbOffGuard() { MuseGlimmer::set_df2_gpu_embed_for_test(-1); }
            } df2_emb_off;
            Options o;
            o.model = gguf;
            o.max_context = 64;
            o.prompt_batch = 32;
            o.window = 8;
            o.batch = 2;
            o.graphs = use_graphs;
            auto e = Engine::open(o);
            auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
            CHECK(mg != nullptr, "9C expected MuseGlimmer");
            CHECK(mg->use_cuda_solo_gpu_embed(), "9C MuseGlimmer::use_cuda_solo_gpu_embed() must be true");
            CHECK(!static_cast<const Engine*>(mg)->Engine::use_cuda_solo_gpu_embed(),
                  "9C base Engine::use_cuda_solo_gpu_embed() must default false");
            CHECK(mg->has_cuda_gpu_embed() == expect_wired, "9C has_cuda_gpu_embed mismatch");
            CHECK(mg->has_engine_gpu_embed() == expect_wired, "9C has_engine_gpu_embed mismatch");
            if (expect_wired) {
                CHECK(SaveExtraOnlyTestAccess::d_tok_embd(*mg) != nullptr, "9C d_tok_embd_ must be wired");
                CHECK(SaveExtraOnlyTestAccess::d_tok_ids(*mg) != nullptr, "9C d_tok_ids_ must be allocated");
                CHECK(SaveExtraOnlyTestAccess::h_tok_ids(*mg) != nullptr, "9C h_tok_ids_ must be allocated");
                CHECK(SaveExtraOnlyTestAccess::tok_ids_cap(*mg) >= 64, "9C tok_ids_cap_ must be >= 64");
            } else {
                CHECK(SaveExtraOnlyTestAccess::d_tok_embd(*mg) == nullptr, "9C d_tok_embd_ must be null when OFF");
            }

            std::vector<std::vector<float>> out;
            // Solo eval(n=1) (exercises try_eval_full_graph when graphs=true, Engine::run when graphs=false)
            const int32_t t0 = 4, t1 = 17;
            e->eval(&t0, 1, true);
            out.push_back(read_logits(*e));
            e->eval(&t1, 1, true);
            out.push_back(read_logits(*e));

            // Solo window(t=4) (exercises Engine::run GPU embed for n=4)
            const int32_t win[4] = {9, 21, 33, 45};
            e->window(win, 4);
            for (int r = 0; r < 4; ++r) out.push_back(read_logits_of(*e, r));
            e->keep(2);

            // Batch step() across 2 sequences (exercises Engine::step GPU embed for R=2)
            e->bind(1);
            e->reset();
            const int32_t s1_p[3] = {12, 24, 36};
            e->eval(s1_p, 3, false);
            const int seqs[2] = {0, 1};
            const int32_t stoks[2] = {51, 62};
            e->step(seqs, stoks, 2);
            out.push_back(read_logits_of(*e, 0));
            out.push_back(read_logits_of(*e, 1));
            return out;
        };

        for (bool use_graphs : {false, true}) {
            const auto ref = run_embed_arm("0", /*expect_wired=*/false, use_graphs);
            const auto got = run_embed_arm("1", /*expect_wired=*/true, use_graphs);
            CHECK(ref.size() == got.size(), "9C output vector count mismatch");
            float worst = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                worst = std::max(worst, max_abs_diff_f32(ref[i], got[i]));
            }
            std::printf("  [9C CUDA d_tok_embd_ parity graphs=%d] max_abs=%.3e PASS\n", use_graphs ? 1 : 0, worst);
            CHECK(worst == 0.0f, "9C CUDA d_tok_embd_ F32 solo+window+step parity must be bit-exact (0.0f)");
        }
    }

    // 9D. MuseGlimmer::default_dcut_min_slope() honors active_cuda_tier_defaults().muse_dcut_low_slope
    {
        Options o;
        o.model = gguf;
        o.max_context = 64;
        o.prompt_batch = 32;
        auto e = Engine::open(o);
        auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
        CHECK(mg != nullptr, "9D expected MuseGlimmer");
        const auto saved = cuda_detail::active_cuda_tier_defaults();
        struct RestoreTier {
            cuda_detail::CudaTierDefaults d;
            ~RestoreTier() { cuda_detail::set_active_cuda_tier_defaults(d); }
        } guard{saved};

        cuda_detail::CudaTierDefaults off_d{};
        cuda_detail::set_active_cuda_tier_defaults(off_d);
        CHECK(std::fabs(mg->default_dcut_min_slope() - 0.16) < 1e-9,
              "9D default_dcut_min_slope must be 0.16 when muse_dcut_low_slope=false");
        constexpr bool q8_v2_env_unset = true;
        if (q8_v2_env_unset) {
            set_muse_q8_decode_v2_for_test(-1);
            CHECK(!muse_q8_decode_v2_enabled(),
                  "9D muse_q8_decode_v2_enabled() must be false when tier default=false");
        }

        cuda_detail::CudaTierDefaults on_d = off_d;
        on_d.muse_dcut_low_slope = true;
        on_d.muse_q8_decode_v2 = true;
        cuda_detail::set_active_cuda_tier_defaults(on_d);
        CHECK(std::fabs(mg->default_dcut_min_slope() - 0.02) < 1e-9,
              "9D default_dcut_min_slope must be 0.02 when muse_dcut_low_slope=true");
        if (q8_v2_env_unset) {
            CHECK(muse_q8_decode_v2_enabled(),
                  "9D muse_q8_decode_v2_enabled() must be true when tier default=true");
        }
        std::printf("  [9D] MuseGlimmer::default_dcut_min_slope() 0.16 <-> 0.02 & muse_q8_decode_v2 tier PASS\n");
    }

    // Run 9F before 9E so cold CUDA Graph capture starts with ensure_fdec_v2_k64_smem_attr() state[dev]==0.
    // 9F. SM89-24G Q8_0 decode v2 KEYS=64 cp.async.cg (rows 1..8) & single-read M=16 (rows 9..16) parity vs stock v2
    {
        int dev = 0, major = 0;
        size_t free_b = 0, total_b = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 &&
            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (size_t(256) << 20)) {
            constexpr int kDim = 128;
            constexpr int kHeads = 32;
            constexpr int kKv = 2;
            constexpr int kKvWidth = kKv * kDim;
            constexpr int kScWidth = kKv * (kDim / 32);
            constexpr int kMaxRows = 16;
            constexpr int kMaxKv = 32768;
            constexpr size_t kScoreFloats = size_t(kMaxRows) * size_t(kHeads) * 114u * 130u;
            const float kScale = 1.0f / std::sqrt(float(kDim));

            auto make_rng = [](uint64_t seed) {
                return [s = seed]() mutable -> uint32_t {
                    uint64_t x = s;
                    x ^= x >> 12;
                    x ^= x << 25;
                    x ^= x >> 27;
                    s = x;
                    return uint32_t((x * 0x2545F4914F6CDD1DULL) >> 32);
                };
            };
            auto next_f = [](auto& rng, bool outlier) -> float {
                const float u1 = std::max(1e-7f, (float(rng() >> 8) + 0.5f) * (1.0f / 16777216.0f));
                const float u2 = (float(rng() >> 8) + 0.5f) * (1.0f / 16777216.0f);
                float v = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
                if (outlier && (rng() & 31u) == 0u) v = (rng() & 1u) ? 15.0f : -15.0f;
                return v;
            };
            auto quant_row = [&](const float* src, int8_t* codes, uint16_t* scales) {
                for (int b = 0; b < kScWidth; ++b) {
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
                    const float d = (amax > 0.0f) ? std::min(amax / 127.0f, 515.5f) : 0.0f;
                    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    scales[b] = strata::quant::fp32_to_fp16(d);
                    for (int j = 0; j < 32; ++j) {
                        const float q = std::min(std::max(std::nearbyint(src[b * 32 + j] * id), -127.0f), 127.0f);
                        codes[b * 32 + j] = static_cast<int8_t>(q);
                    }
                }
            };

            cudaStream_t st = nullptr;
            CHECK(cudaStreamCreate(&st) == cudaSuccess, "9F stream create");
            struct FdecSm89Cleanup {
                cudaStream_t st = nullptr;
                float *d_q = nullptr, *d_score = nullptr, *d_ref = nullptr, *d_got = nullptr, *d_sinks = nullptr;
                int8_t *d_kc = nullptr, *d_vc = nullptr;
                uint16_t *d_ks = nullptr, *d_vs = nullptr;
                long long* d_at = nullptr;
                ~FdecSm89Cleanup() {
                    set_muse_q8_decode_v2_for_test(-1);
                    set_flash_dec_g16_for_test(-1);
                    if (d_at) (void) cudaFree(d_at);
                    if (d_sinks) (void) cudaFree(d_sinks);
                    if (d_vs) (void) cudaFree(d_vs);
                    if (d_ks) (void) cudaFree(d_ks);
                    if (d_vc) (void) cudaFree(d_vc);
                    if (d_kc) (void) cudaFree(d_kc);
                    if (d_got) (void) cudaFree(d_got);
                    if (d_ref) (void) cudaFree(d_ref);
                    if (d_score) (void) cudaFree(d_score);
                    if (d_q) (void) cudaFree(d_q);
                    if (st) (void) cudaStreamDestroy(st);
                }
            } cl{};
            cl.st = st;

            const size_t out_floats = size_t(kMaxRows) * kHeads * kDim;
            CHECK(cudaMalloc(&cl.d_q, out_floats * sizeof(float)) == cudaSuccess, "9F alloc d_q");
            CHECK(cudaMalloc(&cl.d_score, kScoreFloats * sizeof(float)) == cudaSuccess, "9F alloc d_score");
            CHECK(cudaMalloc(&cl.d_ref, out_floats * sizeof(float)) == cudaSuccess, "9F alloc d_ref");
            CHECK(cudaMalloc(&cl.d_got, out_floats * sizeof(float)) == cudaSuccess, "9F alloc d_got");
            CHECK(cudaMalloc(&cl.d_sinks, size_t(kHeads) * sizeof(float)) == cudaSuccess, "9F alloc d_sinks");
            CHECK(cudaMalloc(&cl.d_kc, size_t(kMaxKv) * kKvWidth) == cudaSuccess, "9F alloc d_kc");
            CHECK(cudaMalloc(&cl.d_vc, size_t(kMaxKv) * kKvWidth) == cudaSuccess, "9F alloc d_vc");
            CHECK(cudaMalloc(&cl.d_ks, size_t(kMaxKv) * kScWidth * sizeof(uint16_t)) == cudaSuccess, "9F alloc d_ks");
            CHECK(cudaMalloc(&cl.d_vs, size_t(kMaxKv) * kScWidth * sizeof(uint16_t)) == cudaSuccess, "9F alloc d_vs");
            CHECK(cudaMalloc(&cl.d_at, 2 * sizeof(long long)) == cudaSuccess, "9F alloc d_at");

            const Kvq8 kq{cl.d_kc, cl.d_ks, size_t(kKvWidth), size_t(kScWidth)};
            const Kvq8 vq{cl.d_vc, cl.d_vs, size_t(kKvWidth), size_t(kScWidth)};
            std::vector<float> h_q(out_floats), h_sinks(kHeads), row_buf(kKvWidth);
            std::vector<int8_t> h_kc(size_t(kMaxKv) * kKvWidth), h_vc(size_t(kMaxKv) * kKvWidth);
            std::vector<uint16_t> h_ks(size_t(kMaxKv) * kScWidth), h_vs(size_t(kMaxKv) * kScWidth);

            auto poison_buf = [&](float* p, size_t n) {
                CHECK(cudaMemsetAsync(p, 0x7F, n * sizeof(float), st) == cudaSuccess, "9F poison");
            };

            auto fill_and_upload = [&](bool outlier, uint64_t seed) {
                auto rng = make_rng(seed);
                for (float& x : h_q) x = next_f(rng, outlier);
                for (float& x : h_sinks) x = next_f(rng, false) * 0.5f;
                for (int t = 0; t < kMaxKv; ++t) {
                    for (int c = 0; c < kKvWidth; ++c) row_buf[c] = next_f(rng, outlier);
                    quant_row(row_buf.data(), h_kc.data() + size_t(t) * kKvWidth, h_ks.data() + size_t(t) * kScWidth);
                    for (int c = 0; c < kKvWidth; ++c) row_buf[c] = next_f(rng, outlier);
                    quant_row(row_buf.data(), h_vc.data() + size_t(t) * kKvWidth, h_vs.data() + size_t(t) * kScWidth);
                }
                // Inject int8_t(-128) codes to cover the signed-min dequant corner (0x80 ^ 0x80 == 0x00).
                for (size_t i = 17; i < h_kc.size(); i += 257) h_kc[i] = static_cast<int8_t>(-128);
                for (size_t i = 31; i < h_vc.size(); i += 263) h_vc[i] = static_cast<int8_t>(-128);
                CHECK(cudaMemcpy(cl.d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "9F h2d q");
                CHECK(cudaMemcpy(cl.d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                      "9F h2d sinks");
                CHECK(cudaMemcpy(cl.d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice) == cudaSuccess, "9F h2d kc");
                CHECK(cudaMemcpy(cl.d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice) == cudaSuccess, "9F h2d vc");
                CHECK(cudaMemcpy(cl.d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                      "9F h2d ks");
                CHECK(cudaMemcpy(cl.d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                      "9F h2d vs");
            };

            fill_and_upload(false, 0x20260409ULL);

            CHECK(fdec_v2_k64_smem_state_for_test() == 0, "9F expected cold smem state 0 at entry");

            // Cold CUDA Graph capture test BEFORE first eager k64 launch (verifies fail-closed fallback on sm_89 24G)
            {
                const int cap_rows = 8;
                const int64_t cap_pos = kMaxKv - cap_rows;
                const long long h_at[2] = {cap_pos, 0};
                CHECK(cudaMemcpy(cl.d_at, h_at, sizeof(h_at), cudaMemcpyHostToDevice) == cudaSuccess,
                      "9F cold-cap h2d at");
                poison_buf(cl.d_got, out_floats);
                poison_buf(cl.d_score, kScoreFloats);
                set_flash_dec_g16_for_test(1);
                set_muse_q8_decode_v2_for_test(1);
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess, "9F cold begin capture");
                attend(cl.d_q, nullptr, nullptr, 0, cap_rows, cl.d_score, cap_rows, cl.d_got, kDim, kHeads, kKv,
                       kScale, st, 0, 0, false, cl.d_at, kMaxKv, kScoreFloats, kq, vq, cl.d_sinks, kScoreFloats);
                CHECK(cudaStreamEndCapture(st, &gr) == cudaSuccess && gr != nullptr, "9F cold end capture");
                CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0) == cudaSuccess && ge != nullptr,
                      "9F cold instantiate");
                CHECK(cudaGraphLaunch(ge, st) == cudaSuccess, "9F cold graph launch");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "9F cold graph sync");
                CHECK(fdec_v2_k64_smem_state_for_test() == 0, "9F cold capture must leave smem state 0 (fail-closed)");
                const size_t n_out = size_t(cap_rows) * kHeads * kDim;
                std::vector<float> ref(n_out), got(n_out);
                CHECK(cudaMemcpy(got.data(), cl.d_got, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "9F cold d2h got");
                CHECK(attend_g16_q8_v2_sm89_for_test(cl.d_q, 0, cap_rows, cl.d_score, cl.d_ref, kDim, kHeads, kKv,
                                                     kScale, st, 0, cl.d_at, kMaxKv, kScoreFloats, kq, vq, cl.d_sinks,
                                                     false),
                      "9F cold ref launch");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "9F cold ref sync");
                CHECK(cudaMemcpy(ref.data(), cl.d_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "9F cold d2h ref");
                for (float x : got) CHECK(std::isfinite(x), "9F cold capture non-finite output");
                const float ma = max_abs_diff_f32(got, ref);
                CHECK(ma <= 1e-4f, "9F cold CUDA Graph capture parity exceeded 1e-4f");
                (void) cudaGraphExecDestroy(ge);
                (void) cudaGraphDestroy(gr);
            }

            float worst_k64 = 0.0f, worst_m16 = 0.0f;
            bool checked_state_1 = false;

            auto check_tol = [](const std::vector<float>& got, const std::vector<float>& ref, bool outlier,
                                const char* tag, int n_ctx, int64_t pos, int rows, int ring,
                                float& worst_k64_out, float& worst_m16_out) {
                SliceStats stats;
                for (size_t i = 0; i < got.size(); ++i) {
                    CHECK(std::isfinite(got[i]), "9F non-finite output");
                    stats.add(got[i], ref[i]);
                }
                const float ma = static_cast<float>(stats.max_abs);
                const double cs = stats.cos();
                if (rows <= 8) worst_k64_out = std::max(worst_k64_out, ma);
                else worst_m16_out = std::max(worst_m16_out, ma);
                const bool ok = outlier ? (ma <= 1e-3f && cs >= 0.999999) : (ma <= 1e-4f);
                if (!ok) {
                    std::fprintf(stderr, "DIAG 9F %s ol=%d n_ctx=%d pos=%lld rows=%d ring=%d ma=%.6e cos=%.9f\n",
                                 tag, outlier ? 1 : 0, n_ctx, (long long) pos, rows, ring, ma, cs);
                }
                CHECK(ok, tag);
            };

            auto check_pair = [&](int n_ctx, int64_t pos, int rows, int ring, bool use_at, bool use_sinks,
                                  bool outlier, const char* tag) {
                const long long h_at[2] = {pos, 0};
                if (use_at) {
                    CHECK(cudaMemcpy(cl.d_at, h_at, sizeof(h_at), cudaMemcpyHostToDevice) == cudaSuccess,
                          "9F h2d at");
                }
                const long long* at_ptr = use_at ? cl.d_at : nullptr;
                const float* sinks_ptr = use_sinks ? cl.d_sinks : nullptr;
                const size_t n_out = size_t(rows) * kHeads * kDim;
                std::vector<float> ref(n_out), got(n_out);

                poison_buf(cl.d_ref, n_out);
                poison_buf(cl.d_score, kScoreFloats);
                CHECK(attend_g16_q8_v2_sm89_for_test(cl.d_q, use_at ? 0 : pos, rows, cl.d_score, cl.d_ref, kDim,
                                                     kHeads, kKv, kScale, st, ring, at_ptr, n_ctx, kScoreFloats,
                                                     kq, vq, sinks_ptr, false),
                      tag);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "9F sync ref");
                CHECK(cudaMemcpy(ref.data(), cl.d_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "9F d2h ref");

                poison_buf(cl.d_got, n_out);
                poison_buf(cl.d_score, kScoreFloats);
                CHECK(attend_g16_q8_v2_sm89_for_test(cl.d_q, use_at ? 0 : pos, rows, cl.d_score, cl.d_got, kDim,
                                                     kHeads, kKv, kScale, st, ring, at_ptr, n_ctx, kScoreFloats,
                                                     kq, vq, sinks_ptr, true),
                      tag);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "9F sync got");
                if (!checked_state_1 && rows <= 8) {
                    CHECK(fdec_v2_k64_smem_state_for_test() == 1,
                          "9F first eager k64 launch must set smem state 1");
                    checked_state_1 = true;
                }
                CHECK(cudaMemcpy(got.data(), cl.d_got, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "9F d2h got");
                check_tol(got, ref, outlier, tag, n_ctx, pos, rows, ring, worst_k64, worst_m16);
            };

            // Full parity matrix: all rows=1..16 at n_ctx=4099, {1,4,8,9,13,16} at n_ctx=32768,
            // normal (max_abs<=1e-4) + outlier(+-15) (max_abs<=1e-3 && cos>=0.999999 for 114 vs 57 split order),
            // int8(-128), all 4 (at, sinks) combos on boundary rows {1,8,9,16},
            // plus ring wraparound (ring=32768, pos=35000, at=nullptr).
            const int rows_32k[] = {1, 4, 8, 9, 13, 16};
            for (int ol = 0; ol < 2; ++ol) {
                const bool outlier = (ol == 1);
                if (outlier) fill_and_upload(true, 0x99151599ULL);
                for (int rows = 1; rows <= 16; ++rows) {
                    const int64_t pos = 4099LL - rows;
                    check_pair(4099, pos, rows, 0, true, true, outlier, "9F 4099 at+sink parity failed");
                    if (rows == 1 || rows == 8 || rows == 9 || rows == 16) {
                        check_pair(4099, pos, rows, 0, true, false, outlier, "9F 4099 at+nosink parity failed");
                        check_pair(4099, pos, rows, 0, false, true, outlier, "9F 4099 noat+sink parity failed");
                        check_pair(4099, pos, rows, 0, false, false, outlier, "9F 4099 noat+nosink parity failed");
                    }
                }
                for (int rows : rows_32k) {
                    const int64_t pos = int64_t(kMaxKv) - rows;
                    check_pair(kMaxKv, pos, rows, 0, true, true, outlier, "9F 32k at+sink parity failed");
                    if (rows == 8 || rows == 16) {
                        check_pair(kMaxKv, pos, rows, 0, true, false, outlier, "9F 32k at+nosink parity failed");
                        check_pair(kMaxKv, pos, rows, 0, false, true, outlier, "9F 32k noat+sink parity failed");
                        check_pair(kMaxKv, pos, rows, 0, false, false, outlier, "9F 32k noat+nosink parity failed");
                    }
                }
                // Ring wraparound: ring=32768, pos=35000 (pos+rows > ring), at=nullptr
                for (int rows : {1, 8, 9, 16}) {
                    const bool use_sinks = (rows == 1 || rows == 9);
                    check_pair(kMaxKv, 35000LL, rows, kMaxKv, false, use_sinks, outlier,
                               "9F ring wraparound parity failed");
                }
            }

            // Warm CUDA Graph capture + mutated d_at replay for rows={1, 8, 9, 16} (active data is ol==1 outlier):
            // capture at 32768-rows, replay at {1 (56 empty splits), 4099, 4131 (partial 2nd sub32), 32768-rows}.
            set_flash_dec_g16_for_test(1);
            set_muse_q8_decode_v2_for_test(1);
            for (int rows : {1, 8, 9, 16}) {
                const int64_t cap_pos = int64_t(kMaxKv) - rows;
                const long long h_cap_at[2] = {cap_pos, 0};
                CHECK(cudaMemcpy(cl.d_at, h_cap_at, sizeof(h_cap_at), cudaMemcpyHostToDevice) == cudaSuccess,
                      "9F warm-cap h2d at");
                poison_buf(cl.d_got, out_floats);
                poison_buf(cl.d_score, kScoreFloats);
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess, "9F warm begin capture");
                attend(cl.d_q, nullptr, nullptr, 0, rows, cl.d_score, rows, cl.d_got, kDim, kHeads, kKv, kScale, st,
                       0, 0, false, cl.d_at, kMaxKv, kScoreFloats, kq, vq, cl.d_sinks, kScoreFloats);
                CHECK(cudaStreamEndCapture(st, &gr) == cudaSuccess && gr != nullptr, "9F warm end capture");
                CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0) == cudaSuccess && ge != nullptr,
                      "9F warm instantiate");

                const int64_t replay_positions[] = {1LL, 4099LL, 4131LL, cap_pos};
                const size_t n_out = size_t(rows) * kHeads * kDim;
                std::vector<float> ref(n_out), got(n_out);
                for (int64_t rpos : replay_positions) {
                    const long long h_rat[2] = {rpos, 0};
                    CHECK(cudaMemcpy(cl.d_at, h_rat, sizeof(h_rat), cudaMemcpyHostToDevice) == cudaSuccess,
                          "9F replay h2d at");
                    poison_buf(cl.d_got, n_out);
                    poison_buf(cl.d_score, kScoreFloats);
                    CHECK(cudaGraphLaunch(ge, st) == cudaSuccess, "9F warm graph launch");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "9F warm graph sync");
                    CHECK(cudaMemcpy(got.data(), cl.d_got, n_out * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "9F warm d2h got");

                    poison_buf(cl.d_ref, n_out);
                    poison_buf(cl.d_score, kScoreFloats);
                    CHECK(attend_g16_q8_v2_sm89_for_test(cl.d_q, 0, rows, cl.d_score, cl.d_ref, kDim, kHeads, kKv,
                                                         kScale, st, 0, cl.d_at, kMaxKv, kScoreFloats, kq, vq,
                                                         cl.d_sinks, false),
                          "9F warm ref launch");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "9F warm ref sync");
                    CHECK(cudaMemcpy(ref.data(), cl.d_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "9F warm d2h ref");
                    check_tol(got, ref, /*outlier=*/true,
                              "9F warm CUDA Graph mutated-at replay parity failed", kMaxKv, rpos, rows, 0,
                              worst_k64, worst_m16);
                }
                (void) cudaGraphExecDestroy(ge);
                (void) cudaGraphDestroy(gr);
            }
            CHECK(checked_state_1, "9F k64 smem state=1 assertion was not executed");
            std::printf("  [9F SM89-24G Q8_DECODE_V2 k64/m16 parity] k64_max=%.3e m16_max=%.3e PASS\n",
                        worst_k64, worst_m16);
        }
    }

    // 9E. CUDA Rank 4: STRATA_POLY_MUSE_Q8_DECODE_V2=1 parity vs baseline =0 (<= 1e-4 max_abs, incl. >128-split join_v2)
    {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
            constexpr int kDim = 128;
            constexpr int kHeads = 32;
            constexpr int kKv = 2;
            constexpr int kKvWidth = kKv * kDim;
            constexpr int kScWidth = kKv * (kDim / 32);
            constexpr int kMaxRows = 16;
            const float kScale = 1.0f / std::sqrt(float(kDim));

            size_t free_b = 0, total_b = 0;
            const bool can_test_long =
                (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (size_t(1) << 30));
            const int kMaxKv = can_test_long ? 135168 : 4224;
            const size_t kScoreFloats = size_t(kMaxRows) * size_t(kHeads) * 256u * 130u;

            std::vector<float> h_q((size_t) kMaxRows * kHeads * kDim);
            std::vector<int8_t> h_kc((size_t) kMaxKv * kKvWidth), h_vc((size_t) kMaxKv * kKvWidth);
            std::vector<uint16_t> h_ks((size_t) kMaxKv * kScWidth), h_vs((size_t) kMaxKv * kScWidth);
            std::vector<float> h_sinks(kHeads);
            auto next_u32 = [state = 0x51a7beefu]() mutable -> uint32_t {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                return state;
            };
            for (float& x : h_q) x = (float(int(next_u32() & 255u) - 128) / 128.0f) * 0.7f;
            for (float& x : h_sinks) x = (float(int(next_u32() & 255u) - 128) / 128.0f) * 0.5f;
            // Small valid FP16 scale table in [0.005, 0.03]
            const uint16_t sc_lut[8] = {0x1D1Eu, 0x1E66u, 0x2000u, 0x2199u, 0x2333u, 0x24CCu, 0x2666u, 0x27AEu};
            for (size_t i = 0; i < h_kc.size(); ++i) {
                const uint32_t r = next_u32();
                h_kc[i] = static_cast<int8_t>(int(r & 255u) - 128);
                h_vc[i] = static_cast<int8_t>(int((r >> 8) & 255u) - 128);
            }
            for (size_t i = 0; i < h_ks.size(); ++i) {
                const uint32_t r = next_u32();
                h_ks[i] = sc_lut[r & 7u];
                h_vs[i] = sc_lut[(r >> 3) & 7u];
            }

            cudaStream_t st = nullptr;
            CHECK(cudaStreamCreate(&st) == cudaSuccess, "9E stream create");
            float *d_q = nullptr, *d_score = nullptr, *d_out_ref = nullptr, *d_out_v2 = nullptr, *d_sinks = nullptr;
            int8_t *d_kc = nullptr, *d_vc = nullptr;
            uint16_t *d_ks = nullptr, *d_vs = nullptr;
            long long* d_at = nullptr;
            struct Q8V2Cleanup {
                cudaStream_t st;
                float *d_q, *d_score, *d_out_ref, *d_out_v2, *d_sinks;
                int8_t *d_kc, *d_vc;
                uint16_t *d_ks, *d_vs;
                long long* d_at;
                ~Q8V2Cleanup() {
                    set_muse_q8_decode_v2_for_test(-1);
                    set_flash_dec_g16_for_test(-1);
                    if (d_at) (void) cudaFree(d_at);
                    if (d_sinks) (void) cudaFree(d_sinks);
                    if (d_vs) (void) cudaFree(d_vs);
                    if (d_ks) (void) cudaFree(d_ks);
                    if (d_vc) (void) cudaFree(d_vc);
                    if (d_kc) (void) cudaFree(d_kc);
                    if (d_out_v2) (void) cudaFree(d_out_v2);
                    if (d_out_ref) (void) cudaFree(d_out_ref);
                    if (d_score) (void) cudaFree(d_score);
                    if (d_q) (void) cudaFree(d_q);
                    if (st) (void) cudaStreamDestroy(st);
                }
            } cl{st, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

            const size_t out_floats = size_t(kMaxRows) * kHeads * kDim;
            CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess, "9E alloc d_q");
            cl.d_q = d_q;
            CHECK(cudaMalloc(&d_score, kScoreFloats * sizeof(float)) == cudaSuccess, "9E alloc d_score");
            cl.d_score = d_score;
            CHECK(cudaMalloc(&d_out_ref, out_floats * sizeof(float)) == cudaSuccess, "9E alloc d_out_ref");
            cl.d_out_ref = d_out_ref;
            CHECK(cudaMalloc(&d_out_v2, out_floats * sizeof(float)) == cudaSuccess, "9E alloc d_out_v2");
            cl.d_out_v2 = d_out_v2;
            CHECK(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)) == cudaSuccess, "9E alloc d_sinks");
            cl.d_sinks = d_sinks;
            CHECK(cudaMalloc(&d_kc, h_kc.size()) == cudaSuccess, "9E alloc d_kc");
            cl.d_kc = d_kc;
            CHECK(cudaMalloc(&d_vc, h_vc.size()) == cudaSuccess, "9E alloc d_vc");
            cl.d_vc = d_vc;
            CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)) == cudaSuccess, "9E alloc d_ks");
            cl.d_ks = d_ks;
            CHECK(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)) == cudaSuccess, "9E alloc d_vs");
            cl.d_vs = d_vs;
            CHECK(cudaMalloc(&d_at, sizeof(long long) * 2) == cudaSuccess, "9E alloc d_at");
            cl.d_at = d_at;

            CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "9E h2d q");
            CHECK(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                      cudaSuccess,
                  "9E h2d sinks");
            CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice) == cudaSuccess, "9E h2d kc");
            CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice) == cudaSuccess, "9E h2d vc");
            CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                  "9E h2d ks");
            CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                  "9E h2d vs");

            const Kvq8 kq{d_kc, d_ks, size_t(kKvWidth), size_t(kScWidth)};
            const Kvq8 vq{d_vc, d_vs, size_t(kKvWidth), size_t(kScWidth)};

            struct Case {
                const char* label;
                int rows;
                int64_t pos;
                int window;
                int ring;
                bool use_at;
                bool use_sinks;
            };
            std::vector<Case> cases = {
                {"global_1tile_r1",  1,    24,   0,  0, false, false},
                {"global_2tile_r4",  4,    56,   0,  0, false, false},
                {"global_3tile_r8",  8,    88,   0,  0, false, true},
                {"global_4k_r16",   16,  4096,   0,  0, false, false},
                {"swa_ring_r16",    16,   200,  64, 80, false, false},
                {"global_at_r8",     8,   513,   0,  0, true,  false},
            };
            if (can_test_long) {
                cases.push_back({"global_135k_r1",  1, 135000, 0, 0, false, false});
                cases.push_back({"global_135k_r16", 16, 135000, 0, 0, false, false});
            }

            set_flash_dec_g16_for_test(1);
            float worst_v2 = 0.0f;
            for (const Case& c : cases) {
                const long long* at_ptr = nullptr;
                int room = 0;
                if (c.use_at) {
                    const long long h_at[2] = {c.pos, 0};
                    CHECK(cudaMemcpy(d_at, h_at, sizeof(h_at), cudaMemcpyHostToDevice) == cudaSuccess, "9E h2d at");
                    at_ptr = d_at;
                    room = int(c.pos + c.rows);
                }
                const float* sinks_ptr = c.use_sinks ? d_sinks : nullptr;
                const size_t n_out = size_t(c.rows) * kHeads * kDim;
                std::vector<float> ref(n_out), got(n_out);

                set_muse_q8_decode_v2_for_test(0);
                CHECK(!muse_q8_decode_v2_enabled(), "9E override=0 must disable muse_q8_decode_v2");
                attend(d_q, nullptr, nullptr, c.use_at ? 0 : c.pos, c.rows, d_score, c.rows, d_out_ref, kDim, kHeads,
                       kKv, kScale, st, c.window, c.ring, false, at_ptr, room, kScoreFloats, kq, vq, sinks_ptr,
                       kScoreFloats);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "9E sync ref");
                CHECK(cudaMemcpy(ref.data(), d_out_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "9E d2h ref");

                set_muse_q8_decode_v2_for_test(1);
                CHECK(muse_q8_decode_v2_enabled(), "9E override=1 must enable muse_q8_decode_v2");
                CHECK(cudaMemsetAsync(d_out_v2, 0, n_out * sizeof(float), st) == cudaSuccess, "9E memset v2");
                attend(d_q, nullptr, nullptr, c.use_at ? 0 : c.pos, c.rows, d_score, c.rows, d_out_v2, kDim, kHeads,
                       kKv, kScale, st, c.window, c.ring, false, at_ptr, room, kScoreFloats, kq, vq, sinks_ptr,
                       kScoreFloats);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "9E sync v2");
                CHECK(cudaMemcpy(got.data(), d_out_v2, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "9E d2h v2");
                const float ma = max_abs_diff_f32(got, ref);
                worst_v2 = std::max(worst_v2, ma);
                CHECK(ma <= 1e-4f, "9E Q8_DECODE_V2 parity exceeded 1e-4f vs baseline");
            }
            std::printf("  [9E CUDA Q8_DECODE_V2 parity (long=%d)] max_abs=%.3e PASS\n",
                        can_test_long ? 1 : 0, worst_v2);
        }
    }

#endif
}


void run_all(const std::string& tmp) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    // Run M1C before test_nvfp4_kv_parity() so [M1C-2b]'s cold-capture prewarm check starts with
    // genuinely cold ensure_wave_k64_smem_attr() state[dev]==0 even on sm120-96g-linux.
    test_cuda_nvfp4_d128_parity(tmp);
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    test_nvfp4_kv_parity(tmp);
#endif
    test_p15_bco_allow_cold_fallback();
    test_prefill_scratch_dirty_and_throttle(tmp);
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_nvfp4_kv_test", run_all);
}
