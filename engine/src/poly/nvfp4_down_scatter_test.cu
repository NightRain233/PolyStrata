// src/poly/nvfp4_down_scatter_test.cu - Blackwell sm_120 GPU parity and guardrail tests for
// 2-stage NVFP4 x2 pipeline (STAGES=2 vs STAGES=3) and fused Down-projection weighted scatter-add
// (STRATA_POLY_NVFP4_DOWN_SCATTER=1).
//
// usage: poly_nvfp4_down_scatter_test   (exit 0: PASS; 77: no sm_120 NVFP4 x2 support)
#include "i8_quantize_slice.hpp"
#include "mmq.hpp"
#include "nvfp4_x2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace strata::poly;

namespace {

constexpr int kTypeNvfp4 = 40;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeIQ3_S = 21;
constexpr int kTypeF16 = 1;

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    const size_t bytes = std::max<size_t>(1, v.size()) * sizeof(T);
    if (!ck(cudaMalloc(&d, bytes), "cudaMalloc")) return nullptr;
    if (!v.empty() && !ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D")) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

// Fill synthetic NVFP4 blocks (36 bytes = 4 UE4M3 scales + 32 code bytes) with finite normal scales.
void fill_nvfp4_weights(std::vector<uint8_t>& buf, std::mt19937& rng) {
    for (size_t off = 0; off + x2::kBlockBytes <= buf.size(); off += x2::kBlockBytes) {
        for (int s = 0; s < 4; ++s) {
            buf[off + s] = static_cast<uint8_t>(0x10u + (rng() % 0x58u));
        }
        for (int c = 4; c < x2::kBlockBytes; ++c) {
            buf[off + c] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }
}

// Test 1: 0-ULP bit-exact parity of STAGES=2 vs STAGES=3 on nvfp4_x2_mul and nvfp4_x2_mul_at
// across FAST={0, 1}, w_rows={1024, 2048, 300}, w_cols={512, 2048}, with and without from/ids.
bool test_stages2_bitexact(int64_t w_rows, int64_t w_cols, std::mt19937& rng) {
    constexpr int kExperts = 8;
    const int32_t bounds_h[kExperts + 1] = {0, 73, 73, 80, 145, 146, 210, 211, 275};
    const int64_t total_routed = bounds_h[kExperts];
    const int64_t max_rows = 73;
    const int64_t unique_toks = 67;

    const size_t w_row = static_cast<size_t>(w_cols / x2::kBlock) * x2::kBlockBytes;
    const size_t mat_bytes = static_cast<size_t>(w_rows) * w_row;
    const size_t stride = (mat_bytes + 15u) / 16u * 16u;

    std::vector<uint8_t> w_contig(stride * kExperts, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> one(mat_bytes, 0);
        fill_nvfp4_weights(one, rng);
        std::memcpy(&w_contig[e * stride], one.data(), mat_bytes);
    }

    const int perm_e[kExperts] = {5, 1, 7, 0, 3, 6, 2, 4};
    std::vector<int64_t> at_h(kExperts, 0);
    size_t cursor = 0;
    for (int slot = 0; slot < kExperts; ++slot) {
        const int e = perm_e[slot];
        at_h[e] = static_cast<int64_t>(cursor);
        cursor += stride + static_cast<size_t>((slot % 3) * 256);
    }
    std::vector<uint8_t> w_scat(cursor, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::memcpy(&w_scat[static_cast<size_t>(at_h[e])], &w_contig[e * stride], mat_bytes);
    }

    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> x_uniq(static_cast<size_t>(unique_toks * w_cols));
    for (int64_t r = 0; r < unique_toks; ++r) {
        const float s = 0.25f + std::fabs(normal(rng));
        for (int64_t c = 0; c < w_cols; ++c) x_uniq[static_cast<size_t>(r * w_cols + c)] = normal(rng) * s;
    }
    std::vector<float> x_routed(static_cast<size_t>(total_routed * w_cols));
    for (int64_t r = 0; r < total_routed; ++r) {
        const float s = 0.25f + std::fabs(normal(rng));
        for (int64_t c = 0; c < w_cols; ++c) x_routed[static_cast<size_t>(r * w_cols + c)] = normal(rng) * s;
    }

    std::vector<int32_t> from_h(static_cast<size_t>(total_routed));
    std::vector<int32_t> ids_h(static_cast<size_t>(total_routed));
    for (int64_t i = 0; i < total_routed; ++i) {
        from_h[static_cast<size_t>(i)] = static_cast<int32_t>((i * 13 + 5) % unique_toks);
        ids_h[static_cast<size_t>(i)] = static_cast<int32_t>((i * 37 + 11) % total_routed);
    }

    uint8_t* dw_c = upload(w_contig);
    uint8_t* dw_s = upload(w_scat);
    int64_t* dat = upload(at_h);
    float* dx_uniq = upload(x_uniq);
    float* dx_routed = upload(x_routed);
    int32_t* dbounds = upload(std::vector<int32_t>(bounds_h, bounds_h + kExperts + 1));
    int32_t* dfrom = upload(from_h);
    int32_t* dids = upload(ids_h);
    void* xq_uniq = nullptr;
    void* xq_routed = nullptr;
    float* dy = nullptr;
    bool ok = dw_c && dw_s && dat && dx_uniq && dx_routed && dbounds && dfrom && dids &&
              ck(cudaMalloc(&xq_uniq, x2::rows_bytes(unique_toks, w_cols)), "malloc xq_uniq") &&
              ck(cudaMalloc(&xq_routed, x2::rows_bytes(total_routed, w_cols)), "malloc xq_routed") &&
              ck(cudaMalloc(&dy, static_cast<size_t>(total_routed * w_rows) * sizeof(float)), "malloc dy");

    if (ok) {
        nvfp4_x2_quantize(dx_uniq, nullptr, xq_uniq, w_cols, w_cols, unique_toks, nullptr);
        nvfp4_x2_quantize(dx_routed, nullptr, xq_routed, w_cols, w_cols, total_routed, nullptr);
        ok = ck(cudaDeviceSynchronize(), "quantize sync");
    }

    auto run_case = [&](bool fast, bool stages2, bool use_at, bool dense, bool use_ids,
                        bool use_from) -> std::vector<float> {
        nvfp4_x2_set_fast_override(fast ? 1 : 0);
        nvfp4_x2_set_stages2_override(stages2 ? 1 : 0);
        const int64_t out_rows = dense ? unique_toks : total_routed;
        std::vector<float> y(static_cast<size_t>(out_rows * w_rows), 0.f);
        cudaMemset(dy, 0, y.size() * sizeof(float));
        if (dense) {
            nvfp4_x2_mul(dw_c, w_rows, w_cols, 0, 1, xq_uniq, nullptr, nullptr, unique_toks, unique_toks, dy, w_rows,
                         nullptr, nullptr);
        } else {
            const void* xq_use = use_from ? xq_uniq : xq_routed;
            const int64_t xq_rows = use_from ? unique_toks : total_routed;
            const int32_t* ids_use = use_ids ? dids : nullptr;
            const int32_t* from_use = use_from ? dfrom : nullptr;
            if (use_at) {
                nvfp4_x2_mul_at(dw_s, dat, w_rows, w_cols, kExperts, xq_use, dbounds, ids_use, xq_rows, max_rows, dy,
                                w_rows, nullptr, from_use);
            } else {
                nvfp4_x2_mul(dw_c, w_rows, w_cols, stride, kExperts, xq_use, dbounds, ids_use, xq_rows, max_rows, dy,
                             w_rows, nullptr, from_use);
            }
        }
        cudaDeviceSynchronize();
        cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        return y;
    };

    if (ok) {
        struct Variant {
            const char* label;
            bool use_at;
            bool dense;
            bool use_ids;
            bool use_from;
        };
        const Variant variants[] = {
            {"dense", false, true, false, false},
            {"mul_plain", false, false, false, false},
            {"mul_ids_from", false, false, true, true},
            {"mul_at_plain", true, false, false, false},
            {"mul_at_ids_from", true, false, true, true},
        };
        for (const Variant& v : variants) {
            const auto ref_f0_s3 = run_case(false, false, v.use_at, v.dense, v.use_ids, v.use_from);
            const auto f0_s2 = run_case(false, true, v.use_at, v.dense, v.use_ids, v.use_from);
            const auto f1_s3 = run_case(true, false, v.use_at, v.dense, v.use_ids, v.use_from);
            const auto f1_s2 = run_case(true, true, v.use_at, v.dense, v.use_ids, v.use_from);

            const size_t bytes = ref_f0_s3.size() * sizeof(float);
            const bool eq_f0 = std::memcmp(ref_f0_s3.data(), f0_s2.data(), bytes) == 0;
            const bool eq_f1_s3 = std::memcmp(ref_f0_s3.data(), f1_s3.data(), bytes) == 0;
            const bool eq_f1_s2 = std::memcmp(ref_f0_s3.data(), f1_s2.data(), bytes) == 0;
            double sum_abs = 0.0;
            bool all_finite = true;
            for (float x : ref_f0_s3) {
                if (!std::isfinite(x)) all_finite = false;
                sum_abs += std::fabs(x);
            }
            const bool pass = eq_f0 && eq_f1_s3 && eq_f1_s2 && all_finite && sum_abs > 1.0;
            if (!pass) {
                std::printf("FAIL Test 1 [%lld x %lld] %s: f0_s2=%d f1_s3=%d f1_s2=%d finite=%d sum=%.3f\n",
                            (long long) w_rows, (long long) w_cols, v.label, (int) eq_f0, (int) eq_f1_s3,
                            (int) eq_f1_s2, (int) all_finite, sum_abs);
                ok = false;
            }
        }
        std::printf("Test 1 STAGES=2 vs STAGES=3 [%lld x %lld]: %s\n", (long long) w_rows, (long long) w_cols,
                    ok ? "0-ULP PASS" : "FAIL");
    }

    nvfp4_x2_set_fast_override(-1);
    nvfp4_x2_set_stages2_override(-1);
    for (void* p : {(void*) dw_c, (void*) dw_s, (void*) dat, (void*) dx_uniq, (void*) dx_routed, (void*) dbounds,
                    (void*) dfrom, (void*) dids, xq_uniq, xq_routed, (void*) dy}) {
        if (p) cudaFree(p);
    }
    return ok;
}

// Test 2: rel_l2 < 1e-5 parity of nvfp4_x2_mul_at_scatter and per-slice nvfp4_x2_mul_scatter (bounds + j)
// vs nvfp4_x2_mul + reference gather-add with 8-expert concurrent token contention, non-zero initial fo_,
// negative & zero router weights, untouched tokens, and tail w_rows=300.
bool test_scatter_parity(int64_t w_rows, int64_t w_cols, bool use_from, std::mt19937& rng) {
    constexpr int kExperts = 8;
    constexpr int kTokens = 96;
    constexpr int kContendedTokens = 70;  // routed to ALL 8 experts (> kN=64 rows/expert + 8-way atomicAdd contention)
    constexpr int kUntouchedStart = 88;   // tokens [88..96) receive zero routed rows

    std::vector<int32_t> bounds_h(kExperts + 1, 0);
    std::vector<int32_t> row_tok_h;
    std::vector<float> row_w_h;
    std::uniform_real_distribution<float> pos_w(0.05f, 1.25f);
    std::uniform_real_distribution<float> neg_w(-1.25f, -0.05f);

    int64_t max_rows = 0;
    for (int e = 0; e < kExperts; ++e) {
        bounds_h[e] = static_cast<int32_t>(row_tok_h.size());
        for (int t = 0; t < kContendedTokens; ++t) {
            row_tok_h.push_back(t);
        }
        const int extra = (e * 5 + 3) % (kUntouchedStart - kContendedTokens);
        for (int k = 0; k < extra; ++k) {
            row_tok_h.push_back(kContendedTokens + k);
        }
        const int64_t cnt = static_cast<int64_t>(row_tok_h.size()) - bounds_h[e];
        max_rows = std::max(max_rows, cnt);
    }
    bounds_h[kExperts] = static_cast<int32_t>(row_tok_h.size());
    const int64_t total_routed = bounds_h[kExperts];
    const int64_t xq_rows = use_from ? kTokens : total_routed;

    row_w_h.resize(static_cast<size_t>(total_routed));
    for (int64_t r = 0; r < total_routed; ++r) {
        if (r % 7 == 0) row_w_h[static_cast<size_t>(r)] = 0.0f;
        else if (r % 3 == 0) row_w_h[static_cast<size_t>(r)] = neg_w(rng);
        else row_w_h[static_cast<size_t>(r)] = pos_w(rng);
    }

    const size_t w_row = static_cast<size_t>(w_cols / x2::kBlock) * x2::kBlockBytes;
    const size_t mat_bytes = static_cast<size_t>(w_rows) * w_row;
    const size_t stride = (mat_bytes + 15u) / 16u * 16u;

    std::vector<uint8_t> w_contig(stride * kExperts, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> one(mat_bytes, 0);
        fill_nvfp4_weights(one, rng);
        std::memcpy(&w_contig[e * stride], one.data(), mat_bytes);
    }

    const int perm_e[kExperts] = {6, 2, 0, 7, 4, 1, 5, 3};
    std::vector<int64_t> at_h(kExperts, 0);
    size_t cursor = 0;
    for (int slot = 0; slot < kExperts; ++slot) {
        const int e = perm_e[slot];
        at_h[e] = static_cast<int64_t>(cursor);
        cursor += stride + static_cast<size_t>((slot % 4) * 128);
    }
    std::vector<uint8_t> w_scat(cursor, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::memcpy(&w_scat[static_cast<size_t>(at_h[e])], &w_contig[e * stride], mat_bytes);
    }

    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> x_h(static_cast<size_t>(xq_rows * w_cols));
    for (int64_t r = 0; r < xq_rows; ++r) {
        const float s = 0.25f + std::fabs(normal(rng));
        for (int64_t c = 0; c < w_cols; ++c) x_h[static_cast<size_t>(r * w_cols + c)] = normal(rng) * s;
    }

    std::vector<float> init_fo(static_cast<size_t>(kTokens * w_rows));
    for (float& v : init_fo) v = normal(rng) * 0.75f;

    uint8_t* dw_c = upload(w_contig);
    uint8_t* dw_s = upload(w_scat);
    int64_t* dat = upload(at_h);
    float* dx = upload(x_h);
    int32_t* dbounds = upload(bounds_h);
    int32_t* drow_tok = upload(row_tok_h);
    float* drow_w = upload(row_w_h);
    void* xq = nullptr;
    float* dy_ref = nullptr;
    float* dfo = nullptr;
    bool ok = dw_c && dw_s && dat && dx && dbounds && drow_tok && drow_w &&
              ck(cudaMalloc(&xq, x2::rows_bytes(xq_rows, w_cols)), "malloc xq") &&
              ck(cudaMalloc(&dy_ref, static_cast<size_t>(total_routed * w_rows) * sizeof(float)), "malloc dy_ref") &&
              ck(cudaMalloc(&dfo, init_fo.size() * sizeof(float)), "malloc dfo");

    if (ok) {
        nvfp4_x2_quantize(dx, nullptr, xq, w_cols, w_cols, xq_rows, nullptr);
        nvfp4_x2_set_fast_override(0);
        nvfp4_x2_set_stages2_override(0);
        nvfp4_x2_mul(dw_c, w_rows, w_cols, stride, kExperts, xq, dbounds, nullptr, xq_rows, max_rows, dy_ref, w_rows,
                     nullptr, use_from ? drow_tok : nullptr);
        ok = ck(cudaDeviceSynchronize(), "ref mul sync");
    }

    std::vector<float> y_ref(static_cast<size_t>(total_routed * w_rows), 0.f);
    std::vector<double> fo_ref(init_fo.size(), 0.0);
    if (ok) {
        ok = ck(cudaMemcpy(y_ref.data(), dy_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "ref D2H");
        for (size_t i = 0; i < init_fo.size(); ++i) fo_ref[i] = static_cast<double>(init_fo[i]);
        for (int64_t r = 0; r < total_routed; ++r) {
            const int32_t tok = row_tok_h[static_cast<size_t>(r)];
            const double w = static_cast<double>(row_w_h[static_cast<size_t>(r)]);
            for (int64_t c = 0; c < w_rows; ++c) {
                fo_ref[static_cast<size_t>(tok * w_rows + c)] +=
                    static_cast<double>(y_ref[static_cast<size_t>(r * w_rows + c)]) * w;
            }
        }
    }

    auto verify_fo = [&](const char* label, const std::vector<float>& got) -> bool {
        double err2 = 0.0;
        double ref2 = 0.0;
        bool all_finite = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) all_finite = false;
            const double diff = static_cast<double>(got[i]) - fo_ref[i];
            err2 += diff * diff;
            ref2 += fo_ref[i] * fo_ref[i];
        }
        const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        // Untouched tokens must preserve initial fo_ bit-for-bit.
        const size_t untouched_off = static_cast<size_t>(kUntouchedStart * w_rows);
        const size_t untouched_bytes = (init_fo.size() - untouched_off) * sizeof(float);
        const bool untouched_exact =
            std::memcmp(got.data() + untouched_off, init_fo.data() + untouched_off, untouched_bytes) == 0;
        const bool pass = all_finite && ref2 > 1.0 && rel_l2 < 1e-5 && untouched_exact;
        if (!pass) {
            std::printf("FAIL Test 2 [%lld x %lld] (%s, from=%d): rel_l2=%.3e finite=%d untouched=%d ref2=%.3e\n",
                        (long long) w_rows, (long long) w_cols, label, (int) use_from, rel_l2, (int) all_finite,
                        (int) untouched_exact, ref2);
        }
        return pass;
    };

    if (ok) {
        const bool use_mmq = Mmq::nvfp4(kTypeNvfp4, w_cols);
        Mmq mmq;
        std::vector<float> got(init_fo.size(), 0.f);
        const int32_t* from_ptr = use_from ? drow_tok : nullptr;

        for (int fast : {0, 1}) {
            nvfp4_x2_set_fast_override(fast);

            // (a) Grouped mul_at_scatter
            cudaMemcpy(dfo, init_fo.data(), init_fo.size() * sizeof(float), cudaMemcpyHostToDevice);
            if (use_mmq) {
                const bool ran = mmq.mul_at_scatter(dw_s, dat, kTypeNvfp4, w_rows, w_cols, kExperts, xq, dbounds,
                                                    drow_tok, drow_w, xq_rows, max_rows, dfo, w_rows, nullptr,
                                                    from_ptr);
                if (!ran) {
                    std::printf("FAIL Test 2: Mmq::mul_at_scatter returned false for valid NVFP4\n");
                    ok = false;
                }
            } else {
                nvfp4_x2_mul_at_scatter(dw_s, dat, w_rows, w_cols, kExperts, xq, dbounds, drow_tok, drow_w, xq_rows,
                                        max_rows, dfo, w_rows, nullptr, from_ptr);
            }
            cudaDeviceSynchronize();
            cudaMemcpy(got.data(), dfo, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            ok = verify_fo(fast ? "mul_at_scatter_fast1" : "mul_at_scatter_fast0", got) && ok;

            // (b) Per-slice mul_scatter (bounds + j, n=1) matching !dn_at_ok fallback in engine.cpp
            cudaMemcpy(dfo, init_fo.data(), init_fo.size() * sizeof(float), cudaMemcpyHostToDevice);
            for (int j = 0; j < kExperts; ++j) {
                const int64_t slice_len = bounds_h[j + 1] - bounds_h[j];
                const uint8_t* wj = dw_s + static_cast<size_t>(at_h[j]);
                if (use_mmq) {
                    const bool ran = mmq.mul_scatter(wj, kTypeNvfp4, w_rows, w_cols, 0, 1, xq, dbounds + j, drow_tok,
                                                     drow_w, xq_rows, slice_len, dfo, w_rows, nullptr, from_ptr);
                    if (!ran) {
                        std::printf("FAIL Test 2: Mmq::mul_scatter returned false for valid NVFP4 slice\n");
                        ok = false;
                    }
                } else {
                    nvfp4_x2_mul_scatter(wj, w_rows, w_cols, 0, 1, xq, dbounds + j, drow_tok, drow_w, xq_rows,
                                         slice_len, dfo, w_rows, nullptr, from_ptr);
                }
            }
            cudaDeviceSynchronize();
            cudaMemcpy(got.data(), dfo, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            ok = verify_fo(fast ? "per_slice_mul_scatter_fast1" : "per_slice_mul_scatter_fast0", got) && ok;
        }
        std::printf("Test 2 scatter parity [%lld x %lld] (from=%d): %s\n", (long long) w_rows, (long long) w_cols,
                    (int) use_from, ok ? "PASS" : "FAIL");
    }

    nvfp4_x2_set_fast_override(-1);
    nvfp4_x2_set_stages2_override(-1);
    for (void* p : {(void*) dw_c, (void*) dw_s, (void*) dat, (void*) dx, (void*) dbounds, (void*) drow_tok,
                    (void*) drow_w, xq, (void*) dy_ref, (void*) dfo}) {
        if (p) cudaFree(p);
    }
    return ok;
}

// Test 3: Mmq::mul_scatter and Mmq::mul_at_scatter guardrails (null pointers, non-NVFP4 types, invalid w_cols).
bool test_mmq_guardrails() {
    Mmq mmq;
    uint8_t* dw = nullptr;
    int64_t* dat = nullptr;
    void* xq = nullptr;
    int32_t* dbounds = nullptr;
    int32_t* dtok = nullptr;
    float* dwts = nullptr;
    float* dfo = nullptr;
    bool ok = ck(cudaMalloc(&dw, 4096), "guard malloc dw") &&
              ck(cudaMalloc(&dat, sizeof(int64_t)), "guard malloc dat") &&
              ck(cudaMalloc(&xq, x2::rows_bytes(4, 512)), "guard malloc xq") &&
              ck(cudaMalloc(&dbounds, 2 * sizeof(int32_t)), "guard malloc dbounds") &&
              ck(cudaMalloc(&dtok, 4 * sizeof(int32_t)), "guard malloc dtok") &&
              ck(cudaMalloc(&dwts, 4 * sizeof(float)), "guard malloc dwts") &&
              ck(cudaMalloc(&dfo, 4 * 128 * sizeof(float)), "guard malloc dfo");
    if (ok) {
        auto expect_false = [&](bool got, const char* why) {
            if (got) {
                std::printf("FAIL Test 3 guardrail: expected false for %s\n", why);
                ok = false;
            }
        };
        // Non-NVFP4 types
        expect_false(mmq.mul_scatter(dw, kTypeQ8_0, 128, 512, 0, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128, nullptr),
                     "mul_scatter Q8_0");
        expect_false(mmq.mul_scatter(dw, kTypeQ4_K, 128, 512, 0, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128, nullptr),
                     "mul_scatter Q4_K");
        expect_false(mmq.mul_scatter(dw, kTypeF16, 128, 512, 0, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128, nullptr),
                     "mul_scatter F16");
        expect_false(mmq.mul_at_scatter(dw, dat, kTypeQ8_0, 128, 512, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128,
                                        nullptr),
                     "mul_at_scatter Q8_0");
        expect_false(mmq.mul_at_scatter(dw, dat, kTypeQ4_K, 128, 512, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128,
                                        nullptr),
                     "mul_at_scatter Q4_K");

        // Invalid w_cols
        for (int64_t bad_cols : {int64_t(0), int64_t(-128), int64_t(64), int64_t(192)}) {
            expect_false(mmq.mul_scatter(dw, kTypeNvfp4, 128, bad_cols, 0, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128,
                                         nullptr),
                         "mul_scatter bad w_cols");
            expect_false(mmq.mul_at_scatter(dw, dat, kTypeNvfp4, 128, bad_cols, 1, xq, dbounds, dtok, dwts, 4, 4, dfo,
                                            128, nullptr),
                         "mul_at_scatter bad w_cols");
        }

        // Null pointer guards
        expect_false(mmq.mul_scatter(nullptr, kTypeNvfp4, 128, 512, 0, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128,
                                     nullptr),
                     "mul_scatter null w");
        expect_false(mmq.mul_scatter(dw, kTypeNvfp4, 128, 512, 0, 1, nullptr, dbounds, dtok, dwts, 4, 4, dfo, 128,
                                     nullptr),
                     "mul_scatter null xq");
        expect_false(mmq.mul_scatter(dw, kTypeNvfp4, 128, 512, 0, 1, xq, dbounds, nullptr, dwts, 4, 4, dfo, 128,
                                     nullptr),
                     "mul_scatter null row_tok");
        expect_false(mmq.mul_scatter(dw, kTypeNvfp4, 128, 512, 0, 1, xq, dbounds, dtok, nullptr, 4, 4, dfo, 128,
                                     nullptr),
                     "mul_scatter null row_w");
        expect_false(mmq.mul_scatter(dw, kTypeNvfp4, 128, 512, 0, 1, xq, dbounds, dtok, dwts, 4, 4, nullptr, 128,
                                     nullptr),
                     "mul_scatter null dst");

        expect_false(mmq.mul_at_scatter(nullptr, dat, kTypeNvfp4, 128, 512, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128,
                                        nullptr),
                     "mul_at_scatter null w");
        expect_false(mmq.mul_at_scatter(dw, nullptr, kTypeNvfp4, 128, 512, 1, xq, dbounds, dtok, dwts, 4, 4, dfo, 128,
                                        nullptr),
                     "mul_at_scatter null at");
        expect_false(mmq.mul_at_scatter(dw, dat, kTypeNvfp4, 128, 512, 1, nullptr, dbounds, dtok, dwts, 4, 4, dfo, 128,
                                        nullptr),
                     "mul_at_scatter null xq");
        expect_false(mmq.mul_at_scatter(dw, dat, kTypeNvfp4, 128, 512, 1, xq, dbounds, nullptr, dwts, 4, 4, dfo, 128,
                                        nullptr),
                     "mul_at_scatter null row_tok");
        expect_false(mmq.mul_at_scatter(dw, dat, kTypeNvfp4, 128, 512, 1, xq, dbounds, dtok, nullptr, 4, 4, dfo, 128,
                                        nullptr),
                     "mul_at_scatter null row_w");
        expect_false(mmq.mul_at_scatter(dw, dat, kTypeNvfp4, 128, 512, 1, xq, dbounds, dtok, dwts, 4, 4, nullptr, 128,
                                        nullptr),
                     "mul_at_scatter null dst");

        // Empty-work no-op with valid NVFP4 pointers returns true when NVFP4 x2 is active
        if (Mmq::nvfp4(kTypeNvfp4, 512)) {
            if (!mmq.mul_scatter(dw, kTypeNvfp4, 128, 512, 0, 0, xq, dbounds, dtok, dwts, 4, 0, dfo, 128, nullptr)) {
                std::printf("FAIL Test 3 guardrail: mul_scatter n=0 returned false\n");
                ok = false;
            }
            if (!mmq.mul_at_scatter(dw, dat, kTypeNvfp4, 128, 512, 0, xq, dbounds, dtok, dwts, 4, 0, dfo, 128,
                                    nullptr)) {
                std::printf("FAIL Test 3 guardrail: mul_at_scatter n=0 returned false\n");
                ok = false;
            }
        }
        std::printf("Test 3 Mmq scatter guardrails: %s\n", ok ? "PASS" : "FAIL");
    }

    for (void* p : {(void*) dw, (void*) dat, xq, (void*) dbounds, (void*) dtok, (void*) dwts, (void*) dfo}) {
        if (p) cudaFree(p);
    }
    return ok;
}

// Test 4: 0-byte bit-exact parity of nvfp4_x2_quantize_slice / Mmq::quantize_slice vs bulk nvfp4_x2_quantize
// across uneven multi-pack splits (blocks + trailing float row_scales), with and without ids, plus bounds errors.
bool test_nvfp4_x2_quantize_slice(std::mt19937& rng) {
    struct SliceCase {
        const char* name;
        int64_t cols;
        int64_t ld;
        std::vector<int64_t> packs;
        bool use_ids;
        bool via_mmq;
    };
    const std::vector<SliceCase> cases = {
        {"2237_768x2+701_noids", 2048, 2048, {768, 768, 701}, false, false},
        {"2237_768x2+701_ids", 2048, 2048, {768, 768, 701}, true, false},
        {"230_1+63+129+37_noids", 512, 512, {1, 63, 129, 37}, false, false},
        {"230_1+63+129+37_ids_ld", 512, 528, {1, 63, 129, 37}, true, false},
        {"2237_mmq_noids", 2048, 2048, {768, 768, 701}, false, true},
        {"230_mmq_ids", 512, 512, {1, 63, 129, 37}, true, true},
    };

    std::normal_distribution<float> normal(0.f, 1.f);
    bool ok = true;

    for (const SliceCase& tc : cases) {
        if (tc.via_mmq && !Mmq::supports_quantize_slice(kTypeNvfp4, tc.cols)) {
            continue;
        }
        int64_t total_rows = 0;
        for (int64_t m : tc.packs) total_rows += m;
        const int64_t src_rows = tc.use_ids ? (total_rows + 19) : total_rows;
        std::vector<float> x_src(static_cast<size_t>(src_rows * tc.ld), 0.f);
        for (int64_t r = 0; r < src_rows; ++r) {
            if (r == 0 || r == src_rows - 1) continue;  // exercise exact zero rows (row_scale == 0)
            const float row_s = 0.05f + 4.0f * std::fabs(normal(rng));
            for (int64_t c = 0; c < tc.cols; ++c) {
                x_src[static_cast<size_t>(r * tc.ld + c)] = normal(rng) * row_s;
            }
        }
        std::vector<int32_t> ids_all;
        if (tc.use_ids) {
            ids_all.resize(static_cast<size_t>(total_rows));
            for (int64_t r = 0; r < total_rows; ++r) {
                ids_all[static_cast<size_t>(r)] = static_cast<int32_t>((r * 31 + 7) % src_rows);
            }
        }

        const size_t total_bytes = x2::rows_bytes(total_rows, tc.cols);
        const size_t block_region_bytes = static_cast<size_t>(total_rows) * x2::row_bytes(tc.cols);
        float* dx_src = upload(x_src);
        int32_t* dids_all = tc.use_ids ? upload(ids_all) : nullptr;
        uint8_t* xq_ref = nullptr;
        uint8_t* xq_slice = nullptr;
        bool alloc_ok = dx_src && (!tc.use_ids || dids_all) &&
                        ck(cudaMalloc(&xq_ref, total_bytes), "cudaMalloc xq_ref") &&
                        ck(cudaMalloc(&xq_slice, total_bytes), "cudaMalloc xq_slice");
        if (alloc_ok) {
            alloc_ok = ck(cudaMemset(xq_ref, 0x5A, total_bytes), "memset xq_ref") &&
                       ck(cudaMemset(xq_slice, 0xA5, total_bytes), "memset xq_slice");
        }
        if (alloc_ok) {
            nvfp4_x2_quantize(dx_src, dids_all, xq_ref, tc.cols, tc.ld, total_rows, nullptr);
            int64_t row_off = 0;
            for (int64_t pack_m : tc.packs) {
                const float* pack_x = tc.use_ids ? dx_src : (dx_src + row_off * tc.ld);
                const int32_t* pack_ids = tc.use_ids ? (dids_all + row_off) : nullptr;
                if (tc.via_mmq) {
                    Mmq::quantize_slice(pack_x, pack_ids, xq_slice, kTypeNvfp4, tc.cols, tc.ld, pack_m, row_off,
                                        total_rows, nullptr);
                } else {
                    nvfp4_x2_quantize_slice(pack_x, pack_ids, xq_slice, tc.cols, tc.ld, pack_m, row_off, total_rows,
                                            nullptr);
                }
                row_off += pack_m;
            }
            if (!ck(cudaDeviceSynchronize(), "quantize_slice sync")) {
                ok = false;
            } else {
                std::vector<uint8_t> h_ref(total_bytes), h_slice(total_bytes);
                if (!ck(cudaMemcpy(h_ref.data(), xq_ref, total_bytes, cudaMemcpyDeviceToHost), "D2H xq_ref") ||
                    !ck(cudaMemcpy(h_slice.data(), xq_slice, total_bytes, cudaMemcpyDeviceToHost), "D2H xq_slice")) {
                    ok = false;
                } else if (std::memcmp(h_ref.data(), h_slice.data(), total_bytes) != 0) {
                    size_t first_diff = 0;
                    while (first_diff < total_bytes && h_ref[first_diff] == h_slice[first_diff]) ++first_diff;
                    const char* region = first_diff < block_region_bytes ? "blocks" : "row_scales";
                    std::printf("FAIL Test 4 quantize_slice %s: byte mismatch at %zu (%s): ref=0x%02x slice=0x%02x\n",
                                tc.name, first_diff, region, (unsigned) h_ref[first_diff],
                                (unsigned) h_slice[first_diff]);
                    ok = false;
                } else {
                    std::printf("Test 4 quantize_slice %s (bytes=%zu, blocks=%zu, scales=%zu): 0-byte diff PASS\n",
                                tc.name, total_bytes, block_region_bytes, total_bytes - block_region_bytes);
                }
            }
        } else {
            ok = false;
        }
        for (void* p : {(void*) dx_src, (void*) dids_all, (void*) xq_ref, (void*) xq_slice}) {
            if (p) cudaFree(p);
        }
    }

    // Out-of-bounds & invalid-shape guardrails
    float* dx = nullptr;
    void* xq = nullptr;
    const size_t xq_bytes = x2::rows_bytes(16, 512);
    if (!ck(cudaMalloc(&dx, 16 * 512 * sizeof(float)), "cudaMalloc dx guard") ||
        !ck(cudaMalloc(&xq, xq_bytes), "cudaMalloc xq guard")) {
        if (dx) cudaFree(dx);
        if (xq) cudaFree(xq);
        return false;
    }

    // Zero pack_rows is a clean no-op
    try {
        nvfp4_x2_quantize_slice(dx, nullptr, xq, 512, 512, 0, 0, 16, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL Test 4 guardrail: pack_rows=0 threw: %s\n", e.what());
        ok = false;
    }

    auto expect_runtime_error = [&](auto&& fn, const char* label) {
        try {
            fn();
            std::printf("FAIL Test 4 guardrail: %s did not throw std::runtime_error\n", label);
            ok = false;
        } catch (const std::runtime_error&) {
        } catch (const std::exception& e) {
            std::printf("FAIL Test 4 guardrail: %s threw unexpected exception: %s\n", label, e.what());
            ok = false;
        }
    };

    expect_runtime_error([&] { nvfp4_x2_quantize_slice(dx, nullptr, xq, 512, 512, 4, -1, 16, nullptr); },
                         "negative row_offset");
    expect_runtime_error([&] { nvfp4_x2_quantize_slice(dx, nullptr, xq, 512, 512, 7, 10, 16, nullptr); },
                         "row_offset + pack_rows > total_rows");
    expect_runtime_error(
        [&] { nvfp4_x2_quantize_slice(dx, nullptr, xq, 512, 512, 4, INT64_MAX - 1, INT64_MAX, nullptr); },
        "row_offset + pack_rows overflow");
    expect_runtime_error([&] { nvfp4_x2_quantize_slice(dx, nullptr, xq, 512, 512, 1, 0, 0, nullptr); },
                         "total_rows <= 0");
    expect_runtime_error([&] { nvfp4_x2_quantize_slice(dx, nullptr, xq, 64, 64, 4, 0, 16, nullptr); },
                         "cols=64 not multiple of 128");
    expect_runtime_error([&] { nvfp4_x2_quantize_slice(dx, nullptr, xq, 192, 192, 4, 0, 16, nullptr); },
                         "cols=192 not multiple of 128");
    expect_runtime_error([&] { nvfp4_x2_quantize_slice(dx, nullptr, xq, 0, 512, 4, 0, 16, nullptr); }, "cols=0");

    if (Mmq::supports_quantize_slice(kTypeF16, 512) || Mmq::supports_quantize_slice(kTypeNvfp4, 64)) {
        std::printf("FAIL Test 4 guardrail: Mmq::supports_quantize_slice accepted unsupported type/cols\n");
        ok = false;
    }
    try {
        Mmq::quantize_slice(dx, nullptr, xq, kTypeF16, 512, 512, 4, 0, 16, nullptr);
        std::printf("FAIL Test 4 guardrail: Mmq::quantize_slice F16 did not throw std::logic_error\n");
        ok = false;
    } catch (const std::logic_error&) {
    } catch (const std::exception& e) {
        std::printf("FAIL Test 4 guardrail: Mmq::quantize_slice F16 threw unexpected exception: %s\n", e.what());
        ok = false;
    }

    // int8_rows (Q8_0, Q4_K, IQ3_S) 0-byte bit-exact parity vs Mmq::quantize + guardrails
    {
        struct I8SliceCase {
            const char* name;
            int ggml_type;
            int64_t cols;
            int64_t ld;
            int64_t x_offset;
            std::vector<int64_t> packs;
            bool use_ids;
            bool via_mmq;
        };
        const std::vector<I8SliceCase> i8_cases = {
            {"i8_q8_0_33_noids_aligned", kTypeQ8_0, 512, 512, 0, {1, 7, 16, 9}, false, true},
            {"i8_q8_0_33_ids_unaligned_ld", kTypeQ8_0, 256, 259, 1, {1, 7, 16, 9}, true, true},
            {"i8_q8_0_37_k96_unaligned_x", kTypeQ8_0, 96, 96, 1, {5, 13, 19}, false, true},
            {"i8_q4_k_1793_noids_aligned", kTypeQ4_K, 2048, 2048, 0, {512, 257, 1024}, false, true},
            {"i8_q4_k_33_ids_aligned_ld", kTypeQ4_K, 512, 516, 0, {1, 7, 16, 9}, true, true},
            {"i8_iq3_s_1793_ids_aligned", kTypeIQ3_S, 2048, 2048, 0, {512, 257, 1024}, true, true},
            {"i8_iq3_s_33_noids_unaligned_direct", kTypeIQ3_S, 512, 515, 1, {1, 7, 16, 9}, false, false},
        };

        for (const I8SliceCase& tc : i8_cases) {
            if (!Mmq::int8(tc.ggml_type, tc.cols)) {
                continue;
            }
            if (!Mmq::supports_quantize_slice(tc.ggml_type, tc.cols)) {
                std::printf("FAIL Test 4 %s: Mmq::supports_quantize_slice returned false for int8_rows type=%d cols=%lld\n",
                            tc.name, tc.ggml_type, (long long) tc.cols);
                ok = false;
                continue;
            }
            int64_t total_rows = 0;
            for (int64_t m : tc.packs) total_rows += m;
            const int64_t src_rows = tc.use_ids ? (total_rows + 19) : total_rows;
            std::vector<float> x_src(static_cast<size_t>(tc.x_offset + src_rows * tc.ld), 0.f);
            for (int64_t r = 0; r < src_rows; ++r) {
                if (r == 0 || r == src_rows - 1) continue;  // exercise exact zero rows (amax == 0)
                const float row_s = 0.05f + 4.0f * std::fabs(normal(rng));
                for (int64_t c = 0; c < tc.cols; ++c) {
                    x_src[static_cast<size_t>(tc.x_offset + r * tc.ld + c)] = normal(rng) * row_s;
                }
            }
            std::vector<int32_t> ids_all;
            if (tc.use_ids) {
                ids_all.resize(static_cast<size_t>(total_rows));
                for (int64_t r = 0; r < total_rows; ++r) {
                    ids_all[static_cast<size_t>(r)] = static_cast<int32_t>((r * 37 + 11) % src_rows);
                }
            }

            const size_t q_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(tc.cols);
            const size_t d_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(tc.cols / 32) * sizeof(float);
            const size_t used_bytes = q_bytes + 2u * d_bytes;
            const size_t alloc_bytes = Mmq::q8_bytes(total_rows, tc.cols);
            float* dx_raw = upload(x_src);
            const float* dx_src = dx_raw ? (dx_raw + tc.x_offset) : nullptr;
            int32_t* dids_all = tc.use_ids ? upload(ids_all) : nullptr;
            uint8_t* xq_ref = nullptr;
            uint8_t* xq_slice = nullptr;
            bool alloc_ok = dx_src && (!tc.use_ids || dids_all) && alloc_bytes >= used_bytes &&
                            ck(cudaMalloc(&xq_ref, alloc_bytes), "cudaMalloc i8 xq_ref") &&
                            ck(cudaMalloc(&xq_slice, alloc_bytes), "cudaMalloc i8 xq_slice");
            if (alloc_ok) {
                alloc_ok = ck(cudaMemset(xq_ref, 0x5A, alloc_bytes), "memset i8 xq_ref") &&
                           ck(cudaMemset(xq_slice, 0xA5, alloc_bytes), "memset i8 xq_slice");
            }
            if (alloc_ok) {
                Mmq::quantize(dx_src, dids_all, xq_ref, tc.ggml_type, tc.cols, tc.ld, total_rows, nullptr);
                int64_t row_off = 0;
                for (int64_t pack_m : tc.packs) {
                    const float* pack_x = tc.use_ids ? dx_src : (dx_src + row_off * tc.ld);
                    const int32_t* pack_ids = tc.use_ids ? (dids_all + row_off) : nullptr;
                    if (tc.via_mmq) {
                        Mmq::quantize_slice(pack_x, pack_ids, xq_slice, tc.ggml_type, tc.cols, tc.ld, pack_m, row_off,
                                            total_rows, nullptr);
                    } else {
                        i8_quantize_slice(pack_x, pack_ids, xq_slice, tc.cols, tc.ld, pack_m, row_off, total_rows,
                                          nullptr);
                    }
                    row_off += pack_m;
                }
                if (!ck(cudaDeviceSynchronize(), "i8 quantize_slice sync")) {
                    ok = false;
                } else {
                    std::vector<uint8_t> h_ref(alloc_bytes), h_slice(alloc_bytes);
                    if (!ck(cudaMemcpy(h_ref.data(), xq_ref, alloc_bytes, cudaMemcpyDeviceToHost), "D2H i8 xq_ref") ||
                        !ck(cudaMemcpy(h_slice.data(), xq_slice, alloc_bytes, cudaMemcpyDeviceToHost),
                            "D2H i8 xq_slice")) {
                        ok = false;
                    } else if (std::memcmp(h_ref.data(), h_slice.data(), used_bytes) != 0) {
                        size_t first_diff = 0;
                        while (first_diff < used_bytes && h_ref[first_diff] == h_slice[first_diff]) ++first_diff;
                        const char* region =
                            first_diff < q_bytes ? "q" : (first_diff < q_bytes + d_bytes ? "d" : "ds");
                        std::printf("FAIL Test 4 %s: byte mismatch at %zu (%s): ref=0x%02x slice=0x%02x\n", tc.name,
                                    first_diff, region, (unsigned) h_ref[first_diff], (unsigned) h_slice[first_diff]);
                        ok = false;
                    } else {
                        bool canary_ok = true;
                        for (size_t b = used_bytes; b < alloc_bytes; ++b) {
                            if (h_ref[b] != 0x5Au || h_slice[b] != 0xA5u) {
                                std::printf("FAIL Test 4 %s: trailing canary corrupted at %zu (ref=0x%02x slice=0x%02x)\n",
                                            tc.name, b, (unsigned) h_ref[b], (unsigned) h_slice[b]);
                                canary_ok = false;
                                break;
                            }
                        }
                        if (!canary_ok) {
                            ok = false;
                        } else {
                            std::printf("Test 4 %s (q=%zu, d=%zu, ds=%zu): 0-byte diff PASS\n", tc.name, q_bytes,
                                        d_bytes, d_bytes);
                        }
                    }
                }
            } else {
                ok = false;
            }
            for (void* p : {(void*) dx_raw, (void*) dids_all, (void*) xq_ref, (void*) xq_slice}) {
                if (p) cudaFree(p);
            }
        }

        // i8_quantize_slice zero pack_rows no-op and negative bounds / shape / pointer guardrails
        try {
            i8_quantize_slice(dx, nullptr, xq, 512, 512, 0, 0, 16, nullptr);
        } catch (const std::exception& e) {
            std::printf("FAIL Test 4 i8 guardrail: pack_rows=0 threw: %s\n", e.what());
            ok = false;
        }
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, 512, 512, -1, 0, 16, nullptr); },
                             "i8 pack_rows < 0");
        expect_runtime_error(
            [&] { i8_quantize_slice(dx, nullptr, xq, 512, 512, static_cast<int64_t>(32768) * 65535 + 1, 0, static_cast<int64_t>(32768) * 65535 + 1, nullptr); },
            "i8 pack_rows > CUDA gridDim.y limit");
        expect_runtime_error(
            [&] { i8_quantize_slice(dx, nullptr, xq, 2048, 2048, 1, 0, INT64_MAX, nullptr); },
            "i8 total_rows * 1.25 * cols overflow");
        expect_runtime_error(
            [&] { Mmq::quantize_slice(dx, nullptr, xq, kTypeF16, 512, 512, -1, 0, 16, nullptr); },
            "Mmq::quantize_slice F16 pack_rows < 0");
        expect_runtime_error(
            [&] { Mmq::quantize_slice(dx, nullptr, xq, kTypeNvfp4, 512, 512, -1, 0, 16, nullptr); },
            "Mmq::quantize_slice NVFP4 pack_rows < 0");
        if (Mmq::int8(kTypeQ8_0, 512)) {
            expect_runtime_error(
                [&] { Mmq::quantize_slice(dx, nullptr, xq, kTypeQ8_0, 512, 512, -1, 0, 16, nullptr); },
                "Mmq::quantize_slice Q8_0 pack_rows < 0");
        }
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, 512, 512, 4, -1, 16, nullptr); },
                             "i8 negative row_offset");
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, 512, 512, 7, 10, 16, nullptr); },
                             "i8 row_offset + pack_rows > total_rows");
        expect_runtime_error(
            [&] { i8_quantize_slice(dx, nullptr, xq, 512, 512, 4, INT64_MAX - 1, INT64_MAX, nullptr); },
            "i8 row_offset + pack_rows overflow");
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, 512, 512, 1, 0, 0, nullptr); },
                             "i8 total_rows == 0");
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, 512, 512, 1, 0, -4, nullptr); },
                             "i8 total_rows < 0");
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, 48, 48, 4, 0, 16, nullptr); },
                             "i8 cols=48 not multiple of 32");
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, 0, 512, 4, 0, 16, nullptr); }, "i8 cols=0");
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, -32, 512, 4, 0, 16, nullptr); }, "i8 cols<0");
        expect_runtime_error(
            [&] { i8_quantize_slice(dx, nullptr, xq, static_cast<int64_t>(INT_MAX) + 1, static_cast<int64_t>(INT_MAX) + 1, 4, 0, 16, nullptr); },
            "i8 cols > INT_MAX");
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, xq, 512, 511, 4, 0, 16, nullptr); }, "i8 ld < cols");
        expect_runtime_error([&] { i8_quantize_slice(nullptr, nullptr, xq, 512, 512, 4, 0, 16, nullptr); },
                             "i8 x == nullptr");
        expect_runtime_error([&] { i8_quantize_slice(dx, nullptr, nullptr, 512, 512, 4, 0, 16, nullptr); },
                             "i8 xq == nullptr");
        expect_runtime_error(
            [&] { i8_quantize_slice(dx, nullptr, static_cast<char*>(xq) + 1, 512, 512, 4, 0, 16, nullptr); },
            "i8 xq unaligned");
    }

    cudaFree(dx);
    cudaFree(xq);
    std::printf("Test 4 quantize_slice guardrails: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Test 5: GPU MoE routing grouper (nvfp4_x2_group_route) + single-launch flattened-tile kernels
// (nvfp4_x2_mul_at_flat: 0-ULP vs nvfp4_x2_mul_at; nvfp4_x2_mul_at_scatter_flat: max_abs < 1e-3 &
// cos > 0.999999 vs FP64 reference and nvfp4_x2_mul_at_scatter) across skewed routing (cnt=0, 1..63, 64, 65..240)
// and per-expert d_s_down scaling.
bool test_group_route_and_flat_parity(int64_t w_rows, int64_t w_cols, bool with_s_down, std::mt19937& rng) {
    constexpr int kExperts = 32;
    constexpr int kTokens = 320;
    constexpr int kUsed = 4;
    constexpr int kRR = kTokens * kUsed;

    // Skewed histogram summing to kRR = 1280 with empty (0), 1-row, small (1..63), boundary (64, 65, 128, 129),
    // and heavy multi-tile (237) experts.
    const int target_cnt[kExperts] = {
        0,   1,   2,   5,   0,   63,  64,  65,
        128, 129, 0,   17,  33,  0,   237, 191,
        0,   4,   11,  64,  66,  0,   29,  41,
        13,  0,   72,  8,   1,   0,   36,  0,
    };
    int sum_cnt = 0;
    for (int e = 0; e < kExperts; ++e) sum_cnt += target_cnt[e];
    if (sum_cnt != kRR) {
        std::printf("FAIL Test 5 setup: sum_cnt=%d != %d\n", sum_cnt, kRR);
        return false;
    }

    // Build flat routing list matching target_cnt, shuffled across tokens [0..kTokens - 16) so last 16 tokens remain
    // valid routed tokens with varied weights, and verify exact grouping invariants.
    std::vector<int32_t> ids_h;
    ids_h.reserve(kRR);
    for (int e = 0; e < kExperts; ++e) {
        for (int k = 0; k < target_cnt[e]; ++k) ids_h.push_back(e);
    }
    std::shuffle(ids_h.begin(), ids_h.end(), rng);

    std::uniform_real_distribution<float> w_dist(-1.1f, 1.25f);
    std::uniform_real_distribution<float> sd_dist(0.5f, 1.75f);
    std::vector<float> wts_h(kRR);
    for (int i = 0; i < kRR; ++i) wts_h[static_cast<size_t>(i)] = (i % 19 == 0) ? 0.0f : w_dist(rng);
    std::vector<float> s_down_h(kExperts, 1.0f);
    if (with_s_down) {
        for (int e = 0; e < kExperts; ++e) s_down_h[static_cast<size_t>(e)] = sd_dist(rng);
    }

    const int max_tiles = std::min(kRR, kExperts + (kRR + x2::kN - 1) / x2::kN);
    int expected_tiles = 0;
    std::vector<uint32_t> expected_tile_vec;
    int64_t max_rows = 0;
    for (int e = 0; e < kExperts; ++e) {
        const int cnt = target_cnt[e];
        max_rows = std::max<int64_t>(max_rows, cnt);
        const int nt = (cnt + x2::kN - 1) / x2::kN;
        expected_tiles += nt;
        for (int ty = 0; ty < nt; ++ty) {
            expected_tile_vec.push_back((static_cast<uint32_t>(e) << 16) | static_cast<uint32_t>(ty));
        }
    }

    const size_t w_row = static_cast<size_t>(w_cols / x2::kBlock) * x2::kBlockBytes;
    const size_t mat_bytes = static_cast<size_t>(w_rows) * w_row;
    const size_t stride = (mat_bytes + 15u) / 16u * 16u;

    std::vector<int> perm(kExperts);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> at_h(kExperts, 0);
    size_t cursor = 0;
    for (int slot = 0; slot < kExperts; ++slot) {
        const int e = perm[static_cast<size_t>(slot)];
        at_h[static_cast<size_t>(e)] = static_cast<int64_t>(cursor);
        cursor += stride + static_cast<size_t>((slot % 3) * 128);
    }
    std::vector<uint8_t> w_scat(cursor, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> one(mat_bytes, 0);
        fill_nvfp4_weights(one, rng);
        std::memcpy(&w_scat[static_cast<size_t>(at_h[static_cast<size_t>(e)])], one.data(), mat_bytes);
    }

    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> x_tok(static_cast<size_t>(kTokens * w_cols));
    for (int t = 0; t < kTokens; ++t) {
        const float s = 0.25f + std::fabs(normal(rng));
        for (int64_t c = 0; c < w_cols; ++c) x_tok[static_cast<size_t>(t * w_cols + c)] = normal(rng) * s;
    }
    std::vector<float> x_rr(static_cast<size_t>(kRR * w_cols));
    for (int r = 0; r < kRR; ++r) {
        const float s = 0.25f + std::fabs(normal(rng));
        for (int64_t c = 0; c < w_cols; ++c) x_rr[static_cast<size_t>(r * w_cols + c)] = normal(rng) * s;
    }
    std::vector<float> init_fo(static_cast<size_t>(kTokens * w_rows));
    for (float& v : init_fo) v = normal(rng) * 0.5f;
    std::vector<int32_t> iota_h(kRR);
    std::iota(iota_h.begin(), iota_h.end(), 0);

    uint8_t* dw_s = upload(w_scat);
    int64_t* dat = upload(at_h);
    int32_t* d_ids = upload(ids_h);
    float* d_wts = upload(wts_h);
    float* d_s_down = with_s_down ? upload(s_down_h) : nullptr;
    float* dx_tok = upload(x_tok);
    float* dx_rr = upload(x_rr);
    int32_t* d_iota = upload(iota_h);
    int32_t* d_bounds = nullptr;
    int32_t* d_offsets = nullptr;
    int32_t* d_tok = nullptr;
    float* d_row_w = nullptr;
    int32_t* d_ex = nullptr;
    uint32_t* d_tiles = nullptr;
    int32_t* d_ntiles = nullptr;
    void* xq_tok = nullptr;
    void* xq_rr = nullptr;
    float* dy_ref = nullptr;
    float* dy_flat = nullptr;
    float* dfo_ref = nullptr;
    float* dfo_flat = nullptr;

    bool ok = dw_s && dat && d_ids && d_wts && (!with_s_down || d_s_down) && dx_tok && dx_rr && d_iota &&
              ck(cudaMalloc(&d_bounds, (kExperts + 1) * sizeof(int32_t)), "malloc d_bounds") &&
              ck(cudaMalloc(&d_offsets, kExperts * sizeof(int32_t)), "malloc d_offsets") &&
              ck(cudaMalloc(&d_tok, kRR * sizeof(int32_t)), "malloc d_tok") &&
              ck(cudaMalloc(&d_row_w, kRR * sizeof(float)), "malloc d_row_w") &&
              ck(cudaMalloc(&d_ex, kRR * sizeof(int32_t)), "malloc d_ex") &&
              ck(cudaMalloc(&d_tiles, static_cast<size_t>(max_tiles) * sizeof(uint32_t)), "malloc d_tiles") &&
              ck(cudaMalloc(&d_ntiles, sizeof(int32_t)), "malloc d_ntiles") &&
              ck(cudaMalloc(&xq_tok, x2::rows_bytes(kTokens, w_cols)), "malloc xq_tok") &&
              ck(cudaMalloc(&xq_rr, x2::rows_bytes(kRR, w_cols)), "malloc xq_rr") &&
              ck(cudaMalloc(&dy_ref, static_cast<size_t>(kRR * w_rows) * sizeof(float)), "malloc dy_ref") &&
              ck(cudaMalloc(&dy_flat, static_cast<size_t>(kRR * w_rows) * sizeof(float)), "malloc dy_flat") &&
              ck(cudaMalloc(&dfo_ref, init_fo.size() * sizeof(float)), "malloc dfo_ref") &&
              ck(cudaMalloc(&dfo_flat, init_fo.size() * sizeof(float)), "malloc dfo_flat");

    if (ok) {
        nvfp4_x2_quantize(dx_tok, nullptr, xq_tok, w_cols, w_cols, kTokens, nullptr);
        nvfp4_x2_quantize(dx_rr, nullptr, xq_rr, w_cols, w_cols, kRR, nullptr);
        const bool grp_ok = Mmq::nvfp4_group_route(d_ids, d_wts, d_s_down, kExperts, kUsed, kTokens, d_bounds,
                                                   d_offsets, d_tok, d_row_w, d_ex, d_tiles, d_ntiles, max_tiles,
                                                   nullptr);
        if (!grp_ok) {
            std::printf("FAIL Test 5: Mmq::nvfp4_group_route returned false\n");
            ok = false;
        }
        ok = ck(cudaDeviceSynchronize(), "group_route sync") && ok;
    }

    // (a) Verify exact grouper outputs (bounds, offsets, num_tiles, tiles, and per-expert (tok, row_w, ex) multiset)
    std::vector<int32_t> bounds_h(kExperts + 1), offsets_h(kExperts), tok_h(kRR), ex_h(kRR);
    std::vector<float> row_w_h(kRR);
    std::vector<uint32_t> tiles_h(static_cast<size_t>(max_tiles));
    int32_t ntiles_h = -1;
    if (ok) {
        ok = ck(cudaMemcpy(bounds_h.data(), d_bounds, bounds_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                "D2H bounds") &&
             ck(cudaMemcpy(offsets_h.data(), d_offsets, offsets_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                "D2H offsets") &&
             ck(cudaMemcpy(tok_h.data(), d_tok, tok_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H tok") &&
             ck(cudaMemcpy(row_w_h.data(), d_row_w, row_w_h.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "D2H row_w") &&
             ck(cudaMemcpy(ex_h.data(), d_ex, ex_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ex") &&
             ck(cudaMemcpy(tiles_h.data(), d_tiles, tiles_h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                "D2H tiles") &&
             ck(cudaMemcpy(&ntiles_h, d_ntiles, sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ntiles");
    }
    if (ok) {
        if (bounds_h[0] != 0 || bounds_h[kExperts] != kRR || ntiles_h != expected_tiles) {
            std::printf("FAIL Test 5 grouper header: b0=%d bN=%d ntiles=%d (exp=%d)\n", bounds_h[0], bounds_h[kExperts],
                        ntiles_h, expected_tiles);
            ok = false;
        }
        for (int e = 0; e < kExperts && ok; ++e) {
            const int got_cnt = bounds_h[static_cast<size_t>(e + 1)] - bounds_h[static_cast<size_t>(e)];
            if (got_cnt != target_cnt[e] || offsets_h[static_cast<size_t>(e)] != bounds_h[static_cast<size_t>(e + 1)]) {
                std::printf("FAIL Test 5 grouper expert %d: cnt=%d (exp=%d) off=%d (exp=%d)\n", e, got_cnt,
                            target_cnt[e], offsets_h[static_cast<size_t>(e)], bounds_h[static_cast<size_t>(e + 1)]);
                ok = false;
            }
        }
        for (int t = 0; t < expected_tiles && ok; ++t) {
            if (tiles_h[static_cast<size_t>(t)] != expected_tile_vec[static_cast<size_t>(t)]) {
                std::printf("FAIL Test 5 tile[%d]=0x%08x (exp=0x%08x)\n", t, tiles_h[static_cast<size_t>(t)],
                            expected_tile_vec[static_cast<size_t>(t)]);
                ok = false;
            }
        }
        // Check exact multiset of (tok, row_w_bits) per expert and ex_h[r] == e.
        std::vector<std::vector<std::pair<int32_t, uint32_t>>> exp_rows(kExperts), got_rows(kExperts);
        for (int i = 0; i < kRR; ++i) {
            const int e = ids_h[static_cast<size_t>(i)];
            const float wi = wts_h[static_cast<size_t>(i)] * (with_s_down ? s_down_h[static_cast<size_t>(e)] : 1.0f);
            uint32_t bits = 0;
            std::memcpy(&bits, &wi, sizeof(bits));
            exp_rows[static_cast<size_t>(e)].push_back({i / kUsed, bits});
        }
        for (int e = 0; e < kExperts && ok; ++e) {
            for (int r = bounds_h[static_cast<size_t>(e)]; r < bounds_h[static_cast<size_t>(e + 1)]; ++r) {
                if (ex_h[static_cast<size_t>(r)] != e) {
                    std::printf("FAIL Test 5 ex[%d]=%d != %d\n", r, ex_h[static_cast<size_t>(r)], e);
                    ok = false;
                    break;
                }
                uint32_t bits = 0;
                std::memcpy(&bits, &row_w_h[static_cast<size_t>(r)], sizeof(bits));
                got_rows[static_cast<size_t>(e)].push_back({tok_h[static_cast<size_t>(r)], bits});
            }
            std::sort(exp_rows[static_cast<size_t>(e)].begin(), exp_rows[static_cast<size_t>(e)].end());
            std::sort(got_rows[static_cast<size_t>(e)].begin(), got_rows[static_cast<size_t>(e)].end());
            if (exp_rows[static_cast<size_t>(e)] != got_rows[static_cast<size_t>(e)]) {
                std::printf("FAIL Test 5 multiset mismatch on expert %d\n", e);
                ok = false;
            }
        }
    }

    // (b) 0-ULP bit-exact parity of nvfp4_x2_mul_at_flat / Mmq::mul_at_flat vs nvfp4_x2_mul_at
    Mmq mmq;
    const bool use_mmq = Mmq::nvfp4(kTypeNvfp4, w_cols);
    if (ok) {
        std::vector<float> y_ref(static_cast<size_t>(kRR * w_rows)), y_flat(static_cast<size_t>(kRR * w_rows));
        for (int fast : {0, 1}) {
            for (int stages2 : {0, 1}) {
                nvfp4_x2_set_fast_override(fast);
                nvfp4_x2_set_stages2_override(stages2);
                for (bool use_from : {true, false}) {
                    const void* xq_use = use_from ? xq_tok : xq_rr;
                    const int64_t xq_rows = use_from ? kTokens : kRR;
                    const int32_t* from_use = use_from ? d_tok : nullptr;
                    const int32_t* ids_use = use_from ? d_iota : nullptr;
                    cudaMemset(dy_ref, 0, y_ref.size() * sizeof(float));
                    cudaMemset(dy_flat, 0, y_flat.size() * sizeof(float));
                    nvfp4_x2_mul_at(dw_s, dat, w_rows, w_cols, kExperts, xq_use, d_bounds, ids_use, xq_rows, max_rows,
                                    dy_ref, w_rows, nullptr, from_use);
                    if (use_mmq) {
                        if (!mmq.mul_at_flat(dw_s, dat, kTypeNvfp4, w_rows, w_cols, xq_use, d_bounds, d_tiles,
                                             d_ntiles, max_tiles, ids_use, xq_rows, dy_flat, w_rows, nullptr,
                                             from_use)) {
                            std::printf("FAIL Test 5: Mmq::mul_at_flat returned false\n");
                            ok = false;
                        }
                    } else {
                        nvfp4_x2_mul_at_flat(dw_s, dat, w_rows, w_cols, xq_use, d_bounds, d_tiles, d_ntiles, max_tiles,
                                             ids_use, xq_rows, dy_flat, w_rows, nullptr, from_use);
                    }
                    cudaDeviceSynchronize();
                    cudaMemcpy(y_ref.data(), dy_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(y_flat.data(), dy_flat, y_flat.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    const bool eq = std::memcmp(y_ref.data(), y_flat.data(), y_ref.size() * sizeof(float)) == 0;
                    double sum_abs = 0.0;
                    bool finite = true;
                    for (float v : y_flat) {
                        if (!std::isfinite(v)) finite = false;
                        sum_abs += std::fabs(v);
                    }
                    if (!eq || !finite || !(sum_abs > 1.0)) {
                        std::printf(
                            "FAIL Test 5 mul_at_flat [%lld x %lld] fast=%d s2=%d from=%d: eq=%d finite=%d sum=%.3f\n",
                            (long long) w_rows, (long long) w_cols, fast, stages2, (int) use_from, (int) eq,
                            (int) finite, sum_abs);
                        ok = false;
                    }
                }
            }
        }
    }

    // (c) Parity of nvfp4_x2_mul_at_scatter_flat / Mmq::mul_at_scatter_flat vs FP64 reference and nvfp4_x2_mul_at_scatter
    if (ok) {
        nvfp4_x2_set_fast_override(0);
        nvfp4_x2_set_stages2_override(1);
        cudaMemset(dy_ref, 0, static_cast<size_t>(kRR * w_rows) * sizeof(float));
        nvfp4_x2_mul_at(dw_s, dat, w_rows, w_cols, kExperts, xq_rr, d_bounds, nullptr, kRR, max_rows, dy_ref, w_rows,
                        nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> y_down(static_cast<size_t>(kRR * w_rows));
        cudaMemcpy(y_down.data(), dy_ref, y_down.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<double> fo_cpu(init_fo.size());
        for (size_t i = 0; i < init_fo.size(); ++i) fo_cpu[i] = static_cast<double>(init_fo[i]);
        for (int r = 0; r < kRR; ++r) {
            const int tok = tok_h[static_cast<size_t>(r)];
            const double rw = static_cast<double>(row_w_h[static_cast<size_t>(r)]);
            for (int64_t c = 0; c < w_rows; ++c) {
                fo_cpu[static_cast<size_t>(tok * w_rows + c)] +=
                    static_cast<double>(y_down[static_cast<size_t>(r * w_rows + c)]) * rw;
            }
        }

        auto check_fo = [&](const char* label, const std::vector<float>& got, const std::vector<double>& ref) -> bool {
            double max_abs = 0.0, max_ref = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0, err2 = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) finite = false;
                const double a = static_cast<double>(got[i]);
                const double b = ref[i];
                max_abs = std::max(max_abs, std::fabs(a - b));
                max_ref = std::max(max_ref, std::fabs(b));
                err2 += (a - b) * (a - b);
                dot += a * b;
                n1 += a * a;
                n2 += b * b;
            }
            const double cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / std::sqrt(n1 * n2)) : 0.0;
            const double rel_l2 = (n2 > 0.0) ? std::sqrt(err2 / n2) : std::sqrt(err2);
            const double max_rel = max_abs / std::max(1.0, max_ref);
            const bool pass = finite && n2 > 1.0 && max_rel < 1e-5 && cos_sim > 0.999999 && rel_l2 < 1e-5;
            if (!pass) {
                std::printf(
                    "FAIL Test 5 %s [%lld x %lld] (s_down=%d): max_abs=%.3e max_rel=%.3e cos=%.9f rel_l2=%.3e finite=%d\n",
                    label, (long long) w_rows, (long long) w_cols, (int) with_s_down, max_abs, max_rel, cos_sim,
                    rel_l2, (int) finite);
            }
            return pass;
        };

        std::vector<float> fo_flat_h(init_fo.size()), fo_base_h(init_fo.size());
        for (int fast : {0, 1}) {
            nvfp4_x2_set_fast_override(fast);
            cudaMemcpy(dfo_ref, init_fo.data(), init_fo.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dfo_flat, init_fo.data(), init_fo.size() * sizeof(float), cudaMemcpyHostToDevice);
            nvfp4_x2_mul_at_scatter(dw_s, dat, w_rows, w_cols, kExperts, xq_rr, d_bounds, d_tok, d_row_w, kRR, max_rows,
                                    dfo_ref, w_rows, nullptr, nullptr);
            if (use_mmq) {
                if (!mmq.mul_at_scatter_flat(dw_s, dat, kTypeNvfp4, w_rows, w_cols, xq_rr, d_bounds, d_tiles, d_ntiles,
                                             max_tiles, d_tok, d_row_w, kRR, dfo_flat, w_rows, nullptr, nullptr)) {
                    std::printf("FAIL Test 5: Mmq::mul_at_scatter_flat returned false\n");
                    ok = false;
                }
            } else {
                nvfp4_x2_mul_at_scatter_flat(dw_s, dat, w_rows, w_cols, xq_rr, d_bounds, d_tiles, d_ntiles, max_tiles,
                                             d_tok, d_row_w, kRR, dfo_flat, w_rows, nullptr, nullptr);
            }
            cudaDeviceSynchronize();
            cudaMemcpy(fo_base_h.data(), dfo_ref, fo_base_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(fo_flat_h.data(), dfo_flat, fo_flat_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
            ok = check_fo(fast ? "scatter_flat_vs_fp64_fast1" : "scatter_flat_vs_fp64_fast0", fo_flat_h, fo_cpu) && ok;
            std::vector<double> base_d(fo_base_h.begin(), fo_base_h.end());
            ok = check_fo(fast ? "scatter_flat_vs_base_fast1" : "scatter_flat_vs_base_fast0", fo_flat_h, base_d) && ok;
        }
    }

    std::printf("Test 5 group_route + flat parity [%lld x %lld] (s_down=%d): %s\n", (long long) w_rows,
                (long long) w_cols, (int) with_s_down, ok ? "PASS" : "FAIL");

    nvfp4_x2_set_fast_override(-1);
    nvfp4_x2_set_stages2_override(-1);
    for (void* p : {(void*) dw_s, (void*) dat, (void*) d_ids, (void*) d_wts, (void*) d_s_down, (void*) dx_tok,
                    (void*) dx_rr, (void*) d_iota, (void*) d_bounds, (void*) d_offsets, (void*) d_tok, (void*) d_row_w,
                    (void*) d_ex, (void*) d_tiles, (void*) d_ntiles, xq_tok, xq_rr, (void*) dy_ref, (void*) dy_flat,
                    (void*) dfo_ref, (void*) dfo_flat}) {
        if (p) cudaFree(p);
    }
    return ok;
}

// Test 6: Boundary & guardrail checks for 512-expert grouper scan and Mmq flat-tile APIs.
bool test_group_route_512_and_guardrails(std::mt19937& rng) {
    constexpr int kExperts = 512;
    constexpr int kTokens = 256;
    constexpr int kUsed = 4;
    constexpr int kRR = kTokens * kUsed;
    std::vector<int32_t> ids_h(kRR);
    std::vector<int> expected_hist(kExperts, 0);
    // Hit experts 0, 1, 255, 256, 510, 511 explicitly plus skewed multi-tile expert 511 (130 rows).
    int idx = 0;
    for (int k = 0; k < 130; ++k) ids_h[static_cast<size_t>(idx++)] = 511;
    ids_h[static_cast<size_t>(idx++)] = 510;
    ids_h[static_cast<size_t>(idx++)] = 0;
    ids_h[static_cast<size_t>(idx++)] = 255;
    ids_h[static_cast<size_t>(idx++)] = 256;
    while (idx < kRR) {
        ids_h[static_cast<size_t>(idx++)] = static_cast<int32_t>((rng() % 256) * 2);  // even experts, odd mostly empty
    }
    for (int32_t e : ids_h) ++expected_hist[static_cast<size_t>(e)];
    std::vector<float> wts_h(kRR, 0.25f);
    const int max_tiles = std::min(kRR, kExperts + (kRR + x2::kN - 1) / x2::kN);

    int32_t* d_ids = upload(ids_h);
    float* d_wts = upload(wts_h);
    int32_t* d_bounds = nullptr;
    int32_t* d_offsets = nullptr;
    int32_t* d_tok = nullptr;
    float* d_row_w = nullptr;
    uint32_t* d_tiles = nullptr;
    int32_t* d_ntiles = nullptr;
    bool ok = d_ids && d_wts &&
              ck(cudaMalloc(&d_bounds, (kExperts + 1) * sizeof(int32_t)), "512 malloc d_bounds") &&
              ck(cudaMalloc(&d_offsets, kExperts * sizeof(int32_t)), "512 malloc d_offsets") &&
              ck(cudaMalloc(&d_tok, kRR * sizeof(int32_t)), "512 malloc d_tok") &&
              ck(cudaMalloc(&d_row_w, kRR * sizeof(float)), "512 malloc d_row_w") &&
              ck(cudaMalloc(&d_tiles, static_cast<size_t>(max_tiles) * sizeof(uint32_t)), "512 malloc d_tiles") &&
              ck(cudaMalloc(&d_ntiles, sizeof(int32_t)), "512 malloc d_ntiles");
    if (ok) {
        nvfp4_x2_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, kTokens, d_bounds, d_offsets, d_tok, d_row_w,
                             nullptr, d_tiles, d_ntiles, max_tiles, nullptr);
        ok = ck(cudaDeviceSynchronize(), "512 group_route sync");
        std::vector<int32_t> bounds_h(kExperts + 1);
        std::vector<uint32_t> tiles_h(static_cast<size_t>(max_tiles));
        int32_t ntiles_h = -1;
        ok = ok &&
             ck(cudaMemcpy(bounds_h.data(), d_bounds, bounds_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                "512 D2H bounds") &&
             ck(cudaMemcpy(tiles_h.data(), d_tiles, tiles_h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                "512 D2H tiles") &&
             ck(cudaMemcpy(&ntiles_h, d_ntiles, sizeof(int32_t), cudaMemcpyDeviceToHost), "512 D2H ntiles");
        int exp_tiles = 0;
        for (int e = 0; e < kExperts && ok; ++e) {
            const int got_cnt = bounds_h[static_cast<size_t>(e + 1)] - bounds_h[static_cast<size_t>(e)];
            if (got_cnt != expected_hist[static_cast<size_t>(e)]) {
                std::printf("FAIL Test 6 expert %d: cnt=%d exp=%d\n", e, got_cnt, expected_hist[static_cast<size_t>(e)]);
                ok = false;
            }
            exp_tiles += (got_cnt + x2::kN - 1) / x2::kN;
        }
        if (ok && (bounds_h[0] != 0 || bounds_h[kExperts] != kRR || ntiles_h != exp_tiles)) {
            std::printf("FAIL Test 6 totals: b0=%d b512=%d ntiles=%d exp=%d\n", bounds_h[0], bounds_h[kExperts],
                        ntiles_h, exp_tiles);
            ok = false;
        }
        // Verify last 3 tiles belong to expert 511 (130 rows -> ty = 0, 1, 2).
        if (ok && ntiles_h >= 3) {
            for (int ty = 0; ty < 3; ++ty) {
                const uint32_t want = (511u << 16) | static_cast<uint32_t>(ty);
                if (tiles_h[static_cast<size_t>(ntiles_h - 3 + ty)] != want) {
                    std::printf("FAIL Test 6 expert 511 tile %d: got 0x%08x want 0x%08x\n", ty,
                                tiles_h[static_cast<size_t>(ntiles_h - 3 + ty)], want);
                    ok = false;
                }
            }
        }
        // Guardrails on Mmq::nvfp4_group_route / mul_at_flat / mul_at_scatter_flat
        const void* const unaligned_w = reinterpret_cast<const uint8_t*>(d_ids) + 4;
        if (Mmq::nvfp4_group_route(d_ids, d_wts, nullptr, 0, kUsed, kTokens, d_bounds, d_offsets, d_tok, d_row_w,
                                   nullptr, d_tiles, d_ntiles, max_tiles, nullptr) ||
            Mmq::nvfp4_group_route(d_ids, d_wts, nullptr, 513, kUsed, kTokens, d_bounds, d_offsets, d_tok, d_row_w,
                                   nullptr, d_tiles, d_ntiles, max_tiles, nullptr) ||
            Mmq::nvfp4_group_route(nullptr, d_wts, nullptr, kExperts, kUsed, kTokens, d_bounds, d_offsets, d_tok,
                                   d_row_w, nullptr, d_tiles, d_ntiles, max_tiles, nullptr) ||
            Mmq::nvfp4_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, kTokens, d_bounds, d_offsets, d_tok,
                                   d_row_w, nullptr, d_tiles, d_ntiles, 65536, nullptr) ||
            Mmq::nvfp4_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, kTokens, d_bounds, d_offsets, d_tok,
                                   d_row_w, nullptr, d_tiles, d_ntiles, -1, nullptr) ||
            Mmq::nvfp4_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, INT_MAX / kUsed, d_bounds, d_offsets, d_tok,
                                   d_row_w, nullptr, d_tiles, d_ntiles, max_tiles, nullptr)) {
            std::printf("FAIL Test 6 guardrail: nvfp4_group_route accepted invalid args\n");
            ok = false;
        }
        auto expect_invalid_arg = [&](auto&& fn, const char* label) {
            try {
                fn();
                std::printf("FAIL Test 6 guardrail: %s did not throw std::invalid_argument\n", label);
                ok = false;
            } catch (const std::invalid_argument&) {
            } catch (const std::exception& e) {
                std::printf("FAIL Test 6 guardrail: %s threw unexpected exception: %s\n", label, e.what());
                ok = false;
            }
        };
        expect_invalid_arg(
            [&] {
                nvfp4_x2_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, kTokens, d_bounds, d_offsets, d_tok,
                                     d_row_w, nullptr, d_tiles, d_ntiles, 65536, nullptr);
            },
            "group_route max_tiles=65536");
        expect_invalid_arg(
            [&] {
                nvfp4_x2_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, kTokens, d_bounds, d_offsets, d_tok,
                                     d_row_w, nullptr, d_tiles, d_ntiles, -1, nullptr);
            },
            "group_route max_tiles=-1");
        expect_invalid_arg(
            [&] {
                nvfp4_x2_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, INT_MAX / kUsed, d_bounds, d_offsets,
                                     d_tok, d_row_w, nullptr, d_tiles, d_ntiles, max_tiles, nullptr);
            },
            "group_route rr > INT_MAX - 255");
        Mmq mmq;
        if (mmq.mul_at_flat(d_ids, reinterpret_cast<const int64_t*>(d_ids), kTypeQ8_0, 128, 512, d_ids, d_bounds,
                            d_tiles, d_ntiles, max_tiles, nullptr, kTokens, d_row_w, 128, nullptr, nullptr) ||
            mmq.mul_at_scatter_flat(d_ids, reinterpret_cast<const int64_t*>(d_ids), kTypeQ8_0, 128, 512, d_ids,
                                    d_bounds, d_tiles, d_ntiles, max_tiles, d_tok, d_row_w, kRR, d_row_w, 128, nullptr,
                                    nullptr) ||
            mmq.mul_at_flat(d_ids, reinterpret_cast<const int64_t*>(d_ids), kTypeNvfp4, 128, 512, d_ids, d_bounds,
                            d_tiles, d_ntiles, 70000, nullptr, kTokens, d_row_w, 128, nullptr, nullptr) ||
            mmq.mul_at_flat(d_ids, reinterpret_cast<const int64_t*>(d_ids), kTypeNvfp4, 128, 512, d_ids, d_bounds,
                            d_tiles, d_ntiles, -1, nullptr, kTokens, d_row_w, 128, nullptr, nullptr) ||
            mmq.mul_at_flat(unaligned_w, reinterpret_cast<const int64_t*>(d_ids), kTypeNvfp4, 128, 512, d_ids,
                            d_bounds, d_tiles, d_ntiles, max_tiles, nullptr, kTokens, d_row_w, 128, nullptr, nullptr) ||
            mmq.mul_at_flat(d_ids, reinterpret_cast<const int64_t*>(d_ids), kTypeNvfp4, 128, 512, d_ids, d_bounds,
                            d_tiles, d_ntiles, max_tiles, nullptr, kTokens, d_row_w, 64, nullptr, nullptr) ||
            mmq.mul_at_scatter_flat(d_ids, reinterpret_cast<const int64_t*>(d_ids), kTypeNvfp4, 128, 512, d_ids,
                                    d_bounds, d_tiles, d_ntiles, -1, d_tok, d_row_w, kRR, d_row_w, 128, nullptr,
                                    nullptr) ||
            mmq.mul_at_scatter_flat(unaligned_w, reinterpret_cast<const int64_t*>(d_ids), kTypeNvfp4, 128, 512, d_ids,
                                    d_bounds, d_tiles, d_ntiles, max_tiles, d_tok, d_row_w, kRR, d_row_w, 128, nullptr,
                                    nullptr) ||
            mmq.mul_at_scatter_flat(d_ids, reinterpret_cast<const int64_t*>(d_ids), kTypeNvfp4, 128, 512, d_ids,
                                    d_bounds, d_tiles, d_ntiles, max_tiles, d_tok, d_row_w, kRR, d_row_w, 64, nullptr,
                                    nullptr)) {
            std::printf("FAIL Test 6 guardrail: mul_at_flat / mul_at_scatter_flat accepted invalid args\n");
            ok = false;
        }
    }
    std::printf("Test 6 group_route 512-expert + guardrails: %s\n", ok ? "PASS" : "FAIL");
    for (void* p : {(void*) d_ids, (void*) d_wts, (void*) d_bounds, (void*) d_offsets, (void*) d_tok, (void*) d_row_w,
                    (void*) d_tiles, (void*) d_ntiles}) {
        if (p) cudaFree(p);
    }
    return ok;
}

// Test 7: 0-ULP / 0-byte bit-exact parity of mul_at_flat_swiglu + nvfp4_x2_quantize vs
// mul_at_flat + nvfp4_x2_swiglu_quantize across uniform & per-expert scales, finite/infinite clamp,
// FAST={0,1}, STAGES={2,3}, and Mmq::mul_at_flat_swiglu guardrails.
bool test_mul_at_flat_swiglu_parity(int64_t n_ff, int64_t w_cols, bool per_expert_scales, float limit,
                                    std::mt19937& rng) {
    constexpr int kExperts = 16;
    constexpr int kTokens = 160;
    constexpr int kUsed = 4;
    constexpr int kRR = kTokens * kUsed;
    const int target_cnt[kExperts] = {0, 1, 17, 63, 64, 65, 0, 128, 130, 3, 29, 0, 71, 45, 24, 0};

    std::vector<int32_t> ids_h;
    ids_h.reserve(kRR);
    for (int e = 0; e < kExperts; ++e) {
        for (int k = 0; k < target_cnt[e]; ++k) ids_h.push_back(e);
    }
    std::shuffle(ids_h.begin(), ids_h.end(), rng);
    std::vector<float> wts_h(kRR, 0.25f);
    const int max_tiles = std::min(kRR, kExperts + (kRR + x2::kN - 1) / x2::kN);

    const int64_t w_rows = 2 * n_ff;
    const size_t w_row = static_cast<size_t>(w_cols / x2::kBlock) * x2::kBlockBytes;
    const size_t mat_bytes = static_cast<size_t>(w_rows) * w_row;
    const size_t stride = (mat_bytes + 15u) / 16u * 16u;

    std::vector<int> perm(kExperts);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> at_h(kExperts, 0);
    size_t cursor = 0;
    for (int slot = 0; slot < kExperts; ++slot) {
        const int e = perm[static_cast<size_t>(slot)];
        at_h[static_cast<size_t>(e)] = static_cast<int64_t>(cursor);
        cursor += stride + static_cast<size_t>((slot % 3) * 128);
    }
    std::vector<uint8_t> w_scat(cursor, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> one(mat_bytes, 0);
        fill_nvfp4_weights(one, rng);
        std::memcpy(&w_scat[static_cast<size_t>(at_h[static_cast<size_t>(e)])], one.data(), mat_bytes);
    }

    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> x_tok(static_cast<size_t>(kTokens * w_cols));
    for (int t = 0; t < kTokens; ++t) {
        const float s = 0.25f + std::fabs(normal(rng));
        for (int64_t c = 0; c < w_cols; ++c) x_tok[static_cast<size_t>(t * w_cols + c)] = normal(rng) * s;
    }

    std::uniform_real_distribution<float> sc_dist(0.6f, 1.4f);
    std::vector<float> g_scales_h(kExperts, 1.0f), u_scales_h(kExperts, 1.0f);
    for (int e = 0; e < kExperts; ++e) {
        g_scales_h[static_cast<size_t>(e)] = sc_dist(rng);
        u_scales_h[static_cast<size_t>(e)] = sc_dist(rng);
    }
    const float uniform_g = per_expert_scales ? 1.0f : 0.9f;
    const float uniform_u = per_expert_scales ? 1.0f : 1.1f;

    uint8_t* dw_s = upload(w_scat);
    int64_t* dat = upload(at_h);
    int32_t* d_ids = upload(ids_h);
    float* d_wts = upload(wts_h);
    float* dx_tok = upload(x_tok);
    float* d_gs = per_expert_scales ? upload(g_scales_h) : nullptr;
    float* d_us = per_expert_scales ? upload(u_scales_h) : nullptr;
    int32_t* d_bounds = nullptr;
    int32_t* d_offsets = nullptr;
    int32_t* d_tok = nullptr;
    float* d_row_w = nullptr;
    int32_t* d_ex = nullptr;
    uint32_t* d_tiles = nullptr;
    int32_t* d_ntiles = nullptr;
    void* xq_tok = nullptr;
    float* d_gu = nullptr;
    float* d_hx = nullptr;
    void* xq_ref = nullptr;
    void* xq_fused = nullptr;

    const bool check_quant = (n_ff % x2::kK == 0);
    const size_t xq2_bytes = check_quant ? x2::rows_bytes(kRR, n_ff) : 16;

    bool ok = dw_s && dat && d_ids && d_wts && dx_tok && (!per_expert_scales || (d_gs && d_us)) &&
              ck(cudaMalloc(&d_bounds, (kExperts + 1) * sizeof(int32_t)), "T7 malloc d_bounds") &&
              ck(cudaMalloc(&d_offsets, kExperts * sizeof(int32_t)), "T7 malloc d_offsets") &&
              ck(cudaMalloc(&d_tok, kRR * sizeof(int32_t)), "T7 malloc d_tok") &&
              ck(cudaMalloc(&d_row_w, kRR * sizeof(float)), "T7 malloc d_row_w") &&
              ck(cudaMalloc(&d_ex, kRR * sizeof(int32_t)), "T7 malloc d_ex") &&
              ck(cudaMalloc(&d_tiles, static_cast<size_t>(max_tiles) * sizeof(uint32_t)), "T7 malloc d_tiles") &&
              ck(cudaMalloc(&d_ntiles, sizeof(int32_t)), "T7 malloc d_ntiles") &&
              ck(cudaMalloc(&xq_tok, x2::rows_bytes(kTokens, w_cols)), "T7 malloc xq_tok") &&
              ck(cudaMalloc(&d_gu, static_cast<size_t>(kRR * 2 * n_ff) * sizeof(float)), "T7 malloc d_gu") &&
              ck(cudaMalloc(&d_hx, static_cast<size_t>(kRR * n_ff) * sizeof(float)), "T7 malloc d_hx") &&
              ck(cudaMalloc(&xq_ref, xq2_bytes), "T7 malloc xq_ref") &&
              ck(cudaMalloc(&xq_fused, xq2_bytes), "T7 malloc xq_fused");

    if (ok) {
        nvfp4_x2_quantize(dx_tok, nullptr, xq_tok, w_cols, w_cols, kTokens, nullptr);
        nvfp4_x2_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, kTokens, d_bounds, d_offsets, d_tok, d_row_w,
                             d_ex, d_tiles, d_ntiles, max_tiles, nullptr);
        ok = ck(cudaDeviceSynchronize(), "T7 setup sync");
    }

    Mmq mmq;
    const bool use_mmq = Mmq::nvfp4(kTypeNvfp4, w_cols);
    if (ok) {
        std::vector<int32_t> ex_h(kRR);
        cudaMemcpy(ex_h.data(), d_ex, ex_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        std::vector<float> gu_h(static_cast<size_t>(kRR * 2 * n_ff));
        std::vector<float> hx_h(static_cast<size_t>(kRR * n_ff));
        std::vector<uint8_t> h_xq_ref(xq2_bytes), h_xq_fused(xq2_bytes);

        for (int fast : {0, 1}) {
            for (int stages2 : {0, 1}) {
                nvfp4_x2_set_fast_override(fast);
                nvfp4_x2_set_stages2_override(stages2);

                cudaMemset(d_gu, 0, gu_h.size() * sizeof(float));
                cudaMemset(d_hx, 0, hx_h.size() * sizeof(float));
                nvfp4_x2_mul_at_flat(dw_s, dat, w_rows, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles, max_tiles,
                                     nullptr, kTokens, d_gu, w_rows, nullptr, d_tok);
                if (use_mmq) {
                    if (!mmq.mul_at_flat_swiglu(dw_s, dat, kTypeNvfp4, n_ff, w_cols, xq_tok, d_bounds, d_tiles,
                                                d_ntiles, max_tiles, kTokens, d_hx, n_ff, limit, uniform_g, uniform_u,
                                                d_gs, d_us, nullptr, d_tok)) {
                        std::printf("FAIL Test 7: Mmq::mul_at_flat_swiglu returned false\n");
                        ok = false;
                    }
                } else {
                    nvfp4_x2_mul_at_flat_swiglu(dw_s, dat, n_ff, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles,
                                                max_tiles, kTokens, d_hx, n_ff, limit, uniform_g, uniform_u, d_gs, d_us,
                                                nullptr, d_tok);
                }

                if (check_quant) {
                    cudaMemset(xq_ref, 0x5A, xq2_bytes);
                    cudaMemset(xq_fused, 0xA5, xq2_bytes);
                    nvfp4_x2_swiglu_quantize(d_gu, static_cast<uint8_t*>(xq_ref), static_cast<int>(n_ff), kRR, limit,
                                             uniform_g, uniform_u, per_expert_scales ? d_ex : nullptr, d_gs, d_us,
                                             nullptr);
                    nvfp4_x2_quantize(d_hx, nullptr, xq_fused, n_ff, n_ff, kRR, nullptr);
                }

                ok = ck(cudaDeviceSynchronize(), "T7 run sync") && ok;
                cudaMemcpy(gu_h.data(), d_gu, gu_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hx_h.data(), d_hx, hx_h.size() * sizeof(float), cudaMemcpyDeviceToHost);

                // Check FP32 hx_ vs host SwiGLU on gu_ (tolerance <= 1 ULP for expf host vs device; 0-byte xq check
                // below verifies exact GPU-vs-GPU bit identity).
                double max_abs = 0.0, max_ref = 0.0;
                bool finite = true;
                for (int r = 0; r < kRR; ++r) {
                    const int e = ex_h[static_cast<size_t>(r)];
                    const float g_sc = per_expert_scales ? g_scales_h[static_cast<size_t>(e)] : uniform_g;
                    const float u_sc = per_expert_scales ? u_scales_h[static_cast<size_t>(e)] : uniform_u;
                    const float* gp = gu_h.data() + static_cast<size_t>(r) * static_cast<size_t>(w_rows);
                    const float* up = gp + n_ff;
                    const float* hp = hx_h.data() + static_cast<size_t>(r) * static_cast<size_t>(n_ff);
                    for (int64_t c = 0; c < n_ff; ++c) {
                        const float g = std::fmin(gp[c] * g_sc, limit);
                        const float u = std::fmin(std::fmax(up[c] * u_sc, -limit), limit);
                        const float ref_h = g / (1.0f + std::exp(-g)) * u;
                        if (!std::isfinite(hp[c])) finite = false;
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(hp[c]) - static_cast<double>(ref_h)));
                        max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref_h)));
                    }
                }
                const double max_rel = max_abs / std::max(1.0, max_ref);
                if (!finite || !(max_ref > 1.0) || !(max_rel < 1e-6)) {
                    std::printf(
                        "FAIL Test 7 FP32 hx [%lld x %lld] pe=%d fast=%d s2=%d: max_rel=%.3e max_ref=%.3f finite=%d\n",
                        (long long) n_ff, (long long) w_cols, (int) per_expert_scales, fast, stages2, max_rel, max_ref,
                        (int) finite);
                    ok = false;
                }

                // Exact 0-byte GPU-vs-GPU parity of mul_at_flat_swiglu + nvfp4_x2_quantize vs
                // mul_at_flat + nvfp4_x2_swiglu_quantize.
                if (check_quant) {
                    cudaMemcpy(h_xq_ref.data(), xq_ref, xq2_bytes, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_xq_fused.data(), xq_fused, xq2_bytes, cudaMemcpyDeviceToHost);
                    if (std::memcmp(h_xq_ref.data(), h_xq_fused.data(), xq2_bytes) != 0) {
                        size_t first_diff = 0;
                        while (first_diff < xq2_bytes && h_xq_ref[first_diff] == h_xq_fused[first_diff]) ++first_diff;
                        std::printf(
                            "FAIL Test 7 0-byte xq [%lld x %lld] pe=%d fast=%d s2=%d: diff at %zu/%zu (ref=0x%02x fused=0x%02x)\n",
                            (long long) n_ff, (long long) w_cols, (int) per_expert_scales, fast, stages2, first_diff,
                            xq2_bytes, (unsigned) h_xq_ref[first_diff], (unsigned) h_xq_fused[first_diff]);
                        ok = false;
                    }
                }
            }
        }

        // Guardrails on Mmq::mul_at_flat_swiglu
        const void* const unaligned_dw = reinterpret_cast<const uint8_t*>(dw_s) + 4;
        if (mmq.mul_at_flat_swiglu(dw_s, dat, kTypeQ8_0, n_ff, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles, max_tiles,
                                   kTokens, d_hx, n_ff, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr, d_tok) ||
            mmq.mul_at_flat_swiglu(dw_s, dat, kTypeNvfp4, 96, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles, max_tiles,
                                   kTokens, d_hx, 96, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr, d_tok) ||
            mmq.mul_at_flat_swiglu(dw_s, dat, kTypeNvfp4, 0, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles, max_tiles,
                                   kTokens, d_hx, n_ff, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr, d_tok) ||
            mmq.mul_at_flat_swiglu(dw_s, dat, kTypeNvfp4, n_ff, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles, max_tiles,
                                   kTokens, d_hx, n_ff - 1, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr, d_tok) ||
            mmq.mul_at_flat_swiglu(dw_s, dat, kTypeNvfp4, n_ff, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles, 70000,
                                   kTokens, d_hx, n_ff, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr, d_tok) ||
            mmq.mul_at_flat_swiglu(dw_s, dat, kTypeNvfp4, n_ff, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles, -1,
                                   kTokens, d_hx, n_ff, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr, d_tok) ||
            mmq.mul_at_flat_swiglu(unaligned_dw, dat, kTypeNvfp4, n_ff, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles,
                                   max_tiles, kTokens, d_hx, n_ff, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr,
                                   d_tok) ||
            mmq.mul_at_flat_swiglu(nullptr, dat, kTypeNvfp4, n_ff, w_cols, xq_tok, d_bounds, d_tiles, d_ntiles,
                                   max_tiles, kTokens, d_hx, n_ff, limit, 1.0f, 1.0f, nullptr, nullptr, nullptr,
                                   d_tok)) {
            std::printf("FAIL Test 7 guardrail: Mmq::mul_at_flat_swiglu accepted invalid args\n");
            ok = false;
        }
    }

    std::printf("Test 7 mul_at_flat_swiglu [%lld x %lld] (pe=%d, lim=%.1f): %s\n", (long long) n_ff, (long long) w_cols,
                (int) per_expert_scales, std::isfinite(limit) ? limit : 0.0f, ok ? "0-BYTE PASS" : "FAIL");

    nvfp4_x2_set_fast_override(-1);
    nvfp4_x2_set_stages2_override(-1);
    for (void* p : {(void*) dw_s, (void*) dat, (void*) d_ids, (void*) d_wts, (void*) dx_tok, (void*) d_gs, (void*) d_us,
                    (void*) d_bounds, (void*) d_offsets, (void*) d_tok, (void*) d_row_w, (void*) d_ex, (void*) d_tiles,
                    (void*) d_ntiles, xq_tok, (void*) d_gu, (void*) d_hx, xq_ref, xq_fused}) {
        if (p) cudaFree(p);
    }
    return ok;
}

// Test 8: L2 column-strip swizzled + vectorized v4.f32 global atomic flat scatter
// (STRATA_POLY_NVFP4_SCATTER_STRIP=1) vs FP64 reference (rel_l2 < 1e-5, max_abs < 1e-4) across
// aligned (2048), non-multiple-of-4-blocks (384, 640), tail (300), misaligned dst, fast={0,1}, n_tok={1,37,512}.
bool test_scatter_strip_parity(int64_t w_rows, int64_t w_cols, int n_tok, bool misalign_dst, std::mt19937& rng) {
    constexpr int kExperts = 16;
    constexpr int kUsed = 8;
    const int rr = n_tok * kUsed;
    const int64_t ld_dst = misalign_dst ? (w_rows + 1) : w_rows;
    const size_t dst_pad = misalign_dst ? 1u : 0u;  // +4B misalignment forces scalar atomicAdd fallback

    std::vector<int32_t> ids_h(static_cast<size_t>(rr));
    std::vector<float> wts_h(static_cast<size_t>(rr));
    std::uniform_real_distribution<float> w_dist(-0.35f, 0.45f);
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < kUsed; ++k) {
            ids_h[static_cast<size_t>(t * kUsed + k)] = static_cast<int32_t>((t * 5 + k * 2) % kExperts);
            wts_h[static_cast<size_t>(t * kUsed + k)] = w_dist(rng);
        }
    }

    const int max_tiles = std::min(rr, kExperts + (rr + x2::kN - 1) / x2::kN);
    const size_t w_row = static_cast<size_t>(w_cols / x2::kBlock) * x2::kBlockBytes;
    const size_t mat_bytes = static_cast<size_t>(w_rows) * w_row;
    const size_t stride = (mat_bytes + 15u) / 16u * 16u;

    std::vector<int64_t> at_h(kExperts, 0);
    size_t cursor = 0;
    for (int e = 0; e < kExperts; ++e) {
        at_h[static_cast<size_t>(e)] = static_cast<int64_t>(cursor);
        cursor += stride + static_cast<size_t>((e % 3) * 128);
    }
    std::vector<uint8_t> w_scat(cursor, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> one(mat_bytes, 0);
        fill_nvfp4_weights(one, rng);
        std::memcpy(&w_scat[static_cast<size_t>(at_h[static_cast<size_t>(e)])], one.data(), mat_bytes);
    }

    std::normal_distribution<float> normal(0.f, 0.015f);
    std::vector<float> x_rr(static_cast<size_t>(rr * w_cols));
    for (float& v : x_rr) v = normal(rng);

    const size_t fo_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(ld_dst);
    std::vector<float> init_fo(fo_elems + dst_pad, 0.f);
    for (size_t i = 0; i < init_fo.size(); ++i) init_fo[i] = normal(rng) * 2.0f;

    uint8_t* dw_s = upload(w_scat);
    int64_t* dat = upload(at_h);
    int32_t* d_ids = upload(ids_h);
    float* d_wts = upload(wts_h);
    float* dx_rr = upload(x_rr);
    int32_t* d_bounds = nullptr;
    int32_t* d_offsets = nullptr;
    int32_t* d_tok = nullptr;
    float* d_row_w = nullptr;
    uint32_t* d_tiles = nullptr;
    int32_t* d_ntiles = nullptr;
    void* xq_rr = nullptr;
    float* dy_ref = nullptr;
    float* dfo_raw = nullptr;

    bool ok = dw_s && dat && d_ids && d_wts && dx_rr &&
              ck(cudaMalloc(&d_bounds, (kExperts + 1) * sizeof(int32_t)), "T8 malloc d_bounds") &&
              ck(cudaMalloc(&d_offsets, kExperts * sizeof(int32_t)), "T8 malloc d_offsets") &&
              ck(cudaMalloc(&d_tok, static_cast<size_t>(rr) * sizeof(int32_t)), "T8 malloc d_tok") &&
              ck(cudaMalloc(&d_row_w, static_cast<size_t>(rr) * sizeof(float)), "T8 malloc d_row_w") &&
              ck(cudaMalloc(&d_tiles, static_cast<size_t>(max_tiles) * sizeof(uint32_t)), "T8 malloc d_tiles") &&
              ck(cudaMalloc(&d_ntiles, sizeof(int32_t)), "T8 malloc d_ntiles") &&
              ck(cudaMalloc(&xq_rr, x2::rows_bytes(rr, w_cols)), "T8 malloc xq_rr") &&
              ck(cudaMalloc(&dy_ref, static_cast<size_t>(rr * w_rows) * sizeof(float)), "T8 malloc dy_ref") &&
              ck(cudaMalloc(&dfo_raw, (fo_elems + dst_pad) * sizeof(float)), "T8 malloc dfo_raw");

    std::vector<int32_t> tok_h(static_cast<size_t>(rr));
    std::vector<float> row_w_h(static_cast<size_t>(rr));
    std::vector<float> y_down(static_cast<size_t>(rr * w_rows), 0.f);
    std::vector<double> fo_ref(fo_elems, 0.0);

    if (ok) {
        nvfp4_x2_quantize(dx_rr, nullptr, xq_rr, w_cols, w_cols, rr, nullptr);
        nvfp4_x2_group_route(d_ids, d_wts, nullptr, kExperts, kUsed, n_tok, d_bounds, d_offsets, d_tok, d_row_w,
                             nullptr, d_tiles, d_ntiles, max_tiles, nullptr);
        nvfp4_x2_set_fast_override(0);
        nvfp4_x2_set_stages2_override(1);
        nvfp4_x2_mul_at_flat(dw_s, dat, w_rows, w_cols, xq_rr, d_bounds, d_tiles, d_ntiles, max_tiles, nullptr, rr,
                             dy_ref, w_rows, nullptr, nullptr);
        ok = ck(cudaDeviceSynchronize(), "T8 ref sync") &&
             ck(cudaMemcpy(tok_h.data(), d_tok, tok_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "T8 D2H tok") &&
             ck(cudaMemcpy(row_w_h.data(), d_row_w, row_w_h.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "T8 D2H row_w") &&
             ck(cudaMemcpy(y_down.data(), dy_ref, y_down.size() * sizeof(float), cudaMemcpyDeviceToHost), "T8 D2H y");
    }

    if (ok) {
        for (size_t i = 0; i < fo_elems; ++i) fo_ref[i] = static_cast<double>(init_fo[dst_pad + i]);
        for (int r = 0; r < rr; ++r) {
            const int tok = tok_h[static_cast<size_t>(r)];
            const double rw = static_cast<double>(row_w_h[static_cast<size_t>(r)]);
            for (int64_t c = 0; c < w_rows; ++c) {
                fo_ref[static_cast<size_t>(tok) * static_cast<size_t>(ld_dst) + static_cast<size_t>(c)] +=
                    static_cast<double>(y_down[static_cast<size_t>(r) * static_cast<size_t>(w_rows) +
                                               static_cast<size_t>(c)]) *
                    rw;
            }
        }

        std::vector<float> got_raw(fo_elems + dst_pad, 0.f);
        for (int fast : {0, 1}) {
            nvfp4_x2_set_fast_override(fast);
            nvfp4_x2_set_scatter_strip_override(1);
            ok = ok && ck(cudaMemcpy(dfo_raw, init_fo.data(), init_fo.size() * sizeof(float), cudaMemcpyHostToDevice),
                          "T8 H2D init_fo");
            nvfp4_x2_mul_at_scatter_flat(dw_s, dat, w_rows, w_cols, xq_rr, d_bounds, d_tiles, d_ntiles, max_tiles,
                                         d_tok, d_row_w, rr, dfo_raw + dst_pad, ld_dst, nullptr, nullptr);
            ok = ok && ck(cudaDeviceSynchronize(), "T8 strip sync") &&
                 ck(cudaMemcpy(got_raw.data(), dfo_raw, got_raw.size() * sizeof(float), cudaMemcpyDeviceToHost),
                    "T8 D2H got");

            double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
            bool finite = true;
            for (size_t i = 0; i < fo_elems; ++i) {
                const float g = got_raw[dst_pad + i];
                if (!std::isfinite(g)) finite = false;
                const double diff = static_cast<double>(g) - fo_ref[i];
                max_abs = std::max(max_abs, std::fabs(diff));
                err2 += diff * diff;
                ref2 += fo_ref[i] * fo_ref[i];
            }
            const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
            const bool canary_ok = !misalign_dst || (std::memcmp(&got_raw[0], &init_fo[0], sizeof(float)) == 0);
            const bool pass = finite && canary_ok && ref2 > 1e-4 && rel_l2 < 1e-5 && max_abs < 1e-4;
            if (!pass) {
                std::printf(
                    "FAIL Test 8 scatter_strip [%lld x %lld] n_tok=%d misalign=%d fast=%d: rel_l2=%.3e max_abs=%.3e "
                    "finite=%d canary=%d ref2=%.3e\n",
                    (long long) w_rows, (long long) w_cols, n_tok, (int) misalign_dst, fast, rel_l2, max_abs,
                    (int) finite, (int) canary_ok, ref2);
                ok = false;
            }
        }
    }

    nvfp4_x2_set_scatter_strip_override(-1);
    nvfp4_x2_set_fast_override(-1);
    nvfp4_x2_set_stages2_override(-1);
    std::printf("Test 8 scatter_strip [%lld x %lld] n_tok=%d misalign=%d: %s\n", (long long) w_rows,
                (long long) w_cols, n_tok, (int) misalign_dst, ok ? "PASS" : "FAIL");
    for (void* p : {(void*) dw_s, (void*) dat, (void*) d_ids, (void*) d_wts, (void*) dx_rr, (void*) d_bounds,
                    (void*) d_offsets, (void*) d_tok, (void*) d_row_w, (void*) d_tiles, (void*) d_ntiles, xq_rr,
                    (void*) dy_ref, (void*) dfo_raw}) {
        if (p) cudaFree(p);
    }
    return ok;
}

bool test_nvfp4_x2_quantize_bf16(std::mt19937& rng) {
    bool ok = true;
    auto f32_to_bf16_bits = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_to_f32_bits = [](uint16_t h) -> float {
        const uint32_t u = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);

    for (int64_t cols : {int64_t(512), int64_t(2048)}) {
        for (int64_t rows : {int64_t(1), int64_t(17), int64_t(129), int64_t(256)}) {
            const int64_t src_rows = rows + 11;
            const size_t x_elems = static_cast<size_t>(src_rows * cols);
            std::vector<uint16_t> h_bf16(x_elems);
            std::vector<float> h_f32(x_elems);
            for (size_t i = 0; i < x_elems; ++i) {
                const uint16_t b = f32_to_bf16_bits(dist(rng));
                h_bf16[i] = b;
                h_f32[i] = bf16_to_f32_bits(b);
            }
            // Inject an all-zero block to verify amax == 0 handling.
            for (int c = 0; c < 32; ++c) {
                h_bf16[static_cast<size_t>(64 + c)] = 0u;
                h_f32[static_cast<size_t>(64 + c)] = 0.0f;
            }
            std::vector<int32_t> h_ids(static_cast<size_t>(rows));
            for (int64_t r = 0; r < rows; ++r) {
                h_ids[static_cast<size_t>(r)] = static_cast<int32_t>((r * 7 + 3) % src_rows);
            }

            const size_t xq_b = x2::rows_bytes(rows, cols);
            uint16_t* d_bf16 = nullptr;
            float* d_f32 = nullptr;
            int32_t* d_ids = nullptr;
            void* d_xq_ref = nullptr;
            void* d_xq_got = nullptr;
            ok = ck(cudaMalloc(&d_bf16, x_elems * sizeof(uint16_t)), "bf16_q malloc bf16") && ok;
            ok = ck(cudaMalloc(&d_f32, x_elems * sizeof(float)), "bf16_q malloc f32") && ok;
            ok = ck(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "bf16_q malloc ids") && ok;
            ok = ck(cudaMalloc(&d_xq_ref, xq_b), "bf16_q malloc ref") && ok;
            ok = ck(cudaMalloc(&d_xq_got, xq_b), "bf16_q malloc got") && ok;
            ok = ck(cudaMemcpy(d_bf16, h_bf16.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D bf16") && ok;
            ok = ck(cudaMemcpy(d_f32, h_f32.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice), "H2D f32") && ok;
            ok = ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids") && ok;

            for (bool use_ids : {false, true}) {
                const int32_t* ids_ptr = use_ids ? d_ids : nullptr;
                cudaMemset(d_xq_ref, 0xA5, xq_b);
                cudaMemset(d_xq_got, 0x5A, xq_b);

                nvfp4_x2_quantize(d_f32, ids_ptr, d_xq_ref, cols, cols, rows, nullptr);
                if (!Mmq::quantize_bf16(d_bf16, ids_ptr, d_xq_got, kTypeNvfp4, cols, cols, rows, nullptr)) {
                    std::printf("FAIL Test 9: Mmq::quantize_bf16 returned false (cols=%lld rows=%lld ids=%d)\n",
                                (long long) cols, (long long) rows, (int) use_ids);
                    ok = false;
                }
                ok = ck(cudaDeviceSynchronize(), "bf16_q sync") && ok;

                std::vector<uint8_t> h_ref(xq_b), h_got(xq_b);
                cudaMemcpy(h_ref.data(), d_xq_ref, xq_b, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_got.data(), d_xq_got, xq_b, cudaMemcpyDeviceToHost);
                if (std::memcmp(h_ref.data(), h_got.data(), xq_b) != 0) {
                    std::printf("FAIL Test 9: nvfp4_x2_quantize_bf16 mismatch (cols=%lld rows=%lld ids=%d)\n",
                                (long long) cols, (long long) rows, (int) use_ids);
                    ok = false;
                }
            }

            // Fail-closed: non-NVFP4 type must return false cleanly.
            if (Mmq::quantize_bf16(d_bf16, nullptr, d_xq_got, /*Q8_0=*/8, cols, cols, rows, nullptr)) {
                std::printf("FAIL Test 9: Mmq::quantize_bf16 accepted non-NVFP4 type\n");
                ok = false;
            }

            cudaFree(d_bf16);
            cudaFree(d_f32);
            cudaFree(d_ids);
            cudaFree(d_xq_ref);
            cudaFree(d_xq_got);
        }
    }
    return ok;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0 || !nvfp4_x2_built()) {
        std::puts("poly_nvfp4_down_scatter_test: no Blackwell sm_120 NVFP4 x2 support, skipped");
        return 77;
    }

    std::mt19937 rng(20261224);
    bool all_ok = true;

    // Test 1: 0-ULP bit-exact parity of STAGES=2 vs STAGES=3
    for (int64_t w_rows : {int64_t(1024), int64_t(2048), int64_t(300)}) {
        for (int64_t w_cols : {int64_t(512), int64_t(2048)}) {
            all_ok = test_stages2_bitexact(w_rows, w_cols, rng) && all_ok;
        }
    }

    // Test 2: Fused scatter parity with 8-expert concurrent contention, non-zero init fo_, neg/zero weights, tail w_rows
    all_ok = test_scatter_parity(2048, 512, /*use_from=*/false, rng) && all_ok;
    all_ok = test_scatter_parity(300, 512, /*use_from=*/false, rng) && all_ok;
    all_ok = test_scatter_parity(300, 2048, /*use_from=*/false, rng) && all_ok;
    all_ok = test_scatter_parity(300, 512, /*use_from=*/true, rng) && all_ok;

    // Test 3: Mmq::mul_scatter / Mmq::mul_at_scatter guardrails
    all_ok = test_mmq_guardrails() && all_ok;

    // Test 4: 0-byte bit-exact parity and bounds guardrails for nvfp4_x2_quantize_slice / Mmq::quantize_slice
    all_ok = test_nvfp4_x2_quantize_slice(rng) && all_ok;

    // Test 5: GPU MoE routing grouper + single-launch flattened-tile parity (0-ULP mul_at_flat + scatter_flat)
    all_ok = test_group_route_and_flat_parity(1024, 512, /*with_s_down=*/false, rng) && all_ok;
    all_ok = test_group_route_and_flat_parity(300, 512, /*with_s_down=*/true, rng) && all_ok;
    all_ok = test_group_route_and_flat_parity(2048, 2048, /*with_s_down=*/true, rng) && all_ok;

    // Test 6: 512-expert grouper boundary + Mmq flat-tile guardrails
    all_ok = test_group_route_512_and_guardrails(rng) && all_ok;

    // Test 7: 0-byte bit-exact parity of mul_at_flat_swiglu + quantize vs mul_at_flat + swiglu_quantize
    all_ok = test_mul_at_flat_swiglu_parity(512, 2048, /*per_expert_scales=*/false, 7.0f, rng) && all_ok;
    all_ok = test_mul_at_flat_swiglu_parity(512, 2048, /*per_expert_scales=*/true, INFINITY, rng) && all_ok;
    all_ok = test_mul_at_flat_swiglu_parity(1024, 512, /*per_expert_scales=*/true, 7.0f, rng) && all_ok;
    all_ok = test_mul_at_flat_swiglu_parity(192, 512, /*per_expert_scales=*/false, 7.0f, rng) && all_ok;

    // Test 8: L2 column-strip swizzled + v4.f32 global atomic flat scatter (STRATA_POLY_NVFP4_SCATTER_STRIP=1)
    for (int n_tok : {1, 37, 512}) {
        all_ok = test_scatter_strip_parity(2048, 512, n_tok, /*misalign_dst=*/false, rng) && all_ok;
        all_ok = test_scatter_strip_parity(384, 512, n_tok, /*misalign_dst=*/false, rng) && all_ok;
        all_ok = test_scatter_strip_parity(640, 512, n_tok, /*misalign_dst=*/false, rng) && all_ok;
        all_ok = test_scatter_strip_parity(300, 512, n_tok, /*misalign_dst=*/false, rng) && all_ok;
        all_ok = test_scatter_strip_parity(300, 512, n_tok, /*misalign_dst=*/true, rng) && all_ok;
    }

    // Test 9: 0-byte bit-exact parity of nvfp4_x2_quantize_bf16 / Mmq::quantize_bf16 vs bf16->f32 + nvfp4_x2_quantize
    all_ok = test_nvfp4_x2_quantize_bf16(rng) && all_ok;

    std::puts(all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
