// src/poly/nvfp4_down_scatter_test.cu - Blackwell sm_120 GPU parity and guardrail tests for
// 2-stage NVFP4 x2 pipeline (STAGES=2 vs STAGES=3) and fused Down-projection weighted scatter-add
// (STRATA_POLY_NVFP4_DOWN_SCATTER=1).
//
// usage: poly_nvfp4_down_scatter_test   (exit 0: PASS; 77: no sm_120 NVFP4 x2 support)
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
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::poly;

namespace {

constexpr int kTypeNvfp4 = 40;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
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

    if (Mmq::supports_quantize_slice(kTypeQ8_0, 512) || Mmq::supports_quantize_slice(kTypeQ4_K, 512) ||
        Mmq::supports_quantize_slice(kTypeF16, 512) || Mmq::supports_quantize_slice(kTypeNvfp4, 64)) {
        std::printf("FAIL Test 4 guardrail: Mmq::supports_quantize_slice accepted unsupported type/cols\n");
        ok = false;
    }
    try {
        Mmq::quantize_slice(dx, nullptr, xq, kTypeQ8_0, 512, 512, 4, 0, 16, nullptr);
        std::printf("FAIL Test 4 guardrail: Mmq::quantize_slice Q8_0 did not throw std::logic_error\n");
        ok = false;
    } catch (const std::logic_error&) {
    } catch (const std::exception& e) {
        std::printf("FAIL Test 4 guardrail: Mmq::quantize_slice Q8_0 threw unexpected exception: %s\n", e.what());
        ok = false;
    }

    cudaFree(dx);
    cudaFree(xq);
    std::printf("Test 4 quantize_slice guardrails: %s\n", ok ? "PASS" : "FAIL");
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

    std::puts(all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
