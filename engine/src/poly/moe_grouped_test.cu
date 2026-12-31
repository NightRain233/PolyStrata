// src/poly/moe_grouped_test.cu - Standalone GPU parity (and optional microbench) for poly_moe_fused_run()
// against the default moe_card() sequence (native_mmvq_ids + swiglu_clamp_q8_rows + native_mmvq_ids).
//
// Verifies:
//   - Strict 0-ULP bit-exact parity for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M
//   - Tight FP32 parity for IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 (4-warp vs 1-warp addition order)
//   - Strict 0-ULP bit-exact parity between NT=256 and NT=512 (CUDA), and between ungrouped and grouped dedup
//   - Shapes 2048x512 across n in {1, 2, 4, 8} with n_used=8 (including groups of >4 entries), plus finite clamp
//
// Usage: poly_moe_grouped_test [--bench] [--bench-q3] [--bench-only]   (exit 0: pass; 77: no GPU; 1: failure)
#include "cuda_hw_topo.hpp"
#include "moe_grouped.hpp"
#include "moe_q6k_down_sm120.cuh"
#include "moe_q5k_down_sm120.cuh"
#include "poly_env.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = strata::kernels;
namespace p = strata::poly;

int g_failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)), "malloc");
    if (!v.empty()) ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return d;
}

std::vector<float> download(const float* d, size_t n) {
    std::vector<float> h(n);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
void quantize_q8_1_rows(const float* d_x, void* d_xq, int n_embd, int n_rows, size_t xq_row, cudaStream_t st) {
    for (int off = 0; off < n_rows; off += 32) {
        const int m = std::min(32, n_rows - off);
        k::native_quantize_q8_1(d_x + static_cast<size_t>(off) * n_embd,
                                static_cast<uint8_t*>(d_xq) + static_cast<size_t>(off) * xq_row,
                                n_embd, m, st);
    }
}
#endif

// Fill random quantized weight matrix with valid small FP16 scales so outputs stay well-conditioned and finite.
std::vector<uint8_t> make_random_weights(int type, int n_in, int n_out, std::mt19937& rng) {
    const int qk = (type == 8) ? 32 : 256;
    const size_t blk = k::native_mmvq_weight_bytes(type, qk, 1);
    const size_t total = k::native_mmvq_weight_bytes(type, n_in, n_out);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(1e-3f, 8e-3f);
    std::vector<uint8_t> buf(total);
    for (uint8_t& c : buf) c = static_cast<uint8_t>(byte_dist(rng));

    auto put_half = [&](uint8_t* dst, float v) {
        const __half h = __float2half(v);
        std::memcpy(dst, &h, 2);
    };

    const size_t n_blocks = total / blk;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* ptr = buf.data() + b * blk;
        switch (type) {
            case 8:   // Q8_0: d at 0
            case 16:  // IQ2_XXS: d at 0
            case 17:  // IQ2_XS: d at 0
            case 18:  // IQ3_XXS: d at 0
            case 19:  // IQ1_S: d at 0
            case 21:  // IQ3_S: d at 0
            case 22:  // IQ2_S: d at 0
            case 23:  // IQ4_XS: d at 0
                put_half(ptr, scale_dist(rng));
                break;
            case 10:  // Q2_K: dm (half2) at offset 80 (scales[16] + qs[64])
                put_half(ptr + 80, scale_dist(rng));
                put_half(ptr + 82, scale_dist(rng));
                break;
            case 11:  // Q3_K: d at offset 108 (hmask[32] + qs[64] + scales[12])
                put_half(ptr + 108, scale_dist(rng));
                break;
            case 12:  // Q4_K: dm (half2) at offset 0
            case 13:  // Q5_K: dm (half2) at offset 0
                put_half(ptr + 0, scale_dist(rng));
                put_half(ptr + 2, scale_dist(rng));
                break;
            case 14:  // Q6_K: d at offset 208 (ql[128] + qh[64] + scales[16])
                put_half(ptr + 208, scale_dist(rng));
                break;
            case 29: {  // IQ1_M: f16 scale split across top nibbles of scales[0..3] at offset 48
                const __half d = __float2half(scale_dist(rng));
                uint16_t u = 0;
                std::memcpy(&u, &d, 2);
                uint16_t* sc = reinterpret_cast<uint16_t*>(ptr + 48);
                for (int i = 0; i < 4; ++i) {
                    sc[i] = static_cast<uint16_t>((sc[i] & 0x0FFFu) | (((u >> (4 * i)) & 0xFu) << 12));
                }
                break;
            }
            default:
                std::fprintf(stderr, "unknown type %d\n", type);
                std::exit(1);
        }
    }
    return buf;
}

bool is_iq_exact_type(int t) {
    return t == 12 || t == 13 || t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 23 || t == 29;
}

void check_compare(const std::string& label, const std::vector<float>& ref, const std::vector<float>& got,
                   bool require_bit_exact) {
    size_t bit_diff = 0;
    size_t non_finite = 0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    double sq_diff = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            ++non_finite;
            continue;
        }
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++bit_diff;
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        const double ad = std::fabs(r - g);
        max_abs = std::max(max_abs, ad);
        max_ref = std::max(max_ref, std::fabs(r));
        sq_diff += ad * ad;
        sq_ref += r * r;
    }
    const double l2_rel = (sq_ref > 0.0) ? std::sqrt(sq_diff / sq_ref) : std::sqrt(sq_diff);
    const double max_norm = (max_ref > 1e-6) ? (max_abs / max_ref) : max_abs;
    bool bad = non_finite > 0;
    if (require_bit_exact) {
        bad = bad || (bit_diff > 0);
    } else {
        // K-quant/Q8_0: 1-warp vs 4-warp FP32 reduction order difference (plus rare Q8_1 0.5-tie flip).
        bad = bad || (l2_rel > 2e-3) || (max_norm > 5e-2 && max_abs > 5e-3);
    }
    std::printf("%-58s bit_diff=%-6zu max_abs=%.3e l2_rel=%.3e  %s\n",
                label.c_str(), bit_diff, max_abs, l2_rel, bad ? "FAIL" : "ok");
    if (bad) ++g_failures;
}

struct FormatCase {
    int gu_type;
    int d_type;
    const char* name;
};

void run_case(const FormatCase& fc, int n_embd, int n_ff, int n_expert, int n_used,
              const std::vector<int>& ns, float clamp_limit, bool with_scales,
              std::mt19937& rng, cudaStream_t st) {
    const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);

    std::vector<void*> d_blobs(static_cast<size_t>(n_expert), nullptr);
    for (int e = 0; e < n_expert; ++e) {
        auto w_gate = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto w_up = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto w_down = make_random_weights(fc.d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), w_gate.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, w_up.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, w_down.data(), d_bytes);
        d_blobs[static_cast<size_t>(e)] = upload(blob);
    }
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(d_blobs));

    std::vector<float> h_gs, h_us;
    float* d_gs = nullptr;
    float* d_us = nullptr;
    if (with_scales) {
        std::uniform_real_distribution<float> sd(0.5f, 1.5f);
        h_gs.resize(static_cast<size_t>(n_expert));
        h_us.resize(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) {
            h_gs[static_cast<size_t>(e)] = sd(rng);
            h_us[static_cast<size_t>(e)] = sd(rng);
        }
        d_gs = upload(h_gs);
        d_us = upload(h_us);
    }

    const int max_n = *std::max_element(ns.begin(), ns.end());
    const int max_rr = max_n * n_used;
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    void* d_xq = nullptr;
    void* d_hq_ref = nullptr;
    void* d_hq_got = nullptr;
    void* d_grp = nullptr;
    float* d_g = nullptr;
    float* d_out_ref = nullptr;
    float* d_out_got = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "xq");
    ck(cudaMalloc(&d_hq_ref, static_cast<size_t>(max_rr) * hq_row), "hq_ref");
    ck(cudaMalloc(&d_hq_got, static_cast<size_t>(max_rr) * hq_row), "hq_got");
    ck(cudaMalloc(&d_grp, std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes)), "grp");
    ck(cudaMalloc(&d_g, static_cast<size_t>(max_rr) * 2 * n_ff * sizeof(float)), "g");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "out_got");

    k::native_quantize_q8_1(d_x, d_xq, n_embd, max_n, st);

    for (int n : ns) {
        const int rr = n * n_used;
        std::vector<int32_t> h_ids(static_cast<size_t>(rr));
        // Create realistic duplicates across tokens (including >4 hits on expert 0 when n == 8).
        for (int t = 0; t < n; ++t) {
            for (int u = 0; u < n_used; ++u) {
                if (u == 0 && t < 6) h_ids[static_cast<size_t>(t * n_used + u)] = 0;
                else h_ids[static_cast<size_t>(t * n_used + u)] = static_cast<int32_t>((t * 3 + u) % n_expert);
            }
        }
        int32_t* d_ids = upload(h_ids);

        // Reference: existing moe_card() sequence (native_mmvq_ids -> swiglu_clamp_q8_rows -> native_mmvq_ids).
        k::MmvqIds gu_ref{d_table, d_ids, 0, d_xq, xq_row, n_used, d_g, static_cast<size_t>(2 * n_ff),
                          false, nullptr, false};
        k::native_mmvq_ids(fc.gu_type, gu_ref, rr, n_embd, 2 * n_ff, st);
        p::ExpertScales es{d_gs, d_us, d_ids};
        p::swiglu_clamp_q8_rows(d_g, d_hq_ref, n_ff, rr, clamp_limit, st, &es);
        k::MmvqIds dn_ref{d_table, d_ids, gu2, d_hq_ref, hq_row, 1, d_out_ref, static_cast<size_t>(n_embd),
                          false, nullptr, false};
        k::native_mmvq_ids(fc.d_type, dn_ref, rr, n_ff, n_embd, st);
        const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

        p::PolyMoeFusedArgs fa;
        fa.table = d_table;
        fa.ids = d_ids;
        fa.up_off = gu_bytes;
        fa.down_off = gu2;
        fa.xq = d_xq;
        fa.hq = d_hq_got;
        fa.out = d_out_got;
        fa.grp_buf = d_grp;
        fa.grp_bytes = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
        fa.gate_scale = d_gs;
        fa.up_scale = d_us;
        fa.clamp_limit = clamp_limit;
        fa.n_tok = n;
        fa.n_used = n_used;
        fa.n_embd = n_embd;
        fa.n_ff = n_ff;

        const bool exact_vs_ref = is_iq_exact_type(fc.gu_type) && is_iq_exact_type(fc.d_type);

        // 1) NT=256 auto-grouping vs reference
        p::poly_moe_fused_set_nt512(0);
        p::poly_moe_fused_set_force_group(-1);
        ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero");
        if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
            std::fprintf(stderr, "poly_moe_fused_run returned false for %s\n", fc.name);
            ++g_failures;
        }
        const auto got256 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        check_compare(std::string(fc.name) + " " + std::to_string(n_embd) + "x" + std::to_string(n_ff) +
                      " n=" + std::to_string(n) + " NT=256 vs ref",
                      ref, got256, exact_vs_ref);

        // 2) Ungrouped vs grouped bit-exactness check
        if (n > 1) {
            p::poly_moe_fused_set_force_group(0);
            ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero");
            p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
            const auto got_ungrp = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_compare(std::string(fc.name) + " n=" + std::to_string(n) + " grp vs ungrp (0-ULP)",
                          got_ungrp, got256, true);
        }

#if !defined(__HIPCC__)
        // 3) NT=512 vs NT=256 strict 0-ULP bit-exactness
        p::poly_moe_fused_set_nt512(1);
        p::poly_moe_fused_set_force_group(-1);
        ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero");
        p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
        const auto got512 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        check_compare(std::string(fc.name) + " n=" + std::to_string(n) + " NT=512 vs NT=256 (0-ULP)",
                      got256, got512, true);
#endif
        cudaFree(d_ids);
    }

    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(const_cast<void**>(d_table));
    for (void* b : d_blobs) cudaFree(b);
    if (d_gs) cudaFree(d_gs);
    if (d_us) cudaFree(d_us);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_hq_ref);
    cudaFree(d_hq_got);
    cudaFree(d_grp);
    cudaFree(d_g);
    cudaFree(d_out_ref);
    cudaFree(d_out_got);
}

void run_bench(const FormatCase& fc, int n_tok, std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 16;
    const int rr = n_tok * n_used;
    const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
    std::vector<void*> d_blobs(n_expert);
    for (int e = 0; e < n_expert; ++e) {
        auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), wg.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
        d_blobs[static_cast<size_t>(e)] = upload(blob);
    }
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(d_blobs));
    std::vector<int32_t> h_ids(static_cast<size_t>(rr));
    for (int i = 0; i < rr; ++i) h_ids[static_cast<size_t>(i)] = i % n_expert;
    int32_t* d_ids = upload(h_ids);

    std::vector<float> h_x(static_cast<size_t>(n_tok) * n_embd, 0.25f);
    float* d_x = upload(h_x);
    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp = nullptr;
    float *d_g = nullptr, *d_out = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(n_tok) * xq_row), "xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(rr) * hq_row), "hq");
    ck(cudaMalloc(&d_grp, std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes)), "grp");
    ck(cudaMalloc(&d_g, static_cast<size_t>(rr) * 2 * n_ff * sizeof(float)), "g");
    ck(cudaMalloc(&d_out, static_cast<size_t>(rr) * n_embd * sizeof(float)), "out");
    k::native_quantize_q8_1(d_x, d_xq, n_embd, n_tok, st);

    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "ev0");
    ck(cudaEventCreate(&t1), "ev1");
    const int warmup = 20, iters = 100;
    const float inf = std::numeric_limits<float>::infinity();

    auto time_fn = [&](auto&& fn) {
        for (int i = 0; i < warmup; ++i) fn();
        ck(cudaEventRecord(t0, st), "rec0");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(t1, st), "rec1");
        ck(cudaEventSynchronize(t1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
        return (ms * 1000.0f) / static_cast<float>(iters);
    };

    const float us_ref = time_fn([&] {
        void* grp = (n_tok > 1 && rr <= 64) ? d_grp : nullptr;
        if (grp) k::native_mmvq_ids_group(d_ids, rr, grp, st);
        k::MmvqIds gu{d_table, d_ids, 0, d_xq, xq_row, n_used, d_g, static_cast<size_t>(2 * n_ff),
                      true, grp, grp != nullptr};
        k::native_mmvq_ids(fc.gu_type, gu, rr, n_embd, 2 * n_ff, st);
        p::ExpertScales es{nullptr, nullptr, d_ids};
        p::swiglu_clamp_q8_rows(d_g, d_hq, n_ff, rr, inf, st, &es);
        k::MmvqIds dn{d_table, d_ids, gu2, d_hq, hq_row, 1, d_out, static_cast<size_t>(n_embd),
                      true, grp, grp != nullptr};
        k::native_mmvq_ids(fc.d_type, dn, rr, n_ff, n_embd, st);
    });

    p::PolyMoeFusedArgs fa;
    fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
    fa.xq = d_xq; fa.hq = d_hq; fa.out = d_out; fa.grp_buf = d_grp;
    fa.grp_bytes = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    fa.clamp_limit = inf; fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

    p::poly_moe_fused_set_nt512(0);
    const float us_256 = time_fn([&] { p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st); });
    p::poly_moe_fused_set_nt512(1);
    const float us_512 = time_fn([&] { p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st); });
    p::poly_moe_fused_set_nt512(-1);

    std::printf("BENCH %-18s n=%d  ref=%6.1f us  fused256=%6.1f us (%.2fx)  fused512=%6.1f us (%.2fx)\n",
                fc.name, n_tok, us_ref, us_256, us_ref / us_256, us_512, us_ref / us_512);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(const_cast<void**>(d_table));
    for (void* b : d_blobs) cudaFree(b);
    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq); cudaFree(d_grp); cudaFree(d_g); cudaFree(d_out);
}

void test_tiled_default_off() {
    p::poly_moe_fused_set_tiled(-1);
    const char* env = std::getenv("STRATA_POLY_CUDA_MOE_TILED");
    const int parsed = p::parse_cuda_moe_tiled_env(env);
    const bool got_default = p::poly_moe_fused_tiled_enabled();
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    const bool want_default = (parsed >= 0) ? (parsed != 0) : false;
    if (got_default != want_default) {
        std::printf("%-58s got=%d want=%d  FAIL\n", "tiled default-off env check", got_default ? 1 : 0, want_default ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s got=%d (env=%s)  ok\n", "tiled default-off env check", got_default ? 1 : 0, env ? env : "<unset>");
    }
    p::poly_moe_fused_set_tiled(1);
    const bool got_on = p::poly_moe_fused_tiled_enabled();
    p::poly_moe_fused_set_tiled(0);
    const bool got_off = p::poly_moe_fused_tiled_enabled();
    p::poly_moe_fused_set_tiled(-1);
    const bool got_restored = p::poly_moe_fused_tiled_enabled();
    if (!got_on || got_off || got_restored != want_default) {
        std::printf("%-58s on=%d off=%d restored=%d  FAIL\n", "tiled override api (-1/0/1)",
                    got_on ? 1 : 0, got_off ? 1 : 0, got_restored ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s on=1 off=0 restored=%d  ok\n", "tiled override api (-1/0/1)", got_restored ? 1 : 0);
    }
#else
    (void) parsed;
    if (got_default) {
        std::printf("%-58s got=1 want=0 (non-CUDA)  FAIL\n", "tiled default-off non-CUDA check");
        ++g_failures;
    } else {
        std::printf("%-58s got=0 (non-CUDA)  ok\n", "tiled default-off non-CUDA check");
    }
#endif
}

void test_kquant_nt512_default_off() {
    auto chk = [](bool cond, const char* msg) {
        if (!cond) {
            std::printf("%-58s FAIL\n", msg);
            ++g_failures;
        }
    };
    chk(p::parse_cuda_moe_tiled_env(nullptr) == -1, "parse_cuda_moe_tiled_env(nullptr) == -1");
    chk(p::parse_cuda_moe_tiled_env("") == -1, "parse_cuda_moe_tiled_env(\"\") == -1");
    chk(p::parse_cuda_moe_tiled_env("1") == 1, "parse_cuda_moe_tiled_env(\"1\") == 1");
    chk(p::parse_cuda_moe_tiled_env("nt512") == 1, "parse_cuda_moe_tiled_env(\"nt512\") == 1");
    chk(p::parse_cuda_moe_tiled_env("2") == 1, "parse_cuda_moe_tiled_env(\"2\") == 1");
    chk(p::parse_cuda_moe_tiled_env("nont512") == 1, "parse_cuda_moe_tiled_env(\"nont512\") == 1");
    chk(p::parse_cuda_moe_tiled_env("0,nt512") == 0, "parse_cuda_moe_tiled_env(\"0,nt512\") == 0");
    chk(p::parse_cuda_moe_tiled_env("nt512_only") == 0, "parse_cuda_moe_tiled_env(\"nt512_only\") == 0");
    chk(p::parse_cuda_moe_tiled_env("0") == 0, "parse_cuda_moe_tiled_env(\"0\") == 0");

    chk(p::parse_cuda_moe_kquant_nt512_env(nullptr) == -1, "parse_cuda_moe_kquant_nt512_env(nullptr) == -1");
    chk(p::parse_cuda_moe_kquant_nt512_env("") == -1, "parse_cuda_moe_kquant_nt512_env(\"\") == -1");
    chk(p::parse_cuda_moe_kquant_nt512_env("1") == -1, "parse_cuda_moe_kquant_nt512_env(\"1\") == -1");
    chk(p::parse_cuda_moe_kquant_nt512_env("nt512") == 1, "parse_cuda_moe_kquant_nt512_env(\"nt512\") == 1");
    chk(p::parse_cuda_moe_kquant_nt512_env("NT512") == 1, "parse_cuda_moe_kquant_nt512_env(\"NT512\") == 1");
    chk(p::parse_cuda_moe_kquant_nt512_env("2") == 1, "parse_cuda_moe_kquant_nt512_env(\"2\") == 1");
    chk(p::parse_cuda_moe_kquant_nt512_env("0,nt512") == 1, "parse_cuda_moe_kquant_nt512_env(\"0,nt512\") == 1");
    chk(p::parse_cuda_moe_kquant_nt512_env("nt512_only") == 1, "parse_cuda_moe_kquant_nt512_env(\"nt512_only\") == 1");
    chk(p::parse_cuda_moe_kquant_nt512_env("nont512") == 0, "parse_cuda_moe_kquant_nt512_env(\"nont512\") == 0");
    chk(p::parse_cuda_moe_kquant_nt512_env("0") == 0, "parse_cuda_moe_kquant_nt512_env(\"0\") == 0");

    p::poly_moe_fused_set_kquant_nt512(-1);
    const bool got_default = p::poly_moe_fused_kquant_nt512_enabled();
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    const char* env = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_MOE_TILED");
    const int parsed = p::parse_cuda_moe_kquant_nt512_env(env);
    const bool want_default = (parsed >= 0) ? (parsed != 0) : false;
    if (got_default != want_default) {
        std::printf("%-58s got=%d want=%d  FAIL\n", "kquant_nt512 default-off env check",
                    got_default ? 1 : 0, want_default ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s got=%d (env=%s)  ok\n", "kquant_nt512 default-off env check",
                    got_default ? 1 : 0, env ? env : "<unset>");
    }
    p::poly_moe_fused_set_kquant_nt512(1);
    const bool got_on = p::poly_moe_fused_kquant_nt512_enabled();
    p::poly_moe_fused_set_kquant_nt512(0);
    const bool got_off = p::poly_moe_fused_kquant_nt512_enabled();
    p::poly_moe_fused_set_kquant_nt512(-1);
    const bool got_restored = p::poly_moe_fused_kquant_nt512_enabled();
    if (!got_on || got_off || got_restored != want_default) {
        std::printf("%-58s on=%d off=%d restored=%d  FAIL\n", "kquant_nt512 override api (-1/0/1)",
                    got_on ? 1 : 0, got_off ? 1 : 0, got_restored ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s on=1 off=0 restored=%d  ok\n", "kquant_nt512 override api (-1/0/1)",
                    got_restored ? 1 : 0);
    }
#else
    p::poly_moe_fused_set_kquant_nt512(1);
    const bool got_forced = p::poly_moe_fused_kquant_nt512_enabled();
    p::poly_moe_fused_set_kquant_nt512(-1);
    if (got_default || got_forced) {
        std::printf("%-58s default=%d forced=%d want=0 (non-CUDA)  FAIL\n",
                    "kquant_nt512 default-off non-CUDA check", got_default ? 1 : 0, got_forced ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s got=0 (non-CUDA)  ok\n", "kquant_nt512 default-off non-CUDA check");
    }
#endif
}

void test_q3_opt_default_off() {
    p::poly_moe_fused_set_q3_opt(-1);
    const char* env = std::getenv("STRATA_POLY_CUDA_MOE_Q3_OPT");
    const bool env_is_one = (env != nullptr && std::strcmp(env, "1") == 0);
    const bool got_default = p::poly_moe_fused_q3_opt_enabled();
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    const bool want_default = env_is_one;
    if (got_default != want_default) {
        std::printf("%-58s got=%d want=%d  FAIL\n", "q3_opt default-off env check",
                    got_default ? 1 : 0, want_default ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s got=%d (env=%s)  ok\n", "q3_opt default-off env check",
                    got_default ? 1 : 0, env ? env : "<unset>");
    }
    p::poly_moe_fused_set_q3_opt(1);
    const bool got_on = p::poly_moe_fused_q3_opt_enabled();
    p::poly_moe_fused_set_q3_opt(0);
    const bool got_off = p::poly_moe_fused_q3_opt_enabled();
    p::poly_moe_fused_set_q3_opt(-1);
    const bool got_restored = p::poly_moe_fused_q3_opt_enabled();
    if (!got_on || got_off || got_restored != want_default) {
        std::printf("%-58s on=%d off=%d restored=%d  FAIL\n", "q3_opt override api (-1/0/1)",
                    got_on ? 1 : 0, got_off ? 1 : 0, got_restored ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s on=1 off=0 restored=%d  ok\n", "q3_opt override api (-1/0/1)", got_restored ? 1 : 0);
    }
#else
    (void) env_is_one;
    p::poly_moe_fused_set_q3_opt(1);
    const bool got_on = p::poly_moe_fused_q3_opt_enabled();
    p::poly_moe_fused_set_q3_opt(-1);
    if (got_default || got_on) {
        std::printf("%-58s got=%d/%d want=0 (non-CUDA)  FAIL\n", "q3_opt default-off non-CUDA check",
                    got_default ? 1 : 0, got_on ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s got=0 (non-CUDA)  ok\n", "q3_opt default-off non-CUDA check");
    }
#endif
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
void verify_tiled_groups(const std::string& label, const void* d_grp, const std::vector<int32_t>& h_ids,
                         int n_used, int tile_cn) {
    const int rr = static_cast<int>(h_ids.size());
    p::PolyMoeGroups hg{};
    ck(cudaDeviceSynchronize(), "sync grp");
    ck(cudaMemcpy(&hg, d_grp, sizeof(hg), cudaMemcpyDeviceToHost), "d2h grp");

    // Compute per-expert total counts to verify exact n_groups and hot-first 2-bucket ordering.
    std::vector<int32_t> sorted_ids = h_ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());
    int expected_n_groups = 0;
    for (size_t i = 0; i < sorted_ids.size(); ) {
        size_t j = i + 1;
        while (j < sorted_ids.size() && sorted_ids[j] == sorted_ids[i]) ++j;
        const int c = static_cast<int>(j - i);
        expected_n_groups += (c >= tile_cn) ? ((c + tile_cn - 1) / tile_cn) : 1;
        i = j;
    }
    auto expert_count = [&](int32_t e) -> int {
        auto range = std::equal_range(sorted_ids.begin(), sorted_ids.end(), e);
        return static_cast<int>(range.second - range.first);
    };

    bool ok = true;
    const char* err = "";
    if (hg.n_groups != expected_n_groups) {
        ok = false;
        err = "n_groups != expected_n_groups";
    } else if (hg.n_groups < 1 || hg.n_groups > rr) {
        ok = false;
        err = "n_groups out of range";
    } else if (hg.grp_start[0] != 0 || static_cast<int>(hg.grp_start[hg.n_groups]) != rr) {
        ok = false;
        err = "grp_start endpoints mismatch";
    }

    std::vector<uint8_t> seen(static_cast<size_t>(rr), 0);
    bool seen_cold = false;
    if (ok) {
        for (int g = 0; g < hg.n_groups; ++g) {
            const int s0 = static_cast<int>(hg.grp_start[g]);
            const int s1 = static_cast<int>(hg.grp_start[g + 1]);
            const int len = s1 - s0;
            if (len < 1 || len > tile_cn || s0 < 0 || s1 > rr) {
                ok = false;
                err = "tile len out of [1, TILE_CN]";
                break;
            }
            const int32_t exp_id = hg.grp_expert[g];
            const int tot_c = expert_count(exp_id);
            if (tot_c >= tile_cn) {
                if (seen_cold) {
                    ok = false;
                    err = "hot expert appeared after cold expert";
                    break;
                }
            } else {
                seen_cold = true;
            }
            for (int pos = s0; pos < s1; ++pos) {
                const int slot = static_cast<int>(hg.ent_slot[pos]);
                const int tok = static_cast<int>(hg.ent_tok[pos]);
                if (slot < 0 || slot >= rr || seen[static_cast<size_t>(slot)] != 0) {
                    ok = false;
                    err = "duplicate or OOB ent_slot";
                    break;
                }
                if (tok != slot / n_used || h_ids[static_cast<size_t>(slot)] != exp_id) {
                    ok = false;
                    err = "ent_tok or expert mismatch";
                    break;
                }
                seen[static_cast<size_t>(slot)] = 1;
            }
            if (!ok) break;
        }
    }
    if (ok) {
        for (int i = 0; i < rr; ++i) {
            if (seen[static_cast<size_t>(i)] == 0) {
                ok = false;
                err = "missing slot";
                break;
            }
        }
    }
    if (!ok) {
        std::printf("%-58s grp_invariants(%s, ng=%d, exp=%d)  FAIL\n",
                    label.c_str(), err, hg.n_groups, expected_n_groups);
        ++g_failures;
    }
}

std::vector<int32_t> make_uniform_ids(int n_tok, int n_used, int n_expert) {
    const int rr = n_tok * n_used;
    std::vector<int32_t> ids(static_cast<size_t>(rr));
    for (int t = 0; t < n_tok; ++t) {
        for (int u = 0; u < n_used; ++u) {
            // Spread across all 16 warps in [0, n_expert) with realistic moderate reuse.
            ids[static_cast<size_t>(t * n_used + u)] = static_cast<int32_t>(((t * 11 + u * 63 + 5) % n_expert));
        }
    }
    return ids;
}

std::vector<int32_t> make_skew_ids(int n_tok, int n_used, std::mt19937& rng) {
    const int rr = n_tok * n_used;
    // Reserved boundary expert IDs spanning warps 0..15 with exact target counts {64, 61, 17, 9, 8, 7, 5, 4, 3, 1}.
    constexpr int32_t kSentinels[10] = {0, 31, 32, 127, 255, 256, 383, 447, 510, 511};
    auto is_sentinel = [&](int32_t e) {
        for (int32_t s : kSentinels) {
            if (e == s) return true;
        }
        return false;
    };
    std::vector<int32_t> fillers;
    fillers.reserve(502);
    for (int32_t e = 0; e < 512; ++e) {
        if (!is_sentinel(e)) fillers.push_back(e);
    }

    std::vector<int32_t> ids(static_cast<size_t>(rr), 0);
    // Assign u=2 segments for mixed exact counts: 17, 9, 8, 7, 5, 4, 3, 1 (total 54 tokens).
    constexpr int kSegCounts[8] = {17, 9, 8, 7, 5, 4, 3, 1};
    constexpr int32_t kSegExperts[8] = {32, 127, 255, 256, 383, 447, 510, 511};
    std::vector<int32_t> u2_map(static_cast<size_t>(n_tok), -1);
    int cur = 0;
    for (int s = 0; s < 8 && cur < n_tok; ++s) {
        const int take = std::min(kSegCounts[s], n_tok - cur);
        for (int k = 0; k < take; ++k) u2_map[static_cast<size_t>(cur++)] = kSegExperts[s];
    }

    for (int t = 0; t < n_tok; ++t) {
        int32_t* row = ids.data() + static_cast<size_t>(t) * n_used;
        for (int u = 0; u < n_used; ++u) {
            if (u == 0) {
                row[u] = 0;  // cnt = n_tok (64 at n_tok=64)
            } else if (u == 1 && (n_tok == 64 ? t < 61 : t < std::max(1, n_tok - 1))) {
                row[u] = 31;  // cnt = 61 at n_tok=64
            } else if (u == 2 && u2_map[static_cast<size_t>(t)] >= 0) {
                row[u] = u2_map[static_cast<size_t>(t)];
            } else {
                row[u] = fillers[static_cast<size_t>((t * 7 + u) % static_cast<int>(fillers.size()))];
            }
        }
        std::shuffle(row, row + n_used, rng);
    }
    return ids;
}

void run_tiled_parity_suite(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 512, n_pool = 32;
    const int max_n = 64;
    const int max_rr = max_n * n_used;
    const float inf = std::numeric_limits<float>::infinity();
    const int kNs[] = {1, 2, 4, 8, 16, 24, 32, 48, 64};
    const FormatCase kFmts[] = {
        {12, 14, "Q4_K+Q6_K"},
        {13, 13, "Q5_K+Q5_K"},
        {8,  8,  "Q8_0+Q8_0"},
        {21, 21, "IQ3_S+IQ3_S"},
    };

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_tiled = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "tiled xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "tiled hq");
    ck(cudaMalloc(&d_grp_ref, grp_cap), "tiled grp_ref");
    ck(cudaMalloc(&d_grp_tiled, grp_cap), "tiled grp_tiled");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "tiled out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "tiled out_got");
    ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "tiled ids");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);

    for (const FormatCase& fc : kFmts) {
        const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
        const size_t gu2 = 2 * gu_bytes;
        const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
        std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
        for (int b = 0; b < n_pool; ++b) {
            auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
            std::vector<uint8_t> blob(gu2 + d_bytes);
            std::memcpy(blob.data(), wg.data(), gu_bytes);
            std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
            std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
            d_blobs[static_cast<size_t>(b)] = upload(blob);
        }
        std::vector<void*> h_table(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
        const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

        auto run_one = [&](int n_tok, const std::string& dist_name, const std::vector<int32_t>& h_ids, int nt512_mode) {
            const int rr = n_tok * n_used;
            ck(cudaMemcpyAsync(d_ids, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "h2d ids");
            p::PolyMoeFusedArgs fa;
            fa.table = d_table;
            fa.ids = d_ids;
            fa.up_off = gu_bytes;
            fa.down_off = gu2;
            fa.xq = d_xq;
            fa.hq = d_hq;
            fa.grp_bytes = grp_cap;
            fa.clamp_limit = inf;
            fa.n_tok = n_tok;
            fa.n_used = n_used;
            fa.n_embd = n_embd;
            fa.n_ff = n_ff;

            p::poly_moe_fused_set_nt512(nt512_mode);
            p::poly_moe_fused_set_force_group(-1);

            // Reference: tiled = 0
            p::poly_moe_fused_set_tiled(0);
            fa.out = d_out_ref;
            fa.grp_buf = d_grp_ref;
            ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero ref");
            if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
                std::fprintf(stderr, "poly_moe_fused_run(tiled=0) returned false for %s\n", fc.name);
                ++g_failures;
                return;
            }
            const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

            // Candidate: tiled = 1
            p::poly_moe_fused_set_tiled(1);
            fa.out = d_out_got;
            fa.grp_buf = d_grp_tiled;
            ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero got");
            if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
                std::fprintf(stderr, "poly_moe_fused_run(tiled=1) returned false for %s\n", fc.name);
                ++g_failures;
                return;
            }
            const auto got = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            const std::string tag = std::string("TILED ") + fc.name + " n=" + std::to_string(n_tok) + " " + dist_name +
                                    (nt512_mode == 0 ? " nt256" : (nt512_mode == 1 ? " nt512" : ""));
            check_compare(tag, ref, got, true);
            if (n_tok > 1) verify_tiled_groups(tag, d_grp_tiled, h_ids, n_used, n_tok <= 16 ? 4 : 8);
        };

        for (int n_tok : kNs) {
            run_one(n_tok, "unif", make_uniform_ids(n_tok, n_used, n_expert), -1);
            const auto skew = make_skew_ids(n_tok, n_used, rng);
            run_one(n_tok, "skew", skew, -1);
            if (n_tok == 16 || n_tok == 32 || n_tok == 64) {
                run_one(n_tok, "skew", skew, 0);
            }
            if (n_tok == 32 || n_tok == 64) {
                run_one(n_tok, "skew", skew, 1);
            }
        }

        // Edge cases on Q4_K+Q6_K: all-512 unique cold experts, all-512 single expert, and caller-provided grp_ready=true.
        if (fc.gu_type == 12 && fc.d_type == 14) {
            std::vector<int32_t> all_cold(static_cast<size_t>(max_rr));
            for (int i = 0; i < max_rr; ++i) all_cold[static_cast<size_t>(i)] = i;
            run_one(64, "all512_cold", all_cold, -1);

            std::vector<int32_t> single_hot(static_cast<size_t>(max_rr), 42);
            run_one(64, "all512_1exp", single_hot, -1);

            // Verify a.grp_ready == true preserves caller PolyMoeGroups and stays 0-ULP bit-exact under tiled=1.
            const auto skew64 = make_skew_ids(64, n_used, rng);
            ck(cudaMemcpyAsync(d_ids, skew64.data(), static_cast<size_t>(max_rr) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st),
               "h2d grp_ready");
            p::poly_moe_group_run(d_ids, max_rr, n_used, d_grp_ref, st);
            p::PolyMoeGroups before_grp{};
            ck(cudaDeviceSynchronize(), "sync before grp_ready");
            ck(cudaMemcpy(&before_grp, d_grp_ref, sizeof(before_grp), cudaMemcpyDeviceToHost), "d2h before grp_ready");

            p::PolyMoeFusedArgs fa;
            fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
            fa.xq = d_xq; fa.hq = d_hq; fa.grp_buf = d_grp_ref; fa.grp_bytes = grp_cap; fa.grp_ready = true;
            fa.clamp_limit = inf; fa.n_tok = 64; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

            p::poly_moe_fused_set_nt512(-1);
            p::poly_moe_fused_set_force_group(-1);
            p::poly_moe_fused_set_tiled(0);
            fa.out = d_out_ref;
            ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(max_rr) * n_embd * sizeof(float), st), "zero gr0");
            p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
            const auto ref_gr = download(d_out_ref, static_cast<size_t>(max_rr) * n_embd);

            p::poly_moe_fused_set_tiled(1);
            fa.out = d_out_got;
            ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(max_rr) * n_embd * sizeof(float), st), "zero gr1");
            p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
            const auto got_gr = download(d_out_got, static_cast<size_t>(max_rr) * n_embd);

            p::PolyMoeGroups after_grp{};
            ck(cudaMemcpy(&after_grp, d_grp_ref, sizeof(after_grp), cudaMemcpyDeviceToHost), "d2h after grp_ready");
            const bool unchanged = (std::memcmp(&before_grp, &after_grp, sizeof(before_grp)) == 0);
            if (!unchanged) {
                std::printf("%-58s grp_buf overwritten!  FAIL\n", "TILED Q4_K+Q6_K n=64 grp_ready preserve");
                ++g_failures;
            } else {
                std::printf("%-58s unchanged  ok\n", "TILED Q4_K+Q6_K n=64 grp_ready preserve");
            }
            check_compare("TILED Q4_K+Q6_K n=64 grp_ready (0-ULP)", ref_gr, got_gr, true);
        }

        cudaFree(const_cast<void**>(d_table));
        for (void* b : d_blobs) cudaFree(b);
    }

    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_grp_ref); cudaFree(d_grp_tiled);
    cudaFree(d_out_ref); cudaFree(d_out_got); cudaFree(d_ids);
}

void run_tiled_hostile_600_test(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 600, n_pool = 32;
    const int max_n = 64;
    const int max_rr = max_n * n_used;
    const float inf = std::numeric_limits<float>::infinity();
    const FormatCase kFmts[] = {
        {12, 14, "Q4_K+Q6_K"},
        {8,  8,  "Q8_0+Q8_0"},
    };

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_tiled = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "oob xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "oob hq");
    ck(cudaMalloc(&d_grp_ref, grp_cap), "oob grp_ref");
    ck(cudaMalloc(&d_grp_tiled, grp_cap), "oob grp_tiled");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "oob out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "oob out_got");
    ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "oob ids");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);

    for (const FormatCase& fc : kFmts) {
        const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
        const size_t gu2 = 2 * gu_bytes;
        const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
        std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
        for (int b = 0; b < n_pool; ++b) {
            auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
            std::vector<uint8_t> blob(gu2 + d_bytes);
            std::memcpy(blob.data(), wg.data(), gu_bytes);
            std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
            std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
            d_blobs[static_cast<size_t>(b)] = upload(blob);
        }
        std::vector<void*> h_table(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
        const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

        auto test_oob = [&](int n_tok, const std::string& name, const std::vector<int32_t>& h_ids) {
            const int rr = n_tok * n_used;
            ck(cudaMemcpyAsync(d_ids, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st),
               "h2d oob");
            p::PolyMoeFusedArgs fa;
            fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
            fa.xq = d_xq; fa.hq = d_hq; fa.grp_bytes = grp_cap; fa.clamp_limit = inf;
            fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

            p::poly_moe_fused_set_nt512(-1);
            p::poly_moe_fused_set_force_group(-1);
            p::poly_moe_fused_set_tiled(0);
            fa.out = d_out_ref; fa.grp_buf = d_grp_ref;
            ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero oob0");
            p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
            const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

            p::poly_moe_fused_set_tiled(1);
            fa.out = d_out_got; fa.grp_buf = d_grp_tiled;
            ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero oob1");
            p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
            const auto got = download(d_out_got, static_cast<size_t>(rr) * n_embd);

            const std::string tag = std::string("OOB600 ") + fc.name + " n=" + std::to_string(n_tok) + " " + name;
            check_compare(tag, ref, got, true);
            verify_tiled_groups(tag, d_grp_tiled, h_ids, n_used, n_tok <= 16 ? 4 : 8);
        };

        for (int n_tok : {16, 64}) {
            const int rr = n_tok * n_used;
            // Pattern A: hot & cold experts both < 512 and >= 512 (up to 599).
            std::vector<int32_t> mixed(static_cast<size_t>(rr));
            for (int t = 0; t < n_tok; ++t) {
                mixed[static_cast<size_t>(t * n_used + 0)] = 599;               // hot OOB (cnt=n_tok)
                mixed[static_cast<size_t>(t * n_used + 1)] = (t < 17) ? 512 : 550;  // hot OOB boundary 512 + 550
                mixed[static_cast<size_t>(t * n_used + 2)] = (t < 9) ? 0 : (513 + (t % 80));
                for (int u = 3; u < n_used; ++u) {
                    mixed[static_cast<size_t>(t * n_used + u)] = (t * 13 + u * 71) % n_expert;
                }
            }
            test_oob(n_tok, "mixed_hot_oob", mixed);

            // Pattern B: single boundary ID == 512 at the very last slot (all other slots < 512).
            auto single_oob = make_skew_ids(n_tok, n_used, rng);
            single_oob[static_cast<size_t>(rr - 1)] = 512;
            test_oob(n_tok, "single_512_tail", single_oob);
        }

        cudaFree(const_cast<void**>(d_table));
        for (void* b : d_blobs) cudaFree(b);
    }

    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_grp_ref); cudaFree(d_grp_tiled);
    cudaFree(d_out_ref); cudaFree(d_out_got); cudaFree(d_ids);
}

void run_tiled_cuda_graph_test(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 600, n_pool = 32;
    const int max_n = 64;
    const int max_rr = max_n * n_used;
    const float inf = std::numeric_limits<float>::infinity();
    const FormatCase kFmts[] = {
        {12, 14, "Q4_K+Q6_K"},
        {8,  8,  "Q8_0+Q8_0"},
    };

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_graph = nullptr;
    float *d_out_ref = nullptr, *d_out_graph = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "graph xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "graph hq");
    ck(cudaMalloc(&d_grp_ref, grp_cap), "graph grp_ref");
    ck(cudaMalloc(&d_grp_graph, grp_cap), "graph grp_graph");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "graph out_ref");
    ck(cudaMalloc(&d_out_graph, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "graph out_graph");
    ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "graph ids");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);

    for (const FormatCase& fc : kFmts) {
        const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
        const size_t gu2 = 2 * gu_bytes;
        const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
        std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
        for (int b = 0; b < n_pool; ++b) {
            auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
            std::vector<uint8_t> blob(gu2 + d_bytes);
            std::memcpy(blob.data(), wg.data(), gu_bytes);
            std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
            std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
            d_blobs[static_cast<size_t>(b)] = upload(blob);
        }
        std::vector<void*> h_table(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
        const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

        for (int n_tok : {16, 64}) {
            const int rr = n_tok * n_used;
            // Build 4 distinct replay routing patterns (uniform, extreme skew, all-unique cold, hostile >=512 OOB).
            std::vector<std::vector<int32_t>> replays;
            replays.push_back(make_uniform_ids(n_tok, n_used, 512));
            replays.push_back(make_skew_ids(n_tok, n_used, rng));
            {
                std::vector<int32_t> uniq(static_cast<size_t>(rr));
                for (int i = 0; i < rr; ++i) uniq[static_cast<size_t>(i)] = i;
                replays.push_back(std::move(uniq));
            }
            {
                std::vector<int32_t> oob(static_cast<size_t>(rr));
                for (int t = 0; t < n_tok; ++t) {
                    oob[static_cast<size_t>(t * n_used + 0)] = 599;
                    oob[static_cast<size_t>(t * n_used + 1)] = 512;
                    for (int u = 2; u < n_used; ++u) oob[static_cast<size_t>(t * n_used + u)] = (t * 17 + u * 53) % n_expert;
                }
                replays.push_back(std::move(oob));
            }

            // Seed d_ids before capture.
            ck(cudaMemcpyAsync(d_ids, replays[0].data(), static_cast<size_t>(rr) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st),
               "seed capture ids");
            ck(cudaStreamSynchronize(st), "sync pre-capture");

            p::PolyMoeFusedArgs fa;
            fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
            fa.xq = d_xq; fa.hq = d_hq; fa.out = d_out_graph; fa.grp_buf = d_grp_graph;
            fa.grp_bytes = grp_cap; fa.clamp_limit = inf;
            fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

            p::poly_moe_fused_set_nt512(-1);
            p::poly_moe_fused_set_force_group(-1);
            p::poly_moe_fused_set_tiled(1);

            // Capture once into CUDA Graph.
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
            const bool cap_ok = p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
            ck(cudaStreamEndCapture(st, &graph), "end capture");
            if (!cap_ok) {
                std::fprintf(stderr, "poly_moe_fused_run returned false during capture\n");
                ++g_failures;
                if (graph) cudaGraphDestroy(graph);
                continue;
            }
            ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph instantiate");

            // Replay all 4 distinct routing patterns with zero recapture via async H2D d_ids updates.
            const char* kReplayNames[4] = {"unif", "skew", "all_cold", "oob600"};
            for (size_t r = 0; r < replays.size(); ++r) {
                ck(cudaMemsetAsync(d_out_graph, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero g_out");
                ck(cudaMemcpyAsync(d_ids, replays[r].data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st),
                   "async h2d replay ids");
                ck(cudaGraphLaunch(exec, st), "graph launch");
                const auto got = download(d_out_graph, static_cast<size_t>(rr) * n_embd);

                // Eager tiled=0 reference on the same d_ids.
                p::poly_moe_fused_set_tiled(0);
                p::PolyMoeFusedArgs fa_ref = fa;
                fa_ref.out = d_out_ref;
                fa_ref.grp_buf = d_grp_ref;
                ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero r_out");
                p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa_ref, st);
                const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);
                p::poly_moe_fused_set_tiled(1);

                const std::string tag = std::string("GRAPH ") + fc.name + " n=" + std::to_string(n_tok) +
                                        " replay" + std::to_string(r) + "(" + kReplayNames[r] + ")";
                check_compare(tag, ref, got, true);
            }

            ck(cudaGraphExecDestroy(exec), "destroy exec");
            ck(cudaGraphDestroy(graph), "destroy graph");
        }

        cudaFree(const_cast<void**>(d_table));
        for (void* b : d_blobs) cudaFree(b);
    }

    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_grp_ref); cudaFree(d_grp_graph);
    cudaFree(d_out_ref); cudaFree(d_out_graph); cudaFree(d_ids);
}

// Verify n_embd=4096 (where chunk_nt=8 would exceed 32 KiB dynamic SMEM) falls back cleanly to TILE_CN=4 / MAX_CN=4
// with 0-ULP parity and CUDA Graph capture safety.
void run_tiled_wide4096_test(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 4096, n_ff = 512, n_tok = 32, n_used = 8, n_expert = 512, n_pool = 16;
    const int rr = n_tok * n_used;
    const float inf = std::numeric_limits<float>::infinity();
    const FormatCase fc{12, 14, "Q4_K+Q6_K"};

    const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
    std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
    for (int b = 0; b < n_pool; ++b) {
        auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), wg.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
        d_blobs[static_cast<size_t>(b)] = upload(blob);
    }
    std::vector<void*> h_table(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(n_tok) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const auto h_ids = make_skew_ids(n_tok, n_used, rng);
    int32_t* d_ids = upload(h_ids);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_tiled = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(n_tok) * xq_row), "w4096 xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(rr) * hq_row), "w4096 hq");
    ck(cudaMalloc(&d_grp_ref, grp_cap), "w4096 grp_ref");
    ck(cudaMalloc(&d_grp_tiled, grp_cap), "w4096 grp_tiled");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(rr) * n_embd * sizeof(float)), "w4096 out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(rr) * n_embd * sizeof(float)), "w4096 out_got");
    quantize_q8_1_rows(d_x, d_xq, n_embd, n_tok, xq_row, st);

    p::PolyMoeFusedArgs fa;
    fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
    fa.xq = d_xq; fa.hq = d_hq; fa.grp_bytes = grp_cap; fa.clamp_limit = inf;
    fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);

    p::poly_moe_fused_set_tiled(0);
    fa.out = d_out_ref; fa.grp_buf = d_grp_ref;
    ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "w4096 zero ref");
    p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
    const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

    p::poly_moe_fused_set_tiled(1);
    fa.out = d_out_got; fa.grp_buf = d_grp_tiled;
    ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "w4096 zero got");
    p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
    const auto got = download(d_out_got, static_cast<size_t>(rr) * n_embd);
    check_compare("TILED Q4_K+Q6_K 4096x512 n=32 skew (tile4 cap)", ref, got, true);
    verify_tiled_groups("TILED Q4_K+Q6_K 4096x512 n=32 skew (tile4 cap)", d_grp_tiled, h_ids, n_used, 4);

    // Also verify CUDA Graph capture + replay succeeds cleanly at n_embd=4096.
    ck(cudaStreamSynchronize(st), "w4096 sync pre-capture");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "w4096 begin capture");
    p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
    ck(cudaStreamEndCapture(st, &graph), "w4096 end capture");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "w4096 instantiate");
    ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "w4096 zero graph");
    ck(cudaGraphLaunch(exec, st), "w4096 launch");
    const auto got_g = download(d_out_got, static_cast<size_t>(rr) * n_embd);
    check_compare("GRAPH Q4_K+Q6_K 4096x512 n=32 skew (tile4 cap)", ref, got_g, true);
    ck(cudaGraphExecDestroy(exec), "w4096 destroy exec");
    ck(cudaGraphDestroy(graph), "w4096 destroy graph");

    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(const_cast<void**>(d_table));
    for (void* b : d_blobs) cudaFree(b);
    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_grp_ref); cudaFree(d_grp_tiled); cudaFree(d_out_ref); cudaFree(d_out_got);
}

// Verify max-SMEM 8 KiB sgrid format (IQ2_S = 22) at n_embd=3584, n_ff=512, n_tok=32:
// exercises use_tile8=true / MAX_CN=8 with sh_gu=32,256 B + res[8][64]=2,048 B + sgrid=8,192 B = 42,496 B < 48 KiB.
void run_tiled_max_smem_sgrid_test(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 3584, n_ff = 512, n_tok = 32, n_used = 8, n_expert = 512, n_pool = 16;
    const int rr = n_tok * n_used;
    const float inf = std::numeric_limits<float>::infinity();
    const FormatCase fc{22, 22, "IQ2_S+IQ2_S"};

    const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
    std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
    for (int b = 0; b < n_pool; ++b) {
        auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), wg.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
        d_blobs[static_cast<size_t>(b)] = upload(blob);
    }
    std::vector<void*> h_table(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(n_tok) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const auto h_ids = make_skew_ids(n_tok, n_used, rng);
    int32_t* d_ids = upload(h_ids);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_tiled = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(n_tok) * xq_row), "sgrid xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(rr) * hq_row), "sgrid hq");
    ck(cudaMalloc(&d_grp_ref, grp_cap), "sgrid grp_ref");
    ck(cudaMalloc(&d_grp_tiled, grp_cap), "sgrid grp_tiled");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(rr) * n_embd * sizeof(float)), "sgrid out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(rr) * n_embd * sizeof(float)), "sgrid out_got");
    quantize_q8_1_rows(d_x, d_xq, n_embd, n_tok, xq_row, st);

    p::PolyMoeFusedArgs fa;
    fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
    fa.xq = d_xq; fa.hq = d_hq; fa.grp_bytes = grp_cap; fa.clamp_limit = inf;
    fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

    p::poly_moe_fused_set_force_group(-1);
    for (int nt_mode : {0, 1}) {
        p::poly_moe_fused_set_nt512(nt_mode);
        p::poly_moe_fused_set_tiled(0);
        fa.out = d_out_ref; fa.grp_buf = d_grp_ref;
        ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "sgrid zero ref");
        p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
        const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

        p::poly_moe_fused_set_tiled(1);
        fa.out = d_out_got; fa.grp_buf = d_grp_tiled;
        ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "sgrid zero got");
        p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
        const auto got = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        const std::string tag = std::string("TILED IQ2_S 3584x512 n=32 skew (tile8 ") +
                                (nt_mode == 1 ? "nt512)" : "nt256)");
        check_compare(tag, ref, got, true);
        verify_tiled_groups(tag, d_grp_tiled, h_ids, n_used, 8);
    }

    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(const_cast<void**>(d_table));
    for (void* b : d_blobs) cudaFree(b);
    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_grp_ref); cudaFree(d_grp_tiled); cudaFree(d_out_ref); cudaFree(d_out_got);
}

void run_q3_opt_parity_suite(std::mt19937& rng, cudaStream_t st) {
    const float inf = std::numeric_limits<float>::infinity();
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    const std::vector<FormatCase> kFmts = {
        {11, 11, "Q3_K"},
        {18, 18, "IQ3_XXS"},
        {21, 21, "IQ3_S"},
        {23, 23, "IQ4_XS"},
        {12, 12, "Q4_K"},
        {14, 14, "Q6_K"},
        {8,  8,  "Q8_0"},
        {17, 11, "IQ2_XS+Q3_K"},
    };

    auto run_shape = [&](int n_embd, int n_ff, int n_pool, const std::vector<int>& ns,
                         const std::vector<FormatCase>& fmts) {
        const int n_used = 8, n_expert = 512;
        const int max_n = *std::max_element(ns.begin(), ns.end());
        const int max_rr = max_n * n_used;

        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
        for (float& v : h_x) v = nd(rng);
        float* d_x = upload(h_x);

        const size_t xq_row = k::native_q8_1_bytes(n_embd);
        const size_t hq_row = k::native_q8_1_bytes(n_ff);
        void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_got = nullptr;
        float *d_out_ref = nullptr, *d_out_got = nullptr;
        int32_t* d_ids = nullptr;
        ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "q3 xq");
        ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "q3 hq");
        ck(cudaMalloc(&d_grp_ref, grp_cap), "q3 grp_ref");
        ck(cudaMalloc(&d_grp_got, grp_cap), "q3 grp_got");
        ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "q3 out_ref");
        ck(cudaMalloc(&d_out_got, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "q3 out_got");
        ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "q3 ids");
        quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);

        for (const FormatCase& fc : fmts) {
            const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
            const size_t gu2 = 2 * gu_bytes;
            const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
            std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
            for (int b = 0; b < n_pool; ++b) {
                auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
                auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
                auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
                std::vector<uint8_t> blob(gu2 + d_bytes);
                std::memcpy(blob.data(), wg.data(), gu_bytes);
                std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
                std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
                d_blobs[static_cast<size_t>(b)] = upload(blob);
            }
            std::vector<void*> h_table(static_cast<size_t>(n_expert));
            for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
            const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

            for (int n_tok : ns) {
                const int rr = n_tok * n_used;
                const auto h_ids = (n_tok >= 16) ? make_skew_ids(n_tok, n_used, rng)
                                                 : make_uniform_ids(n_tok, n_used, std::min(16, n_expert));
                ck(cudaMemcpyAsync(d_ids, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st),
                   "q3 h2d ids");

                p::PolyMoeFusedArgs fa;
                fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
                fa.xq = d_xq; fa.hq = d_hq; fa.grp_bytes = grp_cap; fa.clamp_limit = inf;
                fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

                for (int tiled_mode : {0, 1}) {
                    p::poly_moe_fused_set_force_group(-1);
                    p::poly_moe_fused_set_tiled(tiled_mode);
                    p::poly_moe_fused_set_q3_opt(0);
                    p::poly_moe_fused_set_nt512(-1);
                    fa.out = d_out_ref; fa.grp_buf = d_grp_ref;
                    ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "q3 zero ref");
                    if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
                        std::fprintf(stderr, "poly_moe_fused_run(q3_opt=0) failed for %s %dx%d n=%d\n",
                                     fc.name, n_embd, n_ff, n_tok);
                        ++g_failures;
                        continue;
                    }
                    const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

                    bool all_ok = true;
                    size_t worst_bit_diff = 0;
                    double worst_abs = 0.0;
                    p::poly_moe_fused_set_q3_opt(1);
                    for (int nt_mode : {0, 1, -1}) {
                        p::poly_moe_fused_set_nt512(nt_mode);
                        fa.out = d_out_got; fa.grp_buf = d_grp_got;
                        ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st),
                           "q3 zero got");
                        if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
                            std::fprintf(stderr, "poly_moe_fused_run(q3_opt=1, nt=%d) failed for %s\n",
                                         nt_mode, fc.name);
                            ++g_failures;
                            all_ok = false;
                            continue;
                        }
                        const auto got = download(d_out_got, static_cast<size_t>(rr) * n_embd);
                        size_t bit_diff = 0, non_finite = 0;
                        double max_abs = 0.0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
                                ++non_finite;
                                continue;
                            }
                            if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++bit_diff;
                            max_abs = std::max(max_abs, std::fabs(static_cast<double>(ref[i]) -
                                                                  static_cast<double>(got[i])));
                        }
                        worst_bit_diff = std::max(worst_bit_diff, bit_diff);
                        worst_abs = std::max(worst_abs, max_abs);
                        if (bit_diff > 0 || non_finite > 0) {
                            all_ok = false;
                            const std::string ftag = std::string("Q3OPT ") + fc.name + " " +
                                                     std::to_string(n_embd) + "x" + std::to_string(n_ff) +
                                                     " n=" + std::to_string(n_tok) +
                                                     " t=" + std::to_string(tiled_mode) +
                                                     " nt=" + std::to_string(nt_mode);
                            check_compare(ftag, ref, got, true);
                        }
                    }
                    if (all_ok) {
                        const std::string tag = std::string("Q3OPT ") + fc.name + " " +
                                                std::to_string(n_embd) + "x" + std::to_string(n_ff) +
                                                " n=" + std::to_string(n_tok) +
                                                " tiled=" + std::to_string(tiled_mode) + " nt={0,1,-1}";
                        std::printf("%-58s bit_diff=%-6zu max_abs=%.3e (0-ULP)  ok\n",
                                    tag.c_str(), worst_bit_diff, worst_abs);
                    }
                }
            }

            cudaFree(const_cast<void**>(d_table));
            for (void* b : d_blobs) cudaFree(b);
        }

        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
        cudaFree(d_grp_ref); cudaFree(d_grp_got);
        cudaFree(d_out_ref); cudaFree(d_out_got); cudaFree(d_ids);
    };

    // Standard 2048x512 full matrix across all Q3 target formats + Q4_K/Q6_K/Q8_0 + mixed IQ2_XS+Q3_K
    // (including n=12 untiled SM89 threshold boundary).
    run_shape(2048, 512, 16, {1, 2, 4, 8, 12, 16, 32, 64}, kFmts);

    // Edge shapes: validate 8-lane warp-coop group_mask when n_items < 32 (8, 16, 24) and wide 4096x512.
    const std::vector<FormatCase> edge_fmts = {
        {11, 11, "Q3_K"},
        {18, 18, "IQ3_XXS"},
        {21, 21, "IQ3_S"},
        {23, 23, "IQ4_XS"},
        {12, 12, "Q4_K"},
    };
    run_shape(256,  256, 8, {1, 4, 16, 32}, edge_fmts);
    run_shape(512,  256, 8, {1, 4, 16, 32}, edge_fmts);
    run_shape(768,  768, 8, {1, 4, 16},     edge_fmts);
    run_shape(4096, 512, 8, {1, 4, 16, 32}, edge_fmts);

    // CUDA Graph capture + replay parity with q3_opt = 1 (Q3_K & IQ3_S at M=1 and M=32 tiled=1).
    {
        const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 512, n_pool = 16, max_n = 32;
        const int max_rr = max_n * n_used;
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
        for (float& v : h_x) v = nd(rng);
        float* d_x = upload(h_x);

        const size_t xq_row = k::native_q8_1_bytes(n_embd);
        const size_t hq_row = k::native_q8_1_bytes(n_ff);
        void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_g = nullptr;
        float *d_out_ref = nullptr, *d_out_g = nullptr;
        int32_t* d_ids = nullptr;
        ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "q3g xq");
        ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "q3g hq");
        ck(cudaMalloc(&d_grp_ref, grp_cap), "q3g grp_ref");
        ck(cudaMalloc(&d_grp_g, grp_cap), "q3g grp_g");
        ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "q3g out_ref");
        ck(cudaMalloc(&d_out_g, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "q3g out_g");
        ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "q3g ids");
        quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);

        const FormatCase kGraphFmts[] = {{11, 11, "Q3_K"}, {21, 21, "IQ3_S"}};
        for (const FormatCase& fc : kGraphFmts) {
            const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
            const size_t gu2 = 2 * gu_bytes;
            const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
            std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
            for (int b = 0; b < n_pool; ++b) {
                auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
                auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
                auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
                std::vector<uint8_t> blob(gu2 + d_bytes);
                std::memcpy(blob.data(), wg.data(), gu_bytes);
                std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
                std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
                d_blobs[static_cast<size_t>(b)] = upload(blob);
            }
            std::vector<void*> h_table(static_cast<size_t>(n_expert));
            for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
            const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

            for (int n_tok : {1, 32}) {
                const int rr = n_tok * n_used;
                std::vector<std::vector<int32_t>> replays = {
                    make_uniform_ids(n_tok, n_used, 512),
                    make_skew_ids(n_tok, n_used, rng),
                };
                ck(cudaMemcpyAsync(d_ids, replays[0].data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st),
                   "q3g seed");
                ck(cudaStreamSynchronize(st), "q3g sync pre");

                p::PolyMoeFusedArgs fa;
                fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
                fa.xq = d_xq; fa.hq = d_hq; fa.out = d_out_g; fa.grp_buf = d_grp_g;
                fa.grp_bytes = grp_cap; fa.clamp_limit = inf;
                fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

                p::poly_moe_fused_set_nt512(-1);
                p::poly_moe_fused_set_force_group(-1);
                p::poly_moe_fused_set_tiled(n_tok > 1 ? 1 : 0);
                p::poly_moe_fused_set_q3_opt(1);

                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "q3g begin cap");
                const bool ok_cap = p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
                ck(cudaStreamEndCapture(st, &graph), "q3g end cap");
                if (!ok_cap) {
                    std::fprintf(stderr, "Q3OPT graph capture failed for %s n=%d\n", fc.name, n_tok);
                    ++g_failures;
                    if (graph) cudaGraphDestroy(graph);
                    continue;
                }
                ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "q3g inst");

                for (size_t r = 0; r < replays.size(); ++r) {
                    ck(cudaMemsetAsync(d_out_g, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "q3g zero g");
                    ck(cudaMemcpyAsync(d_ids, replays[r].data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st),
                       "q3g replay h2d");
                    ck(cudaGraphLaunch(exec, st), "q3g launch");
                    const auto got = download(d_out_g, static_cast<size_t>(rr) * n_embd);

                    p::poly_moe_fused_set_q3_opt(0);
                    p::PolyMoeFusedArgs fa_ref = fa;
                    fa_ref.out = d_out_ref; fa_ref.grp_buf = d_grp_ref;
                    ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "q3g zero r");
                    p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa_ref, st);
                    const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);
                    p::poly_moe_fused_set_q3_opt(1);

                    const std::string tag = std::string("Q3OPT GRAPH ") + fc.name + " n=" + std::to_string(n_tok) +
                                            " replay" + std::to_string(r) + " (0-ULP)";
                    check_compare(tag, ref, got, true);
                }

                ck(cudaGraphExecDestroy(exec), "q3g destroy exec");
                ck(cudaGraphDestroy(graph), "q3g destroy graph");
            }

            cudaFree(const_cast<void**>(d_table));
            for (void* b : d_blobs) cudaFree(b);
        }

        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
        cudaFree(d_grp_ref); cudaFree(d_grp_g);
        cudaFree(d_out_ref); cudaFree(d_out_g); cudaFree(d_ids);
    }

    p::poly_moe_fused_set_q3_opt(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_force_group(-1);
}

void run_bench_q3(const FormatCase& fc, std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 512;
    const int max_n = 64;
    const int max_rr = max_n * n_used;
    const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
    const int n_pool = (gu2 + d_bytes <= 2u * 1024u * 1024u) ? 256 : 128;

    std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
    for (int b = 0; b < n_pool; ++b) {
        auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), wg.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
        d_blobs[static_cast<size_t>(b)] = upload(blob);
    }
    std::vector<void*> h_table(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd, 0.25f);
    float* d_x = upload(h_x);
    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp = nullptr;
    float* d_out = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "bq3 xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "bq3 hq");
    ck(cudaMalloc(&d_grp, grp_cap), "bq3 grp");
    ck(cudaMalloc(&d_out, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "bq3 out");
    ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "bq3 ids");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);

    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "bq3 ev0");
    ck(cudaEventCreate(&t1), "bq3 ev1");
    const int warmup = 20, iters = 100;
    const float inf = std::numeric_limits<float>::infinity();

    auto time_fn = [&](auto&& fn) {
        for (int i = 0; i < warmup; ++i) fn();
        ck(cudaEventRecord(t0, st), "bq3 rec0");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(t1, st), "bq3 rec1");
        ck(cudaEventSynchronize(t1), "bq3 sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, t0, t1), "bq3 elapsed");
        return (ms * 1000.0f) / static_cast<float>(iters);
    };

    struct BenchPoint { int n_tok; int tiled; };
    const BenchPoint kPoints[] = {
        {1,  0},
        {4,  0},
        {8,  0},
        {16, 0},
        {16, 1},
        {32, 1},
        {64, 1},
    };

    for (const BenchPoint& pt : kPoints) {
        const int rr = pt.n_tok * n_used;
        std::vector<int32_t> h_ids;
        if (pt.n_tok >= 16) {
            h_ids = make_skew_ids(pt.n_tok, n_used, rng);
        } else {
            h_ids.resize(static_cast<size_t>(rr));
            for (int i = 0; i < rr; ++i) h_ids[static_cast<size_t>(i)] = (pt.n_tok == 1) ? i : (i % 16);
        }
        ck(cudaMemcpyAsync(d_ids, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, st),
           "bq3 ids h2d");

        std::vector<int32_t> uniq = h_ids;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        const size_t n_uniq = uniq.size();
        const double eff_bytes = static_cast<double>(n_uniq) * static_cast<double>(gu2 + d_bytes);
        auto gbps = [&](float us) -> double {
            return (us > 0.0f) ? (eff_bytes / (static_cast<double>(us) * 1e3)) : 0.0;
        };

        p::PolyMoeFusedArgs fa;
        fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
        fa.xq = d_xq; fa.hq = d_hq; fa.out = d_out; fa.grp_buf = d_grp;
        fa.grp_bytes = grp_cap; fa.clamp_limit = inf;
        fa.n_tok = pt.n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

        p::poly_moe_fused_set_force_group(-1);
        p::poly_moe_fused_set_tiled(pt.tiled);

        p::poly_moe_fused_set_q3_opt(0);
        p::poly_moe_fused_set_nt512(0);
        const float us_b256 = time_fn([&] { p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st); });
        p::poly_moe_fused_set_nt512(1);
        const float us_b512 = time_fn([&] { p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st); });
        p::poly_moe_fused_set_nt512(-1);
        const float us_bauto = time_fn([&] { p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st); });

        p::poly_moe_fused_set_q3_opt(1);
        const float us_opt = time_fn([&] { p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st); });
        const float us_best_base = std::min(us_b256, us_b512);

        std::printf("Q3BENCH %-12s n=%2d t=%d u=%3zu | b(256/512/auto)=%6.1f/%6.1f/%6.1f us (%5.0f GB/s) "
                    "| opt=%6.1f us (%.2fx vs auto, %.2fx vs best, %5.0f GB/s)\n",
                    fc.name, pt.n_tok, pt.tiled, n_uniq,
                    us_b256, us_b512, us_bauto, gbps(us_bauto),
                    us_opt, us_bauto / us_opt, us_best_base / us_opt, gbps(us_opt));
    }

    p::poly_moe_fused_set_q3_opt(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(const_cast<void**>(d_table));
    for (void* b : d_blobs) cudaFree(b);
    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq); cudaFree(d_grp); cudaFree(d_out);
}
#endif

struct HybridTcGuard {
    explicit HybridTcGuard(int mode) { p::poly_moe_hybrid_tc_set(mode); }
    ~HybridTcGuard() { p::poly_moe_hybrid_tc_set(-1); }
};

void test_hybrid_tc_default_off() {
    p::poly_moe_hybrid_tc_set(-1);
    const char* env = std::getenv("STRATA_POLY_CUDA_MOE_HYBRID_TC");
    const bool env_is_one = (env != nullptr && std::strcmp(env, "1") == 0);
    const bool got_default = p::poly_moe_hybrid_tc_enabled();
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    const bool want_default = env_is_one;
    if (got_default != want_default) {
        std::printf("%-58s got=%d want=%d  FAIL\n", "hybrid_tc default-off env check",
                    got_default ? 1 : 0, want_default ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s got=%d (env=%s)  ok\n", "hybrid_tc default-off env check",
                    got_default ? 1 : 0, env ? env : "<unset>");
    }
    bool got_on = false, got_off = true;
    {
        HybridTcGuard g1(1);
        got_on = p::poly_moe_hybrid_tc_enabled();
        p::poly_moe_hybrid_tc_set(0);
        got_off = p::poly_moe_hybrid_tc_enabled();
    }
    const bool got_restored = p::poly_moe_hybrid_tc_enabled();
    if (!got_on || got_off || got_restored != want_default) {
        std::printf("%-58s on=%d off=%d restored=%d  FAIL\n", "hybrid_tc override guard (-1/0/1)",
                    got_on ? 1 : 0, got_off ? 1 : 0, got_restored ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s on=1 off=0 restored=%d  ok\n", "hybrid_tc override guard (-1/0/1)",
                    got_restored ? 1 : 0);
    }
#else
    (void) env_is_one;
    bool got_on = false;
    {
        HybridTcGuard g1(1);
        got_on = p::poly_moe_hybrid_tc_enabled();
    }
    if (got_default || got_on) {
        std::printf("%-58s got=%d on=%d want=0 (non-CUDA)  FAIL\n", "hybrid_tc default-off non-CUDA check",
                    got_default ? 1 : 0, got_on ? 1 : 0);
        ++g_failures;
    } else {
        std::printf("%-58s got=0 on=0 (non-CUDA)  ok\n", "hybrid_tc default-off non-CUDA check");
    }
#endif
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
void check_compare_hybrid_tc(const std::string& label, const std::vector<float>& ref, const std::vector<float>& got) {
    size_t non_finite = 0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    double sq_diff = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            ++non_finite;
            continue;
        }
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        const double ad = std::fabs(r - g);
        max_abs = std::max(max_abs, ad);
        max_ref = std::max(max_ref, std::fabs(r));
        sq_diff += ad * ad;
        sq_ref += r * r;
    }
    const double l2_rel = (sq_ref > 0.0) ? std::sqrt(sq_diff / sq_ref) : std::sqrt(sq_diff);
    const double max_norm = (max_ref > 1e-6) ? (max_abs / max_ref) : max_abs;
    const bool bad = (non_finite > 0) || (l2_rel >= 1e-3) || (max_norm > 5e-2 && max_abs > 5e-3);
    std::printf("%-58s max_abs=%.3e l2_rel=%.3e  %s\n",
                label.c_str(), max_abs, l2_rel, bad ? "FAIL" : "ok");
    if (bad) ++g_failures;
}

void run_hybrid_tc_parity_suite(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 600, n_pool = 32;
    const int max_n = 64;
    const int max_rr = max_n * n_used;
    const float inf = std::numeric_limits<float>::infinity();
    const FormatCase kFmts[] = {
        {12, 14, "Q4_K+Q6_K"},
        {13, 13, "Q5_K+Q5_K"},
        {14, 14, "Q6_K+Q6_K"},
        {8,  8,  "Q8_0+Q8_0"},
    };

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    std::uniform_real_distribution<float> sd(0.5f, 1.5f);
    std::vector<float> h_gs(static_cast<size_t>(n_expert)), h_us(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        h_gs[static_cast<size_t>(e)] = sd(rng);
        h_us[static_cast<size_t>(e)] = sd(rng);
    }
    float* d_gs = upload(h_gs);
    float* d_us = upload(h_us);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_hyb = nullptr;
    float *d_out_ref = nullptr, *d_out_hyb = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "hyb xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "hyb hq");
    ck(cudaMalloc(&d_grp_ref, grp_cap), "hyb grp_ref");
    ck(cudaMalloc(&d_grp_hyb, grp_cap), "hyb grp_hyb");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "hyb out_ref");
    ck(cudaMalloc(&d_out_hyb, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "hyb out_hyb");
    ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "hyb ids");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);

    HybridTcGuard hguard(0);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    p::poly_moe_fused_set_tiled(1);

    for (const FormatCase& fc : kFmts) {
        const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
        const size_t gu2 = 2 * gu_bytes;
        const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
        std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
        for (int b = 0; b < n_pool; ++b) {
            auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
            std::vector<uint8_t> blob(gu2 + d_bytes);
            std::memcpy(blob.data(), wg.data(), gu_bytes);
            std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
            std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
            d_blobs[static_cast<size_t>(b)] = upload(blob);
        }
        std::vector<void*> h_table(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
        const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

        auto run_one = [&](int n_tok, const std::string& dist_name, const std::vector<int32_t>& h_ids,
                           float clamp_limit, bool with_scales) {
            const int rr = n_tok * n_used;
            ck(cudaMemcpyAsync(d_ids, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st),
               "h2d hyb ids");
            p::PolyMoeFusedArgs fa;
            fa.table = d_table;
            fa.ids = d_ids;
            fa.up_off = gu_bytes;
            fa.down_off = gu2;
            fa.xq = d_xq;
            fa.hq = d_hq;
            fa.grp_bytes = grp_cap;
            fa.gate_scale = with_scales ? d_gs : nullptr;
            fa.up_scale = with_scales ? d_us : nullptr;
            fa.clamp_limit = clamp_limit;
            fa.n_tok = n_tok;
            fa.n_used = n_used;
            fa.n_embd = n_embd;
            fa.n_ff = n_ff;

            // Baseline: #1156 tiled SIMT (hybrid_tc = 0)
            p::poly_moe_hybrid_tc_set(0);
            fa.out = d_out_ref;
            fa.grp_buf = d_grp_ref;
            ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero hyb ref");
            if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
                std::fprintf(stderr, "poly_moe_fused_run(hyb=0) returned false for %s\n", fc.name);
                ++g_failures;
                return;
            }
            const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

            // Candidate: hybrid TC (hybrid_tc = 1)
            p::poly_moe_hybrid_tc_set(1);
            fa.out = d_out_hyb;
            fa.grp_buf = d_grp_hyb;
            ck(cudaMemsetAsync(d_out_hyb, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero hyb got");
            if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
                std::fprintf(stderr, "poly_moe_fused_run(hyb=1) returned false for %s\n", fc.name);
                ++g_failures;
                return;
            }
            const auto got = download(d_out_hyb, static_cast<size_t>(rr) * n_embd);

            const std::string tag = std::string("HYB_TC ") + fc.name + " R=" + std::to_string(n_tok) + " " + dist_name;
            if (n_tok <= 32) {
                // R <= 32 must return false from poly_moe_hybrid_tc_run and stay 0-ULP bit-exact on SIMT/tiled.
                if (p::detail::poly_moe_hybrid_tc_run(fc.gu_type, fc.d_type, fa, st)) {
                    std::printf("%-58s unexpected hybrid TC dispatch for R<=32  FAIL\n", tag.c_str());
                    ++g_failures;
                }
                check_compare(tag + " (R<=32 fallback 0-ULP)", ref, got, true);
            } else {
                check_compare_hybrid_tc(tag, ref, got);
            }
        };

        // 0) R <= 32 gate: verify R=16 and R=32 cleanly fall back 0-ULP bit-exact to SIMT/tiled even when enabled
        for (int R : {16, 32}) {
            const auto skew = make_skew_ids(R, n_used, rng);
            run_one(R, "skew", skew, inf, false);
        }

        // 1..4) Active hybrid TC regime (n_tok > 32, HOT_MIN=8, TILE_CN=32) at R = 33, 48, 64
        for (int R : {33, 48, 64}) {
            const int rr = R * n_used;
            // 1) Skewed mix of hot (multi-tile) and cold experts
            const auto skew = make_skew_ids(R, n_used, rng);
            run_one(R, "skew", skew, inf, false);

            // 2) All-hot (every expert has cnt == R >= 33 >= 8 -> cold_out->n_groups == 0)
            std::vector<int32_t> all_hot(static_cast<size_t>(rr));
            for (int t = 0; t < R; ++t) {
                for (int u = 0; u < n_used; ++u) all_hot[static_cast<size_t>(t * n_used + u)] = u * 3;
            }
            run_one(R, "all_hot", all_hot, inf, false);

            // 3) All-cold (every slot has cnt == 1 -> hot_out->n_groups == 0)
            std::vector<int32_t> all_cold(static_cast<size_t>(rr));
            for (int i = 0; i < rr; ++i) all_cold[static_cast<size_t>(i)] = i;
            run_one(R, "all_cold", all_cold, inf, false);

            // 4) Finite clamp_limit=7.0f + non-null gate_scale / up_scale
            if (R == 33 || R == 64) {
                run_one(R, "clamp7+sc", skew, 7.0f, true);
            }
        }

        // 5) Hostile expert IDs >= 512 (OOB split-grouper fallback) at R=64
        if (fc.gu_type == 12 || fc.gu_type == 8) {
            const int R = 64, rr = R * n_used;
            std::vector<int32_t> oob(static_cast<size_t>(rr));
            for (int t = 0; t < R; ++t) {
                oob[static_cast<size_t>(t * n_used + 0)] = 599;                   // hot OOB (cnt=64)
                oob[static_cast<size_t>(t * n_used + 1)] = (t < 20) ? 512 : 555;  // hot OOB boundary 512 + 555
                oob[static_cast<size_t>(t * n_used + 2)] = (t < 10) ? 7 : (520 + (t % 70));
                for (int u = 3; u < n_used; ++u) {
                    oob[static_cast<size_t>(t * n_used + u)] = (t * 13 + u * 71) % n_expert;
                }
            }
            run_one(R, "oob600", oob, 7.0f, true);
        }

        cudaFree(const_cast<void**>(d_table));
        for (void* b : d_blobs) cudaFree(b);
    }

    // 6) Non-default shapes & tight/unaligned buffers:
    //    - Q8_0 with n_ff=128 (nb=4, (nb & 7) != 0) & 384x128 (nb=12/4) & 512x160 (nb=5): !aligned16 Q8_0 fallback
    //    - Tight exact-size Q6_K & Q8_0 buffers at R=48/64: right-edge cp_async16_z OOB guard at last row & block
    //    - 2B-unaligned Q6_K buffer at R=48: !aligned16 Q6_K fallback on both GU and Down
    auto run_small_shape = [&](const FormatCase& fc, int embd_s, int ff_s, int R, size_t unalign_bytes) {
        const int rr = R * n_used, nexp_s = 64;
        const size_t gu_b = k::native_mmvq_weight_bytes(fc.gu_type, embd_s, ff_s);
        const size_t d_b = k::native_mmvq_weight_bytes(fc.d_type, ff_s, embd_s);
        std::vector<void*> raw_blobs_s(static_cast<size_t>(nexp_s), nullptr);
        std::vector<void*> tab_ptrs(static_cast<size_t>(nexp_s), nullptr);
        for (int e = 0; e < nexp_s; ++e) {
            auto wg = make_random_weights(fc.gu_type, embd_s, ff_s, rng);
            auto wu = make_random_weights(fc.gu_type, embd_s, ff_s, rng);
            auto wd = make_random_weights(fc.d_type, ff_s, embd_s, rng);
            std::vector<uint8_t> blob(unalign_bytes + 2 * gu_b + d_b, 0);
            std::memcpy(blob.data() + unalign_bytes, wg.data(), gu_b);
            std::memcpy(blob.data() + unalign_bytes + gu_b, wu.data(), gu_b);
            std::memcpy(blob.data() + unalign_bytes + 2 * gu_b, wd.data(), d_b);
            raw_blobs_s[static_cast<size_t>(e)] = upload(blob);
            tab_ptrs[static_cast<size_t>(e)] =
                static_cast<uint8_t*>(raw_blobs_s[static_cast<size_t>(e)]) + unalign_bytes;
        }
        const void* const* tab_s = reinterpret_cast<const void* const*>(upload(tab_ptrs));
        std::vector<int32_t> h_ids_s(static_cast<size_t>(rr));
        for (int t = 0; t < R; ++t) {
            h_ids_s[static_cast<size_t>(t * n_used + 0)] = 0;  // cnt=R multi-tile hot (>32)
            h_ids_s[static_cast<size_t>(t * n_used + 1)] = (t < 12) ? 1 : (2 + (t % 40));
            for (int u = 2; u < n_used; ++u) h_ids_s[static_cast<size_t>(t * n_used + u)] = (t * 5 + u) % nexp_s;
        }
        ck(cudaMemcpyAsync(d_ids, h_ids_s.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, st),
           "h2d small ids");
        void* d_xq_s = nullptr;
        ck(cudaMalloc(&d_xq_s, static_cast<size_t>(R) * k::native_q8_1_bytes(embd_s)), "small xq");
        quantize_q8_1_rows(d_x, d_xq_s, embd_s, R, k::native_q8_1_bytes(embd_s), st);

        p::PolyMoeFusedArgs fa;
        fa.table = tab_s; fa.ids = d_ids; fa.up_off = gu_b; fa.down_off = 2 * gu_b;
        fa.xq = d_xq_s; fa.hq = d_hq; fa.grp_bytes = grp_cap;
        fa.gate_scale = d_gs; fa.up_scale = d_us; fa.clamp_limit = 7.0f;
        fa.n_tok = R; fa.n_used = n_used; fa.n_embd = embd_s; fa.n_ff = ff_s;

        p::poly_moe_hybrid_tc_set(0);
        fa.out = d_out_ref; fa.grp_buf = d_grp_ref;
        ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * embd_s * sizeof(float), st), "zero sref");
        p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
        const auto ref = download(d_out_ref, static_cast<size_t>(rr) * embd_s);

        p::poly_moe_hybrid_tc_set(1);
        fa.out = d_out_hyb; fa.grp_buf = d_grp_hyb;
        ck(cudaMemsetAsync(d_out_hyb, 0, static_cast<size_t>(rr) * embd_s * sizeof(float), st), "zero shyb");
        p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
        const auto got = download(d_out_hyb, static_cast<size_t>(rr) * embd_s);

        check_compare_hybrid_tc(std::string("HYB_TC ") + fc.name + " " + std::to_string(embd_s) + "x" +
                                std::to_string(ff_s) + " R=" + std::to_string(R) +
                                (unalign_bytes ? " unal" : " tight"),
                                ref, got);
        cudaFree(d_xq_s);
        cudaFree(const_cast<void**>(tab_s));
        for (void* b : raw_blobs_s) cudaFree(b);
    };
    run_small_shape({8,  8,  "Q8_0+Q8_0"}, 512, 128, 48, 0);
    run_small_shape({8,  8,  "Q8_0+Q8_0"}, 384, 128, 48, 0);
    run_small_shape({8,  8,  "Q8_0+Q8_0"}, 512, 160, 48, 0);
    run_small_shape({8,  8,  "Q8_0+Q8_0"}, 512, 256, 64, 0);
    run_small_shape({14, 14, "Q6_K+Q6_K"}, 512, 256, 48, 0);
    run_small_shape({14, 14, "Q6_K+Q6_K"}, 512, 256, 64, 0);
    run_small_shape({14, 14, "Q6_K+Q6_K"}, 512, 256, 48, 2);

    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(d_x); cudaFree(d_gs); cudaFree(d_us); cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_grp_ref); cudaFree(d_grp_hyb); cudaFree(d_out_ref); cudaFree(d_out_hyb); cudaFree(d_ids);
}

void run_hybrid_tc_cuda_graph_test(std::mt19937& rng) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 600, n_pool = 32;
    const int max_n = 64;
    const int max_rr = max_n * n_used;
    const float inf = std::numeric_limits<float>::infinity();
    const FormatCase kFmts[] = {
        {12, 14, "Q4_K+Q6_K"},
        {13, 13, "Q5_K+Q5_K"},
        {14, 14, "Q6_K+Q6_K"},
        {8,  8,  "Q8_0+Q8_0"},
    };

    cudaStream_t gst = nullptr;
    ck(cudaStreamCreateWithFlags(&gst, cudaStreamNonBlocking), "hyb graph stream");

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp_g = nullptr, *d_grp_e = nullptr;
    float *d_out_g0 = nullptr, *d_out_g1 = nullptr, *d_out_e0 = nullptr, *d_out_e1 = nullptr;
    int32_t *d_ids0 = nullptr, *d_ids1 = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "hg xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "hg hq");
    ck(cudaMalloc(&d_grp_g, grp_cap), "hg grp_g");
    ck(cudaMalloc(&d_grp_e, grp_cap), "hg grp_e");
    ck(cudaMalloc(&d_out_g0, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "hg out_g0");
    ck(cudaMalloc(&d_out_g1, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "hg out_g1");
    ck(cudaMalloc(&d_out_e0, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "hg out_e0");
    ck(cudaMalloc(&d_out_e1, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "hg out_e1");
    ck(cudaMalloc(&d_ids0, static_cast<size_t>(max_rr) * sizeof(int32_t)), "hg ids0");
    ck(cudaMalloc(&d_ids1, static_cast<size_t>(max_rr) * sizeof(int32_t)), "hg ids1");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, gst);

    HybridTcGuard hguard(1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    p::poly_moe_fused_set_tiled(1);
    // Pre-allocate side stream, events, and cold scratch for (dev, gst) outside capture.
    p::poly_moe_hybrid_tc_prepare(p::kPolyMoeMaxGroupSlots, n_ff, gst);

    const cudaStreamCaptureMode kModes[2] = {
        cudaStreamCaptureModeThreadLocal,
        cudaStreamCaptureModeGlobal,
    };
    const char* kModeNames[2] = {"ThreadLocal", "Global"};

    for (const FormatCase& fc : kFmts) {
        const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
        const size_t gu2 = 2 * gu_bytes;
        const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
        std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
        for (int b = 0; b < n_pool; ++b) {
            auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
            std::vector<uint8_t> blob(gu2 + d_bytes);
            std::memcpy(blob.data(), wg.data(), gu_bytes);
            std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
            std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
            d_blobs[static_cast<size_t>(b)] = upload(blob);
        }
        std::vector<void*> h_table(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
        const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

        for (int R : {33, 48, 64}) {
            const int rr = R * n_used;
            std::vector<std::vector<int32_t>> replays;
            replays.push_back(make_skew_ids(R, n_used, rng));
            {
                std::vector<int32_t> all_hot(static_cast<size_t>(rr));
                for (int t = 0; t < R; ++t)
                    for (int u = 0; u < n_used; ++u) all_hot[static_cast<size_t>(t * n_used + u)] = u * 2;
                replays.push_back(std::move(all_hot));
            }
            {
                std::vector<int32_t> all_cold(static_cast<size_t>(rr));
                for (int i = 0; i < rr; ++i) all_cold[static_cast<size_t>(i)] = i;
                replays.push_back(std::move(all_cold));
            }
            {
                std::vector<int32_t> oob(static_cast<size_t>(rr));
                for (int t = 0; t < R; ++t) {
                    oob[static_cast<size_t>(t * n_used + 0)] = 599;
                    oob[static_cast<size_t>(t * n_used + 1)] = 512;
                    for (int u = 2; u < n_used; ++u) oob[static_cast<size_t>(t * n_used + u)] = (t * 17 + u * 53) % n_expert;
                }
                replays.push_back(std::move(oob));
            }

            for (int m = 0; m < 2; ++m) {
                ck(cudaMemcpyAsync(d_ids0, replays[0].data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, gst),
                   "seed hg ids0");
                ck(cudaMemcpyAsync(d_ids1, replays[1].data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, gst),
                   "seed hg ids1");
                ck(cudaStreamSynchronize(gst), "sync pre-capture hg");

                p::PolyMoeFusedArgs fa0{};
                fa0.table = d_table; fa0.ids = d_ids0; fa0.up_off = gu_bytes; fa0.down_off = gu2;
                fa0.xq = d_xq; fa0.hq = d_hq; fa0.out = d_out_g0; fa0.grp_buf = d_grp_g;
                fa0.grp_bytes = grp_cap; fa0.clamp_limit = inf;
                fa0.n_tok = R; fa0.n_used = n_used; fa0.n_embd = n_embd; fa0.n_ff = n_ff;
                p::PolyMoeFusedArgs fa1 = fa0;
                fa1.ids = d_ids1;
                fa1.out = d_out_g1;

                // Capture two back-to-back hybrid TC calls into one CUDA Graph to test event & scratch reuse.
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                ck(cudaStreamBeginCapture(gst, kModes[m]), "hg begin capture");
                const bool ok0 = p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa0, gst);
                const bool ok1 = p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa1, gst);
                ck(cudaStreamEndCapture(gst, &graph), "hg end capture");
                if (!ok0 || !ok1) {
                    std::fprintf(stderr, "hybrid TC capture returned false (%s %s R=%d)\n", fc.name, kModeNames[m], R);
                    ++g_failures;
                    if (graph) cudaGraphDestroy(graph);
                    continue;
                }
                ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "hg instantiate");

                const char* kRNames[4] = {"skew", "all_hot", "all_cold", "oob600"};
                for (size_t r = 0; r < replays.size(); ++r) {
                    const size_t r2 = (r + 1) % replays.size();
                    ck(cudaMemsetAsync(d_out_g0, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), gst), "zero g0");
                    ck(cudaMemsetAsync(d_out_g1, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), gst), "zero g1");
                    ck(cudaMemcpyAsync(d_ids0, replays[r].data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, gst),
                       "h2d replay ids0");
                    ck(cudaMemcpyAsync(d_ids1, replays[r2].data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, gst),
                       "h2d replay ids1");
                    ck(cudaGraphLaunch(exec, gst), "hg launch");
                    const auto g0 = download(d_out_g0, static_cast<size_t>(rr) * n_embd);
                    const auto g1 = download(d_out_g1, static_cast<size_t>(rr) * n_embd);

                    // Eager hybrid TC on the exact same inputs -> must match bit-for-bit (0-ULP).
                    p::PolyMoeFusedArgs fe0 = fa0; fe0.out = d_out_e0; fe0.grp_buf = d_grp_e;
                    p::PolyMoeFusedArgs fe1 = fa1; fe1.out = d_out_e1; fe1.grp_buf = d_grp_e;
                    ck(cudaMemsetAsync(d_out_e0, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), gst), "zero e0");
                    ck(cudaMemsetAsync(d_out_e1, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), gst), "zero e1");
                    p::poly_moe_fused_run(fc.gu_type, fc.d_type, fe0, gst);
                    p::poly_moe_fused_run(fc.gu_type, fc.d_type, fe1, gst);
                    const auto e0 = download(d_out_e0, static_cast<size_t>(rr) * n_embd);
                    const auto e1 = download(d_out_e1, static_cast<size_t>(rr) * n_embd);

                    const std::string tag = std::string("HYB_GRAPH(") + kModeNames[m] + ") " + fc.name +
                                            " R=" + std::to_string(R) + " " + kRNames[r];
                    check_compare(tag + " L0", e0, g0, true);
                    check_compare(tag + " L1", e1, g1, true);
                }

                ck(cudaGraphExecDestroy(exec), "hg destroy exec");
                ck(cudaGraphDestroy(graph), "hg destroy graph");
            }
        }

        cudaFree(const_cast<void**>(d_table));
        for (void* b : d_blobs) cudaFree(b);
    }

    // Verify capture-time fallback safety when hq_need > prepared d_hq_cold capacity (must NOT call cudaMalloc in capture).
    // Prepared capacity above is 512 * (512/32) * 36 = 294,912 B; R=64, ff_big=1024 needs 512 * 32 * 36 = 589,824 B.
    {
        const int ff_big = 1024, R = 64, rr = R * n_used;
        const size_t gu_b = k::native_mmvq_weight_bytes(12, n_embd, ff_big);
        const size_t d_b = k::native_mmvq_weight_bytes(14, ff_big, n_embd);
        auto wg = make_random_weights(12, n_embd, ff_big, rng);
        auto wu = make_random_weights(12, n_embd, ff_big, rng);
        auto wd = make_random_weights(14, ff_big, n_embd, rng);
        std::vector<uint8_t> blob(2 * gu_b + d_b);
        std::memcpy(blob.data(), wg.data(), gu_b);
        std::memcpy(blob.data() + gu_b, wu.data(), gu_b);
        std::memcpy(blob.data() + 2 * gu_b, wd.data(), d_b);
        void* d_blob = upload(blob);
        std::vector<void*> h_tab(static_cast<size_t>(n_expert), d_blob);
        const void* const* d_tab = reinterpret_cast<const void* const*>(upload(h_tab));
        void* d_hq_big = nullptr;
        ck(cudaMalloc(&d_hq_big, static_cast<size_t>(rr) * k::native_q8_1_bytes(ff_big)), "hq_big");
        const auto h_ids = make_skew_ids(R, n_used, rng);
        ck(cudaMemcpyAsync(d_ids0, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, gst),
           "h2d big ids");
        ck(cudaStreamSynchronize(gst), "sync big pre-cap");

        p::PolyMoeFusedArgs fa{};
        fa.table = d_tab; fa.ids = d_ids0; fa.up_off = gu_b; fa.down_off = 2 * gu_b;
        fa.xq = d_xq; fa.hq = d_hq_big; fa.out = d_out_g0; fa.grp_buf = d_grp_g;
        fa.grp_bytes = grp_cap; fa.clamp_limit = inf;
        fa.n_tok = R; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = ff_big;

        // Capture without preparing for ff_big -> must cleanly fall back to #1156 without cudaMalloc error.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal), "hg fallback begin capture");
        const bool ok = p::poly_moe_fused_run(12, 14, fa, gst);
        ck(cudaStreamEndCapture(gst, &graph), "hg fallback end capture");
        if (!ok) {
            std::printf("%-58s returned false  FAIL\n", "HYB_GRAPH capture unready-scratch fallback");
            ++g_failures;
        } else {
            ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "hg fallback instantiate");
            ck(cudaMemsetAsync(d_out_g0, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), gst), "zero fb g");
            ck(cudaGraphLaunch(exec, gst), "hg fallback launch");
            const auto got = download(d_out_g0, static_cast<size_t>(rr) * n_embd);

            p::poly_moe_hybrid_tc_set(0);
            fa.out = d_out_e0; fa.grp_buf = d_grp_e;
            ck(cudaMemsetAsync(d_out_e0, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), gst), "zero fb ref");
            p::poly_moe_fused_run(12, 14, fa, gst);
            const auto ref = download(d_out_e0, static_cast<size_t>(rr) * n_embd);
            check_compare("HYB_GRAPH capture unready-scratch fallback (0-ULP)", ref, got, true);
            ck(cudaGraphExecDestroy(exec), "hg fallback destroy exec");
        }
        if (graph) ck(cudaGraphDestroy(graph), "hg fallback destroy graph");
        cudaFree(d_hq_big);
        cudaFree(const_cast<void**>(d_tab));
        cudaFree(d_blob);
    }

    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_grp_g); cudaFree(d_grp_e);
    cudaFree(d_out_g0); cudaFree(d_out_g1); cudaFree(d_out_e0); cudaFree(d_out_e1);
    cudaFree(d_ids0); cudaFree(d_ids1);
    p::poly_moe_hybrid_tc_release(gst);
    ck(cudaStreamDestroy(gst), "hyb graph stream destroy");
}

// Exercise 2 distinct non-blocking streams concurrently calling poly_moe_hybrid_tc_run on the same GPU
// (both eager interleaved and concurrent CUDA Graph replay), verifying per-(dev, stream) isolation.
void run_hybrid_tc_multi_stream_test(std::mt19937& rng) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 600, n_pool = 16;
    const int R1 = 64, rr1 = R1 * n_used;
    const int R2 = 48, rr2 = R2 * n_used;
    const float inf = std::numeric_limits<float>::infinity();

    cudaStream_t s1 = nullptr, s2 = nullptr;
    ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "ms stream s1");
    ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "ms stream s2");

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x1(static_cast<size_t>(R1) * n_embd);
    std::vector<float> h_x2(static_cast<size_t>(R2) * n_embd);
    for (float& v : h_x1) v = nd(rng);
    for (float& v : h_x2) v = nd(rng);
    float* d_x1 = upload(h_x1);
    float* d_x2 = upload(h_x2);

    std::uniform_real_distribution<float> sd(0.5f, 1.5f);
    std::vector<float> h_gs(static_cast<size_t>(n_expert)), h_us(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        h_gs[static_cast<size_t>(e)] = sd(rng);
        h_us[static_cast<size_t>(e)] = sd(rng);
    }
    float* d_gs = upload(h_gs);
    float* d_us = upload(h_us);

    auto make_table = [&](int gu_type, int d_type, std::vector<void*>& out_blobs, size_t& out_gu_b) {
        const size_t gu_b = k::native_mmvq_weight_bytes(gu_type, n_embd, n_ff);
        const size_t d_b = k::native_mmvq_weight_bytes(d_type, n_ff, n_embd);
        out_gu_b = gu_b;
        out_blobs.resize(static_cast<size_t>(n_pool), nullptr);
        for (int b = 0; b < n_pool; ++b) {
            auto wg = make_random_weights(gu_type, n_embd, n_ff, rng);
            auto wu = make_random_weights(gu_type, n_embd, n_ff, rng);
            auto wd = make_random_weights(d_type, n_ff, n_embd, rng);
            std::vector<uint8_t> blob(2 * gu_b + d_b);
            std::memcpy(blob.data(), wg.data(), gu_b);
            std::memcpy(blob.data() + gu_b, wu.data(), gu_b);
            std::memcpy(blob.data() + 2 * gu_b, wd.data(), d_b);
            out_blobs[static_cast<size_t>(b)] = upload(blob);
        }
        std::vector<void*> h_tab(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) h_tab[static_cast<size_t>(e)] = out_blobs[static_cast<size_t>(e % n_pool)];
        return reinterpret_cast<const void* const*>(upload(h_tab));
    };

    std::vector<void*> blobs1, blobs2;
    size_t gu_b1 = 0, gu_b2 = 0;
    const void* const* d_tab1 = make_table(12, 14, blobs1, gu_b1);  // Q4_K + Q6_K on s1
    const void* const* d_tab2 = make_table(8,  8,  blobs2, gu_b2);  // Q8_0 + Q8_0 on s2

    auto h_ids1 = make_skew_ids(R1, n_used, rng);
    h_ids1[0] = 599;
    h_ids1[1] = 512;
    const auto h_ids2 = make_skew_ids(R2, n_used, rng);
    int32_t* d_ids1 = upload(h_ids1);
    int32_t* d_ids2 = upload(h_ids2);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq1 = nullptr, *d_xq2 = nullptr, *d_hq1 = nullptr, *d_hq2 = nullptr;
    void *d_grp1 = nullptr, *d_grp2 = nullptr;
    float *d_out1 = nullptr, *d_out2 = nullptr;
    ck(cudaMalloc(&d_xq1, static_cast<size_t>(R1) * xq_row), "ms xq1");
    ck(cudaMalloc(&d_xq2, static_cast<size_t>(R2) * xq_row), "ms xq2");
    ck(cudaMalloc(&d_hq1, static_cast<size_t>(rr1) * hq_row), "ms hq1");
    ck(cudaMalloc(&d_hq2, static_cast<size_t>(rr2) * hq_row), "ms hq2");
    ck(cudaMalloc(&d_grp1, grp_cap), "ms grp1");
    ck(cudaMalloc(&d_grp2, grp_cap), "ms grp2");
    ck(cudaMalloc(&d_out1, static_cast<size_t>(rr1) * n_embd * sizeof(float)), "ms out1");
    ck(cudaMalloc(&d_out2, static_cast<size_t>(rr2) * n_embd * sizeof(float)), "ms out2");
    quantize_q8_1_rows(d_x1, d_xq1, n_embd, R1, xq_row, s1);
    quantize_q8_1_rows(d_x2, d_xq2, n_embd, R2, xq_row, s2);
    ck(cudaStreamSynchronize(s1), "ms sync q1");
    ck(cudaStreamSynchronize(s2), "ms sync q2");

    p::PolyMoeFusedArgs fa1{};
    fa1.table = d_tab1; fa1.ids = d_ids1; fa1.up_off = gu_b1; fa1.down_off = 2 * gu_b1;
    fa1.xq = d_xq1; fa1.hq = d_hq1; fa1.out = d_out1; fa1.grp_buf = d_grp1; fa1.grp_bytes = grp_cap;
    fa1.clamp_limit = inf; fa1.n_tok = R1; fa1.n_used = n_used; fa1.n_embd = n_embd; fa1.n_ff = n_ff;

    p::PolyMoeFusedArgs fa2{};
    fa2.table = d_tab2; fa2.ids = d_ids2; fa2.up_off = gu_b2; fa2.down_off = 2 * gu_b2;
    fa2.xq = d_xq2; fa2.hq = d_hq2; fa2.out = d_out2; fa2.grp_buf = d_grp2; fa2.grp_bytes = grp_cap;
    fa2.gate_scale = d_gs; fa2.up_scale = d_us; fa2.clamp_limit = 7.0f;
    fa2.n_tok = R2; fa2.n_used = n_used; fa2.n_embd = n_embd; fa2.n_ff = n_ff;

    HybridTcGuard hguard(0);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    p::poly_moe_fused_set_tiled(1);

    // 1) Sequential #1156 SIMT references
    ck(cudaMemsetAsync(d_out1, 0, static_cast<size_t>(rr1) * n_embd * sizeof(float), s1), "ms zero ref1");
    p::poly_moe_fused_run(12, 14, fa1, s1);
    const auto simt1 = download(d_out1, static_cast<size_t>(rr1) * n_embd);

    ck(cudaMemsetAsync(d_out2, 0, static_cast<size_t>(rr2) * n_embd * sizeof(float), s2), "ms zero ref2");
    p::poly_moe_fused_run(8, 8, fa2, s2);
    const auto simt2 = download(d_out2, static_cast<size_t>(rr2) * n_embd);

    // 2) Sequential hybrid TC references (prepare s1 explicitly; verify unprepared s2 falls back in capture,
    //    then let s2 lazily allocate in eager mode)
    p::poly_moe_hybrid_tc_set(1);
    p::poly_moe_hybrid_tc_prepare(p::kPolyMoeMaxGroupSlots, n_ff, s1);

    // Capturing on unprepared s2 while s1 is prepared must NOT touch s1's state or allocate inside capture.
    {
        cudaGraph_t gu = nullptr;
        cudaGraphExec_t eu = nullptr;
        ck(cudaStreamBeginCapture(s2, cudaStreamCaptureModeGlobal), "ms unprep cap s2");
        const bool ok_u = p::poly_moe_fused_run(8, 8, fa2, s2);
        ck(cudaStreamEndCapture(s2, &gu), "ms unprep end s2");
        if (!ok_u) {
            std::printf("%-58s returned false  FAIL\n", "HYB_GRAPH unprepared-stream capture fallback");
            ++g_failures;
        } else {
            ck(cudaGraphInstantiate(&eu, gu, nullptr, nullptr, 0), "ms unprep inst");
            ck(cudaMemsetAsync(d_out2, 0, static_cast<size_t>(rr2) * n_embd * sizeof(float), s2), "ms unprep zero");
            ck(cudaGraphLaunch(eu, s2), "ms unprep launch");
            const auto u2 = download(d_out2, static_cast<size_t>(rr2) * n_embd);
            check_compare("HYB_GRAPH unprepared-stream capture fallback (0-ULP)", simt2, u2, true);
            ck(cudaGraphExecDestroy(eu), "ms unprep destroy exec");
        }
        if (gu) ck(cudaGraphDestroy(gu), "ms unprep destroy graph");
    }

    ck(cudaMemsetAsync(d_out1, 0, static_cast<size_t>(rr1) * n_embd * sizeof(float), s1), "ms zero seq1");
    p::poly_moe_fused_run(12, 14, fa1, s1);
    const auto seq1 = download(d_out1, static_cast<size_t>(rr1) * n_embd);

    ck(cudaMemsetAsync(d_out2, 0, static_cast<size_t>(rr2) * n_embd * sizeof(float), s2), "ms zero seq2");
    p::poly_moe_fused_run(8, 8, fa2, s2);
    const auto seq2 = download(d_out2, static_cast<size_t>(rr2) * n_embd);

    // 3) Interleaved concurrent eager runs on s1 and s2 with zero inter-stream synchronization
    ck(cudaMemsetAsync(d_out1, 0, static_cast<size_t>(rr1) * n_embd * sizeof(float), s1), "ms zero conc1");
    ck(cudaMemsetAsync(d_out2, 0, static_cast<size_t>(rr2) * n_embd * sizeof(float), s2), "ms zero conc2");
    for (int it = 0; it < 6; ++it) {
        p::poly_moe_fused_run(12, 14, fa1, s1);
        p::poly_moe_fused_run(8, 8, fa2, s2);
    }
    const auto conc1 = download(d_out1, static_cast<size_t>(rr1) * n_embd);
    const auto conc2 = download(d_out2, static_cast<size_t>(rr2) * n_embd);

    check_compare("HYB_TC multi-stream s1 Q4K+Q6K R=64 conc vs seq (0-ULP)", seq1, conc1, true);
    check_compare("HYB_TC multi-stream s2 Q80+Q80 R=48 conc vs seq (0-ULP)", seq2, conc2, true);
    check_compare_hybrid_tc("HYB_TC multi-stream s1 Q4K+Q6K R=64 vs SIMT", simt1, conc1);
    check_compare_hybrid_tc("HYB_TC multi-stream s2 Q80+Q80 R=48 vs SIMT", simt2, conc2);

    // 4) Concurrent CUDA Graph replay on s1 and s2 simultaneously
    cudaGraph_t g1 = nullptr, g2 = nullptr;
    cudaGraphExec_t e1 = nullptr, e2 = nullptr;
    ck(cudaStreamBeginCapture(s1, cudaStreamCaptureModeThreadLocal), "ms cap s1");
    p::poly_moe_fused_run(12, 14, fa1, s1);
    ck(cudaStreamEndCapture(s1, &g1), "ms end s1");
    ck(cudaStreamBeginCapture(s2, cudaStreamCaptureModeThreadLocal), "ms cap s2");
    p::poly_moe_fused_run(8, 8, fa2, s2);
    ck(cudaStreamEndCapture(s2, &g2), "ms end s2");
    ck(cudaGraphInstantiate(&e1, g1, nullptr, nullptr, 0), "ms inst g1");
    ck(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0), "ms inst g2");

    ck(cudaMemsetAsync(d_out1, 0, static_cast<size_t>(rr1) * n_embd * sizeof(float), s1), "ms zero cg1");
    ck(cudaMemsetAsync(d_out2, 0, static_cast<size_t>(rr2) * n_embd * sizeof(float), s2), "ms zero cg2");
    for (int it = 0; it < 4; ++it) {
        ck(cudaGraphLaunch(e1, s1), "ms launch e1");
        ck(cudaGraphLaunch(e2, s2), "ms launch e2");
    }
    const auto cg1 = download(d_out1, static_cast<size_t>(rr1) * n_embd);
    const auto cg2 = download(d_out2, static_cast<size_t>(rr2) * n_embd);
    check_compare("HYB_GRAPH multi-stream s1 concurrent replay (0-ULP)", seq1, cg1, true);
    check_compare("HYB_GRAPH multi-stream s2 concurrent replay (0-ULP)", seq2, cg2, true);

    ck(cudaGraphExecDestroy(e1), "ms destroy e1");
    ck(cudaGraphExecDestroy(e2), "ms destroy e2");
    ck(cudaGraphDestroy(g1), "ms destroy g1");
    ck(cudaGraphDestroy(g2), "ms destroy g2");

    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(const_cast<void**>(d_tab1));
    cudaFree(const_cast<void**>(d_tab2));
    for (void* b : blobs1) cudaFree(b);
    for (void* b : blobs2) cudaFree(b);
    cudaFree(d_ids1); cudaFree(d_ids2);
    cudaFree(d_x1); cudaFree(d_x2); cudaFree(d_gs); cudaFree(d_us);
    cudaFree(d_xq1); cudaFree(d_xq2); cudaFree(d_hq1); cudaFree(d_hq2);
    cudaFree(d_grp1); cudaFree(d_grp2); cudaFree(d_out1); cudaFree(d_out2);
    p::poly_moe_hybrid_tc_release(s1);
    p::poly_moe_hybrid_tc_release(s2);
    ck(cudaStreamDestroy(s1), "ms destroy s1");
    ck(cudaStreamDestroy(s2), "ms destroy s2");
}

// Regression: > 8 cycles of stream create -> poly_moe_hybrid_tc_prepare -> run -> release -> destroy
// must never exhaust the per-device stream table or degrade to fallback.
void run_hybrid_tc_stream_release_loop_test(std::mt19937& rng) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 128, n_pool = 8;
    const int R = 48, rr = R * n_used;
    const float inf = std::numeric_limits<float>::infinity();

    const size_t gu_b = k::native_mmvq_weight_bytes(12, n_embd, n_ff);
    const size_t d_b = k::native_mmvq_weight_bytes(14, n_ff, n_embd);
    std::vector<void*> blobs(static_cast<size_t>(n_pool), nullptr);
    for (int b = 0; b < n_pool; ++b) {
        auto wg = make_random_weights(12, n_embd, n_ff, rng);
        auto wu = make_random_weights(12, n_embd, n_ff, rng);
        auto wd = make_random_weights(14, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(2 * gu_b + d_b);
        std::memcpy(blob.data(), wg.data(), gu_b);
        std::memcpy(blob.data() + gu_b, wu.data(), gu_b);
        std::memcpy(blob.data() + 2 * gu_b, wd.data(), d_b);
        blobs[static_cast<size_t>(b)] = upload(blob);
    }
    std::vector<void*> h_tab(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) h_tab[static_cast<size_t>(e)] = blobs[static_cast<size_t>(e % n_pool)];
    const void* const* d_tab = reinterpret_cast<const void* const*>(upload(h_tab));

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(R) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);
    std::vector<int32_t> h_ids(static_cast<size_t>(rr));
    for (int t = 0; t < R; ++t) {
        h_ids[static_cast<size_t>(t * n_used + 0)] = 0;  // hot expert (cnt = 48 >= 8)
        h_ids[static_cast<size_t>(t * n_used + 1)] = 1;  // hot expert (cnt = 48 >= 8)
        for (int u = 2; u < n_used; ++u) h_ids[static_cast<size_t>(t * n_used + u)] = (t * 7 + u * 13) % n_expert;
    }
    int32_t* d_ids = upload(h_ids);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp = nullptr;
    float* d_out = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(R) * xq_row), "rel xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(rr) * hq_row), "rel hq");
    ck(cudaMalloc(&d_grp, grp_cap), "rel grp");
    ck(cudaMalloc(&d_out, static_cast<size_t>(rr) * n_embd * sizeof(float)), "rel out");

    p::PolyMoeFusedArgs fa{};
    fa.table = d_tab; fa.ids = d_ids; fa.up_off = gu_b; fa.down_off = 2 * gu_b;
    fa.xq = d_xq; fa.hq = d_hq; fa.out = d_out; fa.grp_buf = d_grp; fa.grp_bytes = grp_cap;
    fa.clamp_limit = inf; fa.n_tok = R; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

    std::vector<float> ref_simt;
    {
        HybridTcGuard hguard(0);
        p::poly_moe_fused_set_tiled(1);
        cudaStream_t s_ref = nullptr;
        ck(cudaStreamCreateWithFlags(&s_ref, cudaStreamNonBlocking), "rel ref stream");
        quantize_q8_1_rows(d_x, d_xq, n_embd, R, xq_row, s_ref);
        ck(cudaMemsetAsync(d_out, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), s_ref), "rel zero ref");
        p::poly_moe_fused_run(12, 14, fa, s_ref);
        ref_simt = download(d_out, static_cast<size_t>(rr) * n_embd);
        ck(cudaStreamDestroy(s_ref), "rel ref destroy");
    }

    HybridTcGuard hguard(1);
    p::poly_moe_fused_set_tiled(1);
    constexpr int kCycles = 16;  // strictly > legacy 8-slot static cap
    bool all_ok = true;
    for (int i = 0; i < kCycles; ++i) {
        cudaStream_t s = nullptr;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "rel loop stream");
        p::poly_moe_hybrid_tc_prepare(p::kPolyMoeMaxGroupSlots, n_ff, s);
        ck(cudaMemsetAsync(d_out, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), s), "rel loop zero");
        const bool ok = p::poly_moe_fused_run(12, 14, fa, s);
        if (!ok) all_ok = false;
        if (i == 0 || i == kCycles - 1) {
            const auto got = download(d_out, static_cast<size_t>(rr) * n_embd);
            check_compare(i == 0 ? "HYB_TC release-loop cycle 0 vs SIMT" : "HYB_TC release-loop cycle 15 vs SIMT",
                          ref_simt, got, false);
        }
        p::poly_moe_hybrid_tc_release(s);
        p::poly_moe_hybrid_tc_release(s);  // idempotent no-op second release
        ck(cudaStreamDestroy(s), "rel loop destroy");
    }
    if (!all_ok) {
        std::fprintf(stderr, "HYB_TC release-loop: poly_moe_fused_run returned false\n");
        ++g_failures;
    } else {
        std::printf("%-58s ok\n", "HYB_TC stream create/prepare/release 16-cycle loop");
    }
    p::poly_moe_fused_set_tiled(-1);

    cudaFree(const_cast<void**>(d_tab));
    for (void* b : blobs) cudaFree(b);
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_xq); cudaFree(d_hq); cudaFree(d_grp); cudaFree(d_out);
}

void run_q6k_down_sm120_test(std::mt19937& rng, cudaStream_t st) {
    namespace q6s = strata::poly::q6k_down_sm120;
    namespace cd = strata::poly::cuda_detail;

    auto chk = [](bool cond, const char* msg) {
        if (!cond) {
            std::printf("%-58s FAIL\n", msg);
            ++g_failures;
        }
    };

    // 1) Pure eligibility whitelist & rollback predicate tests.
    cd::CudaHwTopo t_120{};
    t_120.sm_major = 12;
    t_120.sm_minor = 0;
    t_120.sm_count = 188;
    t_120.total_vram_bytes = uint64_t(96) << 30;
    cd::CudaTierDefaults td_on{};
    td_on.cuda_moe_tiled = true;

    for (int r = 3; r <= 8; ++r) {
        chk(q6s::eligible_pure(t_120, true, true, 14, r, 2048, 512, -1), "q6k_sm120 eligible R in [3..8]");
    }
    chk(!q6s::eligible_pure(t_120, true, true, 14, 0, 2048, 512, -1), "q6k_sm120 reject R=0");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 1, 2048, 512, -1), "q6k_sm120 reject R=1");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 2, 2048, 512, -1), "q6k_sm120 reject R=2");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 9, 2048, 512, -1), "q6k_sm120 reject R=9");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 16, 2048, 512, -1), "q6k_sm120 reject R=16");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 64, 2048, 512, -1), "q6k_sm120 reject R=64");
    chk(!q6s::eligible_pure(t_120, true, false, 14, 4, 2048, 512, -1), "q6k_sm120 reject AUTOTUNE=0");
    chk(!q6s::eligible_pure(t_120, false, true, 14, 4, 2048, 512, -1), "q6k_sm120 reject !residency_verified");
    chk(!q6s::eligible_pure(t_120, true, true, 13, 4, 2048, 512, -1), "q6k_sm120 reject Q5_K");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 4, 4096, 512, -1), "q6k_sm120 reject n_embd=4096");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 4, 2048, 1024, -1), "q6k_sm120 reject n_ff=1024");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 4, 2048, 512, 0), "q6k_sm120 reject nt512_ov=0");
    chk(!q6s::eligible_pure(t_120, true, true, 14, 4, 2048, 512, 1), "q6k_sm120 reject nt512_ov=1");

    cd::CudaHwTopo t_89 = t_120; t_89.sm_major = 8; t_89.sm_minor = 9;
    chk(!q6s::eligible_pure(t_89, true, true, 14, 4, 2048, 512, -1), "q6k_sm120 reject sm_89");
    cd::CudaHwTopo t_121 = t_120; t_121.sm_minor = 1;
    chk(!q6s::eligible_pure(t_121, true, true, 14, 4, 2048, 512, -1), "q6k_sm120 reject sm_121");
    cd::CudaHwTopo t_win = t_120; t_win.is_windows = true; t_win.is_wddm = true;
    chk(!q6s::eligible_pure(t_win, true, true, 14, 4, 2048, 512, -1), "q6k_sm120 reject Windows WDDM");
    cd::CudaHwTopo t_small = t_120; t_small.total_vram_bytes = uint64_t(24) << 30;
    chk(!q6s::eligible_pure(t_small, true, true, 14, 4, 2048, 512, -1), "q6k_sm120 reject <80 GiB VRAM");

    // 2) GPU parity tests (only execute fast kernel when running on sm120-96g-linux hardware).
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = 0;
    }
    const auto& real_topo = cd::cuda_hw_topo(dev);
    if (!q6s::eligible_pure(real_topo, true, true, 14, 3, 2048, 512, -1)) {
        std::printf("%-58s skip (not sm120-96g-linux)\n", "q6k_down_sm120 GPU parity");
        return;
    }

    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 40;
    const int gu_type = 13, d_type = 14;  // UD-Q4_K_XL exact pair: Q5_K + Q6_K
    const size_t gu_bytes = k::native_mmvq_weight_bytes(gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(d_type, n_ff, n_embd);  // 860,160 B
    const float inf = std::numeric_limits<float>::infinity();

    // Tight allocation: down matrix ends at the EXACT byte boundary of cudaMalloc (tests row 2047 32B safety).
    std::vector<void*> d_blobs(static_cast<size_t>(n_expert), nullptr);
    std::vector<void*> d_blobs_unalign(static_cast<size_t>(n_expert), nullptr);
    std::vector<void*> d_blobs_align16(static_cast<size_t>(n_expert), nullptr);
    std::vector<void*> d_blobs_mix_raw(static_cast<size_t>(n_expert), nullptr);
    std::vector<void*> h_mix_ptrs(static_cast<size_t>(n_expert), nullptr);
    for (int e = 0; e < n_expert; ++e) {
        auto wg = make_random_weights(gu_type, n_embd, n_ff, rng);
        auto wu = make_random_weights(gu_type, n_embd, n_ff, rng);
        auto wd = make_random_weights(d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), wg.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
        d_blobs[static_cast<size_t>(e)] = upload(blob);

        std::vector<uint8_t> blob_u(gu2 + 2 + d_bytes, 0x5A);
        std::memcpy(blob_u.data(), wg.data(), gu_bytes);
        std::memcpy(blob_u.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob_u.data() + gu2 + 2, wd.data(), d_bytes);
        d_blobs_unalign[static_cast<size_t>(e)] = upload(blob_u);

        std::vector<uint8_t> blob_16(gu2 + 16 + d_bytes, 0xA5);
        std::memcpy(blob_16.data(), wg.data(), gu_bytes);
        std::memcpy(blob_16.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob_16.data() + gu2 + 16, wd.data(), d_bytes);
        d_blobs_align16[static_cast<size_t>(e)] = upload(blob_16);

        // Mixed per-expert alignment table within one launch: 0 (32B), +4 (4B not 32B, safe for Q5_K half2 dm), +16 (16B not 32B).
        const size_t shift = (e % 3 == 0) ? 0u : ((e % 3 == 1) ? 4u : 16u);
        std::vector<uint8_t> blob_m(shift + gu2 + d_bytes, 0x3C);
        std::memcpy(blob_m.data() + shift, wg.data(), gu_bytes);
        std::memcpy(blob_m.data() + shift + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob_m.data() + shift + gu2, wd.data(), d_bytes);
        void* p_raw = upload(blob_m);
        d_blobs_mix_raw[static_cast<size_t>(e)] = p_raw;
        h_mix_ptrs[static_cast<size_t>(e)] = static_cast<uint8_t*>(p_raw) + shift;
    }
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(d_blobs));
    const void* const* d_table_u = reinterpret_cast<const void* const*>(upload(d_blobs_unalign));
    const void* const* d_table_16 = reinterpret_cast<const void* const*>(upload(d_blobs_align16));
    const void* const* d_table_mix = reinterpret_cast<const void* const*>(upload(h_mix_ptrs));

    const int max_n = 8, max_rr = max_n * n_used;
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    std::vector<float> h_x2(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    for (float& v : h_x2) v = nd(rng);
    float* d_x = upload(h_x);
    float* d_x2 = upload(h_x2);
    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_xq2 = nullptr, *d_hq = nullptr, *d_grp = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "q6s xq");
    ck(cudaMalloc(&d_xq2, static_cast<size_t>(max_n) * xq_row), "q6s xq2");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "q6s hq");
    ck(cudaMalloc(&d_grp, grp_cap), "q6s grp");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "q6s out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "q6s out_got");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);
    quantize_q8_1_rows(d_x2, d_xq2, n_embd, max_n, xq_row, st);

    const cd::CudaTierDefaults prev_td = cd::active_cuda_tier_defaults();
    auto poison_nan = [&](float* ptr, int rr) {
        // 0xFF bytes yield 0xFFFFFFFF (-NaN) for every float, catching any unwritten output element.
        ck(cudaMemsetAsync(ptr, 0xFF, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "q6s nan");
    };
    auto check_max_err = [&](const std::string& label, const std::vector<float>& ref, const std::vector<float>& got) {
        size_t bit_diff = 0;
        double max_abs = 0.0;
        bool bad = (ref.size() != got.size());
        for (size_t i = 0; !bad && i < ref.size(); ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
                bad = true;
                break;
            }
            if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++bit_diff;
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
        }
        bad = bad || (max_abs > 1e-4);
        std::printf("%-58s bit_diff=%-6zu max_abs=%.3e  %s\n",
                    label.c_str(), bit_diff, max_abs, bad ? "FAIL" : "ok");
        if (bad) ++g_failures;
    };

    const int kRs[] = {3, 4, 5, 6, 7, 8};
    for (int n_tok : kRs) {
        const int rr = n_tok * n_used;
        std::vector<int32_t> h_ids(static_cast<size_t>(rr));
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                if (u == 0) h_ids[static_cast<size_t>(t * n_used + u)] = 0;  // cn = n_tok (tests >4 and ==8)
                else if (u == 1 && t < std::max(1, n_tok - 2)) h_ids[static_cast<size_t>(t * n_used + u)] = 1;
                else h_ids[static_cast<size_t>(t * n_used + u)] = static_cast<int32_t>((t * 5 + u + 2) % n_expert);
            }
        }
        int32_t* d_ids = upload(h_ids);

        p::PolyMoeFusedArgs fa;
        fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
        fa.xq = d_xq; fa.hq = d_hq; fa.grp_buf = d_grp; fa.grp_bytes = grp_cap;
        fa.clamp_limit = inf; fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;
        fa.residency_verified = true;

        p::poly_moe_fused_set_nt512(-1);
        p::poly_moe_fused_set_force_group(-1);
        // Run on production default tiled=1 path (poly_moe_group_par_tiled_kernel<4>).
        p::poly_moe_fused_set_tiled(1);

        // Baseline: AUTOTUNE=0 atomic rollback (must NOT increment fast-path launch counter)
        cd::set_cuda_autotune_override_for_test(0);
        cd::set_active_cuda_tier_defaults(cd::CudaTierDefaults{});
        q6s::reset_launch_count_for_test();
        fa.out = d_out_ref;
        poison_nan(d_out_ref, rr);
        p::poly_moe_fused_run(gu_type, d_type, fa, st);
        chk(q6s::launch_count_for_test() == 0u, "q6k_sm120 AUTOTUNE=0 launch_count == 0");
        const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

        // Fast sm120-96g-linux path (must increment fast-path launch counter by 1)
        cd::set_cuda_autotune_override_for_test(1);
        cd::set_active_cuda_tier_defaults(td_on);
        q6s::reset_launch_count_for_test();
        fa.out = d_out_got;
        poison_nan(d_out_got, rr);
        p::poly_moe_fused_run(gu_type, d_type, fa, st);
        chk(q6s::launch_count_for_test() == 1u, "q6k_sm120 fast path launch_count == 1");
        const auto got = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        check_max_err("q6k_sm120 R=" + std::to_string(n_tok) + " tiled=1 tight-tail vs AUTOTUNE=0", ref, got);

        if (n_tok == 8) {
            // Negative guard: residency_verified=false MUST skip fast path
            fa.residency_verified = false;
            q6s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 0u, "q6k_sm120 residency_verified=false launch_count == 0");
            const auto got_nr = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 residency_verified=false fallback", ref, got_nr);
            fa.residency_verified = true;

            // Negative guard: tiled=0 (STRATA_POLY_CUDA_MOE_TILED=0) MUST skip fast path
            p::poly_moe_fused_set_tiled(0);
            q6s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 0u, "q6k_sm120 tiled=0 launch_count == 0");
            const auto got_t0 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 tiled=0 rollback", ref, got_t0);
            p::poly_moe_fused_set_tiled(1);

            // Hostile single-expert group (e1 - e0 == 64 -> 8 chunks of MAX_CN=8)
            std::vector<int32_t> h_one(static_cast<size_t>(rr), 7);
            int32_t* d_one = upload(h_one);
            fa.ids = d_one;
            cd::set_cuda_autotune_override_for_test(0);
            cd::set_active_cuda_tier_defaults(cd::CudaTierDefaults{});
            q6s::reset_launch_count_for_test();
            fa.out = d_out_ref;
            poison_nan(d_out_ref, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 0u, "q6k_sm120 hostile AUTOTUNE=0 launch_count == 0");
            const auto ref_one = download(d_out_ref, static_cast<size_t>(rr) * n_embd);
            cd::set_cuda_autotune_override_for_test(1);
            cd::set_active_cuda_tier_defaults(td_on);
            q6s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 1u, "q6k_sm120 hostile launch_count == 1");
            const auto got_one = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 hostile e1-e0=64 vs AUTOTUNE=0", ref_one, got_one);
            cudaFree(d_one);

            // Unaligned down_off (+2) per-expert fallback test (kernel launches & falls back inside CTA)
            fa.ids = d_ids;
            fa.table = d_table_u;
            fa.down_off = gu2 + 2;
            cd::set_cuda_autotune_override_for_test(1);
            cd::set_active_cuda_tier_defaults(td_on);
            q6s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 1u, "q6k_sm120 down_off=+2 launch_count == 1");
            const auto got_u = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 unaligned down_off=+2 fallback", ref, got_u);

            // 16B-aligned but NOT 32B-aligned down_off (+16): MUST take scalar fallback with zero OOB!
            fa.table = d_table_16;
            fa.down_off = gu2 + 16;
            q6s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 1u, "q6k_sm120 down_off=+16 launch_count == 1");
            const auto got_16 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 align16-not-32 down_off=+16 fallback", ref, got_16);

            // Mixed 32B / 4B / 16B aligned expert pointers within ONE poly_moe_fused_run launch
            fa.table = d_table_mix;
            fa.down_off = gu2;
            q6s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 1u, "q6k_sm120 mixed-align launch_count == 1");
            const auto got_mix = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 mixed 32B/4B/16B table in one launch", ref, got_mix);
            fa.table = d_table;
            fa.down_off = gu2;

            // Caller-provided grp_ready=true preserves PolyMoeGroups and matches baseline
            p::poly_moe_group_run(d_ids, rr, n_used, d_grp, st);
            p::PolyMoeGroups grp_before{};
            ck(cudaDeviceSynchronize(), "q6s grp sync");
            ck(cudaMemcpy(&grp_before, d_grp, sizeof(grp_before), cudaMemcpyDeviceToHost), "q6s grp d2h0");
            fa.grp_ready = true;
            q6s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 1u, "q6k_sm120 grp_ready=true launch_count == 1");
            const auto got_gr = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            p::PolyMoeGroups grp_after{};
            ck(cudaMemcpy(&grp_after, d_grp, sizeof(grp_after), cudaMemcpyDeviceToHost), "q6s grp d2h1");
            chk(std::memcmp(&grp_before, &grp_after, sizeof(grp_before)) == 0,
                "q6k_sm120 R=8 grp_ready preserves PolyMoeGroups");
            check_max_err("q6k_sm120 R=8 grp_ready=true vs AUTOTUNE=0", ref, got_gr);
            fa.grp_ready = false;

            // Forced ungrouped vs grouped on fast path
            p::poly_moe_fused_set_force_group(0);
            q6s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q6s::launch_count_for_test() == 1u, "q6k_sm120 force_group=0 launch_count == 1");
            const auto got_ug = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 force_group=0 vs AUTOTUNE=0", ref, got_ug);
            p::poly_moe_fused_set_force_group(-1);

            // CUDA Graph capture & two replays with mutated d_ids AND d_xq (poisoning d_hq and d_out_got)
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t gexec = nullptr;
            q6s::reset_launch_count_for_test();
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "q6s cap begin");
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            ck(cudaStreamEndCapture(st, &graph), "q6s cap end");
            chk(q6s::launch_count_for_test() == 1u, "q6k_sm120 CUDA Graph capture launch_count == 1");
            ck(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0), "q6s graph inst");
            poison_nan(d_out_got, rr);
            ck(cudaGraphLaunch(gexec, st), "q6s graph launch 1");
            const auto got_g1 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 CUDA Graph replay 1 vs AUTOTUNE=0", ref, got_g1);

            // Mutate d_ids and d_xq in-place, poison d_hq and d_out_got, replay 2, compare vs AUTOTUNE=0 eager
            std::vector<int32_t> h_ids2(static_cast<size_t>(rr));
            for (int t = 0; t < n_tok; ++t) {
                for (int u = 0; u < n_used; ++u) {
                    h_ids2[static_cast<size_t>(t * n_used + u)] =
                        (u == 0) ? 3 : ((u == 1 && t < 5) ? 9 : static_cast<int32_t>((t * 7 + u * 3 + 11) % n_expert));
                }
            }
            ck(cudaMemcpyAsync(d_ids, h_ids2.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st), "q6s ids2");
            ck(cudaMemcpyAsync(d_xq, d_xq2, static_cast<size_t>(max_n) * xq_row,
                               cudaMemcpyDeviceToDevice, st), "q6s xq2");
            ck(cudaMemsetAsync(d_hq, 0xFF, static_cast<size_t>(rr) * hq_row, st), "q6s poison hq");
            poison_nan(d_out_got, rr);
            ck(cudaGraphLaunch(gexec, st), "q6s graph launch 2");
            const auto got_g2 = download(d_out_got, static_cast<size_t>(rr) * n_embd);

            cd::set_cuda_autotune_override_for_test(0);
            cd::set_active_cuda_tier_defaults(cd::CudaTierDefaults{});
            fa.out = d_out_ref;
            poison_nan(d_out_ref, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            const auto ref_g2 = download(d_out_ref, static_cast<size_t>(rr) * n_embd);
            check_max_err("q6k_sm120 R=8 Graph replay 2 mutated ids+xq", ref_g2, got_g2);

            // Restore d_xq for any subsequent work
            quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);
            cudaGraphExecDestroy(gexec);
            cudaGraphDestroy(graph);
        }
        cudaFree(d_ids);
    }

    cd::set_cuda_autotune_override_for_test(-1);
    cd::set_active_cuda_tier_defaults(prev_td);
    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(const_cast<void**>(d_table));
    cudaFree(const_cast<void**>(d_table_u));
    cudaFree(const_cast<void**>(d_table_16));
    cudaFree(const_cast<void**>(d_table_mix));
    for (void* b : d_blobs) cudaFree(b);
    for (void* b : d_blobs_unalign) cudaFree(b);
    for (void* b : d_blobs_align16) cudaFree(b);
    for (void* b : d_blobs_mix_raw) cudaFree(b);
    cudaFree(d_x); cudaFree(d_x2); cudaFree(d_xq); cudaFree(d_xq2); cudaFree(d_hq); cudaFree(d_grp);
    cudaFree(d_out_ref); cudaFree(d_out_got);
}

void run_q5k_down_sm120_test(std::mt19937& rng, cudaStream_t st) {
    namespace q5s = strata::poly::q5k_down_sm120;
    namespace cd = strata::poly::cuda_detail;

    auto chk = [](bool cond, const char* msg) {
        if (!cond) {
            std::printf("%-58s FAIL\n", msg);
            ++g_failures;
        }
    };

    // 1) Pure eligibility whitelist & rollback predicate tests.
    cd::CudaHwTopo t_120{};
    t_120.sm_major = 12;
    t_120.sm_minor = 0;
    t_120.sm_count = 188;
    t_120.total_vram_bytes = uint64_t(96) << 30;
    cd::CudaTierDefaults td_on{};
    td_on.cuda_moe_tiled = true;

    for (int r = 3; r <= 8; ++r) {
        chk(q5s::eligible_pure(t_120, true, true, 13, r, 2048, 512, -1), "q5k_sm120 eligible R in [3..8]");
    }
    chk(!q5s::eligible_pure(t_120, true, true, 13, 0, 2048, 512, -1), "q5k_sm120 reject R=0");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 1, 2048, 512, -1), "q5k_sm120 reject R=1");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 2, 2048, 512, -1), "q5k_sm120 reject R=2");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 9, 2048, 512, -1), "q5k_sm120 reject R=9");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 16, 2048, 512, -1), "q5k_sm120 reject R=16");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 64, 2048, 512, -1), "q5k_sm120 reject R=64");
    chk(!q5s::eligible_pure(t_120, true, false, 13, 4, 2048, 512, -1), "q5k_sm120 reject AUTOTUNE=0");
    chk(!q5s::eligible_pure(t_120, false, true, 13, 4, 2048, 512, -1), "q5k_sm120 reject !residency_verified");
    chk(!q5s::eligible_pure(t_120, true, true, 14, 4, 2048, 512, -1), "q5k_sm120 reject Q6_K");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 4, 4096, 512, -1), "q5k_sm120 reject n_embd=4096");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 4, 2048, 1024, -1), "q5k_sm120 reject n_ff=1024");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 4, 2048, 512, 0), "q5k_sm120 reject nt512_ov=0");
    chk(!q5s::eligible_pure(t_120, true, true, 13, 4, 2048, 512, 1), "q5k_sm120 reject nt512_ov=1");

    cd::CudaHwTopo t_89 = t_120; t_89.sm_major = 8; t_89.sm_minor = 9;
    chk(!q5s::eligible_pure(t_89, true, true, 13, 4, 2048, 512, -1), "q5k_sm120 reject sm_89");
    cd::CudaHwTopo t_121 = t_120; t_121.sm_minor = 1;
    chk(!q5s::eligible_pure(t_121, true, true, 13, 4, 2048, 512, -1), "q5k_sm120 reject sm_121");
    cd::CudaHwTopo t_win = t_120; t_win.is_windows = true; t_win.is_wddm = true;
    chk(!q5s::eligible_pure(t_win, true, true, 13, 4, 2048, 512, -1), "q5k_sm120 reject Windows WDDM");
    cd::CudaHwTopo t_small = t_120; t_small.total_vram_bytes = uint64_t(24) << 30;
    chk(!q5s::eligible_pure(t_small, true, true, 13, 4, 2048, 512, -1), "q5k_sm120 reject <80 GiB VRAM");

    // 2) GPU parity tests (only execute fast kernel when running on sm120-96g-linux hardware).
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = 0;
    }
    const auto& real_topo = cd::cuda_hw_topo(dev);
    if (!q5s::eligible_pure(real_topo, true, true, 13, 3, 2048, 512, -1)) {
        std::printf("%-58s skip (not sm120-96g-linux)\n", "q5k_down_sm120 GPU parity");
        return;
    }

    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 40;
    const int gu_type = 13, d_type = 13;  // UD-Q4_K_XL exact pair: Q5_K + Q5_K
    const size_t gu_bytes = k::native_mmvq_weight_bytes(gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(d_type, n_ff, n_embd);  // 720,896 B
    const float inf = std::numeric_limits<float>::infinity();

    std::vector<void*> d_blobs(static_cast<size_t>(n_expert), nullptr);
    std::vector<void*> d_blobs_unalign(static_cast<size_t>(n_expert), nullptr);
    std::vector<void*> d_blobs_align16(static_cast<size_t>(n_expert), nullptr);
    std::vector<void*> d_blobs_mix_raw(static_cast<size_t>(n_expert), nullptr);
    std::vector<void*> h_mix_ptrs(static_cast<size_t>(n_expert), nullptr);
    for (int e = 0; e < n_expert; ++e) {
        auto wg = make_random_weights(gu_type, n_embd, n_ff, rng);
        auto wu = make_random_weights(gu_type, n_embd, n_ff, rng);
        auto wd = make_random_weights(d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), wg.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
        d_blobs[static_cast<size_t>(e)] = upload(blob);

        std::vector<uint8_t> blob_u(gu2 + 2 + d_bytes, 0x5A);
        std::memcpy(blob_u.data(), wg.data(), gu_bytes);
        std::memcpy(blob_u.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob_u.data() + gu2 + 2, wd.data(), d_bytes);
        d_blobs_unalign[static_cast<size_t>(e)] = upload(blob_u);

        std::vector<uint8_t> blob_16(gu2 + 16 + d_bytes, 0xA5);
        std::memcpy(blob_16.data(), wg.data(), gu_bytes);
        std::memcpy(blob_16.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob_16.data() + gu2 + 16, wd.data(), d_bytes);
        d_blobs_align16[static_cast<size_t>(e)] = upload(blob_16);

        // Mixed per-expert alignment table within one launch: 0 (32B), +4 (4B not 32B, safe for Q5_K half2 dm), +16 (16B not 32B).
        const size_t shift = (e % 3 == 0) ? 0u : ((e % 3 == 1) ? 4u : 16u);
        std::vector<uint8_t> blob_m(shift + gu2 + d_bytes, 0x3C);
        std::memcpy(blob_m.data() + shift, wg.data(), gu_bytes);
        std::memcpy(blob_m.data() + shift + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob_m.data() + shift + gu2, wd.data(), d_bytes);
        void* p_raw = upload(blob_m);
        d_blobs_mix_raw[static_cast<size_t>(e)] = p_raw;
        h_mix_ptrs[static_cast<size_t>(e)] = static_cast<uint8_t*>(p_raw) + shift;
    }
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(d_blobs));
    const void* const* d_table_u = reinterpret_cast<const void* const*>(upload(d_blobs_unalign));
    const void* const* d_table_16 = reinterpret_cast<const void* const*>(upload(d_blobs_align16));
    const void* const* d_table_mix = reinterpret_cast<const void* const*>(upload(h_mix_ptrs));

    const int max_n = 8, max_rr = max_n * n_used;
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    std::vector<float> h_x2(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    for (float& v : h_x2) v = nd(rng);
    float* d_x = upload(h_x);
    float* d_x2 = upload(h_x2);
    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_xq2 = nullptr, *d_hq = nullptr, *d_grp = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "q5s xq");
    ck(cudaMalloc(&d_xq2, static_cast<size_t>(max_n) * xq_row), "q5s xq2");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "q5s hq");
    ck(cudaMalloc(&d_grp, grp_cap), "q5s grp");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "q5s out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "q5s out_got");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);
    quantize_q8_1_rows(d_x2, d_xq2, n_embd, max_n, xq_row, st);

    const cd::CudaTierDefaults prev_td = cd::active_cuda_tier_defaults();
    auto poison_nan = [&](float* ptr, int rr) {
        ck(cudaMemsetAsync(ptr, 0xFF, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "q5s nan");
    };
    auto check_max_err = [&](const std::string& label, const std::vector<float>& ref, const std::vector<float>& got) {
        size_t bit_diff = 0;
        double max_abs = 0.0;
        bool bad = (ref.size() != got.size());
        for (size_t i = 0; !bad && i < ref.size(); ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
                bad = true;
                break;
            }
            if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++bit_diff;
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
        }
        bad = bad || (bit_diff > 0) || (max_abs > 0.0);
        std::printf("%-58s bit_diff=%-6zu max_abs=%.3e  %s\n",
                    label.c_str(), bit_diff, max_abs, bad ? "FAIL" : "ok");
        if (bad) ++g_failures;
    };

    const int kRs[] = {3, 4, 5, 6, 7, 8};
    for (int n_tok : kRs) {
        const int rr = n_tok * n_used;
        std::vector<int32_t> h_ids(static_cast<size_t>(rr));
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                if (u == 0) h_ids[static_cast<size_t>(t * n_used + u)] = 0;
                else if (u == 1 && t < std::max(1, n_tok - 2)) h_ids[static_cast<size_t>(t * n_used + u)] = 1;
                else h_ids[static_cast<size_t>(t * n_used + u)] = static_cast<int32_t>((t * 5 + u + 2) % n_expert);
            }
        }
        int32_t* d_ids = upload(h_ids);

        p::PolyMoeFusedArgs fa;
        fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
        fa.xq = d_xq; fa.hq = d_hq; fa.grp_buf = d_grp; fa.grp_bytes = grp_cap;
        fa.clamp_limit = inf; fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;
        fa.residency_verified = true;

        p::poly_moe_fused_set_nt512(-1);
        p::poly_moe_fused_set_force_group(-1);
        p::poly_moe_fused_set_tiled(1);

        cd::set_cuda_autotune_override_for_test(0);
        cd::set_active_cuda_tier_defaults(cd::CudaTierDefaults{});
        q5s::reset_launch_count_for_test();
        fa.out = d_out_ref;
        poison_nan(d_out_ref, rr);
        p::poly_moe_fused_run(gu_type, d_type, fa, st);
        chk(q5s::launch_count_for_test() == 0u, "q5k_sm120 AUTOTUNE=0 launch_count == 0");
        const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

        cd::set_cuda_autotune_override_for_test(1);
        cd::set_active_cuda_tier_defaults(td_on);
        q5s::reset_launch_count_for_test();
        fa.out = d_out_got;
        poison_nan(d_out_got, rr);
        p::poly_moe_fused_run(gu_type, d_type, fa, st);
        chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 fast path launch_count == 1");
        const auto got = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        check_max_err("q5k_sm120 R=" + std::to_string(n_tok) + " tiled=1 tight-tail vs AUTOTUNE=0", ref, got);

        if (n_tok == 8) {
            fa.residency_verified = false;
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 0u, "q5k_sm120 residency_verified=false launch_count == 0");
            const auto got_nr = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 residency_verified=false fallback", ref, got_nr);
            fa.residency_verified = true;

            p::poly_moe_fused_set_tiled(0);
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 0u, "q5k_sm120 tiled=0 launch_count == 0");
            const auto got_t0 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 tiled=0 rollback", ref, got_t0);
            p::poly_moe_fused_set_tiled(1);

            std::vector<int32_t> h_one(static_cast<size_t>(rr), 7);
            int32_t* d_one = upload(h_one);
            p::poly_moe_group_run(d_one, rr, n_used, d_grp, st);
            p::PolyMoeGroups grp_one{};
            ck(cudaDeviceSynchronize(), "q5s grp_one sync");
            ck(cudaMemcpy(&grp_one, d_grp, sizeof(grp_one), cudaMemcpyDeviceToHost), "q5s grp_one d2h");
            chk(grp_one.n_groups == 1 && grp_one.grp_start[0] == 0 && grp_one.grp_start[1] == rr,
                "q5k_sm120 hostile e1-e0=64 truly single group");
            fa.ids = d_one;
            fa.grp_ready = true;
            cd::set_cuda_autotune_override_for_test(0);
            cd::set_active_cuda_tier_defaults(cd::CudaTierDefaults{});
            q5s::reset_launch_count_for_test();
            fa.out = d_out_ref;
            poison_nan(d_out_ref, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 0u, "q5k_sm120 hostile AUTOTUNE=0 launch_count == 0");
            const auto ref_one = download(d_out_ref, static_cast<size_t>(rr) * n_embd);
            cd::set_cuda_autotune_override_for_test(1);
            cd::set_active_cuda_tier_defaults(td_on);
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 hostile launch_count == 1");
            const auto got_one = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 hostile e1-e0=64 grp_ready vs AUTOTUNE=0", ref_one, got_one);

            fa.table = d_table_u;
            fa.down_off = gu2 + 2;
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 hostile down_off=+2 launch_count == 1");
            const auto got_one_u = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 hostile e1-e0=64 down_off=+2 grp_ready", ref_one, got_one_u);
            fa.grp_ready = false;
            fa.table = d_table;
            fa.down_off = gu2;
            cudaFree(d_one);

            fa.ids = d_ids;
            fa.table = d_table_u;
            fa.down_off = gu2 + 2;
            cd::set_cuda_autotune_override_for_test(1);
            cd::set_active_cuda_tier_defaults(td_on);
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 down_off=+2 launch_count == 1");
            const auto got_u = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 unaligned down_off=+2 fallback", ref, got_u);

            fa.table = d_table_16;
            fa.down_off = gu2 + 16;
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 down_off=+16 launch_count == 1");
            const auto got_16 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 align16-not-32 down_off=+16 fallback", ref, got_16);

            fa.table = d_table_mix;
            fa.down_off = gu2;
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 mixed-align launch_count == 1");
            const auto got_mix = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 mixed 32B/4B/16B table in one launch", ref, got_mix);
            fa.table = d_table;
            fa.down_off = gu2;

            p::poly_moe_group_run(d_ids, rr, n_used, d_grp, st);
            p::PolyMoeGroups grp_before{};
            ck(cudaDeviceSynchronize(), "q5s grp sync");
            ck(cudaMemcpy(&grp_before, d_grp, sizeof(grp_before), cudaMemcpyDeviceToHost), "q5s grp d2h0");
            fa.grp_ready = true;
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 grp_ready=true launch_count == 1");
            const auto got_gr = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            p::PolyMoeGroups grp_after{};
            ck(cudaMemcpy(&grp_after, d_grp, sizeof(grp_after), cudaMemcpyDeviceToHost), "q5s grp d2h1");
            chk(std::memcmp(&grp_before, &grp_after, sizeof(grp_before)) == 0,
                "q5k_sm120 R=8 grp_ready preserves PolyMoeGroups");
            check_max_err("q5k_sm120 R=8 grp_ready=true vs AUTOTUNE=0", ref, got_gr);
            fa.grp_ready = false;

            p::poly_moe_fused_set_force_group(0);
            q5s::reset_launch_count_for_test();
            fa.out = d_out_got;
            poison_nan(d_out_got, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 force_group=0 launch_count == 1");
            const auto got_ug = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 force_group=0 vs AUTOTUNE=0", ref, got_ug);
            p::poly_moe_fused_set_force_group(-1);

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t gexec = nullptr;
            q5s::reset_launch_count_for_test();
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "q5s cap begin");
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            ck(cudaStreamEndCapture(st, &graph), "q5s cap end");
            chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 CUDA Graph capture launch_count == 1");
            ck(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0), "q5s graph inst");
            poison_nan(d_out_got, rr);
            ck(cudaGraphLaunch(gexec, st), "q5s graph launch 1");
            const auto got_g1 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 CUDA Graph replay 1 vs AUTOTUNE=0", ref, got_g1);

            std::vector<int32_t> h_ids2(static_cast<size_t>(rr));
            for (int t = 0; t < n_tok; ++t) {
                for (int u = 0; u < n_used; ++u) {
                    h_ids2[static_cast<size_t>(t * n_used + u)] =
                        (u == 0) ? 3 : ((u == 1 && t < 5) ? 9 : static_cast<int32_t>((t * 7 + u * 3 + 11) % n_expert));
                }
            }
            ck(cudaMemcpyAsync(d_ids, h_ids2.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st), "q5s ids2");
            ck(cudaMemcpyAsync(d_xq, d_xq2, static_cast<size_t>(max_n) * xq_row,
                               cudaMemcpyDeviceToDevice, st), "q5s xq2");
            ck(cudaMemsetAsync(d_hq, 0xFF, static_cast<size_t>(rr) * hq_row, st), "q5s poison hq");
            poison_nan(d_out_got, rr);
            ck(cudaGraphLaunch(gexec, st), "q5s graph launch 2");
            const auto got_g2 = download(d_out_got, static_cast<size_t>(rr) * n_embd);

            cd::set_cuda_autotune_override_for_test(0);
            cd::set_active_cuda_tier_defaults(cd::CudaTierDefaults{});
            fa.out = d_out_ref;
            poison_nan(d_out_ref, rr);
            p::poly_moe_fused_run(gu_type, d_type, fa, st);
            const auto ref_g2 = download(d_out_ref, static_cast<size_t>(rr) * n_embd);
            check_max_err("q5k_sm120 R=8 Graph replay 2 mutated ids+xq", ref_g2, got_g2);

            quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);
            cudaGraphExecDestroy(gexec);
            cudaGraphDestroy(graph);

            int pdl_dev = 0;
            ck(cudaGetDevice(&pdl_dev), "q5s pdl getdev");
            const auto& dev_topo = cd::cuda_hw_topo(pdl_dev);
            if (dev_topo.sm_major >= 9) {
                struct PdlScopeGuard {
                    bool prev;
                    explicit PdlScopeGuard(bool on) : prev(k::pdl_scope()) { k::pdl_scope() = on; }
                    ~PdlScopeGuard() { k::pdl_scope() = prev; }
                };
                ck(cudaMemcpyAsync(d_ids, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st), "q5s pdl ids1");
                cd::set_cuda_autotune_override_for_test(1);
                cd::set_active_cuda_tier_defaults(td_on);
                fa.out = d_out_got;
                cudaGraph_t pgraph = nullptr;
                cudaGraphExec_t pexec = nullptr;
                {
                    PdlScopeGuard pdl_guard(true);
                    q5s::reset_launch_count_for_test();
                    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "q5s pdl cap begin");
                    p::poly_moe_fused_run(gu_type, d_type, fa, st);
                    ck(cudaStreamEndCapture(st, &pgraph), "q5s pdl cap end");
                    chk(q5s::launch_count_for_test() == 1u, "q5k_sm120 PDL Graph capture launch_count == 1");
                }
                ck(cudaGraphInstantiate(&pexec, pgraph, nullptr, nullptr, 0), "q5s pdl graph inst");
                poison_nan(d_out_got, rr);
                ck(cudaGraphLaunch(pexec, st), "q5s pdl graph launch 1");
                const auto got_pg1 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
                check_max_err("q5k_sm120 R=8 PDL Graph replay 1 vs AUTOTUNE=0", ref, got_pg1);

                ck(cudaMemcpyAsync(d_ids, h_ids2.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st), "q5s pdl ids2");
                ck(cudaMemcpyAsync(d_xq, d_xq2, static_cast<size_t>(max_n) * xq_row,
                                   cudaMemcpyDeviceToDevice, st), "q5s pdl xq2");
                ck(cudaMemsetAsync(d_hq, 0xFF, static_cast<size_t>(rr) * hq_row, st), "q5s pdl poison hq");
                poison_nan(d_out_got, rr);
                ck(cudaGraphLaunch(pexec, st), "q5s pdl graph launch 2");
                const auto got_pg2 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
                check_max_err("q5k_sm120 R=8 PDL Graph replay 2 mutated ids+xq", ref_g2, got_pg2);

                quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);
                cudaGraphExecDestroy(pexec);
                cudaGraphDestroy(pgraph);
            }
        }
        cudaFree(d_ids);
    }

    cd::set_cuda_autotune_override_for_test(-1);
    cd::set_active_cuda_tier_defaults(prev_td);
    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(const_cast<void**>(d_table));
    cudaFree(const_cast<void**>(d_table_u));
    cudaFree(const_cast<void**>(d_table_16));
    cudaFree(const_cast<void**>(d_table_mix));
    for (void* b : d_blobs) cudaFree(b);
    for (void* b : d_blobs_unalign) cudaFree(b);
    for (void* b : d_blobs_align16) cudaFree(b);
    for (void* b : d_blobs_mix_raw) cudaFree(b);
    cudaFree(d_x); cudaFree(d_x2); cudaFree(d_xq); cudaFree(d_xq2); cudaFree(d_hq); cudaFree(d_grp);
    cudaFree(d_out_ref); cudaFree(d_out_got);
}

void run_kquant_nt512_parity_suite(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 512, n_pool = 16;
    const int max_n = 64;
    const int max_rr = max_n * n_used;
    const float inf = std::numeric_limits<float>::infinity();
    const int kNs[] = {1, 4, 8, 32, 64};
    const FormatCase kFmts[] = {
        {8,  8,  "Q8_0"},
        {12, 14, "Q4_K+Q6_K"},
        {13, 13, "Q5_K"},
        {14, 14, "Q6_K"},
        {21, 21, "IQ3_S"},
        {12, 21, "Q4_K+IQ3_S"},
        {21, 14, "IQ3_S+Q6_K"},
    };

    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    const size_t grp_cap = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp_ref = nullptr, *d_grp_got = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "kq512 xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * hq_row), "kq512 hq");
    ck(cudaMalloc(&d_grp_ref, grp_cap), "kq512 grp_ref");
    ck(cudaMalloc(&d_grp_got, grp_cap), "kq512 grp_got");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "kq512 out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "kq512 out_got");
    ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "kq512 ids");
    quantize_q8_1_rows(d_x, d_xq, n_embd, max_n, xq_row, st);

    p::poly_moe_fused_set_q3_opt(0);
    for (const FormatCase& fc : kFmts) {
        const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
        const size_t gu2 = 2 * gu_bytes;
        const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
        std::vector<void*> d_blobs(static_cast<size_t>(n_pool), nullptr);
        for (int b = 0; b < n_pool; ++b) {
            auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
            std::vector<uint8_t> blob(gu2 + d_bytes);
            std::memcpy(blob.data(), wg.data(), gu_bytes);
            std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
            std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
            d_blobs[static_cast<size_t>(b)] = upload(blob);
        }
        std::vector<void*> h_table(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) h_table[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e % n_pool)];
        const void* const* d_table = reinterpret_cast<const void* const*>(upload(h_table));

        for (int n_tok : kNs) {
            const int rr = n_tok * n_used;
            const auto h_ids = make_skew_ids(n_tok, n_used, rng);
            ck(cudaMemcpyAsync(d_ids, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st),
               "h2d kq512 ids");
            p::PolyMoeFusedArgs fa;
            fa.table = d_table;
            fa.ids = d_ids;
            fa.up_off = gu_bytes;
            fa.down_off = gu2;
            fa.xq = d_xq;
            fa.hq = d_hq;
            fa.grp_bytes = grp_cap;
            fa.clamp_limit = inf;
            fa.n_tok = n_tok;
            fa.n_used = n_used;
            fa.n_embd = n_embd;
            fa.n_ff = n_ff;

            for (int tiled_mode : {0, 1}) {
                p::poly_moe_fused_set_nt512(-1);
                p::poly_moe_fused_set_force_group(-1);
                p::poly_moe_fused_set_tiled(tiled_mode);

                p::poly_moe_fused_set_kquant_nt512(0);
                fa.out = d_out_ref;
                fa.grp_buf = d_grp_ref;
                ck(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "kq512 zero ref");
                if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
                    std::fprintf(stderr, "poly_moe_fused_run(kq_nt512=0) returned false for %s\n", fc.name);
                    ++g_failures;
                    continue;
                }
                const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

                p::poly_moe_fused_set_kquant_nt512(1);
                fa.out = d_out_got;
                fa.grp_buf = d_grp_got;
                ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "kq512 zero got");
                if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
                    std::fprintf(stderr, "poly_moe_fused_run(kq_nt512=1) returned false for %s\n", fc.name);
                    ++g_failures;
                    continue;
                }
                const auto got = download(d_out_got, static_cast<size_t>(rr) * n_embd);
                const std::string tag = std::string("KQ_NT512 ") + fc.name + " n=" + std::to_string(n_tok) +
                                        " tiled=" + std::to_string(tiled_mode) + " (0-ULP)";
                check_compare(tag, ref, got, true);
            }
        }

        cudaFree(const_cast<void**>(d_table));
        for (void* b : d_blobs) cudaFree(b);
    }

    p::poly_moe_fused_set_q3_opt(-1);
    p::poly_moe_fused_set_kquant_nt512(-1);
    p::poly_moe_fused_set_tiled(-1);
    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_grp_ref); cudaFree(d_grp_got);
    cudaFree(d_out_ref); cudaFree(d_out_got); cudaFree(d_ids);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("poly_moe_grouped_test: no GPU (skip)\n");
        return 77;
    }
    bool bench = false;
    bool bench_q3 = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--bench-q3") == 0) bench_q3 = true;
        else if (std::strcmp(argv[i], "--bench-only") == 0) bench_only = true;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(0x5011u);
    const float inf = std::numeric_limits<float>::infinity();

    test_tiled_default_off();
    test_kquant_nt512_default_off();
    test_q3_opt_default_off();
    test_hybrid_tc_default_off();

    if (!bench_only) {

    // Isolate legacy SIMT & tiled 0-ULP suites from STRATA_POLY_CUDA_MOE_HYBRID_TC=1 in the environment.
    {
        HybridTcGuard force_simt(0);

        const FormatCase kCases[] = {
        {16, 16, "IQ2_XXS"},
        {17, 17, "IQ2_XS"},
        {22, 22, "IQ2_S"},
        {18, 18, "IQ3_XXS"},
        {21, 21, "IQ3_S"},
        {19, 19, "IQ1_S"},
        {29, 29, "IQ1_M"},
        {23, 23, "IQ4_XS"},
        {10, 10, "Q2_K"},
        {11, 11, "Q3_K"},
        {12, 12, "Q4_K"},
        {13, 13, "Q5_K"},
        {14, 14, "Q6_K"},
        {8,  8,  "Q8_0"},
        {17, 11, "IQ2_XS+Q3_K"},
        {12, 14, "Q4_K+Q6_K"},
    };

    for (const FormatCase& fc : kCases) {
        run_case(fc, 2048, 512, 10, 8, {1, 2, 4, 8}, inf, false, rng, st);
    }
    // Finite clamp + per-expert gate/up scales check on IQ2_XS and Q4_K.
    run_case({17, 17, "IQ2_XS(clamp+sc)"}, 512, 256, 6, 4, {1, 4}, 7.0f, true, rng, st);
    run_case({12, 12, "Q4_K(clamp+sc)"},   512, 256, 6, 4, {1, 4}, 7.0f, true, rng, st);
    // Wide batch grouping check: rr=96 (NTH=128) and rr=144 (NTH=256).
    run_case({17, 17, "IQ2_XS(grp256)"},   512, 256, 16, 8, {12, 18}, inf, false, rng, st);
    // Small Q8_0 shape hitting use_sub16 (n_items == 16) in poly_down_lds_kernel.
    run_case({8,  8,  "Q8_0(sub16)"},      256, 128, 12, 2, {1, 2, 4, 8}, inf, false, rng, st);
    // High-concurrency dedup test (rr = 128 and 256 -> poly_moe_group_kernel<256> and kLdsNt=8).
    run_case({12, 14, "Q4_K+Q6_K(hi-conc)"}, 2048, 512, 16, 8, {16, 32}, inf, false, rng, st);
    run_case({13, 13, "Q5_K(hi-conc)"},      2048, 512, 16, 8, {16, 32}, inf, false, rng, st);

    // Exact 8-groups-of-8 identical routing parity check (8 distinct experts, each with cn=8):
    // exercises exact cn=8 grouped-vs-ungrouped parity for Q4_K+Q6_K and Q5_K with strict 0-ULP grp vs ungrp.
    auto run_exact8x8 = [&](const FormatCase& fc) {
        const int n_embd = 2048, n_ff = 512, n_expert = 8, n_used = 8, n = 8, rr = 64;
        const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
        const size_t gu2 = 2 * gu_bytes;
        const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
        std::vector<void*> d_blobs(static_cast<size_t>(n_expert), nullptr);
        for (int e = 0; e < n_expert; ++e) {
            auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
            auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
            std::vector<uint8_t> blob(gu2 + d_bytes);
            std::memcpy(blob.data(), wg.data(), gu_bytes);
            std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
            std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
            d_blobs[static_cast<size_t>(e)] = upload(blob);
        }
        const void* const* d_table = reinterpret_cast<const void* const*>(upload(d_blobs));
        std::vector<int32_t> h_ids(static_cast<size_t>(rr));
        for (int t = 0; t < n; ++t) {
            for (int u = 0; u < n_used; ++u) h_ids[static_cast<size_t>(t * n_used + u)] = u;
        }
        int32_t* d_ids = upload(h_ids);

        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> h_x(static_cast<size_t>(n) * n_embd);
        for (float& v : h_x) v = nd(rng);
        float* d_x = upload(h_x);

        const size_t xq_row = k::native_q8_1_bytes(n_embd);
        const size_t hq_row = k::native_q8_1_bytes(n_ff);
        void *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr, *d_grp = nullptr;
        float *d_g = nullptr, *d_out_ref = nullptr, *d_out_got = nullptr;
        ck(cudaMalloc(&d_xq, static_cast<size_t>(n) * xq_row), "xq");
        ck(cudaMalloc(&d_hq_ref, static_cast<size_t>(rr) * hq_row), "hq_ref");
        ck(cudaMalloc(&d_hq_got, static_cast<size_t>(rr) * hq_row), "hq_got");
        ck(cudaMalloc(&d_grp, std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes)), "grp");
        ck(cudaMalloc(&d_g, static_cast<size_t>(rr) * 2 * n_ff * sizeof(float)), "g");
        ck(cudaMalloc(&d_out_ref, static_cast<size_t>(rr) * n_embd * sizeof(float)), "out_ref");
        ck(cudaMalloc(&d_out_got, static_cast<size_t>(rr) * n_embd * sizeof(float)), "out_got");
        k::native_quantize_q8_1(d_x, d_xq, n_embd, n, st);

        k::MmvqIds gu_ref{d_table, d_ids, 0, d_xq, xq_row, n_used, d_g, static_cast<size_t>(2 * n_ff),
                          false, nullptr, false};
        k::native_mmvq_ids(fc.gu_type, gu_ref, rr, n_embd, 2 * n_ff, st);
        p::ExpertScales es{nullptr, nullptr, d_ids};
        p::swiglu_clamp_q8_rows(d_g, d_hq_ref, n_ff, rr, inf, st, &es);
        k::MmvqIds dn_ref{d_table, d_ids, gu2, d_hq_ref, hq_row, 1, d_out_ref, static_cast<size_t>(n_embd),
                          false, nullptr, false};
        k::native_mmvq_ids(fc.d_type, dn_ref, rr, n_ff, n_embd, st);
        const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

        p::PolyMoeFusedArgs fa;
        fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
        fa.xq = d_xq; fa.hq = d_hq_got; fa.out = d_out_got; fa.grp_buf = d_grp;
        fa.grp_bytes = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
        fa.clamp_limit = inf; fa.n_tok = n; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

        const bool exact_vs_ref = is_iq_exact_type(fc.gu_type) && is_iq_exact_type(fc.d_type);
        p::poly_moe_fused_set_nt512(0);
        p::poly_moe_fused_set_force_group(-1);
        ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero");
        if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
            std::fprintf(stderr, "poly_moe_fused_run returned false for %s\n", fc.name);
            ++g_failures;
        }
        const auto got256 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        check_compare(std::string(fc.name) + " 2048x512 n=8(8x8) NT=256 vs ref", ref, got256, exact_vs_ref);

        p::poly_moe_fused_set_force_group(0);
        ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero");
        p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
        const auto got_ungrp = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        check_compare(std::string(fc.name) + " n=8(8x8) grp vs ungrp (0-ULP)", got_ungrp, got256, true);

        p::poly_moe_fused_set_nt512(-1);
        p::poly_moe_fused_set_force_group(-1);
        cudaFree(const_cast<void**>(d_table));
        for (void* b : d_blobs) cudaFree(b);
        cudaFree(d_ids); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq_ref);
        cudaFree(d_hq_got); cudaFree(d_grp); cudaFree(d_g); cudaFree(d_out_ref); cudaFree(d_out_got);
    };
    run_exact8x8({12, 14, "Q4_K+Q6_K(8x8)"});
    run_exact8x8({13, 13, "Q5_K(8x8)"});

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        run_tiled_parity_suite(rng, st);
        run_tiled_hostile_600_test(rng, st);
        run_tiled_cuda_graph_test(rng, st);
        run_tiled_wide4096_test(rng, st);
        run_tiled_max_smem_sgrid_test(rng, st);
        run_q3_opt_parity_suite(rng, st);
        run_kquant_nt512_parity_suite(rng, st);
        run_q6k_down_sm120_test(rng, st);
        run_q5k_down_sm120_test(rng, st);
#endif
    }

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    run_hybrid_tc_parity_suite(rng, st);
    run_hybrid_tc_cuda_graph_test(rng);
    run_hybrid_tc_multi_stream_test(rng);
    run_hybrid_tc_stream_release_loop_test(rng);
#endif
    }  // !bench_only

    if (bench) {
        const FormatCase kBench[] = {
            {17, 17, "IQ2_XS"},
            {17, 11, "IQ2_XS+Q3_K"},
            {21, 21, "IQ3_S"},
            {18, 18, "IQ3_XXS"},
            {11, 11, "Q3_K"},
            {23, 23, "IQ4_XS"},
            {12, 12, "Q4_K"},
            {13, 13, "Q5_K"},
            {14, 14, "Q6_K"},
            {12, 14, "Q4_K+Q6_K"},
            {8,  8,  "Q8_0"},
        };
        for (const FormatCase& fc : kBench) {
            run_bench(fc, 1, rng, st);
            run_bench(fc, 4, rng, st);
            run_bench(fc, 8, rng, st);
            run_bench(fc, 16, rng, st);
        }
    }

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (bench_q3) {
        const FormatCase kBenchQ3[] = {
            {21, 21, "IQ3_S"},
            {18, 18, "IQ3_XXS"},
            {11, 11, "Q3_K"},
            {23, 23, "IQ4_XS"},
            {12, 12, "Q4_K"},
            {13, 13, "Q5_K"},
            {14, 14, "Q6_K"},
            {8,  8,  "Q8_0"},
            {17, 11, "IQ2_XS+Q3_K"},
        };
        for (const FormatCase& fc : kBenchQ3) {
            run_bench_q3(fc, rng, st);
        }
    }
#else
    (void) bench_q3;
#endif

    ck(cudaStreamDestroy(st), "destroy");
    std::printf("poly_moe_grouped_test: %s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
