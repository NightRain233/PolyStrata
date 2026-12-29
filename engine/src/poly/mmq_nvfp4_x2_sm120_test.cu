// src/poly/mmq_nvfp4_x2_sm120_test.cu - Blackwell sm_120a 128x128 planar x2 MoE NVFP4 parity & edge-case tests.
#include "cuda_hw_topo.hpp"
#include "mmq.hpp"
#include "mmq_nvfp4_x2_sm120.hpp"
#include "nvfp4_x2.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

constexpr int kTypeNvfp4 = 40;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

template <typename T>
T* d_alloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
T* d_upload(const std::vector<T>& h) {
    T* p = d_alloc<T>(h.size());
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return p;
}

template <typename T>
std::vector<T> d_download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

// Fill synthetic NVFP4 weight blocks with valid UE4M3 scales (avoiding NaN 0x7f/0xff) and E2M1 codes.
std::vector<uint8_t> make_nvfp4_weights(size_t n_experts, int64_t w_rows, int64_t w_cols, size_t stride,
                                        std::mt19937& rng) {
    const size_t w_row = static_cast<size_t>(w_cols / x2::kBlock) * x2::kBlockBytes;
    std::vector<uint8_t> buf(n_experts * stride + 64u, 0);
    // Realistic UE4M3 scales in [0.03125, 0.375] (bits 0x18..0x2c, positive normal FP8 E4M3).
    std::uniform_int_distribution<int> sc_dist(0x18, 0x2c);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (size_t e = 0; e < n_experts; ++e) {
        for (int64_t r = 0; r < w_rows; ++r) {
            uint8_t* row = buf.data() + e * stride + static_cast<size_t>(r) * w_row;
            for (int64_t b = 0; b < w_cols / x2::kBlock; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * x2::kBlockBytes;
                for (int s = 0; s < 4; ++s) blk[s] = static_cast<uint8_t>(sc_dist(rng));
                for (int q = 0; q < 32; ++q) blk[4 + q] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }
    return buf;
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 0.7f) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

void build_routing(int n_tok, int n_expert, int n_used, std::mt19937& rng,
                   std::vector<int32_t>& ids, std::vector<float>& wts) {
    ids.resize(static_cast<size_t>(n_tok) * static_cast<size_t>(n_used));
    wts.resize(ids.size());
    std::vector<double> cdf(static_cast<size_t>(n_expert));
    double sum = 0.0;
    for (int e = 0; e < n_expert; ++e) {
        sum += 1.0 / std::pow(e + 4.0, 0.75);
        cdf[static_cast<size_t>(e)] = sum;
    }
    for (double& c : cdf) c /= sum;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_used; ++k) {
            int e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u01(rng)) - cdf.begin());
            if (e >= n_expert) e = n_expert - 1;
            ids[static_cast<size_t>(t) * n_used + k] = e;
            wts[static_cast<size_t>(t) * n_used + k] = wdist(rng);
        }
    }
}

void test_policy() {
    using namespace cuda_detail;
    nvfp4_x2_sm120_set_override(-1);
    nvfp4_x2_set_fast_override(-1);
    nvfp4_x2_set_scatter_strip_override(-1);
    reset_active_cuda_tier_defaults();
    if (nvfp4_x2_sm120_enabled()) fail("nvfp4_x2_sm120_enabled must be false on baseline defaults");

    CudaTierDefaults d{};
    d.nvfp4_x2_sm120 = true;
    d.nvfp4_scatter_strip = true;
    d.nvfp4_fast = true;
    set_active_cuda_tier_defaults(d);
    if (!nvfp4_x2_sm120_enabled()) fail("nvfp4_x2_sm120_enabled should activate on sm120-96g-linux defaults");

    nvfp4_x2_set_fast_override(0);
    if (nvfp4_x2_sm120_enabled()) fail("STRATA_POLY_NVFP4_FAST=0 must disable nvfp4_x2_sm120_enabled");
    nvfp4_x2_set_fast_override(1);
    nvfp4_x2_set_scatter_strip_override(0);
    if (nvfp4_x2_sm120_enabled()) fail("STRATA_POLY_NVFP4_SCATTER_STRIP=0 must disable nvfp4_x2_sm120_enabled");
    nvfp4_x2_set_scatter_strip_override(-1);
    nvfp4_x2_set_fast_override(-1);

    reset_active_cuda_tier_defaults();
    if (nvfp4_x2_sm120_enabled()) fail("resetting to baseline (AUTOTUNE=0) must disable nvfp4_x2_sm120_enabled");

    nvfp4_x2_sm120_set_override(1);
    if (!nvfp4_x2_sm120_enabled()) fail("nvfp4_x2_sm120_set_override(1) did not enable");
    nvfp4_x2_sm120_set_override(0);
    if (nvfp4_x2_sm120_enabled()) fail("nvfp4_x2_sm120_set_override(0) did not disable");
    nvfp4_x2_sm120_set_override(-1);
    std::printf("[PASS] test_policy\n");
}

void test_quantize_planar_parity(int n_rows, int cols, bool use_bf16, bool zero_some_rows, std::mt19937& rng,
                                 cudaStream_t st) {
    auto h_x = make_randn(static_cast<size_t>(n_rows) * static_cast<size_t>(cols), rng, 1.2f);
    if (zero_some_rows && n_rows >= 4) {
        std::fill(h_x.begin(), h_x.begin() + cols, 0.0f);
        std::fill(h_x.begin() + 3 * cols, h_x.begin() + 4 * cols, 0.0f);
    }
    std::vector<uint16_t> h_bf16;
    if (use_bf16) {
        h_bf16.resize(h_x.size());
        for (size_t i = 0; i < h_x.size(); ++i) {
            __nv_bfloat16 b = __float2bfloat16_rn(h_x[i]);
            std::memcpy(&h_bf16[i], &b, 2);
            h_x[i] = __bfloat162float(b);
        }
    }
    const size_t xq_bytes = x2::rows_bytes(n_rows, cols);
    uint8_t* d_ref = d_alloc<uint8_t>(xq_bytes);
    uint8_t* d_got = d_alloc<uint8_t>(xq_bytes);
    ck(cudaMemsetAsync(d_ref, 0xAA, xq_bytes, st), "mref");
    ck(cudaMemsetAsync(d_got, 0x55, xq_bytes, st), "mgot");
    if (use_bf16) {
        uint16_t* d_x16 = d_upload(h_bf16);
        nvfp4_x2_quantize_bf16(d_x16, nullptr, d_ref, cols, cols, n_rows, st);
        nvfp4_x2_sm120_quantize_bf16(d_x16, nullptr, d_got, cols, cols, n_rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        cudaFree(d_x16);
    } else {
        float* d_x = d_upload(h_x);
        nvfp4_x2_quantize(d_x, nullptr, d_ref, cols, cols, n_rows, st);
        nvfp4_x2_sm120_quantize_f32(d_x, nullptr, d_got, cols, cols, n_rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        cudaFree(d_x);
    }
    auto href = d_download(d_ref, xq_bytes);
    auto hgot = d_download(d_got, xq_bytes);
    cudaFree(d_ref);
    cudaFree(d_got);

    // Check 0-ULP bit-exact E2M1 codes, UE4M3 scales, and row float scales.
    const size_t rbytes = x2::row_bytes(cols);
    const int steps = cols / 128;
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t* rr = href.data() + static_cast<size_t>(r) * rbytes;
        const uint8_t* gr = hgot.data() + static_cast<size_t>(r) * rbytes;
        for (int s = 0; s < steps; ++s) {
            const uint8_t* gp = gr + static_cast<size_t>(s) * 144u;
            for (int blk = 0; blk < 2; ++blk) {
                const uint8_t* rpair = rr + static_cast<size_t>(s * 2 + blk) * x2::kPairBytes;
                for (int tm = 0; tm < 2; ++tm) {
                    const uint8_t* rblk = rpair + tm * x2::kBlockBytes;
                    if (std::memcmp(gp + 128 + tm * 8 + blk * 4, rblk, 4) != 0)
                        fail("quantize_planar scale byte mismatch vs legacy x2");
                    if (std::memcmp(gp + tm * 64 + blk * 32, rblk + 4, 32) != 0)
                        fail("quantize_planar code byte mismatch vs legacy x2");
                }
            }
        }
    }
    if (std::memcmp(href.data() + static_cast<size_t>(n_rows) * rbytes,
                    hgot.data() + static_cast<size_t>(n_rows) * rbytes,
                    static_cast<size_t>(n_rows) * sizeof(float)) != 0) {
        fail("quantize_planar float row_scales mismatch vs legacy x2");
    }
}

void test_case(const char* name, int n_tok, int n_expert, int n_used, int n_embd, int n_ff,
               bool per_expert_scales, float limit, bool use_bf16, bool unaligned_dst,
               bool unaligned_w8, std::mt19937& rng, cudaStream_t st) {
    const int rr = n_tok * n_used;
    std::vector<int32_t> h_ids;
    std::vector<float> h_wts;
    build_routing(n_tok, n_expert, n_used, rng, h_ids, h_wts);

    // Zero a few tokens to exercise zero-row handling.
    auto h_x = make_randn(static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd), rng, 0.8f);
    if (n_tok >= 5) {
        std::fill(h_x.begin(), h_x.begin() + n_embd, 0.0f);
        std::fill(h_x.begin() + (n_tok - 1) * static_cast<size_t>(n_embd), h_x.end(), 0.0f);
    }
    std::vector<uint16_t> h_x16;
    if (use_bf16) {
        h_x16.resize(h_x.size());
        for (size_t i = 0; i < h_x.size(); ++i) {
            __nv_bfloat16 b = __float2bfloat16_rn(h_x[i]);
            std::memcpy(&h_x16[i], &b, 2);
            h_x[i] = __bfloat162float(b);
        }
    }

    const int64_t gu_rows = 2 * n_ff;
    const size_t gu_row_b = static_cast<size_t>(n_embd / x2::kBlock) * x2::kBlockBytes;
    const size_t dn_row_b = static_cast<size_t>(n_ff / x2::kBlock) * x2::kBlockBytes;
    const size_t gu_e_b = ((static_cast<size_t>(gu_rows) * gu_row_b) + 15u) & ~size_t(15u);
    const size_t dn_e_b = ((static_cast<size_t>(n_embd) * dn_row_b) + 15u) & ~size_t(15u);
    const size_t w_pad8 = unaligned_w8 ? 8u : 0u;

    auto h_wgu = make_nvfp4_weights(static_cast<size_t>(n_expert), gu_rows, n_embd, gu_e_b, rng);
    auto h_wdn = make_nvfp4_weights(static_cast<size_t>(n_expert), n_embd, n_ff, dn_e_b, rng);

    std::vector<int64_t> h_at_gu(static_cast<size_t>(n_expert));
    std::vector<int64_t> h_at_dn(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        h_at_gu[static_cast<size_t>(e)] = static_cast<int64_t>(static_cast<size_t>(e) * gu_e_b);
        h_at_dn[static_cast<size_t>(e)] = static_cast<int64_t>(static_cast<size_t>(e) * dn_e_b);
    }

    std::vector<float> h_gs(static_cast<size_t>(n_expert), 1.0f);
    std::vector<float> h_us(static_cast<size_t>(n_expert), 1.0f);
    std::vector<float> h_sd(static_cast<size_t>(n_expert), 1.0f);
    if (per_expert_scales) {
        std::uniform_real_distribution<float> sd_dist(0.5f, 1.5f);
        for (int e = 0; e < n_expert; ++e) {
            h_gs[static_cast<size_t>(e)] = sd_dist(rng);
            h_us[static_cast<size_t>(e)] = sd_dist(rng);
            h_sd[static_cast<size_t>(e)] = sd_dist(rng);
        }
    }

    uint8_t* d_wgu_raw = d_alloc<uint8_t>(h_wgu.size() + 16u);
    uint8_t* d_wdn_raw = d_alloc<uint8_t>(h_wdn.size() + 16u);
    ck(cudaMemcpy(d_wgu_raw + w_pad8, h_wgu.data(), h_wgu.size(), cudaMemcpyHostToDevice), "wgu");
    ck(cudaMemcpy(d_wdn_raw + w_pad8, h_wdn.data(), h_wdn.size(), cudaMemcpyHostToDevice), "wdn");
    const uint8_t* d_wgu = d_wgu_raw + w_pad8;
    const uint8_t* d_wdn = d_wdn_raw + w_pad8;

    int64_t* d_at_gu = d_upload(h_at_gu);
    int64_t* d_at_dn = d_upload(h_at_dn);
    int32_t* d_ids = d_upload(h_ids);
    float* d_wts = d_upload(h_wts);
    float* d_gs = per_expert_scales ? d_upload(h_gs) : nullptr;
    float* d_us = per_expert_scales ? d_upload(h_us) : nullptr;
    float* d_sd = per_expert_scales ? d_upload(h_sd) : nullptr;

    float* d_x = d_upload(h_x);
    uint16_t* d_x16 = use_bf16 ? d_upload(h_x16) : nullptr;

    const int max_t64 = std::min(rr, n_expert + (rr + 63) / 64);
    const int max_t128 = std::min(rr, n_expert + (rr + 127) / 128);
    int32_t* d_bounds64 = d_alloc<int32_t>(n_expert + 1);
    int32_t* d_off64 = d_alloc<int32_t>(n_expert);
    int32_t* d_tok64 = d_alloc<int32_t>(rr);
    float* d_rw64 = d_alloc<float>(rr);
    uint32_t* d_tiles64 = d_alloc<uint32_t>(max_t64);
    int32_t* d_nt64 = d_alloc<int32_t>(1);

    int32_t* d_bounds128 = d_alloc<int32_t>(n_expert + 1);
    int32_t* d_off128 = d_alloc<int32_t>(n_expert);
    int32_t* d_tok128 = d_alloc<int32_t>(rr);
    float* d_rw128 = d_alloc<float>(rr);
    uint32_t* d_tiles128 = d_alloc<uint32_t>(max_t128);
    int32_t* d_nt128 = d_alloc<int32_t>(1);

    // Note: group_scatter uses atomicAdd so grouped row ordering within an expert is non-deterministic
    // between two separate calls. To compare GU/SwiGLU outputs 1-to-1 row-by-row, build deterministic
    // grouped row mapping once, and verify group_route_128 histogram/tiles independently!
    nvfp4_x2_group_route(d_ids, d_wts, d_sd, n_expert, n_used, n_tok, d_bounds64, d_off64, d_tok64, d_rw64, nullptr,
                         d_tiles64, d_nt64, max_t64, st);
    nvfp4_x2_sm120_group_route(d_ids, d_wts, d_sd, n_expert, n_used, n_tok, d_bounds128, d_off128, d_tok128, d_rw128,
                               nullptr, d_tiles128, d_nt128, max_t128, st);
    ck(cudaStreamSynchronize(st), "route sync");

    // Verify bounds match bit-for-bit and 128-row tile count matches exact prefix sum.
    auto hb64 = d_download(d_bounds64, static_cast<size_t>(n_expert + 1));
    auto hb128 = d_download(d_bounds128, static_cast<size_t>(n_expert + 1));
    if (hb64 != hb128) fail("group_route_128 bounds mismatch vs group_route");
    int h_nt128 = d_download(d_nt128, 1)[0];
    int expect_t128 = 0;
    for (int e = 0; e < n_expert; ++e) {
        int c = hb128[static_cast<size_t>(e + 1)] - hb128[static_cast<size_t>(e)];
        expect_t128 += (c + 127) / 128;
    }
    if (h_nt128 != expect_t128) fail("group_route_128 num_tiles mismatch");

    // Use the exact same d_tok64 / d_rw64 order for 1-to-1 GU / SwiGLU comparison (d_bounds64 == d_bounds128).
    const size_t xq_gu_b = x2::rows_bytes(n_tok, n_embd);
    const size_t xq_dn_b = x2::rows_bytes(rr, n_ff);
    uint8_t* d_xq_ref = d_alloc<uint8_t>(xq_gu_b);
    uint8_t* d_xq_128 = d_alloc<uint8_t>(xq_gu_b);
    uint8_t* d_mq2_ref = d_alloc<uint8_t>(xq_dn_b);
    uint8_t* d_mq2_128 = d_alloc<uint8_t>(xq_dn_b);

    if (use_bf16) {
        nvfp4_x2_quantize_bf16(d_x16, nullptr, d_xq_ref, n_embd, n_embd, n_tok, st);
        nvfp4_x2_sm120_quantize_bf16(d_x16, nullptr, d_xq_128, n_embd, n_embd, n_tok, st);
    } else {
        nvfp4_x2_quantize(d_x, nullptr, d_xq_ref, n_embd, n_embd, n_tok, st);
        nvfp4_x2_sm120_quantize_f32(d_x, nullptr, d_xq_128, n_embd, n_embd, n_tok, st);
    }

    const int64_t dst_pad = unaligned_dst ? 1 : 0;
    const int64_t ld_gu = gu_rows + (unaligned_dst ? 1 : 0);
    const int64_t ld_hx = n_ff + (unaligned_dst ? 1 : 0);
    const int64_t ld_dn = n_embd + (unaligned_dst ? 1 : 0);

    float* d_gu_ref = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(ld_gu) + 4u);
    float* d_gu_128 = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(ld_gu) + 4u);
    float* d_hx_ref = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(ld_hx) + 4u);
    float* d_hx_128 = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(ld_hx) + 4u);
    float* d_fo_ref = d_alloc<float>(static_cast<size_t>(n_tok) * static_cast<size_t>(ld_dn) + 4u);
    float* d_fo_128 = d_alloc<float>(static_cast<size_t>(n_tok) * static_cast<size_t>(ld_dn) + 4u);
    ck(cudaMemsetAsync(d_fo_ref, 0, (static_cast<size_t>(n_tok) * static_cast<size_t>(ld_dn) + 4u) * sizeof(float), st), "zf");
    ck(cudaMemsetAsync(d_fo_128, 0, (static_cast<size_t>(n_tok) * static_cast<size_t>(ld_dn) + 4u) * sizeof(float), st), "zf");

    // 1. Unfused mul_at_flat vs mul_at_flat_128
    nvfp4_x2_mul_at_flat(d_wgu, d_at_gu, gu_rows, n_embd, d_xq_ref, d_bounds64, d_tiles64, d_nt64, max_t64, nullptr,
                         n_tok, d_gu_ref + dst_pad, ld_gu, st, d_tok64);
    nvfp4_x2_sm120_mul_at_flat(d_wgu, d_at_gu, gu_rows, n_embd, d_xq_128, d_bounds128, d_tiles128, d_nt128, max_t128,
                               nullptr, n_tok, d_gu_128 + dst_pad, ld_gu, st, d_tok64, !unaligned_w8);

    // 2. Paired GU + SwiGLU
    const bool test_swiglu = (n_ff % 64 == 0);
    if (test_swiglu) {
        nvfp4_x2_mul_at_flat_swiglu(d_wgu, d_at_gu, n_ff, n_embd, d_xq_ref, d_bounds64, d_tiles64, d_nt64, max_t64,
                                    n_tok, d_hx_ref + dst_pad, ld_hx, limit, 1.0f, 1.0f, d_gs, d_us, st, d_tok64);
        nvfp4_x2_sm120_mul_at_flat_swiglu(d_wgu, d_at_gu, n_ff, n_embd, d_xq_128, d_bounds128, d_tiles128, d_nt128,
                                          max_t128, n_tok, d_hx_128 + dst_pad, ld_hx, limit, 1.0f, 1.0f, d_gs, d_us,
                                          st, d_tok64, !unaligned_w8);
    }

    // 3. Scatter Down projection (STAGES=2 when n_ff/128 <= 4, STAGES=3 when n_ff/128 > 4)
    const bool test_down = (n_ff % 128 == 0);
    float* d_dn_in_aligned = nullptr;
    if (test_down) {
        const float* src_dn = test_swiglu ? (d_hx_ref + dst_pad) : (d_gu_ref + dst_pad);
        const int64_t src_ld = test_swiglu ? ld_hx : ld_gu;
        const float* ref_src_dn = src_dn;
        int64_t ref_src_ld = src_ld;
        if (unaligned_dst) {
            d_dn_in_aligned = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(n_ff));
            ck(cudaMemcpy2DAsync(d_dn_in_aligned, static_cast<size_t>(n_ff) * sizeof(float), src_dn,
                                 static_cast<size_t>(src_ld) * sizeof(float),
                                 static_cast<size_t>(n_ff) * sizeof(float), static_cast<size_t>(rr),
                                 cudaMemcpyDeviceToDevice, st),
               "align dn src");
            ref_src_dn = d_dn_in_aligned;
            ref_src_ld = n_ff;
        }
        nvfp4_x2_quantize(ref_src_dn, nullptr, d_mq2_ref, n_ff, ref_src_ld, rr, st);
        nvfp4_x2_sm120_quantize_f32(src_dn, nullptr, d_mq2_128, n_ff, src_ld, rr, st);
        nvfp4_x2_mul_at_scatter_flat(d_wdn, d_at_dn, n_embd, n_ff, d_mq2_ref, d_bounds64, d_tiles64, d_nt64, max_t64,
                                     d_tok64, d_rw64, rr, d_fo_ref + dst_pad, ld_dn, st, nullptr);
        nvfp4_x2_sm120_mul_at_scatter_flat(d_wdn, d_at_dn, n_embd, n_ff, d_mq2_128, d_bounds128, d_tiles128, d_nt128,
                                           max_t128, d_tok64, d_rw64, rr, d_fo_128 + dst_pad, ld_dn, st, nullptr,
                                           !unaligned_w8);
    }
    ck(cudaStreamSynchronize(st), "kernels sync");
    if (d_dn_in_aligned) cudaFree(d_dn_in_aligned);

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b, int rows, int cols, int64_t ld) {
        float md = 0.0f;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float va = a[static_cast<size_t>(r) * ld + c];
                const float vb = b[static_cast<size_t>(r) * ld + c];
                if (!std::isfinite(va) || !std::isfinite(vb)) return std::numeric_limits<float>::infinity();
                md = std::max(md, std::fabs(va - vb));
            }
        }
        return md;
    };

    auto h_gu_ref = d_download(d_gu_ref + dst_pad, static_cast<size_t>(rr) * static_cast<size_t>(ld_gu));
    auto h_gu_128 = d_download(d_gu_128 + dst_pad, static_cast<size_t>(rr) * static_cast<size_t>(ld_gu));
    const float err_gu = max_diff(h_gu_ref, h_gu_128, rr, static_cast<int>(gu_rows), ld_gu);

    float err_sw = 0.0f;
    if (test_swiglu) {
        auto h_hx_ref = d_download(d_hx_ref + dst_pad, static_cast<size_t>(rr) * static_cast<size_t>(ld_hx));
        auto h_hx_128 = d_download(d_hx_128 + dst_pad, static_cast<size_t>(rr) * static_cast<size_t>(ld_hx));
        err_sw = max_diff(h_hx_ref, h_hx_128, rr, n_ff, ld_hx);
    }

    float err_dn = 0.0f;
    float max_dn_ref = 1.0f;
    if (test_down) {
        auto h_fo_ref = d_download(d_fo_ref + dst_pad, static_cast<size_t>(n_tok) * static_cast<size_t>(ld_dn));
        auto h_fo_128 = d_download(d_fo_128 + dst_pad, static_cast<size_t>(n_tok) * static_cast<size_t>(ld_dn));
        err_dn = max_diff(h_fo_ref, h_fo_128, n_tok, n_embd, ld_dn);
        for (int r = 0; r < n_tok; ++r)
            for (int c = 0; c < n_embd; ++c)
                max_dn_ref = std::max(max_dn_ref, std::fabs(h_fo_ref[static_cast<size_t>(r) * ld_dn + c]));
    }

    std::printf(
        "[%-26s] tok=%4d E=%3d K=%4d ff=%4d | gu=%.2e sw=%.2e dn=%.2e (rel=%.2e)\n",
        name, n_tok, n_expert, n_embd, n_ff, err_gu, err_sw, err_dn, err_dn / max_dn_ref);

    if (err_gu > 1e-5f) {
        std::fprintf(stderr, "FAIL %s: GU max_abs=%.3e > 1e-5\n", name, err_gu);
        std::exit(1);
    }
    if (test_swiglu && err_sw > 1e-5f) {
        std::fprintf(stderr, "FAIL %s: SwiGLU max_abs=%.3e > 1e-5\n", name, err_sw);
        std::exit(1);
    }
    if (test_down && (err_dn > 1e-3f || err_dn / max_dn_ref > 1e-5f)) {
        std::fprintf(stderr, "FAIL %s: Scatter max_abs=%.3e rel=%.3e\n", name, err_dn, err_dn / max_dn_ref);
        std::exit(1);
    }

    cudaFree(d_wgu_raw); cudaFree(d_wdn_raw); cudaFree(d_at_gu); cudaFree(d_at_dn);
    cudaFree(d_ids); cudaFree(d_wts);
    if (d_gs) cudaFree(d_gs);
    if (d_us) cudaFree(d_us);
    if (d_sd) cudaFree(d_sd);
    cudaFree(d_x);
    if (d_x16) cudaFree(d_x16);
    cudaFree(d_bounds64); cudaFree(d_off64); cudaFree(d_tok64); cudaFree(d_rw64); cudaFree(d_tiles64); cudaFree(d_nt64);
    cudaFree(d_bounds128); cudaFree(d_off128); cudaFree(d_tok128); cudaFree(d_rw128); cudaFree(d_tiles128); cudaFree(d_nt128);
    cudaFree(d_xq_ref); cudaFree(d_xq_128);
    cudaFree(d_mq2_ref); cudaFree(d_mq2_128);
    cudaFree(d_gu_ref); cudaFree(d_gu_128); cudaFree(d_hx_ref); cudaFree(d_hx_128);
    cudaFree(d_fo_ref); cudaFree(d_fo_128);
}

void test_zero_tokens_and_tail_wrows(std::mt19937& rng, cudaStream_t st) {
    // 1. n_tok == 0 zeroes bounds and num_tiles cleanly.
    int32_t* d_bounds = d_alloc<int32_t>(17);
    int32_t* d_nt = d_alloc<int32_t>(1);
    ck(cudaMemsetAsync(d_bounds, 0x7f, 17 * sizeof(int32_t), st), "mb");
    ck(cudaMemsetAsync(d_nt, 0x7f, sizeof(int32_t), st), "mn");
    nvfp4_x2_sm120_group_route(nullptr, nullptr, nullptr, 16, 4, 0, d_bounds, nullptr, nullptr, nullptr, nullptr,
                               nullptr, d_nt, 16, st);
    ck(cudaStreamSynchronize(st), "z0");
    auto hb = d_download(d_bounds, 17);
    for (int32_t v : hb) if (v != 0) fail("n_tok=0 did not zero d_bounds");
    if (d_download(d_nt, 1)[0] != 0) fail("n_tok=0 did not zero d_num_tiles");
    cudaFree(d_bounds);
    cudaFree(d_nt);

    // 2. Non-multiple-of-128 w_rows = 130 with odd K = 384 (steps = 3 -> <USE_CP16_W=false, STAGES=2> safe path!).
    const int n_tok = 129, n_expert = 4, n_used = 2, rr = n_tok * n_used;
    const int w_rows = 130, w_cols = 384;
    const size_t w_row_b = static_cast<size_t>(w_cols / x2::kBlock) * x2::kBlockBytes;  // 216 B (not % 16!)
    const size_t e_stride = ((static_cast<size_t>(w_rows) * w_row_b) + 15u) & ~size_t(15u);
    auto h_w = make_nvfp4_weights(static_cast<size_t>(n_expert), w_rows, w_cols, e_stride, rng);
    std::vector<int64_t> h_at(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) h_at[static_cast<size_t>(e)] = static_cast<int64_t>(e * e_stride);
    std::vector<int32_t> h_ids;
    std::vector<float> h_wts;
    build_routing(n_tok, n_expert, n_used, rng, h_ids, h_wts);
    auto h_x = make_randn(static_cast<size_t>(rr) * static_cast<size_t>(w_cols), rng, 0.9f);

    uint8_t* d_w = d_upload(h_w);
    int64_t* d_at = d_upload(h_at);
    int32_t* d_ids = d_upload(h_ids);
    float* d_wts = d_upload(h_wts);
    float* d_x = d_upload(h_x);

    const int max_t64 = rr;
    const int max_t128 = rr;
    int32_t* d_b = d_alloc<int32_t>(n_expert + 1);
    int32_t* d_o = d_alloc<int32_t>(n_expert);
    int32_t* d_tok = d_alloc<int32_t>(rr);
    float* d_rw = d_alloc<float>(rr);
    uint32_t* d_t64 = d_alloc<uint32_t>(max_t64);
    int32_t* d_nt64 = d_alloc<int32_t>(1);
    uint32_t* d_t128 = d_alloc<uint32_t>(max_t128);
    int32_t* d_nt128 = d_alloc<int32_t>(1);
    int32_t* d_b2 = d_alloc<int32_t>(n_expert + 1);
    int32_t* d_o2 = d_alloc<int32_t>(n_expert);
    int32_t* d_tok2 = d_alloc<int32_t>(rr);
    float* d_rw2 = d_alloc<float>(rr);

    nvfp4_x2_group_route(d_ids, d_wts, nullptr, n_expert, n_used, n_tok, d_b, d_o, d_tok, d_rw, nullptr, d_t64, d_nt64,
                         max_t64, st);
    nvfp4_x2_sm120_group_route(d_ids, d_wts, nullptr, n_expert, n_used, n_tok, d_b2, d_o2, d_tok2, d_rw2, nullptr,
                               d_t128, d_nt128, max_t128, st);

    uint8_t* d_xq_ref = d_alloc<uint8_t>(x2::rows_bytes(rr, w_cols));
    uint8_t* d_xq_128 = d_alloc<uint8_t>(x2::rows_bytes(rr, w_cols));
    nvfp4_x2_quantize(d_x, nullptr, d_xq_ref, w_cols, w_cols, rr, st);
    nvfp4_x2_sm120_quantize_f32(d_x, nullptr, d_xq_128, w_cols, w_cols, rr, st);

    float* d_y_ref = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(w_rows));
    float* d_y_128 = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(w_rows));
    float* d_s_ref = d_alloc<float>(static_cast<size_t>(n_tok) * static_cast<size_t>(w_rows));
    float* d_s_128 = d_alloc<float>(static_cast<size_t>(n_tok) * static_cast<size_t>(w_rows));
    ck(cudaMemsetAsync(d_s_ref, 0, static_cast<size_t>(n_tok) * w_rows * sizeof(float), st), "zs");
    ck(cudaMemsetAsync(d_s_128, 0, static_cast<size_t>(n_tok) * w_rows * sizeof(float), st), "zs");

    nvfp4_x2_mul_at_flat(d_w, d_at, w_rows, w_cols, d_xq_ref, d_b, d_t64, d_nt64, max_t64, nullptr, rr, d_y_ref,
                         w_rows, st, nullptr);
    nvfp4_x2_sm120_mul_at_flat(d_w, d_at, w_rows, w_cols, d_xq_128, d_b2, d_t128, d_nt128, max_t128, nullptr, rr,
                               d_y_128, w_rows, st, nullptr);

    nvfp4_x2_mul_at_scatter_flat(d_w, d_at, w_rows, w_cols, d_xq_ref, d_b, d_t64, d_nt64, max_t64, d_tok, d_rw, rr,
                                 d_s_ref, w_rows, st, nullptr);
    nvfp4_x2_sm120_mul_at_scatter_flat(d_w, d_at, w_rows, w_cols, d_xq_128, d_b2, d_t128, d_nt128, max_t128, d_tok,
                                       d_rw, rr, d_s_128, w_rows, st, nullptr);
    ck(cudaStreamSynchronize(st), "tail sync");

    auto yr = d_download(d_y_ref, static_cast<size_t>(rr) * w_rows);
    auto yg = d_download(d_y_128, static_cast<size_t>(rr) * w_rows);
    auto sr = d_download(d_s_ref, static_cast<size_t>(n_tok) * w_rows);
    auto sg = d_download(d_s_128, static_cast<size_t>(n_tok) * w_rows);
    float em = 0.0f, es = 0.0f;
    for (size_t i = 0; i < yr.size(); ++i) em = std::max(em, std::fabs(yr[i] - yg[i]));
    for (size_t i = 0; i < sr.size(); ++i) es = std::max(es, std::fabs(sr[i] - sg[i]));
    std::printf("[tail_w130_k384_odd_steps  ] tok=%4d w_rows=%3d K=%3d | flat=%.2e dn=%.2e\n",
                n_tok, w_rows, w_cols, em, es);
    if (em > 1e-5f || es > 3e-4f) fail("tail w_rows=130 K=384 parity failed");

    cudaFree(d_w); cudaFree(d_at); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_x);
    cudaFree(d_b); cudaFree(d_o); cudaFree(d_tok); cudaFree(d_rw); cudaFree(d_t64); cudaFree(d_nt64);
    cudaFree(d_b2); cudaFree(d_o2); cudaFree(d_tok2); cudaFree(d_rw2); cudaFree(d_t128); cudaFree(d_nt128);
    cudaFree(d_xq_ref); cudaFree(d_xq_128);
    cudaFree(d_y_ref); cudaFree(d_y_128); cudaFree(d_s_ref); cudaFree(d_s_128);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (!nvfp4_x2_sm120_built() || !nvfp4_x2_built()) {
        std::printf("SKIP: Blackwell sm_120a NVFP4 x2 kernels not built/supported on this GPU\n");
        return 77;
    }

    test_policy();

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261229u);

    // Planar quantizer 0-ULP bit-exact checks (FP32 + BF16 + zero rows).
    test_quantize_planar_parity(257, 2048, false, true, rng, st);
    test_quantize_planar_parity(257, 2048, true, true, rng, st);
    test_quantize_planar_parity(129, 384, false, true, rng, st);
    std::printf("[PASS] test_quantize_planar_parity (0-ULP bit-exact)\n");

    // Edge/tail + unaligned + odd K + per-expert scales + Mmq wrapper check.
    test_zero_tokens_and_tail_wrows(rng, st);
    test_case("tail_129_pe_bf16", 129, 16, 4, 2048, 512, true, 7.0f, true, false, false, rng, st);
    test_case("tail_257_unaligned_dst", 257, 16, 4, 512, 512, false, std::numeric_limits<float>::infinity(), false, true,
              false, rng, st);
    test_case("unaligned_w8_fallback", 257, 8, 4, 512, 512, true, 7.0f, false, false, true, rng, st);
    // Long-K DN (ff=2048 -> steps=16 -> STAGES=3) complementing short-K DN (ff=512 -> steps=4 -> STAGES=2)!
    test_case("long_k_dn_stages3", 257, 8, 4, 512, 2048, false, 7.0f, true, false, false, rng, st);

    // Standard Qwen4-35B-A3B geometry at 4096 and 8192 tokens!
    test_case("qwen4_4096_f32", 4096, 256, 8, 2048, 512, false, 7.0f, false, false, false, rng, st);
    test_case("qwen4_8192_bf16_pe", 8192, 256, 8, 2048, 512, true, 7.0f, true, false, false, rng, st);

    // Verify Mmq wrapper rejects bad args cleanly.
    Mmq mmq;
    if (mmq.mul_at_flat_128(nullptr, nullptr, kTypeNvfp4, 128, 512, nullptr, nullptr, nullptr, nullptr, 1, nullptr, 1,
                            nullptr, 128, st, nullptr))
        fail("Mmq::mul_at_flat_128 accepted null pointers");

    ck(cudaStreamDestroy(st), "destroy");
    std::printf("ALL poly_nvfp4_x2_sm120_test CHECKS PASSED!\n");
    return 0;
}
