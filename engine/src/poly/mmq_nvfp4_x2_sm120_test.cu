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
#include <stdexcept>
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
                   std::vector<int32_t>& ids, std::vector<float>& wts, bool uniform = false) {
    ids.resize(static_cast<size_t>(n_tok) * static_cast<size_t>(n_used));
    wts.resize(ids.size());
    std::vector<double> cdf(static_cast<size_t>(n_expert));
    double sum = 0.0;
    for (int e = 0; e < n_expert; ++e) {
        sum += uniform ? 1.0 : (1.0 / std::pow(e + 4.0, 0.75));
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

double host_e2m1(unsigned code) {
    const unsigned m = code & 7u;
    const double mag = (m < 2u) ? (0.5 * static_cast<double>(m))
                                : (static_cast<double>(2u + (m & 1u)) * static_cast<double>(1u << (m >> 1)) * 0.25);
    return (code & 8u) ? -mag : mag;
}

double host_ue4m3(uint8_t s) {
    const unsigned exp = (s >> 3) & 0xFu;
    const unsigned mant = s & 7u;
    if (exp == 0u) return static_cast<double>(mant) * std::ldexp(1.0, -9);
    if (exp == 15u && mant == 7u) return std::numeric_limits<double>::quiet_NaN();
    return (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, static_cast<int>(exp) - 7);
}

void dequant_nvfp4_row(const uint8_t* row, int64_t cols, std::vector<double>& out) {
    out.resize(static_cast<size_t>(cols));
    const int64_t nblk = cols / x2::kBlock;
    for (int64_t b = 0; b < nblk; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * x2::kBlockBytes;
        for (int s = 0; s < 4; ++s) {
            const double sc = host_ue4m3(blk[s]);
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = blk[4 + 8 * s + j];
                out[static_cast<size_t>(b * 64 + s * 16 + j)] = host_e2m1(byte & 0xFu) * sc;
                out[static_cast<size_t>(b * 64 + s * 16 + j + 8)] = host_e2m1(byte >> 4) * sc;
            }
        }
    }
}

void test_bf16_hx_fp64_accuracy(const char* name, int n_tok, int n_expert, int n_used, int n_embd, int n_ff,
                                bool per_expert_scales, float limit, bool use_cp16, bool zero_and_nan,
                                bool extreme_neg_gate, std::mt19937& rng, cudaStream_t st) {
    const int rr = n_tok * n_used;
    std::vector<int32_t> h_ids;
    std::vector<float> h_wts;
    build_routing(n_tok, n_expert, n_used, rng, h_ids, h_wts);

    auto h_x = make_randn(static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd), rng, 0.8f);
    if (zero_and_nan && n_tok >= 4) {
        std::fill(h_x.begin(), h_x.begin() + n_embd, 0.0f);
        h_x[static_cast<size_t>(n_embd) + 3u] = std::numeric_limits<float>::quiet_NaN();
    }
    if (extreme_neg_gate && n_tok >= 4) {
        // Amplify token 2 strongly so many gate dot products fall below -100 (exp(-g) -> +inf).
        for (int c = 0; c < n_embd; ++c) h_x[2u * static_cast<size_t>(n_embd) + c] *= 150.0f;
    }

    const int64_t gu_rows = 2 * n_ff;
    const size_t gu_row_b = static_cast<size_t>(n_embd / x2::kBlock) * x2::kBlockBytes;
    const size_t dn_row_b = static_cast<size_t>(n_ff / x2::kBlock) * x2::kBlockBytes;
    const size_t gu_e_b = ((static_cast<size_t>(gu_rows) * gu_row_b) + 15u) & ~size_t(15u);
    const size_t dn_e_b = ((static_cast<size_t>(n_embd) * dn_row_b) + 15u) & ~size_t(15u);
    const size_t w_pad8 = use_cp16 ? 0u : 8u;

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

    const int max_t128 = std::min(rr, n_expert + (rr + 127) / 128);
    int32_t* d_bounds = d_alloc<int32_t>(n_expert + 1);
    int32_t* d_off = d_alloc<int32_t>(n_expert);
    int32_t* d_tok = d_alloc<int32_t>(rr);
    float* d_rw = d_alloc<float>(rr);
    uint32_t* d_tiles = d_alloc<uint32_t>(max_t128);
    int32_t* d_nt = d_alloc<int32_t>(1);

    nvfp4_x2_sm120_group_route(d_ids, d_wts, d_sd, n_expert, n_used, n_tok, d_bounds, d_off, d_tok, d_rw, nullptr,
                               d_tiles, d_nt, max_t128, st);

    uint8_t* d_xq = d_alloc<uint8_t>(x2::rows_bytes(n_tok, n_embd));
    uint8_t* d_mq2_f32 = d_alloc<uint8_t>(x2::rows_bytes(rr, n_ff));
    uint8_t* d_mq2_bf16 = d_alloc<uint8_t>(x2::rows_bytes(rr, n_ff));
    nvfp4_x2_sm120_quantize_f32(d_x, nullptr, d_xq, n_embd, n_embd, n_tok, st);

    float* d_hx_f32 = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(n_ff));
    uint16_t* d_hx_bf16 = d_alloc<uint16_t>(static_cast<size_t>(rr) * static_cast<size_t>(n_ff));
    float* d_fo_f32 = d_alloc<float>(static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd));
    float* d_fo_bf16 = d_alloc<float>(static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd));
    ck(cudaMemsetAsync(d_fo_f32, 0, static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd) * sizeof(float), st), "zf");
    ck(cudaMemsetAsync(d_fo_bf16, 0, static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd) * sizeof(float), st), "zf");

    // Path A (FP32 hx_)
    nvfp4_x2_sm120_mul_at_flat_swiglu(d_wgu, d_at_gu, n_ff, n_embd, d_xq, d_bounds, d_tiles, d_nt, max_t128, n_tok,
                                      d_hx_f32, n_ff, limit, 1.0f, 1.0f, d_gs, d_us, st, d_tok, use_cp16);
    nvfp4_x2_sm120_quantize_f32(d_hx_f32, nullptr, d_mq2_f32, n_ff, n_ff, rr, st);
    nvfp4_x2_sm120_mul_at_scatter_flat(d_wdn, d_at_dn, n_embd, n_ff, d_mq2_f32, d_bounds, d_tiles, d_nt, max_t128,
                                       d_tok, d_rw, rr, d_fo_f32, n_embd, st, nullptr, use_cp16);

    // Path B (BF16 hx_ + SFU SwiGLU; exercise Mmq wrapper on aligned cases and raw entry on unaligned cases)
    if (use_cp16) {
        Mmq mmq_b;
        if (!mmq_b.mul_at_flat_swiglu_128_bf16(d_wgu, d_at_gu, kTypeNvfp4, n_ff, n_embd, d_xq, d_bounds, d_tiles, d_nt,
                                               max_t128, n_tok, d_hx_bf16, n_ff, limit, 1.0f, 1.0f, d_gs, d_us, st,
                                               d_tok, true)) {
            fail("Mmq::mul_at_flat_swiglu_128_bf16 returned false on valid case");
        }
        if (!Mmq::quantize_planar_bf16(d_hx_bf16, nullptr, d_mq2_bf16, kTypeNvfp4, n_ff, n_ff, rr, st)) {
            fail("Mmq::quantize_planar_bf16 returned false on valid case");
        }
    } else {
        nvfp4_x2_sm120_mul_at_flat_swiglu_bf16(d_wgu, d_at_gu, n_ff, n_embd, d_xq, d_bounds, d_tiles, d_nt, max_t128,
                                               n_tok, d_hx_bf16, n_ff, limit, 1.0f, 1.0f, d_gs, d_us, st, d_tok, false);
        nvfp4_x2_sm120_quantize_bf16(d_hx_bf16, nullptr, d_mq2_bf16, n_ff, n_ff, rr, st);
    }
    nvfp4_x2_sm120_mul_at_scatter_flat(d_wdn, d_at_dn, n_embd, n_ff, d_mq2_bf16, d_bounds, d_tiles, d_nt, max_t128,
                                       d_tok, d_rw, rr, d_fo_bf16, n_embd, st, nullptr, use_cp16);
    ck(cudaStreamSynchronize(st), "bf16 hx sync");

    auto h_bounds = d_download(d_bounds, static_cast<size_t>(n_expert + 1));
    auto h_tok_grp = d_download(d_tok, static_cast<size_t>(rr));
    auto h_rw_grp = d_download(d_rw, static_cast<size_t>(rr));
    auto h_hx_f32 = d_download(d_hx_f32, static_cast<size_t>(rr) * static_cast<size_t>(n_ff));
    auto h_hx_bf16_raw = d_download(d_hx_bf16, static_cast<size_t>(rr) * static_cast<size_t>(n_ff));
    auto h_fo_f32 = d_download(d_fo_f32, static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd));
    auto h_fo_bf16 = d_download(d_fo_bf16, static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd));

    // Exact FP64 reference directly from h_x and dequantized NVFP4 weights.
    std::vector<double> h_fo_fp64(static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd), 0.0);
    std::vector<double> wrow;
    std::vector<double> wg_mat(static_cast<size_t>(gu_rows) * static_cast<size_t>(n_embd));
    std::vector<double> wd_mat(static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff));
    std::vector<double> h_ref(static_cast<size_t>(n_ff));
    for (int e = 0; e < n_expert; ++e) {
        const int b0 = h_bounds[static_cast<size_t>(e)];
        const int b1 = h_bounds[static_cast<size_t>(e + 1)];
        if (b0 >= b1) continue;
        const uint8_t* wgu_e = h_wgu.data() + static_cast<size_t>(h_at_gu[static_cast<size_t>(e)]);
        const uint8_t* wdn_e = h_wdn.data() + static_cast<size_t>(h_at_dn[static_cast<size_t>(e)]);
        for (int64_t r = 0; r < gu_rows; ++r) {
            dequant_nvfp4_row(wgu_e + static_cast<size_t>(r) * gu_row_b, n_embd, wrow);
            std::copy(wrow.begin(), wrow.end(), wg_mat.begin() + static_cast<size_t>(r) * static_cast<size_t>(n_embd));
        }
        for (int64_t r = 0; r < n_embd; ++r) {
            dequant_nvfp4_row(wdn_e + static_cast<size_t>(r) * dn_row_b, n_ff, wrow);
            std::copy(wrow.begin(), wrow.end(), wd_mat.begin() + static_cast<size_t>(r) * static_cast<size_t>(n_ff));
        }
        const double g_sc = per_expert_scales ? static_cast<double>(h_gs[static_cast<size_t>(e)]) : 1.0;
        const double u_sc = per_expert_scales ? static_cast<double>(h_us[static_cast<size_t>(e)]) : 1.0;
        const double lim = static_cast<double>(limit);
        for (int r = b0; r < b1; ++r) {
            const int t = h_tok_grp[static_cast<size_t>(r)];
            if (zero_and_nan && n_tok >= 4 && t == 1) continue;  // NaN row verified separately below.
            const float* xt = h_x.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd);
            for (int c = 0; c < n_ff; ++c) {
                double dg = 0.0, du = 0.0;
                const double* wg_c = wg_mat.data() + static_cast<size_t>(c) * static_cast<size_t>(n_embd);
                const double* wu_c = wg_mat.data() + static_cast<size_t>(n_ff + c) * static_cast<size_t>(n_embd);
                for (int k = 0; k < n_embd; ++k) {
                    const double xk = static_cast<double>(xt[k]);
                    dg += xk * wg_c[k];
                    du += xk * wu_c[k];
                }
                const double g = std::min(dg * g_sc, lim);
                const double u = std::min(std::max(du * u_sc, -lim), lim);
                h_ref[static_cast<size_t>(c)] = (g / (1.0 + std::exp(-g))) * u;
            }
            const double rw = static_cast<double>(h_rw_grp[static_cast<size_t>(r)]);
            double* dst_t = h_fo_fp64.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd);
            for (int o = 0; o < n_embd; ++o) {
                const double* wd_o = wd_mat.data() + static_cast<size_t>(o) * static_cast<size_t>(n_ff);
                double acc = 0.0;
                for (int c = 0; c < n_ff; ++c) acc += h_ref[static_cast<size_t>(c)] * wd_o[c];
                dst_t[o] += acc * rw;
            }
        }
    }

    // Check hx_bf16 vs hx_f32 (finite rows, zero row, NaN row).
    double hx_diff2 = 0.0, hx_ref2 = 0.0;
    double hx_max_abs = 0.0;
    for (int r = 0; r < rr; ++r) {
        const int t = h_tok_grp[static_cast<size_t>(r)];
        const bool is_zero = zero_and_nan && n_tok >= 4 && t == 0;
        const bool is_nan = zero_and_nan && n_tok >= 4 && t == 1;
        for (int c = 0; c < n_ff; ++c) {
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(n_ff) + static_cast<size_t>(c);
            const float va = h_hx_f32[idx];
            __nv_bfloat16 b;
            std::memcpy(&b, &h_hx_bf16_raw[idx], 2);
            const float vb = __bfloat162float(b);
            if (is_zero) {
                if (vb != 0.0f) fail("bf16 hx zero row produced non-zero output");
                continue;
            }
            if (is_nan) {
                if (std::isfinite(va) != std::isfinite(vb)) fail("bf16 hx NaN row finiteness mismatch vs f32");
                continue;
            }
            if (!std::isfinite(va) || !std::isfinite(vb)) fail("bf16 hx produced non-finite value on finite row");
            const double d = static_cast<double>(vb) - static_cast<double>(va);
            hx_diff2 += d * d;
            hx_ref2 += static_cast<double>(va) * static_cast<double>(va);
            hx_max_abs = std::max(hx_max_abs, std::fabs(d));
        }
    }
    const double hx_rel_l2 = (hx_ref2 > 0.0) ? std::sqrt(hx_diff2 / hx_ref2) : 0.0;

    // Compare fo_f32 vs FP64, fo_bf16 vs FP64, and fo_bf16 vs fo_f32 on all non-NaN tokens.
    double f32_err2 = 0.0, bf16_err2 = 0.0, ab_err2 = 0.0, fp64_norm2 = 0.0, f32_norm2 = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        const bool is_zero = zero_and_nan && n_tok >= 4 && t == 0;
        const bool is_nan = zero_and_nan && n_tok >= 4 && t == 1;
        for (int c = 0; c < n_embd; ++c) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(n_embd) + static_cast<size_t>(c);
            const float va = h_fo_f32[idx];
            const float vb = h_fo_bf16[idx];
            if (is_zero) {
                if (vb != 0.0f) fail("bf16 fo zero row produced non-zero output");
                continue;
            }
            if (is_nan) {
                if (std::isfinite(va) != std::isfinite(vb)) fail("bf16 fo NaN row finiteness mismatch vs f32");
                continue;
            }
            if (!std::isfinite(va) || !std::isfinite(vb)) fail("bf16 fo produced non-finite value on finite row");
            const double vr = h_fo_fp64[idx];
            const double da = static_cast<double>(va) - vr;
            const double db = static_cast<double>(vb) - vr;
            const double dab = static_cast<double>(vb) - static_cast<double>(va);
            f32_err2 += da * da;
            bf16_err2 += db * db;
            ab_err2 += dab * dab;
            fp64_norm2 += vr * vr;
            f32_norm2 += static_cast<double>(va) * static_cast<double>(va);
        }
    }
    const double f32_vs_fp64 = (fp64_norm2 > 0.0) ? std::sqrt(f32_err2 / fp64_norm2) : 0.0;
    const double bf16_vs_fp64 = (fp64_norm2 > 0.0) ? std::sqrt(bf16_err2 / fp64_norm2) : 0.0;
    const double ab_rel_l2 = (f32_norm2 > 0.0) ? std::sqrt(ab_err2 / f32_norm2) : 0.0;

    std::printf(
        "[%-26s] tok=%4d K=%4d ff=%4d cp16=%d | hx_l2=%.2e | f32_fp64=%.3e bf16_fp64=%.3e | ab_l2=%.2e\n",
        name, n_tok, n_embd, n_ff, use_cp16 ? 1 : 0, hx_rel_l2, f32_vs_fp64, bf16_vs_fp64, ab_rel_l2);

    if (hx_rel_l2 > 5e-3) {
        std::fprintf(stderr, "FAIL %s: hx_rel_l2=%.3e > 5e-3\n", name, hx_rel_l2);
        std::exit(1);
    }
    if (bf16_vs_fp64 > f32_vs_fp64 * 1.15 + 1e-3) {
        std::fprintf(stderr, "FAIL %s: bf16_vs_fp64=%.3e degraded vs f32_vs_fp64=%.3e\n",
                     name, bf16_vs_fp64, f32_vs_fp64);
        std::exit(1);
    }
    if (ab_rel_l2 > 1.5e-2) {
        std::fprintf(stderr, "FAIL %s: ab_rel_l2=%.3e > 1.5e-2\n", name, ab_rel_l2);
        std::exit(1);
    }

    cudaFree(d_wgu_raw); cudaFree(d_wdn_raw); cudaFree(d_at_gu); cudaFree(d_at_dn);
    cudaFree(d_ids); cudaFree(d_wts);
    if (d_gs) cudaFree(d_gs);
    if (d_us) cudaFree(d_us);
    if (d_sd) cudaFree(d_sd);
    cudaFree(d_x);
    cudaFree(d_bounds); cudaFree(d_off); cudaFree(d_tok); cudaFree(d_rw); cudaFree(d_tiles); cudaFree(d_nt);
    cudaFree(d_xq); cudaFree(d_mq2_f32); cudaFree(d_mq2_bf16);
    cudaFree(d_hx_f32); cudaFree(d_hx_bf16); cudaFree(d_fo_f32); cudaFree(d_fo_bf16);
}

void bench_bf16_aba(cudaStream_t st) {
    constexpr int kExpert = 256;
    constexpr int kUsed = 8;
    constexpr int kEmbd = 2048;
    constexpr int kFf = 512;
    constexpr int kWarm = 5;
    constexpr int kIters = 30;
    constexpr float kLimit = 7.0f;

    struct Case {
        int n_tok;
        bool uniform;
        const char* label;
    };
    const Case cases[] = {
        {16384, false, "16384_zipf"},
        {16384, true,  "16384_unif"},
        {4096,  false, "4096_zipf"},
        {4096,  true,  "4096_unif"},
    };

    const int64_t gu_rows = 2 * kFf;
    const size_t gu_row_b = static_cast<size_t>(kEmbd / x2::kBlock) * x2::kBlockBytes;
    const size_t gu_e_b = ((static_cast<size_t>(gu_rows) * gu_row_b) + 15u) & ~size_t(15u);

    std::mt19937 rng(20261231u);
    auto h_wgu = make_nvfp4_weights(kExpert, gu_rows, kEmbd, gu_e_b, rng);
    std::vector<int64_t> h_at_gu(kExpert);
    for (int e = 0; e < kExpert; ++e) h_at_gu[static_cast<size_t>(e)] = static_cast<int64_t>(e * gu_e_b);

    uint8_t* d_wgu = d_upload(h_wgu);
    int64_t* d_at_gu = d_upload(h_at_gu);

    struct Stats {
        float gu_med, q_med, tot_med;
        float gu_avg, q_avg, tot_avg;
    };
    auto summarize = [&](std::vector<float>& gu, std::vector<float>& q, std::vector<float>& tot) -> Stats {
        auto med = [](std::vector<float> v) {
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            return (n & 1u) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
        };
        auto avg = [](const std::vector<float>& v) {
            double s = 0.0;
            for (float x : v) s += x;
            return static_cast<float>(s / static_cast<double>(v.size()));
        };
        return {med(gu), med(q), med(tot), avg(gu), avg(q), avg(tot)};
    };

    std::printf("\n=== Gate 0 A-B-A Microbench: E=%d used=%d embd=%d ff=%d (warm=%d iters=%d) ===\n",
                kExpert, kUsed, kEmbd, kFf, kWarm, kIters);
    std::printf("A = mul_flat_swiglu_128 (F32 hx_) + quantize_planar_f32\n");
    std::printf("B = mul_flat_swiglu_128_bf16 (BF16 hx_ + SFU) + quantize_planar_bf16\n\n");

    for (const Case& cs : cases) {
        const int n_tok = cs.n_tok;
        const int rr = n_tok * kUsed;
        const int max_t128 = std::min(rr, kExpert + (rr + 127) / 128);

        std::vector<int32_t> h_ids;
        std::vector<float> h_wts;
        build_routing(n_tok, kExpert, kUsed, rng, h_ids, h_wts, cs.uniform);
        auto h_x = make_randn(static_cast<size_t>(n_tok) * static_cast<size_t>(kEmbd), rng, 0.8f);

        int32_t* d_ids = d_upload(h_ids);
        float* d_wts = d_upload(h_wts);
        float* d_x = d_upload(h_x);

        int32_t* d_bounds = d_alloc<int32_t>(kExpert + 1);
        int32_t* d_off = d_alloc<int32_t>(kExpert);
        int32_t* d_tok = d_alloc<int32_t>(rr);
        float* d_rw = d_alloc<float>(rr);
        uint32_t* d_tiles = d_alloc<uint32_t>(max_t128);
        int32_t* d_nt = d_alloc<int32_t>(1);

        nvfp4_x2_sm120_group_route(d_ids, d_wts, nullptr, kExpert, kUsed, n_tok, d_bounds, d_off, d_tok, d_rw, nullptr,
                                   d_tiles, d_nt, max_t128, st);

        uint8_t* d_xq = d_alloc<uint8_t>(x2::rows_bytes(n_tok, kEmbd));
        uint8_t* d_mq2 = d_alloc<uint8_t>(x2::rows_bytes(rr, kFf));
        // Reuse the same hx_ buffer in-place for A (float*) and B (uint16_t*) exactly as production Engine does!
        float* d_hx = d_alloc<float>(static_cast<size_t>(rr) * static_cast<size_t>(kFf));
        nvfp4_x2_sm120_quantize_f32(d_x, nullptr, d_xq, kEmbd, kEmbd, n_tok, st);
        ck(cudaStreamSynchronize(st), "setup sync");
        const int h_nt = d_download(d_nt, 1)[0];

        auto run_interleaved = [&](bool b_first) {
            std::vector<float> a_gu_v(kIters), a_q_v(kIters), a_tot_v(kIters);
            std::vector<float> b_gu_v(kIters), b_q_v(kIters), b_tot_v(kIters);
            std::vector<cudaEvent_t> ae0(kIters), ae1(kIters), ae2(kIters);
            std::vector<cudaEvent_t> be0(kIters), be1(kIters), be2(kIters);
            for (int i = 0; i < kIters; ++i) {
                ck(cudaEventCreate(&ae0[i]), "ae0"); ck(cudaEventCreate(&ae1[i]), "ae1"); ck(cudaEventCreate(&ae2[i]), "ae2");
                ck(cudaEventCreate(&be0[i]), "be0"); ck(cudaEventCreate(&be1[i]), "be1"); ck(cudaEventCreate(&be2[i]), "be2");
            }
            auto do_a = [&](int idx) {
                if (idx >= 0) ck(cudaEventRecord(ae0[idx], st), "ar0");
                nvfp4_x2_sm120_mul_at_flat_swiglu(d_wgu, d_at_gu, kFf, kEmbd, d_xq, d_bounds, d_tiles, d_nt, max_t128,
                                                  n_tok, d_hx, kFf, kLimit, 1.0f, 1.0f, nullptr, nullptr, st, d_tok,
                                                  true);
                if (idx >= 0) ck(cudaEventRecord(ae1[idx], st), "ar1");
                nvfp4_x2_sm120_quantize_f32(d_hx, nullptr, d_mq2, kFf, kFf, rr, st);
                if (idx >= 0) ck(cudaEventRecord(ae2[idx], st), "ar2");
            };
            auto do_b = [&](int idx) {
                if (idx >= 0) ck(cudaEventRecord(be0[idx], st), "br0");
                nvfp4_x2_sm120_mul_at_flat_swiglu_bf16(d_wgu, d_at_gu, kFf, kEmbd, d_xq, d_bounds, d_tiles, d_nt,
                                                       max_t128, n_tok, reinterpret_cast<uint16_t*>(d_hx), kFf, kLimit,
                                                       1.0f, 1.0f, nullptr, nullptr, st, d_tok, true);
                if (idx >= 0) ck(cudaEventRecord(be1[idx], st), "br1");
                nvfp4_x2_sm120_quantize_bf16(reinterpret_cast<const uint16_t*>(d_hx), nullptr, d_mq2, kFf, kFf, rr, st);
                if (idx >= 0) ck(cudaEventRecord(be2[idx], st), "br2");
            };
            for (int w = 0; w < kWarm; ++w) {
                if (!b_first) { do_a(-1); do_b(-1); } else { do_b(-1); do_a(-1); }
            }
            ck(cudaStreamSynchronize(st), "il warm");
            for (int i = 0; i < kIters; ++i) {
                if (!b_first) { do_a(i); do_b(i); } else { do_b(i); do_a(i); }
            }
            ck(cudaStreamSynchronize(st), "il sync");
            for (int i = 0; i < kIters; ++i) {
                ck(cudaEventElapsedTime(&a_gu_v[i], ae0[i], ae1[i]), "ae01");
                ck(cudaEventElapsedTime(&a_q_v[i], ae1[i], ae2[i]), "ae12");
                ck(cudaEventElapsedTime(&a_tot_v[i], ae0[i], ae2[i]), "ae02");
                ck(cudaEventElapsedTime(&b_gu_v[i], be0[i], be1[i]), "be01");
                ck(cudaEventElapsedTime(&b_q_v[i], be1[i], be2[i]), "be12");
                ck(cudaEventElapsedTime(&b_tot_v[i], be0[i], be2[i]), "be02");
                cudaEventDestroy(ae0[i]); cudaEventDestroy(ae1[i]); cudaEventDestroy(ae2[i]);
                cudaEventDestroy(be0[i]); cudaEventDestroy(be1[i]); cudaEventDestroy(be2[i]);
            }
            return std::pair<Stats, Stats>{summarize(a_gu_v, a_q_v, a_tot_v), summarize(b_gu_v, b_q_v, b_tot_v)};
        };

        // Stabilize GPU power/boost clocks before interleaved (A,B) and (B,A) measurement.
        for (int w = 0; w < 30; ++w) {
            nvfp4_x2_sm120_mul_at_flat_swiglu(d_wgu, d_at_gu, kFf, kEmbd, d_xq, d_bounds, d_tiles, d_nt, max_t128,
                                              n_tok, d_hx, kFf, kLimit, 1.0f, 1.0f, nullptr, nullptr, st, d_tok, true);
            nvfp4_x2_sm120_quantize_f32(d_hx, nullptr, d_mq2, kFf, kFf, rr, st);
        }
        ck(cudaStreamSynchronize(st), "thermal stabilize sync");

        const auto [a1, b1] = run_interleaved(false);  // A then B per iter
        const auto [a2, b2] = run_interleaved(true);   // B then A per iter

        const float a_gu  = 0.5f * (a1.gu_med + a2.gu_med);
        const float a_q   = 0.5f * (a1.q_med + a2.q_med);
        const float a_tot = 0.5f * (a1.tot_med + a2.tot_med);
        const float b_gu  = 0.5f * (b1.gu_med + b2.gu_med);
        const float b_q   = 0.5f * (b1.q_med + b2.q_med);
        const float b_tot = 0.5f * (b1.tot_med + b2.tot_med);
        const float drift_a = 100.0f * std::fabs(a2.tot_med - a1.tot_med) / std::max(1e-6f, a_tot);
        const float drift_b = 100.0f * std::fabs(b2.tot_med - b1.tot_med) / std::max(1e-6f, b_tot);
        const float d_gu  = a_gu - b_gu;
        const float d_q   = a_q - b_q;
        const float d_tot = a_tot - b_tot;
        const float proj_640 = d_tot * 640.0f;
        const float d_tot_avg = 0.5f * (a1.tot_avg + a2.tot_avg) - 0.5f * (b1.tot_avg + b2.tot_avg);

        std::printf("[%s] tiles=%d/%d (interleaved AB+BA: A-drift=%.2f%%, B-drift=%.2f%%)\n",
                    cs.label, h_nt, max_t128, drift_a, drift_b);
        std::printf("  AB  A(F32) : gu=%.4f ms  quant=%.4f ms  total=%.4f ms  (mean=%.4f)\n",
                    a1.gu_med, a1.q_med, a1.tot_med, a1.tot_avg);
        std::printf("  AB  B(BF16): gu=%.4f ms  quant=%.4f ms  total=%.4f ms  (mean=%.4f)\n",
                    b1.gu_med, b1.q_med, b1.tot_med, b1.tot_avg);
        std::printf("  BA  A(F32) : gu=%.4f ms  quant=%.4f ms  total=%.4f ms  (mean=%.4f)\n",
                    a2.gu_med, a2.q_med, a2.tot_med, a2.tot_avg);
        std::printf("  BA  B(BF16): gu=%.4f ms  quant=%.4f ms  total=%.4f ms  (mean=%.4f)\n",
                    b2.gu_med, b2.q_med, b2.tot_med, b2.tot_avg);
        std::printf("  Delta      : gu=%+.4f ms  quant=%+.4f ms  total=%+.4f ms (mean=%+.4f) | 640x=%.1f ms (mean %.1f ms)\n\n",
                    d_gu, d_q, d_tot, d_tot_avg, proj_640, d_tot_avg * 640.0f);

        cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_x);
        cudaFree(d_bounds); cudaFree(d_off); cudaFree(d_tok); cudaFree(d_rw); cudaFree(d_tiles); cudaFree(d_nt);
        cudaFree(d_xq); cudaFree(d_mq2); cudaFree(d_hx);
    }

    cudaFree(d_wgu);
    cudaFree(d_at_gu);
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

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (!nvfp4_x2_sm120_built() || !nvfp4_x2_built()) {
        std::printf("SKIP: Blackwell sm_120a NVFP4 x2 kernels not built/supported on this GPU\n");
        return 77;
    }

    if (argc > 1 && std::strcmp(argv[1], "--bench-bf16") == 0) {
        cudaStream_t st = nullptr;
        ck(cudaStreamCreate(&st), "stream");
        bench_bf16_aba(st);
        ck(cudaStreamDestroy(st), "destroy");
        return 0;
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

    // BF16 hx_ + SFU SwiGLU parity & FP64 reference accuracy suite (ff=512/1024, tails, zero/NaN, extreme neg g, cp16).
    test_bf16_hx_fp64_accuracy("bf16_ff512_cp16_pe_lim7", 129, 16, 4, 512, 512, true, 7.0f, true, true, true, rng, st);
    test_bf16_hx_fp64_accuracy("bf16_ff512_nocp16_liminf", 131, 8, 4, 384, 512, false,
                               std::numeric_limits<float>::infinity(), false, true, true, rng, st);
    test_bf16_hx_fp64_accuracy("bf16_ff512_unaligned_w8", 129, 8, 4, 512, 512, true, 7.0f, false, true, false, rng, st);
    test_bf16_hx_fp64_accuracy("bf16_ff1024_cp16_pe", 130, 8, 4, 512, 1024, true, 7.0f, true, true, false, rng, st);
    test_bf16_hx_fp64_accuracy("bf16_qwen4_257_cp16", 257, 32, 8, 2048, 512, true, 7.0f, true, true, false, rng, st);
    std::printf("[PASS] test_bf16_hx_fp64_accuracy\n");

    // Verify BF16 SwiGLU rejects bad alignment / bad ld_dst cleanly.
    {
        uint16_t* dummy = d_alloc<uint16_t>(64);
        bool threw = false;
        try {
            nvfp4_x2_sm120_mul_at_flat_swiglu_bf16(dummy, reinterpret_cast<const int64_t*>(dummy), 512, 512, dummy,
                                                   reinterpret_cast<const int32_t*>(dummy),
                                                   reinterpret_cast<const uint32_t*>(dummy),
                                                   reinterpret_cast<const int32_t*>(dummy), 1, 1, dummy + 1, 512, 7.0f,
                                                   1.0f, 1.0f, nullptr, nullptr, st, nullptr, true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        bool threw_ld = false;
        try {
            nvfp4_x2_sm120_mul_at_flat_swiglu_bf16(dummy, reinterpret_cast<const int64_t*>(dummy), 512, 512, dummy,
                                                   reinterpret_cast<const int32_t*>(dummy),
                                                   reinterpret_cast<const uint32_t*>(dummy),
                                                   reinterpret_cast<const int32_t*>(dummy), 1, 1, dummy, 514, 7.0f,
                                                   1.0f, 1.0f, nullptr, nullptr, st, nullptr, true);
        } catch (const std::runtime_error&) {
            threw_ld = true;
        }
        cudaFree(dummy);
        if (!threw) fail("nvfp4_x2_sm120_mul_at_flat_swiglu_bf16 accepted unaligned dst_bf16");
        if (!threw_ld) fail("nvfp4_x2_sm120_mul_at_flat_swiglu_bf16 accepted ld_dst % 8 != 0");
    }

    // Verify Mmq wrapper rejects bad args cleanly.
    Mmq mmq;
    if (mmq.mul_at_flat_128(nullptr, nullptr, kTypeNvfp4, 128, 512, nullptr, nullptr, nullptr, nullptr, 1, nullptr, 1,
                            nullptr, 128, st, nullptr))
        fail("Mmq::mul_at_flat_128 accepted null pointers");
    if (mmq.mul_at_flat_swiglu_128_bf16(nullptr, nullptr, kTypeNvfp4, 512, 512, nullptr, nullptr, nullptr, nullptr, 1,
                                        1, nullptr, 512, 7.0f, 1.0f, 1.0f, nullptr, nullptr, st, nullptr))
        fail("Mmq::mul_at_flat_swiglu_128_bf16 accepted null pointers");
    {
        uint16_t* dummy = d_alloc<uint16_t>(64);
        if (mmq.mul_at_flat_swiglu_128_bf16(dummy, reinterpret_cast<const int64_t*>(dummy), kTypeNvfp4, 512, 512,
                                            dummy, reinterpret_cast<const int32_t*>(dummy),
                                            reinterpret_cast<const uint32_t*>(dummy),
                                            reinterpret_cast<const int32_t*>(dummy), 1, 1, dummy + 1, 512, 7.0f, 1.0f,
                                            1.0f, nullptr, nullptr, st, nullptr, true) ||
            mmq.mul_at_flat_swiglu_128_bf16(dummy, reinterpret_cast<const int64_t*>(dummy), kTypeNvfp4, 512, 512,
                                            dummy, reinterpret_cast<const int32_t*>(dummy),
                                            reinterpret_cast<const uint32_t*>(dummy),
                                            reinterpret_cast<const int32_t*>(dummy), 1, 1, dummy, 514, 7.0f, 1.0f,
                                            1.0f, nullptr, nullptr, st, nullptr, true) ||
            mmq.mul_at_flat_swiglu_128_bf16(dummy, reinterpret_cast<const int64_t*>(dummy), 8 /*Q8_0*/, 512, 512,
                                            dummy, reinterpret_cast<const int32_t*>(dummy),
                                            reinterpret_cast<const uint32_t*>(dummy),
                                            reinterpret_cast<const int32_t*>(dummy), 1, 1, dummy, 512, 7.0f, 1.0f,
                                            1.0f, nullptr, nullptr, st, nullptr, true)) {
            cudaFree(dummy);
            fail("Mmq::mul_at_flat_swiglu_128_bf16 accepted invalid alignment/ld/type");
        }
        cudaFree(dummy);
    }

    ck(cudaStreamDestroy(st), "destroy");
    std::printf("ALL poly_nvfp4_x2_sm120_test CHECKS PASSED!\n");
    return 0;
}
