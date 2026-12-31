// src/poly/moe_nvfp4_sm120_test.cu - Standalone unit, FP64 parity, edge-case, and CUDA Graph test suite
// for the Blackwell sm_120a grouped MoE-NVFP4 decode & batch operator (moe_nvfp4_sm120.{hpp,cu}).
//
// Exit codes: 0 = PASS, 77 = skipped (no Blackwell sm_120a NVFP4 support), 1 = FAIL.
#include "cuda_hw_topo.hpp"
#include "moe_nvfp4_sm120.hpp"
#include "nvfp4_x2.hpp"
#include "nvfp4_x2_quant.hpp"
#include "strata/poly/kernels.hpp"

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

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace strata::poly;
using namespace strata::poly::x2;

namespace {

#define CK(expr)                                                                                                      \
    do {                                                                                                              \
        const cudaError_t _e = (expr);                                                                                \
        if (_e != cudaSuccess) {                                                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,                         \
                         cudaGetErrorString(_e));                                                                     \
            std::exit(1);                                                                                             \
        }                                                                                                             \
    } while (0)

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float next_f01() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float next_signed() { return next_f01() * 2.0f - 1.0f; }
};

double host_ue4m3_to_f64(uint8_t s) {
    const uint32_t e = (s >> 3) & 0xFu;
    const uint32_t m = s & 0x7u;
    if (e == 0) return static_cast<double>(m) / 512.0;
    if (e == 15 && m == 7) return 0.0;
    return std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);
}

#ifdef STRATA_X2_HAS_FP4
double host_e2m1_to_f64(unsigned code) { return static_cast<double>(e2m1_value(code)); }

void host_dequant_nvfp4_row(const uint8_t* row_ptr, int cols, double* out) {
    const int n_blk = cols / kBlock;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * kBlockBytes;
        for (int s = 0; s < 4; ++s) {
            const double d = host_ue4m3_to_f64(blk[s]);
            const uint8_t* q = blk + 4 + 8 * s;
            double* dst = out + b * 64 + s * 16;
            for (int j = 0; j < 8; ++j) {
                dst[j] = host_e2m1_to_f64(q[j] & 0xFu) * d;
                dst[j + 8] = host_e2m1_to_f64(q[j] >> 4) * d;
            }
        }
    }
}

void host_quantize_x2_row(const float* x, int cols, uint8_t* dst_row, float& dst_g) {
    const float g = host_row_scale(x, cols);
    dst_g = g;
    for (int s = 0; s < cols / 16; ++s) {
        quantize16(x + 16 * s, g, dst_row, s);
    }
}

void host_dequant_x2_row(const uint8_t* row, float g, int cols, double* out) {
    const int n_blk = cols / kBlock;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t* pair = row + static_cast<size_t>(b) * kPairBytes;
        const uint8_t* b0 = pair;
        const uint8_t* b1 = pair + kBlockBytes;
        for (int s = 0; s < 4; ++s) {
            const double d0 = host_ue4m3_to_f64(b0[s]);
            const double d1 = host_ue4m3_to_f64(b1[s]);
            const uint8_t* q0 = b0 + 4 + 8 * s;
            const uint8_t* q1 = b1 + 4 + 8 * s;
            double* dst = out + b * 64 + s * 16;
            for (int j = 0; j < 8; ++j) {
                dst[j] = static_cast<double>(g) *
                         (host_e2m1_to_f64(q0[j] & 0xFu) * d0 + host_e2m1_to_f64(q1[j] & 0xFu) * d1);
                dst[j + 8] = static_cast<double>(g) *
                             (host_e2m1_to_f64(q0[j] >> 4) * d0 + host_e2m1_to_f64(q1[j] >> 4) * d1);
            }
        }
    }
}
#endif

double host_swiglu_clamp(double raw_g, double raw_u, double s_gate, double s_up, double limit) {
    const double g = std::min(raw_g * s_gate, limit);
    const double u = std::min(std::max(raw_u * s_up, -limit), limit);
    return (g / (1.0 + std::exp(-g))) * u;
}

double dot_f64(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

struct ErrStats {
    double max_rel = 0.0;
    double l2_rel = 0.0;
    double max_abs = 0.0;
    size_t nan_inf_count = 0;
};

ErrStats compute_err(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats st;
    double max_ref = 1e-12;
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = got[i];
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++st.nan_inf_count;
            continue;
        }
        const double d = std::fabs(static_cast<double>(g) - r);
        st.max_abs = std::max(st.max_abs, d);
        max_ref = std::max(max_ref, std::fabs(r));
        sum_diff2 += d * d;
        sum_ref2 += r * r;
    }
    st.max_rel = st.max_abs / max_ref;
    st.l2_rel = std::sqrt(sum_diff2 / std::max(sum_ref2, 1e-24));
    return st;
}

std::vector<int32_t> gen_zipf_routing(int n_exp, int n_used, int n_tok, double alpha, uint32_t seed) {
    std::vector<double> cdf(static_cast<size_t>(n_exp));
    double csum = 0.0;
    for (int e = 0; e < n_exp; ++e) {
        csum += (alpha > 0.0) ? (1.0 / std::pow(static_cast<double>(e + 1), alpha)) : 1.0;
        cdf[static_cast<size_t>(e)] = csum;
    }
    for (double& v : cdf) v /= csum;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int32_t> out(static_cast<size_t>(n_tok) * static_cast<size_t>(n_used));
    for (int t = 0; t < n_tok; ++t) {
        std::vector<int> picked;
        picked.reserve(static_cast<size_t>(n_used));
        for (int slot = 0; slot < n_used; ++slot) {
            int e = -1;
            for (int tries = 0; tries < 256; ++tries) {
                const double u = u01(rng);
                int cand = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (cand >= n_exp) cand = n_exp - 1;
                if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
                    e = cand;
                    break;
                }
            }
            if (e < 0) {
                for (int cand = 0; cand < n_exp; ++cand) {
                    if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
                        e = cand;
                        break;
                    }
                }
            }
            picked.push_back(e);
            out[static_cast<size_t>(t * n_used + slot)] = static_cast<int32_t>(e);
        }
    }
    return out;
}

std::vector<int32_t> gen_boundary_skew_routing(int n_exp, int n_used, int n_tok) {
    std::vector<std::vector<int>> tok_exps(static_cast<size_t>(n_tok));
    const int target_cnts[] = {33, 32, 31, 17, 16, 15, 1, 1, 2, 7, 8, 9};
    int cur_exp = 0;
    for (int c : target_cnts) {
        if (c > n_tok) continue;
        int placed = 0;
        for (int t = 0; t < n_tok && placed < c; ++t) {
            if (static_cast<int>(tok_exps[static_cast<size_t>(t)].size()) < n_used) {
                tok_exps[static_cast<size_t>(t)].push_back(cur_exp);
                ++placed;
            }
        }
        ++cur_exp;
    }
    int next_e = cur_exp;
    for (int t = 0; t < n_tok; ++t) {
        while (static_cast<int>(tok_exps[static_cast<size_t>(t)].size()) < n_used) {
            int e = next_e % n_exp;
            if (e < cur_exp) e = cur_exp + (e % (n_exp - cur_exp));
            auto& v = tok_exps[static_cast<size_t>(t)];
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
            ++next_e;
        }
    }
    std::vector<int32_t> ids(static_cast<size_t>(n_tok) * static_cast<size_t>(n_used));
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_used; ++k) {
            ids[static_cast<size_t>(t * n_used + k)] = tok_exps[static_cast<size_t>(t)][static_cast<size_t>(k)];
        }
    }
    return ids;
}

#ifdef STRATA_X2_HAS_FP4
struct TestFixture {
    int n_expert = 0;
    int phys_exp = 0;
    int n_embd = 0;
    int n_ff = 0;
    int max_tok = 0;
    int n_used = 0;
    size_t gu_row = 0;
    size_t d_row = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t exp_bytes = 0;

    std::vector<uint8_t> h_blobs;
    std::vector<float> h_gs;
    std::vector<float> h_us;
    std::vector<float> h_x;
    std::vector<const void*> h_table;
    std::vector<std::vector<double>> deq_g;
    std::vector<std::vector<double>> deq_u;
    std::vector<std::vector<double>> deq_d;

    uint8_t* d_blobs = nullptr;
    const void** d_table = nullptr;
    float* d_gs = nullptr;
    float* d_us = nullptr;
    float* d_x = nullptr;
    float* d_g_buf = nullptr;
    float* d_h_buf = nullptr;
    float* d_out = nullptr;
    int32_t* d_ids = nullptr;

    void init(int exp_cnt, int phys_cnt, int embd, int ff, int max_r, int used, uint64_t seed) {
        n_expert = exp_cnt;
        phys_exp = phys_cnt;
        n_embd = embd;
        n_ff = ff;
        max_tok = max_r;
        n_used = used;
        gu_row = static_cast<size_t>(n_embd / kBlock) * kBlockBytes;
        d_row = static_cast<size_t>(n_ff / kBlock) * kBlockBytes;
        up_off = static_cast<size_t>(n_ff) * gu_row;
        down_off = 2u * up_off;
        exp_bytes = ((down_off + static_cast<size_t>(n_embd) * d_row) + 15u) & ~size_t(15u);

        SplitMix64 rng(seed);
        h_blobs.assign(static_cast<size_t>(phys_exp) * exp_bytes, 0u);
        for (int pe = 0; pe < phys_exp; ++pe) {
            uint8_t* bp = h_blobs.data() + static_cast<size_t>(pe) * exp_bytes;
            const size_t data_bytes = down_off + static_cast<size_t>(n_embd) * d_row;
            const size_t n_blk = data_bytes / kBlockBytes;
            for (size_t b = 0; b < n_blk; ++b) {
                uint8_t* blk = bp + b * kBlockBytes;
                for (int s = 0; s < 4; ++s) {
                    const uint64_t u = rng.next();
                    const uint32_t exp = ((u & 63u) == 0u) ? 0u : (8u + static_cast<uint32_t>((u >> 8) % 5u));
                    const uint32_t man = static_cast<uint32_t>((u >> 16) & 7u);
                    blk[s] = static_cast<uint8_t>((exp << 3) | man);
                }
                for (int j = 0; j < 32; ++j) blk[4 + j] = static_cast<uint8_t>(rng.next() & 0xFFu);
            }
        }

        h_gs.resize(static_cast<size_t>(n_expert));
        h_us.resize(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) {
            h_gs[static_cast<size_t>(e)] = 1.5e-4f + 1.0e-4f * rng.next_f01();
            h_us[static_cast<size_t>(e)] = 1.5e-4f + 1.0e-4f * rng.next_f01();
        }

        const int max_rr = max_tok * n_used;
        h_x.resize(static_cast<size_t>(max_tok) * static_cast<size_t>(n_embd));
        for (float& v : h_x) v = rng.next_signed() * 1.5f;

        CK(cudaMalloc(&d_blobs, h_blobs.size()));
        CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));

        h_table.resize(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) {
            h_table[static_cast<size_t>(e)] = d_blobs + static_cast<size_t>(e % phys_exp) * exp_bytes;
        }
        CK(cudaMalloc(&d_table, static_cast<size_t>(n_expert) * sizeof(void*)));
        CK(cudaMemcpy(d_table, h_table.data(), static_cast<size_t>(n_expert) * sizeof(void*), cudaMemcpyHostToDevice));

        CK(cudaMalloc(&d_gs, static_cast<size_t>(n_expert) * sizeof(float)));
        CK(cudaMalloc(&d_us, static_cast<size_t>(n_expert) * sizeof(float)));
        CK(cudaMemcpy(d_gs, h_gs.data(), static_cast<size_t>(n_expert) * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_us, h_us.data(), static_cast<size_t>(n_expert) * sizeof(float), cudaMemcpyHostToDevice));

        CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_g_buf, static_cast<size_t>(max_rr) * 2u * static_cast<size_t>(n_ff) * sizeof(float)));
        CK(cudaMalloc(&d_h_buf, static_cast<size_t>(max_rr) * static_cast<size_t>(n_ff) * sizeof(float)));
        CK(cudaMalloc(&d_out, static_cast<size_t>(max_rr) * static_cast<size_t>(n_embd) * sizeof(float)));
        CK(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)));

        deq_g.resize(static_cast<size_t>(phys_exp));
        deq_u.resize(static_cast<size_t>(phys_exp));
        deq_d.resize(static_cast<size_t>(phys_exp));
    }

    void destroy() {
        cudaFree(d_blobs);
        cudaFree(d_table);
        cudaFree(d_gs);
        cudaFree(d_us);
        cudaFree(d_x);
        cudaFree(d_g_buf);
        cudaFree(d_h_buf);
        cudaFree(d_out);
        cudaFree(d_ids);
    }

    int get_deq(int e) {
        const int pe = e % phys_exp;
        if (deq_g[static_cast<size_t>(pe)].empty()) {
            const uint8_t* bp = h_blobs.data() + static_cast<size_t>(pe) * exp_bytes;
            deq_g[static_cast<size_t>(pe)].resize(static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd));
            deq_u[static_cast<size_t>(pe)].resize(static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd));
            deq_d[static_cast<size_t>(pe)].resize(static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff));
            for (int r = 0; r < n_ff; ++r) {
                host_dequant_nvfp4_row(bp + static_cast<size_t>(r) * gu_row, n_embd,
                                       &deq_g[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd]);
                host_dequant_nvfp4_row(bp + up_off + static_cast<size_t>(r) * gu_row, n_embd,
                                       &deq_u[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd]);
            }
            for (int r = 0; r < n_embd; ++r) {
                host_dequant_nvfp4_row(bp + down_off + static_cast<size_t>(r) * d_row, n_ff,
                                       &deq_d[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_ff]);
            }
        }
        return pe;
    }

    MoeNvfp4Sm120Args make_args(int n_tok, bool use_scales, float clamp_limit) const {
        MoeNvfp4Sm120Args a{};
        a.table = d_table;
        a.ids = d_ids;
        a.up_off = up_off;
        a.down_off = down_off;
        a.x = d_x;
        a.g_buf = d_g_buf;
        a.h_buf = d_h_buf;
        a.out = d_out;
        a.gate_scale = use_scales ? d_gs : nullptr;
        a.up_scale = use_scales ? d_us : nullptr;
        a.clamp_limit = clamp_limit;
        a.n_expert = n_expert;
        a.n_tok = n_tok;
        a.n_used = n_used;
        a.n_embd = n_embd;
        a.n_ff = n_ff;
        return a;
    }

    bool verify_case(const char* label, int n_tok, const std::vector<int32_t>& h_ids,
                     bool use_scales, float clamp_limit, bool check_graph, int sample_slots,
                     cudaStream_t st, const std::vector<bool>* null_mask = nullptr) {
        const int rr = n_tok * n_used;
        CK(cudaMemcpyAsync(d_ids, h_ids.data(), static_cast<size_t>(rr) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(d_out, 0xCC, static_cast<size_t>(rr) * static_cast<size_t>(n_embd) * sizeof(float), st));
        CK(cudaMemsetAsync(d_g_buf, 0xCC, static_cast<size_t>(rr) * 2u * static_cast<size_t>(n_ff) * sizeof(float), st));
        CK(cudaMemsetAsync(d_h_buf, 0xCC, static_cast<size_t>(rr) * static_cast<size_t>(n_ff) * sizeof(float), st));

        const MoeNvfp4Sm120Args a = make_args(n_tok, use_scales, clamp_limit);
        if (!moe_nvfp4_sm120_run(a, st)) {
            std::fprintf(stderr, "FAIL [%s]: moe_nvfp4_sm120_run returned false\n", label);
            return false;
        }
        CK(cudaStreamSynchronize(st));

        std::vector<float> got(static_cast<size_t>(rr) * static_cast<size_t>(n_embd));
        CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Optional CUDA Graph 3x bit-exact replay check
        bool graph_ok = true;
        if (check_graph) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            const bool cap_ok = moe_nvfp4_sm120_run(a, st);
            CK(cudaStreamEndCapture(st, &graph));
            if (!cap_ok) {
                std::fprintf(stderr, "FAIL [%s]: run returned false during graph capture\n", label);
                cudaGraphDestroy(graph);
                return false;
            }
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            std::vector<float> got_g(got.size());
            for (int rep = 0; rep < 3; ++rep) {
                CK(cudaMemsetAsync(d_out, 0xAA, got.size() * sizeof(float), st));
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(got_g.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (std::memcmp(got.data(), got_g.data(), got.size() * sizeof(float)) != 0) graph_ok = false;
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }

        const bool is_tc = (n_tok >= moe_nvfp4_sm120_tc_min_tokens());
        const int stride = std::max(1, rr / std::max(1, sample_slots));
        std::vector<float> got_s;
        std::vector<double> ref_fp32_s;
        std::vector<double> ref_x2_s;
        std::vector<double> xd(static_cast<size_t>(n_embd));
        std::vector<double> xqd(static_cast<size_t>(n_embd));
        std::vector<double> hd(static_cast<size_t>(n_ff));
        std::vector<float> hf(static_cast<size_t>(n_ff));
        std::vector<double> hqd(static_cast<size_t>(n_ff));
        std::vector<uint8_t> tmp_xq(row_bytes(n_embd));
        std::vector<uint8_t> tmp_hq(row_bytes(n_ff));

        bool zeros_ok = true;
        int checked_zero_slots = 0;
        for (int slot = 0; slot < rr; ++slot) {
            const int32_t e = h_ids[static_cast<size_t>(slot)];
            const bool is_invalid = (e < 0 || e >= n_expert) ||
                                    (null_mask != nullptr && (*null_mask)[static_cast<size_t>(e)]);
            if (is_invalid) {
                ++checked_zero_slots;
                for (int c = 0; c < n_embd; ++c) {
                    if (got[static_cast<size_t>(slot) * n_embd + c] != 0.0f) zeros_ok = false;
                }
                continue;
            }
            if ((slot % stride) != 0) continue;

            const int tok = slot / n_used;
            const int pe = get_deq(e);
            const double gs = use_scales ? static_cast<double>(h_gs[static_cast<size_t>(e)]) : 1.0;
            const double us = use_scales ? static_cast<double>(h_us[static_cast<size_t>(e)]) : 1.0;

            for (int k = 0; k < n_embd; ++k) xd[static_cast<size_t>(k)] = static_cast<double>(h_x[static_cast<size_t>(tok) * n_embd + k]);
            for (int r = 0; r < n_ff; ++r) {
                hd[static_cast<size_t>(r)] = host_swiglu_clamp(
                    dot_f64(&deq_g[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd], xd.data(), n_embd),
                    dot_f64(&deq_u[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd], xd.data(), n_embd),
                    gs, us, static_cast<double>(clamp_limit));
            }
            for (int r = 0; r < n_embd; ++r) {
                got_s.push_back(got[static_cast<size_t>(slot) * n_embd + r]);
                ref_fp32_s.push_back(dot_f64(&deq_d[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_ff], hd.data(), n_ff));
            }

            if (is_tc) {
                float gx = 0.0f;
                host_quantize_x2_row(&h_x[static_cast<size_t>(tok) * n_embd], n_embd, tmp_xq.data(), gx);
                host_dequant_x2_row(tmp_xq.data(), gx, n_embd, xqd.data());
                for (int r = 0; r < n_ff; ++r) {
                    const double gv = dot_f64(&deq_g[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd], xqd.data(), n_embd);
                    const double uv = dot_f64(&deq_u[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd], xqd.data(), n_embd);
                    hf[static_cast<size_t>(r)] = static_cast<float>(host_swiglu_clamp(gv, uv, gs, us, static_cast<double>(clamp_limit)));
                }
                float gh = 0.0f;
                host_quantize_x2_row(hf.data(), n_ff, tmp_hq.data(), gh);
                host_dequant_x2_row(tmp_hq.data(), gh, n_ff, hqd.data());
                for (int r = 0; r < n_embd; ++r) {
                    ref_x2_s.push_back(dot_f64(&deq_d[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_ff], hqd.data(), n_ff));
                }
            }
        }

        const ErrStats err_fp32 = compute_err(got_s, ref_fp32_s);
        ErrStats err_x2{};
        const bool fp32_finite = (err_fp32.nan_inf_count == 0) && std::isfinite(err_fp32.max_rel) &&
                                 std::isfinite(err_fp32.l2_rel);
        bool ok = zeros_ok && graph_ok && fp32_finite;
        if (!is_tc) {
            ok = ok && (err_fp32.max_rel < 1e-5);
            std::printf("  [GEMV] %-32s R=%3d (%dx%d) | max_rel=%.3e l2_rel=%.3e nan=%zu | zeros=%s(%d) | graph=%s | %s\n",
                        label, n_tok, n_embd, n_ff, err_fp32.max_rel, err_fp32.l2_rel, err_fp32.nan_inf_count,
                        zeros_ok ? "OK" : "FAIL", checked_zero_slots,
                        check_graph ? (graph_ok ? "EXACT" : "DIFF") : "SKIP", ok ? "PASS" : "FAIL");
        } else {
            err_x2 = compute_err(got_s, ref_x2_s);
            const bool x2_finite = (err_x2.nan_inf_count == 0) && std::isfinite(err_x2.max_rel) &&
                                   std::isfinite(err_x2.l2_rel);
            ok = ok && x2_finite && (err_x2.l2_rel < 1e-3) && (err_fp32.l2_rel < 0.05);
            std::printf("  [TC  ] %-32s R=%3d (%dx%d) | x2_l2=%.3e fp32_l2=%.3e nan=%zu | zeros=%s(%d) | graph=%s | %s\n",
                        label, n_tok, n_embd, n_ff, err_x2.l2_rel, err_fp32.l2_rel,
                        err_fp32.nan_inf_count + err_x2.nan_inf_count,
                        zeros_ok ? "OK" : "FAIL", checked_zero_slots,
                        check_graph ? (graph_ok ? "EXACT" : "DIFF") : "SKIP", ok ? "PASS" : "FAIL");
        }
        return ok;
    }

    bool verify_output_buf(const char* label, int n_tok, const std::vector<int32_t>& h_ids,
                           const std::vector<float>& got, bool use_scales, float clamp_limit,
                           int sample_slots) {
        const int rr = n_tok * n_used;
        const bool is_tc = (n_tok >= moe_nvfp4_sm120_tc_min_tokens());
        const int stride = std::max(1, rr / std::max(1, sample_slots));
        std::vector<float> got_s;
        std::vector<double> ref_fp32_s, ref_x2_s;
        std::vector<double> xd(static_cast<size_t>(n_embd)), xqd(static_cast<size_t>(n_embd));
        std::vector<double> hd(static_cast<size_t>(n_ff)), hqd(static_cast<size_t>(n_ff));
        std::vector<float> hf(static_cast<size_t>(n_ff));
        std::vector<uint8_t> tmp_xq(row_bytes(n_embd)), tmp_hq(row_bytes(n_ff));
        for (int slot = 0; slot < rr; slot += stride) {
            const int32_t e = h_ids[static_cast<size_t>(slot)];
            const int tok = slot / n_used;
            const int pe = get_deq(e);
            const double gs = use_scales ? static_cast<double>(h_gs[static_cast<size_t>(e)]) : 1.0;
            const double us = use_scales ? static_cast<double>(h_us[static_cast<size_t>(e)]) : 1.0;
            for (int k = 0; k < n_embd; ++k)
                xd[static_cast<size_t>(k)] = static_cast<double>(h_x[static_cast<size_t>(tok) * n_embd + k]);
            for (int r = 0; r < n_ff; ++r) {
                hd[static_cast<size_t>(r)] = host_swiglu_clamp(
                    dot_f64(&deq_g[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd], xd.data(), n_embd),
                    dot_f64(&deq_u[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd], xd.data(), n_embd),
                    gs, us, static_cast<double>(clamp_limit));
            }
            for (int r = 0; r < n_embd; ++r) {
                got_s.push_back(got[static_cast<size_t>(slot) * n_embd + r]);
                ref_fp32_s.push_back(
                    dot_f64(&deq_d[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_ff], hd.data(), n_ff));
            }
            if (is_tc) {
                float gx = 0.0f;
                host_quantize_x2_row(&h_x[static_cast<size_t>(tok) * n_embd], n_embd, tmp_xq.data(), gx);
                host_dequant_x2_row(tmp_xq.data(), gx, n_embd, xqd.data());
                for (int r = 0; r < n_ff; ++r) {
                    const double gv = dot_f64(&deq_g[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd], xqd.data(), n_embd);
                    const double uv = dot_f64(&deq_u[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_embd], xqd.data(), n_embd);
                    hf[static_cast<size_t>(r)] = static_cast<float>(host_swiglu_clamp(gv, uv, gs, us, static_cast<double>(clamp_limit)));
                }
                float gh = 0.0f;
                host_quantize_x2_row(hf.data(), n_ff, tmp_hq.data(), gh);
                host_dequant_x2_row(tmp_hq.data(), gh, n_ff, hqd.data());
                for (int r = 0; r < n_embd; ++r) {
                    ref_x2_s.push_back(dot_f64(&deq_d[static_cast<size_t>(pe)][static_cast<size_t>(r) * n_ff], hqd.data(), n_ff));
                }
            }
        }
        const ErrStats ef = compute_err(got_s, ref_fp32_s);
        const ErrStats ex = is_tc ? compute_err(got_s, ref_x2_s) : ErrStats{};
        const bool ok = ef.nan_inf_count == 0 && std::isfinite(ef.max_rel) && std::isfinite(ef.l2_rel) &&
                        (!is_tc ? (ef.max_rel < 1e-5)
                                : (ex.nan_inf_count == 0 && std::isfinite(ex.l2_rel) && ex.l2_rel < 1e-3 &&
                                   ef.l2_rel < 0.05));
        std::printf("  [CHK ] %-32s R=%3d (%dx%d) | x2_l2=%.3e fp32_l2=%.3e nan=%zu | %s\n",
                    label, n_tok, n_embd, n_ff, is_tc ? ex.l2_rel : ef.max_rel, ef.l2_rel,
                    ef.nan_inf_count + ex.nan_inf_count, ok ? "PASS" : "FAIL");
        return ok;
    }
};
#endif  // STRATA_X2_HAS_FP4

bool test_default_off_and_override() {
    auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    };
    const char* const kL2Env = "STRATA_POLY_CUDA_MOE_NVFP4_L2_STREAM";
    const char* prev_l2 = std::getenv(kL2Env);
    const bool had_l2 = (prev_l2 != nullptr);
    const std::string prev_l2_val = had_l2 ? std::string(prev_l2) : std::string();

    moe_nvfp4_sm120_set_override(-1);
    moe_nvfp4_l2_stream_override(-1);
    cuda_detail::reset_active_cuda_tier_defaults();
    cuda_detail::set_cuda_autotune_override_for_test(1);
    set_env(kL2Env, nullptr);
    moe_nvfp4_l2_stream_reset_env_cache_for_test();

    constexpr uint64_t kGiB = uint64_t(1) << 30;
    cuda_detail::CudaHwTopo t96{};
    t96.sm_major = 12;
    t96.sm_minor = 0;
    t96.sm_count = 188;
    t96.total_vram_bytes = 96 * kGiB;
    t96.host_ram_bytes = 128 * kGiB;
    cuda_detail::CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;

    const char* env = std::getenv("STRATA_POLY_CUDA_MOE_NVFP4");
    bool ok = true;

#if !defined(_WIN32)
    // Verify STRATA_POLY_CUDA_MOE_NVFP4=0 rolls back graduated sm120-96g-linux (settled & early)
    // in a fresh child BEFORE the parent initializes static-cached env inside moe_nvfp4_sm120_enabled()
    // and BEFORE CUDA runtime initialization.
    {
        std::fflush(stdout);
        std::fflush(stderr);
        const pid_t pid = fork();
        if (pid < 0) {
            std::fprintf(stderr, "FAIL: fork() failed for STRATA_POLY_CUDA_MOE_NVFP4=0 rollback check\n");
            ok = false;
        } else if (pid == 0) {
            set_env("STRATA_POLY_CUDA_MOE_NVFP4", "0");
            cuda_detail::set_cuda_autotune_override_for_test(1);
            cuda_detail::set_active_cuda_tier_defaults(cuda_detail::cuda_tier_defaults(t96, ctx_res, true));
            const bool settled_off = !moe_nvfp4_sm120_enabled();
            cuda_detail::set_active_cuda_tier_defaults(cuda_detail::cuda_tier_defaults_early(t96, false, false, true));
            const bool early_off = !moe_nvfp4_sm120_enabled();
            _exit((settled_off && early_off) ? 0 : 1);
        } else {
            int status = 0;
            if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                std::fprintf(stderr,
                             "FAIL: STRATA_POLY_CUDA_MOE_NVFP4=0 did not roll back sm120-96g-linux moe_nvfp4\n");
                ok = false;
            }
        }
    }
#endif

    if (!env || !*env) {
        if (moe_nvfp4_sm120_enabled()) {
            std::fprintf(stderr, "FAIL: moe_nvfp4_sm120_enabled() must be false when env unset\n");
            ok = false;
        }
    }
    moe_nvfp4_sm120_set_override(1);
    if (!moe_nvfp4_sm120_enabled()) {
        std::fprintf(stderr, "FAIL: override(1) did not enable\n");
        ok = false;
    }
    moe_nvfp4_sm120_set_override(0);
    if (moe_nvfp4_sm120_enabled()) {
        std::fprintf(stderr, "FAIL: override(0) did not disable\n");
        ok = false;
    }
    moe_nvfp4_sm120_set_override(-1);

    // L2-stream tri-state, hardware-tier defaults (synthetic CudaHwTopo), and STRATA_CUDA_AUTOTUNE=0 rollback:
    if (moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 6) {
        std::fprintf(stderr, "FAIL: L2-stream must be OFF (tc_min=6) on baseline tier when env unset\n");
        ok = false;
    }
    {
        // sm120-96g-linux (Qwen4, !dump): graduated ON (settled & early) when env unset,
        // and rolled back atomically by STRATA_CUDA_AUTOTUNE=0 (and STRATA_POLY_CUDA_MOE_NVFP4=0).
        cuda_detail::set_active_cuda_tier_defaults(cuda_detail::cuda_tier_defaults_early(t96, false, false, true));
        if ((!env || !*env) && !moe_nvfp4_sm120_enabled()) {
            std::fprintf(stderr, "FAIL: moe_nvfp4_sm120_enabled() must be ON on sm120-96g-linux early when env unset\n");
            ok = false;
        }
        cuda_detail::set_active_cuda_tier_defaults(cuda_detail::cuda_tier_defaults(t96, ctx_res, true));
        if ((!env || !*env) && !moe_nvfp4_sm120_enabled()) {
            std::fprintf(stderr, "FAIL: moe_nvfp4_sm120_enabled() must be ON on sm120-96g-linux when env unset\n");
            ok = false;
        }
        if (env && *env && cuda_detail::parse_optional_bool_str(env) == 0 && moe_nvfp4_sm120_enabled()) {
            std::fprintf(stderr, "FAIL: explicit STRATA_POLY_CUDA_MOE_NVFP4=0 did not disable on sm120-96g-linux\n");
            ok = false;
        }
        cuda_detail::set_cuda_autotune_override_for_test(0);
        if (moe_nvfp4_sm120_enabled()) {
            std::fprintf(stderr, "FAIL: STRATA_CUDA_AUTOTUNE=0 did not roll back sm120-96g-linux moe_nvfp4\n");
            ok = false;
        }
        cuda_detail::set_cuda_autotune_override_for_test(1);
        if ((!env || !*env) && !moe_nvfp4_sm120_enabled()) {
            std::fprintf(stderr, "FAIL: moe_nvfp4_sm120_enabled() did not re-enable after autotune override=1\n");
            ok = false;
        }
        // L2-stream is strictly opt-in (default OFF on ALL tiers including sm120-96g-linux).
        if (moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 6) {
            std::fprintf(stderr, "FAIL: L2-stream must stay OFF (tc_min=6) on sm120-96g-linux when env unset\n");
            ok = false;
        }
        // Explicit env=1 opts in (tc_min=9), and STRATA_CUDA_AUTOTUNE=0 rolls it back atomically.
        set_env(kL2Env, "1");
        moe_nvfp4_l2_stream_reset_env_cache_for_test();
        if (!moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 9) {
            std::fprintf(stderr, "FAIL: explicit L2_STREAM=1 did not enable on sm120-96g-linux\n");
            ok = false;
        }
        cuda_detail::set_cuda_autotune_override_for_test(0);
        if (moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 6) {
            std::fprintf(stderr, "FAIL: STRATA_CUDA_AUTOTUNE=0 did not roll back explicit L2-stream=1\n");
            ok = false;
        }
        cuda_detail::set_cuda_autotune_override_for_test(1);
        set_env(kL2Env, "0");
        moe_nvfp4_l2_stream_reset_env_cache_for_test();
        if (moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 6) {
            std::fprintf(stderr, "FAIL: explicit L2_STREAM=0 did not disable on sm120-96g-linux\n");
            ok = false;
        }

        // Non-96g tiers (sm89-24g, sm120-8g-wddm, sm121-gb10) stay OFF when unset for L2-stream; explicit =1 opts in.
        cuda_detail::CudaHwTopo t89{};
        t89.sm_major = 8; t89.sm_minor = 9; t89.sm_count = 128;
        t89.total_vram_bytes = 24 * kGiB; t89.host_ram_bytes = 64 * kGiB;
        cuda_detail::CudaHwTopo t89_16w{};
        t89_16w.sm_major = 8; t89_16w.sm_minor = 9; t89_16w.sm_count = 64;
        t89_16w.total_vram_bytes = 16 * kGiB; t89_16w.host_ram_bytes = 32 * kGiB;
        t89_16w.is_windows = true; t89_16w.is_wddm = true;
        cuda_detail::CudaHwTopo tw8{};
        tw8.sm_major = 12; tw8.sm_minor = 0; tw8.sm_count = 26;
        tw8.total_vram_bytes = 8 * kGiB; tw8.host_ram_bytes = 32 * kGiB;
        tw8.is_windows = true; tw8.is_wddm = true;
        cuda_detail::CudaHwTopo tw8_16{};
        tw8_16 = tw8;
        tw8_16.host_ram_bytes = 16 * kGiB;
        cuda_detail::CudaHwTopo tgb10{};
        tgb10.sm_major = 12; tgb10.sm_minor = 1; tgb10.sm_count = 48;
        tgb10.total_vram_bytes = 128 * kGiB; tgb10.host_ram_bytes = 128 * kGiB;
        cuda_detail::CudaTierContext ctx_part{};
        ctx_part.all_cached = false;

        const cuda_detail::CudaTierDefaults others[] = {
            cuda_detail::cuda_tier_defaults(t89, ctx_res, true),
            cuda_detail::cuda_tier_defaults(tw8, ctx_part, true),
            cuda_detail::cuda_tier_defaults(tgb10, ctx_res, true),
        };
        for (const auto& d : others) {
            cuda_detail::set_active_cuda_tier_defaults(d);
            set_env(kL2Env, nullptr);
            moe_nvfp4_l2_stream_reset_env_cache_for_test();
            if (moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 6) {
                std::fprintf(stderr, "FAIL: L2-stream leaked ON onto non-96g tier\n");
                ok = false;
            }
            set_env(kL2Env, "1");
            moe_nvfp4_l2_stream_reset_env_cache_for_test();
            if (!moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 9) {
                std::fprintf(stderr, "FAIL: explicit L2_STREAM=1 did not enable on non-96g tier\n");
                ok = false;
            }
        }
        // Graduated Blackwell Qwen4 defaults: moe_nvfp4_sm120_enabled() activates ONLY on
        // sm120-96g-linux and sm121-gb10-128g-uma Qwen4 (!is_muse_glimmer && !dump) when env unset,
        // stays OFF on Muse/dump/partial/split/sm89/sm120-8g, and rolls back on AUTOTUNE=0.
        if (!env || !*env) {
            cuda_detail::set_active_cuda_tier_defaults(cuda_detail::cuda_tier_defaults(tgb10, ctx_res, true));
            if (!moe_nvfp4_sm120_enabled()) {
                std::fprintf(stderr, "FAIL: moe_nvfp4_sm120_enabled() must be ON on sm121-gb10 non-Muse\n");
                ok = false;
            }
            cuda_detail::set_cuda_autotune_override_for_test(0);
            if (moe_nvfp4_sm120_enabled()) {
                std::fprintf(stderr, "FAIL: STRATA_CUDA_AUTOTUNE=0 did not roll back sm121-gb10 moe_nvfp4\n");
                ok = false;
            }
            cuda_detail::set_cuda_autotune_override_for_test(1);
            cuda_detail::CudaTierContext ctx_muse = ctx_res;
            ctx_muse.is_muse_glimmer = true;
            cuda_detail::CudaTierContext ctx_dump = ctx_res;
            ctx_dump.dump = true;
            cuda_detail::CudaTierContext ctx_split = ctx_res;
            ctx_split.split = true;
            const cuda_detail::CudaTierDefaults nv4_off[] = {
                cuda_detail::cuda_tier_defaults(t96, ctx_muse, true),
                cuda_detail::cuda_tier_defaults(t96, ctx_dump, true),
                cuda_detail::cuda_tier_defaults(t96, ctx_part, true),
                cuda_detail::cuda_tier_defaults(t96, ctx_split, true),
                cuda_detail::cuda_tier_defaults(t96, ctx_res, false),
                cuda_detail::cuda_tier_defaults_early(t96, false, false, true, false, false, true),
                cuda_detail::cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, true),
                cuda_detail::cuda_tier_defaults_early(t96, false, true, true),
                cuda_detail::cuda_tier_defaults_early(t96, false, false, false),
                cuda_detail::cuda_tier_defaults(tgb10, ctx_muse, true),
                cuda_detail::cuda_tier_defaults(tgb10, ctx_dump, true),
                cuda_detail::cuda_tier_defaults(tgb10, ctx_part, true),
                cuda_detail::cuda_tier_defaults(t89, ctx_res, true),
                cuda_detail::cuda_tier_defaults(t89, ctx_part, true),
                cuda_detail::cuda_tier_defaults(t89_16w, ctx_part, true),
                cuda_detail::cuda_tier_defaults(tw8, ctx_part, true),
                cuda_detail::cuda_tier_defaults(tw8_16, ctx_part, true, /*low_ram_opt_in=*/true),
            };
            for (const auto& d_off : nv4_off) {
                cuda_detail::set_active_cuda_tier_defaults(d_off);
                if (moe_nvfp4_sm120_enabled()) {
                    std::fprintf(stderr, "FAIL: moe_nvfp4_sm120_enabled() leaked ON onto non-target tier\n");
                    ok = false;
                }
            }
        }
    }

    // Override(1)/(0)/(-1) deterministic checks.
    moe_nvfp4_l2_stream_override(1);
    if (!moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 9) ok = false;
    moe_nvfp4_l2_stream_override(0);
    if (moe_nvfp4_l2_stream_enabled() || moe_nvfp4_sm120_tc_min_tokens() != 6) ok = false;
    moe_nvfp4_l2_stream_override(-1);

    // Restore clean baseline state for subsequent GPU tests.
    cuda_detail::reset_active_cuda_tier_defaults();
    if (had_l2) set_env(kL2Env, prev_l2_val.c_str());
    else set_env(kL2Env, nullptr);
    moe_nvfp4_l2_stream_reset_env_cache_for_test();
    cuda_detail::set_cuda_autotune_override_for_test(-1);

    std::printf("  [ENV ] default_off_and_override | %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    bool all_ok = test_default_off_and_override();
    if (!all_ok) return 1;

    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::puts("poly_moe_nvfp4_sm120_test: no CUDA device, skipped");
        return 77;
    }

    // Exercise unprobed capture-safe built() / supported() BEFORE first outside-capture probe!
    {
        cudaStream_t st_probe = nullptr;
        CK(cudaStreamCreateWithFlags(&st_probe, cudaStreamNonBlocking));
        cudaGraph_t g_probe = nullptr;
        CK(cudaStreamBeginCapture(st_probe, cudaStreamCaptureModeGlobal));
        const bool b_cap = moe_nvfp4_sm120_built(st_probe);
        const bool s_cap = moe_nvfp4_sm120_supported(40, 40, 2048, 512, 16, 8, st_probe);
        const cudaError_t e_probe = cudaPeekAtLastError();
        const cudaError_t e_end = cudaStreamEndCapture(st_probe, &g_probe);
        if (g_probe) cudaGraphDestroy(g_probe);
        CK(cudaStreamDestroy(st_probe));
        const bool unprobed_ok = (!b_cap && !s_cap && e_probe == cudaSuccess && e_end == cudaSuccess);
        std::printf("  [SAFE] unprobed_capture_safe    | %s\n", unprobed_ok ? "PASS" : "FAIL");
        all_ok &= unprobed_ok;
    }

    if (!moe_nvfp4_sm120_built()) {
        std::puts("poly_moe_nvfp4_sm120_test: no Blackwell sm_120a NVFP4 support, skipped");
        return 77;
    }

#ifndef STRATA_X2_HAS_FP4
    std::puts("poly_moe_nvfp4_sm120_test: built without CUDA 12.8+ FP4 support, skipped");
    return 77;
#else
    // Supported-predicate checks
    {
        bool sup_ok = true;
        sup_ok &= moe_nvfp4_sm120_supported(40, 40, 2048, 512, 1, 8);
        sup_ok &= moe_nvfp4_sm120_supported(40, 40, 2048, 512, 256, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(12, 40, 2048, 512, 1, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(40, 14, 2048, 512, 1, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(40, 40, 2048, 512, 257, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(40, 40, 64, 512, 1, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(40, 40, 192, 512, 1, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(40, 40, 2048, 64, 1, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(40, 40, 2048, 192, 1, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(40, 40, 2048, 512, 0, 8);
        sup_ok &= !moe_nvfp4_sm120_supported(40, 40, 2048, 512, 1, 0);
        std::printf("  [API ] supported_predicates     | %s\n", sup_ok ? "PASS" : "FAIL");
        all_ok &= sup_ok;
    }

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    moe_nvfp4_sm120_set_override(1);
    moe_nvfp4_l2_stream_override(0);  // Sections 1..6 validate baseline TC-from-6 path; Section 7 validates L2-stream.

    // 1. Primary 2048x512 shape: R = 1, 2, 4, 5, 6, 8, 16, 32, 64, 128, 256 + scales / null scales / inf clamp / skew / graphs
    {
        TestFixture f;
        f.init(/*exp=*/256, /*phys=*/64, /*embd=*/2048, /*ff=*/512, /*max_r=*/256, /*used=*/8, 0xC0FFEE120AULL);
        moe_nvfp4_sm120_prepare(256, 2048, 2048, 512, st);

        const int rs[] = {1, 2, 4, 5, 6, 8, 16, 32, 64, 128, 256};
        for (int R : rs) {
            const bool do_graph = (R == 1 || R == 4 || R == 16 || R == 64 || R == 128);
            const int samples = (R <= 16) ? (R * 8) : 128;
            auto ids = gen_zipf_routing(256, 8, R, 1.38, 7000u + static_cast<uint32_t>(R));
            const std::string lbl = "zipf_scaled_c7_R" + std::to_string(R);
            all_ok &= f.verify_case(lbl.c_str(), R, ids, /*use_scales=*/true, /*clamp=*/7.0f, do_graph, samples, st);
        }

        // nullptr scales + +inf clamp on both GEMV (R=1, R=4) and TC (R=8, R=64)
        for (int R : {1, 4, 8, 64}) {
            auto ids = gen_zipf_routing(256, 8, R, 1.38, 9100u + static_cast<uint32_t>(R));
            const std::string lbl = "null_scales_inf_R" + std::to_string(R);
            all_ok &= f.verify_case(lbl.c_str(), R, ids, /*use_scales=*/false,
                                    std::numeric_limits<float>::infinity(), false, 64, st);
        }

        // Skewed boundary counts (cnt = 1, 15, 16, 17, 31, 32, 33) at R=32 (BN=16) and R=64 (BN=32)
        for (int R : {32, 64}) {
            auto ids = gen_boundary_skew_routing(256, 8, R);
            const std::string lbl = "boundary_skew_R" + std::to_string(R);
            all_ok &= f.verify_case(lbl.c_str(), R, ids, true, 7.0f, true, 128, st);
        }

        // Invalid expert IDs (-1, >= n_expert) and table[e] == nullptr zero-output safety
        {
            std::vector<bool> null_mask(256, false);
            null_mask[3] = true;
            null_mask[17] = true;
            std::vector<const void*> tbl_mod = f.h_table;
            tbl_mod[3] = nullptr;
            tbl_mod[17] = nullptr;
            CK(cudaMemcpy(f.d_table, tbl_mod.data(), tbl_mod.size() * sizeof(void*), cudaMemcpyHostToDevice));

            for (int R : {1, 4, 8, 40}) {
                auto ids = gen_zipf_routing(256, 8, R, 1.38, 9500u + static_cast<uint32_t>(R));
                ids[0] = -1;
                ids[1] = 256;
                ids[2] = 3;
                ids[3] = 17;
                if (ids.size() > 10) {
                    ids[ids.size() - 1] = -99;
                    ids[ids.size() - 2] = 9999;
                    ids[ids.size() - 3] = 17;
                }
                const std::string lbl = "invalid_and_null_R" + std::to_string(R);
                all_ok &= f.verify_case(lbl.c_str(), R, ids, true, 7.0f, false, 64, st, &null_mask);
            }
            CK(cudaMemcpy(f.d_table, f.h_table.data(), f.h_table.size() * sizeof(void*), cudaMemcpyHostToDevice));
        }

        // Stream capture fail-closed safety when scratch is unprepared or undersized
        {
            bool cap_safe_ok = true;
            moe_nvfp4_sm120_release();

            auto ids16 = gen_zipf_routing(256, 8, 16, 1.38, 9901u);
            CK(cudaMemcpyAsync(f.d_ids, ids16.data(), ids16.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));

            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            // prepare() during capture must be a safe no-op
            moe_nvfp4_sm120_prepare(16, 128, 2048, 512, st);
            const bool r4_unprep = moe_nvfp4_sm120_run(f.make_args(4, true, 7.0f), st);
            const bool r16_unprep = moe_nvfp4_sm120_run(f.make_args(16, true, 7.0f), st);
            const cudaError_t e_cap = cudaPeekAtLastError();
            CK(cudaStreamEndCapture(st, &graph));
            cudaGraphDestroy(graph);
            if (r4_unprep || r16_unprep || e_cap != cudaSuccess) cap_safe_ok = false;

            // Prepare for small capacity (R=16, rr=128), then verify R=16 captures cleanly while R=32 fails closed
            moe_nvfp4_sm120_prepare(16, 128, 2048, 512, st);
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            const bool r16_prep = moe_nvfp4_sm120_run(f.make_args(16, true, 7.0f), st);
            const bool r32_over = moe_nvfp4_sm120_run(f.make_args(32, true, 7.0f), st);
            const cudaError_t e_cap2 = cudaPeekAtLastError();
            CK(cudaStreamEndCapture(st, &graph));
            cudaGraphDestroy(graph);
            if (!r16_prep || r32_over || e_cap2 != cudaSuccess) cap_safe_ok = false;

            std::printf("  [SAFE] capture_fail_closed      | %s\n", cap_safe_ok ? "PASS" : "FAIL");
            all_ok &= cap_safe_ok;
        }

        // Monotonic scratch growth + replay of previously captured R=16 graph after retiring old xq/hq at R=64
        {
            moe_nvfp4_sm120_release(st);
            moe_nvfp4_sm120_prepare(16, 128, 2048, 512, st);

            auto ids16 = gen_zipf_routing(256, 8, 16, 1.38, 9921u);
            auto ids64 = gen_zipf_routing(256, 8, 64, 1.38, 9922u);
            const size_t out16_elems = static_cast<size_t>(16 * 8) * 2048u;

            CK(cudaMemcpyAsync(f.d_ids, ids16.data(), ids16.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(f.d_out, 0xCC, out16_elems * sizeof(float), st));
            const MoeNvfp4Sm120Args a16 = f.make_args(16, true, 7.0f);
            bool grow_ok = moe_nvfp4_sm120_run(a16, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> ref16(out16_elems);
            CK(cudaMemcpy(ref16.data(), f.d_out, out16_elems * sizeof(float), cudaMemcpyDeviceToHost));

            cudaGraph_t g16 = nullptr;
            cudaGraphExec_t e16 = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            grow_ok &= moe_nvfp4_sm120_run(a16, st);
            CK(cudaStreamEndCapture(st, &g16));
            CK(cudaGraphInstantiate(&e16, g16, nullptr, nullptr, 0));

            // Grow scratch to R=64 (retiring old xq/hq buffers referenced by g16)
            grow_ok &= f.verify_case("monotonic_grow_R64", 64, ids64, true, 7.0f, false, 64, st);

            // Replay previously captured R=16 graph 3x and verify 0-ULP bit-exact match!
            CK(cudaMemcpyAsync(f.d_ids, ids16.data(), ids16.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            std::vector<float> got16(out16_elems);
            for (int rep = 0; rep < 3; ++rep) {
                CK(cudaMemsetAsync(f.d_out, 0xBB, out16_elems * sizeof(float), st));
                CK(cudaGraphLaunch(e16, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(got16.data(), f.d_out, out16_elems * sizeof(float), cudaMemcpyDeviceToHost));
                if (std::memcmp(ref16.data(), got16.data(), out16_elems * sizeof(float)) != 0) grow_ok = false;
            }
            cudaGraphExecDestroy(e16);
            cudaGraphDestroy(g16);
            std::printf("  [SAFE] grow_replay_no_dangling  | %s\n", grow_ok ? "PASS" : "FAIL");
            all_ok &= grow_ok;
        }

        // Concurrent 2-stream execution (s1 at R=16, s2 at R=64) + targeted release(s1) leaving s2 intact
        {
            cudaStream_t s1 = nullptr, s2 = nullptr;
            CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));

            constexpr int kR1 = 16, kR2 = 64;
            constexpr int kRR1 = kR1 * 8, kRR2 = kR2 * 8;
            auto ids1 = gen_zipf_routing(256, 8, kR1, 1.38, 9931u);
            auto ids2 = gen_zipf_routing(256, 8, kR2, 1.38, 9932u);

            int32_t *d_ids1 = nullptr, *d_ids2 = nullptr;
            float *d_g1 = nullptr, *d_g2 = nullptr, *d_h1 = nullptr, *d_h2 = nullptr;
            float *d_out1 = nullptr, *d_out2 = nullptr;
            CK(cudaMalloc(&d_ids1, ids1.size() * sizeof(int32_t)));
            CK(cudaMalloc(&d_ids2, ids2.size() * sizeof(int32_t)));
            CK(cudaMalloc(&d_g1, static_cast<size_t>(kRR1) * 2u * 512u * sizeof(float)));
            CK(cudaMalloc(&d_g2, static_cast<size_t>(kRR2) * 2u * 512u * sizeof(float)));
            CK(cudaMalloc(&d_h1, static_cast<size_t>(kRR1) * 512u * sizeof(float)));
            CK(cudaMalloc(&d_h2, static_cast<size_t>(kRR2) * 512u * sizeof(float)));
            CK(cudaMalloc(&d_out1, static_cast<size_t>(kRR1) * 2048u * sizeof(float)));
            CK(cudaMalloc(&d_out2, static_cast<size_t>(kRR2) * 2048u * sizeof(float)));
            CK(cudaMemcpy(d_ids1, ids1.data(), ids1.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ids2, ids2.data(), ids2.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            moe_nvfp4_sm120_prepare(kR1, kRR1, 2048, 512, s1);
            moe_nvfp4_sm120_prepare(kR2, kRR2, 2048, 512, s2);

            MoeNvfp4Sm120Args a1 = f.make_args(kR1, true, 7.0f);
            a1.ids = d_ids1; a1.g_buf = d_g1; a1.h_buf = d_h1; a1.out = d_out1;
            MoeNvfp4Sm120Args a2 = f.make_args(kR2, true, 7.0f);
            a2.ids = d_ids2; a2.g_buf = d_g2; a2.h_buf = d_h2; a2.out = d_out2;

            bool st2_ok = true;
            for (int iter = 0; iter < 3; ++iter) {
                CK(cudaMemsetAsync(d_out1, 0xCC, static_cast<size_t>(kRR1) * 2048u * sizeof(float), s1));
                CK(cudaMemsetAsync(d_out2, 0xCC, static_cast<size_t>(kRR2) * 2048u * sizeof(float), s2));
                st2_ok &= moe_nvfp4_sm120_run(a1, s1);
                st2_ok &= moe_nvfp4_sm120_run(a2, s2);
            }
            CK(cudaStreamSynchronize(s1));
            CK(cudaStreamSynchronize(s2));

            std::vector<float> out1(static_cast<size_t>(kRR1) * 2048u);
            std::vector<float> out2(static_cast<size_t>(kRR2) * 2048u);
            CK(cudaMemcpy(out1.data(), d_out1, out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out2.data(), d_out2, out2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            st2_ok &= f.verify_output_buf("concurrent_s1_R16", kR1, ids1, out1, true, 7.0f, 64);
            st2_ok &= f.verify_output_buf("concurrent_s2_R64", kR2, ids2, out2, true, 7.0f, 64);

            // Capture graph on s2, release ONLY s1, then verify s2 still replays bit-exact and s1 is released
            cudaGraph_t g2 = nullptr;
            cudaGraphExec_t e2 = nullptr;
            CK(cudaStreamBeginCapture(s2, cudaStreamCaptureModeGlobal));
            st2_ok &= moe_nvfp4_sm120_run(a2, s2);
            CK(cudaStreamEndCapture(s2, &g2));
            CK(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0));

            moe_nvfp4_sm120_release(s1);

            CK(cudaMemsetAsync(d_out2, 0xDD, out2.size() * sizeof(float), s2));
            CK(cudaGraphLaunch(e2, s2));
            CK(cudaStreamSynchronize(s2));
            std::vector<float> out2_after(out2.size());
            CK(cudaMemcpy(out2_after.data(), d_out2, out2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(out2.data(), out2_after.data(), out2.size() * sizeof(float)) != 0) st2_ok = false;

            // Verify s1 scratch was actually released (capture fails closed on s1)
            cudaGraph_t g1_check = nullptr;
            CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal));
            const bool s1_should_fail = moe_nvfp4_sm120_run(a1, s1);
            const cudaError_t e_s1 = cudaPeekAtLastError();
            CK(cudaStreamEndCapture(s1, &g1_check));
            cudaGraphDestroy(g1_check);
            if (s1_should_fail || e_s1 != cudaSuccess) st2_ok = false;

            cudaGraphExecDestroy(e2);
            cudaGraphDestroy(g2);
            moe_nvfp4_sm120_release(s2);
            cudaFree(d_ids1); cudaFree(d_ids2);
            cudaFree(d_g1); cudaFree(d_g2);
            cudaFree(d_h1); cudaFree(d_h2);
            cudaFree(d_out1); cudaFree(d_out2);
            CK(cudaStreamDestroy(s1));
            CK(cudaStreamDestroy(s2));
            std::printf("  [SAFE] concurrent_2stream_rel   | %s\n", st2_ok ? "PASS" : "FAIL");
            all_ok &= st2_ok;
        }

        // 8-byte-aligned (non-16B-aligned) up_off/down_off on 2048x512 (KK=128 fallback) + misaligned rejections
        {
            moe_nvfp4_sm120_prepare(64, 512, 2048, 512, st);
            const size_t gate_bytes = static_cast<size_t>(f.n_ff) * f.gu_row;
            const size_t down_bytes = static_cast<size_t>(f.n_embd) * f.d_row;
            const size_t up_off_8b = gate_bytes + 8u;           // 8 mod 16
            const size_t down_off_8b = up_off_8b + gate_bytes;  // 8 mod 16
            const size_t blob_8b = ((down_off_8b + down_bytes) + 15u) & ~size_t(15u);

            std::vector<uint8_t> h_blobs_8b(static_cast<size_t>(f.phys_exp) * blob_8b, 0u);
            for (int pe = 0; pe < f.phys_exp; ++pe) {
                const uint8_t* src = f.h_blobs.data() + static_cast<size_t>(pe) * f.exp_bytes;
                uint8_t* dst = h_blobs_8b.data() + static_cast<size_t>(pe) * blob_8b;
                std::memcpy(dst, src, gate_bytes);
                std::memcpy(dst + up_off_8b, src + f.up_off, gate_bytes);
                std::memcpy(dst + down_off_8b, src + f.down_off, down_bytes);
            }
            uint8_t* d_blobs_8b = nullptr;
            const void** d_tbl_8b = nullptr;
            CK(cudaMalloc(&d_blobs_8b, h_blobs_8b.size()));
            CK(cudaMemcpy(d_blobs_8b, h_blobs_8b.data(), h_blobs_8b.size(), cudaMemcpyHostToDevice));
            std::vector<const void*> h_tbl_8b(static_cast<size_t>(f.n_expert));
            for (int e = 0; e < f.n_expert; ++e) {
                h_tbl_8b[static_cast<size_t>(e)] = d_blobs_8b + static_cast<size_t>(e % f.phys_exp) * blob_8b;
            }
            CK(cudaMalloc(&d_tbl_8b, h_tbl_8b.size() * sizeof(void*)));
            CK(cudaMemcpy(d_tbl_8b, h_tbl_8b.data(), h_tbl_8b.size() * sizeof(void*), cudaMemcpyHostToDevice));

            bool off8_ok = true;
            for (int R : {1, 4, 8, 40}) {
                const int rr = R * f.n_used;
                auto ids = gen_zipf_routing(256, 8, R, 1.38, 9940u + static_cast<uint32_t>(R));
                CK(cudaMemcpyAsync(f.d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                CK(cudaMemsetAsync(f.d_out, 0xCC, static_cast<size_t>(rr) * 2048u * sizeof(float), st));
                MoeNvfp4Sm120Args a8 = f.make_args(R, true, 7.0f);
                a8.table = d_tbl_8b;
                a8.up_off = up_off_8b;
                a8.down_off = down_off_8b;
                if (!moe_nvfp4_sm120_run(a8, st)) {
                    off8_ok = false;
                } else {
                    CK(cudaStreamSynchronize(st));
                    std::vector<float> got(static_cast<size_t>(rr) * 2048u);
                    CK(cudaMemcpy(got.data(), f.d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    const std::string lbl = "off8b_kk128_2048x512_R" + std::to_string(R);
                    off8_ok &= f.verify_output_buf(lbl.c_str(), R, ids, got, true, 7.0f, 64);
                }
            }
            cudaFree(d_tbl_8b);
            cudaFree(d_blobs_8b);

            // Misaligned pointer / offset rejection checks (must return false cleanly, no CUDA error)
            bool misalign_ok = true;
            {
                MoeNvfp4Sm120Args bad = f.make_args(8, true, 7.0f);
                bad.up_off += 4u;
                misalign_ok &= !moe_nvfp4_sm120_run(bad, st);
            }
            {
                MoeNvfp4Sm120Args bad = f.make_args(8, true, 7.0f);
                bad.down_off += 4u;
                misalign_ok &= !moe_nvfp4_sm120_run(bad, st);
            }
            {
                MoeNvfp4Sm120Args bad = f.make_args(8, true, 7.0f);
                bad.x = f.d_x + 1;
                misalign_ok &= !moe_nvfp4_sm120_run(bad, st);
            }
            {
                MoeNvfp4Sm120Args bad = f.make_args(8, true, 7.0f);
                bad.out = f.d_out + 1;
                misalign_ok &= !moe_nvfp4_sm120_run(bad, st);
            }
            {
                MoeNvfp4Sm120Args bad = f.make_args(8, true, 7.0f);
                bad.g_buf = f.d_g_buf + 1;
                misalign_ok &= !moe_nvfp4_sm120_run(bad, st);
            }
            {
                MoeNvfp4Sm120Args bad = f.make_args(1, true, 7.0f);
                bad.h_buf = f.d_h_buf + 1;
                misalign_ok &= !moe_nvfp4_sm120_run(bad, st);
            }
            {
                MoeNvfp4Sm120Args bad = f.make_args(4, true, 7.0f);
                bad.h_buf = f.d_h_buf + 1;
                misalign_ok &= !moe_nvfp4_sm120_run(bad, st);
            }
            misalign_ok &= (cudaPeekAtLastError() == cudaSuccess);
            std::printf("  [SAFE] off8b_and_misaligned     | %s\n", (off8_ok && misalign_ok) ? "PASS" : "FAIL");
            all_ok &= (off8_ok && misalign_ok);
        }

        f.destroy();
    }

    // 2. KK = 128 fallback shape (n_embd = 384, n_ff = 384)
    {
        TestFixture f;
        f.init(/*exp=*/32, /*phys=*/16, /*embd=*/384, /*ff=*/384, /*max_r=*/64, /*used=*/4, 0x128128ULL);
        moe_nvfp4_sm120_prepare(64, 256, 384, 384, st);
        for (int R : {1, 4, 8, 64}) {
            auto ids = gen_zipf_routing(32, 4, R, 1.2, 5100u + static_cast<uint32_t>(R));
            const std::string lbl = "kk128_384x384_R" + std::to_string(R);
            all_ok &= f.verify_case(lbl.c_str(), R, ids, true, 7.0f, R == 8, 64, st);
        }
        f.destroy();
    }

    // 3. n_ff = 1024 (MAX_SUB = 2)
    {
        TestFixture f;
        f.init(/*exp=*/32, /*phys=*/8, /*embd=*/512, /*ff=*/1024, /*max_r=*/40, /*used=*/4, 0x1024ULL);
        moe_nvfp4_sm120_prepare(40, 160, 512, 1024, st);
        for (int R : {1, 4, 8, 40}) {
            auto ids = gen_zipf_routing(32, 4, R, 1.2, 5200u + static_cast<uint32_t>(R));
            const std::string lbl = "nff1024_maxsub2_R" + std::to_string(R);
            all_ok &= f.verify_case(lbl.c_str(), R, ids, true, 7.0f, R == 8, 48, st);
        }
        f.destroy();
    }

    // 4. n_ff = 1536 (nvfp4_x2_swiglu_quantize fallback) + invalid expert safety with scales
    {
        TestFixture f;
        f.init(/*exp=*/32, /*phys=*/8, /*embd=*/512, /*ff=*/1536, /*max_r=*/40, /*used=*/4, 0x1536ULL);
        moe_nvfp4_sm120_prepare(40, 160, 512, 1536, st);
        for (int R : {1, 4, 8, 40}) {
            auto ids = gen_zipf_routing(32, 4, R, 1.2, 5300u + static_cast<uint32_t>(R));
            if (R == 8) {
                ids[0] = -1;
                ids[1] = 32;
            }
            const std::string lbl = "nff1536_fallback_R" + std::to_string(R);
            all_ok &= f.verify_case(lbl.c_str(), R, ids, true, 7.0f, R == 40, 48, st);
        }
        f.destroy();
    }

    // 5. n_expert = 600 (> 512 fallback grouper path)
    {
        TestFixture f;
        f.init(/*exp=*/600, /*phys=*/16, /*embd=*/256, /*ff=*/256, /*max_r=*/40, /*used=*/4, 0x600ULL);
        moe_nvfp4_sm120_prepare(40, 160, 256, 256, st);
        for (int R : {4, 8, 40}) {
            auto ids = gen_zipf_routing(600, 4, R, 0.5, 5400u + static_cast<uint32_t>(R));
            // Guarantee experts >= 512 appear so the fallback grouper path is exercised.
            ids[0] = 512;
            ids[1] = 599;
            ids[2] = 555;
            if (ids.size() > 6) {
                ids[3] = 599;
                ids[4] = 512;
            }
            const std::string lbl = "nexp600_fallback_grp_R" + std::to_string(R);
            all_ok &= f.verify_case(lbl.c_str(), R, ids, true, 7.0f, R == 8, 64, st);
        }
        f.destroy();
    }

    // 6. W2-1 Fused route<8> + wide grouper + 1-pass x2_quant: 0-ULP parity vs route_rows + moe_nvfp4_sm120_run
    {
        TestFixture f;
        f.init(/*exp=*/128, /*phys=*/16, /*embd=*/2048, /*ff=*/512, /*max_r=*/32, /*used=*/8, 0xF05EDULL);
        moe_nvfp4_sm120_prepare(32, 256, 2048, 512, st);

        float* d_logits = nullptr;
        float* d_bias = nullptr;
        int32_t *d_ids_ref = nullptr, *d_ids_fus = nullptr;
        float *d_wts_ref = nullptr, *d_wts_fus = nullptr;
        float *d_out_ref = nullptr, *d_out_fus = nullptr;
        CK(cudaMalloc(&d_logits, 32u * 128u * sizeof(float)));
        CK(cudaMalloc(&d_bias, 128u * sizeof(float)));
        CK(cudaMalloc(&d_ids_ref, 32u * 8u * sizeof(int32_t)));
        CK(cudaMalloc(&d_ids_fus, 32u * 8u * sizeof(int32_t)));
        CK(cudaMalloc(&d_wts_ref, 32u * 8u * sizeof(float)));
        CK(cudaMalloc(&d_wts_fus, 32u * 8u * sizeof(float)));
        CK(cudaMalloc(&d_out_ref, 32u * 8u * 2048u * sizeof(float)));
        CK(cudaMalloc(&d_out_fus, 32u * 8u * 2048u * sizeof(float)));

        std::mt19937 rng(20261228u);
        std::normal_distribution<float> nd(0.0f, 2.5f);
        std::vector<float> h_bias(128u);
        for (float& b : h_bias) b = nd(rng) * 0.25f;
        CK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));

        struct RouteCfg {
            const char* name;
            int gate;
            bool use_bias;
            bool norm;
            float w_scale;
            int bias_from_rank;
            bool inject_nan;
        };
        const RouteCfg cfgs[] = {
            {"softmax",       0, false, true,  0.0f, 0, false},
            {"sigmoid_bias",  1, true,  true,  1.25f, 0, false},
            {"logit_add_rk2", 4, true,  true,  0.0f, 2, false},
            {"hostile_nan",   0, false, true,  0.0f, 0, true},
        };

        bool fused_ok = true;
        for (const RouteCfg& rc : cfgs) {
            for (int R : {6, 8, 16, 32}) {
                std::vector<float> h_lg((size_t) R * 128u);
                for (float& v : h_lg) v = nd(rng);
                if (rc.inject_nan) {
                    // Row 1: all NaN; Row 2: mix of -inf and NaN; Row 3: exact tie across 8 experts.
                    for (int e = 0; e < 128; ++e) h_lg[1 * 128 + e] = std::numeric_limits<float>::quiet_NaN();
                    for (int e = 0; e < 128; ++e)
                        h_lg[2 * 128 + e] = (e & 1) ? -std::numeric_limits<float>::infinity()
                                                    : std::numeric_limits<float>::quiet_NaN();
                    for (int e = 0; e < 16; ++e) h_lg[3 * 128 + e] = 4.5f;
                }
                CK(cudaMemcpyAsync(d_logits, h_lg.data(), h_lg.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                const int rr = R * 8;
                CK(cudaMemsetAsync(d_out_ref, 0, (size_t) rr * 2048u * sizeof(float), st));
                CK(cudaMemsetAsync(d_out_fus, 0, (size_t) rr * 2048u * sizeof(float), st));

                // Reference: separate route_rows + moe_nvfp4_sm120_run
                route_rows(d_logits, 128, 8, R, rc.gate, 1.0f, rc.use_bias ? d_bias : nullptr, nullptr, rc.norm,
                           rc.w_scale, d_ids_ref, d_wts_ref, st, 0, 0.0f, 2, false, nullptr, rc.bias_from_rank);
                MoeNvfp4Sm120Args ref_a = f.make_args(R, true, 7.0f);
                ref_a.ids = d_ids_ref;
                ref_a.out = d_out_ref;
                fused_ok &= moe_nvfp4_sm120_run(ref_a, st);

                // Fused: single launch route<8> + group + x2_quant inside moe_nvfp4_sm120_run
                MoeNvfp4Sm120Args fus_a = f.make_args(R, true, 7.0f);
                fus_a.ids = d_ids_fus;
                fus_a.out = d_out_fus;
                fus_a.router_logits = d_logits;
                fus_a.route_ids = d_ids_fus;
                fus_a.wts = d_wts_fus;
                fus_a.route_gate = rc.gate;
                fus_a.route_in_scale = 1.0f;
                fus_a.route_bias = rc.use_bias ? d_bias : nullptr;
                fus_a.route_escale = nullptr;
                fus_a.route_norm = rc.norm;
                fus_a.route_w_scale = rc.w_scale;
                fus_a.route_bias_from_rank = rc.bias_from_rank;
                fused_ok &= moe_nvfp4_sm120_run(fus_a, st);

                std::vector<int32_t> ir(rr), ifu(rr);
                std::vector<uint32_t> wr(rr), wfu(rr);
                std::vector<uint32_t> orf((size_t) rr * 2048u), ofu((size_t) rr * 2048u);
                CK(cudaMemcpyAsync(ir.data(), d_ids_ref, (size_t) rr * 4u, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(ifu.data(), d_ids_fus, (size_t) rr * 4u, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(wr.data(), d_wts_ref, (size_t) rr * 4u, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(wfu.data(), d_wts_fus, (size_t) rr * 4u, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(orf.data(), d_out_ref, orf.size() * 4u, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(ofu.data(), d_out_fus, ofu.size() * 4u, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));

                const bool eq_ids = (ir == ifu);
                const bool eq_wts = (wr == wfu);
                const bool eq_out = (orf == ofu);
                bool eq_grp = true;
                if (R == 16 && rc.gate == 0 && !rc.inject_nan) {
                    CK(cudaMemsetAsync(d_out_fus, 0, (size_t) rr * 2048u * sizeof(float), st));
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                    fused_ok &= moe_nvfp4_sm120_run(fus_a, st);
                    CK(cudaStreamEndCapture(st, &g));
                    CK(cudaGraphInstantiate(&ge, g, 0));
                    CK(cudaGraphDestroy(g));
                    CK(cudaGraphLaunch(ge, st));
                    std::vector<uint32_t> og((size_t) rr * 2048u);
                    CK(cudaMemcpyAsync(og.data(), d_out_fus, og.size() * 4u, cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));
                    CK(cudaGraphExecDestroy(ge));
                    eq_grp = (og == orf);
                }
                if (!eq_ids || !eq_wts || !eq_out || !eq_grp) {
                    std::fprintf(stderr, "  [FAUX] FAIL %-14s R=%2d ids=%d wts=%d out=%d grp=%d\n",
                                 rc.name, R, (int) eq_ids, (int) eq_wts, (int) eq_out, (int) eq_grp);
                    fused_ok = false;
                }
            }
        }
        std::printf("  [FAUX] W2-1 fused_route_aux (0-ULP ids/wts/out + graph) | %s\n", fused_ok ? "PASS" : "FAIL");
        all_ok &= fused_ok;

        CK(cudaFree(d_logits));
        CK(cudaFree(d_bias));
        CK(cudaFree(d_ids_ref));
        CK(cudaFree(d_ids_fus));
        CK(cudaFree(d_wts_ref));
        CK(cudaFree(d_wts_fus));
        CK(cudaFree(d_out_ref));
        CK(cudaFree(d_out_fus));
        f.destroy();
    }

    // 7. L2-streaming mode (STRATA_POLY_CUDA_MOE_NVFP4_L2_STREAM=1):
    //    - GEMV<256,1> / GEMV<128,8> STREAM_W=true vs STREAM_W=false at n_tok=1,5,6,7,8:
    //      0-ULP bitwise exact + FP32 ref accuracy (max_rel < 1e-5) + 3x CUDA Graph capture/replay
    //    - TC<64,16> EVICT_W=true vs EVICT_W=false at n_tok=9,16,32:
    //      0-ULP bitwise exact + 3x CUDA Graph capture/replay + fused_aux guard at R=6..8 vs R=9,16
    {
        TestFixture f;
        f.init(/*exp=*/256, /*phys=*/64, /*embd=*/2048, /*ff=*/512, /*max_r=*/32, /*used=*/8, 0x1257AEA0ULL);
        moe_nvfp4_sm120_prepare(32, 256, 2048, 512, st);

        bool l2s_ok = true;

        // 7a) GEMV STREAM_W=true vs STREAM_W=false across R = 1, 5, 6, 7, 8
        for (int R : {1, 5, 6, 7, 8}) {
            const int rr = R * 8;
            const size_t elems = static_cast<size_t>(rr) * 2048u;
            auto ids = gen_zipf_routing(256, 8, R, 1.38, 12000u + static_cast<uint32_t>(R));
            // Force a hot expert hit across ALL R tokens so cn == R (including cn = 6, 7, 8) is exercised!
            for (int t = 0; t < R; ++t) ids[static_cast<size_t>(t) * 8u] = 0;

            // Verify STREAM_W=true via moe_nvfp4_sm120_run against FP32 ref (max_rel < 1e-5) + 3x CUDA Graph!
            moe_nvfp4_l2_stream_override(1);
            const std::string lbl = "l2s_gemv_stream_R" + std::to_string(R);
            l2s_ok &= f.verify_case(lbl.c_str(), R, ids, true, 7.0f, /*check_graph=*/true, rr, st);

            // Capture STREAM_W=true output
            std::vector<uint32_t> bits_stream(elems), bits_nostream(elems);
            CK(cudaMemcpy(bits_stream.data(), f.d_out, elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            // Compare 0-ULP bitwise exact against STREAM_W=false on the exact same inputs!
            CK(cudaMemsetAsync(f.d_out, 0xCC, elems * sizeof(float), st));
            CK(cudaMemsetAsync(f.d_h_buf, 0xCC, static_cast<size_t>(rr) * 512u * sizeof(float), st));
            const MoeNvfp4Sm120Args a = f.make_args(R, true, 7.0f);
            bool ref_ok = false;
            if (R <= 5) {
                moe_nvfp4_l2_stream_override(0);
                ref_ok = moe_nvfp4_sm120_run(a, st);
            } else {
                ref_ok = moe_nvfp4_sm120_run_gemv_nostream_for_test(a, st);
            }
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(bits_nostream.data(), f.d_out, elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            const bool exact = ref_ok && (bits_stream == bits_nostream);
            if (!exact) {
                std::fprintf(stderr, "  [L2S ] FAIL GEMV STREAM_W=true vs false mismatch at R=%d (ref_ok=%d)\n",
                             R, (int) ref_ok);
                l2s_ok = false;
            }
        }

        // Verify router_logits != nullptr fails closed cleanly at R = 6, 7, 8 when L2-stream raises tc_min to 9!
        {
            moe_nvfp4_l2_stream_override(1);
            float *d_rl = nullptr, *d_wts = nullptr;
            CK(cudaMalloc(&d_rl, 16u * 256u * sizeof(float)));
            CK(cudaMalloc(&d_wts, 16u * 8u * sizeof(float)));
            CK(cudaMemset(d_rl, 0, 16u * 256u * sizeof(float)));
            for (int R : {6, 7, 8}) {
                MoeNvfp4Sm120Args fa = f.make_args(R, true, 7.0f);
                fa.router_logits = d_rl;
                fa.route_ids = f.d_ids;
                fa.wts = d_wts;
                if (moe_nvfp4_sm120_run(fa, st) || cudaPeekAtLastError() != cudaSuccess) {
                    std::fprintf(stderr, "  [L2S ] FAIL router_logits should fail closed at R=%d when L2-stream ON\n", R);
                    l2s_ok = false;
                }
            }
            CK(cudaFree(d_rl));
            CK(cudaFree(d_wts));
        }

        // 7b) TC<64,16> EVICT_W=true vs EVICT_W=false at R = 9, 16, 32: 0-ULP bitwise exact + 3x CUDA Graph!
        for (int R : {9, 16, 32}) {
            const int rr = R * 8;
            const size_t elems = static_cast<size_t>(rr) * 2048u;
            auto ids = gen_zipf_routing(256, 8, R, 1.38, 12900u + static_cast<uint32_t>(R));

            // EVICT_W=true accuracy + 3x CUDA Graph capture/replay check
            moe_nvfp4_l2_stream_override(1);
            const std::string lbl = "l2s_tc_evict_R" + std::to_string(R);
            l2s_ok &= f.verify_case(lbl.c_str(), R, ids, true, 7.0f, /*check_graph=*/true, std::min(rr, 128), st);

            std::vector<uint32_t> bits_evict(elems), bits_plain(elems);
            CK(cudaMemcpy(bits_evict.data(), f.d_out, elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            // EVICT_W=false on exact same inputs -> MUST match 0-ULP bitwise exact!
            moe_nvfp4_l2_stream_override(0);
            CK(cudaMemsetAsync(f.d_out, 0xCC, elems * sizeof(float), st));
            CK(cudaMemsetAsync(f.d_g_buf, 0xCC, static_cast<size_t>(rr) * 2u * 512u * sizeof(float), st));
            const bool plain_ok = moe_nvfp4_sm120_run(f.make_args(R, true, 7.0f), st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(bits_plain.data(), f.d_out, elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            const bool exact = plain_ok && (bits_evict == bits_plain);
            if (!exact) {
                std::fprintf(stderr, "  [L2S ] FAIL TC<64,16> EVICT_W=true vs false mismatch at R=%d (plain_ok=%d)\n",
                             R, (int) plain_ok);
                l2s_ok = false;
            }
        }

        std::printf("  [L2S ] GEMV(R=1,5,6,7,8 __ldcs) + TC<64,16>(R=9,16,32 evict_first) 0-ULP + Graph | %s\n",
                    l2s_ok ? "PASS" : "FAIL");
        all_ok &= l2s_ok;
        f.destroy();
    }

    moe_nvfp4_sm120_release();
    moe_nvfp4_l2_stream_override(-1);
    moe_nvfp4_sm120_set_override(-1);
    CK(cudaStreamDestroy(st));

    std::printf("\npoly_moe_nvfp4_sm120_test: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
#endif
}
