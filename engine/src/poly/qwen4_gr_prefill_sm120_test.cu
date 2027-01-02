// src/poly/qwen4_gr_prefill_sm120_test.cu - L1 GPU parity & guard test suite for:
//   1. A3-norm: original (< 256 / AUTOTUNE=0) and vectorized coalesced (>= 256) gdn_out_norm[_q8p]
//      across HV in {32, 48}, sigmoid_gate in {true, false}, rows in {1, 17, 64, 256, 300, 512}, plus
//      genuinely unaligned z/gamma/out fallback & AUTOTUNE=0 rollback (runs on ALL sm_80+ GPUs).
//   2. A1v2: SM120 L2-tiled GR prefill (GrPrefillSm120Cache build/has/clear, tiled run across
//      n in {2048 (allow_single_tile), 4096, 4224, 8192, 8320, 16384}, BO_MODE in {0, 1, 2, 3},
//      MIXED_MODE in {0, 1, 2}, gsize in {1, 256}, CPU FP32 reference parity at n=4096, and
//      fail-closed guards incl. n in {1024, 2048 (!allow_single_tile), 3072, 3968, 4160} & ws_tma_i8 rollback).
//      Runs full parity on sm_120+; verifies fail-closed & skips cleanly on < sm_120 after A3-norm passes.

#include "cuda_hw_topo.hpp"
#include "prefill_i8_ws_tma_sm120.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_gr_prefill_sm120.hpp"
#include "qwen4_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* d_alloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
T* d_upload(const std::vector<T>& v) {
    T* p = d_alloc<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return p;
}

template <typename T>
std::vector<T> d_download(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return v;
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float scale, float outlier_prob = 0.0f) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        float x = nd(rng);
        if (outlier_prob > 0.0f && ud(rng) < outlier_prob) x *= 4.0f;
        v[i] = x;
    }
    return v;
}

inline uint16_t f32_to_bf16_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32_host(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct VecStats {
    double cos_sim = 1.0;
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    size_t nans = 0;
};

VecStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) fail("compare_f32 size mismatch");
    double dot = 0.0, na2 = 0.0, nb2 = 0.0, diff2 = 0.0;
    VecStats s{};
    for (size_t i = 0; i < got.size(); ++i) {
        const float a = got[i], b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++s.nans;
            continue;
        }
        const double d = static_cast<double>(a) - static_cast<double>(b);
        dot += static_cast<double>(a) * static_cast<double>(b);
        na2 += static_cast<double>(a) * static_cast<double>(a);
        nb2 += static_cast<double>(b) * static_cast<double>(b);
        diff2 += d * d;
        s.max_abs = std::max(s.max_abs, std::fabs(a - b));
        s.max_ref = std::max(s.max_ref, std::fabs(b));
    }
    const double den = std::sqrt(na2 * nb2);
    s.cos_sim = (den > 0.0) ? (dot / den) : 1.0;
    s.rel_l2 = (nb2 > 0.0) ? std::sqrt(diff2 / nb2) : 0.0;
    return s;
}

std::vector<float> dequant_q8_act_host(const std::vector<uint8_t>& buf, int rows, int cols,
                                       size_t& tail_nonzero_out) {
    const size_t code_bytes = (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
    const int64_t sc_ld = prefill_q8::act_scale_ld(rows);
    const int nb = cols / 32;
    const int8_t* codes = reinterpret_cast<const int8_t*>(buf.data());
    const float* scales = reinterpret_cast<const float*>(buf.data() + code_bytes);

    tail_nonzero_out = 0;
    for (int b = 0; b < nb; ++b) {
        for (int64_t rr = rows; rr < sc_ld; ++rr) {
            if (scales[static_cast<size_t>(b) * static_cast<size_t>(sc_ld) + static_cast<size_t>(rr)] != 0.0f) {
                ++tail_nonzero_out;
            }
        }
    }

    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float d = scales[static_cast<size_t>(b) * static_cast<size_t>(sc_ld) + static_cast<size_t>(r)];
            for (int j = 0; j < 32; ++j) {
                const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b * 32 + j);
                out[idx] = static_cast<float>(codes[idx]) * d;
            }
        }
    }
    return out;
}

void verify_q8_act_bit_exact(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref,
                             int rows, int cols, const char* tag) {
    const size_t code_bytes = (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
    const int64_t sc_ld = prefill_q8::act_scale_ld(rows);
    const int nb = cols / 32;
    const int8_t* gc = reinterpret_cast<const int8_t*>(got.data());
    const int8_t* rc = reinterpret_cast<const int8_t*>(ref.data());
    for (size_t i = 0; i < static_cast<size_t>(rows) * static_cast<size_t>(cols); ++i) {
        if (gc[i] != rc[i]) {
            std::fprintf(stderr, "FAIL [%s] code mismatch at %zu: got=%d ref=%d\n",
                         tag, i, (int) gc[i], (int) rc[i]);
            std::exit(1);
        }
    }
    const float* gs = reinterpret_cast<const float*>(got.data() + code_bytes);
    const float* rs = reinterpret_cast<const float*>(ref.data() + code_bytes);
    for (int b = 0; b < nb; ++b) {
        for (int64_t r = 0; r < sc_ld; ++r) {
            const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(sc_ld) + static_cast<size_t>(r);
            if (r >= rows && gs[idx] != 0.0f) {
                std::fprintf(stderr, "FAIL [%s] non-zero scale tail at blk=%d row=%lld: got=%g\n",
                             tag, b, (long long) r, gs[idx]);
                std::exit(1);
            }
            if (gs[idx] != rs[idx]) {
                std::fprintf(stderr, "FAIL [%s] scale mismatch at blk=%d row=%lld: got=%g ref=%g\n",
                             tag, b, (long long) r, gs[idx], rs[idx]);
                std::exit(1);
            }
        }
    }
}

// ============================================================================
// Part 1: CPU FP32 GDN Reference & A3-norm Parity Suite (runs on ALL sm_80+)
// ============================================================================

inline float host_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void cpu_gdn_prompt_ref(const std::vector<float>& qg, int qkv_stride, int z_off, int z_stride,
                        const std::vector<float>& ba, int ab_stride,
                        const std::vector<float>& conv_w, std::vector<float>& hist,
                        const std::vector<float>& dt, const std::vector<float>& ssm_a,
                        std::vector<float>& state, const std::vector<float>& o_norm,
                        std::vector<float>& out, int v_heads, int rows, float eps, bool sigmoid_gate) {
    constexpr int S = 128;
    constexpr int HK = 16;
    const int d_inner = v_heads * S;
    const int conv_dim = 2 * HK * S + d_inner;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S));

    out.assign(static_cast<size_t>(rows) * d_inner, 0.0f);
    std::vector<float> qkv_conv(static_cast<size_t>(rows) * conv_dim, 0.0f);

    // 1. Causal 4-tap conv1d + SiLU
    for (int c = 0; c < conv_dim; ++c) {
        float s0 = hist[c * 3 + 0], s1 = hist[c * 3 + 1], s2 = hist[c * 3 + 2];
        const float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
        for (int t = 0; t < rows; ++t) {
            const float x = qg[static_cast<size_t>(t) * qkv_stride + c];
            const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
            s0 = s1; s1 = s2; s2 = x;
            qkv_conv[static_cast<size_t>(t) * conv_dim + c] = acc * host_sigmoid(acc);
        }
        hist[c * 3 + 0] = s0;
        hist[c * 3 + 1] = s1;
        hist[c * 3 + 2] = s2;
    }

    // 2. Per-token GDN recurrence + gated output RMSNorm
    std::vector<float> qh(S), kh(S), yh(S);
    for (int t = 0; t < rows; ++t) {
        const float* row_qkv = qkv_conv.data() + static_cast<size_t>(t) * conv_dim;
        for (int h = 0; h < v_heads; ++h) {
            const int kh_idx = h % HK;
            const float* q_src = row_qkv + kh_idx * S;
            const float* k_src = row_qkv + (HK + kh_idx) * S;
            const float* v_src = row_qkv + (2 * HK + h) * S;

            float qss = 0.0f, kss = 0.0f;
            for (int d = 0; d < S; ++d) {
                qss += q_src[d] * q_src[d];
                kss += k_src[d] * k_src[d];
            }
            const float qinv = q_scale / std::sqrt(qss + eps);
            const float kinv = 1.0f / std::sqrt(kss + eps);
            for (int d = 0; d < S; ++d) {
                qh[d] = q_src[d] * qinv;
                kh[d] = k_src[d] * kinv;
            }

            const float raw_b = ba[static_cast<size_t>(t) * ab_stride + h];
            const float raw_a = ba[static_cast<size_t>(t) * ab_stride + v_heads + h];
            const float gv = raw_a + dt[h];
            const float sp = (gv > 20.0f) ? gv : std::log(1.0f + std::exp(gv));
            const float decay = std::exp(sp * ssm_a[h]);
            const float beta = host_sigmoid(raw_b);

            float* st_h = state.data() + static_cast<size_t>(h) * S * S;
            float yss = 0.0f;
            for (int v = 0; v < S; ++v) {
                float* st_row = st_h + v * S;
                float sk = 0.0f;
                for (int k = 0; k < S; ++k) sk += st_row[k] * (decay * kh[k]);
                const float delta = (v_src[v] - sk) * beta;
                float o = 0.0f;
                for (int k = 0; k < S; ++k) {
                    const float nv = decay * st_row[k] + kh[k] * delta;
                    st_row[k] = nv;
                    o += nv * qh[k];
                }
                yh[v] = o;
                yss += o * o;
            }
            const float oinv = 1.0f / std::sqrt(yss / static_cast<float>(S) + eps);
            const float* z_row = qg.data() + static_cast<size_t>(t) * z_stride + z_off + h * S;
            float* out_row = out.data() + static_cast<size_t>(t) * d_inner + h * S;
            for (int d = 0; d < S; ++d) {
                const float zv = z_row[d];
                const float gate = sigmoid_gate ? host_sigmoid(zv) : (zv * host_sigmoid(zv));
                out_row[d] = yh[d] * oinv * o_norm[d] * gate;
            }
        }
    }
}

void test_a3_gdn_out_norm(std::mt19937& rng, cudaStream_t st) {
    constexpr int S = 128;
    constexpr int HK = 16;
    constexpr float eps = 1e-6f;
    q4_gdn_prompt_override(1);
    cuda_detail::set_cuda_autotune_override_for_test(1);

    int cases = 0;
    for (int v_heads : {32, 48}) {
        const int d_inner = v_heads * S;
        const int conv_dim = 2 * HK * S + d_inner;
        const auto h_cw = make_randn(static_cast<size_t>(conv_dim) * 4u, rng, 0.25f);
        const auto h_dt = make_randn(static_cast<size_t>(v_heads), rng, 0.5f);
        auto h_a = make_randn(static_cast<size_t>(v_heads), rng, 0.2f);
        for (float& x : h_a) x = -std::fabs(x) - 0.1f;
        const auto h_on = make_randn(static_cast<size_t>(S), rng, 0.8f);

        float* d_cw = d_upload(h_cw);
        float* d_dt = d_upload(h_dt);
        float* d_a = d_upload(h_a);
        float* d_on = d_upload(h_on);

        for (bool sigmoid_gate : {true, false}) {
            // 1, 17, 64 exercise original kNormWarps=16 path; 256, 300, 512 exercise vectorized kNormWarpsVec=8 path.
            for (int rows : {1, 17, 64, 256, 300, 512}) {
                const int qkv_stride = conv_dim + d_inner;
                const int ab_stride = 2 * v_heads;
                const auto h_qg = make_randn(static_cast<size_t>(rows) * qkv_stride, rng, 0.45f);
                const auto h_ba = make_randn(static_cast<size_t>(rows) * ab_stride, rng, 0.4f);
                const auto h_hist0 = make_randn(static_cast<size_t>(conv_dim) * 3u, rng, 0.2f);
                const auto h_state0 = make_randn(static_cast<size_t>(v_heads) * S * S, rng, 0.05f);

                std::vector<uint16_t> h_qg_bf16(h_qg.size());
                std::vector<float> h_qg_bf16_f32(h_qg.size());
                for (size_t i = 0; i < h_qg.size(); ++i) {
                    h_qg_bf16[i] = f32_to_bf16_host(h_qg[i]);
                    h_qg_bf16_f32[i] = bf16_to_f32_host(h_qg_bf16[i]);
                }

                // CPU FP32 reference for FP32 inputs (check all rows for <= 64, and full 512 for HV=32/48)
                std::vector<float> ref_hist = h_hist0, ref_state = h_state0, ref_out;
                cpu_gdn_prompt_ref(h_qg, qkv_stride, conv_dim, qkv_stride, h_ba, ab_stride,
                                   h_cw, ref_hist, h_dt, h_a, ref_state, h_on, ref_out,
                                   v_heads, rows, eps, sigmoid_gate);

                std::vector<float> ref_bf16_hist = h_hist0, ref_bf16_state = h_state0, ref_bf16_out;
                cpu_gdn_prompt_ref(h_qg_bf16_f32, qkv_stride, conv_dim, qkv_stride, h_ba, ab_stride,
                                   h_cw, ref_bf16_hist, h_dt, h_a, ref_bf16_state, h_on, ref_bf16_out,
                                   v_heads, rows, eps, sigmoid_gate);

                const size_t wbytes = q4_gdn_prompt_work_bytes(rows, v_heads);
                const size_t act_b = prefill_q8::act_bytes(rows, d_inner);

                float* d_qg = d_upload(h_qg);
                uint16_t* d_qg_b = d_upload(h_qg_bf16);
                float* d_ba = d_upload(h_ba);
                float* d_gate_tmp = d_alloc<float>(static_cast<size_t>(rows) * v_heads);
                float* d_beta_tmp = d_alloc<float>(static_cast<size_t>(rows) * v_heads);
                void* d_work = d_alloc<uint8_t>(wbytes);
                float* d_out_f = d_alloc<float>(static_cast<size_t>(rows) * d_inner);
                float* d_out_b = d_alloc<float>(static_cast<size_t>(rows) * d_inner);
                uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
                uint8_t* d_act_got = d_alloc<uint8_t>(act_b);
                float* d_hist = d_alloc<float>(h_hist0.size());
                float* d_state = d_alloc<float>(h_state0.size());

                auto reset_st = [&]() {
                    ck(cudaMemcpyAsync(d_hist, h_hist0.data(), h_hist0.size() * sizeof(float), cudaMemcpyHostToDevice, st), "rst hist");
                    ck(cudaMemcpyAsync(d_state, h_state0.data(), h_state0.size() * sizeof(float), cudaMemcpyHostToDevice, st), "rst state");
                };

                // 1. q4_gdn_prompt_fused (FP32)
                reset_st();
                if (!q4_gdn_prompt_fused(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                         d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist, d_dt, d_a,
                                         d_state, d_on, d_out_f, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                         S, v_heads, HK, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused returned false");
                }
                prefill_q8::quantize_f32(d_out_f, rows, d_inner, d_inner, d_act_ref, st);
                ck(cudaStreamSynchronize(st), "sync gdn_f32");

                const auto st_f = compare_f32(d_download(d_out_f, ref_out.size()), ref_out);
                const float tol_f = std::max(5e-2f, 2e-2f * st_f.max_ref);
                if (st_f.nans > 0 || st_f.cos_sim < 0.9998 || st_f.max_abs > tol_f) {
                    std::fprintf(stderr, "FAIL A3-norm FP32 hv=%d sig=%d rows=%d: cos=%.6f max=%.5g tol=%.5g\n",
                                 v_heads, (int) sigmoid_gate, rows, st_f.cos_sim, st_f.max_abs, tol_f);
                    std::exit(1);
                }

                // 2. q4_gdn_prompt_fused_q8p (bit-exact vs FP32 + quantize_f32 + tail-zeroed!)
                reset_st();
                ck(cudaMemsetAsync(d_act_got, 0xA5, act_b, st), "poison q8p");
                if (!q4_gdn_prompt_fused_q8p(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                             d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist, d_dt, d_a,
                                             d_state, d_on, d_act_got, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                             S, v_heads, HK, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_q8p returned false");
                }
                ck(cudaStreamSynchronize(st), "sync gdn_q8p");
                char tag[128];
                std::snprintf(tag, sizeof(tag), "A3-norm q8p hv=%d sig=%d rows=%d", v_heads, (int) sigmoid_gate, rows);
                verify_q8_act_bit_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), rows, d_inner, tag);

                // 3. q4_gdn_prompt_fused_bf16
                reset_st();
                if (!q4_gdn_prompt_fused_bf16(d_qg_b, qkv_stride, d_qg_b + conv_dim, qkv_stride,
                                              d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist, d_dt, d_a,
                                              d_state, d_on, d_out_b, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                              S, v_heads, HK, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_bf16 returned false");
                }
                prefill_q8::quantize_f32(d_out_b, rows, d_inner, d_inner, d_act_ref, st);
                ck(cudaStreamSynchronize(st), "sync gdn_bf16");

                const auto st_b = compare_f32(d_download(d_out_b, ref_bf16_out.size()), ref_bf16_out);
                const float tol_b = std::max(5e-2f, 2e-2f * st_b.max_ref);
                if (st_b.nans > 0 || st_b.cos_sim < 0.9998 || st_b.max_abs > tol_b) {
                    std::fprintf(stderr, "FAIL A3-norm BF16 hv=%d sig=%d rows=%d: cos=%.6f max=%.5g tol=%.5g\n",
                                 v_heads, (int) sigmoid_gate, rows, st_b.cos_sim, st_b.max_abs, tol_b);
                    std::exit(1);
                }

                // 4. q4_gdn_prompt_fused_q8p_bf16 (bit-exact vs BF16 + quantize_f32 + tail-zeroed!)
                reset_st();
                ck(cudaMemsetAsync(d_act_got, 0xA5, act_b, st), "poison q8p_bf16");
                if (!q4_gdn_prompt_fused_q8p_bf16(d_qg_b, qkv_stride, d_qg_b + conv_dim, qkv_stride,
                                                  d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist, d_dt, d_a,
                                                  d_state, d_on, d_act_got, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                                  S, v_heads, HK, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_q8p_bf16 returned false");
                }
                ck(cudaStreamSynchronize(st), "sync gdn_q8p_bf16");
                std::snprintf(tag, sizeof(tag), "A3-norm q8p_bf16 hv=%d sig=%d rows=%d", v_heads, (int) sigmoid_gate, rows);
                verify_q8_act_bit_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), rows, d_inner, tag);

                // 5. Genuinely unaligned z/gamma/out + non-4-multiple z_stride fallback on _vec_kernel path (rows == 256)
                if (rows == 256 && sigmoid_gate) {
                    const int un_z_stride = d_inner + 1;
                    std::vector<float> h_z_un(static_cast<size_t>(rows) * un_z_stride + 1u, 0.0f);
                    std::vector<uint16_t> h_zb_un(static_cast<size_t>(rows) * un_z_stride + 1u, 0u);
                    for (int r = 0; r < rows; ++r) {
                        std::memcpy(h_z_un.data() + 1 + static_cast<size_t>(r) * un_z_stride,
                                    h_qg.data() + static_cast<size_t>(r) * qkv_stride + conv_dim,
                                    static_cast<size_t>(d_inner) * sizeof(float));
                        std::memcpy(h_zb_un.data() + 1 + static_cast<size_t>(r) * un_z_stride,
                                    h_qg_bf16.data() + static_cast<size_t>(r) * qkv_stride + conv_dim,
                                    static_cast<size_t>(d_inner) * sizeof(uint16_t));
                    }
                    std::vector<float> h_on_un(S + 1, 0.0f);
                    std::memcpy(h_on_un.data() + 1, h_on.data(), S * sizeof(float));
                    float* d_z_un = d_upload(h_z_un);
                    uint16_t* d_zb_un = d_upload(h_zb_un);
                    float* d_on_un = d_upload(h_on_un);
                    float* d_out_un = d_alloc<float>(static_cast<size_t>(rows) * d_inner + 1u);
                    uint8_t* d_act_un = d_alloc<uint8_t>(act_b);

                    // 5a. FP32 unaligned z (d_z_un + 1, stride = d_inner + 1), gamma (+1), out (+1)
                    reset_st();
                    if (!q4_gdn_prompt_fused(d_qg, qkv_stride, d_z_un + 1, un_z_stride,
                                             d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist, d_dt, d_a,
                                             d_state, d_on_un + 1, d_out_un + 1, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                             S, v_heads, HK, rows, eps, sigmoid_gate, st)) {
                        fail("q4_gdn_prompt_fused unaligned fallback returned false");
                    }
                    ck(cudaStreamSynchronize(st), "sync gdn_unaligned_f32");
                    const auto uf_st = compare_f32(d_download(d_out_un + 1, static_cast<size_t>(rows) * d_inner),
                                                   d_download(d_out_f, static_cast<size_t>(rows) * d_inner));
                    if (uf_st.max_abs != 0.0f) {
                        std::fprintf(stderr, "FAIL A3-norm unaligned FP32 fallback hv=%d: max_abs=%g\n", v_heads, uf_st.max_abs);
                        std::exit(1);
                    }

                    // 5b. BF16 unaligned z (d_zb_un + 1, stride = d_inner + 1), gamma (+1), out (+1)
                    reset_st();
                    if (!q4_gdn_prompt_fused_bf16(d_qg_b, qkv_stride, d_zb_un + 1, un_z_stride,
                                                  d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist, d_dt, d_a,
                                                  d_state, d_on_un + 1, d_out_un + 1, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                                  S, v_heads, HK, rows, eps, sigmoid_gate, st)) {
                        fail("q4_gdn_prompt_fused_bf16 unaligned fallback returned false");
                    }
                    ck(cudaStreamSynchronize(st), "sync gdn_unaligned_bf16");
                    const auto ub_st = compare_f32(d_download(d_out_un + 1, static_cast<size_t>(rows) * d_inner),
                                                   d_download(d_out_b, static_cast<size_t>(rows) * d_inner));
                    if (ub_st.max_abs != 0.0f) {
                        std::fprintf(stderr, "FAIL A3-norm unaligned BF16 fallback hv=%d: max_abs=%g\n", v_heads, ub_st.max_abs);
                        std::exit(1);
                    }

                    // 5c. q8p_bf16 unaligned z + gamma -> bit-exact vs aligned d_act_got
                    reset_st();
                    ck(cudaMemsetAsync(d_act_un, 0xA5, act_b, st), "poison act_un");
                    if (!q4_gdn_prompt_fused_q8p_bf16(d_qg_b, qkv_stride, d_zb_un + 1, un_z_stride,
                                                      d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist, d_dt, d_a,
                                                      d_state, d_on_un + 1, d_act_un, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                                      S, v_heads, HK, rows, eps, sigmoid_gate, st)) {
                        fail("q4_gdn_prompt_fused_q8p_bf16 unaligned fallback returned false");
                    }
                    ck(cudaStreamSynchronize(st), "sync gdn_unaligned_q8p_bf16");
                    std::snprintf(tag, sizeof(tag), "A3-norm unaligned q8p_bf16 hv=%d", v_heads);
                    verify_q8_act_bit_exact(d_download(d_act_un, act_b), d_download(d_act_got, act_b), rows, d_inner, tag);

                    // 5d. AUTOTUNE=0 rollback check at rows == 256 (dispatches original kNormWarps=16 kernel)
                    cuda_detail::set_cuda_autotune_override_for_test(0);
                    reset_st();
                    if (!q4_gdn_prompt_fused(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                             d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist, d_dt, d_a,
                                             d_state, d_on, d_out_un, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                             S, v_heads, HK, rows, eps, sigmoid_gate, st)) {
                        fail("q4_gdn_prompt_fused AUTOTUNE=0 rollback returned false");
                    }
                    ck(cudaStreamSynchronize(st), "sync gdn_autotune0");
                    const auto rb_st = compare_f32(d_download(d_out_un, ref_out.size()), ref_out);
                    if (rb_st.nans > 0 || rb_st.cos_sim < 0.9998 || rb_st.max_abs > tol_f) {
                        std::fprintf(stderr, "FAIL A3-norm AUTOTUNE=0 rollback hv=%d: cos=%.6f max=%.5g\n",
                                     v_heads, rb_st.cos_sim, rb_st.max_abs);
                        std::exit(1);
                    }
                    cuda_detail::set_cuda_autotune_override_for_test(1);

                    cudaFree(d_z_un);
                    cudaFree(d_zb_un);
                    cudaFree(d_on_un);
                    cudaFree(d_out_un);
                    cudaFree(d_act_un);
                }

                cudaFree(d_qg); cudaFree(d_qg_b); cudaFree(d_ba);
                cudaFree(d_gate_tmp); cudaFree(d_beta_tmp); cudaFree(d_work);
                cudaFree(d_out_f); cudaFree(d_out_b);
                cudaFree(d_act_ref); cudaFree(d_act_got);
                cudaFree(d_hist); cudaFree(d_state);
                ++cases;
            }
        }
        cudaFree(d_cw); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_on);
    }
    cuda_detail::set_cuda_autotune_override_for_test(-1);
    q4_gdn_prompt_override(-1);
    std::printf("PASS: A3-norm original + vectorized gdn_out_norm[_q8p][_bf16] (%d configs x 4 entrypoints + unaligned z/gamma/out + AUTOTUNE=0)\n",
                cases);
}

// ============================================================================
// Part 2: A1v2 SM120 L2-Tiled GR Prefill Parity & Guard Suite
// ============================================================================

// Host-side Q8_0 -> q8_planes [rows, cols] packer (zero repo ggml header dependency)
std::vector<uint8_t> pack_q8_planes_host(const std::vector<float>& w, int rows, int cols,
                                         std::vector<float>& w_dequant_out) {
    const int nb = cols / 32;
    const size_t code_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t sc_bytes = static_cast<size_t>(rows) * static_cast<size_t>(nb) * sizeof(uint16_t);
    std::vector<uint8_t> planes(code_bytes + sc_bytes);
    int8_t* codes = reinterpret_cast<int8_t*>(planes.data());
    uint16_t* scales = reinterpret_cast<uint16_t*>(planes.data() + code_bytes);
    w_dequant_out.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, std::fabs(w[static_cast<size_t>(r) * cols + b * 32 + j]));
            }
            const __half dh = __float2half(amax > 0.0f ? (amax / 127.0f) : 0.0f);
            const float d = __half2float(dh);
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint16_t dh_bits = 0;
            std::memcpy(&dh_bits, &dh, sizeof(dh_bits));
            scales[static_cast<size_t>(r) * nb + b] = dh_bits;
            for (int j = 0; j < 32; ++j) {
                const size_t idx = static_cast<size_t>(r) * cols + b * 32 + j;
                const float qf = std::max(-127.0f, std::min(127.0f, std::rint(w[idx] * id)));
                const int8_t q = static_cast<int8_t>(qf);
                codes[idx] = q;
                w_dequant_out[idx] = static_cast<float>(q) * d;
            }
        }
    }
    return planes;
}

// Host-side packer converting q8_planes [rows, cols] into raw GGML Q8_0 bytes (34 B / 32 elems).
std::vector<uint8_t> pack_q8_0_from_planes_host(const std::vector<uint8_t>& planes, int rows, int cols) {
    const int nb = cols / 32;
    const size_t code_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const int8_t* codes = reinterpret_cast<const int8_t*>(planes.data());
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(planes.data() + code_bytes);
    std::vector<uint8_t> raw(static_cast<size_t>(rows) * static_cast<size_t>(nb) * 34u);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + (static_cast<size_t>(r) * nb + b) * 34u;
            const uint16_t d = scales[static_cast<size_t>(r) * nb + b];
            std::memcpy(blk, &d, sizeof(d));
            std::memcpy(blk + 2, codes + static_cast<size_t>(r) * cols + b * 32, 32u);
        }
    }
    return raw;
}

void test_a1v2_non_sm120_fail_closed(cudaStream_t st) {
    GrPrefillSm120Cache cache;
    uint8_t* dummy_w = d_alloc<uint8_t>(prefill_q8::q8_planes_bytes(260, 8192));
    GrPrefillSm120Cache::Spec sp{dummy_w, 260, 8192};
    GrPrefillSm120Cache::Spec sp_q8_0{dummy_w, 260, 8192, /*is_q8_0=*/true};
    if (cache.build(&sp, 1, st, 1) != 0) fail("non-SM120 build() returned non-zero");
    if (cache.build(&sp_q8_0, 1, st, 256) != 0) fail("non-SM120 build(is_q8_0) returned non-zero");
    if (cache.has(dummy_w)) fail("non-SM120 has() returned true");
    if (cache.vram_bytes() != 0) fail("non-SM120 vram_bytes() non-zero");
    GrPrefillSm120Cache::RunArgs ra{};
    ra.w_down_inject_planes = dummy_w;
    ra.n = 8192;
    if (cache.can_run(ra) || cache.run(ra)) fail("non-SM120 can_run/run returned true");
    cudaFree(dummy_w);
    std::printf("PASS: A1v2 non-SM120 fail-closed verified ([SKIP] SM120 parity on SM < 10.0)\n");
}

void test_a1v2_sm120(std::mt19937& rng, cudaStream_t st) {
    constexpr int HC = 4;
    constexpr int NE = 2048;
    constexpr int HCD = 8192;
    constexpr int LR = 256;
    constexpr int N_DI = LR + HC;  // 260
    constexpr float eps = 1e-6f;

    // Force WS-TMA enabled for parity tests; restore at end.
    prefill_q8::q8_tc_override(1);
    prefill_q8::q8_tma_bk64_override(1);

    // Prepare realistic weights: w_down_inject [260, 8192], w_up [8192, 256], w_norm [4, 2048]
    const auto h_wdi_f = make_randn(static_cast<size_t>(N_DI) * HCD, rng, 0.03f);
    std::vector<float> h_wdi_dq;
    const auto h_wdi_planes = pack_q8_planes_host(h_wdi_f, N_DI, HCD, h_wdi_dq);
    uint8_t* d_wdi_planes = d_upload(h_wdi_planes);
    const auto h_wdi_q8_0 = pack_q8_0_from_planes_host(h_wdi_planes, N_DI, HCD);
    uint8_t* d_wdi_q8_0 = d_upload(h_wdi_q8_0);

    const auto h_wup_f = make_randn(static_cast<size_t>(HCD) * LR, rng, 0.04f);
    std::vector<float> h_wup_dq;
    const auto h_wup_planes = pack_q8_planes_host(h_wup_f, HCD, LR, h_wup_dq);
    uint8_t* d_wup_planes = d_upload(h_wup_planes);
    uint16_t* d_wup_bf16 = d_alloc<uint16_t>(static_cast<size_t>(HCD) * LR);
    if (!prefill_q8::dequant_planes_to_bf16(d_wup_planes, HCD, LR, d_wup_bf16, st)) {
        fail("dequant_planes_to_bf16(w_up) failed");
    }

    // Pre-transposed scales for baseline prefill_q8::gemm(w_down_inject)
    uint16_t* d_wdi_sc_t = d_alloc<uint16_t>(prefill_q8::scale_plane_bytes(N_DI, HCD) / sizeof(uint16_t));
    prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(d_wdi_planes, N_DI, HCD), N_DI, HCD, d_wdi_sc_t, st);

    auto h_wnorm = make_randn(HCD, rng, 0.15f);
    for (float& x : h_wnorm) x += 1.0f;
    float* d_wnorm = d_upload(h_wnorm);
    ck(cudaStreamSynchronize(st), "sync weights");

    // 1. Cache lifecycle check: build -> idempotent second build -> has -> clear -> rebuild
    {
        GrPrefillSm120Cache cache;
        GrPrefillSm120Cache::Spec sp{d_wdi_planes, N_DI, HCD};
        prefill_q8::q8_prefill_grp_override(1);
        const size_t n1 = cache.build(&sp, 1, st, 1);
        if (n1 != 1 || !cache.has(d_wdi_planes) || cache.entry_count() != 1 || cache.vram_bytes() == 0) {
            fail("GrPrefillSm120Cache initial build() failed");
        }
        const size_t vram1 = cache.vram_bytes();
        const size_t n2 = cache.build(&sp, 1, st, 1);
        if (n2 != 0 || cache.entry_count() != 1 || cache.vram_bytes() != vram1) {
            fail("GrPrefillSm120Cache build() is not idempotent");
        }
        cache.clear();
        if (cache.has(d_wdi_planes) || cache.entry_count() != 0 || cache.vram_bytes() != 0) {
            fail("GrPrefillSm120Cache clear() did not reset state");
        }
    }

    // 2. Full parity across gsize in {1, 256}, n in {2048(single), 4096, 4224, 8192, 8320, 16384},
    //    BO_MODE in {0,1,2,3}, MIXED_MODE in {0,1,2} (including CPU FP32 reference at n == 4096).
    const int n_max = 16384;
    const auto h_r_f32 = make_randn(static_cast<size_t>(n_max) * HCD, rng, 0.8f, 0.01f);
    const auto h_bo_f32 = make_randn(static_cast<size_t>(n_max) * NE, rng, 0.5f, 0.01f);
    const auto h_pinj = make_randn(static_cast<size_t>(n_max) * HC, rng, 0.7f);
    std::vector<uint16_t> h_r_bf16_init(h_r_f32.size());
    std::vector<uint16_t> h_bo_bf16(h_bo_f32.size());
    for (size_t i = 0; i < h_r_f32.size(); ++i) h_r_bf16_init[i] = f32_to_bf16_host(h_r_f32[i]);
    for (size_t i = 0; i < h_bo_f32.size(); ++i) h_bo_bf16[i] = f32_to_bf16_host(h_bo_f32[i]);

    // Precompute CPU FP32 reference across 32 tile-0 + tile-1 boundary/interior tokens at n == 4096
    // for all 4 BO modes so every n == 4096 (gsize, bo_mode, mixed_mode) case checks max_abs & rel_l2 vs CPU FP32.
    struct CpuGrRef {
        std::vector<uint16_t> r_bf16;
        std::vector<float> inv;
        std::vector<float> inj;
        std::vector<float> mixed;
    };
    const std::vector<int> ref4k_toks = {
        0,    1,    7,    63,   64,   127,  128,  255,  511,  1023, 1024, 1535, 1920, 2046, 2047, 2048,
        2049, 2055, 2111, 2112, 2175, 2176, 2304, 2560, 3071, 3072, 3583, 3968, 4031, 4032, 4094, 4095,
    };
    std::vector<CpuGrRef> cpu_ref4k(4);
    for (int bm = 0; bm < 4; ++bm) {
        CpuGrRef& ref = cpu_ref4k[bm];
        const size_t nt = ref4k_toks.size();
        ref.r_bf16.resize(nt * HCD);
        ref.inv.resize(nt * HC);
        ref.inj.resize(nt * HC);
        ref.mixed.resize(nt * NE);
        std::vector<float> x(HCD), lob(LR);
        for (size_t ti = 0; ti < nt; ++ti) {
            const int t = ref4k_toks[ti];
            for (int c = 0; c < HC; ++c) {
                const float gw = (bm == 1 || bm == 2) ? (2.0f * host_sigmoid(h_pinj[static_cast<size_t>(t) * HC + c] * 0.25f))
                                                      : 0.0f;
                float r_f[NE];
                double ss = 0.0;
                for (int d = 0; d < NE; ++d) {
                    const size_t r_idx = static_cast<size_t>(t) * HCD + static_cast<size_t>(c) * NE + d;
                    const size_t b_idx = static_cast<size_t>(t) * NE + d;
                    float rv = 0.0f;
                    uint16_t rb = 0u;
                    if (bm == 0) {
                        rv = h_r_f32[r_idx];
                        rb = f32_to_bf16_host(rv);
                    } else if (bm == 1) {
                        rv = std::fmaf(bf16_to_f32_host(h_bo_bf16[b_idx]), gw, bf16_to_f32_host(h_r_bf16_init[r_idx]));
                        rb = f32_to_bf16_host(rv);
                    } else if (bm == 2) {
                        rv = std::fmaf(h_bo_f32[b_idx], gw, bf16_to_f32_host(h_r_bf16_init[r_idx]));
                        rb = f32_to_bf16_host(rv);
                    } else {
                        rb = h_r_bf16_init[r_idx];
                        rv = bf16_to_f32_host(rb);
                    }
                    r_f[d] = rv;
                    ref.r_bf16[ti * HCD + static_cast<size_t>(c) * NE + d] = rb;
                    ss += static_cast<double>(rv) * static_cast<double>(rv);
                }
                const float inv_c = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(NE)) + eps);
                ref.inv[ti * HC + c] = inv_c;
                for (int d = 0; d < NE; ++d) {
                    x[static_cast<size_t>(c) * NE + d] = r_f[d] * inv_c * h_wnorm[static_cast<size_t>(c) * NE + d];
                }
            }
            for (int j = 0; j < HC; ++j) {
                const float* wrow = h_wdi_dq.data() + static_cast<size_t>(LR + j) * HCD;
                double acc = 0.0;
                for (int k = 0; k < HCD; ++k) acc += static_cast<double>(x[k]) * static_cast<double>(wrow[k]);
                ref.inj[ti * HC + j] = static_cast<float>(acc);
            }
            for (int r = 0; r < LR; ++r) {
                const float* wrow = h_wdi_dq.data() + static_cast<size_t>(r) * HCD;
                double acc = 0.0;
                for (int k = 0; k < HCD; ++k) acc += static_cast<double>(x[k]) * static_cast<double>(wrow[k]);
                const float u = static_cast<float>(acc) * 0.25f;
                lob[r] = u * host_sigmoid(u);
            }
            for (int d = 0; d < NE; ++d) {
                double m_acc = 0.0;
                for (int c = 0; c < HC; ++c) {
                    const float* wup_row = h_wup_dq.data() + static_cast<size_t>(c * NE + d) * LR;
                    double up = 0.0;
                    for (int r = 0; r < LR; ++r) up += static_cast<double>(lob[r]) * static_cast<double>(wup_row[r]);
                    const float r_post = bf16_to_f32_host(ref.r_bf16[ti * HCD + static_cast<size_t>(c) * NE + d]);
                    const float g = host_sigmoid(static_cast<float>(up));
                    m_acc += static_cast<double>(r_post * ref.inv[ti * HC + c] * h_wnorm[static_cast<size_t>(c) * NE + d] * g);
                }
                ref.mixed[ti * NE + d] = static_cast<float>(m_acc * 0.25);
            }
        }
    }

    float* d_r_f32 = d_upload(h_r_f32);
    float* d_bo_f32 = d_upload(h_bo_f32);
    uint16_t* d_bo_bf16 = d_upload(h_bo_bf16);
    float* d_pinj = d_upload(h_pinj);

    // Working buffers for baseline vs candidate
    uint16_t* d_r_base = d_alloc<uint16_t>(static_cast<size_t>(n_max) * HCD);
    uint16_t* d_r_cand = d_alloc<uint16_t>(static_cast<size_t>(n_max) * HCD);
    float* d_inv_base = d_alloc<float>(static_cast<size_t>(n_max) * HC);
    float* d_inv_cand = d_alloc<float>(static_cast<size_t>(n_max) * HC);
    float* d_inj_base = d_alloc<float>(static_cast<size_t>(n_max) * HC);
    float* d_inj_cand = d_alloc<float>(static_cast<size_t>(n_max) * HC);
    float* d_lo_inj = d_alloc<float>(static_cast<size_t>(n_max) * N_DI);
    float* d_lo = d_alloc<float>(static_cast<size_t>(n_max) * LR);
    uint16_t* d_lob_base = d_alloc<uint16_t>(static_cast<size_t>(n_max) * LR);
    uint16_t* d_lob_tile = d_alloc<uint16_t>(static_cast<size_t>(GrPrefillSm120Cache::kTileM) * LR);
    float* d_mix_base = d_alloc<float>(static_cast<size_t>(n_max) * NE);
    float* d_mix_cand = d_alloc<float>(static_cast<size_t>(n_max) * NE);
    uint8_t* d_q8_hc = d_alloc<uint8_t>(prefill_q8::act_bytes(n_max, HCD));
    uint8_t* d_q8_out_base = d_alloc<uint8_t>(prefill_q8::act_bytes(n_max, NE));
    uint8_t* d_q8_out_cand = d_alloc<uint8_t>(prefill_q8::act_bytes(n_max, NE));

    struct CaseSpec {
        int n;
        int bo_mode;     // 0=r_f32_init, 1=bo_bf16, 2=bo_f32, 3=live r_bf16 no bo
        int mixed_mode;  // 0=skip, 1=FP32, 2=BF16
        bool allow_single_tile = false;
    };
    const std::vector<CaseSpec> cases = {
        {2048, 1, 0, true},   // single-tile M=2048 (allow_single_tile=true), MIX=0
        {2048, 1, 1, true},   // single-tile M=2048 (allow_single_tile=true), MIX=1
        {2048, 1, 2, true},   // single-tile M=2048 (allow_single_tile=true), MIX=2
        {4096, 0, 0, false},  // kMinRows=4096, r_f32_init, MIX=0/1/2
        {4096, 0, 1, false},
        {4096, 0, 2, false},
        {4096, 1, 0, false},  // kMinRows=4096, bo_bf16=true, MIX=0/1/2
        {4096, 1, 1, false},
        {4096, 1, 2, false},
        {4096, 2, 0, false},  // kMinRows=4096, bo_bf16=false (FP32), MIX=0/1/2
        {4096, 2, 1, false},
        {4096, 2, 2, false},
        {4096, 3, 1, false},  // kMinRows=4096, live r_bf16 (no block_out)
        {4224, 1, 0, false},  // 2 full 2048 tiles + 128 partial tail tile
        {8192, 0, 0, false},
        {8192, 1, 1, false},
        {8192, 2, 2, false},
        {8192, 3, 1, false},
        {8320, 1, 0, false},  // 4 full 2048 tiles + 128 partial tail tile
        {16384, 1, 2, false}, // full 16K prefill chunk (8 tiles of 2048)
    };

    for (int gsize : {1, 256}) {
        prefill_q8::q8_prefill_grp_override(gsize);
        GrPrefillSm120Cache cache;
        GrPrefillSm120Cache::Spec sp{d_wdi_planes, N_DI, HCD};
        if (cache.build(&sp, 1, st, gsize) != 1) {
            std::fprintf(stderr, "FAIL A1v2 build(g=%d)\n", gsize);
            std::exit(1);
        }

        for (const CaseSpec& cs_item : cases) {
            const int n = cs_item.n;
            const size_t r_elems = static_cast<size_t>(n) * HCD;
            const size_t out_act_bytes = prefill_q8::act_bytes(n, NE);

            if (cs_item.bo_mode != 0) {
                ck(cudaMemcpyAsync(d_r_base, h_r_bf16_init.data(), r_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "init r_base");
                ck(cudaMemcpyAsync(d_r_cand, h_r_bf16_init.data(), r_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "init r_cand");
            } else {
                ck(cudaMemsetAsync(d_r_base, 0x5A, r_elems * sizeof(uint16_t), st), "poison r_base");
                ck(cudaMemsetAsync(d_r_cand, 0x5A, r_elems * sizeof(uint16_t), st), "poison r_cand");
            }
            ck(cudaMemsetAsync(d_q8_out_base, 0xA5, out_act_bytes, st), "poison q8_base");
            ck(cudaMemsetAsync(d_q8_out_cand, 0xA5, out_act_bytes, st), "poison q8_cand");
            ck(cudaMemsetAsync(d_mix_base, 0x33, static_cast<size_t>(n) * NE * sizeof(float), st), "poison mix_base");
            ck(cudaMemsetAsync(d_mix_cand, 0x33, static_cast<size_t>(n) * NE * sizeof(float), st), "poison mix_cand");

            const float* r_init_p = (cs_item.bo_mode == 0) ? d_r_f32 : nullptr;
            const void* bo_p = (cs_item.bo_mode == 1) ? static_cast<const void*>(d_bo_bf16)
                             : (cs_item.bo_mode == 2) ? static_cast<const void*>(d_bo_f32)
                                                      : nullptr;
            const bool bo_bf16 = (cs_item.bo_mode == 1);
            const float* pinj_p = (cs_item.bo_mode == 1 || cs_item.bo_mode == 2) ? d_pinj : nullptr;

            // --- Baseline production pipeline ---
            q4_gr_norm_rs_q8_planes_bf16(d_r_base, r_init_p, bo_p, bo_bf16, pinj_p, d_wnorm,
                                         d_inv_base, d_q8_hc, NE, HC, n, eps, st);
            if (!prefill_q8::gemm(reinterpret_cast<const int8_t*>(d_wdi_planes), d_wdi_sc_t, N_DI, HCD,
                                  d_q8_hc, n, d_lo_inj, N_DI, prefill_q8::Epilogue::Store, st)) {
                fail("baseline prefill_q8::gemm(w_down_inject) failed");
            }
            q4_gr_split_silu_quant(d_lo_inj, d_lo, nullptr, d_inj_base, LR, HC, n, st, d_lob_base);
            if (!q4_gr_up_mean_tc_q8p_bf16(d_lob_base, d_wup_bf16, d_r_base, d_inv_base, d_wnorm,
                                           cs_item.mixed_mode == 0 ? nullptr : static_cast<void*>(d_mix_base),
                                           cs_item.mixed_mode, d_q8_out_base, n, NE, HC, LR, st)) {
                fail("baseline q4_gr_up_mean_tc_q8p_bf16 failed");
            }

            // --- Candidate A1v2 L2-tiled SM120 pipeline ---
            GrPrefillSm120Cache::RunArgs ra{};
            ra.w_down_inject_planes = d_wdi_planes;
            ra.r_bf16 = d_r_cand;
            ra.r_f32_init = r_init_p;
            ra.block_out = bo_p;
            ra.bo_bf16 = bo_bf16;
            ra.prev_inj = pinj_p;
            ra.w_norm = d_wnorm;
            ra.w_up_bf16 = d_wup_bf16;
            ra.gr_inv = d_inv_cand;
            ra.gr_lob_tile = d_lob_tile;
            ra.out_inj = d_inj_cand;
            ra.out_mixed = (cs_item.mixed_mode == 0) ? nullptr : static_cast<void*>(d_mix_cand);
            ra.mixed_mode = cs_item.mixed_mode;
            ra.q8_act_out = d_q8_out_cand;
            ra.n = n;
            ra.eps = eps;
            ra.stream = st;
            ra.allow_single_tile = cs_item.allow_single_tile;

            if (!cache.run(ra)) {
                std::fprintf(stderr, "FAIL A1v2 run() returned false (g=%d n=%d bo=%d mix=%d)\n",
                             gsize, n, cs_item.bo_mode, cs_item.mixed_mode);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync a1v2 case");

            // Verify 1: r_bf16 bit-exact!
            const auto r_b = d_download(d_r_base, r_elems);
            const auto r_c = d_download(d_r_cand, r_elems);
            size_t r_diffs = 0;
            for (size_t i = 0; i < r_elems; ++i) if (r_b[i] != r_c[i]) ++r_diffs;
            if (r_diffs != 0) {
                std::fprintf(stderr, "FAIL A1v2 r_bf16 diffs=%zu (g=%d n=%d bo=%d)\n", r_diffs, gsize, n, cs_item.bo_mode);
                std::exit(1);
            }

            // Verify 2: gr_inv tight parity
            const auto inv_c = d_download(d_inv_cand, static_cast<size_t>(n) * HC);
            const auto inv_st = compare_f32(inv_c, d_download(d_inv_base, static_cast<size_t>(n) * HC));
            if (inv_st.nans > 0 || inv_st.max_abs > 1e-5f) {
                std::fprintf(stderr, "FAIL A1v2 gr_inv max_abs=%.3e (g=%d n=%d bo=%d)\n",
                             inv_st.max_abs, gsize, n, cs_item.bo_mode);
                std::exit(1);
            }

            // Verify 3: out_inj (FP16 dot vs block-32 INT8 baseline)
            const auto inj_c = d_download(d_inj_cand, static_cast<size_t>(n) * HC);
            const auto inj_st = compare_f32(inj_c, d_download(d_inj_base, static_cast<size_t>(n) * HC));
            if (inj_st.nans > 0 || inj_st.cos_sim < 0.9999) {
                std::fprintf(stderr, "FAIL A1v2 out_inj cos=%.6f max=%.4e (g=%d n=%d bo=%d)\n",
                             inj_st.cos_sim, inj_st.max_abs, gsize, n, cs_item.bo_mode);
                std::exit(1);
            }

            // Verify 4: q8_act_out (dequantized codes * scales + tail zero check)
            size_t tail_nz_base = 0, tail_nz_cand = 0;
            const auto q8_b = dequant_q8_act_host(d_download(d_q8_out_base, out_act_bytes), n, NE, tail_nz_base);
            const auto q8_c = dequant_q8_act_host(d_download(d_q8_out_cand, out_act_bytes), n, NE, tail_nz_cand);
            const auto q8_st = compare_f32(q8_c, q8_b);
            if (tail_nz_cand != 0 || q8_st.nans > 0 || q8_st.cos_sim < 0.9999) {
                std::fprintf(stderr, "FAIL A1v2 q8_act cos=%.6f max=%.4e tail_nz=%zu (g=%d n=%d bo=%d mix=%d)\n",
                             q8_st.cos_sim, q8_st.max_abs, tail_nz_cand, gsize, n, cs_item.bo_mode, cs_item.mixed_mode);
                std::exit(1);
            }

            // Verify 5: out_mixed (for MIXED_MODE 1 & 2; and untouched for MIXED_MODE 0!)
            std::vector<float> mix_c_f;
            if (cs_item.mixed_mode == 1) {
                mix_c_f = d_download(d_mix_cand, static_cast<size_t>(n) * NE);
                const auto m_st = compare_f32(mix_c_f, d_download(d_mix_base, static_cast<size_t>(n) * NE));
                if (m_st.nans > 0 || m_st.cos_sim < 0.9999) {
                    std::fprintf(stderr, "FAIL A1v2 out_mixed(f32) cos=%.6f (g=%d n=%d bo=%d)\n",
                                 m_st.cos_sim, gsize, n, cs_item.bo_mode);
                    std::exit(1);
                }
            } else if (cs_item.mixed_mode == 2) {
                const auto mb_raw = d_download(reinterpret_cast<const uint16_t*>(d_mix_base), static_cast<size_t>(n) * NE);
                const auto mc_raw = d_download(reinterpret_cast<const uint16_t*>(d_mix_cand), static_cast<size_t>(n) * NE);
                std::vector<float> mb_f(mb_raw.size());
                mix_c_f.resize(mc_raw.size());
                for (size_t i = 0; i < mb_raw.size(); ++i) {
                    mb_f[i] = bf16_to_f32_host(mb_raw[i]);
                    mix_c_f[i] = bf16_to_f32_host(mc_raw[i]);
                }
                const auto m_st = compare_f32(mix_c_f, mb_f);
                if (m_st.nans > 0 || m_st.cos_sim < 0.9999) {
                    std::fprintf(stderr, "FAIL A1v2 out_mixed(bf16) cos=%.6f (g=%d n=%d bo=%d)\n",
                                 m_st.cos_sim, gsize, n, cs_item.bo_mode);
                    std::exit(1);
                }
            }

            // Verify 6: At n == 4096, compare tile-0 + tile-1 boundary/interior tokens directly against
            // CPU FP32 reference (max_abs and rel_l2 across gr_inv, out_inj, q8_act_out, and out_mixed).
            if (n == 4096) {
                const CpuGrRef& ref = cpu_ref4k[cs_item.bo_mode];
                const size_t nt = ref4k_toks.size();
                std::vector<float> sub_r_got(nt * HCD), sub_r_ref(nt * HCD);
                std::vector<float> sub_inv(nt * HC), sub_inj(nt * HC), sub_q8(nt * NE), sub_mix;
                if (cs_item.mixed_mode != 0) sub_mix.resize(nt * NE);
                for (size_t ti = 0; ti < nt; ++ti) {
                    const int t = ref4k_toks[ti];
                    for (int k = 0; k < HCD; ++k) {
                        const uint16_t got_u = r_c[static_cast<size_t>(t) * HCD + k];
                        const uint16_t ref_u = ref.r_bf16[ti * HCD + k];
                        const int ulp_diff = std::abs(static_cast<int>(got_u) - static_cast<int>(ref_u));
                        if (ulp_diff > 1) {
                            std::fprintf(stderr,
                                         "FAIL A1v2 n=4096 CPU-ref r_bf16 ulp_diff=%d (g=%d bo=%d t=%d k=%d)\n",
                                         ulp_diff, gsize, cs_item.bo_mode, t, k);
                            std::exit(1);
                        }
                        sub_r_got[ti * HCD + k] = bf16_to_f32_host(got_u);
                        sub_r_ref[ti * HCD + k] = bf16_to_f32_host(ref_u);
                    }
                    std::memcpy(sub_inv.data() + ti * HC, inv_c.data() + static_cast<size_t>(t) * HC,
                                HC * sizeof(float));
                    std::memcpy(sub_inj.data() + ti * HC, inj_c.data() + static_cast<size_t>(t) * HC,
                                HC * sizeof(float));
                    std::memcpy(sub_q8.data() + ti * NE, q8_c.data() + static_cast<size_t>(t) * NE,
                                NE * sizeof(float));
                    if (cs_item.mixed_mode != 0) {
                        std::memcpy(sub_mix.data() + ti * NE, mix_c_f.data() + static_cast<size_t>(t) * NE,
                                    NE * sizeof(float));
                    }
                }
                const auto ref_r_st = compare_f32(sub_r_got, sub_r_ref);
                if (ref_r_st.nans > 0 || ref_r_st.rel_l2 > 1e-4) {
                    std::fprintf(stderr,
                                 "FAIL A1v2 n=4096 CPU-ref r_bf16 max_abs=%.3e rel_l2=%.3e (g=%d bo=%d mix=%d)\n",
                                 ref_r_st.max_abs, ref_r_st.rel_l2, gsize, cs_item.bo_mode, cs_item.mixed_mode);
                    std::exit(1);
                }
                const auto ref_inv_st = compare_f32(sub_inv, ref.inv);
                if (ref_inv_st.nans > 0 || ref_inv_st.max_abs > 1e-5f || ref_inv_st.rel_l2 > 1e-5) {
                    std::fprintf(stderr,
                                 "FAIL A1v2 n=4096 CPU-ref gr_inv max_abs=%.3e rel_l2=%.3e (g=%d bo=%d mix=%d)\n",
                                 ref_inv_st.max_abs, ref_inv_st.rel_l2, gsize, cs_item.bo_mode, cs_item.mixed_mode);
                    std::exit(1);
                }
                const auto ref_inj_st = compare_f32(sub_inj, ref.inj);
                const float inj_abs_tol = std::max(5e-2f, 2e-2f * ref_inj_st.max_ref);
                if (ref_inj_st.nans > 0 || ref_inj_st.rel_l2 > 5e-3 || ref_inj_st.max_abs > inj_abs_tol) {
                    std::fprintf(stderr,
                                 "FAIL A1v2 n=4096 CPU-ref out_inj max_abs=%.3e rel_l2=%.3e (g=%d bo=%d mix=%d)\n",
                                 ref_inj_st.max_abs, ref_inj_st.rel_l2, gsize, cs_item.bo_mode, cs_item.mixed_mode);
                    std::exit(1);
                }
                const auto ref_q8_st = compare_f32(sub_q8, ref.mixed);
                const float q8_abs_tol = std::max(0.15f, 6e-2f * ref_q8_st.max_ref);
                if (ref_q8_st.nans > 0 || ref_q8_st.cos_sim < 0.9995 || ref_q8_st.rel_l2 > 3e-2 ||
                    ref_q8_st.max_abs > q8_abs_tol) {
                    std::fprintf(stderr,
                                 "FAIL A1v2 n=4096 CPU-ref q8_act cos=%.6f max_abs=%.3e rel_l2=%.3e (g=%d bo=%d mix=%d)\n",
                                 ref_q8_st.cos_sim, ref_q8_st.max_abs, ref_q8_st.rel_l2, gsize, cs_item.bo_mode,
                                 cs_item.mixed_mode);
                    std::exit(1);
                }
                if (cs_item.mixed_mode != 0) {
                    const auto ref_mix_st = compare_f32(sub_mix, ref.mixed);
                    const float mix_abs_tol = std::max(0.15f, 6e-2f * ref_mix_st.max_ref);
                    if (ref_mix_st.nans > 0 || ref_mix_st.cos_sim < 0.9995 || ref_mix_st.rel_l2 > 3e-2 ||
                        ref_mix_st.max_abs > mix_abs_tol) {
                        std::fprintf(stderr,
                                     "FAIL A1v2 n=4096 CPU-ref out_mixed cos=%.6f max_abs=%.3e rel_l2=%.3e (g=%d bo=%d mix=%d)\n",
                                     ref_mix_st.cos_sim, ref_mix_st.max_abs, ref_mix_st.rel_l2, gsize, cs_item.bo_mode,
                                     cs_item.mixed_mode);
                        std::exit(1);
                    }
                }
                if (cs_item.bo_mode == 1 && cs_item.mixed_mode == 1) {
                    std::printf("  n=4096 CPU-ref (g=%d bo=1 mix=1): inv_rel=%.2e inj_rel=%.2e q8_rel=%.2e(max=%.3e) mix_rel=%.2e(max=%.3e)\n",
                                gsize, ref_inv_st.rel_l2, ref_inj_st.rel_l2, ref_q8_st.rel_l2, ref_q8_st.max_abs,
                                compare_f32(sub_mix, ref.mixed).rel_l2, compare_f32(sub_mix, ref.mixed).max_abs);
                }
            }
        }
        std::printf("PASS: A1v2 SM120 parity (g=%d, %zu cases incl. 4K CPU-ref + 16K + partial tails, BO=0..3, MIX=0..2, r_bf16 0-ULP)\n",
                    gsize, cases.size());

        // 2b. Raw GGML Q8_0 (Spec::is_q8_0=true) must produce bit-identical outputs to kTypeQ8Planes.
        {
            GrPrefillSm120Cache cache_q8_0;
            GrPrefillSm120Cache::Spec sp_q8_0{d_wdi_q8_0, N_DI, HCD, /*is_q8_0=*/true};
            if (cache_q8_0.build(&sp_q8_0, 1, st, gsize) != 1 || !cache_q8_0.has(d_wdi_q8_0)) {
                std::fprintf(stderr, "FAIL A1v2 build(is_q8_0=true, g=%d)\n", gsize);
                std::exit(1);
            }
            const int n_q = 4096;
            const size_t r_el = static_cast<size_t>(n_q) * HCD;
            const size_t act_b = prefill_q8::act_bytes(n_q, NE);
            ck(cudaMemcpyAsync(d_r_base, h_r_bf16_init.data(), r_el * sizeof(uint16_t), cudaMemcpyHostToDevice, st),
               "init q8_0 r_base");
            ck(cudaMemcpyAsync(d_r_cand, h_r_bf16_init.data(), r_el * sizeof(uint16_t), cudaMemcpyHostToDevice, st),
               "init q8_0 r_cand");
            GrPrefillSm120Cache::RunArgs ra_p{};
            ra_p.w_down_inject_planes = d_wdi_planes;
            ra_p.r_bf16 = d_r_base;
            ra_p.block_out = d_bo_bf16;
            ra_p.bo_bf16 = true;
            ra_p.prev_inj = d_pinj;
            ra_p.w_norm = d_wnorm;
            ra_p.w_up_bf16 = d_wup_bf16;
            ra_p.gr_inv = d_inv_base;
            ra_p.gr_lob_tile = d_lob_tile;
            ra_p.out_inj = d_inj_base;
            ra_p.out_mixed = d_mix_base;
            ra_p.mixed_mode = 2;
            ra_p.q8_act_out = d_q8_out_base;
            ra_p.n = n_q;
            ra_p.eps = eps;
            ra_p.stream = st;

            GrPrefillSm120Cache::RunArgs ra_q = ra_p;
            ra_q.w_down_inject_planes = d_wdi_q8_0;
            ra_q.r_bf16 = d_r_cand;
            ra_q.gr_inv = d_inv_cand;
            ra_q.out_inj = d_inj_cand;
            ra_q.out_mixed = d_mix_cand;
            ra_q.q8_act_out = d_q8_out_cand;

            if (!cache.run(ra_p) || !cache_q8_0.run(ra_q)) {
                std::fprintf(stderr, "FAIL A1v2 raw Q8_0 run(g=%d)\n", gsize);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync q8_0 parity");
            if (d_download(d_r_base, r_el) != d_download(d_r_cand, r_el) ||
                d_download(d_inv_base, static_cast<size_t>(n_q) * HC) != d_download(d_inv_cand, static_cast<size_t>(n_q) * HC) ||
                d_download(d_inj_base, static_cast<size_t>(n_q) * HC) != d_download(d_inj_cand, static_cast<size_t>(n_q) * HC) ||
                d_download(reinterpret_cast<const uint16_t*>(d_mix_base), static_cast<size_t>(n_q) * NE) !=
                    d_download(reinterpret_cast<const uint16_t*>(d_mix_cand), static_cast<size_t>(n_q) * NE) ||
                d_download(d_q8_out_base, act_b) != d_download(d_q8_out_cand, act_b)) {
                std::fprintf(stderr, "FAIL A1v2 raw Q8_0 vs q8_planes mismatch (g=%d)\n", gsize);
                std::exit(1);
            }
            std::printf("PASS: A1v2 SM120 raw Q8_0 vs q8_planes bit-exact parity (g=%d, n=%d, BO=1, MIX=2)\n",
                        gsize, n_q);
        }

        // 3. Fail-closed guard tests (once on g=1)
        if (gsize == 1) {
            GrPrefillSm120Cache::RunArgs base_ra{};
            base_ra.w_down_inject_planes = d_wdi_planes;
            base_ra.r_bf16 = d_r_cand;
            base_ra.block_out = d_bo_bf16;
            base_ra.bo_bf16 = true;
            base_ra.prev_inj = d_pinj;
            base_ra.w_norm = d_wnorm;
            base_ra.w_up_bf16 = d_wup_bf16;
            base_ra.gr_inv = d_inv_cand;
            base_ra.gr_lob_tile = d_lob_tile;
            base_ra.out_inj = d_inj_cand;
            base_ra.out_mixed = nullptr;
            base_ra.mixed_mode = 0;
            base_ra.q8_act_out = d_q8_out_cand;
            base_ra.n = 4096;
            base_ra.eps = eps;
            base_ra.stream = st;

            if (!cache.can_run(base_ra)) fail("A1v2 can_run rejected valid n=4096");
            {
                auto ok_single = base_ra;
                ok_single.allow_single_tile = true;
                ok_single.n = 2048;
                if (!cache.can_run(ok_single)) fail("A1v2 can_run rejected allow_single_tile n=2048");
            }
            {
                auto ok_4224 = base_ra;
                ok_4224.n = 4224;
                if (!cache.can_run(ok_4224)) fail("A1v2 can_run rejected valid n=4224");
            }

            auto expect_reject = [&](GrPrefillSm120Cache::RunArgs bad, const char* why) {
                if (cache.can_run(bad) || cache.run(bad)) {
                    std::fprintf(stderr, "FAIL A1v2 guard accepted invalid case: %s\n", why);
                    std::exit(1);
                }
            };
            { auto b = base_ra; b.n = 1024; expect_reject(b, "n < 4096 (1024)"); }
            { auto b = base_ra; b.n = 2048; expect_reject(b, "n == 2048 without allow_single_tile"); }
            { auto b = base_ra; b.n = 3072; expect_reject(b, "n < 4096 (3072)"); }
            { auto b = base_ra; b.n = 3968; expect_reject(b, "n < 4096 (3968)"); }
            { auto b = base_ra; b.allow_single_tile = true; b.n = 1920; expect_reject(b, "allow_single_tile n=1920"); }
            { auto b = base_ra; b.allow_single_tile = true; b.n = 2176; expect_reject(b, "allow_single_tile n=2176"); }
            { auto b = base_ra; b.allow_single_tile = true; b.n = 3072; expect_reject(b, "allow_single_tile n=3072"); }
            { auto b = base_ra; b.n = 4096 + 64; expect_reject(b, "n not multiple of 128 (4160)"); }
            { auto b = base_ra; b.n = 8256; expect_reject(b, "n not multiple of 128 (8256)"); }
            { auto b = base_ra; b.out_inj = nullptr; expect_reject(b, "null out_inj"); }
            { auto b = base_ra; b.out_inj = d_inj_cand + 1; expect_reject(b, "unaligned out_inj"); }
            { auto b = base_ra; b.r_bf16 = nullptr; expect_reject(b, "null r_bf16"); }
            { auto b = base_ra; b.q8_act_out = nullptr; expect_reject(b, "null q8_act_out"); }
            { auto b = base_ra; b.q8_act_out = d_q8_out_cand + 4; expect_reject(b, "unaligned q8_act_out"); }
            { auto b = base_ra; b.r_f32_init = d_r_f32; expect_reject(b, "both r_f32_init and block_out set"); }
            { auto b = base_ra; b.prev_inj = nullptr; expect_reject(b, "block_out without prev_inj"); }
            { auto b = base_ra; b.mixed_mode = 1; b.out_mixed = nullptr; expect_reject(b, "mixed_mode=1 null out_mixed"); }
            { auto b = base_ra; b.w_down_inject_planes = d_wup_planes; expect_reject(b, "unknown weight key"); }

            // Atomic rollback when ws_tma_i8_enabled() is turned OFF
            prefill_q8::q8_tma_bk64_override(0);
            expect_reject(base_ra, "ws_tma_i8 disabled via q8_tma_bk64_override(0)");
            prefill_q8::q8_tma_bk64_override(1);

            prefill_q8::q8_tc_override(0);
            expect_reject(base_ra, "ws_tma_i8 disabled via q8_tc_override(0)");
            prefill_q8::q8_tc_override(1);

            std::printf("PASS: A1v2 fail-closed guards (18 negative cases + positive 4K/2K/4224 + ws_tma_i8 rollback)\n");
        }
    }

    prefill_q8::q8_prefill_grp_override(-1);
    prefill_q8::q8_tma_bk64_override(-1);
    prefill_q8::q8_tc_override(-1);

    cudaFree(d_wdi_planes); cudaFree(d_wdi_q8_0); cudaFree(d_wup_planes); cudaFree(d_wup_bf16);
    cudaFree(d_wdi_sc_t); cudaFree(d_wnorm);
    cudaFree(d_r_f32); cudaFree(d_bo_f32); cudaFree(d_bo_bf16); cudaFree(d_pinj);
    cudaFree(d_r_base); cudaFree(d_r_cand); cudaFree(d_inv_base); cudaFree(d_inv_cand);
    cudaFree(d_inj_base); cudaFree(d_inj_cand); cudaFree(d_lo_inj); cudaFree(d_lo);
    cudaFree(d_lob_base); cudaFree(d_lob_tile); cudaFree(d_mix_base); cudaFree(d_mix_cand);
    cudaFree(d_q8_hc); cudaFree(d_q8_out_base); cudaFree(d_q8_out_cand);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("[SKIP] No CUDA device available\n");
        return 77;
    }
    int major = 0, minor = 0;
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "cc major");
    ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), "cc minor");
    if (major < 8) {
        std::printf("[SKIP] Requires SM 8.0+ (found SM %d.%d)\n", major, minor);
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261230u);

    // Part 1: A3-norm runs on ALL sm_80+ GPUs (incl. sm_89 and sm_120)
    test_a3_gdn_out_norm(rng, st);

    // Part 2: A1v2 runs full parity on sm_120+, verifies fail-closed & skips cleanly on < sm_120
    if (GrPrefillSm120Cache::device_supported()) {
        test_a1v2_sm120(rng, st);
    } else {
        test_a1v2_non_sm120_fail_closed(st);
    }

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("ALL PASS: poly_qwen4_gr_prefill_sm120_test\n");
    return 0;
}
