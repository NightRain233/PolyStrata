// src/poly/dflash2_poly_test.cu - standalone unit test, PyTorch parity checker, and latency bench for DFlash2Drafter.
//
// Modes:
//   1. No arguments (CTest): runs self-contained synthetic CPU-reference parity + bounds-check tests (returns 77 if no GPU).
//   2. --model-dir DIR [--gguf MODEL.gguf] [--quant bf16|q8_0|q4_0|all] [--cb-q4] [--draft-vocab N]
//      [--parity-in CASE.bin] [--ctx-len 512] [--n-new 4] [--iters 200]
//      Loads a real DFlash2 directory (e.g. RadixArk/Qwen4-35B-A3B-Dflash2), checks parity against a PyTorch/NumPy case
//      file if provided, and benchmarks graph-captured draft latency (ms/round).
#include "dflash2_poly.hpp"
#include "batch_leviathan_ctx.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "batch_df2_policy.hpp"
#endif
#include "draft_head_q4.hpp"
#include "runtime.hpp"
#include "gguf_types.hpp"

#include "strata/kernels/native_mmvq.hpp"
#if defined(STRATA_GPU_METAL)
#include "draft_head_screen.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#endif

#include <cuda_runtime.h>
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include "cuda_hw_topo.hpp"
#include "df2_q4_sm120.cuh"
#include "df2_sm120_ng.cuh"
#include "poly_pdl.hpp"
#include "strata/kernels/pdl.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using strata::poly::DFlash2Drafter;
using Clock = std::chrono::steady_clock;

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Deterministic PRNG for synthetic fixtures
struct Rng {
    uint64_t s = 0x123456789abcdef0ull;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float) ((next() >> 40) * (1.0 / 16777216.0));
    }
};

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old_val;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old_val = cur;
        }
        set_env_var(k, v);
    }
    ~ScopedEnv() { set_env_var(key.c_str(), had ? old_val.c_str() : nullptr); }
};

// Write a minimal safetensors file from named BF16 tensors
struct StTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> bf16;
};

void write_safetensors(const std::string& path, const std::vector<StTensor>& list) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        const auto& t = list[i];
        const uint64_t bytes = (uint64_t) t.bf16.size() * 2u;
        if (i) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
    const uint64_t hlen = (uint64_t) hs.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hs.data(), (std::streamsize) hs.size());
    for (const auto& t : list)
        f.write(reinterpret_cast<const char*>(t.bf16.data()), (std::streamsize) (t.bf16.size() * 2u));
}

// ============================================================================
// Pure CPU FP64/FP32 Reference Implementation of DFlash2
// ============================================================================

struct CpuRef {
    int N = 512, L = 2, NH = 8, NKV = 2, HD = 128, I = 512, V = 64, B = 8;
    int win = 2048, ks = 2, grp = 16, rank = 256, topk = 16, mask_id = 63;
    bool is_causal = true;
    float theta = 10000000.0f, eps = 1e-6f;
    std::vector<int> taps{1, 3};

    std::unordered_map<std::string, std::vector<float>> w;
    std::vector<float> embed;   // [V][N]
    std::vector<float> head;    // [V][N]

    static void rms(const float* x, const float* g, float* y, int rows, int d, float eps) {
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int i = 0; i < d; ++i) ss += (double) x[r * d + i] * x[r * d + i];
            const float sc = 1.0f / std::sqrt((float) (ss / d) + eps);
            for (int i = 0; i < d; ++i) y[r * d + i] = x[r * d + i] * sc * g[i];
        }
    }

    static void matmul(const float* x, const std::vector<float>& W, float* y, int rows, int n_in, int n_out) {
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                double s = 0.0;
                const float* wr = W.data() + (size_t) o * n_in;
                const float* xr = x + (size_t) r * n_in;
                for (int k = 0; k < n_in; ++k) s += (double) wr[k] * xr[k];
                y[(size_t) r * n_out + o] = (float) s;
            }
        }
    }

    void rope_inplace(float* x, int rows, int heads, const std::vector<int>& pos) const {
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < heads; ++h) {
                float* v = x + ((size_t) r * heads + h) * HD;
                for (int i = 0; i < HD / 2; ++i) {
                    const double inv = std::pow((double) theta, -(double) (2 * i) / (double) HD);
                    const double ang = (double) pos[r] * inv;
                    const float c = (float) std::cos(ang), s = (float) std::sin(ang);
                    const float a = v[i], b = v[i + HD / 2];
                    v[i] = a * c - b * s;
                    v[i + HD / 2] = b * c + a * s;
                }
            }
        }
    }

    void conv(const float* x, const float* dyn, int dyn_stride, const float* base, int side, const float* resid,
              float* out, int rows) const {
        const int groups = N / grp;
        const int dyn_off = side * ks * groups;
        const float* bside = base + side * ks * N;
        for (int b = 0; b < rows; ++b) {
            for (int c = 0; c < N; ++c) {
                double acc = resid ? resid[b * N + c] : 0.0;
                for (int o = 0; o < ks; ++o) {
                    if (b - o < 0) continue;
                    const float k = bside[o * N + c] + dyn[b * dyn_stride + dyn_off + o * groups + c / grp];
                    acc += (double) k * x[(b - o) * N + c];
                }
                out[b * N + c] = (float) acc;
            }
        }
    }

    void run(const std::vector<float>& ctx_taps, int n_ctx, int anchor,
             std::vector<float>& fn_out, std::vector<int32_t>& drafts_out, std::vector<float>& probs_out) const {
        const int tap_n = (int) taps.size() * N;
        const int HQ = NH * HD, KV = NKV * HD;
        const int dyn_stride = 2 * ks * (N / grp);

        // Context K, V for positions 0..n_ctx-1
        std::vector<float> fcy(n_ctx * N), hctx(n_ctx * N);
        matmul(ctx_taps.data(), w.at("fc.weight"), fcy.data(), n_ctx, tap_n, N);
        rms(fcy.data(), w.at("hidden_norm.weight").data(), hctx.data(), n_ctx, N, eps);
        std::vector<int> cpos(n_ctx);
        std::iota(cpos.begin(), cpos.end(), 0);
        std::vector<std::vector<float>> Kc(L), Vc(L);
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".self_attn.";
            Kc[l].resize(n_ctx * KV);
            Vc[l].resize(n_ctx * KV);
            matmul(hctx.data(), w.at(p + "k_proj.weight"), Kc[l].data(), n_ctx, N, KV);
            matmul(hctx.data(), w.at(p + "v_proj.weight"), Vc[l].data(), n_ctx, N, KV);
            rms(Kc[l].data(), w.at(p + "k_norm.weight").data(), Kc[l].data(), n_ctx * NKV, HD, eps);
            rope_inplace(Kc[l].data(), n_ctx, NKV, cpos);
        }

        // Block rows
        const int s = n_ctx;
        std::vector<float> h(B * N);
        std::memcpy(h.data(), embed.data() + (size_t) anchor * N, N * sizeof(float));
        for (int b = 1; b < B; ++b)
            std::memcpy(h.data() + (size_t) b * N, embed.data() + (size_t) mask_id * N, N * sizeof(float));
        std::vector<int> bpos(B);
        for (int b = 0; b < B; ++b) bpos[b] = s + b;

        const int lo = std::max(0, s - win + 1);
        const int c_len = s - lo;
        const int nkeys = c_len + B;
        const int gqa = NH / NKV;

        std::vector<float> xn(B * N), xc(B * N), dyn(B * dyn_stride);
        std::vector<float> q(B * HQ), k(B * KV), v(B * KV), ao(B * HQ), o(B * N);
        std::vector<float> gate(B * I), up(B * I), swi(B * I), mlp(B * N);

        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            rms(h.data(), w.at(p + "input_layernorm.weight").data(), xn.data(), B, N, eps);
            matmul(xn.data(), w.at(p + "attention_conv.kernel_projection.weight"), dyn.data(), B, N, dyn_stride);
            conv(xn.data(), dyn.data(), dyn_stride, w.at(p + "attention_conv.base_kernel").data(), 0, nullptr, xc.data(), B);
            matmul(xc.data(), w.at(p + "self_attn.q_proj.weight"), q.data(), B, N, HQ);
            matmul(xc.data(), w.at(p + "self_attn.k_proj.weight"), k.data(), B, N, KV);
            matmul(xc.data(), w.at(p + "self_attn.v_proj.weight"), v.data(), B, N, KV);
            rms(q.data(), w.at(p + "self_attn.q_norm.weight").data(), q.data(), B * NH, HD, eps);
            rms(k.data(), w.at(p + "self_attn.k_norm.weight").data(), k.data(), B * NKV, HD, eps);
            rope_inplace(q.data(), B, NH, bpos);
            rope_inplace(k.data(), B, NKV, bpos);

            // Attention
            const float scale = 1.0f / std::sqrt((float) HD);
            for (int r = 0; r < B; ++r) {
                for (int qh = 0; qh < NH; ++qh) {
                    const int kvh = qh / gqa;
                    const float* qr = q.data() + ((size_t) r * NH + qh) * HD;
                    std::vector<double> sc(nkeys, -1e300);
                    double mx = -1e300;
                    for (int ki = 0; ki < nkeys; ++ki) {
                        bool ok = true;
                        const float* kr = nullptr;
                        if (ki < c_len) {
                            const int kpos = lo + ki;
                            ok = (s + r) - kpos < win;
                            kr = Kc[l].data() + ((size_t) kpos * NKV + kvh) * HD;
                        } else {
                            const int bj = ki - c_len;
                            if (is_causal && bj > r) ok = false;
                            kr = k.data() + ((size_t) bj * NKV + kvh) * HD;
                        }
                        if (!ok) continue;
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d) dot += (double) qr[d] * kr[d];
                        sc[ki] = dot * scale;
                        mx = std::max(mx, sc[ki]);
                    }
                    double sum = 0.0;
                    for (int ki = 0; ki < nkeys; ++ki) {
                        if (sc[ki] > -1e200) {
                            sc[ki] = std::exp(sc[ki] - mx);
                            sum += sc[ki];
                        } else {
                            sc[ki] = 0.0;
                        }
                    }
                    float* dst = ao.data() + ((size_t) r * NH + qh) * HD;
                    for (int d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (int ki = 0; ki < nkeys; ++ki) {
                            if (sc[ki] == 0.0) continue;
                            const float* vr = (ki < c_len) ? (Vc[l].data() + ((size_t) (lo + ki) * NKV + kvh) * HD)
                                                           : (v.data() + ((size_t) (ki - c_len) * NKV + kvh) * HD);
                            acc += sc[ki] * vr[d];
                        }
                        dst[d] = (float) (acc / sum);
                    }
                }
            }
            matmul(ao.data(), w.at(p + "self_attn.o_proj.weight"), o.data(), B, HQ, N);
            conv(o.data(), dyn.data(), dyn_stride, w.at(p + "attention_conv.base_kernel").data(), 1, h.data(), h.data(), B);

            rms(h.data(), w.at(p + "post_attention_layernorm.weight").data(), xn.data(), B, N, eps);
            matmul(xn.data(), w.at(p + "mlp_conv.kernel_projection.weight"), dyn.data(), B, N, dyn_stride);
            conv(xn.data(), dyn.data(), dyn_stride, w.at(p + "mlp_conv.base_kernel").data(), 0, nullptr, xc.data(), B);
            matmul(xc.data(), w.at(p + "mlp.gate_proj.weight"), gate.data(), B, N, I);
            matmul(xc.data(), w.at(p + "mlp.up_proj.weight"), up.data(), B, N, I);
            for (int idx = 0; idx < B * I; ++idx) {
                const float g = gate[idx];
                swi[idx] = g / (1.0f + std::exp(-g)) * up[idx];
            }
            matmul(swi.data(), w.at(p + "mlp.down_proj.weight"), mlp.data(), B, I, N);
            conv(mlp.data(), dyn.data(), dyn_stride, w.at(p + "mlp_conv.base_kernel").data(), 1, h.data(), h.data(), B);
        }

        fn_out.resize(B * N);
        rms(h.data(), w.at("norm.weight").data(), fn_out.data(), B, N, eps);

        const int nd = B - 1;
        std::vector<float> logits(nd * V), hp(nd * rank);
        matmul(fn_out.data() + N, head, logits.data(), nd, N, V);
        matmul(fn_out.data() + N, w.at("candidate_selector.hidden_projection.weight"), hp.data(), nd, N, rank);

        const auto& pred_cb = w.at("candidate_selector.predecessor_codebook");
        const auto& succ_cb = w.at("candidate_selector.successor_codebook");
        drafts_out.resize(nd);
        probs_out.resize(nd);
        int prev = anchor;
        for (int i = 0; i < nd; ++i) {
            std::vector<int> idx(V);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int b) {
                const float va = logits[i * V + a], vb = logits[i * V + b];
                return va != vb ? va > vb : a < b;
            });
            std::vector<float> sc(topk);
            int best = 0;
            for (int j = 0; j < topk; ++j) {
                const int cand = idx[j];
                double dot = 0.0;
                for (int r = 0; r < rank; ++r)
                    dot += (double) succ_cb[cand * rank + r] * (double) pred_cb[prev * rank + r] * hp[i * rank + r];
                sc[j] = logits[i * V + cand] + (float) dot;
                if (sc[j] > sc[best] || (sc[j] == sc[best] && cand < idx[best])) best = j;
            }
            double z = 0.0;
            for (int j = 0; j < topk; ++j) z += std::exp((double) (sc[j] - sc[best]));
            drafts_out[i] = idx[best];
            probs_out[i] = (float) (1.0 / z);
            prev = idx[best];
        }
    }
};

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
__global__ void df2_q4_pdl_prod_kernel(const int8_t* __restrict__ sx, int8_t* __restrict__ dx, size_t nx,
                                       const float* __restrict__ sd, float* __restrict__ dd, size_t nd) {
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = tid; i < nx; i += stride) dx[i] = sx[i];
    for (size_t i = tid; i < nd; i += stride) dd[i] = sd[i];
    strata::poly::poly_pdl_trigger();
}

__global__ void df2_q4_pdl_cons_kernel(const float* __restrict__ y, float* __restrict__ out, size_t n) {
    strata::poly::poly_pdl_wait();
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = tid; i < n; i += stride) out[i] = y[i];
}
#endif

bool run_synthetic_suite() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "poly_dflash2_test: no GPU available (skipping)\n");
        std::exit(77);
    }

    namespace fs = std::filesystem;
    const fs::path tmpdir = fs::temp_directory_path() / "poly_dflash2_synth_test";
    fs::create_directories(tmpdir);

    auto run_case = [&](bool is_causal) -> bool {
        CpuRef ref;
        ref.is_causal = is_causal;
        Rng rng(is_causal ? 101 : 202);
        std::vector<StTensor> tensors;

        auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            StTensor t{name, shape, std::vector<uint16_t>((size_t) n)};
            std::vector<float> wf((size_t) n);
            for (int64_t i = 0; i < n; ++i) {
                const float v = bias + rng.uniform(-scale, scale);
                t.bf16[(size_t) i] = f32_to_bf16(v);
                wf[(size_t) i] = bf16_to_f32(t.bf16[(size_t) i]);
            }
            ref.w[name] = std::move(wf);
            tensors.push_back(std::move(t));
        };

        const int N = ref.N, I = ref.I, HQ = ref.NH * ref.HD, KV = ref.NKV * ref.HD;
        const int TAP_N = (int) ref.taps.size() * N;
        const int DYN_R = 2 * ref.ks * (N / ref.grp);

        add_t("fc.weight", {N, TAP_N}, 0.05f);
        add_t("hidden_norm.weight", {N}, 0.1f, 1.0f);
        add_t("norm.weight", {N}, 0.1f, 1.0f);
        add_t("candidate_selector.hidden_projection.weight", {ref.rank, N}, 0.05f);
        add_t("candidate_selector.predecessor_codebook", {ref.V, ref.rank}, 0.1f);
        add_t("candidate_selector.successor_codebook", {ref.V, ref.rank}, 0.1f);

        for (int l = 0; l < ref.L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            add_t(p + "input_layernorm.weight", {N}, 0.1f, 1.0f);
            add_t(p + "post_attention_layernorm.weight", {N}, 0.1f, 1.0f);
            add_t(p + "self_attn.q_norm.weight", {ref.HD}, 0.1f, 1.0f);
            add_t(p + "self_attn.k_norm.weight", {ref.HD}, 0.1f, 1.0f);
            add_t(p + "attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
            add_t(p + "mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
            add_t(p + "attention_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
            add_t(p + "mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
            add_t(p + "self_attn.q_proj.weight", {HQ, N}, 0.05f);
            add_t(p + "self_attn.k_proj.weight", {KV, N}, 0.05f);
            add_t(p + "self_attn.v_proj.weight", {KV, N}, 0.05f);
            add_t(p + "self_attn.o_proj.weight", {N, HQ}, 0.05f);
            add_t(p + "mlp.gate_proj.weight", {I, N}, 0.05f);
            add_t(p + "mlp.up_proj.weight", {I, N}, 0.05f);
            add_t(p + "mlp.down_proj.weight", {N, I}, 0.05f);
        }

        write_safetensors((tmpdir / "model.safetensors").string(), tensors);
        {
            std::ofstream cf(tmpdir / "config.json");
            cf << "{\n"
               << "  \"hidden_size\": " << N << ",\n"
               << "  \"vocab_size\": " << ref.V << ",\n"
               << "  \"draft_vocab_size\": " << ref.V << ",\n"
               << "  \"num_hidden_layers\": " << ref.L << ",\n"
               << "  \"intermediate_size\": " << I << ",\n"
               << "  \"rms_norm_eps\": 1e-6,\n"
               << "  \"num_attention_heads\": " << ref.NH << ",\n"
               << "  \"num_key_value_heads\": " << ref.NKV << ",\n"
               << "  \"head_dim\": " << ref.HD << ",\n"
               << "  \"is_causal\": " << (is_causal ? "true" : "false") << ",\n"
               << "  \"sliding_window\": " << ref.win << ",\n"
               << "  \"use_sliding_window\": true,\n"
               << "  \"rope_theta\": " << ref.theta << ",\n"
               << "  \"block_size\": " << ref.B << ",\n"
               << "  \"dflash_config\": {\n"
               << "    \"block_size\": " << ref.B << ",\n"
               << "    \"target_layer_ids\": [1, 3],\n"
               << "    \"mask_token_id\": " << ref.mask_id << ",\n"
               << "    \"conv_kernel_size\": 2,\n"
               << "    \"conv_group_size\": 16,\n"
               << "    \"selector_rank\": 256,\n"
               << "    \"selector_top_k\": 16,\n"
               << "    \"output_multiplier\": 1.0,\n"
               << "    \"final_logit_softcapping\": null\n"
               << "  }\n"
               << "}\n";
        }

        // 1. Strict tap bounds test: target_n_layer = 3 MUST REJECT tap=3!
        {
            DFlash2Drafter bad;
            std::string err;
            DFlash2Drafter::LoadOptions opt;
            opt.target_n_layer = 3;
            if (bad.load(tmpdir.string(), 0, err, opt)) {
                std::fprintf(stderr, "FAIL: expected tap bounds rejection when target_n_layer=3\n");
                return false;
            }
            std::fprintf(stderr, "[PASS] tap bounds rejection (target_n_layer=3): %s\n", err.c_str());
        }

        // 1b. P2-3: Duplicate target_layer_ids MUST be rejected by validate_taps() / load().
        if (is_causal) {
            const fs::path dupdir = tmpdir / "dup_taps";
            fs::create_directories(dupdir);
            fs::copy_file(tmpdir / "model.safetensors", dupdir / "model.safetensors",
                          fs::copy_options::overwrite_existing);
            {
                std::ofstream cf(dupdir / "config.json");
                cf << "{\n"
                   << "  \"hidden_size\": " << N << ",\n"
                   << "  \"vocab_size\": " << ref.V << ",\n"
                   << "  \"draft_vocab_size\": " << ref.V << ",\n"
                   << "  \"num_hidden_layers\": " << ref.L << ",\n"
                   << "  \"intermediate_size\": " << I << ",\n"
                   << "  \"rms_norm_eps\": 1e-6,\n"
                   << "  \"num_attention_heads\": " << ref.NH << ",\n"
                   << "  \"num_key_value_heads\": " << ref.NKV << ",\n"
                   << "  \"head_dim\": " << ref.HD << ",\n"
                   << "  \"is_causal\": true,\n"
                   << "  \"sliding_window\": " << ref.win << ",\n"
                   << "  \"use_sliding_window\": true,\n"
                   << "  \"rope_theta\": " << ref.theta << ",\n"
                   << "  \"block_size\": " << ref.B << ",\n"
                   << "  \"dflash_config\": {\n"
                   << "    \"block_size\": " << ref.B << ",\n"
                   << "    \"target_layer_ids\": [1, 1],\n"
                   << "    \"mask_token_id\": " << ref.mask_id << ",\n"
                   << "    \"conv_kernel_size\": 2,\n"
                   << "    \"conv_group_size\": 16,\n"
                   << "    \"selector_rank\": 256,\n"
                   << "    \"selector_top_k\": 16,\n"
                   << "    \"output_multiplier\": 1.0,\n"
                   << "    \"final_logit_softcapping\": null\n"
                   << "  }\n"
                   << "}\n";
            }
            DFlash2Drafter bad;
            std::string err;
            DFlash2Drafter::LoadOptions opt;
            opt.target_n_layer = 4;
            if (bad.load(dupdir.string(), 0, err, opt)) {
                std::fprintf(stderr, "FAIL: expected duplicate target_layer_ids [1, 1] rejection\n");
                return false;
            }
            std::fprintf(stderr, "[PASS] duplicate tap rejection ([1, 1]): %s\n", err.c_str());
        }

        // 1c. P2-3: use_sliding_window=false MUST reject pos0 + n > kRing / s > kRing.
        if (is_causal) {
            const fs::path noswdir = tmpdir / "no_sw";
            fs::create_directories(noswdir);
            fs::copy_file(tmpdir / "model.safetensors", noswdir / "model.safetensors",
                          fs::copy_options::overwrite_existing);
            {
                std::ofstream cf(noswdir / "config.json");
                cf << "{\n"
                   << "  \"hidden_size\": " << N << ",\n"
                   << "  \"vocab_size\": " << ref.V << ",\n"
                   << "  \"draft_vocab_size\": " << ref.V << ",\n"
                   << "  \"num_hidden_layers\": " << ref.L << ",\n"
                   << "  \"intermediate_size\": " << I << ",\n"
                   << "  \"rms_norm_eps\": 1e-6,\n"
                   << "  \"num_attention_heads\": " << ref.NH << ",\n"
                   << "  \"num_key_value_heads\": " << ref.NKV << ",\n"
                   << "  \"head_dim\": " << ref.HD << ",\n"
                   << "  \"is_causal\": true,\n"
                   << "  \"sliding_window\": " << ref.win << ",\n"
                   << "  \"use_sliding_window\": false,\n"
                   << "  \"rope_theta\": " << ref.theta << ",\n"
                   << "  \"block_size\": " << ref.B << ",\n"
                   << "  \"dflash_config\": {\n"
                   << "    \"block_size\": " << ref.B << ",\n"
                   << "    \"target_layer_ids\": [1, 3],\n"
                   << "    \"mask_token_id\": " << ref.mask_id << ",\n"
                   << "    \"conv_kernel_size\": 2,\n"
                   << "    \"conv_group_size\": 16,\n"
                   << "    \"selector_rank\": 256,\n"
                   << "    \"selector_top_k\": 16,\n"
                   << "    \"output_multiplier\": 1.0,\n"
                   << "    \"final_logit_softcapping\": null\n"
                   << "  }\n"
                   << "}\n";
            }
            DFlash2Drafter nosw;
            std::string err;
            DFlash2Drafter::LoadOptions opt;
            opt.target_n_layer = 4;
            opt.quant = DFlash2Drafter::WeightQuant::kBF16;
            if (!nosw.load(noswdir.string(), 0, err, opt)) {
                std::fprintf(stderr, "FAIL: no_sw load failed: %s\n", err.c_str());
                return false;
            }
            if (nosw.context(nosw.landing(), 1, DFlash2Drafter::kRing, err)) {
                std::fprintf(stderr, "FAIL: expected context() rejection when use_sliding_window=false and pos0+n > kRing\n");
                return false;
            }
            std::fprintf(stderr, "[PASS] non-sliding-window context() ring bound check: %s\n", err.c_str());
            if (nosw.context_async(nosw.landing(), 1, DFlash2Drafter::kRing, err)) {
                std::fprintf(stderr, "FAIL: expected context_async() rejection when use_sliding_window=false and pos0+n > kRing\n");
                return false;
            }
            std::fprintf(stderr, "[PASS] non-sliding-window context_async() ring bound check: %s\n", err.c_str());
            if (!nosw.bind_host_embed([&](int32_t, float* out) { std::memset(out, 0, (size_t) N * sizeof(float)); }, err)) {
                std::fprintf(stderr, "FAIL: no_sw bind_host_embed: %s\n", err.c_str());
                return false;
            }
            float* d_dummy_head = nullptr;
            cudaMalloc(&d_dummy_head, (size_t) ref.V * (size_t) N * sizeof(float));
            cudaMemset(d_dummy_head, 0, (size_t) ref.V * (size_t) N * sizeof(float));
            bool ok_head = nosw.bind_head(d_dummy_head, 0u, ref.V, {}, err);
            int32_t dt[7] = {};
            float dp[7] = {};
            bool rej_draft = ok_head && !nosw.draft(nosw.landing(), 1, DFlash2Drafter::kRing, 0, dt, dp, err);
            cudaFree(d_dummy_head);
            if (!ok_head || !rej_draft) {
                std::fprintf(stderr, "FAIL: expected draft() rejection when use_sliding_window=false and s > kRing\n");
                return false;
            }
            std::fprintf(stderr, "[PASS] non-sliding-window draft() ring bound check: %s\n", err.c_str());
        }

        // Create synthetic target embed & head (F32 on device)
        ref.embed.resize((size_t) ref.V * N);
        ref.head.resize((size_t) ref.V * N);
        for (float& x : ref.embed) x = rng.uniform(-0.3f, 0.3f);
        for (float& x : ref.head) x = rng.uniform(-0.3f, 0.3f);
        float *d_emb = nullptr, *d_head = nullptr;
        cudaMalloc(&d_emb, ref.embed.size() * 4);
        cudaMalloc(&d_head, ref.head.size() * 4);
        cudaMemcpy(d_emb, ref.embed.data(), ref.embed.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_head, ref.head.data(), ref.head.size() * 4, cudaMemcpyHostToDevice);

        // Build 12 context rows (8 ingested via context(), 4 via draft() n_new=4)
        const int n_pre = 8, n_new = 4, n_tot = n_pre + n_new;
        std::vector<float> taps((size_t) n_tot * TAP_N);
        for (float& x : taps) x = rng.uniform(-0.4f, 0.4f);
        float* d_taps = nullptr;
        cudaMalloc(&d_taps, taps.size() * 4);
        cudaMemcpy(d_taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice);

        const int anchor = 5;
        std::vector<float> ref_fn, ref_probs;
        std::vector<int32_t> ref_drafts;
        ref.run(taps, n_tot, anchor, ref_fn, ref_drafts, ref_probs);

        // Test all 3 weight formats: BF16, Q8_0, Q4_0
        const DFlash2Drafter::WeightQuant modes[3] = {
            DFlash2Drafter::WeightQuant::kBF16,
            DFlash2Drafter::WeightQuant::kQ8_0,
            DFlash2Drafter::WeightQuant::kQ4_0,
        };
        for (auto qmode : modes) {
            DFlash2Drafter df;
            std::string err;
            DFlash2Drafter::LoadOptions opt;
            opt.quant = qmode;
            opt.target_n_layer = 4;
            opt.target_n_embd = N;
            opt.target_n_vocab = ref.V;
            if (!df.load(tmpdir.string(), 0, err, opt)) {
                std::fprintf(stderr, "FAIL load(%s): %s\n", is_causal ? "causal" : "noncausal", err.c_str());
                return false;
            }
            if (!df.bind_device_embed(d_emb, 0u, ref.V, err) ||
                !df.bind_head(d_head, 0u, ref.V, {}, err)) {
                std::fprintf(stderr, "FAIL bind: %s\n", err.c_str());
                return false;
            }
            if (!df.context(d_taps, n_pre, 0, err)) {
                std::fprintf(stderr, "FAIL context: %s\n", err.c_str());
                return false;
            }
            cudaMemcpy(df.landing(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4,
                       cudaMemcpyHostToDevice);

            // Graph mode
            int32_t g_tok[7] = {};
            float g_prob[7] = {};
            if (!df.draft(df.landing(), n_new, n_pre, anchor, g_tok, g_prob, err)) {
                std::fprintf(stderr, "FAIL draft(graph): %s\n", err.c_str());
                return false;
            }
            std::vector<float> gpu_fn;
            if (!df.debug_final_hidden(gpu_fn, err)) return false;

            // Compare against CPU ref
            double max_diff = 0.0, mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < ref_fn.size(); ++i) {
                const double a = gpu_fn[i], b = ref_fn[i];
                max_diff = std::max(max_diff, std::fabs(a - b));
                mse += (a - b) * (a - b);
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            const double rmse = std::sqrt(mse / (double) ref_fn.size());
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            int match = 0;
            for (int i = 0; i < 7; ++i)
                if (g_tok[i] == ref_drafts[i]) ++match;

            // Verify non-graph matches graph bitwise on same state
            df.reset();
            df.set_graphs_enabled(false);
            if (!df.context(d_taps, n_pre, 0, err)) return false;
            int32_t ng_tok[7] = {};
            float ng_prob[7] = {};
            if (!df.draft(df.landing(), n_new, n_pre, anchor, ng_tok, ng_prob, err)) return false;
            std::vector<float> ng_fn;
            if (!df.debug_final_hidden(ng_fn, err)) return false;
            bool bit_exact = (std::memcmp(ng_fn.data(), gpu_fn.data(), gpu_fn.size() * 4) == 0);
            for (int i = 0; i < 7; ++i) bit_exact = bit_exact && (g_tok[i] == ng_tok[i]);

            std::fprintf(stderr, "[%s %-4s] cos=%.6f rmse=%.6f max_diff=%.6f token_match=%d/7 graph_eq_nongraph=%s\n",
                         is_causal ? "causal   " : "noncausal", df.weight_quant_name(), cos_sim, rmse, max_diff, match,
                         bit_exact ? "YES" : "NO");

            if (!bit_exact) {
                std::fprintf(stderr, "FAIL: graph vs non-graph mismatch!\n");
                return false;
            }
            const double rmse_lim = (qmode == DFlash2Drafter::WeightQuant::kBF16) ? 1e-2
                                    : (qmode == DFlash2Drafter::WeightQuant::kQ8_0) ? 5e-2
                                                                                    : 3.5e-1;
            const double cos_lim = (qmode == DFlash2Drafter::WeightQuant::kBF16) ? 0.999
                                   : (qmode == DFlash2Drafter::WeightQuant::kQ8_0) ? 0.995
                                                                                   : 0.950;
            if (rmse > rmse_lim || cos_sim < cos_lim) {
                std::fprintf(stderr, "FAIL: rmse %.6f (lim %.6f) or cos %.6f (lim %.6f)\n", rmse, rmse_lim, cos_sim,
                             cos_lim);
                return false;
            }
            if (qmode == DFlash2Drafter::WeightQuant::kBF16 && match != 7) {
                std::fprintf(stderr, "FAIL: expected 7/7 token match for %s (got %d/7)\n", df.weight_quant_name(),
                             match);
                return false;
            }

            // Also verify host_embed path matches device_embed path identically for BF16!
            if (qmode == DFlash2Drafter::WeightQuant::kBF16) {
                df.reset();
                if (!df.bind_host_embed(
                        [&](int32_t tok, float* out) {
                            std::memcpy(out, ref.embed.data() + (size_t) tok * N, N * sizeof(float));
                        },
                        err)) {
                    std::fprintf(stderr, "FAIL bind_host_embed: %s\n", err.c_str());
                    return false;
                }
                df.set_graphs_enabled(true);
                if (!df.context(d_taps, n_pre, 0, err)) return false;
                int32_t h_tok[7] = {};
                float h_prob[7] = {};
                if (!df.draft(df.landing(), n_new, n_pre, anchor, h_tok, h_prob, err)) return false;
                std::vector<float> h_fn;
                df.debug_final_hidden(h_fn, err);
                if (std::memcmp(h_fn.data(), gpu_fn.data(), gpu_fn.size() * 4) != 0) {
                    std::fprintf(stderr, "FAIL: bind_host_embed != bind_device_embed\n");
                    return false;
                }
            }
        }

        // Test non-contiguous curated draft_vocab remapping (high-ID tokens past prefix half) and opt-in Q4_0 draft head
        if (is_causal) {
            // Plant 7 distinct high-ID winning tokens in the upper half of ref.V (simulating 99K-151K+ CJK IDs)
            const int32_t hi_base = ref.V - 40;
            std::vector<int32_t> planted_hi(7);
            std::vector<float> planted_head = ref.head;
            for (int r = 0; r < 7; ++r) {
                planted_hi[(size_t) r] = hi_base + r * 5;
                const float* hrow = ref_fn.data() + (size_t) (r + 1) * N;
                float* wrow = planted_head.data() + (size_t) planted_hi[(size_t) r] * N;
                for (int i = 0; i < N; ++i) wrow[i] = hrow[i] * 8.0f;
            }
            float* d_phead = nullptr;
            cudaMalloc(&d_phead, planted_head.size() * sizeof(float));
            cudaMemcpy(d_phead, planted_head.data(), planted_head.size() * sizeof(float), cudaMemcpyHostToDevice);

            // Non-contiguous curated vocab: low IDs [0..63] + upper-half IDs including all 7 planted_hi (missing middle!)
            std::vector<int32_t> curated;
            for (int32_t id = 0; id < 64; ++id) curated.push_back(id);
            for (int32_t id = ref.V - 64; id < ref.V; ++id) curated.push_back(id);

            auto check_curated_arm = [&](bool head_q4, const char* label, uint64_t& out_vram) -> bool {
                DFlash2Drafter df;
                std::string err;
                DFlash2Drafter::LoadOptions opt;
                opt.quant = DFlash2Drafter::WeightQuant::kBF16;
                opt.head_q4 = head_q4;
                opt.target_n_layer = 4;
                opt.target_n_embd = N;
                opt.target_n_vocab = ref.V;
                if (!df.load(tmpdir.string(), 0, err, opt)) {
                    std::fprintf(stderr, "FAIL %s load: %s\n", label, err.c_str());
                    return false;
                }
                if (!df.bind_device_embed(d_emb, 0u, ref.V, err) ||
                    !df.bind_head(d_phead, 0u, ref.V, curated, err)) {
                    std::fprintf(stderr, "FAIL %s bind: %s\n", label, err.c_str());
                    return false;
                }
                out_vram = df.vram_bytes();
                if (!df.context(d_taps, n_pre, 0, err)) {
                    std::fprintf(stderr, "FAIL %s context: %s\n", label, err.c_str());
                    return false;
                }
                cudaMemcpy(df.landing(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4,
                           cudaMemcpyHostToDevice);
                int32_t gt[7] = {}, ngt[7] = {};
                float gp[7] = {}, ngp[7] = {};
                if (!df.draft(df.landing(), n_new, n_pre, anchor, gt, gp, err)) {
                    std::fprintf(stderr, "FAIL %s draft(graph): %s\n", label, err.c_str());
                    return false;
                }
                df.reset();
                df.set_graphs_enabled(false);
                if (!df.context(d_taps, n_pre, 0, err) ||
                    !df.draft(df.landing(), n_new, n_pre, anchor, ngt, ngp, err)) {
                    std::fprintf(stderr, "FAIL %s draft(non-graph): %s\n", label, err.c_str());
                    return false;
                }
                for (int i = 0; i < 7; ++i) {
                    if (gt[i] != planted_hi[(size_t) i] || gt[i] != ngt[i]) {
                        std::fprintf(stderr, "FAIL %s high-ID remap pos %d: got=%d ng=%d want=%d\n",
                                     label, i, gt[i], ngt[i], planted_hi[(size_t) i]);
                        return false;
                    }
                }
                std::fprintf(stderr, "[PASS] %s: 7/7 high-ID tokens remapped, graph==non-graph, vram=%.2f MiB\n",
                             label, (double) out_vram / 1048576.0);
                return true;
            };

            uint64_t vram_native = 0;
            bool native_ok = false;
            {
                ScopedEnv env_screen_off("STRATA_POLY_DRAFT_SCREEN", "0");
                native_ok = check_curated_arm(false, "curated_vocab_native", vram_native);
            }
            if (!native_ok) {
                cudaFree(d_phead);
                cudaFree(d_emb);
                cudaFree(d_head);
                cudaFree(d_taps);
                return false;
            }
            // Verify multi-column batched context() (n=100 > 64, non-multiple of 64) under Q8_0 and Q4_0 matches CPU ref
            // (exercises df2_gemm_q{8,4}_ctx_mma with tail cols + fused k_proj+v_proj, plus decode _2 / _k4 kernels).
            {
#if defined(STRATA_GPU_METAL)
                const bool prev_opt = strata::gpu::metal::optimize();
                strata::gpu::metal::set_optimize(true);
                struct OptGuard {
                    bool prev;
                    ~OptGuard() { strata::gpu::metal::set_optimize(prev); }
                } opt_guard{prev_opt};
#endif
                const int n_big = 100;
                std::vector<float> big_taps((size_t) n_big * TAP_N);
                for (float& x : big_taps) x = rng.uniform(-0.35f, 0.35f);
                std::vector<float> big_ref_fn, big_ref_p;
                std::vector<int32_t> big_ref_tok;
                ref.run(big_taps, n_big, anchor, big_ref_fn, big_ref_tok, big_ref_p);

                float* d_big_taps = nullptr;
                cudaMalloc(&d_big_taps, big_taps.size() * sizeof(float));
                cudaMemcpy(d_big_taps, big_taps.data(), big_taps.size() * sizeof(float), cudaMemcpyHostToDevice);

                auto check_batched_ctx = [&](DFlash2Drafter::WeightQuant qm, const char* label, double rmse_lim,
                                             double cos_lim, std::vector<float>& out_fn) -> bool {
                    DFlash2Drafter df_ctx;
                    std::string err;
                    DFlash2Drafter::LoadOptions opt;
                    opt.quant = qm;
                    opt.target_n_layer = 4;
                    opt.target_n_embd = N;
                    opt.target_n_vocab = ref.V;
                    int32_t bt[7] = {};
                    float bp[7] = {};
                    const bool ok_ctx = df_ctx.load(tmpdir.string(), 0, err, opt) &&
                                        df_ctx.bind_device_embed(d_emb, 0u, ref.V, err) &&
                                        df_ctx.bind_head(d_head, 0u, ref.V, {}, err) &&
                                        df_ctx.context(d_big_taps, n_big, 0, err) &&
                                        df_ctx.draft(nullptr, 0, n_big, anchor, bt, bp, err) &&
                                        df_ctx.debug_final_hidden(out_fn, err);
                    if (!ok_ctx) {
                        std::fprintf(stderr, "FAIL batched_ctx_%s(n=%d): %s\n", label, n_big, err.c_str());
                        return false;
                    }
                    double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0; i < big_ref_fn.size(); ++i) {
                        const double a = out_fn[i], b = big_ref_fn[i];
                        mse += (a - b) * (a - b);
                        dot += a * b;
                        na += a * a;
                        nb += b * b;
                    }
                    const double rmse = std::sqrt(mse / (double) big_ref_fn.size());
                    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                    std::fprintf(stderr, "[PASS] batched_ctx_%s(n=%d): cos=%.6f rmse=%.6f\n", label, n_big, cos_sim, rmse);
                    if (rmse > rmse_lim || cos_sim < cos_lim) {
                        std::fprintf(stderr, "FAIL batched_ctx_%s(n=%d): cos=%.6f rmse=%.6f\n", label, n_big, cos_sim, rmse);
                        return false;
                    }
                    // Also check split 97 + 3 (odd tail cols in ctx_mma + ncols=3 decode hitting k4 on fc & _2 on k+v)
                    // and graph vs non-graph bit-exactness for Q4_0.
                    if (qm == DFlash2Drafter::WeightQuant::kQ4_0) {
                        std::vector<float> split_fn, ng_split_fn;
                        int32_t st_tok[7] = {}, ng_tok[7] = {};
                        float st_prob[7] = {}, ng_prob[7] = {};
                        df_ctx.reset();
                        const bool ok_split =
                            df_ctx.context(d_big_taps, n_big - 3, 0, err) &&
                            df_ctx.draft(d_big_taps + (size_t) (n_big - 3) * TAP_N, 3, n_big - 3, anchor, st_tok,
                                         st_prob, err) &&
                            df_ctx.debug_final_hidden(split_fn, err);
                        if (!ok_split) {
                            std::fprintf(stderr, "FAIL batched_ctx_%s(split 97+3): %s\n", label, err.c_str());
                            return false;
                        }
                        df_ctx.reset();
                        df_ctx.set_graphs_enabled(false);
                        const bool ok_ng =
                            df_ctx.context(d_big_taps, n_big - 3, 0, err) &&
                            df_ctx.draft(d_big_taps + (size_t) (n_big - 3) * TAP_N, 3, n_big - 3, anchor, ng_tok,
                                         ng_prob, err) &&
                            df_ctx.debug_final_hidden(ng_split_fn, err);
                        if (!ok_ng || std::memcmp(split_fn.data(), ng_split_fn.data(), split_fn.size() * 4) != 0) {
                            std::fprintf(stderr, "FAIL batched_ctx_%s(split 97+3): graph!=non-graph (%s)\n", label,
                                         err.c_str());
                            return false;
                        }
                        double smse = 0.0, sdot = 0.0, sna = 0.0, snb = 0.0;
                        for (size_t i = 0; i < out_fn.size(); ++i) {
                            const double a = split_fn[i], b = out_fn[i];
                            smse += (a - b) * (a - b);
                            sdot += a * b;
                            sna += a * a;
                            snb += b * b;
                        }
                        const double srmse = std::sqrt(smse / (double) out_fn.size());
                        const double scos = sdot / (std::sqrt(sna) * std::sqrt(snb) + 1e-12);
                        std::fprintf(stderr,
                                     "[PASS] batched_ctx_%s(split 97+3 vs 100): cos=%.6f rmse=%.6f graph==non-graph\n",
                                     label, scos, srmse);
                        if (srmse > 1e-3 || scos < 0.99999) {
                            std::fprintf(stderr, "FAIL batched_ctx_%s(split 97+3 vs 100): cos=%.6f rmse=%.6f\n",
                                         label, scos, srmse);
                            return false;
                        }
                    }
                    return true;
                };

                std::vector<float> q8_fn, q4_fast_fn;
                bool ok_batched = check_batched_ctx(DFlash2Drafter::WeightQuant::kQ8_0, "q8_0", 5e-2, 0.995, q8_fn) &&
                                  check_batched_ctx(DFlash2Drafter::WeightQuant::kQ4_0, "q4_0", 3.5e-1, 0.950, q4_fast_fn);
#if defined(STRATA_GPU_METAL)
                if (ok_batched) {
                    // Tight kernel parity: Q4_0 fast (ctx_mma + k4 + _2) vs legacy scalar df2_gemm_q4 (optimize=false).
                    strata::gpu::metal::set_optimize(false);
                    std::vector<float> q4_legacy_fn;
                    ok_batched = check_batched_ctx(DFlash2Drafter::WeightQuant::kQ4_0, "q4_0_legacy", 3.5e-1, 0.950,
                                                   q4_legacy_fn);
                    strata::gpu::metal::set_optimize(true);
                    if (ok_batched) {
                        double lrmse_acc = 0.0, lmax = 0.0, ldot = 0.0, lna = 0.0, lnb = 0.0;
                        for (size_t i = 0; i < q4_fast_fn.size(); ++i) {
                            const double a = q4_fast_fn[i], b = q4_legacy_fn[i];
                            lmax = std::max(lmax, std::fabs(a - b));
                            lrmse_acc += (a - b) * (a - b);
                            ldot += a * b;
                            lna += a * a;
                            lnb += b * b;
                        }
                        const double lrmse = std::sqrt(lrmse_acc / (double) q4_fast_fn.size());
                        const double lcos = ldot / (std::sqrt(lna) * std::sqrt(lnb) + 1e-12);
                        std::fprintf(stderr,
                                     "[PASS] batched_ctx_q4_0 fast vs legacy: cos=%.7f rmse=%.2e max_diff=%.2e\n",
                                     lcos, lrmse, lmax);
                        auto kv_fp16_on = []() -> bool {
                            const char* raw = std::getenv("STRATA_POLY_DF2_KV_FP16");
#if defined(STRATA_GPU_METAL)
                            if (!raw || !*raw) return strata::poly::metal_detail::metal_tier_defaults_now().df2_kv_fp16;
#else
                            if (!raw || !*raw) return false;
#endif
                            auto eq_ci = [&](const char* lit) {
                                for (size_t i = 0;; ++i) {
                                    unsigned char a = static_cast<unsigned char>(raw[i]);
                                    unsigned char b = static_cast<unsigned char>(lit[i]);
                                    if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
                                    if (a != b) return false;
                                    if (b == 0) return true;
                                }
                            };
                            return eq_ci("1") || eq_ci("on") || eq_ci("true") || eq_ci("yes");
                        };
                        const double lrmse_lim = kv_fp16_on() ? 1e-2 : 5e-3;
                        if (lrmse > lrmse_lim || lcos < 0.99995) {
                            std::fprintf(stderr,
                                         "FAIL batched_ctx_q4_0 fast vs legacy: cos=%.7f rmse=%.2e max_diff=%.2e\n",
                                         lcos, lrmse, lmax);
                            ok_batched = false;
                        }
                    }
                }
#endif
                cudaFree(d_big_taps);
                if (!ok_batched) {
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
            }
            // Verify Q4_0 df2_gemm_q4_mma32 (ncols=4..8, n_mats=1..3, and non-multiple-of-32 total_rows=48 tail via
            // N=1536, conv_group_size=128) plus ncols=1..3 fallback to df2_gemm_q4_k4 (fused k_proj+v_proj total_rows=512,
            // n_in=1536) and df2_gemm_q4_2 (fc.weight total_rows=1536) against CPU ref and legacy df2_gemm_q4.
            {
                const std::filesystem::path k4_dir = tmpdir / "q4_mma_k4_1536";
                std::filesystem::create_directories(k4_dir);
                CpuRef ref_k4;
                ref_k4.N = 1536;
                ref_k4.L = 1;
                ref_k4.NH = 8;
                ref_k4.NKV = 2;
                ref_k4.I = 1024;
                ref_k4.V = 64;
                ref_k4.grp = 128;  // DYN_R = 2 * 2 * (1536 / 128) = 48 (mult of 8 & 16, non-mult of 32!)
                ref_k4.is_causal = true;
                Rng rng_k4(424242ull);
                std::vector<StTensor> k4_tensors;
                auto add_k4 = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
                    int64_t n_el = 1;
                    for (int64_t d : shape) n_el *= d;
                    StTensor t;
                    t.name = name;
                    t.shape = std::move(shape);
                    t.bf16.resize((size_t) n_el);
                    std::vector<float> wf((size_t) n_el);
                    for (int64_t i = 0; i < n_el; ++i) {
                        const float v = bias + rng_k4.uniform(-scale, scale);
                        t.bf16[(size_t) i] = f32_to_bf16(v);
                        wf[(size_t) i] = bf16_to_f32(t.bf16[(size_t) i]);
                    }
                    ref_k4.w[name] = std::move(wf);
                    k4_tensors.push_back(std::move(t));
                };
                const int N4 = ref_k4.N, I4 = ref_k4.I, HQ4 = ref_k4.NH * ref_k4.HD, KV4 = ref_k4.NKV * ref_k4.HD;
                const int TAP4 = (int) ref_k4.taps.size() * N4;
                const int DYN4 = 2 * ref_k4.ks * (N4 / ref_k4.grp);
                add_k4("fc.weight", {N4, TAP4}, 0.04f);
                add_k4("hidden_norm.weight", {N4}, 0.1f, 1.0f);
                add_k4("norm.weight", {N4}, 0.1f, 1.0f);
                add_k4("candidate_selector.hidden_projection.weight", {ref_k4.rank, N4}, 0.04f);
                add_k4("candidate_selector.predecessor_codebook", {ref_k4.V, ref_k4.rank}, 0.1f);
                add_k4("candidate_selector.successor_codebook", {ref_k4.V, ref_k4.rank}, 0.1f);
                add_k4("layers.0.input_layernorm.weight", {N4}, 0.1f, 1.0f);
                add_k4("layers.0.post_attention_layernorm.weight", {N4}, 0.1f, 1.0f);
                add_k4("layers.0.self_attn.q_norm.weight", {ref_k4.HD}, 0.1f, 1.0f);
                add_k4("layers.0.self_attn.k_norm.weight", {ref_k4.HD}, 0.1f, 1.0f);
                add_k4("layers.0.attention_conv.base_kernel", {2, 2, N4}, 0.05f, 0.5f);
                add_k4("layers.0.mlp_conv.base_kernel", {2, 2, N4}, 0.05f, 0.5f);
                add_k4("layers.0.attention_conv.kernel_projection.weight", {DYN4, N4}, 0.04f);
                add_k4("layers.0.mlp_conv.kernel_projection.weight", {DYN4, N4}, 0.04f);
                add_k4("layers.0.self_attn.q_proj.weight", {HQ4, N4}, 0.04f);
                add_k4("layers.0.self_attn.k_proj.weight", {KV4, N4}, 0.04f);
                add_k4("layers.0.self_attn.v_proj.weight", {KV4, N4}, 0.04f);
                add_k4("layers.0.self_attn.o_proj.weight", {N4, HQ4}, 0.04f);
                add_k4("layers.0.mlp.gate_proj.weight", {I4, N4}, 0.04f);
                add_k4("layers.0.mlp.up_proj.weight", {I4, N4}, 0.04f);
                add_k4("layers.0.mlp.down_proj.weight", {N4, I4}, 0.04f);
                write_safetensors((k4_dir / "model.safetensors").string(), k4_tensors);
                {
                    std::ofstream cf(k4_dir / "config.json");
                    cf << "{\n"
                       << "  \"hidden_size\": " << N4 << ",\n"
                       << "  \"vocab_size\": " << ref_k4.V << ",\n"
                       << "  \"draft_vocab_size\": " << ref_k4.V << ",\n"
                       << "  \"num_hidden_layers\": 1,\n"
                       << "  \"intermediate_size\": " << I4 << ",\n"
                       << "  \"rms_norm_eps\": 1e-6,\n"
                       << "  \"num_attention_heads\": " << ref_k4.NH << ",\n"
                       << "  \"num_key_value_heads\": " << ref_k4.NKV << ",\n"
                       << "  \"head_dim\": " << ref_k4.HD << ",\n"
                       << "  \"is_causal\": true,\n"
                       << "  \"sliding_window\": " << ref_k4.win << ",\n"
                       << "  \"use_sliding_window\": true,\n"
                       << "  \"rope_theta\": " << ref_k4.theta << ",\n"
                       << "  \"block_size\": " << ref_k4.B << ",\n"
                       << "  \"dflash_config\": {\n"
                       << "    \"block_size\": " << ref_k4.B << ",\n"
                       << "    \"target_layer_ids\": [1, 3],\n"
                       << "    \"mask_token_id\": " << ref_k4.mask_id << ",\n"
                       << "    \"conv_kernel_size\": 2,\n"
                       << "    \"conv_group_size\": " << ref_k4.grp << ",\n"
                       << "    \"selector_rank\": 256,\n"
                       << "    \"selector_top_k\": 16,\n"
                       << "    \"output_multiplier\": 1.0,\n"
                       << "    \"final_logit_softcapping\": null\n"
                       << "  }\n"
                       << "}\n";
                }
                ref_k4.embed.resize((size_t) ref_k4.V * N4);
                ref_k4.head.resize((size_t) ref_k4.V * N4);
                for (float& x : ref_k4.embed) x = rng_k4.uniform(-0.3f, 0.3f);
                for (float& x : ref_k4.head) x = rng_k4.uniform(-0.3f, 0.3f);
                const int k4_tot = 8;
                std::vector<float> k4_taps((size_t) k4_tot * TAP4);
                for (float& x : k4_taps) x = rng_k4.uniform(-0.35f, 0.35f);
                std::vector<float> k4_ref_fn, k4_ref_p;
                std::vector<int32_t> k4_ref_tok;
                ref_k4.run(k4_taps, k4_tot, anchor, k4_ref_fn, k4_ref_tok, k4_ref_p);

                float *d_k4_emb = nullptr, *d_k4_head = nullptr, *d_k4_taps = nullptr;
                cudaMalloc(&d_k4_emb, ref_k4.embed.size() * sizeof(float));
                cudaMalloc(&d_k4_head, ref_k4.head.size() * sizeof(float));
                cudaMalloc(&d_k4_taps, k4_taps.size() * sizeof(float));
                cudaMemcpy(d_k4_emb, ref_k4.embed.data(), ref_k4.embed.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_k4_head, ref_k4.head.data(), ref_k4.head.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_k4_taps, k4_taps.data(), k4_taps.size() * sizeof(float), cudaMemcpyHostToDevice);

                auto run_k4_split = [&](int n_pre_s, int n_new_s, std::vector<float>& out_fn, std::string& err) -> bool {
                    DFlash2Drafter df_k4;
                    DFlash2Drafter::LoadOptions opt;
                    opt.quant = DFlash2Drafter::WeightQuant::kQ4_0;
                    opt.target_n_layer = 4;
                    opt.target_n_embd = N4;
                    opt.target_n_vocab = ref_k4.V;
                    int32_t kt[7] = {};
                    float kp[7] = {};
                    return df_k4.load(k4_dir.string(), 0, err, opt) &&
                           df_k4.bind_device_embed(d_k4_emb, 0u, ref_k4.V, err) &&
                           df_k4.bind_head(d_k4_head, 0u, ref_k4.V, {}, err) &&
                           df_k4.context(d_k4_taps, n_pre_s, 0, err) &&
                           df_k4.draft(d_k4_taps + (size_t) n_pre_s * TAP4, n_new_s, n_pre_s, anchor, kt, kp, err) &&
                           df_k4.debug_final_hidden(out_fn, err);
                };

                bool ok_k4 = true;
                std::string k4_err;
                std::vector<float> k4_leg_fn;
#if defined(STRATA_GPU_METAL)
                const bool prev_opt_k4 = strata::gpu::metal::optimize();
                struct OptGuardK4 {
                    bool prev;
                    ~OptGuardK4() { strata::gpu::metal::set_optimize(prev); }
                } opt_guard_k4{prev_opt_k4};
                strata::gpu::metal::set_optimize(false);
                ok_k4 = run_k4_split(4, 4, k4_leg_fn, k4_err);
                strata::gpu::metal::set_optimize(true);
#endif
                // Splits cover ncols=4..8 (df2_gemm_q4_mma32 + total_rows=48 tail) and ncols=1..3 (df2_gemm_q4_k4 & _2).
                const int splits[3][2] = {{4, 4}, {5, 3}, {7, 1}};
                for (int si = 0; ok_k4 && si < 3; ++si) {
                    const int sp = splits[si][0], sn = splits[si][1];
                    std::vector<float> k4_fast_fn;
                    ok_k4 = run_k4_split(sp, sn, k4_fast_fn, k4_err);
                    if (!ok_k4) {
                        std::fprintf(stderr, "FAIL q4_0_mma32_k4(%d+%d): %s\n", sp, sn, k4_err.c_str());
                        break;
                    }
                    double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0; i < k4_ref_fn.size(); ++i) {
                        const double a = k4_fast_fn[i], b = k4_ref_fn[i];
                        mse += (a - b) * (a - b);
                        dot += a * b;
                        na += a * a;
                        nb += b * b;
                    }
                    const double rmse = std::sqrt(mse / (double) k4_ref_fn.size());
                    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                    if (rmse > 3.5e-1 || cos_sim < 0.950) {
                        std::fprintf(stderr, "FAIL q4_0_mma32_k4(%d+%d) vs CPU ref: cos=%.6f rmse=%.6f\n",
                                     sp, sn, cos_sim, rmse);
                        ok_k4 = false;
                        break;
                    }
#if defined(STRATA_GPU_METAL)
                    double lmse = 0.0, lmax = 0.0, ldot = 0.0, lna = 0.0, lnb = 0.0;
                    for (size_t i = 0; i < k4_fast_fn.size(); ++i) {
                        const double a = k4_fast_fn[i], b = k4_leg_fn[i];
                        lmax = std::max(lmax, std::fabs(a - b));
                        lmse += (a - b) * (a - b);
                        ldot += a * b;
                        lna += a * a;
                        lnb += b * b;
                    }
                    const double lrmse = std::sqrt(lmse / (double) k4_fast_fn.size());
                    const double lcos = ldot / (std::sqrt(lna) * std::sqrt(lnb) + 1e-12);
                    std::fprintf(stderr,
                                 "[PASS] q4_0_mma32_k4(N=1536, dyn=48, %d+%d): ref_cos=%.6f | vs_legacy cos=%.7f rmse=%.2e max=%.2e\n",
                                 sp, sn, cos_sim, lcos, lrmse, lmax);
                    if (lrmse > 5e-3 || lcos < 0.99995) {
                        std::fprintf(stderr,
                                     "FAIL q4_0_mma32_k4(%d+%d) fast vs legacy: cos=%.7f rmse=%.2e max=%.2e\n",
                                     sp, sn, lcos, lrmse, lmax);
                        ok_k4 = false;
                        break;
                    }
#else
                    std::fprintf(stderr, "[PASS] q4_0_mma32_k4(N=1536, dyn=48, %d+%d): ref_cos=%.6f rmse=%.6f\n",
                                 sp, sn, cos_sim, rmse);
#endif
                }
                cudaFree(d_k4_taps);
                cudaFree(d_k4_head);
                cudaFree(d_k4_emb);
                if (!ok_k4) {
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
            }
#if defined(STRATA_GPU_METAL)
            // Verify Metal zero-copy indexed quantized head (Q8_0 + curated draft_vocab): 7/7 high-ID match & 0 head copy VRAM
            {
                const bool prev_opt = strata::gpu::metal::optimize();
                strata::gpu::metal::set_optimize(true);
                struct OptGuard {
                    bool prev;
                    ~OptGuard() { strata::gpu::metal::set_optimize(prev); }
                } opt_guard{prev_opt};
                auto f32_to_f16 = [](float f) -> uint16_t {
                    uint32_t u = 0;
                    std::memcpy(&u, &f, 4);
                    const uint32_t s = (u >> 16) & 0x8000u;
                    int e = (int) ((u >> 23) & 0xffu) - 127 + 15;
                    uint32_t m = u & 0x7fffffu;
                    if (e <= 0) return (uint16_t) s;
                    if (e >= 31) return (uint16_t) (s | 0x7c00u);
                    return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x1000u) >> 13));
                };
                const size_t nblk_row = (size_t) N / 32u;
                std::vector<uint8_t> q8_head((size_t) ref.V * nblk_row * 34u, 0u);
                for (int r = 0; r < ref.V; ++r) {
                    const float* src = planted_head.data() + (size_t) r * (size_t) N;
                    uint8_t* dst = q8_head.data() + (size_t) r * nblk_row * 34u;
                    for (size_t b = 0; b < nblk_row; ++b) {
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32u + (size_t) j]));
                        const float d = amax / 127.0f;
                        const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
                        const uint16_t dh = f32_to_f16(d);
                        std::memcpy(dst + b * 34u, &dh, 2);
                        int8_t* qs = reinterpret_cast<int8_t*>(dst + b * 34u + 2u);
                        for (int j = 0; j < 32; ++j) {
                            const int q = (int) std::lrintf(src[b * 32u + (size_t) j] * inv);
                            qs[j] = (int8_t) std::max(-127, std::min(127, q));
                        }
                    }
                }
                void* d_q8_head = nullptr;
                cudaMalloc(&d_q8_head, q8_head.size());
                cudaMemcpy(d_q8_head, q8_head.data(), q8_head.size(), cudaMemcpyHostToDevice);

                DFlash2Drafter df_idx;
                std::string err;
                DFlash2Drafter::LoadOptions opt;
                opt.quant = DFlash2Drafter::WeightQuant::kBF16;
                opt.target_n_layer = 4;
                opt.target_n_embd = N;
                opt.target_n_vocab = ref.V;
                int32_t gt[7] = {}, ngt[7] = {};
                float gp[7] = {}, ngp[7] = {};
                bool ok_idx = df_idx.load(tmpdir.string(), 0, err, opt) &&
                              df_idx.bind_device_embed(d_emb, 0u, ref.V, err) &&
                              df_idx.bind_head(d_q8_head, 8u, ref.V, curated, err) &&
                              df_idx.context(d_taps, n_pre, 0, err);
                const uint64_t vram_q8_idx = df_idx.vram_bytes();
                if (ok_idx) {
                    cudaMemcpy(df_idx.landing(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4,
                               cudaMemcpyHostToDevice);
                    ok_idx = df_idx.draft(df_idx.landing(), n_new, n_pre, anchor, gt, gp, err);
                }
                if (ok_idx) {
                    df_idx.reset();
                    df_idx.set_graphs_enabled(false);
                    ok_idx = df_idx.context(d_taps, n_pre, 0, err) &&
                             df_idx.draft(df_idx.landing(), n_new, n_pre, anchor, ngt, ngp, err);
                }
                cudaFree(d_q8_head);
                if (!ok_idx) {
                    std::fprintf(stderr, "FAIL curated_vocab_q8_indexed: %s\n", err.c_str());
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                for (int i = 0; i < 7; ++i) {
                    if (gt[i] != planted_hi[(size_t) i] || gt[i] != ngt[i]) {
                        std::fprintf(stderr, "FAIL curated_vocab_q8_indexed pos %d: got=%d ng=%d want=%d\n",
                                     i, gt[i], ngt[i], planted_hi[(size_t) i]);
                        cudaFree(d_phead);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                }
                if (!(vram_q8_idx < vram_native)) {
                    std::fprintf(stderr, "FAIL: expected zero-copy Q8 indexed VRAM (%llu) < F32 gather VRAM (%llu)\n",
                                 (unsigned long long) vram_q8_idx, (unsigned long long) vram_native);
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr, "[PASS] curated_vocab_q8_indexed: 7/7 high-ID tokens matched, graph==non-graph, zero-copy vram=%.2f MiB (vs F32 gather %.2f MiB)\n",
                             (double) vram_q8_idx / 1048576.0, (double) vram_native / 1048576.0);
            }
            // Verify Metal multi-slot batched draft_slots() vs serial single-slot draft() (BF16 exact + Q8_0 MMA + copy_slot_ring + reset_slot)
            {
                const bool prev_opt = strata::gpu::metal::optimize();
                strata::gpu::metal::set_optimize(true);
                struct OptGuard {
                    bool prev;
                    ~OptGuard() { strata::gpu::metal::set_optimize(prev); }
                } opt_guard{prev_opt};

                const int S = 4;
                const int nd = 5;
                const int pre_lens[4] = {10, 6, 10, 14};
                const int new_lens[4] = {0, 3, 2, 1};
                const int32_t anchors[4] = {17, 43, 89, 131};

                // Build 4 distinct sequences; slot 2 shares slot 0's prefix [0..9] to exercise copy_slot_ring(0 -> 2).
                std::vector<std::vector<float>> slot_taps(S);
                std::vector<float*> d_slot_taps(S, nullptr);
                for (int s = 0; s < S; ++s) {
                    const int tot = pre_lens[s] + new_lens[s];
                    slot_taps[s].resize((size_t) tot * TAP_N);
                    if (s == 2) {
                        std::memcpy(slot_taps[s].data(), slot_taps[0].data(), (size_t) pre_lens[0] * TAP_N * sizeof(float));
                        for (size_t i = (size_t) pre_lens[0] * TAP_N; i < slot_taps[s].size(); ++i)
                            slot_taps[s][i] = rng.uniform(-0.35f, 0.35f);
                    } else {
                        for (float& x : slot_taps[s]) x = rng.uniform(-0.35f, 0.35f);
                    }
                    cudaMalloc(&d_slot_taps[s], slot_taps[s].size() * sizeof(float));
                    cudaMemcpy(d_slot_taps[s], slot_taps[s].data(), slot_taps[s].size() * sizeof(float),
                               cudaMemcpyHostToDevice);
                }

                auto run_ms_check = [&](DFlash2Drafter::WeightQuant qm, const char* label, bool exact_tok) -> bool {
                    std::string err;
                    DFlash2Drafter::LoadOptions opt;
                    opt.quant = qm;
                    opt.target_n_layer = 4;
                    opt.target_n_embd = N;
                    opt.target_n_vocab = ref.V;

                    // Reference: serial single-slot draft() per sequence.
                    DFlash2Drafter df_ref;
                    if (!df_ref.load(tmpdir.string(), 0, err, opt) ||
                        !df_ref.bind_device_embed(d_emb, 0u, ref.V, err) ||
                        !df_ref.bind_head(d_head, 0u, ref.V, {}, err)) {
                        std::fprintf(stderr, "FAIL multi_slot_%s ref init: %s\n", label, err.c_str());
                        return false;
                    }
                    df_ref.set_max_drafts(nd);
                    int32_t ref_t[4][7] = {};
                    float ref_p[4][7] = {};
                    for (int s = 0; s < S; ++s) {
                        df_ref.reset();
                        if (!df_ref.context(d_slot_taps[s], pre_lens[s], 0, err)) {
                            std::fprintf(stderr, "FAIL multi_slot_%s ref ctx(%d): %s\n", label, s, err.c_str());
                            return false;
                        }
                        const float* new_ptr = new_lens[s] > 0 ? (d_slot_taps[s] + (size_t) pre_lens[s] * TAP_N) : nullptr;
                        if (!df_ref.draft(new_ptr, new_lens[s], pre_lens[s], anchors[s], ref_t[s], ref_p[s], err)) {
                            std::fprintf(stderr, "FAIL multi_slot_%s ref draft(%d): %s\n", label, s, err.c_str());
                            return false;
                        }
                    }

                    // Test: multi-slot batched draft_slots() with graphs ON and OFF.
                    DFlash2Drafter df_ms;
                    if (!df_ms.load(tmpdir.string(), 0, err, opt) ||
                        !df_ms.bind_device_embed(d_emb, 0u, ref.V, err) ||
                        !df_ms.bind_head(d_head, 0u, ref.V, {}, err) ||
                        !df_ms.init_slot_rings(5, err)) {
                        std::fprintf(stderr, "FAIL multi_slot_%s init: %s\n", label, err.c_str());
                        return false;
                    }
                    auto run_once = [&](bool graphs, int32_t out_t[4][7], float out_p[4][7]) -> bool {
                        df_ms.set_graphs_enabled(graphs);
                        for (int s = 0; s < 5; ++s) df_ms.reset_slot(s);
                        // Populate slot 0, copy 0 -> 2, populate slots 1 and 4 (test non-contiguous ring IDs 0,1,2,4!).
                        const int ring_ids[4] = {0, 1, 2, 4};
                        if (!df_ms.context_slot(ring_ids[0], d_slot_taps[0], pre_lens[0], 0, err) ||
                            !df_ms.copy_slot_ring(ring_ids[0], ring_ids[2], err) ||
                            !df_ms.context_slot(ring_ids[1], d_slot_taps[1], pre_lens[1], 0, err) ||
                            !df_ms.context_slot(ring_ids[3], d_slot_taps[3], pre_lens[3], 0, err)) {
                            std::fprintf(stderr, "FAIL multi_slot_%s ctx(g=%d): %s\n", label, (int) graphs, err.c_str());
                            return false;
                        }
                        DFlash2Drafter::SlotDraftItem items[4];
                        for (int s = 0; s < S; ++s) {
                            items[s].slot = ring_ids[s];
                            items[s].taps = new_lens[s] > 0 ? (d_slot_taps[s] + (size_t) pre_lens[s] * TAP_N) : nullptr;
                            items[s].n_new = new_lens[s];
                            items[s].pos0 = pre_lens[s];
                            items[s].anchor = anchors[s];
                            items[s].drafts = out_t[s];
                            items[s].probs = out_p[s];
                        }
                        if (!df_ms.draft_slots(items, S, nd, err)) {
                            std::fprintf(stderr, "FAIL multi_slot_%s draft_slots(g=%d): %s\n", label, (int) graphs, err.c_str());
                            return false;
                        }
                        return true;
                    };

                    int32_t g_t[4][7] = {}, ng_t[4][7] = {};
                    float g_p[4][7] = {}, ng_p[4][7] = {};
                    if (!run_once(true, g_t, g_p) || !run_once(false, ng_t, ng_p)) return false;

                    int matched = 0;
                    float max_pdiff = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        for (int j = 0; j < nd; ++j) {
                            if (g_t[s][j] != ng_t[s][j] || std::fabs(g_p[s][j] - ng_p[s][j]) > 1e-6f) {
                                std::fprintf(stderr, "FAIL multi_slot_%s graph!=nongraph s=%d j=%d tok=%d/%d p=%.6f/%.6f\n",
                                             label, s, j, g_t[s][j], ng_t[s][j], g_p[s][j], ng_p[s][j]);
                                return false;
                            }
                            if (g_t[s][j] == ref_t[s][j]) ++matched;
                            max_pdiff = std::max(max_pdiff, std::fabs(g_p[s][j] - ref_p[s][j]));
                        }
                    }
                    std::fprintf(stderr, "[PASS] multi_slot_%s (S=%d, nd=%d): match=%d/%d max_pdiff=%.2e graph==non-graph\n",
                                 label, S, nd, matched, S * nd, max_pdiff);
                    if (exact_tok && (matched != S * nd || max_pdiff > 1e-4f)) {
                        std::fprintf(stderr, "FAIL multi_slot_%s expected exact match (got %d/%d, max_pdiff=%.2e)\n",
                                     label, matched, S * nd, max_pdiff);
                        return false;
                    }
                    if (!exact_tok && matched < S * nd - 2) {
                        std::fprintf(stderr, "FAIL multi_slot_%s too many mismatches (%d/%d)\n", label, matched, S * nd);
                        return false;
                    }
                    return true;
                };

                const bool ok_ms = run_ms_check(DFlash2Drafter::WeightQuant::kBF16, "bf16", true) &&
                                   run_ms_check(DFlash2Drafter::WeightQuant::kQ8_0, "q8_0", false) &&
                                   run_ms_check(DFlash2Drafter::WeightQuant::kQ4_0, "q4_0", false);
                for (float* p : d_slot_taps) cudaFree(p);
                if (!ok_ms) {
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
            }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            uint64_t vram_q4 = 0;
            if (!check_curated_arm(true, "curated_vocab_head_q4", vram_q4)) {
                cudaFree(d_phead);
                cudaFree(d_emb);
                cudaFree(d_head);
                cudaFree(d_taps);
                return false;
            }
            if (!(vram_q4 < vram_native)) {
                std::fprintf(stderr, "FAIL: expected Q4_0 draft head VRAM (%llu) < native F32 subset VRAM (%llu)\n",
                             (unsigned long long) vram_q4, (unsigned long long) vram_native);
                cudaFree(d_phead);
                cudaFree(d_emb);
                cudaFree(d_head);
                cudaFree(d_taps);
                return false;
            }
            // Verify head_q4 alone (full vocab, no draft_vocab subset) + verify target d_phead untouched bit-for-bit
            {
                ScopedEnv env_ft_off("STRATA_POLY_DF2_FUSED_TOPK", "0");
                DFlash2Drafter df_full;
                std::string err;
                DFlash2Drafter::LoadOptions opt;
                opt.quant = DFlash2Drafter::WeightQuant::kBF16;
                opt.head_q4 = true;
                opt.target_n_layer = 4;
                opt.target_n_embd = N;
                opt.target_n_vocab = ref.V;
                if (!df_full.load(tmpdir.string(), 0, err, opt) ||
                    !df_full.bind_device_embed(d_emb, 0u, ref.V, err) ||
                    !df_full.bind_head(d_phead, 0u, ref.V, {}, err) ||
                    !df_full.context(d_taps, n_pre, 0, err)) {
                    std::fprintf(stderr, "FAIL full_vocab_head_q4 setup: %s\n", err.c_str());
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                cudaMemcpy(df_full.landing(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4,
                           cudaMemcpyHostToDevice);
                int32_t ft[7] = {};
                float fp[7] = {};
                if (!df_full.draft(df_full.landing(), n_new, n_pre, anchor, ft, fp, err)) {
                    std::fprintf(stderr, "FAIL full_vocab_head_q4 draft: %s\n", err.c_str());
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::vector<int32_t> unfused_tok;
                std::vector<float> unfused_val;
                if (!df_full.debug_topk(unfused_tok, unfused_val, err)) {
                    std::fprintf(stderr, "FAIL full_vocab_head_q4 debug_topk: %s\n", err.c_str());
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                for (int i = 0; i < 7; ++i) {
                    if (ft[i] != planted_hi[(size_t) i]) {
                        std::fprintf(stderr, "FAIL full_vocab_head_q4 pos %d: got=%d want=%d\n",
                                     i, ft[i], planted_hi[(size_t) i]);
                        cudaFree(d_phead);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                }
                std::vector<float> phead_after(planted_head.size());
                cudaMemcpy(phead_after.data(), d_phead, planted_head.size() * sizeof(float), cudaMemcpyDeviceToHost);
                if (std::memcmp(phead_after.data(), planted_head.data(), planted_head.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL: target d_phead mutated by Q4_0 draft head!\n");
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr, "[PASS] full_vocab_head_q4: 7/7 high-ID tokens matched, target head 100%% untouched\n");

                // Fused Q4 head + per-CTA top-16 parity (STRATA_POLY_DF2_FUSED_TOPK=1 + STRATA_POLY_DF2_PDL=1)
                {
                    ScopedEnv env_ft("STRATA_POLY_DF2_FUSED_TOPK", "1");
                    ScopedEnv env_pdl("STRATA_POLY_DF2_PDL", "1");
                    DFlash2Drafter df_fused;
                    if (!df_fused.load(tmpdir.string(), 0, err, opt) ||
                        !df_fused.bind_device_embed(d_emb, 0u, ref.V, err) ||
                        !df_fused.bind_head(d_phead, 0u, ref.V, {}, err) ||
                        !df_fused.prepare(df_fused.landing(), err) ||
                        !df_fused.context(d_taps, n_pre, 0, err)) {
                        std::fprintf(stderr, "FAIL fused_topk setup: %s\n", err.c_str());
                        cudaFree(d_phead);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    cudaMemcpy(df_fused.landing(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4,
                               cudaMemcpyHostToDevice);
                    int32_t ftok[7] = {};
                    float fprob[7] = {};
                    if (!df_fused.draft(df_fused.landing(), n_new, n_pre, anchor, ftok, fprob, err)) {
                        std::fprintf(stderr, "FAIL fused_topk draft: %s\n", err.c_str());
                        cudaFree(d_phead);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    std::vector<int32_t> fused_tok;
                    std::vector<float> fused_val;
                    if (!df_fused.debug_topk(fused_tok, fused_val, err)) {
                        std::fprintf(stderr, "FAIL fused_topk debug_topk: %s\n", err.c_str());
                        cudaFree(d_phead);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    bool topk_exact = (fused_tok == unfused_tok) && (fused_val.size() == unfused_val.size()) &&
                                      (std::memcmp(fused_val.data(), unfused_val.data(), fused_val.size() * 4) == 0);
                    for (int i = 0; i < 7; ++i) topk_exact = topk_exact && (ftok[i] == ft[i]);
                    if (!topk_exact) {
                        std::fprintf(stderr, "FAIL: fused Q4 head top-16 mismatch vs unfused!\n");
                        cudaFree(d_phead);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    if (!(df_fused.vram_bytes() < df_full.vram_bytes())) {
                        std::fprintf(stderr, "FAIL: fused Q4 head did not skip logits buffer allocation\n");
                        cudaFree(d_phead);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    std::fprintf(stderr, "[PASS] fused Q4 head top-16 + PDL: 112/112 top-k entries bit-exact, "
                                         "VRAM saved=%llu B\n",
                                 (unsigned long long) (df_full.vram_bytes() - df_fused.vram_bytes()));
                }

                // Direct stress test of q4_draft_head_gemv_topk at N=2048, V=4096, ncols=7, n_blocks=16 with exact ties
                {
                    constexpr int kN = 2048;
                    constexpr int64_t kV = 4096;
                    constexpr int kC = 7;
                    constexpr int kBlk = 16;
                    Rng trng(777);
                    std::vector<float> h_w((size_t) kV * kN);
                    std::vector<float> h_x((size_t) kC * kN);
                    for (float& v : h_w) v = trng.uniform(-0.25f, 0.25f);
                    // Plant exact duplicate rows to test tie-breaking (smaller row ID wins)
                    std::memcpy(&h_w[(size_t) 2050 * kN], &h_w[(size_t) 17 * kN], (size_t) kN * sizeof(float));
                    for (float& v : h_x) v = trng.uniform(-0.5f, 0.5f);

                    float *d_w = nullptr, *d_x = nullptr, *d_y = nullptr, *d_cval = nullptr;
                    int32_t* d_cidx = nullptr;
                    void *d_q4 = nullptr, *d_act = nullptr;
                    cudaMalloc(&d_w, h_w.size() * sizeof(float));
                    cudaMalloc(&d_x, h_x.size() * sizeof(float));
                    cudaMalloc(&d_y, (size_t) kC * (size_t) kV * sizeof(float));
                    cudaMalloc(&d_cval, (size_t) kC * kBlk * 16 * sizeof(float));
                    cudaMalloc(&d_cidx, (size_t) kC * kBlk * 16 * sizeof(int32_t));
                    cudaMalloc(&d_q4, strata::poly::q4_draft_head_bytes(kN, kV));
                    cudaMalloc(&d_act, strata::poly::q4_draft_head_act_bytes(kN, kC));
                    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

                    strata::poly::q4_draft_head_pack(d_w, 0u, kN, kV, nullptr, kV, d_q4, nullptr);
                    strata::poly::q4_draft_head_gemv(d_q4, d_x, d_act, d_y, kN, kV, kC, 0.75f, nullptr);
                    strata::poly::q4_draft_head_gemv_topk(d_q4, d_x, d_act, d_cval, d_cidx, kN, kV, kC, kBlk, 0.75f,
                                                          nullptr);
                    cudaDeviceSynchronize();

                    std::vector<float> h_y((size_t) kC * (size_t) kV);
                    std::vector<float> h_cv((size_t) kC * kBlk * 16);
                    std::vector<int32_t> h_ci((size_t) kC * kBlk * 16);
                    cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_cv.data(), d_cval, h_cv.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_ci.data(), d_cidx, h_ci.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

                    bool ok_big = true;
                    for (int c = 0; c < kC && ok_big; ++c) {
                        std::vector<int32_t> ref_ids((size_t) kV);
                        std::iota(ref_ids.begin(), ref_ids.end(), 0);
                        std::partial_sort(ref_ids.begin(), ref_ids.begin() + 16, ref_ids.end(), [&](int32_t a, int32_t b) {
                            const float va = h_y[(size_t) c * (size_t) kV + a];
                            const float vb = h_y[(size_t) c * (size_t) kV + b];
                            return va != vb ? va > vb : a < b;
                        });
                        std::vector<std::pair<float, int32_t>> merged;
                        merged.reserve(kBlk * 16);
                        for (int i = 0; i < kBlk * 16; ++i) {
                            const int32_t id = h_ci[(size_t) c * (kBlk * 16) + i];
                            if (id >= 0) merged.push_back({h_cv[(size_t) c * (kBlk * 16) + i], id});
                        }
                        std::partial_sort(merged.begin(), merged.begin() + 16, merged.end(),
                                          [](const auto& a, const auto& b) {
                                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                                          });
                        for (int k = 0; k < 16; ++k) {
                            const float want_v = h_y[(size_t) c * (size_t) kV + ref_ids[(size_t) k]];
                            if (merged[(size_t) k].second != ref_ids[(size_t) k] ||
                                std::memcmp(&merged[(size_t) k].first, &want_v, sizeof(float)) != 0) {
                                std::fprintf(stderr, "FAIL q4_draft_head_gemv_topk col=%d k=%d: got (%d, %g) want (%d, %g)\n",
                                             c, k, merged[(size_t) k].second, merged[(size_t) k].first,
                                             ref_ids[(size_t) k], want_v);
                                ok_big = false;
                                break;
                            }
                        }
                    }
                    cudaFree(d_w);
                    cudaFree(d_x);
                    cudaFree(d_y);
                    cudaFree(d_cval);
                    cudaFree(d_cidx);
                    cudaFree(d_q4);
                    cudaFree(d_act);
                    if (!ok_big) {
                        cudaFree(d_phead);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    std::fprintf(stderr, "[PASS] q4_draft_head_gemv_topk (N=2048, V=4096, C=7, ties): 112/112 bit-exact\n");
                }
            }
#endif
            cudaFree(d_phead);

#if !defined(STRATA_GPU_SYCL)
            // Test warm_commit() + commit_after() (with extra rejected rows!) vs standard draft() bit-exact parity
            {
                ScopedEnv env_pdl("STRATA_POLY_DF2_PDL", "1");
                DFlash2Drafter df_ref, df_ec;
                std::string err;
                DFlash2Drafter::LoadOptions opt;
                opt.quant = DFlash2Drafter::WeightQuant::kQ8_0;
                opt.target_n_layer = 4;
                opt.target_n_embd = N;
                opt.target_n_vocab = ref.V;
                if (!df_ref.load(tmpdir.string(), 0, err, opt) ||
                    !df_ref.bind_device_embed(d_emb, 0u, ref.V, err) ||
                    !df_ref.bind_head(d_head, 0u, ref.V, {}, err) ||
                    !df_ref.prepare(df_ref.landing(), err) ||
                    !df_ec.load(tmpdir.string(), 0, err, opt) ||
                    !df_ec.bind_device_embed(d_emb, 0u, ref.V, err) ||
                    !df_ec.bind_head(d_head, 0u, ref.V, {}, err) ||
                    !df_ec.prepare(df_ec.landing(), err) ||
                    !df_ec.warm_commit(err)) {
                    std::fprintf(stderr, "FAIL early_commit setup/warm: %s\n", err.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                if (!df_ref.context(d_taps, n_pre, 0, err) || !df_ec.context(d_taps, n_pre, 0, err)) {
                    std::fprintf(stderr, "FAIL early_commit context: %s\n", err.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                // Reference: commit n_new rows inside draft()
                cudaMemcpy(df_ref.landing(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4,
                           cudaMemcpyHostToDevice);
                int32_t rt[7] = {}, et[7] = {};
                float rp[7] = {}, ep[7] = {};
                if (!df_ref.draft(df_ref.landing(), n_new, n_pre, anchor, rt, rp, err)) {
                    std::fprintf(stderr, "FAIL early_commit ref draft: %s\n", err.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::vector<float> ref_h, ec_h;
                df_ref.debug_final_hidden(ref_h, err);

                // Early commit: populate n_new kept rows + 2 bogus rejected rows in landing, commit all (n_new + 2)
                // via commit_after(ev), then draft(nullptr, 0, n_pre + n_new, anchor) — rejected rows MUST NOT leak!
                std::vector<float> win_taps((size_t) (n_new + 2) * TAP_N, 99.0f);
                std::memcpy(win_taps.data(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4);
                cudaStream_t tst = nullptr;
                cudaEvent_t tev = nullptr;
                cudaStreamCreateWithFlags(&tst, cudaStreamNonBlocking);
                cudaEventCreateWithFlags(&tev, cudaEventDisableTiming);
                cudaMemcpyAsync(df_ec.landing(), win_taps.data(), win_taps.size() * 4, cudaMemcpyHostToDevice, tst);
                cudaEventRecord(tev, tst);
                const bool ec_ok = df_ec.commit_after(tev, df_ec.landing(), n_new + 2, n_pre, err) &&
                                   df_ec.draft(nullptr, 0, n_pre + n_new, anchor, et, ep, err);
                df_ec.wait_early_commit(tst);
                cudaStreamSynchronize(tst);
                cudaEventDestroy(tev);
                cudaStreamDestroy(tst);
                if (!ec_ok) {
                    std::fprintf(stderr, "FAIL early_commit run: %s\n", err.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                df_ec.debug_final_hidden(ec_h, err);
                bool exact_ec = (ref_h.size() == ec_h.size()) &&
                                (std::memcmp(ref_h.data(), ec_h.data(), ref_h.size() * 4) == 0);
                for (int i = 0; i < 7; ++i) exact_ec = exact_ec && (rt[i] == et[i]);
                if (!exact_ec) {
                    std::fprintf(stderr, "FAIL: warm_commit + commit_after mismatch vs standard draft()!\n");
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr, "[PASS] warm_commit + commit_after (n=%d, kept=%d, 2 rejected): bit-exact parity\n",
                             n_new + 2, n_new);

                // Wave 2/4A regression test: 2-block draft_chain() (graph == non-graph, zero KV ring pollution)
                // plus commit_after(n=15, kept=12, 3 bogus rejected rows) vs standard context(12).
                if (df_ec.chain_supported()) {
                    int32_t ct_g[7] = {}, ct_ng[7] = {}, post_t[7] = {};
                    float cp_g[7] = {}, cp_ng[7] = {}, post_p[7] = {};
                    const int64_t pos_b1 = n_pre + n_new;
                    const int64_t pos_b2 = pos_b1 + 7;
                    const bool c_g_ok = df_ec.draft_chain(pos_b2, et[6], ct_g, cp_g, err);
                    df_ec.set_graphs_enabled(false);
                    const bool c_ng_ok = df_ec.draft_chain(pos_b2, et[6], ct_ng, cp_ng, err);
                    df_ec.set_graphs_enabled(true);
                    const bool post_ok = df_ec.draft(nullptr, 0, pos_b1, anchor, post_t, post_p, err);
                    bool chain_ok = c_g_ok && c_ng_ok && post_ok;
                    for (int i = 0; i < 7 && chain_ok; ++i) {
                        chain_ok = (ct_g[i] == ct_ng[i]) && (std::fabs(cp_g[i] - cp_ng[i]) <= 1e-5f) &&
                                   (post_t[i] == et[i]);
                    }
                    if (!chain_ok) {
                        std::fprintf(stderr, "FAIL: draft_chain() graph/non-graph parity or ring isolation failed: %s\n",
                                     err.c_str());
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    // Verify 15-row landing commit_after (12 kept + 3 bogus) matches reference 12-row context
                    df_ref.reset();
                    df_ec.reset();
                    const int n_kept12 = 12, n_burst15 = 15;
                    std::vector<float> t15((size_t) n_burst15 * TAP_N, 77.0f);
                    std::memcpy(t15.data(), taps.data(), (size_t) n_kept12 * TAP_N * 4);
                    cudaMemcpy(df_ec.landing(), t15.data(), t15.size() * 4, cudaMemcpyHostToDevice);
                    int32_t r12[7] = {}, e12[7] = {};
                    float rp12[7] = {}, ep12[7] = {};
                    const bool b15_ok = df_ref.context(d_taps, n_kept12, 0, err) &&
                                        df_ref.draft(nullptr, 0, n_kept12, anchor, r12, rp12, err) &&
                                        df_ec.commit_after(nullptr, df_ec.landing(), n_burst15, 0, err) &&
                                        df_ec.draft(nullptr, 0, n_kept12, anchor, e12, ep12, err);
                    bool exact15 = b15_ok;
                    for (int i = 0; i < 7 && exact15; ++i) exact15 = (r12[i] == e12[i]);
                    if (!exact15) {
                        std::fprintf(stderr, "FAIL: commit_after(n=15, kept=12) parity failed: %s\n", err.c_str());
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    std::fprintf(stderr, "[PASS] draft_chain (B=8->15, graph==nongraph, 0 ring pollution) + commit_after(n=15, kept=12)\n");
                }
            }
#endif

            // Safetensors hardening: overlapping tensor byte ranges & byte-length mismatch MUST be rejected
            {
                const fs::path baddir = tmpdir / "bad_st";
                fs::create_directories(baddir);
                fs::copy_file(tmpdir / "config.json", baddir / "config.json", fs::copy_options::overwrite_existing);
                auto write_raw_st = [&](const std::string& hdr_json, size_t payload_bytes) {
                    std::string hs = hdr_json;
                    while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
                    const uint64_t hlen = (uint64_t) hs.size();
                    std::ofstream f(baddir / "model.safetensors", std::ios::binary);
                    f.write(reinterpret_cast<const char*>(&hlen), 8);
                    f.write(hs.data(), (std::streamsize) hs.size());
                    std::vector<uint8_t> zeros(payload_bytes, 0);
                    f.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize) zeros.size());
                };
                write_raw_st("{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[0,16]},"
                             "\"b\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[8,24]}}",
                             32);
                DFlash2Drafter bad;
                std::string berr;
                if (bad.load(baddir.string(), 0, berr)) {
                    std::fprintf(stderr, "FAIL: overlapping safetensors ranges were not rejected\n");
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr, "[PASS] safetensors overlap rejection: %s\n", berr.c_str());

                write_raw_st("{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[0,8]}}", 32);
                berr.clear();
                if (bad.load(baddir.string(), 0, berr)) {
                    std::fprintf(stderr, "FAIL: safetensors byte-length mismatch was not rejected\n");
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr, "[PASS] safetensors byte-length mismatch rejection: %s\n", berr.c_str());
            }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            // Batched multi-slot draft_slots() parity vs serial per-slot draft() + graph replay + copy_slot_ring
            {
                DFlash2Drafter df_bat, df_ser;
                std::string berr;
                DFlash2Drafter::LoadOptions bopt;
                bopt.quant = DFlash2Drafter::WeightQuant::kBF16;
                bopt.target_n_layer = 4;
                bopt.target_n_embd = N;
                bopt.target_n_vocab = ref.V;
                if (!df_bat.load(tmpdir.string(), 0, berr, bopt) ||
                    !df_bat.bind_device_embed(d_emb, 0u, ref.V, berr) ||
                    !df_bat.bind_head(d_head, 0u, ref.V, {}, berr) ||
                    !df_bat.ensure_slot_rings(4, berr) ||
                    !df_ser.load(tmpdir.string(), 0, berr, bopt) ||
                    !df_ser.bind_device_embed(d_emb, 0u, ref.V, berr) ||
                    !df_ser.bind_head(d_head, 0u, ref.V, {}, berr) ||
                    !df_ser.ensure_slot_rings(4, berr)) {
                    std::fprintf(stderr, "FAIL batch_slots setup: %s\n", berr.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                const int pre_lens[4] = {10, 14, 18, 22};
                const int new_lens[4] = {0, 1, 2, 3};
                const int32_t anchors[4] = {5, 19, 37, 61};
                std::vector<std::vector<float>> slot_pre(4), slot_new(4);
                float* d_stmp = nullptr;
                cudaMalloc(&d_stmp, 32u * (size_t) TAP_N * sizeof(float));
                for (int s = 0; s < 4; ++s) {
                    slot_pre[(size_t) s].resize((size_t) pre_lens[s] * TAP_N);
                    for (float& x : slot_pre[(size_t) s]) x = rng.uniform(-0.35f, 0.35f);
                    slot_new[(size_t) s].resize((size_t) std::max(1, new_lens[s]) * TAP_N);
                    for (float& x : slot_new[(size_t) s]) x = rng.uniform(-0.35f, 0.35f);
                    cudaMemcpy(d_stmp, slot_pre[(size_t) s].data(),
                               slot_pre[(size_t) s].size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaDeviceSynchronize();
                    if (!df_bat.context_slot(s, d_stmp, pre_lens[s], 0, berr) ||
                        !df_ser.context_slot(s, d_stmp, pre_lens[s], 0, berr)) {
                        std::fprintf(stderr, "FAIL batch_slots context_slot %d: %s\n", s, berr.c_str());
                        cudaFree(d_stmp);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                }
                // Serial reference across all 4 slots (nd = 3)
                const int nd_bat = 3;
                df_ser.set_max_drafts(nd_bat);
                int32_t ser_tok[4][DFlash2Drafter::kMaxDrafts] = {};
                float ser_prob[4][DFlash2Drafter::kMaxDrafts] = {};
                for (int s = 0; s < 4; ++s) {
                    df_ser.set_active_slot(s);
                    const float* tp = nullptr;
                    if (new_lens[s] > 0) {
                        cudaMemcpy(df_ser.landing(), slot_new[(size_t) s].data(),
                                   (size_t) new_lens[s] * TAP_N * sizeof(float), cudaMemcpyHostToDevice);
                        cudaDeviceSynchronize();
                        tp = df_ser.landing();
                    }
                    if (!df_ser.draft(tp, new_lens[s], pre_lens[s], anchors[s], ser_tok[s], ser_prob[s], berr)) {
                        std::fprintf(stderr, "FAIL batch_slots serial draft %d: %s\n", s, berr.c_str());
                        cudaFree(d_stmp);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                }
                // Batched draft_slots() across all 4 slots in one call
                float* btaps = df_bat.batch_taps(berr);
                if (!btaps) {
                    std::fprintf(stderr, "FAIL batch_slots batch_taps: %s\n", berr.c_str());
                    cudaFree(d_stmp);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                int off_rows = 0;
                DFlash2Drafter::BatchSlotItem items[4] = {};
                int32_t bat_tok[4][DFlash2Drafter::kMaxDrafts] = {};
                float bat_prob[4][DFlash2Drafter::kMaxDrafts] = {};
                for (int s = 0; s < 4; ++s) {
                    items[s].slot = s;
                    items[s].n_new = new_lens[s];
                    items[s].pos0 = pre_lens[s];
                    items[s].anchor = anchors[s];
                    items[s].out_drafts = bat_tok[s];
                    items[s].out_probs = bat_prob[s];
                    items[s].taps_in_batch = (new_lens[s] > 0);
                    if (new_lens[s] > 0) {
                        cudaMemcpy(btaps + (size_t) off_rows * TAP_N, slot_new[(size_t) s].data(),
                                   (size_t) new_lens[s] * TAP_N * sizeof(float), cudaMemcpyHostToDevice);
                        off_rows += new_lens[s];
                    }
                }
                cudaDeviceSynchronize();
                if (!df_bat.draft_slots(items, 4, nd_bat, berr)) {
                    std::fprintf(stderr, "FAIL batch_slots draft_slots: %s\n", berr.c_str());
                    cudaFree(d_stmp);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                float max_pdiff = 0.0f;
                for (int s = 0; s < 4; ++s) {
                    for (int d = 0; d < nd_bat; ++d) {
                        const float pd = std::fabs(bat_prob[s][d] - ser_prob[s][d]);
                        if (pd > max_pdiff) max_pdiff = pd;
                        if (bat_tok[s][d] != ser_tok[s][d] || pd > 2e-3f) {
                            std::fprintf(stderr,
                                         "FAIL batch_slots mismatch slot=%d d=%d: bat=(%d,%.5f) ser=(%d,%.5f)\n",
                                         s, d, bat_tok[s][d], bat_prob[s][d], ser_tok[s][d], ser_prob[s][d]);
                            cudaFree(d_stmp);
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                    }
                }
                // Replay (hits captured CUDA graph) + copy_slot_ring(0 -> 3) check
                int32_t rep_tok[4][DFlash2Drafter::kMaxDrafts] = {};
                float rep_prob[4][DFlash2Drafter::kMaxDrafts] = {};
                for (int s = 0; s < 4; ++s) {
                    items[s].n_new = 0;
                    items[s].pos0 = pre_lens[s] + new_lens[s];
                    items[s].taps_in_batch = false;
                    items[s].out_drafts = rep_tok[s];
                    items[s].out_probs = rep_prob[s];
                }
                if (!df_bat.draft_slots(items, 4, nd_bat, berr) ||
                    !df_bat.draft_slots(items, 4, nd_bat, berr)) {
                    std::fprintf(stderr, "FAIL batch_slots graph replay: %s\n", berr.c_str());
                    cudaFree(d_stmp);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                if (!df_bat.copy_slot_ring(0, 3, berr)) {
                    std::fprintf(stderr, "FAIL batch_slots copy_slot_ring: %s\n", berr.c_str());
                    cudaFree(d_stmp);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                int32_t c0[DFlash2Drafter::kMaxDrafts] = {}, c3[DFlash2Drafter::kMaxDrafts] = {};
                float p0[DFlash2Drafter::kMaxDrafts] = {}, p3[DFlash2Drafter::kMaxDrafts] = {};
                df_bat.set_max_drafts(nd_bat);
                df_bat.set_active_slot(0);
                const bool ok0 = df_bat.draft(nullptr, 0, pre_lens[0], anchors[0], c0, p0, berr);
                df_bat.set_active_slot(3);
                const bool ok3 = df_bat.draft(nullptr, 0, pre_lens[0], anchors[0], c3, p3, berr);
                if (!ok0 || !ok3) {
                    std::fprintf(stderr, "FAIL batch_slots copy verify: %s\n", berr.c_str());
                    cudaFree(d_stmp);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                for (int d = 0; d < nd_bat; ++d) {
                    if (c0[d] != c3[d] || std::fabs(p0[d] - p3[d]) > 1e-6f) {
                        std::fprintf(stderr, "FAIL batch_slots copy_slot_ring diff d=%d: %d vs %d\n", d, c0[d], c3[d]);
                        cudaFree(d_stmp);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                }
                cudaFree(d_stmp);
                std::fprintf(stderr,
                             "[PASS] batch_slots(causal=%d, S=4, nd=3): 12/12 exact token match vs serial "
                             "(max_pdiff=%.6f), graph replay + copy_slot_ring OK\n",
                             is_causal ? 1 : 0, max_pdiff);
            }

            // P1-C1: Mixed-batch Leviathan stochastic sampling + BatchDFlash2DrawContext + Captured Graph live RNG
            // replay, plus P1-C4 total_ctx 16-bucket padding & 0xFF sentinel isolation.
            if (is_causal) {
                struct WideGuard {
                    ~WideGuard() noexcept { strata::poly::cuda_batch_df2_wide_override(-1); }
                } wide_guard;

                for (int mode = 0; mode < 2; ++mode) {
                    const bool wide_mode = (mode == 0);
                    strata::poly::cuda_batch_df2_wide_override(wide_mode ? 16 : 0);

                    DFlash2Drafter df_lev;
                    std::string lerr;
                    DFlash2Drafter::LoadOptions lopt;
                    lopt.quant = DFlash2Drafter::WeightQuant::kBF16;
                    lopt.target_n_layer = 4;
                    lopt.target_n_embd = N;
                    lopt.target_n_vocab = ref.V;
                    if (!df_lev.load(tmpdir.string(), 0, lerr, lopt) ||
                        !df_lev.bind_device_embed(d_emb, 0u, ref.V, lerr) ||
                        !df_lev.bind_head(d_head, 0u, ref.V, {}, lerr) ||
                        !df_lev.ensure_slot_rings(4, lerr)) {
                        std::fprintf(stderr, "FAIL batch_lev(%s) setup: %s\n", wide_mode ? "wide" : "legacy",
                                     lerr.c_str());
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    const int pre_lens[4] = {10, 12, 14, 16};
                    const int32_t anchors[4] = {5, 19, 37, 51};
                    float* d_stmp = nullptr;
                    cudaMalloc(&d_stmp, 24u * (size_t) TAP_N * sizeof(float));
                    for (int s = 0; s < 4; ++s) {
                        std::vector<float> sp((size_t) pre_lens[s] * TAP_N);
                        for (float& x : sp) x = rng.uniform(-0.35f, 0.35f);
                        cudaMemcpy(d_stmp, sp.data(), sp.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaDeviceSynchronize();
                        if (!df_lev.context_slot(s, d_stmp, pre_lens[s], 0, lerr)) {
                            std::fprintf(stderr, "FAIL batch_lev context_slot %d: %s\n", s, lerr.c_str());
                            cudaFree(d_stmp);
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                    }
                    cudaFree(d_stmp);

                    constexpr int kStride = 7;
                    constexpr int kNd = 5;
                    DFlash2Drafter::BatchSlotReq reqs[4]{};
                    for (int s = 0; s < 4; ++s) {
                        reqs[s].slot = s;
                        reqs[s].n_new = 0;
                        reqs[s].row_off = 0;
                        reqs[s].pos0 = pre_lens[s];
                        reqs[s].anchor = anchors[s];
                    }

                    // 1. Greedy baseline with bctx.active == false
                    strata::poly::BatchDFlash2DrawGuard bguard;
                    auto& bctx = strata::poly::batch_dflash2_draw_context();
                    bctx.clear();
                    std::vector<int32_t> gr_tok(4 * kStride, -1);
                    std::vector<float> gr_prob(4 * kStride, -1.0f);
                    if (!df_lev.draft_batch(nullptr, reqs, 4, gr_tok.data(), gr_prob.data(), kStride, lerr, kNd)) {
                        std::fprintf(stderr, "FAIL batch_lev(%s) greedy: %s\n", wide_mode ? "wide" : "legacy",
                                     lerr.c_str());
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    if (bctx.valid) {
                        std::fprintf(stderr, "FAIL batch_lev(%s): bctx.valid set when active==false\n",
                                     wide_mode ? "wide" : "legacy");
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    const int64_t cap_greedy = df_lev.batch_slot_graph_captures;

                    // 2. Mixed batch: slots 0 & 2 stochastic (T=1.5, T=2.0), slots 1 & 3 greedy (T=0)
                    auto setup_bctx = [&](uint64_t ctr0, uint64_t ctr2) {
                        bctx.clear();
                        bctx.active = true;
                        bctx.n_reqs = 4;
                        bctx.chunk_off = 0;
                        bctx.draw_temp[0] = 1.5f;
                        bctx.seed[0] = 0x1122334455667788ull;
                        bctx.counter[0] = ctr0;
                        bctx.draw_temp[1] = 0.0f;
                        bctx.draw_temp[2] = 2.0f;
                        bctx.seed[2] = 0x8877665544332211ull;
                        bctx.counter[2] = ctr2;
                        bctx.draw_temp[3] = 0.0f;
                    };

                    std::vector<int32_t> st_tok1(4 * kStride, -1), st_tok2(4 * kStride, -1);
                    std::vector<float> st_prob1(4 * kStride, 0.0f), st_prob2(4 * kStride, 0.0f);
                    setup_bctx(10u, 20u);
                    if (!df_lev.draft_batch(nullptr, reqs, 4, st_tok1.data(), st_prob1.data(), kStride, lerr, kNd)) {
                        std::fprintf(stderr, "FAIL batch_lev(%s) stoch r1: %s\n", wide_mode ? "wide" : "legacy",
                                     lerr.c_str());
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    const int64_t cap_stoch = df_lev.batch_slot_graph_captures;
                    const int64_t hit_stoch0 = df_lev.batch_slot_graph_hits;
                    if (cap_stoch != cap_greedy + 1 || !bctx.valid || bctx.stride_d != kStride ||
                        bctx.top_k != DFlash2Drafter::kTopK) {
                        std::fprintf(stderr,
                                     "FAIL batch_lev(%s) r1 meta: cap=%lld(want %lld) valid=%d stride=%d topk=%d\n",
                                     wide_mode ? "wide" : "legacy", (long long) cap_stoch, (long long) (cap_greedy + 1),
                                     (int) bctx.valid, bctx.stride_d, bctx.top_k);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    // Verify greedy slots 1 & 3 match greedy baseline bit-for-bit, and stochastic slots 0 & 2 have
                    // valid normalized q_p, sampled token in q_ids, and zeroed [kNd..kStride) tail.
                    std::vector<int32_t> r1_qids(4 * kStride * DFlash2Drafter::kTopK);
                    std::vector<float> r1_qp(4 * kStride * DFlash2Drafter::kTopK);
                    std::memcpy(r1_qids.data(), bctx.q_ids, r1_qids.size() * sizeof(int32_t));
                    std::memcpy(r1_qp.data(), bctx.q_p, r1_qp.size() * sizeof(float));
                    for (int s : {1, 3}) {
                        for (int d = 0; d < kNd; ++d) {
                            if (st_tok1[(size_t) s * kStride + d] != gr_tok[(size_t) s * kStride + d] ||
                                st_prob1[(size_t) s * kStride + d] != gr_prob[(size_t) s * kStride + d]) {
                                std::fprintf(stderr, "FAIL batch_lev(%s) greedy slot %d d=%d diverged\n",
                                             wide_mode ? "wide" : "legacy", s, d);
                                cudaFree(d_emb);
                                cudaFree(d_head);
                                cudaFree(d_taps);
                                return false;
                            }
                        }
                    }
                    for (int s : {0, 2}) {
                        for (int d = 0; d < kNd; ++d) {
                            const size_t base = ((size_t) s * kStride + (size_t) d) * DFlash2Drafter::kTopK;
                            float sum_p = 0.0f;
                            bool found = false;
                            const int32_t picked = st_tok1[(size_t) s * kStride + d];
                            for (int k = 0; k < DFlash2Drafter::kTopK; ++k) {
                                const float pj = bctx.q_p[base + k];
                                if (!std::isfinite(pj) || pj < 0.0f) {
                                    std::fprintf(stderr, "FAIL batch_lev(%s) negative/nan q_p slot=%d d=%d k=%d\n",
                                                 wide_mode ? "wide" : "legacy", s, d, k);
                                    cudaFree(d_emb);
                                    cudaFree(d_head);
                                    cudaFree(d_taps);
                                    return false;
                                }
                                sum_p += pj;
                                if (bctx.q_ids[base + k] == picked && pj > 0.0f) found = true;
                            }
                            if (std::fabs(sum_p - 1.0f) > 1e-4f || !found) {
                                std::fprintf(stderr,
                                             "FAIL batch_lev(%s) slot=%d d=%d sum_p=%.6f found=%d picked=%d\n",
                                             wide_mode ? "wide" : "legacy", s, d, sum_p, (int) found, picked);
                                cudaFree(d_emb);
                                cudaFree(d_head);
                                cudaFree(d_taps);
                                return false;
                            }
                        }
                        for (int d = kNd; d < kStride; ++d) {
                            const size_t base = ((size_t) s * kStride + (size_t) d) * DFlash2Drafter::kTopK;
                            for (int k = 0; k < DFlash2Drafter::kTopK; ++k) {
                                if (bctx.q_ids[base + k] != 0 || bctx.q_p[base + k] != 0.0f) {
                                    std::fprintf(stderr, "FAIL batch_lev(%s) tail not zeroed slot=%d d=%d\n",
                                                 wide_mode ? "wide" : "legacy", s, d);
                                    cudaFree(d_emb);
                                    cudaFree(d_head);
                                    cudaFree(d_taps);
                                    return false;
                                }
                            }
                        }
                    }

                    // 3. Graph replay with IDENTICAL seed/counter -> must replay cached graph & be bit-identical
                    setup_bctx(10u, 20u);
                    if (!df_lev.draft_batch(nullptr, reqs, 4, st_tok2.data(), st_prob2.data(), kStride, lerr, kNd) ||
                        df_lev.batch_slot_graph_captures != cap_stoch ||
                        df_lev.batch_slot_graph_hits != hit_stoch0 + 1) {
                        std::fprintf(stderr, "FAIL batch_lev(%s) deterministic graph replay: %s\n",
                                     wide_mode ? "wide" : "legacy", lerr.c_str());
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    if (st_tok2 != st_tok1 ||
                        std::memcmp(bctx.q_ids, r1_qids.data(), r1_qids.size() * sizeof(int32_t)) != 0 ||
                        std::memcmp(bctx.q_p, r1_qp.data(), r1_qp.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "FAIL batch_lev(%s) same seed/counter not bit-identical\n",
                                     wide_mode ? "wide" : "legacy");
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }

                    // 4. Graph replay across 8 distinct counters -> MUST replay same graph and produce fresh draws
                    bool diff_slot0 = false, diff_slot2 = false;
                    for (int rep = 1; rep <= 8; ++rep) {
                        setup_bctx(10u + (uint64_t) rep * 137u, 20u + (uint64_t) rep * 251u);
                        std::vector<int32_t> rt(4 * kStride, -1);
                        std::vector<float> rp(4 * kStride, 0.0f);
                        if (!df_lev.draft_batch(nullptr, reqs, 4, rt.data(), rp.data(), kStride, lerr, kNd) ||
                            df_lev.batch_slot_graph_captures != cap_stoch ||
                            df_lev.batch_slot_graph_hits != hit_stoch0 + 1 + rep) {
                            std::fprintf(stderr, "FAIL batch_lev(%s) live-RNG replay %d: %s\n",
                                         wide_mode ? "wide" : "legacy", rep, lerr.c_str());
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                        for (int d = 0; d < kNd; ++d) {
                            if (rt[0 * kStride + d] != st_tok1[0 * kStride + d]) diff_slot0 = true;
                            if (rt[2 * kStride + d] != st_tok1[2 * kStride + d]) diff_slot2 = true;
                            if (rt[1 * kStride + d] != gr_tok[1 * kStride + d] ||
                                rt[3 * kStride + d] != gr_tok[3 * kStride + d]) {
                                std::fprintf(stderr, "FAIL batch_lev(%s) greedy slot drifted on rep %d\n",
                                             wide_mode ? "wide" : "legacy", rep);
                                cudaFree(d_emb);
                                cudaFree(d_head);
                                cudaFree(d_taps);
                                return false;
                            }
                        }
                    }
                    if (!diff_slot0 || !diff_slot2) {
                        std::fprintf(stderr,
                                     "FAIL batch_lev(%s): captured graph replayed stale RNG (diff0=%d diff2=%d)\n",
                                     wide_mode ? "wide" : "legacy", (int) diff_slot0, (int) diff_slot2);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }

                    // 4.5. Solo vs Batch stochastic parity (slot 0: identical anchor/taps/temp/seed/counter ->
                    // same sampled tokens, same top-16 q_ids, matching q_p).
                    {
                        DFlash2Drafter df_solo;
                        std::string serr;
                        if (!df_solo.load(tmpdir.string(), 0, serr, lopt) ||
                            !df_solo.bind_device_embed(d_emb, 0u, ref.V, serr) ||
                            !df_solo.bind_head(d_head, 0u, ref.V, {}, serr)) {
                            std::fprintf(stderr, "FAIL batch_lev(%s) solo setup: %s\n",
                                         wide_mode ? "wide" : "legacy", serr.c_str());
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                        // Copy exact slot 0 KV ring from df_lev -> df_solo so both see identical history.
                        std::vector<uint8_t> ring0(df_lev.slot_ring_bytes());
                        int32_t ep0 = 0;
                        if (!df_lev.save_slot_ring_host(0, ring0.data(), ep0, serr) ||
                            !df_solo.load_slot_ring_host(0, ring0.data(), ep0, serr)) {
                            std::fprintf(stderr, "FAIL batch_lev(%s) solo ring copy: %s\n",
                                         wide_mode ? "wide" : "legacy", serr.c_str());
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                        df_solo.set_max_drafts(kNd);
                        auto& sctx = strata::poly::dflash2_draw_context();
                        struct SoloDrawGuard {
                            strata::poly::DFlash2DrawContext& c;
                            ~SoloDrawGuard() noexcept { c.clear(); }
                        } sguard{sctx};
                        sctx.clear();
                        sctx.temperature = 1.5f;
                        sctx.seed = 0x1122334455667788ull;
                        sctx.counter = 10u;
                        std::vector<int32_t> solo_tok(DFlash2Drafter::kMaxBlockDrafts, -1);
                        std::vector<float> solo_prob(DFlash2Drafter::kMaxBlockDrafts, 0.0f);
                        if (!df_solo.draft(nullptr, 0, pre_lens[0], anchors[0], solo_tok.data(), solo_prob.data(), serr) ||
                            !sctx.valid || sctx.n_drafts != kNd) {
                            std::fprintf(stderr, "FAIL batch_lev(%s) solo draft: %s (valid=%d nd=%d)\n",
                                         wide_mode ? "wide" : "legacy", serr.c_str(), (int) sctx.valid, sctx.n_drafts);
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                        float max_solo_qp = 0.0f;
                        for (int d = 0; d < kNd; ++d) {
                            if (solo_tok[d] != st_tok1[d]) {
                                std::fprintf(stderr,
                                             "FAIL batch_lev(%s) solo vs batch tok mismatch d=%d: solo=%d batch=%d\n",
                                             wide_mode ? "wide" : "legacy", d, solo_tok[d], st_tok1[d]);
                                cudaFree(d_emb);
                                cudaFree(d_head);
                                cudaFree(d_taps);
                                return false;
                            }
                            const size_t sb = (size_t) d * DFlash2Drafter::kTopK;
                            for (int k = 0; k < DFlash2Drafter::kTopK; ++k) {
                                if (sctx.q_ids[sb + k] != r1_qids[sb + k]) {
                                    std::fprintf(stderr,
                                                 "FAIL batch_lev(%s) solo vs batch q_id mismatch d=%d k=%d: %d vs %d\n",
                                                 wide_mode ? "wide" : "legacy", d, k, sctx.q_ids[sb + k],
                                                 r1_qids[sb + k]);
                                    cudaFree(d_emb);
                                    cudaFree(d_head);
                                    cudaFree(d_taps);
                                    return false;
                                }
                                max_solo_qp = std::max(max_solo_qp, std::fabs(sctx.q_p[sb + k] - r1_qp[sb + k]));
                            }
                        }
                        if (max_solo_qp > 1e-4f) {
                            std::fprintf(stderr, "FAIL batch_lev(%s) solo vs batch q_p max_diff=%.6f > 1e-4\n",
                                         wide_mode ? "wide" : "legacy", max_solo_qp);
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                    }

                    // 4.6. Same captured Graph role swap: slots 0/2 become greedy (T=0) and slots 1/3 become
                    // stochastic (T=1.5/2.0) — MUST reuse exact same captured graph (0 recaptures).
                    {
                        bctx.clear();
                        bctx.active = true;
                        bctx.n_reqs = 4;
                        bctx.chunk_off = 0;
                        bctx.draw_temp[0] = 0.0f;
                        bctx.draw_temp[1] = 1.5f;
                        bctx.seed[1] = 0x554433221100ffeeull;
                        bctx.counter[1] = 77u;
                        bctx.draw_temp[2] = 0.0f;
                        bctx.draw_temp[3] = 2.0f;
                        bctx.seed[3] = 0x9988776655443322ull;
                        bctx.counter[3] = 88u;
                        std::vector<int32_t> sw_tok(4 * kStride, -1);
                        std::vector<float> sw_prob(4 * kStride, 0.0f);
                        const int64_t hits_before_swap = df_lev.batch_slot_graph_hits;
                        if (!df_lev.draft_batch(nullptr, reqs, 4, sw_tok.data(), sw_prob.data(), kStride, lerr, kNd) ||
                            !bctx.valid || df_lev.batch_slot_graph_captures != cap_stoch ||
                            (cap_stoch > cap_greedy && df_lev.batch_slot_graph_hits != hits_before_swap + 1)) {
                            std::fprintf(stderr, "FAIL batch_lev(%s) role-swap replay: %s\n",
                                         wide_mode ? "wide" : "legacy", lerr.c_str());
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                        for (int s : {0, 2}) {
                            for (int d = 0; d < kNd; ++d) {
                                if (sw_tok[(size_t) s * kStride + d] != gr_tok[(size_t) s * kStride + d] ||
                                    sw_prob[(size_t) s * kStride + d] != gr_prob[(size_t) s * kStride + d]) {
                                    std::fprintf(stderr,
                                                 "FAIL batch_lev(%s) role-swap greedy slot %d d=%d diverged\n",
                                                 wide_mode ? "wide" : "legacy", s, d);
                                    cudaFree(d_emb);
                                    cudaFree(d_head);
                                    cudaFree(d_taps);
                                    return false;
                                }
                            }
                        }
                        for (int s : {1, 3}) {
                            for (int d = 0; d < kNd; ++d) {
                                const size_t base = ((size_t) s * kStride + (size_t) d) * DFlash2Drafter::kTopK;
                                float sp = 0.0f;
                                bool found = false;
                                const int32_t pk = sw_tok[(size_t) s * kStride + d];
                                for (int k = 0; k < DFlash2Drafter::kTopK; ++k) {
                                    sp += bctx.q_p[base + k];
                                    if (bctx.q_ids[base + k] == pk && bctx.q_p[base + k] > 0.0f) found = true;
                                }
                                if (std::fabs(sp - 1.0f) > 1e-4f || !found) {
                                    std::fprintf(stderr,
                                                 "FAIL batch_lev(%s) role-swap stoch slot %d d=%d sp=%.5f found=%d\n",
                                                 wide_mode ? "wide" : "legacy", s, d, sp, (int) found);
                                    cudaFree(d_emb);
                                    cudaFree(d_head);
                                    cudaFree(d_taps);
                                    return false;
                                }
                            }
                        }
                    }

                    // 5. Return to greedy (bctx.active == false) -> must hit original greedy graph, 0 recapture
                    bctx.clear();
                    std::vector<int32_t> gr_tok2(4 * kStride, -1);
                    std::vector<float> gr_prob2(4 * kStride, -1.0f);
                    if (!df_lev.draft_batch(nullptr, reqs, 4, gr_tok2.data(), gr_prob2.data(), kStride, lerr, kNd) ||
                        df_lev.batch_slot_graph_captures != cap_stoch || gr_tok2 != gr_tok) {
                        std::fprintf(stderr, "FAIL batch_lev(%s) return-to-greedy graph reuse failed\n",
                                     wide_mode ? "wide" : "legacy");
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    std::fprintf(stderr,
                                 "[PASS] batch_leviathan(%s, mixed 2 stoch + 2 greedy, stride=%d nd=%d): "
                                 "valid/q_p/tail/solo-parity/role-swap/Philox-det/Graph-live-RNG-replay OK\n",
                                 wide_mode ? "wide" : "legacy", kStride, kNd);
                }

                // P1-C4-ctx (non-NVFP4 guard): verify non-NVFP4 BF16 wide does NOT trigger 16-bucket padding
                // (exact serial parity, 0 idle slot pollution, distinct graphs for total_ctx=5 vs 7; HIP/GRAPHS=0 safe).
                {
                    strata::poly::cuda_batch_df2_wide_override(16);
                    DFlash2Drafter df_pad, df_ref;
                    std::string perr;
                    DFlash2Drafter::LoadOptions popt;
                    popt.quant = DFlash2Drafter::WeightQuant::kBF16;
                    popt.target_n_layer = 4;
                    popt.target_n_embd = N;
                    popt.target_n_vocab = ref.V;
                    if (!df_pad.load(tmpdir.string(), 0, perr, popt) ||
                        !df_pad.bind_device_embed(d_emb, 0u, ref.V, perr) ||
                        !df_pad.bind_head(d_head, 0u, ref.V, {}, perr) ||
                        !df_pad.ensure_slot_rings(3, perr) ||
                        !df_ref.load(tmpdir.string(), 0, perr, popt) ||
                        !df_ref.bind_device_embed(d_emb, 0u, ref.V, perr) ||
                        !df_ref.bind_head(d_head, 0u, ref.V, {}, perr) ||
                        !df_ref.ensure_slot_rings(3, perr)) {
                        std::fprintf(stderr, "FAIL ctx16_non_nv4 setup: %s\n", perr.c_str());
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    if (!df_pad.wide_batch_supported()) {
                        std::fprintf(stderr, "[SKIP] ctx16_non_nv4: wide_batch_supported()==false\n");
                    } else {
                        const int pre3[3] = {10, 12, 14};
                        std::vector<float> extra_taps(16u * (size_t) TAP_N);
                        for (float& x : extra_taps) x = rng.uniform(-0.35f, 0.35f);
                        float* d_ext = nullptr;
                        cudaMalloc(&d_ext, extra_taps.size() * sizeof(float));
                        cudaMemcpy(d_ext, extra_taps.data(), extra_taps.size() * sizeof(float), cudaMemcpyHostToDevice);
                        for (int s = 0; s < 3; ++s) {
                            std::vector<float> sp((size_t) pre3[s] * TAP_N);
                            for (float& x : sp) x = rng.uniform(-0.35f, 0.35f);
                            float* d_p = nullptr;
                            cudaMalloc(&d_p, sp.size() * sizeof(float));
                            cudaMemcpy(d_p, sp.data(), sp.size() * sizeof(float), cudaMemcpyHostToDevice);
                            cudaDeviceSynchronize();
                            const bool okp = df_pad.context_slot(s, d_p, pre3[s], 0, perr) &&
                                             df_ref.context_slot(s, d_p, pre3[s], 0, perr);
                            cudaFree(d_p);
                            if (!okp) {
                                std::fprintf(stderr, "FAIL ctx16_non_nv4 seed slot %d: %s\n", s, perr.c_str());
                                cudaFree(d_ext);
                                cudaFree(d_emb);
                                cudaFree(d_head);
                                cudaFree(d_taps);
                                return false;
                            }
                        }

                        const size_t rbytes = df_pad.slot_ring_bytes();
                        std::vector<uint8_t> idle_before(rbytes), idle_after(rbytes);
                        int32_t idle_ep0 = 0, idle_ep1 = 0;
                        if (!df_pad.save_slot_ring_host(2, idle_before.data(), idle_ep0, perr)) {
                            std::fprintf(stderr, "FAIL ctx16_non_nv4 save idle before: %s\n", perr.c_str());
                            cudaFree(d_ext);
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }

                        auto run_ctx_round = [&](int n0, int n1, int pos0_s0, int pos0_s1, int32_t a0, int32_t a1,
                                                 int64_t& caps_out, int64_t& hits_out) -> bool {
                            constexpr int kNd = 4;
                            int32_t bt[2][DFlash2Drafter::kMaxDrafts] = {};
                            float bp[2][DFlash2Drafter::kMaxDrafts] = {};
                            DFlash2Drafter::BatchSlotItem items[2]{};
                            items[0] = {0, d_ext, n0, pos0_s0, a0, bt[0], bp[0], false};
                            items[1] = {1, d_ext + (size_t) n0 * TAP_N, n1, pos0_s1, a1, bt[1], bp[1], false};
                            if (!df_pad.draft_slots(items, 2, kNd, perr)) {
                                std::fprintf(stderr, "FAIL ctx16_non_nv4 draft_slots(%d+%d): %s\n", n0, n1,
                                             perr.c_str());
                                return false;
                            }
                            caps_out = df_pad.batch_slot_graph_captures;
                            hits_out = df_pad.batch_slot_graph_hits;

                            df_ref.set_max_drafts(kNd);
                            int32_t rt[2][DFlash2Drafter::kMaxDrafts] = {};
                            float rp[2][DFlash2Drafter::kMaxDrafts] = {};
                            if (!df_ref.draft_slot(0, d_ext, n0, pos0_s0, a0, rt[0], rp[0], perr) ||
                                !df_ref.draft_slot(1, d_ext + (size_t) n0 * TAP_N, n1, pos0_s1, a1, rt[1], rp[1],
                                                   perr)) {
                                std::fprintf(stderr, "FAIL ctx16_non_nv4 serial ref(%d+%d): %s\n", n0, n1,
                                             perr.c_str());
                                return false;
                            }
                            for (int s = 0; s < 2; ++s) {
                                for (int d = 0; d < kNd; ++d) {
                                    if (bt[s][d] != rt[s][d] || std::fabs(bp[s][d] - rp[s][d]) > 1e-3f) {
                                        std::fprintf(stderr,
                                                     "FAIL ctx16_non_nv4(%d+%d) slot=%d d=%d: bat=(%d,%.5f) ref=(%d,%.5f)\n",
                                                     n0, n1, s, d, bt[s][d], bp[s][d], rt[s][d], rp[s][d]);
                                        return false;
                                    }
                                }
                            }
                            const size_t tag_bytes = (size_t) DFlash2Drafter::kRing * sizeof(int64_t);
                            std::vector<uint8_t> sp_pad(rbytes), sp_ref(rbytes);
                            int32_t ep_pad = 0, ep_ref = 0;
                            for (int s = 0; s < 2; ++s) {
                                if (!df_pad.save_slot_ring_host(s, sp_pad.data(), ep_pad, perr) ||
                                    !df_ref.save_slot_ring_host(s, sp_ref.data(), ep_ref, perr)) {
                                    std::fprintf(stderr, "FAIL ctx16_non_nv4 save slot %d: %s\n", s, perr.c_str());
                                    return false;
                                }
                                if (ep_pad != ep_ref ||
                                    std::memcmp(sp_pad.data() + (rbytes - tag_bytes),
                                                sp_ref.data() + (rbytes - tag_bytes), tag_bytes) != 0) {
                                    std::fprintf(stderr, "FAIL ctx16_non_nv4 tag mismatch on slot %d\n", s);
                                    return false;
                                }
                            }
                            if (!df_pad.save_slot_ring_host(2, idle_after.data(), idle_ep1, perr) ||
                                idle_ep1 != idle_ep0 || idle_after != idle_before) {
                                std::fprintf(stderr, "FAIL ctx16_non_nv4 idle slot 2 ring polluted!\n");
                                return false;
                            }
                            return true;
                        };

                        int64_t cap_a = 0, hit_a = 0, cap_b = 0, hit_b = 0;
                        // Round A: total_ctx = 5, Round B: total_ctx = 7 -> non-NVFP4 BF16 must NOT 16-bucket!
                        if (!run_ctx_round(2, 3, pre3[0], pre3[1], 7, 23, cap_a, hit_a)) {
                            cudaFree(d_ext);
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                        if (!run_ctx_round(3, 4, pre3[0] + 2, pre3[1] + 3, 11, 29, cap_b, hit_b)) {
                            cudaFree(d_ext);
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                        if (cap_a > 0 && (cap_b != cap_a + 1 || hit_b != hit_a)) {
                            std::fprintf(stderr,
                                         "FAIL ctx16_non_nv4 unexpectedly bucketed non-NVFP4 BF16 (cap=%lld->%lld hit=%lld->%lld)\n",
                                         (long long) cap_a, (long long) cap_b, (long long) hit_a, (long long) hit_b);
                            cudaFree(d_ext);
                            cudaFree(d_emb);
                            cudaFree(d_head);
                            cudaFree(d_taps);
                            return false;
                        }
                        cudaFree(d_ext);
                        std::fprintf(stderr,
                                     "[PASS] ctx16_non_nv4(BF16 total_ctx=5->7): exact parity, 0 idle pollution, "
                                     "no 16-bucket inflation (cap=%lld->%lld)\n",
                                     (long long) cap_a, (long long) cap_b);
                    }
                }
            }

            // Lazy per-slot ring allocation check (0 extra VRAM on ensure_slot_rings; on-demand alloc per slot).
            if (is_causal) {
                DFlash2Drafter::LoadOptions opt;
                opt.quant = DFlash2Drafter::WeightQuant::kQ4_0;
                DFlash2Drafter df_lz;
                std::string lerr;
                if (!df_lz.load(tmpdir.string(), 0, lerr, opt) ||
                    !df_lz.bind_device_embed(d_emb, 0u, ref.V, lerr) ||
                    !df_lz.bind_head(d_head, 0u, ref.V, {}, lerr)) {
                    std::fprintf(stderr, "FAIL lazy_rings load/bind: %s\n", lerr.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                const uint64_t vram0 = df_lz.vram_bytes();
                const size_t rbytes = df_lz.slot_ring_bytes();
                static_assert(DFlash2Drafter::kMaxSlotRings >= 9, "kMaxSlotRings must cover slot 0 + --batch 8");
                if (df_lz.ensure_slot_rings(DFlash2Drafter::kMaxSlotRings + 1, lerr)) {
                    std::fprintf(stderr, "FAIL lazy_rings accepted n_slots > kMaxSlotRings (%d)\n",
                                 DFlash2Drafter::kMaxSlotRings + 1);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                if (!df_lz.ensure_slot_rings(9, lerr) || df_lz.num_slot_rings() != 9 ||
                    !df_lz.has_slot_ring(0) || df_lz.vram_bytes() != vram0) {
                    std::fprintf(stderr, "FAIL lazy_rings ensure_slot_rings(9): n=%d vram=%llu vs %llu (%s)\n",
                                 df_lz.num_slot_rings(), (unsigned long long) df_lz.vram_bytes(),
                                 (unsigned long long) vram0, lerr.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                for (int s = 1; s < 9; ++s) {
                    if (df_lz.has_slot_ring(s)) {
                        std::fprintf(stderr, "FAIL lazy_rings slot %d eagerly allocated\n", s);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                }
                // reset_slot & copy_slot_ring from unallocated slot must remain 0-allocation no-ops.
                df_lz.reset_slot(3);
                if (!df_lz.copy_slot_ring(3, 4, lerr) || df_lz.has_slot_ring(3) || df_lz.has_slot_ring(4) ||
                    df_lz.vram_bytes() != vram0) {
                    std::fprintf(stderr, "FAIL lazy_rings unallocated reset/copy allocated VRAM\n");
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                // save_slot_ring_host on unallocated slot fails cleanly.
                std::vector<uint8_t> hbuf(rbytes, 0);
                int32_t ep = 0;
                if (df_lz.save_slot_ring_host(6, hbuf.data(), ep, lerr)) {
                    std::fprintf(stderr, "FAIL lazy_rings save_slot_ring_host succeeded on unallocated slot\n");
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                // context_slot(2) allocates ONLY slot 2; copy_slot_ring(2->5) allocates slot 5; load(6) allocates slot 6.
                if (!df_lz.context_slot(2, d_taps, n_pre, 0, lerr) || !df_lz.has_slot_ring(2) ||
                    df_lz.has_slot_ring(1) || df_lz.vram_bytes() != vram0 + rbytes) {
                    std::fprintf(stderr, "FAIL lazy_rings context_slot(2): %s\n", lerr.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                if (!df_lz.copy_slot_ring(2, 5, lerr) || !df_lz.has_slot_ring(5) ||
                    df_lz.vram_bytes() != vram0 + 2u * rbytes) {
                    std::fprintf(stderr, "FAIL lazy_rings copy_slot_ring(2->5): %s\n", lerr.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                if (!df_lz.save_slot_ring_host(5, hbuf.data(), ep, lerr) ||
                    !df_lz.load_slot_ring_host(6, hbuf.data(), ep, lerr) || !df_lz.has_slot_ring(6) ||
                    df_lz.vram_bytes() != vram0 + 3u * rbytes) {
                    std::fprintf(stderr, "FAIL lazy_rings save/load(5->6): %s\n", lerr.c_str());
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr, "[PASS] lazy_slot_rings: 0 B on ensure_slot_rings(9), exact +1/+2/+3*slot_ring_bytes on touch\n");
            }

            // PDL KV-ring parity (STRATA_POLY_DF2_PDL=1 vs =0): verifies bit-exact parity across solo
            // (kv_ring_kernel FP32 + kv_ring_bf16_kernel BF16 + save_spec_kv_* via draft_chain) and
            // batched multi-slot (kv_ring_slots_kernel legacy + kv_ring_slots_indirect_kernel wide, FP32 & BF16)
            // across both graph capture and graph replay.
            if (is_causal) {
                struct WideGuard {
                    ~WideGuard() noexcept { strata::poly::cuda_batch_df2_wide_override(-1); }
                } wide_guard;

                DFlash2Drafter::LoadOptions popt;
                popt.quant = DFlash2Drafter::WeightQuant::kBF16;
                popt.target_n_layer = 4;
                popt.target_n_embd = N;
                popt.target_n_vocab = ref.V;

                struct SoloPdlOut {
                    int32_t t1[7] = {}, t2[7] = {}, ct[7] = {};
                    float p1[7] = {}, p2[7] = {}, cp[7] = {};
                    bool chained = false;
                    std::vector<float> h2;
                    std::vector<uint8_t> ring;
                    int32_t epoch = 0;
                };
                auto run_solo_pdl = [&](bool pdl_on, bool kv_bf16, SoloPdlOut& out, std::string& perr) -> bool {
                    ScopedEnv env_pdl("STRATA_POLY_DF2_PDL", pdl_on ? "1" : "0");
                    ScopedEnv env_kv("STRATA_POLY_DF2_KV_BF16", kv_bf16 ? "1" : "0");
                    DFlash2Drafter df;
                    if (!df.load(tmpdir.string(), 0, perr, popt) ||
                        !df.bind_device_embed(d_emb, 0u, ref.V, perr) ||
                        !df.bind_head(d_head, 0u, ref.V, {}, perr) ||
                        !df.prepare(df.landing(), perr) ||
                        !df.context(d_taps, n_pre, 0, perr)) {
                        return false;
                    }
                    cudaMemcpy(df.landing(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4,
                               cudaMemcpyHostToDevice);
                    if (!df.draft(df.landing(), n_new, n_pre, anchor, out.t1, out.p1, perr)) return false;
                    cudaMemcpy(df.landing(), taps.data() + (size_t) (n_pre - n_new) * TAP_N, (size_t) n_new * TAP_N * 4,
                               cudaMemcpyHostToDevice);
                    if (!df.draft(df.landing(), n_new, n_pre + n_new, (anchor + 7) % ref.V, out.t2, out.p2, perr)) {
                        return false;
                    }
                    if (!df.debug_final_hidden(out.h2, perr)) return false;
                    out.ring.resize(df.slot_ring_bytes());
                    if (!df.save_slot_ring_host(0, out.ring.data(), out.epoch, perr)) return false;
                    if (df.chain_supported()) {
                        out.chained = true;
                        if (!df.draft_chain(n_pre + 2 * n_new + 7, out.t2[6], out.ct, out.cp, perr)) return false;
                    }
                    return true;
                };

                for (bool kv_bf16 : {false, true}) {
                    SoloPdlOut off_o, on_o;
                    std::string perr;
                    if (!run_solo_pdl(false, kv_bf16, off_o, perr) || !run_solo_pdl(true, kv_bf16, on_o, perr)) {
                        std::fprintf(stderr, "FAIL pdl_kv_ring solo(kv_bf16=%d): %s\n", kv_bf16 ? 1 : 0, perr.c_str());
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                    const bool ok_solo =
                        std::memcmp(off_o.t1, on_o.t1, sizeof(off_o.t1)) == 0 &&
                        std::memcmp(off_o.p1, on_o.p1, sizeof(off_o.p1)) == 0 &&
                        std::memcmp(off_o.t2, on_o.t2, sizeof(off_o.t2)) == 0 &&
                        std::memcmp(off_o.p2, on_o.p2, sizeof(off_o.p2)) == 0 &&
                        off_o.h2.size() == on_o.h2.size() &&
                        std::memcmp(off_o.h2.data(), on_o.h2.data(), off_o.h2.size() * sizeof(float)) == 0 &&
                        off_o.epoch == on_o.epoch && off_o.ring == on_o.ring &&
                        off_o.chained == on_o.chained &&
                        (!off_o.chained || (std::memcmp(off_o.ct, on_o.ct, sizeof(off_o.ct)) == 0 &&
                                            std::memcmp(off_o.cp, on_o.cp, sizeof(off_o.cp)) == 0));
                    if (!ok_solo) {
                        std::fprintf(stderr, "FAIL pdl_kv_ring solo(kv_bf16=%d): PDL=1 vs PDL=0 mismatch\n",
                                     kv_bf16 ? 1 : 0);
                        cudaFree(d_emb);
                        cudaFree(d_head);
                        cudaFree(d_taps);
                        return false;
                    }
                }

                // Batched multi-slot KV-ring (legacy kv_ring_slots_kernel + wide kv_ring_slots_indirect_kernel).
                constexpr int kS = 4;
                constexpr int kNd = 3;
                const int pre_lens[kS] = {10, 14, 18, 22};
                const int new_lens[kS] = {0, 1, 2, 3};
                const int32_t anchors1[kS] = {5, 19, 37, 61};
                const int32_t anchors2[kS] = {9, 23, 41, 13};
                Rng prng(0x20261231ull);
                std::vector<std::vector<float>> slot_pre(kS), slot_new1(kS), slot_new2(kS);
                for (int s = 0; s < kS; ++s) {
                    slot_pre[(size_t) s].resize((size_t) pre_lens[s] * TAP_N);
                    for (float& x : slot_pre[(size_t) s]) x = prng.uniform(-0.35f, 0.35f);
                    slot_new1[(size_t) s].resize((size_t) std::max(1, new_lens[s]) * TAP_N);
                    for (float& x : slot_new1[(size_t) s]) x = prng.uniform(-0.35f, 0.35f);
                    slot_new2[(size_t) s].resize((size_t) std::max(1, new_lens[s]) * TAP_N);
                    for (float& x : slot_new2[(size_t) s]) x = prng.uniform(-0.35f, 0.35f);
                }
                float* d_stmp = nullptr;
                cudaMalloc(&d_stmp, 32u * (size_t) TAP_N * sizeof(float));

                struct BatchPdlOut {
                    int32_t t1[kS][DFlash2Drafter::kMaxDrafts] = {};
                    float p1[kS][DFlash2Drafter::kMaxDrafts] = {};
                    int32_t t2[kS][DFlash2Drafter::kMaxDrafts] = {};
                    float p2[kS][DFlash2Drafter::kMaxDrafts] = {};
                    std::vector<uint8_t> rings[kS];
                    int32_t epochs[kS] = {};
                };
                auto run_batch_pdl = [&](bool pdl_on, bool kv_bf16, bool wide_mode, BatchPdlOut& out,
                                         std::string& perr) -> bool {
                    ScopedEnv env_pdl("STRATA_POLY_DF2_PDL", pdl_on ? "1" : "0");
                    ScopedEnv env_kv("STRATA_POLY_DF2_KV_BF16", kv_bf16 ? "1" : "0");
                    strata::poly::cuda_batch_df2_wide_override(wide_mode ? 16 : 0);
                    DFlash2Drafter df;
                    if (!df.load(tmpdir.string(), 0, perr, popt) ||
                        !df.bind_device_embed(d_emb, 0u, ref.V, perr) ||
                        !df.bind_head(d_head, 0u, ref.V, {}, perr) ||
                        !df.ensure_slot_rings(kS, perr)) {
                        return false;
                    }
                    for (int s = 0; s < kS; ++s) {
                        cudaMemcpy(d_stmp, slot_pre[(size_t) s].data(),
                                   slot_pre[(size_t) s].size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaDeviceSynchronize();
                        if (!df.context_slot(s, d_stmp, pre_lens[s], 0, perr)) return false;
                    }
                    float* btaps = df.batch_taps(perr);
                    if (!btaps) return false;
                    auto run_round = [&](const std::vector<std::vector<float>>& snew, const int32_t* anc, int pos_off,
                                         int32_t tok[kS][DFlash2Drafter::kMaxDrafts],
                                         float prob[kS][DFlash2Drafter::kMaxDrafts]) -> bool {
                        int off_rows = 0;
                        DFlash2Drafter::BatchSlotItem items[kS] = {};
                        for (int s = 0; s < kS; ++s) {
                            items[s].slot = s;
                            items[s].n_new = new_lens[s];
                            items[s].pos0 = pre_lens[s] + pos_off * new_lens[s];
                            items[s].anchor = anc[s];
                            items[s].out_drafts = tok[s];
                            items[s].out_probs = prob[s];
                            items[s].taps_in_batch = (new_lens[s] > 0);
                            if (new_lens[s] > 0) {
                                cudaMemcpy(btaps + (size_t) off_rows * TAP_N, snew[(size_t) s].data(),
                                           (size_t) new_lens[s] * TAP_N * sizeof(float), cudaMemcpyHostToDevice);
                                off_rows += new_lens[s];
                            }
                        }
                        cudaDeviceSynchronize();
                        return df.draft_slots(items, kS, kNd, perr);
                    };
                    if (!run_round(slot_new1, anchors1, 0, out.t1, out.p1) ||
                        !run_round(slot_new2, anchors2, 1, out.t2, out.p2)) {
                        return false;
                    }
                    const size_t rbytes = df.slot_ring_bytes();
                    for (int s = 0; s < kS; ++s) {
                        out.rings[s].resize(rbytes);
                        if (!df.save_slot_ring_host(s, out.rings[s].data(), out.epochs[s], perr)) return false;
                    }
                    return true;
                };

                bool batch_ok = true;
                for (bool wide_mode : {false, true}) {
                    for (bool kv_bf16 : {false, true}) {
                        BatchPdlOut off_o, on_o;
                        std::string perr;
                        if (!run_batch_pdl(false, kv_bf16, wide_mode, off_o, perr) ||
                            !run_batch_pdl(true, kv_bf16, wide_mode, on_o, perr)) {
                            std::fprintf(stderr, "FAIL pdl_kv_ring batch(wide=%d kv_bf16=%d): %s\n",
                                         wide_mode ? 1 : 0, kv_bf16 ? 1 : 0, perr.c_str());
                            batch_ok = false;
                            break;
                        }
                        bool exact =
                            std::memcmp(off_o.t1, on_o.t1, sizeof(off_o.t1)) == 0 &&
                            std::memcmp(off_o.p1, on_o.p1, sizeof(off_o.p1)) == 0 &&
                            std::memcmp(off_o.t2, on_o.t2, sizeof(off_o.t2)) == 0 &&
                            std::memcmp(off_o.p2, on_o.p2, sizeof(off_o.p2)) == 0;
                        for (int s = 0; s < kS && exact; ++s) {
                            exact = (off_o.epochs[s] == on_o.epochs[s]) && (off_o.rings[s] == on_o.rings[s]);
                        }
                        if (!exact) {
                            std::fprintf(stderr,
                                         "FAIL pdl_kv_ring batch(wide=%d kv_bf16=%d): PDL=1 vs PDL=0 mismatch\n",
                                         wide_mode ? 1 : 0, kv_bf16 ? 1 : 0);
                            batch_ok = false;
                            break;
                        }
                    }
                    if (!batch_ok) break;
                }
                cudaFree(d_stmp);
                if (!batch_ok) {
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr,
                             "[PASS] pdl_kv_ring parity (PDL=1 vs PDL=0): solo(FP32+BF16+chain) + "
                             "batch(legacy+wide, FP32+BF16, capture+replay) 100%% bit-exact\n");
            }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
            // Opt-in CUDA cuBLAS BF16 TC context projection (STRATA_POLY_DF2_CTX_CUBLAS=1) KV-ring parity test.
            if (is_causal) for (DFlash2Drafter::WeightQuant q : {DFlash2Drafter::WeightQuant::kBF16,
                                                                 DFlash2Drafter::WeightQuant::kQ8_0,
                                                                 DFlash2Drafter::WeightQuant::kQ4_0}) {
                DFlash2Drafter::LoadOptions opt;
                opt.quant = q;
                constexpr int kMaxCtxRows = 1100;
                std::vector<float> big_taps((size_t) kMaxCtxRows * TAP_N);
                {
                    Rng brng(0x20261228ull ^ (uint64_t) q);
                    for (float& x : big_taps) x = brng.uniform(-0.35f, 0.35f);
                }
                float* d_big = nullptr;
                cudaMalloc((void**) &d_big, big_taps.size() * sizeof(float));
                cudaMemcpy(d_big, big_taps.data(), big_taps.size() * sizeof(float), cudaMemcpyHostToDevice);

                DFlash2Drafter df_ref, df_got;
                std::string cerr;
                strata::poly::set_df2_ctx_cublas_for_test(0);
                bool ok_cb = df_ref.load(tmpdir.string(), 0, cerr, opt);
                strata::poly::set_df2_ctx_cublas_for_test(1);
                ok_cb = ok_cb && df_got.load(tmpdir.string(), 0, cerr, opt);
                if (!ok_cb) {
                    strata::poly::set_df2_ctx_cublas_for_test(-1);
                    std::fprintf(stderr, "FAIL df2_ctx_cublas load: %s\n", cerr.c_str());
                    cudaFree(d_big);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                df_got.warm_ctx_cublas();
                const size_t rbytes = df_ref.slot_ring_bytes();
                const size_t ring_elems = (size_t) DFlash2Drafter::kRing * (size_t) ref.NKV * 128u;
                const size_t kv_bytes = (rbytes - (size_t) DFlash2Drafter::kRing * sizeof(int64_t)) /
                                        ((size_t) df_ref.config().num_layers * 2u);
                const bool ring_is_bf16 = (kv_bytes == ring_elems * sizeof(uint16_t));
                auto decode_el = [&](const uint8_t* base, size_t idx) -> float {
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
                auto check_ctx = [&](DFlash2Drafter& a, DFlash2Drafter& b, int slot, int n_rows, int64_t pos0,
                                     bool expect_exact = false) -> bool {
                    a.reset_slot(slot);
                    b.reset_slot(slot);
                    strata::poly::set_df2_ctx_cublas_for_test(0);
                    const bool ok_a = (slot == 0) ? a.context(d_big, n_rows, pos0, cerr)
                                                  : a.context_slot(slot, d_big, n_rows, pos0, cerr);
                    strata::poly::set_df2_ctx_cublas_for_test(1);
                    const bool ok_b = (slot == 0) ? b.context(d_big, n_rows, pos0, cerr)
                                                  : b.context_slot(slot, d_big, n_rows, pos0, cerr);
                    if (!ok_a || !ok_b) {
                        std::fprintf(stderr, "FAIL df2_ctx_cublas context(slot=%d, n=%d): %s\n", slot, n_rows,
                                     cerr.c_str());
                        return false;
                    }
                    std::vector<uint8_t> ba(rbytes), bb(rbytes);
                    int32_t epa = 0, epb = 0;
                    if (!a.save_slot_ring_host(slot, ba.data(), epa, cerr) ||
                        !b.save_slot_ring_host(slot, bb.data(), epb, cerr) || epa != epb) {
                        std::fprintf(stderr, "FAIL df2_ctx_cublas save/epoch mismatch\n");
                        return false;
                    }
                    const size_t tag_off = rbytes - (size_t) DFlash2Drafter::kRing * sizeof(int64_t);
                    if (std::memcmp(ba.data() + tag_off, bb.data() + tag_off,
                                    (size_t) DFlash2Drafter::kRing * sizeof(int64_t)) != 0) {
                        std::fprintf(stderr, "FAIL df2_ctx_cublas ring tags diverged\n");
                        return false;
                    }
                    if (expect_exact || n_rows < 64) {
                        if (ba != bb) {
                            std::fprintf(stderr, "FAIL df2_ctx_cublas n=%d expected bit-exact fallback\n", n_rows);
                            return false;
                        }
                        return true;
                    }
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (int l = 0; l < df_ref.config().num_layers; ++l) {
                        for (int iv = 0; iv < 2; ++iv) {
                            const size_t poff = ((size_t) l * 2u + (size_t) iv) * kv_bytes;
                            for (int h = 0; h < ref.NKV; ++h) {
                                for (int r = 0; r < n_rows; ++r) {
                                    const size_t sl =
                                        (size_t) ((pos0 + (int64_t) r) % (int64_t) DFlash2Drafter::kRing);
                                    const size_t rbase = ((size_t) h * (size_t) DFlash2Drafter::kRing + sl) * 128u;
                                    for (int d = 0; d < 128; ++d) {
                                        const float va = decode_el(ba.data() + poff, rbase + (size_t) d);
                                        const float vb = decode_el(bb.data() + poff, rbase + (size_t) d);
                                        if (!std::isfinite(va) || !std::isfinite(vb)) return false;
                                        dot += (double) va * (double) vb;
                                        na += (double) va * (double) va;
                                        nb += (double) vb * (double) vb;
                                    }
                                }
                            }
                        }
                    }
                    const double cs = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
                    min_cos = std::min(min_cos, cs);
                    if (cs < 0.9995) {
                        std::fprintf(stderr, "FAIL df2_ctx_cublas(q=%s n=%d pos0=%lld): cos=%.6f < 0.9995\n",
                                     df_ref.weight_quant_name(), n_rows, (long long) pos0, cs);
                        return false;
                    }
                    return true;
                };
                bool cb_pass = df_ref.ensure_slot_rings(3, cerr) && df_got.ensure_slot_rings(3, cerr);
                for (int nr : {32, 64, 128, 300}) {
                    cb_pass = cb_pass && check_ctx(df_ref, df_got, 0, nr, 0);
                }
                cb_pass = cb_pass && check_ctx(df_ref, df_got, 2, 128, 0);
                if (q == DFlash2Drafter::WeightQuant::kQ4_0) {
                    // Multi-chunk (1024+76) wraparound + unwarmed scratch gate (n=64 skips exact; n=128 uses transient cuBLAS).
                    cb_pass = cb_pass && check_ctx(df_ref, df_got, 0, 1100, 118946);
                    DFlash2Drafter df_tr_ref, df_tr_got;
                    strata::poly::set_df2_ctx_cublas_for_test(0);
                    cb_pass = cb_pass && df_tr_ref.load(tmpdir.string(), 0, cerr, opt);
                    strata::poly::set_df2_ctx_cublas_for_test(1);
                    cb_pass = cb_pass && df_tr_got.load(tmpdir.string(), 0, cerr, opt);
                    cb_pass = cb_pass && check_ctx(df_tr_ref, df_tr_got, 0, 64, 0, /*expect_exact=*/true);
                    cb_pass = cb_pass && check_ctx(df_tr_ref, df_tr_got, 0, 128, 0);
                }
                strata::poly::set_df2_ctx_cublas_for_test(-1);
                cudaFree(d_big);
                if (!cb_pass) {
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr,
                             "[PASS] df2_ctx_cublas(%s): n=32(exact),64,128,300+slot2%s min_cos=%.6f\n",
                             df_ref.weight_quant_name(),
                             (q == DFlash2Drafter::WeightQuant::kQ4_0)
                                 ? "+1100(wrap)+unwarmed64(exact)+transient128"
                                 : "",
                             min_cos);
            }

            // End-to-end DFlash2Drafter update_context parity: df2_ctx_batch_tc OFF (B=64 legacy) vs ON (B=512 ArmF/ArmA).
            if (is_causal) for (DFlash2Drafter::WeightQuant q : {DFlash2Drafter::WeightQuant::kQ8_0,
                                                                 DFlash2Drafter::WeightQuant::kQ4_0}) {
                DFlash2Drafter::LoadOptions opt;
                opt.quant = q;
                constexpr int kMaxCtxRows = 1100;
                std::vector<float> big_taps((size_t) kMaxCtxRows * TAP_N);
                {
                    Rng brng(0x20261231ull ^ (uint64_t) q);
                    for (float& x : big_taps) x = brng.uniform(-0.35f, 0.35f);
                }
                float* d_big = nullptr;
                cudaMalloc((void**) &d_big, big_taps.size() * sizeof(float));
                cudaMemcpy(d_big, big_taps.data(), big_taps.size() * sizeof(float), cudaMemcpyHostToDevice);

                DFlash2Drafter df_ref, df_got;
                std::string berr;
                strata::poly::set_df2_ctx_cublas_for_test(0);
                strata::poly::set_df2_ctx_batch_tc_for_test(0);
                bool ok_bt = df_ref.load(tmpdir.string(), 0, berr, opt);
                strata::poly::set_df2_ctx_batch_tc_for_test(1);
                ok_bt = ok_bt && df_got.load(tmpdir.string(), 0, berr, opt);
                if (!ok_bt) {
                    strata::poly::set_df2_ctx_batch_tc_for_test(-1);
                    strata::poly::set_df2_ctx_cublas_for_test(-1);
                    std::fprintf(stderr, "FAIL df2_ctx_batch_tc load: %s\n", berr.c_str());
                    cudaFree(d_big);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                const size_t rbytes = df_ref.slot_ring_bytes();
                const size_t ring_elems = (size_t) DFlash2Drafter::kRing * (size_t) ref.NKV * 128u;
                const size_t kv_bytes = (rbytes - (size_t) DFlash2Drafter::kRing * sizeof(int64_t)) /
                                        ((size_t) df_ref.config().num_layers * 2u);
                const bool ring_is_bf16 = (kv_bytes == ring_elems * sizeof(uint16_t));
                auto decode_el = [&](const uint8_t* base, size_t idx) -> float {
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
                double worst_rel_l2 = 0.0;
                double min_cos = 1.0;
                auto check_btc_ctx = [&](int slot, int n_rows, int64_t pos0) -> bool {
                    df_ref.reset_slot(slot);
                    df_got.reset_slot(slot);
                    strata::poly::set_df2_ctx_batch_tc_for_test(0);
                    const bool ok_a = (slot == 0) ? df_ref.context(d_big, n_rows, pos0, berr)
                                                  : df_ref.context_slot(slot, d_big, n_rows, pos0, berr);
                    strata::poly::set_df2_ctx_batch_tc_for_test(1);
                    const bool ok_b = (slot == 0) ? df_got.context(d_big, n_rows, pos0, berr)
                                                  : df_got.context_slot(slot, d_big, n_rows, pos0, berr);
                    if (!ok_a || !ok_b) {
                        std::fprintf(stderr, "FAIL df2_ctx_batch_tc context(slot=%d, n=%d): %s\n", slot, n_rows,
                                     berr.c_str());
                        return false;
                    }
                    std::vector<uint8_t> ba(rbytes), bb(rbytes);
                    int32_t epa = 0, epb = 0;
                    if (!df_ref.save_slot_ring_host(slot, ba.data(), epa, berr) ||
                        !df_got.save_slot_ring_host(slot, bb.data(), epb, berr) || epa != epb) {
                        std::fprintf(stderr, "FAIL df2_ctx_batch_tc save/epoch mismatch\n");
                        return false;
                    }
                    const size_t tag_off = rbytes - (size_t) DFlash2Drafter::kRing * sizeof(int64_t);
                    if (std::memcmp(ba.data() + tag_off, bb.data() + tag_off,
                                    (size_t) DFlash2Drafter::kRing * sizeof(int64_t)) != 0) {
                        std::fprintf(stderr, "FAIL df2_ctx_batch_tc ring tags diverged\n");
                        return false;
                    }
                    double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
                    for (int l = 0; l < df_ref.config().num_layers; ++l) {
                        for (int iv = 0; iv < 2; ++iv) {
                            const size_t poff = ((size_t) l * 2u + (size_t) iv) * kv_bytes;
                            for (int h = 0; h < ref.NKV; ++h) {
                                for (int r = 0; r < n_rows; ++r) {
                                    const size_t sl =
                                        (size_t) ((pos0 + (int64_t) r) % (int64_t) DFlash2Drafter::kRing);
                                    const size_t rbase = ((size_t) h * (size_t) DFlash2Drafter::kRing + sl) * 128u;
                                    for (int d = 0; d < 128; ++d) {
                                        const float va = decode_el(ba.data() + poff, rbase + (size_t) d);
                                        const float vb = decode_el(bb.data() + poff, rbase + (size_t) d);
                                        if (!std::isfinite(va) || !std::isfinite(vb)) return false;
                                        const double dd = (double) vb - (double) va;
                                        diff_sq += dd * dd;
                                        dot += (double) va * (double) vb;
                                        na += (double) va * (double) va;
                                        nb += (double) vb * (double) vb;
                                    }
                                }
                            }
                        }
                    }
                    const double cs = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
                    const double rl2 = (na > 0.0) ? std::sqrt(diff_sq / na) : std::sqrt(diff_sq);
                    min_cos = std::min(min_cos, cs);
                    worst_rel_l2 = std::max(worst_rel_l2, rl2);
                    const double tol_l2 = ring_is_bf16 ? 5e-3 : 1e-5;
                    if (cs < 0.99999 || rl2 > tol_l2) {
                        std::fprintf(stderr, "FAIL df2_ctx_batch_tc(q=%s n=%d pos0=%lld): cos=%.7f rel_l2=%.3e\n",
                                     df_ref.weight_quant_name(), n_rows, (long long) pos0, cs, rl2);
                        return false;
                    }
                    return true;
                };
                bool btc_pass = df_ref.ensure_slot_rings(3, berr) && df_got.ensure_slot_rings(3, berr);
                for (int nr : {32, 64, 77, 193, 512, 600}) {
                    btc_pass = btc_pass && check_btc_ctx(0, nr, 0);
                }
                btc_pass = btc_pass && check_btc_ctx(2, 193, 0);
                btc_pass = btc_pass && check_btc_ctx(0, 1100, 118946);
                strata::poly::set_df2_ctx_batch_tc_for_test(-1);
                strata::poly::set_df2_ctx_cublas_for_test(-1);
                cudaFree(d_big);
                if (!btc_pass) {
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                std::fprintf(stderr,
                             "[PASS] df2_ctx_batch_tc E2E context(%s, B=64 vs B=512): n=32,64,77,193,512,600+slot2+1100(wrap) "
                             "min_cos=%.7f worst_rel_l2=%.3e\n",
                             df_ref.weight_quant_name(), min_cos, worst_rel_l2);
            }
#endif
        }

        cudaFree(d_emb);
        cudaFree(d_head);
        cudaFree(d_taps);
        return true;
    };

    bool ok = run_case(true) && run_case(false);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    // Direct kernel parity, dispatch-tag verification, fail-closed fallback, and CUDA Graph capture safety
    // for sm_80+ cp.async pipelined gemm_batch_tc_v2 (ArmF 32x64 + ArmA 64x64) vs legacy gemm_batch_tc_kernel.
    if (ok) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.major >= 8) {
            cudaStream_t st = nullptr;
            cudaStreamCreate(&st);
            std::mt19937 rng(0x2026B205u);
            double worst_abs = 0.0, worst_l2 = 0.0;

            auto run_direct = [&](const char* label, bool is_q4, const std::vector<int>& outs, int n_in,
                                  const std::vector<int>& ncols_vec, bool check_graph = false) -> bool {
                const int ns = static_cast<int>(outs.size());
                const int max_nc = *std::max_element(ncols_vec.begin(), ncols_vec.end());
                const int alloc_nc = max_nc + 64;  // trailing canary zone beyond every tested nc (incl. max_nc)
                const int nb = n_in / 32;
                std::uniform_int_distribution<int> bd(0, 255);
                std::uniform_int_distribution<int> i8d(-127, 127);
                std::uniform_real_distribution<float> wsd(is_q4 ? 0.002f : 0.0002f, is_q4 ? 0.012f : 0.0012f);
                std::uniform_real_distribution<float> xsd(0.002f, 0.015f);

                void* d_q[3] = {nullptr, nullptr, nullptr};
                void* d_d[3] = {nullptr, nullptr, nullptr};
                float* d_y_ref[3] = {nullptr, nullptr, nullptr};
                float* d_y_got[3] = {nullptr, nullptr, nullptr};
                for (int s = 0; s < ns; ++s) {
                    const size_t qb = static_cast<size_t>(outs[s]) * (is_q4 ? (size_t) (n_in / 2) : (size_t) n_in);
                    const size_t de = static_cast<size_t>(outs[s]) * (size_t) nb;
                    const size_t ye = static_cast<size_t>(alloc_nc) * (size_t) outs[s];
                    std::vector<uint8_t> hq(qb);
                    for (auto& v : hq) v = static_cast<uint8_t>(bd(rng));
                    std::vector<__half> hd(de);
                    for (auto& h : hd) h = __float2half(wsd(rng));
                    cudaMalloc(&d_q[s], qb);
                    cudaMalloc(&d_d[s], de * sizeof(__half));
                    cudaMalloc(&d_y_ref[s], ye * sizeof(float));
                    cudaMalloc(&d_y_got[s], ye * sizeof(float));
                    cudaMemcpy(d_q[s], hq.data(), qb, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_d[s], hd.data(), de * sizeof(__half), cudaMemcpyHostToDevice);
                }
                const size_t xqb = static_cast<size_t>(max_nc) * (size_t) n_in;
                const size_t xde = static_cast<size_t>(max_nc) * (size_t) nb;
                std::vector<int8_t> hxq(xqb);
                for (auto& v : hxq) v = static_cast<int8_t>(i8d(rng));
                std::vector<float> hxd(xde);
                for (auto& v : hxd) v = xsd(rng);
                int8_t* d_xq = nullptr;
                float* d_xd = nullptr;
                cudaMalloc(&d_xq, xqb);
                cudaMalloc(&d_xd, xde * sizeof(float));
                cudaMemcpy(d_xq, hxq.data(), xqb, cudaMemcpyHostToDevice);
                cudaMemcpy(d_xd, hxd.data(), xde * sizeof(float), cudaMemcpyHostToDevice);

                bool all_mod64 = true, all_mod32 = true;
                for (int o : outs) {
                    if ((o & 63) != 0) all_mod64 = false;
                    if ((o & 31) != 0) all_mod32 = false;
                }

                bool pass = true;
                for (int nc : ncols_vec) {
                    for (int s = 0; s < ns; ++s) {
                        const size_t alloc_bytes = static_cast<size_t>(alloc_nc) * (size_t) outs[s] * sizeof(float);
                        cudaMemsetAsync(d_y_ref[s], 0x5a, alloc_bytes, st);
                        cudaMemsetAsync(d_y_got[s], 0x5a, alloc_bytes, st);
                    }
                    const char* tag_ref = nullptr;
                    const char* tag_got = nullptr;
                    std::string derr;

                    strata::poly::set_df2_ctx_batch_tc_for_test(0);
                    if (!strata::poly::cuda_df2_test::dispatch_gemm_batch_tc(
                            is_q4, ns, d_q, d_d, d_y_ref, outs.data(), d_xq, d_xd, n_in, nc, st, tag_ref, derr)) {
                        std::fprintf(stderr, "FAIL direct batch_tc ref (%s nc=%d): %s\n", label, nc, derr.c_str());
                        pass = false;
                        break;
                    }
                    strata::poly::set_df2_ctx_batch_tc_for_test(1);
                    if (!strata::poly::cuda_df2_test::dispatch_gemm_batch_tc(
                            is_q4, ns, d_q, d_d, d_y_got, outs.data(), d_xq, d_xd, n_in, nc, st, tag_got, derr)) {
                        std::fprintf(stderr, "FAIL direct batch_tc got (%s nc=%d): %s\n", label, nc, derr.c_str());
                        pass = false;
                        break;
                    }
                    cudaStreamSynchronize(st);

                    const char* exp_ref = is_q4 ? "gemm4_batch_tc_legacy" : "gemm8_batch_tc_legacy";
                    const char* exp_got = !all_mod32 ? exp_ref
                                        : ((nc > 128 && all_mod64)
                                               ? (is_q4 ? "gemm4_batch_tc_64x64" : "gemm8_batch_tc_64x64")
                                               : (is_q4 ? "gemm4_batch_tc_32x64" : "gemm8_batch_tc_32x64"));
                    if (!tag_ref || std::strcmp(tag_ref, exp_ref) != 0 || !tag_got || std::strcmp(tag_got, exp_got) != 0) {
                        std::fprintf(stderr, "FAIL direct batch_tc tag (%s nc=%d): ref=%s (exp %s) got=%s (exp %s)\n",
                                     label, nc, tag_ref ? tag_ref : "null", exp_ref,
                                     tag_got ? tag_got : "null", exp_got);
                        pass = false;
                        break;
                    }

                    auto check_canary = [&](const std::vector<uint8_t>& raw, size_t active_elems, int seg_idx,
                                            const char* phase) -> bool {
                        const size_t start_b = active_elems * sizeof(float);
                        for (size_t bi = start_b; bi < raw.size(); ++bi) {
                            if (raw[bi] != 0x5au) {
                                std::fprintf(stderr,
                                             "FAIL direct batch_tc canary OOB (%s %s nc=%d seg=%d byte=%zu/%zu got=0x%02x)\n",
                                             label, phase, nc, seg_idx, bi, raw.size(), (unsigned) raw[bi]);
                                return false;
                            }
                        }
                        return true;
                    };

                    for (int s = 0; s < ns; ++s) {
                        const size_t n = static_cast<size_t>(nc) * (size_t) outs[s];
                        const size_t alloc_bytes = static_cast<size_t>(alloc_nc) * (size_t) outs[s] * sizeof(float);
                        std::vector<uint8_t> raw_got(alloc_bytes);
                        std::vector<float> hr(n), hg(n);
                        cudaMemcpy(hr.data(), d_y_ref[s], n * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(raw_got.data(), d_y_got[s], alloc_bytes, cudaMemcpyDeviceToHost);
                        if (!check_canary(raw_got, n, s, "eager")) {
                            pass = false;
                            break;
                        }
                        std::memcpy(hg.data(), raw_got.data(), n * sizeof(float));
                        if (!all_mod32) {
                            if (std::memcmp(hr.data(), hg.data(), n * sizeof(float)) != 0) {
                                std::fprintf(stderr, "FAIL direct batch_tc fallback (%s nc=%d seg=%d): not 0-ULP\n",
                                             label, nc, s);
                                pass = false;
                                break;
                            }
                        } else {
                            double diff_sq = 0.0, ref_sq = 0.0, ma = 0.0;
                            int nans = 0;
                            for (size_t i = 0; i < n; ++i) {
                                if (!std::isfinite(hg[i]) || !std::isfinite(hr[i])) {
                                    ++nans;
                                    continue;
                                }
                                const double d = (double) hg[i] - (double) hr[i];
                                ma = std::max(ma, std::fabs(d));
                                diff_sq += d * d;
                                ref_sq += (double) hr[i] * (double) hr[i];
                            }
                            const double rl2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
                            worst_abs = std::max(worst_abs, ma);
                            worst_l2 = std::max(worst_l2, rl2);
                            if (nans > 0 || ma > 1e-4 || rl2 > 1e-6) {
                                std::fprintf(stderr,
                                             "FAIL direct batch_tc parity (%s nc=%d seg=%d): nans=%d max_abs=%.3e rel_l2=%.3e\n",
                                             label, nc, s, nans, ma, rl2);
                                pass = false;
                                break;
                            }
                        }
                    }
                    if (!pass) break;

                    // Verify CUDA Graph capture & replay bit-exactness against eager output + trailing canary.
                    if (check_graph && all_mod32 && (nc == 77 || nc == 193)) {
                        std::vector<std::vector<float>> h_eager(ns);
                        for (int s = 0; s < ns; ++s) {
                            const size_t n = static_cast<size_t>(nc) * (size_t) outs[s];
                            const size_t alloc_bytes = static_cast<size_t>(alloc_nc) * (size_t) outs[s] * sizeof(float);
                            h_eager[s].resize(n);
                            cudaMemcpy(h_eager[s].data(), d_y_got[s], n * sizeof(float), cudaMemcpyDeviceToHost);
                            cudaMemsetAsync(d_y_got[s], 0x5a, alloc_bytes, st);
                        }
                        cudaStreamSynchronize(st);
                        cudaGraph_t g = nullptr;
                        cudaGraphExec_t ge = nullptr;
                        const char* gtag = nullptr;
                        bool gok = false;
                        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            const bool disp_ok = strata::poly::cuda_df2_test::dispatch_gemm_batch_tc(
                                is_q4, ns, d_q, d_d, d_y_got, outs.data(), d_xq, d_xd, n_in, nc, st, gtag, derr);
                            // Always terminate capture before checking disp_ok so stream never remains stuck capturing.
                            const cudaError_t end_ce = cudaStreamEndCapture(st, &g);
                            if (disp_ok && end_ce == cudaSuccess && g != nullptr) {
                                gok = (cudaGraphInstantiate(&ge, g, 0) == cudaSuccess) &&
                                      (cudaGraphLaunch(ge, st) == cudaSuccess) &&
                                      (cudaStreamSynchronize(st) == cudaSuccess);
                            }
                        }
                        if (ge) cudaGraphExecDestroy(ge);
                        if (g) cudaGraphDestroy(g);
                        if (!gok) {
                            std::fprintf(stderr, "FAIL direct batch_tc CUDA Graph capture (%s nc=%d)\n", label, nc);
                            pass = false;
                            break;
                        }
                        for (int s = 0; s < ns; ++s) {
                            const size_t n = static_cast<size_t>(nc) * (size_t) outs[s];
                            const size_t alloc_bytes = static_cast<size_t>(alloc_nc) * (size_t) outs[s] * sizeof(float);
                            std::vector<uint8_t> raw_g(alloc_bytes);
                            cudaMemcpy(raw_g.data(), d_y_got[s], alloc_bytes, cudaMemcpyDeviceToHost);
                            if (!check_canary(raw_g, n, s, "graph")) {
                                pass = false;
                                break;
                            }
                            if (std::memcmp(raw_g.data(), h_eager[s].data(), n * sizeof(float)) != 0) {
                                std::fprintf(stderr, "FAIL direct batch_tc Graph vs eager mismatch (%s nc=%d seg=%d)\n",
                                             label, nc, s);
                                pass = false;
                                break;
                            }
                        }
                        if (!pass) break;
                    }
                }

                strata::poly::set_df2_ctx_batch_tc_for_test(-1);
                for (int s = 0; s < ns; ++s) {
                    cudaFree(d_q[s]);
                    cudaFree(d_d[s]);
                    cudaFree(d_y_ref[s]);
                    cudaFree(d_y_got[s]);
                }
                cudaFree(d_xq);
                cudaFree(d_xd);
                return pass;
            };

            // Exact Muse-30B fc (3584x17920 Q4), kv (1024+1024 x 3584 Q4 & Q8 with boundary tails 9,64,65,77,193,512),
            // 3-seg (512x3 x 3584 Q4 & Q8), mod-32-only downgrade (96+96 @ nc=193 -> 32x64), and mod-16 fallback (528+528).
            ok = ok && run_direct("muse_fc_q4", true, {3584}, 17920, {9, 64, 65, 77, 193, 512}, false);
            ok = ok && run_direct("muse_kv_q4_2s", true, {1024, 1024}, 3584, {9, 64, 65, 77, 193, 512}, true);
            ok = ok && run_direct("muse_kv_q8_2s", false, {1024, 1024}, 3584, {9, 64, 65, 77, 193, 512}, true);
            ok = ok && run_direct("fused_q4_3s", true, {512, 512, 512}, 3584, {77, 193}, false);
            ok = ok && run_direct("fused_q8_3s", false, {512, 512, 512}, 3584, {77, 193}, false);
            ok = ok && run_direct("downgrade_mod32_q4", true, {96, 96}, 3584, {193}, false);
            ok = ok && run_direct("downgrade_mod32_q8", false, {96, 96}, 3584, {193}, false);
            ok = ok && run_direct("fallback_mod16_q4", true, {528, 528}, 3584, {77, 193}, false);
            ok = ok && run_direct("fallback_mod16_q8", false, {528, 528}, 3584, {77, 193}, false);
            cudaStreamDestroy(st);
            if (ok) {
                std::fprintf(stderr,
                             "[PASS] df2_ctx_batch_tc direct parity (fc 3584x17920 Q4, kv 2048x3584 Q4/Q8, 3-seg, "
                             "mod32 downgrade, mod16 0-ULP fallback, CUDA Graph capture): worst max_abs=%.3e rel_l2=%.3e nans=0\n",
                             worst_abs, worst_l2);
            }
        }
    }

    // Direct kernel parity, fail-closed gating, hostile edge cases, and 50x CUDA Graph replay
    // for sm120-96g-linux non-GEMM DF2 hot-path kernels (df2_sm120_ng.cuh).
    if (ok) {
        namespace ng = strata::poly::df2_sm120_ng;
        int dev = 0;
        cudaDeviceProp dp{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&dp, dev) == cudaSuccess && dp.major >= 8) {
            cudaStream_t st = nullptr;
            cudaStreamCreate(&st);
            std::mt19937 rng(20270101);
            std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
            std::normal_distribution<float> nd(0.0f, 5.0f);
            auto mabs = [](const std::vector<float>& a, const std::vector<float>& b) {
                float mx = 0.0f;
                for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
                return mx;
            };
            auto mi8 = [](const std::vector<int8_t>& a, const std::vector<int8_t>& b) {
                int mx = 0;
                for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::abs((int) a[i] - (int) b[i]));
                return mx;
            };

            // 1. Pure predicates & rollback gate assertions
            {
                ng::reset_launch_counts_for_test();
                int nc = 0;
                const auto dummy = reinterpret_cast<const void*>(size_t(0x1000));
                if (ng::attn_eligible(9, 16, 2, 2048, 2064, 1 << 22, dummy, dummy, dummy, dummy, dummy, dummy,
                                      nullptr, nullptr, nullptr, nullptr, 0, nc) ||
                    ng::attn_eligible(8, 16, 2, 2073, 2080, 1 << 22, dummy, dummy, dummy, dummy, dummy, dummy,
                                      nullptr, nullptr, nullptr, nullptr, 0, nc) ||
                    ng::attn_eligible(8, 16, 2, 2048, 2064, (size_t) 65 * 4 * 32 * 130 - 1, dummy, dummy, dummy,
                                      dummy, dummy, dummy, nullptr, nullptr, nullptr, nullptr, 0, nc) ||
                    ng::attn_eligible(8, 16, 2, 2048, 2064, 1 << 22, dummy, dummy, dummy, dummy, dummy, dummy,
                                      nullptr, nullptr, nullptr, nullptr, 7, nc) ||
                    ng::attn_eligible(8, 16, 2, 2048, 2064, 1 << 22, reinterpret_cast<const void*>(size_t(0x1004)),
                                      dummy, dummy, dummy, dummy, dummy, nullptr, nullptr, nullptr, nullptr, 0, nc) ||
                    ng::topk_eligible(0, 100, 64, dummy) || ng::topk_eligible(9, 100, 64, dummy) ||
                    ng::topk_eligible(7, 0, 64, dummy) || ng::topk_eligible(7, 100, 32, dummy) ||
                    ng::conv_rms_eligible(8, 1024, 16, 0, 512, dummy, dummy, dummy, dummy, dummy, dummy, nullptr,
                                          nullptr) ||
                    ng::conv_rms_eligible(8, 2048, 32, 0, 512, dummy, dummy, dummy, dummy, dummy, dummy, nullptr,
                                          nullptr) ||
                    ng::conv_rms_eligible(8, 2048, 16, 4, 512, dummy, dummy, dummy, dummy, dummy, dummy, nullptr,
                                          nullptr) ||
                    ng::conv_rms_eligible(8, 2048, 16, 0, 510, dummy, dummy, dummy, dummy, dummy, dummy, nullptr,
                                          nullptr) ||
                    ng::conv_rms_eligible(8, 2048, 16, 0, 252, dummy, dummy, dummy, dummy, dummy, dummy, nullptr,
                                          nullptr) ||
                    ng::conv_rms_eligible(8, 2048, 16, 0, 512, dummy, dummy, dummy, dummy, dummy, nullptr, dummy,
                                          nullptr) ||
                    ng::norm_rope_fused_eligible(1, 16, 2, 0, dummy, dummy, dummy) ||
                    ng::norm_rope_fused_eligible(9, 16, 2, 8, dummy, dummy, dummy) ||
                    ng::norm_rope_fused_eligible(8, 16, 2, 7, dummy, nullptr, dummy)) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng pure predicate rejected check failed\n");
                    ok = false;
                }
                strata::poly::cuda_detail::CudaHwTopo t_sm120{};
                t_sm120.sm_major = 12; t_sm120.sm_minor = 0; t_sm120.total_vram_bytes = uint64_t(96) << 30;
                t_sm120.is_windows = false; t_sm120.is_wddm = false;
                strata::poly::cuda_detail::CudaHwTopo t_sm89 = t_sm120; t_sm89.sm_major = 8; t_sm89.sm_minor = 9;
                if (!ng::eligible_hw_pure(t_sm120) || ng::eligible_hw_pure(t_sm89)) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng hw tier check failed\n");
                    ok = false;
                }
            }

            // 2. Attention parity (B=1,4,7,8; n_spec=0,7; anchor_pos wrap-around; stale tags; causal=0,1; win=2048,0; ao & q8)
            if (ok) {
                constexpr int kRing = 2064, kH = 16, kKV = 2, kD = 128, kQT = 2, kNT = 4;
                const size_t q_sz = (size_t) 8 * kH * kD, kvb_sz = (size_t) 8 * kKV * kD;
                const size_t ring_sz = (size_t) kRing * kKV * kD, spec_sz = (size_t) 7 * kKV * kD;
                const size_t part_sz = (size_t) ng::kMaxAttnChunksNg * kNT * 32u * ng::kPartStride;
                std::vector<float> hq(q_sz), hkb(kvb_sz), hvb(kvb_sz);
                std::vector<uint16_t> hrk(ring_sz), hrv(ring_sz), hsk(spec_sz), hsv(spec_sz);
                for (auto& x : hq) x = ud(rng);
                for (auto& x : hkb) x = ud(rng);
                for (auto& x : hvb) x = ud(rng);
                for (auto& x : hrk) x = __bfloat16_as_ushort(__float2bfloat16_rn(ud(rng)));
                for (auto& x : hrv) x = __bfloat16_as_ushort(__float2bfloat16_rn(ud(rng)));
                for (auto& x : hsk) x = __bfloat16_as_ushort(__float2bfloat16_rn(ud(rng)));
                for (auto& x : hsv) x = __bfloat16_as_ushort(__float2bfloat16_rn(ud(rng)));

                float *dq, *dkb, *dvb, *dpart, *dao_r, *dao_g, *dxd_r, *dxd_g;
                int8_t *dxq_r, *dxq_g;
                uint16_t *drk, *drv, *dsk, *dsv;
                int64_t* dtag;
                int32_t *dpos, *dep;
                cudaMalloc(&dq, q_sz * 4); cudaMalloc(&dkb, kvb_sz * 4); cudaMalloc(&dvb, kvb_sz * 4);
                cudaMalloc(&drk, ring_sz * 2); cudaMalloc(&drv, ring_sz * 2);
                cudaMalloc(&dsk, spec_sz * 2); cudaMalloc(&dsv, spec_sz * 2);
                cudaMalloc(&dpart, part_sz * 4);
                cudaMalloc(&dao_r, q_sz * 4); cudaMalloc(&dao_g, q_sz * 4);
                cudaMalloc(&dxq_r, q_sz); cudaMalloc(&dxq_g, q_sz);
                cudaMalloc(&dxd_r, (q_sz / 32) * 4); cudaMalloc(&dxd_g, (q_sz / 32) * 4);
                cudaMalloc(&dtag, (size_t) kRing * 8); cudaMalloc(&dpos, 4); cudaMalloc(&dep, 4);
                cudaMemcpy(dq, hq.data(), q_sz * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dkb, hkb.data(), kvb_sz * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dvb, hvb.data(), kvb_sz * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(drk, hrk.data(), ring_sz * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(drv, hrv.data(), ring_sz * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(dsk, hsk.data(), spec_sz * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(dsv, hsv.data(), spec_sz * 2, cudaMemcpyHostToDevice);

                // Negative gate checks (counters must stay 0)
                ng::reset_launch_counts_for_test();
                if (ng::attn_for_test(false, true, false, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, dpart, part_sz, dtag, dep, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st) ||
                    ng::attn_for_test(true, false, false, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, dpart, part_sz, dtag, dep, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st) ||
                    ng::attn_for_test(true, true, true, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, dpart, part_sz, dtag, dep, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st) ||
                    ng::attn_for_test(true, true, false, true, true, false, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, dpart, part_sz, dtag, dep, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st) ||
                    ng::attn_for_test(true, true, false, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, nullptr, part_sz, dtag, dep, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st) ||
                    ng::attn_for_test(true, true, false, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, dpart + 1, part_sz, dtag, dep, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st) ||
                    ng::attn_for_test(true, true, false, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, dpart, part_sz, dtag, nullptr, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st) ||
                    ng::attn_for_test(true, true, false, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT + 1, 8, 1, dpart, part_sz, dtag, dep, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st) ||
                    ng::launch_counts_for_test().attn != 0) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng attn negative gate check failed\n");
                    ok = false;
                }

                float worst_ao = 0.0f, worst_xd = 0.0f;
                double worst_rl2 = 0.0, min_cos = 1.0;
                int worst_xq = 0;
                const int anchors[] = {0, 1, 7, 31, 32, 256, 2047, 2048, 2064, 4096, 8191};
                const int bs[] = {1, 4, 7, 8};
                const int ep = 3;
                cudaMemcpy(dep, &ep, 4, cudaMemcpyHostToDevice);
                int attn_cases = 0;
                for (int win : {2048, 0}) {
                    for (int causal : {1, 0}) {
                        for (int n_spec : {0, 7}) {
                            for (int anc : anchors) {
                                if (win == 0 && anc > kRing) continue;
                                if (n_spec > anc) continue;
                                for (int B : bs) {
                                    // Keep suite fast while covering full matrix across combinations
                                    if (causal == 0 && (B != 8 || (anc != 32 && anc != 2048 && anc != 4096))) continue;
                                    if (win == 0 && (B != 8 || (anc != 0 && anc != 256 && anc != 2047 && anc != 2064))) continue;
                                    std::vector<int64_t> htag(kRing, -1);
                                    const int lo = (win > 0 && anc - (win - 1) > 0) ? anc - (win - 1) : 0;
                                    const int s_real = anc - n_spec;
                                    for (int p = lo; p < s_real; ++p) {
                                        // Mask every 5th slot with a stale epoch to test tag gating!
                                        const int tag_ep = (p % 5 == 0 && p != lo) ? (ep - 1) : ep;
                                        htag[p % kRing] = ((int64_t) tag_ep << 32) | (int64_t) p;
                                    }
                                    cudaMemcpy(dtag, htag.data(), (size_t) kRing * 8, cudaMemcpyHostToDevice);
                                    cudaMemcpy(dpos, &anc, 4, cudaMemcpyHostToDevice);

                                    const size_t n_ao = (size_t) B * kH * kD;
                                    for (int use_q8 : {0, 1}) {
                                        cudaMemsetAsync(dao_r, 0, q_sz * 4, st);
                                        cudaMemsetAsync(dao_g, 0, q_sz * 4, st);
                                        cudaMemsetAsync(dxq_r, 0, q_sz, st);
                                        cudaMemsetAsync(dxq_g, 0, q_sz, st);
                                        cudaMemsetAsync(dxd_r, 0, (q_sz / 32) * 4, st);
                                        cudaMemsetAsync(dxd_g, 0, (q_sz / 32) * 4, st);
                                        const uint16_t* skp = n_spec > 0 ? dsk : nullptr;
                                        const uint16_t* svp = n_spec > 0 ? dsv : nullptr;
                                        ng::attn_base_for_test(dq, drk, drv, dkb, dvb, dpos, kRing, win, kH, kKV, kQT, B, causal, dpart, dtag, dep, skp, svp, n_spec, use_q8 ? nullptr : dao_r, use_q8 ? dxq_r : nullptr, use_q8 ? dxd_r : nullptr, st);
                                        const bool hit = ng::attn_for_test(true, true, false, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, win, kH, kKV, kQT, B, causal, dpart, part_sz, dtag, dep, skp, svp, n_spec, use_q8 ? nullptr : dao_g, use_q8 ? dxq_g : nullptr, use_q8 ? dxd_g : nullptr, st);
                                        cudaStreamSynchronize(st);
                                        if (!hit) { ok = false; break; }
                                        if (!use_q8) {
                                            std::vector<float> hr(n_ao), hg(n_ao);
                                            cudaMemcpy(hr.data(), dao_r, n_ao * 4, cudaMemcpyDeviceToHost);
                                            cudaMemcpy(hg.data(), dao_g, n_ao * 4, cudaMemcpyDeviceToHost);
                                            const float e = mabs(hr, hg);
                                            worst_ao = std::max(worst_ao, e);
                                            double ds = 0.0, rs = 0.0, gs = 0.0, dot = 0.0;
                                            for (size_t i = 0; i < n_ao; ++i) {
                                                const double rv = (double) hr[i], gv = (double) hg[i];
                                                const double d = gv - rv;
                                                ds += d * d; rs += rv * rv; gs += gv * gv; dot += rv * gv;
                                            }
                                            const double rl2 = (rs > 0.0) ? std::sqrt(ds / rs) : std::sqrt(ds);
                                            const double cs = (rs > 0.0 && gs > 0.0) ? (dot / std::sqrt(rs * gs)) : 1.0;
                                            worst_rl2 = std::max(worst_rl2, rl2);
                                            min_cos = std::min(min_cos, cs);
                                            if (!(e < 1.5e-3f && cs > 0.99999)) {
                                                std::fprintf(stderr, "FAIL df2_sm120_ng attn ao win=%d c=%d sp=%d anc=%d B=%d err=%.3e rl2=%.3e cos=%.7f\n", win, causal, n_spec, anc, B, e, rl2, cs);
                                                ok = false; break;
                                            }
                                        } else {
                                            std::vector<int8_t> xr(n_ao), xg(n_ao);
                                            std::vector<float> dr(n_ao / 32), dg(n_ao / 32);
                                            cudaMemcpy(xr.data(), dxq_r, n_ao, cudaMemcpyDeviceToHost);
                                            cudaMemcpy(xg.data(), dxq_g, n_ao, cudaMemcpyDeviceToHost);
                                            cudaMemcpy(dr.data(), dxd_r, (n_ao / 32) * 4, cudaMemcpyDeviceToHost);
                                            cudaMemcpy(dg.data(), dxd_g, (n_ao / 32) * 4, cudaMemcpyDeviceToHost);
                                            const int qd = mi8(xr, xg);
                                            const float de = mabs(dr, dg);
                                            worst_xq = std::max(worst_xq, qd);
                                            worst_xd = std::max(worst_xd, de);
                                            if (qd > 1 || !(de < 5e-6f)) {
                                                std::fprintf(stderr, "FAIL df2_sm120_ng attn q8 win=%d c=%d sp=%d anc=%d B=%d qd=%d de=%.3e\n", win, causal, n_spec, anc, B, qd, de);
                                                ok = false; break;
                                            }
                                        }
                                    }
                                    if (!ok) break;
                                    ++attn_cases;
                                }
                                if (!ok) break;
                            }
                            if (!ok) break;
                        }
                        if (!ok) break;
                    }
                    if (!ok) break;
                }
                if (ok) std::fprintf(stderr, "[PASS] df2_sm120_ng attn (%d cases, wrap+stale tags+ao/q8): worst ao=%.3e rl2=%.3e min_cos=%.7f xd=%.3e xq=%d\n", attn_cases, worst_ao, worst_rl2, min_cos, worst_xd, worst_xq);
                // 50x CUDA Graph replay on attn with mutated anchor_pos across wrap-around!
                if (ok) {
                    std::vector<int64_t> htag(kRing, -1);
                    for (int p = 0; p < kRing; ++p) htag[p] = ((int64_t) ep << 32) | (int64_t) p;
                    const int init_anc = 256;
                    cudaMemcpy(dtag, htag.data(), (size_t) kRing * 8, cudaMemcpyHostToDevice);
                    cudaMemcpy(dpos, &init_anc, 4, cudaMemcpyHostToDevice);
                    cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        const bool h = ng::attn_for_test(true, true, false, true, true, true, dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, dpart, part_sz, dtag, dep, nullptr, nullptr, 0, dao_g, nullptr, nullptr, st);
                        cudaStreamEndCapture(st, &gr);
                        if (!h || !gr || cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0) != cudaSuccess) ok = false;
                    } else ok = false;
                    if (ok) {
                        const int seq_anc[] = {31, 32, 256, 2047, 2048};
                        for (int rep = 0; rep < 50; ++rep) {
                            const int a = seq_anc[rep % 5];
                            cudaMemcpyAsync(dpos, &a, 4, cudaMemcpyHostToDevice, st);
                            if (cudaGraphLaunch(ge, st) != cudaSuccess) { ok = false; break; }
                        }
                        cudaStreamSynchronize(st);
                        const int final_anc = seq_anc[49 % 5];
                        ng::attn_base_for_test(dq, drk, drv, dkb, dvb, dpos, kRing, 2048, kH, kKV, kQT, 8, 1, dpart, dtag, dep, nullptr, nullptr, 0, dao_r, nullptr, nullptr, st);
                        cudaStreamSynchronize(st);
                        std::vector<float> hr(q_sz), hg(q_sz);
                        cudaMemcpy(hr.data(), dao_r, q_sz * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(hg.data(), dao_g, q_sz * 4, cudaMemcpyDeviceToHost);
                        const float ge_err = mabs(hr, hg);
                        if (!(ge_err < 5e-4f)) {
                            std::fprintf(stderr, "FAIL df2_sm120_ng attn 50x graph replay anc=%d err=%.3e\n", final_anc, ge_err);
                            ok = false;
                        }
                    }
                    if (ge) cudaGraphExecDestroy(ge);
                    if (gr) cudaGraphDestroy(gr);
                }
                cudaFree(dq); cudaFree(dkb); cudaFree(dvb); cudaFree(drk); cudaFree(drv);
                cudaFree(dsk); cudaFree(dsv); cudaFree(dpart); cudaFree(dao_r); cudaFree(dao_g);
                cudaFree(dxq_r); cudaFree(dxq_g); cudaFree(dxd_r); cudaFree(dxd_g);
                cudaFree(dtag); cudaFree(dpos); cudaFree(dep);
            }

            // 3. TopK parity (hostile ties, -0/+0, -INF, NaN, n=1..106299, idx_map null & non-null)
            if (ok) {
                const int max_d = 8, max_n = 106299;
                float *dlog, *dcval, *dvr, *dvg;
                int32_t *dcidx, *dtr, *dtg, *dmap;
                cudaMalloc(&dlog, (size_t) max_d * max_n * 4);
                cudaMalloc(&dcval, (size_t) max_d * 64 * 16 * 4);
                cudaMalloc(&dcidx, (size_t) max_d * 64 * 16 * 4);
                cudaMalloc(&dvr, (size_t) max_d * 16 * 4);
                cudaMalloc(&dvg, (size_t) max_d * 16 * 4);
                cudaMalloc(&dtr, (size_t) max_d * 16 * 4);
                cudaMalloc(&dtg, (size_t) max_d * 16 * 4);
                cudaMalloc(&dmap, (size_t) max_n * 4);
                std::vector<int32_t> hmap(max_n);
                for (int i = 0; i < max_n; ++i) hmap[i] = max_n - 1 - i;
                cudaMemcpy(dmap, hmap.data(), (size_t) max_n * 4, cudaMemcpyHostToDevice);

                // Negative gate check
                ng::reset_launch_counts_for_test();
                if (ng::topk_for_test(false, true, false, true, dlog, 7, max_n, 64, dcval, dcidx, nullptr, dvg, dtg, st) ||
                    ng::topk_for_test(true, false, false, true, dlog, 7, max_n, 64, dcval, dcidx, nullptr, dvg, dtg, st) ||
                    ng::topk_for_test(true, true, true, true, dlog, 7, max_n, 64, dcval, dcidx, nullptr, dvg, dtg, st) ||
                    ng::topk_for_test(true, true, false, false, dlog, 7, max_n, 64, dcval, dcidx, nullptr, dvg, dtg, st) ||
                    ng::launch_counts_for_test().topk != 0) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng topk negative gate check failed\n");
                    ok = false;
                }
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
                const int ns[] = {1, 3, 63, 64, 65, 255, 256, 106299};
                int mm = 0, tested = 0;
                for (int n : ns) {
                    for (int ndr : {1, 4, 7, 8}) {
                        if (n != 106299 && ndr != 4) continue;
                        std::vector<float> hl((size_t) ndr * n);
                        for (auto& v : hl) v = nd(rng);
                        if (n == 106299 && ndr >= 7) {
                            hl[0] = -0.0f; if (n > 1) hl[1] = 0.0f;
                            for (int i = 0; i < 40; ++i) hl[1 * n + i * 2500] = 100.0f; // 40x exact ties
                            for (int i = 0; i < n; ++i) hl[2 * n + i] = (i & 1) ? -0.0f : 0.0f; // all +-0
                            for (int i = 0; i < n; ++i) hl[3 * n + i] = -INFINITY; // all -INF
                            for (int i = 0; i < n; ++i) hl[4 * n + i] = -INFINITY;
                            hl[4 * n + 100] = -1e30f; hl[4 * n + 50000] = -1e30f; hl[4 * n + n - 1] = 5.0f;
                            hl[5 * n + 17] = std::numeric_limits<float>::quiet_NaN();
                            hl[5 * n + 99999] = std::numeric_limits<float>::quiet_NaN();
                            hl[5 * n + 12345] = std::numeric_limits<float>::signaling_NaN();
                            hl[5 * n + 54321] = INFINITY;
                            hl[6 * n + 5] = 42.5f; hl[6 * n + 50000] = 42.5f; hl[6 * n + n - 1] = 42.5f;
                        }
                        cudaMemcpy(dlog, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice);
                        for (int use_map : {0, 1}) {
                            const int32_t* mp = use_map ? dmap : nullptr;
                            ng::topk_base_for_test(dlog, ndr, n, 64, dcval, dcidx, mp, dvr, dtr, st);
                            const bool hit = ng::topk_for_test(true, true, false, true, dlog, ndr, n, 64, dcval, dcidx, mp, dvg, dtg, st);
                            cudaStreamSynchronize(st);
                            if (!hit) { ok = false; break; }
                            std::vector<float> vr(ndr * 16), vg(ndr * 16);
                            std::vector<int32_t> tr(ndr * 16), tg(ndr * 16);
                            cudaMemcpy(vr.data(), dvr, vr.size() * 4, cudaMemcpyDeviceToHost);
                            cudaMemcpy(vg.data(), dvg, vg.size() * 4, cudaMemcpyDeviceToHost);
                            cudaMemcpy(tr.data(), dtr, tr.size() * 4, cudaMemcpyDeviceToHost);
                            cudaMemcpy(tg.data(), dtg, tg.size() * 4, cudaMemcpyDeviceToHost);
                            for (size_t i = 0; i < tr.size(); ++i) {
                                if (tr[i] != tg[i] || vr[i] != vg[i]) ++mm;
                            }
                            ++tested;
                        }
                        if (!ok) break;
                    }
                    if (!ok) break;
                }
                // Misaligned (4B-aligned, non-16B-aligned) logits check via dlog + 1
                if (ok) {
                    const int mn = 1025, mndr = 4;
                    std::vector<float> hl((size_t) mndr * mn + 1);
                    for (auto& v : hl) v = nd(rng);
                    hl[1 + 50] = INFINITY;
                    hl[1 + 51] = std::numeric_limits<float>::signaling_NaN();
                    cudaMemcpy(dlog, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice);
                    ng::topk_base_for_test(dlog + 1, mndr, mn, 64, dcval, dcidx, nullptr, dvr, dtr, st);
                    const bool hit = ng::topk_for_test(true, true, false, true, dlog + 1, mndr, mn, 64, dcval, dcidx, nullptr, dvg, dtg, st);
                    cudaStreamSynchronize(st);
                    if (!hit) {
                        ok = false;
                    } else {
                        std::vector<float> vr(mndr * 16), vg(mndr * 16);
                        std::vector<int32_t> tr(mndr * 16), tg(mndr * 16);
                        cudaMemcpy(vr.data(), dvr, vr.size() * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(vg.data(), dvg, vg.size() * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(tr.data(), dtr, tr.size() * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(tg.data(), dtg, tg.size() * 4, cudaMemcpyDeviceToHost);
                        for (size_t i = 0; i < tr.size(); ++i) {
                            if (tr[i] != tg[i] || vr[i] != vg[i]) ++mm;
                        }
                        ++tested;
                    }
                }
                if (!ok || mm != 0) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng topk mm=%d tested=%d\n", mm, tested);
                    ok = false;
                } else {
                    std::fprintf(stderr, "[PASS] df2_sm120_ng topk (%d cases, ties/-0/+0/-INF/+INF/qNaN/sNaN/dlog+1/idx_map): mm=0\n", tested);
                }
#else
                // CUDA 12.x must stay fail-closed on baseline (zero stack spill!).
                if (ng::topk_for_test(true, true, false, true, dlog, 7, max_n, 64, dcval, dcidx, nullptr, dvg, dtg, st) ||
                    ng::launch_counts_for_test().topk != 0) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng topk expected disabled on CUDA < 13\n");
                    ok = false;
                } else {
                    std::fprintf(stderr, "[PASS] df2_sm120_ng topk cleanly disabled on CUDA < 13\n");
                }
#endif
                cudaFree(dlog); cudaFree(dcval); cudaFree(dcidx); cudaFree(dvr); cudaFree(dvg);
                cudaFree(dtr); cudaFree(dtg); cudaFree(dmap);
            }

            // 4. conv_rms_quant_f4_512 parity (B=1,4,8; xn/xq nullability)
            if (ok) {
                constexpr int H = 2048, G = 16, DS = 512;
                const size_t xsz = (size_t) 8 * H;
                std::vector<float> hx(xsz), hd(8 * DS), hb(2 * H), hh(xsz), hg(H);
                for (auto& v : hx) v = ud(rng);
                for (auto& v : hd) v = ud(rng) * 0.1f;
                for (auto& v : hb) v = ud(rng) * 0.2f;
                for (auto& v : hh) v = ud(rng);
                for (auto& v : hg) v = 0.5f + std::fabs(ud(rng));
                float *dx, *ddyn, *db, *dh0, *dhr, *dhg, *dg, *dxnr, *dxng, *dxdr, *dxdg;
                int8_t *dxqr, *dxqg;
                cudaMalloc(&dx, xsz * 4); cudaMalloc(&ddyn, 8 * DS * 4); cudaMalloc(&db, 2 * H * 4);
                cudaMalloc(&dh0, xsz * 4); cudaMalloc(&dhr, xsz * 4); cudaMalloc(&dhg, xsz * 4);
                cudaMalloc(&dg, H * 4); cudaMalloc(&dxnr, xsz * 4); cudaMalloc(&dxng, xsz * 4);
                cudaMalloc(&dxqr, xsz); cudaMalloc(&dxqg, xsz);
                cudaMalloc(&dxdr, (xsz / 32) * 4); cudaMalloc(&dxdg, (xsz / 32) * 4);
                cudaMemcpy(dx, hx.data(), xsz * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(ddyn, hd.data(), 8 * DS * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(db, hb.data(), 2 * H * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dh0, hh.data(), xsz * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dg, hg.data(), H * 4, cudaMemcpyHostToDevice);

                float wh = 0.0f, wxn = 0.0f, wxd = 0.0f;
                int wxq = 0;
                for (int B : {1, 4, 8}) {
                    for (int mode = 0; mode < 3; ++mode) { // 0=both, 1=xn only, 2=xq only
                        float* xnr = (mode == 2) ? nullptr : dxnr;
                        float* xng = (mode == 2) ? nullptr : dxng;
                        int8_t* xqr = (mode == 1) ? nullptr : dxqr;
                        int8_t* xqg = (mode == 1) ? nullptr : dxqg;
                        float* xdr = (mode == 1) ? nullptr : dxdr;
                        float* xdg = (mode == 1) ? nullptr : dxdg;
                        cudaMemcpyAsync(dhr, dh0, xsz * 4, cudaMemcpyDeviceToDevice, st);
                        cudaMemcpyAsync(dhg, dh0, xsz * 4, cudaMemcpyDeviceToDevice, st);
                        ng::conv_rms_base_for_test(B, dx, ddyn, DS, db, dhr, dg, xnr, H, G, 1e-6f, xqr, xdr, st);
                        const bool hit = ng::conv_rms_for_test(true, true, false, true, B, dx, ddyn, DS, db, dhg, dg, xng, H, G, 1e-6f, xqg, xdg, 0, st);
                        cudaStreamSynchronize(st);
                        if (!hit) { ok = false; break; }
                        const size_t n = (size_t) B * H;
                        std::vector<float> hr(n), hg2(n);
                        cudaMemcpy(hr.data(), dhr, n * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(hg2.data(), dhg, n * 4, cudaMemcpyDeviceToHost);
                        wh = std::max(wh, mabs(hr, hg2));
                        if (xnr) {
                            cudaMemcpy(hr.data(), xnr, n * 4, cudaMemcpyDeviceToHost);
                            cudaMemcpy(hg2.data(), xng, n * 4, cudaMemcpyDeviceToHost);
                            wxn = std::max(wxn, mabs(hr, hg2));
                        }
                        if (xqr) {
                            std::vector<int8_t> qr(n), qg(n);
                            std::vector<float> dr(n / 32), dg2(n / 32);
                            cudaMemcpy(qr.data(), xqr, n, cudaMemcpyDeviceToHost);
                            cudaMemcpy(qg.data(), xqg, n, cudaMemcpyDeviceToHost);
                            cudaMemcpy(dr.data(), xdr, (n / 32) * 4, cudaMemcpyDeviceToHost);
                            cudaMemcpy(dg2.data(), xdg, (n / 32) * 4, cudaMemcpyDeviceToHost);
                            wxq = std::max(wxq, mi8(qr, qg));
                            wxd = std::max(wxd, mabs(dr, dg2));
                        }
                    }
                    if (!ok) break;
                }
                if (!ok || wh != 0.0f || wxq != 0 || !(wxn <= 1e-6f) || !(wxd <= 1e-7f)) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng conv_rms h=%.2e xn=%.2e xd=%.2e xq=%d\n", wh, wxn, wxd, wxq);
                    ok = false;
                } else {
                    std::fprintf(stderr, "[PASS] df2_sm120_ng conv_rms_f4_512 (B=1,4,8 + null xn/xq): h=%.1e xn=%.1e xd=%.1e xq=%d\n", wh, wxn, wxd, wxq);
                }
                cudaFree(dx); cudaFree(ddyn); cudaFree(db); cudaFree(dh0); cudaFree(dhr); cudaFree(dhg);
                cudaFree(dg); cudaFree(dxnr); cudaFree(dxng); cudaFree(dxqr); cudaFree(dxqg); cudaFree(dxdr); cudaFree(dxdg);
            }

            // 5. norm_rope_qk_save_spec_fused parity (B=2,4,8; bit-exact 0 diff) + 50x CUDA Graph replay
            if (ok) {
                constexpr int QH = 16, KH = 2, D = 128;
                const size_t qsz = (size_t) 8 * QH * D, ksz = (size_t) 8 * KH * D, rtsz = 8 * 128;
                std::vector<float> hq(qsz), hk(ksz), hv(ksz), hgq(D), hgk(D), hrt(rtsz);
                for (auto& v : hq) v = ud(rng);
                for (auto& v : hk) v = ud(rng);
                for (auto& v : hv) v = ud(rng);
                for (auto& v : hgq) v = 0.5f + std::fabs(ud(rng));
                for (auto& v : hgk) v = 0.5f + std::fabs(ud(rng));
                for (auto& v : hrt) v = ud(rng);
                float *dq, *dk, *dv, *dgq, *dgk, *drt, *dqor, *dqog, *dkor, *dkog;
                uint16_t *dskr, *dskg, *dsvr, *dsvg;
                const bool alloc_ok =
                    cudaMalloc(&dq, qsz * 4) == cudaSuccess && cudaMalloc(&dk, ksz * 4) == cudaSuccess &&
                    cudaMalloc(&dv, ksz * 4) == cudaSuccess && cudaMalloc(&dgq, D * 4) == cudaSuccess &&
                    cudaMalloc(&dgk, D * 4) == cudaSuccess && cudaMalloc(&drt, rtsz * 4) == cudaSuccess &&
                    cudaMalloc(&dqor, qsz * 4) == cudaSuccess && cudaMalloc(&dqog, qsz * 4) == cudaSuccess &&
                    cudaMalloc(&dkor, ksz * 4) == cudaSuccess && cudaMalloc(&dkog, ksz * 4) == cudaSuccess &&
                    cudaMalloc(&dskr, ksz * 2) == cudaSuccess && cudaMalloc(&dskg, ksz * 2) == cudaSuccess &&
                    cudaMalloc(&dsvr, ksz * 2) == cudaSuccess && cudaMalloc(&dsvg, ksz * 2) == cudaSuccess;
                if (!alloc_ok) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng norm_rope cudaMalloc\n");
                    ok = false;
                } else {
                    cudaMemcpy(dq, hq.data(), qsz * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(dk, hk.data(), ksz * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(dv, hv.data(), ksz * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(dgq, hgq.data(), D * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(dgk, hgk.data(), D * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(drt, hrt.data(), rtsz * 4, cudaMemcpyHostToDevice);
                }

                float wqo = 0.0f, wko = 0.0f;
                int skd = 0, svd = 0;
                for (int B : {2, 4, 8}) {
                    if (!ok) break;
                    ng::norm_rope_base_for_test(B, dq, dk, dv, dgq, dgk, drt, dqor, dkor, dskr, dsvr, QH, KH, 1e-6f, st);
                    const bool hit = ng::norm_rope_fused_for_test(true, true, false, true, true, true, B, dq, dk, dv, dgq, dgk, drt, dqog, dkog, dskg, dsvg, QH, KH, 1e-6f, st);
                    cudaStreamSynchronize(st);
                    if (!hit || cudaGetLastError() != cudaSuccess) { ok = false; break; }
                    std::vector<float> qr(B * QH * D), qg(B * QH * D), kr(B * KH * D), kg(B * KH * D);
                    const size_t sc = (size_t) (B - 1) * KH * D;
                    std::vector<uint16_t> skr(sc), skg(sc), svr(sc), svg(sc);
                    cudaMemcpy(qr.data(), dqor, qr.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(qg.data(), dqog, qg.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(kr.data(), dkor, kr.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(kg.data(), dkog, kg.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(skr.data(), dskr, sc * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(skg.data(), dskg, sc * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(svr.data(), dsvr, sc * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(svg.data(), dsvg, sc * 2, cudaMemcpyDeviceToHost);
                    wqo = std::max(wqo, mabs(qr, qg));
                    wko = std::max(wko, mabs(kr, kg));
                    for (size_t i = 0; i < sc; ++i) { skd += (skr[i] != skg[i]); svd += (svr[i] != svg[i]); }
                }

                // 50x CUDA Graph replay with mutated inputs, checking ALL outputs (qo, ko, sk, full sv)!
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                if (ok && cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool h = ng::norm_rope_fused_for_test(true, true, false, true, true, true, 8, dq, dk, dv, dgq, dgk, drt, dqog, dkog, dskg, dsvg, QH, KH, 1e-6f, st);
                    cudaStreamEndCapture(st, &gr);
                    if (!h || !gr || cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0) != cudaSuccess) ok = false;
                } else {
                    ok = false;
                }
                if (ok) {
                    for (int rep = 0; rep < 50; ++rep) {
                        hv[rep % ksz] = (float) (rep - 25) * 0.25f;
                        hk[rep % ksz] = (float) (25 - rep) * 0.125f;
                        cudaMemcpyAsync(dv, hv.data(), ksz * 4, cudaMemcpyHostToDevice, st);
                        cudaMemcpyAsync(dk, hk.data(), ksz * 4, cudaMemcpyHostToDevice, st);
                        if (cudaGraphLaunch(ge, st) != cudaSuccess) { ok = false; break; }
                    }
                    cudaStreamSynchronize(st);
                    if (cudaGetLastError() != cudaSuccess) ok = false;
                    if (ok) {
                        ng::norm_rope_base_for_test(8, dq, dk, dv, dgq, dgk, drt, dqor, dkor, dskr, dsvr, QH, KH, 1e-6f, st);
                        cudaStreamSynchronize(st);
                        const size_t sc = (size_t) 7 * KH * D;
                        std::vector<float> qr(qsz), qg(qsz), kr(ksz), kg(ksz);
                        std::vector<uint16_t> skr(sc), skg(sc), svr(sc), svg(sc);
                        cudaMemcpy(qr.data(), dqor, qsz * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(qg.data(), dqog, qsz * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(kr.data(), dkor, ksz * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(kg.data(), dkog, ksz * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(skr.data(), dskr, sc * 2, cudaMemcpyDeviceToHost);
                        cudaMemcpy(skg.data(), dskg, sc * 2, cudaMemcpyDeviceToHost);
                        cudaMemcpy(svr.data(), dsvr, sc * 2, cudaMemcpyDeviceToHost);
                        cudaMemcpy(svg.data(), dsvg, sc * 2, cudaMemcpyDeviceToHost);
                        wqo = std::max(wqo, mabs(qr, qg));
                        wko = std::max(wko, mabs(kr, kg));
                        for (size_t i = 0; i < sc; ++i) { skd += (skr[i] != skg[i]); svd += (svr[i] != svg[i]); }
                    }
                }
                if (ge) cudaGraphExecDestroy(ge);
                if (gr) cudaGraphDestroy(gr);

                if (!ok || wqo != 0.0f || wko != 0.0f || skd != 0 || svd != 0) {
                    std::fprintf(stderr, "FAIL df2_sm120_ng norm_rope_fused qo=%.2e ko=%.2e sk=%d sv=%d\n", wqo, wko, skd, svd);
                    ok = false;
                } else {
                    std::fprintf(stderr, "[PASS] df2_sm120_ng norm_rope_qk_save_spec_fused (B=2,4,8 + 50x graph): qo=0 ko=0 sk=0 sv=0\n");
                }
                cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dgq); cudaFree(dgk); cudaFree(drt);
                cudaFree(dqor); cudaFree(dqog); cudaFree(dkor); cudaFree(dkog);
                cudaFree(dskr); cudaFree(dskg); cudaFree(dsvr); cudaFree(dsvg);
            }
            cudaStreamDestroy(st);
        }
    }
#endif

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    {
        namespace dq = strata::poly::df2_q4_sm120;
        namespace cd = strata::poly::cuda_detail;
        auto mk_topo = [](int sm_maj, int sm_min, uint64_t vram_gb, bool win, bool wddm) {
            cd::CudaHwTopo t{};
            t.sm_major = sm_maj;
            t.sm_minor = sm_min;
            t.total_vram_bytes = vram_gb << 30;
            t.is_windows = win;
            t.is_wddm = wddm;
            return t;
        };
        bool pred_ok =
            dq::eligible_hw_pure(mk_topo(12, 0, 96, false, false)) &&
            !dq::eligible_hw_pure(mk_topo(12, 0, 96, true, false)) &&
            !dq::eligible_hw_pure(mk_topo(12, 0, 96, false, true)) &&
            !dq::eligible_hw_pure(mk_topo(12, 0, 48, false, false)) &&
            !dq::eligible_hw_pure(mk_topo(12, 1, 128, false, false)) &&
            !dq::eligible_hw_pure(mk_topo(8, 9, 96, false, false)) &&
            dq::choose_split_k(256, 2048, 7) == 4 &&
            dq::choose_split_k(512, 2048, 8) == 4 &&
            dq::choose_split_k(2048, 2048, 8) == 2 &&
            dq::choose_split_k(2560, 2048, 8) == 2 &&
            dq::choose_split_k(2048, 6144, 8) == 4 &&
            dq::choose_split_k(2048, 10240, 8) == 4 &&
            dq::choose_split_k(12288, 2048, 8) == 0 &&  // mlp_gu stays on baseline
            dq::choose_split_k(4096, 2048, 8) == 0 &&
            dq::choose_split_k(240, 2048, 8) == 0 &&
            dq::choose_split_k(2048, 2048, 1) == 0 &&
            dq::choose_split_k(2048, 2048, 9) == 0 &&
            dq::choose_split_k(2048, 768, 8) == 0 &&
            dq::choose_split_k(2048, 1536, 8) == 0;
        if (!pred_ok) {
            std::fprintf(stderr, "[FAIL] df2_q4_sm120 pure predicate check failed\n");
            ok = false;
        }

        int dev = 0;
        cudaDeviceProp prop{};
        if (ok && cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.major >= 8) {
            cudaStream_t st = nullptr;
            cudaStreamCreate(&st);
            const bool hw_ok = dq::eligible_hw_pure(cd::cuda_hw_topo(dev));
            std::mt19937 rng(0x2027A501u);
            double worst_abs = 0.0, worst_l2 = 0.0;

            auto cpu_q4_ref = [](const std::vector<std::vector<uint8_t>>& hqs,
                                 const std::vector<std::vector<__half>>& hds,
                                 const std::vector<int>& outs, int n_in,
                                 const std::vector<int8_t>& hxq, const std::vector<float>& hxd,
                                 int ncols, std::vector<std::vector<float>>& ys) {
                const int nb = n_in / 32;
                const int steps = nb / 16;
                ys.resize(outs.size());
                for (size_t s = 0; s < outs.size(); ++s) {
                    const int n_out = outs[s];
                    ys[s].assign((size_t) ncols * n_out, 0.0f);
                    for (int r = 0; r < n_out; ++r) {
                        const int r8 = r >> 3, rm = r & 7;
                        for (int c = 0; c < ncols; ++c) {
                            double acc = 0.0;
                            for (int st_i = 0; st_i < steps; ++st_i) {
                                for (int bi = 0; bi < 16; ++bi) {
                                    const size_t qoff = (size_t) r8 * 8 * (n_in / 2) + (size_t) st_i * 2048 +
                                                        rm * 256 + bi * 16;
                                    const size_t doff = (size_t) r8 * 8 * nb + (size_t) st_i * 128 + rm * 16 + bi;
                                    const float dw = __half2float(hds[s][doff]);
                                    const float dx = hxd[(size_t) c * nb + st_i * 16 + bi];
                                    const size_t xoff = (size_t) c * n_in + (st_i * 16 + bi) * 32;
                                    int32_t dot = 0;
                                    for (int j = 0; j < 4; ++j) {
                                        const uint8_t b0 = hqs[s][qoff + j];
                                        const uint8_t b1 = hqs[s][qoff + 4 + j];
                                        const uint8_t b2 = hqs[s][qoff + 8 + j];
                                        const uint8_t b3 = hqs[s][qoff + 12 + j];
                                        dot += ((int) (b0 & 0x0F) - 8) * (int) hxq[xoff + j];
                                        dot += ((int) (b0 >> 4) - 8) * (int) hxq[xoff + 4 + j];
                                        dot += ((int) (b1 & 0x0F) - 8) * (int) hxq[xoff + 8 + j];
                                        dot += ((int) (b1 >> 4) - 8) * (int) hxq[xoff + 12 + j];
                                        dot += ((int) (b2 & 0x0F) - 8) * (int) hxq[xoff + 16 + j];
                                        dot += ((int) (b2 >> 4) - 8) * (int) hxq[xoff + 20 + j];
                                        dot += ((int) (b3 & 0x0F) - 8) * (int) hxq[xoff + 24 + j];
                                        dot += ((int) (b3 >> 4) - 8) * (int) hxq[xoff + 28 + j];
                                    }
                                    acc += (double) (dw * dx) * (double) dot;
                                }
                            }
                            ys[s][(size_t) c * n_out + r] = (float) acc;
                        }
                    }
                }
            };

            auto run_q4_case = [&](const char* label, const std::vector<int>& outs, int n_in,
                                   const std::vector<int>& ncols_vec, bool check_graph, bool check_neg) -> bool {
                const int ns = static_cast<int>(outs.size());
                int total_rows = 0;
                for (int o : outs) total_rows += o;
                const int max_nc = *std::max_element(ncols_vec.begin(), ncols_vec.end());
                const int canary_cols = 4;
                const int nb = n_in / 32;
                std::uniform_int_distribution<int> bd(0, 255);
                std::uniform_int_distribution<int> i8d(-127, 127);
                std::uniform_real_distribution<float> wsd(0.002f, 0.012f);
                std::uniform_real_distribution<float> xsd(0.002f, 0.015f);

                std::vector<std::vector<uint8_t>> hqs(ns);
                std::vector<std::vector<__half>> hds(ns);
                void* d_q[3] = {nullptr, nullptr, nullptr};
                void* d_d[3] = {nullptr, nullptr, nullptr};
                float* d_y[3] = {nullptr, nullptr, nullptr};
                for (int s = 0; s < ns; ++s) {
                    const size_t qb = (size_t) outs[s] * (n_in / 2);
                    const size_t de = (size_t) outs[s] * nb;
                    hqs[s].resize(qb);
                    hds[s].resize(de);
                    for (auto& v : hqs[s]) v = static_cast<uint8_t>(bd(rng));
                    for (auto& h : hds[s]) h = __float2half(wsd(rng));
                    cudaMalloc(&d_q[s], qb + 32);
                    cudaMalloc(&d_d[s], de * sizeof(__half) + 8);
                    cudaMalloc(&d_y[s], (size_t) (max_nc + canary_cols) * outs[s] * sizeof(float));
                    cudaMemcpy(d_q[s], hqs[s].data(), qb, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_d[s], hds[s].data(), de * sizeof(__half), cudaMemcpyHostToDevice);
                }
                const size_t xqb = (size_t) max_nc * n_in;
                const size_t xde = (size_t) max_nc * nb;
                std::vector<int8_t> hxq(xqb), hxq2(xqb);
                std::vector<float> hxd(xde), hxd2(xde);
                for (auto& v : hxq) v = static_cast<int8_t>(i8d(rng));
                for (auto& v : hxq2) v = static_cast<int8_t>(i8d(rng));
                for (auto& v : hxd) v = xsd(rng);
                for (auto& v : hxd2) v = xsd(rng);
                int8_t* d_xq = nullptr;
                float* d_xd = nullptr;
                float* d_part = nullptr;
                const size_t part_elems = (size_t) dq::kMaxSplitK * dq::kMaxNcols * total_rows;
                cudaMalloc(&d_xq, xqb);
                cudaMalloc(&d_xd, xde * sizeof(float));
                cudaMalloc(&d_part, part_elems * sizeof(float));
                cudaMemcpy(d_xq, hxq.data(), xqb, cudaMemcpyHostToDevice);
                cudaMemcpy(d_xd, hxd.data(), xde * sizeof(float), cudaMemcpyHostToDevice);

                dq::Df2Q4Segs segs{};
                segs.n = ns;
                segs.total_rows = total_rows;
                int r0 = 0;
                for (int s = 0; s < ns; ++s) {
                    segs.s[s] = dq::Df2Q4Seg{d_q[s], d_d[s], d_y[s], outs[s], r0};
                    r0 += outs[s];
                }

                auto check_vs_ref = [&](const char* sub, int nc, const std::vector<std::vector<float>>& refs) -> bool {
                    cudaStreamSynchronize(st);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    for (int s = 0; s < ns; ++s) {
                        const size_t active = (size_t) nc * outs[s];
                        const size_t total = (size_t) (max_nc + canary_cols) * outs[s];
                        std::vector<float> got(total);
                        cudaMemcpy(got.data(), d_y[s], total * sizeof(float), cudaMemcpyDeviceToHost);
                        double num = 0.0, den = 0.0;
                        for (size_t i = 0; i < active; ++i) {
                            if (!std::isfinite(got[i])) {
                                std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s %s non-finite @ %zu\n", label, sub, i);
                                return false;
                            }
                            const double e = std::fabs((double) got[i] - (double) refs[s][i]);
                            worst_abs = std::max(worst_abs, e);
                            num += e * e;
                            den += (double) refs[s][i] * (double) refs[s][i];
                            if (e > 2e-3) {
                                std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s %s max_abs=%.3e @ %zu\n", label, sub, e, i);
                                return false;
                            }
                        }
                        const double l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;
                        worst_l2 = std::max(worst_l2, l2);
                        if (l2 > 1e-4) {
                            std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s %s rel_l2=%.3e\n", label, sub, l2);
                            return false;
                        }
                        const unsigned char* bytes = reinterpret_cast<const unsigned char*>(got.data() + active);
                        for (size_t bi = 0; bi < (total - active) * sizeof(float); ++bi) {
                            if (bytes[bi] != 0x5Au) {
                                std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s %s canary clobbered @ %zu\n", label, sub, bi);
                                return false;
                            }
                        }
                    }
                    return true;
                };

                bool pass = true;
                for (int nc : ncols_vec) {
                    if (hw_ok) {
                        for (int s = 0; s < ns; ++s) {
                            cudaMemsetAsync(d_y[s], 0x5A, (size_t) (max_nc + canary_cols) * outs[s] * sizeof(float), st);
                        }
                        cudaMemsetAsync(d_part, 0xFF, part_elems * sizeof(float), st);
                        dq::reset_launch_count_for_test();
                        const bool hit = dq::maybe_launch_for_test(true, true, true, true, true, true, segs,
                                                                   d_xq, d_xd, d_part, part_elems, n_in, nc, st);
                        if (!hit || dq::launch_count_for_test() != 1u) {
                            std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s nc=%d did not launch\n", label, nc);
                            pass = false;
                            break;
                        }
                        std::vector<std::vector<float>> refs;
                        cpu_q4_ref(hqs, hds, outs, n_in, hxq, hxd, nc, refs);
                        pass = pass && check_vs_ref("eager", nc, refs);
                    }
                }

                if (pass && check_neg) {
                    dq::reset_launch_count_for_test();
                    bool any = false;
                    // autotune=false, on_main_stream=false, part=nullptr, part too small, ncols=1/9, q+16, d+2
                    any = any || dq::maybe_launch_for_test(true, false, true, true, true, true, segs, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, false, true, true, true, segs, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, false, segs, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, segs, d_xq, d_xd, nullptr, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, segs, d_xq, d_xd, d_part, 16, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, segs, d_xq, d_xd, d_part, part_elems, n_in, 1, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, segs, d_xq, d_xd, d_part, part_elems, n_in, 9, st);
                    any = any || dq::maybe_launch_for_test(false, true, true, true, true, true, segs, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, false, true, true, segs, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, false, true, segs, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, segs, d_xq, d_xd, d_part, part_elems, 1536, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, segs, nullptr, d_xd, d_part, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, segs, d_xq, nullptr, d_part, part_elems, n_in, 8, st);
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, segs, d_xq + 4, d_xd, d_part, part_elems, n_in, 8, st);
                    dq::Df2Q4Segs bad_q = segs;
                    bad_q.s[0].q = static_cast<const uint8_t*>(bad_q.s[0].q) + 16;
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, bad_q, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    dq::Df2Q4Segs bad_d = segs;
                    bad_d.s[0].d = static_cast<const uint8_t*>(bad_d.s[0].d) + 2;
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, bad_d, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    dq::Df2Q4Segs bad_r0 = segs;
                    bad_r0.s[0].row0 = 16;
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, bad_r0, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    dq::Df2Q4Segs bad_y = segs;
                    bad_y.s[0].y = nullptr;
                    any = any || dq::maybe_launch_for_test(true, true, true, true, true, true, bad_y, d_xq, d_xd, d_part, part_elems, n_in, 8, st);
                    if (any || dq::launch_count_for_test() != 0u) {
                        std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s negative guard fired\n", label);
                        pass = false;
                    }
                }

                if (pass && check_graph && hw_ok) {
                    const int nc = ncols_vec.back();
                    std::vector<std::vector<float>> refs1, refs2;
                    cpu_q4_ref(hqs, hds, outs, n_in, hxq, hxd, nc, refs1);
                    cpu_q4_ref(hqs, hds, outs, n_in, hxq2, hxd2, nc, refs2);
                    int8_t* d_xq_src = nullptr;
                    float* d_xd_src = nullptr;
                    float* d_y_cons[3] = {nullptr, nullptr, nullptr};
                    cudaMalloc(&d_xq_src, xqb);
                    cudaMalloc(&d_xd_src, xde * sizeof(float));
                    for (int s = 0; s < ns; ++s) {
                        cudaMalloc(&d_y_cons[s], (size_t) (max_nc + canary_cols) * outs[s] * sizeof(float));
                    }
                    auto check_buf_vs_ref = [&](const char* sub, float* const* bufs,
                                                const std::vector<std::vector<float>>& refs) -> bool {
                        cudaStreamSynchronize(st);
                        if (cudaGetLastError() != cudaSuccess) return false;
                        for (int s = 0; s < ns; ++s) {
                            const size_t active = (size_t) nc * outs[s];
                            const size_t total = (size_t) (max_nc + canary_cols) * outs[s];
                            std::vector<float> got(total);
                            cudaMemcpy(got.data(), bufs[s], total * sizeof(float), cudaMemcpyDeviceToHost);
                            double num = 0.0, den = 0.0;
                            for (size_t i = 0; i < active; ++i) {
                                if (!std::isfinite(got[i])) {
                                    std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s %s non-finite @ %zu\n", label, sub, i);
                                    return false;
                                }
                                const double e = std::fabs((double) got[i] - (double) refs[s][i]);
                                worst_abs = std::max(worst_abs, e);
                                num += e * e;
                                den += (double) refs[s][i] * (double) refs[s][i];
                                if (e > 2e-3) {
                                    std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s %s max_abs=%.3e @ %zu\n", label, sub, e, i);
                                    return false;
                                }
                            }
                            const double l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;
                            worst_l2 = std::max(worst_l2, l2);
                            if (l2 > 1e-4) {
                                std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s %s rel_l2=%.3e\n", label, sub, l2);
                                return false;
                            }
                            const unsigned char* bytes = reinterpret_cast<const unsigned char*>(got.data() + active);
                            for (size_t bi = 0; bi < (total - active) * sizeof(float); ++bi) {
                                if (bytes[bi] != 0x5Au) {
                                    std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s %s canary clobbered @ %zu\n", label, sub, bi);
                                    return false;
                                }
                            }
                        }
                        return true;
                    };
                    for (int use_pdl = 0; use_pdl < (prop.major >= 9 ? 2 : 1) && pass; ++use_pdl) {
                        const bool prev_p = strata::poly::poly_pdl_scope();
                        const bool prev_k = strata::kernels::pdl_scope();
                        if (use_pdl) {
                            strata::poly::poly_pdl_scope() = true;
                            strata::kernels::pdl_scope() = true;
                        }
                        cudaGraph_t gr = nullptr;
                        cudaGraphExec_t gx = nullptr;
                        cudaMemcpyAsync(d_xq, hxq.data(), xqb, cudaMemcpyHostToDevice, st);
                        cudaMemcpyAsync(d_xd, hxd.data(), xde * sizeof(float), cudaMemcpyHostToDevice, st);
                        cudaMemcpyAsync(d_xq_src, hxq.data(), xqb, cudaMemcpyHostToDevice, st);
                        cudaMemcpyAsync(d_xd_src, hxd.data(), xde * sizeof(float), cudaMemcpyHostToDevice, st);
                        dq::reset_launch_count_for_test();
                        cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
                        if (use_pdl) {
                            // Ensure a predecessor kernel exists in the graph so sk_part launches via cudaLaunchKernelEx PDL.
                            strata::poly::poly_launch_pdl(df2_q4_pdl_prod_kernel, dim3(16), dim3(256), 0, st,
                                                          d_xq_src, d_xq, xqb, d_xd_src, d_xd, xde);
                        }
                        const bool hit = dq::maybe_launch_for_test(true, true, true, true, true, true, segs,
                                                                   d_xq, d_xd, d_part, part_elems, n_in, nc, st);
                        if (use_pdl) {
                            for (int s = 0; s < ns; ++s) {
                                const size_t active = (size_t) nc * outs[s];
                                strata::poly::poly_launch_pdl(df2_q4_pdl_cons_kernel, dim3(16), dim3(256), 0, st,
                                                              d_y[s], d_y_cons[s], active);
                            }
                        }
                        cudaStreamEndCapture(st, &gr);
                        strata::poly::poly_pdl_scope() = prev_p;
                        strata::kernels::pdl_scope() = prev_k;
                        if (!hit || dq::launch_count_for_test() != 1u || !gr ||
                            cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0) != cudaSuccess) {
                            std::fprintf(stderr, "[FAIL] df2_q4_sm120 %s graph capture failed (pdl=%d)\n", label, use_pdl);
                            pass = false;
                        } else {
                            for (int s = 0; s < ns; ++s) {
                                cudaMemsetAsync(d_y[s], 0x5A, (size_t) (max_nc + canary_cols) * outs[s] * sizeof(float), st);
                                cudaMemsetAsync(d_y_cons[s], 0x5A, (size_t) (max_nc + canary_cols) * outs[s] * sizeof(float), st);
                            }
                            if (use_pdl) {
                                cudaMemsetAsync(d_xq, 0x7F, xqb, st);
                                cudaMemsetAsync(d_xd, 0xFF, xde * sizeof(float), st);
                            }
                            cudaMemsetAsync(d_part, 0xFF, part_elems * sizeof(float), st);
                            cudaGraphLaunch(gx, st);
                            pass = pass && check_buf_vs_ref(use_pdl ? "pdl_g1" : "g1", use_pdl ? d_y_cons : d_y, refs1);

                            cudaMemcpyAsync(use_pdl ? d_xq_src : d_xq, hxq2.data(), xqb, cudaMemcpyHostToDevice, st);
                            cudaMemcpyAsync(use_pdl ? d_xd_src : d_xd, hxd2.data(), xde * sizeof(float), cudaMemcpyHostToDevice, st);
                            for (int s = 0; s < ns; ++s) {
                                cudaMemsetAsync(d_y[s], 0x5A, (size_t) (max_nc + canary_cols) * outs[s] * sizeof(float), st);
                                cudaMemsetAsync(d_y_cons[s], 0x5A, (size_t) (max_nc + canary_cols) * outs[s] * sizeof(float), st);
                            }
                            if (use_pdl) {
                                cudaMemsetAsync(d_xq, 0x7F, xqb, st);
                                cudaMemsetAsync(d_xd, 0xFF, xde * sizeof(float), st);
                            }
                            cudaMemsetAsync(d_part, 0xFF, part_elems * sizeof(float), st);
                            cudaGraphLaunch(gx, st);
                            pass = pass && check_buf_vs_ref(use_pdl ? "pdl_g2_mut" : "g2_mut", use_pdl ? d_y_cons : d_y, refs2);
                            cudaMemcpyAsync(d_xq, hxq.data(), xqb, cudaMemcpyHostToDevice, st);
                            cudaMemcpyAsync(d_xd, hxd.data(), xde * sizeof(float), cudaMemcpyHostToDevice, st);
                        }
                        if (gx) cudaGraphExecDestroy(gx);
                        if (gr) cudaGraphDestroy(gr);
                    }
                    cudaFree(d_xq_src);
                    cudaFree(d_xd_src);
                    for (int s = 0; s < ns; ++s) cudaFree(d_y_cons[s]);
                }

                for (int s = 0; s < ns; ++s) {
                    cudaFree(d_q[s]);
                    cudaFree(d_d[s]);
                    cudaFree(d_y[s]);
                }
                cudaFree(d_xq);
                cudaFree(d_xd);
                cudaFree(d_part);
                return pass;
            };

            ok = ok && run_q4_case("conv_proj", {512}, 2048, {2, 7, 8}, false, true);
            ok = ok && run_q4_case("sel_proj", {256}, 2048, {3, 7}, false, false);
            ok = ok && run_q4_case("attn_qkv_3s", {2048, 256, 256}, 2048, {2, 8}, true, true);
            ok = ok && run_q4_case("o_proj", {2048}, 2048, {2, 8}, false, false);
            ok = ok && run_q4_case("mlp_down", {2048}, 6144, {2, 8}, true, false);
            ok = ok && run_q4_case("fc_10240", {2048}, 10240, {2, 8}, false, false);
            if (ok && hw_ok) {
                // Verify mlp_gu (total_rows=12288) strictly declines fast path.
                dq::Df2Q4Segs gu{};
                gu.n = 2;
                gu.total_rows = 12288;
                gu.s[0] = dq::Df2Q4Seg{reinterpret_cast<const void*>(0x1000), reinterpret_cast<const void*>(0x2000),
                                       reinterpret_cast<float*>(0x3000), 6144, 0};
                gu.s[1] = dq::Df2Q4Seg{reinterpret_cast<const void*>(0x4000), reinterpret_cast<const void*>(0x5000),
                                       reinterpret_cast<float*>(0x6000), 6144, 6144};
                dq::reset_launch_count_for_test();
                const bool gu_hit = dq::maybe_launch_for_test(true, true, true, true, true, true, gu,
                                                              nullptr, nullptr, nullptr, 1 << 20, 2048, 8, st);
                if (gu_hit || dq::launch_count_for_test() != 0u) {
                    std::fprintf(stderr, "[FAIL] df2_q4_sm120 mlp_gu must decline fast path\n");
                    ok = false;
                }
            }
            cudaStreamDestroy(st);
            if (ok) {
                if (hw_ok) {
                    std::fprintf(stderr,
                                 "[PASS] df2_q4_sm120 direct parity (predicates, conv/sel/qkv-3s/o/down/fc sk=2/4, "
                                 "mlp_gu/unaligned/stream/autotune/null guards, Graph & producer->PDL->consumer Graph mutated replays): "
                                 "worst max_abs=%.3e rel_l2=%.3e nans=0\n",
                                 worst_abs, worst_l2);
                } else {
                    std::fprintf(stderr,
                                 "[PASS] df2_q4_sm120 predicates & negative guards (non-sm120-96g GPU: kernel tests skipped)\n");
                }
            }
        }
    }
#endif

#if defined(STRATA_GPU_METAL)
    // Verify solo !head_indexed DFlash2 with IQ4_XS (type 23) LM head and block_size=16 (ndraft=15 > max_rows=8,
    // plus ndraft=8 and ndraft=1) under both default Metal and forced Metal 3 (STRATA_METAL_FORCE_M3=1).
    {
        bool ok_iq4xs = true;
        const fs::path b16_dir = tmpdir / "iq4xs_b16_solo";
        fs::create_directories(b16_dir);

        const int N = 512, L = 1, NH = 4, NKV = 2, HD = 128, I = 512, V = 4096, B = 16;
        const int HQ = NH * HD, KV = NKV * HD, TAP_N = 2 * N;
        const int ks = 2, grp = 16, DYN_R = 2 * ks * (N / grp), rank = 256, kTopK = DFlash2Drafter::kTopK;
        const int mask_id = V - 1;

        Rng rng_b16(0x20270101ull);
        std::vector<StTensor> b16_tensors;
        auto add_b16 = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
            int64_t n_el = 1;
            for (int64_t d : shape) n_el *= d;
            StTensor t;
            t.name = name;
            t.shape = std::move(shape);
            t.bf16.resize((size_t) n_el);
            for (int64_t i = 0; i < n_el; ++i) {
                t.bf16[(size_t) i] = f32_to_bf16(bias + rng_b16.uniform(-scale, scale));
            }
            b16_tensors.push_back(std::move(t));
        };

        add_b16("fc.weight", {N, TAP_N}, 0.04f);
        add_b16("hidden_norm.weight", {N}, 0.1f, 1.0f);
        add_b16("norm.weight", {N}, 0.1f, 1.0f);
        add_b16("candidate_selector.hidden_projection.weight", {rank, N}, 0.04f);
        add_b16("candidate_selector.predecessor_codebook", {V, rank}, 0.08f);
        add_b16("candidate_selector.successor_codebook", {V, rank}, 0.08f);
        add_b16("layers.0.input_layernorm.weight", {N}, 0.1f, 1.0f);
        add_b16("layers.0.post_attention_layernorm.weight", {N}, 0.1f, 1.0f);
        add_b16("layers.0.self_attn.q_norm.weight", {HD}, 0.1f, 1.0f);
        add_b16("layers.0.self_attn.k_norm.weight", {HD}, 0.1f, 1.0f);
        add_b16("layers.0.attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
        add_b16("layers.0.mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
        add_b16("layers.0.attention_conv.kernel_projection.weight", {DYN_R, N}, 0.04f);
        add_b16("layers.0.mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.04f);
        add_b16("layers.0.self_attn.q_proj.weight", {HQ, N}, 0.04f);
        add_b16("layers.0.self_attn.k_proj.weight", {KV, N}, 0.04f);
        add_b16("layers.0.self_attn.v_proj.weight", {KV, N}, 0.04f);
        add_b16("layers.0.self_attn.o_proj.weight", {N, HQ}, 0.04f);
        add_b16("layers.0.mlp.gate_proj.weight", {I, N}, 0.04f);
        add_b16("layers.0.mlp.up_proj.weight", {I, N}, 0.04f);
        add_b16("layers.0.mlp.down_proj.weight", {N, I}, 0.04f);
        write_safetensors((b16_dir / "model.safetensors").string(), b16_tensors);
        {
            std::ofstream cf(b16_dir / "config.json");
            cf << "{\n"
               << "  \"hidden_size\": " << N << ",\n"
               << "  \"vocab_size\": " << V << ",\n"
               << "  \"draft_vocab_size\": " << V << ",\n"
               << "  \"num_hidden_layers\": " << L << ",\n"
               << "  \"intermediate_size\": " << I << ",\n"
               << "  \"rms_norm_eps\": 1e-6,\n"
               << "  \"num_attention_heads\": " << NH << ",\n"
               << "  \"num_key_value_heads\": " << NKV << ",\n"
               << "  \"head_dim\": " << HD << ",\n"
               << "  \"is_causal\": true,\n"
               << "  \"sliding_window\": 2048,\n"
               << "  \"use_sliding_window\": true,\n"
               << "  \"rope_theta\": 10000000.0,\n"
               << "  \"block_size\": " << B << ",\n"
               << "  \"dflash_config\": {\n"
               << "    \"block_size\": " << B << ",\n"
               << "    \"target_layer_ids\": [1, 3],\n"
               << "    \"mask_token_id\": " << mask_id << ",\n"
               << "    \"conv_kernel_size\": " << ks << ",\n"
               << "    \"conv_group_size\": " << grp << ",\n"
               << "    \"selector_rank\": " << rank << ",\n"
               << "    \"selector_top_k\": " << kTopK << ",\n"
               << "    \"output_multiplier\": 1.0,\n"
               << "    \"final_logit_softcapping\": null\n"
               << "  }\n"
               << "}\n";
        }

        auto f32_to_f16_bits = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint32_t s = (u >> 16) & 0x8000u;
            int e = (int) ((u >> 23) & 0xffu) - 127 + 15;
            uint32_t m = u & 0x7fffffu;
            if (e <= 0) return (uint16_t) s;
            if (e >= 31) return (uint16_t) (s | 0x7c00u);
            const uint32_t frac_carry = (m + 0x1000u) >> 13;
            const uint32_t body = ((uint32_t) e << 10) + frac_carry;
            if (body >= 0x7c00u) return (uint16_t) (s | 0x7c00u);
            return (uint16_t) (s | body);
        };

        std::vector<float> b16_embed((size_t) V * (size_t) N);
        for (float& x : b16_embed) x = rng_b16.uniform(-0.3f, 0.3f);

        // Build IQ4_XS (type 23) LM head [V, N]: 136 bytes per 256-element super-block.
        const size_t nblk_row = (size_t) N / 256u;
        const size_t iq4_bytes = (size_t) V * nblk_row * 136u;
        std::vector<uint8_t> iq4_head(iq4_bytes, 0u);
        for (int v = 0; v < V; ++v) {
            for (size_t ib = 0; ib < nblk_row; ++ib) {
                uint8_t* blk = iq4_head.data() + ((size_t) v * nblk_row + ib) * 136u;
                const uint16_t d_h = f32_to_f16_bits(rng_b16.uniform(0.00015f, 0.00045f));
                const uint16_t sh = (uint16_t) (rng_b16.next() & 0xffffu);
                const uint32_t sl = (uint32_t) (rng_b16.next() & 0xffffffffu);
                std::memcpy(blk + 0, &d_h, 2);
                std::memcpy(blk + 2, &sh, 2);
                std::memcpy(blk + 4, &sl, 4);
                for (int j = 0; j < 128; ++j) {
                    blk[8 + j] = (uint8_t) (rng_b16.next() & 0xffu);
                }
            }
        }

        const int n_pre = 6, n_new = 2, anchor_b16 = 17;
        std::vector<float> b16_taps((size_t) (n_pre + n_new) * (size_t) TAP_N);
        for (float& x : b16_taps) x = rng_b16.uniform(-0.35f, 0.35f);

        float* d_b16_emb = nullptr;
        void* d_b16_head = nullptr;
        float* d_b16_taps = nullptr;
        float* d_fn_mask = nullptr;
        void* d_xq_ref = nullptr;
        float* d_chunk_logits = nullptr;
        float* d_ref1_logits = nullptr;

        const size_t x_row_b = strata::kernels::native_q8_1_bytes(N);
        const bool alloc_ok =
            strata::kernels::native_mmvq_weight_bytes(23, N, V) == iq4_bytes &&
            cudaMalloc((void**) &d_b16_emb, b16_embed.size() * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_b16_head, iq4_head.size()) == cudaSuccess &&
            cudaMalloc((void**) &d_b16_taps, b16_taps.size() * sizeof(float)) == cudaSuccess &&
            cudaMalloc((void**) &d_fn_mask, 15u * (size_t) N * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_xq_ref, 15u * x_row_b) == cudaSuccess &&
            cudaMalloc((void**) &d_chunk_logits, 15u * (size_t) V * sizeof(float)) == cudaSuccess &&
            cudaMalloc((void**) &d_ref1_logits, 15u * (size_t) V * sizeof(float)) == cudaSuccess;
        if (!alloc_ok) {
            std::fprintf(stderr, "FAIL iq4xs_b16_solo: device allocation or IQ4_XS size check failed\n");
            ok_iq4xs = false;
        } else {
            cudaMemcpy(d_b16_emb, b16_embed.data(), b16_embed.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b16_head, iq4_head.data(), iq4_head.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b16_taps, b16_taps.data(), b16_taps.size() * sizeof(float), cudaMemcpyHostToDevice);

            const bool prev_opt = strata::gpu::metal::optimize();
            strata::gpu::metal::set_optimize(true);
            struct OptGuardB16 {
                bool prev;
                ~OptGuardB16() { strata::gpu::metal::set_optimize(prev); }
            } opt_guard_b16{prev_opt};
            struct DraftScreenGuardB16 {
                DraftScreenGuardB16() { strata::poly::set_draft_head_screen_for_test(0); }
                ~DraftScreenGuardB16() { strata::poly::set_draft_head_screen_for_test(-1); }
            } screen_guard_b16;

            auto run_mode_arm = [&](int force_m3_ov, const char* tag) -> bool {
                struct ForceM3Guard {
                    explicit ForceM3Guard(int ov) { strata::poly::metal_detail::set_metal_force_m3_override_for_test(ov); }
                    ~ForceM3Guard() { strata::poly::metal_detail::set_metal_force_m3_override_for_test(-1); }
                } fm3_guard(force_m3_ov);

                const int max_r = strata::kernels::native_mmvq_max_rows(23, N, V);
                if (max_r != 8) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s): expected native_mmvq_max_rows(23,%d,%d)==8, got %d\n",
                                 tag, N, V, max_r);
                    return false;
                }

                DFlash2Drafter df;
                std::string err;
                DFlash2Drafter::LoadOptions opt;
                opt.quant = DFlash2Drafter::WeightQuant::kBF16;
                opt.target_n_layer = 4;
                opt.target_n_embd = N;
                opt.target_n_vocab = V;
                if (!df.load(b16_dir.string(), 0, err, opt) ||
                    !df.bind_device_embed(d_b16_emb, 0u, V, err) ||
                    !df.bind_head(d_b16_head, 23u, V, {}, err)) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s) init: %s\n", tag, err.c_str());
                    return false;
                }
                if (df.head_screen()) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s): head_screen must be OFF for IQ4_XS\n", tag);
                    return false;
                }

                auto run_nd = [&](int nd, bool graphs, int32_t tok_out[15], float prob_out[15],
                                  std::vector<float>& fn_out, std::vector<int32_t>& tt_out,
                                  std::vector<float>& tv_out) -> bool {
                    std::memset(tok_out, 0, 15u * sizeof(int32_t));
                    std::memset(prob_out, 0, 15u * sizeof(float));
                    df.reset();
                    df.set_graphs_enabled(graphs);
                    df.set_max_drafts(nd);
                    if (!df.context(d_b16_taps, n_pre, 0, err) ||
                        !df.draft(d_b16_taps + (size_t) n_pre * (size_t) TAP_N, n_new, n_pre, anchor_b16,
                                  tok_out, prob_out, err) ||
                        !df.debug_final_hidden(fn_out, err) ||
                        !df.debug_topk(tt_out, tv_out, err)) {
                        std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s) nd=%d g=%d: %s\n",
                                     tag, nd, (int) graphs, err.c_str());
                        return false;
                    }
                    return true;
                };

                int32_t tok15_g[15] = {}, tok15_ng[15] = {}, tok8[15] = {}, tok1[15] = {};
                float prob15_g[15] = {}, prob15_ng[15] = {}, prob8[15] = {}, prob1[15] = {};
                std::vector<float> fn15_g, fn15_ng, fn8, fn1;
                std::vector<int32_t> tt15_g, tt15_ng, tt8, tt1;
                std::vector<float> tv15_g, tv15_ng, tv8, tv1;

                if (!run_nd(15, true, tok15_g, prob15_g, fn15_g, tt15_g, tv15_g) ||
                    !run_nd(15, false, tok15_ng, prob15_ng, fn15_ng, tt15_ng, tv15_ng) ||
                    !run_nd(8, true, tok8, prob8, fn8, tt8, tv8) ||
                    !run_nd(1, true, tok1, prob1, fn1, tt1, tv1)) {
                    return false;
                }

                // 1) All 15 draft tokens in [0, V) and probabilities finite in (0, 1].
                for (int i = 0; i < 15; ++i) {
                    if (tok15_g[i] < 0 || tok15_g[i] >= V || !std::isfinite(prob15_g[i]) ||
                        prob15_g[i] <= 0.0f || prob15_g[i] > 1.0001f) {
                        std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s) invalid output at pos %d: tok=%d p=%g\n",
                                     tag, i, tok15_g[i], (double) prob15_g[i]);
                        return false;
                    }
                }
                // 2) Graph ON vs Graph OFF bit-exactness for ndraft=15 (chunked 8+7 inside Metal graph).
                if (std::memcmp(tok15_g, tok15_ng, sizeof(tok15_g)) != 0 ||
                    std::memcmp(prob15_g, prob15_ng, sizeof(prob15_g)) != 0 ||
                    fn15_g != fn15_ng || tt15_g != tt15_ng ||
                    std::memcmp(tv15_g.data(), tv15_ng.data(), tv15_g.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s): nd=15 graph != non-graph\n", tag);
                    return false;
                }
                // 3) Transformer final hidden fn[0..15] identical across ndraft=15/8/1.
                if (fn15_g != fn8 || fn15_g != fn1) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s): fn differs across nd=15/8/1\n", tag);
                    return false;
                }
                // 4) ndraft=15 first 8 rows MUST be bit-exact with ndraft=8 topk (same rc=8 native_mmvq chunk)
                //    and match all 8 draft tokens + probabilities.
                if (std::memcmp(tt15_g.data(), tt8.data(), 8u * (size_t) kTopK * sizeof(int32_t)) != 0 ||
                    std::memcmp(tv15_g.data(), tv8.data(), 8u * (size_t) kTopK * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s): nd=15 prefix[0..7] topk != nd=8 (chunk0 mismatch)\n",
                                 tag);
                    return false;
                }
                float max_p8_diff = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    max_p8_diff = std::max(max_p8_diff, std::fabs(prob15_g[i] - prob8[i]));
                    if (tok15_g[i] != tok8[i] || std::fabs(prob15_g[i] - prob8[i]) > 1e-4f) {
                        std::fprintf(stderr,
                                     "FAIL iq4xs_b16_solo(%s) nd=15 vs nd=8 pos %d: tok=%d/%d p=%.6f/%.6f\n",
                                     tag, i, tok15_g[i], tok8[i], prob15_g[i], prob8[i]);
                        return false;
                    }
                }

                // 5) Direct chunked (8+7) and single-row (15x1) native_mmvq reference over fn15_g[1..15].
                void* st = df.stream();
                cudaMemcpy(d_fn_mask, fn15_g.data() + (size_t) N, 15u * (size_t) N * sizeof(float),
                           cudaMemcpyHostToDevice);
                strata::kernels::native_quantize_q8_1(d_fn_mask, d_xq_ref, N, 15, st);
                for (int r0 = 0; r0 < 15; r0 += max_r) {
                    const int rc = std::min(max_r, 15 - r0);
                    strata::kernels::native_mmvq(23, d_b16_head,
                                                 static_cast<const uint8_t*>(d_xq_ref) + (size_t) r0 * x_row_b,
                                                 d_chunk_logits + (size_t) r0 * (size_t) V, N, V, rc, st);
                }
                for (int r = 0; r < 15; ++r) {
                    strata::kernels::native_mmvq(23, d_b16_head,
                                                 static_cast<const uint8_t*>(d_xq_ref) + (size_t) r * x_row_b,
                                                 d_ref1_logits + (size_t) r * (size_t) V, N, V, 1, st);
                }
                if (cudaStreamSynchronize(static_cast<cudaStream_t>(st)) != cudaSuccess) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s): reference stream sync failed\n", tag);
                    return false;
                }
                std::vector<float> h_chunk(15u * (size_t) V), h_ref1(15u * (size_t) V);
                cudaMemcpy(h_chunk.data(), d_chunk_logits, h_chunk.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_ref1.data(), d_ref1_logits, h_ref1.size() * sizeof(float), cudaMemcpyDeviceToHost);

                auto extract_topk = [&](const std::vector<float>& logits_mat,
                                        std::vector<int32_t>& out_t, std::vector<float>& out_v) {
                    out_t.resize(15u * (size_t) kTopK);
                    out_v.resize(15u * (size_t) kTopK);
                    std::vector<int32_t> idx((size_t) V);
                    for (int r = 0; r < 15; ++r) {
                        const float* row = logits_mat.data() + (size_t) r * (size_t) V;
                        std::iota(idx.begin(), idx.end(), 0);
                        std::partial_sort(idx.begin(), idx.begin() + kTopK, idx.end(), [&](int32_t a, int32_t b) {
                            return row[a] != row[b] ? row[a] > row[b] : a < b;
                        });
                        for (int k = 0; k < kTopK; ++k) {
                            out_t[(size_t) r * (size_t) kTopK + (size_t) k] = idx[(size_t) k];
                            out_v[(size_t) r * (size_t) kTopK + (size_t) k] = row[idx[(size_t) k]];
                        }
                    }
                };
                std::vector<int32_t> ref_c_tok, ref_1_tok;
                std::vector<float> ref_c_val, ref_1_val;
                extract_topk(h_chunk, ref_c_tok, ref_c_val);
                extract_topk(h_ref1, ref_1_tok, ref_1_val);

                // All 15 rows (chunk 0 [0..7] + chunk 1 [8..14]) MUST be bit-exact with chunked reference!
                if (tt15_g != ref_c_tok ||
                    std::memcmp(tv15_g.data(), ref_c_val.data(), tv15_g.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s): nd=15 topk != direct chunked (8+7) ref\n", tag);
                    return false;
                }
                // ndraft=1 row 0 MUST be bit-exact with single-row reference!
                if (std::memcmp(tt1.data(), ref_1_tok.data(), (size_t) kTopK * sizeof(int32_t)) != 0 ||
                    std::memcmp(tv1.data(), ref_1_val.data(), (size_t) kTopK * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL iq4xs_b16_solo(%s): nd=1 topk != direct single-row ref\n", tag);
                    return false;
                }
                // Every row 0..14 topk value matches single-row reference at the exact token ID AND sorted top-16.
                float max_tok_ref1_diff = 0.0f, max_sorted_ref1_diff = 0.0f;
                for (int r = 0; r < 15; ++r) {
                    for (int k = 0; k < kTopK; ++k) {
                        const int32_t tid = tt15_g[(size_t) r * (size_t) kTopK + (size_t) k];
                        const float got_v = tv15_g[(size_t) r * (size_t) kTopK + (size_t) k];
                        const float ref_at_tid = h_ref1[(size_t) r * (size_t) V + (size_t) tid];
                        const float ref_sorted = ref_1_val[(size_t) r * (size_t) kTopK + (size_t) k];
                        max_tok_ref1_diff = std::max(max_tok_ref1_diff, std::fabs(got_v - ref_at_tid));
                        max_sorted_ref1_diff = std::max(max_sorted_ref1_diff, std::fabs(got_v - ref_sorted));
                    }
                }
                if (max_tok_ref1_diff > 5e-2f || max_sorted_ref1_diff > 5e-2f) {
                    std::fprintf(stderr,
                                 "FAIL iq4xs_b16_solo(%s): nd=15 vs single-row ref drift too high "
                                 "(tok_diff=%.4e sorted_diff=%.4e)\n",
                                 tag, (double) max_tok_ref1_diff, (double) max_sorted_ref1_diff);
                    return false;
                }
                const float p1_diff = std::fabs(prob15_g[0] - prob1[0]);
                if (tok15_g[0] != tok1[0] || p1_diff > 2e-2f) {
                    std::fprintf(stderr,
                                 "FAIL iq4xs_b16_solo(%s): nd=15[0] vs nd=1[0] mismatch tok=%d/%d p=%.6f/%.6f\n",
                                 tag, tok15_g[0], tok1[0], prob15_g[0], prob1[0]);
                    return false;
                }
                std::fprintf(stderr,
                             "[PASS] iq4xs_b16_solo(%s): max_rows=%d nd=15 chunked(8+7) bit-exact vs ref & nd=8[0..7] "
                             "(max_p8_diff=%.2e) & graph==ng | vs single-row ref1 max_tok_diff=%.2e max_sorted_diff=%.2e "
                             "nd1_tok_match=1/1 p1_diff=%.2e\n",
                             tag, max_r, (double) max_p8_diff, (double) max_tok_ref1_diff,
                             (double) max_sorted_ref1_diff, (double) p1_diff);
                return true;
            };

            const bool already_m3 = strata::poly::metal_detail::metal_force_m3_enabled();
            ok_iq4xs = run_mode_arm(-1, already_m3 ? "env_force_m3" : "default");
            if (ok_iq4xs && !already_m3) {
                ok_iq4xs = run_mode_arm(1, "force_m3");
            }
        }

        if (d_ref1_logits) cudaFree(d_ref1_logits);
        if (d_chunk_logits) cudaFree(d_chunk_logits);
        if (d_xq_ref) cudaFree(d_xq_ref);
        if (d_fn_mask) cudaFree(d_fn_mask);
        if (d_b16_taps) cudaFree(d_b16_taps);
        if (d_b16_head) cudaFree(d_b16_head);
        if (d_b16_emb) cudaFree(d_b16_emb);
        ok = ok && ok_iq4xs;
    }
#endif

    std::error_code ec;
    fs::remove_all(tmpdir, ec);
    return ok;
}

// ============================================================================
// Real model parity + latency benchmark
// ============================================================================

struct ParityCase {
    int32_t ctx_len = 0;
    int32_t n_new = 0;
    int32_t anchor = 0;
    int32_t hidden = 0;
    int32_t n_taps = 0;
    int32_t vocab = 0;
    int32_t block_size = 8;
    std::vector<float> ctx_taps;
    std::vector<float> new_taps;
    std::vector<float> ref_fn;
    std::vector<int32_t> ref_drafts;
    std::vector<float> ref_probs;
    std::vector<int32_t> ref_topk_tok;
    std::vector<float> ref_topk_val;
    // Optional synthetic/extracted embed & head if no GGUF given
    std::vector<float> embed_rows;   // [2][hidden]: row 0 = anchor, row 1 = mask
    std::vector<uint16_t> head_bf16; // optional BF16 head [vocab][hidden]
};

bool load_parity_case(const std::string& path, ParityCase& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open parity case " + path;
        return false;
    }
    uint32_t magic = 0, ver = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    if (!f || magic != 0x32464450u || ver != 1u) {   // "PDF2" v1
        err = "bad parity case magic/version";
        return false;
    }
    int32_t hdr[8] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    out.ctx_len = hdr[0];
    out.n_new = hdr[1];
    out.anchor = hdr[2];
    out.hidden = hdr[3];
    out.n_taps = hdr[4];
    out.vocab = hdr[5];
    out.block_size = hdr[6];
    const int32_t has_head_bf16 = hdr[7];
    const int nd = out.block_size - 1;

    out.ctx_taps.resize((size_t) out.ctx_len * out.n_taps * out.hidden);
    out.new_taps.resize((size_t) out.n_new * out.n_taps * out.hidden);
    out.ref_fn.resize((size_t) out.block_size * out.hidden);
    out.ref_drafts.resize((size_t) nd);
    out.ref_probs.resize((size_t) nd);
    out.ref_topk_tok.resize((size_t) nd * 16);
    out.ref_topk_val.resize((size_t) nd * 16);
    out.embed_rows.resize((size_t) 2 * out.hidden);

    auto rd = [&](auto& vec) {
        if (!vec.empty()) f.read(reinterpret_cast<char*>(vec.data()), (std::streamsize) (vec.size() * sizeof(vec[0])));
    };
    rd(out.ctx_taps);
    rd(out.new_taps);
    rd(out.embed_rows);
    rd(out.ref_fn);
    rd(out.ref_drafts);
    rd(out.ref_probs);
    rd(out.ref_topk_tok);
    rd(out.ref_topk_val);
    if (has_head_bf16) {
        out.head_bf16.resize((size_t) out.vocab * out.hidden);
        rd(out.head_bf16);
    }
    if (!f) {
        err = "truncated parity case " + path;
        return false;
    }
    return true;
}

int run_real_mode(const std::string& model_dir, const std::string& gguf_path, const std::string& parity_path,
                  const std::string& quant_str, bool cb_q4, bool head_q4, int draft_vocab_n,
                  const std::string& draft_vocab_file, int ctx_len, int n_new, int iters, int target_n_layer) {
    // Load target token_embd & output.weight from GGUF if provided
    std::unique_ptr<strata::poly::Shards> shards;
    void* d_tok_embd = nullptr;
    uint32_t tok_type = 0;
    int64_t tok_vocab = 0;
    void* d_head = nullptr;
    uint32_t head_type = 0;
    int64_t head_rows = 0;

    ParityCase pcase;
    const bool have_parity = !parity_path.empty();
    if (have_parity) {
        std::string perr;
        if (!load_parity_case(parity_path, pcase, perr)) {
            std::fprintf(stderr, "ERROR: %s\n", perr.c_str());
            return 1;
        }
        std::fprintf(stderr, "Loaded parity case: ctx=%d n_new=%d anchor=%d hidden=%d taps=%d vocab=%d\n",
                     pcase.ctx_len, pcase.n_new, pcase.anchor, pcase.hidden, pcase.n_taps, pcase.vocab);
    }

    if (!gguf_path.empty()) {
        shards = std::make_unique<strata::poly::Shards>(gguf_path);
        const auto* te = shards->find("token_embd.weight");
        const auto* ow = shards->find("output.weight");
        if (!te || !ow) {
            std::fprintf(stderr, "ERROR: GGUF missing token_embd.weight or output.weight\n");
            return 1;
        }
        const size_t te_bytes = shards->payload(*te);
        const size_t ow_bytes = shards->payload(*ow);
        tok_type = te->type;
        tok_vocab = (int64_t) te->shape[1];
        head_type = ow->type;
        head_rows = (int64_t) ow->shape[1];
        cudaMalloc(&d_tok_embd, te_bytes);
        cudaMemcpy(d_tok_embd, shards->data(*te), te_bytes, cudaMemcpyHostToDevice);
        cudaMalloc(&d_head, ow_bytes);
        cudaMemcpy(d_head, shards->data(*ow), ow_bytes, cudaMemcpyHostToDevice);
        std::fprintf(stderr, "Loaded GGUF target tensors to GPU: token_embd type=%u (%.1f MiB), output.weight type=%u (%.1f MiB)\n",
                     tok_type, (double) te_bytes / 1048576.0, head_type, (double) ow_bytes / 1048576.0);
    } else if (have_parity && !pcase.head_bf16.empty()) {
        head_type = 30u;
        head_rows = pcase.vocab;
        cudaMalloc(&d_head, pcase.head_bf16.size() * 2u);
        cudaMemcpy(d_head, pcase.head_bf16.data(), pcase.head_bf16.size() * 2u, cudaMemcpyHostToDevice);
    } else {
        // Allocate synthetic Q6_K head & BF16 embed for standalone latency bench
        head_type = 14u;   // Q6_K
        head_rows = 248320;
        tok_type = 30u;
        tok_vocab = 248320;
        const size_t hb = strata::kernels::native_mmvq_weight_bytes(14, 2048, (int) head_rows);
        const size_t eb = (size_t) tok_vocab * 2048 * 2u;
        cudaMalloc(&d_head, hb);
        cudaMemset(d_head, 0x11, hb);
        cudaMalloc(&d_tok_embd, eb);
        cudaMemset(d_tok_embd, 0x3c, eb);
    }

    std::vector<DFlash2Drafter::WeightQuant> qmodes;
    if (quant_str == "all") {
        qmodes = {DFlash2Drafter::WeightQuant::kBF16, DFlash2Drafter::WeightQuant::kQ8_0,
                  DFlash2Drafter::WeightQuant::kQ4_0};
    } else if (quant_str == "bf16") {
        qmodes = {DFlash2Drafter::WeightQuant::kBF16};
    } else if (quant_str == "q8_0" || quant_str == "q8") {
        qmodes = {DFlash2Drafter::WeightQuant::kQ8_0};
    } else {
        qmodes = {DFlash2Drafter::WeightQuant::kQ4_0};
    }

    // Check strict tap bounds rejection once on the real model dir (taps=[19,23,27,31,35], so target_n_layer=35 must fail!)
    {
        DFlash2Drafter probe;
        std::string perr;
        DFlash2Drafter::LoadOptions opt;
        opt.target_n_layer = 35;
        if (probe.load(model_dir, 0, perr, opt)) {
            std::fprintf(stderr, "FAIL: real model did not reject target_n_layer=35 (max tap is 35!)\n");
            return 1;
        }
        std::fprintf(stderr, "[PASS] real model tap bounds check (target_n_layer=35 rejected): %s\n", perr.c_str());
    }

    std::vector<int32_t> dvocab;
    if (!draft_vocab_file.empty()) {
        std::string verr;
        if (!strata::poly::load_draft_vocab_file(draft_vocab_file, head_rows, dvocab, verr)) {
            std::fprintf(stderr, "FAIL draft-vocab-file: %s\n", verr.c_str());
            return 1;
        }
        std::fprintf(stderr, "Loaded draft vocab file %s: %zu ids\n", draft_vocab_file.c_str(), dvocab.size());
    } else if (draft_vocab_n > 0 && draft_vocab_n < head_rows) {
        dvocab.resize((size_t) draft_vocab_n);
        std::iota(dvocab.begin(), dvocab.end(), 0);
        // Ensure EOS (248044) is included if head_rows covers it
        if (head_rows > 248044 && draft_vocab_n > 1) dvocab.back() = 248044;
    }

    int failures = 0;
    for (auto qm : qmodes) {
        DFlash2Drafter df;
        std::string err;
        DFlash2Drafter::LoadOptions opt;
        opt.quant = qm;
        opt.codebook_q4 = cb_q4;
        opt.head_q4 = head_q4;
        opt.target_n_layer = target_n_layer;
        const auto t_load0 = Clock::now();
        if (!df.load(model_dir, 0, err, opt)) {
            std::fprintf(stderr, "FAIL load: %s\n", err.c_str());
            return 1;
        }
        const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_load0).count();
        const auto& C = df.config();
        std::fprintf(stderr, "\n=== DFlash2 [%s, cb=%s] loaded in %.1f ms | VRAM=%.1f MiB | "
                     "N=%d L=%d NH=%d NKV=%d HD=%d I=%d B=%d win=%d causal=%d theta=%.0f mask=%d ===\n",
                     df.weight_quant_name(), df.codebook_q4() ? "Q4_0" : "BF16", load_ms,
                     (double) df.vram_bytes() / 1048576.0, C.hidden_size, C.num_layers, C.num_heads, C.num_kv_heads,
                     C.head_dim, C.intermediate_size, C.block_size, C.sliding_window, (int) C.is_causal, C.rope_theta,
                     C.mask_token_id);

        if (d_tok_embd) {
            if (!df.bind_device_embed(d_tok_embd, tok_type, tok_vocab, err)) {
                std::fprintf(stderr, "FAIL bind_device_embed: %s\n", err.c_str());
                return 1;
            }
        } else if (have_parity) {
            if (!df.bind_host_embed(
                    [&](int32_t tok, float* out) {
                        const float* src = (tok == C.mask_token_id) ? (pcase.embed_rows.data() + C.hidden_size)
                                                                    : pcase.embed_rows.data();
                        std::memcpy(out, src, (size_t) C.hidden_size * sizeof(float));
                    },
                    err)) {
                std::fprintf(stderr, "FAIL bind_host_embed: %s\n", err.c_str());
                return 1;
            }
        }
        if (!df.bind_head(d_head, head_type, head_rows, dvocab, err)) {
            std::fprintf(stderr, "FAIL bind_head: %s\n", err.c_str());
            return 1;
        }

        // ---- Parity check against PyTorch reference case ----
        if (have_parity) {
            df.reset();
            float* d_ct = nullptr;
            const size_t ct_bytes = pcase.ctx_taps.size() * sizeof(float);
            if (ct_bytes > 0) {
                cudaMalloc(&d_ct, ct_bytes);
                cudaMemcpy(d_ct, pcase.ctx_taps.data(), ct_bytes, cudaMemcpyHostToDevice);
                if (!df.context(d_ct, pcase.ctx_len, 0, err)) {
                    std::fprintf(stderr, "FAIL parity context: %s\n", err.c_str());
                    return 1;
                }
                cudaFree(d_ct);
            }
            if (pcase.n_new > 0) {
                cudaMemcpy(df.landing(), pcase.new_taps.data(), pcase.new_taps.size() * sizeof(float),
                           cudaMemcpyHostToDevice);
            }
            int32_t got_tok[7] = {};
            float got_prob[7] = {};
            if (!df.draft(df.landing(), pcase.n_new, pcase.ctx_len, pcase.anchor, got_tok, got_prob, err)) {
                std::fprintf(stderr, "FAIL parity draft: %s\n", err.c_str());
                return 1;
            }
            std::vector<float> got_fn;
            df.debug_final_hidden(got_fn, err);
            double max_diff = 0.0, mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < pcase.ref_fn.size(); ++i) {
                const double a = got_fn[i], b = pcase.ref_fn[i];
                max_diff = std::max(max_diff, std::fabs(a - b));
                mse += (a - b) * (a - b);
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            const double rmse = std::sqrt(mse / (double) pcase.ref_fn.size());
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            int match = 0;
            for (int i = 0; i < pcase.block_size - 1; ++i)
                if (got_tok[i] == pcase.ref_drafts[i]) ++match;
            std::fprintf(stderr, "PARITY [%s]: cos=%.6f rmse=%.5f max_diff=%.5f drafts_match=%d/%d\n",
                         df.weight_quant_name(), cos_sim, rmse, max_diff, match, pcase.block_size - 1);
            std::fprintf(stderr, "  ref_drafts:");
            for (int i = 0; i < pcase.block_size - 1; ++i) std::fprintf(stderr, " %d(%.3f)", pcase.ref_drafts[i], pcase.ref_probs[i]);
            std::fprintf(stderr, "\n  gpu_drafts:");
            for (int i = 0; i < pcase.block_size - 1; ++i) std::fprintf(stderr, " %d(%.3f)", got_tok[i], got_prob[i]);
            std::fprintf(stderr, "\n");
            if (qm == DFlash2Drafter::WeightQuant::kBF16 && match != pcase.block_size - 1) {
                std::fprintf(stderr, "FAIL: BF16 parity token mismatch!\n");
                ++failures;
            }
        }

        // ---- Latency benchmark ----
        df.reset();
        const int tap_n = df.n_taps() * C.hidden_size;
        std::vector<float> dummy_taps((size_t) ctx_len * tap_n, 0.01f);
        float* d_ct = nullptr;
        cudaMalloc(&d_ct, dummy_taps.size() * sizeof(float));
        cudaMemcpy(d_ct, dummy_taps.data(), dummy_taps.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (!df.context(d_ct, ctx_len, 0, err)) {
            std::fprintf(stderr, "FAIL bench context: %s\n", err.c_str());
            return 1;
        }
        cudaFree(d_ct);
        cudaMemset(df.landing(), 0, (size_t) DFlash2Drafter::kMaxRows * tap_n * sizeof(float));
        if (!df.prepare(df.landing(), err)) {
            std::fprintf(stderr, "FAIL bench prepare: %s\n", err.c_str());
            return 1;
        }

        int32_t out_t[7] = {};
        float out_p[7] = {};
        // Warmup
        for (int i = 0; i < 20; ++i) {
            if (!df.draft(df.landing(), n_new, ctx_len, 100, out_t, out_p, err)) {
                std::fprintf(stderr, "FAIL warmup draft: %s\n", err.c_str());
                return 1;
            }
        }
        std::vector<double> times;
        times.reserve((size_t) iters);
        cudaEvent_t ea = nullptr, eb = nullptr;
        cudaEventCreate(&ea);
        cudaEventCreate(&eb);
        double gpu_sum = 0.0;
        for (int i = 0; i < iters; ++i) {
            const auto t0 = Clock::now();
            cudaEventRecord(ea, static_cast<cudaStream_t>(df.stream()));
            if (!df.draft_launch(df.landing(), n_new, ctx_len, 100 + (i & 31), err)) {
                std::fprintf(stderr, "FAIL bench draft: %s\n", err.c_str());
                return 1;
            }
            cudaEventRecord(eb, static_cast<cudaStream_t>(df.stream()));
            if (!df.draft_finish(out_t, out_p, err)) {
                std::fprintf(stderr, "FAIL bench finish: %s\n", err.c_str());
                return 1;
            }
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            float gms = 0.0f;
            cudaEventElapsedTime(&gms, ea, eb);
            gpu_sum += gms;
        }
        cudaEventDestroy(ea);
        cudaEventDestroy(eb);
        std::sort(times.begin(), times.end());
        const double mean = std::accumulate(times.begin(), times.end(), 0.0) / (double) times.size();
        const double med = times[times.size() / 2];
        const double p95 = times[(size_t) (times.size() * 0.95)];
        const double gpu_mean = gpu_sum / (double) iters;
        std::fprintf(stderr, "BENCH [%s, head_rows=%lld, ctx=%d, n_new=%d, iters=%d]: "
                     "wall_med=%.3f ms wall_mean=%.3f ms wall_p95=%.3f ms | gpu_mean=%.3f ms\n",
                     df.weight_quant_name(), (long long) (dvocab.empty() ? head_rows : (int64_t) dvocab.size()),
                     ctx_len, n_new, iters, med, mean, p95, gpu_mean);
    }

    if (d_tok_embd) cudaFree(d_tok_embd);
    if (d_head) cudaFree(d_head);
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir, gguf_path, parity_path, quant_str = "all", draft_vocab_file;
    bool cb_q4 = false, head_q4 = false, metal_optimize = false;
    int draft_vocab = 0, ctx_len = 512, n_new = 4, iters = 200, target_n_layer = 40;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = next();
        else if (a == "--gguf") gguf_path = next();
        else if (a == "--parity-in") parity_path = next();
        else if (a == "--quant") quant_str = next();
        else if (a == "--cb-q4") cb_q4 = true;
        else if (a == "--head-q4") head_q4 = true;
        else if (a == "--metal-optimize") metal_optimize = true;
        else if (a == "--draft-vocab") draft_vocab = std::atoi(next().c_str());
        else if (a == "--draft-vocab-file") draft_vocab_file = next();
        else if (a == "--ctx-len") ctx_len = std::atoi(next().c_str());
        else if (a == "--n-new") n_new = std::atoi(next().c_str());
        else if (a == "--iters") iters = std::atoi(next().c_str());
        else if (a == "--target-layers") target_n_layer = std::atoi(next().c_str());
        else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (model_dir.empty()) {
        const bool ok = run_synthetic_suite();
        if (ok) std::fprintf(stderr, "poly_dflash2_test: ALL SYNTHETIC TESTS PASSED\n");
        return ok ? 0 : 1;
    }
#if defined(STRATA_GPU_METAL)
    if (metal_optimize) {
        strata::gpu::metal::set_optimize(true);
    }
#else
    (void) metal_optimize;
#endif
    return run_real_mode(model_dir, gguf_path, parity_path, quant_str, cb_q4, head_q4, draft_vocab, draft_vocab_file,
                         ctx_len, n_new, iters, target_n_layer);
}
