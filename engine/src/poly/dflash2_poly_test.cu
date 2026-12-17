// src/poly/dflash2_poly_test.cu - standalone unit test, PyTorch parity checker, and latency bench for DFlash2Drafter.
//
// Modes:
//   1. No arguments (CTest): runs self-contained synthetic CPU-reference parity + bounds-check tests (returns 77 if no GPU).
//   2. --model-dir DIR [--gguf MODEL.gguf] [--quant bf16|q8_0|q4_0|all] [--cb-q4] [--draft-vocab N]
//      [--parity-in CASE.bin] [--ctx-len 512] [--n-new 4] [--iters 200]
//      Loads a real DFlash2 directory (e.g. RadixArk/Qwen4-35B-A3B-Dflash2), checks parity against a PyTorch/NumPy case
//      file if provided, and benchmarks graph-captured draft latency (ms/round).
#include "dflash2_poly.hpp"
#include "draft_head_q4.hpp"
#include "runtime.hpp"
#include "gguf_types.hpp"

#include "strata/kernels/native_mmvq.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "hw_topo.hpp"
#endif

#include <cuda_runtime.h>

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
#if defined(STRATA_GPU_METAL)
                if (is_causal) {
                    auto verify_tree_spec = [&](const strata::poly::PolyTreeSpec& ts, int expect_n, int max_dep,
                                                int max_w, const int32_t* tks, const float* prbs,
                                                const char* label) -> bool {
                        if (int(ts.n) != expect_n) {
                            std::fprintf(stderr, "FAIL %s: expected n=%d got %d\n", label, expect_n, int(ts.n));
                            return false;
                        }
                        int ch_cnt[16] = {};
                        int n_branch = 0;
                        for (int b = 0; b < int(ts.n); ++b) {
                            const int par = int(ts.parent[b]);
                            const int dep = int(ts.depth[b]);
                            const int bs = int(ts.branch_slot[b]);
                            if (b == 0) {
                                if (par != -1 || dep != 0 || ts.mask[0] != 1u || ts.anc[0][0] != 0) {
                                    std::fprintf(stderr, "FAIL %s: invalid root\n", label);
                                    return false;
                                }
                            } else {
                                if (par < 0 || par >= b || dep != int(ts.depth[par]) + 1 || dep > max_dep) {
                                    std::fprintf(stderr, "FAIL %s: bad node %d (par=%d dep=%d)\n", label, b, par, dep);
                                    return false;
                                }
                                ++ch_cnt[par];
                                if (ts.mask[b] != uint16_t(ts.mask[par] | (1u << b))) {
                                    std::fprintf(stderr, "FAIL %s: bad mask at %d\n", label, b);
                                    return false;
                                }
                                if (int(ts.anc[b][dep]) != b) {
                                    std::fprintf(stderr, "FAIL %s: bad anc self at %d\n", label, b);
                                    return false;
                                }
                                for (int d = 0; d < dep; ++d) {
                                    if (ts.anc[b][d] != ts.anc[par][d]) {
                                        std::fprintf(stderr, "FAIL %s: bad anc[%d][%d]\n", label, b, d);
                                        return false;
                                    }
                                }
                                if (tks[b - 1] < 0 || tks[b - 1] >= ref.V || !std::isfinite(prbs[b - 1]) ||
                                    prbs[b - 1] < 0.0f) {
                                    std::fprintf(stderr, "FAIL %s: bad draft[%d] tok=%d prob=%f\n", label, b - 1,
                                                 tks[b - 1], prbs[b - 1]);
                                    return false;
                                }
                            }
                            if (bs < -1 || bs >= strata::poly::PolyTreeSpec::kMaxBranchSlots) {
                                std::fprintf(stderr, "FAIL %s: branch_slot out of range (%d) at %d\n", label, bs, b);
                                return false;
                            }
                            if (bs >= 0) ++n_branch;
                        }
                        int expect_branch = 0;
                        for (int b = 0; b < int(ts.n); ++b) {
                            if (ch_cnt[b] > max_w) {
                                std::fprintf(stderr, "FAIL %s: node %d exceeded max_width (%d > %d)\n", label, b,
                                             ch_cnt[b], max_w);
                                return false;
                            }
                            if (ch_cnt[b] >= 2) ++expect_branch;
                        }
                        if (n_branch != expect_branch) {
                            std::fprintf(stderr, "FAIL %s: branch_slot count %d != %d\n", label, n_branch,
                                         expect_branch);
                            return false;
                        }
                        return true;
                    };

                    if (df.landing_rows() != DFlash2Drafter::kMaxTreeNodes) {
                        std::fprintf(stderr, "FAIL: landing_rows=%d expected %d\n", df.landing_rows(),
                                     DFlash2Drafter::kMaxTreeNodes);
                        return false;
                    }
                    // Test 12-node and 16-node trees (graph vs non-graph bit-exact)
                    for (int req_nodes : {12, 16}) {
                        df.reset();
                        df.set_max_drafts(7);
                        df.set_tree_mode(true, 1.0f, 0.96f, 4, req_nodes);
                        if (df.tree_nodes() != req_nodes || df.output_drafts() != req_nodes - 1) {
                            std::fprintf(stderr, "FAIL: tree_nodes/output_drafts mismatch for %d\n", req_nodes);
                            return false;
                        }
                        df.set_graphs_enabled(true);
                        if (!df.context(d_taps, n_pre, 0, err)) return false;
                        int32_t t_g[DFlash2Drafter::kMaxTreeDrafts] = {};
                        float p_g[DFlash2Drafter::kMaxTreeDrafts] = {};
                        if (!df.draft(df.landing(), n_new, n_pre, anchor, t_g, p_g, err)) {
                            std::fprintf(stderr, "FAIL: tree %d draft(graph): %s\n", req_nodes, err.c_str());
                            return false;
                        }
                        const auto* ts_g = df.last_tree();
                        if (!ts_g || !verify_tree_spec(*ts_g, req_nodes, 7, 4, t_g, p_g,
                                                       req_nodes == 12 ? "tree12_graph" : "tree16_graph")) {
                            return false;
                        }
                        strata::poly::PolyTreeSpec snap_g = *ts_g;

                        df.reset();
                        df.set_graphs_enabled(false);
                        if (!df.context(d_taps, n_pre, 0, err)) return false;
                        int32_t t_ng[DFlash2Drafter::kMaxTreeDrafts] = {};
                        float p_ng[DFlash2Drafter::kMaxTreeDrafts] = {};
                        if (!df.draft(df.landing(), n_new, n_pre, anchor, t_ng, p_ng, err)) {
                            std::fprintf(stderr, "FAIL: tree %d draft(nongraph): %s\n", req_nodes, err.c_str());
                            return false;
                        }
                        const auto* ts_ng = df.last_tree();
                        if (!ts_ng || std::memcmp(&snap_g, ts_ng, sizeof(snap_g)) != 0 ||
                            std::memcmp(t_g, t_ng, sizeof(t_g)) != 0 ||
                            std::memcmp(p_g, p_ng, sizeof(p_g)) != 0) {
                            std::fprintf(stderr, "FAIL: tree %d graph != nongraph\n", req_nodes);
                            return false;
                        }
                        std::fprintf(stderr, "[PASS] Metal tree-%d selector (depth<=7, graph==nongraph)\n", req_nodes);
                    }
                    // Exhaustion edge case: rows=2, max_width=2, max_nodes=16 -> max 1+2+4=7 nodes!
                    {
                        df.reset();
                        df.set_max_drafts(2);
                        df.set_tree_mode(true, 1.0f, 0.96f, 2, 16);
                        df.set_graphs_enabled(false);
                        if (!df.context(d_taps, n_pre, 0, err)) return false;
                        int32_t t_ex[DFlash2Drafter::kMaxTreeDrafts] = {};
                        float p_ex[DFlash2Drafter::kMaxTreeDrafts] = {};
                        std::fill(t_ex, t_ex + DFlash2Drafter::kMaxTreeDrafts, -999);
                        if (!df.draft(df.landing(), n_new, n_pre, anchor, t_ex, p_ex, err)) {
                            std::fprintf(stderr, "FAIL: tree exhaustion draft: %s\n", err.c_str());
                            return false;
                        }
                        const auto* ts_ex = df.last_tree();
                        if (!ts_ex || !verify_tree_spec(*ts_ex, 7, 2, 2, t_ex, p_ex, "tree_exhaustion")) {
                            return false;
                        }
                        for (int i = 6; i < DFlash2Drafter::kMaxTreeDrafts; ++i) {
                            if (t_ex[i] != 0 || p_ex[i] != 0.0f) {
                                std::fprintf(stderr, "FAIL: tree exhaustion tail[%d] not zeroed (%d, %f)\n", i,
                                             t_ex[i], p_ex[i]);
                                return false;
                            }
                        }
                        std::fprintf(stderr, "[PASS] Metal tree exhaustion guard (rows=2, w=2, req=16 -> n=7)\n");
                    }
                    // Fused single-sync tree verify+draft parity (q4_df2_eval_accept_tree + df2_gather_taps_path +
                    // fused_tree_exec graph & non-graph) vs sequential reference across n_acc={1, 5, 8} with
                    // NaN-poisoned unaccepted rows in landing()!
                    {
                        if (!df.bind_device_embed(d_emb, 0u, ref.V, err)) {
                            std::fprintf(stderr, "FAIL bind_device_embed for fused tree: %s\n", err.c_str());
                            return false;
                        }
                        const int8_t raw_par[16] = {-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 8, 12, 0, 1};
                        int32_t raw_tok[16] = {};
                        for (int i = 0; i < 16; ++i) raw_tok[i] = (i * 3 + 2) % ref.V;
                        raw_tok[14] = raw_tok[8];  // duplicate sibling under root for tie-break test
                        strata::poly::PolyTreeSpec ftree{};
                        int32_t fdfs_tok[15] = {};
                        strata::poly::rebuild_poly_tree_dfs(16, raw_par, raw_tok, nullptr, ftree, fdfs_tok, nullptr);
                        int32_t fwin_tok[16] = {};
                        fwin_tok[0] = raw_tok[0];
                        for (int i = 1; i < 16; ++i) fwin_tok[i] = fdfs_tok[i - 1];
                        auto find_ch = [&](int cur, int32_t tok) -> int {
                            for (int b = cur + 1; b < 16; ++b)
                                if (int(ftree.parent[b]) == cur && fwin_tok[b] == tok) return b;
                            return -1;
                        };
                        const int fn1 = find_ch(0, raw_tok[1]);
                        const int fn2 = find_ch(fn1, raw_tok[2]);
                        const int fn3 = find_ch(fn2, raw_tok[3]);
                        const int fn4 = find_ch(fn3, raw_tok[4]);
                        const int fn5 = find_ch(fn4, raw_tok[5]);
                        const int fn6 = find_ch(fn5, raw_tok[6]);
                        const int fn7 = find_ch(fn6, raw_tok[7]);
                        const int fn8 = find_ch(0, raw_tok[8]);
                        const int fn9 = find_ch(fn8, raw_tok[9]);
                        const int fn10 = find_ch(fn9, raw_tok[10]);
                        const int fn11 = find_ch(fn10, raw_tok[11]);

                        strata::poly::PolyTreeSpec* d_ftree = nullptr;
                        int32_t* d_fwin = nullptr;
                        strata::poly::Likeliest* d_fpicks = nullptr;
                        cudaStream_t fstream = nullptr;
                        cudaMalloc((void**) &d_ftree, sizeof(ftree));
                        cudaMalloc((void**) &d_fwin, 16 * sizeof(int32_t));
                        cudaMalloc((void**) &d_fpicks, 16 * sizeof(strata::poly::Likeliest));
                        cudaStreamCreate(&fstream);
                        cudaMemcpy(d_ftree, &ftree, sizeof(ftree), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_fwin, fwin_tok, sizeof(fwin_tok), cudaMemcpyHostToDevice);

                        struct FCase {
                            const char* name;
                            std::vector<int> path;
                            int32_t anchor;
                        };
                        const std::vector<FCase> fcases = {
                            {"root_n1", {0}, (anchor + 1) % ref.V},
                            {"forked_n5", {0, fn8, fn9, fn10, fn11}, (anchor + 3) % ref.V},
                            {"max_n8", {0, fn1, fn2, fn3, fn4, fn5, fn6, fn7}, (anchor + 5) % ref.V},
                        };

                        bool f_ok = true;
                        for (const auto& fc : fcases) {
                            const int n_acc = (int) fc.path.size();
                            // Build 16-row landing with real taps at path[k] and quiet_NaN on ALL unaccepted rows
                            std::vector<float> h_land(16u * (size_t) TAP_N, std::numeric_limits<float>::quiet_NaN());
                            std::vector<float> h_ref_ctx((size_t) n_acc * (size_t) TAP_N);
                            for (int k = 0; k < n_acc; ++k) {
                                const float* src = taps.data() + (size_t) (n_pre + (k % n_new)) * (size_t) TAP_N;
                                std::memcpy(h_land.data() + (size_t) fc.path[k] * (size_t) TAP_N, src,
                                            (size_t) TAP_N * sizeof(float));
                                std::memcpy(h_ref_ctx.data() + (size_t) k * (size_t) TAP_N, src,
                                            (size_t) TAP_N * sizeof(float));
                            }
                            float* d_ref_ctx = nullptr;
                            cudaMalloc((void**) &d_ref_ctx, h_ref_ctx.size() * sizeof(float));
                            cudaMemcpy(d_ref_ctx, h_ref_ctx.data(), h_ref_ctx.size() * sizeof(float),
                                       cudaMemcpyHostToDevice);

                            std::vector<strata::poly::Likeliest> hpicks(16);
                            for (int i = 0; i < 16; ++i) hpicks[i] = {(ref.V - 1 - i) % ref.V, 0.25f};
                            for (int k = 0; k + 1 < n_acc; ++k) hpicks[(size_t) fc.path[k]] = {fwin_tok[fc.path[k + 1]], 0.9f};
                            hpicks[(size_t) fc.path.back()] = {fc.anchor, 0.85f};
                            cudaMemcpy(d_fpicks, hpicks.data(), hpicks.size() * sizeof(strata::poly::Likeliest),
                                       cudaMemcpyHostToDevice);

                            // Sequential reference: context(h_ref_ctx, n_acc, n_pre) -> draft(nullptr, 0, n_pre+n_acc, fc.anchor)
                            df.reset();
                            df.set_max_drafts(7);
                            df.set_tree_mode(true, 1.0f, 0.96f, 4, 12);
                            df.set_graphs_enabled(false);
                            if (!df.context(d_taps, n_pre, 0, err) ||
                                !df.context(d_ref_ctx, n_acc, n_pre, err)) {
                                std::fprintf(stderr, "FAIL fused tree ref ctx (%s): %s\n", fc.name, err.c_str());
                                f_ok = false;
                            }
                            int32_t t_ref[DFlash2Drafter::kMaxTreeDrafts] = {};
                            float p_ref[DFlash2Drafter::kMaxTreeDrafts] = {};
                            if (f_ok && !df.draft(nullptr, 0, n_pre + n_acc, fc.anchor, t_ref, p_ref, err)) {
                                std::fprintf(stderr, "FAIL fused tree ref draft (%s): %s\n", fc.name, err.c_str());
                                f_ok = false;
                            }
                            strata::poly::PolyTreeSpec ref_ts = df.last_tree() ? *df.last_tree() : strata::poly::PolyTreeSpec{};

                            // Test both graphs_on = false and graphs_on = true (fused_tree_exec)
                            for (bool use_g : {false, true}) {
                                if (!f_ok) break;
                                df.reset();
                                df.set_max_drafts(7);
                                df.set_tree_mode(true, 1.0f, 0.96f, 4, 12);
                                df.set_graphs_enabled(use_g);
                                cudaMemcpy(df.landing(), h_land.data(), h_land.size() * sizeof(float),
                                           cudaMemcpyHostToDevice);
                                if (!df.context(d_taps, n_pre, 0, err)) {
                                    std::fprintf(stderr, "FAIL fused tree pre (%s, g=%d): %s\n", fc.name, int(use_g),
                                                 err.c_str());
                                    f_ok = false;
                                    break;
                                }
                                if (!df.draft_fused_after_window(df.landing(), 16, d_fpicks, d_fwin, n_pre, fstream,
                                                                 err, d_ftree)) {
                                    std::fprintf(stderr, "FAIL draft_fused_after_window tree (%s, g=%d): %s\n",
                                                 fc.name, int(use_g), err.c_str());
                                    f_ok = false;
                                    break;
                                }
                                cudaStreamSynchronize(fstream);
                                int32_t t_got[DFlash2Drafter::kMaxTreeDrafts] = {};
                                float p_got[DFlash2Drafter::kMaxTreeDrafts] = {};
                                int got_right = -1;
                                int32_t got_anc = -1;
                                df.read_fused_draft(t_got, p_got, &got_right, &got_anc);
                                const auto* got_ts = df.last_tree();
                                if (got_right != n_acc - 1 || got_anc != fc.anchor || !got_ts ||
                                    std::memcmp(&ref_ts, got_ts, sizeof(ref_ts)) != 0 ||
                                    std::memcmp(t_ref, t_got, sizeof(t_ref)) != 0 ||
                                    std::memcmp(p_ref, p_got, sizeof(p_ref)) != 0) {
                                    std::fprintf(stderr,
                                                 "FAIL fused tree parity (%s, g=%d): right=%d/%d anc=%d/%d\n",
                                                 fc.name, int(use_g), got_right, n_acc - 1, got_anc, fc.anchor);
                                    f_ok = false;
                                }
                            }
                            cudaFree(d_ref_ctx);
                            if (!f_ok) break;
                        }
                        cudaStreamDestroy(fstream);
                        cudaFree(d_fpicks);
                        cudaFree(d_fwin);
                        cudaFree(d_ftree);
                        if (!f_ok) return false;
                        std::fprintf(stderr, "[PASS] Metal fused tree verify+draft parity (n_acc=1,5,8; graph==nongraph==ref; NaN-poisoned unaccepted rows)\n");
                    }
                    // Restore linear mode for cleanliness
                    df.set_max_drafts(7);
                    df.set_tree_mode(false);
                }
#endif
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
            if (!check_curated_arm(false, "curated_vocab_native", vram_native)) {
                cudaFree(d_phead);
                cudaFree(d_emb);
                cudaFree(d_head);
                cudaFree(d_taps);
                return false;
            }
            // Verify multi-column batched context() (n=100 > 64, non-multiple of 64) under Q8_0 matches CPU ref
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

                DFlash2Drafter df_ctx;
                std::string err;
                DFlash2Drafter::LoadOptions opt;
                opt.quant = DFlash2Drafter::WeightQuant::kQ8_0;
                opt.target_n_layer = 4;
                opt.target_n_embd = N;
                opt.target_n_vocab = ref.V;
                int32_t bt[7] = {};
                float bp[7] = {};
                std::vector<float> big_gpu_fn;
                const bool ok_ctx = df_ctx.load(tmpdir.string(), 0, err, opt) &&
                                    df_ctx.bind_device_embed(d_emb, 0u, ref.V, err) &&
                                    df_ctx.bind_head(d_head, 0u, ref.V, {}, err) &&
                                    df_ctx.context(d_big_taps, n_big, 0, err) &&
                                    df_ctx.draft(nullptr, 0, n_big, anchor, bt, bp, err) &&
                                    df_ctx.debug_final_hidden(big_gpu_fn, err);
                cudaFree(d_big_taps);
                if (!ok_ctx) {
                    std::fprintf(stderr, "FAIL batched_ctx_q8_0(n=%d): %s\n", n_big, err.c_str());
                    cudaFree(d_phead);
                    cudaFree(d_emb);
                    cudaFree(d_head);
                    cudaFree(d_taps);
                    return false;
                }
                double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < big_ref_fn.size(); ++i) {
                    const double a = big_gpu_fn[i], b = big_ref_fn[i];
                    mse += (a - b) * (a - b);
                    dot += a * b;
                    na += a * a;
                    nb += b * b;
                }
                const double rmse = std::sqrt(mse / (double) big_ref_fn.size());
                const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                std::fprintf(stderr, "[PASS] batched_ctx_q8_0(n=%d): cos=%.6f rmse=%.6f\n", n_big, cos_sim, rmse);
                if (rmse > 5e-2 || cos_sim < 0.995) {
                    std::fprintf(stderr, "FAIL batched_ctx_q8_0(n=%d): cos=%.6f rmse=%.6f\n", n_big, cos_sim, rmse);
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
        }

        cudaFree(d_emb);
        cudaFree(d_head);
        cudaFree(d_taps);
        return true;
    };

    bool ok = run_case(true) && run_case(false);

#if defined(STRATA_GPU_METAL)
    // Metal MMA32 (total_rows >= 2048) & MMA64 (total_rows >= 8192) parity for both Q8_0 and Q4_0 vs
    // non-MMA FP32 df2_gemm_{q8,q4} (optimize=false) and CPU FP64 reference (plus I=512 non-MMA path
    // and kAuto quant defaults).
    if (ok) {
        const bool prev_opt = strata::gpu::metal::optimize();
        for (int inter_sz : {512, 2048, 4096}) {
            const fs::path mmadir = tmpdir / ("mma_" + std::to_string(inter_sz));
            fs::create_directories(mmadir);
            CpuRef ref;
            ref.L = 1;
            ref.I = inter_sz;
            ref.is_causal = true;
            Rng rng(uint64_t(303 + inter_sz));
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
            const std::string p = "layers.0.";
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
            write_safetensors((mmadir / "model.safetensors").string(), tensors);
            {
                std::ofstream cf(mmadir / "config.json");
                cf << "{\n"
                   << "  \"hidden_size\": " << N << ",\n"
                   << "  \"vocab_size\": " << ref.V << ",\n"
                   << "  \"draft_vocab_size\": " << ref.V << ",\n"
                   << "  \"num_hidden_layers\": 1,\n"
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
            ref.embed.resize((size_t) ref.V * N);
            ref.head.resize((size_t) ref.V * N);
            for (float& x : ref.embed) x = rng.uniform(-0.3f, 0.3f);
            for (float& x : ref.head) x = rng.uniform(-0.3f, 0.3f);
            float *d_emb = nullptr, *d_head = nullptr, *d_taps = nullptr;
            const int n_pre = 8, n_new = 4, n_tot = n_pre + n_new, anchor = 5;
            std::vector<float> taps((size_t) n_tot * TAP_N);
            for (float& x : taps) x = rng.uniform(-0.4f, 0.4f);
            cudaMalloc(&d_emb, ref.embed.size() * 4);
            cudaMalloc(&d_head, ref.head.size() * 4);
            cudaMalloc(&d_taps, taps.size() * 4);
            cudaMemcpy(d_emb, ref.embed.data(), ref.embed.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_head, ref.head.data(), ref.head.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice);
            std::vector<float> ref_fn, ref_probs;
            std::vector<int32_t> ref_drafts;
            ref.run(taps, n_tot, anchor, ref_fn, ref_drafts, ref_probs);

            for (auto qmode : {DFlash2Drafter::WeightQuant::kQ8_0, DFlash2Drafter::WeightQuant::kQ4_0}) {
                DFlash2Drafter df;
                std::string err;
                DFlash2Drafter::LoadOptions opt;
                opt.quant = qmode;
                opt.target_n_layer = 4;
                opt.target_n_embd = N;
                opt.target_n_vocab = ref.V;
                if (!df.load(mmadir.string(), 0, err, opt) ||
                    !df.bind_device_embed(d_emb, 0u, ref.V, err) ||
                    !df.bind_head(d_head, 0u, ref.V, {}, err)) {
                    std::fprintf(stderr, "FAIL metal MMA I=%d load/bind: %s\n", I, err.c_str());
                    ok = false;
                    break;
                }
                df.set_graphs_enabled(false);
                // Baseline: optimize=false -> non-MMA df2_gemm_{q8,q4}
                strata::gpu::metal::set_optimize(false);
                int32_t base_tok[7] = {};
                float base_prob[7] = {};
                std::vector<float> base_fn;
                if (!df.context(d_taps, n_pre, 0, err)) { ok = false; break; }
                cudaMemcpy(df.landing(), taps.data() + (size_t) n_pre * TAP_N, (size_t) n_new * TAP_N * 4,
                           cudaMemcpyHostToDevice);
                if (!df.draft(df.landing(), n_new, n_pre, anchor, base_tok, base_prob, err) ||
                    !df.debug_final_hidden(base_fn, err)) {
                    std::fprintf(stderr, "FAIL metal MMA I=%d base draft: %s\n", I, err.c_str());
                    ok = false;
                    break;
                }
                // MMA path: optimize=true -> df2_gemm_{q8,q4}_mma{32,64} on gate+up (2*I rows)
                df.reset();
                strata::gpu::metal::set_optimize(true);
                int32_t mma_tok[7] = {};
                float mma_prob[7] = {};
                std::vector<float> mma_fn;
                if (!df.context(d_taps, n_pre, 0, err)) { ok = false; break; }
                if (!df.draft(df.landing(), n_new, n_pre, anchor, mma_tok, mma_prob, err) ||
                    !df.debug_final_hidden(mma_fn, err)) {
                    std::fprintf(stderr, "FAIL metal MMA I=%d mma draft: %s\n", I, err.c_str());
                    ok = false;
                    break;
                }
                double mma_vs_base = 0.0, dot = 0.0, na = 0.0, nb = 0.0, dot_mb = 0.0, n_b = 0.0;
                double row_max[8] = {};
                for (size_t i = 0; i < ref_fn.size(); ++i) {
                    const double dfv = std::fabs(double(mma_fn[i]) - double(base_fn[i]));
                    mma_vs_base = std::max(mma_vs_base, dfv);
                    row_max[i / (size_t) N] = std::max(row_max[i / (size_t) N], dfv);
                    dot += double(mma_fn[i]) * double(ref_fn[i]);
                    na += double(mma_fn[i]) * double(mma_fn[i]);
                    nb += double(ref_fn[i]) * double(ref_fn[i]);
                    dot_mb += double(mma_fn[i]) * double(base_fn[i]);
                    n_b += double(base_fn[i]) * double(base_fn[i]);
                }
                const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                const double cos_mb = dot_mb / (std::sqrt(na) * std::sqrt(n_b) + 1e-12);
                const double cos_lim = (qmode == DFlash2Drafter::WeightQuant::kQ8_0) ? 0.995 : 0.950;
                bool tok_eq = true;
                for (int i = 0; i < 7; ++i) tok_eq = tok_eq && (mma_tok[i] == base_tok[i]);
                std::fprintf(stderr, "[metal mma I=%d %-4s] max_vs_nonmma=%.6g cos_vs_nonmma=%.7f cos_vs_cpu=%.6f tok_eq=%s "
                                     "rows=[%.2g,%.2g,%.2g,%.2g,%.2g,%.2g,%.2g,%.2g]\n",
                             I, df.weight_quant_name(), mma_vs_base, cos_mb, cos_sim, tok_eq ? "YES" : "NO",
                             row_max[0], row_max[1], row_max[2], row_max[3], row_max[4], row_max[5], row_max[6], row_max[7]);
                // Note: intermediate activations are dynamically quantized to Q8_0 (int8) between GEMMs,
                // so a ~1e-6 FP32 summation-order difference can flip a single k+0.5 rounding tie (~0.04 max_diff
                // on that row) while keeping cos_vs_nonmma >= 0.9999 and identical draft tokens.
                if (cos_mb < 0.9999 || mma_vs_base > 0.08 || cos_sim < cos_lim || !tok_eq) {
                    std::fprintf(stderr, "FAIL metal MMA I=%d %s parity mismatch!\n", I, df.weight_quant_name());
                    ok = false;
                    break;
                }
            }
            cudaFree(d_emb);
            cudaFree(d_head);
            cudaFree(d_taps);
            if (!ok) break;
        }
        // Verify WeightQuant::kAuto default: Q4_0 on Apple10 (with autotune), Q8_0 on older Macs,
        // and explicit STRATA_POLY_DF2_QUANT override always wins.
        if (ok) {
            const fs::path autodir = tmpdir / "mma_2048";
            auto check_auto_quant = [&](bool sim_a10, const char* env_val, const char* want_name) -> bool {
                ScopedEnv env_q("STRATA_POLY_DF2_QUANT", env_val);
                strata::poly::metal_detail::MetalHwTopo t = strata::poly::metal_detail::hw_topo();
                t.is_apple10 = sim_a10;
                strata::poly::metal_detail::set_hw_topo_override_for_test(&t);
                DFlash2Drafter df;
                std::string err;
                DFlash2Drafter::LoadOptions opt;
                opt.quant = DFlash2Drafter::WeightQuant::kAuto;
                opt.target_n_layer = 4;
                opt.target_n_embd = 512;
                opt.target_n_vocab = 64;
                const bool loaded = df.load(autodir.string(), 0, err, opt);
                strata::poly::metal_detail::set_hw_topo_override_for_test(nullptr);
                if (!loaded) {
                    std::fprintf(stderr, "FAIL metal kAuto load (a10=%d env=%s): %s\n",
                                 int(sim_a10), env_val ? env_val : "<unset>", err.c_str());
                    return false;
                }
                const char* got = df.weight_quant_name();
                if (std::strcmp(got, want_name) != 0) {
                    std::fprintf(stderr, "FAIL metal kAuto quant (a10=%d env=%s): got=%s want=%s\n",
                                 int(sim_a10), env_val ? env_val : "<unset>", got, want_name);
                    return false;
                }
                return true;
            };
            ok = check_auto_quant(true, nullptr, "Q8_0") &&
                 check_auto_quant(false, nullptr, "Q8_0") &&
                 check_auto_quant(true, "q4_0", "Q4_0") &&
                 check_auto_quant(false, "q4_0", "Q4_0") &&
                 check_auto_quant(true, "q8_0", "Q8_0");
            if (ok) {
                std::fprintf(stderr, "[PASS] metal kAuto quant defaults (apple10->Q8_0, non-apple10->Q8_0, env override)\n");
            }
        }
        strata::gpu::metal::set_optimize(prev_opt);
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
