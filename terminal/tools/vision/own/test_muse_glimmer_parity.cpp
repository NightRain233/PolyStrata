// tools/vision/own/test_muse_glimmer_parity.cpp - synthetic end-to-end Muse Glimmer 1.5 / 1.0 parity test:
// validates VitCpu against an independent direct block-mask reference AND VitGpu (Metal / CUDA / HIP) against VitCpu
// across 1-window, 4-window, rectangular 6-window (partial edge windows), Q8_0 weights, and legacy swap_pos_wh=true.
#include "gguf_lite.h"
#include "image_prep.h"
#include "vit_cpu.h"
#include "vit_geometry.h"
#include "vit_ref.h"
#ifdef STRATA_VIT_GPU
#include "vit_gpu.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

using namespace strata_vit;

namespace {

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

struct Rng {
    uint32_t s = 12345u;
    float next() {
        s = s * 1664525u + 1013904223u;
        return (float) ((s >> 8) & 0xffffu) / 32768.0f - 1.0f;
    }
};

uint16_t f32_to_f16_portable(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man = (man | 0x800000u) >> (1 - exp);
        return (uint16_t) (sign | ((man + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t out = sign | ((uint32_t) exp << 10) | ((man + 0x1000u) >> 13);
    return (uint16_t) out;
}

uint16_t f32_to_bf16_portable(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string prev;
    ScopedEnv(const char* n, const char* v) : name(n) {
        if (const char* old = std::getenv(n)) { had = true; prev = old; }
        set_env_var(n, v);
    }
    ~ScopedEnv() {
        set_env_var(name.c_str(), had ? prev.c_str() : nullptr);
    }
};

bool want_gpu_tests(std::string& why) {
    if (const char* e = std::getenv("STRATA_VIT_CPU_ONLY"); e && *e && std::strcmp(e, "0") != 0) {
        why = "STRATA_VIT_CPU_ONLY";
        return false;
    }
#ifdef STRATA_VIT_GPU
    return VitGpu::available(why);
#else
    why = "built without GPU";
    return false;
#endif
}

std::string temp_dir_str() {
    if (const char* d = std::getenv("TMPDIR"); d && *d) return d;
    if (const char* d = std::getenv("TEMP"); d && *d) return d;
    if (const char* d = std::getenv("TMP"); d && *d) return d;
#ifdef _WIN32
    return ".";
#else
    return "/tmp";
#endif
}

#ifdef STRATA_VIT_METAL
bool env_is_falsy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    std::string s(v);
    for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch = (char) (ch - 'A' + 'a');
    return s == "0" || s == "false" || s == "off" || s == "no";
}
#endif

struct GgufWriter {
    std::vector<unsigned char> b;
    template <class T> void put(T v) {
        const unsigned char* p = (const unsigned char*) &v;
        b.insert(b.end(), p, p + sizeof v);
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void raw(const void* p, size_t n) { b.insert(b.end(), (const unsigned char*) p, (const unsigned char*) p + n); }
    void pad32() { while (b.size() % 32) b.push_back(0); }
};

void pack_q8_0(const std::vector<float>& vals, GgufWriter& w) {
    const size_t n = vals.size();
    for (size_t i = 0; i < n; i += 32) {
        float amax = 0.0f;
        for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(vals[i + j]));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        w.put<uint16_t>(f32_to_f16_portable(d));
        for (size_t j = 0; j < 32; ++j) {
            int q = (int) std::lround(vals[i + j] * id);
            q = std::max(-127, std::min(127, q));
            w.put<int8_t>((int8_t) q);
        }
    }
}

struct MuseDims {
    int L = 4, D = 64, H = 4, F = 128, P = 4, G = 4, K = 2, H0 = 96, H1 = 96, OUT = 80;
};

void write_synthetic_muse_gguf(const std::string& path, const char* proj_type, bool two_taps, uint32_t mat_type,
                               const MuseDims& dm, uint32_t seed) {
    const int L = dm.L, D = dm.D, H = dm.H, F = dm.F, P = dm.P, G = dm.G, K = dm.K;
    const int M_IN = D * K * K, H0 = dm.H0, H1 = dm.H1, OUT = dm.OUT;
    const int K0 = 3 * P * P;
    Rng rng{seed};
    auto vec_f = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng.next() * sc;
        return v;
    };
    auto ones_f = [&](size_t n) {
        std::vector<float> v(n, 1.0f);
        for (size_t i = 0; i < n; ++i) v[i] += rng.next() * 0.05f;
        return v;
    };
    struct TSpec { std::string name; std::vector<int64_t> ne; uint32_t type; std::vector<float> vals; };
    std::vector<TSpec> ts;
    auto add_f32 = [&](const std::string& n, std::vector<int64_t> ne, std::vector<float> v) { ts.push_back({n, ne, GT_F32, std::move(v)}); };
    auto add_mat = [&](const std::string& n, std::vector<int64_t> ne, std::vector<float> v) { ts.push_back({n, ne, mat_type, std::move(v)}); };

    add_f32("v.patch_embd.weight", {P, P, 3, D}, vec_f((size_t) K0 * D, 0.08f));
    if (two_taps) add_f32("v.patch_embd.weight.1", {P, P, 3, D}, vec_f((size_t) K0 * D, 0.08f));
    add_f32("v.position_embd.weight", {D, G * G}, vec_f((size_t) G * G * D, 0.12f));
    add_f32("v.pre_ln.weight", {D}, ones_f(D));
    add_f32("v.pre_ln.bias", {D}, vec_f(D, 0.03f));
    add_f32("v.post_ln.weight", {D}, ones_f(D));
    add_f32("v.post_ln.bias", {D}, vec_f(D, 0.03f));
    add_mat("mm.0.weight", {M_IN, H0}, vec_f((size_t) M_IN * H0, 0.06f));
    add_mat("mm.1.weight", {H0, H1}, vec_f((size_t) H0 * H1, 0.07f));
    add_mat("mm.2.weight", {H1, OUT}, vec_f((size_t) H1 * OUT, 0.07f));

    for (int il = 0; il < L; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        add_f32(p + "ln1.weight", {D}, ones_f(D));
        add_f32(p + "ln1.bias", {D}, vec_f(D, 0.02f));
        add_f32(p + "ln2.weight", {D}, ones_f(D));
        add_f32(p + "ln2.bias", {D}, vec_f(D, 0.02f));
        for (const char* qkvo : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add_mat(p + qkvo + ".weight", {D, D}, vec_f((size_t) D * D, 0.08f));
            add_f32(p + qkvo + ".bias", {D}, vec_f(D, 0.02f));
        }
        add_mat(p + "ffn_up.weight", {D, F}, vec_f((size_t) D * F, 0.07f));
        add_f32(p + "ffn_up.bias", {F}, vec_f(F, 0.02f));
        add_mat(p + "ffn_down.weight", {F, D}, vec_f((size_t) F * D, 0.07f));
        add_f32(p + "ffn_down.bias", {D}, vec_f(D, 0.02f));
    }

    GgufWriter w;
    w.raw("GGUF", 4);
    w.put<uint32_t>(3);
    w.put<uint64_t>(ts.size());
    w.put<uint64_t>(14);
    auto kv_str = [&](const char* k, const char* v) { w.str(k); w.put<uint32_t>(8); w.str(v); };
    auto kv_u32 = [&](const char* k, uint32_t v) { w.str(k); w.put<uint32_t>(4); w.put<uint32_t>(v); };
    auto kv_f32 = [&](const char* k, float v) { w.str(k); w.put<uint32_t>(6); w.put<float>(v); };
    auto kv_bool = [&](const char* k, bool v) { w.str(k); w.put<uint32_t>(7); w.put<uint8_t>(v ? 1 : 0); };
    auto kv_arr3 = [&](const char* k, float a, float b, float c) {
        w.str(k); w.put<uint32_t>(9); w.put<uint32_t>(6); w.put<uint64_t>(3);
        w.put<float>(a); w.put<float>(b); w.put<float>(c);
    };
    kv_str("general.architecture", "clip");
    kv_bool("clip.has_vision_encoder", true);
    kv_str("clip.vision.projector_type", proj_type);
    kv_u32("clip.vision.block_count", L);
    kv_u32("clip.vision.embedding_length", D);
    kv_u32("clip.vision.attention.head_count", H);
    kv_u32("clip.vision.feed_forward_length", F);
    kv_u32("clip.vision.patch_size", P);
    kv_u32("clip.vision.spatial_merge_size", K);
    kv_u32("clip.vision.image_size", P * G);
    kv_u32("clip.vision.projection_dim", OUT);
    kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    kv_arr3("clip.vision.image_mean", 0.5f, 0.5f, 0.5f);
    kv_arr3("clip.vision.image_std", 0.5f, 0.5f, 0.5f);

    uint64_t off = 0;
    for (const auto& t : ts) {
        w.str(t.name);
        w.put<uint32_t>((uint32_t) t.ne.size());
        for (int64_t d : t.ne) w.put<uint64_t>((uint64_t) d);
        w.put<uint32_t>(t.type);
        w.put<uint64_t>(off);
        const uint64_t nb = t.type == GT_F32 ? t.vals.size() * 4ULL
                          : (t.type == GT_F16 || t.type == GT_BF16) ? t.vals.size() * 2ULL
                          : (t.vals.size() / 32ULL) * 34ULL;
        off += (nb + 31ULL) / 32ULL * 32ULL;
    }
    w.pad32();
    for (const auto& t : ts) {
        if (t.type == GT_F32) {
            w.raw(t.vals.data(), t.vals.size() * 4);
        } else if (t.type == GT_F16) {
            for (float v : t.vals) w.put<uint16_t>(f32_to_f16_portable(v));
        } else if (t.type == GT_BF16) {
            for (float v : t.vals) w.put<uint16_t>(f32_to_bf16_portable(v));
        } else {
            pack_q8_0(t.vals, w);
        }
        w.pad32();
    }

    FILE* fp = std::fopen(path.c_str(), "wb");
    CHECK(fp != nullptr);
    if (fp) { std::fwrite(w.b.data(), 1, w.b.size(), fp); std::fclose(fp); }
}

// Independent unpermuted scalar reference oracle (uses explicit block-diagonal spatial mask without sp_perm/inv_perm)
// to verify mathematical exactness of VitCpu's window permutation, RoPE, sparse/global schedule, pixel shuffle, and 3-layer MLP.
std::vector<float> ref_muse_glimmer(const Gguf& gg, const VitGeometry& g, const PreparedImage& img) {
    auto read = [&](const std::string& name) {
        const GgufTensorInfo* t = gg.tensor(name);
        std::vector<float> v((size_t) t->nelem());
        std::string err;
        CHECK(gg.read_f32(*t, v.data(), err));
        return v;
    };
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, G = g.pos_grid, K = g.merge;
    const int pw = img.w / P, ph = img.h / P, N = pw * ph, K0 = 3 * P * P;
    const float eps = g.eps;

    std::vector<float> pw_w = read("v.patch_embd.weight");
    if (g.patch_taps == 2) {
        auto pw_w1 = read("v.patch_embd.weight.1");
        for (size_t i = 0; i < pw_w.size(); ++i) pw_w[i] += pw_w1[i];
    }
    auto pos = read("v.position_embd.weight");
    auto pre_w = read("v.pre_ln.weight"), pre_b = read("v.pre_ln.bias");
    auto post_w = read("v.post_ln.weight"), post_b = read("v.post_ln.bias");
    auto mm0 = read("mm.0.weight"), mm1 = read("mm.1.weight"), mm2 = read("mm.2.weight");

    auto ln = [&](const float* in, const std::vector<float>& w, const std::vector<float>& b, float* out) {
        double mean = 0.0;
        for (int i = 0; i < D; ++i) mean += in[i];
        mean /= D;
        double var = 0.0;
        for (int i = 0; i < D; ++i) { double d = in[i] - mean; var += d * d; }
        const double sc = 1.0 / std::sqrt(var / D + eps);
        for (int i = 0; i < D; ++i) out[i] = (float) ((in[i] - mean) * sc * w[(size_t) i] + b[(size_t) i]);
    };
    auto matmul = [&](const float* A, int M, int in_d, const std::vector<float>& W, int out_d, const std::vector<float>* bias, float* C, bool add_res) {
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < out_d; ++c) {
                double s = bias ? (*bias)[(size_t) c] : 0.0;
                for (int k = 0; k < in_d; ++k) s += (double) A[(size_t) r * in_d + k] * W[(size_t) c * in_d + k];
                C[(size_t) r * out_d + c] = add_res ? (C[(size_t) r * out_d + c] + (float) s) : (float) s;
            }
    };
    auto gelu_erf = [](float v) { return 0.5f * v * (1.0f + std::erff(v * 0.70710678118654752f)); };

    // 1. Patch embed
    std::vector<float> x((size_t) N * D, 0.0f);
    const size_t plane = (size_t) img.w * img.h;
    for (int t = 0; t < N; ++t) {
        const int py = t / pw, px = t % pw;
        std::vector<float> patch((size_t) K0);
        for (int c = 0; c < 3; ++c)
            for (int ky = 0; ky < P; ++ky)
                for (int kx = 0; kx < P; ++kx)
                    patch[(size_t) c * P * P + (size_t) ky * P + kx] = img.chw[c * plane + (size_t) (py * P + ky) * img.w + (size_t) (px * P + kx)];
        matmul(patch.data(), 1, K0, pw_w, D, nullptr, &x[(size_t) t * D], false);
    }

    // 2. Position embed bilinear resize
    const int pos_w = g.muse_swap_pos_wh ? ph : pw;
    const int pos_h = g.muse_swap_pos_wh ? pw : ph;
    const float sf0 = (float) pos_w / G, sf1 = (float) pos_h / G;
    for (int t = 0; t < N; ++t) {
        const int i0 = t % pos_w, i1 = t / pos_w;
        const float yy = ((float) i1 + 0.5f) / sf1 - 0.5f, xx = ((float) i0 + 0.5f) / sf0 - 0.5f;
        int y0 = std::max(0, std::min((int) std::floor(yy), G - 1));
        int y1 = std::max(0, std::min((int) std::floor(yy) + 1, G - 1));
        int x0 = std::max(0, std::min((int) std::floor(xx), G - 1));
        int x1 = std::max(0, std::min((int) std::floor(xx) + 1, G - 1));
        const float dy = std::max(0.0f, std::min(yy - (float) y0, 1.0f));
        const float dx = std::max(0.0f, std::min(xx - (float) x0, 1.0f));
        for (int e = 0; e < D; ++e) {
            const float v = pos[((size_t) y0 * G + x0) * D + e] * (1 - dx) * (1 - dy) +
                            pos[((size_t) y0 * G + x1) * D + e] * dx * (1 - dy) +
                            pos[((size_t) y1 * G + x0) * D + e] * (1 - dx) * dy +
                            pos[((size_t) y1 * G + x1) * D + e] * dx * dy;
            x[(size_t) t * D + e] += v;
        }
    }

    // 3. pre_ln
    for (int t = 0; t < N; ++t) ln(&x[(size_t) t * D], pre_w, pre_b, &x[(size_t) t * D]);

    // 4. Layers (in original raster order, applying explicit spatial window mask when sparse!)
    const int half = HD / 2, pairs = half / 2;
    const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) half);
    const float scale = 1.0f / std::sqrt((float) HD);
    auto apply_rope = [&](float* vec, int px, int py) {
        for (int part = 0; part < 2; ++part) {
            float th = (float) (part ? py : px);
            for (int p = 0; p < pairs; ++p) {
                const float c = std::cos(th), s = std::sin(th);
                float& a = vec[part * half + 2 * p];
                float& b = vec[part * half + 2 * p + 1];
                const float x0 = a, x1 = b;
                a = x0 * c - x1 * s;
                b = x0 * s + x1 * c;
                th *= theta_scale;
            }
        }
    };

    for (int il = 0; il < g.layers; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        auto ln1_w = read(p + "ln1.weight"), ln1_b = read(p + "ln1.bias");
        auto ln2_w = read(p + "ln2.weight"), ln2_b = read(p + "ln2.bias");
        auto qw = read(p + "attn_q.weight"), qb = read(p + "attn_q.bias");
        auto kw = read(p + "attn_k.weight"), kb = read(p + "attn_k.bias");
        auto vw = read(p + "attn_v.weight"), vb = read(p + "attn_v.bias");
        auto ow = read(p + "attn_out.weight"), ob = read(p + "attn_out.bias");
        auto uw = read(p + "ffn_up.weight"), ub = read(p + "ffn_up.bias");
        auto dw = read(p + "ffn_down.weight"), db = read(p + "ffn_down.bias");

        std::vector<float> h((size_t) N * D), q((size_t) N * D), k((size_t) N * D), v((size_t) N * D), ctx((size_t) N * D, 0.0f);
        for (int t = 0; t < N; ++t) ln(&x[(size_t) t * D], ln1_w, ln1_b, &h[(size_t) t * D]);
        matmul(h.data(), N, D, qw, D, &qb, q.data(), false);
        matmul(h.data(), N, D, kw, D, &kb, k.data(), false);
        matmul(h.data(), N, D, vw, D, &vb, v.data(), false);
        for (int t = 0; t < N; ++t) {
            const int px = (t % pw) + 1, py = (t / pw) + 1;
            for (int hh = 0; hh < H; ++hh) {
                apply_rope(&q[(size_t) t * D + hh * HD], px, py);
                apply_rope(&k[(size_t) t * D + hh * HD], px, py);
            }
        }
        const bool is_global = (il == g.layers - 1) || ((il + 1) % g.sparse_factor == 0);
        for (int hh = 0; hh < H; ++hh) {
            for (int qi = 0; qi < N; ++qi) {
                const int qwx = (qi % pw) / G, qwy = (qi / pw) / G;
                std::vector<double> sc((size_t) N, -1e30);
                double mx = -1e30;
                for (int ki = 0; ki < N; ++ki) {
                    if (!is_global && (((ki % pw) / G != qwx) || ((ki / pw) / G != qwy))) continue;
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += (double) q[(size_t) qi * D + hh * HD + d] * k[(size_t) ki * D + hh * HD + d];
                    sc[(size_t) ki] = dot * scale;
                    mx = std::max(mx, sc[(size_t) ki]);
                }
                double sum = 0.0;
                for (int ki = 0; ki < N; ++ki) {
                    if (sc[(size_t) ki] <= -1e29) sc[(size_t) ki] = 0.0;
                    else { sc[(size_t) ki] = std::exp(sc[(size_t) ki] - mx); sum += sc[(size_t) ki]; }
                }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int ki = 0; ki < N; ++ki) if (sc[(size_t) ki] != 0.0) acc += sc[(size_t) ki] * v[(size_t) ki * D + hh * HD + d];
                    ctx[(size_t) qi * D + hh * HD + d] = (float) (acc / sum);
                }
            }
        }
        matmul(ctx.data(), N, D, ow, D, &ob, x.data(), true);
        for (int t = 0; t < N; ++t) ln(&x[(size_t) t * D], ln2_w, ln2_b, &h[(size_t) t * D]);
        std::vector<float> up((size_t) N * F);
        matmul(h.data(), N, D, uw, F, &ub, up.data(), false);
        for (float& u : up) u = gelu_erf(u);
        matmul(up.data(), N, F, dw, D, &db, x.data(), true);
    }

    // 5. post_ln
    for (int t = 0; t < N; ++t) ln(&x[(size_t) t * D], post_w, post_b, &x[(size_t) t * D]);

    // 6. Channel-outer, spatial-inner pixel shuffle
    const int ox = pw / K, oy = ph / K, M = ox * oy, K2 = K * K, Kin = D * K2;
    std::vector<float> merged((size_t) M * Kin);
    for (int m = 0; m < M; ++m) {
        const int oy_i = m / ox, ox_i = m % ox;
        for (int c = 0; c < D; ++c)
            for (int ry = 0; ry < K; ++ry)
                for (int rx = 0; rx < K; ++rx)
                    merged[(size_t) m * Kin + (size_t) c * K2 + (size_t) ry * K + rx] =
                        x[((size_t) (oy_i * K + ry) * pw + (size_t) (ox_i * K + rx)) * D + c];
    }

    // 7. 3-layer bias-less erf-GELU MLP
    std::vector<float> m0((size_t) M * g.merger_hidden), m1((size_t) M * g.mm1_hidden), out((size_t) M * g.out_dim);
    matmul(merged.data(), M, Kin, mm0, g.merger_hidden, nullptr, m0.data(), false);
    for (float& v : m0) v = gelu_erf(v);
    matmul(m0.data(), M, g.merger_hidden, mm1, g.mm1_hidden, nullptr, m1.data(), false);
    for (float& v : m1) v = gelu_erf(v);
    matmul(m1.data(), M, g.mm1_hidden, mm2, g.out_dim, nullptr, out.data(), false);
    return out;
}

void run_case(const char* label, const char* proj_type, bool two_taps, uint32_t mat_type, const MuseDims& dm,
              int img_w, int img_h, uint32_t seed) {
    const std::string path = temp_dir_str() +
                             "/strata_muse_parity_" + std::to_string((long) seed) +
#ifndef _WIN32
                             "_" + std::to_string((long) getpid()) +
#endif
                             ".gguf";
    write_synthetic_muse_gguf(path, proj_type, two_taps, mat_type, dm, seed);

    Gguf gg;
    VitGeometry geo;
    std::string err, why;
    CHECK(gg.open(path, err));
    CHECK(vit_geometry_from_gguf(gg, geo, err));
    CHECK(vit_geometry_supported(geo, why));
    if (g_fail) { std::remove(path.c_str()); return; }

    PreparedImage img;
    img.w = img_w;
    img.h = img_h;
    img.chw.resize((size_t) 3 * img.w * img.h);
    Rng rng{seed + 999u};
    for (size_t i = 0; i < img.chw.size(); ++i) img.chw[i] = rng.next() * 0.8f;

    const std::vector<float> ref_rows = ref_muse_glimmer(gg, geo, img);

    VitCpu cpu;
    CHECK(cpu.load(gg, geo, err));
    std::vector<float> cpu_rows;
    int cnx = 0, cny = 0;
    CHECK(cpu.encode(img, 2, cpu_rows, cnx, cny, err));
    CHECK(cnx == img_w / geo.align() && cny == img_h / geo.align());
    CHECK(cpu_rows.size() == ref_rows.size());
    if (cpu_rows.size() == ref_rows.size() && !cpu_rows.empty()) {
        const double cos = cosine(ref_rows.data(), cpu_rows.data(), cpu_rows.size());
        double max_d = 0.0;
        for (size_t i = 0; i < cpu_rows.size(); ++i) max_d = std::max(max_d, (double) std::fabs(ref_rows[i] - cpu_rows[i]));
        std::printf("[%s] VitCpu vs ref (%dx%d -> %dx%d tokens): cos=%.8f max_abs=%.6g\n", label, img_w, img_h, cnx, cny, cos, max_d);
        CHECK(cos > 0.99999 && max_d < 1e-3);
    }

#ifdef STRATA_VIT_GPU
    std::string gpu_why;
    if (want_gpu_tests(gpu_why)) {
        auto run_gpu = [&](const char* suffix) {
            VitGpu gpu;
            CHECK(gpu.load(gg, geo, 0, (img_w / geo.patch) * (img_h / geo.patch), err));
#ifdef STRATA_VIT_METAL
            if (!env_is_falsy("STRATA_METAL_AUTOTUNE")) {
                std::string werr;
                CHECK(gpu.fast_warmup_psos(geo, werr));
            }
#endif
            std::vector<float> gpu_rows;
            int gnx = 0, gny = 0;
            CHECK(gpu.encode(img, gpu_rows, gnx, gny, err));
            CHECK(gnx == cnx && gny == cny && gpu_rows.size() == cpu_rows.size());
            if (gpu_rows.size() == cpu_rows.size() && !gpu_rows.empty()) {
                const double cos = cosine(cpu_rows.data(), gpu_rows.data(), cpu_rows.size());
                double max_d = 0.0;
                for (size_t i = 0; i < cpu_rows.size(); ++i) max_d = std::max(max_d, (double) std::fabs(cpu_rows[i] - gpu_rows[i]));
                std::printf("[%s%s] VitGpu vs VitCpu (%dx%d -> %dx%d tokens): cos=%.8f max_abs=%.6g\n",
                            label, suffix, img_w, img_h, gnx, gny, cos, max_d);
                CHECK(cos > 0.9999 && max_d < 2e-2);
            }
        };
        run_gpu("");
        if (mat_type == GT_BF16) {
            ScopedEnv env_bf16("STRATA_VIT_BF16_AS_F16", "0");
            run_gpu(" BF16_STORED");
        }
    } else {
        std::printf("[%s] VitGpu skipped (%s)\n", label, gpu_why.c_str());
    }
#endif

    std::remove(path.c_str());
}

void test_high_res_g32_geometry() {
    struct Case {
        int pw, ph;
        bool expect_identity;
        std::vector<int32_t> expect_slens;
    };
    const Case cases[] = {
        {32, 32, true, {1024}},
        {64, 64, false, {1024, 1024, 1024, 1024}},
        {80, 80, false, {1024, 1024, 512, 1024, 1024, 512, 512, 512, 256}},
        {80, 40, false, {1024, 1024, 512, 256, 256, 128}},
    };
    for (const Case& c : cases) {
        const MuseWindowPlan plan = muse_glimmer_window_plan(c.pw, c.ph, 32);
        const int N = c.pw * c.ph;
        CHECK(plan.identity == c.expect_identity);
        CHECK(plan.sp_slens == c.expect_slens);
        int sum = 0;
        for (int32_t s : plan.sp_slens) sum += s;
        CHECK(sum == N);
        CHECK((int) plan.sp_perm.size() == N && (int) plan.inv_perm.size() == N);
        CHECK((int) plan.pos_w.size() == N && (int) plan.pos_h.size() == N);
        for (int i = 0; i < N; ++i) {
            const int32_t orig = plan.sp_perm[(size_t) i];
            CHECK(orig >= 0 && orig < N);
            CHECK(plan.inv_perm[(size_t) orig] == i);
            CHECK(plan.sp_perm[(size_t) plan.inv_perm[(size_t) i]] == i);
            CHECK(plan.pos_w[(size_t) i] == (orig % c.pw) + 1);
            CHECK(plan.pos_h[(size_t) i] == (orig / c.pw) + 1);
        }
    }
    CHECK(!muse_glimmer_is_global_layer(0, 4, 4));
    CHECK(!muse_glimmer_is_global_layer(1, 4, 4));
    CHECK(!muse_glimmer_is_global_layer(2, 4, 4));
    CHECK(muse_glimmer_is_global_layer(3, 4, 4));
    std::printf("[G=32 geometry] 32x32, 64x64, 80x80 (9-win), 80x40 (6-win) ok\n");
}

void run_high_res_g32_suite(const char* label, uint32_t mat_type, uint32_t seed) {
    MuseDims hi32{};
    hi32.L = 4; hi32.D = 192; hi32.H = 2; hi32.F = 384;
    hi32.P = 14; hi32.G = 32; hi32.K = 2;
    hi32.H0 = 384; hi32.H1 = 384; hi32.OUT = 192;

    const std::string path = temp_dir_str() +
                             "/strata_muse_hi32_" + std::to_string((long) seed) +
#ifndef _WIN32
                             "_" + std::to_string((long) getpid()) +
#endif
                             ".gguf";
    write_synthetic_muse_gguf(path, "muse-glimmer-1.5", true, mat_type, hi32, seed);

    Gguf gg;
    VitGeometry geo;
    std::string err, why;
    CHECK(gg.open(path, err));
    CHECK(vit_geometry_from_gguf(gg, geo, err));
    CHECK(vit_geometry_supported(geo, why));
    if (g_fail) { std::remove(path.c_str()); return; }

    VitCpu cpu;
    CHECK(cpu.load(gg, geo, err));

    auto make_img = [&](int w, int h, uint32_t s) {
        PreparedImage img;
        img.w = w; img.h = h;
        img.chw.resize((size_t) 3 * w * h);
        Rng rng{s};
        for (size_t i = 0; i < img.chw.size(); ++i) img.chw[i] = rng.next() * 0.8f;
        return img;
    };

    struct ShapeCase { int w, h; bool check_ref; };
    const ShapeCase shapes[] = {
        {448, 448, true},
        {560, 448, true},
        {896, 896, false},
        {1120, 560, false},
        {1120, 1120, false},
    };

    std::string gpu_why;
    const bool has_gpu = want_gpu_tests(gpu_why);
    (void) has_gpu;
#ifdef STRATA_VIT_GPU
    std::unique_ptr<VitGpu> gpu;
    if (has_gpu) {
        gpu.reset(new VitGpu());
        CHECK(gpu->load(gg, geo, 0, 1024, err));
#ifdef STRATA_VIT_METAL
        if (!env_is_falsy("STRATA_METAL_AUTOTUNE")) {
            std::string werr;
            CHECK(gpu->fast_warmup_psos(geo, werr));
        }
#endif
    }
#endif

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const ShapeCase& sc = shapes[si];
        const PreparedImage img = make_img(sc.w, sc.h, seed + 100u + (uint32_t) si);
        std::vector<float> cpu_rows;
        int cnx = 0, cny = 0;
        CHECK(cpu.encode(img, 4, cpu_rows, cnx, cny, err));
        CHECK(cnx == sc.w / geo.align() && cny == sc.h / geo.align());

        if (sc.check_ref) {
            const std::vector<float> ref_rows = ref_muse_glimmer(gg, geo, img);
            CHECK(cpu_rows.size() == ref_rows.size());
            if (cpu_rows.size() == ref_rows.size() && !cpu_rows.empty()) {
                const double cos = cosine(ref_rows.data(), cpu_rows.data(), cpu_rows.size());
                double max_d = 0.0;
                for (size_t i = 0; i < cpu_rows.size(); ++i) max_d = std::max(max_d, (double) std::fabs(ref_rows[i] - cpu_rows[i]));
                std::printf("[%s %dx%d] VitCpu vs ref (%dx%d tok): cos=%.8f max_abs=%.6g\n",
                            label, sc.w, sc.h, cnx, cny, cos, max_d);
                CHECK(cos > 0.9999 && max_d < 5e-3);
            }
        }
#ifdef STRATA_VIT_GPU
        if (has_gpu && gpu) {
            std::vector<float> gpu_rows;
            int gnx = 0, gny = 0;
            CHECK(gpu->encode(img, gpu_rows, gnx, gny, err));
            CHECK(gnx == cnx && gny == cny && gpu_rows.size() == cpu_rows.size());
            if (gpu_rows.size() == cpu_rows.size() && !gpu_rows.empty()) {
                const double cos = cosine(cpu_rows.data(), gpu_rows.data(), cpu_rows.size());
                double max_d = 0.0;
                for (size_t i = 0; i < cpu_rows.size(); ++i) max_d = std::max(max_d, (double) std::fabs(cpu_rows[i] - gpu_rows[i]));
                std::printf("[%s %dx%d] VitGpu vs VitCpu (%dx%d tok): cos=%.8f max_abs=%.6g\n",
                            label, sc.w, sc.h, gnx, gny, cos, max_d);
                CHECK(cos > 0.9999 && max_d < 0.05);
            }
        }
#endif
    }

#ifdef STRATA_VIT_GPU
    if (has_gpu && mat_type == GT_BF16) {
        ScopedEnv env_bf16("STRATA_VIT_BF16_AS_F16", "0");
        VitGpu gpu_bf;
        CHECK(gpu_bf.load(gg, geo, 0, 1280, err));
        const PreparedImage img = make_img(560, 448, seed + 201u);
        std::vector<float> cpu_rows, gpu_rows;
        int cnx = 0, cny = 0, gnx = 0, gny = 0;
        CHECK(cpu.encode(img, 4, cpu_rows, cnx, cny, err));
        CHECK(gpu_bf.encode(img, gpu_rows, gnx, gny, err));
        CHECK(gnx == cnx && gny == cny && gpu_rows.size() == cpu_rows.size());
        if (gpu_rows.size() == cpu_rows.size() && !gpu_rows.empty()) {
            const double cos = cosine(cpu_rows.data(), gpu_rows.data(), cpu_rows.size());
            double max_d = 0.0;
            for (size_t i = 0; i < cpu_rows.size(); ++i) max_d = std::max(max_d, (double) std::fabs(cpu_rows[i] - gpu_rows[i]));
            std::printf("[%s BF16_STORED 560x448] VitGpu vs VitCpu: cos=%.8f max_abs=%.6g\n", label, cos, max_d);
            CHECK(cos > 0.9999 && max_d < 0.05);
        }
    }
    if (has_gpu && mat_type == GT_Q8_0) {
        gpu.reset();
        const PreparedImage img = make_img(560, 448, seed + 301u);
        std::vector<float> rows_compact, rows_expanded;
        int nx_c = 0, ny_c = 0, nx_e = 0, ny_e = 0;
        size_t bytes_c = 0, bytes_e = 0;
        {
            ScopedEnv env_q8("STRATA_VIT_Q8_EXPAND", nullptr);
            VitGpu gpu_c;
            CHECK(gpu_c.load(gg, geo, 0, 1280, err));
            CHECK(gpu_c.encode(img, rows_compact, nx_c, ny_c, err));
            bytes_c = gpu_c.device_bytes();
        }
        {
            ScopedEnv env_q8("STRATA_VIT_Q8_EXPAND", "1");
            VitGpu gpu_e;
            CHECK(gpu_e.load(gg, geo, 0, 1280, err));
            CHECK(gpu_e.encode(img, rows_expanded, nx_e, ny_e, err));
            bytes_e = gpu_e.device_bytes();
        }
        CHECK(nx_c == nx_e && ny_c == ny_e && rows_compact.size() == rows_expanded.size());
        if (rows_compact.size() == rows_expanded.size() && !rows_compact.empty()) {
            const double cos = cosine(rows_compact.data(), rows_expanded.data(), rows_compact.size());
            double max_d = 0.0;
            for (size_t i = 0; i < rows_compact.size(); ++i)
                max_d = std::max(max_d, (double) std::fabs(rows_compact[i] - rows_expanded[i]));
            std::printf("[%s compact-vs-expanded Q8_0] cos=%.8f max_abs=%.6g device_bytes: compact=%zu (%.2f MiB) vs expanded=%zu (%.2f MiB), saved=%zu (%.2f MiB)\n",
                        label, cos, max_d, bytes_c, (double) bytes_c / 1048576.0, bytes_e, (double) bytes_e / 1048576.0,
                        bytes_e > bytes_c ? (bytes_e - bytes_c) : 0,
                        bytes_e > bytes_c ? (double) (bytes_e - bytes_c) / 1048576.0 : 0.0);
            CHECK(cos > 0.99995);
            CHECK(bytes_c < bytes_e);
        }
    }
#endif

    std::remove(path.c_str());
}

}  // namespace

int main() {
    const MuseDims base{};   // width=64, heads=4 (HD=16), ffn=128, pos_grid=4, patch=4, merge=2, mm=256->96->96->80
    MuseDims hd96{};         // width=192, heads=2 (HD=96, real Muse Glimmer 1.5 head_dim), out_dim=832 > merger_in=768 (like 6656 > 6144)
    hd96.D = 192; hd96.H = 2; hd96.F = 256; hd96.H0 = 128; hd96.H1 = 128; hd96.OUT = 832;

    // 1. 1 window (16x16 px = 4x4 patches, identity permutation, exact pos_grid match)
    run_case("muse-1.5 1-win F16", "muse-glimmer-1.5", true, GT_F16, base, 16, 16, 1001u);
    // 2. 4 full windows (32x32 px = 8x8 patches -> 4 windows of 16)
    run_case("muse-1.5 4-win F16", "muse-glimmer-1.5", true, GT_F16, base, 32, 32, 1002u);
    // 3. Multi-window rectangular with partial edge windows (40x32 px = 10x8 patches -> 6 windows: 16,16,8,16,16,8)
    run_case("muse-1.5 6-win rect F16", "muse-glimmer-1.5", true, GT_F16, base, 40, 32, 1003u);
    // 4. Q8_0 quantized weights (mirrors real Unsloth mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf) on multi-window rect
    run_case("muse-1.5 6-win rect Q8_0", "muse-glimmer-1.5", true, GT_Q8_0, base, 40, 32, 1004u);
    // 5. Legacy muse-glimmer (swap_pos_wh=true, patch_taps=1) on rectangular multi-window
    run_case("muse-1.0 swap_wh 1-tap", "muse-glimmer", false, GT_F16, base, 40, 32, 1005u);
    // 6. Real head_dim=96 + out_dim > merger_in (exercises HD>80 FA kernels & M*out_dim > N*D buffer sizing)
    run_case("muse-1.5 HD=96 out>in", "muse-glimmer-1.5", true, GT_Q8_0, hd96, 40, 32, 1006u);
    // 7. BF16 weights (exercises BF16_TO_F16 and BF16_STORED multi-tensor q/k/v upload)
    run_case("muse-1.5 6-win rect BF16", "muse-glimmer-1.5", true, GT_BF16, base, 40, 32, 1007u);

    // 8. High-res G=32, P=14, HD=96 geometry + multi-resolution (>448x448) parity across F16, BF16, and Q8_0
    test_high_res_g32_geometry();
    run_high_res_g32_suite("hi32-F16", GT_F16, 2001u);
    run_high_res_g32_suite("hi32-BF16", GT_BF16, 2002u);
    run_high_res_g32_suite("hi32-Q8_0", GT_Q8_0, 2003u);

    std::printf(g_fail ? "strata-vision-own-muse-test: %d FAILED\n" : "strata-vision-own-muse-test: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
