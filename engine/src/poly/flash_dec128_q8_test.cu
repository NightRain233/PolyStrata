// src/poly/flash_dec128_q8_test.cu - L1 GPU unit test and optional benchmark for opt-in CUDA SM80+
// 2-stage cp.async head_dim=128 Q8_0 Flash-Decode v2 (STRATA_POLY_CUDA_FLASH_DEC128_Q8=1).
//
// Usage:
//   poly_flash_dec128_q8_test           # default-OFF, negative guards, full parity, CUDA Graph replay (exit 77 if < SM80)
//   poly_flash_dec128_q8_test --bench   # also benchmarks OFF (3-launch) vs ON (Flash-Decode v2) at 4K/16K/64K
#include "attn_flash_dec128_q8.hpp"
#include "strata/poly/kernels.hpp"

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

constexpr int kDim = 128;
constexpr float kMaxAbsTol = 2e-3f;
constexpr double kMinCosTol = 0.99995;

int g_checks = 0;
int g_failed = 0;

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline float finite_fp16_to_f32(uint16_t h) {
    if ((h & 0x7c00u) == 0x7c00u) return 0.0f;
    return __half2float(__ushort_as_half(h));
}

void cpu_ref_q8(const std::vector<float>& q,
                const std::vector<int8_t>& kc, const std::vector<uint16_t>& ks, size_t krs, size_t kss,
                const std::vector<int8_t>& vc, const std::vector<uint16_t>& vs, size_t vrs, size_t vss,
                const std::vector<float>* sinks,
                int rows, int n_head, int kv_heads, int64_t pos, float scale, int window, int ring,
                std::vector<float>& out) {
    const int per = n_head / kv_heads;
    const size_t ekrs = krs ? krs : static_cast<size_t>(kv_heads) * kDim;
    const size_t ekss = kss ? kss : (ekrs >> 5);
    const size_t evrs = vrs ? vrs : static_cast<size_t>(kv_heads) * kDim;
    const size_t evss = vss ? vss : (evrs >> 5);
    out.assign(static_cast<size_t>(rows) * n_head * kDim, 0.0f);
    for (int t = 0; t < rows; ++t) {
        const int64_t own = pos + t;
        const int64_t lo = (window > 0 && own >= window) ? (own - window + 1) : 0;
        const size_t n_keys = static_cast<size_t>(own - lo + 1);
        std::vector<float> scores(n_keys);
        for (int h = 0; h < n_head; ++h) {
            const int g = h / per;
            const float* qh = q.data() + (static_cast<size_t>(t) * n_head + h) * kDim;
            float mx = -INFINITY;
            for (int64_t key = lo; key <= own; ++key) {
                const size_t r = static_cast<size_t>(ring > 0 ? key % ring : key);
                const int8_t* kr = kc.data() + r * ekrs + static_cast<size_t>(g) * kDim;
                const uint16_t* ksr = ks.data() + r * ekss + static_cast<size_t>(g) * 4u;
                float dot = 0.0f;
                for (int blk = 0; blk < 4; ++blk) {
                    const float sc = finite_fp16_to_f32(ksr[blk]);
                    float bsum = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        const int d = blk * 32 + j;
                        bsum += qh[d] * (static_cast<float>(kr[d]) * sc);
                    }
                    dot += bsum;
                }
                const float v = dot * scale;
                scores[static_cast<size_t>(key - lo)] = v;
                mx = std::max(mx, v);
            }
            if (sinks) mx = std::max(mx, (*sinks)[static_cast<size_t>(h)]);
            double l = 0.0;
            for (float& v : scores) {
                v = std::exp(v - mx);
                l += static_cast<double>(v);
            }
            if (sinks) l += std::exp(static_cast<double>((*sinks)[static_cast<size_t>(h)] - mx));
            float* yh = out.data() + (static_cast<size_t>(t) * n_head + h) * kDim;
            for (int d = 0; d < kDim; ++d) {
                double acc = 0.0;
                const int blk = d >> 5;
                for (int64_t key = lo; key <= own; ++key) {
                    const size_t r = static_cast<size_t>(ring > 0 ? key % ring : key);
                    const float sc = finite_fp16_to_f32(vs[r * evss + static_cast<size_t>(g) * 4u + blk]);
                    const float vv = static_cast<float>(vc[r * evrs + static_cast<size_t>(g) * kDim + d]) * sc;
                    acc += static_cast<double>(scores[static_cast<size_t>(key - lo)]) * static_cast<double>(vv);
                }
                yh[d] = (l > 0.0) ? static_cast<float>(acc / l) : 0.0f;
            }
        }
    }
}

void check_parity(const char* tag, const std::vector<float>& ref, const std::vector<float>& got,
                  float max_tol = kMaxAbsTol, double min_cos = kMinCosTol) {
    ++g_checks;
    if (ref.size() != got.size()) {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s: size mismatch %zu vs %zu\n", tag, ref.size(), got.size());
        return;
    }
    double max_abs = 0.0;
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++g_failed;
            std::fprintf(stderr, "[FAIL] %s: non-finite value at %zu\n", tag, i);
            return;
        }
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i])));
        dot += static_cast<double>(ref[i]) * static_cast<double>(got[i]);
        nr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        ng += static_cast<double>(got[i]) * static_cast<double>(got[i]);
    }
    const double cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    if (max_abs > max_tol || cos_sim < min_cos) {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s: max_abs=%.6g (tol %.3g) cos=%.8f (min %.5f)\n",
                     tag, max_abs, max_tol, cos_sim, min_cos);
        return;
    }
    std::printf("[PASS] %-44s max_abs=%.3e cos=%.8f\n", tag, max_abs, cos_sim);
}

// 1. Default-OFF behavior: when env is unset, override(-1) must report enabled()==false and
//    attend() must match override(0) bit-for-bit.
void test_default_off(cudaStream_t st) {
    std::printf("\n--- 1. Default-OFF & Override Gating ---\n");
    constexpr const char* kEnvName = "STRATA_POLY_CUDA_FLASH_DEC128_Q8";
    const char* raw_env = std::getenv(kEnvName);

    attn_flash_dec128_q8::set_override_for_test(1);
    expect(attn_flash_dec128_q8::enabled(), "override(1) enables");
    attn_flash_dec128_q8::set_override_for_test(0);
    expect(!attn_flash_dec128_q8::enabled(), "override(0) disables");
    attn_flash_dec128_q8::set_override_for_test(-1);

    if (raw_env == nullptr) {
        expect(!attn_flash_dec128_q8::enabled(), "default-OFF when env unset");

        constexpr int kv = 4, G = 8, nh = kv * G, rows = 4, pos = 513;
        const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
        const size_t kv_rows = static_cast<size_t>(pos + rows + 4);
        const size_t rs = static_cast<size_t>(kv) * kDim;
        const size_t ss = rs >> 5;
        std::mt19937 rng(101);
        std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
        std::uniform_int_distribution<int> ui(-127, 127);
        std::uniform_real_distribution<float> us(0.005f, 0.04f);

        std::vector<float> h_q(static_cast<size_t>(rows) * nh * kDim);
        for (float& x : h_q) x = uq(rng);
        std::vector<int8_t> h_kc(kv_rows * rs), h_vc(kv_rows * rs);
        std::vector<uint16_t> h_ks(kv_rows * ss), h_vs(kv_rows * ss);
        for (auto& x : h_kc) x = static_cast<int8_t>(ui(rng));
        for (auto& x : h_vc) x = static_cast<int8_t>(ui(rng));
        for (auto& x : h_ks) x = __half_as_ushort(__float2half(us(rng)));
        for (auto& x : h_vs) x = __half_as_ushort(__float2half(us(rng)));

        float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        const size_t score_floats = std::max(static_cast<size_t>(rows) * nh * 256u * 130u,
                                             static_cast<size_t>(rows * 2) * nh * (pos + rows));
        ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "def_off d_q");
        ck(cudaMalloc(&d_score, score_floats * sizeof(float)), "def_off d_score");
        ck(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "def_off d_out");
        ck(cudaMalloc(&d_kc, h_kc.size()), "def_off d_kc");
        ck(cudaMalloc(&d_vc, h_vc.size()), "def_off d_vc");
        ck(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)), "def_off d_ks");
        ck(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)), "def_off d_vs");
        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
        ck(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice), "h2d kc");
        ck(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice), "h2d vc");
        ck(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d ks");
        ck(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d vs");

        const Kvq8 kq{d_kc, d_ks, 0, 0};
        const Kvq8 vq{d_vc, d_vs, 0, 0};
        std::vector<float> out_default(h_q.size()), out_off(h_q.size());

        attn_flash_dec128_q8::set_override_for_test(-1);
        attend(d_q, nullptr, nullptr, pos, rows, d_score, rows, d_out, kDim, nh, kv, scale, st,
               0, 0, false, nullptr, 0, score_floats, kq, vq);
        ck(cudaStreamSynchronize(st), "sync default");
        ck(cudaMemcpy(out_default.data(), d_out, out_default.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h default");

        attn_flash_dec128_q8::set_override_for_test(0);
        attend(d_q, nullptr, nullptr, pos, rows, d_score, rows, d_out, kDim, nh, kv, scale, st,
               0, 0, false, nullptr, 0, score_floats, kq, vq);
        ck(cudaStreamSynchronize(st), "sync off");
        ck(cudaMemcpy(out_off.data(), d_out, out_off.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h off");

        expect(std::memcmp(out_default.data(), out_off.data(), out_default.size() * sizeof(float)) == 0,
               "default-OFF attend() is bit-exact identical to override(0)");

        cudaFree(d_q); cudaFree(d_score); cudaFree(d_out);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
    } else {
        std::printf("[INFO] %s=%s set in env; skipping unset-env assertion\n", kEnvName, raw_env);
    }
    attn_flash_dec128_q8::set_override_for_test(-1);
}

// 2. Negative guards: every unsupported/misaligned/undersized input returns false without
//    launching or mutating `out` or `score` (verified via bit-exact sentinel checks).
void test_negative_guards(cudaStream_t st) {
    std::printf("\n--- 2. Negative Guards & Sentinel Protection ---\n");
    constexpr int kv = 4, G = 8, nh = kv * G, rows = 4, pos = 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    const size_t per_split_floats = static_cast<size_t>(rows) * nh * 130u;
    const size_t score_n = per_split_floats * 4u + 16u;
    const size_t out_n = static_cast<size_t>(rows) * nh * kDim + 16u;
    const size_t q_n = out_n;
    const size_t rs = static_cast<size_t>(kv) * kDim;
    const size_t ss = rs >> 5;
    const size_t kv_rows = static_cast<size_t>(pos + rows + 4);

    float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr, *d_ml = nullptr;
    int8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    long long* d_at = nullptr;

    ck(cudaMalloc(&d_q, q_n * sizeof(float)), "guard d_q");
    ck(cudaMalloc(&d_score, score_n * sizeof(float)), "guard d_score");
    ck(cudaMalloc(&d_out, out_n * sizeof(float)), "guard d_out");
    ck(cudaMalloc(&d_ml, static_cast<size_t>(rows) * nh * 2u * sizeof(float)), "guard d_ml");
    ck(cudaMalloc(&d_kc, kv_rows * rs + 64u), "guard d_kc");
    ck(cudaMalloc(&d_vc, kv_rows * rs + 64u), "guard d_vc");
    ck(cudaMalloc(&d_ks, (kv_rows * ss + 16u) * sizeof(uint16_t)), "guard d_ks");
    ck(cudaMalloc(&d_vs, (kv_rows * ss + 16u) * sizeof(uint16_t)), "guard d_vs");
    ck(cudaMalloc(&d_at, sizeof(long long)), "guard d_at");
    ck(cudaMemset(d_q, 0, q_n * sizeof(float)), "guard zero q");
    ck(cudaMemset(d_kc, 0, kv_rows * rs + 64u), "guard zero kc");
    ck(cudaMemset(d_vc, 0, kv_rows * rs + 64u), "guard zero vc");
    ck(cudaMemset(d_ks, 0, (kv_rows * ss + 16u) * sizeof(uint16_t)), "guard zero ks");
    ck(cudaMemset(d_vs, 0, (kv_rows * ss + 16u) * sizeof(uint16_t)), "guard zero vs");
    const long long at_val = pos;
    ck(cudaMemcpy(d_at, &at_val, sizeof(long long), cudaMemcpyHostToDevice), "guard h2d at");

    std::vector<float> sentinel_out(out_n), sentinel_score(score_n);
    for (size_t i = 0; i < out_n; ++i) sentinel_out[i] = -1337.25f + static_cast<float>(i % 97) * 0.5f;
    for (size_t i = 0; i < score_n; ++i) sentinel_score[i] = 4242.75f - static_cast<float>(i % 89) * 0.25f;
    ck(cudaMemcpy(d_out, sentinel_out.data(), out_n * sizeof(float), cudaMemcpyHostToDevice), "guard h2d out");
    ck(cudaMemcpy(d_score, sentinel_score.data(), score_n * sizeof(float), cudaMemcpyHostToDevice), "guard h2d score");

    std::vector<float> got_out(out_n), got_score(score_n);
    const size_t valid_sf = per_split_floats * 4u;

    struct Args {
        const float* q; float* score; size_t sf; float* out;
        int rows; int dim; int nh; int kv; int64_t pos; float scale;
        int win; int ring; bool whole; const long long* at; int room;
        const float* sinks; const float* ml_out;
        const int8_t* kc; const uint16_t* ks; size_t krs; size_t kss;
        const int8_t* vc; const uint16_t* vs; size_t vrs; size_t vss;
    };
    const Args base{d_q, d_score, valid_sf, d_out, rows, kDim, nh, kv, pos, scale,
                    0, 0, false, nullptr, 0, nullptr, nullptr,
                    d_kc, d_ks, 0, 0, d_vc, d_vs, 0, 0};

    auto check_reject = [&](const char* tag, const Args& a) {
        const bool launched = attn_flash_dec128_q8::try_launch(
            a.q, a.score, a.sf, a.out, a.rows, a.dim, a.nh, a.kv, a.pos, a.scale,
            a.win, a.ring, a.whole, a.at, a.room, a.sinks, a.ml_out,
            a.kc, a.ks, a.krs, a.kss, a.vc, a.vs, a.vrs, a.vss, st);
        const cudaError_t err = cudaPeekAtLastError();
        expect(!launched, tag);
        expect(err == cudaSuccess, tag);
    };

    // Disabled guard
    attn_flash_dec128_q8::set_override_for_test(0);
    check_reject("guard: disabled via override(0)", base);

    // Force ON for all remaining negative guards
    attn_flash_dec128_q8::set_override_for_test(1);
    { Args a = base; a.q = d_q + 1; check_reject("guard: unaligned q (+4B)", a); }
    { Args a = base; a.out = d_out + 1; check_reject("guard: unaligned out (+4B)", a); }
    { Args a = base; a.score = d_score + 1; check_reject("guard: unaligned score (+4B)", a); }
    { Args a = base; a.kc = d_kc + 8; check_reject("guard: unaligned kcodes (+8B)", a); }
    { Args a = base; a.vc = d_vc + 8; check_reject("guard: unaligned vcodes (+8B)", a); }
    { Args a = base; a.ks = d_ks + 2; check_reject("guard: unaligned kscales (+4B)", a); }
    { Args a = base; a.vs = d_vs + 2; check_reject("guard: unaligned vscales (+4B)", a); }
    { Args a = base; a.krs = rs + 8; check_reject("guard: unaligned krs (mod 16 != 0)", a); }
    { Args a = base; a.vrs = rs + 8; check_reject("guard: unaligned vrs (mod 16 != 0)", a); }
    { Args a = base; a.krs = rs + 16; a.kss = 0; check_reject("guard: krs mod 32 != 0 with kss==0", a); }
    { Args a = base; a.vrs = rs + 16; a.vss = 0; check_reject("guard: vrs mod 32 != 0 with vss==0", a); }
    { Args a = base; a.krs = rs; a.kss = ss + 2; check_reject("guard: unaligned kss (mod 4 != 0)", a); }
    { Args a = base; a.vrs = rs; a.vss = ss + 2; check_reject("guard: unaligned vss (mod 4 != 0)", a); }
    { Args a = base; a.krs = rs / 2; check_reject("guard: undersized krs", a); }
    { Args a = base; a.vrs = rs / 2; check_reject("guard: undersized vrs", a); }
    { Args a = base; a.krs = rs; a.kss = ss / 2; check_reject("guard: undersized kss", a); }
    { Args a = base; a.vrs = rs; a.vss = ss / 2; check_reject("guard: undersized vss", a); }
    { Args a = base; a.q = nullptr; check_reject("guard: null q", a); }
    { Args a = base; a.out = nullptr; check_reject("guard: null out", a); }
    { Args a = base; a.score = nullptr; check_reject("guard: null score", a); }
    { Args a = base; a.kc = nullptr; check_reject("guard: null kcodes", a); }
    { Args a = base; a.ks = nullptr; check_reject("guard: null kscales", a); }
    { Args a = base; a.vc = nullptr; check_reject("guard: null vcodes", a); }
    { Args a = base; a.vs = nullptr; check_reject("guard: null vscales", a); }
    { Args a = base; a.sf = 0; check_reject("guard: score_floats == 0", a); }
    { Args a = base; a.sf = per_split_floats - 1; check_reject("guard: score_floats < per_split_floats", a); }
    { Args a = base; a.dim = 64; check_reject("guard: dim == 64", a); }
    { Args a = base; a.dim = 256; check_reject("guard: dim == 256", a); }
    { Args a = base; a.nh = 12; a.kv = 2; check_reject("guard: unsupported G == 6", a); }
    { Args a = base; a.nh = 32; a.kv = 1; check_reject("guard: unsupported G == 32", a); }
    { Args a = base; a.nh = 8; a.kv = 4; check_reject("guard: unsupported G == 2", a); }
    { Args a = base; a.nh = 10; a.kv = 4; check_reject("guard: n_head % kv_heads != 0", a); }
    { Args a = base; a.rows = 0; check_reject("guard: rows == 0", a); }
    { Args a = base; a.rows = -1; check_reject("guard: rows < 0", a); }
    { Args a = base; a.rows = 65536; check_reject("guard: rows > 65535", a); }
    { Args a = base; a.whole = true; check_reject("guard: whole == true", a); }
    { Args a = base; a.ml_out = d_ml; check_reject("guard: ml_out != nullptr", a); }
    { Args a = base; a.win = -1; check_reject("guard: window < 0", a); }
    { Args a = base; a.ring = -1; check_reject("guard: ring < 0", a); }
    { Args a = base; a.at = d_at; a.room = 0; check_reject("guard: at != nullptr && room == 0", a); }
    { Args a = base; a.at = nullptr; a.pos = -1; check_reject("guard: at == nullptr && pos < 0", a); }

    ck(cudaStreamSynchronize(st), "guard sync");
    ck(cudaMemcpy(got_out.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost), "guard d2h out");
    ck(cudaMemcpy(got_score.data(), d_score, score_n * sizeof(float), cudaMemcpyDeviceToHost), "guard d2h score");
    expect(std::memcmp(got_out.data(), sentinel_out.data(), out_n * sizeof(float)) == 0,
           "guard: out buffer sentinel untouched across all rejected calls");
    expect(std::memcmp(got_score.data(), sentinel_score.data(), score_n * sizeof(float)) == 0,
           "guard: score buffer sentinel untouched across all rejected calls");

    attn_flash_dec128_q8::set_override_for_test(-1);
    cudaFree(d_q); cudaFree(d_score); cudaFree(d_out); cudaFree(d_ml);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_at);
    std::printf("[PASS] All negative guard checks + sentinel preservation passed\n");
}

// 3. End-to-end attend() parity across G={4,8,12,16}, rows={1,4,8,16}, pos={63,513,4096},
//    sinks, SWA window=513/ring=1024, non-default strided rs/ss, and n_splits > 128.
void run_gqa_parity_suite(int G, int kv_heads, cudaStream_t st) {
    const int n_head = kv_heads * G;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    const int max_pos = 4096;
    const int max_rows = (G == 8) ? 17 : 16;
    const size_t kv_rows = static_cast<size_t>(max_pos + max_rows + 8);
    const size_t rs = static_cast<size_t>(kv_heads) * kDim;
    const size_t ss = rs >> 5;

    std::mt19937 rng(42 + G * 13 + kv_heads);
    std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ui(-127, 127);
    std::uniform_real_distribution<float> us(0.005f, 0.04f);

    std::vector<float> h_q(static_cast<size_t>(max_rows) * n_head * kDim);
    for (float& x : h_q) x = uq(rng);
    std::vector<float> h_sinks(static_cast<size_t>(n_head));
    for (float& x : h_sinks) x = uq(rng) * 2.0f;
    std::vector<int8_t> h_kc(kv_rows * rs), h_vc(kv_rows * rs);
    std::vector<uint16_t> h_ks(kv_rows * ss), h_vs(kv_rows * ss);
    for (auto& x : h_kc) x = static_cast<int8_t>(ui(rng));
    for (auto& x : h_vc) x = static_cast<int8_t>(ui(rng));
    for (auto& x : h_ks) x = __half_as_ushort(__float2half(us(rng)));
    for (auto& x : h_vs) x = __half_as_ushort(__float2half(us(rng)));
    // Inject one NaN and one Inf scale block at row 17 to verify finite-scale hardening.
    if (kv_rows > 20 && ss >= 4) {
        h_ks[17u * ss + 1u] = 0x7e00u;  // FP16 qNaN
        h_vs[17u * ss + 2u] = 0x7c00u;  // FP16 +Inf
    }

    float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr, *d_sinks = nullptr;
    int8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    const size_t score_floats = std::max(
        static_cast<size_t>(max_rows) * n_head * 256u * 130u,
        static_cast<size_t>(max_rows * 2) * n_head * static_cast<size_t>(max_pos + max_rows));
    ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "p d_q");
    ck(cudaMalloc(&d_score, score_floats * sizeof(float)), "p d_score");
    ck(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "p d_out");
    ck(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)), "p d_sinks");
    ck(cudaMalloc(&d_kc, h_kc.size()), "p d_kc");
    ck(cudaMalloc(&d_vc, h_vc.size()), "p d_vc");
    ck(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)), "p d_ks");
    ck(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)), "p d_vs");
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "p h2d q");
    ck(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice), "p h2d sinks");
    ck(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice), "p h2d kc");
    ck(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice), "p h2d vc");
    ck(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "p h2d ks");
    ck(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "p h2d vs");

    const Kvq8 kq{d_kc, d_ks, 0, 0};
    const Kvq8 vq{d_vc, d_vs, 0, 0};

    struct Case { const char* name; int rows; int pos; int win; int ring; bool sink; };
    std::vector<Case> cases = {
        {"r1_p0_edge",        1,    0,   0,    0, false},
        {"r2_p31_tileedge",   2,   31,   0,    0, true},
        {"r1_p63",            1,   63,   0,    0, false},
        {"r4_p63_sink",       4,   63,   0,    0, true},
        {"r8_p63",            8,   63,   0,    0, false},
        {"r16_p63_sink",     16,   63,   0,    0, true},
        {"r1_p513_sink",      1,  513,   0,    0, true},
        {"r4_p513",           4,  513,   0,    0, false},
        {"r8_p513_sink",      8,  513,   0,    0, true},
        {"r16_p513",         16,  513,   0,    0, false},
        {"r1_p4096",          1, 4096,   0,    0, false},
        {"r4_p4096_sink",     4, 4096,   0,    0, true},
        {"r8_p4096",          8, 4096,   0,    0, false},
        {"r16_p4096_sink",   16, 4096,   0,    0, true},
        {"r8_p2000_swa513",   8, 2000, 513, 1024, false},
        {"r16_p2000_swa_snk", 16, 2000, 513, 1024, true},
    };
    if (G == 8) {
        cases.push_back({"r17_p513_2tile", 17, 513, 0, 0, true});
    }

    for (const auto& c : cases) {
        const size_t n_out = static_cast<size_t>(c.rows) * n_head * kDim;
        std::vector<float> ref, out_off(n_out), out_on(n_out);
        cpu_ref_q8(h_q, h_kc, h_ks, 0, 0, h_vc, h_vs, 0, 0, c.sink ? &h_sinks : nullptr,
                   c.rows, n_head, kv_heads, c.pos, scale, c.win, c.ring, ref);

        attn_flash_dec128_q8::set_override_for_test(0);
        attend(d_q, nullptr, nullptr, c.pos, c.rows, d_score, c.rows, d_out, kDim, n_head, kv_heads, scale, st,
               c.win, c.ring, false, nullptr, 0, score_floats, kq, vq, c.sink ? d_sinks : nullptr);
        ck(cudaStreamSynchronize(st), "sync off");
        ck(cudaMemcpy(out_off.data(), d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost), "d2h off");

        attn_flash_dec128_q8::set_override_for_test(1);
        attend(d_q, nullptr, nullptr, c.pos, c.rows, d_score, c.rows, d_out, kDim, n_head, kv_heads, scale, st,
               c.win, c.ring, false, nullptr, 0, score_floats, kq, vq, c.sink ? d_sinks : nullptr);
        ck(cudaStreamSynchronize(st), "sync on");
        ck(cudaMemcpy(out_on.data(), d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost), "d2h on");

        if (c.pos == 513 && c.rows == 4) {
            const bool launched = attn_flash_dec128_q8::try_launch(
                d_q, d_score, score_floats, d_out, c.rows, kDim, n_head, kv_heads, c.pos, scale,
                c.win, c.ring, false, nullptr, 0, c.sink ? d_sinks : nullptr, nullptr,
                d_kc, d_ks, 0, 0, d_vc, d_vs, 0, 0, st);
            char tag_launch[96];
            std::snprintf(tag_launch, sizeof(tag_launch), "G%d_%s direct try_launch returns true", G, c.name);
            expect(launched, tag_launch);
            ck(cudaStreamSynchronize(st), "sync direct");
            std::vector<float> out_direct(n_out);
            ck(cudaMemcpy(out_direct.data(), d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost), "d2h direct");
            expect(std::memcmp(out_direct.data(), out_on.data(), n_out * sizeof(float)) == 0,
                   "direct try_launch matches attend() ON bit-for-bit");
        }

        char tag_ref[128], tag_off[128];
        std::snprintf(tag_ref, sizeof(tag_ref), "G%d_%s vs_cpu", G, c.name);
        std::snprintf(tag_off, sizeof(tag_off), "G%d_%s vs_off", G, c.name);
        check_parity(tag_ref, ref, out_on);
        check_parity(tag_off, out_off, out_on);
    }

    attn_flash_dec128_q8::set_override_for_test(-1);
    cudaFree(d_q); cudaFree(d_score); cudaFree(d_out); cudaFree(d_sinks);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
}

void test_strided_rs_ss(cudaStream_t st) {
    std::printf("\n--- 3b. Non-default Strided rs / ss Parity ---\n");
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    // Case A: attend() with krs > kv*128, vrs > kv*128, kss==0, vss==0 (gap poisoned)
    {
        constexpr int kv = 2, G = 8, nh = kv * G, rows = 4, pos = 513;
        const size_t kv_rows = static_cast<size_t>(pos + rows + 4);
        const size_t krs = static_cast<size_t>(kv + 1) * kDim;
        const size_t kss = krs >> 5;
        const size_t vrs = static_cast<size_t>(kv + 2) * kDim;
        const size_t vss = vrs >> 5;
        std::mt19937 rng(701);
        std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
        std::uniform_int_distribution<int> ui(-127, 127);
        std::uniform_real_distribution<float> us(0.005f, 0.04f);

        std::vector<float> h_q(static_cast<size_t>(rows) * nh * kDim), h_sinks(nh);
        for (float& x : h_q) x = uq(rng);
        for (float& x : h_sinks) x = uq(rng) * 1.5f;
        // Fill entire buffer with poison, then write valid columns [0, kv*128) and [0, kv*4).
        std::vector<int8_t> h_kc(kv_rows * krs, 127), h_vc(kv_rows * vrs, -127);
        std::vector<uint16_t> h_ks(kv_rows * kss, 0x7bffu), h_vs(kv_rows * vss, 0x7bffu);
        for (size_t r = 0; r < kv_rows; ++r) {
            for (size_t c = 0; c < static_cast<size_t>(kv) * kDim; ++c) {
                h_kc[r * krs + c] = static_cast<int8_t>(ui(rng));
                h_vc[r * vrs + c] = static_cast<int8_t>(ui(rng));
            }
            for (size_t s = 0; s < static_cast<size_t>(kv) * 4u; ++s) {
                h_ks[r * kss + s] = __half_as_ushort(__float2half(us(rng)));
                h_vs[r * vss + s] = __half_as_ushort(__float2half(us(rng)));
            }
        }
        std::vector<float> ref;
        cpu_ref_q8(h_q, h_kc, h_ks, krs, 0, h_vc, h_vs, vrs, 0, &h_sinks, rows, nh, kv, pos, scale, 0, 0, ref);

        float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr, *d_sinks = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        const size_t score_floats = std::max(static_cast<size_t>(rows) * nh * 256u * 130u,
                                             static_cast<size_t>(rows * 2) * nh * (pos + rows));
        ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "strA d_q");
        ck(cudaMalloc(&d_score, score_floats * sizeof(float)), "strA d_score");
        ck(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "strA d_out");
        ck(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)), "strA d_sinks");
        ck(cudaMalloc(&d_kc, h_kc.size()), "strA d_kc");
        ck(cudaMalloc(&d_vc, h_vc.size()), "strA d_vc");
        ck(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)), "strA d_ks");
        ck(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)), "strA d_vs");
        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "strA q");
        ck(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice), "strA sinks");
        ck(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice), "strA kc");
        ck(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice), "strA vc");
        ck(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "strA ks");
        ck(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "strA vs");

        const Kvq8 kq{d_kc, d_ks, krs, 0};
        const Kvq8 vq{d_vc, d_vs, vrs, 0};
        std::vector<float> out_off(h_q.size()), out_on(h_q.size());

        attn_flash_dec128_q8::set_override_for_test(0);
        attend(d_q, nullptr, nullptr, pos, rows, d_score, rows, d_out, kDim, nh, kv, scale, st,
               0, 0, false, nullptr, 0, score_floats, kq, vq, d_sinks);
        ck(cudaStreamSynchronize(st), "strA off");
        ck(cudaMemcpy(out_off.data(), d_out, out_off.size() * sizeof(float), cudaMemcpyDeviceToHost), "strA d2h off");

        attn_flash_dec128_q8::set_override_for_test(1);
        attend(d_q, nullptr, nullptr, pos, rows, d_score, rows, d_out, kDim, nh, kv, scale, st,
               0, 0, false, nullptr, 0, score_floats, kq, vq, d_sinks);
        ck(cudaStreamSynchronize(st), "strA on");
        ck(cudaMemcpy(out_on.data(), d_out, out_on.size() * sizeof(float), cudaMemcpyDeviceToHost), "strA d2h on");

        check_parity("strided_rs_G8 vs_cpu", ref, out_on);
        check_parity("strided_rs_G8 vs_off", out_off, out_on);

        cudaFree(d_q); cudaFree(d_score); cudaFree(d_out); cudaFree(d_sinks);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
    }

    // Case B: explicit non-default kss != krs/32 and vss != vrs/32 via try_launch() vs CPU ref
    {
        constexpr int kv = 2, G = 12, nh = kv * G, rows = 4, pos = 513;
        const size_t kv_rows = static_cast<size_t>(pos + rows + 4);
        const size_t krs = static_cast<size_t>(kv + 1) * kDim;
        const size_t kss = static_cast<size_t>(kv + 3) * 4u;
        const size_t vrs = static_cast<size_t>(kv + 2) * kDim;
        const size_t vss = static_cast<size_t>(kv + 4) * 4u;
        std::mt19937 rng(702);
        std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
        std::uniform_int_distribution<int> ui(-127, 127);
        std::uniform_real_distribution<float> us(0.005f, 0.04f);

        std::vector<float> h_q(static_cast<size_t>(rows) * nh * kDim), h_sinks(nh);
        for (float& x : h_q) x = uq(rng);
        for (float& x : h_sinks) x = uq(rng) * 1.5f;
        std::vector<int8_t> h_kc(kv_rows * krs, 127), h_vc(kv_rows * vrs, -127);
        std::vector<uint16_t> h_ks(kv_rows * kss, 0x7bffu), h_vs(kv_rows * vss, 0x7bffu);
        for (size_t r = 0; r < kv_rows; ++r) {
            for (size_t c = 0; c < static_cast<size_t>(kv) * kDim; ++c) {
                h_kc[r * krs + c] = static_cast<int8_t>(ui(rng));
                h_vc[r * vrs + c] = static_cast<int8_t>(ui(rng));
            }
            for (size_t s = 0; s < static_cast<size_t>(kv) * 4u; ++s) {
                h_ks[r * kss + s] = __half_as_ushort(__float2half(us(rng)));
                h_vs[r * vss + s] = __half_as_ushort(__float2half(us(rng)));
            }
        }
        std::vector<float> ref;
        cpu_ref_q8(h_q, h_kc, h_ks, krs, kss, h_vc, h_vs, vrs, vss, &h_sinks, rows, nh, kv, pos, scale, 0, 0, ref);

        float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr, *d_sinks = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        const size_t score_floats = static_cast<size_t>(rows) * nh * 256u * 130u;
        ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "strB d_q");
        ck(cudaMalloc(&d_score, score_floats * sizeof(float)), "strB d_score");
        ck(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "strB d_out");
        ck(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)), "strB d_sinks");
        ck(cudaMalloc(&d_kc, h_kc.size()), "strB d_kc");
        ck(cudaMalloc(&d_vc, h_vc.size()), "strB d_vc");
        ck(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)), "strB d_ks");
        ck(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)), "strB d_vs");
        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "strB q");
        ck(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice), "strB sinks");
        ck(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice), "strB kc");
        ck(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice), "strB vc");
        ck(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "strB ks");
        ck(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "strB vs");

        attn_flash_dec128_q8::set_override_for_test(1);
        const bool ok = attn_flash_dec128_q8::try_launch(
            d_q, d_score, score_floats, d_out, rows, kDim, nh, kv, pos, scale, 0, 0, false,
            nullptr, 0, d_sinks, nullptr, d_kc, d_ks, krs, kss, d_vc, d_vs, vrs, vss, st);
        expect(ok, "strided explicit rs/ss try_launch returns true");
        ck(cudaStreamSynchronize(st), "strB sync");
        std::vector<float> out_on(h_q.size());
        ck(cudaMemcpy(out_on.data(), d_out, out_on.size() * sizeof(float), cudaMemcpyDeviceToHost), "strB d2h");
        check_parity("strided_explicit_rs_ss_G12 vs_cpu", ref, out_on);

        cudaFree(d_q); cudaFree(d_score); cudaFree(d_out); cudaFree(d_sinks);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
    }
    attn_flash_dec128_q8::set_override_for_test(-1);
}

void test_many_splits_join_v2(int sm_count, cudaStream_t st) {
    std::printf("\n--- 3c. Long-Context & n_splits > 128 join_v2 Multi-Iter ---\n");
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    struct LongCase { const char* name; int G; int kv; int pos; };
    const LongCase lcases[] = {
        {"p16384_G16_kv1", 16, 1, 16384},
        {"p32768_G16_kv1", 16, 1, 32768},
        {"p32768_G8_kv1",   8, 1, 32768},
    };
    for (const auto& lc : lcases) {
        const int nh = lc.G * lc.kv;
        constexpr int rows = 1;
        const size_t kv_rows = static_cast<size_t>(lc.pos + rows + 4);
        const size_t rs = static_cast<size_t>(lc.kv) * kDim;
        const size_t ss = rs >> 5;
        std::mt19937 rng(900 + lc.pos + lc.G);
        std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
        std::uniform_int_distribution<int> ui(-127, 127);
        std::uniform_real_distribution<float> us(0.005f, 0.04f);

        std::vector<float> h_q(static_cast<size_t>(rows) * nh * kDim), h_sinks(nh);
        for (float& x : h_q) x = uq(rng);
        for (float& x : h_sinks) x = uq(rng) * 2.0f;
        std::vector<int8_t> h_kc(kv_rows * rs), h_vc(kv_rows * rs);
        std::vector<uint16_t> h_ks(kv_rows * ss), h_vs(kv_rows * ss);
        for (auto& x : h_kc) x = static_cast<int8_t>(ui(rng));
        for (auto& x : h_vc) x = static_cast<int8_t>(ui(rng));
        for (auto& x : h_ks) x = __half_as_ushort(__float2half(us(rng)));
        for (auto& x : h_vs) x = __half_as_ushort(__float2half(us(rng)));

        std::vector<float> ref;
        cpu_ref_q8(h_q, h_kc, h_ks, 0, 0, h_vc, h_vs, 0, 0, &h_sinks, rows, nh, lc.kv, lc.pos, scale, 0, 0, ref);

        float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr, *d_sinks = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        const size_t score_floats = std::max(static_cast<size_t>(rows) * nh * 256u * 130u,
                                             static_cast<size_t>(rows * 2) * nh * static_cast<size_t>(lc.pos + rows));
        ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "long d_q");
        ck(cudaMalloc(&d_score, score_floats * sizeof(float)), "long d_score");
        ck(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "long d_out");
        ck(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)), "long d_sinks");
        ck(cudaMalloc(&d_kc, h_kc.size()), "long d_kc");
        ck(cudaMalloc(&d_vc, h_vc.size()), "long d_vc");
        ck(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)), "long d_ks");
        ck(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)), "long d_vs");
        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "long q");
        ck(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice), "long sinks");
        ck(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice), "long kc");
        ck(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice), "long vc");
        ck(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "long ks");
        ck(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "long vs");

        const Kvq8 kq{d_kc, d_ks, 0, 0};
        const Kvq8 vq{d_vc, d_vs, 0, 0};
        std::vector<float> out_off(h_q.size()), out_on(h_q.size());

        attn_flash_dec128_q8::set_override_for_test(0);
        attend(d_q, nullptr, nullptr, lc.pos, rows, d_score, rows, d_out, kDim, nh, lc.kv, scale, st,
               0, 0, false, nullptr, 0, score_floats, kq, vq, d_sinks);
        ck(cudaStreamSynchronize(st), "long off");
        ck(cudaMemcpy(out_off.data(), d_out, out_off.size() * sizeof(float), cudaMemcpyDeviceToHost), "long d2h off");

        attn_flash_dec128_q8::set_override_for_test(1);
        attend(d_q, nullptr, nullptr, lc.pos, rows, d_score, rows, d_out, kDim, nh, lc.kv, scale, st,
               0, 0, false, nullptr, 0, score_floats, kq, vq, d_sinks);
        ck(cudaStreamSynchronize(st), "long on");
        ck(cudaMemcpy(out_on.data(), d_out, out_on.size() * sizeof(float), cudaMemcpyDeviceToHost), "long d2h on");

        const int est_splits = (lc.pos >= 32768) ? std::min(256, 2 * sm_count / lc.kv)
                                                 : std::min(256, sm_count / lc.kv);
        char tag_ref[128], tag_off[128];
        std::snprintf(tag_ref, sizeof(tag_ref), "%s (ns=%d) vs_cpu", lc.name, est_splits);
        std::snprintf(tag_off, sizeof(tag_off), "%s (ns=%d) vs_off", lc.name, est_splits);
        check_parity(tag_ref, ref, out_on);
        check_parity(tag_off, out_off, out_on);

        cudaFree(d_q); cudaFree(d_score); cudaFree(d_out); cudaFree(d_sinks);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
    }
    attn_flash_dec128_q8::set_override_for_test(-1);
}

// 4. CUDA Graph capture + mutated device *at (63 -> 2048 -> 2048) + bit-identical 2x replay.
void test_cuda_graph_replay(int G, int kv_heads, int window, int ring, cudaStream_t st) {
    const int n_head = kv_heads * G;
    constexpr int rows = 4;
    const int room = (window > 0 && ring > 0) ? ring : 4096;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    const size_t kv_rows = static_cast<size_t>((ring > 0 ? ring : 4096) + rows + 4);
    const size_t rs = static_cast<size_t>(kv_heads) * kDim;
    const size_t ss = rs >> 5;

    std::mt19937 rng(1200 + G * 17 + window);
    std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ui(-127, 127);
    std::uniform_real_distribution<float> us(0.005f, 0.04f);

    std::vector<float> h_q(static_cast<size_t>(rows) * n_head * kDim), h_sinks(n_head);
    for (float& x : h_q) x = uq(rng);
    for (float& x : h_sinks) x = uq(rng) * 2.0f;
    std::vector<int8_t> h_kc(kv_rows * rs), h_vc(kv_rows * rs);
    std::vector<uint16_t> h_ks(kv_rows * ss), h_vs(kv_rows * ss);
    for (auto& x : h_kc) x = static_cast<int8_t>(ui(rng));
    for (auto& x : h_vc) x = static_cast<int8_t>(ui(rng));
    for (auto& x : h_ks) x = __half_as_ushort(__float2half(us(rng)));
    for (auto& x : h_vs) x = __half_as_ushort(__float2half(us(rng)));

    float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr, *d_sinks = nullptr;
    int8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    long long* d_at = nullptr;
    const size_t score_floats = std::max(static_cast<size_t>(rows) * n_head * 256u * 130u,
                                         static_cast<size_t>(rows * 2) * n_head * static_cast<size_t>(room));
    ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "gr d_q");
    ck(cudaMalloc(&d_score, score_floats * sizeof(float)), "gr d_score");
    ck(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "gr d_out");
    ck(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)), "gr d_sinks");
    ck(cudaMalloc(&d_kc, h_kc.size()), "gr d_kc");
    ck(cudaMalloc(&d_vc, h_vc.size()), "gr d_vc");
    ck(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)), "gr d_ks");
    ck(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)), "gr d_vs");
    ck(cudaMalloc(&d_at, sizeof(long long)), "gr d_at");
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "gr q");
    ck(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice), "gr sinks");
    ck(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice), "gr kc");
    ck(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice), "gr vc");
    ck(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "gr ks");
    ck(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "gr vs");

    const Kvq8 kq{d_kc, d_ks, 0, 0};
    const Kvq8 vq{d_vc, d_vs, 0, 0};

    // Capture with *d_at = 63
    long long at_val = 63;
    ck(cudaMemcpy(d_at, &at_val, sizeof(long long), cudaMemcpyHostToDevice), "gr at=63");

    // Capture OFF path first to verify node count (>= 3 kernels for 3-launch baseline)
    attn_flash_dec128_q8::set_override_for_test(0);
    cudaGraph_t graph_off = nullptr;
    size_t n_nodes_off = 0;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "gr off begin capture");
    attend(d_q, nullptr, nullptr, 0, rows, d_score, rows, d_out, kDim, n_head, kv_heads, scale, st,
           window, ring, false, d_at, room, score_floats, kq, vq, d_sinks);
    ck(cudaStreamEndCapture(st, &graph_off), "gr off end capture");
    ck(cudaGraphGetNodes(graph_off, nullptr, &n_nodes_off), "gr off get nodes");
    ck(cudaGraphDestroy(graph_off), "gr off destroy");

    // Capture ON path (Flash-Decode v2: <= 2 kernel nodes)
    attn_flash_dec128_q8::set_override_for_test(1);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    size_t n_nodes_on = 0;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "gr begin capture");
    attend(d_q, nullptr, nullptr, 0, rows, d_score, rows, d_out, kDim, n_head, kv_heads, scale, st,
           window, ring, false, d_at, room, score_floats, kq, vq, d_sinks);
    ck(cudaStreamEndCapture(st, &graph), "gr end capture");
    ck(cudaGraphGetNodes(graph, nullptr, &n_nodes_on), "gr on get nodes");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "gr instantiate");

    const char* mode_s = (window > 0) ? "swa" : "glob";
    char t_nodes[128];
    std::snprintf(t_nodes, sizeof(t_nodes), "graph_G%d_%s nodes ON=%zu (<=2) vs OFF=%zu (>=3)",
                  G, mode_s, n_nodes_on, n_nodes_off);
    expect(n_nodes_on >= 1 && n_nodes_on <= 2 && n_nodes_off >= 3, t_nodes);
    std::printf("[PASS] %s\n", t_nodes);

    // Replay 1: *d_at = 63
    std::vector<float> got_63(h_q.size()), off_63(h_q.size()), ref_63;
    ck(cudaGraphLaunch(exec, st), "gr launch 63");
    ck(cudaStreamSynchronize(st), "gr sync 63");
    ck(cudaMemcpy(got_63.data(), d_out, got_63.size() * sizeof(float), cudaMemcpyDeviceToHost), "gr d2h 63");
    cpu_ref_q8(h_q, h_kc, h_ks, 0, 0, h_vc, h_vs, 0, 0, &h_sinks, rows, n_head, kv_heads, 63, scale, window, ring, ref_63);

    attn_flash_dec128_q8::set_override_for_test(0);
    attend(d_q, nullptr, nullptr, 63, rows, d_score, rows, d_out, kDim, n_head, kv_heads, scale, st,
           window, ring, false, nullptr, 0, score_floats, kq, vq, d_sinks);
    ck(cudaStreamSynchronize(st), "gr off 63");
    ck(cudaMemcpy(off_63.data(), d_out, off_63.size() * sizeof(float), cudaMemcpyDeviceToHost), "gr d2h off 63");

    // Replay 2 & 3: mutate *d_at = 2048, verify parity and bit-identical 2x replay
    at_val = 2048;
    ck(cudaMemcpy(d_at, &at_val, sizeof(long long), cudaMemcpyHostToDevice), "gr at=2048");
    std::vector<float> got_2048_a(h_q.size()), got_2048_b(h_q.size()), off_2048(h_q.size()), ref_2048;
    ck(cudaGraphLaunch(exec, st), "gr launch 2048 a");
    ck(cudaStreamSynchronize(st), "gr sync 2048 a");
    ck(cudaMemcpy(got_2048_a.data(), d_out, got_2048_a.size() * sizeof(float), cudaMemcpyDeviceToHost), "gr d2h 2048 a");

    ck(cudaGraphLaunch(exec, st), "gr launch 2048 b");
    ck(cudaStreamSynchronize(st), "gr sync 2048 b");
    ck(cudaMemcpy(got_2048_b.data(), d_out, got_2048_b.size() * sizeof(float), cudaMemcpyDeviceToHost), "gr d2h 2048 b");

    cpu_ref_q8(h_q, h_kc, h_ks, 0, 0, h_vc, h_vs, 0, 0, &h_sinks, rows, n_head, kv_heads, 2048, scale, window, ring, ref_2048);
    attend(d_q, nullptr, nullptr, 2048, rows, d_score, rows, d_out, kDim, n_head, kv_heads, scale, st,
           window, ring, false, nullptr, 0, score_floats, kq, vq, d_sinks);
    ck(cudaStreamSynchronize(st), "gr off 2048");
    ck(cudaMemcpy(off_2048.data(), d_out, off_2048.size() * sizeof(float), cudaMemcpyDeviceToHost), "gr d2h off 2048");

    char t1[128], t2[128], t3[128], t4[128], t5[128];
    std::snprintf(t1, sizeof(t1), "graph_G%d_%s_at63 vs_cpu", G, mode_s);
    std::snprintf(t2, sizeof(t2), "graph_G%d_%s_at63 vs_off", G, mode_s);
    std::snprintf(t3, sizeof(t3), "graph_G%d_%s_at2048 vs_cpu", G, mode_s);
    std::snprintf(t4, sizeof(t4), "graph_G%d_%s_at2048 vs_off", G, mode_s);
    std::snprintf(t5, sizeof(t5), "graph_G%d_%s_at2048 2x replay bit-identical", G, mode_s);
    check_parity(t1, ref_63, got_63);
    check_parity(t2, off_63, got_63);
    check_parity(t3, ref_2048, got_2048_a);
    check_parity(t4, off_2048, got_2048_a);
    expect(std::memcmp(got_2048_a.data(), got_2048_b.data(), got_2048_a.size() * sizeof(float)) == 0, t5);

    ck(cudaGraphExecDestroy(exec), "gr destroy exec");
    ck(cudaGraphDestroy(graph), "gr destroy graph");
    attn_flash_dec128_q8::set_override_for_test(-1);
    cudaFree(d_q); cudaFree(d_score); cudaFree(d_out); cudaFree(d_sinks);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_at);
}

// 4b. Cold-cache inside CUDA Graph capture: try_launch() must decline cleanly without invalidating
//     capture or poisoning the per-device cache; warming outside capture then enables graph capture
//     of Flash-Decode v2 (<= 2 nodes).
void test_cold_cache_inside_capture(cudaStream_t st) {
    std::printf("\n--- 4b. Cold-Cache Inside CUDA Graph Capture Safety ---\n");
    constexpr int kv = 4, G = 8, nh = kv * G, rows = 4, pos = 513, room = 1024;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    const size_t kv_rows = static_cast<size_t>(room + rows + 4);
    const size_t rs = static_cast<size_t>(kv) * kDim;
    const size_t ss = rs >> 5;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ui(-127, 127);
    std::uniform_real_distribution<float> us(0.005f, 0.04f);

    std::vector<float> h_q(static_cast<size_t>(rows) * nh * kDim);
    for (float& x : h_q) x = uq(rng);
    std::vector<int8_t> h_kc(kv_rows * rs), h_vc(kv_rows * rs);
    std::vector<uint16_t> h_ks(kv_rows * ss), h_vs(kv_rows * ss);
    for (auto& x : h_kc) x = static_cast<int8_t>(ui(rng));
    for (auto& x : h_vc) x = static_cast<int8_t>(ui(rng));
    for (auto& x : h_ks) x = __half_as_ushort(__float2half(us(rng)));
    for (auto& x : h_vs) x = __half_as_ushort(__float2half(us(rng)));

    std::vector<float> ref;
    cpu_ref_q8(h_q, h_kc, h_ks, 0, 0, h_vc, h_vs, 0, 0, nullptr, rows, nh, kv, pos, scale, 0, 0, ref);

    float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr;
    int8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    long long* d_at = nullptr;
    const size_t score_floats = std::max(static_cast<size_t>(rows) * nh * 256u * 130u,
                                         static_cast<size_t>(rows * 2) * nh * static_cast<size_t>(room));
    ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "cold d_q");
    ck(cudaMalloc(&d_score, score_floats * sizeof(float)), "cold d_score");
    ck(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "cold d_out");
    ck(cudaMalloc(&d_kc, h_kc.size()), "cold d_kc");
    ck(cudaMalloc(&d_vc, h_vc.size()), "cold d_vc");
    ck(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)), "cold d_ks");
    ck(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)), "cold d_vs");
    ck(cudaMalloc(&d_at, sizeof(long long)), "cold d_at");
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cold q");
    ck(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice), "cold kc");
    ck(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice), "cold vc");
    ck(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cold ks");
    ck(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cold vs");
    const long long at_val = pos;
    ck(cudaMemcpy(d_at, &at_val, sizeof(long long), cudaMemcpyHostToDevice), "cold at");

    // Step 1: reset device cache, begin capture, verify try_launch() declines safely without invalidating capture.
    attn_flash_dec128_q8::set_override_for_test(1);
    attn_flash_dec128_q8::reset_device_cache_for_test();

    cudaGraph_t g_cold = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cold begin capture");
    const bool launched_cold = attn_flash_dec128_q8::try_launch(
        d_q, d_score, score_floats, d_out, rows, kDim, nh, kv, 0, scale, 0, 0, false,
        d_at, room, nullptr, nullptr, d_kc, d_ks, 0, 0, d_vc, d_vs, 0, 0, st);
    const cudaError_t end_err = cudaStreamEndCapture(st, &g_cold);
    expect(!launched_cold, "cold-cache try_launch returns false inside stream capture");
    expect(end_err == cudaSuccess && g_cold != nullptr, "cold-cache try_launch does not invalidate stream capture");
    if (g_cold) {
        size_t n_nodes_cold = 999;
        ck(cudaGraphGetNodes(g_cold, nullptr, &n_nodes_cold), "cold get nodes");
        expect(n_nodes_cold == 0, "cold-cache declined try_launch emits 0 graph nodes");
        ck(cudaGraphDestroy(g_cold), "cold destroy graph");
    }

    // Step 2: verify outside capture that device_supported() is still true (cache was NOT poisoned).
    expect(attn_flash_dec128_q8::device_supported(), "device_supported() succeeds outside capture (unpoisoned cache)");

    // Step 3: verify subsequent capture with warmed cache records Flash-Decode v2 (<= 2 nodes) and matches CPU ref.
    const Kvq8 kq{d_kc, d_ks, 0, 0};
    const Kvq8 vq{d_vc, d_vs, 0, 0};
    cudaGraph_t g_warm = nullptr;
    cudaGraphExec_t exec_warm = nullptr;
    size_t n_nodes_warm = 0;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "warm begin capture");
    attend(d_q, nullptr, nullptr, 0, rows, d_score, rows, d_out, kDim, nh, kv, scale, st,
           0, 0, false, d_at, room, score_floats, kq, vq);
    ck(cudaStreamEndCapture(st, &g_warm), "warm end capture");
    ck(cudaGraphGetNodes(g_warm, nullptr, &n_nodes_warm), "warm get nodes");
    expect(n_nodes_warm >= 1 && n_nodes_warm <= 2, "post-warm graph capture records Flash-Decode v2 (<= 2 nodes)");
    ck(cudaGraphInstantiate(&exec_warm, g_warm, nullptr, nullptr, 0), "warm instantiate");
    ck(cudaGraphLaunch(exec_warm, st), "warm launch");
    ck(cudaStreamSynchronize(st), "warm sync");
    std::vector<float> got(h_q.size());
    ck(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "warm d2h");
    check_parity("cold_then_warm_graph_G8 vs_cpu", ref, got);

    ck(cudaGraphExecDestroy(exec_warm), "warm destroy exec");
    ck(cudaGraphDestroy(g_warm), "warm destroy graph");
    attn_flash_dec128_q8::set_override_for_test(-1);
    cudaFree(d_q); cudaFree(d_score); cudaFree(d_out);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_at);
}

// 5. Optional --bench: OFF (3-launch baseline) vs ON (Flash-Decode v2) on G=8 (kv=4) and G=16 (kv=2).
void run_bench(int G, int kv_heads, cudaStream_t st) {
    const int n_head = kv_heads * G;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    constexpr int max_pos = 65536;
    constexpr int max_rows = 16;
    constexpr int max_chunk = 32;  // gives OFF room for transposed wt (attn_value_t_kernel)
    const size_t kv_rows = static_cast<size_t>(max_pos + max_rows + 8);
    const size_t rs = static_cast<size_t>(kv_heads) * kDim;
    const size_t ss = rs >> 5;

    float *d_q = nullptr, *d_score = nullptr, *d_out = nullptr;
    int8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    const size_t score_floats = std::max(
        static_cast<size_t>(max_rows) * n_head * 256u * 130u,
        static_cast<size_t>(max_chunk) * n_head * static_cast<size_t>(max_pos + max_rows));
    ck(cudaMalloc(&d_q, static_cast<size_t>(max_rows) * n_head * kDim * sizeof(float)), "b d_q");
    ck(cudaMalloc(&d_score, score_floats * sizeof(float)), "b d_score");
    ck(cudaMalloc(&d_out, static_cast<size_t>(max_rows) * n_head * kDim * sizeof(float)), "b d_out");
    ck(cudaMalloc(&d_kc, kv_rows * rs), "b d_kc");
    ck(cudaMalloc(&d_vc, kv_rows * rs), "b d_vc");
    ck(cudaMalloc(&d_ks, kv_rows * ss * sizeof(uint16_t)), "b d_ks");
    ck(cudaMalloc(&d_vs, kv_rows * ss * sizeof(uint16_t)), "b d_vs");
    ck(cudaMemset(d_q, 0, static_cast<size_t>(max_rows) * n_head * kDim * sizeof(float)), "b zero q");
    ck(cudaMemset(d_kc, 1, kv_rows * rs), "b fill kc");
    ck(cudaMemset(d_vc, 1, kv_rows * rs), "b fill vc");
    ck(cudaMemset(d_ks, 0x3c, kv_rows * ss * sizeof(uint16_t)), "b fill ks");
    ck(cudaMemset(d_vs, 0x3c, kv_rows * ss * sizeof(uint16_t)), "b fill vs");

    const Kvq8 kq{d_kc, d_ks, 0, 0};
    const Kvq8 vq{d_vc, d_vs, 0, 0};

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "b e0");
    ck(cudaEventCreate(&e1), "b e1");

    std::printf("\n=== BENCH G=%d (kv=%d, nh=%d, dim=128, Q8_0) ===\n", G, kv_heads, n_head);
    std::printf("%-8s %-5s | %10s | %10s | %8s | %8s\n",
                "pos", "rows", "off3(us)", "on_v2(us)", "speedup", "on_GB/s");

    const int positions[] = {4096, 16384, 65536};
    const int row_list[] = {1, 4, 8, 16};
    for (int pos : positions) {
        for (int rows : row_list) {
            const int warm = 15;
            const int iters = (pos >= 65536) ? 60 : 120;
            const int chunk = std::min(max_chunk, rows * 2);

            attn_flash_dec128_q8::set_override_for_test(0);
            for (int i = 0; i < warm; ++i) {
                attend(d_q, nullptr, nullptr, pos, rows, d_score, chunk, d_out, kDim, n_head, kv_heads, scale, st,
                       0, 0, false, nullptr, 0, score_floats, kq, vq);
            }
            ck(cudaEventRecord(e0, st), "b off e0");
            for (int i = 0; i < iters; ++i) {
                attend(d_q, nullptr, nullptr, pos, rows, d_score, chunk, d_out, kDim, n_head, kv_heads, scale, st,
                       0, 0, false, nullptr, 0, score_floats, kq, vq);
            }
            ck(cudaEventRecord(e1, st), "b off e1");
            ck(cudaEventSynchronize(e1), "b off sync");
            float t_off = 0.0f;
            ck(cudaEventElapsedTime(&t_off, e0, e1), "b off elapsed");
            t_off = t_off * 1000.0f / static_cast<float>(iters);

            attn_flash_dec128_q8::set_override_for_test(1);
            for (int i = 0; i < warm; ++i) {
                attend(d_q, nullptr, nullptr, pos, rows, d_score, chunk, d_out, kDim, n_head, kv_heads, scale, st,
                       0, 0, false, nullptr, 0, score_floats, kq, vq);
            }
            ck(cudaEventRecord(e0, st), "b on e0");
            for (int i = 0; i < iters; ++i) {
                attend(d_q, nullptr, nullptr, pos, rows, d_score, chunk, d_out, kDim, n_head, kv_heads, scale, st,
                       0, 0, false, nullptr, 0, score_floats, kq, vq);
            }
            ck(cudaEventRecord(e1, st), "b on e1");
            ck(cudaEventSynchronize(e1), "b on sync");
            float t_on = 0.0f;
            ck(cudaEventElapsedTime(&t_on, e0, e1), "b on elapsed");
            t_on = t_on * 1000.0f / static_cast<float>(iters);

            const double kv_bytes = static_cast<double>(pos + rows) * static_cast<double>(kv_heads) * 2.0 * (128.0 + 8.0);
            const double bw_gbs = (kv_bytes / (static_cast<double>(t_on) * 1e-6)) / 1e9;
            std::printf("%-8d %-5d | %10.2f | %10.2f | %7.2fx | %7.1f\n",
                        pos, rows, t_off, t_on, t_off / t_on, bw_gbs);
        }
    }

    attn_flash_dec128_q8::set_override_for_test(-1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_q); cudaFree(d_score); cudaFree(d_out);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("poly_flash_dec128_q8_test: no CUDA device, skipping\n");
        return 77;
    }
    ck(cudaSetDevice(0), "setDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("poly_flash_dec128_q8_test: compute capability %d.%d < 8.0, skipping\n", prop.major, prop.minor);
        return 77;
    }
    if (!attn_flash_dec128_q8::device_supported()) {
        std::printf("poly_flash_dec128_q8_test: binary lacks SM80+ flash_dec128_q8 kernels, skipping\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "streamCreate");

    test_default_off(st);
    test_negative_guards(st);

    std::printf("\n--- 3a. End-to-End attend() Parity (G = 4, 8, 12, 16) ---\n");
    run_gqa_parity_suite(4, 4, st);
    run_gqa_parity_suite(8, 4, st);
    run_gqa_parity_suite(12, 2, st);
    run_gqa_parity_suite(16, 2, st);

    test_strided_rs_ss(st);
    test_many_splits_join_v2(prop.multiProcessorCount, st);

    std::printf("\n--- 4. CUDA Graph Capture & Mutated *at Replay ---\n");
    test_cuda_graph_replay(8, 4, 0, 0, st);
    test_cuda_graph_replay(16, 2, 0, 0, st);
    test_cuda_graph_replay(8, 4, 513, 1024, st);
    test_cold_cache_inside_capture(st);

    if (do_bench) {
        run_bench(8, 4, st);
        run_bench(16, 2, st);
    }

    ck(cudaStreamDestroy(st), "streamDestroy");
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] trailing CUDA error: %s\n", cudaGetErrorString(e));
        return 1;
    }
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_flash_dec128_q8_test: %d/%d FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("\npoly_flash_dec128_q8_test: %d/%d PASS\n", g_checks, g_checks);
    return 0;
}
