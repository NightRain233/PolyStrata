// metal/poly_tests/nemochonk_metal_test.cpp - Comprehensive Metal 4 unit & E2E parity suite for NemoChonk.
//
// Tests:
//   1. Exact zero-skipping 32x32 transposed-nibble MXFP4 down projection vs exact CPU FP32 reference (m=1 & m=4).
//   2. O(N) GPU Radix Top-K (idx_select_at) vs CPU reference including exact float ties (n_keys=4096, top_k=2048).
//   3. Synthetic NemoChonk GGUF (Q8_0 experts): all-GPU vs all-CPU vs mixed split (n=1, n=12, n=45, n=68) + resize_cache().
//   4. Synthetic NemoChonk GGUF (MXFP4 experts): tile32 zero-skipping sparse down vs generic MXFP4 vs all-CPU!
//   5. Metal Full-Graph ICB (--graphs ON vs OFF) exact parity across dense -> sparse indexer boundary + window(4).
//   6. MTP-3 (blk.4) window()/keep() rollback (0, partial, full accept) + live draft_step() T=0 100% token parity.
//   7. burst_window() (LOOK) + --kv q8_0 + save_card_rows()/load_card_rows() round-trip + on_zero_draft_gap().
#include "engine.hpp"
#include "nemochonk.hpp"
#include "nemochonk_metal.hpp"
#include "regression_fixture.hpp"
#include "repack.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
struct NemochonkTestAccess {
    static bool draft_has_moe(const Engine& e) { return e.draft_has_moe(); }
    static bool custom_moe_in_head(const Engine& e) { return e.custom_moe_in_head(); }
    static int cached_experts(const Engine& e) {
        int n = 0;
        for (const Layer& L : e.layers_) {
            if (!L.moe_cache) continue;
            for (const uint8_t* p : L.slot)
                if (p) ++n;
        }
        return n;
    }
    static bool all_layers_cleared_base_moe(const Engine& e) {
        for (const Layer& L : e.layers_)
            if (L.moe) return false;
        return true;
    }
};
}  // namespace strata::poly

namespace {

using namespace strata::poly;
using test::GgufBuilder;
using test::ScopedEnv;
using test::TempDir;
namespace fs = std::filesystem;

int g_checks = 0;

#define CHECK(cond, msg)                                                                                              \
    do {                                                                                                              \
        if (!(cond)) {                                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                                    \
            throw std::runtime_error(msg);                                                                            \
        }                                                                                                             \
        ++g_checks;                                                                                                   \
    } while (0)

constexpr float kMxfp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

float e8m0_f32(uint8_t x) {
    uint32_t bits = (x == 0u) ? 0x00400000u : (uint32_t(x) << 23u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<float> make_f32(size_t n, uint32_t seed, float amp, float bias = 0.0f) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = bias + (((float) ((s >> 8) & 0xffffu) / 32767.5f) - 1.0f) * amp;
    }
    return v;
}

// Build valid raw GGUF MXFP4 tensor bytes (type 39, 17 bytes per 32 weights).
std::vector<uint8_t> make_mxfp4_bytes(size_t n_elems, uint32_t seed) {
    CHECK((n_elems % 32) == 0, "mxfp4 elems multiple of 32");
    const size_t nb = n_elems / 32;
    std::vector<uint8_t> out(nb * 17);
    uint32_t s = seed;
    for (size_t b = 0; b < nb; ++b) {
        s = s * 1664525u + 1013904223u;
        // Exponent in [120..124] -> scale ~ 2^-7 .. 2^-3 (well-conditioned synthetic weights)
        out[b * 17] = uint8_t(120 + ((s >> 16) % 5));
        for (int j = 0; j < 16; ++j) {
            s = s * 1664525u + 1013904223u;
            out[b * 17 + 1 + j] = uint8_t((s >> 16) & 0xFFu);
        }
    }
    return out;
}

float max_abs_diff(const float* a, const float* b, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]), "values must be finite");
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// ---- Test 1: Exact Zero-Skipping MXFP4 32x32 Transposed-Nibble Down Parity ----
void test_mxfp4_sparse_down_exact_parity() {
    constexpr int kNo = 768;
    constexpr int kNi = 4096;
    constexpr int kNkb = kNi / 32;
    constexpr int kM = 4;
    const size_t w_bytes = size_t(kNo) * size_t(kNkb) * 17u;

    auto raw_w = make_mxfp4_bytes(size_t(kNo) * size_t(kNi), 777);
    // ~85% exact-zero sparse sqrelu-like activations for m=4 tokens
    std::vector<float> x(size_t(kM) * size_t(kNi), 0.0f);
    std::vector<uint32_t> nz_mask(size_t(kM) * size_t(kNkb), 0u);
    uint32_t s = 999;
    int nz_count = 0;
    for (int r = 0; r < kM; ++r) {
        for (int i = 0; i < kNi; ++i) {
            s = s * 1664525u + 1013904223u;
            if (((s >> 16) % 100) < 15) {
                float v = (((float) ((s >> 8) & 0xFFu) / 255.0f) * 8.0f);
                x[size_t(r) * kNi + i] = v;
                if (v != 0.0f) {
                    nz_mask[size_t(r) * kNkb + (i / 32)] |= (1u << (i & 31));
                    ++nz_count;
                }
            }
        }
    }

    // Exact CPU reference on original raw MXFP4 bytes
    std::vector<float> ref(size_t(kM) * size_t(kNo), 0.0f);
    for (int r = 0; r < kM; ++r) {
        for (int o = 0; o < kNo; ++o) {
            double acc = 0.0;
            const uint8_t* row = raw_w.data() + size_t(o) * kNkb * 17u;
            for (int kb = 0; kb < kNkb; ++kb) {
                const uint8_t* bl = row + size_t(kb) * 17u;
                const float d = e8m0_f32(bl[0]);
                double bacc = 0.0;
                for (int j = 0; j < 16; ++j) {
                    bacc += double(kMxfp4Lut[bl[1 + j] & 0x0Fu]) * double(x[size_t(r) * kNi + kb * 32 + j]);
                    bacc += double(kMxfp4Lut[bl[1 + j] >> 4u])   * double(x[size_t(r) * kNi + kb * 32 + 16 + j]);
                }
                acc += double(d) * bacc;
            }
            ref[size_t(r) * kNo + o] = float(acc);
        }
    }

    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "create stream");

    void *d_raw = nullptr, *d_tiled = nullptr, *d_x = nullptr, *d_mask = nullptr, *d_y = nullptr;
    void *d_tab = nullptr, *d_grp = nullptr;
    CHECK(cudaMalloc(&d_raw, w_bytes) == cudaSuccess, "malloc raw");
    CHECK(cudaMalloc(&d_tiled, w_bytes) == cudaSuccess, "malloc tiled");
    CHECK(cudaMalloc(&d_x, x.size() * sizeof(float)) == cudaSuccess, "malloc x");
    CHECK(cudaMalloc(&d_mask, nz_mask.size() * sizeof(uint32_t)) == cudaSuccess, "malloc mask");
    CHECK(cudaMalloc(&d_y, ref.size() * sizeof(float)) == cudaSuccess, "malloc y");
    CHECK(cudaMalloc(&d_tab, sizeof(void*)) == cudaSuccess, "malloc tab");
    CHECK(cudaMalloc(&d_grp, sizeof(nemochonk_metal::NemoMoeGroup)) == cudaSuccess, "malloc grp");

    CHECK(cudaMemcpy(d_raw, raw_w.data(), w_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "h2d raw");
    CHECK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d x");
    CHECK(cudaMemcpy(d_mask, nz_mask.data(), nz_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess, "h2d mask");
    void* slot_ptr = d_tiled;
    CHECK(cudaMemcpy(d_tab, &slot_ptr, sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess, "h2d tab");
    CHECK(strata::gpu::metal::register_indirect(d_tab, (const void* const*) &slot_ptr, 1) == strata::gpu::kSuccess, "reg indirect");

    nemochonk_metal::repack_mxfp4_down_tile32(d_raw, d_tiled, kNo, kNi, st);

    // Check m=1 (fast path) AND m=4 (grouped union-mask path), BOTH sparse SIMT AND Apple10 NAX MPP!
    for (bool use_mpp : {false, true}) {
        if (use_mpp && !nemochonk_metal::mpp_ready()) continue;
        for (int m_test : {1, 4}) {
            nemochonk_metal::NemoMoeGroup grp{};
            grp.n_groups = 1;
            grp.total_routes = m_test;
            grp.expert_id[0] = 0;
            grp.start[0] = 0;
            grp.start[1] = m_test;
            for (int r = 0; r < m_test; ++r) {
                grp.member[r] = r;
                grp.tok_of[r] = r;
            }
            CHECK(cudaMemcpy(d_grp, &grp, sizeof(grp), cudaMemcpyHostToDevice) == cudaSuccess, "h2d grp");
            nemochonk_metal::moe_down_mxfp4_sparse(
                (const void* const*) d_tab, (const nemochonk_metal::NemoMoeGroup*) d_grp,
                (const float*) d_x, (const uint32_t*) d_mask, (float*) d_y,
                0, kNi, kNo, 1, use_mpp, st);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync");

            std::vector<float> got(size_t(m_test) * size_t(kNo));
            CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h y");
            const float diff = max_abs_diff(ref.data(), got.data(), m_test * kNo);
            const float tol = use_mpp ? 2e-2f : 2e-4f;
            CHECK(diff < tol, "sparse tile32 MXFP4 down matches exact CPU reference");
            std::printf("PASS: MXFP4 tile32 zero-skipping down m=%d mpp=%d (sparsity=%.1f%%, max_abs_diff=%.2e)\n",
                        m_test, use_mpp ? 1 : 0, 100.0 * (1.0 - double(nz_count) / double(kM * kNi)), diff);
        }
    }

    (void) cudaFree(d_raw);
    (void) cudaFree(d_tiled);
    (void) cudaFree(d_x);
    (void) cudaFree(d_mask);
    (void) cudaFree(d_y);
    (void) cudaFree(d_tab);
    (void) cudaFree(d_grp);
    (void) cudaStreamDestroy(st);
}

// ---- Test 2: O(N) GPU Radix Top-K Exact Parity (4096 -> 2048 with exact ties!) ----
void test_radix_topk_exact_parity() {
    constexpr int kN = 4096;
    constexpr int kTop = 2048;
    std::vector<float> scores(kN);
    uint32_t s = 12345;
    for (int i = 0; i < kN; ++i) {
        s = s * 1664525u + 1013904223u;
        // Inject deliberate exact ties (quantize to 256 buckets + negatives)
        scores[(size_t) i] = float(int((s >> 16) % 256) - 128) * 0.25f;
    }

    std::vector<int32_t> ref(kN);
    std::iota(ref.begin(), ref.end(), 0);
    std::stable_sort(ref.begin(), ref.end(), [&](int32_t a, int32_t b) {
        return scores[(size_t) a] > scores[(size_t) b];
    });
    std::vector<int32_t> ref_top(ref.begin(), ref.begin() + kTop);
    std::sort(ref_top.begin(), ref_top.end());

    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "stream");
    void *d_sc = nullptr, *d_sel = nullptr;
    CHECK(cudaMalloc(&d_sc, kN * sizeof(float)) == cudaSuccess, "malloc sc");
    CHECK(cudaMalloc(&d_sel, kTop * sizeof(int32_t)) == cudaSuccess, "malloc sel");
    CHECK(cudaMemcpy(d_sc, scores.data(), kN * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d sc");

    nemochonk_metal::idx_select_at((const float*) d_sc, (int32_t*) d_sel, nullptr, kN - 1, kN, kTop, 1, 0, kTop, st);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync");

    std::vector<int32_t> got(kTop);
    CHECK(cudaMemcpy(got.data(), d_sel, kTop * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h sel");
    std::sort(got.begin(), got.end());
    CHECK(got == ref_top, "GPU radix Top-2048 out of 4096 (with exact ties) matches CPU reference bit-for-bit");
    std::printf("PASS: GPU O(N) Radix Top-K (4096 -> 2048 with ties) exact set parity\n");

    (void) cudaFree(d_sc);
    (void) cudaFree(d_sel);
    (void) cudaStreamDestroy(st);
}

// ---- Unit Test 3: Apple10 NAX MQA FlashAttention (`nemo_attend_mqa_mpp`, 16x256) vs CPU reference ----
void test_attend_mqa_mpp_exact_parity() {
    constexpr int kRows = 20;
    constexpr int kHeads = 16;
    constexpr int kDim = 256;
    constexpr int kCtx = 160;
    constexpr int kPos = 100;
    constexpr int kTopK = 48;
    const float scale = 1.0f / std::sqrt((float) kDim);

    std::vector<float> h_q((size_t) kRows * kHeads * kDim);
    std::vector<uint16_t> h_k((size_t) kCtx * kDim), h_v((size_t) kCtx * kDim);
    std::vector<float> h_kf((size_t) kCtx * kDim), h_vf((size_t) kCtx * kDim);
    std::vector<int32_t> h_sel((size_t) kRows * kTopK);

    uint32_t seed = 0x51a7c0deu;
    auto next_f = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((int) (seed >> 16) - 32768)) / 32768.0f;
    };
    auto f32_to_f16 = [](float x) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        int exp = int((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (u >> 13) & 0x3FFu;
        if (exp <= 0) return (uint16_t) sign;
        if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
        return (uint16_t) (sign | (uint32_t(exp) << 10) | mant);
    };
    auto f16_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        if (exp == 0) {
            if (mant == 0) { float z; std::memcpy(&z, &sign, 4); return z; }
            while (!(mant & 0x400u)) { mant <<= 1; --exp; }
            exp = exp + 127 - 15 + 1;
            mant &= 0x3FFu;
        } else {
            exp = exp + 127 - 15;
        }
        const uint32_t u = sign | (exp << 23) | (mant << 13);
        float out;
        std::memcpy(&out, &u, 4);
        return out;
    };

    for (auto& x : h_q) x = next_f() * 0.6f;
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = f32_to_f16(next_f() * 0.6f);
        h_v[i] = f32_to_f16(next_f() * 0.6f);
        h_kf[i] = f16_to_f32(h_k[i]);
        h_vf[i] = f16_to_f32(h_v[i]);
    }
    for (int r = 0; r < kRows; ++r) {
        const int max_k = kPos + r + 1;
        for (int j = 0; j < kTopK; ++j) h_sel[(size_t) r * kTopK + j] = (j * 2 + r) % max_k;
    }

    auto cpu_ref = [&](bool sparse) {
        std::vector<float> out((size_t) kRows * kHeads * kDim, 0.0f);
        for (int r = 0; r < kRows; ++r) {
            const int n_keys = sparse ? kTopK : (kPos + r + 1);
            for (int h = 0; h < kHeads; ++h) {
                const float* qp = h_q.data() + ((size_t) r * kHeads + h) * kDim;
                std::vector<float> sc(n_keys);
                float mx = -INFINITY;
                for (int j = 0; j < n_keys; ++j) {
                    const int key = sparse ? h_sel[(size_t) r * kTopK + j] : j;
                    const float* kp = h_kf.data() + (size_t) key * kDim;
                    float dot = 0.0f;
                    for (int d = 0; d < kDim; ++d) dot += qp[d] * kp[d];
                    sc[j] = dot * scale;
                    mx = std::max(mx, sc[j]);
                }
                float sum = 0.0f;
                for (int j = 0; j < n_keys; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                float* op = out.data() + ((size_t) r * kHeads + h) * kDim;
                for (int j = 0; j < n_keys; ++j) {
                    const int key = sparse ? h_sel[(size_t) r * kTopK + j] : j;
                    const float* vp = h_vf.data() + (size_t) key * kDim;
                    const float w = sc[j] / sum;
                    for (int d = 0; d < kDim; ++d) op[d] += w * vp[d];
                }
            }
        }
        return out;
    };

    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "stream create mqa");
    nemochonk_metal::warm_pipelines();
    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_sel = nullptr, *d_out = nullptr;
    CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess, "malloc q");
    CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(uint16_t)) == cudaSuccess, "malloc k");
    CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(uint16_t)) == cudaSuccess, "malloc v");
    CHECK(cudaMalloc(&d_sel, h_sel.size() * sizeof(int32_t)) == cudaSuccess, "malloc sel");
    CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(float)) == cudaSuccess, "malloc out");
    CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d q");
    CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "h2d k");
    CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "h2d v");
    CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "h2d sel");

    for (bool sparse : {false, true}) {
        const auto ref = cpu_ref(sparse);
        nemochonk_metal::attend_mqa_at(
            (const float*) d_q, d_k, nullptr, d_v, nullptr,
            sparse ? (const int32_t*) d_sel : nullptr, (float*) d_out, nullptr, nullptr,
            nullptr, kPos, kRows, kHeads, kDim, kTopK, kTopK, sparse ? 0 : kRows, false, scale, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync mqa");
        std::vector<float> got(h_q.size());
        CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h mqa");
        const float err = max_abs_diff(ref.data(), got.data(), got.size());
        if (err >= 2e-3f) {
            std::fprintf(stderr, "DIAG MQA MPP (sparse=%d): max_abs_diff=%.6g ref0=%.6f got0=%.6f\n",
                         sparse ? 1 : 0, err, ref[0], got[0]);
        }
        CHECK(err < 2e-3f, "MQA 16x256 (MPP NAX on Apple10) matches FP32 CPU ref");
        std::printf("PASS: MQA 16x256 %s (mpp=%s, max_abs_diff=%.2e)\n",
                    sparse ? "sparse" : "dense", nemochonk_metal::mpp_ready() ? "yes" : "no", err);
    }

    (void) cudaFree(d_q); (void) cudaFree(d_k); (void) cudaFree(d_v);
    (void) cudaFree(d_sel); (void) cudaFree(d_out);
    (void) cudaStreamDestroy(st);
}

// ---- Synthetic NemoChonk GGUF Builder (supports Q8_0 or MXFP4 routed experts!) ----
constexpr uint32_t kLayers = 4;
constexpr uint32_t kEmbd = 128;
constexpr uint32_t kVocab = 64;
constexpr uint32_t kLatent = 64;
constexpr uint32_t kFfDense = 128;
constexpr uint32_t kFfExp = 128;
constexpr uint32_t kFfShexp = 128;
constexpr uint32_t kExp = 32;
constexpr uint32_t kUsed = 4;
constexpr uint32_t kHeadAttn = 4;
constexpr uint32_t kKvAttn = 1;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kIdxHeads = 4;
constexpr uint32_t kIdxDim = 128;
constexpr uint32_t kIdxTopK = 8;
constexpr uint32_t kGdpHeads = 4;
constexpr uint32_t kGdpDim = 32;
constexpr uint32_t kGdpVDim = 32;
constexpr uint32_t kGdpR = 3;
constexpr uint32_t kGdpInner = kGdpHeads * kGdpVDim;
constexpr uint32_t kGdpChannels = kGdpHeads * (kGdpDim + kGdpR * (kGdpDim + kGdpVDim));

// Local minimal GGUF builder extending GgufBuilder's pattern with raw MXFP4 tensor support
// (keeps engine/src/poly/regression_fixture.hpp untouched for zero-conflict with Track 1).
class LocalGgufBuilder {
public:
    void add_u32(const std::string& k, uint32_t v) { kv_.push_back({k, 4u, bytes_of(v)}); }
    void add_f32(const std::string& k, float v)    { kv_.push_back({k, 6u, bytes_of(v)}); }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b;
        put_str(b, v);
        kv_.push_back({k, 8u, std::move(b)});
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& v) {
        std::vector<uint8_t> b;
        put_u32(b, 4u);
        put_u64(b, (uint64_t) v.size());
        for (uint32_t x : v) put_u32(b, x);
        kv_.push_back({k, 9u, std::move(b)});
    }
    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, float fill = 0.0f) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        std::vector<float> vals((size_t) elems, fill);
        add_f32_tensor_data(name, std::move(dims), vals);
    }
    void add_f32_tensor_data(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        tensors_.push_back({name, std::move(dims), 0u, std::move(raw)});
    }
    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t seed = 0) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t nblk = (size_t) (elems / 32u);
        std::vector<uint8_t> raw(nblk * 34u, 0);
        uint32_t s = seed;
        const uint16_t sc_f16 = 0x1819u;
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = raw.data() + b * 34u;
            std::memcpy(blk, &sc_f16, 2);
            for (int j = 0; j < 32; ++j) {
                s = s * 1664525u + 1013904223u;
                blk[2 + j] = (uint8_t) (int8_t) ((int) ((s >> 24) % 61u) - 30);
            }
        }
        tensors_.push_back({name, std::move(dims), 8u, std::move(raw)});
    }
    void add_raw_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t ggml_type,
                        std::vector<uint8_t> raw) {
        tensors_.push_back({name, std::move(dims), ggml_type, std::move(raw)});
    }
    void write(const fs::path& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_u32(hdr, 3u);
        put_u64(hdr, (uint64_t) tensors_.size());
        put_u64(hdr, (uint64_t) kv_.size());
        for (const auto& kv : kv_) {
            put_str(hdr, kv.key);
            put_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0;
        for (const auto& t : tensors_) {
            put_str(hdr, t.name);
            put_u32(hdr, (uint32_t) t.dims.size());
            for (uint64_t d : t.dims) put_u64(hdr, d);
            put_u32(hdr, t.type);
            put_u64(hdr, off);
            off += align32((uint64_t) t.data.size());
        }
        const size_t data_off = (size_t) align32((uint64_t) hdr.size());
        hdr.resize(data_off, 0);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        static const std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors_) {
            out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
            if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing synthetic GGUF: " + path.string());
    }
private:
    struct Kv { std::string key; uint32_t type; std::vector<uint8_t> val; };
    struct Tensor { std::string name; std::vector<uint64_t> dims; uint32_t type; std::vector<uint8_t> data; };
    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;
    static uint64_t align32(uint64_t x) { return (x + 31u) & ~uint64_t(31u); }
    template <class T> static std::vector<uint8_t> bytes_of(T v) {
        std::vector<uint8_t> b(sizeof(T)); std::memcpy(b.data(), &v, sizeof(T)); return b;
    }
    static void put_u32(std::vector<uint8_t>& b, uint32_t v) { auto x = bytes_of(v); b.insert(b.end(), x.begin(), x.end()); }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) { auto x = bytes_of(v); b.insert(b.end(), x.begin(), x.end()); }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) { put_u64(b, (uint64_t) s.size()); b.insert(b.end(), s.begin(), s.end()); }
};

void add_attn_tensors(LocalGgufBuilder& b, uint32_t il, uint32_t seed) {
    const std::string p = "blk." + std::to_string(il) + ".";
    b.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, kHeadAttn * kHeadDim}, seed + 1);
    b.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKvAttn * kHeadDim}, seed + 2);
    b.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKvAttn * kHeadDim}, seed + 3);
    b.add_q8_0_tensor(p + "attn_output.weight", {kHeadAttn * kHeadDim, kEmbd}, seed + 4);
    b.add_q8_0_tensor(p + "indexer.attn_k.weight", {kEmbd, kIdxDim}, seed + 5);
    b.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
    b.add_f32_tensor(p + "indexer.k_norm.bias", {kIdxDim}, 0.0f);
    b.add_q8_0_tensor(p + "indexer.attn_q_b.weight", {kEmbd, kIdxHeads * kIdxDim}, seed + 6);
    b.add_q8_0_tensor(p + "indexer.proj.weight", {kEmbd, kIdxHeads}, seed + 7);
    b.add_f32_tensor(p + "indexer.q_norm.weight", {kEmbd}, 1.0f);
    b.add_f32_tensor(p + "indexer.q_norm.bias", {kEmbd}, 0.0f);
}

void add_moe_tensors(LocalGgufBuilder& b, uint32_t il, bool is_draft, bool mxfp4_exps, uint32_t seed) {
    const std::string p = "blk." + std::to_string(il) + ".";
    b.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
    if (!is_draft) {
        b.add_f32_tensor_data(p + "hc_ffn_read.weight", {3}, {0.5f, 0.3f, 0.2f});
        b.add_f32_tensor_data(p + "hc_ffn_write.weight", {3}, {0.4f, 0.3f, 0.3f});
        b.add_f32_tensor_data(p + "hc_ffn_mix.weight", {3, 3},
                              {0.8f, 0.1f, 0.1f, 0.1f, 0.8f, 0.1f, 0.1f, 0.1f, 0.8f});
        b.add_f32_tensor_data(p + "hc_moe_read.weight", {3}, {0.3f, 0.4f, 0.3f});
    }
    b.add_f32_tensor(p + "ffn_pre_exp_norm.weight", {kEmbd}, 1.0f);
    b.add_f32_tensor(p + "ffn_routed_norm.weight", {kLatent}, 1.0f);
    b.add_q8_0_tensor(p + "ffn_latent_down.weight", {kEmbd, kLatent}, seed + 10);
    b.add_q8_0_tensor(p + "ffn_latent_up.weight", {kLatent, kEmbd}, seed + 11);
    b.add_f32_tensor_data(p + "ffn_gate_inp.weight", {kEmbd, kExp}, make_f32(kEmbd * kExp, seed + 12, 0.25f));
    b.add_f32_tensor_data(p + "exp_probs_b.bias", {kExp}, make_f32(kExp, seed + 13, 0.05f));
    b.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfShexp}, seed + 14);
    b.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfShexp, kEmbd}, seed + 15);
    if (mxfp4_exps) {
        b.add_raw_tensor(p + "ffn_up_exps.weight", {kLatent, kFfExp, kExp}, 39u,
                         make_mxfp4_bytes(size_t(kLatent) * kFfExp * kExp, seed + 16));
        b.add_raw_tensor(p + "ffn_down_exps.weight", {kFfExp, kLatent, kExp}, 39u,
                         make_mxfp4_bytes(size_t(kFfExp) * kLatent * kExp, seed + 17));
    } else {
        b.add_q8_0_tensor(p + "ffn_up_exps.weight", {kLatent, kFfExp, kExp}, seed + 16);
        b.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kLatent, kExp}, seed + 17);
    }
}

void write_synthetic_nemochonk(const fs::path& model_path, const fs::path& draft_path, bool mxfp4_exps) {
    LocalGgufBuilder m;
    m.add_str("general.architecture", "nemochonk");
    m.add_u32("nemochonk.block_count", kLayers);
    m.add_u32("nemochonk.embedding_length", kEmbd);
    m.add_u32("nemochonk.vocab_size", kVocab);
    m.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
    m.add_str("nemochonk.router_bias_space", "score");
    m.add_u32("nemochonk.hyper_connection.count", 3u);
    m.add_u32("nemochonk.expert_gating_func", 2u);
    m.add_u32("nemochonk.expert_shared_count", 1u);
    m.add_u32("nemochonk.moe_latent_size", kLatent);
    m.add_f32("nemochonk.expert_weights_scale", 3.16f);
    m.add_u32("nemochonk.expert_weights_norm", 1u);
    m.add_u32("nemochonk.expert_count", kExp);
    m.add_u32("nemochonk.expert_used_count", kUsed);
    m.add_u32("nemochonk.expert_shared_feed_forward_length", kFfShexp);
    m.add_u32_arr("nemochonk.feed_forward_length", {kFfDense, 0u, 0u, 0u});
    m.add_u32_arr("nemochonk.expert_feed_forward_length", {0u, kFfExp, kFfExp, 0u});
    m.add_u32("nemochonk.attention.head_count", kHeadAttn);
    m.add_u32_arr("nemochonk.attention.head_count_kv", {0u, 0u, kKvAttn, 0u});
    m.add_u32("nemochonk.attention.key_length", kHeadDim);
    m.add_u32("nemochonk.attention.value_length", kHeadDim);
    m.add_u32("nemochonk.attention.indexer.head_count", kIdxHeads);
    m.add_u32("nemochonk.attention.indexer.key_length", kIdxDim);
    m.add_u32("nemochonk.attention.indexer.top_k", kIdxTopK);
    m.add_u32("nemochonk.ssm.group_count", kGdpHeads);
    m.add_u32("nemochonk.ssm.state_size", kGdpDim);
    m.add_u32("nemochonk.ssm.time_step_rank", kGdpHeads);
    m.add_u32("nemochonk.ssm.inner_size", kGdpInner);
    m.add_u32("nemochonk.ssm.conv_kernel", 4u);

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 101);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, 102);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor_data("hc_head_read.weight", {3}, {0.4f, 0.3f, 0.3f});

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t sd = 1000u + il * 100u;
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor_data(p + "hc_attn_read.weight", {3}, {0.5f, 0.3f, 0.2f});
        m.add_f32_tensor_data(p + "hc_attn_write.weight", {3}, {0.3f, 0.4f, 0.3f});
        m.add_f32_tensor_data(p + "hc_attn_mix.weight", {3, 3},
                              {0.8f, 0.1f, 0.1f, 0.1f, 0.8f, 0.1f, 0.1f, 0.1f, 0.8f});
        if (il == 2) {
            add_attn_tensors(m, il, sd);
        } else {
            const uint64_t hd = kGdpHeads * kGdpDim;
            const uint64_t hv = kGdpHeads * kGdpVDim;
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, hd}, sd + 1);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kGdpR * hd}, sd + 2);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kGdpR * hv}, sd + 3);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, hv}, sd + 4);
            m.add_q8_0_tensor(p + "attn_output.weight", {hv, kEmbd}, sd + 5);
            m.add_f32_tensor_data(p + "ssm_conv1d.weight", {4, kGdpChannels},
                                  make_f32(4 * kGdpChannels, sd + 6, 0.15f, 0.05f));
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kGdpHeads}, sd + 7);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kGdpHeads * kGdpR}, sd + 8);
            m.add_f32_tensor_data(p + "ssm_a.weight", {kGdpHeads}, {-0.5f, -0.7f, -0.9f, -1.1f});
            m.add_f32_tensor_data(p + "ssm_dt.bias", {kGdpHeads}, {0.1f, 0.2f, 0.15f, 0.05f});
            m.add_f32_tensor(p + "ssm_norm.weight", {hv}, 1.0f);
        }
        if (il == 0) {
            m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor_data(p + "hc_ffn_read.weight", {3}, {0.5f, 0.3f, 0.2f});
            m.add_f32_tensor_data(p + "hc_ffn_write.weight", {3}, {0.4f, 0.3f, 0.3f});
            m.add_f32_tensor_data(p + "hc_ffn_mix.weight", {3, 3},
                                  {0.8f, 0.1f, 0.1f, 0.1f, 0.8f, 0.1f, 0.1f, 0.1f, 0.8f});
            m.add_q8_0_tensor(p + "ffn_up.weight", {kEmbd, kFfDense}, sd + 20);
            m.add_q8_0_tensor(p + "ffn_down.weight", {kFfDense, kEmbd}, sd + 21);
        } else if (il == 1 || il == 2) {
            add_moe_tensors(m, il, false, mxfp4_exps, sd);
        }
    }
    m.write(model_path);

    if (!draft_path.empty()) {
        LocalGgufBuilder d;
        d.add_str("general.architecture", "nemochonk");
        const std::string dp = "blk." + std::to_string(kLayers) + ".";
        d.add_q8_0_tensor(dp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, 5001);
        d.add_f32_tensor(dp + "nextn.enorm.weight", {kEmbd}, 1.0f);
        d.add_f32_tensor(dp + "nextn.hnorm.weight", {kEmbd}, 1.0f);
        d.add_f32_tensor(dp + "nextn.shared_head_norm.weight", {kEmbd}, 1.0f);
        d.add_f32_tensor(dp + "attn_norm.weight", {kEmbd}, 1.0f);
        add_attn_tensors(d, kLayers, 5100);
        add_moe_tensors(d, kLayers, true, mxfp4_exps, 5200);
        d.write(draft_path);
    }
}

Options base_opts(const fs::path& model_path) {
    Options o;
    o.model = model_path.string();
    o.max_context = 512;
    o.prompt_batch = 128;
    o.kv_grow = false;
    o.graphs = true;
    o.freeze_experts = true;
    o.expert_swaps = 0;
    o.threads = 4;
    o.window = 4;
    return o;
}

void test_e2e_splits_and_graphs(const fs::path& model_path, const fs::path& draft_path, const char* label) {
    const std::vector<int32_t> prompt12 = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45};
    std::vector<int32_t> prompt45(45);
    for (int i = 0; i < 45; ++i) prompt45[(size_t) i] = (i * 5 + 1) % (int) kVocab;
    std::vector<int32_t> prompt68(68);
    for (int i = 0; i < 68; ++i) prompt68[(size_t) i] = (i * 7 + 3) % (int) kVocab;

    std::vector<float> ref_seq(kVocab), ref_nogr(kVocab), ref_batch12(kVocab), ref_p45(kVocab), ref_p68(kVocab);
    int32_t ref_tok12 = -1, ref_tok45 = -1, ref_tok68 = -1;

    // 1. All-GPU with Metal Full-Graph ON vs OFF
    {
        Options o = base_opts(model_path);
        o.graphs = false;
        auto e = Engine::open(o);
        CHECK(NemochonkTestAccess::all_layers_cleared_base_moe(*e), "L.moe cleared");
        CHECK(NemochonkTestAccess::custom_moe_in_head(*e), "custom_moe_in_head");
        for (size_t i = 0; i < prompt12.size(); ++i)
            e->eval(&prompt12[i], 1, i + 1 == prompt12.size());
        std::memcpy(ref_nogr.data(), e->logits(), kVocab * sizeof(float));
        ref_tok12 = most_likely(ref_nogr.data(), kVocab);
    }
    {
        Options o = base_opts(model_path);
        o.graphs = true;
        auto e = Engine::open(o);
        const int cached_full = NemochonkTestAccess::cached_experts(*e);
        CHECK(cached_full == (int) (2 * kExp), "all 64 experts cached");

        for (size_t i = 0; i < prompt12.size(); ++i)
            e->eval(&prompt12[i], 1, i + 1 == prompt12.size());
        std::memcpy(ref_seq.data(), e->logits(), kVocab * sizeof(float));
        const float d_gr = max_abs_diff(ref_nogr.data(), ref_seq.data(), kVocab);
        CHECK(d_gr < 1e-4f && most_likely(ref_seq.data(), kVocab) == ref_tok12,
              "Metal Full-Graph ON matches OFF across dense->sparse boundary");

        e->reset();
        e->eval(prompt12.data(), (int) prompt12.size(), true);
        std::memcpy(ref_batch12.data(), e->logits(), kVocab * sizeof(float));
        const float d12 = max_abs_diff(ref_seq.data(), ref_batch12.data(), kVocab);
        CHECK(d12 < 5e-3f && most_likely(ref_batch12.data(), kVocab) == ref_tok12,
              "n=12 batched eval matches 1-by-1 decode");

        e->reset();
        e->eval(prompt45.data(), (int) prompt45.size(), true);
        std::memcpy(ref_p45.data(), e->logits(), kVocab * sizeof(float));
        ref_tok45 = most_likely(ref_p45.data(), kVocab);

        e->reset();
        e->eval(prompt68.data(), (int) prompt68.size(), true);
        std::memcpy(ref_p68.data(), e->logits(), kVocab * sizeof(float));
        ref_tok68 = most_likely(ref_p68.data(), kVocab);

        // resize_cache() shrink + restore
        e->resize_cache(256);
        e->resize_cache(-1);
        CHECK(NemochonkTestAccess::cached_experts(*e) == cached_full, "resize_cache preserves L.moe_cache");
        e->reset();
        e->eval(prompt12.data(), (int) prompt12.size(), true);
        CHECK(max_abs_diff(ref_batch12.data(), e->logits(), kVocab) < 1e-4f, "post-resize_cache parity");
    }

    // 2. All-CPU split (STRATA_GPU_EXPERTS=0) matches all-GPU reference!
    // Note: CPU experts quantize activations to 8-bit Q8_0 before dot products while Metal MXFP4 kernels
    // keep full FP32 activations (higher precision); allow 5e-2f logit tolerance while requiring exact argmax!
    {
        ScopedEnv no_gpu("STRATA_GPU_EXPERTS", "0");
        Options o = base_opts(model_path);
        auto e = Engine::open(o);
        CHECK(NemochonkTestAccess::cached_experts(*e) == 0, "0 cached experts");
        e->eval(prompt12.data(), (int) prompt12.size(), true);
        const float d_cpu12 = max_abs_diff(ref_seq.data(), e->logits(), kVocab);
        CHECK(d_cpu12 < 5e-2f && most_likely(e->logits(), kVocab) == ref_tok12,
              "all-CPU n=12 matches all-GPU reference");

        e->reset();
        e->eval(prompt45.data(), (int) prompt45.size(), true);
        const float d_cpu45 = max_abs_diff(ref_p45.data(), e->logits(), kVocab);
        CHECK(d_cpu45 < 5e-2f && most_likely(e->logits(), kVocab) == ref_tok45,
              "all-CPU n=45 matches all-GPU reference");

        e->reset();
        e->eval(prompt68.data(), (int) prompt68.size(), true);
        const float d_cpu68 = max_abs_diff(ref_p68.data(), e->logits(), kVocab);
        CHECK(d_cpu68 < 5e-2f && most_likely(e->logits(), kVocab) == ref_tok68,
              "all-CPU n=68 matches all-GPU reference");
    }

    // 3. Mixed GPU+CPU split with draft block
    if (!draft_path.empty()) {
        ScopedEnv half_gpu("STRATA_GPU_EXPERTS", "20");
        Options o = base_opts(model_path);
        o.draft_model = draft_path.string();
        auto e = Engine::open(o);
        CHECK(NemochonkTestAccess::draft_has_moe(*e), "draft_has_moe");
        const int nc = NemochonkTestAccess::cached_experts(*e);
        CHECK(nc > 0 && nc < (int) (3 * kExp), "mixed split caches partial experts");
        e->eval(prompt12.data(), (int) prompt12.size(), true);
        const float d_mix = max_abs_diff(ref_seq.data(), e->logits(), kVocab);
        CHECK(d_mix < 5e-2f && most_likely(e->logits(), kVocab) == ref_tok12, "mixed GPU+CPU matches all-GPU");
        CHECK(e->stats().gpu_experts > 0 && e->stats().cpu_experts > 0, "both GPU and CPU experts used");
    }
    std::printf("PASS: E2E [%s] all-GPU/all-CPU/mixed, Full-Graph ON/OFF, n=1/12/45/68, resize_cache\n", label);
}

void test_mtp_window_burst_and_kv(const fs::path& model_path, const fs::path& draft_path) {
    const std::vector<int32_t> prompt = {2, 6, 10, 14, 18, 22, 26, 30, 34, 38};
    constexpr int kGen = 12;

    std::vector<int32_t> plain_toks;
    {
        Options o = base_opts(model_path);
        o.draft = false;
        o.window = 1;
        auto e = Engine::open(o);
        e->eval(prompt.data(), (int) prompt.size(), true);
        int32_t tok = most_likely(e->logits(), kVocab);
        plain_toks.push_back(tok);
        for (int s = 1; s < kGen; ++s) {
            e->eval(&tok, 1, true);
            tok = most_likely(e->logits(), kVocab);
            plain_toks.push_back(tok);
        }
    }

    // MTP-3 window()/keep() rollback (0 accept, partial accept, full accept) + live draft_step()
    {
        Options o = base_opts(model_path);
        o.draft = true;
        o.window = 4;
        o.draft_model = draft_path.string();
        auto e = Engine::open(o);
        CHECK(e->drafts(), "MTP draft active");
        e->eval(prompt.data(), (int) prompt.size(), true);
        std::vector<int32_t> spec_toks;
        int32_t cur = most_likely(e->logits(), kVocab);
        spec_toks.push_back(cur);

        // Deliberate 0-accept window (wrong guesses)
        {
            int32_t w[4] = {cur, (cur + 7) % (int) kVocab, (cur + 13) % (int) kVocab, (cur + 19) % (int) kVocab};
            e->window(w, 4);
            int32_t next0 = most_likely(e->logits_of(0), kVocab);
            CHECK(next0 == plain_toks[1], "0-accept window next0 matches plain");
            e->keep(1);
            cur = next0;
            spec_toks.push_back(cur);
        }
        // Deliberate partial-accept window (2 right, 2 wrong)
        {
            int32_t w[4] = {cur, plain_toks[2], (plain_toks[3] + 11) % (int) kVocab, 0};
            e->window(w, 4);
            CHECK(most_likely(e->logits_of(0), kVocab) == plain_toks[2], "partial-accept row 0 matches");
            CHECK(most_likely(e->logits_of(1), kVocab) == plain_toks[3], "partial-accept row 1 matches");
            e->keep(2);
            spec_toks.push_back(plain_toks[2]);
            cur = plain_toks[3];
            spec_toks.push_back(cur);
        }
        // Live draft_step() + full-graph window(4) loop to kGen
        while ((int) spec_toks.size() < kGen) {
            int32_t w[4];
            w[0] = cur;
            int32_t g = cur;
            for (int d = 0; d < 3; ++d) {
                float p = 0.0f;
                g = e->draft(g, d, &p);
                CHECK(g >= 0 && g < (int) kVocab && std::isfinite(p), "draft_step valid token & prob");
                w[d + 1] = g;
            }
            e->window(w, 4);
            int accepted = 1;
            int32_t next = most_likely(e->logits_of(0), kVocab);
            while (accepted < 4 && w[accepted] == next) {
                if ((int) spec_toks.size() + accepted >= kGen) break;
                next = most_likely(e->logits_of(accepted), kVocab);
                ++accepted;
            }
            e->keep(accepted);
            for (int a = 1; a < accepted && (int) spec_toks.size() < kGen; ++a) spec_toks.push_back(w[a]);
            if ((int) spec_toks.size() < kGen) {
                spec_toks.push_back(next);
                cur = next;
            }
        }
        CHECK(spec_toks == plain_toks, "MTP-3 + rollback T=0 matches plain decode token-for-token");
    }

    // Explicit fallback test: STRATA_METAL_NEMO_MTP_CHAIN=0 (metal_draft_step path) ALSO matches plain T=0!
    {
        ScopedEnv no_chain("STRATA_METAL_NEMO_MTP_CHAIN", "0");
        Options o = base_opts(model_path);
        o.draft = true;
        o.window = 4;
        o.draft_model = draft_path.string();
        auto e = Engine::open(o);
        e->eval(prompt.data(), (int) prompt.size(), true);
        std::vector<int32_t> spec_toks;
        int32_t cur = most_likely(e->logits(), kVocab);
        spec_toks.push_back(cur);
        while ((int) spec_toks.size() < kGen) {
            int32_t w[4];
            w[0] = cur;
            int32_t g = cur;
            for (int d = 0; d < 3; ++d) {
                float p = 0.0f;
                g = e->draft(g, d, &p);
                CHECK(g >= 0 && g < (int) kVocab && std::isfinite(p), "draft_step fallback valid token & prob");
                w[d + 1] = g;
            }
            e->window(w, 4);
            int accepted = 1;
            int32_t next = most_likely(e->logits_of(0), kVocab);
            while (accepted < 4 && w[accepted] == next) {
                if ((int) spec_toks.size() + accepted >= kGen) break;
                next = most_likely(e->logits_of(accepted), kVocab);
                ++accepted;
            }
            e->keep(accepted);
            for (int a = 1; a < accepted && (int) spec_toks.size() < kGen; ++a) spec_toks.push_back(w[a]);
            if ((int) spec_toks.size() < kGen) {
                spec_toks.push_back(next);
                cur = next;
            }
        }
        CHECK(spec_toks == plain_toks, "MTP-3 fallback (CHAIN=0) T=0 matches plain decode token-for-token");
    }

    // burst_window() (LOOK) + burst_keep() partial rollback matches plain decode
    {
        Options o = base_opts(model_path);
        o.draft = false;
        o.window = 4;
        auto e = Engine::open(o);
        e->eval(prompt.data(), (int) prompt.size(), true);
        int32_t cur = most_likely(e->logits(), kVocab);
        CHECK(cur == plain_toks[0], "burst start matches");
        int32_t bw[6] = {cur, plain_toks[1], plain_toks[2], (plain_toks[3] + 5) % (int) kVocab, 0, 1};
        e->burst_window(bw, 6, false, [&](int off, int cnt) {
            for (int i = 0; i < cnt; ++i) {
                if (off + i == 0) CHECK(most_likely(e->logits_of(i), kVocab) == plain_toks[1], "burst row 0");
                if (off + i == 1) CHECK(most_likely(e->logits_of(i), kVocab) == plain_toks[2], "burst row 1");
                if (off + i == 2) CHECK(most_likely(e->logits_of(i), kVocab) == plain_toks[3], "burst row 2");
            }
            return true;
        });
        e->burst_keep(3);
        int32_t t3 = plain_toks[3];
        e->eval(&t3, 1, true);
        CHECK(most_likely(e->logits(), kVocab) == plain_toks[4], "post-burst_keep decode matches plain");
    }

    // --kv q8_0 + save_card_rows / load_card_rows + save_state / load_state round-trip
    {
        Options o = base_opts(model_path);
        o.kv_format = KvFmt::kQ8_0;
        o.draft = false;
        auto e = Engine::open(o);
        e->eval(prompt.data(), (int) prompt.size(), true);
        std::vector<uint8_t> saved_rows(prompt.size() * e->row_bytes());
        std::vector<uint8_t> saved_state(e->state_bytes());
        e->save_rows(0, (int64_t) prompt.size(), saved_rows.data());
        e->save_state(saved_state.data());
        int32_t next_tok = most_likely(e->logits(), kVocab);
        e->eval(&next_tok, 1, true);
        std::vector<float> ref_after(e->logits(), e->logits() + kVocab);

        e->reset();
        e->load_rows(saved_rows.data(), 0, (int64_t) prompt.size(), 0, (int64_t) prompt.size());
        e->load_state(saved_state.data(), (int64_t) prompt.size());
        e->eval(&next_tok, 1, true);
        CHECK(max_abs_diff(ref_after.data(), e->logits(), kVocab) < 1e-4f,
              "--kv q8_0 save/load rows + state round-trip exact");
    }

    std::printf("PASS: MTP-3 rollback + draft_step T=0 parity, LOOK burst_window, --kv q8_0 save/load\n");
}

void test_mtp_eh_and_dual_rms_norm_parity() {
    constexpr int kN = 512;
    constexpr float kEps = 1e-6f;
    std::vector<float> emb(kN), hid(kN), enw(kN), hnw(kN), x(kN), nwa(kN), nwb(kN);
    uint32_t rng = 0x13572468u;
    auto rnd = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
    };
    for (int i = 0; i < kN; ++i) {
        emb[i] = rnd() * 1.5f;
        hid[i] = rnd() * 2.0f;
        enw[i] = 0.7f + 0.6f * std::fabs(rnd());
        hnw[i] = 0.7f + 0.6f * std::fabs(rnd());
        x[i]   = rnd() * 1.8f;
        nwa[i] = 0.5f + 0.8f * std::fabs(rnd());
        nwb[i] = 0.5f + 0.8f * std::fabs(rnd());
    }

    auto ref_rms = [&](const std::vector<float>& v, const std::vector<float>& w) {
        double ss = 0.0;
        for (float f : v) ss += double(f) * double(f);
        const float sc = 1.0f / std::sqrt(float(ss / double(v.size())) + kEps);
        std::vector<float> out(v.size());
        for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] * sc * w[i];
        return out;
    };
    const auto ref_e = ref_rms(emb, enw);
    const auto ref_h = ref_rms(hid, hnw);
    const auto ref_a = ref_rms(x, nwa);
    const auto ref_b = ref_rms(x, nwb);

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    float *d_emb = nullptr, *d_hid = nullptr, *d_enw = nullptr, *d_hnw = nullptr, *d_out = nullptr;
    float *d_x = nullptr, *d_nwa = nullptr, *d_nwb = nullptr, *d_oa = nullptr, *d_ob = nullptr;
    uint16_t *d_outh = nullptr, *d_oah = nullptr, *d_obh = nullptr;
    cudaMalloc(&d_emb, kN * sizeof(float));
    cudaMalloc(&d_hid, kN * sizeof(float));
    cudaMalloc(&d_enw, kN * sizeof(float));
    cudaMalloc(&d_hnw, kN * sizeof(float));
    cudaMalloc(&d_out, 2 * kN * sizeof(float));
    cudaMalloc(&d_outh, 2 * kN * sizeof(uint16_t));
    cudaMalloc(&d_x, kN * sizeof(float));
    cudaMalloc(&d_nwa, kN * sizeof(float));
    cudaMalloc(&d_nwb, kN * sizeof(float));
    cudaMalloc(&d_oa, kN * sizeof(float));
    cudaMalloc(&d_ob, kN * sizeof(float));
    cudaMalloc(&d_oah, kN * sizeof(uint16_t));
    cudaMalloc(&d_obh, kN * sizeof(uint16_t));

    cudaMemcpy(d_emb, emb.data(), kN * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hid, hid.data(), kN * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_enw, enw.data(), kN * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hnw, hnw.data(), kN * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), kN * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nwa, nwa.data(), kN * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nwb, nwb.data(), kN * sizeof(float), cudaMemcpyHostToDevice);

    nemochonk_metal::mtp_eh_concat(d_emb, d_hid, d_enw, d_hnw, d_out, d_outh, nullptr, kN, 1, kEps, st);
    nemochonk_metal::dual_rms_norm(d_x, d_nwa, d_nwb, d_oa, d_oah, nullptr, d_ob, d_obh, nullptr, kN, 1, kEps, st);
    cudaStreamSynchronize(st);

    std::vector<float> got_eh(2 * kN), got_a(kN), got_b(kN);
    cudaMemcpy(got_eh.data(), d_out, 2 * kN * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_a.data(), d_oa, kN * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_b.data(), d_ob, kN * sizeof(float), cudaMemcpyDeviceToHost);

    CHECK(max_abs_diff(ref_e.data(), got_eh.data(), kN) < 1e-5f, "mtp_eh_concat emb half exact");
    CHECK(max_abs_diff(ref_h.data(), got_eh.data() + kN, kN) < 1e-5f, "mtp_eh_concat hid half exact");
    CHECK(max_abs_diff(ref_a.data(), got_a.data(), kN) < 1e-5f, "dual_rms_norm branch A exact");
    CHECK(max_abs_diff(ref_b.data(), got_b.data(), kN) < 1e-5f, "dual_rms_norm branch B exact");

    cudaFree(d_emb); cudaFree(d_hid); cudaFree(d_enw); cudaFree(d_hnw); cudaFree(d_out); cudaFree(d_outh);
    cudaFree(d_x); cudaFree(d_nwa); cudaFree(d_nwb); cudaFree(d_oa); cudaFree(d_ob); cudaFree(d_oah); cudaFree(d_obh);
    cudaStreamDestroy(st);
    std::printf("PASS: mtp_eh_concat & dual_rms_norm exact parity\n");
}

void test_head_screen_2bit_exact_parity() {
    constexpr int kIn = 512;
    constexpr int kOut = 4096;
    constexpr int kNb = kIn / 32;
    const size_t q8_bytes = (size_t) kOut * (size_t) kNb * 34u;
    std::vector<uint8_t> h_q8(q8_bytes);
    std::vector<float> h_ref_w((size_t) kOut * (size_t) kIn);

    uint32_t rng = 0xCAFEBABEu;
    auto rnd = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
    };
    auto f32_to_f16 = [](float v) -> uint16_t {
        uint32_t b;
        std::memcpy(&b, &v, 4);
        const uint32_t sign = (b >> 16) & 0x8000u;
        int exp = int((b >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = b & 0x7FFFFFu;
        if (exp <= 0) return uint16_t(sign);
        if (exp >= 31) return uint16_t(sign | 0x7C00u);
        return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
    };
    auto f16_to_f32 = [](uint16_t h) -> float {
        const uint32_t s = (uint32_t(h & 0x8000u)) << 16;
        const uint32_t e = (h >> 10) & 0x1Fu;
        const uint32_t m = h & 0x3FFu;
        if (e == 0) return 0.0f;
        const uint32_t f = s | ((e + 112u) << 23) | (m << 13);
        float out;
        std::memcpy(&out, &f, 4);
        return out;
    };

    for (int r = 0; r < kOut; ++r) {
        for (int b = 0; b < kNb; ++b) {
            uint8_t* blk = h_q8.data() + ((size_t) r * (size_t) kNb + (size_t) b) * 34u;
            const uint16_t dh = f32_to_f16(0.01f + 0.02f * std::fabs(rnd()));
            const float df = f16_to_f32(dh);
            std::memcpy(blk, &dh, 2);
            for (int l = 0; l < 32; ++l) {
                const int8_t q = (int8_t) std::clamp((int) std::lround(rnd() * 80.0f), -127, 127);
                blk[2 + l] = (uint8_t) q;
                h_ref_w[(size_t) r * (size_t) kIn + (size_t) (b * 32 + l)] = float(q) * df;
            }
        }
    }

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    void *d_head_raw = nullptr, *d_head_k8 = nullptr;
    void *d_scr_raw = nullptr, *d_scr_k8 = nullptr;
    void *d_cand = nullptr, *d_part = nullptr;
    float* d_x = nullptr;
    int32_t* d_tok = nullptr;
    Likeliest* d_blk = nullptr;
    cudaMalloc(&d_head_raw, q8_bytes);
    cudaMalloc(&d_head_k8, q8_bytes);
    cudaMalloc(&d_scr_raw, nemochonk_metal::head_screen_bytes(kIn, kOut));
    cudaMalloc(&d_scr_k8, nemochonk_metal::head_screen_bytes(kIn, kOut));
    cudaMalloc(&d_cand, nemochonk_metal::head_screen_cand_bytes(kOut));
    cudaMalloc(&d_part, nemochonk_metal::head_screen_part_bytes(kOut));
    cudaMalloc(&d_x, kIn * sizeof(float));
    cudaMalloc(&d_tok, sizeof(int32_t));
    cudaMalloc(&d_blk, sizeof(Likeliest));

    cudaMemcpy(d_head_raw, h_q8.data(), q8_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_head_k8, h_q8.data(), q8_bytes, cudaMemcpyHostToDevice);
    repack_q8_0_to_k8_inplace_gpu(d_head_k8, kIn, kOut, st);
    nemochonk_metal::pack_head_2bit_q8(d_head_raw, d_scr_raw, kIn, kOut, false, st);
    nemochonk_metal::pack_head_2bit_q8(d_head_k8, d_scr_k8, kIn, kOut, true, st);
    cudaStreamSynchronize(st);

    // Test 8 queries: 6 peaked vectors (exact row matches!), 1 near-tie, 1 flat zero/tiny vector (triggers total > 64 truncation!)
    for (int qi = 0; qi < 8; ++qi) {
        std::vector<float> hx(kIn);
        if (qi < 6) {
            const int target = (qi * 677 + 131) % kOut;
            for (int c = 0; c < kIn; ++c) {
                hx[c] = h_ref_w[(size_t) target * (size_t) kIn + (size_t) c] * 0.25f + rnd() * 0.05f;
            }
        } else if (qi == 6) {
            const int t0 = 555, t1 = 2345;
            for (int c = 0; c < kIn; ++c) {
                hx[c] = 0.14f * h_ref_w[(size_t) t0 * (size_t) kIn + (size_t) c]
                      + 0.138f * h_ref_w[(size_t) t1 * (size_t) kIn + (size_t) c];
            }
        } else {
            for (int c = 0; c < kIn; ++c) hx[c] = rnd() * 0.001f;
        }
        const float hscale = (qi == 3) ? 1.25f : 1.0f;

        // Exact CPU argmax & softmax over all kOut rows
        std::vector<float> logits(kOut);
        float max_l = -INFINITY;
        int best_r = 0;
        for (int r = 0; r < kOut; ++r) {
            double s = 0.0;
            for (int c = 0; c < kIn; ++c) s += double(h_ref_w[(size_t) r * (size_t) kIn + (size_t) c]) * double(hx[c]);
            const float v = float(s) * hscale;
            logits[r] = v;
            if (v > max_l) { max_l = v; best_r = r; }
        }
        double esum = 0.0;
        for (int r = 0; r < kOut; ++r) {
            if (logits[r] > max_l - 20.0f) esum += std::exp(double(logits[r] - max_l));
        }
        const float exact_prob = float(1.0 / std::max(esum, 1.0));

        cudaMemcpy(d_x, hx.data(), kIn * sizeof(float), cudaMemcpyHostToDevice);

        for (int mode = 0; mode < 2; ++mode) {
            const bool is_k8 = (mode == 1);
            nemochonk_metal::head_screen_top1(
                is_k8 ? d_head_k8 : d_head_raw, is_k8 ? d_scr_k8 : d_scr_raw,
                d_x, d_cand, d_part, d_tok, d_blk, kIn, kOut, is_k8, hscale, st);
            cudaStreamSynchronize(st);
            int32_t got_tok = -1;
            Likeliest got_blk{-1, -1.0f};
            cudaMemcpy(&got_tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&got_blk, d_blk, sizeof(Likeliest), cudaMemcpyDeviceToHost);
            CHECK(got_tok == got_blk.token, "head_screen tok_next_out == block_out.token");
            CHECK(got_tok >= 0 && got_tok < kOut, "head_screen token in bounds");
            CHECK(std::isfinite(got_blk.prob) && got_blk.prob > 0.0f && got_blk.prob <= 1.0001f, "head_screen prob valid");
            if (qi < 7) {
                CHECK(got_tok == best_r, "head_screen exact top-1 matches full exact Q8_0 argmax");
                CHECK(std::fabs(got_blk.prob - exact_prob) < 0.08f, "head_screen full-vocab prob matches exact");
            }
        }
    }

    // Multi-row batched 2-bit shortlist (rows = 2, 3, 4, 6) against exact CPU argmax!
    {
        constexpr int kMaxR = 6;
        std::vector<float> hx_batch((size_t) kMaxR * kIn);
        std::vector<int> best_batch(kMaxR);
        std::vector<float> prob_batch(kMaxR);
        for (int b = 0; b < kMaxR; ++b) {
            const int target = (b * 521 + 77) % kOut;
            for (int c = 0; c < kIn; ++c) {
                hx_batch[(size_t) b * kIn + c] =
                    h_ref_w[(size_t) target * kIn + c] * 0.25f + rnd() * 0.05f;
            }
            std::vector<float> logits(kOut);
            float max_l = -INFINITY;
            int best_r = 0;
            for (int r = 0; r < kOut; ++r) {
                double s = 0.0;
                for (int c = 0; c < kIn; ++c)
                    s += double(h_ref_w[(size_t) r * kIn + c]) * double(hx_batch[(size_t) b * kIn + c]);
                logits[r] = float(s);
                if (logits[r] > max_l) { max_l = logits[r]; best_r = r; }
            }
            double esum = 0.0;
            for (int r = 0; r < kOut; ++r) {
                if (logits[r] > max_l - 20.0f) esum += std::exp(double(logits[r] - max_l));
            }
            best_batch[b] = best_r;
            prob_batch[b] = float(1.0 / std::max(esum, 1.0));
        }
        float* d_xb = nullptr;
        int32_t* d_tb = nullptr;
        Likeliest* d_bb = nullptr;
        cudaMalloc(&d_xb, hx_batch.size() * sizeof(float));
        cudaMalloc(&d_tb, kMaxR * sizeof(int32_t));
        cudaMalloc(&d_bb, kMaxR * sizeof(Likeliest));
        cudaMemcpy(d_xb, hx_batch.data(), hx_batch.size() * sizeof(float), cudaMemcpyHostToDevice);
        for (int nr : {2, 3, 4, 6}) {
            nemochonk_metal::head_screen_top1(
                d_head_k8, d_scr_k8, d_xb, d_cand, d_part, d_tb, d_bb,
                kIn, kOut, true, 1.0f, st, nr);
            cudaStreamSynchronize(st);
            std::vector<int32_t> got_t(nr, -1);
            std::vector<Likeliest> got_b(nr);
            cudaMemcpy(got_t.data(), d_tb, nr * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(got_b.data(), d_bb, nr * sizeof(Likeliest), cudaMemcpyDeviceToHost);
            for (int b = 0; b < nr; ++b) {
                CHECK(got_t[b] == best_batch[b], "multi-row head_screen tok matches exact argmax");
                CHECK(got_b[b].token == best_batch[b], "multi-row head_screen block.token matches");
                CHECK(std::fabs(got_b[b].prob - prob_batch[b]) < 0.08f, "multi-row head_screen prob matches");
            }
        }
        cudaFree(d_xb); cudaFree(d_tb); cudaFree(d_bb);
    }

    cudaFree(d_head_raw); cudaFree(d_head_k8); cudaFree(d_scr_raw); cudaFree(d_scr_k8);
    cudaFree(d_cand); cudaFree(d_part); cudaFree(d_x); cudaFree(d_tok); cudaFree(d_blk);
    cudaStreamDestroy(st);
    std::printf("PASS: 2-bit shortlist + exact top-64 TileQ8_0_K8 / Q8_0 head parity (rows=1,2,3,4,6)\n");
}

// ---- Wave C Unit Test A: Fused prev-layer hc3_write inside hc3_pre_norm ----
void test_hc3_fused_prev_write_parity() {
    constexpr int kEmbdTest = 512;
    constexpr int kRows = 4;
    constexpr float kEps = 1e-6f;
    const auto r_init = make_f32(size_t(kRows) * 3 * kEmbdTest, 101, 1.0f);
    const auto upd = make_f32(size_t(kRows) * kEmbdTest, 102, 0.8f);
    const auto ext = make_f32(size_t(kRows) * kEmbdTest, 103, 0.5f);
    const auto na = make_f32(kEmbdTest, 104, 0.4f, 1.0f);
    const auto nm = make_f32(kEmbdTest, 105, 0.4f, 1.0f);
    const std::vector<float> mix = {0.7f, 0.2f, 0.1f, 0.1f, 0.8f, 0.1f, 0.2f, 0.1f, 0.7f};
    const std::vector<float> ww  = {0.4f, 0.35f, 0.25f};
    const std::vector<float> wa  = {0.5f, 0.3f, 0.2f};
    const std::vector<float> wm  = {0.2f, 0.5f, 0.3f};

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    float *d_r1 = nullptr, *d_r2 = nullptr, *d_upd = nullptr, *d_ext = nullptr;
    float *d_mix = nullptr, *d_ww = nullptr, *d_wa = nullptr, *d_wm = nullptr, *d_na = nullptr, *d_nm = nullptr;
    float *d_xn1 = nullptr, *d_xn2 = nullptr, *d_xs1 = nullptr, *d_xs2 = nullptr;
    cudaMalloc(&d_r1, r_init.size() * sizeof(float));
    cudaMalloc(&d_r2, r_init.size() * sizeof(float));
    cudaMalloc(&d_upd, upd.size() * sizeof(float));
    cudaMalloc(&d_ext, ext.size() * sizeof(float));
    cudaMalloc(&d_mix, mix.size() * sizeof(float));
    cudaMalloc(&d_ww, ww.size() * sizeof(float));
    cudaMalloc(&d_wa, wa.size() * sizeof(float));
    cudaMalloc(&d_wm, wm.size() * sizeof(float));
    cudaMalloc(&d_na, na.size() * sizeof(float));
    cudaMalloc(&d_nm, nm.size() * sizeof(float));
    cudaMalloc(&d_xn1, upd.size() * sizeof(float));
    cudaMalloc(&d_xn2, upd.size() * sizeof(float));
    cudaMalloc(&d_xs1, upd.size() * sizeof(float));
    cudaMalloc(&d_xs2, upd.size() * sizeof(float));
    cudaMemcpy(d_upd, upd.data(), upd.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ext, ext.data(), ext.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mix, mix.data(), mix.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ww, ww.data(), ww.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wa, wa.data(), wa.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wm, wm.data(), wm.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_na, na.data(), na.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nm, nm.data(), nm.size() * sizeof(float), cudaMemcpyHostToDevice);

    for (bool with_extra : {false, true}) {
        for (int nr : {1, kRows}) {
            cudaMemcpy(d_r1, r_init.data(), r_init.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_r2, r_init.data(), r_init.size() * sizeof(float), cudaMemcpyHostToDevice);
            nemochonk_metal::hc3_write(d_r1, d_mix, d_ww, d_upd, with_extra ? d_ext : nullptr, kEmbdTest, nr, st);
            nemochonk_metal::hc3_pre_norm(d_r1, d_wa, d_na, d_wm, d_nm, d_xn1, nullptr, nullptr,
                                          d_xs1, nullptr, nullptr, kEmbdTest, nr, kEps, st);
            nemochonk_metal::hc3_pre_norm(d_r2, d_wa, d_na, d_wm, d_nm, d_xn2, nullptr, nullptr,
                                          d_xs2, nullptr, nullptr, kEmbdTest, nr, kEps, st,
                                          d_mix, d_ww, d_upd, with_extra ? d_ext : nullptr);
            cudaStreamSynchronize(st);
            std::vector<float> r1(size_t(nr) * 3 * kEmbdTest), r2(size_t(nr) * 3 * kEmbdTest);
            std::vector<float> xn1(size_t(nr) * kEmbdTest), xn2(size_t(nr) * kEmbdTest);
            std::vector<float> xs1(size_t(nr) * kEmbdTest), xs2(size_t(nr) * kEmbdTest);
            cudaMemcpy(r1.data(), d_r1, r1.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(r2.data(), d_r2, r2.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(xn1.data(), d_xn1, xn1.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(xn2.data(), d_xn2, xn2.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(xs1.data(), d_xs1, xs1.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(xs2.data(), d_xs2, xs2.size() * sizeof(float), cudaMemcpyDeviceToHost);
            CHECK(max_abs_diff(r1.data(), r2.data(), (int) r1.size()) < 1e-5f, "fused hc3_write r exact");
            CHECK(max_abs_diff(xn1.data(), xn2.data(), (int) xn1.size()) < 1e-5f, "fused hc3_pre_norm xn exact");
            CHECK(max_abs_diff(xs1.data(), xs2.data(), (int) xs1.size()) < 1e-5f, "fused hc3_pre_norm xs exact");
        }
    }
    cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_upd); cudaFree(d_ext);
    cudaFree(d_mix); cudaFree(d_ww); cudaFree(d_wa); cudaFree(d_wm); cudaFree(d_na); cudaFree(d_nm);
    cudaFree(d_xn1); cudaFree(d_xn2); cudaFree(d_xs1); cudaFree(d_xs2);
    cudaStreamDestroy(st);
    std::printf("PASS: hc3_pre_norm fused prev-layer hc3_write exact parity\n");
}

// ---- Wave C Unit Test B: 3-Stage Zero-Barrier Prefill GDP (dim=128, v_dim=64, r=3) vs Fused GDP ----
void test_gdp_prefill_d128_v64_parity() {
    constexpr int kRows = 64;
    constexpr int kHeads = 4;
    constexpr int kDim = 128;
    constexpr int kVDim = 64;
    constexpr int kR = 3;
    constexpr float kEps = 1e-6f;
    const size_t q_ch = size_t(kHeads) * kDim;
    const size_t k_ch = size_t(kR) * q_ch;
    const size_t hv   = size_t(kHeads) * kVDim;
    const size_t v_ch = size_t(kR) * hv;
    const size_t conv_ch = q_ch + k_ch + v_ch;

    const auto h_q = make_f32(size_t(kRows) * q_ch, 201, 0.5f);
    const auto h_k = make_f32(size_t(kRows) * k_ch, 202, 0.5f);
    const auto h_v = make_f32(size_t(kRows) * v_ch, 203, 0.5f);
    const auto h_g = make_f32(size_t(kRows) * hv, 204, 0.8f);
    const auto h_alpha = make_f32(size_t(kRows) * kHeads, 205, 0.5f);
    const auto h_beta  = make_f32(size_t(kRows) * kR * kHeads, 206, 0.5f);
    const auto h_cw    = make_f32(4u * conv_ch, 207, 0.2f, 0.05f);
    const auto h_dt    = make_f32(kHeads, 208, 0.2f, 0.1f);
    const auto h_a     = make_f32(kHeads, 209, 0.3f, -0.7f);
    const auto h_norm  = make_f32(hv, 210, 0.3f, 1.0f);
    const auto h_cs0   = make_f32(3u * conv_ch, 211, 0.4f);
    const auto h_st0   = make_f32(size_t(kHeads) * kVDim * kDim, 212, 0.2f);

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    const size_t pre_floats = nemochonk_metal::gdp_prefill_buf_floats(kRows, kHeads, kDim, kVDim, kR);
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_al = nullptr, *d_bt = nullptr;
    float *d_cw = nullptr, *d_dt = nullptr, *d_a = nullptr, *d_nm = nullptr;
    float *d_cs1 = nullptr, *d_cs2 = nullptr, *d_st1 = nullptr, *d_st2 = nullptr;
    float *d_go1 = nullptr, *d_go2 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_pre = nullptr;
    uint32_t* d_hd = nullptr;
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_k, h_k.size() * sizeof(float));
    cudaMalloc(&d_v, h_v.size() * sizeof(float));
    cudaMalloc(&d_g, h_g.size() * sizeof(float));
    cudaMalloc(&d_al, h_alpha.size() * sizeof(float));
    cudaMalloc(&d_bt, h_beta.size() * sizeof(float));
    cudaMalloc(&d_cw, h_cw.size() * sizeof(float));
    cudaMalloc(&d_dt, h_dt.size() * sizeof(float));
    cudaMalloc(&d_a, h_a.size() * sizeof(float));
    cudaMalloc(&d_nm, h_norm.size() * sizeof(float));
    cudaMalloc(&d_cs1, h_cs0.size() * sizeof(float));
    cudaMalloc(&d_cs2, h_cs0.size() * sizeof(float));
    cudaMalloc(&d_st1, h_st0.size() * sizeof(float));
    cudaMalloc(&d_st2, h_st0.size() * sizeof(float));
    cudaMalloc(&d_go1, size_t(kRows) * hv * sizeof(float));
    cudaMalloc(&d_go2, size_t(kRows) * hv * sizeof(float));
    cudaMalloc(&d_o1, size_t(kRows) * hv * sizeof(float));
    cudaMalloc(&d_o2, size_t(kRows) * hv * sizeof(float));
    cudaMalloc(&d_pre, pre_floats * sizeof(float));
    cudaMalloc(&d_hd, kHeads * 32u * sizeof(uint32_t));
    cudaMemset(d_hd, 0, kHeads * 32u * sizeof(uint32_t));

    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_al, h_alpha.data(), h_alpha.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bt, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nm, h_norm.data(), h_norm.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cs1, h_cs0.data(), h_cs0.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cs2, h_cs0.data(), h_cs0.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_st1, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_st2, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice);

    nemochonk_metal::gdp_fused(d_q, d_k, d_v, d_g, d_al, d_bt, d_cw, d_dt, d_a, d_nm,
                               d_cs1, d_st1, d_go1, d_o1, nullptr, nullptr,
                               nullptr, nullptr, d_hd, 0, nullptr, 0,
                               kRows, kHeads, kDim, kVDim, kR, kEps, 0u, st);
    nemochonk_metal::gdp_prefill_d128_v64(d_q, d_k, d_v, d_g, d_al, d_bt, d_cw, d_dt, d_a, d_nm,
                                          d_cs2, d_st2, d_go2, d_pre, d_o2, nullptr, nullptr,
                                          kRows, kHeads, kEps, st);
    cudaStreamSynchronize(st);

    std::vector<float> o1(size_t(kRows) * hv), o2(size_t(kRows) * hv);
    std::vector<float> cs1(h_cs0.size()), cs2(h_cs0.size());
    std::vector<float> st1(h_st0.size()), st2(h_st0.size());
    cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o2.data(), d_o2, o2.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(cs1.data(), d_cs1, cs1.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(cs2.data(), d_cs2, cs2.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(st1.data(), d_st1, st1.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(st2.data(), d_st2, st2.size() * sizeof(float), cudaMemcpyDeviceToHost);

    const float do_max = max_abs_diff(o1.data(), o2.data(), (int) o1.size());
    const float dcs_max = max_abs_diff(cs1.data(), cs2.data(), (int) cs1.size());
    const float dst_max = max_abs_diff(st1.data(), st2.data(), (int) st1.size());
    CHECK(do_max < 2e-4f, "gdp_prefill_d128_v64 output matches gdp_fused");
    CHECK(dcs_max < 1e-6f, "gdp_prefill_d128_v64 conv_state matches gdp_fused");
    CHECK(dst_max < 2e-4f, "gdp_prefill_d128_v64 gdp_state matches gdp_fused");
    std::printf("PASS: 3-stage zero-barrier gdp_prefill_d128_v64 parity (out=%.2e, conv=%.2e, state=%.2e)\n",
                do_max, dcs_max, dst_max);

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_al); cudaFree(d_bt);
    cudaFree(d_cw); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_nm);
    cudaFree(d_cs1); cudaFree(d_cs2); cudaFree(d_st1); cudaFree(d_st2);
    cudaFree(d_go1); cudaFree(d_go2); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_pre); cudaFree(d_hd);
    cudaStreamDestroy(st);
}

// ---- Wave C Unit Test C: 1-Barrier Decode & 64-Core Parallel Prefill Routing ----
void test_route_group_fast_and_parallel_parity() {
    constexpr int kExpTest = 512;
    constexpr int kUsedTest = 10;
    constexpr float kMinSum = 1e-6f;
    constexpr float kWScale = 3.16f;
    const auto bias = make_f32(kExpTest, 301, 0.3f);

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    for (int nr : {1, 4, 6, 128}) {
        auto logits = make_f32(size_t(nr) * kExpTest, 302 + uint32_t(nr), 2.5f);
        // Inject an exact tie on row 0
        logits[7] = logits[3];
        // Compute exact CPU reference
        std::vector<int32_t> ref_ids(size_t(nr) * kUsedTest);
        std::vector<float> ref_w(size_t(nr) * kUsedTest);
        for (int r = 0; r < nr; ++r) {
            std::vector<float> sc(kExpTest), pr(kExpTest);
            for (int e = 0; e < kExpTest; ++e) {
                const float p = 1.0f / (1.0f + std::exp(-logits[size_t(r) * kExpTest + e]));
                pr[e] = p;
                sc[e] = p + bias[e];
            }
            std::vector<int> idx(kExpTest);
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
                return sc[a] > sc[b];
            });
            float wsum = 0.0f;
            for (int k = 0; k < kUsedTest; ++k) {
                ref_ids[size_t(r) * kUsedTest + k] = idx[k];
                ref_w[size_t(r) * kUsedTest + k] = pr[idx[k]];
                wsum += pr[idx[k]];
            }
            const float inv = kWScale / std::max(wsum, kMinSum);
            for (int k = 0; k < kUsedTest; ++k) ref_w[size_t(r) * kUsedTest + k] *= inv;
        }

        float *d_log = nullptr, *d_bias = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        nemochonk_metal::NemoMoeGroup* d_grp = nullptr;
        cudaMalloc(&d_log, logits.size() * sizeof(float));
        cudaMalloc(&d_bias, bias.size() * sizeof(float));
        cudaMalloc(&d_ids, ref_ids.size() * sizeof(int32_t));
        cudaMalloc(&d_w, ref_w.size() * sizeof(float));
        cudaMalloc(&d_grp, sizeof(nemochonk_metal::NemoMoeGroup));
        cudaMemcpy(d_log, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice);

        nemochonk_metal::route_group(d_log, d_bias, d_ids, d_w, d_grp, nr, kExpTest, kUsedTest,
                                     true, kMinSum, kWScale, st);
        cudaStreamSynchronize(st);

        std::vector<int32_t> got_ids(ref_ids.size());
        std::vector<float> got_w(ref_w.size());
        nemochonk_metal::NemoMoeGroup got_grp{};
        cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(got_w.data(), d_w, got_w.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&got_grp, d_grp, sizeof(got_grp), cudaMemcpyDeviceToHost);

        CHECK(got_ids == ref_ids, "route_group top-k expert IDs match CPU reference bit-for-bit");
        CHECK(max_abs_diff(ref_w.data(), got_w.data(), (int) ref_w.size()) < 1e-5f,
              "route_group weights match CPU reference");
        CHECK(got_grp.total_routes == nr * kUsedTest, "route_group total_routes exact");
        int seen = 0;
        for (int g = 0; g < got_grp.n_groups; ++g) {
            const int e = got_grp.expert_id[g];
            for (int p = got_grp.start[g]; p < got_grp.start[g + 1]; ++p) {
                const int mem = got_grp.member[p];
                CHECK(got_ids[(size_t) mem] == e, "group member maps to exact expert");
                CHECK(got_grp.tok_of[p] == mem / kUsedTest, "group tok_of exact");
                ++seen;
            }
        }
        CHECK(seen == nr * kUsedTest, "group partition covers all routes");

        cudaFree(d_log); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_grp);
    }
    cudaStreamDestroy(st);
    std::printf("PASS: route_group 1-barrier (rows=1), 2-barrier bitset (rows=4,6) & 64-core parallel (rows=128) exact parity\n");
}

// ---- Wave C Unit Test D: MXFP4 Tile16 Up & Tile128 Sparse Down (0-ULP m=1 vs m=4 + 64-tok MPP) ----
void test_mxfp4_tile16_up_and_tile128_down_parity() {
    constexpr int kLat = 256;
    constexpr int kFf  = 512;
    constexpr int kM   = 70;
    constexpr float kClamp = 7.0f;
    const size_t up_bytes = size_t(kFf) * size_t(kLat / 32) * 17u;
    const size_t dn_bytes = size_t(kLat) * size_t(kFf / 32) * 17u;

    const auto raw_up = make_mxfp4_bytes(size_t(kFf) * kLat, 401);
    const auto raw_dn = make_mxfp4_bytes(size_t(kLat) * kFf, 402);
    const auto h_x = make_f32(size_t(kM) * kLat, 403, 0.9f);

    // Exact CPU reference for Up + sqrelu + nz_mask AND Down
    std::vector<float> ref_mid(size_t(kM) * kFf, 0.0f);
    std::vector<uint32_t> ref_mask(size_t(kM) * (kFf / 32), 0u);
    std::vector<float> ref_y(size_t(kM) * kLat, 0.0f);
    for (int r = 0; r < kM; ++r) {
        for (int o = 0; o < kFf; ++o) {
            double acc = 0.0;
            const uint8_t* row = raw_up.data() + size_t(o) * (kLat / 32) * 17u;
            for (int kb = 0; kb < kLat / 32; ++kb) {
                const uint8_t* bl = row + size_t(kb) * 17u;
                const float d = e8m0_f32(bl[0]);
                double bacc = 0.0;
                for (int j = 0; j < 16; ++j) {
                    bacc += double(kMxfp4Lut[bl[1 + j] & 0x0Fu]) * double(h_x[size_t(r) * kLat + kb * 32 + j]);
                    bacc += double(kMxfp4Lut[bl[1 + j] >> 4u])   * double(h_x[size_t(r) * kLat + kb * 32 + 16 + j]);
                }
                acc += double(d) * bacc;
            }
            float y = 0.0f;
            if (acc > 0.0) {
                const float z = std::tanh(float(acc) / kClamp) * kClamp;
                y = z * z;
            }
            ref_mid[size_t(r) * kFf + o] = y;
            if (y > 0.0f) ref_mask[size_t(r) * (kFf / 32) + (o / 32)] |= (1u << (o & 31));
        }
        for (int o = 0; o < kLat; ++o) {
            double acc = 0.0;
            const uint8_t* row = raw_dn.data() + size_t(o) * (kFf / 32) * 17u;
            for (int kb = 0; kb < kFf / 32; ++kb) {
                const uint8_t* bl = row + size_t(kb) * 17u;
                const float d = e8m0_f32(bl[0]);
                double bacc = 0.0;
                for (int j = 0; j < 16; ++j) {
                    bacc += double(kMxfp4Lut[bl[1 + j] & 0x0Fu]) * double(ref_mid[size_t(r) * kFf + kb * 32 + j]);
                    bacc += double(kMxfp4Lut[bl[1 + j] >> 4u])   * double(ref_mid[size_t(r) * kFf + kb * 32 + 16 + j]);
                }
                acc += double(d) * bacc;
            }
            ref_y[size_t(r) * kLat + o] = float(acc);
        }
    }

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    void *d_raw_up = nullptr, *d_t16_up = nullptr, *d_raw_dn = nullptr, *d_t128_dn = nullptr;
    void *d_x = nullptr, *d_mid = nullptr, *d_mask = nullptr, *d_y = nullptr;
    void *d_tab_raw = nullptr, *d_tab_t16 = nullptr, *d_tab_t128 = nullptr, *d_grp = nullptr;
    cudaMalloc(&d_raw_up, up_bytes);
    cudaMalloc(&d_t16_up, up_bytes);
    cudaMalloc(&d_raw_dn, dn_bytes);
    cudaMalloc(&d_t128_dn, dn_bytes);
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_mid, ref_mid.size() * sizeof(float));
    cudaMalloc(&d_mask, ref_mask.size() * sizeof(uint32_t));
    cudaMalloc(&d_y, ref_y.size() * sizeof(float));
    cudaMalloc(&d_tab_raw, sizeof(void*));
    cudaMalloc(&d_tab_t16, sizeof(void*));
    cudaMalloc(&d_tab_t128, sizeof(void*));
    cudaMalloc(&d_grp, sizeof(nemochonk_metal::NemoMoeGroup));

    cudaMemcpy(d_raw_up, raw_up.data(), up_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_raw_dn, raw_dn.data(), dn_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tab_raw, &d_raw_up, sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tab_t16, &d_t16_up, sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tab_t128, &d_t128_dn, sizeof(void*), cudaMemcpyHostToDevice);
    CHECK(strata::gpu::metal::register_indirect(d_tab_raw, (const void* const*) &d_raw_up, 1) == strata::gpu::kSuccess, "reg raw");
    CHECK(strata::gpu::metal::register_indirect(d_tab_t16, (const void* const*) &d_t16_up, 1) == strata::gpu::kSuccess, "reg t16");
    CHECK(strata::gpu::metal::register_indirect(d_tab_t128, (const void* const*) &d_t128_dn, 1) == strata::gpu::kSuccess, "reg t128");

    nemochonk_metal::repack_mxfp4_up_tile16(d_raw_up, d_t16_up, kFf, kLat, st);
    nemochonk_metal::repack_mxfp4_down_tile256(d_raw_dn, d_t128_dn, kLat, kFf, st);

    auto run_up_dn = [&](bool up_t16, bool use_mpp, int m_test,
                         std::vector<float>& out_mid, std::vector<float>& out_y) {
        nemochonk_metal::NemoMoeGroup grp{};
        grp.n_groups = 1;
        grp.total_routes = m_test;
        grp.expert_id[0] = 0;
        grp.start[0] = 0;
        grp.start[1] = m_test;
        for (int r = 0; r < m_test; ++r) { grp.member[r] = r; grp.tok_of[r] = r; }
        cudaMemcpy(d_grp, &grp, sizeof(grp), cudaMemcpyHostToDevice);
        nemochonk_metal::moe_up_sqrelu_mxfp4(
            (const void* const*) (up_t16 ? d_tab_t16 : d_tab_raw),
            (const nemochonk_metal::NemoMoeGroup*) d_grp,
            (const float*) d_x, (float*) d_mid, (uint32_t*) d_mask,
            0, kLat, kFf, 1, kClamp, use_mpp, st, up_t16);
        nemochonk_metal::moe_down_mxfp4_sparse(
            (const void* const*) d_tab_t128,
            (const nemochonk_metal::NemoMoeGroup*) d_grp,
            (const float*) d_mid, (const uint32_t*) d_mask, (float*) d_y,
            0, kFf, kLat, 1, use_mpp, st, /*down_tile256=*/true);
        cudaStreamSynchronize(st);
        out_mid.resize(size_t(m_test) * kFf);
        out_y.resize(size_t(m_test) * kLat);
        cudaMemcpy(out_mid.data(), d_mid, out_mid.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_y.data(), d_y, out_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
    };

    // 1) Check 0-ULP bit-exact parity between m=1 and row 0 of m=4 for BOTH Tile16 and raw Up, plus Tile128 Down!
    for (bool up_t16 : {false, true}) {
        std::vector<float> mid1, y1, mid4, y4;
        run_up_dn(up_t16, false, 1, mid1, y1);
        run_up_dn(up_t16, false, 4, mid4, y4);
        CHECK(max_abs_diff(ref_mid.data(), mid1.data(), kFf) < 2e-4f, "up m=1 matches CPU ref");
        CHECK(max_abs_diff(ref_y.data(), y1.data(), kLat) < 5e-4f, "tile128 down m=1 matches CPU ref");
        CHECK(std::memcmp(mid1.data(), mid4.data(), size_t(kFf) * sizeof(float)) == 0,
              "0-ULP bit-exact parity between m=1 and m=4 row 0 for MXFP4 Up!");
        CHECK(std::memcmp(y1.data(), y4.data(), size_t(kLat) * sizeof(float)) == 0,
              "0-ULP bit-exact parity between m=1 and m=4 row 0 for MXFP4 Tile128 Down!");
    }

    // 2) Check 64-token Apple10 NAX MPP kernels (m=70 exercises both full 64-tok tile and 6-tok tail!)
    if (nemochonk_metal::mpp_ready()) {
        std::vector<float> mid70, y70;
        run_up_dn(true, true, kM, mid70, y70);
        const float du = max_abs_diff(ref_mid.data(), mid70.data(), kM * kFf);
        const float dd = max_abs_diff(ref_y.data(), y70.data(), kM * kLat);
        CHECK(du < 5e-2f, "64-tok MPP Tile16 Up (m=70) matches CPU ref");
        CHECK(dd < 1e-1f, "64-tok MPP Tile128 Down (m=70) matches CPU ref");
        std::printf("PASS: MXFP4 Tile16 Up + Tile256 Down 0-ULP m=1==m=4 & 64-tok MPP (m=70, du=%.2e, dd=%.2e)\n", du, dd);
    } else {
        std::printf("PASS: MXFP4 Tile16 Up + Tile256 Down 0-ULP m=1==m=4 exact parity\n");
    }

    cudaFree(d_raw_up); cudaFree(d_t16_up); cudaFree(d_raw_dn); cudaFree(d_t128_dn);
    cudaFree(d_x); cudaFree(d_mid); cudaFree(d_mask); cudaFree(d_y);
    cudaFree(d_tab_raw); cudaFree(d_tab_t16); cudaFree(d_tab_t128); cudaFree(d_grp);
    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    try {
        test_mxfp4_sparse_down_exact_parity();
        test_radix_topk_exact_parity();
        test_attend_mqa_mpp_exact_parity();
        test_mtp_eh_and_dual_rms_norm_parity();
        test_head_screen_2bit_exact_parity();
        test_hc3_fused_prev_write_parity();
        test_gdp_prefill_d128_v64_parity();
        test_route_group_fast_and_parallel_parity();
        test_mxfp4_tile16_up_and_tile128_down_parity();

        TempDir tmp;
        const fs::path q8_model = tmp.path / "tiny_nemo_q8.gguf";
        const fs::path q8_draft = tmp.path / "tiny_nemo_q8_draft.gguf";
        write_synthetic_nemochonk(q8_model, q8_draft, /*mxfp4_exps=*/false);

        const fs::path mx_model = tmp.path / "tiny_nemo_mxfp4.gguf";
        const fs::path mx_draft = tmp.path / "tiny_nemo_mxfp4_draft.gguf";
        write_synthetic_nemochonk(mx_model, mx_draft, /*mxfp4_exps=*/true);

        test_e2e_splits_and_graphs(q8_model, q8_draft, "Q8_0 experts");
        test_e2e_splits_and_graphs(mx_model, mx_draft, "MXFP4 tile32 zero-skipping experts");
        test_mtp_window_burst_and_kv(mx_model, mx_draft);

        std::printf("ALL %d CHECKS PASSED\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
