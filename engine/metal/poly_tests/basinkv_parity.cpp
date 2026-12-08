// metal/poly_tests/basinkv_parity.cpp - Comprehensive Apple Silicon Metal GPU parity tests for BasinKV.
// Mirrors engine/src/poly/basinkv_test.cu plus 4096-token (> 2048 resident) steady-state, GQA kMean, and Inkling 2 hot_cap checks.
#include "basinkv.hpp"
#include "inkling2_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;
namespace gpu = strata::gpu;

namespace {

int g_failures = 0;

void check_gpu(gpu::Error err, const char* what) {
    if (err != gpu::kSuccess) {
        std::fprintf(stderr, "METAL ERROR (%s): %s\n", what, gpu::error_string(err));
        std::exit(1);
    }
}

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (did not throw): %s\n", msg);
        ++g_failures;
    } catch (const std::exception&) {
    }
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    _Float16 f16;
    std::memcpy(&f16, &h, sizeof(uint16_t));
    return static_cast<float>(f16);
}

inline float round_f32_via_f16(float x) noexcept {
    const _Float16 f16 = static_cast<_Float16>(x);
    return static_cast<float>(f16);
}

// Reference orthonormal Walsh-Hadamard transform on host (FP64) matching basinkv.metal
void fwht_block_f64(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

void wht_forward_f64(const std::vector<double>& in, const std::vector<float>& signs, std::vector<double>& out) {
    const int D = static_cast<int>(in.size());
    out.resize(D);
    for (int i = 0; i < D; ++i) out[i] = in[i] * static_cast<double>(signs[i]);
    if (D == 64 || D == 128 || D == 256 || D == 512) {
        fwht_block_f64(out.data(), D);
    } else {
        for (int off = 0; off < D; off += 64) fwht_block_f64(out.data() + off, 64);
    }
}

void verify_page_table_invariants_seq(BasinKvPool& pool, int32_t seq, int32_t layer, const char* label) {
    const auto& cfg = pool.config();
    const int32_t H = cfg.n_head_kv;
    const int32_t W = cfg.resident_blocks();
    const int32_t M = cfg.max_blocks();
    const int32_t sl = pool.seq_len_seq(seq, layer);
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables_seq(seq, layer, g2c, c2g);

    for (int32_t h = 0; h < H; ++h) {
        const int32_t* g = g2c.data() + static_cast<size_t>(h) * W;
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        for (int32_t s = 0; s < W; ++s) {
            int32_t b = g[s];
            if (b != -1) {
                if (b < 0 || b >= M || c[b] != s) {
                    std::fprintf(stderr, "FAIL [%s] seq=%d layer=%d: g2c[%d][%d]=%d but c2g[%d][%d]=%d\n",
                                 label, seq, layer, h, s, b, h, b, (b >= 0 && b < M) ? c[b] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        for (int32_t b = 0; b < M; ++b) {
            int32_t s = c[b];
            if (s != -1) {
                if (s < 0 || s >= W || g[s] != b) {
                    std::fprintf(stderr, "FAIL [%s] seq=%d layer=%d: c2g[%d][%d]=%d but g2c[%d][%d]=%d\n",
                                 label, seq, layer, h, b, s, h, s, (s >= 0 && s < W) ? g[s] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        if (sl > cfg.resident_tokens()) {
            for (int32_t s = 0; s < W; ++s) {
                if (g[s] < 0) {
                    std::fprintf(stderr, "FAIL [%s] seq=%d layer=%d: hole at head=%d slot=%d (seq_len=%d)\n",
                                 label, seq, layer, h, s, sl);
                    ++g_failures;
                    return;
                }
            }
            for (int32_t s = 0; s < cfg.sink_blocks; ++s) {
                if (g[s] != s) {
                    std::fprintf(stderr, "FAIL [%s] seq=%d layer=%d: sink slot %d corrupted (%d)\n",
                                 label, seq, layer, s, g[s]);
                    ++g_failures;
                    return;
                }
            }
        }
    }
}

void verify_page_table_invariants(BasinKvPool& pool, int32_t layer, const char* label) {
    verify_page_table_invariants_seq(pool, 0, layer, label);
}

// ---- Test 0: Config validation, footprint estimation, GPU availability & UVA flag ----
void test_config_and_footprint() {
    std::printf("Test 0: Config validation, footprint estimation & Metal GPU availability...\n");
    expect_true(basinkv_gpu_available(), "basinkv_gpu_available() == true on Metal");

    BasinKvConfig cfg;
    cfg.n_layers = 10;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.max_seq_len = 131072;
    basinkv_validate_config(cfg);
    expect_true(std::fabs(cfg.effective_alpha() - 0.25f) < 1e-6f, "auto alpha for D=256 is 0.25");
    expect_true(cfg.resident_tokens() == 2048, "default resident_tokens=2048");

    const BasinKvFootprint fp = basinkv_estimate_footprint(cfg);
    expect_true(fp.gpu_hot_kv_bytes == 40ULL * 1024ULL * 1024ULL, "10-layer Qwen4 hot slab == 40 MiB");
    expect_true(fp.gpu_total_bytes < 140ULL * 1024ULL * 1024ULL, "10-layer 128K Quest GPU total < 140 MiB");

    BasinKvConfig bad = cfg;
    bad.n_head_q = 15;
    expect_throws([&] { basinkv_validate_config(bad); }, "invalid GQA ratio throws");

    BasinKvConfig small;
    small.n_layers = 1;
    small.n_head_q = 8;
    small.n_head_kv = 2;
    small.head_dim = 64;
    small.max_seq_len = 512;
    small.sink_blocks = 2;
    small.sparse_blocks = 10;
    small.local_blocks = 4;
    BasinKvPool pool;
    pool.init(small);
    expect_true(pool.is_initialized(), "pool initialized");
    expect_true(pool.is_using_uva(), "Metal UMA enables zero-copy UVA by default");
    expect_true(pool.footprint().gpu_total_bytes == basinkv_estimate_footprint(small).gpu_total_bytes,
                "pool.footprint() matches basinkv_estimate_footprint()");
    pool.destroy();
    expect_true(!pool.is_initialized(), "pool destroyed cleanly");
}

// ---- Test 1: Quest INT8 outward rounding exactness + Shrunk-Box scoring parity ----
void test_quest_index_and_scoring() {
    std::printf("Test 1: Quest INT8 outward rounding & Shrunk-Box scoring parity (D=64, 128, 256; kMax & kMean)...\n");
    for (int D : {64, 128, 256}) {
        for (float alpha : {0.25f, 1.0f}) {
            for (BasinGqaReduce gqa : {BasinGqaReduce::kMax, BasinGqaReduce::kMean}) {
                if (D == 64 && alpha == 1.0f && gqa == BasinGqaReduce::kMean) continue;
                BasinKvConfig cfg;
                cfg.n_layers = 1;
                cfg.n_head_q = 16;
                cfg.n_head_kv = 2;
                cfg.head_dim = D;
                cfg.rope_dim = std::min(64, D);
                cfg.block_size = 16;
                cfg.sink_blocks = 2;
                cfg.sparse_blocks = 10;
                cfg.local_blocks = 4;
                cfg.max_seq_len = 512;
                cfg.quest_alpha = alpha;
                cfg.gqa_reduce = gqa;
                cfg.index_mode = BasinIndexMode::kQuestInt8;
                cfg.host_quant = BasinHostQuant::kInt8;

                BasinKvPool pool;
                pool.init(cfg);

                std::mt19937 rng(12345 + D * 7 + (alpha < 0.5f ? 1 : 2) + static_cast<int>(gqa) * 100);
                std::normal_distribution<float> nd(0.0f, 1.5f);
                const int32_t seq_len = 480;   // 30 full blocks
                const int32_t Hk = cfg.n_head_kv;
                const int32_t Hq = cfg.n_head_q;
                std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
                std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
                for (size_t i = 0; i < h_k.size(); ++i) {
                    h_k[i] = nd(rng);
                    h_v[i] = nd(rng);
                }
                // Adversarial values in block 5: near-zero, identical, large magnitude
                for (int t = 0; t < 16; ++t) {
                    h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 0] = 1e-4f;
                    h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 1] = -42.5f;
                    h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 2] = (t == 7) ? 31.25f : -0.001f;
                }

                float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
                check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t1 dk");
                check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t1 dv");
                check_gpu(gpu::malloc_device(&d_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t1 dq");
                check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t1 ds");
                check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t1 h2d k");
                check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t1 h2d v");

                pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
                check_gpu(gpu::device_synchronize(), "t1 sync prefill");

                std::vector<int8_t> qmin, qmax;
                std::vector<float> smin, smax;
                pool.read_quest_index(0, qmin, qmax, smin, smax);
                const int32_t M = cfg.max_blocks();
                const int32_t n_blks = seq_len / cfg.block_size;
                int bound_violations = 0;
                for (int32_t h = 0; h < Hk; ++h) {
                    for (int32_t b = 0; b < n_blks; ++b) {
                        const int64_t bidx = static_cast<int64_t>(h) * M + b;
                        const float smn = smin[bidx], smx = smax[bidx];
                        for (int32_t d = 0; d < D; ++d) {
                            float mn = std::numeric_limits<float>::infinity();
                            float mx = -std::numeric_limits<float>::infinity();
                            for (int32_t t = 0; t < cfg.block_size; ++t) {
                                float orig = h_k[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D + d];
                                float f16 = round_f32_via_f16(orig);
                                mn = std::min(mn, f16);
                                mx = std::max(mx, f16);
                            }
                            const float rmin = static_cast<float>(qmin[bidx * D + d]) * smn;
                            const float rmax = static_cast<float>(qmax[bidx * D + d]) * smx;
                            if (rmin > mn + 1e-6f || rmax < mx - 1e-6f) ++bound_violations;
                        }
                    }
                }
                expect_true(bound_violations == 0, "Quest INT8 outward rounding has zero violations");

                std::vector<float> h_q(static_cast<size_t>(Hq) * D);
                for (float& x : h_q) x = nd(rng);
                check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t1 h2d q");
                pool.score_layer_f32(0, d_q, d_scores);
                check_gpu(gpu::device_synchronize(), "t1 score sync");

                std::vector<float> gpu_scores(static_cast<size_t>(Hk) * M);
                check_gpu(gpu::memcpy_sync(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), gpu::kDeviceToHost), "t1 d2h s");

                const int32_t elig_start = cfg.sink_blocks;
                const int32_t elig_end = n_blks - cfg.local_blocks;
                const int32_t G = Hq / Hk;
                double max_err = 0.0;
                for (int32_t h = 0; h < Hk; ++h) {
                    for (int32_t b = elig_start; b < elig_end; ++b) {
                        const int64_t bidx = static_cast<int64_t>(h) * M + b;
                        double agg = (gqa == BasinGqaReduce::kMax) ? -std::numeric_limits<double>::infinity() : 0.0;
                        for (int32_t g = 0; g < G; ++g) {
                            const float* qp = h_q.data() + static_cast<size_t>(h * G + g) * D;
                            double acc_max = 0.0, acc_min = 0.0;
                            for (int32_t d = 0; d < D; ++d) {
                                double qv = qp[d];
                                double qa = std::fabs(qv);
                                double wp = 0.5 * (qv + static_cast<double>(alpha) * qa);
                                double wm = 0.5 * (qv - static_cast<double>(alpha) * qa);
                                acc_max += wp * static_cast<double>(qmax[bidx * D + d]);
                                acc_min += wm * static_cast<double>(qmin[bidx * D + d]);
                            }
                            double sc = acc_max * static_cast<double>(smax[bidx]) + acc_min * static_cast<double>(smin[bidx]);
                            if (gqa == BasinGqaReduce::kMax) agg = std::max(agg, sc);
                            else agg += sc;
                        }
                        if (gqa == BasinGqaReduce::kMean) agg /= static_cast<double>(G);
                        max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_scores[bidx]) - agg));
                    }
                }
                expect_true(max_err < 1e-3, "Quest shrunk-box Metal GPU score matches FP64 reference");

                gpu::free_device(d_scores);
                gpu::free_device(d_q);
                gpu::free_device(d_v);
                gpu::free_device(d_k);
            }
        }
    }
}

// ---- Test 2: SphereIndex INT4 WHT sealing & scoring parity across ALL WHT head_dims ----
void test_sphere_index_and_scoring() {
    std::printf("Test 2: SphereIndex INT4 WHT sealing & scoring parity (D=64, 128, 192, 256, 320, 512)...\n");
    for (int D : {64, 128, 192, 256, 320, 512}) {
        const BasinGqaReduce gqa = (D == 192) ? BasinGqaReduce::kMean : BasinGqaReduce::kMax;
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = D;
        cfg.rope_dim = std::min(64, D);
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.sphere_beta = 0.10f;
        cfg.gqa_reduce = gqa;
        cfg.index_mode = BasinIndexMode::kSphereInt4;
        cfg.host_quant = BasinHostQuant::kWhtInt4;

        BasinKvPool pool;
        pool.init(cfg);

        std::mt19937 rng(777 + D);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int32_t seq_len = 480;
        const int32_t Hk = cfg.n_head_kv;
        const int32_t Hq = cfg.n_head_q;
        std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_q) x = nd(rng);
        // Plant an aligned needle block at block 10
        const int32_t G = Hq / Hk;
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    float qsum = 0.0f;
                    for (int32_t g = 0; g < G; ++g) qsum += h_q[static_cast<size_t>(h * G + g) * D + d];
                    h_k[(static_cast<size_t>(10 * cfg.block_size + t) * Hk + h) * D + d] =
                        (gqa == BasinGqaReduce::kMean) ? (2.0f * qsum) : (3.5f * h_q[static_cast<size_t>(h * G) * D + d]);
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t2 dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t2 dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t2 dq");
        check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t2 ds");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t2 h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t2 h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t2 h2d q");

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
        pool.score_layer_f32(0, d_q, d_scores);
        check_gpu(gpu::device_synchronize(), "t2 sync");

        std::vector<uint8_t> packed;
        std::vector<float> scales;
        std::vector<uint16_t> radii_f16;
        pool.read_sphere_index(0, packed, scales, radii_f16);
        std::vector<float> gpu_scores(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_gpu(gpu::memcpy_sync(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), gpu::kDeviceToHost), "t2 d2h");

        const int32_t M = cfg.max_blocks();
        const int32_t elig_start = cfg.sink_blocks;
        const int32_t elig_end = (seq_len / cfg.block_size) - cfg.local_blocks;
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best_blk = -1;
            float best_sc = -std::numeric_limits<float>::infinity();
            for (int32_t b = elig_start; b < elig_end; ++b) {
                float sc = gpu_scores[static_cast<size_t>(h) * M + b];
                if (sc > best_sc) { best_sc = sc; best_blk = b; }
            }
            expect_true(best_blk == 10, "SphereIndex ranks planted needle block #1");
        }

        std::vector<float> signs;
        basinkv_generate_wht_signs(D, cfg.wht_seed, signs);
        double max_err = 0.0;
        for (int32_t h = 0; h < Hk; ++h) {
            std::vector<std::vector<double>> q_rot(G);
            std::vector<double> qn_rope(G, 0.0), qn_nope(G, 0.0);
            for (int32_t g = 0; g < G; ++g) {
                std::vector<double> qd(D);
                for (int32_t d = 0; d < D; ++d) {
                    qd[d] = h_q[static_cast<size_t>(h * G + g) * D + d];
                    if (d < cfg.effective_rope_dim()) qn_rope[g] += qd[d] * qd[d];
                    else qn_nope[g] += qd[d] * qd[d];
                }
                qn_rope[g] = std::sqrt(qn_rope[g]);
                qn_nope[g] = std::sqrt(qn_nope[g]);
                wht_forward_f64(qd, signs, q_rot[g]);
            }
            for (int32_t b = elig_start; b < elig_end; ++b) {
                const int64_t bidx = static_cast<int64_t>(h) * M + b;
                const double sc_scale = scales[bidx];
                const double r_rope = f16_bits_to_f32(radii_f16[bidx * 2 + 0]);
                const double r_nope = f16_bits_to_f32(radii_f16[bidx * 2 + 1]);
                double agg = (gqa == BasinGqaReduce::kMax) ? -std::numeric_limits<double>::infinity() : 0.0;
                for (int32_t g = 0; g < G; ++g) {
                    double dot = 0.0;
                    for (int32_t p = 0; p < D / 2; ++p) {
                        uint8_t byte = packed[bidx * (D / 2) + p];
                        int lo = static_cast<int>(byte & 0x0Fu) - 8;
                        int hi = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
                        dot += q_rot[g][2 * p] * static_cast<double>(lo) + q_rot[g][2 * p + 1] * static_cast<double>(hi);
                    }
                    double val = dot * sc_scale + static_cast<double>(cfg.sphere_beta) * (qn_rope[g] * r_rope + qn_nope[g] * r_nope);
                    if (gqa == BasinGqaReduce::kMax) agg = std::max(agg, val);
                    else agg += val;
                }
                if (gqa == BasinGqaReduce::kMean) agg /= static_cast<double>(G);
                max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_scores[bidx]) - agg));
            }
        }
        expect_true(max_err < 1e-2, "SphereIndex Metal GPU score matches FP64 WHT-INT4 reference");

        gpu::free_device(d_scores);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + admitted counter ----
void test_topk_successor_eviction() {
    std::printf("Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 6;
    cfg.local_blocks = 4;
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = true;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t seq_len = 640;
    std::vector<float> zeros(static_cast<size_t>(seq_len) * cfg.n_head_kv * cfg.head_dim, 0.25f);
    float *d_k = nullptr, *d_v = nullptr, *d_scores = nullptr;
    check_gpu(gpu::malloc_device(&d_k, zeros.size() * sizeof(float)), "t3 dk");
    check_gpu(gpu::malloc_device(&d_v, zeros.size() * sizeof(float)), "t3 dv");
    check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(cfg.n_head_kv) * cfg.max_blocks() * sizeof(float)), "t3 ds");
    check_gpu(gpu::memcpy_sync(d_k, zeros.data(), zeros.size() * sizeof(float), gpu::kHostToDevice), "t3 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, zeros.data(), zeros.size() * sizeof(float), gpu::kHostToDevice), "t3 h2d v");
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
    check_gpu(gpu::device_synchronize(), "t3 sync");
    verify_page_table_invariants(pool, 0, "t3_after_prefill");

    const int32_t M = cfg.max_blocks();
    std::vector<float> scores(static_cast<size_t>(cfg.n_head_kv) * M, 1.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[5]  = std::numeric_limits<float>::quiet_NaN();
        row[6]  = -std::numeric_limits<float>::infinity();
        row[10] = 100.0f;
        row[11] = -5.0f;    // must be boosted by 1-hop successor co-fetch
        row[20] = 50.0f;
        row[21] = -2.0f;
        row[25] = 50.0f;    // tied with 20
    }
    check_gpu(gpu::memcpy_sync(d_scores, scores.data(), scores.size() * sizeof(float), gpu::kHostToDevice), "t3 h2d sc");

    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/10, /*cap_override=*/4);
    check_gpu(gpu::device_synchronize(), "t3 select1");
    verify_page_table_invariants(pool, 0, "t3_after_select1");
    const uint64_t adm1 = pool.read_admitted_count(0);
    expect_true(adm1 > 0, "admitted_counter incremented on misses");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 admitted to sparse");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "successor block 11 co-fetched to sparse");
        expect_true(c[5] == -1 && c[6] == -1, "NaN and -Inf blocks never admitted");
    }

    // Step 2: protect 10 & 11, admit 15 & 16
    std::fill(scores.begin(), scores.end(), 0.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[10] = 80.0f;
        row[15] = 90.0f;
    }
    check_gpu(gpu::memcpy_sync(d_scores, scores.data(), scores.size() * sizeof(float), gpu::kHostToDevice), "t3 h2d sc2");
    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/20, /*cap_override=*/4);
    check_gpu(gpu::device_synchronize(), "t3 select2");
    verify_page_table_invariants(pool, 0, "t3_after_select2");
    expect_true(pool.read_admitted_count(0) > adm1, "admitted_counter increased after second selection");

    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 protected");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "block 11 protected");
        expect_true(c[15] >= cfg.sink_blocks && c[15] < cfg.local_slot_start(), "block 15 admitted");
        expect_true(c[16] >= cfg.sink_blocks && c[16] < cfg.local_slot_start(), "successor block 16 admitted");
    }

    gpu::free_device(d_scores);
    gpu::free_device(d_v);
    gpu::free_device(d_k);

    // 3b: Multi-iteration Top-K & LRS eviction with sparse_blocks > 256 (s_cnt = 300, P = 512)
    {
        BasinKvConfig big;
        big.n_layers = 1;
        big.n_head_q = 4;
        big.n_head_kv = 2;
        big.head_dim = 64;
        big.block_size = 16;
        big.sink_blocks = 4;
        big.sparse_blocks = 300;
        big.local_blocks = 12;
        big.max_seq_len = 16384;
        big.transfer_cap = 16;
        BasinKvPool bpool;
        bpool.init(big);
        const int32_t bM = big.max_blocks();
        const int32_t b_seq = 12800; // 800 blocks -> elig [4..788), n_elig = 784 > s_cnt = 300
        std::vector<float> bz(static_cast<size_t>(b_seq) * big.n_head_kv * big.head_dim, 0.1f);
        float *bdk = nullptr, *bdv = nullptr, *bds = nullptr;
        check_gpu(gpu::malloc_device(&bdk, bz.size() * sizeof(float)), "t3b dk");
        check_gpu(gpu::malloc_device(&bdv, bz.size() * sizeof(float)), "t3b dv");
        check_gpu(gpu::malloc_device(&bds, static_cast<size_t>(big.n_head_kv) * bM * sizeof(float)), "t3b ds");
        check_gpu(gpu::memcpy_sync(bdk, bz.data(), bz.size() * sizeof(float), gpu::kHostToDevice), "t3b h2d k");
        check_gpu(gpu::memcpy_sync(bdv, bz.data(), bz.size() * sizeof(float), gpu::kHostToDevice), "t3b h2d v");
        bpool.append_prefill_chunk_f32(0, bdk, bdv, 0, b_seq);

        std::vector<float> bsc(static_cast<size_t>(big.n_head_kv) * bM, 0.5f);
        for (int32_t h = 0; h < big.n_head_kv; ++h) {
            float* row = bsc.data() + static_cast<size_t>(h) * bM;
            for (int32_t b = 4; b < 788; ++b) row[b] = static_cast<float>((b * 37) % 100) * 0.01f;
            row[100] = 200.0f;
            row[101] = -10.0f;
            row[350] = 150.0f;
        }
        check_gpu(gpu::memcpy_sync(bds, bsc.data(), bsc.size() * sizeof(float), gpu::kHostToDevice), "t3b h2d s");
        bpool.run_select_from_scores(0, bds, 4, 788, 5, 16);
        check_gpu(gpu::device_synchronize(), "t3b sync");
        verify_page_table_invariants(bpool, 0, "t3b_sparse300");

        std::vector<int32_t> bg2c, bc2g;
        bpool.read_page_tables(0, bg2c, bc2g);
        for (int32_t h = 0; h < big.n_head_kv; ++h) {
            const int32_t* c = bc2g.data() + static_cast<size_t>(h) * bM;
            expect_true(c[100] >= big.sink_blocks && c[100] < big.local_slot_start(), "s_cnt=300: block 100 admitted");
            expect_true(c[101] >= big.sink_blocks && c[101] < big.local_slot_start(), "s_cnt=300: successor 101 co-fetched");
            expect_true(c[350] >= big.sink_blocks && c[350] < big.local_slot_start(), "s_cnt=300: block 350 admitted");
        }
        gpu::free_device(bds);
        gpu::free_device(bdv);
        gpu::free_device(bdk);
    }
}

// ---- Test 4: Short-context (<= resident) 100% BIT-IDENTICAL hot slab & attend() vs dense FP16 ----
void test_short_context_bit_identical() {
    std::printf("Test 4: Short-context 100%% bit-identical parity vs dense FP16 store_f16 + attend()...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16, resident = 256
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 200;
    const int32_t decode_n = 56;   // total = 256 == resident
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out_dense = nullptr, *d_out_basin = nullptr;
    uint16_t *d_dense_k = nullptr, *d_dense_v = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t4 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t4 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t4 dq");
    check_gpu(gpu::malloc_device(&d_out_dense, h_q.size() * sizeof(float)), "t4 od");
    check_gpu(gpu::malloc_device(&d_out_basin, h_q.size() * sizeof(float)), "t4 ob");
    check_gpu(gpu::malloc_device(&d_dense_k, h_k.size() * sizeof(uint16_t)), "t4 ddk");
    check_gpu(gpu::malloc_device(&d_dense_v, h_v.size() * sizeof(uint16_t)), "t4 ddv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t4 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t4 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t4 h2d q");

    store_f16(d_k, d_dense_k, kv_stride, 0, total_n, nullptr);
    store_f16(d_v, d_dense_v, kv_stride, 0, total_n, nullptr);

    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    attend(d_q, d_dense_k, d_dense_v, total_n - 1, 1, nullptr, 1, d_out_dense, D, Hq, Hk, scale, nullptr);
    attend(d_q, pool.hot_k(0), pool.hot_v(0), pool.effective_pos(total_n - 1), 1, nullptr, 1, d_out_basin, D, Hq, Hk,
           scale, nullptr);
    check_gpu(gpu::device_synchronize(), "t4 sync");

    std::vector<uint16_t> dense_k(h_k.size()), basin_k(h_k.size()), dense_v(h_v.size()), basin_v(h_v.size());
    check_gpu(gpu::memcpy_sync(dense_k.data(), d_dense_k, dense_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t4 d2h dk");
    check_gpu(gpu::memcpy_sync(basin_k.data(), pool.hot_k(0), basin_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t4 d2h bk");
    check_gpu(gpu::memcpy_sync(dense_v.data(), d_dense_v, dense_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t4 d2h dv");
    check_gpu(gpu::memcpy_sync(basin_v.data(), pool.hot_v(0), basin_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t4 d2h bv");
    expect_true(dense_k == basin_k, "short-context hot_k is 100% bit-identical to store_f16");
    expect_true(dense_v == basin_v, "short-context hot_v is 100% bit-identical to store_f16");

    std::vector<uint32_t> od(h_q.size()), ob(h_q.size());
    check_gpu(gpu::memcpy_sync(od.data(), d_out_dense, od.size() * sizeof(uint32_t), gpu::kDeviceToHost), "t4 d2h od");
    check_gpu(gpu::memcpy_sync(ob.data(), d_out_basin, ob.size() * sizeof(uint32_t), gpu::kDeviceToHost), "t4 d2h ob");
    expect_true(od == ob, "short-context attend() output is 100% bit-identical to dense FP16");

    gpu::free_device(d_dense_v);
    gpu::free_device(d_dense_k);
    gpu::free_device(d_out_basin);
    gpu::free_device(d_out_dense);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 5: Long-context steady state (seq_len = 4096 > 2048 resident, UVA & staged fallback) ----
void test_long_context_4096(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 5: Long-context 4096 (> 2048 resident) steady-state gather (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    basinkv_partition_window(2048, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
    cfg.max_seq_len = 4608;
    cfg.transfer_cap = 8;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);
    if (disable_uva) expect_true(!pool.is_using_uva(), "disable_uva forces staged fallback");
    else expect_true(pool.is_using_uva(), "UMA zero-copy UVA active");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 4050;  // multi-chunk prefill with non-aligned chunk boundary
    const int32_t decode_n  = 46;    // reaches seq_len = 4096 (> 2048 resident), crosses 3 block boundaries
    const int32_t total_n   = prefill_n + decode_n;

    std::mt19937 rng(9900 + static_cast<int>(idx_mode) * 10 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Plant a cold needle at block 40 (tokens 640..655) with known distinct V values
    const int32_t needle_blk = 40;
    for (int32_t t = 0; t < cfg.block_size; ++t) {
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(needle_blk * cfg.block_size + t) * Hk + h) * D + d;
                h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                h_v[idx] = (d % 2 == 0) ? 1.25f : -0.75f;
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t5 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t5 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t5 dq");
    check_gpu(gpu::malloc_device(&d_mk, static_cast<size_t>(256) * kv_stride * sizeof(uint16_t)), "t5 dmk");
    check_gpu(gpu::malloc_device(&d_mv, static_cast<size_t>(256) * kv_stride * sizeof(uint16_t)), "t5 dmv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t5 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t5 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t5 h2d q");

    // Multi-chunk prefill crossing non-block boundaries (1500 + 1500 + 1050 = 4050)
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 1500);
    pool.append_prefill_chunk_f32(0, d_k + static_cast<size_t>(1500) * kv_stride,
                                  d_v + static_cast<size_t>(1500) * kv_stride, 1500, 1500);
    pool.append_prefill_chunk_f32(0, d_k + static_cast<size_t>(3000) * kv_stride,
                                  d_v + static_cast<size_t>(3000) * kv_stride, 3000, 1050);
    verify_page_table_invariants(pool, 0, "t5_after_prefill_4050");

    // Materialize a slice spanning flushed + open-tail rows (3900..4050)
    pool.materialize_range_f16(0, 3900, 150, d_mk, d_mv);
    check_gpu(gpu::device_synchronize(), "t5 mat sync");
    std::vector<uint16_t> mk(static_cast<size_t>(150) * kv_stride);
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t5 d2h mk");
    const float mat_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.60f : 0.04f;
    float max_mat_err = 0.0f;
    for (size_t i = 0; i < mk.size(); ++i) {
        max_mat_err = std::max(max_mat_err,
                               std::fabs(f16_bits_to_f32(mk[i]) - h_k[static_cast<size_t>(3900) * kv_stride + i]));
    }
    expect_true(max_mat_err < mat_tol, "materialize_range_f16 accurate at 4050 tokens");

    pool.submit_lookahead_f32(0, d_q);
    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }
    pool.wait_layer_ready(0);
    pool.sync_background();
    expect_true(pool.seq_len(0) == 4096, "seq_len reached 4096");
    verify_page_table_invariants(pool, 0, "t5_after_decode_4096");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    std::vector<uint16_t> hot_v(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
    check_gpu(gpu::memcpy_sync(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t5 hv");

    const float v_max_tol  = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.55f : 0.03f;
    const float v_rmse_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.18f : 0.01f;
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t s_needle = c2g[static_cast<size_t>(h) * cfg.max_blocks() + needle_blk];
        const int32_t s_succ   = c2g[static_cast<size_t>(h) * cfg.max_blocks() + needle_blk + 1];
        expect_true(s_needle >= cfg.sink_blocks && s_needle < cfg.local_slot_start(),
                    "cold needle block 40 gathered to GPU hot slab");
        expect_true(s_succ >= cfg.sink_blocks && s_succ < cfg.local_slot_start(),
                    "needle successor block 41 co-fetched to GPU hot slab");
        if (s_needle >= 0) {
            float max_v_err = 0.0f;
            double sq_err = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
            const int64_t total_v = static_cast<int64_t>(cfg.block_size) * D;
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t off = (static_cast<size_t>(s_needle * cfg.block_size + t) * Hk + h) * D + d;
                    float got = f16_bits_to_f32(hot_v[off]);
                    float ref = (d % 2 == 0) ? 1.25f : -0.75f;
                    float diff = got - ref;
                    max_v_err = std::max(max_v_err, std::fabs(diff));
                    sq_err += static_cast<double>(diff) * diff;
                    dot += static_cast<double>(got) * ref;
                    n_got += static_cast<double>(got) * got;
                    n_ref += static_cast<double>(ref) * ref;
                }
            }
            const float rmse = static_cast<float>(std::sqrt(sq_err / static_cast<double>(total_v)));
            const float cos_sim = static_cast<float>(dot / (std::sqrt(n_got) * std::sqrt(n_ref)));
            expect_true(max_v_err < v_max_tol && rmse < v_rmse_tol && cos_sim > 0.985f,
                        "gathered needle V matches original within quant tolerance");
        }
    }

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 6: Metal Graph Capture & Multi-Step Replay Across Linear->Sparse & Block Boundaries ----
void test_metal_graph_replay(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool use_d_pos_ptr = true) {
    std::printf("Test 6: Metal Graph capture & replay across resident + block boundaries (idx=%s, host=%s, d_pos=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), use_d_pos_ptr ? "ext" : "internal");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);
    expect_true(graph_pool.is_using_uva(), "graph_pool uses UMA zero-copy UVA");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 240;   // starts BEFORE resident=256
    const int32_t steps = 64;        // pos=240..303: crosses 256 (linear->sparse!) + 272 + 288

    std::mt19937 rng(202604 + static_cast<int>(idx_mode) * 17);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(steps) * Hq * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t6 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
    float *d_out_e = nullptr, *d_out_g = nullptr;
    long long* d_pos = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t6 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t6 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t6 dq");
    check_gpu(gpu::malloc_device(&d_cur_k, kv_stride * sizeof(float)), "t6 dck");
    check_gpu(gpu::malloc_device(&d_cur_v, kv_stride * sizeof(float)), "t6 dcv");
    check_gpu(gpu::malloc_device(&d_cur_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 dcq");
    check_gpu(gpu::malloc_device(&d_out_e, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 oe");
    check_gpu(gpu::malloc_device(&d_out_g, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 og");
    check_gpu(gpu::malloc_device(&d_pos, sizeof(long long)), "t6 dpos");

    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t6 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t6 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t6 h2d q");

    eager_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    check_gpu(gpu::stream_synchronize(st), "t6 prefill sync");

    // Capture ONE fixed Metal graph for single-token BasinKV decode + attend + lookahead!
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    check_gpu(gpu::begin_capture(st), "t6 begin capture");
    graph_pool.append_decode_token_graph_f32(0, d_cur_k, d_cur_v, use_d_pos_ptr ? d_pos : nullptr, st);
    attend(d_cur_q, graph_pool.hot_k(0), graph_pool.hot_v(0), 0, 1, nullptr, 1, d_out_g, D, Hq, Hk, scale, st,
           0, 0, false, graph_pool.d_eff_pos(0), cfg.resident_tokens());
    graph_pool.submit_lookahead_graph_f32(0, d_cur_q, st);
    graph_pool.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t6 end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t6 instantiate");
    gpu::graph_destroy(graph);

    float max_diff = 0.0f;
    bool eff_pos_ok = true;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    for (int32_t s = 0; s < steps; ++s) {
        const long long pos = prefill_n + s;
        const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
        const size_t q_off  = static_cast<size_t>(s) * Hq * D;

        // Eager step
        eager_pool.append_decode_token_f32(0, d_k + kv_off, d_v + kv_off, static_cast<int32_t>(pos), st);
        attend(d_q + q_off, eager_pool.hot_k(0), eager_pool.hot_v(0), eager_pool.effective_pos(pos), 1,
               nullptr, 1, d_out_e, D, Hq, Hk, scale, st);
        eager_pool.submit_lookahead_f32(0, d_q + q_off, st);

        // Graph replay step (same graph across all 64 steps)
        check_gpu(gpu::memcpy_async(d_pos, &pos, sizeof(long long), gpu::kHostToDevice, st), "t6 pos");
        check_gpu(gpu::memcpy_async(d_cur_k, d_k + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t6 ck");
        check_gpu(gpu::memcpy_async(d_cur_v, d_v + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t6 cv");
        check_gpu(gpu::memcpy_async(d_cur_q, d_q + q_off, static_cast<size_t>(Hq) * D * sizeof(float), gpu::kDeviceToDevice, st), "t6 cq");
        graph_pool.mark_device_state_dirty();
        check_gpu(gpu::graph_launch(exec, st), "t6 launch");

        long long got_eff = -1;
        check_gpu(gpu::memcpy_async(&got_eff, graph_pool.d_eff_pos(0), sizeof(long long), gpu::kDeviceToHost, st), "t6 eff");
        check_gpu(gpu::memcpy_async(oe.data(), d_out_e, oe.size() * sizeof(float), gpu::kDeviceToHost, st), "t6 d2h oe");
        check_gpu(gpu::memcpy_async(og.data(), d_out_g, og.size() * sizeof(float), gpu::kDeviceToHost, st), "t6 d2h og");
        check_gpu(gpu::stream_synchronize(st), "t6 step sync");

        if (got_eff != eager_pool.effective_pos(pos)) eff_pos_ok = false;
        for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
    }
    expect_true(eff_pos_ok, "d_eff_pos updated accurately on every graph replay step");
    expect_true(max_diff < 1e-4f, "Metal graph replay matches eager decode across linear->sparse & block boundaries");

    graph_pool.sync_host_state(st);
    expect_true(graph_pool.seq_len(0) == prefill_n + steps, "graph_pool seq_len synced accurately");
    verify_page_table_invariants(graph_pool, 0, "t6_graph_final");
    verify_page_table_invariants(eager_pool, 0, "t6_eager_final");

    std::vector<int32_t> eg2c, ec2g, gg2c, gc2g;
    eager_pool.read_page_tables(0, eg2c, ec2g, st);
    graph_pool.read_page_tables(0, gg2c, gc2g, st);
    expect_true(eg2c == gg2c && ec2g == gc2g, "graph replay page tables match eager page tables exactly");

    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    gpu::free_device(d_pos);
    gpu::free_device(d_out_g);
    gpu::free_device(d_out_e);
    gpu::free_device(d_cur_q);
    gpu::free_device(d_cur_v);
    gpu::free_device(d_cur_k);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 7: Materialize, Truncate (short, intra-tail, cross-block), Reset, Export/Import FP16 ----
void test_truncate_materialize_export_import() {
    std::printf("Test 7: Materialize, truncate, reset, and export/import FP16 rows...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t total_n = 407;   // 25 full blocks + 7 open-tail rows

    std::mt19937 rng(55511);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = ud(rng);
        h_v[i] = ud(rng);
    }

    float *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t7 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t7 dv");
    check_gpu(gpu::malloc_device(&d_mk, h_k.size() * sizeof(uint16_t)), "t7 dmk");
    check_gpu(gpu::malloc_device(&d_mv, h_v.size() * sizeof(uint16_t)), "t7 dmv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t7 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t7 h2d v");

    // 7a: Short-context lossless truncate_layer check
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 120);
    pool.truncate_layer(0, 75);
    expect_true(pool.seq_len(0) == 75, "short-context truncate_layer sets seq_len=75");
    pool.reset_layer(0);
    expect_true(pool.seq_len(0) == 0, "reset_layer clears seq_len");

    // 7b: Long-context prefill + materialize + intra-tail truncate + cross-block truncate
    for (int32_t l = 0; l < cfg.n_layers; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, total_n);
    pool.materialize_range_f16(0, 0, total_n, d_mk, d_mv);
    check_gpu(gpu::device_synchronize(), "t7 mat sync");

    std::vector<uint16_t> mk(h_k.size()), mv(h_v.size());
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mk");
    check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mv");
    float max_err = 0.0f;
    for (size_t i = 0; i < h_k.size(); ++i) {
        max_err = std::max(max_err, std::fabs(f16_bits_to_f32(mk[i]) - h_k[i]));
        max_err = std::max(max_err, std::fabs(f16_bits_to_f32(mv[i]) - h_v[i]));
    }
    expect_true(max_err < 0.03f, "materialize_range_f16 reconstructs flushed + open-tail rows accurately");

    // Intra-tail rollback (407 -> 403, same block 25)
    pool.truncate_layer(0, 403);
    expect_true(pool.seq_len(0) == 403, "intra-tail truncate sets seq_len=403");
    verify_page_table_invariants(pool, 0, "t7_after_intra_tail_truncate");

    // Cross-block rollback (403 -> 305)
    pool.truncate_all(305);
    expect_true(pool.seq_len(0) == 305 && pool.seq_len(1) == 305, "truncate_all sets seq_len=305");
    verify_page_table_invariants(pool, 0, "t7_after_truncate");
    for (int32_t t = 305; t < 330; ++t) {
        for (int32_t l = 0; l < cfg.n_layers; ++l)
            pool.append_decode_token_f32(l, d_k + static_cast<size_t>(t) * kv_stride,
                                         d_v + static_cast<size_t>(t) * kv_stride, t);
    }
    verify_page_table_invariants(pool, 0, "t7_after_reappend");

    // Export 330 rows -> reset -> import 330 rows -> verify materialized parity
    std::vector<uint16_t> exp_k(static_cast<size_t>(330) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(330) * kv_stride);
    pool.export_rows_f16(0, 0, 330, exp_k.data(), exp_v.data());
    pool.reset_all();
    expect_true(pool.seq_len(0) == 0, "reset_all clears seq_len");
    pool.import_rows_f16(0, exp_k.data(), exp_v.data(), 0, 330);
    expect_true(pool.seq_len(0) == 330, "import_rows_f16 restores seq_len");
    verify_page_table_invariants(pool, 0, "t7_after_import");

    pool.materialize_range_f16(0, 0, 330, d_mk, d_mv);
    check_gpu(gpu::device_synchronize(), "t7 mat2 sync");
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, static_cast<size_t>(330) * kv_stride * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mk2");
    float imp_err = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(330) * kv_stride; ++i) {
        imp_err = std::max(imp_err, std::fabs(f16_bits_to_f32(mk[i]) - h_k[i]));
    }
    expect_true(imp_err < 0.05f, "export -> reset -> import preserves K values accurately");

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 8: Chunked attend() & attend_batch() with ml_out + merge_attn_piece() ----
void test_chunked_attention_ml_out() {
    std::printf("Test 8: Chunked attend() & attend_batch() with ml_out + merge_attn_piece() (FP16 & Q8_0, D=128 & D=256)...\n");
    struct Shape { int Hq, Hk, D; };
    const Shape shapes[] = {
        {8,  2, 128},
        {16, 2, 256},
    };
    constexpr int kTotalRows = 768;
    constexpr int kCuts[] = {0, 256, 512, kTotalRows};

    for (const Shape& sh : shapes) {
        const int Hq = sh.Hq, Hk = sh.Hk, D = sh.D;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t kv_row = static_cast<size_t>(Hk) * D;
        const size_t q_row  = static_cast<size_t>(Hq) * D;
        const size_t s_row  = kv_row / 32;
        const int max_n = 128;

        std::mt19937 rng(8800u + static_cast<unsigned>(D));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_k(static_cast<size_t>(kTotalRows) * kv_row);
        std::vector<float> h_v(static_cast<size_t>(kTotalRows) * kv_row);
        std::vector<float> h_q(static_cast<size_t>(max_n) * q_row);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = 2.0f * nd(rng);

        float *d_kf = nullptr, *d_vf = nullptr, *d_q = nullptr;
        uint16_t *d_k16 = nullptr, *d_v16 = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        float *d_ref = nullptr, *d_acc = nullptr, *d_piece = nullptr;
        float *d_acc_ml = nullptr, *d_piece_ml = nullptr;

        check_gpu(gpu::malloc_device(&d_kf, h_k.size() * sizeof(float)), "t8 dkf");
        check_gpu(gpu::malloc_device(&d_vf, h_v.size() * sizeof(float)), "t8 dvf");
        check_gpu(gpu::malloc_device(&d_q,  h_q.size() * sizeof(float)), "t8 dq");
        check_gpu(gpu::malloc_device(&d_k16, h_k.size() * sizeof(uint16_t)), "t8 dk16");
        check_gpu(gpu::malloc_device(&d_v16, h_v.size() * sizeof(uint16_t)), "t8 dv16");
        check_gpu(gpu::malloc_device(&d_kc, h_k.size() * sizeof(int8_t)), "t8 dkc");
        check_gpu(gpu::malloc_device(&d_vc, h_v.size() * sizeof(int8_t)), "t8 dvc");
        check_gpu(gpu::malloc_device(&d_ks, static_cast<size_t>(kTotalRows) * s_row * sizeof(uint16_t)), "t8 dks");
        check_gpu(gpu::malloc_device(&d_vs, static_cast<size_t>(kTotalRows) * s_row * sizeof(uint16_t)), "t8 dvs");
        check_gpu(gpu::malloc_device(&d_ref,      static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 ref");
        check_gpu(gpu::malloc_device(&d_acc,      static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 acc");
        check_gpu(gpu::malloc_device(&d_piece,    static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 piece");
        check_gpu(gpu::malloc_device(&d_acc_ml,   static_cast<size_t>(max_n) * Hq * 2 * sizeof(float)), "t8 acc_ml");
        check_gpu(gpu::malloc_device(&d_piece_ml, static_cast<size_t>(max_n) * Hq * 2 * sizeof(float)), "t8 piece_ml");

        check_gpu(gpu::memcpy_sync(d_kf, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d k");
        check_gpu(gpu::memcpy_sync(d_vf, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d v");
        check_gpu(gpu::memcpy_sync(d_q,  h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d q");

        store_f16(d_kf, d_k16, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_f16(d_vf, d_v16, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_q8(d_kf, d_kc, d_ks, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_q8(d_vf, d_vc, d_vs, static_cast<int>(kv_row), 0, kTotalRows, nullptr);

        for (bool use_q8 : {false, true}) {
            auto run_one = [&](bool use_batch, const float* q_ptr, int r0, int64_t pos, int n, bool whole,
                               float* out_ptr, float* ml_ptr) {
                const uint16_t* k16 = use_q8 ? nullptr : (d_k16 + static_cast<size_t>(r0) * kv_row);
                const uint16_t* v16 = use_q8 ? nullptr : (d_v16 + static_cast<size_t>(r0) * kv_row);
                const Kvq8 kq = use_q8 ? Kvq8{d_kc + static_cast<size_t>(r0) * kv_row,
                                              d_ks + static_cast<size_t>(r0) * s_row} : Kvq8{};
                const Kvq8 vq = use_q8 ? Kvq8{d_vc + static_cast<size_t>(r0) * kv_row,
                                              d_vs + static_cast<size_t>(r0) * s_row} : Kvq8{};
                if (use_batch) {
                    attend_batch(nullptr, q_ptr, k16, v16, pos, n, nullptr, 0, nullptr, out_ptr,
                                 D, Hq, Hk, scale, nullptr, 0, 0, whole, kq, vq,
                                 nullptr, nullptr, 0, nullptr, ml_ptr);
                } else {
                    attend(q_ptr, k16, v16, pos, n, nullptr, n, out_ptr,
                           D, Hq, Hk, scale, nullptr, 0, 0, whole, nullptr, 0, 0,
                           kq, vq, nullptr, 0, ml_ptr);
                }
            };

            // (a) Split attend() (n=8 < 32 -> poly_attention + poly_attention_join)
            // (b) Non-split attend() (n=40 >= 32 -> poly_attention)
            // (c) Flash attend_batch() (n=40, optimize=true -> poly_flash_g_*)
            // (d) Flash attend_batch() spanning chunk boundary (n=128 at pos=448 -> [448..576), optimize=true)
            // (e) Non-flash attend_batch() fallback (n=40, optimize=false -> attend(..., ml_out))
            struct Case { bool batch; bool opt; int n; int64_t pos; const char* tag; };
            const Case cases[] = {
                {false, false, 8,   kTotalRows - 8,  "attend_split"},
                {false, false, 40,  kTotalRows - 40, "attend_nonsplit"},
                {true,  true,  40,  kTotalRows - 40, "attend_batch_flash"},
                {true,  true,  128, 448,             "attend_batch_flash_span"},
                {true,  false, 40,  kTotalRows - 40, "attend_batch_fallback"},
            };

            const bool prev_opt = gpu::metal::optimize();
            for (const Case& c : cases) {
                gpu::metal::set_optimize(c.opt);
                const size_t n_vals = static_cast<size_t>(c.n) * q_row;
                run_one(c.batch, d_q, 0, c.pos, c.n, false, d_ref, nullptr);

                const int64_t total = c.pos + c.n;
                for (int p = 0; p < 3; ++p) {
                    const int r0 = kCuts[p];
                    if (r0 >= total) break;
                    const int m = static_cast<int>(std::min<int64_t>(total - r0, kCuts[p + 1] - r0));
                    const bool first_piece = (p == 0);
                    const int t0 = static_cast<int>(std::clamp<int64_t>(r0 - c.pos, 0, c.n));
                    const int t1 = static_cast<int>(std::clamp<int64_t>(r0 + m - c.pos, 0, c.n));
                    const int n_causal = t1 - t0;
                    const int n_full = c.n - t1;
                    if (n_causal > 0) {
                        float* dst_o  = first_piece ? (d_acc + static_cast<size_t>(t0) * q_row) : d_piece;
                        float* dst_ml = first_piece ? (d_acc_ml + 2 * static_cast<size_t>(t0) * Hq) : d_piece_ml;
                        run_one(c.batch, d_q + static_cast<size_t>(t0) * q_row, r0, (c.pos + t0) - r0,
                                n_causal, false, dst_o, dst_ml);
                        if (!first_piece) {
                            merge_attn_piece(d_acc + static_cast<size_t>(t0) * q_row,
                                             d_acc_ml + 2 * static_cast<size_t>(t0) * Hq,
                                             d_piece, d_piece_ml, n_causal, Hq, D, nullptr);
                        }
                    }
                    if (n_full > 0) {
                        float* dst_o  = first_piece ? (d_acc + static_cast<size_t>(t1) * q_row) : d_piece;
                        float* dst_ml = first_piece ? (d_acc_ml + 2 * static_cast<size_t>(t1) * Hq) : d_piece_ml;
                        run_one(c.batch, d_q + static_cast<size_t>(t1) * q_row, r0,
                                static_cast<int64_t>(m) - n_full, n_full, true, dst_o, dst_ml);
                        if (!first_piece) {
                            merge_attn_piece(d_acc + static_cast<size_t>(t1) * q_row,
                                             d_acc_ml + 2 * static_cast<size_t>(t1) * Hq,
                                             d_piece, d_piece_ml, n_full, Hq, D, nullptr);
                        }
                    }
                }
                check_gpu(gpu::device_synchronize(), "t8 sync");
                std::vector<float> h_ref(n_vals), h_acc(n_vals);
                check_gpu(gpu::memcpy_sync(h_ref.data(), d_ref, n_vals * sizeof(float), gpu::kDeviceToHost), "t8 d2h ref");
                check_gpu(gpu::memcpy_sync(h_acc.data(), d_acc, n_vals * sizeof(float), gpu::kDeviceToHost), "t8 d2h acc");

                float max_diff = 0.0f;
                bool any_nan = false;
                for (size_t i = 0; i < n_vals; ++i) {
                    if (!std::isfinite(h_acc[i])) any_nan = true;
                    max_diff = std::max(max_diff, std::fabs(h_acc[i] - h_ref[i]));
                }
                if (any_nan || max_diff >= 1e-3f) {
                    std::fprintf(stderr, "  t8 mismatch D=%d q8=%d case=%s max_diff=%.6e nan=%d\n",
                                 D, use_q8 ? 1 : 0, c.tag, max_diff, any_nan ? 1 : 0);
                }
                expect_true(!any_nan && max_diff < 1e-3f, "chunked ml_out + merge_attn_piece matches full attention (< 1e-3)");
            }

            // Empty-key piece sentinel check: whole=true with pos=-n -> hi = -1 < lo = 0 -> [-INFINITY, 0.0f], out=0.0f
            gpu::metal::set_optimize(true);
            for (bool use_batch : {false, true}) {
                const int n_emp = 8;
                run_one(use_batch, d_q, 0, -n_emp, n_emp, true, d_piece, d_piece_ml);
                check_gpu(gpu::device_synchronize(), "t8 empty sync");
                std::vector<float> emp_o(static_cast<size_t>(n_emp) * q_row);
                std::vector<float> emp_ml(static_cast<size_t>(n_emp) * Hq * 2);
                check_gpu(gpu::memcpy_sync(emp_o.data(), d_piece, emp_o.size() * sizeof(float), gpu::kDeviceToHost), "t8 emp o");
                check_gpu(gpu::memcpy_sync(emp_ml.data(), d_piece_ml, emp_ml.size() * sizeof(float), gpu::kDeviceToHost), "t8 emp ml");
                bool emp_ok = true;
                for (float v : emp_o) if (v != 0.0f) emp_ok = false;
                for (size_t i = 0; i < emp_ml.size(); i += 2) {
                    if (!(std::isinf(emp_ml[i]) && emp_ml[i] < 0.0f) || emp_ml[i + 1] != 0.0f) emp_ok = false;
                }
                expect_true(emp_ok, "empty-key attention piece emits out=0 and ml=[-INFINITY, 0]");
            }
            gpu::metal::set_optimize(prev_opt);
        }

        gpu::free_device(d_piece_ml);
        gpu::free_device(d_acc_ml);
        gpu::free_device(d_piece);
        gpu::free_device(d_acc);
        gpu::free_device(d_ref);
        gpu::free_device(d_vs);
        gpu::free_device(d_ks);
        gpu::free_device(d_vc);
        gpu::free_device(d_kc);
        gpu::free_device(d_v16);
        gpu::free_device(d_k16);
        gpu::free_device(d_q);
        gpu::free_device(d_vf);
        gpu::free_device(d_kf);
    }
}

// ---- Test 9: cap_override=64 > cfg.transfer_cap=8 (UVA & non-UVA, eager / select / graph) ----
void test_cap_override_exceeds_transfer_cap(bool disable_uva) {
    std::printf("Test 9: cap_override=64 > cfg.transfer_cap=8 (seq_len=4096, uva=%s)...\n",
                disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    basinkv_partition_window(2048, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
    cfg.max_seq_len = 4096;
    cfg.transfer_cap = 8;
    cfg.index_mode = BasinIndexMode::kQuestInt8;
    cfg.host_quant = BasinHostQuant::kInt8;
    cfg.disable_uva = disable_uva;

    expect_true(cfg.resident_tokens() == 2048 && cfg.sparse_blocks == 112,
                "cap_override test uses resident_tokens=2048, sparse_blocks=112");

    BasinKvPool pool;
    pool.init(cfg);
    expect_true(pool.is_using_uva() == !disable_uva, "cap_override test UVA mode matches config");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t seq_len = 4096;   // 256 blocks: sink=[0..3], cold=[4..131], initial sparse=[132..243], local=[244..255]
    const int32_t M = cfg.max_blocks();

    std::mt19937 rng(91001 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Plant 64 strongly aligned cold blocks [4..67] so a single cap_override=64 lookahead admits > 8 blocks/head.
    const int32_t G = Hq / Hk;
    for (int32_t b = 4; b < 68; ++b) {
        const float v_even = 0.5f + 0.01f * static_cast<float>(b);
        const float v_odd  = -0.25f - 0.01f * static_cast<float>(b);
        for (int32_t t = 0; t < cfg.block_size; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D + d;
                    h_k[idx] = 5.0f * h_q[static_cast<size_t>(h * G) * D + d];
                    h_v[idx] = (d % 2 == 0) ? v_even : v_odd;
                }
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t9 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t9 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t9 dq");
    check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "t9 ds");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t9 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t9 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t9 h2d q");

    auto verify_gathered_cold_v = [&](const char* label) {
        std::vector<int32_t> g2c, c2g;
        pool.read_page_tables(0, g2c, c2g);
        std::vector<uint16_t> hot_v(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
        check_gpu(gpu::memcpy_sync(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), label);
        int32_t admitted_planted = 0;
        float max_v_err = 0.0f;
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t b = 4; b < 68; ++b) {
                const int32_t s = c2g[static_cast<size_t>(h) * M + b];
                if (s < cfg.sink_blocks || s >= cfg.local_slot_start()) continue;
                ++admitted_planted;
                const float v_even = 0.5f + 0.01f * static_cast<float>(b);
                const float v_odd  = -0.25f - 0.01f * static_cast<float>(b);
                for (int32_t t = 0; t < cfg.block_size; ++t) {
                    for (int32_t d = 0; d < D; ++d) {
                        const size_t off = (static_cast<size_t>(s * cfg.block_size + t) * Hk + h) * D + d;
                        const float got = f16_bits_to_f32(hot_v[off]);
                        const float ref = (d % 2 == 0) ? v_even : v_odd;
                        max_v_err = std::max(max_v_err, std::fabs(got - ref));
                    }
                }
            }
        }
        expect_true(admitted_planted > 8 * Hk, "cap_override=64 admitted > 8 planted cold blocks per head");
        expect_true(max_v_err < 0.03f, "cap_override=64 gathered cold V values accurately without corruption");
    };

    // 9a: submit_lookahead_f32(..., cap_override=64)
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
    pool.submit_lookahead_f32(0, d_q, nullptr, /*cap_override=*/64);
    check_gpu(gpu::device_synchronize(), "t9a sync");
    verify_page_table_invariants(pool, 0, disable_uva ? "t9a_non_uva" : "t9a_uva");
    const uint64_t adm1 = pool.read_admitted_count(0);
    expect_true(adm1 > static_cast<uint64_t>(8 * Hk),
                "submit_lookahead_f32(cap_override=64) admitted > 8 blocks per head");
    verify_gathered_cold_v("t9a_hv");

    // 9b: run_select_from_scores(..., cap_override=64) targeting a disjoint set of 64 cold blocks [68..131]
    std::vector<float> h_scores(static_cast<size_t>(Hk) * M, 0.0f);
    for (int32_t h = 0; h < Hk; ++h) {
        float* row = h_scores.data() + static_cast<size_t>(h) * M;
        for (int32_t b = 68; b < 132; ++b) row[b] = 200.0f - static_cast<float>(b - 68);
    }
    check_gpu(gpu::memcpy_sync(d_scores, h_scores.data(), h_scores.size() * sizeof(float), gpu::kHostToDevice), "t9b h2d sc");
    pool.run_select_from_scores(0, d_scores, cfg.sink_blocks, 244, /*step=*/50, /*cap_override=*/64);
    check_gpu(gpu::device_synchronize(), "t9b sync");
    verify_page_table_invariants(pool, 0, disable_uva ? "t9b_non_uva" : "t9b_uva");
    const uint64_t adm2 = pool.read_admitted_count(0);
    expect_true(adm2 - adm1 > static_cast<uint64_t>(8 * Hk),
                "run_select_from_scores(cap_override=64) admitted > 8 blocks per head");

    // 9c: submit_lookahead_graph_f32(..., cap_override=64)
    if (disable_uva) {
        expect_throws([&] { pool.submit_lookahead_graph_f32(0, d_q, nullptr, 64); },
                      "submit_lookahead_graph_f32 requires UVA in non-UVA mode");
    } else {
        pool.reset_all();
        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
        check_gpu(gpu::device_synchronize(), "t9c prefill sync");

        gpu::Stream st = nullptr;
        gpu::Graph graph = nullptr;
        gpu::GraphExec exec = nullptr;
        check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t9c stream");
        check_gpu(gpu::begin_capture(st), "t9c begin capture");
        pool.submit_lookahead_graph_f32(0, d_q, st, /*cap_override=*/64);
        pool.join_bg_in_capture(st);
        check_gpu(gpu::end_capture(st, &graph), "t9c end capture");
        check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t9c instantiate");
        gpu::graph_destroy(graph);

        pool.mark_device_state_dirty();
        check_gpu(gpu::graph_launch(exec, st), "t9c launch");
        check_gpu(gpu::stream_synchronize(st), "t9c sync");
        pool.sync_host_state(st);
        verify_page_table_invariants(pool, 0, "t9c_graph_uva");
        const uint64_t adm_g = pool.read_admitted_count(0, st);
        expect_true(adm_g > static_cast<uint64_t>(8 * Hk),
                    "submit_lookahead_graph_f32(cap_override=64) admitted > 8 blocks per head");
        verify_gathered_cold_v("t9c_hv");

        gpu::graph_exec_destroy(exec);
        gpu::stream_destroy(st);
    }

    gpu::free_device(d_scores);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 10: Inkling 2 BasinKV Metal support (d_gpu_to_cpu, null-cache ink_qkv/win, hot_cap ink_attend) ----
void test_inkling2_basinkv_metal() {
    std::printf("Test 10: Inkling 2 BasinKV Metal (d_gpu_to_cpu, ink_qkv null cache, ink_attend hot_cap)...\n");
    const int Hq = 6, Hk = 2, D = 128, n_rel = 16, extent = 64;
    const int hot_cap = 256;  // W = 16 blocks, B = 16
    const int W = hot_cap / 16;

    // 10a. ink_qkv and ink_qkv_win with keys=nullptr, vals=nullptr match non-null cache call on Q/K/V/R/conv-state.
    {
        const int taps = 4, rows = 3;
        std::mt19937 rng(1001);
        std::normal_distribution<float> nd(0.f, 0.5f);
        auto make_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = nd(rng);
            return v;
        };
        const auto h_q0 = make_vec(size_t(rows) * Hq * D);
        const auto h_r0 = make_vec(size_t(rows) * Hq * n_rel);
        const auto h_kr = make_vec(size_t(rows) * Hk * D);
        const auto h_vr = make_vec(size_t(rows) * Hk * D);
        const auto h_ks0 = make_vec(size_t(taps - 1) * Hk * D);
        const auto h_vs0 = make_vec(size_t(taps - 1) * Hk * D);
        const auto h_kw = make_vec(size_t(Hk) * D * taps);
        const auto h_vw = make_vec(size_t(Hk) * D * taps);

        auto run_qkv = [&](bool win, bool null_cache, std::vector<float>& out_q, std::vector<float>& out_k,
                           std::vector<float>& out_v, std::vector<float>& out_r, std::vector<float>& out_ks) {
            const int nr = win ? rows : 1;
            float *dq = nullptr, *dr = nullptr, *dkr = nullptr, *dvr = nullptr;
            float *dks = nullptr, *dvs = nullptr, *dkw = nullptr, *dvw = nullptr;
            float *dk = nullptr, *dv = nullptr;
            uint16_t *dkeys = nullptr, *dvals = nullptr;
            check_gpu(gpu::malloc_device(&dq, size_t(nr) * Hq * D * sizeof(float)), "t10 q");
            check_gpu(gpu::malloc_device(&dr, size_t(nr) * Hq * n_rel * sizeof(float)), "t10 r");
            check_gpu(gpu::malloc_device(&dkr, size_t(nr) * Hk * D * sizeof(float)), "t10 kr");
            check_gpu(gpu::malloc_device(&dvr, size_t(nr) * Hk * D * sizeof(float)), "t10 vr");
            check_gpu(gpu::malloc_device(&dks, h_ks0.size() * sizeof(float)), "t10 ks");
            check_gpu(gpu::malloc_device(&dvs, h_vs0.size() * sizeof(float)), "t10 vs");
            check_gpu(gpu::malloc_device(&dkw, h_kw.size() * sizeof(float)), "t10 kw");
            check_gpu(gpu::malloc_device(&dvw, h_vw.size() * sizeof(float)), "t10 vw");
            check_gpu(gpu::malloc_device(&dk, size_t(nr) * Hk * D * sizeof(float)), "t10 k");
            check_gpu(gpu::malloc_device(&dv, size_t(nr) * Hk * D * sizeof(float)), "t10 v");
            if (!null_cache) {
                check_gpu(gpu::malloc_device(&dkeys, size_t(32) * Hk * D * sizeof(uint16_t)), "t10 keys");
                check_gpu(gpu::malloc_device(&dvals, size_t(32) * Hk * D * sizeof(uint16_t)), "t10 vals");
            }
            check_gpu(gpu::memcpy_sync(dq, h_q0.data(), size_t(nr) * Hq * D * sizeof(float), gpu::kHostToDevice), "t10 h2d q");
            check_gpu(gpu::memcpy_sync(dr, h_r0.data(), size_t(nr) * Hq * n_rel * sizeof(float), gpu::kHostToDevice), "t10 h2d r");
            check_gpu(gpu::memcpy_sync(dkr, h_kr.data(), size_t(nr) * Hk * D * sizeof(float), gpu::kHostToDevice), "t10 h2d kr");
            check_gpu(gpu::memcpy_sync(dvr, h_vr.data(), size_t(nr) * Hk * D * sizeof(float), gpu::kHostToDevice), "t10 h2d vr");
            check_gpu(gpu::memcpy_sync(dks, h_ks0.data(), h_ks0.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d ks");
            check_gpu(gpu::memcpy_sync(dvs, h_vs0.data(), h_vs0.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d vs");
            check_gpu(gpu::memcpy_sync(dkw, h_kw.data(), h_kw.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d kw");
            check_gpu(gpu::memcpy_sync(dvw, h_vw.data(), h_vw.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d vw");

            InkQkv q{};
            q.q = dq; q.r = dr; q.kraw = dkr; q.vraw = dvr;
            q.kstate = dks; q.vstate = dvs; q.kw = dkw; q.vw = dvw;
            q.k = dk; q.v = dv; q.keys = dkeys; q.vals = dvals;
            q.n_head = Hq; q.n_kv = Hk; q.dim = D; q.n_rel = n_rel; q.taps = taps;
            q.pos = 5; q.qk_thr = 4.0f; q.rel_thr = 4.0f; q.alpha = 0.0f; q.floor = 1.0f; q.eps = 1e-6f;
            if (win) ink_qkv_win(q, nr, nullptr, nullptr, 0, 0, nullptr);
            else ink_qkv(q, nullptr);
            check_gpu(gpu::device_synchronize(), "t10 qkv sync");

            out_q.resize(size_t(nr) * Hq * D);
            out_k.resize(size_t(nr) * Hk * D);
            out_v.resize(size_t(nr) * Hk * D);
            out_r.resize(size_t(nr) * Hq * n_rel);
            out_ks.resize(h_ks0.size());
            check_gpu(gpu::memcpy_sync(out_q.data(), dq, out_q.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h q");
            check_gpu(gpu::memcpy_sync(out_k.data(), dk, out_k.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h k");
            check_gpu(gpu::memcpy_sync(out_v.data(), dv, out_v.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h v");
            check_gpu(gpu::memcpy_sync(out_r.data(), dr, out_r.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h r");
            check_gpu(gpu::memcpy_sync(out_ks.data(), dks, out_ks.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h ks");

            if (dvals) gpu::free_device(dvals);
            if (dkeys) gpu::free_device(dkeys);
            gpu::free_device(dv); gpu::free_device(dk);
            gpu::free_device(dvw); gpu::free_device(dkw);
            gpu::free_device(dvs); gpu::free_device(dks);
            gpu::free_device(dvr); gpu::free_device(dkr);
            gpu::free_device(dr); gpu::free_device(dq);
        };
        for (bool win : {false, true}) {
            std::vector<float> q1, k1, v1, r1, ks1, q2, k2, v2, r2, ks2;
            run_qkv(win, false, q1, k1, v1, r1, ks1);
            run_qkv(win, true, q2, k2, v2, r2, ks2);
            expect_true(q1 == q2 && k1 == k2 && v1 == v2 && r1 == r2 && ks1 == ks2,
                        win ? "ink_qkv_win(keys=null, vals=null) matches non-null cache bit-identically"
                            : "ink_qkv(keys=null, vals=null) matches non-null cache bit-identically");
        }
    }

    // 10b. End-to-end BasinKvPool (rope_dim=0, D=128) + ink_attend(hot_cap, hot_eff_pos, hot_slot_blk)
    //      verified against exact CPU FP32 reference in BOTH short-context (empty splits) AND sparse steady-state!
    {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 0;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 6;  // W = 16 -> resident_tokens = 256
        cfg.max_seq_len = 1024;
        cfg.transfer_cap = 4;
        cfg.index_mode = BasinIndexMode::kSphereInt4;
        cfg.host_quant = BasinHostQuant::kWhtInt4;

        BasinKvPool pool;
        pool.init(cfg);
        expect_true(pool.d_gpu_to_cpu(0) != nullptr, "BasinKvPool::d_gpu_to_cpu(0) is non-null");

        std::mt19937 rng(1002);
        std::normal_distribution<float> nd(0.f, 0.35f);
        auto make_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = nd(rng);
            return v;
        };

        const int total_prefill = 512;
        const auto h_k_all = make_vec(size_t(total_prefill + 4) * Hk * D);
        const auto h_v_all = make_vec(size_t(total_prefill + 4) * Hk * D);
        const auto h_q = make_vec(size_t(Hq) * D);
        const auto h_r = make_vec(size_t(Hq) * n_rel);
        const auto h_sink = make_vec(size_t(Hq));
        const auto h_rel = make_vec(size_t(extent) * n_rel);
        const auto h_gate = make_vec(size_t(Hq) * D);

        float *dk = nullptr, *dv = nullptr, *dq = nullptr, *dr = nullptr, *dsink = nullptr, *drel = nullptr, *dgate = nullptr, *dout = nullptr;
        check_gpu(gpu::malloc_device(&dk, h_k_all.size() * sizeof(float)), "t10b dk");
        check_gpu(gpu::malloc_device(&dv, h_v_all.size() * sizeof(float)), "t10b dv");
        check_gpu(gpu::malloc_device(&dq, h_q.size() * sizeof(float)), "t10b dq");
        check_gpu(gpu::malloc_device(&dr, h_r.size() * sizeof(float)), "t10b dr");
        check_gpu(gpu::malloc_device(&dsink, h_sink.size() * sizeof(float)), "t10b dsink");
        check_gpu(gpu::malloc_device(&drel, h_rel.size() * sizeof(float)), "t10b drel");
        check_gpu(gpu::malloc_device(&dgate, h_gate.size() * sizeof(float)), "t10b dgate");
        check_gpu(gpu::malloc_device(&dout, size_t(Hq) * D * sizeof(float)), "t10b dout");
        check_gpu(gpu::memcpy_sync(dk, h_k_all.data(), h_k_all.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d k");
        check_gpu(gpu::memcpy_sync(dv, h_v_all.data(), h_v_all.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d v");
        check_gpu(gpu::memcpy_sync(dq, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d q");
        check_gpu(gpu::memcpy_sync(dr, h_r.data(), h_r.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d r");
        check_gpu(gpu::memcpy_sync(dsink, h_sink.data(), h_sink.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d sink");
        check_gpu(gpu::memcpy_sync(drel, h_rel.data(), h_rel.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d rel");
        check_gpu(gpu::memcpy_sync(dgate, h_gate.data(), h_gate.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d gate");

        auto check_ink_hot_parity = [&](int64_t logical_pos, const char* label) {
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables(0, g2c, c2g);
            std::vector<int32_t> g2c_dev(size_t(Hk) * W);
            check_gpu(gpu::memcpy_sync(g2c_dev.data(), pool.d_gpu_to_cpu(0), g2c_dev.size() * sizeof(int32_t), gpu::kDeviceToHost), "t10b g2c");
            expect_true(g2c_dev == g2c, "d_gpu_to_cpu() device table matches read_page_tables()");

            long long eff_pos = -1;
            check_gpu(gpu::memcpy_sync(&eff_pos, pool.d_eff_pos(0), sizeof(long long), gpu::kDeviceToHost), "t10b eff_pos");
            expect_true(eff_pos == pool.effective_pos(logical_pos), "d_eff_pos matches effective_pos");

            InkAttn a{};
            a.q = dq; a.r = dr; a.sink = dsink;
            a.keys = pool.hot_k(0); a.vals = pool.hot_v(0);
            a.rel_bias = drel; a.gate = dgate; a.out = dout;
            a.pos = logical_pos; a.rows = 1;
            a.n_head = Hq; a.n_kv = Hk; a.dim = D; a.n_rel = n_rel; a.extent = extent;
            a.scale = 1.0f / std::sqrt(float(D));
            a.hot_cap = hot_cap;
            a.hot_eff_pos = pool.d_eff_pos(0);
            a.hot_slot_blk = pool.d_gpu_to_cpu(0);
            ink_attend(a, nullptr);
            check_gpu(gpu::device_synchronize(), "t10b ink_attend sync");

            std::vector<float> gpu_out(size_t(Hq) * D);
            check_gpu(gpu::memcpy_sync(gpu_out.data(), dout, gpu_out.size() * sizeof(float), gpu::kDeviceToHost), "t10b d2h out");
            std::vector<uint16_t> hot_k(size_t(hot_cap) * Hk * D), hot_v(size_t(hot_cap) * Hk * D);
            check_gpu(gpu::memcpy_sync(hot_k.data(), pool.hot_k(0), hot_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10b hk");
            check_gpu(gpu::memcpy_sync(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10b hv");

            const int per = Hq / Hk;
            const int nk = int(eff_pos + 1);
            double max_err = 0.0;
            for (int h = 0; h < Hq; ++h) {
                const int g = h / per;
                std::vector<double> scores(nk);
                double m = 0.0;  // extra sink term of score 0
                for (int j = 0; j < nk; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const float kv = f16_bits_to_f32(hot_k[(size_t(j) * Hk + g) * D + d]);
                        dot += double(h_q[size_t(h) * D + d]) * double(a.scale) * double(kv);
                    }
                    const int blk = g2c[size_t(g) * W + size_t(j >> 4)];
                    const int64_t dist = blk >= 0 ? (logical_pos - (int64_t(blk) * 16 + (j & 15))) : int64_t(extent);
                    if (dist >= 0 && dist < extent) {
                        for (int k = 0; k < n_rel; ++k) {
                            dot += double(h_r[size_t(h) * n_rel + k]) * double(h_rel[size_t(dist) * n_rel + k]);
                        }
                    }
                    dot -= double(h_sink[h]);
                    scores[j] = dot;
                    m = std::max(m, dot);
                }
                double denom = std::exp(-m);
                std::vector<double> acc(D, 0.0);
                for (int j = 0; j < nk; ++j) {
                    const double w = std::exp(scores[j] - m);
                    denom += w;
                    for (int d = 0; d < D; ++d) {
                        const float vv = f16_bits_to_f32(hot_v[(size_t(j) * Hk + g) * D + d]);
                        acc[d] += w * double(vv);
                    }
                }
                for (int d = 0; d < D; ++d) {
                    const double gval = 1.0 / (1.0 + std::exp(-double(h_gate[size_t(h) * D + d])));
                    const double ref = (acc[d] / denom) * gval;
                    max_err = std::max(max_err, std::abs(ref - double(gpu_out[size_t(h) * D + d])));
                }
            }
            if (max_err > 1e-4) {
                std::fprintf(stderr, "FAIL [%s]: ink_attend hot_cap max_err=%.6e\n", label, max_err);
                ++g_failures;
            }
        };

        // Short context (pos=37 < hot_cap=256): exercises empty splits when keys=256 -> splits > 1
        pool.append_prefill_chunk_f32(0, dk, dv, 0, 37, nullptr);
        pool.append_decode_token_f32(0, dk + size_t(37) * Hk * D, dv + size_t(37) * Hk * D, 37, nullptr);
        check_ink_hot_parity(37, "t10b_short_37");

        // Sparse steady-state (pos=513 > hot_cap=256): exercises lookahead + non-monotonic gpu_to_cpu distances
        pool.reset_all(nullptr);
        pool.append_prefill_chunk_f32(0, dk, dv, 0, total_prefill, nullptr);
        pool.submit_lookahead_f32(0, dq, nullptr, 8);
        for (int p = total_prefill; p < total_prefill + 3; ++p) {
            pool.append_decode_token_f32(0, dk + size_t(p) * Hk * D, dv + size_t(p) * Hk * D, p, nullptr);
            check_ink_hot_parity(p, p == total_prefill ? "t10b_sparse_512" : "t10b_sparse_next");
            pool.submit_lookahead_f32(0, dq, nullptr);
        }

        gpu::free_device(dout); gpu::free_device(dgate); gpu::free_device(drel);
        gpu::free_device(dsink); gpu::free_device(dr); gpu::free_device(dq);
        gpu::free_device(dv); gpu::free_device(dk);
    }
}

// ---- Test 11: Multi-sequence isolation + reset_seq + truncate_seq (4 heterogeneous seqs up to 4096) ----
void test_multi_seq_isolation_reset_truncate(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 10: Multi-seq isolation, reset_seq & truncate_seq (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_seqs = 4;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;   // W = 16, resident_tokens = 256
    cfg.max_seq_len = 4608;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);
    expect_true(pool.is_using_uva() == !disable_uva, "t10 UVA flag matches config");

    // Out-of-range sequence index checks
    expect_throws([&] { pool.reset_seq(-1); }, "reset_seq(-1) throws");
    expect_throws([&] { pool.reset_seq(4); }, "reset_seq(n_seqs) throws");
    expect_throws([&] { pool.truncate_seq(4, 10); }, "truncate_seq(n_seqs) throws");
    expect_throws([&] { pool.copy_seq(0, 4); }, "copy_seq out-of-range dst throws");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t G = Hq / Hk;
    // Heterogeneous target lengths:
    //   seq 0: short (< 256)
    //   seq 1: crosses W*B=256 boundary during decode (240 + 36 = 276)
    //   seq 2: medium sparse (464 + 36 = 500) with planted needle at block 10
    //   seq 3: long 4096 (4060 + 36 = 4096) with planted needle at block 40
    const int32_t prefill_n[4] = {100, 240, 464, 4060};
    const int32_t decode_n[4]  = {20,  36,  36,  36};
    const int32_t total_n[4]   = {120, 276, 500, 4096};
    const int32_t needle_blk[4] = {-1, -1, 10, 40};

    std::mt19937 rng(10101 + static_cast<int>(idx_mode) * 19 + static_cast<int>(hq_mode) * 7 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);

    std::vector<float> h_k[4][2], h_v[4][2], h_q[4][2];
    float *d_k[4][2]{}, *d_v[4][2]{}, *d_q[4][2]{};

    for (int32_t s = 0; s < 4; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            h_k[s][l].resize(static_cast<size_t>(total_n[s]) * kv_stride);
            h_v[s][l].resize(static_cast<size_t>(total_n[s]) * kv_stride);
            h_q[s][l].resize(static_cast<size_t>(Hq) * D);
            for (float& x : h_k[s][l]) x = nd(rng);
            for (float& x : h_v[s][l]) x = nd(rng);
            for (float& x : h_q[s][l]) x = nd(rng);

            if (needle_blk[s] >= 0) {
                const float v_tag = 0.75f + 0.25f * static_cast<float>(s) + 0.125f * static_cast<float>(l);
                for (int32_t t = 0; t < cfg.block_size; ++t) {
                    for (int32_t h = 0; h < Hk; ++h) {
                        for (int32_t d = 0; d < D; ++d) {
                            const size_t idx = (static_cast<size_t>(needle_blk[s] * cfg.block_size + t) * Hk + h) * D + d;
                            h_k[s][l][idx] = 4.5f * h_q[s][l][static_cast<size_t>(h * G) * D + d];
                            h_v[s][l][idx] = (d % 2 == 0) ? v_tag : -v_tag * 0.5f;
                        }
                    }
                }
            }

            check_gpu(gpu::malloc_device(&d_k[s][l], h_k[s][l].size() * sizeof(float)), "t10 dk");
            check_gpu(gpu::malloc_device(&d_v[s][l], h_v[s][l].size() * sizeof(float)), "t10 dv");
            check_gpu(gpu::malloc_device(&d_q[s][l], h_q[s][l].size() * sizeof(float)), "t10 dq");
            check_gpu(gpu::memcpy_sync(d_k[s][l], h_k[s][l].data(), h_k[s][l].size() * sizeof(float), gpu::kHostToDevice), "t10 h2d k");
            check_gpu(gpu::memcpy_sync(d_v[s][l], h_v[s][l].data(), h_v[s][l].size() * sizeof(float), gpu::kHostToDevice), "t10 h2d v");
            check_gpu(gpu::memcpy_sync(d_q[s][l], h_q[s][l].data(), h_q[s][l].size() * sizeof(float), gpu::kHostToDevice), "t10 h2d q");
        }
    }

    // Interleaved chunked prefill across all 4 sequences & 2 layers
    int32_t cur[4] = {0, 0, 0, 0};
    const int32_t chunk_sz = 1000;
    bool any_left = true;
    while (any_left) {
        any_left = false;
        for (int32_t s = 0; s < 4; ++s) {
            if (cur[s] >= prefill_n[s]) continue;
            any_left = true;
            const int32_t take = std::min(chunk_sz, prefill_n[s] - cur[s]);
            for (int32_t l = 0; l < 2; ++l) {
                const size_t off = static_cast<size_t>(cur[s]) * kv_stride;
                pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l] + off, d_v[s][l] + off, cur[s], take);
            }
            cur[s] += take;
        }
    }

    // Interleaved single-token decode + lookahead across all 4 sequences
    const int32_t max_dec = 36;
    for (int32_t step = 0; step < max_dec; ++step) {
        for (int32_t l = 0; l < 2; ++l) {
            for (int32_t s = 0; s < 4; ++s) {
                if (step >= decode_n[s]) continue;
                const int32_t pos = prefill_n[s] + step;
                const size_t off = static_cast<size_t>(pos) * kv_stride;
                pool.append_decode_token_seq_f32(s, l, d_k[s][l] + off, d_v[s][l] + off, pos);
                pool.submit_lookahead_seq_f32(s, l, d_q[s][l]);
            }
        }
    }
    check_gpu(gpu::device_synchronize(), "t10 decode sync");

    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_mk, static_cast<size_t>(4096) * kv_stride * sizeof(uint16_t)), "t10 dmk");
    check_gpu(gpu::malloc_device(&d_mv, static_cast<size_t>(4096) * kv_stride * sizeof(uint16_t)), "t10 dmv");

    // Verify lengths, page table invariants, materialized accuracy, and needle admissions for every (seq, layer)
    for (int32_t s = 0; s < 4; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            expect_true(pool.seq_len_seq(s, l) == total_n[s], "t10 seq_len matches");
            verify_page_table_invariants_seq(pool, s, l, "t10_post_decode");

            pool.materialize_range_seq_f16(s, l, 0, total_n[s], d_mk, d_mv);
            check_gpu(gpu::device_synchronize(), "t10 mat sync");
            std::vector<uint16_t> mk(static_cast<size_t>(total_n[s]) * kv_stride);
            std::vector<uint16_t> mv(static_cast<size_t>(total_n[s]) * kv_stride);
            check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10 d2h mk");
            check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10 d2h mv");

            bool mat_ok = true;
            const bool is_int4 = (hq_mode == BasinHostQuant::kWhtInt4);
            const float abs_tol = is_int4 ? 0.10f : 0.008f;
            const float rel_tol = is_int4 ? 1.00f : 0.006f;
            const float rel_l2_tol = is_int4 ? 0.25f : 0.02f;
            for (int32_t row = 0; row < total_n[s]; ++row) {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t base = (static_cast<size_t>(row) * Hk + h) * D;
                    float k_amax = 0.0f, v_amax = 0.0f, k_err = 0.0f, v_err = 0.0f;
                    double k_sq = 0.0, k_esq = 0.0, v_sq = 0.0, v_esq = 0.0;
                    for (int32_t d = 0; d < D; ++d) {
                        const float rk = h_k[s][l][base + d];
                        const float rv = h_v[s][l][base + d];
                        const float dk = f16_bits_to_f32(mk[base + d]) - rk;
                        const float dv = f16_bits_to_f32(mv[base + d]) - rv;
                        k_amax = std::max(k_amax, std::fabs(rk));
                        v_amax = std::max(v_amax, std::fabs(rv));
                        k_err = std::max(k_err, std::fabs(dk));
                        v_err = std::max(v_err, std::fabs(dv));
                        k_sq += static_cast<double>(rk) * rk;
                        k_esq += static_cast<double>(dk) * dk;
                        v_sq += static_cast<double>(rv) * rv;
                        v_esq += static_cast<double>(dv) * dv;
                    }
                    const float k_rl2 = static_cast<float>(std::sqrt(k_esq) / (std::sqrt(k_sq) + 1e-6));
                    const float v_rl2 = static_cast<float>(std::sqrt(v_esq) / (std::sqrt(v_sq) + 1e-6));
                    if (k_err > abs_tol + rel_tol * k_amax || v_err > abs_tol + rel_tol * v_amax ||
                        k_rl2 > rel_l2_tol || v_rl2 > rel_l2_tol) {
                        mat_ok = false;
                        break;
                    }
                }
                if (!mat_ok) break;
            }
            expect_true(mat_ok, "t10 materialized K/V matches sequence's own data with zero bleed");

            if (needle_blk[s] >= 0) {
                std::vector<int32_t> g2c, c2g;
                pool.read_page_tables_seq(s, l, g2c, c2g);
                std::vector<uint16_t> hv(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
                check_gpu(gpu::memcpy_sync(hv.data(), pool.hot_v_seq(s, l), hv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10 hv");
                const float v_tag = 0.75f + 0.25f * static_cast<float>(s) + 0.125f * static_cast<float>(l);
                const float v_max_tol  = v_tag * ((hq_mode == BasinHostQuant::kWhtInt4) ? 0.48f : 0.03f);
                const float v_rmse_tol = v_tag * ((hq_mode == BasinHostQuant::kWhtInt4) ? 0.16f : 0.01f);
                for (int32_t h = 0; h < Hk; ++h) {
                    const int32_t slot = c2g[static_cast<size_t>(h) * cfg.max_blocks() + needle_blk[s]];
                    expect_true(slot >= cfg.sink_blocks && slot < cfg.local_slot_start(),
                                "t10 sequence-specific needle admitted to sparse slot");
                    if (slot >= 0) {
                        float max_ve = 0.0f;
                        double sq_err = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
                        double sum_even = 0.0, sum_odd = 0.0;
                        const int64_t total_v = static_cast<int64_t>(cfg.block_size) * D;
                        for (int32_t t = 0; t < cfg.block_size; ++t) {
                            for (int32_t d = 0; d < D; ++d) {
                                const size_t off = (static_cast<size_t>(slot * cfg.block_size + t) * Hk + h) * D + d;
                                const float got = f16_bits_to_f32(hv[off]);
                                const float ref = (d % 2 == 0) ? v_tag : -v_tag * 0.5f;
                                const float diff = got - ref;
                                max_ve = std::max(max_ve, std::fabs(diff));
                                sq_err += static_cast<double>(diff) * diff;
                                dot += static_cast<double>(got) * ref;
                                n_got += static_cast<double>(got) * got;
                                n_ref += static_cast<double>(ref) * ref;
                                if (d % 2 == 0) sum_even += got; else sum_odd += got;
                            }
                        }
                        const float rmse = static_cast<float>(std::sqrt(sq_err / static_cast<double>(total_v)));
                        const float cos_sim = static_cast<float>(dot / (std::sqrt(n_got) * std::sqrt(n_ref)));
                        const float mean_even = static_cast<float>(sum_even / static_cast<double>(total_v / 2));
                        const float mean_odd  = static_cast<float>(sum_odd  / static_cast<double>(total_v / 2));
                        expect_true(max_ve < v_max_tol && rmse < v_rmse_tol && cos_sim > 0.985f &&
                                        std::fabs(mean_even - v_tag) < 0.05f &&
                                        std::fabs(mean_odd - (-v_tag * 0.5f)) < 0.05f,
                                    "t10 gathered needle V matches sequence's own tag");
                    }
                }
            }
        }
    }

    // Snapshot seq 0, seq 2, seq 3 before mutating seq 1 with truncate_seq & reset_seq
    struct SeqSnap {
        std::vector<uint16_t> hot_k[2], hot_v[2], mat_k[2], mat_v[2];
        std::vector<int32_t> g2c[2], c2g[2];
        int32_t len[2]{};
    };
    auto take_snap = [&](int32_t s) {
        SeqSnap sn;
        const size_t hot_n = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
        for (int32_t l = 0; l < 2; ++l) {
            sn.len[l] = pool.seq_len_seq(s, l);
            sn.hot_k[l].resize(hot_n);
            sn.hot_v[l].resize(hot_n);
            check_gpu(gpu::memcpy_sync(sn.hot_k[l].data(), pool.hot_k_seq(s, l), hot_n * sizeof(uint16_t), gpu::kDeviceToHost), "t10 snap hk");
            check_gpu(gpu::memcpy_sync(sn.hot_v[l].data(), pool.hot_v_seq(s, l), hot_n * sizeof(uint16_t), gpu::kDeviceToHost), "t10 snap hv");
            pool.read_page_tables_seq(s, l, sn.g2c[l], sn.c2g[l]);
            if (sn.len[l] > 0) {
                sn.mat_k[l].resize(static_cast<size_t>(sn.len[l]) * kv_stride);
                sn.mat_v[l].resize(static_cast<size_t>(sn.len[l]) * kv_stride);
                pool.materialize_range_seq_f16(s, l, 0, sn.len[l], d_mk, d_mv);
                check_gpu(gpu::device_synchronize(), "t10 snap mat");
                check_gpu(gpu::memcpy_sync(sn.mat_k[l].data(), d_mk, sn.mat_k[l].size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10 snap mk");
                check_gpu(gpu::memcpy_sync(sn.mat_v[l].data(), d_mv, sn.mat_v[l].size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10 snap mv");
            }
        }
        return sn;
    };
    auto check_snap_equal = [&](int32_t s, const SeqSnap& ref, const char* msg) {
        SeqSnap cur_sn = take_snap(s);
        for (int32_t l = 0; l < 2; ++l) {
            expect_true(cur_sn.len[l] == ref.len[l] &&
                            cur_sn.hot_k[l] == ref.hot_k[l] && cur_sn.hot_v[l] == ref.hot_v[l] &&
                            cur_sn.g2c[l] == ref.g2c[l] && cur_sn.c2g[l] == ref.c2g[l] &&
                            cur_sn.mat_k[l] == ref.mat_k[l] && cur_sn.mat_v[l] == ref.mat_v[l],
                        msg);
        }
    };

    const SeqSnap snap0 = take_snap(0);
    const SeqSnap snap2 = take_snap(2);
    const SeqSnap snap3 = take_snap(3);

    // Truncate seq 1 (long 276 -> short 200 -> 100) then reset_seq(1)
    pool.truncate_seq(1, 200);
    expect_true(pool.seq_len_seq(1, 0) == 200 && pool.seq_len_seq(1, 1) == 200, "t10 truncate_seq(1, 200)");
    verify_page_table_invariants_seq(pool, 1, 0, "t10_trunc1_200");
    pool.truncate_seq(1, 100);
    expect_true(pool.seq_len_seq(1, 0) == 100 && pool.seq_len_seq(1, 1) == 100, "t10 truncate_seq(1, 100)");
    pool.reset_seq(1);
    expect_true(pool.seq_len_seq(1, 0) == 0 && pool.seq_len_seq(1, 1) == 0, "t10 reset_seq(1) clears seq 1");
    check_gpu(gpu::device_synchronize(), "t10 mut sync");

    check_snap_equal(0, snap0, "t10 seq 0 bit-identical after truncate_seq/reset_seq on seq 1");
    check_snap_equal(2, snap2, "t10 seq 2 bit-identical after truncate_seq/reset_seq on seq 1");
    check_snap_equal(3, snap3, "t10 seq 3 bit-identical after truncate_seq/reset_seq on seq 1");

    // Long cross-block truncate on seq 3 (4096 -> 4050) leaves seq 0 & seq 2 bit-identical
    pool.truncate_seq(3, 4050);
    check_gpu(gpu::device_synchronize(), "t10 trunc3 sync");
    expect_true(pool.seq_len_seq(3, 0) == 4050 && pool.seq_len_seq(3, 1) == 4050, "t10 truncate_seq(3, 4050)");
    verify_page_table_invariants_seq(pool, 3, 0, "t10_trunc3_4050_l0");
    verify_page_table_invariants_seq(pool, 3, 1, "t10_trunc3_4050_l1");
    check_snap_equal(0, snap0, "t10 seq 0 bit-identical after truncate_seq on seq 3");
    check_snap_equal(2, snap2, "t10 seq 2 bit-identical after truncate_seq on seq 3");

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    for (int32_t s = 0; s < 4; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            gpu::free_device(d_q[s][l]);
            gpu::free_device(d_v[s][l]);
            gpu::free_device(d_k[s][l]);
        }
    }
}

// ---- Test 11: copy_seq for empty, short, long (with sparse admissions), self-copy, and lazy-boundary ----
void test_multi_seq_copy_seq(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 11: copy_seq (empty, short, long+sparse, lazy-boundary, self-copy; idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_seqs = 4;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;   // W = 16, resident = 256
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t G = Hq / Hk;
    const int32_t max_len = 600;

    std::mt19937 rng(11111 + static_cast<int>(idx_mode) * 13 + static_cast<int>(hq_mode) * 5 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k[2], h_v[2], h_q[2];
    float *d_k[2]{}, *d_v[2]{}, *d_q[2]{};
    for (int32_t l = 0; l < 2; ++l) {
        h_k[l].resize(static_cast<size_t>(max_len) * kv_stride);
        h_v[l].resize(static_cast<size_t>(max_len) * kv_stride);
        h_q[l].resize(static_cast<size_t>(Hq) * D);
        for (float& x : h_k[l]) x = nd(rng);
        for (float& x : h_v[l]) x = nd(rng);
        for (float& x : h_q[l]) x = nd(rng);
        // Plant needle at block 8 so lookahead triggers admissions on long sequence
        for (int32_t t = 0; t < cfg.block_size; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(8 * cfg.block_size + t) * Hk + h) * D + d;
                    h_k[l][idx] = 4.5f * h_q[l][static_cast<size_t>(h * G) * D + d];
                    h_v[l][idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                }
            }
        }
        check_gpu(gpu::malloc_device(&d_k[l], h_k[l].size() * sizeof(float)), "t11 dk");
        check_gpu(gpu::malloc_device(&d_v[l], h_v[l].size() * sizeof(float)), "t11 dv");
        check_gpu(gpu::malloc_device(&d_q[l], h_q[l].size() * sizeof(float)), "t11 dq");
        check_gpu(gpu::memcpy_sync(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), gpu::kHostToDevice), "t11 h2d k");
        check_gpu(gpu::memcpy_sync(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), gpu::kHostToDevice), "t11 h2d v");
        check_gpu(gpu::memcpy_sync(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), gpu::kHostToDevice), "t11 h2d q");
    }

    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_mk, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t11 dmk");
    check_gpu(gpu::malloc_device(&d_mv, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t11 dmv");

    auto read_seq_state = [&](int32_t s, int32_t l, int32_t active_hot_rows,
                              std::vector<uint16_t>& hk, std::vector<uint16_t>& hv,
                              std::vector<uint16_t>& mk, std::vector<uint16_t>& mv,
                              std::vector<int32_t>& g2c, std::vector<int32_t>& c2g) {
        hk.resize(static_cast<size_t>(active_hot_rows) * kv_stride);
        hv.resize(static_cast<size_t>(active_hot_rows) * kv_stride);
        check_gpu(gpu::memcpy_sync(hk.data(), pool.hot_k_seq(s, l), hk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t11 hk");
        check_gpu(gpu::memcpy_sync(hv.data(), pool.hot_v_seq(s, l), hv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t11 hv");
        pool.read_page_tables_seq(s, l, g2c, c2g);
        const int32_t sl = pool.seq_len_seq(s, l);
        mk.resize(static_cast<size_t>(sl) * kv_stride);
        mv.resize(static_cast<size_t>(sl) * kv_stride);
        if (sl > 0) {
            pool.materialize_range_seq_f16(s, l, 0, sl, d_mk, d_mv);
            check_gpu(gpu::device_synchronize(), "t11 mat");
            check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t11 mk");
            check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t11 mv");
        }
    };

    // 11a: Copy empty seq 0 into populated seq 1 -> seq 1 cleanly reset
    for (int32_t l = 0; l < 2; ++l) pool.append_prefill_chunk_seq_f32(1, l, d_k[l], d_v[l], 0, 320);
    pool.copy_seq(0, 1);
    check_gpu(gpu::device_synchronize(), "t11a sync");
    for (int32_t l = 0; l < 2; ++l) {
        expect_true(pool.seq_len_seq(1, l) == 0, "t11a copy empty resets dst seq_len to 0");
        std::vector<int32_t> g2c, c2g;
        pool.read_page_tables_seq(1, l, g2c, c2g);
        bool all_neg1 = true;
        for (int32_t v : g2c) if (v != -1) all_neg1 = false;
        for (int32_t v : c2g) if (v != -1) all_neg1 = false;
        expect_true(all_neg1, "t11a copy empty clears dst page tables");
    }

    // 11b: Copy short seq 0 (len=150) into previously long seq 1 (len=400), plus self-copy no-op
    for (int32_t l = 0; l < 2; ++l) {
        pool.append_prefill_chunk_seq_f32(0, l, d_k[l], d_v[l], 0, 150);
        pool.append_prefill_chunk_seq_f32(1, l, d_k[l], d_v[l], 0, 400);
    }
    pool.copy_seq(0, 0);  // self-copy no-op
    pool.copy_seq(0, 1);
    check_gpu(gpu::device_synchronize(), "t11b sync");
    for (int32_t l = 0; l < 2; ++l) {
        expect_true(pool.seq_len_seq(1, l) == 150, "t11b short copy sets dst seq_len=150");
        verify_page_table_invariants_seq(pool, 1, l, "t11b_dst");
        std::vector<uint16_t> hk0, hv0, mk0, mv0, hk1, hv1, mk1, mv1;
        std::vector<int32_t> g0, c0, g1, c1;
        const int32_t hot_rows = ((150 + cfg.block_size - 1) / cfg.block_size) * cfg.block_size;
        read_seq_state(0, l, hot_rows, hk0, hv0, mk0, mv0, g0, c0);
        read_seq_state(1, l, hot_rows, hk1, hv1, mk1, mv1, g1, c1);
        expect_true(hk0 == hk1 && hv0 == hv1 && mk0 == mk1 && mv0 == mv1 && g0 == g1 && c0 == c1,
                    "t11b short copy_seq is 100% bit-identical to src");
        // Mutate & reset src (seq 0), verify dst (seq 1) stays bit-identical
        pool.reset_layer_seq(0, l);
        read_seq_state(1, l, hot_rows, hk1, hv1, mk1, mv1, g1, c1);
        expect_true(hk0 == hk1 && hv0 == hv1 && mk0 == mk1 && mv0 == mv1 && g0 == g1 && c0 == c1,
                    "t11b dst remains intact after resetting src");
    }

    // 11c: Copy long seq 2 (len=500 + 20 decode steps -> 520, landing on unflushed boundary at 512+8, with sparse admissions!)
    for (int32_t l = 0; l < 2; ++l) {
        pool.append_prefill_chunk_seq_f32(2, l, d_k[l], d_v[l], 0, 500);
        for (int32_t t = 500; t < 520; ++t) {
            const size_t off = static_cast<size_t>(t) * kv_stride;
            pool.append_decode_token_seq_f32(2, l, d_k[l] + off, d_v[l] + off, t);
            pool.submit_lookahead_seq_f32(2, l, d_q[l]);
        }
    }
    pool.copy_seq(2, 3);
    check_gpu(gpu::device_synchronize(), "t11c sync");

    std::vector<uint16_t> ref_hk[2], ref_hv[2], ref_mk[2], ref_mv[2];
    std::vector<int32_t> ref_g[2], ref_c[2];
    uint64_t ref_adm[2]{};
    for (int32_t l = 0; l < 2; ++l) {
        expect_true(pool.seq_len_seq(3, l) == 520, "t11c long copy sets dst seq_len=520");
        verify_page_table_invariants_seq(pool, 3, l, "t11c_dst");
        ref_adm[l] = pool.read_admitted_count_seq(2, l);
        expect_true(ref_adm[l] > 0 && pool.read_admitted_count_seq(3, l) == ref_adm[l],
                    "t11c admitted_counter copied accurately");
        read_seq_state(2, l, cfg.resident_tokens(), ref_hk[l], ref_hv[l], ref_mk[l], ref_mv[l], ref_g[l], ref_c[l]);
        std::vector<uint16_t> d_hk, d_hv, d_mk_h, d_mv_h;
        std::vector<int32_t> d_g, d_c;
        read_seq_state(3, l, cfg.resident_tokens(), d_hk, d_hv, d_mk_h, d_mv_h, d_g, d_c);
        expect_true(d_hk == ref_hk[l] && d_hv == ref_hv[l] && d_mk_h == ref_mk[l] && d_mv_h == ref_mv[l] &&
                        d_g == ref_g[l] && d_c == ref_c[l],
                    "t11c long copy_seq (with sparse admissions) is 100% bit-identical to src");
    }

    // Mutate and reset src (seq 2), verify dst (seq 3) stays bit-identical and continues decoding cleanly!
    for (int32_t l = 0; l < 2; ++l) {
        for (int32_t t = 520; t < 540; ++t) {
            const size_t off = static_cast<size_t>(t) * kv_stride;
            pool.append_decode_token_seq_f32(2, l, d_k[l] + off, d_v[l] + off, t);
            pool.submit_lookahead_seq_f32(2, l, d_q[l]);
        }
    }
    pool.reset_seq(2);
    check_gpu(gpu::device_synchronize(), "t11c mutate src sync");
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<uint16_t> d_hk, d_hv, d_mk_h, d_mv_h;
        std::vector<int32_t> d_g, d_c;
        read_seq_state(3, l, cfg.resident_tokens(), d_hk, d_hv, d_mk_h, d_mv_h, d_g, d_c);
        expect_true(d_hk == ref_hk[l] && d_hv == ref_hv[l] && d_mk_h == ref_mk[l] && d_mv_h == ref_mv[l] &&
                        d_g == ref_g[l] && d_c == ref_c[l],
                    "t11c dst stays 100% intact after mutating & resetting src");
    }

    // 11d: Copy sequence sitting on exact lazy-flush block boundary after single-token decode (len=320, 320 % 16 == 0)
    pool.reset_all();
    for (int32_t l = 0; l < 2; ++l) {
        pool.append_prefill_chunk_seq_f32(0, l, d_k[l], d_v[l], 0, 315);
        for (int32_t t = 315; t < 320; ++t) {
            const size_t off = static_cast<size_t>(t) * kv_stride;
            pool.append_decode_token_seq_f32(0, l, d_k[l] + off, d_v[l] + off, t);
        }
    }
    pool.copy_seq(0, 1);
    // Decode token 320 on dst (triggers flush_rotate_seal of block 19) and verify materialized rows [0..321)
    const bool is_int4 = (hq_mode == BasinHostQuant::kWhtInt4);
    const float abs_tol = is_int4 ? 0.10f : 0.008f;
    const float rel_tol = is_int4 ? 1.00f : 0.006f;
    const float rel_l2_tol = is_int4 ? 0.25f : 0.02f;
    for (int32_t l = 0; l < 2; ++l) {
        const size_t off = static_cast<size_t>(320) * kv_stride;
        pool.append_decode_token_seq_f32(1, l, d_k[l] + off, d_v[l] + off, 320);
        pool.materialize_range_seq_f16(1, l, 0, 321, d_mk, d_mv);
        check_gpu(gpu::device_synchronize(), "t11d mat sync");
        std::vector<uint16_t> mk(static_cast<size_t>(321) * kv_stride);
        std::vector<uint16_t> mv(static_cast<size_t>(321) * kv_stride);
        check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t11d d2h k");
        check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t11d d2h v");
        bool ok_all = true;
        float boundary_max_e = 0.0f;
        for (int32_t row = 0; row < 321; ++row) {
            for (int32_t h = 0; h < Hk; ++h) {
                const size_t base = (static_cast<size_t>(row) * Hk + h) * D;
                float k_amax = 0.0f, v_amax = 0.0f, k_err = 0.0f, v_err = 0.0f;
                double k_sq = 0.0, k_esq = 0.0, v_sq = 0.0, v_esq = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    const float rk = h_k[l][base + d];
                    const float rv = h_v[l][base + d];
                    const float dk = f16_bits_to_f32(mk[base + d]) - rk;
                    const float dv = f16_bits_to_f32(mv[base + d]) - rv;
                    k_amax = std::max(k_amax, std::fabs(rk));
                    v_amax = std::max(v_amax, std::fabs(rv));
                    k_err = std::max(k_err, std::fabs(dk));
                    v_err = std::max(v_err, std::fabs(dv));
                    k_sq += static_cast<double>(rk) * rk;
                    k_esq += static_cast<double>(dk) * dk;
                    v_sq += static_cast<double>(rv) * rv;
                    v_esq += static_cast<double>(dv) * dv;
                }
                const float k_rl2 = static_cast<float>(std::sqrt(k_esq) / (std::sqrt(k_sq) + 1e-6));
                const float v_rl2 = static_cast<float>(std::sqrt(v_esq) / (std::sqrt(v_sq) + 1e-6));
                if (k_err > abs_tol + rel_tol * k_amax || v_err > abs_tol + rel_tol * v_amax ||
                    k_rl2 > rel_l2_tol || v_rl2 > rel_l2_tol) ok_all = false;
                if (row >= 304) boundary_max_e = std::max(boundary_max_e, std::max(k_err, v_err));
            }
        }
        const float bnd_tol = is_int4 ? 0.65f : 0.03f;
        expect_true(ok_all && boundary_max_e < bnd_tol,
                    "t11d copy at lazy-flush block boundary flushes accurately on next token");
    }

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_q[l]);
        gpu::free_device(d_v[l]);
        gpu::free_device(d_k[l]);
    }
}

// ---- Test 12: Multi-sequence Metal Graph capture & multi-step replay across heterogeneous positions ----
void test_multi_seq_metal_graph_replay(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 12: Multi-seq Metal Graph capture & replay across short/boundary/sparse seqs (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_seqs = 3;
    cfg.n_layers = 2;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;   // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);
    expect_true(graph_pool.is_using_uva(), "t12 graph_pool uses UMA zero-copy UVA");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t q_stride  = Hq * D;
    const int32_t prefill_n[3] = {100, 240, 380};  // short (<256), boundary-crossing (240->288), sparse (>256)
    const int32_t steps = 48;

    std::mt19937 rng(12121 + static_cast<int>(idx_mode) * 23 + static_cast<int>(hq_mode) * 11);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t12 stream");

    std::vector<float> h_k[3][2], h_v[3][2], h_q[3][2];
    float *d_k[3][2]{}, *d_v[3][2]{}, *d_q[3][2]{};
    float *d_cur_k[3][2]{}, *d_cur_v[3][2]{}, *d_cur_q[3][2]{};
    float *d_out_e[3][2]{}, *d_out_g[3][2]{};
    long long* d_pos[3]{};

    for (int32_t s = 0; s < 3; ++s) {
        check_gpu(gpu::malloc_device(&d_pos[s], sizeof(long long)), "t12 dpos");
        for (int32_t l = 0; l < 2; ++l) {
            const int32_t tot = prefill_n[s] + steps;
            h_k[s][l].resize(static_cast<size_t>(tot) * kv_stride);
            h_v[s][l].resize(static_cast<size_t>(tot) * kv_stride);
            h_q[s][l].resize(static_cast<size_t>(steps) * q_stride);
            for (float& x : h_k[s][l]) x = nd(rng);
            for (float& x : h_v[s][l]) x = nd(rng);
            for (float& x : h_q[s][l]) x = nd(rng);

            check_gpu(gpu::malloc_device(&d_k[s][l], h_k[s][l].size() * sizeof(float)), "t12 dk");
            check_gpu(gpu::malloc_device(&d_v[s][l], h_v[s][l].size() * sizeof(float)), "t12 dv");
            check_gpu(gpu::malloc_device(&d_q[s][l], h_q[s][l].size() * sizeof(float)), "t12 dq");
            check_gpu(gpu::malloc_device(&d_cur_k[s][l], kv_stride * sizeof(float)), "t12 dck");
            check_gpu(gpu::malloc_device(&d_cur_v[s][l], kv_stride * sizeof(float)), "t12 dcv");
            check_gpu(gpu::malloc_device(&d_cur_q[s][l], q_stride * sizeof(float)), "t12 dcq");
            check_gpu(gpu::malloc_device(&d_out_e[s][l], q_stride * sizeof(float)), "t12 oe");
            check_gpu(gpu::malloc_device(&d_out_g[s][l], q_stride * sizeof(float)), "t12 og");

            check_gpu(gpu::memcpy_sync(d_k[s][l], h_k[s][l].data(), h_k[s][l].size() * sizeof(float), gpu::kHostToDevice), "t12 h2d k");
            check_gpu(gpu::memcpy_sync(d_v[s][l], h_v[s][l].data(), h_v[s][l].size() * sizeof(float), gpu::kHostToDevice), "t12 h2d v");
            check_gpu(gpu::memcpy_sync(d_q[s][l], h_q[s][l].data(), h_q[s][l].size() * sizeof(float), gpu::kHostToDevice), "t12 h2d q");

            eager_pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l], d_v[s][l], 0, prefill_n[s], st);
            graph_pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l], d_v[s][l], 0, prefill_n[s], st);
        }
    }
    check_gpu(gpu::stream_synchronize(st), "t12 prefill sync");

    // Capture ONE Metal graph spanning all 3 heterogeneous sequences x 2 layers
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    check_gpu(gpu::begin_capture(st), "t12 begin capture");
    for (int32_t l = 0; l < 2; ++l) {
        for (int32_t s = 0; s < 3; ++s) {
            graph_pool.append_decode_token_graph_seq_f32(s, l, d_cur_k[s][l], d_cur_v[s][l], d_pos[s], st);
            attend(d_cur_q[s][l], graph_pool.hot_k_seq(s, l), graph_pool.hot_v_seq(s, l), 0, 1, nullptr, 1,
                   d_out_g[s][l], D, Hq, Hk, scale, st, 0, 0, false,
                   graph_pool.d_eff_pos_seq(s, l), cfg.resident_tokens());
            graph_pool.submit_lookahead_graph_seq_f32(s, l, d_cur_q[s][l], st);
        }
    }
    graph_pool.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t12 end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t12 instantiate");
    gpu::graph_destroy(graph);

    float max_diff = 0.0f;
    bool eff_pos_ok = true;
    std::vector<float> oe(static_cast<size_t>(q_stride)), og(static_cast<size_t>(q_stride));
    for (int32_t step = 0; step < steps; ++step) {
        for (int32_t s = 0; s < 3; ++s) {
            const long long pos = prefill_n[s] + step;
            check_gpu(gpu::memcpy_async(d_pos[s], &pos, sizeof(long long), gpu::kHostToDevice, st), "t12 h2d pos");
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off  = static_cast<size_t>(step) * q_stride;
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_async(d_cur_k[s][l], d_k[s][l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t12 ck");
                check_gpu(gpu::memcpy_async(d_cur_v[s][l], d_v[s][l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t12 cv");
                check_gpu(gpu::memcpy_async(d_cur_q[s][l], d_q[s][l] + q_off,  q_stride * sizeof(float), gpu::kDeviceToDevice, st), "t12 cq");
            }
        }
        // Eager step across all 3 seqs x 2 layers
        for (int32_t l = 0; l < 2; ++l) {
            for (int32_t s = 0; s < 3; ++s) {
                const long long pos = prefill_n[s] + step;
                const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
                const size_t q_off  = static_cast<size_t>(step) * q_stride;
                eager_pool.append_decode_token_seq_f32(s, l, d_k[s][l] + kv_off, d_v[s][l] + kv_off,
                                                       static_cast<int32_t>(pos), st);
                attend(d_q[s][l] + q_off, eager_pool.hot_k_seq(s, l), eager_pool.hot_v_seq(s, l),
                       eager_pool.effective_pos(pos), 1, nullptr, 1, d_out_e[s][l], D, Hq, Hk, scale, st);
                eager_pool.submit_lookahead_seq_f32(s, l, d_q[s][l] + q_off, st);
            }
        }
        // Graph replay step
        for (int32_t s = 0; s < 3; ++s) graph_pool.mark_seq_dirty(s);
        check_gpu(gpu::graph_launch(exec, st), "t12 launch");
        check_gpu(gpu::stream_synchronize(st), "t12 step sync");

        for (int32_t s = 0; s < 3; ++s) {
            const long long pos = prefill_n[s] + step;
            for (int32_t l = 0; l < 2; ++l) {
                long long got_eff = -1;
                check_gpu(gpu::memcpy_sync(&got_eff, graph_pool.d_eff_pos_seq(s, l), sizeof(long long), gpu::kDeviceToHost), "t12 eff");
                if (got_eff != eager_pool.effective_pos(pos)) eff_pos_ok = false;
                check_gpu(gpu::memcpy_sync(oe.data(), d_out_e[s][l], oe.size() * sizeof(float), gpu::kDeviceToHost), "t12 oe");
                check_gpu(gpu::memcpy_sync(og.data(), d_out_g[s][l], og.size() * sizeof(float), gpu::kDeviceToHost), "t12 og");
                for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
            }
        }
    }
    expect_true(eff_pos_ok, "t12 d_eff_pos_seq exact for all 3 seqs x 2 layers across 48 replay steps");
    expect_true(max_diff < 1e-4f, "t12 multi-seq Metal graph replay matches eager attention (< 1e-4)");

    graph_pool.sync_host_state(st);
    uint16_t *d_mk_e = nullptr, *d_mv_e = nullptr, *d_mk_g = nullptr, *d_mv_g = nullptr;
    check_gpu(gpu::malloc_device(&d_mk_e, static_cast<size_t>(512) * kv_stride * sizeof(uint16_t)), "t12 mke");
    check_gpu(gpu::malloc_device(&d_mv_e, static_cast<size_t>(512) * kv_stride * sizeof(uint16_t)), "t12 mve");
    check_gpu(gpu::malloc_device(&d_mk_g, static_cast<size_t>(512) * kv_stride * sizeof(uint16_t)), "t12 mkg");
    check_gpu(gpu::malloc_device(&d_mv_g, static_cast<size_t>(512) * kv_stride * sizeof(uint16_t)), "t12 mvg");

    for (int32_t s = 0; s < 3; ++s) {
        const int32_t exp_len = prefill_n[s] + steps;
        for (int32_t l = 0; l < 2; ++l) {
            expect_true(graph_pool.seq_len_seq(s, l) == exp_len, "t12 synced seq_len_seq matches");
            verify_page_table_invariants_seq(graph_pool, s, l, "t12_graph_final");
            verify_page_table_invariants_seq(eager_pool, s, l, "t12_eager_final");

            std::vector<int32_t> eg2c, ec2g, gg2c, gc2g;
            eager_pool.read_page_tables_seq(s, l, eg2c, ec2g, st);
            graph_pool.read_page_tables_seq(s, l, gg2c, gc2g, st);
            expect_true(eg2c == gg2c && ec2g == gc2g, "t12 multi-seq graph page tables match eager exactly");

            eager_pool.materialize_range_seq_f16(s, l, 0, exp_len, d_mk_e, d_mv_e, st);
            graph_pool.materialize_range_seq_f16(s, l, 0, exp_len, d_mk_g, d_mv_g, st);
            check_gpu(gpu::stream_synchronize(st), "t12 mat sync");
            std::vector<uint16_t> mke(static_cast<size_t>(exp_len) * kv_stride);
            std::vector<uint16_t> mve(static_cast<size_t>(exp_len) * kv_stride);
            std::vector<uint16_t> mkg(static_cast<size_t>(exp_len) * kv_stride);
            std::vector<uint16_t> mvg(static_cast<size_t>(exp_len) * kv_stride);
            check_gpu(gpu::memcpy_sync(mke.data(), d_mk_e, mke.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 d2h mke");
            check_gpu(gpu::memcpy_sync(mve.data(), d_mv_e, mve.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 d2h mve");
            check_gpu(gpu::memcpy_sync(mkg.data(), d_mk_g, mkg.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 d2h mkg");
            check_gpu(gpu::memcpy_sync(mvg.data(), d_mv_g, mvg.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 d2h mvg");
            expect_true(mke == mkg && mve == mvg, "t12 multi-seq graph materialized K/V bit-identical to eager");
        }
    }

    gpu::free_device(d_mv_g);
    gpu::free_device(d_mk_g);
    gpu::free_device(d_mv_e);
    gpu::free_device(d_mk_e);
    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    for (int32_t s = 0; s < 3; ++s) {
        gpu::free_device(d_pos[s]);
        for (int32_t l = 0; l < 2; ++l) {
            gpu::free_device(d_out_g[s][l]);
            gpu::free_device(d_out_e[s][l]);
            gpu::free_device(d_cur_q[s][l]);
            gpu::free_device(d_cur_v[s][l]);
            gpu::free_device(d_cur_k[s][l]);
            gpu::free_device(d_q[s][l]);
            gpu::free_device(d_v[s][l]);
            gpu::free_device(d_k[s][l]);
        }
    }
}

// ---- Test 13: pad_zeros_seq draft-block gap recovery, idempotence, lazy boundary & validation ----
void test_pad_zeros_draft_gap_recovery(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 13: pad_zeros_seq draft-block gap recovery (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_seqs = 2;
    cfg.n_layers = 2;       // layer 0 = trunk, layer 1 = draft
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;   // W = 16, resident_tokens = 256
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool pool;
    pool.init(cfg);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t13 stream");

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t total_n = 400;

    std::mt19937 rng(13131 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 5);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k[2], h_v[2];
    float *d_k[2]{}, *d_v[2]{};
    for (int32_t l = 0; l < 2; ++l) {
        h_k[l].resize(static_cast<size_t>(total_n) * kv_stride);
        h_v[l].resize(static_cast<size_t>(total_n) * kv_stride);
        for (float& x : h_k[l]) x = nd(rng);
        for (float& x : h_v[l]) x = nd(rng);
        check_gpu(gpu::malloc_device(&d_k[l], h_k[l].size() * sizeof(float)), "t13 dk");
        check_gpu(gpu::malloc_device(&d_v[l], h_v[l].size() * sizeof(float)), "t13 dv");
        check_gpu(gpu::memcpy_sync(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), gpu::kHostToDevice), "t13 h2d k");
        check_gpu(gpu::memcpy_sync(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), gpu::kHostToDevice), "t13 h2d v");
    }

    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_mk, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t13 dmk");
    check_gpu(gpu::malloc_device(&d_mv, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t13 dmv");

    const bool is_int4 = (hq_mode == BasinHostQuant::kWhtInt4);
    const float abs_tol = is_int4 ? 0.10f : 0.008f;
    const float rel_tol = is_int4 ? 1.00f : 0.006f;
    const float rel_l2_tol = is_int4 ? 0.25f : 0.02f;
    auto check_rows_match = [&](const std::vector<uint16_t>& mk, const std::vector<uint16_t>& mv,
                                int32_t r0, int32_t r1, int32_t ref_layer) -> bool {
        for (int32_t row = r0; row < r1; ++row) {
            for (int32_t h = 0; h < Hk; ++h) {
                const size_t base = (static_cast<size_t>(row) * Hk + h) * D;
                float k_amax = 0.0f, v_amax = 0.0f, k_err = 0.0f, v_err = 0.0f;
                double k_sq = 0.0, k_esq = 0.0, v_sq = 0.0, v_esq = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    const float gk = f16_bits_to_f32(mk[base + d]);
                    const float gv = f16_bits_to_f32(mv[base + d]);
                    if (!std::isfinite(gk) || !std::isfinite(gv)) return false;
                    const float rk = h_k[ref_layer][base + d];
                    const float rv = h_v[ref_layer][base + d];
                    const float dk = gk - rk;
                    const float dv = gv - rv;
                    k_amax = std::max(k_amax, std::fabs(rk));
                    v_amax = std::max(v_amax, std::fabs(rv));
                    k_err = std::max(k_err, std::fabs(dk));
                    v_err = std::max(v_err, std::fabs(dv));
                    k_sq += static_cast<double>(rk) * rk;
                    k_esq += static_cast<double>(dk) * dk;
                    v_sq += static_cast<double>(rv) * rv;
                    v_esq += static_cast<double>(dv) * dv;
                }
                const float k_rl2 = static_cast<float>(std::sqrt(k_esq) / (std::sqrt(k_sq) + 1e-6));
                const float v_rl2 = static_cast<float>(std::sqrt(v_esq) / (std::sqrt(v_sq) + 1e-6));
                if (k_err > abs_tol + rel_tol * k_amax || v_err > abs_tol + rel_tol * v_amax ||
                    k_rl2 > rel_l2_tol || v_rl2 > rel_l2_tol)
                    return false;
            }
        }
        return true;
    };
    auto check_rows_exact_zero = [&](const std::vector<uint16_t>& mk, const std::vector<uint16_t>& mv,
                                     int32_t r0, int32_t r1) -> bool {
        const size_t begin = static_cast<size_t>(r0) * kv_stride;
        const size_t end   = static_cast<size_t>(r1) * kv_stride;
        for (size_t i = begin; i < end; ++i) {
            // Allow IEEE-754 -0.0 (0x8000) from WHT sign reversal 0.0f * (-1.0f); require exact zero value.
            if ((mk[i] & 0x7FFFu) != 0u || (mv[i] & 0x7FFFu) != 0u) return false;
        }
        return true;
    };

    // Simulate non-MTP batch step: prefill seq 0 (both layers) to 192 -> copy_seq(0, 1) ->
    // advance ONLY trunk (layer 0) on seq 1 by 120 tokens across resident=256 to 312 -> copy_seq(1, 0)
    const int32_t P = 192;
    const int32_t target = 312;
    pool.append_prefill_chunk_seq_f32(0, 0, d_k[0], d_v[0], 0, P, st);
    pool.append_prefill_chunk_seq_f32(0, 1, d_k[1], d_v[1], 0, P, st);
    pool.copy_seq(0, 1, st);
    for (int32_t pos = P; pos < target; ++pos) {
        const size_t off = static_cast<size_t>(pos) * kv_stride;
        pool.append_decode_token_seq_f32(1, 0, d_k[0] + off, d_v[0] + off, pos, st);
    }
    pool.copy_seq(1, 0, st);
    check_gpu(gpu::stream_synchronize(st), "t13 setup sync");

    expect_true(pool.seq_len_seq(0, 0) == target && pool.seq_len_seq(0, 1) == P,
                "t13 trunk=312 and draft=192 before pad_zeros_seq");

    // Without pad_zeros_seq, appending at 312 on draft layer 1 MUST still throw std::invalid_argument
    bool threw_decode = false;
    try {
        pool.append_decode_token_seq_f32(0, 1, d_k[1] + static_cast<size_t>(target) * kv_stride,
                                         d_v[1] + static_cast<size_t>(target) * kv_stride, target, st);
    } catch (const std::invalid_argument&) {
        threw_decode = true;
    }
    expect_true(threw_decode, "t13 append_decode_token_seq_f32 without pad_zeros_seq throws invalid_argument");

    bool threw_prefill = false;
    try {
        pool.append_prefill_chunk_seq_f32(0, 1, d_k[1] + static_cast<size_t>(target) * kv_stride,
                                          d_v[1] + static_cast<size_t>(target) * kv_stride, target, 8, st);
    } catch (const std::invalid_argument&) {
        threw_prefill = true;
    }
    expect_true(threw_prefill, "t13 append_prefill_chunk_seq_f32 without pad_zeros_seq throws invalid_argument");

    // Pad draft layer 1 from 192 -> 312 (crossing resident_tokens=256!)
    pool.pad_zeros_seq(0, 1, target, st);
    expect_true(pool.seq_len_seq(0, 1) == target, "t13 pad_zeros_seq advances draft seq_len to 312");
    // Idempotence & no-truncation
    pool.pad_zeros_seq(0, 1, target, st);
    pool.pad_zeros_seq(0, 1, 200, st);
    expect_true(pool.seq_len_seq(0, 1) == target, "t13 pad_zeros_seq is idempotent and never truncates");
    verify_page_table_invariants_seq(pool, 0, 1, "t13_after_pad");

    // export_rows_seq_f16 [0, 312): original [0, 192) intact + exact 0x0000 on [192, 312)
    std::vector<uint16_t> exp_k(static_cast<size_t>(target) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(target) * kv_stride);
    pool.export_rows_seq_f16(0, 1, 0, target, exp_k.data(), exp_v.data(), st);
    expect_true(check_rows_match(exp_k, exp_v, 0, P, 1), "t13 exported [0, 192) matches original K/V");
    expect_true(check_rows_exact_zero(exp_k, exp_v, P, target), "t13 exported [192, 312) is exact 0x0000");

    // Append prefill chunk [312, 352) + decode token 352, materialize [0, 353)
    pool.append_prefill_chunk_seq_f32(0, 1, d_k[1] + static_cast<size_t>(target) * kv_stride,
                                      d_v[1] + static_cast<size_t>(target) * kv_stride, target, 40, st);
    pool.append_decode_token_seq_f32(0, 1, d_k[1] + static_cast<size_t>(352) * kv_stride,
                                     d_v[1] + static_cast<size_t>(352) * kv_stride, 352, st);
    expect_true(pool.seq_len_seq(0, 1) == 353, "t13 draft seq_len reaches 353 after pad + prefill + decode");
    verify_page_table_invariants_seq(pool, 0, 1, "t13_after_append");

    pool.materialize_range_seq_f16(0, 1, 0, 353, d_mk, d_mv, st);
    check_gpu(gpu::stream_synchronize(st), "t13 mat sync");
    std::vector<uint16_t> mk(static_cast<size_t>(353) * kv_stride);
    std::vector<uint16_t> mv(static_cast<size_t>(353) * kv_stride);
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t13 d2h mk");
    check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t13 d2h mv");
    expect_true(check_rows_match(mk, mv, 0, P, 1), "t13 materialized [0, 192) accurate, no NaN/Inf");
    expect_true(check_rows_exact_zero(mk, mv, P, target), "t13 materialized gap [192, 312) exact 0x0000");
    expect_true(check_rows_match(mk, mv, target, 353, 1), "t13 materialized [312, 353) accurate, no NaN/Inf");

    // Lazy-flush block boundary: decode to exact 64 (64 % 16 == 0) then pad_zeros_seq to 90
    pool.reset_seq(1, st);
    pool.append_prefill_chunk_seq_f32(1, 1, d_k[1], d_v[1], 0, 60, st);
    for (int32_t pos = 60; pos < 64; ++pos) {
        const size_t off = static_cast<size_t>(pos) * kv_stride;
        pool.append_decode_token_seq_f32(1, 1, d_k[1] + off, d_v[1] + off, pos, st);
    }
    pool.pad_zeros_seq(1, 1, 90, st);
    expect_true(pool.seq_len_seq(1, 1) == 90, "t13 lazy-flush boundary pad_zeros_seq -> 90");
    verify_page_table_invariants_seq(pool, 1, 1, "t13_lazy_pad");
    pool.materialize_range_seq_f16(1, 1, 0, 90, d_mk, d_mv, st);
    check_gpu(gpu::stream_synchronize(st), "t13 lazy mat sync");
    mk.resize(static_cast<size_t>(90) * kv_stride);
    mv.resize(static_cast<size_t>(90) * kv_stride);
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t13 lazy mk");
    check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t13 lazy mv");
    expect_true(check_rows_match(mk, mv, 0, 64, 1) && check_rows_exact_zero(mk, mv, 64, 90),
                "t13 lazy-flush boundary preserves [0, 64) and zero-pads [64, 90)");

    // Empty-to-nonempty (0 -> 40) and target == 0 no-op
    pool.reset_layer_seq(1, 0, st);
    pool.pad_zeros_seq(1, 0, 0, st);
    expect_true(pool.seq_len_seq(1, 0) == 0, "t13 pad_zeros_seq(target=0) is a no-op on empty layer");
    pool.pad_zeros_seq(1, 0, 40, st);
    expect_true(pool.seq_len_seq(1, 0) == 40, "t13 pad_zeros_seq(0 -> 40) succeeds");
    verify_page_table_invariants_seq(pool, 1, 0, "t13_empty_to_40");
    pool.materialize_range_seq_f16(1, 0, 0, 40, d_mk, d_mv, st);
    check_gpu(gpu::stream_synchronize(st), "t13 empty40 mat sync");
    mk.resize(static_cast<size_t>(40) * kv_stride);
    mv.resize(static_cast<size_t>(40) * kv_stride);
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t13 e40 mk");
    check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t13 e40 mv");
    expect_true(check_rows_exact_zero(mk, mv, 0, 40), "t13 empty-to-40 materialized rows are exact 0x0000");

    // Out-of-range targets throw std::out_of_range
    bool threw_neg = false, threw_over = false;
    try { pool.pad_zeros_seq(0, 1, -1, st); } catch (const std::out_of_range&) { threw_neg = true; }
    try { pool.pad_zeros_seq(0, 1, cfg.max_seq_len + 1, st); } catch (const std::out_of_range&) { threw_over = true; }
    expect_true(threw_neg && threw_over, "t13 pad_zeros_seq rejects target < 0 and target > max_seq_len");

    gpu::stream_destroy(st);
    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_v[l]);
        gpu::free_device(d_k[l]);
    }
}

// ---- Test 14: Scoped mark_seq_dirty isolation + single-sync copy_seq after graph launch ----
void test_scoped_dirty_sync_isolation() {
    std::printf("Test 14: Scoped mark_seq_dirty isolation & single-sync copy_seq after graph launch...\n");
    BasinKvConfig cfg;
    cfg.n_seqs = 3;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;   // W = 16, resident = 256
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = BasinIndexMode::kQuestInt8;
    cfg.host_quant = BasinHostQuant::kInt8;

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t14 stream");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n[3] = {50, 200, 250};
    const int32_t steps = 10;
    const int32_t max_len = 300;

    std::mt19937 rng(14141);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k[3][2], h_v[3][2], h_q[2];
    float *d_k[3][2]{}, *d_v[3][2]{}, *d_q[2]{};
    float *d_cur_k[2]{}, *d_cur_v[2]{}, *d_cur_q[2]{}, *d_out_e[2]{}, *d_out_g[2]{};
    long long* d_pos = nullptr;
    check_gpu(gpu::malloc_device(&d_pos, sizeof(long long)), "t14 dpos");

    for (int32_t s = 0; s < 3; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            h_k[s][l].resize(static_cast<size_t>(max_len) * kv_stride);
            h_v[s][l].resize(static_cast<size_t>(max_len) * kv_stride);
            for (float& x : h_k[s][l]) x = nd(rng);
            for (float& x : h_v[s][l]) x = nd(rng);
            check_gpu(gpu::malloc_device(&d_k[s][l], h_k[s][l].size() * sizeof(float)), "t14 dk");
            check_gpu(gpu::malloc_device(&d_v[s][l], h_v[s][l].size() * sizeof(float)), "t14 dv");
            check_gpu(gpu::memcpy_sync(d_k[s][l], h_k[s][l].data(), h_k[s][l].size() * sizeof(float), gpu::kHostToDevice), "t14 h2d k");
            check_gpu(gpu::memcpy_sync(d_v[s][l], h_v[s][l].data(), h_v[s][l].size() * sizeof(float), gpu::kHostToDevice), "t14 h2d v");
            eager_pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l], d_v[s][l], 0, prefill_n[s], st);
            graph_pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l], d_v[s][l], 0, prefill_n[s], st);
        }
    }
    for (int32_t l = 0; l < 2; ++l) {
        h_q[l].resize(static_cast<size_t>(steps) * Hq * D);
        for (float& x : h_q[l]) x = nd(rng);
        check_gpu(gpu::malloc_device(&d_q[l], h_q[l].size() * sizeof(float)), "t14 dq");
        check_gpu(gpu::memcpy_sync(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), gpu::kHostToDevice), "t14 h2d q");
        check_gpu(gpu::malloc_device(&d_cur_k[l], kv_stride * sizeof(float)), "t14 dck");
        check_gpu(gpu::malloc_device(&d_cur_v[l], kv_stride * sizeof(float)), "t14 dcv");
        check_gpu(gpu::malloc_device(&d_cur_q[l], static_cast<size_t>(Hq) * D * sizeof(float)), "t14 dcq");
        check_gpu(gpu::malloc_device(&d_out_e[l], static_cast<size_t>(Hq) * D * sizeof(float)), "t14 oe");
        check_gpu(gpu::malloc_device(&d_out_g[l], static_cast<size_t>(Hq) * D * sizeof(float)), "t14 og");
    }
    check_gpu(gpu::stream_synchronize(st), "t14 prefill sync");

    // Capture graph decoding ONLY seq 1 (layers 0 and 1)
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    check_gpu(gpu::begin_capture(st), "t14 begin capture");
    for (int32_t l = 0; l < 2; ++l) {
        graph_pool.append_decode_token_graph_seq_f32(1, l, d_cur_k[l], d_cur_v[l], d_pos, st);
        attend(d_cur_q[l], graph_pool.hot_k_seq(1, l), graph_pool.hot_v_seq(1, l), 0, 1, nullptr, 1, d_out_g[l],
               D, Hq, Hk, scale, st, 0, 0, false, graph_pool.d_eff_pos_seq(1, l), cfg.resident_tokens());
        graph_pool.submit_lookahead_graph_seq_f32(1, l, d_cur_q[l], st);
    }
    graph_pool.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t14 end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t14 instantiate");
    gpu::graph_destroy(graph);

    float max_diff = 0.0f;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    int32_t seq0_pos = prefill_n[0];
    for (int32_t step = 0; step < steps; ++step) {
        const long long pos1 = prefill_n[1] + step;
        const size_t kv_off1 = static_cast<size_t>(pos1) * kv_stride;
        const size_t q_off   = static_cast<size_t>(step) * Hq * D;

        // Launch graph for seq 1 ONLY with scoped mark_seq_dirty(1)
        check_gpu(gpu::memcpy_async(d_pos, &pos1, sizeof(long long), gpu::kHostToDevice, st), "t14 pos1");
        for (int32_t l = 0; l < 2; ++l) {
            check_gpu(gpu::memcpy_async(d_cur_k[l], d_k[1][l] + kv_off1, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t14 ck");
            check_gpu(gpu::memcpy_async(d_cur_v[l], d_v[1][l] + kv_off1, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t14 cv");
            check_gpu(gpu::memcpy_async(d_cur_q[l], d_q[l] + q_off, static_cast<size_t>(Hq) * D * sizeof(float), gpu::kDeviceToDevice, st), "t14 cq");
        }
        graph_pool.mark_seq_dirty(1);
        check_gpu(gpu::graph_launch(exec, st), "t14 launch");

        // Eager reference for seq 1
        for (int32_t l = 0; l < 2; ++l) {
            eager_pool.append_decode_token_seq_f32(1, l, d_k[1][l] + kv_off1, d_v[1][l] + kv_off1, static_cast<int32_t>(pos1), st);
            attend(d_q[l] + q_off, eager_pool.hot_k_seq(1, l), eager_pool.hot_v_seq(1, l),
                   eager_pool.effective_pos(pos1), 1, nullptr, 1, d_out_e[l], D, Hq, Hk, scale, st);
            eager_pool.submit_lookahead_seq_f32(1, l, d_q[l] + q_off, st);
        }

        // Interleaved eager decode & prefill on seq 0 (not dirty!) must NOT disturb seq 1
        const size_t kv_off0 = static_cast<size_t>(seq0_pos) * kv_stride;
        for (int32_t l = 0; l < 2; ++l) {
            graph_pool.append_decode_token_seq_f32(0, l, d_k[0][l] + kv_off0, d_v[0][l] + kv_off0, seq0_pos, st);
            eager_pool.append_decode_token_seq_f32(0, l, d_k[0][l] + kv_off0, d_v[0][l] + kv_off0, seq0_pos, st);
        }
        ++seq0_pos;
        if (step == 4) {
            const size_t pref_off = static_cast<size_t>(seq0_pos) * kv_stride;
            for (int32_t l = 0; l < 2; ++l) {
                graph_pool.append_prefill_chunk_seq_f32(0, l, d_k[0][l] + pref_off, d_v[0][l] + pref_off, seq0_pos, 8, st);
                eager_pool.append_prefill_chunk_seq_f32(0, l, d_k[0][l] + pref_off, d_v[0][l] + pref_off, seq0_pos, 8, st);
            }
            seq0_pos += 8;
        }

        for (int32_t l = 0; l < 2; ++l) {
            check_gpu(gpu::memcpy_async(oe.data(), d_out_e[l], oe.size() * sizeof(float), gpu::kDeviceToHost, st), "t14 d2h oe");
            check_gpu(gpu::memcpy_async(og.data(), d_out_g[l], og.size() * sizeof(float), gpu::kDeviceToHost, st), "t14 d2h og");
            check_gpu(gpu::stream_synchronize(st), "t14 step sync");
            for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
        }
    }
    expect_true(max_diff < 1e-4f, "t14 scoped-dirty graph replay matches eager attention");

    // Immediately copy dirty seq 1 -> seq 2 WITHOUT manual sync_host_state!
    graph_pool.copy_seq(1, 2, st);
    check_gpu(gpu::stream_synchronize(st), "t14 copy sync");

    uint16_t *d_mk_e = nullptr, *d_mv_e = nullptr, *d_mk_g = nullptr, *d_mv_g = nullptr;
    check_gpu(gpu::malloc_device(&d_mk_e, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t14 mke");
    check_gpu(gpu::malloc_device(&d_mv_e, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t14 mve");
    check_gpu(gpu::malloc_device(&d_mk_g, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t14 mkg");
    check_gpu(gpu::malloc_device(&d_mv_g, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t14 mvg");

    for (int32_t l = 0; l < 2; ++l) {
        expect_true(graph_pool.seq_len_seq(1, l) == 210 && graph_pool.seq_len_seq(2, l) == 210,
                    "t14 copy_seq(1, 2) after graph launch syncs both layers to seq_len=210");
        expect_true(graph_pool.seq_len_seq(0, l) == seq0_pos && eager_pool.seq_len_seq(0, l) == seq0_pos,
                    "t14 seq 0 eager length untouched and exact");
        verify_page_table_invariants_seq(graph_pool, 0, l, "t14_s0");
        verify_page_table_invariants_seq(graph_pool, 1, l, "t14_s1");
        verify_page_table_invariants_seq(graph_pool, 2, l, "t14_s2");

        std::vector<int32_t> eg, ec, g1, c1, g2, c2;
        eager_pool.read_page_tables_seq(1, l, eg, ec, st);
        graph_pool.read_page_tables_seq(1, l, g1, c1, st);
        graph_pool.read_page_tables_seq(2, l, g2, c2, st);
        expect_true(eg == g1 && ec == c1 && eg == g2 && ec == c2,
                    "t14 seq 1 & copied seq 2 page tables match eager reference");

        auto check_mat_eq = [&](BasinKvPool& pa, int32_t sa, BasinKvPool& pb, int32_t sb, int32_t len, const char* msg) {
            pa.materialize_range_seq_f16(sa, l, 0, len, d_mk_e, d_mv_e, st);
            pb.materialize_range_seq_f16(sb, l, 0, len, d_mk_g, d_mv_g, st);
            check_gpu(gpu::stream_synchronize(st), "t14 mat eq sync");
            std::vector<uint16_t> ka(static_cast<size_t>(len) * kv_stride), va(static_cast<size_t>(len) * kv_stride);
            std::vector<uint16_t> kb(static_cast<size_t>(len) * kv_stride), vb(static_cast<size_t>(len) * kv_stride);
            check_gpu(gpu::memcpy_sync(ka.data(), d_mk_e, ka.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t14 ka");
            check_gpu(gpu::memcpy_sync(va.data(), d_mv_e, va.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t14 va");
            check_gpu(gpu::memcpy_sync(kb.data(), d_mk_g, kb.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t14 kb");
            check_gpu(gpu::memcpy_sync(vb.data(), d_mv_g, vb.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t14 vb");
            expect_true(ka == kb && va == vb, msg);
        };
        check_mat_eq(eager_pool, 1, graph_pool, 1, 210, "t14 seq 1 materialized K/V matches eager");
        check_mat_eq(eager_pool, 1, graph_pool, 2, 210, "t14 copied seq 2 materialized K/V matches eager");
        check_mat_eq(eager_pool, 0, graph_pool, 0, seq0_pos, "t14 seq 0 materialized K/V matches eager");
    }

    gpu::free_device(d_mv_g);
    gpu::free_device(d_mk_g);
    gpu::free_device(d_mv_e);
    gpu::free_device(d_mk_e);
    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    gpu::free_device(d_pos);
    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_out_g[l]);
        gpu::free_device(d_out_e[l]);
        gpu::free_device(d_cur_q[l]);
        gpu::free_device(d_cur_v[l]);
        gpu::free_device(d_cur_k[l]);
        gpu::free_device(d_q[l]);
    }
    for (int32_t s = 0; s < 3; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            gpu::free_device(d_v[s][l]);
            gpu::free_device(d_k[s][l]);
        }
    }
}

// ---- Test 15: Native packed export/import round-trip & zero double-quantization drift ----
void test_packed_roundtrip_and_zero_drift(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 15: Packed export/import round-trip & zero double-quant (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    const int32_t Hq = 16, Hk = 2, D = 256, B = 16;
    const int32_t kv_stride = Hk * D;
    const size_t expected_row_b = basinkv_packed_row_bytes(Hk, D, hq_mode);

    // 15a: Short context (seq_len = 200 <= W*B=256, non-multiple of B)
    {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 64;
        cfg.block_size = B;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4; // W = 16 (256 resident)
        cfg.max_seq_len = 512;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.disable_uva = disable_uva;

        BasinKvPool src_pool, dst_pool;
        src_pool.init(cfg);
        dst_pool.init(cfg);
        expect_true(src_pool.packed_row_bytes() == expected_row_b, "t15a packed_row_bytes matches helper");

        const int32_t len = 200; // 12 full blocks + 8 open tail
        std::mt19937 rng(1501 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 5 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.8f);
        std::vector<float> h_k(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_os = nullptr, *d_od = nullptr;
        uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t15a dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t15a dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t15a dq");
        check_gpu(gpu::malloc_device(&d_os, h_q.size() * sizeof(float)), "t15a os");
        check_gpu(gpu::malloc_device(&d_od, h_q.size() * sizeof(float)), "t15a od");
        check_gpu(gpu::malloc_device(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t15a mks");
        check_gpu(gpu::malloc_device(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t15a mvs");
        check_gpu(gpu::malloc_device(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t15a mkd");
        check_gpu(gpu::malloc_device(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t15a mvd");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t15a h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t15a h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t15a h2d q");

        src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, len);
        std::vector<uint8_t> buf1(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len) * expected_row_b);
        src_pool.export_rows_packed(0, 0, len, buf1.data());
        dst_pool.import_rows_packed(0, buf1.data(), 0, len);
        dst_pool.export_rows_packed(0, 0, len, buf2.data());
        expect_true(buf1 == buf2, "t15a short context export->import->export is 100% bit-identical (flushed + open tail)");
        expect_true(dst_pool.seq_len(0) == len, "t15a dst seq_len == 200");
        verify_page_table_invariants(dst_pool, 0, "t15a_short");

        // Flushed blocks [0..192) materialize 100% bit-identically between src and dst
        src_pool.materialize_range_f16(0, 0, 192, d_mk_s, d_mv_s);
        dst_pool.materialize_range_f16(0, 0, 192, d_mk_d, d_mv_d);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        attend(d_q, src_pool.hot_k(0), src_pool.hot_v(0), src_pool.effective_pos(len - 1), 1, nullptr, 1, d_os,
               D, Hq, Hk, scale, nullptr);
        attend(d_q, dst_pool.hot_k(0), dst_pool.hot_v(0), dst_pool.effective_pos(len - 1), 1, nullptr, 1, d_od,
               D, Hq, Hk, scale, nullptr);
        check_gpu(gpu::device_synchronize(), "t15a sync");

        std::vector<uint16_t> ks(static_cast<size_t>(192) * kv_stride), vs(static_cast<size_t>(192) * kv_stride);
        std::vector<uint16_t> kd(static_cast<size_t>(192) * kv_stride), vd(static_cast<size_t>(192) * kv_stride);
        check_gpu(gpu::memcpy_sync(ks.data(), d_mk_s, ks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15a ks");
        check_gpu(gpu::memcpy_sync(vs.data(), d_mv_s, vs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15a vs");
        check_gpu(gpu::memcpy_sync(kd.data(), d_mk_d, kd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15a kd");
        check_gpu(gpu::memcpy_sync(vd.data(), d_mv_d, vd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15a vd");
        expect_true(ks == kd && vs == vd, "t15a flushed materialized K/V 100% bit-identical");

        std::vector<float> os(h_q.size()), od(h_q.size());
        check_gpu(gpu::memcpy_sync(os.data(), d_os, os.size() * sizeof(float), gpu::kDeviceToHost), "t15a os");
        check_gpu(gpu::memcpy_sync(od.data(), d_od, od.size() * sizeof(float), gpu::kDeviceToHost), "t15a od");
        float max_adiff = 0.0f;
        for (size_t i = 0; i < os.size(); ++i) max_adiff = std::max(max_adiff, std::fabs(os[i] - od[i]));
        const float attn_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.03f;
        expect_true(max_adiff < attn_tol, "t15a short context attend() matches within quant tolerance");

        gpu::free_device(d_mv_d);
        gpu::free_device(d_mk_d);
        gpu::free_device(d_mv_s);
        gpu::free_device(d_mk_s);
        gpu::free_device(d_od);
        gpu::free_device(d_os);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }

    // 15b: Long sparse context (W=128 -> 2048 resident; seq_len=2500 non-multiple and 2560 exact multiple)
    for (int32_t len : {2500, 2560}) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 64;
        cfg.block_size = B;
        basinkv_partition_window(2048, B, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len = 2816;
        cfg.transfer_cap = 8;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.disable_uva = disable_uva;

        BasinKvPool src_pool, dst_pool, chunk_pool;
        src_pool.init(cfg);
        dst_pool.init(cfg);
        chunk_pool.init(cfg);

        std::mt19937 rng(1550 + len + static_cast<int>(idx_mode) * 13 + static_cast<int>(hq_mode) * 7 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> h_k(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        // Plant a strong needle at cold block 40
        const int32_t needle_blk = 40;
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(needle_blk * B + t) * Hk + h) * D + d;
                    h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v[idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_sc_s = nullptr, *d_sc_d = nullptr;
        uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t15b dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t15b dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t15b dq");
        check_gpu(gpu::malloc_device(&d_sc_s, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t15b scs");
        check_gpu(gpu::malloc_device(&d_sc_d, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t15b scd");
        check_gpu(gpu::malloc_device(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t15b mks");
        check_gpu(gpu::malloc_device(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t15b mvs");
        check_gpu(gpu::malloc_device(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t15b mkd");
        check_gpu(gpu::malloc_device(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t15b mvd");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t15b h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t15b h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t15b h2d q");

        src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, len);
        std::vector<uint8_t> buf1(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf3(static_cast<size_t>(len) * expected_row_b);
        src_pool.export_rows_packed(0, 0, len, buf1.data());

        // Whole import
        dst_pool.import_rows_packed(0, buf1.data(), 0, len);
        dst_pool.export_rows_packed(0, 0, len, buf2.data());
        expect_true(buf1 == buf2, "t15b sparse export->import->export is 100% bit-identical");
        expect_true(dst_pool.seq_len(0) == len, "t15b dst seq_len matches");
        verify_page_table_invariants(dst_pool, 0, "t15b_dst");

        // Piecewise chunked import (non-aligned chunk size = 1000, matching Conversations piece restore)
        for (int32_t off = 0; off < len; off += 1000) {
            const int32_t take = std::min(len - off, 1000);
            chunk_pool.import_rows_packed(0, buf1.data() + static_cast<size_t>(off) * expected_row_b, off, take);
        }
        chunk_pool.export_rows_packed(0, 0, len, buf3.data());
        expect_true(buf1 == buf3, "t15b piecewise chunked import->export is 100% bit-identical");
        verify_page_table_invariants(chunk_pool, 0, "t15b_chunk");

        // Flushed blocks materialize 100% bit-identically
        const int32_t flushed_n = (len / B) * B;
        src_pool.materialize_range_f16(0, 0, flushed_n, d_mk_s, d_mv_s);
        dst_pool.materialize_range_f16(0, 0, flushed_n, d_mk_d, d_mv_d);
        src_pool.score_layer_f32(0, d_q, d_sc_s);
        dst_pool.score_layer_f32(0, d_q, d_sc_d);
        dst_pool.submit_lookahead_f32(0, d_q);
        dst_pool.wait_layer_ready(0);
        dst_pool.sync_background();
        check_gpu(gpu::device_synchronize(), "t15b sync");

        std::vector<uint16_t> ks(static_cast<size_t>(flushed_n) * kv_stride), vs(static_cast<size_t>(flushed_n) * kv_stride);
        std::vector<uint16_t> kd(static_cast<size_t>(flushed_n) * kv_stride), vd(static_cast<size_t>(flushed_n) * kv_stride);
        check_gpu(gpu::memcpy_sync(ks.data(), d_mk_s, ks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15b ks");
        check_gpu(gpu::memcpy_sync(vs.data(), d_mv_s, vs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15b vs");
        check_gpu(gpu::memcpy_sync(kd.data(), d_mk_d, kd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15b kd");
        check_gpu(gpu::memcpy_sync(vd.data(), d_mv_d, vd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15b vd");
        expect_true(ks == kd && vs == vd, "t15b sparse flushed materialized K/V 100% bit-identical");

        // Rebuilt GPU block index ranks needle #1 and lookahead admits needle + successor!
        std::vector<float> sc_d(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_gpu(gpu::memcpy_sync(sc_d.data(), d_sc_d, sc_d.size() * sizeof(float), gpu::kDeviceToHost), "t15b scd");
        const int32_t M = cfg.max_blocks();
        const int32_t nb = (len + B - 1) / B;
        const int32_t elig_end = nb - cfg.local_blocks;
        std::vector<int32_t> g2c, c2g;
        dst_pool.read_page_tables(0, g2c, c2g);
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best_b = -1;
            float best_s = -std::numeric_limits<float>::infinity();
            for (int32_t b = cfg.sink_blocks; b < elig_end; ++b) {
                float s = sc_d[static_cast<size_t>(h) * M + b];
                if (s > best_s) { best_s = s; best_b = b; }
            }
            expect_true(best_b == needle_blk, "t15b rebuilt GPU index ranks planted needle #1");
            const int32_t s40 = c2g[static_cast<size_t>(h) * M + needle_blk];
            const int32_t s41 = c2g[static_cast<size_t>(h) * M + needle_blk + 1];
            expect_true(s40 >= cfg.sink_blocks && s40 < cfg.local_slot_start(), "t15b lookahead admits needle block 40");
            expect_true(s41 >= cfg.sink_blocks && s41 < cfg.local_slot_start(), "t15b lookahead co-fetches block 41");
        }

        gpu::free_device(d_mv_d);
        gpu::free_device(d_mk_d);
        gpu::free_device(d_mv_s);
        gpu::free_device(d_mk_s);
        gpu::free_device(d_sc_d);
        gpu::free_device(d_sc_s);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- Test 16: Mid-block unaligned rollback/import, crossing W*B, sparse intra-tail & boundary ----
void test_packed_midblock_unaligned_and_rollback(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 16: Packed mid-block rollback, cross W*B, sparse intra-tail/boundary (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 1024;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool src_pool, dst_pool;
    src_pool.init(cfg);
    dst_pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, B = cfg.block_size;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = src_pool.packed_row_bytes();
    const int32_t total_n = 500; // 31 full + 4 open

    std::mt19937 rng(1601 + static_cast<int>(idx_mode) * 11 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.9f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_ka(static_cast<size_t>(200) * kv_stride);
    std::vector<float> h_va(static_cast<size_t>(200) * kv_stride);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_ka) x = nd(rng);
    for (float& x : h_va) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_ka = nullptr, *d_va = nullptr;
    uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t16 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t16 dv");
    check_gpu(gpu::malloc_device(&d_ka, h_ka.size() * sizeof(float)), "t16 dka");
    check_gpu(gpu::malloc_device(&d_va, h_va.size() * sizeof(float)), "t16 dva");
    check_gpu(gpu::malloc_device(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t16 mks");
    check_gpu(gpu::malloc_device(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t16 mvs");
    check_gpu(gpu::malloc_device(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t16 mkd");
    check_gpu(gpu::malloc_device(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t16 mvd");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t16 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t16 h2d v");
    check_gpu(gpu::memcpy_sync(d_ka, h_ka.data(), h_ka.size() * sizeof(float), gpu::kHostToDevice), "t16 h2d ka");
    check_gpu(gpu::memcpy_sync(d_va, h_va.data(), h_va.size() * sizeof(float), gpu::kHostToDevice), "t16 h2d va");

    src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, total_n);
    std::vector<uint8_t> src_buf(static_cast<size_t>(total_n) * row_b);
    src_pool.export_rows_packed(0, 0, total_n, src_buf.data());

    // 16a: Short rollback + mid-block unaligned slice (seq_len=200 -> rollback & import first=13, count=73 -> end=86)
    dst_pool.append_prefill_chunk_f32(0, d_ka, d_va, 0, 200);
    check_gpu(gpu::device_synchronize(), "t16a prefill sync");
    std::vector<uint16_t> orig_hot_k13(static_cast<size_t>(13) * kv_stride);
    std::vector<uint16_t> orig_hot_v13(static_cast<size_t>(13) * kv_stride);
    check_gpu(gpu::memcpy_sync(orig_hot_k13.data(), dst_pool.hot_k(0), orig_hot_k13.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16a hk13");
    check_gpu(gpu::memcpy_sync(orig_hot_v13.data(), dst_pool.hot_v(0), orig_hot_v13.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16a hv13");

    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(13) * row_b, 13, 73);
    expect_true(dst_pool.seq_len(0) == 86, "t16a seq_len == 86");
    verify_page_table_invariants(dst_pool, 0, "t16a_rollback_midblock");

    std::vector<uint16_t> after_hot_k13(static_cast<size_t>(13) * kv_stride);
    std::vector<uint16_t> after_hot_v13(static_cast<size_t>(13) * kv_stride);
    check_gpu(gpu::memcpy_sync(after_hot_k13.data(), dst_pool.hot_k(0), after_hot_k13.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16a hk13 after");
    check_gpu(gpu::memcpy_sync(after_hot_v13.data(), dst_pool.hot_v(0), after_hot_v13.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16a hv13 after");
    expect_true(orig_hot_k13 == after_hot_k13 && orig_hot_v13 == after_hot_v13, "t16a lossless short prefix [0..13) preserved bit-identically");

    std::vector<uint8_t> slice_out(static_cast<size_t>(73) * row_b);
    dst_pool.export_rows_packed(0, 13, 73, slice_out.data());
    expect_true(std::memcmp(slice_out.data(), src_buf.data() + static_cast<size_t>(13) * row_b, slice_out.size()) == 0,
                "t16a imported slice [13..86) re-exports 100% bit-identically");

    // 16b: Cross W*B from mid-block (first = 100, 100 % 16 = 4, count = 400 -> end = 500 > W*B = 256)
    dst_pool.reset_all();
    dst_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 100);
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(100) * row_b, 100, 400);
    expect_true(dst_pool.seq_len(0) == 500, "t16b seq_len == 500");
    verify_page_table_invariants(dst_pool, 0, "t16b_cross_wb");

    std::vector<uint8_t> out400(static_cast<size_t>(400) * row_b);
    dst_pool.export_rows_packed(0, 100, 400, out400.data());
    expect_true(std::memcmp(out400.data(), src_buf.data() + static_cast<size_t>(100) * row_b, out400.size()) == 0,
                "t16b cross W*B slice [100..500) re-exports 100% bit-identically");

    // Verify materialized [0..496) (including stitched block 6 [96..112)) matches src_pool accurately
    src_pool.materialize_range_f16(0, 0, 496, d_mk_s, d_mv_s);
    dst_pool.materialize_range_f16(0, 0, 496, d_mk_d, d_mv_d);
    check_gpu(gpu::device_synchronize(), "t16b mat sync");
    std::vector<uint16_t> mks(static_cast<size_t>(496) * kv_stride), mkd(static_cast<size_t>(496) * kv_stride);
    std::vector<uint16_t> mvs(static_cast<size_t>(496) * kv_stride), mvd(static_cast<size_t>(496) * kv_stride);
    check_gpu(gpu::memcpy_sync(mks.data(), d_mk_s, mks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16b mks");
    check_gpu(gpu::memcpy_sync(mkd.data(), d_mk_d, mkd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16b mkd");
    check_gpu(gpu::memcpy_sync(mvs.data(), d_mv_s, mvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16b mvs");
    check_gpu(gpu::memcpy_sync(mvd.data(), d_mv_d, mvd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16b mvd");
    // Rows [0..96) and [100..496) must be bit-identical; rows [96..100) quantized on CPU match within <= 1 LSB
    expect_true(std::memcmp(mks.data(), mkd.data(), static_cast<size_t>(96) * kv_stride * sizeof(uint16_t)) == 0,
                "t16b [0..96) materialized K bit-identical");
    expect_true(std::memcmp(mks.data() + static_cast<size_t>(100) * kv_stride,
                            mkd.data() + static_cast<size_t>(100) * kv_stride,
                            static_cast<size_t>(396) * kv_stride * sizeof(uint16_t)) == 0,
                "t16b [100..496) materialized K bit-identical");
    float stitch_err = 0.0f;
    for (size_t i = static_cast<size_t>(96) * kv_stride; i < static_cast<size_t>(100) * kv_stride; ++i) {
        stitch_err = std::max(stitch_err, std::fabs(f16_bits_to_f32(mks[i]) - f16_bits_to_f32(mkd[i])));
        stitch_err = std::max(stitch_err, std::fabs(f16_bits_to_f32(mvs[i]) - f16_bits_to_f32(mvd[i])));
    }
    const float stitch_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.04f;
    expect_true(stitch_err < stitch_tol, "t16b stitched prefix [96..100) accurate");

    // 16c: Sparse intra-tail (Case B), sparse block completion (Case C), and exact sparse boundary start (Case C)
    dst_pool.reset_all();
    dst_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 402); // 25 full + 2 open in sparse mode (> 256)
    // Case B: intra-tail first=402, count=5 -> end=407 (same block 25)
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(402) * row_b, 402, 5);
    expect_true(dst_pool.seq_len(0) == 407, "t16c Case B seq_len == 407");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseB_407");
    std::vector<uint8_t> out5(static_cast<size_t>(5) * row_b);
    dst_pool.export_rows_packed(0, 402, 5, out5.data());
    expect_true(std::memcmp(out5.data(), src_buf.data() + static_cast<size_t>(402) * row_b, out5.size()) == 0,
                "t16c Case B [402..407) bit-identical");

    // Case C: complete block 25 (first=407, count=9 -> end=416, exact block boundary!)
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(407) * row_b, 407, 9);
    expect_true(dst_pool.seq_len(0) == 416, "t16c block-complete seq_len == 416");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseC_416");

    // Case C: start at exact sparse block boundary (first=416, count=5 -> end=421, MUST rotate block 25 to ring!)
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(416) * row_b, 416, 5);
    expect_true(dst_pool.seq_len(0) == 421, "t16c exact-boundary start seq_len == 421");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseC_421");
    std::vector<int32_t> g2c, c2g;
    dst_pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t* g = g2c.data() + static_cast<size_t>(h) * cfg.resident_blocks();
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * cfg.max_blocks();
        expect_true(g[cfg.tail_slot()] == 26, "t16c tail_slot rebound to block 26");
        expect_true(c[25] >= cfg.local_slot_start() && c[25] < cfg.tail_slot(), "t16c block 25 rotated into local ring");
    }
    std::vector<uint8_t> out19(static_cast<size_t>(19) * row_b);
    dst_pool.export_rows_packed(0, 402, 19, out19.data());
    expect_true(std::memcmp(out19.data(), src_buf.data() + static_cast<size_t>(402) * row_b, out19.size()) == 0,
                "t16c [402..421) re-exports 100% bit-identically across Case B + Case C transitions");

    gpu::free_device(d_mv_d);
    gpu::free_device(d_mk_d);
    gpu::free_device(d_mv_s);
    gpu::free_device(d_mk_s);
    gpu::free_device(d_va);
    gpu::free_device(d_ka);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 17: CPU open-tail quantization parity vs GPU block sealing (INT8 & WHT-INT4 all dims) ----
void test_packed_cpu_gpu_open_tail_parity() {
    std::printf("Test 17: CPU open-tail quantization parity vs GPU sealing (INT8 & WHT-INT4 D=64..512)...\n");
    struct Case { BasinHostQuant hq; int32_t D; };
    const Case cases[] = {
        {BasinHostQuant::kInt8,    128},
        {BasinHostQuant::kInt8,    256},
        {BasinHostQuant::kWhtInt4,  64},
        {BasinHostQuant::kWhtInt4, 128},
        {BasinHostQuant::kWhtInt4, 192},
        {BasinHostQuant::kWhtInt4, 256},
        {BasinHostQuant::kWhtInt4, 320},
        {BasinHostQuant::kWhtInt4, 512},
    };
    for (const Case& c : cases) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = c.D;
        cfg.rope_dim = std::min(64, c.D);
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.index_mode = (c.hq == BasinHostQuant::kWhtInt4) ? BasinIndexMode::kSphereInt4 : BasinIndexMode::kQuestInt8;
        cfg.host_quant = c.hq;

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D;
        const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t row_b = pool.packed_row_bytes();

        std::mt19937 rng(1700 + D + static_cast<int>(c.hq) * 31);
        std::normal_distribution<float> nd(0.0f, 1.2f);
        std::vector<float> h_k(static_cast<size_t>(208) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(208) * kv_stride);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t17 dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t17 dv");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t17 h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t17 h2d v");

        // Prefill 199 rows -> rows [192..199) are unsealed open tail in hot_k/hot_v
        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 199);
        std::vector<uint8_t> cpu_packed(static_cast<size_t>(7) * row_b);
        pool.export_rows_packed(0, 192, 7, cpu_packed.data());

        // Complete block 12 with 9 more rows -> GPU seals block 12 from hot_k/hot_v via launch_seal_hot_slot!
        pool.append_prefill_chunk_f32(0, d_k + static_cast<size_t>(199) * kv_stride,
                                      d_v + static_cast<size_t>(199) * kv_stride, 199, 9);
        std::vector<uint8_t> gpu_packed(static_cast<size_t>(7) * row_b);
        pool.export_rows_packed(0, 192, 7, gpu_packed.data());

        const size_t k_sc_off = 2u * static_cast<size_t>(Hk) * hd;
        const size_t v_sc_off = k_sc_off + static_cast<size_t>(Hk) * sizeof(float);
        int max_code_diff = 0;
        float max_scale_rel = 0.0f;
        for (int32_t r = 0; r < 7; ++r) {
            const uint8_t* pc = cpu_packed.data() + static_cast<size_t>(r) * row_b;
            const uint8_t* pg = gpu_packed.data() + static_cast<size_t>(r) * row_b;
            for (int32_t h = 0; h < Hk; ++h) {
                float sc_k = 0.f, sg_k = 0.f, sc_v = 0.f, sg_v = 0.f;
                std::memcpy(&sc_k, pc + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sg_k, pg + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sc_v, pc + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sg_v, pg + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                max_scale_rel = std::max(max_scale_rel, std::fabs(sc_k - sg_k) / std::max(1e-7f, std::fabs(sg_k)));
                max_scale_rel = std::max(max_scale_rel, std::fabs(sc_v - sg_v) / std::max(1e-7f, std::fabs(sg_v)));
                for (int kv = 0; kv < 2; ++kv) {
                    const size_t qoff = static_cast<size_t>(kv) * static_cast<size_t>(Hk) * hd + static_cast<size_t>(h) * hd;
                    if (c.hq == BasinHostQuant::kWhtInt4) {
                        for (size_t p = 0; p < hd; ++p) {
                            const uint8_t bc = pc[qoff + p], bg = pg[qoff + p];
                            const int lo_c = static_cast<int>(bc & 0xFu), lo_g = static_cast<int>(bg & 0xFu);
                            const int hi_c = static_cast<int>((bc >> 4) & 0xFu), hi_g = static_cast<int>((bg >> 4) & 0xFu);
                            max_code_diff = std::max(max_code_diff, std::abs(lo_c - lo_g));
                            max_code_diff = std::max(max_code_diff, std::abs(hi_c - hi_g));
                        }
                    } else {
                        for (size_t d = 0; d < hd; ++d) {
                            const int qc = static_cast<int>(static_cast<int8_t>(pc[qoff + d]));
                            const int qg = static_cast<int>(static_cast<int8_t>(pg[qoff + d]));
                            max_code_diff = std::max(max_code_diff, std::abs(qc - qg));
                        }
                    }
                }
            }
        }
        expect_true(max_scale_rel < 1e-5f && max_code_diff <= 1,
                    "t17 CPU open-tail quantization matches GPU sealing (<=1 LSB)");

        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- Test 18: Multi-seq packed isolation + error/bounds handling ----
void test_packed_multiseq_isolation_and_errors(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 18: Multi-seq packed export/import isolation & bounds checks (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_seqs = 3;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim, B = cfg.block_size;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = pool.packed_row_bytes();
    const int32_t len0 = 150, len1 = 350;

    std::mt19937 rng(1801 + static_cast<int>(idx_mode) * 19 + static_cast<int>(hq_mode) * 7);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k0[2], h_v0[2], h_k1[2], h_v1[2], h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_q) x = nd(rng);
    float *d_k0[2]{}, *d_v0[2]{}, *d_k1[2]{}, *d_v1[2]{}, *d_q = nullptr;
    float *d_sc1 = nullptr, *d_sc2 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
    uint16_t *d_mk1 = nullptr, *d_mv1 = nullptr, *d_mk2 = nullptr, *d_mv2 = nullptr;

    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t18 dq");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t18 h2d q");
    check_gpu(gpu::malloc_device(&d_sc1, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t18 sc1");
    check_gpu(gpu::malloc_device(&d_sc2, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t18 sc2");
    check_gpu(gpu::malloc_device(&d_o1, h_q.size() * sizeof(float)), "t18 o1");
    check_gpu(gpu::malloc_device(&d_o2, h_q.size() * sizeof(float)), "t18 o2");
    check_gpu(gpu::malloc_device(&d_mk1, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mk1");
    check_gpu(gpu::malloc_device(&d_mv1, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mv1");
    check_gpu(gpu::malloc_device(&d_mk2, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mk2");
    check_gpu(gpu::malloc_device(&d_mv2, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mv2");

    for (int32_t l = 0; l < 2; ++l) {
        h_k0[l].resize(static_cast<size_t>(len0) * kv_stride);
        h_v0[l].resize(static_cast<size_t>(len0) * kv_stride);
        h_k1[l].resize(static_cast<size_t>(len1) * kv_stride);
        h_v1[l].resize(static_cast<size_t>(len1) * kv_stride);
        for (float& x : h_k0[l]) x = nd(rng);
        for (float& x : h_v0[l]) x = nd(rng);
        for (float& x : h_k1[l]) x = nd(rng);
        for (float& x : h_v1[l]) x = nd(rng);
        // Plant needle at block 10 in seq 1
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(10 * B + t) * Hk + h) * D + d;
                    h_k1[l][idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v1[l][idx] = (d % 2 == 0) ? 1.25f : -0.75f;
                }
            }
        }
        check_gpu(gpu::malloc_device(&d_k0[l], h_k0[l].size() * sizeof(float)), "t18 dk0");
        check_gpu(gpu::malloc_device(&d_v0[l], h_v0[l].size() * sizeof(float)), "t18 dv0");
        check_gpu(gpu::malloc_device(&d_k1[l], h_k1[l].size() * sizeof(float)), "t18 dk1");
        check_gpu(gpu::malloc_device(&d_v1[l], h_v1[l].size() * sizeof(float)), "t18 dv1");
        check_gpu(gpu::memcpy_sync(d_k0[l], h_k0[l].data(), h_k0[l].size() * sizeof(float), gpu::kHostToDevice), "t18 h2d k0");
        check_gpu(gpu::memcpy_sync(d_v0[l], h_v0[l].data(), h_v0[l].size() * sizeof(float), gpu::kHostToDevice), "t18 h2d v0");
        check_gpu(gpu::memcpy_sync(d_k1[l], h_k1[l].data(), h_k1[l].size() * sizeof(float), gpu::kHostToDevice), "t18 h2d k1");
        check_gpu(gpu::memcpy_sync(d_v1[l], h_v1[l].data(), h_v1[l].size() * sizeof(float), gpu::kHostToDevice), "t18 h2d v1");

        pool.append_prefill_chunk_seq_f32(0, l, d_k0[l], d_v0[l], 0, len0);
        pool.append_prefill_chunk_seq_f32(1, l, d_k1[l], d_v1[l], 0, len1);
    }

    // Snapshot seq 0 before exporting seq 1 -> importing into seq 2
    std::vector<uint8_t> seq0_before[2], seq0_after[2];
    for (int32_t l = 0; l < 2; ++l) {
        seq0_before[l].resize(static_cast<size_t>(len0) * row_b);
        pool.export_rows_seq_packed(0, l, 0, len0, seq0_before[l].data());
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<uint8_t> buf1(static_cast<size_t>(len1) * row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len1) * row_b);
        pool.export_rows_seq_packed(1, l, 0, len1, buf1.data());
        pool.import_rows_seq_packed(2, l, buf1.data(), 0, len1);
        pool.export_rows_seq_packed(2, l, 0, len1, buf2.data());
        expect_true(buf1 == buf2, "t18 seq1->seq2 packed round-trip 100% bit-identical");
        verify_page_table_invariants_seq(pool, 0, l, "t18_seq0");
        verify_page_table_invariants_seq(pool, 1, l, "t18_seq1");
        verify_page_table_invariants_seq(pool, 2, l, "t18_seq2");

        // Materialized flushed KV matches bit-for-bit; pre-lookahead page tables & attend() match
        const int32_t flushed = (len1 / B) * B;
        pool.materialize_range_seq_f16(1, l, 0, flushed, d_mk1, d_mv1);
        pool.materialize_range_seq_f16(2, l, 0, flushed, d_mk2, d_mv2);
        pool.score_layer_seq_f32(1, l, d_q, d_sc1);
        pool.score_layer_seq_f32(2, l, d_q, d_sc2);
        attend(d_q, pool.hot_k_seq(1, l), pool.hot_v_seq(1, l), pool.effective_pos(len1 - 1), 1, nullptr, 1, d_o1,
               D, Hq, Hk, scale, nullptr);
        attend(d_q, pool.hot_k_seq(2, l), pool.hot_v_seq(2, l), pool.effective_pos(len1 - 1), 1, nullptr, 1, d_o2,
               D, Hq, Hk, scale, nullptr);
        check_gpu(gpu::device_synchronize(), "t18 pre-lookahead sync");

        std::vector<int32_t> g1_pre, c1_pre, g2_pre, c2_pre;
        pool.read_page_tables_seq(1, l, g1_pre, c1_pre);
        pool.read_page_tables_seq(2, l, g2_pre, c2_pre);
        expect_true(g1_pre == g2_pre && c1_pre == c2_pre, "t18 seq2 initial page tables match seq1 exactly");

        std::vector<uint16_t> k1(static_cast<size_t>(flushed) * kv_stride), v1(static_cast<size_t>(flushed) * kv_stride);
        std::vector<uint16_t> k2(static_cast<size_t>(flushed) * kv_stride), v2(static_cast<size_t>(flushed) * kv_stride);
        check_gpu(gpu::memcpy_sync(k1.data(), d_mk1, k1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t18 k1");
        check_gpu(gpu::memcpy_sync(v1.data(), d_mv1, v1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t18 v1");
        check_gpu(gpu::memcpy_sync(k2.data(), d_mk2, k2.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t18 k2");
        check_gpu(gpu::memcpy_sync(v2.data(), d_mv2, v2.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t18 v2");
        expect_true(k1 == k2 && v1 == v2, "t18 seq2 materialized K/V matches seq1 bit-for-bit");

        std::vector<float> sc1(static_cast<size_t>(Hk) * cfg.max_blocks()), sc2(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_gpu(gpu::memcpy_sync(sc1.data(), d_sc1, sc1.size() * sizeof(float), gpu::kDeviceToHost), "t18 sc1");
        check_gpu(gpu::memcpy_sync(sc2.data(), d_sc2, sc2.size() * sizeof(float), gpu::kDeviceToHost), "t18 sc2");
        float max_sc_rel = 0.0f;
        const int32_t nb = (len1 + B - 1) / B;
        const int32_t elig_end = nb - cfg.local_blocks;
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best2 = -1;
            float best_s2 = -std::numeric_limits<float>::infinity();
            for (int32_t b = cfg.sink_blocks; b < elig_end; ++b) {
                const size_t bi = static_cast<size_t>(h) * cfg.max_blocks() + b;
                const float rel = std::fabs(sc1[bi] - sc2[bi]) / std::max(1.0f, std::fabs(sc1[bi]));
                max_sc_rel = std::max(max_sc_rel, rel);
                if (sc2[bi] > best_s2) { best_s2 = sc2[bi]; best2 = b; }
            }
            expect_true(best2 == 10, "t18 seq2 rebuilt index ranks planted needle block 10 #1");
        }
        const float sc_rel_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.25f : 0.02f;
        expect_true(max_sc_rel < sc_rel_tol, "t18 seq2 Quest/Sphere index scores match seq1 closely");

        std::vector<float> o1(h_q.size()), o2(h_q.size());
        check_gpu(gpu::memcpy_sync(o1.data(), d_o1, o1.size() * sizeof(float), gpu::kDeviceToHost), "t18 o1");
        check_gpu(gpu::memcpy_sync(o2.data(), d_o2, o2.size() * sizeof(float), gpu::kDeviceToHost), "t18 o2");
        float max_odiff = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) max_odiff = std::max(max_odiff, std::fabs(o1[i] - o2[i]));
        const float o_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.03f;
        expect_true(max_odiff < o_tol, "t18 seq2 attend() output matches seq1");

        // Post-lookahead: both seq 1 and seq 2 admit needle block 10 + successor block 11
        pool.submit_lookahead_seq_f32(1, l, d_q);
        pool.submit_lookahead_seq_f32(2, l, d_q);
        pool.wait_layer_ready_seq(1, l);
        pool.wait_layer_ready_seq(2, l);
        check_gpu(gpu::device_synchronize(), "t18 post-lookahead sync");
        std::vector<int32_t> g1_post, c1_post, g2_post, c2_post;
        pool.read_page_tables_seq(1, l, g1_post, c1_post);
        pool.read_page_tables_seq(2, l, g2_post, c2_post);
        for (int32_t h = 0; h < Hk; ++h) {
            const int32_t s10 = c2_post[static_cast<size_t>(h) * cfg.max_blocks() + 10];
            const int32_t s11 = c2_post[static_cast<size_t>(h) * cfg.max_blocks() + 11];
            expect_true(s10 >= cfg.sink_blocks && s10 < cfg.local_slot_start(), "t18 seq2 lookahead admits needle block 10");
            expect_true(s11 >= cfg.sink_blocks && s11 < cfg.local_slot_start(), "t18 seq2 lookahead co-fetches block 11");
        }

        seq0_after[l].resize(static_cast<size_t>(len0) * row_b);
        pool.export_rows_seq_packed(0, l, 0, len0, seq0_after[l].data());
        expect_true(seq0_before[l] == seq0_after[l] && pool.seq_len_seq(0, l) == len0,
                    "t18 seq0 completely untouched by seq1->seq2 packed transfer");
    }

    // Error & bounds checks
    std::vector<uint8_t> dummy(static_cast<size_t>(16) * row_b, 0u);
    pool.export_rows_seq_packed(0, 0, 0, 0, nullptr); // count==0 no-op even with nullptr
    pool.import_rows_seq_packed(0, 0, nullptr, 0, 0); // count==0 no-op even with nullptr
    expect_throws([&] { pool.export_rows_seq_packed(0, 0, 0, -1, dummy.data()); }, "t18 export count < 0 throws");
    expect_throws([&] { pool.import_rows_seq_packed(0, 0, dummy.data(), 0, -1); }, "t18 import count < 0 throws");
    expect_throws([&] { pool.export_rows_seq_packed(0, 0, 0, 4, nullptr); }, "t18 export nullptr throws");
    expect_throws([&] { pool.import_rows_seq_packed(0, 0, nullptr, 0, 4); }, "t18 import nullptr throws");
    expect_throws([&] { pool.export_rows_seq_packed(0, 0, -1, 4, dummy.data()); }, "t18 export first < 0 throws");
    expect_throws([&] { pool.export_rows_seq_packed(0, 0, len0 - 2, 4, dummy.data()); }, "t18 export past seq_len throws");
    expect_throws([&] { pool.import_rows_seq_packed(0, 0, dummy.data(), len0 + 1, 4); }, "t18 import gap (first > seq_len) throws");
    expect_throws([&] { pool.import_rows_seq_packed(0, 0, dummy.data(), -1, 4); }, "t18 import first < 0 throws");
    expect_throws([&] { pool.import_rows_seq_packed(1, 0, dummy.data(), cfg.max_seq_len - 2, 4); }, "t18 import past max_seq_len throws");

    gpu::free_device(d_mv2);
    gpu::free_device(d_mk2);
    gpu::free_device(d_mv1);
    gpu::free_device(d_mk1);
    gpu::free_device(d_o2);
    gpu::free_device(d_o1);
    gpu::free_device(d_sc2);
    gpu::free_device(d_sc1);
    gpu::free_device(d_q);
    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_v1[l]);
        gpu::free_device(d_k1[l]);
        gpu::free_device(d_v0[l]);
        gpu::free_device(d_k0[l]);
    }
}

// ---- Test 19: copy_seq after non-block-aligned import_rows_seq_packed (UVA & non-UVA) ----
void test_packed_copy_seq_after_import(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 19: copy_seq after non-block-aligned import_rows_seq_packed (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_seqs = 3;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = pool.packed_row_bytes();

    std::mt19937 rng(1901 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.85f);

    for (int32_t len : {201, 350}) { // short non-aligned (12*16+9) and sparse non-aligned (21*16+14)
        pool.reset_all();
        std::vector<float> h_k[2], h_v[2];
        float *d_k[2]{}, *d_v[2]{};
        std::vector<uint8_t> src_buf[2], s1_buf[2], s2_buf[2], s2_after_reset[2];

        for (int32_t l = 0; l < 2; ++l) {
            h_k[l].resize(static_cast<size_t>(len) * kv_stride);
            h_v[l].resize(static_cast<size_t>(len) * kv_stride);
            for (float& x : h_k[l]) x = nd(rng);
            for (float& x : h_v[l]) x = nd(rng);
            check_gpu(gpu::malloc_device(&d_k[l], h_k[l].size() * sizeof(float)), "t19 dk");
            check_gpu(gpu::malloc_device(&d_v[l], h_v[l].size() * sizeof(float)), "t19 dv");
            check_gpu(gpu::memcpy_sync(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), gpu::kHostToDevice), "t19 h2d k");
            check_gpu(gpu::memcpy_sync(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), gpu::kHostToDevice), "t19 h2d v");

            pool.append_prefill_chunk_seq_f32(0, l, d_k[l], d_v[l], 0, len);
            src_buf[l].resize(static_cast<size_t>(len) * row_b);
            pool.export_rows_seq_packed(0, l, 0, len, src_buf[l].data());
            pool.import_rows_seq_packed(1, l, src_buf[l].data(), 0, len);
        }

        pool.copy_seq(1, 2);

        for (int32_t l = 0; l < 2; ++l) {
            expect_true(pool.seq_len_seq(2, l) == len, "t19 copy_seq preserves imported non-aligned seq_len");
            verify_page_table_invariants_seq(pool, 2, l, "t19_dst");
            s1_buf[l].resize(static_cast<size_t>(len) * row_b);
            s2_buf[l].resize(static_cast<size_t>(len) * row_b);
            pool.export_rows_seq_packed(1, l, 0, len, s1_buf[l].data());
            pool.export_rows_seq_packed(2, l, 0, len, s2_buf[l].data());
            expect_true(s1_buf[l] == src_buf[l] && s2_buf[l] == s1_buf[l],
                        "t19 copy_seq after non-aligned packed import is 100% bit-identical (including open tail)");
        }

        // Reset src (seq 1) and verify dst (seq 2) remains bit-identical
        pool.reset_seq(1);
        for (int32_t l = 0; l < 2; ++l) {
            s2_after_reset[l].resize(static_cast<size_t>(len) * row_b);
            pool.export_rows_seq_packed(2, l, 0, len, s2_after_reset[l].data());
            expect_true(s2_after_reset[l] == src_buf[l], "t19 dst stays bit-identical after resetting src");
            gpu::free_device(d_v[l]);
            gpu::free_device(d_k[l]);
        }
    }
}

// ---- Test 20: Graph decode (device_state_dirty=true) directly followed by packed export/import ----
void test_packed_after_dirty_graph_decode(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 20: Dirty graph decode -> direct export_rows_seq_packed / import_rows_seq_packed (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_seqs = 1;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool ref_pool, graph_pool;
    ref_pool.init(cfg);
    graph_pool.init(cfg);
    expect_true(graph_pool.is_using_uva(), "t20 graph_pool uses UVA");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = graph_pool.packed_row_bytes();
    const int32_t prefill_n = 248;
    const int32_t steps1 = 25; // -> 273 (crosses 256 & 272, leaves 1 open-tail row)
    const int32_t steps2 = 5;  // -> 278 (dirty again before rollback import)
    const int32_t total_n = prefill_n + steps1 + steps2;

    std::mt19937 rng(2001 + static_cast<int>(idx_mode) * 13 + static_cast<int>(hq_mode) * 5);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t20 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_ck = nullptr, *d_cv = nullptr;
    long long* d_pos = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t20 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t20 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t20 dq");
    check_gpu(gpu::malloc_device(&d_ck, static_cast<size_t>(kv_stride) * sizeof(float)), "t20 dck");
    check_gpu(gpu::malloc_device(&d_cv, static_cast<size_t>(kv_stride) * sizeof(float)), "t20 dcv");
    check_gpu(gpu::malloc_device(&d_pos, sizeof(long long)), "t20 dpos");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t20 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t20 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t20 h2d q");

    ref_pool.append_prefill_chunk_seq_f32(0, 0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_seq_f32(0, 0, d_k, d_v, 0, prefill_n, st);
    check_gpu(gpu::stream_synchronize(st), "t20 prefill sync");

    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    graph_pool.join_all_pending(st);
    check_gpu(gpu::begin_capture(st), "t20 begin capture");
    graph_pool.append_decode_token_graph_seq_f32(0, 0, d_ck, d_cv, d_pos, st);
    graph_pool.submit_lookahead_graph_seq_f32(0, 0, d_q, st);
    graph_pool.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t20 end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t20 instantiate");
    gpu::graph_destroy(graph);

    auto replay_steps = [&](int32_t begin_pos, int32_t n_steps, bool run_ref) {
        for (int32_t s = 0; s < n_steps; ++s) {
            const long long pos = begin_pos + s;
            const size_t off = static_cast<size_t>(pos) * kv_stride;
            if (run_ref) {
                ref_pool.append_decode_token_seq_f32(0, 0, d_k + off, d_v + off, static_cast<int32_t>(pos), st);
                ref_pool.submit_lookahead_seq_f32(0, 0, d_q, st);
            }
            check_gpu(gpu::memcpy_async(d_pos, &pos, sizeof(long long), gpu::kHostToDevice, st), "t20 pos");
            check_gpu(gpu::memcpy_async(d_ck, d_k + off, static_cast<size_t>(kv_stride) * sizeof(float), gpu::kDeviceToDevice, st), "t20 ck");
            check_gpu(gpu::memcpy_async(d_cv, d_v + off, static_cast<size_t>(kv_stride) * sizeof(float), gpu::kDeviceToDevice, st), "t20 cv");
            graph_pool.mark_seq_dirty(0);
            check_gpu(gpu::graph_launch(exec, st), "t20 launch");
        }
    };

    replay_steps(prefill_n, steps1, /*run_ref=*/true);

    // Export directly while device_state_dirty == true (NO manual sync_host_state()!)
    const int32_t len1 = prefill_n + steps1;
    std::vector<uint8_t> buf_ref(static_cast<size_t>(len1) * row_b);
    std::vector<uint8_t> buf_graph(static_cast<size_t>(len1) * row_b);
    ref_pool.export_rows_seq_packed(0, 0, 0, len1, buf_ref.data(), st);
    graph_pool.export_rows_seq_packed(0, 0, 0, len1, buf_graph.data(), st);
    expect_true(graph_pool.seq_len_seq(0, 0) == len1, "t20 export_rows_seq_packed auto-syncs dirty graph seq_len");
    expect_true(buf_graph == buf_ref, "t20 dirty graph export_rows_seq_packed matches eager 100% bit-identically");

    // Advance 5 more dirty graph steps -> 278, then immediately import_rows_seq_packed (rollback to 260 + 13 -> 273)
    // WITHOUT calling sync_host_state()!
    replay_steps(len1, steps2, /*run_ref=*/false);
    graph_pool.import_rows_seq_packed(0, 0, buf_graph.data() + static_cast<size_t>(260) * row_b, 260, 13, st);
    expect_true(graph_pool.seq_len_seq(0, 0) == len1, "t20 import_rows_seq_packed auto-syncs dirty graph and rolls back");
    verify_page_table_invariants_seq(graph_pool, 0, 0, "t20_after_dirty_import");

    std::vector<uint8_t> buf_after(static_cast<size_t>(len1) * row_b);
    graph_pool.export_rows_seq_packed(0, 0, 0, len1, buf_after.data(), st);
    expect_true(buf_after == buf_graph, "t20 re-export after dirty graph import_rows_seq_packed is 100% bit-identical");

    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    gpu::free_device(d_pos);
    gpu::free_device(d_cv);
    gpu::free_device(d_ck);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

}  // namespace

int main() {
    int count = 0;
    if (gpu::device_count(&count) != gpu::kSuccess || count < 1) {
        std::printf("poly_basinkv_parity: no Metal GPU available (skipping)\n");
        return 77;
    }
    gpu::DeviceProp prop{};
    check_gpu(gpu::get_device_properties(&prop, 0), "get_device_properties");
    std::printf("poly_basinkv_parity: running on Metal GPU (%s)\n", prop.name);

    // Enable strict scoped residency to verify every dispatch registers all accessed buffers!
    gpu::metal::set_scoped_residency(true);

    test_config_and_footprint();
    test_quest_index_and_scoring();
    test_sphere_index_and_scoring();
    test_topk_successor_eviction();
    test_short_context_bit_identical();
    test_long_context_4096(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_long_context_4096(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_long_context_4096(BasinIndexMode::kQuestInt8, BasinHostQuant::kWhtInt4, false);
    test_long_context_4096(BasinIndexMode::kSphereInt4, BasinHostQuant::kInt8, false);
    test_long_context_4096(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_long_context_4096(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_metal_graph_replay(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_metal_graph_replay(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_metal_graph_replay(BasinIndexMode::kQuestInt8, BasinHostQuant::kWhtInt4, false);
    test_metal_graph_replay(BasinIndexMode::kSphereInt4, BasinHostQuant::kInt8, false);
    test_truncate_materialize_export_import();
    test_chunked_attention_ml_out();
    test_cap_override_exceeds_transfer_cap(false);
    test_cap_override_exceeds_transfer_cap(true);
    test_inkling2_basinkv_metal();
    test_multi_seq_isolation_reset_truncate(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_multi_seq_isolation_reset_truncate(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_multi_seq_isolation_reset_truncate(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_multi_seq_isolation_reset_truncate(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_multi_seq_copy_seq(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_multi_seq_copy_seq(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_multi_seq_copy_seq(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_multi_seq_copy_seq(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_multi_seq_metal_graph_replay(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_multi_seq_metal_graph_replay(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_pad_zeros_draft_gap_recovery(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_pad_zeros_draft_gap_recovery(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_scoped_dirty_sync_isolation();
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kWhtInt4, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kInt8, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_cpu_gpu_open_tail_parity();
    test_packed_multiseq_isolation_and_errors(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_packed_multiseq_isolation_and_errors(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_packed_copy_seq_after_import(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_copy_seq_after_import(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_copy_seq_after_import(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_copy_seq_after_import(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_after_dirty_graph_decode(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_packed_after_dirty_graph_decode(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_parity: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_parity: ALL PASSED\n");
    return 0;
}
