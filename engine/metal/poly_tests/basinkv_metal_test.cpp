// metal/poly_tests/basinkv_metal_test.cpp - Comprehensive Apple Silicon Metal GPU unit tests for BasinKV.
// Mirrors engine/src/poly/basinkv_test.cu plus 4096-token (> 2048 resident) steady-state and GQA kMean checks.
#include "basinkv.hpp"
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

// ---- Test 10: Multi-sequence isolation + reset_seq + truncate_seq (4 heterogeneous seqs up to 4096) ----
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

// ---- Test 21: Paged vs Static 100% bit-exact parity (UVA & non-UVA, Quest/INT8 & Sphere/WHT4) ----
void test_paged_vs_static_bit_exact(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 21: Paged vs Static bit-exact parity (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode),
                disable_uva ? "off" : "on");
    BasinKvConfig scfg;
    scfg.n_seqs = 2;
    scfg.n_layers = 2;
    scfg.n_head_q = 8;
    scfg.n_head_kv = 2;
    scfg.head_dim = 128;
    scfg.rope_dim = 64;
    scfg.block_size = 16;
    scfg.sink_blocks = 2;
    scfg.sparse_blocks = 10;
    scfg.local_blocks = 4; // W = 16 (256 resident)
    scfg.max_seq_len = 1024;
    scfg.transfer_cap = 4;
    scfg.index_mode = idx_mode;
    scfg.host_quant = hq_mode;
    scfg.disable_uva = disable_uva;

    BasinKvConfig pcfg = scfg;
    pcfg.pool_blocks = 128; // smaller than static 2 * 2 * 64 = 256 blocks

    BasinKvPool sp, pp;
    sp.init(scfg);
    pp.init(pcfg);
    expect_true(!sp.is_paged() && sp.pool_capacity_blocks() == 0, "t21 static pool is not paged");
    expect_true(pp.is_paged() && pp.pool_capacity_blocks() == 128 && pp.pool_free_blocks() == 128,
                "t21 paged pool initialized with 128 free blocks");

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t21 stream");

    const int32_t Hq = scfg.n_head_q, Hk = scfg.n_head_kv, D = scfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 265;
    const int32_t dec_steps = 20; // crosses 272 -> 285
    const int32_t total_n   = prefill_n + dec_steps;

    std::mt19937 rng(2101 + static_cast<int>(idx_mode) * 19 + static_cast<int>(hq_mode) * 7 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_os = nullptr, *d_op = nullptr;
    uint16_t *d_mks = nullptr, *d_mvs = nullptr, *d_mkp = nullptr, *d_mvp = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t21 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t21 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t21 dq");
    check_gpu(gpu::malloc_device(&d_os, h_q.size() * sizeof(float)), "t21 os");
    check_gpu(gpu::malloc_device(&d_op, h_q.size() * sizeof(float)), "t21 op");
    check_gpu(gpu::malloc_device(&d_mks, h_k.size() * sizeof(uint16_t)), "t21 mks");
    check_gpu(gpu::malloc_device(&d_mvs, h_v.size() * sizeof(uint16_t)), "t21 mvs");
    check_gpu(gpu::malloc_device(&d_mkp, h_k.size() * sizeof(uint16_t)), "t21 mkp");
    check_gpu(gpu::malloc_device(&d_mvp, h_v.size() * sizeof(uint16_t)), "t21 mvp");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d q");

    // Prefill seq 0 (layer 0 & 1)
    for (int32_t l = 0; l < 2; ++l) {
        sp.append_prefill_chunk_seq_f32(0, l, d_k, d_v, 0, prefill_n, st);
        pp.append_prefill_chunk_seq_f32(0, l, d_k, d_v, 0, prefill_n, st);
    }
    auto acc = pp.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 32 && acc.free_blocks == 96,
                "t21 prefill 265 tokens allocates exact 16*2=32 blocks");

    // Eager decode across block boundary + lookahead + attend
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int32_t s = 0; s < dec_steps; ++s) {
        const int32_t pos = prefill_n + s;
        const size_t off = static_cast<size_t>(pos) * kv_stride;
        for (int32_t l = 0; l < 2; ++l) {
            sp.append_decode_token_seq_f32(0, l, d_k + off, d_v + off, pos, st);
            pp.append_decode_token_seq_f32(0, l, d_k + off, d_v + off, pos, st);
            sp.submit_lookahead_seq_f32(0, l, d_q, st);
            pp.submit_lookahead_seq_f32(0, l, d_q, st);
        }
    }
    attend(d_q, sp.hot_k_seq(0, 0), sp.hot_v_seq(0, 0), sp.effective_pos(total_n - 1), 1, nullptr, 1, d_os,
           D, Hq, Hk, scale, st);
    attend(d_q, pp.hot_k_seq(0, 0), pp.hot_v_seq(0, 0), pp.effective_pos(total_n - 1), 1, nullptr, 1, d_op,
           D, Hq, Hk, scale, st);
    sp.materialize_range_seq_f16(0, 0, 0, total_n, d_mks, d_mvs, st);
    pp.materialize_range_seq_f16(0, 0, 0, total_n, d_mkp, d_mvp, st);
    check_gpu(gpu::stream_synchronize(st), "t21 sync");

    std::vector<float> os(h_q.size()), op(h_q.size());
    std::vector<uint16_t> ks(h_k.size()), vs(h_v.size()), kp(h_k.size()), vp(h_v.size());
    check_gpu(gpu::memcpy_sync(os.data(), d_os, os.size() * sizeof(float), gpu::kDeviceToHost), "t21 os");
    check_gpu(gpu::memcpy_sync(op.data(), d_op, op.size() * sizeof(float), gpu::kDeviceToHost), "t21 op");
    check_gpu(gpu::memcpy_sync(ks.data(), d_mks, ks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 ks");
    check_gpu(gpu::memcpy_sync(vs.data(), d_mvs, vs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 vs");
    check_gpu(gpu::memcpy_sync(kp.data(), d_mkp, kp.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 kp");
    check_gpu(gpu::memcpy_sync(vp.data(), d_mvp, vp.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 vp");

    expect_true(os == op, "t21 paged attention output 100% bit-identical to static");
    expect_true(ks == kp && vs == vp, "t21 paged materialized K/V 100% bit-identical to static");

    std::vector<int32_t> sg, sc, pg, pc;
    sp.read_page_tables_seq(0, 0, sg, sc, st);
    pp.read_page_tables_seq(0, 0, pg, pc, st);
    expect_true(sg == pg && sc == pc, "t21 paged page tables 100% identical to static");

    const size_t row_b = sp.packed_row_bytes();
    std::vector<uint8_t> exps(static_cast<size_t>(total_n) * row_b);
    std::vector<uint8_t> expp(static_cast<size_t>(total_n) * row_b);
    sp.export_rows_seq_packed(0, 0, 0, total_n, exps.data(), st);
    pp.export_rows_seq_packed(0, 0, 0, total_n, expp.data(), st);
    expect_true(exps == expp, "t21 paged packed export 100% bit-identical to static");

    // Cross-block truncate to 198 (releases block 12 on paged pool) then mid-block packed import back to total_n:
    // [0..192) and [198..total_n) must be 100% bit-identical; [192..198) was released & re-quantized from hot_k/v
    // in paged mode (while static retains the old cold slot), so verify bit-identity on [0..192) & [198..total_n),
    // plus bit-identical block-aligned import from 192 and bit-identical mid-block prefill from 198!
    sp.truncate_layer_seq(0, 0, 198, st);
    pp.truncate_layer_seq(0, 0, 198, st);
    acc = pp.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == (12 + 17),
                "t21 cross-block truncate releases exact 5 blocks on layer 0");

    sp.import_rows_seq_packed(0, 0, exps.data() + static_cast<size_t>(198) * row_b, 198, total_n - 198, st);
    pp.import_rows_seq_packed(0, 0, expp.data() + static_cast<size_t>(198) * row_b, 198, total_n - 198, st);
    std::vector<uint8_t> exps2(static_cast<size_t>(total_n) * row_b);
    std::vector<uint8_t> expp2(static_cast<size_t>(total_n) * row_b);
    sp.export_rows_seq_packed(0, 0, 0, total_n, exps2.data(), st);
    pp.export_rows_seq_packed(0, 0, 0, total_n, expp2.data(), st);
    expect_true(std::memcmp(exps2.data(), expp2.data(), static_cast<size_t>(192) * row_b) == 0 &&
                std::memcmp(exps2.data() + static_cast<size_t>(198) * row_b,
                            expp2.data() + static_cast<size_t>(198) * row_b,
                            static_cast<size_t>(total_n - 198) * row_b) == 0,
                "t21 mid-block packed import matches static bit-identically on [0..192) and [198..total_n)");

    // Block-aligned truncate to 192 + packed import -> 100% bit-identical across ALL rows
    sp.truncate_layer_seq(0, 0, 192, st);
    pp.truncate_layer_seq(0, 0, 192, st);
    sp.import_rows_seq_packed(0, 0, exps.data() + static_cast<size_t>(192) * row_b, 192, total_n - 192, st);
    pp.import_rows_seq_packed(0, 0, expp.data() + static_cast<size_t>(192) * row_b, 192, total_n - 192, st);
    sp.export_rows_seq_packed(0, 0, 0, total_n, exps2.data(), st);
    pp.export_rows_seq_packed(0, 0, 0, total_n, expp2.data(), st);
    expect_true(exps2 == expp2, "t21 block-aligned packed import matches static 100% bit-identically");

    // Mid-block truncate to 198 + prefill chunk -> 100% bit-identical across ALL rows
    sp.truncate_layer_seq(0, 0, 198, st);
    pp.truncate_layer_seq(0, 0, 198, st);
    sp.append_prefill_chunk_seq_f32(0, 0, d_k + static_cast<size_t>(198) * kv_stride,
                                    d_v + static_cast<size_t>(198) * kv_stride, 198, total_n - 198, st);
    pp.append_prefill_chunk_seq_f32(0, 0, d_k + static_cast<size_t>(198) * kv_stride,
                                    d_v + static_cast<size_t>(198) * kv_stride, 198, total_n - 198, st);
    sp.export_rows_seq_packed(0, 0, 0, total_n, exps2.data(), st);
    pp.export_rows_seq_packed(0, 0, 0, total_n, expp2.data(), st);
    expect_true(exps2 == expp2, "t21 mid-block truncate + prefill matches static 100% bit-identically");

    pp.reset_all(st);
    acc = pp.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == 128,
                "t21 reset_all reclaims 100% of physical blocks");

    gpu::stream_destroy(st);
    gpu::free_device(d_mvp);
    gpu::free_device(d_mkp);
    gpu::free_device(d_mvs);
    gpu::free_device(d_mks);
    gpu::free_device(d_op);
    gpu::free_device(d_os);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 22: Multi-seq CoW copy_seq, partial-tail write fault, and truncate refcount accounting ----
void test_paged_cow_copy_fault_truncate() {
    std::printf("Test 22: Paged CoW copy_seq, partial-tail write fault & truncate refcount accounting...\n");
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
    cfg.index_mode = BasinIndexMode::kSphereInt4;
    cfg.host_quant = BasinHostQuant::kWhtInt4;
    cfg.pool_blocks = 80;

    BasinKvPool pool;
    pool.init(cfg);
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t22 stream");

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = pool.packed_row_bytes();
    const int32_t init_n = 205; // 12 full blocks + 13 partial tail rows in block 12
    const int32_t ext_n  = 225; // finishes block 12 & 13 + 1 row in block 14

    std::mt19937 rng(2202);
    std::normal_distribution<float> nd(0.0f, 0.9f);
    std::vector<float> h_k0(static_cast<size_t>(ext_n) * kv_stride);
    std::vector<float> h_v0(static_cast<size_t>(ext_n) * kv_stride);
    std::vector<float> h_k1(static_cast<size_t>(ext_n) * kv_stride);
    std::vector<float> h_v1(static_cast<size_t>(ext_n) * kv_stride);
    for (float& x : h_k0) x = nd(rng);
    for (float& x : h_v0) x = nd(rng);
    for (float& x : h_k1) x = nd(rng);
    for (float& x : h_v1) x = nd(rng);

    float *d_k0 = nullptr, *d_v0 = nullptr, *d_k1 = nullptr, *d_v1 = nullptr;
    check_gpu(gpu::malloc_device(&d_k0, h_k0.size() * sizeof(float)), "t22 dk0");
    check_gpu(gpu::malloc_device(&d_v0, h_v0.size() * sizeof(float)), "t22 dv0");
    check_gpu(gpu::malloc_device(&d_k1, h_k1.size() * sizeof(float)), "t22 dk1");
    check_gpu(gpu::malloc_device(&d_v1, h_v1.size() * sizeof(float)), "t22 dv1");
    check_gpu(gpu::memcpy_sync(d_k0, h_k0.data(), h_k0.size() * sizeof(float), gpu::kHostToDevice), "t22 h2d k0");
    check_gpu(gpu::memcpy_sync(d_v0, h_v0.data(), h_v0.size() * sizeof(float), gpu::kHostToDevice), "t22 h2d v0");
    check_gpu(gpu::memcpy_sync(d_k1, h_k1.data(), h_k1.size() * sizeof(float), gpu::kHostToDevice), "t22 h2d k1");
    check_gpu(gpu::memcpy_sync(d_v1, h_v1.data(), h_v1.size() * sizeof(float), gpu::kHostToDevice), "t22 h2d v1");

    // Seed seq 0 via prefill -> export packed -> re-import so block 12 is an allocated partial block in cold pool!
    for (int32_t l = 0; l < 2; ++l) pool.append_prefill_chunk_seq_f32(0, l, d_k0, d_v0, 0, init_n, st);
    std::vector<uint8_t> packed_init(static_cast<size_t>(init_n) * row_b);
    pool.export_rows_seq_packed(0, 0, 0, init_n, packed_init.data(), st);

    // Prepare distinct suffix packed rows from h_k1/h_v1 for seq 2's mid-block CoW import
    pool.reset_seq(2, st);
    pool.append_prefill_chunk_seq_f32(2, 0, d_k1, d_v1, 0, ext_n, st);
    std::vector<uint8_t> packed_s2_ext(static_cast<size_t>(ext_n) * row_b);
    pool.export_rows_seq_packed(2, 0, 0, ext_n, packed_s2_ext.data(), st);
    pool.reset_seq(2, st);

    // Re-import packed_init into seq 0 (both layers) so block 12 IS mapped in block_table[12] with 13 partial rows
    pool.reset_seq(0, st);
    for (int32_t l = 0; l < 2; ++l) pool.import_rows_seq_packed(0, l, packed_init.data(), 0, init_n, st);
    auto acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 26 && acc.free_blocks == 54,
                "t22 partial packed import holds 13*2=26 physical blocks");

    // Copy seq 0 -> seq 1 and seq 2: O(M) CoW share must allocate ZERO new blocks!
    pool.copy_seq(0, 1, st);
    pool.copy_seq(0, 2, st);
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 26 && acc.free_blocks == 54 && acc.total_refs == 78,
                "t22 copy_seq to 2 peers allocates 0 physical blocks (refcount=3 each)");

    std::vector<int32_t> bt0, bt1, bt2;
    pool.read_block_table_seq(0, 0, bt0, st);
    pool.read_block_table_seq(1, 0, bt1, st);
    pool.read_block_table_seq(2, 0, bt2, st);
    expect_true(bt0 == bt1 && bt0 == bt2 && bt0[12] >= 0, "t22 seq 0/1/2 share identical physical blocks including partial block 12");

    // 1) CoW write fault on seq 1 via eager decode across block boundary (205 -> 225)
    for (int32_t pos = init_n; pos < ext_n; ++pos) {
        const size_t off = static_cast<size_t>(pos) * kv_stride;
        for (int32_t l = 0; l < 2; ++l) {
            pool.append_decode_token_seq_f32(1, l, d_k1 + off, d_v1 + off, pos, st);
        }
    }
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent, "t22 pool accounting consistent after seq 1 GPU CoW decode fault");

    // 2) CoW write fault on seq 2 via mid-block packed import [205..225) preserving [192..205)!
    pool.import_rows_seq_packed(2, 0, packed_s2_ext.data() + static_cast<size_t>(init_n) * row_b,
                                init_n, ext_n - init_n, st);
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent, "t22 pool accounting consistent after seq 2 mid-block CoW import fault");

    // Verify block sharing vs private CoW blocks on layer 0
    pool.read_block_table_seq(0, 0, bt0, st);
    pool.read_block_table_seq(1, 0, bt1, st);
    pool.read_block_table_seq(2, 0, bt2, st);
    bool prefix_shared = true;
    for (int32_t b = 0; b < 12; ++b) {
        if (bt0[b] < 0 || bt0[b] != bt1[b] || bt0[b] != bt2[b]) prefix_shared = false;
    }
    expect_true(prefix_shared, "t22 full blocks [0..11] remain CoW-shared across all 3 sequences");
    expect_true(bt1[12] >= 0 && bt2[12] >= 0 && bt0[12] != bt1[12] && bt0[12] != bt2[12] && bt1[12] != bt2[12],
                "t22 partial tail block 12 CoW-faulted to distinct private physical blocks on seq 1 & seq 2");

    // Verify seq 0's original 205 rows are 100% untouched, and seq 2 preserved [0..205) + appended [205..225)!
    std::vector<uint8_t> s0_after(static_cast<size_t>(init_n) * row_b);
    std::vector<uint8_t> s2_after(static_cast<size_t>(ext_n) * row_b);
    pool.export_rows_seq_packed(0, 0, 0, init_n, s0_after.data(), st);
    pool.export_rows_seq_packed(2, 0, 0, ext_n, s2_after.data(), st);
    expect_true(s0_after == packed_init, "t22 seq 0 shared prefix & partial tail 100% uncorrupted");
    expect_true(std::memcmp(s2_after.data(), packed_init.data(), static_cast<size_t>(init_n) * row_b) == 0,
                "t22 seq 2 mid-block CoW fault preserved [0..205) prefix rows bit-identically");
    expect_true(std::memcmp(s2_after.data() + static_cast<size_t>(init_n) * row_b,
                            packed_s2_ext.data() + static_cast<size_t>(init_n) * row_b,
                            static_cast<size_t>(ext_n - init_n) * row_b) == 0,
                "t22 seq 2 mid-block CoW fault wrote [205..225) suffix rows bit-identically");

    // Truncate seq 1 to 100 (cross-block) and reset seq 0 -> seq 2 must stay intact
    pool.truncate_seq(1, 100, st);
    pool.reset_seq(0, st);
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent, "t22 accounting consistent after truncate(seq1) + reset(seq0)");
    std::vector<uint8_t> s2_check(static_cast<size_t>(ext_n) * row_b);
    pool.export_rows_seq_packed(2, 0, 0, ext_n, s2_check.data(), st);
    expect_true(s2_check == s2_after, "t22 seq 2 remains 100% intact after seq 0 reset and seq 1 truncate");

    // Reset remaining sequences -> 100% of pool blocks returned to free_stack
    pool.reset_seq(1, st);
    pool.reset_seq(2, st);
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == 80,
                "t22 all physical blocks reclaimed after resetting all sequences");

    gpu::stream_destroy(st);
    gpu::free_device(d_v1);
    gpu::free_device(d_k1);
    gpu::free_device(d_v0);
    gpu::free_device(d_k0);
}

// ---- Test 23: Paged multi-seq Metal Graph/ICB 64-step decode across 4 block boundaries ----
void test_paged_multiseq_metal_graph(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 23: Paged multi-seq Metal Graph 64-step decode (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig scfg;
    scfg.n_seqs = 2;
    scfg.n_layers = 2;
    scfg.n_head_q = 8;
    scfg.n_head_kv = 2;
    scfg.head_dim = 128;
    scfg.rope_dim = 64;
    scfg.block_size = 16;
    scfg.sink_blocks = 2;
    scfg.sparse_blocks = 10;
    scfg.local_blocks = 4; // W = 16 (256 resident)
    scfg.max_seq_len = 1024;
    scfg.transfer_cap = 4;
    scfg.index_mode = idx_mode;
    scfg.host_quant = hq_mode;

    BasinKvConfig pcfg = scfg;
    pcfg.pool_blocks = 96;

    BasinKvPool ref_pool, graph_pool;
    ref_pool.init(scfg);
    graph_pool.init(pcfg);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t23 stream");

    const int32_t Hq = scfg.n_head_q, Hk = scfg.n_head_kv, D = scfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 250;
    const int32_t steps = 64; // 250 -> 314 (crosses 256, 272, 288, 304)
    const int32_t total_n = prefill_n + steps;

    std::mt19937 rng(2301 + static_cast<int>(idx_mode) * 13);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k[2][2], h_v[2][2], h_q[2];
    float *d_k[2][2]{}, *d_v[2][2]{}, *d_q[2]{};
    float *d_ck[2][2]{}, *d_cv[2][2]{}, *d_cq[2]{}, *d_oe[2][2]{}, *d_og[2][2]{};
    long long* d_pos[2]{};

    for (int32_t s = 0; s < 2; ++s) {
        check_gpu(gpu::malloc_device(&d_pos[s], sizeof(long long)), "t23 dpos");
        for (int32_t l = 0; l < 2; ++l) {
            h_k[s][l].resize(static_cast<size_t>(total_n) * kv_stride);
            h_v[s][l].resize(static_cast<size_t>(total_n) * kv_stride);
            for (float& x : h_k[s][l]) x = nd(rng);
            for (float& x : h_v[s][l]) x = nd(rng);
            check_gpu(gpu::malloc_device(&d_k[s][l], h_k[s][l].size() * sizeof(float)), "t23 dk");
            check_gpu(gpu::malloc_device(&d_v[s][l], h_v[s][l].size() * sizeof(float)), "t23 dv");
            check_gpu(gpu::memcpy_sync(d_k[s][l], h_k[s][l].data(), h_k[s][l].size() * sizeof(float), gpu::kHostToDevice), "t23 h2d k");
            check_gpu(gpu::memcpy_sync(d_v[s][l], h_v[s][l].data(), h_v[s][l].size() * sizeof(float), gpu::kHostToDevice), "t23 h2d v");
            check_gpu(gpu::malloc_device(&d_ck[s][l], kv_stride * sizeof(float)), "t23 dck");
            check_gpu(gpu::malloc_device(&d_cv[s][l], kv_stride * sizeof(float)), "t23 dcv");
            check_gpu(gpu::malloc_device(&d_oe[s][l], static_cast<size_t>(Hq) * D * sizeof(float)), "t23 doe");
            check_gpu(gpu::malloc_device(&d_og[s][l], static_cast<size_t>(Hq) * D * sizeof(float)), "t23 dog");
        }
    }
    for (int32_t l = 0; l < 2; ++l) {
        h_q[l].resize(static_cast<size_t>(steps) * Hq * D);
        for (float& x : h_q[l]) x = nd(rng);
        check_gpu(gpu::malloc_device(&d_q[l], h_q[l].size() * sizeof(float)), "t23 dq");
        check_gpu(gpu::memcpy_sync(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), gpu::kHostToDevice), "t23 h2d q");
        check_gpu(gpu::malloc_device(&d_cq[l], static_cast<size_t>(Hq) * D * sizeof(float)), "t23 dcq");
    }

    // Prefill seq 0, then copy_seq(0, 1) so both start CoW-sharing blocks [0..14]
    for (int32_t l = 0; l < 2; ++l) {
        ref_pool.append_prefill_chunk_seq_f32(0, l, d_k[0][l], d_v[0][l], 0, prefill_n, st);
        graph_pool.append_prefill_chunk_seq_f32(0, l, d_k[0][l], d_v[0][l], 0, prefill_n, st);
    }
    ref_pool.copy_seq(0, 1, st);
    graph_pool.copy_seq(0, 1, st);
    check_gpu(gpu::stream_synchronize(st), "t23 prefill sync");

    // Capture Metal Graph decoding BOTH seq 0 and seq 1 across both layers
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    graph_pool.join_all_pending(st);
    check_gpu(gpu::begin_capture(st), "t23 begin capture");
    for (int32_t l = 0; l < 2; ++l) {
        for (int32_t s = 0; s < 2; ++s) {
            graph_pool.append_decode_token_graph_seq_f32(s, l, d_ck[s][l], d_cv[s][l], d_pos[s], st);
            attend(d_cq[l], graph_pool.hot_k_seq(s, l), graph_pool.hot_v_seq(s, l), 0, 1, nullptr, 1, d_og[s][l],
                   D, Hq, Hk, scale, st, 0, 0, false, graph_pool.d_eff_pos_seq(s, l), scfg.resident_tokens());
            graph_pool.submit_lookahead_graph_seq_f32(s, l, d_cq[l], st);
        }
    }
    graph_pool.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t23 end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t23 instantiate");
    gpu::graph_destroy(graph);

    const int32_t active_seqs[2] = {0, 1};
    float max_diff = 0.0f;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    for (int32_t step = 0; step < steps; ++step) {
        const long long pos = prefill_n + step;
        const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
        const size_t q_off  = static_cast<size_t>(step) * Hq * D;

        graph_pool.ensure_decode_headroom(active_seqs, 2, 1, st, /*allow_sync=*/true);
        for (int32_t s = 0; s < 2; ++s) {
            check_gpu(gpu::memcpy_async(d_pos[s], &pos, sizeof(long long), gpu::kHostToDevice, st), "t23 pos");
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_async(d_ck[s][l], d_k[s][l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t23 ck");
                check_gpu(gpu::memcpy_async(d_cv[s][l], d_v[s][l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t23 cv");
            }
        }
        for (int32_t l = 0; l < 2; ++l) {
            check_gpu(gpu::memcpy_async(d_cq[l], d_q[l] + q_off, static_cast<size_t>(Hq) * D * sizeof(float), gpu::kDeviceToDevice, st), "t23 cq");
        }
        graph_pool.mark_seq_dirty(0);
        graph_pool.mark_seq_dirty(1);
        check_gpu(gpu::graph_launch(exec, st), "t23 launch");

        for (int32_t l = 0; l < 2; ++l) {
            for (int32_t s = 0; s < 2; ++s) {
                ref_pool.append_decode_token_seq_f32(s, l, d_k[s][l] + kv_off, d_v[s][l] + kv_off, static_cast<int32_t>(pos), st);
                attend(d_q[l] + q_off, ref_pool.hot_k_seq(s, l), ref_pool.hot_v_seq(s, l),
                       ref_pool.effective_pos(pos), 1, nullptr, 1, d_oe[s][l], D, Hq, Hk, scale, st);
                ref_pool.submit_lookahead_seq_f32(s, l, d_q[l] + q_off, st);
            }
        }
        for (int32_t s = 0; s < 2; ++s) {
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_async(oe.data(), d_oe[s][l], oe.size() * sizeof(float), gpu::kDeviceToHost, st), "t23 d2h oe");
                check_gpu(gpu::memcpy_async(og.data(), d_og[s][l], og.size() * sizeof(float), gpu::kDeviceToHost, st), "t23 d2h og");
                check_gpu(gpu::stream_synchronize(st), "t23 step sync");
                for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
            }
        }
    }
    expect_true(max_diff < 1e-4f, "t23 paged multi-seq graph 64-step attention matches eager static");

    graph_pool.sync_host_state(st);
    auto acc = graph_pool.verify_pool_accounting(st);
    // Shared blocks [0..14] = 15 per layer (30 total) + diverged [15..18] = 4 per seq per layer (16 total) -> 46 blocks!
    expect_true(acc.consistent && !acc.oom_flag && acc.used_blocks == 46,
                "t23 graph decode allocates exact 30 shared + 16 diverged = 46 physical blocks");

    std::vector<int32_t> bt0, bt1;
    graph_pool.read_block_table_seq(0, 0, bt0, st);
    graph_pool.read_block_table_seq(1, 0, bt1, st);
    bool shared_ok = true, div_ok = true;
    for (int32_t b = 0; b < 15; ++b) if (bt0[b] < 0 || bt0[b] != bt1[b]) shared_ok = false;
    for (int32_t b = 15; b < 19; ++b) if (bt0[b] < 0 || bt1[b] < 0 || bt0[b] == bt1[b]) div_ok = false;
    expect_true(shared_ok && div_ok, "t23 graph decode preserves CoW prefix [0..14] and allocates private [15..18]");

    uint16_t *d_mke = nullptr, *d_mve = nullptr, *d_mkg = nullptr, *d_mvg = nullptr;
    check_gpu(gpu::malloc_device(&d_mke, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t23 mke");
    check_gpu(gpu::malloc_device(&d_mve, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t23 mve");
    check_gpu(gpu::malloc_device(&d_mkg, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t23 mkg");
    check_gpu(gpu::malloc_device(&d_mvg, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t23 mvg");
    for (int32_t s = 0; s < 2; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            ref_pool.materialize_range_seq_f16(s, l, 0, total_n, d_mke, d_mve, st);
            graph_pool.materialize_range_seq_f16(s, l, 0, total_n, d_mkg, d_mvg, st);
            check_gpu(gpu::stream_synchronize(st), "t23 mat sync");
            std::vector<uint16_t> ke(static_cast<size_t>(total_n) * kv_stride), ve(static_cast<size_t>(total_n) * kv_stride);
            std::vector<uint16_t> kg(static_cast<size_t>(total_n) * kv_stride), vg(static_cast<size_t>(total_n) * kv_stride);
            check_gpu(gpu::memcpy_sync(ke.data(), d_mke, ke.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t23 ke");
            check_gpu(gpu::memcpy_sync(ve.data(), d_mve, ve.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t23 ve");
            check_gpu(gpu::memcpy_sync(kg.data(), d_mkg, kg.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t23 kg");
            check_gpu(gpu::memcpy_sync(vg.data(), d_mvg, vg.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t23 vg");
            expect_true(ke == kg && ve == vg, "t23 materialized K/V matches eager static 100% bit-identically");
        }
    }

    gpu::free_device(d_mvg);
    gpu::free_device(d_mkg);
    gpu::free_device(d_mve);
    gpu::free_device(d_mke);
    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_cq[l]);
        gpu::free_device(d_q[l]);
    }
    for (int32_t s = 0; s < 2; ++s) {
        gpu::free_device(d_pos[s]);
        for (int32_t l = 0; l < 2; ++l) {
            gpu::free_device(d_og[s][l]);
            gpu::free_device(d_oe[s][l]);
            gpu::free_device(d_cv[s][l]);
            gpu::free_device(d_ck[s][l]);
            gpu::free_device(d_v[s][l]);
            gpu::free_device(d_k[s][l]);
        }
    }
}

// ---- Test 24: Pool exhaustion Tier-1 LRU eviction, atomic prefill throw & GPU OOM CoW protection ----
void test_paged_pool_exhaustion_and_eviction() {
    std::printf("Test 24: Paged pool exhaustion, Tier-1 LRU prefix eviction & GPU OOM CoW protection...\n");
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
    cfg.index_mode = BasinIndexMode::kSphereInt4;
    cfg.host_quant = BasinHostQuant::kWhtInt4;
    cfg.pool_blocks = 24; // tight: only 24 physical blocks total across all 3 seqs * 2 layers!

    BasinKvPool pool;
    pool.init(cfg);
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t24 stream");

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = pool.packed_row_bytes();

    std::mt19937 rng(2404);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(256) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(256) * kv_stride);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    float *d_k = nullptr, *d_v = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t24 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t24 dv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t24 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t24 h2d v");

    // 1) Fill seq 0 with 128 tokens (8 blks * 2 layers = 16 blocks), capture CoW prefix, then reset seq 0
    for (int32_t l = 0; l < 2; ++l) pool.append_prefill_chunk_seq_f32(0, l, d_k, d_v, 0, 128, st);
    const uint64_t snap1 = pool.capture_prefix_cow(0, 128, st);
    expect_true(snap1 != 0 && pool.has_prefix_cow(snap1), "t24 captured snap1");
    pool.reset_seq(0, st);
    auto acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 16 && acc.free_blocks == 8 && acc.live_prefixes == 1,
                "t24 snap1 keeps 16 blocks alive after seq 0 reset");

    // 2) Prefill seq 1 needing 10 blocks on layer 0 (> 8 free): Tier-1 auto-evicts snap1 and succeeds!
    pool.append_prefill_chunk_seq_f32(1, 0, d_k, d_v, 0, 160, st);
    pool.append_prefill_chunk_seq_f32(1, 1, d_k, d_v, 0, 160, st);
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && !pool.has_prefix_cow(snap1) && acc.used_blocks == 20 && acc.free_blocks == 4,
                "t24 Tier-1 LRU auto-eviction reclaimed snap1 so seq 1 prefill succeeded");

    // 3) Atomic prefill exhaustion: seq 2 asking for 6 blocks (> 4 free) throws BasinKvPoolExhausted with ZERO leak!
    bool threw_prefill = false;
    try {
        pool.append_prefill_chunk_seq_f32(2, 0, d_k, d_v, 0, 96, st);
    } catch (const BasinKvPoolExhausted&) {
        threw_prefill = true;
    }
    acc = pool.verify_pool_accounting(st);
    expect_true(threw_prefill && acc.consistent && acc.free_blocks == 4 && pool.seq_len_seq(2, 0) == 0,
                "t24 prefill OOM throws BasinKvPoolExhausted atomically with zero leak");

    // 4) GPU decode OOM protection on a CoW-shared block:
    // Drain last 4 blocks with seq 2 (32 tokens * 2 layers = 4 blocks -> 0 free!), then copy_seq(1, 0)
    // and decode seq 0 across boundary 160 -> 176 (needs 1 block for block 10) AND verify shared seq 1 is intact!
    for (int32_t l = 0; l < 2; ++l) pool.append_prefill_chunk_seq_f32(2, l, d_k, d_v, 0, 32, st);
    pool.copy_seq(1, 0, st);
    std::vector<uint8_t> s1_before(static_cast<size_t>(160) * row_b);
    pool.export_rows_seq_packed(1, 0, 0, 160, s1_before.data(), st);

    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.free_blocks == 0, "t24 pool completely full (free=0)");

    // Decode 17 tokens on seq 0 layer 0 (160..176): token 176 triggers GPU boundary alloc for block 10 while free == 0!
    for (int32_t pos = 160; pos <= 176; ++pos) {
        const size_t off = static_cast<size_t>(pos) * kv_stride;
        pool.append_decode_token_seq_f32(0, 0, d_k + off, d_v + off, pos, st);
    }
    bool threw_gpu_oom = false;
    try {
        pool.check_pool_oom(st);
    } catch (const BasinKvPoolExhausted&) {
        threw_gpu_oom = true;
    }
    expect_true(threw_gpu_oom, "t24 GPU boundary alloc with free=0 triggers d_pool_oom and throws BasinKvPoolExhausted");

    // Verify seq 1's shared blocks were NEVER overwritten and pool accounting stays 100% consistent!
    std::vector<uint8_t> s1_after(static_cast<size_t>(160) * row_b);
    pool.export_rows_seq_packed(1, 0, 0, 160, s1_after.data(), st);
    expect_true(s1_after == s1_before, "t24 GPU OOM never corrupts shared peer blocks");
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && !acc.oom_flag && acc.free_blocks == 0,
                "t24 pool accounting stays consistent and oom_flag cleared after throw");

    pool.reset_all(st);
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.free_blocks == 24 && acc.used_blocks == 0,
                "t24 reset_all reclaims 100% of blocks after OOM recovery");

    gpu::stream_destroy(st);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 25: Direct CoW prefix snapshot capture, full/partial mount, lagging draft layer & needle recall ----
void test_paged_direct_cow_prefix_snapshot(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 25: Direct CoW prefix snapshot mount, partial target & needle recall (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_seqs = 2;
    cfg.n_layers = 2; // layer 0 = main, layer 1 = lagging draft (len=0)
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
    cfg.pool_blocks = 64;

    BasinKvPool pool;
    pool.init(cfg);
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t25 stream");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim, B = cfg.block_size;
    const int32_t kv_stride = Hk * D;
    const int32_t len = 310; // 19 full blocks + 6 open tail (> 256 resident -> sparse!)
    const int32_t needle_blk = 6;

    std::mt19937 rng(2505 + static_cast<int>(idx_mode) * 17);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(len) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(len) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);
    for (int32_t t = 0; t < B; ++t) {
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(needle_blk * B + t) * Hk + h) * D + d;
                h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                h_v[idx] = (d % 2 == 0) ? 1.25f : -0.75f;
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_sc = nullptr;
    uint16_t *d_mk0 = nullptr, *d_mv0 = nullptr, *d_mk1 = nullptr, *d_mv1 = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t25 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t25 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t25 dq");
    check_gpu(gpu::malloc_device(&d_sc, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t25 dsc");
    check_gpu(gpu::malloc_device(&d_mk0, h_k.size() * sizeof(uint16_t)), "t25 mk0");
    check_gpu(gpu::malloc_device(&d_mv0, h_v.size() * sizeof(uint16_t)), "t25 mv0");
    check_gpu(gpu::malloc_device(&d_mk1, h_k.size() * sizeof(uint16_t)), "t25 mk1");
    check_gpu(gpu::malloc_device(&d_mv1, h_v.size() * sizeof(uint16_t)), "t25 mv1");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t25 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t25 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t25 h2d q");

    // Populate ONLY layer 0 on seq 0 (leave layer 1 empty to test lagging draft layer!)
    pool.append_prefill_chunk_seq_f32(0, 0, d_k, d_v, 0, len, st);
    pool.materialize_range_seq_f16(0, 0, 0, len, d_mk0, d_mv0, st);
    check_gpu(gpu::stream_synchronize(st), "t25 orig mat sync");
    std::vector<uint16_t> orig_k(h_k.size()), orig_v(h_v.size());
    check_gpu(gpu::memcpy_sync(orig_k.data(), d_mk0, orig_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t25 orig_k");
    check_gpu(gpu::memcpy_sync(orig_v.data(), d_mv0, orig_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t25 orig_v");

    const uint64_t snap = pool.capture_prefix_cow(0, len, st);
    expect_true(snap != 0 && pool.has_prefix_cow(snap) && pool.prefix_cow_index_bytes(snap) > 0,
                "t25 capture_prefix_cow succeeded with compact index metadata");
    auto acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 19 && acc.seq_refs == 19 && acc.prefix_refs == 19,
                "t25 capture_prefix_cow shares 19 blocks with zero extra allocs and skips empty draft layer");

    // Reset seq 0: snapshot alone keeps 19 blocks alive
    pool.reset_seq(0, st);
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 19 && acc.seq_refs == 0 && acc.prefix_refs == 19,
                "t25 snapshot retains 19 blocks after source seq 0 reset");

    // Mount full snapshot onto seq 1
    expect_true(pool.mount_prefix_cow(snap, 1, -1, st), "t25 full mount_prefix_cow -> seq 1");
    expect_true(pool.seq_len_seq(1, 0) == len && pool.seq_len_seq(1, 1) == 0,
                "t25 mounted seq 1 matches per-layer lengths (310, 0)");
    verify_page_table_invariants_seq(pool, 1, 0, "t25_mounted_full");
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 19 && acc.seq_refs == 19 && acc.prefix_refs == 19,
                "t25 full mount shares physical blocks with zero extra allocations");

    pool.materialize_range_seq_f16(1, 0, 0, len, d_mk1, d_mv1, st);
    pool.score_layer_seq_f32(1, 0, d_q, d_sc, st);
    pool.submit_lookahead_seq_f32(1, 0, d_q, st);
    check_gpu(gpu::stream_synchronize(st), "t25 mount mat+score sync");
    std::vector<uint16_t> mnt_k(h_k.size()), mnt_v(h_v.size());
    check_gpu(gpu::memcpy_sync(mnt_k.data(), d_mk1, mnt_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t25 mnt_k");
    check_gpu(gpu::memcpy_sync(mnt_v.data(), d_mv1, mnt_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t25 mnt_v");
    expect_true(mnt_k == orig_k && mnt_v == orig_v, "t25 full-mounted materialized K/V 100% bit-identical");

    std::vector<float> sc_h(static_cast<size_t>(Hk) * cfg.max_blocks());
    check_gpu(gpu::memcpy_sync(sc_h.data(), d_sc, sc_h.size() * sizeof(float), gpu::kDeviceToHost), "t25 sc_h");
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables_seq(1, 0, g2c, c2g, st);
    const int32_t M = cfg.max_blocks();
    const int32_t elig_end = ((len + B - 1) / B) - cfg.local_blocks;
    for (int32_t h = 0; h < Hk; ++h) {
        int32_t best_b = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int32_t b = cfg.sink_blocks; b < elig_end; ++b) {
            const float s = sc_h[static_cast<size_t>(h) * M + b];
            if (s > best_s) { best_s = s; best_b = b; }
        }
        expect_true(best_b == needle_blk, "t25 mounted GPU index ranks planted needle #1");
        const int32_t s6 = c2g[static_cast<size_t>(h) * M + needle_blk];
        const int32_t s7 = c2g[static_cast<size_t>(h) * M + needle_blk + 1];
        expect_true(s6 >= cfg.sink_blocks && s6 < cfg.local_slot_start(), "t25 lookahead admits needle block 6");
        expect_true(s7 >= cfg.sink_blocks && s7 < cfg.local_slot_start(), "t25 lookahead co-fetches block 7");
    }

    // Mount partial checkpoint (263 = 16 full blocks + 7 partial rows inside full block 16 of snap!) onto seq 0
    const int32_t part_len = 263;
    expect_true(pool.mount_prefix_cow(snap, 0, part_len, st), "t25 partial mount_prefix_cow(263) -> seq 0");
    expect_true(pool.seq_len_seq(0, 0) == part_len && pool.seq_len_seq(0, 1) == 0, "t25 partial mount seq_len == 263");
    verify_page_table_invariants_seq(pool, 0, 0, "t25_mounted_partial");

    std::vector<int32_t> bt0;
    pool.read_block_table_seq(0, 0, bt0, st);
    expect_true(bt0[15] >= 0 && bt0[16] == -1, "t25 partial mount unborrowed block 16 cleanly");

    pool.materialize_range_seq_f16(0, 0, 0, part_len, d_mk1, d_mv1, st);
    check_gpu(gpu::stream_synchronize(st), "t25 part mat sync");
    std::vector<uint16_t> pk(static_cast<size_t>(part_len) * kv_stride), pv(static_cast<size_t>(part_len) * kv_stride);
    check_gpu(gpu::memcpy_sync(pk.data(), d_mk1, pk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t25 pk");
    check_gpu(gpu::memcpy_sync(pv.data(), d_mv1, pv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t25 pv");
    expect_true(std::memcmp(pk.data(), orig_k.data(), pk.size() * sizeof(uint16_t)) == 0 &&
                std::memcmp(pv.data(), orig_v.data(), pv.size() * sizeof(uint16_t)) == 0,
                "t25 partial-mounted [0..263) K/V 100% bit-identical to original");

    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 19 && acc.seq_refs == 35 && acc.prefix_refs == 19,
                "t25 partial mount refcount accounting exact (19 + 16 seq_refs, 19 prefix_refs)");

    // Release snapshot + reset sequences -> 100% reclaimed
    pool.release_prefix_cow(snap, st);
    expect_true(!pool.has_prefix_cow(snap), "t25 release_prefix_cow removes snapshot");
    pool.reset_all(st);
    acc = pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == 64 && acc.live_prefixes == 0,
                "t25 full cleanup reclaims 100% of physical blocks");

    gpu::stream_destroy(st);
    gpu::free_device(d_mv1);
    gpu::free_device(d_mk1);
    gpu::free_device(d_mv0);
    gpu::free_device(d_mk0);
    gpu::free_device(d_sc);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 26: Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend/attend_batch ----
void test_q8_hot_short_context_parity() {
    std::printf("Test 26: Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend/attend_batch...\n");
    for (int32_t D : {128, 256}) {
        BasinKvConfig f16_cfg;
        f16_cfg.n_seqs = 1;
        f16_cfg.n_layers = 1;
        f16_cfg.n_head_q = 16;
        f16_cfg.n_head_kv = 2;
        f16_cfg.head_dim = D;
        f16_cfg.rope_dim = 64;
        f16_cfg.block_size = 16;
        f16_cfg.sink_blocks = 2;
        f16_cfg.sparse_blocks = 10;
        f16_cfg.local_blocks = 4; // 256 resident tokens
        f16_cfg.max_seq_len = 512;
        f16_cfg.index_mode = BasinIndexMode::kSphereInt4;
        f16_cfg.host_quant = BasinHostQuant::kWhtInt4;
        f16_cfg.hot_quant = BasinHotQuant::kF16;

        BasinKvConfig q8_cfg = f16_cfg;
        q8_cfg.hot_quant = BasinHotQuant::kQ8_0;

        BasinKvPool pool;
        pool.init(q8_cfg);

        expect_true(pool.hot_quant() == BasinHotQuant::kQ8_0, "t26 hot_quant() == kQ8_0");
        expect_true(pool.hot_k(0) == nullptr && pool.hot_v(0) == nullptr, "t26 FP16 hot_k/hot_v null in Q8_0 mode");
        expect_true(pool.hot_k_q8(0) != nullptr && pool.hot_v_q8(0) != nullptr &&
                        pool.hot_k_scale(0) != nullptr && pool.hot_v_scale(0) != nullptr,
                    "t26 Q8_0 hot codes/scales non-null");
        const BasinKvFootprint fp_f16 = basinkv_estimate_footprint(f16_cfg);
        const BasinKvFootprint fp_q8  = pool.footprint();
        expect_true(fp_q8.gpu_hot_kv_bytes * 32ULL == fp_f16.gpu_hot_kv_bytes * 17ULL,
                    "t26 Q8_0 hot slab VRAM is exact 17/32 (-46.875%) of FP16");

        const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv;
        const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
        const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
        const size_t sc_stride = kv_stride / 32u;
        const int32_t n_prefill = 160;
        const int32_t n_decode = 32;
        const int32_t total = n_prefill + n_decode; // 192 <= 256 resident

        std::mt19937 rng(2600 + D);
        std::normal_distribution<float> nd(0.0f, 0.9f);
        std::vector<float> h_k(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(total) * hq_stride);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        float *d_ob = nullptr, *d_or = nullptr, *d_odb = nullptr, *d_odr = nullptr;
        int8_t *d_rk = nullptr, *d_rv = nullptr;
        uint16_t *d_rks = nullptr, *d_rvs = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t26 dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t26 dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t26 dq");
        check_gpu(gpu::malloc_device(&d_ob, static_cast<size_t>(n_prefill) * hq_stride * sizeof(float)), "t26 ob");
        check_gpu(gpu::malloc_device(&d_or, static_cast<size_t>(n_prefill) * hq_stride * sizeof(float)), "t26 or");
        check_gpu(gpu::malloc_device(&d_odb, hq_stride * sizeof(float)), "t26 odb");
        check_gpu(gpu::malloc_device(&d_odr, hq_stride * sizeof(float)), "t26 odr");
        check_gpu(gpu::malloc_device(&d_rk, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t26 rk");
        check_gpu(gpu::malloc_device(&d_rv, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t26 rv");
        check_gpu(gpu::malloc_device(&d_rks, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t26 rks");
        check_gpu(gpu::malloc_device(&d_rvs, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t26 rvs");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t26 h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t26 h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t26 h2d q");

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const Kvq8 bkv_k{pool.hot_k_q8(0), pool.hot_k_scale(0), kv_stride};
        const Kvq8 bkv_v{pool.hot_v_q8(0), pool.hot_v_scale(0), kv_stride};
        const Kvq8 ref_k{d_rk, d_rks, kv_stride};
        const Kvq8 ref_v{d_rv, d_rvs, kv_stride};

        // 1) Prefill chunk [0..160) + attend_batch(Kvq8)
        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, n_prefill);
        store_q8(d_k, d_rk, d_rks, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        store_q8(d_v, d_rv, d_rvs, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        attend_batch(nullptr, d_q, nullptr, nullptr, 0, n_prefill, nullptr, 0, nullptr, d_ob, D, Hq, Hk, scale,
                     nullptr, 0, 0, false, bkv_k, bkv_v);
        attend_batch(nullptr, d_q, nullptr, nullptr, 0, n_prefill, nullptr, 0, nullptr, d_or, D, Hq, Hk, scale,
                     nullptr, 0, 0, false, ref_k, ref_v);

        // 2) Single-token decode [160..192) + attend(Kvq8)
        for (int32_t pos = n_prefill; pos < total; ++pos) {
            const size_t off = static_cast<size_t>(pos) * kv_stride;
            pool.append_decode_token_f32(0, d_k + off, d_v + off, pos);
            store_q8(d_k + off, d_rk, d_rks, static_cast<int>(kv_stride), pos, 1, nullptr);
            store_q8(d_v + off, d_rv, d_rvs, static_cast<int>(kv_stride), pos, 1, nullptr);
        }
        const float* dq_last = d_q + static_cast<size_t>(total - 1) * hq_stride;
        attend(dq_last, nullptr, nullptr, total - 1, 1, nullptr, 1, d_odb, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, bkv_k, bkv_v);
        attend(dq_last, nullptr, nullptr, total - 1, 1, nullptr, 1, d_odr, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, ref_k, ref_v);
        check_gpu(gpu::device_synchronize(), "t26 sync");

        // Verify codes & scales match store_q8 within <= 1 LSB (rint vs round tie) and attention outputs match tightly
        std::vector<int8_t> bk(static_cast<size_t>(total) * kv_stride), rk(static_cast<size_t>(total) * kv_stride);
        std::vector<int8_t> bv(static_cast<size_t>(total) * kv_stride), rv(static_cast<size_t>(total) * kv_stride);
        std::vector<uint16_t> bks(static_cast<size_t>(total) * sc_stride), rks(static_cast<size_t>(total) * sc_stride);
        std::vector<uint16_t> bvs(static_cast<size_t>(total) * sc_stride), rvs(static_cast<size_t>(total) * sc_stride);
        check_gpu(gpu::memcpy_sync(bk.data(), pool.hot_k_q8(0), bk.size(), gpu::kDeviceToHost), "t26 d2h bk");
        check_gpu(gpu::memcpy_sync(rk.data(), d_rk, rk.size(), gpu::kDeviceToHost), "t26 d2h rk");
        check_gpu(gpu::memcpy_sync(bv.data(), pool.hot_v_q8(0), bv.size(), gpu::kDeviceToHost), "t26 d2h bv");
        check_gpu(gpu::memcpy_sync(rv.data(), d_rv, rv.size(), gpu::kDeviceToHost), "t26 d2h rv");
        check_gpu(gpu::memcpy_sync(bks.data(), pool.hot_k_scale(0), bks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t26 d2h bks");
        check_gpu(gpu::memcpy_sync(rks.data(), d_rks, rks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t26 d2h rks");
        check_gpu(gpu::memcpy_sync(bvs.data(), pool.hot_v_scale(0), bvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t26 d2h bvs");
        check_gpu(gpu::memcpy_sync(rvs.data(), d_rvs, rvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t26 d2h rvs");
        expect_true(bks == rks && bvs == rvs, "t26 Q8_0 hot scales bit-identical to dense store_q8");
        int max_cd = 0;
        for (size_t i = 0; i < bk.size(); ++i) {
            max_cd = std::max(max_cd, std::abs(static_cast<int>(bk[i]) - static_cast<int>(rk[i])));
            max_cd = std::max(max_cd, std::abs(static_cast<int>(bv[i]) - static_cast<int>(rv[i])));
        }
        expect_true(max_cd <= 1, "t26 Q8_0 hot codes match dense store_q8 within <= 1 LSB");

        std::vector<float> ob(static_cast<size_t>(n_prefill) * hq_stride), or_(static_cast<size_t>(n_prefill) * hq_stride);
        std::vector<float> odb(hq_stride), odr(hq_stride);
        check_gpu(gpu::memcpy_sync(ob.data(), d_ob, ob.size() * sizeof(float), gpu::kDeviceToHost), "t26 d2h ob");
        check_gpu(gpu::memcpy_sync(or_.data(), d_or, or_.size() * sizeof(float), gpu::kDeviceToHost), "t26 d2h or");
        check_gpu(gpu::memcpy_sync(odb.data(), d_odb, odb.size() * sizeof(float), gpu::kDeviceToHost), "t26 d2h odb");
        check_gpu(gpu::memcpy_sync(odr.data(), d_odr, odr.size() * sizeof(float), gpu::kDeviceToHost), "t26 d2h odr");
        float max_batch_diff = 0.0f, max_dec_diff = 0.0f;
        for (size_t i = 0; i < ob.size(); ++i) max_batch_diff = std::max(max_batch_diff, std::fabs(ob[i] - or_[i]));
        for (size_t i = 0; i < odb.size(); ++i) max_dec_diff = std::max(max_dec_diff, std::fabs(odb[i] - odr[i]));
        expect_true(max_batch_diff < 5e-3f, "t26 attend_batch(Kvq8) matches dense store_q8");
        expect_true(max_dec_diff < 5e-3f, "t26 decode attend(Kvq8) matches dense store_q8");

        gpu::free_device(d_rvs);
        gpu::free_device(d_rks);
        gpu::free_device(d_rv);
        gpu::free_device(d_rk);
        gpu::free_device(d_odr);
        gpu::free_device(d_odb);
        gpu::free_device(d_or);
        gpu::free_device(d_ob);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- Test 27: Q8_0 hot slab long-context, paged CoW, Metal graph replay & FP16<->Q8_0 packed cross-load ----
void test_q8_hot_long_graph_paged_cow_and_crossload(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool force_staged) {
    std::printf("Test 27: Q8_0 hot slab long-context + paged CoW + Metal graph + FP16<->Q8_0 cross-load (idx=%s, host=%s, staged=%d)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), force_staged ? 1 : 0);
    BasinKvConfig q8_cfg;
    q8_cfg.n_seqs = 3;
    q8_cfg.n_layers = 2;
    q8_cfg.n_head_q = 8;
    q8_cfg.n_head_kv = 2;
    q8_cfg.head_dim = 256;
    q8_cfg.rope_dim = 64;
    q8_cfg.block_size = 16;
    q8_cfg.sink_blocks = 2;
    q8_cfg.sparse_blocks = 10;
    q8_cfg.local_blocks = 4; // 256 resident tokens
    q8_cfg.max_seq_len = 1024;
    q8_cfg.transfer_cap = 4;
    q8_cfg.index_mode = idx_mode;
    q8_cfg.host_quant = hq_mode;
    q8_cfg.hot_quant = BasinHotQuant::kQ8_0;
    q8_cfg.pool_blocks = 128;
    q8_cfg.disable_uva = force_staged;

    BasinKvConfig f16_cfg = q8_cfg;
    f16_cfg.hot_quant = BasinHotQuant::kF16;

    BasinKvPool q8_pool, q8_eager, f16_pool;
    q8_pool.init(q8_cfg);
    q8_eager.init(q8_cfg);
    f16_pool.init(f16_cfg);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t27 stream");

    const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv, D = q8_cfg.head_dim, B = q8_cfg.block_size;
    const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
    const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
    const int32_t prefill_len = 400; // 25 full blocks (exact boundary -> tests seal + open tail below)
    const int32_t prefill_open = 407; // 25 full blocks + 7 open tail rows
    const int32_t dec_steps = 32;
    const int32_t total_len = prefill_open + dec_steps;
    const int32_t needle_blk = 6;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(2707 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7 + (force_staged ? 3 : 0));
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> h_k[2][2], h_v[2][2], h_q[2];
    for (int32_t l = 0; l < 2; ++l) {
        h_q[l].resize(static_cast<size_t>(dec_steps + 1) * hq_stride);
        for (float& x : h_q[l]) x = nd(rng);
        for (int32_t s = 0; s < 2; ++s) {
            h_k[s][l].resize(static_cast<size_t>(total_len) * kv_stride);
            h_v[s][l].resize(static_cast<size_t>(total_len) * kv_stride);
            for (float& x : h_k[s][l]) x = nd(rng);
            for (float& x : h_v[s][l]) x = nd(rng);
            // Share prefix [0..prefill_open) between s=0 and s=1; plant needle at block 6
            if (s == 1) {
                std::copy(h_k[0][l].begin(), h_k[0][l].begin() + static_cast<ptrdiff_t>(prefill_open * kv_stride), h_k[1][l].begin());
                std::copy(h_v[0][l].begin(), h_v[0][l].begin() + static_cast<ptrdiff_t>(prefill_open * kv_stride), h_v[1][l].begin());
            } else {
                for (int32_t t = 0; t < B; ++t) {
                    for (int32_t h = 0; h < Hk; ++h) {
                        for (int32_t d = 0; d < D; ++d) {
                            const size_t idx = (static_cast<size_t>(needle_blk * B + t) * Hk + h) * D + d;
                            h_k[0][l][idx] = 4.0f * h_q[l][static_cast<size_t>(h * (Hq / Hk)) * D + d];
                            h_v[0][l][idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                        }
                    }
                }
            }
        }
    }

    float *d_k[2][2]{}, *d_v[2][2]{}, *d_q[2]{};
    float *d_ck[2][2]{}, *d_cv[2][2]{}, *d_cq[2]{};
    float *d_og[2][2]{}, *d_oe[2][2]{}, *d_of16 = nullptr, *d_sc = nullptr;
    uint16_t *d_mk0 = nullptr, *d_mv0 = nullptr, *d_mk1 = nullptr, *d_mv1 = nullptr;
    long long* d_pos[2]{};
    for (int32_t l = 0; l < 2; ++l) {
        check_gpu(gpu::malloc_device(&d_q[l], h_q[l].size() * sizeof(float)), "t27 dq");
        check_gpu(gpu::memcpy_sync(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), gpu::kHostToDevice), "t27 h2d q");
        check_gpu(gpu::malloc_device(&d_cq[l], hq_stride * sizeof(float)), "t27 dcq");
    }
    for (int32_t s = 0; s < 2; ++s) {
        check_gpu(gpu::malloc_device(&d_pos[s], 2 * sizeof(long long)), "t27 dpos");
        for (int32_t l = 0; l < 2; ++l) {
            check_gpu(gpu::malloc_device(&d_k[s][l], h_k[s][l].size() * sizeof(float)), "t27 dk");
            check_gpu(gpu::malloc_device(&d_v[s][l], h_v[s][l].size() * sizeof(float)), "t27 dv");
            check_gpu(gpu::memcpy_sync(d_k[s][l], h_k[s][l].data(), h_k[s][l].size() * sizeof(float), gpu::kHostToDevice), "t27 h2d k");
            check_gpu(gpu::memcpy_sync(d_v[s][l], h_v[s][l].data(), h_v[s][l].size() * sizeof(float), gpu::kHostToDevice), "t27 h2d v");
            check_gpu(gpu::malloc_device(&d_ck[s][l], kv_stride * sizeof(float)), "t27 dck");
            check_gpu(gpu::malloc_device(&d_cv[s][l], kv_stride * sizeof(float)), "t27 dcv");
            check_gpu(gpu::malloc_device(&d_og[s][l], hq_stride * sizeof(float)), "t27 dog");
            check_gpu(gpu::malloc_device(&d_oe[s][l], hq_stride * sizeof(float)), "t27 doe");
        }
    }
    check_gpu(gpu::malloc_device(&d_of16, hq_stride * sizeof(float)), "t27 dof16");
    check_gpu(gpu::malloc_device(&d_sc, static_cast<size_t>(Hk) * q8_cfg.max_blocks() * sizeof(float)), "t27 dsc");
    check_gpu(gpu::malloc_device(&d_mk0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t27 mk0");
    check_gpu(gpu::malloc_device(&d_mv0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t27 mv0");
    check_gpu(gpu::malloc_device(&d_mk1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t27 mk1");
    check_gpu(gpu::malloc_device(&d_mv1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t27 mv1");

    // 1) Two-chunk prefill (200 + 207 = 407, crosses partial-block sealing + W*B boundary) on q8_pool, q8_eager, f16_pool
    for (int32_t l = 0; l < 2; ++l) {
        q8_pool.append_prefill_chunk_seq_f32(0, l, d_k[0][l], d_v[0][l], 0, 199, st);
        q8_pool.append_prefill_chunk_seq_f32(0, l, d_k[0][l] + 199 * kv_stride, d_v[0][l] + 199 * kv_stride, 199, prefill_open - 199, st);
        q8_eager.append_prefill_chunk_seq_f32(0, l, d_k[0][l], d_v[0][l], 0, 199, st);
        q8_eager.append_prefill_chunk_seq_f32(0, l, d_k[0][l] + 199 * kv_stride, d_v[0][l] + 199 * kv_stride, 199, prefill_open - 199, st);
        f16_pool.append_prefill_chunk_seq_f32(0, l, d_k[0][l], d_v[0][l], 0, 199, st);
        f16_pool.append_prefill_chunk_seq_f32(0, l, d_k[0][l] + 199 * kv_stride, d_v[0][l] + 199 * kv_stride, 199, prefill_open - 199, st);
    }
    verify_page_table_invariants_seq(q8_pool, 0, 0, "t27_q8_prefill_l0");
    verify_page_table_invariants_seq(q8_pool, 0, 1, "t27_q8_prefill_l1");

    // Score + lookahead must find planted needle block 6 & co-fetch block 7 on Q8_0 hot slab
    q8_pool.score_layer_seq_f32(0, 0, d_q[0], d_sc, st);
    q8_pool.submit_lookahead_seq_f32(0, 0, d_q[0], st);
    q8_eager.submit_lookahead_seq_f32(0, 0, d_q[0], st);
    f16_pool.submit_lookahead_seq_f32(0, 0, d_q[0], st);
    q8_pool.submit_lookahead_seq_f32(0, 1, d_q[1], st);
    q8_eager.submit_lookahead_seq_f32(0, 1, d_q[1], st);
    f16_pool.submit_lookahead_seq_f32(0, 1, d_q[1], st);
    check_gpu(gpu::stream_synchronize(st), "t27 prefill+lookahead sync");

    std::vector<float> sc_h(static_cast<size_t>(Hk) * q8_cfg.max_blocks());
    check_gpu(gpu::memcpy_sync(sc_h.data(), d_sc, sc_h.size() * sizeof(float), gpu::kDeviceToHost), "t27 d2h sc");
    std::vector<int32_t> g2c, c2g;
    q8_pool.read_page_tables_seq(0, 0, g2c, c2g, st);
    const int32_t M = q8_cfg.max_blocks();
    const int32_t elig_end = ((prefill_open + B - 1) / B) - q8_cfg.local_blocks;
    for (int32_t h = 0; h < Hk; ++h) {
        int32_t best_b = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int32_t b = q8_cfg.sink_blocks; b < elig_end; ++b) {
            const float s = sc_h[static_cast<size_t>(h) * M + b];
            if (s > best_s) { best_s = s; best_b = b; }
        }
        expect_true(best_b == needle_blk, "t27 Q8_0 hot slab ranks planted needle block #1");
        const int32_t s6 = c2g[static_cast<size_t>(h) * M + needle_blk];
        const int32_t s7 = c2g[static_cast<size_t>(h) * M + needle_blk + 1];
        expect_true(s6 >= q8_cfg.sink_blocks && s6 < q8_cfg.local_slot_start(), "t27 Q8_0 lookahead admits needle block 6");
        expect_true(s7 >= q8_cfg.sink_blocks && s7 < q8_cfg.local_slot_start(), "t27 Q8_0 lookahead co-fetches block 7");
    }

    // Compare long-context sparse attention Q8_0 hot slab vs FP16 hot slab -> cosine similarity > 0.999
    {
        const Kvq8 kq{q8_pool.hot_k_q8_seq(0, 0), q8_pool.hot_k_scale_seq(0, 0), kv_stride};
        const Kvq8 vq{q8_pool.hot_v_q8_seq(0, 0), q8_pool.hot_v_scale_seq(0, 0), kv_stride};
        const int64_t epos = q8_pool.effective_pos(prefill_open - 1);
        attend(d_q[0], nullptr, nullptr, epos, 1, nullptr, 1, d_oe[0][0], D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
        attend(d_q[0], f16_pool.hot_k_seq(0, 0), f16_pool.hot_v_seq(0, 0), epos, 1, nullptr, 1, d_of16, D, Hq, Hk, scale, st);
        check_gpu(gpu::stream_synchronize(st), "t27 q8 vs f16 attn sync");
        std::vector<float> oq(hq_stride), of(hq_stride);
        check_gpu(gpu::memcpy_sync(oq.data(), d_oe[0][0], oq.size() * sizeof(float), gpu::kDeviceToHost), "t27 d2h oq");
        check_gpu(gpu::memcpy_sync(of.data(), d_of16, of.size() * sizeof(float), gpu::kDeviceToHost), "t27 d2h of");
        double dot = 0.0, nq = 0.0, nf = 0.0;
        for (size_t i = 0; i < oq.size(); ++i) {
            dot += static_cast<double>(oq[i]) * static_cast<double>(of[i]);
            nq  += static_cast<double>(oq[i]) * static_cast<double>(oq[i]);
            nf  += static_cast<double>(of[i]) * static_cast<double>(of[i]);
        }
        const double cos_sim = dot / (std::sqrt(nq) * std::sqrt(nf));
        expect_true(cos_sim > 0.999, "t27 long-context sparse Q8_0 hot attention cosine similarity vs FP16 > 0.999");
    }

    // 2) CoW copy_seq(0 -> 1) + direct prefix snapshot capture & partial mount onto seq 2 + truncate_seq(2)
    q8_pool.copy_seq(0, 1, st);
    q8_eager.copy_seq(0, 1, st);
    const uint64_t snap = q8_pool.capture_prefix_cow(0, prefill_open, st);
    expect_true(snap != 0 && q8_pool.has_prefix_cow(snap), "t27 Q8_0 capture_prefix_cow succeeded");
    expect_true(q8_pool.mount_prefix_cow(snap, 2, 263, st), "t27 Q8_0 partial mount_prefix_cow(263) -> seq 2");
    expect_true(q8_pool.seq_len_seq(2, 0) == 263, "t27 partial mounted seq 2 len == 263");
    verify_page_table_invariants_seq(q8_pool, 2, 0, "t27_seq2_mounted");

    q8_pool.materialize_range_seq_f16(0, 0, 0, 263, d_mk0, d_mv0, st);
    q8_pool.materialize_range_seq_f16(2, 0, 0, 263, d_mk1, d_mv1, st);
    check_gpu(gpu::stream_synchronize(st), "t27 mount mat sync");
    std::vector<uint16_t> mk0(static_cast<size_t>(263) * kv_stride), mk1(static_cast<size_t>(263) * kv_stride);
    std::vector<uint16_t> mv0(static_cast<size_t>(263) * kv_stride), mv1(static_cast<size_t>(263) * kv_stride);
    check_gpu(gpu::memcpy_sync(mk0.data(), d_mk0, mk0.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t27 mk0");
    check_gpu(gpu::memcpy_sync(mk1.data(), d_mk1, mk1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t27 mk1");
    check_gpu(gpu::memcpy_sync(mv0.data(), d_mv0, mv0.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t27 mv0");
    check_gpu(gpu::memcpy_sync(mv1.data(), d_mv1, mv1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t27 mv1");
    // Flushed full blocks [0..256) come from shared CoW cold pool -> 100% bit-identical; tail [256..263) reconstructed via Q8_0 hot slab -> close
    expect_true(std::memcmp(mk0.data(), mk1.data(), static_cast<size_t>(256) * kv_stride * sizeof(uint16_t)) == 0 &&
                    std::memcmp(mv0.data(), mv1.data(), static_cast<size_t>(256) * kv_stride * sizeof(uint16_t)) == 0,
                "t27 Q8_0 partial mount [0..256) flushed blocks bit-identical");
    float tail_err = 0.0f;
    for (size_t i = static_cast<size_t>(256) * kv_stride; i < mk0.size(); ++i) {
        tail_err = std::max(tail_err, std::fabs(f16_bits_to_f32(mk0[i]) - f16_bits_to_f32(mk1[i])));
        tail_err = std::max(tail_err, std::fabs(f16_bits_to_f32(mv0[i]) - f16_bits_to_f32(mv1[i])));
    }
    expect_true(tail_err < 0.06f, "t27 Q8_0 partial mount open tail [256..263) matches closely");

    q8_pool.truncate_seq(2, 100, st);
    expect_true(q8_pool.seq_len_seq(2, 0) == 100, "t27 Q8_0 truncate_seq(2, 100)");
    verify_page_table_invariants_seq(q8_pool, 2, 0, "t27_seq2_trunc100");
    q8_pool.reset_seq(2, st);

    // 3) 32-step decode across 2 block boundaries on diverging seq 0 & seq 1:
    //    - UVA mode: captured Metal Graph replay vs eager Q8_0
    //    - Staged mode (`force_staged`): eager staged-gather decode vs eager UVA Q8_0 (verifies bkv_staged_gather_*_q8!)
    const int32_t active_seqs[2] = {0, 1};
    float max_step_diff = 0.0f;
    std::vector<float> og(hq_stride), oe(hq_stride);
    if (!force_staged) {
        gpu::Graph graph = nullptr;
        gpu::GraphExec exec = nullptr;
        q8_pool.join_all_pending(st);
        check_gpu(gpu::begin_capture(st), "t27 begin capture");
        for (int32_t l = 0; l < 2; ++l) {
            for (int32_t s = 0; s < 2; ++s) {
                q8_pool.append_decode_token_graph_seq_f32(s, l, d_ck[s][l], d_cv[s][l], d_pos[s], st);
                const Kvq8 kq{q8_pool.hot_k_q8_seq(s, l), q8_pool.hot_k_scale_seq(s, l), kv_stride};
                const Kvq8 vq{q8_pool.hot_v_q8_seq(s, l), q8_pool.hot_v_scale_seq(s, l), kv_stride};
                attend(d_cq[l], nullptr, nullptr, 0, 1, nullptr, 1, d_og[s][l], D, Hq, Hk, scale, st, 0, 0, false,
                       q8_pool.d_eff_pos_seq(s, l), q8_cfg.resident_tokens(), 0, kq, vq);
                q8_pool.submit_lookahead_graph_seq_f32(s, l, d_cq[l], st);
            }
        }
        q8_pool.join_bg_in_capture(st);
        check_gpu(gpu::end_capture(st, &graph), "t27 end capture");
        check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t27 instantiate");
        gpu::graph_destroy(graph);

        for (int32_t step = 0; step < dec_steps; ++step) {
            const int64_t pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            q8_pool.ensure_decode_headroom(active_seqs, 2, 1, st, /*allow_sync=*/true);
            const long long pair[2] = {pos, pos};
            for (int32_t s = 0; s < 2; ++s) {
                check_gpu(gpu::memcpy_async(d_pos[s], pair, sizeof(pair), gpu::kHostToDevice, st), "t27 pos");
                for (int32_t l = 0; l < 2; ++l) {
                    check_gpu(gpu::memcpy_async(d_ck[s][l], d_k[s][l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t27 ck");
                    check_gpu(gpu::memcpy_async(d_cv[s][l], d_v[s][l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t27 cv");
                }
            }
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_async(d_cq[l], d_q[l] + q_off, hq_stride * sizeof(float), gpu::kDeviceToDevice, st), "t27 cq");
            }
            check_gpu(gpu::graph_launch(exec, st), "t27 graph launch");
            for (int32_t s = 0; s < 2; ++s) q8_pool.mark_seq_dirty(s);

            for (int32_t l = 0; l < 2; ++l) {
                for (int32_t s = 0; s < 2; ++s) {
                    q8_eager.append_decode_token_seq_f32(s, l, d_k[s][l] + kv_off, d_v[s][l] + kv_off, static_cast<int32_t>(pos), st);
                    const Kvq8 kq{q8_eager.hot_k_q8_seq(s, l), q8_eager.hot_k_scale_seq(s, l), kv_stride};
                    const Kvq8 vq{q8_eager.hot_v_q8_seq(s, l), q8_eager.hot_v_scale_seq(s, l), kv_stride};
                    attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, nullptr, 1, d_oe[s][l],
                           D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                    q8_eager.submit_lookahead_seq_f32(s, l, d_q[l] + q_off, st);
                }
            }
            check_gpu(gpu::stream_synchronize(st), "t27 step sync");
            for (int32_t s = 0; s < 2; ++s) {
                for (int32_t l = 0; l < 2; ++l) {
                    check_gpu(gpu::memcpy_sync(og.data(), d_og[s][l], og.size() * sizeof(float), gpu::kDeviceToHost), "t27 d2h og");
                    check_gpu(gpu::memcpy_sync(oe.data(), d_oe[s][l], oe.size() * sizeof(float), gpu::kDeviceToHost), "t27 d2h oe");
                    for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
                }
            }
        }
        gpu::graph_exec_destroy(exec);
        expect_true(max_step_diff < 1e-4f, "t27 Q8_0 Metal graph 32-step multi-seq decode matches eager Q8_0");
    } else {
        expect_true(!q8_pool.is_using_uva(), "t27 force_staged disables UVA");
        for (int32_t step = 0; step < dec_steps; ++step) {
            const int64_t pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            q8_pool.ensure_decode_headroom(active_seqs, 2, 1, st, /*allow_sync=*/true);
            for (int32_t l = 0; l < 2; ++l) {
                for (int32_t s = 0; s < 2; ++s) {
                    q8_pool.append_decode_token_seq_f32(s, l, d_k[s][l] + kv_off, d_v[s][l] + kv_off, static_cast<int32_t>(pos), st);
                    const Kvq8 kq{q8_pool.hot_k_q8_seq(s, l), q8_pool.hot_k_scale_seq(s, l), kv_stride};
                    const Kvq8 vq{q8_pool.hot_v_q8_seq(s, l), q8_pool.hot_v_scale_seq(s, l), kv_stride};
                    attend(d_q[l] + q_off, nullptr, nullptr, q8_pool.effective_pos(pos), 1, nullptr, 1, d_og[s][l],
                           D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                    q8_pool.submit_lookahead_seq_f32(s, l, d_q[l] + q_off, st);

                    q8_eager.append_decode_token_seq_f32(s, l, d_k[s][l] + kv_off, d_v[s][l] + kv_off, static_cast<int32_t>(pos), st);
                    const Kvq8 ekq{q8_eager.hot_k_q8_seq(s, l), q8_eager.hot_k_scale_seq(s, l), kv_stride};
                    const Kvq8 evq{q8_eager.hot_v_q8_seq(s, l), q8_eager.hot_v_scale_seq(s, l), kv_stride};
                    attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, nullptr, 1, d_oe[s][l],
                           D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
                    q8_eager.submit_lookahead_seq_f32(s, l, d_q[l] + q_off, st);
                }
            }
            check_gpu(gpu::stream_synchronize(st), "t27 staged step sync");
            for (int32_t s = 0; s < 2; ++s) {
                for (int32_t l = 0; l < 2; ++l) {
                    check_gpu(gpu::memcpy_sync(og.data(), d_og[s][l], og.size() * sizeof(float), gpu::kDeviceToHost), "t27 d2h og");
                    check_gpu(gpu::memcpy_sync(oe.data(), d_oe[s][l], oe.size() * sizeof(float), gpu::kDeviceToHost), "t27 d2h oe");
                    for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
                }
            }
        }
        expect_true(max_step_diff < 1e-4f, "t27 Q8_0 staged-gather 32-step multi-seq decode matches reference Q8_0");
    }

    q8_pool.sync_host_state(st);
    auto acc = q8_pool.verify_pool_accounting(st);
    expect_true(acc.consistent && !acc.oom_flag, "t27 Q8_0 paged CoW pool accounting consistent after graph decode");

    // 4) Cross-load packed .bin compatibility: FP16-hot -> Q8_0-hot and Q8_0-hot -> FP16-hot
    const size_t row_b = f16_pool.packed_row_bytes();
    expect_true(q8_pool.packed_row_bytes() == row_b, "t27 packed_row_bytes identical between FP16 and Q8_0 hot slabs");
    std::vector<uint8_t> f16_packed(static_cast<size_t>(prefill_open) * row_b);
    std::vector<uint8_t> q8_reexport(static_cast<size_t>(prefill_open) * row_b);
    f16_pool.export_rows_seq_packed(0, 0, 0, prefill_open, f16_packed.data(), st);
    q8_pool.import_rows_seq_packed(2, 0, f16_packed.data(), 0, prefill_open, st);
    q8_pool.export_rows_seq_packed(2, 0, 0, prefill_open, q8_reexport.data(), st);
    // Flushed full blocks [0..400) are bit-identical across FP16 -> Q8_0 -> export!
    expect_true(std::memcmp(f16_packed.data(), q8_reexport.data(), static_cast<size_t>(prefill_len) * row_b) == 0,
                "t27 FP16-hot -> Q8_0-hot packed cross-load preserves flushed blocks [0..400) bit-identically");
    q8_pool.score_layer_seq_f32(2, 0, d_q[0], d_sc, st);
    check_gpu(gpu::stream_synchronize(st), "t27 crossload score sync");
    check_gpu(gpu::memcpy_sync(sc_h.data(), d_sc, sc_h.size() * sizeof(float), gpu::kDeviceToHost), "t27 crossload d2h sc");
    for (int32_t h = 0; h < Hk; ++h) {
        int32_t best_b = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int32_t b = q8_cfg.sink_blocks; b < elig_end; ++b) {
            const float s = sc_h[static_cast<size_t>(h) * M + b];
            if (s > best_s) { best_s = s; best_b = b; }
        }
        expect_true(best_b == needle_blk, "t27 FP16->Q8_0 cross-loaded seq ranks needle #1");
    }

    // Reverse direction: Q8_0-hot -> FP16-hot
    std::vector<uint8_t> q8_src_packed(static_cast<size_t>(prefill_open) * row_b);
    std::vector<uint8_t> f16_reexport(static_cast<size_t>(prefill_open) * row_b);
    q8_pool.export_rows_seq_packed(0, 0, 0, prefill_open, q8_src_packed.data(), st);
    f16_pool.import_rows_seq_packed(1, 0, q8_src_packed.data(), 0, prefill_open, st);
    f16_pool.export_rows_seq_packed(1, 0, 0, prefill_open, f16_reexport.data(), st);
    expect_true(std::memcmp(q8_src_packed.data(), f16_reexport.data(), static_cast<size_t>(prefill_len) * row_b) == 0,
                "t27 Q8_0-hot -> FP16-hot packed cross-load preserves flushed blocks [0..400) bit-identically");

    q8_pool.release_prefix_cow(snap, st);
    q8_pool.reset_all(st);
    acc = q8_pool.verify_pool_accounting(st);
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == 128 && acc.live_prefixes == 0,
                "t27 Q8_0 full cleanup reclaims 100% of physical blocks");

    gpu::stream_destroy(st);
    gpu::free_device(d_mv1);
    gpu::free_device(d_mk1);
    gpu::free_device(d_mv0);
    gpu::free_device(d_mk0);
    gpu::free_device(d_sc);
    gpu::free_device(d_of16);
    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_cq[l]);
        gpu::free_device(d_q[l]);
    }
    for (int32_t s = 0; s < 2; ++s) {
        gpu::free_device(d_pos[s]);
        for (int32_t l = 0; l < 2; ++l) {
            gpu::free_device(d_oe[s][l]);
            gpu::free_device(d_og[s][l]);
            gpu::free_device(d_cv[s][l]);
            gpu::free_device(d_ck[s][l]);
            gpu::free_device(d_v[s][l]);
            gpu::free_device(d_k[s][l]);
        }
    }
}

// ---- Test 28: QSA block reduction & multi-layer / multi-seq submit_select_from_scores ----
// Verifies:
//   (a) basinkv_qsa_reduce_blocks exact NaN-safe max-reduce over `ratio` QSA blocks per Basin block
//       (ratio=4 for Qwen4's 16/4 and ratio=1), unaligned/empty tail -> -inf, broadcast across Hk.
//   (b) Multi-layer submit_select_from_scores with per-layer external_scores_buffer(l) AND a caller-shared
//       buffer across layers (both UVA and non-UVA) gathers each layer's own planted blocks.
//   (c) Multi-seq submit_select_from_scores_seq with n_seqs=2 isolates per-(seq, layer) score planes & hot slabs.
void test_qsa_external_scores_multilayer_and_multiseq() {
    std::printf("Test 28: QSA block reduction & multi-layer/multi-seq submit_select_from_scores...\n");
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t28 stream");

    // (a1) Qwen4 ratio=4 (4 QSA 4-token blocks per 16-token Basin block), NaN-safe max + partial/empty tails.
    {
        const int32_t n_qsa = 10;   // Basin b=0 (0..3), b=1 (4..7), partial b=2 (8..9), empty b=3,4
        const int32_t n_out = 5;
        const int32_t out_stride = 8;
        const int32_t Hk = 2;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> h_qsa = {
            -3.0f, qnan, 2.5f, 1.0f,         // b=0 -> 2.5
            qnan, qnan, qnan, qnan,           // b=1 -> -inf
            -5.0f, -1.25f                     // b=2 (partial tail) -> -1.25; b=3,4 -> -inf
        };
        float *d_qsa = nullptr, *d_out = nullptr;
        check_gpu(gpu::malloc_device(&d_qsa, h_qsa.size() * sizeof(float)), "t28a1 dqsa");
        check_gpu(gpu::malloc_device(&d_out, static_cast<size_t>(Hk) * out_stride * sizeof(float)), "t28a1 dout");
        check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), gpu::kHostToDevice), "t28a1 h2d");
        basinkv_qsa_reduce_blocks(d_qsa, n_qsa, d_out, n_out, out_stride, 4, Hk, st);
        check_gpu(gpu::stream_synchronize(st), "t28a1 sync");
        std::vector<float> h_out(static_cast<size_t>(Hk) * out_stride, 0.0f);
        check_gpu(gpu::memcpy_sync(h_out.data(), d_out, h_out.size() * sizeof(float), gpu::kDeviceToHost), "t28a1 d2h");
        int bad = 0;
        for (int32_t h = 0; h < Hk; ++h) {
            const float* row = h_out.data() + static_cast<size_t>(h) * out_stride;
            if (std::fabs(row[0] - 2.5f) > 1e-6f) ++bad;
            if (!(std::isinf(row[1]) && row[1] < 0.0f)) ++bad;
            if (std::fabs(row[2] - (-1.25f)) > 1e-6f) ++bad;
            if (!(std::isinf(row[3]) && row[3] < 0.0f)) ++bad;
            if (!(std::isinf(row[4]) && row[4] < 0.0f)) ++bad;
        }
        expect_true(bad == 0, "t28a1 qsa_reduce_blocks ratio=4 NaN-safe max, broadcast to Hk, tail -inf");
        gpu::free_device(d_out);
        gpu::free_device(d_qsa);
    }

    // (a2) Ratio=1 (1:1 pass-through + NaN masking + tail -inf).
    {
        const int32_t n_qsa = 4;
        const int32_t n_out = 6;
        const int32_t out_stride = 8;
        const int32_t Hk = 2;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> h_qsa = {1.5f, -2.0f, qnan, 4.0f};
        float *d_qsa = nullptr, *d_out = nullptr;
        check_gpu(gpu::malloc_device(&d_qsa, h_qsa.size() * sizeof(float)), "t28a2 dqsa");
        check_gpu(gpu::malloc_device(&d_out, static_cast<size_t>(Hk) * out_stride * sizeof(float)), "t28a2 dout");
        check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), gpu::kHostToDevice), "t28a2 h2d");
        basinkv_qsa_reduce_blocks(d_qsa, n_qsa, d_out, n_out, out_stride, 1, Hk, st);
        check_gpu(gpu::stream_synchronize(st), "t28a2 sync");
        std::vector<float> h_out(static_cast<size_t>(Hk) * out_stride, 0.0f);
        check_gpu(gpu::memcpy_sync(h_out.data(), d_out, h_out.size() * sizeof(float), gpu::kDeviceToHost), "t28a2 d2h");
        int bad = 0;
        for (int32_t h = 0; h < Hk; ++h) {
            const float* row = h_out.data() + static_cast<size_t>(h) * out_stride;
            if (std::fabs(row[0] - 1.5f) > 1e-6f) ++bad;
            if (std::fabs(row[1] - (-2.0f)) > 1e-6f) ++bad;
            if (!(std::isinf(row[2]) && row[2] < 0.0f)) ++bad;
            if (std::fabs(row[3] - 4.0f) > 1e-6f) ++bad;
            if (!(std::isinf(row[4]) && row[4] < 0.0f)) ++bad;
            if (!(std::isinf(row[5]) && row[5] < 0.0f)) ++bad;
        }
        expect_true(bad == 0, "t28a2 qsa_reduce_blocks ratio=1 copies values, masks NaN, pads tail -inf");
        gpu::free_device(d_out);
        gpu::free_device(d_qsa);
    }

    // (b) Multi-layer submit_select_from_scores: per-layer external_scores_buffer vs shared caller buffer.
    for (bool disable_uva : {false, true}) {
        for (bool use_shared_caller_buf : {false, true}) {
            BasinKvConfig cfg;
            cfg.n_layers = 4;
            cfg.n_head_q = 8;
            cfg.n_head_kv = 2;
            cfg.head_dim = 128;
            cfg.block_size = 16;
            cfg.sink_blocks = 2;
            cfg.sparse_blocks = 8;
            cfg.local_blocks = 4;    // W = 14 (224 hot tokens)
            cfg.max_seq_len = 1024;  // 64 blocks
            cfg.transfer_cap = 4;
            cfg.successor_cofetch = false;
            cfg.disable_uva = disable_uva;
            cfg.external_scores = !use_shared_caller_buf;

            BasinKvPool pool;
            pool.init(cfg);
            if (!use_shared_caller_buf) {
                expect_true(pool.external_scores_buffer(0) != nullptr &&
                                pool.external_scores_buffer(0) != pool.external_scores_buffer(1),
                            "t28b external_scores_buffer returns distinct per-layer device planes");
            } else {
                expect_true(pool.external_scores_buffer(0) == nullptr,
                            "t28b external_scores_buffer is null when external_scores=false");
            }

            const int32_t L = cfg.n_layers;
            const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
            const int32_t kv_stride = Hk * D;
            const int32_t seq_len = 640;   // 40 blocks > 14 resident -> cold eligible [2..35]
            const int32_t n_blocks = seq_len / cfg.block_size;
            const int32_t M = cfg.max_blocks();
            const int32_t ratio = 4;
            const int32_t n_qsa = n_blocks * ratio;

            std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride, 0.25f);
            std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride, 0.0f);
            float *d_k = nullptr, *d_v = nullptr;
            check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t28b dk");
            check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t28b dv");
            check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t28b h2d k");

            for (int32_t l = 0; l < L; ++l) {
                for (int32_t b = 0; b < n_blocks; ++b) {
                    const float val = static_cast<float>(100 * l + b);
                    for (int32_t t = 0; t < cfg.block_size; ++t)
                        for (int32_t h = 0; h < Hk; ++h)
                            h_v[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D] = val;
                }
                check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t28b h2d v");
                pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len, st);
                check_gpu(gpu::stream_synchronize(st), "t28b layer prefill sync");
            }

            constexpr int kRounds = 3;
            std::vector<float> h_qsa_all(static_cast<size_t>(kRounds * L) * n_qsa, -10.0f);
            for (int round = 0; round < kRounds; ++round) {
                for (int32_t l = 0; l < L; ++l) {
                    float* row = h_qsa_all.data() + static_cast<size_t>(round * L + l) * n_qsa;
                    const int32_t base_b = 4 * (1 + l) + (round == 1 ? 16 : 0);
                    for (int32_t k = 0; k < 4; ++k) {
                        row[(base_b + k) * ratio + (k % ratio)] = 50.0f + static_cast<float>(k);
                    }
                }
            }
            float *d_qsa_all = nullptr, *d_shared_scores = nullptr;
            check_gpu(gpu::malloc_device(&d_qsa_all, h_qsa_all.size() * sizeof(float)), "t28b dqsa_all");
            check_gpu(gpu::malloc_device(&d_shared_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "t28b dshared");
            check_gpu(gpu::memcpy_sync(d_qsa_all, h_qsa_all.data(), h_qsa_all.size() * sizeof(float),
                                       gpu::kHostToDevice), "t28b qsa h2d");

            for (int round = 0; round < kRounds; ++round) {
                for (int32_t l = 0; l < L; ++l) {
                    const float* d_qsa = d_qsa_all + static_cast<size_t>(round * L + l) * n_qsa;
                    float* scores_dst = use_shared_caller_buf ? d_shared_scores : pool.external_scores_buffer(l);
                    expect_true(scores_dst != nullptr, "t28b scores buffer non-null");
                    if (!use_shared_caller_buf) pool.wait_layer_ready(l, st);
                    basinkv_qsa_reduce_blocks(d_qsa, n_qsa, scores_dst, n_blocks, M, ratio, Hk, st);
                    pool.submit_select_from_scores(l, scores_dst, st, 4);
                }
            }
            for (int32_t l = 0; l < L; ++l) pool.wait_layer_ready(l, st);
            check_gpu(gpu::stream_synchronize(st), "t28b final sync");

            int bad_slots = 0, bad_vals = 0;
            const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
            std::vector<uint16_t> h_hot_v(hot_elems);
            for (int32_t l = 0; l < L; ++l) {
                verify_page_table_invariants(pool, l, use_shared_caller_buf ? "t28b_shared" : "t28b_per_layer");
                expect_true(pool.seq_len(l) == seq_len, "t28b bkv_set_step preserves seq_len");
                std::vector<int32_t> g2c, c2g;
                pool.read_page_tables(l, g2c, c2g, st);
                check_gpu(gpu::memcpy_sync(h_hot_v.data(), pool.hot_v(l), hot_elems * sizeof(uint16_t),
                                           gpu::kDeviceToHost), "t28b d2h hot_v");
                const int32_t base_b = 4 * (1 + l);
                for (int32_t h = 0; h < Hk; ++h) {
                    for (int32_t b = base_b; b < base_b + 4; ++b) {
                        const int32_t slot = c2g[static_cast<size_t>(h) * M + b];
                        if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) {
                            ++bad_slots;
                            continue;
                        }
                        const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + h) * D;
                        const float got = f16_bits_to_f32(h_hot_v[hot_idx]);
                        const float want = static_cast<float>(100 * l + b);
                        if (std::fabs(got - want) > 1.0f) ++bad_vals;
                    }
                }
            }
            expect_true(bad_slots == 0 && bad_vals == 0,
                        "t28b all 4 layers gathered their own disjoint QSA target blocks cleanly");

            gpu::free_device(d_shared_scores);
            gpu::free_device(d_qsa_all);
            gpu::free_device(d_v);
            gpu::free_device(d_k);
        }
    }

    // (c) Multi-seq submit_select_from_scores_seq isolation (n_seqs=2, L=2).
    {
        BasinKvConfig cfg;
        cfg.n_seqs = 2;
        cfg.n_layers = 2;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 4;    // W = 14
        cfg.max_seq_len = 1024;  // 64 blocks
        cfg.transfer_cap = 4;
        cfg.successor_cofetch = false;
        cfg.external_scores = true;

        BasinKvPool pool;
        pool.init(cfg);
        expect_true(pool.external_scores_buffer_seq(0, 0) != pool.external_scores_buffer_seq(1, 0),
                    "t28c distinct external_scores_buffer_seq across seq 0 and seq 1");

        const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks();
        const int32_t kv_stride = Hk * D;
        const int32_t seq_len = 640;
        const int32_t n_blocks = seq_len / cfg.block_size;
        const int32_t ratio = 4, n_qsa = n_blocks * ratio;

        std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride, 0.25f);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride, 0.0f);
        float *d_k = nullptr, *d_v = nullptr, *d_qsa = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t28c dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t28c dv");
        check_gpu(gpu::malloc_device(&d_qsa, static_cast<size_t>(n_qsa) * sizeof(float)), "t28c dqsa");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t28c h2d k");

        for (int32_t s = 0; s < 2; ++s) {
            for (int32_t l = 0; l < 2; ++l) {
                for (int32_t b = 0; b < n_blocks; ++b) {
                    const float val = static_cast<float>(500 * s + 100 * l + b);
                    for (int32_t t = 0; t < cfg.block_size; ++t)
                        for (int32_t h = 0; h < Hk; ++h)
                            h_v[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D] = val;
                }
                check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t28c h2d v");
                pool.append_prefill_chunk_seq_f32(s, l, d_k, d_v, 0, seq_len, st);
                check_gpu(gpu::stream_synchronize(st), "t28c layer prefill sync");
            }
        }

        for (int32_t s = 0; s < 2; ++s) {
            for (int32_t l = 0; l < 2; ++l) {
                std::vector<float> h_qsa(static_cast<size_t>(n_qsa), -10.0f);
                const int32_t base_b = 4 + 8 * s + 4 * l; // (0,0)->4..7, (0,1)->8..11, (1,0)->12..15, (1,1)->16..19
                for (int32_t k = 0; k < 4; ++k) h_qsa[(base_b + k) * ratio + 1] = 60.0f + static_cast<float>(k);
                check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), gpu::kHostToDevice), "t28c qsa");
                float* dst = pool.external_scores_buffer_seq(s, l);
                basinkv_qsa_reduce_blocks(d_qsa, n_qsa, dst, n_blocks, M, ratio, Hk, st);
                pool.submit_select_from_scores_seq(s, l, dst, st, 4);
                check_gpu(gpu::stream_synchronize(st), "t28c sel sync");
            }
        }

        const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
        std::vector<uint16_t> h_hot_v(hot_elems);
        int bad = 0;
        for (int32_t s = 0; s < 2; ++s) {
            for (int32_t l = 0; l < 2; ++l) {
                verify_page_table_invariants_seq(pool, s, l, "t28c_multiseq");
                std::vector<int32_t> g2c, c2g;
                pool.read_page_tables_seq(s, l, g2c, c2g, st);
                check_gpu(gpu::memcpy_sync(h_hot_v.data(), pool.hot_v_seq(s, l), hot_elems * sizeof(uint16_t),
                                           gpu::kDeviceToHost), "t28c d2h hot_v");
                const int32_t base_b = 4 + 8 * s + 4 * l;
                for (int32_t h = 0; h < Hk; ++h) {
                    for (int32_t b = base_b; b < base_b + 4; ++b) {
                        const int32_t slot = c2g[static_cast<size_t>(h) * M + b];
                        if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) { ++bad; continue; }
                        const float got = f16_bits_to_f32(h_hot_v[(static_cast<size_t>(slot * cfg.block_size) * Hk + h) * D]);
                        const float want = static_cast<float>(500 * s + 100 * l + b);
                        if (std::fabs(got - want) > 1.0f) ++bad;
                    }
                }
            }
        }
        expect_true(bad == 0, "t28c multi-seq submit_select_from_scores_seq isolates and gathers all (seq, layer) targets");
        gpu::free_device(d_qsa);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }

    gpu::stream_destroy(st);
}

// ---- Test 29: Summary-Index Skip (PR #591) for both QuestInt8 and SphereInt4 ----
void test_summary_index_skip_quest_and_sphere(BasinIndexMode idx_mode) {
    std::printf("Test 29: Summary-index skip (mode=%s)...\n", basinkv_index_mode_name(idx_mode));
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t29 stream");

    const bool is_sphere = (idx_mode == BasinIndexMode::kSphereInt4);
    BasinKvConfig cfg;
    cfg.n_layers = 4;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;    // W = 14
    cfg.max_seq_len = 1024;  // 64 blocks
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = false;
    cfg.sphere_beta = 0.10f;
    cfg.index_mode = idx_mode;
    cfg.host_quant = is_sphere ? BasinHostQuant::kWhtInt4 : BasinHostQuant::kInt8;
    cfg.external_scores = true;

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const size_t M = static_cast<size_t>(cfg.max_blocks());
    const size_t per_layer_summary = is_sphere
        ? (static_cast<size_t>(Hk) * M * (static_cast<size_t>(D) / 2u + sizeof(float) + 2u * sizeof(uint16_t)))
        : (static_cast<size_t>(Hk) * M * (2u * static_cast<size_t>(D) + 2u * sizeof(float)) +
           2u * static_cast<size_t>(Hk) * static_cast<size_t>(D) * sizeof(float));
    const size_t shared_idx = is_sphere ? (static_cast<size_t>(D) * sizeof(float)) : 0u;

    cfg.summary_first_layer = 0;
    const BasinKvFootprint fp_all = basinkv_estimate_footprint(cfg);
    cfg.summary_first_layer = 2;
    const BasinKvFootprint fp_skip = basinkv_estimate_footprint(cfg);
    expect_true(fp_all.gpu_index_bytes == 4u * per_layer_summary + shared_idx,
                "t29 default pool charges 4 layer summaries");
    expect_true(fp_skip.gpu_index_bytes == 2u * per_layer_summary + shared_idx,
                "t29 summary_first_layer=2 charges only 2 layer summaries");
    expect_true(fp_all.gpu_hot_kv_bytes == fp_skip.gpu_hot_kv_bytes &&
                    fp_all.gpu_meta_bytes == fp_skip.gpu_meta_bytes,
                "t29 skipping summary leaves hot KV and meta unchanged");
    expect_true(fp_all.gpu_total_bytes - fp_skip.gpu_total_bytes == 2u * per_layer_summary,
                "t29 total GPU savings equal 2 skipped summaries");

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t L = cfg.n_layers;
    const int32_t kv_stride = Hk * D;
    const int32_t seq_len = 640;   // 40 blocks > 14 resident
    const int32_t n_blocks = seq_len / cfg.block_size;
    std::vector<float> h_k(static_cast<size_t>(seq_len + 20) * kv_stride, 0.25f);
    std::vector<float> h_v(static_cast<size_t>(seq_len + 20) * kv_stride, 0.0f);
    float *d_k = nullptr, *d_v = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t29 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t29 dv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t29 h2d k");
    const int32_t total_blks = (seq_len + 20 + cfg.block_size - 1) / cfg.block_size;
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t b = 0; b < total_blks; ++b) {
            const float val = static_cast<float>(100 * l + b);
            for (int32_t t = 0; t < cfg.block_size && b * cfg.block_size + t < seq_len + 20; ++t)
                for (int32_t h = 0; h < Hk; ++h)
                    h_v[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D] = val;
        }
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t29 h2d v");
        // Prefill 640 tokens + decode 20 tokens across block boundary (exercises prefill seal + flush_rotate_seal!)
        pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len, st);
        for (int32_t dt = 0; dt < 20; ++dt) {
            const size_t off = static_cast<size_t>(seq_len + dt) * kv_stride;
            pool.append_decode_token_f32(l, d_k + off, d_v + off, seq_len + dt, st);
        }
        check_gpu(gpu::stream_synchronize(st), "t29 layer prefill+decode sync");
    }

    // Verify layer 0 hot slab still sealed KV accurately despite null summary
    const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
    std::vector<uint16_t> h_hot(hot_elems, 0);
    check_gpu(gpu::memcpy_sync(h_hot.data(), pool.hot_v(0), hot_elems * sizeof(uint16_t), gpu::kDeviceToHost), "t29 hot_v");
    std::vector<int32_t> g2c0, c2g0;
    pool.read_page_tables(0, g2c0, c2g0, st);
    int bad_vals = 0, checked = 0;
    for (int32_t b = 0; b < total_blks; ++b) {
        const int32_t slot = c2g0[static_cast<size_t>(b)];
        if (slot < 0 || slot >= cfg.resident_blocks()) continue;
        const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + 0) * D;
        const float got = f16_bits_to_f32(h_hot[hot_idx]);
        if (std::fabs(got - static_cast<float>(b)) > 2.0f) ++bad_vals;
        ++checked;
    }
    expect_true(checked > 0 && bad_vals == 0, "t29 summary-less layer seals KV into hot slab accurately");

    // Lookahead on summary-less layer 0 must be a no-op
    std::vector<float> h_q(static_cast<size_t>(cfg.n_head_q) * D, 0.05f);
    float *d_q = nullptr, *d_scores = nullptr;
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t29 dq");
    check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "t29 dscores");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t29 h2d q");
    {
        std::vector<int32_t> g2c_before, c2g_before, g2c_after, c2g_after;
        pool.read_page_tables(0, g2c_before, c2g_before, st);
        pool.submit_lookahead_f32(0, d_q, st);
        check_gpu(gpu::stream_synchronize(st), "t29 lookahead sync");
        pool.read_page_tables(0, g2c_after, c2g_after, st);
        expect_true(g2c_before == g2c_after && c2g_before == c2g_after,
                    "t29 lookahead on summary-less layer is a no-op");
    }

    // score_layer_f32 and read_quest_index / read_sphere_index must throw std::logic_error on layer 0
    bool score_threw = false;
    try { pool.score_layer_f32(0, d_q, d_scores, st); } catch (const std::logic_error&) { score_threw = true; }
    expect_true(score_threw, "t29 score_layer_f32 throws std::logic_error on summary-less layer");

    bool read_threw = false;
    if (is_sphere) {
        std::vector<uint8_t> pk; std::vector<float> sc; std::vector<uint16_t> rad;
        try { pool.read_sphere_index(0, pk, sc, rad, st); } catch (const std::logic_error&) { read_threw = true; }
    } else {
        std::vector<int8_t> kmin, kmax; std::vector<float> smin, smax;
        try { pool.read_quest_index(0, kmin, kmax, smin, smax, st); } catch (const std::logic_error&) { read_threw = true; }
    }
    expect_true(read_threw, "t29 read_*_index throws std::logic_error on summary-less layer");

    // Layer 2 owns a summary and exposes finite sealed values
    if (is_sphere) {
        std::vector<uint8_t> pk; std::vector<float> sc; std::vector<uint16_t> rad;
        pool.read_sphere_index(2, pk, sc, rad, st);
        bool finite = !pk.empty() && pk.size() == M * static_cast<size_t>(Hk) * static_cast<size_t>(D / 2);
        for (float v : sc) if (!std::isfinite(v)) finite = false;
        expect_true(finite, "t29 summary-owning sphere layer keeps readable finite index");
    } else {
        std::vector<int8_t> kmin, kmax; std::vector<float> smin, smax;
        pool.read_quest_index(2, kmin, kmax, smin, smax, st);
        bool finite = !kmin.empty() && kmin.size() == kmax.size() && !smin.empty();
        for (float v : smin) if (!std::isfinite(v)) finite = false;
        expect_true(finite, "t29 summary-owning quest layer keeps readable finite index");
    }

    gpu::free_device(d_scores);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
    gpu::stream_destroy(st);
}

// ---- Test 30: Branch-specific Summary-Skip x {Multi-Seq copy_seq, Q8_0 Hot Slab, Paged CoW + Import} ----
void test_summary_skip_branch_features(BasinIndexMode idx_mode) {
    const bool is_sphere = (idx_mode == BasinIndexMode::kSphereInt4);
    const BasinHostQuant hq_mode = is_sphere ? BasinHostQuant::kWhtInt4 : BasinHostQuant::kInt8;
    std::printf("Test 30: Summary-skip x (multi-seq copy_seq, Q8_0 hot slab, paged CoW + import) [mode=%s]...\n",
                basinkv_index_mode_name(idx_mode));
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t30 stream");

    // (a) summary_first_layer + n_seqs=2 + copy_seq(0, 1): catches slot%L bug & copy_seq null-deref
    {
        BasinKvConfig cfg;
        cfg.n_seqs = 2;
        cfg.n_layers = 3;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.rope_dim = 64;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 4;    // W = 14 (224 resident)
        cfg.max_seq_len = 512;   // 32 blocks
        cfg.transfer_cap = 4;
        cfg.successor_cofetch = false;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.external_scores = true;
        cfg.summary_first_layer = 2; // layers 0,1 skipped; layer 2 owns summary for BOTH seq 0 & seq 1

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks();
        const int32_t kv_stride = Hk * D;
        const int32_t seq_len = 368; // 23 blocks > 14 resident
        std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride, 0.3f);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride, 0.0f);
        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_sc = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t30a dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t30a dv");
        check_gpu(gpu::malloc_device(&d_q, static_cast<size_t>(cfg.n_head_q) * D * sizeof(float)), "t30a dq");
        check_gpu(gpu::malloc_device(&d_sc, static_cast<size_t>(Hk) * M * sizeof(float)), "t30a dsc");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t30a h2d k");
        std::vector<float> h_q(static_cast<size_t>(cfg.n_head_q) * D, 0.1f);
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t30a h2d q");

        for (int32_t l = 0; l < 3; ++l) {
            for (int32_t b = 0; b < seq_len / 16; ++b)
                for (int32_t t = 0; t < 16; ++t)
                    for (int32_t h = 0; h < Hk; ++h)
                        h_v[(static_cast<size_t>(b * 16 + t) * Hk + h) * D] = static_cast<float>(100 * l + b);
            check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t30a h2d v");
            pool.append_prefill_chunk_seq_f32(0, l, d_k, d_v, 0, seq_len, st);
            check_gpu(gpu::stream_synchronize(st), "t30a layer prefill sync");
        }

        // Must NOT null-deref on summary-less layers 0 & 1, MUST copy summary on layer 2
        pool.copy_seq(0, 1, st);
        check_gpu(gpu::stream_synchronize(st), "t30a copy_seq sync");

        for (int32_t l = 0; l < 3; ++l) verify_page_table_invariants_seq(pool, 1, l, "t30a_seq1");

        // Seq 1 layers 0 and 1 MUST be summary-less (verifies slot % L in init()!)
        for (int32_t l : {0, 1}) {
            bool threw = false;
            try { pool.score_layer_seq_f32(1, l, d_q, d_sc, st); } catch (const std::logic_error&) { threw = true; }
            expect_true(threw, "t30a seq1 layer < summary_first_layer throws on score_layer_seq_f32 (slot % L check)");
        }
        // Seq 1 layer 2 MUST have bit-identical copied summary from seq 0 layer 2
        if (is_sphere) {
            std::vector<uint8_t> pk0, pk1; std::vector<float> sc0, sc1; std::vector<uint16_t> r0, r1;
            pool.read_sphere_index_seq(0, 2, pk0, sc0, r0, st);
            pool.read_sphere_index_seq(1, 2, pk1, sc1, r1, st);
            expect_true(!pk0.empty() && pk0 == pk1 && sc0 == sc1 && r0 == r1,
                        "t30a copy_seq copies layer 2 sphere summary bit-identically");
        } else {
            std::vector<int8_t> mn0, mx0, mn1, mx1; std::vector<float> smn0, smx0, smn1, smx1;
            pool.read_quest_index_seq(0, 2, mn0, mx0, smn0, smx0, st);
            pool.read_quest_index_seq(1, 2, mn1, mx1, smn1, smx1, st);
            expect_true(!mn0.empty() && mn0 == mn1 && mx0 == mx1 && smn0 == smn1 && smx0 == smx1,
                        "t30a copy_seq copies layer 2 quest summary bit-identically");
        }

        // Run external QSA selection on seq 1 layer 0 to gather cold blocks [6..9]
        std::vector<float> h_scores(static_cast<size_t>(Hk) * M, -10.0f);
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6; b < 10; ++b)
                h_scores[static_cast<size_t>(h) * M + b] = 50.0f + static_cast<float>(b);
        float* ext10 = pool.external_scores_buffer_seq(1, 0);
        check_gpu(gpu::memcpy_sync(ext10, h_scores.data(), h_scores.size() * sizeof(float), gpu::kHostToDevice), "t30a ext");
        pool.submit_select_from_scores_seq(1, 0, ext10, st, 4);
        check_gpu(gpu::stream_synchronize(st), "t30a sel sync");
        std::vector<int32_t> g2c1, c2g1;
        pool.read_page_tables_seq(1, 0, g2c1, c2g1, st);
        int gathered = 0;
        for (int32_t b = 6; b < 10; ++b) {
            const int32_t slot = c2g1[static_cast<size_t>(b)];
            if (slot >= cfg.sink_blocks && slot < cfg.local_slot_start()) ++gathered;
        }
        expect_true(gathered == 4, "t30a seq1 layer 0 gathers planted blocks via submit_select_from_scores_seq");

        gpu::free_device(d_sc);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }

    // (b) summary_first_layer + BasinHotQuant::kQ8_0 x {Quest, Sphere}: prefill + decode flush + QSA select
    {
        BasinKvConfig cfg;
        cfg.n_seqs = 2;
        cfg.n_layers = 2;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.rope_dim = 64;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 4;    // W = 14 (224 resident)
        cfg.max_seq_len = 512;   // 32 blocks
        cfg.transfer_cap = 4;
        cfg.successor_cofetch = false;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.hot_quant = BasinHotQuant::kQ8_0;
        cfg.external_scores = true;
        cfg.summary_first_layer = 1; // layer 0 skipped, layer 1 keeps summary

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks();
        const int32_t kv_stride = Hk * D;
        const int32_t prefill_n = 340; // 21 full + 4 open
        const int32_t dec_n = 20;      // crosses block 21->22 boundary (triggers Q8_0 flush_rotate_seal + seal_hot_slot!)
        const int32_t total_n = prefill_n + dec_n;

        std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride, 0.4f);
        std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride, 0.0f);
        for (int32_t r = 0; r < total_n; ++r) {
            const float val = static_cast<float>(r / 16 + 1);
            for (int32_t h = 0; h < Hk; ++h) h_v[(static_cast<size_t>(r) * Hk + h) * D] = val;
        }
        float *d_k = nullptr, *d_v = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t30b dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t30b dv");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t30b h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t30b h2d v");

        for (int32_t s = 0; s < 2; ++s) {
            for (int32_t l = 0; l < 2; ++l) {
                pool.append_prefill_chunk_seq_f32(s, l, d_k, d_v, 0, prefill_n, st);
                for (int32_t t = 0; t < dec_n; ++t) {
                    const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
                    pool.append_decode_token_seq_f32(s, l, d_k + off, d_v + off, prefill_n + t, st);
                }
            }
        }
        check_gpu(gpu::stream_synchronize(st), "t30b prefill+decode sync");

        // Submit external scores on Q8_0 summary-less layer 0 for both seq 0 and seq 1
        for (int32_t s = 0; s < 2; ++s) {
            std::vector<float> h_sc(static_cast<size_t>(Hk) * M, -10.0f);
            const int32_t target = 5 + 4 * s;
            for (int32_t h = 0; h < Hk; ++h)
                for (int32_t b = target; b < target + 3; ++b)
                    h_sc[static_cast<size_t>(h) * M + b] = 80.0f + static_cast<float>(b);
            float* ext = pool.external_scores_buffer_seq(s, 0);
            check_gpu(gpu::memcpy_sync(ext, h_sc.data(), h_sc.size() * sizeof(float), gpu::kHostToDevice), "t30b ext");
            pool.submit_select_from_scores_seq(s, 0, ext, st, 4);
        }
        check_gpu(gpu::stream_synchronize(st), "t30b select sync");

        for (int32_t s = 0; s < 2; ++s) {
            expect_true(pool.seq_len_seq(s, 0) == total_n, "t30b Q8_0 seq_len preserved after bkv_set_step");
            verify_page_table_invariants_seq(pool, s, 0, "t30b_q8_l0");
            verify_page_table_invariants_seq(pool, s, 1, "t30b_q8_l1");
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables_seq(s, 0, g2c, c2g, st);
            const int32_t target = 5 + 4 * s;
            for (int32_t b = target; b < target + 3; ++b) {
                const int32_t slot = c2g[static_cast<size_t>(b)];
                expect_true(slot >= cfg.sink_blocks && slot < cfg.local_slot_start(),
                            "t30b Q8_0 hot slab gathered planted cold block on summary-less layer");
            }
        }
        // Layer 1 (summary-owning) keeps finite summary under Q8_0 hot slab
        if (is_sphere) {
            std::vector<uint8_t> pk; std::vector<float> sc; std::vector<uint16_t> rad;
            pool.read_sphere_index_seq(1, 1, pk, sc, rad, st);
            expect_true(!pk.empty() && std::isfinite(sc[0]), "t30b Q8_0 layer 1 sphere summary finite");
        } else {
            std::vector<int8_t> mn, mx; std::vector<float> smn, smx;
            pool.read_quest_index_seq(1, 1, mn, mx, smn, smx, st);
            expect_true(!mn.empty() && std::isfinite(smn[0]), "t30b Q8_0 layer 1 quest summary finite");
        }

        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }

    // (c) summary_first_layer + paged pool + capture/mount_prefix_cow + import_rows_seq_packed
    {
        BasinKvConfig cfg;
        cfg.n_seqs = 2;
        cfg.n_layers = 2;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.rope_dim = 64;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 4;    // W = 14 (224 resident)
        cfg.max_seq_len = 512;   // 32 blocks
        cfg.transfer_cap = 4;
        cfg.successor_cofetch = false;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.pool_blocks = 128;
        cfg.external_scores = true;
        cfg.summary_first_layer = 1; // layer 0 skipped, layer 1 owns summary

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks();
        const int32_t kv_stride = Hk * D;
        const int32_t seq_len = 400; // 25 full blocks > 14 resident
        std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride, 0.2f);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride, 0.0f);
        for (int32_t b = 0; b < seq_len / 16; ++b)
            for (int32_t t = 0; t < 16; ++t)
                for (int32_t h = 0; h < Hk; ++h)
                    h_v[(static_cast<size_t>(b * 16 + t) * Hk + h) * D] = static_cast<float>(b + 10);
        float *d_k = nullptr, *d_v = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t30c dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t30c dv");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t30c h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t30c h2d v");

        for (int32_t l = 0; l < 2; ++l) pool.append_prefill_chunk_seq_f32(0, l, d_k, d_v, 0, seq_len, st);
        check_gpu(gpu::stream_synchronize(st), "t30c prefill sync");

        // Capture & mount CoW snapshot with summary_first_layer=1 (must skip index D2H/H2D on layer 0, keep on layer 1)
        const uint64_t snap = pool.capture_prefix_cow(0, seq_len, st);
        expect_true(snap != 0 && pool.has_prefix_cow(snap), "t30c capture_prefix_cow succeeded with summary skip");
        const bool mounted = pool.mount_prefix_cow(snap, 1, seq_len, st);
        expect_true(mounted && pool.seq_len_seq(1, 0) == seq_len && pool.seq_len_seq(1, 1) == seq_len,
                    "t30c mount_prefix_cow succeeded with summary skip");
        auto acc = pool.verify_pool_accounting(st);
        expect_true(acc.consistent && acc.live_prefixes == 1, "t30c pool accounting consistent after CoW mount");

        // QSA gather on CoW-mounted seq 1 layer 0
        std::vector<float> h_sc(static_cast<size_t>(Hk) * M, -10.0f);
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 7; b < 11; ++b)
                h_sc[static_cast<size_t>(h) * M + b] = 90.0f + static_cast<float>(b);
        float* ext = pool.external_scores_buffer_seq(1, 0);
        check_gpu(gpu::memcpy_sync(ext, h_sc.data(), h_sc.size() * sizeof(float), gpu::kHostToDevice), "t30c ext");
        pool.submit_select_from_scores_seq(1, 0, ext, st, 4);
        check_gpu(gpu::stream_synchronize(st), "t30c cow select sync");
        std::vector<int32_t> g2c, c2g;
        pool.read_page_tables_seq(1, 0, g2c, c2g, st);
        for (int32_t b = 7; b < 11; ++b) {
            expect_true(c2g[static_cast<size_t>(b)] >= cfg.sink_blocks &&
                            c2g[static_cast<size_t>(b)] < cfg.local_slot_start(),
                        "t30c CoW-mounted summary-less layer gathers cold blocks cleanly");
        }

        // Packed export/import on summary-less layer 0 AND summary-owning layer 1
        const size_t row_b = pool.packed_row_bytes();
        std::vector<uint8_t> exp0(static_cast<size_t>(seq_len) * row_b);
        std::vector<uint8_t> exp1(static_cast<size_t>(seq_len) * row_b);
        std::vector<uint8_t> reexp0(static_cast<size_t>(seq_len) * row_b);
        pool.export_rows_seq_packed(0, 0, 0, seq_len, exp0.data(), st);
        pool.export_rows_seq_packed(0, 1, 0, seq_len, exp1.data(), st);
        pool.reset_seq(1, st);
        pool.import_rows_seq_packed(1, 0, exp0.data(), 0, seq_len, st);
        pool.import_rows_seq_packed(1, 1, exp1.data(), 0, seq_len, st);
        pool.export_rows_seq_packed(1, 0, 0, seq_len, reexp0.data(), st);
        expect_true(exp0 == reexp0, "t30c import_rows_seq_packed on summary-less layer 0 round-trips bit-identically");
        if (is_sphere) {
            std::vector<uint8_t> pk; std::vector<float> sc; std::vector<uint16_t> rad;
            pool.read_sphere_index_seq(1, 1, pk, sc, rad, st);
            expect_true(!pk.empty() && std::isfinite(sc[0]), "t30c import_rows_seq_packed rebuilt layer 1 sphere index");
        } else {
            std::vector<int8_t> mn, mx; std::vector<float> smn, smx;
            pool.read_quest_index_seq(1, 1, mn, mx, smn, smx, st);
            expect_true(!mn.empty() && std::isfinite(smn[0]), "t30c import_rows_seq_packed rebuilt layer 1 quest index");
        }

        pool.release_prefix_cow(snap, st);
        pool.reset_all(st);
        acc = pool.verify_pool_accounting(st);
        expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == 128 && acc.live_prefixes == 0,
                    "t30c full cleanup reclaims 100% of paged pool blocks");

        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }

    gpu::stream_destroy(st);
}

}  // namespace

int main() {
    int count = 0;
    if (gpu::device_count(&count) != gpu::kSuccess || count < 1) {
        std::printf("basinkv_metal_test: no Metal GPU available (skipping)\n");
        return 77;
    }
    gpu::DeviceProp prop{};
    check_gpu(gpu::get_device_properties(&prop, 0), "get_device_properties");
    std::printf("basinkv_metal_test: running on Metal GPU (%s)\n", prop.name);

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
    test_paged_vs_static_bit_exact(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_paged_vs_static_bit_exact(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_paged_vs_static_bit_exact(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_paged_vs_static_bit_exact(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_paged_cow_copy_fault_truncate();
    test_paged_multiseq_metal_graph(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_paged_multiseq_metal_graph(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_paged_pool_exhaustion_and_eviction();
    test_paged_direct_cow_prefix_snapshot(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_paged_direct_cow_prefix_snapshot(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_q8_hot_short_context_parity();
    test_q8_hot_long_graph_paged_cow_and_crossload(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_q8_hot_long_graph_paged_cow_and_crossload(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_q8_hot_long_graph_paged_cow_and_crossload(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_qsa_external_scores_multilayer_and_multiseq();
    test_summary_index_skip_quest_and_sphere(BasinIndexMode::kQuestInt8);
    test_summary_index_skip_quest_and_sphere(BasinIndexMode::kSphereInt4);
    test_summary_skip_branch_features(BasinIndexMode::kQuestInt8);
    test_summary_skip_branch_features(BasinIndexMode::kSphereInt4);

    if (g_failures > 0) {
        std::fprintf(stderr, "basinkv_metal_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("basinkv_metal_test: ALL PASSED\n");
    return 0;
}
